# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""End-to-end Sprint 1 composed integration tests across Lanes 1A, 1B, 1C, and 1D."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

import optuna
import torch
from optuna.samplers import TPESampler
from optuna.study import StudyDirection
from optuna.trial import TrialState
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file, save_file
from torch import Tensor
from torch.nn import Module, ModuleList
from transformers import LlamaConfig, LlamaForCausalLM

from heathen.config import QuantizationMethod, ScorerConfig, Settings
from heathen.contracts import CompletionRecord, EditPlan, TargetEdit
from heathen.evaluator import Evaluator, ScorerEntry
from heathen.export import (
    export_dora_adapter,
    merge_safetensors_streaming,
    read_gguf_cvector,
    write_gguf_cvector,
)
from heathen.model import Model
from heathen.modifiers.ara import ARA
from heathen.modifiers.ara import Parameters as ARAParameters
from heathen.modifiers.ara import Settings as ARASettings
from heathen.pruning import build_kl_gate, make_study_sampler, sort_pareto_trials
from heathen.scorer import Score, Scorer
from heathen.scorers.kl_divergence import KLDivergence
from heathen.scorers.sequence_kl import SequenceKLDivergence
from heathen.utils import Prompt


class _TinyLlamaModelAdapter:
    """Minimal Model-compatible adapter using production Model row-scale and edit-plan methods."""

    def __init__(self, base_model: LlamaForCausalLM, snapshot_dir: Path) -> None:
        self.settings = Settings.model_construct(
            model=str(snapshot_dir),
            model_commit=None,
            quantization=QuantizationMethod.NONE,
            seed=7,
            batch_size=2,
            max_response_length=8,
            offload_outputs_to_cpu=True,
            length_sorted_batches=False,
            attn_implementation=None,
            system_prompt="You are a helpful assistant.",
            response_prefix="",
        )
        self.model: Any = base_model
        self.needs_reload = False
        self.dtype = torch.float32
        self._row_scales: dict[str, Tensor] = {}
        self._original_row_norms: dict[str, Tensor] = {}
        self._row_scale_handles: dict[str, Any] = {}
        self.trusted_models: set[str] = set()
        self.revision_kwargs: dict[str, Any] = {}

    def get_layers(self) -> ModuleList:
        inner = (
            self.model.base_model.model
            if isinstance(self.model, PeftModel)
            else self.model
        )
        return cast(ModuleList, inner.model.layers)

    def get_layer_modules(self, layer_index: int) -> dict[str, list[Module]]:
        layer = self.get_layers()[layer_index]
        return {
            "attn.o_proj": [cast(Module, layer.self_attn.o_proj)],  # ty:ignore[unresolved-attribute]
            "mlp.down_proj": [cast(Module, layer.mlp.down_proj)],  # ty:ignore[unresolved-attribute]
        }

    def apply_lora(self, lora_rank: int) -> None:
        target_modules = [
            "model.layers.0.self_attn.o_proj",
            "model.layers.0.mlp.down_proj",
            "model.layers.1.self_attn.o_proj",
            "model.layers.1.mlp.down_proj",
        ]
        cfg = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_rank,
            target_modules=target_modules,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(self.model, cfg)
        with torch.no_grad():
            for name, mod in self.model.named_modules():
                if ("lora_A" in name or "lora_B" in name) and hasattr(mod, "weight"):
                    torch.nn.init.zeros_(cast(Tensor, mod.weight))

    def set_row_scale(
        self,
        module_name: str,
        scale: Tensor | None,
        original_row_norms: Tensor | None = None,
    ) -> None:
        Model.set_row_scale(
            cast(Model, self),
            module_name,
            scale,
            original_row_norms=original_row_norms,
        )

    def clear_row_scales(self) -> None:
        Model.clear_row_scales(cast(Model, self))

    def get_edit_plan(self, algorithm: str = "ara"):
        return Model.get_edit_plan(cast(Model, self), algorithm=algorithm)

    def get_active_row_scales(self) -> dict[str, Tensor]:
        return Model.get_active_row_scales(cast(Model, self))

    def _apply_merged_row_scales(self, *args: Any, **kwargs: Any) -> None:
        Model._apply_merged_row_scales(cast(Model, self), *args, **kwargs)

    def get_merged_model(self):
        return Model.get_merged_model(cast(Model, self))

    def reset_model(self) -> bool:
        self.clear_row_scales()
        with torch.no_grad():
            for name, mod in self.model.named_modules():
                if ("lora_A" in name or "lora_B" in name) and hasattr(mod, "weight"):
                    torch.nn.init.zeros_(cast(Tensor, mod.weight))
        return True


class _FakeContext:
    def __init__(self, adapter: _TinyLlamaModelAdapter) -> None:
        self._adapter = adapter

    def get_model(self) -> Any:
        return self._adapter


class _CountingKL(Scorer):
    @property
    def cost_tier(self) -> int:
        return 0

    @property
    def score_name(self) -> str:
        return "KL divergence"

    def get_score(self, ctx: Any) -> Score:
        val = float(getattr(ctx, "kl_value", 0.0))
        ctx.call_order.append("kl")
        return Score(value=val, rich_display=f"{val:.4f}", md_display=f"{val:.4f}")


class _CountingSlowScorer(Scorer):
    @property
    def cost_tier(self) -> int:
        return 1

    @property
    def score_name(self) -> str:
        return "Incoherence rate"

    def get_score(self, ctx: Any) -> Score:
        val = float(getattr(ctx, "incoherence_value", 0.0))
        ctx.call_order.append("slow")
        return Score(value=val, rich_display=f"{val:.4f}", md_display=f"{val:.4f}")


class Sprint1ComposedIntegrationTests(unittest.TestCase):
    def test_ara_to_live_dora_streaming_merge_and_reset_parity(self) -> None:
        torch.manual_seed(11)
        cfg = LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            attention_bias=True,
            mlp_bias=True,
        )
        base_model = LlamaForCausalLM(cfg).eval()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snapshot_dir = root / "snapshot"
            base_model.save_pretrained(snapshot_dir)

            input_ids = torch.tensor([[1, 5, 9, 12], [2, 6, 10, 14]], dtype=torch.long)
            with torch.no_grad():
                stock_logits = base_model(input_ids=input_ids).logits.clone()

            adapter = _TinyLlamaModelAdapter(base_model, snapshot_dir)
            # Capture synthetic module I/O for layer 0 and 1 modules before LoRA wrap.
            good_io: list[dict[str, dict[int, tuple[Tensor, Tensor]]]] = []
            bad_io: list[dict[str, dict[int, tuple[Tensor, Tensor]]]] = []
            for layer_idx in range(2):
                good_io.append({})
                bad_io.append({})
                for comp, mods in adapter.get_layer_modules(layer_idx).items():
                    good_io[layer_idx][comp] = {}
                    bad_io[layer_idx][comp] = {}
                    for mod_idx, mod in enumerate(mods):
                        w = cast(Tensor, mod.weight)
                        b = cast(Tensor | None, mod.bias)
                        g_in = torch.randn(6, w.shape[1])
                        b_in = torch.randn(6, w.shape[1]) + 0.5
                        with torch.no_grad():
                            g_out = g_in @ w.T + (b if b is not None else 0.0)
                            b_out = b_in @ w.T + (b if b is not None else 0.0)
                        good_io[layer_idx][comp][mod_idx] = (g_in, g_out)
                        bad_io[layer_idx][comp][mod_idx] = (b_in, b_out)

            adapter.apply_lora(lora_rank=3)

            ara = ARA(
                heathen_settings=adapter.settings,
                settings=ARASettings(
                    preserve_row_magnitudes=True,
                    lora_rank=3,
                    n_optimization_steps=2,
                    max_iter=5,
                    norm_penalty_weight=0.05,
                    knn_epsilon=1e-6,
                ),
            )
            ara.good_module_io = good_io
            ara.bad_module_io = bad_io
            ara.good_prompt_count = 6
            ara.bad_prompt_count = 6

            params = ARAParameters(
                start_layer_index=0,
                end_layer_index=2,
                preserve_good_behavior_weight=1.0,
                steer_bad_behavior_weight=0.25,
                overcorrect_relative_weight=0.2,
                neighbor_count=3,
            )
            ctx = _FakeContext(adapter)
            ara.modify_model(cast(Any, ctx), params)

            # Live logits with ARA + managed row-scale hooks active.
            with torch.no_grad():
                live_logits = adapter.model(input_ids=input_ids).logits.clone()
            self.assertGreater((live_logits - stock_logits).abs().max().item(), 1e-4)

            # Disable adapters must recover stock logits bit-for-bit (row-scale hooks bypassed).
            with adapter.model.disable_adapter(), torch.no_grad():
                disabled_logits = adapter.model(input_ids=input_ids).logits.clone()
            self.assertEqual((disabled_logits - stock_logits).abs().max().item(), 0.0)

            # Export immutable EditPlan via Lane 1B DoRA exporter and streaming safetensors merger.
            edit_plan = adapter.get_edit_plan(algorithm="ara")
            self.assertTrue(
                any(t.active and t.mode == "fixed_magnitude" for t in edit_plan.targets)
            )

            dora_dir = root / "dora_adapter"
            export_dora_adapter(edit_plan, dora_dir)
            dora_base = LlamaForCausalLM.from_pretrained(snapshot_dir).eval()
            dora_reloaded = PeftModel.from_pretrained(dora_base, dora_dir).eval()
            with torch.no_grad():
                dora_logits = dora_reloaded(input_ids=input_ids).logits
            self.assertLess(
                (dora_logits - live_logits).abs().max().item(),
                1e-5,
            )

            merged_dir = root / "merged_streaming"
            manifest = merge_safetensors_streaming(
                snapshot_dir,
                edit_plan,
                merged_dir,
                tile_rows=4,
            )
            self.assertGreater(len(manifest.edited), 0)
            merged_reloaded = LlamaForCausalLM.from_pretrained(merged_dir).eval()
            with torch.no_grad():
                merged_logits = merged_reloaded(input_ids=input_ids).logits
            self.assertLess(
                (merged_logits - live_logits).abs().max().item(),
                1e-5,
            )

            # Control vector GGUF v3 round-trip check.
            directions = torch.randn(3, 16)
            cvec_path = root / "cvec.gguf"
            write_gguf_cvector(directions, cvec_path, model_hint="llama")
            parsed = read_gguf_cvector(cvec_path)
            self.assertEqual(parsed.layer_count, 1)
            self.assertEqual(parsed.tensor_names, ["direction.1"])
            self.assertTrue(torch.allclose(parsed.directions[0], directions[1]))

            # Reset restores exact stock logits and clears all managed row-scale hooks,
            # while previously captured EditPlan tensors remain isolated (no aliasing).
            saved_b_norm = sum(t.lora_B.abs().sum().item() for t in edit_plan.targets)
            self.assertGreater(saved_b_norm, 0.0)
            adapter.reset_model()
            self.assertEqual(
                sum(t.lora_B.abs().sum().item() for t in edit_plan.targets),
                saved_b_norm,
            )
            self.assertEqual(len(adapter._row_scales), 0)
            with torch.no_grad():
                reset_logits = adapter.model(input_ids=input_ids).logits
            self.assertEqual((reset_logits - stock_logits).abs().max().item(), 0.0)

            # Re-apply ARA and verify Model.get_merged_model() also preserves row scales.
            ara.modify_model(cast(Any, ctx), params)
            merged_in_mem = adapter.get_merged_model()
            self.assertEqual(len(adapter._row_scales), 0)
            with torch.no_grad():
                in_mem_merged_logits = merged_in_mem(input_ids=input_ids).logits
            self.assertLess(
                (in_mem_merged_logits - live_logits).abs().max().item(),
                1e-5,
            )

    def test_nan_kl_is_not_clamped_to_zero_and_triggers_gate(self) -> None:
        settings = Settings.model_construct(
            model="dummy",
            prune_kl_max=0.5,
            prune_kl_instance=None,
        )
        kl = KLDivergence(
            heathen_settings=settings,
            settings=KLDivergence.validate_settings({}),
        )
        kl.prompts = [Prompt(system="s", user="u")]
        kl._baseline_logprobs = torch.log_softmax(
            torch.tensor([[1.0, 2.0, 0.5]]), dim=-1
        )

        nan_ctx = type(
            "NanCtx",
            (),
            {"get_logits": lambda self, _p: torch.tensor([[float("nan"), 1.0, 0.5]])},
        )()
        kl_score = kl.get_score(cast(Any, nan_ctx))
        self.assertTrue(math.isnan(kl_score.value))

        # SequenceKLDivergence also preserves NaN rather than clamping to 0.0.
        seq_kl = SequenceKLDivergence(
            heathen_settings=settings,
            settings=SequenceKLDivergence.validate_settings({}),
        )
        seq_kl._records = [
            CompletionRecord(
                prompt_index=0,
                prompt_ids=[1, 2],
                completion_ids=[3, 4],
                stop_reason="eos",
            )
        ]
        seq_kl._total_tokens = 2
        seq_kl._vocab_size = 5
        seq_kl._is_truncated = False
        seq_kl._baseline_full_logprobs = [
            torch.log_softmax(torch.zeros((2, 5), dtype=torch.float32), dim=-1)
        ]
        seq_ctx = type(
            "SeqNanCtx",
            (),
            {
                "get_model": lambda self: type(
                    "M",
                    (),
                    {
                        "score_completions_teacher_forced": lambda self, _r, batch_size=None: [
                            torch.full((2, 5), float("nan"))
                        ]
                    },
                )()
            },
        )()
        seq_score = seq_kl.get_score(cast(Any, seq_ctx))
        self.assertTrue(math.isnan(seq_score.value))

        # Gate prunes NaN KL with prune_reason="nonfinite_kl".
        evaluator = Evaluator.__new__(Evaluator)
        evaluator.settings = settings
        evaluator._scorer_entries = [
            ScorerEntry(
                scorer=kl,
                name=kl.score_name,
                config=ScorerConfig(plugin="dummy.KL", optimization="minimize"),
            )
        ]
        study = optuna.create_study(direction="minimize")
        trial = study.ask()
        gate = build_kl_gate(settings, evaluator, trial)
        assert gate is not None
        with self.assertRaises(optuna.TrialPruned):
            gate(kl.score_name, kl_score)
        self.assertEqual(trial.user_attrs["prune_reason"], "nonfinite_kl")

    def test_resume_tpe_does_not_double_subtract_startup_trials(self) -> None:
        settings = Settings.model_construct(
            model="dummy",
            seed=9,
            n_startup_trials=10,
            startup_sampler="random",
        )
        sampler = make_study_sampler(settings, completed_trials=5)
        self.assertIsInstance(sampler, TPESampler)
        self.assertEqual(cast(TPESampler, sampler)._n_startup_trials, 10)

    def test_shard_merge_private_file_filter_and_rebased_zero_row(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap = root / "snap"
            out = root / "out"
            snap.mkdir()
            W = torch.tensor(
                [[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [3.0, 4.0, 0.0]],
                dtype=torch.float32,
            )
            save_file(
                {"model.layers.0.self_attn.o_proj.weight": W},
                snap / "model.safetensors",
            )
            (snap / "tokenizer.json").write_text("{}", encoding="utf-8")
            (snap / "credentials.json").write_text("secret", encoding="utf-8")
            (snap / "token.txt").write_text("hf_secret", encoding="utf-8")

            plan = EditPlan(
                version="1",
                base_model=str(snap),
                base_revision=None,
                algorithm="ara",
                targets=[
                    TargetEdit(
                        base_weight_key="model.layers.0.self_attn.o_proj.weight",
                        module_name="base_model.model.model.layers.0.self_attn.o_proj",
                        shape=(3, 3),
                        lora_A=torch.ones((1, 3), dtype=torch.float32),
                        lora_B=torch.ones((3, 1), dtype=torch.float32) * 0.5,
                        scaling=1.0,
                        mode="fixed_magnitude",
                        original_row_norms=None,
                        active=True,
                    )
                ],
            )
            manifest = merge_safetensors_streaming(snap, plan, out, rebased=True)
            self.assertIn("tokenizer.json", manifest.copied_assets)
            self.assertIn("credentials.json", manifest.excluded_assets)
            self.assertIn("token.txt", manifest.excluded_assets)
            self.assertFalse((out / "credentials.json").exists())
            self.assertFalse((out / "token.txt").exists())

            merged = load_file(out / "model.safetensors")[
                "model.layers.0.self_attn.o_proj.weight"
            ]
            # Row 1 was zero in the destination base and must remain strictly zero.
            self.assertTrue(torch.equal(merged[1], torch.zeros(3)))
            # Non-zero rows preserve their destination norms.
            self.assertAlmostEqual(
                torch.linalg.vector_norm(merged[0]).item(),
                torch.linalg.vector_norm(W[0]).item(),
                places=5,
            )

    def test_pruning_gate_cost_tier_and_sobol_sampler_integration(self) -> None:
        settings = Settings.model_construct(
            model="dummy",
            seed=42,
            n_startup_trials=2,
            startup_sampler="sobol",
            prune_kl_max=0.25,
            prune_kl_instance=None,
        )
        slow_scorer = _CountingSlowScorer(heathen_settings=settings)
        kl_scorer = _CountingKL(heathen_settings=settings)

        evaluator = Evaluator.__new__(Evaluator)
        evaluator.settings = settings
        evaluator._scorer_entries = [
            ScorerEntry(
                scorer=slow_scorer,
                name=slow_scorer.score_name,
                config=ScorerConfig(plugin="dummy.Slow", optimization="minimize"),
            ),
            ScorerEntry(
                scorer=kl_scorer,
                name=kl_scorer.score_name,
                config=ScorerConfig(plugin="dummy.KL", optimization="minimize"),
            ),
        ]

        study = optuna.create_study(
            sampler=make_study_sampler(settings, completed_trials=0),
            directions=[StudyDirection.MINIMIZE, StudyDirection.MINIMIZE],
        )

        # Trial 0: high KL -> pruned BEFORE slow scorer executes.
        # Trial 1 & 2: low KL -> complete, scores returned in original config order [slow, kl].
        kl_sequence = [0.80, 0.15, 0.05]
        slow_sequence = [0.99, 0.20, 0.10]
        call_logs: list[list[str]] = []

        def objective(trial: optuna.Trial) -> tuple[float, float]:
            _ = trial.suggest_float("x", 0.0, 1.0)
            idx = trial.number
            ctx = type(
                "TrialCtx",
                (),
                {
                    "kl_value": kl_sequence[idx],
                    "incoherence_value": slow_sequence[idx],
                    "call_order": [],
                },
            )()
            call_logs.append(ctx.call_order)
            gate = build_kl_gate(settings, evaluator, trial)
            scores = evaluator.get_scores(gate=gate, ctx=cast(Any, ctx))
            trial.set_user_attr(
                "scores",
                [{"name": name, "score": {"value": sc.value}} for name, sc in scores],
            )
            return cast(tuple[float, float], evaluator.get_objective_values(scores))

        study.optimize(objective, n_trials=3)

        self.assertEqual(study.trials[0].state, TrialState.PRUNED)
        self.assertEqual(call_logs[0], ["kl"])  # Slow scorer was skipped!
        self.assertEqual(call_logs[1], ["kl", "slow"])  # Cheap KL ran first!
        self.assertEqual(call_logs[2], ["kl", "slow"])
        # Return values align with original config order: (incoherence, kl).
        self.assertEqual(study.trials[1].values, [0.20, 0.15])
        self.assertEqual(study.trials[2].values, [0.10, 0.05])

        ordered = sort_pareto_trials(
            study.best_trials,
            ["Incoherence rate", "KL divergence"],
            [StudyDirection.MINIMIZE, StudyDirection.MINIMIZE],
        )
        self.assertEqual(ordered[0].number, 2)


if __name__ == "__main__":
    unittest.main()
