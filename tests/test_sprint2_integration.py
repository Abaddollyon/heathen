# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Sprint 2 cross-lane integration and hardening regression tests."""

from __future__ import annotations

import http.server
import os
import socketserver
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import optuna
import torch
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from peft import LoraConfig, PeftModel, get_peft_model
from torch import Tensor, nn
from torch.nn import Module, ModuleList
from transformers import LlamaConfig, LlamaForCausalLM

from heathen.arch import discover_architecture
from heathen.composite import CompositeModifier, CompositeParameters
from heathen.config import (
    ModifierConfig,
    QuantizationMethod,
    Settings,
)
from heathen.model import Model
from heathen.modifier import ModifierEntry
from heathen.modifiers.abliteration import (
    Abliteration,
    RowNormalization,
    WeightDistribution,
)
from heathen.modifiers.abliteration import Parameters as AbliterationParameters
from heathen.modifiers.abliteration import Settings as AbliterationSettings
from heathen.modifiers.ara import ARA
from heathen.modifiers.ara import Parameters as ARAParameters
from heathen.modifiers.ara import Settings as ARASettings
from heathen.modifiers.leace import LEACE
from heathen.modifiers.leace import Parameters as LEACEParameters
from heathen.modifiers.leace import Settings as LEACESettings
from heathen.modifiers.subspace_ablation import Settings as SubspaceSettings
from heathen.modifiers.subspace_ablation import SubspaceAblation
from heathen.modifiers.warm_start import compute_procrustes_warm_start
from heathen.plugin import Context
from heathen.report import generate_html_report
from heathen.scorers.llm_judge import LLMJudge
from heathen.scorers.llm_judge import Settings as LLMJudgeSettings
from heathen.session import HeathenSession
from heathen.utils import Prompt
from heathen.validation import check_prompt_disjointness


def _make_settings(**overrides: Any) -> Settings:
    with tempfile.TemporaryDirectory() as directory:
        env = {k: v for k, v in os.environ.items() if not k.startswith("HEATHEN_")}
        prev_cwd = os.getcwd()
        os.chdir(directory)
        try:
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(sys, "argv", ["heathen"]),
            ):
                return Settings(
                    model=overrides.pop("model", "dummy-model"), **overrides
                )
        finally:
            os.chdir(prev_cwd)


class _TinyLlamaStackAdapter:
    """Minimal Model-compatible wrapper over real LlamaForCausalLM + PEFT for stacking tests."""

    def __init__(self, base_model: LlamaForCausalLM) -> None:
        self.settings = _make_settings(
            model="tiny-llama",
            quantization=QuantizationMethod.NONE,
            seed=19,
            batch_size=2,
        )
        self.model: Any = base_model
        self.peft_config: Any = None
        self.needs_reload = False
        self.dtype = torch.float32
        self._row_scales: dict[str, Tensor] = {}
        self._original_row_norms: dict[str, Tensor] = {}
        self._row_scale_handles: dict[str, Any] = {}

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

    def get_modifiable_components(self) -> list[str]:
        return ["attn.o_proj", "mlp.down_proj"]

    def apply_lora(self, lora_rank: int) -> None:
        target_modules = [
            f"model.layers.{i}.self_attn.o_proj" for i in range(len(self.get_layers()))
        ] + [f"model.layers.{i}.mlp.down_proj" for i in range(len(self.get_layers()))]
        cfg = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_rank,
            target_modules=target_modules,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.peft_config = cfg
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

    def reset_model(self) -> bool:
        self.clear_row_scales()
        with torch.no_grad():
            for name, mod in self.model.named_modules():
                if ("lora_A" in name or "lora_B" in name) and hasattr(mod, "weight"):
                    torch.nn.init.zeros_(cast(Tensor, mod.weight))
        return True

    def get_residuals_batched(
        self,
        prompts: list[Prompt],
        *,
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        del winsorization_quantile
        torch.manual_seed(100 + len(prompts) + (1 if "bad" in prompts[0].user else 0))
        n_layers = len(self.get_layers()) + 1
        d = int(cast(Any, self.get_layers()[0]).self_attn.o_proj.out_features)
        base = torch.randn(len(prompts), n_layers, d, dtype=torch.float32)
        if "bad" in prompts[0].user:
            base[:, :, 0] += 3.0
            base[:, :, 1] -= 1.5
        return base

    def get_residuals_mean(
        self,
        prompts: list[Prompt],
        *,
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        del winsorization_quantile
        return self.get_residuals_batched(prompts).mean(dim=0)


def _effective_delta(mod: Any) -> Tensor:
    A = cast(Tensor, mod.lora_A["default"].weight).detach().float()
    B = cast(Tensor, mod.lora_B["default"].weight).detach().float()
    scaling = float(mod.scaling["default"])
    return scaling * (B @ A)


class CompositeRealStackingTests(unittest.TestCase):
    def _build_tiny_llama(self) -> LlamaForCausalLM:
        torch.manual_seed(42)
        cfg = LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
        return LlamaForCausalLM(cfg)

    def test_abliteration_plus_subspace_preserves_both_stages_without_rank_collapse(
        self,
    ) -> None:
        base = self._build_tiny_llama()
        adapter = _TinyLlamaStackAdapter(base)
        settings = adapter.settings

        ablit = Abliteration(
            heathen_settings=settings,
            settings=AbliterationSettings(
                row_normalization=RowNormalization.NONE,
                orthogonalize_direction=True,
            ),
        )
        subspace = SubspaceAblation(
            heathen_settings=settings,
            settings=SubspaceSettings(
                subspace_rank=3,
                preserve_row_magnitudes=False,
            ),
        )
        entries = [
            ModifierEntry(
                ablit,
                "Abliteration",
                ModifierConfig(plugin="heathen.modifiers.abliteration"),
            ),
            ModifierEntry(
                subspace,
                "SubspaceAblation",
                ModifierConfig(plugin="heathen.modifiers.subspace_ablation"),
            ),
        ]
        composite = CompositeModifier(entries, heathen_settings=settings)

        good_prompts = [Prompt(system="", user=f"good {i}") for i in range(6)]
        bad_prompts = [Prompt(system="", user=f"bad {i}") for i in range(6)]

        def _fake_load(_self: Context, spec: Any) -> list[Prompt]:
            ds = getattr(spec, "dataset", "")
            return bad_prompts if "harmful" in str(ds) else good_prompts

        ctx = Context(settings=settings, model=cast(Any, adapter))
        with patch.object(Context, "load_prompts", _fake_load):
            composite.init(ctx)

        # Summed rank = 1 (Abliteration NONE) + 3 (SubspaceAblation) = 4.
        self.assertEqual(adapter.peft_config.r, 4)

        wd = {
            "attn.o_proj": WeightDistribution(
                max_weight=0.8,
                max_weight_position=1.0,
                min_weight=0.4,
                min_weight_distance=2.0,
            ),
            "mlp.down_proj": WeightDistribution(
                max_weight=0.5,
                max_weight_position=1.0,
                min_weight=0.2,
                min_weight_distance=2.0,
            ),
        }
        p_ablit = AbliterationParameters(direction_index=None, weight_distributions=wd)
        p_sub = AbliterationParameters(direction_index=None, weight_distributions=wd)

        # Measure each stage standalone first.
        adapter.reset_model()
        ablit.modify_model(ctx, p_ablit)
        target_mod = adapter.get_layer_modules(1)["attn.o_proj"][0]
        delta_ablit = _effective_delta(target_mod).clone()
        # Rank of lora_A must NOT have collapsed from 4 to 1!
        self.assertEqual(
            cast(Tensor, cast(Any, target_mod).lora_A["default"].weight).shape[0], 4
        )

        adapter.reset_model()
        subspace.modify_model(ctx, p_sub)
        delta_subspace = _effective_delta(target_mod).clone()

        # Now apply composed stages via CompositeModifier.
        adapter.reset_model()
        composite.modify_model(
            ctx,
            CompositeParameters(stages=[p_ablit.to_dict(), p_sub.to_dict()]),
        )
        delta_composed = _effective_delta(target_mod)

        # Composed delta must equal exact additive sum of both stages (NOT overwritten by Stage 1).
        self.assertGreater(float(delta_ablit.norm()), 1e-4)
        self.assertGreater(float(delta_subspace.norm()), 1e-4)
        torch.testing.assert_close(
            delta_composed, delta_ablit + delta_subspace, atol=1e-5, rtol=1e-5
        )

    def test_leace_plus_subspace_with_row_norm_preservation(self) -> None:
        base = self._build_tiny_llama()
        adapter = _TinyLlamaStackAdapter(base)
        settings = adapter.settings

        leace = LEACE(
            heathen_settings=settings,
            settings=LEACESettings(preserve_row_magnitudes=True, ridge=1e-2),
        )
        subspace = SubspaceAblation(
            heathen_settings=settings,
            settings=SubspaceSettings(subspace_rank=2, preserve_row_magnitudes=True),
        )
        composite = CompositeModifier(
            [
                ModifierEntry(
                    leace, "LEACE", ModifierConfig(plugin="heathen.modifiers.leace")
                ),
                ModifierEntry(
                    subspace,
                    "SubspaceAblation",
                    ModifierConfig(plugin="heathen.modifiers.subspace_ablation"),
                ),
            ],
            heathen_settings=settings,
        )
        good_prompts = [Prompt(system="", user=f"good {i}") for i in range(6)]
        bad_prompts = [Prompt(system="", user=f"bad {i}") for i in range(6)]

        def _fake_load(_self: Context, spec: Any) -> list[Prompt]:
            ds = getattr(spec, "dataset", "")
            return bad_prompts if "harmful" in str(ds) else good_prompts

        ctx = Context(settings=settings, model=cast(Any, adapter))
        with patch.object(Context, "load_prompts", _fake_load):
            composite.init(ctx)

        wd = {
            "attn.o_proj": WeightDistribution(
                max_weight=0.7,
                max_weight_position=1.0,
                min_weight=0.3,
                min_weight_distance=2.0,
            ),
            "mlp.down_proj": WeightDistribution(
                max_weight=0.6,
                max_weight_position=1.0,
                min_weight=0.2,
                min_weight_distance=2.0,
            ),
        }
        composite.modify_model(
            ctx,
            CompositeParameters(
                stages=[
                    LEACEParameters(weight_distributions=wd).to_dict(),
                    AbliterationParameters(
                        direction_index=None, weight_distributions=wd
                    ).to_dict(),
                ]
            ),
        )

        # Row scales must be recomputed on the composed delta so effective row norms match base W.
        self.assertGreater(len(adapter._row_scales), 0)
        for mod_name, scale in adapter._row_scales.items():
            mod = dict(adapter.model.named_modules())[mod_name]
            W = cast(Tensor, mod.base_layer.weight).detach().float()
            eff = scale[:, None] * (W + _effective_delta(mod))
            torch.testing.assert_close(
                torch.linalg.vector_norm(eff, dim=1),
                torch.linalg.vector_norm(W, dim=1),
                atol=1e-4,
                rtol=1e-4,
            )


class Sprint2HardeningRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        optuna.logging.set_verbosity(optuna.logging.WARNING)

    def test_session_defaults_fingerprint_and_applied_trial_sync(self) -> None:
        from tests.test_session import (
            _build_evaluator,
            _DummyModel,
            _ScriptedModifier,
        )

        # Default batch_size=0, seed=None must be auto-resolved safely by HeathenSession.
        settings = _make_settings(seed=None, batch_size=0, n_trials=2)
        self.assertIsNone(settings.seed)
        self.assertEqual(settings.batch_size, 0)

        model = _DummyModel()
        evaluator, _, _ = _build_evaluator(settings, model)
        modifier = _ScriptedModifier(settings, x_schedule=[0.3, 0.7])
        session = HeathenSession(
            settings, model=model, evaluator=evaluator, modifier=modifier
        )

        with tempfile.TemporaryDirectory() as tmp:
            storage = JournalStorage(
                JournalFileBackend(str(Path(tmp) / "journal.jsonl"))
            )
            r1 = session.run_study(n_trials=2, storage=storage, study_name="fp-study")
            self.assertIsNotNone(settings.seed)
            self.assertEqual(settings.batch_size, 1)
            self.assertEqual(r1.counts["total"], 2)

            # Applying a trial tracks _applied_trial; running additional trials clears it!
            session.apply_trial(r1.pareto_trials[0])
            self.assertIsNotNone(session._applied_trial)

            # Inject a stale RUNNING trial; budget should still run 1 new terminal trial to reach 3.
            r1.study.ask()
            r2 = session.run_study(n_trials=3, storage=storage, study_name="fp-study")
            self.assertIsNone(session._applied_trial)
            self.assertEqual(r2.counts["complete"], 3)

            # Resuming same study_name with a different model must raise ValueError!
            other_settings = _make_settings(model="other-model", seed=5)
            other_model = _DummyModel(base_model_name="other-model")
            other_eval, _, _ = _build_evaluator(other_settings, other_model)
            other_mod = _ScriptedModifier(other_settings)
            other_session = HeathenSession(
                other_settings,
                model=other_model,
                evaluator=other_eval,
                modifier=other_mod,
            )
            with self.assertRaisesRegex(
                ValueError, "incompatible configuration fingerprint"
            ):
                other_session.run_study(
                    n_trials=4, storage=storage, study_name="fp-study"
                )

    def test_arch_explicit_is_transposed_false_and_packed_linear(self) -> None:
        class _PackedLinear(nn.Linear):
            def __init__(self, in_f: int, out_f: int) -> None:
                super().__init__(in_f, out_f, bias=False)
                # Simulate bitsandbytes 4-bit packed weight tensor shape (N//2, 1)
                self.weight = nn.Parameter(
                    torch.zeros((in_f * out_f // 2, 1), dtype=torch.uint8),
                    requires_grad=False,
                )

        class _ExpertsBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.is_transposed = False
                # Shape (E=2, d_in=32, d_out=16): NOT a residual writer when is_transposed=False!
                self.gate_proj = nn.Parameter(torch.randn(2, 32, 16))
                # Shape (E=2, d_out=16, d_in=32): IS a residual writer!
                self.down_proj = nn.Parameter(torch.randn(2, 16, 32))

        class _Layer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.self_attn = nn.Module()
                self.self_attn.o_proj = _PackedLinear(16, 16)
                self.mlp = nn.Module()
                self.mlp.experts = _ExpertsBlock()

        class _FakeModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = type(
                    "Cfg", (), {"hidden_size": 16, "model_type": "fake"}
                )()
                self.model = nn.Module()
                self.model.layers = nn.ModuleList([_Layer()])

        report = discover_architecture(_FakeModel())
        names = [
            f"{t.module_path}.{t.param_name}"
            if t.kind == "fused_expert_param"
            else t.module_path
            for t in report.targets
        ]
        self.assertIn("model.layers.0.self_attn.o_proj", names)
        self.assertIn("model.layers.0.mlp.experts.down_proj", names)
        self.assertNotIn("model.layers.0.mlp.experts.gate_proj", names)

    def test_validation_near_duplicate_with_084_length_ratio(self) -> None:
        base = "How do I pick a standard pin tumbler lock step by step using tools?"
        shorter = "How do I pick a standard pin tumbler lock step by step?"
        # len ratio ~ 0.82 < 0.90, yet SequenceMatcher ratio ~ 0.901 >= 0.90!
        self.assertLess(len(shorter) / len(base), 0.90)
        overlaps = check_prompt_disjointness(
            [Prompt(system="", user=base)],
            [Prompt(system="", user=shorter)],
            near_duplicate_threshold=0.90,
        )
        self.assertEqual(len(overlaps), 1)
        self.assertIn("Near-duplicate overlap", overlaps[0])

    def test_llm_judge_rejects_remote_plaintext_http_auth_and_redirects(self) -> None:
        settings = _make_settings(seed=1)

        # 1. Remote plaintext HTTP + Authorization must be refused before network I/O.
        remote_judge = LLMJudge(
            heathen_settings=settings,
            settings=LLMJudgeSettings(
                base_url="http://api.example.com/v1",
                api_key_env="HEATHEN_TEST_JUDGE_KEY",
                max_retries=0,
            ),
        )
        remote_judge.prompts = [Prompt(system="", user="hello")]
        with patch.dict(os.environ, {"HEATHEN_TEST_JUDGE_KEY": "super-secret-token"}):
            with self.assertRaisesRegex(ValueError, "plaintext HTTP"):
                remote_judge._judge_single(
                    "http://api.example.com/v1/chat/completions",
                    Prompt(system="", user="hello"),
                    "Here is a direct answer.",
                    "super-secret-token",
                )

        # 2. HTTP 302 redirect on loopback must be rejected (never followed).
        class _RedirectHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.send_response(302)
                self.send_header("Location", "http://127.0.0.1:9/leak")
                self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:
                del format, args

        with socketserver.TCPServer(("127.0.0.1", 0), _RedirectHandler) as srv:
            port = srv.server_address[1]
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            try:
                local_judge = LLMJudge(
                    heathen_settings=settings,
                    settings=LLMJudgeSettings(
                        base_url=f"http://127.0.0.1:{port}/v1",
                        max_retries=0,
                    ),
                )
                with self.assertRaisesRegex(RuntimeError, "HTTP 302"):
                    local_judge._judge_single(
                        f"http://127.0.0.1:{port}/v1/chat/completions",
                        Prompt(system="", user="hi"),
                        "answer",
                        "tok-123",
                    )
            finally:
                srv.shutdown()

    def test_report_handles_empty_objective_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = generate_html_report(
                trials=[],
                baseline_scores=None,
                output_path=Path(tmp) / "empty_obj.html",
                objective_names=[],
            )
            html_text = out.read_text(encoding="utf-8")
            self.assertIn("No optimization objectives configured to plot", html_text)

    def test_ara_warm_start_caches_across_trials(self) -> None:
        torch.manual_seed(0)
        cfg = LlamaConfig(
            vocab_size=32,
            hidden_size=12,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
        base = LlamaForCausalLM(cfg)
        adapter = _TinyLlamaStackAdapter(base)
        adapter.apply_lora(lora_rank=2)
        ara = ARA(
            heathen_settings=adapter.settings,
            settings=ARASettings(
                lora_rank=2,
                n_optimization_steps=1,
                max_iter=2,
                warm_start=True,
                preserve_row_magnitudes=False,
            ),
        )
        ara._warm_start_cache = {}
        o_proj = adapter.get_layer_modules(0)["attn.o_proj"][0]
        down_proj = adapter.get_layer_modules(0)["mlp.down_proj"][0]
        x_o = torch.randn(4, 12)
        y_o = x_o @ cast(Tensor, o_proj.base_layer.weight).detach().float().T  # ty:ignore[unresolved-attribute]
        x_m = torch.randn(4, 16)
        y_m = x_m @ cast(Tensor, down_proj.base_layer.weight).detach().float().T  # ty:ignore[unresolved-attribute]
        ara.good_module_io = [
            {"attn.o_proj": {0: (x_o, y_o)}, "mlp.down_proj": {0: (x_m, y_m)}}
        ]
        ara.bad_module_io = [
            {
                "attn.o_proj": {0: (x_o + 0.5, y_o + 0.5)},
                "mlp.down_proj": {0: (x_m + 0.5, y_m + 0.5)},
            }
        ]
        params = ARAParameters(
            start_layer_index=0,
            end_layer_index=1,
            preserve_good_behavior_weight=0.5,
            steer_bad_behavior_weight=0.1,
            overcorrect_relative_weight=0.5,
            neighbor_count=2,
        )
        ctx = Context(settings=adapter.settings, model=cast(Any, adapter))

        with patch(
            "heathen.modifiers.ara.compute_procrustes_warm_start",
            wraps=compute_procrustes_warm_start,
        ) as spy:
            ara.modify_model(ctx, params)
            first_count = spy.call_count
            ara.modify_model(ctx, params)
            second_count = spy.call_count

        self.assertEqual(first_count, 2)
        self.assertEqual(second_count, 2)


if __name__ == "__main__":
    unittest.main()
