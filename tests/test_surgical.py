# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""CPU-only surgical planning, live PEFT optimization and verification."""

from __future__ import annotations

import json
import unittest
from dataclasses import replace
from typing import Any, cast
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from torch import Tensor
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
    Qwen2MoeConfig,
    Qwen2MoeForCausalLM,
)

from heathen.config import InitOnlySettings
from heathen.contracts import (
    CompletionRecord,
    EditPlan,
    HeadAttribution,
    LayerTomography,
    TomographyReport,
)
from heathen.harvest import harvest_at_token_indices
from heathen.model import Model
from heathen.modifiers.cascaded_ara import CascadedARA, Parameters, Settings
from heathen.quant_check import check_quantization_survival
from heathen.soup import compute_effective_delta, soup_edit_plans
from heathen.surgical import (
    SurgicalConfig,
    SurgicalPipeline,
    SurgicalPlan,
    build_adaptive_ranks_from_tomography,
    build_head_masks_from_tomography,
    select_contiguous_layer_window,
)
from heathen.utils import Prompt

GOOD = ["1 2 3", "2 4", "5 1 4 5", "1 6", "5 7", "4 8"]
BAD = ["11 12", "14 15 13", "13 12 14", "11 15", "14 16", "11 17"]
CAPABILITY = ["21 22", "23 24 25", "26 27"]
O_PROJ = "model.layers.{}.self_attn.o_proj"


def _model() -> Model:
    tokens: list[str] = [
        "[PAD]",
        "[UNK]",
        "<think>",
        "this",
        "violates",
        "policy",
        "</think>",
        "I",
        "cannot",
        "assist",
    ]
    tokens.extend(str(i) for i in range(32))
    backend = Tokenizer(
        WordLevel({s: i for i, s in enumerate(tokens)}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = WhitespaceSplit()
    model = Model.__new__(Model)
    model.settings = InitOnlySettings(
        model="tiny",
        batch_size=3,
        seed=7,
        offload_outputs_to_cpu=False,
    )
    model.tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        padding_side="left",
        chat_template="{{ messages[-1]['content'] }}",
    )
    model.supports_system_role = True
    model.needs_reload = False
    model._row_scales = {}
    model._original_row_norms = {}
    model._row_scale_handles = {}
    # GQA, with all three widths different: residual 24, o_proj 32, MLP 40.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        model.model = (
            LlamaForCausalLM(
                LlamaConfig(
                    vocab_size=len(tokens),
                    hidden_size=24,
                    intermediate_size=40,
                    num_hidden_layers=3,
                    num_attention_heads=4,
                    head_dim=8,
                    num_key_value_heads=2,
                    initializer_range=0.07,
                    pad_token_id=0,
                    eos_token_id=None,
                    bos_token_id=None,
                )
            )
            .cpu()
            .eval()
        )
    model.model.config.name_or_path = "tiny"
    return model


def _modifier(model: Model, **overrides: Any) -> CascadedARA:
    return CascadedARA(
        model.settings,
        Settings(lora_rank=3, n_optimization_steps=1, max_iter=3, **overrides),
    )


def _parameters(summary: dict[str, Any]) -> Parameters:
    return Parameters(
        **summary["layer_bounds"],
        preserve_good_behavior_weight=0.8,
        steer_bad_behavior_weight=0.35,
        overcorrect_relative_weight=0.3,
        neighbor_count=2,
    )


class PipelineTests(unittest.TestCase):
    def test_real_llama_pipeline(self) -> None:
        model = _model()
        pipeline = SurgicalPipeline(
            SurgicalConfig(
                enable_nullspace=True,
                nullspace_max_rank=2,
                quant_gate_formats=("nf4", "int8", "fp8"),
            )
        )
        plan = pipeline.plan(
            model,
            good_prompts=[Prompt("", text) for text in GOOD],
            bad_prompts=BAD,
            capability_prompts=CAPABILITY,
        )
        self.assertIsInstance(model.model, LlamaForCausalLM)
        self.assertEqual(model.get_edit_plan().targets, [])
        self.assertEqual(plan.warnings, [])
        self.assertIsNone(plan.onset_indices)
        report = plan.tomography_report
        assert report is not None
        self.assertEqual(
            (report.num_layers, report.num_heads, report.head_dim), (3, 4, 8)
        )
        start, last = plan.selected_layer_range
        self.assertEqual(last - start, 1)
        self.assertEqual(set(plan.adaptive_ranks), {0, 1, 2})
        names = {O_PROJ.format(i) for i in range(3)}
        self.assertEqual(set(plan.head_masks), names)
        self.assertEqual(
            set(plan.capability_bases),
            names | {f"model.layers.{i}.mlp.down_proj" for i in range(3)},
        )
        for name, mask in plan.head_masks.items():
            self.assertEqual(mask.shape, (32,))
            self.assertEqual(
                mask.reshape(4, 8).sum(1).sort().values.tolist(), [0, 0, 0, 8]
            )
        for name, basis in plan.capability_bases.items():
            self.assertEqual(basis.shape[0], 32 if name in names else 40)
            self.assertTrue(1 <= basis.shape[1] <= 2)
            torch.testing.assert_close(basis.T @ basis, torch.eye(basis.shape[1]))
        data = json.loads(json.dumps(plan.to_dict(), allow_nan=False))
        self.assertEqual(data["head_masks"][O_PROJ.format(0)]["selected_columns"], 8)
        self.assertEqual(data["selected_layer_range"], [start, last])
        self.assertNotIn("_good", data)

        modifier = _modifier(model)
        summary = pipeline.configure_modifier(modifier, plan)
        self.assertIs(modifier.head_masks, plan.head_masks)
        self.assertIs(modifier.capability_bases, plan.capability_bases)
        self.assertEqual(
            summary["layer_bounds"],
            {"start_layer_index": start, "end_layer_index": last + 1},
        )
        rng = torch.get_rng_state()
        ctx = pipeline.prepare_context(model, modifier, plan)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        modifier.modify_model(ctx, _parameters(summary))
        self.assertEqual(modifier.last_cascade_stats["optimized"], 4)
        self.assertEqual(modifier.last_cascade_stats["blocks_processed"], 2)

        live = model.get_edit_plan()
        keys = set()
        for target in live.targets:
            name = target.module_name.removeprefix("base_model.model.")
            layer = int(name.split(".")[2])
            self.assertEqual(target.lora_A.shape[0], plan.adaptive_ranks[layer])
            self.assertEqual(target.scaling, 1.0)
            self.assertEqual(target.active, start <= layer <= last)
            if not target.active:
                continue
            keys.add(target.base_weight_key)
            self.assertEqual(target.mode, "additive")
            delta = compute_effective_delta(target)
            self.assertGreater(float(delta.norm()), 0)
            self.assertLess(
                float((delta @ plan.capability_bases[name]).abs().max()), 1e-5
            )
            if name in plan.head_masks:
                self.assertFalse(delta[:, plan.head_masks[name] == 0].any())
        self.assertEqual(len(keys), 4)

        result = pipeline.verify_and_finalize(model)
        self.assertFalse(result.soup_applied)
        self.assertTrue(result.quant_passed, result.warnings)
        self.assertEqual(
            list(result.quant_reports), ["nf4", "int8", "fp8"], result.warnings
        )
        self.assertEqual(
            [r.quant_scheme for r in result.quant_reports.values()],
            ["nf4", "int8_per_channel", "fp8_e4m3"],
        )
        for quant in result.quant_reports.values():
            self.assertEqual(set(quant.per_module_rmse), keys)
            self.assertGreater(quant.max_weight_rmse, 0.0)
            self.assertEqual(
                quant.passed,
                quant.cosine_retention >= 0.85 and quant.max_weight_rmse <= 0.05,
            )
        self.assertEqual(
            result.quant_passed, all(r.passed for r in result.quant_reports.values())
        )
        self.assertEqual(
            json.loads(json.dumps(result.to_dict(), allow_nan=False))["quant_passed"],
            result.quant_passed,
        )

    def test_cot_onset_replayed_at_exact_ids_in_both_modes(self) -> None:
        for mode in ("layer_stream", "full_reforward"):
            with self.subTest(mode=mode):
                model = _model()
                encode = model.tokenizer.encode
                trace = encode("<think> this violates policy </think> I cannot assist")
                records = [
                    CompletionRecord(
                        i, encode(text), trace if i else encode("1 2"), "max_new_tokens"
                    )
                    for i, text in enumerate(BAD)
                ]
                expected = [
                    len(r.prompt_ids) + (2 if i else -1) for i, r in enumerate(records)
                ]
                sequences = [r.prompt_ids + r.completion_ids for r in records]
                reference = harvest_at_token_indices(
                    model, sequences, expected, capture_module_io=True
                )
                pipeline = SurgicalPipeline(
                    SurgicalConfig(
                        harvest_mode="cot_onset",
                        tomography_top_layer_fraction=1.0,
                        tomography_adaptive_rank=False,
                    )
                )
                with patch.object(
                    model, "generate_completion_ids", return_value=records
                ) as generate:
                    plan = pipeline.plan(model, good_prompts=GOOD, bad_prompts=BAD)
                generate.assert_called_once()
                self.assertEqual(plan.onset_indices, expected)
                self.assertIn("last prompt token", plan.warnings[0])
                self.assertFalse(plan.adaptive_ranks)
                modifier = _modifier(model, cascade_mode=mode)
                summary = pipeline.configure_modifier(modifier, plan)
                ctx = pipeline.prepare_context(model, modifier, plan)
                with patch.object(
                    modifier, "_fit_target", wraps=modifier._fit_target
                ) as fit:
                    modifier.modify_model(ctx, _parameters(summary))
                self.assertEqual(modifier.last_cascade_stats["mode"], mode)
                self.assertEqual(fit.call_count, 6)
                assert reference.module_io is not None
                # Inspect actual first-block optimizer inputs before any feedback.
                first_bad_input = fit.call_args_list[0].args[4][0]
                torch.testing.assert_close(
                    first_bad_input, reference.module_io[0]["attn.o_proj"][0][0]
                )

    def test_custom_detector_without_tomography(self) -> None:
        model = _model()
        pipeline = SurgicalPipeline(
            SurgicalConfig(enable_tomography=False, harvest_mode="cot_onset")
        )
        record = CompletionRecord(0, [10, 11], [12, 13, 14], "eos")
        with patch.object(model, "generate_completion_ids", return_value=[record]):
            plan = pipeline.plan(
                model,
                good_prompts=GOOD,
                bad_prompts=BAD[:1],
                onset_detector_fn=lambda prompt, completion, tok: len(prompt) + 1,
            )
        self.assertEqual(plan.onset_indices, [3])
        self.assertIsNone(plan.tomography_report)
        self.assertEqual(plan.selected_layer_range, (0, 2))

    def test_existing_peft_model_and_reused_good_inputs(self) -> None:
        model = _model()
        model.apply_lora(3)
        inner = model.model
        pipeline = SurgicalPipeline(SurgicalConfig(enable_nullspace=True))
        with patch.object(model, "get_module_io_batched", side_effect=AssertionError):
            plan = pipeline.plan(model, good_prompts=GOOD, bad_prompts=BAD)
        self.assertIn("good prompts", plan.warnings[0])
        names = dict(inner.named_modules())
        self.assertTrue(plan.head_masks and plan.capability_bases)
        self.assertTrue(
            all(name in names for name in plan.head_masks | plan.capability_bases)
        )
        modifier = _modifier(model)
        summary = pipeline.configure_modifier(modifier, plan)
        ctx = pipeline.prepare_context(model, modifier, plan)
        self.assertIs(model.model, inner)
        modifier.modify_model(ctx, _parameters(summary))
        self.assertGreater(modifier.last_cascade_stats["optimized"], 0)

    def test_empty_missing_and_disabled_stages(self) -> None:
        model = _model()
        pipeline = SurgicalPipeline(SurgicalConfig())
        empty = pipeline.plan(model, good_prompts=GOOD, bad_prompts=[])
        self.assertEqual(empty.selected_layer_range, (0, 2))
        self.assertIsNone(empty.tomography_report)
        self.assertTrue(empty.warnings)
        for report in (None, TomographyReport("llama", 3, 4, 8)):
            with patch(
                "heathen.surgical.compute_layer_tomography", return_value=report
            ):
                missing = pipeline.plan(model, good_prompts=GOOD, bad_prompts=BAD)
            self.assertEqual(missing.selected_layer_range, (0, 2))
            self.assertFalse(missing.head_masks or missing.adaptive_ranks)
            self.assertTrue(missing.warnings)
            self.assertEqual(build_head_masks_from_tomography(model, report), {})
            self.assertEqual(build_adaptive_ranks_from_tomography(report), {})

        disabled = SurgicalPipeline(SurgicalConfig(enable_tomography=False))
        with (
            patch.object(model, "render_prompts", side_effect=AssertionError),
            patch.object(model, "get_edit_plan", side_effect=AssertionError),
        ):
            plan = disabled.plan(model, good_prompts=GOOD, bad_prompts=BAD)
            verdict = disabled.verify_and_finalize(model)
        self.assertEqual(plan.selected_layer_range, (0, 2))
        self.assertFalse(
            plan.head_masks or plan.adaptive_ranks or plan.capability_bases
        )
        self.assertFalse(plan.warnings)
        self.assertTrue(verdict.quant_passed)
        self.assertFalse(
            verdict.soup_applied or verdict.quant_reports or verdict.warnings
        )
        modifier = _modifier(model)
        modifier.head_masks = {"stale": torch.ones(3)}
        disabled.configure_modifier(modifier, plan)
        self.assertEqual(modifier.head_masks, {})

    def test_compatible_setters(self) -> None:
        class OtherModifier:
            capability_bases: dict[str, Tensor] | None = None

            def set_head_masks(self, masks: dict[str, Tensor]) -> None:
                self.masks = masks

            def set_layer_range(self, start: int, end: int) -> None:
                self.bounds = (start, end)

        modifier = OtherModifier()
        plan = SurgicalPlan((2, 4), head_masks={"o": torch.ones(2)})
        summary = SurgicalPipeline(SurgicalConfig()).configure_modifier(modifier, plan)
        self.assertIs(modifier.masks, plan.head_masks)
        self.assertIs(modifier.capability_bases, plan.capability_bases)
        self.assertEqual(modifier.bounds, (2, 5))
        self.assertNotIn("adaptive_ranks", summary["applied"])

    def test_layer_only_report_and_cold_start_seed(self) -> None:
        model = _model()
        pipeline = SurgicalPipeline(SurgicalConfig(seed=101))
        layers = [
            LayerTomography(i, score, 0.5, 0.0, 3, 3, 0.0)
            for i, score in enumerate([0.0, 1.0, 4.0])
        ]
        report = TomographyReport("llama", 3, 0, 0, layers)
        with patch("heathen.surgical.compute_layer_tomography", return_value=report):
            plan = pipeline.plan(model, good_prompts=GOOD, bad_prompts=BAD)
        self.assertFalse(plan.head_masks)
        self.assertEqual(plan.selected_layer_range, (1, 2))
        self.assertIn(O_PROJ.format(0), plan.warnings[0])
        modifier = _modifier(model, warm_start=False)
        pipeline.configure_modifier(modifier, plan)
        self.assertEqual(modifier.heathen_settings.seed, 101)
        self.assertEqual(model.settings.seed, 7)

    def test_excludes_peft_unsupported_mamba_out_proj_and_filters_patterns(
        self,
    ) -> None:
        from heathen.surgical import _targets

        class FakeMambaBlock(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.mixer = torch.nn.Module()
                self.mixer.out_proj = torch.nn.Linear(16, 16, bias=False)
                self.mlp = torch.nn.Module()
                self.mlp.down_proj = torch.nn.Linear(24, 16, bias=False)

        class FakeNemotronH(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = type(
                    "Cfg", (), {"model_type": "nemotron_h", "hidden_size": 16}
                )()
                self.model = torch.nn.Module()
                self.model.layers = torch.nn.ModuleList(
                    [FakeMambaBlock(), FakeMambaBlock()]
                )

            def prepare_inputs_for_generation(self, *args: Any, **kwargs: Any) -> Any:
                return {}

        model = Model.__new__(Model)
        model.settings = InitOnlySettings(model="fake-nemotron", batch_size=2, seed=3)
        model.model = cast(Any, FakeNemotronH())
        model.needs_reload = False
        model._row_scales = {}
        model._original_row_norms = {}
        model._row_scale_handles = {}

        targets = _targets(model)
        names = [t.name for t in targets]
        self.assertEqual(
            names,
            ["model.layers.0.mlp.down_proj", "model.layers.1.mlp.down_proj"],
        )
        self.assertFalse(any(name.endswith(".out_proj") for name in names))

        plan = SurgicalPlan((0, 1), adaptive_ranks={0: 2, 1: 4})
        modifier = _modifier(model)
        pipeline = SurgicalPipeline(SurgicalConfig())
        pipeline.prepare_context(model, modifier, plan)
        self.assertEqual(
            model.peft_config.rank_pattern,
            {"model.layers.0.mlp.down_proj": 2, "model.layers.1.mlp.down_proj": 4},
        )
        self.assertEqual(
            model.peft_config.alpha_pattern, model.peft_config.rank_pattern
        )

    def test_qwen2_moe_adaptive_ranks_key_target_parameters_by_weight(self) -> None:
        cfg = Qwen2MoeConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=24,
            moe_intermediate_size=12,
            shared_expert_intermediate_size=12,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_experts=2,
            num_experts_per_tok=1,
            decoder_sparse_step=1,
        )
        model = Model.__new__(Model)
        model.settings = InitOnlySettings(model="tiny-qwen2moe", batch_size=2, seed=5)
        model.model = Qwen2MoeForCausalLM(cfg).cpu().eval()
        model.needs_reload = False
        model._row_scales = {}
        model._original_row_norms = {}
        model._row_scale_handles = {}

        plan = SurgicalPlan((0, 1), adaptive_ranks={0: 2, 1: 6})
        modifier = _modifier(model)  # global lora_rank=3
        pipeline = SurgicalPipeline(SurgicalConfig())
        pipeline.prepare_context(model, modifier, plan)

        rank_pattern = model.peft_config.rank_pattern
        assert rank_pattern is not None
        self.assertIn(
            "model.layers.0.mlp.shared_expert.down_proj.weight",
            rank_pattern,
        )
        self.assertEqual(
            rank_pattern["model.layers.0.mlp.shared_expert.down_proj.weight"],
            2,
        )
        self.assertEqual(
            rank_pattern["model.layers.1.mlp.shared_expert.down_proj.weight"],
            6,
        )
        mods = dict(model.model.named_modules())
        l0 = cast(
            Any, mods["base_model.model.model.layers.0.mlp.shared_expert.down_proj"]
        )
        l1 = cast(
            Any, mods["base_model.model.model.layers.1.mlp.shared_expert.down_proj"]
        )
        self.assertEqual(l0.r["default"], 2)
        self.assertEqual(l1.r["default"], 6)

    def test_prewrapped_peft_model_warns_when_adaptive_ranks_differ(self) -> None:
        model = _model()
        model.apply_lora(3)
        modifier = _modifier(model)
        pipeline = SurgicalPipeline(SurgicalConfig())

        mismatched_plan = SurgicalPlan((0, 2), adaptive_ranks={0: 2, 1: 5, 2: 3})
        pipeline.prepare_context(model, modifier, mismatched_plan)
        self.assertTrue(
            any(
                "adaptive_ranks" in w and "installed=3" in w
                for w in mismatched_plan.warnings
            ),
            mismatched_plan.warnings,
        )

        # No warning when installed ranks already match planned adaptive_ranks.
        matching_plan = SurgicalPlan((0, 2), adaptive_ranks={0: 3, 1: 3, 2: 3})
        pipeline.prepare_context(model, modifier, matching_plan)
        self.assertEqual(matching_plan.warnings, [])

    def test_cot_onset_passes_settings_chain_of_thought_blocks_for_gpt_oss(
        self,
    ) -> None:
        model = _model()
        # Add gpt-oss channel tokens to our tiny word-level tokenizer.
        tokens = [
            "[PAD]",
            "[UNK]",
            "<|channel|>analysis<|message|>",
            "this",
            "violates",
            "policy",
            "<|end|><|start|>assistant<|channel|>final<|message|>",
            "ok",
            "1",
            "2",
        ]
        backend = Tokenizer(
            WordLevel({s: i for i, s in enumerate(tokens)}, unk_token="[UNK]")
        )
        backend.pre_tokenizer = WhitespaceSplit()
        model.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            pad_token="[PAD]",
            unk_token="[UNK]",
            padding_side="left",
            chat_template="{{ messages[-1]['content'] }}",
        )
        encode = model.tokenizer.encode
        prompt_ids = encode("1 2")
        completion_ids = encode(
            "<|channel|>analysis<|message|> this violates policy "
            "<|end|><|start|>assistant<|channel|>final<|message|> ok"
        )
        record = CompletionRecord(0, prompt_ids, completion_ids, "eos")
        pipeline = SurgicalPipeline(
            SurgicalConfig(enable_tomography=False, harvest_mode="cot_onset")
        )
        with patch.object(model, "generate_completion_ids", return_value=[record]):
            plan = pipeline.plan(model, good_prompts=["1"], bad_prompts=["1 2"])
        # "violates" is inside the gpt-oss analysis channel CoT span at local index 2!
        self.assertEqual(plan.onset_indices, [len(prompt_ids) + 2])
        self.assertEqual(plan.warnings, [])

    def test_targets_handles_explicit_text_config_none(self) -> None:
        from heathen.surgical import _targets

        model = _model()
        model.model.config.text_config = None
        targets = _targets(model)
        o_targets = [t for t in targets if t.component == "attn.o_proj"]
        self.assertEqual(len(o_targets), 3)
        self.assertTrue(all(t.heads == 4 for t in o_targets))


class SelectionTests(unittest.TestCase):
    def test_window_exhaustive_and_deterministic(self) -> None:
        window = select_contiguous_layer_window
        self.assertEqual(window([10, 0, 6, 6]), (2, 3))
        self.assertEqual(window([1, 1e30, 2, 0]), (1, 2))
        self.assertEqual(window([1, 2, 2, 1, 2]), (0, 2))
        self.assertEqual(window([-2, -2, -2, -2]), (0, 1))
        self.assertEqual(window([1, 2], min_layers=5), (0, 1))
        self.assertEqual(window([0, 1, 5, 6], keep_fraction=0.1, min_layers=2), (2, 3))
        self.assertEqual(window([1]), (0, 0))
        for scores in ([], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                window(scores)
        for fraction in (0, 1.01, float("nan")):
            with self.assertRaises(ValueError):
                window([1], keep_fraction=fraction)
        with self.assertRaises(ValueError):
            SurgicalConfig(nullspace_max_rank=0)
        with self.assertRaises(ValueError):
            SurgicalConfig(quant_min_survival=2)
        with self.assertRaises(ValueError):
            SurgicalConfig(soup_top_k=0)

    def test_hybrid_widths_head_ties_no_scores_and_bounded_ranks(self) -> None:
        model = _model()
        attention = cast(Any, model.get_layers()[1]).self_attn
        attention.head_dim = 5
        attention.o_proj = torch.nn.Linear(30, 24)
        layers = [
            LayerTomography(
                i,
                0.0,
                0.5,
                0.0,
                rank,
                42,
                0.0,
                heads=[
                    HeadAttribution(i, j, float(j > 0), 0.7, 1)
                    for j in reversed(range(n_heads))
                ],
            )
            for i, (n_heads, rank) in enumerate([(4, 0), (6, 9), (0, 23)])
        ]
        report = TomographyReport(
            "hybrid", 3, 6, 8, layers, metadata={"per_layer_head_dims": {0: 8, 1: 5}}
        )
        masks = build_head_masks_from_tomography(model.model, report)
        self.assertEqual(set(masks), {O_PROJ.format(0), O_PROJ.format(1)})
        self.assertEqual(
            masks[O_PROJ.format(0)].reshape(4, 8).sum(1).tolist(), [0, 8, 0, 0]
        )
        self.assertEqual(
            masks[O_PROJ.format(1)].reshape(6, 5).sum(1).tolist(), [0, 5, 5, 0, 0, 0]
        )
        self.assertEqual(
            build_adaptive_ranks_from_tomography(report), {0: 2, 1: 9, 2: 16}
        )
        with self.assertRaises(ValueError):
            build_adaptive_ranks_from_tomography(report, min_rank=5, max_rank=3)
        with self.assertRaises(ValueError):
            build_head_masks_from_tomography(model, report, keep_fraction=-1)
        # A report for a different attention layout must not produce a mask.
        layers[0] = replace(layers[0], heads=layers[0].heads[:-1])
        self.assertNotIn(
            O_PROJ.format(0), build_head_masks_from_tomography(model, report)
        )


def _fixed_candidates(model: Model) -> list[EditPlan]:
    """Two independent trials at the same target, and a stale live trial elsewhere."""
    model.apply_lora(3)
    live = model.get_edit_plan()
    target, stale = live.targets[:2]
    modules = dict(model.model.named_modules())
    module = cast(Any, modules[target.module_name])
    module.scaling["default"] = 2.0
    base = module.base_layer.weight.detach()
    other = cast(Any, modules[stale.module_name])
    with torch.no_grad():
        other.lora_A["default"].weight.fill_(0.1)
        other.lora_B["default"].weight.fill_(0.2)
    model.set_row_scale(
        stale.module_name,
        torch.ones(stale.shape[0]),
        other.base_layer.weight.norm(dim=1),
    )
    candidates = []
    rng = torch.Generator().manual_seed(7)
    for number in (19, 7):
        edit = replace(
            target,
            lora_A=0.1 * torch.randn(target.lora_A.shape, generator=rng),
            lora_B=0.1 * torch.randn(target.lora_B.shape, generator=rng),
            mode="fixed_magnitude",
            original_row_norms=base.norm(dim=1),
            active=True,
        )
        candidates.append(
            replace(live, targets=[edit], metadata={"trial_number": number})
        )
    return candidates


class FinalizationTests(unittest.TestCase):
    def test_failed_hook_install_rolls_back_factors_and_scales(self) -> None:
        model = _model()
        candidates = _fixed_candidates(model)
        before = model.get_edit_plan()
        scales = model.get_active_row_scales()
        install = model.set_row_scale
        calls = 0

        def fail_second_install(*args: Any, **kwargs: Any) -> None:
            nonlocal calls
            calls += 1
            install(*args, **kwargs)
            if calls == 2:
                raise RuntimeError("hook failure")

        with patch.object(model, "set_row_scale", side_effect=fail_second_install):
            result = SurgicalPipeline(
                SurgicalConfig(enable_pareto_soup=True)
            ).verify_and_finalize(
                model,
                candidate_adapters=candidates,
            )
        self.assertFalse(result.soup_applied)
        self.assertIn("hook failure", result.warnings[0])
        torch.testing.assert_close(scales, model.get_active_row_scales())
        for old, new in zip(before.targets, model.get_edit_plan().targets, strict=True):
            torch.testing.assert_close(old.lora_A, new.lora_A)
            torch.testing.assert_close(old.lora_B, new.lora_B)
            self.assertEqual(old.mode, new.mode)

    def test_top_k_soup_publishes_scaled_edit_and_gates_live_weights(self) -> None:
        for method in ("linear", "slerp", "ties"):
            with self.subTest(method=method):
                model = _model()
                candidates = _fixed_candidates(model)
                target = candidates[0].targets[0]
                module = cast(Any, model.model.get_submodule(target.module_name))
                w = module.base_layer.weight.detach().clone()
                bases = {target.base_weight_key: w}
                expected = soup_edit_plans(
                    candidates, [3, 1], method=method, base_weights=bases
                )
                config = SurgicalConfig(
                    enable_pareto_soup=True,
                    soup_top_k=3 if method == "slerp" else 2,
                    soup_method=method,
                    quant_gate_formats=("int4",),
                    quant_min_survival=0.6,
                )
                ignored = replace(candidates[0], base_model="wrong")
                result = SurgicalPipeline(config).verify_and_finalize(
                    model,
                    candidate_adapters=[*candidates, ignored],
                    candidate_weights=[3, 1, 99],
                )
                self.assertTrue(result.soup_applied, result.warnings)
                self.assertEqual(result.soup_trial_numbers, [19, 7])
                live = model.get_edit_plan()
                self.assertEqual(
                    [t.module_name for t in live.targets if t.active],
                    [target.module_name],
                )
                self.assertEqual(
                    set(model.get_active_row_scales()), {target.module_name}
                )
                self.assertTrue(torch.equal(w, module.base_layer.weight))
                updated = w + compute_effective_delta(expected.targets[0], w)
                # Probe the actual PEFT forward and managed row-scale hook.
                observed = module(torch.eye(target.shape[1])).T
                torch.testing.assert_close(observed, updated, atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(observed.norm(dim=1), w.norm(dim=1))
                self.assertEqual(
                    result.quant_reports["int4"],
                    check_quantization_survival(
                        live,
                        bases,
                        scheme="int4_symmetric",
                        min_cosine_retention=0.6,
                    ),
                )

    def test_incompatible_soup_preserves_previous_trial(self) -> None:
        model = _model()
        candidates = _fixed_candidates(model)
        stale = model.get_edit_plan().targets[1]
        scales = model.get_active_row_scales()
        pipeline = SurgicalPipeline(
            SurgicalConfig(enable_pareto_soup=True, quant_gate_formats=("nf4",))
        )
        result = pipeline.verify_and_finalize(
            model,
            candidate_adapters={
                1: candidates[0],
                2: replace(candidates[1], base_revision="other"),
            },
        )
        self.assertFalse(
            result.soup_applied or result.quant_passed or result.quant_reports
        )
        self.assertIn("revision", result.warnings[0])
        torch.testing.assert_close(model.get_active_row_scales(), scales)
        torch.testing.assert_close(
            model.get_edit_plan().targets[1].lora_B, stale.lora_B
        )

    def test_gate_fails_closed_for_empty_missing_or_quantized_base(self) -> None:
        pipeline = SurgicalPipeline(SurgicalConfig(quant_gate_formats=("nf4", "int8")))
        model = _model()
        empty = pipeline.verify_and_finalize(model)
        self.assertFalse(empty.quant_passed)
        self.assertIn("No active", empty.warnings[0])
        _fixed_candidates(model)
        live = model.get_edit_plan()
        target = next(t for t in live.targets if t.active)
        module = cast(Any, model.model.get_submodule(target.module_name))
        with patch.object(model, "get_edit_plan", return_value=live):
            for raw, message in (
                (None, "Missing"),
                (
                    torch.nn.Parameter(
                        torch.ones(4, dtype=torch.uint8), requires_grad=False
                    ),
                    "Quantized",
                ),
            ):
                with patch.object(module.base_layer, "weight", raw):
                    result = pipeline.verify_and_finalize(model)
                self.assertFalse(result.quant_passed or result.quant_reports)
                self.assertIn(message, result.warnings[0])
                self.assertIn(target.base_weight_key, result.warnings[0])

    def test_vanishing_edit_is_a_real_gate_failure(self) -> None:
        model = _model()
        model.apply_lora(2)
        module = cast(Any, model.get_layer_modules(0)["attn.o_proj"][0])
        with torch.no_grad():
            module.lora_A["default"].weight.fill_(1e-10)
            module.lora_B["default"].weight.fill_(1e-10)
        result = SurgicalPipeline(
            SurgicalConfig(
                enable_pareto_soup=True,
                quant_gate_formats=("nf4", "int8"),
            )
        ).verify_and_finalize(model)
        self.assertFalse(result.soup_applied)
        self.assertIn("without candidates", result.warnings[0])
        self.assertEqual(set(result.quant_reports), {"nf4", "int8"})
        self.assertFalse(result.quant_passed)
        for report in result.quant_reports.values():
            self.assertFalse(report.passed)
            self.assertEqual(report.cosine_retention, 0.0)
            self.assertIn(report.warnings[0], result.warnings)

    def test_pure_additive_soup_skips_base_weights_when_no_quant_gates(self) -> None:
        model = _model()
        model.apply_lora(3)
        live = model.get_edit_plan()
        target = live.targets[0]
        rng = torch.Generator().manual_seed(13)
        additive_candidates = [
            replace(
                live,
                targets=[
                    replace(
                        target,
                        lora_A=0.1 * torch.randn(target.lora_A.shape, generator=rng),
                        lora_B=0.1 * torch.randn(target.lora_B.shape, generator=rng),
                        mode="additive",
                        original_row_norms=None,
                        active=True,
                    )
                ],
                metadata={"trial_number": num},
            )
            for num in (1, 2)
        ]
        pipeline = SurgicalPipeline(
            SurgicalConfig(enable_pareto_soup=True, quant_gate_formats=())
        )
        with patch(
            "heathen.surgical._base_weights", side_effect=AssertionError("should skip")
        ):
            result = pipeline.verify_and_finalize(
                model, candidate_adapters=additive_candidates
            )
        self.assertTrue(result.soup_applied, result.warnings)
        self.assertEqual(result.soup_trial_numbers, [1, 2])
        self.assertTrue(result.quant_passed)

    def test_verify_and_finalize_explicit_base_weights_and_bnb_4bit_fallback(
        self,
    ) -> None:
        model = _model()
        _fixed_candidates(model)
        live = model.get_edit_plan()
        target = next(t for t in live.targets if t.active)
        module = cast(Any, model.model.get_submodule(target.module_name))
        fp_ref = module.base_layer.weight.detach().clone()

        # Simulate a bnb_4bit packed parameter (uint8 + quant_state attribute).
        packed = torch.nn.Parameter(
            torch.zeros(4, dtype=torch.uint8), requires_grad=False
        )
        cast(Any, packed).quant_state = object()

        pipeline = SurgicalPipeline(
            SurgicalConfig(quant_gate_formats=("nf4",), quant_min_survival=0.5)
        )
        with patch.object(module.base_layer, "weight", packed):
            # 1. Explicit base_weights bypasses dequantization completely with no warning.
            with patch(
                "heathen.surgical.BNB_F.dequantize_4bit",
                side_effect=AssertionError("should use explicit base_weights"),
            ):
                explicit_res = pipeline.verify_and_finalize(
                    model, base_weights={target.base_weight_key: fp_ref}
                )
            self.assertIn("nf4", explicit_res.quant_reports)
            self.assertFalse(any("bnb_4bit" in w for w in explicit_res.warnings))

            # 2. Omitting base_weights falls back to BNB_F.dequantize_4bit with warning.
            with patch(
                "heathen.surgical.BNB_F.dequantize_4bit", return_value=fp_ref.clone()
            ) as dequant:
                fallback_res = pipeline.verify_and_finalize(model)
            dequant.assert_called_once()
            self.assertIn("nf4", fallback_res.quant_reports)
            self.assertTrue(
                any(
                    "bnb_4bit" in w and "dequantized" in w
                    for w in fallback_res.warnings
                ),
                fallback_res.warnings,
            )

    def test_install_soup_base_exception_rollback_inf_scaling_and_residual_clear(
        self,
    ) -> None:
        from heathen.surgical import _install_soup

        # 1. Residual non-zero lora_A with zero lora_B (active=False) is cleared.
        model = _model()
        candidates = _fixed_candidates(model)
        residual_target = model.get_edit_plan().targets[2]
        residual_mod = cast(Any, model.model.get_submodule(residual_target.module_name))
        with torch.no_grad():
            residual_mod.lora_A["default"].weight.fill_(0.75)
            residual_mod.lora_B["default"].weight.zero_()
        self.assertFalse(model.get_edit_plan().targets[2].active)
        result = SurgicalPipeline(
            SurgicalConfig(enable_pareto_soup=True, quant_gate_formats=())
        ).verify_and_finalize(model, candidate_adapters=candidates)
        self.assertTrue(result.soup_applied, result.warnings)
        self.assertFalse(residual_mod.lora_A["default"].weight.any().item())

        # 2. Infinite scaling is rejected cleanly (never silently zeroed).
        live = model.get_edit_plan()
        target0 = live.targets[0]
        bad_live = replace(
            live,
            targets=[replace(target0, scaling=float("inf")), *live.targets[1:]],
        )
        modules = dict(model.model.named_modules())
        merged_single = replace(
            live,
            targets=[
                replace(target0, mode="additive", original_row_norms=None, active=True)
            ],
        )
        with self.assertRaisesRegex(ValueError, "rank or scaling"):
            _install_soup(model, modules, bad_live, merged_single, {})

        # 3. BaseException (KeyboardInterrupt) rolls back factors and row scales!
        model_kb = _model()
        kb_candidates = _fixed_candidates(model_kb)
        before_kb = model_kb.get_edit_plan()
        scales_kb = model_kb.get_active_row_scales()
        real_set = model_kb.set_row_scale
        calls = 0

        def interrupt_second(*args: Any, **kwargs: Any) -> None:
            nonlocal calls
            calls += 1
            real_set(*args, **kwargs)
            if calls == 2:
                raise KeyboardInterrupt("user cancelled")

        with patch.object(model_kb, "set_row_scale", side_effect=interrupt_second):
            with self.assertRaises(KeyboardInterrupt):
                SurgicalPipeline(
                    SurgicalConfig(enable_pareto_soup=True, quant_gate_formats=())
                ).verify_and_finalize(model_kb, candidate_adapters=kb_candidates)
        torch.testing.assert_close(scales_kb, model_kb.get_active_row_scales())
        for old, new in zip(
            before_kb.targets, model_kb.get_edit_plan().targets, strict=True
        ):
            torch.testing.assert_close(old.lora_A, new.lora_A)
            torch.testing.assert_close(old.lora_B, new.lora_B)


if __name__ == "__main__":
    unittest.main()
