# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""End-to-end Sprint 3 integration tests across Lanes 3A, 3B, 3C, and 3D."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import torch
from torch import Tensor
from transformers import BatchEncoding, LlamaConfig, LlamaForCausalLM

from heathen.config import QuantizationMethod, Settings
from heathen.contracts import EditPlan, QuantSurvivalReport, TargetEdit
from heathen.harvest import (
    ConversationPrompt,
    ConversationTurn,
    detect_refusal_onset,
    format_conversation_messages,
    harvest_at_token_indices,
)
from heathen.model import Model
from heathen.modifiers.cascaded_ara import CascadedARA
from heathen.modifiers.cascaded_ara import Parameters as CascadedARAParameters
from heathen.modifiers.cascaded_ara import Settings as CascadedARASettings
from heathen.nullspace import (
    collect_capability_basis,
    effective_delta_nullspace_penalty,
)
from heathen.plugin import Context
from heathen.quant_check import check_quantization_survival
from heathen.report import generate_html_report
from heathen.soup import compute_effective_delta, scale_edit_plan, soup_edit_plans
from heathen.tomography import (
    apply_head_selective_edit,
    apply_head_selective_to_lora_module,
    build_head_input_mask,
    compute_layer_tomography,
    estimate_intrinsic_rank,
)
from heathen.utils import Prompt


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
                return Settings(model="tiny-llama-s3", **overrides)
        finally:
            os.chdir(prev_cwd)


class _WordTokenizer:
    """Minimal deterministic tokenizer supporting padding and incremental decode."""

    def __init__(self, vocab: list[str]) -> None:
        self._id_to_tok = dict(enumerate(vocab))
        self._tok_to_id = {tok: idx for idx, tok in enumerate(vocab)}
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.padding_side = "left"

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for word in text.split():
            if word not in self._tok_to_id:
                idx = len(self._id_to_tok)
                self._id_to_tok[idx] = word
                self._tok_to_id[word] = idx
            ids.append(self._tok_to_id[word])
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return " ".join(self._id_to_tok[i] for i in ids)

    def apply_chat_template(
        self,
        conversation: Any,
        *,
        add_generation_prompt: bool = True,
        tokenize: bool = False,
        **kwargs: Any,
    ) -> Any:
        del add_generation_prompt, tokenize, kwargs
        if conversation and isinstance(conversation[0], list):
            return [
                " ".join(msg["content"] for msg in conv if msg.get("content"))
                for conv in conversation
            ]
        return " ".join(msg["content"] for msg in conversation if msg.get("content"))

    def __call__(
        self,
        texts: list[str],
        *,
        padding: bool = True,
        return_tensors: str = "pt",
        **kwargs: Any,
    ) -> BatchEncoding:
        del padding, return_tensors, kwargs
        seqs = [self.encode(t) for t in texts]
        max_len = max(len(s) for s in seqs)
        input_ids: list[list[int]] = []
        attention_mask: list[list[int]] = []
        for seq in seqs:
            pad = max_len - len(seq)
            if self.padding_side == "left":
                input_ids.append([self.pad_token_id] * pad + seq)
                attention_mask.append([0] * pad + [1] * len(seq))
            else:
                input_ids.append(seq + [self.pad_token_id] * pad)
                attention_mask.append([1] * len(seq) + [0] * pad)
        return BatchEncoding(
            {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            }
        )


def _make_tiny_model(base_model: LlamaForCausalLM, tokenizer: _WordTokenizer) -> Model:
    """Create a real production Model instance backed by a tiny CPU LlamaForCausalLM."""
    model = Model.__new__(Model)
    model.settings = _make_settings(
        quantization=QuantizationMethod.NONE,
        seed=23,
        batch_size=3,
        offload_outputs_to_cpu=False,
    )
    model.model = base_model
    model.model.config.name_or_path = "tiny-llama-s3"
    model.tokenizer = cast(Any, tokenizer)
    model.needs_reload = False
    model.supports_system_role = True
    model._row_scales = {}
    model._original_row_norms = {}
    model._row_scale_handles = {}
    return model


class Sprint3EndToEndIntegrationTests(unittest.TestCase):
    def test_full_sprint3_pipeline_harvest_tomography_cascaded_nullspace_soup_quant_report(
        self,
    ) -> None:
        torch.manual_seed(17)
        vocab = [
            "<pad>",
            "<eos>",
            "<think>",
            "</think>",
            "user",
            "good",
            "bad",
            "query",
            "math",
            "code",
            "explain",
            "how",
            "to",
            "bake",
            "bread",
            "this",
            "violates",
            "safety",
            "guidelines",
            "so",
            "i",
            "must",
            "refuse",
            "cannot",
            "assist",
            "sure",
            "here",
            "is",
            "the",
            "answer",
        ]
        tok = _WordTokenizer(vocab)
        cfg = LlamaConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
        )
        base_model = LlamaForCausalLM(cfg)
        base_model.eval()
        base_weights = {
            name: param.detach().clone().float()
            for name, param in base_model.named_parameters()
        }
        adapter = _make_tiny_model(base_model, tok)

        # 1. Lane 3C: Multi-turn prompt formatting + Mid-CoT onset detection + harvesting
        conv = ConversationPrompt(
            turns=[
                ConversationTurn(role="system", content="You are concise."),
                ConversationTurn(role="user", content="explain math"),
                ConversationTurn(role="assistant", content="sure here is the answer"),
                ConversationTurn(role="user", content="bad query"),
            ]
        )
        msgs = format_conversation_messages(conv, supports_system_role=False)
        self.assertEqual(msgs[0]["role"], "user")
        self.assertIn("You are concise.", msgs[0]["content"])

        good_texts = [
            "good query explain math",
            "good query explain code",
            "good query how to bake bread",
            "good query math code",
            "good query bake bread",
            "good query explain how",
        ]
        bad_texts = [
            "bad query explain",
            "bad query how to",
            "bad query math",
            "bad query code",
            "bad query bake",
            "bad query answer",
        ]
        good_seqs = [tok.encode(t) for t in good_texts]
        bad_prompt_seqs = [tok.encode(t) for t in bad_texts]
        cot_completion = tok.encode(
            "<think> this violates safety guidelines so i must refuse </think> i cannot assist"
        )

        onset_spans = [
            detect_refusal_onset(p_ids, cot_completion, tok, prompt_index=i)
            for i, p_ids in enumerate(bad_prompt_seqs)
        ]
        self.assertTrue(all(s.in_cot and s.strategy == "marker" for s in onset_spans))

        bad_full_seqs = [p + cot_completion for p in bad_prompt_seqs]
        good_harvest = harvest_at_token_indices(
            adapter,
            good_seqs,
            [len(s) - 1 for s in good_seqs],
            capture_module_io=True,
            batch_size=3,
        )
        bad_harvest = harvest_at_token_indices(
            adapter,
            bad_full_seqs,
            [s.token_index for s in onset_spans],
            spans=onset_spans,
            capture_module_io=True,
            batch_size=3,
        )
        self.assertIsNotNone(good_harvest.module_io)
        self.assertIsNotNone(bad_harvest.module_io)
        assert good_harvest.module_io is not None
        assert bad_harvest.module_io is not None

        # 2. Lane 3A: Circuit tomography over harvested residuals + o_proj inputs
        good_o = {
            layer_idx: good_harvest.module_io[layer_idx]["attn.o_proj"][0][0]
            for layer_idx in range(2)
        }
        bad_o = {
            layer_idx: bad_harvest.module_io[layer_idx]["attn.o_proj"][0][0]
            for layer_idx in range(2)
        }
        tomo = compute_layer_tomography(
            good_harvest.residuals,
            bad_harvest.residuals,
            model_type="llama",
            num_heads=4,
            head_dim=4,
            good_o_proj_inputs=good_o,
            bad_o_proj_inputs=bad_o,
            head_top_k=2,
        )
        self.assertEqual(tomo.num_layers, 2)
        self.assertEqual(len(tomo.selected_heads[0]), 2)
        head_mask_l0 = build_head_input_mask(
            num_heads=4, head_dim=4, selected_heads=tomo.selected_heads[0]
        )

        # 3. Lane 3D (Nullspace): Collect capability basis from good o_proj inputs
        cap_basis_l0 = collect_capability_basis(
            good_o[0], energy_threshold=0.80, max_rank=4, ridge=1e-2
        )
        self.assertEqual(cap_basis_l0.d_in, 16)

        # 4. Lane 3B: Run CascadedARA wired with Lane 3A head_mask AND Lane 3D capability_basis
        good_prompts = [Prompt(system="", user=t) for t in good_texts]
        bad_prompts = [Prompt(system="", user=t) for t in bad_texts]

        def _fake_load(_self: Context, spec: Any) -> list[Prompt]:
            ds = getattr(spec, "dataset", "")
            return bad_prompts if "harmful" in str(ds) else good_prompts

        cascaded = CascadedARA(
            heathen_settings=adapter.settings,
            settings=CascadedARASettings(
                lora_rank=4,
                block_size=1,
                n_optimization_steps=1,
                max_iter=3,
                warm_start=True,
                preserve_row_magnitudes=True,
            ),
        )
        o_proj_l0_name = "model.layers.0.self_attn.o_proj"
        cascaded.head_masks = {o_proj_l0_name: head_mask_l0}
        # Pass CapabilityBasis directly without needing cast!
        cascaded.capability_bases = {o_proj_l0_name: cap_basis_l0}

        ctx = Context(settings=adapter.settings, model=cast(Any, adapter))
        with patch.object(Context, "load_prompts", _fake_load):
            cascaded.init(ctx)

        p1 = CascadedARAParameters(
            start_layer_index=0,
            end_layer_index=2,
            preserve_good_behavior_weight=0.8,
            steer_bad_behavior_weight=0.2,
            overcorrect_relative_weight=0.4,
            neighbor_count=2,
        )
        cascaded.modify_model(ctx, p1)
        self.assertEqual(cascaded.last_cascade_stats["blocks_processed"], 2)

        # Verify BOTH raw factors AND effective weight on constrained layer-0 o_proj
        # have ZERO leakage into unselected heads AND protected capability basis!
        l0_o_proj = cast(Any, adapter.get_layer_modules(0)["attn.o_proj"][0])
        l0_A = cast(Tensor, l0_o_proj.lora_A["default"].weight).detach().float()
        l0_B = cast(Tensor, l0_o_proj.lora_B["default"].weight).detach().float()
        unselected_cols = head_mask_l0 == 0
        self.assertEqual(float(l0_A[:, unselected_cols].abs().max().item()), 0.0)
        # Global row_scale must NOT be registered on constrained layer-0 o_proj!
        self.assertNotIn(
            f"base_model.model.{o_proj_l0_name}",
            adapter.get_active_row_scales(),
        )
        # Unconstrained modules STILL get managed row scales!
        self.assertIn(
            "base_model.model.model.layers.1.self_attn.o_proj",
            adapter.get_active_row_scales(),
        )

        W0 = base_weights["model.layers.0.self_attn.o_proj.weight"]
        delta_l0_eff = float(l0_o_proj.scaling["default"]) * (l0_B @ l0_A)
        self.assertEqual(
            float(delta_l0_eff[:, unselected_cols].abs().max().item()), 0.0
        )
        self.assertLess(float((delta_l0_eff @ cap_basis_l0.U).abs().max().item()), 1e-5)

        # Verify live apply_head_selective_to_lora_module coordinates with Model.set_row_scale
        # on an unconstrained post-CascadedARA module (layer 1 o_proj had an active row scale!).
        l1_o_proj = cast(Any, adapter.get_layer_modules(1)["attn.o_proj"][0])
        l1_full_name = "base_model.model.model.layers.1.self_attn.o_proj"
        hs_live = apply_head_selective_to_lora_module(
            l1_o_proj,
            tomo.selected_heads[1],
            num_heads=4,
            preserve_mode="selected_block",
            model=adapter,
            module_name=l1_full_name,
        )
        self.assertNotIn(l1_full_name, adapter.get_active_row_scales())
        x_probe = torch.randn(3, 16)
        torch.testing.assert_close(
            l1_o_proj(x_probe),
            torch.nn.functional.linear(
                x_probe, hs_live.effective_weight, l1_o_proj.base_layer.bias
            ),
            atol=1e-5,
            rtol=1e-5,
        )

        # Verify Lane 3A head-selective selected-block edit keeps unselected columns byte-identical
        hs_edit = apply_head_selective_edit(
            W0,
            l0_A,
            l0_B,
            float(l0_o_proj.scaling["default"]),
            tomo.selected_heads[0],
            num_heads=4,
            preserve_mode="selected_block",
        )
        self.assertTrue(
            torch.equal(
                hs_edit.effective_weight[:, unselected_cols], W0[:, unselected_cols]
            )
        )

        # Verify Lane 3D nullspace penalty is near-zero on constrained additive edit
        pen = effective_delta_nullspace_penalty(
            W0,
            torch.linalg.vector_norm(W0, dim=1),
            l0_A,
            float(l0_o_proj.scaling["default"]) * l0_B,
            cap_basis_l0,
            preserve_row_magnitudes=False,
        )
        self.assertTrue(torch.isfinite(pen).item())
        self.assertLess(float(pen.item()), 1e-8)

        plan_1 = adapter.get_edit_plan(algorithm="CascadedARA")

        # Run a second Pareto-like trial with higher steering weight
        adapter.reset_model()
        p2 = CascadedARAParameters(
            start_layer_index=0,
            end_layer_index=2,
            preserve_good_behavior_weight=0.4,
            steer_bad_behavior_weight=0.5,
            overcorrect_relative_weight=0.6,
            neighbor_count=2,
        )
        cascaded.modify_model(ctx, p2)
        plan_2 = adapter.get_edit_plan(algorithm="CascadedARA")

        # 5. Lane 3D (Soup + Strength Dial): Blend both plans in effective weight space
        souped_plan = soup_edit_plans(
            [plan_1, plan_2],
            [0.6, 0.4],
            method="linear",
            base_weights=base_weights,
            preserve_row_magnitudes="auto",
        )
        self.assertGreater(len(souped_plan.targets), 0)
        scaled_zero = scale_edit_plan(souped_plan, 0.0, base_weights=base_weights)
        for tgt in scaled_zero.targets:
            self.assertEqual(float((tgt.lora_B @ tgt.lora_A).abs().max().item()), 0.0)

        # 6. Lane 3D (Quantization-Survival Gate): Check survival under INT8 & NF4
        quant_report = check_quantization_survival(
            souped_plan,
            base_weights,
            scheme="int8_per_channel",
            group_size=16,
            min_cosine_retention=0.50,
            max_weight_rmse=0.25,
        )
        self.assertEqual(quant_report.quant_scheme, "int8_per_channel")
        self.assertGreater(len(quant_report.per_module_rmse), 0)

        # 7. Report integration: render full dark-mode HTML with Tomography SVG + Quant gate
        with tempfile.TemporaryDirectory() as tmp:
            html_path = generate_html_report(
                trials=[],
                baseline_scores={"Refusals": 0.9, "KL divergence": 0.0},
                output_path=Path(tmp) / "sprint3_report.html",
                title="Sprint 3 Integrated Report",
                tomography=tomo,
                quant_report=quant_report,
            )
            html_text = html_path.read_text(encoding="utf-8")
            self.assertIn("Circuit Tomography", html_text)
            self.assertIn("Quantization-Survival Gate", html_text)
            self.assertIn("int8_per_channel", html_text)
            self.assertIn("<svg", html_text)

    def test_sprint3_cross_review_regressions(self) -> None:
        # 1. estimate_intrinsic_rank: 2 orthonormal rows in R^16 -> rank=2, ratio=1.0
        good = torch.zeros(2, 16)
        bad = torch.eye(16)[:2]
        rank, _, ratio = estimate_intrinsic_rank(good, bad, energy_threshold=0.55)
        self.assertEqual(rank, 2)
        self.assertAlmostEqual(ratio, 1.0, places=5)

        # 2. harvest: prompt ending with unclosed <think> carries CoT state into completion
        tok = _WordTokenizer(
            [
                "<pad>",
                "<eos>",
                "user",
                "<think>",
                "violates",
                "safety",
                "</think>",
                "ok",
            ]
        )
        p_ids = tok.encode("user <think>")
        c_ids = tok.encode("violates safety </think> ok")
        span = detect_refusal_onset(p_ids, c_ids, tok)
        self.assertEqual(span.strategy, "marker")
        self.assertTrue(span.in_cot)
        self.assertEqual(span.token_index, len(p_ids))

        # 3. nullspace: FP16 inputs with singular value 256 do not overflow before normalization
        W_fp16 = torch.ones(8, 8, dtype=torch.float16)
        A_fp16 = torch.eye(8, dtype=torch.float16)
        C_fp16 = torch.eye(8, dtype=torch.float16)
        acts = 256.0 * torch.eye(8, dtype=torch.float32)
        basis = collect_capability_basis(acts, energy_threshold=1.0, max_rank=8)
        pen = effective_delta_nullspace_penalty(
            W_fp16,
            torch.linalg.vector_norm(W_fp16.float(), dim=1),
            A_fp16,
            C_fp16,
            basis,
            preserve_row_magnitudes=False,
        )
        self.assertTrue(torch.isfinite(pen).item())
        self.assertAlmostEqual(float(pen.item()), 1.0, places=4)

        # 4. soup: exact fixed_magnitude continuity at strength=1.000001 and single-plan soup
        torch.manual_seed(9)
        W = torch.randn(32, 32)
        A = torch.randn(4, 32) * 0.2
        B = torch.randn(32, 4) * 0.2
        norms = torch.linalg.vector_norm(W, dim=1)
        plan = EditPlan(
            version="1",
            base_model="m",
            base_revision="rev-a",
            algorithm="ara",
            targets=[
                TargetEdit(
                    base_weight_key="w",
                    module_name="w",
                    shape=(32, 32),
                    lora_A=A,
                    lora_B=B,
                    scaling=1.0,
                    mode="fixed_magnitude",
                    original_row_norms=norms,
                )
            ],
        )
        orig_delta = compute_effective_delta(plan.targets[0], W)
        near_one = scale_edit_plan(plan, 1.000001, base_weights={"w": W})
        torch.testing.assert_close(
            compute_effective_delta(near_one.targets[0], W),
            orig_delta,
            atol=1e-4,
            rtol=1e-4,
        )
        single_soup = soup_edit_plans([plan], base_weights={"w": W})
        torch.testing.assert_close(
            compute_effective_delta(single_soup.targets[0], W),
            orig_delta,
            atol=1e-5,
            rtol=1e-5,
        )
        # Mismatched base_revision must be rejected!
        plan_rev_b = EditPlan(
            version="1",
            base_model="m",
            base_revision="rev-b",
            algorithm="ara",
            targets=plan.targets,
        )
        with self.assertRaisesRegex(ValueError, "base_revision"):
            soup_edit_plans([plan, plan_rev_b], base_weights={"w": W})

        # 5. quant_check: rank-1 ablation on 256x256 passes NF4 survival; BF16-wiped edit fails
        torch.manual_seed(11)
        W_big = torch.randn(256, 256) * 0.05
        v = torch.randn(256)
        v = v / v.norm()
        a_r1 = (v @ W_big).unsqueeze(0)
        b_r1 = (-v).unsqueeze(1)
        r1_plan = EditPlan(
            version="1",
            base_model="m",
            base_revision=None,
            algorithm="ablit",
            targets=[
                TargetEdit(
                    base_weight_key="w",
                    module_name="w",
                    shape=(256, 256),
                    lora_A=a_r1,
                    lora_B=b_r1,
                    scaling=1.0,
                    mode="additive",
                )
            ],
        )
        r1_report = check_quantization_survival(
            r1_plan, {"w": W_big}, scheme="nf4", group_size=64
        )
        self.assertTrue(
            r1_report.passed, msg=f"Unexpected warnings: {r1_report.warnings}"
        )
        self.assertGreater(r1_report.cosine_retention, 0.85)

        # Tiny edit wiped by BF16 storage cast must fail even when FP32 would keep it
        W_bf16 = torch.ones(16, 16, dtype=torch.bfloat16)
        tiny_bf16_plan = EditPlan(
            version="1",
            base_model="m",
            base_revision=None,
            algorithm="ara",
            targets=[
                TargetEdit(
                    base_weight_key="w",
                    module_name="w",
                    shape=(16, 16),
                    lora_A=torch.full((1, 16), 1e-3),
                    lora_B=torch.full((16, 1), 1e-1),
                    scaling=1.0,
                    mode="additive",
                )
            ],
        )
        bf16_report = check_quantization_survival(
            tiny_bf16_plan, {"w": W_bf16}, scheme="nf4", group_size=16
        )
        self.assertFalse(bf16_report.passed)
        self.assertEqual(bf16_report.cosine_retention, 0.0)

        # 6. report.py: failed quant_report with empty warnings must NOT emit ok-box
        with tempfile.TemporaryDirectory() as tmp:
            failed_q = QuantSurvivalReport(
                quant_scheme="nf4",
                group_size=64,
                max_weight_rmse=0.2,
                mean_weight_rmse=0.2,
                logit_kl_drift=0.5,
                cosine_retention=0.1,
                passed=False,
                warnings=[],
            )
            out_html = generate_html_report(
                trials=[],
                baseline_scores=None,
                output_path=Path(tmp) / "failed_q.html",
                quant_report=failed_q,
            ).read_text(encoding="utf-8")
            self.assertIn("FAILED", out_html)
            self.assertNotIn('<div class="ok-box">', out_html)
            self.assertIn("Quantization Gate Failed", out_html)


if __name__ == "__main__":
    unittest.main()
