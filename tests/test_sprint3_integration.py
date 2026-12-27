# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Next-Gen Heretic contributors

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

from heretic.config import QuantizationMethod, Settings
from heretic.harvest import (
    ConversationPrompt,
    ConversationTurn,
    detect_refusal_onset,
    format_conversation_messages,
    harvest_at_token_indices,
)
from heretic.model import Model
from heretic.modifiers.cascaded_ara import CascadedARA
from heretic.modifiers.cascaded_ara import Parameters as CascadedARAParameters
from heretic.modifiers.cascaded_ara import Settings as CascadedARASettings
from heretic.nullspace import (
    collect_capability_basis,
    effective_delta_nullspace_penalty,
)
from heretic.plugin import Context
from heretic.quant_check import check_quantization_survival
from heretic.report import generate_html_report
from heretic.soup import scale_edit_plan, soup_edit_plans
from heretic.tomography import (
    apply_head_selective_edit,
    build_head_input_mask,
    compute_layer_tomography,
)
from heretic.utils import Prompt


def _make_settings(**overrides: Any) -> Settings:
    with tempfile.TemporaryDirectory() as directory:
        env = {k: v for k, v in os.environ.items() if not k.startswith("HERETIC_")}
        prev_cwd = os.getcwd()
        os.chdir(directory)
        try:
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(sys, "argv", ["heretic"]),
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
            heretic_settings=adapter.settings,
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
        # Pass CapabilityBasis directly (verifies unwrapped .U interop!)
        cascaded.capability_bases = {o_proj_l0_name: cast(Any, cap_basis_l0)}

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

        # Verify unselected head columns of layer 0 o_proj lora_A are strictly zero!
        l0_o_proj = cast(Any, adapter.get_layer_modules(0)["attn.o_proj"][0])
        l0_A = cast(Tensor, l0_o_proj.lora_A["default"].weight).detach().float()
        l0_B = cast(Tensor, l0_o_proj.lora_B["default"].weight).detach().float()
        unselected_cols = head_mask_l0 == 0
        self.assertEqual(float(l0_A[:, unselected_cols].abs().max().item()), 0.0)

        # Verify Lane 3A head-selective selected-block edit keeps unselected columns byte-identical
        W0 = base_weights["model.layers.0.self_attn.o_proj.weight"]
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

        # Verify Lane 3D nullspace penalty runs cleanly on the produced factors
        pen = effective_delta_nullspace_penalty(
            W0,
            torch.linalg.vector_norm(W0, dim=1),
            l0_A,
            float(l0_o_proj.scaling["default"]) * l0_B,
            cap_basis_l0,
            preserve_row_magnitudes=True,
        )
        self.assertTrue(torch.isfinite(pen).item())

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


if __name__ == "__main__":
    unittest.main()
