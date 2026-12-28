# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Focused offline CPU tests for Gemma-4 PLE memory estimation and offload planning."""

from __future__ import annotations

import unittest
import warnings
from typing import Any, cast

import torch
from accelerate.utils import check_device_map
from bitsandbytes.nn import Linear4bit
from torch import nn
from transformers import (
    Gemma4Config,
    Gemma4ForCausalLM,
    Gemma4ForConditionalGeneration,
    Gemma4TextConfig,
)

from heathen.offload import (
    _is_embedding_or_head_path,
    _is_quantizable_param,
    build_backbone_offload_plan,
    estimate_model_memory,
)


def _gemma4_e4b_config(*, hidden_size_per_layer_input: int = 256) -> dict[str, Any]:
    return {
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "vocab_size": 262_144,
            "vocab_size_per_layer_input": 262_144,
            "hidden_size": 2_560,
            "hidden_size_per_layer_input": hidden_size_per_layer_input,
            "intermediate_size": 10_240,
            "num_hidden_layers": 42,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "tie_word_embeddings": True,
        },
    }


class Gemma4PLEOffloadTests(unittest.TestCase):
    def test_gemma4_e4b_ple_footprint_is_exact_5_25_gib_unquantized(self) -> None:
        cfg_with_ple = _gemma4_e4b_config(hidden_size_per_layer_input=256)
        cfg_without_ple = _gemma4_e4b_config(hidden_size_per_layer_input=0)

        est_ple = estimate_model_memory(cfg_with_ple, available_vram_bytes=12 * 1024**3)
        est_no_ple = estimate_model_memory(
            cfg_without_ple, available_vram_bytes=12 * 1024**3
        )

        expected_ple_params = 262_144 * 256 * 42
        expected_ple_bytes = expected_ple_params * 2  # 5.25 GiB in BF16/FP16
        self.assertAlmostEqual(expected_ple_bytes / (1024**3), 5.25, places=6)

        self.assertEqual(
            est_ple.total_params - est_no_ple.total_params, expected_ple_params
        )
        self.assertEqual(
            est_ple.total_bytes_fp16 - est_no_ple.total_bytes_fp16, expected_ple_bytes
        )
        self.assertEqual(
            est_ple.backbone_bytes_fp16 - est_no_ple.backbone_bytes_fp16,
            expected_ple_bytes,
        )
        # PLE tables stay unquantized under NF4, so NF4 increases by the full BF16 footprint.
        self.assertEqual(
            est_ple.total_bytes_nf4 - est_no_ple.total_bytes_nf4, expected_ple_bytes
        )

        # On a 12 GiB GPU, accounting for the 5.25 GiB PLE table flips recommendation to bnb_4bit.
        self.assertEqual(est_no_ple.recommended_quantization, "none")
        self.assertEqual(est_ple.recommended_quantization, "bnb_4bit")
        self.assertFalse(est_ple.needs_offload)

        # On an 8 GiB GPU, unquantized PLE + NF4 weights exceed usable VRAM and require offload.
        est_8g = estimate_model_memory(cfg_with_ple, available_vram_bytes=8 * 1024**3)
        self.assertEqual(est_8g.recommended_quantization, "bnb_4bit")
        self.assertTrue(est_8g.needs_offload)

    def test_gemma4_ple_reads_text_config_or_root_config_and_respects_zero(
        self,
    ) -> None:
        base_fields = {
            "vocab_size": 1024,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "tie_word_embeddings": True,
        }
        ple_fields = {
            "vocab_size_per_layer_input": 2048,
            "hidden_size_per_layer_input": 32,
        }
        expected_ple_params = 2048 * 32 * 4

        nested_cfg = {
            "model_type": "gemma4",
            "text_config": {**base_fields, **ple_fields},
        }
        root_cfg = {"model_type": "gemma4_text", **base_fields, **ple_fields}
        fallback_cfg = {
            "model_type": "gemma4",
            **ple_fields,
            "text_config": dict(base_fields),
        }
        zero_override_cfg = {
            "model_type": "gemma4",
            **ple_fields,
            "text_config": {**base_fields, "hidden_size_per_layer_input": 0},
        }
        plain_cfg = {"model_type": "gemma4_text", **base_fields}

        est_nested = estimate_model_memory(nested_cfg)
        est_root = estimate_model_memory(root_cfg)
        est_fallback = estimate_model_memory(fallback_cfg)
        est_zero = estimate_model_memory(zero_override_cfg)
        est_plain = estimate_model_memory(plain_cfg)

        self.assertEqual(est_nested.total_params, est_root.total_params)
        self.assertEqual(est_nested.total_params, est_fallback.total_params)
        self.assertEqual(est_nested.total_bytes_nf4, est_root.total_bytes_nf4)
        self.assertEqual(
            est_nested.total_params - est_plain.total_params, expected_ple_params
        )
        self.assertEqual(est_zero.total_params, est_plain.total_params)

    def test_gemma4_ple_defaults_omitted_vocab_to_vocab_size_and_respects_explicit_none_or_zero(
        self,
    ) -> None:
        # 1) Omitting vocab_size_per_layer_input when hidden_size_per_layer_input > 0
        # defaults ple_vocab to vocab_size (matching HF Gemma4TextConfig / Gemma3nTextConfig).
        cfg_explicit = _gemma4_e4b_config(hidden_size_per_layer_input=256)
        cfg_omitted = _gemma4_e4b_config(hidden_size_per_layer_input=256)
        del cfg_omitted["text_config"]["vocab_size_per_layer_input"]
        cfg_none_vocab = _gemma4_e4b_config(hidden_size_per_layer_input=256)
        cfg_none_vocab["text_config"]["vocab_size_per_layer_input"] = None
        cfg_zero_vocab = _gemma4_e4b_config(hidden_size_per_layer_input=256)
        cfg_zero_vocab["text_config"]["vocab_size_per_layer_input"] = 0
        cfg_no_ple = _gemma4_e4b_config(hidden_size_per_layer_input=0)

        est_explicit = estimate_model_memory(
            cfg_explicit, available_vram_bytes=12 * 1024**3
        )
        est_omitted = estimate_model_memory(
            cfg_omitted, available_vram_bytes=12 * 1024**3
        )
        est_none_vocab = estimate_model_memory(
            cfg_none_vocab, available_vram_bytes=12 * 1024**3
        )
        est_zero_vocab = estimate_model_memory(
            cfg_zero_vocab, available_vram_bytes=12 * 1024**3
        )
        est_no_ple = estimate_model_memory(
            cfg_no_ple, available_vram_bytes=12 * 1024**3
        )

        self.assertEqual(est_omitted.total_params, est_explicit.total_params)
        self.assertEqual(est_omitted.total_bytes_fp16, est_explicit.total_bytes_fp16)
        self.assertEqual(est_omitted.total_bytes_nf4, est_explicit.total_bytes_nf4)
        self.assertEqual(est_omitted.recommended_quantization, "bnb_4bit")
        self.assertEqual(est_none_vocab.total_params, est_explicit.total_params)
        # Explicit vocab_size_per_layer_input=0 disables PLE cleanly.
        self.assertEqual(est_zero_vocab.total_params, est_no_ple.total_params)
        self.assertEqual(est_zero_vocab.recommended_quantization, "none")

        # 2) Explicit None or 0 in text_config must NOT fall back to root PLE keys.
        base_fields = {
            "vocab_size": 1024,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "tie_word_embeddings": True,
        }
        plain_est = estimate_model_memory({"model_type": "gemma4_text", **base_fields})
        text_none_dim_cfg = {
            "model_type": "gemma4",
            "hidden_size_per_layer_input": 32,
            "vocab_size_per_layer_input": 2048,
            "text_config": {**base_fields, "hidden_size_per_layer_input": None},
        }
        text_zero_vocab_cfg = {
            "model_type": "gemma4",
            "hidden_size_per_layer_input": 32,
            "vocab_size_per_layer_input": 2048,
            "text_config": {**base_fields, "vocab_size_per_layer_input": 0},
        }
        text_none_vocab_cfg = {
            "model_type": "gemma4",
            "hidden_size_per_layer_input": 32,
            "vocab_size_per_layer_input": 2048,
            "text_config": {
                **base_fields,
                "hidden_size_per_layer_input": 32,
                "vocab_size_per_layer_input": None,
            },
        }

        self.assertEqual(
            estimate_model_memory(text_none_dim_cfg).total_params,
            plain_est.total_params,
        )
        self.assertEqual(
            estimate_model_memory(text_zero_vocab_cfg).total_params,
            plain_est.total_params,
        )
        # Explicit text_config vocab_size_per_layer_input=None uses text vocab_size (1024),
        # not root vocab_size_per_layer_input (2048).
        self.assertEqual(
            estimate_model_memory(text_none_vocab_cfg).total_params
            - plain_est.total_params,
            1024 * 32 * 4,
        )

    def test_already_quantized_linear4bit_counts_as_quantizable_under_cold_path(
        self,
    ) -> None:
        layer = Linear4bit(8, 8, bias=False)
        self.assertTrue(_is_quantizable_param("model.engram_proj", layer, "weight"))
        self.assertFalse(_is_quantizable_param("model.engram_proj", layer, "bias"))

    def test_embed_tokens_per_layer_offload_and_non_quantizable_recognition(
        self,
    ) -> None:
        for path in (
            "embed_tokens_per_layer",
            "model.embed_tokens_per_layer",
            "model.language_model.embed_tokens_per_layer",
            "model.language_model.embed_tokens_per_layer.weight",
        ):
            self.assertTrue(_is_embedding_or_head_path(path), path)
            self.assertFalse(
                _is_quantizable_param(path, nn.Linear(8, 8, bias=False), "weight"),
                path,
            )

        text_cfg = Gemma4TextConfig(
            vocab_size=512,
            vocab_size_per_layer_input=1024,
            hidden_size=64,
            hidden_size_per_layer_input=32,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            tie_word_embeddings=True,
        )
        with torch.device("meta"):
            causal_model = Gemma4ForCausalLM(text_cfg)
            multimodal_model = Gemma4ForConditionalGeneration(
                Gemma4Config(text_config=text_cfg)
            )

        for model, prefix in (
            (causal_model, "model"),
            (multimodal_model, "model.language_model"),
        ):
            ple_path = f"{prefix}.embed_tokens_per_layer"
            embed_path = f"{prefix}.embed_tokens"
            o_proj_path = f"{prefix}.layers.0.self_attn.o_proj"
            down_proj_path = f"{prefix}.layers.0.mlp.down_proj"
            full_bytes = estimate_model_memory(model).total_bytes_fp16

            with self.subTest(model=type(model).__name__):
                plan_offload = build_backbone_offload_plan(
                    model,
                    gpu_budget_bytes=full_bytes,
                    cpu_budget_bytes=full_bytes,
                    offload_embeddings=True,
                    dtype_bytes=2,
                    gpu_device=0,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    check_device_map(model, cast(Any, plan_offload.device_map))

                self.assertEqual(plan_offload.device_map[ple_path], "cpu")
                self.assertEqual(plan_offload.device_map[embed_path], "cpu")
                self.assertIn(ple_path, plan_offload.cpu_offloaded_modules)
                self.assertEqual(plan_offload.device_map[o_proj_path], 0)
                self.assertEqual(plan_offload.device_map[down_proj_path], 0)

                plan_resident = build_backbone_offload_plan(
                    model,
                    gpu_budget_bytes=full_bytes,
                    cpu_budget_bytes=0,
                    offload_embeddings=False,
                    dtype_bytes=2,
                    gpu_device=0,
                )
                self.assertEqual(plan_resident.device_map[ple_path], 0)
                self.assertEqual(plan_resident.disk_offloaded_modules, [])


if __name__ == "__main__":
    unittest.main()
