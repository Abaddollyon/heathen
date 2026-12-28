# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

from __future__ import annotations

import hashlib
import shutil
import struct
import tempfile
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import bitsandbytes as bnb
import bitsandbytes.functional as BNB_F
import torch
import torch.linalg as LA
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear as PeftLoraLinear
from torch import Tensor
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedModel

import heathen
from heathen.config import InitOnlySettings
from heathen.export import gguf_lora
from heathen.export.gguf_lora import (
    GGUF_ALIGNMENT,
    GGUF_MAGIC,
    GGUF_VERSION,
    LoRALayerSpec,
    export_gate_controller_to_gguf_lora,
    export_peft_to_gguf_lora,
    hf_module_to_gguf_tensor_name,
    normalize_gguf_architecture,
    read_gguf_lora,
    resolve_gguf_lora_output_path,
    write_gguf_lora,
)
from heathen.model import Model
from heathen.modifiers.gated_lora import ConditionalGateController, GatedDeltaSpec


def _make_tiny_llama() -> LlamaForCausalLM:
    torch.manual_seed(11)
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            attention_bias=False,
            mlp_bias=False,
        )
    ).eval()


class GGUFLoRANamingTests(unittest.TestCase):
    def test_architecture_normalization(self) -> None:
        cases = {
            "llama": "llama",
            "Llama": "llama",
            "qwen2": "qwen2",
            "qwen2_moe": "qwen2moe",
            "qwen3": "qwen3",
            "gemma2": "gemma2",
            "gemma3_text": "gemma3",
            "gemma4": "gemma4",
            "mistral": "llama",
            "qwen3_5_text": "qwen35",
            "qwen3_5_moe_text": "qwen35moe",
            "deepseek_v4": "deepseek4",
            "deepseek_v2": "deepseek2",
            "deepseek-v3": "deepseek2",
            "phi3": "phi3",
            "gpt_neox": "gptneox",
            "gpt-neox": "gptneox",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(normalize_gguf_architecture(raw), expected)
        with self.assertRaises(ValueError):
            normalize_gguf_architecture("   ")

    def test_hf_module_to_gguf_tensor_name(self) -> None:
        cases = {
            "model.layers.0.self_attn.o_proj": "blk.0.attn_output.weight",
            "base_model.model.model.layers.5.attn.o_proj": "blk.5.attn_output.weight",
            "model.layers.2.attention.wo": "blk.2.attn_output.weight",
            "gpt_neox.layers.3.attention.dense.weight": "blk.3.attn_output.weight",
            "model.layers.0.self_attn.q_proj": "blk.0.attn_q.weight",
            "model.layers.1.self_attn.k_proj": "blk.1.attn_k.weight",
            "model.layers.2.self_attn.v_proj": "blk.2.attn_v.weight",
            "model.layers.4.mlp.down_proj": "blk.4.ffn_down.weight",
            "model.layers.4.feed_forward.w2": "blk.4.ffn_down.weight",
            "transformer.h.7.mlp.c_proj": "blk.7.ffn_down.weight",
            "gpt_neox.layers.3.mlp.dense_4h_to_h": "blk.3.ffn_down.weight",
            "model.layers.1.mlp.gate_proj": "blk.1.ffn_gate.weight",
            "model.layers.1.mlp.up_proj": "blk.1.ffn_up.weight",
            "model.language_model.layers.6.mlp.shared_experts.down_proj": "blk.6.ffn_down_shexp.weight",
            "model.layers.2.mlp.experts.3.down_proj": "blk.2.ffn_down_exps.weight",
            "model.layers.2.block_sparse_moe.experts.1.w2": "blk.2.ffn_down_exps.weight",
        }
        for hf_name, expected in cases.items():
            with self.subTest(hf_name=hf_name):
                self.assertEqual(hf_module_to_gguf_tensor_name(hf_name), expected)

        self.assertIsNone(
            hf_module_to_gguf_tensor_name("model.layers.0.custom_weird_proj")
        )
        self.assertEqual(
            hf_module_to_gguf_tensor_name(
                "base_model.model.model.layers.0.custom_weird_proj",
                overrides={"model.layers.0.custom_weird_proj": "blk.0.custom.weight"},
            ),
            "blk.0.custom.weight",
        )


class GGUFLoRAExportTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "adapter.gguf"
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.manual_seed(42)

    def test_architecture_specific_names_and_vision_rejection(self) -> None:
        factors = (torch.ones(1, 2), torch.ones(2, 1))
        for arch, subpath, gguf in (
            ("deepseek_v4", "self_attn.o_b_proj", "attn_output_b"),
            ("phi3", "mlp.gate_up_proj", "ffn_up"),
        ):
            name = f"model.layers.1.{subpath}"
            manifest = write_gguf_lora({name: factors}, self.path, architecture=arch)
            self.assertEqual(manifest.mapped_modules[name], f"blk.1.{gguf}.weight")
        text = "model.layers.0.self_attn.o_proj"
        for prefix in ("visual", "vision_tower", "vision_model"):
            vision = f"base_model.model.model.{prefix}.layers.0.self_attn.o_proj"
            self.assertIsNone(hf_module_to_gguf_tensor_name(vision))
            with self.assertRaisesRegex(ValueError, prefix):
                write_gguf_lora({vision: factors}, self.path, architecture="llama")
            manifest = write_gguf_lora(
                {vision: factors, text: factors},
                self.path,
                architecture="llama",
                skip_unmapped=True,
            )
            self.assertEqual(manifest.skipped_modules, [vision])
        with self.assertRaisesRegex(ValueError, "architecture"):
            write_gguf_lora({text: factors}, self.path, architecture="novel")
        manifest = write_gguf_lora(
            {text: factors},
            self.path,
            architecture="novel",
            allow_unknown_architecture=True,
        )
        self.assertEqual(manifest.architecture, "novel")
        with self.assertRaisesRegex(ValueError, "architecture"):
            read_gguf_lora(self.path)
        meta, _ = read_gguf_lora(self.path, allow_unknown_architecture=True)
        self.assertEqual(meta["general.architecture"], "novel")

    def test_rope_qk_per_head_layout_and_required_counts(self) -> None:
        A = torch.randn(2, 5)
        B = torch.arange(16, dtype=torch.float32).reshape(8, 2)
        q, k = ("model.layers.0.self_attn." + leaf for leaf in ("q_proj", "k_proj"))
        for arch in (
            "llama",
            "mistral",
            "mixtral",
            "smollm3",
            "olmo",
            "deepseek_v1",
            "granite",
            "qwen2",
            "qwen3",
            "gemma",
            "gemma3_text",
        ):
            with self.subTest(arch=arch):
                permuted = not arch.startswith(("qwen", "gemma"))
                write_gguf_lora(
                    {q: (A, B), k: (A, B)},
                    self.path,
                    architecture=arch,
                    dtype="f32",
                    n_head=2 if permuted else None,
                    n_kv_head=1 if permuted else None,
                )
                _, tensors = read_gguf_lora(self.path)
                for leaf, indices in (
                    ("q", [0, 2, 1, 3, 4, 6, 5, 7]),
                    ("k", [0, 4, 1, 5, 2, 6, 3, 7]),
                ):
                    key = f"blk.0.attn_{leaf}.weight"
                    self.assertTrue(torch.equal(tensors[key + ".lora_a"], A))
                    self.assertTrue(
                        torch.equal(
                            tensors[key + ".lora_b"], B[indices] if permuted else B
                        )
                    )
        for name in (q, k):
            with self.assertRaisesRegex(ValueError, "head"):
                write_gguf_lora({name: (A, B)}, self.path, architecture="llama")
        with self.assertRaisesRegex(ValueError, "head"):
            write_gguf_lora({q: (A, B)}, self.path, architecture="llama", n_head=3)

    def test_peft_qk_head_inference_and_embedding_descriptors(self) -> None:
        model = get_peft_model(
            _make_tiny_llama(),
            LoraConfig(
                r=3, lora_alpha=6, target_modules=["embed_tokens", "q_proj", "k_proj"]
            ),
        )
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, PeftLoraLinear):
                    cast(Tensor, module.lora_B["default"].weight).normal_()
            emb = cast(Any, model.get_submodule("base_model.model.model.embed_tokens"))
            emb.lora_embedding_A["default"].normal_()
        export_peft_to_gguf_lora(model, self.path, dtype="f32")
        meta, tensors = read_gguf_lora(self.path)
        raw = self.path.read_bytes()
        for suffix, ne in (("a", (3, 32)), ("b", (16, 3))):
            tag = f"token_embd.weight.lora_{suffix}".encode()
            self.assertEqual(
                struct.unpack_from("<IQQ", raw, raw.index(tag) + len(tag)), (2, *ne)
            )
        a = tensors["token_embd.weight.lora_a"]
        b = tensors["token_embd.weight.lora_b"]
        self.assertTrue(torch.equal(a, emb.lora_embedding_A["default"].T))
        self.assertTrue(torch.equal(b, emb.lora_embedding_B["default"].T))
        torch.testing.assert_close(
            (meta["adapter.lora.alpha"] / 3) * (a @ b), emb.get_delta_weight("default")
        )
        q = cast(
            Any, model.get_submodule("base_model.model.model.layers.0.self_attn.q_proj")
        )
        expected = (
            q.lora_B["default"]
            .weight.reshape(2, 2, 4, 3)
            .transpose(1, 2)
            .reshape(16, 3)
        )
        self.assertTrue(torch.equal(tensors["blk.0.attn_q.weight.lora_b"], expected))

    def test_sparse_expert_stacks_and_unknown_count(self) -> None:
        layers = {
            f"model.layers.2.mlp.experts.{expert}.{proj}_proj": (
                torch.randn(2, 5),
                torch.randn(7, 2),
                float(expert),
            )
            for proj in ("down", "gate", "up")
            for expert in (1, 3)
        }
        with self.assertRaisesRegex(ValueError, "expert_count"):
            write_gguf_lora(layers, self.path, architecture="mixtral")
        with self.assertRaisesRegex(ValueError, "expert"):
            write_gguf_lora(layers, self.path, architecture="mixtral", expert_count=3)
        manifest = write_gguf_lora(
            layers, self.path, architecture="mixtral", expert_count=4, dtype="f32"
        )
        self.assertEqual(manifest.tensor_count, 6)
        _, tensors = read_gguf_lora(self.path)
        for proj in ("down", "gate", "up"):
            key = f"blk.2.ffn_{proj}_exps.weight"
            a, b = tensors[key + ".lora_a"], tensors[key + ".lora_b"]
            self.assertEqual(tuple(a.shape), (4, 2, 5))
            self.assertEqual(tuple(b.shape), (4, 7, 2))
            self.assertFalse(a[[0, 2]].any() or b[[0, 2]].any())
            for expert in (1, 3):
                orig_a, orig_b, scale = layers[
                    f"model.layers.2.mlp.experts.{expert}.{proj}_proj"
                ]
                torch.testing.assert_close(
                    (manifest.alpha / 2) * (b[expert] @ a[expert]),
                    scale * (orig_b @ orig_a),
                )
        raw = self.path.read_bytes()
        tag = b"blk.2.ffn_down_exps.weight.lora_b"
        pos = raw.index(tag) + len(tag)
        self.assertEqual(struct.unpack_from("<IQQQ", raw, pos), (3, 2, 7, 4))
        self.path.write_bytes(raw[: pos + 20] + struct.pack("<Q", 3) + raw[pos + 28 :])
        with self.assertRaises(ValueError):
            read_gguf_lora(self.path)

    def test_binary_layout_and_round_trip_f32_and_f16(self) -> None:
        # Use non-alignment-multiple dimensions (r=3, d_in=7, d_out=5) to verify 32-byte padding.
        A0 = torch.randn(3, 7, dtype=torch.float32) * 0.25
        B0 = torch.randn(5, 3, dtype=torch.float32) * 0.25
        A1 = torch.randn(3, 9, dtype=torch.float32) * 0.25
        B1 = torch.randn(5, 3, dtype=torch.float32) * 0.25

        layers = [
            LoRALayerSpec("model.layers.0.self_attn.o_proj", A0, B0, scaling=2.0),
            LoRALayerSpec("model.layers.1.mlp.down_proj", A1, B1, scaling=2.0),
        ]

        for dtype_name, expected_ggml_type, expected_torch_dtype in (
            ("f32", 0, torch.float32),
            ("f16", 1, torch.float16),
        ):
            with self.subTest(dtype=dtype_name):
                out_path = self.root / f"adapter_{dtype_name}.gguf"
                manifest = write_gguf_lora(
                    layers,
                    out_path,
                    architecture="qwen3",
                    dtype=dtype_name,
                    metadata={"heathen.source_model": "Qwen/Qwen3-0.6B"},
                )

                raw = out_path.read_bytes()
                self.assertEqual(raw[:4], GGUF_MAGIC)
                version, n_tensors, n_kv = struct.unpack_from("<IQQ", raw, 4)
                self.assertEqual(version, GGUF_VERSION)
                self.assertEqual(n_tensors, 4)
                self.assertEqual(n_kv, 9)
                self.assertEqual(manifest.path, out_path)
                self.assertEqual(manifest.architecture, "qwen3")
                self.assertEqual(manifest.alpha, 6.0)
                self.assertEqual(manifest.rank, 3)
                self.assertEqual(manifest.dtype, dtype_name)
                self.assertEqual(manifest.tensor_count, 4)
                self.assertEqual(manifest.skipped_modules, [])
                self.assertEqual(manifest.max_refit_rel_error, 0.0)
                self.assertEqual(manifest.file_size, len(raw))
                self.assertEqual(manifest.sha256, hashlib.sha256(raw).hexdigest())
                self.assertEqual(
                    manifest.mapped_modules,
                    {
                        "model.layers.0.self_attn.o_proj": "blk.0.attn_output.weight",
                        "model.layers.1.mlp.down_proj": "blk.1.ffn_down.weight",
                    },
                )

                # Verify raw GGUF header ne ordering independently of read_gguf_lora:
                # lora_a PyTorch (3, 7) -> ne=[7, 3]; lora_b PyTorch (5, 3) -> ne=[3, 5].
                tag_a = b"blk.0.attn_output.weight.lora_a"
                pos_a = raw.index(tag_a) + len(tag_a)
                ndim_a, ne0_a, ne1_a, ttype_a, off_a = struct.unpack_from(
                    "<IQQIQ", raw, pos_a
                )
                self.assertEqual(
                    (ndim_a, ne0_a, ne1_a, ttype_a, off_a),
                    (2, 7, 3, expected_ggml_type, 0),
                )

                tag_b = b"blk.0.attn_output.weight.lora_b"
                pos_b = raw.index(tag_b) + len(tag_b)
                ndim_b, ne0_b, ne1_b, ttype_b, off_b = struct.unpack_from(
                    "<IQQIQ", raw, pos_b
                )
                self.assertEqual(
                    (ndim_b, ne0_b, ne1_b, ttype_b),
                    (2, 3, 5, expected_ggml_type),
                )
                self.assertEqual(off_b % GGUF_ALIGNMENT, 0)

                meta, tensors = read_gguf_lora(out_path)
                self.assertEqual(meta["general.architecture"], "qwen3")
                self.assertEqual(meta["general.type"], "adapter")
                self.assertEqual(meta["adapter.type"], "lora")
                self.assertAlmostEqual(meta["adapter.lora.alpha"], 6.0, places=6)
                self.assertEqual(meta["heathen.version"], str(heathen.__version__))
                self.assertEqual(meta["heathen.source_model"], "Qwen/Qwen3-0.6B")
                self.assertIs(meta["heathen.fixed_magnitude_refit"], False)

                a0_read = tensors["blk.0.attn_output.weight.lora_a"]
                b0_read = tensors["blk.0.attn_output.weight.lora_b"]
                self.assertEqual(a0_read.dtype, expected_torch_dtype)
                self.assertEqual(tuple(a0_read.shape), (3, 7))
                self.assertEqual(tuple(b0_read.shape), (5, 3))
                if dtype_name == "f32":
                    self.assertTrue(torch.equal(a0_read, A0))
                    self.assertTrue(torch.equal(b0_read, B0))
                else:
                    torch.testing.assert_close(
                        a0_read.float().norm(dim=1),
                        b0_read.float().norm(dim=0),
                        rtol=1e-3,
                        atol=1e-5,
                    )

                # Verify llama.cpp runtime delta (alpha / r) * B @ A @ x matches exact scaling * B @ A @ x.
                x = torch.randn(4, 7)
                expected_y = 2.0 * (x @ A0.T @ B0.T)
                gguf_y = (meta["adapter.lora.alpha"] / a0_read.shape[0]) * (
                    x @ a0_read.float().T @ b0_read.float().T
                )
                tol = 1e-5 if dtype_name == "f32" else 5e-3
                torch.testing.assert_close(gguf_y, expected_y, rtol=tol, atol=tol)

        # Ensure atomic writes left zero temporary files behind.
        self.assertEqual(
            sorted(p.name for p in self.root.iterdir()),
            ["adapter_f16.gguf", "adapter_f32.gguf"],
        )

    def test_heterogeneous_scalings_and_ranks_exact_equivalence(self) -> None:
        A0 = torch.randn(2, 10)
        B0 = torch.randn(8, 2)
        A1 = torch.randn(4, 12)
        B1 = torch.randn(8, 4)

        layers_dict = {
            "model.layers.0.self_attn.o_proj": (A0, B0, 0.375),
            "model.layers.0.mlp.down_proj": (A1, B1, 2.25),
        }

        for explicit_alpha in (None, 16.0):
            with self.subTest(alpha=explicit_alpha):
                manifest = write_gguf_lora(
                    layers_dict,
                    self.path,
                    architecture="llama",
                    alpha=explicit_alpha,
                    dtype="f32",
                )
                meta, tensors = read_gguf_lora(self.path)
                alpha_val = meta["adapter.lora.alpha"]
                self.assertAlmostEqual(alpha_val, manifest.alpha, places=6)
                if explicit_alpha is not None:
                    self.assertAlmostEqual(alpha_val, explicit_alpha, places=6)

                for gguf_base, A_orig, B_orig, scaling in (
                    ("blk.0.attn_output.weight", A0, B0, 0.375),
                    ("blk.0.ffn_down.weight", A1, B1, 2.25),
                ):
                    a_t = tensors[f"{gguf_base}.lora_a"]
                    b_t = tensors[f"{gguf_base}.lora_b"]
                    r = a_t.shape[0]
                    reconstructed = (alpha_val / r) * (b_t @ a_t)
                    expected = scaling * (B_orig @ A_orig)
                    torch.testing.assert_close(
                        reconstructed, expected, rtol=1e-5, atol=1e-5
                    )

    def test_unmapped_handling_and_overrides(self) -> None:
        A = torch.randn(2, 8)
        B = torch.randn(8, 2)
        layers = [
            LoRALayerSpec("model.layers.0.self_attn.o_proj", A, B),
            LoRALayerSpec("model.layers.0.unknown_proj", A, B),
        ]

        with self.assertRaisesRegex(ValueError, "unknown_proj"):
            write_gguf_lora(
                layers, self.path, architecture="llama", skip_unmapped=False
            )

        manifest = write_gguf_lora(
            layers, self.path, architecture="llama", skip_unmapped=True, dtype="f32"
        )
        self.assertEqual(manifest.skipped_modules, ["model.layers.0.unknown_proj"])
        self.assertEqual(manifest.tensor_count, 2)

        manifest_override = write_gguf_lora(
            layers,
            self.path,
            architecture="llama",
            name_overrides={"model.layers.0.unknown_proj": "blk.0.custom_out.weight"},
            dtype="f32",
        )
        self.assertEqual(manifest_override.skipped_modules, [])
        self.assertEqual(manifest_override.tensor_count, 4)
        _, tensors = read_gguf_lora(self.path)
        self.assertIn("blk.0.custom_out.weight.lora_a", tensors)
        self.assertIn("blk.0.custom_out.weight.lora_b", tensors)

        # Duplicate GGUF mapping from two HF names must fail loudly.
        dup_layers = [
            LoRALayerSpec("model.layers.0.self_attn.o_proj", A, B),
            LoRALayerSpec("model.layers.0.attn.o_proj", A, B),
        ]
        with self.assertRaisesRegex(ValueError, "Duplicate GGUF tensor"):
            write_gguf_lora(dup_layers, self.path, architecture="llama")

    def test_fixed_magnitude_svd_refit_accuracy_and_monotonicity(self) -> None:
        W = torch.randn(16, 16)
        A = torch.randn(2, 16) * 0.1
        B = torch.randn(16, 2) * 0.5
        edited = W + 1.5 * (B @ A)
        row_scale = LA.vector_norm(W, dim=1) / LA.vector_norm(edited, dim=1)
        exact_delta = row_scale.unsqueeze(1) * edited - W
        singular_values = LA.svdvals(exact_delta.double())

        # Missing base_weight with non-unit row_scale must raise.
        with self.assertRaisesRegex(ValueError, "base_weight"):
            write_gguf_lora(
                [
                    LoRALayerSpec(
                        "model.layers.0.self_attn.o_proj",
                        A,
                        B,
                        1.5,
                        row_scale=row_scale,
                    )
                ],
                self.path,
                architecture="llama",
            )

        errors: list[float] = []
        for rank in (1, 2, 4, 8, 16):
            manifest = write_gguf_lora(
                [
                    LoRALayerSpec(
                        "model.layers.0.self_attn.o_proj",
                        A,
                        B,
                        scaling=1.5,
                        row_scale=row_scale,
                        base_weight=W,
                        refit_rank=rank,
                    )
                ],
                self.path,
                architecture="llama",
                dtype="f32",
            )
            meta, tensors = read_gguf_lora(self.path)
            self.assertIs(meta["heathen.fixed_magnitude_refit"], True)
            optimal = (
                (singular_values[rank:].norm() / singular_values.norm()).item()
                if rank < 16
                else 0.0
            )
            self.assertAlmostEqual(manifest.max_refit_rel_error, optimal, places=5)
            errors.append(manifest.max_refit_rel_error)

            if rank == 16:
                a_t = tensors["blk.0.attn_output.weight.lora_a"]
                b_t = tensors["blk.0.attn_output.weight.lora_b"]
                reconstructed = (meta["adapter.lora.alpha"] / a_t.shape[0]) * (
                    b_t @ a_t
                )
                torch.testing.assert_close(
                    reconstructed, exact_delta, rtol=1e-4, atol=1e-5
                )

        self.assertEqual(errors, sorted(errors, reverse=True))
        self.assertLess(errors[-1], 1e-6)

    def test_export_peft_to_gguf_lora_live_model_and_heathen_wrapper(self) -> None:
        base = _make_tiny_llama()
        peft_cfg = LoraConfig(
            r=2,
            lora_alpha=4,
            target_modules=["o_proj", "down_proj"],
            lora_dropout=0.0,
            bias="none",
        )
        peft_model = get_peft_model(cast(PreTrainedModel, base), peft_cfg).eval()
        with torch.no_grad():
            for _name, mod in peft_model.named_modules():
                if isinstance(mod, PeftLoraLinear):
                    cast(Tensor, mod.lora_A["default"].weight).normal_(std=0.1)
                    cast(Tensor, mod.lora_B["default"].weight).normal_(std=0.1)

        # Wrap in Heathen Model with a non-unit row scale on one module.
        wrapper = Model.__new__(Model)
        wrapper.settings = InitOnlySettings(model="tiny-llama-test", seed=1)
        wrapper.model = peft_model
        wrapper._row_scales = {}
        wrapper._original_row_norms = {}
        wrapper._row_scale_handles = {}
        target_mod_name = "base_model.model.model.layers.0.self_attn.o_proj"
        custom_scale = torch.linspace(0.95, 1.05, 16)
        wrapper.set_row_scale(target_mod_name, custom_scale)

        manifest = export_peft_to_gguf_lora(wrapper, self.path, dtype="f32")
        self.assertEqual(manifest.architecture, "llama")
        self.assertEqual(manifest.tensor_count, 8)
        self.assertGreater(manifest.max_refit_rel_error, 0.0)

        meta, tensors = read_gguf_lora(self.path)
        self.assertEqual(meta["heathen.source_model"], "tiny-llama-test")
        self.assertIs(meta["heathen.fixed_magnitude_refit"], True)
        self.assertIn("blk.0.attn_output.weight.lora_a", tensors)
        self.assertIn("blk.1.ffn_down.weight.lora_b", tensors)

        # Also test pure additive PEFT export reproduces exact live logits.
        wrapper.clear_row_scales()
        additive_path = self.root / "additive.gguf"
        add_manifest = export_peft_to_gguf_lora(peft_model, additive_path, dtype="f32")
        self.assertEqual(add_manifest.max_refit_rel_error, 0.0)
        add_meta, add_tensors = read_gguf_lora(additive_path)
        self.assertIs(add_meta["heathen.fixed_magnitude_refit"], False)

        # Apply exported GGUF deltas onto a fresh base model and verify logit parity.
        reconstructed_model = _make_tiny_llama()
        alpha = add_meta["adapter.lora.alpha"]
        with torch.no_grad():
            for hf_name, gguf_base in add_manifest.mapped_modules.items():
                clean_key = hf_name.removeprefix("base_model.model.") + ".weight"
                a_t = add_tensors[f"{gguf_base}.lora_a"]
                b_t = add_tensors[f"{gguf_base}.lora_b"]
                delta = (alpha / a_t.shape[0]) * (b_t @ a_t)
                param = reconstructed_model.get_parameter(clean_key)
                param.add_(delta)

        input_ids = torch.tensor([[1, 4, 9, 15, 22]])
        with torch.no_grad():
            expected_logits = peft_model(input_ids=input_ids).logits
            actual_logits = reconstructed_model(input_ids=input_ids).logits
        torch.testing.assert_close(actual_logits, expected_logits, rtol=1e-5, atol=1e-5)

    def test_streamed_refit_releases_dense_tensors_before_next_layer(self) -> None:
        model = get_peft_model(
            _make_tiny_llama(),
            LoraConfig(r=2, lora_alpha=4, target_modules=["down_proj", "o_proj"]),
        )
        scales = {
            name: torch.linspace(0.9, 1.1, 16)
            for name, mod in model.named_modules()
            if isinstance(mod, PeftLoraLinear)
        }
        refs: list[weakref.ReferenceType[Tensor]] = []
        extract = gguf_lora._extract_base_weight_cpu
        svd = gguf_lora._truncated_svd

        def track_base(weight: Any) -> Tensor:
            self.assertTrue(all(ref() is None for ref in refs))
            base = extract(weight)
            refs.append(weakref.ref(base))
            return base

        def track_delta(matrix: Tensor, rank: int, seed: int) -> tuple[Tensor, Tensor]:
            refs.append(weakref.ref(matrix))
            return svd(matrix, rank, seed)

        with (
            patch.object(gguf_lora, "_extract_base_weight_cpu", track_base),
            patch.object(gguf_lora, "_truncated_svd", track_delta),
        ):
            manifest = export_peft_to_gguf_lora(
                model, self.path, row_scales=scales, refit_rank=5, dtype="f16"
            )
        self.assertEqual(len(refs), 8)
        self.assertTrue(all(ref() is None for ref in refs))
        self.assertEqual(manifest.rank, 5)
        self.assertEqual(set(manifest.serialization_errors), set(scales))
        self.assertTrue(
            all(0 < error < 0.002 for error in manifest.serialization_errors.values())
        )
        self.assertGreater(manifest.max_refit_rel_error, 0.01)
        with self.assertRaisesRegex(ValueError, "refit_rank"):
            export_peft_to_gguf_lora(model, self.path, row_scales=scales, refit_rank=0)

    def test_bnb_int8params_and_unpacked_nf4_refit(self) -> None:
        weight = torch.randn(64, 64)
        int8 = bnb.nn.Int8Params(weight, requires_grad=False)
        with self.assertRaisesRegex(ValueError, "8-bit"):
            gguf_lora._extract_base_weight_cpu(int8)
        nf4 = (
            bnb.nn.Linear4bit(
                64, 64, bias=False, quant_type="nf4", compress_statistics=False
            )
            .to("cpu")
            .weight
        )
        state = cast(Any, nf4).quant_state
        data = nf4.data.clone()
        expected = BNB_F.dequantize_4bit(nf4.data, state)
        result = gguf_lora._extract_base_weight_cpu(nf4)
        torch.testing.assert_close(result, expected.double())
        self.assertTrue(torch.equal(nf4.data, data))
        self.assertIs(cast(Any, nf4).quant_state, state)

    def test_bnb_unsafe_formats_and_dora_are_rejected(self) -> None:
        name = "base_model.model.model.layers.0.self_attn.o_proj"
        scales = {name: torch.full((16,), 1.1)}
        for attr, state, reason in (
            ("SCB", torch.ones(16), "8-bit"),
            ("quant_state", SimpleNamespace(packing_format_for_cpu=True), "CPU-packed"),
        ):
            model = get_peft_model(
                _make_tiny_llama(), LoraConfig(r=2, target_modules=["o_proj"])
            )
            weight = cast(Any, model.get_submodule(name)).base_layer.weight
            setattr(weight, attr, state)
            with self.assertRaisesRegex(ValueError, reason):
                export_peft_to_gguf_lora(model, self.path, row_scales=scales)
            self.assertIs(getattr(weight, attr), state)
            if attr == "quant_state":
                self.assertTrue(weight.quant_state.packing_format_for_cpu)
            self.assertFalse(self.path.exists())
        dora = get_peft_model(
            _make_tiny_llama(),
            LoraConfig(r=2, target_modules=["o_proj"], use_dora=True),
        )
        with self.assertRaisesRegex(ValueError, "DoRA"):
            export_peft_to_gguf_lora(dora, self.path)
        self.assertFalse(self.path.exists())

    def test_fp16_balancing_preserves_tiny_factor_and_reports_error(self) -> None:
        name = "model.layers.0.self_attn.o_proj"
        a = torch.full((1, 5), 1e-8)
        b = torch.full((7, 1), 1e4)
        manifest = write_gguf_lora(
            {name: (a, b)}, self.path, architecture="llama", dtype="f16"
        )
        _, tensors = read_gguf_lora(self.path)
        delta = (
            tensors["blk.0.attn_output.weight.lora_b"].double()
            @ tensors["blk.0.attn_output.weight.lora_a"].double()
        )
        expected = b.double() @ a.double()
        torch.testing.assert_close(delta, expected, rtol=0.001, atol=0)
        error = float((delta - expected).norm() / expected.norm())
        self.assertAlmostEqual(manifest.serialization_errors[name], error, places=9)
        self.assertGreater(error, 0)

    def test_reserved_uint32_alignment_strict_offsets_and_no_hidden_gaps(self) -> None:
        layers = {
            "model.layers.0.self_attn.o_proj": (torch.ones(1, 4), torch.ones(4, 1))
        }
        with self.assertRaisesRegex(ValueError, "general.alignment"):
            write_gguf_lora(
                layers,
                self.path,
                architecture="llama",
                metadata={"general.alignment": 32},
            )
        write_gguf_lora(layers, self.path, architecture="llama")
        raw = self.path.read_bytes()
        key = b"general.alignment"
        info = raw.index(key) + len(key)
        self.assertEqual(struct.unpack_from("<II", raw, info), (4, 32))
        a, b = (
            raw.index(tag) + len(tag) + 24
            for tag in (
                b"blk.0.attn_output.weight.lora_a",
                b"blk.0.attn_output.weight.lora_b",
            )
        )
        for changes, extra in (
            ({info: 5}, 0),
            ({info + 4: 16}, 0),
            ({a: 32, b: 0}, 0),
            ({a: 32, b: 64}, 32),
            ({b: 64}, 32),
            ({}, 32),
        ):
            data = bytearray(raw) + bytes(extra)
            for offset, value in changes.items():
                struct.pack_into("<I", data, offset, value)
            self.path.write_bytes(data)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                read_gguf_lora(self.path)

    def test_reader_rejects_corrupt_files_and_writer_rejects_overflow(self) -> None:
        A = torch.randn(2, 6)
        B = torch.randn(5, 2)
        write_gguf_lora(
            [LoRALayerSpec("model.layers.0.self_attn.o_proj", A, B)],
            self.path,
            architecture="llama",
            dtype="f32",
        )
        data = self.path.read_bytes()
        tag_a = b"blk.0.attn_output.weight.lora_a"
        info_a = data.index(tag_a) + len(tag_a)
        tag_b = b"blk.0.attn_output.weight.lora_b"
        info_b = data.index(tag_b) + len(tag_b)

        corrupt_cases = {
            "bad magic": b"BAD!" + data[4:],
            "bad version": data[:4] + struct.pack("<I", 2) + data[8:],
            "truncated header": data[:32],
            "truncated data": data[:-32],
            "truncated padding": data[:-1],
            "not adapter": data.replace(
                struct.pack("<Q", 7) + b"adapter",
                struct.pack("<Q", 7) + b"modelxx",
            ),
            "not lora": data.replace(
                struct.pack("<Q", 4) + b"lora",
                struct.pack("<Q", 4) + b"dora",
            ),
            "bad ggml dtype": data[: info_a + 20]
            + struct.pack("<I", 99)
            + data[info_a + 24 :],
            "misaligned offset": data[: info_b + 24]
            + struct.pack("<Q", 4)
            + data[info_b + 32 :],
            "rank mismatch": data[: info_a + 12]
            + struct.pack("<Q", 3)
            + data[info_a + 20 :],
            "unpaired name": data.replace(
                b"blk.0.attn_output.weight.lora_b",
                b"blk.1.attn_output.weight.lora_b",
            ),
            "non-finite payload": data[:-64]
            + struct.pack("<f", float("nan"))
            + data[-60:],
        }

        for label, payload in corrupt_cases.items():
            with self.subTest(label=label):
                self.assertNotEqual(payload, data)
                self.path.write_bytes(payload)
                with self.assertRaises(ValueError):
                    read_gguf_lora(self.path)

        # FP16 overflow must raise on write.
        with self.assertRaisesRegex(ValueError, "overflowed|non-finite"):
            write_gguf_lora(
                [LoRALayerSpec("model.layers.0.self_attn.o_proj", A * 1e6, B * 1e6)],
                self.path,
                architecture="llama",
                dtype="f16",
            )

    def test_resolve_output_path(self) -> None:
        directory = self.root / "dir.gguf"
        directory.mkdir()
        for path, expected in (
            (self.root / "new", self.root / "new" / "adapter.gguf"),
            (self.root / "x.GGUF", self.root / "x.GGUF"),
            (directory, directory / "adapter.gguf"),
        ):
            with self.subTest(path=path):
                self.assertEqual(resolve_gguf_lora_output_path(path), expected)

    def _controller(self, *, row_scale: bool) -> ConditionalGateController:
        return ConditionalGateController(
            {0: torch.randn(16), 1: torch.randn(16)},
            threshold=0.4,
            temperature=0.05,
            deadzone=0.3,
            gate_scorer="linear_probe",
            probe_biases={1: -0.5},
            deltas={
                name: GatedDeltaSpec(
                    name,
                    index,
                    torch.randn(2, 16),
                    torch.randn(16, 2),
                    0.5,
                    row_scale=torch.linspace(0.9, 1.1, 16) if row_scale else None,
                )
                for index in range(2)
                for name in (f"model.layers.{index}.self_attn.o_proj",)
            },
        )

    def test_gate_controller_export_is_a_standard_adapter(self) -> None:
        controller = self._controller(row_scale=False)
        controller.save(self.root / "adapter" / "gate_controller")
        for source in (
            controller,
            self.root / "adapter",
            str(self.root / "adapter" / "gate_controller"),
        ):
            with self.subTest(source=type(source).__name__):
                manifest = export_gate_controller_to_gguf_lora(
                    source,
                    self.root / "out",
                    architecture="qwen3",
                    dtype="f32",
                    metadata={"custom": "kept"},
                )
                self.assertEqual(manifest.path, self.root / "out" / "adapter.gguf")
                meta, tensors = read_gguf_lora(manifest.path)
                self.assertEqual(
                    set(tensors),
                    {
                        f"blk.{index}.attn_output.weight.lora_{factor}"
                        for index in range(2)
                        for factor in "ab"
                    },
                )
                self.assertNotIn(b"cond.", manifest.path.read_bytes())
                assert controller.deltas is not None
                for index, spec in enumerate(controller.deltas.values()):
                    base = f"blk.{index}.attn_output.weight"
                    b, a = tensors[f"{base}.lora_b"], tensors[f"{base}.lora_a"]
                    torch.testing.assert_close(
                        (meta["adapter.lora.alpha"] / a.shape[0]) * (b @ a),
                        spec.scaling * (spec.lora_b @ spec.lora_a),
                    )
                self.assertEqual(meta["custom"], "kept")
                self.assertIs(meta["heathen.gate.always_on"], True)
                self.assertEqual(meta["heathen.gate.row_scales"], "none")
                self.assertEqual(meta["heathen.gate.gate_mode"], "per_layer")
                self.assertEqual(meta["heathen.gate.scorer"], "linear_probe")
                self.assertEqual(meta["heathen.gate.layers"], [0, 1])
                self.assertEqual(meta["heathen.gate.probe_biases"], [0.0, -0.5])
                self.assertAlmostEqual(meta["heathen.gate.threshold"], 0.4, places=6)
                self.assertNotIn("heathen.gate.sensor_layer", meta)

        with self.assertRaisesRegex(ValueError, "heathen.gate.layers"):
            export_gate_controller_to_gguf_lora(
                controller,
                self.path,
                architecture="qwen3",
                metadata={"heathen.gate.layers": [9]},
            )
        with self.assertRaisesRegex(ValueError, "without deltas"):
            export_gate_controller_to_gguf_lora(
                ConditionalGateController({0: torch.ones(16)}),
                self.path,
                architecture="qwen3",
            )

    def test_gate_controller_export_rejects_ambiguous_dir_and_loads_hf_cache_symlinks(
        self,
    ) -> None:
        controller = self._controller(row_scale=False)

        # Ambiguous directory with both gate_config.json and gate_controller/gate_config.json.
        ambiguous = self.root / "ambiguous"
        controller.save(ambiguous)
        controller.save(ambiguous / "gate_controller")
        with self.assertRaisesRegex(ValueError, "Ambiguous gate directory"):
            export_gate_controller_to_gguf_lora(
                ambiguous, self.path, architecture="qwen3", dtype="f32"
            )
        self.assertFalse(self.path.exists())

        # HF Hub cache snapshot layout with symlinked regular blob files.
        saved = self.root / "saved_gate"
        controller.save(saved)
        blobs = self.root / "blobs"
        blobs.mkdir()
        cfg_blob = blobs / ("c" * 64)
        tensors_blob = blobs / ("d" * 64)
        shutil.copyfile(saved / "gate_config.json", cfg_blob)
        shutil.copyfile(saved / "gate_tensors.safetensors", tensors_blob)

        direct_snap = self.root / "snapshots" / "rev_direct"
        direct_snap.mkdir(parents=True)
        (direct_snap / "gate_config.json").symlink_to(cfg_blob)
        (direct_snap / "gate_tensors.safetensors").symlink_to(tensors_blob)

        sidecar_snap = self.root / "snapshots" / "rev_sidecar"
        sidecar_dir = sidecar_snap / "gate_controller"
        sidecar_dir.mkdir(parents=True)
        (sidecar_dir / "gate_config.json").symlink_to(cfg_blob)
        (sidecar_dir / "gate_tensors.safetensors").symlink_to(tensors_blob)

        for label, source in (
            ("direct_hf_snapshot", direct_snap),
            ("sidecar_hf_snapshot", sidecar_snap),
        ):
            with self.subTest(layout=label):
                out_file = self.root / f"{label}.gguf"
                manifest = export_gate_controller_to_gguf_lora(
                    source, out_file, architecture="qwen3", dtype="f32"
                )
                meta, tensors = read_gguf_lora(manifest.path)
                self.assertEqual(meta["heathen.gate.scorer"], "linear_probe")
                self.assertEqual(len(tensors), 4)

    def test_gate_controller_row_scales_are_refit_or_dropped(self) -> None:
        controller = self._controller(row_scale=True)
        assert controller.deltas is not None
        weights = {f"{name}.weight": torch.randn(16, 16) for name in controller.deltas}
        with self.assertRaisesRegex(ValueError, "base_weights"):
            export_gate_controller_to_gguf_lora(
                controller, self.path, architecture="qwen3"
            )
        self.assertFalse(self.path.exists())

        for drop in (False, True):
            with self.subTest(drop=drop):
                manifest = export_gate_controller_to_gguf_lora(
                    controller,
                    self.path,
                    architecture="qwen3",
                    dtype="f32",
                    base_weights=None if drop else weights,
                    drop_row_scales=drop,
                    refit_rank=16,
                )
                meta, tensors = read_gguf_lora(manifest.path)
                self.assertIs(meta["heathen.fixed_magnitude_refit"], not drop)
                self.assertEqual(
                    meta["heathen.gate.row_scales"], "dropped" if drop else "refit"
                )
                for index, (name, spec) in enumerate(controller.deltas.items()):
                    base = f"blk.{index}.attn_output.weight"
                    b, a = tensors[f"{base}.lora_b"], tensors[f"{base}.lora_a"]
                    expected = spec.scaling * (spec.lora_b @ spec.lora_a)
                    if not drop:
                        assert spec.row_scale is not None
                        W = weights[f"{name}.weight"]
                        expected = spec.row_scale[:, None] * (W + expected) - W
                    torch.testing.assert_close(
                        (meta["adapter.lora.alpha"] / a.shape[0]) * (b @ a),
                        expected,
                        rtol=1e-4,
                        atol=1e-5,
                    )

    def test_peft_export_forwards_controller_row_scales(self) -> None:
        name = "model.layers.0.self_attn.o_proj"
        peft_model = get_peft_model(
            cast(PreTrainedModel, _make_tiny_llama()),
            LoraConfig(r=2, lora_alpha=4, target_modules=["o_proj"]),
        ).eval()
        module = cast(Any, peft_model.get_submodule(f"base_model.model.{name}"))
        with torch.no_grad():
            for _name, mod in peft_model.named_modules():
                if isinstance(mod, PeftLoraLinear):
                    cast(Tensor, mod.lora_B["default"].weight).normal_(std=0.1)
        A, B = (module.lora_A["default"].weight, module.lora_B["default"].weight)
        W = module.base_layer.weight.detach()
        s = torch.linspace(0.8, 1.2, 16)
        controller = ConditionalGateController(
            {0: torch.ones(16)}, row_scales={name: s}
        )

        def exported(**kwargs: Any) -> tuple[bool, Tensor]:
            export_peft_to_gguf_lora(
                peft_model, self.path, dtype="f32", refit_rank=16, **kwargs
            )
            meta, tensors = read_gguf_lora(self.path)
            a = tensors["blk.0.attn_output.weight.lora_a"]
            b = tensors["blk.0.attn_output.weight.lora_b"]
            return (
                meta["heathen.fixed_magnitude_refit"],
                (meta["adapter.lora.alpha"] / a.shape[0]) * (b @ a),
            )

        additive = 2.0 * (B @ A).detach()
        scaled = s[:, None] * (W + additive) - W
        with controller.attach(cast(Any, peft_model)):
            attached = exported()
            # An explicit mapping replaces every other source.
            overridden = exported(row_scales={})
        for (refit, delta), (expected_refit, expected) in (
            (attached, (True, scaled)),
            (overridden, (False, additive)),
            (exported(), (False, additive)),
            (exported(gate_controller=controller), (True, scaled)),
        ):
            self.assertIs(refit, expected_refit)
            torch.testing.assert_close(delta, expected, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
