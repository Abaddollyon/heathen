# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

from __future__ import annotations

import hashlib
import struct
import tempfile
import unittest
from pathlib import Path
from typing import cast

import torch
import torch.linalg as LA
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear as PeftLoraLinear
from torch import Tensor
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedModel

import heathen
from heathen.config import InitOnlySettings
from heathen.export.gguf_lora import (
    GGUF_ALIGNMENT,
    GGUF_MAGIC,
    GGUF_VERSION,
    LoRALayerSpec,
    export_peft_to_gguf_lora,
    hf_module_to_gguf_tensor_name,
    normalize_gguf_architecture,
    read_gguf_lora,
    write_gguf_lora,
)
from heathen.model import Model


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
            "mistral": "mistral",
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
            "model.layers.2.mlp.experts.3.down_proj": "blk.2.ffn_down.3.weight",
            "model.layers.2.block_sparse_moe.experts.1.w2": "blk.2.ffn_down.1.weight",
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
                self.assertEqual(n_kv, 8)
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
                self.assertTrue(torch.equal(a0_read, A0.to(expected_torch_dtype)))
                self.assertTrue(torch.equal(b0_read, B0.to(expected_torch_dtype)))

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
                [LoRALayerSpec("model.layers.0.self_attn.o_proj", A * 1e5, B)],
                self.path,
                architecture="llama",
                dtype="f16",
            )


if __name__ == "__main__":
    unittest.main()
