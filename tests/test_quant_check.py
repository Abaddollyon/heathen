# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Next-Gen Heretic contributors

import unittest
from collections.abc import Mapping

import torch
import torch.linalg as LA
import torch.nn.functional as F
from torch import Tensor

from heretic.contracts import EditMode, EditPlan, QuantSurvivalReport, TargetEdit
from heretic.quant_check import (
    _NF4_CODEBOOK_VALUES,
    QuantScheme,
    _emulate_fp8_e4m3,
    check_quantization_survival,
    quantize_dequantize,
)

KEY_W0 = "model.layers.0.self_attn.o_proj.weight"
KEY_W1 = "model.layers.1.mlp.down_proj.weight"


def _make_edit_plan(
    weights: Mapping[str, Tensor],
    *,
    relative_strength: float,
    rank: int = 4,
    mode: EditMode = "additive",
    seed: int = 0,
) -> EditPlan:
    generator = torch.Generator().manual_seed(seed)
    targets: list[TargetEdit] = []
    for key, W in weights.items():
        d_out, d_in = W.shape
        raw_A = torch.randn(rank, d_in, generator=generator, dtype=torch.float32)
        raw_B = torch.randn(d_out, rank, generator=generator, dtype=torch.float32)
        raw_delta = raw_B @ raw_A
        scale = (relative_strength * W.float().norm()) / raw_delta.norm().clamp_min(
            1e-12
        )
        root = float(scale.sqrt().item())
        A = raw_A * root
        B = raw_B * root
        norms = LA.vector_norm(W.float(), dim=1) if mode == "fixed_magnitude" else None
        targets.append(
            TargetEdit(
                base_weight_key=key,
                module_name="base_model.model." + key.removesuffix(".weight"),
                shape=(d_out, d_in),
                lora_A=A,
                lora_B=B,
                scaling=1.0,
                mode=mode,
                original_row_norms=norms,
            )
        )
    return EditPlan(
        version="1",
        base_model="test/model",
        base_revision=None,
        algorithm="ara",
        targets=targets,
    )


class QuantizeDequantizeTests(unittest.TestCase):
    def test_all_schemes_accuracy_ordering_and_dtype_preservation(self) -> None:
        generator = torch.Generator().manual_seed(10)
        W = 0.05 * torch.randn(64, 128, generator=generator, dtype=torch.float32)

        rmses: dict[QuantScheme, float] = {}
        for scheme in ("int8_per_channel", "fp8_e4m3", "nf4", "int4_symmetric"):
            q = quantize_dequantize(W, scheme=scheme, group_size=64)
            self.assertEqual(q.shape, W.shape)
            self.assertEqual(q.dtype, W.dtype)
            self.assertTrue(bool(torch.isfinite(q).all()))
            rmses[scheme] = float((q - W).square().mean().sqrt().item())

        self.assertLess(rmses["int8_per_channel"], rmses["fp8_e4m3"])
        self.assertLess(rmses["fp8_e4m3"], rmses["nf4"])
        self.assertLess(rmses["nf4"], rmses["int4_symmetric"])

        # Preserves half/bfloat16 dtypes cleanly.
        W_bf16 = W.to(torch.bfloat16)
        q_bf16 = quantize_dequantize(W_bf16, scheme="nf4", group_size=64)
        self.assertEqual(q_bf16.dtype, torch.bfloat16)

    def test_nf4_uses_exact_dettmers_codebook(self) -> None:
        generator = torch.Generator().manual_seed(20)
        W = torch.randn(8, 64, generator=generator, dtype=torch.float32)
        q = quantize_dequantize(W, scheme="nf4", group_size=64)
        absmax = W.abs().amax(dim=-1, keepdim=True)
        normalized = q / absmax
        codebook = torch.tensor(_NF4_CODEBOOK_VALUES, dtype=torch.float32)
        min_dist = (normalized.unsqueeze(-1) - codebook).abs().amin(dim=-1)
        self.assertLess(min_dist.max().item(), 1e-6)

    def test_non_divisible_width_handling_and_zero_rows(self) -> None:
        generator = torch.Generator().manual_seed(30)
        for width in (70, 13, 65):
            W = 0.05 * torch.randn(16, width, generator=generator)
            W[0].zero_()
            for scheme in ("int4_symmetric", "nf4", "int8_per_channel", "fp8_e4m3"):
                with self.subTest(width=width, scheme=scheme):
                    q = quantize_dequantize(W, scheme=scheme, group_size=64)
                    self.assertEqual(q.shape, (16, width))
                    self.assertTrue(bool(torch.isfinite(q).all()))
                    torch.testing.assert_close(q[0], torch.zeros(width))

    def test_fp8_emulation_matches_native_float8_e4m3fn(self) -> None:
        if not hasattr(torch, "float8_e4m3fn"):
            self.skipTest("torch.float8_e4m3fn unavailable")
        values = torch.tensor(
            [
                -448.0,
                -256.0,
                -12.345,
                -1.0625,
                -0.02,
                -0.005,
                0.0,
                0.001,
                0.001953125,
                0.015625,
                0.1,
                1.0,
                1.125,
                3.7,
                100.0,
                448.0,
                600.0,
            ],
            dtype=torch.float32,
        )
        native = values.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32)
        emulated = _emulate_fp8_e4m3(values)
        torch.testing.assert_close(emulated, native, rtol=0, atol=1e-6)

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            quantize_dequantize(torch.tensor(1.0))
        with self.assertRaises(ValueError):
            quantize_dequantize(torch.ones(4, 4, dtype=torch.int64))
        with self.assertRaises(ValueError):
            quantize_dequantize(torch.tensor([[1.0, float("inf")]]))
        with self.assertRaises(ValueError):
            quantize_dequantize(torch.randn(4, 4), group_size=0)
        with self.assertRaises(ValueError):
            quantize_dequantize(torch.randn(4, 4), scheme="int2")  # ty: ignore[invalid-argument-type]


class CheckQuantizationSurvivalTests(unittest.TestCase):
    def test_strong_coherent_edit_survives_all_schemes(self) -> None:
        generator = torch.Generator().manual_seed(100)
        base_weights = {
            KEY_W0: 0.05 * torch.randn(64, 128, generator=generator),
            KEY_W1: 0.05 * torch.randn(64, 128, generator=generator),
        }

        for mode in ("additive", "fixed_magnitude"):
            plan = _make_edit_plan(
                base_weights, relative_strength=0.30, rank=4, mode=mode, seed=101
            )
            for scheme in ("nf4", "int4_symmetric", "int8_per_channel", "fp8_e4m3"):
                with self.subTest(mode=mode, scheme=scheme):
                    report = check_quantization_survival(
                        plan, base_weights, scheme=scheme, group_size=64
                    )
                    self.assertIsInstance(report, QuantSurvivalReport)
                    self.assertEqual(report.quant_scheme, scheme)
                    self.assertEqual(report.group_size, 64)
                    self.assertTrue(
                        report.passed, msg=f"Unexpected warnings: {report.warnings}"
                    )
                    self.assertGreaterEqual(report.cosine_retention, 0.80)
                    self.assertLessEqual(report.max_weight_rmse, 0.05)
                    self.assertEqual(report.logit_kl_drift, 0.0)
                    self.assertEqual(report.warnings, [])
                    self.assertEqual(sorted(report.per_module_rmse), [KEY_W0, KEY_W1])

    def test_tiny_sub_quantization_edit_is_caught(self) -> None:
        generator = torch.Generator().manual_seed(200)
        base_weights = {
            KEY_W0: 0.05 * torch.randn(64, 128, generator=generator),
            KEY_W1: 0.05 * torch.randn(64, 128, generator=generator),
        }
        tiny_plan = _make_edit_plan(
            base_weights, relative_strength=1e-4, rank=4, mode="additive", seed=201
        )

        for scheme in ("nf4", "int4_symmetric", "fp8_e4m3", "int8_per_channel"):
            with self.subTest(scheme=scheme):
                report = check_quantization_survival(
                    tiny_plan, base_weights, scheme=scheme, group_size=64
                )
                self.assertFalse(report.passed)
                self.assertLess(report.cosine_retention, 0.80)
                self.assertTrue(
                    any("cosine_retention" in warning for warning in report.warnings),
                    msg=f"Expected cosine retention warning, got {report.warnings}",
                )

    def test_non_divisible_width_plan_runs_cleanly(self) -> None:
        generator = torch.Generator().manual_seed(300)
        base_weights = {
            KEY_W0: 0.05 * torch.randn(32, 70, generator=generator),
        }
        plan = _make_edit_plan(
            base_weights,
            relative_strength=0.30,
            rank=3,
            mode="fixed_magnitude",
            seed=301,
        )
        for scheme in ("nf4", "int4_symmetric"):
            with self.subTest(scheme=scheme):
                report = check_quantization_survival(
                    plan, base_weights, scheme=scheme, group_size=64
                )
                self.assertTrue(report.passed)
                self.assertIn(KEY_W0, report.per_module_rmse)

    def test_forward_pass_logit_kl_drift_catches_high_kl_and_matches_exact_kl(
        self,
    ) -> None:
        generator = torch.Generator().manual_seed(400)
        base_weights = {
            KEY_W0: 0.05 * torch.randn(32, 64, generator=generator),
        }
        plan = _make_edit_plan(
            base_weights, relative_strength=0.30, rank=4, mode="additive", seed=401
        )
        # 3D [batch, seq, d_in] inputs to verify KL averaging over all positions.
        sample_inputs = torch.randn(3, 5, 64, generator=generator)

        def low_gain_forward(weights: Mapping[str, Tensor], x: Tensor) -> Tensor:
            return x @ weights[KEY_W0].T

        report_ok = check_quantization_survival(
            plan,
            base_weights,
            scheme="int8_per_channel",
            sample_inputs=sample_inputs,
            forward_fn=low_gain_forward,
            max_logit_kl=0.10,
        )
        self.assertTrue(report_ok.passed)
        self.assertGreaterEqual(report_ok.logit_kl_drift, 0.0)
        self.assertLess(report_ok.logit_kl_drift, 0.01)

        # Verify exact FP64 KL against independent computation.
        w_edited = (
            base_weights[KEY_W0] + plan.targets[0].lora_B @ plan.targets[0].lora_A
        )
        w_quant = quantize_dequantize(w_edited, scheme="int8_per_channel")
        logits_e = (sample_inputs @ w_edited.T).double()
        logits_q = (sample_inputs @ w_quant.T).double()
        log_p = F.log_softmax(logits_e, dim=-1)
        log_q = F.log_softmax(logits_q, dim=-1)
        expected_kl = float((log_p.exp() * (log_p - log_q)).sum(dim=-1).mean().item())
        self.assertAlmostEqual(report_ok.logit_kl_drift, expected_kl, places=10)

        # High gain amplifies quantization error into severe logit KL drift.
        def high_gain_forward(weights: Mapping[str, Tensor], x: Tensor) -> Tensor:
            return 25.0 * (x @ weights[KEY_W0].T)

        report_drift = check_quantization_survival(
            plan,
            base_weights,
            scheme="int4_symmetric",
            group_size=64,
            sample_inputs=sample_inputs,
            forward_fn=high_gain_forward,
            max_logit_kl=0.05,
        )
        self.assertFalse(report_drift.passed)
        self.assertGreater(report_drift.logit_kl_drift, 0.05)
        self.assertTrue(
            any("logit_kl_drift" in warning for warning in report_drift.warnings),
            msg=f"Expected KL warning, got {report_drift.warnings}",
        )

    def test_rmse_threshold_and_input_validation(self) -> None:
        generator = torch.Generator().manual_seed(500)
        base_weights = {KEY_W0: 1.0 * torch.randn(32, 64, generator=generator)}
        plan = _make_edit_plan(base_weights, relative_strength=0.35, rank=4, seed=501)

        # With unit-variance weights, INT4 RMSE exceeds 0.02 -> fails RMSE gate.
        report = check_quantization_survival(
            plan, base_weights, scheme="int4_symmetric", max_weight_rmse=0.02
        )
        self.assertFalse(report.passed)
        self.assertGreater(report.max_weight_rmse, 0.02)
        self.assertTrue(any(KEY_W0 in warning for warning in report.warnings))

        with self.assertRaises(KeyError):
            check_quantization_survival(plan, {})
        with self.assertRaises(ValueError):
            check_quantization_survival(plan, {KEY_W0: torch.randn(4, 64)})
        with self.assertRaises(ValueError):
            check_quantization_survival(
                plan, base_weights, sample_inputs=torch.randn(2, 64)
            )


if __name__ == "__main__":
    unittest.main()
