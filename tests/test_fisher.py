# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from heathen.fisher import (
    FisherProfile,
    ModuleCurvature,
    curvature_weighted_delta,
    estimate_fisher_curvature,
    fisher_delta_penalty,
    rank_module_sensitivity,
)


class _RejectShapeAllocation(TorchDispatchMode):
    """Fail if any PyTorch op allocates a new tensor of a forbidden shape."""

    def __init__(
        self, forbidden_shape: tuple[int, ...], allowed_ptrs: set[int] | None = None
    ) -> None:
        super().__init__()
        self.forbidden_shape = forbidden_shape
        self.allowed_ptrs = allowed_ptrs or set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        tensors = result if isinstance(result, tuple) else (result,)
        for item in tensors:
            if (
                isinstance(item, torch.Tensor)
                and tuple(item.shape) == self.forbidden_shape
                and item.untyped_storage().data_ptr() not in self.allowed_ptrs
            ):
                raise AssertionError(
                    f"{func} allocated forbidden dense temporary of shape {self.forbidden_shape}"
                )
        return result


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 19, hidden: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.proj1 = nn.Linear(hidden, hidden, bias=True)
        self.act = nn.ReLU(inplace=True)
        self.proj2 = nn.Linear(hidden, hidden, bias=True)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> SimpleNamespace:
        del attention_mask
        h = self.embed(input_ids)
        h = self.act(self.proj1(h))
        h = self.proj2(h)
        return SimpleNamespace(logits=self.lm_head(h))


class _FailingModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 8)
        self.fc2 = nn.Linear(8, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        raise RuntimeError(f"boom on shape {tuple(h.shape)}")


class _ConstantOutputModel(nn.Module):
    def __init__(self, d_in: int = 10, d_out: int = 6) -> None:
        super().__init__()
        self.proj = nn.Linear(d_in, d_out)
        with torch.no_grad():
            self.proj.weight.zero_()
            self.proj.bias.fill_(3.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class _ModelWrapper:
    def __init__(self, model: nn.Module) -> None:
        self.model = model


class FisherDeltaPenaltyTests(unittest.TestCase):
    def test_matches_dense_oracle_forward_and_backward_without_dense_alloc(
        self,
    ) -> None:
        gen = torch.Generator().manual_seed(17)
        d_out, d_in, rank = 47, 59, 5

        g_diag = torch.rand(d_out, generator=gen, dtype=torch.float32) * 3.0
        a_diag = torch.rand(d_in, generator=gen, dtype=torch.float32) * 2.5
        g_diag[0] = 0.0
        a_diag[1] = 0.0

        curv = ModuleCurvature(
            module_name="layers.0.proj",
            input_diag=a_diag,
            output_diag=g_diag,
            n_samples=64,
            damping=1e-4,
            mode="empirical_fisher",
        )

        for dtype in (torch.float32, torch.float64):
            for scaling in (1.0, 0.35, -1.75, 0.0):
                with self.subTest(dtype=dtype, scaling=scaling):
                    B_init = torch.randn(d_out, rank, generator=gen, dtype=dtype) * 0.2
                    A_init = torch.randn(rank, d_in, generator=gen, dtype=dtype) * 0.2

                    # Dense oracle in FP64
                    B_ref = B_init.clone().requires_grad_(True)
                    A_ref = A_init.clone().requires_grad_(True)
                    delta = scaling * (B_ref @ A_ref)
                    dense_penalty = (
                        g_diag.to(dtype).unsqueeze(1)
                        * a_diag.to(dtype).unsqueeze(0)
                        * delta.square()
                    ).sum()
                    ref_dB, ref_dA = torch.autograd.grad(dense_penalty, (B_ref, A_ref))

                    # Dense-free computation with strict allocation guard
                    B = B_init.clone().requires_grad_(True)
                    A = A_init.clone().requires_grad_(True)
                    with _RejectShapeAllocation((d_out, d_in)):
                        actual = fisher_delta_penalty(B, A, curv, scaling=scaling)
                        act_dB, act_dA = torch.autograd.grad(actual, (B, A))

                    tol = (1e-10, 1e-10) if dtype == torch.float64 else (1e-5, 1e-5)
                    torch.testing.assert_close(
                        actual, dense_penalty, rtol=tol[0], atol=tol[1]
                    )
                    torch.testing.assert_close(act_dB, ref_dB, rtol=tol[0], atol=tol[1])
                    torch.testing.assert_close(act_dA, ref_dA, rtol=tol[0], atol=tol[1])

    def test_low_precision_inputs_and_validation(self) -> None:
        gen = torch.Generator().manual_seed(23)
        curv = ModuleCurvature(
            module_name="m",
            input_diag=torch.rand(12, generator=gen),
            output_diag=torch.rand(10, generator=gen),
            n_samples=8,
            damping=1e-4,
            mode="activation_kfac",
        )
        B = torch.randn(10, 3, generator=gen, dtype=torch.bfloat16)
        A = torch.randn(3, 12, generator=gen, dtype=torch.bfloat16)
        val = fisher_delta_penalty(B, A, curv, scaling=1.2)
        self.assertEqual(val.dtype, torch.float32)
        self.assertTrue(torch.isfinite(val))

        with self.assertRaises(ValueError):
            fisher_delta_penalty(torch.randn(9, 3), torch.randn(3, 12), curv)
        with self.assertRaises(ValueError):
            fisher_delta_penalty(torch.randn(10, 3), torch.randn(3, 11), curv)
        with self.assertRaises(ValueError):
            fisher_delta_penalty(torch.randn(10, 4), torch.randn(3, 12), curv)
        with self.assertRaises(ValueError):
            fisher_delta_penalty(
                torch.randn(10, 3), torch.randn(3, 12), curv, scaling=float("nan")
            )


class CurvatureWeightedDeltaTests(unittest.TestCase):
    def test_preconditioning_exact_formula_damping_and_norm_preservation(self) -> None:
        gen = torch.Generator().manual_seed(31)
        d_out, d_in = 14, 18
        g_diag = torch.tensor([0.0, 100.0] + [1.0] * (d_out - 2), dtype=torch.float32)
        a_diag = torch.tensor([0.0, 250.0] + [0.5] * (d_in - 2), dtype=torch.float32)
        damping = 1e-3
        curv = ModuleCurvature(
            module_name="m",
            input_diag=a_diag,
            output_diag=g_diag,
            n_samples=32,
            damping=damping,
            mode="empirical_fisher",
        )

        delta = torch.randn(d_out, d_in, generator=gen, requires_grad=True)

        # strength=0 is exact identity
        ident = curvature_weighted_delta(delta, curv, strength=0.0)
        torch.testing.assert_close(ident, delta, rtol=0.0, atol=0.0)

        for strength in (0.5, 1.0, 2.0):
            with self.subTest(strength=strength):
                out = curvature_weighted_delta(delta, curv, strength=strength)
                expected = (
                    (g_diag + damping).pow(-0.5 * strength).unsqueeze(1)
                    * delta
                    * (a_diag + damping).pow(-0.5 * strength).unsqueeze(0)
                )
                torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)
                self.assertTrue(torch.isfinite(out).all())

                # Autograd works cleanly through preconditioning.
                (grad_delta,) = torch.autograd.grad(out.square().sum(), (delta,))
                self.assertTrue(torch.isfinite(grad_delta).all())

        # Flat row (index 0, curvature=0) is favored over brittle row (index 1, curvature=100).
        ones = torch.ones(d_out, d_in)
        weighted = curvature_weighted_delta(ones, curv, strength=1.0)
        self.assertGreater(weighted[0, 0].item(), weighted[1, 1].item() * 100.0)

        # Norm preservation
        norm_kept = curvature_weighted_delta(
            delta.detach(), curv, strength=1.0, preserve_frobenius_norm=True
        )
        torch.testing.assert_close(
            torch.linalg.vector_norm(norm_kept),
            torch.linalg.vector_norm(delta.detach()),
            rtol=1e-5,
            atol=1e-5,
        )

        # Zero delta + preserve_frobenius_norm stays finite zero
        zero_out = curvature_weighted_delta(
            torch.zeros(d_out, d_in), curv, strength=1.0, preserve_frobenius_norm=True
        )
        torch.testing.assert_close(zero_out, torch.zeros(d_out, d_in))

        # Even damping=0.0 on curvature uses safe floor (no division by zero)
        zero_damp_curv = ModuleCurvature(
            module_name="m",
            input_diag=torch.zeros(d_in),
            output_diag=torch.zeros(d_out),
            n_samples=1,
            damping=0.0,
            mode="activation_kfac",
        )
        safe_out = curvature_weighted_delta(
            delta.detach(), zero_damp_curv, strength=1.0
        )
        self.assertTrue(torch.isfinite(safe_out).all())

    def test_low_rank_input_factors_matches_dense_spectral_inverse(self) -> None:
        gen = torch.Generator().manual_seed(41)
        d_out, d_in, k = 15, 29, 4
        Q, _ = torch.linalg.qr(torch.randn(d_in, k, generator=gen, dtype=torch.float64))
        eigs = torch.tensor([12.0, 4.0, 1.5, 0.3], dtype=torch.float64)
        g_diag = torch.rand(d_out, generator=gen, dtype=torch.float64) + 0.1
        lam = 0.05
        delta = torch.randn(d_out, d_in, generator=gen, dtype=torch.float32)

        # Case 1: exact rank-k covariance (residual tail rho == 0).
        exact_diag = ((Q * eigs) @ Q.T).diagonal().to(torch.float32)
        curv_exact = ModuleCurvature(
            module_name="m",
            input_diag=exact_diag,
            output_diag=g_diag.to(torch.float32),
            n_samples=20,
            damping=lam,
            mode="activation_kfac",
            input_factors=(Q.to(torch.float32), eigs.to(torch.float32)),
        )
        with _RejectShapeAllocation((d_in, d_in)):
            actual_exact = curvature_weighted_delta(
                delta, curv_exact, strength=1.0, use_input_factors=True
            )
        A_exact = lam * torch.eye(d_in, dtype=torch.float64) + (Q * eigs) @ Q.T
        eigvals, eigvecs = torch.linalg.eigh(A_exact)
        A_inv_sqrt = (eigvecs * eigvals.pow(-0.5)) @ eigvecs.T
        expected_exact = (
            (g_diag + lam).pow(-0.5).unsqueeze(1) * delta.double() @ A_inv_sqrt
        ).to(torch.float32)
        torch.testing.assert_close(actual_exact, expected_exact, rtol=1e-5, atol=1e-5)

        # Case 2: full-rank covariance with positive residual complement curvature rho > 0.
        extra_diag = exact_diag + 0.6
        rho = float(
            (extra_diag.double().sum() - eigs.sum()).clamp_min(0.0).item()
        ) / float(d_in - k)
        curv_tail = ModuleCurvature(
            module_name="m",
            input_diag=extra_diag,
            output_diag=g_diag.to(torch.float32),
            n_samples=20,
            damping=lam,
            mode="activation_kfac",
            input_factors=(Q.to(torch.float32), eigs.to(torch.float32)),
        )
        with _RejectShapeAllocation((d_in, d_in)):
            actual_tail = curvature_weighted_delta(
                delta, curv_tail, strength=1.0, use_input_factors=True
            )
        eye = torch.eye(d_in, dtype=torch.float64)
        proj_q = Q @ Q.T
        A_tail = lam * eye + rho * (eye - proj_q) + (Q * eigs) @ Q.T
        eigvals_t, eigvecs_t = torch.linalg.eigh(A_tail)
        A_tail_inv_sqrt = (eigvecs_t * eigvals_t.pow(-0.5)) @ eigvecs_t.T
        expected_tail = (
            (g_diag + lam).pow(-0.5).unsqueeze(1) * delta.double() @ A_tail_inv_sqrt
        ).to(torch.float32)
        torch.testing.assert_close(actual_tail, expected_tail, rtol=1e-5, atol=1e-5)

    def test_low_rank_input_factors_opus_tail_floor_counterexample(self) -> None:
        # Opus counterexample: A = diag(10, 9, 8, 7), k=1, damping=1e-4.
        # Complement scales must be ~(rho + lam)^(-1/2) ≈ 0.3535 (in [0.33, 0.38]),
        # NEVER damping^(-1/2) = 100.
        lam = 1e-4
        a_diag = torch.tensor([10.0, 9.0, 8.0, 7.0], dtype=torch.float32)
        g_diag = torch.full((4,), 1.0 - lam, dtype=torch.float32)
        u_in = torch.tensor([[1.0], [0.0], [0.0], [0.0]], dtype=torch.float32)
        eig_in = torch.tensor([10.0], dtype=torch.float32)
        curv = ModuleCurvature(
            module_name="counterexample",
            input_diag=a_diag,
            output_diag=g_diag,
            n_samples=64,
            damping=lam,
            mode="activation_kfac",
            input_factors=(u_in, eig_in),
        )
        delta = torch.ones((4, 4), dtype=torch.float32)
        out = curvature_weighted_delta(
            delta, curv, strength=1.0, use_input_factors=True
        )
        col_scales = out[0]
        # Top eigenvector (index 0): (10 + 1e-4)^(-1/2)
        self.assertAlmostEqual(col_scales[0].item(), (10.0 + lam) ** -0.5, places=5)
        # Complement (indices 1, 2, 3): rho = (34 - 10) / 3 = 8.0 -> (8 + 1e-4)^(-1/2) ≈ 0.35355
        expected_comp = (8.0 + lam) ** -0.5
        for idx in (1, 2, 3):
            self.assertAlmostEqual(col_scales[idx].item(), expected_comp, places=5)
            self.assertGreater(col_scales[idx].item(), 0.33)
            self.assertLess(col_scales[idx].item(), 0.38)

        # Full-rank k == d_in uses rho == 0.0 cleanly.
        curv_full = ModuleCurvature(
            module_name="full_rank",
            input_diag=a_diag,
            output_diag=g_diag,
            n_samples=64,
            damping=lam,
            mode="activation_kfac",
            input_factors=(torch.eye(4, dtype=torch.float32), a_diag),
        )
        out_full = curvature_weighted_delta(
            delta, curv_full, strength=1.0, use_input_factors=True
        )
        torch.testing.assert_close(
            out_full[0], (a_diag + lam).pow(-0.5), rtol=1e-5, atol=1e-5
        )

    def test_unmeasured_module_identity_preconditioning_and_strict_mode(self) -> None:
        gen = torch.Generator().manual_seed(47)
        delta = torch.randn(8, 10, generator=gen, requires_grad=True)

        cold_kfac = ModuleCurvature(
            module_name="cold_kfac",
            input_diag=torch.zeros(10),
            output_diag=torch.ones(8),
            n_samples=0,
            damping=1e-4,
            mode="activation_kfac",
        )
        zero_grad_emp = ModuleCurvature(
            module_name="zero_grad_emp",
            input_diag=torch.ones(10),
            output_diag=torch.zeros(8),
            n_samples=32,
            n_grad=0,
            damping=1e-4,
            mode="empirical_fisher",
        )

        for curv in (cold_kfac, zero_grad_emp):
            with self.subTest(module=curv.module_name):
                self.assertFalse(curv.is_measured)
                out = curvature_weighted_delta(delta, curv, strength=1.0)
                torch.testing.assert_close(out, delta, rtol=0.0, atol=0.0)
                (grad_d,) = torch.autograd.grad(out.square().sum(), (delta,))
                torch.testing.assert_close(grad_d, 2.0 * delta.detach())
                with self.assertRaisesRegex(ValueError, "unmeasured"):
                    curvature_weighted_delta(delta, curv, strength=1.0, strict=True)


class EstimateFisherCurvatureTests(unittest.TestCase):
    def test_activation_kfac_exact_moments_streaming_factors_and_masking(self) -> None:
        torch.manual_seed(101)
        d_in, d_out = 40, 16
        lin = nn.Linear(d_in, d_out)
        model = nn.Sequential(lin, nn.Tanh())
        # Freeze all params to prove gradient-free operation on frozen weights.
        for param in model.parameters():
            param.requires_grad_(False)
        # Add large constant bias to verify Welford variance avoids cancellation.
        with torch.no_grad():
            lin.bias.fill_(1e4)

        # Construct exact rank-4 input data streamed across many batches so the
        # streaming sketch compresses multiple times without forming (d_in, d_in).
        gen = torch.Generator().manual_seed(102)
        Q_true, _ = torch.linalg.qr(
            torch.randn(d_in, 4, generator=gen, dtype=torch.float64)
        )
        coeffs = torch.randn(160, 4, generator=gen, dtype=torch.float64) * torch.tensor(
            [4.0, 2.5, 1.2, 0.6], dtype=torch.float64
        )
        X_all = (coeffs @ Q_true.T).to(torch.float32)
        batches = [X_all[i : i + 16] for i in range(0, 160, 16)]

        with _RejectShapeAllocation((d_in, d_in)):
            profile = estimate_fisher_curvature(
                model,
                ["0"],
                batches,
                mode="activation_kfac",
                damping=1e-4,
                max_rank=4,
            )

        self.assertEqual(profile.mode, "activation_kfac")
        self.assertEqual(profile.n_prompts, 160)
        curv = profile.modules["0"]
        self.assertEqual(curv.n_samples, 160)

        expected_in = X_all.double().square().mean(dim=0).to(torch.float32)
        torch.testing.assert_close(curv.input_diag, expected_in, rtol=1e-5, atol=1e-5)

        with torch.no_grad():
            Y_all = model[0](X_all).double()
        expected_out = (
            (Y_all - Y_all.mean(dim=0)).square().mean(dim=0).to(torch.float32)
        )
        torch.testing.assert_close(curv.output_diag, expected_out, rtol=1e-4, atol=1e-4)

        self.assertIsNotNone(curv.input_factors)
        assert curv.input_factors is not None
        U_in, eig_in = curv.input_factors
        self.assertEqual(tuple(U_in.shape), (d_in, 4))
        self.assertEqual(tuple(eig_in.shape), (4,))
        # Orthonormal U_in
        torch.testing.assert_close(
            U_in.double().T @ U_in.double(),
            torch.eye(4, dtype=torch.float64),
            rtol=1e-5,
            atol=1e-5,
        )
        # Exact second-moment reconstruction
        cov_est = (U_in.double() * eig_in.double()) @ U_in.double().T
        cov_true = (X_all.double().T @ X_all.double()) / 160.0
        torch.testing.assert_close(cov_est, cov_true, rtol=1e-4, atol=1e-4)

    def test_activation_kfac_zero_variance_fallback_to_unit_vector(self) -> None:
        model = _ConstantOutputModel(d_in=10, d_out=6)
        batches = [torch.randn(8, 10)]
        profile = estimate_fisher_curvature(
            model, ["proj"], batches, mode="activation_kfac", max_rank=0
        )
        curv = profile.modules["proj"]
        self.assertIsNone(curv.input_factors)
        torch.testing.assert_close(curv.output_diag, torch.ones(6))

    def test_activation_kfac_masks_padding_tokens_and_supports_bf16_and_zero_inputs(
        self,
    ) -> None:
        torch.manual_seed(111)
        lm = _TinyCausalLM(vocab=17, hidden=12)
        for p in lm.parameters():
            p.requires_grad_(False)

        ids_a = torch.tensor([[1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 0, 0]], dtype=torch.long)
        # Same unmasked tokens, completely different token IDs in padded positions
        ids_b = torch.tensor(
            [[1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 15, 16]], dtype=torch.long
        )
        mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]], dtype=torch.long)

        # Also pass 'labels' in the dict to confirm activation_kfac strips it cleanly.
        prof_a = estimate_fisher_curvature(
            lm,
            ["proj1", "proj2"],
            [{"input_ids": ids_a, "attention_mask": mask, "labels": ids_a}],
            mode="activation_kfac",
            max_rank=4,
        )
        prof_b = estimate_fisher_curvature(
            lm,
            ["proj1", "proj2"],
            [{"input_ids": ids_b, "attention_mask": mask, "labels": ids_b}],
            mode="activation_kfac",
            max_rank=4,
        )
        for name in ("proj1", "proj2"):
            self.assertEqual(prof_a.modules[name].n_samples, 10)
            torch.testing.assert_close(
                prof_a.modules[name].input_diag, prof_b.modules[name].input_diag
            )
            torch.testing.assert_close(
                prof_a.modules[name].output_diag, prof_b.modules[name].output_diag
            )

        # All-zero inputs produce valid serializable profile (including empty factors)
        lin = nn.Linear(8, 6)
        zero_prof = estimate_fisher_curvature(
            lin, [""], [torch.zeros(4, 8)], mode="activation_kfac", max_rank=4
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "zero_prof"
            zero_prof.save(p)
            reloaded = FisherProfile.load(p)
            torch.testing.assert_close(reloaded.modules[""].input_diag, torch.zeros(8))
            torch.testing.assert_close(reloaded.modules[""].output_diag, torch.ones(6))

        # BF16 model works in both activation_kfac and empirical_fisher modes
        lm_bf16 = _TinyCausalLM(vocab=17, hidden=12).to(torch.bfloat16)
        for mode in ("activation_kfac", "empirical_fisher"):
            with self.subTest(mode=mode):
                prof_bf16 = estimate_fisher_curvature(
                    lm_bf16,
                    ["proj1"],
                    [{"input_ids": ids_a, "attention_mask": mask}],
                    mode=mode,
                    max_rank=4,
                )
                c = prof_bf16.modules["proj1"]
                self.assertEqual(c.input_diag.dtype, torch.float32)
                self.assertEqual(c.output_diag.dtype, torch.float32)
                self.assertTrue(torch.isfinite(c.input_diag).all())
                self.assertTrue(torch.isfinite(c.output_diag).all())

    def test_empirical_fisher_supports_tuple_returning_module(self) -> None:
        class _TupleBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin = nn.Linear(8, 8)

            def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
                return self.lin(x), None

        class _Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.block = _TupleBlock()
                self.head = nn.Linear(8, 5)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h, _ = self.block(x)
                return self.head(h)

        torch.manual_seed(112)
        net = _Net()
        for p in net.parameters():
            p.requires_grad_(False)
        x = torch.randn(6, 8)
        y = torch.randint(0, 5, (6,))
        prof = estimate_fisher_curvature(
            net, ["block"], [(x, y)], mode="empirical_fisher"
        )
        self.assertGreater(prof.modules["block"].output_diag.sum().item(), 0.0)
        self.assertEqual(len(net.block._forward_hooks), 0)

    def test_empirical_fisher_exact_analytic_and_batch_size_invariance(self) -> None:
        torch.manual_seed(202)
        d_in, n_classes = 12, 7
        linear = nn.Linear(d_in, n_classes)
        X = torch.randn(8, d_in)
        labels = torch.tensor([0, 3, 2, 6, 1, 4, 5, 2], dtype=torch.long)

        # Analytic empirical Fisher for y = W x + b with cross-entropy loss:
        # g_n = d(CE(y_n, label_n))/dy_n = softmax(y_n) - one_hot(label_n)
        with torch.no_grad():
            logits = linear(X).double()
            probs = F.softmax(logits, dim=-1)
            one_hot = F.one_hot(labels, num_classes=n_classes).double()
            g_true = probs - one_hot
            expected_G = g_true.square().mean(dim=0).to(torch.float32)
            expected_A = X.double().square().mean(dim=0).to(torch.float32)

        # Single batch of 8
        prof_single = estimate_fisher_curvature(
            linear,
            [""],
            [(X, labels)],
            mode="empirical_fisher",
            max_rank=4,
        )
        # Four batches of 2 (must match single batch identically!)
        mini_batches = [(X[i : i + 2], labels[i : i + 2]) for i in range(0, 8, 2)]
        prof_mini = estimate_fisher_curvature(
            linear,
            [""],
            mini_batches,
            mode="empirical_fisher",
            max_rank=4,
        )

        # Weight gradients must NEVER have been populated.
        self.assertIsNone(linear.weight.grad)
        self.assertIsNone(linear.bias.grad)
        self.assertTrue(linear.weight.requires_grad)

        curv_s = prof_single.modules[""]
        curv_m = prof_mini.modules[""]
        torch.testing.assert_close(curv_s.input_diag, expected_A, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(curv_s.output_diag, expected_G, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(curv_m.input_diag, expected_A, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(curv_m.output_diag, expected_G, rtol=1e-5, atol=1e-5)

    def test_empirical_fisher_causal_lm_frozen_multilayer_with_inplace_relu(
        self,
    ) -> None:
        torch.manual_seed(303)
        lm = _TinyCausalLM(vocab=19, hidden=16)
        for p in lm.parameters():
            p.requires_grad_(False)

        ids = torch.randint(0, 19, (4, 6), dtype=torch.long)
        mask = torch.tensor(
            [
                [1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 0, 0],
                [1, 1, 1, 1, 1, 0],
                [1, 1, 1, 0, 0, 0],
            ],
            dtype=torch.long,
        )

        # Wrap inside Heathen-like Model wrapper to test unwrapping too.
        profile = estimate_fisher_curvature(
            _ModelWrapper(lm),
            ["proj1", "proj2"],
            [{"input_ids": ids, "attention_mask": mask}],
            mode="empirical_fisher",
            damping=1e-4,
            max_rank=8,
        )

        self.assertEqual(profile.n_prompts, 4)
        total_valid_tokens = int(mask.sum().item())
        # Shifted next-token targets exclude the final token of each sequence: 5+3+4+2 = 14.
        expected_labelled = int(((mask[:, 1:] != 0) & (mask[:, :-1] != 0)).sum().item())
        for name in ("proj1", "proj2"):
            curv = profile.modules[name]
            self.assertEqual(curv.n_samples, total_valid_tokens)
            self.assertEqual(curv.n_grad, expected_labelled)
            self.assertTrue(curv.is_measured)
            self.assertGreater(curv.input_diag.sum().item(), 0.0)
            self.assertGreater(curv.output_diag.sum().item(), 0.0)
            self.assertTrue(torch.isfinite(curv.input_diag).all())
            self.assertTrue(torch.isfinite(curv.output_diag).all())

        # All parameters remain frozen with no leaked gradients or hooks.
        for p in lm.parameters():
            self.assertFalse(p.requires_grad)
            self.assertIsNone(p.grad)
        for mod in (lm.proj1, lm.proj2):
            self.assertEqual(len(mod._forward_hooks), 0)
            self.assertEqual(len(mod._backward_hooks), 0)

    def test_hook_cleanup_and_state_restoration_on_exception(self) -> None:
        for mode in ("activation_kfac", "empirical_fisher"):
            with self.subTest(mode=mode):
                model = _FailingModel()
                model.train()
                model.fc1.weight.requires_grad_(True)
                model.fc2.weight.requires_grad_(False)

                with self.assertRaisesRegex(RuntimeError, "boom"):
                    estimate_fisher_curvature(
                        model,
                        ["fc1", "fc2"],
                        [torch.randn(3, 8)],
                        mode=mode,
                    )

                self.assertEqual(len(model.fc1._forward_hooks), 0)
                self.assertEqual(len(model.fc2._forward_hooks), 0)
                self.assertEqual(len(model.fc1._backward_hooks), 0)
                self.assertEqual(len(model.fc2._backward_hooks), 0)
                self.assertTrue(model.training)
                self.assertTrue(model.fc1.weight.requires_grad)
                self.assertFalse(model.fc2.weight.requires_grad)

    def test_validation_and_uninvoked_module_fallback(self) -> None:
        model = nn.ModuleDict({"used": nn.Linear(8, 6), "unused": nn.Linear(8, 6)})

        class _UseOnlyOne(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.used = nn.Linear(8, 6)
                self.unused = nn.Linear(8, 6)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.used(x)

        m = _UseOnlyOne()
        prof = estimate_fisher_curvature(
            m, ["used", "unused"], [torch.randn(4, 8)], mode="activation_kfac"
        )
        self.assertEqual(prof.modules["unused"].n_samples, 0)
        torch.testing.assert_close(prof.modules["unused"].input_diag, torch.zeros(8))

        with self.assertRaises(KeyError):
            estimate_fisher_curvature(m, ["does.not.exist"], [torch.randn(2, 8)])
        with self.assertRaises(ValueError):
            estimate_fisher_curvature(m, [], [torch.randn(2, 8)])
        with self.assertRaises(ValueError):
            estimate_fisher_curvature(m, ["used"], [])
        del model

    def test_flattened_2d_module_respects_padding_mask_and_rejects_bad_rows(
        self,
    ) -> None:
        class _Flattened2DLM(nn.Module):
            def __init__(self, vocab: int = 17, hidden: int = 12) -> None:
                super().__init__()
                self.embed = nn.Embedding(vocab, hidden)
                self.flat_proj = nn.Linear(hidden, hidden)
                self.lm_head = nn.Linear(hidden, vocab, bias=False)

            def forward(
                self,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor | None = None,
            ) -> SimpleNamespace:
                del attention_mask
                bsz, seq_len = input_ids.shape
                h = self.embed(input_ids).reshape(bsz * seq_len, -1)
                h = self.flat_proj(h).reshape(bsz, seq_len, -1)
                return SimpleNamespace(logits=self.lm_head(h))

        torch.manual_seed(505)
        lm = _Flattened2DLM()
        ids_a = torch.tensor([[1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 0, 0]], dtype=torch.long)
        ids_b = torch.tensor(
            [[1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 14, 15]], dtype=torch.long
        )
        mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]], dtype=torch.long)

        for mode in ("activation_kfac", "empirical_fisher"):
            with self.subTest(mode=mode):
                prof_a = estimate_fisher_curvature(
                    lm,
                    ["flat_proj"],
                    [{"input_ids": ids_a, "attention_mask": mask}],
                    mode=mode,
                )
                prof_b = estimate_fisher_curvature(
                    lm,
                    ["flat_proj"],
                    [{"input_ids": ids_b, "attention_mask": mask}],
                    mode=mode,
                )
                self.assertEqual(prof_a.modules["flat_proj"].n_samples, 10)
                torch.testing.assert_close(
                    prof_a.modules["flat_proj"].input_diag,
                    prof_b.modules["flat_proj"].input_diag,
                )
                torch.testing.assert_close(
                    prof_a.modules["flat_proj"].output_diag,
                    prof_b.modules["flat_proj"].output_diag,
                )

        # Unrecognized 2D row count (e.g. pooled [B, D] while attention_mask is [B, T]) raises ValueError.
        class _Pooled2DNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed = nn.Embedding(17, 12)
                self.pool_proj = nn.Linear(12, 12)

            def forward(
                self,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor | None = None,
            ) -> torch.Tensor:
                del attention_mask
                h = self.embed(input_ids).mean(dim=1)  # shape [B, D], not [B*T, D]
                return self.pool_proj(h)

        pooled = _Pooled2DNet()
        for mode in ("activation_kfac", "empirical_fisher"):
            with self.subTest(bad_rows_mode=mode):
                with self.assertRaisesRegex(ValueError, "rows"):
                    estimate_fisher_curvature(
                        pooled,
                        ["pool_proj"],
                        [{"input_ids": ids_a, "attention_mask": mask}],
                        mode=mode,
                    )
                self.assertEqual(len(pooled.pool_proj._forward_hooks), 0)

    def test_preserves_mixed_submodule_training_modes(self) -> None:
        class _MixedModeNet(nn.Module):
            def __init__(self, fail: bool = False) -> None:
                super().__init__()
                self.fail = fail
                self.block = nn.Sequential(nn.Linear(8, 8), nn.Dropout(0.1))
                self.frozen_norm = nn.BatchNorm1d(8)
                self.head = nn.Linear(8, 5)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = self.block(x)
                h = self.frozen_norm(h)
                if self.fail:
                    raise RuntimeError("injected failure")
                return self.head(h)

        for root_train, norm_train, head_train, fail in (
            (True, False, True, False),
            (True, False, True, True),
            (False, True, False, False),
        ):
            for mode in ("activation_kfac", "empirical_fisher"):
                with self.subTest(
                    root_train=root_train,
                    norm_train=norm_train,
                    head_train=head_train,
                    fail=fail,
                    mode=mode,
                ):
                    net = _MixedModeNet(fail=fail)
                    net.train(root_train)
                    net.frozen_norm.train(norm_train)
                    net.head.train(head_train)
                    x = torch.randn(4, 8)
                    y = torch.randint(0, 5, (4,))
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, "injected failure"):
                            estimate_fisher_curvature(
                                net, ["block.0", "head"], [(x, y)], mode=mode
                            )
                    else:
                        estimate_fisher_curvature(
                            net, ["block.0", "head"], [(x, y)], mode=mode
                        )
                    self.assertEqual(net.training, root_train)
                    self.assertEqual(net.block.training, root_train)
                    self.assertEqual(net.frozen_norm.training, norm_train)
                    self.assertEqual(net.head.training, head_train)

    def test_empirical_fisher_label_masked_g_diag_normalization(self) -> None:
        torch.manual_seed(606)
        # 1. CausalLM with prompt tokens masked to -100: G_diag must normalize by
        # actual labelled token count (not B * T), so prepending more -100 prompt
        # tokens leaves G_diag identical.
        lm = _TinyCausalLM(vocab=17, hidden=12)
        for p in lm.parameters():
            p.requires_grad_(False)

        comp_ids = torch.tensor([[3, 4, 5, 6], [7, 8, 9, 10]], dtype=torch.long)
        comp_labels = torch.tensor(
            [[-100, 4, 5, 6], [-100, 8, 9, 10]], dtype=torch.long
        )
        # Prepend 6 masked prompt tokens (labels == -100) to the same completions.
        prompt_prefix = torch.tensor(
            [[1, 2, 1, 2, 1, 2], [2, 1, 2, 1, 2, 1]], dtype=torch.long
        )
        long_ids = torch.cat([prompt_prefix, comp_ids], dim=1)
        long_labels = torch.cat(
            [torch.full_like(prompt_prefix, -100), comp_labels], dim=1
        )

        prof_short = estimate_fisher_curvature(
            lm,
            ["proj2", "lm_head"],
            [{"input_ids": comp_ids, "labels": comp_labels}],
            mode="empirical_fisher",
        )
        prof_long = estimate_fisher_curvature(
            lm,
            ["proj2", "lm_head"],
            [{"input_ids": long_ids, "labels": long_labels}],
            mode="empirical_fisher",
        )

        # Exactly 6 labelled targets in both batches (3 per sequence).
        self.assertEqual(prof_short.modules["lm_head"].n_grad, 6)
        self.assertEqual(prof_long.modules["lm_head"].n_grad, 6)
        self.assertEqual(prof_short.modules["lm_head"].n_samples, 8)
        self.assertEqual(prof_long.modules["lm_head"].n_samples, 20)
        torch.testing.assert_close(
            prof_short.modules["lm_head"].output_diag,
            prof_long.modules["lm_head"].output_diag,
            rtol=1e-5,
            atol=1e-5,
        )
        torch.testing.assert_close(
            prof_short.modules["proj2"].output_diag,
            prof_long.modules["proj2"].output_diag,
            rtol=1e-5,
            atol=1e-5,
        )

        # Verify against exact analytic CE gradient over the 6 labelled tokens.
        with torch.no_grad():
            logits = lm(comp_ids).logits[:, :-1, :].double()
            probs = F.softmax(logits, dim=-1)
            targets = comp_labels[:, 1:]
            one_hot = F.one_hot(targets, num_classes=17).double()
            expected_lm_g = (
                (probs - one_hot).square().reshape(-1, 17).mean(dim=0).to(torch.float32)
            )
        torch.testing.assert_close(
            prof_long.modules["lm_head"].output_diag,
            expected_lm_g,
            rtol=1e-5,
            atol=1e-5,
        )

        # 2. 2D classification with -100 ignored rows must also not dilute G_diag.
        linear = nn.Linear(10, 6)
        X_valid = torch.randn(5, 10)
        y_valid = torch.tensor([0, 2, 4, 1, 5], dtype=torch.long)
        X_padded = torch.cat([X_valid, torch.randn(7, 10)], dim=0)
        y_padded = torch.cat([y_valid, torch.full((7,), -100, dtype=torch.long)], dim=0)

        p_valid = estimate_fisher_curvature(
            linear, [""], [(X_valid, y_valid)], mode="empirical_fisher"
        )
        p_padded = estimate_fisher_curvature(
            linear, [""], [(X_padded, y_padded)], mode="empirical_fisher"
        )
        self.assertEqual(p_padded.modules[""].n_grad, 5)
        self.assertEqual(p_padded.modules[""].n_samples, 12)
        torch.testing.assert_close(
            p_padded.modules[""].output_diag,
            p_valid.modules[""].output_diag,
            rtol=1e-5,
            atol=1e-5,
        )

    def test_empirical_fisher_detached_module_marked_unmeasured(self) -> None:
        class _DetachedBranchNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.active = nn.Linear(8, 5)
                self.detached_branch = nn.Linear(8, 5)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                _ = self.detached_branch(x).detach()
                return self.active(x)

        net = _DetachedBranchNet()
        prof = estimate_fisher_curvature(
            net,
            ["active", "detached_branch"],
            [(torch.randn(6, 8), torch.randint(0, 5, (6,)))],
            mode="empirical_fisher",
        )
        self.assertTrue(prof.modules["active"].is_measured)
        self.assertGreater(prof.modules["active"].n_grad or 0, 0)
        self.assertEqual(prof.modules["detached_branch"].n_samples, 6)
        self.assertEqual(prof.modules["detached_branch"].n_grad, 0)
        self.assertFalse(prof.modules["detached_branch"].is_measured)
        ranked = rank_module_sensitivity(prof)
        self.assertEqual([n for n, _ in ranked], ["active", "detached_branch"])
        self.assertTrue(math.isinf(ranked[1][1]))


class RankAndSerializationTests(unittest.TestCase):
    def test_rank_module_sensitivity_flattest_to_brittle(self) -> None:
        c_flat = ModuleCurvature(
            module_name="layers.2.o_proj",
            input_diag=torch.full((16,), 0.1),
            output_diag=torch.full((16,), 0.2),
            n_samples=10,
            damping=1e-4,
            mode="empirical_fisher",
        )
        c_mid = ModuleCurvature(
            module_name="layers.1.down_proj",
            input_diag=torch.full((64,), 1.0),
            output_diag=torch.full((16,), 0.5),
            n_samples=10,
            damping=1e-4,
            mode="empirical_fisher",
        )
        c_brittle = ModuleCurvature(
            module_name="layers.0.o_proj",
            input_diag=torch.full((16,), 5.0),
            output_diag=torch.full((16,), 4.0),
            n_samples=10,
            damping=1e-4,
            mode="empirical_fisher",
        )
        profile = FisherProfile(
            modules={
                c_brittle.module_name: c_brittle,
                c_flat.module_name: c_flat,
                c_mid.module_name: c_mid,
            },
            mode="empirical_fisher",
            n_prompts=10,
            damping=1e-4,
        )
        ranked = rank_module_sensitivity(profile)
        self.assertEqual(
            [name for name, _ in ranked],
            ["layers.2.o_proj", "layers.1.down_proj", "layers.0.o_proj"],
        )
        self.assertAlmostEqual(ranked[0][1], 0.02, places=6)
        self.assertAlmostEqual(ranked[1][1], 0.50, places=6)
        self.assertAlmostEqual(ranked[2][1], 20.0, places=6)

        # Unmeasured cold modules (n_samples==0 or n_grad==0 in empirical mode)
        # must ALWAYS sort LAST with inf score, never "flattest"!
        c_cold = ModuleCurvature(
            module_name="layers.3.moe_cold_expert",
            input_diag=torch.zeros(16),
            output_diag=torch.zeros(16),
            n_samples=0,
            damping=1e-4,
            mode="empirical_fisher",
        )
        c_nograd = ModuleCurvature(
            module_name="layers.4.reentrant_ckpt",
            input_diag=torch.full((16,), 2.0),
            output_diag=torch.zeros(16),
            n_samples=10,
            n_grad=0,
            damping=1e-4,
            mode="empirical_fisher",
        )
        mixed_profile = FisherProfile(
            modules={
                c_cold.module_name: c_cold,
                c_brittle.module_name: c_brittle,
                c_nograd.module_name: c_nograd,
                c_flat.module_name: c_flat,
                c_mid.module_name: c_mid,
            },
            mode="empirical_fisher",
            n_prompts=10,
            damping=1e-4,
        )
        ranked_mixed = rank_module_sensitivity(mixed_profile)
        self.assertEqual(
            [name for name, _ in ranked_mixed],
            [
                "layers.2.o_proj",
                "layers.1.down_proj",
                "layers.0.o_proj",
                "layers.3.moe_cold_expert",
                "layers.4.reentrant_ckpt",
            ],
        )
        self.assertTrue(math.isinf(ranked_mixed[3][1]))
        self.assertTrue(math.isinf(ranked_mixed[4][1]))

    def test_legacy_saved_profile_without_n_grad_and_zero_grad_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Round-trip empirical_fisher with explicit n_grad=0 preserves unmeasured state.
            emp_prof = FisherProfile(
                modules={
                    "measured": ModuleCurvature(
                        module_name="measured",
                        input_diag=torch.ones(6),
                        output_diag=torch.ones(4),
                        n_samples=20,
                        n_grad=12,
                        damping=1e-4,
                        mode="empirical_fisher",
                    ),
                    "unmeasured_grad": ModuleCurvature(
                        module_name="unmeasured_grad",
                        input_diag=torch.ones(6),
                        output_diag=torch.zeros(4),
                        n_samples=20,
                        n_grad=0,
                        damping=1e-4,
                        mode="empirical_fisher",
                    ),
                },
                mode="empirical_fisher",
                n_prompts=4,
                damping=1e-4,
            )
            emp_dir = root / "emp"
            emp_prof.save(emp_dir)
            reloaded = FisherProfile.load(emp_dir)
            self._assert_profiles_close(emp_prof, reloaded)
            self.assertTrue(reloaded.modules["measured"].is_measured)
            self.assertFalse(reloaded.modules["unmeasured_grad"].is_measured)

            # Simulate legacy fisher.json lacking "n_grad" keys: defaults cleanly!
            meta_file = emp_dir / "fisher.json"
            raw_meta = json.loads(meta_file.read_text(encoding="utf-8"))
            for entry in raw_meta["modules"]:
                entry.pop("n_grad", None)
            meta_file.write_text(json.dumps(raw_meta, indent=2), encoding="utf-8")
            legacy = FisherProfile.load(emp_dir)
            self.assertEqual(legacy.modules["measured"].n_grad, 20)
            self.assertTrue(legacy.modules["measured"].is_measured)

    def test_save_load_roundtrip_directory_file_empty_and_path_safety(self) -> None:
        gen = torch.Generator().manual_seed(404)
        u_in, _ = torch.linalg.qr(torch.randn(16, 4, generator=gen))
        eig_in = torch.tensor([5.0, 2.0, 1.0, 0.25])

        profile = FisherProfile(
            modules={
                "model.layers.0.self_attn.o_proj": ModuleCurvature(
                    module_name="model.layers.0.self_attn.o_proj",
                    input_diag=torch.rand(16, generator=gen),
                    output_diag=torch.rand(12, generator=gen),
                    n_samples=48,
                    damping=1e-4,
                    mode="activation_kfac",
                    input_factors=(u_in, eig_in),
                ),
                "model.layers.1.mlp.down_proj": ModuleCurvature(
                    module_name="model.layers.1.mlp.down_proj",
                    input_diag=torch.rand(24, generator=gen),
                    output_diag=torch.rand(12, generator=gen),
                    n_samples=48,
                    damping=5e-4,
                    mode="activation_kfac",
                    input_factors=None,
                ),
            },
            mode="activation_kfac",
            n_prompts=12,
            damping=1e-4,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Directory mode (fresh + overwrite existing non-empty)
            dir_path = root / "fisher_dir"
            profile.save(dir_path)
            loaded_dir = FisherProfile.load(dir_path)
            self._assert_profiles_close(profile, loaded_dir)

            # Overwrite existing non-empty directory cleanly
            profile.save(dir_path)
            self._assert_profiles_close(profile, FisherProfile.load(dir_path))

            # 2. Single .safetensors file mode
            file_path = root / "custom.safetensors"
            profile.save(file_path)
            self._assert_profiles_close(profile, FisherProfile.load(file_path))
            self._assert_profiles_close(
                profile, FisherProfile.load(file_path.with_suffix(".json"))
            )

            # 3. Empty profile round-trip
            empty_prof = FisherProfile(
                modules={}, mode="empirical_fisher", n_prompts=0, damping=1e-4
            )
            empty_dir = root / "empty_prof"
            empty_prof.save(empty_dir)
            loaded_empty = FisherProfile.load(empty_dir)
            self.assertEqual(loaded_empty.modules, {})
            self.assertEqual(loaded_empty.mode, "empirical_fisher")

            # 4. Path traversal rejection in weights_file
            evil_dir = root / "evil"
            evil_dir.mkdir()
            (evil_dir / "fisher.json").write_text(
                json.dumps(
                    {
                        "format_version": "1",
                        "mode": "activation_kfac",
                        "n_prompts": 1,
                        "damping": 1e-4,
                        "weights_file": "../fisher_dir/fisher.safetensors",
                        "modules": [],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Unsafe relative path"):
                FisherProfile.load(evil_dir)

            # 5. Existing empty directories are filled, other files in place are kept,
            # and failed writes leave neither partial output nor temporary files.
            existing = root / "existing"
            existing.mkdir()
            profile.save(existing)
            (existing / "notes.txt").write_text("keep", encoding="utf-8")
            profile.save(existing)
            self.assertEqual(
                {path.name for path in existing.iterdir()},
                {"fisher.json", "fisher.safetensors", "notes.txt"},
            )
            before = {path: path.read_bytes() for path in existing.iterdir()}
            for target in (existing, root / "failed", root / "failed.safetensors"):
                names = {path.name for path in root.iterdir()}
                with (
                    patch("heathen.fisher.save_file", side_effect=OSError("disk full")),
                    self.assertRaisesRegex(OSError, "disk full"),
                ):
                    profile.save(target)
                self.assertEqual({path.name for path in root.iterdir()}, names)
            self.assertEqual(
                {path: path.read_bytes() for path in existing.iterdir()}, before
            )

            # 6. Symlink rejection
            sym_path = root / "link_dir"
            sym_path.symlink_to(dir_path)
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                FisherProfile.load(sym_path)
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                profile.save(sym_path)

    def _assert_profiles_close(
        self, expected: FisherProfile, actual: FisherProfile
    ) -> None:
        self.assertEqual(actual.mode, expected.mode)
        self.assertEqual(actual.n_prompts, expected.n_prompts)
        self.assertAlmostEqual(actual.damping, expected.damping, places=10)
        self.assertEqual(list(actual.modules.keys()), list(expected.modules.keys()))
        for name, exp_c in expected.modules.items():
            act_c = actual.modules[name]
            self.assertEqual(act_c.n_samples, exp_c.n_samples)
            self.assertEqual(act_c.n_grad, exp_c.n_grad)
            self.assertEqual(act_c.is_measured, exp_c.is_measured)
            self.assertAlmostEqual(act_c.damping, exp_c.damping, places=10)
            self.assertEqual(act_c.mode, exp_c.mode)
            torch.testing.assert_close(act_c.input_diag, exp_c.input_diag)
            torch.testing.assert_close(act_c.output_diag, exp_c.output_diag)
            if exp_c.input_factors is None:
                self.assertIsNone(act_c.input_factors)
            else:
                self.assertIsNotNone(act_c.input_factors)
                assert act_c.input_factors is not None
                torch.testing.assert_close(
                    act_c.input_factors[0], exp_c.input_factors[0]
                )
                torch.testing.assert_close(
                    act_c.input_factors[1], exp_c.input_factors[1]
                )


if __name__ == "__main__":
    unittest.main()
