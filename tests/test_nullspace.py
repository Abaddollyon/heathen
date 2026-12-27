# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Next-Gen Heretic contributors

import unittest

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from heretic.modifiers.ara_math import row_scale
from heretic.nullspace import (
    CapabilityBasis,
    collect_capability_basis,
    effective_delta_nullspace_penalty,
    project_into_nullspace,
)


class _RejectShapeAllocation(TorchDispatchMode):
    """Fail if any PyTorch op allocates a new tensor of a forbidden 2D shape."""

    def __init__(
        self, forbidden_shape: tuple[int, ...], allowed_ptrs: set[int] | None = None
    ):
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


class CollectCapabilityBasisTests(unittest.TestCase):
    def test_collect_basis_dtypes_orthonormality_and_energy(self) -> None:
        generator = torch.Generator().manual_seed(42)
        base = torch.randn(48, 32, generator=generator, dtype=torch.float32)

        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                acts = base.to(dtype)
                basis = collect_capability_basis(
                    acts, energy_threshold=0.90, max_rank=64, ridge=1e-3
                )
                self.assertEqual(basis.d_in, 32)
                self.assertIsNone(basis.mean)
                self.assertEqual(basis.ridge, 1e-3)
                k = basis.U.shape[1]
                self.assertGreater(k, 0)
                self.assertLessEqual(k, 32)
                self.assertEqual(tuple(basis.singular_values.shape), (k,))

                # Orthonormal columns.
                gram = basis.U.double().T @ basis.U.double()
                torch.testing.assert_close(
                    gram, torch.eye(k, dtype=torch.float64), rtol=0, atol=1e-5
                )

                # Descending non-negative singular values explaining >= 90% energy.
                sv = basis.singular_values.double()
                self.assertTrue(bool((sv >= 0).all()))
                self.assertTrue(bool((sv[:-1] >= sv[1:] - 1e-7).all()))
                captured = sv.square().sum().item() / basis.total_energy
                self.assertGreaterEqual(captured, 0.90 - 1e-6)

                expected_energy = acts.double().square().sum().item()
                self.assertAlmostEqual(
                    basis.total_energy, expected_energy, delta=1e-5 * expected_energy
                )

    def test_energy_threshold_and_max_rank_cap(self) -> None:
        # Construct exact rank-6 matrix with rapidly decaying spectrum.
        generator = torch.Generator().manual_seed(7)
        q_left, _ = torch.linalg.qr(
            torch.randn(20, 6, generator=generator, dtype=torch.float64)
        )
        q_right, _ = torch.linalg.qr(
            torch.randn(24, 6, generator=generator, dtype=torch.float64)
        )
        spectrum = torch.tensor([10.0, 5.0, 2.0, 1.0, 0.5, 0.1], dtype=torch.float64)
        acts = (q_left * spectrum) @ q_right.T

        # First 2 singular values explain (100 + 25) / 130.26 = 95.96% > 95%.
        basis_95 = collect_capability_basis(
            acts.float(), energy_threshold=0.95, max_rank=64
        )
        self.assertEqual(basis_95.U.shape[1], 2)

        # Max rank caps below energy threshold.
        basis_cap = collect_capability_basis(
            acts.float(), energy_threshold=0.9999, max_rank=3
        )
        self.assertEqual(basis_cap.U.shape[1], 3)

        # Energy threshold 1.0 recovers full numerical rank 6.
        basis_full = collect_capability_basis(acts, energy_threshold=1.0, max_rank=64)
        self.assertEqual(basis_full.U.shape[1], 6)

    def test_centering_and_zero_activations(self) -> None:
        generator = torch.Generator().manual_seed(11)
        shift = torch.full((1, 16), 50.0)
        acts = shift + 0.1 * torch.randn(20, 16, generator=generator)

        centered = collect_capability_basis(acts, energy_threshold=0.95, center=True)
        self.assertIsNotNone(centered.mean)
        assert centered.mean is not None
        torch.testing.assert_close(
            centered.mean, acts.mean(dim=0), rtol=1e-5, atol=1e-5
        )

        zeros = torch.zeros(8, 16)
        zero_basis = collect_capability_basis(zeros, energy_threshold=0.95)
        self.assertEqual(zero_basis.U.shape, (16, 0))
        self.assertEqual(zero_basis.singular_values.shape, (0,))
        self.assertEqual(zero_basis.total_energy, 0.0)

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            collect_capability_basis(torch.randn(10))
        with self.assertRaises(ValueError):
            collect_capability_basis(torch.empty(0, 8))
        with self.assertRaises(ValueError):
            collect_capability_basis(torch.tensor([[1.0, float("nan")]]))
        with self.assertRaises(ValueError):
            collect_capability_basis(torch.ones(4, 4, dtype=torch.int64))
        with self.assertRaises(ValueError):
            collect_capability_basis(torch.randn(4, 4), energy_threshold=0.0)
        with self.assertRaises(ValueError):
            collect_capability_basis(torch.randn(4, 4), energy_threshold=1.5)
        with self.assertRaises(ValueError):
            collect_capability_basis(torch.randn(4, 4), max_rank=0)
        with self.assertRaises(ValueError):
            collect_capability_basis(torch.randn(4, 4), ridge=-1e-3)


class ProjectIntoNullspaceTests(unittest.TestCase):
    def test_exact_hard_nullspace_annihilates_capability_activations(self) -> None:
        generator = torch.Generator().manual_seed(101)
        # 12 capability vectors in R^48.
        X_cap = torch.randn(12, 48, generator=generator, dtype=torch.float32)
        basis = collect_capability_basis(
            X_cap, energy_threshold=1.0, max_rank=48, ridge=0.0
        )
        self.assertEqual(basis.U.shape, (48, 12))

        lora_A = torch.randn(6, 48, generator=generator, dtype=torch.float32)
        with _RejectShapeAllocation((48, 48)):
            out = project_into_nullspace(lora_A, basis, ridge=0.0, strength=1.0)

        residual = out @ X_cap.T
        torch.testing.assert_close(
            residual, torch.zeros_like(residual), rtol=0, atol=1e-5
        )

    def test_soft_ridge_and_batched_shapes_match_dense_projector(self) -> None:
        generator = torch.Generator().manual_seed(202)
        X_cap = torch.randn(15, 40, generator=generator, dtype=torch.float32)
        basis = collect_capability_basis(
            X_cap, energy_threshold=0.95, max_rank=10, ridge=0.05
        )

        s2 = basis.singular_values.square()
        lam = 0.05 * s2.mean()
        w = s2 / (s2 + lam)
        strength = 0.75
        dense_P = torch.eye(40) - strength * ((basis.U * w.unsqueeze(0)) @ basis.U.T)

        for shape in ((40,), (5, 40), (2, 3, 40)):
            with self.subTest(shape=shape):
                mat = torch.randn(*shape, generator=generator, requires_grad=True)
                with _RejectShapeAllocation((40, 40)):
                    actual = project_into_nullspace(
                        mat, basis, ridge=0.05, strength=strength
                    )
                expected = mat @ dense_P.T
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

                probe = torch.randn(*shape, generator=generator)
                (grad_actual,) = torch.autograd.grad((actual * probe).sum(), (mat,))
                (grad_expected,) = torch.autograd.grad((expected * probe).sum(), (mat,))
                torch.testing.assert_close(
                    grad_actual, grad_expected, rtol=1e-5, atol=1e-5
                )

    def test_zero_strength_and_empty_basis_are_identity(self) -> None:
        X_cap = torch.randn(6, 16)
        basis = collect_capability_basis(X_cap, energy_threshold=1.0)
        mat = torch.randn(4, 16)
        torch.testing.assert_close(
            project_into_nullspace(mat, basis, strength=0.0), mat, rtol=0, atol=0
        )

        empty_basis = CapabilityBasis(
            U=torch.empty(16, 0),
            singular_values=torch.empty(0),
            total_energy=0.0,
            ridge=0.0,
            d_in=16,
        )
        torch.testing.assert_close(
            project_into_nullspace(mat, empty_basis), mat, rtol=0, atol=0
        )


class EffectiveDeltaNullspacePenaltyTests(unittest.TestCase):
    def _assert_matches_dense_oracle(
        self,
        *,
        dtype: torch.dtype,
        preserve_row_magnitudes: bool,
        pass_scale: bool,
        pass_W_Us: bool,
        with_zero_row: bool,
    ) -> None:
        generator = torch.Generator().manual_seed(303)
        d_out, d_in, rank, n_cap = 53, 61, 4, 14

        W = torch.randn(d_out, d_in, generator=generator, dtype=dtype)
        A_init = 0.08 * torch.randn(rank, d_in, generator=generator, dtype=dtype)
        C_init = 0.08 * torch.randn(d_out, rank, generator=generator, dtype=dtype)
        if with_zero_row:
            W[0].zero_()
            C_init[0].zero_()
        norms = torch.linalg.vector_norm(W, dim=1)

        X_cap = torch.randn(n_cap, d_in, generator=generator, dtype=dtype)
        basis = collect_capability_basis(X_cap, energy_threshold=0.95, max_rank=10)
        U_s = basis.U.to(dtype) * basis.singular_values.to(dtype).unsqueeze(0)

        # Dense oracle: ((diag(s)(W + C @ A) - W) @ U_s).square().sum() / total_energy
        A_ref = A_init.clone().requires_grad_(True)
        C_ref = C_init.clone().requires_grad_(True)
        C_eff_ref = (
            C_ref.masked_fill((norms == 0).unsqueeze(1), 0.0)
            if with_zero_row
            else C_ref
        )
        if preserve_row_magnitudes:
            edited = W + C_eff_ref @ A_ref
            edited_norms = torch.linalg.vector_norm(edited, dim=1)
            zero_mask = norms == 0
            s_ref = norms.masked_fill(zero_mask, 1.0) / edited_norms.masked_fill(
                zero_mask, 1.0
            )
            delta_dense = s_ref.unsqueeze(1) * edited - W
        else:
            delta_dense = C_eff_ref @ A_ref
        expected_loss = (delta_dense @ U_s).square().sum() / max(
            basis.total_energy, 1e-12
        )
        expected_dA, expected_dC = torch.autograd.grad(expected_loss, (A_ref, C_ref))

        # Low-rank implementation under dense-temporary guard.
        A = A_init.clone().requires_grad_(True)
        C = C_init.clone().requires_grad_(True)
        C_eff = C.masked_fill((norms == 0).unsqueeze(1), 0.0) if with_zero_row else C

        precomputed_W_Us = (W @ U_s) if pass_W_Us else None
        allowed = {W.untyped_storage().data_ptr()}

        with _RejectShapeAllocation((d_out, d_in), allowed_ptrs=allowed):
            precomputed_scale = (
                row_scale(W, norms, A, C_eff)
                if (preserve_row_magnitudes and pass_scale)
                else None
            )
            actual_loss = effective_delta_nullspace_penalty(
                W,
                norms,
                A,
                C_eff,
                basis,
                preserve_row_magnitudes=preserve_row_magnitudes,
                scale=precomputed_scale,
                W_Us=precomputed_W_Us,
            )
            actual_dA, actual_dC = torch.autograd.grad(actual_loss, (A, C))

        tol = (1e-9, 1e-10) if dtype == torch.float64 else (1e-5, 1e-5)
        torch.testing.assert_close(actual_loss, expected_loss, rtol=tol[0], atol=tol[1])
        torch.testing.assert_close(actual_dA, expected_dA, rtol=tol[0], atol=tol[1])
        torch.testing.assert_close(actual_dC, expected_dC, rtol=tol[0], atol=tol[1])

    def test_forward_and_backward_match_dense_oracle_without_dense_temporaries(
        self,
    ) -> None:
        for dtype in (torch.float32, torch.float64):
            for preserve in (False, True):
                for pass_scale in (False, True) if preserve else (False,):
                    for pass_W_Us in (False, True) if preserve else (False,):
                        for zero_row in (False, True):
                            with self.subTest(
                                dtype=dtype,
                                preserve=preserve,
                                pass_scale=pass_scale,
                                pass_W_Us=pass_W_Us,
                                zero_row=zero_row,
                            ):
                                self._assert_matches_dense_oracle(
                                    dtype=dtype,
                                    preserve_row_magnitudes=preserve,
                                    pass_scale=pass_scale,
                                    pass_W_Us=pass_W_Us,
                                    with_zero_row=zero_row,
                                )

    def test_hard_nullspace_projected_A_has_zero_additive_penalty(self) -> None:
        generator = torch.Generator().manual_seed(404)
        W = torch.randn(32, 48, generator=generator)
        norms = torch.linalg.vector_norm(W, dim=1)
        X_cap = torch.randn(10, 48, generator=generator)
        basis = collect_capability_basis(
            X_cap, energy_threshold=1.0, max_rank=48, ridge=0.0
        )

        A = torch.randn(4, 48, generator=generator)
        C = torch.randn(32, 4, generator=generator)
        A_proj = project_into_nullspace(A, basis, ridge=0.0, strength=1.0)

        penalty = effective_delta_nullspace_penalty(
            W, norms, A_proj, C, basis, preserve_row_magnitudes=False
        )
        self.assertLess(penalty.item(), 1e-10)

    def test_empty_basis_penalty_is_differentiable_zero(self) -> None:
        W = torch.randn(12, 16)
        norms = torch.linalg.vector_norm(W, dim=1)
        A = torch.randn(2, 16, requires_grad=True)
        C = torch.randn(12, 2, requires_grad=True)
        basis = collect_capability_basis(torch.zeros(4, 16))

        loss = effective_delta_nullspace_penalty(
            W, norms, A, C, basis, preserve_row_magnitudes=True
        )
        self.assertEqual(loss.item(), 0.0)
        dA, dC = torch.autograd.grad(loss, (A, C))
        torch.testing.assert_close(dA, torch.zeros_like(A))
        torch.testing.assert_close(dC, torch.zeros_like(C))


if __name__ == "__main__":
    unittest.main()
