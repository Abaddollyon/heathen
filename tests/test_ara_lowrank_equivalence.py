# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Next-Gen Heretic contributors

import unittest

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from heretic.modifiers.ara_math import (
    ARANumericalError,
    adapter_output,
    lowrank_squared_row_norms,
    prepare_update,
)


class _RejectDenseTemporary(TorchDispatchMode):
    """Allow existing W and views of it, but no new allocation of its shape."""

    def __init__(self, weight):
        super().__init__()
        self.weight = weight

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        for t in result if isinstance(result, tuple) else (result,):
            if (
                isinstance(t, torch.Tensor)
                and t.shape == self.weight.shape
                and t.untyped_storage().data_ptr()
                != self.weight.untyped_storage().data_ptr()
            ):
                raise AssertionError(f"{func} allocated a dense weight temporary")
        return result


class LowRankEquivalenceTests(unittest.TestCase):
    def _check(self, dtype, rank, preserve, with_bias):
        generator = torch.Generator().manual_seed(17)

        def sample(*shape):
            return torch.randn(*shape, generator=generator, dtype=dtype)

        m, n = 53, 61
        W = sample(m, n)
        W[0].zero_()
        A = (sample(rank, n) * 0.1).requires_grad_()
        B = (sample(m, rank) * 0.1).requires_grad_()
        X, probe = sample(7, n), sample(7, m)
        bias = sample(m) if with_bias else None
        gamma = 0.375
        norms = W.norm(dim=1)
        product = X @ W.T

        # Independently build a dense oracle, excluding the frozen zero row.
        delta = gamma * (B[1:] @ A)
        E = W[1:] + delta
        if preserve:
            E = torch.nn.functional.normalize(E, dim=1) * norms[1:, None]
        expected = torch.nn.functional.linear(X, torch.cat([W[:1], E]), bias)
        reg = (delta.square().sum(1) / (norms[1:] + 1e-8).square()).sum() / m
        expected_grads = torch.autograd.grad(
            (expected * probe).sum() + 0.7 * reg, (A, B)
        )

        with _RejectDenseTemporary(W):
            fitted_B, scale, penalty = prepare_update(
                W,
                norms,
                A,
                B,
                gamma,
                preserve_row_magnitudes=preserve,
                norm_penalty_weight=0.7,
            )
            actual = adapter_output(X, product, A, gamma * fitted_B, scale, bias)
            grads = torch.autograd.grad((actual * probe).sum() + penalty, (A, B))
        self.assertTrue(torch.equal(fitted_B[0], torch.zeros_like(B[0])))
        if preserve:
            assert scale is not None
            self.assertEqual(scale[0].item(), 1.0)
        tol = (1e-9, 1e-10) if dtype == torch.float64 else (1e-4, 2e-5)
        for actual_value, expected_value in zip(
            (actual, penalty, *grads),
            (expected, 0.7 * reg, *expected_grads),
            strict=True,
        ):
            torch.testing.assert_close(
                actual_value, expected_value, rtol=tol[0], atol=tol[1]
            )

    def test_forward_and_backward_match_dense_without_dense_temporaries(self):
        for dtype in (torch.float32, torch.float64):
            for rank in (1, 2, 50):
                for preserve in (False, True):
                    for bias in (False, True):
                        with self.subTest(
                            dtype=dtype, rank=rank, preserve=preserve, bias=bias
                        ):
                            self._check(dtype, rank, preserve, bias)

    def test_cancellation_recomputes_multiple_tiles_with_gradients(self):
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                W = torch.ones(37, 3, dtype=dtype)
                u = W.square().sum(1)
                A = torch.ones(1, 3, dtype=dtype, requires_grad=True)
                B = torch.full((37, 1), -1.9998, dtype=dtype, requires_grad=True)
                expected = (W.double() + 0.5 * B.double() @ A.double()).square().sum(1)
                oracle = torch.autograd.grad(expected.sum(), (A, B))
                with _RejectDenseTemporary(W):
                    q = lowrank_squared_row_norms(W, A, 0.5 * B, u)
                    gradients = torch.autograd.grad(q.sum(), (A, B))
                torch.testing.assert_close(q, expected.to(dtype), rtol=1e-6, atol=1e-15)
                for g, ref in zip(gradients, oracle, strict=True):
                    torch.testing.assert_close(g, ref, rtol=1e-6, atol=1e-12)

    def test_nearly_cancelled_normalized_forward_and_backward(self):
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                W = torch.eye(2, 3, dtype=dtype)
                A = W.new_tensor([[1.0, 2**-13, 0.0]], requires_grad=True)
                B = W.new_tensor([[-2.0], [0.25]], requires_grad=True)
                X = torch.eye(3, dtype=dtype)
                bias = W.new_tensor([0.25, -0.5])
                effective = W.double() + 0.5 * B.double() @ A.double()
                expected = (
                    torch.nn.functional.normalize(effective, dim=1).T + bias.double()
                )
                expected_grads = torch.autograd.grad(expected.sum(), (A, B))
                fitted, scale, _ = prepare_update(
                    W, W.norm(dim=1), A, B, 0.5, preserve_row_magnitudes=True
                )
                actual = adapter_output(X, X @ W.T, A, 0.5 * fitted, scale, bias)
                grads = torch.autograd.grad(actual.sum(), (A, B))
                torch.testing.assert_close(actual, expected.to(dtype))
                for g, ref in zip(grads, expected_grads, strict=True):
                    torch.testing.assert_close(g, ref)

    def test_overflowed_gram_does_not_poison_fallback_gradients(self):
        W = torch.ones(3, 3)
        A = torch.full((1, 3), 1e20, requires_grad=True)
        C = torch.full((3, 1), 1e-20, requires_grad=True)
        q = lowrank_squared_row_norms(W, A, C, W.square().sum(1))
        expected = (W + C @ A).square().sum(1)
        torch.testing.assert_close(q, expected)
        for g, ref in zip(
            torch.autograd.grad(q.sum(), (A, C)),
            torch.autograd.grad(expected.sum(), (A, C)),
            strict=True,
        ):
            torch.testing.assert_close(g, ref, rtol=1e-6, atol=0)

    def test_singular_and_nonfinite_rows_are_errors(self):
        W = torch.ones(1, 3, dtype=torch.float64)
        for value in (-1.0, -1.0 + 1e-13, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ARANumericalError):
                lowrank_squared_row_norms(
                    W, W, W.new_full((1, 1), value), W.square().sum(1)
                )


if __name__ == "__main__":
    unittest.main()
