# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Next-Gen Heretic contributors

import math
import unittest
from typing import Any

import torch
from torch import Tensor

from heretic.modifiers.ara import Parameters, ara_loss
from heretic.modifiers.ara_math import input_span_basis
from heretic.modifiers.warm_start import compute_procrustes_warm_start

D_IN, D_OUT = 48, 32


class WarmStartTests(unittest.TestCase):
    def setUp(self) -> None:
        self.generator = torch.Generator().manual_seed(7)
        self.W = self.randn(D_OUT, D_IN) / D_IN**0.5
        self.bias = self.randn(D_OUT)
        self.good = self.randn(20, D_IN)
        self.bad = self.randn(14, D_IN) + 1.5 * self.randn(D_IN)

    def randn(self, *shape: int) -> Tensor:
        return torch.randn(*shape, generator=self.generator)

    def output(self, x: Tensor) -> Tensor:
        return x @ self.W.T + self.bias

    def solve(
        self, good: Tensor, bad: Tensor, rank: int, **kwargs: Any
    ) -> tuple[Tensor, Tensor]:
        A, B = compute_procrustes_warm_start(
            self.W, good, bad, self.output(good), self.output(bad), rank=rank, **kwargs
        )
        self.assertEqual(A.shape, (rank, D_IN))
        self.assertEqual(B.shape, (D_OUT, rank))
        for t in (A, B):
            self.assertEqual(t.dtype, torch.float32)
            self.assertTrue(torch.isfinite(t).all())
        return A, B

    def loss(self, delta: Tensor, neighbor_count: int) -> float:
        good, bad = self.output(self.good), self.output(self.bad)
        return ara_loss(
            good,
            bad,
            good + self.good @ delta.T,
            bad + self.bad @ delta.T,
            Parameters(0, 1, 0.5, 0.2, 0.5, neighbor_count),
        ).item()

    def test_initial_ara_loss_beats_zero_and_random_initialization(self) -> None:
        for rank in (1, 4, 16):
            A, B = self.solve(self.good, self.bad, rank)
            # PEFT's initialization has B = 0, so its loss is that of the original
            # weights. Random values for both factors are included for comparison.
            random_A, random_B = torch.empty(rank, D_IN), torch.empty(D_OUT, rank)
            for t in (random_A, random_B):
                torch.nn.init.kaiming_uniform_(
                    t, a=math.sqrt(5), generator=self.generator
                )
            for neighbor_count in (1, 5, 14):
                with self.subTest(rank=rank, neighbor_count=neighbor_count):
                    warm = self.loss(B @ A, neighbor_count)
                    zero = self.loss(torch.zeros(D_OUT, D_IN), neighbor_count)
                    self.assertLess(warm, zero - 0.01)
                    self.assertLess(
                        warm, self.loss(random_B @ random_A, neighbor_count)
                    )

    def test_solves_the_regularized_reduced_rank_regression(self) -> None:
        ridge, strength, rank = 0.1, 0.8, 3
        X = torch.cat((self.good / 20**0.5, self.bad / 14**0.5)).double()
        good_output, bad_output = self.output(self.good), self.output(self.bad)
        T = torch.zeros(34, D_OUT, dtype=torch.float64)
        T[20:] = strength * (good_output.mean(dim=0) - bad_output) / 14**0.5
        penalty = ridge * torch.linalg.svdvals(X).square().mean()

        def objective(A: Tensor, B: Tensor) -> Tensor:
            delta = B @ A
            return (X @ delta.T - T).square().sum() + penalty * delta.square().sum()

        A, B = (
            t.double().requires_grad_()
            for t in self.solve(
                self.good, self.bad, rank, ridge=ridge, steer_strength=strength
            )
        )
        value = objective(A, B)
        for gradient in torch.autograd.grad(value, (A, B)):
            self.assertLess(gradient.abs().max().item(), 1e-5)
        # The unconstrained ridge solution, truncated without regard to
        # the metric of the regression, must not be any better.
        full = torch.linalg.solve(
            X.T @ X + penalty * torch.eye(D_IN, dtype=torch.float64), X.T @ T
        ).T
        U, S, Vh = torch.linalg.svd(full)
        self.assertLess(
            value.item(), objective(Vh[:rank], U[:, :rank] * S[:rank]).item()
        )

    def test_scaling_leaves_the_effective_update_unchanged(self) -> None:
        A, B = self.solve(self.good, self.bad, 4)
        for scaling in (0.375, -2.0):
            scaled_A, scaled_B = self.solve(self.good, self.bad, 4, scaling=scaling)
            torch.testing.assert_close(
                scaling * scaled_B @ scaled_A, B @ A, atol=1e-5, rtol=1e-5
            )

    def test_rows_stay_in_a_rank_deficient_input_span(self) -> None:
        inputs = self.randn(5, D_IN)
        good, bad = inputs[:2].repeat(4, 1), inputs[2:].repeat(3, 1)
        basis = input_span_basis(good, bad)
        self.assertEqual(basis.shape[1], 5)
        for rank in (2, 5, 12):
            with self.subTest(rank=rank):
                A, B = self.solve(good, bad, rank)
                torch.testing.assert_close(
                    (A @ basis) @ basis.T, A, atol=1e-6, rtol=1e-5
                )
                self.assertGreater((B @ A).norm().item(), 0.1)
                # Every direction of the span is available to the optimizer.
                self.assertEqual(int(torch.linalg.matrix_rank(A)), min(rank, 5))
                self.assertFalse(A[5:].any() or B[:, 5:].any())

    def test_spare_rows_remain_trainable(self) -> None:
        # A single bad prompt needs a single component.
        A, B = self.solve(self.good, self.bad[:1], 6)
        self.assertTrue(B[:, 0].any())
        self.assertLess(B[:, 1:].abs().max().item(), 1e-6)
        norms = A[1:].norm(dim=1)
        torch.testing.assert_close(norms, torch.full((5,), 1 / math.sqrt(3)))
        self.assertLess((A[1:] @ A[0]).abs().max().item(), 1e-5)

    def test_degenerate_inputs(self) -> None:
        # No inputs to act on.
        A, B = self.solve(torch.zeros(3, D_IN), torch.zeros(2, D_IN), 4)
        self.assertFalse(A.any() or B.any())
        # Nothing to steer.
        same = self.good[:1]
        A, B = self.solve(same, same, 4)
        self.assertFalse(B.any())
        _, B = self.solve(self.good, self.bad, 4, steer_strength=0.0)
        self.assertFalse(B.any())
        # Single prompts, tiny activations, and no ridge.
        for scale in (1.0, 1e-6):
            self.solve(scale * self.good[:1], scale * self.bad[:1], 3, ridge=0.0)

    def test_zero_weight_rows_are_frozen(self) -> None:
        self.W[3] = 0
        _, B = self.solve(self.good, self.bad, 4)
        self.assertFalse(B[3].any())
        self.assertTrue(B[2].any())

    def test_invalid_arguments_are_rejected(self) -> None:
        good, bad = self.good, self.bad
        with self.assertRaises(ValueError):
            self.solve(good[:0], bad, 4)
        with self.assertRaises(ValueError):
            self.solve(good * float("nan"), bad, 4)
        for rank, kwargs in ((0, {}), (4, {"scaling": 0.0}), (4, {"ridge": -1.0})):
            with self.assertRaises(ValueError):
                self.solve(good, bad, rank, **kwargs)
        with self.assertRaises(ValueError):
            compute_procrustes_warm_start(
                self.W, good, bad, good, self.output(bad), rank=4
            )


if __name__ == "__main__":
    unittest.main()
