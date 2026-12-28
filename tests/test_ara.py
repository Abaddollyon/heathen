# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

import math
import unittest
from typing import Any

import torch

from heathen.modifiers.ara import Parameters, Settings, ara_loss
from heathen.modifiers.ara_math import (
    compute_gated_spectral_bound,
    mean_distances_to_knn,
)


class SpectralBoundTests(unittest.TestCase):
    def test_exact_formula_and_dense_gate_sweep(self) -> None:
        rng = torch.Generator().manual_seed(40)
        # Include wide and tall matrices and a rank larger than either dimension.
        for rows, cols, rank in ((13, 7, 3), (6, 11, 1), (3, 5, 7)):
            w = torch.randn(rows, cols, generator=rng)
            a = torch.randn(rank, cols, dtype=torch.float64, generator=rng)
            b = torch.randn(rows, rank, generator=rng).bfloat16()
            scales = torch.linspace(0.25, 1.75, rows, dtype=torch.float64)
            for scale in (None, torch.ones(rows), scales):
                with self.subTest(shape=w.shape, rank=rank, scale=scale):
                    bound = compute_gated_spectral_bound(w, a, b, -0.375, scale)
                    self.assertIsInstance(bound, float)
                    s = torch.ones(rows).double() if scale is None else scale.double()
                    h = s - 1
                    u = -0.375 * (b.double() @ a)
                    base = w.double()
                    norm = torch.linalg.svdvals(base)[0]
                    expected = (
                        h.abs().max()
                        + (
                            torch.linalg.svdvals(s[:, None] * u)[0]
                            + 0.25 * torch.linalg.svdvals(h[:, None] * u)[0]
                        )
                        / norm
                    )
                    self.assertAlmostEqual(bound, expected.item(), places=12)
                    gates = torch.linspace(0, 1, 101, dtype=torch.float64)[
                        :, None, None
                    ]
                    edited = (1 + gates * h[:, None]) * (base + gates * u)
                    relative = torch.linalg.svdvals(edited - base)[:, 0] / norm
                    self.assertLessEqual(relative.max().item(), bound + 1e-12)
                    if not h.any():
                        self.assertAlmostEqual(relative[-1].item(), bound, places=12)

    def test_zero_update_and_zero_base(self) -> None:
        w = torch.eye(3)
        z = torch.zeros_like(w)
        for base in (w, z):
            for a, b, scaling in ((w, z, 1.0), (z, w, 2.0), (w, w, 0.0)):
                for scale in (None, torch.ones(3)):
                    self.assertEqual(
                        compute_gated_spectral_bound(base, a, b, scaling, scale), 0.0
                    )
        self.assertEqual(
            compute_gated_spectral_bound(w, z, w, 1.0, torch.tensor([1.0, 1.25, 0.5])),
            0.5,
        )
        self.assertEqual(compute_gated_spectral_bound(z, w, w, 1.0), math.inf)

    def test_exact_cancellation_is_distinct_from_a_tiny_update(self) -> None:
        a = torch.ones(2, 7, dtype=torch.float64)
        b = torch.tensor([[1.0, -1.0]], dtype=torch.float64).repeat(4, 1)
        for w in (torch.eye(4, 7), torch.zeros(4, 7)):
            self.assertEqual(compute_gated_spectral_bound(w, a, b, 1.0), 0.0)
        b[0, 1] += 1e-14
        self.assertGreater(
            compute_gated_spectral_bound(torch.eye(4, 7), a, b, 1.0), 0.0
        )

    def test_invalid_factors_and_row_scales(self) -> None:
        w = torch.eye(3)
        with self.assertRaises(ValueError):
            compute_gated_spectral_bound(w, w[:2], w, 1.0)
        with self.assertRaises(ValueError):
            compute_gated_spectral_bound(w, w, w, math.nan)
        for scale in (torch.ones(2), torch.ones(3, 1), torch.full((3,), math.inf)):
            with self.assertRaises(ValueError):
                compute_gated_spectral_bound(w, w, w, 1.0, scale)


class RepulsionTests(unittest.TestCase):
    def test_settings(self) -> None:
        settings = Settings()
        self.assertEqual(settings.repulsion_mode, "linear")
        self.assertEqual(settings.repulsion_margin, 1.5)
        self.assertEqual(settings.repulsion_beta, 4.0)
        with self.assertRaises(ValueError):
            Settings.model_validate({"repulsion_mode": "unknown"})
        for name in ("repulsion_margin", "repulsion_beta"):
            for value in (0, -1, math.inf, math.nan):
                with (
                    self.subTest(name=name, value=value),
                    self.assertRaises(ValueError),
                ):
                    Settings.model_validate({name: value})

    def test_default_and_linear_match_original_value_and_gradients(self) -> None:
        rng = torch.Generator().manual_seed(65)
        good = torch.randn(5, 7, generator=rng)
        bad = torch.randn(3, 7, generator=rng)
        x = torch.randn(5, 7, generator=rng, requires_grad=True)
        y = torch.randn(3, 7, generator=rng, requires_grad=True)
        params = Parameters(0, 1, 0.7, 0.4, 1.5, 2)
        for normalize in (False, True):
            steer = (
                mean_distances_to_knn(y, good, 2).mean()
                + 1.5 * -mean_distances_to_knn(y, bad, 2).mean()
            )
            if normalize:
                steer = steer / math.sqrt(7)
            original = 0.7 * ((x - good) ** 2).mean() + 0.4 * steer
            expected = torch.autograd.grad(original, (x, y))
            for kwargs in ({}, {"repulsion_mode": "linear"}):
                options: dict[str, Any] = dict(kwargs)
                actual = ara_loss(
                    good, bad, x, y, params, normalize_loss_scales=normalize, **options
                )
                self.assertTrue(torch.equal(actual, original))
                gradients = torch.autograd.grad(actual, (x, y))
                for got, want in zip(gradients, expected, strict=True):
                    self.assertTrue(torch.equal(got, want))

    def test_softplus_matches_fixed_baseline_and_has_a_finite_minimum(self) -> None:
        good = torch.tensor([[2.0]], dtype=torch.float64)
        bad = torch.tensor([[0.0], [2.0]], dtype=torch.float64)
        params = Parameters(0, 1, 1.0, 1.0, 1.5, 2)
        margin, beta = 2.0, 3.0
        # For x > 2, attraction = x - 2 and repulsion distance = x - 1.
        # The original bad-to-bad mean is 1, independent of x.
        minimum = 1 + margin + math.log(1.5 - 1) / beta
        for point in (2.1, minimum, 4.0, 1e6):
            x = torch.tensor([[point]], dtype=torch.float64, requires_grad=True)
            loss = ara_loss(
                good,
                bad,
                good,
                x,
                params,
                knn_epsilon=0,
                repulsion_mode="softplus",
                repulsion_margin=margin,
                repulsion_beta=beta,
            )
            expected = (
                point
                - 2
                + 1.5 * math.log1p(math.exp(beta * (margin - (point - 1)))) / beta
            )
            self.assertAlmostEqual(loss.item(), expected, places=10)
            self.assertGreaterEqual(loss.item(), 0)
            (gradient,) = torch.autograd.grad(loss, (x,))
            if point == minimum:
                self.assertAlmostEqual(gradient.item(), 0.0, places=12)
            elif point < minimum:
                self.assertLess(gradient.item(), 0)
            else:
                self.assertGreater(gradient.item(), 0)
        far = torch.tensor([[1e6]], dtype=torch.float64)
        self.assertLess(ara_loss(good, bad, good, far, params).item(), -1e5)

    def test_softplus_positive_scale_for_coincident_neighbors(self) -> None:
        bad = torch.zeros(1, 4, dtype=torch.float64)
        x = bad.clone().requires_grad_()
        loss = ara_loss(
            bad,
            bad,
            bad,
            x,
            Parameters(0, 1, 1.0, 1.0, 1.5, 1),
            knn_epsilon=0,
            normalize_loss_scales=True,
            repulsion_mode="softplus",
        )
        self.assertGreater(loss.item(), 1.5 * math.log(2) / 4 / math.sqrt(4))
        (gradient,) = torch.autograd.grad(loss, (x,))
        self.assertTrue(torch.equal(gradient, torch.zeros_like(x)))


if __name__ == "__main__":
    unittest.main()
