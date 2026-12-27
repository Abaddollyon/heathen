# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Next-Gen Heretic contributors

import math
import unittest
from dataclasses import replace

import torch
import torch.linalg as LA
from torch import Tensor

from heretic.contracts import EditMode, EditPlan, TargetEdit
from heretic.soup import (
    compute_effective_delta,
    scale_edit_plan,
    soup_edit_plans,
)

KEY_O = "model.layers.0.self_attn.o_proj.weight"
KEY_D = "model.layers.1.mlp.down_proj.weight"
KEY_G = "model.layers.2.mlp.down_proj.weight"


def _make_target(
    key: str,
    W: Tensor,
    *,
    rank: int = 2,
    scaling: float = 1.0,
    mode: EditMode = "additive",
    seed: int = 0,
    magnitude: float = 0.05,
) -> TargetEdit:
    generator = torch.Generator().manual_seed(seed)
    d_out, d_in = W.shape
    A = torch.randn(rank, d_in, generator=generator, dtype=torch.float32) * magnitude
    B = torch.randn(d_out, rank, generator=generator, dtype=torch.float32)
    norms = LA.vector_norm(W.float(), dim=1) if mode == "fixed_magnitude" else None
    if norms is not None:
        B = B.masked_fill((norms == 0).unsqueeze(1), 0.0)
    return TargetEdit(
        base_weight_key=key,
        module_name="base_model.model." + key.removesuffix(".weight"),
        shape=(d_out, d_in),
        lora_A=A,
        lora_B=B,
        scaling=scaling,
        mode=mode,
        original_row_norms=norms,
    )


def _make_plan(
    *targets: TargetEdit,
    base_model: str = "test/model",
    algorithm: str = "ara",
) -> EditPlan:
    return EditPlan(
        version="1",
        base_model=base_model,
        base_revision="rev1",
        algorithm=algorithm,
        targets=list(targets),
    )


def _random_invertible(rank: int, seed: int) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    # Well-conditioned random invertible matrix: Q @ diag(scales) @ R
    q, _ = LA.qr(torch.randn(rank, rank, generator=generator, dtype=torch.float64))
    r, _ = LA.qr(torch.randn(rank, rank, generator=generator, dtype=torch.float64))
    scales = torch.linspace(0.7, 2.3, rank, dtype=torch.float64)
    return (q * scales) @ r.T


def _transform_basis(target: TargetEdit, G: Tensor) -> TargetEdit:
    """Apply invertible basis change A' = G A, B' = B G^{-1} leaving B A unchanged."""
    G_inv = LA.inv(G)
    A_new = (G @ target.lora_A.double()).to(torch.float32)
    B_new = (target.lora_B.double() @ G_inv).to(torch.float32)
    return replace(target, lora_A=A_new, lora_B=B_new)


class ComputeEffectiveDeltaTests(unittest.TestCase):
    def test_additive_and_fixed_magnitude_exactness(self) -> None:
        generator = torch.Generator().manual_seed(1)
        W = torch.randn(24, 32, generator=generator)
        W[0].zero_()

        add_target = _make_target(
            KEY_O, W, rank=3, scaling=0.5, mode="additive", seed=2
        )
        delta_add = compute_effective_delta(add_target)
        torch.testing.assert_close(
            delta_add,
            0.5 * (add_target.lora_B @ add_target.lora_A),
            rtol=1e-6,
            atol=1e-6,
        )

        fm_target = _make_target(
            KEY_O, W, rank=3, scaling=0.75, mode="fixed_magnitude", seed=3
        )
        delta_fm = compute_effective_delta(fm_target, W)
        T = W + 0.75 * (fm_target.lora_B @ fm_target.lora_A)
        norms = LA.vector_norm(W, dim=1)
        t_norms = LA.vector_norm(T, dim=1)
        expected_scales = torch.where(
            norms > 0, norms / t_norms.masked_fill(norms == 0, 1.0), 1.0
        )
        expected_delta = expected_scales.unsqueeze(1) * T - W
        torch.testing.assert_close(delta_fm, expected_delta, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(delta_fm[0], torch.zeros(32), rtol=0, atol=0)

    def test_fixed_magnitude_requires_base_weight_unless_factor_only(self) -> None:
        W = torch.randn(16, 20)
        fm_target = _make_target(KEY_O, W, mode="fixed_magnitude", seed=4)
        with self.assertRaisesRegex(ValueError, "base_weight"):
            compute_effective_delta(fm_target)
        factor_only = compute_effective_delta(fm_target, allow_factor_only=True)
        torch.testing.assert_close(
            factor_only, fm_target.scaling * (fm_target.lora_B @ fm_target.lora_A)
        )

    def test_inactive_target_returns_zeros(self) -> None:
        W = torch.randn(12, 16)
        inactive = replace(
            _make_target(KEY_O, W, mode="fixed_magnitude", seed=5), active=False
        )
        delta = compute_effective_delta(inactive, W)
        torch.testing.assert_close(delta, torch.zeros_like(W))


class SoupEditPlansTests(unittest.TestCase):
    def test_lora_basis_invariance_across_methods_and_modes(self) -> None:
        generator = torch.Generator().manual_seed(10)
        W = torch.randn(28, 36, generator=generator)

        G = _random_invertible(rank=3, seed=101)
        H = _random_invertible(rank=3, seed=202)

        for mode in ("additive", "fixed_magnitude"):
            t0 = _make_target(KEY_O, W, rank=3, scaling=0.8, mode=mode, seed=11)
            t1 = _make_target(KEY_O, W, rank=3, scaling=1.2, mode=mode, seed=12)
            t0_rot = _transform_basis(t0, G)
            t1_rot = _transform_basis(t1, H)

            # Confirm naive factor averaging fails badly under basis transforms.
            naive_orig = (
                0.25
                * (t0.scaling * t0.lora_B + t1.scaling * t1.lora_B)
                @ (t0.lora_A + t1.lora_A)
            )
            naive_rot = (
                0.25
                * (t0_rot.scaling * t0_rot.lora_B + t1_rot.scaling * t1_rot.lora_B)
                @ (t0_rot.lora_A + t1_rot.lora_A)
            )
            self.assertGreater((naive_orig - naive_rot).norm().item(), 0.5)

            plan0, plan1 = _make_plan(t0), _make_plan(t1)
            plan0_rot, plan1_rot = _make_plan(t0_rot), _make_plan(t1_rot)

            for method in ("linear", "slerp", "ties"):
                for target_rank in (None, 6):
                    with self.subTest(
                        mode=mode, method=method, target_rank=target_rank
                    ):
                        weights = {KEY_O: W} if mode == "fixed_magnitude" else None
                        souped = soup_edit_plans(
                            [plan0, plan1],
                            weights=[0.35, 0.65],
                            method=method,
                            target_rank=target_rank,
                            ties_density=0.6,
                            base_weights=weights,
                        )
                        souped_rot = soup_edit_plans(
                            [plan0_rot, plan1_rot],
                            weights=[0.35, 0.65],
                            method=method,
                            target_rank=target_rank,
                            ties_density=0.6,
                            base_weights=weights,
                        )
                        d_orig = compute_effective_delta(souped.targets[0], W)
                        d_rot = compute_effective_delta(souped_rot.targets[0], W)
                        torch.testing.assert_close(d_orig, d_rot, rtol=1e-5, atol=1e-5)

    def test_slerp_preserves_exact_norm_on_equal_norm_orthogonal_deltas(self) -> None:
        # Construct two rank-2 orthogonal deltas with identical Frobenius norm 3.0.
        d_out, d_in = 16, 20
        A0 = torch.zeros(2, d_in)
        A0[0, 0] = 1.0
        A0[1, 1] = 1.0
        B0 = torch.zeros(d_out, 2)
        B0[0, 0] = 3.0 / math.sqrt(2.0)
        B0[1, 1] = 3.0 / math.sqrt(2.0)

        A1 = torch.zeros(2, d_in)
        A1[0, 2] = 1.0
        A1[1, 3] = 1.0
        B1 = torch.zeros(d_out, 2)
        B1[2, 0] = 3.0 / math.sqrt(2.0)
        B1[3, 1] = 3.0 / math.sqrt(2.0)

        t0 = TargetEdit(
            KEY_O, "m.0", (d_out, d_in), A0, B0, scaling=1.0, mode="additive"
        )
        t1 = TargetEdit(
            KEY_O, "m.0", (d_out, d_in), A1, B1, scaling=1.0, mode="additive"
        )
        d0 = compute_effective_delta(t0)
        d1 = compute_effective_delta(t1)
        self.assertAlmostEqual((d0 * d1).sum().item(), 0.0, places=6)
        self.assertAlmostEqual(d0.norm().item(), 3.0, places=5)
        self.assertAlmostEqual(d1.norm().item(), 3.0, places=5)

        for w1 in (0.25, 0.5, 0.75):
            with self.subTest(w1=w1):
                souped = soup_edit_plans(
                    [_make_plan(t0), _make_plan(t1)],
                    weights=[1.0 - w1, w1],
                    method="slerp",
                    target_rank=4,
                )
                d_soup = compute_effective_delta(souped.targets[0])
                self.assertAlmostEqual(d_soup.norm().item(), 3.0, places=5)
                cos0 = (d_soup * d0).sum().item() / (
                    d_soup.norm().item() * d0.norm().item()
                )
                cos1 = (d_soup * d1).sum().item() / (
                    d_soup.norm().item() * d1.norm().item()
                )
                self.assertAlmostEqual(cos0, math.cos(w1 * math.pi / 2.0), places=5)
                self.assertAlmostEqual(cos1, math.sin(w1 * math.pi / 2.0), places=5)

    def test_slerp_collinear_and_zero_fallbacks(self) -> None:
        W = torch.randn(12, 16)
        t0 = _make_target(KEY_O, W, rank=2, seed=21)
        # Collinear: d1 = 2 * d0
        t1 = replace(t0, lora_B=2.0 * t0.lora_B)
        souped_collinear = soup_edit_plans(
            [_make_plan(t0), _make_plan(t1)],
            weights=[0.4, 0.6],
            method="slerp",
            target_rank=2,
        )
        d0 = compute_effective_delta(t0)
        expected = 0.4 * d0 + 0.6 * (2.0 * d0)
        torch.testing.assert_close(
            compute_effective_delta(souped_collinear.targets[0]),
            expected,
            rtol=1e-5,
            atol=1e-5,
        )

        # Zero delta fallback (target absent in plan 1).
        souped_zero = soup_edit_plans(
            [_make_plan(t0), _make_plan()],
            weights=[0.7, 0.3],
            method="slerp",
            target_rank=2,
        )
        torch.testing.assert_close(
            compute_effective_delta(souped_zero.targets[0]),
            0.7 * d0,
            rtol=1e-5,
            atol=1e-5,
        )

    def test_ties_trimming_sign_election_and_disjoint_mean(self) -> None:
        # Full-rank 2x2 deltas so SVD refit at rank=2 is exact.
        eye = torch.eye(2)
        d0 = torch.tensor([[+4.0, +0.1], [-3.0, +0.2]])
        d1 = torch.tensor([[+2.0, -0.1], [-1.5, +0.2]])
        d2 = torch.tensor([[-1.0, +5.0], [+0.2, -0.1]])

        plans = [
            _make_plan(
                TargetEdit(KEY_O, "m.0", (2, 2), eye, d, scaling=1.0, mode="additive")
            )
            for d in (d0, d1, d2)
        ]

        # ties_density=0.5 keeps top 2 entries per 2x2 matrix:
        # trimmed0 = [[+4.0, 0.0], [-3.0, 0.0]]
        # trimmed1 = [[+2.0, 0.0], [-1.5, 0.0]]
        # trimmed2 = [[-1.0, +5.0], [0.0, 0.0]]
        # Equal weights:
        # (0,0): +4 + 2 - 1 = +5 > 0 -> matches {+4, +2} -> disjoint mean = +3.0
        # (0,1): +5 > 0 -> matches {+5} -> disjoint mean = +5.0
        # (1,0): -3 - 1.5 = -4.5 < 0 -> matches {-3, -1.5} -> disjoint mean = -2.25
        # (1,1): all trimmed to 0 -> 0.0
        souped = soup_edit_plans(plans, method="ties", ties_density=0.5, target_rank=2)
        expected = torch.tensor([[3.0, 5.0], [-2.25, 0.0]])
        torch.testing.assert_close(
            compute_effective_delta(souped.targets[0]), expected, rtol=1e-5, atol=1e-5
        )

        # Weighted sign election: heavily weighting plan 2 flips (0,0) sign to negative.
        # (0,0): 0.1*(+4) + 0.1*(+2) + 0.8*(-1) = -0.2 < 0 -> only plan 2 matches -> -1.0
        souped_weighted = soup_edit_plans(
            plans,
            weights=[0.1, 0.1, 0.8],
            method="ties",
            ties_density=0.5,
            target_rank=2,
        )
        expected_weighted = torch.tensor([[-1.0, 5.0], [-2.25, 0.0]])
        torch.testing.assert_close(
            compute_effective_delta(souped_weighted.targets[0]),
            expected_weighted,
            rtol=1e-5,
            atol=1e-5,
        )

    def test_union_of_targets_and_balanced_svd_factors(self) -> None:
        W0 = torch.randn(16, 20)
        W1 = torch.randn(16, 20)
        W2 = torch.randn(16, 20)
        t0 = _make_target(KEY_O, W0, rank=2, seed=31)
        t1a = _make_target(KEY_D, W1, rank=2, seed=32)
        t1b = _make_target(KEY_D, W1, rank=4, seed=33)
        t2 = _make_target(KEY_G, W2, rank=3, seed=34)

        souped = soup_edit_plans(
            [_make_plan(t0, t1a), _make_plan(t1b, t2)],
            weights=[0.25, 0.75],
            method="linear",
        )
        keys = [t.base_weight_key for t in souped.targets]
        self.assertEqual(keys, [KEY_O, KEY_D, KEY_G])

        # Verify balanced factor norms and scaling=1.0.
        for target in souped.targets:
            self.assertEqual(target.scaling, 1.0)
            row_a = LA.vector_norm(target.lora_A, dim=1)
            col_b = LA.vector_norm(target.lora_B, dim=0)
            torch.testing.assert_close(row_a, col_b, rtol=1e-5, atol=1e-5)

        # Missing target in plan 1 contributes zero delta.
        torch.testing.assert_close(
            compute_effective_delta(souped.targets[0]),
            0.25 * compute_effective_delta(t0),
            rtol=1e-5,
            atol=1e-5,
        )
        # Missing target in plan 0 contributes zero delta.
        torch.testing.assert_close(
            compute_effective_delta(souped.targets[2]),
            0.75 * compute_effective_delta(t2),
            rtol=1e-5,
            atol=1e-5,
        )

    def test_fixed_magnitude_souping_preserves_row_norms(self) -> None:
        generator = torch.Generator().manual_seed(41)
        W = torch.randn(24, 32, generator=generator)
        W[2].zero_()
        t0 = _make_target(KEY_O, W, rank=2, mode="fixed_magnitude", seed=42)
        t1 = _make_target(KEY_O, W, rank=2, mode="fixed_magnitude", seed=43)

        souped = soup_edit_plans(
            [_make_plan(t0), _make_plan(t1)],
            weights=[0.5, 0.5],
            method="linear",
            base_weights={KEY_O: W},
            preserve_row_magnitudes="auto",
        )
        target = souped.targets[0]
        self.assertEqual(target.mode, "fixed_magnitude")
        self.assertIsNotNone(target.original_row_norms)
        assert target.original_row_norms is not None
        torch.testing.assert_close(target.original_row_norms, LA.vector_norm(W, dim=1))

        edited = W + compute_effective_delta(target, W)
        torch.testing.assert_close(
            LA.vector_norm(edited, dim=1),
            LA.vector_norm(W, dim=1),
            rtol=1e-5,
            atol=1e-5,
        )

        # preserve_row_magnitudes="never" outputs additive mode.
        souped_add = soup_edit_plans(
            [_make_plan(t0), _make_plan(t1)],
            base_weights={KEY_O: W},
            preserve_row_magnitudes="never",
        )
        self.assertEqual(souped_add.targets[0].mode, "additive")
        self.assertIsNone(souped_add.targets[0].original_row_norms)

    def test_soup_validation_errors(self) -> None:
        W = torch.randn(12, 16)
        p0 = _make_plan(_make_target(KEY_O, W, seed=51), base_model="model-a")
        p1 = _make_plan(_make_target(KEY_O, W, seed=52), base_model="model-b")
        p0b = _make_plan(_make_target(KEY_O, W, seed=53), base_model="model-a")

        with self.assertRaises(ValueError):
            soup_edit_plans([])
        with self.assertRaisesRegex(ValueError, "base_model"):
            soup_edit_plans([p0, p1])
        with self.assertRaisesRegex(ValueError, "SLERP"):
            soup_edit_plans([p0], method="slerp")
        with self.assertRaisesRegex(ValueError, "SLERP"):
            soup_edit_plans([p0, p0b, p0b], method="slerp")
        with self.assertRaisesRegex(ValueError, "positive"):
            soup_edit_plans([p0, p0b], weights=[1.0, 0.0])
        with self.assertRaisesRegex(ValueError, "weights"):
            soup_edit_plans([p0, p0b], weights=[1.0])
        with self.assertRaisesRegex(ValueError, "base_weights"):
            soup_edit_plans([p0, p0b], preserve_row_magnitudes="always")


class ScaleEditPlanTests(unittest.TestCase):
    def test_scale_additive_plan_zero_one_and_amplified(self) -> None:
        W = torch.randn(16, 20)
        plan = _make_plan(
            _make_target(KEY_O, W, rank=2, scaling=0.5, mode="additive", seed=61)
        )
        orig_delta = compute_effective_delta(plan.targets[0])

        zeroed = scale_edit_plan(plan, 0.0)
        torch.testing.assert_close(
            compute_effective_delta(zeroed.targets[0]), torch.zeros_like(orig_delta)
        )

        unit = scale_edit_plan(plan, 1.0)
        torch.testing.assert_close(compute_effective_delta(unit.targets[0]), orig_delta)

        boosted = scale_edit_plan(plan, 1.75)
        torch.testing.assert_close(
            compute_effective_delta(boosted.targets[0]),
            1.75 * orig_delta,
            rtol=1e-5,
            atol=1e-5,
        )

    def test_scale_fixed_magnitude_plan(self) -> None:
        generator = torch.Generator().manual_seed(71)
        W = torch.randn(20, 24, generator=generator)
        plan = _make_plan(
            _make_target(
                KEY_O, W, rank=2, mode="fixed_magnitude", seed=72, magnitude=0.05
            )
        )
        orig_delta = compute_effective_delta(plan.targets[0], W)

        # strength=0.0 works even without base_weights and yields exact zero delta.
        zeroed = scale_edit_plan(plan, 0.0)
        torch.testing.assert_close(
            compute_effective_delta(zeroed.targets[0], W), torch.zeros_like(W)
        )

        # strength=1.0 preserves exact original delta without base_weights.
        unit = scale_edit_plan(plan, 1.0)
        torch.testing.assert_close(
            compute_effective_delta(unit.targets[0], W),
            orig_delta,
            rtol=1e-5,
            atol=1e-5,
        )

        # Non-trivial strength scales effective delta monotonically and preserves row norms.
        half = scale_edit_plan(plan, 0.5, base_weights={KEY_O: W})
        stronger = scale_edit_plan(plan, 1.5, base_weights={KEY_O: W})
        d_half = compute_effective_delta(half.targets[0], W)
        d_strong = compute_effective_delta(stronger.targets[0], W)

        self.assertLess(d_half.norm().item(), orig_delta.norm().item())
        self.assertGreater(d_strong.norm().item(), orig_delta.norm().item())
        torch.testing.assert_close(
            LA.vector_norm(W + d_half, dim=1),
            LA.vector_norm(W, dim=1),
            rtol=1e-5,
            atol=1e-5,
        )
        torch.testing.assert_close(
            LA.vector_norm(W + d_strong, dim=1),
            LA.vector_norm(W, dim=1),
            rtol=1e-5,
            atol=1e-5,
        )

        # Requires base_weights unless allow_factor_only=True.
        with self.assertRaisesRegex(ValueError, "base_weights"):
            scale_edit_plan(plan, 0.5)
        factor_scaled = scale_edit_plan(plan, 0.5, allow_factor_only=True)
        torch.testing.assert_close(
            factor_scaled.targets[0].lora_B, 0.5 * plan.targets[0].lora_B
        )

        with self.assertRaises(ValueError):
            scale_edit_plan(plan, -0.25)


if __name__ == "__main__":
    unittest.main()
