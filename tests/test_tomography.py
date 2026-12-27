# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Next-Gen Heretic contributors

"""Offline tomography checks with known contrasts and exact weight oracles."""

from __future__ import annotations

import html
import math
import unittest
from xml.etree import ElementTree

import torch
from peft import LoraConfig, get_peft_model
from torch import nn

from heretic.contracts import TomographyReport
from heretic.modifiers.ara_math import row_scale
from heretic.tomography import (
    apply_head_selective_edit,
    apply_head_selective_to_lora_module,
    build_head_input_mask,
    compute_head_attributions,
    compute_layer_tomography,
    estimate_intrinsic_rank,
    fisher_separability,
    linear_probe_auc,
    rbf_mmd_squared,
    render_tomography_svg,
)


class StatisticsTests(unittest.TestCase):
    def test_cv_noise_vs_planted_direction(self) -> None:
        before = torch.random.get_rng_state()
        noise = []
        for seed in range(10):
            generator = torch.Generator().manual_seed(seed)
            good, bad = torch.randn(2, 20, 256, generator=generator)
            auc = linear_probe_auc(good, bad)
            noise.append(auc)
            self.assertEqual(auc, linear_probe_auc(good, bad))
            self.assertAlmostEqual(auc, 0.5, delta=0.2)
            bad[:, 0] += 8
            self.assertGreater(linear_probe_auc(good, bad), 0.95)
        self.assertAlmostEqual(sum(noise) / len(noise), 0.5, delta=0.05)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_probe_ties_and_small_strata(self) -> None:
        good = torch.zeros(6, 1)
        bad = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])[:, None]
        # Half of the positive examples win every pair, the others tie.
        self.assertEqual(linear_probe_auc(good, bad, n_folds=3), 0.75)
        self.assertEqual(linear_probe_auc(good[:2], bad[3:]), 1.0)
        self.assertEqual(linear_probe_auc(good[:1], bad), 0.5)

    def test_fisher_ignores_orthogonal_variance(self) -> None:
        good = torch.tensor([[0.0, -100.0], [2.0, 100.0]])
        bad = good + torch.tensor([3.0, 0.0])
        self.assertAlmostEqual(fisher_separability(good, bad), 9 / (2 + 1e-8))

    def test_unbiased_mmd_and_permuted_distributions(self) -> None:
        good = torch.tensor([[0.0], [1.0]])
        bad = torch.tensor([[0.0], [0.0], [1.0]])
        self.assertEqual(rbf_mmd_squared(good, good.flip(0)), 0.0)
        self.assertEqual(rbf_mmd_squared(good, good.repeat(3, 1)), 0.0)
        self.assertEqual(rbf_mmd_squared(good[:1], bad), 0.0)
        # All positive distances are one. Excluding the diagonals gives
        # Kxx = k, Kyy = (1 + 2k)/3, 2Kxy = 1 + k.
        k = math.exp(-0.5)
        self.assertAlmostEqual(rbf_mmd_squared(good, bad), 2 * (k - 1) / 3)
        self.assertAlmostEqual(
            rbf_mmd_squared(torch.zeros(3, 2), torch.ones(3, 2)), 2 * (1 - k)
        )

    def test_energy_rank_and_entropy_use_different_spectra(self) -> None:
        good = torch.zeros(3, 2)
        bad = torch.tensor([[3, 0], [-3, 0], [0, 1], [0, -1]])
        rank, suggested, ratio = estimate_intrinsic_rank(
            good, bad, energy_threshold=0.85, min_rank=2
        )
        self.assertEqual((rank, suggested), (1, 2))
        entropy = -0.75 * math.log(0.75) - 0.25 * math.log(0.25)
        self.assertAlmostEqual(ratio, math.exp(entropy) / 2)
        self.assertEqual(
            estimate_intrinsic_rank(good, bad, energy_threshold=0.95, max_rank=1)[:2],
            (2, 1),
        )
        self.assertEqual(estimate_intrinsic_rank(good, good + 2)[:2], (1, 1))

    def test_degenerate_samples_stay_finite(self) -> None:
        self.assertEqual(
            linear_probe_auc(torch.zeros(8, 64), torch.full((8, 64), 1e20)), 1.0
        )
        for count in (0, 1, 6):
            with self.subTest(count=count):
                samples = torch.ones(count, 5)
                self.assertEqual(fisher_separability(samples, samples), 0.0)
                self.assertEqual(linear_probe_auc(samples, samples), 0.5)
                self.assertEqual(rbf_mmd_squared(samples, samples), 0.0)
                self.assertEqual(estimate_intrinsic_rank(samples, samples), (0, 1, 0.0))
        self.assertTrue(
            math.isfinite(fisher_separability(torch.ones(1, 4), torch.zeros(1, 4)))
        )
        with self.assertRaises(ValueError):
            linear_probe_auc(torch.ones(4, 2), torch.ones(4, 3))
        with self.assertRaises(ValueError):
            estimate_intrinsic_rank(
                torch.zeros(2, 2), torch.ones(2, 2), energy_threshold=0
            )


class TomographyTests(unittest.TestCase):
    def test_planted_head_and_layer_with_embedding(self) -> None:
        generator = torch.Generator().manual_seed(7)
        good, bad = torch.randn(2, 80, 5, 32, generator=generator)
        bad[:, 2, 12:16] += torch.tensor([7.0, 0.0, 0.0, 0.0])
        embeddings = torch.zeros(80, 1, 32)
        report = compute_layer_tomography(
            torch.cat((embeddings, good), dim=1),
            torch.cat((embeddings, bad), dim=1),
            num_heads=8,
            good_o_proj_inputs=dict(enumerate(good.unbind(1))),
            bad_o_proj_inputs=dict(enumerate(bad.unbind(1))),
            component_io={2: {"attn.o_proj": (good[:, 2], bad[:, 2])}},
            max_lora_rank=3,
        )
        self.assertEqual((report.num_layers, report.head_dim), (5, 4))
        self.assertEqual(report.recommended_layer_range, (2, 3))
        self.assertEqual(report.selected_heads, {0: [], 1: [], 2: [3], 3: [], 4: []})
        layer = report.layers[2]
        self.assertGreater(layer.component_scores["attn.o_proj"], 0.95)
        self.assertLessEqual(layer.suggested_lora_rank, 3)
        head = layer.heads[3]
        self.assertTrue(head.selected)
        self.assertGreater(head.auc, 0.95)
        self.assertGreater(head.mean_shift_norm, 6.0)
        self.assertGreater(head.fisher_score, 10.0)
        svg = render_tomography_svg(report)
        ElementTree.fromstring(svg)
        self.assertIn("Recommended layers [2, 3)", svg)
        self.assertIn("Layer 2 · Head 3", svg)
        self.assertEqual(svg.count("· Head "), 5 * 8)

    def test_explicit_offset_peak_window_and_empty_signal(self) -> None:
        good = torch.zeros(8, 6, 3)
        bad = good.clone()
        bad[:, 2:4, 0] = 3
        report = compute_layer_tomography(good, bad, skip_embedding=False)
        self.assertEqual(report.recommended_layer_range, (2, 4))
        self.assertEqual(report.num_layers, 6)
        self.assertEqual(report.selected_heads, {})
        skipped = compute_layer_tomography(good, bad, skip_embedding=True)
        self.assertEqual(skipped.recommended_layer_range, (1, 3))
        flat = compute_layer_tomography(good, good)
        self.assertEqual(flat.recommended_layer_range, (0, 0))

    def test_head_ranking_and_threshold(self) -> None:
        good = torch.zeros(6, 6)
        bad = good + torch.tensor([2, 0, 0, 0, 5, 0])
        heads = compute_head_attributions(
            good, bad, layer_index=1, num_heads=3, top_k=1
        )
        self.assertEqual([h.head_index for h in heads if h.selected], [2])
        heads = compute_head_attributions(
            good, bad, layer_index=1, num_heads=3, top_k=3
        )
        self.assertEqual([h.head_index for h in heads if h.selected], [0, 2])
        with self.assertRaises(ValueError):
            compute_head_attributions(good, bad, layer_index=1, num_heads=4)
        with self.assertRaises(ValueError):
            compute_layer_tomography(
                good[:, None], bad[:, None], good_o_proj_inputs={0: good}
            )

    def test_empty_and_untrusted_svg(self) -> None:
        name = """<script>alert("bad")</script> & 'unsafe'"""
        report = TomographyReport(name, 0, 0, 0)
        data = torch.ones(3, 2, 4)
        for example in (report, compute_layer_tomography(data, data, model_type=name)):
            svg = render_tomography_svg(example)
            self.assertIn(html.escape(name, quote=True), svg)
            self.assertNotIn("<script", svg)
            self.assertTrue(ElementTree.fromstring(svg).tag.endswith("svg"))
        self.assertIn("No decoder layers", render_tomography_svg(report))


class HeadEditTests(unittest.TestCase):
    def setUp(self) -> None:
        generator = torch.Generator().manual_seed(31)
        self.W = torch.randn(9, 16, generator=generator)
        self.A = torch.randn(2, 16, generator=generator)
        self.B = torch.randn(9, 2, generator=generator)
        self.selected = torch.tensor([False, True, False, True]).repeat_interleave(4)

    def test_mask_and_none_mode(self) -> None:
        mask = build_head_input_mask(4, 4, [3, 1, 1], dtype=torch.float64)
        self.assertEqual(mask.dtype, torch.float64)
        self.assertTrue(torch.equal(mask.bool(), self.selected))
        original = self.A.clone()
        edit = apply_head_selective_edit(
            self.W, self.A, self.B, 0.25, [1, 3], 4, preserve_mode="none"
        )
        self.assertTrue(torch.equal(self.A, original))
        self.assertIsNone(edit.row_scale)
        self.assertTrue(torch.equal(edit.lora_A, self.A * self.selected))
        self.assertTrue(torch.equal(edit.lora_B, self.B))
        expected = self.W + 0.25 * (self.B @ (self.A * self.selected))
        self.assertTrue(torch.equal(edit.effective_weight, expected))
        self.assertEqual(edit.approximation_rmse, 0.0)

    def test_none_preserves_native_low_precision_arithmetic(self) -> None:
        for dtype in (torch.float16, torch.bfloat16):
            w, a, b = self.W.to(dtype), self.A.to(dtype), self.B.to(dtype)
            edit = apply_head_selective_edit(
                w, a, b, 0.417, [1, 3], 4, preserve_mode="none"
            )
            self.assertTrue(
                torch.equal(
                    edit.effective_weight, w + 0.417 * (b @ (a * self.selected))
                )
            )

    def test_selected_block_invariance_and_optimal_capped_fit(self) -> None:
        mask = self.selected
        self.W[0, mask] = 0
        self.W[2, 0] = -0.0
        before = self.W.clone()
        edit = apply_head_selective_edit(self.W, self.A, self.B, -0.75, [1, 3], 4)
        self.assertTrue(torch.equal(self.W, before))
        self.assertIsNone(edit.row_scale)
        self.assertTrue(torch.equal(edit.effective_weight[:, ~mask], self.W[:, ~mask]))
        self.assertTrue(
            torch.equal(
                edit.effective_weight[:, ~mask].contiguous().view(torch.uint8),
                self.W[:, ~mask].contiguous().view(torch.uint8),
            )
        )
        self.assertTrue((edit.lora_A[:, ~mask] == 0).all())
        self.assertTrue((edit.lora_B[0] == 0).all())
        self.assertTrue(torch.equal(edit.effective_weight[0], self.W[0]))
        torch.testing.assert_close(
            edit.effective_weight[:, mask].norm(dim=1),
            self.W[:, mask].norm(dim=1),
            atol=1e-5,
            rtol=0,
        )
        target = edit.effective_weight - self.W
        actual = -0.75 * (edit.lora_B @ edit.lora_A)
        self.assertEqual(edit.lora_A.shape, self.A.shape)
        self.assertEqual(edit.lora_B.shape, self.B.shape)
        self.assertGreater(edit.approximation_rmse, 0)
        self.assertAlmostEqual(
            edit.approximation_rmse,
            (target - actual).square().mean().sqrt().item(),
            places=6,
        )
        tail = torch.linalg.svdvals(target.double())[self.A.shape[0] :]
        self.assertAlmostEqual(
            edit.approximation_rmse,
            tail.norm().item() / math.sqrt(self.W.numel()),
            places=6,
        )

    def test_exact_refit_and_cancelled_row(self) -> None:
        W = torch.tensor([[3.0, 4.0, 1.0, 2.0], [3.0, 4.0, -1.0, 2.0]])
        A = torch.tensor([[-3.0, -4.0, 2.0, 1.0], [0.0, -4.0, 1.0, 2.0]])
        edit = apply_head_selective_edit(W, A, torch.eye(2), 1.0, [0], 2)
        self.assertTrue(torch.equal(W[0], edit.effective_weight[0]))
        torch.testing.assert_close(
            edit.effective_weight[1], torch.tensor([5.0, 0.0, -1.0, 2.0])
        )
        torch.testing.assert_close(W + edit.lora_B @ edit.lora_A, edit.effective_weight)
        self.assertLess(edit.approximation_rmse, 1e-6)

    def test_full_row_matches_ara_and_changes_other_heads(self) -> None:
        self.W[0] = 0
        edit = apply_head_selective_edit(
            self.W, self.A, self.B, 0.75, [1, 3], 4, preserve_mode="full_row"
        )
        scale = row_scale(
            self.W, self.W.norm(dim=1), self.A * self.selected, 0.75 * edit.lora_B
        )
        torch.testing.assert_close(edit.row_scale, scale)
        torch.testing.assert_close(
            edit.effective_weight.norm(dim=1), self.W.norm(dim=1)
        )
        torch.testing.assert_close(
            edit.effective_weight[:, ~self.selected],
            self.W[:, ~self.selected] * scale[:, None],
        )
        self.assertFalse(
            torch.equal(
                edit.effective_weight[:, ~self.selected], self.W[:, ~self.selected]
            )
        )

    def test_empty_selection_and_invalid_inputs(self) -> None:
        edit = apply_head_selective_edit(self.W, self.A, self.B, 1, [], 4)
        self.assertTrue(torch.equal(edit.effective_weight, self.W))
        self.assertEqual(edit.lora_A.count_nonzero(), 0)
        with self.assertRaises(ValueError):
            build_head_input_mask(4, 4, [-1])
        with self.assertRaises(ValueError):
            apply_head_selective_edit(self.W, self.A, self.B, 1, [4], 4)
        with self.assertRaises(ValueError):
            apply_head_selective_edit(self.W, self.A, self.B, 1, [0], 3)

    @torch.no_grad()
    def test_live_peft_output_bias_disable_and_hook_replacement(self) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(8)
            base = nn.Sequential(nn.Linear(16, 9, bias=True))
            base.get_parameter("0.weight").copy_(self.W)
            bias = base.get_parameter("0.bias").clone()
            model = get_peft_model(
                base, LoraConfig(r=2, lora_alpha=1, target_modules=["0"])
            ).eval()
            module = base[0]
            x = torch.randn(2, 5, 16)
            for mode in ("selected_block", "full_row", "none"):
                with self.subTest(mode=mode):
                    module.get_parameter("lora_A.default.weight").copy_(self.A)
                    module.get_parameter("lora_B.default.weight").copy_(self.B)
                    edit = apply_head_selective_to_lora_module(
                        module, [1, 3], 4, preserve_mode=mode
                    )
                    expected = nn.functional.linear(x, edit.effective_weight, bias)
                    torch.testing.assert_close(model(x), expected, atol=2e-6, rtol=1e-5)
                    with model.disable_adapter():
                        torch.testing.assert_close(
                            model(x), nn.functional.linear(x, self.W, bias)
                        )
                    self.assertTrue(
                        torch.equal(module.get_parameter("base_layer.weight"), self.W)
                    )
                    self.assertTrue(
                        (
                            module.get_parameter("lora_A.default.weight")[
                                :, ~self.selected
                            ]
                            == 0
                        ).all()
                    )
                    # Model.reset_model zeros both factors between trials.
                    module.get_parameter("lora_A.default.weight").zero_()
                    module.get_parameter("lora_B.default.weight").zero_()
                    torch.testing.assert_close(
                        model(x), nn.functional.linear(x, self.W, bias)
                    )
