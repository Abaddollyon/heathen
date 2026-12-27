# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Next-Gen Heretic contributors

import unittest
from typing import Any, cast
from unittest.mock import patch

import torch
from peft import PeftModel
from peft.tuners.lora.layer import Linear
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM

from heretic.config import InitOnlySettings
from heretic.model import Model
from heretic.modifiers.ara import (
    ARA,
    Parameters,
    Settings,
    ara_loss,
    mean_distances_to_knn,
)
from heretic.modifiers.ara_math import input_span_basis
from heretic.plugin import Context


class ARACorrectnessTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.manual_seed(7)
        # Real PEFT and Model lifecycle, without Hub downloads or a tokenizer.
        settings = InitOnlySettings(model="tiny", seed=7)
        model = Model.__new__(Model)
        model.settings = settings
        model.needs_reload = False
        model._row_scales = {}
        model._original_row_norms = {}
        model._row_scale_handles = {}
        model.model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=32,
                hidden_size=8,
                intermediate_size=12,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                mlp_bias=True,
            )
        ).eval()
        model.model.config.name_or_path = "tiny"
        # Extra leaves exercise real discovery with nonconsecutive expert IDs.
        mlp = cast(Any, model.get_layers()[0]).mlp
        mlp.experts = nn.ModuleList(
            nn.ModuleDict({"down_proj": nn.Linear(12, 8)}) for _ in range(3)
        )
        model.apply_lora(2)
        self.model = model
        self.ctx = Context(settings, model)
        self.ara = ARA(
            settings, Settings(lora_rank=2, n_optimization_steps=1, max_iter=5)
        )
        self.params = Parameters(0, 1, 1.0, 0.2, 0.3, 2)
        self.layers = cast(list[Linear], model.get_layer_modules(0)["mlp.down_proj"])
        self.layer = self.layers[3]
        self.layer.scaling["default"] = 0.375
        self.good = torch.randn(7, 12)
        self.bad = torch.randn(5, 12)
        self.capture(self.good, self.bad)

    @torch.no_grad()
    def capture(self, good: torch.Tensor, bad: torch.Tensor) -> None:
        def population(inputs):
            result = {}
            for key, modules in self.model.get_layer_modules(0).items():
                result[key] = {}
                for i, module in enumerate(modules):
                    base = cast(nn.Linear, module.base_layer)
                    x = inputs[:, : base.in_features]
                    result[key][i] = (x, base(x))
            return [result]

        self.ara.good_module_io = population(good)
        self.ara.bad_module_io = population(bad)

    def test_live_normalized_edit_disable_and_reset(self) -> None:
        base = cast(nn.Linear, self.layer.base_layer)
        x = torch.cat((self.good, self.bad, torch.zeros(1, 12)))
        with torch.no_grad():
            stock = self.layer(x)
            # With diagnostics enabled the final objective is evaluated at
            # the accepted iterate, including all scaling and bias terms.
            self.ara.settings.print_loss = True
            with (
                patch("heretic.modifiers.ara.ara_loss", wraps=ara_loss) as loss,
                patch("heretic.modifiers.ara.print"),
            ):
                self.ara.modify_model(self.ctx, self.params)
            fitted = torch.cat(loss.call_args.args[2:4])
            w = base.weight
            update = self.layer.get_delta_weight("default")
            self.assertGreater(update.norm().item(), 1e-5)
            target = nn.functional.normalize(w + update, dim=1) * w.norm(
                dim=1, keepdim=True
            )
            expected = nn.functional.linear(x, target, base.bias)
            actual = self.layer(x)
            self.assertLess((actual[:-1] - fitted).abs().max().item(), 1e-5)
            self.assertLess((actual - expected).abs().max().item(), 1e-5)
            self.assertGreater((actual - stock).abs().max().item(), 1e-5)
            plan = self.model.get_edit_plan()
            edit = next(
                t for t in plan.targets if t.module_name.endswith("experts.2.down_proj")
            )
            self.assertEqual(edit.mode, "fixed_magnitude")
            self.assertEqual(edit.scaling, 0.375)
            torch.testing.assert_close(edit.original_row_norms, w.norm(dim=1))
            with cast(PeftModel, self.model.model).disable_adapter():
                self.assertTrue(torch.equal(self.layer(x), stock))
            torch.testing.assert_close(self.layer(x), actual)
            self.ara.reset_model(self.ctx)
            self.assertTrue(torch.equal(self.layer(x), stock))
            self.assertFalse(self.model.get_active_row_scales())
            self.assertFalse(any(t.active for t in self.model.get_edit_plan().targets))

    def test_scale_uses_rounded_deployment_factors(self) -> None:
        self.layer.lora_A["default"].bfloat16()
        self.layer.lora_B["default"].bfloat16()
        self.ara.modify_model(self.ctx, self.params)
        edit = next(
            t
            for t in self.model.get_edit_plan().targets
            if t.module_name.endswith("experts.2.down_proj")
        )
        w = cast(nn.Linear, self.layer.base_layer).weight
        expected = w.norm(dim=1) / (w + edit.scaling * edit.lora_B @ edit.lora_A).norm(
            dim=1
        )
        scale = self.model.get_active_row_scales()[edit.module_name]
        torch.testing.assert_close(scale, expected, rtol=1e-6, atol=1e-6)

    def test_sparse_missing_and_empty_populations_preserve_target_seed(self) -> None:
        self.params.neighbor_count = 6
        self.ara.modify_model(self.ctx, self.params)
        reference = self.layer.get_delta_weight("default").detach().clone()
        self.ara.reset_model(self.ctx)
        del self.ara.good_module_io[0]["attn.o_proj"]
        good = self.ara.good_module_io[0]["mlp.down_proj"]
        bad = self.ara.bad_module_io[0]["mlp.down_proj"]
        del good[0]
        del bad[1]
        x, y = good[2]
        good[2] = (x[:0], y[:0])
        self.ara.modify_model(self.ctx, self.params)
        self.assertEqual(self.params.neighbor_count, 6)
        self.assertGreater(reference.norm().item(), 0)
        torch.testing.assert_close(
            self.layer.get_delta_weight("default"), reference, rtol=0, atol=0
        )
        self.assertEqual(self.ara.last_coverage_stats["skipped"], 4)
        self.assertEqual(self.ara.last_coverage_stats["missing"], 3)
        self.assertEqual(self.ara.last_coverage_stats["empty"], 1)
        self.assertEqual(self.ara.last_coverage_stats["optimized"], 1)
        for edit in self.model.get_edit_plan().targets:
            if not edit.module_name.endswith("experts.2.down_proj"):
                self.assertFalse(edit.lora_A.any() or edit.lora_B.any())
                self.assertIsNone(edit.original_row_norms)

    def test_penalty_controls_large_updates_and_cap_limits_each_row(self):
        # Without a cost on the update a tiny input has to reproduce the
        # response of an input 100 times larger in an independent direction.
        x = torch.eye(12)
        self.capture(100 * x[:1], x[1:2])
        params = Parameters(0, 1, 0.0, 1.0, 0.0, 1)
        self.ara.settings.preserve_row_magnitudes = False
        self.ara.settings.max_iter = 10

        def ratios():
            self.ara.reset_model(self.ctx)
            self.ara.modify_model(self.ctx, params)
            self.assertFalse(self.model.get_active_row_scales())
            delta = self.layer.get_delta_weight("default")
            return delta.norm(dim=1) / cast(
                nn.Linear, self.layer.base_layer
            ).weight.norm(dim=1)

        unregularized = ratios()
        self.assertGreater(unregularized.max().item(), 10)
        self.ara.settings.norm_penalty_weight = 100.0
        penalized = ratios()
        self.assertLess(penalized.max().item(), 1.0)
        self.assertGreater(penalized.max().item(), 0)
        self.ara.settings.norm_penalty_weight = 0.0
        self.ara.settings.max_row_norm_ratio = 0.05
        capped = ratios()
        self.assertAlmostEqual(capped.max().item(), 0.05, places=5)

    def test_subspace_keeps_increment_in_rank_deficient_input_span(self):
        inputs = torch.randn(2, 12)
        good = inputs[0:1].repeat(4, 1)
        bad = inputs[1:2].repeat(3, 1)
        self.capture(good, bad)
        self.ara.settings.subspace_projection = True
        self.ara.modify_model(self.ctx, self.params)
        basis = input_span_basis(good, bad)
        self.assertEqual(basis.shape, (12, 2))
        torch.testing.assert_close(basis.T @ basis, torch.eye(2))
        # Independent projector, with duplicate samples removed.
        projector = torch.linalg.pinv(inputs) @ inputs
        A = cast(torch.Tensor, self.layer.lora_A["default"].weight)
        delta = self.layer.get_delta_weight("default")
        self.assertGreater(delta.norm().item(), 0)
        for t in (A, delta):
            torch.testing.assert_close(t @ projector, t, atol=1e-6, rtol=1e-5)

    def test_zero_weight_rows_are_frozen_and_keep_bias(self):
        base = cast(nn.Linear, self.layer.base_layer)
        with torch.no_grad():
            base.weight[0].zero_()
            assert base.bias is not None
            base.bias[0] = 0.25
            self.capture(self.good, self.bad)
            self.ara.modify_model(self.ctx, self.params)
            self.assertTrue(
                torch.equal(self.layer(self.good)[:, 0], torch.full((7,), 0.25))
            )
            self.assertFalse(self.layer.get_delta_weight("default")[0].any())
            scale = next(
                s
                for name, s in self.model.get_active_row_scales().items()
                if name.endswith("experts.2.down_proj")
            )
            self.assertEqual(scale[0].item(), 1.0)

    def test_empty_span_skips_all_targets_without_nan(self):
        self.ara.settings.subspace_projection = True
        self.capture(torch.zeros_like(self.good), torch.zeros_like(self.bad))
        self.ara.modify_model(self.ctx, self.params)
        self.assertEqual(self.ara.last_coverage_stats["empty_span"], 5)
        self.assertFalse(self.model.get_active_row_scales())
        self.assertFalse(any(t.active for t in self.model.get_edit_plan().targets))


class DistanceTests(unittest.TestCase):
    def test_self_matches_remain_smooth_above_cdist_mm_threshold(self):
        x = torch.randn(35, 128, generator=torch.Generator().manual_seed(7))
        queries = x.clone().requires_grad_()
        distances = mean_distances_to_knn(queries, x, 1)
        torch.testing.assert_close(
            distances, torch.full((35,), 1e-6), atol=1e-10, rtol=0
        )
        (grad,) = torch.autograd.grad(distances.sum(), (queries,))
        self.assertTrue(torch.equal(grad, torch.zeros_like(grad)))

    def test_knn_clamps_by_reference_and_rejects_empty(self) -> None:
        query = torch.tensor([[0.0], [3.0]])
        ref = torch.tensor([[1.0]])
        torch.testing.assert_close(
            mean_distances_to_knn(query, ref, 5), torch.tensor([1.0, 2.0])
        )
        for a, b, k in [(query, ref, 0), (query[:0], ref, 1), (query, ref[:0], 1)]:
            with self.assertRaises(ValueError):
                mean_distances_to_knn(a, b, k)

    def test_step_zero_k_one_has_finite_gradient_and_smooth_repulsion(self):
        good = torch.tensor([[3.0, 4.0]], dtype=torch.float64)
        bad = torch.zeros_like(good)
        new_bad = bad.clone().requires_grad_()
        params = Parameters(0, 1, 1.0, 1.0, 1.2, 1)
        # Exact coincidence has zero self gradient. Only attraction contributes.
        loss = ara_loss(good, bad, good, new_bad, params)
        (grad,) = torch.autograd.grad(loss, (new_bad,))
        torch.testing.assert_close(grad, -good / 5)
        self.assertAlmostEqual(loss.item(), 5 - 1.2e-6, places=10)
        near = torch.tensor([[1e-6, 0.0]], dtype=torch.float64, requires_grad=True)
        d = mean_distances_to_knn(near, bad, 1)
        (slope,) = torch.autograd.grad(d.sum(), (near,))
        self.assertAlmostEqual(slope[0, 0].item(), 2**-0.5)
        self.assertEqual(mean_distances_to_knn(bad, bad, 1, 0).item(), 0)

    def test_independent_neighbor_counts_and_width_normalization(self):
        good = torch.tensor([[1.0, 0.0], [3.0, 0.0], [11.0, 0.0]])
        bad = torch.zeros(1, 2)
        params = Parameters(0, 1, 1.0, 1.0, 0.5, 2)
        loss = ara_loss(
            good, bad, good + 1, bad, params, knn_epsilon=0, normalize_loss_scales=True
        )
        self.assertAlmostEqual(loss.item(), 1 + 2 / 2**0.5, places=6)
        self.assertEqual(params.neighbor_count, 2)


if __name__ == "__main__":
    unittest.main()
