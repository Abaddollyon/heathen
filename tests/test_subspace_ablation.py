# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Next-Gen Heretic contributors

import json
import unittest
from typing import Any, cast
from unittest.mock import patch

import optuna
import torch
from peft.tuners.lora.layer import Linear
from torch import Tensor, nn
from transformers import LlamaConfig, LlamaForCausalLM

from heretic.config import InitOnlySettings
from heretic.model import Model
from heretic.modifier import Modifier
from heretic.modifiers.abliteration import Parameters, WeightDistribution
from heretic.modifiers.subspace_ablation import (
    Settings,
    SubspaceAblation,
    compute_contrast_subspace,
    interpolate_subspaces,
)
from heretic.plugin import Context, load_plugin
from heretic.utils import Prompt

D = 32


def make_context() -> tuple[Context, Model]:
    """Real PEFT and Model lifecycle, without Hub downloads or a tokenizer."""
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
            hidden_size=D,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            attention_bias=True,
            mlp_bias=True,
        )
    ).eval()
    model.model.config.name_or_path = "tiny"
    return Context(settings, model), model


def make_cone(prompts: int = 60) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Residuals where each bad prompt triggers one of three independent refusal
    directions. Returns the good and bad residuals, the cone, and the good direction.
    """
    basis = torch.linalg.qr(torch.randn(D, 4)).Q.T
    good_direction, cone = basis[0], basis[1:]
    good = 10 * good_direction + 0.01 * torch.randn(prompts, D)
    bad = 10 * good_direction + 0.01 * torch.randn(prompts, D)
    # Different strengths, so that the principal directions are well-defined.
    strengths = torch.tensor([3.0, 4.0, 5.0])
    kinds = torch.arange(prompts) % 3
    bad += strengths[kinds, None] * cone[kinds]
    return good, bad, cone, good_direction


class SeededTestCase(unittest.TestCase):
    def setUp(self) -> None:
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.manual_seed(7)


class ContrastSubspaceTests(SeededTestCase):
    def test_rank_three_erases_cone_where_rank_one_does_not(self) -> None:
        good, bad, cone, good_direction = make_cone()

        def separation(rank: int) -> float:
            """Largest distance of any kind of bad prompts from the good prompts."""
            V = compute_contrast_subspace(good, bad, rank).float()
            self.assertEqual(V.shape, (rank, D))
            torch.testing.assert_close(V @ V.T, torch.eye(rank))
            self.assertLess((V @ good.mean(dim=0)).abs().max().item(), 1e-5)
            self.assertLess((V @ good_direction).abs().max().item(), 1e-2)
            erased_good, erased_bad = (X - (X @ V.T) @ V for X in (good, bad))
            return max(
                (erased_bad[kind::3].mean(dim=0) - erased_good.mean(dim=0))
                .norm()
                .item()
                for kind in range(3)
            )

        self.assertGreater(separation(1), 2.0)
        self.assertGreater(separation(2), 1.0)
        self.assertLess(separation(3), 0.1)
        # The subspace is the cone itself.
        V = compute_contrast_subspace(good, bad, 3).float()
        self.assertGreater(torch.linalg.svdvals(V @ cone.T).min().item(), 0.999)

    def test_first_direction_is_projected_difference_of_means(self) -> None:
        good, bad = torch.randn(9, D) + 1, torch.randn(6, D)
        difference = bad.mean(dim=0) - good.mean(dim=0)
        raw = compute_contrast_subspace(good, bad, 2, orthogonalize_direction=False)
        cosine = raw[0].float() @ difference / difference.norm()
        self.assertAlmostEqual(abs(cosine.item()), 1, places=5)

        g = good.mean(dim=0) / good.mean(dim=0).norm()
        difference -= (difference @ g) * g
        V = compute_contrast_subspace(good, bad, 2)
        cosine = V[0].float() @ difference / difference.norm()
        self.assertAlmostEqual(abs(cosine.item()), 1, places=5)

    def test_good_principal_directions_can_be_protected(self) -> None:
        # The bad prompts vary mostly along a direction in which good prompts also vary.
        shared, mean = torch.eye(D)[:2]
        good, bad = (
            100 * mean + 0.1 * torch.randn(40, D) + 5 * torch.randn(40, 1) * shared
            for _ in range(2)
        )
        bad += 0.2
        overlap = {
            rank: compute_contrast_subspace(good, bad, 3, good_subspace_rank=rank)
            .float()
            .matmul(shared)
            .norm()
            .item()
            for rank in (0, 1)
        }
        self.assertGreater(overlap[0], 0.9)
        self.assertLess(overlap[1], 0.05)

    def test_rank_is_capped_by_the_data(self) -> None:
        good = torch.randn(5, D)
        # Two distinct prompts: one mean difference and one principal direction.
        bad = torch.randn(2, D).repeat(3, 1)
        self.assertEqual(compute_contrast_subspace(good, bad, 8).shape, (2, D))
        same = good[:1].repeat(4, 1)
        self.assertEqual(compute_contrast_subspace(same, same, 4).shape, (0, D))
        with self.assertRaises(ValueError):
            compute_contrast_subspace(good[:0], bad, 1)

    def test_interpolation_ignores_the_choice_of_basis(self) -> None:
        lower, upper = (torch.linalg.qr(torch.randn(D, 3)).Q.T for _ in range(2))
        rotation = torch.linalg.qr(torch.randn(3, 3)).Q

        def projector(V: Tensor) -> Tensor:
            return V.T @ V

        for weight, expected in ((0.0, lower), (1.0, upper)):
            torch.testing.assert_close(
                projector(interpolate_subspaces(lower, upper, weight)),
                projector(expected),
            )
        torch.testing.assert_close(
            projector(interpolate_subspaces(lower, rotation @ lower, 0.4)),
            projector(lower),
        )
        middle = interpolate_subspaces(lower, upper, 0.3)
        torch.testing.assert_close(middle @ middle.T, torch.eye(3))
        self.assertEqual(interpolate_subspaces(lower[:1], upper, 0.3).shape, (1, D))
        self.assertEqual(interpolate_subspaces(lower[:0], upper, 0.3).shape, (0, D))


class SubspaceAblationModelTests(SeededTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.ctx, self.model = make_context()
        layers = [make_cone() for _ in range(2)]
        embeddings = torch.ones(60, D)
        self.good = torch.stack([embeddings, *(layer[0] for layer in layers)], dim=1)
        self.bad = torch.stack([embeddings, *(layer[1] for layer in layers)], dim=1)
        self.cones = [layer[2] for layer in layers]

    def make(self, **settings: Any) -> SubspaceAblation:
        """Run the real init hook on synthetic prompts and residuals."""
        modifier = SubspaceAblation(self.ctx._settings, Settings(**settings))
        prompts = [Prompt(system="", user="x")]
        with (
            patch.object(self.ctx, "load_prompts", return_value=prompts),
            patch.object(
                self.model, "get_residuals_batched", side_effect=[self.good, self.bad]
            ) as residuals,
            patch("heretic.modifiers.leace.print"),
            patch("heretic.modifiers.subspace_ablation.print"),
        ):
            modifier.init(self.ctx)
        for call in residuals.call_args_list:
            self.assertEqual(
                call.kwargs["winsorization_quantile"],
                modifier.settings.winsorization_quantile,
            )
        return modifier

    def parameters(
        self, direction_index: float | None = None, weight: float = 1.0
    ) -> Parameters:
        distribution = WeightDistribution(weight, 1.0, weight, 2.0)
        return Parameters(
            direction_index,
            {"attn.o_proj": distribution, "mlp.down_proj": distribution},
        )

    def edited_weights(self, layer_index: int) -> list[tuple[Tensor, Tensor]]:
        """Original and edited weights, without the row scales."""
        result = []
        for modules in self.model.get_layer_modules(layer_index).values():
            module = cast(Linear, modules[0])
            W = cast(nn.Linear, module.base_layer).weight.detach()
            result.append((W, W + module.get_delta_weight("default").detach()))
        return result

    def test_per_layer_edit_removes_cone_from_module_output(self) -> None:
        modifier = self.make(subspace_rank=3, preserve_row_magnitudes=False)
        self.assertEqual(
            [basis.shape[0] for basis in modifier.subspaces],
            [0, 3, 3],
        )
        modifier.modify_model(self.ctx, self.parameters())
        self.assertFalse(self.model.get_active_row_scales())
        for layer_index in range(2):
            V = modifier.subspaces[layer_index + 1]
            for W, edited in self.edited_weights(layer_index):
                torch.testing.assert_close(
                    edited, W - V.T @ (V @ W), atol=1e-6, rtol=1e-5
                )
                self.assertLess((V @ edited).abs().max().item(), 1e-6)
                cone = self.cones[layer_index]
                self.assertLess((cone @ edited).norm(), 0.02 * (cone @ W).norm())

    def test_global_scope_uses_one_subspace_for_all_layers(self) -> None:
        modifier = self.make(subspace_rank=3, preserve_row_magnitudes=False)
        _, first, second = modifier.subspaces
        for direction_index, expected in (
            (0.0, first),
            (0.25, interpolate_subspaces(first, second, 0.25)),
            # The last layer has no successor to interpolate with.
            (1.0, second),
        ):
            with self.subTest(direction_index=direction_index):
                modifier.reset_model(self.ctx)
                modifier.modify_model(self.ctx, self.parameters(direction_index))
                for layer_index in range(2):
                    for W, edited in self.edited_weights(layer_index):
                        torch.testing.assert_close(
                            edited,
                            W - expected.T @ (expected @ W),
                            atol=1e-6,
                            rtol=1e-5,
                        )

    def test_row_magnitudes_are_preserved_exactly(self) -> None:
        # A smaller rank at one of the layers leaves unused adapter dimensions.
        self.good[:, 1], self.bad[:, 1] = torch.randn(2, D)
        modifier = self.make(subspace_rank=3)
        self.assertEqual(
            [basis.shape[0] for basis in modifier.subspaces],
            [0, 1, 3],
        )
        x = torch.randn(6, 48)
        ids = torch.tensor([[1, 5, 9, 12]])
        with torch.no_grad():
            stock = self.model.model(ids).logits
            modifier.modify_model(self.ctx, self.parameters(weight=0.9))
            scales = self.model.get_active_row_scales()
            self.assertEqual(len(scales), 4)
            for layer_index in range(2):
                module = cast(
                    Linear,
                    self.model.get_layer_modules(layer_index)["mlp.down_proj"][0],
                )
                base = cast(nn.Linear, module.base_layer)
                W = base.weight
                V = modifier.subspaces[layer_index + 1]
                target = nn.functional.normalize(
                    W - 0.9 * V.T @ (V @ W), dim=1
                ) * W.norm(dim=1, keepdim=True)
                expected = nn.functional.linear(x, target, base.bias)
                self.assertLess((module(x) - expected).abs().max().item(), 1e-5)

                assert base.bias is not None
                effective = (module(torch.eye(48)) - base.bias).T
                torch.testing.assert_close(
                    effective.norm(dim=1), W.norm(dim=1), atol=1e-6, rtol=1e-5
                )
            for edit in self.model.get_edit_plan().targets:
                self.assertEqual(edit.mode, "fixed_magnitude")
                self.assertTrue(edit.active)
            self.assertFalse(torch.equal(self.model.model(ids).logits, stock))
            modifier.reset_model(self.ctx)
            self.assertTrue(torch.equal(self.model.model(ids).logits, stock))
            self.assertFalse(self.model.get_active_row_scales())

    def test_plugin_contract_and_parameters(self) -> None:
        cls = load_plugin(
            "heretic.modifiers.subspace_ablation.SubspaceAblation", Modifier
        )
        self.assertIs(cls, SubspaceAblation)
        cls.validate_contract()
        self.assertIs(cls.get_settings_model(), Settings)
        self.assertEqual(cast(Settings, cls.validate_settings({})).subspace_rank, 4)
        for invalid in ({"subspace_rank": 0}, {"winsorization_quantile": 0}):
            with self.assertRaises(ValueError):
                cls.validate_settings(invalid)

        modifier = self.make(winsorization_quantile=0.95)
        self.assertTrue(modifier.reproducible)
        self.assertEqual(modifier.modifier_name, "Multi-Rank Subspace Ablation")
        self.assertIs(modifier.parameters_class, Parameters)
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1))
        scopes = set()
        for _ in range(8):
            parameters = modifier.suggest_parameters(self.ctx, study.ask())
            scopes.add(parameters.direction_index is None)
            data = json.loads(json.dumps(parameters.to_dict()))
            self.assertEqual(Parameters.from_dict(data), parameters)
            modifier.reset_model(self.ctx)
            modifier.modify_model(self.ctx, parameters)
        self.assertEqual(scopes, {True, False})


if __name__ == "__main__":
    unittest.main()
