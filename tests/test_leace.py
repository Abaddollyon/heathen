# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Next-Gen Heretic contributors

import json
import unittest
from typing import Any, cast
from unittest.mock import patch

import optuna
import torch
from peft import PeftModel
from peft.tuners.lora.layer import Linear
from torch import Tensor, nn
from transformers import LlamaConfig, LlamaForCausalLM

from heretic.config import InitOnlySettings
from heretic.model import Model
from heretic.modifier import Modifier
from heretic.modifiers.abliteration import WeightDistribution
from heretic.modifiers.ara_math import ARANumericalError
from heretic.modifiers.leace import (
    LEACE,
    Parameters,
    Settings,
    compute_leace_factors,
)
from heretic.plugin import Context, load_plugin
from heretic.utils import Prompt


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
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            attention_bias=True,
            mlp_bias=True,
        )
    ).eval()
    model.model.config.name_or_path = "tiny"
    return Context(settings, model), model


def project(X: Tensor, a: Tensor, b: Tensor) -> Tensor:
    return X - (X @ b)[:, None] * a


def cross_covariance(good: Tensor, bad: Tensor) -> Tensor:
    X = torch.cat((good, bad))
    Z = torch.cat((torch.zeros(len(good)), torch.ones(len(bad)))).to(X)
    return (X - X.mean(dim=0)).T @ (Z - Z.mean()) / len(X)


def probe_accuracy(train: Tensor, labels: Tensor, test: Tensor, truth: Tensor) -> float:
    """Held-out accuracy of a least-squares linear probe with an intercept."""

    def design(X: Tensor) -> Tensor:
        return torch.cat((X, torch.ones(len(X), 1, dtype=X.dtype)), dim=1)

    coefficients = torch.linalg.pinv(design(train)) @ (2 * labels.to(train) - 1)
    return ((design(test) @ coefficients > 0) == truth).double().mean().item()


class SeededTestCase(unittest.TestCase):
    def setUp(self) -> None:
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.manual_seed(7)


class LEACEMathTests(SeededTestCase):
    def test_cross_covariance_vanishes_in_both_regimes(self) -> None:
        for n_good, n_bad, d in ((300, 200, 32), (30, 20, 512)):
            with self.subTest(n=n_good + n_bad, d=d):
                mixing = torch.randn(d, d) / d**0.5
                good = torch.randn(n_good, d) @ mixing + 5
                bad = torch.randn(n_bad, d) @ mixing + 5 + torch.randn(d)
                a, b = compute_leace_factors(good, bad, 1e-2)
                self.assertGreater(cross_covariance(good, bad).norm().item(), 0.1)

                exact = cross_covariance(
                    project(good.double(), a, b), project(bad.double(), a, b)
                )
                self.assertLess(exact.abs().max().item(), 1e-12)
                # The projector is deployed in FP32.
                a, b = a.float(), b.float()
                deployed = cross_covariance(project(good, a, b), project(bad, a, b))
                self.assertLess(deployed.abs().max().item(), 1e-5)

    def test_matches_dense_definition_with_total_covariance(self) -> None:
        # Covers the Woodbury and the direct branch, and the
        # replacement of the total by the within-class covariance.
        ridge = 0.03
        for n_good, n_bad, d in ((40, 25, 12), (9, 6, 40)):
            with self.subTest(n=n_good + n_bad, d=d):
                good = torch.randn(n_good, d, dtype=torch.float64)
                bad = torch.randn(n_bad, d, dtype=torch.float64) + 0.5
                X = torch.cat((good, bad))
                centered = X - X.mean(dim=0)
                identity = torch.eye(d, dtype=torch.float64)
                covariance = centered.T @ centered / len(X) + ridge * identity
                sigma = cross_covariance(good, bad)
                w = torch.linalg.inv(covariance) @ sigma
                expected = identity - torch.outer(sigma, w) / (sigma @ w)

                a, b = compute_leace_factors(good, bad, ridge)
                P = identity - torch.outer(a, b)
                torch.testing.assert_close(P, expected, atol=1e-10, rtol=1e-8)
                torch.testing.assert_close(P @ P, P, atol=1e-10, rtol=1e-8)
                # The projection is oblique, i.e. not difference-of-means ablation.
                self.assertGreater((P - P.T).abs().max().item(), 1e-3)

    def test_high_dimensional_solve_never_builds_a_dense_covariance(self) -> None:
        # A dense (d, d) matrix would need 320 GB here.
        d = 200_000
        good, bad = torch.randn(6, d), torch.randn(5, d) + 0.1
        a, b = compute_leace_factors(good, bad, 1e-2)
        self.assertAlmostEqual((a @ b).item(), 1, places=10)

    def test_probe_collapses_to_chance_and_other_signal_survives(self) -> None:
        d, n = 16, 24000
        mixing = torch.randn(d, d, dtype=torch.float64) / d**0.5 + torch.eye(d)
        concept, other = torch.linalg.qr(torch.randn(d, 2, dtype=torch.float64)).Q.T
        z, signal = torch.randint(0, 2, (2, n)).bool()
        X = 0.5 * torch.randn(n, d, dtype=torch.float64) @ mixing
        X += 2 * z[:, None] * concept + 2 * signal[:, None] * other
        fit, train, test = torch.arange(n).chunk(3)
        a, b = compute_leace_factors(X[fit][~z[fit]], X[fit][z[fit]], 1e-6)
        erased = project(X, a, b)

        def accuracy(data: Tensor, labels: Tensor) -> float:
            return probe_accuracy(data[train], labels[train], data[test], labels[test])

        self.assertGreater(accuracy(X, z), 0.9)
        self.assertAlmostEqual(accuracy(erased, z), 0.5, delta=0.04)
        before = accuracy(X, signal)
        self.assertGreater(before, 0.9)
        self.assertGreater(accuracy(erased, signal), before - 0.05)

    def test_degenerate_populations(self) -> None:
        good = torch.randn(5, 8)
        for t in compute_leace_factors(good, good.flip(0), 1e-2):
            self.assertFalse(t.any())
        # Without within-class variance, the projection is orthogonal.
        bad = torch.randn(1, 8)
        a, b = compute_leace_factors(good[:1].repeat(3, 1), bad.repeat(2, 1), 1.0)
        torch.testing.assert_close(a, b)
        with self.assertRaises(ValueError):
            compute_leace_factors(good[:0], bad, 1e-2)
        with self.assertRaises(ValueError):
            compute_leace_factors(good, bad * float("nan"), 1e-2)


class LEACEModelTests(SeededTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.ctx, self.model = make_context()
        self.good = torch.randn(9, 3, 16)
        self.bad = torch.randn(7, 3, 16) + 0.7
        self.good[:, 0] = self.bad[:, 0] = 1.0

    def make(self, **settings: Any) -> LEACE:
        """Run the real init hook on synthetic prompts and residuals."""
        leace = LEACE(self.ctx._settings, Settings(**settings))
        prompts = [Prompt(system="", user="x")]
        with (
            patch.object(self.ctx, "load_prompts", return_value=prompts),
            patch.object(
                self.model, "get_residuals_batched", side_effect=[self.good, self.bad]
            ),
            patch("heretic.modifiers.leace.print"),
        ):
            leace.init(self.ctx)
        return leace

    def parameters(self, max_weight: float = 1.0) -> Parameters:
        return Parameters(
            {
                "attn.o_proj": WeightDistribution(max_weight, 1.0, 0.5 * max_weight, 2),
                "mlp.down_proj": WeightDistribution(max_weight, 1.0, 0.0, 1.0),
            }
        )

    def test_additive_edit_erases_concept_from_module_output(self) -> None:
        leace = self.make(preserve_row_magnitudes=False)
        # Identical last tokens (hidden state 0) contain no concept.
        self.assertFalse(leace.factors[0][0].any())
        leace.modify_model(self.ctx, self.parameters())
        self.assertFalse(self.model.get_active_row_scales())
        a, b = leace.factors[2]
        self.assertAlmostEqual((a @ b).item(), 1, places=5)
        for modules in self.model.get_layer_modules(1).values():
            module = cast(Linear, modules[0])
            W = cast(nn.Linear, module.base_layer).weight.detach()
            edited = W + module.get_delta_weight("default")
            expected = (torch.eye(16) - torch.outer(a, b)) @ W
            torch.testing.assert_close(edited, expected, atol=1e-5, rtol=1e-5)
            self.assertLess((b @ edited).abs().max().item(), 1e-5)

        # The weights are interpolated per component: At layer 0, the attention
        # is halfway between 1 and 0.5, and the MLP has reached its minimum of 0.
        a, b = leace.factors[1]
        layer = self.model.get_layer_modules(0)
        attention = cast(Linear, layer["attn.o_proj"][0])
        W = cast(nn.Linear, attention.base_layer).weight.detach()
        torch.testing.assert_close(
            attention.get_delta_weight("default"),
            -0.75 * torch.outer(a, b @ W),
            atol=1e-6,
            rtol=1e-5,
        )
        mlp = cast(Linear, layer["mlp.down_proj"][0])
        self.assertFalse(mlp.get_delta_weight("default").any())

    def test_live_parity_with_row_magnitudes_zero_rows_and_reset(self) -> None:
        leace = self.make()
        module = cast(Linear, self.model.get_layer_modules(1)["mlp.down_proj"][0])
        module.scaling["default"] = 0.375
        base = cast(nn.Linear, module.base_layer)
        x = torch.randn(6, 24)
        ids = torch.tensor([[1, 5, 9, 12]])
        with torch.no_grad():
            base.weight[3].zero_()
            stock, stock_logits = module(x), self.model.model(ids).logits
            leace.modify_model(self.ctx, self.parameters(0.9))
            a, b = leace.factors[2]
            W = base.weight
            update = -0.9 * torch.outer(a, b @ W)
            update[3] = 0
            target = nn.functional.normalize(W + update, dim=1) * W.norm(
                dim=1, keepdim=True
            )
            actual = module(x)
            expected = nn.functional.linear(x, target, base.bias)
            self.assertLess((actual - expected).abs().max().item(), 1e-5)
            self.assertGreater((actual - stock).abs().max().item(), 1e-3)
            self.assertTrue(torch.equal(actual[:, 3], stock[:, 3]))

            edit = next(
                t
                for t in self.model.get_edit_plan("leace").targets
                if t.module_name.endswith("layers.1.mlp.down_proj")
            )
            self.assertEqual(edit.mode, "fixed_magnitude")
            torch.testing.assert_close(edit.original_row_norms, W.norm(dim=1))
            self.assertEqual(
                self.model.get_active_row_scales()[edit.module_name][3].item(), 1
            )
            with cast(PeftModel, self.model.model).disable_adapter():
                self.assertTrue(torch.equal(module(x), stock))
            leace.reset_model(self.ctx)
            self.assertTrue(torch.equal(self.model.model(ids).logits, stock_logits))
            self.assertFalse(self.model.get_active_row_scales())

    def test_annihilated_row_is_reported_as_numerical_error(self) -> None:
        # An output coordinate that coincides with the ablated direction has no
        # magnitude left to restore. The main loop prunes such trials.
        leace = self.make()
        e = torch.eye(16)[2]
        leace.factors = [(e, e)] * 3
        with self.assertRaises(ARANumericalError):
            leace.modify_model(self.ctx, self.parameters())

    def test_plugin_contract_and_parameters(self) -> None:
        cls = load_plugin("heretic.modifiers.leace.LEACE", Modifier)
        self.assertIs(cls, LEACE)
        cls.validate_contract()
        self.assertIs(cls.get_settings_model(), Settings)
        with self.assertRaises(ValueError):
            cls.validate_settings({"ridge": 0})
        leace = self.make()
        self.assertTrue(leace.reproducible)
        self.assertEqual(leace.modifier_name, "LEACE Concept Erasure")
        self.assertIs(leace.parameters_class, Parameters)

        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1))
        parameters = leace.suggest_parameters(self.ctx, study.ask())
        self.assertEqual(
            set(parameters.weight_distributions), {"attn.o_proj", "mlp.down_proj"}
        )
        data = json.loads(json.dumps(parameters.to_dict()))
        self.assertEqual(Parameters.from_dict(data), parameters)
        self.assertIn(
            "attn.o_proj.max_weight_position", parameters.to_presentation_dict()
        )
        leace.modify_model(self.ctx, parameters)


if __name__ == "__main__":
    unittest.main()
