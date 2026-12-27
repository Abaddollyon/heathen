# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Next-Gen Heretic contributors

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import cast

import torch
import torch.linalg as LA
from peft import PeftModel
from safetensors.torch import load_file
from torch import Tensor
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedModel

from heretic.contracts import EditMode, EditPlan, TargetEdit
from heretic.export.dora_export import export_dora_adapter, export_svd_refit_lora

HIDDEN_SIZE = 16
O_PROJ = "model.layers.0.self_attn.o_proj.weight"
DOWN_PROJ = "model.layers.1.mlp.down_proj.weight"


def make_model() -> LlamaForCausalLM:
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=HIDDEN_SIZE,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        # Biases must not be affected by row scaling.
        attention_bias=True,
        mlp_bias=True,
    )
    model = LlamaForCausalLM(config).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(".bias"):
                parameter.normal_()
    return model


def make_target(
    key: str,
    W: Tensor,
    mode: EditMode = "fixed_magnitude",
    rank: int = 2,
    scaling: float = 1.0,
    strength: float = 0.05,
) -> TargetEdit:
    generator = torch.Generator().manual_seed(rank)
    n_rows, n_columns = W.shape
    return TargetEdit(
        base_weight_key=key,
        module_name="base_model.model." + key.removesuffix(".weight"),
        shape=(n_rows, n_columns),
        lora_A=torch.randn(rank, n_columns, generator=generator) * strength,
        lora_B=torch.randn(n_rows, rank, generator=generator),
        scaling=scaling,
        mode=mode,
        original_row_norms=LA.vector_norm(W, dim=1)
        if mode == "fixed_magnitude"
        else None,
    )


def make_plan(*targets: TargetEdit) -> EditPlan:
    return EditPlan(
        version="1",
        base_model="test/model",
        base_revision=None,
        algorithm="ara",
        targets=list(targets),
    )


def apply_edit(W: Tensor, target: TargetEdit) -> Tensor:
    T = W + target.scaling * (target.lora_B @ target.lora_A)
    if target.mode == "fixed_magnitude":
        assert target.original_row_norms is not None
        T = T * (target.original_row_norms / LA.vector_norm(T, dim=1)).unsqueeze(1)
    return T


class AdapterExportTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.root = Path(temporary_directory.name)
        self.output = self.root / "adapter"
        self.input_ids = torch.arange(12).reshape(2, 6)
        weights = make_model().state_dict()
        self.weights = {key: weights[key].clone() for key in (O_PROJ, DOWN_PROJ)}

    def make_edited_model(self, plan: EditPlan) -> PreTrainedModel:
        model = make_model()
        with torch.no_grad():
            for target in plan.targets:
                parameter = model.get_parameter(target.base_weight_key)
                parameter.copy_(apply_edit(parameter, target))
        return model

    def load_adapter(self, path: Path) -> PeftModel:
        model = PeftModel.from_pretrained(
            cast(PreTrainedModel, make_model()), str(path)
        )
        return model.eval()

    @torch.no_grad()
    def get_logits(self, model: torch.nn.Module) -> Tensor:
        return model(input_ids=self.input_ids).logits

    def test_dora_round_trip(self) -> None:
        # Different ranks and scalings must be handled, too.
        plan = make_plan(
            make_target(O_PROJ, self.weights[O_PROJ], rank=2, scaling=0.5),
            make_target(DOWN_PROJ, self.weights[DOWN_PROJ], rank=3, scaling=2.0),
        )
        path = export_dora_adapter(plan, self.output)
        self.assertEqual(path, self.output)

        config = json.loads((path / "adapter_config.json").read_text())
        self.assertIs(config["use_dora"], True)
        self.assertEqual(config["base_model_name_or_path"], "test/model")
        self.assertEqual(
            sorted(config["target_modules"]),
            sorted(key.removesuffix(".weight") for key in self.weights),
        )

        prefix = "base_model.model." + O_PROJ.removesuffix(".weight")
        tensors = load_file(path / "adapter_model.safetensors")
        self.assertEqual(len(tensors), 6)
        norms = plan.targets[0].original_row_norms
        assert norms is not None
        self.assertTrue(torch.equal(tensors[f"{prefix}.lora_magnitude_vector"], norms))

        expected = self.get_logits(self.make_edited_model(plan))
        self.assertGreater((expected - self.get_logits(make_model())).abs().max(), 1e-3)
        model = self.load_adapter(path)
        torch.testing.assert_close(self.get_logits(model), expected, rtol=0, atol=1e-5)

        merged = model.merge_and_unload()
        for target in plan.targets:
            key = target.base_weight_key
            torch.testing.assert_close(
                merged.get_parameter(key).detach(),
                apply_edit(self.weights[key], target),
                rtol=0,
                atol=1e-5,
            )

    def test_dora_named_adapter(self) -> None:
        plan = make_plan(make_target(O_PROJ, self.weights[O_PROJ]))
        path = export_dora_adapter(plan, self.output, adapter_name="custom")
        self.assertEqual(path, self.output / "custom")
        torch.testing.assert_close(
            self.get_logits(self.load_adapter(path)),
            self.get_logits(self.make_edited_model(plan)),
            rtol=0,
            atol=1e-5,
        )
        with self.assertRaisesRegex(ValueError, "adapter name"):
            export_dora_adapter(plan, self.output, adapter_name="../escape")

    def test_dora_skips_inactive_targets(self) -> None:
        inactive = replace(
            make_target(DOWN_PROJ, self.weights[DOWN_PROJ], "additive"), active=False
        )
        active = make_target(O_PROJ, self.weights[O_PROJ])
        path = export_dora_adapter(make_plan(active, inactive), self.output)
        torch.testing.assert_close(
            self.get_logits(self.load_adapter(path)),
            self.get_logits(self.make_edited_model(make_plan(active))),
            rtol=0,
            atol=1e-5,
        )

    def test_dora_rejects_unsupported_plans(self) -> None:
        W = self.weights[O_PROJ].clone()
        W[3] = 0
        cases = [
            ("zero row", [make_target(O_PROJ, W)], "zero norm"),
            ("additive", [make_target(O_PROJ, W, "additive")], "additive"),
            ("no targets", [], "no active targets"),
        ]
        for name, targets, pattern in cases:
            with self.subTest(name), self.assertRaisesRegex(ValueError, pattern):
                export_dora_adapter(make_plan(*targets), self.output)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_output_directory_is_protected(self) -> None:
        plan = make_plan(make_target(O_PROJ, self.weights[O_PROJ]))
        export_dora_adapter(plan, self.output)
        with self.assertRaises(FileExistsError):
            export_dora_adapter(plan, self.output)
        with self.assertRaises(FileExistsError):
            export_svd_refit_lora(self.weights, plan, self.output)

    def test_svd_refit_full_rank_is_exact(self) -> None:
        plan = make_plan(
            make_target(O_PROJ, self.weights[O_PROJ]),
            make_target(DOWN_PROJ, self.weights[DOWN_PROJ], "additive", scaling=0.5),
        )
        report = export_svd_refit_lora(
            self.weights, plan, self.output, rank=HIDDEN_SIZE
        )
        self.assertLess(report.max_relative_frobenius_error, 1e-6)
        self.assertLess(report.max_row_norm_drift, 1e-6)
        torch.testing.assert_close(
            self.get_logits(self.load_adapter(self.output)),
            self.get_logits(self.make_edited_model(plan)),
            rtol=0,
            atol=1e-5,
        )

    def test_svd_refit_error_is_optimal_and_reported(self) -> None:
        W = self.weights[O_PROJ]
        target = make_target(O_PROJ, W)
        delta = apply_edit(W, target) - W
        singular_values = LA.svdvals(delta)

        errors: list[float] = []
        for rank in (1, 2, 4, 8):
            output = self.root / f"rank-{rank}"
            report = export_svd_refit_lora(
                self.weights, make_plan(target), output, rank=rank
            )
            self.assertEqual(report.rank, rank)
            (result,) = report.targets

            # The Eckart-Young theorem gives the smallest possible error.
            optimum = singular_values[rank:].norm() / singular_values.norm()
            self.assertAlmostEqual(
                result.relative_frobenius_error, optimum.item(), places=5
            )
            errors.append(result.relative_frobenius_error)

            # Check the report against the weight that PEFT actually produces.
            model = self.load_adapter(output)
            merged = model.merge_and_unload()
            refit = merged.get_parameter(O_PROJ).detach()
            norms = LA.vector_norm(W, dim=1)
            drift = ((LA.vector_norm(refit, dim=1) - norms).abs() / norms).max()
            self.assertAlmostEqual(result.max_row_norm_drift, drift.item(), places=5)
        self.assertEqual(errors, sorted(errors, reverse=True))

    def test_svd_refit_is_plain_lora(self) -> None:
        # Only lora_A and lora_B tensors, a common rank, and no pattern overrides
        # are what convert_lora_to_gguf.py requires.
        plan = make_plan(
            make_target(O_PROJ, self.weights[O_PROJ], rank=2),
            make_target(DOWN_PROJ, self.weights[DOWN_PROJ], rank=3),
        )
        report = export_svd_refit_lora(self.weights, plan, self.output)
        self.assertEqual(report.rank, 3)
        config = json.loads((self.output / "adapter_config.json").read_text())
        self.assertIs(config["use_dora"], False)
        self.assertEqual((config["r"], config["lora_alpha"]), (3, 3))
        self.assertFalse(config["rank_pattern"] or config["alpha_pattern"])
        tensors = load_file(self.output / "adapter_model.safetensors")
        self.assertEqual(
            sorted(tensors),
            sorted(
                f"base_model.model.{key.removesuffix('.weight')}.lora_{factor}.weight"
                for key in self.weights
                for factor in "AB"
            ),
        )
        for name, tensor in tensors.items():
            self.assertEqual(tensor.shape[0 if "lora_A" in name else 1], 3)

    def test_svd_refit_supports_zero_rows(self) -> None:
        W = self.weights[O_PROJ].clone()
        W[3] = 0
        target = make_target(O_PROJ, W)
        B = target.lora_B.clone()
        B[3] = 0
        report = export_svd_refit_lora(
            {O_PROJ: W},
            make_plan(replace(target, lora_B=B)),
            self.output,
            rank=HIDDEN_SIZE,
        )
        self.assertLess(report.max_relative_frobenius_error, 1e-6)
        self.assertLess(report.max_row_norm_drift, 1e-6)

    def test_randomized_svd_is_deterministic_and_near_optimal(self) -> None:
        generator = torch.Generator().manual_seed(0)
        W = torch.randn(1100, 1050, generator=generator)
        target = make_target(O_PROJ, W, strength=0.5)
        singular_values = LA.svdvals(apply_edit(W, target) - W)
        optimum = (singular_values[2:].norm() / singular_values.norm()).item()

        contents = []
        for index in range(2):
            # The result must not depend on the global RNG, nor change its state.
            torch.manual_seed(index)
            state = torch.get_rng_state()
            output = self.root / str(index)
            report = export_svd_refit_lora(
                {O_PROJ: W}, make_plan(target), output, seed=5
            )
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            self.assertLess(report.max_relative_frobenius_error, optimum * 1.01)
            contents.append(load_file(output / "adapter_model.safetensors"))
        for name, tensor in contents[0].items():
            torch.testing.assert_close(tensor, contents[1][name])

    def test_svd_refit_validation(self) -> None:
        W = self.weights[O_PROJ]
        plan = make_plan(make_target(O_PROJ, W))
        with self.assertRaisesRegex(KeyError, "Missing base weight"):
            export_svd_refit_lora({}, plan, self.output)
        with self.assertRaisesRegex(ValueError, "Shape mismatch"):
            export_svd_refit_lora({O_PROJ: W[:4]}, plan, self.output)
        with self.assertRaisesRegex(ValueError, "finite"):
            export_svd_refit_lora({O_PROJ: W * float("nan")}, plan, self.output)
        with self.assertRaisesRegex(ValueError, "Rank"):
            export_svd_refit_lora(self.weights, plan, self.output, rank=0)
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
