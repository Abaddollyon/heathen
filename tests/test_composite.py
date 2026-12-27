# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Next-Gen Heretic contributors

"""Tests for CompositeParameters, NamespacedTrial, and CompositeModifier stacking."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from dataclasses import dataclass
from typing import Any, cast
from unittest.mock import patch

import optuna
import torch
from optuna import Trial
from peft import LoraConfig, PeftModel, get_peft_model
from pydantic import BaseModel, Field
from transformers import LlamaConfig, LlamaForCausalLM

from heretic.composite import (
    CompositeModifier,
    CompositeParameters,
    NamespacedTrial,
)
from heretic.config import (
    DatasetSpecification,
    ModifierConfig,
    Settings,
    SingleDatasetSpecification,
)
from heretic.modifier import Modifier, ModifierEntry, Serializable
from heretic.plugin import Context


def _make_settings(**overrides: Any) -> Settings:
    with tempfile.TemporaryDirectory() as directory:
        env = {k: v for k, v in os.environ.items() if not k.startswith("HERETIC_")}
        prev_cwd = os.getcwd()
        os.chdir(directory)
        try:
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(sys, "argv", ["heretic"]),
            ):
                return Settings(model="dummy-model", **overrides)
        finally:
            os.chdir(prev_cwd)


@dataclass
class _StageParams(Serializable):
    alpha: float
    layers: int
    mode: str

    def to_dict(self) -> dict[str, Any]:
        return {"alpha": self.alpha, "layers": self.layers, "mode": self.mode}

    def to_presentation_dict(self) -> dict[str, str]:
        return {
            "alpha": f"{self.alpha:.2f}",
            "layers": str(self.layers),
            "mode": self.mode,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _StageParams:
        return cls(
            alpha=float(data["alpha"]),
            layers=int(data["layers"]),
            mode=str(data["mode"]),
        )


class _StageSettings(BaseModel):
    tag: str = "default"
    prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="dummy/prompts",
            split="train[:10]",
            column="text",
        )
    )


class _FakeModel:
    def __init__(self, *, fast_reset: bool = True, inner_model: Any = None) -> None:
        self.model = inner_model
        self.fast_reset = fast_reset
        self.apply_lora_calls: list[int] = []
        self.reset_calls: int = 0
        self.applied_stages: list[tuple[str, _StageParams]] = []
        self._is_peft_wrapped = isinstance(inner_model, PeftModel)

    def apply_lora(self, lora_rank: int) -> None:
        if self._is_peft_wrapped:
            raise AssertionError("apply_lora called twice on an already-PEFT model!")
        self.apply_lora_calls.append(lora_rank)
        self._is_peft_wrapped = True

    def reset_model(self) -> bool:
        self.reset_calls += 1
        self.applied_stages.clear()
        if not self.fast_reset:
            self._is_peft_wrapped = False
        return self.fast_reset


class _FakeStageModifier(Modifier[_StageParams]):
    settings: _StageSettings

    def __init__(
        self,
        heretic_settings: Settings,
        stage_settings: _StageSettings,
        *,
        name: str,
        lora_rank: int | None,
        is_reproducible: bool = True,
        events: list[str] | None = None,
    ) -> None:
        super().__init__(heretic_settings=heretic_settings, settings=stage_settings)
        self._name = name
        self._lora_rank = lora_rank
        self._reproducible = is_reproducible
        self._events = events if events is not None else []
        self.reset_count = 0

    @property
    def modifier_name(self) -> str:
        return self._name

    @property
    def reproducible(self) -> bool:
        return self._reproducible

    def init(self, ctx: Context) -> None:
        self._events.append(f"init:{self._name}")
        if self._lora_rank is not None:
            ctx.get_model().apply_lora(self._lora_rank)

    def suggest_parameters(self, ctx: Context, trial: Trial) -> _StageParams:
        del ctx
        # Intentionally reuse identical parameter names across stages to prove namespacing.
        alpha = trial.suggest_float("alpha", 0.1, 1.0)
        layers = trial.suggest_int("layers", 1, 8)
        mode = trial.suggest_categorical("mode", ["soft", "hard"])
        trial.set_user_attr("stage_tag", self._name)
        return _StageParams(alpha=alpha, layers=layers, mode=mode)

    def modify_model(self, ctx: Context, parameters: _StageParams) -> None:
        self._events.append(f"modify:{self._name}:{parameters.alpha:.3f}")
        model = cast(_FakeModel, ctx.get_model())
        model.applied_stages.append((self._name, parameters))

    def reset_model(self, ctx: Context) -> None:
        self.reset_count += 1
        self._events.append(f"reset:{self._name}")
        model = ctx.get_model()
        fast_path = model.reset_model()
        if not fast_path and self._lora_rank is not None:
            model.apply_lora(self._lora_rank)


class CompositeParametersTests(unittest.TestCase):
    def test_round_trip_and_presentation_prefixes(self) -> None:
        params = CompositeParameters(
            stages=[
                {"alpha": 0.5, "nested": {"weight": 1.25}},
                {"alpha": 0.8, "enabled": True, "layers": 4},
            ]
        )
        raw = params.to_dict()
        # Mutating returned dict does not mutate original dataclass.
        raw["stages"][0]["alpha"] = 99.0
        self.assertEqual(params.stages[0]["alpha"], 0.5)

        restored = CompositeParameters.from_dict(params.to_dict())
        self.assertEqual(restored, params)

        presented = params.to_presentation_dict()
        self.assertEqual(presented["m0.alpha"], "0.5000")
        self.assertEqual(presented["m0.nested.weight"], "1.2500")
        self.assertEqual(presented["m1.alpha"], "0.8000")
        self.assertEqual(presented["m1.enabled"], "True")
        self.assertEqual(presented["m1.layers"], "4")

    def test_from_dict_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            CompositeParameters.from_dict({})
        with self.assertRaises(TypeError):
            CompositeParameters.from_dict({"stages": "not-a-list"})
        with self.assertRaises(TypeError):
            CompositeParameters.from_dict({"stages": ["not-a-dict"]})


class NamespacedTrialTests(unittest.TestCase):
    def setUp(self) -> None:
        optuna.logging.set_verbosity(optuna.logging.WARNING)

    def test_prefixes_all_suggest_methods_and_prevents_collisions(self) -> None:
        study = optuna.create_study(direction="minimize")
        trial = study.ask()

        ns0 = NamespacedTrial(trial, "m0")
        ns1 = NamespacedTrial(trial, "m1")

        f0 = ns0.suggest_float("alpha", 0.0, 1.0)
        i0 = ns0.suggest_int("layers", 1, 5)
        c0 = ns0.suggest_categorical("mode", ["a", "b"])
        ns0.set_user_attr("note", "stage0")

        # Same names with different bounds/choices must NOT collide!
        f1 = ns1.suggest_float("alpha", 10.0, 20.0)
        i1 = ns1.suggest_int("layers", 10, 20)
        c1 = ns1.suggest_categorical("mode", ["x", "y"])
        ns1.set_user_attr("note", "stage1")

        self.assertTrue(0.0 <= f0 <= 1.0)
        self.assertTrue(10.0 <= f1 <= 20.0)
        self.assertTrue(1 <= i0 <= 5)
        self.assertTrue(10 <= i1 <= 20)
        self.assertIn(c0, ("a", "b"))
        self.assertIn(c1, ("x", "y"))

        self.assertIn("m0.alpha", trial.params)
        self.assertIn("m1.alpha", trial.params)
        self.assertIn("m0.layers", trial.params)
        self.assertIn("m1.layers", trial.params)
        self.assertIn("m0.mode", trial.params)
        self.assertIn("m1.mode", trial.params)
        self.assertEqual(trial.user_attrs["m0.note"], "stage0")
        self.assertEqual(trial.user_attrs["m1.note"], "stage1")
        self.assertEqual(ns0.number, trial.number)

    def test_invalid_prefix_raises(self) -> None:
        study = optuna.create_study(direction="minimize")
        trial = study.ask()
        for bad in ("", "   ", "...", "m 0"):
            with self.assertRaises(ValueError):
                NamespacedTrial(trial, bad)


class CompositeModifierTests(unittest.TestCase):
    def setUp(self) -> None:
        optuna.logging.set_verbosity(optuna.logging.WARNING)

    def test_empty_entries_raises(self) -> None:
        with self.assertRaises(ValueError):
            CompositeModifier([])

    def test_stacking_lifecycle_namespacing_order_reset_and_config(self) -> None:
        settings = _make_settings(seed=13)
        events: list[str] = []
        stage0 = _FakeStageModifier(
            settings,
            _StageSettings(
                tag="ablit",
                prompts=SingleDatasetSpecification(
                    dataset="ds/good", split="train[:5]", column="text"
                ),
            ),
            name="Abliteration",
            lora_rank=3,
            is_reproducible=True,
            events=events,
        )
        stage1 = _FakeStageModifier(
            settings,
            _StageSettings(
                tag="ara",
                prompts=SingleDatasetSpecification(
                    dataset="ds/bad", split="train[:5]", column="text"
                ),
            ),
            name="ARA",
            lora_rank=16,
            is_reproducible=True,
            events=events,
        )
        entries = [
            ModifierEntry(
                modifier=stage0,
                name="Abliteration",
                config=ModifierConfig(plugin="tests.fake.A", instance_name="first"),
            ),
            ModifierEntry(
                modifier=stage1,
                name="ARA",
                config=ModifierConfig(plugin="tests.fake.B", instance_name="second"),
            ),
        ]

        composite = CompositeModifier(entries, heretic_settings=settings)
        self.assertEqual(composite.modifier_name, "Abliteration + ARA")
        self.assertTrue(composite.reproducible)

        model = _FakeModel(fast_reset=True)
        ctx = Context(settings=settings, model=cast(Any, model))

        # init() runs stages in order and calls apply_lora ONCE with sum(3, 16) = 19.
        composite.init(ctx)
        self.assertEqual(events[:2], ["init:Abliteration", "init:ARA"])
        self.assertEqual(model.apply_lora_calls, [19])

        # Run a trial through Optuna with colliding stage parameter names.
        study = optuna.create_study(direction="minimize")
        trial = study.ask()
        params = composite.suggest_parameters(ctx, trial)
        trial.set_user_attr("parameters", params.to_dict())

        self.assertEqual(len(params.stages), 2)
        self.assertIn("m0.alpha", trial.params)
        self.assertIn("m1.alpha", trial.params)
        self.assertEqual(trial.user_attrs["m0.stage_tag"], "Abliteration")
        self.assertEqual(trial.user_attrs["m1.stage_tag"], "ARA")

        # modify_model executes stages strictly in order with typed _StageParams.
        composite.modify_model(ctx, params)
        self.assertEqual(
            [name for name, _ in model.applied_stages], ["Abliteration", "ARA"]
        )
        self.assertIsInstance(model.applied_stages[0][1], _StageParams)
        self.assertIsInstance(model.applied_stages[1][1], _StageParams)
        self.assertAlmostEqual(
            model.applied_stages[0][1].alpha, trial.params["m0.alpha"]
        )
        self.assertAlmostEqual(
            model.applied_stages[1][1].alpha, trial.params["m1.alpha"]
        )

        # render_trial_parameters delegates to stage to_presentation_dict() with m0./m1. prefixes.
        rendered = composite.render_trial_parameters(trial)
        self.assertEqual(rendered["m0.alpha"], f"{trial.params['m0.alpha']:.2f}")
        self.assertEqual(rendered["m1.alpha"], f"{trial.params['m1.alpha']:.2f}")
        self.assertEqual(rendered["m0.layers"], str(trial.params["m0.layers"]))
        self.assertEqual(rendered["m1.mode"], str(trial.params["m1.mode"]))

        # Fast-path reset_model calls underlying model.reset_model() ONCE cleanly.
        composite.reset_model(ctx)
        self.assertEqual(model.reset_calls, 1)
        self.assertEqual(stage0.reset_count, 1)
        self.assertEqual(stage1.reset_count, 1)
        self.assertEqual(model.apply_lora_calls, [19])  # Not re-applied on fast path.

        # Slow-path reset_model resets ONCE and re-applies LoRA ONCE with summed rank.
        model.fast_reset = False
        composite.reset_model(ctx)
        self.assertEqual(model.reset_calls, 2)
        self.assertEqual(model.apply_lora_calls, [19, 19])

        # Dataset specs aggregate across all stages.
        specs = composite.get_dataset_specifications()
        self.assertEqual(len(specs), 2)
        self.assertEqual(cast(SingleDatasetSpecification, specs[0]).dataset, "ds/good")
        self.assertEqual(cast(SingleDatasetSpecification, specs[1]).dataset, "ds/bad")

        # write_settings_to_config writes each stage under its instance namespace.
        composite.write_settings_to_config()
        modifier_table = cast(dict[str, Any], settings.model_extra)["modifier"]
        self.assertEqual(modifier_table["_FakeStageModifier_first"]["tag"], "ablit")
        self.assertEqual(modifier_table["_FakeStageModifier_second"]["tag"], "ara")

    def test_init_does_not_double_wrap_real_peft_model(self) -> None:
        torch.manual_seed(0)
        cfg = LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
        base = LlamaForCausalLM(cfg)
        peft_wrapped = get_peft_model(
            base,
            LoraConfig(
                r=4,
                lora_alpha=4,
                target_modules=["model.layers.0.self_attn.o_proj"],
                task_type="CAUSAL_LM",
            ),
        )
        settings = _make_settings(seed=5)
        model = _FakeModel(inner_model=peft_wrapped)
        stage0 = _FakeStageModifier(
            settings, _StageSettings(), name="Stage0", lora_rank=4
        )
        stage1 = _FakeStageModifier(
            settings, _StageSettings(), name="Stage1", lora_rank=8
        )
        composite = CompositeModifier(
            [
                ModifierEntry(stage0, "Stage0", ModifierConfig(plugin="tests.a")),
                ModifierEntry(stage1, "Stage1", ModifierConfig(plugin="tests.b")),
            ],
            heretic_settings=settings,
        )
        composite.init(Context(settings=settings, model=cast(Any, model)))
        # Already a PeftModel -> apply_lora must never be invoked.
        self.assertEqual(model.apply_lora_calls, [])

    def test_reproducible_false_if_any_stage_not_reproducible(self) -> None:
        settings = _make_settings()
        s0 = _FakeStageModifier(
            settings, _StageSettings(), name="A", lora_rank=None, is_reproducible=True
        )
        s1 = _FakeStageModifier(
            settings, _StageSettings(), name="B", lora_rank=None, is_reproducible=False
        )
        composite = CompositeModifier(
            [
                ModifierEntry(s0, "A", ModifierConfig(plugin="tests.a")),
                ModifierEntry(s1, "B", ModifierConfig(plugin="tests.b")),
            ],
            heretic_settings=settings,
        )
        self.assertFalse(composite.reproducible)

    def test_modify_model_rejects_stage_count_mismatch(self) -> None:
        settings = _make_settings()
        s0 = _FakeStageModifier(settings, _StageSettings(), name="A", lora_rank=None)
        composite = CompositeModifier(
            [ModifierEntry(s0, "A", ModifierConfig(plugin="tests.a"))],
            heretic_settings=settings,
        )
        ctx = Context(settings=settings, model=cast(Any, _FakeModel()))
        with self.assertRaises(ValueError):
            composite.modify_model(ctx, CompositeParameters(stages=[{}, {}]))


if __name__ == "__main__":
    unittest.main()
