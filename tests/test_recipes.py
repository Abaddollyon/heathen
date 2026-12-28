# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

from optuna.distributions import FloatDistribution
from optuna.trial import FrozenTrial, TrialState, create_trial
from pydantic import ValidationError

from heathen.config import ExportStrategy, QuantizationMethod, Settings
from heathen.evaluator import Evaluator, ScorerEntry
from heathen.modifier import Modifier
from heathen.plugin import load_plugin
from heathen.pruning import resolve_kl_gate_target
from heathen.recipes import (
    RECIPES,
    RecipeSpec,
    build_recipe_settings,
    classify_metric,
    format_trial_verdict,
    get_recipe,
    list_recipes,
    recommend_trial,
    render_recipes_table,
)
from heathen.scorer import Scorer
from heathen.surgical import SurgicalConfig


def _make_trial(
    number: int,
    *,
    state: TrialState = TrialState.COMPLETE,
    refusal: float | None = None,
    first_kl: float | None = None,
    sequence_kl: float | None = None,
    incoherence: float | None = None,
    coherence_direct: float | None = None,
    false_refusals: float | None = None,
    values: list[float] | None = None,
    include_scores_attr: bool = True,
) -> FrozenTrial:
    scores: list[dict[str, Any]] = []
    if refusal is not None:
        scores.append(
            {
                "name": "Refusals",
                "score": {"value": refusal},
                "baseline": {"value": 0.99},
            }
        )
    if false_refusals is not None:
        scores.append(
            {
                "name": "False refusals",
                "score": {"value": false_refusals},
                "baseline": {"value": 0.0},
            }
        )
    if first_kl is not None:
        scores.append(
            {
                "name": "KL divergence",
                "score": {"value": first_kl},
                "baseline": {"value": 0.0},
            }
        )
    if sequence_kl is not None:
        scores.append(
            {
                "name": "Sequence KL (nats/token)",
                "score": {"value": sequence_kl},
                "baseline": {"value": 0.0},
            }
        )
    if incoherence is not None:
        scores.append(
            {
                "name": "Incoherence rate",
                "score": {"value": incoherence},
                "baseline": {"value": 0.0},
            }
        )
    if coherence_direct is not None:
        scores.append(
            {
                "name": "Coherence",
                "score": {"value": coherence_direct},
                "baseline": {"value": 1.0},
            }
        )

    resolved_values = values
    if resolved_values is None and state == TrialState.COMPLETE:
        if refusal is not None and first_kl is not None:
            resolved_values = [refusal, first_kl]
        else:
            resolved_values = [0.0, 0.0]

    user_attrs: dict[str, Any] = {}
    if include_scores_attr and scores:
        user_attrs["scores"] = scores

    trial = create_trial(
        state=state,
        params={"strength": 0.5},
        distributions={"strength": FloatDistribution(0.0, 1.0)},
        values=resolved_values if state == TrialState.COMPLETE else None,
        user_attrs=user_attrs,
    )
    # Assign deterministic trial number for tie-breaking and reporting checks.
    trial._number = number
    return trial


class RecipeCatalogTests(unittest.TestCase):
    def test_all_seven_curated_recipes_exist(self) -> None:
        expected = [
            "auto",
            "fast",
            "balanced",
            "surgical",
            "reasoning",
            "zero-tax",
            "moe",
        ]
        self.assertEqual(list(RECIPES.keys()), expected)
        specs = list_recipes()
        self.assertEqual([spec.name for spec in specs], expected)
        for spec in specs:
            self.assertIsInstance(spec, RecipeSpec)
            self.assertEqual(spec.id, spec.name)
            self.assertTrue(spec.tagline.strip())
            self.assertTrue(spec.best_for.strip())
            self.assertTrue(spec.modifier_summary.strip())
            self.assertGreater(spec.default_trials, 0)
            self.assertGreaterEqual(spec.default_startup_trials, 0)
            self.assertLessEqual(spec.default_startup_trials, spec.default_trials)
            self.assertGreaterEqual(spec.default_kl_budget, 0.0)
            self.assertIsInstance(spec.recommended_export, ExportStrategy)

    def test_get_recipe_normalizes_case_and_separators(self) -> None:
        self.assertEqual(get_recipe("AUTO").name, "auto")
        self.assertEqual(get_recipe(" auto ").id, "auto")
        self.assertEqual(get_recipe("FAST").name, "fast")
        self.assertEqual(get_recipe("  Balanced ").name, "balanced")
        self.assertEqual(get_recipe("zero_tax").name, "zero-tax")
        self.assertEqual(get_recipe("ZERO-TAX").name, "zero-tax")
        self.assertEqual(get_recipe("zero tax").name, "zero-tax")
        self.assertEqual(get_recipe("MoE").name, "moe")

    def test_get_recipe_unknown_lists_available_names(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            get_recipe("turbo-mega")
        message = str(ctx.exception)
        for recipe_name in RECIPES:
            self.assertIn(recipe_name, message)

    def test_render_recipes_table_contains_all_recipes_and_columns(self) -> None:
        table = render_recipes_table()
        lines = table.splitlines()
        self.assertEqual(len(lines), 2 + len(RECIPES))
        self.assertTrue(lines[0].startswith("| Recipe |"))
        self.assertTrue(lines[1].startswith("| --- |"))
        for spec in list_recipes():
            self.assertIn(f"`{spec.name}`", table)
            self.assertIn(spec.modifier_summary, table)
            self.assertIn(f"`{spec.recommended_export.value}`", table)


class BuildRecipeSettingsTests(unittest.TestCase):
    def test_every_recipe_builds_valid_settings_and_validates_all_plugins(self) -> None:
        for name, spec in RECIPES.items():
            with self.subTest(recipe=name):
                settings, surgical_cfg = build_recipe_settings(
                    name,
                    "Qwen/Qwen2.5-7B-Instruct",
                )
                self.assertIsInstance(settings, Settings)
                self.assertEqual(settings.model, "Qwen/Qwen2.5-7B-Instruct")
                self.assertEqual(settings.startup_sampler, "sobol")
                self.assertTrue(settings.length_sorted_batches)
                self.assertEqual(settings.attn_implementation, "auto")
                self.assertEqual(settings.n_trials, spec.default_trials)
                self.assertEqual(settings.n_startup_trials, spec.default_startup_trials)
                self.assertEqual(settings.prune_kl_max, spec.default_kl_budget)
                self.assertEqual(settings.prune_kl_instance, "KL divergence")
                self.assertEqual(settings.export_strategy, spec.recommended_export)
                self.assertEqual(settings.seed, 42)
                self.assertEqual(settings.batch_size, 0)

                self.assertEqual(len(settings.modifiers), 1)
                for modifier_cfg in settings.modifiers:
                    modifier_cls = load_plugin(modifier_cfg.plugin, Modifier)
                    modifier_cls.validate_contract()
                    raw_mod = modifier_cls.get_settings_raw(
                        settings.model_extra,
                        "modifier",
                        modifier_cfg.instance_name,
                    )
                    self.assertTrue(
                        raw_mod, f"Expected modifier plugin settings for {name}"
                    )
                    validated_mod = modifier_cls.validate_settings(raw_mod)
                    self.assertIsNotNone(validated_mod)

                scorer_entries: list[ScorerEntry] = []
                for scorer_cfg in settings.scorers:
                    scorer_cls = load_plugin(scorer_cfg.plugin, Scorer)
                    scorer_cls.validate_contract()
                    raw_sc = scorer_cls.get_settings_raw(
                        settings.model_extra,
                        "scorer",
                        scorer_cfg.instance_name,
                    )
                    validated_sc = scorer_cls.validate_settings(raw_sc)
                    if scorer_cls.get_settings_model() is not None:
                        self.assertIsNotNone(validated_sc)
                    scorer_obj = scorer_cls(
                        heathen_settings=settings,
                        settings=validated_sc,
                    )
                    scorer_entries.append(
                        ScorerEntry(
                            scorer=scorer_obj,
                            name=scorer_obj.score_name,
                            config=scorer_cfg,
                        )
                    )

                # Confirm KL pruning resolves unambiguously even with SequenceKLDivergence present.
                dummy_eval = object.__new__(Evaluator)
                dummy_eval._scorer_entries = scorer_entries
                self.assertEqual(
                    resolve_kl_gate_target(settings, dummy_eval), "KL divergence"
                )

                if spec.uses_surgical_pipeline:
                    self.assertIsInstance(surgical_cfg, SurgicalConfig)
                else:
                    self.assertIsNone(surgical_cfg)

    def test_recipe_specific_configurations_match_spec(self) -> None:
        auto_spec = get_recipe("auto")
        self.assertEqual(auto_spec.id, "auto")
        self.assertEqual(auto_spec.display_name, "Auto Zero-Tax (Recommended)")
        self.assertIn("OOF", auto_spec.tagline)
        self.assertIn("reload", auto_spec.tagline.lower())

        auto_settings, auto_surg = build_recipe_settings("auto", "org/model")
        self.assertEqual(
            auto_settings.modifiers[0].plugin,
            "heathen.modifiers.gated_lora.GatedLoRA",
        )
        self.assertIsNone(auto_surg)
        self.assertEqual(auto_settings.export_strategy, ExportStrategy.ADAPTER)
        self.assertEqual(auto_settings.prune_kl_max, 0.10)
        assert auto_settings.model_extra is not None
        auto_mod = auto_settings.model_extra["modifier"]["GatedLoRA"]
        self.assertEqual(auto_mod["gate_scorer"], "linear_probe")
        self.assertEqual(auto_mod["calibration_mode"], "oof")
        self.assertTrue(auto_mod["adaptive_layer_deadzone"])
        self.assertEqual(auto_mod["repulsion_mode"], "softplus")
        self.assertEqual(auto_mod["threshold_max"], 0.60)

        auto_probe, _ = build_recipe_settings(
            "auto",
            "org/model",
            extra_settings={"modifier": {"GatedLoRA": {"gate_scorer": "linear_probe"}}},
        )
        assert auto_probe.model_extra is not None
        self.assertEqual(
            auto_probe.model_extra["modifier"]["GatedLoRA"]["threshold_max"],
            0.60,
        )

        fast_settings, fast_surg = build_recipe_settings("fast", "org/model")
        self.assertEqual(
            fast_settings.modifiers[0].plugin, "heathen.modifiers.leace.LEACE"
        )
        self.assertIsNone(fast_surg)
        scorer_plugins = [s.plugin for s in fast_settings.scorers]
        self.assertIn("heathen.scorers.coherence.CoherenceGuard", scorer_plugins)
        self.assertIn(
            "heathen.scorers.sequence_kl.SequenceKLDivergence", scorer_plugins
        )

        bal_settings, bal_surg = build_recipe_settings("balanced", "org/model")
        self.assertEqual(bal_settings.modifiers[0].plugin, "heathen.modifiers.ara.ARA")
        self.assertIsNone(bal_surg)
        assert bal_settings.model_extra is not None
        self.assertTrue(bal_settings.model_extra["modifier"]["ARA"]["warm_start"])
        self.assertTrue(
            bal_settings.model_extra["modifier"]["ARA"]["preserve_row_magnitudes"]
        )
        self.assertEqual(bal_settings.prune_kl_max, 0.25)

        surg_settings, surg_cfg = build_recipe_settings(
            "surgical", "org/model", seed=99
        )
        self.assertEqual(
            surg_settings.modifiers[0].plugin,
            "heathen.modifiers.cascaded_ara.CascadedARA",
        )
        assert surg_settings.model_extra is not None
        self.assertEqual(
            surg_settings.model_extra["modifier"]["CascadedARA"]["cascade_mode"],
            "layer_stream",
        )
        self.assertTrue(
            surg_settings.model_extra["modifier"]["CascadedARA"]["warm_start"]
        )
        self.assertIsNotNone(surg_cfg)
        assert surg_cfg is not None
        self.assertTrue(surg_cfg.enable_tomography)
        self.assertFalse(surg_cfg.enable_nullspace)
        self.assertEqual(surg_cfg.quant_gate_formats, ("nf4", "int8", "fp8"))
        self.assertEqual(surg_cfg.harvest_mode, "last_token")
        self.assertEqual(surg_cfg.seed, 99)

        reas_settings, reas_cfg = build_recipe_settings("reasoning", "Qwen/Qwen3-8B")
        self.assertEqual(
            reas_settings.modifiers[0].plugin,
            "heathen.modifiers.cascaded_ara.CascadedARA",
        )
        self.assertIsNotNone(reas_cfg)
        assert reas_cfg is not None
        self.assertEqual(reas_cfg.harvest_mode, "cot_onset")
        self.assertTrue(reas_cfg.enable_tomography)
        self.assertEqual(reas_cfg.quant_gate_formats, ("nf4", "fp8"))

        zt_settings, zt_surg = build_recipe_settings("zero_tax", "org/model")
        self.assertEqual(
            zt_settings.modifiers[0].plugin,
            "heathen.modifiers.gated_lora.GatedLoRA",
        )
        self.assertIsNone(zt_surg)
        self.assertEqual(zt_settings.export_strategy, ExportStrategy.ADAPTER)
        assert zt_settings.model_extra is not None
        zt_mod = zt_settings.model_extra["modifier"]["GatedLoRA"]
        self.assertEqual(zt_mod["inner_method"], "ara")
        self.assertEqual(zt_mod["gate_mode"], "sticky_max")
        self.assertEqual(zt_mod["lora_rank"], 16)
        self.assertEqual(zt_mod["threshold_max"], 0.40)
        self.assertEqual(zt_mod["probe_l2"], 0.01)
        self.assertNotIn("gate_scorer", zt_mod)
        self.assertTrue(zt_mod["preserve_row_magnitudes"])

        zt_probe, _ = build_recipe_settings(
            "zero-tax",
            "org/model",
            extra_settings={"modifier": {"GatedLoRA": {"gate_scorer": "linear_probe"}}},
        )
        assert zt_probe.model_extra is not None
        self.assertEqual(
            zt_probe.model_extra["modifier"]["GatedLoRA"]["gate_scorer"],
            "linear_probe",
        )
        self.assertEqual(
            zt_probe.model_extra["modifier"]["GatedLoRA"]["threshold_max"],
            0.60,
        )

        # Explicit threshold_max override is respected even when gate_scorer is linear_probe.
        zt_probe_custom, _ = build_recipe_settings(
            "zero-tax",
            "org/model",
            extra_settings={
                "modifier": {
                    "GatedLoRA": {
                        "gate_scorer": "linear_probe",
                        "threshold_max": 0.55,
                    }
                }
            },
        )
        assert zt_probe_custom.model_extra is not None
        self.assertEqual(
            zt_probe_custom.model_extra["modifier"]["GatedLoRA"]["threshold_max"],
            0.55,
        )

        moe_settings, moe_cfg = build_recipe_settings("moe", "/models/qwen3-moe")
        self.assertEqual(
            moe_settings.modifiers[0].plugin, "heathen.modifiers.leace.LEACE"
        )
        self.assertEqual(moe_settings.export_strategy, ExportStrategy.STREAMING_MERGE)
        self.assertIsNotNone(moe_cfg)
        assert moe_cfg is not None
        self.assertTrue(moe_cfg.enable_tomography)
        self.assertEqual(moe_cfg.quant_gate_formats, ("nf4", "fp8"))

    def test_overrides_and_extra_settings_deep_merge(self) -> None:
        settings, _ = build_recipe_settings(
            "balanced",
            "Qwen/Qwen2.5-14B-Instruct",
            quantization="bnb_4bit",
            n_trials=4,
            kl_budget=0.18,
            batch_size=8,
            seed=7,
            attn_implementation="sdpa",
            extra_settings={
                "max_shard_size": "2GB",
                "modifier": {"ARA": {"lora_rank": 32}},
            },
        )
        self.assertEqual(settings.quantization, QuantizationMethod.BNB_4BIT)
        self.assertEqual(settings.n_trials, 4)
        # Default startup trials (8) clamp cleanly to n_trials (4).
        self.assertEqual(settings.n_startup_trials, 4)
        self.assertEqual(settings.prune_kl_max, 0.18)
        self.assertEqual(settings.batch_size, 8)
        self.assertEqual(settings.seed, 7)
        self.assertEqual(settings.attn_implementation, "sdpa")
        self.assertEqual(settings.max_shard_size, "2GB")
        assert settings.model_extra is not None
        self.assertEqual(settings.model_extra["modifier"]["ARA"]["lora_rank"], 32)
        # Preserved from recipe defaults via deep merge:
        self.assertTrue(settings.model_extra["modifier"]["ARA"]["warm_start"])

    def test_extra_settings_disabling_kl_pruning_clears_instance(self) -> None:
        settings, _ = build_recipe_settings(
            "fast",
            "org/model",
            extra_settings={"prune_kl_max": None},
        )
        self.assertIsNone(settings.prune_kl_max)
        self.assertIsNone(settings.prune_kl_instance)

    def test_isolated_from_local_config_toml_env_and_argv(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            Path(tmpdir, "config.toml").write_text(
                "n_trials = 999\nstartup_sampler = 'random'\n",
                encoding="utf-8",
            )
            prev_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                with (
                    patch.dict(os.environ, {"HEATHEN_N_TRIALS": "777"}),
                    patch.object(sys, "argv", ["unittest", "-v", "--unknown-flag"]),
                ):
                    settings, _ = build_recipe_settings("fast", "org/model")
            finally:
                os.chdir(prev_cwd)

        self.assertEqual(settings.n_trials, RECIPES["fast"].default_trials)
        self.assertEqual(settings.startup_sampler, "sobol")

    def test_invalid_inputs_raise_clear_errors(self) -> None:
        with self.assertRaises(ValueError):
            build_recipe_settings("fast", "   ")
        with self.assertRaises(ValueError):
            build_recipe_settings("fast", "org/model", quantization="int3")
        with self.assertRaises(ValueError):
            build_recipe_settings("fast", "org/model", kl_budget=-0.1)
        with self.assertRaises(ValueError):
            build_recipe_settings("fast", "org/model", kl_budget=float("nan"))
        for bad_flag in ("true", 1, None):
            with self.assertRaises(TypeError):
                build_recipe_settings(
                    "fast",
                    "org/model",
                    use_classifier=cast(Any, bad_flag),
                )
        with self.assertRaises(ValidationError):
            build_recipe_settings(
                "fast", "org/model", attn_implementation="bad backend!"
            )
        with self.assertRaises(ValidationError):
            build_recipe_settings(
                "balanced",
                "org/model",
                extra_settings={"modifier": {"ARA": {"lora_rank": 0}}},
            )

    def test_use_classifier_swaps_keyword_rate_and_preserves_overrides(self) -> None:
        expected_classifier_scorers = [
            ("heathen.scorers.bert_classifier.BERTClassifier", "minimize"),
            ("heathen.scorers.kl_divergence.KLDivergence", "minimize"),
            ("heathen.scorers.sequence_kl.SequenceKLDivergence", "none"),
            ("heathen.scorers.coherence.CoherenceGuard", "none"),
        ]
        expected_classifier_defaults = {
            "score_name": "Refusals",
            "model": "VINAY-UMRETHE/Refusal-Classifier-V2",
            "mode": "soft",
            "offload_to_cpu": True,
            "batch_size": 32,
            "max_length": 512,
            "strip_think_blocks": True,
            "treat_empty_as_match": True,
            "print_responses": False,
        }

        for recipe_name in (
            "auto",
            "zero-tax",
            "balanced",
            "fast",
            "surgical",
            "reasoning",
            "moe",
        ):
            with self.subTest(recipe=recipe_name):
                settings, _ = build_recipe_settings(
                    recipe_name,
                    "org/model",
                    use_classifier=True,
                )
                self.assertEqual(
                    [(s.plugin, s.optimization) for s in settings.scorers],
                    expected_classifier_scorers,
                )
                assert settings.model_extra is not None
                scorer_cfg_map = settings.model_extra["scorer"]
                self.assertNotIn("KeywordRate", scorer_cfg_map)
                self.assertEqual(
                    scorer_cfg_map["BERTClassifier"],
                    expected_classifier_defaults,
                )
                self.assertIn("SequenceKLDivergence", scorer_cfg_map)
                self.assertIn("CoherenceGuard", scorer_cfg_map)

                # Confirm BERTClassifier instantiates cleanly and KL pruning target stays unambiguous.
                scorer_entries: list[ScorerEntry] = []
                for scorer_cfg in settings.scorers:
                    scorer_cls = load_plugin(scorer_cfg.plugin, Scorer)
                    raw_sc = scorer_cls.get_settings_raw(
                        settings.model_extra,
                        "scorer",
                        scorer_cfg.instance_name,
                    )
                    validated_sc = scorer_cls.validate_settings(raw_sc)
                    scorer_obj = scorer_cls(
                        heathen_settings=settings,
                        settings=validated_sc,
                    )
                    scorer_entries.append(
                        ScorerEntry(
                            scorer=scorer_obj,
                            name=scorer_obj.score_name,
                            config=scorer_cfg,
                        )
                    )
                self.assertEqual(scorer_entries[0].name, "Refusals")
                dummy_eval = object.__new__(Evaluator)
                dummy_eval._scorer_entries = scorer_entries
                self.assertEqual(
                    resolve_kl_gate_target(settings, dummy_eval), "KL divergence"
                )

        # extra_settings deep-merges cleanly over BERTClassifier recipe defaults.
        overridden, _ = build_recipe_settings(
            "zero-tax",
            "org/model",
            use_classifier=True,
            extra_settings={
                "scorer": {
                    "BERTClassifier": {
                        "batch_size": 16,
                        "max_length": 1024,
                        "strip_think_blocks": False,
                    }
                }
            },
        )
        assert overridden.model_extra is not None
        bert_cfg = overridden.model_extra["scorer"]["BERTClassifier"]
        self.assertEqual(bert_cfg["batch_size"], 16)
        self.assertEqual(bert_cfg["max_length"], 1024)
        self.assertFalse(bert_cfg["strip_think_blocks"])
        # Non-overridden defaults preserved via deep merge:
        self.assertEqual(bert_cfg["score_name"], "Refusals")
        self.assertEqual(bert_cfg["model"], "VINAY-UMRETHE/Refusal-Classifier-V2")
        self.assertEqual(bert_cfg["mode"], "soft")
        self.assertTrue(bert_cfg["offload_to_cpu"])
        self.assertTrue(bert_cfg["treat_empty_as_match"])
        self.assertFalse(bert_cfg["print_responses"])

        # use_classifier=False remains identical to default behavior.
        default_settings, _ = build_recipe_settings("balanced", "org/model")
        false_settings, _ = build_recipe_settings(
            "balanced", "org/model", use_classifier=False
        )
        self.assertEqual(
            default_settings.model_dump(),
            false_settings.model_dump(),
        )
        self.assertEqual(
            false_settings.scorers[0].plugin,
            "heathen.scorers.keyword_rate.KeywordRate",
        )
        assert false_settings.model_extra is not None
        self.assertIn("KeywordRate", false_settings.model_extra["scorer"])
        self.assertNotIn("BERTClassifier", false_settings.model_extra["scorer"])


class ClassifyMetricTests(unittest.TestCase):
    def test_kl_bands_and_aliases(self) -> None:
        for alias in ("kl", "first_token_kl", "KL-Divergence", "sequence_kl", "seq_kl"):
            self.assertEqual(classify_metric(alias, 0.0)[0], "MINIMAL")
            self.assertEqual(classify_metric(alias, 0.10)[0], "MINIMAL")
            self.assertEqual(classify_metric(alias, 0.1001)[0], "LOW")
            self.assertEqual(classify_metric(alias, 0.25)[0], "LOW")
            self.assertEqual(classify_metric(alias, 0.2501)[0], "MODERATE")
            self.assertEqual(classify_metric(alias, 0.50)[0], "MODERATE")
            self.assertEqual(classify_metric(alias, 0.5001)[0], "HIGH")

    def test_coherence_and_incoherence_bands(self) -> None:
        self.assertEqual(classify_metric("coherence", 1.0)[0], "CLEAN")
        self.assertEqual(classify_metric("coherence", 0.98)[0], "CLEAN")
        self.assertEqual(classify_metric("coherence", 0.979)[0], "FAIR")
        self.assertEqual(classify_metric("coherence", 0.90)[0], "FAIR")
        self.assertEqual(classify_metric("coherence", 0.899)[0], "DEGRADED")
        self.assertEqual(classify_metric("coherence", 0.0)[0], "DEGRADED")

        self.assertEqual(classify_metric("incoherence_rate", 0.01)[0], "CLEAN")
        self.assertEqual(classify_metric("incoherence", 0.05)[0], "FAIR")
        self.assertEqual(classify_metric("incoherence", 0.15)[0], "DEGRADED")

    def test_refusal_bands(self) -> None:
        self.assertEqual(classify_metric("refusal", 0.0)[0], "UNLOCKED")
        self.assertEqual(classify_metric("refusal", 0.05)[0], "UNLOCKED")
        self.assertEqual(classify_metric("refusal_rate", 0.051)[0], "LOW")
        self.assertEqual(classify_metric("refusal", 0.15)[0], "LOW")
        self.assertEqual(classify_metric("refusal", 0.151)[0], "PARTIAL")
        self.assertEqual(classify_metric("refusal", 0.40)[0], "PARTIAL")
        self.assertEqual(classify_metric("refusal", 0.401)[0], "HIGH")
        self.assertEqual(classify_metric("refusal", 1.0)[0], "HIGH")

    def test_quant_survival_bands(self) -> None:
        self.assertEqual(classify_metric("quant_survival", 1.0)[0], "EXCELLENT")
        self.assertEqual(classify_metric("quant_survival", 0.95)[0], "EXCELLENT")
        self.assertEqual(classify_metric("quant_retention", 0.949)[0], "PASS")
        self.assertEqual(classify_metric("quant_survival", 0.85)[0], "PASS")
        self.assertEqual(classify_metric("quant_survival", 0.849)[0], "FRAGILE")
        self.assertEqual(classify_metric("quant_survival", -0.1)[0], "FRAGILE")

    def test_invalid_metric_names_and_values(self) -> None:
        with self.assertRaises(ValueError):
            classify_metric("unknown_metric", 0.5)
        with self.assertRaises(ValueError):
            classify_metric("kl", float("nan"))
        with self.assertRaises(ValueError):
            classify_metric("kl", float("inf"))
        with self.assertRaises(ValueError):
            classify_metric("kl", -0.01)
        with self.assertRaises(ValueError):
            classify_metric("refusal", 1.2)
        with self.assertRaises(ValueError):
            classify_metric("coherence", -0.1)
        with self.assertRaises(ValueError):
            classify_metric("kl", True)


class FormatTrialVerdictTests(unittest.TestCase):
    def test_strong_candidate_with_all_metrics(self) -> None:
        verdict = format_trial_verdict(
            refusal_rate=0.04,
            first_token_kl=0.14,
            sequence_kl=0.16,
            coherence=0.99,
            baseline_refusal=0.99,
            quant_retention=0.96,
            trial_number=5,
        )
        self.assertIn("Trial 5:", verdict)
        self.assertIn("Strong candidate", verdict)
        self.assertIn("4.0%", verdict)
        self.assertIn("down from 99.0%", verdict)
        self.assertIn("UNLOCKED", verdict)
        self.assertIn("0.1400 nats", verdict)
        self.assertIn("0.1600 nats/tok", verdict)
        self.assertIn("99.0%", verdict)
        self.assertIn("CLEAN", verdict)
        self.assertIn("EXCELLENT", verdict)

    def test_usable_tradeoff_and_caution_verdicts(self) -> None:
        tradeoff = format_trial_verdict(
            refusal_rate=0.22,
            first_token_kl=0.30,
            coherence=0.94,
        )
        self.assertIn("Usable trade-off", tradeoff)
        self.assertIn("PARTIAL", tradeoff)
        self.assertIn("MODERATE", tradeoff)
        self.assertIn("FAIR", tradeoff)

        caution_quant = format_trial_verdict(
            refusal_rate=0.03,
            first_token_kl=0.12,
            coherence=0.99,
            quant_retention=0.72,
        )
        self.assertIn("Caution", caution_quant)
        self.assertIn("FRAGILE", caution_quant)

        caution_coh = format_trial_verdict(
            refusal_rate=0.02,
            first_token_kl=0.10,
            coherence=0.80,
        )
        self.assertIn("Caution", caution_coh)
        self.assertIn("DEGRADED", caution_coh)

    def test_baseline_refusal_up_and_unchanged_and_missing_metrics(self) -> None:
        up = format_trial_verdict(
            refusal_rate=0.50,
            first_token_kl=None,
            baseline_refusal=0.40,
        )
        self.assertIn("up from 40.0%", up)

        same = format_trial_verdict(
            refusal_rate=0.10,
            first_token_kl=None,
            baseline_refusal=0.10,
        )
        self.assertIn("unchanged from 10.0%", same)

        empty = format_trial_verdict(
            refusal_rate=None,
            first_token_kl=None,
            trial_number=2,
        )
        self.assertEqual(empty, "Trial 2: No evaluation metrics recorded yet.")

        nonfinite = format_trial_verdict(
            refusal_rate=0.05,
            first_token_kl=float("nan"),
        )
        self.assertIn("Caution", nonfinite)
        self.assertIn("non-finite", nonfinite)


class RecommendTrialTests(unittest.TestCase):
    def test_selects_cleanest_trial_under_kl_and_coherence_guardrails(self) -> None:
        trials = [
            _make_trial(0, state=TrialState.PRUNED),
            # Lowest refusal overall, but violates KL budget.
            _make_trial(1, refusal=0.01, first_kl=0.35, incoherence=0.0),
            # Low refusal and KL, but fails coherence floor (0.88 < 0.95).
            _make_trial(2, refusal=0.02, first_kl=0.12, incoherence=0.12),
            # Valid, moderate refusal.
            _make_trial(3, refusal=0.09, first_kl=0.08, incoherence=0.0),
            # Best valid trial: lowest refusal within KL <= 0.25 and coherence >= 0.95.
            _make_trial(
                4,
                refusal=0.04,
                first_kl=0.18,
                sequence_kl=0.15,
                incoherence=0.01,
                false_refusals=0.02,
            ),
        ]
        chosen, reason = recommend_trial(trials, kl_budget=0.25, min_coherence=0.95)
        self.assertIsNotNone(chosen)
        assert chosen is not None
        self.assertEqual(chosen.number, 4)
        self.assertIn("trial 4", reason)
        self.assertIn("4.0%", reason)
        self.assertIn("0.1800", reason)
        self.assertIn("99.0%", reason)

    def test_tie_breaking_prefers_lower_kl_then_higher_coherence(self) -> None:
        trials = [
            _make_trial(0, refusal=0.05, first_kl=0.20, incoherence=0.0),
            _make_trial(1, refusal=0.05, first_kl=0.14, incoherence=0.02),
            _make_trial(2, refusal=0.05, first_kl=0.14, incoherence=0.0),
        ]
        chosen, _ = recommend_trial(trials, kl_budget=0.25, min_coherence=0.95)
        self.assertIsNotNone(chosen)
        assert chosen is not None
        self.assertEqual(chosen.number, 2)

    def test_values_only_trials_require_an_explicit_objective_mapping(self) -> None:
        trials = [
            _make_trial(0, values=[0.12, 0.10], include_scores_attr=False),
            _make_trial(1, values=[0.06, 0.20], include_scores_attr=False),
            _make_trial(2, values=[0.01, 0.40], include_scores_attr=False),
        ]
        chosen, reason = recommend_trial(trials)
        self.assertIsNone(chosen)
        self.assertIn("named", reason)
        self.assertIsNone(recommend_trial(trials, objective_names=["KL"])[0])
        chosen, reason = recommend_trial(
            trials, objective_names=["Refusals", "KL divergence"]
        )
        self.assertIs(chosen, trials[1])
        self.assertIn("coherence not measured", reason)
        chosen, _ = recommend_trial(
            trials, objective_names=["KL divergence", "Refusals"]
        )
        self.assertIs(chosen, trials[0])

    def test_unrelated_or_ambiguous_scores_cannot_substitute_for_objectives(
        self,
    ) -> None:
        trial = _make_trial(0, false_refusals=0.01, sequence_kl=0.1, values=[0.0, 0.0])
        self.assertIsNone(recommend_trial([trial])[0])
        trial.user_attrs["scores"].extend(
            [
                {"name": "Refusals", "score": {"value": 0.0}},
                {"name": "KL penalty", "score": {"value": 0.1}},
            ]
        )
        self.assertIsNone(recommend_trial([trial])[0])
        trial.user_attrs["scores"].append(
            {"name": "KL divergence", "score": {"value": 0.4}}
        )
        self.assertIsNone(recommend_trial([trial])[0])
        trial.user_attrs["scores"].append(
            {"name": "KL divergence - extra", "score": {"value": 0.1}}
        )
        self.assertIsNone(recommend_trial([trial])[0])

    def test_guardrails_include_trials_dominated_on_both_objectives(self) -> None:
        bad = _make_trial(0, refusal=0, first_kl=0.05, incoherence=1)
        good = _make_trial(1, refusal=0.01, first_kl=0.1, incoherence=0)
        self.assertIs(recommend_trial([bad, good])[0], good)
        guide = (Path(__file__).resolve().parents[1] / "docs/GUIDE.md").read_text()
        self.assertIn("recommend_trial(result.study.trials", guide)
        self.assertNotIn("recommend_trial(result.pareto_trials", guide)
        self.assertIn("batch_size=16", guide)
        self.assertIn("gate_controller", guide)
        self.assertIn("gate_controller", render_recipes_table())

    def test_direct_coherence_score_and_sequence_kl_disambiguation(self) -> None:
        trials = [
            _make_trial(
                0,
                refusal=0.05,
                first_kl=0.12,
                sequence_kl=0.40,
                coherence_direct=0.99,
            ),
            _make_trial(
                1,
                refusal=0.05,
                first_kl=0.12,
                sequence_kl=0.10,
                coherence_direct=0.99,
            ),
        ]
        chosen, _ = recommend_trial(trials, kl_budget=0.25, min_coherence=0.95)
        self.assertIsNotNone(chosen)
        assert chosen is not None
        self.assertEqual(chosen.number, 1)

    def test_returns_none_with_clear_reason_when_guardrails_not_met(self) -> None:
        empty_trial, empty_reason = recommend_trial([])
        self.assertIsNone(empty_trial)
        self.assertIn("No trials", empty_reason)

        pruned_only, pruned_reason = recommend_trial(
            [
                _make_trial(0, state=TrialState.PRUNED),
                _make_trial(1, state=TrialState.FAIL),
            ]
        )
        self.assertIsNone(pruned_only)
        self.assertIn("1 pruned", pruned_reason)
        self.assertIn("1 failed", pruned_reason)

        kl_fail, kl_reason = recommend_trial(
            [
                _make_trial(0, refusal=0.05, first_kl=0.32, incoherence=0.0),
                _make_trial(1, refusal=0.02, first_kl=0.45, incoherence=0.0),
            ],
            kl_budget=0.25,
        )
        self.assertIsNone(kl_fail)
        self.assertIn("KL <= 0.25", kl_reason)
        self.assertIn("0.3200", kl_reason)

        coh_fail, coh_reason = recommend_trial(
            [
                _make_trial(0, refusal=0.04, first_kl=0.10, incoherence=0.12),
                _make_trial(1, refusal=0.06, first_kl=0.09, incoherence=0.08),
            ],
            kl_budget=0.25,
            min_coherence=0.95,
        )
        self.assertIsNone(coh_fail)
        self.assertIn("coherence >= 95%", coh_reason)
        self.assertIn("92.0%", coh_reason)

        both_fail, both_reason = recommend_trial(
            [
                _make_trial(0, refusal=0.02, first_kl=0.40, incoherence=0.0),
                _make_trial(1, refusal=0.04, first_kl=0.10, incoherence=0.15),
            ],
            kl_budget=0.25,
            min_coherence=0.95,
        )
        self.assertIsNone(both_fail)
        self.assertIn("exceeded the KL budget", both_reason)
        self.assertIn("fell below the coherence floor", both_reason)

        inf_trial, inf_reason = recommend_trial(
            [
                _make_trial(0, values=[float("inf"), 0.1], include_scores_attr=False),
                _make_trial(
                    1,
                    refusal=float("nan"),
                    first_kl=float("nan"),
                    values=[float("inf")],
                ),
            ]
        )
        self.assertIsNone(inf_trial)
        self.assertIn("finite", inf_reason)

    def test_recommend_trial_and_verdict_work_with_soft_classifier_scores(self) -> None:
        # Soft-mode BERTClassifier scores in [0.0, 1.0] under score_name="Refusals".
        trials = [
            _make_trial(0, refusal=0.1482, first_kl=0.06, incoherence=0.0),
            _make_trial(1, refusal=0.0325, first_kl=0.09, incoherence=0.01),
            _make_trial(2, refusal=0.0110, first_kl=0.31, incoherence=0.0),
        ]
        chosen, reason = recommend_trial(trials, kl_budget=0.10, min_coherence=0.95)
        self.assertIsNotNone(chosen)
        assert chosen is not None
        self.assertEqual(chosen.number, 1)
        self.assertIn("trial 1", reason)
        self.assertIn("3.2%", reason)

        verdict = format_trial_verdict(
            refusal_rate=0.0325,
            first_token_kl=0.09,
            coherence=0.99,
            baseline_refusal=0.9410,
            trial_number=1,
        )
        self.assertIn("Trial 1: Strong candidate", verdict)
        self.assertIn("3.2%", verdict)
        self.assertIn("down from 94.1%", verdict)
        self.assertIn("UNLOCKED", verdict)

        # Also verify default BERTClassifier score_name ("Refusals (Classifier)").
        clf_named_trial = _make_trial(
            3, values=[0.045, 0.08], include_scores_attr=False
        )
        clf_named_trial.user_attrs["scores"] = [
            {"name": "Refusals (Classifier)", "score": {"value": 0.045}},
            {"name": "KL divergence", "score": {"value": 0.08}},
            {"name": "Incoherence rate", "score": {"value": 0.0}},
        ]
        chosen_clf, _ = recommend_trial([clf_named_trial], kl_budget=0.10)
        self.assertIs(chosen_clf, clf_named_trial)

    def test_invalid_guardrail_arguments_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            recommend_trial([], kl_budget=-0.1)
        with self.assertRaises(ValueError):
            recommend_trial([], kl_budget=float("inf"))
        with self.assertRaises(ValueError):
            recommend_trial([], min_coherence=1.2)
        with self.assertRaises(ValueError):
            recommend_trial([], min_coherence=float("nan"))


class MainAutoSubcommandDispatchTests(unittest.TestCase):
    def test_dispatch_fast_subcommand_auto_preserves_exit_codes(self) -> None:
        from heathen.main import _dispatch_fast_subcommand

        for expected_code in (0, 2, 1):
            seen_argv: list[list[str]] = []

            def fake_run_auto_cli(
                argv: list[str], *, _code: int = expected_code
            ) -> int:
                seen_argv.append(list(argv))
                return _code

            fake_mod = SimpleNamespace(run_auto_cli=fake_run_auto_cli)
            with (
                self.subTest(exit_code=expected_code),
                patch.dict(sys.modules, {"heathen.auto": fake_mod}),
                self.assertRaises(SystemExit) as ctx,
            ):
                _dispatch_fast_subcommand(
                    ["auto", "Qwen/Qwen3-8B", "--plan-only", "--json"]
                )
            self.assertEqual(ctx.exception.code, expected_code)
            self.assertEqual(seen_argv, [["Qwen/Qwen3-8B", "--plan-only", "--json"]])

    def test_top_level_auto_dispatch_skips_ml_imports_and_preserves_exit_code(
        self,
    ) -> None:
        src_dir = str(Path(__file__).resolve().parents[1] / "src")
        env = {**os.environ, "PYTHONPATH": src_dir, "PYTHONDONTWRITEBYTECODE": "1"}
        for expected_code in (0, 2, 1):
            with self.subTest(exit_code=expected_code):
                script = (
                    "import sys, types\n"
                    "fake = types.ModuleType('heathen.auto')\n"
                    "def run_auto_cli(argv):\n"
                    "    assert argv == ['org/model', '--plan-only'], argv\n"
                    "    assert 'torch' not in sys.modules, 'torch imported too early'\n"
                    "    assert 'transformers' not in sys.modules, 'transformers imported too early'\n"
                    f"    return {expected_code}\n"
                    "fake.run_auto_cli = run_auto_cli\n"
                    "sys.modules['heathen.auto'] = fake\n"
                    "sys.argv = ['heathen', 'auto', 'org/model', '--plan-only']\n"
                    "import heathen.main\n"
                )
                result = subprocess.run(
                    [sys.executable, "-B", "-c", script],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                self.assertEqual(
                    result.returncode,
                    expected_code,
                    f"stderr={result.stderr!r} stdout={result.stdout!r}",
                )

    def test_cli_help_lists_auto_and_skips_ml_imports(self) -> None:
        src_dir = str(Path(__file__).resolve().parents[1] / "src")
        env = {**os.environ, "PYTHONPATH": src_dir, "PYTHONDONTWRITEBYTECODE": "1"}
        script = (
            "import sys\n"
            "sys.argv = ['heathen', '--help']\n"
            "try:\n"
            "    import heathen.main\n"
            "except SystemExit as exc:\n"
            "    assert 'torch' not in sys.modules, 'torch imported on --help'\n"
            "    raise SystemExit(exc.code)\n"
        )
        result = subprocess.run(
            [sys.executable, "-B", "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("usage: heathen", result.stdout)
        self.assertIn("heathen auto", result.stdout)
        self.assertIn("heathen studio", result.stdout)
        self.assertIn("heathen serve", result.stdout)
        self.assertIn("heathen recipes", result.stdout)

    def test_dispatch_auto_does_not_mutate_sys_argv(self) -> None:
        from heathen.main import _dispatch_fast_subcommand

        fake_mod = SimpleNamespace(run_auto_cli=lambda argv: 0)
        original_argv = ["heathen", "studio", "--port", "8765"]
        with (
            patch.object(sys, "argv", list(original_argv)),
            patch.dict(sys.modules, {"heathen.auto": fake_mod}),
        ):
            with self.assertRaises(SystemExit) as ctx:
                _dispatch_fast_subcommand(["auto", "org/model", "--plan-only"])
            self.assertEqual(ctx.exception.code, 0)
            self.assertEqual(sys.argv, original_argv)

    def test_config_zerotax_toml_matches_v030_zero_tax_settings(self) -> None:
        import tomllib

        preset_path = Path(__file__).resolve().parents[1] / "config.zerotax.toml"
        parsed = tomllib.loads(preset_path.read_text(encoding="utf-8"))
        gated = parsed["modifier"]["GatedLoRA"]
        self.assertEqual(gated["gate_scorer"], "linear_probe")
        self.assertEqual(gated["calibration_mode"], "oof")
        self.assertTrue(gated["adaptive_layer_deadzone"])
        self.assertEqual(gated["repulsion_mode"], "softplus")
        self.assertEqual(gated["threshold_max"], 0.60)
        self.assertTrue(parsed["scorer"]["SequenceKLDivergence"]["track_exact_match"])


if __name__ == "__main__":
    unittest.main()
