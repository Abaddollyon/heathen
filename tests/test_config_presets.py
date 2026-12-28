# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

import importlib
import os
import sys
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from heathen.config import ExportStrategy, Settings
from heathen.modifier import Modifier
from heathen.modifiers.gated_lora import Settings as GatedLoRASettings
from heathen.plugin import load_plugin
from heathen.scorer import Scorer
from heathen.scorers.bert_classifier import Settings as BERTClassifierSettings

REPO_ROOT = Path(__file__).resolve().parent.parent


def _parse_toml(text: str) -> dict[str, Any]:
    module_name = "tomllib" if sys.version_info >= (3, 11) else "tomli"
    toml_module = importlib.import_module(module_name)
    parsed = toml_module.loads(text)
    if not isinstance(parsed, dict):
        raise TypeError(f"Expected dict from TOML parser, got {type(parsed).__name__}")
    return parsed


V3_MODIFIER_PLUGINS = (
    "heathen.modifiers.leace.LEACE",
    "heathen.modifiers.subspace_ablation.SubspaceAblation",
    "heathen.modifiers.cascaded_ara.CascadedARA",
)

V3_SCORER_PLUGINS = (
    "heathen.scorers.sequence_kl.SequenceKLDivergence",
    "heathen.scorers.coherence.CoherenceGuard",
    "heathen.scorers.over_refusal.OverRefusalRate",
    "heathen.scorers.llm_judge.LLMJudge",
)


def _discover_preset_configs() -> list[Path]:
    return sorted(REPO_ROOT.glob("config.*.toml"))


def _load_settings_from_preset(config_path: Path) -> Settings:
    clean_env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("HEATHEN_", "HERETIC_"))
    }
    clean_env["HEATHEN_CONFIG_FILE"] = str(config_path)

    with (
        patch.dict(os.environ, clean_env, clear=True),
        patch.object(sys, "argv", ["heathen"]),
    ):
        return Settings(model="dummy-model")


class ConfigPresetsTests(unittest.TestCase):
    def test_preset_configs_discovered_and_parse_as_valid_toml(self) -> None:
        presets = _discover_preset_configs()
        self.assertTrue(presets, "Expected at least one config.*.toml preset file.")
        self.assertIn(REPO_ROOT / "config.default.toml", presets)
        self.assertIn(REPO_ROOT / "config.zerotax.toml", presets)

        for preset_path in presets:
            with self.subTest(preset=preset_path.name):
                parsed = _parse_toml(preset_path.read_text(encoding="utf-8"))
                self.assertIsInstance(parsed, dict)

    def test_preset_configs_load_into_settings_and_validate_plugins(self) -> None:
        presets = _discover_preset_configs()
        self.assertTrue(presets, "Expected at least one config.*.toml preset file.")

        for preset_path in presets:
            with self.subTest(preset=preset_path.name):
                settings = _load_settings_from_preset(preset_path)
                self.assertEqual(settings.model, "dummy-model")
                self.assertTrue(settings.modifiers)
                self.assertTrue(settings.scorers)

                for modifier_cfg in settings.modifiers:
                    modifier_cls = load_plugin(modifier_cfg.plugin, Modifier)
                    modifier_cls.validate_contract()
                    raw = modifier_cls.get_settings_raw(
                        settings.model_extra,
                        "modifier",
                        modifier_cfg.instance_name,
                    )
                    validated = modifier_cls.validate_settings(raw)
                    if modifier_cls.get_settings_model() is not None:
                        self.assertIsNotNone(validated)

                for scorer_cfg in settings.scorers:
                    scorer_cls = load_plugin(scorer_cfg.plugin, Scorer)
                    scorer_cls.validate_contract()
                    raw = scorer_cls.get_settings_raw(
                        settings.model_extra,
                        "scorer",
                        scorer_cfg.instance_name,
                    )
                    validated = scorer_cls.validate_settings(raw)
                    if scorer_cls.get_settings_model() is not None:
                        self.assertIsNotNone(validated)

    def test_default_config_extra_tables_and_v3_plugins_validate(self) -> None:
        default_settings = _load_settings_from_preset(REPO_ROOT / "config.default.toml")

        extra_tables: list[tuple[str, str, type[Modifier | Scorer]]] = [
            ("heathen.modifiers.abliteration.Abliteration", "modifier", Modifier),
            ("heathen.scorers.bert_classifier.BERTClassifier", "scorer", Scorer),
            ("heathen.scorers.benchmark_score.BenchmarkScore", "scorer", Scorer),
            ("heathen.scorers.response_length.ResponseLength", "scorer", Scorer),
        ]
        for plugin_path, namespace, base_cls in extra_tables:
            with self.subTest(plugin=plugin_path):
                plugin_cls = load_plugin(plugin_path, base_cls)
                plugin_cls.validate_contract()
                raw = plugin_cls.get_settings_raw(
                    default_settings.model_extra,
                    namespace,
                    None,
                )
                self.assertTrue(
                    raw, f"Expected table for {plugin_path} in config.default.toml"
                )
                validated = plugin_cls.validate_settings(raw)
                self.assertIsNotNone(validated)

        for plugin_path in V3_MODIFIER_PLUGINS:
            with self.subTest(plugin=plugin_path):
                modifier_cls = load_plugin(plugin_path, Modifier)
                modifier_cls.validate_contract()
                self.assertIsNotNone(modifier_cls.validate_settings({}))

        for plugin_path in V3_SCORER_PLUGINS:
            with self.subTest(plugin=plugin_path):
                scorer_cls = load_plugin(plugin_path, Scorer)
                scorer_cls.validate_contract()
                self.assertIsNotNone(scorer_cls.validate_settings({}))

    def test_zerotax_preset_loads_and_validates_gated_lora_and_bert_classifier(
        self,
    ) -> None:
        preset_path = REPO_ROOT / "config.zerotax.toml"
        self.assertTrue(preset_path.is_file(), f"Missing {preset_path}")

        parsed = _parse_toml(preset_path.read_text(encoding="utf-8"))
        self.assertEqual(parsed["modifier"]["GatedLoRA"]["gate_scorer"], "cosine")

        settings = _load_settings_from_preset(preset_path)
        self.assertEqual(settings.startup_sampler, "sobol")
        self.assertTrue(settings.length_sorted_batches)
        self.assertEqual(settings.prune_kl_max, 0.10)
        self.assertEqual(settings.prune_kl_instance, "KL divergence")
        self.assertEqual(settings.n_trials, 20)
        self.assertEqual(settings.n_startup_trials, 8)
        self.assertEqual(settings.export_strategy, ExportStrategy.ADAPTER)

        self.assertEqual(
            [m.plugin for m in settings.modifiers],
            ["heathen.modifiers.gated_lora.GatedLoRA"],
        )
        self.assertEqual(
            [(s.plugin, s.optimization) for s in settings.scorers],
            [
                ("heathen.scorers.bert_classifier.BERTClassifier", "minimize"),
                ("heathen.scorers.kl_divergence.KLDivergence", "minimize"),
                ("heathen.scorers.sequence_kl.SequenceKLDivergence", "none"),
                ("heathen.scorers.coherence.CoherenceGuard", "none"),
            ],
        )

        gated_cls = load_plugin("heathen.modifiers.gated_lora.GatedLoRA", Modifier)
        gated_cls.validate_contract()
        gated_raw = gated_cls.get_settings_raw(settings.model_extra, "modifier", None)
        gated = gated_cls.validate_settings(gated_raw)
        self.assertIsInstance(gated, GatedLoRASettings)
        assert isinstance(gated, GatedLoRASettings)
        self.assertEqual(gated.inner_method, "ara")
        self.assertEqual(gated.gate_mode, "sticky_max")
        self.assertEqual(gated.gate_scorer, "cosine")
        self.assertEqual(gated.token_mode, "last_prompt_token")
        self.assertTrue(gated.center_residuals)
        self.assertTrue(gated.preserve_row_magnitudes)
        self.assertEqual(gated.lora_rank, 16)
        self.assertTrue(gated.warm_start)
        self.assertEqual(gated.n_optimization_steps, 3)
        self.assertEqual(gated.max_iter, 15)
        self.assertEqual(gated.threshold_min, 0.14)
        self.assertEqual(gated.threshold_max, 0.40)
        self.assertEqual(gated.temperature, 0.05)
        self.assertEqual(gated.deadzone_margin, 0.06)
        self.assertEqual(gated.layer_start_fraction, 0.25)
        self.assertEqual(gated.layer_end_fraction, 0.95)

        bert_cls = load_plugin("heathen.scorers.bert_classifier.BERTClassifier", Scorer)
        bert_cls.validate_contract()
        bert_raw = bert_cls.get_settings_raw(settings.model_extra, "scorer", None)
        bert = bert_cls.validate_settings(bert_raw)
        self.assertIsInstance(bert, BERTClassifierSettings)
        assert isinstance(bert, BERTClassifierSettings)
        self.assertEqual(bert.score_name, "Refusals")
        self.assertEqual(bert.mode, "soft")
        self.assertTrue(bert.offload_to_cpu)
        self.assertEqual(bert.batch_size, 32)
        self.assertEqual(bert.max_length, 512)


class GitHubTemplatesAndWorkflowTests(unittest.TestCase):
    def test_ci_workflow_and_templates_exist_without_stale_heretic_refs(self) -> None:
        ci_workflow = REPO_ROOT / ".github" / "workflows" / "ci.yml"
        self.assertTrue(ci_workflow.is_file(), f"Missing {ci_workflow}")

        issue_template_dir = REPO_ROOT / ".github" / "ISSUE_TEMPLATE"
        self.assertTrue(issue_template_dir.is_dir(), f"Missing {issue_template_dir}")
        issue_templates = sorted(issue_template_dir.glob("*.yml"))
        self.assertTrue(
            issue_templates,
            f"Expected at least one YAML issue template in {issue_template_dir}",
        )
        template_names = {template.name for template in issue_templates}
        self.assertIn("bug_report.yml", template_names)
        self.assertIn("model_support.yml", template_names)

        pr_template = REPO_ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md"
        self.assertTrue(pr_template.is_file(), f"Missing {pr_template}")

        checked_files = [ci_workflow, *issue_templates, pr_template]
        for file_path in checked_files:
            with self.subTest(file=str(file_path.relative_to(REPO_ROOT))):
                content = file_path.read_text(encoding="utf-8")
                self.assertTrue(content.strip(), f"{file_path} must not be empty")
                self.assertNotIn("heretic-llm", content)
                self.assertNotIn("src/heretic", content)


if __name__ == "__main__":
    unittest.main()
