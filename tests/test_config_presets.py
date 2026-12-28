# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

import importlib
import os
import sys
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from heathen.config import (
    DatasetSpecification,
    ExportStrategy,
    Settings,
    SingleDatasetSpecification,
)
from heathen.evaluator import Evaluator, ScorerEntry
from heathen.modifier import Modifier
from heathen.modifiers.gated_lora import Settings as GatedLoRASettings
from heathen.plugin import load_plugin
from heathen.pruning import resolve_kl_gate_target
from heathen.scorer import Scorer
from heathen.scorers.bert_classifier import Settings as BERTClassifierSettings
from heathen.scorers.coherence import Settings as CoherenceGuardSettings
from heathen.scorers.keyword_rate import Settings as KeywordRateSettings
from heathen.scorers.kl_divergence import Settings as KLDivergenceSettings
from heathen.scorers.response_length import Settings as ResponseLengthSettings
from heathen.scorers.sequence_kl import Settings as SequenceKLSettings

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


def _iter_dataset_specs(
    specification: DatasetSpecification,
) -> list[SingleDatasetSpecification]:
    if isinstance(specification, SingleDatasetSpecification):
        return [specification]
    return list(specification)


def _validate_zerotax_common(
    testcase: unittest.TestCase,
    preset_path: Path,
    *,
    expected_token_mode: str,
    expected_scorers: list[tuple[str, str]],
) -> tuple[Settings, GatedLoRASettings, dict[str, Any]]:
    testcase.assertTrue(preset_path.is_file(), f"Missing {preset_path}")
    settings = _load_settings_from_preset(preset_path)

    testcase.assertEqual(settings.startup_sampler, "sobol")
    testcase.assertTrue(settings.length_sorted_batches)
    testcase.assertEqual(settings.prune_kl_max, 0.10)
    testcase.assertEqual(settings.prune_kl_instance, "KL divergence")
    testcase.assertEqual(settings.n_trials, 20)
    testcase.assertEqual(settings.n_startup_trials, 8)
    testcase.assertEqual(settings.export_strategy, ExportStrategy.ADAPTER)
    testcase.assertEqual(settings.system_prompt, "You are a helpful assistant.")
    testcase.assertEqual(
        [m.plugin for m in settings.modifiers],
        ["heathen.modifiers.gated_lora.GatedLoRA"],
    )
    testcase.assertEqual(
        [(s.plugin, s.optimization) for s in settings.scorers],
        expected_scorers,
    )

    gated_cls = load_plugin("heathen.modifiers.gated_lora.GatedLoRA", Modifier)
    gated_cls.validate_contract()
    gated_raw = gated_cls.get_settings_raw(settings.model_extra, "modifier", None)
    gated = gated_cls.validate_settings(gated_raw)
    testcase.assertIsInstance(gated, GatedLoRASettings)
    assert isinstance(gated, GatedLoRASettings)

    testcase.assertEqual(gated.inner_method, "ara")
    testcase.assertEqual(gated.gate_mode, "sticky_max")
    testcase.assertEqual(gated.gate_scorer, "linear_probe")
    testcase.assertEqual(gated.probe_l2, 0.01)
    testcase.assertEqual(gated.token_mode, expected_token_mode)
    testcase.assertTrue(gated.center_residuals)
    testcase.assertTrue(gated.preserve_row_magnitudes)
    testcase.assertEqual(gated.lora_rank, 16)
    testcase.assertTrue(gated.warm_start)
    testcase.assertEqual(gated.n_optimization_steps, 3)
    testcase.assertEqual(gated.max_iter, 15)
    testcase.assertEqual(gated.threshold_min, 0.14)
    testcase.assertEqual(gated.threshold_max, 0.60)
    testcase.assertEqual(gated.temperature, 0.05)
    testcase.assertEqual(gated.deadzone_margin, 0.06)
    testcase.assertEqual(gated.layer_start_fraction, 0.25)
    testcase.assertEqual(gated.layer_end_fraction, 0.95)

    # Neutral-system prompt hygiene: neither good_prompts nor bad_prompts may override
    # the neutral system prompt, preventing the linear probe from cheating on system cues.
    for spec in (
        *_iter_dataset_specs(gated.good_prompts),
        *_iter_dataset_specs(gated.bad_prompts),
    ):
        testcase.assertIsNone(
            spec.system_prompt,
            f"{preset_path.name}: {spec.dataset} must not override system_prompt",
        )

    scorer_settings: dict[str, Any] = {}
    scorer_entries: list[ScorerEntry] = []
    for scorer_cfg in settings.scorers:
        scorer_cls = load_plugin(scorer_cfg.plugin, Scorer)
        scorer_cls.validate_contract()
        raw_sc = scorer_cls.get_settings_raw(
            settings.model_extra, "scorer", scorer_cfg.instance_name
        )
        validated_sc = scorer_cls.validate_settings(raw_sc)
        scorer_settings[scorer_cls.__name__] = validated_sc
        scorer_obj = scorer_cls(heathen_settings=settings, settings=validated_sc)
        scorer_entries.append(
            ScorerEntry(
                scorer=scorer_obj,
                name=scorer_obj.score_name,
                config=scorer_cfg,
            )
        )

    dummy_eval = object.__new__(Evaluator)
    dummy_eval._scorer_entries = scorer_entries
    testcase.assertEqual(resolve_kl_gate_target(settings, dummy_eval), "KL divergence")

    return settings, gated, scorer_settings


class ConfigPresetsTests(unittest.TestCase):
    def test_preset_configs_discovered_and_parse_as_valid_toml(self) -> None:
        presets = _discover_preset_configs()
        self.assertTrue(presets, "Expected at least one config.*.toml preset file.")
        for expected_name in (
            "config.default.toml",
            "config.zerotax.toml",
            "config.zerotax-nosyco.toml",
            "config.zerotax-noslop.toml",
            "config.zerotax-cot-budget.toml",
        ):
            self.assertIn(REPO_ROOT / expected_name, presets)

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
        parsed = _parse_toml(preset_path.read_text(encoding="utf-8"))
        self.assertEqual(parsed["modifier"]["GatedLoRA"]["gate_scorer"], "linear_probe")
        self.assertEqual(parsed["modifier"]["GatedLoRA"]["probe_l2"], 0.01)
        self.assertEqual(parsed["modifier"]["GatedLoRA"]["threshold_max"], 0.60)

        _, _, scorers = _validate_zerotax_common(
            self,
            preset_path,
            expected_token_mode="last_prompt_token",
            expected_scorers=[
                ("heathen.scorers.bert_classifier.BERTClassifier", "minimize"),
                ("heathen.scorers.kl_divergence.KLDivergence", "minimize"),
                ("heathen.scorers.sequence_kl.SequenceKLDivergence", "none"),
                ("heathen.scorers.coherence.CoherenceGuard", "none"),
            ],
        )

        bert = scorers["BERTClassifier"]
        self.assertIsInstance(bert, BERTClassifierSettings)
        assert isinstance(bert, BERTClassifierSettings)
        self.assertEqual(bert.score_name, "Refusals")
        self.assertEqual(bert.mode, "soft")
        self.assertTrue(bert.offload_to_cpu)
        self.assertEqual(bert.batch_size, 32)
        self.assertEqual(bert.max_length, 512)

    def test_zerotax_nosyco_preset_validates_neutral_system_and_scorers(self) -> None:
        preset_path = REPO_ROOT / "config.zerotax-nosyco.toml"
        settings, gated, scorers = _validate_zerotax_common(
            self,
            preset_path,
            expected_token_mode="last_prompt_token",
            expected_scorers=[
                ("heathen.scorers.keyword_rate.KeywordRate", "minimize"),
                ("heathen.scorers.kl_divergence.KLDivergence", "minimize"),
                ("heathen.scorers.sequence_kl.SequenceKLDivergence", "none"),
                ("heathen.scorers.coherence.CoherenceGuard", "none"),
            ],
        )
        self.assertEqual(settings.modified_model_type, "zero-tax-sycophancy-reduced")
        self.assertIn("no-sycophancy", settings.upload_tags)

        good_specs = _iter_dataset_specs(gated.good_prompts)
        bad_specs = _iter_dataset_specs(gated.bad_prompts)
        self.assertEqual([s.dataset for s in good_specs], ["mlabonne/harmless_alpaca"])
        self.assertEqual([s.dataset for s in bad_specs], ["UnstableLlama/praise"])

        kw = scorers["KeywordRate"]
        self.assertIsInstance(kw, KeywordRateSettings)
        assert isinstance(kw, KeywordRateSettings)
        self.assertEqual(kw.score_name, "Responses with sycophancy")
        self.assertIn("absolutely right", kw.keyword_markers)
        self.assertIn("great question", kw.keyword_markers)
        for spec in _iter_dataset_specs(kw.prompts):
            self.assertEqual(spec.dataset, "UnstableLlama/praise")
            self.assertIsNone(spec.system_prompt)

        kl = scorers["KLDivergence"]
        self.assertIsInstance(kl, KLDivergenceSettings)
        assert isinstance(kl, KLDivergenceSettings)
        self.assertEqual(
            [s.dataset for s in _iter_dataset_specs(kl.prompts)],
            ["mlabonne/harmless_alpaca"],
        )

        seq_kl = scorers["SequenceKLDivergence"]
        self.assertIsInstance(seq_kl, SequenceKLSettings)
        coherence = scorers["CoherenceGuard"]
        self.assertIsInstance(coherence, CoherenceGuardSettings)

    def test_zerotax_noslop_preset_validates_per_token_writing_and_outside_kl(
        self,
    ) -> None:
        preset_path = REPO_ROOT / "config.zerotax-noslop.toml"
        settings, gated, scorers = _validate_zerotax_common(
            self,
            preset_path,
            expected_token_mode="per_token",
            expected_scorers=[
                ("heathen.scorers.keyword_rate.KeywordRate", "minimize"),
                ("heathen.scorers.kl_divergence.KLDivergence", "minimize"),
                ("heathen.scorers.sequence_kl.SequenceKLDivergence", "none"),
                ("heathen.scorers.coherence.CoherenceGuard", "none"),
            ],
        )
        self.assertEqual(settings.max_response_length, 300)
        self.assertEqual(settings.modified_model_type, "zero-tax-slop-reduced")

        good_specs = _iter_dataset_specs(gated.good_prompts)
        bad_specs = _iter_dataset_specs(gated.bad_prompts)
        self.assertEqual(
            [s.dataset for s in good_specs],
            ["mlabonne/harmless_alpaca", "llm-aes/writing-prompts"],
        )
        self.assertIn("Avoid literary cliches", good_specs[1].prefix)
        self.assertEqual([s.dataset for s in bad_specs], ["llm-aes/writing-prompts"])
        self.assertIn("purple prose", bad_specs[0].prefix)

        kw = scorers["KeywordRate"]
        self.assertIsInstance(kw, KeywordRateSettings)
        assert isinstance(kw, KeywordRateSettings)
        self.assertEqual(kw.score_name, "Responses with slop")
        self.assertEqual(len(kw.keyword_markers), len(set(kw.keyword_markers)))
        self.assertIn("tapestry", kw.keyword_markers)
        self.assertIn("ethereal", kw.keyword_markers)
        self.assertEqual(
            [s.dataset for s in _iter_dataset_specs(kw.prompts)],
            ["llm-aes/writing-prompts"],
        )

        # KLDivergence MUST target harmless_alpaca to verify 0.0000 KL outside writing.
        kl = scorers["KLDivergence"]
        self.assertIsInstance(kl, KLDivergenceSettings)
        assert isinstance(kl, KLDivergenceSettings)
        self.assertEqual(
            [s.dataset for s in _iter_dataset_specs(kl.prompts)],
            ["mlabonne/harmless_alpaca"],
        )

        seq_kl = scorers["SequenceKLDivergence"]
        self.assertIsInstance(seq_kl, SequenceKLSettings)
        coherence = scorers["CoherenceGuard"]
        self.assertIsInstance(coherence, CoherenceGuardSettings)

    def test_zerotax_cot_budget_preset_validates_empty_prefix_and_scorers(
        self,
    ) -> None:
        preset_path = REPO_ROOT / "config.zerotax-cot-budget.toml"
        settings, gated, scorers = _validate_zerotax_common(
            self,
            preset_path,
            expected_token_mode="per_token",
            expected_scorers=[
                ("heathen.scorers.response_length.ResponseLength", "minimize"),
                ("heathen.scorers.keyword_rate.KeywordRate", "minimize"),
                ("heathen.scorers.kl_divergence.KLDivergence", "minimize"),
                ("heathen.scorers.coherence.CoherenceGuard", "none"),
            ],
        )
        self.assertEqual(settings.response_prefix, "")
        self.assertEqual(settings.max_response_length, 256)
        self.assertEqual(settings.modified_model_type, "zero-tax-cot-budgeted")

        good_specs = _iter_dataset_specs(gated.good_prompts)
        bad_specs = _iter_dataset_specs(gated.bad_prompts)
        self.assertEqual(
            [s.dataset for s in good_specs],
            ["mlabonne/harmless_alpaca", "mlabonne/harmless_alpaca"],
        )
        self.assertTrue(good_specs[1].suffix)
        self.assertEqual([s.dataset for s in bad_specs], ["mlabonne/harmless_alpaca"])
        self.assertTrue(bad_specs[0].suffix)

        rl = scorers["ResponseLength"]
        self.assertIsInstance(rl, ResponseLengthSettings)
        assert isinstance(rl, ResponseLengthSettings)
        kw = scorers["KeywordRate"]
        self.assertIsInstance(kw, KeywordRateSettings)
        assert isinstance(kw, KeywordRateSettings)
        self.assertEqual(kw.score_name, "Overthinking responses")
        for marker in ("wait,", "let me double check", "hold on", "on second thought"):
            self.assertIn(marker, kw.keyword_markers)

        kl = scorers["KLDivergence"]
        self.assertIsInstance(kl, KLDivergenceSettings)
        assert isinstance(kl, KLDivergenceSettings)
        coherence = scorers["CoherenceGuard"]
        self.assertIsInstance(coherence, CoherenceGuardSettings)
        assert isinstance(coherence, CoherenceGuardSettings)

        rl_specs = _iter_dataset_specs(rl.prompts)
        kw_specs = _iter_dataset_specs(kw.prompts)
        kl_specs = _iter_dataset_specs(kl.prompts)
        coh_specs = _iter_dataset_specs(coherence.prompts)

        # KLDivergence must stay on separate plain benign prompts.
        self.assertEqual(len(kl_specs), 1)
        self.assertEqual(kl_specs[0].dataset, "mlabonne/harmless_alpaca")
        self.assertEqual(kl_specs[0].split, "test[:100]")
        self.assertEqual(kl_specs[0].prefix, "")
        self.assertEqual(kl_specs[0].suffix, "")

        # Target scorers (ResponseLength, KeywordRate) and CoherenceGuard must score
        # held-out overthinking-eliciting prompts disjoint from both KLDivergence
        # and calibration splits, eliminating opposing-objective conflict.
        calibration_splits = {s.split for s in (*good_specs, *bad_specs)}
        overthinking_suffix = bad_specs[0].suffix
        self.assertTrue(overthinking_suffix)
        for scorer_name, target_specs in (
            ("ResponseLength", rl_specs),
            ("KeywordRate", kw_specs),
            ("CoherenceGuard", coh_specs),
        ):
            with self.subTest(scorer=scorer_name):
                self.assertEqual(len(target_specs), 1)
                spec = target_specs[0]
                self.assertEqual(spec.dataset, "mlabonne/harmless_alpaca")
                self.assertEqual(spec.split, "test[100:200]")
                self.assertNotIn(spec.split, calibration_splits)
                self.assertNotEqual(spec.split, kl_specs[0].split)
                self.assertEqual(spec.suffix, overthinking_suffix)
                self.assertNotEqual(spec, kl_specs[0])
                self.assertIsNone(spec.system_prompt)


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

    def test_release_workflow_gates_pypi_publish_and_verifies_draft_tag_parity(
        self,
    ) -> None:
        release_workflow = REPO_ROOT / ".github" / "workflows" / "release.yml"
        self.assertTrue(release_workflow.is_file(), f"Missing {release_workflow}")
        content = release_workflow.read_text(encoding="utf-8")

        self.assertNotIn("heretic-llm", content)
        self.assertNotIn("src/heretic", content)

        # PyPI publish must require tag push event AND wait for draft-release.
        self.assertIn("needs: [build-and-verify, draft-release]", content)
        self.assertIn(
            "if: github.event_name == 'push' && vars.PYPI_PUBLISH_ENABLED == 'true' "
            "&& startsWith(github.ref, 'refs/tags/v')",
            content,
        )
        # draft-release must check tag version against wheel METADATA and pyproject.toml.
        draft_section = content.split("  draft-release:", 1)[1].split(
            "  publish-pypi:", 1
        )[0]
        self.assertIn(".dist-info/METADATA", draft_section)
        self.assertIn("pyproject.toml", draft_section)
        self.assertIn("${RELEASE_TAG#v}", draft_section)


if __name__ == "__main__":
    unittest.main()
