# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from heathen.config import ModifierConfig, ScorerConfig, Settings


class ScorerConfigTests(unittest.TestCase):
    def test_accepts_slug_like_instance_name(self) -> None:
        config = ScorerConfig(
            plugin="heathen.scorers.keyword_rate.KeywordRate",
            optimization="minimize",
            instance_name="small-1",
        )

        self.assertEqual(config.instance_name, "small-1")

    def test_rejects_empty_instance_name(self) -> None:
        with self.assertRaises(ValidationError):
            ScorerConfig(
                plugin="heathen.scorers.keyword_rate.KeywordRate",
                optimization="minimize",
                instance_name=" \t",
            )

    def test_rejects_whitespace_in_instance_name(self) -> None:
        for instance_name in ["small name", "small\tname", "small\nname"]:
            with self.subTest(instance_name=instance_name):
                with self.assertRaisesRegex(
                    ValidationError, "whitespace is not allowed"
                ):
                    ScorerConfig(
                        plugin="heathen.scorers.keyword_rate.KeywordRate",
                        optimization="minimize",
                        instance_name=instance_name,
                    )

    def test_rejects_dot_in_instance_name(self) -> None:
        with self.assertRaisesRegex(ValidationError, "'\\.' is not allowed"):
            ScorerConfig(
                plugin="heathen.scorers.keyword_rate.KeywordRate",
                optimization="minimize",
                instance_name="small.name",
            )

    def test_modifier_config_shares_instance_name_validation_and_keeps_descriptions(
        self,
    ) -> None:
        config = ModifierConfig(
            plugin="heathen.modifiers.ara.ARA",
            instance_name="pass-1",
        )
        self.assertEqual(config.instance_name, "pass-1")

        with self.assertRaises(ValidationError):
            ModifierConfig(plugin="heathen.modifiers.ara.ARA", instance_name="   ")
        with self.assertRaisesRegex(ValidationError, "whitespace is not allowed"):
            ModifierConfig(plugin="heathen.modifiers.ara.ARA", instance_name="a b")
        with self.assertRaisesRegex(ValidationError, "'\\.' is not allowed"):
            ModifierConfig(plugin="heathen.modifiers.ara.ARA", instance_name="a.b")

        self.assertIn(
            "[scorer.<ClassName>_<instance_name>]",
            ScorerConfig.model_fields["instance_name"].description or "",
        )
        self.assertIn(
            "[modifier.<ClassName>_<instance_name>]",
            ModifierConfig.model_fields["instance_name"].description or "",
        )


class ModelValidateInitOnlyTests(unittest.TestCase):
    def validate(
        self, values: dict, config_toml: str, argv: tuple[str, ...] = ("heathen",)
    ) -> Settings:
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "config.toml").write_text(config_toml)
            previous_directory = os.getcwd()
            os.chdir(directory)
            try:
                with patch.object(sys, "argv", list(argv)):
                    return Settings.model_validate_init_only(
                        values, Settings(model="current")
                    )
            finally:
                os.chdir(previous_directory)

    def test_keeps_plugin_tables_from_values(self) -> None:
        settings = self.validate(
            {
                "model": "model",
                "modifier": {"Abliteration": {"row_normalization": "pre"}},
            },
            'save_directory = "toml"\n'
            "[modifier.Abliteration]\nwinsorization_quantile = 0.5\n",
            ("heathen", "--save-directory", "current"),
        )

        self.assertEqual(
            settings.model_extra,
            {"modifier": {"Abliteration": {"row_normalization": "pre"}}},
        )
        # Settings with exclude=True come from the current settings.
        self.assertEqual(settings.save_directory, "current")

    def test_drops_plugin_tables_missing_from_values(self) -> None:
        settings = self.validate(
            {"model": "model"},
            "[modifier.Abliteration]\nwinsorization_quantile = 0.5\n",
        )

        self.assertEqual(settings.model_extra, {})

    def test_other_sources_do_not_override_values(self) -> None:
        values = {
            "model": "model",
            "n_trials": 50,
            "max_response_length": 60,
            "n_startup_trials": 20,
        }

        with patch.dict(os.environ, {"HEATHEN_MAX_RESPONSE_LENGTH": "9"}):
            settings = self.validate(
                values,
                "n_trials = 7\n",
                ("heathen", "--n-startup-trials", "3"),
            )

        for name, value in values.items():
            self.assertEqual(getattr(settings, name), value)

    def test_settings_missing_from_values_get_defaults(self) -> None:
        with patch.dict(os.environ, {"HEATHEN_MAX_RESPONSE_LENGTH": "9"}):
            settings = self.validate(
                {"model": "model"},
                "n_trials = 7\n",
                ("heathen", "--n-startup-trials", "3"),
            )

        for name in ["n_trials", "max_response_length", "n_startup_trials"]:
            self.assertEqual(
                getattr(settings, name), Settings.model_fields[name].default
            )

    def test_keeps_top_level_tables_from_values(self) -> None:
        settings = self.validate(
            {"model": "model", "max_memory": {"0": "20GiB"}},
            'max_memory = { "1" = "8GiB" }\n',
        )

        self.assertEqual(settings.max_memory, {"0": "20GiB"})


class ConfigFileSelectionTests(unittest.TestCase):
    def settings(
        self, config_files: dict[str, str], heretic_config: str | None = None
    ) -> Settings:
        with tempfile.TemporaryDirectory() as directory:
            for name, content in config_files.items():
                Path(directory, name).write_text(content)

            environment = {
                key: value
                for key, value in os.environ.items()
                if not key.startswith("HEATHEN_")
            }
            if heretic_config is not None:
                environment["HEATHEN_CONFIG_FILE"] = heretic_config

            previous_directory = os.getcwd()
            os.chdir(directory)
            try:
                with (
                    patch.dict(os.environ, environment, clear=True),
                    patch("sys.argv", ["heathen"]),
                ):
                    return Settings(model="dummy")
            finally:
                os.chdir(previous_directory)

    def test_environment_variable_selects_file(self) -> None:
        settings = self.settings({"custom.toml": "n_trials = 42\n"}, "custom.toml")

        self.assertEqual(settings.n_trials, 42)

    def test_default_config_toml_still_loaded(self) -> None:
        settings = self.settings({"config.toml": "n_trials = 42\n"})

        self.assertEqual(settings.n_trials, 42)

    def test_missing_default_config_file_is_silent(self) -> None:
        settings = self.settings({})

        self.assertEqual(settings.n_trials, Settings.model_fields["n_trials"].default)

    def test_missing_configured_file_aborts(self) -> None:
        with self.assertRaisesRegex(SystemExit, "does not exist"):
            self.settings({}, "missing.toml")

    def test_configured_default_file_missing_aborts(self) -> None:
        # Unlike a missing implicit default, this counts as a configuration error.
        with self.assertRaisesRegex(SystemExit, "does not exist"):
            self.settings({}, "config.toml")

    def test_legacy_heretic_config_file_env_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "legacy.toml").write_text("n_trials = 37\n")
            environment = {
                key: value
                for key, value in os.environ.items()
                if not key.startswith(("HEATHEN_", "HERETIC_"))
            }
            environment["HERETIC_CONFIG_FILE"] = "legacy.toml"
            previous_directory = os.getcwd()
            os.chdir(directory)
            try:
                with (
                    patch.dict(os.environ, environment, clear=True),
                    patch("sys.argv", ["heathen"]),
                ):
                    settings = Settings(model="dummy")
            finally:
                os.chdir(previous_directory)
            self.assertEqual(settings.n_trials, 37)

    def test_heathen_config_file_takes_precedence_over_heretic_config_file(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "new.toml").write_text("n_trials = 51\n")
            Path(directory, "legacy.toml").write_text("n_trials = 37\n")
            environment = {
                key: value
                for key, value in os.environ.items()
                if not key.startswith(("HEATHEN_", "HERETIC_"))
            }
            environment["HEATHEN_CONFIG_FILE"] = "new.toml"
            environment["HERETIC_CONFIG_FILE"] = "legacy.toml"
            previous_directory = os.getcwd()
            os.chdir(directory)
            try:
                with (
                    patch.dict(os.environ, environment, clear=True),
                    patch("sys.argv", ["heathen"]),
                ):
                    settings = Settings(model="dummy")
            finally:
                os.chdir(previous_directory)
            self.assertEqual(settings.n_trials, 51)


class SettingsUploadTagsTests(unittest.TestCase):
    def test_default_upload_tags(self) -> None:
        with patch("sys.argv", ["heathen"]):
            settings = Settings(model="dummy")
            self.assertEqual(
                settings.upload_tags,
                ["uncensored", "decensored", "abliterated"],
            )

    def test_custom_upload_tags_override(self) -> None:
        with patch("sys.argv", ["heathen"]):
            settings = Settings(model="dummy", upload_tags=["custom-tag", "experiment"])
            self.assertEqual(settings.upload_tags, ["custom-tag", "experiment"])

    def test_empty_upload_tags(self) -> None:
        with patch("sys.argv", ["heathen"]):
            settings = Settings(model="dummy", upload_tags=[])
            self.assertEqual(settings.upload_tags, [])

    def test_upload_tags_from_cli(self) -> None:
        with patch("sys.argv", ["heathen", "--upload-tags", '["cli-tag", "test"]']):
            settings = Settings(model="dummy")
            self.assertEqual(settings.upload_tags, ["cli-tag", "test"])


if __name__ == "__main__":
    unittest.main()
