# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Tests for the lazy public API, built-in plugin contracts, and CLI export menu."""

from __future__ import annotations

import importlib
import inspect
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import torch
from pydantic import BaseModel

import heathen
import heathen.export
import heathen.modifiers
import heathen.scorers
from heathen import main as cli
from heathen.config import ExportStrategy, QuantizationMethod, Settings
from heathen.export import read_gguf_cvector
from heathen.model import Model
from heathen.modifier import Modifier
from heathen.scorer import Scorer

SOURCE_DIR = Path(heathen.__file__).resolve().parents[1]

HEATHEN_EXPORTS = {
    "HeathenSession": "heathen.session",
    "HereticSession": "heathen.session",
    "StudyResult": "heathen.session",
    "Settings": "heathen.config",
    "ExportStrategy": "heathen.config",
    "QuantizationMethod": "heathen.config",
    "CompositeModifier": "heathen.composite",
    "FisherProfile": "heathen.fisher",
    "FusedMoEAdapter": "heathen.moe_surgery",
    "FusedMoEHookManager": "heathen.moe_surgery",
    "SurgicalConfig": "heathen.surgical",
    "SurgicalPipeline": "heathen.surgical",
    "SurgicalPlan": "heathen.surgical",
    "SurgicalVerification": "heathen.surgical",
    "TraitCartridge": "heathen.cartridges",
    "discover_architecture": "heathen.arch",
    "discover_fused_moe_targets": "heathen.moe_surgery",
    "estimate_fisher_curvature": "heathen.fisher",
    "compute_layer_tomography": "heathen.tomography",
    "compose_cartridges": "heathen.cartridges",
    "harvest_onset_activations": "heathen.harvest",
    "collect_capability_basis": "heathen.nullspace",
    "orthogonalize_cartridges": "heathen.cartridges",
    "soup_edit_plans": "heathen.soup",
    "scale_edit_plan": "heathen.soup",
    "check_quantization_survival": "heathen.quant_check",
    "generate_html_report": "heathen.report",
}

MODIFIER_EXPORTS = {
    "Abliteration": "heathen.modifiers.abliteration",
    "ARA": "heathen.modifiers.ara",
    "CascadedARA": "heathen.modifiers.cascaded_ara",
    "GatedLoRA": "heathen.modifiers.gated_lora",
    "LEACE": "heathen.modifiers.leace",
    "SubspaceAblation": "heathen.modifiers.subspace_ablation",
}

SCORER_EXPORTS = {
    "BenchmarkScore": "heathen.scorers.benchmark_score",
    "BERTClassifier": "heathen.scorers.bert_classifier",
    "CoherenceGuard": "heathen.scorers.coherence",
    "KeywordRate": "heathen.scorers.keyword_rate",
    "KLDivergence": "heathen.scorers.kl_divergence",
    "LLMJudge": "heathen.scorers.llm_judge",
    "OverRefusalRate": "heathen.scorers.over_refusal",
    "ResponseLength": "heathen.scorers.response_length",
    "SequenceKLDivergence": "heathen.scorers.sequence_kl",
}


def _run_python(code: str) -> subprocess.CompletedProcess[str]:
    """Runs code in a fresh interpreter that imports Heathen from this source tree."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("HEATHEN_")}
    env["PYTHONPATH"] = os.pathsep.join(
        path for path in (str(SOURCE_DIR), env.get("PYTHONPATH")) if path
    )
    with tempfile.TemporaryDirectory() as directory:
        return subprocess.run(
            [sys.executable, "-B", "-c", code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=directory,
            env=env,
            timeout=300,
            check=False,
        )


class LazyImportTests(unittest.TestCase):
    def _loaded_after(self, statement: str) -> set[str]:
        result = _run_python(
            f"import json, sys\n{statement}\nprint(json.dumps(sorted(sys.modules)))"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return set(json.loads(result.stdout))

    def test_package_imports_are_lightweight(self) -> None:
        heavy = {"torch", "transformers", "optuna", "peft", "pydantic"}
        for statement in (
            "import heathen; assert heathen.__version__",
            "import heathen.modifiers",
            "import heathen.scorers",
        ):
            with self.subTest(statement=statement):
                self.assertEqual(self._loaded_after(statement) & heavy, set())

    def test_settings_do_not_load_ml_runtime(self) -> None:
        loaded = self._loaded_after("from heathen import Settings, ExportStrategy")
        self.assertEqual(loaded & {"torch", "transformers", "optuna"}, set())

    def test_version(self) -> None:
        self.assertRegex(heathen.__version__, r"^\d+\.\d+")

    def test_version_fallback_without_installed_distribution(self) -> None:
        result = _run_python(
            "import importlib.metadata as metadata\n"
            "def version(name): raise metadata.PackageNotFoundError(name)\n"
            "metadata.version = version\n"
            "import heathen\n"
            "print(heathen.__version__)"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "3.0.0.dev0")


class ExportedSymbolTests(unittest.TestCase):
    def _check(self, package: ModuleType, expected: dict[str, str]) -> None:
        for name, module_name in expected.items():
            with self.subTest(package=package.__name__, name=name):
                value = getattr(package, name)
                self.assertIs(
                    value, getattr(importlib.import_module(module_name), name)
                )
                self.assertTrue(inspect.isclass(value) or inspect.isfunction(value))
                self.assertIn(name, dir(package))

    def test_heathen(self) -> None:
        self.assertEqual(set(heathen.__all__), {*HEATHEN_EXPORTS, "__version__"})
        self._check(heathen, HEATHEN_EXPORTS)
        self.assertIs(heathen.HereticSession, heathen.HeathenSession)

    def test_modifiers(self) -> None:
        self.assertEqual(set(heathen.modifiers.__all__), set(MODIFIER_EXPORTS))
        self._check(heathen.modifiers, MODIFIER_EXPORTS)

    def test_scorers(self) -> None:
        self.assertEqual(set(heathen.scorers.__all__), set(SCORER_EXPORTS))
        self._check(heathen.scorers, SCORER_EXPORTS)

    def test_export(self) -> None:
        functions = {
            "export_dora_adapter",
            "export_peft_to_gguf_lora",
            "export_svd_refit_lora",
            "hf_module_to_gguf_tensor_name",
            "merge_safetensors_streaming",
            "normalize_gguf_architecture",
            "read_gguf_cvector",
            "read_gguf_lora",
            "register_exporter",
            "write_gguf_cvector",
            "write_gguf_lora",
        }
        classes = {
            "CVectorData",
            "CVectorManifest",
            "Exporter",
            "GGUFLoRAManifest",
            "MergeManifest",
            "SvdRefitReport",
            "SvdRefitTarget",
        }
        self.assertEqual(
            set(heathen.export.__all__), functions | classes | {"EXPORTERS"}
        )
        for name in functions:
            self.assertTrue(inspect.isfunction(getattr(heathen.export, name)), name)
        for name in classes:
            self.assertTrue(inspect.isclass(getattr(heathen.export, name)), name)
        self.assertIsInstance(heathen.export.EXPORTERS, dict)

    def test_unknown_attributes_raise(self) -> None:
        for package in (heathen, heathen.modifiers, heathen.scorers):
            with (
                self.subTest(package=package.__name__),
                self.assertRaisesRegex(AttributeError, "does_not_exist"),
            ):
                getattr(package, "does_not_exist")  # noqa: B009


class BuiltinPluginContractTests(unittest.TestCase):
    def _check(self, package: ModuleType, base_class: type[Any]) -> None:
        for name in package.__all__:
            with self.subTest(plugin=name):
                plugin = getattr(package, name)
                self.assertTrue(issubclass(plugin, base_class))
                self.assertFalse(inspect.isabstract(plugin))
                plugin.validate_contract()
                settings_model = plugin.get_settings_model()
                settings = plugin.validate_settings({})
                if settings_model is None:
                    self.assertIsNone(settings)
                else:
                    self.assertIsInstance(settings, BaseModel)
                    self.assertIsInstance(settings, settings_model)

    def test_modifiers(self) -> None:
        self._check(heathen.modifiers, Modifier)

    def test_scorers(self) -> None:
        self._check(heathen.scorers, Scorer)


class CliHelpTests(unittest.TestCase):
    def test_help(self) -> None:
        result = _run_python(
            "import sys\n"
            "sys.argv = ['heathen', '--help']\n"
            "from heathen.main import main\n"
            "main()"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("usage: heathen", result.stdout)
        self.assertNotIn("Traceback", result.stderr)


class ExportStrategyTests(unittest.TestCase):
    def _select(
        self,
        *,
        model_path: str = "org/model",
        row_scales: bool = False,
        modifier: Any = None,
        for_upload: bool = False,
    ) -> dict[ExportStrategy, Any]:
        """Opens the menu and returns the offered choices by strategy."""
        settings = SimpleNamespace(
            export_strategy=None,
            quantization=QuantizationMethod.NONE,
            model=model_path,
        )
        scales = {"layer": torch.ones(2)} if row_scales else {}
        model = SimpleNamespace(get_active_row_scales=lambda: scales)
        with patch.object(cli.questionary, "select") as select:
            select.return_value.ask.return_value = ExportStrategy.MERGE
            strategy = cli.obtain_export_strategy(
                cast(Settings, settings),
                cast(Model, model),
                modifier,
                for_upload=for_upload,
            )
        self.assertEqual(strategy, ExportStrategy.MERGE)
        return {choice.value: choice for choice in select.call_args.kwargs["choices"]}

    def test_configured_strategy_is_returned_without_prompting(self) -> None:
        for strategy in (
            ExportStrategy.MERGE,
            ExportStrategy.ADAPTER,
            ExportStrategy.DORA_ADAPTER,
            ExportStrategy.STREAMING_MERGE,
            ExportStrategy.GGUF_LORA,
            ExportStrategy.CVECTOR,
        ):
            for quantization in QuantizationMethod:
                with (
                    self.subTest(strategy=strategy, quantization=quantization),
                    patch.object(cli.questionary, "select") as select,
                ):
                    settings = SimpleNamespace(
                        export_strategy=strategy, quantization=quantization
                    )
                    self.assertIs(
                        cli.obtain_export_strategy(
                            cast(Settings, settings), cast(Model, None)
                        ),
                        strategy,
                    )
                    select.assert_not_called()

    def test_menu_for_hub_model(self) -> None:
        choices = self._select()
        self.assertEqual(
            list(choices),
            [
                ExportStrategy.MERGE,
                ExportStrategy.ADAPTER,
                ExportStrategy.DORA_ADAPTER,
                ExportStrategy.GGUF_LORA,
            ],
        )

    def test_streaming_merge_requires_local_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self.assertIn(
                ExportStrategy.STREAMING_MERGE, self._select(model_path=directory)
            )

    def test_dora_is_selectable_only_with_row_scales(self) -> None:
        self.assertTrue(self._select()[ExportStrategy.DORA_ADAPTER].disabled)
        self.assertFalse(
            self._select(row_scales=True)[ExportStrategy.DORA_ADAPTER].disabled
        )

    def test_cvector_requires_residual_directions(self) -> None:
        self.assertNotIn(
            ExportStrategy.CVECTOR, self._select(modifier=SimpleNamespace())
        )
        modifier = SimpleNamespace(residual_directions=torch.ones(4, 8))
        self.assertIn(ExportStrategy.CVECTOR, self._select(modifier=modifier))

    def test_upload_menu_offers_only_uploadable_strategies(self) -> None:
        modifier = SimpleNamespace(residual_directions=torch.ones(4, 8))
        with tempfile.TemporaryDirectory() as directory:
            choices = self._select(
                model_path=directory, modifier=modifier, for_upload=True
            )
        self.assertNotIn(ExportStrategy.STREAMING_MERGE, choices)
        self.assertNotIn(ExportStrategy.GGUF_LORA, choices)
        self.assertNotIn(ExportStrategy.CVECTOR, choices)

    def test_save_control_vector(self) -> None:
        directions = torch.arange(32, dtype=torch.float32).reshape(4, 8)
        model = cast(
            Model,
            SimpleNamespace(
                model=SimpleNamespace(config=SimpleNamespace(model_type="llama"))
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            manifest = cli.save_control_vector(
                model,
                SimpleNamespace(residual_directions=directions),
                Path(directory) / "new",
            )
            self.assertEqual(
                manifest.path, Path(directory) / "new" / "control_vector.gguf"
            )
            data = read_gguf_cvector(manifest.path)
            self.assertEqual(data.model_hint, "llama")
            self.assertTrue(torch.equal(data.directions, directions[1:3]))

            with self.assertRaisesRegex(ValueError, "residual directions"):
                cli.save_control_vector(model, SimpleNamespace(), Path(directory))


if __name__ == "__main__":
    unittest.main()
