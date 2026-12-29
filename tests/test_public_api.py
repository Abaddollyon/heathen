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
from peft import LoraConfig, get_peft_model
from pydantic import BaseModel
from transformers import LlamaConfig, LlamaForCausalLM

import heathen
import heathen.export
import heathen.modifiers
import heathen.scorers
from heathen import main as cli
from heathen.config import ExportStrategy, QuantizationMethod, Settings
from heathen.export import read_gguf_cvector, read_gguf_lora
from heathen.model import Model
from heathen.modifier import Modifier
from heathen.modifiers.gated_lora import ConditionalGateController, GatedDeltaSpec
from heathen.scorer import Scorer

SOURCE_DIR = Path(heathen.__file__).resolve().parents[1]

HEATHEN_EXPORTS = {
    "HeathenSession": "heathen.session",
    "HereticSession": "heathen.session",
    "StudyResult": "heathen.session",
    "Settings": "heathen.config",
    "StudioServer": "heathen.studio_ui",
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
    "apply_projector_ablation": "heathen.multimodal",
    "build_backbone_offload_plan": "heathen.offload",
    "build_recipe_settings": "heathen.recipes",
    "discover_architecture": "heathen.arch",
    "discover_fused_moe_targets": "heathen.moe_surgery",
    "discover_multimodal_projectors": "heathen.multimodal",
    "estimate_fisher_curvature": "heathen.fisher",
    "estimate_model_memory": "heathen.offload",
    "format_trial_verdict": "heathen.recipes",
    "get_recipe": "heathen.recipes",
    "launch_studio": "heathen.studio_ui",
    "list_recipes": "heathen.recipes",
    "compute_layer_tomography": "heathen.tomography",
    "compose_cartridges": "heathen.cartridges",
    "harvest_onset_activations": "heathen.harvest",
    "collect_capability_basis": "heathen.nullspace",
    "orthogonalize_cartridges": "heathen.cartridges",
    "recommend_trial": "heathen.recipes",
    "render_recipes_table": "heathen.recipes",
    "soup_edit_plans": "heathen.soup",
    "scale_edit_plan": "heathen.soup",
    "check_quantization_survival": "heathen.quant_check",
    "generate_html_report": "heathen.report",
}

MODIFIER_EXPORTS = {
    "Abliteration": "heathen.modifiers.abliteration",
    "ARA": "heathen.modifiers.ara",
    "CascadedARA": "heathen.modifiers.cascaded_ara",
    "CoTBudget": "heathen.modifiers.cot_budget",
    "GatedLoRA": "heathen.modifiers.gated_lora",
    "LASER": "heathen.modifiers.laser",
    "LEACE": "heathen.modifiers.leace",
    "RMU": "heathen.modifiers.rmu",
    "RouterSurgery": "heathen.modifiers.router_surgery",
    "SubspaceAblation": "heathen.modifiers.subspace_ablation",
    "TaskVector": "heathen.modifiers.task_vector",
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
        self.assertEqual(result.stdout.strip(), "0.3.0")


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
            "export_gate_controller_to_gguf_lora",
            "export_peft_to_gguf_lora",
            "export_svd_refit_lora",
            "hf_module_to_gguf_tensor_name",
            "merge_safetensors_streaming",
            "normalize_gguf_architecture",
            "read_gguf_cvector",
            "read_gguf_lora",
            "register_exporter",
            "resolve_gguf_lora_output_path",
            "write_gguf_cvector",
            "write_gguf_lora",
        }
        classes = {
            "CVectorData",
            "CVectorManifest",
            "Exporter",
            "GGUFLoRAManifest",
            "LoRALayerSpec",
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

    def test_studio_help_and_recipes_subcommands(self) -> None:
        studio_res = _run_python(
            "import sys\n"
            "sys.argv = ['heathen', 'studio', '--help']\n"
            "from heathen.main import main\n"
            "main()"
        )
        self.assertEqual(studio_res.returncode, 0, studio_res.stderr)
        self.assertIn("usage: heathen studio", studio_res.stdout)
        self.assertIn("--open-browser", studio_res.stdout)

        recipes_res = _run_python(
            "import sys\n"
            "sys.argv = ['heathen', 'recipes']\n"
            "from heathen.main import main\n"
            "main()"
        )
        self.assertEqual(recipes_res.returncode, 0, recipes_res.stderr)
        self.assertIn("balanced", recipes_res.stdout)
        self.assertIn("zero-tax", recipes_res.stdout)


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

    def test_upload_rejects_preconfigured_local_only_strategies(self) -> None:
        for strategy in (
            ExportStrategy.STREAMING_MERGE,
            ExportStrategy.CVECTOR,
            ExportStrategy.GGUF_LORA,
        ):
            with self.subTest(strategy=strategy):
                settings = SimpleNamespace(
                    export_strategy=strategy,
                    quantization=QuantizationMethod.NONE,
                )
                with self.assertRaisesRegex(ValueError, "local-only"):
                    cli.obtain_export_strategy(
                        cast(Settings, settings),
                        cast(Model, None),
                        for_upload=True,
                    )

        for strategy in (
            ExportStrategy.MERGE,
            ExportStrategy.ADAPTER,
            ExportStrategy.DORA_ADAPTER,
        ):
            with self.subTest(allowed=strategy):
                settings = SimpleNamespace(
                    export_strategy=strategy,
                    quantization=QuantizationMethod.NONE,
                )
                self.assertIs(
                    cli.obtain_export_strategy(
                        cast(Settings, settings),
                        cast(Model, None),
                        for_upload=True,
                    ),
                    strategy,
                )

        # Ensure CLI upload branch pre-validates strategy before touching HF tokens.
        source = inspect.getsource(cli.run)
        upload_block = source.split('case "upload":', 1)[1]
        self.assertLess(
            upload_block.index("_validate_upload_strategy"),
            upload_block.index("huggingface_hub.get_token"),
        )

    def test_save_gguf_lora_paths_no_premature_mkdir_and_refit_warning(self) -> None:
        base = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=24,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
            )
        ).eval()
        peft_model = get_peft_model(
            base,
            LoraConfig(
                r=2,
                lora_alpha=2,
                target_modules=["o_proj"],
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
        with torch.no_grad():
            for name, p in peft_model.named_parameters():
                if "lora_A" in name or "lora_B" in name:
                    p.normal_(std=0.2)

        row_scales: dict[str, torch.Tensor] = {}
        wrapped_model = cast(
            Model,
            SimpleNamespace(
                model=peft_model,
                settings=SimpleNamespace(model="tiny-llama"),
                get_active_row_scales=lambda: row_scales,
            ),
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            # 1. Validation error must NOT pre-create the output directory.
            unwrapped_base = LlamaForCausalLM(
                LlamaConfig(
                    vocab_size=32,
                    hidden_size=16,
                    intermediate_size=24,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                )
            ).eval()
            invalid_model = cast(
                Model,
                SimpleNamespace(
                    model=unwrapped_base,
                    settings=SimpleNamespace(model="tiny-llama"),
                    get_active_row_scales=dict,
                ),
            )
            uncreated_dir = root / "should_not_exist"
            with self.assertRaisesRegex(ValueError, "No PEFT LoRA modules"):
                cli.save_gguf_lora(invalid_model, uncreated_dir)
            self.assertFalse(uncreated_dir.exists())

            # 2. Directory path -> <dir>/adapter.gguf
            dir_target = root / "gguf_out"
            manifest_dir = cli.save_gguf_lora(wrapped_model, dir_target)
            self.assertEqual(manifest_dir.path, dir_target / "adapter.gguf")
            self.assertTrue(manifest_dir.path.is_file())
            read_gguf_lora(manifest_dir.path)

            # 3. Explicit .gguf file path -> writes directly to that file
            file_target = root / "direct.gguf"
            manifest_file = cli.save_gguf_lora(wrapped_model, file_target)
            self.assertEqual(manifest_file.path, file_target)
            self.assertTrue(file_target.is_file())

            # 4. Fixed-magnitude row scales with refit error prints visible warning.
            row_scales["base_model.model.model.layers.0.self_attn.o_proj"] = (
                torch.linspace(0.7, 1.3, 16)
            )
            printed: list[str] = []
            with patch.object(
                cli,
                "print",
                side_effect=lambda *a, **k: printed.append(" ".join(map(str, a))),
            ):
                manifest_refit = cli.save_gguf_lora(wrapped_model, root / "refit.gguf")
            self.assertGreater(manifest_refit.max_refit_rel_error, 0.0)
            self.assertTrue(
                any("max relative error" in line for line in printed),
                printed,
            )

    def test_cli_gated_lora_sidecar_and_static_export_warnings(self) -> None:
        delta = GatedDeltaSpec(
            module_name="model.layers.0.self_attn.o_proj",
            layer_index=0,
            lora_a=torch.ones(2, 8),
            lora_b=torch.ones(8, 2),
            scaling=1.0,
        )
        controller = ConditionalGateController(
            condition_vectors={0: torch.ones(8)},
            threshold=0.25,
            temperature=0.05,
            deadzone=0.2,
            deltas={delta.module_name: delta},
        )
        modifier = SimpleNamespace(controller=controller)
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory)
            sidecar = cli._save_gate_controller_sidecar(modifier, out_dir)
            self.assertEqual(sidecar, out_dir / "gate_controller")
            assert sidecar is not None
            reloaded = ConditionalGateController.load(sidecar)
            self.assertAlmostEqual(reloaded.threshold, 0.25)

        for strategy in (
            ExportStrategy.MERGE,
            ExportStrategy.STREAMING_MERGE,
            ExportStrategy.GGUF_LORA,
            ExportStrategy.DORA_ADAPTER,
        ):
            printed: list[str] = []
            with patch.object(
                cli,
                "print",
                side_effect=lambda *a, **k: printed.append(" ".join(map(str, a))),
            ):
                warned = cli._warn_static_gated_export(strategy, modifier)
            self.assertTrue(warned)
            self.assertTrue(
                any("conditional zero-tax gating" in line for line in printed),
                printed,
            )

        self.assertFalse(
            cli._warn_static_gated_export(ExportStrategy.ADAPTER, modifier)
        )
        self.assertFalse(
            cli._warn_static_gated_export(ExportStrategy.MERGE, SimpleNamespace())
        )

    def test_inplace_modifiers_disable_lora_only_exports(self) -> None:
        laser = object.__new__(heathen.modifiers.LASER)
        router = object.__new__(heathen.modifiers.RouterSurgery)
        for mod in (laser, router):
            with self.subTest(modifier=type(mod).__name__):
                with tempfile.TemporaryDirectory() as directory:
                    choices = self._select(
                        model_path=directory, row_scales=True, modifier=mod
                    )
                self.assertFalse(choices[ExportStrategy.MERGE].disabled)
                self.assertTrue(choices[ExportStrategy.ADAPTER].disabled)
                self.assertTrue(choices[ExportStrategy.DORA_ADAPTER].disabled)
                self.assertTrue(choices[ExportStrategy.STREAMING_MERGE].disabled)
                self.assertTrue(choices[ExportStrategy.GGUF_LORA].disabled)

    def test_export_strategy_docs_include_gguf_lora(self) -> None:
        desc = Settings.model_fields["export_strategy"].description or ""
        self.assertIn("gguf_lora", desc)
        toml_path = SOURCE_DIR.parent / "config.default.toml"
        toml_text = toml_path.read_text(encoding="utf-8")
        self.assertIn('"gguf_lora"', toml_text)
        self.assertNotIn("reserved GGUF LoRA strategy identifier", toml_text)


class SharedUtilityAndCleanupTests(unittest.TestCase):
    def test_unwrap_nn_module_infer_device_and_canonical_name(self) -> None:
        from heathen.utils import (
            canonical_module_name,
            infer_model_device,
            unwrap_nn_module,
        )

        base = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=24,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
            )
        ).eval()
        peft_model = get_peft_model(
            base,
            LoraConfig(
                r=2,
                lora_alpha=2,
                target_modules=["o_proj"],
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
        wrapper = SimpleNamespace(model=peft_model)

        self.assertIs(unwrap_nn_module(base), base)
        self.assertIs(unwrap_nn_module(peft_model), peft_model)
        self.assertIs(unwrap_nn_module(wrapper), peft_model)
        self.assertIs(unwrap_nn_module(peft_model, strip_peft=True), base)
        self.assertIs(unwrap_nn_module(wrapper, strip_peft=True), base)
        with self.assertRaises(TypeError):
            unwrap_nn_module(object())

        self.assertEqual(infer_model_device(base), torch.device("cpu"))
        meta_mod = torch.nn.Linear(4, 4, device="meta")
        self.assertEqual(infer_model_device(meta_mod), torch.device("cpu"))

        self.assertEqual(
            canonical_module_name("base_model.model.model.layers.0.self_attn.o_proj"),
            "model.layers.0.self_attn.o_proj",
        )
        self.assertEqual(
            canonical_module_name("base_model.model.base_model.model.layers.0.o_proj"),
            "layers.0.o_proj",
        )
        self.assertEqual(
            canonical_module_name("model.layers.0.mlp.down_proj"),
            "model.layers.0.mlp.down_proj",
        )

    def test_prompt_pair_settings_and_loader(self) -> None:
        from heathen.config import InitOnlySettings, SingleDatasetSpecification
        from heathen.modifier import PromptPairSettings, load_good_bad_prompts
        from heathen.plugin import Context
        from heathen.utils import Prompt

        settings = PromptPairSettings()
        assert isinstance(settings.good_prompts, SingleDatasetSpecification)
        assert isinstance(settings.bad_prompts, SingleDatasetSpecification)
        self.assertEqual(settings.good_prompts.dataset, "mlabonne/harmless_alpaca")
        self.assertEqual(settings.bad_prompts.dataset, "mlabonne/harmful_behaviors")

        ctx = Context(settings=InitOnlySettings(model="dummy"), model=cast(Model, None))
        good = [Prompt(system="", user="g1")]
        bad = [Prompt(system="", user="b1")]
        with patch.object(ctx, "load_prompts", side_effect=[good, bad]):
            loaded_good, loaded_bad = load_good_bad_prompts(
                ctx, settings, method_name="Demo"
            )
        self.assertEqual(loaded_good, good)
        self.assertEqual(loaded_bad, bad)

        with (
            patch.object(ctx, "load_prompts", side_effect=[[], bad]),
            self.assertRaisesRegex(ValueError, "Demo requires nonempty good and bad"),
        ):
            load_good_bad_prompts(ctx, settings, method_name="Demo")

    def test_dead_symbols_removed_and_v2_compat_aliases_preserved(self) -> None:
        from heathen import composite, contracts, progress, pruning, system

        self.assertFalse(hasattr(contracts, "CaptureReport"))
        self.assertFalse(hasattr(system, "get_python_env_info"))
        self.assertFalse(hasattr(composite.NamespacedTrial, "wrapped_trial"))
        self.assertFalse(hasattr(progress.TqdmShim, "rich_progress"))
        self.assertFalse(hasattr(pruning.HybridQmcTpeSampler, "tpe_sampler"))
        self.assertTrue(hasattr(pruning.HybridQmcTpeSampler, "qmc_sampler"))

        # Documented / external v2 compatibility aliases stay intact.
        self.assertIs(system.HereticVersionInfo, system.HeathenVersionInfo)
        self.assertIs(system.get_heretic_version_info, system.get_heathen_version_info)


if __name__ == "__main__":
    unittest.main()
