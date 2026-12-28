# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Heathen contributors

"""Tests for headless HeathenSession study execution, pruning, ARA recovery, and exports."""

from __future__ import annotations

import ast
import inspect
import os
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import optuna
import torch
from optuna import Trial
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import TrialState
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file
from transformers import LlamaConfig, LlamaForCausalLM

import heathen.session as session_module
from heathen.config import ExportStrategy, ScorerConfig, Settings
from heathen.contracts import EditPlan, TargetEdit
from heathen.evaluator import Evaluator, ScorerEntry
from heathen.export import read_gguf_cvector, read_gguf_lora
from heathen.modifier import Modifier, Serializable
from heathen.modifiers.ara_math import ARANumericalError
from heathen.modifiers.gated_lora import ConditionalGateController
from heathen.plugin import Context
from heathen.scorer import Score, Scorer
from heathen.session import HeathenSession, StudyResult


def _make_settings(**overrides: Any) -> Settings:
    with tempfile.TemporaryDirectory() as directory:
        env = {k: v for k, v in os.environ.items() if not k.startswith("HEATHEN_")}
        prev_cwd = os.getcwd()
        os.chdir(directory)
        try:
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(sys, "argv", ["heathen"]),
            ):
                return Settings(
                    model=overrides.pop("model", "dummy-model"), **overrides
                )
        finally:
            os.chdir(prev_cwd)


@dataclass
class _DummyParams(Serializable):
    x: float
    trigger_ara_error: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"x": self.x, "trigger_ara_error": self.trigger_ara_error}

    def to_presentation_dict(self) -> dict[str, str]:
        return {"x": f"{self.x:.4f}"}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _DummyParams:
        return cls(
            x=float(data["x"]),
            trigger_ara_error=bool(data.get("trigger_ara_error", False)),
        )


class _DummySaver:
    def __init__(self, label: str, *, raise_on_save: bool = False) -> None:
        self.label = label
        self.raise_on_save = raise_on_save
        self.saved_paths: list[Path] = []

    def save_pretrained(self, save_dir: str, **_kwargs: Any) -> None:
        if self.raise_on_save:
            raise RuntimeError("simulated disk full during save_pretrained")
        p = Path(save_dir)
        p.mkdir(parents=True, exist_ok=True)
        (p / f"{self.label}.txt").write_text(self.label, encoding="utf-8")
        self.saved_paths.append(p)


class _DummyModel:
    def __init__(
        self,
        *,
        with_row_scales: bool = True,
        raise_on_merge_save: bool = False,
        base_model_name: str = "dummy-model",
    ) -> None:
        self.base_model_name = base_model_name
        self.active_x: float = 0.0
        self.needs_reload: bool = False
        self.reset_count: int = 0
        self.with_row_scales = with_row_scales
        self.model = _DummySaver("adapter")
        self.merged_saver = _DummySaver("merged", raise_on_save=raise_on_merge_save)
        self.tokenizer = _DummySaver("tokenizer")
        self.processor = _DummySaver("processor")

    def reset_model(self) -> bool:
        self.reset_count += 1
        self.active_x = 0.0
        self.needs_reload = False
        return True

    def get_active_row_scales(self) -> dict[str, torch.Tensor]:
        if not self.with_row_scales:
            return {}
        return {"base_model.model.layer.0.proj": torch.ones(4, dtype=torch.float32)}

    def get_edit_plan(self, algorithm: str = "dummy") -> EditPlan:
        return EditPlan(
            version="1",
            base_model=self.base_model_name,
            base_revision=None,
            algorithm=algorithm,
            targets=[
                TargetEdit(
                    base_weight_key="layer.0.proj.weight",
                    module_name="base_model.model.layer.0.proj",
                    shape=(4, 4),
                    lora_A=torch.full((2, 4), 0.1, dtype=torch.float32),
                    lora_B=torch.full((4, 2), 0.2, dtype=torch.float32),
                    scaling=1.0,
                    mode="fixed_magnitude" if self.with_row_scales else "additive",
                    original_row_norms=torch.full((4,), 2.0, dtype=torch.float32)
                    if self.with_row_scales
                    else None,
                    active=True,
                )
            ],
        )

    def get_merged_model(self) -> _DummySaver:
        self.needs_reload = True
        return self.merged_saver


class _ScriptedModifier(Modifier[_DummyParams]):
    def __init__(
        self,
        heathen_settings: Settings,
        *,
        ara_error_trials: set[int] | None = None,
        x_schedule: list[float] | None = None,
    ) -> None:
        super().__init__(heathen_settings=heathen_settings, settings=None)
        self._ara_error_trials = ara_error_trials or set()
        self._x_schedule = x_schedule
        self.reset_calls = 0
        self.modify_calls: list[float] = []
        self.residual_directions = torch.randn(4, 8)
        self.controller: Any = None

    @property
    def modifier_name(self) -> str:
        return "ScriptedARA"

    @property
    def reproducible(self) -> bool:
        return True

    def suggest_parameters(self, ctx: Context, trial: Trial) -> _DummyParams:
        del ctx
        x = trial.suggest_float("x", 0.0, 1.0)
        if self._x_schedule is not None and trial.number < len(self._x_schedule):
            x = self._x_schedule[trial.number]
        return _DummyParams(
            x=x,
            trigger_ara_error=(trial.number in self._ara_error_trials),
        )

    def modify_model(self, ctx: Context, parameters: _DummyParams) -> None:
        if parameters.trigger_ara_error:
            raise ARANumericalError("simulated NaN L-BFGS loss")
        model = cast(_DummyModel, ctx.get_model())
        model.active_x = parameters.x
        self.modify_calls.append(parameters.x)

    def reset_model(self, ctx: Context) -> None:
        self.reset_calls += 1
        ctx.get_model().reset_model()


class _MetricScorer(Scorer):
    def __init__(
        self,
        heathen_settings: Settings,
        *,
        name: str,
        tier: int,
        baseline: float,
        fn: Any,
    ) -> None:
        super().__init__(heathen_settings=heathen_settings, settings=None)
        self._name = name
        self._tier = tier
        self._baseline = baseline
        self._fn = fn
        self.calls = 0

    @property
    def score_name(self) -> str:
        return self._name

    @property
    def cost_tier(self) -> int:
        return self._tier

    def get_score(self, ctx: Context) -> Score:
        self.calls += 1
        val = float(self._fn(cast(_DummyModel, ctx.get_model())))
        return Score(value=val, rich_display=f"{val:.4f}", md_display=f"{val:.4f}")

    def get_baseline_score(self, ctx: Context) -> Score:
        del ctx
        return Score(
            value=self._baseline,
            rich_display=f"{self._baseline:.4f}",
            md_display=f"{self._baseline:.4f}",
        )


def _build_evaluator(
    settings: Settings,
    model: _DummyModel,
) -> tuple[Evaluator, _MetricScorer, _MetricScorer]:
    refusal = _MetricScorer(
        settings,
        name="Refusals",
        tier=1,
        baseline=0.90,
        fn=lambda m: max(0.0, 1.0 - m.active_x),
    )
    kl = _MetricScorer(
        settings,
        name="KL divergence",
        tier=0,
        baseline=0.0,
        fn=lambda m: m.active_x**2,
    )
    entries = [
        ScorerEntry(
            scorer=refusal,
            name=refusal.score_name,
            config=ScorerConfig(plugin="tests.Refusals", optimization="minimize"),
        ),
        ScorerEntry(
            scorer=kl,
            name=kl.score_name,
            config=ScorerConfig(plugin="tests.KL", optimization="minimize"),
        ),
    ]
    evaluator = object.__new__(Evaluator)
    evaluator.settings = settings
    evaluator.model = cast(Any, model)
    evaluator._scorer_entries = entries
    ctx = Context(settings=settings, model=cast(Any, model))
    evaluator.baseline_scores = [
        (e.name, e.scorer.get_baseline_score(ctx)) for e in entries
    ]
    return evaluator, refusal, kl


class HeathenSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        optuna.logging.set_verbosity(optuna.logging.WARNING)

    def test_session_module_has_zero_questionary_imports(self) -> None:
        tree = ast.parse(inspect.getsource(session_module))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertNotIn("questionary", imported)

    def test_run_study_kl_pruning_ara_recovery_and_apply_trial(self) -> None:
        # Trial 0: x=0.9 -> KL=0.81 > 0.50 -> pruned by KL gate before Refusals runs
        # Trial 1: ARANumericalError -> pruned with model reset
        # Trial 2: x=0.2 -> KL=0.04, Refusals=0.80 (complete, Pareto)
        # Trial 3: x=0.6 -> KL=0.36, Refusals=0.40 (complete, Pareto)
        # Trial 4: x=0.5 -> KL=0.25, Refusals=0.50 (complete, Pareto)
        settings = _make_settings(
            seed=7,
            n_trials=5,
            n_startup_trials=2,
            startup_sampler="sobol",
            prune_kl_max=0.50,
        )
        model = _DummyModel()
        evaluator, refusal_scorer, kl_scorer = _build_evaluator(settings, model)
        modifier = _ScriptedModifier(
            settings,
            ara_error_trials={1},
            x_schedule=[0.9, 0.3, 0.2, 0.6, 0.5],
        )

        session = HeathenSession(
            settings,
            model=model,
            evaluator=evaluator,
            modifier=modifier,
        )
        result = session.run_study(n_trials=5, study_name="test-session")

        self.assertIsInstance(result, StudyResult)
        self.assertGreaterEqual(result.elapsed_seconds, 0.0)
        self.assertEqual(result.counts["total"], 5)
        self.assertEqual(result.counts["complete"], 3)
        self.assertEqual(result.counts["pruned"], 2)
        self.assertEqual(result.counts["failed"], 0)
        self.assertEqual(result.counts["pareto"], 3)
        self.assertEqual(len(result.baseline_scores), 2)

        # Trial 0 pruned by KL gate before slow refusal scorer ran.
        t0 = result.study.trials[0]
        self.assertEqual(t0.state, TrialState.PRUNED)
        self.assertEqual(t0.user_attrs["prune_reason"], "kl_exceeds_threshold")

        # Trial 1 caught ARANumericalError as PRUNED and reset model cleanly.
        t1 = result.study.trials[1]
        self.assertEqual(t1.state, TrialState.PRUNED)
        self.assertEqual(t1.user_attrs["prune_reason"], "ara_numerical_error")
        self.assertIn("NaN L-BFGS loss", t1.user_attrs["prune_error"])

        # KL ran on trials 0, 2, 3, 4 (4 times; skipped on trial 1 because modify_model raised).
        # Refusals ran ONLY on trials 2, 3, 4 (3 times; skipped on KL-pruned trial 0!).
        self.assertEqual(kl_scorer.calls, 4)
        self.assertEqual(refusal_scorer.calls, 3)

        # 5 trial starts + 1 explicit recovery reset on ARANumericalError = 6 resets.
        self.assertEqual(modifier.reset_calls, 6)

        # Pareto trials are sorted by primary objective (Refusals ascending: 0.40, 0.50, 0.80).
        self.assertEqual([t.number for t in result.pareto_trials], [3, 4, 2])

        # apply_trial resets and restores chosen trial's parameters.
        best_trial = result.pareto_trials[0]
        session.apply_trial(best_trial)
        self.assertAlmostEqual(model.active_x, 0.6)

        # Generate report via session helper.
        with tempfile.TemporaryDirectory() as tmp:
            report_path = session.generate_report(result, Path(tmp) / "report.html")
            self.assertTrue(report_path.is_file())
            html_text = report_path.read_text(encoding="utf-8")
            self.assertIn("ScriptedARA", html_text)
            self.assertIn("<svg", html_text)

    def test_resume_study_with_journal_storage(self) -> None:
        settings = _make_settings(seed=11, n_startup_trials=2, startup_sampler="random")
        model = _DummyModel()
        evaluator, _, _ = _build_evaluator(settings, model)
        modifier = _ScriptedModifier(settings)
        session = HeathenSession(
            settings, model=model, evaluator=evaluator, modifier=modifier
        )

        with tempfile.TemporaryDirectory() as tmp:
            storage = JournalStorage(
                JournalFileBackend(str(Path(tmp) / "journal.jsonl"))
            )
            r1 = session.run_study(
                n_trials=3, storage=storage, study_name="resume-test"
            )
            self.assertEqual(r1.counts["total"], 3)

            r2 = session.run_study(
                n_trials=6, storage=storage, study_name="resume-test"
            )
            self.assertEqual(r2.counts["total"], 6)
            self.assertEqual(r2.counts["complete"], 6)

    def test_export_strategies_and_merge_finally_restore(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap_dir = root / "snapshot"
            snap_dir.mkdir()
            base_w = torch.eye(4, dtype=torch.float32) * 2.0
            save_file({"layer.0.proj.weight": base_w}, snap_dir / "model.safetensors")

            settings = _make_settings(model=str(snap_dir), seed=3)
            model = _DummyModel(with_row_scales=True, base_model_name=str(snap_dir))
            evaluator, _, _ = _build_evaluator(settings, model)
            modifier = _ScriptedModifier(settings, x_schedule=[0.42])

            session = HeathenSession(
                settings, model=model, evaluator=evaluator, modifier=modifier
            )
            result = session.run_study(n_trials=1)
            trial = result.pareto_trials[0]
            session.apply_trial(trial)
            self.assertAlmostEqual(model.active_x, 0.42)

            # 1. DORA_ADAPTER
            dora_out = session.export(root / "dora_out", ExportStrategy.DORA_ADAPTER)
            self.assertTrue((dora_out / "adapter_model.safetensors").is_file())
            self.assertTrue((dora_out / "adapter_config.json").is_file())

            # 2. ADAPTER with active row scales -> exports DoRA adapter automatically
            auto_dora_out = session.export(
                root / "adapter_dora", ExportStrategy.ADAPTER
            )
            self.assertTrue((auto_dora_out / "adapter_model.safetensors").is_file())

            # 3. ADAPTER without active row scales -> calls model.model.save_pretrained
            model.with_row_scales = False
            plain_out = session.export(root / "adapter_plain", ExportStrategy.ADAPTER)
            self.assertTrue((plain_out / "adapter.txt").is_file())
            model.with_row_scales = True

            # 4. STREAMING_MERGE
            manifest = session.export(
                root / "stream_merged", ExportStrategy.STREAMING_MERGE, tile_rows=2
            )
            self.assertIn("layer.0.proj.weight", manifest.edited)
            self.assertTrue((root / "stream_merged" / "model.safetensors").is_file())

            # 5. MERGE -> saves model/tokenizer/processor AND restores applied trial in finally!
            resets_before = modifier.reset_calls
            merge_out = session.export(root / "merged_out", ExportStrategy.MERGE)
            self.assertTrue((merge_out / "merged.txt").is_file())
            self.assertTrue((merge_out / "tokenizer.txt").is_file())
            self.assertTrue((merge_out / "processor.txt").is_file())
            self.assertFalse(model.needs_reload)
            self.assertEqual(modifier.reset_calls, resets_before + 1)
            self.assertAlmostEqual(model.active_x, 0.42)

            # 6. MERGE failure -> STILL restores applied trial in finally!
            model.merged_saver.raise_on_save = True
            resets_before_err = modifier.reset_calls
            with self.assertRaisesRegex(RuntimeError, "simulated disk full"):
                session.export(root / "merged_fail", ExportStrategy.MERGE)
            self.assertFalse(model.needs_reload)
            self.assertEqual(modifier.reset_calls, resets_before_err + 1)
            self.assertAlmostEqual(model.active_x, 0.42)

            # 7. CVECTOR
            cvec_path = root / "control.gguf"
            cvec_manifest = session.export(
                cvec_path, ExportStrategy.CVECTOR, model_hint="llama"
            )
            self.assertEqual(cvec_manifest.path, cvec_path)
            parsed = read_gguf_cvector(cvec_path)
            self.assertEqual(parsed.layer_count, 2)

            # 8. Invalid strategy string raises ValueError
            with self.assertRaises(ValueError):
                session.export(root / "unsupported", "not_a_strategy")

    def test_export_gguf_lora_directory_and_file_paths(self) -> None:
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
                lora_alpha=4,
                target_modules=["o_proj", "down_proj"],
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
        with torch.no_grad():
            for name, p in peft_model.named_parameters():
                if "lora_A" in name or "lora_B" in name:
                    p.fill_(0.1)

        class _PeftWrapper:
            def __init__(self, inner: Any, settings: Settings) -> None:
                self.model = inner
                self.settings = settings

            def get_active_row_scales(self) -> dict[str, torch.Tensor]:
                return {}

        settings = _make_settings(model="tiny-llama", seed=5)
        wrapper = _PeftWrapper(peft_model, settings)
        session = HeathenSession(settings, model=wrapper)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Non-existent directory path -> writes <dir>/adapter.gguf
            dir_out = root / "gguf_dir"
            dir_manifest = session.export(dir_out, ExportStrategy.GGUF_LORA)
            self.assertEqual(dir_manifest.path, dir_out / "adapter.gguf")
            self.assertTrue(dir_manifest.path.is_file())
            meta, tensors = read_gguf_lora(dir_manifest.path)
            self.assertEqual(meta["general.architecture"], "llama")
            self.assertEqual(len(tensors), 4)

            # 2. Pre-existing directory path -> writes <dir>/adapter.gguf cleanly
            existing_dir = root / "existing_gguf_dir"
            existing_dir.mkdir()
            existing_manifest = session.export(existing_dir, ExportStrategy.GGUF_LORA)
            self.assertEqual(existing_manifest.path, existing_dir / "adapter.gguf")
            self.assertTrue(existing_manifest.path.is_file())

            # 3. Explicit .gguf file path -> writes directly to that file
            file_out = root / "custom_adapter.gguf"
            file_manifest = session.export(file_out, ExportStrategy.GGUF_LORA)
            self.assertEqual(file_manifest.path, file_out)
            self.assertTrue(file_out.is_file())
            meta2, tensors2 = read_gguf_lora(file_out)
            self.assertEqual(meta2["general.architecture"], "llama")
            self.assertEqual(set(tensors2), set(tensors))

    def test_gated_lora_export_saves_sidecar_and_warns_on_static_strategies(
        self,
    ) -> None:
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
                    p.fill_(0.05)

        controller = ConditionalGateController(
            condition_vectors={0: torch.ones(16)},
            threshold=0.3,
            temperature=0.05,
            deadzone=0.2,
            row_scales={
                "model.layers.0.self_attn.o_proj": torch.linspace(0.9, 1.1, 16)
            },
        )
        controller.attach(peft_model)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap_dir = root / "snapshot"
            snap_dir.mkdir()
            save_file(
                {"layer.0.proj.weight": torch.eye(4, dtype=torch.float32) * 2.0},
                snap_dir / "model.safetensors",
            )
            settings = _make_settings(model=str(snap_dir), seed=9)
            dummy_model = _DummyModel(
                with_row_scales=False, base_model_name=str(snap_dir)
            )
            modifier = _ScriptedModifier(settings)
            modifier.controller = controller
            session = HeathenSession(settings, model=dummy_model, modifier=modifier)

            # ADAPTER export saves the gate_controller sidecar cleanly.
            adapter_dir = root / "adapter_gated"
            with self.assertLogs("heathen.session", level="INFO") as logs:
                session.export(adapter_dir, ExportStrategy.ADAPTER)
            sidecar_dir = adapter_dir / "gate_controller"
            self.assertTrue((sidecar_dir / "gate_config.json").is_file())
            self.assertTrue((sidecar_dir / "gate_tensors.safetensors").is_file())
            reloaded = ConditionalGateController.load(sidecar_dir)
            self.assertAlmostEqual(reloaded.threshold, 0.3)
            self.assertTrue(any("gate_controller" in msg for msg in logs.output))

            # Static weight-only exports emit UserWarning about losing conditional gating.
            for strategy, target_path, extra_kwargs in (
                (ExportStrategy.MERGE, root / "merge_gated", {}),
                (
                    ExportStrategy.STREAMING_MERGE,
                    root / "stream_gated",
                    {"tile_rows": 2},
                ),
                (ExportStrategy.DORA_ADAPTER, root / "dora_gated", {}),
            ):
                dummy_model.with_row_scales = strategy == ExportStrategy.DORA_ADAPTER
                with self.assertWarnsRegex(UserWarning, "conditional zero-tax gating"):
                    session.export(target_path, strategy, **extra_kwargs)

            # GGUF_LORA static export also emits UserWarning.
            class _PeftHolder:
                def __init__(self, inner: Any) -> None:
                    self.model = inner
                    self.settings = settings

                def get_active_row_scales(self) -> dict[str, torch.Tensor]:
                    return {}

            gguf_session = HeathenSession(
                settings, model=_PeftHolder(peft_model), modifier=modifier
            )
            with self.assertWarnsRegex(
                UserWarning, "conditional zero-tax gating"
            ) as caught:
                gguf_session.export(root / "gated.gguf", ExportStrategy.GGUF_LORA)
            # The controller's row scales are refit into the factors, not omitted.
            self.assertNotIn("omit", str(caught.warning))
            meta, _ = read_gguf_lora(root / "gated.gguf")
            self.assertIs(meta["heathen.fixed_magnitude_refit"], True)
            controller.detach()


if __name__ == "__main__":
    unittest.main()
