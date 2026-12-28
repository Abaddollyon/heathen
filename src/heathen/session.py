# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Heathen contributors

"""Headless programmatic Python API for running Heathen studies, exports, and reports."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import optuna
import torch
import transformers
from optuna import Study, Trial, TrialPruned
from optuna.exceptions import ExperimentalWarning
from optuna.trial import FrozenTrial, TrialState

from .composite import load_and_init_composite_modifier
from .config import ExportStrategy, QuantizationMethod, Settings
from .contracts import FinalistAudit, QuantSurvivalReport, TomographyReport
from .evaluator import Evaluator
from .export import (
    export_dora_adapter,
    export_peft_to_gguf_lora,
    merge_safetensors_streaming,
    write_gguf_cvector,
)
from .export.gguf_lora import resolve_gguf_lora_output_path
from .model import Model
from .modifier import ModifierEntry, load_and_init_modifiers
from .modifiers.ara_math import ARANumericalError
from .plugin import Context
from .pruning import (
    build_kl_gate,
    make_study_sampler,
    resolve_kl_gate_target,
    sort_pareto_trials,
)
from .report import generate_html_report
from .scorer import Score
from .system import empty_cache

logger = logging.getLogger(__name__)

_STATIC_WEIGHT_EXPORT_STRATEGIES = frozenset(
    {
        ExportStrategy.MERGE,
        ExportStrategy.STREAMING_MERGE,
        ExportStrategy.GGUF_LORA,
        ExportStrategy.DORA_ADAPTER,
    }
)


def _find_gate_controller(
    modifier: Any, _visited: set[int] | None = None
) -> Any | None:
    """Return an active GatedLoRA controller with a `.save()` method if present."""
    if modifier is None:
        return None
    seen = _visited if _visited is not None else set()
    obj_id = id(modifier)
    if obj_id in seen:
        return None
    seen.add(obj_id)

    controller = getattr(modifier, "controller", None)
    if controller is not None and callable(getattr(controller, "save", None)):
        return controller
    for entry in getattr(modifier, "entries", ()) or ():
        found = _find_gate_controller(getattr(entry, "modifier", None), seen)
        if found is not None:
            return found
    return None


@dataclass(frozen=True)
class StudyResult:
    """Typed outcome of a headless ``HeathenSession.run_study()`` call."""

    study: Study
    pareto_trials: list[FrozenTrial]
    baseline_scores: list[tuple[str, Score]]
    elapsed_seconds: float
    counts: dict[str, int]


class HeathenSession:
    """Headless, zero-``questionary`` API for programmatic Heathen runs, notebooks, and CI."""

    def __init__(
        self,
        settings: Settings,
        *,
        model: Any | None = None,
        evaluator: Any | None = None,
        modifier: Any | None = None,
    ) -> None:
        self.settings = settings
        self.model: Any | None = model
        self.evaluator: Any | None = evaluator
        self.modifier: Any | None = modifier
        self._modifier_entry: ModifierEntry | None = None
        self._applied_trial: FrozenTrial | None = None

    @property
    def modifier_name(self) -> str:
        if self._modifier_entry is not None:
            return self._modifier_entry.name
        if self.modifier is not None:
            return str(
                getattr(self.modifier, "modifier_name", type(self.modifier).__name__)
            )
        return "unknown"

    def _prepare_runtime_defaults(self) -> None:
        if self.settings.seed is None:
            self.settings.seed = random.randint(0, 2**32 - 1)
            transformers.set_seed(self.settings.seed)
        if self.settings.batch_size == 0:
            if self.model is None and torch.cuda.is_available():
                try:
                    total_gib = (
                        torch.cuda.get_device_properties(0).total_memory / 1024**3
                    )
                except Exception:
                    total_gib = 8.0
                default_bs = 16 if total_gib >= 20.0 else 8
                self.settings.batch_size = max(
                    1, min(default_bs, self.settings.max_batch_size)
                )
            else:
                self.settings.batch_size = 1

    def setup(self) -> HeathenSession:
        """Lazily initialize any components (model, evaluator, modifier) not injected at construction."""
        self._prepare_runtime_defaults()
        if self.model is None:
            self.model = Model(self.settings)

        if self.evaluator is None:
            self.evaluator = Evaluator(self.settings, self.model)

        if self.modifier is None:
            if not self.settings.modifiers:
                raise ValueError("No modifiers configured in settings.modifiers")
            if len(self.settings.modifiers) == 1:
                entries = load_and_init_modifiers(self.settings, self.model)
                self._modifier_entry = entries[0]
                self.modifier = entries[0].modifier
            else:
                self.modifier = load_and_init_composite_modifier(
                    self.settings, self.model
                )
        return self

    def _ensure_ready(self) -> None:
        self._prepare_runtime_defaults()
        if self.model is None or self.evaluator is None or self.modifier is None:
            self.setup()

    def _study_fingerprint(
        self,
        objective_names: Sequence[str],
        directions: Sequence[Any],
    ) -> str:
        payload = {
            "model": self.settings.model,
            "modifier": self.modifier_name,
            "objectives": list(objective_names),
            "directions": [getattr(d, "name", str(d)) for d in directions],
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def run_study(
        self,
        n_trials: int | None = None,
        storage: Any | None = None,
        study_name: str = "heathen",
    ) -> StudyResult:
        """Run or resume a multi-objective optimization study and return a typed ``StudyResult``."""
        self._ensure_ready()
        model = self.model
        evaluator = self.evaluator
        modifier = self.modifier
        assert model is not None
        assert evaluator is not None
        assert modifier is not None

        objective_names: list[str] = list(evaluator.get_objective_names())
        directions = list(evaluator.get_objective_directions())
        if not objective_names:
            raise ValueError(
                "No optimization objectives configured. At least one scorer must set "
                'optimization to "minimize" or "maximize".'
            )

        if self.settings.prune_kl_max is not None:
            if (
                not math.isfinite(self.settings.prune_kl_max)
                or self.settings.prune_kl_max < 0
            ):
                raise ValueError(
                    f"prune_kl_max must be finite and >= 0, got {self.settings.prune_kl_max}"
                )
            resolve_kl_gate_target(self.settings, evaluator)

        target_n_trials = self.settings.n_trials if n_trials is None else n_trials
        if target_n_trials < 0:
            raise ValueError(f"n_trials must be non-negative, got {target_n_trials}")

        start_time = time.perf_counter()

        fingerprint = self._study_fingerprint(objective_names, directions)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ExperimentalWarning)
            study = optuna.create_study(
                storage=storage,
                directions=directions,
                study_name=study_name,
                load_if_exists=True,
            )
            existing_fp = study.user_attrs.get("heathen_fingerprint")
            if existing_fp is not None and existing_fp != fingerprint:
                raise ValueError(
                    f"Existing study {study_name!r} has incompatible configuration fingerprint "
                    f"({existing_fp} != {fingerprint}); use a different study_name or clear storage."
                )
            if existing_fp is None:
                study.set_user_attr("heathen_fingerprint", fingerprint)

            terminal_trials = sum(1 for t in study.trials if t.state.is_finished())
            study.sampler = make_study_sampler(
                self.settings, completed_trials=terminal_trials
            )

            def _objective(trial: Trial) -> tuple[float, ...]:
                trial.set_user_attr("index", trial.number + 1)
                ctx = Context(settings=self.settings, model=model)
                parameters = modifier.suggest_parameters(ctx, trial)
                trial.set_user_attr("parameters", parameters.to_dict())

                modifier.reset_model(ctx)
                modifier.modify_model(ctx, parameters)

                gate = build_kl_gate(self.settings, evaluator, trial)
                scores = evaluator.get_scores(gate=gate, ctx=ctx)
                objective_values = evaluator.get_objective_values(scores)
                trial.set_user_attr(
                    "scores",
                    evaluator.get_paired_score_records(scores),
                )
                return objective_values

            def _objective_wrapper(trial: Trial) -> tuple[float, ...]:
                try:
                    return _objective(trial)
                except ARANumericalError as error:
                    trial.set_user_attr("prune_reason", "ara_numerical_error")
                    trial.set_user_attr("prune_error", str(error))
                    modifier.reset_model(Context(settings=self.settings, model=model))
                    raise TrialPruned(str(error)) from error

            remaining = max(0, target_n_trials - terminal_trials)
            if remaining > 0:
                self._applied_trial = None
                study.optimize(_objective_wrapper, n_trials=remaining)

        finished_trials = sum(1 for t in study.trials if t.state.is_finished())
        study.set_user_attr("finished", finished_trials >= target_n_trials)

        complete_trials = [t for t in study.trials if t.state == TrialState.COMPLETE]
        pareto_trials = (
            sort_pareto_trials(study.best_trials, objective_names, directions)
            if complete_trials
            else []
        )

        counts = {
            "total": len(study.trials),
            "complete": len(complete_trials),
            "pruned": sum(1 for t in study.trials if t.state == TrialState.PRUNED),
            "failed": sum(1 for t in study.trials if t.state == TrialState.FAIL),
            "pareto": len(pareto_trials),
        }
        elapsed_seconds = time.perf_counter() - start_time

        return StudyResult(
            study=study,
            pareto_trials=pareto_trials,
            baseline_scores=list(evaluator.baseline_scores),
            elapsed_seconds=elapsed_seconds,
            counts=counts,
        )

    def apply_trial(self, trial: FrozenTrial) -> None:
        """Reset the model and apply the parameters captured by ``trial``."""
        if self.model is None or self.modifier is None:
            self.setup()
        assert self.model is not None
        assert self.modifier is not None

        if "parameters" not in trial.user_attrs:
            raise KeyError("Trial is missing the 'parameters' user attribute")

        ctx = Context(settings=self.settings, model=self.model)
        self.modifier.reset_model(ctx)
        parameters = self.modifier.parameters_class.from_dict(
            trial.user_attrs["parameters"]
        )
        self.modifier.modify_model(ctx, parameters)
        self._applied_trial = trial

    def export(
        self,
        output_dir: Path,
        strategy: ExportStrategy | str,
        **kwargs: Any,
    ) -> Any:
        """Export the currently applied model/adapter using the requested strategy.

        When ``strategy == ExportStrategy.MERGE`` mutates the live model in-place
        (setting ``model.needs_reload``), the previously applied trial state is
        always restored in a ``finally`` block.
        """
        if self.model is None:
            raise RuntimeError(
                "Session has no model loaded. Call setup() or inject a model first."
            )

        out_path = Path(output_dir)
        resolved_strategy = (
            strategy
            if isinstance(strategy, ExportStrategy)
            else ExportStrategy(strategy)
        )
        algorithm = str(kwargs.pop("algorithm", self.modifier_name))
        gate_controller = _find_gate_controller(self.modifier)
        if (
            gate_controller is not None
            and resolved_strategy in _STATIC_WEIGHT_EXPORT_STRATEGIES
        ):
            extra = (
                " (and will omit gated fixed-magnitude row scales)"
                # GGUF export refits the controller's row scales into the factors.
                if resolved_strategy != ExportStrategy.GGUF_LORA
                and getattr(gate_controller, "row_scales", None)
                else ""
            )
            warnings.warn(
                f"Export strategy {resolved_strategy.value!r} exports static weights "
                f"only and cannot preserve GatedLoRA's runtime conditional zero-tax "
                f"gating{extra}; the exported weights will behave as an always-on edit. "
                "Use ExportStrategy.ADAPTER to also save the gate_controller sidecar.",
                UserWarning,
                stacklevel=2,
            )

        match resolved_strategy:
            case ExportStrategy.DORA_ADAPTER:
                edit_plan = self.model.get_edit_plan(algorithm=algorithm)
                adapter_name = str(kwargs.pop("adapter_name", "default"))
                return export_dora_adapter(
                    edit_plan, out_path, adapter_name=adapter_name
                )

            case ExportStrategy.ADAPTER:
                get_row_scales = getattr(self.model, "get_active_row_scales", None)
                if callable(get_row_scales) and get_row_scales():
                    edit_plan = self.model.get_edit_plan(algorithm=algorithm)
                    adapter_name = str(kwargs.pop("adapter_name", "default"))
                    exported_dir = export_dora_adapter(
                        edit_plan, out_path, adapter_name=adapter_name
                    )
                else:
                    out_path.mkdir(parents=True, exist_ok=True)
                    max_shard_size = kwargs.pop(
                        "max_shard_size", self.settings.max_shard_size
                    )
                    self.model.model.save_pretrained(
                        str(out_path),
                        max_shard_size=max_shard_size,
                        **kwargs,
                    )
                    exported_dir = out_path
                if gate_controller is not None:
                    sidecar_path = gate_controller.save(
                        Path(exported_dir) / "gate_controller"
                    )
                    logger.info(
                        "Saved GatedLoRA conditional gate controller sidecar to %s",
                        sidecar_path,
                    )
                return exported_dir

            case ExportStrategy.STREAMING_MERGE:
                snapshot_dir = Path(kwargs.pop("snapshot_dir", self.settings.model))
                if not snapshot_dir.is_dir():
                    raise ValueError(
                        "ExportStrategy.STREAMING_MERGE requires a local safetensors snapshot directory."
                    )
                edit_plan = self.model.get_edit_plan(algorithm=algorithm)
                max_shard_size = kwargs.pop(
                    "max_shard_size", self.settings.max_shard_size
                )
                tile_rows = int(kwargs.pop("tile_rows", 1024))
                rebased = bool(
                    kwargs.pop(
                        "rebased",
                        self.settings.quantization == QuantizationMethod.BNB_4BIT,
                    )
                )
                return merge_safetensors_streaming(
                    snapshot_dir,
                    edit_plan,
                    out_path,
                    max_shard_size=max_shard_size,
                    tile_rows=tile_rows,
                    rebased=rebased,
                )

            case ExportStrategy.MERGE:
                max_shard_size = kwargs.pop(
                    "max_shard_size", self.settings.max_shard_size
                )
                try:
                    merged_model = self.model.get_merged_model()
                    out_path.mkdir(parents=True, exist_ok=True)
                    merged_model.save_pretrained(
                        str(out_path),
                        max_shard_size=max_shard_size,
                        **kwargs,
                    )
                    del merged_model
                    empty_cache()
                    tokenizer = getattr(self.model, "tokenizer", None)
                    if tokenizer is not None:
                        tokenizer.save_pretrained(str(out_path))
                    processor = getattr(self.model, "processor", None)
                    if processor is not None:
                        processor.save_pretrained(str(out_path))
                    return out_path
                finally:
                    if getattr(self.model, "needs_reload", False):
                        if self._applied_trial is not None:
                            self.apply_trial(self._applied_trial)
                        elif self.modifier is not None:
                            self.modifier.reset_model(
                                Context(settings=self.settings, model=self.model)
                            )

            case ExportStrategy.CVECTOR:
                directions = kwargs.pop(
                    "directions",
                    getattr(self.modifier, "residual_directions", None),
                )
                if directions is None:
                    raise ValueError(
                        "ExportStrategy.CVECTOR requires 'directions' tensor or a modifier "
                        "with 'residual_directions'."
                    )
                model_hint = kwargs.pop(
                    "model_hint",
                    getattr(
                        getattr(getattr(self.model, "model", None), "config", None),
                        "model_type",
                        None,
                    ),
                )
                if not model_hint:
                    raise ValueError(
                        "ExportStrategy.CVECTOR requires a non-empty 'model_hint'."
                    )
                return write_gguf_cvector(
                    directions,
                    out_path,
                    model_hint=str(model_hint),
                    **kwargs,
                )

            case ExportStrategy.GGUF_LORA:
                kwargs.setdefault("gate_controller", gate_controller)
                return export_peft_to_gguf_lora(
                    self.model,
                    resolve_gguf_lora_output_path(out_path),
                    **kwargs,
                )

            case _:
                raise ValueError(
                    f"Export strategy {resolved_strategy.value!r} is not supported by HeathenSession.export()."
                )

    def generate_report(
        self,
        result: StudyResult,
        output_path: Path,
        *,
        title: str | None = None,
        finalist_audits: Sequence[FinalistAudit] | None = None,
        tomography: TomographyReport | None = None,
        quant_report: QuantSurvivalReport | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Path:
        """Render a static offline HTML report from ``result`` to ``output_path``."""
        objective_names = (
            self.evaluator.get_objective_names() if self.evaluator is not None else None
        )
        directions = (
            self.evaluator.get_objective_directions()
            if self.evaluator is not None
            else None
        )
        merged_metadata: dict[str, Any] = {
            "model": self.settings.model,
            "modifier": self.modifier_name,
            "elapsed": f"{result.elapsed_seconds:.2f}s",
        }
        if metadata:
            merged_metadata.update(metadata)

        return generate_html_report(
            result.study.trials,
            result.baseline_scores,
            Path(output_path),
            title=title or f"Heathen Report — {self.settings.model}",
            objective_names=objective_names,
            directions=directions,
            finalist_audits=finalist_audits,
            tomography=tomography,
            quant_report=quant_report,
            metadata=merged_metadata,
        )


HereticSession = HeathenSession
