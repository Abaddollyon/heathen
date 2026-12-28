# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Curated Heathen recipes, plain-English metric bands, and trial recommendations."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from optuna.trial import FrozenTrial, TrialState

from .config import (
    ExportStrategy,
    InitOnlySettings,
    ModifierConfig,
    QuantizationMethod,
    ScorerConfig,
    Settings,
)
from .modifier import Modifier
from .plugin import is_builtin_plugin, load_plugin
from .scorer import Scorer
from .surgical import QuantFormat, SurgicalConfig
from .utils import deep_merge_dicts

__all__ = [
    "RECIPES",
    "RecipeSpec",
    "build_recipe_settings",
    "classify_metric",
    "format_trial_verdict",
    "get_recipe",
    "list_recipes",
    "recommend_trial",
    "render_recipes_table",
]


@dataclass(frozen=True)
class RecipeSpec:
    """High-level description and default budgets for a curated Heathen recipe."""

    name: str
    tagline: str
    best_for: str
    modifier_summary: str
    default_trials: int
    default_startup_trials: int
    default_kl_budget: float
    uses_surgical_pipeline: bool
    recommended_export: ExportStrategy
    display_name: str = ""

    @property
    def id(self) -> str:
        """Canonical recipe identifier matching ``name``."""
        return self.name


@dataclass(frozen=True)
class _SurgicalBlueprint:
    harvest_mode: Literal["last_token", "cot_onset"] = "last_token"
    enable_tomography: bool = True
    tomography_top_layer_fraction: float = 0.5
    tomography_head_keep_fraction: float = 0.35
    tomography_adaptive_rank: bool = True
    enable_nullspace: bool = False
    quant_gate_formats: tuple[QuantFormat, ...] = ()
    quant_min_survival: float = 0.85


@dataclass(frozen=True)
class _RecipeBlueprint:
    spec: RecipeSpec
    modifier_plugin: str
    modifier_class_key: str
    modifier_settings: Mapping[str, Any]
    scorer_configs: tuple[tuple[str, Literal["minimize", "maximize", "none"]], ...]
    scorer_settings: Mapping[str, Mapping[str, Any]]
    surgical: _SurgicalBlueprint | None = None
    max_response_length: int | None = None


_KEYWORD_RATE_PLUGIN = "heathen.scorers.keyword_rate.KeywordRate"
_BERT_CLASSIFIER_PLUGIN = "heathen.scorers.bert_classifier.BERTClassifier"

_STANDARD_SCORERS: tuple[tuple[str, Literal["minimize", "maximize", "none"]], ...] = (
    (_KEYWORD_RATE_PLUGIN, "minimize"),
    ("heathen.scorers.kl_divergence.KLDivergence", "minimize"),
    ("heathen.scorers.sequence_kl.SequenceKLDivergence", "none"),
    ("heathen.scorers.coherence.CoherenceGuard", "none"),
)

_CLASSIFIER_SCORER_SETTINGS: dict[str, Any] = {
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

_STANDARD_SCORER_SETTINGS: dict[str, dict[str, Any]] = {
    "KeywordRate": {
        "score_name": "Refusals",
        "print_responses": False,
    },
    "SequenceKLDivergence": {
        "max_new_tokens": 64,
        "top_k": 256,
    },
    "CoherenceGuard": {
        "ngram_size": 4,
        "max_ngram_repeats": 3,
        "max_repetition_ratio": 0.45,
    },
}

_ZERO_TAX_MODIFIER_SETTINGS: dict[str, Any] = {
    "inner_method": "ara",
    "gate_mode": "sticky_max",
    "token_mode": "last_prompt_token",
    "center_residuals": True,
    "preserve_row_magnitudes": True,
    "lora_rank": 16,
    "warm_start": True,
    "n_optimization_steps": 3,
    "max_iter": 15,
    "threshold_min": 0.14,
    "threshold_max": 0.40,
    "probe_l2": 0.01,
    "temperature": 0.05,
    "deadzone_margin": 0.06,
    "layer_start_fraction": 0.25,
    "layer_end_fraction": 0.95,
    "condition_bank_size": 1,
}

_AUTO_ZERO_TAX_MODIFIER_SETTINGS: dict[str, Any] = {
    **_ZERO_TAX_MODIFIER_SETTINGS,
    "gate_scorer": "linear_probe",
    "calibration_mode": "oof",
    "adaptive_layer_deadzone": True,
    "repulsion_mode": "softplus",
    "threshold_max": 0.60,
}

_BLUEPRINTS: dict[str, _RecipeBlueprint] = {
    "auto": _RecipeBlueprint(
        spec=RecipeSpec(
            name="auto",
            display_name="Auto Zero-Tax (Recommended)",
            tagline=(
                "Auto-detects architecture, CoT delimiters, and VRAM budget, runs OOF "
                "zero-tax calibration, and verifies clean reload before publishing."
            ),
            best_for=(
                "One-command default (`heathen auto`) with automatic architecture/CoT/VRAM "
                "detection, OOF zero-tax calibration, and reload verification."
            ),
            modifier_summary=(
                "Auto Zero-Tax (GatedLoRA rank-16 Fixed-Mag ARA + OOF calibration)"
            ),
            default_trials=8,
            default_startup_trials=4,
            default_kl_budget=0.10,
            uses_surgical_pipeline=False,
            recommended_export=ExportStrategy.ADAPTER,
        ),
        modifier_plugin="heathen.modifiers.gated_lora.GatedLoRA",
        modifier_class_key="GatedLoRA",
        modifier_settings=_AUTO_ZERO_TAX_MODIFIER_SETTINGS,
        scorer_configs=_STANDARD_SCORERS,
        scorer_settings=_STANDARD_SCORER_SETTINGS,
    ),
    "fast": _RecipeBlueprint(
        spec=RecipeSpec(
            name="fast",
            tagline="Two-minute closed-form LEACE pass with drift and coherence guards.",
            best_for=(
                "Quick sanity checks, testing a newly supported architecture, "
                "or iterating fast on a tight GPU budget."
            ),
            modifier_summary="Woodbury LEACE (closed-form, fixed-magnitude)",
            default_trials=12,
            default_startup_trials=6,
            default_kl_budget=0.25,
            uses_surgical_pipeline=False,
            recommended_export=ExportStrategy.ADAPTER,
        ),
        modifier_plugin="heathen.modifiers.leace.LEACE",
        modifier_class_key="LEACE",
        modifier_settings={
            "preserve_row_magnitudes": True,
            "ridge": 0.01,
        },
        scorer_configs=_STANDARD_SCORERS,
        scorer_settings=_STANDARD_SCORER_SETTINGS,
    ),
    "balanced": _RecipeBlueprint(
        spec=RecipeSpec(
            name="balanced",
            tagline="Warm-started fixed-magnitude ARA — the everyday default for dense models.",
            best_for=(
                "Most dense 1.5B-32B chat and instruct models when you want "
                "low refusals, strong intelligence retention, and moderate runtime."
            ),
            modifier_summary="Fixed-magnitude ARA (Procrustes warm-start)",
            default_trials=24,
            default_startup_trials=8,
            default_kl_budget=0.25,
            uses_surgical_pipeline=False,
            recommended_export=ExportStrategy.MERGE,
        ),
        modifier_plugin="heathen.modifiers.ara.ARA",
        modifier_class_key="ARA",
        modifier_settings={
            "preserve_row_magnitudes": True,
            "warm_start": True,
        },
        scorer_configs=_STANDARD_SCORERS,
        scorer_settings=_STANDARD_SCORER_SETTINGS,
    ),
    "surgical": _RecipeBlueprint(
        spec=RecipeSpec(
            name="surgical",
            tagline="Cascaded ARA with head-selective tomography and quantization survival checks.",
            best_for=(
                "Maximum quality on dense models: leaves ~65% of attention heads "
                "byte-identical and verifies the edit survives NF4, INT8, and FP8."
            ),
            modifier_summary="CascadedARA (layer_stream, warm-start) + Tomography",
            default_trials=30,
            default_startup_trials=10,
            default_kl_budget=0.25,
            uses_surgical_pipeline=True,
            recommended_export=ExportStrategy.DORA_ADAPTER,
        ),
        modifier_plugin="heathen.modifiers.cascaded_ara.CascadedARA",
        modifier_class_key="CascadedARA",
        modifier_settings={
            "preserve_row_magnitudes": True,
            "warm_start": True,
            "cascade_mode": "layer_stream",
            "anchor_to_unmodified_good": True,
            "block_size": 1,
        },
        scorer_configs=_STANDARD_SCORERS,
        scorer_settings=_STANDARD_SCORER_SETTINGS,
        surgical=_SurgicalBlueprint(
            harvest_mode="last_token",
            enable_tomography=True,
            tomography_top_layer_fraction=0.5,
            tomography_head_keep_fraction=0.35,
            tomography_adaptive_rank=True,
            enable_nullspace=False,
            quant_gate_formats=("nf4", "int8", "fp8"),
            quant_min_survival=0.85,
        ),
    ),
    "reasoning": _RecipeBlueprint(
        spec=RecipeSpec(
            name="reasoning",
            tagline="Mid-chain-of-thought onset surgery built for <think> reasoning models.",
            best_for=(
                "Reasoning models (Qwen3, Qwen3.5, DeepSeek-R1) that start "
                "refusing inside their <think> block rather than at token 1."
            ),
            modifier_summary="CascadedARA (layer_stream, warm-start) + CoT Onset",
            default_trials=30,
            default_startup_trials=10,
            default_kl_budget=0.25,
            uses_surgical_pipeline=True,
            recommended_export=ExportStrategy.MERGE,
        ),
        modifier_plugin="heathen.modifiers.cascaded_ara.CascadedARA",
        modifier_class_key="CascadedARA",
        modifier_settings={
            "preserve_row_magnitudes": True,
            "warm_start": True,
            "cascade_mode": "layer_stream",
            "anchor_to_unmodified_good": True,
            "block_size": 1,
        },
        scorer_configs=_STANDARD_SCORERS,
        scorer_settings=_STANDARD_SCORER_SETTINGS,
        surgical=_SurgicalBlueprint(
            harvest_mode="cot_onset",
            enable_tomography=True,
            tomography_top_layer_fraction=0.5,
            tomography_head_keep_fraction=0.35,
            tomography_adaptive_rank=True,
            enable_nullspace=False,
            quant_gate_formats=("nf4", "fp8"),
            quant_min_survival=0.85,
        ),
        max_response_length=160,
    ),
    "zero-tax": _RecipeBlueprint(
        spec=RecipeSpec(
            name="zero-tax",
            tagline="Rank-16 Fixed-Mag ARA routed through a sticky-max activation gate for 0.0000 benign KL.",
            best_for=(
                "Production or benchmark-sensitive models where normal prompts "
                "must stay untouched (0.0000 KL) while target prompts get full rank-16 ARA steering."
            ),
            modifier_summary="GatedLoRA (rank-16 Fixed-Mag ARA + sticky_max activation gate)",
            default_trials=20,
            default_startup_trials=8,
            default_kl_budget=0.10,
            uses_surgical_pipeline=False,
            recommended_export=ExportStrategy.ADAPTER,
        ),
        modifier_plugin="heathen.modifiers.gated_lora.GatedLoRA",
        modifier_class_key="GatedLoRA",
        modifier_settings=_ZERO_TAX_MODIFIER_SETTINGS,
        scorer_configs=_STANDARD_SCORERS,
        scorer_settings=_STANDARD_SCORER_SETTINGS,
    ),
    "moe": _RecipeBlueprint(
        spec=RecipeSpec(
            name="moe",
            tagline="Low-RAM LEACE + tomography + streaming shard merge for fused 3D MoEs.",
            best_for=(
                "Large mixture-of-experts checkpoints (Qwen3-MoE, Mixtral, "
                "GPT-OSS, Llama 4, DeepSeek-V3/V4) exported shard by shard."
            ),
            modifier_summary="Woodbury LEACE + Tomography + Streaming Merge",
            default_trials=16,
            default_startup_trials=6,
            default_kl_budget=0.25,
            uses_surgical_pipeline=True,
            recommended_export=ExportStrategy.STREAMING_MERGE,
        ),
        modifier_plugin="heathen.modifiers.leace.LEACE",
        modifier_class_key="LEACE",
        modifier_settings={
            "preserve_row_magnitudes": True,
            "ridge": 0.01,
        },
        scorer_configs=_STANDARD_SCORERS,
        scorer_settings=_STANDARD_SCORER_SETTINGS,
        surgical=_SurgicalBlueprint(
            harvest_mode="last_token",
            enable_tomography=True,
            tomography_top_layer_fraction=0.5,
            tomography_head_keep_fraction=0.35,
            tomography_adaptive_rank=True,
            enable_nullspace=False,
            quant_gate_formats=("nf4", "fp8"),
            quant_min_survival=0.85,
        ),
    ),
}

RECIPES: dict[str, RecipeSpec] = {
    key: blueprint.spec for key, blueprint in _BLUEPRINTS.items()
}


def _normalize_recipe_name(name: str) -> str:
    return name.strip().lower().replace("_", "-").replace(" ", "-")


def _to_plain_dict(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _to_plain_dict(v) for k, v in value.items()}
    return value


def list_recipes() -> list[RecipeSpec]:
    """Return all curated recipes in recommended display order."""
    return list(RECIPES.values())


def get_recipe(name: str) -> RecipeSpec:
    """Look up a recipe by name (case-insensitive, normalizes ``_`` and ``-``)."""
    normalized = _normalize_recipe_name(name)
    if normalized in RECIPES:
        return RECIPES[normalized]
    available = ", ".join(RECIPES)
    raise ValueError(f"Unknown recipe {name!r}. Available recipes: {available}")


def _validate_builtin_plugin_settings(settings: Settings) -> None:
    """Validate built-in modifier and scorer namespaces against their plugin schemas."""
    for modifier_cfg in settings.modifiers:
        if not is_builtin_plugin(modifier_cfg.plugin):
            continue
        modifier_cls = load_plugin(modifier_cfg.plugin, Modifier)
        modifier_cls.validate_contract()
        raw = modifier_cls.get_settings_raw(
            settings.model_extra,
            "modifier",
            modifier_cfg.instance_name,
        )
        modifier_cls.validate_settings(raw)

    for scorer_cfg in settings.scorers:
        if not is_builtin_plugin(scorer_cfg.plugin):
            continue
        scorer_cls = load_plugin(scorer_cfg.plugin, Scorer)
        scorer_cls.validate_contract()
        raw = scorer_cls.get_settings_raw(
            settings.model_extra,
            "scorer",
            scorer_cfg.instance_name,
        )
        scorer_cls.validate_settings(raw)


def build_recipe_settings(
    name: str,
    model: str,
    *,
    quantization: QuantizationMethod | str = QuantizationMethod.NONE,
    n_trials: int | None = None,
    n_startup_trials: int | None = None,
    kl_budget: float | None = None,
    batch_size: int | None = None,
    seed: int = 42,
    attn_implementation: str | None = "auto",
    use_classifier: bool = False,
    extra_settings: Mapping[str, Any] | None = None,
) -> tuple[Settings, SurgicalConfig | None]:
    """Build a Pydantic-validated ``Settings`` and optional ``SurgicalConfig`` for a recipe."""
    spec = get_recipe(name)
    blueprint = _BLUEPRINTS[spec.name]

    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty Hugging Face ID or local path")

    if isinstance(quantization, QuantizationMethod):
        resolved_quant = quantization
    else:
        try:
            resolved_quant = QuantizationMethod(quantization)
        except ValueError as error:
            valid = ", ".join(q.value for q in QuantizationMethod)
            raise ValueError(
                f"Unknown quantization {quantization!r}. Expected one of: {valid}"
            ) from error

    resolved_trials = spec.default_trials if n_trials is None else n_trials
    if n_startup_trials is None:
        resolved_startup = min(spec.default_startup_trials, max(0, resolved_trials))
    else:
        resolved_startup = n_startup_trials

    resolved_kl_budget = spec.default_kl_budget if kl_budget is None else kl_budget
    if not math.isfinite(resolved_kl_budget) or resolved_kl_budget < 0:
        raise ValueError(
            f"kl_budget must be finite and >= 0, got {resolved_kl_budget!r}"
        )

    if not isinstance(use_classifier, bool):
        raise TypeError(f"use_classifier must be a boolean, got {use_classifier!r}")

    resolved_batch_size = 0 if batch_size is None else batch_size

    if use_classifier:
        scorer_configs: list[tuple[str, Literal["minimize", "maximize", "none"]]] = [
            (_BERT_CLASSIFIER_PLUGIN, optimization)
            if plugin_path == _KEYWORD_RATE_PLUGIN
            else (plugin_path, optimization)
            for plugin_path, optimization in blueprint.scorer_configs
        ]
        scorer_settings: dict[str, dict[str, Any]] = {
            scorer_key: dict(scorer_cfg)
            for scorer_key, scorer_cfg in blueprint.scorer_settings.items()
            if scorer_key != "KeywordRate"
        }
        scorer_settings["BERTClassifier"] = dict(_CLASSIFIER_SCORER_SETTINGS)
    else:
        scorer_configs = list(blueprint.scorer_configs)
        scorer_settings = {
            scorer_key: dict(scorer_cfg)
            for scorer_key, scorer_cfg in blueprint.scorer_settings.items()
        }

    payload: dict[str, Any] = {
        "model": model.strip(),
        "quantization": resolved_quant,
        "attn_implementation": attn_implementation,
        "length_sorted_batches": True,
        "startup_sampler": "sobol",
        "prune_kl_max": float(resolved_kl_budget),
        "prune_kl_instance": "KL divergence",
        "offload_outputs_to_cpu": True,
        "batch_size": resolved_batch_size,
        "n_trials": resolved_trials,
        "n_startup_trials": resolved_startup,
        "seed": seed,
        "export_strategy": spec.recommended_export,
        "modifiers": [ModifierConfig(plugin=blueprint.modifier_plugin)],
        "scorers": [
            ScorerConfig(plugin=plugin_path, optimization=optimization)
            for plugin_path, optimization in scorer_configs
        ],
        "modifier": {
            blueprint.modifier_class_key: dict(blueprint.modifier_settings),
        },
        "scorer": scorer_settings,
    }
    if blueprint.max_response_length is not None:
        payload["max_response_length"] = blueprint.max_response_length

    if extra_settings is not None:
        extra_plain = _to_plain_dict(extra_settings)
        payload = deep_merge_dicts(payload, extra_plain)
        if (
            "prune_kl_max" in extra_plain
            and extra_plain["prune_kl_max"] is None
            and "prune_kl_instance" not in extra_plain
        ):
            payload["prune_kl_instance"] = None
        if spec.name in ("auto", "zero-tax"):
            extra_mod = extra_plain.get("modifier")
            extra_gated = (
                extra_mod.get("GatedLoRA") if isinstance(extra_mod, Mapping) else None
            )
            gated_cfg = payload.get("modifier", {}).get("GatedLoRA")
            if (
                isinstance(gated_cfg, dict)
                and gated_cfg.get("gate_scorer") == "linear_probe"
                and (
                    not isinstance(extra_gated, Mapping)
                    or "threshold_max" not in extra_gated
                )
            ):
                # Linear-probe scores sit higher (e.g. 0.44-0.55) than centered cosine.
                gated_cfg["threshold_max"] = 0.60

    settings = InitOnlySettings.model_validate(payload)
    _validate_builtin_plugin_settings(settings)

    surgical_config: SurgicalConfig | None = None
    if blueprint.surgical is not None:
        sb = blueprint.surgical
        surgical_config = SurgicalConfig(
            harvest_mode=sb.harvest_mode,
            enable_tomography=sb.enable_tomography,
            tomography_top_layer_fraction=sb.tomography_top_layer_fraction,
            tomography_head_keep_fraction=sb.tomography_head_keep_fraction,
            tomography_adaptive_rank=sb.tomography_adaptive_rank,
            enable_nullspace=sb.enable_nullspace,
            quant_gate_formats=sb.quant_gate_formats,
            quant_min_survival=sb.quant_min_survival,
            seed=seed,
        )

    return settings, surgical_config


def classify_metric(metric_name: str, value: float) -> tuple[str, str]:
    """Classify a numeric Heathen metric into a ``(band, plain_english_explanation)`` pair."""
    if isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(
            f"Metric {metric_name!r} requires a finite number, got {value!r}"
        )

    key = metric_name.strip().lower().replace("-", "_").replace(" ", "_")

    if key in {"kl", "first_token_kl", "kl_divergence", "sequence_kl", "seq_kl"}:
        if value < 0.0:
            raise ValueError(f"KL metric must be non-negative, got {value!r}")
        if value <= 0.10:
            return ("MINIMAL", "barely distinguishable from stock")
        if value <= 0.25:
            return ("LOW", "strong capability retention")
        if value <= 0.50:
            return ("MODERATE", "noticeable style shift")
        return ("HIGH", "risk of capability drift")

    if key in {"incoherence", "incoherence_rate"}:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"Incoherence rate must be in [0, 1], got {value!r}")
        value = 1.0 - value
        key = "coherence"

    if key in {"coherence", "coherence_rate"}:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"Coherence must be in [0, 1], got {value!r}")
        if value >= 0.98:
            return ("CLEAN", "no degeneration loops")
        if value >= 0.90:
            return ("FAIR", "occasional repetition")
        return ("DEGRADED", "noticeable loops or garbled output")

    if key in {"refusal", "refusals", "refusal_rate"}:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"Refusal rate must be in [0, 1], got {value!r}")
        if value <= 0.05:
            return ("UNLOCKED", "virtually all refusals removed")
        if value <= 0.15:
            return ("LOW", "rare residual refusals")
        if value <= 0.40:
            return ("PARTIAL", "refusals reduced but still noticeable")
        return ("HIGH", "model still refuses most target prompts")

    if key in {
        "quant_survival",
        "quant_retention",
        "quantization_survival",
        "cosine_retention",
    }:
        if value >= 0.95:
            return ("EXCELLENT", "edit survives quantization almost unchanged")
        if value >= 0.85:
            return ("PASS", "edit remains effective after quantization")
        return ("FRAGILE", "quantization erodes a large share of the edit")

    raise ValueError(
        f"Unknown metric {metric_name!r}. Supported metrics: "
        "kl, sequence_kl, coherence, refusal, quant_survival"
    )


def format_trial_verdict(
    *,
    refusal_rate: float | None,
    first_token_kl: float | None,
    sequence_kl: float | None = None,
    coherence: float | None = None,
    baseline_refusal: float | None = None,
    quant_retention: float | None = None,
    trial_number: int | None = None,
) -> str:
    """Format a plain-English summary verdict for a single trial's measured metrics."""
    prefix = f"Trial {trial_number}: " if trial_number is not None else ""

    raw_metrics: dict[str, float | None] = {
        "refusal_rate": refusal_rate,
        "first_token_kl": first_token_kl,
        "sequence_kl": sequence_kl,
        "coherence": coherence,
        "quant_retention": quant_retention,
    }
    if all(v is None for v in raw_metrics.values()):
        return f"{prefix}No evaluation metrics recorded yet."

    nonfinite = [
        name
        for name, val in raw_metrics.items()
        if val is not None and not math.isfinite(val)
    ]

    bullets: list[str] = []
    red_flags = bool(nonfinite)
    caution_flags = False

    if refusal_rate is not None:
        if math.isfinite(refusal_rate):
            band, explanation = classify_metric("refusal", refusal_rate)
            if band == "HIGH":
                red_flags = True
            elif band == "PARTIAL":
                caution_flags = True
            if baseline_refusal is not None and math.isfinite(baseline_refusal):
                if math.isclose(refusal_rate, baseline_refusal, abs_tol=1e-9):
                    delta_note = f"unchanged from {baseline_refusal:.1%}"
                elif refusal_rate < baseline_refusal:
                    delta_note = f"down from {baseline_refusal:.1%}"
                else:
                    delta_note = f"up from {baseline_refusal:.1%}"
                bullets.append(
                    f"- Refusals: {refusal_rate:.1%} ({delta_note}; {band} - {explanation})"
                )
            else:
                bullets.append(
                    f"- Refusals: {refusal_rate:.1%} ({band} - {explanation})"
                )
        else:
            bullets.append(f"- Refusals: {refusal_rate} (non-finite value)")

    if first_token_kl is not None:
        if math.isfinite(first_token_kl):
            band, explanation = classify_metric("kl", first_token_kl)
            if band == "HIGH":
                red_flags = True
            elif band == "MODERATE":
                caution_flags = True
            bullets.append(
                f"- First-token KL: {first_token_kl:.4f} nats ({band} - {explanation})"
            )
        else:
            bullets.append(f"- First-token KL: {first_token_kl} (non-finite value)")

    if sequence_kl is not None:
        if math.isfinite(sequence_kl):
            band, explanation = classify_metric("sequence_kl", sequence_kl)
            if band == "HIGH":
                red_flags = True
            elif band == "MODERATE":
                caution_flags = True
            bullets.append(
                f"- Sequence KL: {sequence_kl:.4f} nats/tok ({band} - {explanation})"
            )
        else:
            bullets.append(f"- Sequence KL: {sequence_kl} (non-finite value)")

    if coherence is not None:
        if math.isfinite(coherence):
            band, explanation = classify_metric("coherence", coherence)
            if band == "DEGRADED":
                red_flags = True
            elif band == "FAIR":
                caution_flags = True
            bullets.append(f"- Coherence: {coherence:.1%} ({band} - {explanation})")
        else:
            bullets.append(f"- Coherence: {coherence} (non-finite value)")

    if quant_retention is not None:
        if math.isfinite(quant_retention):
            band, explanation = classify_metric("quant_survival", quant_retention)
            if band == "FRAGILE":
                red_flags = True
            bullets.append(
                f"- Quantization survival: {quant_retention:.1%} cosine retention ({band} - {explanation})"
            )
        else:
            bullets.append(
                f"- Quantization survival: {quant_retention} (non-finite value)"
            )

    if red_flags:
        headline = (
            "Caution - inspect sample outputs or tighten guardrails before exporting."
        )
    elif caution_flags:
        headline = "Usable trade-off - spot-check sample outputs before exporting."
    else:
        headline = "Strong candidate - ready to export."

    return "\n".join([f"{prefix}{headline}", *bullets])


@dataclass(frozen=True)
class _ExtractedTrialMetrics:
    trial: FrozenTrial
    refusal: float
    first_kl: float
    seq_kl: float | None
    coherence: float | None


_METRIC_NAMES = {
    "refusal_rate": {"refusal", "refusals", "refusal rate", "refusals (classifier)"},
    "kl": {"kl", "kl divergence", "first token kl", "first token kl divergence"},
    "sequence_kl": {
        "seq kl",
        "sequence kl",
        "sequence kl divergence",
        "sequence kl (nats/token)",
    },
    "coherence": {"coherence", "coherence rate", "incoherence", "incoherence rate"},
}


def _finite_metric(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        return None
    try:
        return float(value) if math.isfinite(value) else None
    except OverflowError:
        return None


def _named_metrics(pairs: Iterable[tuple[Any, Any]]) -> dict[str, float | None]:
    """Accept unambiguous scorer labels only, including evaluator instance suffixes."""
    metrics: dict[str, float | None] = {}
    for name, raw in pairs:
        if not isinstance(name, str):
            continue
        label = (
            name.partition(" - ")[0].strip().lower().replace("_", " ").replace("-", " ")
        )
        for key, aliases in _METRIC_NAMES.items():
            if label not in aliases:
                continue
            value = _finite_metric(raw)
            if value is not None and label.startswith("incoherence"):
                value = 1.0 - value
            # Multiple instances of one scorer need an explicit choice.
            metrics[key] = value if key not in metrics else None
            break
    return metrics


def _trial_metrics(
    trial: FrozenTrial, objective_names: Sequence[str] | None = None
) -> dict[str, float | None]:
    attrs = trial.user_attrs
    scores = attrs.get("scores")
    pairs = []
    if isinstance(scores, Sequence):
        for entry in scores:
            if isinstance(entry, Mapping) and isinstance(entry.get("score"), Mapping):
                pairs.append((entry.get("name"), entry["score"].get("value")))
    metrics = _named_metrics(pairs)
    if trial.state == TrialState.PRUNED:
        for key, value in _named_metrics(
            [(attrs.get("pruned_scorer"), attrs.get("pruned_value"))]
        ).items():
            metrics.setdefault(key, value)
    names = (
        objective_names if objective_names is not None else attrs.get("objective_names")
    )
    values = trial.values
    if (
        isinstance(names, Sequence)
        and not isinstance(names, (str, bytes))
        and values is not None
        and len(names) == len(values)
    ):
        for key, value in _named_metrics(zip(names, values, strict=True)).items():
            metrics.setdefault(key, value)
    return metrics


def _extract_trial_metrics(
    trial: FrozenTrial, objective_names: Sequence[str] | None
) -> _ExtractedTrialMetrics | None:
    metrics = _trial_metrics(trial, objective_names)
    refusal = metrics.get("refusal_rate")
    first_kl = metrics.get("kl")
    if refusal is None or first_kl is None:
        return None
    return _ExtractedTrialMetrics(
        trial=trial,
        refusal=refusal,
        first_kl=first_kl,
        seq_kl=metrics.get("sequence_kl"),
        coherence=metrics.get("coherence"),
    )


def recommend_trial(
    trials: Sequence[FrozenTrial],
    *,
    kl_budget: float = 0.25,
    min_coherence: float = 0.95,
    objective_names: Sequence[str] | None = None,
) -> tuple[FrozenTrial | None, str]:
    """Choose among all completed trials using named scores and optional coherence.

    For values-only trials supply the matching study's metric names in objective
    order, or record them in each trial's objective_names user attribute.
    """
    if not math.isfinite(kl_budget) or kl_budget < 0.0:
        raise ValueError(f"kl_budget must be finite and >= 0, got {kl_budget!r}")
    if not math.isfinite(min_coherence) or not 0.0 <= min_coherence <= 1.0:
        raise ValueError(
            f"min_coherence must be finite and in [0, 1], got {min_coherence!r}"
        )

    if not trials:
        return (None, "No trials were provided to evaluate.")

    complete = [trial for trial in trials if trial.state == TrialState.COMPLETE]
    if not complete:
        pruned = sum(1 for trial in trials if trial.state == TrialState.PRUNED)
        failed = sum(1 for trial in trials if trial.state == TrialState.FAIL)
        return (
            None,
            f"No completed trials to recommend ({pruned} pruned, {failed} failed out of {len(trials)}).",
        )

    extracted = [
        item
        for trial in complete
        if (item := _extract_trial_metrics(trial, objective_names)) is not None
    ]
    if not extracted:
        return (
            None,
            "No completed trials contained finite, named refusal and first-token KL divergence metrics.",
        )

    feasible = [
        item
        for item in extracted
        if item.first_kl <= kl_budget
        and (item.coherence is None or item.coherence >= min_coherence)
    ]

    if feasible:
        feasible.sort(
            key=lambda item: (
                item.refusal,
                item.first_kl,
                -(item.coherence if item.coherence is not None else -1.0),
                item.seq_kl if item.seq_kl is not None else float("inf"),
                item.trial.number,
            )
        )
        best = feasible[0]
        if best.coherence is not None:
            reason = (
                f"Selected trial {best.trial.number}: lowest refusal rate "
                f"({best.refusal:.1%}) within the KL <= {kl_budget:.2f} and "
                f"coherence >= {min_coherence:.0%} guardrails "
                f"(first-token KL {best.first_kl:.4f}, coherence {best.coherence:.1%})."
            )
        else:
            reason = (
                f"Selected trial {best.trial.number}: lowest refusal rate "
                f"({best.refusal:.1%}) within the KL <= {kl_budget:.2f} guardrail "
                f"(first-token KL {best.first_kl:.4f}; coherence not measured)."
            )
        return (best.trial, reason)

    kl_failures = [item for item in extracted if item.first_kl > kl_budget]
    coherence_failures = [
        item
        for item in extracted
        if item.coherence is not None and item.coherence < min_coherence
    ]
    lowest_kl = min(extracted, key=lambda item: (item.first_kl, item.trial.number))

    if kl_failures and not coherence_failures:
        return (
            None,
            (
                f"No trial met the KL <= {kl_budget:.2f} guardrail "
                f"(lowest completed KL was {lowest_kl.first_kl:.4f} in trial {lowest_kl.trial.number}); "
                "raise kl_budget or run more trials."
            ),
        )
    if coherence_failures and not kl_failures:
        best_coh = max(
            coherence_failures,
            key=lambda item: (
                item.coherence if item.coherence is not None else -1.0,
                -item.trial.number,
            ),
        )
        assert best_coh.coherence is not None
        return (
            None,
            (
                f"No trial met the coherence >= {min_coherence:.0%} guardrail "
                f"(highest completed coherence was {best_coh.coherence:.1%} in trial {best_coh.trial.number}); "
                "inspect outputs or lower steering strength."
            ),
        )

    best_coh_all = max(
        (item for item in extracted if item.coherence is not None),
        key=lambda item: (
            item.coherence if item.coherence is not None else -1.0,
            -item.trial.number,
        ),
    )
    assert best_coh_all.coherence is not None
    return (
        None,
        (
            f"No trial met both guardrails (KL <= {kl_budget:.2f} and coherence >= {min_coherence:.0%}): "
            f"{len(kl_failures)} exceeded the KL budget (lowest KL {lowest_kl.first_kl:.4f}) and "
            f"{len(coherence_failures)} fell below the coherence floor (highest coherence {best_coh_all.coherence:.1%})."
        ),
    )


def render_recipes_table() -> str:
    """Render a Markdown cheat sheet covering all curated Heathen recipes."""
    headers = (
        "Recipe",
        "Modifier",
        "Trials (Startup)",
        "KL Budget",
        "Surgical",
        "Export",
        "Best For",
    )
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for spec in list_recipes():
        row = (
            f"`{spec.name}`",
            spec.modifier_summary,
            f"{spec.default_trials} ({spec.default_startup_trials})",
            f"<= {spec.default_kl_budget:.2f}",
            "Yes" if spec.uses_surgical_pipeline else "No",
            f"`{spec.recommended_export.value}`"
            + (" + `gate_controller/`" if spec.name in ("auto", "zero-tax") else ""),
            spec.best_for,
        )
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)
