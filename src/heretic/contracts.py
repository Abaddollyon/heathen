# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Next-Gen Heretic contributors

"""Shared Sprint 1 data contracts and protocols across modifiers, scorers, search, and export."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from torch import Tensor

if TYPE_CHECKING:
    from .scorer import Score


EditMode = Literal["additive", "fixed_magnitude"]
Gate = Callable[[str, "Score"], None]


@dataclass(frozen=True)
class TargetEdit:
    """Immutable descriptor of a single linear-weight adapter edit."""

    base_weight_key: str
    module_name: str
    shape: tuple[int, int]
    lora_A: Tensor
    lora_B: Tensor
    scaling: float
    mode: EditMode = "additive"
    original_row_norms: Tensor | None = None
    active: bool = True


@dataclass(frozen=True)
class EditPlan:
    """Versioned, ordered collection of target edits bound to a base checkpoint identity."""

    version: str
    base_model: str
    base_revision: str | None
    algorithm: str
    targets: list[TargetEdit] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CompletionRecord:
    """Exact tokenized prompt and greedy continuation without decode/retokenize drift."""

    prompt_index: int
    prompt_ids: list[int]
    completion_ids: list[int]
    stop_reason: Literal["eos", "max_new_tokens"]


@dataclass(frozen=True)
class CaptureReport:
    """Explicit residual-stream target coverage and skip accounting."""

    discovered: int
    targeted: int
    observed: int
    skipped_reasons: dict[str, int] = field(default_factory=dict)
    untargeted_parameters: list[str] = field(default_factory=list)


TargetKind = Literal["linear", "fused_expert_param"]


@dataclass(frozen=True)
class ResidualTarget:
    """Discovered residual-stream writer target (2D Linear or fused 3D MoE parameter)."""

    layer_index: int
    component: str
    module_path: str
    param_name: str
    kind: TargetKind
    d_out: int
    d_in: int
    num_experts: int | None = None
    is_transposed: bool = False


@dataclass(frozen=True)
class ArchReport:
    """Architecture discovery report covering linear and fused-MoE residual writers."""

    model_type: str
    num_layers: int
    targets: list[ResidualTarget] = field(default_factory=list)
    untargeted_candidates: list[str] = field(default_factory=list)
    discovery_source: Literal["static", "dynamic", "hybrid"] = "static"


@dataclass(frozen=True)
class ConfidenceInterval:
    """Bootstrap confidence interval for held-out validation metrics."""

    mean: float
    low: float
    high: float
    n_samples: int


@dataclass(frozen=True)
class FinalistAudit:
    """Held-out evaluation summary for one Pareto finalist trial."""

    trial_number: int
    in_loop_scores: dict[str, float]
    holdout_scores: dict[str, float]
    intervals: dict[str, ConfidenceInterval] = field(default_factory=dict)
    overfit_warnings: list[str] = field(default_factory=list)


class Exporter(Protocol):
    """Protocol implemented by model/adapter/vector exporters."""

    name: str

    def export(self, model: Any, out_dir: Path, **kwargs: Any) -> Any: ...


@dataclass(frozen=True)
class HeadAttribution:
    """Refusal separability attribution for a single attention head."""

    layer_index: int
    head_index: int
    fisher_score: float
    auc: float
    mean_shift_norm: float
    selected: bool = False


@dataclass(frozen=True)
class LayerTomography:
    """Per-layer refusal separability, intrinsic rank, and head-level attribution."""

    layer_index: int
    fisher_score: float
    auc: float
    mmd: float
    intrinsic_rank: int
    suggested_lora_rank: int
    effective_rank_ratio: float
    component_scores: dict[str, float] = field(default_factory=dict)
    heads: list[HeadAttribution] = field(default_factory=list)


@dataclass(frozen=True)
class TomographyReport:
    """Full circuit-tomography report across layers, components, and attention heads."""

    model_type: str
    num_layers: int
    num_heads: int
    head_dim: int
    layers: list[LayerTomography] = field(default_factory=list)
    recommended_layer_range: tuple[int, int] = (0, 0)
    selected_heads: dict[int, list[int]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


OnsetStrategy = Literal["marker", "divergence", "cot_boundary", "fallback_last"]


@dataclass(frozen=True)
class OnsetSpan:
    """Exact token-level refusal or safety-deliberation onset detected in a rollout."""

    prompt_index: int
    token_index: int
    char_offset: int
    matched_marker: str
    in_cot: bool
    strategy: OnsetStrategy
    preview: str = ""


@dataclass(frozen=True)
class HarvestResult:
    """Residuals and optional module I/O harvested at per-prompt trigger token indices."""

    residuals: Tensor
    spans: list[OnsetSpan]
    module_io: list[dict[str, dict[int, tuple[Tensor, Tensor]]]] | None = None
    cot_detected_count: int = 0


@dataclass(frozen=True)
class QuantSurvivalReport:
    """Verification report measuring whether an edit survives low-bit quantization."""

    quant_scheme: str
    group_size: int
    max_weight_rmse: float
    mean_weight_rmse: float
    logit_kl_drift: float
    cosine_retention: float
    passed: bool
    warnings: list[str] = field(default_factory=list)
    per_module_rmse: dict[str, float] = field(default_factory=dict)
