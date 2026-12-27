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
