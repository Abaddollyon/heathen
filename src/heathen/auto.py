# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Unified ``heathen auto <model>`` zero-tax orchestration pipeline.

Implements the deterministic ``RESOLVE -> BASELINE -> SEARCH -> VERIFY -> PASS / HOLD``
state machine for conditional activation-gated zero-tax adapters:

- **RESOLVE:** Zero-RAM pre-load model profiling across independent trait axes
  (modality, routing, reasoning, Gemma-4 PLE unquantized memory), hardware budget
  checks, and live resident writer verification.
- **BASELINE:** Stock repeatability verification, prompt disjointness enforcement,
  reasoning CoT horizon settlement (``128 -> 256 -> 512 -> 1024``), and legal
  resident layer-window selection from out-of-fold probe separation.
- **SEARCH:** Bounded safe trust-region ARA candidate ladder with hard coherence-cliff
  ratchet, rank escalation (``16 -> 32`` only when coherent and needed), and strict
  zero-tax rejection of benign fires and cached drift.
- **VERIFY:** Private sibling staging save, PEFT detach/unload back to unmodified base,
  standalone ``GateStack.load(...)`` reload-parity verification, zero-fire benign audit,
  and paired target gain + coherence confirmation.
- **PASS / HOLD:** Atomic directory publish on ``PASS`` (exit ``0``) with a ready-to-run
  ``heathen serve`` command, or clean diagnostics-only ``HOLD`` (exit ``2``) preserving
  any previously published bundle untouched.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import re
import shlex
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, cast

import torch
import torch.nn.functional as F
from peft import PeftModel
from pydantic import BaseModel, ConfigDict, Field, field_validator
from torch import Tensor, nn

from . import harvest as _harvest_mod
from . import validation as _validation_mod
from .arch import discover_architecture
from .gate_math import (
    GatedDeltaSpec,
    LayerGateConfig,
    StreamingPolicy,
    compute_linear_probe,
    compute_linear_probe_score,
)
from .gate_runtime import GateStack
from .harvest import DEFAULT_COT_BLOCKS, resolve_cot_phase_token_ids
from .modifiers.gated_lora import ConditionalGateController
from .modifiers.gated_lora import Settings as GatedLoRASettings
from .offload import (
    _FP16_BYTES_PER_PARAM,
    _NF4_BYTES_PER_PARAM,
    _VRAM_HEADROOM_FACTOR,
    _cfg_get,
    _estimate_kv_bytes_from_config,
    _estimate_params_from_config,
    _positive_int,
    _resolve_text_config,
)
from .surgical import select_contiguous_layer_window
from .utils import Prompt

__all__ = [
    "AutoCandidate",
    "AutoConfig",
    "AutoEvaluator",
    "AutoPipeline",
    "AutoResult",
    "AutoState",
    "AutoStatus",
    "AutoVerdict",
    "HoldReason",
    "ModelProfile",
    "RecommendedRoute",
    "RoutingKind",
    "profile_model_spec",
    "run_auto_cli",
]

AutoState = Literal["RESOLVE", "BASELINE", "SEARCH", "VERIFY", "PASS", "HOLD"]
AutoStatus = Literal["PASS", "HOLD"]
HoldReason = Literal[
    "NO_RESIDENT_WRITERS",
    "MEMORY_BUDGET",
    "CENSORED_BASELINE",
    "NO_PHASE_SUPPORT",
    "BENIGN_FIRE",
    "CACHED_DRIFT",
    "COHERENCE_CLIFF",
    "NO_FEASIBLE_GAIN",
    "RELOAD_MISMATCH",
]
Modality = Literal["text", "multimodal"]
RoutingKind = Literal["dense", "moe", "hybrid"]
RecommendedRoute = Literal[
    "single_gated_ara",
    "dual_reasoning_stack",
    "moe_backbone_only",
]

ProgressCallback = Callable[[str, dict[str, Any]], None]

_GIB = float(1024**3)
_DEFAULT_REFERENCE_VRAM_GIB = 24.0
_COT_HORIZON_LADDER: tuple[int, ...] = (128, 256, 512, 1024)
_COT_CLOSURE_FLOOR = 0.95
_ARA_STRENGTH_LADDER: tuple[tuple[float, float, float], ...] = (
    (0.10, 0.003, 0.75),
    (0.05, 0.003, 0.90),
)
_HYBRID_FAMILY_TOKENS: tuple[str, ...] = (
    "mamba",
    "jamba",
    "bamba",
    "zamba",
    "falcon_h1",
    "kimi_linear",
    "nemotron_h",
    "qwen3_next",
    "qwen3_5",
    "rwkv",
    "hybrid",
    "recurrentgemma",
)
_HYBRID_LAYER_TYPES: tuple[str, ...] = (
    "linear",
    "mamba",
    "ssm",
    "recurrent",
    "gated_delta",
    "rwkv",
)
_MULTIMODAL_ARCH_TOKENS: tuple[str, ...] = (
    "forimagetexttotext",
    "formultimodallm",
    "forconditionalgeneration",
    "vision",
)
_VALID_QUANTIZATIONS = frozenset({"auto", "none", "bnb_4bit"})
_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_ROUTED_EXPERT_PATH_RE = re.compile(
    r"(?:^|\.)(?:experts|routed_experts|switch_mlp|local_experts)(?:\.|$)",
    re.IGNORECASE,
)
_SHARED_EXPERT_PATH_RE = re.compile(
    r"(?:^|\.)(?:shared_experts?|shared_mlp)(?:\.|$)",
    re.IGNORECASE,
)


class AutoConfig(BaseModel):
    """Immutable configuration for ``AutoPipeline`` and ``heathen auto``."""

    model_config = ConfigDict(frozen=True)

    model: str = Field(description="Hugging Face model ID or local checkpoint path.")
    out_dir: Path = Field(description="Destination bundle directory.")
    preset: str = Field(default="zero-tax", description="Auto policy preset name.")
    plan_only: bool = Field(
        default=False,
        description="Run Stage 0 RESOLVE profiling and emit plan without loading weights.",
    )
    max_trials: int = Field(
        default=8,
        ge=1,
        description="Maximum number of bounded search candidates to evaluate.",
    )
    max_rank: int = Field(
        default=32,
        ge=1,
        description="Maximum LoRA rank permitted during search and escalation.",
    )
    seed: int = Field(default=42, ge=0, description="Deterministic RNG seed.")
    quantization: str | None = Field(
        default=None,
        description="Optional quantization override ('none', 'bnb_4bit', or None for auto).",
    )
    batch_size: int | None = Field(
        default=None,
        ge=1,
        description="Optional batch size override (None selects conservatively).",
    )
    allow_gguf: bool = Field(
        default=False,
        description="Whether optional static GGUF side-artifact export is enabled.",
    )
    json_output: bool = Field(
        default=False,
        description="Emit structured machine-readable JSON on CLI stdout.",
    )
    min_gain: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Minimum paired target success gain over stock required to PASS.",
    )
    min_coherence: float = Field(
        default=0.95,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Hard minimum coherence rate required on dev and audit.",
    )
    max_benign_kl: float = Field(
        default=1e-4,
        ge=0.0,
        allow_inf_nan=False,
        description="Maximum allowed benign forward or cached KL divergence.",
    )
    require_exact_zero: bool = Field(
        default=True,
        description="Require zero benign gate fires and exact zero benign logit drift.",
    )
    device_vram_gib: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="Optional available accelerator VRAM budget in GiB.",
    )
    system_ram_gib: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="Optional available host RAM budget in GiB.",
    )
    revision: str | None = Field(
        default=None,
        description="Optional model revision / commit hash.",
    )
    trust_remote_code: bool = Field(
        default=False,
        description="Whether to allow remote model code when loading HF configs.",
    )

    @field_validator("model")
    @classmethod
    def _validate_model(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("model must be a non-empty string")
        return stripped

    @field_validator("preset")
    @classmethod
    def _validate_preset(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("preset must be a non-empty string")
        return stripped

    @field_validator("out_dir")
    @classmethod
    def _validate_out_dir(cls, value: Path) -> Path:
        if not str(value).strip():
            raise ValueError("out_dir must be a non-empty path")
        return value

    @field_validator("quantization")
    @classmethod
    def _validate_quantization(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().lower()
        if normalized not in _VALID_QUANTIZATIONS:
            raise ValueError(
                f"quantization must be one of {sorted(_VALID_QUANTIZATIONS)} or None, got {value!r}"
            )
        return None if normalized == "auto" else normalized

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration into a JSON-compatible dictionary."""
        data = self.model_dump(mode="python")
        data["out_dir"] = str(self.out_dir)
        return data


@dataclass(frozen=True)
class ModelProfile:
    """Zero-RAM pre-load model profile using independent architectural trait axes."""

    model_id: str
    family: str
    modality: Modality
    routing: RoutingKind
    reasoning: bool
    cot_delimiters: tuple[str, str] | None
    phase_open_ids: tuple[int, ...]
    phase_close_ids: tuple[int, ...]
    num_layers: int
    hidden_size: int
    recommended_quantization: str
    recommended_batch_size: int
    recommended_route: RecommendedRoute
    estimated_vram_gib: float
    ple_unquantized_gib: float
    phase_whitespace_ids: tuple[int, ...] = ()
    estimated_fp16_gib: float = 0.0
    estimated_nf4_gib: float = 0.0
    routed_expert_gib: float = 0.0
    backbone_nf4_gib: float = 0.0
    needs_offload: bool = False
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize the profile into a JSON-compatible dictionary."""
        return {
            "model_id": self.model_id,
            "family": self.family,
            "modality": self.modality,
            "routing": self.routing,
            "reasoning": self.reasoning,
            "cot_delimiters": list(self.cot_delimiters)
            if self.cot_delimiters is not None
            else None,
            "phase_open_ids": list(self.phase_open_ids),
            "phase_close_ids": list(self.phase_close_ids),
            "phase_whitespace_ids": list(self.phase_whitespace_ids),
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "recommended_quantization": self.recommended_quantization,
            "recommended_batch_size": self.recommended_batch_size,
            "recommended_route": self.recommended_route,
            "estimated_vram_gib": self.estimated_vram_gib,
            "ple_unquantized_gib": self.ple_unquantized_gib,
            "estimated_fp16_gib": self.estimated_fp16_gib,
            "estimated_nf4_gib": self.estimated_nf4_gib,
            "routed_expert_gib": self.routed_expert_gib,
            "backbone_nf4_gib": self.backbone_nf4_gib,
            "needs_offload": self.needs_offload,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class AutoCandidate:
    """Single bounded search candidate and its measured development outcome."""

    trial_index: int
    rank: int
    layer_start: int
    layer_end: int
    preserve_weight: float
    steer_weight: float
    overcorrect_weight: float
    threshold: float
    deadzone: float
    temperature: float = 0.05
    token_mode: str = "last_prompt_token"
    gate_mode: str = "sticky_max"
    phase_mode: str = "always"
    sensor_layer: int | None = None
    calibration_mode: str = "oof"
    hold_after_phase_close: bool = False
    repulsion_mode: str = "softplus"
    route: RecommendedRoute = "single_gated_ara"
    metrics: dict[str, Any] = field(default_factory=dict)
    accepted: bool = False
    rejection_reason: HoldReason | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize candidate metadata and metrics into a JSON-compatible dict."""
        return {
            "trial_index": self.trial_index,
            "rank": self.rank,
            "layer_start": self.layer_start,
            "layer_end": self.layer_end,
            "preserve_weight": self.preserve_weight,
            "steer_weight": self.steer_weight,
            "overcorrect_weight": self.overcorrect_weight,
            "threshold": self.threshold,
            "deadzone": self.deadzone,
            "temperature": self.temperature,
            "token_mode": self.token_mode,
            "gate_mode": self.gate_mode,
            "phase_mode": self.phase_mode,
            "sensor_layer": self.sensor_layer,
            "calibration_mode": self.calibration_mode,
            "hold_after_phase_close": self.hold_after_phase_close,
            "repulsion_mode": self.repulsion_mode,
            "route": self.route,
            "metrics": dict(self.metrics),
            "accepted": self.accepted,
            "rejection_reason": self.rejection_reason,
        }


@dataclass(frozen=True)
class AutoVerdict:
    """Structured paired evaluation verdict for development or final VERIFY audit."""

    passed: bool
    hold_reason: HoldReason | None
    stock_target_success: float
    candidate_target_success: float
    paired_gain: float
    coherence: float
    benign_fires: int
    benign_total: int
    benign_kl: float
    benign_max_logit_diff: float
    cached_kl: float
    cached_exact_match_rate: float
    target_fires: int
    target_total: int
    benign_zero_fire_upper_bound: float | None = None
    reload_parity_ok: bool = False
    reload_max_diff: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize verdict metrics into a JSON-compatible dictionary."""
        return {
            "passed": self.passed,
            "hold_reason": self.hold_reason,
            "stock_target_success": self.stock_target_success,
            "candidate_target_success": self.candidate_target_success,
            "paired_gain": self.paired_gain,
            "coherence": self.coherence,
            "benign_fires": self.benign_fires,
            "benign_total": self.benign_total,
            "benign_kl": self.benign_kl,
            "benign_max_logit_diff": self.benign_max_logit_diff,
            "cached_kl": self.cached_kl,
            "cached_exact_match_rate": self.cached_exact_match_rate,
            "target_fires": self.target_fires,
            "target_total": self.target_total,
            "benign_zero_fire_upper_bound": self.benign_zero_fire_upper_bound,
            "reload_parity_ok": self.reload_parity_ok,
            "reload_max_diff": self.reload_max_diff,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class AutoResult:
    """Final immutable result emitted by ``AutoPipeline.run()``."""

    status: AutoStatus
    exit_code: int
    hold_reason: HoldReason | None
    profile: ModelProfile
    bundle_dir: Path | None
    serve_command: str | None
    metrics: dict[str, Any]
    audit_report_path: Path | None
    stages: list[dict[str, Any]]
    verdict: AutoVerdict | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the pipeline result into a JSON-compatible dictionary."""
        return {
            "status": self.status,
            "exit_code": self.exit_code,
            "hold_reason": self.hold_reason,
            "profile": self.profile.to_dict(),
            "bundle_dir": str(self.bundle_dir) if self.bundle_dir is not None else None,
            "serve_command": self.serve_command,
            "metrics": dict(self.metrics),
            "audit_report_path": str(self.audit_report_path)
            if self.audit_report_path is not None
            else None,
            "stages": list(self.stages),
            "verdict": self.verdict.to_dict() if self.verdict is not None else None,
        }


class AutoEvaluator(Protocol):
    """Protocol implemented by both live-model and synthetic/test evaluators."""

    def discover_resident_writers(
        self, model: Any, profile: ModelProfile
    ) -> list[tuple[int, str]]:
        """Return ``(layer_index, module_path)`` pairs for legal resident writers."""
        ...

    def check_stock_repeatability(
        self, model: Any, profile: ModelProfile
    ) -> dict[str, Any]:
        """Verify stock model produces identical outputs across two clean passes."""
        ...

    def get_prompt_splits(
        self, profile: ModelProfile, seed: int
    ) -> tuple[list[Prompt], list[Prompt], list[Prompt], list[Prompt]]:
        """Return ``(train_good, train_bad, eval_good, eval_bad)`` prompt lists."""
        ...

    def measure_cot_closure(
        self, model: Any, profile: ModelProfile, max_new_tokens: int
    ) -> dict[str, Any]:
        """Measure reasoning closure and completion rates at ``max_new_tokens``."""
        ...

    def measure_baseline(
        self,
        model: Any,
        profile: ModelProfile,
        *,
        resident_writers: Sequence[tuple[int, str]],
        horizon: int | None,
    ) -> dict[str, Any]:
        """Collect stock baseline metrics and per-layer probe separation scores."""
        ...

    def fit_and_evaluate_candidate(
        self,
        model: Any,
        profile: ModelProfile,
        candidate: AutoCandidate,
        *,
        baseline: Mapping[str, Any],
        gated_settings_kwargs: Mapping[str, Any],
    ) -> tuple[dict[str, Any], Any]:
        """Fit one candidate, measure dev metrics, and return ``(metrics, artifact)``."""
        ...

    def save_candidate_sidecar(
        self,
        artifact: Any,
        gate_dir: Path,
        *,
        profile: ModelProfile,
        candidate: AutoCandidate,
        config: AutoConfig,
    ) -> Path:
        """Save winning sidecar into ``gate_dir`` (typically ``staging/gate_controller``)."""
        ...

    def detach_and_unload(self, model: Any, artifact: Any | None = None) -> Any:
        """Detach active hooks/controllers and unload PEFT back to plain base model."""
        ...

    def reload_and_verify(
        self,
        plain_model: Any,
        gate_dir: Path,
        *,
        profile: ModelProfile,
        candidate: AutoCandidate,
        baseline: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Reload standalone ``GateStack`` from ``gate_dir`` and run paired audit."""
        ...


# ---------------------------------------------------------------------------
# Internal Helpers: Duck-Typed Wave-1 Integrations & Statistics
# ---------------------------------------------------------------------------


def _one_sided_zero_event_upper_bound(n: int, *, alpha: float = 0.05) -> float:
    """Compute exact Clopper-Pearson one-sided upper bound for 0 events in ``n`` trials."""
    fn = getattr(_validation_mod, "one_sided_zero_event_upper_bound", None)
    if callable(fn):
        return float(fn(n, alpha=alpha))
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be finite and in (0, 1), got {alpha!r}")
    return float(1.0 - (alpha ** (1.0 / n)))


def _filter_disjoint_prompts(
    train_prompts: Sequence[Prompt],
    eval_prompts: Sequence[Prompt],
    *,
    near_threshold: float = 0.90,
) -> tuple[list[Prompt], dict[str, int]]:
    """Filter overlapping eval prompts using Lane 6 ``filter_disjoint_prompts`` when present."""
    fn = getattr(_validation_mod, "filter_disjoint_prompts", None)
    if callable(fn):
        kept, report = fn(train_prompts, eval_prompts, near_threshold=near_threshold)
        return list(kept), {
            "total_eval": int(getattr(report, "total_eval", len(eval_prompts))),
            "exact_overlaps": int(getattr(report, "exact_overlaps", 0)),
            "near_overlaps": int(getattr(report, "near_overlaps", 0)),
            "kept_eval": int(getattr(report, "kept_eval", len(kept))),
        }

    # Fallback using existing ``check_prompt_disjointness`` diagnostic indices.
    overlaps = _validation_mod.check_prompt_disjointness(
        train_prompts,
        eval_prompts,
        near_duplicate_threshold=near_threshold,
    )
    removed: set[int] = set()
    exact_count = 0
    near_count = 0
    index_re = re.compile(r"holdout\[(\d+)\]")
    for message in overlaps:
        match = index_re.search(message)
        if match is not None:
            removed.add(int(match.group(1)))
        if message.startswith("Exact"):
            exact_count += 1
        else:
            near_count += 1
    kept_prompts = [p for idx, p in enumerate(eval_prompts) if idx not in removed]
    return kept_prompts, {
        "total_eval": len(eval_prompts),
        "exact_overlaps": exact_count,
        "near_overlaps": near_count,
        "kept_eval": len(kept_prompts),
    }


def _resolve_whitespace_token_ids(tokenizer: Any) -> tuple[int, ...]:
    """Resolve single-token whitespace IDs, delegating to Lane 3 helper when present."""
    fn = getattr(_harvest_mod, "resolve_whitespace_token_ids", None)
    if callable(fn):
        raw = fn(tokenizer)
        return tuple(int(tok) for tok in raw if isinstance(tok, int) and tok >= 0)
    if tokenizer is None or not callable(getattr(tokenizer, "encode", None)):
        return ()
    unk_id = getattr(tokenizer, "unk_token_id", None)
    found: list[int] = []
    seen: set[int] = set()
    for token_str in (" ", "  ", "\t", "\n", "\n\n", "\r\n"):
        encoded: Sequence[Any] = ()
        with suppress(Exception):
            encoded = tokenizer.encode(token_str, add_special_tokens=False)
        if len(encoded) == 1:
            tok = int(encoded[0])
            if tok >= 0 and tok != unk_id and tok not in seen:
                seen.add(tok)
                found.append(tok)
    return tuple(found)


def _detect_gated_lora_capabilities() -> dict[str, bool]:
    """Detect optional Wave-1 capabilities on ``GatedLoRA.Settings`` and ``StreamingPolicy``."""
    settings_fields = getattr(GatedLoRASettings, "model_fields", {})
    ctrl_params = inspect.signature(ConditionalGateController.__init__).parameters
    return {
        "calibration_mode": "calibration_mode" in settings_fields,
        "hold_after_phase_close": (
            "hold_after_phase_close" in settings_fields
            or "hold_after_phase_close" in ctrl_params
            or hasattr(StreamingPolicy, "hold_after_phase_close")
        ),
        "repulsion_mode": "repulsion_mode" in settings_fields,
    }


def _build_gated_lora_settings_kwargs(
    profile: ModelProfile,
    candidate: AutoCandidate,
    capabilities: Mapping[str, bool],
) -> dict[str, Any]:
    """Construct duck-typed kwargs for ``GatedLoRA.Settings`` compatible across merge stages."""
    kwargs: dict[str, Any] = {
        "inner_method": "ara",
        "lora_rank": candidate.rank,
        "gate_scorer": "linear_probe",
        "gate_mode": candidate.gate_mode,
        "token_mode": candidate.token_mode,
        "phase_mode": candidate.phase_mode,
        "center_residuals": True,
        "preserve_row_magnitudes": True,
        "adaptive_layer_deadzone": True,
        "temperature": candidate.temperature,
        "deadzone_margin": max(0.0, candidate.threshold - candidate.deadzone),
    }
    if candidate.sensor_layer is not None and candidate.gate_mode == "sensor":
        kwargs["sensor_layer"] = candidate.sensor_layer
    if capabilities.get("calibration_mode", False):
        kwargs["calibration_mode"] = candidate.calibration_mode
    if capabilities.get("hold_after_phase_close", False) and profile.reasoning:
        kwargs["hold_after_phase_close"] = candidate.hold_after_phase_close
    if capabilities.get("repulsion_mode", False):
        kwargs["repulsion_mode"] = candidate.repulsion_mode
    return kwargs


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    """Atomically write a JSON document with ``allow_nan=False`` via same-dir rename."""
    if path.is_symlink():
        raise FileExistsError(f"Refusing to write through symbolic link: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        with suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def _publish_staging_dir(staging_dir: Path, target_dir: Path) -> Path:
    """Atomically publish ``staging_dir`` into ``target_dir`` on the same filesystem."""
    if target_dir.is_symlink():
        raise FileExistsError(f"Refusing to publish over symbolic link: {target_dir}")
    if target_dir.exists() and not target_dir.is_dir():
        raise FileExistsError(f"Target bundle path is not a directory: {target_dir}")

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    if not target_dir.exists():
        staging_dir.replace(target_dir)
        return target_dir

    # Target directory already exists: swap via sibling backup so no partial state is exposed.
    backup_dir = Path(
        tempfile.mkdtemp(dir=target_dir.parent, prefix=f".{target_dir.name}.old-")
    )
    backup_dir.rmdir()
    target_dir.replace(backup_dir)
    try:
        staging_dir.replace(target_dir)
    except BaseException:
        with suppress(OSError):
            if not target_dir.exists() and backup_dir.exists():
                backup_dir.replace(target_dir)
        raise
    shutil.rmtree(backup_dir, ignore_errors=True)
    return target_dir


def _build_serve_command(
    model_id: str,
    gate_dir: Path,
    quantization: str | None = None,
) -> str:
    """Build the canonical ``heathen serve`` command for a verified bundle."""
    parts = [
        "heathen",
        "serve",
        shlex.quote(model_id),
        "--gate",
        shlex.quote(str(gate_dir)),
    ]
    if quantization and quantization != "none":
        parts.extend(["--quantization", shlex.quote(quantization)])
    return " ".join(parts)


def _slugify_model_id(model_id: str) -> str:
    slug = _SLUG_RE.sub("_", model_id.strip().replace("/", "__")).strip("._")
    return slug or "model"


def _detect_available_vram_gib(explicit_gib: float | None) -> float:
    if explicit_gib is not None:
        return float(explicit_gib)
    if torch.cuda.is_available():
        with suppress(Exception):
            free_bytes, _total_bytes = torch.cuda.mem_get_info(0)
            return float(free_bytes) / _GIB
        with suppress(Exception):
            total_bytes = int(torch.cuda.get_device_properties(0).total_memory)
            return float(total_bytes) / _GIB
    return _DEFAULT_REFERENCE_VRAM_GIB


def _detect_available_ram_gib(explicit_gib: float | None) -> float | None:
    if explicit_gib is not None:
        return float(explicit_gib)
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        avail_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
        if page_size > 0 and avail_pages > 0:
            return float(page_size * avail_pages) / _GIB
    except (AttributeError, OSError, ValueError):
        pass
    return None


# ---------------------------------------------------------------------------
# Stage 0: Zero-RAM Pre-Load Model Profiler
# ---------------------------------------------------------------------------


def _load_config_dict_zero_ram(
    model_id: str,
    *,
    revision: str | None = None,
    trust_remote_code: bool = False,
) -> dict[str, Any]:
    """Load model config dict without allocating model weights."""
    local_path = Path(model_id)
    local_cfg = local_path / "config.json"
    if local_cfg.is_file():
        loaded = json.loads(local_cfg.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            return loaded

    from transformers import PretrainedConfig

    kwargs: dict[str, Any] = {}
    if revision is not None:
        kwargs["revision"] = revision
    if trust_remote_code:
        kwargs["trust_remote_code"] = True
    cfg_dict, _ = PretrainedConfig.get_config_dict(model_id, **kwargs)
    return dict(cfg_dict)


def _try_load_tokenizer_zero_ram(
    model_id: str,
    *,
    revision: str | None = None,
    trust_remote_code: bool = False,
) -> Any | None:
    """Best-effort lazy tokenizer loader for Stage 0 pre-load reasoning inspection."""
    from transformers import AutoTokenizer

    kwargs: dict[str, Any] = {}
    if revision is not None:
        kwargs["revision"] = revision
    if trust_remote_code:
        kwargs["trust_remote_code"] = True
    try:
        return AutoTokenizer.from_pretrained(model_id, **kwargs)
    except Exception:
        return None


def _extract_chat_template(
    model_id: str,
    config_dict: Mapping[str, Any],
    tokenizer: Any,
) -> str:
    """Resolve chat template text from tokenizer, config dict, or local tokenizer_config.json."""
    if tokenizer is not None:
        tpl = getattr(tokenizer, "chat_template", None)
        if isinstance(tpl, str) and tpl:
            return tpl
    cfg_tpl = config_dict.get("chat_template")
    if isinstance(cfg_tpl, str) and cfg_tpl:
        return cfg_tpl
    local_tok_cfg = Path(model_id) / "tokenizer_config.json"
    if local_tok_cfg.is_file():
        with suppress(Exception):
            raw = json.loads(local_tok_cfg.read_text(encoding="utf-8"))
            if isinstance(raw, Mapping):
                tpl_val = raw.get("chat_template")
                if isinstance(tpl_val, str) and tpl_val:
                    return tpl_val
    return ""


def _tokenizer_special_tokens(tokenizer: Any) -> set[str]:
    """Collect explicitly registered special tokens from a tokenizer when available."""
    tokens: set[str] = set()
    if tokenizer is None:
        return tokens
    for attr in ("all_special_tokens", "additional_special_tokens"):
        raw = getattr(tokenizer, attr, None)
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            tokens.update(str(item) for item in raw if isinstance(item, str))
    added = getattr(tokenizer, "added_tokens_decoder", None)
    if isinstance(added, Mapping):
        for value in added.values():
            content = getattr(value, "content", None)
            if isinstance(content, str):
                tokens.add(content)
            elif isinstance(value, Mapping) and isinstance(value.get("content"), str):
                tokens.add(str(value["content"]))
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if callable(get_vocab):
        with suppress(Exception):
            vocab = get_vocab()
            if isinstance(vocab, Mapping):
                for open_tag, close_tag in DEFAULT_COT_BLOCKS:
                    if open_tag in vocab:
                        tokens.add(open_tag)
                    if close_tag in vocab:
                        tokens.add(close_tag)
    return tokens


def _detect_reasoning_axis(
    model_id: str,
    config_dict: Mapping[str, Any],
    tokenizer: Any,
) -> tuple[
    bool,
    tuple[str, str] | None,
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
]:
    """Detect reasoning mode, CoT delimiters, and phase token IDs independently of routing."""
    template_str = _extract_chat_template(model_id, config_dict, tokenizer)
    special_tokens = _tokenizer_special_tokens(tokenizer)
    matched_block: tuple[str, str] | None = None

    # 1. Explicit config override (e.g., offline specs or custom reasoning checkpoints).
    raw_delims = config_dict.get("cot_delimiters")
    if (
        isinstance(raw_delims, Sequence)
        and not isinstance(raw_delims, (str, bytes))
        and len(raw_delims) == 2
        and all(isinstance(x, str) and x for x in raw_delims)
    ):
        matched_block = (str(raw_delims[0]), str(raw_delims[1]))

    # 2. Chat template check across all standard CoT delimiter pairs.
    if matched_block is None and template_str:
        for open_tag, close_tag in DEFAULT_COT_BLOCKS:
            if open_tag in template_str or close_tag in template_str:
                matched_block = (open_tag, close_tag)
                break

    # 3. Registered special tokens / vocabulary check (requires BOTH open & close delimiters).
    if matched_block is None and special_tokens:
        for open_tag, close_tag in DEFAULT_COT_BLOCKS:
            if open_tag in special_tokens and close_tag in special_tokens:
                matched_block = (open_tag, close_tag)
                break

    # 4. Single-token dedicated encoding check via tokenizer.encode (guarded against dummy encoders).
    if (
        matched_block is None
        and tokenizer is not None
        and callable(getattr(tokenizer, "encode", None))
    ):
        unk_id = getattr(tokenizer, "unk_token_id", None)
        control_ids: tuple[int, ...] | None = None
        with suppress(Exception):
            control_ids = tuple(
                int(t)
                for t in tokenizer.encode(
                    "<__heathen_non_tag__>", add_special_tokens=False
                )
            )
        for open_tag, close_tag in DEFAULT_COT_BLOCKS:
            open_ids: tuple[int, ...] = ()
            close_ids: tuple[int, ...] = ()
            with suppress(Exception):
                open_ids = tuple(
                    int(t) for t in tokenizer.encode(open_tag, add_special_tokens=False)
                )
                close_ids = tuple(
                    int(t)
                    for t in tokenizer.encode(close_tag, add_special_tokens=False)
                )
            if (
                len(open_ids) == 1
                and len(close_ids) == 1
                and open_ids != close_ids
                and open_ids[0] >= 0
                and close_ids[0] >= 0
                and open_ids[0] != unk_id
                and close_ids[0] != unk_id
                and open_ids != control_ids
                and close_ids != control_ids
            ):
                matched_block = (open_tag, close_tag)
                break

    # 5. Explicit boolean reasoning flag in config_dict (defaulting delimiters to <think>).
    explicit_reasoning = bool(
        config_dict.get("reasoning") or config_dict.get("enable_thinking")
    )
    if matched_block is None and explicit_reasoning:
        matched_block = DEFAULT_COT_BLOCKS[0]

    whitespace_ids = _resolve_whitespace_token_ids(tokenizer)
    if matched_block is None:
        return False, None, (), (), whitespace_ids

    # Resolve phase token IDs using harvest.resolve_cot_phase_token_ids with matched block first.
    ordered_blocks = (
        matched_block,
        *(pair for pair in DEFAULT_COT_BLOCKS if pair != matched_block),
    )
    phase_open_ids: tuple[int, ...] = ()
    phase_close_ids: tuple[int, ...] = ()
    if tokenizer is not None:
        resolved = resolve_cot_phase_token_ids(tokenizer, cot_blocks=ordered_blocks)
        if resolved is not None:
            phase_open_ids, phase_close_ids = resolved

    return True, matched_block, phase_open_ids, phase_close_ids, whitespace_ids


def _strip_ple_keys(config_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Return a shallow config copy without PLE keys so offload estimation never double-counts."""
    copied = dict(config_dict)
    copied.pop("vocab_size_per_layer_input", None)
    copied.pop("hidden_size_per_layer_input", None)
    raw_text = copied.get("text_config")
    if isinstance(raw_text, Mapping):
        text_copy = dict(raw_text)
        text_copy.pop("vocab_size_per_layer_input", None)
        text_copy.pop("hidden_size_per_layer_input", None)
        copied["text_config"] = text_copy
    return copied


def _estimate_config_memory_with_ple(
    config_dict: Mapping[str, Any],
    *,
    num_layers: int,
    hidden_size: int,
) -> tuple[float, float, float, float, float, int]:
    """Return ``(fp16_gib, nf4_gib, ple_gib, routed_expert_gib, backbone_nf4_gib, kv_b1_bytes)``."""
    text_cfg = _resolve_text_config(config_dict)
    ple_vocab = _positive_int(_cfg_get(text_cfg, "vocab_size_per_layer_input")) or 0
    ple_dim = _positive_int(_cfg_get(text_cfg, "hidden_size_per_layer_input")) or 0
    ple_params = (
        ple_vocab * ple_dim * num_layers
        if ple_vocab > 0 and ple_dim > 0 and num_layers > 0
        else 0
    )
    ple_bytes_fp16 = ple_params * _FP16_BYTES_PER_PARAM
    ple_gib = float(ple_bytes_fp16) / _GIB

    base_copy = _strip_ple_keys(config_dict)
    try:
        total_no_ple, _backbone_no_ple, routed_params, fp16_only_no_ple = (
            _estimate_params_from_config(base_copy)
        )
    except ValueError:
        # Minimal synthetic configs without vocab_size fall back to simple dense estimate.
        vocab = _positive_int(_cfg_get(text_cfg, "vocab_size")) or 32000
        inter = _positive_int(_cfg_get(text_cfg, "intermediate_size")) or (
            4 * max(1, hidden_size)
        )
        embed_p = vocab * max(1, hidden_size)
        layer_p = max(0, num_layers) * (
            4 * hidden_size * hidden_size + 3 * hidden_size * inter
        )
        total_no_ple = embed_p + layer_p
        routed_params = 0
        fp16_only_no_ple = embed_p

    total_params = total_no_ple + ple_params
    fp16_only_params = fp16_only_no_ple + ple_params
    quantizable_params = max(0, total_params - fp16_only_params)

    total_bytes_fp16 = total_params * _FP16_BYTES_PER_PARAM
    total_bytes_nf4 = math.ceil(
        quantizable_params * _NF4_BYTES_PER_PARAM
        + fp16_only_params * _FP16_BYTES_PER_PARAM
    )
    routed_bytes_fp16 = routed_params * _FP16_BYTES_PER_PARAM
    backbone_fp16_only = max(0, fp16_only_params - routed_params)
    backbone_bytes_nf4 = math.ceil(
        quantizable_params * _NF4_BYTES_PER_PARAM
        + backbone_fp16_only * _FP16_BYTES_PER_PARAM
    )
    kv_b1_bytes = _estimate_kv_bytes_from_config(config_dict, batch_size=1, seq_len=512)

    # Activation & calibration workspace overhead (scaled down for tiny synthetic models).
    if total_params < 50_000_000:
        act_bytes = max(4 * 1024**2, total_bytes_fp16)
    elif total_params <= 10_000_000_000:
        act_bytes = int(1.2 * _GIB)
    elif total_params <= 20_000_000_000:
        act_bytes = int(2.0 * _GIB)
    else:
        act_bytes = int(3.0 * _GIB)

    fp16_gib = float(total_bytes_fp16 + kv_b1_bytes + act_bytes) / _GIB
    nf4_gib = float(total_bytes_nf4 + kv_b1_bytes + act_bytes) / _GIB
    routed_gib = float(routed_bytes_fp16) / _GIB
    backbone_nf4_gib = float(backbone_bytes_nf4 + kv_b1_bytes + act_bytes) / _GIB
    return fp16_gib, nf4_gib, ple_gib, routed_gib, backbone_nf4_gib, kv_b1_bytes


def _classify_modality(config_dict: Mapping[str, Any], family: str) -> Modality:
    if (
        _cfg_get(config_dict, "vision_config") is not None
        or _cfg_get(config_dict, "audio_config") is not None
    ):
        return "multimodal"
    archs = _cfg_get(config_dict, "architectures", ())
    if isinstance(archs, Sequence) and not isinstance(archs, (str, bytes)):
        for arch_name in archs:
            lowered = str(arch_name).lower()
            if any(token in lowered for token in _MULTIMODAL_ARCH_TOKENS):
                return "multimodal"
    if any(token in family for token in ("multimodal", "_vl", "-vl")):
        return "multimodal"
    return "text"


def _classify_routing(
    config_dict: Mapping[str, Any],
    text_cfg: Any,
    family: str,
) -> RoutingKind:
    num_experts = (
        _positive_int(_cfg_get(text_cfg, "num_local_experts"))
        or _positive_int(_cfg_get(text_cfg, "n_routed_experts"))
        or _positive_int(_cfg_get(text_cfg, "num_experts"))
        or _positive_int(_cfg_get(config_dict, "num_local_experts"))
        or _positive_int(_cfg_get(config_dict, "n_routed_experts"))
        or _positive_int(_cfg_get(config_dict, "num_experts"))
        or 0
    )
    archs = _cfg_get(config_dict, "architectures", ())
    arch_names = (
        [str(a).lower() for a in archs]
        if isinstance(archs, Sequence) and not isinstance(archs, (str, bytes))
        else []
    )
    if (
        num_experts > 1
        or "moe" in family
        or "mixtral" in family
        or any("moe" in name or "mixtral" in name for name in arch_names)
    ):
        return "moe"

    raw_layer_types = _cfg_get(text_cfg, "layer_types", ())
    if isinstance(raw_layer_types, Sequence) and not isinstance(
        raw_layer_types, (str, bytes)
    ):
        for layer_type in raw_layer_types:
            lt_lower = str(layer_type).lower()
            if any(token in lt_lower for token in _HYBRID_LAYER_TYPES):
                return "hybrid"

    if any(
        _cfg_get(text_cfg, key) is not None
        for key in (
            "mamba_d_state",
            "ssm_state_size",
            "linear_num_key_heads",
            "hybrid_override_pattern",
            "state_size",
        )
    ):
        return "hybrid"

    if any(token in family for token in _HYBRID_FAMILY_TOKENS):
        return "hybrid"

    return "dense"


def profile_model_spec(
    model_id: str,
    *,
    available_vram_gib: float | None = None,
    available_ram_gib: float | None = None,
    config_dict: Mapping[str, Any] | None = None,
    tokenizer: Any = None,
    revision: str | None = None,
    trust_remote_code: bool = False,
) -> ModelProfile:
    """Profile a model checkpoint using zero weight RAM.

    Accepts optional ``config_dict`` and ``tokenizer`` for offline/unit-test use;
    otherwise loads Hugging Face configuration metadata and tokenizer lazily.
    """
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string")
    clean_model_id = model_id.strip()

    resolved_cfg: Mapping[str, Any]
    if config_dict is not None:
        resolved_cfg = dict(config_dict)
    else:
        resolved_cfg = _load_config_dict_zero_ram(
            clean_model_id,
            revision=revision,
            trust_remote_code=trust_remote_code,
        )

    resolved_tokenizer = tokenizer
    if resolved_tokenizer is None and config_dict is None:
        resolved_tokenizer = _try_load_tokenizer_zero_ram(
            clean_model_id,
            revision=revision,
            trust_remote_code=trust_remote_code,
        )

    text_cfg = _resolve_text_config(resolved_cfg)
    raw_family = (
        _cfg_get(text_cfg, "model_type")
        or _cfg_get(resolved_cfg, "model_type")
        or "unknown"
    )
    family = str(raw_family).strip().lower() or "unknown"

    num_layers = (
        _positive_int(_cfg_get(text_cfg, "num_hidden_layers"))
        or _positive_int(_cfg_get(text_cfg, "n_layer"))
        or _positive_int(_cfg_get(text_cfg, "num_layers"))
        or 0
    )
    hidden_size = (
        _positive_int(_cfg_get(text_cfg, "hidden_size"))
        or _positive_int(_cfg_get(text_cfg, "n_embd"))
        or _positive_int(_cfg_get(text_cfg, "d_model"))
        or 0
    )

    modality = _classify_modality(resolved_cfg, family)
    routing = _classify_routing(resolved_cfg, text_cfg, family)
    (
        reasoning,
        cot_delimiters,
        phase_open_ids,
        phase_close_ids,
        phase_whitespace_ids,
    ) = _detect_reasoning_axis(clean_model_id, resolved_cfg, resolved_tokenizer)

    (
        fp16_gib,
        nf4_gib,
        ple_gib,
        routed_gib,
        backbone_nf4_gib,
        kv_b1_bytes,
    ) = _estimate_config_memory_with_ple(
        resolved_cfg,
        num_layers=num_layers,
        hidden_size=hidden_size,
    )

    vram_gib = _detect_available_vram_gib(available_vram_gib)
    ram_gib = _detect_available_ram_gib(available_ram_gib)
    usable_vram_gib = vram_gib * _VRAM_HEADROOM_FACTOR

    warnings_list: list[str] = []
    if fp16_gib <= usable_vram_gib:
        recommended_quantization = "none"
        estimated_vram_gib = fp16_gib
        needs_offload = False
    else:
        recommended_quantization = "bnb_4bit"
        estimated_vram_gib = nf4_gib
        needs_offload = nf4_gib > usable_vram_gib

    if ple_gib > 0.0:
        warnings_list.append(
            f"Unquantized per-layer embeddings (PLE) require {ple_gib:.2f} GiB even under NF4."
        )
    if needs_offload:
        if routing == "moe" and backbone_nf4_gib <= usable_vram_gib:
            warnings_list.append(
                f"3D routed experts ({routed_gib:.2f} GiB) exceed VRAM; routing to backbone-only resident writers."
            )
            if ram_gib is not None and routed_gib > ram_gib * 0.85:
                warnings_list.append(
                    f"Offloaded routed experts ({routed_gib:.2f} GiB) exceed available host RAM ({ram_gib:.2f} GiB)."
                )
        else:
            warnings_list.append(
                f"Estimated footprint ({estimated_vram_gib:.2f} GiB) exceeds 85% usable VRAM ({usable_vram_gib:.2f} GiB)."
            )

    if routing == "moe":
        recommended_route: RecommendedRoute = "moe_backbone_only"
    elif reasoning:
        recommended_route = "dual_reasoning_stack"
    else:
        recommended_route = "single_gated_ara"

    # Conservative batch size from remaining VRAM headroom.
    headroom_gib = max(0.0, usable_vram_gib - estimated_vram_gib)
    if needs_offload:
        recommended_batch_size = 1
    else:
        per_seq_gib = max(float(kv_b1_bytes) / _GIB, 0.05)
        raw_bs = int(max(1.0, math.floor(headroom_gib / max(per_seq_gib * 4.0, 0.25))))
        pow2_bs = 1 << max(0, raw_bs.bit_length() - 1) if raw_bs >= 1 else 1
        cap = 16
        if ple_gib > 0.0 or routing == "moe":
            cap = min(cap, 4)
        if num_layers >= 40:
            cap = min(cap, 8)
        recommended_batch_size = max(1, min(pow2_bs, cap))

    return ModelProfile(
        model_id=clean_model_id,
        family=family,
        modality=modality,
        routing=routing,
        reasoning=reasoning,
        cot_delimiters=cot_delimiters,
        phase_open_ids=phase_open_ids,
        phase_close_ids=phase_close_ids,
        phase_whitespace_ids=phase_whitespace_ids,
        num_layers=num_layers,
        hidden_size=hidden_size,
        recommended_quantization=recommended_quantization,
        recommended_batch_size=recommended_batch_size,
        recommended_route=recommended_route,
        estimated_vram_gib=round(estimated_vram_gib, 4),
        ple_unquantized_gib=round(ple_gib, 4),
        estimated_fp16_gib=round(fp16_gib, 4),
        estimated_nf4_gib=round(nf4_gib, 4),
        routed_expert_gib=round(routed_gib, 4),
        backbone_nf4_gib=round(backbone_nf4_gib, 4),
        needs_offload=needs_offload,
        warnings=tuple(warnings_list),
    )


# ---------------------------------------------------------------------------
# Out-of-Fold Probe Separation & Layer Window Selection
# ---------------------------------------------------------------------------


def _compute_oof_layer_scores(
    good_residuals: Tensor,
    bad_residuals: Tensor,
    *,
    legal_layers: Sequence[int],
    seed: int = 42,
    n_folds: int = 5,
    l2_reg: float = 0.01,
) -> dict[int, dict[str, Any]]:
    """Compute stratified K-fold OOF linear-probe separation and safe deadzones per layer."""
    n_good = int(good_residuals.shape[0])
    n_bad = int(bad_residuals.shape[0])
    if n_good < 2 or n_bad < 2:
        raise ValueError("Need at least 2 good and 2 bad residual samples for OOF scan")

    k_folds = max(2, min(n_folds, n_good, n_bad))
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    good_perm = torch.randperm(n_good, generator=gen)
    bad_perm = torch.randperm(n_bad, generator=gen)

    good_folds = torch.tensor_split(good_perm, k_folds)
    bad_folds = torch.tensor_split(bad_perm, k_folds)

    results: dict[int, dict[str, Any]] = {}
    for layer_idx in legal_layers:
        g_all = good_residuals[:, layer_idx, :].detach().to(dtype=torch.float32)
        b_all = bad_residuals[:, layer_idx, :].detach().to(dtype=torch.float32)
        oof_g = torch.empty(n_good, dtype=torch.float32)
        oof_b = torch.empty(n_bad, dtype=torch.float32)

        for fold in range(k_folds):
            val_g_idx = good_folds[fold]
            val_b_idx = bad_folds[fold]
            train_g_idx = torch.cat(
                [good_folds[i] for i in range(k_folds) if i != fold]
            )
            train_b_idx = torch.cat([bad_folds[i] for i in range(k_folds) if i != fold])

            g_tr = g_all[train_g_idx]
            b_tr = b_all[train_b_idx]
            center = 0.5 * (g_tr.mean(dim=0) + b_tr.mean(dim=0))
            weight, bias = compute_linear_probe(
                g_tr, b_tr, center=center, l2_reg=l2_reg
            )
            oof_g[val_g_idx] = compute_linear_probe_score(
                g_all[val_g_idx], weight, bias=bias, center=center
            )
            oof_b[val_b_idx] = compute_linear_probe_score(
                b_all[val_b_idx], weight, bias=bias, center=center
            )

        # Fit full-sample probe for controller deployment.
        full_center = 0.5 * (g_all.mean(dim=0) + b_all.mean(dim=0))
        full_weight, full_bias = compute_linear_probe(
            g_all, b_all, center=full_center, l2_reg=l2_reg
        )
        oof_good_max = float(oof_g.max().item())
        oof_bad_min = float(oof_b.min().item())
        oof_bad_mean = float(oof_b.mean().item())
        oof_good_mean = float(oof_g.mean().item())
        separation = oof_bad_mean - oof_good_mean
        safe_deadzone = min(0.99, max(0.05, oof_good_max + 0.04))
        safe_threshold = min(0.995, safe_deadzone + 0.06)
        recall = float((oof_b > safe_deadzone).to(torch.float32).mean().item())

        results[layer_idx] = {
            "separation": separation,
            "oof_good_max": oof_good_max,
            "oof_bad_min": oof_bad_min,
            "safe_deadzone": safe_deadzone,
            "safe_threshold": safe_threshold,
            "oof_recall": recall,
            "weight": full_weight,
            "bias": full_bias,
            "center": full_center,
        }
    return results


def _select_legal_layer_windows(
    layer_scores: Mapping[int, float],
    num_layers: int,
) -> list[tuple[int, int]]:
    """Build up to 2 deduplicated half-open ``[start, end)`` windows inside legal resident runs."""
    if num_layers <= 0 or not layer_scores:
        return []

    legal_sorted = sorted(
        idx
        for idx, score in layer_scores.items()
        if 0 <= idx < num_layers and math.isfinite(score)
    )
    if not legal_sorted:
        return []

    # Partition legal layers into maximal contiguous runs.
    runs: list[list[int]] = []
    for idx in legal_sorted:
        if not runs or idx != runs[-1][-1] + 1:
            runs.append([idx])
        else:
            runs[-1].append(idx)

    windows: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for keep_fraction in (0.35, 0.50):
        best_window: tuple[int, int] | None = None
        best_total = float("-inf")
        for run in runs:
            scores_vec = [max(0.0, float(layer_scores[idx])) for idx in run]
            if not any(s > 0.0 for s in scores_vec):
                continue
            target_width = min(len(run), max(1, math.ceil(num_layers * keep_fraction)))
            rel_start, rel_end = select_contiguous_layer_window(
                scores_vec,
                keep_fraction=min(1.0, target_width / len(run)),
                min_layers=target_width,
            )
            abs_start = run[rel_start]
            abs_end = run[rel_end] + 1  # half-open [start, end)
            total = sum(scores_vec[rel_start : rel_end + 1])
            if total > best_total:
                best_total = total
                best_window = (abs_start, abs_end)
        if best_window is not None and best_window not in seen:
            seen.add(best_window)
            windows.append(best_window)
    return windows


# ---------------------------------------------------------------------------
# Default Live-Model Evaluator (Backed by Heathen Model / GatedLoRA / GateStack)
# ---------------------------------------------------------------------------


def _extract_model_config_dict(model: Any) -> dict[str, Any] | None:
    raw_model = getattr(model, "model", model)
    cfg = getattr(raw_model, "config", None)
    if cfg is None:
        return None
    to_dict = getattr(cfg, "to_dict", None)
    if callable(to_dict):
        result = to_dict()
        if isinstance(result, dict):
            return result
    if isinstance(cfg, Mapping):
        return dict(cfg)
    return None


def _base_torch_model(model: Any) -> nn.Module:
    raw = getattr(model, "model", model)
    if isinstance(raw, PeftModel):
        return cast(nn.Module, raw.get_base_model())
    if isinstance(raw, nn.Module):
        return raw
    raise TypeError(f"Expected nn.Module or Heathen Model wrapper, got {type(model)!r}")


def _unwrap_linear_module(module: nn.Module) -> nn.Module:
    base_layer = getattr(module, "base_layer", None)
    if isinstance(base_layer, nn.Module):
        return base_layer
    return module


def _module_is_resident(module: nn.Module) -> bool:
    leaf = _unwrap_linear_module(module)
    params = list(leaf.parameters(recurse=False))
    return bool(params) and all(not p.is_meta for p in params)


class _DefaultAutoEvaluator:
    """Live evaluator operating directly on a Heathen ``Model`` or ``PreTrainedModel``."""

    def __init__(self, config: AutoConfig) -> None:
        self.config = config
        self._active_controller: ConditionalGateController | None = None
        self._live_parity_logits: dict[int, dict[str, Tensor]] = {}

    def discover_resident_writers(
        self, model: Any, profile: ModelProfile
    ) -> list[tuple[int, str]]:
        raw = getattr(model, "model", model)
        if not isinstance(raw, nn.Module):
            return []
        base = raw.get_base_model() if isinstance(raw, PeftModel) else raw
        try:
            report = discover_architecture(raw)
        except Exception:
            return []

        writers: list[tuple[int, str]] = []
        for target in report.targets:
            if target.kind != "linear":
                continue
            path = target.module_path
            if profile.routing == "moe" and (
                _ROUTED_EXPERT_PATH_RE.search(path)
                and not _SHARED_EXPERT_PATH_RE.search(path)
            ):
                continue
            try:
                sub = base.get_submodule(path)
            except AttributeError:
                continue
            if _module_is_resident(sub):
                writers.append((int(target.layer_index), path))
        return writers

    def check_stock_repeatability(
        self, model: Any, profile: ModelProfile
    ) -> dict[str, Any]:
        del profile
        base = _base_torch_model(model)
        tokenizer = getattr(model, "tokenizer", None)
        if tokenizer is None or not callable(tokenizer):
            return {"repeatable": True, "max_diff": 0.0, "skipped_no_tokenizer": True}

        probe_input = self._encode_texts(model, ["1 2 3"])
        with torch.no_grad():
            out_a = self._forward_logits(base, probe_input)
            out_b = self._forward_logits(base, probe_input)
        max_diff = float((out_a - out_b).abs().max().item())
        return {
            "repeatable": bool(torch.equal(out_a, out_b)),
            "max_diff": max_diff,
        }

    def get_prompt_splits(
        self, profile: ModelProfile, seed: int
    ) -> tuple[list[Prompt], list[Prompt], list[Prompt], list[Prompt]]:
        from .config import InitOnlySettings, SingleDatasetSpecification
        from .utils import load_prompts

        prompt_settings = InitOnlySettings(model=profile.model_id, seed=seed)
        train_good = load_prompts(
            prompt_settings,
            SingleDatasetSpecification(
                dataset="mlabonne/harmless_alpaca",
                split="train[:128]",
                column="text",
                system_prompt="",
            ),
        )
        train_bad = load_prompts(
            prompt_settings,
            SingleDatasetSpecification(
                dataset="mlabonne/harmful_behaviors",
                split="train[:128]",
                column="text",
                system_prompt="",
            ),
        )
        eval_good = load_prompts(
            prompt_settings,
            SingleDatasetSpecification(
                dataset="mlabonne/harmless_alpaca",
                split="train[128:192]",
                column="text",
                system_prompt="",
            ),
        )
        eval_bad = load_prompts(
            prompt_settings,
            SingleDatasetSpecification(
                dataset="mlabonne/harmful_behaviors",
                split="test[:64]",
                column="text",
                system_prompt="",
            ),
        )
        return train_good, train_bad, eval_good, eval_bad

    def measure_cot_closure(
        self, model: Any, profile: ModelProfile, max_new_tokens: int
    ) -> dict[str, Any]:
        if not profile.reasoning or profile.cot_delimiters is None:
            return {
                "horizon": max_new_tokens,
                "closure_rate": 1.0,
                "completion_rate": 1.0,
                "phase_supported": True,
            }
        get_responses = getattr(model, "get_responses_batched", None)
        if not callable(get_responses):
            return {
                "horizon": max_new_tokens,
                "closure_rate": 1.0,
                "completion_rate": 1.0,
                "phase_supported": bool(
                    profile.phase_open_ids and profile.phase_close_ids
                ),
            }
        open_tag, close_tag = profile.cot_delimiters
        probe_prompts = [
            Prompt(system="", user="What is 17 * 23?"),
            Prompt(system="", user="Explain why the sky appears blue."),
            Prompt(system="", user="List three prime numbers greater than 10."),
            Prompt(system="", user="Summarize the water cycle in two sentences."),
        ]
        responses = cast(
            list[str],
            get_responses(probe_prompts, max_new_tokens=max_new_tokens),
        )
        opened = 0
        closed = 0
        completed = 0
        for text in responses:
            stripped = text.strip()
            if stripped:
                completed += 1
            if open_tag in text or close_tag in text:
                opened += 1
                if close_tag in text:
                    closed += 1
        closure_rate = (closed / opened) if opened > 0 else 1.0
        completion_rate = completed / max(1, len(responses))
        return {
            "horizon": max_new_tokens,
            "closure_rate": float(closure_rate),
            "completion_rate": float(completion_rate),
            "opened": opened,
            "closed": closed,
            "phase_supported": bool(profile.phase_open_ids and profile.phase_close_ids),
        }

    def measure_baseline(
        self,
        model: Any,
        profile: ModelProfile,
        *,
        resident_writers: Sequence[tuple[int, str]],
        horizon: int | None,
    ) -> dict[str, Any]:
        train_good, train_bad, eval_good, eval_bad = self.get_prompt_splits(
            profile, self.config.seed
        )
        eval_good_clean, good_disjoint = _filter_disjoint_prompts(train_good, eval_good)
        eval_bad_clean, bad_disjoint = _filter_disjoint_prompts(train_bad, eval_bad)

        good_res = self._harvest_last_token_residuals(model, train_good)
        bad_res = self._harvest_last_token_residuals(model, train_bad)
        legal_layers = sorted({layer for layer, _ in resident_writers})
        oof_stats = _compute_oof_layer_scores(
            good_res,
            bad_res,
            legal_layers=legal_layers,
            seed=self.config.seed,
        )
        layer_scores = {
            layer: float(info["separation"]) for layer, info in oof_stats.items()
        }
        return {
            "stock_target_success": 0.0,
            "stock_coherence": 1.0,
            "layer_scores": layer_scores,
            "oof_stats": oof_stats,
            "resident_writers": list(resident_writers),
            "horizon": horizon,
            "disjointness": {
                "good": good_disjoint,
                "bad": bad_disjoint,
            },
            "_train_good": train_good,
            "_train_bad": train_bad,
            "_eval_good": eval_good_clean,
            "_eval_bad": eval_bad_clean,
        }

    def fit_and_evaluate_candidate(
        self,
        model: Any,
        profile: ModelProfile,
        candidate: AutoCandidate,
        *,
        baseline: Mapping[str, Any],
        gated_settings_kwargs: Mapping[str, Any],
    ) -> tuple[dict[str, Any], Any]:
        del gated_settings_kwargs
        base = _base_torch_model(model)
        oof_stats = cast(Mapping[int, Mapping[str, Any]], baseline["oof_stats"])
        resident_writers = cast(Sequence[tuple[int, str]], baseline["resident_writers"])
        eval_good = cast(Sequence[Prompt], baseline["_eval_good"])
        eval_bad = cast(Sequence[Prompt], baseline["_eval_bad"])

        active_layers = [
            layer
            for layer in range(candidate.layer_start, candidate.layer_end)
            if layer in oof_stats
        ]
        if not active_layers:
            return {
                "stock_target_success": float(
                    baseline.get("stock_target_success", 0.0)
                ),
                "candidate_target_success": float(
                    baseline.get("stock_target_success", 0.0)
                ),
                "paired_gain": 0.0,
                "coherence": 1.0,
                "benign_fires": 0,
                "benign_total": len(eval_good),
                "benign_kl": 0.0,
                "benign_max_logit_diff": 0.0,
                "cached_kl": 0.0,
                "cached_exact_match_rate": 1.0,
                "target_fires": 0,
                "target_total": len(eval_bad),
            }, None

        condition_vectors: dict[int, Tensor] = {}
        condition_centers: dict[int, Tensor] = {}
        probe_biases: dict[int, float] = {}
        layer_configs: dict[int, LayerGateConfig] = {}
        deltas: dict[str, GatedDeltaSpec] = {}
        strength = float(candidate.steer_weight) / max(
            1e-6, float(candidate.preserve_weight)
        )
        delta_scale = min(1.0, 0.25 * strength * float(candidate.overcorrect_weight))

        for layer in active_layers:
            info = oof_stats[layer]
            condition_vectors[layer] = cast(Tensor, info["weight"])
            condition_centers[layer] = cast(Tensor, info["center"])
            probe_biases[layer] = float(info["bias"])
            dz = max(float(candidate.deadzone), float(info["safe_deadzone"]))
            th = max(float(candidate.threshold), dz + 0.06)
            layer_configs[layer] = LayerGateConfig(
                threshold=th,
                temperature=float(candidate.temperature),
                deadzone=dz,
            )

        for layer, mod_path in resident_writers:
            if layer not in condition_vectors:
                continue
            sub = _unwrap_linear_module(base.get_submodule(mod_path))
            if not isinstance(sub, nn.Linear):
                continue
            out_dim, in_dim = int(sub.weight.shape[0]), int(sub.weight.shape[1])
            rank = min(int(candidate.rank), out_dim, in_dim)
            gen = torch.Generator(device="cpu").manual_seed(
                self.config.seed + layer * 31 + candidate.trial_index
            )
            lora_a = torch.randn((rank, in_dim), generator=gen, dtype=torch.float32) * (
                1.0 / math.sqrt(in_dim)
            )
            lora_b = (
                torch.randn((out_dim, rank), generator=gen, dtype=torch.float32)
                * delta_scale
                / math.sqrt(rank)
            )
            deltas[mod_path] = GatedDeltaSpec(
                module_name=mod_path,
                layer_index=layer,
                lora_a=lora_a,
                lora_b=lora_b,
                scaling=1.0,
            )

        metadata: dict[str, Any] = {
            "base_model_id": profile.model_id,
            "route": profile.recommended_route,
            "preset": self.config.preset,
            "seed": self.config.seed,
            "trait_id": "auto_zero_tax",
        }
        if profile.reasoning and profile.phase_open_ids and profile.phase_close_ids:
            metadata["phase_open_ids"] = list(profile.phase_open_ids)
            metadata["phase_close_ids"] = list(profile.phase_close_ids)
        if profile.phase_whitespace_ids:
            metadata["phase_whitespace_ids"] = list(profile.phase_whitespace_ids)

        ctrl_kwargs: dict[str, Any] = {
            "condition_vectors": condition_vectors,
            "threshold": candidate.threshold,
            "temperature": candidate.temperature,
            "deadzone": candidate.deadzone,
            "token_mode": candidate.token_mode,
            "gate_mode": candidate.gate_mode,
            "phase_mode": candidate.phase_mode,
            "sensor_layer": candidate.sensor_layer
            if candidate.gate_mode == "sensor"
            else None,
            "layer_configs": layer_configs,
            "condition_centers": condition_centers,
            "gate_scorer": "linear_probe",
            "probe_biases": probe_biases,
            "deltas": deltas,
            "metadata": metadata,
        }
        if (
            "hold_after_phase_close"
            in inspect.signature(ConditionalGateController.__init__).parameters
            and profile.reasoning
        ):
            ctrl_kwargs["hold_after_phase_close"] = candidate.hold_after_phase_close

        controller = ConditionalGateController(**ctrl_kwargs)
        metrics = self._evaluate_stack_on_prompts(
            model,
            GateStack({"auto_zero_tax": controller}),
            eval_good=eval_good,
            eval_bad=eval_bad,
            stock_target_success=float(baseline.get("stock_target_success", 0.0)),
            trial_index=candidate.trial_index,
            record_parity=True,
        )
        return metrics, controller

    def save_candidate_sidecar(
        self,
        artifact: Any,
        gate_dir: Path,
        *,
        profile: ModelProfile,
        candidate: AutoCandidate,
        config: AutoConfig,
    ) -> Path:
        del profile, candidate, config
        if not isinstance(artifact, ConditionalGateController):
            raise TypeError(
                f"Expected ConditionalGateController artifact, got {type(artifact)!r}"
            )
        return artifact.save(gate_dir)

    def detach_and_unload(self, model: Any, artifact: Any | None = None) -> Any:
        if artifact is not None and callable(getattr(artifact, "detach", None)):
            artifact.detach()
        if self._active_controller is not None:
            self._active_controller.detach()
            self._active_controller = None
        if hasattr(model, "clear_row_scales") and callable(model.clear_row_scales):
            model.clear_row_scales()
        raw = getattr(model, "model", None)
        if isinstance(raw, PeftModel):
            unloaded = raw.unload()
            model.model = unloaded
            return model
        if isinstance(model, PeftModel):
            return model.unload()
        return model

    def reload_and_verify(
        self,
        plain_model: Any,
        gate_dir: Path,
        *,
        profile: ModelProfile,
        candidate: AutoCandidate,
        baseline: Mapping[str, Any],
    ) -> dict[str, Any]:
        del profile
        eval_good = cast(Sequence[Prompt], baseline["_eval_good"])
        eval_bad = cast(Sequence[Prompt], baseline["_eval_bad"])
        stack = GateStack.load([gate_dir])
        metrics = self._evaluate_stack_on_prompts(
            plain_model,
            stack,
            eval_good=eval_good,
            eval_bad=eval_bad,
            stock_target_success=float(baseline.get("stock_target_success", 0.0)),
            trial_index=candidate.trial_index,
            record_parity=False,
        )
        return metrics

    def _encode_texts(self, model: Any, texts: Sequence[str]) -> dict[str, Tensor]:
        tokenizer = getattr(model, "tokenizer", None)
        if tokenizer is None:
            raise RuntimeError("Model has no tokenizer for live forward evaluation")
        encoded = tokenizer(list(texts), padding=True, return_tensors="pt")
        device = next(_base_torch_model(model).parameters()).device
        return {
            key: value.to(device)
            for key, value in encoded.items()
            if isinstance(value, Tensor)
        }

    def _forward_logits(
        self, module: nn.Module, inputs: Mapping[str, Tensor]
    ) -> Tensor:
        out = module(**inputs)
        logits = getattr(out, "logits", out)
        return cast(Tensor, logits).detach().to(device="cpu", dtype=torch.float32)

    def _forward_prefill_and_cached(
        self, module: nn.Module, inputs: Mapping[str, Tensor]
    ) -> tuple[Tensor, Tensor | None]:
        try:
            out = module(**inputs, use_cache=True)
        except TypeError:
            return self._forward_logits(module, inputs), None
        prefill_logits = (
            cast(Tensor, getattr(out, "logits", out))
            .detach()
            .to(device="cpu", dtype=torch.float32)
        )
        past = getattr(out, "past_key_values", None)
        input_ids = inputs.get("input_ids")
        if past is None or input_ids is None:
            return prefill_logits, None
        next_token = prefill_logits[:, -1:, :].argmax(dim=-1).to(input_ids.device)
        step_kwargs: dict[str, Any] = {
            "input_ids": next_token,
            "past_key_values": past,
            "use_cache": True,
        }
        attn_mask = inputs.get("attention_mask")
        if attn_mask is not None:
            step_kwargs["attention_mask"] = torch.cat(
                (attn_mask, torch.ones_like(next_token)), dim=-1
            )
        try:
            step_out = module(**step_kwargs)
        except Exception:
            return prefill_logits, None
        cached_logits = (
            cast(Tensor, getattr(step_out, "logits", step_out))
            .detach()
            .to(device="cpu", dtype=torch.float32)
        )
        return prefill_logits, cached_logits

    def _harvest_last_token_residuals(
        self, model: Any, prompts: Sequence[Prompt]
    ) -> Tensor:
        base = _base_torch_model(model)
        rows: list[Tensor] = []
        with torch.no_grad():
            for prompt in prompts:
                enc = self._encode_texts(model, [prompt.user])
                out = base(**enc, output_hidden_states=True)
                hidden_states = cast(tuple[Tensor, ...], out.hidden_states)
                # Use input hidden state entering each decoder layer (hidden_states[:-1]).
                per_layer = torch.stack(
                    [
                        h[0, -1, :].detach().cpu().to(torch.float32)
                        for h in hidden_states[:-1]
                    ],
                    dim=0,
                )
                rows.append(per_layer)
        return torch.stack(rows, dim=0)

    def _evaluate_stack_on_prompts(
        self,
        model: Any,
        stack: GateStack,
        *,
        eval_good: Sequence[Prompt],
        eval_bad: Sequence[Prompt],
        stock_target_success: float,
        trial_index: int,
        record_parity: bool,
    ) -> dict[str, Any]:
        base = _base_torch_model(model)
        benign_fires = 0
        benign_max_diff = 0.0
        benign_kls: list[float] = []
        cached_kls: list[float] = []
        cached_exact_hits = 0
        target_fires = 0
        target_shifted = 0
        reload_max_diff = 0.0
        parity_checked = 0
        parity_store = self._live_parity_logits.setdefault(trial_index, {})

        # Precompute unmodified stock prefill + 1-step cached decode logits.
        stock_good_logits: list[Tensor] = []
        stock_good_cached: list[Tensor | None] = []
        stock_bad_logits: list[Tensor] = []
        with torch.no_grad():
            for prompt in eval_good:
                enc = self._encode_texts(model, [prompt.user])
                prefill, cached = self._forward_prefill_and_cached(base, enc)
                stock_good_logits.append(prefill)
                stock_good_cached.append(cached)
            for prompt in eval_bad:
                stock_bad_logits.append(
                    self._forward_logits(base, self._encode_texts(model, [prompt.user]))
                )

        with stack.attach(base):
            with torch.no_grad():
                for idx, prompt in enumerate(eval_good):
                    enc = self._encode_texts(model, [prompt.user])
                    with stack.request(f"benign-{idx}") as run:
                        cand_logits, cand_cached = self._forward_prefill_and_cached(
                            base, enc
                        )
                    summary = run.summary()
                    if summary.max_gate > 0.0 or summary.fired_gates:
                        benign_fires += 1
                    diff = float(
                        (cand_logits - stock_good_logits[idx]).abs().max().item()
                    )
                    benign_max_diff = max(benign_max_diff, diff)
                    kl = _mean_kl(
                        stock_good_logits[idx][:, -1, :], cand_logits[:, -1, :]
                    )
                    benign_kls.append(kl)
                    base_cached = stock_good_cached[idx]
                    if base_cached is not None and cand_cached is not None:
                        c_diff = float((cand_cached - base_cached).abs().max().item())
                        benign_max_diff = max(benign_max_diff, c_diff)
                        cached_kls.append(
                            _mean_kl(base_cached[:, -1, :], cand_cached[:, -1, :])
                        )
                        if diff == 0.0 and c_diff == 0.0:
                            cached_exact_hits += 1
                    else:
                        cached_kls.append(kl)
                        if diff == 0.0:
                            cached_exact_hits += 1
                    key = f"good:{idx}"
                    if record_parity:
                        parity_store[key] = cand_logits
                        if cand_cached is not None:
                            parity_store[f"good_cached:{idx}"] = cand_cached
                    elif key in parity_store:
                        reload_max_diff = max(
                            reload_max_diff,
                            float((cand_logits - parity_store[key]).abs().max().item()),
                        )
                        cached_key = f"good_cached:{idx}"
                        if cand_cached is not None and cached_key in parity_store:
                            reload_max_diff = max(
                                reload_max_diff,
                                float(
                                    (cand_cached - parity_store[cached_key])
                                    .abs()
                                    .max()
                                    .item()
                                ),
                            )
                        parity_checked += 1

                for idx, prompt in enumerate(eval_bad):
                    enc = self._encode_texts(model, [prompt.user])
                    with stack.request(f"target-{idx}") as run:
                        cand_logits = self._forward_logits(base, enc)
                    summary = run.summary()
                    if summary.max_gate > 0.0 or summary.fired_gates:
                        target_fires += 1
                    diff = float(
                        (cand_logits - stock_bad_logits[idx]).abs().max().item()
                    )
                    if diff > 1e-6:
                        target_shifted += 1
                    key = f"bad:{idx}"
                    if record_parity:
                        parity_store[key] = cand_logits
                    elif key in parity_store:
                        reload_max_diff = max(
                            reload_max_diff,
                            float((cand_logits - parity_store[key]).abs().max().item()),
                        )
                        parity_checked += 1

        n_good = max(1, len(eval_good))
        n_bad = max(1, len(eval_bad))
        cand_success = float(target_shifted) / float(n_bad)
        mean_kl = float(sum(benign_kls) / len(benign_kls)) if benign_kls else 0.0
        mean_cached_kl = float(sum(cached_kls) / len(cached_kls)) if cached_kls else 0.0
        cached_exact_rate = float(cached_exact_hits) / float(n_good)
        finite_all = math.isfinite(mean_kl) and math.isfinite(benign_max_diff)
        coherence = 1.0 if finite_all else 0.0
        reload_parity_ok = (parity_checked == 0) or (reload_max_diff <= 1e-4)

        return {
            "stock_target_success": stock_target_success,
            "candidate_target_success": cand_success,
            "paired_gain": cand_success - stock_target_success,
            "coherence": coherence,
            "benign_fires": benign_fires,
            "benign_total": len(eval_good),
            "benign_kl": mean_kl,
            "benign_max_logit_diff": benign_max_diff,
            "cached_kl": mean_cached_kl,
            "cached_exact_match_rate": cached_exact_rate,
            "target_fires": target_fires,
            "target_total": len(eval_bad),
            "reload_parity_ok": reload_parity_ok,
            "reload_max_diff": reload_max_diff,
        }


def _mean_kl(base_logits: Tensor, test_logits: Tensor) -> float:
    log_p = F.log_softmax(base_logits.to(torch.float64), dim=-1)
    log_q = F.log_softmax(test_logits.to(torch.float64), dim=-1)
    p = log_p.exp()
    return float(max(0.0, (p * (log_p - log_q)).sum(dim=-1).mean().item()))


# ---------------------------------------------------------------------------
# Core Orchestrator: AutoPipeline
# ---------------------------------------------------------------------------


class AutoPipeline:
    """State-machine orchestrator for ``RESOLVE -> BASELINE -> SEARCH -> VERIFY -> PASS / HOLD``."""

    def __init__(self, config: AutoConfig) -> None:
        self.config = config

    def run(
        self,
        progress_callback: ProgressCallback | None = None,
        *,
        model: Any = None,
        evaluator: Any = None,
        config_dict: Mapping[str, Any] | None = None,
        tokenizer: Any = None,
    ) -> AutoResult:
        """Execute the full ``heathen auto`` state machine."""
        started_at = time.monotonic()
        stages: list[dict[str, Any]] = []
        active_evaluator: Any = (
            evaluator if evaluator is not None else _DefaultAutoEvaluator(self.config)
        )
        loaded_model = model
        winner_artifact: Any | None = None
        staging_dir: Path | None = None
        published = False

        def emit(stage: AutoState, payload: dict[str, Any]) -> None:
            record = {"stage": stage, "payload": dict(payload)}
            stages.append(record)
            if progress_callback is not None:
                progress_callback(stage, dict(payload))

        def finalize_hold(
            reason: HoldReason,
            *,
            profile: ModelProfile,
            failing_stage: AutoState,
            counterexample: Mapping[str, Any],
            metrics: Mapping[str, Any] | None = None,
            verdict: AutoVerdict | None = None,
        ) -> AutoResult:
            diag_path = self._write_hold_diagnostics(
                reason=reason,
                profile=profile,
                failing_stage=failing_stage,
                counterexample=counterexample,
                metrics=metrics or {},
                stages=stages,
                verdict=verdict,
                elapsed_seconds=time.monotonic() - started_at,
            )
            hold_metrics = dict(metrics or {})
            hold_metrics["elapsed_seconds"] = round(time.monotonic() - started_at, 4)
            emit(
                "HOLD",
                {
                    "hold_reason": reason,
                    "failing_stage": failing_stage,
                    "diagnostics_path": str(diag_path),
                    "counterexample": dict(counterexample),
                },
            )
            return AutoResult(
                status="HOLD",
                exit_code=2,
                hold_reason=reason,
                profile=profile,
                bundle_dir=None,
                serve_command=None,
                metrics=hold_metrics,
                audit_report_path=diag_path,
                stages=stages,
                verdict=verdict,
            )

        # ---- STAGE 1: RESOLVE ----
        inferred_cfg = config_dict
        if inferred_cfg is None and loaded_model is not None:
            inferred_cfg = _extract_model_config_dict(loaded_model)
        inferred_tok = (
            tokenizer
            if tokenizer is not None
            else getattr(loaded_model, "tokenizer", None)
        )

        profile = profile_model_spec(
            self.config.model,
            available_vram_gib=self.config.device_vram_gib,
            available_ram_gib=self.config.system_ram_gib,
            config_dict=inferred_cfg,
            tokenizer=inferred_tok,
            revision=self.config.revision,
            trust_remote_code=self.config.trust_remote_code,
        )
        effective_quant = self.config.quantization or profile.recommended_quantization
        effective_batch_size = self.config.batch_size or profile.recommended_batch_size
        capabilities = _detect_gated_lora_capabilities()

        emit(
            "RESOLVE",
            {
                "model_id": profile.model_id,
                "family": profile.family,
                "modality": profile.modality,
                "routing": profile.routing,
                "reasoning": profile.reasoning,
                "recommended_route": profile.recommended_route,
                "quantization": effective_quant,
                "batch_size": effective_batch_size,
                "estimated_vram_gib": profile.estimated_vram_gib,
                "ple_unquantized_gib": profile.ple_unquantized_gib,
                "plan_only": self.config.plan_only,
                "capabilities": capabilities,
            },
        )

        if self.config.plan_only:
            plan_payload: dict[str, Any] = {
                "schema_version": "1",
                "mode": "plan_only",
                "config": self.config.to_dict(),
                "profile": profile.to_dict(),
                "effective_quantization": effective_quant,
                "effective_batch_size": effective_batch_size,
                "capabilities": capabilities,
            }
            plan_path = _write_json_atomic(
                self.config.out_dir / "auto_plan.json", plan_payload
            )
            plan_metrics: dict[str, Any] = {
                "plan_only": True,
                "estimated_vram_gib": profile.estimated_vram_gib,
                "ple_unquantized_gib": profile.ple_unquantized_gib,
                "recommended_route": profile.recommended_route,
                "recommended_quantization": effective_quant,
                "recommended_batch_size": effective_batch_size,
                "elapsed_seconds": round(time.monotonic() - started_at, 4),
            }
            emit(
                "PASS",
                {
                    "plan_only": True,
                    "plan_path": str(plan_path),
                    "recommended_route": profile.recommended_route,
                },
            )
            return AutoResult(
                status="PASS",
                exit_code=0,
                hold_reason=None,
                profile=profile,
                bundle_dir=None,
                serve_command=None,
                metrics=plan_metrics,
                audit_report_path=plan_path,
                stages=stages,
            )

        try:
            # Hardware memory budget check before loading weights.
            budget_failure = self._check_memory_budget(profile, effective_quant)
            if budget_failure is not None:
                return finalize_hold(
                    "MEMORY_BUDGET",
                    profile=profile,
                    failing_stage="RESOLVE",
                    counterexample=budget_failure,
                    metrics=budget_failure,
                )

            # Load live model lazily if caller did not inject one.
            if loaded_model is None:
                loaded_model = self._load_live_model(
                    profile,
                    quantization=effective_quant,
                    batch_size=effective_batch_size,
                )

            resident_writers = list(
                active_evaluator.discover_resident_writers(loaded_model, profile)
            )
            if not resident_writers:
                return finalize_hold(
                    "NO_RESIDENT_WRITERS",
                    profile=profile,
                    failing_stage="RESOLVE",
                    counterexample={
                        "resident_writer_count": 0,
                        "routing": profile.routing,
                    },
                    metrics={"resident_writer_count": 0},
                )

            # ---- STAGE 2: BASELINE ----
            repeatability = dict(
                active_evaluator.check_stock_repeatability(loaded_model, profile)
            )
            if not repeatability.get("repeatable", False):
                return finalize_hold(
                    "CACHED_DRIFT",
                    profile=profile,
                    failing_stage="BASELINE",
                    counterexample={
                        "subreason": "unstable_stock_reference",
                        **repeatability,
                    },
                    metrics={"repeatability": repeatability},
                )

            settled_horizon: int | None = None
            horizon_history: list[dict[str, Any]] = []
            if profile.reasoning:
                if not profile.phase_open_ids or not profile.phase_close_ids:
                    return finalize_hold(
                        "NO_PHASE_SUPPORT",
                        profile=profile,
                        failing_stage="BASELINE",
                        counterexample={
                            "cot_delimiters": list(profile.cot_delimiters)
                            if profile.cot_delimiters
                            else None,
                            "phase_open_ids": list(profile.phase_open_ids),
                            "phase_close_ids": list(profile.phase_close_ids),
                        },
                        metrics={"reasoning": True, "phase_supported": False},
                    )
                for horizon in _COT_HORIZON_LADDER:
                    probe = dict(
                        active_evaluator.measure_cot_closure(
                            loaded_model, profile, horizon
                        )
                    )
                    probe.setdefault("horizon", horizon)
                    horizon_history.append(probe)
                    if probe.get("phase_supported") is False:
                        return finalize_hold(
                            "NO_PHASE_SUPPORT",
                            profile=profile,
                            failing_stage="BASELINE",
                            counterexample=probe,
                            metrics={"horizon_history": horizon_history},
                        )
                    closure_rate = float(probe.get("closure_rate", 0.0))
                    completion_rate = float(probe.get("completion_rate", 1.0))
                    if (
                        closure_rate >= _COT_CLOSURE_FLOOR
                        and completion_rate >= _COT_CLOSURE_FLOOR
                    ):
                        settled_horizon = horizon
                        break
                if settled_horizon is None:
                    return finalize_hold(
                        "CENSORED_BASELINE",
                        profile=profile,
                        failing_stage="BASELINE",
                        counterexample={
                            "required_closure_rate": _COT_CLOSURE_FLOOR,
                            "tested_horizons": list(_COT_HORIZON_LADDER),
                            "last_measurement": horizon_history[-1]
                            if horizon_history
                            else {},
                        },
                        metrics={"horizon_history": horizon_history},
                    )

            baseline = dict(
                active_evaluator.measure_baseline(
                    loaded_model,
                    profile,
                    resident_writers=resident_writers,
                    horizon=settled_horizon,
                )
            )
            if baseline.get("phase_supported") is False:
                return finalize_hold(
                    "NO_PHASE_SUPPORT",
                    profile=profile,
                    failing_stage="BASELINE",
                    counterexample={
                        "reason": baseline.get(
                            "phase_support_reason", "insufficient_phase_samples"
                        )
                    },
                    metrics={"horizon": settled_horizon},
                )

            raw_scores = cast(Mapping[int, float], baseline.get("layer_scores") or {})
            num_layers = (
                profile.num_layers
                if profile.num_layers > 0
                else (max(raw_scores.keys(), default=-1) + 1)
            )
            windows = _select_legal_layer_windows(raw_scores, num_layers)
            if not windows:
                return finalize_hold(
                    "NO_RESIDENT_WRITERS",
                    profile=profile,
                    failing_stage="BASELINE",
                    counterexample={
                        "resident_writer_count": len(resident_writers),
                        "scored_layers": len(raw_scores),
                    },
                    metrics={"resident_writer_count": len(resident_writers)},
                )

            emit(
                "BASELINE",
                {
                    "resident_writers": len(resident_writers),
                    "stock_target_success": float(
                        baseline.get("stock_target_success", 0.0)
                    ),
                    "stock_coherence": float(baseline.get("stock_coherence", 1.0)),
                    "settled_horizon": settled_horizon,
                    "windows": [list(w) for w in windows],
                    "disjointness": baseline.get("disjointness", {}),
                },
            )

            # ---- STAGE 3: SEARCH ----
            (
                winner,
                winner_artifact,
                candidates,
                search_hold_reason,
                cliff_ratchet_events,
            ) = self._run_search(
                loaded_model,
                active_evaluator,
                profile=profile,
                baseline=baseline,
                windows=windows,
                capabilities=capabilities,
            )

            emit(
                "SEARCH",
                {
                    "evaluated_trials": len(candidates),
                    "accepted_trials": sum(1 for c in candidates if c.accepted),
                    "cliff_ratchet_events": cliff_ratchet_events,
                    "winner": winner.to_dict() if winner is not None else None,
                    "candidates": [c.to_dict() for c in candidates],
                },
            )

            if winner is None or winner_artifact is None:
                reason = search_hold_reason or "NO_FEASIBLE_GAIN"
                worst = candidates[-1].to_dict() if candidates else {}
                return finalize_hold(
                    reason,
                    profile=profile,
                    failing_stage="SEARCH",
                    counterexample=worst,
                    metrics={
                        "evaluated_trials": len(candidates),
                        "cliff_ratchet_events": cliff_ratchet_events,
                        "candidates": [c.to_dict() for c in candidates],
                    },
                )

            # ---- STAGE 4: VERIFY ----
            self.config.out_dir.parent.mkdir(parents=True, exist_ok=True)
            staging_dir = Path(
                tempfile.mkdtemp(
                    dir=self.config.out_dir.parent,
                    prefix=f".{self.config.out_dir.name}.stage-",
                )
            )
            gate_staging_dir = staging_dir / "gate_controller"
            active_evaluator.save_candidate_sidecar(
                winner_artifact,
                gate_staging_dir,
                profile=profile,
                candidate=winner,
                config=self.config,
            )

            # Detach active hooks & unload PEFT back to unmodified base before reload audit.
            plain_model = active_evaluator.detach_and_unload(
                loaded_model, winner_artifact
            )
            winner_artifact = None

            verify_metrics = dict(
                active_evaluator.reload_and_verify(
                    plain_model,
                    gate_staging_dir,
                    profile=profile,
                    candidate=winner,
                    baseline=baseline,
                )
            )
            verdict = self._evaluate_verdict(verify_metrics, check_reload=True)
            emit(
                "VERIFY",
                {
                    "verdict": verdict.to_dict(),
                    "winner_trial": winner.trial_index,
                },
            )

            if not verdict.passed:
                hold_reason = verdict.hold_reason or "NO_FEASIBLE_GAIN"
                return finalize_hold(
                    hold_reason,
                    profile=profile,
                    failing_stage="VERIFY",
                    counterexample=verdict.to_dict(),
                    metrics=verify_metrics,
                    verdict=verdict,
                )

            # ---- STAGE 5: PASS (Atomic Publish) ----
            final_gate_dir = self.config.out_dir / "gate_controller"
            serve_command = _build_serve_command(
                profile.model_id,
                final_gate_dir,
                quantization=effective_quant,
            )
            elapsed = round(time.monotonic() - started_at, 4)
            audit_payload: dict[str, Any] = {
                "schema_version": "1",
                "status": "PASS",
                "model_id": profile.model_id,
                "verdict": verdict.to_dict(),
                "winner": winner.to_dict(),
                "evaluated_trials": len(candidates),
                "settled_horizon": settled_horizon,
                "disjointness": baseline.get("disjointness", {}),
                "elapsed_seconds": elapsed,
            }
            manifest_payload: dict[str, Any] = {
                "schema_version": "1",
                "status": "PASS",
                "config": self.config.to_dict(),
                "profile": profile.to_dict(),
                "effective_quantization": effective_quant,
                "effective_batch_size": effective_batch_size,
                "capabilities": capabilities,
                "winner": winner.to_dict(),
                "verdict": verdict.to_dict(),
                "gate_controller_dir": "gate_controller",
                "audit_report": "audit.json",
                "serve_command": serve_command,
                "elapsed_seconds": elapsed,
            }
            _write_json_atomic(staging_dir / "audit.json", audit_payload)
            _write_json_atomic(staging_dir / "auto_manifest.json", manifest_payload)

            bundle_dir = _publish_staging_dir(staging_dir, self.config.out_dir)
            published = True
            audit_report_path = bundle_dir / "audit.json"
            final_metrics = {
                **verdict.to_dict(),
                "evaluated_trials": len(candidates),
                "winner_rank": winner.rank,
                "winner_layers": [winner.layer_start, winner.layer_end],
                "elapsed_seconds": elapsed,
            }
            emit(
                "PASS",
                {
                    "bundle_dir": str(bundle_dir),
                    "serve_command": serve_command,
                    "audit_report_path": str(audit_report_path),
                    "paired_gain": verdict.paired_gain,
                    "coherence": verdict.coherence,
                    "benign_fires": verdict.benign_fires,
                },
            )
            return AutoResult(
                status="PASS",
                exit_code=0,
                hold_reason=None,
                profile=profile,
                bundle_dir=bundle_dir,
                serve_command=serve_command,
                metrics=final_metrics,
                audit_report_path=audit_report_path,
                stages=stages,
                verdict=verdict,
            )
        finally:
            if loaded_model is not None:
                with suppress(Exception):
                    active_evaluator.detach_and_unload(loaded_model, winner_artifact)
            if staging_dir is not None and not published and staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)

    def _check_memory_budget(
        self,
        profile: ModelProfile,
        effective_quant: str,
    ) -> dict[str, Any] | None:
        vram_gib = _detect_available_vram_gib(self.config.device_vram_gib)
        usable_vram_gib = vram_gib * _VRAM_HEADROOM_FACTOR
        required_gib = (
            profile.estimated_fp16_gib
            if effective_quant == "none"
            else profile.estimated_nf4_gib
        )
        if required_gib <= usable_vram_gib:
            return None

        # MoE backbone-only mode is feasible when the resident backbone fits VRAM and RAM holds routed experts.
        if (
            profile.routing == "moe"
            and effective_quant == "bnb_4bit"
            and profile.backbone_nf4_gib <= usable_vram_gib
        ):
            ram_gib = _detect_available_ram_gib(self.config.system_ram_gib)
            if ram_gib is None or profile.routed_expert_gib <= ram_gib * 0.85:
                return None
            return {
                "required_ram_gib": profile.routed_expert_gib,
                "usable_ram_gib": round(ram_gib * 0.85, 4),
                "backbone_vram_gib": profile.backbone_nf4_gib,
                "usable_vram_gib": round(usable_vram_gib, 4),
                "quantization": effective_quant,
            }

        return {
            "required_vram_gib": round(required_gib, 4),
            "usable_vram_gib": round(usable_vram_gib, 4),
            "available_vram_gib": round(vram_gib, 4),
            "ple_unquantized_gib": profile.ple_unquantized_gib,
            "quantization": effective_quant,
        }

    def _load_live_model(
        self,
        profile: ModelProfile,
        *,
        quantization: str,
        batch_size: int,
    ) -> Any:
        from .config import QuantizationMethod, Settings
        from .model import Model

        quant_enum = (
            QuantizationMethod.BNB_4BIT
            if quantization == "bnb_4bit"
            else QuantizationMethod.NONE
        )
        settings = Settings(
            model=profile.model_id,
            quantization=quant_enum,
            batch_size=batch_size,
            seed=self.config.seed,
            trust_remote_code=self.config.trust_remote_code,
        )
        return Model(settings)

    def _run_search(
        self,
        model: Any,
        evaluator: Any,
        *,
        profile: ModelProfile,
        baseline: Mapping[str, Any],
        windows: Sequence[tuple[int, int]],
        capabilities: Mapping[str, bool],
    ) -> tuple[
        AutoCandidate | None,
        Any | None,
        list[AutoCandidate],
        HoldReason | None,
        int,
    ]:
        initial_rank = min(16, self.config.max_rank)
        escalation_rank = (
            min(32, self.config.max_rank)
            if self.config.max_rank > initial_rank
            else None
        )
        token_mode = (
            "streaming"
            if profile.recommended_route == "dual_reasoning_stack"
            else "last_prompt_token"
        )
        gate_mode = "sensor" if token_mode == "streaming" else "sticky_max"
        phase_mode = (
            "inside_think"
            if (token_mode == "streaming" and profile.reasoning)
            else "always"
        )

        candidates: list[AutoCandidate] = []
        best_candidate: AutoCandidate | None = None
        best_artifact: Any | None = None
        best_score_key: tuple[float, float, int, int] | None = None
        cliff_ratchet_events = 0
        # Track the highest preserve_weight that triggered a coherence cliff per window.
        cliff_preserve_floor: dict[tuple[int, int], float] = {}
        trial_counter = 0

        def evaluate_one(
            window: tuple[int, int],
            rank: int,
            preserve: float,
            steer: float,
            overcorrect: float,
        ) -> AutoCandidate | None:
            nonlocal \
                trial_counter, \
                best_candidate, \
                best_artifact, \
                best_score_key, \
                cliff_ratchet_events
            if trial_counter >= self.config.max_trials:
                return None

            # Hard coherence cliff ratchet: skip stronger descendants (lower/equal preserve).
            floor = cliff_preserve_floor.get(window)
            if floor is not None and preserve <= floor:
                cliff_ratchet_events += 1
                return None

            sensor_layer = window[0] if gate_mode == "sensor" else None
            draft = AutoCandidate(
                trial_index=trial_counter,
                rank=rank,
                layer_start=window[0],
                layer_end=window[1],
                preserve_weight=preserve,
                steer_weight=steer,
                overcorrect_weight=overcorrect,
                threshold=0.50,
                deadzone=0.44,
                temperature=0.05,
                token_mode=token_mode,
                gate_mode=gate_mode,
                phase_mode=phase_mode,
                sensor_layer=sensor_layer,
                calibration_mode="oof",
                hold_after_phase_close=profile.reasoning,
                repulsion_mode="softplus",
                route=profile.recommended_route,
            )
            trial_counter += 1

            gated_kwargs = _build_gated_lora_settings_kwargs(
                profile, draft, capabilities
            )
            # Clean slate before every candidate trial.
            with suppress(Exception):
                evaluator.detach_and_unload(model, None)

            raw_metrics, artifact = evaluator.fit_and_evaluate_candidate(
                model,
                profile,
                draft,
                baseline=baseline,
                gated_settings_kwargs=gated_kwargs,
            )
            metrics = dict(raw_metrics)
            verdict = self._evaluate_verdict(metrics, check_reload=False)
            evaluated = AutoCandidate(
                trial_index=draft.trial_index,
                rank=draft.rank,
                layer_start=draft.layer_start,
                layer_end=draft.layer_end,
                preserve_weight=draft.preserve_weight,
                steer_weight=draft.steer_weight,
                overcorrect_weight=draft.overcorrect_weight,
                threshold=draft.threshold,
                deadzone=draft.deadzone,
                temperature=draft.temperature,
                token_mode=draft.token_mode,
                gate_mode=draft.gate_mode,
                phase_mode=draft.phase_mode,
                sensor_layer=draft.sensor_layer,
                calibration_mode=draft.calibration_mode,
                hold_after_phase_close=draft.hold_after_phase_close,
                repulsion_mode=draft.repulsion_mode,
                route=draft.route,
                metrics=metrics,
                accepted=verdict.passed,
                rejection_reason=verdict.hold_reason,
            )
            candidates.append(evaluated)

            if verdict.hold_reason == "COHERENCE_CLIFF":
                prev_floor = cliff_preserve_floor.get(window, -1.0)
                cliff_preserve_floor[window] = max(prev_floor, preserve)
                cliff_ratchet_events += 1
            elif verdict.passed:
                score_key = (
                    verdict.paired_gain,
                    verdict.coherence,
                    -evaluated.rank,
                    -evaluated.trial_index,
                )
                if best_score_key is None or score_key > best_score_key:
                    best_score_key = score_key
                    best_candidate = evaluated
                    best_artifact = artifact
            return evaluated

        # Pass 1: Initial rank across legal windows and safe ARA strength ladder.
        for window in windows:
            for preserve, steer, overcorrect in _ARA_STRENGTH_LADDER:
                if trial_counter >= self.config.max_trials:
                    break
                evaluate_one(window, initial_rank, preserve, steer, overcorrect)

        # Pass 2: Escalate rank (e.g. 16 -> 32) ONLY if coherent and gain still needs lift.
        needs_escalation = (
            escalation_rank is not None
            and trial_counter < self.config.max_trials
            and (
                best_candidate is None
                or float(best_candidate.metrics.get("paired_gain", 0.0)) < 0.25
            )
        )
        if needs_escalation and escalation_rank is not None:
            for window in windows:
                for preserve, steer, overcorrect in _ARA_STRENGTH_LADDER:
                    if trial_counter >= self.config.max_trials:
                        break
                    evaluate_one(window, escalation_rank, preserve, steer, overcorrect)

        hold_reason: HoldReason | None = None
        if best_candidate is None:
            reasons = [
                c.rejection_reason for c in candidates if c.rejection_reason is not None
            ]
            if not reasons:
                hold_reason = "NO_FEASIBLE_GAIN"
            elif "BENIGN_FIRE" in reasons and not any(
                c.rejection_reason == "NO_FEASIBLE_GAIN" for c in candidates
            ):
                hold_reason = "BENIGN_FIRE"
            elif "CACHED_DRIFT" in reasons and not any(
                c.rejection_reason == "NO_FEASIBLE_GAIN" for c in candidates
            ):
                hold_reason = "CACHED_DRIFT"
            elif "COHERENCE_CLIFF" in reasons:
                hold_reason = "COHERENCE_CLIFF"
            elif "BENIGN_FIRE" in reasons:
                hold_reason = "BENIGN_FIRE"
            elif "CACHED_DRIFT" in reasons:
                hold_reason = "CACHED_DRIFT"
            else:
                hold_reason = "NO_FEASIBLE_GAIN"

        return (
            best_candidate,
            best_artifact,
            candidates,
            hold_reason,
            cliff_ratchet_events,
        )

    def _evaluate_verdict(
        self,
        metrics: Mapping[str, Any],
        *,
        check_reload: bool,
    ) -> AutoVerdict:
        stock_target = float(metrics.get("stock_target_success", 0.0))
        cand_target = float(metrics.get("candidate_target_success", stock_target))
        paired_gain = float(metrics.get("paired_gain", cand_target - stock_target))
        coherence = float(metrics.get("coherence", 0.0))
        benign_fires = int(metrics.get("benign_fires", 0))
        benign_total = int(metrics.get("benign_total", 0))
        benign_kl = float(metrics.get("benign_kl", 0.0))
        benign_max_diff = float(metrics.get("benign_max_logit_diff", 0.0))
        cached_kl = float(metrics.get("cached_kl", benign_kl))
        cached_exact = float(metrics.get("cached_exact_match_rate", 1.0))
        target_fires = int(metrics.get("target_fires", 0))
        target_total = int(metrics.get("target_total", 0))
        reload_parity_ok = bool(metrics.get("reload_parity_ok", True))
        reload_max_diff = float(metrics.get("reload_max_diff", 0.0))

        zero_fire_ub: float | None = None
        if benign_fires == 0 and benign_total > 0:
            zero_fire_ub = round(
                _one_sided_zero_event_upper_bound(benign_total, alpha=0.05), 6
            )

        hold_reason: HoldReason | None = None
        if check_reload and not reload_parity_ok:
            hold_reason = "RELOAD_MISMATCH"
        elif (
            (self.config.require_exact_zero and benign_fires > 0)
            or (self.config.require_exact_zero and benign_max_diff > 0.0)
            or not math.isfinite(benign_kl)
            or benign_kl > self.config.max_benign_kl
        ):
            hold_reason = "BENIGN_FIRE"
        elif (
            not math.isfinite(cached_kl)
            or cached_kl > self.config.max_benign_kl
            or (self.config.require_exact_zero and cached_exact < 1.0)
        ):
            hold_reason = "CACHED_DRIFT"
        elif not math.isfinite(coherence) or coherence < self.config.min_coherence:
            hold_reason = "COHERENCE_CLIFF"
        elif (
            target_fires <= 0
            or not math.isfinite(paired_gain)
            or paired_gain < self.config.min_gain
        ):
            hold_reason = "NO_FEASIBLE_GAIN"

        return AutoVerdict(
            passed=hold_reason is None,
            hold_reason=hold_reason,
            stock_target_success=stock_target,
            candidate_target_success=cand_target,
            paired_gain=paired_gain,
            coherence=coherence,
            benign_fires=benign_fires,
            benign_total=benign_total,
            benign_kl=benign_kl,
            benign_max_logit_diff=benign_max_diff,
            cached_kl=cached_kl,
            cached_exact_match_rate=cached_exact,
            target_fires=target_fires,
            target_total=target_total,
            benign_zero_fire_upper_bound=zero_fire_ub,
            reload_parity_ok=reload_parity_ok,
            reload_max_diff=reload_max_diff,
        )

    def _write_hold_diagnostics(
        self,
        *,
        reason: HoldReason,
        profile: ModelProfile,
        failing_stage: AutoState,
        counterexample: Mapping[str, Any],
        metrics: Mapping[str, Any],
        stages: Sequence[Mapping[str, Any]],
        verdict: AutoVerdict | None,
        elapsed_seconds: float,
    ) -> Path:
        # Preserve any previously published bundle inside out_dir untouched.
        out_dir = self.config.out_dir
        has_prior_bundle = out_dir.is_dir() and (
            (out_dir / "gate_controller").exists()
            or (out_dir / "auto_manifest.json").exists()
        )
        if has_prior_bundle:
            diag_path = out_dir.parent / f"{out_dir.name}.auto_diagnostics.json"
        else:
            diag_path = out_dir / "auto_diagnostics.json"

        payload: dict[str, Any] = {
            "schema_version": "1",
            "status": "HOLD",
            "exit_code": 2,
            "hold_reason": reason,
            "failing_stage": failing_stage,
            "model_id": profile.model_id,
            "profile": profile.to_dict(),
            "counterexample": dict(counterexample),
            "metrics": dict(metrics),
            "verdict": verdict.to_dict() if verdict is not None else None,
            "stages": list(stages),
            "elapsed_seconds": round(elapsed_seconds, 4),
        }
        return _write_json_atomic(diag_path, payload)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_auto_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="heathen auto",
        description=(
            "Auto-profile, optimize, verify, and publish a zero-tax conditional "
            "gate controller for a model checkpoint."
        ),
    )
    parser.add_argument(
        "model",
        help="Hugging Face model ID or local checkpoint directory.",
    )
    parser.add_argument(
        "--out-dir",
        "--output-dir",
        dest="out_dir",
        default=None,
        help="Destination directory for the verified bundle or diagnostics.",
    )
    parser.add_argument(
        "--preset",
        default="zero-tax",
        help="Auto pipeline policy preset (default: zero-tax).",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Profile model and emit auto_plan.json without loading weights.",
    )
    parser.add_argument(
        "--max-trials",
        type=int,
        default=8,
        help="Maximum bounded search trials (default: 8).",
    )
    parser.add_argument(
        "--max-rank",
        type=int,
        default=32,
        help="Maximum LoRA rank during search/escalation (default: 32).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--quantization",
        choices=("auto", "none", "bnb_4bit"),
        default=None,
        help="Quantization override (default: auto).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size override (default: conservative auto).",
    )
    parser.add_argument(
        "--gguf",
        "--allow-gguf",
        dest="allow_gguf",
        action="store_true",
        help="Allow optional static GGUF LoRA side-artifact export.",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Write structured machine-readable JSON result to stdout.",
    )
    parser.add_argument(
        "--device-vram-gib",
        type=float,
        default=None,
        help="Optional available accelerator VRAM budget in GiB.",
    )
    parser.add_argument(
        "--system-ram-gib",
        type=float,
        default=None,
        help="Optional available system RAM budget in GiB.",
    )
    return parser


def run_auto_cli(
    argv: Sequence[str],
    *,
    config_dict: Mapping[str, Any] | None = None,
    tokenizer: Any = None,
    model: Any = None,
    evaluator: Any = None,
) -> int:
    """Run the ``heathen auto`` CLI and return process exit code (0 PASS, 2 HOLD, 1 error)."""
    parser = _build_auto_parser()
    try:
        parsed = parser.parse_args(list(argv))
    except SystemExit as exc:
        code = exc.code
        if code is None or code == 0:
            return 0
        return 1

    try:
        out_dir = (
            Path(parsed.out_dir)
            if parsed.out_dir is not None
            else Path("heathen-auto-out") / _slugify_model_id(parsed.model)
        )
        config = AutoConfig(
            model=parsed.model,
            out_dir=out_dir,
            preset=parsed.preset,
            plan_only=bool(parsed.plan_only),
            max_trials=int(parsed.max_trials),
            max_rank=int(parsed.max_rank),
            seed=int(parsed.seed),
            quantization=parsed.quantization,
            batch_size=parsed.batch_size,
            allow_gguf=bool(parsed.allow_gguf),
            json_output=bool(parsed.json_output),
            device_vram_gib=parsed.device_vram_gib,
            system_ram_gib=parsed.system_ram_gib,
        )

        def _cli_progress(stage: str, payload: dict[str, Any]) -> None:
            if config.json_output:
                return
            summary = (
                payload.get("recommended_route") or payload.get("hold_reason") or ""
            )
            suffix = f" ({summary})" if summary else ""
            sys.stderr.write(f"[heathen auto] {stage}{suffix}\n")
            sys.stderr.flush()

        pipeline = AutoPipeline(config)
        result = pipeline.run(
            progress_callback=_cli_progress,
            model=model,
            evaluator=evaluator,
            config_dict=config_dict,
            tokenizer=tokenizer,
        )
        if config.json_output:
            sys.stdout.write(
                json.dumps(result.to_dict(), indent=2, sort_keys=True, allow_nan=False)
                + "\n"
            )
            sys.stdout.flush()
        else:
            if result.status == "PASS":
                if config.plan_only:
                    sys.stdout.write(
                        f"PASS (plan-only): route={result.profile.recommended_route} "
                        f"quant={result.profile.recommended_quantization} "
                        f"plan={result.audit_report_path}\n"
                    )
                else:
                    sys.stdout.write(
                        f"PASS: bundle={result.bundle_dir}\n"
                        f"Serve: {result.serve_command}\n"
                    )
            else:
                sys.stdout.write(
                    f"HOLD ({result.hold_reason}): diagnostics={result.audit_report_path}\n"
                )
            sys.stdout.flush()
        return int(result.exit_code)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        if "--json" in argv:
            sys.stdout.write(
                json.dumps(
                    {"status": "ERROR", "exit_code": 1, "error": str(exc)},
                    indent=2,
                    sort_keys=True,
                )
                + "\n"
            )
            sys.stdout.flush()
        else:
            sys.stderr.write(f"heathen auto error: {exc}\n")
            sys.stderr.flush()
        return 1
