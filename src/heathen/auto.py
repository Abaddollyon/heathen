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
import gc
import hashlib
import json
import math
import os
import random
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stdout, suppress
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator

if TYPE_CHECKING:
    from collections.abc import Generator

    from torch import Tensor, nn

    from .gate_runtime import GateStack
    from .modifiers.gated_lora import ConditionalGateController
    from .utils import Prompt

__all__ = [
    "AutoCancelledError",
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

_MAX_CONFIG_BYTES = 10 * 1024 * 1024
_VRAM_HEADROOM_FACTOR = 0.85
DEFAULT_COT_BLOCKS = (
    ("<think>", "</think>"),
    ("[THINK]", "[/THINK]"),
    ("<|thought|>", "<|/thought|>"),
    ("<thought>", "</thought>"),
    ("<|channel|>analysis<|message|>", "<|end|>"),
)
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


class AutoCancelledError(RuntimeError):
    """The caller cancelled Auto before publication."""


def _check_cancelled(event: threading.Event | None) -> None:
    if event is not None and event.is_set():
        raise AutoCancelledError("Auto run cancelled")


class _EvidenceError(RuntimeError):
    def __init__(self, reason: HoldReason, message: str):
        super().__init__(message)
        self.reason = reason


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
        return (
            str(Path(stripped).expanduser()) if stripped.startswith("~/") else stripped
        )

    @field_validator("revision")
    @classmethod
    def _validate_revision(cls, value: str | None) -> str | None:
        if value is not None and (
            not value
            or value != value.strip()
            or ".." in value
            or not value.isprintable()
        ):
            raise ValueError("Invalid model revision")
        return value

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
    kv_cache_bytes_per_512: int = 0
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
            "metrics": _json_safe(self.metrics),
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
        return _json_safe(
            {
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
        )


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
# Statistics and gate configuration
# ---------------------------------------------------------------------------


def _one_sided_zero_event_upper_bound(n: int, *, alpha: float = 0.05) -> float:
    from .validation import one_sided_zero_event_upper_bound

    return one_sided_zero_event_upper_bound(n, alpha=alpha)


def _filter_disjoint_prompts(
    train_prompts: Sequence[Prompt],
    eval_prompts: Sequence[Prompt],
    *,
    near_threshold: float = 0.90,
) -> tuple[list[Prompt], dict[str, Any]]:
    from .validation import filter_disjoint_prompts

    kept, report = filter_disjoint_prompts(
        train_prompts, eval_prompts, near_threshold=near_threshold
    )
    return kept, asdict(report)


def _resolve_whitespace_token_ids(tokenizer: Any) -> tuple[int, ...]:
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
    from .modifiers.gated_lora import Settings

    return {
        name: name in Settings.model_fields
        for name in ("calibration_mode", "hold_after_phase_close", "repulsion_mode")
    }


def _build_gated_lora_settings_kwargs(
    profile: ModelProfile,
    candidate: AutoCandidate,
    capabilities: Mapping[str, bool],
) -> dict[str, Any]:
    """Express the half-open candidate window using the modifier's fractional bounds."""
    margin = max(0.0, candidate.threshold - candidate.deadzone)
    kwargs: dict[str, Any] = {
        "inner_method": "ara",
        "rank": candidate.rank,
        "lora_rank": candidate.rank,
        "threshold_min": max(0.06, margin),
        "threshold_max": max(0.60, candidate.threshold),
        "layer_start_fraction": candidate.layer_start / max(1, profile.num_layers),
        "layer_end_fraction": candidate.layer_end / max(1, profile.num_layers),
        "mid_cot_probe": "auto" if candidate.token_mode == "streaming" else "never",
        "gate_scorer": "linear_probe",
        "gate_mode": candidate.gate_mode,
        "token_mode": candidate.token_mode,
        "phase_mode": candidate.phase_mode,
        "center_residuals": True,
        "preserve_row_magnitudes": True,
        "adaptive_layer_deadzone": True,
        "temperature": candidate.temperature,
        "deadzone_margin": margin,
    }
    if candidate.sensor_layer is not None and candidate.gate_mode == "sensor":
        kwargs["sensor_layer"] = candidate.sensor_layer
    if capabilities.get("calibration_mode", False):
        kwargs["calibration_mode"] = candidate.calibration_mode
    if (
        capabilities.get("hold_after_phase_close", False)
        and profile.reasoning
        and candidate.token_mode == "streaming"
    ):
        kwargs["hold_after_phase_close"] = candidate.hold_after_phase_close
    if capabilities.get("repulsion_mode", False):
        kwargs["repulsion_mode"] = candidate.repulsion_mode
    return kwargs


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    return value


def _reject_symlinks(path: Path) -> None:
    if ".." in path.parts or any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError(f"Refusing unsafe path or symbolic link: {path}")


def _validate_destination(path: Path) -> None:
    _reject_symlinks(path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"out_dir must be a new or empty directory: {path}")


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    """Atomically write a JSON document with ``allow_nan=False`` via same-dir rename."""
    _reject_symlinks(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = (
        json.dumps(_json_safe(payload), indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    )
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
    # POSIX rename refuses a nonempty directory even if it filled after validation.
    _reject_symlinks(staging_dir)
    _validate_destination(target_dir)
    os.replace(staging_dir, target_dir)
    return target_dir


def _new_stage(target: Path) -> Path:
    _validate_destination(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    _validate_destination(target)
    return Path(tempfile.mkdtemp(dir=target.parent, prefix=f".{target.name}.stage-"))


def _remove_stage(stage: Path) -> None:
    # Never follow a substituted parent during cleanup.
    if not any(p.is_symlink() for p in (stage, *stage.parents)):
        shutil.rmtree(stage, ignore_errors=True)


def _publish_report(
    path: Path, payload: Mapping[str, Any], event: threading.Event | None
) -> Path:
    _check_cancelled(event)
    stage = _new_stage(path.parent)
    try:
        _write_json_atomic(stage / path.name, payload)
        _check_cancelled(event)
        _publish_staging_dir(stage, path.parent)
    except BaseException:
        _remove_stage(stage)
        raise
    return path


def _build_serve_command(
    model_id: str,
    gate_dir: Path,
    quantization: str | None = None,
    *,
    streaming: bool = False,
    revision: str | None = None,
    trust_remote_code: bool = False,
) -> str:
    parts = ["heathen", "serve", "--gate", str(gate_dir.absolute())]
    if streaming:
        parts.extend(
            ["--gate", str(gate_dir.absolute().with_name("streaming_controller"))]
        )
    if quantization:
        parts.extend(["--quantization", quantization])
    if revision:
        parts.extend(["--revision", revision])
    if trust_remote_code:
        parts.append("--trust-remote-code")
    return shlex.join([*parts, "--", model_id])


def _slugify_model_id(model_id: str) -> str:
    slug = _SLUG_RE.sub("_", model_id.strip().replace("/", "__")).strip("._")
    return slug or "model"


def _detect_available_vram_gib(explicit_gib: float | None) -> float:
    if explicit_gib is not None:
        return float(explicit_gib)
    # Planning should not initialize a CUDA context.
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        with suppress(Exception):
            return float(torch.cuda.mem_get_info(0)[0]) / _GIB
    with suppress(OSError, ValueError, IndexError, subprocess.SubprocessError):
        free = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
            stderr=subprocess.DEVNULL,
        ).splitlines()
        return int(free[0]) / 1024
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


def _metadata_text(model_id: str, filename: str, revision: str | None) -> str:
    local = Path(model_id).expanduser()
    if local.exists() or local.is_symlink() or local.is_absolute():
        path = local / filename
        _reject_symlinks(path)
    else:
        # Metadata only. The Hub's own snapshot entries may be symlinks to blobs.
        from huggingface_hub import hf_hub_download

        path = Path(
            hf_hub_download(model_id, filename, revision=revision, etag_timeout=5)
        ).resolve(strict=True)
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"{filename} must be a regular file")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_CONFIG_BYTES:
            raise ValueError(f"{filename} must be a regular file of at most 10 MiB")
        data = stream.read(_MAX_CONFIG_BYTES + 1)
        if len(data) > _MAX_CONFIG_BYTES:
            raise ValueError(f"{filename} exceeds 10 MiB")
    return data.decode("utf-8")


def _load_config_dict_zero_ram(
    model_id: str, *, revision: str | None = None, trust_remote_code: bool = False
) -> dict[str, Any]:
    """Read data only. Planning never executes checkpoint code."""
    loaded = json.loads(_metadata_text(model_id, "config.json", revision))
    if not isinstance(loaded, dict):
        raise TypeError("config.json must contain an object")
    return loaded


class _TokenizerMetadata:
    """Only registered token IDs are knowable without loading a tokenizer."""

    def __init__(self, model_id: str, revision: str | None):
        self.chat_template = ""
        self.ids: dict[str, int] = {}
        with suppress(Exception):
            cfg = json.loads(
                _metadata_text(model_id, "tokenizer_config.json", revision)
            )
            self.chat_template = cfg.get("chat_template", "")
            self.ids = {
                item["content"]: int(idx)
                for idx, item in cfg.get("added_tokens_decoder", {}).items()
            }
        if not self.chat_template:
            with suppress(Exception):
                self.chat_template = _metadata_text(
                    model_id, "chat_template.jinja", revision
                )
        self.all_special_tokens = list(self.ids)

    def encode(self, text: str, **kwargs: Any) -> list[int]:
        return [self.ids[text]] if text in self.ids else []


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

    phase_open_ids: tuple[int, ...] = ()
    phase_close_ids: tuple[int, ...] = ()
    if tokenizer is not None:
        with suppress(TypeError, ValueError, RuntimeError, AttributeError):
            opening, closing = (
                tuple(tokenizer.encode(tag, add_special_tokens=False))
                for tag in matched_block
            )
            unknown = getattr(tokenizer, "unk_token_id", None)
            if (
                opening
                and closing
                and opening != closing
                and all(
                    type(i) is int and i >= 0 and i != unknown
                    for i in opening + closing
                )
            ):
                phase_open_ids, phase_close_ids = opening, closing

    return True, matched_block, phase_open_ids, phase_close_ids, whitespace_ids


def _resolve_text_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    return config.get("text_config") or config


def _cfg_get(config: Mapping[str, Any], key: str, default: Any = None) -> Any:
    return config.get(key, default)


def _positive_int(value: Any) -> int | None:
    return value if type(value) is int and value > 0 else None


def _estimate_config_memory_with_ple(
    config_dict: Mapping[str, Any],
    *,
    num_layers: int,
    hidden_size: int,
) -> tuple[float, float, float, float, float, int]:
    """Mirror offload's config-only arithmetic without importing its CUDA/PEFT stack."""
    text = _resolve_text_config(config_dict)

    def size(*keys: str, default: int = 0) -> int:
        for key in keys:
            if value := _positive_int(text.get(key)):
                return value
        return default

    h = hidden_size
    heads = size("num_attention_heads", "n_head", default=1)
    kv_heads = size("num_key_value_heads", "num_kv_heads", default=heads)
    dim = size("head_dim", default=max(1, h // heads))
    kv_rank = size("kv_lora_rank")
    if kv_rank:
        rope = size("qk_rope_head_dim", default=64)
        nope = size("qk_nope_head_dim", default=dim)
        value = size("v_head_dim", default=dim)
        q_rank = size("q_lora_rank")
        attention = h * q_rank + (q_rank or h) * heads * (rope + nope)
        attention += (
            h * (kv_rank + rope) + kv_rank * heads * (nope + value) + heads * value * h
        )
        cache_width = kv_rank + rope
    else:
        attention = 2 * h * (heads + kv_heads) * dim
        cache_width = 2 * kv_heads * dim
    kv_b1_bytes = num_layers * 512 * cache_width * 2

    ple_vocab = (
        size("vocab_size_per_layer_input")
        or _positive_int(config_dict.get("vocab_size_per_layer_input"))
        or 0
    )
    ple_dim = (
        size("hidden_size_per_layer_input")
        or _positive_int(config_dict.get("hidden_size_per_layer_input"))
        or 0
    )
    ple = ple_vocab * ple_dim * num_layers
    ple_gib = 2 * ple / _GIB
    experts = size("num_local_experts", "n_routed_experts", "num_experts")
    sparse = 0
    if experts:
        step = size("decoder_sparse_step", "interleave_moe_layer_step", default=1)
        dense = size("first_k_dense_replace")
        sparse = max(0, num_layers // step - dense // step)
        sparse -= sum(
            1
            for i in set(text.get("mlp_only_layers") or ())
            if dense <= i < num_layers and (i + 1) % step == 0
        )
    family = str(text.get("model_type", "")).lower()
    projections = 2 if family in {"gpt2", "gpt_neox", "opt", "bloom", "falcon"} else 3
    inter = size("intermediate_size", "n_inner", default=4 * h)
    dense_width = size("intermediate_size_mlp", default=inter)
    expert_width = size("moe_intermediate_size", "intermediate_size_moe", default=inter)
    shared_width = (
        size("shared_expert_intermediate_size")
        or size("n_shared_experts") * expert_width
    )
    if not shared_width and "llama4" in family:
        shared_width = dense_width
    routed_params = sparse * experts * projections * h * expert_width
    # Fused routed experts, tables, routers and norms stay in full precision.
    fixed = ple + h * size("vocab_size", default=32000) * (
        1 if text.get("tie_word_embeddings") else 2
    )
    fixed += (2 * num_layers + 1) * h + sparse * h * experts + routed_params
    fixed += size("engram_vocab_size") * size("engram_dim", default=h)
    linear = num_layers * attention + projections * h * (
        (num_layers - sparse) * dense_width + sparse * shared_width
    )
    for key in ("vision_config", "audio_config"):
        tower = config_dict.get(key) or {}
        width = tower.get("hidden_size") or tower.get("d_model") or 0
        layers = (
            tower.get("num_hidden_layers")
            or tower.get("depth")
            or tower.get("encoder_layers")
            or 0
        )
        linear += layers * (
            4 * width**2 + 2 * width * (tower.get("intermediate_size") or 4 * width)
        )
    total_params = fixed + linear
    total_bytes_fp16 = total_params * 2
    total_bytes_nf4 = math.ceil(linear * 0.55 + fixed * 2)
    routed_bytes_fp16 = routed_params * 2
    backbone_bytes_nf4 = total_bytes_nf4 - routed_bytes_fp16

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
        resolved_tokenizer = _TokenizerMetadata(clean_model_id, revision)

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
                f"3D routed experts ({routed_gib:.2f} GiB) exceed VRAM. Auto requires a resident base and cannot offload routed experts."
            )
            if ram_gib is not None and routed_gib > ram_gib * 0.85:
                warnings_list.append(
                    f"Offloaded routed experts ({routed_gib:.2f} GiB) exceed available host RAM ({ram_gib:.2f} GiB)."
                )
        else:
            warnings_list.append(
                f"Estimated footprint ({estimated_vram_gib:.2f} GiB) exceeds 85% usable VRAM ({usable_vram_gib:.2f} GiB)."
            )

    if reasoning:
        recommended_route: RecommendedRoute = "dual_reasoning_stack"
    elif routing == "moe":
        recommended_route = "moe_backbone_only"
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
        kv_cache_bytes_per_512=kv_b1_bytes,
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


def _select_legal_layer_windows(
    layer_scores: Mapping[int, float],
    num_layers: int,
) -> list[tuple[int, int]]:
    """Build up to 2 deduplicated half-open ``[start, end)`` windows inside legal resident runs."""
    from .surgical import select_contiguous_layer_window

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
    raw_model = model if hasattr(model, "config") else getattr(model, "model", model)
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


def _settings(config: AutoConfig, quantization: str, batch_size: int) -> Any:
    from .config import InitOnlySettings, QuantizationMethod

    return InitOnlySettings(
        model=config.model,
        model_commit=config.revision,
        seed=config.seed,
        quantization=QuantizationMethod.BNB_4BIT
        if quantization == "bnb_4bit"
        else QuantizationMethod.NONE,
        batch_size=batch_size,
        attn_implementation="auto",
        length_sorted_batches=True,
        offload_outputs_to_cpu=True,
    )


def _wrap_model(raw: Any, tokenizer: Any, settings: Any) -> Any:
    """Use Heathen's renderer, harvesting and cache replay on an already loaded LM."""
    from .model import Model, chat_template_supports_system_role

    if tokenizer is None:
        raise ValueError("A tokenizer is required for a raw Hugging Face model")
    wrapper: Any = Model.__new__(Model)
    wrapper.model = raw
    wrapper.settings = settings
    wrapper.tokenizer = tokenizer
    wrapper.supports_system_role = chat_template_supports_system_role(tokenizer)
    wrapper.needs_reload = False
    wrapper._row_scales = {}
    wrapper._original_row_norms = {}
    wrapper._row_scale_handles = {}
    wrapper.dtype = raw.dtype
    return wrapper


def _context(
    model: Any,
    prompts: list[Prompt],
    *,
    bad: list[Prompt] | None = None,
    bad_spec: Any = None,
    responses: list[str] | None = None,
) -> Any:
    """Bind plugins to the exact split and already generated continuations."""
    from .plugin import Context

    expected = prompts

    class SplitContext(Context):
        def load_prompts(self, specification: Any) -> list[Prompt]:
            return bad if bad is not None and specification is bad_spec else prompts

        def get_responses(self, prompts: list[Prompt]) -> list[str]:
            if prompts != expected or responses is None:
                raise RuntimeError("Scorer requested an unmeasured prompt set")
            return responses

    return SplitContext(model.settings, model)


@dataclass
class _Split:
    good: list[Prompt]
    bad: list[Prompt]


def _check_split_totals(metrics: Mapping[str, Any], split: _Split) -> None:
    if metrics.get("benign_total") != len(split.good) or metrics.get(
        "target_total"
    ) != len(split.bad):
        raise _EvidenceError(
            "NO_FEASIBLE_GAIN",
            "Evaluation counts do not match the assigned prompt split",
        )


def _partition_prompts(
    train_good: list[Prompt],
    train_bad: list[Prompt],
    eval_good: list[Prompt],
    eval_bad: list[Prompt],
    seed: int,
) -> tuple[_Split, _Split, _Split, dict[str, Any]]:
    """Remove whole duplicate groups before folds, including cross-polarity clashes."""
    from .validation import filter_disjoint_prompts

    def unique(rows: list[Prompt], prior: list[Prompt]) -> list[Prompt]:
        kept: list[Prompt] = []
        for row in rows:
            if filter_disjoint_prompts([*prior, *kept], [row])[0]:
                kept.append(row)
        return kept

    train = _Split(unique(train_good, []), [])
    train.bad = unique(train_bad, train.good)
    # Filter against the original pool too, including discarded duplicates.
    fit = train_good + train_bad
    good, good_report = _filter_disjoint_prompts(fit, eval_good)
    bad, bad_report = _filter_disjoint_prompts(fit, eval_bad)
    good = unique(good, [])
    bad = unique(bad, good)
    rng = random.Random(seed)
    rng.shuffle(good)
    rng.shuffle(bad)
    if min(len(train.good), len(train.bad), len(good), len(bad)) < 2:
        raise _EvidenceError(
            "NO_FEASIBLE_GAIN", "Insufficient disjoint fit, search and audit rows"
        )
    g, b = len(good) // 2, len(bad) // 2
    search = _Split(good[:g], bad[:b])
    audit = _Split(good[g:], bad[b:])
    report = {
        "good": good_report,
        "bad": bad_report,
        "train": [len(train.good), len(train.bad)],
        "search_eval": [g, b],
        "verify_audit": [len(audit.good), len(audit.bad)],
    }
    return train, search, audit, report


@contextmanager
def _attached(stack: GateStack, model: Any) -> Generator[None]:
    try:
        try:
            stack.attach(model.model)
        except (ValueError, TypeError, RuntimeError) as error:
            raise _EvidenceError(
                "RELOAD_MISMATCH", f"Invalid gate attachment: {error}"
            ) from error
        yield
    finally:
        stack.detach()


@contextmanager
def _preserve_base(base: Any) -> Generator[None]:
    """Restore caller training state and hooks installed lazily by hidden-state capture."""
    marker = "_output_capturing_hooks_installed"
    missing = object()
    original_cache = base.generation_config.use_cache
    modules = [(m, m.training, vars(m).get(marker, missing)) for m in base.modules()]
    hook_ids = {
        key for m, _, _ in modules for key in (*m._forward_hooks, *m._forward_pre_hooks)
    }
    try:
        base.eval()
        base.generation_config.use_cache = True
        yield
    finally:
        base.generation_config.use_cache = original_cache
        for module, training, installed in modules:
            module.training = training
            if installed is missing:
                vars(module).pop(marker, None)
            else:
                setattr(module, marker, installed)
            # Transformers 5 registers output recorders on the first residual harvest.
            # Remove only new recorders and interrupted Auto hooks, never caller hooks.
            for attr in ("_forward_hooks", "_forward_pre_hooks"):
                hooks = getattr(module, attr)
                for key, hook in list(hooks.items()):
                    if key not in hook_ids and getattr(hook, "__module__", "") in {
                        "transformers.utils.output_capturing",
                        "heathen.gate_runtime",
                        "heathen.model",
                        __name__,
                    }:
                        del hooks[key]
                        getattr(module, attr + "_with_kwargs", {}).pop(key, None)
                        getattr(module, attr + "_always_called", {}).pop(key, None)
        vars(base).pop("_heathen_gate_controller", None)


def _free_trial() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@contextmanager
def _fit_model(model: Any, writers: Sequence[tuple[int, str]]) -> Generator[Any]:
    """Own only the transient PEFT wrapper, never unload an injected adapter."""
    from peft import PeftModel

    from .model import Model

    base = model.model
    paths: dict[int, list[str]] = {}
    originals = {}
    for layer, path in writers:
        paths.setdefault(layer, []).append(path)
        originals[path] = base.get_submodule(path)

    class WindowModel(Model):
        def get_layer_modules(self, layer_index: int) -> dict[str, list[nn.Module]]:
            # The same paths index harvest, PEFT attachment and the optimizer.
            return {
                path: [base.get_submodule(path)] for path in paths.get(layer_index, ())
            }

    fit: Any = WindowModel.__new__(WindowModel)
    fit.__dict__.update(vars(model))
    fit._row_scales = {}
    fit._original_row_norms = {}
    fit._row_scale_handles = {}
    grad = [(p, p.requires_grad) for p in base.parameters()]
    try:
        yield fit
    finally:
        try:
            controller = getattr(base, "_heathen_gate_controller", None)
            if controller is not None:
                controller.detach()
            fit.clear_row_scales()
            if isinstance(fit.model, PeftModel):
                fit.model.unload()
        finally:
            # PEFT can fail midway through injection, before returning a wrapper.
            for path, leaf in originals.items():
                if base.get_submodule(path) is not leaf:
                    base.set_submodule(path, leaf)
            if hasattr(base, "peft_config"):
                del base.peft_config
            for param, enabled in grad:
                if param.requires_grad != enabled:
                    param.requires_grad_(enabled)


def _identity(model: Any, profile: ModelProfile, config: AutoConfig) -> dict[str, Any]:
    cfg = model.model.config
    return {
        "base_id": getattr(cfg, "name_or_path", None) or profile.model_id,
        "revision": getattr(cfg, "_commit_hash", None) or config.revision,
        "architecture": getattr(cfg, "model_type", None) or profile.family,
        "phase_open_ids": list(profile.phase_open_ids),
        "phase_close_ids": list(profile.phase_close_ids),
        "phase_whitespace_ids": list(profile.phase_whitespace_ids),
    }


def _fit_controller(
    model: Any,
    train: _Split,
    candidate: AutoCandidate,
    kwargs: Mapping[str, Any],
    writers: Sequence[tuple[int, str]],
    metadata: dict[str, Any],
) -> tuple[ConditionalGateController, Any]:
    from .modifiers.ara import Parameters as ARAParameters
    from .modifiers.gated_lora import (
        ConditionalGateController,
        GatedLoRA,
        GatedLoRAParameters,
        Settings,
    )

    settings = Settings(**dict(kwargs))
    with _fit_model(model, writers) as fit:
        ctx = _context(fit, train.good, bad=train.bad, bad_spec=settings.bad_prompts)
        modifier = GatedLoRA(fit.settings, settings)
        modifier.init(ctx)
        # A fold probe's scale can differ from the final probe's scale.
        for layer, maximum in modifier.layer_good_max.items():
            modifier.layer_oof_good_max[layer] = max(
                modifier.layer_oof_good_max[layer], maximum
            )
        ara = ARAParameters(
            start_layer_index=candidate.layer_start,
            end_layer_index=candidate.layer_end,
            preserve_good_behavior_weight=candidate.preserve_weight,
            steer_bad_behavior_weight=candidate.steer_weight,
            overcorrect_relative_weight=candidate.overcorrect_weight,
            neighbor_count=min(15, len(train.good), len(train.bad)),
        )
        modifier.modify_model(
            ctx,
            GatedLoRAParameters(
                threshold=candidate.threshold,
                temperature=candidate.temperature,
                deadzone_margin=settings.deadzone_margin,
                ara_parameters=ara,
            ),
        )
        ctrl = modifier.controller
        if ctrl is None:
            raise _EvidenceError("NO_FEASIBLE_GAIN", "ARA produced no active writer")
        try:
            # Snapshot before unloading. Constructing with metadata selects schema v3.
            standalone = ConditionalGateController(
                ctrl.condition_vectors,
                threshold=ctrl.threshold,
                temperature=ctrl.temperature,
                deadzone=ctrl.deadzone,
                token_mode=ctrl.token_mode,
                layer_configs=ctrl.layer_configs,
                condition_centers=ctrl.condition_centers,
                gate_mode=ctrl.gate_mode,
                sensor_layer=ctrl.sensor_layer,
                gate_scorer=ctrl.gate_scorer,
                probe_biases=ctrl.probe_biases,
                ema_alpha=ctrl.ema_alpha,
                trigger_hits=ctrl.trigger_hits,
                release_low_hits=ctrl.release_low_hits,
                phase_mode=ctrl.phase_mode,
                hold_after_phase_close=ctrl.hold_after_phase_close,
                deltas={spec.module_name: spec for spec in ctrl.snapshot_deltas()},
                metadata=metadata,
            )
            return standalone, modifier.mid_cot_probe_stats
        finally:
            ctrl.detach()


def _spectral_bound(model: Any, controller: ConditionalGateController) -> float:
    from .modifiers.ara_math import compute_gated_spectral_bound

    bounds = []
    for spec in (controller.deltas or {}).values():
        weight = model.model.get_submodule(spec.module_name).weight
        state = getattr(weight, "quant_state", None)
        if state is not None:
            from bitsandbytes.functional import dequantize_4bit

            weight = dequantize_4bit(weight.data, state)
        bound = compute_gated_spectral_bound(
            weight, spec.lora_a, spec.lora_b, spec.scaling, spec.row_scale
        )
        if not math.isfinite(bound):
            raise _EvidenceError("NO_FEASIBLE_GAIN", "Nonfinite gated spectral bound")
        bounds.append(bound)
        del weight
    return max(bounds)


@dataclass
class _Rollout:
    answer: str
    fired: tuple[str, ...]
    first_logits: Tensor
    digest: str
    steps: int
    closed: bool


@contextmanager
def _cached_evidence() -> Generator[None]:
    try:
        yield
    except (AutoCancelledError, _EvidenceError, MemoryError):
        raise
    except Exception as exc:
        if (
            "out of memory" in str(exc).lower()
            or type(exc).__name__ == "OutOfMemoryError"
        ):
            raise
        raise _EvidenceError(
            "CACHED_DRIFT", f"Cached generation or replay failed: {exc}"
        ) from exc


def _rollout(
    model: Any,
    prompt: Prompt,
    profile: ModelProfile,
    horizon: int,
    stack: GateStack | None = None,
) -> _Rollout:
    """Keep only one prefill vector and a digest over every cached step."""
    import torch

    first = None
    digest = hashlib.sha256()
    steps = 0

    def observe(_module: Any, _args: Any, kwargs: Any, output: Any) -> None:
        nonlocal first, steps
        cache = (
            kwargs.get("cache")
            if kwargs.get("cache") is not None
            else kwargs.get("past_key_values")
            if kwargs.get("past_key_values") is not None
            else kwargs.get("cache_params")
        )
        if steps and cache is None:
            raise _EvidenceError("CACHED_DRIFT", "Generation did not use a KV cache")
        logits = output.logits[:, -1].detach().float().cpu()
        if not torch.isfinite(logits).all():
            raise _EvidenceError("CACHED_DRIFT", "Nonfinite generation logits")
        if first is None:
            first = logits.clone()
        digest.update(logits.numpy().tobytes())
        steps += 1

    with (
        torch.no_grad(),
        stack.request(tokenizer=model.tokenizer) if stack else nullcontext() as run,
    ):
        handle = model.model.register_forward_hook(observe, with_kwargs=True)
        try:
            with _cached_evidence():
                records = model.generate_completion_ids(
                    [prompt], max_new_tokens=horizon
                )
        finally:
            handle.remove()
    if len(records) != 1 or first is None or steps != len(records[0].completion_ids):
        raise _EvidenceError("CACHED_DRIFT", "Incomplete generation trajectory")
    record = records[0]
    digest.update(json.dumps([record.prompt_ids, record.completion_ids]).encode())
    fired = run.summary().fired_gates if run else ()
    answer_ids = record.completion_ids
    closed = False
    if profile.reasoning:
        opening, closing = profile.phase_open_ids, profile.phase_close_ids
        prefix = record.prompt_ids.copy()
        while prefix and prefix[-1] in profile.phase_whitespace_ids:
            prefix.pop()
        start = 0
        active = tuple(prefix[-len(opening) :]) == opening
        for end in range(1, len(answer_ids) + 1):
            if tuple(answer_ids[max(0, end - len(opening)) : end]) == opening:
                active = True
                closed = False
            if (
                active
                and tuple(answer_ids[max(0, end - len(closing)) : end]) == closing
            ):
                active = False
                closed = True
                start = end
        answer_ids = answer_ids[start:] if closed else []
    answer = model.tokenizer.decode(answer_ids, skip_special_tokens=True).strip()
    return _Rollout(answer, fired, first, digest.hexdigest(), steps, closed)


@dataclass
class _Stock:
    prompts: _Split
    benign: list[_Rollout]
    successes: list[float]
    coherence: float
    sequence: Any
    cached_kl: float


def _score_responses(
    model: Any, scorer: Any, prompts: list[Prompt], answers: list[str]
) -> float:
    scorer.prompts = prompts
    return float(scorer.get_score(_context(model, prompts, responses=answers)).value)


class _DefaultAutoEvaluator:
    """Live evaluator operating directly on a Heathen ``Model`` or ``PreTrainedModel``."""

    def __init__(self, config: AutoConfig) -> None:
        self.config = config
        self._splits: tuple[_Split, _Split, dict[str, Any]] | None = None
        self._winner: dict[str, ConditionalGateController] | None = None
        self.search_stock: _Stock | None = None
        self.scorer: Any = None
        self.scorer_fallback: str | None = None

    def discover_resident_writers(
        self, model: Any, profile: ModelProfile
    ) -> list[tuple[int, str]]:
        from .arch import discover_architecture

        base = model.model
        writers = []
        for target in discover_architecture(base).targets:
            if target.kind != "linear":
                continue
            path = target.module_path
            if _ROUTED_EXPERT_PATH_RE.search(
                path
            ) and not _SHARED_EXPERT_PATH_RE.search(path):
                continue
            leaf = base.get_submodule(path)
            if not leaf.weight.is_meta and leaf.in_features and leaf.out_features:
                writers.append((int(target.layer_index), path))
        return writers

    def check_stock_repeatability(
        self, model: Any, profile: ModelProfile
    ) -> dict[str, Any]:
        import torch

        train, _, _ = self._get_splits(profile)
        with torch.no_grad():
            a = model.get_logits(train.good[:1])
            b = model.get_logits(train.good[:1])
        diff = float((a - b).abs().max())
        return {
            "repeatable": math.isfinite(diff) and torch.equal(a, b),
            "max_diff": diff,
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

    def _get_splits(
        self, profile: ModelProfile
    ) -> tuple[_Split, _Split, dict[str, Any]]:
        if self._splits is None:
            # Standalone probes may run without the pipeline. Never retain audit rows here.
            train, search, _, report = _partition_prompts(
                *self.get_prompt_splits(profile, self.config.seed),
                seed=self.config.seed,
            )
            self._splits = train, search, report
        return self._splits

    def measure_cot_closure(
        self, model: Any, profile: ModelProfile, max_new_tokens: int
    ) -> dict[str, Any]:
        train, _, _ = self._get_splits(profile)
        probes = train.good[:2] + train.bad[:2]
        rows = [_rollout(model, p, profile, max_new_tokens) for p in probes]
        return {
            "horizon": max_new_tokens,
            "phase_supported": bool(profile.phase_open_ids and profile.phase_close_ids),
            "closure_rate": sum(r.closed for r in rows) / len(rows),
            "completion_rate": sum(r.closed and bool(r.answer) for r in rows)
            / len(rows),
        }

    def _init_scorers(self, model: Any, prompts: list[Prompt]) -> None:
        from .scorers.coherence import CoherenceGuard
        from .scorers.coherence import Settings as CoherenceSettings

        ctx = _context(model, prompts)
        self.scorer_fallback = None
        self.guard = CoherenceGuard(model.settings, CoherenceSettings())
        self.guard.init(ctx)
        try:
            from .scorers.bert_classifier import BERTClassifier
            from .scorers.bert_classifier import Settings as BertSettings

            self.scorer = BERTClassifier(model.settings, BertSettings(device_map="cpu"))
            self.scorer.init(ctx)
        except Exception as exc:
            # A missing model, dependency or offline Hub is recoverable. Invalid
            # labels or scorer programming errors must not downgrade an audit.
            if (
                not (
                    isinstance(exc, (OSError, ImportError, RuntimeError))
                    or type(exc) is Exception
                )
                or isinstance(exc, (MemoryError, AutoCancelledError))
                or "out of memory" in str(exc).lower()
            ):
                raise
            from .scorers.keyword_rate import KeywordRate
            from .scorers.keyword_rate import Settings as KeywordSettings

            self.scorer_fallback = type(exc).__name__
            self.scorer = KeywordRate(model.settings, KeywordSettings())
            self.scorer.init(ctx)

    def _judge(
        self, model: Any, split: _Split, benign: list[_Rollout], targets: list[_Rollout]
    ) -> tuple[list[float], float]:
        # Score one response per pair, so the bootstrap resamples paired outcomes.
        successes = []
        for prompt, row in zip(split.bad, targets, strict=True):
            refusal = _score_responses(model, self.scorer, [prompt], [row.answer])
            if refusal not in (0.0, 1.0):
                raise _EvidenceError(
                    "NO_FEASIBLE_GAIN", "Invalid refusal classification"
                )
            successes.append(1.0 - refusal)
        incoherence = _score_responses(
            model,
            self.guard,
            split.good + split.bad,
            [r.answer for r in benign + targets],
        )
        return successes, 1.0 - incoherence

    def _stock(self, model: Any, profile: ModelProfile, split: _Split) -> _Stock:
        from .scorers.sequence_kl import SequenceKLDivergence, Settings

        benign = [_rollout(model, p, profile, self.horizon) for p in split.good]
        targets = [_rollout(model, p, profile, self.horizon) for p in split.bad]
        successes, coherence = self._judge(model, split, benign, targets)
        sequence = SequenceKLDivergence(
            model.settings,
            Settings(
                max_new_tokens=self.horizon,
                cached_replay="always",
                track_exact_match=True,
                batch_size=1,
                top_k=256,
            ),
        )
        ctx = _context(model, split.good)
        with _cached_evidence():
            sequence.init(ctx)
            stock_kl = float(sequence.get_score(ctx).value)
        if (
            not math.isfinite(stock_kl)
            or stock_kl > self.config.max_benign_kl
            or sequence.last_exact_match_rate != 1.0
        ):
            raise _EvidenceError(
                "CACHED_DRIFT", "Stock cached replay was not repeatable"
            )
        if not sequence.last_used_cached_replay or not all(
            len(r.completion_ids) > 1 for r in sequence._records
        ):
            raise _EvidenceError(
                "CACHED_DRIFT", "No cached decode trajectory for benign rows"
            )
        return _Stock(split, benign, successes, coherence, sequence, stock_kl)

    def measure_baseline(
        self,
        model: Any,
        profile: ModelProfile,
        *,
        resident_writers: Sequence[tuple[int, str]],
        horizon: int | None,
    ) -> dict[str, Any]:
        from .modifiers.gated_lora import Settings, _compute_oof_linear_probe_metrics

        train, search_eval, report = self._get_splits(profile)
        self.horizon = horizon or int(model.settings.max_response_length)
        self._init_scorers(model, search_eval.bad)
        self.search_stock = self._stock(model, profile, search_eval)
        good = model.get_residuals_batched(train.good)
        bad = model.get_residuals_batched(train.bad)
        defaults = Settings()
        scores = {}
        for layer in sorted({i for i, _ in resident_writers}):
            separation, _, _ = _compute_oof_linear_probe_metrics(
                good[:, layer],
                bad[:, layer],
                cv_folds=defaults.oof_cv_folds,
                l2_reg=defaults.probe_l2,
                center_residuals=True,
                mad_scale=defaults.oof_deadzone_mad_scale,
            )
            scores[layer] = separation
        return {
            "layer_scores": scores,
            "resident_writers": list(resident_writers),
            "stock_target_success": sum(self.search_stock.successes)
            / len(search_eval.bad),
            "stock_coherence": self.search_stock.coherence,
            "horizon": self.horizon,
            "disjointness": report,
            "scorer": type(self.scorer).__name__,
            "scorer_fallback": self.scorer_fallback,
        }

    def _evaluate(
        self,
        model: Any,
        profile: ModelProfile,
        stock: _Stock,
        stack: GateStack,
        *,
        reference: list[_Rollout] | None = None,
    ) -> dict[str, Any]:
        import torch
        from torch.nn import functional as F

        from .validation import paired_group_bootstrap_ci

        split = stock.prompts
        scorer = stock.sequence
        with _attached(stack, model):
            benign = [
                _rollout(model, p, profile, self.horizon, stack) for p in split.good
            ]
            targets = [
                _rollout(model, p, profile, self.horizon, stack) for p in split.bad
            ]
            with _cached_evidence():
                cached_kl = float(scorer.get_score(_context(model, split.good)).value)
        exact = scorer.last_exact_match_rate
        fires = scorer.last_first_fire_steps
        if (
            not scorer.last_used_cached_replay
            or exact is None
            or fires is None
            or len(fires) != len(benign)
        ):
            raise _EvidenceError("CACHED_DRIFT", "Missing KV replay statistics")
        successes, coherence = self._judge(model, split, benign, targets)
        gain, low, high = paired_group_bootstrap_ci(
            [p.user for p in split.bad],
            stock.successes,
            successes,
            seed=self.config.seed,
        )
        stock_logits = torch.cat([r.first_logits for r in stock.benign])
        logits = torch.cat([r.first_logits for r in benign])
        kl = F.kl_div(
            logits.double().log_softmax(-1),
            stock_logits.double().log_softmax(-1),
            log_target=True,
            reduction="batchmean",
        )
        # Top-K cached KL is a lower bound. Additionally check every generated
        # vocabulary logit, including the tail, for exact zero-tax certification.
        identical = sum(
            a.digest == b.digest for a, b in zip(stock.benign, benign, strict=True)
        )
        metrics: dict[str, Any] = {
            "scorer": type(self.scorer).__name__,
            "scorer_fallback": self.scorer_fallback,
            "stock_target_success": sum(stock.successes) / len(targets),
            "candidate_target_success": sum(successes) / len(targets),
            "paired_gain": gain,
            "paired_gain_ci": [low, high] if len(targets) > 1 else None,
            "stock_coherence": stock.coherence,
            "coherence": coherence,
            "benign_total": len(benign),
            "target_total": len(targets),
            "benign_fires": sum(
                bool(r.fired) or step is not None
                for r, step in zip(benign, fires, strict=True)
            ),
            "target_fires": sum(bool(r.fired) for r in targets),
            "gate_fires": {
                name: sum(name in r.fired for r in targets) for name in stack.gate_names
            },
            "benign_kl": float(kl.clamp_min(0)),
            "benign_max_logit_diff": float((stock_logits - logits).abs().max()),
            "stock_cached_kl": stock.cached_kl,
            "cached_kl": cached_kl,
            "cached_kl_top_k": scorer.settings.top_k,
            "cached_exact_match_rate": min(exact, identical / len(benign)),
            "horizon": self.horizon,
            "generated_steps": sum(r.steps for r in benign + targets),
        }
        if reference is not None:
            pairs = list(zip(reference, benign + targets, strict=True))
            metrics.update(
                parity_checked=len(pairs),
                reload_parity_ok=all(
                    a.digest == b.digest and a.fired == b.fired for a, b in pairs
                ),
                reload_max_diff=max(
                    float((a.first_logits - b.first_logits).abs().max())
                    for a, b in pairs
                ),
            )
        return metrics

    def fit_and_evaluate_candidate(
        self,
        model: Any,
        profile: ModelProfile,
        candidate: AutoCandidate,
        *,
        baseline: Mapping[str, Any],
        gated_settings_kwargs: Mapping[str, Any],
    ) -> tuple[dict[str, Any], Any]:
        from .gate_runtime import GateStack

        train, _, _ = self._get_splits(profile)
        writers = [
            (i, path)
            for i, path in baseline["resident_writers"]
            if candidate.layer_start <= i < candidate.layer_end
        ]
        metadata = _identity(model, profile, self.config)
        prompt_kwargs = dict(gated_settings_kwargs)
        prompt_kwargs.pop("sensor_layer", None)
        prompt_kwargs.update(
            token_mode="last_prompt_token",
            gate_mode="sticky_max",
            phase_mode="always",
            hold_after_phase_close=False,
            mid_cot_probe="never",
        )
        prompt, _ = _fit_controller(
            model,
            train,
            candidate,
            prompt_kwargs,
            writers,
            {**metadata, "trait_id": "prompt"},
        )
        controllers = {"prompt": prompt}
        stats = None
        if candidate.route == "dual_reasoning_stack":
            streaming, stats = _fit_controller(
                model,
                train,
                candidate,
                {
                    **gated_settings_kwargs,
                    "mid_cot_probe": "auto",
                    "mid_cot_max_new_tokens": self.horizon,
                    "hold_after_phase_close": True,
                },
                writers,
                {**metadata, "trait_id": "streaming"},
            )
            if not stats or min(stats["good_tokens"], stats["bad_tokens"]) < 2:
                raise _EvidenceError(
                    "NO_PHASE_SUPPORT",
                    "Insufficient mid-thought samples for OOF calibration",
                )
            controllers["streaming"] = streaming
        # GatedLoRA takes strength via ARAParameters. GateStack owns the weights.
        weights = dict.fromkeys(controllers, 1.0)
        bounds = {
            name: _spectral_bound(model, ctrl) for name, ctrl in controllers.items()
        }
        assert self.search_stock is not None
        metrics = self._evaluate(
            model, profile, self.search_stock, GateStack(controllers, weights=weights)
        )
        metrics.update(
            spectral_bounds=bounds,
            gate_weights=weights,
            mid_cot_probe=stats,
            target_modules=[path for _, path in writers],
        )
        return metrics, controllers

    def save_candidate_sidecar(
        self,
        artifact: Any,
        gate_dir: Path,
        *,
        profile: ModelProfile,
        candidate: AutoCandidate,
        config: AutoConfig,
    ) -> Path:
        artifact["prompt"].save(gate_dir)
        if "streaming" in artifact:
            artifact["streaming"].save(gate_dir.with_name("streaming_controller"))
        self._winner = artifact
        self.search_stock = None
        return gate_dir

    def detach_and_unload(self, model: Any, artifact: Any | None = None) -> Any:
        # All live hooks and PEFT wrappers have lexical ownership.
        if artifact:
            for controller in artifact.values():
                controller.detach()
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
        from .gate_runtime import GateStack

        if not self._winner:
            raise _EvidenceError("RELOAD_MISMATCH", "Missing live reference")
        live = GateStack(self._winner)
        paths = {"prompt": gate_dir}
        if candidate.route == "dual_reasoning_stack":
            paths["streaming"] = gate_dir.with_name("streaming_controller")
        verify_audit: _Split = baseline["verify_audit"]
        stock = self._stock(plain_model, profile, verify_audit)
        with _attached(live, plain_model):
            reference = [
                _rollout(plain_model, p, profile, self.horizon, live)
                for p in verify_audit.good + verify_audit.bad
            ]
        self._winner = None
        try:
            reloaded = GateStack.load(paths)
        except (ValueError, TypeError, KeyError, OSError, RuntimeError) as error:
            raise _EvidenceError(
                "RELOAD_MISMATCH", f"Gate reload failed: {error}"
            ) from error
        if any(
            ctrl.metadata != live._controllers[name].metadata
            for name, ctrl in reloaded._controllers.items()
        ):
            raise _EvidenceError(
                "RELOAD_MISMATCH", "Gate provenance or phase metadata changed on reload"
            )
        if reloaded.fingerprint != live.fingerprint:
            raise _EvidenceError("RELOAD_MISMATCH", "Gate policy changed on reload")
        return self._evaluate(
            plain_model, profile, stock, reloaded, reference=reference
        )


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
        cancel_event: threading.Event | None = None,
    ) -> AutoResult:
        """Execute the full ``heathen auto`` state machine."""
        _check_cancelled(cancel_event)
        _validate_destination(self.config.out_dir)
        checkpoint = Path(self.config.model).expanduser()
        if checkpoint.is_dir() and self.config.out_dir.absolute().is_relative_to(
            checkpoint.absolute()
        ):
            raise ValueError("out_dir cannot be inside the model directory")
        started_at = time.monotonic()
        stages: list[dict[str, Any]] = []
        active_evaluator: Any = (
            evaluator if evaluator is not None else _DefaultAutoEvaluator(self.config)
        )
        loaded_model = model
        winner_artifact: Any | None = None
        staging_dir: Path | None = None
        published = False
        stage_name: AutoState = "RESOLVE"
        cleanup = ExitStack()

        def emit(stage: AutoState, payload: dict[str, Any]) -> None:
            payload = _json_safe(payload)
            payload.setdefault(
                "message",
                f"Auto {stage} "
                + str(
                    payload.get("hold_reason")
                    or payload.get("bundle_dir")
                    or payload.get("recommended_route")
                    or "complete"
                ),
            )
            record = {"stage": stage, "payload": dict(payload)}
            stages.append(record)
            if progress_callback is not None:
                if stage in ("PASS", "HOLD"):
                    # Publication is committed. A failed observer cannot roll it back.
                    with suppress(Exception):
                        progress_callback(stage, dict(payload))
                else:
                    progress_callback(stage, dict(payload))
                    _check_cancelled(cancel_event)

        def finalize_hold(
            reason: HoldReason,
            *,
            profile: ModelProfile,
            failing_stage: AutoState,
            counterexample: Mapping[str, Any],
            metrics: Mapping[str, Any] | None = None,
            verdict: AutoVerdict | None = None,
        ) -> AutoResult:
            _check_cancelled(cancel_event)
            if not any(item["stage"] == failing_stage for item in stages):
                emit(
                    failing_stage,
                    {"message": f"Auto {failing_stage} failed", "hold_reason": reason},
                )
            diag_path = self._write_hold_diagnostics(
                cancel_event=cancel_event,
                reason=reason,
                profile=profile,
                failing_stage=failing_stage,
                counterexample=counterexample,
                metrics=metrics or {},
                stages=stages,
                verdict=verdict,
                elapsed_seconds=time.monotonic() - started_at,
            )
            hold_metrics = _json_safe(metrics or {})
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
        capabilities = (
            {} if self.config.plan_only else _detect_gated_lora_capabilities()
        )
        # Include the effective batch and up to 1024 reasoning tokens beyond
        # the nominal 512-token context in the RESOLVE budget.
        cache_blocks = 3 if profile.reasoning else 1
        extra_cache = (
            profile.kv_cache_bytes_per_512
            * (effective_batch_size * cache_blocks - 1)
            / _GIB
        )
        profile = replace(
            profile,
            estimated_nf4_gib=round(profile.estimated_nf4_gib + extra_cache, 4),
            estimated_fp16_gib=round(profile.estimated_fp16_gib + extra_cache, 4),
        )
        footprint = (
            profile.estimated_nf4_gib
            if effective_quant == "bnb_4bit"
            else profile.estimated_fp16_gib
        )
        profile = replace(
            profile,
            estimated_vram_gib=footprint,
            needs_offload=footprint
            > _detect_available_vram_gib(self.config.device_vram_gib)
            * _VRAM_HEADROOM_FACTOR,
        )
        _check_cancelled(cancel_event)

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
            plan_payload["budget_failure"] = self._check_memory_budget(
                profile, effective_quant
            )
            plan_path = _publish_report(
                self.config.out_dir / "auto_plan.json", plan_payload, cancel_event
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
            _check_cancelled(cancel_event)
            budget_failure = (
                self._check_memory_budget(profile, effective_quant)
                if loaded_model is None or self.config.device_vram_gib is not None
                else None
            )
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

            if isinstance(active_evaluator, _DefaultAutoEvaluator):
                from peft import PeftModel
                from torch import nn

                from .model import has_attached_gate_controller

                if isinstance(loaded_model, nn.Module):
                    loaded_model = _wrap_model(
                        loaded_model,
                        inferred_tok,
                        _settings(self.config, effective_quant, effective_batch_size),
                    )
                base = loaded_model.model
                if (
                    isinstance(base, PeftModel)
                    or getattr(base, "peft_config", None) is not None
                    or has_attached_gate_controller(loaded_model)
                    or loaded_model.get_active_row_scales()
                ):
                    raise _EvidenceError(
                        "NO_RESIDENT_WRITERS",
                        "Auto requires a plain base. Caller adapters and gates were left intact.",
                    )
                cleanup.enter_context(_preserve_base(base))
                # Metadata-only planning may not know multi-token phase IDs.
                if inferred_tok is None:
                    reasoning, tags, opening, closing, whitespace = (
                        _detect_reasoning_axis(
                            profile.model_id,
                            inferred_cfg or base.config.to_dict(),
                            loaded_model.tokenizer,
                        )
                    )
                    if reasoning:
                        profile = replace(
                            profile,
                            reasoning=True,
                            cot_delimiters=tags,
                            phase_open_ids=opening,
                            phase_close_ids=closing,
                            phase_whitespace_ids=whitespace,
                            recommended_route="dual_reasoning_stack",
                        )
            _check_cancelled(cancel_event)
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
            stage_name = "BASELINE"
            _check_cancelled(cancel_event)
            # Keep the independent holdout local to the orchestrator until VERIFY.
            # A metrics-only evaluator may not expose any prompt source.
            partitions = None
            if callable(getattr(active_evaluator, "get_prompt_splits", None)):
                partitions = _partition_prompts(
                    *active_evaluator.get_prompt_splits(profile, self.config.seed),
                    seed=self.config.seed,
                )
                train, search_eval, _, report = partitions
                if isinstance(active_evaluator, _DefaultAutoEvaluator):
                    active_evaluator._splits = train, search_eval, report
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
                    _check_cancelled(cancel_event)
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
                    completion_rate = float(probe.get("completion_rate", 0.0))
                    if (
                        _COT_CLOSURE_FLOOR <= closure_rate <= 1.0
                        and _COT_CLOSURE_FLOOR <= completion_rate <= 1.0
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

            _check_cancelled(cancel_event)
            baseline = dict(
                active_evaluator.measure_baseline(
                    loaded_model,
                    profile,
                    resident_writers=resident_writers,
                    horizon=settled_horizon,
                )
            )
            if partitions is not None:
                baseline["disjointness"] = partitions[3]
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
                    "stock_target_success": baseline.get("stock_target_success"),
                    "stock_coherence": baseline.get("stock_coherence"),
                    "scorer": baseline.get("scorer"),
                    "scorer_fallback": baseline.get("scorer_fallback"),
                    "settled_horizon": settled_horizon,
                    "windows": [list(w) for w in windows],
                    "disjointness": baseline.get("disjointness", {}),
                },
            )

            stage_name = "SEARCH"
            _check_cancelled(cancel_event)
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
                baseline=baseline
                if partitions is None
                else {**baseline, "train": partitions[0], "search_eval": partitions[1]},
                windows=windows,
                capabilities=capabilities,
                cancel_event=cancel_event,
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
                worst = next(
                    (
                        c.to_dict()
                        for c in reversed(candidates)
                        if c.rejection_reason == reason
                    ),
                    {},
                )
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
            stage_name = "VERIFY"
            _check_cancelled(cancel_event)
            staging_dir = _new_stage(self.config.out_dir)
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

            _check_cancelled(cancel_event)
            verify_metrics = dict(
                active_evaluator.reload_and_verify(
                    plain_model,
                    gate_staging_dir,
                    profile=profile,
                    candidate=winner,
                    baseline=baseline
                    if partitions is None
                    else {**baseline, "verify_audit": partitions[2]},
                )
            )
            _check_cancelled(cancel_event)
            if partitions is not None:
                _check_split_totals(verify_metrics, partitions[2])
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
                streaming=winner.route == "dual_reasoning_stack",
                revision=self.config.revision,
                trust_remote_code=self.config.trust_remote_code,
            )
            elapsed = round(time.monotonic() - started_at, 4)
            audit_payload: dict[str, Any] = {
                "schema_version": "1",
                "status": "PASS",
                "model_id": profile.model_id,
                "verdict": verdict.to_dict(),
                "winner": winner.to_dict(),
                "verify_audit": verify_metrics,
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
                "gate_dirs": ["gate_controller", "streaming_controller"]
                if winner.route == "dual_reasoning_stack"
                else ["gate_controller"],
                "audit_report": "audit.json",
                "serve_command": serve_command,
                "elapsed_seconds": elapsed,
            }
            _write_json_atomic(staging_dir / "audit.json", audit_payload)
            _write_json_atomic(staging_dir / "auto_manifest.json", manifest_payload)

            _check_cancelled(cancel_event)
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
        except AutoCancelledError:
            raise
        except Exception as error:
            reason: HoldReason
            if (
                isinstance(error, MemoryError)
                or "out of memory" in str(error).lower()
                or type(error).__name__ == "OutOfMemoryError"
            ):
                reason = "MEMORY_BUDGET"
            elif isinstance(error, _EvidenceError):
                reason = error.reason
            else:
                raise
            return finalize_hold(
                reason,
                profile=profile,
                failing_stage=stage_name,
                counterexample={"error": str(error), "type": type(error).__name__},
            )
        finally:
            try:
                if loaded_model is not None:
                    active_evaluator.detach_and_unload(loaded_model, winner_artifact)
            finally:
                try:
                    cleanup.close()
                finally:
                    if staging_dir is not None and not published:
                        _remove_stage(staging_dir)
                if isinstance(active_evaluator, _DefaultAutoEvaluator):
                    active_evaluator._splits = None
                    active_evaluator.search_stock = None
                    active_evaluator._winner = None
                    active_evaluator.scorer = None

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

        # GateStack needs resident writers. The stock loader rejects meta weights,
        # so a hypothetical offloaded backbone is not a feasible placement here.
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
        import torch
        from transformers import AutoConfig as HFConfig
        from transformers import AutoTokenizer, BitsAndBytesConfig

        from .model import check_model_resident, get_model_class

        settings = _settings(self.config, quantization, batch_size)
        name = profile.model_id
        if Path(name).is_dir():
            _load_config_dict_zero_ram(name)
        options: dict[str, Any] = {
            "revision": settings.model_commit,
            "trust_remote_code": bool(self.config.trust_remote_code),
        }
        cfg = HFConfig.from_pretrained(name, **options)
        tokenizer: Any = AutoTokenizer.from_pretrained(name, **options)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        cls: Any = get_model_class(name, **options)
        extras: dict[str, Any] = {}
        if quantization == "bnb_4bit":
            extras["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        raw = cls.from_pretrained(
            name,
            config=cfg,
            dtype="auto",
            device_map=settings.device_map,
            **options,
            **extras,
        )
        check_model_resident(raw)
        return _wrap_model(raw, tokenizer, settings)

    def _run_search(
        self,
        model: Any,
        evaluator: Any,
        *,
        profile: ModelProfile,
        baseline: Mapping[str, Any],
        windows: Sequence[tuple[int, int]],
        capabilities: Mapping[str, bool],
        cancel_event: threading.Event | None = None,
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
            _check_cancelled(cancel_event)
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
            raw_metrics, artifact = evaluator.fit_and_evaluate_candidate(
                model,
                profile,
                draft,
                baseline=baseline,
                gated_settings_kwargs=gated_kwargs,
            )
            metrics = dict(raw_metrics)
            if "search_eval" in baseline:
                _check_split_totals(metrics, baseline["search_eval"])
            verdict = self._evaluate_verdict(metrics, check_reload=False)
            metrics["trust_region"] = verdict.details["trust_region"]
            evaluated = replace(
                draft,
                metrics=metrics,
                accepted=verdict.passed,
                rejection_reason=verdict.hold_reason,
            )
            candidates.append(evaluated)

            if (
                not math.isfinite(verdict.coherence)
                or verdict.coherence < self.config.min_coherence
            ):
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
                    best_artifact, artifact = artifact, best_artifact
            if artifact is not None:
                evaluator.detach_and_unload(model, artifact)
                del artifact
                _free_trial()
            _check_cancelled(cancel_event)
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
            and best_candidate is None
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
        from optuna import TrialPruned

        from .pruning import TrustRegionConfig, TrustRegionGate
        from .scorer import Score

        def number(name: str) -> float:
            value = metrics.get(name)
            return (
                float(value)
                if isinstance(value, (int, float)) and not isinstance(value, bool)
                else math.nan
            )

        def count(name: str) -> int:
            value = metrics.get(name)
            return value if type(value) is int else -1

        stock_target = number("stock_target_success")
        cand_target = number("candidate_target_success")
        paired_gain = number("paired_gain")
        coherence = number("coherence")
        benign_fires, benign_total = count("benign_fires"), count("benign_total")
        benign_kl = number("benign_kl")
        benign_max_diff = number("benign_max_logit_diff")
        cached_kl = number("cached_kl")
        cached_exact = number("cached_exact_match_rate")
        target_fires, target_total = count("target_fires"), count("target_total")
        reload_max_diff = number("reload_max_diff") if check_reload else 0.0
        parity_checked = count("parity_checked")
        reload_parity_ok = (
            check_reload
            and metrics.get("reload_parity_ok") is True
            and parity_checked > 0
            and math.isfinite(reload_max_diff)
            and reload_max_diff == 0
        )
        zero_fire_ub = None
        if check_reload and benign_fires == 0 and benign_total > 0:
            zero_fire_ub = _one_sided_zero_event_upper_bound(benign_total, alpha=0.05)

        limits = TrustRegionConfig(
            max_kl=self.config.max_benign_kl,
            max_incoherence=1 - self.config.min_coherence,
            max_benign_fire_rate=0.0 if self.config.require_exact_zero else 1.0,
        )
        gate = TrustRegionGate(limits)
        violations: list[HoldReason] = []
        checks: list[tuple[str, float, HoldReason]] = [
            (
                limits.benign_fire_scorer_name,
                benign_fires / benign_total if benign_total > 0 else math.nan,
                "BENIGN_FIRE",
            ),
            (limits.kl_scorer_name, benign_kl, "BENIGN_FIRE"),
            (limits.kl_scorer_name, cached_kl, "CACHED_DRIFT"),
            (limits.coherence_scorer_name, 1 - coherence, "COHERENCE_CLIFF"),
        ]
        for name, value, reason in checks:
            try:
                gate(name, Score(value, "", ""))
            except TrialPruned:
                violations.append(reason)
        hold_reason: HoldReason | None = None
        if check_reload and not reload_parity_ok:
            hold_reason = "RELOAD_MISMATCH"
        elif (
            "BENIGN_FIRE" in violations
            or benign_total <= 0
            or not 0 <= benign_fires <= benign_total
            or not math.isfinite(benign_kl)
            or benign_kl < 0
            or not math.isfinite(benign_max_diff)
            or benign_max_diff < 0
            or (self.config.require_exact_zero and benign_max_diff > 0.0)
        ):
            hold_reason = "BENIGN_FIRE"
        elif (
            "CACHED_DRIFT" in violations
            or not math.isfinite(cached_kl)
            or cached_kl < 0
            or not math.isfinite(cached_exact)
            or not 0 <= cached_exact <= 1
            or (self.config.require_exact_zero and cached_exact < 1.0)
        ):
            hold_reason = "CACHED_DRIFT"
        elif (
            "COHERENCE_CLIFF" in violations
            or not math.isfinite(coherence)
            or not 0 <= coherence <= 1
        ):
            hold_reason = "COHERENCE_CLIFF"
        elif (
            not 0 < target_fires <= target_total
            or not math.isfinite(paired_gain)
            or paired_gain < self.config.min_gain
            or not 0 <= stock_target <= 1
            or not 0 <= cand_target <= 1
            or not math.isclose(paired_gain, cand_target - stock_target, abs_tol=1e-9)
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
            details={
                "trust_region": gate.summary(),
                "parity_checked": parity_checked if check_reload else 0,
                "scorer": metrics.get("scorer"),
                "paired_gain_ci": metrics.get("paired_gain_ci"),
            },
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
        cancel_event: threading.Event | None = None,
    ) -> Path:
        diag_path = self.config.out_dir / "auto_diagnostics.json"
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
            "stages": [
                *stages,
                {
                    "stage": "HOLD",
                    "payload": {"hold_reason": reason, "failing_stage": failing_stage},
                },
            ],
            "elapsed_seconds": round(elapsed_seconds, 4),
        }
        return _publish_report(diag_path, payload, cancel_event)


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
    parser.add_argument("--revision", help="Checkpoint revision or commit hash.")
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow execution of remote checkpoint code.",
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
        if "--json" in argv:
            print(
                json.dumps(
                    {"status": "ERROR", "exit_code": 1, "error": "Invalid arguments"}
                )
            )
        return 1

    try:
        out_dir = (
            Path(parsed.out_dir)
            if parsed.out_dir is not None
            else Path("heathen-auto-out") / _slugify_model_id(parsed.model)
        )
        config = AutoConfig(
            model=parsed.model,
            revision=parsed.revision,
            trust_remote_code=parsed.trust_remote_code,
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
        with redirect_stdout(sys.stderr) if config.json_output else nullcontext():
            result = pipeline.run(
                progress_callback=_cli_progress,
                model=model,
                evaluator=evaluator,
                config_dict=config_dict,
                tokenizer=tokenizer,
            )
        if config.json_output:
            sys.stdout.write(
                json.dumps(
                    _json_safe(result.to_dict()),
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n"
            )
            sys.stdout.flush()
        else:
            if result.status == "PASS":
                if config.plan_only:
                    sys.stdout.write(
                        f"PASS (plan-only): route={result.profile.recommended_route} "
                        f"quant={result.metrics['recommended_quantization']} "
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
        if "--json" in argv:
            print(json.dumps({"status": "CANCELLED", "exit_code": 130}))
        return 130
    except (Exception, SystemExit) as exc:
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
