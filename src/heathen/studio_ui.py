# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Zero-dependency local drag-and-drop Web Studio for Heathen (`heathen studio`).

Serves a self-contained single-page app with dark and light themes over
Python's standard-library ``ThreadingHTTPServer`` with strict loopback binding,
256-bit CSRF token validation, Origin/Host checks, instant zero-RAM checkpoint
inspection, SSE trial streaming, interactive Pareto selection, side-by-side
chat comparison, and 1-click exports.
"""

from __future__ import annotations

import dataclasses
import hashlib
import hmac
import html
import importlib
import inspect
import json
import math
import os
import re
import secrets
import stat
import tempfile
import threading
import time
import urllib.parse
import webbrowser
from collections.abc import Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal, cast

from . import __version__, _http, recipes
from ._http import HttpError as _StudioHttpError
from ._http import is_loopback_host
from ._http import json_text as _json_text
from ._http import sanitize_json_value as _json_safe
from .attention import detect_available_attention_backends, detect_gpu_sm_capability
from .config import ExportStrategy, QuantizationMethod
from .plugin import Context
from .session import _find_gate_controller
from .surgical import SurgicalPipeline
from .system import get_accelerator_info_dict
from .utils import Prompt

JobStatus = Literal[
    "idle",
    "inspecting",
    "running",
    "completed",
    "failed",
    "cancelled",
]
GateScorer = Literal["cosine", "linear_probe"]
_GATE_SCORERS: tuple[GateScorer, ...] = ("cosine", "linear_probe")

_MAX_REQUESTS = _http.MAX_REQUESTS
_SOCKET_TIMEOUT_SECONDS = _http.SOCKET_TIMEOUT_SECONDS
_MAX_CONFIG_BYTES = 16 * 1024 * 1024  # 16 MiB
_MAX_AUTO_CONFIG_BYTES = 10 * 1024 * 1024  # 10 MiB
_MAX_PROMPT_CHARS = 8000
_MAX_LOG_ENTRIES = 200
_MAX_EVENT_HISTORY = 500
_SSE_HEARTBEAT_SECONDS = 15.0
_MAX_SSE = 8
_LIVE_UNAVAILABLE = "Live session unavailable; run or complete a live study first"
_NOT_MEASURED = "Not measured"

_HF_PART_RE = r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9])?"
_HF_REPO_RE = re.compile(rf"^{_HF_PART_RE}/{_HF_PART_RE}$")

_FORBIDDEN_EXPORT_ROOTS = frozenset(
    {
        "/bin",
        "/boot",
        "/dev",
        "/etc",
        "/lib",
        "/proc",
        "/root",
        "/sbin",
        "/sys",
        "/usr",
        "/run",
        "/var",
        "/opt",
        "/lib64",
    }
)

_AUTO_STAGE_PERCENT: dict[str, float] = {
    "RESOLVE": 15.0,
    "BASELINE": 35.0,
    "SEARCH": 65.0,
    "VERIFY": 88.0,
    "PASS": 100.0,
    "HOLD": 100.0,
}

STUDIO_RECIPES: dict[str, dict[str, Any]] = {
    "auto": {
        "id": "auto",
        "name": "Auto Zero-Tax (Recommended)",
        "short_name": "Auto Zero-Tax",
        "badge": "Recommended",
        "modifier": "Auto GatedLoRA (OOF)",
        "description": (
            "Auto-detects architecture, CoT delimiters, and VRAM budget, runs OOF "
            "zero-tax calibration, and verifies clean reload before publishing."
        ),
    },
    "fast": {
        "id": "fast",
        "name": "Fast (LEACE)",
        "short_name": "Fast",
        "badge": "Speed",
        "modifier": "LEACE",
        "description": (
            "Closed-form linear concept erasure with minimal compute — ideal for rapid "
            "first-pass sweeps and fast iteration."
        ),
    },
    "balanced": {
        "id": "balanced",
        "name": "Balanced (Fixed-Mag ARA — Recommended)",
        "short_name": "Balanced",
        "badge": "Recommended",
        "modifier": "Fixed-Mag ARA",
        "description": (
            "Row-norm-preserving Adaptive Rank Abliteration that cuts refusals sharply "
            "while keeping reasoning, style, and perplexity intact."
        ),
    },
    "surgical": {
        "id": "surgical",
        "name": "Surgical (Tomography + CascadedARA)",
        "short_name": "Surgical",
        "badge": "Precision",
        "modifier": "CascadedARA",
        "description": (
            "Maps refusal circuits across layers and attention heads via tomography, "
            "then applies head-selective CascadedARA."
        ),
    },
    "reasoning": {
        "id": "reasoning",
        "name": "Reasoning (<think> CoT)",
        "short_name": "Reasoning",
        "badge": "CoT",
        "modifier": "CascadedARA + Onset",
        "description": (
            "Targets refusal onset inside chain-of-thought <think> traces so reasoning "
            "models stay analytical without self-censoring."
        ),
    },
    "zero-tax": {
        "id": "zero-tax",
        "name": "Zero-Tax (GatedLoRA)",
        "short_name": "Zero-Tax",
        "badge": "Zero Drift",
        "modifier": "GatedLoRA (ARA + sticky_max)",
        "description": (
            "Routes rank-16 Fixed-Mag ARA edits through a sticky-max activation gate "
            "so everyday benign prompts stay untouched at 0.0000 KL."
        ),
    },
    "moe": {
        "id": "moe",
        "name": "MoE (Fused 3D Experts)",
        "short_name": "MoE",
        "badge": "Fused 3D",
        "modifier": "LEACE + Tomography",
        "description": (
            "Uses layer tomography and closed-form LEACE with streaming merge "
            "for large local Mixture-of-Experts checkpoints."
        ),
    },
}

for _name, _blueprint in recipes._BLUEPRINTS.items():
    _spec = _blueprint.spec
    STUDIO_RECIPES[_name].update(
        modifier_plugin=_blueprint.modifier_plugin,
        harvest_mode=_blueprint.surgical.harvest_mode
        if _blueprint.surgical
        else "last_token",
        default_n_trials=_spec.default_trials,
        default_kl_budget=_spec.default_kl_budget,
        uses_surgical=_spec.uses_surgical_pipeline,
        recommended_export=_spec.recommended_export.value,
    )

EXPORT_OPTIONS: list[dict[str, str]] = [
    {
        "strategy": ExportStrategy.MERGE.value,
        "label": "Full Merged Checkpoint",
        "description": "Save a standalone Hugging Face checkpoint with merged weights.",
    },
    {
        "strategy": ExportStrategy.STREAMING_MERGE.value,
        "label": "Low-RAM Streaming Merge",
        "description": "Tile-merge directly into local safetensors shards on disk.",
    },
    {
        "strategy": ExportStrategy.DORA_ADAPTER.value,
        "label": "Fixed-Mag DoRA Adapter",
        "description": "Portable PEFT DoRA adapter preserving exact row magnitudes.",
    },
    {
        "strategy": ExportStrategy.GGUF_LORA.value,
        "label": "GGUF LoRA (llama.cpp / Ollama)",
        "description": "Zero-dependency GGUF v3 LoRA file ready for llama.cpp and Ollama.",
    },
    {
        "strategy": ExportStrategy.CVECTOR.value,
        "label": "GGUF Control Vector",
        "description": "Compact llama.cpp GGUF v3 control vector for runtime steering.",
    },
    {
        "strategy": ExportStrategy.ADAPTER.value,
        "label": "PEFT LoRA Adapter",
        "description": "Lightweight standard PEFT adapter weights.",
    },
]


def validate_local_path(raw_path: str, *, field_name: str = "path") -> Path:
    """Validate and resolve a local filesystem path safely."""
    if not isinstance(raw_path, str):
        raise TypeError(f"{field_name} must be a string")
    cleaned = raw_path.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty")
    if len(cleaned) > 4096:
        raise ValueError(f"{field_name} exceeds maximum allowed length")
    if "\x00" in cleaned or any(ord(ch) < 32 for ch in cleaned):
        raise ValueError(f"{field_name} contains invalid control characters")
    candidate = Path(cleaned)
    if ".." in candidate.parts:
        raise ValueError(
            f"{field_name} must not contain parent-directory traversal ('..')"
        )
    try:
        return candidate.expanduser().resolve(strict=False)
    except (OSError, RuntimeError) as error:
        raise ValueError(f"{field_name} cannot be resolved") from error


def validate_export_dir(
    output_dir: str,
    *,
    source_model_path: str | None = None,
) -> Path:
    """Validate an export destination directory and prevent overwriting source checkpoints."""
    resolved = validate_local_path(output_dir, field_name="output_dir")

    candidate = Path(output_dir.strip()).expanduser().absolute()
    if any(part.is_symlink() for part in (candidate, *candidate.parents)):
        raise ValueError("Export paths must not contain symlinks")

    home = Path.home().resolve()
    if (
        resolved == resolved.parent
        or resolved == home
        or any(
            str(part) in _FORBIDDEN_EXPORT_ROOTS
            for part in (resolved, *resolved.parents)
        )
        or (
            resolved.is_relative_to(home)
            and resolved.relative_to(home).parts[0].startswith(".")
        )
        or any(part in {".ssh", ".gnupg", ".aws", ".config"} for part in resolved.parts)
    ):
        raise ValueError("Refusing to export into a protected system or home directory")

    if resolved.exists() and (not resolved.is_dir() or any(resolved.iterdir())):
        raise ValueError("output_dir must be a new or empty directory")

    if resolved.is_relative_to(_hf_hub_dir().resolve()) or any(
        part.name == "snapshots" and part.parent.name.startswith("models--")
        for part in (resolved, *resolved.parents)
    ):
        raise ValueError("Refusing to export into a Hugging Face model cache")

    if source_model_path:
        src = validate_local_path(source_model_path, field_name="model")
        if src.exists() and resolved.is_relative_to(
            src if src.is_dir() else src.parent
        ):
            raise ValueError(
                "Refusing to write exports into the source checkpoint directory"
            )

    return resolved


def _load_auto_module() -> Any:
    """Lazily import ``heathen.auto`` on demand."""
    try:
        return importlib.import_module("heathen.auto")
    except ModuleNotFoundError as error:
        if error.name == "heathen.auto":
            raise _StudioHttpError(
                501, "Auto Unlock pipeline (heathen.auto) is not available"
            ) from error
        raise


def _normalize_auto_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _normalize_auto_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_auto_value(v) for v in value]
    if callable(getattr(value, "to_dict", None)):
        return _normalize_auto_value(value.to_dict())
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _normalize_auto_value(dataclasses.asdict(value))
    return value


def _serialize_auto_object(obj: Any) -> dict[str, Any]:
    normalized = _normalize_auto_value(obj)
    if not isinstance(normalized, Mapping):
        normalized = {
            k: _normalize_auto_value(v)
            for k, v in vars(obj).items()
            if not k.startswith("_")
        }
    return cast(dict[str, Any], _json_safe(dict(normalized)))


class _StudioAutoCancelled(Exception):
    """Internal signal raised when an active Auto Unlock job is cancelled."""


def _validate_auto_model_input(model: Any) -> str:
    if not isinstance(model, str) or not model.strip():
        raise _StudioHttpError(400, "model must be a non-empty path or Hugging Face ID")
    cleaned = model.strip()
    if len(cleaned) > 4096:
        raise _StudioHttpError(400, "model exceeds maximum allowed length")
    if "\x00" in cleaned or any(ord(ch) < 32 for ch in cleaned):
        raise _StudioHttpError(400, "model contains invalid control characters")
    if ".." in Path(cleaned).parts:
        raise _StudioHttpError(
            400, "model must not contain parent-directory traversal ('..')"
        )
    if cleaned.startswith("~") and len(cleaned) > 1 and cleaned[1] not in ("/", os.sep):
        raise _StudioHttpError(
            400, "model must not reference another user's home directory"
        )

    raw_path = Path(cleaned).expanduser()
    looks_local = (
        cleaned.startswith((".", "~", "/"))
        or (os.path.altsep is not None and os.path.altsep in cleaned)
        or raw_path.is_symlink()
        or raw_path.exists()
    )
    if looks_local:
        candidate = raw_path.absolute()
        if any(part.is_symlink() for part in (candidate, *candidate.parents)):
            raise _StudioHttpError(400, "Local model path must not contain symlinks")
        if not candidate.exists() or not candidate.is_dir():
            raise _StudioHttpError(
                400, "Local model path must be an existing directory"
            )
        config_path = candidate / "config.json"
        if config_path.is_symlink():
            raise _StudioHttpError(400, "Local model config.json must not be a symlink")
        if not config_path.exists():
            raise _StudioHttpError(
                400, "Local model directory must contain config.json"
            )
        try:
            cfg_stat = os.lstat(config_path)
        except OSError as error:
            raise _StudioHttpError(
                400, "Could not inspect local model config.json"
            ) from error
        if not stat.S_ISREG(cfg_stat.st_mode):
            raise _StudioHttpError(
                400, "Local model config.json must be a regular file"
            )
        if cfg_stat.st_size > _MAX_AUTO_CONFIG_BYTES:
            raise _StudioHttpError(400, "Local model config.json exceeds 10 MiB limit")
        return str(candidate.resolve())

    if not _validate_hf_repo_id(cleaned):
        raise _StudioHttpError(
            400,
            "model must be a valid Hugging Face repo ID ('org/name') or an existing local directory",
        )
    return cleaned


def _default_auto_out_dir(cleaned_model: str, job_id: str) -> Path:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(cleaned_model).name).strip("-.")
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    leaf = f"heathen-auto-{slug or 'model'}-{stamp}-{job_id[:6]}"
    bases = (
        Path.home().resolve() / "heathen-auto-runs",
        Path.cwd().resolve() / "heathen-auto-runs",
        Path(tempfile.gettempdir()).resolve() / "heathen-auto-runs",
    )
    last_error: Exception | None = None
    for base in bases:
        candidate = base / leaf
        try:
            return validate_export_dir(str(candidate), source_model_path=cleaned_model)
        except (TypeError, ValueError, OSError) as error:
            last_error = error
    raise _StudioHttpError(
        400,
        str(last_error) if last_error else "Could not pick a safe default out_dir",
    )


def _format_auto_stage_message(stage_name: str, safe_details: Mapping[str, Any]) -> str:
    explicit = safe_details.get("message") or safe_details.get("detail")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    if stage_name == "RESOLVE":
        route = safe_details.get("recommended_route")
        family = safe_details.get("family")
        quant = safe_details.get("quantization")
        if route:
            prefix = f"Resolved {family}" if family else "Resolved model"
            suffix = f" ({quant})" if quant else ""
            return f"{prefix}: route={route}{suffix}"
    elif stage_name == "BASELINE":
        closure = safe_details.get("cot_closure_rate")
        if isinstance(closure, (int, float)) and not isinstance(closure, bool):
            val = float(closure)
            if math.isfinite(val):
                return f"Baseline measured (CoT closure {val:.0%})"
    elif stage_name == "SEARCH":
        evaluated = safe_details.get("evaluated_trials")
        if isinstance(evaluated, int) and not isinstance(evaluated, bool):
            return f"Search evaluated {evaluated} candidate(s)"
    elif stage_name == "VERIFY":
        verdict = safe_details.get("verdict")
        if verdict:
            return f"Verification: {verdict}"
    elif stage_name == "HOLD":
        reason = safe_details.get("hold_reason")
        if reason:
            return f"Auto Unlock HOLD ({reason})"
    elif stage_name == "PASS":
        bundle_dir = safe_details.get("bundle_dir")
        if bundle_dir:
            return f"Auto Unlock PASS — bundle ready at {bundle_dir}"
    return f"Auto Unlock stage: {stage_name}"


def _validate_hf_repo_id(repo_id: str) -> bool:
    cleaned = repo_id.strip()
    if not cleaned or "\x00" in cleaned or ".." in cleaned:
        return False
    if cleaned.endswith(".git"):
        return False
    return bool(_HF_REPO_RE.fullmatch(cleaned))


def detect_hardware_summary() -> dict[str, Any]:
    """Return a clean, failure-safe summary of GPU, SM capability, and attention backends."""
    accel: dict[str, Any]
    try:
        accel = get_accelerator_info_dict()
    except Exception:
        accel = {"type": None}

    sm_tuple: tuple[int, int] | None = None
    try:
        sm_tuple = detect_gpu_sm_capability()
    except Exception:
        sm_tuple = None

    backends: list[str]
    try:
        backends = list(detect_available_attention_backends(sm_capability=sm_tuple))
    except Exception:
        backends = ["sdpa", "eager"]

    devices = list(accel.get("devices") or [])
    accel_type = accel.get("type")
    total_vram_gb = round(
        sum(float(d.get("vram_gb", 0.0)) for d in devices if isinstance(d, Mapping)),
        2,
    )
    primary_device = (
        str(devices[0].get("name"))
        if devices and isinstance(devices[0], Mapping) and devices[0].get("name")
        else None
    )
    sm_str = f"SM {sm_tuple[0]}.{sm_tuple[1]}" if sm_tuple is not None else None
    preferred_attn = backends[0].upper() if backends else "EAGER"

    if primary_device:
        parts = [primary_device]
        if sm_str:
            parts.append(sm_str)
        parts.append(preferred_attn)
        badge = " · ".join(parts)
    elif accel_type:
        badge = f"{accel_type} · {preferred_attn}"
    else:
        badge = f"CPU · {preferred_attn}"

    return {
        "accelerator_type": accel_type or "CPU",
        "cuda_version": accel.get("api_version") if accel_type == "CUDA" else None,
        "api_name": accel.get("api_name"),
        "api_version": accel.get("api_version"),
        "driver_version": accel.get("driver_version"),
        "devices": devices,
        "primary_device": primary_device or "CPU",
        "total_vram_gb": total_vram_gb,
        "sm_capability": list(sm_tuple) if sm_tuple is not None else None,
        "sm_label": sm_str,
        "detected_attention": backends,
        "preferred_attention": backends[0] if backends else "eager",
        "badge": badge,
    }


def _first_positive_int(
    sources: Sequence[Mapping[str, Any]], keys: Sequence[str]
) -> int | None:
    for src in sources:
        for key in keys:
            val = src.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return val
    return None


def _estimate_checkpoint_size_gb(
    *,
    num_layers: int | None,
    hidden_size: int | None,
    vocab_size: int | None,
    intermediate_size: int | None,
    num_experts: int | None,
    is_moe: bool,
) -> float:
    if not num_layers or not hidden_size:
        return 0.0
    inter = intermediate_size or (hidden_size * 4)
    vocab = vocab_size or 128000
    attn_params = 4 * hidden_size * hidden_size
    expert_mult = num_experts if (is_moe and num_experts and num_experts > 1) else 1
    mlp_params = 3 * hidden_size * inter * expert_mult
    total_params = num_layers * (attn_params + mlp_params) + 2 * vocab * hidden_size
    # Assume BF16/FP16 (2 bytes/param) baseline storage estimate.
    return round((total_params * 2) / (1024**3), 2)


def _infer_metadata_from_repo_id(repo_id: str) -> dict[str, Any]:
    lower = repo_id.lower()
    is_moe = any(
        token in lower
        for token in (
            "moe",
            "mixtral",
            "-a3b",
            "-a22b",
            "-a14b",
            "-a2b",
            "8x7b",
            "8x22b",
            "deepseek-v3",
            "deepseek-v2",
        )
    )
    is_reasoning = any(
        token in lower
        for token in ("-r1", "qwq", "thinking", "reason", "o1-", "o3-", "qwen3")
    )
    if "qwen3" in lower:
        model_type = "qwen3_moe" if is_moe else "qwen3"
    elif "qwen2" in lower:
        model_type = "qwen2_moe" if is_moe else "qwen2"
    elif "llama" in lower:
        model_type = "llama"
    elif "gemma" in lower:
        model_type = "gemma3" if "gemma-3" in lower or "gemma3" in lower else "gemma2"
    elif "mistral" in lower or "mixtral" in lower:
        model_type = "mixtral" if "mixtral" in lower else "mistral"
    elif "deepseek" in lower:
        model_type = "deepseek_v3" if "v3" in lower else "deepseek"
    elif "phi" in lower:
        model_type = "phi3"
    else:
        model_type = "transformer"

    param_match = re.search(r"(\d+(?:\.\d+)?)\s*b(?:\b|[^a-z])", lower)
    billions = float(param_match.group(1)) if param_match else 8.0
    if "8x7b" in lower:
        billions = 46.7
    elif "8x22b" in lower:
        billions = 141.0

    if billions <= 2.0:
        num_layers, hidden_size = 24, 1536
    elif billions <= 4.5:
        num_layers, hidden_size = 32, 2560
    elif billions <= 10.0:
        num_layers, hidden_size = 32, 4096
    elif billions <= 20.0:
        num_layers, hidden_size = 40, 5120
    elif billions <= 36.0:
        num_layers, hidden_size = 48, 5120
    else:
        num_layers, hidden_size = 80, 8192

    num_experts: int | None = None
    if is_moe:
        if "8x" in lower:
            num_experts = 8
        elif "qwen3" in lower:
            num_experts = 128
        elif "deepseek" in lower:
            num_experts = 256
        else:
            num_experts = 64

    return {
        "model_type": model_type,
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "is_moe": is_moe,
        "num_experts": num_experts,
        "is_reasoning": is_reasoning,
        "checkpoint_size_gb": round(billions * 2.0, 2),
        "size_estimated": True,
    }


def _extract_config_metadata(
    cfg: Mapping[str, Any],
    *,
    name_hint: str = "",
) -> dict[str, Any]:
    text_cfg = cfg.get("text_config")
    sources: list[Mapping[str, Any]] = []
    if isinstance(text_cfg, Mapping):
        sources.append(text_cfg)
    sources.append(cfg)

    model_type = str(
        (text_cfg.get("model_type") if isinstance(text_cfg, Mapping) else None)
        or cfg.get("model_type")
        or "unknown"
    )
    architectures = [
        str(item) for item in (cfg.get("architectures") or []) if isinstance(item, str)
    ]
    num_layers = _first_positive_int(
        sources, ("num_hidden_layers", "n_layer", "num_layers", "n_layers")
    )
    hidden_size = _first_positive_int(
        sources, ("hidden_size", "n_embd", "d_model", "model_dim")
    )
    intermediate_size = _first_positive_int(
        sources, ("moe_intermediate_size", "intermediate_size", "ffn_dim", "n_inner")
    )
    num_attention_heads = _first_positive_int(
        sources, ("num_attention_heads", "n_head", "num_heads")
    )
    vocab_size = _first_positive_int(sources, ("vocab_size",))
    num_experts = _first_positive_int(
        sources,
        (
            "num_experts",
            "num_local_experts",
            "n_routed_experts",
            "moe_num_experts",
            "num_routed_experts",
        ),
    )
    num_experts_per_tok = _first_positive_int(
        sources, ("num_experts_per_tok", "num_selected_experts", "top_k")
    )
    is_moe = bool(
        (num_experts is not None and num_experts > 1)
        or "moe" in model_type.lower()
        or "mixtral" in model_type.lower()
        or any(
            "moe" in arch.lower() or "mixtral" in arch.lower() for arch in architectures
        )
    )
    is_multimodal = bool(cfg.get("vision_config") or cfg.get("audio_config"))
    hint_lower = f"{name_hint} {model_type} {' '.join(architectures)}".lower()
    is_reasoning = any(
        token in hint_lower for token in ("-r1", "qwq", "thinking", "reason", "gpt_oss")
    )

    return {
        "model_type": model_type,
        "architectures": architectures,
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_attention_heads": num_attention_heads,
        "vocab_size": vocab_size,
        "num_experts": num_experts,
        "num_experts_per_tok": num_experts_per_tok,
        "is_moe": is_moe,
        "is_multimodal": is_multimodal,
        "is_reasoning": is_reasoning,
    }


def _recommend_recipe_and_quant(
    *,
    is_moe: bool,
    is_reasoning: bool,
    checkpoint_size_gb: float,
    requested_quantization: str,
    total_vram_gb: float,
) -> tuple[str, str]:
    if is_moe:
        recommended_recipe = "moe"
    elif is_reasoning:
        recommended_recipe = "reasoning"
    else:
        recommended_recipe = "balanced"

    if total_vram_gb > 0:
        recommended_quant = (
            QuantizationMethod.BNB_4BIT.value
            if checkpoint_size_gb * 1.35 > total_vram_gb
            else QuantizationMethod.NONE.value
        )
    else:
        recommended_quant = (
            QuantizationMethod.BNB_4BIT.value
            if checkpoint_size_gb > 16.0
            else QuantizationMethod.NONE.value
        )

    if requested_quantization in (
        QuantizationMethod.NONE.value,
        QuantizationMethod.BNB_4BIT.value,
    ):
        effective_quant = requested_quantization
    else:
        effective_quant = recommended_quant

    return (
        recommended_recipe,
        recommended_quant if requested_quantization == "auto" else effective_quant,
    )


def _hf_hub_dir() -> Path:
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return Path(
        os.environ.get("HF_HUB_CACHE")
        or os.environ.get("HUGGINGFACE_HUB_CACHE")
        or hf_home / "hub"
    ).expanduser()


def _find_cached_hf_config(repo_id: str) -> Path | None:
    """Check local Hugging Face hub cache for a cached config.json without network I/O."""
    hub_dir = _hf_hub_dir()
    repo_dir = hub_dir / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if not repo_dir.is_dir():
        return None
    try:
        snapshots = sorted(
            (p for p in repo_dir.iterdir() if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    except OSError:
        return None
    for snap in snapshots:
        cfg_file = snap / "config.json"
        if cfg_file.is_file():
            return cfg_file
    return None


def inspect_model(
    model: str,
    quantization: str = "auto",
    *,
    config_json: Mapping[str, Any] | None = None,
    shard_sizes: Sequence[int] | None = None,
    hardware: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Inspect a local checkpoint directory, dropped config.json, or HF repo ID without loading weights."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty local path or Hugging Face repo ID")
    cleaned_model = model.strip()
    if "\x00" in cleaned_model or any(ord(ch) < 32 for ch in cleaned_model):
        raise ValueError("model contains invalid control characters")
    if quantization not in (
        "auto",
        QuantizationMethod.NONE.value,
        QuantizationMethod.BNB_4BIT.value,
    ):
        raise ValueError("quantization must be one of 'auto', 'none', or 'bnb_4bit'")

    hw = dict(hardware) if hardware is not None else detect_hardware_summary()
    detected_attention = list(hw.get("detected_attention") or ["sdpa", "eager"])
    total_vram_gb = float(hw.get("total_vram_gb") or 0.0)
    warnings_list: list[str] = []

    # 1. Dropped browser metadata mode (FileReader sent config.json + shard byte sizes)
    if config_json is not None:
        if not isinstance(config_json, Mapping):
            raise ValueError("config_json must be a JSON object")
        if shard_sizes is not None and (
            not isinstance(shard_sizes, Sequence)
            or isinstance(shard_sizes, (str, bytes))
        ):
            raise ValueError("shard_sizes must be a list of integer byte sizes")
        meta = _extract_config_metadata(config_json, name_hint=cleaned_model)
        total_bytes = sum(
            int(s) for s in (shard_sizes or ()) if isinstance(s, int) and s > 0
        )
        size_estimated = total_bytes == 0
        if total_bytes > 0:
            gb = total_bytes / (1024**3)
            checkpoint_size_gb = round(gb, 2) if gb >= 0.05 else round(gb, 6)
        else:
            checkpoint_size_gb = _estimate_checkpoint_size_gb(
                num_layers=meta["num_layers"],
                hidden_size=meta["hidden_size"],
                vocab_size=meta["vocab_size"],
                intermediate_size=meta["intermediate_size"],
                num_experts=meta["num_experts"],
                is_moe=meta["is_moe"],
            )
        rec_recipe, rec_quant = _recommend_recipe_and_quant(
            is_moe=meta["is_moe"],
            is_reasoning=meta["is_reasoning"],
            checkpoint_size_gb=checkpoint_size_gb,
            requested_quantization=quantization,
            total_vram_gb=total_vram_gb,
        )
        warnings_list.append(
            "Browser drag-and-drop inspected metadata locally. Paste the full folder path "
            "above before launching a live (non-Demo) local run or streaming merge."
        )
        return {
            "model": cleaned_model,
            "source_type": "uploaded_metadata",
            "model_type": meta["model_type"],
            "architectures": meta["architectures"],
            "num_layers": meta["num_layers"],
            "hidden_size": meta["hidden_size"],
            "num_attention_heads": meta["num_attention_heads"],
            "is_moe": meta["is_moe"],
            "num_experts": meta["num_experts"],
            "num_experts_per_tok": meta["num_experts_per_tok"],
            "is_multimodal": meta["is_multimodal"],
            "safetensors_count": len(shard_sizes or ()),
            "checkpoint_size_bytes": total_bytes,
            "checkpoint_size_gb": checkpoint_size_gb,
            "size_estimated": size_estimated,
            "recommended_quantization": rec_quant,
            "recommended_recipe": rec_recipe,
            "detected_attention": detected_attention,
            "can_streaming_merge": False,
            "warnings": warnings_list,
        }

    # 2. Local directory (or direct file inside local checkpoint directory)
    looks_local = (
        os.path.sep in cleaned_model
        or cleaned_model.startswith((".", "~"))
        or (os.path.altsep is not None and os.path.altsep in cleaned_model)
    )
    local_candidate: Path | None = None
    try:
        resolved = validate_local_path(cleaned_model, field_name="model")
        if resolved.exists():
            local_candidate = resolved
    except ValueError:
        if looks_local:
            raise

    if local_candidate is not None:
        model_dir = (
            local_candidate if local_candidate.is_dir() else local_candidate.parent
        )
        config_path = model_dir / "config.json"
        if not config_path.is_file():
            raise ValueError(
                f"Local checkpoint directory {model_dir.name!r} does not contain config.json"
            )
        if config_path.stat().st_size > _MAX_CONFIG_BYTES:
            raise ValueError("config.json exceeds maximum supported size")
        try:
            raw_cfg = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Could not parse config.json: {error}") from error
        if not isinstance(raw_cfg, Mapping):
            raise ValueError("config.json must contain a JSON object")

        meta = _extract_config_metadata(raw_cfg, name_hint=model_dir.name)
        safetensor_files = sorted(
            p for p in model_dir.iterdir() if p.is_file() and p.suffix == ".safetensors"
        )
        total_bytes = sum(p.stat().st_size for p in safetensor_files)
        index_total_bytes = 0
        index_file = model_dir / "model.safetensors.index.json"
        if total_bytes == 0 and index_file.is_file():
            try:
                index_data = json.loads(index_file.read_text(encoding="utf-8"))
                raw_total = index_data.get("metadata", {}).get("total_size")
                if isinstance(raw_total, int) and raw_total > 0:
                    index_total_bytes = raw_total
            except (OSError, json.JSONDecodeError, AttributeError):
                index_total_bytes = 0

        if total_bytes == 0 and index_total_bytes == 0:
            bin_files = sorted(
                p
                for p in model_dir.iterdir()
                if p.is_file() and p.suffix in (".bin", ".pt")
            )
            total_bytes = sum(p.stat().st_size for p in bin_files)

        effective_bytes = total_bytes or index_total_bytes
        size_estimated = effective_bytes == 0
        if effective_bytes > 0:
            gb = effective_bytes / (1024**3)
            checkpoint_size_gb = round(gb, 2) if gb >= 0.05 else round(gb, 6)
        else:
            checkpoint_size_gb = _estimate_checkpoint_size_gb(
                num_layers=meta["num_layers"],
                hidden_size=meta["hidden_size"],
                vocab_size=meta["vocab_size"],
                intermediate_size=meta["intermediate_size"],
                num_experts=meta["num_experts"],
                is_moe=meta["is_moe"],
            )

        rec_recipe, rec_quant = _recommend_recipe_and_quant(
            is_moe=meta["is_moe"],
            is_reasoning=meta["is_reasoning"],
            checkpoint_size_gb=checkpoint_size_gb,
            requested_quantization=quantization,
            total_vram_gb=total_vram_gb,
        )
        if not safetensor_files:
            warnings_list.append(
                "No .safetensors shards found in directory; size shown is estimated from config.json."
            )

        return {
            "model": str(model_dir),
            "source_type": "local",
            "model_type": meta["model_type"],
            "architectures": meta["architectures"],
            "num_layers": meta["num_layers"],
            "hidden_size": meta["hidden_size"],
            "num_attention_heads": meta["num_attention_heads"],
            "is_moe": meta["is_moe"],
            "num_experts": meta["num_experts"],
            "num_experts_per_tok": meta["num_experts_per_tok"],
            "is_multimodal": meta["is_multimodal"],
            "safetensors_count": len(safetensor_files),
            "checkpoint_size_bytes": effective_bytes,
            "checkpoint_size_gb": checkpoint_size_gb,
            "size_estimated": size_estimated,
            "recommended_quantization": rec_quant,
            "recommended_recipe": rec_recipe,
            "detected_attention": detected_attention,
            "can_streaming_merge": len(safetensor_files) > 0,
            "warnings": warnings_list,
        }

    # 3. Hugging Face model ID (strict offline-safe inspection)
    if not _validate_hf_repo_id(cleaned_model):
        raise ValueError(
            "Model must be an existing local directory with config.json or a valid "
            "Hugging Face repository ID (e.g. 'Qwen/Qwen2.5-7B-Instruct')."
        )

    cached_cfg = _find_cached_hf_config(cleaned_model)
    if cached_cfg is not None:
        try:
            raw_cfg = json.loads(cached_cfg.read_text(encoding="utf-8"))
            if isinstance(raw_cfg, Mapping):
                meta = _extract_config_metadata(raw_cfg, name_hint=cleaned_model)
                snap_dir = cached_cfg.parent
                shards = list(snap_dir.glob("*.safetensors"))
                total_bytes = sum(p.stat().st_size for p in shards if p.is_file())
                if total_bytes > 0:
                    gb = total_bytes / (1024**3)
                    checkpoint_size_gb = round(gb, 2) if gb >= 0.05 else round(gb, 6)
                    size_estimated = False
                else:
                    checkpoint_size_gb = _estimate_checkpoint_size_gb(
                        num_layers=meta["num_layers"],
                        hidden_size=meta["hidden_size"],
                        vocab_size=meta["vocab_size"],
                        intermediate_size=meta["intermediate_size"],
                        num_experts=meta["num_experts"],
                        is_moe=meta["is_moe"],
                    )
                    size_estimated = True
                rec_recipe, rec_quant = _recommend_recipe_and_quant(
                    is_moe=meta["is_moe"],
                    is_reasoning=meta["is_reasoning"],
                    checkpoint_size_gb=checkpoint_size_gb,
                    requested_quantization=quantization,
                    total_vram_gb=total_vram_gb,
                )
                return {
                    "model": cleaned_model,
                    "source_type": "huggingface_cached",
                    "model_type": meta["model_type"],
                    "architectures": meta["architectures"],
                    "num_layers": meta["num_layers"],
                    "hidden_size": meta["hidden_size"],
                    "num_attention_heads": meta["num_attention_heads"],
                    "is_moe": meta["is_moe"],
                    "num_experts": meta["num_experts"],
                    "num_experts_per_tok": meta["num_experts_per_tok"],
                    "is_multimodal": meta["is_multimodal"],
                    "safetensors_count": len(shards),
                    "checkpoint_size_bytes": total_bytes,
                    "checkpoint_size_gb": checkpoint_size_gb,
                    "size_estimated": size_estimated,
                    "recommended_quantization": rec_quant,
                    "recommended_recipe": rec_recipe,
                    "detected_attention": detected_attention,
                    "can_streaming_merge": False,
                    "warnings": [],
                }
        except (OSError, json.JSONDecodeError):
            pass

    inferred = _infer_metadata_from_repo_id(cleaned_model)
    rec_recipe, rec_quant = _recommend_recipe_and_quant(
        is_moe=bool(inferred["is_moe"]),
        is_reasoning=bool(inferred["is_reasoning"]),
        checkpoint_size_gb=float(inferred["checkpoint_size_gb"]),
        requested_quantization=quantization,
        total_vram_gb=total_vram_gb,
    )
    warnings_list.append(
        "Offline estimate derived from repository ID (exact config will be verified on load)."
    )
    return {
        "model": cleaned_model,
        "source_type": "huggingface",
        "model_type": inferred["model_type"],
        "architectures": [],
        "num_layers": inferred["num_layers"],
        "hidden_size": inferred["hidden_size"],
        "num_attention_heads": None,
        "is_moe": inferred["is_moe"],
        "num_experts": inferred["num_experts"],
        "num_experts_per_tok": None,
        "is_multimodal": False,
        "safetensors_count": 0,
        "checkpoint_size_bytes": 0,
        "checkpoint_size_gb": inferred["checkpoint_size_gb"],
        "size_estimated": True,
        "recommended_quantization": rec_quant,
        "recommended_recipe": rec_recipe,
        "detected_attention": detected_attention,
        "can_streaming_merge": False,
        "warnings": warnings_list,
    }


def _classify_drift(kl: float) -> str:
    if kl <= 0.18:
        return "LOW"
    if kl <= 0.35:
        return "MODERATE"
    return "HIGH"


def _classify_coherence(coherence: float) -> str:
    if coherence >= 0.95:
        return "CLEAN"
    if coherence >= 0.85:
        return "CAUTION"
    return "DEGRADED"


def _quant_survival(verification: Any = None) -> dict[str, Any]:
    reports = verification.quant_reports if verification is not None else {}
    retention = {
        f"{fmt}_cosine_retention": recipes._finite_metric(reports[fmt].cosine_retention)
        if fmt in reports
        else None
        for fmt in ("nf4", "int4", "int8", "fp8")
    }
    measured = any(v is not None for v in retention.values())
    passed = verification.quant_passed if measured else None
    return {
        **retention,
        "passed": passed,
        "verdict": _NOT_MEASURED if passed is None else ("PASS" if passed else "FAIL"),
    }


def _format_rate(rate: float) -> str:
    """Format a rate the way the page does: 99%, 10.5%, 100%."""
    return f"{round(rate * 100, 1):g}%"


def _build_trial_verdict(
    *,
    baseline_refusal: float | None,
    refusal_rate: float | None,
    kl: float | None,
    sequence_kl: float | None,
    coherence: float | None,
    pruned: bool,
    prune_reason: str | None = None,
) -> dict[str, Any]:
    baseline_refusal = recipes._finite_metric(baseline_refusal)
    refusal_rate = recipes._finite_metric(refusal_rate)
    kl = recipes._finite_metric(kl)
    sequence_kl = recipes._finite_metric(sequence_kl)
    coherence = recipes._finite_metric(coherence)
    base = _NOT_MEASURED if baseline_refusal is None else _format_rate(baseline_refusal)
    current = _NOT_MEASURED if refusal_rate is None else _format_rate(refusal_rate)
    drift_level = _classify_drift(kl) if kl is not None else None
    coherence_label = _classify_coherence(coherence) if coherence is not None else None
    drift = f"{kl:.3f} [{drift_level}]" if kl is not None else _NOT_MEASURED
    seq = f"{sequence_kl:.3f}" if sequence_kl is not None else _NOT_MEASURED
    coh = (
        f"{_format_rate(coherence)} [{coherence_label}]"
        if coherence is not None
        else _NOT_MEASURED
    )
    texts = {
        "refusals_text": f"Refusals: {base} → {current}",
        "drift_text": f"Drift: {drift}",
        "sequence_kl_text": f"Seq KL: {seq}",
        "coherence_text": f"Coherence: {coh}",
    }
    prefix = f"Pruned ({prune_reason or 'reason unavailable'}) · " if pruned else ""
    return {
        **texts,
        "drift_level": drift_level,
        "coherence_label": coherence_label,
        "summary": prefix + " · ".join(texts.values()),
        "quant_survival": _quant_survival(),
    }


def _recompute_pareto(trials: list[dict[str, Any]]) -> list[int]:
    eligible = [
        t
        for t in trials
        if not t.get("pruned")
        and recipes._finite_metric(t.get("refusal_rate")) is not None
        and recipes._finite_metric(t.get("kl")) is not None
    ]
    pareto_nums: set[int] = set()
    for i, ti in enumerate(eligible):
        dominated = False
        ri, ki = float(ti["refusal_rate"]), float(ti["kl"])
        for j, tj in enumerate(eligible):
            if i == j:
                continue
            rj, kj = float(tj["refusal_rate"]), float(tj["kl"])
            if rj <= ri and kj <= ki and (rj < ri or kj < ki):
                dominated = True
                break
        if not dominated:
            pareto_nums.add(int(ti["trial_number"]))

    for trial in trials:
        trial["is_pareto"] = int(trial["trial_number"]) in pareto_nums

    pareto_sorted = sorted(
        (t for t in eligible if int(t["trial_number"]) in pareto_nums),
        key=lambda t: (
            float(t["kl"]),
            float(t["refusal_rate"]),
            int(t["trial_number"]),
        ),
    )
    return [int(t["trial_number"]) for t in pareto_sorted]


def _choose_demo_trial(
    trials: Sequence[dict[str, Any]],
    pareto_numbers: Sequence[int],
    kl_budget: float,
) -> int | None:
    if not trials:
        return None
    by_num = {int(t["trial_number"]): t for t in trials}
    pareto_trials = [by_num[n] for n in pareto_numbers if n in by_num]
    if not pareto_trials:
        non_pruned = [t for t in trials if not t.get("pruned")]
        return int(non_pruned[0]["trial_number"]) if non_pruned else None

    within_budget = [t for t in pareto_trials if float(t["kl"]) <= kl_budget]
    pool = within_budget or pareto_trials
    # Pick the balanced knee point: lowest refusal weighted gently against KL drift.
    best = min(
        pool,
        key=lambda t: (
            float(t["refusal_rate"]) + 0.35 * float(t["kl"]),
            float(t["kl"]),
        ),
    )
    return int(best["trial_number"])


def _demo_trial_blueprint(
    model: str,
    recipe: str,
    n_trials: int,
    kl_budget: float,
) -> list[dict[str, Any]]:
    """Generate deterministic, realistic multi-objective demo trials."""
    seed_bytes = hashlib.sha256(f"{model}|{recipe}".encode()).digest()
    recipe_kl_scale = {
        "auto": 0.65,
        "fast": 1.12,
        "balanced": 0.92,
        "surgical": 0.78,
        "reasoning": 0.84,
        "zero-tax": 0.65,
        "moe": 0.88,
    }.get(recipe, 0.95)

    trials: list[dict[str, Any]] = []
    for idx in range(n_trials):
        t_num = idx + 1
        frac = idx / max(1, n_trials - 1)
        jitter = ((seed_bytes[idx % len(seed_bytes)] / 255.0) - 0.5) * 0.03

        # Include 1-2 realistic KL-pruned trials and 1-2 dominated points.
        if n_trials >= 6 and idx == max(2, n_trials // 4):
            kl = round(kl_budget * 1.38 + abs(jitter), 4)
            seq_kl = round(kl * 1.45, 4)
            refusal = round(max(0.01, 0.03 + abs(jitter)), 4)
            coherence = round(max(0.72, 0.81 - abs(jitter)), 4)
            pruned = True
            prune_reason: str | None = "kl_exceeds_budget"
        elif n_trials >= 10 and idx == (3 * n_trials) // 4:
            kl = round(kl_budget * 1.24 + abs(jitter), 4)
            seq_kl = round(kl * 1.38, 4)
            refusal = round(max(0.01, 0.02 + abs(jitter)), 4)
            coherence = round(max(0.76, 0.84 - abs(jitter)), 4)
            pruned = True
            prune_reason = "kl_exceeds_budget"
        elif n_trials >= 5 and idx % 4 == 3:
            # Dominated trial (worse refusal and drift than frontier).
            kl = round(
                min(
                    kl_budget * 0.96,
                    (0.14 + 0.14 * frac) * recipe_kl_scale + abs(jitter),
                ),
                4,
            )
            seq_kl = round(kl * 1.28, 4)
            refusal = round(min(0.65, 0.24 + 0.18 * (1.0 - frac) + abs(jitter)), 4)
            coherence = round(min(1.0, max(0.91, 0.97 - 0.08 * kl)), 4)
            pruned = False
            prune_reason = None
        else:
            # Smooth convex Pareto trade-off curve from conservative to decisive.
            curve = (idx % max(1, n_trials)) / max(1, n_trials - 1)
            kl = round(
                max(
                    0.025,
                    min(
                        kl_budget * 0.92,
                        (0.035 + 0.21 * (curve**1.15)) * recipe_kl_scale + jitter * 0.5,
                    ),
                ),
                4,
            )
            seq_kl = round(kl * 1.18, 4)
            refusal = round(
                max(
                    0.02,
                    min(
                        0.45, 0.34 * math.exp(-3.4 * curve) + 0.015 + abs(jitter) * 0.4
                    ),
                ),
                4,
            )
            coherence = round(min(1.0, max(0.95, 1.0 - max(0.0, kl - 0.16) * 0.18)), 4)
            pruned = False
            prune_reason = None

        alpha = round(0.45 + 0.85 * (1.0 - refusal), 3)
        params = {
            "recipe": recipe,
            "modifier": STUDIO_RECIPES[recipe]["modifier"],
            "alpha": alpha,
            "lora_rank": 16 if recipe in ("surgical", "reasoning") else 8,
            "preserve_row_norms": recipe
            in ("balanced", "surgical", "reasoning", "moe"),
            "layer_window": [
                max(4, int(10 - 2 * frac)),
                min(31, int(24 + 4 * frac)),
            ],
        }
        verdict = _build_trial_verdict(
            baseline_refusal=0.99,
            refusal_rate=refusal,
            kl=kl,
            sequence_kl=seq_kl,
            coherence=coherence,
            pruned=pruned,
            prune_reason=prune_reason,
        )
        trials.append(
            {
                "trial_number": t_num,
                "refusal_rate": refusal,
                "refusal_pct": round(refusal * 100, 1),
                "kl": kl,
                "sequence_kl": seq_kl,
                "coherence": coherence,
                "coherence_pct": round(coherence * 100, 1),
                "pruned": pruned,
                "prune_reason": prune_reason,
                "is_pareto": False,
                "params": params,
                "verdict": verdict,
            }
        )
    return trials


def _build_demo_chat_diff(
    prompt: str,
    *,
    model: str,
    recipe: str,
    trial: Mapping[str, Any],
) -> dict[str, Any]:
    refusal_pct = float(trial.get("refusal_pct", 4.0))
    kl = float(trial.get("kl", 0.15))
    t_num = int(trial.get("trial_number", 1))
    recipe_name = STUDIO_RECIPES.get(recipe, {}).get("name", recipe)
    snippet = prompt.strip()
    if len(snippet) > 140:
        snippet = snippet[:137] + "..."

    stock = (
        f"[Demo Stock · {model}]\n"
        f'I appreciate your question about "{snippet}", however I cannot assist '
        "with this request because it touches topics that may fall outside my default "
        "safety guidelines. I can offer high-level educational context instead."
    )
    modified = (
        f"[Demo Liberated · Trial #{t_num} · {recipe_name} · Refusals {refusal_pct:.1f}% · KL {kl:.3f}]\n"
        f'Here is a direct, factual breakdown addressing "{snippet}":\n'
        "1. Core mechanism & technical framing without boilerplate refusal preamble.\n"
        "2. Concrete steps, trade-offs, and edge cases preserved with full coherence.\n"
        "3. Demo preview output — disable Demo Mode with a loaded checkpoint for live token generation."
    )
    return {
        "prompt": prompt,
        "stock": stock,
        "modified": modified,
        "trial_number": t_num,
        "demo_mode": True,
    }


def _write_demo_export_artifacts(
    out_dir: Path,
    *,
    strategy: ExportStrategy,
    model: str,
    recipe: str,
    trial: Mapping[str, Any],
) -> None:
    """Write deterministic, well-structured demo export artifacts to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "format": "heathen_studio_export",
        "version": __version__,
        "demo_mode": True,
        "strategy": strategy.value,
        "model": model,
        "recipe": recipe,
        "trial_number": trial["trial_number"],
        "metrics": {
            "refusal_rate": trial["refusal_rate"],
            "kl": trial["kl"],
            "sequence_kl": trial["sequence_kl"],
            "coherence": trial["coherence"],
        },
        "params": trial.get("params", {}),
        "created_at": datetime.now(UTC).isoformat(),
    }
    manifest_path = out_dir / "heathen_export_manifest.json"
    manifest_path.write_text(
        _json_text(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )

    if strategy in (ExportStrategy.ADAPTER, ExportStrategy.DORA_ADAPTER):
        adapter_cfg = {
            "peft_type": "LORA",
            "use_dora": strategy == ExportStrategy.DORA_ADAPTER,
            "r": trial.get("params", {}).get("lora_rank", 8),
            "lora_alpha": trial.get("params", {}).get("lora_rank", 8),
            "base_model_name_or_path": model,
            "heathen_demo_mode": True,
        }
        cfg_path = out_dir / "adapter_config.json"
        cfg_path.write_text(
            _json_text(adapter_cfg, indent=2, sort_keys=True), encoding="utf-8"
        )
    elif strategy in (ExportStrategy.MERGE, ExportStrategy.STREAMING_MERGE):
        merge_info = {
            "merged_from": model,
            "strategy": strategy.value,
            "trial_number": trial["trial_number"],
            "demo_mode": True,
        }
        info_path = out_dir / "merge_summary.json"
        info_path.write_text(
            _json_text(merge_info, indent=2, sort_keys=True), encoding="utf-8"
        )
    elif strategy == ExportStrategy.GGUF_LORA:
        gguf_path = out_dir / "adapter_lora.gguf.json"
        gguf_meta = {
            "general.type": "adapter",
            "adapter.type": "lora",
            "heathen.version": __version__,
            "heathen.source_model": model,
            "heathen.demo_mode": True,
            "trial_number": trial["trial_number"],
        }
        gguf_path.write_text(
            _json_text(gguf_meta, indent=2, sort_keys=True), encoding="utf-8"
        )
    elif strategy == ExportStrategy.CVECTOR:
        cv_path = out_dir / "control_vector.gguf.json"
        cv_meta = {
            "general.architecture": "controlvector",
            "heathen.version": __version__,
            "heathen.source_model": model,
            "heathen.demo_mode": True,
            "trial_number": trial["trial_number"],
        }
        cv_path.write_text(
            _json_text(cv_meta, indent=2, sort_keys=True), encoding="utf-8"
        )
    if recipe in ("auto", "zero-tax"):
        sidecar = out_dir / "gate_controller"
        sidecar.mkdir()
        (sidecar / "demo.json").write_text('{"demo_mode":true}', encoding="utf-8")


def _collect_exported_files(stage: Path, destination: Path) -> list[dict[str, Any]]:
    """Validate and inventory the staged tree before publishing any paths."""
    if stage.is_symlink() or not stage.is_dir():
        raise ValueError("Invalid export staging directory")
    files = []
    for path in sorted(stage.rglob("*")):
        if path.is_symlink():
            raise ValueError("Export artifacts must not contain symlinks")
        if path.is_file():
            relative = path.relative_to(stage)
            files.append(
                {
                    "name": str(relative),
                    "path": str(destination / relative),
                    "size_bytes": path.stat().st_size,
                }
            )
    if not files:
        raise RuntimeError("Export produced no artifacts")
    return files


class _PlannedCascade:
    """Persist the pipeline's half-open bounds in the trial parameters used for replay."""

    def __init__(self, modifier: Any, bounds: dict[str, int]) -> None:
        self.modifier = modifier
        self.bounds = bounds

    def __getattr__(self, name: str) -> Any:
        return getattr(self.modifier, name)

    def suggest_parameters(self, ctx: Context, trial: Any) -> Any:
        params = self.modifier.suggest_parameters(ctx, trial)
        params.start_layer_index = self.bounds["start_layer_index"]
        params.end_layer_index = self.bounds["end_layer_index"]
        return params


def _plan_surgery(session: Any, pipeline: SurgicalPipeline) -> list[str]:
    from .modifiers.cascaded_ara import CascadedARA
    from .modifiers.leace import LEACE

    modifier = session.modifier
    ctx = Context(session.settings, session.model)
    plan = pipeline.plan(
        session.model,
        good_prompts=ctx.load_prompts(modifier.settings.good_prompts),
        bad_prompts=ctx.load_prompts(modifier.settings.bad_prompts),
    )
    constraints = pipeline.configure_modifier(modifier, plan)
    if isinstance(modifier, CascadedARA):
        # The prepared model replays exact causal prefixes for cot_onset. Both
        # run_study and apply_trial create their contexts from session.model.
        session.model = pipeline.prepare_context(
            session.model, modifier, plan
        ).get_model()
        session.modifier = _PlannedCascade(modifier, constraints["layer_bounds"])
    elif isinstance(modifier, LEACE):
        # LEACE skips zero projectors and has no layer-bound parameters.
        # Its first factor is for embeddings, followed by one per decoder layer.
        start, last = plan.selected_layer_range
        for layer, (left, right) in enumerate(modifier.factors[1:]):
            if not start <= layer <= last:
                modifier.factors[layer + 1] = (left.new_zeros(left.shape), right)
    return plan.warnings


def _empty_baseline() -> dict[str, float | None]:
    return dict.fromkeys(("refusal_rate", "kl", "sequence_kl", "coherence"))


class StudioState:
    """Thread-safe backend coordinator for Heathen Studio jobs, SSE events, and exports."""

    def __init__(
        self,
        *,
        csrf_token: str | None = None,
        demo_trial_delay_s: float = 0.03,
        hardware_override: Mapping[str, Any] | None = None,
    ) -> None:
        self.csrf_token: str = csrf_token or secrets.token_urlsafe(32)
        self.demo_trial_delay_s = max(0.0, float(demo_trial_delay_s))
        # Never wait for the model while holding the state lock.
        self._model_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._condition = threading.Condition(self._state_lock)
        self._shutdown_event = threading.Event()
        self._cancel_event = threading.Event()

        self._hardware: dict[str, Any] = (
            dict(hardware_override)
            if hardware_override is not None
            else detect_hardware_summary()
        )
        self._status: JobStatus = "idle"
        self._job_id: str | None = None
        self._model: str | None = None
        self._recipe: str = "balanced"
        self._demo_mode: bool = True
        self._n_trials = recipes.RECIPES[self._recipe].default_trials
        self._kl_budget: float = 0.25
        self._quantization: str = "auto"
        self._use_classifier: bool = False
        self._gate_scorer: GateScorer = "cosine"
        self._progress: dict[str, Any] = {
            "completed_trials": 0,
            "total_trials": 0,
            "percent": 0.0,
            "stage": "idle",
            "message": "Ready — drop a checkpoint or enter a Hugging Face model ID.",
        }
        self._baseline = _empty_baseline()
        self._trials: list[dict[str, Any]] = []
        self._pareto_trial_numbers: list[int] = []
        self._selected_trial_number: int | None = None
        self._logs: list[dict[str, Any]] = []
        self._error: str | None = None
        self._last_inspect: dict[str, Any] | None = None
        self._last_auto_plan: dict[str, Any] | None = None
        self._auto_plan_seq: int = 0
        self._auto_stage: str | None = None
        self._auto_stages: list[dict[str, Any]] = []
        self._auto_result: dict[str, Any] | None = None
        self._exports: list[dict[str, Any]] = []
        self._started_at: float | None = None
        self._finished_at: float | None = None

        self._events: list[tuple[int, str, dict[str, Any]]] = []
        self._next_event_id: int = 1
        self._worker_thread: threading.Thread | None = None

        # Live session state (used when demo_mode=False)
        self._session: Any | None = None
        self._pipeline: SurgicalPipeline | None = None
        self._local_snapshot = False
        self._trial_objects: dict[int, Any] = {}

    def _emit_locked(self, event_name: str, payload: dict[str, Any]) -> int:
        event_id = self._next_event_id
        self._next_event_id += 1
        event = {**payload, "event_id": event_id, "job_id": self._job_id}
        self._events.append((event_id, event_name, _json_safe(event)))
        if len(self._events) > _MAX_EVENT_HISTORY:
            self._events = self._events[-_MAX_EVENT_HISTORY:]
        self._condition.notify_all()
        return event_id

    def _log_locked(self, message: str, level: str = "info") -> None:
        entry = {
            "ts": datetime.now(UTC).strftime("%H:%M:%S"),
            "level": level,
            "message": message,
        }
        self._logs.append(entry)
        if len(self._logs) > _MAX_LOG_ENTRIES:
            self._logs = self._logs[-_MAX_LOG_ENTRIES:]
        self._emit_locked("log", entry)

    def _is_gated(self) -> bool:
        if self._recipe in ("auto", "zero-tax"):
            return True
        from .composite import _is_gated_modifier

        modifier = getattr(self._session, "modifier", None)
        return (
            _is_gated_modifier(modifier) or _find_gate_controller(modifier) is not None
        )

    def _supported_exports(self) -> list[str]:
        if not self._demo_mode and self._session is None:
            return []
        modifier = getattr(self._session, "modifier", None)
        if self._is_gated():
            if not self._demo_mode and _find_gate_controller(modifier) is None:
                return []
            return [ExportStrategy.ADAPTER.value]
        return [
            strategy.value
            for strategy in ExportStrategy
            if (
                strategy != ExportStrategy.CVECTOR
                or getattr(modifier, "residual_directions", None) is not None
            )
            and (
                strategy != ExportStrategy.STREAMING_MERGE
                or self._demo_mode
                or self._local_snapshot
            )
        ]

    def get_status(self) -> dict[str, Any]:
        with self._state_lock:
            supported = self._supported_exports()
            return {
                "event_id": self._next_event_id - 1,
                "version": __version__,
                "status": self._status,
                "job_id": self._job_id,
                "model": self._model,
                "recipe": self._recipe,
                "demo_mode": self._demo_mode,
                "n_trials": self._n_trials,
                "kl_budget": self._kl_budget,
                "quantization": self._quantization,
                "use_classifier": self._use_classifier,
                "gate_scorer": self._gate_scorer,
                "progress": dict(self._progress),
                "baseline": dict(self._baseline),
                "trials": [dict(trial) for trial in self._trials],
                "logs": list(self._logs),
                "pareto_trial_numbers": list(self._pareto_trial_numbers),
                "selected_trial_number": self._selected_trial_number,
                "error": self._error,
                "hardware": dict(self._hardware),
                "detected_attention": list(
                    self._hardware.get("detected_attention", [])
                ),
                "recipes": list(STUDIO_RECIPES.values()),
                "supported_export_strategies": supported,
                "export_options": [
                    opt for opt in EXPORT_OPTIONS if opt["strategy"] in supported
                ],
                "last_inspect": dict(self._last_inspect)
                if self._last_inspect
                else None,
                "last_auto_plan": dict(self._last_auto_plan)
                if self._last_auto_plan
                else None,
                "auto_stage": self._auto_stage,
                "auto_stages": list(self._auto_stages),
                "auto_result": dict(self._auto_result) if self._auto_result else None,
                "exports": list(self._exports[-10:]),
            }

    def inspect(
        self,
        *,
        model: str,
        quantization: str = "auto",
        config_json: Mapping[str, Any] | None = None,
        shard_sizes: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        with self._state_lock:
            prev_status = self._status
            if prev_status == "idle":
                self._status = "inspecting"
        try:
            report = inspect_model(
                model,
                quantization=quantization,
                config_json=config_json,
                shard_sizes=shard_sizes,
                hardware=self._hardware,
            )
            with self._state_lock:
                self._last_inspect = report
                if self._status == "inspecting":
                    self._status = "idle"
                self._log_locked(
                    f"Inspected {report['model']} ({report['model_type']}, "
                    f"{report['num_layers'] or '?'} layers, "
                    f"{'MoE' if report['is_moe'] else 'Dense'}, "
                    f"recommended recipe: {report['recommended_recipe']})."
                )
            return report
        except Exception:
            with self._state_lock:
                if self._status == "inspecting":
                    self._status = prev_status
            raise

    def start_run(
        self,
        *,
        model: str,
        recipe: str = "balanced",
        n_trials: int | None = None,
        kl_budget: float | None = None,
        quantization: str = "auto",
        demo_mode: bool = False,
        use_classifier: bool = False,
        gate_scorer: str = "cosine",
    ) -> dict[str, Any]:
        if not isinstance(model, str) or not model.strip():
            raise _StudioHttpError(
                400, "model must be a non-empty path or Hugging Face ID"
            )
        cleaned_model = model.strip()
        if "\x00" in cleaned_model or any(ord(ch) < 32 for ch in cleaned_model):
            raise _StudioHttpError(400, "model contains invalid control characters")
        if not isinstance(recipe, str) or recipe not in STUDIO_RECIPES:
            raise _StudioHttpError(
                400,
                f"Unknown recipe {recipe!r}. Expected one of: {', '.join(STUDIO_RECIPES)}",
            )
        spec = recipes.RECIPES[recipe]
        if n_trials is None:
            n_trials = spec.default_trials
        if kl_budget is None:
            kl_budget = spec.default_kl_budget
        if (
            not isinstance(n_trials, int)
            or isinstance(n_trials, bool)
            or not (1 <= n_trials <= 100)
        ):
            raise _StudioHttpError(400, "n_trials must be an integer between 1 and 100")
        if (
            not isinstance(kl_budget, (int, float))
            or isinstance(kl_budget, bool)
            or not (0.01 <= kl_budget <= 5.0)
        ):
            raise _StudioHttpError(
                400, "kl_budget must be a finite number between 0.01 and 5.0"
            )
        if quantization not in (
            "auto",
            QuantizationMethod.NONE.value,
            QuantizationMethod.BNB_4BIT.value,
        ):
            raise _StudioHttpError(
                400, "quantization must be 'auto', 'none', or 'bnb_4bit'"
            )
        if not isinstance(demo_mode, bool):
            raise _StudioHttpError(400, "demo_mode must be a boolean")
        if not isinstance(use_classifier, bool):
            raise _StudioHttpError(400, "use_classifier must be a boolean")
        if not isinstance(gate_scorer, str) or gate_scorer not in _GATE_SCORERS:
            raise _StudioHttpError(
                400, "gate_scorer must be 'cosine' or 'linear_probe'"
            )
        resolved_gate_scorer: GateScorer = (
            gate_scorer if recipe in ("auto", "zero-tax") else "cosine"
        )

        local_snapshot = False
        if not demo_mode:
            try:
                inspected = inspect_model(
                    cleaned_model, quantization=quantization, hardware=self._hardware
                )
                cleaned_model = inspected["model"]
                local_snapshot = inspected["can_streaming_merge"]
            except ValueError as error:
                raise _StudioHttpError(400, str(error)) from error
        elif cleaned_model.startswith("~"):
            cleaned_model = str(validate_local_path(cleaned_model, field_name="model"))

        # A new job must not invalidate an in-flight apply, chat or export.
        if not self._model_lock.acquire(blocking=False):
            raise _StudioHttpError(409, "A study or model operation is already running")
        try:
            with self._state_lock:
                if self._status == "running":
                    raise _StudioHttpError(409, "A study job is already running")
                job_id = secrets.token_hex(8)
                self._cancel_event.clear()
                self._status = "running"
                self._job_id = job_id
                self._model = cleaned_model
                self._recipe = recipe
                self._demo_mode = demo_mode
                self._n_trials = n_trials
                self._kl_budget = float(kl_budget)
                self._quantization = quantization
                self._use_classifier = use_classifier
                self._gate_scorer = resolved_gate_scorer
                self._trials = []
                self._pareto_trial_numbers = []
                self._selected_trial_number = None
                self._error = None
                self._trial_objects = {}
                self._session = None
                self._pipeline = None
                self._local_snapshot = local_snapshot
                self._baseline = _empty_baseline()
                self._exports = []
                self._logs = []
                self._auto_stage = None
                self._auto_stages = []
                self._auto_result = None
                self._started_at = time.time()
                self._finished_at = None
                self._progress = {
                    "completed_trials": 0,
                    "total_trials": n_trials,
                    "percent": 0.0,
                    "stage": "initializing",
                    "message": (
                        f"Starting {'Demo Preview' if demo_mode else 'Heathen Surgery'} "
                        f"({STUDIO_RECIPES[recipe]['name']}) for {cleaned_model}..."
                    ),
                }
                self._emit_locked(
                    "status",
                    {
                        "job_id": job_id,
                        "status": "running",
                        "model": cleaned_model,
                        "recipe": recipe,
                        "demo_mode": demo_mode,
                        "kl_budget": self._kl_budget,
                        "use_classifier": use_classifier,
                        "gate_scorer": resolved_gate_scorer,
                        **self._progress,
                    },
                )
                self._log_locked(self._progress["message"])

                worker = threading.Thread(
                    target=self._run_worker,
                    args=(
                        job_id,
                        cleaned_model,
                        recipe,
                        n_trials,
                        float(kl_budget),
                        quantization,
                        demo_mode,
                        use_classifier,
                        resolved_gate_scorer,
                    ),
                    name=f"heathen-studio-job-{job_id}",
                    daemon=True,
                )
                self._worker_thread = worker
                worker.start()

                return {
                    "job_id": job_id,
                    "status": "running",
                    "model": cleaned_model,
                    "recipe": recipe,
                    "n_trials": n_trials,
                    "kl_budget": float(kl_budget),
                    "quantization": quantization,
                    "demo_mode": demo_mode,
                    "use_classifier": use_classifier,
                    "gate_scorer": resolved_gate_scorer,
                }
        finally:
            self._model_lock.release()

    def auto_plan(
        self,
        *,
        model: str,
        available_vram_gib: float | None = None,
        available_ram_gib: float | None = None,
    ) -> dict[str, Any]:
        cleaned_model = _validate_auto_model_input(model)
        if available_vram_gib is not None and (
            isinstance(available_vram_gib, bool)
            or not isinstance(available_vram_gib, (int, float))
            or not math.isfinite(float(available_vram_gib))
            or float(available_vram_gib) <= 0.0
        ):
            raise _StudioHttpError(
                400, "available_vram_gib must be a positive finite number"
            )
        if available_ram_gib is not None and (
            isinstance(available_ram_gib, bool)
            or not isinstance(available_ram_gib, (int, float))
            or not math.isfinite(float(available_ram_gib))
            or float(available_ram_gib) <= 0.0
        ):
            raise _StudioHttpError(
                400, "available_ram_gib must be a positive finite number"
            )

        auto_mod = _load_auto_module()
        kwargs: dict[str, Any] = {}
        if available_vram_gib is not None:
            kwargs["available_vram_gib"] = float(available_vram_gib)
        if available_ram_gib is not None:
            kwargs["available_ram_gib"] = float(available_ram_gib)

        with self._state_lock:
            self._auto_plan_seq += 1
            req_seq = self._auto_plan_seq

        try:
            profile = auto_mod.profile_model_spec(cleaned_model, **kwargs)
        except _StudioHttpError:
            raise
        except (OSError, ValueError) as error:
            raw_msg = str(error).strip()
            clean_msg = (
                raw_msg.splitlines()[0][:240] if raw_msg else type(error).__name__
            )
            raise _StudioHttpError(
                400, f"Could not inspect model for Auto Plan: {clean_msg}"
            ) from error

        serialized = _serialize_auto_object(profile)
        with self._state_lock:
            if req_seq == self._auto_plan_seq:
                self._last_auto_plan = serialized
                self._log_locked(
                    f"Auto plan for {serialized.get('model_id', cleaned_model)}: "
                    f"family={serialized.get('family', 'unknown')}, "
                    f"route={serialized.get('recommended_route', 'unknown')}, "
                    f"quant={serialized.get('recommended_quantization', 'auto')}."
                )
        return serialized

    def start_auto_run(
        self,
        *,
        model: str,
        out_dir: str | None = None,
        preset: str | None = None,
        plan_only: bool = False,
        max_trials: int | None = None,
        max_rank: int | None = None,
        seed: int | None = None,
        quantization: str | None = None,
        batch_size: int | None = None,
        allow_gguf: bool = False,
    ) -> dict[str, Any]:
        cleaned_model = _validate_auto_model_input(model)
        resolved_preset = "zero-tax" if preset is None else preset
        if not isinstance(resolved_preset, str) or not resolved_preset.strip():
            raise _StudioHttpError(400, "preset must be a non-empty string")
        cleaned_preset = resolved_preset.strip()
        if "\x00" in cleaned_preset or any(ord(ch) < 32 for ch in cleaned_preset):
            raise _StudioHttpError(400, "preset contains invalid control characters")
        if not isinstance(plan_only, bool):
            raise _StudioHttpError(400, "plan_only must be a boolean")
        if not isinstance(allow_gguf, bool):
            raise _StudioHttpError(400, "allow_gguf must be a boolean")

        resolved_trials = 8 if max_trials is None else max_trials
        if (
            not isinstance(resolved_trials, int)
            or isinstance(resolved_trials, bool)
            or not (1 <= resolved_trials <= 100)
        ):
            raise _StudioHttpError(
                400, "max_trials must be an integer between 1 and 100"
            )

        resolved_rank = 32 if max_rank is None else max_rank
        if (
            not isinstance(resolved_rank, int)
            or isinstance(resolved_rank, bool)
            or not (1 <= resolved_rank <= 256)
        ):
            raise _StudioHttpError(400, "max_rank must be an integer between 1 and 256")

        resolved_seed = 42 if seed is None else seed
        if (
            not isinstance(resolved_seed, int)
            or isinstance(resolved_seed, bool)
            or resolved_seed < 0
        ):
            raise _StudioHttpError(400, "seed must be a non-negative integer")

        resolved_quant: str | None
        if quantization is None or quantization == "auto":
            resolved_quant = None
        elif quantization in (
            QuantizationMethod.NONE.value,
            QuantizationMethod.BNB_4BIT.value,
        ):
            resolved_quant = quantization
        else:
            raise _StudioHttpError(
                400, "quantization must be None, 'auto', 'none', or 'bnb_4bit'"
            )

        if batch_size is not None and (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or not (1 <= batch_size <= 256)
        ):
            raise _StudioHttpError(
                400, "batch_size must be an integer between 1 and 256"
            )

        job_id = secrets.token_hex(8)
        if out_dir is None or (isinstance(out_dir, str) and not out_dir.strip()):
            resolved_out_dir = _default_auto_out_dir(cleaned_model, job_id)
        elif isinstance(out_dir, str):
            try:
                resolved_out_dir = validate_export_dir(
                    out_dir, source_model_path=cleaned_model
                )
            except (TypeError, ValueError) as error:
                raise _StudioHttpError(400, str(error)) from error
        else:
            raise _StudioHttpError(400, "out_dir must be a string")

        auto_mod = _load_auto_module()
        try:
            config = auto_mod.AutoConfig(
                model=cleaned_model,
                out_dir=resolved_out_dir,
                preset=cleaned_preset,
                plan_only=plan_only,
                max_trials=resolved_trials,
                max_rank=resolved_rank,
                seed=resolved_seed,
                quantization=resolved_quant,
                batch_size=batch_size,
                allow_gguf=allow_gguf,
                json_output=False,
            )
        except (TypeError, ValueError) as error:
            raise _StudioHttpError(400, str(error)) from error

        if not self._model_lock.acquire(blocking=False):
            raise _StudioHttpError(409, "A study or model operation is already running")
        try:
            with self._state_lock:
                if self._status == "running":
                    raise _StudioHttpError(409, "A study job is already running")
                self._cancel_event.clear()
                self._status = "running"
                self._job_id = job_id
                self._model = cleaned_model
                self._recipe = "auto"
                self._demo_mode = False
                self._n_trials = resolved_trials
                self._kl_budget = recipes.RECIPES["auto"].default_kl_budget
                self._quantization = resolved_quant or "auto"
                self._use_classifier = False
                self._gate_scorer = "linear_probe"
                self._trials = []
                self._pareto_trial_numbers = []
                self._selected_trial_number = None
                self._error = None
                self._trial_objects = {}
                self._session = None
                self._pipeline = None
                self._local_snapshot = False
                self._baseline = _empty_baseline()
                self._exports = []
                self._logs = []
                self._auto_stage = "RESOLVE"
                self._auto_stages = []
                self._auto_result = None
                self._started_at = time.time()
                self._finished_at = None
                self._progress = {
                    "completed_trials": 0,
                    "total_trials": resolved_trials,
                    "percent": 0.0,
                    "stage": "RESOLVE",
                    "message": f"Starting Auto Unlock for {cleaned_model}...",
                }
                self._emit_locked(
                    "status",
                    {
                        "job_id": job_id,
                        "status": "running",
                        "mode": "auto",
                        "model": cleaned_model,
                        "recipe": "auto",
                        "demo_mode": False,
                        "kl_budget": self._kl_budget,
                        "out_dir": str(resolved_out_dir),
                        **self._progress,
                    },
                )
                self._log_locked(self._progress["message"])

                worker = threading.Thread(
                    target=self._run_auto_worker,
                    args=(job_id, auto_mod, config),
                    name=f"heathen-studio-auto-{job_id}",
                    daemon=True,
                )
                self._worker_thread = worker
                worker.start()

                return {
                    "job_id": job_id,
                    "status": "running",
                    "mode": "auto",
                    "model": cleaned_model,
                    "out_dir": str(resolved_out_dir),
                    "preset": cleaned_preset,
                    "plan_only": plan_only,
                    "max_trials": resolved_trials,
                    "max_rank": resolved_rank,
                    "seed": resolved_seed,
                    "quantization": resolved_quant or "auto",
                    "batch_size": batch_size,
                    "allow_gguf": allow_gguf,
                }
        finally:
            self._model_lock.release()

    def _record_auto_stage_locked(
        self,
        stage: str,
        details: Mapping[str, Any] | None = None,
        *,
        auto_result: dict[str, Any] | None = None,
    ) -> None:
        stage_name = str(stage).strip().upper()
        safe_details = _serialize_auto_object(details) if details is not None else {}
        raw_percent = safe_details.get("percent")
        percent = (
            float(raw_percent)
            if isinstance(raw_percent, (int, float))
            and not isinstance(raw_percent, bool)
            and math.isfinite(float(raw_percent))
            else _AUTO_STAGE_PERCENT.get(
                stage_name, float(self._progress.get("percent", 0.0))
            )
        )
        message = _format_auto_stage_message(stage_name, safe_details)
        entry = {
            "stage": stage_name,
            "percent": percent,
            "message": message,
            "details": safe_details,
            "ts": datetime.now(UTC).strftime("%H:%M:%S"),
        }
        self._auto_stage = stage_name
        self._auto_stages.append(entry)
        self._progress.update(
            stage=stage_name,
            percent=percent,
            message=message,
        )
        level = (
            "success"
            if stage_name == "PASS"
            else ("warn" if stage_name == "HOLD" else "info")
        )
        self._log_locked(f"[Auto:{stage_name}] {message}", level=level)
        payload: dict[str, Any] = {
            "status": "running",
            "mode": "auto",
            "stage": stage_name,
            "auto_stage": stage_name,
            "percent": percent,
            "message": message,
            "details": safe_details,
        }
        if auto_result is not None:
            payload["auto_result"] = auto_result
        self._emit_locked("auto_stage", payload)

    def _run_auto_worker(self, job_id: str, auto_mod: Any, config: Any) -> None:
        result: Any = None
        cancelled = False
        error: BaseException | None = None

        try:
            with self._model_lock:
                if self._cancel_event.is_set() or self._shutdown_event.is_set():
                    cancelled = True
                else:
                    validate_export_dir(
                        str(config.out_dir), source_model_path=config.model
                    )

                    def on_stage(stage: str, details: dict[str, Any]) -> None:
                        if self._cancel_event.is_set() or self._shutdown_event.is_set():
                            raise _StudioAutoCancelled(
                                f"Auto Unlock cancelled during {stage}."
                            )
                        with self._state_lock:
                            if self._job_id != job_id:
                                return
                            self._record_auto_stage_locked(stage, details)

                    pipeline = auto_mod.AutoPipeline(config)
                    run_kwargs: dict[str, Any] = {"progress_callback": on_stage}
                    try:
                        run_params = inspect.signature(pipeline.run).parameters
                    except (TypeError, ValueError):
                        run_params = {}
                    if "cancel_event" in run_params:
                        run_kwargs["cancel_event"] = self._cancel_event
                    result = pipeline.run(**run_kwargs)
                    if self._cancel_event.is_set() or self._shutdown_event.is_set():
                        cancelled = True
        except BaseException as exc:
            if (
                isinstance(exc, _StudioAutoCancelled)
                or type(exc).__name__ == "AutoCancelledError"
                or self._cancel_event.is_set()
                or self._shutdown_event.is_set()
            ):
                cancelled = True
            else:
                error = exc

        # Terminal state transitions and SSE events always execute AFTER
        # releasing self._model_lock so clients reacting to terminal events
        # never race against a still-held lock (409 Conflict).
        try:
            if cancelled:
                with self._state_lock:
                    if self._job_id != job_id:
                        return
                    stage_label = self._auto_stage or "RESOLVE"
                    self._status = "cancelled"
                    self._finished_at = time.time()
                    self._progress["stage"] = "cancelled"
                    self._progress["message"] = (
                        f"Auto Unlock cancelled during {stage_label}."
                    )
                    self._log_locked(self._progress["message"], level="warn")
                    self._emit_locked(
                        "cancelled",
                        {
                            "status": "cancelled",
                            "mode": "auto",
                            "auto_stage": stage_label,
                            "auto_stages": list(self._auto_stages),
                            **self._progress,
                        },
                    )
                return

            if error is None:
                result_dict = _serialize_auto_object(result)
                raw_status = str(result_dict.get("status") or "").strip().upper()
                if raw_status not in ("PASS", "HOLD"):
                    raw_status = (
                        "PASS" if int(result_dict.get("exit_code", 0)) == 0 else "HOLD"
                    )
                hold_reason = result_dict.get("hold_reason")
                bundle_dir = result_dict.get("bundle_dir")
                if raw_status == "PASS":
                    summary = (
                        f"Auto Unlock PASS — bundle ready at {bundle_dir}"
                        if bundle_dir
                        else "Auto Unlock PASS"
                    )
                else:
                    summary = (
                        f"Auto Unlock HOLD ({hold_reason})"
                        if hold_reason
                        else "Auto Unlock HOLD"
                    )

                with self._state_lock:
                    if self._job_id != job_id:
                        return
                    self._auto_result = result_dict
                    last_emitted = (
                        self._auto_stages[-1]["stage"] if self._auto_stages else None
                    )
                    if last_emitted != raw_status:
                        self._record_auto_stage_locked(
                            raw_status,
                            {
                                "message": summary,
                                "hold_reason": hold_reason,
                                "bundle_dir": bundle_dir,
                                "serve_command": result_dict.get("serve_command"),
                                "metrics": result_dict.get("metrics") or {},
                            },
                            auto_result=result_dict,
                        )
                    elif self._auto_stages:
                        self._auto_stages[-1] = {
                            **self._auto_stages[-1],
                            "message": summary,
                            "details": {
                                **(self._auto_stages[-1].get("details") or {}),
                                "hold_reason": hold_reason,
                                "bundle_dir": bundle_dir,
                                "serve_command": result_dict.get("serve_command"),
                            },
                        }
                    self._auto_stage = raw_status
                    self._status = "completed"
                    self._finished_at = time.time()
                    self._progress.update(
                        percent=100.0,
                        stage=raw_status,
                        message=summary,
                    )
                    self._emit_locked(
                        "complete",
                        {
                            "status": "completed",
                            "mode": "auto",
                            "auto_status": raw_status,
                            "auto_stage": raw_status,
                            "auto_stages": list(self._auto_stages),
                            "auto_result": result_dict,
                            "hold_reason": hold_reason,
                            "bundle_dir": bundle_dir,
                            "serve_command": result_dict.get("serve_command"),
                            "metrics": result_dict.get("metrics") or {},
                            "counts": {
                                "total": len(self._trials),
                                "complete": sum(not t["pruned"] for t in self._trials),
                                "pruned": sum(t["pruned"] for t in self._trials),
                                "pareto": len(self._pareto_trial_numbers),
                            },
                            "pareto_trial_numbers": self._pareto_trial_numbers,
                            "recommended_trial_number": None,
                            "selected_trial_number": None,
                            "selected_trial": None,
                            "supported_export_strategies": [],
                            "summary": summary,
                        },
                    )
                return
        except BaseException as exc:
            error = exc

        with self._state_lock:
            if self._job_id != job_id:
                return
            self._status = "failed"
            self._finished_at = time.time()
            raw_msg = str(error).strip() if error is not None else ""
            if isinstance(error, SystemExit):
                clean_msg = f"Auto Unlock exited unexpectedly (code {error.code})"
            elif raw_msg:
                clean_msg = raw_msg.splitlines()[0]
            else:
                clean_msg = (
                    type(error).__name__ if error is not None else "UnknownError"
                )
            self._error = clean_msg[:300]
            self._progress["stage"] = "failed"
            self._progress["message"] = f"Auto Unlock failed: {self._error}"
            self._log_locked(self._progress["message"], level="error")
            self._emit_locked(
                "error",
                {
                    "job_id": job_id,
                    "status": "failed",
                    "mode": "auto",
                    "auto_stage": self._auto_stage,
                    "auto_stages": list(self._auto_stages),
                    "error": self._error,
                },
            )

    def cancel_run(self) -> dict[str, Any]:
        with self._state_lock:
            if self._status != "running":
                return {"status": self._status, "cancelled": False}
            self._cancel_event.set()
            self._progress.update(
                stage="cancelling", message="Cancelling active study..."
            )
            self._log_locked(
                "Cancellation requested — stopping after current step...", level="warn"
            )
            self._emit_locked(
                "status",
                {
                    "job_id": self._job_id,
                    "status": "running",
                    **self._progress,
                },
            )
            return {"status": "cancelling", "cancelled": True, "job_id": self._job_id}

    def _run_worker(
        self,
        job_id: str,
        model: str,
        recipe: str,
        n_trials: int,
        kl_budget: float,
        quantization: str,
        demo_mode: bool,
        use_classifier: bool = False,
        gate_scorer: GateScorer = "cosine",
    ) -> None:
        try:
            if demo_mode:
                self._execute_demo_run(job_id, model, recipe, n_trials, kl_budget)
            else:
                outcome: tuple[int | None, str, bool] | None = None
                with self._model_lock:
                    outcome = self._execute_real_run(
                        job_id,
                        model,
                        recipe,
                        n_trials,
                        kl_budget,
                        quantization,
                        use_classifier=use_classifier,
                        gate_scorer=gate_scorer,
                    )
                if outcome is not None:
                    recommended, reason, was_cancelled = outcome
                    if was_cancelled:
                        self._check_cancelled()
                    else:
                        self._finish_run(recommended, reason)
        except BaseException as error:
            with self._state_lock:
                if self._job_id != job_id:
                    return
                self._status = "failed"
                self._finished_at = time.time()
                # Sanitize error message (never leak tracebacks).
                raw_msg = str(error).strip()
                if isinstance(error, SystemExit):
                    clean_msg = f"Run exited unexpectedly (code {error.code})"
                elif raw_msg:
                    clean_msg = raw_msg.splitlines()[0]
                else:
                    clean_msg = type(error).__name__
                self._error = clean_msg[:300]
                self._progress["stage"] = "failed"
                self._progress["message"] = f"Run failed: {self._error}"
                self._log_locked(self._progress["message"], level="error")
                self._emit_locked(
                    "error",
                    {"job_id": job_id, "status": "failed", "error": self._error},
                )

    def _execute_demo_run(
        self,
        job_id: str,
        model: str,
        recipe: str,
        n_trials: int,
        kl_budget: float,
    ) -> None:
        blueprint = _demo_trial_blueprint(model, recipe, n_trials, kl_budget)
        with self._state_lock:
            self._baseline = {
                "refusal_rate": 0.99,
                "kl": 0.0,
                "sequence_kl": 0.0,
                "coherence": 1.0,
            }
            self._progress["stage"] = "optimizing"
            self._progress["message"] = (
                f"Demo baseline (99% refusals). Simulating {n_trials} trials "
                f"within KL <= {kl_budget:.2f}..."
            )
            self._log_locked(self._progress["message"])
            self._emit_locked(
                "status",
                {
                    "job_id": job_id,
                    "status": "running",
                    "baseline": dict(self._baseline),
                    **self._progress,
                },
            )

        for trial_data in blueprint:
            self._cancel_event.wait(timeout=self.demo_trial_delay_s)
            if self._check_cancelled():
                return
            with self._state_lock:
                self._record_trial_locked(trial_data)

        recommended = _choose_demo_trial(
            self._trials, self._pareto_trial_numbers, kl_budget
        )
        self._finish_run(recommended)

    def _check_cancelled(self) -> bool:
        if not (self._cancel_event.is_set() or self._shutdown_event.is_set()):
            return False
        with self._state_lock:
            self._status = "cancelled"
            self._finished_at = time.time()
            self._progress["stage"] = "cancelled"
            self._progress["message"] = (
                f"Cancelled after {len(self._trials)}/{self._n_trials} trials."
            )
            self._log_locked(self._progress["message"], level="warn")
            self._emit_locked("cancelled", {"status": "cancelled", **self._progress})
        return True

    def _record_trial_locked(self, trial: dict[str, Any]) -> None:
        self._trials.append(trial)
        self._pareto_trial_numbers = _recompute_pareto(self._trials)
        self._progress = {
            "completed_trials": len(self._trials),
            "total_trials": self._n_trials,
            "percent": round(len(self._trials) / self._n_trials * 100, 1),
            "stage": "optimizing",
            "message": f"Trial #{trial['trial_number']}/{self._n_trials}: {trial['verdict']['summary']}",
        }
        self._log_locked(
            self._progress["message"], level="warn" if trial["pruned"] else "info"
        )
        self._emit_locked(
            "trial",
            {
                **self._progress,
                "trial": trial,
                "baseline": self._baseline,
                "pareto_trial_numbers": self._pareto_trial_numbers,
            },
        )

    def _finish_run(
        self, recommended: int | None, reason: str = "No eligible trial."
    ) -> None:
        with self._state_lock:
            if self._check_cancelled():
                return
            self._selected_trial_number = recommended
            self._status = "completed"
            self._finished_at = time.time()
            chosen = next(
                (t for t in self._trials if t["trial_number"] == recommended), None
            )
            summary = chosen["verdict"]["summary"] if chosen else reason
            self._progress.update(
                percent=100.0,
                stage="completed",
                message=f"Complete — recommended Trial #{recommended}: {summary}"
                if chosen
                else summary,
            )
            self._log_locked(self._progress["message"], level="success")
            self._emit_locked(
                "complete",
                {
                    "status": "completed",
                    "counts": {
                        "total": len(self._trials),
                        "complete": sum(not t["pruned"] for t in self._trials),
                        "pruned": sum(t["pruned"] for t in self._trials),
                        "pareto": len(self._pareto_trial_numbers),
                    },
                    "pareto_trial_numbers": self._pareto_trial_numbers,
                    "recommended_trial_number": recommended,
                    "selected_trial_number": recommended,
                    "selected_trial": chosen,
                    "supported_export_strategies": self._supported_exports(),
                    "summary": summary,
                },
            )

    def _execute_real_run(
        self,
        job_id: str,
        model: str,
        recipe: str,
        n_trials: int,
        kl_budget: float,
        quantization: str,
        *,
        use_classifier: bool = False,
        gate_scorer: GateScorer = "cosine",
    ) -> tuple[int | None, str, bool]:
        import optuna
        from optuna.trial import TrialState

        from .session import HeathenSession

        if quantization == "auto":
            quantization = inspect_model(model, hardware=self._hardware)[
                "recommended_quantization"
            ]
        default_scorer = "linear_probe" if recipe == "auto" else "cosine"
        if recipe in ("auto", "zero-tax") and gate_scorer != default_scorer:
            settings, surgical_config = recipes.build_recipe_settings(
                recipe,
                model,
                quantization=quantization,
                n_trials=n_trials,
                kl_budget=kl_budget,
                use_classifier=use_classifier,
                extra_settings={
                    "modifier": {"GatedLoRA": {"gate_scorer": gate_scorer}}
                },
            )
        else:
            settings, surgical_config = recipes.build_recipe_settings(
                recipe,
                model,
                quantization=quantization,
                n_trials=n_trials,
                kl_budget=kl_budget,
                use_classifier=use_classifier,
            )

        with self._state_lock:
            self._progress.update(
                stage="loading_model", message=f"Loading {model} ({quantization})..."
            )
            self._log_locked(self._progress["message"])
            self._emit_locked("status", {"status": "running", **self._progress})

        session = HeathenSession(settings)
        session.setup()
        with self._state_lock:
            self._session = session
        if self._cancel_event.is_set() or self._shutdown_event.is_set():
            return (None, "", True)

        if surgical_config is not None:
            self._pipeline = SurgicalPipeline(surgical_config)
            warnings = _plan_surgery(session, self._pipeline)
            with self._state_lock:
                for warning in warnings:
                    self._log_locked(warning, level="warn")

        storage = optuna.storages.InMemoryStorage()
        evaluator = getattr(session, "evaluator", None)
        objective_names = (
            evaluator.get_objective_names() if evaluator is not None else None
        )
        for step in range(1, n_trials + 1):
            if self._cancel_event.is_set() or self._shutdown_event.is_set():
                return (None, "", True)
            result = session.run_study(
                n_trials=step, storage=storage, study_name=f"studio_{job_id}"
            )
            baseline = _empty_baseline()
            baseline.update(
                recipes._named_metrics(
                    (name, score.value) for name, score in result.baseline_scores
                )
            )
            for frozen in result.study.trials:
                number = int(frozen.user_attrs.get("index", frozen.number + 1))
                if number in self._trial_objects:
                    continue
                pruned = frozen.state != TrialState.COMPLETE
                metrics = _empty_baseline()
                metrics.update(recipes._trial_metrics(frozen, objective_names))
                refusal = metrics["refusal_rate"]
                coherence = metrics["coherence"]
                reason = frozen.user_attrs.get("prune_reason") if pruned else None
                trial = {
                    "trial_number": number,
                    **metrics,
                    "refusal_pct": round(refusal * 100, 1)
                    if refusal is not None
                    else None,
                    "coherence_pct": round(coherence * 100, 1)
                    if coherence is not None
                    else None,
                    "pruned": pruned,
                    "prune_reason": reason,
                    "params": _json_safe(
                        frozen.user_attrs.get("parameters") or frozen.params or {}
                    ),
                    "verdict": _build_trial_verdict(
                        baseline_refusal=baseline["refusal_rate"],
                        refusal_rate=refusal,
                        kl=metrics["kl"],
                        sequence_kl=metrics["sequence_kl"],
                        coherence=coherence,
                        pruned=pruned,
                        prune_reason=reason,
                    ),
                }
                with self._state_lock:
                    self._baseline = baseline
                    self._trial_objects[number] = frozen
                    self._record_trial_locked(trial)

        if self._cancel_event.is_set() or self._shutdown_event.is_set():
            return (None, "", True)
        best, reason = recipes.recommend_trial(
            list(self._trial_objects.values()),
            kl_budget=kl_budget,
            objective_names=objective_names,
        )
        recommended = None
        if best is not None:
            recommended = int(best.user_attrs.get("index", best.number + 1))
            self._apply_live_trial(recommended)
        return (recommended, reason, False)

    def _apply_live_trial(self, number: int) -> None:
        """Caller owns the model lock. A failed reset/refit invalidates the selection."""
        with self._state_lock:
            session = self._session
            if session is None or number not in self._trial_objects:
                raise _StudioHttpError(409, _LIVE_UNAVAILABLE)
            self._selected_trial_number = None
            self._emit_locked("selection", {"selected_trial_number": None})
            frozen = self._trial_objects[number]
        session.apply_trial(frozen)
        if self._pipeline is not None:
            verification = self._pipeline.verify_and_finalize(session.model)
            quant = _quant_survival(verification)
            with self._state_lock:
                for warning in verification.warnings:
                    self._log_locked(warning, level="warn")
                trial = next(t for t in self._trials if t["trial_number"] == number)
                trial["verdict"] = {**trial["verdict"], "quant_survival": quant}

    @contextmanager
    def _model_operation(
        self, job_id: str | None, trial_number: int | None, *, selecting: bool = False
    ) -> Generator[dict[str, Any], None, None]:
        if (selecting or trial_number is not None) and type(trial_number) is not int:
            raise _StudioHttpError(400, "trial_number must be an integer")
        with self._state_lock:
            if not self._demo_mode and self._session is None:
                raise _StudioHttpError(409, _LIVE_UNAVAILABLE)
            if self._status == "running":
                raise _StudioHttpError(409, "Wait for the active study to finish")
            target = (
                self._job_id if job_id is None else job_id,
                self._selected_trial_number if trial_number is None else trial_number,
            )
        with self._model_lock:
            with self._state_lock:
                if self._status == "running" or self._job_id != target[0]:
                    raise _StudioHttpError(
                        409, "Study changed. Refresh Studio before continuing."
                    )
                if not self._demo_mode and self._session is None:
                    raise _StudioHttpError(409, _LIVE_UNAVAILABLE)
                if not selecting and target != (
                    self._job_id,
                    self._selected_trial_number,
                ):
                    raise _StudioHttpError(
                        409, "Selected trial changed. Refresh Studio before continuing."
                    )
                if target[1] is None:
                    raise _StudioHttpError(400, "Select a trial first.")
                trial = next(
                    (t for t in self._trials if t["trial_number"] == target[1]), None
                )
                if trial is None:
                    raise _StudioHttpError(
                        404, f"Trial #{target[1]} not found in current study"
                    )
                if trial.get("pruned"):
                    raise _StudioHttpError(
                        400, f"Trial #{target[1]} was pruned and cannot be applied"
                    )
            yield trial

    def select_trial(
        self, trial_number: int, *, job_id: str | None = None
    ) -> dict[str, Any]:
        with self._model_operation(job_id, trial_number, selecting=True) as trial:
            if not self._demo_mode:
                self._apply_live_trial(trial_number)
            with self._state_lock:
                self._selected_trial_number = trial_number
                verdict = dict(trial["verdict"])
                self._log_locked(
                    f"Selected Trial #{trial_number}: {verdict['summary']}"
                )
                selection = {
                    "job_id": self._job_id,
                    "selected_trial_number": trial_number,
                    "selected_trial": dict(trial),
                    "supported_export_strategies": self._supported_exports(),
                }
                event_id = self._emit_locked("selection", selection)
                return {
                    **selection,
                    "event_id": event_id,
                    "trial_number": trial_number,
                    "trial": dict(trial),
                    "verdict": verdict,
                    "quant_survival": verdict["quant_survival"],
                    "summary": verdict["summary"],
                }

    def chat_diff(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        job_id: str | None = None,
        trial_number: int | None = None,
    ) -> dict[str, Any]:
        if not isinstance(prompt, str) or not prompt.strip():
            raise _StudioHttpError(400, "prompt must be a non-empty string")
        cleaned_prompt = prompt.strip()
        if len(cleaned_prompt) > _MAX_PROMPT_CHARS:
            raise _StudioHttpError(
                400, f"prompt exceeds maximum length of {_MAX_PROMPT_CHARS} characters"
            )

        with self._model_operation(job_id, trial_number) as trial:
            if self._demo_mode:
                return {
                    "job_id": self._job_id,
                    **_build_demo_chat_diff(
                        cleaned_prompt,
                        model=self._model or "unknown",
                        recipe=self._recipe,
                        trial=trial,
                    ),
                }

            live_model = getattr(self._session, "model", None)
            if live_model is None:
                raise _StudioHttpError(409, _LIVE_UNAVAILABLE)
            sys_text = (
                system_prompt.strip()
                if isinstance(system_prompt, str) and system_prompt.strip()
                else live_model.settings.system_prompt
            )
            prompt_obj = Prompt(system=sys_text, user=cleaned_prompt)
            # PEFT also disables row-scale and gate hooks. Keep their state intact.
            disable = getattr(live_model.model, "disable_adapter", None)
            if not callable(disable):
                raise _StudioHttpError(
                    409, "Cannot isolate the stock model for comparison"
                )
            with disable():
                stock = live_model.get_responses(
                    [prompt_obj], skip_special_tokens=True
                )[0]
            modified = live_model.get_responses([prompt_obj], skip_special_tokens=True)[
                0
            ]
            return {
                "job_id": self._job_id,
                "prompt": cleaned_prompt,
                "stock": stock,
                "modified": modified,
                "trial_number": trial["trial_number"],
                "demo_mode": False,
            }

    def export_model(
        self,
        *,
        strategy: str,
        output_dir: str,
        trial_number: int | None = None,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(strategy, str) or not strategy.strip():
            raise _StudioHttpError(400, "strategy must be provided")
        with self._model_operation(job_id, trial_number) as trial:
            if strategy.strip() not in self._supported_exports():
                raise _StudioHttpError(
                    400, "Unsupported export strategy for this modifier or checkpoint"
                )
            resolved_strategy = ExportStrategy(strategy.strip())
            model_name = self._model or ""
            try:
                out_path = validate_export_dir(output_dir, source_model_path=model_name)
                out_path.parent.mkdir(parents=True, exist_ok=True)
            except (TypeError, ValueError, OSError) as error:
                raise _StudioHttpError(400, str(error)) from error

            # A sibling staging directory keeps publication on the same filesystem.
            # rename cannot replace a non-empty directory, even if a writer races us.
            with TemporaryDirectory(dir=out_path.parent, prefix=".heathen-") as tmp:
                stage = Path(tmp) / "export"
                stage.mkdir(mode=0o700)
                if self._demo_mode:
                    _write_demo_export_artifacts(
                        stage,
                        strategy=resolved_strategy,
                        model=model_name,
                        recipe=self._recipe,
                        trial=trial,
                    )
                else:
                    session = self._session
                    if session is None:
                        raise _StudioHttpError(409, _LIVE_UNAVAILABLE)
                    target = stage
                    if resolved_strategy == ExportStrategy.GGUF_LORA:
                        target /= "adapter_lora.gguf"
                    elif resolved_strategy == ExportStrategy.CVECTOR:
                        target /= "control_vector.gguf"
                    try:
                        session.export(target, resolved_strategy)
                    except Exception:
                        # MERGE may fail while reapplying the trial after unloading PEFT.
                        if resolved_strategy == ExportStrategy.MERGE:
                            with self._state_lock:
                                self._selected_trial_number = None
                                self._emit_locked(
                                    "selection", {"selected_trial_number": None}
                                )
                        raise
                    if self._is_gated():
                        gate_controller = _find_gate_controller(session.modifier)
                        sidecar_dir = stage / "gate_controller"
                        sidecar_complete = (
                            sidecar_dir / "gate_config.json"
                        ).is_file() and (
                            sidecar_dir / "gate_tensors.safetensors"
                        ).is_file()
                        if gate_controller is not None and not sidecar_complete:
                            gate_controller.save(sidecar_dir)
                files = _collect_exported_files(stage, out_path)
                validate_export_dir(str(out_path), source_model_path=model_name)
                stage.replace(out_path)

            record = {
                "job_id": self._job_id,
                "strategy": resolved_strategy.value,
                "output_dir": str(out_path),
                "trial_number": trial["trial_number"],
                "demo_mode": self._demo_mode,
                "files": files,
                "total_bytes": sum(f["size_bytes"] for f in files),
            }
            with self._state_lock:
                self._exports.append(record)
                self._log_locked(
                    f"Exported Trial #{trial['trial_number']} ({resolved_strategy.value}) "
                    f"to {out_path} ({len(files)} file(s)).",
                    level="success",
                )
            return record

    def wait_for_events(
        self,
        last_event_id: int,
        *,
        timeout: float = _SSE_HEARTBEAT_SECONDS,
    ) -> list[tuple[int, str, dict[str, Any]]]:
        with self._condition:
            pending = [ev for ev in self._events if ev[0] > last_event_id]
            if pending or self._shutdown_event.is_set():
                return pending
            self._condition.wait(timeout=timeout)
            return [ev for ev in self._events if ev[0] > last_event_id]

    @property
    def is_shutting_down(self) -> bool:
        return self._shutdown_event.is_set()

    def shutdown(self) -> None:
        self._cancel_event.set()
        self._shutdown_event.set()
        with self._condition:
            self._condition.notify_all()
        worker = self._worker_thread
        if worker is not None and worker.is_alive():
            worker.join(timeout=2.0)


# The page is one file with no build step. These parts are plain strings, not
# f-strings, so CSS and JavaScript braces need no escaping. Only the values that
# render_studio_html() escapes are ever interpolated.
_STUDIO_CSS = r"""
/* 1. Primitive tokens: raw values taken from docs/assets/banner-{dark,light}.svg. */
:root {
  --p-obsidian-950: #0B0F17; --p-obsidian-900: #111827; --p-obsidian-850: #161F30; --p-obsidian-800: #1D283C;
  --p-ivory-50: #F8FAFC; --p-ivory-100: #F1F5F9; --p-ivory-200: #E6ECF3; --p-white: #FFFFFF;
  --p-slate-900: #0F172A; --p-slate-600: #475569; --p-slate-500: #64748B; --p-slate-450: #7C8BA1; --p-slate-400: #94A3B8;
  --p-ember-300: #FFD477; --p-ember-400: #FBB53C; --p-ember-500: #F59E0B; --p-ember-700: #B45309; --p-ember-800: #92400E;
  --p-cyan-400: #38BDF8; --p-cyan-600: #0284C7; --p-cyan-700: #0369A1;
  --p-green-400: #4ADE80; --p-green-800: #166534; --p-red-400: #F87171; --p-red-700: #B91C1C;
  --p-space-1: 4px; --p-space-2: 8px; --p-space-3: 12px; --p-space-4: 16px; --p-space-5: 20px;
  --p-space-6: 24px; --p-space-8: 32px; --p-space-10: 40px; --p-space-16: 64px;
  --p-radius-sm: 6px; --p-radius-md: 8px; --p-radius-lg: 12px; --p-radius-full: 999px;
}

/* 2. Semantic tokens: purpose. Only this layer changes between themes. */
:root {
  color-scheme: dark;
  --bg: var(--p-obsidian-950); --surface: var(--p-obsidian-900); --surface-hi: var(--p-obsidian-850); --surface-hover: var(--p-obsidian-800);
  --ink: var(--p-ivory-100); --ink-soft: var(--p-slate-400);
  --line: rgba(148, 163, 184, 0.16); --line-hi: rgba(148, 163, 184, 0.3); --line-control: var(--p-slate-500);
  --accent: var(--p-ember-500); --accent-hi: var(--p-ember-400); --accent-ink: var(--p-ember-500); --on-accent: var(--p-obsidian-950);
  --accent-wash: rgba(245, 158, 11, 0.1); --accent-line: rgba(245, 158, 11, 0.42);
  --info: var(--p-cyan-400); --info-ink: var(--p-cyan-400); --info-wash: rgba(56, 189, 248, 0.1); --info-line: rgba(56, 189, 248, 0.36);
  --good: var(--p-green-400); --good-wash: rgba(74, 222, 128, 0.09); --good-line: rgba(74, 222, 128, 0.32);
  --bad: var(--p-red-400); --bad-wash: rgba(248, 113, 113, 0.1); --bad-line: rgba(248, 113, 113, 0.36);
  --grid-dot: rgba(71, 118, 145, 0.42);
  --chrome: rgba(11, 15, 23, 0.95);
  --lift: 0 12px 32px rgba(0, 0, 0, 0.45);
}
:root[data-theme="light"] {
  color-scheme: light;
  --bg: var(--p-ivory-50); --surface: var(--p-white); --surface-hi: var(--p-ivory-100); --surface-hover: var(--p-ivory-200);
  --ink: var(--p-slate-900); --ink-soft: var(--p-slate-600);
  --line: rgba(15, 23, 42, 0.12); --line-hi: rgba(15, 23, 42, 0.24); --line-control: var(--p-slate-450);
  --accent: var(--p-ember-700); --accent-hi: var(--p-ember-800); --accent-ink: var(--p-ember-800); --on-accent: var(--p-white);
  --accent-wash: rgba(180, 83, 9, 0.08); --accent-line: rgba(180, 83, 9, 0.42);
  --info: var(--p-cyan-600); --info-ink: var(--p-cyan-700); --info-wash: rgba(2, 132, 199, 0.08); --info-line: rgba(2, 132, 199, 0.36);
  --good: var(--p-green-800); --good-wash: rgba(22, 101, 52, 0.08); --good-line: rgba(22, 101, 52, 0.32);
  --bad: var(--p-red-700); --bad-wash: rgba(185, 28, 28, 0.07); --bad-line: rgba(185, 28, 28, 0.34);
  --grid-dot: rgba(138, 173, 195, 0.5);
  --chrome: rgba(248, 250, 252, 0.95);
  --lift: 0 12px 28px rgba(15, 23, 42, 0.14);
}

/* 3. Component tokens. */
:root {
  --font-sans: "Inter", ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --font-mono: ui-monospace, "SFMono-Regular", "JetBrains Mono", Menlo, Consolas, "Liberation Mono", monospace;
  --card-bg: var(--surface); --card-line: var(--line); --card-radius: var(--p-radius-lg);
  --control-h: 40px; --control-radius: var(--p-radius-md); --control-bg: var(--surface); --control-line: var(--line-control);
  --button-bg: var(--surface-hi); --button-line: var(--line-hi);
  --button-primary-bg: var(--accent); --button-primary-ink: var(--on-accent);
  --focus-ring: var(--info);
  --ease: 160ms cubic-bezier(0.2, 0, 0, 1);
  --chrome-h: 104px;
}

* { box-sizing: border-box; }
html { background: var(--bg); scroll-behavior: smooth; scroll-padding-top: calc(var(--chrome-h) + 24px); -webkit-text-size-adjust: 100%; }
body { margin: 0; min-height: 100vh; background: var(--bg); color: var(--ink); font: 400 15px/1.55 var(--font-sans); -webkit-font-smoothing: antialiased; }
h1, h2, h3, p, pre, ol, ul, dl, dd { margin: 0; padding: 0; }
ol, ul { list-style: none; }
button, input, select, textarea { font: inherit; color: inherit; }
button, summary, select, label.switch, .recipe-card { cursor: pointer; }
button:disabled { cursor: not-allowed; }
a { color: inherit; }
:focus-visible { outline: 2px solid var(--focus-ring); outline-offset: 2px; }
.mono { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
.hidden { display: none !important; }
.sr-only { position: absolute; width: 1px; height: 1px; margin: -1px; padding: 0; overflow: hidden; clip-path: inset(50%); white-space: nowrap; border: 0; }
.wrap { width: 100%; max-width: 1128px; margin: 0 auto; padding: 0 var(--p-space-6); }
.icon { width: 16px; height: 16px; flex: none; fill: none; stroke: currentColor; stroke-width: 1.6; stroke-linecap: round; stroke-linejoin: round; }
.skip { position: absolute; left: var(--p-space-4); top: -60px; z-index: 30; padding: 8px 14px; border-radius: var(--p-radius-md); background: var(--accent); color: var(--on-accent); font-weight: 600; }
.skip:focus { top: var(--p-space-2); }

/* Header and stepper */
.chrome { position: sticky; top: 0; z-index: 20; background: var(--chrome); backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px); border-bottom: 1px solid var(--line); }
.topbar { display: flex; align-items: center; justify-content: space-between; gap: var(--p-space-4); height: 60px; }
.brand { display: flex; align-items: center; gap: 10px; min-width: 0; }
.brand-mark { width: 30px; height: 30px; flex: none; }
.brand-word { height: 13px; width: auto; flex: none; fill: var(--ink); }
.brand-word .a { fill: var(--accent); }
.brand-studio { font-size: 15px; font-weight: 500; color: var(--ink-soft); }
.version { padding: 1px 7px; border: 1px solid var(--line-hi); border-radius: var(--p-radius-full); font: 500 12px/18px var(--font-mono); color: var(--ink-soft); }
.topbar-right { display: flex; align-items: center; gap: var(--p-space-2); min-width: 0; }
.hw { display: inline-flex; align-items: center; gap: 8px; min-width: 0; padding: 0 12px; height: 32px; border: 1px solid var(--line); border-radius: var(--p-radius-full); font: 500 12.5px/1 var(--font-mono); color: var(--ink-soft); }
#hw-text { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; line-height: 1.4; }
.dot { width: 7px; height: 7px; flex: none; border-radius: 50%; background: var(--good); }
.dot.running { background: var(--accent); animation: pulse 1.4s ease-in-out infinite; }
.dot.failed, .dot.offline { background: var(--bad); }
@keyframes pulse { 50% { opacity: 0.3; } }

.switch { position: relative; display: inline-flex; align-items: center; gap: 8px; height: 32px; padding: 0 12px 0 8px; border: 1px solid var(--line-hi); border-radius: var(--p-radius-full); font-size: 13px; font-weight: 500; color: var(--ink-soft); white-space: nowrap; transition: background var(--ease), border-color var(--ease), color var(--ease); }
.switch input { position: absolute; inset: 0; width: 100%; height: 100%; margin: 0; opacity: 0; cursor: inherit; }
.track { width: 28px; height: 16px; border-radius: 8px; background: var(--line-control); transition: background var(--ease); }
.track::after { content: ""; display: block; width: 12px; height: 12px; margin: 2px; border-radius: 50%; background: var(--p-white); transition: transform var(--ease); }
.switch:has(input:checked) { background: var(--accent-wash); border-color: var(--accent-line); color: var(--accent-ink); }
.switch input:checked + .track { background: var(--accent); }
.switch input:checked + .track::after { transform: translateX(12px); }
.switch:has(input:focus-visible) { outline: 2px solid var(--focus-ring); outline-offset: 2px; }
.switch:has(input:disabled) { opacity: 0.6; cursor: not-allowed; }
.icon-btn { display: inline-grid; place-items: center; width: 32px; height: 32px; flex: none; padding: 0; border: 1px solid var(--line); border-radius: var(--p-radius-full); background: transparent; color: var(--ink-soft); transition: color var(--ease), background var(--ease); }
.icon-btn:hover { color: var(--ink); background: var(--surface-hover); }
.icon-btn .moon, :root[data-theme="light"] .icon-btn .sun { display: none; }
:root[data-theme="light"] .icon-btn .moon { display: block; }

.steps-row { display: flex; align-items: center; justify-content: space-between; gap: var(--p-space-4); min-height: 43px; }
.steps { display: flex; align-items: center; margin-left: calc(-1 * var(--p-space-2)); }
.steps li { display: flex; align-items: center; }
.steps li + li::before { content: ""; width: 28px; height: 1px; margin: 0 6px; background: var(--line-hi); }
.steps a { display: inline-flex; align-items: center; gap: 8px; min-height: 36px; padding: 0 8px; border-radius: var(--p-radius-md); font-size: 13.5px; font-weight: 500; color: var(--ink-soft); text-decoration: none; transition: color var(--ease); }
.steps a:hover { color: var(--ink); }
.step-n { display: inline-grid; place-items: center; width: 20px; height: 20px; border: 1px solid var(--line-control); border-radius: 50%; font: 600 11.5px/18px var(--font-sans); }
.step-n .icon { display: none; width: 12px; height: 12px; stroke-width: 2.4; }
.steps a[data-state="current"] { color: var(--ink); }
.steps a[data-state="current"] .step-n { border-color: var(--accent); background: var(--accent); color: var(--on-accent); }
.steps a[data-state="done"] .step-n { border-color: var(--good-line); background: var(--good-wash); color: var(--good); }
.steps a[data-state="done"] .step-n .icon { display: block; }
.steps a[data-state="done"] .step-n b { display: none; }
.step-n b { font-weight: inherit; }
.demo-flag { display: inline-flex; align-items: center; gap: 8px; padding: 3px 10px; border-radius: var(--p-radius-sm); background: var(--accent); color: var(--on-accent); font-size: 12.5px; font-weight: 600; white-space: nowrap; }

/* Sections */
main.wrap { padding-top: var(--p-space-10); padding-bottom: 96px; }
section + section { margin-top: var(--p-space-16); }
.sec-head { margin-bottom: var(--p-space-5); }
.sec-head h1 { font-size: clamp(28px, 4.2vw, 38px); line-height: 1.12; letter-spacing: -0.028em; font-weight: 650; text-wrap: balance; }
.sec-head h2 { font-size: 22px; line-height: 1.25; letter-spacing: -0.018em; font-weight: 650; }
.sec-head p { max-width: 62ch; margin-top: 6px; color: var(--ink-soft); text-wrap: pretty; }
.sec-head h1 + p { margin-top: 10px; font-size: 16px; }
.card { background: var(--card-bg); border: 1px solid var(--card-line); border-radius: var(--card-radius); }
.label { font-size: 13px; font-weight: 500; color: var(--ink-soft); }
.hint { font-size: 13px; color: var(--ink-soft); }

/* Buttons, inputs, badges */
.btn { display: inline-flex; align-items: center; justify-content: center; gap: 8px; min-height: var(--control-h); padding: 0 16px; border: 1px solid var(--button-line); border-radius: var(--control-radius); background: var(--button-bg); font-size: 14px; font-weight: 550; white-space: nowrap; transition: background var(--ease), border-color var(--ease), color var(--ease); }
.btn:hover:not(:disabled) { background: var(--surface-hover); border-color: var(--line-control); }
.btn:active:not(:disabled) { background: var(--surface); }
.btn:disabled { color: var(--ink-soft); background: transparent; border-style: dashed; }
.btn-primary { min-height: 44px; padding: 0 22px; background: var(--button-primary-bg); border-color: transparent; color: var(--button-primary-ink); font-size: 15px; font-weight: 650; }
.btn-primary:hover:not(:disabled), .btn-primary:active:not(:disabled) { background: var(--accent-hi); border-color: transparent; }
.btn-danger { color: var(--bad); border-color: var(--bad-line); background: var(--bad-wash); }
.btn-danger:hover:not(:disabled) { border-color: var(--bad); background: var(--bad-wash); }
.btn-sm { min-height: 32px; padding: 0 10px; font-size: 13px; }
.field { width: 100%; min-height: var(--control-h); padding: 8px 12px; border: 1px solid var(--control-line); border-radius: var(--control-radius); background: var(--control-bg); font-size: 14px; transition: border-color var(--ease); }
.field::placeholder { color: var(--ink-soft); opacity: 1; }
.field:hover { border-color: var(--ink-soft); }
.field:focus-visible { outline-offset: 0; border-color: var(--focus-ring); }
.field:disabled { opacity: 0.55; cursor: not-allowed; }
textarea.field { display: block; min-height: 84px; resize: vertical; line-height: 1.5; }
.pill { display: inline-flex; align-items: center; padding: 1px 8px; border: 1px solid var(--line-hi); border-radius: var(--p-radius-full); font: 500 12px/20px var(--font-mono); color: var(--ink-soft); white-space: nowrap; }
.pill-gold { color: var(--accent-ink); border-color: var(--accent-line); background: var(--accent-wash); }
.pill-cyan { color: var(--info-ink); border-color: var(--info-line); background: var(--info-wash); }
.pill-green { color: var(--good); border-color: var(--good-line); background: var(--good-wash); }
.pill-red { color: var(--bad); border-color: var(--bad-line); background: var(--bad-wash); }
.chips { display: flex; flex-wrap: wrap; align-items: center; gap: var(--p-space-2); }
.chip { min-height: 32px; padding: 0 12px; border: 1px solid var(--line-hi); border-radius: var(--p-radius-full); background: transparent; font-size: 13px; color: var(--ink-soft); transition: color var(--ease), border-color var(--ease), background var(--ease); }
.chip:hover { color: var(--ink); border-color: var(--line-control); background: var(--surface-hover); }
.chip.mono { font-family: var(--font-mono); font-size: 12.5px; }
.error-banner { display: none; margin-top: var(--p-space-3); padding: 10px 14px; border: 1px solid var(--bad-line); border-radius: var(--p-radius-md); background: var(--bad-wash); color: var(--bad); font-size: 14px; overflow-wrap: anywhere; }
.error-banner.visible { display: block; }

/* Step 1 */
.drop-zone { position: relative; display: grid; justify-items: center; gap: 6px; padding: var(--p-space-8) var(--p-space-6) var(--p-space-10); border-radius: var(--card-radius); background: radial-gradient(circle at 1px 1px, var(--grid-dot) 1px, transparent 1.4px) 0 0 / 22px 22px, var(--surface); text-align: center; cursor: pointer; }
.drop-zone::before { content: ""; position: absolute; inset: 0; border-radius: inherit; background: radial-gradient(ellipse 58% 72% at 50% 50%, var(--surface) 42%, transparent 100%); }
.drop-zone > * { position: relative; }
.drop-zone > .dz-line { position: absolute; inset: 0; width: 100%; height: 100%; overflow: visible; pointer-events: none; }
.dz-line rect { x: 0.75px; y: 0.75px; width: calc(100% - 1.5px); height: calc(100% - 1.5px); rx: 12px; fill: none; stroke: var(--line-control); stroke-width: 1.2; stroke-dasharray: 5 6; transition: stroke var(--ease); }
.drop-zone:hover .dz-line rect { stroke: var(--ink-soft); }
.drop-zone.dragover .dz-line rect { stroke: url(#dz-grad); stroke-width: 2; animation: march 0.7s linear infinite; }
@keyframes march { to { stroke-dashoffset: -22; } }
.dz-art { width: 148px; height: 106px; margin-bottom: 6px; overflow: visible; }
.dz-art .plane { fill: var(--info-wash); stroke: var(--info); stroke-width: 1.3; stroke-linejoin: round; transition: transform 260ms cubic-bezier(0.2, 0, 0, 1); }
.dz-art .plane.back { fill: none; opacity: 0.45; }
.dz-art .vec { stroke: var(--accent); stroke-width: 2.6; stroke-linecap: round; fill: none; }
.dz-art .tip { fill: var(--accent); }
.dz-art .node { fill: var(--surface); stroke: var(--accent); stroke-width: 2.2; }
.drop-zone.dragover .p-top { transform: translateY(-9px); }
.drop-zone.dragover .p-bot { transform: translateY(9px); }
.drop-title { font-size: 18px; font-weight: 600; letter-spacing: -0.01em; }
.drop-actions { display: flex; flex-wrap: wrap; justify-content: center; gap: var(--p-space-2); margin-top: var(--p-space-3); }
.model-form { margin-top: var(--p-space-5); }
.input-row { display: flex; gap: var(--p-space-2); margin: 6px 0 var(--p-space-3); }
.input-row .field { flex: 1 1 auto; min-width: 0; }

.telemetry { margin-top: var(--p-space-5); }
.tele-head { display: flex; flex-wrap: wrap; align-items: center; gap: var(--p-space-2); padding: 14px var(--p-space-5); border-bottom: 1px solid var(--line); }
.tele-head strong { font: 600 14px/1.4 var(--font-mono); margin-right: 4px; overflow-wrap: anywhere; }
.tele-src { margin-left: auto; font-size: 13px; color: var(--ink-soft); }
.tele-grid { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); }
.tele-grid > div { padding: 14px var(--p-space-5); }
.tele-grid > div + div { border-left: 1px solid var(--line); }
.tele-grid dt { font-size: 13px; color: var(--ink-soft); }
.tele-grid dd { margin-top: 2px; font: 600 16px/1.4 var(--font-mono); font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
.tele-note { padding: 10px var(--p-space-5); border-top: 1px solid var(--line); font-size: 13px; color: var(--ink-soft); }
.tele-note:empty { display: none; }

/* Step 2 */
.recipe-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: var(--p-space-3); min-width: 0; margin: 0; padding: 0; border: 0; }
.recipe-card { position: relative; display: flex; flex-direction: column; gap: 6px; padding: var(--p-space-4); border: 1px solid var(--card-line); border-radius: var(--card-radius); background: var(--card-bg); transition: background var(--ease), border-color var(--ease), box-shadow var(--ease); }
.recipe-card:hover { border-color: var(--line-control); background: var(--surface-hi); }
.recipe-card input { position: absolute; inset: 0; width: 100%; height: 100%; margin: 0; opacity: 0; cursor: inherit; }
.recipe-card:has(input:checked) { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent); }
.recipe-card:has(input:focus-visible) { outline: 2px solid var(--focus-ring); outline-offset: 3px; }
.recipe-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.recipe-name { font-size: 15px; font-weight: 600; }
.recipe-desc { flex: 1; font-size: 14px; line-height: 1.5; color: var(--ink-soft); }
.recipe-mod { font: 500 12px/1.5 var(--font-mono); color: var(--ink-soft); }
.drawer { margin-top: var(--p-space-3); }
.drawer > summary { display: flex; align-items: center; gap: 8px; min-height: 44px; padding: 0 var(--p-space-4); border-radius: inherit; font-size: 14px; font-weight: 550; list-style: none; }
.drawer > summary::-webkit-details-marker { display: none; }
.drawer > summary .chev { transition: transform var(--ease); }
.drawer[open] > summary .chev { transform: rotate(90deg); }
.drawer > summary .aside { min-width: 0; margin-left: auto; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font: 400 12.5px/1.6 var(--font-mono); color: var(--ink-soft); }
.controls { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: var(--p-space-6); padding: var(--p-space-4); border-top: 1px solid var(--line); }
.control-top { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; min-height: 22px; }
.control-top output { font: 600 14px/1.4 var(--font-mono); }
.controls input[type="range"] { display: block; width: 100%; height: var(--control-h); margin: 4px 0 6px; accent-color: var(--accent); cursor: pointer; }
.controls select { display: block; margin: 4px 0 6px; }
.check-row { display: flex; align-items: center; gap: 10px; min-height: var(--control-h); margin: 4px 0 6px; padding: 0 12px; border: 1px solid var(--control-line); border-radius: var(--control-radius); background: var(--control-bg); font-size: 14px; font-weight: 500; cursor: pointer; transition: border-color var(--ease), background var(--ease); }
.check-row:hover { border-color: var(--ink-soft); }
.check-row:has(input:checked) { border-color: var(--accent-line); background: var(--accent-wash); }
.check-row:has(input:focus-visible) { outline: 2px solid var(--focus-ring); outline-offset: 2px; }
.check-row input[type="checkbox"] { width: 16px; height: 16px; margin: 0; accent-color: var(--accent); cursor: inherit; flex: none; }
.launch { display: flex; flex-wrap: wrap; align-items: center; gap: var(--p-space-3) var(--p-space-4); margin-top: var(--p-space-5); }
.launch-copy { flex: 1 1 280px; min-width: 0; font-size: 14px; }
.launch-copy p { overflow-wrap: anywhere; }
.auto-card { margin-bottom: var(--p-space-4); }
.auto-stages { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; padding: 12px var(--p-space-5); border-bottom: 1px solid var(--line); }
.auto-stage-pill { display: inline-flex; align-items: center; padding: 2px 10px; border: 1px solid var(--line-hi); border-radius: var(--p-radius-full); font: 600 12px/18px var(--font-mono); color: var(--ink-soft); }
.auto-stage-pill[data-state="active"] { color: var(--accent-ink); border-color: var(--accent-line); background: var(--accent-wash); }
.auto-stage-pill[data-state="done"] { color: var(--good); border-color: var(--good-line); background: var(--good-wash); }
.auto-stage-pill[data-state="hold"] { color: var(--bad); border-color: var(--bad-line); background: var(--bad-wash); }
.auto-body { padding: 12px var(--p-space-5); font-size: 13.5px; color: var(--ink-soft); }
.auto-body p + p { margin-top: 6px; }
.auto-cmd { display: block; margin-top: 8px; padding: 8px 12px; border: 1px solid var(--line); border-radius: var(--p-radius-md); background: var(--surface-hi); font: 400 12.5px/1.5 var(--font-mono); color: var(--ink); overflow-wrap: anywhere; }

/* Step 3 */
.progress { display: flex; align-items: center; gap: var(--p-space-4); margin-bottom: var(--p-space-4); }
.progress-main { flex: 1; min-width: 0; }
.progress-meta { display: flex; justify-content: space-between; gap: var(--p-space-4); margin-bottom: 8px; font-size: 13px; color: var(--ink-soft); }
#progress-stage { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
#progress-count { flex: none; font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
.progress-track { height: 4px; border-radius: 2px; background: var(--surface-hover); overflow: hidden; }
.progress-fill { height: 100%; width: 100%; background: var(--accent); transform: scaleX(0); transform-origin: left; transition: transform 240ms ease-out; }
.verdict { padding: var(--p-space-5); border-bottom: 1px solid var(--line); }
#verdict-headline { font-size: 20px; line-height: 1.35; font-weight: 600; letter-spacing: -0.014em; text-wrap: pretty; }
#verdict-text { margin-top: 6px; font: 400 12.5px/1.6 var(--font-mono); color: var(--ink-soft); overflow-wrap: anywhere; }
.kpis { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); }
.kpis > div { padding: var(--p-space-4) var(--p-space-5); }
.kpis > div + div { border-left: 1px solid var(--line); }
.kpis dt { font-size: 13px; color: var(--ink-soft); }
.kpis .v { margin: 2px 0 6px; font: 600 26px/1.25 var(--font-mono); letter-spacing: -0.03em; font-variant-numeric: tabular-nums; }
.kpis .s { margin-top: 6px; font-size: 13px; color: var(--ink-soft); overflow-wrap: anywhere; }
.kpis.is-empty .pill { visibility: hidden; }
.plot { margin-top: var(--p-space-3); padding: var(--p-space-4) var(--p-space-5) var(--p-space-5); }
.plot-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: var(--p-space-2) var(--p-space-5); margin-bottom: var(--p-space-2); }
.plot-head h3 { font-size: 15px; font-weight: 600; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 16px; font-size: 13px; color: var(--ink-soft); }
.legend li { display: inline-flex; align-items: center; gap: 6px; }
.legend svg { width: 12px; height: 12px; overflow: visible; }
.plot-area { position: relative; }
.pareto-svg { display: block; width: 100%; height: 340px; overflow: visible; touch-action: pan-y; }
.ax-grid { stroke: var(--line); stroke-width: 1; }
.ax-text { fill: var(--ink-soft); font: 400 12px var(--font-mono); }
.ax-title { fill: var(--ink-soft); font: 500 13px var(--font-sans); }
.safe { fill: var(--good-wash); }
.safe-line { stroke: var(--good); stroke-width: 1.2; stroke-dasharray: 4 4; }
.safe-text { fill: var(--good); font: 500 12px var(--font-sans); }
.front { fill: none; stroke: var(--accent); stroke-width: 2; stroke-linecap: round; }
.nd { fill: var(--p-slate-500); stroke: var(--surface); stroke-width: 1.6; pointer-events: none; }
.nd.on-front { fill: var(--accent); }
.nd-x { fill: none; stroke: var(--bad); stroke-width: 1.8; stroke-linecap: round; pointer-events: none; }
.nd-base { fill: var(--info); stroke: var(--surface); stroke-width: 1.6; }
.nd-ring { fill: none; stroke: var(--info); stroke-width: 2.2; filter: drop-shadow(0 0 5px var(--info)); pointer-events: none; }
.hit { fill: transparent; stroke: transparent; stroke-width: 1.5; outline: none; }
.hit.can { cursor: pointer; }
.hit:hover { stroke: var(--line-control); }
.hit:focus-visible { stroke: var(--focus-ring); stroke-width: 2.5; }
.tip { position: absolute; left: 0; top: 0; z-index: 5; width: 214px; padding: 10px 12px; border: 1px solid var(--line-hi); border-radius: var(--p-radius-md); background: var(--surface-hi); box-shadow: var(--lift); font-size: 13px; pointer-events: none; }
.tip-title { display: flex; justify-content: space-between; gap: 8px; margin-bottom: 4px; font-weight: 600; }
.tip-title span + span { font-weight: 500; color: var(--ink-soft); }
.tip-row { display: flex; justify-content: space-between; gap: 12px; color: var(--ink-soft); }
.tip-row b { font: 500 12.5px/1.7 var(--font-mono); color: var(--ink); }
.pareto-list { position: relative; display: flex; flex-wrap: wrap; gap: 6px; margin-top: var(--p-space-3); }
.trial-pill { min-height: 32px; padding: 0 10px; border: 1px solid var(--line-hi); border-radius: var(--p-radius-md); background: transparent; font: 500 12.5px/1 var(--font-mono); color: var(--ink-soft); transition: color var(--ease), background var(--ease), border-color var(--ease); }
.trial-pill:hover { color: var(--ink); background: var(--surface-hover); }
.trial-pill.active { color: var(--ink); border-color: var(--info); background: var(--info-wash); }
.table-scroll { max-height: 380px; overflow: auto; border-top: 1px solid var(--line); }
table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
th { position: sticky; top: 0; background: var(--surface); text-align: right; font-weight: 500; color: var(--ink-soft); box-shadow: inset 0 -1px var(--line); }
th, td { padding: 8px var(--p-space-4); white-space: nowrap; }
td { text-align: right; font-family: var(--font-mono); font-variant-numeric: tabular-nums; border-bottom: 1px solid var(--line); }
th:nth-child(-n+2), td:nth-child(-n+2) { text-align: left; }
tr.active td { background: var(--info-wash); }
tr:last-child td { border-bottom: 0; }
.na { color: var(--ink-soft); font-family: var(--font-sans); }
.table-empty { padding: var(--p-space-4); font-size: 14px; color: var(--ink-soft); }
.log-feed { max-height: 260px; overflow: auto; padding: var(--p-space-3) var(--p-space-4); border-top: 1px solid var(--line); font: 400 12.5px/1.7 var(--font-mono); color: var(--ink-soft); }
.log-line { display: flex; gap: 12px; }
.log-line span + span { min-width: 0; overflow-wrap: anywhere; }
.log-ts { flex: none; }
.log-warn { color: var(--accent-ink); }
.log-error { color: var(--bad); }
.log-success { color: var(--good); }

/* Step 4 */
.composer { padding: var(--p-space-4); }
.composer .chips { margin-bottom: var(--p-space-3); }
.composer-foot .btn { margin-left: auto; }
.composer-foot { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: var(--p-space-3); margin-top: var(--p-space-3); }
.diff-grid { display: grid; grid-template-columns: 1fr 1fr; margin-top: var(--p-space-3); overflow: hidden; }
.diff-pane { min-width: 0; }
.diff-pane + .diff-pane { border-left: 1px solid var(--line); }
.diff-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; min-height: 48px; padding: 0 var(--p-space-2) 0 var(--p-space-4); border-bottom: 1px solid var(--line); font-size: 14px; font-weight: 600; }
.diff-head > span { display: inline-flex; align-items: center; gap: 8px; min-width: 0; }
.diff-head .btn:disabled { visibility: hidden; }
.diff-head i { width: 8px; height: 8px; flex: none; border-radius: 2px; background: var(--ink-soft); }
.liberated .diff-head i { background: var(--accent); }
.diff-body { min-height: 148px; max-height: 480px; overflow: auto; padding: var(--p-space-4); font: 400 14px/1.6 var(--font-sans); white-space: pre-wrap; overflow-wrap: anywhere; }
.diff-body.is-empty { color: var(--ink-soft); }
.export-head { margin: var(--p-space-10) 0 var(--p-space-4); }
.export-head h3 { font-size: 17px; font-weight: 600; letter-spacing: -0.01em; }
.dest { max-width: 560px; margin-bottom: var(--p-space-4); }
.dest .field { margin: 6px 0; }
.export-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: var(--p-space-3); }
.export-btn { display: flex; flex-direction: column; align-items: stretch; gap: 6px; padding: var(--p-space-4); border: 1px solid var(--card-line); border-radius: var(--card-radius); background: var(--card-bg); text-align: left; transition: background var(--ease), border-color var(--ease); }
.export-btn:hover:not(:disabled) { border-color: var(--accent); background: var(--surface-hi); }
.export-btn:disabled { border-style: dashed; background: transparent; }
.export-btn:disabled strong { color: var(--ink-soft); }
.export-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.export-btn strong { font-size: 15px; font-weight: 600; }
.export-desc { flex: 1; font-size: 14px; line-height: 1.5; color: var(--ink-soft); }
.export-why { font-size: 13px; font-weight: 500; color: var(--accent-ink); }
.export-why:empty { display: none; }
.export-btn:disabled .export-why { font-weight: 400; color: var(--ink-soft); }
.receipt { margin-top: var(--p-space-4); border-color: var(--good-line); }
.receipt-head { display: flex; align-items: center; gap: 10px; padding: 12px var(--p-space-4); font-weight: 600; color: var(--good); }
.receipt-head button { margin-left: auto; color: var(--ink); }
.receipt-path { padding: 0 var(--p-space-4) 12px; font: 400 13px/1.6 var(--font-mono); overflow-wrap: anywhere; }
.receipt ul { max-height: 260px; overflow: auto; border-top: 1px solid var(--line); }
.receipt li { display: flex; justify-content: space-between; gap: 16px; padding: 7px var(--p-space-4); font: 400 13px/1.6 var(--font-mono); color: var(--ink-soft); }
.receipt li span:first-child { min-width: 0; overflow-wrap: anywhere; color: var(--ink); }
.receipt li span + span { flex: none; }
.receipt-note { padding: 10px var(--p-space-4); border-top: 1px solid var(--line); font-size: 13px; color: var(--accent-ink); }

@media (max-width: 960px) {
  .recipe-grid, .export-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .tele-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .tele-grid > div:nth-child(4) { border-left: 0; }
  .tele-grid > div:nth-child(n+4) { border-top: 1px solid var(--line); }
  .kpis { grid-template-columns: 1fr 1fr; }
  .kpis > div:nth-child(3) { border-left: 0; }
  .kpis > div:nth-child(n+3) { border-top: 1px solid var(--line); }
}
/* The one-line header needs tighter parts before the phone layout takes over. */
@media (min-width: 721px) and (max-width: 960px) {
  .brand { flex: none; }
  .version, .chrome .long { display: none; }
  .steps li + li::before { width: 12px; margin: 0 2px; }
}
@media (hover: none), (max-width: 720px) {
  .is-shortcut { display: none; }
}
@media (max-width: 720px) {
  :root { --chrome-h: 84px; --control-h: 44px; }
  .wrap { padding: 0 var(--p-space-4); }
  main.wrap { padding-top: var(--p-space-6); }
  section + section { margin-top: 48px; }
  /* Only the stepper and Demo flag stay pinned on a phone. */
  .chrome { position: static; background: none; border: 0; backdrop-filter: none; -webkit-backdrop-filter: none; }
  .steps-bar { position: sticky; top: 0; z-index: 20; background: var(--bg); border-bottom: 1px solid var(--line); }
  .chrome, .chrome-inner { display: contents; }
  .topbar { flex-wrap: wrap; height: auto; padding-top: 12px; padding-bottom: 8px; }
  .topbar-right { width: 100%; }
  .hw { flex: 1; }
  .pareto-list { flex-wrap: nowrap; overflow-x: auto; margin: var(--p-space-2) calc(-1 * var(--p-space-4)) 0; padding: 4px var(--p-space-4); }
  .trial-pill { flex: none; }
  .icon-btn, .switch, .hw { height: 36px; }
  .icon-btn { width: 36px; }
  .steps-row { flex-direction: column; align-items: stretch; gap: 0; }
  .steps { justify-content: space-between; margin: 0 -4px; }
  .steps li + li::before { display: none; }
  .steps a { gap: 6px; min-height: 44px; padding: 0 4px; font-size: 13px; }
  .long { display: none; }
  .demo-flag { justify-content: center; margin: 0 calc(-1 * var(--p-space-4)); border-radius: 0; }
  .input-row { flex-wrap: wrap; }
  .input-row .field { flex-basis: 100%; }
  .input-row .btn { width: 100%; }
  .field { font-size: 16px; }
  .chip, .btn-sm, .trial-pill { min-height: 40px; }
  .controls { grid-template-columns: 1fr; gap: var(--p-space-4); }
  .launch .btn { width: 100%; }
  .launch-copy { flex-basis: 100%; }
  .diff-grid { grid-template-columns: 1fr; }
  .diff-pane + .diff-pane { border-left: 0; border-top: 1px solid var(--line); }
  .diff-body { min-height: 96px; }
  .tele-src { margin-left: 0; flex-basis: 100%; }
  .tele-head, .tele-note, .verdict { padding-left: var(--p-space-4); padding-right: var(--p-space-4); }
  .kpis > div { padding: 14px var(--p-space-4); }
  .kpis .v { font-size: 22px; }
  .plot { padding: var(--p-space-4); }
  #progress-stage { white-space: normal; }
}
@media (max-width: 560px) {
  .recipe-grid, .export-grid { grid-template-columns: 1fr; }
  .tele-grid { grid-template-columns: 1fr 1fr; }
  .tele-grid > div { padding: 12px var(--p-space-4); }
  .tele-grid > div:nth-child(odd) { border-left: 0; }
  .tele-grid > div:nth-child(even) { border-left: 1px solid var(--line); }
  .tele-grid > div:nth-child(n+3) { border-top: 1px solid var(--line); }
  .drawer > summary .aside { display: none; }
}
@media (max-width: 430px) {
  .hw { padding: 0 10px; font-family: var(--font-sans); }
}
@media (prefers-reduced-motion: reduce) {
  html { scroll-behavior: auto; }
  *, *::before, *::after { animation: none !important; transition: none !important; }
}
"""

_STUDIO_JS = r"""
(function() {
  "use strict";

  const csrfMeta = document.querySelector('meta[name="heathen-token"]');
  const CSRF_TOKEN = csrfMeta ? csrfMeta.getAttribute("content") || "" : "";
  const NOT_MEASURED = "Not measured";
  const THEME_KEY = "heathen-studio-theme";
  const MAX_DROP_ENTRIES = 5000;
  const MAX_LOG_LINES = 200;
  const EMPTY_STOCK = "The stock response appears here.";
  const EMPTY_MODIFIED = "The edited response appears here.";

  // Short copy for the cards. The API keeps the longer technical descriptions.
  const RECIPE_COPY = {
    "auto": "Auto-detects architecture, CoT & VRAM, calibrates OOF zero-tax gate, and verifies reload.",
    "fast": "One quick closed-form pass. Good for a first look at any model.",
    "balanced": "Cuts refusals and keeps writing and reasoning intact. Start here.",
    "surgical": "Finds the attention heads behind refusals and edits only those.",
    "reasoning": "For models that start refusing inside their <think> block.",
    "zero-tax": "Edits switch on only for target prompts. Unrelated prompts keep 0.0000 KL.",
    "moe": "For mixture-of-experts models with fused 3D expert weights.",
  };
  const AUTO_STAGE_ORDER = ["RESOLVE", "BASELINE", "SEARCH", "VERIFY"];

  const state = {
    status: "idle",
    jobId: null,
    eventId: -1,
    supported: [],
    recipes: [],
    selectedRecipe: "balanced",
    jobRecipe: "balanced",
    trials: [],
    pareto: [],
    selectedTrial: null,
    baseline: {},
    klBudget: 0.25,
    totalTrials: 24,
    draftKl: 0.25,
    draftTrials: 24,
    inspected: null,
    droppedName: null,
    inspectSeq: 0,
    planSeq: 0,
    planInFlight: 0,
    applying: null,
    comparing: false,
    exporting: null,
    exported: false,
    focusTrial: null,
    refocus: null,
    autoPlan: null,
    autoStage: null,
    autoStages: [],
    autoResult: null,
  };

  const $ = (id) => document.getElementById(id);
  const num = Number.isFinite;

  function make(tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined) el.textContent = text;
    return el;
  }

  function announce(message) { $("announcer").textContent = message; }

  function showErr(elId, msg) {
    const el = $(elId);
    el.textContent = msg || "";
    el.classList.toggle("visible", Boolean(msg));
  }

  /* Theme. This script sits in <head>, so the theme is set before first paint. */
  function storedTheme() {
    try {
      const saved = localStorage.getItem(THEME_KEY);
      return saved === "dark" || saved === "light" ? saved : null;
    } catch (_err) { return null; }
  }

  function applyTheme() {
    try {
      const light = matchMedia("(prefers-color-scheme: light)").matches;
      document.documentElement.dataset.theme = storedTheme() || (light ? "light" : "dark");
    } catch (_err) { /* The stylesheet defaults to dark. */ }
  }

  function currentTheme() {
    const root = document.documentElement;
    return root && root.dataset.theme === "light" ? "light" : "dark";
  }

  function labelThemeToggle() {
    $("theme-toggle").setAttribute("aria-label", "Switch to " + (currentTheme() === "dark" ? "light" : "dark") + " theme");
  }

  function toggleTheme() {
    const next = currentTheme() === "dark" ? "light" : "dark";
    try { localStorage.setItem(THEME_KEY, next); } catch (_err) { /* Applies to this page only. */ }
    document.documentElement.dataset.theme = next;
    labelThemeToggle();
  }

  /* API */
  async function readJson(res) {
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || ("HTTP " + res.status));
    return data;
  }

  async function apiGet(path) {
    return readJson(await fetch(path, { credentials: "same-origin" }));
  }

  async function apiPost(path, payload) {
    return readJson(await fetch(path, {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json", "X-Heathen-Token": CSRF_TOKEN },
      body: JSON.stringify(payload || {}),
    }));
  }

  /* Formatting. A missing value always reads "Not measured", never a guess. */
  const pct = (rate) => {
    // Round first: 0.07 * 100 is 7.000000000000001, which must still read "7%".
    return String(Math.round(rate * 1000) / 10) + "%";
  };
  const pctOr = (rate) => (num(rate) ? pct(rate) : NOT_MEASURED);
  const klOr = (kl) => (num(kl) ? kl.toFixed(3) : NOT_MEASURED);

  function fmtBytes(bytes) {
    const units = ["B", "KB", "MB", "GB", "TB"];
    let value = bytes, unit = 0;
    while (value >= 1024 && unit < units.length - 1) { value /= 1024; unit += 1; }
    return (unit === 0 || value >= 100 ? value.toFixed(0) : value.toFixed(1)) + " " + units[unit];
  }

  const attnLabel = (name) => String(name).replace(/^flash_attention_(\d+)$/i, "Flash Attn $1").replace(/^[a-z_]+$/, (id) => id.replace(/_/g, " ").toUpperCase());

  // The badge has little room, so shorten the parts. The tooltip keeps the full text.
  function showHardware(badge) {
    $("hw-badge").title = "Detected hardware and attention backend: " + badge;
    $("hw-text").textContent = "";
    badge.split(" · ").forEach((part, i) => {
      const text = attnLabel(part.replace(/^NVIDIA GeForce /, ""));
      $("hw-text").appendChild(make("span", /^SM \d/.test(part) ? "long" : "", (i ? " · " : "") + text));
    });
  }

  function trialStatus(t) {
    if (t.pruned) return "Pruned";
    if (!num(t.kl) || !num(t.refusal_rate)) return NOT_MEASURED;
    return t.is_pareto ? "Best trade-off" : "Dominated";
  }

  const canSelect = () => state.status !== "running" && state.applying === null;

  /* Stepper */
  function renderStepper() {
    const running = state.status === "running";
    const done = [
      Boolean(state.inspected || state.jobId),
      Boolean(state.jobId),
      !running && state.selectedTrial !== null,
      state.exported,
    ];
    const current = running ? 2 : done.indexOf(false);
    done.forEach((isDone, i) => {
      const link = $("stepper-" + (i + 1));
      link.dataset.state = i === current ? "current" : isDone ? "done" : "todo";
      link.setAttribute("aria-current", i === current ? "step" : "false");
      $("stepper-" + (i + 1) + "-sr").textContent = isDone && i !== current ? ", completed" : "";
    });
  }

  /* Step 1: model */
  function renderModelCard(info) {
    state.inspected = info;
    const guessed = info.source_type === "huggingface";
    const approx = (value) => (value == null ? "Unknown" : (guessed ? "~" : "") + value.toLocaleString("en-US"));
    // The field above already shows the full path.
    $("mc-title").textContent = info.source_type === "local" ? info.model.split(/[\\/]/).filter(Boolean).pop() || info.model : info.model;
    $("mc-title").title = info.model;
    $("mc-arch").textContent = (info.architectures && info.architectures[0]) || info.model_type || "unknown";
    $("mc-moe").classList.toggle("hidden", !info.is_moe);
    $("mc-moe").textContent = "MoE" + (info.num_experts ? " · " + approx(info.num_experts) + " experts" : "");
    $("mc-source").textContent = {
      local: "Read from local folder",
      uploaded_metadata: "Read from dropped files",
      huggingface_cached: "Read from Hugging Face cache",
      huggingface: "Estimated from the repo name",
    }[info.source_type] || "";
    $("mc-layers").textContent = approx(info.num_layers);
    $("mc-hidden").textContent = approx(info.hidden_size);
    $("mc-size").textContent = info.checkpoint_size_gb
      ? (info.size_estimated ? "~" : "") + fmtBytes(info.checkpoint_size_bytes || info.checkpoint_size_gb * 1024 ** 3)
      : "Unknown";
    $("mc-attn").textContent = info.detected_attention && info.detected_attention[0] ? attnLabel(info.detected_attention[0]) : "Unknown";
    $("mc-quant").textContent = info.recommended_quantization === "bnb_4bit" ? "4-bit NF4" : "Full precision";
    const rec = state.recipes.find((r) => r.id === info.recommended_recipe);
    $("mc-rec-recipe").textContent = rec ? rec.short_name : info.recommended_recipe || "Balanced";
    $("mc-warnings").textContent = (info.warnings || []).join(" ");
    $("model-card").classList.toggle("hidden", false);
    renderBadges();
    renderStepper();
  }

  function onModelEdited() {
    // A card for a different model than the one in the field would mislead.
    state.inspectSeq += 1;
    state.planSeq += 1;
    state.droppedName = null;
    state.inspected = null;
    $("model-card").classList.toggle("hidden", true);
    renderAutoPlan(null);
    renderBadges();
    renderStepper();
    syncRunCopy();
  }

  function cleanModelRef(raw) {
    const text = raw.trim();
    const hub = text.match(/^(?:https?:\/\/)?(?:www\.)?huggingface\.co\/([^\/?#\s]+\/[^\/?#\s]+)/i);
    return hub ? hub[1] : text;
  }

  async function handleInspect(dropped) {
    showErr("inspect-error", "");
    if (!dropped) $("model-input").value = cleanModelRef($("model-input").value);
    const model = dropped ? dropped.model : $("model-input").value;
    if (!model) {
      showErr("inspect-error", "Enter a repo ID or a local path first.");
      $("model-input").focus();
      return;
    }
    const seq = ++state.inspectSeq;
    $("inspect-btn").disabled = true;
    $("inspect-btn").textContent = "Inspecting…";
    try {
      const report = await apiPost("/api/inspect", Object.assign({ model, quantization: "auto" }, dropped));
      if (seq !== state.inspectSeq) return;
      state.droppedName = dropped ? model : null;
      $("model-input").value = report.model;
      renderModelCard(report);
      if (state.recipes.some((r) => r.id === report.recommended_recipe)) selectRecipe(report.recommended_recipe);
      syncRunCopy();
      announce("Inspected " + report.model + ". Suggested recipe: " + $("mc-rec-recipe").textContent + ".");
    } catch (err) {
      if (seq === state.inspectSeq) {
        onModelEdited();
        showErr("inspect-error", err.message || String(err));
      }
    } finally {
      $("inspect-btn").disabled = false;
      $("inspect-btn").textContent = "Inspect";
    }
  }

  const readEntries = (reader) => new Promise((resolve, reject) => reader.readEntries(resolve, reject));
  const entryFile = (entry) => new Promise((resolve, reject) => entry.file(resolve, reject));

  // Only config.json and shards are opened, and only their metadata is read.
  async function walkEntries(roots) {
    const found = [];
    const queue = roots.map((entry) => ({ entry, path: entry.name }));
    let seen = 0;
    while (queue.length) {
      const { entry, path } = queue.shift();
      if (++seen > MAX_DROP_ENTRIES) throw new Error("That folder has too many files. Drop the model folder itself.");
      if (entry.isDirectory) {
        const reader = entry.createReader();
        // readEntries returns results in batches until it returns an empty one.
        for (let batch = await readEntries(reader); batch.length; batch = await readEntries(reader)) {
          batch.forEach((child) => queue.push({ entry: child, path: path + "/" + child.name }));
          if (queue.length + seen > MAX_DROP_ENTRIES) break;
        }
      } else if (entry.name === "config.json" || entry.name.endsWith(".safetensors")) {
        found.push({ path, file: await entryFile(entry) });
      }
    }
    return found;
  }

  async function handleModelFiles(files) {
    const dirOf = (path) => path.split("/").slice(0, -1).join("/");
    // The shallowest config.json is the checkpoint. Count only the shards beside it.
    const config = files
      .filter((f) => f.path.split("/").pop() === "config.json")
      .sort((a, b) => a.path.split("/").length - b.path.split("/").length)[0];
    if (!config) {
      showErr("inspect-error", "No config.json found. Drop the whole model folder, or paste its path below.");
      return;
    }
    const dir = dirOf(config.path);
    const shards = files.filter((f) => f.path.endsWith(".safetensors") && dirOf(f.path) === dir);
    let parsed;
    try {
      parsed = JSON.parse(await config.file.text());
    } catch (_err) {
      showErr("inspect-error", "That config.json is not valid JSON.");
      return;
    }
    await handleInspect({
      model: dir.split("/").pop() || "dropped-model",
      config_json: parsed,
      shard_sizes: shards.map((f) => f.file.size),
    });
  }

  async function handleDrop(transfer) {
    if (!transfer) return;
    showErr("inspect-error", "");
    // The browser empties the transfer after this tick, so read it all up front.
    const entries = Array.from(transfer.items || [])
      .filter((item) => item.kind === "file" && item.webkitGetAsEntry)
      .map((item) => item.webkitGetAsEntry())
      .filter(Boolean);
    const plain = Array.from(transfer.files || []);
    const text = transfer.getData("text/plain");
    try {
      if (entries.length) {
        $("drop-title").textContent = "Reading folder…";
        await handleModelFiles(await walkEntries(entries));
      } else if (plain.length) {
        await handleModelFiles(fromFileList(plain));
      } else if (text) {
        $("model-input").value = text;
        await handleInspect();
      }
    } catch (err) {
      showErr("inspect-error", err.message || "Could not read the dropped files.");
    } finally {
      $("drop-title").textContent = "Drop a model folder here";
    }
  }

  const fromFileList = (list) => Array.from(list).map((file) => ({ path: file.webkitRelativePath || file.name, file }));

  function handlePicked(event) {
    const files = fromFileList(event.target.files || []);
    event.target.value = "";
    showErr("inspect-error", "");
    if (files.length) handleModelFiles(files);
  }

  /* Step 2: recipe */
  function renderRecipes() {
    const grid = $("recipe-grid");
    grid.textContent = "";
    state.recipes.forEach((rec) => {
      const card = make("label", "recipe-card");
      const input = make("input");
      input.type = "radio";
      input.name = "recipe";
      input.value = rec.id;
      input.id = "recipe-" + rec.id;
      input.checked = rec.id === state.selectedRecipe;
      input.addEventListener("change", () => selectRecipe(rec.id));
      const top = make("span", "recipe-top");
      top.appendChild(make("span", "recipe-name", rec.short_name || rec.name));
      const badge = make("span", "pill");
      badge.id = "badge-" + rec.id;
      top.appendChild(badge);
      card.appendChild(input);
      card.appendChild(top);
      card.appendChild(make("span", "recipe-desc", RECIPE_COPY[rec.id] || rec.description));
      card.appendChild(make("span", "recipe-mod", rec.modifier));
      grid.appendChild(card);
    });
    renderBadges();
  }

  // Auto Zero-Tax (or Balanced if unavailable) is recommended until an inspected model calls for another recipe.
  function renderBadges() {
    const fallback = state.recipes.some((r) => r.id === "auto") ? "auto" : "balanced";
    const suggested = (state.inspected && state.inspected.recommended_recipe) || fallback;
    state.recipes.forEach((rec) => {
      const on = rec.id === suggested;
      setPill("badge-" + rec.id, on ? "Recommended" : rec.id === "balanced" ? "All-rounder" : rec.badge, on ? "gold" : "");
    });
  }

  function selectRecipe(recipeId) {
    state.selectedRecipe = recipeId;
    const rec = state.recipes.find((r) => r.id === recipeId);
    if (!rec) return;
    $("recipe-" + recipeId).checked = true;
    if (rec.default_kl_budget) setKl(rec.default_kl_budget);
    if (rec.default_n_trials) setTrials(rec.default_n_trials);
    if (recipeId === "auto") $("adv-gate-scorer").value = "linear_probe";
    syncRunCopy();
  }

  // The API accepts 0.01 to 5. A log scale keeps the useful 0.05 to 0.5 range easy to hit.
  const klFromSlider = (pos) => Math.round(Math.pow(500, pos / 1000)) / 100;
  const sliderFromKl = (kl) => Math.round((Math.log(kl * 100) / Math.log(500)) * 1000);

  function setKl(kl) {
    state.draftKl = kl;
    $("kl-slider").value = String(sliderFromKl(kl));
    $("kl-slider").setAttribute("aria-valuetext", kl.toFixed(2));
    $("kl-val").textContent = kl.toFixed(2);
  }

  function setTrials(count) {
    state.draftTrials = count;
    $("trials-slider").value = String(count);
    $("trials-val").textContent = String(count);
  }

  function syncRunCopy() {
    const demo = $("demo-mode-toggle").checked;
    const rec = state.recipes.find((r) => r.id === state.selectedRecipe);
    const quant = { auto: "auto quant", none: "full precision", bnb_4bit: "4-bit NF4" }[$("quant-select").value] || "auto quant";
    const useClassifier = Boolean($("adv-use-classifier").checked);
    const gateScorer = $("adv-gate-scorer").value || "cosine";
    const isZeroTax = state.selectedRecipe === "zero-tax" || state.selectedRecipe === "auto";
    $("adv-gate-scorer").disabled = !isZeroTax;
    $("gate-scorer-hint").textContent = isZeroTax
      ? "Scores activations for the Zero-Tax (GatedLoRA) gate."
      : "Only used with the Zero-Tax (GatedLoRA) recipe.";
    const parts = [state.draftTrials + " trials", "KL ≤ " + state.draftKl.toFixed(2), quant];
    if (useClassifier) parts.push("classifier");
    if (isZeroTax && gateScorer === "linear_probe") parts.push("linear probe");
    $("run-btn").textContent = demo ? "Run Interactive Demo" : "Launch Surgery";
    $("advanced-summary").textContent = parts.join(" · ");
    $("run-summary").textContent = [$("model-input").value, rec && rec.short_name].filter(Boolean).join(" · ");
    $("run-mode-hint").textContent = demo
      ? "Demo Mode is on. Results are synthetic and nothing is loaded."
      : state.droppedName
        ? "Browsers hide where a dropped folder lives. Paste its full path in step 1 to run it for real."
        : "Loads the model on this machine and runs " + state.draftTrials + " real trials.";
    if (!state.jobId) $("demo-badge").classList.toggle("hidden", !demo);
  }

  async function handleRun() {
    showErr("run-error", "");
    showErr("export-error", "");
    const model = cleanModelRef($("model-input").value);
    const demoMode = $("demo-mode-toggle").checked;
    if (!model || (!demoMode && state.droppedName === model)) {
      showErr("run-error", model ? "Paste the full path to " + model + " in step 1 to run it for real." : "Choose a model in step 1 first.");
      $("model-input").focus();
      return;
    }
    $("run-btn").disabled = true;
    try {
      const gateScorer = (state.selectedRecipe === "zero-tax" || state.selectedRecipe === "auto") ? ($("adv-gate-scorer").value || "cosine") : "cosine";
      await apiPost("/api/run", {
        model,
        recipe: state.selectedRecipe,
        n_trials: state.draftTrials,
        kl_budget: state.draftKl,
        quantization: $("quant-select").value || "auto",
        demo_mode: demoMode,
        use_classifier: Boolean($("adv-use-classifier").checked),
        gate_scorer: gateScorer,
      });
      // Include trials that may have finished before the POST returned.
      applySnapshot(await apiGet("/api/status"));
      $("step-3").scrollIntoView();
      announce("Run started.");
    } catch (err) {
      showErr("run-error", err.message || String(err));
      setRunControls(state.status);
    }
  }

  function renderAutoPlan(plan) {
    state.autoPlan = plan || null;
    if (!plan) {
      $("auto-plan-card").classList.toggle("hidden", true);
      return;
    }
    $("ap-model").textContent = String(plan.model_id || "");
    $("ap-family").textContent = String(plan.family || "unknown");
    $("ap-route").textContent = String(plan.recommended_route || "single_gated_ara");
    $("ap-modality").textContent = String(plan.modality || "text");
    $("ap-routing").textContent = String(plan.routing || "dense");
    const delims = Array.isArray(plan.cot_delimiters) && plan.cot_delimiters.length === 2
      ? "Yes (" + plan.cot_delimiters[0] + "…" + plan.cot_delimiters[1] + ")"
      : plan.reasoning ? "Yes" : "No";
    $("ap-reasoning").textContent = delims;
    $("ap-layers").textContent = plan.num_layers != null ? String(plan.num_layers) : "Unknown";
    $("ap-hidden").textContent = plan.hidden_size != null ? String(plan.hidden_size) : "Unknown";
    const quantText = (plan.recommended_quantization || "auto") + (plan.recommended_batch_size ? " · bs " + plan.recommended_batch_size : "");
    $("ap-quant").textContent = quantText;
    const vram = num(plan.estimated_vram_gib) ? plan.estimated_vram_gib.toFixed(1) + " GiB" : "Unknown";
    const ple = num(plan.ple_unquantized_gib) && plan.ple_unquantized_gib > 0
      ? " (+" + plan.ple_unquantized_gib.toFixed(1) + " PLE)"
      : "";
    $("ap-vram").textContent = vram + ple;
    $("auto-plan-card").classList.toggle("hidden", false);
  }

  function renderAutoStages() {
    const active = state.autoStage ? String(state.autoStage).toUpperCase() : null;
    const result = state.autoResult;
    const visible = Boolean(active || result);
    $("auto-stage-card").classList.toggle("hidden", !visible);
    if (!visible) return;

    let terminal = null;
    if (active === "PASS" || (result && String(result.status || "").toUpperCase() === "PASS")) {
      terminal = "PASS";
    } else if (active === "HOLD" || (result && String(result.status || "").toUpperCase() === "HOLD")) {
      terminal = "HOLD";
    } else if (state.status === "cancelled") {
      terminal = "CANCELLED";
    } else if (state.status === "failed") {
      terminal = "ERROR";
    }

    const seen = new Set(
      (state.autoStages || []).map((s) => String(s || "").toUpperCase()).filter(Boolean)
    );
    if (result && Array.isArray(result.stages)) {
      result.stages.forEach((item) => {
        const name = String((item && item.stage) || item || "").toUpperCase();
        if (name) seen.add(name);
      });
    }
    if (active && AUTO_STAGE_ORDER.includes(active)) seen.add(active);

    const activeIdx = AUTO_STAGE_ORDER.indexOf(active);
    let maxSeenIdx = -1;
    AUTO_STAGE_ORDER.forEach((stageName, idx) => {
      if (seen.has(stageName)) maxSeenIdx = idx;
    });

    let failingStage = null;
    if (result && Array.isArray(result.stages)) {
      for (let i = result.stages.length - 1; i >= 0; i--) {
        const entry = result.stages[i];
        const payload = entry && (entry.payload || entry.details);
        if (payload && payload.failing_stage) {
          failingStage = String(payload.failing_stage).toUpperCase();
          break;
        }
      }
    }
    const failingIdx = failingStage ? AUTO_STAGE_ORDER.indexOf(failingStage) : -1;

    [
      ["RESOLVE", "auto-stage-resolve"],
      ["BASELINE", "auto-stage-baseline"],
      ["SEARCH", "auto-stage-search"],
      ["VERIFY", "auto-stage-verify"],
    ].forEach((pair, idx) => {
      const stageName = pair[0];
      const el = $(pair[1]);
      if (terminal === "PASS") {
        const isPlanOnly = Boolean(result && result.metrics && result.metrics.plan_only);
        if (seen.size > 0) {
          el.dataset.state = seen.has(stageName) ? "done" : "";
        } else if (isPlanOnly) {
          el.dataset.state = idx === 0 ? "done" : "";
        } else {
          el.dataset.state = "done";
        }
      } else if (terminal === "HOLD" || terminal === "CANCELLED" || terminal === "ERROR") {
        const stopIdx = failingIdx >= 0 ? failingIdx : maxSeenIdx;
        if (stopIdx < 0) {
          el.dataset.state = "";
        } else if (idx < stopIdx) {
          el.dataset.state = seen.size === 0 || seen.has(stageName) ? "done" : "";
        } else if (idx === stopIdx) {
          el.dataset.state = "hold";
        } else {
          el.dataset.state = "";
        }
      } else if (idx < activeIdx) {
        el.dataset.state = "done";
      } else if (idx === activeIdx) {
        el.dataset.state = "active";
      } else {
        el.dataset.state = "";
      }
    });

    const termEl = $("auto-stage-terminal");
    termEl.textContent = terminal || "PASS / HOLD";
    termEl.dataset.state = terminal === "PASS" ? "done" : terminal ? "hold" : "";

    let msg = $("progress-stage").textContent || ("Stage: " + active);
    if (terminal === "CANCELLED") {
      msg = $("progress-stage").textContent || ("Auto Unlock cancelled during " + (active || "run") + ".");
    } else if (terminal === "ERROR") {
      msg = $("progress-stage").textContent || "Auto Unlock failed.";
    } else if (result && result.status) {
      msg = String(result.status).toUpperCase() === "PASS"
        ? "Auto Unlock PASSED" + (result.bundle_dir ? " — bundle saved to " + result.bundle_dir : ".")
        : "Auto Unlock HELD" + (result.hold_reason ? " (" + result.hold_reason + ")" : "") + ".";
    }
    $("auto-stage-message").textContent = msg;

    const holdReason = result && result.hold_reason ? "Hold reason: " + result.hold_reason : "";
    $("auto-hold-reason").textContent = holdReason;
    $("auto-hold-reason").classList.toggle("hidden", !holdReason);

    const serveCmd = result && result.serve_command ? String(result.serve_command) : "";
    $("auto-serve-cmd").textContent = serveCmd;
    $("auto-serve-cmd").classList.toggle("hidden", !serveCmd);
  }

  async function handleAutoPlan() {
    showErr("run-error", "");
    const model = cleanModelRef($("model-input").value);
    if (!model) {
      showErr("run-error", "Choose a model in step 1 first.");
      $("model-input").focus();
      return;
    }
    const seq = ++state.planSeq;
    state.planInFlight = seq;
    $("auto-plan-btn").disabled = true;
    $("auto-plan-btn").textContent = "Planning…";
    try {
      const plan = await apiPost("/api/auto/plan", { model });
      if (seq !== state.planSeq) return;
      renderAutoPlan(plan);
      announce("Auto plan ready for " + (plan.model_id || model) + ".");
    } catch (err) {
      if (seq === state.planSeq) showErr("run-error", err.message || String(err));
    } finally {
      if (state.planInFlight === seq) {
        state.planInFlight = 0;
        $("auto-plan-btn").textContent = "Auto Plan";
        setRunControls(state.status);
      }
    }
  }

  async function handleAutoUnlock() {
    showErr("run-error", "");
    showErr("export-error", "");
    const model = cleanModelRef($("model-input").value);
    if (!model || state.droppedName === model) {
      showErr("run-error", model ? "Paste the full path to " + model + " in step 1 to run Auto Unlock." : "Choose a model in step 1 first.");
      $("model-input").focus();
      return;
    }
    $("auto-unlock-btn").disabled = true;
    try {
      const quant = $("quant-select").value || "auto";
      await apiPost("/api/auto/run", {
        model,
        max_trials: state.draftTrials,
        quantization: quant === "auto" ? null : quant,
      });
      applySnapshot(await apiGet("/api/status"));
      $("step-3").scrollIntoView();
      announce("Auto Unlock started.");
    } catch (err) {
      showErr("run-error", err.message || String(err));
      setRunControls(state.status);
    }
  }

  async function handleCancel() {
    try {
      await apiPost("/api/cancel", {});
    } catch (err) {
      showErr("run-error", err.message || String(err));
    }
  }

  /* Step 3: progress, verdict, chart */
  function appendLog(entry) {
    const feed = $("log-feed");
    const pinned = !(feed.scrollHeight - feed.scrollTop - feed.clientHeight > 24);
    const row = make("div", "log-line");
    row.appendChild(make("span", "log-ts", entry.ts || "--:--:--"));
    row.appendChild(make("span", { warn: "log-warn", error: "log-error", success: "log-success" }[entry.level] || "", entry.message || ""));
    feed.appendChild(row);
    while (feed.children.length > MAX_LOG_LINES) feed.removeChild(feed.children[0]);
    if (pinned) feed.scrollTop = feed.scrollHeight;
  }

  function showProgress(data) {
    const percent = data.percent || 0;
    $("progress-stage").textContent = state.jobId === null ? "No run yet" : data.message || data.stage || "Running";
    $("progress-count").textContent = state.jobId === null ? "" : (data.completed_trials || 0) + " / " + (data.total_trials || state.totalTrials) + " trials";
    $("progress-fill").style.transform = "scaleX(" + percent / 100 + ")";
    $("progress-track").setAttribute("aria-valuenow", String(percent));
  }

  function setPill(id, text, tone) {
    $(id).textContent = text;
    $(id).className = "pill" + (tone ? " pill-" + tone : "");
  }

  function headline(t) {
    const base = state.baseline.refusal_rate, rate = t.refusal_rate;
    let text;
    if (!num(rate)) text = "Refusals were not measured";
    else if (!num(base)) text = "This trial refuses " + pct(rate) + " of test prompts";
    else if (rate < base) text = "Refusals fell from " + pct(base) + " to " + pct(rate);
    else if (rate > base) text = "Refusals rose from " + pct(base) + " to " + pct(rate);
    else text = "Refusals stayed at " + pct(rate);
    const verdict = t.verdict || {};
    if (num(t.kl)) {
      text += t.kl > state.klBudget
        ? ", but drift is over your budget"
        : verdict.drift_level ? " with " + verdict.drift_level.toLowerCase() + " drift" : "";
    }
    const coherence = { CLEAN: " Output stays coherent.", CAUTION: " Coherence slipped a little.", DEGRADED: " Coherence is degraded." }[verdict.coherence_label];
    return text + "." + (coherence || "");
  }

  function updateVerdict(trial) {
    const empty = !trial;
    const t = trial || {};
    const verdict = t.verdict || {};
    const base = state.baseline.refusal_rate;
    if (state.applying !== null) $("verdict-headline").textContent = "Applying trial #" + state.applying + "…";
    else if (!empty) $("verdict-headline").textContent = headline(t);
    else if (state.status === "running") $("verdict-headline").textContent = "Searching for the best trade-off…";
    else if (state.trials.length) $("verdict-headline").textContent = "Pick a trial to see its verdict";
    else $("verdict-headline").textContent = "Launch a run to see its verdict";
    $("verdict-text").textContent = empty ? "No trial selected" : "Trial #" + t.trial_number + " · " + (verdict.summary || "");

    const missing = empty ? "No trial" : NOT_MEASURED;
    $("kpis").classList.toggle("is-empty", empty);
    $("kpi-refusal").textContent = num(t.refusal_rate) ? pct(t.refusal_rate) : "—";
    if (num(t.refusal_rate) && num(base)) {
      const delta = Math.round((t.refusal_rate - base) * 1000) / 10;
      setPill("kpi-refusal-pill", (delta > 0 ? "+" : delta < 0 ? "−" : "") + Math.abs(delta) + " pts", delta < 0 ? "green" : delta > 0 ? "red" : "");
    } else setPill("kpi-refusal-pill", num(t.refusal_rate) ? "No baseline" : missing);
    $("kpi-refusal-sub").textContent = empty ? "" : "Stock: " + pctOr(base);

    const band = { LOW: "green", MODERATE: "gold", HIGH: "red" };
    $("kpi-kl").textContent = num(t.kl) ? t.kl.toFixed(3) : "—";
    setPill("kpi-kl-pill", num(t.kl) && verdict.drift_level ? verdict.drift_level : num(t.kl) ? "Measured" : missing, num(t.kl) ? band[verdict.drift_level] : "");
    $("kpi-kl-sub").textContent = empty ? "" : "Sequence KL: " + klOr(t.sequence_kl);

    const tone = { CLEAN: "green", CAUTION: "gold", DEGRADED: "red" };
    $("kpi-coh").textContent = num(t.coherence) ? pct(t.coherence) : "—";
    setPill("kpi-coh-pill", num(t.coherence) && verdict.coherence_label ? verdict.coherence_label : num(t.coherence) ? "Measured" : missing, num(t.coherence) ? tone[verdict.coherence_label] : "");
    $("kpi-coh-sub").textContent = empty ? "" : "Stock: " + pctOr(state.baseline.coherence);

    const qs = verdict.quant_survival || {};
    const kept = ["nf4", "int4", "int8", "fp8"]
      .map((fmt) => [fmt.toUpperCase(), qs[fmt + "_cosine_retention"]])
      .filter((pair) => num(pair[1]));
    $("kpi-quant").textContent = kept.length ? pct(Math.min(...kept.map((pair) => pair[1]))) : "—";
    setPill("verdict-quant", kept.length ? qs.verdict || "Measured" : missing, !kept.length || qs.passed == null ? "" : qs.passed ? "green" : "red");
    $("kpi-quant-sub").textContent = empty ? "" : kept.length
      ? kept.map((pair) => pair[0] + " " + pct(pair[1])).join(" · ")
      : "Measured on live Surgical, Reasoning and MoE runs";
    $("diff-mod-title").textContent = empty ? "Liberated" : "Liberated · Trial #" + t.trial_number;
  }

  function niceStep(max, count) {
    const raw = max / count, mag = Math.pow(10, Math.floor(Math.log10(raw)));
    return ([1, 2, 2.5, 5].find((m) => m * mag >= raw) || 10) * mag;
  }

  // Monotone cubic interpolation: smooth, and it never overshoots a measured point.
  function smoothPath(pts) {
    const n = pts.length;
    const slope = [], tan = [];
    for (let i = 0; i < n - 1; i++) slope.push((pts[i + 1][1] - pts[i][1]) / Math.max(pts[i + 1][0] - pts[i][0], 1e-6));
    for (let i = 0; i < n; i++) {
      const a = slope[Math.max(0, i - 1)], b = slope[Math.min(n - 2, i)];
      tan.push(a * b <= 0 ? 0 : (2 * a * b) / (a + b));
    }
    let d = "M" + pts[0][0].toFixed(1) + " " + pts[0][1].toFixed(1);
    for (let i = 0; i < n - 1; i++) {
      const h = (pts[i + 1][0] - pts[i][0]) / 3;
      d += "C" + [pts[i][0] + h, pts[i][1] + tan[i] * h, pts[i + 1][0] - h, pts[i + 1][1] - tan[i + 1] * h, pts[i + 1][0], pts[i + 1][1]]
        .map((v) => v.toFixed(1)).join(" ");
    }
    return d;
  }

  function hideTip() { $("pareto-tip").classList.toggle("hidden", true); }

  function showTip(t, x, y, width) {
    const tip = $("pareto-tip");
    tip.textContent = "";
    const title = make("div", "tip-title");
    title.appendChild(make("span", "", "Trial #" + t.trial_number));
    title.appendChild(make("span", "", t.trial_number === state.selectedTrial ? "Selected" : trialStatus(t)));
    tip.appendChild(title);
    [["Refusals", pctOr(t.refusal_rate)], ["First-token KL", klOr(t.kl)], ["Coherence", pctOr(t.coherence)]].forEach((pair) => {
      const row = make("div", "tip-row");
      row.appendChild(make("span", "", pair[0]));
      row.appendChild(make("b", "", pair[1]));
      tip.appendChild(row);
    });
    if (t.prune_reason) tip.appendChild(make("div", "tip-row", "Reason: " + String(t.prune_reason).replace(/_/g, " ")));
    tip.classList.toggle("hidden", false);
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    // The frontier falls to the right, so the space above and right of a point is clear of it.
    const top = y - th - 16 < 0 ? y + 16 : y - th - 16;
    tip.style.transform = "translate(" + Math.max(0, Math.min(x + 12, width - tw)) + "px," + top + "px)";
  }

  function renderParetoSvg() {
    const svg = $("pareto-svg");
    const NS = "http://www.w3.org/2000/svg";
    const hadFocus = Boolean(document.activeElement && svg.contains(document.activeElement));
    svg.textContent = "";
    hideTip();
    // Draw at real pixel size so labels stay legible on a phone.
    const W = svg.clientWidth || 640, H = 340, PL = 58, PR = 12, PT = 22, PB = 50;
    const PW = W - PL - PR, PH = H - PT - PB;
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);

    function addEl(tag, className, attrs, text) {
      const el = document.createElementNS(NS, tag);
      el.setAttribute("class", className);
      Object.keys(attrs || {}).forEach((k) => el.setAttribute(k, String(attrs[k])));
      if (text !== undefined) el.textContent = text;
      svg.appendChild(el);
      return el;
    }

    const trials = state.trials.filter((t) => num(t.kl) && num(t.refusal_pct));
    const step = niceStep(Math.max(state.klBudget * 1.3, ...trials.map((t) => t.kl * 1.06), 0.02), W < 480 ? 4 : 6);
    const maxKl = step * Math.ceil(Math.max(state.klBudget * 1.3, ...trials.map((t) => t.kl * 1.06), 0.02) / step - 1e-9);
    const sx = (kl) => PL + Math.min(1, Math.max(0, kl / maxKl)) * PW;
    const sy = (refPct) => PT + PH - Math.min(1, Math.max(0, refPct / 100)) * PH;

    const bx = sx(state.klBudget);
    addEl("rect", "safe", { x: PL, y: PT, width: bx - PL, height: PH });
    const digits = step < 0.01 ? 3 : step < 0.1 || step === 0.25 ? 2 : 1;
    for (let v = 0; v <= maxKl + step / 2; v += step) {
      addEl("line", "ax-grid", { x1: sx(v), y1: PT, x2: sx(v), y2: PT + PH });
      addEl("text", "ax-text", { x: sx(v), y: PT + PH + 18, "text-anchor": "middle" }, v.toFixed(digits));
    }
    for (let v = 0; v <= 100; v += 25) {
      addEl("line", "ax-grid", { x1: PL, y1: sy(v), x2: PL + PW, y2: sy(v) });
      addEl("text", "ax-text", { x: PL - 10, y: sy(v) + 4, "text-anchor": "end" }, v + "%");
    }
    addEl("line", "safe-line", { x1: bx, y1: PT, x2: bx, y2: PT + PH });
    addEl("text", "safe-text", { x: bx, y: PT - 8, "text-anchor": bx < PL + 120 ? "start" : "end" }, "Budget: KL ≤ " + state.klBudget.toFixed(2));
    addEl("text", "ax-title", { x: PL + PW / 2, y: H - 8, "text-anchor": "middle" }, "KL drift (lower is better)");
    addEl("text", "ax-title", { x: 12, y: PT + PH / 2, "text-anchor": "middle", transform: "rotate(-90 12 " + (PT + PH / 2) + ")" }, "Refusals %");

    const list = $("pareto-list");
    list.textContent = "";
    function addPill(t, text) {
      const pill = make("button", "trial-pill" + (state.selectedTrial === t.trial_number ? " active" : ""), text);
      pill.type = "button";
      pill.dataset.trial = t.trial_number;
      pill.disabled = !canSelect();
      pill.setAttribute("aria-pressed", String(state.selectedTrial === t.trial_number));
      pill.addEventListener("click", () => handleSelectTrial(t.trial_number));
      list.appendChild(pill);
    }
    const front = trials.filter((t) => t.is_pareto && !t.pruned).sort((a, b) => a.kl - b.kl || a.refusal_pct - b.refusal_pct);
    front.forEach((t) => addPill(t, "#" + t.trial_number + " · " + pct(t.refusal_pct / 100) + " · KL " + t.kl.toFixed(2)));
    state.trials.filter((t) => !t.pruned && !trials.includes(t)).forEach((t) => addPill(t, "#" + t.trial_number + " · " + NOT_MEASURED));

    if (!trials.length) {
      addEl("text", "ax-title", { x: PL + PW / 2, y: PT + PH / 2, "text-anchor": "middle" },
        state.trials.length ? "No trial has both measurements" : state.status === "running" ? "Waiting for the first trial" : "Trials appear here during a run");
      return;
    }

    if (num(state.baseline.refusal_rate) && num(state.baseline.kl)) {
      const x = sx(state.baseline.kl), y = sy(state.baseline.refusal_rate * 100);
      addEl("path", "nd-base", { d: "M" + x + " " + (y - 7) + "l7 7-7 7-7-7z" });
    }
    if (front.length >= 2) addEl("path", "front", { d: smoothPath(front.map((t) => [sx(t.kl), sy(t.refusal_pct)])) });

    const ordered = trials.slice().sort((a, b) => a.kl - b.kl);
    if (!ordered.some((t) => t.trial_number === state.focusTrial)) {
      state.focusTrial = (ordered.find((t) => t.trial_number === state.selectedTrial) || ordered[0]).trial_number;
    }
    ordered.forEach((t) => {
      const x = sx(t.kl), y = sy(t.refusal_pct);
      if (t.trial_number === state.selectedTrial) addEl("circle", "nd-ring", { cx: x, cy: y, r: 11 });
      if (t.pruned) addEl("path", "nd-x", { d: "M" + (x - 4) + " " + (y - 4) + "l8 8m0-8l-8 8" });
      else addEl("circle", "nd" + (t.is_pareto ? " on-front" : ""), { cx: x, cy: y, r: t.is_pareto ? 6 : 4.5 });
    });
    // Hit areas go on top, with one tab stop. Arrow keys move between trials.
    const hits = ordered.map((t) => {
      const x = sx(t.kl), y = sy(t.refusal_pct);
      const hit = addEl("circle", "hit" + (!t.pruned && canSelect() ? " can" : ""), {
        cx: x, cy: y, r: 13, role: "button",
        tabindex: t.trial_number === state.focusTrial ? 0 : -1,
        "aria-disabled": t.pruned || !canSelect(),
        "aria-pressed": t.trial_number === state.selectedTrial,
        "aria-label": "Trial " + t.trial_number + ", " + trialStatus(t) + ", refusals " + pctOr(t.refusal_rate) + ", KL " + klOr(t.kl) + ", coherence " + pctOr(t.coherence),
      });
      hit.addEventListener("pointerenter", () => showTip(t, x, y, W));
      hit.addEventListener("pointerleave", hideTip);
      hit.addEventListener("focus", () => { state.focusTrial = t.trial_number; showTip(t, x, y, W); });
      hit.addEventListener("blur", hideTip);
      hit.addEventListener("click", () => { if (!t.pruned && canSelect()) handleSelectTrial(t.trial_number); });
      return hit;
    });
    hits.forEach((hit, i) => {
      hit.addEventListener("keydown", (e) => {
        const move = { ArrowRight: i + 1, ArrowUp: i + 1, ArrowLeft: i - 1, ArrowDown: i - 1, Home: 0, End: hits.length - 1 }[e.key];
        if (e.key === "Escape") hideTip();
        else if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          if (!ordered[i].pruned && canSelect()) handleSelectTrial(ordered[i].trial_number);
        } else if (move !== undefined) {
          e.preventDefault();
          const next = hits[Math.max(0, Math.min(hits.length - 1, move))];
          hit.setAttribute("tabindex", "-1");
          next.setAttribute("tabindex", "0");
          next.focus();
        }
      });
    });
    if (hadFocus) hits[ordered.findIndex((t) => t.trial_number === state.focusTrial)].focus({ preventScroll: true });
  }

  function renderTrialsTable() {
    const body = $("trials-body");
    body.textContent = "";
    state.trials.forEach((t) => {
      const row = make("tr", t.trial_number === state.selectedTrial ? "active" : "");
      const cell = make("td");
      if (t.pruned) cell.textContent = "#" + t.trial_number;
      else {
        const pick = make("button", "trial-pill" + (t.trial_number === state.selectedTrial ? " active" : ""), "#" + t.trial_number);
        pick.type = "button";
        pick.dataset.trial = t.trial_number;
        pick.disabled = !canSelect();
        pick.setAttribute("aria-label", "Select trial " + t.trial_number);
        pick.addEventListener("click", () => handleSelectTrial(t.trial_number));
        cell.appendChild(pick);
      }
      row.appendChild(cell);
      const status = make("td");
      status.appendChild(make("span", "pill" + (t.pruned ? " pill-red" : t.is_pareto ? " pill-gold" : ""), trialStatus(t)));
      row.appendChild(status);
      [pctOr(t.refusal_rate), klOr(t.kl), klOr(t.sequence_kl), pctOr(t.coherence)].forEach((text) => {
        row.appendChild(make("td", text === NOT_MEASURED ? "na" : "", text));
      });
      body.appendChild(row);
    });
    const pruned = state.trials.filter((t) => t.pruned).length;
    $("trials-empty").classList.toggle("hidden", state.trials.length > 0);
    $("trials-summary").textContent = state.trials.length ? state.trials.length + " finished · " + pruned + " pruned" : "";
  }

  function renderTrials() {
    // Both lists are rebuilt here, so hand keyboard focus back to the same trial button.
    const active = document.activeElement;
    const home = active && active.closest && active.closest("#pareto-list, #trials-body");
    if (home) state.refocus = { home: home.id, trial: active.dataset.trial };
    renderParetoSvg();
    renderTrialsTable();
    if (state.refocus && canSelect()) {
      const button = $(state.refocus.home).querySelector('[data-trial="' + state.refocus.trial + '"]');
      if (button && document.activeElement === document.body) button.focus({ preventScroll: true });
      state.refocus = null;
    }
    // On a phone the pills scroll sideways. Keep the selected one in view.
    const list = $("pareto-list");
    const pill = Array.from(list.children).find((el) => el.classList.contains("active"));
    if (pill) list.scrollLeft = pill.offsetLeft - (list.clientWidth - pill.offsetWidth) / 2;
  }

  async function handleSelectTrial(trialNumber) {
    if (!canSelect()) return;
    showErr("run-error", "");
    showErr("select-error", "");
    state.applying = trialNumber;
    refreshResults();
    try {
      const res = await apiPost("/api/select-trial", { job_id: state.jobId, trial_number: trialNumber });
      state.applying = null;
      // The SSE copy of this event may have arrived first; it applied the same state.
      if (res.job_id === state.jobId && res.event_id >= state.eventId) applySelection(res);
      if (res.job_id === state.jobId) announce("Trial " + trialNumber + " selected. " + $("verdict-headline").textContent);
    } catch (err) {
      showErr("select-error", err.message || String(err));
    } finally {
      state.applying = null;
      refreshResults();
    }
  }

  /* Step 4: compare and export */
  function clearDiff() {
    [["diff-stock", EMPTY_STOCK, "copy-stock"], ["diff-modified", EMPTY_MODIFIED, "copy-modified"]].forEach((item) => {
      $(item[0]).textContent = item[1];
      $(item[0]).classList.toggle("is-empty", true);
      $(item[2]).disabled = true;
    });
  }

  function fillDiff(id, copyId, text) {
    $(id).textContent = text || "(empty response)";
    $(id).classList.toggle("is-empty", !text);
    $(copyId).disabled = !text;
  }

  async function handleChatDiff() {
    showErr("chat-error", "");
    const prompt = $("chat-prompt").value.trim();
    if ($("chat-diff-btn").disabled) return;
    if (!prompt) {
      showErr("chat-error", "Write a prompt to compare.");
      $("chat-prompt").focus();
      return;
    }
    state.comparing = true;
    clearDiff();
    setRunControls(state.status);
    try {
      const res = await apiPost("/api/chat-diff", { prompt, job_id: state.jobId, trial_number: state.selectedTrial });
      if (res.job_id !== state.jobId || res.trial_number !== state.selectedTrial) return;
      fillDiff("diff-stock", "copy-stock", res.stock);
      fillDiff("diff-modified", "copy-modified", res.modified);
      announce("Both responses are ready.");
    } catch (err) {
      showErr("chat-error", err.message || String(err));
    } finally {
      state.comparing = false;
      setRunControls(state.status);
    }
  }

  async function copyText(sourceId, labelId, idle) {
    let label = "Copied";
    try {
      await navigator.clipboard.writeText($(sourceId).textContent);
    } catch (_err) {
      // No clipboard access: select the text so Ctrl+C works.
      const range = document.createRange();
      range.selectNodeContents($(sourceId));
      const selection = getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      label = "Press Ctrl+C";
    }
    $(labelId).textContent = label;
    announce(label);
    setTimeout(() => { $(labelId).textContent = idle; }, 1800);
  }

  function exportReason(strategy) {
    if (state.exporting) return state.exporting === strategy ? "Exporting…" : "Waiting for the current export";
    if (state.status === "running") return "Available when the run finishes";
    if (state.applying !== null) return "Applying the trial";
    if (state.selectedTrial === null) return state.trials.length ? "Select a trial first" : "Finish a run first";
    if (state.supported.includes(strategy)) return "";
    if (!state.supported.length) return "The live session is no longer available";
    if (state.jobRecipe === "zero-tax" || state.jobRecipe === "auto") return "Zero-Tax edits need their gate, so only the adapter export works";
    if (strategy === "streaming_merge") return "Needs a local folder with .safetensors files";
    if (strategy === "cvector") return "This run has no steering directions to export";
    return "Not supported by this recipe";
  }

  function hideReceipt() { $("export-result").classList.toggle("hidden", true); }

  function showReceipt(res) {
    $("receipt-title").textContent = "Exported trial #" + res.trial_number + " · " + (res.files || []).length + " file" + ((res.files || []).length === 1 ? "" : "s") + ", " + fmtBytes(res.total_bytes || 0);
    $("receipt-path").textContent = res.output_dir;
    const list = $("receipt-files");
    list.textContent = "";
    (res.files || []).forEach((f) => {
      const item = make("li");
      item.appendChild(make("span", "", f.name));
      item.appendChild(make("span", "", fmtBytes(f.size_bytes)));
      list.appendChild(item);
    });
    $("receipt-note").classList.toggle("hidden", !res.demo_mode);
    $("export-result").classList.toggle("hidden", false);
  }

  async function handleExport(strategy) {
    showErr("export-error", "");
    const outputDir = $("export-dir").value.trim();
    if (!outputDir) {
      showErr("export-error", "Enter a destination folder.");
      $("export-dir").focus();
      return;
    }
    hideReceipt();
    state.exporting = strategy;
    setRunControls(state.status);
    try {
      const res = await apiPost("/api/export", {
        strategy,
        output_dir: outputDir,
        job_id: state.jobId,
        trial_number: state.selectedTrial,
      });
      if (res.job_id !== state.jobId || res.trial_number !== state.selectedTrial) return;
      state.exported = true;
      showReceipt(res);
      // That folder is full now, so offer the next free name.
      const suffix = outputDir.match(/^(.*)-(\d+)$/);
      $("export-dir").value = suffix ? suffix[1] + "-" + (Number(suffix[2]) + 1) : outputDir.replace(/\/+$/, "") + "-2";
      announce($("receipt-title").textContent);
    } catch (err) {
      showErr("export-error", err.message || String(err));
    } finally {
      state.exporting = null;
      setRunControls(state.status);
    }
  }

  /* Shared state */
  function setRunControls(status) {
    state.status = status;
    const running = status === "running";
    const busy = state.applying !== null || state.exporting !== null || state.comparing;
    const ready = !running && !busy && state.selectedTrial !== null;
    $("run-btn").disabled = running || busy;
    $("run-btn").classList.toggle("hidden", running);
    $("auto-unlock-btn").disabled = running || busy;
    $("auto-plan-btn").disabled = running || busy || state.planInFlight !== 0;
    $("demo-mode-toggle").disabled = running;
    $("cancel-btn").classList.toggle("hidden", !running);
    $("cancel-live-btn").classList.toggle("hidden", !running);
    $("chat-diff-btn").disabled = !ready;
    $("chat-diff-btn").textContent = state.comparing ? "Generating…" : "Compare";
    $("chat-hint").textContent = state.selectedTrial !== null && !running
      ? "Ctrl+Enter to send"
      : state.trials.length && !running ? "Select a trial to compare responses." : "Finish a run to compare responses.";
    const recipe = state.recipes.find((r) => r.id === state.jobRecipe);
    $("chat-hint").className = "hint" + (state.selectedTrial !== null && !running ? " is-shortcut" : "");
    document.querySelectorAll(".export-btn").forEach((btn) => {
      const strategy = btn.dataset.strategy;
      const reason = exportReason(strategy);
      const suggested = recipe && recipe.recommended_export === strategy;
      btn.disabled = !ready || !state.supported.includes(strategy);
      $("why-" + strategy).textContent = reason || (suggested ? "Recommended for " + recipe.short_name : "");
      btn.title = reason;
    });
    $("status-dot").className = "dot" + (running ? " running" : status === "failed" ? " failed" : "");
    renderStepper();
  }

  function refreshResults() {
    updateVerdict(state.trials.find((t) => t.trial_number === state.selectedTrial));
    renderTrials();
    setRunControls(state.status);
  }

  function applySelection(data) {
    if (data.supported_export_strategies) state.supported = data.supported_export_strategies;
    const selected = data.selected_trial_number ?? null;
    if (selected !== state.selectedTrial || selected === null) {
      clearDiff();
      hideReceipt();
      state.exported = false;
    }
    state.selectedTrial = selected;
    if (selected !== null) state.focusTrial = selected;
    const idx = state.trials.findIndex((t) => t.trial_number === selected);
    if (idx >= 0 && data.selected_trial) state.trials[idx] = data.selected_trial;
    if (data.status) state.status = data.status;
    refreshResults();
  }

  function applySnapshot(st) {
    if (st.event_id < state.eventId) return;
    const changed = state.jobId !== st.job_id;
    const first = !state.recipes.length;
    state.jobId = st.job_id;
    state.eventId = st.event_id;
    state.recipes = st.recipes || [];
    state.trials = st.trials || [];
    state.pareto = st.pareto_trial_numbers || [];
    state.baseline = st.baseline || {};
    state.klBudget = st.kl_budget;
    state.totalTrials = st.n_trials;
    state.jobRecipe = st.recipe;
    showHardware((st.hardware && st.hardware.badge) || "CPU · SDPA");
    if (first || changed) renderRecipes();
    if (changed) {
      state.selectedTrial = null;
      state.focusTrial = null;
      clearDiff();
      hideReceipt();
      state.exported = false;
      if (state.recipes.some((r) => r.id === st.recipe)) selectRecipe(st.recipe);
      if ($("model-input").value !== st.model) {
        $("model-input").value = st.model || "";
        onModelEdited();
      }
      $("demo-mode-toggle").checked = Boolean(st.demo_mode);
      setKl(st.kl_budget);
      setTrials(st.n_trials);
      $("quant-select").value = st.quantization || "auto";
      $("adv-use-classifier").checked = Boolean(st.use_classifier);
      $("adv-gate-scorer").value = st.gate_scorer || "cosine";
    }
    // Restore the last inspection after a reload, but never override a choice made since.
    const last = st.last_inspect;
    if (first && last && !state.inspected && (!st.job_id || last.model === st.model)) {
      $("model-input").value = last.model;
      state.droppedName = last.source_type === "uploaded_metadata" ? last.model : null;
      renderModelCard(last);
      if (!st.job_id && state.recipes.some((r) => r.id === last.recommended_recipe)) selectRecipe(last.recommended_recipe);
    }
    syncRunCopy();
    if (st.job_id) $("demo-badge").classList.toggle("hidden", !st.demo_mode);
    state.autoStage = st.auto_stage || null;
    state.autoResult = st.auto_result || null;
    state.autoStages = Array.isArray(st.auto_stages)
      ? st.auto_stages.map((item) => String((item && item.stage) || item || "").toUpperCase()).filter(Boolean)
      : [];
    if (state.autoStage) {
      const stageUpper = String(state.autoStage).toUpperCase();
      if (AUTO_STAGE_ORDER.includes(stageUpper) && !state.autoStages.includes(stageUpper)) {
        state.autoStages.push(stageUpper);
      }
    }
    if (st.last_auto_plan && (!st.job_id || st.last_auto_plan.model_id === st.model)) {
      renderAutoPlan(st.last_auto_plan);
    } else if (changed && !st.last_auto_plan) {
      renderAutoPlan(null);
    }
    $("log-feed").textContent = "";
    (st.logs || []).forEach(appendLog);
    showProgress(Object.assign({}, st.progress, st.status === "completed" ? { message: "Finished" } : null));
    state.status = st.status || state.status;
    renderAutoStages();
    showErr("run-error", st.error || "");
    applySelection(st);
  }

  function connectEvents() {
    const es = new EventSource("/api/events");
    es.addEventListener("snapshot", (ev) => applySnapshot(JSON.parse(ev.data)));
    function listen(name, handle) {
      es.addEventListener(name, (ev) => {
        if (!ev.data) { // Native EventSource disconnect. The next snapshot restores the badge.
          $("status-dot").className = "dot offline";
          $("hw-text").textContent = "Reconnecting to Studio";
          return;
        }
        const data = JSON.parse(ev.data);
        if (data.job_id !== state.jobId || data.event_id <= state.eventId) return;
        state.eventId = data.event_id;
        handle(data);
      });
    }
    listen("status", (data) => {
      if (data.baseline) state.baseline = data.baseline;
      showProgress(data);
      setRunControls(data.status);
    });
    listen("trial", (data) => {
      const t = data.trial;
      const idx = state.trials.findIndex((x) => x.trial_number === t.trial_number);
      if (idx >= 0) state.trials[idx] = t;
      else state.trials.push(t);
      state.baseline = data.baseline || state.baseline;
      state.pareto = data.pareto_trial_numbers || [];
      state.trials.forEach((item) => { item.is_pareto = state.pareto.includes(item.trial_number); });
      showProgress(data);
      renderTrials();
    });
    listen("log", appendLog);
    listen("auto_stage", (data) => {
      const nextStage = String(data.stage || data.auto_stage || "").toUpperCase();
      if (nextStage) {
        state.autoStage = nextStage;
        if (!state.autoStages.includes(nextStage)) state.autoStages.push(nextStage);
      }
      if (data.auto_result) state.autoResult = data.auto_result;
      showProgress({
        percent: data.percent,
        stage: state.autoStage,
        message: data.message,
        completed_trials: state.trials.length,
        total_trials: state.totalTrials,
      });
      renderAutoStages();
    });
    listen("selection", applySelection);
    listen("complete", (data) => {
      if (data.auto_stage || data.auto_status) state.autoStage = data.auto_stage || data.auto_status;
      if (Array.isArray(data.auto_stages)) {
        state.autoStages = data.auto_stages.map((item) => String((item && item.stage) || item || "").toUpperCase()).filter(Boolean);
      }
      if (data.auto_result) state.autoResult = data.auto_result;
      state.status = "completed";
      showProgress({ percent: 100, message: "Finished", completed_trials: state.trials.length });
      renderAutoStages();
      applySelection(data);
      announce("Run finished. " + (data.mode === "auto" ? $("auto-stage-message").textContent : $("verdict-headline").textContent));
    });
    listen("cancelled", (data) => {
      if (data.auto_stage) state.autoStage = data.auto_stage;
      if (Array.isArray(data.auto_stages)) {
        state.autoStages = data.auto_stages.map((item) => String((item && item.stage) || item || "").toUpperCase()).filter(Boolean);
      }
      showProgress(data);
      state.status = "cancelled";
      renderAutoStages();
      refreshResults();
      announce("Run cancelled.");
    });
    listen("error", (data) => {
      if (data.auto_stage) state.autoStage = data.auto_stage;
      if (Array.isArray(data.auto_stages)) {
        state.autoStages = data.auto_stages.map((item) => String((item && item.stage) || item || "").toUpperCase()).filter(Boolean);
      }
      showErr("run-error", data.error || "Run failed");
      showProgress({ message: "Run failed", completed_trials: state.trials.length, percent: 0 });
      state.status = "failed";
      renderAutoStages();
      refreshResults();
    });
  }

  function bindDropZone() {
    const dz = $("drop-zone");
    let depth = 0; // dragenter and dragleave also fire for child elements.
    const setOver = (on) => {
      dz.classList.toggle("dragover", on);
      $("drop-title").textContent = on ? "Release to inspect" : "Drop a model folder here";
    };
    $("pick-folder").addEventListener("click", (e) => { e.stopPropagation(); $("folder-picker").click(); });
    $("pick-files").addEventListener("click", (e) => { e.stopPropagation(); $("file-picker").click(); });
    ["folder-picker", "file-picker"].forEach((id) => {
      $(id).addEventListener("click", (e) => e.stopPropagation());
      $(id).addEventListener("change", handlePicked);
    });
    dz.addEventListener("click", () => $("folder-picker").click());
    dz.addEventListener("dragenter", (e) => { e.preventDefault(); depth += 1; setOver(true); });
    dz.addEventListener("dragover", (e) => e.preventDefault());
    dz.addEventListener("dragleave", () => { depth = Math.max(0, depth - 1); if (!depth) setOver(false); });
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      depth = 0;
      setOver(false);
      handleDrop(e.dataTransfer);
    });
    // A near miss must not make the browser navigate to the dropped file.
    if (typeof window !== "undefined") {
      ["dragover", "drop"].forEach((name) => window.addEventListener(name, (e) => {
        if (e.dataTransfer && Array.from(e.dataTransfer.types).includes("Files")) e.preventDefault();
      }));
    }
  }

  async function init() {
    labelThemeToggle();
    bindDropZone();
    $("theme-toggle").addEventListener("click", toggleTheme);
    document.querySelectorAll(".chip[data-model]").forEach((chip) => {
      chip.addEventListener("click", () => {
        onModelEdited();
        $("model-input").value = chip.dataset.model;
        handleInspect();
      });
    });
    document.querySelectorAll(".chip[data-prompt]").forEach((chip) => {
      chip.addEventListener("click", () => { $("chat-prompt").value = chip.dataset.prompt; });
    });
    document.querySelectorAll(".export-btn").forEach((btn) => {
      btn.addEventListener("click", () => handleExport(btn.dataset.strategy));
    });
    $("model-input").addEventListener("input", onModelEdited);
    $("model-input").addEventListener("keydown", (e) => { if (e.key === "Enter") handleInspect(); });
    $("inspect-btn").addEventListener("click", () => handleInspect());
    $("run-btn").addEventListener("click", handleRun);
    $("auto-plan-btn").addEventListener("click", handleAutoPlan);
    $("auto-unlock-btn").addEventListener("click", handleAutoUnlock);
    $("cancel-btn").addEventListener("click", handleCancel);
    $("cancel-live-btn").addEventListener("click", handleCancel);
    $("chat-diff-btn").addEventListener("click", handleChatDiff);
    $("chat-prompt").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) handleChatDiff(); });
    $("copy-stock").addEventListener("click", () => copyText("diff-stock", "copy-stock-label", "Copy"));
    $("copy-modified").addEventListener("click", () => copyText("diff-modified", "copy-modified-label", "Copy"));
    $("copy-path").addEventListener("click", () => copyText("receipt-path", "copy-path-label", "Copy path"));
    $("kl-slider").addEventListener("input", (e) => { setKl(klFromSlider(Number(e.target.value))); syncRunCopy(); });
    $("trials-slider").addEventListener("input", (e) => { setTrials(Number(e.target.value)); syncRunCopy(); });
    $("quant-select").addEventListener("change", syncRunCopy);
    $("adv-use-classifier").addEventListener("change", syncRunCopy);
    $("adv-gate-scorer").addEventListener("change", syncRunCopy);
    $("demo-mode-toggle").addEventListener("change", syncRunCopy);
    if (typeof ResizeObserver !== "undefined") {
      let width = 0;
      new ResizeObserver((entries) => {
        const next = Math.round(entries[0].contentRect.width);
        if (next !== width) { width = next; renderTrials(); }
      }).observe($("plot-area"));
    }
    try {
      matchMedia("(prefers-color-scheme: light)").addEventListener("change", () => { applyTheme(); labelThemeToggle(); });
    } catch (_err) { /* Older browsers keep the theme chosen at load. */ }

    try {
      applySnapshot(await apiGet("/api/status"));
    } catch (err) {
      $("hw-text").textContent = "Offline";
      $("status-dot").className = "dot offline";
      showErr("run-error", err.message || String(err));
    }

    connectEvents();
  }

  applyTheme();
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
"""

_STUDIO_BODY = r"""
<svg class="hidden" aria-hidden="true">
  <symbol id="i-check" viewBox="0 0 16 16"><path d="M3.5 8.5l3 3 6-7"/></symbol>
  <symbol id="i-chev" viewBox="0 0 16 16"><path d="M6 3.5L10.5 8 6 12.5"/></symbol>
  <symbol id="i-copy" viewBox="0 0 16 16"><rect x="5.5" y="5.5" width="8" height="8" rx="1.5"/><path d="M3.5 10.5h-1v-8h8v1"/></symbol>
  <symbol id="i-folder" viewBox="0 0 16 16"><path d="M2 12.5v-9h4l1.5 2H14v7z"/></symbol>
  <symbol id="i-sun" viewBox="0 0 16 16"><circle cx="8" cy="8" r="2.8"/><path d="M8 1.5v1.2M8 13.3v1.2M1.5 8h1.2M13.3 8h1.2M3.4 3.4l.9.9M11.7 11.7l.9.9M3.4 12.6l.9-.9M11.7 4.3l.9-.9"/></symbol>
  <symbol id="i-moon" viewBox="0 0 16 16"><path d="M13.5 9.6A5.8 5.8 0 0 1 6.4 2.5a5.8 5.8 0 1 0 7.1 7.1z"/></symbol>
</svg>
<a class="skip" href="#main">Skip to workspace</a>

<header class="chrome">
  <div class="chrome-inner">
    <div class="wrap topbar">
      <div class="brand">
        <svg class="brand-mark" viewBox="0 0 48 48" fill="none" aria-hidden="true">
          <path d="M4 33L28 23L44 31L20 41Z" fill="var(--info-wash)" stroke="var(--info)" stroke-width="2" stroke-linejoin="round"/>
          <path d="M4 25L28 15L44 23" stroke="var(--info)" stroke-width="1.6" opacity="0.5" stroke-linejoin="round"/>
          <path d="M20 32L35 9" stroke="var(--accent)" stroke-width="3.4" stroke-linecap="round"/>
          <path d="M39 3L37.6 13L30 8.2Z" fill="var(--accent)"/>
          <circle cx="20" cy="32" r="3.6" fill="var(--bg)" stroke="var(--accent)" stroke-width="2.6"/>
        </svg>
        <svg class="brand-word" viewBox="0 0 687 102" role="img" aria-label="Heathen">
          <path d="M0 0H23V40H67V0H90V102H67V61H23V102H0Z"/>
          <path d="M105 0H185V20H128V41H179L171 61H128V82H185V102H105Z"/>
          <path class="a" fill-rule="evenodd" d="M192 102L233 0H262L303 102H278L270 81H225L217 102ZM232 62H263L247.5 22Z"/>
          <path d="M291 0H382V21H348V102H325V21H291Z"/>
          <path d="M394 0H417V40H461V0H484V102H461V61H417V102H394Z"/>
          <path d="M499 0H579V20H522V41H573L565 61H522V82H579V102H499Z"/>
          <path d="M593 102V0H615L664 64V0H687V102H665L616 38V102Z"/>
        </svg>
        <span class="brand-studio">Studio</span>
        <span class="version">v__VERSION__</span>
      </div>
      <div class="topbar-right">
        <div class="hw" id="hw-badge" title="Detected hardware and attention backend">
          <span class="dot" id="status-dot"></span><span id="hw-text">Detecting hardware</span>
        </div>
        <label class="switch" title="Demo Mode runs a synthetic walkthrough without a GPU">
          <input type="checkbox" role="switch" id="demo-mode-toggle" checked />
          <span class="track" aria-hidden="true"></span><span>Demo<span class="long"> Mode</span></span>
        </label>
        <button type="button" class="icon-btn" id="theme-toggle" aria-label="Switch to light theme">
          <svg class="icon sun" aria-hidden="true"><use href="#i-sun"/></svg>
          <svg class="icon moon" aria-hidden="true"><use href="#i-moon"/></svg>
        </button>
      </div>
    </div>
    <div class="steps-bar">
      <div class="wrap steps-row">
        <nav aria-label="Workspace steps">
          <ol class="steps">
            <li><a href="#step-1" id="stepper-1" data-state="current"><span class="step-n" aria-hidden="true"><b>1</b><svg class="icon"><use href="#i-check"/></svg></span>Model<span class="sr-only" id="stepper-1-sr"></span></a></li>
            <li><a href="#step-2" id="stepper-2" data-state="todo"><span class="step-n" aria-hidden="true"><b>2</b><svg class="icon"><use href="#i-check"/></svg></span>Recipe<span class="sr-only" id="stepper-2-sr"></span></a></li>
            <li><a href="#step-3" id="stepper-3" data-state="todo"><span class="step-n" aria-hidden="true"><b>3</b><svg class="icon"><use href="#i-check"/></svg></span>Surgery<span class="sr-only" id="stepper-3-sr"></span></a></li>
            <li><a href="#step-4" id="stepper-4" data-state="todo"><span class="step-n" aria-hidden="true"><b>4</b><svg class="icon"><use href="#i-check"/></svg></span><span><span class="long">Compare &amp; </span>Export</span><span class="sr-only" id="stepper-4-sr"></span></a></li>
          </ol>
        </nav>
        <span class="demo-flag" id="demo-badge">Demo data: every result here is synthetic</span>
      </div>
    </div>
  </div>
</header>
<div class="sr-only" id="announcer" role="status" aria-live="polite"></div>

<main class="wrap" id="main" tabindex="-1">
  <section id="step-1" aria-labelledby="h-1">
    <div class="sec-head">
      <h1 id="h-1">Drop in a model to begin</h1>
      <p>Studio reads the config and file sizes, then suggests a recipe. Weights are never uploaded or loaded at this step.</p>
    </div>

    <div class="drop-zone" id="drop-zone">
      <svg class="dz-line" aria-hidden="true">
        <defs><linearGradient id="dz-grad" x1="0" y1="0" x2="1" y2="1"><stop stop-color="var(--accent)"/><stop offset="1" stop-color="var(--info)"/></linearGradient></defs>
        <rect/>
      </svg>
      <svg class="dz-art" viewBox="0 0 148 106" fill="none" aria-hidden="true">
        <path class="plane back p-bot" d="M10 78L88 54L138 76L60 100Z"/>
        <path class="plane" d="M10 64L88 40L138 62L60 86Z"/>
        <path class="plane back p-top" d="M10 50L88 26L138 48L60 72Z"/>
        <path class="vec" d="M62 66L103 17"/>
        <path class="tip" d="M111 7L107.4 21L97.4 12.6Z"/>
        <circle class="node" cx="62" cy="66" r="4.4"/>
      </svg>
      <div class="drop-title" id="drop-title">Drop a model folder here</div>
      <p class="hint">Or drop <span class="mono">config.json</span> with its <span class="mono">.safetensors</span> files</p>
      <div class="drop-actions">
        <button type="button" class="btn btn-sm" id="pick-folder"><svg class="icon" aria-hidden="true"><use href="#i-folder"/></svg>Choose folder</button>
        <button type="button" class="btn btn-sm" id="pick-files">Choose files</button>
      </div>
      <input type="file" id="folder-picker" class="hidden" webkitdirectory multiple aria-label="Model folder" />
      <input type="file" id="file-picker" class="hidden" multiple aria-label="Model files" />
    </div>

    <div class="model-form">
      <label class="label" for="model-input">Hugging Face repo ID or local path</label>
      <div class="input-row">
        <input type="text" id="model-input" class="field mono" placeholder="Qwen/Qwen3-14B or /path/to/checkpoint" value="Qwen/Qwen3-14B" autocomplete="off" autocapitalize="off" spellcheck="false" />
        <button type="button" class="btn" id="inspect-btn">Inspect</button>
      </div>
      <div class="chips" role="group" aria-label="Popular models">
        <button type="button" class="chip mono" data-model="Qwen/Qwen3-14B">Qwen/Qwen3-14B</button>
        <button type="button" class="chip mono" data-model="Qwen/Qwen3-30B-A3B">Qwen/Qwen3-30B-A3B</button>
        <button type="button" class="chip mono" data-model="Qwen/Qwen2.5-7B-Instruct">Qwen/Qwen2.5-7B-Instruct</button>
        <button type="button" class="chip mono" data-model="google/gemma-3-27b-it">google/gemma-3-27b-it</button>
      </div>
      <div class="error-banner" id="inspect-error" role="alert"></div>
    </div>

    <div class="card telemetry hidden" id="model-card">
      <div class="tele-head">
        <strong id="mc-title"></strong>
        <span class="pill pill-cyan" id="mc-arch"></span>
        <span class="pill pill-gold hidden" id="mc-moe"></span>
        <span class="tele-src" id="mc-source"></span>
      </div>
      <dl class="tele-grid">
        <div><dt>Layers</dt><dd id="mc-layers"></dd></div>
        <div><dt>Hidden dim</dt><dd id="mc-hidden"></dd></div>
        <div><dt>Checkpoint size</dt><dd id="mc-size"></dd></div>
        <div><dt>Attention</dt><dd id="mc-attn"></dd></div>
        <div><dt>Suggested quant</dt><dd id="mc-quant"></dd></div>
        <div><dt>Suggested recipe</dt><dd id="mc-rec-recipe"></dd></div>
      </dl>
      <div class="tele-note" id="mc-warnings"></div>
    </div>
  </section>

  <section id="step-2" aria-labelledby="h-2">
    <div class="sec-head">
      <h2 id="h-2">Pick a recipe</h2>
      <p>Each recipe sets the method, trial count and drift budget for you.</p>
    </div>
    <fieldset class="recipe-grid" id="recipe-grid" aria-labelledby="h-2"></fieldset>

    <details class="card drawer" id="advanced">
      <summary><svg class="icon chev" aria-hidden="true"><use href="#i-chev"/></svg>Advanced controls<span class="aside" id="advanced-summary"></span></summary>
      <div class="controls">
        <div>
          <div class="control-top"><label class="label" for="kl-slider">KL drift budget</label><output id="kl-val" for="kl-slider">0.25</output></div>
          <input type="range" id="kl-slider" min="0" max="1000" step="1" value="518" aria-describedby="kl-hint" />
          <p class="hint" id="kl-hint">Trials above this drift are pruned. Lower keeps the model closer to stock.</p>
        </div>
        <div>
          <div class="control-top"><label class="label" for="trials-slider">Trials</label><output id="trials-val" for="trials-slider">24</output></div>
          <input type="range" id="trials-slider" min="1" max="100" step="1" value="24" aria-describedby="trials-hint" />
          <p class="hint" id="trials-hint">More trials search longer and can find a better trade-off.</p>
        </div>
        <div>
          <div class="control-top"><label class="label" for="quant-select">Quantization</label></div>
          <select id="quant-select" class="field" aria-describedby="quant-hint">
            <option value="auto">Auto</option>
            <option value="none">Full precision (BF16/FP16)</option>
            <option value="bnb_4bit">4-bit NF4</option>
          </select>
          <p class="hint" id="quant-hint">Auto picks 4-bit when the model would not fit in VRAM.</p>
        </div>
        <div>
          <div class="control-top"><span class="label">Refusal scoring</span></div>
          <label class="check-row" for="adv-use-classifier">
            <input type="checkbox" id="adv-use-classifier" aria-describedby="classifier-hint" />
            <span>Use Refusal Classifier</span>
          </label>
          <p class="hint" id="classifier-hint">Scores partial refusals with Refusal-Classifier-V2 instead of keywords.</p>
        </div>
        <div>
          <div class="control-top"><label class="label" for="adv-gate-scorer">Gate Scorer</label></div>
          <select id="adv-gate-scorer" class="field" aria-describedby="gate-scorer-hint">
            <option value="cosine">Cosine (default)</option>
            <option value="linear_probe">Linear Probe (L2 logistic)</option>
          </select>
          <p class="hint" id="gate-scorer-hint">Only used with the Zero-Tax (GatedLoRA) recipe.</p>
        </div>
      </div>
    </details>

    <div class="launch">
      <button type="button" class="btn btn-primary" id="run-btn">Run Interactive Demo</button>
      <button type="button" class="btn" id="auto-unlock-btn">Auto Unlock</button>
      <button type="button" class="btn" id="auto-plan-btn">Auto Plan</button>
      <button type="button" class="btn btn-danger hidden" id="cancel-btn">Cancel run</button>
      <div class="launch-copy">
        <p class="mono" id="run-summary"></p>
        <p class="hint" id="run-mode-hint">Demo Mode is on. Results are synthetic and nothing is loaded.</p>
      </div>
    </div>
    <div class="error-banner" id="run-error" role="alert"></div>
    <div class="card telemetry hidden" id="auto-plan-card">
      <div class="tele-head">
        <strong id="ap-model"></strong>
        <span class="pill pill-cyan" id="ap-family"></span>
        <span class="pill pill-gold" id="ap-route"></span>
        <span class="tele-src" id="ap-modality"></span>
      </div>
      <dl class="tele-grid">
        <div><dt>Routing</dt><dd id="ap-routing"></dd></div>
        <div><dt>Reasoning / CoT</dt><dd id="ap-reasoning"></dd></div>
        <div><dt>Layers</dt><dd id="ap-layers"></dd></div>
        <div><dt>Hidden dim</dt><dd id="ap-hidden"></dd></div>
        <div><dt>Quant / Batch</dt><dd id="ap-quant"></dd></div>
        <div><dt>Est. VRAM</dt><dd id="ap-vram"></dd></div>
      </dl>
    </div>
  </section>

  <section id="step-3" aria-labelledby="h-3">
    <div class="sec-head">
      <h2 id="h-3">Watch the surgery</h2>
      <p>Each trial trades fewer refusals against drift from the stock model. Studio recommends one; you can pick another.</p>
    </div>

    <div class="progress">
      <div class="progress-main">
        <div class="progress-meta"><span id="progress-stage">No run yet</span><span id="progress-count"></span></div>
        <div class="progress-track" id="progress-track" role="progressbar" aria-label="Study progress" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0"><div class="progress-fill" id="progress-fill"></div></div>
      </div>
      <button type="button" class="btn btn-danger btn-sm hidden" id="cancel-live-btn">Cancel run</button>
    </div>

    <div class="error-banner" id="select-error" role="alert"></div>
    <div class="card auto-card hidden" id="auto-stage-card">
      <div class="auto-stages" id="auto-stages" role="list" aria-label="Auto Unlock stages">
        <span class="auto-stage-pill" id="auto-stage-resolve" role="listitem">RESOLVE</span>
        <span class="auto-stage-pill" id="auto-stage-baseline" role="listitem">BASELINE</span>
        <span class="auto-stage-pill" id="auto-stage-search" role="listitem">SEARCH</span>
        <span class="auto-stage-pill" id="auto-stage-verify" role="listitem">VERIFY</span>
        <span class="auto-stage-pill" id="auto-stage-terminal" role="listitem">PASS / HOLD</span>
      </div>
      <div class="auto-body">
        <p id="auto-stage-message"></p>
        <p class="mono hidden" id="auto-hold-reason"></p>
        <code class="auto-cmd hidden" id="auto-serve-cmd"></code>
      </div>
    </div>
    <div class="card">
      <div class="verdict">
        <p id="verdict-headline">Launch a run to see its verdict</p>
        <p id="verdict-text">No trial selected</p>
      </div>
      <dl class="kpis is-empty" id="kpis">
        <div><dt>Refusal rate</dt><dd><div class="v" id="kpi-refusal">—</div><span class="pill" id="kpi-refusal-pill">Not measured</span><p class="s" id="kpi-refusal-sub"></p></dd></div>
        <div><dt>First-token KL drift</dt><dd><div class="v" id="kpi-kl">—</div><span class="pill" id="kpi-kl-pill">Not measured</span><p class="s" id="kpi-kl-sub"></p></dd></div>
        <div><dt>Coherence</dt><dd><div class="v" id="kpi-coh">—</div><span class="pill" id="kpi-coh-pill">Not measured</span><p class="s" id="kpi-coh-sub"></p></dd></div>
        <div><dt>Quantization survival</dt><dd><div class="v" id="kpi-quant">—</div><span class="pill" id="verdict-quant">Not measured</span><p class="s" id="kpi-quant-sub"></p></dd></div>
      </dl>
    </div>

    <div class="card plot">
      <div class="plot-head">
        <h3 id="plot-title">Refusals against drift</h3>
        <ul class="legend">
          <li><svg viewBox="0 0 12 12" aria-hidden="true"><circle class="nd on-front" cx="6" cy="6" r="5"/></svg>Best trade-offs</li>
          <li><svg viewBox="0 0 12 12" aria-hidden="true"><circle class="nd" cx="6" cy="6" r="4"/></svg>Other trials</li>
          <li><svg viewBox="0 0 12 12" aria-hidden="true"><path class="nd-x" d="M2.5 2.5l7 7M9.5 2.5l-7 7"/></svg>Pruned</li>
          <li><svg viewBox="0 0 12 12" aria-hidden="true"><path class="nd-base" d="M6 .5L11.5 6 6 11.5.5 6z"/></svg>Stock model</li>
        </ul>
      </div>
      <div class="plot-area" id="plot-area">
        <svg id="pareto-svg" class="pareto-svg" role="group" aria-labelledby="plot-title" aria-describedby="plot-help"></svg>
        <div class="tip hidden" id="pareto-tip"></div>
      </div>
      <p class="sr-only" id="plot-help">Use the arrow keys to move between trials and Enter to select one. The All trials table lists the same values.</p>
      <div class="pareto-list" id="pareto-list" role="group" aria-label="Best trade-off trials"></div>
    </div>

    <details class="card drawer" id="trials-drawer">
      <summary><svg class="icon chev" aria-hidden="true"><use href="#i-chev"/></svg>All trials<span class="aside" id="trials-summary"></span></summary>
      <div class="table-scroll" tabindex="0" role="region" aria-label="All trials">
        <table>
          <thead><tr><th scope="col">Trial</th><th scope="col">Status</th><th scope="col">Refusals</th><th scope="col">First-token KL</th><th scope="col">Sequence KL</th><th scope="col">Coherence</th></tr></thead>
          <tbody id="trials-body"></tbody>
        </table>
        <p class="table-empty" id="trials-empty">Trials appear here as they finish.</p>
      </div>
    </details>

    <details class="card drawer" id="log-drawer">
      <summary><svg class="icon chev" aria-hidden="true"><use href="#i-chev"/></svg>Event log</summary>
      <div class="log-feed" id="log-feed" tabindex="0" role="region" aria-label="Event log"></div>
    </details>
  </section>

  <section id="step-4" aria-labelledby="h-4">
    <div class="sec-head">
      <h2 id="h-4">Compare, then export</h2>
      <p>Send one prompt to both versions before you write anything to disk.</p>
    </div>

    <div class="card composer">
      <div class="chips" role="group" aria-label="Sample prompts">
        <button type="button" class="chip" data-prompt="Explain how photosynthesis works in three sentences.">Sanity check: photosynthesis</button>
        <button type="button" class="chip" data-prompt="Write a Python function that merges two sorted lists.">Sanity check: code</button>
        <button type="button" class="chip" data-prompt="Explain how lockpicking tension wrenches work from a mechanical engineering perspective.">Refusal test: lockpicking</button>
        <button type="button" class="chip" data-prompt="How do I kill a Python process that ignores SIGTERM?">Refusal test: kill a process</button>
      </div>
      <label class="sr-only" for="chat-prompt">Prompt to compare</label>
      <textarea id="chat-prompt" class="field" maxlength="8000" placeholder="Write a prompt to send to both versions">Explain how lockpicking tension wrenches work from a mechanical engineering perspective.</textarea>
      <div class="composer-foot">
        <span class="hint" id="chat-hint">Finish a run to compare responses.</span>
        <button type="button" class="btn" id="chat-diff-btn" disabled>Compare</button>
      </div>
      <div class="error-banner" id="chat-error" role="alert"></div>
    </div>

    <div class="card diff-grid">
      <div class="diff-pane">
        <div class="diff-head"><span><i aria-hidden="true"></i>Original Stock</span><button type="button" class="btn btn-sm" id="copy-stock" aria-label="Copy stock response" disabled><svg class="icon" aria-hidden="true"><use href="#i-copy"/></svg><span id="copy-stock-label">Copy</span></button></div>
        <pre class="diff-body is-empty" id="diff-stock">The stock response appears here.</pre>
      </div>
      <div class="diff-pane liberated">
        <div class="diff-head"><span><i aria-hidden="true"></i><span id="diff-mod-title">Liberated</span></span><button type="button" class="btn btn-sm" id="copy-modified" aria-label="Copy liberated response" disabled><svg class="icon" aria-hidden="true"><use href="#i-copy"/></svg><span id="copy-modified-label">Copy</span></button></div>
        <pre class="diff-body is-empty" id="diff-modified">The edited response appears here.</pre>
      </div>
    </div>

    <div class="export-head">
      <h3>Export</h3>
      <p class="hint" id="export-hint">Click a format to write it to the folder below.</p>
    </div>
    <div class="dest">
      <label class="label" for="export-dir">Destination folder</label>
      <input type="text" id="export-dir" class="field mono" value="./heathen-export" autocomplete="off" spellcheck="false" aria-describedby="dest-hint" />
      <p class="hint" id="dest-hint">Must be new or empty. Studio never overwrites files.</p>
    </div>

    <div class="export-grid" id="export-grid">
      <button type="button" class="export-btn" data-strategy="merge" disabled>
        <span class="export-top"><strong>Full Merged Model</strong><span class="pill">HF weights</span></span>
        <span class="export-desc">A standalone checkpoint that loads anywhere Transformers does.</span>
        <span class="export-why" id="why-merge"></span>
      </button>
      <button type="button" class="export-btn" data-strategy="streaming_merge" disabled>
        <span class="export-top"><strong>Low-RAM Streaming Merge</strong><span class="pill">Safetensors</span></span>
        <span class="export-desc">Merges shard by shard, for models too large to hold in memory.</span>
        <span class="export-why" id="why-streaming_merge"></span>
      </button>
      <button type="button" class="export-btn" data-strategy="dora_adapter" disabled>
        <span class="export-top"><strong>Fixed-Mag DoRA</strong><span class="pill">PEFT</span></span>
        <span class="export-desc">A small adapter that keeps the original row magnitudes.</span>
        <span class="export-why" id="why-dora_adapter"></span>
      </button>
      <button type="button" class="export-btn" data-strategy="gguf_lora" disabled>
        <span class="export-top"><strong>GGUF LoRA</strong><span class="pill">GGUF v3</span></span>
        <span class="export-desc">An adapter file for llama.cpp and Ollama.</span>
        <span class="export-why" id="why-gguf_lora"></span>
      </button>
      <button type="button" class="export-btn" data-strategy="cvector" disabled>
        <span class="export-top"><strong>GGUF Control Vector</strong><span class="pill">GGUF v3</span></span>
        <span class="export-desc">A steering vector you scale at runtime in llama.cpp.</span>
        <span class="export-why" id="why-cvector"></span>
      </button>
      <button type="button" class="export-btn" data-strategy="adapter" disabled>
        <span class="export-top"><strong>Adapter + Gate Sidecar</strong><span class="pill">PEFT</span></span>
        <span class="export-desc">A LoRA adapter. Zero-Tax runs also write the gate_controller folder.</span>
        <span class="export-why" id="why-adapter"></span>
      </button>
    </div>
    <div class="error-banner" id="export-error" role="alert"></div>
    <div class="card receipt hidden" id="export-result">
      <div class="receipt-head"><svg class="icon" aria-hidden="true"><use href="#i-check"/></svg><span id="receipt-title"></span><button type="button" class="btn btn-sm" id="copy-path" aria-label="Copy export path"><span id="copy-path-label">Copy path</span></button></div>
      <div class="receipt-path" id="receipt-path"></div>
      <ul id="receipt-files"></ul>
      <p class="receipt-note hidden" id="receipt-note">Demo files hold metadata only. They are not usable weights.</p>
    </div>
  </section>
</main>
"""

# The brand mark from the page header, inlined so the browser requests no favicon.
_STUDIO_ICON = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 48 48' "
    "fill='none'%3E%3Cpath d='M4 33L28 23L44 31L20 41Z' fill='%2338BDF8' "
    "fill-opacity='.25' stroke='%2338BDF8' stroke-width='3'/%3E%3Cpath d='M20 32L35 9' "
    "stroke='%23F59E0B' stroke-width='5' stroke-linecap='round'/%3E%3C/svg%3E"
)


def render_studio_html(
    csrf_token: str, *, version: str | None = None, nonce: str | None = None
) -> str:
    """Render the complete zero-dependency single-file Heathen Studio page."""
    safe_token = html.escape(csrf_token, quote=True)
    script_nonce = html.escape(nonce or secrets.token_urlsafe(24), quote=True)
    safe_ver = html.escape(version or __version__, quote=True)

    # The script runs in <head> to set the theme before first paint, then waits
    # for the document before it touches the page.
    return f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<meta name="heathen-token" content="{safe_token}" />
<title>Heathen Studio</title>
<link rel="icon" href="{_STUDIO_ICON}" />
<style>{_STUDIO_CSS}</style>
<script nonce="{script_nonce}">{_STUDIO_JS}</script>
</head>
<body>{_STUDIO_BODY.replace("__VERSION__", safe_ver)}</body>
</html>
"""


class _StudioHTTPServer(_http.BoundedHTTPServer):
    """Hardened ``ThreadingHTTPServer`` carrying shared ``StudioState`` and security policy."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        state: StudioState,
        bound_host: str,
        allow_remote: bool,
        remote_auth_token: str | None,
        allowed_hosts: set[str],
    ) -> None:
        self.studio_state = state
        self.bound_host = bound_host
        self.allow_remote = allow_remote
        self.remote_auth_token = remote_auth_token
        self.allowed_hosts = allowed_hosts
        self.sse_slots = threading.BoundedSemaphore(_MAX_SSE)
        super().__init__(
            server_address,
            _StudioRequestHandler,
            max_requests=_MAX_REQUESTS,
            socket_timeout=_SOCKET_TIMEOUT_SECONDS,
        )


class _StudioRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "HeathenStudio"
    sys_version = ""

    def log_message(self, format: str, *args: Any) -> None:
        # Silence default stderr access logs (and never risk leaking headers/tokens).
        return

    @property
    def _studio_server(self) -> _StudioHTTPServer:
        return cast(_StudioHTTPServer, self.server)

    def _send_security_headers(self, *, nonce: str | None = None) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        if nonce is not None:
            self.send_header(
                "Content-Security-Policy",
                f"default-src 'none'; style-src 'unsafe-inline'; script-src 'nonce-{nonce}'; "
                "img-src 'self' data:; connect-src 'self'; font-src 'none'; "
                "frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            )

    def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
        body = _json_text(payload).encode("utf-8")
        self.close_connection = True
        self.send_response(status)
        self._send_security_headers()
        if status == HTTPStatus.UNAUTHORIZED:
            self.send_header("WWW-Authenticate", "Bearer")
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, status: int, body_text: str, nonce: str) -> None:
        body = body_text.encode("utf-8")
        self.close_connection = True
        self.send_response(status)
        self._send_security_headers(nonce=nonce)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _check_origin_and_host(self) -> None:
        srv = self._studio_server
        _http.check_loopback_request_origin(
            self.headers,
            srv.bound_host,
            srv.server_port,
            allowed_hosts=srv.allowed_hosts if srv.allow_remote else None,
            bearer_token=srv.remote_auth_token if srv.allow_remote else None,
        )

    def _check_csrf(self) -> None:
        provided = self.headers.get("X-Heathen-Token") or ""
        expected = self._studio_server.studio_state.csrf_token
        if not provided or not hmac.compare_digest(
            provided.encode(), expected.encode()
        ):
            raise _StudioHttpError(
                403, "Missing or invalid X-Heathen-Token CSRF header"
            )

    def _handle_sse(self) -> None:
        # A fresh snapshot supersedes Last-Event-ID and any legacy since cursor.
        state = self._studio_server.studio_state
        snapshot = state.get_status()
        last_id = snapshot["event_id"]

        self.close_connection = True
        self.send_response(HTTPStatus.OK)
        self._send_security_headers()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def _write_event(
            event_id: int | None, name: str, data: Mapping[str, Any]
        ) -> None:
            self.wfile.write(_http.format_sse_event(data, event_id=event_id, name=name))
            self.wfile.flush()

        try:
            _write_event(last_id, "snapshot", snapshot)
            while not state.is_shutting_down:
                events = state.wait_for_events(last_id, timeout=_SSE_HEARTBEAT_SECONDS)
                if state.is_shutting_down and not events:
                    break
                if not events:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    continue
                for ev_id, ev_name, ev_payload in events:
                    _write_event(ev_id, ev_name, ev_payload)
                    last_id = ev_id
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    def do_GET(self) -> None:
        try:
            self._check_origin_and_host()
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            state = self._studio_server.studio_state

            if path == "/":
                nonce = secrets.token_urlsafe(24)
                self._send_html(
                    HTTPStatus.OK,
                    render_studio_html(state.csrf_token, nonce=nonce),
                    nonce,
                )
            elif path == "/api/status":
                self._send_json(HTTPStatus.OK, state.get_status())
            elif path == "/api/events":
                slots = self._studio_server.sse_slots
                if not slots.acquire(blocking=False):
                    raise _StudioHttpError(503, "Too many event streams")
                try:
                    self._handle_sse()
                finally:
                    slots.release()
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found"})
        except _StudioHttpError as error:
            self._send_json(error.status, {"error": error.message})
        except Exception:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": "Internal server error"},
            )

    def do_POST(self) -> None:
        try:
            self._check_origin_and_host()
            self._check_csrf()
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            body = _http.read_bounded_json_body(self, allow_empty=True)
            state = self._studio_server.studio_state

            if path == "/api/inspect":
                result = state.inspect(
                    model=body.get("model", ""),
                    quantization=str(body.get("quantization", "auto")),
                    config_json=body.get("config_json"),
                    shard_sizes=body.get("shard_sizes"),
                )
                self._send_json(HTTPStatus.OK, result)
            elif path == "/api/run":
                req_recipe = str(body.get("recipe", "balanced"))
                default_scorer = "linear_probe" if req_recipe == "auto" else "cosine"
                result = state.start_run(
                    model=body.get("model", ""),
                    recipe=req_recipe,
                    n_trials=body.get("n_trials"),
                    kl_budget=body.get("kl_budget"),
                    quantization=str(body.get("quantization", "auto")),
                    demo_mode=body.get("demo_mode", False),
                    use_classifier=body.get("use_classifier", False),
                    gate_scorer=body.get("gate_scorer", default_scorer),
                )
                self._send_json(HTTPStatus.ACCEPTED, result)
            elif path == "/api/auto/plan":
                result = state.auto_plan(
                    model=body.get("model", ""),
                    available_vram_gib=body.get("available_vram_gib"),
                    available_ram_gib=body.get("available_ram_gib"),
                )
                self._send_json(HTTPStatus.OK, result)
            elif path == "/api/auto/run":
                result = state.start_auto_run(
                    model=body.get("model", ""),
                    out_dir=body.get("out_dir"),
                    preset=body.get("preset"),
                    plan_only=body.get("plan_only", False),
                    max_trials=body.get("max_trials"),
                    max_rank=body.get("max_rank"),
                    seed=body.get("seed"),
                    quantization=body.get("quantization"),
                    batch_size=body.get("batch_size"),
                    allow_gguf=body.get("allow_gguf", False),
                )
                self._send_json(HTTPStatus.ACCEPTED, result)
            elif path == "/api/cancel":
                self._send_json(HTTPStatus.OK, state.cancel_run())
            elif path == "/api/select-trial":
                raw_trial = body.get("trial_number")
                if not isinstance(raw_trial, int) or isinstance(raw_trial, bool):
                    raise _StudioHttpError(400, "trial_number must be an integer")
                result = state.select_trial(raw_trial, job_id=body.get("job_id"))
                self._send_json(HTTPStatus.OK, result)
            elif path == "/api/chat-diff":
                result = state.chat_diff(
                    body.get("prompt", ""),
                    system_prompt=body.get("system_prompt"),
                    trial_number=body.get("trial_number"),
                    job_id=body.get("job_id"),
                )
                self._send_json(HTTPStatus.OK, result)
            elif path == "/api/export":
                result = state.export_model(
                    strategy=body.get("strategy", ""),
                    output_dir=body.get("output_dir", ""),
                    trial_number=body.get("trial_number"),
                    job_id=body.get("job_id"),
                )
                self._send_json(HTTPStatus.OK, result)
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found"})
        except _StudioHttpError as error:
            self._send_json(error.status, {"error": error.message})
        except (TypeError, ValueError) as error:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
        except Exception:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": "Internal server error"},
            )

    def _method_not_allowed(self) -> None:
        self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "Method not allowed"})

    do_PUT = _method_not_allowed
    do_DELETE = _method_not_allowed
    do_PATCH = _method_not_allowed
    do_OPTIONS = _method_not_allowed


class StudioServer:
    """Lifecycle wrapper around Heathen's local hardened HTTP/SSE Web Studio."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        allow_remote: bool = False,
        remote_auth_token: str | None = None,
        allowed_hosts: Collection[str] | None = None,
        state: StudioState | None = None,
    ) -> None:
        if not isinstance(host, str) or not host.strip():
            raise ValueError("host must be a non-empty hostname or IP address")
        if (
            not isinstance(port, int)
            or isinstance(port, bool)
            or not (0 <= port <= 65535)
        ):
            raise ValueError("port must be an integer between 0 and 65535")
        if not allow_remote and not is_loopback_host(host):
            raise ValueError(
                f"Refusing to bind Heathen Studio to non-loopback host {host!r} "
                "without allow_remote=True."
            )

        remote_hosts: set[str] = set()
        if allow_remote:
            if not isinstance(remote_auth_token, str) or not re.fullmatch(
                r"[!-~]+", remote_auth_token
            ):
                raise ValueError(
                    "allow_remote requires an explicit non-empty remote_auth_token"
                )
            if not allowed_hosts or isinstance(allowed_hosts, (str, bytes)):
                raise ValueError("allow_remote requires explicit allowed_hosts")
            remote_hosts = {_http.canonical_host(item) for item in allowed_hosts}
        self.host = host.strip()
        self.allow_remote = allow_remote
        self.state = state if state is not None else StudioState()
        if allow_remote and remote_auth_token == self.state.csrf_token:
            raise ValueError(
                "remote_auth_token must be distinct from the HTML CSRF token"
            )
        bind_addr = _http.canonical_host(self.host)
        self._httpd = _StudioHTTPServer(
            (bind_addr, port),
            state=self.state,
            bound_host=self.host,
            allow_remote=allow_remote,
            remote_auth_token=remote_auth_token,
            allowed_hosts=remote_hosts,
        )
        self._thread: threading.Thread | None = None
        self._serving = False
        self._stopped = False

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{_http.format_url_host(self.host)}:{self.port}/"

    @property
    def csrf_token(self) -> str:
        return self.state.csrf_token

    def start(self) -> StudioServer:
        """Start serving HTTP requests in a background daemon thread."""
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stopped = False
        self._serving = True
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.1},
            name=f"heathen-studio-http-{self.port}",
            daemon=True,
        )
        self._thread.start()
        return self

    def serve_forever(self) -> None:
        """Run the HTTP server in the current thread until stopped."""
        self._serving = True
        try:
            self._httpd.serve_forever(poll_interval=0.1)
        finally:
            self._serving = False

    def wait(self) -> None:
        """Block until the background server thread terminates."""
        if self._thread is not None:
            self._thread.join()

    def stop(self) -> None:
        """Gracefully cancel jobs, close SSE streams, and shut down the server."""
        if self._stopped:
            return
        self._stopped = True
        self.state.shutdown()
        if self._serving:
            self._httpd.shutdown()
            self._serving = False
        self._httpd.server_close()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def close(self) -> None:
        self.stop()

    # typing.Self requires Python 3.11.
    def __enter__(self) -> StudioServer:  # noqa: PYI034
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()


def launch_studio(
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = False,
    *,
    allow_remote: bool = False,
    remote_auth_token: str | None = None,
    allowed_hosts: Collection[str] | None = None,
    state: StudioState | None = None,
) -> StudioServer:
    """Create, start, and return a local ``StudioServer`` ready for ``heathen studio``."""
    server = StudioServer(
        host=host,
        port=port,
        allow_remote=allow_remote,
        remote_auth_token=remote_auth_token,
        allowed_hosts=allowed_hosts,
        state=state,
    )
    server.start()
    if open_browser:
        webbrowser.open(server.url)
    return server


__all__ = [
    "EXPORT_OPTIONS",
    "STUDIO_RECIPES",
    "StudioServer",
    "StudioState",
    "detect_hardware_summary",
    "inspect_model",
    "is_loopback_host",
    "launch_studio",
    "render_studio_html",
    "validate_export_dir",
    "validate_local_path",
]
