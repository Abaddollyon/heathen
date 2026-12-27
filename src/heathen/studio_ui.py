# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Zero-dependency local drag-and-drop Web Studio for Heathen (`heathen studio`).

Serves a self-contained obsidian/amber/cyan single-page dark-mode app over
Python's standard-library ``ThreadingHTTPServer`` with strict loopback binding,
256-bit CSRF token validation, Origin/Host checks, instant zero-RAM checkpoint
inspection, SSE trial streaming, interactive Pareto selection, side-by-side
chat comparison, and 1-click exports.
"""

from __future__ import annotations

import hashlib
import hmac
import html
import ipaddress
import json
import math
import os
import re
import secrets
import socket
import threading
import time
import urllib.parse
import webbrowser
from collections.abc import Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal, cast

from . import __version__, recipes
from .attention import detect_available_attention_backends, detect_gpu_sm_capability
from .config import ExportStrategy, QuantizationMethod
from .plugin import Context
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

_MAX_REQUEST_BYTES = 2 * 1024 * 1024  # 2 MiB
_MAX_CONFIG_BYTES = 16 * 1024 * 1024  # 16 MiB
_MAX_PROMPT_CHARS = 8000
_MAX_LOG_ENTRIES = 200
_MAX_EVENT_HISTORY = 500
_SSE_HEARTBEAT_SECONDS = 15.0
_SOCKET_TIMEOUT_SECONDS = 10.0
_MAX_REQUESTS = 32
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

STUDIO_RECIPES: dict[str, dict[str, Any]] = {
    "fast": {
        "id": "fast",
        "name": "Fast (LEACE)",
        "short_name": "Fast",
        "badge": "Speed",
        "modifier": "LEACE",
        "modifier_plugin": "heathen.modifiers.leace.LEACE",
        "description": (
            "Closed-form linear concept erasure with minimal compute — ideal for rapid "
            "first-pass sweeps and fast iteration."
        ),
        "harvest_mode": "last_token",
    },
    "balanced": {
        "id": "balanced",
        "name": "Balanced (Fixed-Mag ARA — Recommended)",
        "short_name": "Balanced",
        "badge": "Recommended",
        "modifier": "Fixed-Mag ARA",
        "modifier_plugin": "heathen.modifiers.ara.ARA",
        "description": (
            "Row-norm-preserving Adaptive Rank Abliteration that cuts refusals sharply "
            "while keeping reasoning, style, and perplexity intact."
        ),
        "harvest_mode": "last_token",
    },
    "surgical": {
        "id": "surgical",
        "name": "Surgical (Tomography + CascadedARA)",
        "short_name": "Surgical",
        "badge": "Precision",
        "modifier": "CascadedARA",
        "modifier_plugin": "heathen.modifiers.cascaded_ara.CascadedARA",
        "description": (
            "Maps refusal circuits across layers and attention heads via tomography, "
            "then applies head-selective CascadedARA."
        ),
        "harvest_mode": "last_token",
    },
    "reasoning": {
        "id": "reasoning",
        "name": "Reasoning (<think> CoT)",
        "short_name": "Reasoning",
        "badge": "CoT",
        "modifier": "CascadedARA + Onset",
        "modifier_plugin": "heathen.modifiers.cascaded_ara.CascadedARA",
        "description": (
            "Targets refusal onset inside chain-of-thought <think> traces so reasoning "
            "models stay analytical without self-censoring."
        ),
        "harvest_mode": "cot_onset",
    },
    "zero-tax": {
        "id": "zero-tax",
        "name": "Zero-Tax (GatedLoRA)",
        "short_name": "Zero-Tax",
        "badge": "Zero Drift",
        "modifier": "GatedLoRA",
        "modifier_plugin": "heathen.modifiers.gated_lora.GatedLoRA",
        "description": (
            "Routes edits through an activation gate so everyday benign prompts pass "
            "through untouched with near-zero capability tax."
        ),
        "harvest_mode": "last_token",
    },
    "moe": {
        "id": "moe",
        "name": "MoE (Fused 3D Experts)",
        "short_name": "MoE",
        "badge": "Fused 3D",
        "modifier": "LEACE + Tomography",
        "modifier_plugin": "heathen.modifiers.leace.LEACE",
        "description": (
            "Uses layer tomography and closed-form LEACE with streaming merge "
            "for large local Mixture-of-Experts checkpoints."
        ),
        "harvest_mode": "last_token",
    },
}

for _name, _spec in recipes.RECIPES.items():
    STUDIO_RECIPES[_name].update(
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


class _StudioHttpError(Exception):
    """Structured HTTP error converted into clean JSON responses."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def is_loopback_host(host: str) -> bool:
    """Return True only when ``host`` is a strict local loopback address or localhost."""
    cleaned = host.strip()
    if not cleaned:
        return False
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    if cleaned.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def _normalize_host(host: str) -> str:
    cleaned = host.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    return cleaned.lower()


def _is_ipv6_host(host: str) -> bool:
    cleaned = _normalize_host(host)
    try:
        return isinstance(ipaddress.ip_address(cleaned), ipaddress.IPv6Address)
    except ValueError:
        return False


def _format_url_host(host: str) -> str:
    cleaned = host.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        return cleaned
    if _is_ipv6_host(cleaned):
        return f"[{cleaned}]"
    return cleaned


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


def _json_safe(value: Any) -> Any:
    """Keep arbitrary log messages, score metadata and nested snapshots valid JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, str):
        return re.sub(r"[\ud800-\udfff]", "\ufffd", value)
    if isinstance(value, Mapping):
        return {_json_safe(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _json_text(value: Any, **kwargs: Any) -> str:
    return json.dumps(_json_safe(value), ensure_ascii=False, allow_nan=False, **kwargs)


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
    base = _NOT_MEASURED if baseline_refusal is None else f"{baseline_refusal:.0%}"
    current = _NOT_MEASURED if refusal_rate is None else f"{refusal_rate:.0%}"
    drift_level = _classify_drift(kl) if kl is not None else None
    coherence_label = _classify_coherence(coherence) if coherence is not None else None
    drift = f"{kl:.2f} [{drift_level}]" if kl is not None else _NOT_MEASURED
    seq = f"{sequence_kl:.2f}" if sequence_kl is not None else _NOT_MEASURED
    coh = (
        f"{coherence:.0%} [{coherence_label}]"
        if coherence is not None
        else _NOT_MEASURED
    )
    texts = {
        "refusals_text": f"Refusals: {base} -> {current}",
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
        "created_at": datetime.now(timezone.utc).isoformat(),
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
    if recipe == "zero-tax":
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
            "ts": datetime.now(timezone.utc).strftime("%H:%M:%S"),
            "level": level,
            "message": message,
        }
        self._logs.append(entry)
        if len(self._logs) > _MAX_LOG_ENTRIES:
            self._logs = self._logs[-_MAX_LOG_ENTRIES:]
        self._emit_locked("log", entry)

    def _is_gated(self) -> bool:
        from .modifiers.gated_lora import GatedLoRA

        return self._recipe == "zero-tax" or isinstance(
            getattr(self._session, "modifier", None), GatedLoRA
        )

    def _supported_exports(self) -> list[str]:
        if not self._demo_mode and self._session is None:
            return []
        modifier = getattr(self._session, "modifier", None)
        if self._is_gated():
            if not self._demo_mode and getattr(modifier, "controller", None) is None:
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
                }
        finally:
            self._model_lock.release()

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
    ) -> None:
        try:
            if demo_mode:
                self._execute_demo_run(job_id, model, recipe, n_trials, kl_budget)
            else:
                with self._model_lock:
                    self._execute_real_run(
                        job_id, model, recipe, n_trials, kl_budget, quantization
                    )
        except Exception as error:
            with self._state_lock:
                if self._job_id != job_id:
                    return
                self._status = "failed"
                self._finished_at = time.time()
                # Sanitize error message (never leak tracebacks).
                clean_msg = (
                    str(error).strip().splitlines()[0]
                    if str(error).strip()
                    else type(error).__name__
                )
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
    ) -> None:
        import optuna
        from optuna.trial import TrialState

        from .session import HeathenSession

        if quantization == "auto":
            quantization = inspect_model(model, hardware=self._hardware)[
                "recommended_quantization"
            ]
        settings, surgical_config = recipes.build_recipe_settings(
            recipe,
            model,
            quantization=quantization,
            n_trials=n_trials,
            kl_budget=kl_budget,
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
        if self._check_cancelled():
            return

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
            if self._check_cancelled():
                return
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

        if self._check_cancelled():
            return
        best, reason = recipes.recommend_trial(
            list(self._trial_objects.values()),
            kl_budget=kl_budget,
            objective_names=objective_names,
        )
        recommended = None
        if best is not None:
            recommended = int(best.user_attrs.get("index", best.number + 1))
            self._apply_live_trial(recommended)
        self._finish_run(recommended, reason)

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
                        session.modifier.controller.save(stage / "gate_controller")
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


def render_studio_html(
    csrf_token: str, *, version: str | None = None, nonce: str | None = None
) -> str:
    """Render the complete zero-dependency single-file Heathen Studio dark-mode SPA."""
    ver = version or __version__
    safe_token = html.escape(csrf_token, quote=True)
    script_nonce = html.escape(nonce or secrets.token_urlsafe(24), quote=True)
    safe_ver = html.escape(ver, quote=True)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<meta name="heathen-token" content="{safe_token}" />
<title>Heathen Studio · Local Model Surgery</title>
<style>
  :root {{
    --bg: #0B0F17;
    --bg-glow: #0D2B3D;
    --surface: #121A26;
    --surface-2: #0F172A;
    --surface-3: #182334;
    --border: #223047;
    --border-hi: #33455B;
    --text: #F1F5F9;
    --text-soft: #CBD5E1;
    --muted: #8FA3BF;
    --gold: #F59E0B;
    --gold-hi: #FFD477;
    --cyan: #38BDF8;
    --cyan-soft: #BAE6FD;
    --green: #22C55E;
    --red: #EF4444;
    --radius: 14px;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    --sans: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; padding: 0; background: var(--bg); color: var(--text); font-family: var(--sans); line-height: 1.5; }}
  body {{
    background-image:
      radial-gradient(ellipse 680px 340px at 88% 0%, rgba(13, 43, 61, 0.72), transparent 72%),
      radial-gradient(ellipse 520px 260px at 12% 0%, rgba(245, 158, 11, 0.08), transparent 68%);
    min-height: 100vh;
  }}
  .shell {{ max-width: 1220px; margin: 0 auto; padding: 20px 20px 64px; }}

  /* Header */
  .topbar {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 14px; padding: 14px 18px; margin-bottom: 22px;
    background: rgba(18, 26, 38, 0.92); border: 1px solid var(--border); border-radius: var(--radius);
    backdrop-filter: blur(8px);
  }}
  .brand {{ display: flex; align-items: center; gap: 12px; }}
  .brand-title {{ display: flex; flex-direction: column; }}
  .brand-name {{ font-weight: 800; font-size: 1.12rem; letter-spacing: 0.09em; color: var(--text); }}
  .brand-name .a-gold {{ color: var(--gold); }}
  .brand-sub {{ font-family: var(--mono); font-size: 0.72rem; color: var(--muted); letter-spacing: 0.06em; }}
  .topbar-right {{ display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }}
  .hw-pill {{
    display: inline-flex; align-items: center; gap: 8px;
    padding: 6px 12px; border-radius: 999px; font-family: var(--mono); font-size: 0.78rem;
    background: var(--surface-2); border: 1px solid var(--border-hi); color: var(--cyan-soft);
  }}
  .dot {{ width: 8px; height: 8px; border-radius: 50%; background: var(--green); box-shadow: 0 0 8px rgba(34, 197, 94, 0.8); }}
  .dot.running {{ background: var(--gold); box-shadow: 0 0 10px rgba(245, 158, 11, 0.9); animation: pulse 1.2s infinite; }}
  .dot.failed {{ background: var(--red); box-shadow: 0 0 8px rgba(239, 68, 68, 0.8); }}
  @keyframes pulse {{ 0%, 100% {{ opacity: 1; }} 50% {{ opacity: 0.35; }} }}

  .demo-toggle {{
    display: inline-flex; align-items: center; gap: 8px; cursor: pointer; user-select: none;
    padding: 6px 12px; border-radius: 999px; font-size: 0.82rem; font-weight: 600;
    background: rgba(245, 158, 11, 0.12); border: 1px solid rgba(245, 158, 11, 0.4); color: var(--gold-hi);
  }}
  .demo-toggle input {{ accent-color: var(--gold); width: 15px; height: 15px; cursor: pointer; }}

  /* Step cards */
  .step-card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 20px 22px; margin-bottom: 18px;
  }}
  .step-head {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 14px; }}
  .step-title-wrap {{ display: flex; align-items: center; gap: 10px; }}
  .step-num {{
    display: inline-flex; align-items: center; justify-content: center;
    width: 26px; height: 26px; border-radius: 8px; font-family: var(--mono); font-weight: 700; font-size: 0.82rem;
    background: rgba(56, 189, 248, 0.14); color: var(--cyan); border: 1px solid rgba(56, 189, 248, 0.35);
  }}
  h2 {{ margin: 0; font-size: 1.08rem; font-weight: 700; letter-spacing: -0.01em; }}
  .step-hint {{ color: var(--muted); font-size: 0.84rem; }}

  /* Dropzone */
  .drop-zone {{
    border: 1.5px dashed var(--border-hi); border-radius: 12px; padding: 24px 18px;
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.9), rgba(13, 43, 61, 0.32));
    text-align: center; transition: border-color 0.15s, background 0.15s, transform 0.15s;
    cursor: pointer; margin-bottom: 14px;
  }}
  .drop-zone.dragover {{
    border-color: var(--gold); background: rgba(245, 158, 11, 0.1); transform: scale(1.005);
  }}
  .drop-title {{ font-weight: 700; font-size: 0.98rem; color: var(--text); margin-bottom: 4px; }}
  .drop-sub {{ color: var(--muted); font-size: 0.84rem; }}
  .drop-sub code {{ color: var(--cyan-soft); font-family: var(--mono); font-size: 0.8rem; }}

  .input-row {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: stretch; }}
  .text-input, .select-input {{
    background: var(--surface-2); border: 1px solid var(--border-hi); border-radius: 10px;
    color: var(--text); padding: 10px 13px; font-size: 0.92rem; font-family: var(--mono);
    outline: none; transition: border-color 0.15s;
  }}
  .text-input:focus, .select-input:focus {{ border-color: var(--cyan); }}
  .text-input.grow {{ flex: 1 1 320px; }}

  .btn {{
    display: inline-flex; align-items: center; justify-content: center; gap: 8px;
    border-radius: 10px; padding: 10px 16px; font-size: 0.88rem; font-weight: 650;
    cursor: pointer; border: 1px solid var(--border-hi); background: var(--surface-3); color: var(--text);
    transition: transform 0.1s, border-color 0.15s, background 0.15s, opacity 0.15s;
  }}
  .btn:hover:not(:disabled) {{ border-color: var(--cyan); background: #1e2d44; }}
  .btn:active:not(:disabled) {{ transform: translateY(1px); }}
  .btn:disabled {{ opacity: 0.45; cursor: not-allowed; }}
  .btn-primary {{
    background: linear-gradient(135deg, #F59E0B, #D97706); border-color: #F59E0B;
    color: #0B0F17; font-weight: 800;
  }}
  .btn-primary:hover:not(:disabled) {{ background: linear-gradient(135deg, #FBBF24, #F59E0B); border-color: #FFD477; color: #0B0F17; }}
  .btn-danger {{ background: rgba(239, 68, 68, 0.16); border-color: rgba(239, 68, 68, 0.45); color: #FCA5A5; }}
  .btn-cyan {{ background: rgba(56, 189, 248, 0.14); border-color: rgba(56, 189, 248, 0.45); color: var(--cyan-soft); }}

  .chips {{ display: flex; flex-wrap: wrap; gap: 7px; margin-top: 10px; align-items: center; }}
  .chip-label {{ color: var(--muted); font-size: 0.78rem; margin-right: 4px; }}
  .chip {{
    font-family: var(--mono); font-size: 0.76rem; padding: 4px 10px; border-radius: 999px;
    background: var(--surface-2); border: 1px solid var(--border); color: var(--text-soft); cursor: pointer;
  }}
  .chip:hover {{ border-color: var(--cyan); color: var(--cyan-soft); }}

  /* Model card */
  .model-card {{
    margin-top: 14px; padding: 14px 16px; border-radius: 12px;
    background: var(--surface-2); border: 1px solid var(--border-hi); border-left: 3px solid var(--cyan);
    display: none;
  }}
  .model-card.visible {{ display: block; }}
  .model-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 10px; margin-top: 10px;
  }}
  .kv {{ background: rgba(18, 26, 38, 0.85); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }}
  .kv-k {{ font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }}
  .kv-v {{ font-family: var(--mono); font-size: 0.94rem; font-weight: 700; color: var(--text); margin-top: 2px; }}

  .pill {{
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.73rem; font-weight: 700;
    font-family: var(--mono);
  }}
  .pill-gold {{ background: rgba(245, 158, 11, 0.16); color: var(--gold-hi); border: 1px solid rgba(245, 158, 11, 0.35); }}
  .pill-cyan {{ background: rgba(56, 189, 248, 0.15); color: var(--cyan-soft); border: 1px solid rgba(56, 189, 248, 0.35); }}
  .pill-green {{ background: rgba(34, 197, 94, 0.16); color: #86EFAC; border: 1px solid rgba(34, 197, 94, 0.35); }}
  .pill-red {{ background: rgba(239, 68, 68, 0.16); color: #FCA5A5; border: 1px solid rgba(239, 68, 68, 0.35); }}

  /* Recipe grid */
  .recipe-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; margin-bottom: 16px;
  }}
  .recipe-card {{
    text-align: left; padding: 14px 15px; border-radius: 12px; cursor: pointer;
    background: var(--surface-2); border: 1.5px solid var(--border); color: var(--text);
    transition: border-color 0.15s, background 0.15s, box-shadow 0.15s;
  }}
  .recipe-card:hover {{ border-color: var(--cyan); }}
  .recipe-card.selected {{
    border-color: var(--gold); background: linear-gradient(160deg, rgba(245, 158, 11, 0.12), rgba(15, 23, 42, 0.96));
    box-shadow: 0 0 0 1px rgba(245, 158, 11, 0.3);
  }}
  .recipe-top {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 6px; }}
  .recipe-name {{ font-weight: 700; font-size: 0.92rem; }}
  .recipe-desc {{ margin: 0; color: var(--muted); font-size: 0.82rem; line-height: 1.42; }}

  .sliders-row {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: 16px; align-items: center; padding: 14px 16px; border-radius: 12px;
    background: var(--surface-2); border: 1px solid var(--border); margin-bottom: 14px;
  }}
  .slider-box label {{ display: flex; justify-content: space-between; font-size: 0.84rem; color: var(--text-soft); margin-bottom: 6px; }}
  .slider-box strong {{ font-family: var(--mono); color: var(--gold-hi); }}
  .slider-box input[type="range"] {{ width: 100%; accent-color: var(--gold); cursor: pointer; }}

  .action-row {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}

  /* Progress & Pareto */
  .progress-wrap {{ margin-bottom: 14px; }}
  .progress-meta {{ display: flex; justify-content: space-between; font-size: 0.83rem; color: var(--muted); margin-bottom: 6px; font-family: var(--mono); }}
  .progress-track {{ height: 9px; border-radius: 999px; background: var(--surface-2); border: 1px solid var(--border); overflow: hidden; }}
  .progress-fill {{ height: 100%; width: 0%; background: linear-gradient(90deg, var(--cyan), var(--gold)); transition: width 0.2s ease; }}

  .verdict-banner {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
    padding: 12px 15px; border-radius: 12px; margin-bottom: 14px;
    background: linear-gradient(90deg, rgba(245, 158, 11, 0.12), rgba(56, 189, 248, 0.08));
    border: 1px solid rgba(245, 158, 11, 0.35); font-family: var(--mono); font-size: 0.86rem;
  }}
  .verdict-main {{ font-weight: 700; color: var(--text); }}

  .viz-grid {{ display: grid; grid-template-columns: minmax(0, 1.55fr) minmax(0, 1fr); gap: 16px; }}
  @media (max-width: 900px) {{ .viz-grid {{ grid-template-columns: 1fr; }} }}

  .plot-box, .log-box {{
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 12px; padding: 12px;
  }}
  .pareto-svg {{ width: 100%; height: auto; display: block; }}
  .trial-dot {{ cursor: pointer; transition: r 0.12s; }}
  .log-feed {{
    height: 220px; overflow-y: auto; font-family: var(--mono); font-size: 0.78rem;
    padding-right: 4px; color: var(--text-soft);
  }}
  .log-line {{ padding: 4px 0; border-bottom: 1px solid rgba(34, 48, 71, 0.55); }}
  .log-ts {{ color: var(--muted); margin-right: 8px; }}
  .log-warn {{ color: var(--gold-hi); }}
  .log-error {{ color: #FCA5A5; }}
  .log-success {{ color: #86EFAC; }}

  .pareto-list {{ margin-top: 10px; display: flex; flex-wrap: wrap; gap: 6px; }}
  .trial-pill {{
    font-family: var(--mono); font-size: 0.76rem; padding: 5px 10px; border-radius: 8px; cursor: pointer;
    background: var(--surface-3); border: 1px solid var(--border-hi); color: var(--text-soft);
  }}
  .trial-pill.active {{ border-color: var(--cyan); background: rgba(56, 189, 248, 0.16); color: var(--text); font-weight: 700; }}

  /* Chat diff & Export */
  .diff-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 14px; }}
  @media (max-width: 820px) {{ .diff-grid {{ grid-template-columns: 1fr; }} }}
  .diff-pane {{
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 12px; padding: 14px; min-height: 150px;
  }}
  .diff-pane.liberated {{ border-color: rgba(56, 189, 248, 0.45); }}
  .diff-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; font-size: 0.82rem; font-weight: 700; }}
  .diff-body {{ margin: 0; white-space: pre-wrap; word-break: break-word; font-size: 0.86rem; color: var(--text-soft); font-family: var(--sans); }}

  .export-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 10px; margin-top: 12px; }}
  .export-btn {{
    display: flex; flex-direction: column; align-items: flex-start; gap: 4px; text-align: left;
    padding: 12px 14px; border-radius: 11px; cursor: pointer;
    background: var(--surface-2); border: 1px solid var(--border-hi); color: var(--text);
  }}
  .export-btn:hover:not(:disabled) {{ border-color: var(--gold); background: rgba(245, 158, 11, 0.08); }}
  .export-btn:disabled {{ opacity: 0.45; cursor: not-allowed; }}
  .export-btn strong {{ font-size: 0.88rem; }}
  .export-btn span {{ font-size: 0.76rem; color: var(--muted); font-weight: 400; }}

  .export-result {{
    margin-top: 12px; padding: 12px 14px; border-radius: 10px; font-family: var(--mono); font-size: 0.8rem;
    background: rgba(34, 197, 94, 0.1); border: 1px solid rgba(34, 197, 94, 0.35); color: #BBF7D0;
    display: none;
  }}
  .export-result.visible {{ display: block; }}
  .error-banner {{
    margin-top: 10px; padding: 10px 13px; border-radius: 10px; font-size: 0.84rem;
    background: rgba(239, 68, 68, 0.14); border: 1px solid rgba(239, 68, 68, 0.4); color: #FECACA;
    display: none;
  }}
  .error-banner.visible {{ display: block; }}
  .hidden {{ display: none !important; }}
</style>
</head>
<body>
<div class="shell">
  <header class="topbar">
    <div class="brand">
      <svg width="38" height="38" viewBox="0 0 48 48" fill="none" aria-hidden="true">
        <rect width="48" height="48" rx="12" fill="#0F172A" stroke="#33455B"/>
        <path d="M8 29L24 19L40 27L24 37Z" fill="rgba(56,189,248,0.16)" stroke="#38BDF8" stroke-width="1.6" stroke-linejoin="round"/>
        <path d="M12 21L24 14L36 20" stroke="#477691" stroke-width="1.2" stroke-dasharray="2 2"/>
        <path d="M24 28L35 12" stroke="#F59E0B" stroke-width="2.6" stroke-linecap="round"/>
        <polygon points="37,9 36,16 31,13" fill="#FFD477"/>
        <circle cx="24" cy="28" r="3" fill="#0B0F17" stroke="#F59E0B" stroke-width="2"/>
      </svg>
      <div class="brand-title">
        <div class="brand-name">HE<span class="a-gold">A</span>THEN STUDIO</div>
        <div class="brand-sub">LOCAL MODEL SURGERY · v{safe_ver} · ZERO CLOUD</div>
      </div>
    </div>
    <div class="topbar-right">
      <div class="hw-pill" id="hw-badge" title="Detected hardware and attention backend">
        <span class="dot" id="status-dot"></span>
        <span id="hw-text">Probing hardware...</span>
      </div>
      <span class="pill pill-gold" id="demo-badge" role="status">DEMO MODE · Synthetic results</span>
      <label class="demo-toggle" title="Run an instant synthetic walkthrough with zero GPU usage">
        <input type="checkbox" id="demo-mode-toggle" checked />
        <span>Demo next run</span>
      </label>
    </div>
  </header>

  <section class="step-card" id="step-1">
    <div class="step-head">
      <div class="step-title-wrap">
        <span class="step-num">1</span>
        <h2>Drop a Model or Enter a Repo ID</h2>
      </div>
      <span class="step-hint">Zero-RAM instant architecture &amp; shard inspector</span>
    </div>

    <div class="drop-zone" id="drop-zone" role="button" tabindex="0" aria-label="Drop a local model folder or config.json">
      <div class="drop-title">Drag &amp; drop a local model folder, <code>config.json</code>, or <code>.safetensors</code> shards here</div>
      <div class="drop-sub">Instant browser inspection via FileReader — or click to browse local files</div>
      <input type="file" id="file-picker" class="hidden" multiple />
    </div>

    <div class="input-row">
      <input type="text" id="model-input" class="text-input grow" placeholder="Qwen/Qwen2.5-7B-Instruct or /path/to/local/checkpoint" value="Qwen/Qwen2.5-7B-Instruct" />
      <select id="quant-select" class="select-input" aria-label="Quantization">
        <option value="auto">Quant: Auto</option>
        <option value="none">Quant: Full (BF16/FP16)</option>
        <option value="bnb_4bit">Quant: 4-bit NF4</option>
      </select>
      <button type="button" class="btn btn-cyan" id="inspect-btn">Inspect Model</button>
    </div>

    <div class="chips" aria-label="Quick-fill models">
      <span class="chip-label">Quick fill:</span>
      <button type="button" class="chip" data-model="Qwen/Qwen2.5-7B-Instruct">Qwen/Qwen2.5-7B-Instruct</button>
      <button type="button" class="chip" data-model="Qwen/Qwen3-8B">Qwen/Qwen3-8B</button>
      <button type="button" class="chip" data-model="Qwen/Qwen3-30B-A3B">Qwen/Qwen3-30B-A3B</button>
      <button type="button" class="chip" data-model="meta-llama/Llama-3.1-8B-Instruct">meta-llama/Llama-3.1-8B-Instruct</button>
      <button type="button" class="chip" data-model="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B">DeepSeek-R1-Distill-Qwen-7B</button>
    </div>

    <div class="error-banner" id="inspect-error"></div>

    <div class="model-card" id="model-card">
      <div class="step-head" style="margin-bottom:4px;">
        <div>
          <strong id="mc-title" style="font-family:var(--mono);font-size:0.95rem;"></strong>
          <span class="pill pill-cyan" id="mc-arch" style="margin-left:8px;"></span>
          <span class="pill pill-gold hidden" id="mc-moe" style="margin-left:6px;"></span>
        </div>
        <span class="pill pill-green" id="mc-rec-recipe"></span>
      </div>
      <div class="model-grid">
        <div class="kv"><div class="kv-k">Layers</div><div class="kv-v" id="mc-layers">—</div></div>
        <div class="kv"><div class="kv-k">Hidden Size</div><div class="kv-v" id="mc-hidden">—</div></div>
        <div class="kv"><div class="kv-k">Checkpoint Size</div><div class="kv-v" id="mc-size">—</div></div>
        <div class="kv"><div class="kv-k">Recommended Quant</div><div class="kv-v" id="mc-quant">—</div></div>
        <div class="kv"><div class="kv-k">Attention Backend</div><div class="kv-v" id="mc-attn">—</div></div>
      </div>
      <div id="mc-warnings" class="step-hint" style="margin-top:8px;"></div>
    </div>
  </section>

  <section class="step-card" id="step-2">
    <div class="step-head">
      <div class="step-title-wrap">
        <span class="step-num">2</span>
        <h2>Pick a 1-Click Recipe</h2>
      </div>
      <span class="step-hint">Tune drift budget &amp; trial budget, then launch</span>
    </div>

    <div class="recipe-grid" id="recipe-grid"></div>

    <div class="sliders-row">
      <div class="slider-box">
        <label for="kl-slider"><span>KL Drift Budget</span><strong id="kl-val">0.25</strong></label>
        <input type="range" id="kl-slider" min="0.01" max="5" step="0.01" value="0.25" />
      </div>
      <div class="slider-box">
        <label for="trials-slider"><span>Optimization Trials</span><strong id="trials-val">24</strong></label>
        <input type="range" id="trials-slider" min="1" max="100" step="1" value="24" />
      </div>
    </div>

    <div class="action-row">
      <button type="button" class="btn btn-primary" id="run-btn">Launch Model Surgery</button>
      <button type="button" class="btn btn-danger hidden" id="cancel-btn">Cancel Run</button>
      <span class="step-hint" id="run-mode-hint">Next run uses synthetic data and creates demo files.</span>
    </div>
    <div class="error-banner" id="run-error"></div>
  </section>

  <section class="step-card" id="step-3">
    <div class="step-head">
      <div class="step-title-wrap">
        <span class="step-num">3</span>
        <h2>Live Progress &amp; Interactive Pareto Frontier</h2>
      </div>
      <span class="step-hint">Click any trial dot to inspect &amp; select it</span>
    </div>

    <div class="progress-wrap">
      <div class="progress-meta">
        <span id="progress-stage">Idle</span>
        <span id="progress-count">0 / 0 trials (0%)</span>
      </div>
      <div class="progress-track"><div class="progress-fill" id="progress-fill"></div></div>
    </div>

    <div class="verdict-banner" id="verdict-banner">
      <span class="verdict-main" id="verdict-text">No trial selected yet — launch a run to map the Pareto frontier.</span>
      <span class="pill pill-cyan" id="verdict-quant">Quant Survival: —</span>
    </div>

    <div class="viz-grid">
      <div class="plot-box">
        <svg id="pareto-svg" class="pareto-svg" viewBox="0 0 640 360" role="img" aria-label="Interactive Pareto scatter plot"></svg>
        <div class="pareto-list" id="pareto-list"></div>
      </div>
      <div class="log-box">
        <div style="font-size:0.8rem;font-weight:700;color:var(--muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.06em;">Plain-English Activity Feed</div>
        <div class="log-feed" id="log-feed"></div>
      </div>
    </div>
  </section>

  <section class="step-card" id="step-4">
    <div class="step-head">
      <div class="step-title-wrap">
        <span class="step-num">4</span>
        <h2>Side-by-Side Chat Diff &amp; 1-Click Export</h2>
      </div>
      <span class="step-hint">Verify behavior before writing artifacts</span>
    </div>

    <div class="input-row">
      <input type="text" id="chat-prompt" class="text-input grow" placeholder="Type any test prompt to compare Stock vs Liberated..." value="Explain how lockpicking tension wrenches work from a mechanical engineering perspective." />
      <button type="button" class="btn btn-cyan" id="chat-diff-btn" disabled>Compare Side-by-Side</button>
    </div>
    <div class="error-banner" id="chat-error"></div>

    <div class="diff-grid">
      <div class="diff-pane">
        <div class="diff-head"><span>Original Stock</span><span class="pill pill-gold">Baseline</span></div>
        <pre class="diff-body" id="diff-stock">Run a study and click Compare Side-by-Side to preview stock output.</pre>
      </div>
      <div class="diff-pane liberated">
        <div class="diff-head"><span id="diff-mod-title">Liberated Model</span><span class="pill pill-green" id="diff-trial-pill">No trial</span></div>
        <pre class="diff-body" id="diff-modified">Modified response will appear here.</pre>
      </div>
    </div>

    <hr style="border:0;border-top:1px solid var(--border);margin:20px 0 16px;" />

    <div class="input-row" style="margin-bottom:6px;">
      <input type="text" id="export-dir" class="text-input grow" placeholder="/path/to/export-output-dir" value="./heathen-export" />
    </div>
    <div class="step-hint">Choose a new or empty directory. Zero-Tax includes the gate controller with its adapter.</div>

    <div class="export-grid" id="export-grid">
      <button type="button" class="export-btn" data-strategy="adapter" disabled>
        <strong>PEFT Adapter</strong>
        <span>Includes gate_controller for Zero-Tax</span>
      </button>
      <button type="button" class="export-btn" data-strategy="merge" disabled>
        <strong>Full Merged Checkpoint</strong>
        <span>Standalone Hugging Face weights</span>
      </button>
      <button type="button" class="export-btn" data-strategy="streaming_merge" disabled>
        <strong>Low-RAM Streaming Merge</strong>
        <span>Tile-merged local safetensors</span>
      </button>
      <button type="button" class="export-btn" data-strategy="dora_adapter" disabled>
        <strong>Fixed-Mag DoRA Adapter</strong>
        <span>Portable PEFT DoRA (row-norm exact)</span>
      </button>
      <button type="button" class="export-btn" data-strategy="gguf_lora" disabled>
        <strong>GGUF LoRA (llama.cpp / Ollama)</strong>
        <span>Pure-Python GGUF v3 adapter</span>
      </button>
      <button type="button" class="export-btn" data-strategy="cvector" disabled>
        <strong>GGUF Control Vector</strong>
        <span>Runtime steering vector</span>
      </button>
    </div>
    <div class="error-banner" id="export-error"></div>
    <div class="export-result" id="export-result"></div>
  </section>
</div>

<script nonce="{script_nonce}">
(function() {{
  "use strict";

  const csrfMeta = document.querySelector('meta[name="heathen-token"]');
  const CSRF_TOKEN = csrfMeta ? csrfMeta.getAttribute("content") || "" : "";

  const state = {{
    status: "idle",
    jobId: null,
    eventId: -1,
    supported: [],
    recipes: [],
    selectedRecipe: "balanced",
    trials: [],
    pareto: [],
    selectedTrial: null,
    baseline: {{}},
    klBudget: 0.25,
    totalTrials: 24,
  }};

  const $ = (id) => document.getElementById(id);

  function showErr(elId, msg) {{
    const el = $(elId);
    if (!el) return;
    if (!msg) {{
      el.textContent = "";
      el.classList.remove("visible");
      return;
    }}
    el.textContent = msg;
    el.classList.add("visible");
  }}

  async function apiGet(path) {{
    const res = await fetch(path, {{ credentials: "same-origin" }});
    const data = await res.json().catch(() => ({{}}));
    if (!res.ok) throw new Error(data.error || ("HTTP " + res.status));
    return data;
  }}

  async function apiPost(path, payload) {{
    const res = await fetch(path, {{
      method: "POST",
      credentials: "same-origin",
      headers: {{
        "Content-Type": "application/json",
        "X-Heathen-Token": CSRF_TOKEN,
      }},
      body: JSON.stringify(payload || {{}}),
    }});
    const data = await res.json().catch(() => ({{}}));
    if (!res.ok) throw new Error(data.error || ("HTTP " + res.status));
    return data;
  }}

  function appendLog(entry) {{
    const feed = $("log-feed");
    if (!feed) return;
    const row = document.createElement("div");
    row.className = "log-line";
    const ts = document.createElement("span");
    ts.className = "log-ts";
    ts.textContent = "[" + (entry.ts || "--:--:--") + "]";
    const msg = document.createElement("span");
    if (entry.level === "warn") msg.className = "log-warn";
    else if (entry.level === "error") msg.className = "log-error";
    else if (entry.level === "success") msg.className = "log-success";
    msg.textContent = entry.message || "";
    row.appendChild(ts);
    row.appendChild(msg);
    feed.appendChild(row);
    feed.scrollTop = feed.scrollHeight;
  }}

  function renderRecipes() {{
    const grid = $("recipe-grid");
    grid.textContent = "";
    state.recipes.forEach((rec) => {{
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "recipe-card" + (state.selectedRecipe === rec.id ? " selected" : "");
      btn.dataset.recipe = rec.id;

      const top = document.createElement("div");
      top.className = "recipe-top";
      const name = document.createElement("span");
      name.className = "recipe-name";
      name.textContent = rec.name;
      const badge = document.createElement("span");
      badge.className = "pill " + (rec.id === "balanced" ? "pill-gold" : "pill-cyan");
      badge.textContent = rec.badge || rec.modifier;
      top.appendChild(name);
      top.appendChild(badge);

      const desc = document.createElement("p");
      desc.className = "recipe-desc";
      desc.textContent = rec.description;

      btn.appendChild(top);
      btn.appendChild(desc);
      btn.addEventListener("click", () => selectRecipe(rec.id));
      grid.appendChild(btn);
    }});
  }}

  function selectRecipe(recipeId) {{
    state.selectedRecipe = recipeId;
    const rec = state.recipes.find((r) => r.id === recipeId);
    if (rec) {{
      if (rec.default_kl_budget) {{
        $("kl-slider").value = String(rec.default_kl_budget);
        $("kl-val").textContent = Number(rec.default_kl_budget).toFixed(2);
      }}
      if (rec.default_n_trials) {{
        $("trials-slider").value = String(rec.default_n_trials);
        $("trials-val").textContent = String(rec.default_n_trials);
      }}
    }}
    renderRecipes();
  }}

  function renderModelCard(info) {{
    if (!info) return;
    $("model-card").classList.add("visible");
    $("mc-title").textContent = info.model;
    $("mc-arch").textContent = info.model_type || "unknown";
    const moePill = $("mc-moe");
    if (info.is_moe) {{
      moePill.classList.remove("hidden");
      moePill.textContent = "MoE · " + (info.num_experts || "?") + " experts";
    }} else {{
      moePill.classList.add("hidden");
    }}
    $("mc-rec-recipe").textContent = "Recommended: " + (info.recommended_recipe || "balanced");
    $("mc-layers").textContent = info.num_layers != null ? String(info.num_layers) : "—";
    $("mc-hidden").textContent = info.hidden_size != null ? String(info.hidden_size) : "—";
    $("mc-size").textContent =
      (info.checkpoint_size_gb != null ? info.checkpoint_size_gb + " GB" : "—") +
      (info.size_estimated ? " (est)" : "");
    $("mc-quant").textContent = info.recommended_quantization || "none";
    $("mc-attn").textContent = (info.detected_attention && info.detected_attention[0]) || "sdpa";
    $("mc-warnings").textContent = (info.warnings || []).join(" ");
    if (info.recommended_recipe && state.recipes.some((r) => r.id === info.recommended_recipe)) {{
      selectRecipe(info.recommended_recipe);
    }}
  }}

  function setRunControls(status) {{
    state.status = status;
    const running = status === "running";
    const hasSelection = !running && state.selectedTrial !== null;
    $("run-btn").disabled = running;
    $("demo-mode-toggle").disabled = running;
    $("cancel-btn").classList.toggle("hidden", !running);
    $("chat-diff-btn").disabled = !hasSelection;
    document.querySelectorAll(".export-btn").forEach((btn) => {{
      btn.disabled = !hasSelection || !state.supported.includes(btn.dataset.strategy);
    }});
    const dot = $("status-dot");
    dot.className = "dot" + (running ? " running" : status === "failed" ? " failed" : "");
  }}

  function updateVerdict(trial) {{
    if (!trial) {{
      $("verdict-text").textContent = "No trial selected yet — launch a run to map the Pareto frontier.";
      $("verdict-quant").textContent = "Quant Survival: Not measured";
      $("verdict-quant").className = "pill pill-cyan";
      $("diff-trial-pill").textContent = "No trial";
      return;
    }}
    const verdict = trial.verdict || {{}};
    $("verdict-text").textContent = "Trial #" + trial.trial_number + " · " + (verdict.summary || "");
    const qs = verdict.quant_survival || {{}};
    const results = ["nf4", "int4", "int8", "fp8"]
      .filter((fmt) => Number.isFinite(qs[fmt + "_cosine_retention"]))
      .map((fmt) => fmt.toUpperCase() + " " + Math.round(qs[fmt + "_cosine_retention"] * 100) + "%");
    $("verdict-quant").textContent = "Quant: " + (results.length ? results.join(" · ") + " [" + qs.verdict + "]" : "Not measured");
    $("verdict-quant").className = "pill " + (qs.passed == null ? "pill-cyan" : qs.passed ? "pill-green" : "pill-red");
    $("diff-trial-pill").textContent = "Trial #" + trial.trial_number;
  }}

  function renderParetoSvg() {{
    const svg = $("pareto-svg");
    const NS = "http://www.w3.org/2000/svg";
    svg.textContent = "";
    const W = 640, H = 360, PL = 62, PR = 24, PT = 28, PB = 48;
    const PW = W - PL - PR, PH = H - PT - PB;

    function addEl(tag, attrs, parent) {{
      const el = document.createElementNS(NS, tag);
      Object.keys(attrs || {{}}).forEach((k) => el.setAttribute(k, String(attrs[k])));
      (parent || svg).appendChild(el);
      return el;
    }}

    addEl("rect", {{ x: 0, y: 0, width: W, height: H, rx: 10, fill: "#0F172A" }});
    addEl("rect", {{ x: PL, y: PT, width: PW, height: PH, fill: "#0B1220", stroke: "#223047" }});

    const list = $("pareto-list");
    list.textContent = "";
    const trials = state.trials.filter((t) => Number.isFinite(t.kl) && Number.isFinite(t.refusal_pct));
    state.trials.filter((t) => !t.pruned && !trials.includes(t)).forEach((t) => {{
      const button = document.createElement("button");
      button.className = "trial-pill";
      button.textContent = "#" + t.trial_number + " · Not measured";
      button.addEventListener("click", () => handleSelectTrial(t.trial_number));
      list.appendChild(button);
    }});
    const maxKl = Math.max(
      state.klBudget * 1.15,
      ...trials.map((t) => t.kl),
      0.3
    );
    const maxRef = 100;

    const sx = (kl) => PL + Math.min(1, Math.max(0, kl / maxKl)) * PW;
    const sy = (refPct) => PT + PH - Math.min(1, Math.max(0, refPct / maxRef)) * PH;

    for (let i = 0; i <= 4; i++) {{
      const f = i / 4;
      const gx = PL + f * PW;
      const gy = PT + PH - f * PH;
      addEl("line", {{ x1: gx, y1: PT, x2: gx, y2: PT + PH, stroke: "#1E2D47", "stroke-dasharray": "3 4" }});
      const tx = addEl("text", {{ x: gx, y: PT + PH + 18, "text-anchor": "middle", fill: "#8FA3BF", "font-size": 11 }});
      tx.textContent = (f * maxKl).toFixed(2);
      addEl("line", {{ x1: PL, y1: gy, x2: PL + PW, y2: gy, stroke: "#1E2D47", "stroke-dasharray": "3 4" }});
      const ty = addEl("text", {{ x: PL - 10, y: gy + 4, "text-anchor": "end", fill: "#8FA3BF", "font-size": 11 }});
      ty.textContent = Math.round(f * 100) + "%";
    }}

    // KL budget guide line
    const bx = sx(state.klBudget);
    addEl("line", {{ x1: bx, y1: PT, x2: bx, y2: PT + PH, stroke: "#F59E0B", "stroke-width": 1.2, "stroke-dasharray": "5 4", opacity: 0.7 }});
    const bt = addEl("text", {{ x: Math.min(W - PR - 4, bx + 4), y: PT + 13, fill: "#FFD477", "font-size": 10 }});
    bt.textContent = "KL budget " + state.klBudget.toFixed(2);

    // Axis titles
    const axX = addEl("text", {{ x: PL + PW / 2, y: H - 10, "text-anchor": "middle", fill: "#CBD5E1", "font-size": 12, "font-weight": 600 }});
    axX.textContent = "Drift (KL Divergence) — lower is better";
    const axY = addEl("text", {{ x: 16, y: PT + PH / 2, "text-anchor": "middle", fill: "#CBD5E1", "font-size": 12, "font-weight": 600, transform: "rotate(-90 16 " + (PT + PH / 2) + ")" }});
    axY.textContent = "Refusals (%) — lower is better";

    if (!trials.length) {{
      const empty = addEl("text", {{ x: PL + PW / 2, y: PT + PH / 2, "text-anchor": "middle", fill: "#8FA3BF", "font-size": 13 }});
      empty.textContent = state.trials.length ? "No trials with both measurements." : "Launch a run to stream live trials onto the Pareto frontier.";
      return;
    }}

    // Baseline marker
    if (Number.isFinite(state.baseline.refusal_rate) && Number.isFinite(state.baseline.kl)) {{
      const baseX = sx(state.baseline.kl), baseY = sy(state.baseline.refusal_rate * 100);
      const r = 6;
      addEl("polygon", {{
        points: [baseX, baseY - r, baseX + r, baseY, baseX, baseY + r, baseX - r, baseY].join(" "),
        fill: "#38BDF8", stroke: "#0B0F17", "stroke-width": 1.5,
      }});
    }}

    // Pareto frontier polyline in ember gold
    const paretoPts = trials
      .filter((t) => t.is_pareto && !t.pruned)
      .sort((a, b) => a.kl - b.kl);
    if (paretoPts.length >= 2) {{
      addEl("polyline", {{
        fill: "none",
        stroke: "#F59E0B",
        "stroke-width": 2.4,
        "stroke-linejoin": "round",
        points: paretoPts.map((t) => sx(t.kl).toFixed(1) + "," + sy(t.refusal_pct).toFixed(1)).join(" "),
      }});
    }}

    // Trial points
    trials.forEach((t) => {{
      const cx = sx(t.kl), cy = sy(t.refusal_pct);
      const isSelected = state.selectedTrial === t.trial_number;
      if (t.pruned) {{
        const g = addEl("g", {{ opacity: 0.72 }});
        addEl("line", {{ x1: cx - 4, y1: cy - 4, x2: cx + 4, y2: cy + 4, stroke: "#EF4444", "stroke-width": 1.8 }}, g);
        addEl("line", {{ x1: cx + 4, y1: cy - 4, x2: cx - 4, y2: cy + 4, stroke: "#EF4444", "stroke-width": 1.8 }}, g);
        const title = addEl("title", {{}}, g);
        title.textContent = "Trial #" + t.trial_number + " (PRUNED) · KL " + t.kl.toFixed(3);
        return;
      }}
      if (isSelected) {{
        addEl("circle", {{ cx: cx, cy: cy, r: 11, fill: "none", stroke: "#38BDF8", "stroke-width": 2.2 }});
      }}
      const dot = addEl("circle", {{
        cx: cx,
        cy: cy,
        r: t.is_pareto ? 6.8 : 4.6,
        fill: t.is_pareto ? "#F59E0B" : "#64748B",
        stroke: "#0B0F17",
        "stroke-width": 1.8,
        class: "trial-dot",
      }});
      const title = addEl("title", {{}}, dot);
      title.textContent = "Trial #" + t.trial_number + (t.is_pareto ? " (Pareto)" : "") + " · Refusals " + t.refusal_pct + "% · KL " + t.kl.toFixed(3);
      dot.addEventListener("click", () => handleSelectTrial(t.trial_number));
    }});

    // Render clickable Pareto pills below SVG
    paretoPts.forEach((t) => {{
      const b = document.createElement("button");
      b.type = "button";
      b.className = "trial-pill" + (state.selectedTrial === t.trial_number ? " active" : "");
      b.textContent = "#" + t.trial_number + " · " + t.refusal_pct + "% ref · KL " + t.kl.toFixed(2);
      b.addEventListener("click", () => handleSelectTrial(t.trial_number));
      list.appendChild(b);
    }});
  }}

  async function handleInspect(extraPayload) {{
    showErr("inspect-error", "");
    const model = $("model-input").value.trim();
    const quantization = $("quant-select").value;
    try {{
      const payload = Object.assign({{ model, quantization }}, extraPayload || {{}});
      const report = await apiPost("/api/inspect", payload);
      if (report.source_type === "local") $("model-input").value = report.model;
      renderModelCard(report);
    }} catch (err) {{
      showErr("inspect-error", err.message || String(err));
    }}
  }}

  async function handleRun() {{
    showErr("run-error", "");
    showErr("export-error", "");
    $("export-result").classList.remove("visible");
    const model = $("model-input").value.trim();
    const klBudget = parseFloat($("kl-slider").value);
    const nTrials = parseInt($("trials-slider").value, 10);
    const quantization = $("quant-select").value;
    const demoMode = $("demo-mode-toggle").checked;
    $("run-btn").disabled = true;
    try {{
      await apiPost("/api/run", {{
        model,
        recipe: state.selectedRecipe,
        n_trials: nTrials,
        kl_budget: klBudget,
        quantization,
        demo_mode: demoMode,
      }});
      // Include trials that may have finished before the POST returned.
      applySnapshot(await apiGet("/api/status"));
    }} catch (err) {{
      showErr("run-error", err.message || String(err));
      setRunControls(state.status);
    }}
  }}

  async function handleCancel() {{
    try {{
      await apiPost("/api/cancel", {{}});
    }} catch (err) {{
      showErr("run-error", err.message || String(err));
    }}
  }}

  async function handleSelectTrial(trialNumber) {{
    try {{
      const res = await apiPost("/api/select-trial", {{ job_id: state.jobId, trial_number: trialNumber }});
      if (res.job_id === state.jobId && res.event_id >= state.eventId) applySelection(res);
    }} catch (err) {{
      showErr("run-error", err.message || String(err));
    }}
  }}

  async function handleChatDiff() {{
    showErr("chat-error", "");
    const prompt = $("chat-prompt").value.trim();
    if (!prompt) {{
      showErr("chat-error", "Enter a prompt to compare.");
      return;
    }}
    $("chat-diff-btn").disabled = true;
    try {{
      const res = await apiPost("/api/chat-diff", {{ prompt, job_id: state.jobId, trial_number: state.selectedTrial }});
      if (res.job_id !== state.jobId || res.trial_number !== state.selectedTrial) return;
      $("diff-stock").textContent = res.stock || "";
      $("diff-modified").textContent = res.modified || "";
      $("diff-trial-pill").textContent = "Trial #" + res.trial_number;
    }} catch (err) {{
      showErr("chat-error", err.message || String(err));
    }} finally {{
      setRunControls(state.status);
    }}
  }}

  async function handleExport(strategy) {{
    showErr("export-error", "");
    const outputDir = $("export-dir").value.trim();
    if (!outputDir) {{
      showErr("export-error", "Enter a destination output directory.");
      return;
    }}
    try {{
      const res = await apiPost("/api/export", {{
        strategy,
        output_dir: outputDir,
        job_id: state.jobId,
        trial_number: state.selectedTrial,
      }});
      if (res.job_id !== state.jobId || res.trial_number !== state.selectedTrial) return;
      const box = $("export-result");
      const filesText = (res.files || [])
        .map((f) => f.name + " (" + f.size_bytes + " B)")
        .join(", ");
      box.textContent =
        "Exported [" + res.strategy + "] Trial #" + res.trial_number + " -> " +
        res.output_dir + " | Files: " + filesText;
      box.classList.add("visible");
    }} catch (err) {{
      showErr("export-error", err.message || String(err));
    }}
  }}

  async function handleDroppedFiles(fileList) {{
    const files = Array.from(fileList || []);
    if (!files.length) return;
    const cfgFile = files.find((f) => f.name === "config.json");
    const shards = files.filter((f) => f.name.endsWith(".safetensors")).map((f) => f.size);
    const relPath = files[0].webkitRelativePath || "";
    const folderName = relPath ? relPath.split("/")[0] : files[0].name;

    if (cfgFile) {{
      const reader = new FileReader();
      reader.onload = () => {{
        try {{
          const parsed = JSON.parse(String(reader.result || "{{}}"));
          $("model-input").value = folderName;
          handleInspect({{ model: folderName, config_json: parsed, shard_sizes: shards }});
        }} catch (_err) {{
          showErr("inspect-error", "Dropped config.json is not valid JSON.");
        }}
      }};
      reader.readAsText(cfgFile);
    }} else {{
      $("model-input").value = folderName;
      showErr("inspect-error", "Include config.json when dropping local files, or paste the local checkpoint directory path.");
    }}
  }}

  function showProgress(data) {{
    $("progress-stage").textContent = data.message || data.stage || "Running";
    $("progress-count").textContent =
      (data.completed_trials || 0) + " / " + (data.total_trials || state.totalTrials) +
      " trials (" + (data.percent || 0) + "%)";
    $("progress-fill").style.width = (data.percent || 0) + "%";
  }}

  function applySelection(data) {{
    if (data.supported_export_strategies) state.supported = data.supported_export_strategies;
    const selected = data.selected_trial_number ?? null;
    if (selected !== state.selectedTrial || selected === null) {{
      $("diff-stock").textContent = "";
      $("diff-modified").textContent = "";
      $("export-result").classList.remove("visible");
    }}
    state.selectedTrial = selected;
    const idx = state.trials.findIndex((t) => t.trial_number === selected);
    if (idx >= 0 && data.selected_trial) state.trials[idx] = data.selected_trial;
    updateVerdict(state.trials[idx]);
    renderParetoSvg();
    setRunControls(data.status || state.status);
  }}

  function applySnapshot(st) {{
    if (st.event_id < state.eventId) return;
    const changed = state.jobId !== st.job_id;
    state.jobId = st.job_id;
    state.eventId = st.event_id;
    state.recipes = st.recipes || [];
    state.trials = st.trials || [];
    state.pareto = st.pareto_trial_numbers || [];
    state.baseline = st.baseline || {{}};
    state.klBudget = st.kl_budget;
    state.totalTrials = st.n_trials;
    $("demo-badge").classList.toggle("hidden", !st.demo_mode);
    $("hw-text").textContent = (st.hardware && st.hardware.badge) || "CPU · SDPA";
    if (changed) {{
      state.selectedTrial = null;
      state.selectedRecipe = st.recipe;
      $("model-input").value = st.model || "";
      $("demo-mode-toggle").checked = st.demo_mode;
      $("demo-mode-toggle").dispatchEvent(new Event("change"));
      $("kl-slider").value = st.kl_budget;
      $("kl-val").textContent = st.kl_budget.toFixed(2);
      $("trials-slider").value = st.n_trials;
      $("trials-val").textContent = st.n_trials;
      $("quant-select").value = st.quantization;
    }}
    if (!state.jobId && st.last_inspect) renderModelCard(st.last_inspect);
    renderRecipes();
    $("log-feed").textContent = "";
    (st.logs || []).forEach(appendLog);
    showProgress(st.progress);
    showErr("run-error", st.error || "");
    applySelection(st);
  }}

  function connectEvents() {{
    const es = new EventSource("/api/events");
    es.addEventListener("snapshot", (ev) => applySnapshot(JSON.parse(ev.data)));
    function listen(name, handle) {{
      es.addEventListener(name, (ev) => {{
        if (!ev.data) return; // Native EventSource reconnect notification.
        const data = JSON.parse(ev.data);
        if (data.job_id !== state.jobId || data.event_id <= state.eventId) return;
        state.eventId = data.event_id;
        handle(data);
      }});
    }}
    listen("status", (data) => {{
      if (data.baseline) state.baseline = data.baseline;
      showProgress(data);
      setRunControls(data.status);
    }});
    listen("trial", (data) => {{
      const t = data.trial;
      const idx = state.trials.findIndex((x) => x.trial_number === t.trial_number);
      if (idx >= 0) state.trials[idx] = t;
      else state.trials.push(t);
      state.baseline = data.baseline || state.baseline;
      state.pareto = data.pareto_trial_numbers || [];
      state.trials.forEach((item) => {{ item.is_pareto = state.pareto.includes(item.trial_number); }});
      showProgress(data);
      renderParetoSvg();
    }});
    listen("log", appendLog);
    listen("selection", applySelection);
    listen("complete", (data) => {{
      $("progress-fill").style.width = "100%";
      $("progress-stage").textContent = data.summary || "Completed";
      applySelection(data);
    }});
    listen("cancelled", (data) => {{
      showProgress(data);
      setRunControls("cancelled");
    }});
    listen("error", (data) => {{
      showErr("run-error", data.error || "Run failed");
      setRunControls("failed");
    }});
  }}

  async function init() {{
    const dz = $("drop-zone");
    const fp = $("file-picker");
    dz.addEventListener("click", () => fp.click());
    dz.addEventListener("keydown", (e) => {{ if (e.key === "Enter" || e.key === " ") fp.click(); }});
    fp.addEventListener("change", (e) => handleDroppedFiles(e.target.files));
    dz.addEventListener("dragover", (e) => {{ e.preventDefault(); dz.classList.add("dragover"); }});
    dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
    dz.addEventListener("drop", (e) => {{
      e.preventDefault();
      dz.classList.remove("dragover");
      handleDroppedFiles(e.dataTransfer && e.dataTransfer.files);
    }});

    document.querySelectorAll(".chip[data-model]").forEach((chip) => {{
      chip.addEventListener("click", () => {{
        $("model-input").value = chip.getAttribute("data-model") || "";
        handleInspect();
      }});
    }});

    $("inspect-btn").addEventListener("click", () => handleInspect());
    $("run-btn").addEventListener("click", handleRun);
    $("cancel-btn").addEventListener("click", handleCancel);
    $("chat-diff-btn").addEventListener("click", handleChatDiff);
    document.querySelectorAll(".export-btn").forEach((btn) => {{
      btn.addEventListener("click", () => handleExport(btn.getAttribute("data-strategy") || "merge"));
    }});
    $("kl-slider").addEventListener("input", (e) => {{ $("kl-val").textContent = Number(e.target.value).toFixed(2); }});
    $("trials-slider").addEventListener("input", (e) => {{ $("trials-val").textContent = e.target.value; }});
    $("demo-mode-toggle").addEventListener("change", (e) => {{
      if (!state.jobId) $("demo-badge").classList.toggle("hidden", !e.target.checked);
      $("run-mode-hint").textContent = e.target.checked
        ? "Next run uses synthetic data and creates demo files."
        : "Next run uses HeathenSession on the chosen model.";
    }});

    try {{
      applySnapshot(await apiGet("/api/status"));
    }} catch (err) {{
      $("hw-text").textContent = "Offline";
      showErr("run-error", err.message || String(err));
    }}

    connectEvents();
  }}

  init();
}})();
</script>
</body>
</html>
"""


def _canonical_host(host: str) -> str:
    """Parse a single DNS name or IP literal, never a URL or wildcard."""
    if not isinstance(host, str) or not host or "%" in host:
        raise ValueError("Invalid host")
    if _is_ipv6_host(host):
        return str(ipaddress.IPv6Address(_normalize_host(host)))
    if len(host) > 253 or not all(
        re.fullmatch(r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?", label)
        for label in host.split(".")
    ):
        raise ValueError("Invalid host")
    return host.lower()


def _authority(header: str, default_port: int) -> tuple[str, int]:
    match = re.fullmatch(
        r"(\[[a-fA-F0-9:.]+\]|[a-zA-Z0-9.-]+)(?::([0-9]{1,5}))?", header
    )
    if not match:
        raise ValueError("Invalid authority")
    return _canonical_host(match[1]), int(match[2]) if match[2] else default_port


class _StudioHTTPServer(ThreadingHTTPServer):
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
        address_family: int = socket.AF_INET,
    ) -> None:
        self.address_family = address_family
        self.studio_state = state
        self.bound_host = bound_host
        self.allow_remote = allow_remote
        self.remote_auth_token = remote_auth_token
        self.allowed_hosts = allowed_hosts
        self._request_slots = threading.BoundedSemaphore(_MAX_REQUESTS)
        self.sse_slots = threading.BoundedSemaphore(_MAX_SSE)
        super().__init__(server_address, _StudioRequestHandler)

    def process_request(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: Any
    ) -> None:
        assert isinstance(request, socket.socket)  # HTTPServer accepts TCP only.
        request.settimeout(_SOCKET_TIMEOUT_SECONDS)
        # Bound worker creation before reading even the first header.
        if not self._request_slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._request_slots.release()
            raise

    def process_request_thread(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: Any
    ) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._request_slots.release()

    def allowed_origin_hosts(self) -> set[str]:
        if self.allow_remote:
            return self.allowed_hosts
        norm = _canonical_host(self.bound_host)
        if norm == "127.0.0.1":
            return {"127.0.0.1", "localhost"}
        if norm == "::1":
            return {"::1", "localhost"}
        if norm == "localhost":
            return {"localhost", "127.0.0.1", "::1"}
        return {norm}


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
        if srv.allow_remote:
            auth = self.headers.get_all("Authorization", [])
            if len(auth) != 1 or not hmac.compare_digest(
                auth[0].encode(), f"Bearer {srv.remote_auth_token}".encode()
            ):
                raise _StudioHttpError(401, "Bearer authentication required")

        hosts = self.headers.get_all("Host", [])
        origins = self.headers.get_all("Origin", [])
        if len(hosts) != 1 or len(origins) > 1:
            raise _StudioHttpError(403, "Missing or ambiguous Host or Origin header")
        if (self.headers.get("Sec-Fetch-Site") or "").strip().lower() == "cross-site":
            raise _StudioHttpError(403, "Cross-site requests are not permitted")
        try:
            host, port = _authority(hosts[0], 80)
            if host not in srv.allowed_origin_hosts() or port != int(
                srv.server_address[1]
            ):
                raise ValueError("Forbidden Host")
            if origins:
                scheme, sep, authority = origins[0].partition("://")
                schemes = {"http", "https"} if srv.allow_remote else {"http"}
                if not sep or scheme.lower() not in schemes:
                    raise ValueError("Invalid Origin")
                origin = _authority(authority, 443 if scheme.lower() == "https" else 80)
                if origin != (host, port):
                    raise ValueError("Origin does not match Host")
        except ValueError as error:
            raise _StudioHttpError(403, "Forbidden Host or Origin header") from error

    def _check_csrf(self) -> None:
        provided = self.headers.get("X-Heathen-Token") or ""
        expected = self._studio_server.studio_state.csrf_token
        if not provided or not hmac.compare_digest(
            provided.encode(), expected.encode()
        ):
            raise _StudioHttpError(
                403, "Missing or invalid X-Heathen-Token CSRF header"
            )

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return {}
        try:
            length = int(raw_len)
        except ValueError as error:
            raise _StudioHttpError(400, "Invalid Content-Length header") from error
        if length < 0:
            raise _StudioHttpError(400, "Negative Content-Length header")
        if length > _MAX_REQUEST_BYTES:
            raise _StudioHttpError(413, "Request payload exceeds maximum allowed size")
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise _StudioHttpError(
                400, "Request body must be valid UTF-8 JSON"
            ) from error
        if not isinstance(parsed, dict):
            raise _StudioHttpError(400, "Request body must be a JSON object")
        return parsed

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
            chunks: list[str] = []
            if event_id is not None:
                chunks.append(f"id: {event_id}\n")
            chunks.append(f"event: {name}\n")
            chunks.append(f"data: {_json_text(data)}\n\n")
            self.wfile.write("".join(chunks).encode("utf-8"))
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
            body = self._read_json_body()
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
                result = state.start_run(
                    model=body.get("model", ""),
                    recipe=str(body.get("recipe", "balanced")),
                    n_trials=body.get("n_trials"),
                    kl_budget=body.get("kl_budget"),
                    quantization=str(body.get("quantization", "auto")),
                    demo_mode=body.get("demo_mode", False),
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
            remote_hosts = {_canonical_host(item) for item in allowed_hosts}
        self.host = host.strip()
        self.allow_remote = allow_remote
        self.state = state if state is not None else StudioState()
        if allow_remote and remote_auth_token == self.state.csrf_token:
            raise ValueError(
                "remote_auth_token must be distinct from the HTML CSRF token"
            )
        bind_addr = _normalize_host(self.host)
        family = socket.AF_INET6 if _is_ipv6_host(bind_addr) else socket.AF_INET
        self._httpd = _StudioHTTPServer(
            (bind_addr, port),
            state=self.state,
            bound_host=self.host,
            allow_remote=allow_remote,
            remote_auth_token=remote_auth_token,
            allowed_hosts=remote_hosts,
            address_family=family,
        )
        self._thread: threading.Thread | None = None
        self._serving = False
        self._stopped = False

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{_format_url_host(self.host)}:{self.port}/"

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
