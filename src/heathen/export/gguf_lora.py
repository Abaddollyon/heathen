# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Pure-Python writer and reader for llama.cpp GGUF v3 LoRA adapters.

Implements the binary GGUF v3 adapter specification used by llama.cpp's
``convert_lora_to_gguf.py`` and ``src/llama-adapter.cpp`` with zero C++ or
external gguf-py dependencies. Supports FP32 and FP16 tensor storage,
heterogeneous per-module scaling absorption into ``lora_b``, and direct
fixed-magnitude SVD-refit LoRA export.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import struct
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import bitsandbytes.functional as BNB_F
import numpy as np
import torch
import torch.linalg as LA
from peft import PeftModel
from torch import Tensor

import heathen

from ..contracts import TargetEdit
from .dora_export import _pad_rank, _truncated_svd

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

KEY_ARCHITECTURE = "general.architecture"
KEY_TYPE = "general.type"
KEY_NAME = "general.name"
KEY_ALIGNMENT = "general.alignment"
KEY_ADAPTER_TYPE = "adapter.type"
KEY_LORA_ALPHA = "adapter.lora.alpha"
KEY_HEATHEN_VERSION = "heathen.version"
KEY_SOURCE_MODEL = "heathen.source_model"
KEY_FIXED_MAGNITUDE_REFIT = "heathen.fixed_magnitude_refit"

_GGML_TYPE_F32 = 0
_GGML_TYPE_F16 = 1

_DTYPE_TO_GGML: dict[str, tuple[int, str, torch.dtype, int]] = {
    "f32": (_GGML_TYPE_F32, "<f4", torch.float32, 4),
    "f16": (_GGML_TYPE_F16, "<f2", torch.float16, 2),
}
_GGML_TO_NUMPY: dict[int, tuple[str, int]] = {
    _GGML_TYPE_F32: ("<f4", 4),
    _GGML_TYPE_F16: ("<f2", 2),
}

_GGUF_TYPE_UINT8 = 0
_GGUF_TYPE_INT8 = 1
_GGUF_TYPE_UINT16 = 2
_GGUF_TYPE_INT16 = 3
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_BOOL = 7
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGUF_TYPE_UINT64 = 10
_GGUF_TYPE_INT64 = 11
_GGUF_TYPE_FLOAT64 = 12

_GGUF_SCALAR_FORMATS: dict[int, str] = {
    _GGUF_TYPE_UINT8: "<B",
    _GGUF_TYPE_INT8: "<b",
    _GGUF_TYPE_UINT16: "<H",
    _GGUF_TYPE_INT16: "<h",
    _GGUF_TYPE_UINT32: "<I",
    _GGUF_TYPE_INT32: "<i",
    _GGUF_TYPE_FLOAT32: "<f",
    _GGUF_TYPE_BOOL: "<?",
    _GGUF_TYPE_UINT64: "<Q",
    _GGUF_TYPE_INT64: "<q",
    _GGUF_TYPE_FLOAT64: "<d",
}

_ARCH_ALIASES: dict[str, str] = {
    "llama": "llama",
    "llama4": "llama4",
    "llama4_text": "llama4",
    "qwen2": "qwen2",
    "qwen2_moe": "qwen2moe",
    "qwen2_vl": "qwen2vl",
    "qwen3": "qwen3",
    "qwen3_moe": "qwen3moe",
    "qwen3_next": "qwen3next",
    "gemma": "gemma",
    "gemma2": "gemma2",
    "gemma3": "gemma3",
    "gemma3_text": "gemma3",
    "gemma4": "gemma4",
    "gemma4_text": "gemma4",
    "mistral": "mistral",
    "mistral3": "mistral3",
    "mistral4": "mistral4",
    "mixtral": "llama",
    "deepseek": "deepseek",
    "deepseek2": "deepseek2",
    "deepseek_v2": "deepseek2",
    "deepseek_v3": "deepseek2",
    "phi": "phi2",
    "phi2": "phi2",
    "phi3": "phi3",
    "phimoe": "phimoe",
    "gpt_neox": "gptneox",
    "gptneox": "gptneox",
    "gpt2": "gpt2",
    "gptj": "gptj",
    "gpt_j": "gptj",
    "gpt_bigcode": "starcoder",
    "starcoder2": "starcoder2",
    "falcon": "falcon",
    "internlm2": "internlm2",
    "cohere": "command-r",
    "cohere2": "cohere2",
    "olmo": "olmo",
    "olmo2": "olmo2",
    "baichuan": "baichuan",
    "granite": "granite",
    "granitemoe": "granitemoe",
    "smollm3": "smollm3",
}

_LAYER_SUBPATH_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.(.+)$")
_EXPERT_SUBPATH_RE = re.compile(
    r"^(?:mlp|feed_forward|block_sparse_moe|moe)\.experts\.(\d+)\.([^.]+)$"
)

_BLOCK_SUBPATH_TO_GGUF: dict[str, str] = {
    # Attention output projections
    "self_attn.o_proj": "attn_output.weight",
    "attn.o_proj": "attn_output.weight",
    "attention.wo": "attn_output.weight",
    "attention.dense": "attn_output.weight",
    "self_attn.dense": "attn_output.weight",
    "self_attention.dense": "attn_output.weight",
    "self_attn.out_proj": "attn_output.weight",
    "self_attn.o_b_proj": "attn_output.weight",
    "attention.o_proj": "attn_output.weight",
    "attn.c_proj": "attn_output.weight",
    # Attention Q/K/V projections
    "self_attn.q_proj": "attn_q.weight",
    "attn.q_proj": "attn_q.weight",
    "attention.wq": "attn_q.weight",
    "attention.q_proj": "attn_q.weight",
    "self_attn.k_proj": "attn_k.weight",
    "attn.k_proj": "attn_k.weight",
    "attention.wk": "attn_k.weight",
    "attention.k_proj": "attn_k.weight",
    "self_attn.v_proj": "attn_v.weight",
    "attn.v_proj": "attn_v.weight",
    "attention.wv": "attn_v.weight",
    "attention.v_proj": "attn_v.weight",
    "self_attn.qkv_proj": "attn_qkv.weight",
    "attention.query_key_value": "attn_qkv.weight",
    "attn.c_attn": "attn_qkv.weight",
    # MLP down projections
    "mlp.down_proj": "ffn_down.weight",
    "feed_forward.w2": "ffn_down.weight",
    "feed_forward.down_proj": "ffn_down.weight",
    "mlp.c_proj": "ffn_down.weight",
    "mlp.dense_4h_to_h": "ffn_down.weight",
    "mlp.w2": "ffn_down.weight",
    "mlp.fc2": "ffn_down.weight",
    # MLP gate / up projections
    "mlp.gate_proj": "ffn_gate.weight",
    "feed_forward.w1": "ffn_gate.weight",
    "feed_forward.gate_proj": "ffn_gate.weight",
    "mlp.w1": "ffn_gate.weight",
    "mlp.up_proj": "ffn_up.weight",
    "feed_forward.w3": "ffn_up.weight",
    "feed_forward.up_proj": "ffn_up.weight",
    "mlp.w3": "ffn_up.weight",
    "mlp.dense_h_to_4h": "ffn_up.weight",
    "mlp.c_fc": "ffn_up.weight",
    "mlp.fc1": "ffn_up.weight",
    "mlp.gate_up_proj": "ffn_gate_up.weight",
    # Shared MoE experts
    "mlp.shared_expert.down_proj": "ffn_down_shexp.weight",
    "mlp.shared_experts.down_proj": "ffn_down_shexp.weight",
    "feed_forward.shared_expert.down_proj": "ffn_down_shexp.weight",
    "feed_forward.shared_experts.down_proj": "ffn_down_shexp.weight",
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp.weight",
    "mlp.shared_experts.gate_proj": "ffn_gate_shexp.weight",
    "mlp.shared_expert.up_proj": "ffn_up_shexp.weight",
    "mlp.shared_experts.up_proj": "ffn_up_shexp.weight",
}

_EXPERT_LEAF_TO_GGUF: dict[str, str] = {
    "down_proj": "ffn_down",
    "w2": "ffn_down",
    "gate_proj": "ffn_gate",
    "w1": "ffn_gate",
    "up_proj": "ffn_up",
    "w3": "ffn_up",
}

_TOP_LEVEL_TO_GGUF: dict[str, str] = {
    "embed_tokens": "token_embd.weight",
    "wte": "token_embd.weight",
    "embed_in": "token_embd.weight",
    "lm_head": "output.weight",
    "embed_out": "output.weight",
}

_RESERVED_METADATA_KEYS = frozenset(
    {
        KEY_ARCHITECTURE,
        KEY_TYPE,
        KEY_ADAPTER_TYPE,
        KEY_LORA_ALPHA,
        KEY_HEATHEN_VERSION,
        KEY_FIXED_MAGNITUDE_REFIT,
    }
)


@dataclass(frozen=True)
class LoRALayerSpec:
    """Single linear module's LoRA weights and optional fixed-magnitude refit inputs."""

    module_name: str
    lora_a: Tensor
    lora_b: Tensor
    scaling: float = 1.0
    row_scale: Tensor | None = None
    base_weight: Tensor | None = None
    refit_rank: int | None = None


@dataclass(frozen=True)
class GGUFLoRAManifest:
    """Summary of an exported llama.cpp GGUF v3 LoRA adapter."""

    path: Path
    architecture: str
    alpha: float
    rank: int
    dtype: str
    tensor_count: int
    mapped_modules: dict[str, str]
    skipped_modules: list[str]
    max_refit_rel_error: float
    file_size: int = 0
    sha256: str = ""


def normalize_gguf_architecture(model_type: str) -> str:
    """Normalize a HuggingFace ``model_type`` string to a llama.cpp architecture key."""
    cleaned = model_type.strip().lower().replace("-", "_")
    if not cleaned:
        raise ValueError("GGUF architecture must not be empty")
    return _ARCH_ALIASES.get(cleaned, cleaned)


def _strip_peft_and_weight(module_name: str) -> str:
    name = module_name.strip()
    while name.startswith("base_model.model."):
        name = name.removeprefix("base_model.model.")
    for suffix in (".lora_A.weight", ".lora_B.weight", ".lora_A", ".lora_B", ".weight"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name


def hf_module_to_gguf_tensor_name(
    module_name: str,
    *,
    overrides: Mapping[str, str] | None = None,
) -> str | None:
    """Map a HuggingFace linear module path to its canonical llama.cpp GGUF base name.

    Returns ``None`` if the module path is unrecognized and not covered by ``overrides``.
    """
    if not module_name or not module_name.strip():
        return None

    canonical = _strip_peft_and_weight(module_name)
    if overrides is not None:
        for candidate in (module_name, canonical, f"{canonical}.weight"):
            if candidate in overrides:
                target = overrides[candidate].strip()
                if not target:
                    raise ValueError(
                        f"Empty GGUF tensor override for module {module_name!r}"
                    )
                return target

    match = _LAYER_SUBPATH_RE.search(canonical)
    if match is not None:
        layer_idx = int(match.group(1))
        subpath = match.group(2)
        if subpath in _BLOCK_SUBPATH_TO_GGUF:
            return f"blk.{layer_idx}.{_BLOCK_SUBPATH_TO_GGUF[subpath]}"

        expert_match = _EXPERT_SUBPATH_RE.fullmatch(subpath)
        if expert_match is not None:
            expert_idx = int(expert_match.group(1))
            leaf = expert_match.group(2)
            gguf_prefix = _EXPERT_LEAF_TO_GGUF.get(leaf)
            if gguf_prefix is not None:
                return f"blk.{layer_idx}.{gguf_prefix}.{expert_idx}.weight"
        return None

    leaf = canonical.rsplit(".", 1)[-1]
    return _TOP_LEVEL_TO_GGUF.get(leaf)


def _align(offset: int, alignment: int) -> int:
    return offset + (-offset % alignment)


def _pack_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _pack_kv_entry(key: str, value: Any, *, force_type: int | None = None) -> bytes:
    if not key:
        raise ValueError("GGUF metadata key must not be empty")

    if force_type is not None:
        if force_type == _GGUF_TYPE_STRING:
            return (
                _pack_string(key)
                + struct.pack("<I", _GGUF_TYPE_STRING)
                + _pack_string(str(value))
            )
        if force_type == _GGUF_TYPE_FLOAT32:
            fval = float(value)
            if not math.isfinite(fval):
                raise ValueError(f"GGUF metadata {key!r} must be finite, got {value!r}")
            return _pack_string(key) + struct.pack("<If", _GGUF_TYPE_FLOAT32, fval)
        if force_type == _GGUF_TYPE_BOOL:
            return _pack_string(key) + struct.pack("<I?", _GGUF_TYPE_BOOL, bool(value))
        fmt = _GGUF_SCALAR_FORMATS.get(force_type)
        if fmt is None:
            raise ValueError(f"Unsupported forced GGUF type {force_type} for {key!r}")
        return (
            _pack_string(key) + struct.pack("<I", force_type) + struct.pack(fmt, value)
        )

    if isinstance(value, bool):
        return _pack_string(key) + struct.pack("<I?", _GGUF_TYPE_BOOL, value)
    if isinstance(value, str):
        return (
            _pack_string(key)
            + struct.pack("<I", _GGUF_TYPE_STRING)
            + _pack_string(value)
        )
    if isinstance(value, int):
        if -(2**31) <= value < 2**31:
            return _pack_string(key) + struct.pack("<Ii", _GGUF_TYPE_INT32, value)
        if -(2**63) <= value < 2**63:
            return _pack_string(key) + struct.pack("<Iq", _GGUF_TYPE_INT64, value)
        raise ValueError(f"Integer metadata {key!r} out of signed 64-bit range")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Float metadata {key!r} must be finite, got {value!r}")
        return _pack_string(key) + struct.pack("<If", _GGUF_TYPE_FLOAT32, value)
    if isinstance(value, (list, tuple)):
        if not value:
            return _pack_string(key) + struct.pack(
                "<IIQ", _GGUF_TYPE_ARRAY, _GGUF_TYPE_STRING, 0
            )
        first = value[0]
        if isinstance(first, bool):
            elem_type, elem_fmt = _GGUF_TYPE_BOOL, "<?"
        elif isinstance(first, str):
            elem_type, elem_fmt = _GGUF_TYPE_STRING, ""
        elif isinstance(first, int):
            elem_type, elem_fmt = _GGUF_TYPE_INT64, "<q"
        elif isinstance(first, float):
            elem_type, elem_fmt = _GGUF_TYPE_FLOAT32, "<f"
        else:
            raise TypeError(
                f"Unsupported GGUF array element type {type(first).__name__} for {key!r}"
            )
        body = bytearray(
            _pack_string(key)
            + struct.pack("<IIQ", _GGUF_TYPE_ARRAY, elem_type, len(value))
        )
        for item in value:
            if elem_type == _GGUF_TYPE_STRING:
                if not isinstance(item, str):
                    raise TypeError(f"Mixed array element types for metadata {key!r}")
                body += _pack_string(item)
            elif elem_type == _GGUF_TYPE_BOOL:
                if not isinstance(item, bool):
                    raise TypeError(f"Mixed array element types for metadata {key!r}")
                body += struct.pack(elem_fmt, item)
            elif elem_type == _GGUF_TYPE_INT64:
                if isinstance(item, bool) or not isinstance(item, int):
                    raise TypeError(f"Mixed array element types for metadata {key!r}")
                body += struct.pack(elem_fmt, item)
            else:
                if isinstance(item, bool) or not isinstance(item, (int, float)):
                    raise TypeError(f"Mixed array element types for metadata {key!r}")
                if not math.isfinite(float(item)):
                    raise ValueError(f"Non-finite array element for metadata {key!r}")
                body += struct.pack(elem_fmt, float(item))
        return bytes(body)

    raise TypeError(
        f"Unsupported GGUF metadata value type {type(value).__name__} for {key!r}"
    )


def _coerce_layer_specs(
    adapter_layers: Sequence[LoRALayerSpec | TargetEdit] | Mapping[str, Any],
) -> list[LoRALayerSpec]:
    specs: list[LoRALayerSpec] = []
    if isinstance(adapter_layers, Mapping):
        for module_name, entry in adapter_layers.items():
            if isinstance(entry, LoRALayerSpec):
                specs.append(entry)
            elif isinstance(entry, Mapping):
                lora_a = entry.get("lora_a", entry.get("lora_A"))
                lora_b = entry.get("lora_b", entry.get("lora_B"))
                if not isinstance(lora_a, Tensor) or not isinstance(lora_b, Tensor):
                    raise TypeError(
                        f"Layer {module_name!r} requires Tensor 'lora_a' and 'lora_b'"
                    )
                specs.append(
                    LoRALayerSpec(
                        module_name=str(module_name),
                        lora_a=lora_a,
                        lora_b=lora_b,
                        scaling=float(entry.get("scaling", 1.0)),
                        row_scale=entry.get("row_scale"),
                        base_weight=entry.get("base_weight"),
                        refit_rank=entry.get("refit_rank"),
                    )
                )
            elif isinstance(entry, tuple) and len(entry) in (2, 3):
                lora_a = entry[0]
                lora_b = entry[1]
                scaling = float(entry[2]) if len(entry) == 3 else 1.0
                if not isinstance(lora_a, Tensor) or not isinstance(lora_b, Tensor):
                    raise TypeError(
                        f"Layer {module_name!r} tuple must contain (lora_a, lora_b[, scaling])"
                    )
                specs.append(
                    LoRALayerSpec(
                        module_name=str(module_name),
                        lora_a=lora_a,
                        lora_b=lora_b,
                        scaling=scaling,
                    )
                )
            else:
                raise TypeError(
                    f"Unsupported adapter layer specification for {module_name!r}: {type(entry).__name__}"
                )
        return specs

    for item in adapter_layers:
        if isinstance(item, LoRALayerSpec):
            specs.append(item)
        elif isinstance(item, TargetEdit):
            if not item.active:
                continue
            if item.mode == "fixed_magnitude":
                raise ValueError(
                    f"TargetEdit {item.base_weight_key!r} uses fixed_magnitude mode; "
                    "pass a LoRALayerSpec with row_scale and base_weight or use export_peft_to_gguf_lora"
                )
            specs.append(
                LoRALayerSpec(
                    module_name=item.module_name,
                    lora_a=item.lora_A,
                    lora_b=item.lora_B,
                    scaling=item.scaling,
                )
            )
        else:
            raise TypeError(
                f"Expected LoRALayerSpec or TargetEdit, got {type(item).__name__}"
            )
    return specs


def _is_nontrivial_row_scale(row_scale: Tensor | None) -> bool:
    if row_scale is None:
        return False
    s = row_scale.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    if not torch.isfinite(s).all():
        raise ValueError("row_scale must contain only finite values")
    return not bool(torch.allclose(s, torch.ones_like(s), rtol=0.0, atol=1e-7))


def _prepare_layer_tensors(
    spec: LoRALayerSpec,
    *,
    svd_seed: int = 0,
) -> tuple[Tensor, Tensor, float, Tensor | None]:
    """Validate shapes/values and run fixed-magnitude SVD refit when row_scale != 1.

    Returns ``(A_f64, B_f64, effective_scaling, exact_refit_delta_or_none)``.
    """
    A = spec.lora_a.detach().to(device="cpu", dtype=torch.float64)
    B = spec.lora_b.detach().to(device="cpu", dtype=torch.float64)
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError(
            f"Layer {spec.module_name!r} expects 2D lora_a and lora_b, "
            f"got {tuple(A.shape)} and {tuple(B.shape)}"
        )
    rank, d_in = int(A.shape[0]), int(A.shape[1])
    d_out, b_rank = int(B.shape[0]), int(B.shape[1])
    if rank == 0 or d_in == 0 or d_out == 0 or rank != b_rank:
        raise ValueError(
            f"Incompatible LoRA shapes for {spec.module_name!r}: "
            f"lora_a={tuple(A.shape)}, lora_b={tuple(B.shape)}"
        )
    if not (torch.isfinite(A).all() and torch.isfinite(B).all()):
        raise ValueError(f"Non-finite LoRA factors for {spec.module_name!r}")
    if not math.isfinite(spec.scaling):
        raise ValueError(
            f"Non-finite LoRA scaling {spec.scaling!r} for {spec.module_name!r}"
        )

    if not _is_nontrivial_row_scale(spec.row_scale):
        return A, B, float(spec.scaling), None

    assert spec.row_scale is not None
    if spec.base_weight is None:
        raise ValueError(
            f"Layer {spec.module_name!r} has non-unit row_scale and requires base_weight for SVD refit"
        )
    W = spec.base_weight.detach().to(device="cpu", dtype=torch.float64)
    if tuple(W.shape) != (d_out, d_in):
        raise ValueError(
            f"base_weight shape mismatch for {spec.module_name!r}: "
            f"expected {(d_out, d_in)}, got {tuple(W.shape)}"
        )
    if not torch.isfinite(W).all():
        raise ValueError(f"Non-finite base_weight for {spec.module_name!r}")

    s = spec.row_scale.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    if int(s.numel()) != d_out:
        raise ValueError(
            f"row_scale length mismatch for {spec.module_name!r}: "
            f"expected {d_out}, got {int(s.numel())}"
        )

    target_rank = spec.refit_rank if spec.refit_rank is not None else rank
    if target_rank < 1:
        raise ValueError(
            f"refit_rank must be positive for {spec.module_name!r}, got {target_rank}"
        )

    # Exact fixed-magnitude weight delta: D = diag(s) (W + scaling * B @ A) - W.
    exact_delta = s.unsqueeze(1) * (W + float(spec.scaling) * (B @ A)) - W
    svd_k = min(target_rank, min(d_out, d_in))
    refit_a, refit_b = _truncated_svd(exact_delta, svd_k, seed=svd_seed)
    if target_rank > svd_k:
        refit_a, refit_b = _pad_rank(refit_a, refit_b, target_rank)
    return refit_a, refit_b, 1.0, exact_delta


@torch.no_grad()
def write_gguf_lora(
    adapter_layers: Sequence[LoRALayerSpec | TargetEdit] | Mapping[str, Any],
    output_path: Path | str,
    *,
    architecture: str,
    alpha: float | None = None,
    dtype: Literal["f32", "f16"] = "f16",
    name_overrides: Mapping[str, str] | None = None,
    skip_unmapped: bool = False,
    metadata: Mapping[str, Any] | None = None,
) -> GGUFLoRAManifest:
    """Write a pure-Python GGUF v3 LoRA adapter compatible with llama.cpp.

    Per-module scaling differences are absorbed cleanly into ``lora_b`` so that
    llama.cpp's runtime update ``(adapter.lora.alpha / r) * lora_b @ lora_a``
    reproduces every layer's exact mathematical delta ``scaling * B @ A``.
    """
    if dtype not in _DTYPE_TO_GGML:
        raise ValueError(
            f"Unsupported GGUF LoRA dtype {dtype!r}; expected 'f32' or 'f16'"
        )
    arch = normalize_gguf_architecture(architecture)
    if alpha is not None and (not math.isfinite(alpha) or alpha <= 0):
        raise ValueError(f"GGUF LoRA alpha must be finite and positive, got {alpha!r}")

    specs = _coerce_layer_specs(adapter_layers)
    if not specs:
        raise ValueError("adapter_layers must not be empty")

    mapped_entries: list[tuple[str, str, LoRALayerSpec]] = []
    seen_gguf_names: dict[str, str] = {}
    skipped_modules: list[str] = []

    for spec in specs:
        gguf_base = hf_module_to_gguf_tensor_name(
            spec.module_name, overrides=name_overrides
        )
        if gguf_base is None:
            if skip_unmapped:
                skipped_modules.append(spec.module_name)
                continue
            raise ValueError(
                f"Cannot map HuggingFace module {spec.module_name!r} to a GGUF tensor name. "
                "Provide name_overrides or pass skip_unmapped=True."
            )
        if gguf_base in seen_gguf_names:
            raise ValueError(
                f"Duplicate GGUF tensor target {gguf_base!r} mapped from both "
                f"{seen_gguf_names[gguf_base]!r} and {spec.module_name!r}"
            )
        seen_gguf_names[gguf_base] = spec.module_name
        mapped_entries.append((gguf_base, spec.module_name, spec))

    if not mapped_entries:
        raise ValueError(
            f"No mappable LoRA layers found (skipped {len(skipped_modules)} unmapped module(s))"
        )

    # Deterministic tensor ordering by GGUF base name.
    mapped_entries.sort(key=lambda item: item[0])

    prepared: list[tuple[str, str, Tensor, Tensor, float, Tensor | None]] = []
    any_refit = False
    for gguf_base, mod_name, spec in mapped_entries:
        A64, B64, eff_scaling, exact_delta = _prepare_layer_tensors(spec)
        if exact_delta is not None:
            any_refit = True
        prepared.append((gguf_base, mod_name, A64, B64, eff_scaling, exact_delta))

    max_rank = max(int(item[2].shape[0]) for item in prepared)

    if alpha is None:
        eff_alphas = [
            eff_scaling * int(A64.shape[0]) for _, _, A64, _, eff_scaling, _ in prepared
        ]
        first_alpha = eff_alphas[0]
        if first_alpha > 0 and all(
            math.isclose(val, first_alpha, rel_tol=1e-6, abs_tol=1e-6)
            for val in eff_alphas
        ):
            resolved_alpha = float(np.float32(first_alpha))
        else:
            resolved_alpha = float(np.float32(max_rank))
    else:
        resolved_alpha = float(np.float32(alpha))

    if not math.isfinite(resolved_alpha) or resolved_alpha <= 0:
        raise ValueError(
            f"Resolved FP32 GGUF LoRA alpha must be finite and positive, got {resolved_alpha!r}"
        )

    ggml_type, np_dtype, torch_dtype, elem_size = _DTYPE_TO_GGML[dtype]
    out_path = Path(output_path)

    # Build final tensors (sorted by gguf_base: lora_a then lora_b) and track refit error.
    tensor_records: list[tuple[str, tuple[int, int], bytes]] = []
    mapped_modules: dict[str, str] = {}
    max_refit_rel_error = 0.0

    for gguf_base, mod_name, A64, B64, eff_scaling, exact_delta in prepared:
        r = int(A64.shape[0])
        # llama.cpp applies (alpha / r) * B_stored @ A_stored; absorb ratio into B_stored.
        b_factor = (eff_scaling * float(r)) / resolved_alpha
        A_cast = A64.to(dtype=torch_dtype).contiguous()
        B_cast = (B64 * b_factor).to(dtype=torch_dtype).contiguous()
        if not (torch.isfinite(A_cast).all() and torch.isfinite(B_cast).all()):
            raise ValueError(
                f"LoRA tensors for {mod_name!r} overflowed or became non-finite in {dtype}"
            )

        if exact_delta is not None:
            reconstructed = (resolved_alpha / float(r)) * (
                B_cast.to(torch.float64) @ A_cast.to(torch.float64)
            )
            delta_norm = float(LA.matrix_norm(exact_delta).item())
            error_norm = float(LA.matrix_norm(exact_delta - reconstructed).item())
            rel_err = error_norm / delta_norm if delta_norm > 0 else error_norm
            max_refit_rel_error = max(max_refit_rel_error, rel_err)

        # C-contiguous PyTorch (r, d_in) -> GGUF ne = (d_in, r)
        # C-contiguous PyTorch (d_out, r) -> GGUF ne = (r, d_out)
        a_np = np.ascontiguousarray(A_cast.numpy(), dtype=np_dtype)
        b_np = np.ascontiguousarray(B_cast.numpy(), dtype=np_dtype)
        tensor_records.append(
            (
                f"{gguf_base}.lora_a",
                (int(A_cast.shape[1]), int(A_cast.shape[0])),
                a_np.tobytes(),
            )
        )
        tensor_records.append(
            (
                f"{gguf_base}.lora_b",
                (int(B_cast.shape[1]), int(B_cast.shape[0])),
                b_np.tobytes(),
            )
        )
        mapped_modules[mod_name] = gguf_base

    extra_meta = dict(metadata or {})
    general_name = str(extra_meta.pop(KEY_NAME, out_path.stem or "heathen-lora"))

    kv_entries: list[bytes] = [
        _pack_kv_entry(KEY_ARCHITECTURE, arch, force_type=_GGUF_TYPE_STRING),
        _pack_kv_entry(KEY_TYPE, "adapter", force_type=_GGUF_TYPE_STRING),
        _pack_kv_entry(KEY_ADAPTER_TYPE, "lora", force_type=_GGUF_TYPE_STRING),
        _pack_kv_entry(KEY_LORA_ALPHA, resolved_alpha, force_type=_GGUF_TYPE_FLOAT32),
        _pack_kv_entry(KEY_NAME, general_name, force_type=_GGUF_TYPE_STRING),
        _pack_kv_entry(
            KEY_HEATHEN_VERSION, str(heathen.__version__), force_type=_GGUF_TYPE_STRING
        ),
        _pack_kv_entry(
            KEY_FIXED_MAGNITUDE_REFIT, any_refit, force_type=_GGUF_TYPE_BOOL
        ),
    ]

    for key in sorted(extra_meta):
        if key in _RESERVED_METADATA_KEYS:
            raise ValueError(
                f"Cannot override reserved GGUF LoRA metadata key {key!r} via metadata="
            )
        val = extra_meta[key]
        if val is None:
            continue
        kv_entries.append(_pack_kv_entry(key, val))

    # Assemble GGUF v3 binary payload.
    content = bytearray(GGUF_MAGIC)
    content += struct.pack("<IQQ", GGUF_VERSION, len(tensor_records), len(kv_entries))
    content += b"".join(kv_entries)

    running_offset = 0
    for name, (ne0, ne1), raw_bytes in tensor_records:
        expected_nbytes = ne0 * ne1 * elem_size
        if len(raw_bytes) != expected_nbytes:
            raise RuntimeError(
                f"Internal byte length mismatch for {name!r}: {len(raw_bytes)} != {expected_nbytes}"
            )
        content += _pack_string(name)
        content += struct.pack("<IQQIQ", 2, ne0, ne1, ggml_type, running_offset)
        running_offset += _align(len(raw_bytes), GGUF_ALIGNMENT)

    content += bytes(-len(content) % GGUF_ALIGNMENT)
    for _, _, raw_bytes in tensor_records:
        padded_len = _align(len(raw_bytes), GGUF_ALIGNMENT)
        content += raw_bytes.ljust(padded_len, b"\0")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp-{uuid.uuid4().hex}")
    try:
        tmp_path.write_bytes(content)
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    return GGUFLoRAManifest(
        path=out_path,
        architecture=arch,
        alpha=resolved_alpha,
        rank=max_rank,
        dtype=dtype,
        tensor_count=len(tensor_records),
        mapped_modules=mapped_modules,
        skipped_modules=skipped_modules,
        max_refit_rel_error=max_refit_rel_error,
        file_size=len(content),
        sha256=hashlib.sha256(content).hexdigest(),
    )


def _infer_model_architecture(inner_model: Any) -> str | None:
    base = (
        inner_model.get_base_model()
        if isinstance(inner_model, PeftModel)
        else inner_model
    )
    config = getattr(base, "config", None)
    if config is None:
        return None
    text_config = getattr(config, "text_config", None)
    model_type = getattr(text_config, "model_type", None) or getattr(
        config, "model_type", None
    )
    if isinstance(model_type, str) and model_type.strip():
        return normalize_gguf_architecture(model_type)
    return None


def _lookup_row_scale(
    module_name: str, row_scales: Mapping[str, Tensor] | None
) -> Tensor | None:
    if not row_scales:
        return None
    canonical = _strip_peft_and_weight(module_name)
    for candidate in (
        module_name,
        canonical,
        f"{canonical}.weight",
        f"base_model.model.{canonical}",
    ):
        if candidate in row_scales:
            return row_scales[candidate]
    return None


def _extract_base_weight_cpu(module: Any) -> Tensor:
    base_layer = getattr(module, "base_layer", None)
    if base_layer is None or not hasattr(base_layer, "weight"):
        raise ValueError(
            "Cannot extract base_weight from module without base_layer.weight"
        )
    base_weight = cast(Tensor, base_layer.weight)
    quant_state = getattr(base_weight, "quant_state", None)
    if quant_state is not None:
        base_weight = BNB_F.dequantize_4bit(base_weight.data, quant_state)
    return base_weight.detach().to(device="cpu", dtype=torch.float64, copy=True)


@torch.no_grad()
def export_peft_to_gguf_lora(
    model: Any,
    output_path: Path | str,
    *,
    dtype: Literal["f32", "f16"] = "f16",
    architecture: str | None = None,
    row_scales: Mapping[str, Tensor] | None = None,
    name_overrides: Mapping[str, str] | None = None,
    skip_unmapped: bool = False,
    adapter_name: str = "default",
    alpha: float | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> GGUFLoRAManifest:
    """Export an attached PEFT LoRA adapter (or Heathen ``Model``) directly to GGUF v3."""
    source_model: str | None = None
    effective_row_scales = row_scales

    # Support both Heathen Model wrappers and raw PeftModel / nn.Module instances.
    if hasattr(model, "model") and hasattr(model, "get_active_row_scales"):
        inner_model = model.model
        if effective_row_scales is None:
            effective_row_scales = model.get_active_row_scales()
        settings = getattr(model, "settings", None)
        if settings is not None and getattr(settings, "model", None):
            source_model = str(settings.model)
    else:
        inner_model = model

    if source_model is None:
        base = (
            inner_model.get_base_model()
            if isinstance(inner_model, PeftModel)
            else inner_model
        )
        cfg = getattr(base, "config", None)
        name_or_path = getattr(cfg, "_name_or_path", None) or getattr(
            cfg, "name_or_path", None
        )
        if isinstance(name_or_path, str) and name_or_path.strip():
            source_model = name_or_path.strip()

    resolved_arch = (
        normalize_gguf_architecture(architecture)
        if architecture is not None
        else _infer_model_architecture(inner_model)
    )
    if resolved_arch is None:
        raise ValueError(
            "Could not infer GGUF architecture from model.config; pass architecture= explicitly"
        )

    layers: list[LoRALayerSpec] = []
    for module_name, module in inner_model.named_modules():
        lora_a_dict = getattr(module, "lora_A", None)
        lora_b_dict = getattr(module, "lora_B", None)
        if (
            not isinstance(lora_a_dict, torch.nn.ModuleDict)
            or not isinstance(lora_b_dict, torch.nn.ModuleDict)
            or adapter_name not in lora_a_dict
            or adapter_name not in lora_b_dict
        ):
            continue

        lora_a = cast(Tensor, lora_a_dict[adapter_name].weight).detach().cpu()
        lora_b = cast(Tensor, lora_b_dict[adapter_name].weight).detach().cpu()
        scaling_attr = getattr(module, "scaling", {adapter_name: 1.0})
        scaling = float(
            scaling_attr[adapter_name]
            if isinstance(scaling_attr, Mapping)
            else scaling_attr
        )

        row_scale = _lookup_row_scale(module_name, effective_row_scales)
        base_weight = (
            _extract_base_weight_cpu(module)
            if _is_nontrivial_row_scale(row_scale)
            else None
        )
        layers.append(
            LoRALayerSpec(
                module_name=module_name,
                lora_a=lora_a,
                lora_b=lora_b,
                scaling=scaling,
                row_scale=row_scale,
                base_weight=base_weight,
            )
        )

    if not layers:
        raise ValueError(
            f"No PEFT LoRA modules found for adapter {adapter_name!r} on the provided model"
        )

    extra_metadata = dict(metadata or {})
    if source_model is not None and KEY_SOURCE_MODEL not in extra_metadata:
        extra_metadata[KEY_SOURCE_MODEL] = source_model

    return write_gguf_lora(
        layers,
        output_path,
        architecture=resolved_arch,
        alpha=alpha,
        dtype=dtype,
        name_overrides=name_overrides,
        skip_unmapped=skip_unmapped,
        metadata=extra_metadata,
    )


class _GGUFReader:
    """Bounds-checked little-endian cursor for GGUF v3 parsing."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.offset = 0

    def read(self, size: int) -> bytes:
        if size < 0 or size > len(self.data) - self.offset:
            raise ValueError("Truncated GGUF file")
        chunk = self.data[self.offset : self.offset + size]
        self.offset += size
        return chunk

    def scalar(self, fmt: str) -> Any:
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        raw = self.read(self.scalar("<Q"))
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError("Invalid UTF-8 string in GGUF header") from error

    def value(self, value_type: int) -> Any:
        if value_type == _GGUF_TYPE_STRING:
            return self.string()
        if value_type == _GGUF_TYPE_ARRAY:
            elem_type = self.scalar("<I")
            if elem_type == _GGUF_TYPE_ARRAY:
                raise ValueError("Nested GGUF arrays are not supported")
            count = self.scalar("<Q")
            return [self.value(elem_type) for _ in range(count)]
        fmt = _GGUF_SCALAR_FORMATS.get(value_type)
        if fmt is None:
            raise ValueError(f"Unknown GGUF metadata value type {value_type}")
        return self.scalar(fmt)


def read_gguf_lora(path: Path | str) -> tuple[dict[str, Any], dict[str, Tensor]]:
    """Parse and strictly validate a GGUF v3 LoRA adapter file.

    Returns ``(metadata, tensors)`` where each tensor is reconstructed in PyTorch
    row-major shape: ``*.lora_a`` as ``(r, d_in)`` and ``*.lora_b`` as ``(d_out, r)``.
    """
    file_path = Path(path)
    reader = _GGUFReader(file_path.read_bytes())

    if reader.read(4) != GGUF_MAGIC:
        raise ValueError(f"{file_path} is not a GGUF file")
    version = reader.scalar("<I")
    if version != GGUF_VERSION:
        raise ValueError(f"Unsupported GGUF version {version}; expected {GGUF_VERSION}")

    n_tensors = reader.scalar("<Q")
    n_kv = reader.scalar("<Q")

    metadata: dict[str, Any] = {}
    value_types: dict[str, int] = {}
    for _ in range(n_kv):
        key = reader.string()
        if key in metadata:
            raise ValueError(f"Duplicate GGUF metadata key {key!r}")
        vtype = reader.scalar("<I")
        value_types[key] = vtype
        metadata[key] = reader.value(vtype)

    if metadata.get(KEY_TYPE) != "adapter":
        raise ValueError(
            f"GGUF file is not an adapter: {KEY_TYPE}={metadata.get(KEY_TYPE)!r}"
        )
    if metadata.get(KEY_ADAPTER_TYPE) != "lora":
        raise ValueError(
            f"Unsupported adapter type {metadata.get(KEY_ADAPTER_TYPE)!r}; expected 'lora'"
        )
    arch = metadata.get(KEY_ARCHITECTURE)
    if value_types.get(KEY_ARCHITECTURE) != _GGUF_TYPE_STRING or not arch:
        raise ValueError(f"Missing or invalid {KEY_ARCHITECTURE!r}")

    alpha_val = metadata.get(KEY_LORA_ALPHA)
    if (
        value_types.get(KEY_LORA_ALPHA) != _GGUF_TYPE_FLOAT32
        or not isinstance(alpha_val, float)
        or not math.isfinite(alpha_val)
        or alpha_val <= 0
    ):
        raise ValueError(
            f"Missing or invalid {KEY_LORA_ALPHA!r}: expected positive finite float32, got {alpha_val!r}"
        )

    alignment = metadata.get(KEY_ALIGNMENT, GGUF_ALIGNMENT)
    if (
        isinstance(alignment, bool)
        or not isinstance(alignment, int)
        or alignment < 1
        or (alignment & (alignment - 1)) != 0
    ):
        raise ValueError(f"Invalid GGUF alignment {alignment!r}")

    if n_tensors < 2 or n_tensors % 2 != 0:
        raise ValueError(
            f"GGUF LoRA adapter must contain a positive even number of tensors, got {n_tensors}"
        )

    # Descriptor: (name, ne_tuple, ggml_type, relative_offset)
    descriptors: list[tuple[str, tuple[int, int], int, int]] = []
    seen_names: set[str] = set()
    for _ in range(n_tensors):
        name = reader.string()
        if name in seen_names:
            raise ValueError(f"Duplicate GGUF tensor name {name!r}")
        seen_names.add(name)
        if not name.endswith((".lora_a", ".lora_b")):
            raise ValueError(
                f"Unexpected LoRA tensor name {name!r}; expected '*.lora_a' or '*.lora_b'"
            )
        ndim = reader.scalar("<I")
        if ndim != 2:
            raise ValueError(f"LoRA tensor {name!r} must be 2D, got {ndim}D")
        ne0 = reader.scalar("<Q")
        ne1 = reader.scalar("<Q")
        if ne0 == 0 or ne1 == 0:
            raise ValueError(f"LoRA tensor {name!r} has zero dimension ({ne0}, {ne1})")
        ggml_type = reader.scalar("<I")
        if ggml_type not in _GGML_TO_NUMPY:
            raise ValueError(
                f"Unsupported GGML tensor type {ggml_type} for {name!r}; supported: f32 (0), f16 (1)"
            )
        rel_offset = reader.scalar("<Q")
        if rel_offset % alignment != 0:
            raise ValueError(
                f"Tensor {name!r} offset {rel_offset} is not aligned to {alignment} bytes"
            )
        descriptors.append((name, (ne0, ne1), ggml_type, rel_offset))

    # Verify exact lora_a / lora_b pairing and rank consistency (a.ne[1] == b.ne[0]).
    a_dims: dict[str, tuple[int, int]] = {}
    b_dims: dict[str, tuple[int, int]] = {}
    for name, ne, _, _ in descriptors:
        if name.endswith(".lora_a"):
            a_dims[name.removesuffix(".lora_a")] = ne
        else:
            b_dims[name.removesuffix(".lora_b")] = ne

    if set(a_dims) != set(b_dims):
        missing_b = sorted(set(a_dims) - set(b_dims))
        missing_a = sorted(set(b_dims) - set(a_dims))
        raise ValueError(
            f"Unpaired GGUF LoRA tensors: missing lora_b={missing_b}, missing lora_a={missing_a}"
        )
    for base_name, (a_ne0, a_ne1) in a_dims.items():
        b_ne0, _b_ne1 = b_dims[base_name]
        if a_ne1 != b_ne0:
            raise ValueError(
                f"LoRA rank mismatch for {base_name!r}: "
                f"lora_a.ne[1]={a_ne1} != lora_b.ne[0]={b_ne0}"
            )

    data_start = _align(reader.offset, alignment)
    if data_start > len(reader.data):
        raise ValueError("Truncated GGUF tensor data section")

    # Validate non-overlapping aligned extents and EOF bounds.
    ordered_by_offset = sorted(descriptors, key=lambda item: item[3])
    cursor = 0
    for name, (ne0, ne1), ggml_type, rel_offset in ordered_by_offset:
        _, elem_size = _GGML_TO_NUMPY[ggml_type]
        nbytes = ne0 * ne1 * elem_size
        if rel_offset < cursor:
            raise ValueError(f"Overlapping GGUF tensor data at {name!r}")
        padded_end = rel_offset + _align(nbytes, alignment)
        if data_start + rel_offset + nbytes > len(reader.data):
            raise ValueError(f"Truncated GGUF tensor data for {name!r}")
        if data_start + padded_end > len(reader.data):
            raise ValueError(f"Truncated GGUF alignment padding after {name!r}")
        cursor = padded_end

    tensors: dict[str, Tensor] = {}
    for name, (ne0, ne1), ggml_type, rel_offset in descriptors:
        np_dtype, elem_size = _GGML_TO_NUMPY[ggml_type]
        nbytes = ne0 * ne1 * elem_size
        abs_start = data_start + rel_offset
        arr = np.frombuffer(
            reader.data[abs_start : abs_start + nbytes], dtype=np_dtype
        ).reshape((ne1, ne0))
        tensor = torch.from_numpy(arr.copy())
        if not torch.isfinite(tensor).all():
            raise ValueError(f"GGUF tensor {name!r} contains non-finite values")
        tensors[name] = tensor

    return metadata, tensors


__all__ = [
    "GGUF_ALIGNMENT",
    "GGUF_MAGIC",
    "GGUF_VERSION",
    "GGUFLoRAManifest",
    "LoRALayerSpec",
    "export_peft_to_gguf_lora",
    "hf_module_to_gguf_tensor_name",
    "normalize_gguf_architecture",
    "read_gguf_lora",
    "write_gguf_lora",
]
