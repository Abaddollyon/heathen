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

import copy
import hashlib
import math
import os
import re
import struct
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import bitsandbytes.functional as BNB_F
import numpy as np
import torch
import torch.linalg as LA
from bitsandbytes.nn import Int8Params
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
    "qwen3_5": "qwen35",
    "qwen3_5_text": "qwen35",
    "qwen3_5_moe": "qwen35moe",
    "qwen3_5_moe_text": "qwen35moe",
    "gemma": "gemma",
    "gemma2": "gemma2",
    "gemma3": "gemma3",
    "gemma3_text": "gemma3",
    "gemma4": "gemma4",
    "gemma4_text": "gemma4",
    "mistral": "llama",
    "mistral3": "mistral3",
    "mistral4": "mistral4",
    "mixtral": "llama",
    "deepseek": "deepseek",
    "deepseek_v1": "deepseek",
    "deepseek_v4": "deepseek4",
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

_ROPE_PERMUTED = frozenset(
    {"llama", "smollm3", "olmo", "deepseek", "granite", "granitemoe"}
)
_VISION_COMPONENTS = frozenset({"visual", "vision_tower", "vision_model"})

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
    "self_attn.o_b_proj": "attn_output_b.weight",
    "attention.o_b_proj": "attn_output_b.weight",
    "attn.o_b_proj": "attn_output_b.weight",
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
        KEY_ALIGNMENT,
        KEY_TYPE,
        KEY_ADAPTER_TYPE,
        KEY_LORA_ALPHA,
        KEY_HEATHEN_VERSION,
        KEY_FIXED_MAGNITUDE_REFIT,
    }
)


@dataclass(frozen=True)
class LoRALayerSpec:
    """Factors in base-weight orientation, including (vocab, hidden) for embeddings."""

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
    # Relative Frobenius error from serializing each pair, excluding SVD truncation.
    serialization_errors: dict[str, float] = field(default_factory=dict)


def normalize_gguf_architecture(
    model_type: str, *, allow_unknown_architecture: bool = False
) -> str:
    """Normalize a HuggingFace ``model_type`` string to a llama.cpp architecture key."""
    cleaned = model_type.strip().lower().replace("-", "_")
    if not cleaned:
        raise ValueError("GGUF architecture must not be empty")
    if cleaned in _ARCH_ALIASES:
        return _ARCH_ALIASES[cleaned]
    raw = model_type.strip().lower()
    if raw in _ARCH_ALIASES.values() or allow_unknown_architecture:
        return raw
    raise ValueError(f"Unsupported GGUF architecture {model_type!r}")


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
    architecture: str | None = None,
) -> str | None:
    """Map a HuggingFace linear module path to its canonical llama.cpp GGUF base name.

    Returns ``None`` if the module path is unrecognized and not covered by ``overrides``.
    """
    if not module_name or not module_name.strip():
        return None

    canonical = _strip_peft_and_weight(module_name)
    if _VISION_COMPONENTS.intersection(canonical.split(".")):
        return None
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
        if subpath == "mlp.gate_up_proj" and architecture == "phi3":
            return f"blk.{layer_idx}.ffn_up.weight"
        if subpath in _BLOCK_SUBPATH_TO_GGUF:
            return f"blk.{layer_idx}.{_BLOCK_SUBPATH_TO_GGUF[subpath]}"

        expert_match = _EXPERT_SUBPATH_RE.fullmatch(subpath)
        if expert_match is not None:
            leaf = expert_match.group(2)
            gguf_prefix = _EXPERT_LEAF_TO_GGUF.get(leaf)
            if gguf_prefix is not None:
                return f"blk.{layer_idx}.{gguf_prefix}_exps.weight"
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
    rank, d_in = A.shape
    d_out = B.shape[0]
    if not (torch.isfinite(A).all() and torch.isfinite(B).all()):
        raise ValueError(f"Non-finite LoRA factors for {spec.module_name!r}")
    if not math.isfinite(spec.scaling):
        raise ValueError(
            f"Non-finite LoRA scaling {spec.scaling!r} for {spec.module_name!r}"
        )

    if spec.row_scale is None:
        return A, B, float(spec.scaling), None

    if spec.base_weight is None:
        raise ValueError(
            f"Layer {spec.module_name!r} has non-unit row_scale and requires base_weight for SVD refit"
        )
    W = _extract_base_weight_cpu(spec.base_weight)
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

    # Exact fixed-magnitude weight delta: D = diag(s) (W + scaling * B @ A) - W.
    exact_delta = torch.addmm(W, B, A, alpha=float(spec.scaling))
    exact_delta.mul_(s[:, None]).sub_(W)
    del W
    svd_k = min(target_rank, min(d_out, d_in))
    refit_a, refit_b = _truncated_svd(exact_delta, svd_k, seed=svd_seed)
    if target_rank > svd_k:
        refit_a, refit_b = _pad_rank(refit_a, refit_b, target_rank)
    return refit_a, refit_b, 1.0, exact_delta


def _positive_int(value: int | None, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


@dataclass
class _TensorGroup:
    """One pair of GGUF descriptors, possibly shared by multiple routed experts."""

    rank: int
    d_in: int
    d_out: int
    experts: int | None
    heads: int | None
    members: dict[int, LoRALayerSpec] = field(default_factory=dict)

    def dimensions(self, base: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
        if base == "token_embd.weight":
            return (self.rank, self.d_out), (self.d_in, self.rank)
        tail = () if self.experts is None else (self.experts,)
        return (self.d_in, self.rank, *tail), (self.rank, self.d_out, *tail)


def _product_norm(b: Tensor, a: Tensor) -> float:
    # ||BA||_F^2 = tr(B.T B A A.T). Keep additive LoRA diagnostics low-rank.
    return float(((b.T @ b) * (a @ a.T)).sum().clamp_min(0).sqrt())


def _serialize_layer(
    spec: LoRALayerSpec,
    group: _TensorGroup,
    base: str,
    alpha: float,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor, float, float]:
    """Keep the dequantized base, SVD work and exact delta local to one layer."""
    a, b, scaling, exact = _prepare_layer_tensors(spec)
    if a.shape[0] != group.rank:
        a, b = _pad_rank(a, b, group.rank)
    b = b * (scaling * group.rank / alpha)
    if dtype == torch.float16:
        # Rescale each rank-one product independently, preserving B @ A.
        na, nb = a.norm(dim=1), b.norm(dim=0)
        scale = torch.where((na > 0) & (nb > 0), (nb / na).sqrt(), 1.0)
        a, b = a * scale[:, None], b / scale
    stored_a, stored_b = a.to(dtype), b.to(dtype)
    if not (torch.isfinite(stored_a).all() and torch.isfinite(stored_b).all()):
        raise ValueError(
            f"LoRA tensors for {spec.module_name!r} overflowed or became non-finite in {dtype}"
        )

    # B'A' - BA = (B'-B)A + B'(A'-A). Avoid subtracting nearly equal norms.
    aq, bq = stored_a.double(), stored_b.double()
    error = _product_norm(torch.cat((bq - b, bq), dim=1), torch.cat((a, aq - a)))
    serialization_error = error / (_product_norm(b, a) or 1.0)
    refit_error = 0.0
    if exact is not None:
        norm = float(LA.matrix_norm(exact))
        exact.addmm_(bq, aq, alpha=-alpha / group.rank)
        refit_error = float(LA.matrix_norm(exact)) / (norm or 1.0)

    if group.heads is not None:
        h, d, r = group.heads, group.d_out, group.rank
        stored_b = stored_b.reshape(h, 2, d // h // 2, r).swapaxes(1, 2).reshape(d, r)
    if base == "token_embd.weight":
        # Token lookup indexes rows of the vocabulary factor first.
        stored_a, stored_b = stored_b, stored_a
    return (
        stored_a.contiguous(),
        stored_b.contiguous(),
        serialization_error,
        refit_error,
    )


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
    n_head: int | None = None,
    n_kv_head: int | None = None,
    expert_count: int | None = None,
    refit_rank: int | None = None,
    allow_unknown_architecture: bool = False,
) -> GGUFLoRAManifest:
    """Write a pure-Python GGUF v3 LoRA adapter compatible with llama.cpp.

    Supply n_head and n_kv_head for Q and K projections requiring RoPE
    permutation, and expert_count for routed experts. The refit_rank default
    applies only to row-scaled modules without a per-layer override. Scaling
    is absorbed before casting and balancing the factors for storage.
    """
    if dtype not in _DTYPE_TO_GGML:
        raise ValueError(
            f"Unsupported GGUF LoRA dtype {dtype!r}; expected 'f32' or 'f16'"
        )
    arch = normalize_gguf_architecture(
        architecture, allow_unknown_architecture=allow_unknown_architecture
    )
    if refit_rank is not None:
        _positive_int(refit_rank, "refit_rank")
    if alpha is not None and (not math.isfinite(alpha) or alpha <= 0):
        raise ValueError(f"GGUF LoRA alpha must be finite and positive, got {alpha!r}")

    specs = _coerce_layer_specs(adapter_layers)
    if not specs:
        raise ValueError("adapter_layers must not be empty")

    groups: dict[str, _TensorGroup] = {}
    mapped_modules: dict[str, str] = {}
    skipped_modules: list[str] = []
    any_refit = False
    eff_alphas: list[float] = []

    # Plan dimensions and scaling from references only. In particular no dense
    # dequantized weight or exact delta survives across iterations of the writer.
    for spec in specs:
        base = hf_module_to_gguf_tensor_name(
            spec.module_name, overrides=name_overrides, architecture=arch
        )
        if base is None:
            if skip_unmapped:
                skipped_modules.append(spec.module_name)
                continue
            raise ValueError(
                f"Cannot map HuggingFace module {spec.module_name!r} to a GGUF tensor name"
            )
        if spec.lora_a.ndim != 2 or spec.lora_b.ndim != 2:
            raise ValueError(f"Expected 2D LoRA factors for {spec.module_name!r}")
        rank, d_in = spec.lora_a.shape
        d_out, b_rank = spec.lora_b.shape
        if not rank or not d_in or not d_out or rank != b_rank:
            raise ValueError(f"Incompatible LoRA shapes for {spec.module_name!r}")
        refit = _is_nontrivial_row_scale(spec.row_scale)
        if refit:
            any_refit = True
            if spec.refit_rank is None and refit_rank is not None:
                spec = replace(spec, refit_rank=refit_rank)
            if spec.refit_rank is not None:
                rank = _positive_int(spec.refit_rank, "refit_rank")
        elif spec.row_scale is not None:
            spec = replace(spec, row_scale=None)
        eff_alphas.append(rank * (1.0 if refit else spec.scaling))

        heads = None
        if arch in _ROPE_PERMUTED and base.endswith(
            (".attn_q.weight", ".attn_k.weight")
        ):
            heads = (
                _positive_int(n_head, "n_head")
                if base.endswith(".attn_q.weight")
                else _positive_int(n_kv_head, "n_kv_head")
            )
            if d_out % (2 * heads):
                raise ValueError(
                    f"Cannot permute {base}: {d_out} rows for {heads} heads"
                )

        layer = _LAYER_SUBPATH_RE.search(_strip_peft_and_weight(spec.module_name))
        expert = _EXPERT_SUBPATH_RE.fullmatch(layer.group(2)) if layer else None
        count = None
        index = 0
        if expert:
            count = _positive_int(expert_count, "expert_count")
            index = int(expert.group(1))
            if index >= count:
                raise ValueError(f"Expert {index} outside expert_count={count}")
        if (expert is not None) != base.endswith("_exps.weight"):
            raise ValueError(f"Invalid GGUF expert mapping for {spec.module_name!r}")
        group = groups.setdefault(base, _TensorGroup(rank, d_in, d_out, count, heads))
        if index in group.members:
            raise ValueError(
                f"Duplicate GGUF tensor target {base!r} from {spec.module_name!r}"
            )
        if (d_in, d_out) != (group.d_in, group.d_out):
            raise ValueError(f"Incompatible expert shapes for {base!r}")
        group.rank = max(group.rank, rank)
        group.members[index] = spec
        mapped_modules[spec.module_name] = base

    if not groups:
        raise ValueError(
            f"No mappable LoRA layers found (skipped {len(skipped_modules)} unmapped modules)"
        )
    max_rank = max(group.rank for group in groups.values())
    if alpha is None:
        first = eff_alphas[0]
        alpha = (
            first
            if first > 0
            and all(
                math.isclose(value, first, rel_tol=1e-6, abs_tol=1e-6)
                for value in eff_alphas
            )
            else float(max_rank)
        )
    resolved_alpha = float(np.float32(alpha))

    if not math.isfinite(resolved_alpha) or resolved_alpha <= 0:
        raise ValueError(
            f"Resolved FP32 GGUF LoRA alpha must be finite and positive, got {resolved_alpha!r}"
        )

    ggml_type, np_dtype, torch_dtype, elem_size = _DTYPE_TO_GGML[dtype]
    out_path = Path(output_path)

    extra_meta = dict(metadata or {})
    general_name = str(extra_meta.pop(KEY_NAME, out_path.stem or "heathen-lora"))

    kv_entries: list[bytes] = [
        _pack_kv_entry(KEY_ARCHITECTURE, arch, force_type=_GGUF_TYPE_STRING),
        _pack_kv_entry(KEY_TYPE, "adapter", force_type=_GGUF_TYPE_STRING),
        _pack_kv_entry(KEY_ALIGNMENT, GGUF_ALIGNMENT, force_type=_GGUF_TYPE_UINT32),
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

    # Lay out descriptors first, then stream each pair into its final offsets.
    # A new zero-filled file also supplies untouched expert slices and padding.
    header = bytearray(GGUF_MAGIC)
    header += struct.pack("<IQQ", GGUF_VERSION, 2 * len(groups), len(kv_entries))
    header += b"".join(kv_entries)
    offsets: dict[str, int] = {}
    running_offset = 0
    for base, group in sorted(groups.items()):
        for suffix, ne in zip(("lora_a", "lora_b"), group.dimensions(base)):
            name = f"{base}.{suffix}"
            offsets[name] = running_offset
            header += _pack_string(name)
            header += struct.pack(
                f"<I{len(ne)}QIQ", len(ne), *ne, ggml_type, running_offset
            )
            running_offset += _align(math.prod(ne) * elem_size, GGUF_ALIGNMENT)
    data_start = _align(len(header), GGUF_ALIGNMENT)
    file_size = data_start + running_offset
    max_refit_rel_error = 0.0
    serialization_errors: dict[str, float] = {}
    digest = hashlib.sha256()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp-{uuid.uuid4().hex}")
    try:
        with tmp_path.open("x+b") as output:
            output.write(header)
            output.truncate(file_size)
            for base, group in sorted(groups.items()):
                for index, spec in group.members.items():
                    a, b, error, refit_error = _serialize_layer(
                        spec, group, base, resolved_alpha, torch_dtype
                    )
                    max_refit_rel_error = max(max_refit_rel_error, refit_error)
                    serialization_errors[spec.module_name] = error
                    for suffix, tensor in (("lora_a", a), ("lora_b", b)):
                        array = np.ascontiguousarray(tensor.numpy(), dtype=np_dtype)
                        output.seek(
                            data_start
                            + offsets[f"{base}.{suffix}"]
                            + index * array.nbytes
                        )
                        output.write(array.tobytes())
                    del a, b, array, tensor
            output.seek(0)
            while chunk := output.read(1024 * 1024):
                digest.update(chunk)
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    return GGUFLoRAManifest(
        path=out_path,
        architecture=arch,
        alpha=resolved_alpha,
        rank=max_rank,
        dtype=dtype,
        tensor_count=len(offsets),
        mapped_modules=mapped_modules,
        skipped_modules=skipped_modules,
        max_refit_rel_error=max_refit_rel_error,
        file_size=file_size,
        sha256=digest.hexdigest(),
        serialization_errors=serialization_errors,
    )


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


def _extract_base_weight_cpu(base_weight: Tensor) -> Tensor:
    # Packed and row-scaled integer storage does not represent the live weight.
    if (
        isinstance(base_weight, Int8Params)
        or base_weight.dtype == torch.int8
        or getattr(base_weight, "SCB", None) is not None
    ):
        raise ValueError(
            "BNB 8-bit Int8Params/SCB weights are unsupported for row-scale refit"
        )
    quant_state = getattr(base_weight, "quant_state", None)
    if quant_state is not None:
        if getattr(quant_state, "packing_format_for_cpu", False):
            raise ValueError(
                "CPU-packed NF4 weights are unsupported for row-scale refit"
            )
        base_weight = BNB_F.dequantize_4bit(
            base_weight.data, copy.deepcopy(quant_state)
        )
    if not base_weight.is_floating_point():
        raise ValueError(
            "Cannot refit a packed weight without a supported quantization state"
        )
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
    n_head: int | None = None,
    n_kv_head: int | None = None,
    expert_count: int | None = None,
    refit_rank: int | None = None,
    allow_unknown_architecture: bool = False,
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

    base = (
        inner_model.get_base_model()
        if isinstance(inner_model, PeftModel)
        else inner_model
    )
    cfg = getattr(base, "config", None)
    text_cfg = getattr(cfg, "text_config", None) or cfg
    if source_model is None:
        name_or_path = getattr(cfg, "_name_or_path", None) or getattr(
            cfg, "name_or_path", None
        )
        if isinstance(name_or_path, str) and name_or_path.strip():
            source_model = name_or_path.strip()

    if architecture is None:
        architecture = getattr(text_cfg, "model_type", None) or getattr(
            cfg, "model_type", None
        )
    if not isinstance(architecture, str) or not architecture.strip():
        raise ValueError(
            "Could not infer GGUF architecture from model.config; pass architecture= explicitly"
        )
    if n_head is None:
        n_head = getattr(text_cfg, "num_attention_heads", None)
    if n_kv_head is None:
        n_kv_head = getattr(text_cfg, "num_key_value_heads", None)
    if expert_count is None:
        for key in (
            "num_local_experts",
            "num_experts",
            "n_routed_experts",
            "num_routed_experts",
        ):
            expert_count = getattr(text_cfg, key, None)
            if expert_count is not None:
                break

    layers: list[LoRALayerSpec] = []
    for module_name, module in inner_model.named_modules():
        linear_a, linear_b = (
            getattr(module, "lora_A", {}),
            getattr(module, "lora_B", {}),
        )
        embed_a, embed_b = (
            getattr(module, "lora_embedding_A", {}),
            getattr(module, "lora_embedding_B", {}),
        )
        if adapter_name in linear_a and adapter_name in linear_b:
            lora_a = linear_a[adapter_name].weight
            lora_b = linear_b[adapter_name].weight
        elif adapter_name in embed_a and adapter_name in embed_b:
            # PEFT computes (embedding_B @ embedding_A).T. Normalize to the
            # same base-weight orientation as a linear [vocab, hidden] first.
            lora_a = embed_b[adapter_name].T
            lora_b = embed_a[adapter_name].T
        else:
            continue
        dora = getattr(module, "use_dora", False)
        if isinstance(dora, Mapping):
            dora = dora.get(adapter_name, False)
        if dora or adapter_name in getattr(module, "lora_magnitude_vector", {}):
            raise ValueError(
                f"Cannot export DoRA adapter on {module_name!r} as additive LoRA"
            )
        scaling_attr = getattr(module, "scaling", {adapter_name: 1.0})
        scaling = float(
            scaling_attr[adapter_name]
            if isinstance(scaling_attr, Mapping)
            else scaling_attr
        )

        row_scale = _lookup_row_scale(module_name, effective_row_scales)
        base_weight = None
        if row_scale is not None:
            base_layer = getattr(module, "base_layer", None)
            if getattr(
                getattr(base_layer, "state", None), "SCB", None
            ) is not None and _is_nontrivial_row_scale(row_scale):
                raise ValueError(f"BNB 8-bit SCB refit unsupported for {module_name!r}")
            base_weight = getattr(base_layer, "weight", None)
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
        architecture=architecture,
        n_head=n_head,
        n_kv_head=n_kv_head,
        expert_count=expert_count,
        refit_rank=refit_rank,
        allow_unknown_architecture=allow_unknown_architecture,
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


def read_gguf_lora(
    path: Path | str, *, allow_unknown_architecture: bool = False
) -> tuple[dict[str, Any], dict[str, Tensor]]:
    """Parse and strictly validate a GGUF v3 LoRA adapter file.

    Returns ``(metadata, tensors)`` where each tensor is reconstructed in PyTorch
    row-major shape. Linear pairs have shapes (r, d_in) and (d_out, r), with
    a leading expert dimension for routed projections. Embedding pairs have
    shapes (vocab, r) and (r, hidden).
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
    if (
        value_types.get(KEY_ARCHITECTURE) != _GGUF_TYPE_STRING
        or not isinstance(arch, str)
        or not arch
    ):
        raise ValueError(f"Missing or invalid {KEY_ARCHITECTURE!r}")

    normalize_gguf_architecture(
        arch, allow_unknown_architecture=allow_unknown_architecture
    )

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
        alignment != GGUF_ALIGNMENT
        or value_types.get(KEY_ALIGNMENT, _GGUF_TYPE_UINT32) != _GGUF_TYPE_UINT32
    ):
        raise ValueError(f"Invalid GGUF alignment {alignment!r}, expected UINT32 32")

    if n_tensors < 2 or n_tensors % 2 != 0:
        raise ValueError(
            f"GGUF LoRA adapter must contain a positive even number of tensors, got {n_tensors}"
        )

    # Descriptor: (name, ne_tuple, ggml_type, relative_offset)
    descriptors: list[tuple[str, tuple[int, ...], int, int]] = []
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
        expected_ndim = 3 if name.rsplit(".", 1)[0].endswith("_exps.weight") else 2
        if ndim != expected_ndim:
            raise ValueError(
                f"LoRA tensor {name!r} must be {expected_ndim}D, got {ndim}D"
            )
        ne = tuple(reader.scalar("<Q") for _ in range(ndim))
        if not all(ne):
            raise ValueError(f"LoRA tensor {name!r} has zero dimension {ne}")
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
        descriptors.append((name, ne, ggml_type, rel_offset))

    # Embedding lookup reverses the usual factor order.
    a_dims: dict[str, tuple[int, ...]] = {}
    b_dims: dict[str, tuple[int, ...]] = {}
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
    for base_name, a_ne in a_dims.items():
        b_ne = b_dims[base_name]
        if a_ne[2:] != b_ne[2:]:
            raise ValueError(f"Expert count mismatch for {base_name!r}")
        a_rank, b_rank = (
            (a_ne[0], b_ne[1])
            if base_name == "token_embd.weight"
            else (a_ne[1], b_ne[0])
        )
        if a_rank != b_rank:
            raise ValueError(
                f"LoRA rank mismatch for {base_name!r}: {a_rank} != {b_rank}"
            )

    data_start = _align(reader.offset, alignment)
    if data_start > len(reader.data):
        raise ValueError("Truncated GGUF tensor data section")

    # llama.cpp consumes tensors in descriptor order with only alignment padding.
    cursor = 0
    for name, ne, ggml_type, rel_offset in descriptors:
        _, elem_size = _GGML_TO_NUMPY[ggml_type]
        nbytes = math.prod(ne) * elem_size
        if rel_offset != cursor:
            raise ValueError(
                f"Invalid GGUF tensor offset for {name!r}: {rel_offset} != {cursor}"
            )
        padded_end = rel_offset + _align(nbytes, alignment)
        if data_start + rel_offset + nbytes > len(reader.data):
            raise ValueError(f"Truncated GGUF tensor data for {name!r}")
        if data_start + padded_end > len(reader.data):
            raise ValueError(f"Truncated GGUF alignment padding after {name!r}")
        cursor = padded_end
    if data_start + cursor != len(reader.data):
        raise ValueError("Unexpected trailing data after GGUF tensor section")

    tensors: dict[str, Tensor] = {}
    for name, ne, ggml_type, rel_offset in descriptors:
        np_dtype, elem_size = _GGML_TO_NUMPY[ggml_type]
        nbytes = math.prod(ne) * elem_size
        abs_start = data_start + rel_offset
        arr = np.frombuffer(
            reader.data[abs_start : abs_start + nbytes], dtype=np_dtype
        ).reshape(ne[::-1])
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
