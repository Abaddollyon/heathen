# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Frontier-scale offload-aware backbone memory estimation and device placement.

Plans surgical edits for massive sparse MoE and giant dense models (100B-600B+)
on finite consumer or workstation GPUs by pinning targeted shared residual
writers (``o_proj``, shared MLP ``down_proj``, norms) on GPU while keeping huge
read-only routed expert banks, vocabulary embeddings, and Engram lookup tables
offloaded to CPU RAM or disk.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from peft import PeftModel
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel

from .arch import discover_architecture
from .contracts import ResidualTarget

QuantRecommendation = Literal["none", "bnb_4bit"]

# Average bytes per quantized linear parameter under bitsandbytes NF4 + double quant
# (0.5 bytes packed 4-bit weights + ~0.05 bytes per-block/double-quant scales).
_NF4_BYTES_PER_PARAM = 0.55
_FP16_BYTES_PER_PARAM = 2
# Reserve 15% VRAM headroom for activations, CUDA kernels, and LoRA buffers.
_VRAM_HEADROOM_FACTOR = 0.85
# Reference workstation GPU VRAM when no CUDA device or explicit budget is given.
_DEFAULT_REFERENCE_VRAM_BYTES = 24 * 1024**3

_SHARED_EXPERT_RE = re.compile(
    r"(?:^|\.)(?:shared_experts?|shared_mlp)(?:\.|$)",
    re.IGNORECASE,
)
_ROUTED_EXPERT_RE = re.compile(
    r"(?:^|\.)(?:experts|routed_experts|switch_mlp|local_experts)(?:\.|$)",
    re.IGNORECASE,
)
_ENGRAM_RE = re.compile(r"(?:^|[._])engram(?:[._]|$)", re.IGNORECASE)
_EMBEDDING_OR_HEAD_RE = re.compile(
    r"(?:^|\.)(?:embed_tokens|lm_head|wte|wpe|word_embeddings|embed_in|embed_out|"
    r"tok_embeddings|output_embeddings|shared)(?:\.|$)",
    re.IGNORECASE,
)
_NORM_OR_ROUTER_RE = re.compile(
    r"(?:^|[._])(?:norm|layernorm|rmsnorm|gate|router)(?:[._]|$)",
    re.IGNORECASE,
)
_LAYER_INDEX_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)(?:\.|$)")


@dataclass(frozen=True)
class MemoryEstimate:
    """Memory footprint breakdown and quantization/offload recommendation."""

    total_params: int
    total_bytes_fp16: int
    total_bytes_nf4: int
    backbone_bytes_fp16: int
    routed_expert_bytes_fp16: int
    estimated_kv_bytes: int
    recommended_quantization: QuantRecommendation
    needs_offload: bool
    summary: str


@dataclass(frozen=True)
class OffloadPlan:
    """Accelerate-compatible device_map and memory accounting for backbone surgery."""

    device_map: dict[str, int | str]
    gpu_resident_modules: list[str]
    cpu_offloaded_modules: list[str]
    disk_offloaded_modules: list[str]
    estimated_gpu_bytes: int
    estimated_cpu_bytes: int
    estimated_disk_bytes: int
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the offload plan into a JSON-compatible dictionary."""
        return {
            "device_map": dict(self.device_map),
            "gpu_resident_modules": list(self.gpu_resident_modules),
            "cpu_offloaded_modules": list(self.cpu_offloaded_modules),
            "disk_offloaded_modules": list(self.disk_offloaded_modules),
            "estimated_gpu_bytes": int(self.estimated_gpu_bytes),
            "estimated_cpu_bytes": int(self.estimated_cpu_bytes),
            "estimated_disk_bytes": int(self.estimated_disk_bytes),
            "warnings": list(self.warnings),
        }


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    """Safely read an attribute or mapping key from a HF config or dict."""
    if cfg is None:
        return default
    if isinstance(cfg, Mapping):
        return cfg.get(key, default)
    try:
        value = getattr(cfg, key, default)
    except Exception:
        return default
    return default if value is None else value


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > 0:
        return value
    return None


def _resolve_text_config(config: Any) -> Any:
    if config is None:
        return None
    text_cfg = _cfg_get(config, "text_config")
    if text_cfg is not None:
        return text_cfg
    get_text = getattr(config, "get_text_config", None)
    if callable(get_text):
        with suppress(Exception):
            resolved = get_text()
            if resolved is not None:
                return resolved
    return config


def _is_routed_expert_path(path: str, *, param_ndim: int | None = None) -> bool:
    if not path or _SHARED_EXPERT_RE.search(path):
        return False
    if _ROUTED_EXPERT_RE.search(path):
        return True
    return bool(param_ndim == 3 and "expert" in path.lower())


def _is_cold_table_path(path: str) -> bool:
    return bool(path and _ENGRAM_RE.search(path))


def _is_embedding_or_head_path(path: str) -> bool:
    return bool(path and _EMBEDDING_OR_HEAD_RE.search(path))


def _is_norm_or_router_path(path: str) -> bool:
    return bool(path and _NORM_OR_ROUTER_RE.search(path))


def _extract_layer_index(path: str) -> int | None:
    match = _LAYER_INDEX_RE.search(path)
    return int(match.group(1)) if match is not None else None


def _is_quantizable_param(name: str, param: torch.Tensor) -> bool:
    if param.ndim < 2:
        return False
    return not (_is_embedding_or_head_path(name) or _is_norm_or_router_path(name))


def _format_bytes(num_bytes: int) -> str:
    if num_bytes >= 1024**3:
        return f"{num_bytes / (1024**3):.2f} GiB"
    if num_bytes >= 1024**2:
        return f"{num_bytes / (1024**2):.1f} MiB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KiB"
    return f"{num_bytes} B"


def _format_params(num_params: int) -> str:
    if num_params >= 10**9:
        return f"{num_params / 10**9:.2f}B"
    if num_params >= 10**6:
        return f"{num_params / 10**6:.1f}M"
    if num_params >= 10**3:
        return f"{num_params / 10**3:.1f}K"
    return str(num_params)


def _resolve_available_vram(available_vram_bytes: int | None) -> int:
    if available_vram_bytes is not None:
        return int(available_vram_bytes)
    if torch.cuda.is_available():
        with suppress(Exception):
            return int(torch.cuda.get_device_properties(0).total_memory)
    return _DEFAULT_REFERENCE_VRAM_BYTES


def _estimate_kv_bytes_from_config(
    config: Any,
    *,
    batch_size: int,
    seq_len: int,
) -> int:
    text_cfg = _resolve_text_config(config)
    if text_cfg is None:
        return 0

    num_layers = (
        _positive_int(_cfg_get(text_cfg, "num_hidden_layers"))
        or _positive_int(_cfg_get(text_cfg, "n_layer"))
        or _positive_int(_cfg_get(text_cfg, "num_layers"))
    )
    hidden_size = (
        _positive_int(_cfg_get(text_cfg, "hidden_size"))
        or _positive_int(_cfg_get(text_cfg, "n_embd"))
        or _positive_int(_cfg_get(text_cfg, "d_model"))
    )
    if num_layers is None or hidden_size is None:
        return 0

    # DeepSeek MLA stores compressed latent KV + decoupled RoPE key per token.
    kv_lora_rank = _positive_int(_cfg_get(text_cfg, "kv_lora_rank"))
    if kv_lora_rank is not None:
        qk_rope_head_dim = _positive_int(_cfg_get(text_cfg, "qk_rope_head_dim")) or 64
        per_layer_per_token = (kv_lora_rank + qk_rope_head_dim) * _FP16_BYTES_PER_PARAM
        return int(num_layers * batch_size * seq_len * per_layer_per_token)

    num_heads = (
        _positive_int(_cfg_get(text_cfg, "num_attention_heads"))
        or _positive_int(_cfg_get(text_cfg, "n_head"))
        or 1
    )
    num_kv_heads = (
        _positive_int(_cfg_get(text_cfg, "num_key_value_heads"))
        or _positive_int(_cfg_get(text_cfg, "num_kv_heads"))
        or num_heads
    )
    head_dim = _positive_int(_cfg_get(text_cfg, "head_dim")) or max(
        1, hidden_size // num_heads
    )
    # 2 tensors (K and V) * FP16 bytes per element.
    return int(
        2
        * num_layers
        * batch_size
        * seq_len
        * num_kv_heads
        * head_dim
        * _FP16_BYTES_PER_PARAM
    )


def _count_moe_layers(text_cfg: Any, num_layers: int, num_routed_experts: int) -> int:
    if num_routed_experts <= 0 or num_layers <= 0:
        return 0

    first_k_dense = _cfg_get(text_cfg, "first_k_dense_replace", 0)
    if not isinstance(first_k_dense, int) or isinstance(first_k_dense, bool):
        first_k_dense = 0
    first_k_dense = max(0, first_k_dense)

    raw_mlp_only = _cfg_get(text_cfg, "mlp_only_layers", ())
    mlp_only: set[int] = (
        {idx for idx in raw_mlp_only if isinstance(idx, int)}
        if isinstance(raw_mlp_only, Sequence)
        and not isinstance(raw_mlp_only, (str, bytes))
        else set()
    )

    sparse_step = (
        _positive_int(_cfg_get(text_cfg, "decoder_sparse_step"))
        or _positive_int(_cfg_get(text_cfg, "interleave_moe_layer_step"))
        or 1
    )

    moe_layers = 0
    for layer_idx in range(num_layers):
        if layer_idx < first_k_dense or layer_idx in mlp_only:
            continue
        if sparse_step == 1 or (layer_idx + 1) % sparse_step == 0:
            moe_layers += 1
    return moe_layers


def _estimate_params_from_config(config: Any) -> tuple[int, int, int, int]:
    """Return (total_params, backbone_params, routed_expert_params, fp16_only_params)."""
    text_cfg = _resolve_text_config(config)
    hidden_size = (
        _positive_int(_cfg_get(text_cfg, "hidden_size"))
        or _positive_int(_cfg_get(text_cfg, "n_embd"))
        or _positive_int(_cfg_get(text_cfg, "d_model"))
    )
    num_layers = (
        _positive_int(_cfg_get(text_cfg, "num_hidden_layers"))
        or _positive_int(_cfg_get(text_cfg, "n_layer"))
        or _positive_int(_cfg_get(text_cfg, "num_layers"))
    )
    vocab_size = _positive_int(_cfg_get(text_cfg, "vocab_size"))
    if hidden_size is None or num_layers is None or vocab_size is None:
        raise ValueError(
            "Config must define positive hidden_size (or n_embd/d_model), "
            "num_hidden_layers (or n_layer), and vocab_size"
        )

    num_heads = (
        _positive_int(_cfg_get(text_cfg, "num_attention_heads"))
        or _positive_int(_cfg_get(text_cfg, "n_head"))
        or 1
    )
    num_kv_heads = (
        _positive_int(_cfg_get(text_cfg, "num_key_value_heads"))
        or _positive_int(_cfg_get(text_cfg, "num_kv_heads"))
        or num_heads
    )
    head_dim = _positive_int(_cfg_get(text_cfg, "head_dim")) or max(
        1, hidden_size // num_heads
    )
    intermediate_size = (
        _positive_int(_cfg_get(text_cfg, "intermediate_size"))
        or _positive_int(_cfg_get(text_cfg, "n_inner"))
        or 4 * hidden_size
    )
    tie_embeddings = bool(_cfg_get(text_cfg, "tie_word_embeddings", False))

    embed_params = vocab_size * hidden_size
    lm_head_params = 0 if tie_embeddings else vocab_size * hidden_size

    # Attention projections per layer.
    kv_lora_rank = _positive_int(_cfg_get(text_cfg, "kv_lora_rank"))
    if kv_lora_rank is not None:
        q_lora_rank = _positive_int(_cfg_get(text_cfg, "q_lora_rank"))
        qk_nope = _positive_int(_cfg_get(text_cfg, "qk_nope_head_dim")) or head_dim
        qk_rope = _positive_int(_cfg_get(text_cfg, "qk_rope_head_dim")) or 64
        v_head_dim = _positive_int(_cfg_get(text_cfg, "v_head_dim")) or head_dim
        qk_dim = qk_nope + qk_rope
        if q_lora_rank is not None:
            q_params = hidden_size * q_lora_rank + q_lora_rank * (num_heads * qk_dim)
        else:
            q_params = hidden_size * (num_heads * qk_dim)
        kv_params = hidden_size * (kv_lora_rank + qk_rope) + kv_lora_rank * (
            num_heads * (qk_nope + v_head_dim)
        )
        o_params = (num_heads * v_head_dim) * hidden_size
        attn_params_per_layer = q_params + kv_params + o_params
    else:
        q_dim = num_heads * head_dim
        kv_dim = num_kv_heads * head_dim
        attn_params_per_layer = (
            hidden_size * q_dim + 2 * hidden_size * kv_dim + q_dim * hidden_size
        )

    norms_per_layer = 2 * hidden_size
    final_norm_params = hidden_size

    # Detect MoE expert counts from standard HF config fields.
    num_routed_experts = (
        _positive_int(_cfg_get(text_cfg, "num_local_experts"))
        or _positive_int(_cfg_get(text_cfg, "n_routed_experts"))
        or _positive_int(_cfg_get(text_cfg, "num_experts"))
        or 0
    )

    model_type = str(_cfg_get(text_cfg, "model_type", "")).lower()
    mlp_projections = (
        2 if model_type in {"gpt2", "gpt_neox", "opt", "bloom", "falcon"} else 3
    )

    moe_layers = _count_moe_layers(text_cfg, num_layers, num_routed_experts)
    dense_layers = num_layers - moe_layers

    dense_mlp_width = (
        _positive_int(_cfg_get(text_cfg, "intermediate_size_mlp")) or intermediate_size
    )
    dense_mlp_params = dense_layers * mlp_projections * hidden_size * dense_mlp_width

    moe_intermediate = (
        _positive_int(_cfg_get(text_cfg, "moe_intermediate_size"))
        or _positive_int(_cfg_get(text_cfg, "intermediate_size_moe"))
        or intermediate_size
    )
    routed_expert_params = (
        moe_layers
        * num_routed_experts
        * mlp_projections
        * hidden_size
        * moe_intermediate
    )
    router_params = moe_layers * hidden_size * num_routed_experts

    # Shared experts live on the resident backbone, separate from cold routed experts.
    shared_expert_params = 0
    if moe_layers > 0:
        shared_intermediate = _positive_int(
            _cfg_get(text_cfg, "shared_expert_intermediate_size")
        )
        n_shared = _positive_int(_cfg_get(text_cfg, "n_shared_experts"))
        if shared_intermediate is not None:
            shared_expert_params = (
                moe_layers * mlp_projections * hidden_size * shared_intermediate
            )
        elif n_shared is not None:
            shared_expert_params = (
                moe_layers * n_shared * mlp_projections * hidden_size * moe_intermediate
            )
        elif "llama4" in model_type:
            shared_expert_params = (
                moe_layers * mlp_projections * hidden_size * dense_mlp_width
            )

    # Optional Engram / cold lookup table parameters (e.g., DeepSeek-V4 style).
    engram_vocab = _positive_int(_cfg_get(text_cfg, "engram_vocab_size")) or 0
    engram_dim = _positive_int(_cfg_get(text_cfg, "engram_dim")) or hidden_size
    engram_params = engram_vocab * engram_dim

    # Optional vision/audio tower parameters on multimodal configs.
    multimodal_params = 0
    for tower_key in ("vision_config", "audio_config"):
        tower = _cfg_get(config, tower_key)
        if tower is None:
            continue
        t_hidden = _positive_int(_cfg_get(tower, "hidden_size")) or _positive_int(
            _cfg_get(tower, "d_model")
        )
        t_layers = (
            _positive_int(_cfg_get(tower, "num_hidden_layers"))
            or _positive_int(_cfg_get(tower, "depth"))
            or _positive_int(_cfg_get(tower, "encoder_layers"))
        )
        if t_hidden is not None and t_layers is not None:
            t_inter = (
                _positive_int(_cfg_get(tower, "intermediate_size")) or 4 * t_hidden
            )
            multimodal_params += t_layers * (
                4 * t_hidden * t_hidden + 2 * t_hidden * t_inter
            )

    backbone_params = (
        embed_params
        + lm_head_params
        + num_layers * (attn_params_per_layer + norms_per_layer)
        + final_norm_params
        + dense_mlp_params
        + router_params
        + shared_expert_params
        + engram_params
        + multimodal_params
    )
    total_params = backbone_params + routed_expert_params
    fp16_only_params = (
        embed_params
        + lm_head_params
        + num_layers * norms_per_layer
        + final_norm_params
        + router_params
        + engram_params
    )
    return total_params, backbone_params, routed_expert_params, fp16_only_params


def estimate_model_memory(
    config_or_model: nn.Module | PretrainedConfig | Mapping[str, Any],
    *,
    batch_size: int = 16,
    seq_len: int = 256,
    available_vram_bytes: int | None = None,
) -> MemoryEstimate:
    """Estimate FP16, NF4, backbone, routed-expert, and KV-cache memory requirements.

    Supports live ``nn.Module`` instances (including zero-RAM ``meta``-device models
    and ``PeftModel`` wrappers) as well as HuggingFace ``PretrainedConfig`` objects
    and plain configuration dictionaries.
    """
    if isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size!r}")
    if isinstance(seq_len, bool) or seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len!r}")
    if available_vram_bytes is not None and (
        isinstance(available_vram_bytes, bool) or available_vram_bytes < 0
    ):
        raise ValueError(
            f"available_vram_bytes must be non-negative, got {available_vram_bytes!r}"
        )

    if isinstance(config_or_model, nn.Module):
        base = (
            config_or_model.get_base_model()
            if isinstance(config_or_model, PeftModel)
            else config_or_model
        )
        total_params = 0
        routed_expert_params = 0
        quantizable_params = 0
        fp16_only_params = 0
        for name, param in base.named_parameters(remove_duplicate=True):
            numel = int(param.numel())
            total_params += numel
            if _is_routed_expert_path(name, param_ndim=param.ndim):
                routed_expert_params += numel
            if _is_quantizable_param(name, param):
                quantizable_params += numel
            else:
                fp16_only_params += numel
        backbone_params = total_params - routed_expert_params
        config = getattr(base, "config", None)
        estimated_kv_bytes = _estimate_kv_bytes_from_config(
            config, batch_size=batch_size, seq_len=seq_len
        )
    elif isinstance(config_or_model, (PretrainedConfig, Mapping)):
        (
            total_params,
            backbone_params,
            routed_expert_params,
            fp16_only_params,
        ) = _estimate_params_from_config(config_or_model)
        quantizable_params = max(0, total_params - fp16_only_params)
        estimated_kv_bytes = _estimate_kv_bytes_from_config(
            config_or_model, batch_size=batch_size, seq_len=seq_len
        )
    else:
        raise TypeError(
            "config_or_model must be an nn.Module, PretrainedConfig, or config mapping, "
            f"got {type(config_or_model).__name__}"
        )

    total_bytes_fp16 = total_params * _FP16_BYTES_PER_PARAM
    backbone_bytes_fp16 = backbone_params * _FP16_BYTES_PER_PARAM
    routed_expert_bytes_fp16 = routed_expert_params * _FP16_BYTES_PER_PARAM
    total_bytes_nf4 = fp16_only_params * _FP16_BYTES_PER_PARAM + math.ceil(
        quantizable_params * _NF4_BYTES_PER_PARAM
    )

    vram_budget = _resolve_available_vram(available_vram_bytes)
    usable_vram = int(vram_budget * _VRAM_HEADROOM_FACTOR)

    fp16_total = total_bytes_fp16 + estimated_kv_bytes
    nf4_total = total_bytes_nf4 + estimated_kv_bytes
    if fp16_total <= usable_vram:
        recommended_quantization: QuantRecommendation = "none"
        needs_offload = False
    elif nf4_total <= usable_vram:
        recommended_quantization = "bnb_4bit"
        needs_offload = False
    else:
        recommended_quantization = "bnb_4bit"
        needs_offload = True

    summary = (
        f"{_format_params(total_params)} params "
        f"({_format_bytes(total_bytes_fp16)} FP16 / {_format_bytes(total_bytes_nf4)} NF4 | "
        f"backbone {_format_bytes(backbone_bytes_fp16)}, "
        f"routed experts {_format_bytes(routed_expert_bytes_fp16)} | "
        f"KV {_format_bytes(estimated_kv_bytes)}) -> "
        f"quant={recommended_quantization}, offload={'yes' if needs_offload else 'no'}"
    )

    return MemoryEstimate(
        total_params=total_params,
        total_bytes_fp16=total_bytes_fp16,
        total_bytes_nf4=total_bytes_nf4,
        backbone_bytes_fp16=backbone_bytes_fp16,
        routed_expert_bytes_fp16=routed_expert_bytes_fp16,
        estimated_kv_bytes=estimated_kv_bytes,
        recommended_quantization=recommended_quantization,
        needs_offload=needs_offload,
        summary=summary,
    )


@dataclass(frozen=True)
class _ModuleUnit:
    path: str
    params: tuple[tuple[int, int], ...]  # ((id(param), numel), ...)
    layer_index: int | None
    is_routed_expert: bool
    is_cold_table: bool
    is_embedding_or_head: bool
    is_norm_or_router: bool
    is_target_writer: bool


def _collect_atomic_module_units(
    base: nn.Module,
    target_writer_paths: set[str],
) -> list[_ModuleUnit]:
    """Collect non-overlapping parameter-owning modules suitable for an accelerate device_map."""
    units: list[_ModuleUnit] = []
    covered_prefixes: list[str] = []

    def _is_covered(path: str) -> bool:
        return any(
            path == prefix or path.startswith(f"{prefix}.")
            for prefix in covered_prefixes
        )

    for path, module in base.named_modules():
        if not path or _is_covered(path):
            continue
        direct_params = list(module.named_parameters(recurse=False))
        if not direct_params:
            continue

        # If a container owns direct parameters AND also has parameterized children,
        # map the container atomically with all subtree parameters so device_map
        # never contains overlapping ancestor/descendant keys.
        all_params = list(module.named_parameters(recurse=True))
        if len(all_params) > len(direct_params):
            covered_prefixes.append(path)
            params_tuple = tuple((id(p), int(p.numel())) for _, p in all_params)
            has_3d = any(p.ndim == 3 for _, p in all_params)
        else:
            params_tuple = tuple((id(p), int(p.numel())) for _, p in direct_params)
            has_3d = any(p.ndim == 3 for _, p in direct_params)

        units.append(
            _ModuleUnit(
                path=path,
                params=params_tuple,
                layer_index=_extract_layer_index(path),
                is_routed_expert=_is_routed_expert_path(
                    path, param_ndim=3 if has_3d else 2
                ),
                is_cold_table=_is_cold_table_path(path),
                is_embedding_or_head=_is_embedding_or_head_path(path),
                is_norm_or_router=_is_norm_or_router_path(path),
                is_target_writer=path in target_writer_paths,
            )
        )

    return units


def build_backbone_offload_plan(
    model_or_meta: PreTrainedModel | PeftModel | nn.Module,
    *,
    gpu_budget_bytes: int,
    cpu_budget_bytes: int,
    target_layer_indices: Sequence[int] | None = None,
    offload_routed_experts: bool = True,
    offload_embeddings: bool = True,
    dtype_bytes: int = 2,
    gpu_device: int = 0,
) -> OffloadPlan:
    """Build an accelerate-compatible offload plan pinning shared backbone writers on GPU.

    Works directly on ``meta``-device models with zero weight allocation. Places
    targeted shared residual writers (``o_proj``, shared MLP ``down_proj``) and
    norms on GPU first within ``gpu_budget_bytes``, offloads cold routed experts
    and embeddings to ``"cpu"`` within ``cpu_budget_bytes``, and spills excess
    modules cleanly to ``"disk"``.
    """
    if isinstance(gpu_budget_bytes, bool) or gpu_budget_bytes < 0:
        raise ValueError(
            f"gpu_budget_bytes must be non-negative, got {gpu_budget_bytes!r}"
        )
    if isinstance(cpu_budget_bytes, bool) or cpu_budget_bytes < 0:
        raise ValueError(
            f"cpu_budget_bytes must be non-negative, got {cpu_budget_bytes!r}"
        )
    if isinstance(dtype_bytes, bool) or dtype_bytes <= 0:
        raise ValueError(f"dtype_bytes must be positive, got {dtype_bytes!r}")
    if isinstance(gpu_device, bool) or gpu_device < 0:
        raise ValueError(f"gpu_device must be a non-negative int, got {gpu_device!r}")

    base = (
        model_or_meta.get_base_model()
        if isinstance(model_or_meta, PeftModel)
        else model_or_meta
    )

    arch_report = None
    try:
        arch_report = discover_architecture(base)
    except ValueError:
        arch_report = None

    num_layers = arch_report.num_layers if arch_report is not None else 0
    if target_layer_indices is not None:
        target_layers: set[int] = set()
        for raw_idx in target_layer_indices:
            if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
                raise TypeError(
                    f"target_layer_indices must contain integers, got {raw_idx!r}"
                )
            if num_layers > 0 and not 0 <= raw_idx < num_layers:
                raise ValueError(
                    f"target layer index {raw_idx} out of range [0, {num_layers})"
                )
            target_layers.add(raw_idx)
    else:
        target_layers = set(range(num_layers)) if num_layers > 0 else set()

    # Shared residual writers on targeted layers get highest GPU residency priority.
    target_writer_paths: set[str] = set()
    if arch_report is not None:
        for target in arch_report.targets:
            if target_layers and target.layer_index not in target_layers:
                continue
            if offload_routed_experts and (
                target.kind == "fused_expert_param"
                or _is_routed_expert_path(target.module_path)
            ):
                continue
            target_writer_paths.add(target.module_path)

    units = _collect_atomic_module_units(base, target_writer_paths)

    # Partition units into placement priority buckets while preserving module order
    # within each bucket.
    tier1_target_writers: list[_ModuleUnit] = []
    tier2_target_backbone: list[_ModuleUnit] = []
    tier3_other_backbone: list[_ModuleUnit] = []
    forced_offload: list[_ModuleUnit] = []

    for unit in units:
        should_offload = (
            offload_routed_experts and (unit.is_routed_expert or unit.is_cold_table)
        ) or (offload_embeddings and unit.is_embedding_or_head)
        if should_offload:
            forced_offload.append(unit)
            continue

        in_target_layer = (
            unit.layer_index is None
            or not target_layers
            or unit.layer_index in target_layers
        )
        if unit.is_target_writer:
            tier1_target_writers.append(unit)
        elif in_target_layer and (
            unit.is_norm_or_router or unit.layer_index is not None
        ):
            tier2_target_backbone.append(unit)
        else:
            tier3_other_backbone.append(unit)

    # Place norms ahead of wider companion projections inside tier 2 so tiny norms
    # stay GPU-resident even under tight budgets.
    tier2_target_backbone.sort(key=lambda u: 0 if u.is_norm_or_router else 1)

    device_map: dict[str, int | str] = {}
    gpu_modules: list[str] = []
    cpu_modules: list[str] = []
    disk_modules: list[str] = []
    warnings: list[str] = []

    gpu_used = 0
    cpu_used = 0
    disk_used = 0

    # Track placed parameter IDs -> device so tied weights (e.g. embed_tokens & lm_head)
    # share the same device and are never double-counted in memory budgets.
    param_device: dict[int, int | str] = {}

    def _marginal_bytes(unit: _ModuleUnit) -> int:
        return sum(
            numel * dtype_bytes for pid, numel in unit.params if pid not in param_device
        )

    def _shared_device(unit: _ModuleUnit) -> int | str | None:
        for pid, _ in unit.params:
            if pid in param_device:
                return param_device[pid]
        return None

    def _record_placement(
        unit: _ModuleUnit, device: int | str, added_bytes: int
    ) -> None:
        nonlocal gpu_used, cpu_used, disk_used
        device_map[unit.path] = device
        for pid, _ in unit.params:
            param_device.setdefault(pid, device)
        if isinstance(device, int):
            gpu_used += added_bytes
            gpu_modules.append(unit.path)
        elif device == "cpu":
            cpu_used += added_bytes
            cpu_modules.append(unit.path)
        else:
            disk_used += added_bytes
            disk_modules.append(unit.path)

    def _place_offload(unit: _ModuleUnit) -> None:
        tied_dev = _shared_device(unit)
        added = _marginal_bytes(unit)
        if tied_dev is not None and added == 0:
            _record_placement(unit, tied_dev, 0)
            return
        if cpu_used + added <= cpu_budget_bytes:
            _record_placement(unit, "cpu", added)
        else:
            _record_placement(unit, "disk", added)

    def _place_prefer_gpu(
        unit: _ModuleUnit, *, is_critical_writer: bool = False
    ) -> None:
        tied_dev = _shared_device(unit)
        added = _marginal_bytes(unit)
        if tied_dev is not None and added == 0:
            _record_placement(unit, tied_dev, 0)
            return
        if gpu_used + added <= gpu_budget_bytes:
            _record_placement(unit, gpu_device, added)
            return
        if cpu_used + added <= cpu_budget_bytes:
            _record_placement(unit, "cpu", added)
            if is_critical_writer:
                warnings.append(
                    f"Targeted residual writer '{unit.path}' ({_format_bytes(added)}) "
                    "exceeded gpu_budget_bytes and was spilled to CPU."
                )
        else:
            _record_placement(unit, "disk", added)
            if is_critical_writer:
                warnings.append(
                    f"Targeted residual writer '{unit.path}' ({_format_bytes(added)}) "
                    "exceeded both GPU and CPU budgets and was spilled to disk."
                )

    for unit in tier1_target_writers:
        _place_prefer_gpu(unit, is_critical_writer=True)
    for unit in tier2_target_backbone:
        _place_prefer_gpu(unit, is_critical_writer=False)
    for unit in tier3_other_backbone:
        _place_prefer_gpu(unit, is_critical_writer=False)
    for unit in forced_offload:
        _place_offload(unit)

    if gpu_budget_bytes == 0 and units:
        warnings.append("gpu_budget_bytes is 0; no modules were placed on GPU.")
    if disk_modules:
        warnings.append(
            f"{len(disk_modules)} module(s) ({_format_bytes(disk_used)}) overflowed "
            "cpu_budget_bytes onto disk."
        )

    # Restore natural model traversal order for clean readability in reports.
    order_index = {unit.path: idx for idx, unit in enumerate(units)}
    ordered_device_map = {
        path: device_map[path]
        for path in sorted(device_map, key=lambda p: order_index.get(p, 0))
    }
    gpu_modules.sort(key=lambda p: order_index.get(p, 0))
    cpu_modules.sort(key=lambda p: order_index.get(p, 0))
    disk_modules.sort(key=lambda p: order_index.get(p, 0))

    return OffloadPlan(
        device_map=ordered_device_map,
        gpu_resident_modules=gpu_modules,
        cpu_offloaded_modules=cpu_modules,
        disk_offloaded_modules=disk_modules,
        estimated_gpu_bytes=gpu_used,
        estimated_cpu_bytes=cpu_used,
        estimated_disk_bytes=disk_used,
        warnings=warnings,
    )


def _resolve_device_for_path(
    module_path: str,
    device_map: Mapping[str, int | str],
) -> int | str | None:
    if module_path in device_map:
        return device_map[module_path]
    prefix = module_path
    while "." in prefix:
        prefix = prefix.rsplit(".", 1)[0]
        if prefix in device_map:
            return device_map[prefix]
    return device_map.get("")


def _is_gpu_device(device: int | str | None) -> bool:
    if device is None:
        return False
    if isinstance(device, int):
        return not isinstance(device, bool) and device >= 0
    lowered = str(device).strip().lower()
    if lowered in {"cpu", "disk", "meta"} or lowered.startswith(
        ("cpu:", "disk:", "meta:")
    ):
        return False
    return (
        lowered.startswith(("cuda", "mps", "xpu", "hpu", "npu", "rocm"))
        or lowered.isdigit()
    )


def filter_resident_targets(
    targets: Sequence[ResidualTarget],
    offload_plan: OffloadPlan,
) -> tuple[list[ResidualTarget], list[ResidualTarget]]:
    """Partition residual targets into ``(gpu_editable_targets, offloaded_skipped_targets)``.

    Ensures iterative modifiers (such as L-BFGS / ARA) only edit GPU-resident
    targets and never trigger CPU/disk swap thrashing on offloaded experts.
    """
    gpu_resident_set = set(offload_plan.gpu_resident_modules)
    gpu_editable: list[ResidualTarget] = []
    offloaded_skipped: list[ResidualTarget] = []

    for target in targets:
        device = _resolve_device_for_path(target.module_path, offload_plan.device_map)
        if _is_gpu_device(device) or (
            device is None and target.module_path in gpu_resident_set
        ):
            gpu_editable.append(target)
        else:
            offloaded_skipped.append(target)

    return gpu_editable, offloaded_skipped


__all__ = [
    "MemoryEstimate",
    "OffloadPlan",
    "QuantRecommendation",
    "build_backbone_offload_plan",
    "estimate_model_memory",
    "filter_resident_targets",
]
