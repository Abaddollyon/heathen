# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Frontier-scale offload-aware backbone memory estimation and device placement.

Plans surgical edits for massive sparse MoE and giant dense models (100B-600B+)
on finite consumer or workstation GPUs by pinning targeted shared residual
writers (``o_proj``, shared MLP ``down_proj``, norms) on GPU while keeping huge
read-only routed expert banks, vocabulary embeddings, and Engram lookup tables
offloaded to CPU RAM or disk. Offloaded modules are streamed through the GPU one at
a time, so the plan keeps room for the largest of them.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from bitsandbytes.nn import Linear4bit
from peft import PeftModel
from torch import Tensor, nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.pytorch_utils import Conv1D

from .arch import _decoder_layers, discover_architecture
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
    r"(?:^|\.)(?:embed_tokens|embed_tokens_per_layer|lm_head|wte|wpe|word_embeddings|"
    r"embed_in|embed_out|tok_embeddings|output_embeddings|shared)(?:\.|$)",
    re.IGNORECASE,
)
# Routers are only matched as a whole path component, unlike `gate_proj`, which is one
# of the largest matrices of a gated MLP.
_NORM_OR_ROUTER_RE = re.compile(
    r"(?:^|[._])(?:norm|layernorm|rmsnorm)(?:[._]|$)|(?:^|\.)(?:gate|router)(?:\.|$)",
    re.IGNORECASE,
)
_LAYER_INDEX_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)(?:\.|$)")
# Encoders of other modalities number their layers independently of the decoder.
_TOWER_RE = re.compile(
    r"(?:^|[._])(?:vision|visual|image|vit|siglip|clip|audio|speech|encoder)(?:[._]|$)",
    re.IGNORECASE,
)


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
    # Size of the largest offloaded module, which needs room on the GPU while it runs.
    # It is not part of `estimated_gpu_bytes`, which only counts resident modules.
    streaming_reserve_bytes: int = 0

    @property
    def estimated_peak_gpu_bytes(self) -> int:
        """Bytes of all weights on the GPU while the largest offloaded module runs."""
        return self.estimated_gpu_bytes + self.streaming_reserve_bytes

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
            "streaming_reserve_bytes": int(self.streaming_reserve_bytes),
        }


_MISSING = object()


def _cfg_lookup(cfg: Any, key: str) -> tuple[bool, Any]:
    """Return ``(present, value)`` distinguishing missing keys from explicit ``None``."""
    if cfg is None:
        return False, None
    if isinstance(cfg, Mapping):
        if key in cfg:
            return True, cfg[key]
        return False, None
    try:
        value = getattr(cfg, key, _MISSING)
    except Exception:
        return False, None
    if value is _MISSING:
        return False, None
    return True, value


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


def _extract_layer_index(path: str, decoder_prefix: str | None) -> int | None:
    """Return the decoder layer that a path belongs to, ignoring other encoders."""
    if decoder_prefix is None:
        match = _LAYER_INDEX_RE.search(path)
        if match is None or _TOWER_RE.search(path[: match.start()]):
            return None
        return int(match.group(1))
    if not path.startswith(f"{decoder_prefix}."):
        return None
    index = path[len(decoder_prefix) + 1 :].partition(".")[0]
    return int(index) if index.isdigit() else None


def _direct_tensors(module: nn.Module) -> list[tuple[str, Tensor]]:
    return [
        (name, tensor)
        for tensors in (module._parameters, module._buffers)
        for name, tensor in tensors.items()
        if tensor is not None
    ]


def _join(path: str, name: str) -> str:
    return f"{path}.{name}" if path else name


def _all_modules(module: nn.Module, path: str = "") -> Iterator[tuple[str, nn.Module]]:
    """Like `named_modules`, but with every path of a module that is used repeatedly."""
    yield path, module
    for name, child in module._modules.items():
        if child is not None:
            yield from _all_modules(child, _join(path, name))


def _tensor_keys(base: nn.Module) -> dict[int, int]:
    """Map the ID of each tensor to an ID that it shares with the tensors tied to it.

    Models that are created under `init_empty_weights` hold a separate meta tensor for
    each tied weight, so that only their names tell that these are the same.
    """
    named = {
        _join(path, name): tensor
        for path, module in _all_modules(base)
        for name, tensor in _direct_tensors(module)
    }
    keys = {id(tensor): id(tensor) for tensor in named.values()}
    tied = getattr(base, "all_tied_weights_keys", None)
    for target, source in tied.items() if isinstance(tied, Mapping) else ():
        a, b = named.get(target), named.get(source)
        # Tensors with data are only tied if they are the same object.
        if a is not None and b is not None and a.is_meta and b.is_meta:
            old, new = keys[id(a)], keys[id(b)]
            if a.shape == b.shape and old != new:
                keys = {k: new if key == old else key for k, key in keys.items()}
    return keys


def _tensor_bytes(tensor: Tensor, dtype_bytes: int) -> int:
    """Return the size after a conversion that only affects floating-point tensors."""
    itemsize = dtype_bytes if tensor.is_floating_point() else tensor.element_size()
    return int(tensor.numel()) * itemsize


def _is_quantizable_param(path: str, module: nn.Module, name: str) -> bool:
    """Return whether bitsandbytes stores a parameter in 4 bits.

    It replaces plain linear modules, but neither subclasses of these nor raw parameters
    such as fused 3-D experts. Routers are counted as unquantized, which is conservative.
    """
    if name != "weight":
        return False
    if isinstance(module, Linear4bit):
        return True
    return (
        (type(module) is nn.Linear or isinstance(module, Conv1D))
        and not any(part.startswith("lora_") for part in path.split("."))
        and not (
            _is_embedding_or_head_path(path)
            or _is_cold_table_path(path)
            or _is_norm_or_router_path(path)
        )
    )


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
    """Return (total_params, backbone_params, routed_expert_params, fp16_only_params).

    Transformers fuses the routed experts of all its MoE models into 3-D parameters,
    which bitsandbytes doesn't quantize. They are therefore part of the last number.
    """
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

    # Optional Gemma-4 Per-Layer Embeddings (PLE), kept unquantized in BF16/FP16.
    # Respect explicit None / 0 overrides on text_config rather than falling back to root.
    has_text_ple_dim, raw_ple_dim = _cfg_lookup(text_cfg, "hidden_size_per_layer_input")
    if not has_text_ple_dim and text_cfg is not config:
        _, raw_ple_dim = _cfg_lookup(config, "hidden_size_per_layer_input")
    ple_dim = _positive_int(raw_ple_dim) or 0

    has_text_ple_vocab, raw_ple_vocab = _cfg_lookup(
        text_cfg, "vocab_size_per_layer_input"
    )
    if not has_text_ple_vocab and text_cfg is not config:
        _, raw_ple_vocab = _cfg_lookup(config, "vocab_size_per_layer_input")

    if ple_dim > 0:
        # When PLE is enabled and vocab_size_per_layer_input is omitted (None), HF
        # Gemma4TextConfig / Gemma3nTextConfig defaults it to vocab_size. Explicit 0
        # disables PLE.
        if raw_ple_vocab is None:
            ple_vocab = vocab_size
        else:
            ple_vocab = _positive_int(raw_ple_vocab) or 0
    else:
        ple_vocab = 0
    ple_params = ple_vocab * ple_dim * num_layers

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
        + ple_params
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
        + ple_params
        + num_layers * norms_per_layer
        + final_norm_params
        + router_params
        + engram_params
        + routed_expert_params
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

    The NF4 estimate only applies to the weights that bitsandbytes quantizes. Embeddings,
    norms, routers and fused 3-D experts keep their FP16 size, which dominates in MoE models.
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
        buffer_bytes = 0
        keys = _tensor_keys(base)
        seen: set[int] = set()
        for path, module in _all_modules(base):
            for name, tensor in _direct_tensors(module):
                key = keys[id(tensor)]
                if key in seen:
                    continue
                seen.add(key)
                if name in module._buffers:
                    buffer_bytes += _tensor_bytes(tensor, _FP16_BYTES_PER_PARAM)
                    continue
                numel = int(tensor.numel())
                if isinstance(module, Linear4bit) and name == "weight":
                    # Weights that are already quantized are stored in packed form.
                    numel = module.in_features * module.out_features
                total_params += numel
                if _is_routed_expert_path(_join(path, name), param_ndim=tensor.ndim):
                    routed_expert_params += numel
                if _is_quantizable_param(path, module, name):
                    quantizable_params += numel
        backbone_params = total_params - routed_expert_params
        fp16_only_params = total_params - quantizable_params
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
        buffer_bytes = 0
        estimated_kv_bytes = _estimate_kv_bytes_from_config(
            config_or_model, batch_size=batch_size, seq_len=seq_len
        )
    else:
        raise TypeError(
            "config_or_model must be an nn.Module, PretrainedConfig, or config mapping, "
            f"got {type(config_or_model).__name__}"
        )

    total_bytes_fp16 = total_params * _FP16_BYTES_PER_PARAM + buffer_bytes
    backbone_bytes_fp16 = backbone_params * _FP16_BYTES_PER_PARAM + buffer_bytes
    routed_expert_bytes_fp16 = routed_expert_params * _FP16_BYTES_PER_PARAM
    total_bytes_nf4 = fp16_only_params * _FP16_BYTES_PER_PARAM + math.ceil(
        quantizable_params * _NF4_BYTES_PER_PARAM
    )
    total_bytes_nf4 += buffer_bytes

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
class _OwnedTensor:
    owner: str
    name: str  # Includes the path of the owner.
    tensor: Tensor
    is_buffer: bool


@dataclass(frozen=True)
class _ModuleUnit:
    """Module with its submodules, or a single tensor of a module that must be split."""

    path: str
    tensors: Mapping[int, int]  # Key shared by tied tensors -> size in bytes.
    buffer_bytes: int
    layer_index: int | None
    is_offloadable: bool
    is_norm_or_router: bool
    is_target_writer: bool
    # Accelerate only streams modules, so tensors placed by name should be on the GPU.
    is_direct_tensor: bool = False

    @property
    def total_bytes(self) -> int:
        return sum(self.tensors.values())


def _collect_atomic_module_units(
    base: nn.Module,
    target_writer_paths: set[str],
    *,
    decoder_prefix: str | None,
    is_offloadable: Callable[[str, bool], bool],
    dtype_bytes: int,
) -> list[_ModuleUnit]:
    """Partition all parameters and buffers into the entries of an accelerate device_map.

    A module that owns tensors directly is mapped together with its submodules. If these
    don't belong together, e.g. a routed expert bank next to a shared residual writer,
    or if the module is the root, then its own tensors are mapped by their names instead,
    like `infer_auto_device_map` does. No entry is ever a prefix of another one.
    """
    keys = _tensor_keys(base)
    units: list[_ModuleUnit] = []

    def _offloadable(name: str, tensor: Tensor) -> bool:
        return is_offloadable(name, tensor.ndim == 3)

    def _add(path: str, owned: list[_OwnedTensor], *, direct: bool = False) -> None:
        sizes = [(o, _tensor_bytes(o.tensor, dtype_bytes)) for o in owned]
        units.append(
            _ModuleUnit(
                path=path,
                tensors={keys[id(o.tensor)]: size for o, size in sizes},
                buffer_bytes=sum(size for o, size in sizes if o.is_buffer),
                layer_index=_extract_layer_index(path, decoder_prefix),
                is_offloadable=any(_offloadable(o.name, o.tensor) for o in owned),
                is_norm_or_router=_is_norm_or_router_path(path),
                is_target_writer=any(o.owner in target_writer_paths for o in owned),
                is_direct_tensor=direct,
            )
        )

    def _visit(path: str, module: nn.Module) -> None:
        owned = [
            _OwnedTensor(owner_path, _join(owner_path, name), t, name in owner._buffers)
            for owner_path, owner in (
                _all_modules(module, path) if _direct_tensors(module) else ()
            )
            for name, t in _direct_tensors(owner)
        ]
        direct = [o for o in owned if o.owner == path]
        if direct and path:
            layers = {_extract_layer_index(o.owner, decoder_prefix) for o in owned}
            writers = {o.owner in target_writer_paths for o in owned}
            cold = {_offloadable(o.name, o.tensor) for o in owned}
            if len(owned) == len(direct) or (
                len(layers) == 1
                and len(writers) == 1
                and (
                    len(cold) == 1
                    or any(_offloadable(o.name, o.tensor) for o in direct)
                )
            ):
                _add(path, owned)
                return
        for o in direct:
            _add(o.name, [o], direct=True)
        for name, child in module._modules.items():
            if child is not None:
                _visit(_join(path, name), child)

    _visit("", base)
    return units


def _group_tied_units(units: Sequence[_ModuleUnit]) -> list[list[_ModuleUnit]]:
    """Join units that share a tensor, because these have to be on the same device."""
    groups: dict[int, list[_ModuleUnit]] = {}
    group_of: dict[int, int] = {}  # Tensor key -> group.
    for number, unit in enumerate(units):
        members = [unit]
        for joined in sorted({group_of[k] for k in unit.tensors if k in group_of}):
            members = [*groups.pop(joined), *members]
        groups[number] = members
        group_of.update((key, number) for member in members for key in member.tensors)
    return list(groups.values())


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

    Without ``target_layer_indices``, all layers are targeted. An empty sequence targets
    none, so that no residual writer is prioritized.

    Accelerate copies an offloaded module to the GPU while it runs. The resident modules
    therefore leave room for the largest offloaded one within ``gpu_budget_bytes``. If
    that is impossible, then the plan contains a warning, and its
    ``estimated_peak_gpu_bytes`` exceeds the budget.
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

    try:
        arch_report = discover_architecture(base)
        decoder_prefix = _decoder_layers(base)[0]
    except ValueError:
        arch_report = decoder_prefix = None

    num_layers = arch_report.num_layers if arch_report is not None else 0
    # None stands for all layers, unlike an empty set.
    target_layers: set[int] | None = None
    if target_layer_indices is not None:
        target_layers = set()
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

    # Shared residual writers on targeted layers get highest GPU residency priority.
    target_writer_paths: set[str] = set()
    if arch_report is not None:
        for target in arch_report.targets:
            if target_layers is not None and target.layer_index not in target_layers:
                continue
            if offload_routed_experts and (
                target.kind == "fused_expert_param"
                or _is_routed_expert_path(target.module_path)
            ):
                continue
            target_writer_paths.add(target.module_path)

    def _is_offloadable(path: str, has_3d: bool) -> bool:
        return (
            offload_routed_experts
            and (
                _is_routed_expert_path(path, param_ndim=3 if has_3d else 2)
                or _is_cold_table_path(path)
            )
        ) or (offload_embeddings and _is_embedding_or_head_path(path))

    units = _collect_atomic_module_units(
        base,
        target_writer_paths,
        decoder_prefix=decoder_prefix,
        is_offloadable=_is_offloadable,
        dtype_bytes=dtype_bytes,
    )

    def _priority(unit: _ModuleUnit) -> int:
        if unit.is_offloadable:
            return 5
        if unit.is_direct_tensor:
            return 0
        if unit.is_target_writer:
            return 1
        in_target_layer = (
            unit.layer_index is None
            or target_layers is None
            or unit.layer_index in target_layers
        )
        # Tiny norms come first, to stay GPU-resident even under tight budgets.
        if in_target_layer and unit.is_norm_or_router:
            return 2
        if in_target_layer and unit.layer_index is not None:
            return 3
        return 4

    # Tied weights (e.g. embed_tokens & lm_head) share a device and are counted once.
    # Members that aren't tied, such as the bias of an lm_head, move along with them.
    # Within each priority, the order of the modules is preserved.
    groups = sorted(
        _group_tied_units(units), key=lambda group: min(map(_priority, group))
    )

    def _place(reserve: int) -> tuple[dict[str, int | str], dict[int | str, int]]:
        placement: dict[str, int | str] = {}
        used: dict[int | str, int] = {gpu_device: 0, "cpu": 0, "disk": 0}
        for group in groups:
            tensors = {
                key: size for unit in group for key, size in unit.tensors.items()
            }
            added = sum(tensors.values())
            wants_gpu = min(map(_priority, group)) < 5
            device: int | str = "disk"
            if wants_gpu and used[gpu_device] + added <= gpu_budget_bytes - reserve:
                device = gpu_device
            elif used["cpu"] + added <= cpu_budget_bytes:
                device = "cpu"
            used[device] += added
            placement.update((unit.path, device) for unit in group)
        return placement, used

    # A larger reserve can displace further modules, which can be larger than it in turn.
    reserve = 0
    while True:
        device_map, used = _place(reserve)
        largest = max(
            (unit for unit in units if device_map[unit.path] != gpu_device),
            key=lambda unit: unit.total_bytes,
            default=None,
        )
        if largest is None or largest.total_bytes <= reserve:
            break
        reserve = largest.total_bytes
        if reserve >= gpu_budget_bytes:
            # No placement can stream this module, so don't displace others in vain.
            device_map, used = _place(0)
            break

    warnings: list[str] = []
    offloaded = [unit for unit in units if device_map[unit.path] != gpu_device]
    streaming_reserve = 0
    if used[gpu_device]:
        # Without resident modules, accelerate runs everything on the CPU.
        streaming_reserve = max((unit.total_bytes for unit in offloaded), default=0)
    if used[gpu_device] + streaming_reserve > gpu_budget_bytes:
        largest = max(offloaded, key=lambda unit: unit.total_bytes)
        warnings.append(
            f"gpu_budget_bytes ({_format_bytes(gpu_budget_bytes)}) has no room for "
            f"streaming the offloaded module '{largest.path}' "
            f"({_format_bytes(largest.total_bytes)}). Running this plan needs at least "
            f"{_format_bytes(used[gpu_device] + streaming_reserve)} on the GPU."
        )
    for unit in offloaded:
        if unit.is_target_writer:
            spilled = (
                "exceeded gpu_budget_bytes and was spilled to CPU."
                if device_map[unit.path] == "cpu"
                else "exceeded both GPU and CPU budgets and was spilled to disk."
            )
            warnings.append(
                f"Targeted residual writer '{unit.path}' "
                f"({_format_bytes(unit.total_bytes)}) {spilled}"
            )
        elif unit.is_direct_tensor and used[gpu_device]:
            warnings.append(
                f"'{unit.path}' belongs to a module that is split across devices. It was "
                "offloaded, but accelerate can't stream individual tensors to the GPU."
            )
    offloaded_buffers = sum(unit.buffer_bytes for unit in offloaded)
    if offloaded_buffers and used[gpu_device]:
        warnings.append(
            f"Offloaded modules own {_format_bytes(offloaded_buffers)} of buffers, which "
            "accelerate keeps on the GPU unless offload_buffers=True."
        )

    gpu_modules, cpu_modules, disk_modules = (
        [unit.path for unit in units if device_map[unit.path] == device]
        for device in (gpu_device, "cpu", "disk")
    )
    if gpu_budget_bytes == 0 and units:
        warnings.append("gpu_budget_bytes is 0; no modules were placed on GPU.")
    if disk_modules:
        warnings.append(
            f"{len(disk_modules)} module(s) ({_format_bytes(used['disk'])}) overflowed "
            "cpu_budget_bytes onto disk."
        )

    return OffloadPlan(
        # Use the order of the model for clean readability in reports.
        device_map={unit.path: device_map[unit.path] for unit in units},
        gpu_resident_modules=gpu_modules,
        cpu_offloaded_modules=cpu_modules,
        disk_offloaded_modules=disk_modules,
        estimated_gpu_bytes=used[gpu_device],
        estimated_cpu_bytes=used["cpu"],
        estimated_disk_bytes=used["disk"],
        warnings=warnings,
        streaming_reserve_bytes=streaming_reserve,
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
        # Tensors of a module that is split across devices are mapped by their names.
        device = _resolve_device_for_path(
            f"{target.module_path}.{target.param_name}", offload_plan.device_map
        )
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
