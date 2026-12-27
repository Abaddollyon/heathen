# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Next-Gen Heretic contributors

"""Discover decoder residual writers and edit individual fused MoE experts."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence

import torch
from peft import LoraConfig, PeftModel
from peft.tuners.tuners_utils import BaseTunerLayer
from torch import Tensor, nn
from transformers import PreTrainedModel

from .contracts import ArchReport, ResidualTarget

_ATTN = "attn.o_proj"
_MLP = "mlp.down_proj"
_ATTENTION_PATHS = {
    "self_attn.o_proj",
    "linear_attn.out_proj",
    "self_attn.o_b_proj",
    "conv.out_proj",
    "self_attn.out_proj",
    "mixer.out_proj",
    "mixer.o_proj",
    "mamba.out_proj",
    "attention.dense",
    "self_attention.dense",
}
_MLP_PATHS = {
    "mlp.down_proj",
    "mlp.shared_experts.down_proj",
    "mlp.shared_expert.down_proj",
    "mlp.experts.*.down_proj",
    "block_sparse_moe.experts.*.w2",
    "feed_forward.w2",
    "feed_forward.down_proj",
    "feed_forward.experts.*.w2",
    "mixer.down_proj",
    "mixer.shared_experts.down_proj",
    "mixer.fc2_latent_proj",
    "shared_mlp.output_linear",
    "moe.experts.*.output_linear",
    "mlp.dense_4h_to_h",
}
_EXPERT_OUTPUTS = {"down_proj", "w2", "output_linear"}
_OUTPUT_NAME = re.compile(
    r"(?:^|[._])(?:down_proj|w2|output_linear|o_proj|out_proj|o_b_proj|c_proj|fc2)(?:[._]|$)"
)

# Width alone also matches the *input* axis of fused gate/up projections.
_NON_WRITER = re.compile(
    r"(?:^|[._])(?:w?(?:q|k|v|kv|qkv)|query|key|value|gate|gating|up|router|routing|"
    r"w1|w3|fc1|c_fc|c_attn|in_proj|proj_in|input_linear|dense_h_to_4h|embed|\w*norm)(?:[._]|$)"
)


def _decoder_layers(model: nn.Module) -> tuple[str, nn.ModuleList]:
    for path in (
        "model.language_model.layers",
        "model.language_model.model.layers",
        "language_model.layers",
        "language_model.model.layers",
        "model.layers",
        "transformer.h",
        "gpt_neox.layers",
        "backbone.layers",
        "layers",
        "h",
    ):
        try:
            layers = model.get_submodule(path)
        except AttributeError:
            continue
        if isinstance(layers, nn.ModuleList) and len(layers):
            return path, layers

    # Avoid selecting a (potentially much longer) list of experts inside a block.
    candidates = [
        (path, module)
        for path, module in model.named_modules()
        if isinstance(module, nn.ModuleList)
        and len(module)
        and "experts" not in path.split(".")
        and all(type(block) is type(module[0]) for block in module)
    ]
    if not candidates:
        raise ValueError("Could not locate a non-empty decoder layer list")
    return max(candidates, key=lambda item: len(item[1]))


def _base_parameters(
    layer: nn.Module, path: str = ""
) -> Iterator[tuple[str, nn.Module, str, Tensor]]:
    """Keep canonical checkpoint paths and avoid traversing adapter weights."""
    if isinstance(layer, BaseTunerLayer):
        layer = layer.get_base_layer()
    for name, weight in layer.named_parameters(recurse=False):
        yield path, layer, name, weight
    for name, child in layer.named_children():
        yield from _base_parameters(child, f"{path}.{name}" if path else name)


def _static_component(path: str, ndim: int) -> str | None:
    normalized = re.sub(r"\.\d+\.", ".*.", path)
    if normalized in _ATTENTION_PATHS:
        return _ATTN
    if normalized in _MLP_PATHS or (
        ndim == 3 and path.rsplit(".", 1)[-1] in _EXPERT_OUTPUTS
    ):
        return _MLP
    return None


def _candidate(
    path: str, owner: nn.Module, weight: Tensor, hidden_size: int | None
) -> bool:
    """Keep recognizable output names even when the storage is unsupported."""
    if _OUTPUT_NAME.search(path.lower()):
        return True
    if weight.ndim == 3:
        return hidden_size in weight.shape[1:]
    if isinstance(owner, nn.Linear):
        return owner.out_features == hidden_size
    return weight.ndim == 2 and weight.shape[0] == hidden_size


def _dynamic_component(path: str, owner: nn.Module, weight: Tensor) -> str:
    if any(
        token in path
        for token in ("mlp", "ffn", "feed_forward", "expert", "down", "fc2", "w2")
    ):
        return _MLP
    if any(token in path for token in ("attn", "attention", "mixer", "conv", "o_proj")):
        return _ATTN
    # A projection back from an expanded intermediate space typically ends an MLP.
    if isinstance(owner, nn.Linear):
        return _ATTN if owner.out_features == owner.in_features else _MLP
    return _ATTN if weight.shape[0] == weight.shape[1] else _MLP


def _expert_layout(
    owner: nn.Module, weight: Tensor, hidden_size: int | None
) -> tuple[int, int, bool] | None:
    _, first, second = weight.shape
    flag = getattr(owner, "is_transposed", None)
    if flag is None and (hidden_size is None or first == second):
        return None
    transposed = (
        bool(flag)
        if flag is not None
        else (second == hidden_size and first != hidden_size)
    )
    d_out, d_in = (second, first) if transposed else (first, second)
    if hidden_size is not None and d_out != hidden_size:
        return None
    return d_out, d_in, transposed


def discover_architecture(
    model: PreTrainedModel | PeftModel,
    *,
    overrides: Mapping[str, list[str]] | None = None,
    hidden_size: int | None = None,
) -> ArchReport:
    """Return base-model module paths and local parameter names, even after PEFT.

    Overrides are an explicit selection of relative module or parameter paths.
    Unselected writers and unsafe layouts (including unmarked square experts)
    remain visible by full parameter name in `untargeted_candidates`.
    """
    base = model.get_base_model() if isinstance(model, PeftModel) else model
    prefix, layers = _decoder_layers(base)
    config = getattr(base, "config", None)
    if hidden_size is None:
        text = getattr(config, "text_config", None) or config
        hidden_size = (
            getattr(text, "hidden_size", None)
            or getattr(text, "n_embd", None)
            or getattr(text, "d_model", None)
            or getattr(config, "hidden_size", None)
        )
    if hidden_size is not None and hidden_size <= 0:
        raise ValueError("hidden_size must be positive")

    explicit: dict[str, str] = {}
    for component, paths in (overrides or {}).items():
        for path in paths:
            if explicit.setdefault(path, component) != component:
                raise ValueError(f"Conflicting components for {path}")

    targets: list[ResidualTarget] = []
    untargeted: list[str] = []
    used_static = used_dynamic = False
    for index, layer in enumerate(layers):
        root = f"{prefix}.{index}"
        fallback: list[ResidualTarget] = []
        layer_static = False
        for path, owner, name, weight in _base_parameters(layer):
            key = f"{path}.{name}" if path else name
            projection = path if name == "weight" else key
            component = explicit.get(key) or explicit.get(projection)
            module_path = f"{root}.{path}" if path else root
            full_name = f"{module_path}.{name}"
            if component is None:
                if name.endswith("bias") or _NON_WRITER.search(projection.lower()):
                    continue
                component = _static_component(projection, weight.ndim)
                if component is None and not _candidate(
                    projection, owner, weight, hidden_size
                ):
                    continue
                if overrides is not None:
                    untargeted.append(full_name)
                    continue

            if weight.ndim == 3:
                layout = _expert_layout(owner, weight, hidden_size)
                if layout is None:
                    untargeted.append(full_name)
                    continue
                d_out, d_in, transposed = layout
                target = ResidualTarget(
                    index,
                    component or _MLP,
                    module_path,
                    name,
                    "fused_expert_param",
                    d_out,
                    d_in,
                    num_experts=weight.shape[0],
                    is_transposed=transposed,
                )
            elif (
                isinstance(owner, nn.Linear)
                and name == "weight"
                and (weight.ndim == 2 or getattr(weight, "quant_state", None) is not None)
                and (hidden_size is None or owner.out_features == hidden_size)
            ):
                target = ResidualTarget(
                    index,
                    component or _dynamic_component(path.lower(), owner, weight),
                    module_path,
                    name,
                    "linear",
                    owner.out_features,
                    owner.in_features,
                )
            else:
                untargeted.append(full_name)
                continue

            # Shape-based fused discovery is independent of the linear fallback.
            if component is not None:
                layer_static = True
                targets.append(target)
            elif target.kind == "fused_expert_param":
                used_dynamic = True
                targets.append(target)
            else:
                fallback.append(target)

        if layer_static:
            used_static = True
            untargeted.extend(f"{t.module_path}.{t.param_name}" for t in fallback)
        elif fallback:
            used_dynamic = True
            targets.extend(fallback)

    return ArchReport(
        model_type=getattr(config, "model_type", type(base).__name__),
        num_layers=len(layers),
        targets=targets,
        untargeted_candidates=sorted(untargeted),
        discovery_source=(
            "hybrid"
            if used_static and used_dynamic
            else "dynamic"
            if used_dynamic
            else "static"
        ),
    )


def _expert_view(param: Tensor, expert_index: int, is_transposed: bool) -> Tensor:
    if param.ndim != 3:
        raise ValueError("Expected a 3-D expert parameter")
    if not 0 <= expert_index < param.shape[0]:
        raise IndexError(f"Expert index {expert_index} out of range")
    weight = param[expert_index]
    return weight.T if is_transposed else weight


def extract_expert_weight(
    param: Tensor, expert_index: int, *, is_transposed: bool
) -> Tensor:
    """Return an independent FP32 (d_out, d_in) copy of one expert."""
    view = _expert_view(param, expert_index, is_transposed)
    return view.detach().to(dtype=torch.float32, copy=True)


@torch.no_grad()
def apply_expert_delta(
    param: Tensor,
    expert_index: int,
    delta_2d: Tensor,
    *,
    is_transposed: bool,
    preserve_row_magnitudes: bool = False,
) -> Tensor:
    """Edit one expert in place and return the original fused tensor.

    Row norms are restored in FP32 before rounding to the storage dtype.
    A completely cancelled row retains its original direction and magnitude.
    """
    view = _expert_view(param, expert_index, is_transposed)
    if delta_2d.shape != view.shape:
        raise ValueError(
            f"Expected delta shape {tuple(view.shape)}, got {tuple(delta_2d.shape)}"
        )
    if not param.is_floating_point():
        raise ValueError("Expert edits require a floating-point parameter")
    original = view.float()
    edited = original + delta_2d.to(device=param.device, dtype=torch.float32)
    if preserve_row_magnitudes:
        before = original.norm(dim=1, keepdim=True)
        after = edited.norm(dim=1, keepdim=True)
        # A cancelled row has no new direction. Keep its original vector.
        direction = edited / after.masked_fill(after == 0, 1)
        edited = torch.where(after == 0, original, direction * before)
    view.copy_(edited)
    return param


def build_peft_lora_config(
    arch_report: ArchReport,
    *,
    lora_rank: int,
    include_fused_experts: bool = True,
    components: Sequence[str] | None = None,
) -> LoraConfig:
    """Select exact base-model paths for PEFT's module and parameter adapters."""
    if lora_rank <= 0:
        raise ValueError("lora_rank must be positive")
    modules: set[str] = set()
    parameters: set[str] = set()
    for target in arch_report.targets:
        if components is not None and target.component not in components:
            continue
        if target.kind == "linear":
            modules.add(target.module_path)
        elif include_fused_experts:
            parameters.add(f"{target.module_path}.{target.param_name}")
    if not modules and not parameters:
        raise ValueError("No residual targets selected for LoRA")
    return LoraConfig(
        r=lora_rank,
        lora_alpha=lora_rank,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=sorted(modules),
        target_parameters=sorted(parameters) or None,
    )


def format_arch_coverage_summary(report: ArchReport) -> str:
    """Summarize decoder and component coverage without dumping the model."""
    layers = {target.layer_index for target in report.targets}
    components = Counter(target.component for target in report.targets)
    kinds = Counter(target.kind for target in report.targets)
    experts = sum(target.num_experts or 0 for target in report.targets)
    breakdown = ", ".join(f"{key}={count}" for key, count in sorted(components.items()))
    return (
        f"{report.model_type} ({report.discovery_source}) | "
        f"{len(layers)}/{report.num_layers} layers | "
        f"{kinds['linear']} linear, {kinds['fused_expert_param']} fused ({experts} experts) | "
        f"{breakdown or 'no targets'} | {len(report.untargeted_candidates)} untargeted"
    )
