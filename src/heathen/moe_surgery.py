# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Capture, solve, apply and export per-expert edits of fused 3-D MoE parameters.

Weights are handled in canonical (d_out, d_in) orientation. Only the functions that
read or write a stored parameter know whether its experts are transposed.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any, Literal, NamedTuple, cast

import torch
from peft import PeftModel
from peft.tuners.tuners_utils import BaseTunerLayer
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.hooks import RemovableHandle
from transformers import PreTrainedModel

from .arch import discover_architecture
from .contracts import ResidualTarget

HookMode = Literal["in_place_reversible", "forward_hook"]

_ROUTER_NAMES = ("gate", "router")
_INDEX_KWARG_NAMES = (
    "top_k_index",
    "router_indices",
    "selected_experts",
    "expert_indices",
    "topk_idx",
    "indices",
)
_WEIGHT_KWARG_NAMES = (
    "top_k_weights",
    "routing_weights",
    "router_weights",
    "topk_weight",
    "weights",
)
_PATCHABLE_DTYPES = {torch.float16, torch.bfloat16, torch.float32, torch.float64}
# Rows that shrink below this fraction of their norm have no meaningful direction.
_SINGULAR_ROW_THRESHOLD = 1e-6


@dataclass(frozen=True)
class FusedMoETarget:
    """One fused output projection holding the weights of all experts of a layer."""

    residual: ResidualTarget
    module_name: str
    param_name: str
    layer_index: int
    num_experts: int
    in_features: int
    out_features: int
    is_transposed: bool
    router_module_name: str | None = None

    @property
    def key(self) -> str:
        """Full parameter name, by which statistics and adapters are indexed."""
        return f"{self.module_name}.{self.param_name}"

    @property
    def storage_shape(self) -> tuple[int, int, int]:
        if self.is_transposed:
            return self.num_experts, self.in_features, self.out_features
        return self.num_experts, self.out_features, self.in_features


@dataclass
class ExpertActivationStats:
    """Inputs of one fused projection, sampled separately for each expert.

    Experts without tokens have a zero count and no entry in `inputs`.
    """

    num_experts: int
    in_features: int
    token_counts: Tensor
    # Expert index -> FP32 CPU tensor of shape (kept tokens, in_features).
    inputs: dict[int, Tensor] = field(default_factory=dict)
    _priorities: dict[int, Tensor] = field(default_factory=dict, repr=False)

    @classmethod
    def empty(cls, target: FusedMoETarget) -> ExpertActivationStats:
        counts = torch.zeros(target.num_experts, dtype=torch.int64)
        return cls(target.num_experts, target.in_features, counts)

    @property
    def active_experts(self) -> list[int]:
        return self.token_counts.nonzero().flatten().tolist()

    @property
    def cold_experts(self) -> list[int]:
        return (self.token_counts == 0).nonzero().flatten().tolist()

    def expert_inputs(self, expert_idx: int) -> Tensor:
        """Return the kept inputs, with zero rows for a cold expert."""
        if not 0 <= expert_idx < self.num_experts:
            raise IndexError(f"Expert index {expert_idx} out of range")
        kept = self.inputs.get(expert_idx)
        return torch.empty(0, self.in_features) if kept is None else kept

    def record(
        self,
        expert_idx: int,
        count: int,
        compute: Callable[[Tensor], Tensor],
        *,
        limit: int,
        generator: torch.Generator,
    ) -> None:
        """Add `count` tokens, keeping a uniform sample of at most `limit` overall.

        `compute` maps indices of the new tokens to their inputs. Sampling keeps the
        first prompts from filling the quota of an expert on their own.
        """
        if not 0 <= expert_idx < self.num_experts:
            raise IndexError(f"Expert index {expert_idx} out of range")
        if count < 0:
            raise ValueError("count must be non-negative")
        if count == 0:
            return
        self.token_counts[expert_idx] += count
        kept = self.expert_inputs(expert_idx)
        priorities = torch.rand(count, generator=generator, dtype=torch.float64)
        if expert_idx in self._priorities:
            priorities = torch.cat((self._priorities[expert_idx], priorities))
        chosen = priorities.topk(min(limit, len(priorities))).indices.sort().values
        old, new = chosen[chosen < len(kept)], chosen[chosen >= len(kept)] - len(kept)
        rows = [kept[old]]
        if len(new):
            rows.append(compute(new).detach().to("cpu", torch.float32))
        self.inputs[expert_idx] = torch.cat(rows)
        self._priorities[expert_idx] = priorities[chosen]


class ExpertDelta(NamedTuple):
    """Factors of one expert's edit s * (W + scaling * B A)."""

    lora_A: Tensor
    lora_B: Tensor
    row_scale: Tensor | None


@dataclass(frozen=True)
class FusedMoEAdapter:
    """Sparse bundle of low-rank expert edits. Missing experts are not edited.

    Row scales are only valid for the base weights and scaling they were computed
    with, so use `from_factors` to rebuild the adapter if either changes.
    """

    num_experts: int
    in_features: int
    out_features: int
    is_transposed: bool
    experts: dict[int, ExpertDelta]
    scaling: float = 1.0
    preserve_row_magnitudes: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.scaling):
            raise ValueError("scaling must be finite")
        for index, (A, B, scale) in self.experts.items():
            if not 0 <= index < self.num_experts:
                raise IndexError(f"Expert index {index} out of range")
            _check_factors(A, B, self.out_features, self.in_features, index)
            if (scale is not None) != self.preserve_row_magnitudes:
                raise ValueError(
                    "Row scales are required if and only if row magnitudes are preserved"
                )
            if scale is not None and scale.shape != (self.out_features,):
                raise ValueError(f"Invalid row scale shape for expert {index}")
            if not all(torch.isfinite(t).all() for t in (A, B, scale) if t is not None):
                raise ValueError(f"Nonfinite factors for expert {index}")

    @classmethod
    @torch.no_grad()
    def from_factors(
        cls,
        base_param: Tensor,
        factors: Mapping[int, tuple[Tensor, Tensor]],
        target: FusedMoETarget,
        *,
        scaling: float = 1.0,
        preserve_row_magnitudes: bool = True,
    ) -> FusedMoEAdapter:
        """Bundle (A, B) pairs from any solver and compute their row scales.

        If row magnitudes are preserved, rows that are zero or that the edit would
        cancel have no direction to rescale, so they keep their original values.
        """
        if not math.isfinite(scaling):
            raise ValueError("scaling must be finite")
        _check_storage(base_param, target)
        experts = {}
        for index, (A, B) in sorted(factors.items()):
            A, B = (t.detach().to("cpu", torch.float32, copy=True) for t in (A, B))
            _check_factors(A, B, target.out_features, target.in_features, index)
            scale = None
            if preserve_row_magnitudes:
                W = _expert_weight(base_param, index, target.is_transposed)
                norms = W.norm(dim=1)
                # Use the factors as rounded to the adapter's precision.
                edited = (W + scaling * (B.to(W) @ A.to(W))).norm(dim=1)
                frozen = edited <= _SINGULAR_ROW_THRESHOLD * norms
                frozen |= norms == 0
                scale = norms / edited.masked_fill(frozen, 1)
                scale = scale.masked_fill(frozen, 1).to("cpu", torch.float32)
                B.masked_fill_(frozen.cpu()[:, None], 0)
            experts[index] = ExpertDelta(A, B, scale)
        return cls(
            target.num_experts,
            target.in_features,
            target.out_features,
            target.is_transposed,
            experts,
            scaling,
            preserve_row_magnitudes,
        )

    def materialized_expert_delta(self, expert_idx: int) -> Tensor:
        """Return scaling * B A as (d_out, d_in), before any row rescaling."""
        if not 0 <= expert_idx < self.num_experts:
            raise IndexError(f"Expert index {expert_idx} out of range")
        delta = self.experts.get(expert_idx)
        if delta is None:
            return torch.zeros(self.out_features, self.in_features)
        return self.scaling * (delta.lora_B @ delta.lora_A)

    @torch.no_grad()
    def effective_expert_weight(self, base_param: Tensor, expert_idx: int) -> Tensor:
        """Return the edited FP32 weight of one expert as (d_out, d_in)."""
        W = _expert_weight(base_param, expert_idx, self.is_transposed)
        return self._edit(W, expert_idx).to(base_param.device, torch.float32)

    def _edit(self, W: Tensor, expert_idx: int) -> Tensor:
        delta = self.experts.get(expert_idx)
        if delta is None:
            return W
        edited = W + self.scaling * (delta.lora_B.to(W) @ delta.lora_A.to(W))
        if delta.row_scale is not None:
            edited = edited * delta.row_scale.to(W)[:, None]
        return edited


@dataclass(frozen=True)
class FusedMoECoverageReport:
    """Expert coverage of a set of fused edits. Expert counts span all parameters."""

    fused_params: int
    total_experts: int
    # Experts that received at least one token during calibration.
    active_experts: int
    cold_experts: int
    edited_experts: int
    # Active experts without an edit, e.g. because they received too few tokens.
    skipped_experts: int
    # Largest difference between the live weights and the export transform,
    # or None if no weights are currently patched in place.
    max_parity_error: float | None = None


def _check_factors(A: Tensor, B: Tensor, d_out: int, d_in: int, expert: int) -> None:
    if (
        A.ndim != 2
        or B.ndim != 2
        or A.shape[0] != B.shape[1]
        or (B.shape[0], A.shape[1]) != (d_out, d_in)
    ):
        raise ValueError(
            f"Factor shapes B={tuple(B.shape)}, A={tuple(A.shape)} of expert "
            f"{expert} don't match ({d_out}, {d_in})"
        )


def _double(tensor: Tensor) -> Tensor:
    """Convert to FP64, which MPS does not support."""
    tensor = tensor.detach()
    return (tensor.cpu() if tensor.device.type == "mps" else tensor).double()


def _expert_weight(param: Tensor, expert_idx: int, is_transposed: bool) -> Tensor:
    """Return an FP64 (d_out, d_in) copy of one expert."""
    if param.ndim != 3:
        raise ValueError("Expected a 3-D expert parameter")
    if not param.is_floating_point():
        raise ValueError("Expert edits require a floating-point parameter")
    if not 0 <= expert_idx < param.shape[0]:
        raise IndexError(f"Expert index {expert_idx} out of range")
    weight = _double(param[expert_idx])
    return weight.T if is_transposed else weight


def _check_storage(weight: Tensor, target: FusedMoETarget) -> None:
    if tuple(weight.shape) != target.storage_shape:
        raise ValueError(
            f"Expected shape {target.storage_shape} for {target.key}, "
            f"got {tuple(weight.shape)}"
        )
    if weight.is_meta:
        raise ValueError(f"{target.key} is offloaded and has no data")


def _check_adapter(adapter: FusedMoEAdapter, target: FusedMoETarget) -> None:
    for name in ("num_experts", "in_features", "out_features", "is_transposed"):
        if getattr(adapter, name) != getattr(target, name):
            raise ValueError(f"The adapter's {name} doesn't match {target.key}")


def _container(
    model: PreTrainedModel | PeftModel, target: FusedMoETarget
) -> tuple[nn.Module, Tensor]:
    """Return the module that owns and runs the experts, and its fused parameter."""
    base = model.get_base_model() if isinstance(model, PeftModel) else model
    module = base.get_submodule(target.module_name)
    while isinstance(module, BaseTunerLayer):
        module = module.get_base_layer()
    return module, getattr(module, target.param_name)


def discover_fused_moe_targets(
    model: PreTrainedModel | PeftModel,
) -> list[FusedMoETarget]:
    """List all fused output projections with their layout and sibling router."""
    base = model.get_base_model() if isinstance(model, PeftModel) else model
    targets = []
    for residual in discover_architecture(model).targets:
        if residual.kind != "fused_expert_param":
            continue
        assert residual.num_experts is not None
        parent_name = residual.module_path.rpartition(".")[0]
        siblings = dict(base.get_submodule(parent_name).named_children())
        router = next((name for name in _ROUTER_NAMES if name in siblings), None)
        targets.append(
            FusedMoETarget(
                residual=residual,
                module_name=residual.module_path,
                param_name=residual.param_name,
                layer_index=residual.layer_index,
                num_experts=residual.num_experts,
                in_features=residual.d_in,
                out_features=residual.d_out,
                is_transposed=residual.is_transposed,
                router_module_name=(
                    (f"{parent_name}.{router}" if parent_name else router)
                    if router
                    else None
                ),
            )
        )
    return targets


def _up_projection(container: nn.Module, target: FusedMoETarget) -> str:
    for name in ("gate_up_proj", "up_proj"):
        weight = getattr(container, name, None)
        if isinstance(weight, Tensor) and weight.ndim == 3:
            return name
    raise ValueError(
        f"Can't reconstruct the inputs of {target.key}: "
        f"{type(container).__name__} has no fused up projection"
    )


def _validate_up_projection(container: nn.Module, target: FusedMoETarget) -> str:
    name = _up_projection(container, target)
    weight = getattr(container, name)
    if (
        weight.is_meta
        or weight.is_quantized
        or getattr(weight, "quant_state", None) is not None
        or weight.dtype not in _PATCHABLE_DTYPES
    ):
        raise ValueError(
            f"Can't reconstruct the inputs of {target.key}: "
            f"{name} has unsupported dtype {weight.dtype}"
        )
    return name


def _extract_route_values(
    container: nn.Module,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> list[Any]:
    """Bind forward arguments, unpacking *args/**kwargs wrappers when present."""
    fn: Any = container.forward
    sig = inspect.signature(fn)
    has_varargs = any(
        p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        for p in sig.parameters.values()
    )
    if has_varargs:
        # Unwrap Accelerate-style forward hooks that stash the original method.
        old_forward = getattr(container, "_old_forward", None)
        if callable(old_forward):
            old_sig = inspect.signature(old_forward)
            old_has_varargs = any(
                p.kind
                in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                for p in old_sig.parameters.values()
            )
            if not old_has_varargs:
                sig = old_sig
                has_varargs = False

    bound = sig.bind(*args, **kwargs)
    bound.apply_defaults()
    if not has_varargs:
        return list(bound.arguments.values())

    positional: list[Any] = []
    named: dict[str, Any] = {}
    for name, value in bound.arguments.items():
        kind = sig.parameters[name].kind
        if kind == inspect.Parameter.VAR_POSITIONAL:
            positional.extend(value)
        elif kind == inspect.Parameter.VAR_KEYWORD:
            named.update(value)
        else:
            positional.append(value)

    if not named:
        return positional

    if positional:
        hidden_arg = positional[0]
        rest = positional[1:]
    elif "hidden_states" in named:
        hidden_arg = named.pop("hidden_states")
        rest = []
    else:
        raise ValueError(f"Unsupported arguments of {type(container).__name__}")

    if not rest and not named:
        return [hidden_arg]
    if not named:
        return [hidden_arg, *rest]

    index_matches = [k for k in _INDEX_KWARG_NAMES if k in named]
    weight_matches = [k for k in _WEIGHT_KWARG_NAMES if k in named]
    if len(index_matches) > 1 or len(weight_matches) > 1:
        raise ValueError(f"Ambiguous routing arguments of {type(container).__name__}")
    index_val = named.pop(index_matches[0]) if index_matches else None
    weight_val = named.pop(weight_matches[0]) if weight_matches else None
    if named:
        raise ValueError(
            f"Unsupported keyword arguments of {type(container).__name__}: "
            f"{', '.join(sorted(named))}"
        )
    if len(rest) == 0 and index_matches and weight_matches:
        return [hidden_arg, index_val, weight_val]
    if len(rest) == 1 and not index_matches and weight_matches:
        return [hidden_arg, rest[0], weight_val]
    raise ValueError(f"Unsupported arguments of {type(container).__name__}")


def _route_with_layout(
    container: nn.Module,
    target: FusedMoETarget,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    attention_mask: Tensor | None = None,
) -> tuple[Tensor, Iterator[tuple[int, Tensor, Tensor | None]], bool]:
    """Return flat states, per-expert routes, and whether inputs use expanded expert layout."""
    values = _extract_route_values(container, args, kwargs)
    if not values or not isinstance(values[0], Tensor) or values[0].ndim < 2:
        raise ValueError(
            f"Expected hidden states tensor of rank >= 2 for {type(container).__name__}"
        )
    raw_hidden = values[0]
    hidden = raw_hidden.reshape(-1, raw_hidden.shape[-1])
    num_tokens = hidden.shape[0]

    if len(values) == 1:
        if raw_hidden.ndim > 2 and not (
            raw_hidden.ndim == 3 and raw_hidden.shape[0] == target.num_experts
        ):
            raise ValueError(
                f"Expected expanded states for {target.num_experts} experts in "
                f"{type(container).__name__}, got shape {tuple(raw_hidden.shape)}"
            )
        if num_tokens % target.num_experts != 0:
            raise ValueError(
                f"Expected expanded states divisible by {target.num_experts} experts "
                f"in {type(container).__name__}, got {num_tokens} rows"
            )
        tokens_per_expert = num_tokens // target.num_experts
        valid_mask: Tensor | None = None
        if attention_mask is not None:
            valid_flat = attention_mask.reshape(-1).bool()
            if valid_flat.numel() != tokens_per_expert:
                raise ValueError(
                    f"attention_mask has {valid_flat.numel()} entries, expected "
                    f"{tokens_per_expert} for {target.key}"
                )
            valid_mask = valid_flat.to(hidden.device)

        def expanded() -> Iterator[tuple[int, Tensor, Tensor | None]]:
            # Llama 4 passes one weighted copy of all states per expert,
            # in which the tokens not routed to that expert are zero.
            routed = hidden.reshape(
                target.num_experts, tokens_per_expert, hidden.shape[-1]
            ).any(dim=-1)
            if valid_mask is not None:
                routed = routed & valid_mask.unsqueeze(0)
            for expert in routed.any(dim=-1).nonzero().flatten().tolist():
                rows = routed[expert].nonzero().flatten()
                yield expert, rows + expert * tokens_per_expert, None

        return hidden, expanded(), True

    if len(values) == 3:
        raw_index, raw_weights = values[1], values[2]
        if not isinstance(raw_index, Tensor) or not isinstance(raw_weights, Tensor):
            raise ValueError(
                f"Expected tensor routing indices and weights for "
                f"{type(container).__name__}"
            )
        if (raw_index.ndim == 1 and raw_index.shape[0] == num_tokens) or tuple(
            raw_index.shape
        ) == tuple(raw_hidden.shape[:-1]):
            index = raw_index.reshape(num_tokens, 1)
        elif (
            raw_index.ndim >= 2
            and raw_index.shape[-1] > 0
            and raw_index.reshape(-1, raw_index.shape[-1]).shape[0] == num_tokens
        ):
            index = raw_index.reshape(num_tokens, raw_index.shape[-1])
        else:
            raise ValueError(
                f"Routing index shape {tuple(raw_index.shape)} doesn't match "
                f"{num_tokens} tokens in {type(container).__name__}"
            )

        if raw_weights.shape == raw_index.shape or raw_weights.shape == index.shape:
            weights = raw_weights.reshape(index.shape)
        elif index.shape[1] == 1 and (
            (raw_weights.ndim == 1 and raw_weights.shape[0] == num_tokens)
            or tuple(raw_weights.shape) == tuple(raw_hidden.shape[:-1])
            or (
                raw_weights.ndim >= 2
                and raw_weights.shape[-1] == 1
                and raw_weights.numel() == num_tokens
            )
        ):
            weights = raw_weights.reshape(num_tokens, 1)
        elif (
            raw_weights.ndim >= 2
            and raw_weights.shape[-1] == index.shape[1]
            and raw_weights.numel() == index.numel()
        ):
            weights = raw_weights.reshape(index.shape)
        else:
            raise ValueError(
                f"Routing weights shape {tuple(raw_weights.shape)} doesn't match "
                f"routing index shape {tuple(index.shape)} in {type(container).__name__}"
            )

        valid_selected: Tensor | None = None
        if attention_mask is not None:
            valid_flat = attention_mask.reshape(-1).bool()
            if valid_flat.numel() != num_tokens:
                raise ValueError(
                    f"attention_mask has {valid_flat.numel()} entries, expected "
                    f"{num_tokens} for {target.key}"
                )
            valid_selected = valid_flat.to(index.device)

        def selected() -> Iterator[tuple[int, Tensor, Tensor | None]]:
            for expert in index.unique().tolist():
                # Expert parallelism marks experts on other devices by larger indices.
                if 0 <= expert < target.num_experts:
                    rows, position = torch.where(index == expert)
                    if valid_selected is not None:
                        keep = valid_selected[rows]
                        rows, position = rows[keep], position[keep]
                        if len(rows) == 0:
                            continue
                    yield expert, rows, weights[rows, position]

        return hidden, selected(), False

    raise ValueError(f"Unsupported arguments of {type(container).__name__}")


def _route(
    container: nn.Module,
    target: FusedMoETarget,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    attention_mask: Tensor | None = None,
) -> tuple[Tensor, Iterator[tuple[int, Tensor, Tensor | None]]]:
    """Return the flat states and, per expert, their row indices and routing weights."""
    hidden, routes, _ = _route_with_layout(
        container, target, args, kwargs, attention_mask=attention_mask
    )
    return hidden, routes


def _align_token_gate(
    gate: Tensor,
    num_tokens: int,
    width: int,
    *,
    batch_size: int | None = None,
) -> Tensor | None:
    """Align a token- or sequence-shaped gate to ``(num_tokens, 1)`` or ``(num_tokens, width)``."""
    if gate.ndim == 1:
        if gate.shape[0] == num_tokens:
            return gate.unsqueeze(-1)
        return None
    if gate.ndim == 2:
        if gate.shape[0] == num_tokens and gate.shape[1] in (1, width):
            return gate
        if gate.shape[0] * gate.shape[1] == num_tokens and (
            batch_size is None or gate.shape[0] == batch_size
        ):
            return gate.reshape(num_tokens, 1)
        if (
            gate.shape[1] == 1
            and gate.shape[0] > 0
            and num_tokens % gate.shape[0] == 0
            and (batch_size is None or gate.shape[0] == batch_size)
        ):
            seq_len = num_tokens // gate.shape[0]
            return gate.expand(gate.shape[0], seq_len).reshape(num_tokens, 1)
        return None
    if gate.ndim == 3 and gate.shape[2] in (1, width):
        if gate.shape[0] * gate.shape[1] == num_tokens and (
            batch_size is None or gate.shape[0] == batch_size
        ):
            return gate.reshape(num_tokens, gate.shape[2])
        if (
            gate.shape[1] == 1
            and gate.shape[0] > 0
            and num_tokens % gate.shape[0] == 0
            and (batch_size is None or gate.shape[0] == batch_size)
        ):
            seq_len = num_tokens // gate.shape[0]
            return gate.expand(gate.shape[0], seq_len, gate.shape[2]).reshape(
                num_tokens, gate.shape[2]
            )
    return None


def _align_moe_gate(
    gate: Tensor,
    output_shape: tuple[int, ...],
    *,
    num_experts: int,
    expanded_experts: bool,
) -> Tensor:
    """Validate and align a gate tensor's shape to match ``output_shape`` without copying."""
    if len(output_shape) < 2:
        raise ValueError(
            f"Gate shape {tuple(gate.shape)} incompatible with output {output_shape}"
        )
    output_numel = math.prod(output_shape)
    if gate.numel() == 0 and output_numel > 0:
        raise ValueError(
            f"Gate shape {tuple(gate.shape)} incompatible with output {output_shape}"
        )
    if gate.numel() == 1:
        return gate.reshape((1,) * len(output_shape))

    width = output_shape[-1]
    if width <= 0:
        raise ValueError(
            f"Gate shape {tuple(gate.shape)} incompatible with output {output_shape}"
        )
    flat_rows = output_numel // width

    if expanded_experts:
        if num_experts > 0 and flat_rows % num_experts == 0:
            tokens_per_expert = flat_rows // num_experts
            aligned = _align_token_gate(gate, tokens_per_expert, width)
            if aligned is not None:
                last_dim = aligned.shape[-1]
                return (
                    aligned.unsqueeze(0)
                    .expand(num_experts, tokens_per_expert, last_dim)
                    .reshape(*output_shape[:-1], last_dim)
                )
        raise ValueError(
            f"Gate shape {tuple(gate.shape)} incompatible with output {output_shape}"
        )

    batch_size = output_shape[0] if len(output_shape) == 3 else None
    aligned = _align_token_gate(gate, flat_rows, width, batch_size=batch_size)
    if aligned is not None:
        return aligned.reshape(*output_shape[:-1], aligned.shape[-1])

    if tuple(gate.shape) == output_shape[:-1]:
        return gate.unsqueeze(-1)
    if (
        gate.ndim == len(output_shape)
        and gate.shape[-1] == 1
        and all(
            g_dim in (1, out_dim)
            for g_dim, out_dim in zip(gate.shape[:-1], output_shape[:-1], strict=True)
        )
    ):
        return gate

    raise ValueError(
        f"Gate shape {tuple(gate.shape)} incompatible with output {output_shape}"
    )


def _broadcast_moe_gate(
    gate: Tensor,
    output: Tensor,
    *,
    num_experts: int,
    expanded_experts: bool,
) -> Tensor:
    """Broadcast a scalar, sequence, or per-token gate to match an MoE module output."""
    return _align_moe_gate(
        gate,
        tuple(output.shape),
        num_experts=num_experts,
        expanded_experts=expanded_experts,
    ).to(device=output.device)


def _cast_to_output_dtype(values: Tensor, dtype: torch.dtype) -> Tensor:
    """Cast accumulated FP32/FP64 outputs back to ``dtype``, clamping finite FP16 overflow."""
    if dtype == torch.float16:
        finfo = torch.finfo(dtype)
        clamped = values.clamp(min=finfo.min, max=finfo.max)
        values = torch.where(torch.isfinite(values), clamped, values)
    return values.to(dtype)


def _projection_inputs(
    container: nn.Module, target: FusedMoETarget, expert: int, states: Tensor
) -> Tensor:
    """Recompute the activations that an expert passes to its output projection."""
    name = _up_projection(container, target)
    weight = getattr(container, name)[expert]
    bias = getattr(container, f"{name}_bias", None)
    projected = F.linear(
        states.to(weight.dtype),
        weight.T if target.is_transposed else weight,
        None if bias is None else bias[expert],
    )
    module = cast(Any, container)
    if name == "up_proj":
        inputs = module.act_fn(projected)
    elif hasattr(container, "_apply_gate"):
        inputs = module._apply_gate(projected)
    else:
        gate, up = projected.chunk(2, dim=-1)
        inputs = module.act_fn(gate) * up
    if inputs.shape[-1] != target.in_features:
        raise ValueError(
            f"Reconstructed inputs of {target.key} have width {inputs.shape[-1]}, "
            f"expected {target.in_features}"
        )
    return inputs


@torch.no_grad()
def capture_fused_moe_inputs(
    model: PreTrainedModel | PeftModel,
    targets: Sequence[FusedMoETarget],
    forward_fn: Callable[[], Any],
    *,
    max_tokens_per_expert: int = 512,
    attention_mask: Tensor | Callable[[], Tensor | None] | None = None,
) -> dict[str, ExpertActivationStats]:
    """Run `forward_fn` and sample the inputs of each expert's output projection.

    The result is indexed by `FusedMoETarget.key`. Pass `attention_mask` (a tensor
    or zero-argument callable returning the current batch's mask, nonzero/True for
    valid tokens and 0/False for padding) to exclude padded tokens from sampling.
    """
    if max_tokens_per_expert < 1:
        raise ValueError("max_tokens_per_expert must be positive")
    if (
        attention_mask is not None
        and not isinstance(attention_mask, Tensor)
        and not callable(attention_mask)
    ):
        raise TypeError("attention_mask must be a Tensor, a callable, or None")
    stats = {target.key: ExpertActivationStats.empty(target) for target in targets}
    generator = torch.Generator().manual_seed(0)
    handles: list[RemovableHandle] = []

    def resolve_mask() -> Tensor | None:
        if attention_mask is None:
            return None
        mask = attention_mask() if callable(attention_mask) else attention_mask
        if mask is not None and not isinstance(mask, Tensor):
            raise TypeError("attention_mask callable must return a Tensor or None")
        return mask

    def make_hook(target: FusedMoETarget) -> Callable[..., None]:
        def hook(
            container: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
        ) -> None:
            hidden, routes = _route(
                container, target, args, kwargs, attention_mask=resolve_mask()
            )
            for expert, rows, _ in routes:
                stats[target.key].record(
                    expert,
                    len(rows),
                    lambda chosen: _projection_inputs(
                        container, target, expert, hidden[rows[chosen.to(rows.device)]]
                    ),
                    limit=max_tokens_per_expert,
                    generator=generator,
                )

        return hook

    try:
        for target in targets:
            container, _ = _container(model, target)
            _validate_up_projection(container, target)
            handles.append(
                container.register_forward_pre_hook(make_hook(target), with_kwargs=True)
            )
        forward_fn()
    finally:
        for handle in handles:
            handle.remove()
    return stats


def _erasure_factors(
    good: Tensor, bad: Tensor, rank: int, damping: float
) -> tuple[Tensor, Tensor]:
    """Return FP64 (S, R) of the oblique projector P = I - S R with R S = I.

    The first column of S is the difference of means, for which this is binary LEACE
    (see `compute_leace_factors`). The others are the directions in which the variance
    of the bad outputs exceeds that of the good outputs the most, if there are any.
    R = (S^T Sigma^-1 S)^-1 S^T Sigma^-1 uses the damped within-class covariance.
    """
    good_mean, bad_mean = good.mean(dim=0), bad.mean(dim=0)
    centered = torch.cat((good - good_mean, bad - bad_mean))
    eps = torch.finfo(torch.float32).eps
    difference = bad_mean - good_mean
    magnitude = difference.norm()
    S = difference.new_zeros(len(difference), 0)
    if magnitude > 4 * eps * (good_mean.norm() + bad_mean.norm()):
        S = (difference / magnitude)[:, None]

    if rank > S.shape[1]:
        # Diagonalize Cov(bad) - Cov(good) within the span of the samples.
        remainder = centered - (centered @ S) @ S.T
        signs = torch.cat(
            (
                good.new_full((len(good),), -1 / len(good)),
                bad.new_full((len(bad),), 1 / len(bad)),
            )
        )
        Q, T = torch.linalg.qr(remainder.T)
        values, vectors = torch.linalg.eigh((T * signs) @ T.T)
        noise = 4 * eps * (remainder.square().sum(dim=1) @ signs.abs())
        chosen = (values > noise).nonzero().flatten().flip(0)[: rank - S.shape[1]]
        S = torch.cat((S, Q @ vectors[:, chosen]), dim=1)
    if not S.shape[1]:
        return S, S.T

    ridge = damping * centered.square().mean().item() or 1.0
    X = centered / len(centered) ** 0.5
    if X.shape[0] < X.shape[1]:
        # Woodbury identity. The common factor 1 / ridge cancels in R.
        # Floor ridge against centered zero eigenvalues and Woodbury cancellation.
        gram = X @ X.T
        floor = gram.diagonal().max() * (len(gram) * eps)
        gram.diagonal().add_(floor.clamp_min(ridge))
        solved = S - X.T @ torch.cholesky_solve(X @ S, torch.linalg.cholesky(gram))
    else:
        covariance = X.T @ X
        floor = covariance.diagonal().max() * (len(covariance) * eps)
        covariance.diagonal().add_(floor.clamp_min(ridge))
        solved = torch.cholesky_solve(S, torch.linalg.cholesky(covariance))
    return S, torch.linalg.solve(S.T @ solved, solved.T)


@torch.no_grad()
def solve_fused_moe_leace(
    base_param: Tensor,
    *,
    good_stats: ExpertActivationStats,
    bad_stats: ExpertActivationStats,
    target: FusedMoETarget,
    rank: int = 8,
    damping: float = 1e-4,
    preserve_row_magnitudes: bool = True,
    min_expert_tokens: int = 4,
) -> FusedMoEAdapter:
    """Erase the good/bad contrast from the outputs of each expert.

    Experts need `min_expert_tokens` kept tokens of both classes, and are otherwise
    left untouched. `rank` is an upper bound: 1 gives binary LEACE, and larger values
    also erase directions with excess variance in the bad outputs. The ridge is
    `damping` times the mean output variance of the expert. Rows are rescaled after
    the projection, so erasure is exact only without `preserve_row_magnitudes`.
    """
    if rank < 1 or min_expert_tokens < 1:
        raise ValueError("rank and min_expert_tokens must be positive")
    if not math.isfinite(damping) or damping <= 0:
        raise ValueError("damping must be finite and positive")
    _check_storage(base_param, target)
    for stats in (good_stats, bad_stats):
        if (stats.num_experts, stats.in_features) != (
            target.num_experts,
            target.in_features,
        ):
            raise ValueError(f"The activation statistics don't match {target.key}")

    factors = {}
    for expert in range(target.num_experts):
        inputs = [s.expert_inputs(expert) for s in (good_stats, bad_stats)]
        if min(map(len, inputs)) < min_expert_tokens:
            continue
        W = _expert_weight(base_param, expert, target.is_transposed)
        # A bias would shift both classes equally, so it has no effect here.
        good, bad = (x.to(W) @ W.T for x in inputs)
        if not (torch.isfinite(good).all() and torch.isfinite(bad).all()):
            raise ValueError(f"Nonfinite outputs of expert {expert} in {target.key}")
        S, R = _erasure_factors(good, bad, rank, damping)
        if S.shape[1]:
            factors[expert] = (R @ W, -S)
    return FusedMoEAdapter.from_factors(
        base_param,
        factors,
        target,
        preserve_row_magnitudes=preserve_row_magnitudes,
    )


@torch.no_grad()
def solve_fused_moe_subspace(
    base_param: Tensor,
    *,
    directions_by_expert: Mapping[int, Tensor],
    target: FusedMoETarget,
    weight: float = 1.0,
    preserve_row_magnitudes: bool = True,
) -> FusedMoEAdapter:
    """Project directions of shape (d_out,) or (k, d_out) out of each expert's output.

    The directions need not be orthonormal. Experts without any are left untouched.
    """
    if not math.isfinite(weight):
        raise ValueError("weight must be finite")
    _check_storage(base_param, target)
    factors = {}
    for expert, directions in directions_by_expert.items():
        W = _expert_weight(base_param, expert, target.is_transposed)
        rows = _double(torch.atleast_2d(directions)).to(W.device)
        if rows.ndim != 2 or rows.shape[1] != target.out_features:
            raise ValueError(
                f"Directions of expert {expert} must have width {target.out_features}"
            )
        if not torch.isfinite(rows).all():
            raise ValueError(f"Nonfinite directions for expert {expert}")
        norms = rows.norm(dim=1, keepdim=True)
        rows = rows[norms.flatten() > 0] / norms[norms > 0][:, None]
        if not len(rows) or weight == 0:
            continue
        _, singular, vh = torch.linalg.svd(rows, full_matrices=False)
        basis = vh[singular > 4 * torch.finfo(torch.float32).eps * singular[0]]
        factors[expert] = (basis @ W, -weight * basis.T)
    return FusedMoEAdapter.from_factors(
        base_param,
        factors,
        target,
        preserve_row_magnitudes=preserve_row_magnitudes,
    )


@torch.no_grad()
def apply_fused_moe_adapter_to_expert(
    weight_2d: Tensor, adapter: FusedMoEAdapter, expert_idx: int
) -> Tensor:
    """Return the edited copy of a single expert's (d_out, d_in) weight.

    Transformers fuses the experts of Qwen, Mixtral and others only when loading, so
    their checkpoints have one such tensor per expert (e.g. "experts.0.w2.weight").
    """
    if weight_2d.shape != (adapter.out_features, adapter.in_features):
        raise ValueError(
            f"Expected shape {(adapter.out_features, adapter.in_features)}, "
            f"got {tuple(weight_2d.shape)}"
        )
    if weight_2d.dtype not in _PATCHABLE_DTYPES:
        raise ValueError(f"Can't edit weights with dtype {weight_2d.dtype}")
    if not 0 <= expert_idx < adapter.num_experts:
        raise IndexError(f"Expert index {expert_idx} out of range")
    if expert_idx not in adapter.experts:
        return weight_2d.detach().clone()
    edited = adapter._edit(_double(weight_2d), expert_idx).to(
        weight_2d.device, weight_2d.dtype
    )
    # Checked after the cast because the storage dtype may have a smaller range.
    if not torch.isfinite(edited).all():
        raise ValueError(
            f"Edit of expert {expert_idx} is not representable in {weight_2d.dtype}"
        )
    return edited


def _edited_slice(stored: Tensor, adapter: FusedMoEAdapter, expert: int) -> Tensor:
    """Edit one expert as it is stored. Shared by live patches and the export."""
    if adapter.is_transposed:
        return apply_fused_moe_adapter_to_expert(stored.T, adapter, expert).T
    return apply_fused_moe_adapter_to_expert(stored, adapter, expert)


@torch.no_grad()
def apply_fused_moe_adapter_to_tensor(
    weight_3d: Tensor, adapter: FusedMoEAdapter, target: FusedMoETarget
) -> Tensor:
    """Return an edited copy of a fused tensor in its original layout and dtype.

    This needs nothing but the tensor, so it can run while streaming the shards of a
    checkpoint. Experts without an edit are copied verbatim.
    """
    _check_storage(weight_3d, target)
    _check_adapter(adapter, target)
    result = weight_3d.detach().clone()
    for expert in adapter.experts:
        result[expert] = _edited_slice(weight_3d[expert], adapter, expert)
    return result


def _has_storage_overlap(tensor: Tensor) -> bool:
    """Return True if distinct indices of a strided tensor share storage elements."""
    if tensor.numel() <= 1:
        return False
    dims = sorted(
        (abs(stride), size)
        for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
        if size > 1
    )
    max_offset = 0
    for stride, size in dims:
        if stride <= max_offset:
            return True
        max_offset += (size - 1) * stride
    return False


def _storage_span(tensor: Tensor) -> tuple[int, int, int]:
    """Return (storage_ptr, start_byte, end_byte_exclusive) for overlap checks."""
    ptr = int(tensor.untyped_storage().data_ptr())
    elem_size = int(tensor.element_size())
    start = int(tensor.storage_offset()) * elem_size
    if tensor.numel() == 0:
        return ptr, start, start
    span_elems = sum(
        (int(size) - 1) * abs(int(stride))
        for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
        if int(size) > 1
    )
    return ptr, start, start + (span_elems + 1) * elem_size


def _validate_snapshot_device(snapshot_device: torch.device | str | None) -> None:
    if snapshot_device is None:
        return
    if torch.device(snapshot_device).type == "meta":
        raise ValueError("snapshot_device cannot be 'meta'")


def _is_patchable(param: Tensor) -> bool:
    return (
        type(param.data) is Tensor
        and param.layout == torch.strided
        and param.dtype in _PATCHABLE_DTYPES
        and not param.is_quantized
        and getattr(param, "quant_state", None) is None
        # Writing to these outside of inference mode raises, but only after the write.
        and not param.is_inference()
        and not _has_storage_overlap(param)
    )


class FusedMoEHookManager:
    """Apply adapters to a live model and restore it exactly.

    "in_place_reversible" patches the edited experts and keeps their original values,
    so it adds nothing to the forward pass and matches the export bit for bit.
    Parameters that can't be written—or any manager configured with a
    `gate_provider`—use "forward_hook", which corrects the output of the experts
    module instead. `modes` lists the mode used for each target.

    Managers for the same parameter must be reset in the reverse order of `apply`.
    """

    def __init__(
        self,
        model: PreTrainedModel | PeftModel,
        targets: Iterable[FusedMoETarget],
        adapters: Mapping[str, FusedMoEAdapter],
        *,
        mode: HookMode = "in_place_reversible",
        snapshot_device: torch.device | str | None = "cpu",
        gate_provider: Callable[[int], Tensor | None] | None = None,
    ) -> None:
        """Use a `snapshot_device` of None to keep snapshots next to the weights."""
        if mode not in ("in_place_reversible", "forward_hook"):
            raise ValueError(f"Unknown mode {mode!r}")
        if gate_provider is not None and not callable(gate_provider):
            raise TypeError("gate_provider must be callable or None")
        _validate_snapshot_device(snapshot_device)
        self.model = model
        self.targets = {target.key: target for target in targets}
        unknown = sorted(adapters.keys() - self.targets.keys())
        if unknown:
            raise KeyError(f"No target for adapter {unknown[0]!r}")
        for key, adapter in adapters.items():
            _check_adapter(adapter, self.targets[key])
        self.adapters = dict(adapters)
        self.mode: HookMode = mode
        self.snapshot_device = snapshot_device
        self.gate_provider: Callable[[int], Tensor | None] | None = gate_provider
        self.modes: dict[str, HookMode] = {}
        self._snapshots: list[tuple[str, Tensor, int, Tensor]] = []
        self._handles: list[RemovableHandle] = []

    @torch.no_grad()
    def apply(self) -> None:
        """Activate all adapters, or none of them if one fails."""
        if self.modes:
            raise RuntimeError("The adapters are already applied")
        if self.gate_provider is not None and not callable(self.gate_provider):
            raise TypeError("gate_provider must be callable or None")
        _validate_snapshot_device(self.snapshot_device)

        resolved: list[
            tuple[str, FusedMoETarget, FusedMoEAdapter, nn.Module, Tensor]
        ] = []
        for key, adapter in self.adapters.items():
            target = self.targets[key]
            container, param = _container(self.model, target)
            _check_storage(param, target)
            resolved.append((key, target, adapter, container, param))

        # Preflight cross-target storage aliasing so aliased parameters never patch in place.
        aliased_keys: set[str] = set()
        spans: list[tuple[str, int, int, int]] = []
        for key, _, _, _, param in resolved:
            if type(param.data) is Tensor and param.layout == torch.strided:
                ptr, start, end = _storage_span(param)
                if ptr:
                    for prev_key, prev_ptr, prev_start, prev_end in spans:
                        if ptr == prev_ptr and start < prev_end and prev_start < end:
                            aliased_keys.add(key)
                            aliased_keys.add(prev_key)
                    spans.append((key, ptr, start, end))

        planned: list[
            tuple[str, FusedMoETarget, FusedMoEAdapter, nn.Module, Tensor, HookMode]
        ] = []
        for key, target, adapter, container, param in resolved:
            chosen_mode: HookMode = (
                "in_place_reversible"
                if (
                    self.mode == "in_place_reversible"
                    and self.gate_provider is None
                    and key not in aliased_keys
                    and _is_patchable(param)
                )
                else "forward_hook"
            )
            if chosen_mode == "forward_hook":
                self._validate_hook_target(container, param, target, adapter)
            planned.append((key, target, adapter, container, param, chosen_mode))

        try:
            for key, target, adapter, container, param, chosen_mode in planned:
                self.modes[key] = chosen_mode
                if chosen_mode == "in_place_reversible":
                    self._patch(key, param, adapter)
                else:
                    self._hook(container, param, target, adapter)
        except BaseException as exc:
            rollback_errors = self._reset_best_effort()
            if rollback_errors:
                details = "; ".join(
                    f"{err_key}[{err_expert}]: {type(err).__name__}: {err}"
                    for err_key, err_expert, err in rollback_errors
                )
                note = (
                    f"Rollback also encountered {len(rollback_errors)} error(s): "
                    f"{details}"
                )
                add_note = getattr(exc, "add_note", None)
                if callable(add_note):
                    add_note(note)
                if (
                    isinstance(exc, Exception)
                    and len(exc.args) == 1
                    and isinstance(exc.args[0], str)
                ):
                    exc.args = (f"{exc.args[0]} ({note})",)
            raise

    def _validate_hook_target(
        self,
        container: nn.Module,
        param: Tensor,
        target: FusedMoETarget,
        adapter: FusedMoEAdapter,
    ) -> None:
        _validate_up_projection(container, target)
        if adapter.preserve_row_magnitudes and (
            param.is_quantized
            or getattr(param, "quant_state", None) is not None
            or param.dtype not in _PATCHABLE_DTYPES
        ):
            raise ValueError(
                f"Can't preserve row magnitudes in forward_hook for {target.key}: "
                f"unsupported parameter dtype {param.dtype}"
            )

    def _patch(self, key: str, param: Tensor, adapter: FusedMoEAdapter) -> None:
        if _has_storage_overlap(param):
            raise ValueError(
                f"Can't patch {key} in place: parameter has overlapping storage"
            )
        prepared = [
            (
                expert,
                _edited_slice(param[expert], adapter, expert),
                param[expert].detach().to(self.snapshot_device, copy=True),
            )
            for expert in adapter.experts
        ]
        for expert, edited, snapshot in prepared:
            self._snapshots.append((key, param, expert, snapshot))
            param[expert].copy_(edited)

    def _hook(
        self,
        container: nn.Module,
        param: Tensor,
        target: FusedMoETarget,
        adapter: FusedMoEAdapter,
    ) -> None:
        self._validate_hook_target(container, param, target, adapter)
        experts = {
            expert: ExpertDelta(
                delta.lora_A.to(param.device),
                delta.lora_B.to(param.device),
                None if delta.row_scale is None else delta.row_scale.to(param.device),
            )
            for expert, delta in adapter.experts.items()
        }

        gate_provider = self.gate_provider

        def hook(
            container: nn.Module,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            output: Tensor,
        ) -> Tensor:
            gate: Tensor | None = None
            if gate_provider is not None:
                gate = gate_provider(target.layer_index)
                if gate is None:
                    return output
                if not isinstance(gate, Tensor):
                    raise TypeError(
                        "gate_provider must return a Tensor or None, "
                        f"got {type(gate).__name__}"
                    )

            hidden, routes, expanded_experts = _route_with_layout(
                container, target, args, kwargs
            )
            g: Tensor | None = None
            if gate is not None:
                aligned_gate = _align_moe_gate(
                    gate,
                    tuple(output.shape),
                    num_experts=target.num_experts,
                    expanded_experts=expanded_experts,
                )
                if (
                    gate.device.type == "cpu"
                    and not (torch.is_grad_enabled() and gate.requires_grad)
                    and not gate.any()
                ):
                    return output
                g = aligned_gate.to(device=output.device)

            acc_dtype = torch.promote_types(output.dtype, torch.float32)
            flat_rows = output.numel() // output.shape[-1]
            flat_delta = torch.zeros(
                (flat_rows, output.shape[-1]),
                dtype=acc_dtype,
                device=output.device,
            )
            for expert, rows, weights in routes:
                delta = experts.get(expert)
                if delta is None:
                    continue
                x = _projection_inputs(container, target, expert, hidden[rows])
                x = x.to(torch.promote_types(x.dtype, acc_dtype))
                change = adapter.scaling * (x @ delta.lora_A.to(x).T)
                change = change @ delta.lora_B.to(x).T
                if delta.row_scale is not None:
                    # The bias is not part of the weight, so it must not be rescaled:
                    # s * (W + D) x + b = (W x + b) + s * D x + (s - 1) * W x.
                    # Use the unwrapped base parameter so PEFT ParamWrapper deltas are
                    # never double-scaled.
                    W = param[expert].to(x)
                    scale = delta.row_scale.to(x)
                    product = x @ (W if target.is_transposed else W.T)
                    change = scale * change + (scale - 1) * product
                if weights is not None:
                    change = change * weights.to(change)[:, None]
                flat_delta.index_add_(
                    0, rows.to(flat_delta.device), change.to(acc_dtype)
                )

            delta_out = flat_delta.reshape(output.shape)
            if g is None:
                return _cast_to_output_dtype(
                    output.to(acc_dtype) + delta_out, output.dtype
                )
            g_zero = g == 0
            safe_delta = torch.where(g_zero, torch.zeros_like(delta_out), delta_out)
            edited = _cast_to_output_dtype(
                output.to(acc_dtype) + safe_delta * g.to(acc_dtype),
                output.dtype,
            )
            return torch.where(g_zero, output, edited)

        self._handles.append(container.register_forward_hook(hook, with_kwargs=True))

    @torch.no_grad()
    def _reset_best_effort(self) -> list[tuple[str, int, Exception]]:
        """Remove all hooks and independently attempt restoration of every snapshot."""
        errors: list[tuple[str, int, Exception]] = []
        while self._handles:
            handle = self._handles.pop()
            try:
                handle.remove()
            except Exception as err:
                errors.append(("<hook>", -1, err))
        remaining: list[tuple[str, Tensor, int, Tensor]] = []
        while self._snapshots:
            entry = self._snapshots.pop()
            key, param, expert, snapshot = entry
            try:
                param[expert].copy_(snapshot)
            except Exception as err:
                remaining.append(entry)
                errors.append((key, expert, err))
        if remaining:
            self._snapshots.extend(reversed(remaining))
        self.modes.clear()
        return errors

    @torch.no_grad()
    def reset(self) -> None:
        """Remove all hooks and restore the original weights bit for bit."""
        errors = self._reset_best_effort()
        if errors:
            details = "; ".join(
                f"{key}[{expert}]: {type(err).__name__}: {err}"
                for key, expert, err in errors
            )
            raise RuntimeError(
                f"Failed to restore {len(errors)} expert slice(s): {details}"
            ) from errors[0][2]

    # typing.Self requires Python 3.11.
    def __enter__(self) -> FusedMoEHookManager:  # noqa: PYI034
        self.apply()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.reset()

    @torch.no_grad()
    def coverage_report(
        self, *calibrations: Mapping[str, ExpertActivationStats]
    ) -> FusedMoECoverageReport:
        """Summarize coverage over any number of `capture_fused_moe_inputs` results."""
        total = active = edited = skipped = 0
        for key, target in self.targets.items():
            observed: set[int] = set()
            for stats in calibrations:
                if key in stats:
                    observed.update(stats[key].active_experts)
            adapter = self.adapters.get(key)
            changed = set(adapter.experts) if adapter is not None else set()
            total += target.num_experts
            active += len(observed)
            edited += len(changed)
            skipped += len(observed - changed)

        errors = []
        for key, param, expert, snapshot in self._snapshots:
            exported = _edited_slice(snapshot, self.adapters[key], expert)
            live = _double(param[expert])
            errors.append((live - exported.to(live)).abs().max().item())
        return FusedMoECoverageReport(
            fused_params=len(self.targets),
            total_experts=total,
            active_experts=active,
            cold_experts=total - active,
            edited_experts=edited,
            skipped_experts=skipped,
            max_parity_error=max(errors, default=None),
        )
