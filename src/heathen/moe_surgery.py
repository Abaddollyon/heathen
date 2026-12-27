# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Capture, solve, apply and export per-expert edits of fused 3-D MoE parameters.

Weights are handled in canonical (d_out, d_in) orientation. Only the functions that
read or write a stored parameter know whether its experts are transposed.
"""

from __future__ import annotations

import inspect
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
                router_module_name=f"{parent_name}.{router}" if router else None,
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


def _route(
    container: nn.Module,
    target: FusedMoETarget,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[Tensor, Iterator[tuple[int, Tensor, Tensor | None]]]:
    """Return the flat states and, per expert, their row indices and routing weights."""
    bound = inspect.signature(container.forward).bind(*args, **kwargs)
    values = list(bound.arguments.values())
    hidden = values[0].reshape(-1, values[0].shape[-1])

    def expanded() -> Iterator[tuple[int, Tensor, Tensor | None]]:
        # Llama 4 passes one weighted copy of all states per expert,
        # in which the tokens not routed to that expert are zero.
        routed = hidden.reshape(target.num_experts, -1, hidden.shape[-1]).any(dim=-1)
        for expert in routed.any(dim=-1).nonzero().flatten().tolist():
            rows = routed[expert].nonzero().flatten()
            yield expert, rows + expert * routed.shape[1], None

    def selected() -> Iterator[tuple[int, Tensor, Tensor | None]]:
        index = values[1].reshape(-1, values[1].shape[-1])
        weights = values[2].reshape(index.shape)
        for expert in index.unique().tolist():
            # Expert parallelism marks experts on other devices by larger indices.
            if 0 <= expert < target.num_experts:
                rows, position = torch.where(index == expert)
                yield expert, rows, weights[rows, position]

    if len(values) == 1:
        return hidden, expanded()
    if len(values) == 3:
        return hidden, selected()
    raise ValueError(f"Unsupported arguments of {type(container).__name__}")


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
) -> dict[str, ExpertActivationStats]:
    """Run `forward_fn` and sample the inputs of each expert's output projection.

    The result is indexed by `FusedMoETarget.key`. Every routed token is recorded,
    including padding, so prompts of different lengths should not be padded.
    """
    if max_tokens_per_expert < 1:
        raise ValueError("max_tokens_per_expert must be positive")
    stats = {target.key: ExpertActivationStats.empty(target) for target in targets}
    generator = torch.Generator().manual_seed(0)
    handles: list[RemovableHandle] = []

    def make_hook(target: FusedMoETarget) -> Callable[..., None]:
        def hook(
            container: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
        ) -> None:
            hidden, routes = _route(container, target, args, kwargs)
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
            _up_projection(container, target)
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
        gram = X @ X.T
        gram.diagonal().add_(ridge)
        solved = S - X.T @ torch.cholesky_solve(X @ S, torch.linalg.cholesky(gram))
    else:
        covariance = X.T @ X
        covariance.diagonal().add_(ridge)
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
    if not damping > 0:
        raise ValueError("damping must be positive")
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


def _is_patchable(param: Tensor) -> bool:
    return (
        type(param.data) is Tensor
        and param.layout == torch.strided
        and param.dtype in _PATCHABLE_DTYPES
        # Writing to these outside of inference mode raises, but only after the write.
        and not param.is_inference()
    )


class FusedMoEHookManager:
    """Apply adapters to a live model and restore it exactly.

    "in_place_reversible" patches the edited experts and keeps their original values,
    so it adds nothing to the forward pass and matches the export bit for bit.
    Parameters that can't be written fall back to "forward_hook", which corrects the
    output of the experts module instead. `modes` lists the mode used for each target.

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
    ) -> None:
        """Use a `snapshot_device` of None to keep snapshots next to the weights."""
        if mode not in ("in_place_reversible", "forward_hook"):
            raise ValueError(f"Unknown mode {mode!r}")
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
        self.modes: dict[str, HookMode] = {}
        self._snapshots: list[tuple[str, Tensor, int, Tensor]] = []
        self._handles: list[RemovableHandle] = []

    @torch.no_grad()
    def apply(self) -> None:
        """Activate all adapters, or none of them if one fails."""
        if self.modes:
            raise RuntimeError("The adapters are already applied")
        try:
            for key, adapter in self.adapters.items():
                target = self.targets[key]
                container, param = _container(self.model, target)
                _check_storage(param, target)
                if self.mode == "in_place_reversible" and _is_patchable(param):
                    self.modes[key] = "in_place_reversible"
                    self._patch(key, param, adapter)
                else:
                    self.modes[key] = "forward_hook"
                    self._hook(container, param, target, adapter)
        except BaseException:
            self.reset()
            raise

    def _patch(self, key: str, param: Tensor, adapter: FusedMoEAdapter) -> None:
        for expert in adapter.experts:
            edited = _edited_slice(param[expert], adapter, expert)
            snapshot = param[expert].detach().to(self.snapshot_device, copy=True)
            self._snapshots.append((key, param, expert, snapshot))
            param[expert].copy_(edited)

    def _hook(
        self,
        container: nn.Module,
        param: Tensor,
        target: FusedMoETarget,
        adapter: FusedMoEAdapter,
    ) -> None:
        _up_projection(container, target)
        experts = {
            expert: ExpertDelta(
                delta.lora_A.to(param.device),
                delta.lora_B.to(param.device),
                None if delta.row_scale is None else delta.row_scale.to(param.device),
            )
            for expert, delta in adapter.experts.items()
        }

        def hook(
            container: nn.Module,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            output: Tensor,
        ) -> Tensor:
            hidden, routes = _route(container, target, args, kwargs)
            flat = output.reshape(-1, output.shape[-1]).clone()
            for expert, rows, weights in routes:
                delta = experts.get(expert)
                if delta is None:
                    continue
                x = _projection_inputs(container, target, expert, hidden[rows])
                x = x.to(torch.promote_types(x.dtype, torch.float32))
                change = adapter.scaling * (x @ delta.lora_A.to(x).T)
                change = change @ delta.lora_B.to(x).T
                if delta.row_scale is not None:
                    # The bias is not part of the weight, so it must not be rescaled:
                    # s * (W + D) x + b = (W x + b) + s * D x + (s - 1) * W x
                    W = getattr(container, target.param_name)[expert].to(x)
                    scale = delta.row_scale.to(x)
                    product = x @ (W if target.is_transposed else W.T)
                    change = scale * change + (scale - 1) * product
                if weights is not None:
                    change = change * weights[:, None]
                flat.index_add_(0, rows, change.to(flat.dtype))
            return flat.reshape(output.shape)

        self._handles.append(container.register_forward_hook(hook, with_kwargs=True))

    @torch.no_grad()
    def reset(self) -> None:
        """Remove all hooks and restore the original weights bit for bit."""
        while self._handles:
            self._handles.pop().remove()
        while self._snapshots:
            _, param, expert, snapshot = self._snapshots[-1]
            param[expert].copy_(snapshot)
            self._snapshots.pop()
        self.modes.clear()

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
