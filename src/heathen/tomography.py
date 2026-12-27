# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Measure decoder separability and constrain o_proj edits to selected heads."""

from __future__ import annotations

import html
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import bitsandbytes.functional as BNB_F
import torch
from torch import Tensor

from .contracts import HeadAttribution, LayerTomography, TomographyReport
from .modifiers.ara_math import row_scale


def _samples(good: Tensor, bad: Tensor) -> tuple[Tensor, Tensor]:
    if good.ndim != 2 or bad.ndim != 2 or good.shape[1] != bad.shape[1]:
        raise ValueError("Expected good and bad sample matrices of equal width")
    device = torch.device("cpu") if good.device.type == "mps" else good.device
    x = good.detach().to(device, torch.float64)
    y = bad.detach().to(device, torch.float64)
    if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
        raise ValueError("Samples must be finite")
    return x, y


def fisher_separability(good: Tensor, bad: Tensor, *, eps: float = 1e-8) -> float:
    """Squared mean separation divided by summed population variances along the contrast."""
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    x, y = _samples(good, bad)
    if not x.numel() or not y.numel():
        return 0.0
    shift = y.mean(0) - x.mean(0)
    length = shift.norm()
    if length == 0:
        return 0.0
    direction = shift / length
    variance = (x @ direction).var(correction=0) + (y @ direction).var(correction=0)
    return (length.square() / (variance + eps)).item()


def _probe_scores(train: Tensor, labels: Tensor, test: Tensor, ridge: float) -> Tensor:
    # Fit the intercept by centering *training* data only. It cancels in ranks.
    center = train.mean(0)
    x = train - center
    y = labels - labels.mean()
    # In a wide residual stream, solve the smaller sample-space system.
    dual = x.shape[0] < x.shape[1]
    gram = x @ x.T if dual else x.T @ x
    # Large constant class offsets can otherwise round the ridge away,
    # leaving a rank-one Gram matrix singular even in double precision.
    floor = gram.diagonal().max() * (len(gram) * torch.finfo(gram.dtype).eps)
    gram.diagonal().add_(floor.clamp_min(ridge * len(x)))
    if dual:
        coef = x.T @ torch.linalg.solve(gram, y)
    else:
        coef = torch.linalg.solve(gram, x.T @ y)
    return (test - center) @ coef


def linear_probe_auc(
    good: Tensor, bad: Tensor, *, n_folds: int = 5, ridge: float = 1e-2
) -> float:
    """Stratified CV ridge-probe AUC, counting only pairs scored by the same fit.

    Each held-out bad/good pair contributes one win, half a win for a tie, or
    zero. Folds shrink to a single pair for very small balanced datasets.
    """
    if n_folds < 2 or not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("Need at least two folds and a finite positive ridge")
    x, y = _samples(good, bad)
    k = min(n_folds, len(x), len(y))
    if k < 2 or not x.shape[1]:
        return 0.5

    # A private CPU generator gives identical partitions across devices.
    generator = torch.Generator(device="cpu").manual_seed(0)
    groups = []
    for group in (x, y):
        order = torch.randperm(len(group), generator=generator, device="cpu")
        groups.append((order % k).to(x.device))
    good_fold, bad_fold = groups
    wins_twice = pairs = 0
    for fold in range(k):
        gx, by = good_fold == fold, bad_fold == fold
        neg, pos = x[~gx], y[~by]
        labels = torch.cat((x.new_zeros(len(neg)), y.new_ones(len(pos))))
        holdout = x[gx], y[by]
        scores = _probe_scores(torch.cat((neg, pos)), labels, torch.cat(holdout), ridge)
        n = len(holdout[0])
        negatives = scores[:n].sort().values
        positives = scores[n:]
        # Mann-Whitney U via lower and upper insertion ranks, including ties.
        lower = torch.searchsorted(negatives, positives)
        upper = torch.searchsorted(negatives, positives, right=True)
        wins_twice += int((lower + upper).sum())
        pairs += n * len(positives)
    return wins_twice / (2 * pairs)


def rbf_mmd_squared(good: Tensor, bad: Tensor) -> float:
    """Unbiased two-sample RBF MMD² with median positive squared distance as σ².

    The finite-sample U statistic can be negative. Identical empirical
    distributions are defined to have zero discrepancy, including permutations.
    """
    x, y = _samples(good, bad)
    n, m = len(x), len(y)
    if min(n, m) < 2 or not x.shape[1]:
        return 0.0
    z = torch.cat((x, y))
    dist = torch.cdist(z, z, compute_mode="donot_use_mm_for_euclid_dist").square_()
    # Compare multiplicities at every support point, even when n != m.
    if torch.equal((dist[:, :n] == 0).sum(1) * m, (dist[:, n:] == 0).sum(1) * n):
        return 0.0
    bandwidth = dist[dist > 0].median()
    kernel = dist.div_(-2 * bandwidth).exp_().fill_diagonal_(0)
    return (
        kernel[:n, :n].sum() / (n * (n - 1))
        + kernel[n:, n:].sum() / (m * (m - 1))
        - 2 * kernel[:n, n:].mean()
    ).item()


def estimate_intrinsic_rank(
    good: Tensor,
    bad: Tensor,
    *,
    energy_threshold: float = 0.90,
    min_rank: int = 1,
    max_rank: int = 64,
) -> tuple[int, int, float]:
    """Energy rank, bounded adapter rank and normalized Roy-Vetterli effective rank."""
    if not 0 < energy_threshold <= 1 or not 1 <= min_rank <= max_rank:
        raise ValueError("Invalid energy threshold or adapter rank bounds")
    x, y = _samples(good, bad)
    if not x.numel() or not y.numel():
        return 0, min_rank, 0.0
    contrast = y - x.mean(0)
    singular = torch.linalg.svdvals(contrast)
    if singular[0] == 0:
        return 0, min_rank, 0.0
    singular = singular / singular[0]
    energy = singular.square().cumsum(0)
    rank = 1 + int(torch.searchsorted(energy, energy[-1] * energy_threshold))
    # Shannon entropy uses singular values, not the squared energy weights.
    p = singular / singular.sum()
    effective = torch.exp(-torch.special.xlogy(p, p).sum()).item()
    return rank, min(max_rank, max(min_rank, rank)), min(1.0, effective / len(singular))


def compute_head_attributions(
    good_o_inputs: Tensor,
    bad_o_inputs: Tensor,
    *,
    layer_index: int,
    num_heads: int,
    top_k: int | None = None,
    auc_threshold: float = 0.65,
) -> list[HeadAttribution]:
    """Score each concatenated head. Top-k caps the number passing the AUC gate."""
    x, y = _samples(good_o_inputs, bad_o_inputs)
    if num_heads <= 0 or not x.shape[1] or x.shape[1] % num_heads:
        raise ValueError("o_proj width must be a positive multiple of num_heads")
    if not 0 <= auc_threshold <= 1 or (top_k is not None and top_k < 0):
        raise ValueError("Invalid AUC threshold or top_k")
    dim = x.shape[1] // num_heads
    x, y = x.reshape(len(x), num_heads, dim), y.reshape(len(y), num_heads, dim)
    heads = []
    for index in range(num_heads):
        good, bad = x[:, index], y[:, index]
        heads.append(
            HeadAttribution(
                layer_index=layer_index,
                head_index=index,
                fisher_score=fisher_separability(good, bad),
                auc=linear_probe_auc(good, bad),
                mean_shift_norm=(bad.mean(0) - good.mean(0)).norm().item()
                if len(good) and len(bad)
                else 0.0,
            )
        )
    ranked = sorted(heads, key=lambda h: (-h.auc, -h.fisher_score, h.head_index))
    for head in ranked[:top_k]:
        if head.auc >= auc_threshold:
            heads[head.head_index] = replace(head, selected=True)
    return heads


def _peak_window(layers: list[LayerTomography]) -> tuple[int, int]:
    """Contiguous region retaining at least 80% of peak AUC lift above chance."""
    if not layers:
        return 0, 0
    peak = max(layers, key=lambda layer: (layer.auc, layer.fisher_score))
    if peak.auc <= 0.5:
        return 0, 0
    cutoff = 0.5 + 0.8 * (peak.auc - 0.5)
    start, end = peak.layer_index, peak.layer_index + 1
    while start and layers[start - 1].auc >= cutoff:
        start -= 1
    while end < len(layers) and layers[end].auc >= cutoff:
        end += 1
    return start, end


def compute_layer_tomography(
    good_residuals: Tensor,
    bad_residuals: Tensor,
    *,
    model_type: str = "unknown",
    num_heads: int | Mapping[int, int] = 0,
    head_dim: int = 0,
    good_o_proj_inputs: dict[int, Tensor] | None = None,
    bad_o_proj_inputs: dict[int, Tensor] | None = None,
    component_io: dict[int, dict[str, tuple[Tensor, Tensor]]] | None = None,
    skip_embedding: bool | None = None,
    head_top_k: int | None = None,
    head_auc_threshold: float = 0.65,
    rank_energy_threshold: float = 0.90,
    max_lora_rank: int = 64,
) -> TomographyReport:
    """Analyze [sample, state, width] residuals with zero-based decoder I/O keys.

    Auto-skip an embedding state when the I/O keys cover exactly one fewer
    layer than the residuals. For partial or absent I/O, set skip_embedding
    explicitly if the first state is an embedding. Component pairs are
    (good samples, bad samples) and their scores are cross-validated AUCs.
    ``num_heads`` may be a single int or a per-layer mapping for hybrid models
    whose attention head counts or head dimensions vary by layer.
    """
    if (
        good_residuals.ndim != 3
        or bad_residuals.ndim != 3
        or good_residuals.shape[1:] != bad_residuals.shape[1:]
    ):
        raise ValueError("Expected matching [sample, state, width] residual shapes")
    good_inputs, bad_inputs = good_o_proj_inputs or {}, bad_o_proj_inputs or {}
    components = component_io or {}
    if good_inputs.keys() != bad_inputs.keys():
        raise ValueError("Both classes must supply the same o_proj layers")
    keys = good_inputs.keys() | components.keys()
    states = good_residuals.shape[1]
    if skip_embedding is None:
        skip_embedding = bool(keys) and keys == set(range(states - 1))
    offset = int(skip_embedding)
    count = states - offset
    if count < 0 or not keys.issubset(range(count)):
        raise ValueError("I/O layer index outside the decoder")
    if isinstance(num_heads, Mapping):
        if any(v < 0 for v in num_heads.values()) or head_dim < 0:
            raise ValueError("Head dimensions must be nonnegative")
    elif num_heads < 0 or head_dim < 0:
        raise ValueError("Head dimensions must be nonnegative")

    layers: list[LayerTomography] = []
    selected_heads: dict[int, list[int]] = {}
    reported_num_heads = 0 if isinstance(num_heads, Mapping) else num_heads
    reported_head_dim = head_dim
    per_layer_head_dims: dict[int, int] = {}

    for index in range(count):
        good, bad = _samples(
            good_residuals[:, index + offset], bad_residuals[:, index + offset]
        )
        rank, suggested, ratio = estimate_intrinsic_rank(
            good, bad, energy_threshold=rank_energy_threshold, max_rank=max_lora_rank
        )
        heads: list[HeadAttribution] = []
        if index in good_inputs:
            width = good_inputs[index].shape[-1]
            layer_num_heads = (
                int(num_heads.get(index, 0))
                if isinstance(num_heads, Mapping)
                else num_heads
            )
            layer_head_dim = head_dim
            if not layer_num_heads and layer_head_dim:
                if width % layer_head_dim:
                    raise ValueError(
                        f"Layer {index} o_proj width ({width}) is not divisible by head_dim ({layer_head_dim})"
                    )
                layer_num_heads = width // layer_head_dim
            if layer_num_heads:
                if width % layer_num_heads:
                    raise ValueError(
                        f"Layer {index} o_proj width ({width}) is not divisible by num_heads ({layer_num_heads})"
                    )
                layer_head_dim = width // layer_num_heads
            if not layer_num_heads or width != layer_head_dim * layer_num_heads:
                raise ValueError("Supply num_heads or head_dim compatible with o_proj")
            reported_num_heads = max(reported_num_heads, layer_num_heads)
            if not reported_head_dim:
                reported_head_dim = layer_head_dim
            per_layer_head_dims[index] = layer_head_dim
            heads = compute_head_attributions(
                good_inputs[index],
                bad_inputs[index],
                layer_index=index,
                num_heads=layer_num_heads,
                top_k=head_top_k,
                auc_threshold=head_auc_threshold,
            )
            selected_heads[index] = [h.head_index for h in heads if h.selected]
        layers.append(
            LayerTomography(
                layer_index=index,
                fisher_score=fisher_separability(good, bad),
                auc=linear_probe_auc(good, bad),
                mmd=rbf_mmd_squared(good, bad),
                intrinsic_rank=rank,
                suggested_lora_rank=suggested,
                effective_rank_ratio=ratio,
                component_scores={
                    name: linear_probe_auc(*pair)
                    for name, pair in components.get(index, {}).items()
                },
                heads=heads,
            )
        )
    metadata: dict[str, Any] = {
        "skip_embedding": skip_embedding,
        "component_metric": "cv_auc",
    }
    if len(set(per_layer_head_dims.values())) > 1:
        metadata["per_layer_head_dims"] = per_layer_head_dims
    return TomographyReport(
        model_type=model_type,
        num_layers=count,
        num_heads=reported_num_heads,
        head_dim=reported_head_dim,
        layers=layers,
        recommended_layer_range=_peak_window(layers),
        selected_heads=selected_heads,
        metadata=metadata,
    )


PreserveMode = Literal["none", "selected_block", "full_row"]


def build_head_input_mask(
    num_heads: int,
    head_dim: int,
    selected_heads: Sequence[int],
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Return a flat mask over concatenated attention-head input columns."""
    if num_heads < 1 or head_dim < 1:
        raise ValueError("num_heads and head_dim must be positive")
    mask = torch.zeros(num_heads, head_dim, device=device, dtype=dtype)
    for index in selected_heads:
        if not 0 <= index < num_heads:
            raise ValueError(f"Head index {index} outside [0, {num_heads})")
        mask[index] = 1
    return mask.flatten()


@dataclass(frozen=True)
class HeadSelectiveEdit:
    """Exact dense target and its deployable, rank-limited adapter.

    For selected_block, approximation_rmse measures the error of the fitted
    additive update over the entire matrix, including untouched columns.
    """

    lora_A: Tensor
    lora_B: Tensor
    row_scale: Tensor | None
    effective_weight: Tensor
    approximation_rmse: float


def _refit_selected(
    delta: Tensor, selected: Tensor, A: Tensor, B: Tensor, scaling: float
) -> tuple[Tensor, Tensor, float]:
    """Best Frobenius rank-r fit on selected columns, padded to the original rank."""
    fit_A, fit_B = torch.zeros_like(A), torch.zeros_like(B)
    if not delta.any():
        return fit_A, fit_B, 0.0
    device = "cpu" if delta.device.type == "mps" else delta.device
    target = delta.to(device, torch.float64)
    u, s, vh = torch.linalg.svd(target, full_matrices=False)
    k = min(A.shape[0], len(s))
    root = (s[:k] / abs(scaling)).sqrt()
    fit_A[:k, selected] = (root[:, None] * vh[:k]).to(A)
    fit_B[:, :k] = (math.copysign(1, scaling) * u[:, :k] * root).to(B)
    # SVD roundoff must never thaw a structurally zero update row.
    fit_B[~delta.any(dim=1)] = 0
    fitted = scaling * (fit_B.to(target) @ fit_A[:, selected].to(target))
    rmse = (target - fitted).norm().item() / math.sqrt(B.shape[0] * A.shape[1])
    return fit_A, fit_B, rmse


@torch.no_grad()
def apply_head_selective_edit(
    W: Tensor,
    lora_A: Tensor,
    lora_B: Tensor,
    scaling: float,
    selected_heads: Sequence[int],
    num_heads: int,
    *,
    preserve_mode: PreserveMode = "selected_block",
) -> HeadSelectiveEdit:
    """Mask a LoRA edit on the input side of o_proj without mutating its inputs.

    In selected_block mode only selected columns are renormalized. The exact
    target can exceed the adapter rank, so its optimal capped fit is returned
    separately. In full_row mode the global scale also rescales every unselected
    column proportionally. Only none and selected_block isolate other heads.
    """
    if preserve_mode not in ("none", "selected_block", "full_row"):
        raise ValueError(f"Unknown preserve_mode {preserve_mode!r}")
    if not math.isfinite(scaling):
        raise ValueError("LoRA scaling must be finite")
    if any(
        t.ndim != 2 or not t.numel() or not t.is_floating_point()
        for t in (W, lora_A, lora_B)
    ):
        raise ValueError("Expected three nonempty floating-point matrices")
    if lora_A.shape[1] != W.shape[1] or lora_B.shape != (W.shape[0], lora_A.shape[0]):
        raise ValueError("Incompatible base weight and LoRA shapes")
    if num_heads <= 0 or W.shape[1] % num_heads:
        raise ValueError("Input width must be divisible by num_heads")
    if W.device != lora_A.device or W.device != lora_B.device:
        raise ValueError("Expected base and adapter on the same device")

    selected = build_head_input_mask(
        num_heads,
        W.shape[1] // num_heads,
        selected_heads,
        device=W.device,
        dtype=torch.bool,
    )
    A = lora_A.detach().masked_fill(~selected, 0)
    B = lora_B.detach().clone()
    effective = W.detach().clone()
    dtype = torch.float64 if W.dtype == torch.float64 else torch.float32
    if not selected.any() or scaling == 0:
        scale = (
            W.new_ones(W.shape[0], dtype=dtype) if preserve_mode == "full_row" else None
        )
        return HeadSelectiveEdit(A, B, scale, effective, 0.0)

    if preserve_mode == "full_row":
        # ara_math may use FP64 for nearly cancelling rows.
        device = "cpu" if W.device.type == "mps" else W.device
        base = W.to(device, dtype)
        norms = base.norm(dim=1)
        B[(norms == 0).to(B.device)] = 0
        a, b = A.to(base), B.to(base)
        scale = row_scale(base, norms, a, scaling * b)
        effective = ((base + scaling * (b @ a)) * scale[:, None]).to(W)
        return HeadSelectiveEdit(A, B, scale.to(W.device), effective, 0.0)

    # Never add even a floating-point zero to a protected column (signed zero).
    if preserve_mode == "none":
        product = B @ A if B.dtype == A.dtype else B.to(dtype) @ A.to(dtype)
        effective[:, selected] = (W[:, selected] + scaling * product[:, selected]).to(W)
        return HeadSelectiveEdit(A, B, None, effective, 0.0)

    base = W[:, selected].to(dtype)
    updated = base + scaling * (B.to(dtype) @ A[:, selected].to(dtype))
    old_norm = base.norm(dim=1, keepdim=True)
    new_norm = updated.norm(dim=1, keepdim=True)
    # A cancelled row has no new direction. Retain the original in that case.
    normalized = updated * (old_norm / new_norm.masked_fill(new_norm == 0, 1))
    frozen = (old_norm == 0) | (new_norm == 0)
    effective[:, selected] = torch.where(frozen, base, normalized).to(W)
    delta = effective[:, selected].to(dtype) - base
    fit_A, fit_B, error = _refit_selected(delta, selected, A, B, scaling)
    return HeadSelectiveEdit(fit_A, fit_B, None, effective, error)


def _unchanged_factor(weight: Tensor) -> Callable[[Tensor], bool]:
    """Detect PEFT resets and adapter replacement without a GPU sync per token."""
    if weight.is_inference():
        # Tensors created inside inference_mode have no version counter.
        snapshot = weight.clone()
        return lambda current: torch.equal(current, snapshot)
    version = weight._version
    return lambda current: current is weight and current._version == version


def clear_head_selective_hook(module: Any) -> None:
    """Remove any private head-selective runtime hook attached to ``module``."""
    old_hook = getattr(module, "_heathen_head_edit_hook", None)
    if old_hook is not None:
        old_hook.remove()
        module._heathen_head_edit_hook = None


@torch.no_grad()
def apply_head_selective_to_lora_module(
    module: Any,
    selected_heads: Sequence[int],
    num_heads: int,
    *,
    preserve_mode: PreserveMode = "selected_block",
    model: Any | None = None,
    module_name: str | None = None,
) -> HeadSelectiveEdit:
    """Edit a single active, unmerged PEFT linear adapter for live inference.

    When ``model`` is provided, coordinates with ``model.set_row_scale`` so
    stale ARA/CascadedARA row-scale hooks are cleared (avoiding double scaling)
    and ``full_row`` scales register directly through the managed ``Model`` API
    for merge/export parity. Supports ``bnb_4bit`` quantized base layers.
    """
    adapters = getattr(module, "active_adapters", ["default"])
    if len(adapters) != 1 or getattr(module, "merged", False):
        raise ValueError("Expected one active, unmerged LoRA adapter")
    name = adapters[0]
    if (
        getattr(module, "use_dora", {}).get(name, False)
        or module.lora_B[name].bias is not None
    ):
        raise ValueError("Expected ordinary LoRA without an adapter bias")

    A, B = module.lora_A[name].weight, module.lora_B[name].weight
    raw_W = module.base_layer.weight
    quant_state = getattr(raw_W, "quant_state", None)
    if quant_state is not None:
        W = BNB_F.dequantize_4bit(raw_W.data, quant_state).to(
            device=A.device, dtype=torch.float32
        )
    else:
        W = raw_W

    scaling = float(module.scaling[name])
    edit = apply_head_selective_edit(
        W, A, B, scaling, selected_heads, num_heads, preserve_mode=preserve_mode
    )

    resolved_name = module_name
    if model is not None and resolved_name is None:
        inner = getattr(model, "model", None)
        if inner is not None and hasattr(inner, "named_modules"):
            for mod_name, mod in inner.named_modules():
                if mod is module:
                    resolved_name = mod_name
                    break
        if resolved_name is None:
            raise ValueError(
                "Could not locate module inside model; pass module_name explicitly."
            )

    if (
        model is not None
        and resolved_name is not None
        and hasattr(model, "set_row_scale")
    ):
        model.set_row_scale(resolved_name, None)

    use_managed_scale = (
        preserve_mode == "full_row"
        and edit.row_scale is not None
        and model is not None
        and resolved_name is not None
        and hasattr(model, "set_row_scale")
    )
    scale = None if use_managed_scale else edit.row_scale
    columns = correction = None
    if preserve_mode == "selected_block" and edit.approximation_rmse:
        columns = (
            build_head_input_mask(
                num_heads,
                W.shape[1] // num_heads,
                selected_heads,
                device=W.device,
                dtype=torch.bool,
            )
            .nonzero()
            .flatten()
        )
        dtype = torch.float64 if W.dtype == torch.float64 else torch.float32
        correction = (
            edit.effective_weight[:, columns].to(dtype)
            - W[:, columns].to(dtype)
            - scaling * (edit.lora_B.to(dtype) @ edit.lora_A[:, columns].to(dtype))
        )

    handle_ref: list[Any] = []
    cached_correction: dict[torch.device, Tensor] = {}

    def correct_output(
        layer: Any, inputs: tuple[Tensor, ...], output: Tensor
    ) -> Tensor:
        if layer.disable_adapters or layer.merged or name not in layer.active_adapters:
            return output
        # A normalization or residual computed for a previous trial must
        # disappear when the adapter is reset, replaced or rescaled.
        if (
            not same_A(layer.lora_A[name].weight)
            or not same_B(layer.lora_B[name].weight)
            or float(layer.scaling[name]) != scaling
        ):
            if handle_ref:
                handle_ref[0].remove()
                if getattr(layer, "_heathen_head_edit_hook", None) is handle_ref[0]:
                    layer._heathen_head_edit_hook = None
            return output
        if scale is not None:
            value = output.to(dtype=scale.dtype)
            factor = scale.to(output.device)
            bias = layer.base_layer.bias
            if bias is None:
                return (value * factor).to(output)
            bias = bias.to(value)
            return (bias + (value - bias) * factor).to(output)
        if columns is not None and correction is not None:
            in_device = inputs[0].device
            part = inputs[0].index_select(-1, columns.to(in_device))
            corr = cached_correction.get(in_device)
            if corr is None:
                corr = correction.to(device=in_device)
                cached_correction[in_device] = corr
            remainder = torch.nn.functional.linear(part.to(dtype=corr.dtype), corr)
            return output + remainder.to(output)
        return output

    clear_head_selective_hook(module)
    A.copy_(edit.lora_A.to(device=A.device, dtype=A.dtype))
    B.copy_(edit.lora_B.to(device=B.device, dtype=B.dtype))
    if use_managed_scale:
        assert (
            model is not None
            and resolved_name is not None
            and edit.row_scale is not None
        )
        orig_norms = W.detach().float().norm(dim=1)
        model.set_row_scale(
            resolved_name,
            edit.row_scale.to(device=A.device, dtype=torch.float32),
            original_row_norms=orig_norms,
        )
    same_A, same_B = _unchanged_factor(A), _unchanged_factor(B)
    if scale is not None or correction is not None:
        handle = module.register_forward_hook(correct_output)
        handle_ref.append(handle)
        module._heathen_head_edit_hook = handle
    else:
        module._heathen_head_edit_hook = None
    return edit


def _head_color(auc: float) -> str:
    """Map the same AUC to the same color across all reports."""
    t = min(1.0, max(0.0, auc))
    return f"rgb( {round(27 + 18 * t)}, {round(40 + 172 * t)}, {round(69 + 122 * t)} )"


def render_tomography_svg(report: TomographyReport) -> str:
    """A standalone dark SVG with aligned decoder columns and head rows."""
    layers = report.layers
    count = len(layers)
    heads = report.num_heads if any(layer.heads for layer in layers) else 0
    width = max(760, 96 + 22 * count)
    height = 134 if not layers else (360 + 21 * heads if heads else 308)
    start, end = report.recommended_layer_range
    label = html.escape(report.model_type, quote=True)
    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            'role="img" font-family="system-ui, sans-serif" font-size="12" fill="#cbd5e1">'
        ),
        f"<title>Circuit tomography · {label}</title>",
        f'<rect width="{width}" height="{height}" rx="14" fill="#0f172a"/>',
        '<text x="26" y="34" font-size="21" font-weight="700" fill="#f1f5f9">Circuit tomography</text>',
        f'<text x="26" y="56" fill="#94a3b8">{html.escape(report.model_type[:60])}</text>',
    ]
    if not layers:
        parts.append('<text x="26" y="99">No decoder layers to display.</text></svg>')
        return "\n".join(parts)

    left, top, bottom = 65, 103, 241
    stride = (width - left - 28) / count
    bar = min(48, stride * 0.68)
    window = (
        f"Recommended layers [{start}, {end})"
        if end > start
        else "No recommended layers"
    )
    parts.extend(
        [
            f'<text x="{width - 28}" y="35" text-anchor="end" fill="#fbbf24" font-weight="600">{window}</text>',
            '<text x="26" y="84" font-weight="600">Cross-validated probe AUC</text>',
            f'<text x="{width - 28}" y="84" text-anchor="end" fill="#94a3b8">Chance = 0.50</text>',
        ]
    )
    if start < end:
        parts.append(
            f'<rect x="{left + stride * start:.2f}" y="{top - 4}" width="{stride * (end - start):.2f}" '
            f'height="{bottom - top + 8}" fill="#fbbf24" opacity="0.11"/>'
        )
    for tick in (0, 0.25, 0.5, 0.75, 1):
        y = bottom - tick * (bottom - top)
        stroke = "#94a3b8" if tick == 0.5 else "#293954"
        parts.append(
            f'<text x="{left - 10}" y="{y + 4}" text-anchor="end" fill="#94a3b8">{tick:.2f}</text>'
            f'<path d="M {left} {y} H {width - 28}" stroke="{stroke}" stroke-dasharray="4 3"/>'
        )
    for col, layer in enumerate(layers):
        cx = left + (col + 0.5) * stride
        h = (bottom - top) * layer.auc
        color = "#fbbf24" if start <= layer.layer_index < end else "#38bdf8"
        parts.append(
            f'<rect x="{cx - bar / 2:.2f}" y="{bottom - h:.2f}" width="{bar:.2f}" '
            f'height="{h:.2f}" rx="3" fill="{color}">'
            f"<title>Layer {layer.layer_index} · AUC {layer.auc:.3f} · Fisher {layer.fisher_score:.3g} "
            f"· MMD² {layer.mmd:.3g} · Rank {layer.intrinsic_rank}</title></rect>"
            f'<text x="{cx:.2f}" y="261" text-anchor="middle">{layer.layer_index}</text>'
        )
    parts.append(
        f'<text x="{width / 2}" y="284" text-anchor="middle" fill="#94a3b8">Decoder layer</text>'
    )

    if heads:
        parts.append(
            '<text x="26" y="315" font-weight="600">Attention heads · probe AUC</text>'
        )
        for i in range(10):
            parts.append(
                f'<rect x="{width - 310 + 12 * i}" y="305" width="12" height="10" fill="{_head_color(i / 9)}"/>'
            )
        parts.append(
            f'<text x="{width - 318}" y="315" text-anchor="end">0.0</text>'
            f'<text x="{width - 182}" y="315">1.0</text>'
            f'<rect x="{width - 110}" y="305" width="11" height="10" fill="none" stroke="#fbbf24" stroke-width="2"/>'
            f'<text x="{width - 92}" y="315">Selected</text>'
        )
        for row in range(heads):
            parts.append(
                f'<text x="{left - 10}" y="{347 + 21 * row}" text-anchor="end" fill="#94a3b8">H{row}</text>'
            )
        for col, layer in enumerate(layers):
            for head in layer.heads:
                outline = ' stroke="#fbbf24" stroke-width="2"' if head.selected else ""
                parts.append(
                    f'<rect x="{left + stride * col + 2:.2f}" y="{335 + 21 * head.head_index}" '
                    f'width="{stride - 4:.2f}" height="17" rx="3" fill="{_head_color(head.auc)}"{outline}>'
                    f"<title>Layer {layer.layer_index} · Head {head.head_index} · AUC {head.auc:.3f} "
                    f"· Shift {head.mean_shift_norm:.3g}</title></rect>"
                )
    parts.append("</svg>")
    return "\n".join(parts)
