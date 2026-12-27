# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Effective-delta Pareto LoRA souping (linear, SLERP, TIES) and strength dial."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Literal

import torch
import torch.linalg as LA
from torch import Tensor

from .contracts import EditMode, EditPlan, TargetEdit
from .export.shard_merge import validate_plan
from .modifiers.ara_math import row_scale

__all__ = [
    "PreserveMode",
    "SoupMethod",
    "compute_effective_delta",
    "scale_edit_plan",
    "soup_edit_plans",
]

SoupMethod = Literal["linear", "slerp", "ties"]
PreserveMode = Literal["auto", "always", "never"]

_FULL_SVD_MAX_DIMENSION = 1024
_RANDOMIZED_SVD_OVERSAMPLING = 32
_RANDOMIZED_SVD_ITERATIONS = 6


def _validate_target(target: TargetEdit) -> None:
    if target.mode not in ("additive", "fixed_magnitude"):
        raise ValueError(
            f"Unsupported edit mode {target.mode!r} for {target.base_weight_key!r}"
        )
    A, B = target.lora_A, target.lora_B
    if (
        A.ndim != 2
        or B.ndim != 2
        or A.shape[0] != B.shape[1]
        or A.shape[0] == 0
        or (B.shape[0], A.shape[1]) != tuple(target.shape)
    ):
        raise ValueError(
            f"Factor shapes B={tuple(B.shape)}, A={tuple(A.shape)} do not match "
            f"target shape {tuple(target.shape)} for {target.base_weight_key!r}"
        )
    if not (
        A.is_floating_point()
        and B.is_floating_point()
        and torch.isfinite(A).all()
        and torch.isfinite(B).all()
        and math.isfinite(target.scaling)
    ):
        raise ValueError(
            f"Factors and scaling must be finite floating-point for {target.base_weight_key!r}"
        )


def _validate_base_weight(
    key: str, weight: Tensor, expected_shape: tuple[int, int]
) -> None:
    if tuple(weight.shape) != tuple(expected_shape):
        raise ValueError(
            f"Base weight shape mismatch for {key!r}: got {tuple(weight.shape)}, "
            f"expected {tuple(expected_shape)}"
        )
    if not weight.is_floating_point() or not torch.isfinite(weight).all():
        raise ValueError(f"Base weight {key!r} must be finite floating-point")


def _row_norms_fp32(weight: Tensor) -> Tensor:
    work_device = torch.device("cpu") if weight.device.type == "mps" else weight.device
    w = weight.detach().to(device=work_device, dtype=torch.float64)
    return LA.vector_norm(w, dim=1).to(device=weight.device, dtype=torch.float32)


def _balanced_svd_refit(
    delta: Tensor, rank: int, *, seed: int = 0
) -> tuple[Tensor, Tensor]:
    """Factorize ``delta`` ([d_out, d_in]) into balanced FP32 (A, B) of rank ``rank``."""
    out_device = delta.device
    svd_device = torch.device("cpu") if out_device.type == "mps" else out_device
    matrix = delta.detach().to(device=svd_device, dtype=torch.float64)

    d_out, d_in = matrix.shape
    k = min(rank, min(d_out, d_in))
    n_sketch = k + _RANDOMIZED_SVD_OVERSAMPLING

    if min(d_out, d_in) > max(_FULL_SVD_MAX_DIMENSION, n_sketch):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            U, S, V = torch.svd_lowrank(
                matrix,
                q=n_sketch,
                niter=_RANDOMIZED_SVD_ITERATIONS,
            )
        Vh = V.T
    else:
        U, S, Vh = LA.svd(matrix, full_matrices=False)

    U_k = U[:, :k]
    S_k = S[:k].clamp_min(0.0)
    Vh_k = Vh[:k]

    # Deterministic sign convention so identical effective deltas yield identical factors.
    signs = torch.sign(U_k.gather(0, U_k.abs().argmax(dim=0, keepdim=True)))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    root = S_k.sqrt()

    A = (
        ((signs * root).T * Vh_k)
        .to(device=out_device, dtype=torch.float32)
        .contiguous()
    )
    B = (U_k * signs * root).to(device=out_device, dtype=torch.float32).contiguous()
    return A, B


@torch.no_grad()
def compute_effective_delta(
    target: TargetEdit,
    base_weight: Tensor | None = None,
    *,
    allow_factor_only: bool = False,
) -> Tensor:
    """Compute the exact FP32 effective weight delta Delta_eff = W_edited - W_base.

    For ``additive`` edits returns ``scaling * (lora_B @ lora_A)``.
    For ``fixed_magnitude`` edits requires ``base_weight`` (unless
    ``allow_factor_only=True``), computes exact per-row scales via
    :func:`heathen.modifiers.ara_math.row_scale`, and returns
    ``s[:, None] * (W + scaling * (B @ A)) - W``.
    """
    _validate_target(target)

    out_device = base_weight.device if base_weight is not None else target.lora_A.device
    if not target.active:
        return torch.zeros(target.shape, device=out_device, dtype=torch.float32)

    work_device = torch.device("cpu") if out_device.type == "mps" else out_device
    work_dtype = torch.float64

    A = target.lora_A.detach().to(device=work_device, dtype=work_dtype)
    B = target.lora_B.detach().to(device=work_device, dtype=work_dtype)
    C = float(target.scaling) * B

    if target.mode == "additive" or (base_weight is None and allow_factor_only):
        return (C @ A).to(device=out_device, dtype=torch.float32)

    if base_weight is None:
        raise ValueError(
            f"base_weight is required to compute effective delta for fixed_magnitude "
            f"target {target.base_weight_key!r} (or pass allow_factor_only=True)"
        )

    _validate_base_weight(target.base_weight_key, base_weight, target.shape)
    W = base_weight.detach().to(device=work_device, dtype=work_dtype)

    if target.original_row_norms is not None:
        if target.original_row_norms.numel() != target.shape[0]:
            raise ValueError(
                f"Expected {target.shape[0]} original row norms for "
                f"{target.base_weight_key!r}, got {target.original_row_norms.numel()}"
            )
        orig_norms = (
            target.original_row_norms.detach()
            .to(device=work_device, dtype=work_dtype)
            .reshape(-1)
        )
        if not torch.isfinite(orig_norms).all() or (orig_norms < 0).any():
            raise ValueError(
                f"Invalid original row norms for {target.base_weight_key!r}"
            )
    else:
        orig_norms = LA.vector_norm(W, dim=1)

    # Freeze zero rows before row_scale so they remain unchanged without singularity.
    C = C.masked_fill((orig_norms == 0).unsqueeze(1), 0.0)
    scales = row_scale(W, orig_norms, A, C)
    delta = (scales.unsqueeze(1) - 1.0) * W + scales.unsqueeze(1) * (C @ A)
    return delta.to(device=out_device, dtype=torch.float32)


def _merge_linear(deltas: list[Tensor], weights: list[float]) -> Tensor:
    merged = torch.zeros_like(deltas[0], dtype=torch.float64)
    for weight, delta in zip(weights, deltas, strict=True):
        merged = merged + weight * delta.to(dtype=torch.float64)
    return merged


def _merge_slerp(deltas: list[Tensor], weights: list[float]) -> Tensor:
    d0 = deltas[0].to(dtype=torch.float64)
    d1 = deltas[1].to(dtype=torch.float64)
    t = weights[1]

    n0 = LA.vector_norm(d0.reshape(-1))
    n1 = LA.vector_norm(d1.reshape(-1))
    if n0.item() <= 1e-12 or n1.item() <= 1e-12:
        return (1.0 - t) * d0 + t * d1

    u0 = d0 / n0
    u1 = d1 / n1
    cos_theta = (u0 * u1).sum().clamp(-1.0, 1.0)
    if abs(cos_theta.item()) > 1.0 - 1e-7:
        return (1.0 - t) * d0 + t * d1

    theta = torch.acos(cos_theta)
    sin_theta = torch.sin(theta)
    u_interp = (
        torch.sin((1.0 - t) * theta) / sin_theta * u0
        + torch.sin(t * theta) / sin_theta * u1
    )
    n_interp = (1.0 - t) * n0 + t * n1
    return n_interp * u_interp


def _trim_delta(delta: Tensor, density: float) -> Tensor:
    if density >= 1.0 or delta.numel() == 0:
        return delta
    flat_abs = delta.abs().reshape(-1)
    n_elem = flat_abs.numel()
    k_keep = max(1, min(n_elem, math.ceil(density * n_elem)))
    if k_keep >= n_elem:
        return delta
    indices = torch.topk(flat_abs, k_keep, sorted=False).indices
    mask = torch.zeros(n_elem, dtype=torch.bool, device=delta.device)
    mask[indices] = True
    return torch.where(mask.view_as(delta), delta, torch.zeros_like(delta))


def _merge_ties(deltas: list[Tensor], weights: list[float], density: float) -> Tensor:
    trimmed = [_trim_delta(delta.to(dtype=torch.float64), density) for delta in deltas]

    weighted_sum = torch.zeros_like(trimmed[0])
    for weight, t_delta in zip(weights, trimmed, strict=True):
        weighted_sum = weighted_sum + weight * t_delta
    elected_sign = torch.sign(weighted_sum)

    numerator = torch.zeros_like(trimmed[0])
    denominator = torch.zeros_like(trimmed[0])
    for weight, t_delta in zip(weights, trimmed, strict=True):
        matches = (
            (t_delta != 0) & (torch.sign(t_delta) == elected_sign) & (elected_sign != 0)
        )
        numerator = numerator + weight * torch.where(
            matches, t_delta, torch.zeros_like(t_delta)
        )
        denominator = denominator + weight * matches.to(dtype=torch.float64)

    safe_denom = torch.where(denominator > 0, denominator, torch.ones_like(denominator))
    return torch.where(
        denominator > 0, numerator / safe_denom, torch.zeros_like(numerator)
    )


@torch.no_grad()
def soup_edit_plans(
    plans: Sequence[EditPlan],
    weights: Sequence[float] | None = None,
    *,
    method: SoupMethod = "linear",
    target_rank: int | None = None,
    ties_density: float = 0.5,
    base_weights: Mapping[str, Tensor] | None = None,
    preserve_row_magnitudes: PreserveMode = "auto",
    allow_factor_only: bool = False,
) -> EditPlan:
    """Merge multiple EditPlans strictly in effective weight-delta space and refit LoRA factors.

    Because merging happens on effective deltas rather than raw ``(lora_A, lora_B)``
    factors, the result is invariant to arbitrary invertible LoRA basis transforms
    ``(G A, B G^-1)``.
    """
    if not plans:
        raise ValueError("soup_edit_plans requires at least one EditPlan")
    if method not in ("linear", "slerp", "ties"):
        raise ValueError(f"Unsupported soup method {method!r}")
    if preserve_row_magnitudes not in ("auto", "always", "never"):
        raise ValueError(
            f"Unsupported preserve_row_magnitudes mode {preserve_row_magnitudes!r}"
        )
    if target_rank is not None and (isinstance(target_rank, bool) or target_rank < 1):
        raise ValueError(f"target_rank must be a positive integer, got {target_rank!r}")
    if not math.isfinite(ties_density) or ties_density <= 0.0 or ties_density > 1.0:
        raise ValueError(f"ties_density must be in (0, 1], got {ties_density}")
    if method == "slerp" and len(plans) != 2:
        raise ValueError(f"SLERP requires exactly 2 EditPlans, got {len(plans)}")

    for plan in plans:
        validate_plan(plan)

    base_models = {plan.base_model for plan in plans}
    if len(base_models) > 1:
        raise ValueError(
            f"Cannot soup EditPlans with mismatched base_model values: {sorted(base_models)}"
        )

    revisions = {plan.base_revision for plan in plans}
    if len(revisions) > 1:
        raise ValueError(
            f"Cannot soup EditPlans with mismatched base_revision values: {sorted(repr(r) for r in revisions)}"
        )

    if weights is None:
        norm_weights = [1.0 / len(plans)] * len(plans)
    else:
        if len(weights) != len(plans):
            raise ValueError(
                f"Expected {len(plans)} weights to match plans, got {len(weights)}"
            )
        float_weights = [float(w) for w in weights]
        if any(not math.isfinite(w) or w <= 0.0 for w in float_weights):
            raise ValueError("All soup weights must be finite and strictly positive")
        weight_total = sum(float_weights)
        norm_weights = [w / weight_total for w in float_weights]

    # Build ordered union of active target keys across all plans.
    plan_maps: list[dict[str, TargetEdit]] = []
    ordered_keys: list[str] = []
    key_shapes: dict[str, tuple[int, int]] = {}
    key_modules: dict[str, str] = {}
    key_max_rank: dict[str, int] = {}
    key_has_fixed_mag: dict[str, bool] = {}

    for plan in plans:
        active_map: dict[str, TargetEdit] = {}
        for target in plan.targets:
            if not target.active:
                continue
            key = target.base_weight_key
            active_map[key] = target
            if key not in key_shapes:
                ordered_keys.append(key)
                key_shapes[key] = tuple(target.shape)
                key_modules[key] = target.module_name
                key_max_rank[key] = int(target.lora_A.shape[0])
                key_has_fixed_mag[key] = target.mode == "fixed_magnitude"
            else:
                if tuple(target.shape) != key_shapes[key]:
                    raise ValueError(
                        f"Shape mismatch across plans for {key!r}: "
                        f"{tuple(target.shape)} vs {key_shapes[key]}"
                    )
                key_max_rank[key] = max(key_max_rank[key], int(target.lora_A.shape[0]))
                key_has_fixed_mag[key] = key_has_fixed_mag[key] or (
                    target.mode == "fixed_magnitude"
                )
        plan_maps.append(active_map)

    souped_targets: list[TargetEdit] = []
    for key in ordered_keys:
        shape = key_shapes[key]
        W = base_weights.get(key) if base_weights is not None else None
        if W is not None:
            _validate_base_weight(key, W, shape)

        deltas: list[Tensor] = []
        ref_device: torch.device | None = W.device if W is not None else None
        for active_map in plan_maps:
            target = active_map.get(key)
            if target is not None:
                delta = compute_effective_delta(
                    target, W, allow_factor_only=allow_factor_only
                )
                if ref_device is None:
                    ref_device = delta.device
                deltas.append(delta)
            else:
                deltas.append(torch.zeros(shape, dtype=torch.float32))

        assert ref_device is not None
        merge_device = torch.device("cpu") if ref_device.type == "mps" else ref_device

        output_mode: EditMode = "additive"
        original_row_norms: Tensor | None = None
        if preserve_row_magnitudes == "always":
            if W is None:
                raise ValueError(
                    f"base_weights must provide {key!r} when preserve_row_magnitudes='always'"
                )
            output_mode = "fixed_magnitude"
            original_row_norms = _row_norms_fp32(W).to(device=ref_device)
        elif (
            preserve_row_magnitudes == "auto"
            and key_has_fixed_mag[key]
            and W is not None
        ):
            output_mode = "fixed_magnitude"
            original_row_norms = _row_norms_fp32(W).to(device=ref_device)

        desired_rank = target_rank if target_rank is not None else key_max_rank[key]
        k = min(desired_rank, min(shape))

        # Exact low-rank algebraic factorization for linear fixed-magnitude soups:
        # sum_m w_m diag(s_m)(W + D_m) = diag(c)(W + sum_m diag(w_m s_m / c) D_m)
        # where c = sum_m w_m s_m > 0. The full-rank (s_m - 1) W term factors out
        # completely so fixed-magnitude souping avoids rank truncation of W.
        can_factor_linear_fixed_mag = (
            method == "linear"
            and output_mode == "fixed_magnitude"
            and W is not None
            and not allow_factor_only
            and all(
                (active_map.get(key) is None)
                or (active_map[key].mode == "fixed_magnitude")
                for active_map in plan_maps
            )
        )

        if can_factor_linear_fixed_mag:
            assert W is not None and original_row_norms is not None
            W_merge = W.detach().to(device=merge_device, dtype=torch.float32)
            norms_merge = original_row_norms.to(
                device=merge_device, dtype=torch.float32
            )
            scales_list: list[Tensor] = []
            raw_deltas: list[Tensor] = []
            for active_map in plan_maps:
                target = active_map.get(key)
                if target is None:
                    scales_list.append(
                        torch.ones(shape[0], device=merge_device, dtype=torch.float64)
                    )
                    raw_deltas.append(
                        torch.zeros(shape, device=merge_device, dtype=torch.float64)
                    )
                else:
                    A_m = target.lora_A.detach().to(
                        device=merge_device, dtype=torch.float32
                    )
                    B_m = target.lora_B.detach().to(
                        device=merge_device, dtype=torch.float32
                    )
                    C_m = float(target.scaling) * B_m
                    t_norms = (
                        target.original_row_norms.detach().to(
                            device=merge_device, dtype=torch.float32
                        )
                        if target.original_row_norms is not None
                        else norms_merge
                    )
                    s_m = row_scale(W_merge, t_norms, A_m, C_m).to(torch.float64)
                    scales_list.append(s_m)
                    raw_deltas.append(C_m.to(torch.float64) @ A_m.to(torch.float64))
            c = torch.zeros(shape[0], device=merge_device, dtype=torch.float64)
            for w_m, s_m in zip(norm_weights, scales_list, strict=True):
                c.add_(s_m, alpha=w_m)
            safe_c = torch.where(c > 1e-12, c, torch.ones_like(c))
            factored_delta = torch.zeros(
                shape, device=merge_device, dtype=torch.float64
            )
            for w_m, s_m, d_m in zip(
                norm_weights, scales_list, raw_deltas, strict=True
            ):
                row_coeff = (w_m * s_m) / safe_c
                factored_delta.add_(row_coeff.unsqueeze(1) * d_m)
            # Keep SVD on merge_device (CPU on MPS) to avoid MPS FP64 crashes.
            A_soup, B_soup = _balanced_svd_refit(factored_delta, k)
            A_soup = A_soup.to(device=ref_device)
            B_soup = B_soup.to(device=ref_device)
        else:
            deltas_aligned = [d.to(device=merge_device) for d in deltas]

            if method == "linear":
                merged_delta = _merge_linear(deltas_aligned, norm_weights)
            elif method == "slerp":
                merged_delta = _merge_slerp(deltas_aligned, norm_weights)
            else:
                merged_delta = _merge_ties(deltas_aligned, norm_weights, ties_density)

            # Keep FP64 merged_delta on merge_device (CPU on MPS) through SVD refit.
            A_soup, B_soup = _balanced_svd_refit(merged_delta, k)
            A_soup = A_soup.to(device=ref_device)
            B_soup = B_soup.to(device=ref_device)

        if original_row_norms is not None:
            B_soup = B_soup.masked_fill((original_row_norms == 0).unsqueeze(1), 0.0)

        souped_targets.append(
            TargetEdit(
                base_weight_key=key,
                module_name=key_modules[key],
                shape=shape,
                lora_A=A_soup,
                lora_B=B_soup,
                scaling=1.0,
                mode=output_mode,
                original_row_norms=original_row_norms,
                active=True,
            )
        )

    base_revision = plans[0].base_revision

    return EditPlan(
        version=plans[0].version,
        base_model=plans[0].base_model,
        base_revision=base_revision,
        algorithm=f"soup:{method}",
        targets=souped_targets,
        metadata={
            "soup_method": method,
            "soup_weights": list(norm_weights),
            "source_algorithms": [plan.algorithm for plan in plans],
            "num_source_plans": len(plans),
            "ties_density": ties_density if method == "ties" else None,
        },
    )


@torch.no_grad()
def scale_edit_plan(
    plan: EditPlan,
    strength: float,
    *,
    base_weights: Mapping[str, Tensor] | None = None,
    allow_factor_only: bool = False,
    preserve_row_magnitudes: bool = True,
) -> EditPlan:
    """Scale an EditPlan's refusal-suppression strength post-hoc.

    ``strength == 0.0`` produces an exact zero edit, ``strength == 1.0`` preserves
    the original edit, and ``strength > 1.0`` amplifies it. Additive targets scale
    ``lora_B`` directly. For ``fixed_magnitude`` targets with ``base_weights``:
    - When ``preserve_row_magnitudes=True`` (default) and ``1 + strength * (s - 1) > 0``,
      applies the exact closed-form row-wise rescaling ``B_i <- (t * s_i / (1 + t*(s_i - 1))) * B_i``
      with zero rank truncation and exact continuity at ``strength=1.0``.
    - When ``preserve_row_magnitudes=False`` (or denominator non-positive), fits
      ``strength * delta_eff`` directly as an ``additive`` edit without re-normalizing.
    """
    validate_plan(plan)
    if not math.isfinite(strength) or strength < 0.0:
        raise ValueError(f"strength must be finite and non-negative, got {strength}")

    scaled_targets: list[TargetEdit] = []
    for target in plan.targets:
        if not target.active:
            scaled_targets.append(target)
            continue

        norms_copy = (
            target.original_row_norms.detach().clone()
            if target.original_row_norms is not None
            else None
        )

        if strength == 0.0:
            scaled_targets.append(
                TargetEdit(
                    base_weight_key=target.base_weight_key,
                    module_name=target.module_name,
                    shape=target.shape,
                    lora_A=target.lora_A.detach().clone(),
                    lora_B=torch.zeros_like(target.lora_B),
                    scaling=target.scaling,
                    mode=target.mode,
                    original_row_norms=norms_copy,
                    active=True,
                )
            )
            continue

        if strength == 1.0:
            scaled_targets.append(
                TargetEdit(
                    base_weight_key=target.base_weight_key,
                    module_name=target.module_name,
                    shape=target.shape,
                    lora_A=target.lora_A.detach().clone(),
                    lora_B=target.lora_B.detach().clone(),
                    scaling=target.scaling,
                    mode=target.mode,
                    original_row_norms=norms_copy,
                    active=True,
                )
            )
            continue

        if target.mode == "additive":
            scaled_targets.append(
                TargetEdit(
                    base_weight_key=target.base_weight_key,
                    module_name=target.module_name,
                    shape=target.shape,
                    lora_A=target.lora_A.detach().clone(),
                    lora_B=(target.lora_B.detach() * float(strength)).contiguous(),
                    scaling=target.scaling,
                    mode="additive",
                    original_row_norms=None,
                    active=True,
                )
            )
            continue

        # fixed_magnitude with strength > 0 and strength != 1.0
        W = (
            base_weights.get(target.base_weight_key)
            if base_weights is not None
            else None
        )
        if W is not None:
            _validate_base_weight(target.base_weight_key, W, target.shape)
            orig_norms = (
                norms_copy.to(device=target.lora_B.device, dtype=torch.float32)
                if norms_copy is not None
                else _row_norms_fp32(W).to(device=target.lora_B.device)
            )
            t_val = float(strength)
            if preserve_row_magnitudes:
                compute_dev = (
                    torch.device("cpu")
                    if target.lora_B.device.type == "mps"
                    else target.lora_B.device
                )
                W_c = W.detach().to(device=compute_dev, dtype=torch.float32)
                A_c = target.lora_A.detach().to(device=compute_dev, dtype=torch.float32)
                B_c = target.lora_B.detach().to(device=compute_dev, dtype=torch.float32)
                n_c = orig_norms.to(device=compute_dev, dtype=torch.float32)
                s = row_scale(W_c, n_c, A_c, float(target.scaling) * B_c).to(
                    torch.float64
                )
                denom = 1.0 + t_val * (s - 1.0)
                if bool((denom > 1e-6).all().item()):
                    row_factor = ((t_val * s) / denom).to(
                        device=target.lora_B.device, dtype=torch.float32
                    )
                    B_new = target.lora_B.detach().to(
                        torch.float32
                    ) * row_factor.unsqueeze(1)
                    B_new = B_new.masked_fill((orig_norms == 0).unsqueeze(1), 0.0).to(
                        dtype=target.lora_B.dtype
                    )
                    scaled_targets.append(
                        TargetEdit(
                            base_weight_key=target.base_weight_key,
                            module_name=target.module_name,
                            shape=target.shape,
                            lora_A=target.lora_A.detach().clone(),
                            lora_B=B_new.contiguous(),
                            scaling=target.scaling,
                            mode="fixed_magnitude",
                            original_row_norms=orig_norms,
                            active=True,
                        )
                    )
                    continue

            # Additive chord interpolation (exact t * delta_eff without re-normalizing)
            delta = compute_effective_delta(target, W)
            scaled_delta = t_val * delta
            rank = int(target.lora_A.shape[0])
            A_new, B_new = _balanced_svd_refit(scaled_delta, rank)
            scaled_targets.append(
                TargetEdit(
                    base_weight_key=target.base_weight_key,
                    module_name=target.module_name,
                    shape=target.shape,
                    lora_A=A_new.to(device=target.lora_A.device),
                    lora_B=B_new.to(device=target.lora_B.device),
                    scaling=1.0,
                    mode="additive",
                    original_row_norms=None,
                    active=True,
                )
            )
        elif allow_factor_only:
            scaled_targets.append(
                TargetEdit(
                    base_weight_key=target.base_weight_key,
                    module_name=target.module_name,
                    shape=target.shape,
                    lora_A=target.lora_A.detach().clone(),
                    lora_B=(target.lora_B.detach() * float(strength)).contiguous(),
                    scaling=target.scaling,
                    mode="fixed_magnitude",
                    original_row_norms=norms_copy,
                    active=True,
                )
            )
        else:
            raise ValueError(
                f"base_weights must provide {target.base_weight_key!r} to scale "
                f"fixed_magnitude target (or pass allow_factor_only=True)"
            )

    metadata = dict(plan.metadata)
    metadata["scaled_strength"] = float(strength)

    return EditPlan(
        version=plan.version,
        base_model=plan.base_model,
        base_revision=plan.base_revision,
        algorithm=plan.algorithm,
        targets=scaled_targets,
        metadata=metadata,
    )
