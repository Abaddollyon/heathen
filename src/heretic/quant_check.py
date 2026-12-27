# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Next-Gen Heretic contributors

"""Pure-PyTorch low-bit quantization simulation and edit survival verification gate."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Literal

import torch
import torch.linalg as LA
import torch.nn.functional as F
from torch import Tensor

from .contracts import EditPlan, QuantSurvivalReport
from .export.shard_merge import validate_plan
from .soup import compute_effective_delta

__all__ = [
    "QuantScheme",
    "check_quantization_survival",
    "quantize_dequantize",
]

QuantScheme = Literal["int4_symmetric", "nf4", "int8_per_channel", "fp8_e4m3"]

# Exact 16-level Dettmers (QLoRA / bitsandbytes) NormalFloat4 codebook.
_NF4_CODEBOOK_VALUES: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)

_FP8_E4M3_MAX = 448.0
_FP8_E4M3_MIN_NORMAL = 2.0**-6  # 0.015625
_FP8_E4M3_SUBNORMAL_INV_STEP = 512.0  # 2^9


def _pad_to_group(w_2d: Tensor, group_size: int) -> tuple[Tensor, int]:
    """Pad last dimension with zeros to a multiple of ``group_size``."""
    last_dim = w_2d.shape[1]
    remainder = last_dim % group_size
    pad = (group_size - remainder) if remainder != 0 else 0
    if pad > 0:
        w_padded = F.pad(w_2d, (0, pad), value=0.0)
    else:
        w_padded = w_2d
    return w_padded.reshape(w_2d.shape[0], -1, group_size), last_dim


def _quantize_int4_symmetric(w: Tensor, group_size: int) -> Tensor:
    orig_shape = w.shape
    w_2d = w.reshape(-1, orig_shape[-1])
    groups, last_dim = _pad_to_group(w_2d, group_size)

    absmax = groups.abs().amax(dim=-1, keepdim=True)
    scale = absmax / 7.0
    safe_scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.round(groups / safe_scale).clamp(-7.0, 7.0)
    deq = torch.where(scale > 0, q * scale, torch.zeros_like(groups))
    return deq.reshape(w_2d.shape[0], -1)[:, :last_dim].reshape(orig_shape)


def _quantize_nf4(w: Tensor, group_size: int) -> Tensor:
    orig_shape = w.shape
    w_2d = w.reshape(-1, orig_shape[-1])
    groups, last_dim = _pad_to_group(w_2d, group_size)

    codebook = torch.tensor(_NF4_CODEBOOK_VALUES, device=w.device, dtype=torch.float32)
    midpoints = 0.5 * (codebook[:-1] + codebook[1:])

    absmax = groups.abs().amax(dim=-1, keepdim=True)
    safe_absmax = torch.where(absmax > 0, absmax, torch.ones_like(absmax))
    w_norm = (groups / safe_absmax).clamp(-1.0, 1.0)
    indices = torch.bucketize(w_norm, midpoints)
    q_norm = codebook[indices]
    deq = torch.where(absmax > 0, q_norm * absmax, torch.zeros_like(groups))
    return deq.reshape(w_2d.shape[0], -1)[:, :last_dim].reshape(orig_shape)


def _quantize_int8_per_channel(w: Tensor) -> Tensor:
    absmax = w.abs().amax(dim=-1, keepdim=True)
    scale = absmax / 127.0
    safe_scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.round(w / safe_scale).clamp(-127.0, 127.0)
    return torch.where(scale > 0, q * scale, torch.zeros_like(w))


def _emulate_fp8_e4m3(x_scaled: Tensor) -> Tensor:
    """Pure-PyTorch E4M3fn finite quantization on values already scaled into [-448, 448]."""
    clamped = x_scaled.clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    sign = torch.sign(clamped)
    ax = clamped.abs()

    subnormal_q = (
        torch.round(ax * _FP8_E4M3_SUBNORMAL_INV_STEP) / _FP8_E4M3_SUBNORMAL_INV_STEP
    )
    exponent = torch.floor(torch.log2(ax.clamp_min(_FP8_E4M3_MIN_NORMAL)))
    step = torch.pow(2.0, exponent - 3.0)
    normal_q = (torch.round(ax / step) * step).clamp_max(_FP8_E4M3_MAX)

    magnitude = torch.where(ax < _FP8_E4M3_MIN_NORMAL, subnormal_q, normal_q)
    return sign * magnitude


def _quantize_fp8_e4m3(w: Tensor) -> Tensor:
    absmax = w.abs().amax(dim=-1, keepdim=True)
    scale = absmax / _FP8_E4M3_MAX
    safe_scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    w_scaled = (w / safe_scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)

    fp8_dtype = getattr(torch, "float8_e4m3fn", None)
    if fp8_dtype is not None and w_scaled.device.type != "mps":
        try:
            q_scaled = w_scaled.to(fp8_dtype).to(torch.float32)
        except (RuntimeError, NotImplementedError, TypeError):
            q_scaled = _emulate_fp8_e4m3(w_scaled)
    else:
        q_scaled = _emulate_fp8_e4m3(w_scaled)

    return torch.where(scale > 0, q_scaled * scale, torch.zeros_like(w))


@torch.no_grad()
def quantize_dequantize(
    weight: Tensor,
    *,
    scheme: QuantScheme = "nf4",
    group_size: int = 64,
) -> Tensor:
    """Simulate weight quantization and immediate dequantization in pure PyTorch."""
    if weight.ndim < 1:
        raise ValueError(
            f"weight must have at least 1 dimension, got shape {tuple(weight.shape)}"
        )
    if not weight.is_floating_point():
        raise ValueError(f"weight must be floating-point, got {weight.dtype}")
    if isinstance(group_size, bool) or group_size < 1:
        raise ValueError(f"group_size must be a positive integer, got {group_size!r}")
    if scheme not in ("int4_symmetric", "nf4", "int8_per_channel", "fp8_e4m3"):
        raise ValueError(f"Unsupported quantization scheme {scheme!r}")
    if weight.numel() == 0:
        return weight.detach().clone()

    w = weight.detach().to(dtype=torch.float32)
    if not torch.isfinite(w).all():
        raise ValueError("weight must contain only finite values")

    if scheme == "int4_symmetric":
        deq = _quantize_int4_symmetric(w, group_size)
    elif scheme == "nf4":
        deq = _quantize_nf4(w, group_size)
    elif scheme == "int8_per_channel":
        deq = _quantize_int8_per_channel(w)
    else:
        deq = _quantize_fp8_e4m3(w)

    return deq.to(dtype=weight.dtype)


def _compute_logit_kl(logits_edited: Tensor, logits_quantized: Tensor) -> float:
    if logits_edited.shape != logits_quantized.shape:
        raise ValueError(
            f"forward_fn returned mismatched logit shapes: "
            f"{tuple(logits_edited.shape)} vs {tuple(logits_quantized.shape)}"
        )
    if logits_edited.ndim < 1:
        raise ValueError(
            f"Logits must have at least 1 dimension, got shape {tuple(logits_edited.shape)}"
        )
    if not (logits_edited.is_floating_point() and logits_quantized.is_floating_point()):
        raise ValueError("Logits must be floating-point tensors")

    kl_device = (
        torch.device("cpu")
        if logits_edited.device.type == "mps" or logits_quantized.device.type == "mps"
        else logits_edited.device
    )
    edited_f64 = logits_edited.detach().to(device=kl_device, dtype=torch.float64)
    quant_f64 = logits_quantized.detach().to(device=kl_device, dtype=torch.float64)
    if not (torch.isfinite(edited_f64).all() and torch.isfinite(quant_f64).all()):
        raise ValueError("forward_fn produced non-finite logits")

    log_p = F.log_softmax(edited_f64, dim=-1)
    log_q = F.log_softmax(quant_f64, dim=-1)
    p = log_p.exp()
    kl_per_pos = (p * (log_p - log_q)).sum(dim=-1)
    raw_kl = float(kl_per_pos.mean().item())
    return 0.0 if (math.isfinite(raw_kl) and raw_kl < 0.0) else raw_kl


@torch.no_grad()
def check_quantization_survival(
    edit_plan: EditPlan,
    base_weights: Mapping[str, Tensor],
    *,
    scheme: QuantScheme = "nf4",
    group_size: int = 64,
    min_cosine_retention: float = 0.80,
    max_weight_rmse: float = 0.05,
    max_logit_kl: float = 0.10,
    sample_inputs: Tensor | None = None,
    forward_fn: Callable[[Mapping[str, Tensor], Tensor], Tensor] | None = None,
) -> QuantSurvivalReport:
    """Verify that an EditPlan survives low-bit weight quantization without vanishing.

    Computes exact ``W_edited`` for each active target (respecting ``fixed_magnitude``
    via ``row_scale``), simulates quantization of both ``W_base`` and ``W_edited``,
    and measures weight RMSE, edit cosine retention, and optional forward-pass logit KL.
    """
    validate_plan(edit_plan)
    if isinstance(group_size, bool) or group_size < 1:
        raise ValueError(f"group_size must be a positive integer, got {group_size!r}")
    if scheme not in ("int4_symmetric", "nf4", "int8_per_channel", "fp8_e4m3"):
        raise ValueError(f"Unsupported quantization scheme {scheme!r}")
    if not math.isfinite(min_cosine_retention) or not (
        -1.0 <= min_cosine_retention <= 1.0
    ):
        raise ValueError(
            f"min_cosine_retention must be in [-1, 1], got {min_cosine_retention}"
        )
    if not math.isfinite(max_weight_rmse) or max_weight_rmse < 0.0:
        raise ValueError(
            f"max_weight_rmse must be finite and non-negative, got {max_weight_rmse}"
        )
    if not math.isfinite(max_logit_kl) or max_logit_kl < 0.0:
        raise ValueError(
            f"max_logit_kl must be finite and non-negative, got {max_logit_kl}"
        )
    if (sample_inputs is None) != (forward_fn is None):
        raise ValueError(
            "sample_inputs and forward_fn must either both be provided or both be None"
        )

    active_targets = [target for target in edit_plan.targets if target.active]
    per_module_rmse: dict[str, float] = {}
    warnings: list[str] = []

    edited_weights: dict[str, Tensor] = dict(base_weights)
    quantized_weights: dict[str, Tensor] = dict(base_weights)

    total_dot = 0.0
    total_norm_fp_sq = 0.0

    for target in active_targets:
        key = target.base_weight_key
        if key not in base_weights:
            raise KeyError(f"Missing base weight {key!r}")
        raw_base = base_weights[key]
        if tuple(raw_base.shape) != tuple(target.shape):
            raise ValueError(
                f"Base weight shape mismatch for {key!r}: got {tuple(raw_base.shape)}, "
                f"expected {tuple(target.shape)}"
            )
        if not raw_base.is_floating_point() or not torch.isfinite(raw_base).all():
            raise ValueError(f"Base weight {key!r} must be finite floating-point")

        W_base = raw_base.detach().to(dtype=torch.float32)
        delta_fp = compute_effective_delta(target, W_base)
        W_edited = W_base + delta_fp
        # Apply actual deployment storage dtype rounding before quantization so
        # edits wiped out by BF16/FP16 storage casts are detected honestly.
        W_edited_deployed = W_edited.to(dtype=raw_base.dtype).to(dtype=torch.float32)

        W_base_q = quantize_dequantize(W_base, scheme=scheme, group_size=group_size)
        W_edited_q = quantize_dequantize(
            W_edited_deployed, scheme=scheme, group_size=group_size
        )
        delta_q = W_edited_q - W_base_q

        stat_device = (
            torch.device("cpu") if W_edited.device.type == "mps" else W_edited.device
        )
        diff_q = (W_edited_q - W_edited).to(device=stat_device, dtype=torch.float64)
        rmse = float(
            LA.vector_norm(diff_q.reshape(-1)).item() / math.sqrt(W_edited.numel())
        )
        per_module_rmse[key] = rmse

        dfp64 = delta_fp.to(device=stat_device, dtype=torch.float64)
        dq64 = delta_q.to(device=stat_device, dtype=torch.float64)
        total_dot += float((dq64 * dfp64).sum().item())
        total_norm_fp_sq += float(dfp64.square().sum().item())

        edited_weights[key] = W_edited.to(device=raw_base.device, dtype=raw_base.dtype)
        quantized_weights[key] = W_edited_q.to(
            device=raw_base.device, dtype=raw_base.dtype
        )

    if per_module_rmse:
        observed_max_rmse = max(per_module_rmse.values())
        observed_mean_rmse = sum(per_module_rmse.values()) / len(per_module_rmse)
    else:
        observed_max_rmse = 0.0
        observed_mean_rmse = 0.0

    # Measure directional edit survival <delta_q, delta_fp> / ||delta_fp||^2
    # (folding symmetric overshoot > 1.0 back toward <= 1.0) so low-rank edits
    # (e.g. rank-1 ablations on 1024x1024 matrices) are not falsely rejected by
    # orthogonal element-wise rounding noise across all N*M weights, while tiny
    # sub-quantization edits that collapse to zero still score near 0.0.
    if total_norm_fp_sq == 0.0:
        cosine_retention = 1.0
    else:
        proj_ratio = total_dot / total_norm_fp_sq
        if proj_ratio > 1.0:
            cosine_retention = max(-1.0, 2.0 - proj_ratio)
        else:
            cosine_retention = max(-1.0, proj_ratio)

    logit_kl_drift = 0.0
    if sample_inputs is not None and forward_fn is not None:
        logits_edited = forward_fn(edited_weights, sample_inputs)
        logits_quantized = forward_fn(quantized_weights, sample_inputs)
        logit_kl_drift = _compute_logit_kl(logits_edited, logits_quantized)

    if cosine_retention < min_cosine_retention:
        warnings.append(
            f"Low edit survival under {scheme} (group_size={group_size}): "
            f"cosine_retention={cosine_retention:.4f} < {min_cosine_retention:.4f}; "
            "edit signal may vanish after quantization."
        )
    if observed_max_rmse > max_weight_rmse:
        worst_key = max(per_module_rmse, key=per_module_rmse.__getitem__)
        warnings.append(
            f"High weight quantization RMSE under {scheme}: "
            f"max_weight_rmse={observed_max_rmse:.6f} > {max_weight_rmse:.6f} "
            f"(worst module: {worst_key})."
        )
    if logit_kl_drift > max_logit_kl:
        warnings.append(
            f"High quantization logit KL drift under {scheme}: "
            f"logit_kl_drift={logit_kl_drift:.6f} > {max_logit_kl:.6f}."
        )

    passed = (
        (cosine_retention >= min_cosine_retention)
        and (observed_max_rmse <= max_weight_rmse)
        and (logit_kl_drift <= max_logit_kl)
    )

    return QuantSurvivalReport(
        quant_scheme=scheme,
        group_size=group_size,
        max_weight_rmse=observed_max_rmse,
        mean_weight_rmse=observed_mean_rmse,
        logit_kl_drift=logit_kl_drift,
        cosine_retention=cosine_retention,
        passed=passed,
        warnings=warnings,
        per_module_rmse=per_module_rmse,
    )
