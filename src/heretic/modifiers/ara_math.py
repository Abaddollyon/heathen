# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Next-Gen Heretic contributors

"""Differentiable operations for ARA. C denotes the scaled LoRA factor gamma * B."""

import math

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint


class ARANumericalError(ValueError):
    """The proposed edit has no finite, well-defined row normalization."""


def _direct_squared_norms(W: Tensor, A: Tensor, C: Tensor, rows: Tensor) -> Tensor:
    w_rows = W.index_select(0, rows)
    c_rows = C.index_select(0, rows)
    if W.device.type == "mps":
        effective = (
            w_rows.to("cpu", torch.float64)
            + c_rows.to("cpu", torch.float64) @ A.to("cpu", torch.float64)
        )
        return effective.square().sum(dim=1)
    effective = w_rows.double() + c_rows.double() @ A.double()
    return effective.square().sum(dim=1)


def _update_squared_norms(A: Tensor, C: Tensor) -> Tensor:
    return ((C @ (A @ A.T)) * C).sum(dim=1)


def lowrank_squared_row_norms(
    W: Tensor,
    A: Tensor,
    C: Tensor,
    u: Tensor,
    *,
    update_squared: Tensor | None = None,
) -> Tensor:
    """Squared norms of W + CA given the precomputed squared base norms u.

    The caller freezes zero base rows in C. Keep both A-dependent products
    inside the closure so line searches see the correct values and gradients.
    """
    cross = (C * (W @ A.T)).sum(dim=1)
    quad = _update_squared_norms(A, C) if update_squared is None else update_squared
    q = u + 2 * cross + quad
    with torch.no_grad():
        bound = 64 * torch.finfo(torch.float32).eps * (u + 2 * cross.abs() + quad.abs())
        suspect = ~torch.isfinite(q) | ((u > 0) & (q <= bound))
        rows = suspect.nonzero().flatten()
    if rows.numel() == 0:
        return q

    # Masking a nonfinite Gram product in index_copy's backward would still
    # multiply zero by inf. Disconnect that graph completely in this rare case.
    if not torch.isfinite(q[rows]).all():
        rows = torch.arange(W.shape[0], device=W.device)

    # Checkpoint before gathering W so backward never retains all FP64 tiles.
    pieces = []
    for tile in rows.split(16):
        if torch.is_grad_enabled():
            direct = checkpoint(
                _direct_squared_norms, W, A, C, tile, use_reentrant=False
            )
        else:
            direct = _direct_squared_norms(W, A, C, tile)
        pieces.append(direct)
    corrected = torch.cat(pieces)
    with torch.no_grad():
        base_rows = u[rows]
        base = (
            base_rows.to("cpu", torch.float64)
            if base_rows.device.type == "mps"
            else base_rows.double()
        )
        invalid = (
            ~torch.isfinite(corrected)
            | ~torch.isfinite(base)
            | ((base > 0) & (corrected <= 1e-24 * base))
        )
        # A finite FP64 result may still overflow or underflow on return.
        narrowed = corrected.to(device=q.device, dtype=q.dtype)
        if (
            invalid.to(q.device)
            | ~torch.isfinite(narrowed)
            | ((base.to(q.device) > 0) & (narrowed == 0))
        ).any():
            raise ARANumericalError("Singular or nonfinite effective weight row")
    if rows.numel() == q.numel():
        return corrected.to(device=q.device, dtype=q.dtype)
    return q.index_copy(0, rows, corrected.to(device=q.device, dtype=q.dtype))


def row_scale(
    W: Tensor,
    norms: Tensor,
    A: Tensor,
    C: Tensor,
    *,
    update_squared: Tensor | None = None,
) -> Tensor:
    """Scale positive rows to their original magnitudes, leaving frozen rows at one."""
    q = lowrank_squared_row_norms(
        W, A, C, norms.square(), update_squared=update_squared
    )
    zero = norms == 0
    # Mask before sqrt and division to avoid 0/0 and infinite backward values.
    return norms.masked_fill(zero, 1) / q.masked_fill(zero, 1).sqrt()


def prepare_update(
    W: Tensor,
    norms: Tensor,
    A: Tensor,
    B: Tensor,
    scaling: float,
    *,
    preserve_row_magnitudes: bool,
    norm_penalty_weight: float = 0.0,
    max_row_norm_ratio: float | None = None,
) -> tuple[Tensor, Tensor | None, Tensor]:
    """Return deployable B, optional output scale and weighted relative update cost."""
    B = B.masked_fill((norms == 0)[:, None], 0)
    quad = None
    penalty = A.new_zeros(())
    if norm_penalty_weight or max_row_norm_ratio is not None:
        quad = _update_squared_norms(A, scaling * B).clamp_min(0)
        if max_row_norm_ratio is not None:
            limit = max_row_norm_ratio * norms
            # At B=0 the bound must leave the step-zero gradient intact.
            clip = quad > limit.square()
            divisor = torch.where(clip, quad, 1).sqrt()
            ratio = torch.where(clip, limit / divisor, 1)
            B = B * ratio[:, None]
            quad = quad * ratio.square()
        if norm_penalty_weight:
            penalty = norm_penalty_weight * (quad / (norms + 1e-8).square()).mean()
    scale = None
    if preserve_row_magnitudes:
        scale = row_scale(W, norms, A, scaling * B, update_squared=quad)
    return B, scale, penalty


def adapter_output(
    inputs: Tensor,
    base_product: Tensor,
    A: Tensor,
    C: Tensor,
    scale: Tensor | None,
    bias: Tensor | None,
) -> Tensor:
    """Apply the low-rank edit to a cached, bias-free base product."""
    output = base_product + (inputs @ A.T) @ C.T
    if scale is not None:
        output = output * scale
    return output if bias is None else output + bias


def mean_distances_to_knn(
    a: Tensor,
    b: Tensor,
    k: int,
    eps: float = 1e-6,
) -> Tensor:
    """Mean smoothed Euclidean distance to each query's nearest reference rows."""
    if a.ndim != 2 or b.ndim != 2 or not a.numel() or not b.numel():
        raise ValueError("kNN requires nonempty matrices")
    if k < 1:
        raise ValueError("k must be positive")
    if not math.isfinite(eps) or eps < 0:
        raise ValueError("kNN epsilon must be finite and nonnegative")
    k = min(k, b.shape[0])
    if not eps:
        return torch.cdist(a, b).topk(k, dim=1, largest=False).values.mean(1)

    # The matrix-multiply cdist path can report a nonzero self-distance.
    # Smoothing preserves order. Differentiate only the selected pairs to
    # avoid the direct CUDA cdist backward buffer for every query/reference pair.
    with torch.no_grad():
        distances = torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist")
        indices = distances.topk(k, dim=1, largest=False).indices
    squared = (a[:, None, :] - b[indices]).square().sum(dim=-1)
    return (squared + eps**2).sqrt().mean(dim=1)


@torch.no_grad()
def input_span_basis(good: Tensor, bad: Tensor) -> Tensor:
    """Return orthonormal columns spanning the numerically independent input rows."""
    inputs = torch.cat((good, bad), dim=0)
    svd_inputs = inputs.cpu() if inputs.device.type == "mps" else inputs
    _, singular, vh = torch.linalg.svd(svd_inputs, full_matrices=False)
    tolerance = torch.finfo(svd_inputs.dtype).eps * max(svd_inputs.shape) * singular[0]
    return vh[singular > tolerance].T.contiguous().to(device=inputs.device)
