# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Differentiable operations for ARA. C denotes the scaled LoRA factor gamma * B."""

import math
from decimal import Decimal
from typing import Literal

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

RepulsionMode = Literal["linear", "softplus"]


class ARANumericalError(ValueError):
    """The proposed edit has no finite, well-defined row normalization."""


def _product_frobenius_bound(a: Tensor, b: Tensor) -> Decimal:
    """Resolve severe cancellation using exact dyadic Gram products.

    ||BA||_F² = <B.T B, A A.T>. Only the final square root and rescaling
    require rounding. Even a direct FP64 dot can lose a small middle term.
    """

    def integer_rows(t: Tensor) -> tuple[list[list[int]], int]:
        rows = t.tolist()
        # All finite binary floats have power-of-two denominators.
        denominator = max(x.as_integer_ratio()[1] for row in rows for x in row)
        return [
            [n * (denominator // d) for n, d in map(float.as_integer_ratio, row)]
            for row in rows
        ], denominator

    def dot(x: list[int], y: list[int]) -> int:
        return sum(u * v for u, v in zip(x, y, strict=True))

    left, da = integer_rows(a)
    right, db = integer_rows(b.T)
    squared = sum(
        dot(left[i], left[j]) * dot(right[i], right[j])
        for i in range(len(left))
        for j in range(len(left))
    )
    return Decimal(squared).sqrt() / (da * db)


@torch.no_grad()
def compute_gated_spectral_bound(
    base_weight: Tensor,
    lora_a: Tensor,
    lora_b: Tensor,
    scaling: float,
    row_scale: Tensor | None = None,
) -> float:
    """Bound the relative spectral change for every gate g in [0, 1].

    With H = S - I and U = scaling * B @ A, the gated change is
    g H W + g S U - g (1 - g) H U. The last coefficient peaks at 1/4.
    A nonzero update to an all-zero base has no finite relative bound.
    """
    if (
        base_weight.ndim != 2
        or not base_weight.numel()
        or lora_a.ndim != 2
        or lora_b.ndim != 2
        or lora_a.shape[0] != lora_b.shape[1]
        or (lora_b.shape[0], lora_a.shape[1]) != base_weight.shape
    ):
        raise ValueError("Incompatible base weight and LoRA factor shapes")
    rows = base_weight.shape[0]
    if row_scale is not None and row_scale.shape != (rows,):
        raise ValueError(f"Expected row_scale of shape ({rows},)")
    device = base_weight.device
    if device.type == "mps":
        device = torch.device("cpu")
    a = lora_a.to(device, torch.float64)
    b = lora_b.to(device, torch.float64)
    s = (
        torch.ones(rows, device=device, dtype=torch.float64)
        if row_scale is None
        else row_scale.to(device, torch.float64)
    )
    if not math.isfinite(scaling) or not (
        torch.isfinite(a).all()
        and torch.isfinite(b).all()
        and torch.isfinite(s).all()
        and torch.isfinite(base_weight).all()
    ):
        raise ValueError("Nonfinite base weight, LoRA factors or scales")
    h = s - 1
    h_norm = h.abs().max().item()
    if scaling == 0 or not a.any() or not b.any():
        return h_norm

    # Keep the factor products in range, even if BA itself would overflow
    # or underflow FP64 before applying the LoRA scale and dividing by ||W||.
    a_max, b_max = a.abs().max().item(), b.abs().max().item()
    s_max = s.abs().max().item()
    diagonal_max = max(s_max, h_norm)
    a_unit, b_unit = a / a_max, b / b_max
    ra = torch.linalg.qr(a_unit.T, mode="r").R

    def update_norm(diagonal: Tensor) -> float:
        scaled_b = (diagonal / diagonal_max)[:, None] * b_unit
        rb = torch.linalg.qr(scaled_b, mode="r").R
        return torch.linalg.svdvals(rb @ ra.T)[0].item()

    numerator = update_norm(s)
    if h_norm:
        numerator += 0.25 * update_norm(h)
    # QR may either introduce a spurious component or erase a genuine one.
    # In the roundoff regime use a conservative bound from the original factors.
    roundoff = (
        8
        * torch.finfo(a.dtype).eps
        * max(*base_weight.shape, a.shape[0])
        * torch.linalg.vector_norm(a_unit).item()
        * torch.linalg.vector_norm(b_unit).item()
    )
    if numerator <= roundoff:
        product = _product_frobenius_bound(a, b)
        if not product:
            return h_norm
        update = product * (Decimal(s_max) + Decimal(h_norm) / 4)
    else:
        update = (
            Decimal(numerator) * Decimal(diagonal_max) * Decimal(a_max) * Decimal(b_max)
        )

    w = base_weight.to(device, torch.float64)
    w_max = w.abs().max().item()
    if not w_max:
        return math.inf
    base_norm = torch.linalg.svdvals(w / w_max)[0].item()
    relative = Decimal(abs(scaling)) * update / (Decimal(w_max) * Decimal(base_norm))
    # A positive change below FP64 range must still have a positive bound.
    return h_norm + max(math.ulp(0.0), float(relative))


def _direct_squared_norms(W: Tensor, A: Tensor, C: Tensor, rows: Tensor) -> Tensor:
    w_rows = W.index_select(0, rows)
    c_rows = C.index_select(0, rows)
    if W.device.type == "mps":
        effective = w_rows.to("cpu", torch.float64) + c_rows.to(
            "cpu", torch.float64
        ) @ A.to("cpu", torch.float64)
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
        distances = torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist")
        return distances.topk(k, dim=1, largest=False).values.mean(1)

    # The matrix-multiply cdist path can report a nonzero self-distance.
    # Smoothing preserves order. Differentiate only the selected pairs to
    # avoid the direct CUDA cdist backward buffer for every query/reference pair.
    with torch.no_grad():
        distances = torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist")
        indices = distances.topk(k, dim=1, largest=False).indices
    delta = a[:, None, :] - b[indices]
    limits = torch.finfo(delta.dtype)
    if eps < math.sqrt(limits.tiny) or eps > math.sqrt(limits.max):
        # Avoid sqrt(0) backward when eps² underflows on coincident rows.
        norm = torch.linalg.vector_norm(delta, dim=-1)
        return torch.hypot(norm, norm.new_tensor(max(eps, limits.tiny))).mean(dim=1)
    squared = delta.square().sum(dim=-1)
    return (squared + eps**2).sqrt().mean(dim=1)


@torch.no_grad()
def input_span_basis(good: Tensor, bad: Tensor) -> Tensor:
    """Return orthonormal columns spanning the numerically independent input rows."""
    inputs = torch.cat((good, bad), dim=0)
    svd_inputs = inputs.cpu() if inputs.device.type == "mps" else inputs
    _, singular, vh = torch.linalg.svd(svd_inputs, full_matrices=False)
    tolerance = torch.finfo(svd_inputs.dtype).eps * max(svd_inputs.shape) * singular[0]
    return vh[singular > tolerance].T.contiguous().to(device=inputs.device)
