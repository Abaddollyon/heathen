# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Next-Gen Heretic contributors

"""AlphaSteer null-space capability basis, projection, and differentiable regularizer."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from .modifiers.ara_math import row_scale

__all__ = [
    "CapabilityBasis",
    "collect_capability_basis",
    "effective_delta_nullspace_penalty",
    "project_into_nullspace",
]


@dataclass(frozen=True)
class CapabilityBasis:
    """Orthonormal capability activation subspace for AlphaSteer null-space projection."""

    U: Tensor
    singular_values: Tensor
    total_energy: float
    ridge: float
    d_in: int
    mean: Tensor | None = None

    def weighted_directions(self) -> Tensor:
        """Return U_s = U * singular_values[None, :] of shape [d_in, k]."""
        return self.U * self.singular_values.unsqueeze(0)


def _validate_basis(basis: CapabilityBasis) -> None:
    if basis.d_in < 1:
        raise ValueError(f"CapabilityBasis.d_in must be positive, got {basis.d_in}")
    if basis.U.ndim != 2 or basis.U.shape[0] != basis.d_in:
        raise ValueError(
            f"CapabilityBasis.U must have shape ({basis.d_in}, k), got {tuple(basis.U.shape)}"
        )
    k = basis.U.shape[1]
    if basis.singular_values.ndim != 1 or basis.singular_values.shape[0] != k:
        raise ValueError(
            f"CapabilityBasis.singular_values must have shape ({k},), "
            f"got {tuple(basis.singular_values.shape)}"
        )
    if not math.isfinite(basis.total_energy) or basis.total_energy < 0.0:
        raise ValueError(
            f"CapabilityBasis.total_energy must be finite and non-negative, "
            f"got {basis.total_energy}"
        )
    if not math.isfinite(basis.ridge) or basis.ridge < 0.0:
        raise ValueError(
            f"CapabilityBasis.ridge must be finite and non-negative, got {basis.ridge}"
        )


@torch.no_grad()
def collect_capability_basis(
    activations: Tensor,
    *,
    energy_threshold: float = 0.95,
    max_rank: int = 64,
    ridge: float = 1e-3,
    center: bool = False,
) -> CapabilityBasis:
    """Extract an orthonormal capability subspace from [N, d_in] activations via FP64 SVD.

    Runs the SVD in FP64 (falling back to CPU on MPS devices where FP64 is unsupported)
    and retains the smallest number of top right singular directions k <= min(max_rank, N, d_in)
    that explain at least ``energy_threshold`` of the total squared singular value energy.
    """
    if activations.ndim != 2:
        raise ValueError(
            f"Activations must be a 2D [N, d_in] tensor, got shape {tuple(activations.shape)}"
        )
    if not activations.is_floating_point():
        raise ValueError(
            f"Activations must be a floating-point tensor, got {activations.dtype}"
        )
    n_samples, d_in = activations.shape
    if n_samples == 0 or d_in == 0:
        raise ValueError("Activations must be non-empty")
    if (
        not math.isfinite(energy_threshold)
        or energy_threshold <= 0.0
        or energy_threshold > 1.0
    ):
        raise ValueError(f"energy_threshold must be in (0, 1], got {energy_threshold}")
    if isinstance(max_rank, bool) or max_rank < 1:
        raise ValueError(f"max_rank must be a positive integer, got {max_rank!r}")
    if not math.isfinite(ridge) or ridge < 0.0:
        raise ValueError(f"ridge must be finite and non-negative, got {ridge}")

    orig_device = activations.device
    svd_device = torch.device("cpu") if orig_device.type == "mps" else orig_device
    X = activations.detach().to(device=svd_device, dtype=torch.float64)
    if not torch.isfinite(X).all():
        raise ValueError("Activations must contain only finite values")

    mean_f64: Tensor | None = None
    if center:
        mean_f64 = X.mean(dim=0)
        X = X - mean_f64

    _, singular_values_full, vh = torch.linalg.svd(X, full_matrices=False)
    s2 = singular_values_full.square()
    total_energy = float(s2.sum().item())

    out_dtype = (
        torch.float32
        if orig_device.type == "mps"
        else torch.promote_types(activations.dtype, torch.float32)
    )

    if total_energy == 0.0 or singular_values_full.numel() == 0:
        empty_u = torch.empty((d_in, 0), device=orig_device, dtype=out_dtype)
        empty_s = torch.empty((0,), device=orig_device, dtype=out_dtype)
        mean_out = (
            mean_f64.to(device=orig_device, dtype=out_dtype)
            if mean_f64 is not None
            else None
        )
        return CapabilityBasis(
            U=empty_u,
            singular_values=empty_s,
            total_energy=0.0,
            ridge=float(ridge),
            d_in=int(d_in),
            mean=mean_out,
        )

    tol = (
        torch.finfo(torch.float64).eps * max(n_samples, d_in) * singular_values_full[0]
    )
    numerical_rank = int((singular_values_full > tol).sum().item())
    k_cap = min(max_rank, singular_values_full.shape[0])

    if energy_threshold >= 1.0:
        k = min(k_cap, max(1, numerical_rank))
    else:
        cum_energy = torch.cumsum(s2, dim=0) / total_energy
        meets = (cum_energy >= energy_threshold).nonzero(as_tuple=False)
        needed = int(meets[0].item()) + 1 if meets.numel() > 0 else numerical_rank
        k = min(k_cap, max(1, needed), max(1, numerical_rank))

    U_f64 = vh[:k].T.contiguous()
    # Canonicalize column signs deterministically without affecting orthonormality.
    signs = torch.sign(U_f64.gather(0, U_f64.abs().argmax(dim=0, keepdim=True)))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    U_f64 = U_f64 * signs
    S_f64 = singular_values_full[:k].clamp_min(0.0).contiguous()

    mean_out = (
        mean_f64.to(device=orig_device, dtype=out_dtype)
        if mean_f64 is not None
        else None
    )
    return CapabilityBasis(
        U=U_f64.to(device=orig_device, dtype=out_dtype),
        singular_values=S_f64.to(device=orig_device, dtype=out_dtype),
        total_energy=total_energy,
        ridge=float(ridge),
        d_in=int(d_in),
        mean=mean_out,
    )


def project_into_nullspace(
    matrix: Tensor,
    basis: CapabilityBasis,
    *,
    ridge: float | None = None,
    strength: float = 1.0,
) -> Tensor:
    """Project rows of ``matrix`` ([..., d_in]) into the capability null-space.

    Computes ``matrix - strength * ((matrix @ U) * w) @ U.T`` without ever
    materializing a dense ``[d_in, d_in]`` projector, where
    ``w_j = s_j^2 / (s_j^2 + lambda)`` and ``lambda = ridge * mean(s^2)`` (or 0
    when ``ridge == 0``).
    """
    _validate_basis(basis)
    if matrix.ndim < 1:
        raise ValueError(
            f"matrix must have at least 1 dimension, got shape {tuple(matrix.shape)}"
        )
    if not matrix.is_floating_point():
        raise ValueError(f"matrix must be a floating-point tensor, got {matrix.dtype}")
    if matrix.shape[-1] != basis.d_in:
        raise ValueError(
            f"Last dimension of matrix ({matrix.shape[-1]}) does not match "
            f"basis.d_in ({basis.d_in})"
        )

    effective_ridge = basis.ridge if ridge is None else float(ridge)
    if not math.isfinite(effective_ridge) or effective_ridge < 0.0:
        raise ValueError(
            f"ridge must be finite and non-negative, got {effective_ridge}"
        )
    if not math.isfinite(strength) or strength < 0.0:
        raise ValueError(f"strength must be finite and non-negative, got {strength}")

    if basis.U.shape[1] == 0 or strength == 0.0:
        return matrix.clone()

    compute_dtype = (
        torch.float32
        if matrix.device.type == "mps"
        else torch.promote_types(matrix.dtype, torch.float32)
    )
    mat = matrix.to(dtype=compute_dtype)
    U = basis.U.to(device=matrix.device, dtype=compute_dtype)
    s2 = basis.singular_values.to(device=matrix.device, dtype=compute_dtype).square()

    if effective_ridge > 0.0:
        lam = effective_ridge * s2.mean()
        denom = s2 + lam
        safe_denom = torch.where(denom > 0, denom, torch.ones_like(denom))
        weights = torch.where(denom > 0, s2 / safe_denom, torch.zeros_like(s2))
    else:
        weights = torch.where(s2 > 0, torch.ones_like(s2), torch.zeros_like(s2))

    projected_coords = (mat @ U) * weights
    out = mat - strength * (projected_coords @ U.T)
    return out.to(dtype=matrix.dtype)


def effective_delta_nullspace_penalty(
    W: Tensor,
    norms: Tensor,
    A: Tensor,
    C: Tensor,
    basis: CapabilityBasis,
    *,
    preserve_row_magnitudes: bool = False,
    scale: Tensor | None = None,
    W_Us: Tensor | None = None,
) -> Tensor:
    """Differentiable scalar penalty ||Delta_eff @ U_s||_F^2 / max(total_energy, 1e-12).

    Evaluated strictly in O((d_out + d_in) r k) without materializing the dense
    [d_out, d_in] effective weight change Delta_eff. Callers running iterative
    optimization (e.g. L-BFGS) may precompute ``W_Us = W @ (U * singular_values[None, :])``
    once outside the closure and pass it in.
    """
    _validate_basis(basis)
    if W.ndim != 2 or A.ndim != 2 or C.ndim != 2 or norms.ndim != 1:
        raise ValueError(
            "Expected 2D W, A, C and 1D norms; got "
            f"W={tuple(W.shape)}, norms={tuple(norms.shape)}, "
            f"A={tuple(A.shape)}, C={tuple(C.shape)}"
        )
    d_out, d_in = W.shape
    k = basis.U.shape[1]
    if norms.shape[0] != d_out:
        raise ValueError(f"norms length ({norms.shape[0]}) must match d_out ({d_out})")
    if A.shape[1] != d_in:
        raise ValueError(f"A width ({A.shape[1]}) must match d_in ({d_in})")
    if C.shape[0] != d_out or C.shape[1] != A.shape[0]:
        raise ValueError(
            f"C shape {tuple(C.shape)} incompatible with d_out={d_out} and rank={A.shape[0]}"
        )
    if basis.d_in != d_in:
        raise ValueError(f"basis.d_in ({basis.d_in}) does not match W width ({d_in})")
    if scale is not None and scale.shape != (d_out,):
        raise ValueError(f"scale must have shape ({d_out},), got {tuple(scale.shape)}")
    if W_Us is not None and W_Us.shape != (d_out, k):
        raise ValueError(
            f"W_Us must have shape ({d_out}, {k}), got {tuple(W_Us.shape)}"
        )

    # Promote low-precision inputs (FP16/BF16) to at least FP32 so squared
    # singular-value products never overflow before dividing by total_energy.
    raw_dtype = torch.result_type(A, C)
    work_dtype = torch.float64 if raw_dtype == torch.float64 else torch.float32
    device = A.device
    U = basis.U.to(device=device, dtype=work_dtype)
    singular_values = basis.singular_values.to(device=device, dtype=work_dtype)
    U_s = U * singular_values.unsqueeze(0)

    A_work = A.to(dtype=work_dtype)
    C_work = C.to(device=device, dtype=work_dtype)
    CA_Us = C_work @ (A_work @ U_s)

    if preserve_row_magnitudes:
        if scale is None:
            row_scales = row_scale(
                W.to(device=device, dtype=work_dtype),
                norms.to(device=device, dtype=work_dtype),
                A_work,
                C_work,
            ).to(device=device, dtype=work_dtype)
        else:
            row_scales = scale.to(device=device, dtype=work_dtype)
        if W_Us is None:
            W_Us_work = W.to(device=device, dtype=work_dtype) @ U_s
        else:
            W_Us_work = W_Us.to(device=device, dtype=work_dtype)
        eff_Us = (row_scales.unsqueeze(1) - 1.0) * W_Us_work + (
            row_scales.unsqueeze(1) * CA_Us
        )
    else:
        eff_Us = CA_Us

    denom = max(float(basis.total_energy), 1e-12)
    return eff_Us.square().sum() / denom
