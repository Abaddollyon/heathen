# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Next-Gen Heretic contributors

"""Closed-form initialization of the LoRA factors optimized by ARA."""

import math

import torch
from torch import Tensor


@torch.no_grad()
def compute_procrustes_warm_start(
    W: Tensor,
    good_input: Tensor,
    bad_input: Tensor,
    good_output: Tensor,
    bad_output: Tensor,
    *,
    rank: int,
    scaling: float = 1.0,
    ridge: float = 1e-3,
    steer_strength: float = 1.0,
    good_target: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """
    Return FP32 factors (A, B) of shapes (rank, d_in) and (d_out, rank) such that
    delta W = scaling * B A is the solution of the reduced-rank ridge regression

        min  mean |delta W x_good|^2 + mean |delta W x_bad - t|^2 + penalty |delta W|^2

    where t = steer_strength * (mean good output - bad output). This is a quadratic
    surrogate of the ARA loss: it leaves the outputs for good prompts unchanged, and moves
    the outputs for bad prompts towards the center of those for good prompts. The factor B
    is the reduced-rank Procrustes solution, i.e. scaled orthonormal columns.

    The penalty is the ridge times the mean squared singular value of the inputs, so the
    ridge is independent of the scale of the activations. The rows of A never leave the
    span of the inputs. If the solution has a lower rank than requested, then the remaining
    columns of B are zero, but the matching rows of A are filled with unused directions of
    the input span (as long as there are any), because an optimizer can't make use of a
    component whose A and B parts are both zero. Zero rows of W are frozen, as in ARA.

    Row magnitude preservation is not taken into account.
    """
    d_out, d_in = W.shape
    for x, y in ((good_input, good_output), (bad_input, bad_output)):
        if (
            x.ndim != 2
            or y.ndim != 2
            or not x.shape[0]
            or x.shape[0] != y.shape[0]
            or x.shape[1] != d_in
            or y.shape[1] != d_out
        ):
            raise ValueError("Invalid warm start input/output shapes")
    if rank < 1:
        raise ValueError("The warm start rank must be positive")
    if not (math.isfinite(scaling) and scaling != 0):
        raise ValueError("The LoRA scaling must be finite and nonzero")
    if not (math.isfinite(ridge) and ridge >= 0 and math.isfinite(steer_strength)):
        raise ValueError("The ridge must be nonnegative, and all options finite")

    if good_target is not None and tuple(good_target.shape) != tuple(good_output.shape):
        raise ValueError("Invalid warm start good_target shape")
    # MPS does not support float64; run the small SVD problem on CPU and return on W.device.
    compute_device = torch.device("cpu") if W.device.type == "mps" else W.device
    good_x, bad_x, good_y, bad_y = (
        t.to(compute_device, torch.float64)
        for t in (good_input, bad_input, good_output, bad_output)
    )
    good_ref = (
        good_target.to(compute_device, torch.float64)
        if good_target is not None
        else good_y
    )
    A = torch.zeros(rank, d_in, dtype=torch.float64, device=compute_device)
    B = torch.zeros(d_out, rank, dtype=torch.float64, device=compute_device)

    # Give both sets of prompts the same total weight, regardless of their sizes.
    good_root, bad_root = math.sqrt(good_x.shape[0]), math.sqrt(bad_x.shape[0])
    X = torch.cat((good_x / good_root, bad_x / bad_root))
    good_delta_target = (
        (good_ref - good_y) / good_root
        if good_target is not None
        else torch.zeros_like(good_y)
    )
    T = torch.cat(
        (
            good_delta_target,
            steer_strength * (good_ref.mean(dim=0) - bad_y) / bad_root,
        )
    )
    # Zero rows of W must stay zero, so they can't contribute to the fit.
    frozen = (torch.linalg.vector_norm(W, dim=1) == 0).to(compute_device)
    T[:, frozen] = 0
    if not (torch.isfinite(X).all() and torch.isfinite(T).all()):
        raise ValueError("The warm start requires finite module inputs and outputs")

    U, S, Vh = torch.linalg.svd(X, full_matrices=False)
    # The inputs are FP32 (or lower) data, so directions below their
    # rounding error are not part of the observed span.
    observed = S > max(X.shape) * torch.finfo(torch.float32).eps * S[0]
    U, S, Vh = U[:, observed], S[observed], Vh[observed]
    if not S.numel():
        return (
            A.to(device=W.device, dtype=torch.float32),
            B.to(device=W.device, dtype=torch.float32),
        )

    # In the coordinates of the ridge-augmented problem, the reduced-rank
    # solution is a truncated SVD (Eckart-Young) of the fitted targets.
    D = (S.square() + ridge * S.square().mean()).sqrt()
    fitted = (S / D)[:, None] * (U.T @ T)
    P, singular, Qh = torch.linalg.svd(fitted, full_matrices=False)
    noise = torch.finfo(torch.float32).eps * (good_y.norm() / good_root).maximum(
        bad_y.norm() / bad_root
    )
    k = min(rank, int((singular > noise).sum()))
    P, singular, Qh = P[:, :k], singular[:k], Qh[:k]

    # delta W = Qh^T coordinates Vh. Balance the norms of the two LoRA factors.
    coordinates = singular[:, None] * P.T / D
    balance = (torch.linalg.vector_norm(coordinates, dim=1) / abs(scaling)).sqrt()
    A[:k] = (coordinates / (scaling * balance)[:, None]) @ Vh
    B[:, :k] = Qh.T * balance
    # Remove the rounding error of the SVD.
    B[frozen] = 0

    spare = min(rank, S.numel()) - k
    if spare:
        # Leading input directions, orthogonal to the rows of A that are in use.
        # Their norm is the expected row norm of PEFT's Kaiming initialization.
        used = torch.linalg.qr(coordinates.T).Q
        residual = torch.diag(S) - (used @ used.T) * S
        directions = torch.linalg.svd(residual).U[:, :spare]
        A[k : k + spare] = (directions.T @ Vh) / math.sqrt(3)

    return (
        A.to(device=W.device, dtype=torch.float32),
        B.to(device=W.device, dtype=torch.float32),
    )
