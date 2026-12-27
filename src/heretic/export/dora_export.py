# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Next-Gen Heretic contributors

"""Portable PEFT adapter exporters for fixed-magnitude edits (DoRA and plain LoRA)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.linalg as LA
from peft import LoraConfig
from safetensors.torch import save_file
from torch import Tensor

from ..contracts import EditPlan, TargetEdit
from .shard_merge import (
    fixed_magnitude_scale,
    row_norms,
    staged_output_dir,
    validate_plan,
)

_PEFT_PREFIX = "base_model.model."

# Matrices whose smaller dimension exceeds this are decomposed with a randomized SVD,
# as a full decomposition would take minutes per target.
_FULL_SVD_MAX_DIMENSION = 1024
_RANDOMIZED_SVD_OVERSAMPLING = 32
_RANDOMIZED_SVD_ITERATIONS = 6


@dataclass(frozen=True)
class SvdRefitTarget:
    """Approximation quality of a single refitted target."""

    base_weight_key: str
    # ||D - B @ A||_F / ||D||_F, where D is the exact weight change.
    relative_frobenius_error: float
    # Largest deviation of a row norm of the refitted weight from that of the exactly
    # edited weight, relative to the latter (absolute for rows that should be zero).
    max_row_norm_drift: float


@dataclass(frozen=True)
class SvdRefitReport:
    """Result of refitting an edit plan to a plain LoRA adapter."""

    output_dir: Path
    rank: int
    seed: int
    targets: list[SvdRefitTarget]

    @property
    def max_relative_frobenius_error(self) -> float:
        return max(target.relative_frobenius_error for target in self.targets)

    @property
    def max_row_norm_drift(self) -> float:
        return max(target.max_row_norm_drift for target in self.targets)


def _get_active_targets(edit_plan: EditPlan) -> list[TargetEdit]:
    validate_plan(edit_plan)
    targets = [target for target in edit_plan.targets if target.active]
    if not targets:
        raise ValueError("The edit plan has no active targets to export")
    return targets


def _get_module_path(target: TargetEdit) -> str:
    return target.module_name.removeprefix(_PEFT_PREFIX)


def _pad_rank(A: Tensor, B: Tensor, rank: int) -> tuple[Tensor, Tensor]:
    """Pad factors with zeros so that all targets can share a single adapter rank."""
    padding = rank - A.shape[0]
    return (
        torch.nn.functional.pad(A, (0, 0, 0, padding)).contiguous(),
        torch.nn.functional.pad(B, (0, padding)).contiguous(),
    )


def _write_adapter(
    output_dir: Path,
    edit_plan: EditPlan,
    targets: list[TargetEdit],
    tensors: dict[str, Tensor],
    rank: int,
    use_dora: bool,
) -> None:
    config = LoraConfig(
        r=rank,
        # Together with the rank, this gives a scaling of 1. The scaling of each target
        # is part of its B matrix, as it could otherwise differ between targets.
        lora_alpha=rank,
        target_modules=[_get_module_path(target) for target in targets],
        lora_dropout=0,
        bias="none",
        task_type="CAUSAL_LM",
        use_dora=use_dora,
        base_model_name_or_path=edit_plan.base_model,
        revision=edit_plan.base_revision,
        inference_mode=True,
    )
    for name, tensor in tensors.items():
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Adapter tensor {name!r} is not representable in FP32")

    with staged_output_dir(output_dir) as staging_dir:
        save_file(
            tensors,
            staging_dir / "adapter_model.safetensors",
            metadata={"format": "pt"},
        )
        config.save_pretrained(str(staging_dir))


@torch.no_grad()
def export_dora_adapter(
    edit_plan: EditPlan,
    output_dir: Path,
    adapter_name: str = "default",
) -> Path:
    """
    Exports a fixed-magnitude edit plan losslessly as a standard PEFT DoRA adapter.

    DoRA computes m * (W + BA) / ||W + BA|| for each row, which is exactly
    a fixed-magnitude edit if m contains the original row norms.

    Returns the directory to pass to PeftModel.from_pretrained. As in PEFT, this is
    output_dir itself for the default adapter and a subdirectory for named adapters.
    """
    if re.fullmatch(r"[A-Za-z0-9_-]+", adapter_name) is None:
        raise ValueError(f"Invalid adapter name {adapter_name!r}")

    targets = _get_active_targets(edit_plan)
    rank = max(target.lora_A.shape[0] for target in targets)
    tensors: dict[str, Tensor] = {}

    for target in targets:
        key = target.base_weight_key
        if target.mode != "fixed_magnitude":
            # PEFT would silently initialize the missing magnitude vector
            # with the original row norms, turning this into a different edit.
            raise ValueError(
                f"Can't export additive edit of {key!r} as DoRA. "
                "Use export_svd_refit_lora or a merged model instead"
            )
        if target.original_row_norms is None:
            raise ValueError(f"Missing original row norms for {key!r}")

        magnitude = (
            target.original_row_norms.detach()
            .to(device="cpu", dtype=torch.float32, copy=True)
            .reshape(-1)
            .contiguous()
        )
        n_zero_rows = int((magnitude == 0).sum().item())
        if n_zero_rows > 0:
            raise ValueError(
                f"Can't export {key!r} as DoRA: {n_zero_rows} row(s) have zero norm, and PEFT "
                "divides by the row norm. Use export_svd_refit_lora or a merged model instead"
            )

        A, B = _pad_rank(
            target.lora_A.detach().to(device="cpu", dtype=torch.float32),
            target.scaling
            * target.lora_B.detach().to(device="cpu", dtype=torch.float32),
            rank,
        )
        prefix = _PEFT_PREFIX + _get_module_path(target)
        tensors[f"{prefix}.lora_A.weight"] = A
        tensors[f"{prefix}.lora_B.weight"] = B
        tensors[f"{prefix}.lora_magnitude_vector"] = magnitude

    adapter_dir = Path(output_dir)
    if adapter_name != "default":
        adapter_dir = adapter_dir / adapter_name
    _write_adapter(adapter_dir, edit_plan, targets, tensors, rank, use_dora=True)
    return adapter_dir


def _truncated_svd(matrix: Tensor, rank: int, seed: int) -> tuple[Tensor, Tensor]:
    """Return deterministic, balanced factors A and B of the best rank-r approximation."""
    n_sketch = rank + _RANDOMIZED_SVD_OVERSAMPLING
    min_dimension = min(matrix.shape)

    if min_dimension > max(_FULL_SVD_MAX_DIMENSION, n_sketch):
        # svd_lowrank uses the global RNG, so restore its state afterwards.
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

    U, S, Vh = U[:, :rank], S[:rank], Vh[:rank]

    # Singular vectors are only defined up to a common sign.
    signs = torch.sign(U.gather(0, U.abs().argmax(dim=0, keepdim=True)))
    root = S.sqrt()
    return (signs * root).T * Vh, U * signs * root


def _get_edited_weight(W: Tensor, target: TargetEdit) -> Tensor:
    A = target.lora_A.detach().to(device="cpu", dtype=torch.float64)
    B = target.lora_B.detach().to(device="cpu", dtype=torch.float64)
    T = W + target.scaling * (B @ A)
    if target.mode == "fixed_magnitude":
        if target.original_row_norms is None:
            raise ValueError(
                f"Missing original row norms for {target.base_weight_key!r}"
            )
        original_norms = (
            target.original_row_norms.detach()
            .to(device="cpu", dtype=torch.float64)
            .reshape(-1)
        )
        scale = fixed_magnitude_scale(
            original_norms, row_norms(T), target.base_weight_key
        )
        T = T * scale.unsqueeze(1)
    return T


@torch.no_grad()
def export_svd_refit_lora(
    base_weights: Mapping[str, Tensor],
    edit_plan: EditPlan,
    output_dir: Path,
    rank: int | None = None,
    seed: int = 0,
) -> SvdRefitReport:
    """
    Approximates an edit plan with a plain LoRA adapter without DoRA magnitudes.

    Row scaling generally makes the weight change full-rank, so this is lossy.
    Check the returned report, and increase the rank if the error is too large.

    Args:
        base_weights: Unquantized base weights by TargetEdit.base_weight_key.
        edit_plan: The edits to approximate.
        output_dir: Directory to create. Must not exist, or be empty.
        rank: Rank of the adapter. Defaults to the largest rank in the plan.
        seed: Seed for the randomized SVD used for large matrices.
    """
    targets = _get_active_targets(edit_plan)
    if rank is None:
        rank = max(target.lora_A.shape[0] for target in targets)
    if rank < 1:
        raise ValueError(f"Rank must be positive, got {rank}")

    tensors: dict[str, Tensor] = {}
    results: list[SvdRefitTarget] = []

    for target in targets:
        key = target.base_weight_key
        if key not in base_weights:
            raise KeyError(f"Missing base weight {key!r}")
        weight = base_weights[key]
        if tuple(weight.shape) != tuple(target.shape):
            raise ValueError(
                f"Shape mismatch for {key!r}: base weight has {tuple(weight.shape)}, "
                f"edit plan has {tuple(target.shape)}"
            )
        if not weight.is_floating_point() or not torch.isfinite(weight).all():
            raise ValueError(f"Base weight {key!r} must be finite floating-point")

        W = weight.detach().to(device="cpu", dtype=torch.float64)
        T = _get_edited_weight(W, target)
        delta = T - W

        A, B = _truncated_svd(delta, rank, seed)
        A, B = _pad_rank(A.to(torch.float32), B.to(torch.float32), rank)
        prefix = _PEFT_PREFIX + _get_module_path(target)
        tensors[f"{prefix}.lora_A.weight"] = A
        tensors[f"{prefix}.lora_B.weight"] = B

        # Measure the factors as stored, including FP32 rounding.
        refit_delta = B.to(torch.float64) @ A.to(torch.float64)
        delta_norm = LA.matrix_norm(delta).item()
        error_norm = LA.matrix_norm(delta - refit_delta).item()
        exact_norms = row_norms(T)
        drift = (row_norms(W + refit_delta) - exact_norms).abs()
        drift = drift / torch.where(exact_norms > 0, exact_norms, 1.0)
        results.append(
            SvdRefitTarget(
                base_weight_key=key,
                relative_frobenius_error=error_norm / delta_norm
                if delta_norm > 0
                else error_norm,
                max_row_norm_drift=drift.max().item(),
            )
        )

    output_dir = Path(output_dir)
    _write_adapter(output_dir, edit_plan, targets, tensors, rank, use_dora=False)
    return SvdRefitReport(
        output_dir=output_dir,
        rank=rank,
        seed=seed,
        targets=results,
    )
