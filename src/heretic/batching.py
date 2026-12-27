# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Next-Gen Heretic contributors

"""Prompt batching, stable length-sorted batch planning, and OOM-safe retry helpers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeVar, cast

try:
    import torch

    _TORCH_OOM_ERROR: type[BaseException] | None = getattr(
        torch, "OutOfMemoryError", None
    )
except ImportError:
    _TORCH_OOM_ERROR = None

T = TypeVar("T")
R = TypeVar("R")

BatchSortMode = Literal["none", "length"]

_OOM_ERROR_SUBSTRINGS: tuple[str, ...] = (
    "out of memory",
    "out of device memory",
    "out_of_memory",
    "out_of_device_memory",
    "mps backend out of memory",
    "xpu out of memory",
    "cuda out of memory",
    "hip out of memory",
    "not enough memory",
    "can't allocate memory",
    "cannot allocate memory",
    "cublas_status_alloc_failed",
)


def _is_oom_error(exc: BaseException) -> bool:
    if _TORCH_OOM_ERROR is not None and isinstance(exc, _TORCH_OOM_ERROR):
        return True
    if not isinstance(exc, RuntimeError):
        return False
    message = str(exc).lower()
    return any(marker in message for marker in _OOM_ERROR_SUBSTRINGS)


@dataclass(frozen=True)
class BatchPlan:
    """Planned batches as index groups into the original input sequence."""

    batches: list[list[int]]
    order: list[int]
    mode: BatchSortMode


def plan_batches(
    lengths: Sequence[int],
    batch_size: int,
    mode: BatchSortMode = "none",
    max_padded_tokens: int | None = None,
) -> BatchPlan:
    """Partition item indices into batches, optionally length-sorted for lower padding waste."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if max_padded_tokens is not None and max_padded_tokens <= 0:
        raise ValueError(f"max_padded_tokens must be positive, got {max_padded_tokens}")
    if mode not in ("none", "length"):
        raise ValueError(f"Unsupported batching mode: {mode!r}")

    n = len(lengths)
    if n == 0:
        return BatchPlan(batches=[], order=[], mode=mode)

    for idx, length in enumerate(lengths):
        if length < 0:
            raise ValueError(
                f"Prompt length at index {idx} must be non-negative, got {length}"
            )

    if mode == "length":
        order = sorted(range(n), key=lambda idx: (lengths[idx], idx))
    else:
        order = list(range(n))

    batches: list[list[int]] = []
    if max_padded_tokens is None:
        for start in range(0, n, batch_size):
            batches.append(order[start : start + batch_size])
    else:
        current: list[int] = []
        current_max = 0
        for idx in order:
            length = lengths[idx]
            if length > max_padded_tokens:
                raise ValueError(
                    f"Single prompt at index {idx} has length {length} > max_padded_tokens={max_padded_tokens}"
                )
            next_max = max(current_max, length)
            if current and (
                len(current) >= batch_size
                or next_max * (len(current) + 1) > max_padded_tokens
            ):
                batches.append(current)
                current = [idx]
                current_max = length
            else:
                current.append(idx)
                current_max = next_max
        if current:
            batches.append(current)

    return BatchPlan(batches=batches, order=order, mode=mode)


def padding_waste_ratio(lengths: Sequence[int], plan: BatchPlan) -> float:
    """Compute the fraction of padded token slots wasted by padding across planned batches."""
    if not lengths or not plan.batches:
        return 0.0
    if len(plan.order) != len(lengths):
        raise ValueError(
            f"BatchPlan order length ({len(plan.order)}) does not match lengths ({len(lengths)})"
        )
    for idx, length in enumerate(lengths):
        if length < 0:
            raise ValueError(
                f"Prompt length at index {idx} must be non-negative, got {length}"
            )

    total_padded = sum(
        len(batch) * max(lengths[i] for i in batch) for batch in plan.batches if batch
    )
    if total_padded <= 0:
        return 0.0
    total_actual = sum(lengths)
    return max(0.0, 1.0 - (total_actual / total_padded))


def scatter_results(
    batched_results: Sequence[Sequence[R]],
    plan: BatchPlan,
) -> list[R]:
    """Restore batch outputs to their original input order."""
    if len(plan.batches) != len(batched_results):
        raise ValueError(
            f"Batch count mismatch: expected {len(plan.batches)}, got {len(batched_results)}"
        )
    total = len(plan.order)
    if total == 0:
        return []
    sentinel = object()
    out: list[Any] = [sentinel] * total
    for batch_indices, batch_values in zip(plan.batches, batched_results, strict=True):
        if len(batch_indices) != len(batch_values):
            raise ValueError(
                f"Batch result length mismatch: expected {len(batch_indices)}, got {len(batch_values)}"
            )
        for idx, value in zip(batch_indices, batch_values, strict=True):
            if idx < 0 or idx >= total:
                raise ValueError(
                    f"BatchPlan index {idx} out of bounds for length {total}"
                )
            if out[idx] is not sentinel:
                raise ValueError(f"BatchPlan contains duplicate index {idx}")
            out[idx] = value
    if any(value is sentinel for value in out):
        raise ValueError("BatchPlan did not cover all output indices")
    return cast(list[R], out)


def run_with_oom_retry(
    fn: Callable[[list[T]], R],
    items: list[T],
    batch_size: int,
    on_oom: Callable[[], None] | None = None,
) -> list[R]:
    """Run `fn` over `items` in chunks, halving batch_size on accelerator/CPU OOM."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    catch_types: tuple[type[BaseException], ...] = (
        (_TORCH_OOM_ERROR, RuntimeError)
        if _TORCH_OOM_ERROR is not None
        else (RuntimeError,)
    )

    results: list[R] = []
    current_bs = batch_size
    pos = 0
    while pos < len(items):
        chunk = items[pos : pos + current_bs]
        try:
            results.append(fn(chunk))
            pos += len(chunk)
        except catch_types as exc:
            effective_bs = len(chunk)
            if not _is_oom_error(exc) or current_bs == 1 or effective_bs <= 1:
                raise
            if on_oom is not None:
                on_oom()
            current_bs = max(1, min(current_bs, effective_bs) // 2)
    return results
