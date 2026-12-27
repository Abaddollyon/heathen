# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Next-Gen Heretic contributors

"""Prompt batching, stable length-sorted batch planning, and OOM-safe retry helpers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeVar, cast

T = TypeVar("T")
R = TypeVar("R")

BatchSortMode = Literal["none", "length"]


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

    n = len(lengths)
    if n == 0:
        return BatchPlan(batches=[], order=[], mode=mode)

    if mode == "length":
        order = sorted(range(n), key=lambda idx: (lengths[idx], idx))
    elif mode == "none":
        order = list(range(n))
    else:
        raise ValueError(f"Unsupported batching mode: {mode!r}")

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


def scatter_results(
    batched_results: Sequence[Sequence[R]],
    plan: BatchPlan,
) -> list[R]:
    """Restore batch outputs to their original input order."""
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
    """Run `fn` over `items` in chunks, halving batch_size on accelerator OOM."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    results: list[R] = []
    current_bs = batch_size
    pos = 0
    while pos < len(items):
        chunk = items[pos : pos + current_bs]
        try:
            results.append(fn(chunk))
            pos += len(chunk)
        except RuntimeError as exc:
            message = str(exc).lower()
            is_oom = "out of memory" in message or "mps backend out of memory" in message
            if not is_oom or current_bs == 1:
                raise
            if on_oom is not None:
                on_oom()
            current_bs = max(1, current_bs // 2)
    return results
