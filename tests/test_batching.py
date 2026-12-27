# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Next-Gen Heretic contributors

"""Tests for prompt batching, length-sorted planning, padding waste accounting, and OOM retry."""

from __future__ import annotations

import unittest
from typing import Any, cast

import torch

from heretic.batching import (
    BatchPlan,
    padding_waste_ratio,
    plan_batches,
    run_with_oom_retry,
    scatter_results,
)


class PlanBatchesTests(unittest.TestCase):
    def test_mode_none_and_mode_length_with_ragged_final_batch(self) -> None:
        lengths = [40, 10, 30, 20, 50, 15, 25]

        plan_none = plan_batches(lengths, batch_size=3, mode="none")
        self.assertEqual(plan_none.mode, "none")
        self.assertEqual(plan_none.order, [0, 1, 2, 3, 4, 5, 6])
        self.assertEqual(plan_none.batches, [[0, 1, 2], [3, 4, 5], [6]])

        plan_len = plan_batches(lengths, batch_size=3, mode="length")
        self.assertEqual(plan_len.mode, "length")
        self.assertEqual(plan_len.order, [1, 5, 3, 6, 2, 0, 4])
        self.assertEqual(plan_len.batches, [[1, 5, 3], [6, 2, 0], [4]])

    def test_stability_on_duplicate_and_equal_lengths(self) -> None:
        lengths = [12, 5, 12, 5, 12, 8, 5]
        plan = plan_batches(lengths, batch_size=3, mode="length")
        # Ties must preserve original ascending index order.
        self.assertEqual(plan.order, [1, 3, 6, 5, 0, 2, 4])
        self.assertEqual(plan.batches, [[1, 3, 6], [5, 0, 2], [4]])

    def test_empty_input(self) -> None:
        for mode in ("none", "length"):
            plan = plan_batches([], batch_size=4, mode=cast(Any, mode))
            self.assertEqual(
                plan, BatchPlan(batches=[], order=[], mode=cast(Any, mode))
            )

    def test_max_padded_tokens_packing_and_overflow(self) -> None:
        lengths = [5, 20, 5, 10, 10]
        plan = plan_batches(lengths, batch_size=4, mode="length", max_padded_tokens=25)
        # Sorted order: [0(5), 2(5), 3(10), 4(10), 1(20)]
        # Batch 0: [0, 2] -> max=5, padded=10 <= 25; adding 3(10) -> max=10, padded=30 > 25
        # Batch 1: [3, 4] -> max=10, padded=20 <= 25; adding 1(20) -> max=20, padded=60 > 25
        # Batch 2: [1] -> max=20, padded=20 <= 25
        self.assertEqual(plan.order, [0, 2, 3, 4, 1])
        self.assertEqual(plan.batches, [[0, 2], [3, 4], [1]])
        for batch in plan.batches:
            self.assertLessEqual(len(batch), 4)
            self.assertLessEqual(len(batch) * max(lengths[i] for i in batch), 25)

        # Single-item overflow raises ValueError.
        with self.assertRaisesRegex(ValueError, "max_padded_tokens"):
            plan_batches([5, 30, 10], batch_size=4, mode="length", max_padded_tokens=25)

    def test_invalid_arguments_raise(self) -> None:
        with self.assertRaises(ValueError):
            plan_batches([10, 20], batch_size=0)
        with self.assertRaises(ValueError):
            plan_batches([10, 20], batch_size=2, max_padded_tokens=0)
        with self.assertRaises(ValueError):
            plan_batches([], batch_size=2, mode=cast(Any, "invalid"))
        with self.assertRaises(ValueError):
            plan_batches([10, -1], batch_size=2, mode="length")


class ScatterResultsTests(unittest.TestCase):
    def test_restores_exact_order_for_strings(self) -> None:
        prompts = [f"prompt-{i}" for i in range(7)]
        lengths = [100, 10, 100, 5, 10, 50, 5]
        plan = plan_batches(lengths, batch_size=3, mode="length")

        batched_outputs = [
            [f"resp:{prompts[idx]}" for idx in batch] for batch in plan.batches
        ]
        restored = scatter_results(batched_outputs, plan)
        self.assertEqual(restored, [f"resp:{p}" for p in prompts])

    def test_restores_exact_order_for_tensors(self) -> None:
        lengths = [64, 8, 32, 8, 16]
        source_tensors = [torch.full((4,), float(i)) for i in range(len(lengths))]
        plan = plan_batches(lengths, batch_size=2, mode="length")

        batched_tensors = [
            [source_tensors[idx] * 2.0 for idx in batch] for batch in plan.batches
        ]
        restored = scatter_results(batched_tensors, plan)
        self.assertEqual(len(restored), len(source_tensors))
        for expected, actual in zip(source_tensors, restored, strict=True):
            self.assertTrue(torch.equal(actual, expected * 2.0))

    def test_empty_and_mismatch_errors(self) -> None:
        empty_plan = plan_batches([], batch_size=4, mode="length")
        self.assertEqual(scatter_results([], empty_plan), [])

        with self.assertRaisesRegex(ValueError, "Batch count mismatch"):
            scatter_results([["extra"]], empty_plan)

        plan = plan_batches([10, 20, 30], batch_size=2, mode="none")
        with self.assertRaisesRegex(ValueError, "Batch result length mismatch"):
            scatter_results([["only-one"], ["third"]], plan)

        with self.assertRaisesRegex(ValueError, "Batch count mismatch"):
            scatter_results([["a", "b"]], plan)

        dup_plan = BatchPlan(batches=[[0, 0]], order=[0, 1], mode="none")
        with self.assertRaisesRegex(ValueError, "duplicate index"):
            scatter_results([["a", "b"]], dup_plan)

        oob_plan = BatchPlan(batches=[[0, 5]], order=[0, 1], mode="none")
        with self.assertRaisesRegex(ValueError, "out of bounds"):
            scatter_results([["a", "b"]], oob_plan)


class PaddingWasteRatioTests(unittest.TestCase):
    def test_empty_and_zero_waste_cases(self) -> None:
        empty_plan = plan_batches([], batch_size=4, mode="length")
        self.assertEqual(padding_waste_ratio([], empty_plan), 0.0)

        equal_lengths = [16, 16, 16, 16]
        equal_plan = plan_batches(equal_lengths, batch_size=2, mode="none")
        self.assertEqual(padding_waste_ratio(equal_lengths, equal_plan), 0.0)

        zero_lengths = [0, 0, 0]
        zero_plan = plan_batches(zero_lengths, batch_size=2, mode="none")
        self.assertEqual(padding_waste_ratio(zero_lengths, zero_plan), 0.0)

    def test_length_sorting_strictly_reduces_padding_waste(self) -> None:
        skewed = [8, 256, 10, 240, 12, 250, 9, 245]
        plan_none = plan_batches(skewed, batch_size=4, mode="none")
        plan_len = plan_batches(skewed, batch_size=4, mode="length")

        waste_none = padding_waste_ratio(skewed, plan_none)
        waste_len = padding_waste_ratio(skewed, plan_len)

        # Hand-check exact formula on plan_none:
        # Batch 0: [8, 256, 10, 240] -> 4 * 256 = 1024
        # Batch 1: [12, 250, 9, 245] -> 4 * 250 = 1000
        expected_none = 1.0 - (sum(skewed) / (4 * 256 + 4 * 250))
        self.assertAlmostEqual(waste_none, expected_none, places=12)

        # Hand-check exact formula on plan_len:
        # Batch 0: [8, 9, 10, 12] -> 4 * 12 = 48
        # Batch 1: [240, 245, 250, 256] -> 4 * 256 = 1024
        expected_len = 1.0 - (sum(skewed) / (4 * 12 + 4 * 256))
        self.assertAlmostEqual(waste_len, expected_len, places=12)

        self.assertLess(waste_len, waste_none)


class RunWithOomRetryTests(unittest.TestCase):
    def test_halves_batch_size_calls_on_oom_and_preserves_order(self) -> None:
        items = list(range(10))
        seen_sizes: list[int] = []
        oom_callbacks = 0

        def on_oom() -> None:
            nonlocal oom_callbacks
            oom_callbacks += 1

        def fn(chunk: list[int]) -> list[int]:
            seen_sizes.append(len(chunk))
            if len(chunk) > 2:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            return [x * 10 for x in chunk]

        chunks = run_with_oom_retry(fn, items, batch_size=8, on_oom=on_oom)
        flattened = [val for part in chunks for val in part]

        self.assertEqual(flattened, [x * 10 for x in items])
        # 8 -> OOM -> 4 -> OOM -> 2 (5 chunks of 2)
        self.assertEqual(seen_sizes, [8, 4, 2, 2, 2, 2, 2])
        self.assertEqual(oom_callbacks, 2)

    def test_catches_torch_oom_and_backend_oom_messages(self) -> None:
        oom_errors: list[BaseException] = [
            RuntimeError("MPS backend out of memory (MPS allocated: 12.0 GB)"),
            RuntimeError("XPU out of memory. Tried to allocate 512.00 MiB"),
            RuntimeError("UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"),
            RuntimeError(
                "DefaultCPUAllocator: not enough memory: you tried to allocate 64GB"
            ),
            RuntimeError("DefaultCPUAllocator: can't allocate memory"),
        ]
        if hasattr(torch, "OutOfMemoryError"):
            # Must catch torch.OutOfMemoryError even with an empty message.
            oom_errors.append(torch.OutOfMemoryError())

        for err in oom_errors:
            with self.subTest(error=repr(err)):
                oom_count = 0

                def on_oom() -> None:
                    nonlocal oom_count
                    oom_count += 1

                def fn(chunk: list[int], exc: BaseException = err) -> list[int]:
                    if len(chunk) > 1:
                        raise exc
                    return chunk

                out = run_with_oom_retry(fn, [1, 2, 3], batch_size=4, on_oom=on_oom)
                self.assertEqual([x for part in out for x in part], [1, 2, 3])
                self.assertGreaterEqual(oom_count, 1)

    def test_reraises_at_batch_size_one_and_on_non_oom_errors(self) -> None:
        oom_callbacks = 0

        def on_oom() -> None:
            nonlocal oom_callbacks
            oom_callbacks += 1

        def always_oom(_chunk: list[int]) -> list[int]:
            raise RuntimeError("CUDA out of memory")

        with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
            run_with_oom_retry(always_oom, [1, 2], batch_size=1, on_oom=on_oom)
        self.assertEqual(oom_callbacks, 0)

        # Ragged 1-item tail OOM must not wastefully retry the same 1-item chunk.
        tail_attempts = 0

        def fail_on_tail(chunk: list[int]) -> list[int]:
            nonlocal tail_attempts
            if chunk == [4]:
                tail_attempts += 1
                raise RuntimeError("CUDA out of memory")
            return chunk

        with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
            run_with_oom_retry(
                fail_on_tail, [0, 1, 2, 3, 4], batch_size=4, on_oom=on_oom
            )
        self.assertEqual(tail_attempts, 1)
        self.assertEqual(oom_callbacks, 0)

        # Non-OOM RuntimeError must re-raise immediately without calling on_oom.
        def non_oom(_chunk: list[int]) -> list[int]:
            raise RuntimeError("mat1 and mat2 shapes cannot be multiplied")

        with self.assertRaisesRegex(RuntimeError, "shapes cannot be multiplied"):
            run_with_oom_retry(non_oom, [1, 2, 3, 4], batch_size=4, on_oom=on_oom)
        self.assertEqual(oom_callbacks, 0)

    def test_empty_items_and_invalid_batch_size(self) -> None:
        self.assertEqual(run_with_oom_retry(lambda c: c, [], batch_size=4), [])
        with self.assertRaises(ValueError):
            run_with_oom_retry(lambda c: c, [1, 2], batch_size=0)


if __name__ == "__main__":
    unittest.main()
