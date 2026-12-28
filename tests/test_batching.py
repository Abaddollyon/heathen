# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Heathen contributors

"""Tests for prompt batching, length-sorted planning, padding waste accounting, and OOM retry."""

from __future__ import annotations

import unittest
from typing import Any, cast
from unittest.mock import patch

import torch
from torch import Tensor, nn
from transformers import BatchEncoding, LlamaConfig, LlamaForCausalLM

from heathen.batching import (
    BatchPlan,
    padding_waste_ratio,
    plan_batches,
    run_with_oom_retry,
    scatter_results,
)
from heathen.config import InitOnlySettings
from heathen.model import Model, ModuleIO, _merge_module_io_batches
from heathen.utils import Prompt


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


class _CountingTokenizer:
    """Left-padding integer-token tokenizer that counts template and encode calls."""

    pad_token_id = 0
    eos_token_id = None

    def __init__(self) -> None:
        self.template_calls = 0
        self.tokenize_calls = 0

    def apply_chat_template(self, chats: list[Any], **_: Any) -> list[str]:
        self.template_calls += 1
        return [chat[-1]["content"] for chat in chats]

    def __call__(self, texts: list[str], **_: Any) -> BatchEncoding:
        self.tokenize_calls += 1
        rows = [[int(token) for token in text.split()] for text in texts]
        width = max(len(row) for row in rows)
        return BatchEncoding(
            {
                "input_ids": torch.tensor(
                    [[0] * (width - len(row)) + row for row in rows],
                    dtype=torch.long,
                ),
                "attention_mask": torch.tensor(
                    [[0] * (width - len(row)) + [1] * len(row) for row in rows],
                    dtype=torch.long,
                ),
            }
        )


class _Flattened2DSharedMLP(nn.Module):
    """MLP whose shared_expert.down_proj runs on flattened 2D (B * S, I) tensors."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.shared_expert = nn.Module()
        self.shared_expert.down_proj = nn.Linear(
            intermediate_size, hidden_size, bias=False
        )

    def forward(self, x: Tensor) -> Tensor:
        batch_size, seq_len, _ = x.shape
        hidden = torch.nn.functional.silu(self.up_proj(x))
        flat = hidden.reshape(batch_size * seq_len, -1)
        down_proj = cast(nn.Linear, self.shared_expert.down_proj)
        return down_proj(flat).reshape(batch_size, seq_len, -1)


class _ExpertProj(nn.Module):
    def __init__(self, intermediate_size: int, hidden_size: int) -> None:
        super().__init__()
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)


class _HeterogeneousMoEMLP(nn.Module):
    """MoE MLP exercising 3D, sparse batch-conditional, and packed 2D routed experts."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        short_seq_threshold: int = 4,
    ) -> None:
        super().__init__()
        self.short_seq_threshold = short_seq_threshold
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.experts = nn.ModuleList(
            [_ExpertProj(intermediate_size, hidden_size) for _ in range(4)]
        )

    def forward(self, x: Tensor) -> Tensor:
        batch_size, seq_len, _ = x.shape
        hidden = torch.nn.functional.silu(self.up_proj(x))
        expert0 = cast(_ExpertProj, self.experts[0])
        out = expert0.down_proj(hidden)

        # Expert 1 fires only on short-sequence batches; Expert 2 only on long batches.
        if seq_len <= self.short_seq_threshold:
            expert1 = cast(_ExpertProj, self.experts[1])
            out = out + 0.5 * expert1.down_proj(hidden)
        else:
            expert2 = cast(_ExpertProj, self.experts[2])
            out = out + 0.5 * expert2.down_proj(hidden)

        # Expert 3 receives packed 2D routed rows (row count != B * S), which must be ignored.
        flat = hidden.reshape(batch_size * seq_len, -1)
        if flat.shape[0] > 1:
            expert3 = cast(_ExpertProj, self.experts[3])
            routed = expert3.down_proj(flat[:-1])
            out = out.clone()
            out.reshape(batch_size * seq_len, -1)[:-1] += 0.05 * routed
        return out


def _make_tiny_model(
    *,
    batch_size: int = 3,
    num_layers: int = 2,
    hidden_size: int = 16,
    intermediate_size: int = 24,
    seed: int = 11,
    offload_outputs_to_cpu: bool = False,
) -> tuple[Model, _CountingTokenizer]:
    torch.manual_seed(seed)
    tokenizer = _CountingTokenizer()
    model = Model.__new__(Model)
    model.settings = InitOnlySettings(
        model="tiny-batching-test",
        seed=seed,
        batch_size=batch_size,
        offload_outputs_to_cpu=offload_outputs_to_cpu,
    )
    model.needs_reload = False
    model.supports_system_role = True
    model.tokenizer = cast(Any, tokenizer)
    model.processor = None
    model._row_scales = {}
    model._original_row_norms = {}
    model._row_scale_handles = {}
    model.model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            initializer_range=0.2,
            bos_token_id=None,
            eos_token_id=None,
            pad_token_id=0,
        )
    ).eval()
    model.model.config.name_or_path = "tiny-batching-test"
    return model, tokenizer


def _make_prompts(lengths: list[int], seed: int = 19) -> list[Prompt]:
    gen = torch.Generator().manual_seed(seed)
    prompts: list[Prompt] = []
    for length in lengths:
        toks = torch.randint(1, 60, (length,), generator=gen).tolist()
        prompts.append(Prompt(system="", user=" ".join(str(t) for t in toks)))
    return prompts


def _target_module_hook_count(model: Model) -> int:
    return sum(
        len(mod._forward_hooks) + len(mod._forward_pre_hooks)
        for layer_idx in range(len(model.get_layers()))
        for mods in model.get_layer_modules(layer_idx).values()
        for mod in mods
    )


def _assert_module_io_equal(
    test_case: unittest.TestCase,
    actual: ModuleIO,
    expected: ModuleIO,
) -> None:
    test_case.assertEqual(len(actual), len(expected))
    for layer_idx, (act_layer, exp_layer) in enumerate(
        zip(actual, expected, strict=True)
    ):
        test_case.assertEqual(
            act_layer.keys(), exp_layer.keys(), f"layer {layer_idx} components"
        )
        for comp, exp_map in exp_layer.items():
            act_map = act_layer[comp]
            test_case.assertEqual(
                act_map.keys(),
                exp_map.keys(),
                f"layer {layer_idx} component {comp} module indices",
            )
            for mod_idx, (exp_in, exp_out) in exp_map.items():
                act_in, act_out = act_map[mod_idx]
                test_case.assertTrue(
                    torch.equal(act_in, exp_in),
                    f"input mismatch at layer {layer_idx} {comp}[{mod_idx}]",
                )
                test_case.assertTrue(
                    torch.equal(act_out, exp_out),
                    f"output mismatch at layer {layer_idx} {comp}[{mod_idx}]",
                )


class ModelModuleIOAndFusedHarvestTests(unittest.TestCase):
    def test_merge_module_io_batches_helper_handles_empty_and_heterogeneous_moe(
        self,
    ) -> None:
        self.assertEqual(_merge_module_io_batches(3, []), [{}, {}, {}])

        x0 = torch.tensor([[1.0, 2.0]])
        y0 = torch.tensor([[3.0, 4.0]])
        x1 = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
        y1 = torch.tensor([[9.0, 10.0], [11.0, 12.0]])
        x2 = torch.tensor([[13.0, 14.0]])
        y2 = torch.tensor([[15.0, 16.0]])

        batch0: ModuleIO = [
            {"attn.o_proj": {0: (x0, y0)}, "mlp.down_proj": {0: (x0, y0)}},
            {},
        ]
        batch1: ModuleIO = [
            {"attn.o_proj": {0: (x1, y1)}, "mlp.down_proj": {2: (x2, y2)}},
            {"mlp.down_proj": {}},
        ]
        merged = _merge_module_io_batches(2, [batch0, batch1])

        self.assertEqual(len(merged), 2)
        self.assertTrue(
            torch.equal(merged[0]["attn.o_proj"][0][0], torch.cat([x0, x1], dim=0))
        )
        self.assertTrue(
            torch.equal(merged[0]["attn.o_proj"][0][1], torch.cat([y0, y1], dim=0))
        )
        self.assertEqual(set(merged[0]["mlp.down_proj"].keys()), {0, 2})
        self.assertTrue(torch.equal(merged[0]["mlp.down_proj"][0][0], x0))
        self.assertTrue(torch.equal(merged[0]["mlp.down_proj"][2][1], y2))
        self.assertEqual(merged[1], {"mlp.down_proj": {}})

    def test_get_module_io_tokenizes_once_per_batch_and_handles_empty_prompts(
        self,
    ) -> None:
        model, tokenizer = _make_tiny_model(batch_size=3, num_layers=2)
        prompts = _make_prompts([3, 5, 4])

        with patch.object(
            model.model, "generate", wraps=model.model.generate
        ) as gen_spy:
            self.assertEqual(model.get_module_io([]), [{}, {}])
            self.assertEqual(model.get_module_io_batched([]), [{}, {}])
            self.assertEqual(gen_spy.call_count, 0)
            self.assertEqual(tokenizer.template_calls, 0)
            self.assertEqual(tokenizer.tokenize_calls, 0)

            io = model.get_module_io(prompts)

        self.assertEqual(gen_spy.call_count, 1)
        self.assertEqual(tokenizer.template_calls, 1)
        self.assertEqual(tokenizer.tokenize_calls, 1)
        self.assertEqual(_target_module_hook_count(model), 0)
        self.assertEqual(len(io), 2)
        for layer_idx in range(2):
            self.assertEqual(tuple(io[layer_idx]["attn.o_proj"][0][0].shape), (3, 16))
            self.assertEqual(tuple(io[layer_idx]["mlp.down_proj"][0][0].shape), (3, 24))

    def test_get_module_io_batched_recovers_from_cuda_oom(self) -> None:
        prompts = _make_prompts([4, 3, 5, 4, 6, 3, 5, 4], seed=31)
        ref_model, _ = _make_tiny_model(batch_size=2, num_layers=2, seed=17)
        expected_io = ref_model.get_module_io_batched(prompts)

        model, _ = _make_tiny_model(batch_size=8, num_layers=2, seed=17)
        seen_batch_sizes: list[int] = []
        orig_generate = cast(Any, model.model.generate)

        def oom_above_two(*args: Any, **kwargs: Any) -> Any:
            batch_n = int(cast(Tensor, kwargs["input_ids"]).shape[0])
            seen_batch_sizes.append(batch_n)
            if batch_n > 2:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            return orig_generate(*args, **kwargs)

        with (
            patch.object(model.model, "generate", side_effect=oom_above_two),
            patch("heathen.model.empty_cache") as empty_cache_mock,
        ):
            recovered_io = model.get_module_io_batched(prompts)

        # 8 -> OOM -> 4 -> OOM -> 2, 2, 2, 2
        self.assertEqual(seen_batch_sizes, [8, 4, 2, 2, 2, 2])
        self.assertEqual(empty_cache_mock.call_count, 2)
        self.assertEqual(_target_module_hook_count(model), 0)
        _assert_module_io_equal(self, recovered_io, expected_io)

    def test_get_residuals_and_module_io_batched_single_pass_and_exact_parity(
        self,
    ) -> None:
        prompts = _make_prompts([3, 6, 4, 7, 3, 5, 4], seed=41)
        for quantile in (1.0, 0.9):
            for offload in (False, True):
                with self.subTest(quantile=quantile, offload=offload):
                    model, tokenizer = _make_tiny_model(
                        batch_size=3,
                        num_layers=2,
                        seed=23,
                        offload_outputs_to_cpu=offload,
                    )
                    with (
                        patch.object(
                            model.model, "generate", wraps=model.model.generate
                        ) as gen_spy,
                        patch.object(
                            model.model, "forward", wraps=model.model.forward
                        ) as fwd_spy,
                    ):
                        ref_residuals = model.get_residuals_batched(
                            prompts, winsorization_quantile=quantile
                        )
                        ref_io = model.get_module_io_batched(prompts)
                        separate_gen_calls = gen_spy.call_count
                        separate_fwd_calls = fwd_spy.call_count
                        separate_tok_calls = tokenizer.tokenize_calls

                        gen_spy.reset_mock()
                        fwd_spy.reset_mock()
                        tokenizer.template_calls = 0
                        tokenizer.tokenize_calls = 0

                        fused_residuals, fused_io = (
                            model.get_residuals_and_module_io_batched(
                                prompts, winsorization_quantile=quantile
                            )
                        )
                        fused_gen_calls = gen_spy.call_count
                        fused_fwd_calls = fwd_spy.call_count
                        fused_tok_calls = tokenizer.tokenize_calls

                    # 7 prompts at batch_size=3 -> 3 batches fused vs 6 batches separate.
                    self.assertEqual(separate_gen_calls, 6)
                    self.assertEqual(separate_fwd_calls, 6)
                    self.assertEqual(separate_tok_calls, 6)
                    self.assertEqual(fused_gen_calls, 3)
                    self.assertEqual(fused_fwd_calls, 3)
                    self.assertEqual(fused_tok_calls, 3)
                    self.assertEqual(tokenizer.template_calls, 3)
                    self.assertEqual(_target_module_hook_count(model), 0)

                    self.assertTrue(torch.equal(fused_residuals, ref_residuals))
                    _assert_module_io_equal(self, fused_io, ref_io)

        # Verify winsorization_quantile=0.9 actually clamps extremes compared to 1.0.
        model, _ = _make_tiny_model(batch_size=3, num_layers=2, seed=23)
        raw_res, _ = model.get_residuals_and_module_io_batched(
            prompts, winsorization_quantile=1.0
        )
        win_res, _ = model.get_residuals_and_module_io_batched(
            prompts, winsorization_quantile=0.9
        )
        self.assertLess(win_res.abs().max().item(), raw_res.abs().max().item())

    def test_get_residuals_and_module_io_batched_2d_shared_and_heterogeneous_moe(
        self,
    ) -> None:
        model, tokenizer = _make_tiny_model(
            batch_size=3,
            num_layers=2,
            hidden_size=16,
            intermediate_size=24,
            seed=53,
        )
        layers = model.get_layers()
        torch.manual_seed(59)
        cast(Any, layers[0]).mlp = _Flattened2DSharedMLP(16, 24).eval()
        cast(Any, layers[1]).mlp = _HeterogeneousMoEMLP(
            16, 24, short_seq_threshold=4
        ).eval()

        # Batch 0 has max length 4 (fires expert 1 only); Batch 1 has max length 7 (fires expert 2 only).
        prompts = _make_prompts([3, 4, 3, 6, 7, 6], seed=61)

        with patch.object(
            model.model, "generate", wraps=model.model.generate
        ) as gen_spy:
            ref_res = model.get_residuals_batched(prompts, winsorization_quantile=0.9)
            ref_io = model.get_module_io_batched(prompts)
            self.assertEqual(gen_spy.call_count, 4)

            gen_spy.reset_mock()
            tokenizer.tokenize_calls = 0
            fused_res, fused_io = model.get_residuals_and_module_io_batched(
                prompts, winsorization_quantile=0.9
            )
            self.assertEqual(gen_spy.call_count, 2)
            self.assertEqual(tokenizer.tokenize_calls, 2)

        self.assertEqual(_target_module_hook_count(model), 0)
        self.assertTrue(torch.equal(fused_res, ref_res))
        _assert_module_io_equal(self, fused_io, ref_io)

        # Layer 0: 2D flattened shared expert unpacked across all 6 prompts.
        self.assertEqual(
            tuple(fused_io[0]["mlp.down_proj"][0][0].shape),
            (6, 24),
        )
        self.assertEqual(
            tuple(fused_io[0]["mlp.down_proj"][0][1].shape),
            (6, 16),
        )

        # Layer 1: expert 0 always fires (6), expert 1 batch 0 only (3), expert 2 batch 1 only (3),
        # expert 3 (packed 2D routed rows != B * S) is skipped.
        self.assertEqual(set(fused_io[1]["mlp.down_proj"].keys()), {0, 1, 2})
        self.assertEqual(tuple(fused_io[1]["mlp.down_proj"][0][0].shape), (6, 24))
        self.assertEqual(tuple(fused_io[1]["mlp.down_proj"][1][0].shape), (3, 24))
        self.assertEqual(tuple(fused_io[1]["mlp.down_proj"][2][0].shape), (3, 24))

    def test_get_residuals_and_module_io_batched_oom_recovery_and_exception_cleanup(
        self,
    ) -> None:
        prompts = _make_prompts([4, 3, 5, 4, 6, 3, 5, 4], seed=71)
        ref_model, _ = _make_tiny_model(batch_size=2, num_layers=2, seed=73)
        ref_res, ref_io = ref_model.get_residuals_and_module_io_batched(
            prompts, winsorization_quantile=0.9
        )

        # Part A: simulated OOM inside layer 1 forward (after layer 0 hooks already fired).
        oom_model, _ = _make_tiny_model(batch_size=8, num_layers=2, seed=73)
        seen_batch_sizes: list[int] = []

        def oom_in_layer1(
            _mod: nn.Module,
            inputs: tuple[Tensor, ...],
            _output: Tensor,
        ) -> None:
            batch_n = int(inputs[0].shape[0])
            seen_batch_sizes.append(batch_n)
            if batch_n > 2:
                raise RuntimeError("CUDA out of memory. Tried to allocate 1.50 GiB")

        layer1_down = cast(Any, oom_model.get_layers()[1]).mlp.down_proj
        oom_handle = layer1_down.register_forward_hook(oom_in_layer1)
        try:
            with patch("heathen.model.empty_cache") as empty_cache_mock:
                got_res, got_io = oom_model.get_residuals_and_module_io_batched(
                    prompts, winsorization_quantile=0.9
                )
        finally:
            oom_handle.remove()

        self.assertEqual(seen_batch_sizes, [8, 4, 2, 2, 2, 2])
        self.assertEqual(empty_cache_mock.call_count, 2)
        self.assertEqual(_target_module_hook_count(oom_model), 0)
        self.assertTrue(torch.equal(got_res, ref_res))
        _assert_module_io_equal(self, got_io, ref_io)

        # Part B: non-OOM exception propagates immediately and cleans up all hooks.
        err_model, _ = _make_tiny_model(batch_size=4, num_layers=2, seed=73)

        def explode(
            _mod: nn.Module,
            _inputs: tuple[Tensor, ...],
            _output: Tensor,
        ) -> None:
            raise RuntimeError("synthetic forward explosion")

        err_target = cast(Any, err_model.get_layers()[1]).mlp.down_proj
        err_handle = err_target.register_forward_hook(explode)
        try:
            with self.assertRaisesRegex(RuntimeError, "synthetic forward explosion"):
                err_model.get_residuals_and_module_io_batched(prompts[:4])
            # Only the test's own err_handle should remain on err_model's target modules.
            self.assertEqual(_target_module_hook_count(err_model), 1)

            with self.assertRaisesRegex(RuntimeError, "synthetic forward explosion"):
                err_model.get_module_io_batched(prompts[:4])
            self.assertEqual(_target_module_hook_count(err_model), 1)
        finally:
            err_handle.remove()

        self.assertEqual(_target_module_hook_count(err_model), 0)

    def test_empty_prompts_and_subclass_override_safety(self) -> None:
        # M5 regression: explicit ValueError on empty prompts for fused harvest methods.
        model, _ = _make_tiny_model(batch_size=3, num_layers=2, seed=81)
        with self.assertRaisesRegex(ValueError, "prompts must not be empty"):
            model.get_residuals_and_module_io([])
        with self.assertRaisesRegex(ValueError, "prompts must not be empty"):
            model.get_residuals_and_module_io_batched([])

        # M2 regression: subclass overriding generate / get_module_io_batched is honored.
        prompts = _make_prompts([3, 4], seed=82)
        gen_calls: list[int] = []

        class _GenSubclass(Model):
            def generate(self, prompts: list[Prompt], **kwargs: Any) -> Any:
                gen_calls.append(len(prompts))
                return super().generate(prompts, **kwargs)

        sub_model, _ = _make_tiny_model(batch_size=2, num_layers=2, seed=81)
        sub_model.__class__ = _GenSubclass
        sub_model.get_module_io(prompts)
        sub_model.get_residuals_and_module_io(prompts)
        self.assertEqual(gen_calls, [2, 2])

        io_override_calls: list[int] = []
        orig_io_batched = model.get_module_io_batched

        def custom_io_batched(ps: list[Prompt]) -> Any:
            io_override_calls.append(len(ps))
            return orig_io_batched(ps)

        with patch.object(
            model, "get_module_io_batched", side_effect=custom_io_batched
        ):
            res, io_out = model.get_residuals_and_module_io_batched(prompts)
        self.assertEqual(io_override_calls, [2])
        self.assertEqual(res.shape[0], 2)
        self.assertEqual(len(io_out), 2)


if __name__ == "__main__":
    unittest.main()
