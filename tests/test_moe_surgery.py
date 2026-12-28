# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Offline CPU checks of fused MoE surgery on tiny Transformers models."""

from __future__ import annotations

import re
import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import FunctionType
from typing import Any, cast
from unittest.mock import patch

import torch
from peft import get_peft_model
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from transformers import (
    GptOssConfig,
    GptOssForCausalLM,
    Llama4ForCausalLM,
    Llama4TextConfig,
    LlamaConfig,
    LlamaForCausalLM,
    MixtralConfig,
    MixtralForCausalLM,
    PreTrainedModel,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)

from heathen.arch import (
    apply_expert_delta,
    build_peft_lora_config,
    discover_architecture,
    extract_expert_weight,
)
from heathen.contracts import ResidualTarget
from heathen.modifiers.leace import compute_leace_factors
from heathen.moe_surgery import (
    ExpertActivationStats,
    ExpertDelta,
    FusedMoEAdapter,
    FusedMoEHookManager,
    FusedMoETarget,
    _broadcast_moe_gate,
    apply_fused_moe_adapter_to_expert,
    apply_fused_moe_adapter_to_tensor,
    capture_fused_moe_inputs,
    discover_fused_moe_targets,
    solve_fused_moe_leace,
    solve_fused_moe_subspace,
)

HIDDEN, WIDTH, EXPERTS, LAYERS = 16, 24, 5, 2
# The router fixture can never select this expert.
COLD = 3
GOOD_TOKENS = torch.arange(1, 49).reshape(4, 12)
BAD_TOKENS = torch.arange(49, 97).reshape(4, 12)

COMMON: dict[str, Any] = {
    "vocab_size": 100,
    "hidden_size": HIDDEN,
    "num_hidden_layers": LAYERS,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "num_experts_per_tok": 2,
}


# FunctionType, unlike Callable, has a __name__ for the subtests.
Factory = FunctionType


def _qwen() -> PreTrainedModel:
    return Qwen3MoeForCausalLM(
        Qwen3MoeConfig(
            **COMMON,
            intermediate_size=32,
            moe_intermediate_size=WIDTH,
            num_experts=EXPERTS,
        )
    )


def _mixtral() -> PreTrainedModel:
    return MixtralForCausalLM(
        MixtralConfig(**COMMON, intermediate_size=WIDTH, num_local_experts=EXPERTS)
    )


def _gpt_oss() -> PreTrainedModel:
    return GptOssForCausalLM(
        GptOssConfig(
            **COMMON, intermediate_size=WIDTH, head_dim=8, num_local_experts=EXPERTS
        )
    )


def _llama4() -> PreTrainedModel:
    return Llama4ForCausalLM(
        Llama4TextConfig(
            **COMMON,
            intermediate_size=WIDTH,
            intermediate_size_mlp=32,
            head_dim=8,
            num_local_experts=EXPERTS,
            moe_layers=list(range(LAYERS)),
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
    )


# Factory -> (is_transposed, module path in a layer, router name)
MODELS: dict[Factory, tuple[bool, str, str]] = {
    _qwen: (False, "mlp", "gate"),
    _mixtral: (False, "mlp", "gate"),
    _gpt_oss: (True, "mlp", "router"),
    _llama4: (True, "feed_forward", "router"),
}


@torch.no_grad()
def _build(
    factory: Factory, dtype: torch.dtype = torch.float32
) -> tuple[PreTrainedModel, list[FusedMoETarget]]:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5)
        model = factory().eval()
        for name, param in model.named_parameters():
            # Tolerances would be meaningless with the tiny default initialization.
            if ".experts." in name:
                param.normal_(std=0.5)
            elif "embed_tokens" in name:
                param.normal_()
        targets = discover_fused_moe_targets(model)
        for target in targets:
            assert target.router_module_name is not None
            router = model.get_submodule(target.router_module_name)
            a, c = torch.randn(2, HIDDEN)
            # Whichever of the logits a and c is larger fills both top-2 slots,
            # so their mean is never selected.
            weight = torch.stack((a, a, c, (a + c) / 2, c))
            cast(Tensor, router.weight).copy_(weight)
            if isinstance(bias := getattr(router, "bias", None), Tensor):
                bias.zero_()
    if dtype == torch.float64:
        # The default grouped kernel doesn't support FP64.
        model.config._experts_implementation = "eager"
    return model.to(dtype), targets


def _snapshot(model: nn.Module) -> dict[str, Tensor]:
    return {name: tensor.clone() for name, tensor in model.state_dict().items()}


def _logits(model: nn.Module, tokens: Tensor = BAD_TOKENS) -> Tensor:
    with torch.no_grad():
        return model(tokens).logits


def _param(model: nn.Module, target: FusedMoETarget) -> Tensor:
    return model.get_parameter(target.key)


Stats = dict[str, ExpertActivationStats]


def _calibrate(
    model: PreTrainedModel, targets: list[FusedMoETarget]
) -> tuple[Stats, Stats]:
    good, bad = (
        capture_fused_moe_inputs(model, targets, lambda: _logits(model, tokens))
        for tokens in (GOOD_TOKENS, BAD_TOKENS)
    )
    return good, bad


def _leace_adapters(
    model: PreTrainedModel,
    targets: list[FusedMoETarget],
    rank: int = 3,
    **kwargs: Any,
) -> tuple[dict[str, FusedMoEAdapter], Stats, Stats]:
    good, bad = _calibrate(model, targets)
    adapters = {
        target.key: solve_fused_moe_leace(
            _param(model, target),
            good_stats=good[target.key],
            bad_stats=bad[target.key],
            target=target,
            rank=rank,
            **kwargs,
        )
        for target in targets
    }
    return adapters, good, bad


def _tensor_target(transposed: bool, d_out: int = 6, d_in: int = 9) -> FusedMoETarget:
    residual = ResidualTarget(
        0,
        "mlp.down_proj",
        "experts",
        "down_proj",
        "fused_expert_param",
        d_out,
        d_in,
        num_experts=4,
        is_transposed=transposed,
    )
    return FusedMoETarget(
        residual, "experts", "down_proj", 0, 4, d_in, d_out, transposed
    )


class MoESurgeryTestCase(unittest.TestCase):
    def assert_same_state(self, model: nn.Module, expected: dict[str, Tensor]) -> None:
        state = model.state_dict()
        self.assertEqual(state.keys(), expected.keys())
        for name, tensor in expected.items():
            self.assertTrue(torch.equal(state[name], tensor), name)

    def assert_no_hooks(self, model: nn.Module, targets: list[FusedMoETarget]) -> None:
        for target in targets:
            module = model.get_submodule(target.module_name)
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)


class DiscoveryAndCaptureTests(MoESurgeryTestCase):
    def test_discovers_every_fused_parameter(self) -> None:
        for factory, (transposed, path, router) in MODELS.items():
            with self.subTest(model=factory.__name__):
                model, targets = _build(factory)
                self.assertEqual(len(targets), LAYERS)
                for index, target in enumerate(targets):
                    parent = f"model.layers.{index}.{path}"
                    self.assertEqual(target.key, f"{parent}.experts.down_proj")
                    self.assertEqual(target.layer_index, index)
                    self.assertIs(target.is_transposed, transposed)
                    self.assertEqual(
                        (target.num_experts, target.in_features, target.out_features),
                        (EXPERTS, WIDTH, HIDDEN),
                    )
                    self.assertEqual(target.router_module_name, f"{parent}.{router}")
                    self.assertEqual(_param(model, target).shape, target.storage_shape)

    def test_dense_model_has_no_targets(self) -> None:
        config = LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=1,
            num_attention_heads=2,
        )
        self.assertEqual(discover_fused_moe_targets(LlamaForCausalLM(config)), [])

    def test_counts_match_the_router_and_cold_experts_are_inactive(self) -> None:
        for factory in MODELS:
            with self.subTest(model=factory.__name__):
                model, targets = _build(factory)
                counts: dict[str, Tensor] = {}
                handles = []
                for target in targets:
                    assert target.router_module_name is not None

                    def hook(
                        _module: nn.Module, _args: Any, output: Any, key=target.key
                    ) -> None:
                        if factory is _llama4:
                            counts[key] = (output[0] > 0).sum(dim=0)
                        else:
                            counts[key] = output[2].flatten().bincount(minlength=5)

                    router = model.get_submodule(target.router_module_name)
                    handles.append(router.register_forward_hook(hook))
                stats, _ = _calibrate(model, targets)
                # The hooks saw the bad prompts last, so repeat the good ones.
                _logits(model, GOOD_TOKENS)
                for handle in handles:
                    handle.remove()

                for target in targets:
                    result = stats[target.key]
                    self.assertTrue(
                        torch.equal(result.token_counts, counts[target.key])
                    )
                    self.assertEqual(result.token_counts.sum(), 2 * 48)
                    self.assertEqual(result.active_experts, [0, 1, 2, 4])
                    self.assertEqual(result.cold_experts, [COLD])
                    self.assertNotIn(COLD, result.inputs)
                    self.assertEqual(result.expert_inputs(COLD).shape, (0, WIDTH))
                    for expert in result.active_experts:
                        inputs = result.expert_inputs(expert)
                        self.assertEqual(
                            inputs.shape, (int(result.token_counts[expert]), WIDTH)
                        )
                        self.assertTrue(torch.isfinite(inputs).all())
                self.assert_no_hooks(model, targets)

    def test_token_limit_samples_all_forward_passes(self) -> None:
        model, targets = _build(_qwen)
        full, _ = _calibrate(model, targets)

        def forward() -> None:
            for row in GOOD_TOKENS:
                _logits(model, row[None])

        limited = capture_fused_moe_inputs(
            model, targets, forward, max_tokens_per_expert=6
        )
        for key, stats in limited.items():
            self.assertTrue(torch.equal(stats.token_counts, full[key].token_counts))
            for expert, inputs in stats.inputs.items():
                everything = full[key].inputs[expert]
                self.assertEqual(len(inputs), min(6, len(everything)))
                # Every kept row is one of the observed rows, and not just the first.
                distance = torch.cdist(
                    inputs, everything, compute_mode="donot_use_mm_for_euclid_dist"
                ).min(dim=1)
                self.assertLess(distance.values.max(), 1e-3)
                self.assertGreater(distance.indices.max(), 6)

    def test_hidden_states_can_be_two_or_three_dimensional(self) -> None:
        class Experts(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gate_up_proj = nn.Parameter(torch.randn(4, 18, 6))
                self.down_proj = nn.Parameter(torch.randn(4, 6, 9))
                self.act_fn = nn.SiLU()

            def forward(
                self, hidden_states: Tensor, top_k_index: Tensor, top_k_weights: Tensor
            ) -> Tensor:
                return hidden_states

        model = cast(Any, nn.Module())
        model.experts = Experts()
        target = _tensor_target(False)
        hidden, index = torch.randn(2, 5, 6), torch.randint(0, 3, (2, 5, 2))
        weights = torch.rand(2, 5, 2)
        results = [
            capture_fused_moe_inputs(
                model,
                [target],
                lambda: model.experts(
                    *args[:1], top_k_weights=args[2], top_k_index=args[1]
                ),
            )[target.key]
            for args in (
                (hidden, index, weights),
                (hidden.flatten(0, 1), index.flatten(0, 1), weights.flatten(0, 1)),
            )
        ]
        self.assertEqual(results[0].cold_experts, [3])
        self.assertTrue(torch.equal(results[0].token_counts, results[1].token_counts))
        for expert, inputs in results[0].inputs.items():
            self.assertTrue(torch.equal(inputs, results[1].inputs[expert]))

    def test_hooks_are_removed_after_errors(self) -> None:
        model, targets = _build(_gpt_oss)

        def fail() -> None:
            _logits(model)
            raise RuntimeError("stop")

        with self.assertRaisesRegex(RuntimeError, "stop"):
            capture_fused_moe_inputs(model, targets, fail)
        self.assert_no_hooks(model, targets)
        with self.assertRaisesRegex(ValueError, "positive"):
            capture_fused_moe_inputs(model, targets, fail, max_tokens_per_expert=0)

    def test_route_1d_and_squeezed_top1_and_varargs_wrappers(self) -> None:
        class BaseExperts(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gate_up_proj = nn.Parameter(torch.randn(4, 18, 6))
                self.down_proj = nn.Parameter(torch.randn(4, 6, 9))
                self.act_fn = nn.SiLU()

            def forward(
                self, hidden_states: Tensor, top_k_index: Tensor, top_k_weights: Tensor
            ) -> Tensor:
                return hidden_states

        class VarargsExperts(BaseExperts):
            def forward(self, *args: Any, **kwargs: Any) -> Tensor:
                return args[0] if args else kwargs["hidden_states"]

        class OptionalRoutingExperts(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gate_up_proj = nn.Parameter(torch.randn(4, 18, 6))
                self.down_proj = nn.Parameter(torch.randn(4, 6, 9))
                self.act_fn = nn.SiLU()

            def forward(
                self,
                hidden_states: Tensor,
                router_indices: Tensor | None = None,
                routing_weights: Tensor | None = None,
            ) -> Tensor:
                return hidden_states

        target = _tensor_target(False)
        torch.manual_seed(11)
        hidden_3d = torch.randn(2, 5, 6)
        hidden_2d = hidden_3d.flatten(0, 1)
        index_top1_3d = torch.tensor(
            [[[0], [1], [2], [0], [1]], [[2], [0], [1], [2], [0]]]
        )
        weights_top1_3d = torch.rand(2, 5, 1)

        base_model = cast(Any, nn.Module())
        base_model.experts = BaseExperts()
        ref = capture_fused_moe_inputs(
            base_model,
            [target],
            lambda: base_model.experts(hidden_3d, index_top1_3d, weights_top1_3d),
        )[target.key]

        # 1D (N,) and squeezed (B, S) top-1 routing must match (B, S, 1) exactly.
        for h, idx, w in (
            (hidden_2d, index_top1_3d.reshape(-1), weights_top1_3d.reshape(-1)),
            (hidden_3d, index_top1_3d.reshape(-1), weights_top1_3d.reshape(-1)),
            (hidden_3d, index_top1_3d.squeeze(-1), weights_top1_3d.squeeze(-1)),
        ):
            got = capture_fused_moe_inputs(
                base_model,
                [target],
                lambda h=h, idx=idx, w=w: base_model.experts(h, idx, w),
            )[target.key]
            self.assertEqual(got.cold_experts, [3])
            self.assertTrue(torch.equal(got.token_counts, ref.token_counts))
            for expert, inputs in ref.inputs.items():
                self.assertTrue(torch.equal(got.inputs[expert], inputs))

        # Mismatched routing shapes must raise ValueError cleanly.
        for bad_idx, bad_w in (
            (torch.zeros(5, 2, dtype=torch.long), torch.ones(5, 2)),
            (torch.zeros(8, dtype=torch.long), torch.ones(8)),
            (index_top1_3d, torch.ones(2, 5, 2)),
        ):
            with self.assertRaisesRegex(ValueError, "doesn't match"):
                capture_fused_moe_inputs(
                    base_model,
                    [target],
                    lambda idx=bad_idx, w=bad_w: base_model.experts(hidden_3d, idx, w),
                )

        # Optional routing args omitted (None) must NOT be misclassified as Llama 4.
        opt_model = cast(Any, nn.Module())
        opt_model.experts = OptionalRoutingExperts()
        with self.assertRaisesRegex(ValueError, "routing indices and weights"):
            capture_fused_moe_inputs(
                opt_model, [target], lambda: opt_model.experts(hidden_2d)
            )

        # *args/**kwargs wrapped forwards (positional and out-of-order kwargs) work.
        var_model = cast(Any, nn.Module())
        var_model.experts = VarargsExperts()
        var_model.experts.load_state_dict(base_model.experts.state_dict())
        for call in (
            lambda: var_model.experts(hidden_3d, index_top1_3d, weights_top1_3d),
            lambda: var_model.experts(
                hidden_3d,
                top_k_weights=weights_top1_3d.squeeze(-1),
                top_k_index=index_top1_3d.squeeze(-1),
            ),
            lambda: var_model.experts(
                top_k_weights=weights_top1_3d.reshape(-1),
                hidden_states=hidden_2d,
                top_k_index=index_top1_3d.reshape(-1),
            ),
        ):
            got = capture_fused_moe_inputs(var_model, [target], call)[target.key]
            self.assertTrue(torch.equal(got.token_counts, ref.token_counts))
            for expert, inputs in ref.inputs.items():
                self.assertTrue(torch.equal(got.inputs[expert], inputs))

        # Llama 4 wrapped with *args/**kwargs also continues to work.
        llama4, llama4_targets = _build(_llama4)
        exp_mod = llama4.get_submodule(llama4_targets[0].module_name)
        orig_forward = exp_mod.forward

        def wrapped_forward(*args: Any, **kwargs: Any) -> Any:
            return orig_forward(*args, **kwargs)

        exp_mod.forward = wrapped_forward  # type: ignore[method-assign]
        stats = capture_fused_moe_inputs(
            llama4, llama4_targets, lambda: _logits(llama4, GOOD_TOKENS)
        )
        self.assertEqual(stats[llama4_targets[0].key].token_counts.sum(), 2 * 48)

    def test_capture_excludes_padded_tokens_with_attention_mask(self) -> None:
        for factory in (_qwen, _llama4):
            with self.subTest(model=factory.__name__):
                model, targets = _build(factory)
                mask = torch.tensor(
                    [
                        [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
                        [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
                        [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    ]
                )
                valid_tokens = int(mask.sum().item())
                stats = capture_fused_moe_inputs(
                    model,
                    targets,
                    lambda: model(GOOD_TOKENS, attention_mask=mask),
                    attention_mask=mask,
                )
                for target in targets:
                    result = stats[target.key]
                    self.assertEqual(result.token_counts.sum(), 2 * valid_tokens)
                    self.assertNotIn(COLD, result.inputs)
                    for expert in result.active_experts:
                        self.assertEqual(
                            len(result.inputs[expert]),
                            int(result.token_counts[expert]),
                        )

                # Callable attention_mask supports multi-batch loops.
                current_mask: list[Tensor] = []

                def run_batches() -> None:
                    for row, row_mask in zip(GOOD_TOKENS, mask, strict=True):
                        current_mask[:] = [row_mask[None]]
                        model(row[None], attention_mask=row_mask[None])

                batched = capture_fused_moe_inputs(
                    model,
                    targets,
                    run_batches,
                    attention_mask=lambda: current_mask[0],
                )
                for target in targets:
                    self.assertEqual(
                        batched[target.key].token_counts.sum(), 2 * valid_tokens
                    )

                # Mismatched mask length raises ValueError.
                with self.assertRaisesRegex(ValueError, "attention_mask"):
                    capture_fused_moe_inputs(
                        model,
                        targets,
                        lambda: model(GOOD_TOKENS),
                        attention_mask=torch.ones(2, 3),
                    )

    def test_record_count_zero_preserves_cold_expert_invariant(self) -> None:
        target = _tensor_target(False)
        stats = ExpertActivationStats.empty(target)
        gen = torch.Generator().manual_seed(0)
        called = False

        def compute(indices: Tensor) -> Tensor:
            nonlocal called
            called = True
            return torch.zeros(len(indices), target.in_features)

        stats.record(COLD, 0, compute, limit=16, generator=gen)
        self.assertFalse(called)
        self.assertEqual(int(stats.token_counts[COLD]), 0)
        self.assertIn(COLD, stats.cold_experts)
        self.assertNotIn(COLD, stats.inputs)
        self.assertNotIn(COLD, stats._priorities)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            stats.record(COLD, -1, compute, limit=16, generator=gen)

    def test_discover_root_level_router_name_without_leading_dot(self) -> None:
        class RootMoE(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gate = nn.Linear(6, 4, bias=False)
                self.experts = nn.Module()
                self.experts.down_proj = nn.Parameter(torch.randn(4, 6, 9))

        root = cast(Any, RootMoE())
        residual = ResidualTarget(
            0,
            "mlp.down_proj",
            "experts",
            "down_proj",
            "fused_expert_param",
            6,
            9,
            num_experts=4,
            is_transposed=False,
        )
        fake_report = cast(Any, type("R", (), {"targets": [residual]})())
        with patch(
            "heathen.moe_surgery.discover_architecture", return_value=fake_report
        ):
            discovered = discover_fused_moe_targets(root)
        self.assertEqual(len(discovered), 1)
        self.assertEqual(discovered[0].router_module_name, "gate")


class SolverTests(MoESurgeryTestCase):
    def test_rows_keep_their_magnitudes_and_cold_experts_their_bytes(self) -> None:
        for factory in MODELS:
            with self.subTest(model=factory.__name__):
                model, targets = _build(factory)
                adapters, _, _ = _leace_adapters(model, targets)
                for target in targets:
                    base = _param(model, target).detach()
                    adapter = adapters[target.key]
                    self.assertEqual(sorted(adapter.experts), [0, 1, 2, 4])
                    edited = apply_fused_moe_adapter_to_tensor(base, adapter, target)
                    self.assertTrue(torch.equal(edited[COLD], base[COLD]))
                    self.assertFalse(adapter.materialized_expert_delta(COLD).any())
                    self.assertTrue(
                        torch.equal(
                            adapter.effective_expert_weight(base, COLD),
                            extract_expert_weight(
                                base, COLD, is_transposed=target.is_transposed
                            ),
                        )
                    )
                    row_dim = 1 if target.is_transposed else 2
                    norms = base.norm(dim=row_dim)
                    error = (edited.norm(dim=row_dim) - norms).abs().max()
                    self.assertGreater(norms.min(), 1)
                    self.assertLess(error, 1e-5)
                    for expert in adapter.experts:
                        self.assertGreater((edited - base)[expert].abs().max(), 1e-2)
                        # Check the documented formula, and against a second engine.
                        W = extract_expert_weight(
                            base, expert, is_transposed=target.is_transposed
                        )
                        delta = adapter.materialized_expert_delta(expert)
                        T = W + delta
                        expected = T * (W.norm(dim=1) / T.norm(dim=1))[:, None]
                        actual = adapter.effective_expert_weight(base, expert)
                        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
                        reference = apply_expert_delta(
                            base.clone(),
                            expert,
                            delta,
                            is_transposed=target.is_transposed,
                            preserve_row_magnitudes=True,
                        )
                        torch.testing.assert_close(
                            edited[expert], reference[expert], atol=1e-5, rtol=0
                        )

    def test_leace_erases_the_mean_difference_of_each_expert(self) -> None:
        for factory in (_qwen, _gpt_oss):
            model, targets = _build(factory)
            for rank in (1, 3):
                with self.subTest(model=factory.__name__, rank=rank):
                    adapters, good, bad = _leace_adapters(
                        model, targets, rank=rank, preserve_row_magnitudes=False
                    )
                    for target in targets:
                        base = _param(model, target)
                        adapter = adapters[target.key]
                        self.assertTrue(adapter.experts)
                        for expert, delta in adapter.experts.items():
                            self.assertEqual(delta.lora_A.shape[0], rank)
                            self.assertIsNone(delta.row_scale)
                            means = [
                                s[target.key].inputs[expert].mean(dim=0)
                                for s in (good, bad)
                            ]
                            shift = means[1] - means[0]
                            W = extract_expert_weight(
                                base, expert, is_transposed=target.is_transposed
                            )
                            before = (W @ shift).norm()
                            edited = adapter.effective_expert_weight(base, expert)
                            self.assertGreater(before, 0.1)
                            self.assertLess((edited @ shift).norm(), 1e-5 * before)

    def test_rank_one_is_binary_leace(self) -> None:
        for transposed, tokens in ((False, 30), (True, 3)):
            with self.subTest(tokens=tokens):
                generator = torch.Generator().manual_seed(1)
                target = _tensor_target(transposed)
                base = torch.randn(target.storage_shape, generator=generator)
                stats = []
                for shift in (0.0, 1.0):
                    current = ExpertActivationStats.empty(target)
                    current.token_counts[2] = tokens
                    current.inputs[2] = shift + torch.randn(
                        tokens, 9, generator=generator
                    )
                    stats.append(current)
                adapter = solve_fused_moe_leace(
                    base,
                    good_stats=stats[0],
                    bad_stats=stats[1],
                    target=target,
                    rank=1,
                    damping=0.05,
                    preserve_row_magnitudes=False,
                    min_expert_tokens=3,
                )
                self.assertEqual(list(adapter.experts), [2])
                W = extract_expert_weight(base, 2, is_transposed=transposed).double()
                good, bad = (s.inputs[2].double() @ W.T for s in stats)
                centered = torch.cat((good - good.mean(dim=0), bad - bad.mean(dim=0)))
                ridge = 0.05 * centered.square().mean().item()
                a, b = compute_leace_factors(good, bad, ridge)
                torch.testing.assert_close(
                    adapter.materialized_expert_delta(2),
                    -torch.outer(a, b @ W).float(),
                    atol=1e-5,
                    rtol=0,
                )

    def test_experts_without_enough_tokens_or_contrast_are_skipped(self) -> None:
        model, targets = _build(_qwen)
        good, bad = _calibrate(model, targets)
        target = targets[0]
        key, base = target.key, _param(model, target)
        few = replace(bad[key], inputs=dict(bad[key].inputs))
        few.inputs[0] = few.inputs[0][:3]
        adapter = solve_fused_moe_leace(
            base, good_stats=good[key], bad_stats=few, target=target
        )
        self.assertEqual(sorted(adapter.experts), [1, 2, 4])
        same = solve_fused_moe_leace(
            base, good_stats=good[key], bad_stats=good[key], target=target
        )
        self.assertEqual(same.experts, {})
        with self.assertRaisesRegex(ValueError, "damping"):
            solve_fused_moe_leace(
                base,
                good_stats=good[key],
                bad_stats=bad[key],
                target=target,
                damping=0,
            )

    def test_subspace_projection_respects_the_layout(self) -> None:
        for transposed in (False, True):
            with self.subTest(transposed=transposed):
                generator = torch.Generator().manual_seed(2)
                target = _tensor_target(transposed)
                base = torch.randn(target.storage_shape, generator=generator)
                # Unnormalized, correlated and duplicate directions, plus a zero one.
                pair = 3 * torch.randn(2, 6, generator=generator) + 1
                directions = {
                    0: torch.cat((pair, pair[:1], torch.zeros(1, 6))),
                    2: pair[0],
                    3: torch.zeros(6),
                }
                exact = solve_fused_moe_subspace(
                    base,
                    directions_by_expert=directions,
                    target=target,
                    preserve_row_magnitudes=False,
                )
                self.assertEqual(sorted(exact.experts), [0, 2])
                self.assertEqual(exact.experts[0].lora_A.shape[0], 2)
                for expert in (0, 2):
                    edited = exact.effective_expert_weight(base, expert)
                    self.assertLess(
                        (torch.atleast_2d(directions[expert]) @ edited).abs().max(),
                        1e-5,
                    )
                half = solve_fused_moe_subspace(
                    base,
                    directions_by_expert=directions,
                    target=target,
                    weight=0.5,
                )
                torch.testing.assert_close(
                    half.materialized_expert_delta(0),
                    0.5 * exact.materialized_expert_delta(0),
                )
                result = apply_fused_moe_adapter_to_tensor(base, half, target)
                row_dim = 1 if transposed else 2
                error = (result.norm(dim=row_dim) - base.norm(dim=row_dim)).abs()
                self.assertLess(error.max(), 1e-5)
                for expert in (1, 3):
                    self.assertTrue(torch.equal(result[expert], base[expert]))

    def test_zero_and_cancelled_rows_are_frozen(self) -> None:
        target = _tensor_target(False)
        base = torch.randn(
            target.storage_shape, generator=torch.Generator().manual_seed(3)
        )
        base[1, 4] = 0
        # The first direction removes row 0 completely, and the second mixes rows.
        directions = torch.eye(6)[0], torch.eye(6)[4] + torch.eye(6)[5]
        adapter = solve_fused_moe_subspace(
            base, directions_by_expert={1: torch.stack(directions)}, target=target
        )
        edited = apply_fused_moe_adapter_to_tensor(base, adapter, target)
        self.assertTrue(torch.isfinite(edited).all())
        self.assertTrue(torch.equal(edited[1, [0, 4]], base[1, [0, 4]]))

    def test_invalid_adapters_are_rejected(self) -> None:
        target = _tensor_target(False)
        base = torch.randn(target.storage_shape)
        A, B = torch.randn(2, 9), torch.randn(6, 2)
        adapter = FusedMoEAdapter.from_factors(base, {1: (A, B)}, target)
        for error, change in (
            (ValueError, {"is_transposed": True}),
            (ValueError, {"num_experts": 5}),
        ):
            with self.assertRaises(error):
                apply_fused_moe_adapter_to_tensor(
                    base, replace(adapter, **change), target
                )
        with self.assertRaisesRegex(ValueError, "Row scales"):
            replace(adapter, preserve_row_magnitudes=False)
        with self.assertRaisesRegex(IndexError, "out of range"):
            replace(adapter, experts={4: adapter.experts[1]})
        with self.assertRaisesRegex(ValueError, "Factor shapes"):
            FusedMoEAdapter.from_factors(base, {1: (B, A)}, target)
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            replace(
                adapter,
                experts={1: ExpertDelta(A * torch.nan, B, torch.ones(6))},
            )
        with self.assertRaisesRegex(ValueError, "Expected shape"):
            FusedMoEAdapter.from_factors(base.mT, {1: (A, B)}, target)
        with self.assertRaisesRegex(ValueError, "not representable"):
            huge = FusedMoEAdapter.from_factors(
                base,
                {1: (1e4 * A, 1e4 * B)},
                target,
                preserve_row_magnitudes=False,
            )
            apply_fused_moe_adapter_to_tensor(base.half(), huge, target)

        for bad_val in (float("inf"), float("-inf"), float("nan")):
            with self.assertRaisesRegex(ValueError, "scaling"):
                replace(adapter, scaling=bad_val)
            with self.assertRaisesRegex(ValueError, "scaling"):
                FusedMoEAdapter.from_factors(base, {1: (A, B)}, target, scaling=bad_val)
            with self.assertRaisesRegex(ValueError, "weight"):
                solve_fused_moe_subspace(
                    base,
                    directions_by_expert={1: torch.ones(6)},
                    target=target,
                    weight=bad_val,
                )
            good_s = ExpertActivationStats.empty(target)
            with self.assertRaisesRegex(ValueError, "damping"):
                solve_fused_moe_leace(
                    base,
                    good_stats=good_s,
                    bad_stats=good_s,
                    target=target,
                    damping=bad_val,
                )

    def test_leace_woodbury_tiny_damping_stability(self) -> None:
        for d_out, tokens in ((64, 4), (16, 20)):
            for damping in (1e-18, 1e-12):
                for rank in (1, 3):
                    with self.subTest(
                        d_out=d_out, tokens=tokens, damping=damping, rank=rank
                    ):
                        gen = torch.Generator().manual_seed(17)
                        target = _tensor_target(False, d_out=d_out, d_in=12)
                        base = torch.randn(target.storage_shape, generator=gen)
                        good_s = ExpertActivationStats.empty(target)
                        bad_s = ExpertActivationStats.empty(target)
                        good_s.token_counts[0] = tokens
                        bad_s.token_counts[0] = tokens
                        good_s.inputs[0] = torch.randn(tokens, 12, generator=gen)
                        bad_s.inputs[0] = (
                            2.5 * torch.randn(tokens, 12, generator=gen) + 1.5
                        )
                        adapter = solve_fused_moe_leace(
                            base,
                            good_stats=good_s,
                            bad_stats=bad_s,
                            target=target,
                            rank=rank,
                            damping=damping,
                            preserve_row_magnitudes=False,
                            min_expert_tokens=tokens,
                        )
                        self.assertIn(0, adapter.experts)
                        W = extract_expert_weight(base, 0, is_transposed=False)
                        shift = bad_s.inputs[0].mean(0) - good_s.inputs[0].mean(0)
                        before = (W @ shift).norm()
                        edited = adapter.effective_expert_weight(base, 0)
                        self.assertTrue(torch.isfinite(edited).all())
                        self.assertLess((edited @ shift).norm(), 1e-4 * before)


class LiveEditTests(MoESurgeryTestCase):
    def test_live_patch_matches_export_and_resets_exactly(self) -> None:
        for factory in MODELS:
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(model=factory.__name__, dtype=dtype):
                    model, targets = _build(factory, dtype)
                    adapters, good, bad = _leace_adapters(model, targets)
                    before, baseline = _snapshot(model), _logits(model)
                    exported = deepcopy(model)
                    with torch.no_grad():
                        for target in targets:
                            param = _param(exported, target)
                            param.copy_(
                                apply_fused_moe_adapter_to_tensor(
                                    param, adapters[target.key], target
                                )
                            )

                    manager = FusedMoEHookManager(model, targets, adapters)
                    self.assertIsNone(manager.coverage_report().max_parity_error)
                    manager.apply()
                    self.assertEqual(
                        set(manager.modes.values()), {"in_place_reversible"}
                    )
                    self.assert_no_hooks(model, targets)
                    self.assert_same_state(model, _snapshot(exported))
                    live = _logits(model)
                    self.assertTrue(torch.equal(live, _logits(exported)))
                    self.assertGreater((live - baseline).abs().max(), 1e-2)
                    for target in targets:
                        self.assertTrue(
                            torch.equal(
                                _param(model, target)[COLD], before[target.key][COLD]
                            )
                        )
                    report = manager.coverage_report(good, bad)
                    self.assertEqual(report.fused_params, LAYERS)
                    self.assertEqual(report.total_experts, LAYERS * EXPERTS)
                    self.assertEqual(report.active_experts, LAYERS * 4)
                    self.assertEqual(report.cold_experts, LAYERS)
                    self.assertEqual(report.edited_experts, LAYERS * 4)
                    self.assertEqual(report.skipped_experts, 0)
                    self.assertEqual(report.max_parity_error, 0.0)

                    # The report must notice if the live weights drift.
                    with torch.no_grad():
                        _param(model, targets[0])[0].add_(1)
                    error = manager.coverage_report().max_parity_error
                    assert error is not None
                    self.assertGreater(error, 0.5)

                    manager.reset()
                    self.assert_same_state(model, before)
                    self.assertTrue(torch.equal(_logits(model), baseline))

    def test_forward_hooks_match_the_patched_weights(self) -> None:
        for factory in MODELS:
            for preserve in (False, True):
                with self.subTest(model=factory.__name__, preserve=preserve):
                    # FP64 separates the algebra from accumulated rounding errors.
                    model, targets = _build(factory, torch.float64)
                    adapters, _, _ = _leace_adapters(
                        model, targets, preserve_row_magnitudes=preserve
                    )
                    before, baseline = _snapshot(model), _logits(model)
                    with FusedMoEHookManager(model, targets, adapters):
                        expected = _logits(model)
                    manager = FusedMoEHookManager(
                        model, targets, adapters, mode="forward_hook"
                    )
                    with manager:
                        self.assertEqual(set(manager.modes.values()), {"forward_hook"})
                        self.assert_same_state(model, before)
                        actual = _logits(model)
                    self.assertGreater((expected - baseline).abs().max(), 1e-2)
                    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
                    self.assert_no_hooks(model, targets)
                    self.assertTrue(torch.equal(_logits(model), baseline))

    def test_read_only_parameters_fall_back_to_hooks(self) -> None:
        for factory in (_qwen, _gpt_oss):
            with self.subTest(model=factory.__name__):
                model, targets = _build(factory)
                adapters, _, _ = _leace_adapters(model, targets)
                with FusedMoEHookManager(model, targets, adapters):
                    expected = _logits(model)
                target = targets[0]
                container = model.get_submodule(target.module_name)
                with torch.inference_mode():
                    frozen = nn.Parameter(
                        _param(model, target).clone(), requires_grad=False
                    )
                container.register_parameter(target.param_name, frozen)
                self.assertTrue(_param(model, target).is_inference())
                before = _snapshot(model)
                with FusedMoEHookManager(model, targets, adapters) as manager:
                    self.assertEqual(
                        list(manager.modes.values()),
                        ["forward_hook", "in_place_reversible"],
                    )
                    torch.testing.assert_close(
                        _logits(model), expected, atol=1e-4, rtol=0
                    )
                self.assert_same_state(model, before)
                self.assert_no_hooks(model, targets)

    def test_failed_apply_restores_the_model(self) -> None:
        model, targets = _build(_gpt_oss)
        adapters, _, _ = _leace_adapters(model, targets)
        last = targets[-1].key
        broken = replace(adapters[last], scaling=1e40, experts=adapters[last].experts)
        before = _snapshot(model)
        manager = FusedMoEHookManager(model, targets, {**adapters, last: broken})
        with self.assertRaisesRegex(ValueError, "not representable"):
            manager.apply()
        self.assert_same_state(model, before)
        self.assertEqual(manager.modes, {})

        manager = FusedMoEHookManager(model, targets, adapters)
        manager.apply()
        with self.assertRaisesRegex(RuntimeError, "already applied"):
            manager.apply()
        manager.reset()
        manager.reset()
        self.assert_same_state(model, before)
        with self.assertRaisesRegex(KeyError, "No target"):
            FusedMoEHookManager(model, targets[:1], adapters)

    def test_forward_hook_fp16_accumulates_in_fp32_without_overflow(self) -> None:
        class TinyFP16Experts(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.up_proj = nn.Parameter(
                    torch.eye(4, dtype=torch.float16).unsqueeze(0).repeat(2, 1, 1)
                )
                self.down_proj = nn.Parameter(torch.zeros(2, 4, 4, dtype=torch.float16))
                with torch.no_grad():
                    # W[0] * x = +40000 for x = [100, 0, 0, 0]
                    self.down_proj[0, 0, 0] = 400.0
                self.act_fn = nn.Identity()

            def forward(
                self, hidden_states: Tensor, top_k_index: Tensor, top_k_weights: Tensor
            ) -> Tensor:
                x = hidden_states
                out = torch.zeros_like(x)
                for e in range(2):
                    mask = (top_k_index == e).any(dim=-1)
                    if mask.any():
                        h = x[mask] @ self.up_proj[e].T
                        out[mask] = h @ self.down_proj[e].T
                return out

        model = cast(Any, nn.Module())
        model.experts = TinyFP16Experts()
        residual = ResidualTarget(
            0,
            "mlp.down_proj",
            "experts",
            "down_proj",
            "fused_expert_param",
            4,
            4,
            2,
            False,
        )
        target = FusedMoETarget(residual, "experts", "down_proj", 0, 2, 4, 4, False)
        # Delta = -800 * e_0 e_0^T => delta_out = -80000 (overflows FP16!),
        # while base_out + delta_out = 40000 - 80000 = -40000 (fits in FP16!).
        A = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        B = torch.tensor([[-800.0], [0.0], [0.0], [0.0]], dtype=torch.float32)
        adapter = FusedMoEAdapter.from_factors(
            model.experts.down_proj, {0: (A, B)}, target, preserve_row_magnitudes=False
        )
        x = torch.tensor([[100.0, 0.0, 0.0, 0.0]], dtype=torch.float16)
        idx = torch.tensor([[0]], dtype=torch.long)
        w = torch.tensor([[1.0]], dtype=torch.float16)
        with torch.no_grad():
            with FusedMoEHookManager(model, [target], {target.key: adapter}):
                expected = model.experts(x, idx, w)
            with FusedMoEHookManager(
                model, [target], {target.key: adapter}, mode="forward_hook"
            ):
                actual = model.experts(x, idx, w)
        self.assertTrue(torch.isfinite(actual).all())
        self.assertEqual(actual.dtype, torch.float16)
        torch.testing.assert_close(actual, expected, atol=1.0, rtol=0)
        self.assertAlmostEqual(float(actual[0, 0].item()), -40000.0, delta=64.0)

    def test_forward_hook_matches_in_place_with_active_peft_param_wrapper(self) -> None:
        model, targets = _build(_gpt_oss, torch.float64)
        adapters, _, _ = _leace_adapters(model, targets, preserve_row_magnitudes=True)
        config = build_peft_lora_config(
            discover_architecture(model), lora_rank=2, include_fused_experts=True
        )
        peft_model = cast(Any, get_peft_model(cast(Any, model), config))
        peft_model.eval()
        with torch.no_grad():
            for name, p in peft_model.named_parameters():
                if "lora_A" in name or "lora_B" in name:
                    p.normal_(std=0.25)
        with FusedMoEHookManager(
            peft_model, targets, adapters, mode="in_place_reversible"
        ):
            expected = _logits(peft_model)
        with FusedMoEHookManager(peft_model, targets, adapters, mode="forward_hook"):
            actual = _logits(peft_model)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)

    def test_apply_rejects_quantized_3d_params_and_meta_snapshot_device(self) -> None:
        model, targets = _build(_qwen)
        adapters, _, _ = _leace_adapters(model, targets, preserve_row_magnitudes=True)
        with self.assertRaisesRegex(ValueError, "meta"):
            FusedMoEHookManager(model, targets, adapters, snapshot_device="meta")
        with self.assertRaisesRegex(ValueError, "meta"):
            FusedMoEHookManager(
                model, targets, adapters, snapshot_device=torch.device("meta")
            )

        # Quantized / non-float gate_up_proj rejected at apply() time.
        q_model, q_targets = _build(_qwen)
        q_adapters, _, _ = _leace_adapters(
            q_model, q_targets, preserve_row_magnitudes=False
        )
        container = q_model.get_submodule(q_targets[0].module_name)
        container.register_parameter(
            "gate_up_proj",
            nn.Parameter(
                torch.zeros_like(
                    cast(Tensor, container.gate_up_proj), dtype=torch.int8
                ),
                requires_grad=False,
            ),
        )
        mgr = FusedMoEHookManager(q_model, q_targets, q_adapters, mode="forward_hook")
        with self.assertRaisesRegex(ValueError, "unsupported dtype"):
            mgr.apply()
        self.assertEqual(mgr.modes, {})

        # Quantized down_proj with preserve_row_magnitudes=True rejected at apply() time.
        p_model, p_targets = _build(_qwen)
        p_adapters_preserve, _, _ = _leace_adapters(
            p_model, p_targets, preserve_row_magnitudes=True
        )
        p_adapters_add, _, _ = _leace_adapters(
            p_model, p_targets, preserve_row_magnitudes=False
        )
        p_container = p_model.get_submodule(p_targets[0].module_name)
        p_container.register_parameter(
            "down_proj",
            nn.Parameter(
                torch.zeros_like(cast(Tensor, p_container.down_proj), dtype=torch.int8),
                requires_grad=False,
            ),
        )
        with self.assertRaisesRegex(ValueError, "preserve row magnitudes"):
            FusedMoEHookManager(p_model, p_targets, p_adapters_preserve).apply()

        # Quantized down_proj with preserve_row_magnitudes=False falls back to forward_hook cleanly.
        with FusedMoEHookManager(p_model, p_targets, p_adapters_add) as mgr_ok:
            self.assertEqual(mgr_ok.modes[p_targets[0].key], "forward_hook")

    def test_preflight_storage_overlap_falls_back_to_hooks_safely(self) -> None:
        model, targets = _build(_qwen)
        # Replace layer 0 down_proj with an expanded stride-0 view across experts.
        container = model.get_submodule(targets[0].module_name)
        single = _param(model, targets[0])[:1].detach().clone()
        expanded = single.expand(EXPERTS, HIDDEN, WIDTH)
        container.register_parameter(
            "down_proj", nn.Parameter(expanded, requires_grad=False)
        )
        adapters, _, _ = _leace_adapters(model, targets)
        before = _snapshot(model)
        with FusedMoEHookManager(model, targets, adapters) as manager:
            self.assertEqual(manager.modes[targets[0].key], "forward_hook")
            self.assertEqual(manager.modes[targets[1].key], "in_place_reversible")
            # Cold expert and shared storage remain completely untouched.
            self.assertTrue(
                torch.equal(_param(model, targets[0]), before[targets[0].key])
            )
        self.assert_same_state(model, before)

        # Cross-target shared storage also avoids in-place mutation.
        aliased_model, aliased_targets = _build(_qwen)
        c0 = aliased_model.get_submodule(aliased_targets[0].module_name)
        c1 = aliased_model.get_submodule(aliased_targets[1].module_name)
        shared = cast(nn.Parameter, c0.down_proj)
        c1.register_parameter("down_proj", shared)
        aliased_adapters, _, _ = _leace_adapters(aliased_model, aliased_targets)
        before_aliased = _snapshot(aliased_model)
        with FusedMoEHookManager(
            aliased_model, aliased_targets, aliased_adapters
        ) as m2:
            self.assertEqual(set(m2.modes.values()), {"forward_hook"})
            self.assert_same_state(aliased_model, before_aliased)

    def test_apply_rollback_attempts_every_parameter_independently(self) -> None:
        model, targets = _build(_qwen)
        adapters, _, _ = _leace_adapters(model, targets)
        before = _snapshot(model)
        manager = FusedMoEHookManager(model, targets, adapters)
        orig_patch = manager._patch

        class BrokenRestoreParam:
            def __getitem__(self, _idx: int) -> Any:
                raise RuntimeError("simulated device restore failure")

        calls = 0

        def fail_second(key: str, param: Tensor, adapter: FusedMoEAdapter) -> None:
            nonlocal calls
            calls += 1
            if calls == 1:
                orig_patch(key, param, adapter)
                # Inject a bad snapshot entry on top so reset hits a restore error first.
                manager._snapshots.append(
                    (key, cast(Any, BrokenRestoreParam()), 0, torch.zeros(1))
                )
            else:
                raise ValueError("primary apply error")

        with patch.object(manager, "_patch", side_effect=fail_second):
            with self.assertRaises(ValueError) as ctx:
                manager.apply()
        # Original ValueError is re-raised with rollback recovery diagnostics.
        self.assertIn("primary apply error", str(ctx.exception))
        self.assertIn("Rollback", str(ctx.exception))
        # Layer 0 (patched before the bad entry) MUST still be fully restored!
        self.assert_same_state(model, before)
        self.assertEqual(manager.modes, {})

    def test_peft_model(self) -> None:
        # Fused experts can also be wrapped by a parameter adapter.
        for fused in (False, True):
            with self.subTest(fused=fused):
                model, targets = _build(_gpt_oss)
                adapters, _, _ = _leace_adapters(model, targets)
                with FusedMoEHookManager(model, targets, adapters):
                    expected = _logits(model)
                config = build_peft_lora_config(
                    discover_architecture(model),
                    lora_rank=2,
                    include_fused_experts=fused,
                )
                peft_model = cast(Any, get_peft_model(cast(Any, model), config))
                peft_model.eval()
                self.assertEqual(discover_fused_moe_targets(peft_model), targets)
                stats = capture_fused_moe_inputs(
                    peft_model, targets, lambda: _logits(peft_model)
                )
                self.assertEqual(stats[targets[0].key].cold_experts, [COLD])
                before = _snapshot(peft_model)
                with FusedMoEHookManager(peft_model, targets, adapters):
                    torch.testing.assert_close(
                        _logits(peft_model), expected, atol=1e-5, rtol=0
                    )
                self.assert_same_state(peft_model, before)

    def test_gate_provider_none_and_zero_fast_path_are_bit_identical(self) -> None:
        for factory in MODELS:
            with self.subTest(model=factory.__name__):
                model, targets = _build(factory)
                adapters, _, _ = _leace_adapters(model, targets)
                before, baseline = _snapshot(model), _logits(model)

                # gate_provider returning None skips edits with zero projection recomputation.
                seen_layers: list[int] = []

                def none_gate(layer_index: int) -> Tensor | None:
                    seen_layers.append(layer_index)
                    return None

                with patch(
                    "heathen.moe_surgery._projection_inputs",
                    side_effect=AssertionError("should not recompute inputs"),
                ):
                    with FusedMoEHookManager(
                        model, targets, adapters, gate_provider=none_gate
                    ) as mgr:
                        self.assertEqual(set(mgr.modes.values()), {"forward_hook"})
                        self.assert_same_state(model, before)
                        out_none = _logits(model)
                self.assertEqual(seen_layers, [0, 1])
                self.assertTrue(torch.equal(out_none, baseline))
                self.assert_no_hooks(model, targets)

                # CPU scalar 0.0 and CPU tensor zeros also hit the fast-path bit-identically.
                for zero_tensor in (
                    torch.tensor(0.0),
                    torch.zeros(BAD_TOKENS.shape[0], BAD_TOKENS.shape[1], 1),
                    torch.zeros(BAD_TOKENS.shape[0], 1, 1),
                ):
                    with patch(
                        "heathen.moe_surgery._projection_inputs",
                        side_effect=AssertionError("should not recompute inputs"),
                    ):
                        with FusedMoEHookManager(
                            model,
                            targets,
                            adapters,
                            gate_provider=lambda _layer, z=zero_tensor: z,
                        ) as mgr:
                            self.assertEqual(set(mgr.modes.values()), {"forward_hook"})
                            out_zero = _logits(model)
                    self.assertTrue(torch.equal(out_zero, baseline))
                self.assert_same_state(model, before)
                self.assert_no_hooks(model, targets)

    def test_gate_provider_one_matches_ungated_and_half_interpolates(self) -> None:
        for factory in MODELS:
            for preserve in (False, True):
                with self.subTest(model=factory.__name__, preserve=preserve):
                    model, targets = _build(factory, torch.float64)
                    adapters, _, _ = _leace_adapters(
                        model, targets, preserve_row_magnitudes=preserve
                    )
                    before, baseline = _snapshot(model), _logits(model)

                    with FusedMoEHookManager(
                        model, targets, adapters, mode="forward_hook"
                    ):
                        ungated_hook = _logits(model)
                    with FusedMoEHookManager(model, targets, adapters):
                        in_place = _logits(model)

                    # gate = 1.0 matches ungated forward_hook bit-for-bit and in_place closely.
                    with FusedMoEHookManager(
                        model,
                        targets,
                        adapters,
                        gate_provider=lambda _layer: torch.tensor(1.0),
                    ) as mgr_one:
                        self.assertEqual(set(mgr_one.modes.values()), {"forward_hook"})
                        gated_one = _logits(model)
                    self.assertTrue(torch.equal(gated_one, ungated_hook))
                    torch.testing.assert_close(gated_one, in_place, atol=1e-5, rtol=0)

                    # Verify exact linear 0.5 interpolation at layer 0 experts module output.
                    t0 = targets[0]
                    c0 = model.get_submodule(t0.module_name)
                    captured: dict[str, Tensor] = {}
                    for label, gate_val in (
                        ("zero", torch.tensor(0.0)),
                        ("half", torch.tensor(0.5)),
                        ("one", torch.tensor(1.0)),
                    ):
                        layer0_only = {t0.key: adapters[t0.key]}
                        with FusedMoEHookManager(
                            model,
                            [t0],
                            layer0_only,
                            gate_provider=lambda _layer, g=gate_val: g,
                        ):
                            handle = c0.register_forward_hook(
                                lambda _m, _a, out, name=label: captured.__setitem__(
                                    name, out.detach().clone()
                                )
                            )
                            try:
                                _logits(model)
                            finally:
                                handle.remove()
                    expected_half = captured["zero"] + 0.5 * (
                        captured["one"] - captured["zero"]
                    )
                    torch.testing.assert_close(
                        captured["half"], expected_half, atol=1e-12, rtol=0
                    )
                    self.assertGreater(
                        (captured["half"] - captured["zero"]).abs().max(), 1e-3
                    )
                    self.assertGreater(
                        (captured["half"] - captured["one"]).abs().max(), 1e-3
                    )

                    # Full-model gate = 0.5 differs smoothly from both baseline and full edit.
                    with FusedMoEHookManager(
                        model,
                        targets,
                        adapters,
                        gate_provider=lambda _layer: torch.tensor(0.5),
                    ):
                        gated_half = _logits(model)
                    self.assertGreater((gated_half - baseline).abs().max(), 1e-3)
                    self.assertGreater((gated_half - ungated_hook).abs().max(), 1e-3)
                    self.assert_same_state(model, before)
                    self.assert_no_hooks(model, targets)

    def test_gate_provider_per_row_and_per_layer_selective_gating(self) -> None:
        for factory in (_qwen, _llama4):
            with self.subTest(model=factory.__name__):
                model, targets = _build(factory, torch.float32)
                adapters, _, _ = _leace_adapters(model, targets)
                baseline = _logits(model)
                with FusedMoEHookManager(model, targets, adapters, mode="forward_hook"):
                    ungated = _logits(model)

                # Mixed batch gate [0.0, 0.5, 1.0, 0.0] bypasses CPU all-zero fast-path
                # and exercises torch.where(g == 0, output, edited) directly.
                batch_gate = torch.tensor([0.0, 0.5, 1.0, 0.0]).view(4, 1, 1)
                token_gate = batch_gate.expand(4, BAD_TOKENS.shape[1], 1).contiguous()
                for gate_tensor in (batch_gate, token_gate):
                    with FusedMoEHookManager(
                        model,
                        targets,
                        adapters,
                        gate_provider=lambda _layer, g=gate_tensor: g,
                    ):
                        mixed = _logits(model)
                    # Rows with g == 0 stay bit-for-bit identical to baseline!
                    self.assertTrue(torch.equal(mixed[0], baseline[0]))
                    self.assertTrue(torch.equal(mixed[3], baseline[3]))
                    # Row with g == 1 matches ungated forward_hook bit-for-bit!
                    self.assertTrue(torch.equal(mixed[2], ungated[2]))
                    # Row with g == 0.5 differs from both baseline and ungated.
                    self.assertGreater((mixed[1] - baseline[1]).abs().max(), 1e-3)
                    self.assertGreater((mixed[1] - ungated[1]).abs().max(), 1e-3)

                # Per-layer selective gating: skip layer 0 (None), apply layer 1 (1.0).
                with FusedMoEHookManager(
                    model,
                    [targets[1]],
                    {targets[1].key: adapters[targets[1].key]},
                    mode="forward_hook",
                ):
                    layer1_only = _logits(model)

                with FusedMoEHookManager(
                    model,
                    targets,
                    adapters,
                    gate_provider=lambda layer: (
                        torch.tensor(1.0) if layer == 1 else None
                    ),
                ):
                    selective = _logits(model)
                self.assertTrue(torch.equal(selective, layer1_only))

    def test_gate_provider_fp16_no_overflow_and_validation(self) -> None:
        class TinyFP16Experts(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.up_proj = nn.Parameter(
                    torch.eye(4, dtype=torch.float16).unsqueeze(0).repeat(2, 1, 1)
                )
                self.down_proj = nn.Parameter(torch.zeros(2, 4, 4, dtype=torch.float16))
                with torch.no_grad():
                    self.down_proj[0, 0, 0] = 400.0
                self.act_fn = nn.Identity()

            def forward(
                self, hidden_states: Tensor, top_k_index: Tensor, top_k_weights: Tensor
            ) -> Tensor:
                out = torch.zeros_like(hidden_states)
                for e in range(2):
                    mask = (top_k_index == e).any(dim=-1)
                    if mask.any():
                        h = hidden_states[mask] @ self.up_proj[e].T
                        out[mask] = h @ self.down_proj[e].T
                return out

        model = cast(Any, nn.Module())
        model.experts = TinyFP16Experts()
        residual = ResidualTarget(
            0,
            "mlp.down_proj",
            "experts",
            "down_proj",
            "fused_expert_param",
            4,
            4,
            2,
            False,
        )
        target = FusedMoETarget(residual, "experts", "down_proj", 0, 2, 4, 4, False)
        A = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        B = torch.tensor([[-800.0], [0.0], [0.0], [0.0]], dtype=torch.float32)
        adapter = FusedMoEAdapter.from_factors(
            model.experts.down_proj, {0: (A, B)}, target, preserve_row_magnitudes=False
        )
        x = torch.tensor(
            [[100.0, 0.0, 0.0, 0.0], [100.0, 0.0, 0.0, 0.0], [100.0, 0.0, 0.0, 0.0]],
            dtype=torch.float16,
        )
        idx = torch.tensor([[0], [0], [0]], dtype=torch.long)
        w = torch.tensor([[1.0], [1.0], [1.0]], dtype=torch.float16)
        gate = torch.tensor([[0.0], [0.5], [1.0]], dtype=torch.float32)
        with torch.no_grad():
            base_out = model.experts(x, idx, w)
            with FusedMoEHookManager(
                model,
                [target],
                {target.key: adapter},
                gate_provider=lambda _layer: gate,
            ):
                actual = model.experts(x, idx, w)
        self.assertTrue(torch.isfinite(actual).all())
        self.assertEqual(actual.dtype, torch.float16)
        self.assertTrue(torch.equal(actual[0], base_out[0]))
        self.assertAlmostEqual(float(actual[1, 0].item()), 0.0, delta=1.0)
        self.assertAlmostEqual(float(actual[2, 0].item()), -40000.0, delta=64.0)

        # Invalid gate_provider or bad return value / incompatible shape raises cleanly.
        with self.assertRaisesRegex(TypeError, "callable"):
            FusedMoEHookManager(
                model,
                [target],
                {target.key: adapter},
                gate_provider=cast(Any, 123),
            )
        with FusedMoEHookManager(
            model,
            [target],
            {target.key: adapter},
            gate_provider=lambda _layer: cast(Any, 0.5),
        ):
            with self.assertRaisesRegex(TypeError, "Tensor or None"):
                model.experts(x, idx, w)
        with FusedMoEHookManager(
            model,
            [target],
            {target.key: adapter},
            gate_provider=lambda _layer: torch.ones(7, 1),
        ):
            with self.assertRaisesRegex(ValueError, "incompatible"):
                model.experts(x, idx, w)

        # Mutated non-callable gate_provider must fail fast in apply() without hooking.
        mutated_mgr = FusedMoEHookManager(model, [target], {target.key: adapter})
        mutated_mgr.gate_provider = cast(Any, 123)
        with self.assertRaisesRegex(TypeError, "callable"):
            mutated_mgr.apply()
        self.assertEqual(mutated_mgr.modes, {})
        self.assert_no_hooks(model, [target])

    def test_gate_broadcast_never_misbroadcasts_channels_or_experts_and_supports_2d_seq(
        self,
    ) -> None:
        # 1) B=1, S=HIDDEN=16: 2D (1, 16) per-token gate must NOT misbroadcast across
        # hidden channels on any of the 4 MoE families; token 0 with g=0 stays bit-exact.
        tokens_s_eq_h = torch.arange(1, HIDDEN + 1).reshape(1, HIDDEN)
        gate_2d = torch.ones(1, HIDDEN)
        gate_2d[0, 0] = 0.0
        gate_3d = gate_2d.unsqueeze(-1)
        for factory in MODELS:
            with self.subTest(s_eq_h_model=factory.__name__):
                model, targets = _build(factory, torch.float32)
                adapters, _, _ = _leace_adapters(model, targets)
                base_logits = _logits(model, tokens_s_eq_h)
                with FusedMoEHookManager(
                    model,
                    targets,
                    adapters,
                    gate_provider=lambda _layer: gate_3d,
                ):
                    out_3d = _logits(model, tokens_s_eq_h)
                with FusedMoEHookManager(
                    model,
                    targets,
                    adapters,
                    gate_provider=lambda _layer: gate_2d,
                ):
                    out_2d = _logits(model, tokens_s_eq_h)
                self.assertTrue(torch.equal(out_2d, out_3d))
                self.assertTrue(torch.equal(out_2d[0, 0], base_logits[0, 0]))
                self.assertGreater(
                    (out_2d[0, 1:] - base_logits[0, 1:]).abs().max(), 1e-3
                )

        # 2) 3D expanded (E=4, T=12, H=16) with B=E=4 per-sequence gate (4, 1, 1) and (4, 1):
        # batch row i's gate must repeat across all experts, NEVER map batch i -> expert i.
        seq_vals = torch.tensor([0.0, 1.0, 0.25, 0.75])
        expected_tokens = seq_vals.repeat_interleave(3).view(12, 1)
        expected_expanded_3d = expected_tokens.unsqueeze(0).expand(4, 12, 1)
        for gate_in in (seq_vals.view(4, 1, 1), seq_vals.view(4, 1)):
            broadcast = _broadcast_moe_gate(
                gate_in,
                torch.zeros(4, 12, 16),
                num_experts=4,
                expanded_experts=True,
            )
            self.assertEqual(tuple(broadcast.shape), (4, 12, 1))
            self.assertTrue(torch.equal(broadcast, expected_expanded_3d))

        # Mismatched (B=E=4, 1, 1) on (E=4, T=3, H=16) must raise, not broadcast across E.
        with self.assertRaisesRegex(ValueError, "incompatible"):
            _broadcast_moe_gate(
                seq_vals.view(4, 1, 1),
                torch.zeros(4, 3, 16),
                num_experts=4,
                expanded_experts=True,
            )

        # (1, H=16) on (T=4, H=16) must raise, not broadcast across hidden channels.
        with self.assertRaisesRegex(ValueError, "incompatible"):
            _broadcast_moe_gate(
                torch.ones(1, 16),
                torch.zeros(4, 16),
                num_experts=4,
                expanded_experts=False,
            )

        # 3) 2D (B, 1) per-sequence gates when S > 1 and 1D/2D gates on 3D non-expanded outputs.
        seq_gate_2d = torch.tensor([[0.0], [0.5], [1.0], [0.0]])
        b_flat = _broadcast_moe_gate(
            seq_gate_2d, torch.zeros(48, 16), num_experts=5, expanded_experts=False
        )
        self.assertEqual(tuple(b_flat.shape), (48, 1))
        self.assertTrue(torch.equal(b_flat, seq_gate_2d.expand(4, 12).reshape(48, 1)))

        b_exp = _broadcast_moe_gate(
            seq_gate_2d, torch.zeros(240, 16), num_experts=5, expanded_experts=True
        )
        self.assertEqual(tuple(b_exp.shape), (240, 1))
        self.assertTrue(
            torch.equal(
                b_exp,
                seq_gate_2d.expand(4, 12)
                .reshape(1, 48, 1)
                .expand(5, 48, 1)
                .reshape(240, 1),
            )
        )

        tok_gate_2d = torch.arange(48, dtype=torch.float32).view(48, 1)
        b_3d_tok = _broadcast_moe_gate(
            tok_gate_2d, torch.zeros(4, 12, 16), num_experts=5, expanded_experts=False
        )
        self.assertEqual(tuple(b_3d_tok.shape), (4, 12, 1))
        self.assertTrue(torch.equal(b_3d_tok, tok_gate_2d.reshape(4, 12, 1)))

        b_3d_seq = _broadcast_moe_gate(
            seq_gate_2d, torch.zeros(4, 12, 16), num_experts=5, expanded_experts=False
        )
        self.assertEqual(tuple(b_3d_seq.shape), (4, 12, 1))
        self.assertTrue(
            torch.equal(b_3d_seq, seq_gate_2d.view(4, 1, 1).expand(4, 12, 1))
        )

        # Mismatched batch dimension (3 vs 4) on 3D (4, 12, 16) must raise.
        for bad_3d_gate in (torch.ones(3, 1), torch.ones(3, 1, 1), torch.ones(3, 16)):
            with self.assertRaisesRegex(ValueError, "incompatible"):
                _broadcast_moe_gate(
                    bad_3d_gate,
                    torch.zeros(4, 12, 16),
                    num_experts=5,
                    expanded_experts=False,
                )

        # End-to-end 2D (B, 1) gate matches 3D (B, 1, 1) bit-for-bit on Qwen and Llama 4.
        for factory in (_qwen, _llama4):
            with self.subTest(seq2d_model=factory.__name__):
                model, targets = _build(factory, torch.float32)
                adapters, _, _ = _leace_adapters(model, targets)
                with FusedMoEHookManager(
                    model,
                    targets,
                    adapters,
                    gate_provider=lambda _layer: seq_gate_2d.view(4, 1, 1),
                ):
                    ref = _logits(model)
                with FusedMoEHookManager(
                    model,
                    targets,
                    adapters,
                    gate_provider=lambda _layer: seq_gate_2d,
                ):
                    got = _logits(model)
                self.assertTrue(torch.equal(got, ref))

    def test_cpu_zero_fast_path_validates_shape_before_short_circuit(self) -> None:
        class TinyExperts(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.up_proj = nn.Parameter(torch.eye(4).unsqueeze(0).repeat(2, 1, 1))
                self.down_proj = nn.Parameter(torch.ones(2, 4, 4))
                self.act_fn = nn.Identity()

            def forward(
                self, hidden_states: Tensor, top_k_index: Tensor, top_k_weights: Tensor
            ) -> Tensor:
                del top_k_index, top_k_weights
                return hidden_states.clone()

        model = cast(Any, nn.Module())
        model.experts = TinyExperts()
        residual = ResidualTarget(
            0,
            "mlp.down_proj",
            "experts",
            "down_proj",
            "fused_expert_param",
            4,
            4,
            2,
            False,
        )
        target = FusedMoETarget(residual, "experts", "down_proj", 0, 2, 4, 4, False)
        adapter = FusedMoEAdapter.from_factors(
            model.experts.down_proj,
            {0: (torch.ones(1, 4), torch.ones(4, 1))},
            target,
            preserve_row_magnitudes=False,
        )
        x = torch.ones(3, 4)
        idx = torch.zeros(3, 1, dtype=torch.long)
        w = torch.ones(3, 1)

        # Invalid all-zero CPU shapes and empty tensors MUST raise ValueError.
        for bad_zero_gate in (torch.zeros(7, 1), torch.empty(0), torch.zeros(1, 4)):
            with self.subTest(shape=tuple(bad_zero_gate.shape)):
                with FusedMoEHookManager(
                    model,
                    [target],
                    {target.key: adapter},
                    gate_provider=lambda _layer, g=bad_zero_gate: g,
                ):
                    with self.assertRaisesRegex(ValueError, "incompatible"):
                        model.experts(x, idx, w)

    def test_fp16_overflow_clamping_and_zero_gate_gradient_safety(self) -> None:
        class OverflowExperts(nn.Module):
            def __init__(self, dtype: torch.dtype) -> None:
                super().__init__()
                self.up_proj = nn.Parameter(
                    torch.eye(4, dtype=dtype).unsqueeze(0).repeat(2, 1, 1)
                )
                self.down_proj = nn.Parameter(torch.zeros(2, 4, 4, dtype=dtype))
                with torch.no_grad():
                    self.down_proj[0, 0, 0] = 400.0
                self.act_fn = nn.Identity()

            def forward(
                self, hidden_states: Tensor, top_k_index: Tensor, top_k_weights: Tensor
            ) -> Tensor:
                out = torch.zeros_like(hidden_states)
                for e in range(2):
                    mask = (top_k_index == e).any(dim=-1)
                    if mask.any():
                        h = hidden_states[mask] @ self.up_proj[e].T
                        out[mask] = h @ self.down_proj[e].T
                return out

        residual = ResidualTarget(
            0,
            "mlp.down_proj",
            "experts",
            "down_proj",
            "fused_expert_param",
            4,
            4,
            2,
            False,
        )
        target = FusedMoETarget(residual, "experts", "down_proj", 0, 2, 4, 4, False)

        # 1) FP16 additive overflow (+40000 + +40000 = +80000 > 65504) clamps to max finite FP16.
        m_fp16 = cast(Any, nn.Module())
        m_fp16.experts = OverflowExperts(torch.float16)
        A = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        B = torch.tensor([[400.0], [0.0], [0.0], [0.0]], dtype=torch.float32)
        adapter_fp16 = FusedMoEAdapter.from_factors(
            m_fp16.experts.down_proj, {0: (A, B)}, target, preserve_row_magnitudes=False
        )
        x_fp16 = torch.tensor(
            [[100.0, 0.0, 0.0, 0.0], [100.0, 0.0, 0.0, 0.0]], dtype=torch.float16
        )
        idx = torch.tensor([[0], [0]], dtype=torch.long)
        w_fp16 = torch.tensor([[1.0], [1.0]], dtype=torch.float16)
        gate_ovf = torch.tensor([[0.0], [1.0]], dtype=torch.float32)
        with torch.no_grad():
            base_fp16 = m_fp16.experts(x_fp16, idx, w_fp16)
            with FusedMoEHookManager(
                m_fp16,
                [target],
                {target.key: adapter_fp16},
                gate_provider=lambda _layer: gate_ovf,
            ):
                actual_fp16 = m_fp16.experts(x_fp16, idx, w_fp16)
        self.assertTrue(torch.isfinite(actual_fp16).all())
        self.assertEqual(actual_fp16.dtype, torch.float16)
        self.assertTrue(torch.equal(actual_fp16[0], base_fp16[0]))
        self.assertEqual(
            float(actual_fp16[1, 0].item()), torch.finfo(torch.float16).max
        )

        # 2) Gradient safety: inf delta_out on a g == 0 row must NOT produce NaN in g.grad!
        m_grad = cast(Any, nn.Module())
        m_grad.experts = OverflowExperts(torch.float32)
        with torch.no_grad():
            m_grad.experts.down_proj.zero_()
        # Huge rank-1 delta that overflows FP32 to +inf on row 0 (x[0] = 1e20) while row 1 is finite.
        A_huge = torch.tensor([[1e20, 0.0, 0.0, 0.0]], dtype=torch.float32)
        B_huge = torch.tensor([[1e20], [0.0], [0.0], [0.0]], dtype=torch.float32)
        adapter_huge = FusedMoEAdapter.from_factors(
            m_grad.experts.down_proj,
            {0: (A_huge, B_huge)},
            target,
            preserve_row_magnitudes=False,
        )
        x_grad = torch.tensor(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float32
        )
        w_grad = torch.ones(2, 1, dtype=torch.float32)
        g_req = torch.tensor([[0.0], [1.0]], dtype=torch.float32, requires_grad=True)
        with FusedMoEHookManager(
            m_grad,
            [target],
            {target.key: adapter_huge},
            gate_provider=lambda _layer: g_req,
        ):
            out_grad = m_grad.experts(x_grad, idx, w_grad)
        self.assertTrue(torch.isfinite(out_grad).all())
        self.assertTrue(torch.equal(out_grad[0], torch.zeros(4)))
        out_grad.sum().backward()
        assert g_req.grad is not None
        self.assertTrue(torch.isfinite(g_req.grad).all())
        self.assertEqual(float(g_req.grad[0, 0].item()), 0.0)

        # All-zero gate with requires_grad=True under grad mode stays finite and differentiable.
        g_all_zero = torch.zeros(2, 1, dtype=torch.float32, requires_grad=True)
        with FusedMoEHookManager(
            m_grad,
            [target],
            {target.key: adapter_huge},
            gate_provider=lambda _layer: g_all_zero,
        ):
            out_zero_grad = m_grad.experts(x_grad, idx, w_grad)
        self.assertTrue(torch.isfinite(out_zero_grad).all())
        out_zero_grad.sum().backward()
        assert g_all_zero.grad is not None
        self.assertTrue(torch.isfinite(g_all_zero.grad).all())
        self.assertEqual(float(g_all_zero.grad.abs().max().item()), 0.0)


class CheckpointExportTests(MoESurgeryTestCase):
    def test_edited_checkpoints_reload_as_the_live_model(self) -> None:
        for factory, (transposed, _, _) in MODELS.items():
            with self.subTest(model=factory.__name__):
                model, targets = _build(factory)
                adapters, _, _ = _leace_adapters(model, targets)
                by_layer = {target.layer_index: target for target in targets}
                with tempfile.TemporaryDirectory() as directory:
                    model.save_pretrained(directory, max_shard_size="20KB")
                    shards = sorted(Path(directory).glob("*.safetensors"))
                    self.assertGreater(len(shards), 1)
                    edited = 0
                    for shard in shards:
                        tensors = load_file(shard)
                        for name, tensor in tensors.items():
                            match = re.search(
                                r"layers\.(\d+)\..*\.experts\."
                                r"(?:(\d+)\.(?:down_proj|w2)\.weight|down_proj)$",
                                name,
                            )
                            if match is None:
                                continue
                            target = by_layer[int(match[1])]
                            adapter = adapters[target.key]
                            # Only the transposed models are fused on disk.
                            self.assertIs(match[2] is None, transposed)
                            if match[2] is None:
                                result = apply_fused_moe_adapter_to_tensor(
                                    tensor, adapter, target
                                )
                            else:
                                result = apply_fused_moe_adapter_to_expert(
                                    tensor, adapter, int(match[2])
                                )
                            tensors[name] = result.contiguous()
                            edited += 1
                        save_file(tensors, shard, metadata={"format": "pt"})
                    self.assertEqual(edited, LAYERS * (1 if transposed else EXPERTS))
                    reloaded = type(model).from_pretrained(
                        directory, dtype=torch.float32
                    )
                with FusedMoEHookManager(model, targets, adapters):
                    self.assert_same_state(reloaded, _snapshot(model))
                    self.assertTrue(torch.equal(_logits(reloaded), _logits(model)))


if __name__ == "__main__":
    unittest.main()
