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
        broken = replace(
            adapters[last], scaling=float("inf"), experts=adapters[last].experts
        )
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
