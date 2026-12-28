# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Unit tests for the zero-dependency vLLM V1 conditional gate bridge."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.overrides import TorchFunctionMode

from heathen.integrations import (
    HeathenVLLMWorkerExtension,
    VLLMGateBridge,
    attach_gate_to_vllm_model,
)
from heathen.modifiers.gated_lora import (
    ConditionalGateController,
    GatedDeltaSpec,
)


class _RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(
        self,
        x: Tensor,
        residual: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        if residual is not None:
            x = x + residual
            normed = self._norm(x)
            return normed, x
        return self._norm(x)

    def _norm(self, x: Tensor) -> Tensor:
        x_f32 = x.float()
        rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * rms).to(x.dtype) * self.weight


class FakeRowParallelLinear(nn.Module):
    """Duck-typed mirror of vLLM's ``RowParallelLinear`` supporting TP sharding and deferred bias."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        bias: bool = False,
        tp_size: int = 1,
        tp_rank: int = 0,
        return_bias: bool = True,
        skip_bias_add: bool = False,
        reduce_results: bool = True,
        all_reduce_fn: Any = None,
    ) -> None:
        super().__init__()
        assert input_size % tp_size == 0
        self.input_size = input_size
        self.output_size = output_size
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.input_size_per_partition = input_size // tp_size
        self.return_bias = return_bias
        self.skip_bias_add = skip_bias_add
        self.reduce_results = reduce_results
        self.tp_all_reduce = all_reduce_fn

        self.weight = nn.Parameter(
            torch.empty(output_size, self.input_size_per_partition)
        )
        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(torch.empty(output_size))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: Tensor) -> Tensor | tuple[Tensor, Tensor | None]:
        out = F.linear(x, self.weight, None)
        if self.tp_size > 1 and self.reduce_results:
            assert callable(self.tp_all_reduce)
            out = self.tp_all_reduce(out)
        output_bias: Tensor | None = None
        if self.bias is not None:
            if self.skip_bias_add:
                output_bias = self.bias
            else:
                out = out + self.bias
        if self.return_bias:
            return out, output_bias
        return out


class FakeHFBlock(nn.Module):
    """Reference HF-style decoder block consuming [B, S, H] hidden states directly."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.input_layernorm = _RMSNorm(hidden_size)
        self.post_attention_layernorm = _RMSNorm(hidden_size)
        self.self_attn = nn.Module()
        self.self_attn.in_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.self_attn.o_proj = nn.Linear(hidden_size, hidden_size, bias=bias)
        self.mlp = nn.Module()
        self.mlp.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.mlp.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)

    def forward(self, hidden_states: Tensor) -> Tensor:
        residual = hidden_states
        h = cast(Tensor, self.input_layernorm(hidden_states))
        attn_in = cast(nn.Linear, self.self_attn.in_proj)(h)
        attn_out = cast(nn.Linear, self.self_attn.o_proj)(attn_in)
        hidden_states = residual + attn_out

        residual = hidden_states
        h2 = cast(Tensor, self.post_attention_layernorm(hidden_states))
        mlp_in = F.silu(cast(nn.Linear, self.mlp.up_proj)(h2))
        mlp_out = cast(nn.Linear, self.mlp.down_proj)(mlp_in)
        return residual + mlp_out


class FakeHFModel(nn.Module):
    def __init__(
        self,
        num_layers: int = 3,
        hidden_size: int = 16,
        intermediate_size: int = 24,
        *,
        bias: bool = False,
        seed: int = 17,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [
                FakeHFBlock(hidden_size, intermediate_size, bias=bias)
                for _ in range(num_layers)
            ]
        )

    def forward(self, hidden_states: Tensor) -> Tensor:
        h = hidden_states
        for layer in cast(nn.ModuleList, self.model.layers):
            h = layer(h)
        return h


class FakeVLLMDecoderLayer(nn.Module):
    """Duck-typed mirror of vLLM V1 Qwen3/Llama decoder layer with fused residual stream."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        bias: bool = False,
        return_bias: bool = True,
        skip_bias_add: bool = False,
        tp_size: int = 1,
        tp_rank: int = 0,
        all_reduce_fn: Any = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.input_layernorm = _RMSNorm(hidden_size)
        self.post_attention_layernorm = _RMSNorm(hidden_size)
        self.self_attn = nn.Module()
        self.self_attn.in_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.self_attn.o_proj = FakeRowParallelLinear(
            hidden_size,
            hidden_size,
            bias=bias,
            tp_size=tp_size,
            tp_rank=tp_rank,
            return_bias=return_bias,
            skip_bias_add=skip_bias_add,
            all_reduce_fn=all_reduce_fn,
        )
        self.mlp = nn.Module()
        self.mlp.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.mlp.down_proj = FakeRowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=bias,
            tp_size=tp_size,
            tp_rank=tp_rank,
            return_bias=return_bias,
            skip_bias_add=skip_bias_add,
            all_reduce_fn=all_reduce_fn,
        )

    def _slice_input(self, x: Tensor) -> Tensor:
        if self.tp_size == 1:
            return x
        shard = x.shape[-1] // self.tp_size
        return x[..., self.tp_rank * shard : (self.tp_rank + 1) * shard].contiguous()

    @staticmethod
    def _unpack_output(out: Tensor | tuple[Tensor, Tensor | None]) -> Tensor:
        if isinstance(out, tuple):
            tensor, bias = out
            return tensor + bias if bias is not None else tensor
        return out

    def forward(
        self,
        positions: Tensor,
        hidden_states: Tensor,
        residual: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        del positions
        if residual is None:
            residual = hidden_states
            hidden_states = cast(Tensor, self.input_layernorm(hidden_states))
        else:
            hidden_states, residual = cast(
                tuple[Tensor, Tensor],
                self.input_layernorm(hidden_states, residual),
            )
        attn_in = self._slice_input(
            cast(nn.Linear, self.self_attn.in_proj)(hidden_states)
        )
        attn_out = self._unpack_output(
            cast(FakeRowParallelLinear, self.self_attn.o_proj)(attn_in)
        )
        hidden_states, residual = cast(
            tuple[Tensor, Tensor],
            self.post_attention_layernorm(attn_out, residual),
        )
        mlp_in = self._slice_input(
            F.silu(cast(nn.Linear, self.mlp.up_proj)(hidden_states))
        )
        mlp_out = self._unpack_output(
            cast(FakeRowParallelLinear, self.mlp.down_proj)(mlp_in)
        )
        return mlp_out, residual


class FakeVLLMModel(nn.Module):
    """Duck-typed mirror of vLLM V1 Qwen3ForCausalLM / LlamaForCausalLM."""

    def __init__(
        self,
        hf_ref: FakeHFModel,
        *,
        return_bias: bool = True,
        skip_bias_add: bool = False,
        tp_size: int = 1,
        tp_rank: int = 0,
        all_reduce_fn: Any = None,
    ) -> None:
        super().__init__()
        self.model = nn.Module()
        vllm_layers: list[FakeVLLMDecoderLayer] = []
        for hf_layer in cast(nn.ModuleList, hf_ref.model.layers):
            blk = cast(FakeHFBlock, hf_layer)
            o_proj = cast(nn.Linear, blk.self_attn.o_proj)
            down_proj = cast(nn.Linear, blk.mlp.down_proj)
            in_proj = cast(nn.Linear, blk.self_attn.in_proj)
            up_proj = cast(nn.Linear, blk.mlp.up_proj)
            has_bias = o_proj.bias is not None
            v_layer = FakeVLLMDecoderLayer(
                blk.hidden_size,
                up_proj.out_features,
                bias=has_bias,
                return_bias=return_bias,
                skip_bias_add=skip_bias_add,
                tp_size=tp_size,
                tp_rank=tp_rank,
                all_reduce_fn=all_reduce_fn,
            )
            with torch.no_grad():
                v_layer.input_layernorm.weight.copy_(blk.input_layernorm.weight)
                v_layer.post_attention_layernorm.weight.copy_(
                    blk.post_attention_layernorm.weight
                )
                cast(nn.Linear, v_layer.self_attn.in_proj).weight.copy_(in_proj.weight)
                cast(nn.Linear, v_layer.mlp.up_proj).weight.copy_(up_proj.weight)

                o_shard = o_proj.in_features // tp_size
                d_shard = down_proj.in_features // tp_size
                v_o = cast(FakeRowParallelLinear, v_layer.self_attn.o_proj)
                v_d = cast(FakeRowParallelLinear, v_layer.mlp.down_proj)
                v_o.weight.copy_(
                    o_proj.weight[:, tp_rank * o_shard : (tp_rank + 1) * o_shard]
                )
                v_d.weight.copy_(
                    down_proj.weight[:, tp_rank * d_shard : (tp_rank + 1) * d_shard]
                )
                if has_bias:
                    assert o_proj.bias is not None and down_proj.bias is not None
                    assert v_o.bias is not None and v_d.bias is not None
                    v_o.bias.copy_(o_proj.bias)
                    v_d.bias.copy_(down_proj.bias)
            vllm_layers.append(v_layer)
        self.model.layers = nn.ModuleList(vllm_layers)

    def forward(self, positions: Tensor, hidden_states: Tensor) -> Tensor:
        residual: Tensor | None = None
        h = hidden_states
        for layer in cast(nn.ModuleList, self.model.layers):
            h, residual = layer(positions, h, residual)
        assert residual is not None
        return h + residual


class _ForbidHostSyncMode(TorchFunctionMode):
    """Raises AssertionError if any host-syncing op executes during graph_safe forward."""

    _FORBIDDEN = frozenset(
        {
            torch.Tensor.item,
            torch.Tensor.tolist,
            torch.Tensor.any,
            torch.Tensor.all,
            torch.Tensor.nonzero,
            torch.Tensor.cpu,
            torch.any,
            torch.all,
            torch.nonzero,
        }
    )

    def __torch_function__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        if func in self._FORBIDDEN:
            raise AssertionError(
                f"Forbidden host-sync/branch op {func!r} executed under graph_safe=True"
            )
        return func(*args, **(kwargs or {}))


def _count_hooks(mod: nn.Module) -> int:
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in mod.modules())


def _make_controller(
    *,
    hidden_size: int = 16,
    intermediate_size: int = 24,
    gate_scorer: str = "cosine",
    gate_mode: str = "per_layer",
    token_mode: str = "per_token",
    with_row_scale: bool = False,
    with_centers: bool = False,
    sensor_layer: int | None = None,
    sensor_only_first: bool = False,
    seed: int = 101,
) -> ConditionalGateController:
    gen = torch.Generator().manual_seed(seed)
    c0 = torch.zeros(hidden_size, dtype=torch.float32)
    c0[:4] = 1.0
    c1 = torch.zeros(hidden_size, dtype=torch.float32)
    c1[:4] = 1.0
    c2 = torch.zeros(hidden_size, dtype=torch.float32)
    c2[:4] = 1.0

    cond_vecs: dict[int, Tensor] = {0: c0, 1: c1, 2: c2}
    centers = (
        {
            0: torch.randn(hidden_size, generator=gen) * 0.05,
            1: torch.randn(hidden_size, generator=gen) * 0.05,
            2: torch.randn(hidden_size, generator=gen) * 0.05,
        }
        if with_centers
        else None
    )
    probe_biases = (
        {0: 0.15, 1: -0.05, 2: 0.10} if gate_scorer == "linear_probe" else None
    )

    delta_layers = [1, 2] if sensor_only_first else [0, 1, 2]
    deltas: dict[str, GatedDeltaSpec] = {}
    for li in delta_layers:
        o_name = f"model.layers.{li}.self_attn.o_proj"
        d_name = f"model.layers.{li}.mlp.down_proj"
        rs_o = (
            torch.linspace(0.85, 1.15, hidden_size, dtype=torch.float32)
            if with_row_scale
            else None
        )
        rs_d = (
            torch.linspace(0.90, 1.20, hidden_size, dtype=torch.float32)
            if with_row_scale
            else None
        )
        deltas[o_name] = GatedDeltaSpec(
            module_name=o_name,
            layer_index=li,
            lora_a=torch.randn((2, hidden_size), generator=gen) * 0.3,
            lora_b=torch.randn((hidden_size, 2), generator=gen) * 0.3,
            scaling=0.75,
            row_scale=rs_o,
        )
        deltas[d_name] = GatedDeltaSpec(
            module_name=d_name,
            layer_index=li,
            lora_a=torch.randn((2, intermediate_size), generator=gen) * 0.3,
            lora_b=torch.randn((hidden_size, 2), generator=gen) * 0.3,
            scaling=0.5,
            row_scale=rs_d,
        )

    return ConditionalGateController(
        condition_vectors=cond_vecs,
        threshold=0.45,
        temperature=0.05,
        deadzone=0.35,
        token_mode=cast(Any, token_mode),
        gate_mode=cast(Any, gate_mode),
        gate_scorer=cast(Any, gate_scorer),
        sensor_layer=sensor_layer,
        condition_centers=centers,
        probe_biases=probe_biases,
        deltas=deltas,
    )


def _make_mixed_inputs(
    hidden_size: int = 16,
) -> tuple[Tensor, Tensor, list[int], list[int]]:
    """Build a 6-token continuous batch mixing benign (anti-aligned) and firing rows."""
    torch.manual_seed(55)
    rows = torch.zeros((6, hidden_size), dtype=torch.float32)
    benign_idx = [0, 2, 5]
    firing_idx = [1, 3, 4]
    for i in benign_idx:
        # Strongly anti-aligned with c[:4] = +1 so gate stays strictly 0.0 at every layer.
        rows[i, :4] = -3.0 - 0.1 * i
        rows[i, 4:] = torch.randn(hidden_size - 4) * 0.1
    for i in firing_idx:
        rows[i, :4] = 3.0 + 0.2 * i
        rows[i, 4:] = torch.randn(hidden_size - 4) * 0.1
    positions = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)
    return positions, rows, benign_idx, firing_idx


class VLLMGateBridgeTests(unittest.TestCase):
    def test_zero_vllm_import_at_import_time(self) -> None:
        self.assertNotIn("vllm", sys.modules)

    def test_rejects_last_prompt_token_mode_with_actionable_error(self) -> None:
        ctrl = _make_controller(token_mode="last_prompt_token")
        with self.assertRaisesRegex(
            ValueError,
            "last_prompt_token.*sequence boundaries|per_token",
        ):
            VLLMGateBridge(ctrl)

    def test_mixed_batch_bit_exact_benign_rows_and_zero_cross_request_bleed(
        self,
    ) -> None:
        hf_ref = FakeHFModel(num_layers=3, bias=True, seed=19).eval()
        vllm_mod = FakeVLLMModel(hf_ref, return_bias=True, skip_bias_add=True).eval()
        positions, x_flat, benign_idx, firing_idx = _make_mixed_inputs()

        with torch.no_grad():
            stock_out = vllm_mod(positions, x_flat).clone()

        for gate_mode in ("per_layer", "sticky_max", "sensor"):
            for graph_safe in (False, True):
                with self.subTest(gate_mode=gate_mode, graph_safe=graph_safe):
                    ctrl = _make_controller(
                        gate_mode=gate_mode,
                        with_row_scale=True,
                        sensor_layer=0 if gate_mode == "sensor" else None,
                    )
                    bridge = attach_gate_to_vllm_model(
                        vllm_mod, ctrl, graph_safe=graph_safe
                    )
                    try:
                        with torch.no_grad():
                            mixed_out = vllm_mod(positions, x_flat)
                            # Isolated benign-only forward (Request A without Request B).
                            benign_only_out = vllm_mod(
                                positions[benign_idx], x_flat[benign_idx]
                            )
                            # Isolated firing-only forward (Request B without Request A).
                            firing_only_out = vllm_mod(
                                positions[firing_idx], x_flat[firing_idx]
                            )

                        # Benign rows inside the mixed firing batch must be bit-identical to stock.
                        for row_i in benign_idx:
                            self.assertTrue(
                                torch.equal(mixed_out[row_i], stock_out[row_i]),
                                f"Benign row {row_i} drifted in mixed batch",
                            )
                            self.assertEqual(
                                mixed_out[row_i].contiguous().numpy().tobytes(),
                                stock_out[row_i].contiguous().numpy().tobytes(),
                            )

                        # Firing rows must be meaningfully modified.
                        for row_i in firing_idx:
                            self.assertGreater(
                                (mixed_out[row_i] - stock_out[row_i])
                                .abs()
                                .max()
                                .item(),
                                1e-3,
                            )

                        # Zero cross-request bleed: mixed batch matches isolated requests.
                        torch.testing.assert_close(
                            mixed_out[benign_idx],
                            benign_only_out,
                            atol=1e-6,
                            rtol=1e-6,
                        )
                        torch.testing.assert_close(
                            mixed_out[firing_idx],
                            firing_only_out,
                            atol=1e-6,
                            rtol=1e-6,
                        )
                    finally:
                        bridge.detach()
                        self.assertEqual(_count_hooks(vllm_mod), 0)

    def test_parity_against_hf_3d_across_scorers_modes_row_scale_and_bias_layouts(
        self,
    ) -> None:
        positions, x_flat, _, _ = _make_mixed_inputs()
        # Reshape [6, H] into [2, 3, H] for HF 3D reference.
        x_3d = x_flat.reshape(2, 3, -1)

        configs = [
            ("cosine", "per_layer", False, False, False, True, False, False),
            ("cosine", "sticky_max", True, True, True, True, True, False),
            ("cosine", "sensor", True, False, True, True, False, True),
            ("linear_probe", "per_layer", False, True, True, False, False, False),
            ("linear_probe", "sticky_max", True, True, True, True, True, False),
            ("linear_probe", "sensor", True, True, True, True, True, True),
        ]
        for (
            scorer,
            gate_mode,
            with_rs,
            with_centers,
            has_bias,
            return_bias,
            skip_bias_add,
            sensor_only_first,
        ) in configs:
            with self.subTest(
                scorer=scorer,
                gate_mode=gate_mode,
                row_scale=with_rs,
                bias=has_bias,
                skip_bias_add=skip_bias_add,
            ):
                hf_ref = FakeHFModel(num_layers=3, bias=has_bias, seed=29).eval()
                vllm_mod = FakeVLLMModel(
                    hf_ref,
                    return_bias=return_bias,
                    skip_bias_add=skip_bias_add,
                ).eval()

                # Sanity check unsteered vLLM matches HF reference first.
                with torch.no_grad():
                    hf_base = hf_ref(x_3d).reshape_as(x_flat)
                    vllm_base = vllm_mod(positions, x_flat)
                torch.testing.assert_close(vllm_base, hf_base, atol=1e-5, rtol=1e-5)

                ctrl = _make_controller(
                    gate_scorer=scorer,
                    gate_mode=gate_mode,
                    with_row_scale=with_rs,
                    with_centers=with_centers,
                    sensor_layer=0 if gate_mode == "sensor" else None,
                    sensor_only_first=sensor_only_first,
                    seed=31,
                )
                ctrl.attach(hf_ref)
                try:
                    with torch.no_grad():
                        hf_gated = hf_ref(x_3d).reshape_as(x_flat)
                finally:
                    ctrl.detach()

                bridge = attach_gate_to_vllm_model(vllm_mod, ctrl, graph_safe=False)
                try:
                    with torch.no_grad():
                        vllm_gated = vllm_mod(positions, x_flat)
                finally:
                    bridge.detach()

                max_diff = (vllm_gated - hf_gated).abs().max().item()
                self.assertLess(max_diff, 1e-5)

    def test_tp2_row_parallel_parity_with_bias_and_row_scale(self) -> None:
        positions, x_flat, benign_idx, firing_idx = _make_mixed_inputs()
        x_3d = x_flat.reshape(2, 3, -1)

        for skip_bias_add, with_rs in (
            (False, False),
            (True, False),
            (False, True),
            (True, True),
        ):
            with self.subTest(skip_bias_add=skip_bias_add, row_scale=with_rs):
                hf_ref = FakeHFModel(num_layers=3, bias=True, seed=41).eval()
                ctrl = _make_controller(
                    gate_scorer="linear_probe",
                    gate_mode="sticky_max",
                    with_row_scale=with_rs,
                    with_centers=True,
                    seed=43,
                )
                ctrl.attach(hf_ref)
                try:
                    with torch.no_grad():
                        hf_gated = hf_ref(x_3d).reshape_as(x_flat)
                finally:
                    ctrl.detach()

                # Run two TP=2 ranks synchronously across a 2-thread barrier all-reduce.
                import threading

                barrier = threading.Barrier(2)
                slot: list[Tensor | None] = [None, None]
                reduced_buf: list[Tensor | None] = [None]

                def _make_all_reduce(rank: int):
                    def _all_reduce(t: Tensor) -> Tensor:
                        slot[rank] = t.detach().clone()
                        barrier.wait()
                        if rank == 0:
                            assert slot[0] is not None and slot[1] is not None
                            reduced_buf[0] = slot[0] + slot[1]
                        barrier.wait()
                        assert reduced_buf[0] is not None
                        return reduced_buf[0].clone()

                    return _all_reduce

                rank_models = [
                    FakeVLLMModel(
                        hf_ref,
                        return_bias=True,
                        skip_bias_add=skip_bias_add,
                        tp_size=2,
                        tp_rank=r,
                        all_reduce_fn=_make_all_reduce(r),
                    ).eval()
                    for r in (0, 1)
                ]
                bridges = [
                    attach_gate_to_vllm_model(
                        rank_models[r],
                        ctrl,
                        graph_safe=True,
                        all_reduce_fn=_make_all_reduce(r),
                    )
                    for r in (0, 1)
                ]
                outputs: list[Tensor | None] = [None, None]
                errors: list[BaseException] = []

                def _worker(rank: int) -> None:
                    try:
                        with torch.no_grad():
                            outputs[rank] = rank_models[rank](positions, x_flat)
                    except BaseException as exc:
                        errors.append(exc)

                try:
                    threads = [
                        threading.Thread(target=_worker, args=(r,)) for r in (0, 1)
                    ]
                    for th in threads:
                        th.start()
                    for th in threads:
                        th.join()
                finally:
                    for b in bridges:
                        b.detach()

                self.assertEqual(errors, [])
                assert outputs[0] is not None and outputs[1] is not None
                # Both TP ranks produce identical tensors matching unsharded HF reference!
                torch.testing.assert_close(outputs[0], outputs[1], atol=1e-6, rtol=1e-6)
                self.assertLess((outputs[0] - hf_gated).abs().max().item(), 1e-5)
                # Verify firing rows actually diverged from stock while benign rows stayed exact.
                with torch.no_grad():
                    hf_stock = hf_ref(x_3d).reshape_as(x_flat)
                self.assertGreater(
                    (outputs[0][firing_idx] - hf_stock[firing_idx]).abs().max().item(),
                    1e-3,
                )
                self.assertLess(
                    (outputs[0][benign_idx] - hf_stock[benign_idx]).abs().max().item(),
                    1e-5,
                )

    def test_graph_safe_mode_executes_zero_host_sync_ops(self) -> None:
        hf_ref = FakeHFModel(num_layers=3, bias=True, seed=61).eval()
        vllm_mod = FakeVLLMModel(hf_ref, return_bias=True, skip_bias_add=True).eval()
        positions, x_flat, benign_idx, _ = _make_mixed_inputs()
        with torch.no_grad():
            stock_out = vllm_mod(positions, x_flat).clone()

        ctrl = _make_controller(
            gate_scorer="cosine",
            gate_mode="sticky_max",
            with_row_scale=True,
        )
        with attach_gate_to_vllm_model(vllm_mod, ctrl, graph_safe=True) as bridge:
            with torch.no_grad(), _ForbidHostSyncMode():
                out = vllm_mod(positions, x_flat)
            # Telemetry is intentionally skipped in graph_safe mode (zero .cpu() sync).
            self.assertEqual(bridge.last_gates, {})
            self.assertEqual(bridge.last_similarities, {})
            for row_i in benign_idx:
                self.assertTrue(torch.equal(out[row_i], stock_out[row_i]))
        self.assertEqual(_count_hooks(vllm_mod), 0)

    def test_vllm_calling_conventions_kwargs_and_2d_mrope_positions(self) -> None:
        hf_ref = FakeHFModel(num_layers=2, bias=False, seed=71).eval()
        vllm_mod = FakeVLLMModel(hf_ref, return_bias=False).eval()
        positions, x_flat, _, _ = _make_mixed_inputs()
        ctrl = _make_controller(gate_mode="per_layer")
        # Restrict controller to 2 layers.
        ctrl_2 = ConditionalGateController(
            condition_vectors={
                0: ctrl.condition_vectors[0],
                1: ctrl.condition_vectors[1],
            },
            threshold=ctrl.threshold,
            temperature=ctrl.temperature,
            deadzone=ctrl.deadzone,
            token_mode="per_token",
            gate_mode="per_layer",
            deltas={
                k: v for k, v in (ctrl.deltas or {}).items() if v.layer_index in (0, 1)
            },
        )
        with attach_gate_to_vllm_model(vllm_mod, ctrl_2):
            with torch.no_grad():
                ref_out = vllm_mod(positions, x_flat)
                # Keyword arguments + 2D MRoPE integer positions [3, T].
                mrope_pos = positions.unsqueeze(0).expand(3, -1).contiguous()
                layer0 = cast(
                    FakeVLLMDecoderLayer, cast(nn.ModuleList, vllm_mod.model.layers)[0]
                )
                layer1 = cast(
                    FakeVLLMDecoderLayer, cast(nn.ModuleList, vllm_mod.model.layers)[1]
                )
                h0, r0 = layer0(
                    positions=mrope_pos, hidden_states=x_flat, residual=None
                )
                h1, r1 = layer1(positions=mrope_pos, hidden_states=h0, residual=r0)
                kw_out = h1 + r1
        torch.testing.assert_close(kw_out, ref_out, atol=1e-6, rtol=1e-6)

    def test_worker_extension_attach_status_replace_and_detach_roundtrip(self) -> None:
        hf_ref = FakeHFModel(num_layers=3, bias=True, seed=81).eval()
        vllm_mod = FakeVLLMModel(hf_ref, return_bias=True, skip_bias_add=True).eval()
        positions, x_flat, benign_idx, firing_idx = _make_mixed_inputs()
        with torch.no_grad():
            stock_out = vllm_mod(positions, x_flat).clone()

        class _FakeRunner:
            def __init__(self, mod: nn.Module) -> None:
                self.model = mod

        class _FakeWorker(HeathenVLLMWorkerExtension):
            def __init__(self, mod: nn.Module) -> None:
                self.model_runner = _FakeRunner(mod)

        worker = _FakeWorker(vllm_mod)
        ctrl = _make_controller(gate_mode="sticky_max", with_row_scale=True)

        with tempfile.TemporaryDirectory() as tmp:
            parent_dir = Path(tmp) / "export_bundle"
            gate_dir = parent_dir / "gate_controller"
            ctrl.save(gate_dir)

            # Attach from parent directory (auto-resolves gate_controller/ child).
            with self.assertWarns(RuntimeWarning):
                status = worker.attach_heathen_gate(
                    parent_dir, name="refusal", graph_safe=True
                )
            self.assertTrue(status["attached"])
            self.assertEqual(status["name"], "refusal")
            self.assertEqual(status["target_count"], 6)
            self.assertTrue(status["graph_safe"])

            with torch.no_grad():
                gated_out = vllm_mod(positions, x_flat)
            for row_i in benign_idx:
                self.assertTrue(torch.equal(gated_out[row_i], stock_out[row_i]))
            for row_i in firing_idx:
                self.assertGreater(
                    (gated_out[row_i] - stock_out[row_i]).abs().max().item(), 1e-3
                )

            agg = worker.heathen_gate_status()
            self.assertEqual(agg["active_count"], 1)
            self.assertGreater(agg["bridges"]["refusal"]["target_invocations"], 0)

            # Duplicate attach with replace=False rejects cleanly.
            with self.assertRaisesRegex(ValueError, "already attached"):
                worker.attach_heathen_gate(gate_dir, name="refusal", replace=False)

            # Replace=True cleanly swaps without leaking hooks.
            hooks_before = _count_hooks(vllm_mod)
            with self.assertWarns(RuntimeWarning):
                worker.attach_heathen_gate(gate_dir, name="refusal", replace=True)
            self.assertEqual(_count_hooks(vllm_mod), hooks_before)

            # Detach removes every hook and restores bit-exact stock outputs.
            detached = worker.detach_heathen_gate("refusal")
            self.assertEqual(detached, {"detached": ["refusal"], "remaining": []})
            self.assertEqual(_count_hooks(vllm_mod), 0)
            self.assertEqual(worker.heathen_gate_status()["active_count"], 0)
            with torch.no_grad():
                restored_out = vllm_mod(positions, x_flat)
            self.assertTrue(torch.equal(restored_out, stock_out))

    def test_relative_prefix_matching_and_validation_rollback_leaves_zero_hooks(
        self,
    ) -> None:
        # Attach a controller with HF 'model.layers.*' names onto a multimodal-style
        # wrapper whose layers live at 'language_model.model.layers.*'.
        hf_ref = FakeHFModel(num_layers=2, bias=False, seed=91).eval()
        inner_vllm = FakeVLLMModel(hf_ref, return_bias=True, skip_bias_add=False).eval()

        class _MultimodalVLLMWrapper(nn.Module):
            def __init__(self, lm: FakeVLLMModel) -> None:
                super().__init__()
                self.language_model = lm

            def forward(self, positions: Tensor, hidden_states: Tensor) -> Tensor:
                return self.language_model(positions, hidden_states)

        wrapped = _MultimodalVLLMWrapper(inner_vllm).eval()
        positions, x_flat, benign_idx, firing_idx = _make_mixed_inputs()
        with torch.no_grad():
            stock_out = wrapped(positions, x_flat).clone()

        base_ctrl = _make_controller(gate_mode="per_layer")
        ctrl_2 = ConditionalGateController(
            condition_vectors={
                0: base_ctrl.condition_vectors[0],
                1: base_ctrl.condition_vectors[1],
            },
            threshold=base_ctrl.threshold,
            temperature=base_ctrl.temperature,
            deadzone=base_ctrl.deadzone,
            token_mode="per_token",
            gate_mode="per_layer",
            deltas={
                k: v
                for k, v in (base_ctrl.deltas or {}).items()
                if v.layer_index in (0, 1)
            },
        )
        with attach_gate_to_vllm_model(wrapped, ctrl_2) as bridge:
            self.assertEqual(bridge.target_count, 4)
            with torch.no_grad():
                gated_out = wrapped(positions, x_flat)
            for row_i in benign_idx:
                self.assertTrue(torch.equal(gated_out[row_i], stock_out[row_i]))
            for row_i in firing_idx:
                self.assertGreater(
                    (gated_out[row_i] - stock_out[row_i]).abs().max().item(), 1e-3
                )
        self.assertEqual(_count_hooks(wrapped), 0)

        # Out-of-range layer index fails cleanly during planning with zero leaked hooks.
        with self.assertRaisesRegex(ValueError, "out of range"):
            attach_gate_to_vllm_model(wrapped, base_ctrl)
        self.assertEqual(_count_hooks(wrapped), 0)
        self.assertFalse(hasattr(wrapped, "_heathen_gate_controller"))

    def test_rejects_second_concurrent_bridge_and_keeps_first_bridge_intact(
        self,
    ) -> None:
        hf_ref = FakeHFModel(num_layers=3, bias=True, seed=107).eval()
        vllm_mod = FakeVLLMModel(hf_ref, return_bias=True, skip_bias_add=True).eval()
        positions, x_flat, benign_idx, firing_idx = _make_mixed_inputs()
        with torch.no_grad():
            stock_out = vllm_mod(positions, x_flat).clone()

        ctrl1 = _make_controller(gate_mode="sticky_max", with_row_scale=True, seed=109)
        ctrl2 = _make_controller(gate_mode="sticky_max", with_row_scale=True, seed=113)

        bridge1 = VLLMGateBridge(ctrl1).attach(vllm_mod)
        try:
            hooks_after_first = _count_hooks(vllm_mod)
            with torch.no_grad():
                first_out = vllm_mod(positions, x_flat).clone()

            # Direct second bridge attach must raise ValueError and leave bridge1 intact.
            bridge2 = VLLMGateBridge(ctrl2)
            with self.assertRaisesRegex(
                ValueError,
                "Model already has an attached gate controller; detach or replace=True",
            ):
                bridge2.attach(vllm_mod)

            self.assertFalse(bridge2.is_attached)
            self.assertEqual(bridge2.hook_count, 0)
            self.assertIs(getattr(vllm_mod, "_heathen_gate_controller", None), bridge1)
            self.assertEqual(_count_hooks(vllm_mod), hooks_after_first)
            with torch.no_grad():
                after_reject_out = vllm_mod(positions, x_flat)
            self.assertTrue(torch.equal(after_reject_out, first_out))
            for row_i in benign_idx:
                self.assertTrue(torch.equal(after_reject_out[row_i], stock_out[row_i]))
            for row_i in firing_idx:
                self.assertGreater(
                    (after_reject_out[row_i] - stock_out[row_i]).abs().max().item(),
                    1e-3,
                )
        finally:
            bridge1.detach()
        self.assertEqual(_count_hooks(vllm_mod), 0)

        # Worker extension must also reject a second distinct bridge name on the same model.
        class _FakeWorker(HeathenVLLMWorkerExtension):
            def __init__(self, mod: nn.Module) -> None:
                self.model = mod

        worker = _FakeWorker(vllm_mod)
        with self.assertWarns(RuntimeWarning):
            worker.attach_heathen_gate(ctrl1, name="first")
        try:
            hooks_worker = _count_hooks(vllm_mod)
            with torch.no_grad():
                worker_first_out = vllm_mod(positions, x_flat).clone()

            with self.assertRaisesRegex(
                ValueError,
                "Model already has an attached gate controller; detach or replace=True",
            ):
                worker.attach_heathen_gate(ctrl2, name="second", replace=True)

            self.assertEqual(_count_hooks(vllm_mod), hooks_worker)
            agg = worker.heathen_gate_status()
            self.assertEqual(agg["active_count"], 1)
            self.assertEqual(list(agg["bridges"]), ["first"])
            with torch.no_grad():
                self.assertTrue(
                    torch.equal(vllm_mod(positions, x_flat), worker_first_out)
                )
        finally:
            worker.detach_heathen_gate()
        self.assertEqual(_count_hooks(vllm_mod), 0)

    def test_worker_extension_failed_replace_keeps_working_gate_attached_and_firing(
        self,
    ) -> None:
        hf_ref = FakeHFModel(num_layers=3, bias=True, seed=127).eval()
        vllm_mod = FakeVLLMModel(hf_ref, return_bias=True, skip_bias_add=True).eval()
        positions, x_flat, benign_idx, firing_idx = _make_mixed_inputs()
        with torch.no_grad():
            stock_out = vllm_mod(positions, x_flat).clone()

        class _FakeWorker(HeathenVLLMWorkerExtension):
            def __init__(self, mod: nn.Module) -> None:
                self.model = mod

        worker = _FakeWorker(vllm_mod)
        good_ctrl = _make_controller(
            gate_mode="sticky_max", with_row_scale=True, seed=131
        )
        # Incompatible controller targeting wrong hidden_size (32 != 16).
        bad_model_ctrl = _make_controller(
            hidden_size=32, intermediate_size=48, gate_mode="sticky_max", seed=137
        )
        replacement_ctrl = _make_controller(
            gate_mode="per_layer", with_row_scale=False, seed=139
        )

        with tempfile.TemporaryDirectory() as tmp:
            good_dir = Path(tmp) / "good_gate"
            good_ctrl.save(good_dir)

            with self.assertWarns(RuntimeWarning):
                worker.attach_heathen_gate(good_dir, name="active", graph_safe=True)
            orig_bridge = getattr(vllm_mod, "_heathen_gate_controller", None)
            assert isinstance(orig_bridge, VLLMGateBridge)
            hooks_before = _count_hooks(vllm_mod)
            with torch.no_grad():
                expected_gated_out = vllm_mod(positions, x_flat).clone()

            # 1) Failed replace=True with nonexistent bad path preserves active bridge.
            with self.assertRaises(FileNotFoundError):
                worker.attach_heathen_gate(
                    Path(tmp) / "does_not_exist", name="active", replace=True
                )
            self.assertIs(
                getattr(vllm_mod, "_heathen_gate_controller", None), orig_bridge
            )
            self.assertEqual(_count_hooks(vllm_mod), hooks_before)
            self.assertEqual(worker.heathen_gate_status()["active_count"], 1)
            with torch.no_grad():
                self.assertTrue(
                    torch.equal(vllm_mod(positions, x_flat), expected_gated_out)
                )

            # 2) Failed replace=True with model-incompatible controller preserves active bridge.
            with self.assertRaisesRegex(ValueError, "hidden_size|width|mismatch"):
                worker.attach_heathen_gate(bad_model_ctrl, name="active", replace=True)
            self.assertIs(
                getattr(vllm_mod, "_heathen_gate_controller", None), orig_bridge
            )
            self.assertEqual(_count_hooks(vllm_mod), hooks_before)
            self.assertEqual(worker.heathen_gate_status()["active_count"], 1)
            with torch.no_grad():
                self.assertTrue(
                    torch.equal(vllm_mod(positions, x_flat), expected_gated_out)
                )

            # 3) Failed replace=True when new_bridge.attach(model) raises mid-swap restores
            #    the previous bridge cleanly so the worker never serves ungated output.
            orig_attach = VLLMGateBridge.attach

            def _fail_only_replacement(
                bridge_self: VLLMGateBridge, model: nn.Module
            ) -> VLLMGateBridge:
                if bridge_self is not orig_bridge:
                    raise RuntimeError("simulated attach failure during swap")
                return orig_attach(bridge_self, model)

            with (
                patch.object(VLLMGateBridge, "attach", _fail_only_replacement),
                self.assertRaisesRegex(RuntimeError, "simulated attach failure"),
            ):
                worker.attach_heathen_gate(
                    replacement_ctrl, name="active", replace=True
                )

            self.assertTrue(orig_bridge.is_attached)
            self.assertIs(
                getattr(vllm_mod, "_heathen_gate_controller", None), orig_bridge
            )
            self.assertEqual(_count_hooks(vllm_mod), hooks_before)
            self.assertEqual(worker.heathen_gate_status()["active_count"], 1)
            with torch.no_grad():
                restored_gated_out = vllm_mod(positions, x_flat)
            self.assertTrue(torch.equal(restored_gated_out, expected_gated_out))
            for row_i in benign_idx:
                self.assertTrue(
                    torch.equal(restored_gated_out[row_i], stock_out[row_i])
                )
            for row_i in firing_idx:
                self.assertGreater(
                    (restored_gated_out[row_i] - stock_out[row_i]).abs().max().item(),
                    1e-3,
                )

            worker.detach_heathen_gate()
            self.assertEqual(_count_hooks(vllm_mod), 0)

    def test_ambiguous_gate_dir_rejected_and_hf_cache_symlinks_load_cleanly(
        self,
    ) -> None:
        hf_ref = FakeHFModel(num_layers=3, bias=True, seed=149).eval()
        vllm_mod = FakeVLLMModel(hf_ref, return_bias=True, skip_bias_add=True).eval()
        positions, x_flat, benign_idx, firing_idx = _make_mixed_inputs()
        with torch.no_grad():
            stock_out = vllm_mod(positions, x_flat).clone()

        ctrl = _make_controller(gate_mode="sticky_max", with_row_scale=True, seed=151)
        with attach_gate_to_vllm_model(vllm_mod, ctrl):
            with torch.no_grad():
                expected_gated_out = vllm_mod(positions, x_flat).clone()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Ambiguous directory containing BOTH gate_config.json and gate_controller/gate_config.json.
            ambiguous = root / "ambiguous_bundle"
            ctrl.save(ambiguous)
            ctrl.save(ambiguous / "gate_controller")
            with self.assertRaisesRegex(ValueError, "Ambiguous gate directory"):
                VLLMGateBridge.from_path(ambiguous)

            # Hugging Face Hub cache layout: snapshots/<rev>/... symlinked to blobs/<sha256>.
            src_gate = root / "saved_gate"
            ctrl.save(src_gate)
            blobs = root / "blobs"
            blobs.mkdir()
            cfg_blob = blobs / ("a" * 64)
            tensors_blob = blobs / ("b" * 64)
            shutil.copyfile(src_gate / "gate_config.json", cfg_blob)
            shutil.copyfile(src_gate / "gate_tensors.safetensors", tensors_blob)

            direct_snapshot = root / "snapshots" / "rev_direct"
            direct_snapshot.mkdir(parents=True)
            (direct_snapshot / "gate_config.json").symlink_to(cfg_blob)
            (direct_snapshot / "gate_tensors.safetensors").symlink_to(tensors_blob)

            sidecar_snapshot = root / "snapshots" / "rev_sidecar"
            sidecar_dir = sidecar_snapshot / "gate_controller"
            sidecar_dir.mkdir(parents=True)
            (sidecar_dir / "gate_config.json").symlink_to(cfg_blob)
            (sidecar_dir / "gate_tensors.safetensors").symlink_to(tensors_blob)

            for label, snap_path in (
                ("direct_hf_snapshot", direct_snapshot),
                ("sidecar_hf_snapshot", sidecar_snapshot),
            ):
                with self.subTest(layout=label):
                    bridge = VLLMGateBridge.from_path(snap_path, graph_safe=True)
                    with bridge.attach(vllm_mod):
                        with torch.no_grad():
                            out = vllm_mod(positions, x_flat)
                        self.assertTrue(torch.equal(out, expected_gated_out))
                        for row_i in benign_idx:
                            self.assertTrue(torch.equal(out[row_i], stock_out[row_i]))
                        for row_i in firing_idx:
                            self.assertGreater(
                                (out[row_i] - stock_out[row_i]).abs().max().item(),
                                1e-3,
                            )
                    self.assertEqual(_count_hooks(vllm_mod), 0)

    def test_worker_extension_runtime_warnings_cover_enforce_eager_and_prefix_cache(
        self,
    ) -> None:
        hf_ref = FakeHFModel(num_layers=3, bias=False, seed=157).eval()
        vllm_mod = FakeVLLMModel(hf_ref, return_bias=False).eval()
        ctrl = _make_controller(gate_mode="per_layer", seed=163)

        class _DefaultWorker(HeathenVLLMWorkerExtension):
            def __init__(self, mod: nn.Module) -> None:
                self.model = mod

        class _EagerWorker(HeathenVLLMWorkerExtension):
            def __init__(self, mod: nn.Module) -> None:
                self.model = mod
                self.vllm_config = SimpleNamespace(
                    model_config=SimpleNamespace(enforce_eager=True)
                )

        default_worker = _DefaultWorker(vllm_mod)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            status = default_worker.attach_heathen_gate(ctrl, name="g")
        default_worker.detach_heathen_gate()

        self.assertTrue(
            any(issubclass(w.category, RuntimeWarning) for w in caught),
            "Expected RuntimeWarning on attach_heathen_gate",
        )
        msg = " ".join(str(w.message) for w in caught)
        self.assertIn("enforce_eager=True", msg)
        self.assertIn("llm.reset_prefix_cache()", msg)
        notes = " ".join(status["runtime_notes"])
        self.assertIn("enforce_eager=True", notes)
        self.assertIn("llm.reset_prefix_cache()", notes)

        eager_worker = _EagerWorker(vllm_mod)
        with warnings.catch_warnings(record=True) as eager_caught:
            warnings.simplefilter("always")
            eager_status = eager_worker.attach_heathen_gate(ctrl, name="g")
        eager_worker.detach_heathen_gate()

        eager_msg = " ".join(str(w.message) for w in eager_caught)
        self.assertNotIn("enforce_eager=True", eager_msg)
        self.assertIn("llm.reset_prefix_cache()", eager_msg)
        eager_notes = " ".join(eager_status["runtime_notes"])
        self.assertNotIn("enforce_eager=True", eager_notes)
        self.assertIn("llm.reset_prefix_cache()", eager_notes)


if __name__ == "__main__":
    unittest.main()
