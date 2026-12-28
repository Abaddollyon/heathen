# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""CPU regressions for shared writers, independent KV streams and decode sensors."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from contextvars import Context
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import torch
from torch import Tensor, nn
from transformers import Qwen3Config, Qwen3ForCausalLM, StoppingCriteriaList

from heathen.gate_math import (
    LayerGateConfig,
    StreamingPolicy,
    advance_streaming,
    compose_gated_deltas,
)
from heathen.gate_runtime import GateStack
from heathen.modifiers.gated_lora import ConditionalGateController, GatedDeltaSpec


class _Block(nn.Module):
    def __init__(self, bias: float | None = None):
        super().__init__()
        self.proj = nn.Linear(1, 1, bias=bias is not None)
        with torch.no_grad():
            self.proj.weight.fill_(1)
            if self.proj.bias is not None and bias is not None:
                self.proj.bias.fill_(bias)

    def forward(self, hidden_states: Tensor) -> Tensor:
        return self.proj(input=hidden_states)


class _Decoder(nn.Module):
    """IDs 1..5 have positive evidence. ID 6 gives negative evidence."""

    def __init__(self, depth: int = 1, bias: float | None = None):
        super().__init__()
        self.layers = nn.ModuleList(_Block(bias) for _ in range(depth))

    def forward(
        self, input_ids: Tensor, *, fail: bool = False, **kwargs: Any
    ) -> Tensor:
        hidden = (
            input_ids
            if input_ids.ndim == 3
            else torch.where(input_ids == 6, -1.0, 1.0).unsqueeze(-1)
        )
        for block in self.layers:
            hidden = block(hidden)
        if fail:
            raise RuntimeError("model failed after sensor")
        return hidden


def _gate(
    scale: float = 1,
    delta: float = 1,
    *,
    writer: int = 0,
    **options: Any,
) -> ConditionalGateController:
    module = f"layers.{writer}.proj"
    spec = GatedDeltaSpec(
        module, writer, torch.ones(1, 1), torch.ones(1, 1), delta, torch.tensor([scale])
    )
    conditions = {writer: torch.ones(1)}
    if "sensor_layer" in options:
        conditions[options["sensor_layer"]] = torch.ones(1)
    return ConditionalGateController(
        conditions,
        threshold=0.5,
        deadzone=0.25,
        temperature=0.001,
        deltas={module: spec},
        **options,
    )


def _stream(**kwargs: Any) -> ConditionalGateController:
    return _gate(token_mode="streaming", gate_mode="sensor", **kwargs)


def _assert_bytes(a: Tensor, b: Tensor) -> None:
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    assert torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


def _hooks(model: nn.Module) -> int:
    return sum(
        len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules()
    )


class CompositionTests(unittest.TestCase):
    def test_condition_width_prefers_text_config_and_falls_back_to_root(self) -> None:
        model = _Decoder()
        stack = GateStack({"edit": _gate()})
        for valid_config in (
            SimpleNamespace(hidden_size=4, text_config=SimpleNamespace(hidden_size=1)),
            SimpleNamespace(hidden_size=4, text_config={"hidden_size": 1}),
            {"hidden_size": 4, "text_config": {"hidden_size": 1}},
        ):
            with (
                self.subTest(valid_config=valid_config),
                patch.object(model, "config", valid_config, create=True),
                stack.attach(model),
                stack.request(),
            ):
                self.assertEqual(model(torch.ones(1, 1, 1)).item(), 2)

        for config in (
            SimpleNamespace(hidden_size=1, text_config=SimpleNamespace(hidden_size=4)),
            SimpleNamespace(text_config=SimpleNamespace(hidden_size=4)),
            SimpleNamespace(hidden_size=4, text_config=SimpleNamespace()),
            SimpleNamespace(hidden_size=4),
            SimpleNamespace(hidden_size=1, text_config={"hidden_size": 4}),
            SimpleNamespace(text_config={"hidden_size": 4}),
            SimpleNamespace(hidden_size=4, text_config={}),
            {"hidden_size": 1, "text_config": {"hidden_size": 4}},
            {"hidden_size": 4, "text_config": {}},
        ):
            with (
                self.subTest(config=config),
                patch.object(model, "config", config, create=True),
                self.assertRaisesRegex(
                    ValueError, "Condition width mismatch for layer 0"
                ),
            ):
                stack.attach(model)
            self.assertEqual(_hooks(model), 0)

    def test_reverse_order_is_twelve_and_one_physical_writer(self) -> None:
        model = _Decoder()
        controllers = {"a": _gate(2, 1), "b": _gate(3, 2)}
        x = torch.ones(1, 1, 1)
        for name, result in (("a", 4), ("b", 9)):
            with controllers[name].attach(model):
                self.assertEqual(model(x).item(), result)
        for order in (controllers, dict(reversed(controllers.items()))):
            stack = GateStack(order)
            self.assertEqual(stack.gate_names, ("a", "b"))
            self.assertRegex(stack.fingerprint, r"^[0-9a-f]{16}$")
            self.assertEqual(stack.fingerprint, GateStack(controllers).fingerprint)
            with stack.attach(model), stack.request("cofire") as run:
                self.assertEqual(_hooks(model), 5)
                self.assertEqual(model(x).item(), 12)
                self.assertEqual(run.summary().fired_gates, ("a", "b"))
                self.assertEqual(run.summary().gate_count, 2)
                self.assertEqual(run.summary().max_gate, 1)
            self.assertEqual(_hooks(model), 0)
            self.assertFalse(hasattr(model, "_heathen_gate_controller"))
            self.assertEqual(run.summary().active_steps, {"a": 1, "b": 1})

    def test_fractional_dense_dynamic_oracle_bias_and_disabled_gate(self) -> None:
        model = _Decoder(bias=0.125)
        x = torch.tensor([[[1.0], [-1.0]], [[2.0], [3.0]]])
        base = model(x)
        for reverse in (False, True):
            gates = {"a": _gate(2, 1), "b": _gate(3, 2), "off": _gate(12, 100)}
            if reverse:
                gates = dict(reversed(gates.items()))
            stack = GateStack(gates, weights={"a": 0.5, "b": 0, "off": 0})
            with stack.attach(model), stack.request() as run:
                self.assertEqual(model(x)[0, 0].item() - 0.125, 2.25)
                stack.set_weight("b", 0.25)
                actual = model(x)
                expected = base.clone()
                for weight, scale, d in ((0.5, 2, 1), (0.25, 3, 2)):
                    g = (x > 0) * weight
                    single = 0.125 + (1 + g * (scale - 1)) * (base - 0.125 + g * d * x)
                    expected += single - base
                _assert_bytes(actual, expected)
                self.assertEqual(
                    run.summary().per_gate_max, {"a": 0.5, "b": 0.25, "off": 0.0}
                )
                self.assertEqual(
                    run.summary().first_fire_step, {"a": 0, "b": 1, "off": None}
                )
                self.assertEqual(run.summary().active_steps, {"a": 2, "b": 1, "off": 0})

    def test_vector_scales_independent_probes_and_zero_total_scale(self) -> None:
        model = _Decoder()
        linear = nn.Linear(2, 2)
        cast(_Block, model.layers[0]).proj = linear
        with torch.no_grad():
            linear.weight.copy_(torch.tensor([[2.0, -0.5], [0.25, 1.0]]))
            assert linear.bias is not None
            linear.bias.copy_(torch.tensor([0.75, -0.5]))
        x = torch.tensor([[[1.0, 1.0], [1.0, -1.0]], [[-1.0, 1.0], [-1.0, -1.0]]])
        base = model(x)
        expected = base.clone()
        controllers = {}
        name = "layers.0.proj"
        for idx, dial in enumerate((0.5, 0.75)):
            a = torch.tensor([[2.0, -1.0]]) + idx
            b = torch.tensor([[1.0], [0.5]]) - idx
            scale = torch.tensor([0.5 if idx == 0 else 0.0, 1.25 + idx])
            spec = GatedDeltaSpec(name, 0, a, b, 0.5, scale)
            controllers[str(idx)] = ConditionalGateController(
                {0: torch.eye(2)[idx]},
                temperature=0.001,
                deltas={name: spec},
            )
            # Dense independent changes. At [0,0,0] the two scale changes
            # sum to -1, so a divide-by-total implementation would fail.
            g = (x[..., idx : idx + 1] > 0) * dial
            delta = 0.5 * (x @ (b @ a).T)
            single = linear.bias + (1 + g * (scale - 1)) * (
                base - linear.bias + g * delta
            )
            expected += single - base
        with (
            GateStack(controllers, weights={"0": 0.5, "1": 0.75}).attach(
                model
            ) as stack,
            stack.request(),
        ):
            _assert_bytes(model(x), expected)

    def test_mixed_inactive_bytes_signed_zero_and_inactive_overflow(self) -> None:
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            original = torch.tensor([[-0.0, 0.0], [1.0, 3.0]], dtype=dtype)
            g = torch.tensor([[0.0], [1.0]])
            off = torch.zeros_like(g)
            overflow = torch.full_like(original, torch.inf)
            self.assertIs(
                compose_gated_deltas(original, None, [(off, overflow, None)]), original
            )
            actual = compose_gated_deltas(
                original,
                None,
                [
                    (g, torch.ones_like(original), None),
                    (off, overflow, None),
                    (g, torch.zeros_like(original), torch.ones(2)),
                ],
            )
            _assert_bytes(actual[:1], original[:1])
            _assert_bytes(actual[1:], original[1:] + 1)

    def test_plan_snapshots_immutable_and_no_host_telemetry_in_hooks(self) -> None:
        model = _Decoder()
        gate = _gate(2)
        stack = GateStack({"solo": gate})
        with stack.attach(model), stack.request() as run:
            gate.condition_vectors[0].zero_()
            assert gate.deltas
            gate.deltas["layers.0.proj"].lora_a.zero_()
            with patch.object(Tensor, "cpu", side_effect=AssertionError("host copy")):
                actual = model(torch.ones(1, 1, 1))
            self.assertEqual(actual.item(), 4)
            self.assertEqual(gate.last_gates, {})
            self.assertEqual(run.summary().fired_gates, ("solo",))

    def test_bad_target_sensor_and_registration_rollback(self) -> None:
        model = _Decoder(2)
        for invalid, reason in (
            (_gate(writer=2), "out of range"),
            (_gate(writer=1, gate_mode="sensor"), "earliest"),
        ):
            with self.assertRaisesRegex(ValueError, reason):
                GateStack({"a": _gate(), "b": invalid}).attach(model)
            self.assertEqual(_hooks(model), 0)
        stack = GateStack({"a": _gate()})
        with (
            patch.object(
                model.layers[0].proj,
                "register_forward_hook",
                side_effect=RuntimeError("boom"),
            ),
            self.assertRaisesRegex(RuntimeError, "boom"),
        ):
            stack.attach(model)
        self.assertEqual(_hooks(model), 0)
        with stack.attach(model):
            with self.assertRaisesRegex(ValueError, "already"):
                GateStack({"b": _gate()}).attach(model)
        for weight in (float("inf"), float("nan"), -1.0):
            with self.assertRaises(ValueError):
                stack.set_weight("a", weight)
        with self.assertRaises(KeyError):
            stack.set_weight("missing", 1.0)

    def test_load_parent_direct_duplicate_and_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            direct = _gate().save(root / "alpha" / "gate_controller")
            stream = _stream(release_low_hits=4, metadata={"trait_id": "reason"})
            v3 = stream.save(root / "beta")
            loaded = ConditionalGateController.load(v3)
            self.assertEqual(loaded.streaming_policy, stream.streaming_policy)
            self.assertEqual(loaded.metadata, stream.metadata)
            self.assertEqual(
                GateStack.load([direct.parent, v3]).gate_names, ("alpha", "reason")
            )
            self.assertEqual(
                GateStack.load([direct]).fingerprint,
                GateStack.load([direct.parent]).fingerprint,
            )
            stack = GateStack.load({"renamed": direct}, weights={"renamed": 0.5})
            model = _Decoder()
            with stack.attach(model), stack.request():
                self.assertEqual(model(torch.ones(1, 1, 1)).item(), 1.5)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                GateStack.load([direct, direct.parent])
            cfg = v3 / "gate_config.json"
            self.assertEqual(json.loads(cfg.read_text())["version"], "3")
            (v3 / "gate_tensors.safetensors").write_bytes(b"torn")
            with self.assertRaisesRegex(ValueError, "digest"):
                GateStack.load([v3])
            cfg.write_text('{"version":"1","version":"2"}')
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                GateStack.load([v3])

    def test_loader_rejects_late_sensor_and_invalid_tensor_inventory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            early = _gate().save(root / "early")
            late = _gate(writer=1, gate_mode="sensor").save(root / "late")
            with self.assertRaisesRegex(ValueError, "earliest"):
                GateStack.load([early, late])
            cfg = early / "gate_config.json"
            original = json.loads(cfg.read_text())
            delta = original["deltas"][0]
            for bad in (
                {"threshold": True},
                {"deltas": [delta, {**delta, "module_name": "other"}]},
                {"deltas": [{**delta, "layer_index": 0.5}]},
                {"layers": {"00": original["layers"]["0"]}},
            ):
                cfg.write_text(json.dumps({**original, **bad}))
                with self.assertRaises(ValueError):
                    GateStack.load([early])
            from safetensors.torch import load_file, save_file

            cfg.write_text(json.dumps(original))
            tensors = early / "gate_tensors.safetensors"
            save_file({**load_file(tensors), "unused": torch.ones(1)}, tensors)
            with self.assertRaisesRegex(ValueError, "Unexpected tensors"):
                GateStack.load([early])

    def test_hub_snapshot_links_digest_and_ambiguous_parent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            blobs = _stream().save(root / "blobs")
            snapshot = root / "snapshots" / "rev"
            child = snapshot / "gate_controller"
            child.mkdir(parents=True)
            for blob in blobs.iterdir():
                (child / blob.name).symlink_to(f"../../../blobs/{blob.name}")
            self.assertEqual(GateStack.load([snapshot]).gate_names, ("rev",))
            (blobs / "gate_tensors.safetensors").write_bytes(b"torn")
            with self.assertRaisesRegex(ValueError, "digest"):
                GateStack.load([child])
            (snapshot / "gate_config.json").symlink_to("../../blobs/gate_config.json")
            (child / "gate_config.json").unlink()
            for loader in (GateStack.load, ConditionalGateController.load):
                with self.assertRaisesRegex(ValueError, "Ambiguous"):
                    loader(cast(Any, snapshot))

    def test_detach_and_request_entry_are_mutually_exclusive(self) -> None:
        model = _Decoder()
        stack = GateStack({"solo": _gate()}).attach(model)
        run = stack.request()
        with run:
            with self.assertRaisesRegex(RuntimeError, "during"):
                stack.detach()
        # Pause teardown after its active-count check. A new request must not
        # enter against a partially unhooked model.
        started = threading.Event()
        attempted = threading.Event()
        entered = threading.Event()
        errors: list[str] = []
        handle = stack._handles[0]
        remove = handle.remove

        def delayed_remove() -> None:
            started.set()
            attempted.wait(timeout=2)
            entered.wait(timeout=0.1)
            remove()

        def request() -> None:
            started.wait(timeout=2)
            attempted.set()
            try:
                with stack.request():
                    entered.set()
            except RuntimeError as exc:
                errors.append(str(exc))

        thread = threading.Thread(target=request)
        thread.start()
        with patch.object(handle, "remove", delayed_remove):
            stack.detach()
        thread.join(timeout=2)
        self.assertFalse(thread.is_alive())
        self.assertFalse(entered.is_set())
        self.assertEqual(errors, ["Attach GateStack before entering a request"])
        self.assertEqual(_hooks(model), 0)


class CachedQwenTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        config = Qwen3Config(
            vocab_size=48,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=64,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=None,
        )
        config._attn_implementation = "eager"
        self.model = Qwen3ForCausalLM(config).eval()
        self.a = torch.tensor([[1, 8, 9]])
        self.b = torch.tensor([[1, 8, 7]])
        self.next_id = torch.tensor([[36]])

    def _stack(self, mode: str) -> GateStack:
        name = "model.layers.0.self_attn.o_proj"
        spec = GatedDeltaSpec(name, 0, torch.ones(1, 16), torch.arange(16)[:, None])
        vector = cast(Tensor, self.model.get_input_embeddings().weight)[9]
        gate = ConditionalGateController(
            {0: vector},
            threshold=0.999,
            deadzone=0.994,
            temperature=0.01,
            token_mode=cast(Any, mode),
            gate_mode="sensor" if mode == "streaming" else "sticky_max",
            deltas={name: spec},
        )
        return GateStack({"edit": gate})

    @torch.inference_mode()
    def test_interleaved_prefills_reuse_only_their_own_latches_and_kv(self) -> None:
        model = self.model
        stack = self._stack("last_prompt_token")

        def consume(past: Any) -> Tensor:
            return model(
                input_ids=self.next_id, past_key_values=past, use_cache=True
            ).logits

        def other_request() -> None:
            with stack.request("B") as b:
                model(input_ids=self.b, use_cache=True)
                self.assertEqual(b.summary().fired_gates, ())

        with stack.attach(model):
            with stack.request("isolated"):
                reference = consume(
                    model(input_ids=self.a, use_cache=True).past_key_values
                )
            with stack.request("A") as a:
                own_kv = model(input_ids=self.a, use_cache=True).past_key_values
                with (
                    self.assertRaisesRegex(RuntimeError, "Nested"),
                    stack.request("nested"),
                ):
                    pass
                Context().run(other_request)
                _assert_bytes(consume(own_kv), reference)
            self.assertEqual(a.request_id, "A")
            self.assertEqual(a.summary().active_steps, {"edit": 2})
            self.assertAlmostEqual(a.summary().max_gate, 0.5249774, places=4)
            # Force only the decode gate off, preserving A's edited prefill KV.
            with stack.request("negative-control"):
                past = model(input_ids=self.a, use_cache=True).past_key_values
                stack.set_weight("edit", 0)
                self.assertGreater((consume(past) - reference).abs().max().item(), 0.1)
                stack.set_weight("edit", 1)
            with stack.request("cold") as cold:
                cold_result = consume(
                    model(input_ids=self.b, use_cache=True).past_key_values
                )
                self.assertFalse(torch.equal(cold_result, reference))
                self.assertEqual(cold.summary().active_steps, {"edit": 0})

    @torch.inference_mode()
    def test_prompt_teacher_forcing_and_old_kv_are_not_decode_replay(self) -> None:
        model = self.model
        stock = model(input_ids=self.a, use_cache=True)
        unedited = model(
            input_ids=self.next_id,
            past_key_values=stock.past_key_values,
            use_cache=True,
        )
        with self._stack("per_token").attach(model) as stack, stack.request() as run:
            past = model(input_ids=self.a, use_cache=True).past_key_values
            replay = model(input_ids=self.next_id, past_key_values=past, use_cache=True)
            self.assertEqual(run.summary().active_steps["edit"], 1)
            # Even with a zero current gate, downstream KV retains the prefill edit.
            self.assertGreater(
                (unedited.logits - replay.logits).abs().max().item(), 1e-4
            )
        with self._stack("last_prompt_token").attach(model) as stack:
            with stack.request():
                cached = model(input_ids=self.a, use_cache=True).logits[:, -1]
            with stack.request() as forced:
                full = model(
                    input_ids=torch.cat([self.a, self.next_id], dim=1), use_cache=False
                )
                self.assertEqual(forced.summary().fired_gates, ())
                self.assertGreater(
                    (cached - full.logits[:, -2]).abs().max().item(), 0.1
                )

    @torch.inference_mode()
    def test_greedy_mixed_batch_every_inactive_raw_logit_matches_stock(self) -> None:
        model = cast(Any, self.model)
        ids = torch.tensor([[0, 1, 7], [1, 8, 9]])
        kwargs = {
            "input_ids": ids,
            "attention_mask": ids.ne(0).long(),
            "max_new_tokens": 4,
            "use_cache": True,
            "do_sample": False,
            "return_dict_in_generate": True,
            "output_logits": True,
        }
        stock = model.generate(**kwargs)
        for mode, count in (
            ("last_prompt_token", 4),
            ("per_token", 1),
            ("streaming", 0),
        ):
            stack = self._stack(mode)
            with stack.attach(model), stack.request(prompt_lengths=[2, 3]) as run:
                stop = stack.make_stopping_criteria(run, [])
                result = model.generate(
                    **kwargs, stopping_criteria=StoppingCriteriaList([stop])
                )
            self.assertEqual(len(result.logits), 4)
            for raw, actual in zip(stock.logits, result.logits, strict=True):
                _assert_bytes(raw[0], actual[0])
                if mode == "streaming":
                    _assert_bytes(raw, actual)
            if count:
                self.assertFalse(torch.equal(stock.logits[0][1], result.logits[0][1]))
            self.assertEqual(run.summary().active_steps["edit"], count)

    @torch.inference_mode()
    def test_multi_chunk_non_streaming_request_resets_finished_across_prefills(
        self,
    ) -> None:
        model = cast(Any, self.model)
        chunk1 = torch.tensor([[0, 1, 7], [1, 8, 9]])
        chunk2 = torch.tensor([[1, 8, 9]])

        def _gen_kwargs(ids: Tensor) -> dict[str, Any]:
            return {
                "input_ids": ids,
                "attention_mask": ids.ne(0).long(),
                "max_new_tokens": 2,
                "use_cache": True,
                "do_sample": False,
                "return_dict_in_generate": True,
                "output_logits": True,
            }

        for mode in ("last_prompt_token", "per_token"):
            with self.subTest(mode=mode):
                stack = self._stack(mode)
                with stack.attach(model):
                    # Single-chunk reference for chunk2.
                    with stack.request("solo"):
                        solo = model.generate(**_gen_kwargs(chunk2))
                    # Multi-chunk inside ONE request: chunk1 marks every row finished,
                    # then chunk2 runs with a different batch size (2 -> 1).
                    with stack.request("multi") as run:
                        stop1 = stack.make_stopping_criteria(run, [])
                        model.generate(
                            **_gen_kwargs(chunk1),
                            stopping_criteria=StoppingCriteriaList([stop1]),
                        )
                        # Simulate chunk 1 having finished every row before chunk 2 begins.
                        run._record_finished(
                            torch.ones(
                                len(chunk1), dtype=torch.bool, device=chunk1.device
                            )
                        )
                        stop2 = stack.make_stopping_criteria(run, [])
                        multi = model.generate(
                            **_gen_kwargs(chunk2),
                            stopping_criteria=StoppingCriteriaList([stop2]),
                        )
                    for ref, got in zip(solo.logits, multi.logits, strict=True):
                        _assert_bytes(ref, got)
                    self.assertIn("edit", run.summary().fired_gates)


class StreamingTests(unittest.TestCase):
    def test_hold_policy_round_trip_and_legacy_default(self) -> None:
        self.assertFalse(StreamingPolicy().hold_after_phase_close)
        for hold in (False, True):
            policy = StreamingPolicy(
                ema_alpha=0.5,
                trigger_hits=3,
                release_low_hits=2,
                phase_mode="inside_think",
                hold_after_phase_close=hold,
            )
            data = json.loads(json.dumps(policy.to_dict()))
            self.assertIs(data["hold_after_phase_close"], hold)
            self.assertEqual(StreamingPolicy.from_dict(data), policy)
            del data["hold_after_phase_close"]
            self.assertEqual(
                StreamingPolicy.from_dict(data),
                replace(policy, hold_after_phase_close=False),
            )
        for invalid in (1, "false", None):
            with (
                self.subTest(invalid=invalid),
                self.assertRaisesRegex(TypeError, "hold_after_phase_close"),
            ):
                StreamingPolicy.from_dict({"hold_after_phase_close": invalid})

    def test_phase_close_hold_is_opt_in_and_clears_per_row_on_eos(self) -> None:
        model = _Decoder()
        for hold in (False, True):
            gate = _stream(
                phase_mode="inside_think",
                metadata={"phase_open_ids": [2], "phase_close_ids": [3]},
                ema_alpha=1.0,
                trigger_hits=1,
                release_low_hits=1,
            )
            gate.streaming_policy = replace(
                gate.streaming_policy, hold_after_phase_close=hold
            )
            stack = GateStack({"late": gate})
            with self.subTest(hold=hold), stack.attach(model), stack.request() as run:
                stop = stack.make_stopping_criteria(run, {7})
                # Only the first two rows end their prompt inside <think>.
                model(torch.tensor([[2], [2], [1]]))
                amplitude = 2 if hold else 1
                for step, (token, expected) in enumerate(
                    (
                        (1, [2, 2, 1]),
                        (3, [amplitude, amplitude, 1]),  # </think>
                        (6, [-amplitude, -amplitude, -1]),  # outside, no low hit
                        (1, [amplitude, amplitude, 1]),
                    ),
                    start=1,
                ):
                    out = model(torch.full((3, 1), token), cache_position=[step])
                    self.assertEqual(out.flatten().tolist(), expected)

                eos = torch.tensor([[7], [1], [1]])
                self.assertEqual(stop(eos).tolist(), [True, False, False])
                out = model(eos, cache_position=[5])
                self.assertEqual(out.flatten().tolist(), [1, amplitude, 1])
                # Check the latch itself, independent of the final output mask.
                assert run._scratch is not None
                state = run._scratch.streaming["late"]
                self.assertEqual(state.held.tolist(), [0, int(hold), 0])
                self.assertEqual(state.initialized.tolist(), [False, hold, False])
                self.assertEqual(run.summary().active_steps["late"], 5 if hold else 1)

    def test_hold_pauses_sensing_and_only_eligible_lows_release(self) -> None:
        policy = StreamingPolicy(
            ema_alpha=0.5,
            trigger_hits=2,
            release_low_hits=2,
            hold_after_phase_close=True,
        )
        config = LayerGateConfig(threshold=0.5, temperature=0.001, deadzone=0.25)
        both = torch.tensor([True, True])
        first = torch.tensor([True, False])
        high = torch.ones(2)
        state = advance_streaming(high, both, None, policy, config)
        state = advance_streaming(high, first, state, policy, config)
        state = advance_streaming(-high, first, state, policy, config)
        # Row 0 has one low hit, row 1 is one high hit short of triggering.
        for scores in (-high, high):
            state = advance_streaming(scores, ~both, state, policy, config, live=both)
            self.assertEqual(state.ema.tolist(), [0.0, 1.0])
            self.assertEqual(state.high.tolist(), [0, 1])
            self.assertEqual(state.low.tolist(), [1, 0])
            self.assertEqual(state.held.tolist(), [1, 0])
        state = advance_streaming(
            torch.tensor([-1.0, 1.0]), both, state, policy, config
        )
        self.assertEqual(state.held.tolist(), [0, 1])
        self.assertEqual(state.initialized.tolist(), [False, True])

    def test_saved_phase_whitespace_replaces_qwen_defaults_and_allows_override(
        self,
    ) -> None:
        model = _Decoder()
        ids = torch.tensor([[2, 8], [2, 198]])
        next_ids = torch.ones(2, 1, dtype=torch.long)
        tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: [9])
        markers = {"phase_open_ids": [2], "phase_close_ids": [3]}
        for whitespace, expected in (([8], [2, 1]), ([], [1, 1]), (None, [1, 2])):
            metadata = dict(markers)
            if whitespace is not None:
                metadata["phase_whitespace_ids"] = whitespace
            gate = _stream(phase_mode="inside_think", trigger_hits=1, metadata=metadata)
            with (
                self.subTest(whitespace=whitespace),
                tempfile.TemporaryDirectory() as tmp,
            ):
                stack = GateStack.load([gate.save(Path(tmp) / "late")])
                with stack.attach(model):
                    for run, outputs in (
                        (stack.request(), expected),
                        (
                            stack.request(tokenizer=tokenizer),
                            expected if whitespace is not None else [1, 1],
                        ),
                        (
                            stack.request(
                                phase_whitespace_ids=[8, 198], tokenizer=tokenizer
                            ),
                            [2, 2],
                        ),
                    ):
                        with run:
                            model(ids)
                            out = model(next_ids, cache_position=[2])
                            self.assertEqual(out.flatten().tolist(), outputs)

    def test_invalid_or_conflicting_phase_whitespace_rejected_before_hooks(
        self,
    ) -> None:
        model = _Decoder()

        def gate(ids: Any) -> ConditionalGateController:
            return _stream(
                phase_mode="inside_think", metadata={"phase_whitespace_ids": ids}
            )

        for invalid in ([-1], [True], [1.5], ["8"], [1 << 63], [1 << 80], 8, None):
            with (
                self.subTest(ids=invalid),
                self.assertRaisesRegex(ValueError, "non-negative"),
            ):
                GateStack({"late": gate(invalid)}).attach(model)
            self.assertEqual(_hooks(model), 0)
        for bad_marker in ([1 << 63], [1 << 80], [1.5], ["2"], [True], 2):
            with (
                self.subTest(bad_marker=bad_marker),
                self.assertRaisesRegex(ValueError, "non-negative"),
            ):
                GateStack(
                    {
                        "late": _stream(
                            phase_mode="inside_think",
                            metadata={
                                "phase_open_ids": bad_marker,
                                "phase_close_ids": [3],
                            },
                        )
                    }
                ).attach(model)
            self.assertEqual(_hooks(model), 0)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            GateStack({"a": gate([8]), "b": gate([9])}).attach(model)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            GateStack({"a": gate([]), "b": gate([9])}).attach(model)
        self.assertEqual(_hooks(model), 0)

    def test_request_tokenizer_whitespace_filters_prefix_and_empty_blocks_qwen(
        self,
    ) -> None:
        model = _Decoder()
        next_ids = torch.ones(2, 1, dtype=torch.long)

        # 1) SentencePiece-like tokenizer: multi-token " " and bare prefix decode ""
        # must NOT be accepted as whitespace, while single-token "\n" and "\t" are.
        sp_map = {
            "<think>": [2],
            "</think>": [3],
            " ": [29871, 259],
            "\n": [13],
            "\t": [12],
            "\n\n": [13, 13],
            "  ": [29871],
            "\r\n": [14, 13],
        }
        sp_decode = {12: "\t", 13: "\n", 14: "\r", 259: " ", 29871: ""}
        sp_tok = SimpleNamespace(
            unk_token_id=0,
            encode=lambda text, add_special_tokens=False: sp_map.get(text, []),
            decode=lambda ids, **_kw: "".join(sp_decode.get(i, "") for i in ids),
        )
        legacy_gate = _stream(
            phase_mode="inside_think",
            trigger_hits=1,
            metadata={"phase_open_ids": [2], "phase_close_ids": [3]},
        )
        with GateStack({"late": legacy_gate}).attach(model) as stack:
            # Row 0 ends with [2, 13] (real newline) -> active; row 1 ends with
            # [2, 29871] (SentencePiece prefix) -> inactive.
            with stack.request(tokenizer=sp_tok):
                model(torch.tensor([[2, 13], [2, 29871]]))
                out = model(next_ids, cache_position=[2])
                self.assertEqual(out.flatten().tolist(), [2, 1])

            # 2) Tokenizer with merged "  " (258) and "\r\n" (259) tokens works.
            merged_map = {
                " ": [220],
                "\n": [198],
                "\t": [197],
                "\n\n": [271],
                "  ": [258],
                "\r\n": [259],
            }
            merged_decode = {v[0]: k for k, v in merged_map.items()}
            merged_tok = SimpleNamespace(
                unk_token_id=0,
                encode=lambda text, add_special_tokens=False: merged_map.get(text, []),
                decode=lambda ids, **_kw: "".join(merged_decode[i] for i in ids),
            )
            with stack.request(tokenizer=merged_tok):
                model(torch.tensor([[2, 258], [2, 259]]))
                out = model(next_ids, cache_position=[2])
                self.assertEqual(out.flatten().tolist(), [2, 2])

            # 3) WordLevel tokenizer with empty whitespace resolution does NOT fall
            # back to _QWEN_WHITESPACE (198).
            empty_tok = SimpleNamespace(
                unk_token_id=0,
                encode=lambda _text, add_special_tokens=False: [],
                decode=lambda _ids, **_kw: "",
            )
            with stack.request(tokenizer=empty_tok):
                model(torch.tensor([[2, 198], [1, 2]]))
                out = model(next_ids, cache_position=[2])
                self.assertEqual(out.flatten().tolist(), [1, 2])

        # 4) Explicit empty metadata phase_whitespace_ids=[] survives save/load and
        # prevents _QWEN_WHITESPACE fallback even without a tokenizer.
        empty_meta_gate = _stream(
            phase_mode="inside_think",
            trigger_hits=1,
            metadata={
                "phase_open_ids": [2],
                "phase_close_ids": [3],
                "phase_whitespace_ids": [],
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            reloaded = GateStack.load([empty_meta_gate.save(Path(tmp) / "empty_ws")])
            with reloaded.attach(model), reloaded.request():
                model(torch.tensor([[2, 198], [1, 2]]))
                out = model(next_ids, cache_position=[2])
                self.assertEqual(out.flatten().tolist(), [1, 2])

        # 5) Int64 bounds rejected in request() too, max int64 accepted.
        with GateStack({"late": legacy_gate}).attach(model) as stack:
            with self.assertRaisesRegex(ValueError, "non-negative"):
                stack.request(phase_whitespace_ids=[1 << 63])
            with stack.request(phase_whitespace_ids=[(1 << 63) - 1]):
                model(torch.tensor([[2, 198], [1, 2]]))
                out = model(next_ids, cache_position=[2])
                self.assertEqual(out.flatten().tolist(), [1, 2])

    def test_split_open_duplicate_opener_single_close_and_template_prefill(
        self,
    ) -> None:
        model = _Decoder(depth=2)
        stack = GateStack(
            {"late": _stream(phase_mode="inside_think", sensor_layer=0, writer=1)}
        )
        with stack.attach(model):
            with self.assertRaisesRegex(RuntimeError, "request"):
                model(torch.tensor([[1]]))
            with self.assertRaisesRegex(ValueError, "phase_open_ids"), stack.request():
                pass
            with stack.request(phase_open_ids=[2, 3], phase_close_ids=[4, 5]) as run:
                ids = torch.tensor([[2, 3, 1], [1, 2, 3]])
                _assert_bytes(model(ids), torch.ones(2, 3, 1))
                # Historical opener is ignored in row 0. Row 1 ends at a template opener.
                steps = [
                    (1, [1, 1]),
                    (1, [1, 2]),
                    (2, [1, 2]),
                    (3, [1, 2]),
                    (1, [2, 2]),
                    (4, [2, 2]),
                    (5, [1, 1]),
                    (4, [1, 1]),
                    (5, [1, 1]),
                    (1, [1, 1]),
                    (2, [1, 1]),
                    (3, [1, 1]),
                    (1, [2, 2]),
                ]
                for i, (token, expected) in enumerate(steps, start=1):
                    actual = model(torch.full((2, 1), token), cache_position=[i + 2])
                    self.assertEqual(
                        actual.flatten().tolist(), expected, f"decode step {i}"
                    )
            self.assertEqual(run.summary().first_fire_step, {"late": 2})
            self.assertEqual(run.summary().active_steps, {"late": 6})
            self.assertIsNone(run._scratch)
            self.assertEqual(
                json.loads(json.dumps(run.summary().to_dict()))["fired_gates"], ["late"]
            )

    def test_saved_thought_markers_and_prompt_cartridge_share_one_sensor_block(
        self,
    ) -> None:
        gate = _stream(
            phase_mode="inside_think",
            metadata={"phase_open_ids": [2], "phase_close_ids": [3]},
        )
        model = _Decoder()
        with tempfile.TemporaryDirectory() as tmp:
            late = gate.save(Path(tmp) / "late")
            prompt = _gate(token_mode="last_prompt_token", gate_mode="sticky_max").save(
                Path(tmp) / "prompt"
            )
            stack = GateStack.load([prompt, late])
            self.assertFalse(stack.has_phase_markers)
            with stack.attach(model), stack.request() as run:
                self.assertTrue(stack.has_phase_markers)
                with self.assertRaises(AttributeError):
                    cast(Any, stack).has_phase_markers = False
                self.assertEqual(_hooks(model), 5)
                self.assertEqual(model(torch.tensor([[2]])).item(), 2)
                self.assertEqual(
                    model(torch.tensor([[1]]), cache_position=[1]).item(), 2
                )
                self.assertEqual(
                    model(torch.tensor([[1]]), cache_position=[2]).item(), 3
                )
                self.assertEqual(
                    model(torch.tensor([[3]]), cache_position=[3]).item(), 2
                )
                self.assertEqual(
                    run.summary().first_fire_step, {"late": 2, "prompt": 0}
                )
                self.assertEqual(run.summary().active_steps, {"late": 1, "prompt": 4})
            self.assertFalse(stack.has_phase_markers)

    def test_thought_suffix_ignores_only_trailing_whitespace(self) -> None:
        model = _Decoder()
        gate = _stream(phase_mode="inside_think", trigger_hits=1)
        stack = GateStack({"late": gate})
        ids = torch.tensor(
            [
                [1, 2, 3, 198, 220],  # opener, newline, space
                [1, 2, 3, 1, 198],  # quoted opener followed by content
                [1, 2, 3, 4, 198],  # closed in the prompt
                [1, 1, 2, 3, 271],  # opener, double newline
            ]
        )
        with (
            stack.attach(model),
            stack.request(phase_open_ids=[2, 3], phase_close_ids=[4]),
        ):
            self.assertFalse(stack.has_phase_markers)
            model(ids)
            out = model(torch.ones(4, 1, dtype=torch.long), cache_position=[5])
            self.assertEqual(out.flatten().tolist(), [2, 1, 1, 2])

    def test_nonfinite_scores_reset_only_affected_rows_and_recover(self) -> None:
        gate = _stream()
        eligible = torch.ones(4, dtype=torch.bool)
        valid = torch.ones(4)
        state = None
        for scores, expected in (
            (valid, [0, 0, 0, 0]),
            (valid, [1, 1, 1, 1]),
            (
                torch.tensor([float("nan"), float("inf"), -float("inf"), 1]),
                [0, 0, 0, 1],
            ),
            (valid, [0, 0, 0, 1]),
            (valid, [1, 1, 1, 1]),
        ):
            state = advance_streaming(
                scores, eligible, state, gate.streaming_policy, gate.layer_configs[0]
            )
            self.assertTrue(torch.isfinite(state.ema).all())
            self.assertEqual(state.held.tolist(), expected)

    def test_hold_nonfinite_scores_fail_closed_and_keyword_signature_works(
        self,
    ) -> None:
        policy = StreamingPolicy(
            ema_alpha=1.0,
            trigger_hits=2,
            release_low_hits=1,
            phase_mode="inside_think",
            hold_after_phase_close=True,
        )
        cfg = LayerGateConfig(threshold=0.5, temperature=0.001, deadzone=0.25)
        all_true = torch.ones(4, dtype=torch.bool)
        all_false = torch.zeros(4, dtype=torch.bool)
        ones = torch.ones(4)

        # Legacy keyword argument names score= and cfg= must remain supported.
        s1 = advance_streaming(
            score=ones, eligible=all_true, state=None, policy=policy, cfg=cfg
        )
        self.assertEqual(s1.high.tolist(), [1, 1, 1, 1])
        self.assertEqual(s1.held.tolist(), [0, 0, 0, 0])

        # Non-finite score during active streak must reset affected rows (not preserve high=1).
        s2 = advance_streaming(
            score=torch.tensor([float("nan"), float("inf"), -float("inf"), 1.0]),
            eligible=all_true,
            state=s1,
            policy=policy,
            cfg=cfg,
            live=all_true,
        )
        self.assertEqual(s2.high.tolist(), [0, 0, 0, 2])
        self.assertEqual(s2.low.tolist(), [0, 0, 0, 0])
        self.assertEqual(s2.ema.tolist(), [0.0, 0.0, 0.0, 1.0])
        self.assertEqual(s2.held.tolist(), [0.0, 0.0, 0.0, 1.0])
        self.assertEqual(s2.initialized.tolist(), [False, False, False, True])

        # Next finite high score starts row 0..2 at high=1 (no premature latch!).
        s3 = advance_streaming(
            score=ones,
            eligible=all_true,
            state=s2,
            policy=policy,
            cfg=cfg,
            live=all_true,
        )
        self.assertEqual(s3.high.tolist(), [1, 1, 1, 3])
        self.assertEqual(s3.held.tolist(), [0.0, 0.0, 0.0, 1.0])

        # Latch all four rows, then close phase: finite scores pause & hold,
        # while non-finite scores fail closed even when ~eligible & live!
        latched = advance_streaming(
            score=ones,
            eligible=all_true,
            state=s3,
            policy=policy,
            cfg=cfg,
            live=all_true,
        )
        self.assertEqual(latched.held.tolist(), [1.0, 1.0, 1.0, 1.0])

        after_close = advance_streaming(
            score=torch.tensor([-1.0, 1.0, float("nan"), float("inf")]),
            eligible=all_false,
            state=latched,
            policy=policy,
            cfg=cfg,
            live=all_true,
        )
        self.assertEqual(after_close.held.tolist(), [1.0, 1.0, 0.0, 0.0])
        self.assertEqual(after_close.ema.tolist(), [1.0, 1.0, 0.0, 0.0])
        self.assertEqual(after_close.high.tolist(), [2, 2, 0, 0])
        self.assertEqual(after_close.low.tolist(), [0, 0, 0, 0])
        self.assertEqual(after_close.initialized.tolist(), [True, True, False, False])

        # Row 0 finishes (~live) -> clears; row 1 remains live & held until release.
        eos_step = advance_streaming(
            score=ones,
            eligible=all_false,
            state=after_close,
            policy=policy,
            cfg=cfg,
            live=torch.tensor([False, True, True, True]),
        )
        self.assertEqual(eos_step.held.tolist(), [0.0, 1.0, 0.0, 0.0])
        released = advance_streaming(
            score=-ones,
            eligible=all_true,
            state=eos_step,
            policy=policy,
            cfg=cfg,
            live=torch.tensor([False, True, True, True]),
        )
        self.assertEqual(released.held.tolist(), [0.0, 0.0, 0.0, 0.0])

        # End-to-end decoder check: inf hidden state mid-streak prevents premature edit.
        model = _Decoder()
        gate = _stream(
            phase_mode="always",
            ema_alpha=1.0,
            trigger_hits=2,
        )
        gate.streaming_policy = replace(
            gate.streaming_policy, hold_after_phase_close=True
        )
        with GateStack({"late": gate}).attach(model) as stack, stack.request():
            model(torch.tensor([[1]]))
            self.assertEqual(model(torch.tensor([[1]]), cache_position=[1]).item(), 1.0)
            # Inject an infinite score by patching probe.score for step 2 only.
            assert stack._plan is not None
            probe = stack._plan.layers[0][1][0]
            with patch.object(
                type(probe),
                "score",
                return_value=torch.tensor([float("inf")]),
            ):
                self.assertEqual(
                    model(torch.tensor([[1]]), cache_position=[2]).item(), 1.0
                )
            # Step 3 finite positive must NOT trigger on first post-reset hit.
            self.assertEqual(model(torch.tensor([[1]]), cache_position=[3]).item(), 1.0)
            # Step 4 second consecutive finite positive DOES trigger.
            self.assertEqual(model(torch.tensor([[1]]), cache_position=[4]).item(), 2.0)

    def test_ema_release_after_four_consecutive_lows_and_new_turn(self) -> None:
        model = _Decoder()
        high, low = torch.tensor([[1]]), torch.tensor([[6]])
        for release in (4, None):
            stack = GateStack({"late": _stream(release_low_hits=release)})
            with stack.attach(model):
                with stack.request() as run:
                    self.assertEqual(model(high).item(), 1)
                    self.assertEqual(model(high, cache_position=[1]).item(), 1)
                    self.assertEqual(model(high, cache_position=[2]).item(), 2)
                    # EMA from +1 is .5, .125, -.15625, -.367..., -.525...
                    # Only the last four are at/below the .25 deadzone.
                    outputs = [
                        model(low, cache_position=[step]).item() for step in range(3, 8)
                    ]
                    self.assertEqual(outputs[:4], [-2.0] * 4)
                    self.assertEqual(outputs[-1], -1 if release else -2)
                    self.assertEqual(
                        model(high, cache_position=[8]).item(), 1 if release else 2
                    )
                    self.assertEqual(model(high, cache_position=[9]).item(), 2)
                    self.assertEqual(run.summary().first_fire_step["late"], 2)
                with stack.request() as fresh:
                    self.assertEqual(model(high).item(), 1)
                    self.assertEqual(model(high, cache_position=[1]).item(), 1)
                    self.assertEqual(fresh.summary().fired_gates, ())

    def test_signed_probe_ema_reset_and_hold_max_amplitude(self) -> None:
        model = _Decoder()
        name = "layers.0.proj"
        gate = ConditionalGateController(
            {0: torch.ones(1)},
            threshold=0.4,
            temperature=0.1,
            deadzone=0.2,
            gate_mode="sensor",
            token_mode="streaming",
            gate_scorer="linear_probe",
            deltas={name: GatedDeltaSpec(name, 0, torch.ones(1, 1), torch.ones(1, 1))},
        )
        with gate.attach(model), gate.request() as run:
            model(torch.tensor([[1, 1]]))
            # tanh(1) * (1, .5, .625, .71875, .7890625, .341796875)
            # The second score breaks the streak. The sixth cannot reduce the latch.
            outputs = [
                model(torch.tensor([[token]]), cache_position=[i]).abs().item()
                for i, token in enumerate((1, 6, 1, 1, 1, 6), start=2)
            ]
            self.assertEqual(outputs[:3], [1, 1, 1])
            peak = torch.sigmoid(
                (torch.tanh(torch.tensor(1.0)) * 0.7890625 - 0.4) / 0.1
            )
            self.assertGreater(outputs[4], outputs[3])
            self.assertAlmostEqual(outputs[4], 1 + peak.item(), places=6)
            self.assertEqual(outputs[5], outputs[4])
            self.assertEqual(run.summary().first_fire_step["default"], 4)

    def test_per_row_eos_pad_cancel_and_error_cleanup(self) -> None:
        model = _Decoder()
        stack = GateStack({"late": _stream()})
        ids = torch.tensor([[1], [1]])
        event = threading.Event()
        with stack.attach(model):
            with stack.request("cancel") as run:
                stop = stack.make_stopping_criteria(run, {0, 7}, cancel_event=event)
                model(ids)
                self.assertEqual(stop(ids, None).tolist(), [False, False])
                model(ids, cache_position=[1])
                self.assertEqual(
                    stop(torch.tensor([[7], [1]]), None).tolist(), [True, False]
                )
                # The first row is finished, even when PAD and EOS coincide.
                actual = model(torch.tensor([[0], [1]]), cache_position=[2])
                self.assertEqual(actual.flatten().tolist(), [1, 2])
                self.assertEqual(stop(ids, None).tolist(), [True, False])
                event.set()
                self.assertEqual(stop(ids, None).tolist(), [True, True])
                self.assertEqual(
                    model(ids, cache_position=[3]).flatten().tolist(), [1, 1]
                )
            self.assertIsNone(run._scratch)
            with self.assertRaisesRegex(RuntimeError, "active"):
                stop(ids, None)
            self.assertEqual(run.summary().active_steps["late"], 1)
            with (
                self.assertRaisesRegex(RuntimeError, "model failed"),
                stack.request("error") as failed,
            ):
                model(ids)
                model(ids, cache_position=[1])
                model(ids, cache_position=[2], fail=True)
            self.assertIsNone(failed._scratch)
            self.assertFalse(failed.summary().fired_gates)
            with stack.request("retry") as retry:
                model(ids)
                model(ids, cache_position=[1])
                self.assertFalse(retry.summary().fired_gates)
            self.assertEqual(_hooks(model), 5)
        self.assertEqual(_hooks(model), 0)

    def test_reject_unsupported_streams_and_reset_after_pre_hook_error(self) -> None:
        model = _Decoder()
        ids = torch.tensor([[1, 2]])
        with GateStack({"late": _stream()}).attach(model) as stack:
            for kwargs in (
                {"cache_position": [3]},
                {"use_cache": False},
                {"num_beams": 2},
                {"attention_mask": torch.tensor([[1, 0]])},
                {"attention_mask": torch.tensor([[0, 0]])},
            ):
                with (
                    self.subTest(kwargs=kwargs),
                    self.assertRaises(ValueError),
                    stack.request(),
                ):
                    model(ids, **kwargs)
            with (
                self.assertRaisesRegex(ValueError, "prompt_lengths"),
                stack.request(prompt_lengths=[1, 2]),
            ):
                model(ids)
            for suffix in (ids, ids.T):
                with self.assertRaisesRegex(ValueError, "fixed batch"), stack.request():
                    model(ids)
                    model(suffix, cache_position=[2])
            with stack.request() as run:
                self.assertEqual(model(ids).flatten().tolist(), [1, 1])
                self.assertFalse(run.summary().fired_gates)


if __name__ == "__main__":
    unittest.main()
