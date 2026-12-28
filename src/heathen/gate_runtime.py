# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Compiled gate hooks shared by resident stacks and individual controllers."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import threading
from collections.abc import Mapping, Sequence
from contextvars import ContextVar, Token
from copy import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self, cast
from uuid import uuid4

import torch
import torch.nn.functional as F
from peft import PeftModel
from peft.tuners.lora.layer import LoraLayer
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from heathen.arch import get_decoder_layers
from heathen.gate_math import (
    GatedDeltaSpec,
    GateMode,
    GateScorer,
    LayerGateConfig,
    StreamingPolicy,
    StreamingState,
    TokenMode,
    _broadcast_gate,
    _last_unmasked,
    advance_streaming,
    compose_gated_deltas,
    compute_cosine_similarity,
    compute_gate,
    compute_linear_probe_score,
    scale_rows,
)

if TYPE_CHECKING:
    from heathen.modifiers.gated_lora import ConditionalGateController


def _forward_arguments(
    module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> dict[str, Any]:
    if len(args) < 2:
        return kwargs
    # Some decoder implementations pass the mask and cache positionally.
    positional = inspect.signature(module.forward).bind_partial(*args).arguments
    return {**positional, **kwargs}


def _is_decode(kwargs: Mapping[str, Any]) -> bool | None:
    position = kwargs.get("cache_position")
    if position is not None:
        positions = torch.as_tensor(position).flatten()
        return bool(positions.numel()) and int(positions[0]) > 0
    if (
        "cache" not in kwargs
        and "past_key_values" not in kwargs
        and "past_key_value" not in kwargs
    ):
        return None
    past = (
        kwargs["cache"]
        if "cache" in kwargs
        else kwargs.get("past_key_values", kwargs.get("past_key_value"))
    )
    if past is None:
        return False
    if hasattr(past, "get_seq_length"):
        return int(past.get_seq_length()) > 0
    if isinstance(past, (list, tuple)):
        if not past:
            return False
        key = past[0]
        if isinstance(key, (list, tuple)):
            if not key:
                return False
            key = key[0]
        if isinstance(key, Tensor):
            return key.shape[-2] > 0
    return bool(past)


@dataclass(frozen=True)
class GateSummary:
    """Bounded telemetry. Step zero is prefill, step one the first consumed token."""

    fired_gates: tuple[str, ...]
    max_gate: float
    per_gate_max: dict[str, float]
    first_fire_step: dict[str, int | None]
    active_steps: dict[str, int]
    gate_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _Probe:
    name: str
    layer: int
    bank: Tensor
    center: Tensor | None
    bias: float
    config: LayerGateConfig
    scorer: GateScorer
    mode: GateMode
    tokens: TokenMode
    sensor: int | None
    policy: StreamingPolicy

    def score(self, hidden: Tensor) -> Tensor:
        if self.scorer == "linear_probe":
            return compute_linear_probe_score(
                hidden, self.bank, bias=self.bias, center=self.center
            )
        return compute_cosine_similarity(hidden, self.bank, center=self.center)


@dataclass(frozen=True)
class _Writer:
    name: str
    spec: GatedDeltaSpec
    adapter: str
    peft: bool


@dataclass(frozen=True)
class _Plan:
    root: nn.Module
    layers: tuple[tuple[nn.Module, tuple[_Probe, ...]], ...]
    writers: tuple[tuple[nn.Module, tuple[_Writer, ...]], ...]
    streaming: bool
    inside_think: bool
    prompt: bool
    phase_open_ids: tuple[int, ...]
    phase_close_ids: tuple[int, ...]
    phase_whitespace_ids: tuple[int, ...] | None


_MAX_TOKEN_ID = (1 << 63) - 1


def _ids(values: Sequence[int] | None) -> tuple[int, ...]:
    if values is None:
        return ()
    if isinstance(values, bytes):
        raise TypeError(
            "Phase tags require a sequence of non-negative 64-bit integer token IDs"
        )
    try:
        ids = tuple(values)
    except TypeError as exc:
        raise ValueError(
            "Phase tags require a sequence of non-negative 64-bit integer token IDs"
        ) from exc
    if any(
        type(token) is not int or token < 0 or token > _MAX_TOKEN_ID for token in ids
    ):
        raise ValueError("Phase tags require non-negative 64-bit integer token IDs")
    return ids


def _config_attr(obj: Any, name: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def _config_hidden_size(config: Any) -> Any:
    if config is None:
        return None
    text_cfg = _config_attr(config, "text_config")
    width = _config_attr(text_cfg, "hidden_size") if text_cfg is not None else None
    if width is None:
        width = _config_attr(config, "hidden_size")
    return width


def gate_row_peaks(gate: Tensor, mask: Tensor | None = None) -> Tensor:
    """Reduce a gate to one value per row, excluding masked prefill columns."""
    if mask is not None and gate.shape[:2] == mask.shape:
        valid = mask.to(device=gate.device, dtype=torch.bool)
        if gate.ndim == 3:
            valid = valid.unsqueeze(-1)
        gate = gate.masked_fill(~valid, 0)
    return gate.reshape(len(gate), -1).amax(-1)


# Raw Qwen token streams can arrive without a tokenizer (tab, LF, space, double LF).
_QWEN_WHITESPACE = (197, 198, 220, 271)


class _Phase:
    """A bounded suffix matcher. Never scan quoted tags in the chat history."""

    def __init__(
        self,
        ids: Tensor,
        opening: tuple[int, ...],
        closing: tuple[int, ...],
        whitespace: tuple[int, ...] | None = None,
        mask: Tensor | None = None,
    ):
        self.open = ids.new_tensor(opening)
        self.close = ids.new_tensor(closing)
        self.tail = ids.new_full((len(ids), max(len(opening), len(closing))), -1)
        # Match only the final non-whitespace suffix, never an earlier opener.
        if whitespace is None:
            whitespace = _QWEN_WHITESPACE
        whitespace = tuple(t for t in whitespace if t not in (opening[-1], closing[-1]))
        valid = ~torch.isin(ids, ids.new_tensor(whitespace))
        if mask is not None:
            valid &= mask.bool()
        positions = torch.arange(ids.size(1), device=ids.device)
        end = torch.where(valid, positions + 1, 0).amax(-1, keepdim=True)
        indices = end + torch.arange(-len(opening), 0, device=ids.device)
        columns = indices.clamp_min(0)
        matches = ids.gather(1, columns) == self.open
        if mask is not None:
            matches &= mask.bool().gather(1, columns)
        self.active = ((indices >= 0) & matches).all(-1)

    def consume(self, token: Tensor, live: Tensor) -> None:
        self.tail = torch.cat((self.tail[:, 1:], token[:, None]), dim=1)
        opened = (self.tail[:, -len(self.open) :] == self.open).all(-1)
        closed = (self.tail[:, -len(self.close) :] == self.close).all(-1)
        self.active = live & (self.active | opened) & ~closed
        # A completed delimiter cannot also be the prefix of the next one.
        self.tail = torch.where((opened | closed | ~live)[:, None], -1, self.tail)


class _Scratch:
    """Exclusively owned by one generation, including its forward-local state."""

    def __init__(self) -> None:
        self.step = 0
        self.finished: Tensor | None = None
        self.phase: _Phase | None = None
        self.latched: dict[tuple[str, int], Tensor] = {}
        self.streaming: dict[str, StreamingState] = {}
        self.stats: dict[str, tuple[Tensor, Tensor, Tensor]] = {}
        self.mask: Tensor | None = None
        self.decode: bool | None = None
        self.running: dict[str, Tensor] = {}
        self.current: dict[str, Tensor] = {}
        self.maxima: dict[str, Tensor] = {}
        self.fired_rows: Tensor | None = None

    def end_forward(self) -> None:
        self.mask = self.decode = None
        self.running.clear()
        self.current.clear()
        self.maxima.clear()

    def commit(self) -> None:
        self.fired_rows = None
        for name, rows in self.maxima.items():
            fired_rows = rows > 0
            if self.fired_rows is None:
                self.fired_rows = fired_rows
            else:
                self.fired_rows |= fired_rows.to(self.fired_rows.device)
            peak = rows.amax()
            fired = peak != 0
            if name in self.stats:
                high, first, count = self.stats[name]
                peak = torch.maximum(high, peak)
                first = torch.where(fired & (first < 0), self.step, first)
                count = count + fired.long()
            else:
                first = torch.where(fired, self.step, -1)
                count = fired.long()
            self.stats[name] = peak, first, count
        self.step += 1
        self.end_forward()


class GateRun:
    """Bind in the generation thread for the entire prefill and decode."""

    def __init__(
        self,
        stack: GateStack,
        request_id: str | None,
        prompt_lengths: Sequence[int] | None,
        opening: tuple[int, ...],
        closing: tuple[int, ...],
        whitespace: tuple[int, ...] | None = None,
    ):
        self.request_id = request_id if request_id is not None else uuid4().hex
        self._stack = stack
        self._lengths = tuple(prompt_lengths) if prompt_lengths is not None else None
        if self._lengths is not None and (
            not self._lengths
            or any(type(n) is not int or n <= 0 for n in self._lengths)
        ):
            raise ValueError("prompt_lengths must be positive for every row")
        self._open, self._close = opening, closing
        self._whitespace = whitespace
        self._token: Token[GateRun | None] | None = None
        self._scratch: _Scratch | None = None
        self._summary: GateSummary | None = None
        self._failed = False

    def __enter__(self) -> Self:
        with self._stack._lock:
            if self._token is not None or self._summary is not None:
                raise RuntimeError("GateRun is single use")
            if self._stack._bound.get() is not None:
                raise RuntimeError(
                    "Nested gate requests on one model are not supported"
                )
            plan = self._stack._plan
            if plan is None:
                raise RuntimeError("Attach GateStack before entering a request")
            if not self._open and not self._close:
                self._open, self._close = plan.phase_open_ids, plan.phase_close_ids
            if self._whitespace is None:
                self._whitespace = plan.phase_whitespace_ids
            if plan.inside_think and (
                not self._open or not self._close or self._open == self._close
            ):
                raise ValueError(
                    "inside_think requires distinct phase_open_ids and phase_close_ids"
                )
            self._scratch = _Scratch()
            self._token = self._stack._bound.set(self)
            self._stack._active += 1
        return self

    def __exit__(self, *_exc: object) -> None:
        assert self._token is not None
        try:
            self._summary = self.summary()
        finally:
            self._scratch = None
            self._lengths = None
            self._open = self._close = ()
            self._stack._bound.reset(self._token)
            self._token = None
            with self._stack._lock:
                self._stack._active -= 1

    @property
    def fired_rows(self) -> Tensor | None:
        """Device-side firing flags for the last completed forward of this run."""
        return self._scratch.fired_rows if self._scratch is not None else None

    def summary(self) -> GateSummary:
        if self._summary is not None:
            return self._summary
        stats = self._scratch.stats if self._scratch is not None else {}
        maxima, first, counts = {}, {}, {}
        for name in self._stack.gate_names:
            if name in stats:
                peak, onset, steps = stats[name]
                maxima[name] = float(peak)
                index = int(onset)
                first[name] = index if index >= 0 else None
                counts[name] = int(steps)
            else:
                maxima[name], first[name], counts[name] = 0.0, None, 0
        return GateSummary(
            tuple(n for n, v in maxima.items() if v),
            max(maxima.values()),
            maxima,
            first,
            counts,
            len(maxima),
        )

    def _begin_stream(
        self, ids: Tensor, arguments: Mapping[str, Any], inside_think: bool
    ) -> None:
        state = self._scratch
        assert state is not None
        if (
            ids.ndim != 2
            or not ids.numel()
            or ids.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Streaming requires nonempty [batch, tokens] input_ids")
        if torch.compiler.is_compiling() or arguments.get("use_cache") is False:
            raise ValueError("Streaming requires eager cached decoding")
        if (
            arguments.get("num_beams", 1) != 1
            or arguments.get("num_return_sequences", 1) != 1
        ):
            raise ValueError("Streaming requires one sequence per row, without beams")
        if state.step == 0:
            if state.decode:
                raise ValueError("Streaming requires a full prefill with a fresh cache")
            mask = state.mask
            if mask is not None:
                if mask.shape != ids.shape:
                    raise ValueError(
                        "Streaming prefill needs the original 2-D attention mask"
                    )
                valid = mask.bool()
                if not valid[:, -1].all() or (valid[:, :-1] & ~valid[:, 1:]).any():
                    raise ValueError("Streaming requires nonempty, left-padded rows")
            if self._lengths is not None:
                if len(self._lengths) != len(ids) or max(self._lengths) > ids.size(1):
                    raise ValueError("prompt_lengths must match the full prefill batch")
                if mask is not None and not torch.equal(
                    mask.bool().sum(-1),
                    mask.new_tensor(self._lengths, dtype=torch.long),
                ):
                    raise ValueError("prompt_lengths disagree with attention mask")
            state.finished = ids.new_zeros(len(ids), dtype=torch.bool)
            if inside_think:
                state.phase = _Phase(
                    ids, self._open, self._close, self._whitespace, mask
                )
        else:
            assert state.finished is not None
            if ids.shape != (len(state.finished), 1) or state.decode is False:
                raise ValueError(
                    "Streaming requires one cached token per fixed batch row"
                )
            state.decode = True
            if state.phase is not None:
                state.phase.consume(ids[:, 0], ~state.finished)

    def _record_finished(self, done: Tensor) -> Tensor:
        state = self._scratch
        if state is None or self._failed or self._stack._bound.get() is not self:
            raise RuntimeError("Stopping criteria require their active gate request")
        if state.finished is not None:
            if state.finished.shape != done.shape:
                raise ValueError("Stopping criteria batch changed")
            done = done | state.finished.to(done.device)
        state.finished = done
        return done


def _controller_dir(path: Path) -> Path:
    if path.is_symlink():
        raise ValueError(f"Gate controller path is a symbolic link: {path}")
    child = path / "gate_controller"
    if not child.is_dir():
        return path
    if (path / "gate_config.json").is_file():
        raise ValueError(f"Ambiguous gate controller path {path}")
    if child.is_symlink():
        raise ValueError(f"Gate controller path is a symbolic link: {child}")
    return child


def _device(module: nn.Module) -> torch.device:
    param = next(module.parameters(), None)
    if param is None or param.is_meta:
        return torch.device("cpu")
    return param.device


def _copy_tensor(tensor: Tensor, device: torch.device) -> Tensor:
    # First attachment may itself be inside inference_mode().
    with torch.inference_mode(False):
        return tensor.detach().to(device=device, dtype=torch.float32, copy=True)


def _validate_sensor_order(
    controllers: Mapping[str, ConditionalGateController], earliest: int
) -> None:
    if any(
        c.sensor_layer is not None and c.sensor_layer > earliest
        for c in controllers.values()
    ):
        raise ValueError("Each sensor must run at or before the earliest stack writer")


class GateStack:
    """One validated, deterministic hook plan per base. Bind requests around generate()."""

    def __init__(
        self,
        controllers: Mapping[str, ConditionalGateController],
        *,
        weights: Mapping[str, float] | None = None,
    ):
        if not controllers or any(
            not isinstance(n, str) or not n.strip() for n in controllers
        ):
            raise ValueError("Expected at least one named gate controller")
        self._controllers = dict(sorted(controllers.items()))
        self._weights = dict.fromkeys(self._controllers, 1.0)
        for name, weight in (weights or {}).items():
            self.set_weight(name, weight)
        identity = [
            (
                name,
                c.schema_version,
                c.threshold,
                c.deadzone,
                c.token_mode,
                c.gate_mode,
                c.sensor_layer,
                c.gate_scorer,
                c.streaming_policy.to_dict(),
                [(i, asdict(cfg)) for i, cfg in sorted(c.layer_configs.items())],
            )
            for name, c in self._controllers.items()
        ]
        self._fingerprint = hashlib.sha256(
            json.dumps(identity, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()[:16]
        self._bound: ContextVar[GateRun | None] = ContextVar("gate_run", default=None)
        self._lock = threading.Lock()
        self._active = 0
        self._plan: _Plan | None = None
        self._handles: list[RemovableHandle] = []
        self._direct: ConditionalGateController | None = None
        self._legacy = _Scratch()

    @classmethod
    def load(
        cls,
        paths: Sequence[Path | str] | Mapping[str, Path | str],
        *,
        weights: Mapping[str, float] | None = None,
    ) -> Self:
        from heathen.modifiers.gated_lora import ConditionalGateController

        controllers: dict[str, ConditionalGateController] = {}
        if isinstance(paths, (str, Path)):
            paths = [paths]
        entries = (
            paths.items() if isinstance(paths, Mapping) else ((None, p) for p in paths)
        )
        for name, raw in entries:
            path = Path(raw)
            controller = ConditionalGateController.load(path)
            if name is None:
                base = path.parent if path.name == "gate_controller" else path
                name = controller.metadata.get("trait_id") or base.resolve().name
            if not isinstance(name, str) or not name.strip() or name in controllers:
                raise ValueError(f"Invalid or duplicate gate name {name!r}")
            controllers[name] = controller
        if controllers:
            _validate_sensor_order(
                controllers,
                min(
                    spec.layer_index
                    for c in controllers.values()
                    for spec in (c.deltas or {}).values()
                ),
            )
        return cls(controllers, weights=weights)

    @property
    def gate_names(self) -> tuple[str, ...]:
        return tuple(self._controllers)

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    @property
    def hook_count(self) -> int:
        return len(self._handles)

    @property
    def has_phase_markers(self) -> bool:
        plan = self._plan
        return bool(plan and plan.phase_open_ids and plan.phase_close_ids)

    @property
    def streaming(self) -> bool:
        plan = self._plan
        return plan is not None and plan.streaming

    @property
    def current_run(self) -> GateRun | None:
        return self._bound.get()

    def set_weight(self, name: str, weight: float) -> None:
        if name not in self._controllers:
            raise KeyError(name)
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (float, int))
            or not math.isfinite(weight)
            or weight < 0
        ):
            raise ValueError("Gate weight must be non-negative and finite")
        self._weights[name] = float(weight)

    def request(
        self,
        request_id: str | None = None,
        *,
        prompt_lengths: Sequence[int] | None = None,
        phase_open_ids: Sequence[int] | None = None,
        phase_close_ids: Sequence[int] | None = None,
        phase_whitespace_ids: Sequence[int] | None = None,
        tokenizer: Any = None,
    ) -> GateRun:
        """Bind one stream, preferring explicit or saved markers over tokenizer defaults.

        Whitespace precedence is request, saved metadata, tokenizer, then Qwen.
        """
        plan = self._plan
        if (
            plan is not None
            and plan.inside_think
            and callable(getattr(tokenizer, "encode", None))
        ):
            if (
                phase_open_ids is None
                and phase_close_ids is None
                and not self.has_phase_markers
            ):
                phase_open_ids = tokenizer.encode("<think>", add_special_tokens=False)
                phase_close_ids = tokenizer.encode("</think>", add_special_tokens=False)
            if phase_whitespace_ids is None and plan.phase_whitespace_ids is None:
                from heathen.harvest import resolve_whitespace_token_ids

                phase_whitespace_ids = resolve_whitespace_token_ids(tokenizer)
        return GateRun(
            self,
            request_id,
            prompt_lengths,
            _ids(phase_open_ids),
            _ids(phase_close_ids),
            _ids(phase_whitespace_ids) if phase_whitespace_ids is not None else None,
        )

    def make_stopping_criteria(
        self,
        run: GateRun,
        eos_token_ids: set[int] | Sequence[int],
        *,
        cancel_event: threading.Event | None = None,
    ) -> Any:
        from transformers import StoppingCriteria

        if run._stack is not self:
            raise ValueError("GateRun belongs to another stack")
        eos = tuple(sorted(set(eos_token_ids)))

        class _Recorder(StoppingCriteria):
            def __call__(
                self, input_ids: Tensor, scores: Tensor | None = None, **kwargs: Any
            ) -> Tensor:
                last = input_ids[:, -1]
                done = torch.zeros_like(last, dtype=torch.bool)
                if cancel_event is not None and cancel_event.is_set():
                    done.fill_(True)
                else:
                    for token in eos:
                        done = done | (last == token)
                return run._record_finished(done)

        return _Recorder()

    def attach(self, model: Any) -> Self:
        self._attach(model)
        return self

    def _attach(
        self,
        model: Any,
        *,
        direct: ConditionalGateController | None = None,
        target_modules: Mapping[int, Sequence[str]] | None = None,
        allow_adapter_mismatch: bool = False,
    ) -> None:
        if self._plan is not None:
            raise RuntimeError("GateStack is already attached")
        plan, snapshots = self._compile(
            model, direct, target_modules, allow_adapter_mismatch
        )
        self._plan = plan
        self._direct = direct
        root = plan.root
        try:
            self._handles.append(
                root.register_forward_pre_hook(self._begin, with_kwargs=True)
            )
            self._handles.append(
                root.register_forward_hook(self._end, always_call=True)
            )
            for layer, probes in plan.layers:
                self._hook_layer(layer, probes)
            for module, writers in plan.writers:
                self._hook_writer(module, writers)
            cast(Any, root)._heathen_gate_controller = (
                direct if direct is not None else self
            )
            if direct is not None:
                direct._snapshots = snapshots
        except BaseException:
            self.detach()
            raise

    def _compile(
        self,
        model: Any,
        direct: ConditionalGateController | None,
        target_modules: Mapping[int, Sequence[str]] | None,
        allow_adapter_mismatch: bool,
    ) -> tuple[_Plan, list[GatedDeltaSpec]]:
        """Validate all targets and freeze device factors before installing any hook."""
        inner = next(iter(self._controllers.values()))._unwrap_model(model)
        root = inner.get_base_model() if isinstance(inner, PeftModel) else inner
        if getattr(root, "_heathen_gate_controller", None) is not None:
            raise ValueError("Model already has an attached gate controller")
        layers = get_decoder_layers(cast(Any, inner))
        if direct is None:
            if getattr(model, "get_active_row_scales", dict)():
                raise ValueError("Cannot stack gates over active row scales")
            for mod in inner.modules():
                if isinstance(mod, LoraLayer):
                    raise TypeError(
                        "GateStack needs a plain base. Attach a single PEFT controller directly."
                    )
                if any(
                    type(h).__name__ == "_StandaloneRowScaleHook"
                    or getattr(h, "__name__", "") == "_row_scale_hook"
                    for h in mod._forward_hooks.values()
                ):
                    raise ValueError("Cannot stack gates over an active row scale")
        probes: dict[int, list[_Probe]] = {}
        writers: dict[nn.Module, list[_Writer]] = {}
        snapshots: list[GatedDeltaSpec] = []
        markers: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
        whitespace: tuple[int, ...] | None = None
        config = getattr(root, "config", None)
        width = _config_hidden_size(config)
        for name, controller in self._controllers.items():
            if (
                controller.token_mode == "streaming"
                and controller.streaming_policy.phase_mode == "inside_think"
            ):
                opening = _ids(controller.metadata.get("phase_open_ids"))
                closing = _ids(controller.metadata.get("phase_close_ids"))
                if opening or closing:
                    if not opening or not closing or opening == closing:
                        raise ValueError("Invalid phase markers in gate metadata")
                    markers.add((opening, closing))
                if "phase_whitespace_ids" in controller.metadata:
                    raw = controller.metadata["phase_whitespace_ids"]
                    if not isinstance(raw, (list, tuple)):
                        raise ValueError(
                            "phase_whitespace_ids requires a sequence of non-negative integer token IDs"
                        )
                    ids = _ids(raw)
                    if whitespace is not None and set(whitespace) != set(ids):
                        raise ValueError(
                            "Incompatible phase_whitespace_ids across gates"
                        )
                    whitespace = ids
            if len(markers) > 1:
                raise ValueError("Incompatible thought phase markers across gates")
            for key, attr in (
                ("base_id", "name_or_path"),
                ("revision", "_commit_hash"),
                ("architecture", "model_type"),
            ):
                expected = controller.metadata.get(key)
                actual = getattr(config, attr, None)
                if expected and actual and expected != actual:
                    raise ValueError(f"Gate {name!r} {key} mismatch")
            if direct is None:
                # A fitted PEFT controller can have only snapshots, like save().
                if controller._snapshots:
                    controller = copy(controller)
                    controller.deltas = {
                        spec.module_name: spec for spec in controller._snapshots
                    }
                if not controller.deltas:
                    raise ValueError(f"Gate {name!r} has no standalone deltas")
            targets = controller._plan_targets(
                model, inner, layers, target_modules, allow_adapter_mismatch
            )
            for idx, bank in controller.condition_vectors.items():
                if width is not None and bank.shape[1] != width:
                    raise ValueError(f"Condition width mismatch for layer {idx}")
                device = _device(layers[idx])
                center = controller.condition_centers.get(idx)
                probes.setdefault(idx, []).append(
                    _Probe(
                        name,
                        idx,
                        _copy_tensor(bank, device),
                        _copy_tensor(center, device) if center is not None else None,
                        controller.probe_biases.get(idx, 0.0),
                        controller.layer_configs[idx],
                        controller.gate_scorer,
                        controller.gate_mode,
                        controller.token_mode,
                        controller.sensor_layer,
                        controller.streaming_policy,
                    )
                )
            for module, spec, peft in targets:
                if direct is None and not isinstance(module, nn.Linear):
                    raise ValueError(
                        f"Unsupported gate writer {spec.module_name!r}, expected nn.Linear"
                    )
                device = _device(module)
                factors = GatedDeltaSpec(
                    spec.module_name,
                    spec.layer_index,
                    # PEFT computes its live delta. Only row scales need a device copy.
                    spec.lora_a if peft else _copy_tensor(spec.lora_a, device),
                    spec.lora_b if peft else _copy_tensor(spec.lora_b, device),
                    spec.scaling,
                    _copy_tensor(spec.row_scale, device)
                    if spec.row_scale is not None
                    else None,
                )
                writers.setdefault(module, []).append(
                    _Writer(name, factors, controller.adapter_name, peft)
                )
                snapshots.append(spec)
        _validate_sensor_order(self._controllers, min(s.layer_index for s in snapshots))
        if len({id(layers[i]) for i in probes}) != len(probes):
            raise ValueError("Ambiguous shared decoder layers")
        policies = [
            c.streaming_policy
            for c in self._controllers.values()
            if c.token_mode == "streaming"
        ]
        plan = _Plan(
            root,
            tuple((layers[i], tuple(probes[i])) for i in sorted(probes)),
            tuple((mod, tuple(group)) for mod, group in writers.items()),
            bool(policies),
            any(p.phase_mode == "inside_think" for p in policies),
            any(
                c.token_mode == "last_prompt_token" for c in self._controllers.values()
            ),
            *next(iter(markers), ((), ())),
            whitespace,
        )
        return plan, snapshots

    def detach(self) -> None:
        with self._lock:
            if self._active:
                raise RuntimeError("Cannot detach during a gate request")
            for handle in self._handles:
                handle.remove()
            self._handles.clear()
            if self._plan is not None:
                root = self._plan.root
                if getattr(root, "_heathen_gate_controller", None) is (
                    self._direct or self
                ):
                    delattr(root, "_heathen_gate_controller")
            self._plan = self._direct = None
            self._legacy = _Scratch()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.detach()

    def _state(self) -> _Scratch:
        run = self._bound.get()
        if run is None:
            if self._plan is not None and self._plan.streaming:
                raise RuntimeError("Streaming requires an active stack.request()")
            return self._legacy
        if run._scratch is None or run._failed:
            raise RuntimeError("Gate request is closed or failed")
        return run._scratch

    def _begin(
        self, module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        plan = self._plan
        assert plan is not None
        state = self._state()
        state.end_forward()
        arguments = _forward_arguments(module, args, kwargs)
        state.mask = arguments.get("attention_mask")
        state.decode = _is_decode(arguments)
        if plan.streaming:
            run = self._bound.get()
            assert run is not None
            ids = arguments.get("input_ids", args[0] if args else None)
            if not isinstance(ids, Tensor):
                raise ValueError("Streaming requires input_ids")
            run._begin_stream(ids, arguments, plan.inside_think)
        if not state.decode:
            state.latched.clear()
            if not plan.streaming:
                state.finished = None
            state.decode = False

    def _end(self, module: nn.Module, args: tuple[Any, ...], output: Any) -> None:
        run = self._bound.get()
        if run is None:
            self._legacy.end_forward()
        elif run._scratch is not None:
            if output is None:
                run._failed = True
                run._scratch.end_forward()
            else:
                run._scratch.commit()

    @staticmethod
    def _gate(
        state: _Scratch,
        probe: _Probe,
        hidden: Tensor,
        layer: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[Tensor, Tensor | None]:
        name = probe.name
        running = state.running.get(name)
        if probe.mode == "sensor" and probe.layer != probe.sensor:
            if running is None:
                raise RuntimeError(
                    f"Sensor layer {probe.sensor} did not execute before layer {probe.layer}"
                )
            return running.to(hidden.device), None

        if probe.tokens == "streaming":
            if hidden.ndim != 3:
                raise ValueError("Streaming requires batched hidden states")
            if not state.step:
                return hidden.new_zeros((len(hidden), 1, 1), dtype=torch.float32), None
            if name in state.streaming and running is not None:
                raise RuntimeError("Streaming sensor ran twice in one decode step")
            assert state.finished is not None
            live = (~state.finished).to(hidden.device)
            eligible = live
            if probe.policy.phase_mode == "inside_think":
                assert state.phase is not None
                eligible = live & state.phase.active.to(hidden.device)
            score = probe.score(hidden[:, 0])
            updated = advance_streaming(
                score,
                eligible,
                state.streaming.get(name),
                probe.policy,
                probe.config,
                live=live,
            )
            state.streaming[name] = updated
            return updated.held[:, None, None], score

        key = name, probe.layer
        prompt = probe.tokens == "last_prompt_token"
        if prompt:
            arguments = (
                _forward_arguments(layer, args, kwargs)
                if state.decode is None or state.mask is None
                else kwargs
            )
            decode = state.decode if state.decode is not None else _is_decode(arguments)
            latch = state.latched.get(key)
            if (
                decode
                and hidden.shape[-2] == 1
                and latch is not None
                and latch.shape[:-2] == hidden.shape[:-2]
            ):
                return latch.to(hidden.device), None
            mask = (
                state.mask
                if state.mask is not None
                else arguments.get("attention_mask")
            )
            hidden = _last_unmasked(hidden, mask)
        score = probe.score(hidden)
        cfg = probe.config
        gate = compute_gate(
            score,
            threshold=cfg.threshold,
            temperature=cfg.temperature,
            deadzone=cfg.deadzone,
        ).unsqueeze(-1)
        if prompt:
            gate = gate.unsqueeze(-1)
        return gate, score

    def _hook_layer(self, layer: nn.Module, probes: tuple[_Probe, ...]) -> None:
        assert self._plan is not None
        first = layer is self._plan.layers[0][0]
        last = layer is self._plan.layers[-1][0]

        @torch.no_grad()
        def pre(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hidden = args[0] if args else kwargs.get("hidden_states")
            state = self._state()
            if first and state.decode is None:
                # A legacy call to the inner decoder can bypass the root hooks.
                state.running.clear()
            for probe in probes:
                name, idx = probe.name, probe.layer
                if (
                    not isinstance(hidden, Tensor)
                    or hidden.ndim not in (2, 3)
                    or hidden.size(-1) != probe.bank.size(1)
                ):
                    raise ValueError(f"Invalid hidden states for condition layer {idx}")
                gate, score = self._gate(state, probe, hidden, mod, args, kwargs)
                running = state.running.get(name)
                if (
                    probe.mode == "sticky_max"
                    and running is not None
                    and running.shape == gate.shape
                ):
                    gate = torch.maximum(gate, running.to(gate.device))
                if probe.mode != "per_layer":
                    state.running[name] = gate
                if probe.tokens == "last_prompt_token":
                    state.latched[name, idx] = gate
                if state.finished is not None:
                    gate = torch.where(
                        state.finished.to(gate.device)[:, None, None], 0.0, gate
                    )
                weight = self._weights[name]
                if weight != 1.0:
                    gate = gate * weight
                # These cases are known on the host. Skip the low-rank
                # projections even on CUDA without reading a tensor scalar.
                if weight != 0 and not (probe.tokens == "streaming" and not state.step):
                    state.current[name] = gate.expand(*hidden.shape[:-1], 1)
                if self._bound.get() is not None:
                    mask = (
                        state.mask
                        if probe.tokens == "per_token" and not state.decode
                        else None
                    )
                    peak = gate_row_peaks(
                        gate if hidden.ndim == 3 else gate.unsqueeze(0), mask
                    )
                    previous = state.maxima.get(name)
                    if previous is not None:
                        peak = torch.maximum(previous, peak.to(previous.device))
                    state.maxima[name] = peak
                elif self._direct is not None:
                    self._direct.last_gates[idx] = gate
                    if score is not None:
                        self._direct.last_similarities[idx] = score

        def post(mod: nn.Module, args: tuple[Any, ...], output: Any) -> None:
            state = self._state()
            state.current.clear()
            if last:
                state.running.clear()

        self._handles.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
        self._handles.append(layer.register_forward_hook(post, always_call=True))

    def _hook_writer(self, module: nn.Module, writers: tuple[_Writer, ...]) -> None:
        first = writers[0]
        base = getattr(module, "base_layer", module)

        def inactive() -> bool:
            return (
                getattr(module, "disable_adapters", False)
                or getattr(module, "merged", False)
                or (
                    isinstance(module, LoraLayer)
                    and first.adapter not in module.active_adapters
                )
            )

        if first.peft:
            target = cast(LoraLayer, module).lora_B[first.adapter]

            def adapter_hook(
                mod: nn.Module, args: tuple[Any, ...], output: Tensor
            ) -> Tensor:
                current = self._state().current.get(first.name)
                if current is None:
                    return torch.zeros_like(output)
                g = _broadcast_gate(current, output)
                return torch.where(
                    g == 0, torch.zeros_like(output), output * g.to(output.dtype)
                )

            self._handles.append(target.register_forward_hook(adapter_hook))
            row_scale = first.spec.row_scale
            if row_scale is None:
                return

            def row_hook(
                mod: nn.Module, args: tuple[Any, ...], output: Tensor
            ) -> Tensor:
                current = self._state().current.get(first.name)
                if current is None or inactive():
                    return output
                g = _broadcast_gate(current, output)
                with torch.amp.autocast(output.device.type, enabled=False):
                    scale = 1.0 + g * (row_scale.to(output.device) - 1.0)
                    value = scale_rows(
                        output.float(), getattr(base, "bias", None), scale
                    )
                    return torch.where(g == 0, output, value.to(output.dtype))

            self._handles.append(module.register_forward_hook(row_hook))
            return

        def hook(
            mod: nn.Module,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            output: Tensor,
        ) -> Tensor:
            current = self._state().current
            if not current or inactive():
                return output
            x = args[0] if args else kwargs.get("input", kwargs.get("x"))
            if not isinstance(x, Tensor):
                raise TypeError(f"Missing linear input for {first.spec.module_name!r}")
            device = output.device

            def contributions():
                value = x.to(device=device, dtype=torch.float32)
                for writer in writers:
                    if writer.name not in current:
                        continue
                    spec = writer.spec
                    g = _broadcast_gate(current[writer.name], output)
                    if device.type == "cpu" and not g.any():
                        continue
                    delta = F.linear(
                        F.linear(value, spec.lora_a.to(device)), spec.lora_b.to(device)
                    )
                    scale = (
                        spec.row_scale.to(device)
                        if spec.row_scale is not None
                        else None
                    )
                    yield g, spec.scaling * delta, scale

            with torch.amp.autocast(device.type, enabled=False):
                return compose_gated_deltas(
                    output, getattr(base, "bias", None), contributions()
                )

        self._handles.append(module.register_forward_hook(hook, with_kwargs=True))
