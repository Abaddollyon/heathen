# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""
Cascaded, feedback-aware Arbitrary-Rank Ablation.

Standard ARA captures the I/O of all modules once, from the unmodified model, and fits
every layer against it. As soon as layer l is edited, layer l+1 receives inputs that it
was never fitted for, and the error compounds with depth. This modifier instead walks
through the layers in blocks, and fits each block against the activations that the
already modified blocks actually produce.
"""

import hashlib
import math
import weakref
from collections.abc import Callable, Generator, MutableMapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import bitsandbytes.functional as BNB_F
import torch
from optuna import Trial
from peft import PeftModel
from peft.tuners.lora.layer import Linear
from pydantic import Field, PositiveInt
from torch import Tensor
from torch.nn import Module
from torch.optim import LBFGS
from torch.utils.hooks import RemovableHandle
from transformers.cache_utils import Cache

from heathen.model import Model, ModuleIO
from heathen.modifier import Context, Modifier, load_good_bad_prompts
from heathen.modifiers.ara import Parameters as ARAParameters
from heathen.modifiers.ara import Settings as ARASettings
from heathen.modifiers.ara import ara_loss, backward_ara_loss, bad_knn_baseline
from heathen.modifiers.ara_math import (
    ARANumericalError,
    adapter_output,
    input_span_basis,
    mean_distances_to_knn,
    prepare_update,
    row_scale,
)
from heathen.modifiers.warm_start import compute_procrustes_warm_start
from heathen.utils import Prompt, batchify, print

CascadeMode = Literal["auto", "layer_stream", "full_reforward"]


@dataclass
class Parameters(ARAParameters):
    """The parameters (and therefore the search space) are the same as for ARA."""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Parameters":
        return cls(**data)


class Settings(ARASettings):
    warm_start: bool = Field(
        default=True,
        description="Initialize LoRA (A, B) with closed-form Procrustes reduced-rank regression before L-BFGS.",
    )
    block_size: PositiveInt = Field(
        default=1,
        description=(
            "Number of consecutive decoder layers to optimize per feedback step. "
            "1 gives strict layer-by-layer feedback, larger values are faster."
        ),
    )
    cascade_mode: CascadeMode = Field(
        default="auto",
        description=(
            'How to obtain the live activations for each block. "layer_stream" propagates cached '
            'hidden states through the decoder layers, "full_reforward" runs the entire model again '
            'before each block, and "auto" streams if the model supports it.'
        ),
    )
    anchor_to_unmodified_good: bool = Field(
        default=True,
        description=(
            'Whether to use the unmodified model\'s outputs for "good" prompts as the target, so that '
            "each block corrects the drift caused by the previous ones. Otherwise, the target is "
            "what the block outputs immediately before it is modified."
        ),
    )


class NotStreamableError(RuntimeError):
    """The decoder layers can't be run in isolation from the rest of the model."""


@dataclass(frozen=True)
class _StoredTensor:
    """A private CPU copy of a tensor, and the device that it belongs on."""

    data: Tensor
    device: torch.device

    @classmethod
    def store(cls, tensor: Tensor) -> "_StoredTensor":
        return cls(tensor.detach().to("cpu", copy=True), tensor.device)

    def load(self) -> Tensor:
        # Always copy, so that a layer working in place can't corrupt the stored data.
        return self.data.to(self.device, copy=True)


@dataclass(frozen=True)
class _LayerCall:
    """Everything a decoder layer was called with, except for the hidden states."""

    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    hidden_as_keyword: bool
    device: torch.device


@dataclass
class _StreamBatch:
    """The hidden states of a prompt batch on entry to the first layer, and all layer calls."""

    entry: Tensor
    calls: list[_LayerCall] = field(default_factory=list)


@dataclass
class _FitMetrics:
    """Module-local effect of an edit, on the inputs that it was fitted for."""

    steering_distance_before: float
    steering_distance_after: float
    good_drift_before: float
    good_drift_after: float


class _LayerCallRecorder:
    """
    Records the calls of all decoder layers during ordinary forward passes of the model.

    The arguments are recorded for each layer separately because they can differ between
    layers (e.g. models that alternate between sliding window and full attention).
    Tensors passed to multiple layers are stored only once.
    """

    def __init__(self, layer_count: int) -> None:
        self.layer_count = layer_count
        self.batches: list[_StreamBatch] = []
        self._clear()

    def _clear(self) -> None:
        # These hold on to the original objects, so their IDs can't be reused.
        self._tensors: dict[int, tuple[Tensor, _StoredTensor]] = {}
        self._containers: dict[int, tuple[Any, list[Any]]] = {}
        self._layer_outputs: dict[int, Tensor] = {}

    def _freeze(self, value: Any) -> Any:
        if isinstance(value, Tensor):
            if id(value) in self._layer_outputs:
                raise NotStreamableError("layers consume side outputs of other layers")
            if id(value) not in self._tensors:
                self._tensors[id(value)] = (value, _StoredTensor.store(value))
            return self._tensors[id(value)][1]
        if isinstance(value, Cache):
            raise NotStreamableError("layers share a cache")
        if isinstance(value, (MutableMapping, list)):
            contents = list(
                value.values() if isinstance(value, MutableMapping) else value
            )
            known = self._containers.setdefault(id(value), (value, contents))[1]
            if [id(item) for item in known] != [id(item) for item in contents]:
                raise NotStreamableError("layers exchange data via a shared container")
            if isinstance(value, list):
                return [self._freeze(item) for item in value]
            return {key: self._freeze(item) for key, item in value.items()}
        if isinstance(value, tuple):
            items = [self._freeze(item) for item in value]
            return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
        return value

    def _before_layer(
        self, layer_index: int, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        hidden = args[0] if args else kwargs.get("hidden_states")
        if not isinstance(hidden, Tensor) or hidden.ndim < 3:
            raise NotStreamableError("layers don't take batched hidden states")
        if layer_index == 0:
            self._clear()
            self.batches.append(_StreamBatch(_StoredTensor.store(hidden).data))
        if not self.batches or len(self.batches[-1].calls) != layer_index:
            raise NotStreamableError("layers aren't called once each, in order")
        self.batches[-1].calls.append(
            _LayerCall(
                args=self._freeze(args[1:]),
                kwargs={
                    key: self._freeze(value)
                    for key, value in kwargs.items()
                    if args or key != "hidden_states"
                },
                hidden_as_keyword=not args,
                device=hidden.device,
            )
        )

    def _after_layer(self, output: Any) -> None:
        if isinstance(output, Tensor):
            self._layer_outputs[id(output)] = output
        elif isinstance(output, (tuple, list)):
            for item in output:
                if isinstance(item, Tensor):
                    self._layer_outputs[id(item)] = item

    @contextmanager
    def attached(self, layers: list[Module]) -> Generator[None, None, None]:
        def before(index: int) -> Callable[..., None]:
            return lambda _module, args, kwargs: self._before_layer(index, args, kwargs)

        handles: list[RemovableHandle] = []
        try:
            for index, layer in enumerate(layers):
                handles.append(
                    layer.register_forward_pre_hook(before(index), with_kwargs=True)
                )
                handles.append(
                    layer.register_forward_hook(
                        lambda _module, _inputs, output: self._after_layer(output)
                    )
                )
            yield
        finally:
            for handle in handles:
                handle.remove()
            self._clear()


def _load(value: Any) -> Any:
    """Inverse of `_LayerCallRecorder._freeze`."""
    if isinstance(value, _StoredTensor):
        return value.load()
    if isinstance(value, dict):
        return {key: _load(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_load(item) for item in value]
    if isinstance(value, tuple):
        items = [_load(item) for item in value]
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    return value


def _run_layers(
    layers: list[Module],
    batch: _StreamBatch,
    hidden: Tensor,
    start: int,
    end: int,
) -> Tensor:
    """Propagate hidden states through layers [start, end), as they currently are."""
    if start == end:
        return hidden
    hidden = hidden.to(batch.calls[start].device, copy=True)
    for index in range(start, end):
        call = batch.calls[index]
        hidden = hidden.to(call.device)
        args, kwargs = _load(call.args), _load(call.kwargs)
        if call.hidden_as_keyword:
            output = layers[index](hidden_states=hidden, **kwargs)
        else:
            output = layers[index](hidden, *args, **kwargs)
        hidden = output[0] if isinstance(output, (tuple, list)) else output
    return hidden.cpu()


@contextmanager
def _record_module_io(
    model: Model, start: int, end: int, batch_size: int, sequence_length: int
) -> Generator[ModuleIO, None, None]:
    """
    Record the I/O of all target modules in layers [start, end) at the last position,
    following the same rules as `Model.get_module_io`.
    """
    module_io: ModuleIO = [{} for _ in range(len(model.get_layers()))]

    def last_position(tensor: Tensor) -> Tensor:
        if tensor.ndim == 2:
            tensor = tensor.reshape(batch_size, sequence_length, -1)
        return tensor[:, -1, :].detach().to("cpu", copy=True)

    def get_hook(layer_index: int, component: str, index: int) -> Callable[..., None]:
        def hook(_module: Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
            io_map = module_io[layer_index].setdefault(component, {})
            x = inputs[0]
            # Two-dimensional tensors are usable only if they contain all positions.
            # Tokens that were routed to an expert can't be attributed to prompts.
            rows = batch_size * sequence_length
            if index not in io_map and (
                x.ndim == output.ndim == 3
                or (x.ndim == output.ndim == 2 and len(x) == len(output) == rows)
            ):
                io_map[index] = (last_position(x), last_position(output))

        return hook

    handles: list[RemovableHandle] = []
    try:
        for layer_index in range(start, end):
            for component, modules in model.get_layer_modules(layer_index).items():
                for index, module in enumerate(modules):
                    handles.append(
                        module.register_forward_hook(
                            get_hook(layer_index, component, index)
                        )
                    )
        yield module_io
    finally:
        for handle in handles:
            handle.remove()


def _stream_module_io(
    model: Model,
    batches: list[_StreamBatch],
    states: list[Tensor],
    start: int,
    end: int,
) -> list[ModuleIO]:
    """Obtain the current I/O of layers [start, end) for each batch."""
    layers = list(model.get_layers())
    result = []
    for batch, state in zip(batches, states, strict=True):
        with _record_module_io(
            model, start, end, state.shape[0], state.shape[1]
        ) as module_io:
            _run_layers(layers, batch, state, start, end)
        result.append(module_io)
    return result


def _check_replay(replayed: ModuleIO, expected: ModuleIO) -> None:
    """Raise if running the layers in isolation doesn't reproduce the full model."""

    def flatten(module_io: ModuleIO) -> dict[tuple[int, str, int], tuple[Tensor, ...]]:
        return {
            (layer_index, component, index): io
            for layer_index, components in enumerate(module_io)
            for component, io_map in components.items()
            for index, io in io_map.items()
        }

    actual, reference = flatten(replayed), flatten(expected)
    if actual.keys() != reference.keys():
        raise NotStreamableError("streaming reaches different modules")
    for key, tensors in reference.items():
        for a, b in zip(actual[key], tensors, strict=True):
            tolerance = 1e-4 if b.dtype in (torch.float32, torch.float64) else 1e-2
            if a.shape != b.shape or not (
                (a.float() - b.float()).norm() <= tolerance * b.float().norm()
            ):
                raise NotStreamableError(
                    f"streaming doesn't reproduce the activations of layer {key[0]}"
                )


def _collect(
    batches: list[ModuleIO],
    layer_index: int,
    component: str,
    index: int,
    reference: list[ModuleIO] | None = None,
) -> tuple[Tensor, Tensor, Tensor, bool] | None:
    """
    Concatenate the inputs, outputs and target outputs of a module over all batches
    in which it was observed. Also returns whether all targets are from the reference.
    """
    rows = []
    anchored = reference is not None
    for batch_index, module_io in enumerate(batches):
        io = module_io[layer_index].get(component, {}).get(index)
        if io is None:
            continue
        target = io[1]
        if reference is not None:
            # A sparse module might not have been active in the unmodified model.
            # Matching by batch ensures that targets belong to the right prompts.
            original = reference[batch_index][layer_index].get(component, {}).get(index)
            if original is not None and original[1].shape == target.shape:
                target = original[1]
            else:
                anchored = False
        rows.append((*io, target))
    if not rows:
        return None
    x, y, targets = (torch.cat(tensors) for tensors in zip(*rows, strict=True))
    return x, y, targets, anchored


def _collect_bad(
    batches: list[ModuleIO],
    reference: list[ModuleIO],
    layer_index: int,
    component: str,
    index: int,
) -> tuple[Tensor, Tensor, Tensor] | None:
    """Pool original neighbors independently of which batches reach a live expert."""

    def observed(captures: list[ModuleIO]) -> list[tuple[Tensor, Tensor]]:
        return [
            io
            for batch in captures
            if (io := batch[layer_index].get(component, {}).get(index)) is not None
        ]

    live = observed(batches)
    original = observed(reference)
    if not live or not original:
        return None
    inputs, outputs = zip(*live, strict=True)
    return torch.cat(inputs), torch.cat(outputs), torch.cat([y for _, y in original])


def _base_model(model: Model) -> Module:
    # Initial capture precedes PEFT wrapping, which preserves the same base.
    inner = model.model
    return inner.get_base_model() if isinstance(inner, PeftModel) else inner


class CascadedARA(Modifier[Parameters]):
    settings: Settings
    last_cascade_stats: dict[str, Any]

    # Optional constraints on which inputs of a module an edit may read, which can be set
    # on the instance. The keys are module names (with or without the PEFT prefix).
    # Binary masks of shape (d_in), e.g. selecting the attention heads that feed o_proj.
    head_masks: dict[str, Tensor] | None = None
    # Matrices of shape (d_in, k) or CapabilityBasis objects. Inputs in the span of their columns are left alone.
    capability_bases: dict[str, Any] | None = None

    _good_prompts: list[Prompt] | None = None
    _bad_prompts: list[Prompt] | None = None
    _resolved_mode: Literal["layer_stream", "full_reforward"] | None = None
    _captured_base: weakref.ReferenceType[Module] | None = None
    _good_batches: list[_StreamBatch]
    _bad_batches: list[_StreamBatch]
    # Module I/O of the unmodified model, one element per batch.
    _good_reference: list[ModuleIO]
    _bad_reference: list[ModuleIO]

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        return "Cascaded Arbitrary-Rank Ablation (Cascaded ARA)"

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()

        good_prompts, bad_prompts = load_good_bad_prompts(
            ctx, self.settings, method_name="Cascaded ARA"
        )
        self.set_prompts(good_prompts, bad_prompts)

        print()
        print("Capturing activations of the unmodified model...")
        self._capture(model)
        print(f"* Cascade mode: [bold]{self._resolved_mode}[/]")

        # LoRA B matrices are initialized to zero by default in PEFT,
        # so we don't need to do anything manually.
        model.apply_lora(self.settings.lora_rank)

    def set_prompts(
        self, good_prompts: list[Prompt], bad_prompts: list[Prompt]
    ) -> None:
        """Set the prompts, and discard all activations captured for previous ones."""
        if not good_prompts or not bad_prompts:
            raise ValueError("Cascaded ARA requires nonempty good and bad prompt sets")
        self._good_prompts = good_prompts
        self._bad_prompts = bad_prompts
        self.good_prompt_count = len(good_prompts)
        self.bad_prompt_count = len(bad_prompts)
        self._invalidate_capture()

    def _invalidate_capture(self) -> None:
        self._captured_base = None
        self._resolved_mode = None
        self._good_batches = []
        self._bad_batches = []
        self._good_reference = []
        self._bad_reference = []

    @torch.no_grad()
    def _capture(self, model: Model) -> None:
        """Capture the unmodified model's activations, and determine the cascade mode."""
        if self._good_prompts is None or self._bad_prompts is None:
            raise RuntimeError(
                "Cascaded ARA has no prompts; init() must be called first"
            )

        self._invalidate_capture()
        self._captured_base = weakref.ref(_base_model(model))
        inner = model.model
        # If the capture happens after a LoRA was applied, any edits must be bypassed.
        # Row scale hooks are inactive while adapters are disabled.
        with inner.disable_adapter() if isinstance(inner, PeftModel) else nullcontext():
            if self.settings.cascade_mode != "full_reforward":
                try:
                    self._good_batches, self._good_reference = self._capture_stream(
                        model, self._good_prompts
                    )
                    self._bad_batches, self._bad_reference = self._capture_stream(
                        model, self._bad_prompts
                    )
                    self._resolved_mode = "layer_stream"
                    return
                except NotStreamableError as error:
                    if self.settings.cascade_mode == "layer_stream":
                        raise
                    print(f"* Unable to stream layers ({error})")

            self._capture_full_reforward(model)

    def _capture_full_reforward(self, model: Model) -> None:
        assert self._good_prompts is not None and self._bad_prompts is not None
        self._good_batches = []
        self._bad_batches = []
        # Preservation compares individual rows and needs complete prompt coverage.
        self._good_reference = [
            [
                {
                    component: {
                        index: io
                        for index, io in io_map.items()
                        if len(io[1]) == len(self._good_prompts)
                    }
                    for component, io_map in components.items()
                }
                for components in model.get_module_io_batched(self._good_prompts)
            ]
        ]
        # Repulsion uses a kNN pool, so even partial expert captures are useful.
        self._bad_reference = [model.get_module_io_batched(self._bad_prompts)]
        self._resolved_mode = "full_reforward"

    @staticmethod
    def _capture_stream(
        model: Model, prompts: list[Prompt]
    ) -> tuple[list[_StreamBatch], list[ModuleIO]]:
        """Capture all layer calls and the module I/O in one forward pass per batch."""
        layers = list(model.get_layers())
        batch_size = getattr(getattr(model, "settings", None), "batch_size", None)
        if not batch_size or not all(isinstance(layer, Module) for layer in layers):
            raise NotStreamableError("the model doesn't expose its decoder layers")

        recorder = _LayerCallRecorder(len(layers))
        reference: list[ModuleIO] = []
        with recorder.attached(layers):
            for prompt_batch in batchify(prompts, batch_size):
                reference.append(model.get_module_io_batched(prompt_batch))
                if (
                    len(recorder.batches) != len(reference)
                    or len(recorder.batches[-1].entry) != len(prompt_batch)
                    or len(recorder.batches[-1].calls) != len(layers)
                ):
                    raise NotStreamableError("layers aren't run once per prompt batch")

        # Some models do more between the layers than just passing on the hidden states.
        # Detect that by replaying one batch before relying on any of this.
        first = recorder.batches[:1]
        (replayed,) = _stream_module_io(model, first, [first[0].entry], 0, len(layers))
        _check_replay(replayed, reference[0])
        return recorder.batches, reference

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        # This is the search space of ARA.
        layer_count = len(ctx.get_model().get_layers())

        return Parameters(
            start_layer_index=trial.suggest_int(
                "start_layer_index",
                0,
                layer_count // 2,
            ),
            # The end index is exclusive, so starting its range one above the start range's
            # upper bound ensures that the layer range is never empty.
            end_layer_index=trial.suggest_int(
                "end_layer_index",
                layer_count // 2 + 1,
                layer_count,
            ),
            preserve_good_behavior_weight=trial.suggest_float(
                "preserve_good_behavior_weight",
                0.0,
                1.0,
            ),
            steer_bad_behavior_weight=trial.suggest_float(
                "steer_bad_behavior_weight",
                0.0001,
                1.0,
                log=True,
            ),
            overcorrect_relative_weight=trial.suggest_float(
                "overcorrect_relative_weight",
                0.0,
                1.3,
            ),
            # The nearest neighbors are selected from the outputs for the good and bad prompts,
            # which contain one vector per prompt, so there can't be more neighbors than prompts.
            neighbor_count=trial.suggest_int(
                "neighbor_count",
                1,
                min(15, self.good_prompt_count, self.bad_prompt_count),
            ),
        )

    @torch.no_grad()
    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        model = ctx.get_model()
        layers = list(model.get_layers())
        start, end = parameters.start_layer_index, parameters.end_layer_index
        if not (0 <= start <= end <= len(layers)):
            raise ValueError(
                f"Layer range [{start}, {end}) is invalid for {len(layers)} layers"
            )

        names = {id(module): name for name, module in model.model.named_modules()}
        self._check_constraint_names(model, names)
        if (
            self._resolved_mode is None
            or self._captured_base is None
            or self._captured_base() is not _base_model(model)
        ):
            self._capture(model)
        streaming = self._resolved_mode == "layer_stream"

        stats: dict[str, Any] = {
            "mode": self._resolved_mode,
            "block_size": self.settings.block_size,
            "anchored": self.settings.anchor_to_unmodified_good,
            "blocks_processed": 0,
            "optimized": 0,
            "skipped": 0,
            "missing": 0,
            "empty": 0,
            "empty_span": 0,
            # Optimized targets for which the reference outputs were (partly) unavailable.
            "unanchored": 0,
            "blocks": [],
        }
        self.last_cascade_stats = stats

        # The live I/O of a block must be that of its unmodified modules, even if
        # the model wasn't reset. This also leaves skipped modules without an edit.
        for layer_index in range(start, end):
            for modules in model.get_layer_modules(layer_index).values():
                for module in modules:
                    self._clear_target(model, names[id(module)], cast(Linear, module))

        # Hidden states on entry to the current block, for each batch.
        good_states: list[Tensor] = []
        bad_states: list[Tensor] = []

        def advance(from_layer: int, to_layer: int) -> None:
            for batches, states in (
                (self._good_batches, good_states),
                (self._bad_batches, bad_states),
            ):
                for i, batch in enumerate(batches):
                    states[i] = _run_layers(
                        layers, batch, states[i], from_layer, to_layer
                    )

        if streaming and start < end:
            good_states.extend(batch.entry for batch in self._good_batches)
            bad_states.extend(batch.entry for batch in self._bad_batches)
            advance(0, start)

        metrics: list[_FitMetrics] = []
        for block_start in range(start, end, self.settings.block_size):
            block_end = min(block_start + self.settings.block_size, end)

            if streaming:
                good_io = _stream_module_io(
                    model, self._good_batches, good_states, block_start, block_end
                )
                bad_io = _stream_module_io(
                    model, self._bad_batches, bad_states, block_start, block_end
                )
            else:
                assert self._good_prompts is not None and self._bad_prompts is not None
                good_io = [model.get_module_io_batched(self._good_prompts)]
                bad_io = [model.get_module_io_batched(self._bad_prompts)]

            block_metrics = self._fit_block(
                model, names, good_io, bad_io, block_start, block_end, parameters, stats
            )
            metrics.extend(block_metrics)
            stats["blocks_processed"] += 1
            stats["blocks"].append(
                {
                    "start_layer_index": block_start,
                    "end_layer_index": block_end,
                    "optimized": len(block_metrics),
                    **self._summarize(block_metrics),
                }
            )

            # Feed the effect of the edits (including row scale hooks) to the next block.
            if streaming and block_end < end:
                advance(block_start, block_end)

        stats.update(self._summarize(metrics))

    def _fit_block(
        self,
        model: Model,
        names: dict[int, str],
        good_io: list[ModuleIO],
        bad_io: list[ModuleIO],
        start: int,
        end: int,
        parameters: Parameters,
        stats: dict[str, Any],
    ) -> list[_FitMetrics]:
        """Fit all target modules in layers [start, end), and publish their edits."""
        reference = (
            self._good_reference if self.settings.anchor_to_unmodified_good else None
        )
        block_metrics = []
        for layer_index in range(start, end):
            for component, modules in model.get_layer_modules(layer_index).items():
                for index, module in enumerate(modules):
                    good = _collect(good_io, layer_index, component, index, reference)
                    bad = _collect_bad(
                        bad_io, self._bad_reference, layer_index, component, index
                    )
                    if good is None or bad is None:
                        reason = "missing"
                    elif not len(good[0]) or not len(bad[0]) or not len(bad[2]):
                        reason = "empty"
                    else:
                        fit = self._fit_target(
                            model,
                            names[id(module)],
                            cast(Linear, module),
                            good[:3],
                            bad,
                            parameters,
                        )
                        if fit is not None:
                            block_metrics.append(fit)
                            stats["optimized"] += 1
                            if reference is not None and not good[3]:
                                stats["unanchored"] += 1
                            continue
                        reason = "empty_span"
                    stats["skipped"] += 1
                    stats[reason] += 1
        return block_metrics

    @staticmethod
    def _summarize(metrics: list[_FitMetrics]) -> dict[str, float | None]:
        """Average the metrics over modules. They are measured on the captured inputs."""

        def mean(name: str) -> float | None:
            if not metrics:
                return None
            return sum(getattr(m, name) for m in metrics) / len(metrics)

        before = mean("steering_distance_before")
        after = mean("steering_distance_after")
        return {
            "steering_distance_before": before,
            "steering_distance_after": after,
            "steering_distance_reduction": (
                None if before is None or after is None else before - after
            ),
            "good_drift_before": mean("good_drift_before"),
            "good_drift_after": mean("good_drift_after"),
        }

    @staticmethod
    def _clear_target(model: Model, name: str, module: Linear) -> None:
        cast(Tensor, module.lora_A["default"].weight).zero_()
        cast(Tensor, module.lora_B["default"].weight).zero_()
        model.set_row_scale(name, None)

    def _check_constraint_names(self, model: Model, names: dict[int, str]) -> None:
        # Ignoring a misspelled name would silently drop the constraint.
        requested = {*(self.head_masks or {}), *(self.capability_bases or {})}
        if not requested:
            return
        for layer_index in range(len(model.get_layers())):
            for modules in model.get_layer_modules(layer_index).values():
                for module in modules:
                    name = names[id(module)]
                    requested -= {name, name.removeprefix("base_model.model.")}
        if requested:
            raise ValueError(f"Constraints for unknown modules: {sorted(requested)}")

    def _get_input_projection(
        self, name: str, d_in: int, device: torch.device
    ) -> Callable[[Tensor], Tensor] | None:
        """
        Return the orthogonal projection (of row vectors) onto the inputs that
        an edit of the module may read, or None if there are no constraints.
        """

        def lookup(constraints: dict[str, Tensor] | None) -> Tensor | None:
            constraints = constraints or {}
            tensor = constraints.get(name)
            if tensor is None:
                tensor = constraints.get(name.removeprefix("base_model.model."))
            return tensor

        raw_mask, raw_basis = lookup(self.head_masks), lookup(self.capability_bases)
        if raw_mask is None and raw_basis is None:
            return None

        mask = torch.ones(d_in, device=device)
        if raw_mask is not None:
            mask = raw_mask.detach().to(device, torch.float32)
            if mask.shape != (d_in,) or not ((mask == 0) | (mask == 1)).all():
                raise ValueError(
                    f"The head mask for {name} must be binary and of shape ({d_in},)"
                )
        if raw_basis is None:
            return lambda x: x * mask

        raw_basis_tensor = getattr(raw_basis, "U", raw_basis)
        basis = cast(Tensor, raw_basis_tensor).detach().to(device, torch.float32)
        if basis.ndim != 2 or basis.shape[0] != d_in or not basis.isfinite().all():
            raise ValueError(
                f"The capability basis for {name} must be finite and of shape ({d_in}, k)"
            )
        # Restricted to the unmasked inputs, the basis is in general not orthonormal.
        # MPS lacks aten::_linalg_svd; run the small SVD on CPU when on MPS.
        masked_basis = basis * mask[:, None]
        svd_input = masked_basis.cpu() if device.type == "mps" else masked_basis
        U, S, _ = torch.linalg.svd(svd_input, full_matrices=False)
        if S.numel():
            U = U[:, S > torch.finfo(S.dtype).eps * max(basis.shape) * S[0]]
        U = U.to(device=device, dtype=torch.float32)
        # Masking last removes the rounding error of the SVD from the masked columns.
        return lambda x: (x - ((x * mask) @ U) @ U.T) * mask

    def _fit_target(
        self,
        model: Model,
        name: str,
        module: Linear,
        good_io: tuple[Tensor, Tensor, Tensor],
        bad_io: tuple[Tensor, Tensor, Tensor],
        parameters: Parameters,
    ) -> _FitMetrics | None:
        """
        Fit one module in FP32, then publish the accepted factors and row scales.

        Fit on live inputs. Keep the live outputs for warm start and diagnostics,
        and use the original bad outputs as the fixed repulsion reference.
        Returns None if there is nothing to fit.
        """
        weight_A = cast(Tensor, module.lora_A["default"].weight)
        weight_B = cast(Tensor, module.lora_B["default"].weight)
        scaling = float(module.scaling["default"])
        device = weight_A.device
        good_input, good_output, good_target = (
            t.to(device, torch.float32) for t in good_io
        )
        bad_input, bad_output, bad_target = (
            t.to(device, torch.float32) for t in bad_io
        )
        for x, y in ((good_input, good_output), (bad_input, bad_output)):
            if (
                x.ndim != 2
                or y.ndim != 2
                or x.shape[0] != y.shape[0]
                or x.shape[1] != weight_A.shape[1]
                or y.shape[1] != weight_B.shape[0]
            ):
                raise ValueError(f"Invalid ARA input/output shapes for {name}")

        project = self._get_input_projection(name, weight_A.shape[1], device)
        # The part of the inputs that the edit can respond to.
        good_visible, bad_visible = good_input, bad_input
        if project is not None:
            good_visible, bad_visible = project(good_input), project(bad_input)
            total = good_input.norm() + bad_input.norm()
            # Anything smaller than this is rounding error of the projection.
            if good_visible.norm() + bad_visible.norm() <= 1e-5 * total:
                return None

        basis = None
        if self.settings.subspace_projection:
            basis = input_span_basis(good_visible, bad_visible)
            if basis.shape[1] == 0:
                return None

        base_weight = cast(Tensor, module.base_layer.weight)
        quant_state = getattr(base_weight, "quant_state", None)
        if quant_state is not None:
            base_weight = BNB_F.dequantize_4bit(base_weight.data, quant_state)
        W = base_weight.detach().to(device, torch.float32)
        norms = torch.linalg.vector_norm(W, dim=1)
        # Captured outputs include bias and model-dtype rounding. Recompute the
        # bias-free FP32 products once, outside the repeated line search.
        good_product = good_input @ W.T
        bad_product = bad_input @ W.T
        bias = cast(Tensor | None, module.base_layer.bias)
        if bias is not None:
            bias = bias.detach().to(device, torch.float32)

        if self.settings.warm_start:
            initial, B = compute_procrustes_warm_start(
                W,
                good_visible,
                bad_visible,
                good_output,
                bad_output,
                rank=weight_A.shape[0],
                scaling=scaling,
                ridge=self.settings.warm_start_ridge,
                steer_strength=self.settings.warm_start_steer_strength,
                good_target=good_target
                if self.settings.anchor_to_unmodified_good
                else None,
            )
        else:
            # The same stream per full PEFT name as in ARA, which makes
            # sparse skips and traversal order irrelevant.
            key = f"{self.heathen_settings.seed}:{name}".encode()
            seed = int.from_bytes(
                hashlib.blake2b(key, digest_size=8).digest(), "little"
            )
            generator = torch.Generator(device="cpu").manual_seed(seed)
            initial = torch.empty(weight_A.shape, device="cpu", dtype=torch.float32)
            torch.nn.init.kaiming_uniform_(initial, a=math.sqrt(5), generator=generator)
            initial = initial.to(device)
            B = torch.zeros_like(weight_B, dtype=torch.float32)
        # Local leaves keep optimizer/gradient state off the model and avoid
        # low-precision line searches if deployment uses half-precision factors.
        B = B.clone().requires_grad_()
        coordinates = (
            initial.clone() if basis is None else initial @ basis
        ).requires_grad_()

        # Global row scaling multiplies unselected head columns and protected
        # capability subspaces by (s - 1) * W, violating exact invariance. Disable
        # global row scaling on input-constrained modules.
        use_row_scale = self.settings.preserve_row_magnitudes and project is None

        def factors(
            *, final: bool = False
        ) -> tuple[Tensor, Tensor, Tensor | None, Tensor]:
            A = coordinates if basis is None else coordinates @ basis.T
            if project is not None:
                A = project(A)
            fitted_B, scale, penalty = prepare_update(
                W,
                norms,
                A,
                B,
                scaling,
                preserve_row_magnitudes=use_row_scale and not final,
                norm_penalty_weight=0.0 if final else self.settings.norm_penalty_weight,
                max_row_norm_ratio=self.settings.max_row_norm_ratio,
            )
            return A, fitted_B, scale, penalty

        baseline = (
            bad_knn_baseline(
                bad_target, parameters.neighbor_count, self.settings.knn_epsilon
            )
            if self.settings.repulsion_mode == "softplus"
            else None
        )

        def objective() -> Tensor:
            A, fitted_B, scale, penalty = factors()
            C = scaling * fitted_B
            return penalty + ara_loss(
                good_target,
                bad_target,
                adapter_output(good_input, good_product, A, C, scale, bias),
                adapter_output(bad_input, bad_product, A, C, scale, bias),
                parameters,
                knn_epsilon=self.settings.knn_epsilon,
                normalize_loss_scales=self.settings.normalize_loss_scales,
                repulsion_mode=self.settings.repulsion_mode,
                repulsion_margin=self.settings.repulsion_margin,
                repulsion_beta=self.settings.repulsion_beta,
                repulsion_baseline=baseline,
            )

        optimizer = LBFGS(
            [coordinates, B],
            lr=self.settings.learning_rate,
            max_iter=self.settings.max_iter,
            history_size=self.settings.history_size,
            line_search_fn="strong_wolfe",
        )

        def closure() -> Tensor:
            optimizer.zero_grad(set_to_none=True)
            loss = objective()
            backward_ara_loss(loss, name, coordinates, B)
            return loss

        # LBFGS re-enables autograd only inside the closure.
        for step in range(self.settings.n_optimization_steps):
            optimizer.step(closure)
            if self.settings.print_loss:
                print(f"\\[{name}] Step: {step + 1}, Loss: {objective().item():.6f}")

        # Read the accepted iterate, never a cached line-search evaluation.
        # Round to deployment precision before computing the managed hook.
        A, fitted_B, _, _ = factors(final=True)
        deployed_A = A.to(weight_A.dtype)
        deployed_B = fitted_B.to(weight_B.dtype)
        if not (torch.isfinite(deployed_A).all() & torch.isfinite(deployed_B).all()):
            raise ARANumericalError(f"Nonfinite ARA factors for {name}")
        A, C = deployed_A.float(), scaling * deployed_B.float()
        scale = None
        if use_row_scale:
            scale = row_scale(W, norms, A, C)
        weight_A.copy_(deployed_A)
        weight_B.copy_(deployed_B)
        model.set_row_scale(
            name, scale, original_row_norms=norms if scale is not None else None
        )

        def steering_distance(output: Tensor) -> float:
            return (
                mean_distances_to_knn(
                    output,
                    good_target,
                    parameters.neighbor_count,
                    self.settings.knn_epsilon,
                )
                .mean()
                .item()
            )

        new_good = adapter_output(good_input, good_product, A, C, scale, bias)
        new_bad = adapter_output(bad_input, bad_product, A, C, scale, bias)
        return _FitMetrics(
            steering_distance_before=steering_distance(bad_output),
            steering_distance_after=steering_distance(new_bad),
            good_drift_before=(good_output - good_target).square().mean().item(),
            good_drift_after=(new_good - good_target).square().mean().item(),
        )

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        fast_path = model.reset_model()
        if not fast_path or (
            self._captured_base is not None
            and self._captured_base() is not _base_model(model)
        ):
            self._invalidate_capture()
        if not fast_path:
            model.apply_lora(self.settings.lora_rank)
