# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Optional zero-dependency PyTorch adapter attaching Heathen conditional gates to vLLM V1 models.

This module uses pure duck typing over vLLM's PyTorch decoder layers and
``RowParallelLinear`` modules and does **not** import ``vllm`` at import time.

Supported vLLM V1 semantics:
- Fused residual decoder signatures ``layer(positions, hidden_states, residual)``
  (skips 1-D / integer ``positions`` and scores ``hidden_states + residual`` when
  ``residual is not None``, matching vLLM's fused add + RMSNorm without in-place mutation).
- ``RowParallelLinear`` modules exposing ``input_size``/``output_size``/``tp_rank``/``tp_size``,
  optional ``(output, bias)`` tuple returns when ``return_bias=True``, column-sharded
  ``lora_a`` with TP ``all_reduce`` when ``tp_size > 1``, and bias-safe row scaling.
- Flattened ``[T, H]`` continuous batches in ``per_token`` mode (``[T, 1]`` per-row gates
  with zero cross-request bleed under ``per_layer``, ``sticky_max``, and ``sensor``).
- Optional branchless ``graph_safe=True`` mode (pre-cached device tensors, ``torch.where``
  selection, zero ``.any()``/``.cpu()``/``.item()`` host synchronizations).

Explicitly rejects ``token_mode="last_prompt_token"`` on flattened continuous batches
where explicit sequence boundaries are unavailable, preventing cross-request gate bleed.
"""

from __future__ import annotations

import importlib
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from typing import Self

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from heathen.arch import get_decoder_layers
from heathen.modifiers.gated_lora import (
    ConditionalGateController,
    GatedDeltaSpec,
    _strip_peft_prefix,
    compute_cosine_similarity,
    compute_gate,
    compute_linear_probe_score,
)

AllReduceFn = Callable[[Tensor], Tensor]

_LAYER_SUFFIX_RE = re.compile(r"(?:^|\.)(?:layers|h)\.\d+\.(.+)$")


def _resolve_gate_dir(path: Path | str) -> Path:
    """Resolve either a gate directory directly or a parent containing ``gate_controller/``.

    Rejects ambiguous directories containing both ``gate_config.json`` and
    ``gate_controller/gate_config.json``, while allowing Hugging Face Hub cache
    symlinked regular files (``snapshots/<rev>/... -> blobs/<hash>``).
    """
    candidate = Path(path)
    root_config = candidate / "gate_config.json"
    child = candidate / "gate_controller"
    child_config = child / "gate_config.json"

    has_root = root_config.is_file()
    has_child = child_config.is_file()
    if has_root and has_child:
        raise ValueError(
            f"Ambiguous gate directory {candidate}: contains both "
            "'gate_config.json' and 'gate_controller/gate_config.json'; "
            "pass the exact gate directory explicitly."
        )
    if has_root:
        return candidate
    if has_child:
        return child
    return candidate


def _infer_module_device(module: nn.Module) -> torch.device | None:
    for param in module.parameters(recurse=True):
        return param.device
    for buf in module.buffers(recurse=True):
        return buf.device
    return None


def _extract_layer_relative_name(module_name: str) -> str | None:
    match = _LAYER_SUFFIX_RE.search(_strip_peft_prefix(module_name))
    return match.group(1) if match is not None else None


def _inspect_linear_geometry(
    mod: nn.Module,
    module_name: str,
) -> tuple[int, int, int, int, int]:
    """Return ``(in_full, out_full, in_local, tp_rank, tp_size)`` for Linear or RowParallelLinear."""
    raw_tp_size = getattr(mod, "tp_size", 1)
    raw_tp_rank = getattr(mod, "tp_rank", 0)
    if isinstance(raw_tp_size, bool) or not isinstance(raw_tp_size, int):
        raise TypeError(f"Invalid tp_size={raw_tp_size!r} on module {module_name!r}")
    if isinstance(raw_tp_rank, bool) or not isinstance(raw_tp_rank, int):
        raise TypeError(f"Invalid tp_rank={raw_tp_rank!r} on module {module_name!r}")
    tp_size = raw_tp_size
    tp_rank = raw_tp_rank
    if tp_size <= 0:
        raise ValueError(f"Invalid tp_size={tp_size} on module {module_name!r}")
    if not 0 <= tp_rank < tp_size:
        raise ValueError(
            f"Invalid tp_rank={tp_rank} for tp_size={tp_size} on module {module_name!r}"
        )

    in_full = getattr(mod, "input_size", None)
    if in_full is None:
        in_full = getattr(mod, "in_features", None)
    out_full = getattr(mod, "output_size", None)
    if out_full is None:
        out_full = getattr(mod, "out_features", None)

    if (
        isinstance(in_full, bool)
        or not isinstance(in_full, int)
        or isinstance(out_full, bool)
        or not isinstance(out_full, int)
        or in_full <= 0
        or out_full <= 0
    ):
        raise ValueError(
            f"Module {module_name!r} must expose positive integer (input_size, output_size) "
            "or (in_features, out_features)"
        )

    raw_in_local = getattr(mod, "input_size_per_partition", None)
    if raw_in_local is None:
        if in_full % tp_size != 0:
            raise ValueError(
                f"input_size={in_full} is not divisible by tp_size={tp_size} on {module_name!r}"
            )
        in_local = in_full // tp_size
    else:
        if isinstance(raw_in_local, bool) or not isinstance(raw_in_local, int):
            raise ValueError(
                f"Invalid input_size_per_partition={raw_in_local!r} on {module_name!r}"
            )
        in_local = raw_in_local
        if in_local <= 0 or in_local * tp_size != in_full:
            raise ValueError(
                f"input_size_per_partition={in_local} * tp_size={tp_size} != "
                f"input_size={in_full} on {module_name!r}"
            )

    return in_full, out_full, in_local, tp_rank, tp_size


def _resolve_tp_all_reduce(
    mod: nn.Module,
    explicit_fn: AllReduceFn | None,
    module_name: str,
) -> AllReduceFn:
    """Resolve the tensor-parallel all-reduce callable for ``tp_size > 1``."""
    if explicit_fn is not None:
        return explicit_fn
    for attr in ("tp_all_reduce", "all_reduce"):
        candidate = getattr(mod, attr, None)
        if callable(candidate):
            return cast(AllReduceFn, candidate)
    try:
        vllm_dist = importlib.import_module("vllm.distributed")
        tp_reduce = getattr(vllm_dist, "tensor_model_parallel_all_reduce", None)
        if callable(tp_reduce):
            return cast(AllReduceFn, tp_reduce)
    except ImportError:
        pass
    if torch.distributed.is_available() and torch.distributed.is_initialized():

        def _dist_all_reduce(tensor: Tensor) -> Tensor:
            reduced = tensor.clone()
            torch.distributed.all_reduce(reduced)
            return reduced

        return _dist_all_reduce

    raise RuntimeError(
        f"Module {module_name!r} has tp_size > 1 but no tensor-parallel all_reduce "
        "callable is available. Pass all_reduce_fn=... to VLLMGateBridge, expose "
        "tp_all_reduce/all_reduce on the module, or run inside an initialized "
        "vLLM / torch.distributed process group."
    )


def _extract_vllm_residual(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    expected_hidden_size: int,
    layer_idx: int,
) -> Tensor:
    """Extract the effective incoming residual stream from a vLLM V1 or HF decoder layer call.

    Handles vLLM V1 ``(positions, hidden_states, residual)`` positional and keyword
    calling conventions as well as standard ``(hidden_states, ...)`` calls. Skips
    leading 1-D or non-floating-point ``positions`` tensors and adds ``residual``
    to ``hidden_states`` in FP32 when ``residual is not None`` without in-place aliasing.
    """
    hidden: Tensor | None = None
    residual: Tensor | None = None

    if "hidden_states" in kwargs and isinstance(kwargs["hidden_states"], Tensor):
        hidden = kwargs["hidden_states"]
        raw_res = kwargs.get("residual")
        if isinstance(raw_res, Tensor):
            residual = raw_res
    elif args:
        first = args[0]
        is_positions = isinstance(first, Tensor) and (
            first.ndim == 1 or not first.is_floating_point()
        )
        if is_positions:
            if len(args) >= 2 and isinstance(args[1], Tensor):
                hidden = args[1]
            if len(args) >= 3 and isinstance(args[2], Tensor):
                residual = args[2]
            else:
                raw_res = kwargs.get("residual")
                if isinstance(raw_res, Tensor):
                    residual = raw_res
        elif isinstance(first, Tensor):
            hidden = first
            raw_res = kwargs.get("residual")
            if isinstance(raw_res, Tensor):
                residual = raw_res

    if (
        hidden is None
        or not hidden.is_floating_point()
        or hidden.ndim not in (2, 3)
        or hidden.shape[-1] != expected_hidden_size
    ):
        raise ValueError(
            f"Could not extract floating-point hidden_states of width "
            f"{expected_hidden_size} for condition layer {layer_idx}"
        )

    if residual is not None:
        if residual.shape != hidden.shape:
            raise ValueError(
                f"Residual shape {tuple(residual.shape)} does not match "
                f"hidden_states shape {tuple(hidden.shape)} at layer {layer_idx}"
            )
        with torch.amp.autocast(hidden.device.type, enabled=False):
            return hidden.float() + residual.float()
    return hidden


def _align_gate_shape(gate: Tensor, output: Tensor, module_name: str) -> Tensor:
    """Align per-token gate ``[..., 1]`` to target output tensor leading dims."""
    if gate.ndim == 3 and output.ndim == 2:
        rows = gate.shape[0] * gate.shape[1]
        if rows != output.shape[0]:
            raise ValueError(
                f"Gate rows ({rows}) do not match flattened output rows "
                f"({output.shape[0]}) on {module_name!r}"
            )
        gate = gate.reshape(rows, 1)
    elif gate.ndim == 2 and output.ndim == 3:
        rows = output.shape[0] * output.shape[1]
        if gate.shape[0] != rows:
            raise ValueError(
                f"Gate rows ({gate.shape[0]}) do not match output shape "
                f"{tuple(output.shape)} on {module_name!r}"
            )
        gate = gate.reshape(output.shape[0], output.shape[1], 1)

    if gate.shape[:-1] != output.shape[:-1]:
        raise ValueError(
            f"Gate shape {tuple(gate.shape)} is incompatible with output shape "
            f"{tuple(output.shape)} on {module_name!r}"
        )
    if gate.device != output.device:
        return gate.to(device=output.device)
    return gate


@dataclass
class _VLLMLayerState:
    current_gate: Tensor | None = None


@dataclass(frozen=True)
class _PlannedVLLMTarget:
    module: nn.Module
    spec: GatedDeltaSpec
    lora_a_shard: Tensor
    tp_rank: int
    tp_size: int
    reduce_results: bool
    all_reduce_fn: AllReduceFn | None


class VLLMGateBridge:
    """Duck-typed PyTorch bridge applying a Heathen ``ConditionalGateController`` to vLLM V1 models."""

    def __init__(
        self,
        controller: ConditionalGateController,
        *,
        graph_safe: bool = False,
        all_reduce_fn: AllReduceFn | None = None,
    ) -> None:
        if not isinstance(controller, ConditionalGateController):
            raise TypeError(
                f"Expected ConditionalGateController, got {type(controller).__name__}"
            )
        if controller.token_mode == "last_prompt_token":
            raise ValueError(
                "VLLMGateBridge rejects token_mode='last_prompt_token' on flattened "
                "continuous batches without explicit sequence boundaries (request offsets "
                "and per-request prompt latches). Re-export or configure the gate "
                "controller with token_mode='per_token' for stateless vLLM continuous "
                "batching."
            )
        if controller.token_mode != "per_token":
            raise ValueError(
                f"VLLMGateBridge only supports token_mode='per_token', got "
                f"{controller.token_mode!r}"
            )

        self.controller = controller
        self.graph_safe = bool(graph_safe)
        self._all_reduce_fn = all_reduce_fn

        self._handles: list[RemovableHandle] = []
        self._layer_states: dict[int, _VLLMLayerState] = {}
        self._running_gate: Tensor | None = None
        self._attached_model: nn.Module | None = None
        self._attached_targets: tuple[str, ...] = ()
        self._layer_invocations: int = 0
        self._target_invocations: int = 0
        self.last_similarities: dict[int, Tensor] = {}
        self.last_gates: dict[int, Tensor] = {}

    @classmethod
    def from_path(
        cls,
        path: Path | str,
        *,
        graph_safe: bool = False,
        all_reduce_fn: AllReduceFn | None = None,
    ) -> VLLMGateBridge:
        """Load a saved ``ConditionalGateController`` directory into a ``VLLMGateBridge``."""
        gate_dir = _resolve_gate_dir(path)
        controller = ConditionalGateController.load(gate_dir)
        return cls(
            controller,
            graph_safe=graph_safe,
            all_reduce_fn=all_reduce_fn,
        )

    @property
    def is_attached(self) -> bool:
        return bool(self._handles)

    @property
    def hook_count(self) -> int:
        return len(self._handles)

    @property
    def target_count(self) -> int:
        return len(self._attached_targets)

    @property
    def attached_targets(self) -> tuple[str, ...]:
        return self._attached_targets

    @property
    def invocation_count(self) -> int:
        return self._target_invocations

    def clear_telemetry(self) -> None:
        self.last_similarities.clear()
        self.last_gates.clear()

    def status(self) -> dict[str, Any]:
        """Return a JSON-serializable status snapshot for worker RPC verification."""
        return {
            "attached": self.is_attached,
            "hook_count": self.hook_count,
            "target_count": self.target_count,
            "targets": list(self._attached_targets),
            "token_mode": self.controller.token_mode,
            "gate_mode": self.controller.gate_mode,
            "gate_scorer": self.controller.gate_scorer,
            "graph_safe": self.graph_safe,
            "layer_invocations": self._layer_invocations,
            "target_invocations": self._target_invocations,
        }

    def _resolve_deltas(self) -> dict[str, GatedDeltaSpec]:
        if self.controller.deltas:
            return dict(self.controller.deltas)
        if self.controller._snapshots:
            return {
                _strip_peft_prefix(spec.module_name): spec
                for spec in self.controller._snapshots
            }
        raise ValueError(
            "VLLMGateBridge requires standalone deltas on ConditionalGateController "
            "(load from a saved gate directory or construct with deltas=...)."
        )

    def _plan_targets(
        self,
        model: nn.Module,
        layers: nn.ModuleList,
    ) -> list[_PlannedVLLMTarget]:
        deltas = self._resolve_deltas()
        full_names = {
            id(mod): _strip_peft_prefix(name) for name, mod in model.named_modules()
        }
        planned: list[_PlannedVLLMTarget] = []

        for idx, bank in self.controller.condition_vectors.items():
            if not 0 <= idx < len(layers):
                raise ValueError(
                    f"Condition layer index {idx} out of range for {len(layers)} decoder layers"
                )
            layer = layers[idx]
            layer_hidden = getattr(layer, "hidden_size", None)
            if isinstance(layer_hidden, int) and bank.shape[1] != layer_hidden:
                raise ValueError(
                    f"Condition width {bank.shape[1]} does not match layer {idx} "
                    f"hidden_size {layer_hidden}"
                )

            by_full: dict[str, nn.Module] = {
                full_names[id(mod)]: mod
                for mod in layer.modules()
                if id(mod) in full_names
            }
            by_rel: dict[str, nn.Module] = {
                rel_name: mod for rel_name, mod in layer.named_modules() if rel_name
            }

            layer_specs = [spec for spec in deltas.values() if spec.layer_index == idx]
            before = len(planned)
            for spec in layer_specs:
                clean_name = _strip_peft_prefix(spec.module_name)
                mod = by_full.get(clean_name)
                if mod is None:
                    rel = _extract_layer_relative_name(clean_name)
                    if rel is not None:
                        mod = by_rel.get(rel)
                if mod is None:
                    raise ValueError(
                        f"Target module {spec.module_name!r} not found in decoder layer {idx}"
                    )

                in_full, out_full, in_local, tp_rank, tp_size = (
                    _inspect_linear_geometry(mod, spec.module_name)
                )
                if spec.lora_a.shape[1] != in_full or spec.lora_b.shape[0] != out_full:
                    raise ValueError(
                        f"Delta shape mismatch for {spec.module_name!r}: "
                        f"delta ({spec.lora_b.shape[0]}, {spec.lora_a.shape[1]}) vs "
                        f"module ({out_full}, {in_full})"
                    )
                if spec.row_scale is not None and spec.row_scale.shape[0] != out_full:
                    raise ValueError(
                        f"row_scale shape {tuple(spec.row_scale.shape)} does not match "
                        f"output_size {out_full} on {spec.module_name!r}"
                    )

                start_col = tp_rank * in_local
                end_col = start_col + in_local
                lora_a_shard = (
                    spec.lora_a[:, start_col:end_col]
                    .detach()
                    .to(device="cpu", dtype=torch.float32, copy=True)
                    .contiguous()
                )
                reduce_results = bool(getattr(mod, "reduce_results", True))
                all_reduce_fn: AllReduceFn | None = None
                if tp_size > 1 and reduce_results:
                    all_reduce_fn = _resolve_tp_all_reduce(
                        mod, self._all_reduce_fn, spec.module_name
                    )

                planned.append(
                    _PlannedVLLMTarget(
                        module=mod,
                        spec=spec,
                        lora_a_shard=lora_a_shard,
                        tp_rank=tp_rank,
                        tp_size=tp_size,
                        reduce_results=reduce_results,
                        all_reduce_fn=all_reduce_fn,
                    )
                )

            sensor_only = (
                self.controller.gate_mode == "sensor"
                and self.controller.sensor_layer == idx
                and len(self.controller.condition_vectors) > 1
            )
            if len(planned) == before and not sensor_only:
                raise ValueError(
                    f"No matching target modules found in condition layer {idx}"
                )

        if not planned:
            raise ValueError("No matching target modules found in any condition layer")
        return planned

    def attach(self, model: nn.Module) -> VLLMGateBridge:
        """Validate targets and attach forward hooks to a vLLM-compatible ``nn.Module``."""
        if not isinstance(model, nn.Module):
            raise TypeError(f"Expected torch.nn.Module, got {type(model).__name__}")
        existing = getattr(model, "_heathen_gate_controller", None)
        if existing is not None and existing is not self:
            raise ValueError(
                "Model already has an attached gate controller; detach or "
                "replace=True before attaching another"
            )

        layers = get_decoder_layers(cast(Any, model))
        planned = self._plan_targets(model, layers)

        self.detach()
        self.clear_telemetry()

        try:
            if self.controller.gate_mode in ("sticky_max", "sensor"):
                self._handles.append(
                    model.register_forward_pre_hook(self._begin_forward)
                )
                self._handles.append(
                    model.register_forward_hook(self._end_forward, always_call=True)
                )
            for idx in self.controller.condition_vectors:
                self._hook_layer(layers[idx], idx)
            for target in planned:
                self._hook_target(target)
        except BaseException:
            self.detach()
            raise

        self._attached_model = model
        self._attached_targets = tuple(t.spec.module_name for t in planned)
        cast(Any, model)._heathen_gate_controller = self
        return self

    def _begin_forward(self, _mod: nn.Module, _args: tuple[Any, ...]) -> None:
        self._running_gate = None

    def _end_forward(
        self, _mod: nn.Module, _args: tuple[Any, ...], _output: Any
    ) -> None:
        self._running_gate = None

    def _hook_layer(self, layer: nn.Module, idx: int) -> None:
        state = _VLLMLayerState()
        self._layer_states[idx] = state
        cfg = self.controller.layer_configs[idx]
        bank = self.controller.condition_vectors[idx]
        center = self.controller.condition_centers.get(idx)
        probe_bias = self.controller.probe_biases.get(idx, 0.0)
        first_layer = min(self.controller.condition_vectors)
        last_layer = max(self.controller.condition_vectors)
        is_sensor_follower = (
            self.controller.gate_mode == "sensor"
            and self.controller.sensor_layer is not None
            and idx != self.controller.sensor_layer
        )
        graph_safe = self.graph_safe

        # Pre-cache tensors on layer device at attach() time so graph capture incurs zero H2D copies.
        bank_cache: dict[torch.device, Tensor] = {}
        center_cache: dict[torch.device, Tensor] = {}
        init_dev = _infer_module_device(layer)
        if init_dev is not None:
            with torch.inference_mode(False):
                bank_cache[init_dev] = bank.to(
                    device=init_dev, dtype=torch.float32
                ).clone()
                if center is not None:
                    center_cache[init_dev] = center.to(
                        device=init_dev, dtype=torch.float32
                    ).clone()

        def pre(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            effective_hidden = _extract_vllm_residual(args, kwargs, bank.shape[1], idx)
            self._layer_invocations += 1
            if idx == first_layer:
                self._running_gate = None

            if is_sensor_follower:
                if self._running_gate is None:
                    raise RuntimeError(
                        f"Sensor layer {self.controller.sensor_layer} did not execute "
                        f"before condition layer {idx}"
                    )
                gate = self._running_gate
                if gate.device != effective_hidden.device:
                    gate = gate.to(effective_hidden.device)
                state.current_gate = gate
                if not graph_safe:
                    self.last_gates[idx] = gate.detach().cpu()
                return

            dev = effective_hidden.device
            if dev not in bank_cache:
                with torch.inference_mode(False):
                    bank_cache[dev] = bank.to(device=dev, dtype=torch.float32).clone()
                    if center is not None:
                        center_cache[dev] = center.to(
                            device=dev, dtype=torch.float32
                        ).clone()

            if self.controller.gate_scorer == "linear_probe":
                sim = compute_linear_probe_score(
                    effective_hidden,
                    bank_cache[dev],
                    bias=probe_bias,
                    center=center_cache.get(dev),
                )
            else:
                sim = compute_cosine_similarity(
                    effective_hidden,
                    bank_cache[dev],
                    center=center_cache.get(dev),
                )

            gate = compute_gate(
                sim,
                threshold=cfg.threshold,
                temperature=cfg.temperature,
                deadzone=cfg.deadzone,
            ).unsqueeze(-1)

            if self.controller.gate_mode == "sticky_max":
                prev = self._running_gate
                if prev is not None and prev.shape == gate.shape:
                    prev_dev = prev if prev.device == dev else prev.to(dev)
                    gate = torch.maximum(prev_dev, gate)
                self._running_gate = gate.detach()
            elif (
                self.controller.gate_mode == "sensor"
                and idx == self.controller.sensor_layer
            ):
                self._running_gate = gate.detach()

            state.current_gate = gate
            if not graph_safe:
                self.last_similarities[idx] = sim.detach().cpu()
                self.last_gates[idx] = gate.detach().cpu()

        def post(_mod: nn.Module, _args: tuple[Any, ...], _output: Any) -> None:
            state.current_gate = None
            if idx == last_layer:
                self._running_gate = None

        self._handles.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
        self._handles.append(layer.register_forward_hook(post, always_call=True))

    def _hook_target(self, target: _PlannedVLLMTarget) -> None:
        spec = target.spec
        state = self._layer_states[spec.layer_index]
        graph_safe = self.graph_safe
        tp_size = target.tp_size
        reduce_results = target.reduce_results
        all_reduce_fn = target.all_reduce_fn
        expected_in_local = int(target.lora_a_shard.shape[1])

        factors_cache: dict[torch.device, tuple[Tensor, Tensor]] = {}
        rs_cache: dict[torch.device, Tensor] = {}
        init_dev = _infer_module_device(target.module)
        if init_dev is not None:
            with torch.inference_mode(False):
                factors_cache[init_dev] = (
                    target.lora_a_shard.to(
                        device=init_dev, dtype=torch.float32
                    ).clone(),
                    spec.lora_b.to(device=init_dev, dtype=torch.float32).clone(),
                )
                if spec.row_scale is not None:
                    rs_cache[init_dev] = spec.row_scale.to(
                        device=init_dev, dtype=torch.float32
                    ).clone()

        def hook(
            mod: nn.Module,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            raw_output: Any,
        ) -> Any:
            self._target_invocations += 1
            if getattr(mod, "disable_adapters", False):
                return raw_output
            if state.current_gate is None:
                return raw_output

            if isinstance(raw_output, tuple):
                if len(raw_output) != 2 or not isinstance(raw_output[0], Tensor):
                    raise TypeError(
                        f"Unexpected tuple output from {spec.module_name!r}: "
                        "expected (Tensor, Tensor | None)"
                    )
                output_tensor = raw_output[0]
                returned_bias = raw_output[1]
                is_tuple_output = True
            elif isinstance(raw_output, Tensor):
                output_tensor = raw_output
                returned_bias = None
                is_tuple_output = False
            else:
                raise TypeError(
                    f"Expected Tensor or (Tensor, bias) tuple from {spec.module_name!r}, "
                    f"got {type(raw_output).__name__}"
                )

            g = _align_gate_shape(state.current_gate, output_tensor, spec.module_name)
            # Never skip TP all_reduce based on a local rank's gate reduction:
            # 1-ULP boundary differences across ranks would deadlock collectives.
            if not graph_safe and not (tp_size > 1 and reduce_results) and not g.any():
                return raw_output

            x = args[0] if args else kwargs.get("input", kwargs.get("x"))
            if not isinstance(x, Tensor):
                raise TypeError(f"Missing linear input tensor for {spec.module_name!r}")
            if x.shape[-1] != expected_in_local:
                raise ValueError(
                    f"Input width {x.shape[-1]} does not match expected local width "
                    f"{expected_in_local} on {spec.module_name!r}"
                )

            dev = output_tensor.device
            if dev not in factors_cache:
                with torch.inference_mode(False):
                    factors_cache[dev] = (
                        target.lora_a_shard.to(device=dev, dtype=torch.float32).clone(),
                        spec.lora_b.to(device=dev, dtype=torch.float32).clone(),
                    )
            a_shard, b_full = factors_cache[dev]

            base_layer = getattr(mod, "base_layer", mod)
            mod_bias = getattr(base_layer, "bias", None)
            skip_bias_add = bool(getattr(mod, "skip_bias_add", False))
            included_bias: Tensor | None = (
                mod_bias
                if (
                    isinstance(mod_bias, Tensor)
                    and not skip_bias_add
                    and returned_bias is None
                )
                else None
            )
            if tp_size > 1 and not reduce_results and included_bias is not None:
                raise ValueError(
                    f"Unsupported RowParallelLinear config on {spec.module_name!r}: "
                    "tp_size > 1 with reduce_results=False and non-deferred bias"
                )

            with torch.amp.autocast(dev.type, enabled=False):
                x_f32 = (
                    x.float()
                    if x.device == dev
                    else x.to(device=dev, dtype=torch.float32)
                )
                rank_proj = F.linear(x_f32, a_shard)
                if tp_size > 1 and reduce_results:
                    assert all_reduce_fn is not None
                    rank_proj = all_reduce_fn(rank_proj)
                delta = spec.scaling * F.linear(rank_proj, b_full)
                steered_f32 = output_tensor.float() + g.float() * delta

                if spec.row_scale is not None:
                    if dev not in rs_cache:
                        with torch.inference_mode(False):
                            rs_cache[dev] = spec.row_scale.to(
                                device=dev, dtype=torch.float32
                            ).clone()
                    s_g = 1.0 + g.float() * (rs_cache[dev] - 1.0)
                    if included_bias is not None:
                        b_dev = (
                            included_bias.detach().float()
                            if included_bias.device == dev
                            else included_bias.detach().to(
                                device=dev, dtype=torch.float32
                            )
                        )
                        steered_f32 = b_dev + (steered_f32 - b_dev) * s_g
                    else:
                        steered_f32 = steered_f32 * s_g

                steered = steered_f32.to(output_tensor.dtype)

            result = torch.where(g == 0, output_tensor, steered)
            if is_tuple_output:
                return result, returned_bias
            return result

        self._handles.append(
            target.module.register_forward_hook(hook, with_kwargs=True)
        )

    def detach(self) -> None:
        """Remove all hooks and release runtime state from the attached model."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._layer_states.clear()
        self._running_gate = None
        if (
            self._attached_model is not None
            and getattr(self._attached_model, "_heathen_gate_controller", None) is self
        ):
            delattr(self._attached_model, "_heathen_gate_controller")
        self._attached_model = None
        self._attached_targets = ()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.detach()


def attach_gate_to_vllm_model(
    model: nn.Module,
    controller_or_path: ConditionalGateController | Path | str,
    *,
    graph_safe: bool = False,
    all_reduce_fn: AllReduceFn | None = None,
) -> VLLMGateBridge:
    """Attach a ``ConditionalGateController`` (or saved gate directory) to a vLLM V1 model."""
    if isinstance(controller_or_path, ConditionalGateController):
        bridge = VLLMGateBridge(
            controller_or_path,
            graph_safe=graph_safe,
            all_reduce_fn=all_reduce_fn,
        )
    else:
        bridge = VLLMGateBridge.from_path(
            controller_or_path,
            graph_safe=graph_safe,
            all_reduce_fn=all_reduce_fn,
        )
    return bridge.attach(model)


class HeathenVLLMWorkerExtension:
    """vLLM ``worker_extension_cls`` mixin for atomic RPC attach/detach of Heathen gates.

    Compatible with ``LLM(..., worker_extension_cls="heathen.integrations.vllm_gate.HeathenVLLMWorkerExtension", enforce_eager=True)``
    and ``llm.collective_rpc("attach_heathen_gate", ...)`` without importing ``vllm``.

    Important vLLM runtime requirements:
    - **Launch vLLM with ``enforce_eager=True``** (or recapture CUDA graphs after
      attaching): CUDA graphs captured at engine start-up replay kernels without
      executing Python forward hooks registered later over RPC, which can silently
      bypass the gate during decode even when ``status()["attached"]`` is ``True``.
    - **Invalidate prefix caches after every gate change**: call
      ``llm.reset_prefix_cache()`` after ``attach_heathen_gate`` (including
      ``replace=True``) or ``detach_heathen_gate`` so subsequent requests do not
      reuse stale KV prefix blocks computed under a prior gate state.
    - **Single active bridge per model**: attaching a second concurrent bridge to
      the same loaded model is rejected to prevent order-dependent multiplicative
      hook composition; detach or pass ``replace=True`` on the existing bridge name.
    """

    def _get_heathen_bridge_registry(self) -> dict[str, VLLMGateBridge]:
        registry = getattr(self, "_heathen_gate_bridges", None)
        if registry is None:
            registry = {}
            cast(Any, self)._heathen_gate_bridges = registry
        return registry

    def _detect_enforce_eager(self) -> bool | None:
        vllm_config = getattr(self, "vllm_config", None)
        runner = getattr(self, "model_runner", None)
        candidates = (
            getattr(getattr(vllm_config, "model_config", None), "enforce_eager", None),
            getattr(getattr(self, "model_config", None), "enforce_eager", None),
            getattr(getattr(runner, "model_config", None), "enforce_eager", None),
            getattr(runner, "enforce_eager", None),
            getattr(self, "enforce_eager", None),
        )
        for value in candidates:
            if isinstance(value, bool):
                return value
        return None

    def _resolve_worker_model(self) -> nn.Module:
        get_model = getattr(self, "get_model", None)
        if callable(get_model):
            model = get_model()
            if isinstance(model, nn.Module):
                return model
        runner = getattr(self, "model_runner", None)
        runner_model = getattr(runner, "model", None)
        if isinstance(runner_model, nn.Module):
            return runner_model
        direct_model = getattr(self, "model", None)
        if isinstance(direct_model, nn.Module):
            return direct_model
        raise RuntimeError(
            "Worker does not expose a loaded torch.nn.Module via get_model(), "
            "model_runner.model, or model."
        )

    def attach_heathen_gate(
        self,
        controller_or_path: ConditionalGateController | Path | str,
        *,
        name: str = "default",
        graph_safe: bool = False,
        all_reduce_fn: AllReduceFn | None = None,
        replace: bool = True,
    ) -> dict[str, Any]:
        """Atomically attach (or replace) a named ``VLLMGateBridge`` on the worker's loaded model.

        When ``replace=True`` and ``name`` is already attached, the replacement
        bridge is loaded and validated against the loaded model before detaching
        the previous bridge. If ``new_bridge.attach(model)`` fails, the previous
        bridge is cleanly restored so the worker never serves ungated output.

        Runtime requirements for vLLM RPC attachment:
        - Launch vLLM with ``enforce_eager=True`` (CUDA graphs captured before RPC
          attach do not execute newly registered Python hooks).
        - Call ``llm.reset_prefix_cache()`` after attaching or replacing a gate
          so cached KV blocks from prior gate states are not reused.
        """
        if not name or not isinstance(name, str):
            raise ValueError(
                f"Gate bridge name must be a non-empty string, got {name!r}"
            )
        registry = self._get_heathen_bridge_registry()
        existing = registry.get(name)
        if existing is not None and not replace:
            raise ValueError(
                f"Heathen gate bridge {name!r} is already attached on this worker"
            )

        model = self._resolve_worker_model()
        attached_controller = getattr(model, "_heathen_gate_controller", None)
        if attached_controller is not None and attached_controller is not existing:
            raise ValueError(
                "Model already has an attached gate controller; detach or "
                "replace=True before attaching another"
            )

        # Load and validate the replacement BEFORE detaching the active bridge.
        if isinstance(controller_or_path, ConditionalGateController):
            new_bridge = VLLMGateBridge(
                controller_or_path,
                graph_safe=graph_safe,
                all_reduce_fn=all_reduce_fn,
            )
        else:
            new_bridge = VLLMGateBridge.from_path(
                controller_or_path,
                graph_safe=graph_safe,
                all_reduce_fn=all_reduce_fn,
            )
        layers = get_decoder_layers(cast(Any, model))
        new_bridge._plan_targets(model, layers)

        if existing is not None:
            was_attached = existing.is_attached
            previous_model = existing._attached_model
            existing.detach()
            try:
                new_bridge.attach(model)
            except BaseException:
                new_bridge.detach()
                if was_attached and previous_model is not None:
                    try:
                        existing.attach(previous_model)
                    except BaseException:
                        registry.pop(name, None)
                        raise
                    registry[name] = existing
                raise
        else:
            new_bridge.attach(model)

        registry[name] = new_bridge

        enforce_eager = self._detect_enforce_eager()
        runtime_notes: list[str] = []
        if enforce_eager is not True:
            runtime_notes.append(
                "vLLM RPC gate attachment requires enforce_eager=True (or CUDA graph "
                "recapture); CUDA graphs captured before RPC attach will replay without "
                "running newly registered Python hooks."
            )
        runtime_notes.append(
            "Call llm.reset_prefix_cache() after attach/replace/detach so requests do "
            "not reuse stale KV prefix blocks computed under the previous gate state."
        )
        warnings.warn(" ".join(runtime_notes), RuntimeWarning, stacklevel=2)

        status = new_bridge.status()
        status["name"] = name
        status["runtime_notes"] = runtime_notes
        return status

    def detach_heathen_gate(self, name: str | None = None) -> dict[str, Any]:
        """Detach one named bridge (or all bridges when ``name is None``).

        Callers should invoke ``llm.reset_prefix_cache()`` after detaching so
        subsequent requests do not reuse KV prefix blocks computed while the gate
        was attached.
        """
        registry = self._get_heathen_bridge_registry()
        detached: list[str] = []
        if name is None:
            for key in list(registry):
                registry.pop(key).detach()
                detached.append(key)
        else:
            bridge = registry.pop(name, None)
            if bridge is not None:
                bridge.detach()
                detached.append(name)
        return {
            "detached": detached,
            "remaining": sorted(registry.keys()),
        }

    def heathen_gate_status(self) -> dict[str, Any]:
        """Return JSON-serializable status for all bridges installed on this worker."""
        registry = self._get_heathen_bridge_registry()
        return {
            "active_count": sum(1 for b in registry.values() if b.is_attached),
            "bridges": {
                key: bridge.status() for key, bridge in sorted(registry.items())
            },
        }


__all__ = [
    "AllReduceFn",
    "HeathenVLLMWorkerExtension",
    "VLLMGateBridge",
    "attach_gate_to_vllm_model",
]
