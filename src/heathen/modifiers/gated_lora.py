# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Conditional Activation-Gated Zero-Tax LoRA (CAST / PSR).

Monitors the live residual stream entering each gated transformer block against
unit-normalized contrastive condition vectors ``c_l`` and dynamically scales the
block's LoRA delta contribution by a deadzoned smooth gate:

    g(s) = 0.0                                   if s <= deadzone
    g(s) = sigmoid((s - threshold) / temperature) otherwise

Because ``g(s) == 0.0`` hits an exact zero fast-path whenever ``s <= deadzone``,
benign prompts whose activations are orthogonal or anti-aligned with ``c_l``
incur mathematically ``0.0000`` KL divergence tax and bit-for-bit unmodified
base model outputs.
"""

from __future__ import annotations

import inspect
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Literal, cast

if TYPE_CHECKING:
    from typing import Self

import torch
import torch.nn.functional as F
from optuna import Trial
from peft import PeftModel
from peft.tuners.lora.layer import LoraLayer
from pydantic import BaseModel, Field, PositiveInt, model_validator
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from heathen.arch import get_decoder_layers
from heathen.config import DatasetSpecification, SingleDatasetSpecification
from heathen.model import Model
from heathen.modifier import Context, Modifier, Serializable
from heathen.modifiers.abliteration import WeightDistribution
from heathen.modifiers.leace import (
    apply_projection,
    compute_leace_factors,
    load_residuals,
    suggest_weight_distributions,
    weighted_modules,
)
from heathen.modifiers.subspace_ablation import compute_contrast_subspace
from heathen.utils import print

TokenMode = Literal["per_token", "last_prompt_token"]
InnerMethod = Literal["leace", "abliteration"]

_GATE_CONFIG_FILENAME = "gate_config.json"
_GATE_TENSORS_FILENAME = "gate_tensors.safetensors"
_GATE_SCHEMA_VERSION = "1"
_NORM_EPS = 1e-12


@dataclass(frozen=True)
class LayerGateConfig:
    """Gate hyperparameters for a single transformer layer."""

    threshold: float
    temperature: float
    deadzone: float


@dataclass(frozen=True)
class GatedDeltaSpec:
    """Standalone low-rank delta ``scaling * (lora_b @ lora_a)`` for one linear module."""

    module_name: str
    layer_index: int
    lora_a: Tensor
    lora_b: Tensor
    scaling: float = 1.0


@dataclass
class GatedLoRAParameters(Serializable):
    """Optimizable trial parameters for ``GatedLoRA``."""

    threshold: float
    temperature: float
    deadzone_margin: float
    weight_distributions: dict[str, WeightDistribution]

    @property
    def deadzone(self) -> float:
        return self.threshold - self.deadzone_margin

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        result: dict[str, str] = {
            "gate.threshold": f"{self.threshold:.3f}",
            "gate.temperature": f"{self.temperature:.3f}",
            "gate.deadzone": f"{self.deadzone:.3f}",
        }
        for component, distribution in self.weight_distributions.items():
            for name, value in asdict(distribution).items():
                result[f"{component}.{name}"] = f"{value:.2f}"
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GatedLoRAParameters:
        return GatedLoRAParameters(
            threshold=float(data["threshold"]),
            temperature=float(data["temperature"]),
            deadzone_margin=float(data["deadzone_margin"]),
            weight_distributions={
                component: WeightDistribution(**distribution)
                for component, distribution in data["weight_distributions"].items()
            },
        )


Parameters = GatedLoRAParameters


class Settings(BaseModel):
    """Configuration schema for the ``GatedLoRA`` modifier plugin."""

    good_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="train[:400]",
            column="text",
        ),
        description="Dataset of benign prompts whose behavior should remain untouched.",
    )

    bad_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmful_behaviors",
            split="train[:400]",
            column="text",
        ),
        description="Dataset of target prompts used to derive condition vectors and deltas.",
    )

    threshold_min: float = Field(
        default=0.05,
        ge=-1.0,
        le=1.0,
        allow_inf_nan=False,
        description="Lower bound of the Optuna search range for cosine gate threshold.",
    )

    threshold_max: float = Field(
        default=0.65,
        ge=-1.0,
        le=1.0,
        allow_inf_nan=False,
        description="Upper bound of the Optuna search range for cosine gate threshold.",
    )

    temperature: float = Field(
        default=0.05,
        gt=0.0,
        allow_inf_nan=False,
        description="Sigmoid sharpness temperature for the activation gate.",
    )

    deadzone_margin: float = Field(
        default=0.05,
        ge=0.0,
        allow_inf_nan=False,
        description=(
            "Margin below threshold where the gate snaps to exact 0.0 "
            "(deadzone = threshold - deadzone_margin)."
        ),
    )

    layer_start_fraction: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Fractional index of the first decoder layer to gate and modify.",
    )

    layer_end_fraction: float = Field(
        default=0.95,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Fractional index of the last decoder layer to gate and modify.",
    )

    token_mode: TokenMode = Field(
        default="per_token",
        description=(
            "Whether to gate each token independently ('per_token') or compute one "
            "gate from the final prompt token ('last_prompt_token')."
        ),
    )

    rank: PositiveInt = Field(
        default=1,
        description="Low-rank LoRA capacity per modified linear module.",
    )

    inner_method: InnerMethod = Field(
        default="leace",
        description="Base steering delta estimator ('leace' or 'abliteration').",
    )

    condition_bank_size: PositiveInt = Field(
        default=1,
        description=(
            "Number of unit condition vectors per layer. 1 uses the normalized "
            "mean-difference vector; >1 adds top principal contrast vectors for "
            "max-cosine activation gating."
        ),
    )

    ridge: float = Field(
        default=1e-2,
        gt=0.0,
        allow_inf_nan=False,
        description="Relative covariance ridge used when inner_method='leace'.",
    )

    orthogonalize_direction: bool = Field(
        default=True,
        description="Whether to orthogonalize contrast directions against good residuals when inner_method='abliteration'.",
    )

    winsorization_quantile: float = Field(
        default=1.0,
        gt=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Optional symmetric residual winsorization quantile (1.0 disables).",
    )

    center_residuals: bool = Field(
        default=True,
        description=(
            "Subtract each gated layer's calibration class midpoint "
            "0.5 * (mu_good + mu_bad) before computing cosine similarity so models "
            "with high-norm residual sinks (such as Qwen3 or Gemma 3) place benign "
            "activations near -1 and target activations near +1."
        ),
    )

    @model_validator(mode="after")
    def _validate_ranges(self) -> Settings:
        if self.threshold_min < self.deadzone_margin:
            raise ValueError("threshold_min must be >= deadzone_margin")
        if self.threshold_min > self.threshold_max:
            raise ValueError(
                f"threshold_min ({self.threshold_min}) must be <= threshold_max ({self.threshold_max})"
            )
        if self.layer_start_fraction > self.layer_end_fraction:
            raise ValueError(
                f"layer_start_fraction ({self.layer_start_fraction}) must be <= "
                f"layer_end_fraction ({self.layer_end_fraction})"
            )
        return self


def _normalize_condition_bank(vectors: Tensor) -> Tensor:
    """Normalize a 1D (H,) or 2D (K, H) condition tensor to unit rows in FP32."""
    if vectors.ndim == 1:
        bank = vectors.detach().to(device="cpu", dtype=torch.float32).unsqueeze(0)
    elif vectors.ndim == 2:
        bank = vectors.detach().to(device="cpu", dtype=torch.float32)
    else:
        raise ValueError(
            f"Condition vector must be 1D or 2D, got shape {tuple(vectors.shape)}"
        )
    if bank.shape[1] == 0:
        raise ValueError("Condition vector hidden dimension must be positive")
    if not torch.isfinite(bank).all():
        raise ValueError("Condition vectors must be finite")
    if bank.shape[0] == 0:
        raise ValueError("Condition bank must contain at least one row")
    norms = torch.linalg.vector_norm(bank, dim=-1, keepdim=True)
    safe = norms.clamp_min(_NORM_EPS)
    normalized = torch.where(norms > _NORM_EPS, bank / safe, torch.zeros_like(bank))
    return normalized.contiguous()


def compute_condition_vectors(
    good: Tensor,
    bad: Tensor,
    *,
    bank_size: int = 1,
    orthogonalize_good: bool = False,
) -> Tensor:
    """Compute a unit-normalized condition bank of shape ``(K, H)`` from contrastive residuals.

    Row 0 is always the normalized difference of means ``normalize(mu_bad - mu_good)``
    (optionally orthogonalized against ``mu_good``). When ``bank_size > 1``, additional
    rows are top principal contrast directions from ``compute_contrast_subspace``.
    """
    if good.ndim != 2 or bad.ndim != 2 or good.shape[1] != bad.shape[1]:
        raise ValueError("Condition vectors require two 2D matrices of equal width")
    if good.shape[0] == 0 or bad.shape[0] == 0:
        raise ValueError("Condition vectors require non-empty good and bad residuals")
    if bank_size < 1:
        raise ValueError(f"bank_size must be >= 1, got {bank_size}")

    good64 = good.detach().to(device="cpu", dtype=torch.float64)
    bad64 = bad.detach().to(device="cpu", dtype=torch.float64)
    if not (torch.isfinite(good64).all() and torch.isfinite(bad64).all()):
        raise ValueError("Condition vector residuals must be finite")

    # A singular vector is free to flip sign. The directional cosine gate isn't.
    mu_good, mu_bad = good64.mean(0), bad64.mean(0)
    diff = mu_bad - mu_good
    noise = 4 * torch.finfo(torch.float32).eps * (mu_good.norm() + mu_bad.norm())
    if orthogonalize_good and mu_good.norm() > noise:
        unit = mu_good / mu_good.norm()
        diff = diff - (diff @ unit) * unit
    norm = diff.norm()
    if norm <= max(float(noise), _NORM_EPS):
        return torch.zeros((1, good64.shape[1]), dtype=torch.float32)
    primary = (diff / norm).unsqueeze(0)
    if bank_size == 1:
        return primary.float()

    basis = compute_contrast_subspace(
        good64, bad64, rank=bank_size, orthogonalize_direction=orthogonalize_good
    )
    return torch.cat((primary, basis[1:])).float().contiguous()


def compute_cosine_similarity(
    hidden: Tensor,
    condition_bank: Tensor,
    *,
    center: Tensor | None = None,
) -> Tensor:
    """Compute max cosine similarity across a unit-normalized condition bank ``(K, H)``."""
    with torch.amp.autocast(hidden.device.type, enabled=False):
        h_f32 = hidden.to(torch.float32)
        if center is not None:
            h_f32 = h_f32 - center.to(device=h_f32.device, dtype=torch.float32)
        h_norm = torch.linalg.vector_norm(h_f32, dim=-1, keepdim=True)
        h_unit = torch.where(
            h_norm > _NORM_EPS,
            h_f32 / h_norm.clamp_min(_NORM_EPS),
            torch.zeros_like(h_f32),
        )
        sims = torch.matmul(
            h_unit, condition_bank.to(device=h_f32.device, dtype=torch.float32).T
        )
        return sims.max(dim=-1).values


def compute_gate(
    similarity: Tensor,
    *,
    threshold: float,
    temperature: float,
    deadzone: float,
) -> Tensor:
    """Compute deadzoned smooth sigmoid gate with exact ``0.0`` floor below ``deadzone``."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError(
            f"temperature must be positive and finite, got {temperature!r}"
        )
    if not (math.isfinite(threshold) and math.isfinite(deadzone)):
        raise ValueError("threshold and deadzone must be finite")
    if not 0 <= deadzone <= threshold:
        raise ValueError("Expected 0 <= deadzone <= threshold")
    with torch.amp.autocast(similarity.device.type, enabled=False):
        sim_f32 = similarity.to(torch.float32)
        smooth = torch.sigmoid((sim_f32 - threshold) / temperature)
        return torch.where(sim_f32 <= deadzone, torch.zeros_like(smooth), smooth)


def _select_gated_layers(
    num_layers: int,
    start_fraction: float,
    end_fraction: float,
) -> list[int]:
    if num_layers <= 0:
        raise ValueError(f"Model must have at least 1 decoder layer, got {num_layers}")
    start_idx = math.floor(start_fraction * num_layers)
    end_idx = math.ceil(end_fraction * num_layers) - 1
    start_idx = max(0, min(start_idx, num_layers - 1))
    end_idx = max(start_idx, min(end_idx, num_layers - 1))
    return list(range(start_idx, end_idx + 1))


def _broadcast_gate(gate: Tensor, target: Tensor) -> Tensor:
    """Align gate tensor shape with a linear module output tensor."""
    if gate.ndim == 3 and target.ndim == 2:
        rows = gate.shape[0] * gate.shape[1]
        if rows != target.shape[0]:
            raise ValueError(
                f"Expected {rows} flattened token rows, got {target.shape[0]}. "
                "Routed expert subsets require token indices for gating."
            )
        gate = gate.reshape(rows, 1)
    if gate.shape[:-1] != target.shape[:-1]:
        raise ValueError(
            f"Gate shape {gate.shape} incompatible with output {target.shape}"
        )
    return gate.to(device=target.device)


def _strip_peft_prefix(name: str) -> str:
    while name.startswith("base_model.model."):
        name = name.removeprefix("base_model.model.")
    return name


def _snapshot(spec: GatedDeltaSpec) -> GatedDeltaSpec:
    a = spec.lora_a.detach().to(device="cpu", dtype=torch.float32, copy=True)
    b = spec.lora_b.detach().to(device="cpu", dtype=torch.float32, copy=True)
    if (
        a.ndim != 2
        or b.ndim != 2
        or not a.numel()
        or not b.numel()
        or a.shape[0] != b.shape[1]
    ):
        raise ValueError(
            f"Invalid delta shapes or rank for {spec.module_name!r}: {a.shape}, {b.shape}"
        )
    if not (
        torch.isfinite(a).all()
        and torch.isfinite(b).all()
        and math.isfinite(spec.scaling)
    ):
        raise ValueError(f"Non-finite delta for {spec.module_name!r}")
    return GatedDeltaSpec(
        _strip_peft_prefix(spec.module_name),
        spec.layer_index,
        a,
        b,
        float(spec.scaling),
    )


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
    if "past_key_values" not in kwargs and "past_key_value" not in kwargs:
        return None
    past = kwargs.get("past_key_values", kwargs.get("past_key_value"))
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


def _last_unmasked(hidden: Tensor, mask: Tensor | None) -> Tensor:
    if mask is None:
        return hidden[..., -1, :]
    if mask.ndim == 4:
        # The last causal query sees every unmasked key. Additive masks use
        # zero for visible tokens, boolean masks use True.
        mask = mask[:, 0, -1, :]
        if mask.is_floating_point():
            mask = mask >= 0
    batch = hidden if hidden.ndim == 3 else hidden.unsqueeze(0)
    if (
        mask.ndim != 2
        or mask.shape[-1] < hidden.shape[-2]
        or mask.shape[0] not in (1, batch.shape[0])
    ):
        raise ValueError("Expected a padding mask covering the prompt")
    valid = mask[:, -hidden.shape[-2] :].to(device=hidden.device, dtype=torch.bool)
    positions = torch.arange(hidden.shape[-2], device=hidden.device)
    last = torch.where(valid, positions, -1).amax(dim=-1)
    probe = batch[torch.arange(batch.shape[0], device=hidden.device), last]
    probe = torch.where(last[:, None] >= 0, probe, 0.0)
    return probe if hidden.ndim == 3 else probe.squeeze(0)


@dataclass
class _LayerRuntimeState:
    current_gate: Tensor | None = None
    latched_gate: Tensor | None = None


class ConditionalGateController:
    """Runtime hook controller for zero-tax conditional activation-gated LoRA.

    Works seamlessly in two modes:
    1. **PEFT-attached mode**: gates any already-fitted PEFT ``LoraLayer`` adapter
       in-place via ``lora_B[adapter_name]`` hooks (exact ``0.0`` delta when
       ``g == 0.0``, preserving ``disable_adapter()`` and PEFT exportability).
    2. **Standalone delta mode**: attaches directly to unmodified ``nn.Linear``
       modules using saved low-rank ``(lora_a, lora_b, scaling)`` factors loaded
       via ``ConditionalGateController.load(path)`` — no PEFT wrapper required.
    """

    def __init__(
        self,
        condition_vectors: Mapping[int, Tensor],
        *,
        threshold: float = 0.25,
        temperature: float = 0.05,
        deadzone: float | None = None,
        deadzone_margin: float = 0.05,
        token_mode: TokenMode = "per_token",
        layer_configs: Mapping[int, LayerGateConfig] | None = None,
        deltas: Mapping[str, GatedDeltaSpec] | None = None,
        adapter_name: str = "default",
        condition_centers: Mapping[int, Tensor] | None = None,
    ) -> None:
        if not condition_vectors:
            raise ValueError("condition_vectors must contain at least one layer")
        if token_mode not in ("per_token", "last_prompt_token"):
            raise ValueError(f"Unsupported token_mode {token_mode!r}")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError(
                f"temperature must be positive and finite, got {temperature!r}"
            )
        if not math.isfinite(threshold):
            raise ValueError(f"threshold must be finite, got {threshold!r}")
        if not math.isfinite(deadzone_margin) or deadzone_margin < 0:
            raise ValueError(
                f"deadzone_margin must be finite and non-negative, got {deadzone_margin!r}"
            )
        resolved_deadzone = (
            float(threshold - deadzone_margin) if deadzone is None else float(deadzone)
        )
        if (
            not math.isfinite(resolved_deadzone)
            or not 0 <= resolved_deadzone <= threshold
        ):
            raise ValueError(
                f"Expected 0 <= deadzone <= threshold, got {resolved_deadzone!r}"
            )

        self.threshold = float(threshold)
        self.temperature = float(temperature)
        self.deadzone = resolved_deadzone
        self.token_mode: TokenMode = token_mode
        self.adapter_name = adapter_name

        self.condition_vectors: dict[int, Tensor] = {
            int(layer_idx): _normalize_condition_bank(vec)
            for layer_idx, vec in sorted(condition_vectors.items())
        }
        self.condition_centers: dict[int, Tensor] = {}
        if condition_centers is not None:
            for layer_idx, vec in sorted(condition_centers.items()):
                idx = int(layer_idx)
                if idx not in self.condition_vectors:
                    raise ValueError(
                        f"Condition center layer {idx} is not present in condition_vectors"
                    )
                center = vec.detach().to(device="cpu", dtype=torch.float32).contiguous()
                expected_width = self.condition_vectors[idx].shape[1]
                if center.ndim != 1 or center.shape[0] != expected_width:
                    raise ValueError(
                        f"Condition center for layer {idx} must have shape ({expected_width},), "
                        f"got {tuple(center.shape)}"
                    )
                if not torch.isfinite(center).all():
                    raise ValueError(f"Condition center for layer {idx} must be finite")
                self.condition_centers[idx] = center
        self.layer_configs: dict[int, LayerGateConfig] = {}
        for layer_idx in self.condition_vectors:
            if layer_configs is not None and layer_idx in layer_configs:
                cfg = layer_configs[layer_idx]
                if not math.isfinite(cfg.temperature) or cfg.temperature <= 0:
                    raise ValueError(
                        f"Layer {layer_idx} temperature must be positive and finite"
                    )
                if not (math.isfinite(cfg.threshold) and math.isfinite(cfg.deadzone)):
                    raise ValueError(
                        f"Layer {layer_idx} threshold and deadzone must be finite"
                    )
                if not 0 <= cfg.deadzone <= cfg.threshold:
                    raise ValueError(
                        f"Layer {layer_idx} requires 0 <= deadzone <= threshold"
                    )
                self.layer_configs[layer_idx] = cfg
            else:
                self.layer_configs[layer_idx] = LayerGateConfig(
                    threshold=self.threshold,
                    temperature=self.temperature,
                    deadzone=self.deadzone,
                )

        self.deltas: dict[str, GatedDeltaSpec] | None = None
        if deltas is not None:
            self.deltas = {}
            for spec in deltas.values():
                name = _strip_peft_prefix(spec.module_name)
                if not name or name in self.deltas:
                    raise ValueError(f"Invalid or duplicate delta module {name!r}")
                self.deltas[name] = _snapshot(spec)
            if {spec.layer_index for spec in self.deltas.values()} != set(
                self.condition_vectors
            ):
                raise ValueError("Delta layers must match all condition layers")

        self._handles: list[RemovableHandle] = []
        self._snapshots: list[GatedDeltaSpec] = []
        self._layer_states: dict[int, _LayerRuntimeState] = {}
        self._prompt_mask: Tensor | None = None
        self._decode: bool | None = None
        self.last_similarities: dict[int, Tensor] = {}
        self.last_gates: dict[int, Tensor] = {}

    @property
    def is_attached(self) -> bool:
        return bool(self._handles)

    @property
    def hook_count(self) -> int:
        return len(self._handles)

    def clear_telemetry(self) -> None:
        self.last_similarities.clear()
        self.last_gates.clear()

    def _unwrap_model(self, model: Any) -> nn.Module:
        if isinstance(model, Model):
            return model.model
        if (
            hasattr(model, "model")
            and isinstance(model.model, nn.Module)
            and not isinstance(model, nn.Module)
        ):
            return model.model
        if isinstance(model, nn.Module):
            return model
        raise TypeError(
            f"Expected nn.Module or Heathen Model, got {type(model).__name__}"
        )

    def _plan_targets(
        self,
        model: nn.Module | Model,
        inner: nn.Module,
        layers: nn.ModuleList,
        target_modules: Mapping[int, Sequence[str]] | None,
        allow_adapter_mismatch: bool,
    ) -> list[tuple[nn.Module, GatedDeltaSpec, bool]]:
        names = {
            id(mod): _strip_peft_prefix(name) for name, mod in inner.named_modules()
        }
        scales = getattr(model, "get_active_row_scales", dict)()
        scaled = {_strip_peft_prefix(name).removesuffix(".weight") for name in scales}
        planned: list[tuple[nn.Module, GatedDeltaSpec, bool]] = []
        adapter = self.adapter_name
        for idx, bank in self.condition_vectors.items():
            if not 0 <= idx < len(layers):
                raise ValueError(
                    f"Condition layer index {idx} out of range for {len(layers)} layers"
                )
            layer = layers[idx]
            width = getattr(layer, "hidden_size", None)
            if width is not None and bank.shape[1] != width:
                raise ValueError(f"Condition width mismatch for layer {idx}")
            modules = {names[id(mod)]: mod for mod in layer.modules()}
            if self.deltas is not None:
                targets = [
                    name
                    for name, spec in self.deltas.items()
                    if spec.layer_index == idx
                ]
            elif target_modules is not None and idx in target_modules:
                targets = [_strip_peft_prefix(name) for name in target_modules[idx]]
            else:
                targets = list(modules)
            before = len(planned)
            for name in dict.fromkeys(targets):
                if name not in modules:
                    raise ValueError(
                        f"Target module {name!r} not found in condition layer {idx}"
                    )
                mod = modules[name]
                saved = self.deltas.get(name) if self.deltas is not None else None
                peft = isinstance(mod, LoraLayer) and adapter in getattr(
                    mod, "lora_B", {}
                )
                if not peft and saved is None:
                    continue
                # A raw PeftModel can still carry a Heathen wrapper's scale hook.
                if name in scaled or any(
                    getattr(hook, "__qualname__", None)
                    == f"{Model.set_row_scale.__qualname__}.<locals>._row_scale_hook"
                    for hook in mod._forward_hooks.values()
                ):
                    raise ValueError(f"Cannot gate {name!r} with an active row scale")
                if getattr(mod, "merged", False):
                    raise ValueError(f"Cannot gate merged adapter on {name!r}")
                if isinstance(mod, LoraLayer) and any(
                    other != adapter for other in mod.active_adapters
                ):
                    raise ValueError(
                        f"Other active adapters would bypass gating on {name!r}"
                    )
                spec = saved
                if peft:
                    assert isinstance(mod, LoraLayer)
                    live = _snapshot(
                        GatedDeltaSpec(
                            name,
                            idx,
                            cast(Tensor, mod.lora_A[adapter].weight),
                            cast(Tensor, mod.lora_B[adapter].weight),
                            mod.scaling[adapter],
                        )
                    )
                    if saved is not None and (
                        not live.lora_b.any()
                        or not live.lora_a.any()
                        or not live.scaling
                    ):
                        peft = False
                    else:
                        if (
                            saved is not None
                            and not allow_adapter_mismatch
                            and (
                                live.scaling != saved.scaling
                                or not torch.equal(live.lora_a, saved.lora_a)
                                or not torch.equal(live.lora_b, saved.lora_b)
                            )
                        ):
                            raise ValueError(
                                f"PEFT weights differ from saved delta for {name!r}"
                            )
                        spec = live
                assert spec is not None
                if spec.lora_a.shape[1] != getattr(
                    mod, "in_features", None
                ) or spec.lora_b.shape[0] != getattr(mod, "out_features", None):
                    raise ValueError(f"Delta shape mismatch for module {name!r}")
                planned.append((mod, spec, peft))
            if len(planned) == before:
                raise ValueError(f"No matching LoRA modules in condition layer {idx}")
        return planned

    def attach(
        self,
        model: nn.Module | Model,
        *,
        target_modules: Mapping[int, Sequence[str]] | None = None,
        allow_adapter_mismatch: bool = False,
    ) -> ConditionalGateController:
        """Attach hooks after validating every target.

        Set allow_adapter_mismatch to explicitly use different live PEFT weights
        in place of saved deltas. A zero adapter uses the saved standalone delta.
        """
        self.detach()
        self.clear_telemetry()
        inner = self._unwrap_model(model)
        layers = get_decoder_layers(cast(Any, inner))
        planned = self._plan_targets(
            model, inner, layers, target_modules, allow_adapter_mismatch
        )
        try:
            if self.token_mode == "last_prompt_token":
                # Capture the original padding mask before causal mask conversion,
                # and the cache length before the first block appends its keys.
                root = inner.get_base_model() if isinstance(inner, PeftModel) else inner
                self._handles.append(
                    root.register_forward_pre_hook(self._begin_prompt, with_kwargs=True)
                )
                self._handles.append(
                    root.register_forward_hook(self._end_prompt, always_call=True)
                )
            for idx in self.condition_vectors:
                self._hook_layer(layers[idx], idx)
            for mod, spec, peft in planned:
                self._hook_target(mod, spec, peft)
        except BaseException:
            self.detach()
            raise
        self._snapshots = [spec for _, spec, _ in planned]
        return self

    def _begin_prompt(
        self, _mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        kwargs = _forward_arguments(_mod, args, kwargs)
        self._prompt_mask = kwargs.get("attention_mask")
        self._decode = _is_decode(kwargs)
        if self._decode is None:
            # Standard HF forwards can create an empty cache internally, which
            # already looks nonempty to the second block of a one-token prompt.
            self._decode = False

    def _end_prompt(
        self, _mod: nn.Module, _args: tuple[Any, ...], _output: Any
    ) -> None:
        self._prompt_mask = None
        self._decode = None

    def _hook_layer(self, layer: nn.Module, idx: int) -> None:
        state = _LayerRuntimeState()
        self._layer_states[idx] = state
        cfg = self.layer_configs[idx]
        bank = self.condition_vectors[idx]
        center = self.condition_centers.get(idx)
        cache: dict[torch.device, Tensor] = {}
        center_cache: dict[torch.device, Tensor] = {}

        def pre(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hidden = args[0] if args else kwargs.get("hidden_states")
            if (
                not isinstance(hidden, Tensor)
                or hidden.ndim not in (2, 3)
                or hidden.shape[-1] != bank.shape[1]
            ):
                raise ValueError(f"Invalid hidden states for condition layer {idx}")
            prompt = self.token_mode == "last_prompt_token"
            probe = hidden
            if prompt:
                kwargs = _forward_arguments(_mod, args, kwargs)
                decode = (
                    self._decode if self._decode is not None else _is_decode(kwargs)
                )
                latch = state.latched_gate
                if (
                    decode
                    and hidden.shape[-2] == 1
                    and latch is not None
                    and latch.shape[:-2] == hidden.shape[:-2]
                ):
                    state.current_gate = latch.to(hidden.device)
                    self.last_gates[idx] = latch.cpu()
                    return
                mask = (
                    self._prompt_mask
                    if self._prompt_mask is not None
                    else kwargs.get("attention_mask")
                )
                probe = _last_unmasked(hidden, mask)
            if hidden.device not in cache:
                cache[hidden.device] = bank.to(hidden.device)
                if center is not None:
                    center_cache[hidden.device] = center.to(hidden.device)
            sim = compute_cosine_similarity(
                probe,
                cache[hidden.device],
                center=center_cache.get(hidden.device),
            )
            gate = compute_gate(
                sim,
                threshold=cfg.threshold,
                temperature=cfg.temperature,
                deadzone=cfg.deadzone,
            ).unsqueeze(-1)
            if prompt:
                gate = gate.unsqueeze(-1)
                state.latched_gate = gate.detach()
            # Preserve B and S even when the prompt gate is constant across S.
            state.current_gate = gate.expand(*hidden.shape[:-1], 1)
            self.last_similarities[idx] = sim.detach().cpu()
            self.last_gates[idx] = gate.detach().cpu()

        def post(_mod: nn.Module, _args: tuple[Any, ...], _output: Any) -> None:
            state.current_gate = None

        self._handles.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
        self._handles.append(layer.register_forward_hook(post, always_call=True))

    def _hook_target(self, module: nn.Module, spec: GatedDeltaSpec, peft: bool) -> None:
        state = self._layer_states[spec.layer_index]
        factors: dict[torch.device, tuple[Tensor, Tensor]] = {}

        def hook(
            mod: nn.Module,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            output: Tensor,
        ) -> Tensor:
            if not peft and (
                getattr(mod, "disable_adapters", False) or getattr(mod, "merged", False)
            ):
                return output
            if state.current_gate is None:
                return torch.zeros_like(output) if peft else output
            g = _broadcast_gate(state.current_gate, output)
            if peft:
                return torch.where(
                    g == 0, torch.zeros_like(output), output * g.to(output.dtype)
                )
            if not g.any():
                return output
            x = args[0] if args else kwargs.get("input", kwargs.get("x"))
            if not isinstance(x, Tensor):
                raise TypeError(f"Missing linear input for {spec.module_name!r}")
            if output.device not in factors:
                factors[output.device] = (
                    spec.lora_a.to(output.device),
                    spec.lora_b.to(output.device),
                )
            a, b = factors[output.device]
            with torch.amp.autocast(output.device.type, enabled=False):
                delta = spec.scaling * F.linear(
                    F.linear(x.to(output.device, torch.float32), a), b
                )
                steered = (output.float() + g * delta).to(output.dtype)
            return torch.where(g == 0, output, steered)

        target = cast(LoraLayer, module).lora_B[self.adapter_name] if peft else module
        self._handles.append(target.register_forward_hook(hook, with_kwargs=True))

    def detach(self) -> None:
        """Remove hooks and cached prompt state, retaining the last successful snapshot."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._layer_states.clear()
        self._prompt_mask = None
        self._decode = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.detach()

    def save(self, path: Path | str) -> Path:
        """Atomically replace each owned file, preserving unrelated directory contents."""
        out_dir = Path(path)
        tensors: dict[str, Tensor] = {}
        layer_cfg_payload: dict[str, dict[str, float]] = {}

        for layer_idx, bank in sorted(self.condition_vectors.items()):
            tensors[f"cond.{layer_idx}"] = (
                bank.detach().to(device="cpu", dtype=torch.float32).contiguous()
            )
            if layer_idx in self.condition_centers:
                tensors[f"center.{layer_idx}"] = (
                    self.condition_centers[layer_idx]
                    .detach()
                    .to(device="cpu", dtype=torch.float32)
                    .contiguous()
                )
            cfg = self.layer_configs[layer_idx]
            layer_cfg_payload[str(layer_idx)] = {
                "threshold": cfg.threshold,
                "temperature": cfg.temperature,
                "deadzone": cfg.deadzone,
            }

        delta_specs = self._snapshots or list((self.deltas or {}).values())
        if not delta_specs:
            raise ValueError("Cannot save an empty gate controller without deltas")
        delta_payload: list[dict[str, Any]] = []
        for idx, spec in enumerate(delta_specs):
            prefix = f"delta.{idx}"
            tensors[f"{prefix}.lora_a"] = (
                spec.lora_a.detach().to(device="cpu", dtype=torch.float32).contiguous()
            )
            tensors[f"{prefix}.lora_b"] = (
                spec.lora_b.detach().to(device="cpu", dtype=torch.float32).contiguous()
            )
            delta_payload.append(
                {
                    "key_prefix": prefix,
                    "module_name": _strip_peft_prefix(spec.module_name),
                    "layer_index": spec.layer_index,
                    "scaling": spec.scaling,
                }
            )

        config_payload = {
            "version": _GATE_SCHEMA_VERSION,
            "threshold": self.threshold,
            "temperature": self.temperature,
            "deadzone": self.deadzone,
            "token_mode": self.token_mode,
            "adapter_name": self.adapter_name,
            "layers": layer_cfg_payload,
            "deltas": delta_payload,
        }

        if out_dir.is_symlink():
            raise FileExistsError(f"{out_dir} is a symbolic link")
        out_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out_dir, prefix=".gate-") as tmp:
            staging = Path(tmp)
            save_file(
                tensors,
                staging / _GATE_TENSORS_FILENAME,
                metadata={"format": "pt", "schema_version": _GATE_SCHEMA_VERSION},
            )
            (staging / _GATE_CONFIG_FILENAME).write_text(
                json.dumps(config_payload, indent=2, sort_keys=True, allow_nan=False)
                + "\n",
                encoding="utf-8",
            )
            for filename in (_GATE_TENSORS_FILENAME, _GATE_CONFIG_FILENAME):
                os.replace(staging / filename, out_dir / filename)
        return out_dir

    @classmethod
    def load(cls, path: Path | str) -> ConditionalGateController:
        """Load a saved ``ConditionalGateController`` from ``path``."""
        in_dir = Path(path)
        config_path = in_dir / _GATE_CONFIG_FILENAME
        tensors_path = in_dir / _GATE_TENSORS_FILENAME
        if not config_path.is_file() or not tensors_path.is_file():
            raise FileNotFoundError(
                f"Expected {_GATE_CONFIG_FILENAME} and {_GATE_TENSORS_FILENAME} in {in_dir}"
            )

        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        if str(cfg.get("version")) != _GATE_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported gate controller schema version {cfg.get('version')!r}"
            )
        tensors = load_file(tensors_path)

        condition_vectors: dict[int, Tensor] = {}
        layer_configs: dict[int, LayerGateConfig] = {}
        if not cfg.get("layers"):
            raise ValueError("Saved controller contains no condition layers")
        condition_centers: dict[int, Tensor] = {}
        for layer_str, layer_data in cfg["layers"].items():
            layer_idx = int(layer_str)
            cond_key = f"cond.{layer_idx}"
            if cond_key not in tensors:
                raise ValueError(
                    f"Missing condition tensor {cond_key!r} in {tensors_path}"
                )
            condition_vectors[layer_idx] = tensors[cond_key]
            center_key = f"center.{layer_idx}"
            if center_key in tensors:
                condition_centers[layer_idx] = tensors[center_key]
            layer_configs[layer_idx] = LayerGateConfig(
                threshold=float(layer_data["threshold"]),
                temperature=float(layer_data["temperature"]),
                deadzone=float(layer_data["deadzone"]),
            )

        raw_deltas = cfg.get("deltas")
        if not raw_deltas:
            raise ValueError("Saved controller contains no deltas")
        deltas: dict[str, GatedDeltaSpec] = {}
        for entry in raw_deltas:
            prefix = str(entry["key_prefix"])
            a_key, b_key = f"{prefix}.lora_a", f"{prefix}.lora_b"
            if a_key not in tensors or b_key not in tensors:
                raise ValueError(
                    f"Missing delta tensors {a_key!r}/{b_key!r} in {tensors_path}"
                )
            mod_name = str(entry["module_name"])
            if mod_name in deltas:
                raise ValueError(f"Duplicate delta for {mod_name!r}")
            deltas[mod_name] = GatedDeltaSpec(
                module_name=mod_name,
                layer_index=int(entry["layer_index"]),
                lora_a=tensors[a_key],
                lora_b=tensors[b_key],
                scaling=float(entry["scaling"]),
            )
        return cls(
            condition_vectors=condition_vectors,
            threshold=float(cfg["threshold"]),
            temperature=float(cfg["temperature"]),
            deadzone=float(cfg["deadzone"]),
            token_mode=cast(TokenMode, cfg["token_mode"]),
            layer_configs=layer_configs,
            deltas=deltas,
            adapter_name=str(cfg.get("adapter_name", "default")),
            condition_centers=condition_centers or None,
        )


def _compute_layer_projection(
    layer_good: Tensor,
    layer_bad: Tensor,
    *,
    inner_method: InnerMethod,
    rank: int,
    ridge_fraction: float,
    orthogonalize_direction: bool,
) -> tuple[Tensor, Tensor]:
    """Return ``(left, right)`` projection factors of shapes ``(d, k)`` and ``(k, d)``."""
    good64 = layer_good.double()
    bad64 = layer_bad.double()

    if inner_method == "leace":
        variance = torch.cat(
            (good64 - good64.mean(dim=0), bad64 - bad64.mean(dim=0))
        ).square()
        ridge = ridge_fraction * float(variance.mean().item()) or 1.0
        a, b = compute_leace_factors(good64, bad64, ridge)
        if not a.any():
            d = int(good64.shape[1])
            return torch.zeros((d, 0), dtype=torch.float32), torch.zeros(
                (0, d), dtype=torch.float32
            )
        left_cols = [a]
        right_rows = [b]
        if rank > 1:
            # Erase primary LEACE direction before extracting residual contrast directions.
            good_rem = good64 - (good64 @ b)[:, None] * a
            bad_rem = bad64 - (bad64 @ b)[:, None] * a
            extra = compute_contrast_subspace(
                good_rem,
                bad_rem,
                rank=rank - 1,
                orthogonalize_direction=True,
            )
            # Compose (I - U.T @ U) @ (I - a @ b.T). Extra directions
            # lie in ker(b.T), but need not be orthogonal to a.
            left_cols.extend(extra.unbind())
            right_rows.extend((extra - (extra @ a)[:, None] * b).unbind())
        left = torch.stack(left_cols, dim=1).to(torch.float32).contiguous()
        right = torch.stack(right_rows, dim=0).to(torch.float32).contiguous()
        return left, right

    basis = compute_contrast_subspace(
        good64,
        bad64,
        rank=rank,
        orthogonalize_direction=orthogonalize_direction,
    )
    if basis.shape[0] == 0:
        d = int(good64.shape[1])
        return torch.zeros((d, 0), dtype=torch.float32), torch.zeros(
            (0, d), dtype=torch.float32
        )
    basis_f32 = basis.to(torch.float32).contiguous()
    return basis_f32.T.contiguous(), basis_f32


class GatedLoRA(Modifier[GatedLoRAParameters]):
    """Conditional Activation-Gated Zero-Tax LoRA modifier (CAST / PSR)."""

    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        return f"Conditional Gated LoRA ({self.settings.inner_method.upper()})"

    def init(self, ctx: Context) -> None:
        good = load_residuals(
            ctx,
            "good",
            self.settings.good_prompts,
            winsorization_quantile=self.settings.winsorization_quantile,
        )
        bad = load_residuals(
            ctx,
            "bad",
            self.settings.bad_prompts,
            winsorization_quantile=self.settings.winsorization_quantile,
        )

        model = ctx.get_model()
        num_layers = len(model.get_layers())
        if good.shape[1] != num_layers + 1 or bad.shape[1] != num_layers + 1:
            raise ValueError(
                f"Expected residuals with {num_layers + 1} hidden states, "
                f"got good={tuple(good.shape)} and bad={tuple(bad.shape)}"
            )

        print()
        print(
            f"Calculating per-layer condition vectors and {self.settings.inner_method.upper()} deltas..."
        )

        self.gated_layers: list[int] = _select_gated_layers(
            num_layers,
            self.settings.layer_start_fraction,
            self.settings.layer_end_fraction,
        )

        # Condition vector for layer l is derived from hidden_states[l] (input entering layer l).
        self.condition_vectors: dict[int, Tensor] = {
            layer_idx: compute_condition_vectors(
                good[:, layer_idx],
                bad[:, layer_idx],
                bank_size=self.settings.condition_bank_size,
                orthogonalize_good=False,
            )
            for layer_idx in self.gated_layers
        }
        self.condition_centers: dict[int, Tensor] = (
            {
                layer_idx: (
                    0.5
                    * (
                        good[:, layer_idx]
                        .detach()
                        .to(device="cpu", dtype=torch.float64)
                        .mean(dim=0)
                        + bad[:, layer_idx]
                        .detach()
                        .to(device="cpu", dtype=torch.float64)
                        .mean(dim=0)
                    )
                )
                .to(dtype=torch.float32)
                .contiguous()
                for layer_idx in self.gated_layers
            }
            if self.settings.center_residuals
            else {}
        )

        # Projection delta for layer l's writers is derived from hidden_states[l + 1] (layer l output).
        self.projections: list[tuple[Tensor, Tensor]] = [
            _compute_layer_projection(
                good[:, index],
                bad[:, index],
                inner_method=self.settings.inner_method,
                rank=self.settings.rank,
                ridge_fraction=self.settings.ridge,
                orthogonalize_direction=self.settings.orthogonalize_direction,
            )
            for index in range(good.shape[1])
        ]

        self.lora_rank: int = max(
            1, *(int(right.shape[0]) for _, right in self.projections)
        )
        self.controller: ConditionalGateController | None = None

        if not isinstance(model.model, PeftModel):
            model.apply_lora(self.lora_rank)

    def suggest_parameters(self, ctx: Context, trial: Trial) -> GatedLoRAParameters:
        model = ctx.get_model()
        threshold = trial.suggest_float(
            "gate.threshold",
            self.settings.threshold_min,
            self.settings.threshold_max,
        )
        return GatedLoRAParameters(
            threshold=threshold,
            temperature=self.settings.temperature,
            deadzone_margin=self.settings.deadzone_margin,
            weight_distributions=suggest_weight_distributions(model, trial),
        )

    def modify_model(self, ctx: Context, parameters: GatedLoRAParameters) -> None:
        model = ctx.get_model()
        if self.controller is not None:
            self.controller.detach()
            self.controller = None

        # Clear any stale adapter weights before writing the new gated layers.
        model.clear_row_scales()
        model._zero_lora_weights()

        gated_set = set(self.gated_layers)
        active_conditions: dict[int, Tensor] = {}

        for layer_index, name, module, weight in weighted_modules(
            model, parameters.weight_distributions
        ):
            if layer_index not in gated_set:
                continue
            left, right = self.projections[layer_index + 1]
            if right.shape[0] == 0:
                continue
            # Keep pure low-rank delta (no row_scale hooks) so g == 0.0 yields exact 0.0 tax.
            apply_projection(
                model,
                name,
                module,
                left,
                right,
                weight,
                preserve_row_magnitudes=False,
            )
            active_conditions[layer_index] = self.condition_vectors[layer_index]

        if active_conditions:
            active_centers = {
                idx: self.condition_centers[idx]
                for idx in active_conditions
                if idx in self.condition_centers
            }
            controller = ConditionalGateController(
                condition_vectors=active_conditions,
                threshold=parameters.threshold,
                temperature=parameters.temperature,
                deadzone=parameters.deadzone,
                token_mode=self.settings.token_mode,
                condition_centers=active_centers or None,
            )
            controller.attach(model)
            self.controller = controller

    def reset_model(self, ctx: Context) -> None:
        if self.controller is not None:
            self.controller.detach()
            self.controller = None
        model = ctx.get_model()
        fast_path = model.reset_model()
        if not fast_path:
            model.apply_lora(self.lora_rank)


__all__ = [
    "ConditionalGateController",
    "GatedDeltaSpec",
    "GatedLoRA",
    "GatedLoRAParameters",
    "InnerMethod",
    "LayerGateConfig",
    "Parameters",
    "Settings",
    "TokenMode",
    "compute_condition_vectors",
    "compute_cosine_similarity",
    "compute_gate",
]
