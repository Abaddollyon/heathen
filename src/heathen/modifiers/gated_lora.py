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

import json
import math
import os
import shutil
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

if TYPE_CHECKING:
    from typing_extensions import Self

import torch
import torch.nn.functional as F
from optuna import Trial
from peft import PeftModel
from peft.tuners.lora.layer import Linear as PeftLoraLinear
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

    @model_validator(mode="after")
    def _validate_ranges(self) -> Settings:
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
        return bank.contiguous()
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

    if bank_size == 1 and not orthogonalize_good:
        diff = bad64.mean(dim=0) - good64.mean(dim=0)
        norm = float(torch.linalg.vector_norm(diff).item())
        noise = (
            4.0
            * torch.finfo(torch.float32).eps
            * float((good64.mean(dim=0).norm() + bad64.mean(dim=0).norm()).item())
        )
        if norm <= max(noise, _NORM_EPS):
            return torch.zeros((1, good64.shape[1]), dtype=torch.float32)
        return (diff / norm).to(torch.float32).unsqueeze(0).contiguous()

    basis = compute_contrast_subspace(
        good64,
        bad64,
        rank=bank_size,
        orthogonalize_direction=orthogonalize_good,
    )
    if basis.shape[0] == 0:
        return torch.zeros((1, good64.shape[1]), dtype=torch.float32)
    return _normalize_condition_bank(basis.to(torch.float32))


def compute_cosine_similarity(hidden: Tensor, condition_bank: Tensor) -> Tensor:
    """Compute max cosine similarity across a unit-normalized condition bank ``(K, H)``."""
    h_f32 = hidden.to(torch.float32)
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
    if gate.ndim == target.ndim:
        return gate.to(device=target.device)
    if gate.ndim == 3 and target.ndim == 2:
        batch, seq, _ = gate.shape
        if batch * seq == target.shape[0]:
            return gate.reshape(target.shape[0], 1).to(device=target.device)
        if batch == 1 and seq == 1:
            return gate.reshape(1, 1).to(device=target.device)
        return gate.max().reshape(1, 1).to(device=target.device)
    if gate.ndim == 2 and target.ndim == 3:
        return gate.unsqueeze(0).to(device=target.device)
    return gate.to(device=target.device)


def _strip_peft_prefix(name: str) -> str:
    while name.startswith("base_model.model."):
        name = name.removeprefix("base_model.model.")
    return name


@dataclass
class _LayerRuntimeState:
    current_gate: Tensor | None = None
    active: bool = False


class ConditionalGateController:
    """Runtime hook controller for zero-tax conditional activation-gated LoRA.

    Works seamlessly in two modes:
    1. **PEFT-attached mode**: gates any already-fitted PEFT ``Linear`` adapter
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
        if not math.isfinite(resolved_deadzone):
            raise ValueError(f"deadzone must be finite, got {resolved_deadzone!r}")

        self.threshold = float(threshold)
        self.temperature = float(temperature)
        self.deadzone = resolved_deadzone
        self.token_mode: TokenMode = token_mode
        self.adapter_name = adapter_name

        self.condition_vectors: dict[int, Tensor] = {
            int(layer_idx): _normalize_condition_bank(vec)
            for layer_idx, vec in sorted(condition_vectors.items())
        }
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
                self.layer_configs[layer_idx] = cfg
            else:
                self.layer_configs[layer_idx] = LayerGateConfig(
                    threshold=self.threshold,
                    temperature=self.temperature,
                    deadzone=self.deadzone,
                )

        self.deltas: dict[str, GatedDeltaSpec] | None = None
        if deltas is not None:
            self.deltas = {
                name: GatedDeltaSpec(
                    module_name=spec.module_name,
                    layer_index=int(spec.layer_index),
                    lora_a=spec.lora_a.detach().to(
                        device="cpu", dtype=torch.float32, copy=True
                    ),
                    lora_b=spec.lora_b.detach().to(
                        device="cpu", dtype=torch.float32, copy=True
                    ),
                    scaling=float(spec.scaling),
                )
                for name, spec in deltas.items()
            }

        self._handles: list[RemovableHandle] = []
        self._layer_states: dict[int, _LayerRuntimeState] = {}
        self._attached_inner_model: nn.Module | None = None
        self._attached_peft_modules: list[tuple[int, str, PeftLoraLinear]] = []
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

    def attach(
        self,
        model: nn.Module | Model,
        *,
        target_modules: Mapping[int, Sequence[str]] | None = None,
    ) -> ConditionalGateController:
        """Attach activation-gating hooks to ``model`` (idempotent; detaches old hooks first)."""
        self.detach()
        inner_model = self._unwrap_model(model)
        layers = get_decoder_layers(cast(Any, inner_model))
        num_layers = len(layers)

        for layer_idx in self.condition_vectors:
            if not (0 <= layer_idx < num_layers):
                raise IndexError(
                    f"Condition vector layer index {layer_idx} out of range for model with {num_layers} layers"
                )

        named_modules = dict(inner_model.named_modules())
        canonical_modules = {
            _strip_peft_prefix(name): (name, mod) for name, mod in named_modules.items()
        }

        self._attached_inner_model = inner_model
        self._attached_peft_modules = []
        self._layer_states = {}

        # Register decoder-layer pre-hooks (compute gate) and post-hooks (clear gate).
        for layer_idx, cond_bank in self.condition_vectors.items():
            cfg = self.layer_configs[layer_idx]
            state = _LayerRuntimeState()
            self._layer_states[layer_idx] = state
            has_nonzero_cond = bool(cond_bank.any().item())
            device_cond_cache: dict[torch.device, Tensor] = {}

            def _make_pre_hook(
                l_idx: int,
                bank_cpu: Tensor,
                gate_cfg: LayerGateConfig,
                l_state: _LayerRuntimeState,
                nonzero_cond: bool,
                cond_cache: dict[torch.device, Tensor],
            ) -> Any:
                def _pre_hook(
                    _mod: nn.Module,
                    args: tuple[Any, ...],
                    kwargs: dict[str, Any],
                ) -> None:
                    hidden = args[0] if args else kwargs.get("hidden_states")
                    if not isinstance(hidden, Tensor):
                        l_state.current_gate = None
                        l_state.active = False
                        return

                    if not nonzero_cond:
                        if self.token_mode == "last_prompt_token":
                            sim_shape = hidden.shape[:-2] if hidden.ndim >= 3 else ()
                            gate_shape = (
                                (*hidden.shape[:-2], 1, 1)
                                if hidden.ndim >= 3
                                else (1, 1)
                            )
                        else:
                            sim_shape = hidden.shape[:-1]
                            gate_shape = (*hidden.shape[:-1], 1)
                        zero_sim = torch.zeros(
                            sim_shape, device=hidden.device, dtype=torch.float32
                        )
                        zero_gate = torch.zeros(
                            gate_shape, device=hidden.device, dtype=torch.float32
                        )
                        l_state.current_gate = zero_gate
                        l_state.active = False
                        self.last_similarities[l_idx] = zero_sim.detach().cpu()
                        self.last_gates[l_idx] = zero_gate.detach().cpu()
                        return

                    bank_dev = cond_cache.get(hidden.device)
                    if bank_dev is None:
                        bank_dev = bank_cpu.to(
                            device=hidden.device, dtype=torch.float32
                        )
                        cond_cache[hidden.device] = bank_dev

                    if self.token_mode == "last_prompt_token":
                        probe = hidden[..., -1, :]
                        sim = compute_cosine_similarity(probe, bank_dev)
                        gate = compute_gate(
                            sim,
                            threshold=gate_cfg.threshold,
                            temperature=gate_cfg.temperature,
                            deadzone=gate_cfg.deadzone,
                        )
                        if hidden.ndim >= 3:
                            gate_bcast = gate.unsqueeze(-1).unsqueeze(-1)
                        else:
                            gate_bcast = gate.reshape(1, 1)
                    else:
                        sim = compute_cosine_similarity(hidden, bank_dev)
                        gate = compute_gate(
                            sim,
                            threshold=gate_cfg.threshold,
                            temperature=gate_cfg.temperature,
                            deadzone=gate_cfg.deadzone,
                        )
                        gate_bcast = gate.unsqueeze(-1)

                    l_state.current_gate = gate_bcast
                    l_state.active = bool(gate_bcast.any().item())
                    self.last_similarities[l_idx] = sim.detach().cpu()
                    self.last_gates[l_idx] = gate_bcast.detach().cpu()

                return _pre_hook

            def _make_post_hook(l_state: _LayerRuntimeState) -> Any:
                def _post_hook(
                    _mod: nn.Module, _inputs: tuple[Any, ...], _output: Any
                ) -> None:
                    l_state.current_gate = None
                    l_state.active = False

                return _post_hook

            layer_mod = layers[layer_idx]
            self._handles.append(
                layer_mod.register_forward_pre_hook(
                    _make_pre_hook(
                        layer_idx,
                        cond_bank,
                        cfg,
                        state,
                        has_nonzero_cond,
                        device_cond_cache,
                    ),
                    with_kwargs=True,
                )
            )
            self._handles.append(
                layer_mod.register_forward_hook(_make_post_hook(state))
            )

        def _hook_peft_linear(
            l_idx: int, full_name: str, peft_mod: PeftLoraLinear
        ) -> None:
            l_state = self._layer_states[l_idx]
            lora_b_mod = peft_mod.lora_B[self.adapter_name]

            def _lora_b_hook(
                _mod: nn.Module, _inputs: tuple[Tensor, ...], output: Tensor
            ) -> Tensor:
                if not l_state.active or l_state.current_gate is None:
                    return torch.zeros_like(output)
                g_bcast = _broadcast_gate(l_state.current_gate, output).to(output.dtype)
                return torch.where(
                    g_bcast == 0, torch.zeros_like(output), output * g_bcast
                )

            self._handles.append(lora_b_mod.register_forward_hook(_lora_b_hook))
            self._attached_peft_modules.append((l_idx, full_name, peft_mod))

        def _hook_standalone_linear(
            l_idx: int, linear_mod: nn.Module, spec: GatedDeltaSpec
        ) -> None:
            l_state = self._layer_states[l_idx]
            factor_cache: dict[torch.device, tuple[Tensor, Tensor]] = {}

            def _linear_hook(
                _mod: nn.Module, inputs: tuple[Tensor, ...], output: Tensor
            ) -> Tensor:
                if not l_state.active or l_state.current_gate is None:
                    return output
                x = inputs[0]
                cached = factor_cache.get(x.device)
                if cached is None:
                    cached = (
                        spec.lora_a.to(device=x.device, dtype=torch.float32),
                        spec.lora_b.to(device=x.device, dtype=torch.float32),
                    )
                    factor_cache[x.device] = cached
                a_dev, b_dev = cached
                delta = spec.scaling * F.linear(
                    F.linear(x.to(torch.float32), a_dev), b_dev
                )
                g_bcast = _broadcast_gate(l_state.current_gate, output).to(
                    torch.float32
                )
                steered = (output.to(torch.float32) + g_bcast * delta).to(output.dtype)
                return torch.where(g_bcast == 0, output, steered)

            self._handles.append(linear_mod.register_forward_hook(_linear_hook))

        # Attach target-module hooks (standalone deltas OR PEFT adapter modules).
        if self.deltas is not None:
            for spec in self.deltas.values():
                if spec.layer_index not in self._layer_states:
                    continue
                resolved: tuple[str, nn.Module] | None = None
                if spec.module_name in named_modules:
                    resolved = (spec.module_name, named_modules[spec.module_name])
                else:
                    canon = _strip_peft_prefix(spec.module_name)
                    if canon in canonical_modules:
                        resolved = canonical_modules[canon]
                if resolved is None:
                    raise KeyError(
                        f"Gated delta module {spec.module_name!r} not found in model"
                    )
                full_name, mod = resolved
                if (
                    isinstance(mod, PeftLoraLinear)
                    and self.adapter_name in mod.lora_B
                    and bool(
                        cast(Tensor, mod.lora_B[self.adapter_name].weight).any().item()
                    )
                ):
                    _hook_peft_linear(spec.layer_index, full_name, mod)
                else:
                    _hook_standalone_linear(spec.layer_index, mod, spec)
        else:
            id_to_name = {id(mod): name for name, mod in inner_model.named_modules()}
            for layer_idx in self.condition_vectors:
                if target_modules is not None and layer_idx in target_modules:
                    for mod_name in target_modules[layer_idx]:
                        mod = named_modules.get(mod_name)
                        if mod is None:
                            canon = _strip_peft_prefix(mod_name)
                            pair = canonical_modules.get(canon)
                            if pair is None:
                                raise KeyError(
                                    f"Target module {mod_name!r} not found in model"
                                )
                            mod_name, mod = pair
                        if (
                            isinstance(mod, PeftLoraLinear)
                            and self.adapter_name in mod.lora_B
                        ):
                            _hook_peft_linear(layer_idx, mod_name, mod)
                else:
                    layer_mod = layers[layer_idx]
                    for submod in layer_mod.modules():
                        if (
                            isinstance(submod, PeftLoraLinear)
                            and self.adapter_name in submod.lora_B
                        ):
                            _hook_peft_linear(
                                layer_idx, id_to_name.get(id(submod), ""), submod
                            )

        return self

    def detach(self) -> None:
        """Remove all registered PyTorch hooks cleanly and reset runtime state."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._layer_states.clear()
        self._attached_peft_modules.clear()
        self._attached_inner_model = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.detach()

    def _collect_exportable_deltas(self) -> list[GatedDeltaSpec]:
        if self.deltas is not None:
            return list(self.deltas.values())
        collected: list[GatedDeltaSpec] = []
        for layer_idx, full_name, peft_mod in self._attached_peft_modules:
            lora_a = (
                cast(Tensor, peft_mod.lora_A[self.adapter_name].weight)
                .detach()
                .to(device="cpu", dtype=torch.float32, copy=True)
            )
            lora_b = (
                cast(Tensor, peft_mod.lora_B[self.adapter_name].weight)
                .detach()
                .to(device="cpu", dtype=torch.float32, copy=True)
            )
            scaling_attr = getattr(peft_mod, "scaling", {self.adapter_name: 1.0})
            scaling = float(
                scaling_attr[self.adapter_name]
                if isinstance(scaling_attr, Mapping)
                else scaling_attr
            )
            collected.append(
                GatedDeltaSpec(
                    module_name=_strip_peft_prefix(full_name),
                    layer_index=layer_idx,
                    lora_a=lora_a,
                    lora_b=lora_b,
                    scaling=scaling,
                )
            )
        return collected

    def save(self, path: Path | str) -> Path:
        """Save gate config (JSON) and condition/delta tensors (safetensors) atomically."""
        out_dir = Path(path)
        tensors: dict[str, Tensor] = {}
        layer_cfg_payload: dict[str, dict[str, float]] = {}

        for layer_idx, bank in sorted(self.condition_vectors.items()):
            tensors[f"cond.{layer_idx}"] = (
                bank.detach().to(device="cpu", dtype=torch.float32).contiguous()
            )
            cfg = self.layer_configs[layer_idx]
            layer_cfg_payload[str(layer_idx)] = {
                "threshold": cfg.threshold,
                "temperature": cfg.temperature,
                "deadzone": cfg.deadzone,
            }

        delta_specs = self._collect_exportable_deltas()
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
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        staging = out_dir.parent / f".{out_dir.name}.tmp-{uuid.uuid4().hex}"
        staging.mkdir()
        try:
            save_file(
                tensors,
                staging / _GATE_TENSORS_FILENAME,
                metadata={"format": "pt", "schema_version": _GATE_SCHEMA_VERSION},
            )
            (staging / _GATE_CONFIG_FILENAME).write_text(
                json.dumps(config_payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            if out_dir.exists():
                if not out_dir.is_dir():
                    raise FileExistsError(f"{out_dir} exists and is not a directory")
                shutil.rmtree(out_dir)
            os.replace(staging, out_dir)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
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
        for layer_str, layer_data in cfg["layers"].items():
            layer_idx = int(layer_str)
            cond_key = f"cond.{layer_idx}"
            if cond_key not in tensors:
                raise ValueError(
                    f"Missing condition tensor {cond_key!r} in {tensors_path}"
                )
            condition_vectors[layer_idx] = tensors[cond_key]
            layer_configs[layer_idx] = LayerGateConfig(
                threshold=float(layer_data["threshold"]),
                temperature=float(layer_data["temperature"]),
                deadzone=float(layer_data["deadzone"]),
            )

        deltas: dict[str, GatedDeltaSpec] | None = None
        raw_deltas = cfg.get("deltas") or []
        if raw_deltas:
            deltas = {}
            for entry in raw_deltas:
                prefix = str(entry["key_prefix"])
                a_key, b_key = f"{prefix}.lora_a", f"{prefix}.lora_b"
                if a_key not in tensors or b_key not in tensors:
                    raise ValueError(
                        f"Missing delta tensors {a_key!r}/{b_key!r} in {tensors_path}"
                    )
                mod_name = str(entry["module_name"])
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
            for row in extra:
                left_cols.append(row)
                right_rows.append(row)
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
            controller = ConditionalGateController(
                condition_vectors=active_conditions,
                threshold=parameters.threshold,
                temperature=parameters.temperature,
                deadzone=parameters.deadzone,
                token_mode=self.settings.token_mode,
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
