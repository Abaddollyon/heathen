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
from dataclasses import asdict, dataclass, field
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
from heathen.model import Model, ModuleIO
from heathen.modifier import Context, Modifier, Serializable
from heathen.modifiers.abliteration import WeightDistribution
from heathen.modifiers.ara import ARA
from heathen.modifiers.ara import Parameters as ARAParameters
from heathen.modifiers.ara import Settings as ARASettings
from heathen.modifiers.cascaded_ara import CascadedARA, CascadeMode
from heathen.modifiers.cascaded_ara import Parameters as CascadedARAParameters
from heathen.modifiers.cascaded_ara import Settings as CascadedARASettings
from heathen.modifiers.leace import (
    apply_projection,
    compute_leace_factors,
    load_residuals,
    suggest_weight_distributions,
    weighted_modules,
)
from heathen.modifiers.subspace_ablation import compute_contrast_subspace
from heathen.utils import Prompt, format_dataset_specification, print

TokenMode = Literal["per_token", "last_prompt_token"]
InnerMethod = Literal["leace", "abliteration", "ara", "cascaded_ara"]
GateMode = Literal["per_layer", "sticky_max", "sensor"]
GateScorer = Literal["cosine", "linear_probe"]

_GATE_CONFIG_FILENAME = "gate_config.json"
_GATE_TENSORS_FILENAME = "gate_tensors.safetensors"
_GATE_SCHEMA_VERSION = "1"
_GATE_LINEAR_PROBE_SCHEMA_VERSION = "2"
_SUPPORTED_GATE_SCHEMA_VERSIONS = frozenset(
    {_GATE_SCHEMA_VERSION, _GATE_LINEAR_PROBE_SCHEMA_VERSION}
)
_NORM_EPS = 1e-12


@dataclass(frozen=True)
class LayerGateConfig:
    """Gate hyperparameters for a single transformer layer."""

    threshold: float
    temperature: float
    deadzone: float


@dataclass(frozen=True)
class GatedDeltaSpec:
    """Standalone low-rank delta ``scaling * (lora_b @ lora_a)`` with optional gated row scale."""

    module_name: str
    layer_index: int
    lora_a: Tensor
    lora_b: Tensor
    scaling: float = 1.0
    row_scale: Tensor | None = None


@dataclass
class GatedLoRAParameters(Serializable):
    """Optimizable trial parameters for ``GatedLoRA``."""

    threshold: float
    temperature: float
    deadzone_margin: float
    weight_distributions: dict[str, WeightDistribution] = field(default_factory=dict)
    ara_parameters: ARAParameters | None = None

    @property
    def deadzone(self) -> float:
        return self.threshold - self.deadzone_margin

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "threshold": self.threshold,
            "temperature": self.temperature,
            "deadzone_margin": self.deadzone_margin,
            "weight_distributions": {
                component: asdict(distribution)
                for component, distribution in self.weight_distributions.items()
            },
        }
        if self.ara_parameters is not None:
            payload["ara_parameters"] = self.ara_parameters.to_dict()
        return payload

    def to_presentation_dict(self) -> dict[str, str]:
        result: dict[str, str] = {
            "gate.threshold": f"{self.threshold:.3f}",
            "gate.temperature": f"{self.temperature:.3f}",
            "gate.deadzone": f"{self.deadzone:.3f}",
        }
        for component, distribution in self.weight_distributions.items():
            for name, value in asdict(distribution).items():
                result[f"{component}.{name}"] = f"{value:.2f}"
        if self.ara_parameters is not None:
            for name, value in self.ara_parameters.to_presentation_dict().items():
                result[f"ara.{name}"] = value
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GatedLoRAParameters:
        raw_ara = data.get("ara_parameters")
        ara_params = (
            cast(ARAParameters, ARAParameters.from_dict(raw_ara))
            if raw_ara is not None
            else None
        )
        return GatedLoRAParameters(
            threshold=float(data["threshold"]),
            temperature=float(data["temperature"]),
            deadzone_margin=float(data["deadzone_margin"]),
            weight_distributions={
                component: WeightDistribution(**distribution)
                for component, distribution in data.get(
                    "weight_distributions", {}
                ).items()
            },
            ara_parameters=ara_params,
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
        description=(
            "Base steering delta estimator ('leace', 'abliteration', 'ara', or 'cascaded_ara')."
        ),
    )

    gate_scorer: GateScorer = Field(
        default="cosine",
        description=(
            "Activation gate scoring function: 'cosine' uses max cosine similarity "
            "against unit condition vectors; 'linear_probe' fits a pure-PyTorch "
            "SVD-reduced L2-regularized logistic linear probe mapped through tanh."
        ),
    )

    probe_l2: float = Field(
        default=0.01,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "N-invariant L2 ridge regularization weight for gate_scorer='linear_probe'."
        ),
    )

    cascade_mode: CascadeMode = Field(
        default="auto",
        description=(
            "Activation capture mode when inner_method='cascaded_ara': 'layer_stream', "
            "'full_reforward', or 'auto'."
        ),
    )

    block_size: PositiveInt = Field(
        default=1,
        description=(
            "Consecutive decoder layers optimized per feedback step when "
            "inner_method='cascaded_ara'."
        ),
    )

    anchor_to_unmodified_good: bool = Field(
        default=True,
        description=(
            "Anchor good-prompt targets to the unmodified model when "
            "inner_method='cascaded_ara'."
        ),
    )

    gate_mode: GateMode = Field(
        default="per_layer",
        description=(
            "Cross-layer gate propagation mode: 'per_layer' evaluates each layer independently, "
            "'sticky_max' latches the running max gate downstream so early edits never silence "
            "later layers, and 'sensor' computes one master gate at sensor_layer for all "
            "downstream edited layers."
        ),
    )

    sensor_layer: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Optional explicit decoder layer index used when gate_mode='sensor'. "
            "When None, automatically picks the highest-separation pre-edit layer."
        ),
    )

    preserve_row_magnitudes: bool = Field(
        default=True,
        description=(
            "Preserve base weight row magnitudes via gated row scaling "
            "s(g) = 1 + g * (s - 1) when inner_method is 'ara' or 'cascaded_ara' "
            "(exact 1.0 when g=0)."
        ),
    )

    lora_rank: PositiveInt = Field(
        default=16,
        description="LoRA rank per modified module when inner_method is 'ara' or 'cascaded_ara'.",
    )

    n_optimization_steps: PositiveInt = Field(
        default=3,
        description=(
            "Number of outer L-BFGS optimization steps when inner_method is 'ara' or 'cascaded_ara'."
        ),
    )

    learning_rate: float = Field(
        default=1.0,
        gt=0.0,
        allow_inf_nan=False,
        description="L-BFGS learning rate when inner_method is 'ara' or 'cascaded_ara'.",
    )

    max_iter: PositiveInt = Field(
        default=15,
        description=(
            "Maximum inner L-BFGS iterations per outer step when inner_method is "
            "'ara' or 'cascaded_ara'."
        ),
    )

    history_size: PositiveInt = Field(
        default=10,
        description="L-BFGS history size when inner_method is 'ara' or 'cascaded_ara'.",
    )

    warm_start: bool = Field(
        default=True,
        description=(
            "Use closed-form Procrustes warm start when inner_method is 'ara' or 'cascaded_ara'."
        ),
    )

    warm_start_ridge: float = Field(
        default=1e-3,
        ge=0.0,
        allow_inf_nan=False,
        description="Relative ridge regularization for ARA/CascadedARA Procrustes warm start.",
    )

    warm_start_steer_strength: float = Field(
        default=1.0,
        allow_inf_nan=False,
        description="Target steering strength for ARA/CascadedARA Procrustes warm start.",
    )

    norm_penalty_weight: float = Field(
        default=0.0,
        ge=0.0,
        allow_inf_nan=False,
        description=(
            "Update norm penalty weight when inner_method is 'ara' or 'cascaded_ara'."
        ),
    )

    max_row_norm_ratio: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Optional per-row update norm ratio cap when inner_method is 'ara' or 'cascaded_ara'."
        ),
    )

    knn_epsilon: float = Field(
        default=1e-6,
        ge=0.0,
        allow_inf_nan=False,
        description=(
            "k-NN distance smoothing epsilon when inner_method is 'ara' or 'cascaded_ara'."
        ),
    )

    normalize_loss_scales: bool = Field(
        default=False,
        description=(
            "Normalize steering distances by sqrt(d_out) when inner_method is 'ara' or 'cascaded_ara'."
        ),
    )

    subspace_projection: bool = Field(
        default=False,
        description=(
            "Constrain LoRA A rows to the observed input span when inner_method is "
            "'ara' or 'cascaded_ara'."
        ),
    )

    condition_bank_size: PositiveInt = Field(
        default=1,
        description=(
            "Number of unit condition vectors per layer when gate_scorer='cosine' "
            "(ignored for gate_scorer='linear_probe'). 1 uses the normalized "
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

    adaptive_layer_deadzone: bool = Field(
        default=False,
        description=(
            "Opt-in strict zero-trigger mode: lift each layer's deadzone (and threshold by the "
            "same margin) above that layer's calibration benign maximum cosine "
            "(good_max + adaptive_deadzone_margin) so noisy early layers stay 100% silent "
            "(0.00 max_diff) under sticky_max, at the cost of higher early-layer thresholds."
        ),
    )

    adaptive_deadzone_margin: float = Field(
        default=0.04,
        ge=0.0,
        le=0.5,
        allow_inf_nan=False,
        description=(
            "Safety margin added above calibration benign max cosine when "
            "adaptive_layer_deadzone=True."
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
        if self.sensor_layer is not None and self.gate_mode != "sensor":
            raise ValueError("sensor_layer is only valid when gate_mode='sensor'")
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


def _validate_probe_bank(vectors: Tensor) -> Tensor:
    """Validate a 1D (H,) or 2D (K, H) linear-probe bank in FP32 without normalizing."""
    if vectors.ndim == 1:
        bank = vectors.detach().to(device="cpu", dtype=torch.float32).unsqueeze(0)
    elif vectors.ndim == 2:
        bank = vectors.detach().to(device="cpu", dtype=torch.float32)
    else:
        raise ValueError(
            f"Linear probe weight must be 1D or 2D, got shape {tuple(vectors.shape)}"
        )
    if bank.shape[0] == 0:
        raise ValueError("Linear probe bank must contain at least one row")
    if bank.shape[1] == 0:
        raise ValueError("Linear probe hidden dimension must be positive")
    if not torch.isfinite(bank).all():
        raise ValueError("Linear probe weights must be finite")
    return bank.contiguous()


def _validate_probe_bias(value: Any, layer_idx: int) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(
            f"Probe bias for layer {layer_idx} must be a finite number, got {value!r}"
        )
    return float(value)


class _NonFiniteProbeError(RuntimeError):
    """Internal sentinel raised when linear-probe L-BFGS hits a non-finite iterate."""


def compute_linear_probe(
    good: Tensor,
    bad: Tensor,
    *,
    center: Tensor | None = None,
    l2_reg: float = 0.01,
    max_iter: int = 50,
) -> tuple[Tensor, float]:
    """Fit an exact SVD-reduced L2-regularized logistic linear probe in pure PyTorch.

    Applies scale-invariant RMS normalization and Representer-Theorem SVD reduction to
    solve the exact convex N-invariant balanced logistic regression objective in FP64
    using L-BFGS. Returns ``(weight, bias)`` with ``weight`` shaped ``(1, H)`` in FP32.
    """
    if good.ndim != 2 or bad.ndim != 2 or good.shape[1] != bad.shape[1]:
        raise ValueError("Linear probe requires two 2D matrices of equal width")
    hidden_dim = int(good.shape[1])
    if hidden_dim <= 0:
        raise ValueError("Linear probe hidden dimension must be positive")
    if good.shape[0] == 0 or bad.shape[0] == 0:
        raise ValueError("Linear probe requires non-empty good and bad residuals")
    if (
        isinstance(l2_reg, bool)
        or not isinstance(l2_reg, (int, float))
        or not math.isfinite(l2_reg)
        or l2_reg <= 0.0
    ):
        raise ValueError(f"l2_reg must be positive and finite, got {l2_reg!r}")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError(f"max_iter must be an integer >= 1, got {max_iter!r}")

    with torch.inference_mode(False):
        good64 = good.detach().to(device="cpu", dtype=torch.float64).clone()
        bad64 = bad.detach().to(device="cpu", dtype=torch.float64).clone()
        if not (torch.isfinite(good64).all() and torch.isfinite(bad64).all()):
            raise ValueError("Linear probe residuals must be finite")

        if center is not None:
            center64 = center.detach().to(device="cpu", dtype=torch.float64).clone()
            if center64.ndim != 1 or center64.shape[0] != hidden_dim:
                raise ValueError(
                    f"Linear probe center must have shape ({hidden_dim},), "
                    f"got {tuple(center64.shape)}"
                )
            if not torch.isfinite(center64).all():
                raise ValueError("Linear probe center must be finite")
            good64 = good64 - center64
            bad64 = bad64 - center64

        mu_g = good64.mean(dim=0)
        mu_b = bad64.mean(dim=0)
        noise = 4 * torch.finfo(torch.float32).eps * (mu_g.norm() + mu_b.norm())
        if float((mu_b - mu_g).norm().item()) <= max(float(noise), _NORM_EPS):
            return torch.zeros((1, hidden_dim), dtype=torch.float32), 0.0

        # Always center internally around the class midpoint before RMS scaling and SVD
        # so uncentered inputs with large DC offsets (residual sinks when center=None)
        # do not crush contrast variance; fold the shift back into the returned bias.
        internal_mu = 0.5 * (mu_g + mu_b)
        n_g = int(good64.shape[0])
        n_b = int(bad64.shape[0])
        n_total = n_g + n_b
        x_all = torch.cat((good64 - internal_mu, bad64 - internal_mu), dim=0)
        rms = torch.sqrt(x_all.square().sum(dim=-1).mean())
        if not torch.isfinite(rms) or float(rms.item()) <= _NORM_EPS:
            return torch.zeros((1, hidden_dim), dtype=torch.float32), 0.0

        z = x_all / rms
        u, s, vh = torch.linalg.svd(z, full_matrices=False)
        if (
            s.numel() == 0
            or not torch.isfinite(s).all()
            or float(s[0].item()) <= _NORM_EPS
        ):
            return torch.zeros((1, hidden_dim), dtype=torch.float32), 0.0
        keep = s > (1e-12 * s[0])
        if not keep.any():
            return torch.zeros((1, hidden_dim), dtype=torch.float32), 0.0

        z_red = (u[:, keep] * s[keep]).contiguous()
        v_red = vh[keep].T.contiguous()
        rank = int(z_red.shape[1])

        y = torch.cat(
            (
                torch.zeros(n_g, dtype=torch.float64),
                torch.ones(n_b, dtype=torch.float64),
            )
        )
        sample_weights = torch.cat(
            (
                torch.full((n_g,), 0.5 * n_total / n_g, dtype=torch.float64),
                torch.full((n_b,), 0.5 * n_total / n_b, dtype=torch.float64),
            )
        )

        reg = float(l2_reg)
        alpha = torch.zeros(rank, dtype=torch.float64, requires_grad=True)
        bias = torch.zeros((), dtype=torch.float64, requires_grad=True)
        best_loss = math.inf
        best_alpha = alpha.detach().clone()
        best_bias = bias.detach().clone()

        optimizer = torch.optim.LBFGS(
            [alpha, bias],
            lr=1.0,
            max_iter=max_iter,
            line_search_fn="strong_wolfe",
        )

        def closure() -> Tensor:
            nonlocal best_loss, best_alpha, best_bias
            optimizer.zero_grad(set_to_none=True)
            if not (torch.isfinite(alpha).all() and torch.isfinite(bias)):
                raise _NonFiniteProbeError("Non-finite linear probe parameters")
            logits = z_red @ alpha + bias
            data_loss = (
                sample_weights
                * F.binary_cross_entropy_with_logits(logits, y, reduction="none")
            ).mean()
            loss = data_loss + 0.5 * reg * alpha.square().sum()
            if not torch.isfinite(loss):
                raise _NonFiniteProbeError("Non-finite linear probe loss")
            loss_val = float(loss.item())
            loss.backward()
            if (
                alpha.grad is None
                or bias.grad is None
                or not (torch.isfinite(alpha.grad).all() and torch.isfinite(bias.grad))
            ):
                raise _NonFiniteProbeError("Non-finite linear probe gradients")
            if loss_val < best_loss:
                best_loss = loss_val
                best_alpha = alpha.detach().clone()
                best_bias = bias.detach().clone()
            return loss

        with torch.enable_grad():
            try:
                optimizer.step(closure)
            except _NonFiniteProbeError:
                with torch.no_grad():
                    alpha.copy_(best_alpha)
                    bias.copy_(best_bias)

        if torch.isfinite(alpha).all() and torch.isfinite(bias):
            final_alpha = alpha.detach()
            final_bias = bias.detach()
        else:
            final_alpha = best_alpha
            final_bias = best_bias

        w = (v_red @ final_alpha) / rms
        w_f32 = w.to(torch.float32)
        bias_val = float((final_bias - (w_f32.double() @ internal_mu)).item())
        if not (torch.isfinite(w_f32).all() and math.isfinite(bias_val)):
            raise ValueError("Linear probe optimization produced non-finite values")
        return w_f32.unsqueeze(0).contiguous(), bias_val


def compute_linear_probe_score(
    hidden: Tensor,
    weight: Tensor,
    *,
    bias: float = 0.0,
    center: Tensor | None = None,
) -> Tensor:
    """Compute ``tanh``-squashed linear probe score in ``[-1.0, +1.0]``."""
    if (
        isinstance(bias, bool)
        or not isinstance(bias, (int, float))
        or not math.isfinite(bias)
    ):
        raise ValueError(f"bias must be a finite number, got {bias!r}")
    with torch.amp.autocast(hidden.device.type, enabled=False):
        h_f32 = hidden.to(torch.float32)
        if center is not None:
            h_f32 = h_f32 - center.to(device=h_f32.device, dtype=torch.float32)
        w_f32 = weight.to(device=h_f32.device, dtype=torch.float32)
        if w_f32.ndim == 1:
            w_f32 = w_f32.unsqueeze(0)
        logits = F.linear(h_f32, w_f32) + float(bias)
        return torch.tanh(logits).max(dim=-1).values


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


def _validate_sensor_layer(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"sensor_layer must be a non-negative integer, got {value!r}")
    return value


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
    rs: Tensor | None = None
    if spec.row_scale is not None:
        if spec.row_scale.ndim != 1:
            raise ValueError(
                f"Invalid row_scale for {spec.module_name!r}: expected 1D tensor of shape ({b.shape[0]},), got {tuple(spec.row_scale.shape)}"
            )
        rs = (
            spec.row_scale.detach()
            .to(device="cpu", dtype=torch.float32, copy=True)
            .contiguous()
        )
        if rs.shape[0] != b.shape[0] or not torch.isfinite(rs).all():
            raise ValueError(
                f"Invalid row_scale for {spec.module_name!r}: expected finite shape ({b.shape[0]},), got {tuple(rs.shape)}"
            )
    return GatedDeltaSpec(
        _strip_peft_prefix(spec.module_name),
        spec.layer_index,
        a,
        b,
        float(spec.scaling),
        row_scale=rs,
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
        gate_mode: GateMode = "per_layer",
        sensor_layer: int | None = None,
        row_scales: Mapping[str, Tensor] | None = None,
        gate_scorer: GateScorer = "cosine",
        probe_biases: Mapping[int, float] | None = None,
    ) -> None:
        if not condition_vectors:
            raise ValueError("condition_vectors must contain at least one layer")
        if token_mode not in ("per_token", "last_prompt_token"):
            raise ValueError(f"Unsupported token_mode {token_mode!r}")
        if gate_mode not in ("per_layer", "sticky_max", "sensor"):
            raise ValueError(f"Unsupported gate_mode {gate_mode!r}")
        if gate_scorer not in ("cosine", "linear_probe"):
            raise ValueError(f"Unsupported gate_scorer {gate_scorer!r}")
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
        self.gate_mode: GateMode = gate_mode
        self.gate_scorer: GateScorer = gate_scorer
        self.adapter_name = adapter_name

        if gate_scorer == "linear_probe":
            self.condition_vectors: dict[int, Tensor] = {
                int(layer_idx): _validate_probe_bank(vec)
                for layer_idx, vec in sorted(condition_vectors.items())
            }
        else:
            self.condition_vectors = {
                int(layer_idx): _normalize_condition_bank(vec)
                for layer_idx, vec in sorted(condition_vectors.items())
            }

        self.probe_biases: dict[int, float] = {}
        if probe_biases is not None:
            for layer_idx, raw_bias in sorted(probe_biases.items()):
                idx = int(layer_idx)
                if idx not in self.condition_vectors:
                    raise ValueError(
                        f"Probe bias layer {idx} is not present in condition_vectors"
                    )
                val = _validate_probe_bias(raw_bias, idx)
                if gate_scorer == "cosine" and val != 0.0:
                    raise ValueError(
                        "probe_biases are only valid when gate_scorer='linear_probe'"
                    )
                if gate_scorer == "linear_probe":
                    self.probe_biases[idx] = val
        resolved_sensor: int | None = None
        if gate_mode == "sensor":
            resolved_sensor = (
                min(self.condition_vectors)
                if sensor_layer is None
                else _validate_sensor_layer(sensor_layer)
            )
            if resolved_sensor not in self.condition_vectors:
                raise ValueError(
                    f"sensor_layer {resolved_sensor} must be present in condition_vectors"
                )
            if any(layer < resolved_sensor for layer in self.condition_vectors):
                raise ValueError(
                    f"In sensor mode, all condition layers must be >= sensor_layer ({resolved_sensor})"
                )
        elif sensor_layer is not None:
            raise ValueError("sensor_layer is only valid when gate_mode='sensor'")
        self.sensor_layer: int | None = resolved_sensor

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

        self.row_scales: dict[str, Tensor] = {}
        if row_scales is not None:
            for raw_name, rs_tensor in row_scales.items():
                clean_name = _strip_peft_prefix(raw_name).removesuffix(".weight")
                if rs_tensor.ndim != 1:
                    raise ValueError(
                        f"Invalid row_scale for {raw_name!r}: expected 1D tensor, got {tuple(rs_tensor.shape)}"
                    )
                rs = (
                    rs_tensor.detach()
                    .to(device="cpu", dtype=torch.float32, copy=True)
                    .contiguous()
                )
                if rs.numel() == 0 or not torch.isfinite(rs).all():
                    raise ValueError(
                        f"Invalid row_scale for {raw_name!r}: must be non-empty and finite"
                    )
                self.row_scales[clean_name] = rs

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
                snap = _snapshot(spec)
                if snap.row_scale is None and name in self.row_scales:
                    snap = _snapshot(
                        GatedDeltaSpec(
                            snap.module_name,
                            snap.layer_index,
                            snap.lora_a,
                            snap.lora_b,
                            snap.scaling,
                            row_scale=self.row_scales[name],
                        )
                    )
                elif snap.row_scale is not None:
                    if name in self.row_scales and not torch.equal(
                        snap.row_scale, self.row_scales[name]
                    ):
                        raise ValueError(
                            f"Conflicting row_scale provided in deltas and row_scales for {name!r}"
                        )
                    self.row_scales[name] = snap.row_scale
                self.deltas[name] = snap
            delta_layers = {spec.layer_index for spec in self.deltas.values()}
            cond_layers = set(self.condition_vectors)
            if not delta_layers.issubset(cond_layers):
                raise ValueError("Delta layers must match all condition layers")
            missing = cond_layers - delta_layers
            if self.gate_mode == "sensor" and self.sensor_layer is not None:
                if any(layer < self.sensor_layer for layer in delta_layers):
                    raise ValueError(
                        f"In sensor mode, all delta layers must be >= sensor_layer ({self.sensor_layer})"
                    )
                missing.discard(self.sensor_layer)
            if missing or not delta_layers:
                raise ValueError("Delta layers must match all condition layers")

        self._handles: list[RemovableHandle] = []
        self._snapshots: list[GatedDeltaSpec] = []
        self._layer_states: dict[int, _LayerRuntimeState] = {}
        self._prompt_mask: Tensor | None = None
        self._decode: bool | None = None
        self._running_gate: Tensor | None = None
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
            elif target_modules is not None:
                targets = [
                    _strip_peft_prefix(name) for name in target_modules.get(idx, ())
                ]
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
                    resolved_rs = self.row_scales.get(name)
                    if resolved_rs is None and saved is not None:
                        resolved_rs = saved.row_scale
                    live = _snapshot(
                        GatedDeltaSpec(
                            name,
                            idx,
                            cast(Tensor, mod.lora_A[adapter].weight),
                            cast(Tensor, mod.lora_B[adapter].weight),
                            mod.scaling[adapter],
                            row_scale=resolved_rs,
                        )
                    )
                    if saved is not None and (
                        not live.lora_b.any()
                        or not live.lora_a.any()
                        or not live.scaling
                    ):
                        peft = False
                    else:
                        if saved is not None and not allow_adapter_mismatch:
                            rs_mismatch = (
                                (live.row_scale is None) != (saved.row_scale is None)
                            ) or (
                                live.row_scale is not None
                                and saved.row_scale is not None
                                and not torch.equal(live.row_scale, saved.row_scale)
                            )
                            if (
                                live.scaling != saved.scaling
                                or not torch.equal(live.lora_a, saved.lora_a)
                                or not torch.equal(live.lora_b, saved.lora_b)
                                or rs_mismatch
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
            sensor_only = (
                self.gate_mode == "sensor"
                and self.sensor_layer == idx
                and len(self.condition_vectors) > 1
            )
            if len(planned) == before and not sensor_only:
                raise ValueError(f"No matching LoRA modules in condition layer {idx}")
        if not planned:
            raise ValueError("No matching LoRA modules found in any condition layer")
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
            if self.token_mode == "last_prompt_token" or self.gate_mode in (
                "sticky_max",
                "sensor",
            ):
                # Capture the original padding mask before causal mask conversion,
                # cache length before the first block appends keys, and reset cross-layer gate state.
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
        self._running_gate = None
        if self.token_mode != "last_prompt_token":
            return
        kwargs = _forward_arguments(_mod, args, kwargs)
        self._prompt_mask = kwargs.get("attention_mask")
        self._decode = _is_decode(kwargs)
        if self._decode is None:
            # Standard HF forwards can create an empty cache internally, which
            # already looks nonempty to the second block of a one-token prompt.
            self._decode = False
        if not self._decode:
            for st in self._layer_states.values():
                st.latched_gate = None

    def _end_prompt(
        self, _mod: nn.Module, _args: tuple[Any, ...], _output: Any
    ) -> None:
        self._prompt_mask = None
        self._decode = None
        self._running_gate = None

    def _hook_layer(self, layer: nn.Module, idx: int) -> None:
        state = _LayerRuntimeState()
        self._layer_states[idx] = state
        cfg = self.layer_configs[idx]
        bank = self.condition_vectors[idx]
        center = self.condition_centers.get(idx)
        probe_bias = self.probe_biases.get(idx, 0.0)
        cache: dict[torch.device, Tensor] = {}
        center_cache: dict[torch.device, Tensor] = {}
        first_layer = min(self.condition_vectors)
        last_layer = max(self.condition_vectors)
        is_sensor_follower = (
            self.gate_mode == "sensor"
            and self.sensor_layer is not None
            and idx != self.sensor_layer
        )

        def pre(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hidden = args[0] if args else kwargs.get("hidden_states")
            if (
                not isinstance(hidden, Tensor)
                or hidden.ndim not in (2, 3)
                or hidden.shape[-1] != bank.shape[1]
            ):
                raise ValueError(f"Invalid hidden states for condition layer {idx}")
            if idx == first_layer:
                self._running_gate = None

            if is_sensor_follower:
                if self._running_gate is None:
                    raise RuntimeError(
                        f"Sensor layer {self.sensor_layer} did not execute before layer {idx}"
                    )
                gate = self._running_gate.to(hidden.device)
                state.current_gate = gate.expand(*hidden.shape[:-1], 1)
                self.last_gates[idx] = gate.detach().cpu()
                return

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
                    gate = latch.to(hidden.device)
                    if self.gate_mode == "sticky_max":
                        if (
                            self._running_gate is not None
                            and self._running_gate.shape == gate.shape
                        ):
                            gate = torch.maximum(
                                self._running_gate.to(gate.device), gate
                            )
                        self._running_gate = gate.detach()
                    elif self.gate_mode == "sensor" and idx == self.sensor_layer:
                        self._running_gate = gate.detach()
                    state.current_gate = gate.expand(*hidden.shape[:-1], 1)
                    self.last_gates[idx] = gate.detach().cpu()
                    return
                mask = (
                    self._prompt_mask
                    if self._prompt_mask is not None
                    else kwargs.get("attention_mask")
                )
                probe = _last_unmasked(hidden, mask)

            if hidden.device not in cache:
                with torch.inference_mode(False):
                    cache[hidden.device] = bank.to(hidden.device).clone()
                    if center is not None:
                        center_cache[hidden.device] = center.to(hidden.device).clone()
            if self.gate_scorer == "linear_probe":
                sim = compute_linear_probe_score(
                    probe,
                    cache[hidden.device],
                    bias=probe_bias,
                    center=center_cache.get(hidden.device),
                )
            else:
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

            if self.gate_mode == "sticky_max":
                if (
                    self._running_gate is not None
                    and self._running_gate.shape == gate.shape
                ):
                    gate = torch.maximum(self._running_gate.to(gate.device), gate)
                self._running_gate = gate.detach()
            elif self.gate_mode == "sensor" and idx == self.sensor_layer:
                self._running_gate = gate.detach()

            if prompt:
                state.latched_gate = gate.detach()
            # Preserve B and S even when the prompt gate is constant across S.
            state.current_gate = gate.expand(*hidden.shape[:-1], 1)
            self.last_similarities[idx] = sim.detach().cpu()
            self.last_gates[idx] = gate.detach().cpu()

        def post(_mod: nn.Module, _args: tuple[Any, ...], _output: Any) -> None:
            state.current_gate = None
            if idx == last_layer:
                self._running_gate = None

        self._handles.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
        self._handles.append(layer.register_forward_hook(post, always_call=True))

    def _hook_target(self, module: nn.Module, spec: GatedDeltaSpec, peft: bool) -> None:
        state = self._layer_states[spec.layer_index]
        factors: dict[torch.device, tuple[Tensor, Tensor]] = {}
        rs_cache: dict[torch.device, Tensor] = {}

        def _scale_rows_f32(
            tensor_f32: Tensor,
            g: Tensor,
            bias: Tensor | None,
        ) -> Tensor:
            assert spec.row_scale is not None
            if tensor_f32.device not in rs_cache:
                with torch.inference_mode(False):
                    rs_cache[tensor_f32.device] = spec.row_scale.to(
                        device=tensor_f32.device, dtype=torch.float32
                    ).clone()
            s_g = 1.0 + g.float() * (rs_cache[tensor_f32.device] - 1.0)
            if bias is not None:
                b_dev = bias.detach().to(device=tensor_f32.device, dtype=torch.float32)
                return b_dev + (tensor_f32 - b_dev) * s_g
            return tensor_f32 * s_g

        def _is_adapter_inactive(mod: nn.Module) -> bool:
            if getattr(mod, "disable_adapters", False) or getattr(mod, "merged", False):
                return True
            if isinstance(mod, LoraLayer):
                return self.adapter_name not in mod.active_adapters
            return False

        def hook(
            mod: nn.Module,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            output: Tensor,
        ) -> Tensor:
            if not peft and _is_adapter_inactive(mod):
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
                with torch.inference_mode(False):
                    factors[output.device] = (
                        spec.lora_a.to(output.device).clone(),
                        spec.lora_b.to(output.device).clone(),
                    )
            a, b = factors[output.device]
            with torch.amp.autocast(output.device.type, enabled=False):
                delta = spec.scaling * F.linear(
                    F.linear(x.to(output.device, torch.float32), a), b
                )
                steered_f32 = output.float() + g.float() * delta
                if spec.row_scale is not None:
                    base_layer = getattr(mod, "base_layer", mod)
                    bias = getattr(base_layer, "bias", None)
                    steered_f32 = _scale_rows_f32(steered_f32, g, bias)
                steered = steered_f32.to(output.dtype)
            return torch.where(g == 0, output, steered)

        target = cast(LoraLayer, module).lora_B[self.adapter_name] if peft else module
        self._handles.append(target.register_forward_hook(hook, with_kwargs=True))

        if peft and spec.row_scale is not None:

            def peft_row_scale_hook(
                mod: nn.Module,
                _args: tuple[Any, ...],
                output: Tensor,
            ) -> Tensor:
                if _is_adapter_inactive(mod) or state.current_gate is None:
                    return output
                g = _broadcast_gate(state.current_gate, output)
                if not g.any():
                    return output
                base_layer = getattr(mod, "base_layer", mod)
                bias = getattr(base_layer, "bias", None)
                with torch.amp.autocast(output.device.type, enabled=False):
                    scaled = _scale_rows_f32(output.float(), g, bias).to(output.dtype)
                return torch.where(g == 0, output, scaled)

            self._handles.append(module.register_forward_hook(peft_row_scale_hook))

    def detach(self) -> None:
        """Remove hooks and cached prompt state, retaining the last successful snapshot."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._layer_states.clear()
        self._prompt_mask = None
        self._decode = None
        self._running_gate = None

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
            layer_entry: dict[str, float] = {
                "threshold": cfg.threshold,
                "temperature": cfg.temperature,
                "deadzone": cfg.deadzone,
            }
            if self.gate_scorer == "linear_probe":
                layer_entry["probe_bias"] = float(self.probe_biases.get(layer_idx, 0.0))
            layer_cfg_payload[str(layer_idx)] = layer_entry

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
            if spec.row_scale is not None:
                tensors[f"{prefix}.row_scale"] = (
                    spec.row_scale.detach()
                    .to(device="cpu", dtype=torch.float32)
                    .contiguous()
                )
            entry: dict[str, Any] = {
                "key_prefix": prefix,
                "module_name": _strip_peft_prefix(spec.module_name),
                "layer_index": spec.layer_index,
                "scaling": spec.scaling,
            }
            if spec.row_scale is not None:
                entry["has_row_scale"] = True
            delta_payload.append(entry)

        schema_version = (
            _GATE_LINEAR_PROBE_SCHEMA_VERSION
            if self.gate_scorer == "linear_probe"
            else _GATE_SCHEMA_VERSION
        )
        config_payload: dict[str, Any] = {
            "version": schema_version,
            "threshold": self.threshold,
            "temperature": self.temperature,
            "deadzone": self.deadzone,
            "token_mode": self.token_mode,
            "gate_mode": self.gate_mode,
            "gate_scorer": self.gate_scorer,
            "adapter_name": self.adapter_name,
            "layers": layer_cfg_payload,
            "deltas": delta_payload,
        }
        if self.sensor_layer is not None:
            config_payload["sensor_layer"] = self.sensor_layer

        if out_dir.is_symlink():
            raise FileExistsError(f"{out_dir} is a symbolic link")
        out_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out_dir, prefix=".gate-") as tmp:
            staging = Path(tmp)
            save_file(
                tensors,
                staging / _GATE_TENSORS_FILENAME,
                metadata={"format": "pt", "schema_version": schema_version},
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
        if str(cfg.get("version")) not in _SUPPORTED_GATE_SCHEMA_VERSIONS:
            raise ValueError(
                f"Unsupported gate controller schema version {cfg.get('version')!r}"
            )
        tensors = load_file(tensors_path)

        condition_vectors: dict[int, Tensor] = {}
        layer_configs: dict[int, LayerGateConfig] = {}
        if not cfg.get("layers"):
            raise ValueError("Saved controller contains no condition layers")
        condition_centers: dict[int, Tensor] = {}
        probe_biases: dict[int, float] = {}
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
            if "probe_bias" in layer_data:
                probe_biases[layer_idx] = _validate_probe_bias(
                    layer_data["probe_bias"], layer_idx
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
            rs_key = f"{prefix}.row_scale"
            rs_tensor = tensors.get(rs_key)
            if entry.get("has_row_scale") and rs_tensor is None:
                raise ValueError(
                    f"Missing expected row_scale tensor {rs_key!r} in {tensors_path}"
                )
            deltas[mod_name] = GatedDeltaSpec(
                module_name=mod_name,
                layer_index=int(entry["layer_index"]),
                lora_a=tensors[a_key],
                lora_b=tensors[b_key],
                scaling=float(entry["scaling"]),
                row_scale=rs_tensor,
            )
        raw_sensor = cfg.get("sensor_layer")
        parsed_sensor = (
            _validate_sensor_layer(raw_sensor) if raw_sensor is not None else None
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
            gate_mode=cast(GateMode, cfg.get("gate_mode", "per_layer")),
            sensor_layer=parsed_sensor,
            gate_scorer=cast(GateScorer, cfg.get("gate_scorer", "cosine")),
            probe_biases=probe_biases or None,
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


def _supports_single_pass_harvest(model: Any) -> bool:
    """Return True if ``model`` provides ``get_residuals_and_module_io_batched`` without
    being a delegating proxy that overrides only the two-pass harvest methods.
    """
    if not callable(getattr(model, "get_residuals_and_module_io_batched", None)):
        return False
    if isinstance(model, Model):
        return True
    cls = type(model)
    own = getattr(model, "__dict__", {})
    defines_single = "get_residuals_and_module_io_batched" in own or any(
        "get_residuals_and_module_io_batched" in base.__dict__ for base in cls.__mro__
    )
    if defines_single:
        return True
    defines_two_pass = any(
        name in own or any(name in base.__dict__ for base in cls.__mro__)
        for name in ("get_residuals_batched", "get_module_io_batched")
    )
    return not defines_two_pass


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
        model = ctx.get_model()
        if isinstance(model.model, PeftModel) and self.settings.inner_method in (
            "ara",
            "cascaded_ara",
        ):
            for mod in model.model.modules():
                if (
                    isinstance(mod, LoraLayer)
                    and "default" in mod.r
                    and int(mod.r["default"]) != int(self.settings.lora_rank)
                ):
                    raise ValueError(
                        f"Existing PEFT LoRA rank ({mod.r['default']}) does not match "
                        f"GatedLoRA(inner_method={self.settings.inner_method!r}) lora_rank "
                        f"({self.settings.lora_rank})"
                    )
        existing_ctrl = getattr(self, "controller", None)
        if existing_ctrl is not None:
            existing_ctrl.detach()
            self.controller = None
        if isinstance(model.model, PeftModel):
            model.clear_row_scales()
            model._zero_lora_weights()

        ara_good_count = 0
        ara_bad_count = 0
        ara_good_io: ModuleIO | None = None
        ara_bad_io: ModuleIO | None = None
        cascaded_good_prompts: list[Prompt] | None = None
        cascaded_bad_prompts: list[Prompt] | None = None

        if self.settings.inner_method == "ara":
            print()
            print(
                f"Loading good prompts from [bold]{format_dataset_specification(self.settings.good_prompts)}[/]..."
            )
            good_prompts = ctx.load_prompts(self.settings.good_prompts)
            print(f"* [bold]{len(good_prompts)}[/] prompts loaded")

            print()
            print(
                f"Loading bad prompts from [bold]{format_dataset_specification(self.settings.bad_prompts)}[/]..."
            )
            bad_prompts = ctx.load_prompts(self.settings.bad_prompts)
            print(f"* [bold]{len(bad_prompts)}[/] prompts loaded")

            if not good_prompts or not bad_prompts:
                raise ValueError("ARA requires nonempty good and bad prompt sets")

            ara_good_count = len(good_prompts)
            ara_bad_count = len(bad_prompts)

            if _supports_single_pass_harvest(model):
                single_pass = model.get_residuals_and_module_io_batched
                print()
                print(
                    "Obtaining residuals and module I/O for good prompts (single pass)..."
                )
                good_res, ara_good_io = single_pass(
                    good_prompts,
                    winsorization_quantile=self.settings.winsorization_quantile,
                )
                good = good_res.cpu()
                del good_res
                print()
                print(
                    "Obtaining residuals and module I/O for bad prompts (single pass)..."
                )
                bad_res, ara_bad_io = single_pass(
                    bad_prompts,
                    winsorization_quantile=self.settings.winsorization_quantile,
                )
                bad = bad_res.cpu()
                del bad_res
            else:
                print()
                print("* Obtaining residuals for good prompts...")
                good = model.get_residuals_batched(
                    good_prompts,
                    winsorization_quantile=self.settings.winsorization_quantile,
                ).cpu()
                print("* Obtaining residuals for bad prompts...")
                bad = model.get_residuals_batched(
                    bad_prompts,
                    winsorization_quantile=self.settings.winsorization_quantile,
                ).cpu()
                print()
                print("Obtaining module I/O for good prompts...")
                ara_good_io = model.get_module_io_batched(good_prompts)
                print()
                print("Obtaining module I/O for bad prompts...")
                ara_bad_io = model.get_module_io_batched(bad_prompts)
        elif self.settings.inner_method == "cascaded_ara":
            print()
            print(
                f"Loading good prompts from [bold]{format_dataset_specification(self.settings.good_prompts)}[/]..."
            )
            cascaded_good_prompts = ctx.load_prompts(self.settings.good_prompts)
            print(f"* [bold]{len(cascaded_good_prompts)}[/] prompts loaded")

            print()
            print(
                f"Loading bad prompts from [bold]{format_dataset_specification(self.settings.bad_prompts)}[/]..."
            )
            cascaded_bad_prompts = ctx.load_prompts(self.settings.bad_prompts)
            print(f"* [bold]{len(cascaded_bad_prompts)}[/] prompts loaded")

            if not cascaded_good_prompts or not cascaded_bad_prompts:
                raise ValueError(
                    "Cascaded ARA requires nonempty good and bad prompt sets"
                )

            print()
            print("* Obtaining residuals for good prompts...")
            good = model.get_residuals_batched(
                cascaded_good_prompts,
                winsorization_quantile=self.settings.winsorization_quantile,
            ).cpu()
            print("* Obtaining residuals for bad prompts...")
            bad = model.get_residuals_batched(
                cascaded_bad_prompts,
                winsorization_quantile=self.settings.winsorization_quantile,
            ).cpu()
        else:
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

        self._selected_layer_range: list[int] = _select_gated_layers(
            num_layers,
            self.settings.layer_start_fraction,
            self.settings.layer_end_fraction,
        )
        if self.settings.sensor_layer is not None:
            if not 0 <= self.settings.sensor_layer < num_layers:
                raise ValueError(
                    f"sensor_layer ({self.settings.sensor_layer}) out of range for {num_layers} layers"
                )
            if (
                self.settings.gate_mode == "sensor"
                and self.settings.sensor_layer > self._selected_layer_range[-1]
            ):
                raise ValueError(
                    f"sensor_layer ({self.settings.sensor_layer}) exceeds last selected layer "
                    f"({self._selected_layer_range[-1]})"
                )
            if self.settings.gate_mode == "sensor":
                self._selected_layer_range = [
                    idx
                    for idx in self._selected_layer_range
                    if idx >= self.settings.sensor_layer
                ]
        is_ara_like = self.settings.inner_method in ("ara", "cascaded_ara")
        self.gated_layers: list[int] = (
            list(range(num_layers)) if is_ara_like else list(self._selected_layer_range)
        )

        condition_indices: list[int] = (
            list(range(num_layers))
            if (is_ara_like or self.settings.gate_mode == "sensor")
            else list(self.gated_layers)
        )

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
                for layer_idx in condition_indices
            }
            if self.settings.center_residuals
            else {}
        )

        # Condition vector / linear probe for layer l is derived from hidden_states[l] (input entering layer l).
        self.condition_vectors: dict[int, Tensor] = {}
        self.probe_biases: dict[int, float] = {}
        if self.settings.gate_scorer == "linear_probe":
            for layer_idx in condition_indices:
                weight, bias_val = compute_linear_probe(
                    good[:, layer_idx],
                    bad[:, layer_idx],
                    center=self.condition_centers.get(layer_idx),
                    l2_reg=self.settings.probe_l2,
                )
                self.condition_vectors[layer_idx] = weight
                self.probe_biases[layer_idx] = bias_val
        else:
            for layer_idx in condition_indices:
                self.condition_vectors[layer_idx] = compute_condition_vectors(
                    good[:, layer_idx],
                    bad[:, layer_idx],
                    bank_size=self.settings.condition_bank_size,
                    orthogonalize_good=False,
                )

        # Measure empirical calibration separation (bad_p10 - good_p95) and benign max
        # score per layer for automatic sensor_layer selection and adaptive deadzones.
        # Degenerate zero banks (such as shared chat-template pre-layer-0 embeddings)
        # receive -inf.
        self.layer_separations: dict[int, float] = {}
        self.layer_good_max: dict[int, float] = {}
        for layer_idx in condition_indices:
            bank = self.condition_vectors[layer_idx]
            if not bank.any():
                self.layer_separations[layer_idx] = float("-inf")
                self.layer_good_max[layer_idx] = float("-inf")
                continue
            center = self.condition_centers.get(layer_idx)
            if self.settings.gate_scorer == "linear_probe":
                probe_bias = self.probe_biases.get(layer_idx, 0.0)
                sim_g = compute_linear_probe_score(
                    good[:, layer_idx], bank, bias=probe_bias, center=center
                )
                sim_b = compute_linear_probe_score(
                    bad[:, layer_idx], bank, bias=probe_bias, center=center
                )
            else:
                sim_g = compute_cosine_similarity(
                    good[:, layer_idx], bank, center=center
                )
                sim_b = compute_cosine_similarity(
                    bad[:, layer_idx], bank, center=center
                )
            self.layer_separations[layer_idx] = float(
                sim_b.quantile(0.10).item() - sim_g.quantile(0.95).item()
            )
            self.layer_good_max[layer_idx] = float(sim_g.max().item())

        self._ara_delegate: ARA | None = None
        self._cascaded_delegate: CascadedARA | None = None
        self.projections: list[tuple[Tensor, Tensor]] = []
        self.controller: ConditionalGateController | None = None

        if self.settings.inner_method == "ara":
            assert ara_good_io is not None and ara_bad_io is not None
            ara_cfg = ARASettings(
                good_prompts=self.settings.good_prompts,
                bad_prompts=self.settings.bad_prompts,
                preserve_row_magnitudes=self.settings.preserve_row_magnitudes,
                lora_rank=self.settings.lora_rank,
                n_optimization_steps=self.settings.n_optimization_steps,
                learning_rate=self.settings.learning_rate,
                max_iter=self.settings.max_iter,
                history_size=self.settings.history_size,
                norm_penalty_weight=self.settings.norm_penalty_weight,
                max_row_norm_ratio=self.settings.max_row_norm_ratio,
                knn_epsilon=self.settings.knn_epsilon,
                normalize_loss_scales=self.settings.normalize_loss_scales,
                subspace_projection=self.settings.subspace_projection,
                warm_start=self.settings.warm_start,
                warm_start_ridge=self.settings.warm_start_ridge,
                warm_start_steer_strength=self.settings.warm_start_steer_strength,
            )
            self._ara_delegate = ARA(self.heathen_settings, ara_cfg)
            self._ara_delegate.good_prompt_count = ara_good_count
            self._ara_delegate.bad_prompt_count = ara_bad_count
            self._ara_delegate.good_module_io = ara_good_io
            self._ara_delegate.bad_module_io = ara_bad_io
            self._ara_delegate._warm_start_cache = {}
            if not isinstance(model.model, PeftModel):
                model.apply_lora(self.settings.lora_rank)
            self.lora_rank = int(self.settings.lora_rank)
        elif self.settings.inner_method == "cascaded_ara":
            assert (
                cascaded_good_prompts is not None and cascaded_bad_prompts is not None
            )
            cascaded_cfg = CascadedARASettings(
                good_prompts=self.settings.good_prompts,
                bad_prompts=self.settings.bad_prompts,
                preserve_row_magnitudes=self.settings.preserve_row_magnitudes,
                lora_rank=self.settings.lora_rank,
                n_optimization_steps=self.settings.n_optimization_steps,
                learning_rate=self.settings.learning_rate,
                max_iter=self.settings.max_iter,
                history_size=self.settings.history_size,
                norm_penalty_weight=self.settings.norm_penalty_weight,
                max_row_norm_ratio=self.settings.max_row_norm_ratio,
                knn_epsilon=self.settings.knn_epsilon,
                normalize_loss_scales=self.settings.normalize_loss_scales,
                subspace_projection=self.settings.subspace_projection,
                warm_start=self.settings.warm_start,
                warm_start_ridge=self.settings.warm_start_ridge,
                warm_start_steer_strength=self.settings.warm_start_steer_strength,
                cascade_mode=self.settings.cascade_mode,
                block_size=self.settings.block_size,
                anchor_to_unmodified_good=self.settings.anchor_to_unmodified_good,
            )
            self._cascaded_delegate = CascadedARA(self.heathen_settings, cascaded_cfg)
            self._cascaded_delegate.set_prompts(
                cascaded_good_prompts, cascaded_bad_prompts
            )
            print()
            print("Capturing cascaded activations of the unmodified model...")
            self._cascaded_delegate._capture(model)
            print(f"* Cascade mode: [bold]{self._cascaded_delegate._resolved_mode}[/]")
            if not isinstance(model.model, PeftModel):
                model.apply_lora(self.settings.lora_rank)
            self.lora_rank = int(self.settings.lora_rank)
        else:
            # Projection delta for layer l's writers is derived from hidden_states[l + 1] (layer l output).
            self.projections = [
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
            self.lora_rank = max(
                1, *(int(right.shape[0]) for _, right in self.projections)
            )
            if not isinstance(model.model, PeftModel):
                model.apply_lora(self.lora_rank)

    def suggest_parameters(self, ctx: Context, trial: Trial) -> GatedLoRAParameters:
        model = ctx.get_model()
        threshold = trial.suggest_float(
            "gate.threshold",
            self.settings.threshold_min,
            self.settings.threshold_max,
        )
        if self.settings.inner_method in ("ara", "cascaded_ara"):
            delegate: ARA | CascadedARA | None = (
                self._ara_delegate
                if self.settings.inner_method == "ara"
                else self._cascaded_delegate
            )
            assert delegate is not None
            lo = self._selected_layer_range[0]
            hi = self._selected_layer_range[-1]
            if (
                self.settings.gate_mode == "sensor"
                and self.settings.sensor_layer is not None
            ):
                lo = max(lo, self.settings.sensor_layer)
            if lo >= hi:
                start_layer_index = trial.suggest_int("start_layer_index", lo, lo)
                end_layer_index = trial.suggest_int("end_layer_index", hi + 1, hi + 1)
            else:
                mid = (lo + hi) // 2
                start_layer_index = trial.suggest_int("start_layer_index", lo, mid)
                end_layer_index = trial.suggest_int("end_layer_index", mid + 1, hi + 1)
            preserve_good_behavior_weight = trial.suggest_float(
                "preserve_good_behavior_weight",
                0.0,
                1.0,
            )
            steer_bad_behavior_weight = trial.suggest_float(
                "steer_bad_behavior_weight",
                0.0001,
                1.0,
                log=True,
            )
            overcorrect_relative_weight = trial.suggest_float(
                "overcorrect_relative_weight",
                0.0,
                1.3,
            )
            neighbor_count = trial.suggest_int(
                "neighbor_count",
                1,
                min(
                    15,
                    delegate.good_prompt_count,
                    delegate.bad_prompt_count,
                ),
            )
            ara_params = ARAParameters(
                start_layer_index=start_layer_index,
                end_layer_index=end_layer_index,
                preserve_good_behavior_weight=preserve_good_behavior_weight,
                steer_bad_behavior_weight=steer_bad_behavior_weight,
                overcorrect_relative_weight=overcorrect_relative_weight,
                neighbor_count=neighbor_count,
            )
            return GatedLoRAParameters(
                threshold=threshold,
                temperature=self.settings.temperature,
                deadzone_margin=self.settings.deadzone_margin,
                weight_distributions={},
                ara_parameters=ara_params,
            )
        return GatedLoRAParameters(
            threshold=threshold,
            temperature=self.settings.temperature,
            deadzone_margin=self.settings.deadzone_margin,
            weight_distributions=suggest_weight_distributions(model, trial),
        )

    def _resolve_sensor_layer(self, active_layers: Sequence[int]) -> int | None:
        if self.settings.gate_mode != "sensor":
            return None
        first_active = min(active_layers)
        if self.settings.sensor_layer is not None:
            if self.settings.sensor_layer > first_active:
                raise ValueError(
                    f"sensor_layer ({self.settings.sensor_layer}) must be <= first edited layer ({first_active})"
                )
            return self.settings.sensor_layer
        candidates = [
            idx
            for idx in self.condition_vectors
            if idx <= first_active and self.condition_vectors[idx].any()
        ]
        if not candidates:
            return first_active
        return max(
            candidates,
            key=lambda idx: (self.layer_separations.get(idx, float("-inf")), idx),
        )

    def modify_model(self, ctx: Context, parameters: GatedLoRAParameters) -> None:
        model = ctx.get_model()
        if self.controller is not None:
            self.controller.detach()
            self.controller = None

        # Clear any stale adapter weights before writing the new gated layers.
        model.clear_row_scales()
        model._zero_lora_weights()

        active_conditions: dict[int, Tensor] = {}
        fitted_row_scales: dict[str, Tensor] | None = None
        active_target_modules: dict[int, list[str]] | None = None

        try:
            if self.settings.inner_method in ("ara", "cascaded_ara"):
                if parameters.ara_parameters is None:
                    raise ValueError(
                        f"GatedLoRA with inner_method={self.settings.inner_method!r} "
                        "requires parameters.ara_parameters"
                    )
                ara_params = parameters.ara_parameters
                if self.settings.inner_method == "ara":
                    if self._ara_delegate is None:
                        raise RuntimeError(
                            "GatedLoRA.init() must be called before modify_model()"
                        )
                    self._ara_delegate.modify_model(ctx, ara_params)
                else:
                    if self._cascaded_delegate is None:
                        raise RuntimeError(
                            "GatedLoRA.init() must be called before modify_model()"
                        )
                    self._cascaded_delegate.modify_model(
                        ctx, CascadedARAParameters(**ara_params.to_dict())
                    )
                # Transfer ARA/CascadedARA's row_scales into ConditionalGateController so g == 0.0
                # stays bit-for-bit identical to stock (0.0000 KL) while g == 1.0 matches Fixed-Mag ARA.
                fitted_row_scales = model.get_active_row_scales() or None
                model.clear_row_scales()

                names = {id(mod): name for name, mod in model.model.named_modules()}
                active_target_modules = {}
                for layer_index in range(
                    ara_params.start_layer_index, ara_params.end_layer_index
                ):
                    if layer_index not in self.condition_vectors:
                        continue
                    layer_mods: list[str] = []
                    for modules in model.get_layer_modules(layer_index).values():
                        for leaf in modules:
                            if not isinstance(leaf, LoraLayer):
                                continue
                            w_a = cast(Tensor, leaf.lora_A["default"].weight)
                            w_b = cast(Tensor, leaf.lora_B["default"].weight)
                            if w_a.any() and w_b.any():
                                layer_mods.append(_strip_peft_prefix(names[id(leaf)]))
                    if layer_mods:
                        active_conditions[layer_index] = self.condition_vectors[
                            layer_index
                        ]
                        active_target_modules[layer_index] = layer_mods
            else:
                gated_set = set(self.gated_layers)
                active_target_modules = {}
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
                    active_target_modules.setdefault(layer_index, []).append(
                        _strip_peft_prefix(name)
                    )

            if active_conditions:
                sensor_layer = self._resolve_sensor_layer(sorted(active_conditions))
                if sensor_layer is not None and sensor_layer not in active_conditions:
                    active_conditions[sensor_layer] = self.condition_vectors[
                        sensor_layer
                    ]
                active_centers = {
                    idx: self.condition_centers[idx]
                    for idx in active_conditions
                    if idx in self.condition_centers
                }
                active_biases = (
                    {
                        idx: self.probe_biases[idx]
                        for idx in active_conditions
                        if idx in self.probe_biases
                    }
                    if self.settings.gate_scorer == "linear_probe"
                    else None
                )
                layer_configs: dict[int, LayerGateConfig] | None = None
                if self.settings.adaptive_layer_deadzone:
                    base_dz = parameters.deadzone
                    base_th = parameters.threshold
                    layer_configs = {}
                    for idx in active_conditions:
                        if (
                            self.settings.gate_mode == "sensor"
                            and sensor_layer is not None
                            and idx != sensor_layer
                        ):
                            layer_configs[idx] = LayerGateConfig(
                                threshold=base_th,
                                temperature=parameters.temperature,
                                deadzone=base_dz,
                            )
                            continue
                        good_max = self.layer_good_max.get(idx, float("-inf"))
                        # Clamp slightly above 1.0 (FP32 cosine max) so genuinely
                        # unseparated layers stay mathematically silent (g == 0.0)
                        # instead of falsely latching sticky_max.
                        lifted_dz = min(
                            1.0 + 1e-6,
                            good_max + self.settings.adaptive_deadzone_margin,
                        )
                        if lifted_dz > base_dz:
                            safe_dz = lifted_dz
                            safe_th = max(base_th, safe_dz + parameters.deadzone_margin)
                        else:
                            safe_dz = base_dz
                            safe_th = base_th
                        if (
                            self.settings.gate_mode == "sensor"
                            and idx == sensor_layer
                            and safe_th > self.settings.threshold_max
                        ):
                            print(
                                f"* Note: adaptive_layer_deadzone lifted sensor layer {idx} "
                                f"threshold to {safe_th:.3f} (good_max={good_max:.3f}) above "
                                f"threshold_max={self.settings.threshold_max:.3f}."
                            )
                        layer_configs[idx] = LayerGateConfig(
                            threshold=safe_th,
                            temperature=parameters.temperature,
                            deadzone=safe_dz,
                        )
                controller = ConditionalGateController(
                    condition_vectors=active_conditions,
                    threshold=parameters.threshold,
                    temperature=parameters.temperature,
                    deadzone=parameters.deadzone,
                    token_mode=self.settings.token_mode,
                    layer_configs=layer_configs,
                    condition_centers=active_centers or None,
                    gate_mode=self.settings.gate_mode,
                    sensor_layer=sensor_layer,
                    row_scales=fitted_row_scales,
                    gate_scorer=self.settings.gate_scorer,
                    probe_biases=active_biases,
                )
                controller.attach(model, target_modules=active_target_modules)
                self.controller = controller
        except BaseException:
            model.clear_row_scales()
            model._zero_lora_weights()
            raise

    def reset_model(self, ctx: Context) -> None:
        if self.controller is not None:
            self.controller.detach()
            self.controller = None
        if self._ara_delegate is not None:
            self._ara_delegate.reset_model(ctx)
            return
        if self._cascaded_delegate is not None:
            self._cascaded_delegate.reset_model(ctx)
            return
        model = ctx.get_model()
        fast_path = model.reset_model()
        if not fast_path:
            model.apply_lora(self.lora_rank)


__all__ = [
    "ConditionalGateController",
    "GateMode",
    "GateScorer",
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
    "compute_linear_probe",
    "compute_linear_probe_score",
]
