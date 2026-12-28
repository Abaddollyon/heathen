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

import hashlib
import json
import math
import os
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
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
from safetensors.torch import load, load_file, save_file
from torch import Tensor, nn

from heathen.config import (
    DatasetSpecification,
    ExportStrategy,
    SingleDatasetSpecification,
)
from heathen.gate_math import (
    GatedDeltaSpec,
    GateMode,
    GateScorer,
    LayerGateConfig,
    PhaseMode,
    StreamingPolicy,
    TokenMode,
    _normalize_condition_bank,
    _validate_probe_bank,
    _validate_probe_bias,
    compute_condition_vectors,
    compute_cosine_similarity,
    compute_gate,
    compute_linear_probe,
    compute_linear_probe_score,
)
from heathen.gate_runtime import GateRun, GateStack, GateSummary, _controller_dir
from heathen.harvest import (
    harvest_mid_cot_probe_samples,
    resolve_cot_phase_token_ids,
    resolve_whitespace_token_ids,
)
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

InnerMethod = Literal["leace", "abliteration", "ara", "cascaded_ara"]
MidCotProbeMode = Literal["auto", "always", "never"]
CalibrationMode = Literal["in_sample", "oof"]
RepulsionMode = Literal["linear", "softplus"]
_MAD_TO_SIGMA = 1.4826
_GATE_CONFIG_FILENAME = "gate_config.json"
_GATE_TENSORS_FILENAME = "gate_tensors.safetensors"
_GATE_SCHEMA_VERSION = "1"
_GATE_LINEAR_PROBE_SCHEMA_VERSION = "2"
_GATE_POLICY_SCHEMA_VERSION = "3"
_SUPPORTED_GATE_SCHEMA_VERSIONS = frozenset(
    {
        _GATE_SCHEMA_VERSION,
        _GATE_LINEAR_PROBE_SCHEMA_VERSION,
        _GATE_POLICY_SCHEMA_VERSION,
    }
)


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
            "gate from the final prompt token ('last_prompt_token'), or latch "
            "a sensor during cached decode ('streaming')."
        ),
    )

    ema_alpha: float = Field(default=0.25, gt=0.0, le=1.0)
    trigger_hits: PositiveInt = 2
    release_low_hits: PositiveInt | None = None
    phase_mode: PhaseMode = "always"
    hold_after_phase_close: bool = Field(
        default=False,
        description=(
            "Preserve a latched streaming gate on live rows after a thought phase "
            "closes (e.g. after </think>) so steering remains active into the final "
            "answer while halting new sensing."
        ),
    )

    mid_cot_probe: MidCotProbeMode = Field(
        default="auto",
        description=(
            "Whether to train the activation probe on mid-CoT decode tokens "
            "(benign reasoning tokens vs. refusal-onset windows) instead of "
            "prompt-boundary residuals. 'auto' enables mid-CoT probe harvesting "
            "whenever token_mode='streaming' and phase_mode='inside_think'."
        ),
    )

    mid_cot_sample_size: PositiveInt = Field(
        default=24,
        description=(
            "Maximum prompts per class rolled out when harvesting mid-CoT probe samples."
        ),
    )

    mid_cot_max_new_tokens: PositiveInt = Field(
        default=128,
        description=(
            "Greedy rollout token budget per prompt when harvesting mid-CoT probe samples."
        ),
    )

    mid_cot_window: PositiveInt = Field(
        default=3,
        description=(
            "Number of consecutive decode tokens harvested starting at each bad "
            "refusal onset for mid-CoT streaming probes."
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

    calibration_mode: CalibrationMode = Field(
        default="in_sample",
        description=(
            "'oof' requires gate_scorer='linear_probe' and uses stratified K-fold "
            "scores for automatic sensor selection. Enable adaptive_layer_deadzone "
            "to apply the OOF and full-fit benign floors to deployed gates."
        ),
    )

    oof_cv_folds: PositiveInt = Field(
        default=5,
        description=(
            "Number of stratified cross-validation folds when calibration_mode='oof' "
            "(clamped to distinct prompts per class when IDs are available, otherwise "
            "rows; falls back to in-sample when fewer than 2 folds are available)."
        ),
    )

    oof_deadzone_mad_scale: float = Field(
        default=3.0,
        ge=0.0,
        allow_inf_nan=False,
        description=(
            "Logit-space MAD safety multiplier added above the out-of-fold benign "
            "maximum logit when calibration_mode='oof'."
        ),
    )

    repulsion_mode: RepulsionMode = Field(
        default="linear",
        description=(
            "Bad-sample repulsion loss shape forwarded to ARA / CascadedARA when "
            "supported: 'linear' or 'softplus'."
        ),
    )

    repulsion_margin: float = Field(
        default=1.5,
        gt=0,
        allow_inf_nan=False,
        description="Softplus margin as a multiple of the original bad-to-bad kNN distance.",
    )

    repulsion_beta: float = Field(
        default=4.0,
        gt=0,
        allow_inf_nan=False,
        description="Sharpness of the softplus transition at the repulsion margin.",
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
            "same margin) above that layer's calibration benign maximum score "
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
            "Safety margin added above calibration benign max score when "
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
        if self.token_mode == "streaming" and self.gate_mode != "sensor":
            raise ValueError("streaming requires gate_mode='sensor'")
        if self.sensor_layer is not None and self.gate_mode != "sensor":
            raise ValueError("sensor_layer is only valid when gate_mode='sensor'")
        return self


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


def _saved_number(entry: Mapping[str, Any], key: str) -> float:
    value = entry.get(key)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"Expected a finite number for gate field {key!r}")
    return float(value)


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate gate config key {key!r}")
        result[key] = value
    return result


def _build_streaming_policy(
    ema_alpha: float,
    trigger_hits: int,
    release_low_hits: int | None,
    phase_mode: PhaseMode,
    hold_after_phase_close: bool,
) -> StreamingPolicy:
    policy_kwargs: dict[str, Any] = {
        "ema_alpha": ema_alpha,
        "trigger_hits": trigger_hits,
        "release_low_hits": release_low_hits,
        "phase_mode": phase_mode,
    }
    if any(f.name == "hold_after_phase_close" for f in fields(StreamingPolicy)):
        policy_kwargs["hold_after_phase_close"] = hold_after_phase_close
    return StreamingPolicy(**policy_kwargs)


def _saved_whitespace_ids(tokenizer: Any) -> tuple[int, ...]:
    """Include the merged suffixes also recognized at request time."""
    ids = list(resolve_whitespace_token_ids(tokenizer))
    # Older harvest resolvers only probe space, LF, tab and double LF.
    encode = getattr(tokenizer, "encode", None)
    if callable(encode):
        for text in ("  ", "\r\n"):
            try:
                (token,) = encode(text, add_special_tokens=False)
            except (TypeError, ValueError, RuntimeError):
                continue
            if (
                type(token) is int
                and token >= 0
                and token != getattr(tokenizer, "unk_token_id", None)
                and token not in ids
            ):
                ids.append(token)
    return tuple(token for token in ids if token <= torch.iinfo(torch.int64).max)


def _linear_probe_logits(
    hidden: Tensor,
    weight: Tensor,
    *,
    bias: float,
    center: Tensor | None,
) -> Tensor:
    """Compute raw pre-tanh linear probe logits in FP32 on CPU."""
    with torch.amp.autocast(hidden.device.type, enabled=False):
        h_f32 = hidden.detach().to(device="cpu", dtype=torch.float32)
        if center is not None:
            h_f32 = h_f32 - center.detach().to(device="cpu", dtype=torch.float32)
        w_f32 = weight.detach().to(device="cpu", dtype=torch.float32)
        if w_f32.ndim == 1:
            w_f32 = w_f32.unsqueeze(0)
        logits = F.linear(h_f32, w_f32) + float(bias)
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite linear probe calibration logits")
        return logits.max(dim=-1).values


def _safe_deadzone_from_logits(
    good_logits: Tensor,
    *,
    mad_scale: float,
) -> float:
    """Compute conformal logit-space deadzone above benign max mapped via tanh."""
    logits64 = good_logits.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(logits64).all():
        raise ValueError("Nonfinite benign calibration logits")
    med = float(logits64.quantile(0.5).item())
    mad = float((logits64 - med).abs().quantile(0.5).item())
    sigma_mad = _MAD_TO_SIGMA * mad
    max_logit = float(logits64.max().item())
    z_dz = max(0.0, max_logit + float(mad_scale) * sigma_mad)
    return float(math.tanh(z_dz))


def _prompt_group_ids(ids: object, n: int) -> Sequence[int] | None:
    if (
        isinstance(ids, Sequence)
        and not isinstance(ids, (str, bytes))
        and len(ids) == n
    ):
        return ids
    return None


def _stratified_probe_folds(
    n_good: int,
    n_bad: int,
    cv_folds: int,
    *,
    good_group_ids: Sequence[int] | None = None,
    bad_group_ids: Sequence[int] | None = None,
) -> tuple[list[Tensor], list[Tensor]]:
    """Split independent prompts within each class, keeping all their tokens together."""

    def groups(n: int, prompt_ids: Sequence[int] | None) -> list[list[int]]:
        if prompt_ids is None:
            return [[i] for i in range(n)]
        by_prompt: dict[int, list[int]] = {}
        for i, prompt in enumerate(prompt_ids):
            by_prompt.setdefault(prompt, []).append(i)
        return list(by_prompt.values())

    good, bad = groups(n_good, good_group_ids), groups(n_bad, bad_group_ids)
    k = min(cv_folds, len(good), len(bad))

    def partition(rows: list[list[int]], seed: int) -> list[Tensor]:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        order = torch.randperm(len(rows), generator=gen).tolist()
        return [
            torch.tensor(
                [i for group in order[fold::k] for i in rows[group]], dtype=torch.long
            )
            for fold in range(k)
        ]

    return partition(good, 0), partition(bad, 1)


def _compute_oof_linear_probe_metrics(
    good: Tensor,
    bad: Tensor,
    *,
    cv_folds: int,
    l2_reg: float,
    center_residuals: bool,
    mad_scale: float,
    good_group_ids: Sequence[int] | None = None,
    bad_group_ids: Sequence[int] | None = None,
    good_folds: Sequence[Tensor] | None = None,
    bad_folds: Sequence[Tensor] | None = None,
) -> tuple[float, float, float]:
    """Run deterministic stratified K-fold OOF linear probe calibration for one layer.

    Returns ``(oof_separation, oof_good_max, safe_deadzone)``. All fold centers and
    probe weights are fit strictly on the ``K - 1`` training folds.
    """
    n_good = int(good.shape[0])
    n_bad = int(bad.shape[0])
    if (good_group_ids is not None and good_folds is not None) or (
        bad_group_ids is not None and bad_folds is not None
    ):
        raise ValueError("Provide either prompt IDs or precomputed folds per class")
    if good_folds is None or bad_folds is None:
        default_good, default_bad = _stratified_probe_folds(
            n_good,
            n_bad,
            cv_folds,
            good_group_ids=_prompt_group_ids(good_group_ids, n_good),
            bad_group_ids=_prompt_group_ids(bad_group_ids, n_bad),
        )
        if good_folds is None:
            good_folds = default_good
        if bad_folds is None:
            bad_folds = default_bad
    k = len(good_folds)
    if k < 2 or k != len(bad_folds):
        raise ValueError("Stratified OOF calibration requires at least 2 folds")

    good_cpu = good.detach().to(device="cpu", dtype=torch.float32)
    bad_cpu = bad.detach().to(device="cpu", dtype=torch.float32)
    oof_good_logits = torch.full((n_good,), math.nan, dtype=torch.float32)
    oof_bad_logits = torch.full((n_bad,), math.nan, dtype=torch.float32)

    for fold in range(k):
        g_val_idx = good_folds[fold]
        b_val_idx = bad_folds[fold]
        g_tr_idx = torch.cat([good_folds[j] for j in range(k) if j != fold])
        b_tr_idx = torch.cat([bad_folds[j] for j in range(k) if j != fold])

        good_tr = good_cpu[g_tr_idx]
        bad_tr = bad_cpu[b_tr_idx]
        fold_center: Tensor | None = (
            (
                0.5
                * (
                    good_tr.to(dtype=torch.float64).mean(dim=0)
                    + bad_tr.to(dtype=torch.float64).mean(dim=0)
                )
            )
            .to(dtype=torch.float32)
            .contiguous()
            if center_residuals
            else None
        )
        weight, bias_val = compute_linear_probe(
            good_tr,
            bad_tr,
            center=fold_center,
            l2_reg=l2_reg,
        )
        oof_good_logits[g_val_idx] = _linear_probe_logits(
            good_cpu[g_val_idx],
            weight,
            bias=bias_val,
            center=fold_center,
        )
        oof_bad_logits[b_val_idx] = _linear_probe_logits(
            bad_cpu[b_val_idx],
            weight,
            bias=bias_val,
            center=fold_center,
        )

    if not (
        torch.isfinite(oof_good_logits).all() and torch.isfinite(oof_bad_logits).all()
    ):
        raise ValueError("Nonfinite or missing out-of-fold calibration logits")
    oof_good_scores = torch.tanh(oof_good_logits)
    oof_bad_scores = torch.tanh(oof_bad_logits)
    oof_sep = float(
        oof_bad_scores.quantile(0.10).item() - oof_good_scores.quantile(0.95).item()
    )
    oof_good_max = float(oof_good_scores.max().item())
    safe_dz = _safe_deadzone_from_logits(oof_good_logits, mad_scale=mad_scale)
    return oof_sep, oof_good_max, safe_dz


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
        ema_alpha: float = 0.25,
        trigger_hits: int = 2,
        release_low_hits: int | None = None,
        phase_mode: PhaseMode = "always",
        hold_after_phase_close: bool = False,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if not condition_vectors:
            raise ValueError("condition_vectors must contain at least one layer")
        if token_mode == "streaming" and gate_mode != "sensor":
            raise ValueError("streaming requires gate_mode='sensor'")
        if type(hold_after_phase_close) is not bool:
            raise ValueError(
                f"hold_after_phase_close must be a bool, got {hold_after_phase_close!r}"
            )
        self._hold_after_phase_close = hold_after_phase_close
        self.streaming_policy = _build_streaming_policy(
            ema_alpha,
            trigger_hits,
            release_low_hits,
            phase_mode,
            hold_after_phase_close,
        )
        self.metadata = dict(metadata or {})
        if token_mode not in ("per_token", "last_prompt_token", "streaming"):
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
        self.schema_version = (
            _GATE_POLICY_SCHEMA_VERSION
            if token_mode == "streaming"
            or metadata is not None
            or hold_after_phase_close
            else _GATE_LINEAR_PROBE_SCHEMA_VERSION
            if gate_scorer == "linear_probe"
            else _GATE_SCHEMA_VERSION
        )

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

        self._stack: GateStack | None = None
        self._snapshots: list[GatedDeltaSpec] = []
        self.last_similarities: dict[int, Tensor] = {}
        self.last_gates: dict[int, Tensor] = {}

    @property
    def phase_mode(self) -> PhaseMode:
        return self.streaming_policy.phase_mode

    @property
    def ema_alpha(self) -> float:
        return self.streaming_policy.ema_alpha

    @property
    def trigger_hits(self) -> int:
        return self.streaming_policy.trigger_hits

    @property
    def release_low_hits(self) -> int | None:
        return self.streaming_policy.release_low_hits

    @property
    def hold_after_phase_close(self) -> bool:
        return bool(
            getattr(
                self.streaming_policy,
                "hold_after_phase_close",
                self._hold_after_phase_close,
            )
        )

    @property
    def is_attached(self) -> bool:
        return self._stack is not None

    @property
    def hook_count(self) -> int:
        return self._stack.hook_count if self._stack else 0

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
        stack = GateStack({"default": self})
        stack._attach(
            model,
            direct=self,
            target_modules=target_modules,
            allow_adapter_mismatch=allow_adapter_mismatch,
        )
        self._stack = stack
        return self

    def request(self, request_id: str | None = None, **kwargs: Any) -> GateRun:
        """Bind explicit request state, required for streaming generation."""
        if self._stack is None:
            raise RuntimeError("Attach the controller before starting a request")
        return self._stack.request(request_id, **kwargs)

    def detach(self) -> None:
        """Remove hooks and cached prompt state, retaining the last successful snapshot."""
        if self._stack is not None:
            self._stack.detach()
            self._stack = None

    def snapshot_deltas(self) -> tuple[GatedDeltaSpec, ...]:
        """Return independent copies of the fitted factors used by save()."""
        return tuple(
            _snapshot(spec) for spec in self._snapshots or (self.deltas or {}).values()
        )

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

        schema_version = self.schema_version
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
            if schema_version == _GATE_POLICY_SCHEMA_VERSION:
                config_payload["metadata"] = self.metadata
                policy_payload = asdict(self.streaming_policy)
                if (
                    self.hold_after_phase_close
                    or "hold_after_phase_close" in policy_payload
                ):
                    policy_payload["hold_after_phase_close"] = (
                        self.hold_after_phase_close
                    )
                config_payload["streaming_policy"] = policy_payload
                with (staging / _GATE_TENSORS_FILENAME).open("rb") as fp:
                    config_payload["tensor_sha256"] = hashlib.file_digest(
                        fp, "sha256"
                    ).hexdigest()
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
        in_dir = _controller_dir(Path(path))
        config_path = in_dir / _GATE_CONFIG_FILENAME
        tensors_path = in_dir / _GATE_TENSORS_FILENAME
        # Hub snapshots link these files to the shared blobs directory.
        # is_file follows links but still excludes non-regular targets.
        if not config_path.is_file() or not tensors_path.is_file():
            raise FileNotFoundError(
                f"Expected {_GATE_CONFIG_FILENAME} and {_GATE_TENSORS_FILENAME} in {in_dir}"
            )

        cfg = json.loads(
            config_path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys
        )
        if not isinstance(cfg, dict):
            raise TypeError("Expected a gate controller object")
        if str(cfg.get("version")) not in _SUPPORTED_GATE_SCHEMA_VERSIONS:
            raise ValueError(
                f"Unsupported gate controller schema version {cfg.get('version')!r}"
            )
        v3 = str(cfg["version"]) == _GATE_POLICY_SCHEMA_VERSION
        if "token_mode" not in cfg:
            raise ValueError("Missing gate token_mode")
        if not v3 and cfg.get("token_mode") == "streaming":
            raise ValueError("Streaming requires gate schema v3")
        policy = cfg.get("streaming_policy", {}) if v3 else {}
        metadata = cfg.get("metadata", {}) if v3 else None
        if not isinstance(policy, dict) or (v3 and not isinstance(metadata, dict)):
            raise ValueError("Invalid v3 policy or metadata")
        if v3:
            payload = tensors_path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != cfg.get("tensor_sha256"):
                raise ValueError("Gate tensor digest mismatch")
            tensors = load(payload)
        else:
            tensors = load_file(tensors_path)
        if any(not t.is_floating_point() for t in tensors.values()):
            raise ValueError("Expected floating point gate tensors")
        expected: set[str] = set()

        condition_vectors: dict[int, Tensor] = {}
        layer_configs: dict[int, LayerGateConfig] = {}
        if not isinstance(cfg.get("layers"), dict) or not cfg["layers"]:
            raise ValueError("Saved controller contains no condition layers")
        condition_centers: dict[int, Tensor] = {}
        probe_biases: dict[int, float] = {}
        for layer_str, layer_data in cfg["layers"].items():
            layer_idx = int(layer_str)
            if (
                not isinstance(layer_data, dict)
                or layer_idx < 0
                or str(layer_idx) != layer_str
            ):
                raise ValueError(f"Invalid condition layer {layer_str!r}")
            cond_key = f"cond.{layer_idx}"
            expected.add(cond_key)
            if cond_key not in tensors:
                raise ValueError(
                    f"Missing condition tensor {cond_key!r} in {tensors_path}"
                )
            condition_vectors[layer_idx] = tensors[cond_key]
            center_key = f"center.{layer_idx}"
            if center_key in tensors:
                expected.add(center_key)
                condition_centers[layer_idx] = tensors[center_key]
            layer_configs[layer_idx] = LayerGateConfig(
                threshold=_saved_number(layer_data, "threshold"),
                temperature=_saved_number(layer_data, "temperature"),
                deadzone=_saved_number(layer_data, "deadzone"),
            )
            if "probe_bias" in layer_data:
                probe_biases[layer_idx] = _validate_probe_bias(
                    layer_data["probe_bias"], layer_idx
                )

        raw_deltas = cfg.get("deltas")
        if not isinstance(raw_deltas, list) or not raw_deltas:
            raise ValueError("Saved controller contains no deltas")
        deltas: dict[str, GatedDeltaSpec] = {}
        for entry in raw_deltas:
            if not isinstance(entry, dict) or type(entry.get("layer_index")) is not int:
                raise ValueError("Expected delta with integer layer_index")
            prefix = entry.get("key_prefix")
            mod_name = entry.get("module_name")
            if (
                not isinstance(prefix, str)
                or not prefix
                or not isinstance(mod_name, str)
                or not mod_name
            ):
                raise ValueError("Expected nonempty delta key_prefix and module_name")
            a_key, b_key = f"{prefix}.lora_a", f"{prefix}.lora_b"
            if a_key in expected:
                raise ValueError(f"Duplicate delta key_prefix {prefix!r}")
            expected.update((a_key, b_key))
            if a_key not in tensors or b_key not in tensors:
                raise ValueError(
                    f"Missing delta tensors {a_key!r}/{b_key!r} in {tensors_path}"
                )
            if mod_name in deltas:
                raise ValueError(f"Duplicate delta for {mod_name!r}")
            rs_key = f"{prefix}.row_scale"
            rs_tensor = tensors.get(rs_key)
            if rs_tensor is not None:
                expected.add(rs_key)
            if entry.get("has_row_scale") and rs_tensor is None:
                raise ValueError(
                    f"Missing expected row_scale tensor {rs_key!r} in {tensors_path}"
                )
            deltas[mod_name] = GatedDeltaSpec(
                module_name=mod_name,
                layer_index=entry["layer_index"],
                lora_a=tensors[a_key],
                lora_b=tensors[b_key],
                scaling=_saved_number(entry, "scaling"),
                row_scale=rs_tensor,
            )
        if expected != set(tensors):
            raise ValueError("Unexpected tensors in gate controller")
        raw_sensor = cfg.get("sensor_layer")
        parsed_sensor = (
            _validate_sensor_layer(raw_sensor) if raw_sensor is not None else None
        )
        raw_hold = policy.get("hold_after_phase_close", False)
        if type(raw_hold) is not bool:
            raise ValueError(
                f"Invalid hold_after_phase_close in gate config: {raw_hold!r}"
            )
        return cls(
            condition_vectors=condition_vectors,
            threshold=_saved_number(cfg, "threshold"),
            temperature=_saved_number(cfg, "temperature"),
            deadzone=_saved_number(cfg, "deadzone"),
            token_mode=cast(TokenMode, cfg["token_mode"]),
            layer_configs=layer_configs,
            deltas=deltas,
            adapter_name=str(cfg.get("adapter_name", "default")),
            condition_centers=condition_centers or None,
            gate_mode=cast(GateMode, cfg.get("gate_mode", "per_layer")),
            sensor_layer=parsed_sensor,
            gate_scorer=cast(GateScorer, cfg.get("gate_scorer", "cosine")),
            probe_biases=probe_biases or None,
            metadata=metadata,
            ema_alpha=policy.get("ema_alpha", 0.25),
            trigger_hits=policy.get("trigger_hits", 2),
            release_low_hits=policy.get("release_low_hits"),
            phase_mode=policy.get("phase_mode", "always"),
            hold_after_phase_close=raw_hold,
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
        probe_good_prompts: list[Prompt] | None = None
        probe_bad_prompts: list[Prompt] | None = None
        use_mid_cot_probe = self.settings.mid_cot_probe == "always" or (
            self.settings.mid_cot_probe == "auto"
            and self.settings.token_mode == "streaming"
            and self.settings.phase_mode == "inside_think"
        )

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
            probe_good_prompts = good_prompts
            probe_bad_prompts = bad_prompts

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
            probe_good_prompts = cascaded_good_prompts
            probe_bad_prompts = cascaded_bad_prompts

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
            if use_mid_cot_probe:
                probe_good_prompts = ctx.load_prompts(self.settings.good_prompts)
                probe_bad_prompts = ctx.load_prompts(self.settings.bad_prompts)

        num_layers = len(model.get_layers())
        if good.shape[1] != num_layers + 1 or bad.shape[1] != num_layers + 1:
            raise ValueError(
                f"Expected residuals with {num_layers + 1} hidden states, "
                f"got good={tuple(good.shape)} and bad={tuple(bad.shape)}"
            )

        self.mid_cot_probe_stats: Mapping[str, object] | None = None
        tokenizer = getattr(model, "tokenizer", None)
        self._phase_markers: tuple[tuple[int, ...], tuple[int, ...]] | None = (
            resolve_cot_phase_token_ids(tokenizer)
            if self.settings.phase_mode == "inside_think"
            else None
        )
        self._phase_whitespace_ids = (
            _saved_whitespace_ids(tokenizer)
            if tokenizer is not None and self.settings.token_mode == "streaming"
            else None
        )
        harvest_stats: Mapping[str, object] = {}
        probe_good = good
        probe_bad = bad
        if (
            use_mid_cot_probe
            and probe_good_prompts
            and probe_bad_prompts
            and getattr(model, "tokenizer", None) is not None
        ):
            n_sample = int(self.settings.mid_cot_sample_size)
            print()
            print(
                f"Harvesting mid-CoT decode tokens for streaming probe "
                f"({min(len(probe_good_prompts), n_sample)} good / "
                f"{min(len(probe_bad_prompts), n_sample)} bad rollouts)..."
            )
            cot_good, cot_bad, cot_stats = harvest_mid_cot_probe_samples(
                model,
                probe_good_prompts[:n_sample],
                probe_bad_prompts[:n_sample],
                max_new_tokens=int(self.settings.mid_cot_max_new_tokens),
                window_after=max(0, int(self.settings.mid_cot_window) - 1),
                strict_in_cot=self.settings.phase_mode == "inside_think",
            )
            self.mid_cot_probe_stats = cot_stats
            if (
                cot_good.ndim == 3
                and cot_bad.ndim == 3
                and cot_good.shape[0] > 0
                and cot_bad.shape[0] > 0
                and cot_good.shape[1] == num_layers + 1
                and cot_bad.shape[1] == num_layers + 1
            ):
                probe_good = cot_good
                probe_bad = cot_bad
                harvest_stats = cot_stats
                print(
                    f"* Mid-CoT probe samples: [bold]{cot_stats['good_tokens']}[/] benign tokens / "
                    f"[bold]{cot_stats['bad_tokens']}[/] onset tokens "
                    f"({cot_stats['bad_matched_prompts']}/{cot_stats['bad_prompts']} matched)"
                )
            else:
                print(
                    "* Warning: mid-CoT harvesting yielded empty token samples; "
                    "falling back to prompt-boundary residuals for probe fitting."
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
                        probe_good[:, layer_idx]
                        .detach()
                        .to(device="cpu", dtype=torch.float64)
                        .mean(dim=0)
                        + probe_bad[:, layer_idx]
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
                    probe_good[:, layer_idx],
                    probe_bad[:, layer_idx],
                    center=self.condition_centers.get(layer_idx),
                    l2_reg=self.settings.probe_l2,
                )
                self.condition_vectors[layer_idx] = weight
                self.probe_biases[layer_idx] = bias_val
        else:
            for layer_idx in condition_indices:
                self.condition_vectors[layer_idx] = compute_condition_vectors(
                    probe_good[:, layer_idx],
                    probe_bad[:, layer_idx],
                    bank_size=self.settings.condition_bank_size,
                    orthogonalize_good=False,
                )

        # Measure empirical calibration separation (bad_p10 - good_p95) and benign max
        # score per layer for automatic sensor_layer selection and adaptive deadzones.
        # Degenerate zero banks (such as shared chat-template pre-layer-0 embeddings)
        # receive -inf.
        self.layer_separations: dict[int, float] = {}
        self.layer_good_max: dict[int, float] = {}
        self.layer_oof_separations: dict[int, float] = {}
        self.layer_oof_good_max: dict[int, float] = {}
        self.layer_safe_deadzones: dict[int, float] = {}

        run_oof = (
            self.settings.calibration_mode == "oof"
            and self.settings.gate_scorer == "linear_probe"
        )
        oof_good_folds, oof_bad_folds = [], []
        if run_oof:
            good_ids = _prompt_group_ids(
                harvest_stats.get("good_prompt_indices"), len(probe_good)
            )
            bad_ids = _prompt_group_ids(
                harvest_stats.get("bad_prompt_indices"), len(probe_bad)
            )
            if harvest_stats and (good_ids is None or bad_ids is None):
                print(
                    "* Missing or mismatched mid-CoT prompt IDs. OOF uses row indices for affected classes."
                )
            oof_good_folds, oof_bad_folds = _stratified_probe_folds(
                probe_good.shape[0],
                probe_bad.shape[0],
                self.settings.oof_cv_folds,
                good_group_ids=good_ids,
                bad_group_ids=bad_ids,
            )
        self.oof_effective_folds = len(oof_good_folds)
        if self.settings.calibration_mode == "oof":
            if not run_oof:
                print(
                    "* OOF requires gate_scorer='linear_probe'; using in-sample scores."
                )
            elif self.oof_effective_folds < 2:
                print(
                    "* Fewer than two independent folds; using in-sample probe calibration."
                )
            else:
                print(f"* OOF calibration: {self.oof_effective_folds} folds.")
            if run_oof and not self.settings.adaptive_layer_deadzone:
                print(
                    "* Enable adaptive_layer_deadzone to apply OOF floors to deployed gates."
                )

        for layer_idx in condition_indices:
            bank = self.condition_vectors[layer_idx]
            if not bank.any():
                self.layer_separations[layer_idx] = float("-inf")
                self.layer_good_max[layer_idx] = float("-inf")
                if run_oof:
                    self.layer_oof_separations[layer_idx] = float("-inf")
                    self.layer_oof_good_max[layer_idx] = float("-inf")
                    self.layer_safe_deadzones[layer_idx] = float("-inf")
                continue
            center = self.condition_centers.get(layer_idx)
            logits_g: Tensor | None = None
            if self.settings.gate_scorer == "linear_probe":
                probe_bias = self.probe_biases.get(layer_idx, 0.0)
                logits_g = _linear_probe_logits(
                    probe_good[:, layer_idx], bank, bias=probe_bias, center=center
                )
                logits_b = _linear_probe_logits(
                    probe_bad[:, layer_idx], bank, bias=probe_bias, center=center
                )
                sim_g = torch.tanh(logits_g)
                sim_b = torch.tanh(logits_b)
            else:
                sim_g = compute_cosine_similarity(
                    probe_good[:, layer_idx], bank, center=center
                )
                sim_b = compute_cosine_similarity(
                    probe_bad[:, layer_idx], bank, center=center
                )
            self.layer_separations[layer_idx] = float(
                sim_b.quantile(0.10).item() - sim_g.quantile(0.95).item()
            )
            self.layer_good_max[layer_idx] = float(sim_g.max().item())

            if run_oof:
                if self.oof_effective_folds >= 2:
                    oof_sep, oof_gmax, safe_dz = _compute_oof_linear_probe_metrics(
                        probe_good[:, layer_idx],
                        probe_bad[:, layer_idx],
                        cv_folds=self.oof_effective_folds,
                        l2_reg=self.settings.probe_l2,
                        center_residuals=self.settings.center_residuals,
                        mad_scale=self.settings.oof_deadzone_mad_scale,
                        good_folds=oof_good_folds,
                        bad_folds=oof_bad_folds,
                    )
                else:
                    assert logits_g is not None
                    oof_sep = self.layer_separations[layer_idx]
                    oof_gmax = self.layer_good_max[layer_idx]
                    safe_dz = _safe_deadzone_from_logits(
                        logits_g, mad_scale=self.settings.oof_deadzone_mad_scale
                    )
                self.layer_oof_separations[layer_idx] = oof_sep
                self.layer_oof_good_max[layer_idx] = oof_gmax
                # The installed probe was trained on every row. Its benign
                # scores can exceed all held-out scores, including at zero MAD.
                good_max = max(oof_gmax, self.layer_good_max[layer_idx])
                self.layer_safe_deadzones[layer_idx] = min(
                    1.0 + 1e-6,
                    max(safe_dz, good_max + self.settings.adaptive_deadzone_margin),
                )

        self._ara_delegate: ARA | None = None
        self._cascaded_delegate: CascadedARA | None = None
        self.projections: list[tuple[Tensor, Tensor]] = []
        self.controller: ConditionalGateController | None = None

        if self.settings.inner_method == "ara":
            assert ara_good_io is not None and ara_bad_io is not None
            ara_cfg = ARASettings(
                **self.settings.model_dump(include=set(ARASettings.model_fields))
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
                **self.settings.model_dump(
                    include=set(CascadedARASettings.model_fields)
                )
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

    def _adaptive_deadzone(self, idx: int) -> float:
        """Use the same reachable score range for sensor selection and deployment."""
        if self.settings.calibration_mode == "oof" and idx in self.layer_safe_deadzones:
            return self.layer_safe_deadzones[idx]
        good_max = self.layer_good_max.get(idx, -math.inf)
        return min(1.0 + 1e-6, good_max + self.settings.adaptive_deadzone_margin)

    def _resolve_sensor_layer(
        self,
        active_layers: Sequence[int],
        parameters: GatedLoRAParameters | None = None,
    ) -> int | None:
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
        if self.settings.adaptive_layer_deadzone:
            usable = [idx for idx in candidates if self._adaptive_deadzone(idx) < 1.0]
            if usable:
                candidates = usable
                if self.settings.token_mode == "streaming":
                    # Streaming also requires reaching the lifted threshold.
                    margin = (
                        parameters.deadzone_margin
                        if parameters
                        else self.settings.deadzone_margin
                    )
                    reachable = [
                        idx
                        for idx in usable
                        if self._adaptive_deadzone(idx) + margin <= 1.0
                    ]
                    if reachable:
                        candidates = reachable
                    else:
                        print("* No adaptive sensor can reach the streaming threshold.")
            else:
                print("* All eligible adaptive sensors are permanently silent.")
        separations = (
            self.layer_oof_separations
            if (self.settings.calibration_mode == "oof" and self.layer_oof_separations)
            else self.layer_separations
        )
        return max(
            candidates,
            key=lambda idx: (separations.get(idx, float("-inf")), idx),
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
                sensor_layer = self._resolve_sensor_layer(
                    sorted(active_conditions), parameters
                )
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
                        lifted_dz = self._adaptive_deadzone(idx)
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
                                f"threshold to {safe_th:.3f} (deadzone={safe_dz:.3f}) above "
                                f"threshold_max={self.settings.threshold_max:.3f}."
                            )
                        layer_configs[idx] = LayerGateConfig(
                            threshold=safe_th,
                            temperature=parameters.temperature,
                            deadzone=safe_dz,
                        )
                ctrl_metadata: dict[str, Any] = {}
                if self._phase_markers is not None:
                    open_ids, close_ids = self._phase_markers
                    ctrl_metadata["phase_open_ids"] = list(open_ids)
                    ctrl_metadata["phase_close_ids"] = list(close_ids)
                # None means no tokenizer. An empty set explicitly disables
                # vocabulary-specific fallback IDs on ID-only requests.
                if self._phase_whitespace_ids is not None:
                    ctrl_metadata["phase_whitespace_ids"] = list(
                        self._phase_whitespace_ids
                    )
                controller = ConditionalGateController(
                    condition_vectors=active_conditions,
                    threshold=parameters.threshold,
                    temperature=parameters.temperature,
                    deadzone=parameters.deadzone,
                    token_mode=self.settings.token_mode,
                    ema_alpha=self.settings.ema_alpha,
                    trigger_hits=self.settings.trigger_hits,
                    release_low_hits=self.settings.release_low_hits,
                    phase_mode=self.settings.phase_mode,
                    hold_after_phase_close=self.settings.hold_after_phase_close,
                    layer_configs=layer_configs,
                    condition_centers=active_centers or None,
                    gate_mode=self.settings.gate_mode,
                    sensor_layer=sensor_layer,
                    row_scales=fitted_row_scales,
                    gate_scorer=self.settings.gate_scorer,
                    probe_biases=active_biases,
                    metadata=ctrl_metadata or None,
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


STATIC_WEIGHT_EXPORT_STRATEGIES: frozenset[ExportStrategy] = frozenset(
    {
        ExportStrategy.MERGE,
        ExportStrategy.STREAMING_MERGE,
        ExportStrategy.GGUF_LORA,
        ExportStrategy.DORA_ADAPTER,
    }
)


def find_gate_controller(modifier: Any) -> ConditionalGateController | None:
    """Find the first saveable controller, including in cyclic composites."""
    seen: set[int] = set()
    pending = [modifier]
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        controller = getattr(current, "controller", None)
        if controller is not None and callable(getattr(controller, "save", None)):
            return controller
        entries = tuple(getattr(current, "entries", ()) or ())
        pending.extend(getattr(entry, "modifier", None) for entry in reversed(entries))
    return None


def warn_static_gated_export(
    strategy: ExportStrategy, modifier: Any, printer: Callable[[str], Any] | None = None
) -> bool:
    """Warn when an export cannot carry runtime gates."""
    if strategy not in STATIC_WEIGHT_EXPORT_STRATEGIES:
        return False
    controller = find_gate_controller(modifier)
    if controller is None:
        return False
    if getattr(controller, "row_scales", None):
        extra = (
            " (row scales are refit statically into the GGUF factors)"
            if strategy == ExportStrategy.GGUF_LORA
            else " (and will omit gated fixed-magnitude row scales)"
        )
    else:
        extra = ""
    message = (
        f"Export strategy {strategy.value!r} writes static weights only and cannot preserve "
        f"GatedLoRA's runtime conditional zero-tax gating{extra}. The exported weights "
        "will behave as an always-on edit. Use 'adapter' export to save the gate_controller sidecar."
    )
    if printer is None:
        warnings.warn(message, UserWarning, stacklevel=2)
    else:
        printer(message)
    return True


__all__ = [
    "STATIC_WEIGHT_EXPORT_STRATEGIES",
    "CalibrationMode",
    "ConditionalGateController",
    "GateMode",
    "GateRun",
    "GateScorer",
    "GateStack",
    "GateSummary",
    "GatedDeltaSpec",
    "GatedLoRA",
    "GatedLoRAParameters",
    "InnerMethod",
    "LayerGateConfig",
    "Parameters",
    "RepulsionMode",
    "Settings",
    "TokenMode",
    "compute_condition_vectors",
    "compute_cosine_similarity",
    "compute_gate",
    "compute_linear_probe",
    "compute_linear_probe_score",
    "find_gate_controller",
    "warn_static_gated_export",
]
