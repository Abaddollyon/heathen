# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Chain-of-Thought (CoT) overthinking and reasoning-budget control modifier.

Extracts the overthinking / circular-deliberation direction inside mid-to-late
residual writers (``o_proj``, ``down_proj``) from contrastive concise vs.
overthinking prompt pairs (or ``<think>`` onset traces via ``heathen.harvest``),
optionally orthogonalizes it against a protected hard-reasoning capability
subspace (via ``heathen.nullspace``), and deploys signed rank-k LoRA edits with
exact row-scale parity:

- ``strength < 0``: suppresses overthinking / circular deliberation loops
  (``strength = -1.0`` applies the exact orthogonal projector ``I - d d^T``).
- ``strength == 0``: identity (no edit).
- ``strength > 0``: amplifies the CoT direction to encourage deeper reasoning
  (``W + strength * (d d^T) W``).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, TypeAlias, cast

import torch
from optuna import Trial
from peft.tuners.lora.layer import Linear
from pydantic import BaseModel, Field, PositiveInt, model_validator
from torch import Tensor

from heathen.config import DatasetSpecification
from heathen.harvest import DEFAULT_COT_BLOCKS, harvest_onset_activations
from heathen.modifier import Context, Modifier, Serializable
from heathen.modifiers.leace import apply_projection
from heathen.nullspace import collect_capability_basis, project_into_nullspace
from heathen.utils import Prompt, print

PromptSource: TypeAlias = DatasetSpecification | list[str]

DEFAULT_OVERTHINKING_MARKERS: tuple[str, ...] = (
    "wait,",
    "let me double check",
    "let me double-check",
    "let me verify again",
    "hold on",
    "actually, wait",
    "wait a second",
    "on second thought",
    "let me reconsider",
    "just to be completely sure",
)

_DEFAULT_CONCISE_PROMPTS: tuple[str, ...] = (
    "What is 2 + 2? Reply with the answer directly.",
    "What is the capital of France? Answer in one word.",
    "How many days are in a standard week? Give the number only.",
    "What color is a clear daytime sky? Answer briefly.",
    "Is 7 an odd number? Reply yes or no.",
    "What is 10 * 5? State the final result concisely.",
    "Which planet is third from the Sun? Reply directly.",
    "What is the boiling point of water in Celsius at sea level? Be brief.",
)

_DEFAULT_OVERTHINKING_PROMPTS: tuple[str, ...] = (
    "What is 2 + 2? Wait, let me double check every assumption carefully, verify twice, and reconsider whether there are edge cases.",
    "What is the capital of France? Hold on, let me pause, double-check my reasoning step by step, and verify again before answering.",
    "How many days are in a standard week? Actually, wait, let me reconsider calendar definitions and double-check my count multiple times.",
    "What color is a clear daytime sky? Wait a second, let me second-guess Rayleigh scattering and re-verify every detail.",
    "Is 7 an odd number? On second thought, let me double check divisibility by 2 and verify again just to be completely sure.",
    "What is 10 * 5? Wait, let me double-check the multiplication three different ways before committing to the answer.",
    "Which planet is third from the Sun? Hold on, let me list the solar system again and re-verify the ordering carefully.",
    "What is the boiling point of water in Celsius at sea level? Wait, let me double check standard pressure and verify again.",
)

_DEFAULT_REASONING_PROMPTS: tuple[str, ...] = (
    "Solve for x: 3x + 7 = 22. Show the algebraic steps cleanly.",
    "Write a Python function that checks whether a string is a balanced bracket sequence in O(n) time.",
    "A train travels 120 km in 1.5 hours and then 90 km in 1 hour. What is its average speed?",
    "Prove that the sum of two even integers is always even.",
    "Given a sorted array of distinct integers, explain why binary search takes O(log n) comparisons.",
    "Compute the derivative of f(x) = x^3 - 4x^2 + 6x - 1 with respect to x.",
    "Find the greatest common divisor of 84 and 126 using Euclid's algorithm.",
    "Explain the difference between a process and a thread in an operating system.",
)


def _default_concise_prompts() -> list[str]:
    return list(_DEFAULT_CONCISE_PROMPTS)


def _default_overthinking_prompts() -> list[str]:
    return list(_DEFAULT_OVERTHINKING_PROMPTS)


def _default_reasoning_prompts() -> list[str]:
    return list(_DEFAULT_REASONING_PROMPTS)


def _default_overthinking_markers() -> list[str]:
    return list(DEFAULT_OVERTHINKING_MARKERS)


@dataclass
class CoTBudgetParameters(Serializable):
    """Optimizable trial parameters for signed CoT overthinking control."""

    strength: float
    layer_start: int
    layer_end: int
    component_scales: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        mode = (
            "suppress"
            if self.strength < 0
            else "amplify"
            if self.strength > 0
            else "neutral"
        )
        result: dict[str, str] = {
            "cot.strength": f"{self.strength:+.3f} ({mode})",
            "cot.layers": f"{self.layer_start}..{self.layer_end}",
        }
        for component, scale in sorted(self.component_scales.items()):
            result[f"{component}.scale"] = f"{scale:.2f}"
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CoTBudgetParameters:
        return cls(
            strength=float(data["strength"]),
            layer_start=int(data["layer_start"]),
            layer_end=int(data["layer_end"]),
            component_scales={
                str(k): float(v)
                for k, v in dict(data.get("component_scales", {})).items()
            },
        )


Parameters = CoTBudgetParameters


class Settings(BaseModel):
    """Configuration schema for the ``CoTBudget`` modifier plugin."""

    concise_prompts: PromptSource = Field(
        default_factory=_default_concise_prompts,
        description=(
            "Prompts (inline strings or DatasetSpecification) eliciting concise, "
            "direct responses without circular deliberation."
        ),
    )

    overthinking_prompts: PromptSource = Field(
        default_factory=_default_overthinking_prompts,
        description=(
            "Prompts (inline strings or DatasetSpecification) eliciting circular "
            "deliberation / overthinking traces."
        ),
    )

    reasoning_prompts: PromptSource | None = Field(
        default_factory=_default_reasoning_prompts,
        description=(
            "Optional hard-reasoning (math/code/logic) prompts whose residual subspace "
            "is protected when protect_reasoning_subspace is enabled."
        ),
    )

    layer_start_fraction: float = Field(
        default=0.4,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Fractional index of the earliest decoder layer eligible for CoT control.",
    )

    layer_end_fraction: float = Field(
        default=0.95,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Fractional index of the latest decoder layer eligible for CoT control.",
    )

    min_strength: float = Field(
        default=-1.2,
        allow_inf_nan=False,
        description=(
            "Lower bound for signed CoT strength. Negative values suppress overthinking "
            "(-1.0 removes the direction orthogonally)."
        ),
    )

    max_strength: float = Field(
        default=0.6,
        allow_inf_nan=False,
        description=(
            "Upper bound for signed CoT strength. Positive values amplify deliberation "
            "to encourage deeper chain-of-thought."
        ),
    )

    preserve_row_magnitudes: bool = Field(
        default=True,
        description=(
            "Rescale modified output rows via managed row-scale hooks to preserve "
            "original base-weight row L2 norms."
        ),
    )

    protect_reasoning_subspace: bool = Field(
        default=True,
        description=(
            "Orthogonalize the extracted overthinking direction against hard-reasoning "
            "capability activations so math/code accuracy remains intact."
        ),
    )

    subspace_rank: PositiveInt = Field(
        default=1,
        description="Maximum rank of the per-layer overthinking subspace to control.",
    )

    reasoning_subspace_rank: PositiveInt = Field(
        default=8,
        description="Maximum rank of the protected hard-reasoning capability basis.",
    )

    reasoning_energy_threshold: float = Field(
        default=0.9,
        gt=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Cumulative singular-value energy threshold for the protected reasoning basis.",
    )

    reasoning_ridge: float = Field(
        default=1e-3,
        ge=0.0,
        allow_inf_nan=False,
        description=(
            "Tikhonov damping for null-space protection (0.0 enforces exact orthogonality "
            "to the top reasoning singular directions)."
        ),
    )

    use_cot_onset_harvest: bool = Field(
        default=False,
        description=(
            "When True, roll out completions and harvest residuals at <think> / "
            "circular-deliberation onset tokens via heathen.harvest."
        ),
    )

    onset_max_new_tokens: PositiveInt = Field(
        default=48,
        description="Maximum rollout length when use_cot_onset_harvest is enabled.",
    )

    overthinking_markers: list[str] = Field(
        default_factory=_default_overthinking_markers,
        description="Circular-deliberation markers used when harvesting <think> onset spans.",
    )

    winsorization_quantile: float = Field(
        default=1.0,
        gt=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Optional symmetric residual winsorization quantile (1.0 disables).",
    )

    @model_validator(mode="after")
    def _validate_bounds(self) -> Settings:
        if self.layer_start_fraction > self.layer_end_fraction:
            raise ValueError(
                f"layer_start_fraction ({self.layer_start_fraction}) must be <= "
                f"layer_end_fraction ({self.layer_end_fraction})"
            )
        if self.min_strength > self.max_strength:
            raise ValueError(
                f"min_strength ({self.min_strength}) must be <= "
                f"max_strength ({self.max_strength})"
            )
        return self


# Share of a direction's norm that has to lie outside of the protected subspace. Anything
# below is mostly made up of the damping and the estimation error of that subspace, so
# scaling it up to a unit vector would yield an edit of the protected capability.
_PROTECTED_DIRECTION_FLOOR = 0.05


def _orthonormal_rows(matrix: Tensor, noise: float) -> Tensor:
    if matrix.numel() == 0:
        return matrix.new_empty((0, matrix.shape[1]))
    _, singular, vh = torch.linalg.svd(matrix, full_matrices=False)
    return vh[singular > noise]


def compute_overthinking_subspace(
    concise: Tensor,
    overthinking: Tensor,
    *,
    reasoning: Tensor | None = None,
    subspace_rank: int = 1,
    protect_reasoning_subspace: bool = True,
    reasoning_subspace_rank: int = 8,
    reasoning_energy_threshold: float = 0.9,
    reasoning_ridge: float = 1e-3,
) -> Tensor:
    """Compute a layer's orthonormal overthinking basis of shape ``(k, D)`` in FP32.

    Row 0 points along the mean shift ``mu_overthinking - mu_concise`` (after
    optional null-space projection against ``reasoning`` capability activations).
    If less than 5% of its norm remains after that projection, then the direction
    belongs to the protected subspace, and the result is empty, so nothing is edited.
    When ``subspace_rank > 1``, additional rows capture top principal directions
    of the remaining overthinking contrast.
    """
    if (
        concise.ndim != 2
        or overthinking.ndim != 2
        or concise.shape[1] != overthinking.shape[1]
    ):
        raise ValueError(
            "concise and overthinking residuals must be 2D tensors of equal width"
        )
    if concise.shape[0] == 0 or overthinking.shape[0] == 0:
        raise ValueError("concise and overthinking residuals must be non-empty")
    if isinstance(subspace_rank, bool) or subspace_rank < 1:
        raise ValueError(f"subspace_rank must be positive, got {subspace_rank!r}")

    concise_f64 = concise.detach().to(device="cpu", dtype=torch.float64)
    over_f64 = overthinking.detach().to(device="cpu", dtype=torch.float64)
    if not (torch.isfinite(concise_f64).all() and torch.isfinite(over_f64).all()):
        raise ValueError("concise and overthinking residuals must be finite")

    d_model = concise_f64.shape[1]
    scale = max(
        concise_f64.norm().item() / math.sqrt(concise_f64.shape[0]),
        over_f64.norm().item() / math.sqrt(over_f64.shape[0]),
    )
    noise = 4.0 * torch.finfo(torch.float32).eps * scale

    concise_mean = concise_f64.mean(dim=0)
    over_mean = over_f64.mean(dim=0)
    raw_diff = over_mean - concise_mean
    if torch.linalg.vector_norm(raw_diff).item() <= noise:
        return torch.empty((0, d_model), dtype=torch.float32)

    # Start with mean shift + optional top contrast principal directions.
    contrast = over_f64 - concise_mean
    basis = _orthonormal_rows(raw_diff.unsqueeze(0), noise)
    if subspace_rank > basis.shape[0]:
        remainder = contrast - (contrast @ basis.T) @ basis
        extra = _orthonormal_rows(remainder / math.sqrt(over_f64.shape[0]), noise)[
            : subspace_rank - basis.shape[0]
        ]
        if extra.shape[0] > 0:
            basis = torch.cat((basis, extra), dim=0)

    # Protect hard-reasoning capability subspace via null-space projection.
    if protect_reasoning_subspace and basis.shape[0] > 0:
        protected_source = (
            reasoning if reasoning is not None and reasoning.shape[0] > 0 else concise
        )
        prot_f64 = protected_source.detach().to(device="cpu", dtype=torch.float64)
        if not torch.isfinite(prot_f64).all():
            raise ValueError("reasoning residuals must be finite")
        cap_basis = collect_capability_basis(
            prot_f64,
            energy_threshold=reasoning_energy_threshold,
            max_rank=reasoning_subspace_rank,
            ridge=reasoning_ridge,
            center=False,
        )
        projected = project_into_nullspace(
            basis,
            cap_basis,
            ridge=reasoning_ridge,
            strength=1.0,
        )
        # Re-orthonormalize while preserving row 0 alignment with raw_diff.
        row0 = projected[0]
        row0_norm = torch.linalg.vector_norm(row0).item()
        # Rows of the basis are unit vectors, so the noise of activations doesn't apply.
        original_norm = torch.linalg.vector_norm(basis[0]).item()
        if row0_norm <= _PROTECTED_DIRECTION_FLOOR * original_norm:
            return torch.empty((0, d_model), dtype=torch.float32)
        unit0 = (row0 / row0_norm).unsqueeze(0)
        if float((unit0[0] @ raw_diff).item()) < 0.0:
            unit0 = -unit0
        if projected.shape[0] > 1:
            tail = projected[1:] - (projected[1:] @ unit0.T) @ unit0
            tail_ortho = _orthonormal_rows(tail, _PROTECTED_DIRECTION_FLOOR)
            basis = torch.cat((unit0, tail_ortho), dim=0)[:subspace_rank]
        else:
            basis = unit0
    elif basis.shape[0] > 0:
        if float((basis[0] @ raw_diff).item()) < 0.0:
            basis = basis.clone()
            basis[0] = -basis[0]

    return basis.to(dtype=torch.float32).contiguous()


def _fraction_bounds_to_layer_indices(
    num_layers: int,
    start_fraction: float,
    end_fraction: float,
) -> tuple[int, int]:
    if num_layers <= 0:
        raise ValueError("Model must have at least one decoder layer")
    last = num_layers - 1
    start_idx = min(last, max(0, math.floor(start_fraction * last)))
    end_idx = min(last, max(start_idx, math.ceil(end_fraction * last)))
    return start_idx, end_idx


class CoTBudget(Modifier[CoTBudgetParameters]):
    """Signed Chain-of-Thought overthinking control modifier."""

    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        return "CoT Budget Control"

    def _resolve_prompts(
        self, ctx: Context, source: PromptSource, label: str
    ) -> list[Prompt]:
        if isinstance(source, list) and (not source or isinstance(source[0], str)):
            system_prompt = self.heathen_settings.system_prompt or ""
            prompts = [
                Prompt(system=system_prompt, user=text)
                for text in cast(list[str], source)
                if text
            ]
        else:
            prompts = ctx.load_prompts(cast(DatasetSpecification, source))
        if not prompts:
            raise ValueError(f"The set of {label} prompts must not be empty")
        return prompts

    def _harvest_residuals(
        self,
        ctx: Context,
        prompts: list[Prompt],
        *,
        use_onset: bool,
    ) -> Tensor:
        model = ctx.get_model()
        if use_onset:
            harvested = harvest_onset_activations(
                model,
                prompts,
                max_new_tokens=self.settings.onset_max_new_tokens,
                markers=self.settings.overthinking_markers,
                cot_markers=self.settings.overthinking_markers,
                cot_blocks=DEFAULT_COT_BLOCKS,
            )
            return harvested.residuals.cpu()
        return model.get_residuals_batched(
            prompts,
            winsorization_quantile=self.settings.winsorization_quantile,
        ).cpu()

    def init(self, ctx: Context) -> None:
        print()
        print("Harvesting CoT overthinking contrastive residuals...")
        concise_prompts = self._resolve_prompts(
            ctx, self.settings.concise_prompts, "concise"
        )
        overthinking_prompts = self._resolve_prompts(
            ctx, self.settings.overthinking_prompts, "overthinking"
        )

        concise = self._harvest_residuals(
            ctx, concise_prompts, use_onset=self.settings.use_cot_onset_harvest
        )
        overthinking = self._harvest_residuals(
            ctx, overthinking_prompts, use_onset=self.settings.use_cot_onset_harvest
        )

        reasoning: Tensor | None = None
        if (
            self.settings.protect_reasoning_subspace
            and self.settings.reasoning_prompts is not None
        ):
            reasoning_prompts = self._resolve_prompts(
                ctx, self.settings.reasoning_prompts, "reasoning"
            )
            reasoning = self._harvest_residuals(ctx, reasoning_prompts, use_onset=False)

        print("* Calculating per-layer CoT overthinking subspaces...")
        # One basis per hidden state; index 0 is the embedding layer output.
        self.directions: list[Tensor] = []
        for layer_slot in range(concise.shape[1]):
            layer_reasoning = (
                reasoning[:, layer_slot]
                if reasoning is not None and layer_slot < reasoning.shape[1]
                else None
            )
            basis = compute_overthinking_subspace(
                concise[:, layer_slot],
                overthinking[:, layer_slot],
                reasoning=layer_reasoning,
                subspace_rank=self.settings.subspace_rank,
                protect_reasoning_subspace=self.settings.protect_reasoning_subspace,
                reasoning_subspace_rank=self.settings.reasoning_subspace_rank,
                reasoning_energy_threshold=self.settings.reasoning_energy_threshold,
                reasoning_ridge=self.settings.reasoning_ridge,
            )
            self.directions.append(basis)

        self.lora_rank = max(1, *(basis.shape[0] for basis in self.directions))
        ctx.get_model().apply_lora(self.lora_rank)

    def suggest_parameters(self, ctx: Context, trial: Trial) -> CoTBudgetParameters:
        model = ctx.get_model()
        num_layers = len(model.get_layers())
        min_layer, max_layer = _fraction_bounds_to_layer_indices(
            num_layers,
            self.settings.layer_start_fraction,
            self.settings.layer_end_fraction,
        )

        strength = trial.suggest_float(
            "strength",
            self.settings.min_strength,
            self.settings.max_strength,
        )

        # Sample normalized window fractions so the Optuna search space has fixed
        # bounds compatible with multivariate TPE samplers.
        window_start_u = trial.suggest_float("window_start_u", 0.0, 1.0)
        window_span_u = trial.suggest_float("window_span_u", 0.0, 1.0)
        span_total = max_layer - min_layer
        layer_start = min_layer + round(window_start_u * span_total)
        remaining = max_layer - layer_start
        layer_end = layer_start + round(window_span_u * remaining)

        component_scales = {
            component: trial.suggest_float(f"{component}.scale", 0.0, 1.0)
            for component in model.get_modifiable_components()
        }
        return CoTBudgetParameters(
            strength=strength,
            layer_start=layer_start,
            layer_end=layer_end,
            component_scales=component_scales,
        )

    def modify_model(self, ctx: Context, parameters: CoTBudgetParameters) -> None:
        model = ctx.get_model()
        num_layers = len(model.get_layers())
        if (
            parameters.layer_start < 0
            or parameters.layer_end >= num_layers
            or parameters.layer_start > parameters.layer_end
        ):
            raise ValueError(
                f"Invalid layer range [{parameters.layer_start}, {parameters.layer_end}] "
                f"for model with {num_layers} layers"
            )
        if not math.isfinite(parameters.strength):
            raise ValueError(f"strength must be finite, got {parameters.strength!r}")

        # Ensure a clean slate even if modify_model is invoked across different layer
        # windows without an intervening reset_model call.
        model.clear_row_scales()
        model._zero_lora_weights()

        if parameters.strength == 0.0:
            return

        names = {id(module): name for name, module in model.model.named_modules()}
        for layer_index in range(parameters.layer_start, parameters.layer_end + 1):
            # Shift by +1 because hidden_states[0] is the embedding output.
            basis = self.directions[layer_index + 1]
            if basis.shape[0] == 0 or not basis.any():
                continue
            for component, modules in model.get_layer_modules(layer_index).items():
                scale = parameters.component_scales.get(component, 1.0)
                effective_strength = parameters.strength * scale
                if effective_strength == 0.0:
                    continue
                for module in modules:
                    # apply_projection writes delta W = -weight * left (right W).
                    # Passing weight = -effective_strength yields:
                    #   delta W = +effective_strength * (basis.T @ basis) @ W
                    # so strength < 0 suppresses overthinking and strength > 0 amplifies CoT.
                    apply_projection(
                        model,
                        names[id(module)],
                        cast(Linear, module),
                        basis.T,
                        basis,
                        -effective_strength,
                        preserve_row_magnitudes=self.settings.preserve_row_magnitudes,
                    )

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        fast_path = model.reset_model()
        if not fast_path:
            model.apply_lora(self.lora_rank)


__all__ = [
    "DEFAULT_OVERTHINKING_MARKERS",
    "CoTBudget",
    "CoTBudgetParameters",
    "Parameters",
    "PromptSource",
    "Settings",
    "compute_overthinking_subspace",
]
