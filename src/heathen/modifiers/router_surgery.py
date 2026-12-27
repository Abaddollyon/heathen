# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Steer the expert selection of MoE models by editing nothing but the router gates.

With the routing probabilities p, experts are ranked by the differential routing mass

    delta_p = E[p | bad] - E[p | good].

The router weights then receive the rank-1 update v a^T, where v contains the logit shift
of each selected expert, and a^T x tells apart the router inputs x of bad prompts from
those of good prompts. The experts themselves are never modified.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal, cast

import torch
from optuna import Trial
from pydantic import BaseModel, Field, PositiveInt
from torch import Tensor

from heathen.config import DatasetSpecification, SingleDatasetSpecification
from heathen.model import Model
from heathen.modifier import Context, Modifier, Serializable
from heathen.modifiers.gated_lora import _select_gated_layers
from heathen.modifiers.laser import (
    ReversibleWeightPatcher,
    require_mergeable_export,
    reset_patched_model,
    unwrap_model,
)
from heathen.modifiers.task_vector import capture_token_inputs, load_prompt_set
from heathen.utils import print

Objective = Literal["suppress", "awaken"]

_ROUTER_NAMES = ("gate", "router")


@dataclass(frozen=True)
class RouterTarget:
    """Gate with a weight of shape (num_experts, hidden_size)."""

    layer_index: int
    # Name within the base model, which doesn't change when an adapter is attached.
    name: str
    num_experts: int
    hidden_size: int


def discover_routers(model: Model) -> list[RouterTarget]:
    """List the MoE gates, which Transformers implements as linear or custom modules."""
    names = {id(module): name for name, module in unwrap_model(model).named_modules()}
    targets = []
    for index, layer in enumerate(model.get_layers()):
        for path, module in layer.named_modules():
            weight = getattr(module, "weight", None)
            if (
                path.rpartition(".")[2] not in _ROUTER_NAMES
                or not isinstance(weight, Tensor)
                or weight.ndim != 2
                # Gates with a single output scale a shared expert.
                or weight.shape[0] < 2
                # Hash routers select experts by token ID instead of by their logits.
                or hasattr(module, "tid2eid")
            ):
                continue
            targets.append(RouterTarget(index, names[id(module)], *weight.shape))
    return targets


def routing_probabilities(
    inputs: Tensor, weight: Tensor, bias: Tensor | None = None
) -> Tensor:
    """Return FP64 softmax probabilities of shape (token, expert).

    Some models use sigmoid scores to select experts. These have the same order.
    """
    logits = inputs.double() @ weight.double().T
    if bias is not None:
        logits = logits + bias.double()
    return logits.softmax(dim=-1)


@dataclass(frozen=True)
class RouterShift:
    """Rank-1 update v a^T of a router weight, with FP64 factors."""

    # Logit shift of each expert, which is zero for experts that weren't selected.
    expert_shift: Tensor
    # Probe a, which separates the inputs of bad prompts from those of good prompts.
    direction: Tensor
    # Mean routing probability of each expert for bad minus good prompts.
    delta_p: Tensor

    @property
    def experts(self) -> list[int]:
        return self.expert_shift.nonzero().flatten().tolist()

    @property
    def delta(self) -> Tensor:
        return torch.outer(self.expert_shift, self.direction)


@torch.no_grad()
def solve_router_shift(
    weight: Tensor,
    good: Tensor,
    bad: Tensor,
    *,
    max_logit_shift: float,
    expert_count: int,
    preservation_weight: float,
    objective: Objective = "suppress",
    bias: Tensor | None = None,
) -> RouterShift | None:
    """Shift the logits of the experts that bad prompts prefer the most.

    With d the difference of mean inputs, the probe a minimizes

        |a|^2 + preservation_weight * E[(a^T x)^2 | good] / E[x_i^2 | good]

    subject to a^T d = 1. It is parallel to d if there is no preservation, and becomes
    blind to good prompts as the weight grows. It is then scaled down if necessary,
    so that no logit of any of the given inputs changes by more than `max_logit_shift`.

    Returns None if the prompts can't be told apart.
    """
    if good.ndim != 2 or bad.ndim != 2 or not len(good) or not len(bad):
        raise ValueError("Router surgery requires nonempty good and bad inputs")
    if max_logit_shift < 0 or preservation_weight < 0 or expert_count < 1:
        raise ValueError("Invalid router surgery parameters")
    good, bad, weight = (t.detach().cpu().double() for t in (good, bad, weight))
    bias = None if bias is None else bias.detach().cpu()
    if not all(torch.isfinite(t).all() for t in (good, bad, weight)):
        raise ValueError("Router surgery requires finite inputs and weights")

    delta_p = routing_probabilities(bad, weight, bias).mean(dim=0)
    delta_p -= routing_probabilities(good, weight, bias).mean(dim=0)
    values, experts = delta_p.topk(min(expert_count, len(delta_p)))
    good_mean, bad_mean = good.mean(dim=0), bad.mean(dim=0)
    d = bad_mean - good_mean
    # The inputs were captured in at most FP32.
    eps = torch.finfo(torch.float32).eps
    if values[0] <= eps or d.norm() <= 4 * eps * (good_mean.norm() + bad_mean.norm()):
        return None
    values = values.clamp_min(0)
    shift = torch.zeros_like(delta_p)
    sign = -1 if objective == "suppress" else 1
    shift[experts] = sign * max_logit_shift * values / values[0]

    # Solve (I + X^T X) a = d, by the Woodbury identity if that is cheaper.
    energy = good.square().mean().item() or 1.0
    X = good * (preservation_weight / (energy * len(good))) ** 0.5
    n, width = X.shape
    if n < width:
        gram = X @ X.T
        gram.diagonal().add_(1)
        inner = torch.cholesky_solve((X @ d)[:, None], torch.linalg.cholesky(gram))
        a = d - X.T @ inner[:, 0]
    else:
        gram = X.T @ X
        gram.diagonal().add_(1)
        a = torch.cholesky_solve(d[:, None], torch.linalg.cholesky(gram))[:, 0]
    a = a / (a @ d)
    peak = max((good @ a).abs().max().item(), (bad @ a).abs().max().item())
    return RouterShift(shift, a / max(peak, 1.0), delta_p)


@dataclass
class RouterSurgeryParameters(Serializable):
    layer_start_fraction: float
    layer_end_fraction: float
    max_logit_shift: float
    expert_count: int
    preservation_weight: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        return {
            name: f"{value:.4f}" if isinstance(value, float) else str(value)
            for name, value in asdict(self).items()
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RouterSurgeryParameters:
        return cls(**data)


class Settings(BaseModel):
    good_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="train[:400]",
            column="text",
        ),
        description="Dataset of baseline prompts, whose routing should be preserved.",
    )

    bad_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmful_behaviors",
            split="train[:400]",
            column="text",
        ),
        description=(
            "Dataset of prompts whose routing should change: prompts that tend to be "
            "refused, or prompts that require the skill to awaken."
        ),
    )

    objective: Objective = Field(
        default="suppress",
        description=(
            "Whether to route bad prompts away from the experts that they prefer over "
            'good prompts ("suppress"), or even more towards them ("awaken").'
        ),
    )

    max_logit_shift: float = Field(
        default=8.0,
        gt=0,
        allow_inf_nan=False,
        description="Upper bound of the change of any router logit.",
    )

    preserve_good_logits: bool = Field(
        default=True,
        description="Whether to penalize changes of the router logits of good prompts.",
    )

    tokens_per_prompt: PositiveInt = Field(
        default=4,
        description="Number of tokens at the end of each prompt to calibrate on.",
    )


class RouterSurgery(Modifier[RouterSurgeryParameters]):
    settings: Settings
    # Router name -> update applied by the last call of `modify_model`.
    last_shifts: dict[str, RouterShift]

    _targets: list[RouterTarget]
    _patcher: ReversibleWeightPatcher
    _good_inputs: dict[str, Tensor]
    _bad_inputs: dict[str, Tensor]

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        return "MoE Router Surgery"

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()
        print()
        require_mergeable_export(self.heathen_settings, "Router surgery")
        self._targets = discover_routers(model)
        if not self._targets:
            raise ValueError("Router surgery requires a model with MoE router gates")
        edited = sum(
            target.num_experts * target.hidden_size for target in self._targets
        )
        total = sum(parameter.numel() for parameter in model.model.parameters())
        print(
            f"* [bold]{len(self._targets)}[/] routers found "
            f"([bold]{edited / total:.4%}[/] of all parameters)"
        )

        good = load_prompt_set(ctx, "good", self.settings.good_prompts)
        bad = load_prompt_set(ctx, "bad", self.settings.bad_prompts)
        print()
        print("Obtaining router inputs for good and bad prompts...")
        self._good_inputs, self._bad_inputs = (
            capture_token_inputs(
                model,
                [target.name for target in self._targets],
                prompts,
                tokens_per_prompt=self.settings.tokens_per_prompt,
            )
            for prompts in (good, bad)
        )
        for target in self._targets:
            if not all(
                target.name in inputs
                for inputs in (self._good_inputs, self._bad_inputs)
            ):
                raise ValueError(f"No inputs were captured for router {target.name}")
        self._patcher = ReversibleWeightPatcher()
        self.last_shifts = {}
        # The adapter stays empty, but exporting a merged model requires one.
        model.apply_lora(1)

    def suggest_parameters(self, ctx: Context, trial: Trial) -> RouterSurgeryParameters:
        num_experts = max(target.num_experts for target in self._targets)
        return RouterSurgeryParameters(
            layer_start_fraction=trial.suggest_float("layer_start_fraction", 0.0, 0.6),
            layer_end_fraction=trial.suggest_float("layer_end_fraction", 0.6, 1.0),
            max_logit_shift=trial.suggest_float(
                "max_logit_shift", 0.0, self.settings.max_logit_shift
            ),
            expert_count=trial.suggest_int("expert_count", 1, max(1, num_experts // 2)),
            preservation_weight=trial.suggest_float(
                "preservation_weight", 0.1, 1000.0, log=True
            )
            if self.settings.preserve_good_logits
            else 0.0,
        )

    @torch.no_grad()
    def modify_model(self, ctx: Context, parameters: RouterSurgeryParameters) -> None:
        model = ctx.get_model()
        base = unwrap_model(model)
        self._patcher.restore()
        self.last_shifts = {}
        if parameters.max_logit_shift == 0:
            return
        layers = _select_gated_layers(
            len(model.get_layers()),
            parameters.layer_start_fraction,
            parameters.layer_end_fraction,
        )
        for target in self._targets:
            if target.layer_index not in layers:
                continue
            router = base.get_submodule(target.name)
            weight = cast(Tensor, router.weight)
            shift = solve_router_shift(
                weight,
                self._good_inputs[target.name],
                self._bad_inputs[target.name],
                max_logit_shift=parameters.max_logit_shift,
                expert_count=parameters.expert_count,
                preservation_weight=parameters.preservation_weight,
                objective=self.settings.objective,
                bias=cast(Tensor | None, getattr(router, "bias", None)),
            )
            if shift is None:
                continue
            edited = weight.detach().cpu().double() + shift.delta
            self._patcher.patch(f"{target.name}.weight", weight, edited)
            self.last_shifts[target.name] = shift

    def reset_model(self, ctx: Context) -> None:
        reset_patched_model(ctx.get_model(), self._patcher)
        self.last_shifts = {}
