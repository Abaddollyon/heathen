# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Steer the expert selection of MoE models by editing nothing but the router gates.

With the routing weights p that a router assigns to its experts, which are zero for those
that it doesn't select, experts are ranked by the differential routing mass

    delta_p = E[p | bad] - E[p | good].

Both the weights and the effects of an edit are taken from the output of the router itself,
because models differ in how they score and select experts.

The router weights then receive the rank-1 update v a^T, where v contains the logit shift
of each selected expert, and a^T x tells apart the router inputs x of bad prompts from
those of good prompts. The experts themselves are never modified.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal, cast

import torch
from optuna import Trial
from pydantic import BaseModel, Field, PositiveInt
from torch import Tensor, nn

from heathen.config import DatasetSpecification, SingleDatasetSpecification
from heathen.model import Model
from heathen.modifier import Context, Modifier, Serializable
from heathen.modifiers.gated_lora import _select_gated_layers
from heathen.modifiers.laser import (
    ReversibleWeightPatcher,
    check_patchable,
    require_mergeable_export,
    reset_patched_model,
    unwrap_model,
)
from heathen.modifiers.task_vector import capture_token_inputs, load_prompt_set
from heathen.utils import Prompt, print

Objective = Literal["suppress", "awaken"]

_ROUTER_NAMES = ("gate", "router")
_MAX_REALIZATION_ATTEMPTS = 12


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

    Routers that select experts differently report their actual weights, see `read_routing`.
    """
    logits = inputs.double() @ weight.double().T
    if bias is not None:
        logits = logits + bias.double()
    return logits.softmax(dim=-1)


@dataclass(frozen=True)
class Routing:
    """Routing decisions for some tokens, as FP64 matrices of shape (token, expert)."""

    logits: Tensor
    # Weight of each expert in the output, which is zero if it isn't selected.
    mass: Tensor
    # Indices of the selected experts of each token, if the router selects them itself.
    selected: Tensor | None = None


@torch.no_grad()
def read_routing(
    output: Any,
    inputs: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    mask: Tensor | None = None,
) -> Routing:
    """Interpret the output of a router for the given flattened inputs.

    Routers return their logits, the selected experts and the weights of these in varying
    order. Some return a weight for every expert instead, or nothing but the logits, for
    which the usual softmax is assumed. If given, the mask selects tokens of the output,
    while the inputs contain only those.
    """
    inputs, weight = inputs.detach().cpu().double(), weight.detach().cpu().double()
    linear = inputs @ weight.T
    if bias is not None:
        linear = linear + bias.detach().cpu().double()
    num_experts = len(weight)

    rows = []
    for tensor in output if isinstance(output, (tuple, list)) else (output,):
        if isinstance(tensor, Tensor) and tensor.ndim and tensor.numel():
            flat = tensor.detach().reshape(-1, tensor.shape[-1])
            if len(flat) == (len(inputs) if mask is None else mask.numel()):
                flat = flat if mask is None else flat[mask.to(flat.device)]
                rows.append(flat.cpu())
    selected = next(
        (
            t.long()
            for t in rows
            if not t.is_floating_point()
            and t.dtype != torch.bool
            and t.shape[1] <= num_experts
        ),
        None,
    )
    floats = [t.double() for t in rows if t.is_floating_point()]

    # Everything that isn't close to the logits is a score that was derived from them.
    logits, error = linear, 0.05 * max(linear.abs().max().item(), 1.0)
    for t in floats:
        if t.shape == linear.shape and (t - linear).abs().max().item() < error:
            logits, error = t, (t - linear).abs().max().item()
    scores = [t for t in floats if t is not logits]

    if selected is not None:
        # Without weights, all selected experts count equally.
        weights = next(
            (t for t in scores if t.shape == selected.shape),
            torch.ones(selected.shape, dtype=torch.float64),
        )
        mass = torch.zeros_like(linear).scatter_add(1, selected, weights)
    else:
        mass = next((t for t in scores if t.shape == linear.shape), None)
        if mass is None:
            mass = logits.softmax(dim=-1)
    return Routing(logits, mass, selected)


@dataclass(frozen=True)
class RouterCall:
    """Arguments of a router in the live model, to run it again with other inputs."""

    args: tuple[Any, ...]
    kwargs: dict[str, Any]

    @torch.no_grad()
    def replay(self, router: nn.Module, inputs: Tensor, weight: Tensor) -> Routing:
        """Return what the router does for flattened inputs if it has the given weight."""
        args, kwargs = self.args, dict(self.kwargs)
        name = None if args else next(iter(kwargs))
        original = args[0] if name is None else kwargs[name]
        hidden = inputs.to(original.device, original.dtype, copy=True)
        hidden = hidden.reshape(*(1,) * (original.ndim - 2), *hidden.shape)
        if name is None:
            args = (hidden, *args[1:])
        else:
            kwargs[name] = hidden
        output = torch.func.functional_call(router, {"weight": weight}, args, kwargs)
        bias = cast(Tensor | None, getattr(router, "bias", None))
        return read_routing(output, inputs, weight, bias)


def capture_routing(
    model: Model,
    names: Sequence[str],
    prompts: list[Prompt],
    *,
    tokens_per_prompt: int,
) -> tuple[dict[str, Tensor], dict[str, Routing], dict[str, RouterCall]]:
    """Return inputs, actual routing decisions, and a call of each router.

    The rows of the results are the last tokens of each prompt, without padding.
    """
    base = unwrap_model(model)
    routings: dict[str, list[Routing]] = {}
    calls: dict[str, RouterCall] = {}

    def on_call(
        name: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
        mask: Tensor,
    ) -> None:
        router = base.get_submodule(name)
        inputs = args[0] if args else next(iter(kwargs.values()))
        flat = inputs.detach().reshape(-1, inputs.shape[-1])[mask.to(inputs.device)]
        weight = cast(Tensor, router.weight)
        bias = cast(Tensor | None, getattr(router, "bias", None))
        routings.setdefault(name, []).append(
            read_routing(output, flat, weight, bias, mask)
        )
        calls[name] = RouterCall(args, kwargs)

    inputs = capture_token_inputs(
        model, names, prompts, tokens_per_prompt=tokens_per_prompt, on_call=on_call
    )
    merged = {}
    for name, parts in routings.items():
        selected = [part.selected for part in parts if part.selected is not None]
        merged[name] = Routing(
            torch.cat([part.logits for part in parts]),
            torch.cat([part.mass for part in parts]),
            torch.cat(selected) if selected else None,
        )
    return inputs, merged, calls


@dataclass(frozen=True)
class RouterShift:
    """Rank-1 update v a^T of a router weight, with FP64 factors."""

    # Logit shift of each expert, which is zero for experts that weren't selected.
    expert_shift: Tensor
    # Probe a, which separates the inputs of bad prompts from those of good prompts.
    direction: Tensor
    # Mean routing weight of each expert for bad minus good prompts.
    delta_p: Tensor
    # Largest change of any logit of the calibration inputs, once the edited weight was
    # rounded, and the resulting change of the weight that bad prompts give the experts.
    realized_logit_shift: float | None = None
    realized_mass_change: float | None = None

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
    good_mass: Tensor | None = None,
    bad_mass: Tensor | None = None,
) -> RouterShift | None:
    """Shift the logits of the experts that bad prompts prefer the most.

    With d the difference of mean inputs, the probe a minimizes

        |a|^2 + preservation_weight * E[(a^T x)^2 | good] / E[x_i^2 | good]

    subject to a^T d = 1. It is parallel to d if there is no preservation, and becomes
    blind to good prompts as the weight grows. It is then scaled down if necessary,
    so that no logit of any of the given inputs changes by more than `max_logit_shift`.

    Experts are ranked by the given routing weights of each input. By default, these are
    the softmax probabilities, which not all routers use.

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

    good_mass, bad_mass = (
        routing_probabilities(x, weight, bias) if mass is None else mass.cpu().double()
        for x, mass in ((good, good_mass), (bad, bad_mass))
    )
    for x, mass in ((good, good_mass), (bad, bad_mass)):
        if mass.shape != (len(x), len(weight)) or not torch.isfinite(mass).all():
            raise ValueError("Router surgery requires a finite weight for each expert")
    delta_p = bad_mass.mean(dim=0) - good_mass.mean(dim=0)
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


@torch.no_grad()
def realize_router_shift(
    router: nn.Module,
    call: RouterCall,
    shift: RouterShift,
    good: Tensor,
    bad: Tensor,
    *,
    max_logit_shift: float,
    objective: Objective,
) -> tuple[RouterShift, Tensor] | None:
    """Return the shift and the edited weight in its own dtype, if the router obeys it.

    The router is run with the edited weight, which isn't assigned to it. The shift is
    scaled down until no logit changes by more than `max_logit_shift`, and until bad
    prompts give the shifted experts less weight ("suppress") or more ("awaken").

    Returns None if no scale achieves that. For example, a probe that separates the prompts
    can still be negative for both, so that bad prompts are shifted in the wrong direction.
    """
    weight = cast(Tensor, router.weight)
    W = weight.detach().cpu().double()
    x_good, x_bad = good.detach().cpu().double(), bad.detach().cpu().double()
    emphasis = shift.expert_shift.abs() / shift.expert_shift.abs().sum()
    sign = -1 if objective == "suppress" else 1

    def progress(change: Tensor) -> float:
        """Average over bad prompts, and over experts by how much each is shifted."""
        return sign * (change.mean(dim=0) @ emphasis).item()

    if progress(x_bad @ shift.delta.T) <= 0:
        return None
    before = [call.replay(router, x, weight) for x in (good, bad)]
    scale = 1.0
    for _ in range(_MAX_REALIZATION_ATTEMPTS):
        edited = (W + scale * shift.delta).to(weight.device, weight.dtype)
        change = edited.cpu().double() - W
        if not (torch.isfinite(change).all() and change.any()):
            return None
        after = [call.replay(router, x, edited) for x in (good, bad)]
        # The router rounds its logits too, which can increase their change.
        peak = max(
            *((x @ change.T).abs().max().item() for x in (x_good, x_bad)),
            *(
                (new.logits - old.logits).abs().max().item()
                for new, old in zip(after, before, strict=True)
            ),
        )
        if peak > max_logit_shift:
            scale *= 0.999 * max_logit_shift / peak
            continue
        moved = progress(after[1].mass - before[1].mass)
        # Small changes of the logits may leave the weights as they are.
        if progress(x_bad @ change.T) > 0 and moved >= -torch.finfo(torch.float32).eps:
            realized = replace(
                shift,
                expert_shift=scale * shift.expert_shift,
                realized_logit_shift=peak,
                realized_mass_change=sign * moved,
            )
            return realized, edited
        scale /= 2
    return None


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
    # Selected routers that the last call left alone, because no shift had the intended
    # effect on them.
    last_rejected: list[str]

    _targets: list[RouterTarget]
    _patcher: ReversibleWeightPatcher
    _good_inputs: dict[str, Tensor]
    _bad_inputs: dict[str, Tensor]
    _good_routing: Mapping[str, Routing]
    _bad_routing: Mapping[str, Routing]
    _calls: dict[str, RouterCall]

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
        print("Obtaining routing decisions for good and bad prompts...")
        (
            (self._good_inputs, self._good_routing, _),
            (self._bad_inputs, self._bad_routing, self._calls),
        ) = (
            capture_routing(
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
                for inputs in (self._good_routing, self._bad_routing)
            ):
                raise ValueError(f"No inputs were captured for router {target.name}")
        self._patcher = ReversibleWeightPatcher()
        self.last_shifts = {}
        self.last_rejected = []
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
        self.last_rejected = []
        if parameters.max_logit_shift == 0:
            return
        layers = _select_gated_layers(
            len(model.get_layers()),
            parameters.layer_start_fraction,
            parameters.layer_end_fraction,
        )
        weights = {
            target.name: cast(Tensor, base.get_submodule(target.name).weight)
            for target in self._targets
        }
        selected = [t.name for t in self._targets if t.layer_index in layers]
        check_patchable({name: weights[name] for name in selected}, weights)

        shifts = {}
        rejected = []
        with self._patcher.transaction():
            for name in selected:
                router = base.get_submodule(name)
                good, bad = self._good_inputs[name], self._bad_inputs[name]
                shift = solve_router_shift(
                    weights[name],
                    good,
                    bad,
                    max_logit_shift=parameters.max_logit_shift,
                    expert_count=parameters.expert_count,
                    preservation_weight=parameters.preservation_weight,
                    objective=self.settings.objective,
                    good_mass=self._good_routing[name].mass,
                    bad_mass=self._bad_routing[name].mass,
                )
                if shift is None:
                    continue
                realized = realize_router_shift(
                    router,
                    self._calls[name],
                    shift,
                    good,
                    bad,
                    max_logit_shift=parameters.max_logit_shift,
                    objective=self.settings.objective,
                )
                if realized is None:
                    rejected.append(name)
                    continue
                shifts[name], edited = realized
                self._patcher.patch(f"{name}.weight", weights[name], edited)
        self.last_shifts = shifts
        self.last_rejected = rejected
        if rejected:
            print(
                f"[yellow]* {len(rejected)} of {len(selected)} routers were left alone, "
                "because no shift moves bad prompts in the intended direction.[/]"
            )

    def reset_model(self, ctx: Context) -> None:
        reset_patched_model(ctx.get_model(), self._patcher)
        self.last_shifts = {}
        self.last_rejected = []
