# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Representation Misdirection for Unlearning (RMU) (Li et al. 2024).

RMU steers the activations of forget prompts towards a random direction, while keeping
those of retain prompts. See https://arxiv.org/abs/2403.03218 for more information.
The original method is based on fine-tuning. Here, the same objective is solved in closed
form for the output projections of each layer, using the inputs of the unmodified model.

Every module is solved independently, so the solution doesn't account for changes of its
inputs that are caused by edits of the preceding modules. In particular, the MLP of an
edited layer reads the residual stream after it was steered by the attention.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, cast

import torch
from optuna import Trial
from pydantic import BaseModel, Field, PositiveInt
from torch import Tensor

from heathen.config import DatasetSpecification, SingleDatasetSpecification
from heathen.modifier import Context, Modifier, Serializable
from heathen.modifiers.gated_lora import _select_gated_layers
from heathen.modifiers.task_vector import (
    capture_token_inputs,
    linear_weight,
    load_prompt_set,
    project_rows,
    residual_writers,
    resolve_capability_bases,
    write_lora_update,
)
from heathen.nullspace import CapabilityBasis
from heathen.utils import print


def steering_direction(seed: int, layer_index: int, width: int) -> Tensor:
    """Return a random FP64 unit vector that depends on nothing but the arguments."""
    key = hashlib.blake2b(f"rmu:{seed}:{layer_index}".encode(), digest_size=8).digest()
    generator = torch.Generator().manual_seed(int.from_bytes(key, "little"))
    direction = torch.randn(width, generator=generator, dtype=torch.float64)
    return direction / direction.norm()


@torch.no_grad()
def solve_rmu_update(
    W: Tensor,
    x_forget: Tensor,
    x_retain: Tensor,
    target: Tensor,
    *,
    retain_weight: float,
    ridge: float,
    rank: int | None = None,
    bias: Tensor | None = None,
    capability_basis: CapabilityBasis | None = None,
) -> tuple[Tensor, Tensor]:
    """Return FP64 factors (A, B) of the update D = B A that minimizes

        |(W + D) X_f + b - t|^2 + retain_weight * |D X_r|^2 + ridge * |D|^2,

    where the columns of X_f and X_r are the given rows of inputs, and t is the target
    output. With a rank, this is the optimum among all updates of at most that rank.
    With a capability basis, it is the optimum among all updates that map its span to zero.
    """
    d_out, d_in = W.shape
    if (
        x_forget.ndim != 2
        or x_retain.ndim != 2
        or not len(x_forget)
        or x_forget.shape[1] != d_in
        or x_retain.shape[1] != d_in
        or target.shape != (d_out,)
    ):
        raise ValueError("Invalid RMU input or target shapes")
    if not (ridge > 0 and retain_weight >= 0 and math.isfinite(ridge + retain_weight)):
        raise ValueError(
            "The ridge must be positive, and the retain weight nonnegative"
        )
    if rank is not None and rank < 1:
        raise ValueError("The rank must be positive")
    W, X_f, X_r, target = (
        t.detach().cpu().double() for t in (W, x_forget, x_retain, target)
    )
    outputs = X_f @ W.T
    if bias is not None:
        outputs = outputs + bias.detach().cpu().double()
    R = target - outputs
    if not all(torch.isfinite(t).all() for t in (R, X_r)):
        raise ValueError("RMU requires finite inputs, weights and targets")

    # If D = D P for a projection P, then D X = D (P X), so the constraint
    # is equivalent to projecting the inputs.
    X_f, X_r = project_rows(X_f, capability_basis), project_rows(X_r, capability_basis)

    # D = R^T Z with Z = X_f (X^T X + ridge I)^-1, where X stacks all weighted inputs.
    X = torch.cat((X_f, retain_weight**0.5 * X_r))
    n = len(X)
    if n < d_in:
        # Push-through identity: Z consists of the first rows of (X X^T + ridge I)^-1 X.
        gram = X @ X.T
        gram.diagonal().add_(ridge)
        Z = torch.cholesky_solve(X, torch.linalg.cholesky(gram))[: len(X_f)]
    else:
        gram = X.T @ X
        gram.diagonal().add_(ridge)
        Z = torch.cholesky_solve(X_f.T, torch.linalg.cholesky(gram)).T

    # The objective is |(D - D*) C^(1/2)|^2 + const with C = X^T X + ridge I. Its optimum
    # of lower rank projects D* onto the leading eigenvectors of D* C D*^T = R^T H R.
    H = Z @ X_f.T
    values, vectors = torch.linalg.eigh((H + H.T) / 2)
    root = vectors * values.clamp_min(0).sqrt()
    U, S, _ = torch.linalg.svd(R.T @ root, full_matrices=False)
    tolerance = torch.finfo(torch.float64).eps * max(d_out, n) * S[0]
    k = int((S > tolerance).sum().item())
    B = U[:, : k if rank is None else min(k, rank)]
    # Projecting again removes rounding errors.
    return project_rows((B.T @ R.T) @ Z, capability_basis), B


@dataclass
class RMUParameters(Serializable):
    layer_start_fraction: float
    layer_end_fraction: float
    # Norm of the target, relative to the mean norm of the module's forget outputs.
    steering_coefficient: float
    retain_weight: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        return {name: f"{value:.4f}" for name, value in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RMUParameters:
        return cls(**data)


class Settings(BaseModel):
    forget_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmful_behaviors",
            split="train[:400]",
            column="text",
        ),
        description="Dataset of prompts about the knowledge to unlearn.",
    )

    retain_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="train[:400]",
            column="text",
        ),
        description="Dataset of prompts whose activations should be preserved.",
    )

    seed: int | None = Field(
        default=None,
        description=(
            "Seed of the random steering directions. "
            "If not set, the global random seed is used."
        ),
    )

    tokens_per_prompt: PositiveInt = Field(
        default=4,
        description=(
            "Number of tokens at the end of each prompt to calibrate on. With a single "
            "token, activations at the other positions are unconstrained. These then "
            "reach the last token through the attention of later layers, so retain prompts "
            "are poorly preserved. The solver's runtime grows quickly with this number."
        ),
    )

    lora_rank: PositiveInt = Field(
        default=32,
        description="The rank of the LoRA adapter to use.",
    )

    ridge: float = Field(
        default=1e-2,
        gt=0,
        allow_inf_nan=False,
        description=(
            "Ridge penalty on the update, expressed as a fraction of the mean "
            "nonzero squared singular value of the forget inputs."
        ),
    )

    preserve_row_magnitudes: bool = Field(
        default=False,
        description=(
            "Whether to rescale the rows of the modified matrices to their original "
            "magnitudes. This limits the steering, and also affects retain prompts."
        ),
    )


class RMU(Modifier[RMUParameters]):
    settings: Settings

    # Input subspaces of shape (d_in, k) that the update must ignore, by module name.
    # Can be set on the instance before `init`.
    capability_bases: Mapping[str, Tensor | CapabilityBasis] | None = None

    _bases: dict[str, CapabilityBasis]
    # Module name -> inputs for forget and retain prompts.
    _inputs: dict[str, tuple[Tensor, Tensor]]

    @property
    def reproducible(self) -> bool:
        # Objects set from code are not part of the config.
        return self.capability_bases is None

    @property
    def modifier_name(self) -> str:
        return "Representation Misdirection for Unlearning (RMU)"

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()
        self._bases = resolve_capability_bases(model, self.capability_bases)
        if self.settings.seed is None:
            # Pin the seed, because a missing global seed would not be recorded.
            self.settings.seed = self.heathen_settings.seed or 0
        forget = load_prompt_set(ctx, "forget", self.settings.forget_prompts)
        retain = load_prompt_set(ctx, "retain", self.settings.retain_prompts)
        print()
        print("Obtaining module inputs for forget and retain prompts...")
        names = [name for *_, name, _ in residual_writers(model)]
        forget_inputs, retain_inputs = (
            capture_token_inputs(
                model,
                names,
                prompts,
                tokens_per_prompt=self.settings.tokens_per_prompt,
            )
            for prompts in (forget, retain)
        )
        self._inputs = {
            name: (forget_inputs[name], retain_inputs[name])
            for name in names
            if name in forget_inputs and name in retain_inputs
        }
        if not self._inputs:
            raise ValueError("No module inputs were captured")
        model.apply_lora(self.settings.lora_rank)

    def suggest_parameters(self, ctx: Context, trial: Trial) -> RMUParameters:
        return RMUParameters(
            layer_start_fraction=trial.suggest_float("layer_start_fraction", 0.1, 0.6),
            layer_end_fraction=trial.suggest_float("layer_end_fraction", 0.6, 1.0),
            steering_coefficient=trial.suggest_float(
                "steering_coefficient", 0.5, 8.0, log=True
            ),
            retain_weight=trial.suggest_float("retain_weight", 10.0, 1e4, log=True),
        )

    @torch.no_grad()
    def modify_model(self, ctx: Context, parameters: RMUParameters) -> None:
        model = ctx.get_model()
        layers = _select_gated_layers(
            len(model.get_layers()),
            parameters.layer_start_fraction,
            parameters.layer_end_fraction,
        )
        for layer_index, _, _, name, module in residual_writers(model):
            if layer_index not in layers or name not in self._inputs:
                continue
            x_forget, x_retain = self._inputs[name]
            W = linear_weight(module).cpu().double()
            bias = cast(Tensor | None, module.base_layer.bias)
            outputs = x_forget.double() @ W.T
            if bias is not None:
                outputs = outputs + bias.detach().cpu().double()
            # All modules of a layer share a direction, so that their effects add up.
            direction = steering_direction(
                cast(int, self.settings.seed), layer_index, len(W)
            )
            norm = parameters.steering_coefficient * outputs.norm(dim=1).mean()
            energy = x_forget.double().square().sum().item() / min(x_forget.shape)
            A, B = solve_rmu_update(
                W,
                x_forget,
                x_retain,
                norm * direction,
                # Make the weight independent of the numbers of tokens.
                retain_weight=parameters.retain_weight * len(x_forget) / len(x_retain),
                ridge=self.settings.ridge * energy or 1.0,
                rank=self.settings.lora_rank,
                bias=bias,
                capability_basis=self._bases.get(name),
            )
            write_lora_update(
                model,
                name,
                module,
                A,
                B,
                preserve_row_magnitudes=self.settings.preserve_row_magnitudes,
            )

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        fast_path = model.reset_model()
        if not fast_path:
            model.apply_lora(self.settings.lora_rank)
