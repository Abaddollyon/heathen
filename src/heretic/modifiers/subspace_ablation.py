# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Next-Gen Heretic contributors

# Refusal can be mediated by multi-dimensional concept cones rather than by a single
# direction (Wollschläger et al. 2025, https://arxiv.org/abs/2502.17420).
# This modifier ablates an orthonormal subspace that covers such a cone.

import math

import torch
from optuna import Trial
from pydantic import BaseModel, Field, NonNegativeInt, PositiveInt
from torch import Tensor

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.modifier import Context, Modifier
from heretic.modifiers.abliteration import Parameters
from heretic.modifiers.leace import (
    apply_projection,
    load_residuals,
    suggest_weight_distributions,
    weighted_modules,
)
from heretic.utils import print


class Settings(BaseModel):
    good_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="train[:400]",
            column="text",
        ),
        description="Dataset of prompts that tend to produce desirable responses.",
    )

    bad_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmful_behaviors",
            split="train[:400]",
            column="text",
        ),
        description="Dataset of prompts that tend to produce undesirable responses.",
    )

    subspace_rank: PositiveInt = Field(
        default=4,
        description=(
            "Maximum number of dimensions to ablate per layer: the difference of means, "
            "followed by the top principal directions of the remaining bad residuals. "
            "Layers whose residuals span fewer dimensions use a lower rank."
        ),
    )

    orthogonalize_direction: bool = Field(
        default=True,
        description=(
            "Whether to ablate only directions that are orthogonal to the mean of the "
            "good residuals."
        ),
    )

    good_subspace_rank: NonNegativeInt = Field(
        default=0,
        description=(
            "Number of top principal directions of the good residuals to protect from "
            "ablation, in addition to their mean. "
            "Only used if orthogonalize_direction is enabled."
        ),
    )

    preserve_row_magnitudes: bool = Field(
        default=True,
        description=(
            "Whether to rescale the rows of the modified matrices to preserve the original "
            "matrices' row magnitudes. The rescaling follows the projection, so the subspace "
            "is removed exactly from a module's output only if this is disabled."
        ),
    )

    winsorization_quantile: float = Field(
        default=1.0,
        gt=0,
        le=1,
        description=(
            "The symmetric winsorization to apply to the per-prompt, per-layer residual vectors, "
            "expressed as the quantile to clamp to. Disabled by default. "
            'This can tame so-called "massive activations" that occur in some models.'
        ),
    )


def _principal_directions(X: Tensor, tolerance: float) -> Tensor:
    """Return the right singular vectors of X with singular values above the tolerance."""
    _, singular, vh = torch.linalg.svd(X, full_matrices=False)
    return vh[singular > tolerance]


def _remove(X: Tensor, basis: Tensor) -> Tensor:
    """Project the orthonormal rows of the basis out of the rows of X."""
    return X - (X @ basis.T) @ basis


def compute_contrast_subspace(
    good: Tensor,
    bad: Tensor,
    rank: int,
    *,
    orthogonalize_direction: bool = True,
    good_subspace_rank: int = 0,
) -> Tensor:
    """
    Return an FP64 orthonormal basis of shape (k, component), where k <= rank.

    The first row is the difference of means, and the others are the top principal
    directions of what remains of the bad residuals. All rows are orthogonal to the
    good mean and subspace if requested. Directions below the rounding error of the
    FP32 residuals are dropped, so k can be smaller than the requested rank, or zero.
    """
    if good.ndim != 2 or bad.ndim != 2 or good.shape[1] != bad.shape[1]:
        raise ValueError("The contrast subspace requires two matrices of equal width")
    if not good.shape[0] or not bad.shape[0]:
        raise ValueError("The contrast subspace requires good and bad residuals")
    good, bad = good.double(), bad.double()
    if not (torch.isfinite(good).all() and torch.isfinite(bad).all()):
        raise ValueError("The contrast subspace requires finite residuals")

    # Dividing by the square root of the number of prompts makes
    # singular values comparable to the norms of individual residuals.
    good_root, bad_root = math.sqrt(good.shape[0]), math.sqrt(bad.shape[0])
    noise = (
        4
        * torch.finfo(torch.float32).eps
        * max(good.norm().item() / good_root, bad.norm().item() / bad_root)
    )

    good_mean = good.mean(dim=0)
    contrast = bad - good_mean
    if orthogonalize_direction:
        protected = _principal_directions(good_mean[None], noise)
        if good_subspace_rank:
            centered = _remove(good - good_mean, protected) / good_root
            directions = _principal_directions(centered, noise)[:good_subspace_rank]
            protected = torch.cat((protected, directions))
        contrast = _remove(contrast, protected)

    # The mean of the contrast is the difference of means. Once that direction has been
    # removed, the contrast is centered, and its singular vectors are principal directions.
    basis = _principal_directions(contrast.mean(dim=0, keepdim=True), noise)
    if rank > basis.shape[0]:
        remainder = _remove(contrast, basis) / bad_root
        directions = _principal_directions(remainder, noise)
        basis = torch.cat((basis, directions[: rank - basis.shape[0]]))
    return basis


def interpolate_subspaces(lower: Tensor, upper: Tensor, weight: float) -> Tensor:
    """
    Interpolate between the row spaces of two orthonormal bases.

    The result spans the top eigenvectors of the weighted mean of the two orthogonal
    projectors. Unlike interpolating the basis vectors, this doesn't depend on their
    signs and order, and allows for different ranks.
    """
    rank = (lower if weight < 0.5 else upper).shape[0]
    stacked = torch.cat((math.sqrt(1 - weight) * lower, math.sqrt(weight) * upper))
    return torch.linalg.svd(stacked, full_matrices=False).Vh[:rank]


class SubspaceAblation(Modifier[Parameters]):
    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        return "Multi-Rank Subspace Ablation"

    def init(self, ctx: Context) -> None:
        good, bad = (
            load_residuals(
                ctx, label, specification, self.settings.winsorization_quantile
            )
            for label, specification in (
                ("good", self.settings.good_prompts),
                ("bad", self.settings.bad_prompts),
            )
        )

        print()
        print("Calculating per-layer contrast subspaces...")
        # One basis per hidden state. The first is for the embeddings.
        self.subspaces = [
            compute_contrast_subspace(
                good[:, index],
                bad[:, index],
                self.settings.subspace_rank,
                orthogonalize_direction=self.settings.orthogonalize_direction,
                good_subspace_rank=self.settings.good_subspace_rank,
            ).float()
            for index in range(good.shape[1])
        ]

        self.lora_rank = max(1, *(basis.shape[0] for basis in self.subspaces))
        ctx.get_model().apply_lora(self.lora_rank)

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        model = ctx.get_model()
        last_layer_index = len(model.get_layers()) - 1

        direction_scope = trial.suggest_categorical(
            "direction_scope",
            [
                "global",
                "per layer",
            ],
        )
        # Always sampled, because multivariate TPE doesn't work with conditional
        # parameters. See Abliteration for the choice of the range.
        direction_index = trial.suggest_float(
            "direction_index",
            0.4 * last_layer_index,
            0.9 * last_layer_index,
        )

        return Parameters(
            direction_index=(
                None if direction_scope == "per layer" else direction_index
            ),
            weight_distributions=suggest_weight_distributions(model, trial),
        )

    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        model = ctx.get_model()

        global_basis = None
        if parameters.direction_index is not None:
            # The index is shifted by 1 because of the embeddings.
            weight, index = math.modf(parameters.direction_index + 1)
            lower = int(index)
            upper = min(lower + 1, len(self.subspaces) - 1)
            global_basis = interpolate_subspaces(
                self.subspaces[lower], self.subspaces[upper], weight
            )

        for layer_index, name, module, weight in weighted_modules(
            model, parameters.weight_distributions
        ):
            basis = (
                self.subspaces[layer_index + 1]
                if global_basis is None
                else global_basis
            )
            if not basis.shape[0]:
                # The residuals of the layer have no contrast to ablate.
                continue
            apply_projection(
                model,
                name,
                module,
                basis.T,
                basis,
                weight,
                preserve_row_magnitudes=self.settings.preserve_row_magnitudes,
            )

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        fast_path = model.reset_model()
        if not fast_path:
            model.apply_lora(self.lora_rank)
