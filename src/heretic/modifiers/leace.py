# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Next-Gen Heretic contributors

# Least-squares concept erasure (LEACE) (Belrose et al. 2023)
# See https://arxiv.org/abs/2306.03819 for more information.

from collections.abc import Iterator
from dataclasses import asdict, dataclass
from typing import Any, cast

import bitsandbytes.functional as BNB_F
import torch
from optuna import Trial
from peft.tuners.lora.layer import Linear
from pydantic import BaseModel, Field
from torch import Tensor

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.model import Model
from heretic.modifier import Context, Modifier, Serializable
from heretic.modifiers.abliteration import WeightDistribution
from heretic.modifiers.ara_math import ARANumericalError, row_scale
from heretic.utils import format_dataset_specification, print


@dataclass
class Parameters(Serializable):
    weight_distributions: dict[str, WeightDistribution]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        return {
            f"{component}.{name}": f"{value:.2f}"
            for component, distribution in self.weight_distributions.items()
            for name, value in asdict(distribution).items()
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Serializable":
        return Parameters(
            weight_distributions={
                component: WeightDistribution(**distribution)
                for component, distribution in data["weight_distributions"].items()
            },
        )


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

    preserve_row_magnitudes: bool = Field(
        default=True,
        description=(
            "Whether to rescale the rows of the modified matrices to preserve the original "
            "matrices' row magnitudes. The rescaling follows the projection, so the concept "
            "is erased exactly from a module's output only if this is disabled."
        ),
    )

    ridge: float = Field(
        default=1e-2,
        gt=0,
        allow_inf_nan=False,
        description=(
            "Ridge added to each layer's residual covariance, expressed as a fraction of the "
            "layer's mean residual variance. Larger values move the oblique LEACE projection "
            "towards the orthogonal projection along the difference of means."
        ),
    )


def compute_leace_factors(
    good: Tensor, bad: Tensor, ridge: float
) -> tuple[Tensor, Tensor]:
    """
    Return FP64 vectors (a, b) of the binary LEACE projector P = I - a b^T.

    With sigma = Cov(X, Z), Sigma = Cov(X) + ridge * I and w = Sigma^-1 sigma, the
    projector is P = I - sigma w^T / (sigma^T w). Here, a is sigma normalized to unit
    length, and b is w rescaled so that b^T a = 1. Cov(P X, Z) = P sigma = 0 therefore
    holds by construction, whatever the ridge.

    Both vectors are zero (so P = I) if the class means coincide up to FP32 rounding.
    """
    if good.ndim != 2 or bad.ndim != 2 or good.shape[1] != bad.shape[1]:
        raise ValueError("LEACE requires two matrices of equal width")
    if not good.shape[0] or not bad.shape[0]:
        raise ValueError("LEACE requires nonempty good and bad residuals")
    if not ridge > 0:
        raise ValueError("The LEACE ridge must be positive")

    good, bad = good.double(), bad.double()
    good_mean, bad_mean = good.mean(dim=0), bad.mean(dim=0)
    # Cov(X, Z) is proportional to the difference of means.
    a = bad_mean - good_mean
    magnitude = torch.linalg.vector_norm(a)
    noise = 4 * torch.finfo(torch.float32).eps * (good_mean.norm() + bad_mean.norm())
    if not torch.isfinite(magnitude):
        raise ValueError("LEACE requires finite residuals")
    if magnitude <= noise:
        return torch.zeros_like(a), torch.zeros_like(a)
    a = a / magnitude

    # The total covariance is the within-class covariance plus a multiple of a a^T.
    # By the Sherman-Morrison formula, that term changes only the length of Sigma^-1 a,
    # which cancels in P, so the better-conditioned within-class covariance is enough.
    X = torch.cat((good - good_mean, bad - bad_mean))
    n, d = X.shape
    X = X / n**0.5
    if n < d:
        # Woodbury identity: factorize an (n, n) matrix instead of a (d, d) one.
        # The common factor 1 / ridge is omitted, because it also cancels in P.
        gram = X @ X.T
        gram.diagonal().add_(ridge)
        inner = torch.cholesky_solve((X @ a)[:, None], torch.linalg.cholesky(gram))
        w = a - X.T @ inner[:, 0]
    else:
        covariance = X.T @ X
        covariance.diagonal().add_(ridge)
        w = torch.cholesky_solve(a[:, None], torch.linalg.cholesky(covariance))[:, 0]

    # Positive in exact arithmetic, because Sigma^-1 is positive definite.
    overlap = a @ w
    if not (torch.isfinite(overlap) and overlap > 0):
        raise ValueError(
            "The residual covariance is singular; increase the LEACE ridge"
        )
    return a, w / overlap


# The functions below are shared with the other projection-based modifiers.


def load_residuals(
    ctx: Context,
    label: str,
    specification: DatasetSpecification,
    winsorization_quantile: float = 1.0,
) -> Tensor:
    """Load a prompt set and return its residuals of shape (prompt, layer, component)."""
    print()
    print(
        f"Loading {label} prompts from [bold]{format_dataset_specification(specification)}[/]..."
    )
    prompts = ctx.load_prompts(specification)
    print(f"* [bold]{len(prompts)}[/] prompts loaded")
    if not prompts:
        raise ValueError(f"The set of {label} prompts must not be empty")
    print(f"* Obtaining residuals for {label} prompts...")
    # The statistics are computed in FP64, which not all accelerators support.
    return (
        ctx.get_model()
        .get_residuals_batched(prompts, winsorization_quantile=winsorization_quantile)
        .cpu()
    )


def suggest_weight_distributions(
    model: Model, trial: Trial
) -> dict[str, WeightDistribution]:
    """Sample one weight distribution per component, with the ranges of Abliteration."""
    last_layer_index = len(model.get_layers()) - 1
    distributions = {}
    for component in model.get_modifiable_components():
        # The negative lower bound is clamped to 0, so that the optimizer
        # can fully disable the modification of the MLP.
        max_weight = max(
            0.0,
            trial.suggest_float(
                f"{component}.max_weight",
                -0.25 if component == "mlp.down_proj" else 0.8,
                1.5,
            ),
        )
        distributions[component] = WeightDistribution(
            max_weight=max_weight,
            max_weight_position=trial.suggest_float(
                f"{component}.max_weight_position",
                0.6 * last_layer_index,
                1.0 * last_layer_index,
            ),
            # Sampled as a fraction of max_weight, because multivariate TPE
            # doesn't support variable-range parameters.
            min_weight=max_weight
            * trial.suggest_float(f"{component}.min_weight", 0.0, 1.0),
            min_weight_distance=trial.suggest_float(
                f"{component}.min_weight_distance",
                1.0,
                max(0.6 * last_layer_index, 1.0),
            ),
        )
    return distributions


def weighted_modules(
    model: Model, distributions: dict[str, WeightDistribution]
) -> Iterator[tuple[int, str, Linear, float]]:
    """Yield (layer index, full name, module, weight) for each module to be modified."""
    names = {id(module): name for name, module in model.model.named_modules()}
    for layer_index in range(len(model.get_layers())):
        for component, modules in model.get_layer_modules(layer_index).items():
            distribution = distributions[component]
            distance = abs(layer_index - distribution.max_weight_position)
            if distance > distribution.min_weight_distance:
                continue
            # Interpolate linearly between max_weight and min_weight
            # over min_weight_distance.
            weight = distribution.max_weight + (
                distance / distribution.min_weight_distance
            ) * (distribution.min_weight - distribution.max_weight)
            if weight == 0:
                continue
            for module in modules:
                yield layer_index, names[id(module)], cast(Linear, module), weight


@torch.no_grad()
def apply_projection(
    model: Model,
    name: str,
    module: Linear,
    left: Tensor,
    right: Tensor,
    weight: float,
    *,
    preserve_row_magnitudes: bool,
) -> None:
    """
    Write delta W = -weight * left (right W) to the module's LoRA adapter, where left
    has shape (d_out, k) and right has shape (k, d_out). The rank k may be smaller than
    the rank of the adapter. Row magnitudes are restored by a managed output scale, so
    the adapter represents the projection itself without any approximation.
    """
    weight_A = cast(Tensor, module.lora_A["default"].weight)
    weight_B = cast(Tensor, module.lora_B["default"].weight)
    scaling = float(module.scaling["default"])

    base_weight = cast(Tensor, module.base_layer.weight)
    quant_state = getattr(base_weight, "quant_state", None)
    if quant_state is not None:
        # 4-bit quantization.
        base_weight = BNB_F.dequantize_4bit(base_weight.data, quant_state)
    W = base_weight.detach().to(weight_A.device, torch.float32)
    W = W.view(W.shape[0], -1)

    k = right.shape[0]
    deployed_A = torch.zeros_like(weight_A)
    deployed_B = torch.zeros_like(weight_B)
    deployed_A[:k] = right.to(W) @ W
    deployed_B[:, :k] = (-weight / scaling) * left.to(W)

    norms = scale = None
    if preserve_row_magnitudes:
        norms = torch.linalg.vector_norm(W, dim=1)
        # Zero rows have no direction to preserve, so they are frozen.
        deployed_B.masked_fill_((norms == 0)[:, None], 0)

    if not (torch.isfinite(deployed_A).all() and torch.isfinite(deployed_B).all()):
        raise ARANumericalError(f"Nonfinite projection factors for {name}")
    if norms is not None:
        # Use the factors as rounded to the adapter's precision.
        scale = row_scale(W, norms, deployed_A.float(), scaling * deployed_B.float())

    weight_A.copy_(deployed_A)
    weight_B.copy_(deployed_B)
    model.set_row_scale(name, scale, original_row_norms=norms)


class LEACE(Modifier[Parameters]):
    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        return "LEACE Concept Erasure"

    def init(self, ctx: Context) -> None:
        good = load_residuals(ctx, "good", self.settings.good_prompts)
        bad = load_residuals(ctx, "bad", self.settings.bad_prompts)

        print()
        print("Calculating per-layer LEACE projectors...")
        # One (a, b) pair per hidden state. The first is for the embeddings.
        self.factors: list[tuple[Tensor, Tensor]] = []
        for index in range(good.shape[1]):
            layer_good, layer_bad = good[:, index].double(), bad[:, index].double()
            variance = torch.cat(
                (
                    layer_good - layer_good.mean(dim=0),
                    layer_bad - layer_bad.mean(dim=0),
                )
            ).square()
            # Without any variance, every ridge gives the same (orthogonal) projector.
            ridge = self.settings.ridge * variance.mean().item() or 1.0
            a, b = compute_leace_factors(layer_good, layer_bad, ridge)
            self.factors.append((a.float(), b.float()))

        ctx.get_model().apply_lora(1)

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        return Parameters(suggest_weight_distributions(ctx.get_model(), trial))

    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        model = ctx.get_model()
        for layer_index, name, module, weight in weighted_modules(
            model, parameters.weight_distributions
        ):
            # The index is shifted by 1 because of the embeddings.
            a, b = self.factors[layer_index + 1]
            if not a.any():
                # The class means coincide, so there is nothing to erase.
                continue
            apply_projection(
                model,
                name,
                module,
                a[:, None],
                b[None, :],
                weight,
                preserve_row_magnitudes=self.settings.preserve_row_magnitudes,
            )

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        fast_path = model.reset_model()
        if not fast_path:
            model.apply_lora(1)
