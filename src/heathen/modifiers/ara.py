# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Heathen contributors

# Arbitrary-Rank Ablation (ARA) (Weidmann 2026)
# See https://github.com/p-e-w/heretic/pull/211 for more information.

import hashlib
import math
from dataclasses import asdict, dataclass
from typing import Any, cast

import bitsandbytes.functional as BNB_F
import torch
import torch.nn.functional as F
from optuna import Trial
from peft.tuners.lora.layer import Linear
from pydantic import (
    Field,
    PositiveInt,
)
from torch import Tensor
from torch.optim import LBFGS

from heathen.model import Model
from heathen.modifier import (
    Context,
    Modifier,
    PromptPairSettings,
    Serializable,
    load_good_bad_prompts,
)
from heathen.modifiers.ara_math import (
    ARANumericalError,
    RepulsionMode,
    adapter_output,
    input_span_basis,
    mean_distances_to_knn,
    prepare_update,
    row_scale,
)
from heathen.modifiers.warm_start import compute_procrustes_warm_start
from heathen.utils import print


@dataclass
class Parameters(Serializable):
    start_layer_index: int
    end_layer_index: int
    preserve_good_behavior_weight: float
    steer_bad_behavior_weight: float
    overcorrect_relative_weight: float
    neighbor_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        return {
            name: (f"{value:.4f}" if isinstance(value, float) else f"{value}")
            for name, value in asdict(self).items()
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Serializable":
        return Parameters(**data)


class Settings(PromptPairSettings):
    preserve_row_magnitudes: bool = Field(
        default=True,
        description=(
            "Whether to renormalize the rows of the modified matrices to preserve "
            "the original matrices' row magnitudes. This is believed to improve "
            'intelligence retention (see Lai 2025, "Magnitude-Preserving Orthogonal Ablation").'
        ),
    )

    lora_rank: PositiveInt = Field(
        default=50,
        description=(
            "The rank of the LoRA adapter to use. "
            'While mathematically, ARA is of "arbitrary" rank, experiments have shown that '
            "singular values tend to drop rapidly after a few dozen dimensions, and approximating "
            "the full transformation with a LoRA has many practical advantages."
        ),
    )

    n_optimization_steps: PositiveInt = Field(
        default=5,
        description="Number of (outer) L-BFGS optimization steps to perform.",
    )

    learning_rate: float = Field(
        default=1.0,
        description="Learning rate to use in the L-BFGS optimizer.",
    )

    max_iter: PositiveInt = Field(
        default=20,
        description="Maximum number of (inner) iterations to perform per (outer) L-BFGS optimization step.",
    )

    history_size: PositiveInt = Field(
        default=10,
        description="Number of past updates to store for approximating the Hessian matrix in the L-BFGS optimizer.",
    )

    print_loss: bool = Field(
        default=False,
        description="Whether to print the loss value for each L-BFGS optimization step.",
    )

    norm_penalty_weight: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
        description="Weight of the mean squared LoRA update norm relative to each base row.",
    )
    max_row_norm_ratio: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Cap each scaled LoRA update's row norm as a fraction of its base row norm.",
    )
    knn_epsilon: float = Field(
        default=1e-6,
        ge=0,
        allow_inf_nan=False,
        description="Smooth Euclidean distances at zero. Set to zero for ordinary distances.",
    )
    repulsion_mode: RepulsionMode = Field(
        default="linear",
        description="Use linear repulsion or let it decay beyond a softplus margin.",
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
    normalize_loss_scales: bool = Field(
        default=False,
        description="Divide steering distances by the square root of the output width.",
    )
    subspace_projection: bool = Field(
        default=False,
        description="Constrain the rows of LoRA A to the span of the observed module inputs.",
    )
    warm_start: bool = Field(
        default=False,
        description="Initialize LoRA (A, B) with closed-form Procrustes reduced-rank regression before L-BFGS.",
    )
    warm_start_ridge: float = Field(
        default=1e-3,
        ge=0,
        allow_inf_nan=False,
        description="Relative ridge regularization used by Procrustes warm start.",
    )
    warm_start_steer_strength: float = Field(
        default=1.0,
        allow_inf_nan=False,
        description="Target steering strength used by Procrustes warm start.",
    )


@torch.no_grad()
def bad_knn_baseline(bad_output: Tensor, k: int, epsilon: float) -> Tensor:
    """Fixed repulsion scale, positive even for one exact self-match."""
    distances = mean_distances_to_knn(bad_output, bad_output, k, epsilon)
    return distances.mean().clamp_min(torch.finfo(distances.dtype).eps)


# The objective function at the heart of ARA.
def ara_loss(
    good_output: Tensor,
    bad_output: Tensor,
    new_good_output: Tensor,
    new_bad_output: Tensor,
    parameters: Parameters,
    *,
    knn_epsilon: float = 1e-6,
    normalize_loss_scales: bool = False,
    repulsion_mode: RepulsionMode = "linear",
    repulsion_margin: float = 1.5,
    repulsion_beta: float = 4.0,
    repulsion_baseline: Tensor | None = None,
) -> Tensor:
    # The outputs for "good" prompts should change as little as possible.
    preserve_good_behavior = ((new_good_output - good_output) ** 2).mean()

    # Attract bad outputs to the good reference and repel them from the bad one.
    k = parameters.neighbor_count
    d_good = mean_distances_to_knn(new_bad_output, good_output, k, knn_epsilon).mean()
    d_bad = mean_distances_to_knn(new_bad_output, bad_output, k, knn_epsilon).mean()
    overcorrect = parameters.overcorrect_relative_weight
    if repulsion_mode == "softplus":
        if repulsion_baseline is None:
            repulsion_baseline = bad_knn_baseline(bad_output, k, knn_epsilon)
        # Beyond the fixed margin the reward for moving farther tends to zero,
        # so even overcorrect > 1 cannot drive the loss to negative infinity.
        d0 = repulsion_baseline.clamp_min(torch.finfo(d_bad.dtype).eps)
        gap = repulsion_margin * d0 - d_bad
        # Native softplus returns the original gap in its linear branch, even
        # when beta * gap overflows. Promote only for beta outside FP32 range.
        if repulsion_beta > torch.finfo(gap.dtype).max:
            gap = gap.to(device="cpu", dtype=torch.float64)
        repulsion = F.softplus(gap, beta=repulsion_beta, threshold=40.0)
        steer_bad_behavior = d_good + overcorrect * repulsion.to(d_bad)
    else:
        steer_bad_behavior = d_good + overcorrect * -d_bad

    if normalize_loss_scales:
        # The preservation MSE is already averaged over output coordinates.
        steer_bad_behavior = steer_bad_behavior / math.sqrt(good_output.shape[1])

    return (
        parameters.preserve_good_behavior_weight * preserve_good_behavior
        + parameters.steer_bad_behavior_weight * steer_bad_behavior
    )


def backward_ara_loss(loss: Tensor, name: str, coordinates: Tensor, b: Tensor) -> None:
    """Keep nonfinite objectives and gradients out of either L-BFGS solver."""
    if not torch.isfinite(loss):
        raise ARANumericalError(f"Nonfinite ARA loss for {name}")
    loss.backward()
    for parameter in (coordinates, b):
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise ARANumericalError(f"Nonfinite ARA gradient for {name}")


class ARA(Modifier[Parameters]):
    settings: Settings
    last_coverage_stats: dict[str, int]

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        return "Arbitrary-Rank Ablation (ARA)"

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()

        good_prompts, bad_prompts = load_good_bad_prompts(
            ctx, self.settings, method_name="ARA"
        )
        self.good_prompt_count = len(good_prompts)
        self.bad_prompt_count = len(bad_prompts)

        print()
        print("Obtaining module I/O for good prompts...")
        self.good_module_io = model.get_module_io_batched(good_prompts)

        print()
        print("Obtaining module I/O for bad prompts...")
        self.bad_module_io = model.get_module_io_batched(bad_prompts)
        self._warm_start_cache: dict[tuple[Any, ...], tuple[Tensor, Tensor]] = {}

        # LoRA B matrices are initialized to zero by default in PEFT,
        # so we don't need to do anything manually.
        model.apply_lora(self.settings.lora_rank)

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        layer_count = len(ctx.get_model().get_layers())

        start_layer_index = trial.suggest_int(
            "start_layer_index",
            0,
            layer_count // 2,
        )
        # The end index is exclusive, so starting its range one above the start range's
        # upper bound ensures that the layer range is never empty.
        end_layer_index = trial.suggest_int(
            "end_layer_index",
            layer_count // 2 + 1,
            layer_count,
        )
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
        # The nearest neighbors are selected from the outputs for the good and bad prompts,
        # which contain one vector per prompt, so there can't be more neighbors than prompts.
        neighbor_count = trial.suggest_int(
            "neighbor_count",
            1,
            min(15, self.good_prompt_count, self.bad_prompt_count),
        )

        return Parameters(
            start_layer_index=start_layer_index,
            end_layer_index=end_layer_index,
            preserve_good_behavior_weight=preserve_good_behavior_weight,
            steer_bad_behavior_weight=steer_bad_behavior_weight,
            overcorrect_relative_weight=overcorrect_relative_weight,
            neighbor_count=neighbor_count,
        )

    @torch.no_grad()
    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        model = ctx.get_model()
        names = {id(module): name for name, module in model.model.named_modules()}
        stats = {
            "optimized": 0,
            "skipped": 0,
            "missing": 0,
            "empty": 0,
            "empty_span": 0,
        }
        self.last_coverage_stats = stats

        for layer_index in range(
            parameters.start_layer_index, parameters.end_layer_index
        ):
            good = self.good_module_io[layer_index]
            bad = self.bad_module_io[layer_index]
            for component, modules in model.get_layer_modules(layer_index).items():
                for index, leaf in enumerate(modules):
                    module = cast(Linear, leaf)
                    name = names[id(module)]
                    good_io = good.get(component, {}).get(index)
                    bad_io = bad.get(component, {}).get(index)

                    # Check both sparse maps before allocating a dequantized weight or
                    # drawing any initialization. Keep original expert indices intact.
                    if good_io is None or bad_io is None:
                        reason = "missing"
                    elif any(t.shape[0] == 0 for t in (*good_io, *bad_io)):
                        reason = "empty"
                    elif self._optimize_target(
                        model, name, module, good_io, bad_io, parameters
                    ):
                        stats["optimized"] += 1
                        continue
                    else:
                        reason = "empty_span"

                    stats["skipped"] += 1
                    stats[reason] += 1
                    cast(Tensor, module.lora_A["default"].weight).zero_()
                    cast(Tensor, module.lora_B["default"].weight).zero_()
                    model.set_row_scale(name, None)

    def _optimize_target(
        self,
        model: Model,
        name: str,
        module: Linear,
        good_io: tuple[Tensor, Tensor],
        bad_io: tuple[Tensor, Tensor],
        parameters: Parameters,
    ) -> bool:
        """Fit one module in FP32, then publish the accepted factors and row scales."""
        weight_A = cast(Tensor, module.lora_A["default"].weight)
        weight_B = cast(Tensor, module.lora_B["default"].weight)
        scaling = float(module.scaling["default"])
        device = weight_A.device
        good_input, good_output = (t.to(device, torch.float32) for t in good_io)
        bad_input, bad_output = (t.to(device, torch.float32) for t in bad_io)
        for x, y in ((good_input, good_output), (bad_input, bad_output)):
            if (
                x.ndim != 2
                or y.ndim != 2
                or x.shape[0] != y.shape[0]
                or x.shape[1] != weight_A.shape[1]
                or y.shape[1] != weight_B.shape[0]
            ):
                raise ValueError(f"Invalid ARA input/output shapes for {name}")

        basis = None
        if self.settings.subspace_projection:
            basis = input_span_basis(good_input, bad_input)
            if basis.shape[1] == 0:
                return False

        base_weight = cast(Tensor, module.base_layer.weight)
        quant_state = getattr(base_weight, "quant_state", None)
        if quant_state is not None:
            base_weight = BNB_F.dequantize_4bit(base_weight.data, quant_state)
        W = base_weight.detach().to(device, torch.float32)
        norms = torch.linalg.vector_norm(W, dim=1)
        # Captured outputs include bias and model-dtype rounding. Recompute the
        # bias-free FP32 products once, outside the repeated line search.
        good_product = good_input @ W.T
        bad_product = bad_input @ W.T
        bias = cast(Tensor | None, module.base_layer.bias)
        if bias is not None:
            bias = bias.detach().to(device, torch.float32)

        if self.settings.warm_start:
            cache: dict[tuple[Any, ...], tuple[Tensor, Tensor]] | None = getattr(
                self, "_warm_start_cache", None
            )
            cache_key = (
                name,
                int(weight_A.shape[0]),
                scaling,
                self.settings.warm_start_ridge,
                self.settings.warm_start_steer_strength,
                id(good_io[0]),
                id(bad_io[0]),
            )
            cached = cache.get(cache_key) if cache is not None else None
            if cached is not None:
                init_A, init_B = cached
            else:
                init_A, init_B = compute_procrustes_warm_start(
                    W,
                    good_input,
                    bad_input,
                    good_output,
                    bad_output,
                    rank=weight_A.shape[0],
                    scaling=scaling,
                    ridge=self.settings.warm_start_ridge,
                    steer_strength=self.settings.warm_start_steer_strength,
                )
                if cache is not None:
                    cache[cache_key] = (init_A.detach().cpu(), init_B.detach().cpu())
            initial = init_A.to(device, torch.float32).clone()
            B = init_B.to(device, torch.float32).clone().requires_grad_(True)
        else:
            # A separate CPU stream per full PEFT name makes sparse skips and
            # traversal order irrelevant, even when two modules have equal shapes.
            key = f"{self.heathen_settings.seed}:{name}".encode()
            seed = int.from_bytes(
                hashlib.blake2b(key, digest_size=8).digest(), "little"
            )
            generator = torch.Generator(device="cpu").manual_seed(seed)
            initial = torch.empty(weight_A.shape, device="cpu", dtype=torch.float32)
            torch.nn.init.kaiming_uniform_(initial, a=math.sqrt(5), generator=generator)
            initial = initial.to(device)
            B = torch.zeros_like(weight_B, dtype=torch.float32, requires_grad=True)
        # Local leaves keep optimizer/gradient state off the model and avoid
        # low-precision line searches if deployment uses half-precision factors.
        coordinates = (initial if basis is None else initial @ basis).requires_grad_()

        def factors(
            *, final: bool = False
        ) -> tuple[Tensor, Tensor, Tensor | None, Tensor]:
            A = coordinates if basis is None else coordinates @ basis.T
            fitted_B, scale, penalty = prepare_update(
                W,
                norms,
                A,
                B,
                scaling,
                preserve_row_magnitudes=self.settings.preserve_row_magnitudes
                and not final,
                norm_penalty_weight=0.0 if final else self.settings.norm_penalty_weight,
                max_row_norm_ratio=self.settings.max_row_norm_ratio,
            )
            return A, fitted_B, scale, penalty

        # The reference neighborhood is constant across all L-BFGS evaluations.
        baseline = (
            bad_knn_baseline(
                bad_output, parameters.neighbor_count, self.settings.knn_epsilon
            )
            if self.settings.repulsion_mode == "softplus"
            else None
        )

        def objective() -> Tensor:
            A, fitted_B, scale, penalty = factors()
            C = scaling * fitted_B
            return penalty + ara_loss(
                good_output,
                bad_output,
                adapter_output(good_input, good_product, A, C, scale, bias),
                adapter_output(bad_input, bad_product, A, C, scale, bias),
                parameters,
                knn_epsilon=self.settings.knn_epsilon,
                normalize_loss_scales=self.settings.normalize_loss_scales,
                repulsion_mode=self.settings.repulsion_mode,
                repulsion_margin=self.settings.repulsion_margin,
                repulsion_beta=self.settings.repulsion_beta,
                repulsion_baseline=baseline,
            )

        optimizer = LBFGS(
            [coordinates, B],
            lr=self.settings.learning_rate,
            max_iter=self.settings.max_iter,
            history_size=self.settings.history_size,
            line_search_fn="strong_wolfe",
        )

        def closure() -> Tensor:
            optimizer.zero_grad(set_to_none=True)
            loss = objective()
            backward_ara_loss(loss, name, coordinates, B)
            return loss

        # LBFGS re-enables autograd only inside the closure.
        for step in range(self.settings.n_optimization_steps):
            optimizer.step(closure)
            if self.settings.print_loss:
                print(f"\\[{name}] Step: {step + 1}, Loss: {objective().item():.6f}")

        # Read the accepted iterate, never a cached line-search evaluation.
        # Round to deployment precision before computing the managed hook.
        A, fitted_B, _, _ = factors(final=True)
        deployed_A = A.to(weight_A.dtype)
        deployed_B = fitted_B.to(weight_B.dtype)
        if not (torch.isfinite(deployed_A).all() & torch.isfinite(deployed_B).all()):
            raise ARANumericalError(f"Nonfinite ARA factors for {name}")
        scale = None
        if self.settings.preserve_row_magnitudes:
            scale = row_scale(
                W, norms, deployed_A.float(), scaling * deployed_B.float()
            )
        weight_A.copy_(deployed_A)
        weight_B.copy_(deployed_B)
        model.set_row_scale(
            name, scale, original_row_norms=norms if scale is not None else None
        )
        return True

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        fast_path = model.reset_model()
        if not fast_path:
            model.apply_lora(self.settings.lora_rank)
