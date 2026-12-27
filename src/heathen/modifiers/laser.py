# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Layer-Selective Rank Reduction (LASER) (Sharma et al. 2023).

Replaces selected matrices of late layers by their truncated SVD.
See https://arxiv.org/abs/2312.13558 for more information.

The removed tail usually has a rank of hundreds or thousands, so it doesn't fit into a
LoRA adapter without an approximation. The weights are patched reversibly instead.
"""

from __future__ import annotations

import math
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any, Literal, cast

import torch
from optuna import Trial
from peft.tuners.tuners_utils import BaseTunerLayer
from pydantic import BaseModel, Field, model_validator
from torch import Tensor, nn

from heathen.config import ExportStrategy, QuantizationMethod
from heathen.config import Settings as HeathenSettings
from heathen.model import Model
from heathen.modifier import Context, Modifier, Serializable
from heathen.modifiers.ara_math import ARANumericalError
from heathen.modifiers.gated_lora import _select_gated_layers
from heathen.moe_surgery import _is_patchable
from heathen.utils import print

Component = Literal["mlp", "attn", "both"]
MatrixScope = Literal["residual_writers", "all_linear"]

_ATTENTION_NAMES = {
    "self_attn",
    "attn",
    "attention",
    "self_attention",
    "linear_attn",
}


# The patcher and the functions around it are shared with the router surgery.


def unwrap_model(model: Model) -> nn.Module:
    """Return the model without PEFT, whose module names never change."""
    inner = cast(Any, model.model)
    return inner.get_base_model() if hasattr(inner, "get_base_model") else inner


def _byte_range(tensor: Tensor) -> tuple[int, int] | None:
    """Return the addresses that a strided tensor spans, or None if it is empty.

    Raises if several of its elements may share memory, as those of expanded tensors do.
    """
    if not tensor.numel():
        return None
    span = 1  # In elements, for the dimensions so far.
    for stride, size in sorted(zip(tensor.stride(), tensor.shape, strict=True)):
        if size > 1:
            if stride < span:
                raise ValueError("its elements share memory")
            span += stride * (size - 1)
    start = tensor.data_ptr()
    return start, start + span * tensor.element_size()


def check_patchable(
    selected: Mapping[str, Tensor], others: Mapping[str, Tensor] | None = None
) -> None:
    """Raise unless all selected parameters can be patched in place, independently.

    Patching a parameter must change neither another selected parameter nor any of the
    given others. Nothing is modified, so this can precede the first edit.
    """
    ranges = []
    for name, param in {**(others or {}), **selected}.items():
        # Check internal memory overlap before general patchability so expanded/aliased
        # tensors always report the specific "share memory" diagnostic.
        span: tuple[int, int] | None = None
        if not param.is_meta and param.layout == torch.strided:
            try:
                span = _byte_range(param)
            except ValueError as error:
                if name in selected:
                    raise ValueError(
                        f"{name} can't be patched in place: {error}"
                    ) from None
        # Parameters without data, such as those of offloaded modules, have no address.
        usable = not param.is_meta and _is_patchable(param)
        if name in selected:
            if not usable:
                kind = "meta" if param.is_meta else str(param.dtype)
                raise ValueError(
                    f"{name} can't be patched in place ({kind}). Quantized, offloaded and "
                    "inference tensors are not supported."
                )
            # Two owners of one parameter would have to be reset in reverse order,
            # which composite modifiers don't do.
            if getattr(param, "_heathen_patched", False):
                raise RuntimeError(f"{name} is already patched by another modifier")
        elif not usable:
            continue
        if span is not None:
            ranges.append((str(param.device), *span, name))

    # Compare each range with the one reaching the furthest among those starting earlier.
    # One of an overlapping pair may be unselected, so track the furthest of each kind.
    ranges.sort()
    furthest: dict[bool, tuple[str, int, str]] = {}
    for device, start, end, name in ranges:
        for is_selected, (other_device, other_end, other) in furthest.items():
            if (
                (is_selected or name in selected)
                and device == other_device
                and start < other_end
            ):
                raise ValueError(
                    f"{name} and {other} share memory, so they can't be patched "
                    "independently"
                )
        kind = name in selected
        if kind not in furthest or (device, end) > furthest[kind][:2]:
            furthest[kind] = device, end, name


class ReversibleWeightPatcher:
    """Overwrite parameters in place, and restore the originals bit for bit."""

    def __init__(self) -> None:
        self._snapshots: dict[str, tuple[Tensor, Tensor]] = {}

    @property
    def patched_names(self) -> list[str]:
        return list(self._snapshots)

    @contextmanager
    def transaction(self) -> Generator[None, None, None]:
        """Restore all parameters if the block raises, and raise its error again."""
        try:
            yield
        except BaseException as error:
            try:
                self.restore()
            except Exception as failure:
                # The original error matters more. Exceptions have notes since Python 3.11.
                add_note = getattr(error, "add_note", print)
                add_note(f"Rolling back the weights failed: {failure}")
            raise

    @torch.no_grad()
    def patch(self, name: str, param: Tensor, value: Tensor) -> None:
        """Replace the values of a parameter, rounding to its dtype."""
        if name in self._snapshots:
            raise RuntimeError(f"{name} is already patched")
        check_patchable({name: param})
        if value.shape != param.shape:
            raise ValueError(
                f"The patch for {name} has shape {tuple(value.shape)}, "
                f"expected {tuple(param.shape)}"
            )
        rounded = value.to(param.device, param.dtype)
        if not torch.isfinite(rounded).all():
            raise ARANumericalError(f"Nonfinite patch for {name}")
        self._snapshots[name] = param, param.detach().to("cpu", copy=True)
        cast(Any, param)._heathen_patched = True
        param.copy_(rounded)

    @torch.no_grad()
    def restore(self) -> None:
        """Restore every parameter, even if some of them fail.

        Those that fail remain patched, so that another attempt can be made.
        """
        failed: dict[str, Exception] = {}
        for name, (param, original) in list(self._snapshots.items()):
            try:
                param.copy_(original)
            except Exception as error:
                failed[name] = error
            else:
                cast(Any, param)._heathen_patched = False
                del self._snapshots[name]
        if failed:
            raise RuntimeError(
                f"Can't restore the weights of {', '.join(failed)}"
            ) from next(iter(failed.values()))

    def discard(self) -> None:
        """Forget all patches of a model that is about to be replaced."""
        for param, _ in self._snapshots.values():
            cast(Any, param)._heathen_patched = False
        self._snapshots.clear()


def require_mergeable_export(settings: HeathenSettings, name: str) -> None:
    """Reject configurations whose export would silently lack in-place edits."""
    if settings.quantization != QuantizationMethod.NONE:
        raise ValueError(
            f"{name} edits the weights in place, which requires an unquantized model"
        )
    if settings.export_strategy not in (None, ExportStrategy.MERGE):
        raise ValueError(
            f"{name} edits the weights in place, which LoRA-based exports can't "
            "represent. Set the export strategy to a full merge."
        )
    print(
        f"[yellow]* {name} edits the weights in place. "
        "Only exports of the merged model contain its changes.[/]"
    )


def reset_patched_model(model: Model, patcher: ReversibleWeightPatcher) -> None:
    """Restore the weights, and reset the (unused) adapter that merging requires."""
    if model.needs_reload:
        # The weights belong to a merged model, which is reloaded from disk.
        patcher.discard()
    else:
        patcher.restore()
    if not model.reset_model():
        model.apply_lora(1)


@dataclass(frozen=True)
class SpectralReport:
    """Squared singular values ("energy") kept and removed by a truncated SVD."""

    rank: int
    full_rank: int
    total_energy: float
    retained_energy: float
    removed_energy: float
    # Factor applied to the truncated matrix to restore the Frobenius norm.
    frobenius_scale: float

    @property
    def retained_fraction(self) -> float:
        return self.retained_energy / self.total_energy if self.total_energy else 1.0


def _left_spectrum(weight: Tensor) -> tuple[Tensor, Tensor]:
    """Return the FP32 left singular vectors and singular values."""
    if weight.ndim != 2 or not weight.numel():
        raise ValueError("LASER requires a nonempty matrix")
    if not weight.is_floating_point():
        raise ValueError(f"LASER requires a floating-point matrix, got {weight.dtype}")
    W = weight.detach().float()
    if not torch.isfinite(W).all():
        raise ValueError("LASER requires a finite matrix")
    # MPS lacks an SVD.
    U, S, _ = torch.linalg.svd(
        W.cpu() if W.device.type == "mps" else W, full_matrices=False
    )
    return U, S


def _denoising_delta(
    W: Tensor,
    U: Tensor,
    S: Tensor,
    rank_fraction: float,
    preserve_frobenius_norm: bool,
) -> tuple[Tensor, SpectralReport]:
    # W_k = U_k U_k^T W, so the right singular vectors are not required.
    if not 0 < rank_fraction <= 1:
        raise ValueError(f"rank_fraction must be in (0, 1], got {rank_fraction}")
    full_rank = len(S)
    rank = max(1, round(rank_fraction * full_rank))
    energy = S.cpu().double().square()
    retained = energy[:rank].sum().item()
    removed = energy[rank:].sum().item()
    scale = 1.0
    if preserve_frobenius_norm and retained:
        scale = math.sqrt((retained + removed) / retained)
    report = SpectralReport(
        rank, full_rank, retained + removed, retained, removed, scale
    )
    if not removed:
        return torch.zeros_like(W), report

    # Both forms equal -(W - W_k). Use the one with fewer singular vectors.
    if rank <= full_rank - rank:
        kept = U[:, :rank].to(W)
        delta = kept @ (kept.T @ W) - W
    else:
        tail = U[:, rank:].to(W)
        delta = -(tail @ (tail.T @ W))
    if scale != 1:
        delta = scale * (W + delta) - W
    return delta, report


@torch.no_grad()
def compute_laser_denoising_delta(
    weight: Tensor, rank_fraction: float, *, preserve_frobenius_norm: bool = False
) -> tuple[Tensor, SpectralReport]:
    """Return the FP32 change that truncates the SVD of a matrix, and its spectrum.

    The top round(rank_fraction * min(shape)) singular values are kept, but at least one.
    If `preserve_frobenius_norm` is set, then they are scaled up uniformly to make up for
    the removed energy. Otherwise, the change is the removed tail -(W - W_k).
    """
    U, S = _left_spectrum(weight)
    return _denoising_delta(
        weight.detach().float(), U, S, rank_fraction, preserve_frobenius_norm
    )


@dataclass
class LASERParameters(Serializable):
    layer_start_fraction: float
    layer_end_fraction: float
    rank_fraction: float
    component: Component
    preserve_frobenius_norm: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        return {
            name: f"{value:.4f}" if isinstance(value, float) else str(value)
            for name, value in asdict(self).items()
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LASERParameters:
        return cls(**data)


class Settings(BaseModel):
    matrices: MatrixScope = Field(
        default="residual_writers",
        description=(
            "Which matrices of a layer to denoise: only the output projections of the "
            'attention and MLP ("residual_writers"), or every linear module ("all_linear"). '
            "Fused 3-D expert parameters are never modified."
        ),
    )

    min_layer_start_fraction: float = Field(
        default=0.5,
        ge=0,
        le=0.9,
        description="Earliest relative depth at which the layer range may start.",
    )

    min_rank_fraction: float = Field(
        default=0.1,
        gt=0,
        le=1,
        description="Lower bound of the fraction of singular values to keep.",
    )

    max_rank_fraction: float = Field(
        default=0.95,
        gt=0,
        le=1,
        description="Upper bound of the fraction of singular values to keep.",
    )

    preserve_frobenius_norm: bool | None = Field(
        default=None,
        description=(
            "Whether to scale the truncated matrices to their original Frobenius norm. "
            "If not set, this is optimized."
        ),
    )

    @model_validator(mode="after")
    def _validate_ranges(self) -> Settings:
        if self.min_rank_fraction > self.max_rank_fraction:
            raise ValueError("min_rank_fraction must not exceed max_rank_fraction")
        return self


@dataclass(frozen=True)
class _Target:
    layer_index: int
    component: str
    # Name within the base model, which doesn't change when an adapter is attached.
    name: str


def _find_targets(model: Model, scope: MatrixScope) -> list[_Target]:
    names = {id(module): name for name, module in unwrap_model(model).named_modules()}
    targets = []
    for index, layer in enumerate(model.get_layers()):
        if scope == "residual_writers":
            targets.extend(
                _Target(index, component.partition(".")[0], names[id(module)])
                for component, modules in model.get_layer_modules(index).items()
                for module in modules
            )
            continue
        for path, module in layer.named_modules():
            parts = path.split(".")
            # Routers and gates are tiny, and have no spectral tail worth removing.
            if (
                isinstance(module, nn.Linear)
                and not parts[-1].endswith(("gate", "router"))
                and not any(part.startswith("lora_") for part in parts)
            ):
                component = "attn" if parts[0] in _ATTENTION_NAMES else "mlp"
                name = names[id(module)].removesuffix(".base_layer")
                targets.append(_Target(index, component, name))
    return targets


class LASER(Modifier[LASERParameters]):
    settings: Settings
    # Spectra of the matrices denoised by the last call of `modify_model`.
    last_reports: dict[str, SpectralReport]

    _targets: list[_Target]
    _patcher: ReversibleWeightPatcher
    _spectra: dict[str, tuple[Tensor, Tensor]]

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        return "Layer-Selective Rank Reduction (LASER)"

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()
        print()
        require_mergeable_export(self.heathen_settings, "LASER")
        self._targets = _find_targets(model, self.settings.matrices)
        if not self._targets:
            raise ValueError("LASER found no linear modules to denoise")
        self._patcher = ReversibleWeightPatcher()
        # Left singular vectors and values, computed when a matrix is first selected.
        self._spectra = {}
        self.last_reports = {}
        # The adapter stays empty, but exporting a merged model requires one.
        model.apply_lora(1)

    def suggest_parameters(self, ctx: Context, trial: Trial) -> LASERParameters:
        available = sorted({target.component for target in self._targets})
        choices = ["mlp", "attn", "both"] if len(available) > 1 else available
        preserve = self.settings.preserve_frobenius_norm
        if preserve is None:
            preserve = trial.suggest_categorical(
                "preserve_frobenius_norm", [False, True]
            )
        return LASERParameters(
            layer_start_fraction=trial.suggest_float(
                "layer_start_fraction", self.settings.min_layer_start_fraction, 0.9
            ),
            layer_end_fraction=trial.suggest_float("layer_end_fraction", 0.9, 1.0),
            rank_fraction=trial.suggest_float(
                "rank_fraction",
                self.settings.min_rank_fraction,
                self.settings.max_rank_fraction,
            ),
            component=cast(Component, trial.suggest_categorical("component", choices)),
            preserve_frobenius_norm=preserve,
        )

    def _weights(self, model: Model) -> dict[str, Tensor]:
        """Return the weights of all targets, by the names of their modules."""
        base = unwrap_model(model)
        weights = {}
        for target in self._targets:
            module = base.get_submodule(target.name)
            if isinstance(module, BaseTunerLayer):
                module = module.get_base_layer()
            weights[target.name] = cast(Tensor, module.weight)
        return weights

    @torch.no_grad()
    def modify_model(self, ctx: Context, parameters: LASERParameters) -> None:
        model = ctx.get_model()
        # The spectra are those of the original weights.
        self._patcher.restore()
        self.last_reports = {}
        layers = _select_gated_layers(
            len(model.get_layers()),
            parameters.layer_start_fraction,
            parameters.layer_end_fraction,
        )
        weights = self._weights(model)
        selected = {
            target.name: weights[target.name]
            for target in self._targets
            if target.layer_index in layers
            and parameters.component in (target.component, "both")
        }
        for target in self._targets:
            if target.name in selected and target.layer_index not in layers:
                raise ValueError(
                    f"{target.name} is also used by layer {target.layer_index}, "
                    "which is not selected"
                )
        check_patchable(selected, weights)

        reports = {}
        with self._patcher.transaction():
            for name, weight in selected.items():
                if name not in self._spectra:
                    U, S = _left_spectrum(weight)
                    self._spectra[name] = U.cpu(), S.cpu()
                W = weight.detach().float()
                delta, reports[name] = _denoising_delta(
                    W,
                    *self._spectra[name],
                    parameters.rank_fraction,
                    parameters.preserve_frobenius_norm,
                )
                if reports[name].removed_energy:
                    self._patcher.patch(f"{name}.weight", weight, W + delta)
        self.last_reports = reports

    def reset_model(self, ctx: Context) -> None:
        reset_patched_model(ctx.get_model(), self._patcher)
        self.last_reports = {}
