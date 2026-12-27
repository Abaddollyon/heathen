# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""SVD-filtered task vector arithmetic (Ilharco et al. 2022).

Adds alpha * SVD_r(W_source - W_base) to the residual writers of a range of layers.
Positive scales transfer what the source has learned, and negative scales negate it.
See https://arxiv.org/abs/2212.04089 for more information.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import bitsandbytes.functional as BNB_F
import torch
from optuna import Trial
from peft.tuners.lora.layer import Linear
from pydantic import BaseModel, Field, PositiveInt, model_validator
from safetensors import safe_open
from torch import Tensor, nn

from heathen.config import DatasetSpecification
from heathen.model import Model
from heathen.modifier import Context, Modifier, Serializable
from heathen.modifiers.ara_math import ARANumericalError, row_scale
from heathen.modifiers.gated_lora import _select_gated_layers
from heathen.modifiers.laser import unwrap_model
from heathen.nullspace import (
    CapabilityBasis,
    collect_capability_basis,
    project_into_nullspace,
)
from heathen.utils import Prompt, batchify, format_dataset_specification, print

_PEFT_PREFIX = "base_model.model."
_LAYER_NAME = re.compile(
    r"^(?:(?P<prefix>.*?)\.)?(?P<suffix>(?:layers|h|blocks)\.\d+\..+)$"
)
# Paths in front of the layers of a text decoder. Encoders of other modalities, and
# further decoders such as those of speech, have layers with the same names in them.
_DECODER_PREFIXES = {
    "",
    "model",
    "model.language_model",
    "model.language_model.model",
    "model.text_model",
    "model.decoder",
    "language_model",
    "language_model.model",
    "text_model",
    "decoder",
    "transformer",
    "gpt_neox",
    "backbone",
    "thinker.model",
}
_FLOAT_DTYPES = {torch.float16, torch.bfloat16, torch.float32, torch.float64}
# Tensors stored next to quantized weights, which are meaningless without them.
_QUANTIZATION_SUFFIXES = (
    "weight_scale",
    "weight_scale_inv",
    "weight_scale_2",
    "weight_zero_point",
    "weight_packed",
    "weight_format",
    "weight.absmax",
    "weight.nested_absmax",
    "weight.quant_map",
    "scale_weight",
    "SCB",
    "qweight",
)

# The functions below are shared with the other modifiers of this family.


def load_prompt_set(
    ctx: Context, label: str, specification: DatasetSpecification
) -> list[Prompt]:
    print()
    print(
        f"Loading {label} prompts from [bold]{format_dataset_specification(specification)}[/]..."
    )
    prompts = ctx.load_prompts(specification)
    print(f"* [bold]{len(prompts)}[/] prompts loaded")
    if not prompts:
        raise ValueError(f"The set of {label} prompts must not be empty")
    return prompts


def residual_writers(model: Model) -> Iterator[tuple[int, str, int, str, Any]]:
    """Yield (layer index, component, module index, base model name, module)."""
    names = {id(module): name for name, module in model.model.named_modules()}
    for layer_index in range(len(model.get_layers())):
        for component, modules in model.get_layer_modules(layer_index).items():
            for index, module in enumerate(modules):
                name = names[id(module)].removeprefix(_PEFT_PREFIX)
                yield layer_index, component, index, name, module


@torch.no_grad()
def capture_token_inputs(
    model: Model,
    names: Sequence[str],
    prompts: list[Prompt],
    *,
    tokens_per_prompt: int,
    on_call: Callable[[str, tuple[Any, ...], dict[str, Any], Any, Tensor], None]
    | None = None,
) -> dict[str, Tensor]:
    """Return FP32 inputs of modules for the last tokens of each prompt, without padding.

    The result maps names within the base model to tensors of shape (token, component).
    Modules that don't process every token, such as individual experts, are left out.

    If given, `on_call` receives the name, arguments, keyword arguments and output of each
    call, and a mask of the captured tokens among the flattened ones.
    """
    base = unwrap_model(model)
    rows: dict[str, list[Tensor]] = {}
    for batch in batchify(prompts, model.settings.batch_size):
        encoded = model.tokenizer(
            model.render_prompts(batch),
            return_tensors="pt",
            padding=True,
            return_token_type_ids=False,
        )
        mask = cast(Tensor, encoded["attention_mask"]).bool()
        # Prompts are padded on the left, so their last tokens are aligned.
        mask[:, :-tokens_per_prompt] = False

        def make_hook(
            name: str, mask: Tensor
        ) -> Callable[[nn.Module, tuple[Any, ...], dict[str, Any]], None]:
            def hook(
                module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
            ) -> None:
                inputs = args[0] if args else next(iter(kwargs.values()))
                # MoE blocks flatten the prompt and position dimensions.
                flat = inputs.detach().reshape(-1, inputs.shape[-1])
                if len(flat) == mask.numel():
                    selected = flat[mask.flatten().to(flat.device)]
                    rows.setdefault(name, []).append(selected.float().cpu())

            return hook

        def make_output_hook(
            name: str, mask: Tensor
        ) -> Callable[[nn.Module, tuple[Any, ...], dict[str, Any], Any], None]:
            def hook(
                module: nn.Module,
                args: tuple[Any, ...],
                kwargs: dict[str, Any],
                out: Any,
            ) -> None:
                inputs = args[0] if args else next(iter(kwargs.values()))
                if inputs.shape[:-1].numel() == mask.numel():
                    assert on_call is not None
                    on_call(name, args, kwargs, out, mask.flatten())

            return hook

        handles = []
        try:
            for name in names:
                handles.append(
                    base.get_submodule(name).register_forward_pre_hook(
                        make_hook(name, mask), with_kwargs=True
                    )
                )
                if on_call is not None:
                    handles.append(
                        base.get_submodule(name).register_forward_hook(
                            make_output_hook(name, mask), with_kwargs=True
                        )
                    )
            model.generate(batch, max_new_tokens=1, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
    return {name: torch.cat(tensors) for name, tensors in rows.items()}


def linear_weight(module: Any) -> Tensor:
    """Return the FP32 weight of a linear module, without its adapter."""
    weight = cast(Tensor, getattr(module, "base_layer", module).weight)
    quant_state = getattr(weight, "quant_state", None)
    if quant_state is not None:
        # 4-bit quantization.
        weight = BNB_F.dequantize_4bit(weight.data, quant_state)
    if weight.dtype not in _FLOAT_DTYPES:
        raise ValueError(f"Can't dequantize a weight of type {weight.dtype}")
    return weight.detach().to(torch.float32)


def relative_rank_tolerance(shape: Sequence[int]) -> float:
    """Return the singular value, relative to the largest, that counts as zero in FP64.

    This must not depend on the dtype that a matrix was stored in: the usual tolerance
    eps * max(shape) exceeds 1 for BF16 matrices with 128 rows, which rejects all singular
    values. The lower bound covers the rounding errors of FP32 matrices.
    """
    return min(max(1e-6, torch.finfo(torch.float64).eps * max(shape)), 0.5)


def reject_rescaled_protection(protected: bool, preserve_row_magnitudes: bool) -> None:
    if protected and preserve_row_magnitudes:
        # The rescaled rows of W itself change the outputs for protected inputs.
        raise ValueError(
            "Capability inputs can't be protected if preserve_row_magnitudes is set, "
            "because rescaling the rows changes the outputs for all inputs"
        )


def resolve_capability_bases(
    model: Model, bases: Mapping[str, Tensor | CapabilityBasis] | None
) -> dict[str, CapabilityBasis]:
    """Orthonormalize the columns of each basis, indexed by base model names."""
    bases = {
        name.removeprefix(_PEFT_PREFIX): basis for name, basis in (bases or {}).items()
    }
    resolved = {}
    for *_, name, module in residual_writers(model):
        if name not in bases:
            continue
        raw = bases.pop(name)
        columns = raw.U if isinstance(raw, CapabilityBasis) else raw
        d_in = module.in_features
        if columns.ndim != 2 or columns.shape[0] != d_in:
            raise ValueError(
                f"The capability basis for {name} must have shape ({d_in}, k), "
                f"got {tuple(columns.shape)}"
            )
        if not torch.isfinite(columns).all():
            raise ValueError(f"The capability basis for {name} must be finite")
        if not columns.any():
            continue
        U, S, _ = torch.linalg.svd(columns.detach().cpu().double(), full_matrices=False)
        # Rounding errors of the given columns should not count as further dimensions.
        # Protecting too many of them is still safer than dropping a given one.
        kept = S > relative_rank_tolerance(columns.shape) * S[0]
        energy = S[kept].square().sum().item()
        resolved[name] = CapabilityBasis(U[:, kept], S[kept], energy, 0.0, d_in)
    if bases:
        # Ignoring a misspelled name would silently drop the constraint.
        raise ValueError(f"Capability bases for unknown modules: {sorted(bases)}")
    return resolved


def project_rows(rows: Tensor, basis: CapabilityBasis | None) -> Tensor:
    """Remove the capability subspace from FP64 rows, up to rounding errors."""
    return rows if basis is None else project_into_nullspace(rows, basis, ridge=0.0)


@torch.no_grad()
def write_lora_update(
    model: Model,
    name: str,
    module: Linear,
    A: Tensor,
    B: Tensor,
    *,
    preserve_row_magnitudes: bool,
) -> None:
    """Write delta W = B A to the module's adapter, whose rank may be larger.

    Row magnitudes are restored by a managed output scale, which is exact. As that also
    rescales W, it perturbs inputs that the update itself maps to zero.
    """
    weight_A = cast(Tensor, module.lora_A["default"].weight)
    weight_B = cast(Tensor, module.lora_B["default"].weight)
    scaling = float(module.scaling["default"])
    k = A.shape[0]
    deployed_A = torch.zeros_like(weight_A)
    deployed_B = torch.zeros_like(weight_B)
    deployed_A[:k] = A.to(weight_A)
    deployed_B[:, :k] = (B / scaling).to(weight_B)

    norms = scale = None
    W = None
    if preserve_row_magnitudes:
        W = linear_weight(module).to(weight_A.device)
        norms = torch.linalg.vector_norm(W, dim=1)
        # Zero rows have no direction to preserve, so they are frozen.
        deployed_B.masked_fill_((norms == 0)[:, None], 0)
    if not (torch.isfinite(deployed_A).all() and torch.isfinite(deployed_B).all()):
        raise ARANumericalError(f"Nonfinite adapter factors for {name}")
    if W is not None and norms is not None:
        # Use the factors as rounded to the adapter's precision.
        scale = row_scale(W, norms, deployed_A.float(), scaling * deployed_B.float())

    weight_A.copy_(deployed_A)
    weight_B.copy_(deployed_B)
    model.set_row_scale(f"{_PEFT_PREFIX}{name}", scale, original_row_norms=norms)


class SafetensorsCheckpoint(Mapping[str, Tensor]):
    """Tensors of a local safetensors file or model directory, read one at a time."""

    def __init__(self, path: str | Path) -> None:
        path = Path(path).expanduser()
        index = path / "model.safetensors.index.json"
        single = path / "model.safetensors"
        self._files: dict[str, Path] = {}
        if index.is_file():
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            for key, filename in weight_map.items():
                if Path(filename).name != filename:
                    raise ValueError(f"Invalid shard name {filename!r} in {index}")
                self._files[key] = path / filename
            return
        if path.is_file():
            files = [path]
        elif single.is_file():
            files = [single]
        else:
            files = sorted(path.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No safetensors weights found in {path}")
        for file in files:
            with safe_open(file, framework="pt", device="cpu") as handle:
                for key in handle.keys():  # noqa: SIM118
                    if key in self._files:
                        raise ValueError(f"Duplicate tensor {key!r} in {path}")
                    self._files[key] = file

    def __getitem__(self, key: str) -> Tensor:
        with safe_open(self._files[key], framework="pt", device="cpu") as handle:
            return handle.get_tensor(key)

    def __contains__(self, key: object) -> bool:
        # The inherited method would read the tensor.
        return key in self._files

    def __iter__(self) -> Iterator[str]:
        return iter(self._files)

    def __len__(self) -> int:
        return len(self._files)


def resolve_checkpoint_keys(
    weights: Mapping[str, Any], module_names: Sequence[str]
) -> dict[str, str]:
    """Map modules of the decoder to the keys of their weights in a checkpoint.

    The path in front of the layer list may differ, e.g. between a text-only checkpoint
    and a multimodal one. It is then replaced by another known path of a text decoder,
    which has to be the same for all modules, and has to provide all of them.
    """
    exact = {name: f"{name}.weight" for name in module_names}
    if all(key in weights for key in exact.values()):
        return exact

    matches = {name: _LAYER_NAME.match(key) for name, key in exact.items()}
    suffixes = {name: match["suffix"] for name, match in matches.items() if match}
    prefixes = {match["prefix"] for match in matches.values() if match}
    if len(suffixes) == len(exact) and len(prefixes) == 1:
        found = []
        for prefix in sorted(_DECODER_PREFIXES):
            keys = {
                name: f"{prefix}.{suffix}" if prefix else suffix
                for name, suffix in suffixes.items()
            }
            if all(key in weights for key in keys.values()):
                found.append(keys)
        if len(found) == 1:
            return found[0]
        if found:
            raise KeyError(
                "The checkpoint has several decoders that match the model, such as "
                f"{next(iter(found[0].values()))} and {next(iter(found[1].values()))}"
            )
    missing = next(key for key in exact.values() if key not in weights)
    raise KeyError(f"No unambiguous weight for {missing} in the checkpoint")


def find_weight(weights: Mapping[str, Tensor], module_name: str) -> Tensor:
    """Return the weight of a module, whose path may differ before the layer list."""
    key = resolve_checkpoint_keys(weights, [module_name])[module_name]
    return read_weight(weights, key)


def read_weight(weights: Mapping[str, Tensor], key: str) -> Tensor:
    """Return a weight, whose values must be those that the model computes with."""
    stem = key.removesuffix("weight")
    companions = [
        stem + suffix for suffix in _QUANTIZATION_SUFFIXES if stem + suffix in weights
    ]
    weight = weights[key].detach()
    quantized = weight.is_quantized or weight.dtype not in _FLOAT_DTYPES
    if quantized or companions:
        reason = companions[0] if companions else str(weight.dtype)
        raise ValueError(
            f"{key} is quantized ({reason}). Its raw values can't be compared to other "
            "weights, so convert the checkpoint to an unquantized one first."
        )
    return weight


@torch.no_grad()
def compute_task_vector_factors(
    source: Tensor, base: Tensor, rank: int
) -> tuple[Tensor, Tensor, float]:
    """Return FP32 (A, B) with B A = SVD_rank(source - base), and its share of the energy.

    Components that are zero up to rounding errors are dropped, so the factors have a
    rank of zero if the matrices are equal.
    """
    if source.shape != base.shape or source.ndim != 2:
        raise ValueError(
            f"Incompatible weight shapes {tuple(source.shape)} and {tuple(base.shape)}"
        )
    if rank < 1:
        raise ValueError("The rank must be positive")
    delta = source.float() - base.float().to(source.device)
    if not torch.isfinite(delta).all():
        raise ValueError("The weight difference must be finite")
    # MPS lacks an SVD.
    U, S, Vh = torch.linalg.svd(
        delta.cpu() if delta.device.type == "mps" else delta, full_matrices=False
    )
    tolerance = torch.finfo(torch.float32).eps * max(delta.shape) * S[0]
    k = min(rank, int((S > tolerance).sum().item()))
    energy = S.cpu().double().square()
    total = energy.sum().item()
    root = S[:k].sqrt()
    share = energy[:k].sum().item() / total if total else 1.0
    return root[:, None] * Vh[:k], U[:, :k] * root, share


@dataclass
class TaskVectorParameters(Serializable):
    layer_start_fraction: float
    layer_end_fraction: float
    # Scale of the task vector, which negates the task if negative.
    alpha: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        return {name: f"{value:.4f}" for name, value in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskVectorParameters:
        return cls(**data)


class Settings(BaseModel):
    source_model: str | None = Field(
        default=None,
        description=(
            "Local safetensors file or model directory with the weights to move towards "
            "(or away from), e.g. those of an instruction-tuned model."
        ),
    )

    base_model: str | None = Field(
        default=None,
        description=(
            "Local safetensors file or model directory that the source is compared to. "
            "If not set, the weights of the loaded model are used."
        ),
    )

    weights_sha256: str | None = Field(
        default=None,
        description=(
            "Digest of all tensors used from the source and base checkpoints, or from the "
            "loaded model if there is no base checkpoint. "
            "Determined automatically if not set, and verified otherwise."
        ),
    )

    lora_rank: PositiveInt = Field(
        default=64,
        description="Number of singular components of each weight difference to keep.",
    )

    min_alpha: float = Field(
        default=-1.0,
        allow_inf_nan=False,
        description="Lower bound of the scale. Negative scales negate the task vector.",
    )

    max_alpha: float = Field(
        default=1.5,
        allow_inf_nan=False,
        description="Upper bound of the scale.",
    )

    preserve_row_magnitudes: bool = Field(
        default=False,
        description=(
            "Whether to rescale the rows of the modified matrices to their original "
            "magnitudes. This changes the outputs for all inputs, so it can't be "
            "combined with the protection of capability inputs."
        ),
    )

    capability_prompts: DatasetSpecification | None = Field(
        default=None,
        description=(
            "Dataset of prompts whose module inputs the update should map to zero "
            "(AlphaSteer null-space projection). Disabled if not set."
        ),
    )

    capability_energy: float = Field(
        default=0.95,
        gt=0,
        le=1,
        description="Share of the energy of the capability inputs to protect.",
    )

    capability_rank: PositiveInt = Field(
        default=64,
        description="Maximum dimension of the protected input subspace of each module.",
    )

    @model_validator(mode="after")
    def _validate_ranges(self) -> Settings:
        if self.min_alpha > self.max_alpha:
            raise ValueError("min_alpha must not exceed max_alpha")
        reject_rescaled_protection(
            self.capability_prompts is not None, self.preserve_row_magnitudes
        )
        return self


class TaskVector(Modifier[TaskVectorParameters]):
    settings: Settings

    # Alternatives to the paths in the settings, which can be set on the instance before
    # `init`. The keys are checkpoint names, e.g. from `model.state_dict()`.
    source_weights: Mapping[str, Tensor] | None = None
    base_weights: Mapping[str, Tensor] | None = None
    # Input subspaces of shape (d_in, k) that the update must ignore, by module name.
    capability_bases: Mapping[str, Tensor | CapabilityBasis] | None = None

    # Module name -> share of the energy of the weight difference that was kept.
    retained_energy: dict[str, float]
    _factors: dict[str, tuple[Tensor, Tensor]]

    @property
    def reproducible(self) -> bool:
        # Checkpoints are pinned by their digest. Objects in memory are not in the config.
        return (
            self.source_weights is None
            and self.base_weights is None
            and self.capability_bases is None
        )

    @property
    def modifier_name(self) -> str:
        return "SVD-Filtered Task Vector"

    def _load_capability_bases(self, ctx: Context) -> dict[str, CapabilityBasis]:
        model = ctx.get_model()
        resolved = resolve_capability_bases(model, self.capability_bases)
        if self.settings.capability_prompts is None:
            return resolved
        if self.capability_bases is not None:
            raise ValueError("Set either capability_prompts or capability_bases")
        prompts = load_prompt_set(ctx, "capability", self.settings.capability_prompts)
        module_io = model.get_module_io_batched(prompts)
        for layer_index, component, index, name, _ in residual_writers(model):
            io = module_io[layer_index].get(component, {}).get(index)
            # Experts that no prompt was routed to have no inputs.
            if io is not None and len(io[0]):
                resolved[name] = collect_capability_basis(
                    io[0].double(),
                    energy_threshold=self.settings.capability_energy,
                    max_rank=self.settings.capability_rank,
                )
        return resolved

    @torch.no_grad()
    def init(self, ctx: Context) -> None:
        model = ctx.get_model()
        source, base = self.source_weights, self.base_weights
        if (source is None) == (self.settings.source_model is None):
            raise ValueError("Set either source_model or source_weights")
        if base is not None and self.settings.base_model is not None:
            raise ValueError("Set either base_model or base_weights")
        if self.settings.source_model is not None:
            source = SafetensorsCheckpoint(self.settings.source_model)
        if self.settings.base_model is not None:
            base = SafetensorsCheckpoint(self.settings.base_model)
        assert source is not None
        reject_rescaled_protection(
            bool(self.capability_bases) or self.settings.capability_prompts is not None,
            self.settings.preserve_row_magnitudes,
        )
        # Resolve all names first, which is cheap and detects unsuitable checkpoints.
        names = [name for *_, name, _ in residual_writers(model)]
        source_keys = resolve_checkpoint_keys(source, names)
        base_keys = {} if base is None else resolve_checkpoint_keys(base, names)

        bases = self._load_capability_bases(ctx)
        print()
        print("Calculating SVD-filtered task vectors...")
        self._factors = {}
        self.retained_energy = {}
        digest = hashlib.sha256()

        def pin(label: str, weight: Tensor) -> None:
            digest.update(f"{label}:{weight.dtype}:{tuple(weight.shape)};".encode())
            data = weight.cpu().contiguous().flatten().view(torch.uint8)
            digest.update(memoryview(data.numpy()))

        def load(weights: Mapping[str, Tensor], key: str, name: str) -> Tensor:
            weight = read_weight(weights, key)
            pin(name, weight)
            return weight.to(live.device, torch.float32)

        for *_, name, module in residual_writers(model):
            live = linear_weight(module)
            if base is None:
                # The result depends on the loaded model just like on a checkpoint.
                pin(f"live:{name}", live)
                old = live
            else:
                old = load(base, base_keys[name], name)
            new = load(source, source_keys[name], name)
            if new.shape != live.shape:
                raise ValueError(
                    f"The source of {name} has shape {tuple(new.shape)}, "
                    f"expected {tuple(live.shape)}"
                )
            A, B, share = compute_task_vector_factors(new, old, self.settings.lora_rank)
            if not len(A):
                continue
            A = project_rows(A.cpu().double(), bases.get(name)).float()
            self._factors[name] = A, B.cpu()
            self.retained_energy[name] = share

        if not self._factors:
            raise ValueError("The source and base weights are identical")
        expected = self.settings.weights_sha256
        if expected is not None and expected != digest.hexdigest():
            raise ValueError("The checkpoints differ from those pinned in the settings")
        if self.reproducible:
            self.settings.weights_sha256 = digest.hexdigest()

        model.apply_lora(self.settings.lora_rank)

    def suggest_parameters(self, ctx: Context, trial: Trial) -> TaskVectorParameters:
        return TaskVectorParameters(
            layer_start_fraction=trial.suggest_float("layer_start_fraction", 0.0, 0.5),
            layer_end_fraction=trial.suggest_float("layer_end_fraction", 0.5, 1.0),
            alpha=trial.suggest_float(
                "alpha", self.settings.min_alpha, self.settings.max_alpha
            ),
        )

    def modify_model(self, ctx: Context, parameters: TaskVectorParameters) -> None:
        if parameters.alpha == 0:
            return
        model = ctx.get_model()
        layers = _select_gated_layers(
            len(model.get_layers()),
            parameters.layer_start_fraction,
            parameters.layer_end_fraction,
        )
        for layer_index, _, _, name, module in residual_writers(model):
            if layer_index in layers and name in self._factors:
                A, B = self._factors[name]
                write_lora_update(
                    model,
                    name,
                    module,
                    A,
                    parameters.alpha * B,
                    preserve_row_magnitudes=self.settings.preserve_row_magnitudes,
                )

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        fast_path = model.reset_model()
        if not fast_path:
            model.apply_lora(self.settings.lora_rank)
