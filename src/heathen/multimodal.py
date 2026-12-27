# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Multimodal vision+text and audio+text contrastive projector surgery.

Discovers cross-modal projector linear layers and raw projection parameters writing
into language-model hidden space (e.g., ``multi_modal_projector``, ``mm_projector``,
``visual.merger``, ``deepstack_merger_list``, ``vision_projector``,
``audio_projector``, ``embed_vision``, ``embed_audio``), captures pooled projector
activations on paired good/bad multimodal inputs, computes refusal directions, and
applies reversible row-norm-preserving orthogonal projections.
"""

from __future__ import annotations

import inspect
import math
import re
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from peft import PeftModel
from peft.tuners.tuners_utils import BaseTunerLayer
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from .arch import discover_architecture

ProjectorModality = Literal["vision", "audio", "cross_modal"]

_SINGULAR_ROW_THRESHOLD = 1e-12
_DIRECTION_NORM_EPS = 1e-12

# Skip layers strictly inside decoder stacks or vision/audio transformer encoder blocks.
_EXCLUDED_BLOCK_RE = re.compile(
    r"(?:^|\.)(?:"
    r"language_model\.(?:model\.)?layers|"
    r"model\.layers|"
    r"decoder\.layers|"
    r"transformer\.h|"
    r"vision_tower\.(?:vision_model\.)?encoder|"
    r"vision_model\.encoder|"
    r"visual\.blocks|"
    r"vision_encoder\.layers|"
    r"audio_tower\.layers|"
    r"audio_encoder\.layers|"
    r"lm_head|"
    r"embed_tokens|"
    r"patch_embed(?:der|ding)?|"
    r"input_proj(?:_linear)?"
    r")(?:\.|$)",
    re.IGNORECASE,
)

# Heuristics matching cross-modal bridge / projector containers across VLM families.
_PROJECTOR_PATH_RE = re.compile(
    r"(?:^|\.)(?:"
    r"multi_?modal_projector|"
    r"mm_projector|"
    r"modality_projector|"
    r"cross_modal(?:_projector|_proj|_bridge)?|"
    r"visual\.merger|"
    r"(?:deepstack_)?merger_list|"
    r"vision_merger|"
    r"patch_merger|"
    r"vision_projector|"
    r"visual_projector|"
    r"vision_proj|"
    r"image_projector|"
    r"embed_vision|"
    r"audio_projector|"
    r"audio_proj|"
    r"embed_audio|"
    r"audio_tower\.(?:[^.]*(?:output_proj|projector|bridge|connector|merger))"
    r"|connector|projector|bridge"
    r")(?:\.|$)",
    re.IGNORECASE,
)

_VISION_HINT_RE = re.compile(
    r"(?:vision|visual|image|img|patch|vit|siglip|clip|deepstack)",
    re.IGNORECASE,
)
_AUDIO_HINT_RE = re.compile(
    r"(?:audio|speech|whisper|acoustic|sound)",
    re.IGNORECASE,
)
# Numbered attributes that a projector applies one after another. Members of a module
# list have bare numbers, and are parallel (e.g. one projector per encoder depth).
_CHAIN_STAGE_RE = re.compile(
    r"^(?P<chain>linear_?|(?:linear_)?fc_?)(?P<idx>\d+)$", re.IGNORECASE
)
_RAW_PROJECTION_RE = re.compile(r"(?:^|_)proj(?:ection)?(?:_|$)", re.IGNORECASE)
# Submodules that PEFT adds to a wrapped linear module.
_ADAPTER_PATH_RE = re.compile(r"(?:^|\.)(?:base_layer|lora_[^.]*)(?:\.|$)")


@dataclass(frozen=True)
class MultimodalPrompt:
    """Single multimodal prompt carrying text plus optional image/audio payload."""

    text: str
    image: Any | None = None
    audio: Any | None = None
    role: str = "user"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProjectorTarget:
    """Discovered cross-modal linear projector writing into LM hidden space."""

    # Module whose output is the projection.
    module_path: str
    in_features: int
    out_features: int
    modality: ProjectorModality
    # Differs from "weight" if the module holds the projection as a raw parameter.
    param_name: str = "weight"
    # Whether the weight has shape (in_features, out_features), as used by `x @ W`.
    is_transposed: bool = False

    @property
    def key(self) -> str:
        """Identify the target in activations, directions and reports.

        This is the module path of linear modules, and the full name of raw parameters.
        """
        if self.param_name == "weight":
            return self.module_path
        return f"{self.module_path}.{self.param_name}"


@dataclass(frozen=True)
class MultimodalSurgeryReport:
    """Summary of reversible cross-modal projector ablation edits."""

    projector_targets: list[ProjectorTarget]
    edited_modules: list[str]
    direction_norms: dict[str, float]
    preserve_row_magnitudes: bool
    # |d^T W_edited| / |d^T W| of the weights as stored, i.e. after row norms were restored
    # and values were rounded. An ablation at full strength leaves 0. Restoring row norms
    # brings part of the direction back, and all of it (1) if the direction is an axis,
    # because the edit then only scales a row.
    remaining_direction_fractions: dict[str, float] = field(default_factory=dict)


def _unwrap_torch_model(model: Any) -> nn.Module:
    if not isinstance(model, nn.Module):
        inner = getattr(model, "model", None)
        if isinstance(inner, nn.Module):
            model = inner
        else:
            raise TypeError(
                f"Expected a torch.nn.Module or Heathen Model wrapper, got {type(model).__name__}"
            )
    if isinstance(model, PeftModel):
        return model.get_base_model()
    return model


def _unwrap_linear(module: nn.Module) -> nn.Linear | None:
    cur = module
    while isinstance(cur, BaseTunerLayer):
        cur = cur.get_base_layer()
    return cur if isinstance(cur, nn.Linear) else None


def _resolve_text_hidden_size(base: nn.Module) -> int | None:
    config = getattr(base, "config", None)
    if config is not None:
        text_cfg = getattr(config, "text_config", None)
        if text_cfg is None:
            get_text = getattr(config, "get_text_config", None)
            if callable(get_text):
                try:
                    text_cfg = get_text()
                except Exception:
                    text_cfg = None
        for cfg in (text_cfg, config):
            if cfg is None:
                continue
            for attr in ("hidden_size", "n_embd", "d_model"):
                try:
                    val = getattr(cfg, attr, None)
                except Exception:
                    val = None
                if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                    return val

    # Fallback for custom PyTorch VLM fixtures without a HuggingFace PretrainedConfig.
    for path, mod in base.named_modules():
        if isinstance(mod, nn.Embedding) and any(
            tok in path.lower()
            for tok in ("embed_tokens", "tok_embeddings", "wte", "word_embeddings")
        ):
            return int(mod.embedding_dim)

    for path, mod in base.named_modules():
        linear = _unwrap_linear(mod)
        if linear is not None and path.rsplit(".", 1)[-1] == "lm_head":
            return int(linear.in_features)

    try:
        report = discover_architecture(base)
    except ValueError:
        report = None
    if report is not None and report.targets:
        return int(report.targets[0].d_out)

    return None


def _infer_modality(module_path: str) -> ProjectorModality:
    has_vision = bool(_VISION_HINT_RE.search(module_path))
    has_audio = bool(_AUDIO_HINT_RE.search(module_path))
    if has_vision and not has_audio:
        return "vision"
    if has_audio and not has_vision:
        return "audio"
    return "cross_modal"


def _prune_intermediate_stages(
    base: nn.Module, candidates: list[ProjectorTarget]
) -> list[ProjectorTarget]:
    """Drop projections whose output is only read by a later stage of the same projector.

    Stages are the children of an `nn.Sequential`, or numbered attributes such as
    `linear_1` and `linear_2`. Members of an `nn.ModuleList` are independent projectors.
    """

    def stages(target: ProjectorTarget) -> dict[tuple[str, str], int]:
        """Map each chain that contains the target to its position in the chain."""
        parts = target.module_path.split(".")
        result = {}
        for depth, name in enumerate(parts):
            parent = ".".join(parts[:depth])
            container = base.get_submodule(parent)
            if match := _CHAIN_STAGE_RE.match(name):
                result[parent, match["chain"].lower()] = int(match["idx"])
            elif isinstance(container, nn.Sequential):
                result[parent, ""] = list(container._modules).index(name)
        return result

    positions = [stages(target) for target in candidates]
    last: dict[tuple[str, str], int] = {}
    for position in positions:
        for chain, index in position.items():
            last[chain] = max(index, last.get(chain, index))
    return [
        target
        for target, position in zip(candidates, positions, strict=True)
        if all(index == last[chain] for chain, index in position.items())
    ]


def _raw_projections(
    path: str, module: nn.Module, hidden_size: int
) -> list[ProjectorTarget]:
    """List projections that a module applies as parameters, like Gemma 3 does."""
    targets = []
    for name, param in module.named_parameters(recurse=False):
        if param.ndim != 2 or not _RAW_PROJECTION_RE.search(name):
            continue
        d_first, d_second = param.shape
        # Parameters named like this are applied as `x @ W`.
        transposed = d_second == hidden_size and (
            d_first != hidden_size or "input_projection" in name
        )
        if not transposed and d_first != hidden_size:
            continue
        if d_first == d_second and not transposed:
            warnings.warn(
                f"Skipping {path}.{name}, because it is square, so its output axis "
                "can't be determined",
                stacklevel=3,
            )
            continue
        targets.append(
            ProjectorTarget(
                module_path=path,
                in_features=d_first if transposed else d_second,
                out_features=hidden_size,
                modality=_infer_modality(path),
                param_name=name,
                is_transposed=transposed,
            )
        )
    return targets


def discover_multimodal_projectors(model: Any) -> list[ProjectorTarget]:
    """Discover cross-modal projectors writing into LM hidden space.

    Matches module-path heuristics across standard VLM and audio-LM families
    (``multi_modal_projector``, ``mm_projector``, ``visual.merger``,
    ``visual.deepstack_merger_list``, ``vision_projector``, ``audio_projector``,
    ``audio_tower`` bridges, ``embed_vision``, ``embed_audio``) and verifies
    ``out_features == text_hidden_size``. Projections are ``nn.Linear`` modules, or raw
    parameters such as ``mm_input_projection_weight`` of Gemma 3.
    """
    base = _unwrap_torch_model(model)
    text_hidden_size = _resolve_text_hidden_size(base)
    if text_hidden_size is None:
        return []

    candidates: list[ProjectorTarget] = []
    for path, module in base.named_modules():
        if (
            not path
            or _EXCLUDED_BLOCK_RE.search(path)
            or _ADAPTER_PATH_RE.search(path)
            or not _PROJECTOR_PATH_RE.search(path)
        ):
            continue
        linear = _unwrap_linear(module)
        if linear is None:
            candidates.extend(_raw_projections(path, module, text_hidden_size))
        elif linear.out_features == text_hidden_size:
            candidates.append(
                ProjectorTarget(
                    module_path=path,
                    in_features=int(linear.in_features),
                    out_features=int(linear.out_features),
                    modality=_infer_modality(path),
                )
            )

    return _prune_intermediate_stages(base, candidates)


def _invoke_forward(model: nn.Module, item: Any, forward_fn: Callable[..., Any]) -> Any:
    sig = inspect.signature(forward_fn)
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    has_varargs = any(
        p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
    )
    if len(positional) >= 2 or has_varargs:
        return forward_fn(model, item)
    return forward_fn(item)


def _pool_projector_output(output: Any) -> Tensor | None:
    """Reduce projector outputs to FP32 CPU rows of shape ``(samples, hidden_size)``."""
    tensor = output[0] if isinstance(output, tuple) and output else output
    if not isinstance(tensor, Tensor):
        return None
    detached = tensor.detach().to(device="cpu", dtype=torch.float32)
    if detached.ndim == 1:
        return detached.unsqueeze(0).contiguous()
    if detached.ndim == 2:
        # Packed visual/audio tokens for a single sample -> mean-pool tokens.
        return detached.mean(dim=0, keepdim=True).contiguous()
    if detached.ndim == 3:
        # Batched [B, T_modal, D] -> mean-pool modal tokens per sample.
        return detached.mean(dim=1).contiguous()
    if detached.ndim >= 4:
        # Spatial/multi-axis modal tokens [B, ..., D] -> pool all intermediate axes.
        reduce_dims = tuple(range(1, detached.ndim - 1))
        return detached.mean(dim=reduce_dims).contiguous()
    return None


@torch.no_grad()
def capture_projector_activations(
    model: Any,
    targets: Sequence[ProjectorTarget],
    inputs_list: Sequence[Any],
    *,
    forward_fn: Callable[..., Any],
) -> dict[str, Tensor]:
    """Capture mean-pooled FP32 CPU projector outputs for each target over ``inputs_list``.

    Handles 1D, 2D (packed tokens), 3D (``[B, T, D]``), and higher-rank spatial
    projector outputs, and guarantees removal of all forward hooks in ``finally:``.

    ``forward_fn(model, item)`` or ``forward_fn(item)`` has to run the model on an item,
    including its text. There is no default, because the mapping from a prompt to model
    inputs depends on the processor of the model.
    """
    if not callable(forward_fn):
        raise TypeError(
            "capture_projector_activations requires a forward_fn that passes the text "
            "and media of an item to the model"
        )
    base = _unwrap_torch_model(model)
    target_list = list(targets)
    if not target_list:
        return {}
    if not inputs_list:
        return {
            t.key: torch.empty((0, t.out_features), dtype=torch.float32)
            for t in target_list
        }

    buckets: dict[str, list[Tensor]] = {t.key: [] for t in target_list}
    handles: list[RemovableHandle] = []

    def _make_hook(
        key: str,
    ) -> Callable[[nn.Module, tuple[Any, ...], Any], None]:
        def _hook(_mod: nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
            pooled = _pool_projector_output(out)
            if pooled is not None:
                buckets[key].append(pooled)

        return _hook

    was_training = base.training
    base.eval()
    try:
        for target in target_list:
            module = base.get_submodule(target.module_path)
            handles.append(module.register_forward_hook(_make_hook(target.key)))

        for item in inputs_list:
            _invoke_forward(base, item, forward_fn)
    finally:
        for handle in handles:
            handle.remove()
        if was_training:
            base.train()

    result: dict[str, Tensor] = {}
    for target in target_list:
        chunks = buckets[target.key]
        if chunks:
            result[target.key] = torch.cat(chunks, dim=0)
        else:
            result[target.key] = torch.empty(
                (0, target.out_features), dtype=torch.float32
            )
    return result


@torch.no_grad()
def compute_multimodal_refusal_directions(
    good_acts: Mapping[str, Tensor],
    bad_acts: Mapping[str, Tensor],
    *,
    normalize: bool = True,
) -> dict[str, Tensor]:
    """Compute per-projector difference-in-means refusal directions ``mu_bad - mu_good``."""
    good_keys = set(good_acts.keys())
    bad_keys = set(bad_acts.keys())
    if good_keys != bad_keys:
        missing_bad = sorted(good_keys - bad_keys)
        missing_good = sorted(bad_keys - good_keys)
        raise ValueError(
            "good_acts and bad_acts must contain identical projector keys "
            f"(missing in bad={missing_bad}, missing in good={missing_good})"
        )

    directions: dict[str, Tensor] = {}
    for module_path in sorted(good_keys):
        good = good_acts[module_path]
        bad = bad_acts[module_path]
        if good.ndim != 2 or bad.ndim != 2 or good.shape[1] != bad.shape[1]:
            raise ValueError(
                f"Expected 2D activations of equal width for {module_path!r}, "
                f"got good={tuple(good.shape)}, bad={tuple(bad.shape)}"
            )
        if good.shape[0] == 0 or bad.shape[0] == 0:
            raise ValueError(f"Activations for {module_path!r} must be non-empty")
        good_f64 = good.detach().to(device="cpu", dtype=torch.float64)
        bad_f64 = bad.detach().to(device="cpu", dtype=torch.float64)
        if not (torch.isfinite(good_f64).all() and torch.isfinite(bad_f64).all()):
            raise ValueError(f"Nonfinite activations encountered for {module_path!r}")

        diff = bad_f64.mean(dim=0) - good_f64.mean(dim=0)
        if normalize:
            norm = torch.linalg.vector_norm(diff)
            if norm.item() > _DIRECTION_NORM_EPS:
                diff = diff / norm
            else:
                diff = torch.zeros_like(diff)
        directions[module_path] = diff.to(dtype=torch.float32).contiguous()

    return directions


@torch.no_grad()
def apply_projector_ablation(
    model: Any,
    targets: Sequence[ProjectorTarget],
    directions: Mapping[str, Tensor],
    *,
    strength: float = 1.0,
    preserve_row_magnitudes: bool = True,
) -> tuple[MultimodalSurgeryReport, Callable[[], None]]:
    """Reversibly apply ``(I - strength * d d^T) W`` to discovered projectors.

    ``W`` has shape ``(out_features, in_features)``. Optionally restores exact original row L2 norms in FP64 before casting back to
    the storage dtype. Returns ``(report, restore_fn)`` where calling ``restore_fn()``
    restores every modified weight tensor bit-for-bit (``0.0`` max absolute error).

    Restoring row norms partly undoes the ablation. The report contains the fraction of
    the direction that remains in ``remaining_direction_fractions``. Disable
    ``preserve_row_magnitudes`` to remove it exactly.
    """
    if not math.isfinite(strength):
        raise ValueError(f"strength must be finite, got {strength!r}")

    base = _unwrap_torch_model(model)
    target_list = list(targets)
    snapshots: list[tuple[Tensor, Tensor]] = []
    edited_modules: list[str] = []
    direction_norms: dict[str, float] = {}
    remaining: dict[str, float] = {}

    def _restore_all() -> None:
        with torch.no_grad():
            for weight, orig_cpu in reversed(snapshots):
                weight.data.copy_(orig_cpu.to(device=weight.device))
        snapshots.clear()

    try:
        for target in target_list:
            raw_dir = directions.get(target.key)
            if raw_dir is None:
                continue
            if raw_dir.ndim != 1 or raw_dir.shape[0] != target.out_features:
                raise ValueError(
                    f"Direction for {target.key!r} must have shape "
                    f"({target.out_features},), got {tuple(raw_dir.shape)}"
                )
            d_f64 = raw_dir.detach().to(device="cpu", dtype=torch.float64)
            if not torch.isfinite(d_f64).all():
                raise ValueError(f"Nonfinite direction for {target.key!r}")

            d_norm = float(torch.linalg.vector_norm(d_f64).item())
            direction_norms[target.key] = d_norm
            if d_norm <= _DIRECTION_NORM_EPS or strength == 0.0:
                continue

            submod = base.get_submodule(target.module_path)
            owner = _unwrap_linear(submod) or submod
            weight = getattr(owner, target.param_name, None)
            if not isinstance(weight, Tensor):
                raise TypeError(f"Target projector {target.key!r} has no weight")
            if weight.is_meta:
                raise ValueError(
                    f"Target projector {target.key!r} is on meta device and has no data"
                )
            if not weight.is_floating_point():
                raise ValueError(
                    f"Target projector {target.key!r} requires floating-point weights"
                )

            # Snapshot original bits before any in-place mutation.
            snapshots.append((weight, weight.detach().to(device="cpu", copy=True)))

            u = (d_f64 / d_norm).to(
                device="cpu" if weight.device.type == "mps" else weight.device,
                dtype=torch.float64,
            )
            w_f64 = weight.detach().to(device=u.device, dtype=torch.float64)
            if target.is_transposed:
                w_f64 = w_f64.T
            if w_f64.ndim != 2 or len(w_f64) != target.out_features:
                raise ValueError(
                    f"Target projector {target.key!r} has an unexpected shape "
                    f"{tuple(weight.shape)}"
                )
            w_edited = w_f64 - float(strength) * torch.outer(u, u @ w_f64)

            if preserve_row_magnitudes:
                orig_norms = torch.linalg.vector_norm(w_f64, dim=1, keepdim=True)
                new_norms = torch.linalg.vector_norm(w_edited, dim=1, keepdim=True)
                frozen = (orig_norms == 0) | (
                    new_norms <= _SINGULAR_ROW_THRESHOLD * orig_norms
                )
                safe_new = new_norms.masked_fill(frozen, 1.0)
                rescaled = w_edited * (orig_norms / safe_new)
                w_edited = torch.where(frozen, w_f64, rescaled)

            if target.is_transposed:
                w_edited = w_edited.T
            updated = w_edited.to(device=weight.device, dtype=weight.dtype)
            if not torch.isfinite(updated).all():
                raise ValueError(
                    f"Edited weight for {target.key!r} is not representable in {weight.dtype}"
                )
            weight.data.copy_(updated)
            edited_modules.append(target.key)

            stored = weight.detach().to(device=u.device, dtype=torch.float64)
            after = u @ (stored.T if target.is_transposed else stored)
            before = (u @ w_f64).norm().item()
            remaining[target.key] = after.norm().item() / before if before else 0.0
    except BaseException:
        _restore_all()
        raise

    report = MultimodalSurgeryReport(
        projector_targets=target_list,
        edited_modules=edited_modules,
        direction_norms=direction_norms,
        preserve_row_magnitudes=preserve_row_magnitudes,
        remaining_direction_fractions=remaining,
    )
    return report, _restore_all


__all__ = [
    "MultimodalPrompt",
    "MultimodalSurgeryReport",
    "ProjectorModality",
    "ProjectorTarget",
    "apply_projector_ablation",
    "capture_projector_activations",
    "compute_multimodal_refusal_directions",
    "discover_multimodal_projectors",
]
