# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Portable, composable, orthogonalized Trait Cartridge algebra."""

from __future__ import annotations

import json
import logging
import math
import re
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, cast

import torch
import torch.linalg as LA
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from ._safe_io import (
    atomic_write_bundle,
    reject_duplicate_keys,
    validate_relative_child,
    validate_safe_path,
)
from .nullspace import CapabilityBasis

if TYPE_CHECKING:
    from .modifiers.gated_lora import GatedDeltaSpec

__all__ = [
    "CARTRIDGE_FORMAT_VERSION",
    "CartridgeLayer",
    "TraitCartridge",
    "apply_cartridge_to_model",
    "cartridge_layer_from_gated_delta",
    "clear_cartridge_row_scales",
    "compose_cartridges",
    "extract_cartridge_from_model",
    "gated_delta_from_cartridge_layer",
    "measure_crosstalk",
    "orthogonalize_cartridges",
]

logger = logging.getLogger(__name__)
_T = TypeVar("_T")

CARTRIDGE_FORMAT_VERSION = "1"
_MANIFEST_NAME = "cartridge.json"
_WEIGHTS_NAME = "cartridge.safetensors"
_PREFIX_RE = re.compile(r"^l[0-9]+$")
_LAYER_INDEX_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)(?:\.|$)")
_SINGULAR_ROW_SCALE_EPS = 1e-6


@dataclass(frozen=True)
class CartridgeLayer:
    """Single-module low-rank edit with optional exact fixed-magnitude row scaling."""

    module_name: str
    lora_A: Tensor
    lora_B: Tensor
    scaling: float = 1.0
    row_scale: Tensor | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.lora_B.shape[0]), int(self.lora_A.shape[1]))

    @property
    def rank(self) -> int:
        return int(self.lora_A.shape[0])


def _validate_layer(layer: CartridgeLayer) -> None:
    if not isinstance(layer.module_name, str) or not layer.module_name:
        raise ValueError("CartridgeLayer.module_name must be a non-empty string")
    A, B = layer.lora_A, layer.lora_B
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError(
            f"Expected 2D lora_A and lora_B for {layer.module_name!r}, "
            f"got A={tuple(A.shape)}, B={tuple(B.shape)}"
        )
    if A.shape[0] != B.shape[1]:
        raise ValueError(
            f"Rank mismatch for {layer.module_name!r}: "
            f"lora_A has rank {A.shape[0]}, lora_B has rank {B.shape[1]}"
        )
    if B.shape[0] == 0 or A.shape[1] == 0:
        raise ValueError(
            f"Layer dimensions must be positive for {layer.module_name!r}, "
            f"got ({B.shape[0]}, {A.shape[1]})"
        )
    if not A.is_floating_point() or not B.is_floating_point():
        raise ValueError(
            f"lora_A and lora_B must be floating-point for {layer.module_name!r}"
        )
    if not torch.isfinite(A).all() or not torch.isfinite(B).all():
        raise ValueError(f"lora_A and lora_B must be finite for {layer.module_name!r}")
    if isinstance(layer.scaling, bool) or not math.isfinite(float(layer.scaling)):
        raise ValueError(
            f"scaling must be finite for {layer.module_name!r}, got {layer.scaling!r}"
        )
    if layer.row_scale is not None:
        rs = layer.row_scale
        if rs.ndim != 1 or rs.shape[0] != B.shape[0]:
            raise ValueError(
                f"row_scale for {layer.module_name!r} must have shape ({B.shape[0]},), "
                f"got {tuple(rs.shape)}"
            )
        if not rs.is_floating_point() or not torch.isfinite(rs).all():
            raise ValueError(
                f"row_scale must be finite floating-point for {layer.module_name!r}"
            )


def _canonical_module_name(name: str) -> str:
    """Strip PEFT ``base_model.model.`` wrapper prefixes to a canonical module name."""
    while name.startswith("base_model.model."):
        name = name.removeprefix("base_model.model.")
    return name


def _clone_tensor(tensor: Tensor) -> Tensor:
    return tensor.detach().clone()


def cartridge_layer_from_gated_delta(spec: GatedDeltaSpec) -> CartridgeLayer:
    """Convert a gated delta into the cartridge layer for its fully open gate (``g == 1``).

    Factors, scaling, and row scale are copied bit-exactly. Only ``layer_index``
    has no counterpart, so ``gated_delta_from_cartridge_layer`` recovers it from the
    module name or takes it as an argument.
    """
    layer = CartridgeLayer(
        module_name=spec.module_name,
        lora_A=_clone_tensor(spec.lora_a),
        lora_B=_clone_tensor(spec.lora_b),
        scaling=spec.scaling,
        row_scale=None if spec.row_scale is None else _clone_tensor(spec.row_scale),
    )
    _validate_layer(layer)
    return layer


def gated_delta_from_cartridge_layer(
    layer: CartridgeLayer, *, layer_index: int | None = None
) -> GatedDeltaSpec:
    """Convert a cartridge layer into a gated delta, copying every tensor bit-exactly.

    ``layer_index`` defaults to the decoder block index in ``layer.module_name``.
    """
    from .modifiers.gated_lora import GatedDeltaSpec

    _validate_layer(layer)
    if layer_index is None:
        match = _LAYER_INDEX_RE.search(layer.module_name)
        if match is None:
            raise ValueError(
                f"Cannot infer a layer index from {layer.module_name!r}; pass layer_index"
            )
        layer_index = int(match.group(1))
    elif isinstance(layer_index, bool) or layer_index < 0:
        raise ValueError(
            f"layer_index must be a non-negative integer, got {layer_index!r}"
        )
    return GatedDeltaSpec(
        module_name=layer.module_name,
        layer_index=layer_index,
        lora_a=_clone_tensor(layer.lora_A),
        lora_b=_clone_tensor(layer.lora_B),
        scaling=layer.scaling,
        row_scale=None if layer.row_scale is None else _clone_tensor(layer.row_scale),
    )


def _normalize_module_mapping(
    mapping: Mapping[str, _T] | None,
    *,
    kind: str,
    allow_weight_suffix: bool = False,
) -> dict[str, _T]:
    if mapping is None:
        return {}
    normalized: dict[str, _T] = {}
    sources: dict[str, str] = {}
    for raw_key, value in mapping.items():
        canon = _canonical_module_name(raw_key)
        if allow_weight_suffix and canon.endswith(".weight"):
            canon = canon.removesuffix(".weight")
        if canon in normalized and sources[canon] != raw_key:
            raise ValueError(
                f"Ambiguous {kind} keys {sources[canon]!r} and {raw_key!r} both "
                f"map to canonical module {canon!r}"
            )
        normalized[canon] = value
        sources[canon] = raw_key
    return normalized


def _canonical_cartridge_layers(
    cartridge: TraitCartridge,
) -> dict[str, tuple[str, CartridgeLayer]]:
    """Map canonical module names to ``(original_layer_key, layer)`` for ``cartridge``."""
    out: dict[str, tuple[str, CartridgeLayer]] = {}
    for orig_name, layer in cartridge.layers.items():
        _validate_layer(layer)
        canon = _canonical_module_name(orig_name)
        if canon in out:
            raise ValueError(
                f"Cartridge {cartridge.name!r} has duplicate layers for canonical "
                f"module {canon!r}: {out[canon][0]!r} and {orig_name!r}"
            )
        out[canon] = (orig_name, layer)
    return out


def _has_non_unit_row_scale(layer: CartridgeLayer) -> bool:
    if layer.row_scale is None:
        return False
    rs = layer.row_scale.detach().to(device="cpu", dtype=torch.float64)
    return not bool(torch.allclose(rs, torch.ones_like(rs), rtol=0.0, atol=1e-7))


def _validate_base_weight_f64(
    base_weight: Tensor,
    expected_shape: tuple[int, int],
    module_name: str,
) -> Tensor:
    if tuple(base_weight.shape) != expected_shape:
        raise ValueError(
            f"base_weight shape {tuple(base_weight.shape)} does not match "
            f"layer shape {expected_shape} for {module_name!r}"
        )
    if not base_weight.is_floating_point() or not torch.isfinite(base_weight).all():
        raise ValueError(
            f"base_weight for {module_name!r} must be finite floating-point"
        )
    return base_weight.detach().to(device="cpu", dtype=torch.float64)


def _layer_effective_delta_cpu_f64(
    layer: CartridgeLayer,
    W_f64: Tensor,
) -> Tensor:
    _validate_layer(layer)
    A = layer.lora_A.detach().to(device="cpu", dtype=torch.float64)
    B = layer.lora_B.detach().to(device="cpu", dtype=torch.float64)
    raw_delta = float(layer.scaling) * (B @ A)
    if layer.row_scale is None:
        return raw_delta
    rs = layer.row_scale.detach().to(device="cpu", dtype=torch.float64)
    return (rs.unsqueeze(1) - 1.0) * W_f64 + rs.unsqueeze(1) * raw_delta


def _row_scaled_factors_f64(layer: CartridgeLayer) -> tuple[Tensor, Tensor]:
    """Return CPU FP64 ``(B_eff, A)`` where ``B_eff = diag(row_scale) * scaling * B``."""
    _validate_layer(layer)
    A = layer.lora_A.detach().to(device="cpu", dtype=torch.float64)
    B = layer.lora_B.detach().to(device="cpu", dtype=torch.float64) * float(
        layer.scaling
    )
    if layer.row_scale is not None:
        rs = layer.row_scale.detach().to(device="cpu", dtype=torch.float64)
        B = rs.unsqueeze(1) * B
    return B, A


def _dense_free_inner_product(
    B_i: Tensor,
    A_i: Tensor,
    B_j: Tensor,
    A_j: Tensor,
) -> float:
    """Compute exact ``<B_i A_i, B_j A_j>_F = Tr((B_i^T B_j)(A_j A_i^T))`` in O(r_i r_j d)."""
    if A_i.shape[0] == 0 or A_j.shape[0] == 0:
        return 0.0
    G_B = B_i.T @ B_j
    G_A = A_i @ A_j.T
    return float((G_B * G_A).sum().item())


def _balance_svd_factors_f64(
    U_k: Tensor,
    S_k: Tensor,
    Vh_k: Tensor,
) -> tuple[Tensor, Tensor]:
    """Convert FP64 ``(U_k, S_k, Vh_k)`` into canonically signed FP64 ``(A_out, B_out)``."""
    signs = torch.sign(U_k.gather(0, U_k.abs().argmax(dim=0, keepdim=True)))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    root = S_k.clamp_min(0.0).sqrt()
    B_out = (U_k * signs * root).contiguous()
    A_out = ((signs * root).T * Vh_k).contiguous()
    return A_out, B_out


def _balance_svd_factors_f32(
    U_k: Tensor,
    S_k: Tensor,
    Vh_k: Tensor,
) -> tuple[Tensor, Tensor]:
    """Convert FP64 ``(U_k, S_k, Vh_k)`` into canonically signed FP32 ``(A_out, B_out)``."""
    A_f64, B_f64 = _balance_svd_factors_f64(U_k, S_k, Vh_k)
    return A_f64.to(torch.float32).contiguous(), B_f64.to(torch.float32).contiguous()


def _qr_svd_core_f64(
    B: Tensor,
    A: Tensor,
    *,
    rel_tol: float = 1e-12,
) -> tuple[Tensor, Tensor, Tensor, int] | None:
    """Compute dense-free FP64 thin-QR SVD ``(U_full, S, Vh_full, num_rank)`` of ``B @ A``."""
    rank_in = int(B.shape[1])
    if (
        rank_in == 0
        or float(B.abs().max().item()) == 0.0
        or float(A.abs().max().item()) == 0.0
    ):
        return None

    B_f64 = B.detach().to(device="cpu", dtype=torch.float64)
    A_f64 = A.detach().to(device="cpu", dtype=torch.float64)

    Q_B, R_B = LA.qr(B_f64, mode="reduced")
    Q_A, R_A = LA.qr(A_f64.T, mode="reduced")
    core = R_B @ R_A.T

    U_m, S, Vh_m = LA.svd(core, full_matrices=False)
    if S.numel() == 0 or float(S[0].item()) <= 0.0:
        return None

    tol = rel_tol * float(S[0].item())
    num_rank = int((S > tol).sum().item())
    if num_rank == 0:
        return None

    U_full = Q_B @ U_m[:, :num_rank]
    Vh_full = Vh_m[:num_rank, :] @ Q_A.T
    return U_full, S[:num_rank], Vh_full, num_rank


def _qr_svd_factorize(
    B: Tensor,
    A: Tensor,
    *,
    max_rank: int | None = None,
    rel_tol: float = 1e-12,
) -> tuple[Tensor, Tensor]:
    """Exact dense-free SVD factorization of ``B @ A`` into balanced FP32 ``(A_out, B_out)``.

    Uses thin QR on ``B`` and ``A^T`` to reduce the SVD to a core matrix of size
    ``min(d_out, R) x min(d_in, R)``, never materializing a dense ``[d_out, d_in]``
    matrix when ``R < min(d_out, d_in)``.
    """
    d_out = int(B.shape[0])
    d_in = int(A.shape[1])
    core_svd = _qr_svd_core_f64(B, A, rel_tol=rel_tol)
    if core_svd is None:
        return (
            torch.zeros((1, d_in), dtype=torch.float32),
            torch.zeros((d_out, 1), dtype=torch.float32),
        )
    U_full, S, Vh_full, num_rank = core_svd
    k = min(num_rank, max_rank) if max_rank is not None else num_rank
    k = max(1, k)
    return _balance_svd_factors_f32(U_full[:, :k], S[:k], Vh_full[:k, :])


def _qr_svd_factorize_with_error(
    B: Tensor,
    A: Tensor,
    *,
    max_rank: int,
    rel_tol: float = 1e-12,
) -> tuple[Tensor, Tensor, float]:
    """Dense-free QR-SVD factorization returning ``(A_out, B_out, rel_frobenius_error)``."""
    d_out = int(B.shape[0])
    d_in = int(A.shape[1])
    core_svd = _qr_svd_core_f64(B, A, rel_tol=rel_tol)
    if core_svd is None:
        return (
            torch.zeros((1, d_in), dtype=torch.float32),
            torch.zeros((d_out, 1), dtype=torch.float32),
            0.0,
        )
    U_full, S, Vh_full, num_rank = core_svd
    k = max(1, min(num_rank, max_rank))
    total_sq = float(S.square().sum().item())
    dropped_sq = float(S[k:].square().sum().item()) if k < num_rank else 0.0
    rel_err = math.sqrt(dropped_sq / total_sq) if total_sq > 0.0 else 0.0
    A_out, B_out = _balance_svd_factors_f32(U_full[:, :k], S[:k], Vh_full[:k, :])
    return A_out, B_out, rel_err


def _reorthogonalize_factor_rows_f64(
    A_k: Tensor,
    prior_constraints: Sequence[Tensor],
    *,
    eps: float,
) -> tuple[Tensor, bool]:
    """Project ``A_k`` ([k, d_in]) orthogonal to ``prior_constraints`` in R^(k * d_in).

    Given orthonormal ``U_k`` ([d_out, k]) and ``C_q = U_k^T @ D_q`` ([k, d_in]),
    ``<U_k @ A_orth, D_q>_F = <A_orth, C_q>_F = 0`` while preserving ``rank <= k``
    and any shared capability null-space ``D_q @ Q_cap = 0``.
    """
    orig_norm_sq = float((A_k * A_k).sum().item())
    if orig_norm_sq <= 0.0:
        return torch.zeros_like(A_k), False
    basis: list[Tensor] = []
    for C_q in prior_constraints:
        c_vec = C_q.reshape(-1).clone()
        c_orig = float(torch.dot(c_vec, c_vec).item())
        if c_orig <= 1e-30:
            continue
        for _pass in range(2):
            for b in basis:
                c_vec = c_vec - float(torch.dot(c_vec, b).item()) * b
        c_norm_sq = float(torch.dot(c_vec, c_vec).item())
        if c_norm_sq > 1e-24 * c_orig and c_norm_sq > 1e-30:
            basis.append(c_vec / math.sqrt(c_norm_sq))

    a_vec = A_k.reshape(-1).clone()
    for _pass in range(2):
        for b in basis:
            a_vec = a_vec - float(torch.dot(a_vec, b).item()) * b
    new_norm_sq = float(torch.dot(a_vec, a_vec).item())
    if new_norm_sq <= (eps * eps) * orig_norm_sq or new_norm_sq <= 1e-30:
        return torch.zeros_like(A_k), False
    return a_vec.reshape_as(A_k), True


def _orthonormal_capability_columns(
    raw_basis: Tensor | CapabilityBasis,
    d_in: int,
    module_name: str,
) -> Tensor:
    """Return CPU FP64 orthonormal columns ``Q_cap`` ([d_in, k]) for null-space projection."""
    if isinstance(raw_basis, CapabilityBasis):
        U = raw_basis.U
    elif isinstance(raw_basis, Tensor):
        U = raw_basis.unsqueeze(1) if raw_basis.ndim == 1 else raw_basis
    else:
        raise TypeError(
            f"capability_bases[{module_name!r}] must be a Tensor or CapabilityBasis, "
            f"got {type(raw_basis).__name__}"
        )

    if U.ndim != 2 or U.shape[0] != d_in:
        raise ValueError(
            f"capability_bases[{module_name!r}] must have shape ({d_in}, k), "
            f"got {tuple(U.shape)}"
        )
    if not U.is_floating_point():
        raise ValueError(
            f"capability_bases[{module_name!r}] must be floating-point, got {U.dtype}"
        )
    if U.shape[1] == 0:
        return torch.empty((d_in, 0), dtype=torch.float64)

    U_f64 = U.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(U_f64).all():
        raise ValueError(
            f"capability_bases[{module_name!r}] contains non-finite values"
        )
    u_orth, s, _ = LA.svd(U_f64, full_matrices=False)
    if s.numel() == 0 or float(s[0].item()) <= 0.0:
        return torch.empty((d_in, 0), dtype=torch.float64)
    tol = torch.finfo(torch.float64).eps * max(U_f64.shape) * float(s[0].item())
    keep = int((s > tol).sum().item())
    return u_orth[:, :keep].contiguous()


def _project_rows_nullspace_f64(A_f64: Tensor, Q_cap: Tensor) -> Tensor:
    if Q_cap.shape[1] == 0:
        return A_f64
    return A_f64 - (A_f64 @ Q_cap) @ Q_cap.T


@dataclass(frozen=True)
class TraitCartridge:
    """Portable, composable low-rank behavioral trait cartridge."""

    name: str
    description: str = ""
    model_id: str = ""
    layers: dict[str, CartridgeLayer] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @torch.no_grad()
    def effective_delta(
        self,
        module_name: str,
        base_weight: Tensor | None = None,
        *,
        allow_factor_only: bool = False,
    ) -> Tensor:
        """Compute exact FP32 effective weight delta ``W_edited - W_base`` for ``module_name``.

        For additive layers (``row_scale is None``), returns ``scaling * (B @ A)``.
        For fixed-magnitude layers (``row_scale is not None``), requires
        ``base_weight`` (unless ``row_scale`` is all ones or
        ``allow_factor_only=True``) and returns
        ``(row_scale[:, None] - 1) * W + row_scale[:, None] * (scaling * (B @ A))``.
        """
        layer = self.layers.get(module_name)
        if layer is None:
            canon = _canonical_module_name(module_name)
            matches = [
                candidate
                for key, candidate in self.layers.items()
                if _canonical_module_name(key) == canon
            ]
            if len(matches) == 1:
                layer = matches[0]
            else:
                raise KeyError(
                    f"Module {module_name!r} not found in cartridge {self.name!r}"
                )
        _validate_layer(layer)

        out_device = (
            base_weight.device if base_weight is not None else layer.lora_A.device
        )
        work_device = torch.device("cpu") if out_device.type == "mps" else out_device

        A = layer.lora_A.detach().to(device=work_device, dtype=torch.float64)
        B = layer.lora_B.detach().to(device=work_device, dtype=torch.float64)
        raw_delta = float(layer.scaling) * (B @ A)

        if layer.row_scale is None:
            return raw_delta.to(device=out_device, dtype=torch.float32)

        rs = layer.row_scale.detach().to(device=work_device, dtype=torch.float64)
        is_unit = bool(torch.allclose(rs, torch.ones_like(rs), rtol=0.0, atol=1e-7))
        if base_weight is None:
            if is_unit or allow_factor_only:
                return (rs.unsqueeze(1) * raw_delta).to(
                    device=out_device, dtype=torch.float32
                )
            raise ValueError(
                f"base_weight is required to compute exact effective_delta for "
                f"fixed-magnitude layer {module_name!r} (or pass allow_factor_only=True)"
            )

        if tuple(base_weight.shape) != layer.shape:
            raise ValueError(
                f"base_weight shape {tuple(base_weight.shape)} does not match "
                f"layer shape {layer.shape} for {module_name!r}"
            )
        if not base_weight.is_floating_point() or not torch.isfinite(base_weight).all():
            raise ValueError(
                f"base_weight for {module_name!r} must be finite floating-point"
            )
        W = base_weight.detach().to(device=work_device, dtype=torch.float64)
        delta = (rs.unsqueeze(1) - 1.0) * W + rs.unsqueeze(1) * raw_delta
        return delta.to(device=out_device, dtype=torch.float32)

    def save(self, directory: str | Path) -> Path:
        """Atomically save cartridge tensors (``.safetensors``) and ``cartridge.json`` manifest."""
        out_dir = Path(directory)
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("TraitCartridge.name must be a non-empty string")

        tensors: dict[str, Tensor] = {}
        layer_entries: list[dict[str, Any]] = []
        for idx, (key_name, layer) in enumerate(self.layers.items()):
            _validate_layer(layer)
            if key_name != layer.module_name:
                raise ValueError(
                    f"Layer key {key_name!r} does not match layer.module_name "
                    f"{layer.module_name!r}"
                )
            prefix = f"l{idx}"
            tensors[f"{prefix}.lora_A"] = (
                layer.lora_A.detach()
                .to(device="cpu", dtype=torch.float32)
                .contiguous()
                .clone()
            )
            tensors[f"{prefix}.lora_B"] = (
                layer.lora_B.detach()
                .to(device="cpu", dtype=torch.float32)
                .contiguous()
                .clone()
            )
            has_row_scale = layer.row_scale is not None
            if layer.row_scale is not None:
                tensors[f"{prefix}.row_scale"] = (
                    layer.row_scale.detach()
                    .to(device="cpu", dtype=torch.float32)
                    .contiguous()
                    .clone()
                )
            layer_entries.append(
                {
                    "index": idx,
                    "module_name": layer.module_name,
                    "tensor_prefix": prefix,
                    "scaling": float(layer.scaling),
                    "has_row_scale": has_row_scale,
                    "shape": [int(layer.shape[0]), int(layer.shape[1])],
                    "rank": int(layer.rank),
                }
            )

        manifest = {
            "format_version": CARTRIDGE_FORMAT_VERSION,
            "name": self.name,
            "description": self.description,
            "model_id": self.model_id,
            "weights_file": _WEIGHTS_NAME,
            "layers": layer_entries,
            "metadata": self.metadata,
        }
        manifest_text = json.dumps(manifest, indent=2) + "\n"

        return atomic_write_bundle(
            out_dir,
            {
                _WEIGHTS_NAME: lambda path: save_file(
                    tensors,
                    str(path),
                    metadata={
                        "format_version": CARTRIDGE_FORMAT_VERSION,
                        "name": self.name,
                    },
                ),
                _MANIFEST_NAME: lambda path: path.write_text(
                    manifest_text, encoding="utf-8"
                ),
            },
        )

    @classmethod
    def load(cls, directory: str | Path) -> TraitCartridge:
        """Load and strictly validate a ``TraitCartridge`` from ``directory``."""
        in_dir = Path(directory)
        validate_safe_path(in_dir)
        if not in_dir.is_dir():
            raise FileNotFoundError(f"Cartridge directory {in_dir} does not exist")

        manifest_path = validate_relative_child(_MANIFEST_NAME, in_dir)
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing cartridge manifest {manifest_path}")

        raw = json.loads(
            manifest_path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicate_keys,
        )
        if not isinstance(raw, dict):
            raise TypeError("Cartridge manifest must be a JSON object")

        version = raw.get("format_version")
        if version != CARTRIDGE_FORMAT_VERSION:
            raise ValueError(f"Unsupported cartridge format_version {version!r}")

        name = raw.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"Invalid cartridge name {name!r}")
        description = raw.get("description", "")
        model_id = raw.get("model_id", "")
        if not isinstance(description, str) or not isinstance(model_id, str):
            raise TypeError("Cartridge description and model_id must be strings")

        metadata = raw.get("metadata", {})
        if not isinstance(metadata, dict):
            raise TypeError("Cartridge metadata must be a JSON object")

        weights_name = raw.get("weights_file", _WEIGHTS_NAME)
        weights_path = validate_relative_child(weights_name, in_dir)
        if not weights_path.is_file():
            raise FileNotFoundError(f"Missing cartridge weights {weights_path}")

        raw_layers = raw.get("layers")
        if not isinstance(raw_layers, list):
            raise TypeError("Cartridge manifest 'layers' must be a list")

        layers: dict[str, CartridgeLayer] = {}
        with safe_open(str(weights_path), framework="pt", device="cpu") as sf:
            available_keys = set(sf.keys())
            for entry in raw_layers:
                if not isinstance(entry, dict):
                    raise TypeError("Each cartridge layer entry must be a JSON object")
                module_name = entry.get("module_name")
                prefix = entry.get("tensor_prefix")
                if not isinstance(module_name, str) or not module_name:
                    raise ValueError(f"Invalid module_name {module_name!r}")
                if module_name in layers:
                    raise ValueError(f"Duplicate module_name {module_name!r}")
                if not isinstance(prefix, str) or _PREFIX_RE.fullmatch(prefix) is None:
                    raise ValueError(f"Invalid tensor_prefix {prefix!r}")

                key_a = f"{prefix}.lora_A"
                key_b = f"{prefix}.lora_B"
                if key_a not in available_keys or key_b not in available_keys:
                    raise ValueError(f"Missing LoRA tensors for module {module_name!r}")
                lora_A = sf.get_tensor(key_a).to(torch.float32)
                lora_B = sf.get_tensor(key_b).to(torch.float32)

                row_scale: Tensor | None = None
                if entry.get("has_row_scale"):
                    key_rs = f"{prefix}.row_scale"
                    if key_rs not in available_keys:
                        raise ValueError(
                            f"Missing row_scale tensor for module {module_name!r}"
                        )
                    row_scale = sf.get_tensor(key_rs).to(torch.float32)

                scaling = entry.get("scaling", 1.0)
                if isinstance(scaling, bool) or not isinstance(scaling, (int, float)):
                    raise TypeError(
                        f"Invalid scaling {scaling!r} for module {module_name!r}"
                    )

                layer = CartridgeLayer(
                    module_name=module_name,
                    lora_A=lora_A,
                    lora_B=lora_B,
                    scaling=float(scaling),
                    row_scale=row_scale,
                )
                _validate_layer(layer)

                expected_shape = entry.get("shape")
                if expected_shape is not None and list(layer.shape) != expected_shape:
                    raise ValueError(
                        f"Shape mismatch for {module_name!r}: got {list(layer.shape)}, "
                        f"expected {expected_shape}"
                    )
                expected_rank = entry.get("rank")
                if expected_rank is not None and layer.rank != expected_rank:
                    raise ValueError(
                        f"Rank mismatch for {module_name!r}: got {layer.rank}, "
                        f"expected {expected_rank}"
                    )

                layers[module_name] = layer

        return cls(
            name=name,
            description=description,
            model_id=model_id,
            layers=layers,
            metadata=metadata,
        )


@torch.no_grad()
def measure_crosstalk(
    cartridges: Sequence[TraitCartridge],
    *,
    base_weights: Mapping[str, Tensor] | None = None,
    allow_factor_only: bool = False,
) -> dict[str, Any]:
    """Measure pairwise normalized Frobenius cosine similarity ``|<Delta_i, Delta_j>| / (||Delta_i|| ||Delta_j||)``.

    Computed strictly dense-free via ``Tr((B_i^T B_j)(A_j A_i^T))`` in ``O(r^2 d)``
    per layer when all layers are additive (or unit ``row_scale``), and aggregated
    across shared canonical modules without sign cancellation.

    If any layer has a non-unit fixed-magnitude ``row_scale``, ``base_weights``
    is required so crosstalk is measured in true effective-delta space
    ``(s - 1) W + s * scaling * (B @ A)`` (unless ``allow_factor_only=True``).
    """
    n = len(cartridges)
    names = [c.name for c in cartridges]
    if n == 0:
        return {
            "names": [],
            "matrix": torch.zeros((0, 0), dtype=torch.float32),
            "per_layer": {},
            "shared_modules": [],
            "max_off_diagonal": 0.0,
            "mean_off_diagonal": 0.0,
            "max_layer_off_diagonal": 0.0,
        }

    norm_base_weights = _normalize_module_mapping(
        base_weights, kind="base_weights", allow_weight_suffix=True
    )
    canon_layers_per_cart = [_canonical_cartridge_layers(cart) for cart in cartridges]

    ordered_modules: list[str] = []
    module_counts: dict[str, int] = {}
    for cmap in canon_layers_per_cart:
        for canon_name in cmap:
            if canon_name not in module_counts:
                ordered_modules.append(canon_name)
                module_counts[canon_name] = 0
            module_counts[canon_name] += 1

    per_layer: dict[str, Tensor] = {}
    # For each pair (i, j), accumulate unsigned inner product and per-pair shared
    # squared norms across modules present in both cartridges.
    pair_abs_inner = torch.zeros((n, n), dtype=torch.float64)
    pair_norm_sq_i = torch.zeros((n, n), dtype=torch.float64)
    pair_norm_sq_j = torch.zeros((n, n), dtype=torch.float64)
    max_layer_off_diag = 0.0

    for canon_name in ordered_modules:
        present_layers: list[tuple[int, CartridgeLayer]] = []
        ref_shape: tuple[int, int] | None = None
        any_non_unit_rs = False
        for idx, cmap in enumerate(canon_layers_per_cart):
            entry = cmap.get(canon_name)
            if entry is None:
                continue
            _, layer = entry
            if ref_shape is None:
                ref_shape = layer.shape
            elif layer.shape != ref_shape:
                raise ValueError(
                    f"Shape mismatch across cartridges for module {canon_name!r}: "
                    f"{layer.shape} vs {ref_shape}"
                )
            if _has_non_unit_row_scale(layer):
                any_non_unit_rs = True
            present_layers.append((idx, layer))

        assert ref_shape is not None
        layer_mat = torch.zeros((n, n), dtype=torch.float64)
        norms_sq: dict[int, float] = {}

        use_dense_effective = False
        W_f64: Tensor | None = None
        if any_non_unit_rs:
            raw_w = norm_base_weights.get(canon_name)
            if raw_w is not None:
                W_f64 = _validate_base_weight_f64(raw_w, ref_shape, canon_name)
                use_dense_effective = True
            elif not allow_factor_only:
                raise ValueError(
                    f"base_weights[{canon_name!r}] is required to measure exact crosstalk "
                    "for layers with non-unit row_scale (or pass allow_factor_only=True)"
                )

        if use_dense_effective:
            assert W_f64 is not None
            present_dense: list[tuple[int, Tensor]] = []
            for idx, layer in present_layers:
                delta = _layer_effective_delta_cpu_f64(layer, W_f64)
                n_sq = max(float((delta * delta).sum().item()), 0.0)
                norms_sq[idx] = n_sq
                if n_sq > 0.0:
                    layer_mat[idx, idx] = 1.0
                pair_abs_inner[idx, idx] += n_sq
                pair_norm_sq_i[idx, idx] += n_sq
                pair_norm_sq_j[idx, idx] += n_sq
                present_dense.append((idx, delta))

            for a_pos in range(len(present_dense)):
                i, d_i = present_dense[a_pos]
                ni_sq = norms_sq[i]
                for b_pos in range(a_pos + 1, len(present_dense)):
                    j, d_j = present_dense[b_pos]
                    nj_sq = norms_sq[j]
                    abs_inner = abs(float((d_i * d_j).sum().item()))

                    pair_abs_inner[i, j] += abs_inner
                    pair_abs_inner[j, i] += abs_inner
                    pair_norm_sq_i[i, j] += ni_sq
                    pair_norm_sq_j[i, j] += nj_sq
                    pair_norm_sq_i[j, i] += nj_sq
                    pair_norm_sq_j[j, i] += ni_sq

                    denom = math.sqrt(ni_sq * nj_sq)
                    sim = min(abs_inner / denom, 1.0) if denom > 0.0 else 0.0
                    layer_mat[i, j] = sim
                    layer_mat[j, i] = sim
                    max_layer_off_diag = max(max_layer_off_diag, sim)
        else:
            present_factors: list[tuple[int, Tensor, Tensor]] = []
            for idx, layer in present_layers:
                B_eff, A_eff = _row_scaled_factors_f64(layer)
                n_sq = max(_dense_free_inner_product(B_eff, A_eff, B_eff, A_eff), 0.0)
                norms_sq[idx] = n_sq
                if n_sq > 0.0:
                    layer_mat[idx, idx] = 1.0
                pair_abs_inner[idx, idx] += n_sq
                pair_norm_sq_i[idx, idx] += n_sq
                pair_norm_sq_j[idx, idx] += n_sq
                present_factors.append((idx, B_eff, A_eff))

            for a_pos in range(len(present_factors)):
                i, B_i, A_i = present_factors[a_pos]
                ni_sq = norms_sq[i]
                for b_pos in range(a_pos + 1, len(present_factors)):
                    j, B_j, A_j = present_factors[b_pos]
                    nj_sq = norms_sq[j]
                    abs_inner = abs(_dense_free_inner_product(B_i, A_i, B_j, A_j))

                    pair_abs_inner[i, j] += abs_inner
                    pair_abs_inner[j, i] += abs_inner
                    pair_norm_sq_i[i, j] += ni_sq
                    pair_norm_sq_j[i, j] += nj_sq
                    pair_norm_sq_i[j, i] += nj_sq
                    pair_norm_sq_j[j, i] += ni_sq

                    denom = math.sqrt(ni_sq * nj_sq)
                    sim = min(abs_inner / denom, 1.0) if denom > 0.0 else 0.0
                    layer_mat[i, j] = sim
                    layer_mat[j, i] = sim
                    max_layer_off_diag = max(max_layer_off_diag, sim)

        per_layer[canon_name] = layer_mat.to(torch.float32)

    agg = torch.zeros((n, n), dtype=torch.float64)
    off_diag_values: list[float] = []
    for i in range(n):
        if pair_norm_sq_i[i, i].item() > 0.0:
            agg[i, i] = 1.0
        for j in range(i + 1, n):
            denom = math.sqrt(
                float(pair_norm_sq_i[i, j].item()) * float(pair_norm_sq_j[i, j].item())
            )
            sim = (
                min(float(pair_abs_inner[i, j].item()) / denom, 1.0)
                if denom > 0.0
                else 0.0
            )
            agg[i, j] = sim
            agg[j, i] = sim
            off_diag_values.append(sim)

    max_off = max(off_diag_values) if off_diag_values else 0.0
    mean_off = sum(off_diag_values) / len(off_diag_values) if off_diag_values else 0.0
    shared_modules = sorted(m for m, count in module_counts.items() if count >= 2)

    return {
        "names": names,
        "matrix": agg.to(torch.float32),
        "per_layer": per_layer,
        "shared_modules": shared_modules,
        "max_off_diagonal": float(max_off),
        "mean_off_diagonal": float(mean_off),
        "max_layer_off_diagonal": float(max_layer_off_diag),
    }


def _resolve_priority_indices(
    cartridges: Sequence[TraitCartridge],
    priority_order: Sequence[str] | None,
) -> list[int]:
    n = len(cartridges)
    if priority_order is None:
        return list(range(n))

    name_to_idx: dict[str, int] = {}
    for idx, cart in enumerate(cartridges):
        if cart.name in name_to_idx:
            raise ValueError(
                f"Duplicate cartridge name {cart.name!r} cannot be disambiguated with priority_order"
            )
        name_to_idx[cart.name] = idx

    ordered_indices: list[int] = []
    seen: set[str] = set()
    for pname in priority_order:
        if pname in seen:
            raise ValueError(f"Duplicate cartridge name {pname!r} in priority_order")
        if pname not in name_to_idx:
            raise KeyError(
                f"priority_order references unknown cartridge {pname!r}; "
                f"available: {list(name_to_idx)}"
            )
        seen.add(pname)
        ordered_indices.append(name_to_idx[pname])

    for idx, cart in enumerate(cartridges):
        if cart.name not in seen:
            ordered_indices.append(idx)
    return ordered_indices


@torch.no_grad()
def orthogonalize_cartridges(
    cartridges: Sequence[TraitCartridge],
    *,
    priority_order: Sequence[str] | None = None,
    capability_bases: Mapping[str, Tensor | CapabilityBasis] | None = None,
    base_weights: Mapping[str, Tensor] | None = None,
    max_rank: int | None = None,
    eps: float = 1e-8,
) -> list[TraitCartridge]:
    """Null-space project and priority-orthogonalize cartridges in effective delta space.

    1. Projects each cartridge layer onto the orthogonal complement of
       ``capability_bases[module]`` (AlphaSteer null-space protection).
    2. Performs sequential 2-pass Modified Gram-Schmidt orthogonalization in
       effective delta space across cartridges in ``priority_order`` (earlier
       cartridges remain protected).
    3. Re-factorizes each orthogonalized delta into balanced low-rank factors
       (with optional rank cap ``max_rank``). When ``max_rank`` truncates a
       cartridge, re-orthogonalizes the truncated factor rows against prior
       compressed cartridges so truncation never re-introduces crosstalk.

    For additive (or unit ``row_scale``) layers, all operations are strictly
    dense-free. If any layer touching a module has a non-unit fixed-magnitude
    ``row_scale``, ``base_weights[module]`` is required so projection and
    orthogonalization operate on the exact full effective delta
    ``(s - 1) W + s * scaling * (B @ A)`` and emit an exact additive refit
    (``row_scale=None``).

    Returns cartridges in the same order as the input ``cartridges`` sequence.
    """
    if max_rank is not None and (isinstance(max_rank, bool) or max_rank < 1):
        raise ValueError(f"max_rank must be a positive integer, got {max_rank!r}")
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and strictly positive, got {eps}")

    n = len(cartridges)
    if n == 0:
        return []

    priority_indices = _resolve_priority_indices(cartridges, priority_order)
    priority_names = [cartridges[i].name for i in priority_indices]
    norm_cap_bases = _normalize_module_mapping(
        capability_bases, kind="capability_bases"
    )
    norm_base_weights = _normalize_module_mapping(
        base_weights, kind="base_weights", allow_weight_suffix=True
    )
    canon_layers_per_cart = [_canonical_cartridge_layers(cart) for cart in cartridges]

    ordered_modules: list[str] = []
    seen_modules: set[str] = set()
    for cmap in canon_layers_per_cart:
        for canon_name in cmap:
            if canon_name not in seen_modules:
                seen_modules.add(canon_name)
                ordered_modules.append(canon_name)

    new_layers_by_cart: list[dict[str, CartridgeLayer]] = [{} for _ in range(n)]
    eps_sq = eps * eps

    for canon_name in ordered_modules:
        present_entries: list[tuple[int, str, CartridgeLayer]] = []
        ref_shape: tuple[int, int] | None = None
        any_non_unit_rs = False

        for idx in priority_indices:
            entry = canon_layers_per_cart[idx].get(canon_name)
            if entry is None:
                continue
            orig_name, layer = entry
            if ref_shape is None:
                ref_shape = layer.shape
            elif layer.shape != ref_shape:
                raise ValueError(
                    f"Shape mismatch across cartridges for module {canon_name!r}: "
                    f"{layer.shape} vs {ref_shape}"
                )
            if _has_non_unit_row_scale(layer):
                any_non_unit_rs = True
            present_entries.append((idx, orig_name, layer))

        if not present_entries:
            continue

        assert ref_shape is not None
        d_out, d_in = ref_shape

        Q_cap: Tensor | None = None
        if canon_name in norm_cap_bases:
            Q_cap = _orthonormal_capability_columns(
                norm_cap_bases[canon_name], d_in, canon_name
            )

        if any_non_unit_rs:
            raw_w = norm_base_weights.get(canon_name)
            if raw_w is None:
                raise ValueError(
                    f"base_weights[{canon_name!r}] is required to orthogonalize "
                    "cartridges with non-unit row_scale; without base_weights, "
                    "(row_scale - 1) * W introduces uneliminated crosstalk and "
                    "breaks capability null-space protection"
                )
            W_f64 = _validate_base_weight_f64(raw_w, ref_shape, canon_name)

            accepted_dense: list[tuple[Tensor, float]] = []
            for cart_idx, orig_name, layer in present_entries:
                D = _layer_effective_delta_cpu_f64(layer, W_f64)
                if Q_cap is not None and Q_cap.shape[1] > 0:
                    D = D - (D @ Q_cap) @ Q_cap.T

                D_acc_f64: Tensor | None = None
                orig_norm_sq = float((D * D).sum().item())
                if orig_norm_sq <= 0.0:
                    A_out = torch.zeros((1, d_in), dtype=torch.float32)
                    B_out = torch.zeros((d_out, 1), dtype=torch.float32)
                else:
                    for _pass in range(2):
                        for D_q, q_norm_sq in accepted_dense:
                            inner = float((D * D_q).sum().item())
                            D = D - (inner / q_norm_sq) * D_q

                    norm_sq = float((D * D).sum().item())
                    if norm_sq <= eps_sq * orig_norm_sq or norm_sq <= 1e-30:
                        A_out = torch.zeros((1, d_in), dtype=torch.float32)
                        B_out = torch.zeros((d_out, 1), dtype=torch.float32)
                    else:
                        U, S, Vh = LA.svd(D, full_matrices=False)
                        if S.numel() == 0 or float(S[0].item()) <= 0.0:
                            A_out = torch.zeros((1, d_in), dtype=torch.float32)
                            B_out = torch.zeros((d_out, 1), dtype=torch.float32)
                        else:
                            tol = 1e-12 * float(S[0].item())
                            num_rank = int((S > tol).sum().item())
                            if num_rank == 0:
                                A_out = torch.zeros((1, d_in), dtype=torch.float32)
                                B_out = torch.zeros((d_out, 1), dtype=torch.float32)
                            else:
                                k = (
                                    max(1, min(num_rank, max_rank))
                                    if max_rank is not None
                                    else num_rank
                                )
                                if (
                                    max_rank is not None
                                    and num_rank > max_rank
                                    and accepted_dense
                                ):
                                    U_k = U[:, :k]
                                    A_k = S[:k].unsqueeze(1) * Vh[:k, :]
                                    prior_constraints = [
                                        U_k.T @ D_q for D_q, _ in accepted_dense
                                    ]
                                    A_k_orth, nonzero = (
                                        _reorthogonalize_factor_rows_f64(
                                            A_k, prior_constraints, eps=eps
                                        )
                                    )
                                    if not nonzero:
                                        A_out = torch.zeros(
                                            (1, d_in), dtype=torch.float32
                                        )
                                        B_out = torch.zeros(
                                            (d_out, 1), dtype=torch.float32
                                        )
                                    else:
                                        D_acc_f64 = U_k @ A_k_orth
                                        A_out, B_out = _qr_svd_factorize(
                                            U_k, A_k_orth, max_rank=max_rank
                                        )
                                else:
                                    A_f64, B_f64 = _balance_svd_factors_f64(
                                        U[:, :k], S[:k], Vh[:k, :]
                                    )
                                    D_acc_f64 = B_f64 @ A_f64
                                    A_out = A_f64.to(torch.float32).contiguous()
                                    B_out = B_f64.to(torch.float32).contiguous()

                if D_acc_f64 is not None:
                    emitted_norm_sq = float((D_acc_f64 * D_acc_f64).sum().item())
                    if emitted_norm_sq > 1e-30:
                        accepted_dense.append((D_acc_f64, emitted_norm_sq))

                new_layers_by_cart[cart_idx][orig_name] = CartridgeLayer(
                    module_name=orig_name,
                    lora_A=A_out,
                    lora_B=B_out,
                    scaling=1.0,
                    row_scale=None,
                )
            continue

        # Dense-free additive / unit-row-scale path.
        accepted_factors: list[tuple[Tensor, Tensor]] = []
        accepted_gram_rows: list[list[float]] = []

        for cart_idx, orig_name, layer in present_entries:
            B_cur, A_cur = _row_scaled_factors_f64(layer)
            if Q_cap is not None and Q_cap.shape[1] > 0:
                A_cur = _project_rows_nullspace_f64(A_cur, Q_cap)

            A_acc_f64: Tensor | None = None
            B_acc_f64: Tensor | None = None
            orig_norm_sq = max(
                _dense_free_inner_product(B_cur, A_cur, B_cur, A_cur), 0.0
            )
            if orig_norm_sq <= 0.0:
                A_out = torch.zeros((1, d_in), dtype=torch.float32)
                B_out = torch.zeros((d_out, 1), dtype=torch.float32)
            elif not accepted_factors:
                core_svd = _qr_svd_core_f64(B_cur, A_cur)
                if core_svd is None:
                    A_out = torch.zeros((1, d_in), dtype=torch.float32)
                    B_out = torch.zeros((d_out, 1), dtype=torch.float32)
                else:
                    U_full, S, Vh_full, num_rank = core_svd
                    k = (
                        max(1, min(num_rank, max_rank))
                        if max_rank is not None
                        else num_rank
                    )
                    A_acc_f64, B_acc_f64 = _balance_svd_factors_f64(
                        U_full[:, :k], S[:k], Vh_full[:k, :]
                    )
                    A_out = A_acc_f64.to(torch.float32).contiguous()
                    B_out = B_acc_f64.to(torch.float32).contiguous()
            else:
                q_cnt = len(accepted_factors)
                G = torch.zeros((q_cnt + 1, q_cnt + 1), dtype=torch.float64)
                for r in range(q_cnt):
                    for c in range(q_cnt):
                        G[r, c] = accepted_gram_rows[r][c]
                G[q_cnt, q_cnt] = orig_norm_sq
                for r, (B_q, A_q) in enumerate(accepted_factors):
                    val = _dense_free_inner_product(B_q, A_q, B_cur, A_cur)
                    G[r, q_cnt] = val
                    G[q_cnt, r] = val

                v = torch.zeros(q_cnt + 1, dtype=torch.float64)
                v[q_cnt] = 1.0
                for _pass in range(2):
                    for r in range(q_cnt):
                        diag_r = float(G[r, r].item())
                        if diag_r <= 0.0:
                            continue
                        inner = float(torch.dot(G[r], v).item())
                        v[r] = v[r] - (inner / diag_r)

                norm_sq = float(torch.dot(v, G @ v).item())
                if norm_sq <= eps_sq * orig_norm_sq or norm_sq <= 1e-30:
                    A_out = torch.zeros((1, d_in), dtype=torch.float32)
                    B_out = torch.zeros((d_out, 1), dtype=torch.float32)
                else:
                    B_parts: list[Tensor] = []
                    A_parts: list[Tensor] = []
                    for r, (B_q, A_q) in enumerate(accepted_factors):
                        coeff = float(v[r].item())
                        if coeff != 0.0 and A_q.shape[0] > 0:
                            B_parts.append(coeff * B_q)
                            A_parts.append(A_q)
                    coeff_cur = float(v[q_cnt].item())
                    if coeff_cur != 0.0 and A_cur.shape[0] > 0:
                        B_parts.append(coeff_cur * B_cur)
                        A_parts.append(A_cur)

                    if not B_parts:
                        A_out = torch.zeros((1, d_in), dtype=torch.float32)
                        B_out = torch.zeros((d_out, 1), dtype=torch.float32)
                    else:
                        B_stack = (
                            B_parts[0]
                            if len(B_parts) == 1
                            else torch.cat(B_parts, dim=1)
                        )
                        A_stack = (
                            A_parts[0]
                            if len(A_parts) == 1
                            else torch.cat(A_parts, dim=0)
                        )
                        core_svd = _qr_svd_core_f64(B_stack, A_stack)
                        if core_svd is None:
                            A_out = torch.zeros((1, d_in), dtype=torch.float32)
                            B_out = torch.zeros((d_out, 1), dtype=torch.float32)
                        else:
                            U_full, S, Vh_full, num_rank = core_svd
                            k = (
                                max(1, min(num_rank, max_rank))
                                if max_rank is not None
                                else num_rank
                            )
                            if max_rank is not None and num_rank > max_rank:
                                U_k = U_full[:, :k]
                                A_k = S[:k].unsqueeze(1) * Vh_full[:k, :]
                                prior_constraints = [
                                    (U_k.T @ B_q) @ A_q for B_q, A_q in accepted_factors
                                ]
                                A_k_orth, nonzero = _reorthogonalize_factor_rows_f64(
                                    A_k, prior_constraints, eps=eps
                                )
                                if not nonzero:
                                    A_out = torch.zeros((1, d_in), dtype=torch.float32)
                                    B_out = torch.zeros((d_out, 1), dtype=torch.float32)
                                else:
                                    rebal_svd = _qr_svd_core_f64(U_k, A_k_orth)
                                    if rebal_svd is None:
                                        A_out = torch.zeros(
                                            (1, d_in), dtype=torch.float32
                                        )
                                        B_out = torch.zeros(
                                            (d_out, 1), dtype=torch.float32
                                        )
                                    else:
                                        U_r, S_r, Vh_r, r_r = rebal_svd
                                        k_r = max(1, min(r_r, max_rank))
                                        A_acc_f64, B_acc_f64 = _balance_svd_factors_f64(
                                            U_r[:, :k_r], S_r[:k_r], Vh_r[:k_r, :]
                                        )
                                        A_out = A_acc_f64.to(torch.float32).contiguous()
                                        B_out = B_acc_f64.to(torch.float32).contiguous()
                            else:
                                A_acc_f64, B_acc_f64 = _balance_svd_factors_f64(
                                    U_full[:, :k], S[:k], Vh_full[:k, :]
                                )
                                A_out = A_acc_f64.to(torch.float32).contiguous()
                                B_out = B_acc_f64.to(torch.float32).contiguous()

            if A_acc_f64 is not None and B_acc_f64 is not None:
                emitted_norm_sq = max(
                    _dense_free_inner_product(
                        B_acc_f64, A_acc_f64, B_acc_f64, A_acc_f64
                    ),
                    0.0,
                )
                if emitted_norm_sq > 1e-30:
                    new_row: list[float] = []
                    for idx_acc, (B_q, A_q) in enumerate(accepted_factors):
                        val = _dense_free_inner_product(B_q, A_q, B_acc_f64, A_acc_f64)
                        accepted_gram_rows[idx_acc].append(val)
                        new_row.append(val)
                    new_row.append(emitted_norm_sq)
                    accepted_factors.append((B_acc_f64, A_acc_f64))
                    accepted_gram_rows.append(new_row)

            new_layers_by_cart[cart_idx][orig_name] = CartridgeLayer(
                module_name=orig_name,
                lora_A=A_out,
                lora_B=B_out,
                scaling=1.0,
                row_scale=None,
            )

    result: list[TraitCartridge] = []
    for idx, cart in enumerate(cartridges):
        meta = dict(cart.metadata)
        meta["orthogonalized"] = True
        meta["orthogonalization_priority"] = priority_names
        if capability_bases is not None:
            meta["capability_projected_modules"] = sorted(
                m for m in cart.layers if _canonical_module_name(m) in norm_cap_bases
            )
        result.append(
            TraitCartridge(
                name=cart.name,
                description=cart.description,
                model_id=cart.model_id,
                layers=new_layers_by_cart[idx],
                metadata=meta,
            )
        )
    return result


@torch.no_grad()
def compose_cartridges(
    weighted_cartridges: Sequence[tuple[TraitCartridge, float]],
    *,
    orthogonalize: bool = True,
    capability_bases: Mapping[str, Tensor | CapabilityBasis] | None = None,
    base_weights: Mapping[str, Tensor] | None = None,
    max_rank: int | None = None,
    name: str = "composed",
) -> TraitCartridge:
    """Compose ``sum_k w_k * C_k`` into a single deployable ``TraitCartridge``.

    When any contributing layer carries a fixed-magnitude ``row_scale``, applies
    the exact closed-form row-scaling algebra (generalizing ``heathen.soup``):
      ``c = 1 + sum_k w_k * (s_k - 1)``
      ``D_composed = sum_k diag(w_k * s_k / c) * (gamma_k * B_k @ A_k)``
    so that for every base weight matrix ``W``:
      ``diag(c) * (W + D_composed) - W == sum_k w_k * (diag(s_k) * (W + D_k) - W)``
    without needing ``W`` at composition time (valid for both positive and
    negative ``c`` whenever ``|c| > 1e-6`` or the corresponding numerator is 0).
    """
    if not weighted_cartridges:
        raise ValueError(
            "compose_cartridges requires at least one (cartridge, weight) pair"
        )
    if not isinstance(name, str) or not name:
        raise ValueError("Composed cartridge name must be a non-empty string")
    if max_rank is not None and (isinstance(max_rank, bool) or max_rank < 1):
        raise ValueError(f"max_rank must be a positive integer, got {max_rank!r}")

    cartridges: list[TraitCartridge] = []
    weights: list[float] = []
    for cart, weight in weighted_cartridges:
        if isinstance(weight, bool) or not math.isfinite(float(weight)):
            raise ValueError(
                f"Cartridge weight for {cart.name!r} must be finite, got {weight!r}"
            )
        cartridges.append(cart)
        weights.append(float(weight))

    non_empty_models = {c.model_id for c in cartridges if c.model_id}
    if len(non_empty_models) > 1:
        raise ValueError(
            f"Cannot compose cartridges with mismatched model_id values: "
            f"{sorted(non_empty_models)}"
        )
    model_id = next(iter(non_empty_models), "")

    if orthogonalize:
        working = orthogonalize_cartridges(
            cartridges,
            capability_bases=capability_bases,
            base_weights=base_weights,
            max_rank=None,
        )
    elif capability_bases is not None:
        # Project each cartridge independently into capability null-space without
        # cross-cartridge Gram-Schmidt when orthogonalize=False.
        norm_cap_bases = _normalize_module_mapping(
            capability_bases, kind="capability_bases"
        )
        norm_base_weights = _normalize_module_mapping(
            base_weights, kind="base_weights", allow_weight_suffix=True
        )
        working = []
        for cart in cartridges:
            proj_layers: dict[str, CartridgeLayer] = {}
            for mod_name, layer in cart.layers.items():
                _validate_layer(layer)
                canon_name = _canonical_module_name(mod_name)
                if canon_name in norm_cap_bases:
                    Q_cap = _orthonormal_capability_columns(
                        norm_cap_bases[canon_name], layer.shape[1], canon_name
                    )
                    if _has_non_unit_row_scale(layer):
                        raw_w = norm_base_weights.get(canon_name)
                        if raw_w is None:
                            raise ValueError(
                                f"base_weights[{canon_name!r}] is required to project "
                                "fixed-magnitude layers onto capability_bases"
                            )
                        W_f64 = _validate_base_weight_f64(
                            raw_w, layer.shape, canon_name
                        )
                        D = _layer_effective_delta_cpu_f64(layer, W_f64)
                        if Q_cap.shape[1] > 0:
                            D = D - (D @ Q_cap) @ Q_cap.T
                        U, S, Vh = LA.svd(D, full_matrices=False)
                        if S.numel() == 0 or float(S[0].item()) <= 0.0:
                            A_p = torch.zeros((1, layer.shape[1]), dtype=torch.float32)
                            B_p = torch.zeros((layer.shape[0], 1), dtype=torch.float32)
                        else:
                            tol = 1e-12 * float(S[0].item())
                            r_keep = int((S > tol).sum().item())
                            if r_keep == 0:
                                A_p = torch.zeros(
                                    (1, layer.shape[1]), dtype=torch.float32
                                )
                                B_p = torch.zeros(
                                    (layer.shape[0], 1), dtype=torch.float32
                                )
                            else:
                                A_p, B_p = _balance_svd_factors_f32(
                                    U[:, :r_keep], S[:r_keep], Vh[:r_keep, :]
                                )
                        proj_layers[mod_name] = CartridgeLayer(
                            module_name=mod_name,
                            lora_A=A_p,
                            lora_B=B_p,
                            scaling=1.0,
                            row_scale=None,
                        )
                    else:
                        A_proj = _project_rows_nullspace_f64(
                            layer.lora_A.detach().to(device="cpu", dtype=torch.float64),
                            Q_cap,
                        ).to(torch.float32)
                        proj_layers[mod_name] = CartridgeLayer(
                            module_name=mod_name,
                            lora_A=A_proj.contiguous(),
                            lora_B=layer.lora_B.detach()
                            .to(device="cpu", dtype=torch.float32)
                            .contiguous(),
                            scaling=float(layer.scaling),
                            row_scale=layer.row_scale.detach()
                            .to(device="cpu", dtype=torch.float32)
                            .contiguous()
                            if layer.row_scale is not None
                            else None,
                        )
                else:
                    proj_layers[mod_name] = layer
            working.append(
                TraitCartridge(
                    name=cart.name,
                    description=cart.description,
                    model_id=cart.model_id,
                    layers=proj_layers,
                    metadata=dict(cart.metadata),
                )
            )
    else:
        working = list(cartridges)

    canon_layers_per_working = [_canonical_cartridge_layers(cart) for cart in working]
    ordered_modules: list[str] = []
    seen_modules: set[str] = set()
    for cmap in canon_layers_per_working:
        for canon_name in cmap:
            if canon_name not in seen_modules:
                seen_modules.add(canon_name)
                ordered_modules.append(canon_name)

    composed_layers: dict[str, CartridgeLayer] = {}
    for canon_name in ordered_modules:
        contributors: list[tuple[CartridgeLayer, float]] = []
        ref_shape: tuple[int, int] | None = None
        any_row_scale = False

        for cmap, w_k in zip(canon_layers_per_working, weights, strict=True):
            entry = cmap.get(canon_name)
            if entry is None:
                continue
            _, layer = entry
            if ref_shape is None:
                ref_shape = layer.shape
            elif layer.shape != ref_shape:
                raise ValueError(
                    f"Shape mismatch across cartridges for module {canon_name!r}: "
                    f"{layer.shape} vs {ref_shape}"
                )
            if layer.row_scale is not None:
                any_row_scale = True
            contributors.append((layer, w_k))

        assert ref_shape is not None
        d_out, d_in = ref_shape

        if any_row_scale:
            c = torch.ones(d_out, dtype=torch.float64)
            any_nonzero_ws = torch.zeros(d_out, dtype=torch.bool)
            for layer, w_k in contributors:
                if w_k == 0.0:
                    continue
                s_k = (
                    layer.row_scale.detach().to(device="cpu", dtype=torch.float64)
                    if layer.row_scale is not None
                    else torch.ones(d_out, dtype=torch.float64)
                )
                if layer.row_scale is not None:
                    c = c + w_k * (s_k - 1.0)
                any_nonzero_ws |= (w_k * s_k).abs() > 1e-12

            non_singular = c.abs() > _SINGULAR_ROW_SCALE_EPS
            singular = (~non_singular) & any_nonzero_ws
            if bool(singular.any().item()):
                min_abs = float(c[singular].abs().min().item())
                raise ValueError(
                    f"Composed fixed-magnitude row_scale for {canon_name!r} is singular "
                    f"(min |c|={min_abs:.6g} <= {_SINGULAR_ROW_SCALE_EPS:g}); adjust "
                    "weights or pass base_weights to orthogonalize into an additive refit"
                )

            safe_c = torch.where(non_singular, c, torch.ones_like(c))
            B_parts: list[Tensor] = []
            A_parts: list[Tensor] = []
            for layer, w_k in contributors:
                if w_k == 0.0 or layer.rank == 0:
                    continue
                s_k = (
                    layer.row_scale.detach().to(device="cpu", dtype=torch.float64)
                    if layer.row_scale is not None
                    else torch.ones(d_out, dtype=torch.float64)
                )
                row_coeff = torch.where(
                    non_singular, (w_k * s_k) / safe_c, torch.zeros_like(c)
                )
                B_k = layer.lora_B.detach().to(
                    device="cpu", dtype=torch.float64
                ) * float(layer.scaling)
                A_k = layer.lora_A.detach().to(device="cpu", dtype=torch.float64)
                B_parts.append(row_coeff.unsqueeze(1) * B_k)
                A_parts.append(A_k)

            row_scale_out: Tensor | None = c.to(torch.float32).contiguous()
        else:
            B_parts = []
            A_parts = []
            for layer, w_k in contributors:
                if w_k == 0.0 or layer.rank == 0:
                    continue
                B_k = layer.lora_B.detach().to(device="cpu", dtype=torch.float64) * (
                    w_k * float(layer.scaling)
                )
                A_k = layer.lora_A.detach().to(device="cpu", dtype=torch.float64)
                B_parts.append(B_k)
                A_parts.append(A_k)
            row_scale_out = None

        if not B_parts:
            A_comp = torch.zeros((1, d_in), dtype=torch.float32)
            B_comp = torch.zeros((d_out, 1), dtype=torch.float32)
        else:
            B_stack = B_parts[0] if len(B_parts) == 1 else torch.cat(B_parts, dim=1)
            A_stack = A_parts[0] if len(A_parts) == 1 else torch.cat(A_parts, dim=0)
            A_comp, B_comp = _qr_svd_factorize(B_stack, A_stack, max_rank=max_rank)

        composed_layers[canon_name] = CartridgeLayer(
            module_name=canon_name,
            lora_A=A_comp,
            lora_B=B_comp,
            scaling=1.0,
            row_scale=row_scale_out,
        )

    return TraitCartridge(
        name=name,
        description=f"Composed from {', '.join(c.name for c in cartridges)}",
        model_id=model_id,
        layers=composed_layers,
        metadata={
            "source_cartridges": [
                {"name": c.name, "weight": w}
                for c, w in zip(cartridges, weights, strict=True)
            ],
            "orthogonalized": bool(orthogonalize),
            "max_rank": max_rank,
        },
    )


def _resolve_model_parts(model: Any) -> tuple[nn.Module, Any | None]:
    if isinstance(model, nn.Module):
        return model, None
    inner = getattr(model, "model", None)
    if isinstance(inner, nn.Module):
        return inner, model
    raise TypeError(
        f"Expected an nn.Module or Heathen Model wrapper, got {type(model).__name__}"
    )


def _resolve_active_adapter(mod: nn.Module) -> str | None:
    lora_A = getattr(mod, "lora_A", None)
    lora_B = getattr(mod, "lora_B", None)
    if not isinstance(lora_A, nn.ModuleDict) or not isinstance(lora_B, nn.ModuleDict):
        return None
    if "default" in lora_A and "default" in lora_B:
        return "default"
    active = getattr(mod, "active_adapters", None)
    if isinstance(active, (list, tuple)):
        for adapter in active:
            if adapter in lora_A and adapter in lora_B:
                return str(adapter)
    for key in lora_A:
        if key in lora_B:
            return str(key)
    return None


def _get_module_scaling(mod: nn.Module, adapter: str) -> float:
    scaling_obj = getattr(mod, "scaling", 1.0)
    if isinstance(scaling_obj, Mapping):
        return float(scaling_obj[adapter])
    return float(scaling_obj)


class _StandaloneRowScaleHook:
    """Deepcopy-safe forward hook applying per-row output scaling on a target module."""

    def __init__(self, scale_cpu: Tensor) -> None:
        self.scale_cpu = scale_cpu
        self._device_cache: dict[torch.device, Tensor] = {}

    def __call__(
        self,
        hooked_mod: nn.Module,
        _inputs: tuple[Any, ...],
        output: Any,
    ) -> Any:
        if getattr(hooked_mod, "disable_adapters", False):
            return output
        if not isinstance(output, Tensor):
            return output
        s_dev = self._device_cache.get(output.device)
        if s_dev is None:
            s_dev = self.scale_cpu.to(device=output.device, dtype=torch.float32)
            self._device_cache[output.device] = s_dev
        base_layer = getattr(hooked_mod, "base_layer", hooked_mod)
        bias = getattr(base_layer, "bias", None)
        out_f32 = output.to(torch.float32)
        if isinstance(bias, Tensor):
            b_dev = bias.detach().to(device=output.device, dtype=torch.float32)
            out_f32 = b_dev + (out_f32 - b_dev) * s_dev
        else:
            out_f32 = out_f32 * s_dev
        return out_f32.to(output.dtype)


_STANDALONE_ROW_SCALES: weakref.WeakKeyDictionary[nn.Module, Tensor] = (
    weakref.WeakKeyDictionary()
)
_STANDALONE_ROW_SCALE_HANDLES: weakref.WeakKeyDictionary[nn.Module, RemovableHandle] = (
    weakref.WeakKeyDictionary()
)


def _get_lora_weight_pair(mod: nn.Module, adapter: str) -> tuple[Tensor, Tensor]:
    lora_A = getattr(mod, "lora_A", None)
    lora_B = getattr(mod, "lora_B", None)
    if not isinstance(lora_A, nn.ModuleDict) or not isinstance(lora_B, nn.ModuleDict):
        raise TypeError("Module does not expose PEFT lora_A / lora_B ModuleDicts")
    return (
        cast(Tensor, lora_A[adapter].weight),
        cast(Tensor, lora_B[adapter].weight),
    )


def _clear_module_standalone_row_scale(mod: nn.Module) -> None:
    existing = _STANDALONE_ROW_SCALE_HANDLES.pop(mod, None)
    if existing is not None:
        existing.remove()
    _STANDALONE_ROW_SCALES.pop(mod, None)
    # Also remove any copied _StandaloneRowScaleHook left behind after copy.deepcopy().
    for hook_id, fn in list(mod._forward_hooks.items()):
        if isinstance(fn, _StandaloneRowScaleHook):
            del mod._forward_hooks[hook_id]


def _get_module_standalone_row_scale(mod: nn.Module) -> Tensor | None:
    cached = _STANDALONE_ROW_SCALES.get(mod)
    if cached is not None:
        return cached.detach().to(device="cpu", dtype=torch.float32, copy=True)
    for fn in mod._forward_hooks.values():
        if isinstance(fn, _StandaloneRowScaleHook):
            return fn.scale_cpu.detach().to(
                device="cpu", dtype=torch.float32, copy=True
            )
    return None


def _attach_standalone_row_scale(mod: nn.Module, scale: Tensor) -> None:
    _clear_module_standalone_row_scale(mod)
    scale_cpu = (
        scale.detach()
        .to(device="cpu", dtype=torch.float32, copy=True)
        .reshape(-1)
        .contiguous()
    )
    hook = _StandaloneRowScaleHook(scale_cpu)
    _STANDALONE_ROW_SCALES[mod] = scale_cpu
    _STANDALONE_ROW_SCALE_HANDLES[mod] = mod.register_forward_hook(hook)


def clear_cartridge_row_scales(model: Any) -> None:
    """Remove all cartridge-managed row-scale hooks from a PEFT model or Heathen ``Model``."""
    nn_model, wrapper = _resolve_model_parts(model)
    if wrapper is not None:
        if hasattr(wrapper, "clear_row_scales"):
            wrapper.clear_row_scales()
        elif hasattr(wrapper, "set_row_scale") and hasattr(
            wrapper, "get_active_row_scales"
        ):
            for mod_name in list(wrapper.get_active_row_scales()):
                wrapper.set_row_scale(mod_name, None)
    for mod in nn_model.modules():
        _clear_module_standalone_row_scale(mod)


def _attached_gate_controllers(nn_model: nn.Module) -> list[Any]:
    """Find gate controllers that own hooks (or a marker attribute) on ``nn_model``."""
    found: dict[int, Any] = {}
    for mod in nn_model.modules():
        owners = [vars(mod).get("_heathen_gate_controller")]
        for hook in (*mod._forward_pre_hooks.values(), *mod._forward_hooks.values()):
            owners.append(getattr(hook, "__self__", None))
            # Most controller hooks are closures over the controller.
            code = getattr(hook, "__code__", None)
            if code is not None and "self" in code.co_freevars:
                cells = getattr(hook, "__closure__", None) or ()
                owners.append(cells[code.co_freevars.index("self")].cell_contents)
        for owner in owners:
            if hasattr(owner, "row_scales") and hasattr(owner, "condition_vectors"):
                found[id(owner)] = owner
    return list(found.values())


class GateOwnedEdits:
    """Row scales and standalone deltas that a gate controller applies to a model.

    These live in the controller's hooks, so neither the PEFT weights nor the model's
    own ``get_active_row_scales()`` reflect them. ``controller`` takes precedence over
    any other controllers found attached to the model.
    """

    def __init__(self, nn_model: nn.Module, controller: Any | None = None) -> None:
        self.controller = controller
        self.attached = _attached_gate_controllers(nn_model)

    def _lookup(self, attribute: str, module_name: str) -> Any | None:
        name = _canonical_module_name(module_name)
        preferred = getattr(self.controller, attribute, None) or {}
        if name in preferred:
            return preferred[name]
        tables = [getattr(owner, attribute, None) or {} for owner in self.attached]
        matches = [table[name] for table in tables if name in table]
        if len(matches) > 1:
            raise ValueError(
                f"Multiple gate controllers edit {name!r}; pass gate_controller to select one"
            )
        return matches[0] if matches else None

    def row_scale(self, module_name: str) -> Tensor | None:
        return self._lookup("row_scales", module_name)

    def standalone_delta(
        self, module_name: str, lora_A: Tensor, lora_B: Tensor, scaling: float
    ) -> GatedDeltaSpec | None:
        """Return the saved delta that runs in place of an all-zero PEFT adapter."""
        if scaling != 0.0 and bool(lora_A.any()) and bool(lora_B.any()):
            return None
        return self._lookup("deltas", module_name)


@torch.no_grad()
def extract_cartridge_from_model(
    model: Any,
    *,
    name: str,
    description: str = "",
    include_row_scales: bool = True,
    gate_controller: Any | None = None,
) -> TraitCartridge:
    """Extract a ``TraitCartridge`` from a PEFT-wrapped LoRA model or Heathen ``Model``.

    Emits canonical module names (stripping PEFT ``base_model.model.`` prefixes)
    so extracted cartridges interoperate seamlessly with ``capability_bases``,
    ``base_weights``, ``orthogonalize_cartridges``, and ``apply_cartridge_to_model``.

    Gated edits are extracted as if their gate were fully open, including the row scales
    owned by ``gate_controller`` and by any controllers attached to the model.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("Cartridge name must be a non-empty string")

    nn_model, wrapper = _resolve_model_parts(model)

    model_id = ""
    if wrapper is not None and hasattr(wrapper, "settings"):
        model_id = str(getattr(wrapper.settings, "model", ""))
    if not model_id:
        cfg = getattr(nn_model, "config", None)
        model_id = str(
            getattr(cfg, "_name_or_path", "") or getattr(cfg, "name_or_path", "") or ""
        )

    wrapper_scales: dict[str, Tensor] = {}
    wrapper_scales_canon: dict[str, Tensor] = {}
    if (
        include_row_scales
        and wrapper is not None
        and hasattr(wrapper, "get_active_row_scales")
    ):
        wrapper_scales = wrapper.get_active_row_scales()
        for k, v in wrapper_scales.items():
            wrapper_scales_canon[_canonical_module_name(k)] = v

    gate_edits = GateOwnedEdits(nn_model, gate_controller)
    layers: dict[str, CartridgeLayer] = {}
    for module_name, mod in nn_model.named_modules():
        adapter = _resolve_active_adapter(mod)
        if adapter is None:
            continue
        canonical_name = _canonical_module_name(module_name)
        raw_A, raw_B = _get_lora_weight_pair(mod, adapter)
        scaling = _get_module_scaling(mod, adapter)
        gated = gate_edits.standalone_delta(module_name, raw_A, raw_B, scaling)
        if gated is not None:
            raw_A, raw_B, scaling = gated.lora_a, gated.lora_b, gated.scaling
        lora_A = raw_A.detach().to(device="cpu", dtype=torch.float32, copy=True)
        lora_B = raw_B.detach().to(device="cpu", dtype=torch.float32, copy=True)

        rs: Tensor | None = None
        if include_row_scales:
            rs = wrapper_scales.get(module_name)
            if rs is None:
                rs = wrapper_scales_canon.get(canonical_name)
            if rs is None:
                rs = _get_module_standalone_row_scale(mod)
            if rs is None:
                rs = gate_edits.row_scale(module_name)
            if rs is not None:
                rs = (
                    rs.detach()
                    .to(device="cpu", dtype=torch.float32, copy=True)
                    .reshape(-1)
                )

        has_nonzero_lora = bool(lora_A.any().item() and lora_B.any().item()) and (
            scaling != 0.0
        )
        has_nontrivial_scale = rs is not None and not bool(
            torch.allclose(rs, torch.ones_like(rs), rtol=0.0, atol=1e-7)
        )
        if not has_nonzero_lora and not has_nontrivial_scale:
            continue

        if canonical_name in layers:
            raise ValueError(
                f"Duplicate canonical PEFT module name {canonical_name!r} in model"
            )

        layer = CartridgeLayer(
            module_name=canonical_name,
            lora_A=lora_A.contiguous(),
            lora_B=lora_B.contiguous(),
            scaling=scaling,
            row_scale=rs.contiguous() if rs is not None else None,
        )
        _validate_layer(layer)
        layers[canonical_name] = layer

    return TraitCartridge(
        name=name,
        description=description,
        model_id=model_id,
        layers=layers,
        metadata={"include_row_scales": bool(include_row_scales)},
    )


@torch.no_grad()
def apply_cartridge_to_model(
    model: Any,
    cartridge: TraitCartridge,
    *,
    strength: float = 1.0,
    replace: bool = True,
    allow_truncation: bool = False,
) -> dict[str, float]:
    """Apply a ``TraitCartridge`` onto a PEFT-wrapped LoRA model or Heathen ``Model``.

    Validates all target modules, shapes, ranks, and strength-scaled row scales
    before mutating any model state. Uses exact closed-form fixed-magnitude
    scaling when ``row_scale`` is present so ``W_eff = W + strength * Delta_eff``.

    Args:
        model: PEFT-wrapped ``nn.Module`` or Heathen ``Model`` wrapper.
        cartridge: Cartridge to apply.
        strength: Global scaling multiplier applied to effective deltas.
        replace: When ``True`` (default), zero out LoRA adapters and clear row
            scales on all other targetable PEFT modules not present in
            ``cartridge`` so stale edits never remain active.
        allow_truncation: When ``False`` (default), raise ``ValueError`` if any
            cartridge layer rank exceeds the model's PEFT adapter rank. When
            ``True``, SVD-compress excess rank, log a warning, and report
            per-module relative Frobenius truncation errors.

    Returns:
        Mapping of canonical module name to relative Frobenius truncation error
        for layers that were rank-truncated (empty dict when no truncation
        occurred).
    """
    if isinstance(strength, bool) or not math.isfinite(float(strength)):
        raise ValueError(f"strength must be finite, got {strength!r}")
    t = float(strength)

    nn_model, wrapper = _resolve_model_parts(model)
    named_modules = dict(nn_model.named_modules())
    canonical_lookup: dict[str, tuple[str, nn.Module]] = {}
    for full_name, mod in named_modules.items():
        canon = _canonical_module_name(full_name)
        prev = canonical_lookup.get(canon)
        if prev is None or (
            _resolve_active_adapter(prev[1]) is None
            and _resolve_active_adapter(mod) is not None
        ):
            canonical_lookup[canon] = (full_name, mod)

    # Pass 1: validate every layer completely before mutating any weights or hooks.
    resolved_plan: list[
        tuple[
            str,
            str,
            nn.Module,
            str,
            CartridgeLayer,
            float,
            Tensor | None,
            Tensor | None,
        ]
    ] = []
    seen_targets: dict[str, str] = {}
    for mod_name, layer in cartridge.layers.items():
        _validate_layer(layer)
        canon = _canonical_module_name(mod_name)
        if (
            mod_name in named_modules
            and _resolve_active_adapter(named_modules[mod_name]) is not None
        ):
            resolved_name = mod_name
            mod = named_modules[mod_name]
        elif canon in canonical_lookup:
            resolved_name, mod = canonical_lookup[canon]
        elif mod_name in named_modules:
            resolved_name = mod_name
            mod = named_modules[mod_name]
        else:
            raise KeyError(f"Cartridge module {mod_name!r} not found in model")

        if resolved_name in seen_targets:
            raise ValueError(
                f"Cartridge layers {seen_targets[resolved_name]!r} and {mod_name!r} "
                f"both target model module {resolved_name!r}"
            )
        seen_targets[resolved_name] = mod_name

        adapter = _resolve_active_adapter(mod)
        if adapter is None:
            raise TypeError(
                f"Target module {resolved_name!r} does not have PEFT LoRA adapters "
                "(lora_A / lora_B)"
            )
        lora_A_w, lora_B_w = _get_lora_weight_pair(mod, adapter)
        r_cap = int(lora_A_w.shape[0])
        model_shape = (int(lora_B_w.shape[0]), int(lora_A_w.shape[1]))
        if model_shape != layer.shape:
            raise ValueError(
                f"Shape mismatch for module {resolved_name!r}: model expects "
                f"{model_shape}, cartridge has {layer.shape}"
            )
        if layer.rank > r_cap and not allow_truncation:
            raise ValueError(
                f"Cartridge rank {layer.rank} for module {canon!r} exceeds model "
                f"PEFT adapter rank {r_cap}; pass allow_truncation=True to SVD-compress"
            )
        adapter_scaling = _get_module_scaling(mod, adapter)
        if adapter_scaling == 0.0:
            raise ValueError(
                f"Adapter module {resolved_name!r} has zero scaling factor"
            )

        s_eff: Tensor | None = None
        row_factor: Tensor | None = None
        if layer.row_scale is not None:
            s = layer.row_scale.detach().to(device="cpu", dtype=torch.float64)
            if t == 0.0:
                s_eff = None
                row_factor = torch.zeros_like(s)
            else:
                s_eff_f64 = 1.0 + t * (s - 1.0)
                non_singular = s_eff_f64.abs() > _SINGULAR_ROW_SCALE_EPS
                singular = (~non_singular) & ((t * s).abs() > 1e-12)
                if bool(singular.any().item()):
                    min_abs = float(s_eff_f64[singular].abs().min().item())
                    raise ValueError(
                        f"Strength {t} produces singular fixed-magnitude row_scale "
                        f"for {resolved_name!r} (min |s_eff|={min_abs:.6g} <= "
                        f"{_SINGULAR_ROW_SCALE_EPS:g})"
                    )
                safe_s_eff = torch.where(
                    non_singular, s_eff_f64, torch.ones_like(s_eff_f64)
                )
                s_eff = s_eff_f64.to(torch.float32).contiguous()
                row_factor = torch.where(
                    non_singular,
                    (t * s) / safe_s_eff,
                    torch.zeros_like(s_eff_f64),
                ).to(torch.float64)

        resolved_plan.append(
            (
                resolved_name,
                canon,
                mod,
                adapter,
                layer,
                adapter_scaling,
                s_eff,
                row_factor,
            )
        )

    # Pass 2: optionally reset untouched modules, then apply validated edits.
    applied_resolved_names = {entry[0] for entry in resolved_plan}
    applied_canon_names = {entry[1] for entry in resolved_plan}

    if replace:
        for full_name, mod in named_modules.items():
            if full_name in applied_resolved_names:
                continue
            adapter = _resolve_active_adapter(mod)
            if adapter is not None:
                lora_A_w, lora_B_w = _get_lora_weight_pair(mod, adapter)
                lora_A_w.zero_()
                lora_B_w.zero_()
                if wrapper is not None and hasattr(wrapper, "set_row_scale"):
                    wrapper.set_row_scale(full_name, None)
            _clear_module_standalone_row_scale(mod)

        if (
            wrapper is not None
            and hasattr(wrapper, "get_active_row_scales")
            and hasattr(wrapper, "set_row_scale")
        ):
            for active_key in list(wrapper.get_active_row_scales()):
                if (
                    active_key not in applied_resolved_names
                    and _canonical_module_name(active_key) not in applied_canon_names
                ):
                    wrapper.set_row_scale(active_key, None)

    truncation_errors: dict[str, float] = {}
    for (
        resolved_name,
        canon_name,
        mod,
        adapter,
        layer,
        adapter_scaling,
        s_eff,
        row_factor,
    ) in resolved_plan:
        lora_A_w, lora_B_w = _get_lora_weight_pair(mod, adapter)
        r_cap = int(lora_A_w.shape[0])

        lora_A_w.zero_()
        lora_B_w.zero_()

        if t != 0.0 and layer.rank > 0:
            A_f64 = layer.lora_A.detach().to(device="cpu", dtype=torch.float64)
            B_f64 = layer.lora_B.detach().to(device="cpu", dtype=torch.float64)
            if row_factor is not None:
                B_scaled = (
                    row_factor.unsqueeze(1) * (float(layer.scaling) * B_f64)
                ) / adapter_scaling
            else:
                B_scaled = ((t * float(layer.scaling)) / adapter_scaling) * B_f64

            if layer.rank <= r_cap:
                k = layer.rank
                lora_A_w[:k].copy_(
                    A_f64.to(device=lora_A_w.device, dtype=lora_A_w.dtype)
                )
                lora_B_w[:, :k].copy_(
                    B_scaled.to(device=lora_B_w.device, dtype=lora_B_w.dtype)
                )
            else:
                A_comp, B_comp, rel_err = _qr_svd_factorize_with_error(
                    B_scaled, A_f64, max_rank=r_cap
                )
                k = int(A_comp.shape[0])
                lora_A_w[:k].copy_(
                    A_comp.to(device=lora_A_w.device, dtype=lora_A_w.dtype)
                )
                lora_B_w[:, :k].copy_(
                    B_comp.to(device=lora_B_w.device, dtype=lora_B_w.dtype)
                )
                truncation_errors[canon_name] = rel_err
                logger.warning(
                    "Truncated cartridge layer %r from rank %d to PEFT rank %d "
                    "(relative Frobenius error %.6g)",
                    canon_name,
                    layer.rank,
                    r_cap,
                    rel_err,
                )

        if wrapper is not None and hasattr(wrapper, "set_row_scale"):
            _clear_module_standalone_row_scale(mod)
            if s_eff is not None:
                base_layer = getattr(mod, "base_layer", None)
                orig_norms: Tensor | None = None
                if base_layer is not None and hasattr(base_layer, "weight"):
                    base_w = cast(Tensor, base_layer.weight)
                    if (
                        base_w.ndim == 2
                        and getattr(base_w, "quant_state", None) is None
                    ):
                        orig_norms = LA.vector_norm(
                            base_w.detach().to(device="cpu", dtype=torch.float64), dim=1
                        ).to(torch.float32)
                wrapper.set_row_scale(
                    resolved_name, s_eff, original_row_norms=orig_norms
                )
            else:
                wrapper.set_row_scale(resolved_name, None)
        else:
            if s_eff is not None:
                _attach_standalone_row_scale(mod, s_eff)
            else:
                _clear_module_standalone_row_scale(mod)

    return truncation_errors
