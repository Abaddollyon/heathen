# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Portable, composable, orthogonalized Trait Cartridge algebra."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import uuid
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, cast

import torch
import torch.linalg as LA
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from .nullspace import CapabilityBasis

__all__ = [
    "CARTRIDGE_FORMAT_VERSION",
    "CartridgeLayer",
    "TraitCartridge",
    "apply_cartridge_to_model",
    "compose_cartridges",
    "extract_cartridge_from_model",
    "measure_crosstalk",
    "orthogonalize_cartridges",
]

CARTRIDGE_FORMAT_VERSION = "1"
_MANIFEST_NAME = "cartridge.json"
_WEIGHTS_NAME = "cartridge.safetensors"
_PREFIX_RE = re.compile(r"^l[0-9]+$")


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


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key in JSON object")
    return result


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
        if bool((rs < 0).any().item()):
            raise ValueError(
                f"row_scale must be non-negative for {layer.module_name!r}"
            )


def _validate_safe_directory(path: Path) -> None:
    if "\x00" in str(path):
        raise ValueError("Path must not contain null bytes")
    if path.is_symlink():
        raise ValueError(f"Refusing to operate on symbolic link {path}")


def _validate_relative_child(filename: str, base_dir: Path) -> Path:
    if not isinstance(filename, str) or not filename or "\x00" in filename:
        raise ValueError(f"Invalid filename {filename!r}")
    if "\\" in filename:
        raise ValueError(f"Filename {filename!r} must not contain backslashes")
    rel = PurePosixPath(filename)
    if rel.is_absolute() or ".." in rel.parts or len(rel.parts) != 1:
        raise ValueError(f"Path traversal rejected for {filename!r}")
    target = base_dir / rel.name
    if target.is_symlink():
        raise ValueError(f"Refusing to follow symbolic link {target}")
    resolved_base = base_dir.resolve()
    resolved_target = target.resolve()
    if not resolved_target.is_relative_to(resolved_base):
        raise ValueError(f"Resolved path {filename!r} escapes {base_dir}")
    return target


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
    d_out, rank_in = B.shape
    d_in = A.shape[1]
    if (
        rank_in == 0
        or float(B.abs().max().item()) == 0.0
        or float(A.abs().max().item()) == 0.0
    ):
        return (
            torch.zeros((1, d_in), dtype=torch.float32),
            torch.zeros((d_out, 1), dtype=torch.float32),
        )

    B_f64 = B.detach().to(device="cpu", dtype=torch.float64)
    A_f64 = A.detach().to(device="cpu", dtype=torch.float64)

    Q_B, R_B = LA.qr(B_f64, mode="reduced")
    Q_A, R_A = LA.qr(A_f64.T, mode="reduced")
    core = R_B @ R_A.T

    U_m, S, Vh_m = LA.svd(core, full_matrices=False)
    if S.numel() == 0 or float(S[0].item()) <= 0.0:
        return (
            torch.zeros((1, d_in), dtype=torch.float32),
            torch.zeros((d_out, 1), dtype=torch.float32),
        )

    tol = rel_tol * float(S[0].item())
    num_rank = int((S > tol).sum().item())
    if num_rank == 0:
        return (
            torch.zeros((1, d_in), dtype=torch.float32),
            torch.zeros((d_out, 1), dtype=torch.float32),
        )

    k = min(num_rank, max_rank) if max_rank is not None else num_rank
    k = max(1, k)

    U_full = Q_B @ U_m[:, :k]
    Vh_full = Vh_m[:k, :] @ Q_A.T
    S_k = S[:k].clamp_min(0.0)

    signs = torch.sign(U_full.gather(0, U_full.abs().argmax(dim=0, keepdim=True)))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    root = S_k.sqrt()

    B_out = (U_full * signs * root).to(torch.float32).contiguous()
    A_out = ((signs * root).T * Vh_full).to(torch.float32).contiguous()
    return A_out, B_out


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
        if module_name not in self.layers:
            raise KeyError(
                f"Module {module_name!r} not found in cartridge {self.name!r}"
            )
        layer = self.layers[module_name]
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
        _validate_safe_directory(out_dir)
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("TraitCartridge.name must be a non-empty string")
        if out_dir.exists() and not out_dir.is_dir():
            raise FileExistsError(
                f"Output path {out_dir} exists and is not a directory"
            )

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
                layer.lora_A.detach().to(device="cpu", dtype=torch.float32).contiguous()
            )
            tensors[f"{prefix}.lora_B"] = (
                layer.lora_B.detach().to(device="cpu", dtype=torch.float32).contiguous()
            )
            has_row_scale = layer.row_scale is not None
            if layer.row_scale is not None:
                tensors[f"{prefix}.row_scale"] = (
                    layer.row_scale.detach()
                    .to(device="cpu", dtype=torch.float32)
                    .contiguous()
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

        out_dir.parent.mkdir(parents=True, exist_ok=True)
        can_stage_dir = (not out_dir.exists()) or (not any(out_dir.iterdir()))
        if can_stage_dir:
            staging_dir = out_dir.parent / f".{out_dir.name}.tmp-{uuid.uuid4().hex}"
            staging_dir.mkdir()
            try:
                save_file(
                    tensors,
                    str(staging_dir / _WEIGHTS_NAME),
                    metadata={
                        "format_version": CARTRIDGE_FORMAT_VERSION,
                        "name": self.name,
                    },
                )
                (staging_dir / _MANIFEST_NAME).write_text(
                    manifest_text, encoding="utf-8"
                )
                if out_dir.exists():
                    out_dir.rmdir()
                staging_dir.rename(out_dir)
            except BaseException:
                shutil.rmtree(staging_dir, ignore_errors=True)
                raise
            return out_dir

        weights_target = _validate_relative_child(_WEIGHTS_NAME, out_dir)
        manifest_target = _validate_relative_child(_MANIFEST_NAME, out_dir)
        tmp_weights = out_dir / f".{_WEIGHTS_NAME}.tmp-{uuid.uuid4().hex}"
        tmp_manifest = out_dir / f".{_MANIFEST_NAME}.tmp-{uuid.uuid4().hex}"
        try:
            save_file(
                tensors,
                str(tmp_weights),
                metadata={
                    "format_version": CARTRIDGE_FORMAT_VERSION,
                    "name": self.name,
                },
            )
            tmp_manifest.write_text(manifest_text, encoding="utf-8")
            os.replace(tmp_weights, weights_target)
            os.replace(tmp_manifest, manifest_target)
        finally:
            tmp_weights.unlink(missing_ok=True)
            tmp_manifest.unlink(missing_ok=True)
        return out_dir

    @classmethod
    def load(cls, directory: str | Path) -> TraitCartridge:
        """Load and strictly validate a ``TraitCartridge`` from ``directory``."""
        in_dir = Path(directory)
        _validate_safe_directory(in_dir)
        if not in_dir.is_dir():
            raise FileNotFoundError(f"Cartridge directory {in_dir} does not exist")

        manifest_path = _validate_relative_child(_MANIFEST_NAME, in_dir)
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing cartridge manifest {manifest_path}")

        raw = json.loads(
            manifest_path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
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
        weights_path = _validate_relative_child(weights_name, in_dir)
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
def measure_crosstalk(cartridges: Sequence[TraitCartridge]) -> dict[str, Any]:
    """Measure pairwise normalized Frobenius cosine similarity ``|<Delta_i, Delta_j>| / (||Delta_i|| ||Delta_j||)``.

    Computed strictly dense-free via ``Tr((B_i^T B_j)(A_j A_i^T))`` in ``O(r^2 d)``
    per layer and aggregated across shared modules without sign cancellation.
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

    ordered_modules: list[str] = []
    module_counts: dict[str, int] = {}
    for cart in cartridges:
        for mod_name in cart.layers:
            if mod_name not in module_counts:
                ordered_modules.append(mod_name)
                module_counts[mod_name] = 0
            module_counts[mod_name] += 1

    per_layer: dict[str, Tensor] = {}
    # For each pair (i, j), accumulate unsigned inner product and per-pair shared
    # squared norms across modules present in both cartridges.
    pair_abs_inner = torch.zeros((n, n), dtype=torch.float64)
    pair_norm_sq_i = torch.zeros((n, n), dtype=torch.float64)
    pair_norm_sq_j = torch.zeros((n, n), dtype=torch.float64)
    max_layer_off_diag = 0.0

    for mod_name in ordered_modules:
        present: list[tuple[int, Tensor, Tensor]] = []
        ref_shape: tuple[int, int] | None = None
        for idx, cart in enumerate(cartridges):
            layer = cart.layers.get(mod_name)
            if layer is None:
                continue
            B_eff, A_eff = _row_scaled_factors_f64(layer)
            shape = (int(B_eff.shape[0]), int(A_eff.shape[1]))
            if ref_shape is None:
                ref_shape = shape
            elif shape != ref_shape:
                raise ValueError(
                    f"Shape mismatch across cartridges for module {mod_name!r}: "
                    f"{shape} vs {ref_shape}"
                )
            present.append((idx, B_eff, A_eff))

        layer_mat = torch.zeros((n, n), dtype=torch.float64)
        norms_sq: dict[int, float] = {}
        for idx, B_eff, A_eff in present:
            n_sq = max(_dense_free_inner_product(B_eff, A_eff, B_eff, A_eff), 0.0)
            norms_sq[idx] = n_sq
            if n_sq > 0.0:
                layer_mat[idx, idx] = 1.0
            pair_abs_inner[idx, idx] += n_sq
            pair_norm_sq_i[idx, idx] += n_sq
            pair_norm_sq_j[idx, idx] += n_sq

        for a_pos in range(len(present)):
            i, B_i, A_i = present[a_pos]
            ni_sq = norms_sq[i]
            for b_pos in range(a_pos + 1, len(present)):
                j, B_j, A_j = present[b_pos]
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

        per_layer[mod_name] = layer_mat.to(torch.float32)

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
    max_rank: int | None = None,
    eps: float = 1e-8,
) -> list[TraitCartridge]:
    """Null-space project and priority-orthogonalize cartridges in effective delta space.

    1. Projects each cartridge layer's input subspace ``lora_A`` onto the orthogonal
       complement of ``capability_bases[module]`` (AlphaSteer null-space protection).
    2. Performs 2-pass Modified Gram-Schmidt orthogonalization in dense-free
       effective delta space across cartridges in ``priority_order`` (earlier
       cartridges remain protected).
    3. Re-factorizes each orthogonalized delta into balanced low-rank factors via
       dense-free QR-SVD (with optional rank cap ``max_rank``) while preserving
       fixed-magnitude ``row_scale`` parity.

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

    ordered_modules: list[str] = []
    seen_modules: set[str] = set()
    for cart in cartridges:
        for mod_name in cart.layers:
            if mod_name not in seen_modules:
                seen_modules.add(mod_name)
                ordered_modules.append(mod_name)

    new_layers_by_cart: list[dict[str, CartridgeLayer]] = [{} for _ in range(n)]

    for mod_name in ordered_modules:
        # Gather cartridges touching mod_name in priority order.
        present_indices = [
            idx for idx in priority_indices if mod_name in cartridges[idx].layers
        ]
        if not present_indices:
            continue

        ref_shape: tuple[int, int] | None = None
        B_list: list[Tensor] = []
        A_list: list[Tensor] = []
        row_scales_list: list[Tensor | None] = []

        for idx in present_indices:
            layer = cartridges[idx].layers[mod_name]
            B_eff, A_eff = _row_scaled_factors_f64(layer)
            shape = (int(B_eff.shape[0]), int(A_eff.shape[1]))
            if ref_shape is None:
                ref_shape = shape
            elif shape != ref_shape:
                raise ValueError(
                    f"Shape mismatch across cartridges for module {mod_name!r}: "
                    f"{shape} vs {ref_shape}"
                )
            B_list.append(B_eff)
            A_list.append(A_eff)
            row_scales_list.append(
                layer.row_scale.detach().to(device="cpu", dtype=torch.float64)
                if layer.row_scale is not None
                else None
            )

        assert ref_shape is not None
        d_out, d_in = ref_shape

        # Step 1: AlphaSteer capability null-space projection on input subspace.
        Q_cap: Tensor | None = None
        if capability_bases is not None and mod_name in capability_bases:
            Q_cap = _orthonormal_capability_columns(
                capability_bases[mod_name], d_in, mod_name
            )
            A_list = [_project_rows_nullspace_f64(A_k, Q_cap) for A_k in A_list]

        # Step 2: Dense-free pairwise Frobenius Gram matrix G_{pq} = <Delta_p, Delta_q>_F.
        m = len(present_indices)
        G = torch.zeros((m, m), dtype=torch.float64)
        for p in range(m):
            G[p, p] = max(
                _dense_free_inner_product(B_list[p], A_list[p], B_list[p], A_list[p]),
                0.0,
            )
            for q in range(p + 1, m):
                val = _dense_free_inner_product(
                    B_list[p], A_list[p], B_list[q], A_list[q]
                )
                G[p, q] = val
                G[q, p] = val

        # Step 3: 2-pass Modified Gram-Schmidt in coefficient space (FP64).
        # basis_vecs[p] expresses Delta'_p = sum_{r <= p} basis_vecs[p][r] * Delta_r.
        basis_vecs: list[Tensor] = []
        basis_norms_sq: list[float] = []
        eps_sq = eps * eps

        for p in range(m):
            diag_p = float(G[p, p].item())
            if diag_p <= 0.0:
                basis_vecs.append(torch.zeros(m, dtype=torch.float64))
                basis_norms_sq.append(0.0)
                continue

            v = torch.zeros(m, dtype=torch.float64)
            v[p] = 1.0
            for _pass in range(2):
                for q in range(p):
                    nq_sq = basis_norms_sq[q]
                    if nq_sq <= 0.0:
                        continue
                    inner = float(torch.dot(v, G @ basis_vecs[q]).item())
                    v = v - (inner / nq_sq) * basis_vecs[q]

            norm_sq = float(torch.dot(v, G @ v).item())
            if norm_sq <= eps_sq * diag_p or norm_sq <= 1e-30:
                basis_vecs.append(torch.zeros(m, dtype=torch.float64))
                basis_norms_sq.append(0.0)
            else:
                basis_vecs.append(v)
                basis_norms_sq.append(norm_sq)

        # Step 4: Reconstruct factored low-rank representation via dense-free QR-SVD.
        for p, cart_idx in enumerate(present_indices):
            v = basis_vecs[p]
            rs = row_scales_list[p]
            if basis_norms_sq[p] <= 0.0:
                A_out = torch.zeros((1, d_in), dtype=torch.float32)
                B_out = torch.zeros((d_out, 1), dtype=torch.float32)
                rs_out = rs.to(torch.float32).contiguous() if rs is not None else None
            else:
                B_parts: list[Tensor] = []
                A_parts: list[Tensor] = []
                for r in range(p + 1):
                    coeff = float(v[r].item())
                    if coeff != 0.0 and A_list[r].shape[0] > 0:
                        B_parts.append(coeff * B_list[r])
                        A_parts.append(A_list[r])
                if not B_parts:
                    A_out = torch.zeros((1, d_in), dtype=torch.float32)
                    B_out = torch.zeros((d_out, 1), dtype=torch.float32)
                else:
                    B_stack = (
                        B_parts[0] if len(B_parts) == 1 else torch.cat(B_parts, dim=1)
                    )
                    A_stack = (
                        A_parts[0] if len(A_parts) == 1 else torch.cat(A_parts, dim=0)
                    )
                    A_out, B_eff_out = _qr_svd_factorize(
                        B_stack, A_stack, max_rank=max_rank
                    )
                    if rs is not None:
                        # Invert row_scale so diag(rs) @ (B_out @ A_out) == B_eff_out @ A_out.
                        positive = rs > 1e-12
                        if bool(positive.all().item()):
                            B_out = (
                                (B_eff_out.to(torch.float64) / rs.unsqueeze(1))
                                .to(torch.float32)
                                .contiguous()
                            )
                            rs_out = rs.to(torch.float32).contiguous()
                        else:
                            safe_rs = torch.where(positive, rs, torch.ones_like(rs))
                            B_out = (
                                torch.where(
                                    positive.unsqueeze(1),
                                    B_eff_out.to(torch.float64) / safe_rs.unsqueeze(1),
                                    torch.zeros_like(B_eff_out, dtype=torch.float64),
                                )
                                .to(torch.float32)
                                .contiguous()
                            )
                            rs_out = rs.to(torch.float32).contiguous()
                    else:
                        B_out = B_eff_out
                        rs_out = None

            new_layers_by_cart[cart_idx][mod_name] = CartridgeLayer(
                module_name=mod_name,
                lora_A=A_out,
                lora_B=B_out,
                scaling=1.0,
                row_scale=rs_out,
            )

    result: list[TraitCartridge] = []
    for idx, cart in enumerate(cartridges):
        meta = dict(cart.metadata)
        meta["orthogonalized"] = True
        meta["orthogonalization_priority"] = priority_names
        if capability_bases is not None:
            meta["capability_projected_modules"] = sorted(
                m for m in cart.layers if m in capability_bases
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
    without needing ``W`` at composition time.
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
            max_rank=None,
        )
    elif capability_bases is not None:
        # Project each cartridge independently into capability null-space without
        # cross-cartridge Gram-Schmidt when orthogonalize=False.
        working = []
        for cart in cartridges:
            proj_layers: dict[str, CartridgeLayer] = {}
            for mod_name, layer in cart.layers.items():
                _validate_layer(layer)
                if mod_name in capability_bases:
                    Q_cap = _orthonormal_capability_columns(
                        capability_bases[mod_name], layer.shape[1], mod_name
                    )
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

    ordered_modules: list[str] = []
    seen_modules: set[str] = set()
    for cart in working:
        for mod_name in cart.layers:
            if mod_name not in seen_modules:
                seen_modules.add(mod_name)
                ordered_modules.append(mod_name)

    composed_layers: dict[str, CartridgeLayer] = {}
    for mod_name in ordered_modules:
        contributors: list[tuple[CartridgeLayer, float]] = []
        ref_shape: tuple[int, int] | None = None
        any_row_scale = False

        for cart, w_k in zip(working, weights, strict=True):
            layer = cart.layers.get(mod_name)
            if layer is None:
                continue
            _validate_layer(layer)
            if ref_shape is None:
                ref_shape = layer.shape
            elif layer.shape != ref_shape:
                raise ValueError(
                    f"Shape mismatch across cartridges for module {mod_name!r}: "
                    f"{layer.shape} vs {ref_shape}"
                )
            if layer.row_scale is not None:
                any_row_scale = True
            contributors.append((layer, w_k))

        assert ref_shape is not None
        d_out, d_in = ref_shape

        if any_row_scale:
            c = torch.ones(d_out, dtype=torch.float64)
            for layer, w_k in contributors:
                if layer.row_scale is not None and w_k != 0.0:
                    s_k = layer.row_scale.detach().to(device="cpu", dtype=torch.float64)
                    c = c + w_k * (s_k - 1.0)
            if not bool((c > 1e-6).all().item()):
                raise ValueError(
                    f"Composed fixed-magnitude row_scale for {mod_name!r} is non-positive "
                    f"(min={float(c.min().item()):.6g}); reduce negative weights or disable row_scale"
                )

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
                row_coeff = (w_k * s_k) / c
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

        composed_layers[mod_name] = CartridgeLayer(
            module_name=mod_name,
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


_STANDALONE_ROW_SCALES: weakref.WeakKeyDictionary[nn.Module, dict[str, Tensor]] = (
    weakref.WeakKeyDictionary()
)
_STANDALONE_ROW_SCALE_HANDLES: weakref.WeakKeyDictionary[
    nn.Module, dict[str, RemovableHandle]
] = weakref.WeakKeyDictionary()


def _get_lora_weight_pair(mod: nn.Module, adapter: str) -> tuple[Tensor, Tensor]:
    lora_A = getattr(mod, "lora_A", None)
    lora_B = getattr(mod, "lora_B", None)
    if not isinstance(lora_A, nn.ModuleDict) or not isinstance(lora_B, nn.ModuleDict):
        raise TypeError("Module does not expose PEFT lora_A / lora_B ModuleDicts")
    return (
        cast(Tensor, lora_A[adapter].weight),
        cast(Tensor, lora_B[adapter].weight),
    )


def _clear_standalone_row_scale(nn_model: nn.Module, module_name: str) -> None:
    handles = _STANDALONE_ROW_SCALE_HANDLES.get(nn_model)
    scales = _STANDALONE_ROW_SCALES.get(nn_model)
    if handles is not None:
        existing = handles.pop(module_name, None)
        if existing is not None:
            existing.remove()
    if scales is not None:
        scales.pop(module_name, None)


def _attach_standalone_row_scale(
    nn_model: nn.Module,
    module_name: str,
    mod: nn.Module,
    scale: Tensor,
) -> None:
    _clear_standalone_row_scale(nn_model, module_name)
    handles = _STANDALONE_ROW_SCALE_HANDLES.setdefault(nn_model, {})
    scales = _STANDALONE_ROW_SCALES.setdefault(nn_model, {})

    scale_cpu = (
        scale.detach()
        .to(device="cpu", dtype=torch.float32, copy=True)
        .reshape(-1)
        .contiguous()
    )
    scales[module_name] = scale_cpu
    device_cache: dict[torch.device, Tensor] = {}

    def _row_scale_hook(
        hooked_mod: nn.Module,
        _inputs: tuple[Any, ...],
        output: Any,
    ) -> Any:
        if getattr(hooked_mod, "disable_adapters", False):
            return output
        if not isinstance(output, Tensor):
            return output
        cached = scales.get(module_name)
        if cached is None:
            return output
        s_dev = device_cache.get(output.device)
        if s_dev is None:
            s_dev = cached.to(device=output.device, dtype=torch.float32)
            device_cache[output.device] = s_dev
        base_layer = getattr(hooked_mod, "base_layer", hooked_mod)
        bias = getattr(base_layer, "bias", None)
        out_f32 = output.to(torch.float32)
        if isinstance(bias, Tensor):
            b_dev = bias.detach().to(device=output.device, dtype=torch.float32)
            out_f32 = b_dev + (out_f32 - b_dev) * s_dev
        else:
            out_f32 = out_f32 * s_dev
        return out_f32.to(output.dtype)

    handles[module_name] = mod.register_forward_hook(_row_scale_hook)


@torch.no_grad()
def extract_cartridge_from_model(
    model: Any,
    *,
    name: str,
    description: str = "",
    include_row_scales: bool = True,
) -> TraitCartridge:
    """Extract a ``TraitCartridge`` from a PEFT-wrapped LoRA model or Heathen ``Model``."""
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

    active_scales: dict[str, Tensor] = {}
    if include_row_scales:
        if wrapper is not None and hasattr(wrapper, "get_active_row_scales"):
            active_scales = wrapper.get_active_row_scales()
        else:
            raw_scales = _STANDALONE_ROW_SCALES.get(nn_model)
            if raw_scales is not None:
                active_scales = {
                    k: v.detach().to(device="cpu", dtype=torch.float32, copy=True)
                    for k, v in raw_scales.items()
                }

    layers: dict[str, CartridgeLayer] = {}
    for module_name, mod in nn_model.named_modules():
        adapter = _resolve_active_adapter(mod)
        if adapter is None:
            continue
        raw_A, raw_B = _get_lora_weight_pair(mod, adapter)
        lora_A = raw_A.detach().to(device="cpu", dtype=torch.float32, copy=True)
        lora_B = raw_B.detach().to(device="cpu", dtype=torch.float32, copy=True)
        scaling = _get_module_scaling(mod, adapter)

        rs = active_scales.get(module_name)
        if rs is None:
            stripped = module_name.removeprefix("base_model.model.")
            rs = active_scales.get(stripped)
        if rs is not None:
            rs = (
                rs.detach().to(device="cpu", dtype=torch.float32, copy=True).reshape(-1)
            )

        has_nonzero_lora = bool(lora_A.any().item() and lora_B.any().item()) and (
            scaling != 0.0
        )
        has_nontrivial_scale = rs is not None and not bool(
            torch.allclose(rs, torch.ones_like(rs), rtol=0.0, atol=1e-7)
        )
        if not has_nonzero_lora and not has_nontrivial_scale:
            continue

        layer = CartridgeLayer(
            module_name=module_name,
            lora_A=lora_A.contiguous(),
            lora_B=lora_B.contiguous(),
            scaling=scaling,
            row_scale=rs.contiguous() if rs is not None else None,
        )
        _validate_layer(layer)
        layers[module_name] = layer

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
) -> None:
    """Apply a ``TraitCartridge`` onto a PEFT-wrapped LoRA model or Heathen ``Model``.

    Validates all target modules, shapes, and strength-scaled row scales before
    mutating any model state. Uses exact closed-form fixed-magnitude scaling
    when ``row_scale`` is present so ``W_eff = W + strength * Delta_eff``.
    """
    if isinstance(strength, bool) or not math.isfinite(float(strength)):
        raise ValueError(f"strength must be finite, got {strength!r}")
    t = float(strength)

    nn_model, wrapper = _resolve_model_parts(model)
    named_modules = dict(nn_model.named_modules())
    stripped_lookup: dict[str, tuple[str, nn.Module]] = {}
    for full_name, mod in named_modules.items():
        stripped_lookup.setdefault(
            full_name.removeprefix("base_model.model."), (full_name, mod)
        )

    # Pass 1: validate every layer completely before mutating any weights or hooks.
    resolved_plan: list[
        tuple[str, nn.Module, str, CartridgeLayer, float, Tensor | None, Tensor | None]
    ] = []
    for mod_name, layer in cartridge.layers.items():
        _validate_layer(layer)
        if mod_name in named_modules:
            resolved_name = mod_name
            mod = named_modules[mod_name]
        else:
            alt = stripped_lookup.get(mod_name.removeprefix("base_model.model."))
            if alt is None:
                raise KeyError(f"Cartridge module {mod_name!r} not found in model")
            resolved_name, mod = alt

        adapter = _resolve_active_adapter(mod)
        if adapter is None:
            raise TypeError(
                f"Target module {resolved_name!r} does not have PEFT LoRA adapters "
                "(lora_A / lora_B)"
            )
        lora_A_w, lora_B_w = _get_lora_weight_pair(mod, adapter)
        model_shape = (int(lora_B_w.shape[0]), int(lora_A_w.shape[1]))
        if model_shape != layer.shape:
            raise ValueError(
                f"Shape mismatch for module {resolved_name!r}: model expects "
                f"{model_shape}, cartridge has {layer.shape}"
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
                if not bool((s_eff_f64 > 1e-6).all().item()):
                    raise ValueError(
                        f"Strength {t} produces non-positive fixed-magnitude row_scale "
                        f"for {resolved_name!r} (min={float(s_eff_f64.min().item()):.6g})"
                    )
                s_eff = s_eff_f64.to(torch.float32).contiguous()
                row_factor = ((t * s) / s_eff_f64).to(torch.float64)

        resolved_plan.append(
            (resolved_name, mod, adapter, layer, adapter_scaling, s_eff, row_factor)
        )

    # Pass 2: apply validated edits atomically per module.
    for (
        resolved_name,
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
                A_comp, B_comp = _qr_svd_factorize(B_scaled, A_f64, max_rank=r_cap)
                k = int(A_comp.shape[0])
                lora_A_w[:k].copy_(
                    A_comp.to(device=lora_A_w.device, dtype=lora_A_w.dtype)
                )
                lora_B_w[:, :k].copy_(
                    B_comp.to(device=lora_B_w.device, dtype=lora_B_w.dtype)
                )

        if wrapper is not None and hasattr(wrapper, "set_row_scale"):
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
                _attach_standalone_row_scale(nn_model, resolved_name, mod, s_eff)
            else:
                _clear_standalone_row_scale(nn_model, resolved_name)
