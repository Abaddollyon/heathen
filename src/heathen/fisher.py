# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Curvature-aware Fisher / K-FAC estimation, preconditioning, and dense-free penalties."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal, cast

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

__all__ = [
    "FISHER_FORMAT_VERSION",
    "FisherMode",
    "FisherProfile",
    "ModuleCurvature",
    "curvature_weighted_delta",
    "estimate_fisher_curvature",
    "fisher_delta_penalty",
    "rank_module_sensitivity",
]

FisherMode = Literal["activation_kfac", "empirical_fisher"]

FISHER_FORMAT_VERSION = "1"
_DIR_WEIGHTS_NAME = "fisher.safetensors"
_DIR_META_NAME = "fisher.json"
_PREFIX_RE = re.compile(r"^m[0-9]+$")


@dataclass(frozen=True)
class ModuleCurvature:
    """K-FAC / Fisher curvature summary for a single linear module."""

    module_name: str
    input_diag: Tensor
    output_diag: Tensor
    n_samples: int
    damping: float
    mode: FisherMode
    input_factors: tuple[Tensor, Tensor] | None = None
    n_grad: int | None = None

    def __post_init__(self) -> None:
        if self.n_grad is None:
            default_grad = self.n_samples if self.mode == "empirical_fisher" else 0
            object.__setattr__(self, "n_grad", default_grad)

    @property
    def is_measured(self) -> bool:
        """Whether this module has valid calibration measurements for its mode."""
        if (
            isinstance(self.n_samples, bool)
            or not isinstance(self.n_samples, int)
            or self.n_samples <= 0
        ):
            return False
        if self.mode == "empirical_fisher":
            return (
                self.n_grad is not None
                and not isinstance(self.n_grad, bool)
                and isinstance(self.n_grad, int)
                and self.n_grad > 0
            )
        return True


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key in JSON object")
    return result


def _validate_curvature(curvature: ModuleCurvature) -> None:
    if not isinstance(curvature.module_name, str):
        raise TypeError("ModuleCurvature.module_name must be a string")
    if curvature.mode not in ("activation_kfac", "empirical_fisher"):
        raise ValueError(f"Unsupported Fisher mode {curvature.mode!r}")
    if (
        isinstance(curvature.n_samples, bool)
        or not isinstance(curvature.n_samples, int)
        or curvature.n_samples < 0
    ):
        raise ValueError(
            f"ModuleCurvature.n_samples must be a non-negative integer, got {curvature.n_samples!r}"
        )
    if curvature.n_grad is not None and (
        isinstance(curvature.n_grad, bool)
        or not isinstance(curvature.n_grad, int)
        or curvature.n_grad < 0
    ):
        raise ValueError(
            f"ModuleCurvature.n_grad must be a non-negative integer, got {curvature.n_grad!r}"
        )
    if not math.isfinite(curvature.damping) or curvature.damping < 0.0:
        raise ValueError(
            f"ModuleCurvature.damping must be finite and non-negative, got {curvature.damping}"
        )

    for field_name, vec in (
        ("input_diag", curvature.input_diag),
        ("output_diag", curvature.output_diag),
    ):
        if vec.ndim != 1 or vec.numel() == 0:
            raise ValueError(
                f"ModuleCurvature.{field_name} must be a non-empty 1D tensor, "
                f"got shape {tuple(vec.shape)}"
            )
        if not vec.is_floating_point():
            raise ValueError(
                f"ModuleCurvature.{field_name} must be floating-point, got {vec.dtype}"
            )
        if not torch.isfinite(vec).all():
            raise ValueError(
                f"ModuleCurvature.{field_name} must contain only finite values"
            )
        if bool((vec < 0).any().item()):
            raise ValueError(f"ModuleCurvature.{field_name} must be non-negative")

    if curvature.input_factors is not None:
        if len(curvature.input_factors) != 2:
            raise ValueError(
                "ModuleCurvature.input_factors must be a (U_in, eig_in) pair"
            )
        u_in, eig_in = curvature.input_factors
        d_in = curvature.input_diag.shape[0]
        if u_in.ndim != 2 or u_in.shape[0] != d_in:
            raise ValueError(
                f"input_factors U_in must have shape ({d_in}, k), got {tuple(u_in.shape)}"
            )
        k = u_in.shape[1]
        if eig_in.ndim != 1 or eig_in.shape[0] != k:
            raise ValueError(
                f"input_factors eig_in must have shape ({k},), got {tuple(eig_in.shape)}"
            )
        if not u_in.is_floating_point() or not eig_in.is_floating_point():
            raise ValueError("input_factors tensors must be floating-point")
        if not torch.isfinite(u_in).all() or not torch.isfinite(eig_in).all():
            raise ValueError("input_factors must contain only finite values")
        if bool((eig_in < 0).any().item()):
            raise ValueError("input_factors eigenvalues must be non-negative")


def _validate_safe_path(path: Path) -> None:
    raw = str(path)
    if "\x00" in raw:
        raise ValueError("Path must not contain null bytes")
    if path.is_symlink():
        raise ValueError(f"Refusing to operate on symbolic link {path}")


def _validate_relative_filename(filename: str, base_dir: Path) -> Path:
    if not isinstance(filename, str) or not filename or "\x00" in filename:
        raise ValueError(f"Invalid filename {filename!r}")
    if "\\" in filename:
        raise ValueError(f"Filename {filename!r} must not contain backslashes")
    rel = PurePosixPath(filename)
    if rel.is_absolute() or ".." in rel.parts or len(rel.parts) != 1:
        raise ValueError(f"Unsafe relative path {filename!r}")
    target = base_dir / rel.name
    if target.is_symlink():
        raise ValueError(f"Refusing to follow symbolic link {target}")
    resolved_base = base_dir.resolve()
    resolved_target = target.resolve()
    if not resolved_target.is_relative_to(resolved_base):
        raise ValueError(f"Path {filename!r} escapes directory {base_dir}")
    return target


@dataclass(frozen=True)
class FisherProfile:
    """Collection of per-module curvature estimates with atomic serialization."""

    modules: dict[str, ModuleCurvature]
    mode: str
    n_prompts: int
    damping: float

    def save(self, path: str | Path) -> Path:
        """Atomically save curvature tensors (.safetensors) and JSON metadata.

        Supports either a directory path (writes ``fisher.safetensors`` and
        ``fisher.json`` inside it) or a ``.safetensors`` file path (writes the
        tensor file alongside a sibling ``.json`` metadata file).
        """
        target_path = Path(path)
        _validate_safe_path(target_path)

        if not math.isfinite(self.damping) or self.damping < 0.0:
            raise ValueError(
                f"FisherProfile.damping must be finite and non-negative, got {self.damping}"
            )
        if isinstance(self.n_prompts, bool) or self.n_prompts < 0:
            raise ValueError(
                f"FisherProfile.n_prompts must be a non-negative integer, got {self.n_prompts!r}"
            )
        if self.mode not in ("activation_kfac", "empirical_fisher"):
            raise ValueError(f"Unsupported FisherProfile mode {self.mode!r}")

        tensors: dict[str, Tensor] = {}
        module_entries: list[dict[str, Any]] = []
        for idx, (key_name, curv) in enumerate(self.modules.items()):
            _validate_curvature(curv)
            if key_name != curv.module_name:
                raise ValueError(
                    f"Module key {key_name!r} does not match ModuleCurvature.module_name "
                    f"{curv.module_name!r}"
                )
            prefix = f"m{idx}"
            tensors[f"{prefix}.input_diag"] = (
                curv.input_diag.detach()
                .to(device="cpu", dtype=torch.float32)
                .contiguous()
                .clone()
            )
            tensors[f"{prefix}.output_diag"] = (
                curv.output_diag.detach()
                .to(device="cpu", dtype=torch.float32)
                .contiguous()
                .clone()
            )
            has_factors = curv.input_factors is not None
            if curv.input_factors is not None:
                u_in, eig_in = curv.input_factors
                tensors[f"{prefix}.input_U"] = (
                    u_in.detach()
                    .to(device="cpu", dtype=torch.float32)
                    .contiguous()
                    .clone()
                )
                tensors[f"{prefix}.input_eig"] = (
                    eig_in.detach()
                    .to(device="cpu", dtype=torch.float32)
                    .contiguous()
                    .clone()
                )
            module_entries.append(
                {
                    "index": idx,
                    "module_name": curv.module_name,
                    "tensor_prefix": prefix,
                    "n_samples": int(curv.n_samples),
                    "n_grad": int(curv.n_grad if curv.n_grad is not None else 0),
                    "damping": float(curv.damping),
                    "mode": curv.mode,
                    "d_in": int(curv.input_diag.shape[0]),
                    "d_out": int(curv.output_diag.shape[0]),
                    "has_input_factors": has_factors,
                    "factor_rank": int(curv.input_factors[1].shape[0])
                    if curv.input_factors is not None
                    else 0,
                }
            )

        is_file_mode = target_path.suffix == ".safetensors"
        if is_file_mode:
            if target_path.exists() and target_path.is_dir():
                raise IsADirectoryError(f"{target_path} is a directory")
            weights_file = target_path
            meta_file = target_path.with_suffix(".json")
            _validate_safe_path(meta_file)
            weights_file.parent.mkdir(parents=True, exist_ok=True)
            metadata = {
                "format_version": FISHER_FORMAT_VERSION,
                "mode": self.mode,
                "n_prompts": int(self.n_prompts),
                "damping": float(self.damping),
                "weights_file": weights_file.name,
                "modules": module_entries,
            }
            tmp_weights = weights_file.with_name(
                f".{weights_file.name}.tmp-{uuid.uuid4().hex}"
            )
            tmp_meta = meta_file.with_name(f".{meta_file.name}.tmp-{uuid.uuid4().hex}")
            try:
                save_file(
                    tensors,
                    str(tmp_weights),
                    metadata={
                        "format_version": FISHER_FORMAT_VERSION,
                        "mode": self.mode,
                    },
                )
                tmp_meta.write_text(
                    json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
                )
                os.replace(tmp_weights, weights_file)
                os.replace(tmp_meta, meta_file)
            finally:
                tmp_weights.unlink(missing_ok=True)
                tmp_meta.unlink(missing_ok=True)
            return weights_file

        # Directory mode
        if target_path.exists() and not target_path.is_dir():
            raise FileExistsError(
                f"Output path {target_path} exists and is not a directory"
            )
        metadata = {
            "format_version": FISHER_FORMAT_VERSION,
            "mode": self.mode,
            "n_prompts": int(self.n_prompts),
            "damping": float(self.damping),
            "weights_file": _DIR_WEIGHTS_NAME,
            "modules": module_entries,
        }
        target_path.parent.mkdir(parents=True, exist_ok=True)
        can_stage_dir = (not target_path.exists()) or (not any(target_path.iterdir()))
        if can_stage_dir:
            staging_dir = (
                target_path.parent / f".{target_path.name}.tmp-{uuid.uuid4().hex}"
            )
            staging_dir.mkdir()
            try:
                save_file(
                    tensors,
                    str(staging_dir / _DIR_WEIGHTS_NAME),
                    metadata={
                        "format_version": FISHER_FORMAT_VERSION,
                        "mode": self.mode,
                    },
                )
                (staging_dir / _DIR_META_NAME).write_text(
                    json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
                )
                if target_path.exists():
                    target_path.rmdir()
                staging_dir.rename(target_path)
            except BaseException:
                shutil.rmtree(staging_dir, ignore_errors=True)
                raise
            return target_path

        # Existing non-empty directory: atomically replace both files after checking symlinks.
        weights_file = _validate_relative_filename(_DIR_WEIGHTS_NAME, target_path)
        meta_file = _validate_relative_filename(_DIR_META_NAME, target_path)
        tmp_weights = target_path / f".{_DIR_WEIGHTS_NAME}.tmp-{uuid.uuid4().hex}"
        tmp_meta = target_path / f".{_DIR_META_NAME}.tmp-{uuid.uuid4().hex}"
        try:
            save_file(
                tensors,
                str(tmp_weights),
                metadata={"format_version": FISHER_FORMAT_VERSION, "mode": self.mode},
            )
            tmp_meta.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_weights, weights_file)
            os.replace(tmp_meta, meta_file)
        finally:
            tmp_weights.unlink(missing_ok=True)
            tmp_meta.unlink(missing_ok=True)
        return target_path

    @classmethod
    def load(cls, path: str | Path) -> FisherProfile:
        """Load and strictly validate a saved ``FisherProfile``."""
        source_path = Path(path)
        _validate_safe_path(source_path)
        if not source_path.exists():
            raise FileNotFoundError(f"FisherProfile path {source_path} does not exist")

        if source_path.is_dir():
            base_dir = source_path
            meta_file = _validate_relative_filename(_DIR_META_NAME, base_dir)
            if not meta_file.is_file():
                raise FileNotFoundError(f"Missing metadata file {meta_file}")
            raw_meta = json.loads(
                meta_file.read_text(encoding="utf-8"),
                object_pairs_hook=_reject_duplicate_keys,
            )
            weights_name = raw_meta.get("weights_file", _DIR_WEIGHTS_NAME)
            weights_file = _validate_relative_filename(weights_name, base_dir)
        elif source_path.suffix == ".safetensors":
            base_dir = source_path.parent
            weights_file = source_path
            meta_file = source_path.with_suffix(".json")
            _validate_safe_path(meta_file)
            if not meta_file.is_file():
                raise FileNotFoundError(f"Missing metadata file {meta_file}")
            raw_meta = json.loads(
                meta_file.read_text(encoding="utf-8"),
                object_pairs_hook=_reject_duplicate_keys,
            )
            declared_weights = raw_meta.get("weights_file")
            if declared_weights is not None:
                resolved_declared = _validate_relative_filename(
                    declared_weights, base_dir
                )
                if resolved_declared.resolve() != weights_file.resolve():
                    raise ValueError(
                        f"Metadata weights_file {declared_weights!r} does not match {weights_file.name!r}"
                    )
        elif source_path.suffix == ".json":
            base_dir = source_path.parent
            meta_file = source_path
            raw_meta = json.loads(
                meta_file.read_text(encoding="utf-8"),
                object_pairs_hook=_reject_duplicate_keys,
            )
            weights_name = raw_meta.get("weights_file")
            if not isinstance(weights_name, str):
                raise ValueError(f"{meta_file} missing valid 'weights_file'")
            weights_file = _validate_relative_filename(weights_name, base_dir)
        else:
            raise ValueError(
                f"Unsupported FisherProfile path {source_path}: expected directory, "
                ".safetensors, or .json"
            )

        if not weights_file.is_file():
            raise FileNotFoundError(f"Missing weights file {weights_file}")

        if not isinstance(raw_meta, dict):
            raise TypeError("Fisher metadata must be a JSON object")
        version = raw_meta.get("format_version")
        if version != FISHER_FORMAT_VERSION:
            raise ValueError(f"Unsupported FisherProfile format_version {version!r}")

        mode = raw_meta.get("mode")
        if mode not in ("activation_kfac", "empirical_fisher"):
            raise ValueError(f"Invalid FisherProfile mode {mode!r}")
        n_prompts = raw_meta.get("n_prompts")
        if (
            isinstance(n_prompts, bool)
            or not isinstance(n_prompts, int)
            or n_prompts < 0
        ):
            raise ValueError(f"Invalid n_prompts {n_prompts!r}")
        damping = raw_meta.get("damping")
        if (
            isinstance(damping, bool)
            or not isinstance(damping, (int, float))
            or not math.isfinite(float(damping))
            or float(damping) < 0.0
        ):
            raise ValueError(f"Invalid damping {damping!r}")

        entries = raw_meta.get("modules")
        if not isinstance(entries, list):
            raise TypeError("Fisher metadata 'modules' must be a list")

        modules: dict[str, ModuleCurvature] = {}
        with safe_open(str(weights_file), framework="pt", device="cpu") as sf:
            available_keys = set(sf.keys())
            for entry in entries:
                if not isinstance(entry, dict):
                    raise TypeError("Each module entry must be a JSON object")
                module_name = entry.get("module_name")
                prefix = entry.get("tensor_prefix")
                if not isinstance(module_name, str):
                    raise TypeError(f"Invalid module_name {module_name!r}")
                if module_name in modules:
                    raise ValueError(f"Duplicate module_name {module_name!r}")
                if not isinstance(prefix, str) or _PREFIX_RE.fullmatch(prefix) is None:
                    raise ValueError(f"Invalid tensor_prefix {prefix!r}")

                in_key = f"{prefix}.input_diag"
                out_key = f"{prefix}.output_diag"
                if in_key not in available_keys or out_key not in available_keys:
                    raise ValueError(
                        f"Missing required tensors for module {module_name!r}"
                    )
                input_diag = sf.get_tensor(in_key).to(torch.float32)
                output_diag = sf.get_tensor(out_key).to(torch.float32)

                expected_d_in = entry.get("d_in")
                expected_d_out = entry.get("d_out")
                if expected_d_in is not None and input_diag.shape != (expected_d_in,):
                    raise ValueError(
                        f"input_diag shape mismatch for {module_name!r}: "
                        f"got {tuple(input_diag.shape)}, expected ({expected_d_in},)"
                    )
                if expected_d_out is not None and output_diag.shape != (
                    expected_d_out,
                ):
                    raise ValueError(
                        f"output_diag shape mismatch for {module_name!r}: "
                        f"got {tuple(output_diag.shape)}, expected ({expected_d_out},)"
                    )

                input_factors: tuple[Tensor, Tensor] | None = None
                if entry.get("has_input_factors"):
                    u_key = f"{prefix}.input_U"
                    e_key = f"{prefix}.input_eig"
                    if u_key not in available_keys or e_key not in available_keys:
                        raise ValueError(
                            f"Missing input_factors tensors for module {module_name!r}"
                        )
                    input_factors = (
                        sf.get_tensor(u_key).to(torch.float32),
                        sf.get_tensor(e_key).to(torch.float32),
                    )

                entry_mode = entry.get("mode", mode)
                if entry_mode not in ("activation_kfac", "empirical_fisher"):
                    raise ValueError(f"Invalid mode {entry_mode!r} for {module_name!r}")

                raw_n_samples = entry.get("n_samples", 0)
                if (
                    isinstance(raw_n_samples, bool)
                    or not isinstance(raw_n_samples, int)
                    or raw_n_samples < 0
                ):
                    raise ValueError(
                        f"Invalid n_samples {raw_n_samples!r} for {module_name!r}"
                    )
                raw_n_grad = entry.get("n_grad")
                if raw_n_grad is None:
                    entry_n_grad = (
                        raw_n_samples if entry_mode == "empirical_fisher" else 0
                    )
                elif (
                    isinstance(raw_n_grad, bool)
                    or not isinstance(raw_n_grad, int)
                    or raw_n_grad < 0
                ):
                    raise ValueError(
                        f"Invalid n_grad {raw_n_grad!r} for {module_name!r}"
                    )
                else:
                    entry_n_grad = raw_n_grad

                curv = ModuleCurvature(
                    module_name=module_name,
                    input_diag=input_diag,
                    output_diag=output_diag,
                    n_samples=raw_n_samples,
                    damping=float(entry.get("damping", damping)),
                    mode=cast(FisherMode, entry_mode),
                    input_factors=input_factors,
                    n_grad=entry_n_grad,
                )
                _validate_curvature(curv)
                modules[module_name] = curv

        return cls(
            modules=modules,
            mode=mode,
            n_prompts=n_prompts,
            damping=float(damping),
        )


class _StreamingSecondMomentSketch:
    """Streaming top-k second-moment eigenspace estimator in O(d_in * max_rank) memory.

    Maintains a compressed FP64 sketch matrix S ([q, d_in]) with S^T S approximating
    sum_t x_t x_t^T, without ever materializing a dense [d_in, d_in] covariance matrix.
    """

    def __init__(self, max_rank: int) -> None:
        self.max_rank = max_rank
        self._sketch_cap: int = 0
        self._buffer: list[Tensor] = []
        self._buffered_rows: int = 0

    def update(self, x_cpu_f64: Tensor) -> None:
        if self.max_rank <= 0 or x_cpu_f64.shape[0] == 0:
            return
        d_in = x_cpu_f64.shape[1]
        if self._sketch_cap == 0:
            self._sketch_cap = min(d_in, max(self.max_rank * 2, self.max_rank + 8))

        # Stream in exact bounded slices so buffered rows never exceed 2 * sketch_cap.
        limit = max(2 * self._sketch_cap, 1)
        pos = 0
        total_rows = int(x_cpu_f64.shape[0])
        while pos < total_rows:
            room = max(limit - self._buffered_rows, 1)
            chunk = x_cpu_f64[pos : pos + room]
            self._buffer.append(chunk)
            self._buffered_rows += int(chunk.shape[0])
            pos += int(chunk.shape[0])
            if self._buffered_rows >= limit:
                self._compress()

    def _compress(self) -> None:
        if not self._buffer:
            return
        stacked = (
            self._buffer[0]
            if len(self._buffer) == 1
            else torch.cat(self._buffer, dim=0)
        )
        _, s, vh = torch.linalg.svd(stacked, full_matrices=False)
        k = min(self._sketch_cap, int(s.shape[0]))
        compressed = (s[:k].unsqueeze(1) * vh[:k]).contiguous()
        self._buffer = [compressed]
        self._buffered_rows = k

    def finalize(self, n_samples: int) -> tuple[Tensor, Tensor] | None:
        if self.max_rank <= 0 or n_samples <= 0 or not self._buffer:
            return None
        stacked = (
            self._buffer[0]
            if len(self._buffer) == 1
            else torch.cat(self._buffer, dim=0)
        )
        _, s, vh = torch.linalg.svd(stacked, full_matrices=False)
        if s.numel() == 0 or float(s[0].item()) <= 0.0:
            d_in = stacked.shape[1]
            return (
                torch.empty((d_in, 0), dtype=torch.float32),
                torch.empty((0,), dtype=torch.float32),
            )
        tol = torch.finfo(torch.float64).eps * max(stacked.shape) * float(s[0].item())
        num_rank = int((s > tol).sum().item())
        k = min(self.max_rank, num_rank)
        if k == 0:
            d_in = stacked.shape[1]
            return (
                torch.empty((d_in, 0), dtype=torch.float32),
                torch.empty((0,), dtype=torch.float32),
            )
        u_f64 = vh[:k].T.contiguous()
        signs = torch.sign(u_f64.gather(0, u_f64.abs().argmax(dim=0, keepdim=True)))
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        u_f64 = u_f64 * signs
        eig_f64 = (s[:k].square() / float(n_samples)).clamp_min(0.0).contiguous()
        return u_f64.to(torch.float32), eig_f64.to(torch.float32)


class _ModuleStats:
    """FP64 CPU accumulator for a single hooked module."""

    def __init__(self, max_rank: int) -> None:
        self.in_sq_sum: Tensor | None = None
        self.n_in: int = 0
        self.out_count: int = 0
        self.out_mean: Tensor | None = None
        self.out_m2: Tensor | None = None
        self.grad_sq_sum: Tensor | None = None
        self.n_grad: int = 0
        self.sketch = _StreamingSecondMomentSketch(max_rank=max_rank)

    def add_input(self, x_2d: Tensor) -> None:
        if x_2d.shape[0] == 0:
            return
        x_f64 = x_2d.detach().to(device="cpu", dtype=torch.float64)
        sq = x_f64.square().sum(dim=0)
        if self.in_sq_sum is None:
            self.in_sq_sum = sq
        else:
            self.in_sq_sum = self.in_sq_sum + sq
        self.n_in += int(x_f64.shape[0])
        self.sketch.update(x_f64)

    def add_output_activation(self, y_2d: Tensor) -> None:
        n_b = int(y_2d.shape[0])
        if n_b == 0:
            return
        y_f64 = y_2d.detach().to(device="cpu", dtype=torch.float64)
        mean_b = y_f64.mean(dim=0)
        m2_b = (y_f64 - mean_b).square().sum(dim=0)
        if self.out_mean is None or self.out_m2 is None or self.out_count == 0:
            self.out_count = n_b
            self.out_mean = mean_b
            self.out_m2 = m2_b
        else:
            n_a = self.out_count
            total = n_a + n_b
            delta = mean_b - self.out_mean
            self.out_mean = self.out_mean + delta * (n_b / total)
            self.out_m2 = self.out_m2 + m2_b + delta.square() * (n_a * n_b / total)
            self.out_count = total

    def add_output_grad(self, g_2d: Tensor, *, count: int | None = None) -> None:
        n_add = int(g_2d.shape[0]) if count is None else int(count)
        if g_2d.shape[0] == 0 or n_add <= 0:
            return
        g_f64 = g_2d.detach().to(device="cpu", dtype=torch.float64)
        sq = g_f64.square().sum(dim=0)
        if self.grad_sq_sum is None:
            self.grad_sq_sum = sq
        else:
            self.grad_sq_sum = self.grad_sq_sum + sq
        self.n_grad += n_add


def _unwrap_nn_module(model: Any) -> nn.Module:
    if isinstance(model, nn.Module):
        return model
    inner = getattr(model, "model", None)
    if isinstance(inner, nn.Module):
        return inner
    raise TypeError(
        f"Expected an nn.Module or Model wrapper with .model attribute, got {type(model).__name__}"
    )


def _infer_model_device(nn_model: nn.Module) -> torch.device:
    for param in nn_model.parameters():
        if not param.is_meta:
            return param.device
    for buf in nn_model.buffers():
        if not buf.is_meta:
            return buf.device
    return torch.device("cpu")


def _infer_module_dims(module: nn.Module) -> tuple[int, int] | None:
    base = getattr(module, "base_layer", module)
    in_f = getattr(base, "in_features", None)
    out_f = getattr(base, "out_features", None)
    if isinstance(in_f, int) and isinstance(out_f, int) and in_f > 0 and out_f > 0:
        return out_f, in_f
    weight = getattr(base, "weight", None)
    if isinstance(weight, Tensor) and weight.ndim == 2:
        return int(weight.shape[0]), int(weight.shape[1])
    return None


def _move_to_device(obj: Any, target_device: torch.device) -> Any:
    if isinstance(obj, Tensor):
        return obj.detach().to(device=target_device)
    if isinstance(obj, Mapping):
        return {k: _move_to_device(v, target_device) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_move_to_device(v, target_device) for v in obj)
    if isinstance(obj, list):
        return [_move_to_device(v, target_device) for v in obj]
    return obj


def _flatten_with_mask(tensor: Tensor, mask: Tensor | None) -> Tensor:
    if tensor.ndim == 1:
        return tensor.unsqueeze(0)
    if mask is not None:
        if (
            tensor.ndim == 3
            and mask.ndim == 2
            and tuple(tensor.shape[:2]) == tuple(mask.shape)
        ):
            bool_mask = mask.to(device=tensor.device, dtype=torch.bool)
            return tensor[bool_mask]
        if tensor.ndim == 2:
            if mask.ndim == 2:
                expected_rows = int(mask.shape[0]) * int(mask.shape[1])
                if int(tensor.shape[0]) == expected_rows:
                    bool_mask = mask.reshape(-1).to(
                        device=tensor.device, dtype=torch.bool
                    )
                    return tensor[bool_mask]
                raise ValueError(
                    f"Hooked 2D tensor has {tensor.shape[0]} rows, which does not "
                    f"match active attention_mask shape {tuple(mask.shape)} "
                    f"(expected {expected_rows} rows)"
                )
            if mask.ndim == 1:
                if int(tensor.shape[0]) == int(mask.shape[0]):
                    bool_mask = mask.to(device=tensor.device, dtype=torch.bool)
                    return tensor[bool_mask]
                raise ValueError(
                    f"Hooked 2D tensor has {tensor.shape[0]} rows, which does not "
                    f"match active 1D attention_mask length {mask.shape[0]}"
                )
            expected_rows = int(mask.numel())
            if int(tensor.shape[0]) == expected_rows:
                bool_mask = mask.reshape(-1).to(device=tensor.device, dtype=torch.bool)
                return tensor[bool_mask]
            raise ValueError(
                f"Hooked 2D tensor has {tensor.shape[0]} rows, which does not "
                f"match active attention_mask shape {tuple(mask.shape)} "
                f"(expected {expected_rows} rows)"
            )
    return tensor.reshape(-1, tensor.shape[-1])


def _extract_logits(output: Any) -> Tensor:
    if hasattr(output, "logits") and isinstance(output.logits, Tensor):
        return cast(Tensor, output.logits)
    if isinstance(output, Tensor):
        return output
    if isinstance(output, tuple) and output and isinstance(output[0], Tensor):
        return output[0]
    raise TypeError(
        f"Cannot extract logits from model output of type {type(output).__name__}"
    )


def _compute_empirical_nll_loss(
    output: Any,
    batch_on_device: Any,
    explicit_labels: Tensor | None,
    attention_mask: Tensor | None,
) -> tuple[Tensor | None, int]:
    """Compute sum-reduced next-token (or classification) cross-entropy loss.

    Returns ``(loss, n_labelled)`` where ``n_labelled`` is the exact number of
    non-ignored (``!= -100``) target tokens contributing to ``loss``. Using
    ``reduction='sum'`` makes per-token backpropagated gradients ``dL/dy_t``
    strictly invariant to batch size, so normalizing ``sum(g_out^2)`` by
    ``n_labelled`` recovers the exact empirical Fisher factor without dilution
    from masked prompt or padding tokens.
    """
    logits = _extract_logits(output)
    if not logits.is_floating_point():
        raise TypeError(f"Expected floating-point logits, got {logits.dtype}")

    logits_f32 = logits.to(dtype=torch.float32)

    if logits_f32.ndim == 3:
        bsz, seq_len, vocab = logits_f32.shape
        labels: Tensor | None = explicit_labels
        if labels is None and isinstance(batch_on_device, Mapping):
            raw_ids = batch_on_device.get("input_ids")
            if isinstance(raw_ids, Tensor) and not raw_ids.is_floating_point():
                labels = raw_ids
        elif (
            labels is None
            and isinstance(batch_on_device, Tensor)
            and not batch_on_device.is_floating_point()
        ):
            labels = batch_on_device

        if labels is not None:
            labels = labels.to(device=logits_f32.device, dtype=torch.long)
            if labels.shape == (bsz, seq_len):
                if seq_len < 2:
                    return None, 0
                shift_logits = logits_f32[:, :-1, :].reshape(-1, vocab)
                shift_labels = labels[:, 1:].clone()
                if attention_mask is not None and attention_mask.shape == (
                    bsz,
                    seq_len,
                ):
                    mask_dev = attention_mask.to(device=logits_f32.device)
                    pad_mask = (mask_dev[:, 1:] == 0) | (mask_dev[:, :-1] == 0)
                    shift_labels = shift_labels.masked_fill(pad_mask, -100)
                flat_labels = shift_labels.reshape(-1)
            elif labels.shape == (bsz, seq_len - 1) and seq_len >= 2:
                shift_logits = logits_f32[:, :-1, :].reshape(-1, vocab)
                shift_labels = labels.clone()
                if attention_mask is not None and attention_mask.shape == (
                    bsz,
                    seq_len,
                ):
                    mask_dev = attention_mask.to(device=logits_f32.device)
                    pad_mask = (mask_dev[:, 1:] == 0) | (mask_dev[:, :-1] == 0)
                    shift_labels = shift_labels.masked_fill(pad_mask, -100)
                flat_labels = shift_labels.reshape(-1)
            else:
                raise ValueError(
                    f"Labels shape {tuple(labels.shape)} incompatible with logits shape "
                    f"{tuple(logits_f32.shape)}"
                )
            n_labelled = int((flat_labels != -100).sum().item())
            if n_labelled == 0:
                return None, 0
            return (
                F.cross_entropy(
                    shift_logits, flat_labels, ignore_index=-100, reduction="sum"
                ),
                n_labelled,
            )

        # Fallback for float-input sequence models with no integer token IDs.
        if attention_mask is not None and attention_mask.shape == (bsz, seq_len):
            valid_mask = attention_mask.to(device=logits_f32.device, dtype=torch.bool)
            n_valid = int(valid_mask.sum().item())
            if n_valid == 0:
                return None, 0
            valid_logits = logits_f32[valid_mask]
            if vocab >= 2:
                pseudo_targets = valid_logits.detach().argmax(dim=-1)
                return (
                    F.cross_entropy(valid_logits, pseudo_targets, reduction="sum"),
                    n_valid,
                )
            return 0.5 * valid_logits.square().sum(), n_valid

        if vocab >= 2:
            flat_logits = logits_f32.reshape(-1, vocab)
            pseudo_targets = flat_logits.detach().argmax(dim=-1)
            return (
                F.cross_entropy(flat_logits, pseudo_targets, reduction="sum"),
                bsz * seq_len,
            )
        return 0.5 * logits_f32.square().sum(), bsz * seq_len

    if logits_f32.ndim == 2:
        bsz, vocab = logits_f32.shape
        if explicit_labels is not None:
            flat_labels = explicit_labels.to(
                device=logits_f32.device, dtype=torch.long
            ).reshape(-1)
            if flat_labels.shape[0] != bsz:
                raise ValueError(
                    f"Labels length {flat_labels.shape[0]} does not match batch size {bsz}"
                )
            n_labelled = int((flat_labels != -100).sum().item())
            if n_labelled == 0:
                return None, 0
            return (
                F.cross_entropy(
                    logits_f32, flat_labels, ignore_index=-100, reduction="sum"
                ),
                n_labelled,
            )
        if vocab >= 2:
            pseudo_targets = logits_f32.detach().argmax(dim=-1)
            return F.cross_entropy(logits_f32, pseudo_targets, reduction="sum"), bsz
        return 0.5 * logits_f32.square().sum(), bsz

    n_items = int(logits_f32.shape[0]) if logits_f32.ndim >= 1 else 1
    return 0.5 * logits_f32.square().sum(), max(n_items, 1)


def _batch_prompt_count(batch: Any) -> int:
    if isinstance(batch, Tensor):
        return int(batch.shape[0]) if batch.ndim >= 1 else 1
    if isinstance(batch, Mapping):
        for key in ("input_ids", "inputs_embeds", "x"):
            val = batch.get(key)
            if isinstance(val, Tensor) and val.ndim >= 1:
                return int(val.shape[0])
        for val in batch.values():
            if isinstance(val, Tensor) and val.ndim >= 1:
                return int(val.shape[0])
        return 1
    if isinstance(batch, (tuple, list)) and batch:
        first = batch[0]
        if isinstance(first, Tensor) and first.ndim >= 1:
            return int(first.shape[0])
    return 1


def estimate_fisher_curvature(
    model: Any,
    module_names: Sequence[str],
    calibration_batches: Iterable[Any],
    *,
    mode: FisherMode = "activation_kfac",
    damping: float = 1e-4,
    max_rank: int = 32,
    device: str | torch.device | None = None,
) -> FisherProfile:
    """Estimate per-module K-FAC / Fisher curvature across calibration batches.

    Modes:
      - ``"activation_kfac"``: Gradient-free forward-hook pass computing input
        second-moment diagonal ``E[x^2]``, optional top-``max_rank`` streaming
        second-moment eigenvectors, and output sensitivity ``E[(y - E[y])^2]``
        (unit vector when variance is zero). Works under ``torch.no_grad()`` on
        frozen and 4-bit quantized models.
      - ``"empirical_fisher"``: Lightweight forward+backward pass of next-token
        cross-entropy loss with ``torch.enable_grad()`` attached strictly to
        target module outputs (no base-weight gradients allocated), computing
        true K-FAC diagonals ``A_diag = E[x^2]`` and ``G_diag = E[(dL/dy)^2]``.
    """
    if mode not in ("activation_kfac", "empirical_fisher"):
        raise ValueError(f"Unsupported Fisher mode {mode!r}")
    if not math.isfinite(damping) or damping < 0.0:
        raise ValueError(f"damping must be finite and non-negative, got {damping}")
    if isinstance(max_rank, bool) or max_rank < 0:
        raise ValueError(f"max_rank must be a non-negative integer, got {max_rank!r}")

    nn_model = _unwrap_nn_module(model)
    unique_names = list(dict.fromkeys(module_names))
    if not unique_names:
        raise ValueError("module_names must be non-empty")

    named_modules = dict(nn_model.named_modules())
    target_modules: dict[str, nn.Module] = {}
    for name in unique_names:
        if name not in named_modules:
            raise KeyError(f"Module {name!r} not found in model")
        target_modules[name] = named_modules[name]

    target_device = (
        torch.device(device) if device is not None else _infer_model_device(nn_model)
    )
    stats: dict[str, _ModuleStats] = {
        name: _ModuleStats(max_rank=max_rank) for name in unique_names
    }

    current_mask_box: list[Tensor | None] = [None]
    current_labelled_count_box: list[int | None] = [None]
    forward_handles: list[RemovableHandle] = []
    tensor_grad_handles: list[RemovableHandle] = []

    def _make_activation_hook(mod_name: str):
        def _hook(
            _module: nn.Module,
            inputs: tuple[Any, ...],
            output: Any,
        ) -> None:
            if not inputs or not isinstance(inputs[0], Tensor):
                return
            y_tensor = (
                output[0]
                if isinstance(output, tuple)
                and output
                and isinstance(output[0], Tensor)
                else output
            )
            if not isinstance(y_tensor, Tensor):
                return
            mask = current_mask_box[0]
            stats[mod_name].add_input(_flatten_with_mask(inputs[0], mask))
            stats[mod_name].add_output_activation(_flatten_with_mask(y_tensor, mask))

        return _hook

    def _make_empirical_hook(mod_name: str):
        def _hook(
            _module: nn.Module,
            inputs: tuple[Any, ...],
            output: Any,
        ) -> Any:
            if not inputs or not isinstance(inputs[0], Tensor):
                return output
            is_tuple = isinstance(output, tuple)
            y_tensor = output[0] if (is_tuple and output) else output
            if not isinstance(y_tensor, Tensor) or not y_tensor.is_floating_point():
                return output

            mask = current_mask_box[0]
            stats[mod_name].add_input(_flatten_with_mask(inputs[0], mask))

            # Enable gradients strictly on target module outputs without detaching
            # any upstream target module that already made y_tensor require grad.
            # Return a non-leaf clone when creating a new leaf so downstream
            # in-place ops (e.g. ReLU(inplace=True)) remain autograd-safe.
            def _on_grad(grad: Tensor) -> None:
                g_2d = _flatten_with_mask(grad, mask)
                labelled_count = current_labelled_count_box[0]
                count = (
                    labelled_count if labelled_count is not None else int(g_2d.shape[0])
                )
                if g_2d.shape[0] == 0 or count <= 0:
                    return
                stats[mod_name].add_output_grad(g_2d, count=count)

            if y_tensor.requires_grad:
                tensor_grad_handles.append(y_tensor.register_hook(_on_grad))
                return output

            y_leaf = y_tensor.detach().requires_grad_(True)
            tensor_grad_handles.append(y_leaf.register_hook(_on_grad))
            y_tracked = y_leaf.clone()
            if is_tuple:
                return (y_tracked, *output[1:])
            return y_tracked

        return _hook

    saved_training_modes: list[tuple[nn.Module, bool]] = [
        (mod, mod.training) for mod in nn_model.modules()
    ]
    saved_param_requires_grad: list[tuple[nn.Parameter, bool]] = []
    n_prompts = 0
    n_batches = 0

    try:
        nn_model.eval()
        if mode == "empirical_fisher":
            # Freeze all parameters temporarily so backward never computes or
            # allocates base-weight gradients (only target-output activation grads).
            for param in nn_model.parameters():
                saved_param_requires_grad.append((param, param.requires_grad))
                if param.requires_grad:
                    param.requires_grad_(False)

        for name, mod in target_modules.items():
            hook_fn = (
                _make_activation_hook(name)
                if mode == "activation_kfac"
                else _make_empirical_hook(name)
            )
            forward_handles.append(mod.register_forward_hook(hook_fn))

        for raw_batch in calibration_batches:
            n_batches += 1
            n_prompts += _batch_prompt_count(raw_batch)

            explicit_labels: Tensor | None = None
            attention_mask: Tensor | None = None
            batch_on_device = _move_to_device(raw_batch, target_device)

            if isinstance(batch_on_device, Mapping):
                raw_mask = batch_on_device.get("attention_mask")
                if isinstance(raw_mask, Tensor):
                    attention_mask = raw_mask
                raw_labels = batch_on_device.get("labels")
                if isinstance(raw_labels, Tensor):
                    explicit_labels = raw_labels
                call_kwargs = dict(batch_on_device)
                # Strip labels before forward: activation_kfac is gradient-free and
                # empirical_fisher computes sum-reduced cross-entropy itself.
                call_kwargs.pop("labels", None)
                call_args: tuple[Any, ...] = ()
            elif (
                isinstance(batch_on_device, tuple)
                and len(batch_on_device) == 2
                and isinstance(batch_on_device[0], Tensor)
                and isinstance(batch_on_device[1], Tensor)
                and not batch_on_device[1].is_floating_point()
            ):
                call_args = (batch_on_device[0],)
                call_kwargs = {}
                explicit_labels = batch_on_device[1]
            elif isinstance(batch_on_device, Tensor):
                call_args = (batch_on_device,)
                call_kwargs = {}
            else:
                raise TypeError(
                    "Each calibration batch must be a Tensor, a (Tensor, labels) pair, "
                    f"or a Mapping of model kwargs; got {type(raw_batch).__name__}"
                )

            current_mask_box[0] = attention_mask
            try:
                if mode == "activation_kfac":
                    with torch.no_grad():
                        if call_kwargs:
                            nn_model(**call_kwargs)
                        else:
                            nn_model(*call_args)
                else:
                    with torch.enable_grad():
                        output = (
                            nn_model(**call_kwargs)
                            if call_kwargs
                            else nn_model(*call_args)
                        )
                        loss, n_labelled = _compute_empirical_nll_loss(
                            output,
                            batch_on_device,
                            explicit_labels,
                            attention_mask,
                        )
                        if loss is not None and loss.requires_grad and n_labelled > 0:
                            current_labelled_count_box[0] = n_labelled
                            loss.backward()
            finally:
                current_mask_box[0] = None
                current_labelled_count_box[0] = None
                for handle in tensor_grad_handles:
                    handle.remove()
                tensor_grad_handles.clear()
    finally:
        for handle in tensor_grad_handles:
            handle.remove()
        tensor_grad_handles.clear()
        for handle in forward_handles:
            handle.remove()
        forward_handles.clear()
        for param, prev_req in saved_param_requires_grad:
            if param.requires_grad != prev_req:
                param.requires_grad_(prev_req)
        for mod, prev_training in saved_training_modes:
            if mod.training != prev_training:
                mod.train(prev_training)
        for mod, prev_training in saved_training_modes:
            if mod.training != prev_training:
                mod.training = prev_training

    if n_batches == 0:
        raise ValueError("calibration_batches must yield at least one batch")

    modules_out: dict[str, ModuleCurvature] = {}
    for name in unique_names:
        st = stats[name]
        if st.n_in == 0 or st.in_sq_sum is None:
            dims = _infer_module_dims(target_modules[name])
            if dims is None:
                raise RuntimeError(
                    f"Module {name!r} was never invoked during calibration and its "
                    "input/output dimensions could not be inferred"
                )
            d_out, d_in = dims
            input_diag = torch.zeros(d_in, dtype=torch.float32)
            output_diag = (
                torch.ones(d_out, dtype=torch.float32)
                if mode == "activation_kfac"
                else torch.zeros(d_out, dtype=torch.float32)
            )
            input_factors = None
            n_samples = 0
            n_grad = 0
        else:
            input_diag = (
                (st.in_sq_sum / float(st.n_in))
                .clamp_min(0.0)
                .to(torch.float32)
                .contiguous()
            )
            input_factors = st.sketch.finalize(st.n_in)
            if mode == "activation_kfac":
                assert st.out_m2 is not None and st.out_count > 0
                variance = (st.out_m2 / float(st.out_count)).clamp_min(0.0)
                if float(variance.max().item()) <= 1e-18:
                    output_diag = torch.ones(variance.shape[0], dtype=torch.float32)
                else:
                    output_diag = variance.to(torch.float32).contiguous()
                n_samples = st.n_in
                n_grad = 0
            else:
                n_samples = st.n_in
                n_grad = st.n_grad
                if st.n_grad > 0 and st.grad_sq_sum is not None:
                    output_diag = (
                        (st.grad_sq_sum / float(st.n_grad))
                        .clamp_min(0.0)
                        .to(torch.float32)
                        .contiguous()
                    )
                else:
                    dims = _infer_module_dims(target_modules[name])
                    if dims is None:
                        raise RuntimeError(
                            f"Module {name!r} received no gradients during empirical_fisher "
                            "calibration and its output dimension could not be inferred"
                        )
                    d_out, _ = dims
                    output_diag = torch.zeros(d_out, dtype=torch.float32)

        curv = ModuleCurvature(
            module_name=name,
            input_diag=input_diag,
            output_diag=output_diag,
            n_samples=n_samples,
            damping=float(damping),
            mode=mode,
            input_factors=input_factors,
            n_grad=n_grad,
        )
        _validate_curvature(curv)
        modules_out[name] = curv

    return FisherProfile(
        modules=modules_out,
        mode=mode,
        n_prompts=n_prompts,
        damping=float(damping),
    )


def curvature_weighted_delta(
    delta: Tensor,
    curvature: ModuleCurvature,
    *,
    strength: float = 1.0,
    preserve_frobenius_norm: bool = False,
    damping: float | None = None,
    use_input_factors: bool = False,
    strict: bool = False,
) -> Tensor:
    """Apply inverse-curvature preconditioning ``D_out^{-s/2} @ delta @ D_in^{-s/2}``.

    Steers edits into flat low-curvature valleys while protecting brittle
    high-curvature weights. Uses a positive damping floor so zero curvature
    never divides by zero. For unmeasured modules (``not curvature.is_measured``),
    returns ``delta`` unchanged (identity scale ``1.0``) unless ``strict=True``,
    in which case ``ValueError`` is raised.
    """
    _validate_curvature(curvature)
    if delta.ndim != 2:
        raise ValueError(
            f"delta must be a 2D [d_out, d_in] tensor, got shape {tuple(delta.shape)}"
        )
    if not delta.is_floating_point():
        raise ValueError(f"delta must be floating-point, got {delta.dtype}")

    d_out = curvature.output_diag.shape[0]
    d_in = curvature.input_diag.shape[0]
    if tuple(delta.shape) != (d_out, d_in):
        raise ValueError(
            f"delta shape {tuple(delta.shape)} does not match curvature shape ({d_out}, {d_in})"
        )
    if not math.isfinite(strength) or strength < 0.0:
        raise ValueError(f"strength must be finite and non-negative, got {strength}")

    eff_damping = curvature.damping if damping is None else float(damping)
    if not math.isfinite(eff_damping) or eff_damping < 0.0:
        raise ValueError(f"damping must be finite and non-negative, got {eff_damping}")

    if not curvature.is_measured:
        if strict:
            raise ValueError(
                f"Module {curvature.module_name!r} is unmeasured "
                f"(mode={curvature.mode!r}, n_samples={curvature.n_samples}, "
                f"n_grad={curvature.n_grad})"
            )
        return delta.clone()

    if strength == 0.0:
        return delta.clone()

    lam = eff_damping if eff_damping > 0.0 else 1e-12
    work_dtype = (
        torch.float32
        if delta.device.type == "mps"
        else torch.promote_types(delta.dtype, torch.float32)
    )
    delta_work = delta.to(dtype=work_dtype)
    exp = -0.5 * float(strength)

    g_diag = curvature.output_diag.to(device=delta.device, dtype=work_dtype)
    out_scale = (g_diag + lam).pow(exp)

    if (
        use_input_factors
        and curvature.input_factors is not None
        and curvature.input_factors[1].numel() > 0
    ):
        u_in = curvature.input_factors[0].to(device=delta.device, dtype=work_dtype)
        eig_in = curvature.input_factors[1].to(device=delta.device, dtype=work_dtype)
        k = int(eig_in.shape[0])
        if k < d_in:
            in_trace = float(
                curvature.input_diag.detach()
                .to(device="cpu", dtype=torch.float64)
                .sum()
                .item()
            )
            eig_trace = float(
                curvature.input_factors[1]
                .detach()
                .to(device="cpu", dtype=torch.float64)
                .sum()
                .item()
            )
            rho = max(in_trace - eig_trace, 0.0) / float(d_in - k)
        else:
            rho = 0.0
        tail_pow = (rho + lam) ** exp
        spectral_diff = (eig_in + lam).pow(exp) - tail_pow
        scaled_left = out_scale.unsqueeze(1) * delta_work
        # ((rho + lam)(I - U U^T) + U diag(eig + lam) U^T)^{-s/2} without [d_in, d_in].
        precond = (
            tail_pow * scaled_left + ((scaled_left @ u_in) * spectral_diff) @ u_in.T
        )
    else:
        a_diag = curvature.input_diag.to(device=delta.device, dtype=work_dtype)
        in_scale = (a_diag + lam).pow(exp)
        precond = out_scale.unsqueeze(1) * delta_work * in_scale.unsqueeze(0)

    if preserve_frobenius_norm:
        orig_norm = torch.linalg.vector_norm(delta_work)
        new_norm = torch.linalg.vector_norm(precond)
        if (
            float(orig_norm.detach().item()) > 0.0
            and float(new_norm.detach().item()) > 0.0
        ):
            precond = precond * (orig_norm / new_norm)

    return precond.to(dtype=delta.dtype)


def fisher_delta_penalty(
    B: Tensor,
    A: Tensor,
    curvature: ModuleCurvature,
    *,
    scaling: float = 1.0,
) -> Tensor:
    """Exact dense-free quadratic Fisher penalty ``sum_{i,j} G_i A_j (scaling * (B A)_{ij})^2``.

    Evaluated strictly in ``O(r^2 (d_out + d_in))`` via the ``(r, r)`` Gram
    matrices ``M_B = B^T diag(G_diag) B`` and ``M_A = A diag(A_diag) A^T``,
    using ``Tr(M_B M_A) = sum(M_B * M_A)`` without ever materializing a dense
    ``[d_out, d_in]`` matrix in forward or backward passes.
    """
    _validate_curvature(curvature)
    if B.ndim != 2 or A.ndim != 2:
        raise ValueError(
            f"Expected 2D B and A tensors, got B={tuple(B.shape)}, A={tuple(A.shape)}"
        )
    if not B.is_floating_point() or not A.is_floating_point():
        raise ValueError(
            f"B and A must be floating-point tensors, got B={B.dtype}, A={A.dtype}"
        )
    if not math.isfinite(scaling):
        raise ValueError(f"scaling must be finite, got {scaling}")

    d_out = curvature.output_diag.shape[0]
    d_in = curvature.input_diag.shape[0]
    if B.shape[0] != d_out:
        raise ValueError(f"B rows ({B.shape[0]}) must match output_diag ({d_out})")
    if A.shape[1] != d_in:
        raise ValueError(f"A cols ({A.shape[1]}) must match input_diag ({d_in})")
    if B.shape[1] != A.shape[0]:
        raise ValueError(
            f"Inner rank mismatch: B has rank {B.shape[1]}, A has rank {A.shape[0]}"
        )

    device = B.device
    raw_dtype = torch.result_type(B, A)
    out_dtype = (
        torch.float32
        if device.type == "mps"
        else torch.promote_types(raw_dtype, torch.float32)
    )
    work_dtype = torch.float32 if device.type == "mps" else torch.float64

    B_w = B.to(device=device, dtype=work_dtype)
    A_w = A.to(device=device, dtype=work_dtype)
    g_diag = curvature.output_diag.to(device=device, dtype=work_dtype)
    a_diag = curvature.input_diag.to(device=device, dtype=work_dtype)

    # M_B = B^T diag(g) B  ([r, r]),  M_A = A diag(a) A^T  ([r, r])
    M_B = B_w.T @ (g_diag.unsqueeze(1) * B_w)
    M_A = (A_w * a_diag.unsqueeze(0)) @ A_w.T
    penalty = (float(scaling) ** 2) * (M_B * M_A).sum()
    return penalty.to(dtype=out_dtype)


def rank_module_sensitivity(profile: FisherProfile) -> list[tuple[str, float]]:
    """Rank modules from flattest (safest to edit) to most brittle.

    Sensitivity is the dimension-normalized mean diagonal Fisher curvature
    ``mean(output_diag) * mean(input_diag) = Tr(F_KFAC) / (d_out * d_in)``.
    Unmeasured modules (``not curv.is_measured``) are assigned ``float("inf")``
    and sorted last so cold or unrouted modules never appear safest to edit.
    """
    scored: list[tuple[str, float]] = []
    for name, curv in profile.modules.items():
        _validate_curvature(curv)
        if not curv.is_measured:
            scored.append((name, float("inf")))
            continue
        g_mean = float(
            curv.output_diag.detach()
            .to(device="cpu", dtype=torch.float64)
            .mean()
            .item()
        )
        a_mean = float(
            curv.input_diag.detach().to(device="cpu", dtype=torch.float64).mean().item()
        )
        scored.append((name, g_mean * a_mean))
    scored.sort(key=lambda item: (math.isinf(item[1]), item[1], item[0]))
    return scored
