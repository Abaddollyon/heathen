# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Heathen contributors

"""Streaming safetensors merger that applies an EditPlan without loading the model.

Shards are read and written as raw bytes, so peak memory is bounded by one tile of
rows (plus the adapter factors) regardless of model or shard size, and tensors that
are not edited are copied verbatim.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import uuid
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

import torch
import torch.linalg as LA
from safetensors import safe_open
from torch import Tensor

from ..contracts import EditMode, EditPlan, TargetEdit

SUPPORTED_PLAN_VERSIONS = ("1",)

SINGLE_FILE_NAME = "model.safetensors"
INDEX_FILE_NAME = "model.safetensors.index.json"

# If an edit shrinks a row below this fraction of its original norm, the remaining
# direction is dominated by FP32 rounding error and must not be scaled back up.
SINGULAR_ROW_THRESHOLD = 1e-6

_COPY_CHUNK_SIZE = 16 * 1024 * 1024

_EDITABLE_DTYPES = {
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}

_SIZE_UNITS = {
    "": 1,
    "B": 1,
    "KB": 10**3,
    "MB": 10**6,
    "GB": 10**9,
    "TB": 10**12,
    "KIB": 2**10,
    "MIB": 2**20,
    "GIB": 2**30,
    "TIB": 2**40,
}

# Other weight files in the snapshot hold the unmodified model (or training state),
# so shipping them next to the merged weights would be misleading.
_WEIGHT_SUFFIXES = (
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
    ".gguf",
    ".ggml",
    ".h5",
    ".msgpack",
    ".onnx",
    ".onnx_data",
    ".tflite",
    ".npz",
)
_PRIVATE_SUFFIXES = (".pem", ".key", ".pyc")


@dataclass(frozen=True)
class MergeManifest:
    """Description of a completed streaming merge."""

    output_dir: Path
    snapshot_dir: Path
    base_model: str
    base_revision: str | None
    algorithm: str
    # Whether fixed-magnitude norms were recomputed from the snapshot's own weights.
    rebased: bool
    # Tensor name -> output file name, as in the "weight_map" of a safetensors index.
    weight_map: dict[str, str]
    # Output file name -> total size of its tensors in bytes.
    shard_sizes: dict[str, int]
    # Sum of all tensor sizes in bytes.
    total_size: int
    # Edited tensor name -> edit mode. All other tensors are byte-identical copies.
    edited: dict[str, EditMode]
    copied_assets: list[str] = field(default_factory=list)
    # Snapshot path -> reason for not copying it.
    excluded_assets: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class _SourceTensor:
    name: str
    dtype: str
    shape: tuple[int, ...]
    path: Path
    offset: int
    size: int

    @property
    def header_entry(self) -> dict[str, Any]:
        return {"dtype": self.dtype, "shape": list(self.shape)}


def parse_size(size: int | str) -> int:
    """Parse a byte count such as 5000, "5GB" (decimal) or "5GiB" (binary)."""
    if isinstance(size, bool):
        raise TypeError("Shard size must be an integer or a string")

    if isinstance(size, int):
        result = size
    else:
        match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([A-Za-z]*)\s*", size)
        if match is None or match.group(2).upper() not in _SIZE_UNITS:
            raise ValueError(f"Invalid shard size: {size!r}")
        result = int(float(match.group(1)) * _SIZE_UNITS[match.group(2).upper()])

    if result <= 0:
        raise ValueError(f"Shard size must be positive, got {size!r}")
    return result


@contextmanager
def staged_output_dir(output_dir: Path) -> Generator[Path, None, None]:
    """Yield a sibling staging directory that replaces output_dir only on success."""
    if output_dir.is_symlink():
        raise FileExistsError(f"Output directory {output_dir} is a symbolic link")
    if output_dir.exists():
        if not output_dir.is_dir():
            raise FileExistsError(f"Output path {output_dir} is not a directory")
        if any(output_dir.iterdir()):
            raise FileExistsError(f"Output directory {output_dir} is not empty")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = output_dir.parent / f".{output_dir.name}.tmp-{uuid.uuid4().hex}"
    # Not using tempfile.mkdtemp here because its restrictive permissions
    # would carry over to the final directory.
    staging_dir.mkdir()
    try:
        yield staging_dir
        if output_dir.exists():
            # Fails if something was written there in the meantime.
            output_dir.rmdir()
        staging_dir.rename(output_dir)
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def validate_plan(edit_plan: EditPlan) -> None:
    """Check everything about an EditPlan that doesn't depend on the base weights."""
    if edit_plan.version not in SUPPORTED_PLAN_VERSIONS:
        raise ValueError(f"Unsupported edit plan version {edit_plan.version!r}")

    seen_keys: set[str] = set()
    seen_modules: set[str] = set()

    for target in edit_plan.targets:
        key = target.base_weight_key
        if key in seen_keys:
            raise ValueError(f"Duplicate edit target {key!r}")
        if target.module_name in seen_modules:
            raise ValueError(
                f"Ambiguous edit target: module {target.module_name!r} is mapped to multiple weights"
            )
        seen_keys.add(key)
        seen_modules.add(target.module_name)

        if target.mode not in ("additive", "fixed_magnitude"):
            raise ValueError(f"Unsupported edit mode {target.mode!r} for {key!r}")

        A, B = target.lora_A, target.lora_B
        if (
            A.ndim != 2
            or B.ndim != 2
            or A.shape[0] != B.shape[1]
            or A.shape[0] == 0
            or (B.shape[0], A.shape[1]) != tuple(target.shape)
        ):
            raise ValueError(
                f"Factor shapes B={tuple(B.shape)}, A={tuple(A.shape)} don't match "
                f"target shape {tuple(target.shape)} of {key!r}"
            )
        if not (
            A.is_floating_point()
            and B.is_floating_point()
            and torch.isfinite(A).all()
            and torch.isfinite(B).all()
            and math.isfinite(target.scaling)
        ):
            raise ValueError(f"Non-finite or non-floating-point factors for {key!r}")

        norms = target.original_row_norms
        if norms is not None:
            if norms.numel() != target.shape[0]:
                raise ValueError(
                    f"Expected {target.shape[0]} original row norms for {key!r}, got {norms.numel()}"
                )
            if not torch.isfinite(norms).all() or (norms < 0).any():
                raise ValueError(f"Invalid original row norms for {key!r}")


def row_norms(weight: Tensor) -> Tensor:
    """Row norms, accumulated in FP64 to avoid under- and overflow of the squares."""
    return LA.vector_norm(weight, dim=1, dtype=torch.float64)


def fixed_magnitude_scale(
    original_norms: Tensor,
    edited_norms: Tensor,
    key: str,
    first_row: int = 0,
) -> Tensor:
    """Compute the per-row scale restoring the original norms (1 for zero rows)."""
    is_zero_row = original_norms == 0
    is_singular = ~is_zero_row & (
        edited_norms <= SINGULAR_ROW_THRESHOLD * original_norms
    )
    if is_singular.any():
        row = first_row + int(is_singular.nonzero()[0].item())
        raise ValueError(
            f"Edit of {key!r} is singular: row {row} is (almost) completely removed, "
            "so its original magnitude can't be restored"
        )
    # Zero rows may have a zero edited norm, so keep them out of the division.
    denominator = torch.where(is_zero_row, 1.0, edited_norms)
    return torch.where(is_zero_row, 1.0, original_norms / denominator)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key in JSON object")
    return result


def _read_shard_header(path: Path) -> list[_SourceTensor]:
    # Let the reference implementation validate the file structure, offsets and sizes.
    with safe_open(path, framework="pt"):
        pass

    with open(path, "rb") as file:
        (header_size,) = struct.unpack("<Q", file.read(8))
        header = json.loads(
            file.read(header_size),
            object_pairs_hook=_reject_duplicate_keys,
        )

    return [
        _SourceTensor(
            name=name,
            dtype=entry["dtype"],
            shape=tuple(entry["shape"]),
            path=path,
            offset=8 + header_size + entry["data_offsets"][0],
            size=entry["data_offsets"][1] - entry["data_offsets"][0],
        )
        for name, entry in header.items()
        if name != "__metadata__"
    ]


def _read_snapshot(snapshot_dir: Path) -> dict[str, _SourceTensor]:
    """Collect all tensors of a single-file or sharded safetensors checkpoint."""
    single_path = snapshot_dir / SINGLE_FILE_NAME
    index_path = snapshot_dir / INDEX_FILE_NAME

    if single_path.is_file() and index_path.is_file():
        raise ValueError(
            f"Ambiguous snapshot: {snapshot_dir} contains both {SINGLE_FILE_NAME} and {INDEX_FILE_NAME}"
        )

    weight_map: dict[str, str] | None = None
    if index_path.is_file():
        index = json.loads(
            index_path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
        )
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"{index_path} has no weight map")
        file_names = sorted(set(weight_map.values()))
    elif single_path.is_file():
        file_names = [SINGLE_FILE_NAME]
    else:
        raise FileNotFoundError(
            f"{snapshot_dir} contains neither {SINGLE_FILE_NAME} nor {INDEX_FILE_NAME}"
        )

    tensors: dict[str, _SourceTensor] = {}
    for file_name in file_names:
        relative_path = PurePosixPath(file_name)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"Shard {file_name!r} is outside of the snapshot")
        path = snapshot_dir / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"Shard {path} is missing")

        for tensor in _read_shard_header(path):
            if tensor.name in tensors:
                raise ValueError(
                    f"Ambiguous snapshot: tensor {tensor.name!r} is in both "
                    f"{tensors[tensor.name].path.name} and {file_name}"
                )
            if weight_map is not None and weight_map.get(tensor.name) != file_name:
                raise ValueError(
                    f"Tensor {tensor.name!r} in {file_name} doesn't match the index"
                )
            tensors[tensor.name] = tensor

    if weight_map is not None:
        missing = sorted(weight_map.keys() - tensors.keys())
        if missing:
            raise ValueError(f"Tensor {missing[0]!r} is missing from its shard")

    return tensors


def _resolve_edits(
    edit_plan: EditPlan,
    tensors: dict[str, _SourceTensor],
    rebased: bool,
) -> dict[str, TargetEdit]:
    """Validate all targets against the snapshot and return those that change it."""
    validate_plan(edit_plan)

    edits: dict[str, TargetEdit] = {}
    for target in edit_plan.targets:
        key = target.base_weight_key
        tensor = tensors.get(key)
        if tensor is None:
            # Checkpoint keys can differ from module names. Guessing the right one could
            # silently edit the wrong tensor (e.g. in a vision tower), so only offer help.
            suffix = "." + ".".join(key.split(".")[-4:])
            candidates = [name for name in tensors if name.endswith(suffix)]
            hint = f" (similar: {', '.join(candidates[:3])})" if candidates else ""
            raise KeyError(f"Edit target {key!r} is not in the snapshot{hint}")
        if tensor.shape != tuple(target.shape):
            raise ValueError(
                f"Shape mismatch for {key!r}: snapshot has {tensor.shape}, "
                f"edit plan has {tuple(target.shape)}"
            )
        if tensor.dtype not in _EDITABLE_DTYPES:
            raise ValueError(f"Can't edit {key!r} with dtype {tensor.dtype}")
        if (
            target.mode == "fixed_magnitude"
            and target.original_row_norms is None
            and not rebased
        ):
            raise ValueError(f"Missing original row norms for {key!r}")
        if target.active:
            edits[key] = target
    return edits


def _plan_shards(
    tensors: Iterable[_SourceTensor],
    max_shard_size: int,
) -> list[list[_SourceTensor]]:
    """Greedily pack tensors into shards, giving oversized tensors their own shard."""
    shards: list[list[_SourceTensor]] = []
    current: list[_SourceTensor] = []
    current_size = 0

    for tensor in tensors:
        if tensor.size > max_shard_size:
            shards.append([tensor])
            continue
        if current and current_size + tensor.size > max_shard_size:
            shards.append(current)
            current, current_size = [], 0
        current.append(tensor)
        current_size += tensor.size

    if current or not shards:
        shards.append(current)

    # Tensors with larger elements go first, which keeps every tensor aligned.
    for shard in shards:
        shard.sort(key=lambda tensor: -tensor.size / max(math.prod(tensor.shape), 1))
    return shards


def _read_exactly(file: BinaryIO, size: int) -> bytearray:
    buffer = bytearray(size)
    if file.readinto(buffer) != size:  # ty: ignore[missing-attribute]
        raise EOFError("Unexpected end of safetensors file")
    return buffer


def _copy_tensor(source: BinaryIO, output: BinaryIO, tensor: _SourceTensor) -> None:
    source.seek(tensor.offset)
    remaining = tensor.size
    while remaining > 0:
        chunk = _read_exactly(source, min(remaining, _COPY_CHUNK_SIZE))
        output.write(chunk)
        remaining -= len(chunk)


def _write_edited_tensor(
    source: BinaryIO,
    output: BinaryIO,
    tensor: _SourceTensor,
    target: TargetEdit,
    tile_rows: int,
    rebased: bool,
) -> None:
    key = tensor.name
    dtype = _EDITABLE_DTYPES[tensor.dtype]
    # FP32, except that FP64 weights must not lose precision.
    compute_dtype = torch.promote_types(dtype, torch.float32)

    n_rows, n_columns = tensor.shape
    A = target.lora_A.detach().to(device="cpu", dtype=compute_dtype)
    B = target.lora_B.detach().to(device="cpu", dtype=compute_dtype)
    planned_norms = target.original_row_norms
    if planned_norms is not None:
        planned_norms = (
            planned_norms.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
        )

    source.seek(tensor.offset)
    row_size = tensor.size // n_rows

    for start in range(0, n_rows, tile_rows):
        end = min(start + tile_rows, n_rows)
        buffer = _read_exactly(source, (end - start) * row_size)
        W = (
            torch.frombuffer(buffer, dtype=dtype)
            .reshape(end - start, n_columns)
            .to(compute_dtype)
        )
        if not torch.isfinite(W).all():
            raise ValueError(f"Snapshot tensor {key!r} contains non-finite values")

        T = W + target.scaling * (B[start:end] @ A)
        if target.mode == "fixed_magnitude":
            if rebased:
                original_norms = row_norms(W)
            else:
                assert planned_norms is not None
                original_norms = planned_norms[start:end]
            scale = fixed_magnitude_scale(original_norms, row_norms(T), key, start)
            scaled = T * scale.to(compute_dtype).unsqueeze(1)
            T = torch.where(
                (original_norms > 0).unsqueeze(1),
                scaled,
                torch.zeros_like(T),
            )

        # Checked after the cast because the target dtype may have a smaller range.
        result = T.to(dtype)
        if not torch.isfinite(result).all():
            raise ValueError(
                f"Merging {key!r} produces values not representable in {tensor.dtype}"
            )
        output.write(result.contiguous().view(torch.uint8).numpy().tobytes())


def _write_shard(
    path: Path,
    shard: list[_SourceTensor],
    edits: dict[str, TargetEdit],
    tile_rows: int,
    rebased: bool,
) -> None:
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    offset = 0
    for tensor in shard:
        header[tensor.name] = {
            **tensor.header_entry,
            "data_offsets": [offset, offset + tensor.size],
        }
        offset += tensor.size

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    header_bytes += b" " * (-len(header_bytes) % 8)

    with open(path, "wb") as output:
        output.write(struct.pack("<Q", len(header_bytes)))
        output.write(header_bytes)
        for tensor in shard:
            with open(tensor.path, "rb") as source:
                target = edits.get(tensor.name)
                if target is None or tensor.size == 0:
                    _copy_tensor(source, output, tensor)
                else:
                    _write_edited_tensor(
                        source, output, tensor, target, tile_rows, rebased
                    )

    # Opening the file also validates the offsets against the actual file size.
    with safe_open(path, framework="pt") as written:
        if set(written.keys()) != {tensor.name for tensor in shard}:
            raise RuntimeError(f"Written shard {path.name} has unexpected tensors")
        for tensor in shard:
            tensor_slice = written.get_slice(tensor.name)
            if (
                tensor_slice.get_dtype() != tensor.dtype
                or tuple(tensor_slice.get_shape()) != tensor.shape
            ):
                raise RuntimeError(
                    f"Tensor {tensor.name!r} was not written correctly to {path.name}"
                )


_PRIVATE_NAME_PATTERNS = (
    "credential",
    "secret",
    "password",
    "passwd",
    "id_rsa",
    "id_ed25519",
    ".env",
)
_PRIVATE_EXACT_NAMES = frozenset(
    {
        "token",
        "token.txt",
        "token.json",
        "hf_token",
        "api_key",
        "api_key.txt",
        "netrc",
    }
)
_PRIVATE_EXTRA_SUFFIXES = (".key", ".pem", ".p12", ".pfx", ".env")


def _is_private_filename(name: str) -> bool:
    lower = name.lower()
    if lower in _PRIVATE_EXACT_NAMES:
        return True
    if lower.endswith(_PRIVATE_SUFFIXES) or lower.endswith(_PRIVATE_EXTRA_SUFFIXES):
        return True
    return any(pattern in lower for pattern in _PRIVATE_NAME_PATTERNS)


def _get_exclusion_reason(
    relative_path: Path,
    path: Path,
    allowed_roots: list[Path],
) -> str | None:
    name = relative_path.name.lower()
    if any(
        part.startswith(".") or part == "__pycache__" for part in relative_path.parts
    ) or _is_private_filename(name):
        return "private path"
    if name.startswith(("adapter_config.", "adapter_model.")):
        return "adapter file"
    if name.endswith(".index.json"):
        return "stale index"
    if name.endswith(_WEIGHT_SUFFIXES):
        return "weight file"
    if not path.is_file():
        return "not a regular file"
    resolved_path = path.resolve()
    if not any(resolved_path.is_relative_to(root) for root in allowed_roots):
        return "links outside of the snapshot"
    if path.is_symlink() and _is_private_filename(resolved_path.name):
        return "links to private file"
    return None


def _copy_assets(
    snapshot_dir: Path,
    output_dir: Path,
) -> tuple[list[str], dict[str, str]]:
    resolved_snapshot_dir = snapshot_dir.resolve()
    allowed_roots = [resolved_snapshot_dir]
    if resolved_snapshot_dir.parent.name == "snapshots":
        # In the Hugging Face cache, snapshots consist of links to a blob directory.
        allowed_roots.append(resolved_snapshot_dir.parent.parent / "blobs")

    copied: list[str] = []
    excluded: dict[str, str] = {}

    for directory, directory_names, file_names in os.walk(snapshot_dir):
        # os.walk lists links to directories, but doesn't follow them.
        links = [name for name in directory_names if Path(directory, name).is_symlink()]
        for name in sorted(file_names + links):
            path = Path(directory, name)
            relative_path = path.relative_to(snapshot_dir)
            reason = _get_exclusion_reason(relative_path, path, allowed_roots)
            if reason is not None:
                excluded[relative_path.as_posix()] = reason
                continue
            destination = output_dir / relative_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
            copied.append(relative_path.as_posix())

    return sorted(copied), excluded


@torch.no_grad()
def merge_safetensors_streaming(
    snapshot_dir: Path,
    edit_plan: EditPlan,
    output_dir: Path,
    max_shard_size: int | str = "5GB",
    tile_rows: int = 1024,
    rebased: bool = False,
) -> MergeManifest:
    """
    Merges an edit plan into a safetensors checkpoint, one tile of rows at a time.

    The output directory only appears once the merge has completed successfully.

    Args:
        snapshot_dir: Directory with the unquantized base checkpoint.
        edit_plan: The edits to apply. Inactive targets are validated, but not applied.
        output_dir: Directory to create. Must not exist, or be empty.
        max_shard_size: Maximum tensor bytes per shard, e.g. "5GB". Larger tensors
            get their own shard.
        tile_rows: Number of rows to process at once.
        rebased: Whether the snapshot is a different checkpoint than the one the plan
            was made for. If so, fixed-magnitude edits preserve the row norms
            of the snapshot rather than those recorded in the plan.
    """
    snapshot_dir = Path(snapshot_dir)
    output_dir = Path(output_dir).absolute()
    shard_size_limit = parse_size(max_shard_size)
    if tile_rows < 1:
        raise ValueError(f"tile_rows must be positive, got {tile_rows}")
    if not snapshot_dir.is_dir():
        raise FileNotFoundError(f"Snapshot directory {snapshot_dir} doesn't exist")
    if output_dir.resolve().is_relative_to(snapshot_dir.resolve()):
        raise ValueError("The output directory must not be inside the snapshot")

    tensors = _read_snapshot(snapshot_dir)
    edits = _resolve_edits(edit_plan, tensors, rebased)
    shards = _plan_shards(tensors.values(), shard_size_limit)

    weight_map: dict[str, str] = {}
    shard_sizes: dict[str, int] = {}

    with staged_output_dir(output_dir) as staging_dir:
        for index, shard in enumerate(shards, start=1):
            file_name = (
                SINGLE_FILE_NAME
                if len(shards) == 1
                else f"model-{index:05d}-of-{len(shards):05d}.safetensors"
            )
            _write_shard(staging_dir / file_name, shard, edits, tile_rows, rebased)
            shard_sizes[file_name] = sum(tensor.size for tensor in shard)
            weight_map.update({tensor.name: file_name for tensor in shard})

        weight_map = dict(sorted(weight_map.items()))
        total_size = sum(shard_sizes.values())
        if len(shards) > 1:
            index_data = {
                "metadata": {"total_size": total_size},
                "weight_map": weight_map,
            }
            (staging_dir / INDEX_FILE_NAME).write_text(
                json.dumps(index_data, indent=2) + "\n",
                encoding="utf-8",
            )

        copied_assets, excluded_assets = _copy_assets(snapshot_dir, staging_dir)

    return MergeManifest(
        output_dir=output_dir,
        snapshot_dir=snapshot_dir,
        base_model=edit_plan.base_model,
        base_revision=edit_plan.base_revision,
        algorithm=edit_plan.algorithm,
        rebased=rebased,
        weight_map=weight_map,
        shard_sizes=shard_sizes,
        total_size=total_size,
        edited={key: target.mode for key, target in edits.items()},
        copied_assets=copied_assets,
        excluded_assets=excluded_assets,
    )
