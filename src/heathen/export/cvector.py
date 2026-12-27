# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Heathen contributors

"""Pure-Python writer and reader for llama.cpp control vectors (GGUF version 3).

The file layout follows tools/cvector-generator/cvector-generator.cpp
from llama.cpp at commit fd36a77.
"""

from __future__ import annotations

import hashlib
import os
import re
import struct
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

ARCHITECTURE = "controlvector"
KEY_ARCHITECTURE = "general.architecture"
KEY_ALIGNMENT = "general.alignment"
KEY_MODEL_HINT = f"{ARCHITECTURE}.model_hint"
KEY_LAYER_COUNT = f"{ARCHITECTURE}.layer_count"
# Not part of the llama.cpp format. llama.cpp ignores unknown keys.
KEY_SIGN_CONVENTION = "heathen.cvector.sign_convention"
KEY_LAYER_CONVENTION = "heathen.cvector.layer_convention"

SIGN_CONVENTIONS = ("bad_minus_good", "good_minus_bad")
LAYER_CONVENTIONS = ("llama_cpp_block_out",)

_GGML_TYPE_F32 = 0

_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_BOOL = 7
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGUF_SCALAR_FORMATS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    _GGUF_TYPE_INT32: "<i",
    6: "<f",
    _GGUF_TYPE_BOOL: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}


@dataclass(frozen=True)
class CVectorManifest:
    """Description of a written control vector file."""

    path: Path
    model_hint: str
    # Number of transformer blocks in the model (L). The file has L - 1 directions.
    n_layers: int
    layer_count: int
    hidden_size: int
    active_layers: list[int]
    sign_convention: str
    layer_convention: str
    file_size: int
    sha256: str


@dataclass(frozen=True)
class CVectorData:
    """Contents of a control vector file."""

    model_hint: str
    layer_count: int
    # Shape (layer_count, hidden_size). Row i is "direction.{i + 1}".
    directions: Tensor
    tensor_names: list[str]
    # Absolute file offset of each tensor's data.
    tensor_offsets: list[int]
    alignment: int
    # None if the file was not written by Heathen.
    sign_convention: str | None
    layer_convention: str | None
    # All key-value pairs in the file.
    metadata: dict[str, Any]


def _align(offset: int, alignment: int) -> int:
    return offset + -offset % alignment


def _pack_string(value: str) -> bytes:
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _pack_string_entry(key: str, value: str) -> bytes:
    return (
        _pack_string(key) + struct.pack("<I", _GGUF_TYPE_STRING) + _pack_string(value)
    )


def write_gguf_cvector(
    directions: Tensor,
    output_path: Path,
    model_hint: str,
    active_layers: Sequence[int] | None = None,
    sign_convention: str = "bad_minus_good",
    layer_convention: str = "llama_cpp_block_out",
) -> CVectorManifest:
    """
    Writes per-layer directions as a llama.cpp control vector.

    For a model with L transformer blocks, directions has the shape (L + 1, hidden_size)
    of Transformers' hidden states: index 0 are the embeddings and index k is the output
    of the k-th block, counting from 1. That is also how cvector-generator numbers its
    tensors ("l_out-0" becomes "direction.1"), so index k is stored as "direction.{k}".
    Like there, the output of the last block (index L) is not part of the file.

    Args:
        directions: Directions with shape (L + 1, hidden_size).
        output_path: File to write. An existing file is replaced.
        model_hint: Architecture of the model, e.g. "llama".
        active_layers: Indices (1 to L - 1) of the directions to include. The others are
            filled with zeros. Defaults to all of them.
        sign_convention: How the directions were computed. This is only recorded;
            the directions are never negated.
        layer_convention: How the directions are numbered. Only recorded as well.
    """
    if sign_convention not in SIGN_CONVENTIONS:
        raise ValueError(f"Unknown sign convention {sign_convention!r}")
    if layer_convention not in LAYER_CONVENTIONS:
        raise ValueError(f"Unknown layer convention {layer_convention!r}")
    if not model_hint:
        raise ValueError("The model hint must not be empty")
    if directions.ndim != 2 or directions.shape[1] == 0:
        raise ValueError(
            f"Expected directions of shape (L + 1, hidden_size), got {tuple(directions.shape)}"
        )

    n_layers = directions.shape[0] - 1
    hidden_size = directions.shape[1]
    if n_layers < 2:
        raise ValueError(
            f"Control vectors require a model with at least 2 layers, got {n_layers}"
        )
    layer_count = n_layers - 1

    if active_layers is None:
        active = list(range(1, n_layers))
    else:
        active = sorted(active_layers)
        if not active:
            raise ValueError("At least one layer must be active")
        if len(set(active)) != len(active):
            raise ValueError("Duplicate active layers")
        if active[0] < 1 or active[-1] > layer_count:
            raise ValueError(
                f"Active layers must be between 1 and {layer_count} (0 is the embeddings, "
                f"{n_layers} is the output of the last layer), got {active}"
            )

    # Checked after the conversion because it may overflow.
    values = directions.detach().to(device="cpu", dtype=torch.float32)
    if not torch.isfinite(values).all():
        raise ValueError("Directions must be finite in FP32")

    data = np.zeros((layer_count, hidden_size), dtype="<f4")
    for layer in active:
        data[layer - 1] = values[layer].numpy()

    entries = [
        _pack_string_entry(KEY_ARCHITECTURE, ARCHITECTURE),
        _pack_string_entry(KEY_MODEL_HINT, model_hint),
        _pack_string(KEY_LAYER_COUNT)
        + struct.pack("<Ii", _GGUF_TYPE_INT32, layer_count),
        _pack_string_entry(KEY_SIGN_CONVENTION, sign_convention),
        _pack_string_entry(KEY_LAYER_CONVENTION, layer_convention),
    ]

    tensor_size = hidden_size * 4
    tensor_stride = _align(tensor_size, GGUF_ALIGNMENT)

    content = bytearray(GGUF_MAGIC)
    content += struct.pack("<IQQ", GGUF_VERSION, layer_count, len(entries))
    content += b"".join(entries)
    for index in range(layer_count):
        content += _pack_string(f"direction.{index + 1}")
        content += struct.pack(
            "<IQIQ", 1, hidden_size, _GGML_TYPE_F32, index * tensor_stride
        )
    content += bytes(-len(content) % GGUF_ALIGNMENT)
    for index in range(layer_count):
        # The last tensor must be padded, too.
        content += data[index].tobytes().ljust(tensor_stride, b"\0")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(
        f".{output_path.name}.tmp-{uuid.uuid4().hex}"
    )
    try:
        temporary_path.write_bytes(content)
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    return CVectorManifest(
        path=output_path,
        model_hint=model_hint,
        n_layers=n_layers,
        layer_count=layer_count,
        hidden_size=hidden_size,
        active_layers=active,
        sign_convention=sign_convention,
        layer_convention=layer_convention,
        file_size=len(content),
        sha256=hashlib.sha256(content).hexdigest(),
    )


class _Reader:
    """Bounds-checked cursor over a little-endian GGUF file."""

    def __init__(self, data: bytes):
        self.data = data
        self.offset = 0

    def read(self, size: int) -> bytes:
        if size > len(self.data) - self.offset:
            raise ValueError("Truncated GGUF file")
        result = self.data[self.offset : self.offset + size]
        self.offset += size
        return result

    def scalar(self, format: str) -> Any:
        return struct.unpack(format, self.read(struct.calcsize(format)))[0]

    def string(self) -> str:
        return self.read(self.scalar("<Q")).decode("utf-8")

    def value(self, value_type: int) -> Any:
        if value_type == _GGUF_TYPE_STRING:
            return self.string()
        if value_type == _GGUF_TYPE_ARRAY:
            element_type = self.scalar("<I")
            if element_type == _GGUF_TYPE_ARRAY:
                raise ValueError("Nested GGUF arrays are not supported")
            return [self.value(element_type) for _ in range(self.scalar("<Q"))]
        if value_type not in _GGUF_SCALAR_FORMATS:
            raise ValueError(f"Unknown GGUF value type {value_type}")
        return self.scalar(_GGUF_SCALAR_FORMATS[value_type])


def read_gguf_cvector(path: Path) -> CVectorData:
    """Reads and strictly validates a llama.cpp control vector file."""
    reader = _Reader(Path(path).read_bytes())

    if reader.read(4) != GGUF_MAGIC:
        raise ValueError(f"{path} is not a GGUF file")
    version = reader.scalar("<I")
    if version != GGUF_VERSION:
        raise ValueError(f"Unsupported GGUF version {version}")
    n_tensors = reader.scalar("<Q")
    n_entries = reader.scalar("<Q")

    metadata: dict[str, Any] = {}
    value_types: dict[str, int] = {}
    for _ in range(n_entries):
        key = reader.string()
        if key in metadata:
            raise ValueError(f"Duplicate GGUF key {key!r}")
        value_types[key] = reader.scalar("<I")
        metadata[key] = reader.value(value_types[key])

    if metadata.get(KEY_ARCHITECTURE) != ARCHITECTURE:
        raise ValueError(
            f"Not a control vector: architecture is {metadata.get(KEY_ARCHITECTURE)!r}"
        )
    if value_types.get(KEY_MODEL_HINT) != _GGUF_TYPE_STRING:
        raise ValueError(f"Missing or invalid {KEY_MODEL_HINT}")
    if value_types.get(KEY_LAYER_COUNT) != _GGUF_TYPE_INT32:
        raise ValueError(f"Missing or invalid {KEY_LAYER_COUNT}")
    layer_count = metadata[KEY_LAYER_COUNT]
    if layer_count < 1 or layer_count != n_tensors:
        raise ValueError(
            f"Layer count {layer_count} doesn't match the number of tensors ({n_tensors})"
        )
    alignment = metadata.get(KEY_ALIGNMENT, GGUF_ALIGNMENT)
    if (
        not isinstance(alignment, int)
        or alignment < 1
        or alignment & (alignment - 1) != 0
    ):
        raise ValueError(f"Invalid GGUF alignment {alignment!r}")

    # Layer -> (relative offset, number of elements).
    tensors: dict[int, tuple[int, int]] = {}
    for _ in range(n_tensors):
        name = reader.string()
        match = re.fullmatch(r"direction\.([1-9][0-9]*)", name)
        if match is None:
            raise ValueError(f"Unexpected tensor {name!r}")
        layer = int(match.group(1))
        if layer in tensors:
            raise ValueError(f"Duplicate tensor {name!r}")
        n_dimensions = reader.scalar("<I")
        if n_dimensions != 1:
            raise ValueError(
                f"Tensor {name!r} must have 1 dimension, got {n_dimensions}"
            )
        n_elements = reader.scalar("<Q")
        tensor_type = reader.scalar("<I")
        if tensor_type != _GGML_TYPE_F32:
            raise ValueError(f"Tensor {name!r} must be FP32, got type {tensor_type}")
        offset = reader.scalar("<Q")
        if offset % alignment != 0:
            raise ValueError(f"Tensor {name!r} is not aligned to {alignment} bytes")
        tensors[layer] = (offset, n_elements)

    if sorted(tensors) != list(range(1, layer_count + 1)):
        raise ValueError(
            f"Expected tensors direction.1 to direction.{layer_count}, got layers {sorted(tensors)}"
        )
    sizes = {n_elements for _, n_elements in tensors.values()}
    if len(sizes) != 1 or 0 in sizes:
        raise ValueError(f"Inconsistent or empty direction tensors: {sorted(sizes)}")

    data_start = _align(reader.offset, alignment)
    rows: list[np.ndarray] = []
    tensor_offsets: list[int] = []
    expected_offset = 0
    for layer in range(1, layer_count + 1):
        offset, n_elements = tensors[layer]
        # Like llama.cpp, require tensor data to be stored back to back in order.
        if offset != expected_offset:
            raise ValueError(f"Tensor direction.{layer} is at an unexpected offset")
        expected_offset += _align(n_elements * 4, alignment)
        reader.offset = data_start + offset
        rows.append(np.frombuffer(reader.read(n_elements * 4), dtype="<f4"))
        tensor_offsets.append(data_start + offset)
    if data_start + expected_offset > len(reader.data):
        raise ValueError("Truncated GGUF file")

    directions = torch.from_numpy(np.stack(rows).astype(np.float32))
    if not torch.isfinite(directions).all():
        raise ValueError(f"{path} contains non-finite directions")

    return CVectorData(
        model_hint=metadata[KEY_MODEL_HINT],
        layer_count=layer_count,
        directions=directions,
        tensor_names=[f"direction.{layer}" for layer in range(1, layer_count + 1)],
        tensor_offsets=tensor_offsets,
        alignment=alignment,
        sign_convention=metadata.get(KEY_SIGN_CONVENTION)
        or metadata.get("heretic.cvector.sign_convention"),
        layer_convention=metadata.get(KEY_LAYER_CONVENTION)
        or metadata.get("heretic.cvector.layer_convention"),
        metadata=metadata,
    )
