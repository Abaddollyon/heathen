# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""GGUF v3 primitives shared by the control vector and LoRA adapter exporters."""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Any

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

KEY_ARCHITECTURE = "general.architecture"
KEY_ALIGNMENT = "general.alignment"

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1

GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

GGUF_SCALAR_FORMATS: dict[int, str] = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "<?",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}


def align(offset: int, alignment: int) -> int:
    """Round ``offset`` up to the next multiple of ``alignment``."""
    return offset + (-offset % alignment)


def pack_string(value: str) -> bytes:
    """Encode a length-prefixed UTF-8 GGUF string."""
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _infer_type(key: str, value: Any) -> int:
    # bool must be tested before int, which it subclasses.
    if isinstance(value, bool):
        return GGUF_TYPE_BOOL
    if isinstance(value, str):
        return GGUF_TYPE_STRING
    if isinstance(value, int):
        if -(2**31) <= value < 2**31:
            return GGUF_TYPE_INT32
        if -(2**63) <= value < 2**63:
            return GGUF_TYPE_INT64
        raise ValueError(f"Integer metadata {key!r} out of signed 64-bit range")
    if isinstance(value, float):
        return GGUF_TYPE_FLOAT32
    if isinstance(value, (list, tuple)):
        return GGUF_TYPE_ARRAY
    raise TypeError(
        f"Unsupported GGUF metadata value type {type(value).__name__} for {key!r}"
    )


def _pack_value(key: str, value: Any, value_type: int) -> bytes:
    if value_type == GGUF_TYPE_STRING:
        return pack_string(str(value))
    if value_type == GGUF_TYPE_FLOAT32:
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"GGUF metadata {key!r} must be finite, got {value!r}")
    elif value_type == GGUF_TYPE_BOOL:
        value = bool(value)
    fmt = GGUF_SCALAR_FORMATS.get(value_type)
    if fmt is None:
        raise ValueError(f"Unsupported GGUF type {value_type} for {key!r}")
    return struct.pack(fmt, value)


def _pack_array(key: str, values: Sequence[Any]) -> bytes:
    element_type = _infer_type(key, values[0]) if values else GGUF_TYPE_STRING
    if element_type == GGUF_TYPE_ARRAY:
        raise TypeError(f"Nested GGUF arrays are not supported for {key!r}")
    if element_type == GGUF_TYPE_INT32:
        # Later elements may need the wider type.
        element_type = GGUF_TYPE_INT64
    accepted = {
        GGUF_TYPE_BOOL: bool,
        GGUF_TYPE_STRING: str,
        GGUF_TYPE_INT64: int,
        GGUF_TYPE_FLOAT32: (int, float),
    }[element_type]
    body = bytearray(struct.pack("<IQ", element_type, len(values)))
    for item in values:
        if not isinstance(item, accepted) or (
            isinstance(item, bool) and element_type != GGUF_TYPE_BOOL
        ):
            raise TypeError(f"Mixed array element types for metadata {key!r}")
        body += _pack_value(key, item, element_type)
    return bytes(body)


def pack_kv(key: str, value: Any, *, force_type: int | None = None) -> bytes:
    """Encode one metadata entry, inferring the GGUF type unless ``force_type`` is set."""
    if not key:
        raise ValueError("GGUF metadata key must not be empty")
    value_type = _infer_type(key, value) if force_type is None else force_type
    payload = (
        _pack_array(key, value)
        if value_type == GGUF_TYPE_ARRAY
        else _pack_value(key, value, value_type)
    )
    return pack_string(key) + struct.pack("<I", value_type) + payload


class GGUFReader:
    """Bounds-checked little-endian cursor for GGUF v3 parsing."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.offset = 0

    def read(self, size: int) -> bytes:
        if size < 0 or size > len(self.data) - self.offset:
            raise ValueError("Truncated GGUF file")
        chunk = self.data[self.offset : self.offset + size]
        self.offset += size
        return chunk

    def scalar(self, fmt: str) -> Any:
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        raw = self.read(self.scalar("<Q"))
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError("Invalid UTF-8 string in GGUF header") from error

    def value(self, value_type: int) -> Any:
        if value_type == GGUF_TYPE_STRING:
            return self.string()
        if value_type == GGUF_TYPE_ARRAY:
            element_type = self.scalar("<I")
            if element_type == GGUF_TYPE_ARRAY:
                raise ValueError("Nested GGUF arrays are not supported")
            return [self.value(element_type) for _ in range(self.scalar("<Q"))]
        fmt = GGUF_SCALAR_FORMATS.get(value_type)
        if fmt is None:
            raise ValueError(f"Unknown GGUF metadata value type {value_type}")
        return self.scalar(fmt)

    def header(self, path: Path) -> tuple[int, dict[str, Any], dict[str, int]]:
        """Read the preamble and metadata as ``(tensor_count, metadata, value_types)``."""
        if self.read(4) != GGUF_MAGIC:
            raise ValueError(f"{path} is not a GGUF file")
        version = self.scalar("<I")
        if version != GGUF_VERSION:
            raise ValueError(
                f"Unsupported GGUF version {version}; expected {GGUF_VERSION}"
            )
        n_tensors = self.scalar("<Q")
        n_entries = self.scalar("<Q")

        metadata: dict[str, Any] = {}
        value_types: dict[str, int] = {}
        for _ in range(n_entries):
            key = self.string()
            if key in metadata:
                raise ValueError(f"Duplicate GGUF metadata key {key!r}")
            value_types[key] = self.scalar("<I")
            metadata[key] = self.value(value_types[key])
        return n_tensors, metadata, value_types
