# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Next-Gen Heretic contributors

"""Model, adapter, and control-vector exporters."""

from __future__ import annotations

from ..contracts import Exporter
from .cvector import CVectorData, CVectorManifest, read_gguf_cvector, write_gguf_cvector
from .dora_export import (
    SvdRefitReport,
    SvdRefitTarget,
    export_dora_adapter,
    export_svd_refit_lora,
)
from .shard_merge import MergeManifest, merge_safetensors_streaming

EXPORTERS: dict[str, Exporter] = {}


def register_exporter(exporter: Exporter) -> None:
    """Register an exporter by its canonical name."""
    EXPORTERS[exporter.name] = exporter


__all__ = [
    "EXPORTERS",
    "CVectorData",
    "CVectorManifest",
    "Exporter",
    "MergeManifest",
    "SvdRefitReport",
    "SvdRefitTarget",
    "export_dora_adapter",
    "export_svd_refit_lora",
    "merge_safetensors_streaming",
    "read_gguf_cvector",
    "register_exporter",
    "write_gguf_cvector",
]
