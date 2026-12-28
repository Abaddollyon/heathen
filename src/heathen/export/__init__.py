# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Heathen contributors

"""Model, adapter, and control-vector exporters.

- ``merge_safetensors_streaming``: merge an edit plan into a local safetensors checkpoint.
- ``export_dora_adapter``: fixed-magnitude edits as a standard PEFT DoRA adapter.
- ``export_svd_refit_lora``: edits refitted as a plain LoRA adapter.
- ``write_gguf_lora`` / ``export_peft_to_gguf_lora`` / ``read_gguf_lora``: llama.cpp GGUF LoRA adapters.
- ``write_gguf_cvector`` / ``read_gguf_cvector``: llama.cpp control vectors.
"""

from __future__ import annotations

from ..contracts import Exporter
from .cvector import CVectorData, CVectorManifest, read_gguf_cvector, write_gguf_cvector
from .dora_export import (
    SvdRefitReport,
    SvdRefitTarget,
    export_dora_adapter,
    export_svd_refit_lora,
)
from .gguf_lora import (
    GGUFLoRAManifest,
    LoRALayerSpec,
    export_gate_controller_to_gguf_lora,
    export_peft_to_gguf_lora,
    hf_module_to_gguf_tensor_name,
    normalize_gguf_architecture,
    read_gguf_lora,
    resolve_gguf_lora_output_path,
    write_gguf_lora,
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
    "GGUFLoRAManifest",
    "LoRALayerSpec",
    "MergeManifest",
    "SvdRefitReport",
    "SvdRefitTarget",
    "export_dora_adapter",
    "export_gate_controller_to_gguf_lora",
    "export_peft_to_gguf_lora",
    "export_svd_refit_lora",
    "hf_module_to_gguf_tensor_name",
    "merge_safetensors_streaming",
    "normalize_gguf_architecture",
    "read_gguf_cvector",
    "read_gguf_lora",
    "register_exporter",
    "resolve_gguf_lora_output_path",
    "write_gguf_cvector",
    "write_gguf_lora",
]
