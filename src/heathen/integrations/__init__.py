# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Optional inference-engine integrations with zero core runtime dependencies."""

from __future__ import annotations

from .vllm_gate import (
    HeathenVLLMWorkerExtension,
    VLLMGateBridge,
    attach_gate_to_vllm_model,
)

__all__ = [
    "HeathenVLLMWorkerExtension",
    "VLLMGateBridge",
    "attach_gate_to_vllm_model",
]
