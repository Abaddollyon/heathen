# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Built-in modifier plugins, imported lazily on first access."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .abliteration import Abliteration
    from .ara import ARA
    from .cascaded_ara import CascadedARA
    from .gated_lora import GatedLoRA
    from .leace import LEACE
    from .subspace_ablation import SubspaceAblation

# Public name -> submodule that defines it.
_EXPORTS = {
    "ARA": ".ara",
    "Abliteration": ".abliteration",
    "CascadedARA": ".cascaded_ara",
    "GatedLoRA": ".gated_lora",
    "LEACE": ".leace",
    "SubspaceAblation": ".subspace_ablation",
}

__all__ = [
    "ARA",
    "LEACE",
    "Abliteration",
    "CascadedARA",
    "GatedLoRA",
    "SubspaceAblation",
]


def __getattr__(name: str) -> object:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    # Cache the value so that later lookups bypass this function.
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
