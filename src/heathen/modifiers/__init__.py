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
    from .cot_budget import CoTBudget
    from .gated_lora import GatedLoRA
    from .laser import LASER
    from .leace import LEACE
    from .rmu import RMU
    from .router_surgery import RouterSurgery
    from .subspace_ablation import SubspaceAblation
    from .task_vector import TaskVector

# Public name -> submodule that defines it.
_EXPORTS = {
    "ARA": ".ara",
    "Abliteration": ".abliteration",
    "CascadedARA": ".cascaded_ara",
    "CoTBudget": ".cot_budget",
    "GatedLoRA": ".gated_lora",
    "LASER": ".laser",
    "LEACE": ".leace",
    "RMU": ".rmu",
    "RouterSurgery": ".router_surgery",
    "SubspaceAblation": ".subspace_ablation",
    "TaskVector": ".task_vector",
}

__all__ = [
    "ARA",
    "LASER",
    "LEACE",
    "RMU",
    "Abliteration",
    "CascadedARA",
    "CoTBudget",
    "GatedLoRA",
    "RouterSurgery",
    "SubspaceAblation",
    "TaskVector",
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
