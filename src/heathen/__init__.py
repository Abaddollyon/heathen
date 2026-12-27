# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Heathen: training-free language model modification and circuit surgery.

The public API is resolved lazily (PEP 562), so ``import heathen`` stays fast and
doesn't load PyTorch, Transformers, or Optuna until a name that needs them is used.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .arch import discover_architecture
    from .composite import CompositeModifier
    from .config import ExportStrategy, QuantizationMethod, Settings
    from .harvest import harvest_onset_activations
    from .nullspace import collect_capability_basis
    from .quant_check import check_quantization_survival
    from .report import generate_html_report
    from .session import HeathenSession, HereticSession, StudyResult
    from .soup import scale_edit_plan, soup_edit_plans
    from .tomography import compute_layer_tomography

    __version__: str

# Public name -> submodule that defines it.
_EXPORTS = {
    "CompositeModifier": ".composite",
    "ExportStrategy": ".config",
    "HeathenSession": ".session",
    "HereticSession": ".session",
    "QuantizationMethod": ".config",
    "Settings": ".config",
    "StudyResult": ".session",
    "check_quantization_survival": ".quant_check",
    "collect_capability_basis": ".nullspace",
    "compute_layer_tomography": ".tomography",
    "discover_architecture": ".arch",
    "generate_html_report": ".report",
    "harvest_onset_activations": ".harvest",
    "scale_edit_plan": ".soup",
    "soup_edit_plans": ".soup",
}

__all__ = [
    "CompositeModifier",
    "ExportStrategy",
    "HeathenSession",
    "HereticSession",
    "QuantizationMethod",
    "Settings",
    "StudyResult",
    "__version__",
    "check_quantization_survival",
    "collect_capability_basis",
    "compute_layer_tomography",
    "discover_architecture",
    "generate_html_report",
    "harvest_onset_activations",
    "scale_edit_plan",
    "soup_edit_plans",
]


def _get_version() -> str:
    # Imported here because importlib.metadata alone takes about 30 ms to load.
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("heathen-llm")
    except PackageNotFoundError:
        # Running from a source tree without an installed distribution.
        return "3.0.0.dev0"


def __getattr__(name: str) -> object:
    value: object
    if name == "__version__":
        value = _get_version()
    elif name in _EXPORTS:
        value = getattr(import_module(_EXPORTS[name], __name__), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    # Cache the value so that later lookups bypass this function.
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
