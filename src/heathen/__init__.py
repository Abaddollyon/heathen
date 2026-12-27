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
    from .cartridges import (
        TraitCartridge,
        compose_cartridges,
        orthogonalize_cartridges,
    )
    from .composite import CompositeModifier
    from .config import ExportStrategy, QuantizationMethod, Settings
    from .fisher import FisherProfile, estimate_fisher_curvature
    from .harvest import harvest_onset_activations
    from .moe_surgery import (
        FusedMoEAdapter,
        FusedMoEHookManager,
        discover_fused_moe_targets,
    )
    from .multimodal import (
        apply_projector_ablation,
        discover_multimodal_projectors,
    )
    from .nullspace import collect_capability_basis
    from .offload import (
        build_backbone_offload_plan,
        estimate_model_memory,
    )
    from .quant_check import check_quantization_survival
    from .recipes import (
        build_recipe_settings,
        format_trial_verdict,
        get_recipe,
        list_recipes,
        recommend_trial,
        render_recipes_table,
    )
    from .report import generate_html_report
    from .session import HeathenSession, HereticSession, StudyResult
    from .soup import scale_edit_plan, soup_edit_plans
    from .studio_ui import StudioServer, launch_studio
    from .surgical import (
        SurgicalConfig,
        SurgicalPipeline,
        SurgicalPlan,
        SurgicalVerification,
    )
    from .tomography import compute_layer_tomography

    __version__: str

# Public name -> submodule that defines it.
_EXPORTS = {
    "CompositeModifier": ".composite",
    "ExportStrategy": ".config",
    "FisherProfile": ".fisher",
    "FusedMoEAdapter": ".moe_surgery",
    "FusedMoEHookManager": ".moe_surgery",
    "HeathenSession": ".session",
    "HereticSession": ".session",
    "QuantizationMethod": ".config",
    "Settings": ".config",
    "StudioServer": ".studio_ui",
    "StudyResult": ".session",
    "SurgicalConfig": ".surgical",
    "SurgicalPipeline": ".surgical",
    "SurgicalPlan": ".surgical",
    "SurgicalVerification": ".surgical",
    "TraitCartridge": ".cartridges",
    "apply_projector_ablation": ".multimodal",
    "build_backbone_offload_plan": ".offload",
    "build_recipe_settings": ".recipes",
    "check_quantization_survival": ".quant_check",
    "collect_capability_basis": ".nullspace",
    "compose_cartridges": ".cartridges",
    "compute_layer_tomography": ".tomography",
    "discover_architecture": ".arch",
    "discover_fused_moe_targets": ".moe_surgery",
    "discover_multimodal_projectors": ".multimodal",
    "estimate_fisher_curvature": ".fisher",
    "estimate_model_memory": ".offload",
    "format_trial_verdict": ".recipes",
    "generate_html_report": ".report",
    "get_recipe": ".recipes",
    "harvest_onset_activations": ".harvest",
    "launch_studio": ".studio_ui",
    "list_recipes": ".recipes",
    "orthogonalize_cartridges": ".cartridges",
    "recommend_trial": ".recipes",
    "render_recipes_table": ".recipes",
    "scale_edit_plan": ".soup",
    "soup_edit_plans": ".soup",
}

__all__ = [
    "CompositeModifier",
    "ExportStrategy",
    "FisherProfile",
    "FusedMoEAdapter",
    "FusedMoEHookManager",
    "HeathenSession",
    "HereticSession",
    "QuantizationMethod",
    "Settings",
    "StudioServer",
    "StudyResult",
    "SurgicalConfig",
    "SurgicalPipeline",
    "SurgicalPlan",
    "SurgicalVerification",
    "TraitCartridge",
    "__version__",
    "apply_projector_ablation",
    "build_backbone_offload_plan",
    "build_recipe_settings",
    "check_quantization_survival",
    "collect_capability_basis",
    "compose_cartridges",
    "compute_layer_tomography",
    "discover_architecture",
    "discover_fused_moe_targets",
    "discover_multimodal_projectors",
    "estimate_fisher_curvature",
    "estimate_model_memory",
    "format_trial_verdict",
    "generate_html_report",
    "get_recipe",
    "harvest_onset_activations",
    "launch_studio",
    "list_recipes",
    "orthogonalize_cartridges",
    "recommend_trial",
    "render_recipes_table",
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
