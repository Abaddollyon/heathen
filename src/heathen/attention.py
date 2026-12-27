# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Validate attention requests and select candidates without loading GPU kernels."""

import importlib.util
import re
from collections.abc import Collection

# Newest first. Kernels can also supply each Flash implementation on CUDA.
_FLASH_BACKENDS = {
    "flash_attention_4": ((10, 0), ("flash_attn_4",)),
    "flash_attention_3": ((9, 0), ("flash_attn_interface", "flash_attn_3")),
    "flash_attention_2": ((8, 0), ("flash_attn",)),
}
KNOWN_ATTN_BACKENDS = frozenset({"eager", "sdpa", "flex_attention", *_FLASH_BACKENDS})
_REPO_PART = r"\w(?:[\w.-]{0,94}\w)?"
_HUB_ID = re.compile(rf"{_REPO_PART}/{_REPO_PART}(?::[A-Za-z_]\w*)?", flags=re.ASCII)


def validate_attn_implementation(value: str | None) -> str | None:
    """Accept built-ins or a Hub repo with an optional kernel attribute."""
    if value is None or value == "auto":
        return value
    backend = value.removeprefix("paged|")
    if backend in KNOWN_ATTN_BACKENDS or (
        _HUB_ID.fullmatch(backend)
        and "--" not in backend
        and ".." not in backend
        and not backend.partition(":")[0].endswith(".git")
    ):
        return value
    raise ValueError(
        "Invalid attn_implementation. Expected auto, eager, sdpa, flash_attention_2, "
        "flash_attention_3, flash_attention_4, flex_attention or a Hub kernel "
        "(org/repo or org/repo:attr). A backend may be prefixed with 'paged|'."
    )


def detect_gpu_sm_capability() -> tuple[int, int] | None:
    """Return the active NVIDIA device's compute capability, if available."""
    import torch

    try:
        if not torch.version.hip and torch.cuda.is_available():
            return torch.cuda.get_device_capability()
    except (AssertionError, AttributeError, OSError, RuntimeError, ValueError):
        pass
    return None


def _has_package(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, OSError, RuntimeError, ValueError):
        # A partial installation can have a missing or invalid module spec.
        return False


def _ordered_backends(
    sm: tuple[int, int] | None, available: Collection[str]
) -> list[str]:
    candidates = [
        name
        for name, (minimum, _) in _FLASH_BACKENDS.items()
        if sm is not None and sm >= minimum and name in available
    ]
    if "sdpa" in available:
        candidates.append("sdpa")
    # Transformers treats eager as a special case outside its registry.
    return [*candidates, "eager"]


def _package_distributions(package_name: str) -> set[str]:
    """Return normalized distribution names owning ``package_name`` without importing it."""
    import importlib.metadata

    try:
        from transformers.utils import import_utils

        mapping = getattr(import_utils, "PACKAGE_DISTRIBUTION_MAPPING", None)
    except Exception:
        mapping = None

    if mapping is None:
        try:
            mapping = importlib.metadata.packages_distributions()
        except Exception:
            mapping = {}

    return {str(dist).replace("_", "-") for dist in mapping.get(package_name, ())}


def detect_available_attention_backends(
    *, sm_capability: tuple[int, int] | None = None
) -> list[str]:
    """Probe the Transformers registry and package specs, never importing Flash."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    sm = sm_capability or detect_gpu_sm_capability()
    available = set(ALL_ATTENTION_FUNCTIONS)
    if sm is not None and sm >= (8, 0) and not _has_package("kernels"):
        # FA4 also ships as flash_attn.cute. A dotted find_spec would import
        # flash_attn, and FA2 can ship the same subdirectory without FA4.
        distributions = _package_distributions("flash_attn")
        if "flash-attn-4" in distributions and "flash-attn" not in distributions:
            available.discard("flash_attention_2")
        for name, (minimum, packages) in _FLASH_BACKENDS.items():
            if name not in available or sm < minimum:
                continue
            if name == "flash_attention_4" and "flash-attn-4" in distributions:
                packages = (*packages, "flash_attn")
            if not any(_has_package(package) for package in packages):
                available.remove(name)
    return _ordered_backends(sm, available)


def resolve_attn_candidates(
    requested: str | None,
    *,
    sm_capability: tuple[int, int] | None = None,
    available_backends: Collection[str] | None = None,
    allow_fallback: bool = True,
) -> list[str | None]:
    """Order possible retries. The loader must first identify a backend failure."""
    validate_attn_implementation(requested)
    if requested is None or requested in ("sdpa", "eager"):
        return [requested]
    if requested == "auto":
        if available_backends is None:
            choices = detect_available_attention_backends(sm_capability=sm_capability)
        else:
            choices = _ordered_backends(
                sm_capability or detect_gpu_sm_capability(), available_backends
            )
        return [*choices] if allow_fallback else [choices[0]]
    return [requested, "sdpa", "eager"] if allow_fallback else [requested]


def is_attention_backend_error(error: Exception, backend: str) -> bool:
    """Limit retries to dispatch, import and kernel errors for this attention path."""
    import torch

    message = str(error).lower()
    if (
        isinstance(error, (MemoryError, torch.OutOfMemoryError))
        or "out of memory" in message
    ):
        return False
    if any(
        term in message
        for term in (
            "attn_implementation",
            "attention implementation",
            "attention backend",
        )
    ):
        return True
    if backend == "sdpa":
        return any(
            term in message
            for term in ("sdpa", "scaled_dot_product_attention", "no available kernel")
        )
    name = backend.removeprefix("paged|")
    if "/" in name:
        repo, _, attribute = name.partition(":")
        if repo.lower() in message:
            return True
        if (
            attribute
            and isinstance(error, AttributeError)
            and f"has no attribute '{attribute.lower()}'" in message
        ):
            return True
    return bool(
        re.search(r"(?:flash|flex)[ _-]?att(?:ention|n)", message)
        or "`kernels`" in message
        or "no module named 'kernels'" in message
    )
