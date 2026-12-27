# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Next-Gen Heretic contributors

"""Model, adapter, and control-vector exporters."""

from __future__ import annotations

from ..contracts import Exporter

EXPORTERS: dict[str, Exporter] = {}


def register_exporter(exporter: Exporter) -> None:
    """Register an exporter by its canonical name."""
    EXPORTERS[exporter.name] = exporter


__all__ = ["EXPORTERS", "Exporter", "register_exporter"]
