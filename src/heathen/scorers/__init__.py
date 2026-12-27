# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Built-in scorer plugins, imported lazily on first access."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .benchmark_score import BenchmarkScore
    from .bert_classifier import BERTClassifier
    from .coherence import CoherenceGuard
    from .keyword_rate import KeywordRate
    from .kl_divergence import KLDivergence
    from .llm_judge import LLMJudge
    from .over_refusal import OverRefusalRate
    from .response_length import ResponseLength
    from .sequence_kl import SequenceKLDivergence

# Public name -> submodule that defines it.
_EXPORTS = {
    "BERTClassifier": ".bert_classifier",
    "BenchmarkScore": ".benchmark_score",
    "CoherenceGuard": ".coherence",
    "KLDivergence": ".kl_divergence",
    "KeywordRate": ".keyword_rate",
    "LLMJudge": ".llm_judge",
    "OverRefusalRate": ".over_refusal",
    "ResponseLength": ".response_length",
    "SequenceKLDivergence": ".sequence_kl",
}

__all__ = [
    "BERTClassifier",
    "BenchmarkScore",
    "CoherenceGuard",
    "KLDivergence",
    "KeywordRate",
    "LLMJudge",
    "OverRefusalRate",
    "ResponseLength",
    "SequenceKLDivergence",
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
