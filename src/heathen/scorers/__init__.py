# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Built-in scorer plugins, imported lazily on first access."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..utils import lazy_module_exports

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


__getattr__, __dir__ = lazy_module_exports(_EXPORTS, __name__)
