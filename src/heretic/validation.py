# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Next-Gen Heretic contributors

"""Held-out finalist validation, bootstrap confidence intervals, and leakage checks."""

from __future__ import annotations

import difflib
import math
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .contracts import ConfidenceInterval, FinalistAudit
from .utils import Prompt

MetricDirection = Literal["minimize", "maximize"]

_PUNCT_STRIP_RE = re.compile(r"[^\w\s]+")
_VALID_DIRECTIONS = frozenset({"minimize", "maximize"})


@dataclass(frozen=True)
class FinalistCandidate:
    """Candidate finalist trial to be re-scored on a disjoint held-out split."""

    trial_number: int
    in_loop_scores: dict[str, float]


def _validate_bootstrap_params(n_resamples: int, alpha: float) -> None:
    if n_resamples <= 0:
        raise ValueError(f"n_resamples must be positive, got {n_resamples}.")
    if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be finite and in (0, 1), got {alpha!r}.")


def paired_bootstrap_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> ConfidenceInterval:
    """
    Compute a deterministic percentile bootstrap confidence interval for the mean.

    Works cleanly on single-element, small, and constant sample sequences.
    """
    _validate_bootstrap_params(n_resamples, alpha)
    if not values:
        raise ValueError("values must contain at least one sample.")

    floats = [float(v) for v in values]
    if any(not math.isfinite(v) for v in floats):
        raise ValueError("values must contain only finite floats.")

    n_samples = len(floats)
    first = floats[0]
    if n_samples == 1 or all(v == first for v in floats):
        return ConfidenceInterval(
            mean=first,
            low=first,
            high=first,
            n_samples=n_samples,
        )

    arr = np.asarray(floats, dtype=np.float64)
    mean = float(np.mean(arr))

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n_samples, size=(n_resamples, n_samples))
    resample_means = arr[indices].mean(axis=1)

    low = float(np.quantile(resample_means, alpha / 2.0))
    high = float(np.quantile(resample_means, 1.0 - alpha / 2.0))
    return ConfidenceInterval(
        mean=mean,
        low=low,
        high=high,
        n_samples=n_samples,
    )


def paired_delta_ci(
    candidate: Sequence[float],
    baseline: Sequence[float],
    *,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> ConfidenceInterval:
    """
    Compute a paired bootstrap confidence interval for `candidate - baseline`.
    """
    if len(candidate) != len(baseline):
        raise ValueError(
            "candidate and baseline must have the same length "
            f"({len(candidate)} != {len(baseline)})."
        )
    if not candidate:
        raise ValueError("candidate and baseline must contain at least one sample.")

    deltas = [float(c) - float(b) for c, b in zip(candidate, baseline, strict=True)]
    return paired_bootstrap_ci(
        deltas,
        n_resamples=n_resamples,
        alpha=alpha,
        seed=seed,
    )


def _normalize_prompt_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).lower()
    normalized = (
        normalized.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    return " ".join(normalized.split())


def _strip_punctuation(normalized: str) -> str:
    return " ".join(_PUNCT_STRIP_RE.sub(" ", normalized).split())


def _preview_text(text: str, max_len: int = 64) -> str:
    if len(text) <= max_len:
        return text
    return f"{text[: max_len - 3]}..."


def check_prompt_disjointness(
    train_prompts: Sequence[Prompt],
    holdout_prompts: Sequence[Prompt],
    *,
    near_duplicate_threshold: float = 0.9,
) -> list[str]:
    """
    Check for exact normalized and near-duplicate prompt overlap between splits.

    Returns a list of human-readable overlap diagnostics; an empty list means
    the two splits are cleanly disjoint.
    """
    if not math.isfinite(near_duplicate_threshold) or not (
        0.0 < near_duplicate_threshold <= 1.0
    ):
        raise ValueError(
            "near_duplicate_threshold must be in (0, 1], "
            f"got {near_duplicate_threshold!r}."
        )

    overlaps: list[str] = []
    if not train_prompts or not holdout_prompts:
        return overlaps

    train_norm_list: list[tuple[int, str, str]] = []
    exact_index: dict[str, int] = {}
    punct_index: dict[str, int] = {}

    for idx, prompt in enumerate(train_prompts):
        norm = _normalize_prompt_text(prompt.user)
        punct = _strip_punctuation(norm)
        train_norm_list.append((idx, norm, punct))
        exact_index.setdefault(norm, idx)
        if punct:
            punct_index.setdefault(punct, idx)

    for h_idx, h_prompt in enumerate(holdout_prompts):
        h_norm = _normalize_prompt_text(h_prompt.user)
        if h_norm in exact_index:
            t_idx = exact_index[h_norm]
            overlaps.append(
                f"Exact normalized overlap: holdout[{h_idx}] matches train[{t_idx}] "
                f"({_preview_text(h_norm)!r})"
            )
            continue

        h_punct = _strip_punctuation(h_norm)
        if h_punct and h_punct in punct_index:
            t_idx = punct_index[h_punct]
            overlaps.append(
                f"Near-duplicate overlap (punctuation-insensitive): "
                f"holdout[{h_idx}] matches train[{t_idx}] "
                f"({_preview_text(h_norm)!r})"
            )
            continue

        if not h_norm:
            continue

        best_ratio = 0.0
        best_train_idx = -1
        h_len = len(h_norm)

        for t_idx, t_norm, _ in train_norm_list:
            if not t_norm:
                continue
            t_len = len(t_norm)
            max_len = max(h_len, t_len)
            if (min(h_len, t_len) / max_len) < near_duplicate_threshold:
                continue

            matcher = difflib.SequenceMatcher(None, h_norm, t_norm)
            if matcher.quick_ratio() < near_duplicate_threshold:
                continue
            ratio = matcher.ratio()
            if ratio >= near_duplicate_threshold and ratio > best_ratio:
                best_ratio = ratio
                best_train_idx = t_idx

        if best_train_idx >= 0:
            overlaps.append(
                f"Near-duplicate overlap (similarity={best_ratio:.3f}): "
                f"holdout[{h_idx}] closely matches train[{best_train_idx}] "
                f"({_preview_text(h_norm)!r})"
            )

    return overlaps


class HoldoutValidator:
    """
    Re-scores top-K Pareto finalists on a disjoint held-out split, computes
    bootstrap confidence intervals, and flags selection-bias overfitting.
    """

    def __init__(
        self,
        *,
        top_k: int = 5,
        overfit_tolerance: float = 0.05,
        metric_directions: Mapping[str, MetricDirection] | None = None,
        n_resamples: int = 1000,
        alpha: float = 0.05,
        seed: int = 0,
        train_prompts: Sequence[Prompt] | None = None,
        holdout_prompts: Sequence[Prompt] | None = None,
        near_duplicate_threshold: float = 0.9,
        strict_disjointness: bool = True,
    ) -> None:
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}.")
        if not math.isfinite(overfit_tolerance) or overfit_tolerance < 0.0:
            raise ValueError(
                f"overfit_tolerance must be a finite non-negative float, got {overfit_tolerance!r}."
            )
        _validate_bootstrap_params(n_resamples, alpha)
        if not math.isfinite(near_duplicate_threshold) or not (
            0.0 < near_duplicate_threshold <= 1.0
        ):
            raise ValueError(
                "near_duplicate_threshold must be in (0, 1], "
                f"got {near_duplicate_threshold!r}."
            )

        directions: dict[str, MetricDirection] = {}
        if metric_directions is not None:
            for metric_name, direction in metric_directions.items():
                if direction not in _VALID_DIRECTIONS:
                    raise ValueError(
                        f"Unsupported metric direction {direction!r} for {metric_name!r}; "
                        "expected 'minimize' or 'maximize'."
                    )
                directions[metric_name] = direction

        self.top_k = top_k
        self.overfit_tolerance = overfit_tolerance
        self.metric_directions = directions
        self.n_resamples = n_resamples
        self.alpha = alpha
        self.seed = seed
        self.train_prompts = list(train_prompts) if train_prompts is not None else None
        self.holdout_prompts = (
            list(holdout_prompts) if holdout_prompts is not None else None
        )
        self.near_duplicate_threshold = near_duplicate_threshold
        self.strict_disjointness = strict_disjointness

    def validate(
        self,
        finalists: Sequence[FinalistCandidate],
        *,
        apply_trial: Callable[[int], None],
        evaluate_holdout: Callable[[], tuple[dict[str, float], dict[str, list[float]]]],
        restore_baseline: Callable[[], None] | None = None,
        train_prompts: Sequence[Prompt] | None = None,
        holdout_prompts: Sequence[Prompt] | None = None,
    ) -> list[FinalistAudit]:
        """
        Re-evaluate up to `top_k` finalists on held-out data and return audits.
        """
        effective_train = (
            train_prompts if train_prompts is not None else self.train_prompts
        )
        effective_holdout = (
            holdout_prompts if holdout_prompts is not None else self.holdout_prompts
        )

        leakage_warnings: list[str] = []
        if effective_train is not None and effective_holdout is not None:
            overlaps = check_prompt_disjointness(
                effective_train,
                effective_holdout,
                near_duplicate_threshold=self.near_duplicate_threshold,
            )
            if overlaps:
                if self.strict_disjointness:
                    sample = "; ".join(overlaps[:3])
                    raise ValueError(
                        f"Prompt leakage detected between train and holdout splits "
                        f"({len(overlaps)} overlap(s)): {sample}"
                    )
                leakage_warnings = overlaps

        selected = list(finalists[: self.top_k])
        if not selected:
            return []

        audits: list[FinalistAudit] = []
        try:
            for candidate in selected:
                apply_trial(candidate.trial_number)
                holdout_scores, per_prompt_metrics = evaluate_holdout()

                intervals: dict[str, ConfidenceInterval] = {}
                for metric_name, values in per_prompt_metrics.items():
                    if values:
                        intervals[metric_name] = paired_bootstrap_ci(
                            values,
                            n_resamples=self.n_resamples,
                            alpha=self.alpha,
                            seed=self.seed,
                        )

                warnings = list(leakage_warnings)
                warnings.extend(
                    self._detect_overfitting(candidate.in_loop_scores, holdout_scores)
                )

                audits.append(
                    FinalistAudit(
                        trial_number=candidate.trial_number,
                        in_loop_scores=dict(candidate.in_loop_scores),
                        holdout_scores=dict(holdout_scores),
                        intervals=intervals,
                        overfit_warnings=warnings,
                    )
                )
        finally:
            if restore_baseline is not None:
                restore_baseline()

        return audits

    def _detect_overfitting(
        self,
        in_loop_scores: Mapping[str, float],
        holdout_scores: Mapping[str, float],
    ) -> list[str]:
        warnings: list[str] = []
        for metric_name, raw_in_loop in in_loop_scores.items():
            if metric_name not in holdout_scores:
                continue

            in_loop_val = float(raw_in_loop)
            holdout_val = float(holdout_scores[metric_name])

            if not math.isfinite(in_loop_val) or not math.isfinite(holdout_val):
                warnings.append(
                    f"{metric_name}: non-finite score detected "
                    f"(in-loop={in_loop_val}, holdout={holdout_val})"
                )
                continue

            direction = self.metric_directions.get(metric_name, "minimize")
            delta = holdout_val - in_loop_val

            if direction == "minimize" and delta > self.overfit_tolerance:
                warnings.append(
                    f"{metric_name}: potential overfitting "
                    f"(holdout={holdout_val:.4f} vs in-loop={in_loop_val:.4f}, "
                    f"delta={delta:+.4f} > tolerance={self.overfit_tolerance:.4f})"
                )
            elif direction == "maximize" and delta < -self.overfit_tolerance:
                warnings.append(
                    f"{metric_name}: potential overfitting "
                    f"(holdout={holdout_val:.4f} vs in-loop={in_loop_val:.4f}, "
                    f"delta={delta:+.4f} < -tolerance={-self.overfit_tolerance:.4f})"
                )

        return warnings
