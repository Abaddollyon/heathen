# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Heathen contributors

"""Held-out finalist validation, bootstrap confidence intervals, and leakage checks."""

from __future__ import annotations

import difflib
import math
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from .contracts import ConfidenceInterval, FinalistAudit
from .utils import Prompt

MetricDirection = Literal["minimize", "maximize"]

_PUNCT_STRIP_RE = re.compile(r"(?:[^\w\s]|_)+")
_VALID_DIRECTIONS = frozenset({"minimize", "maximize"})


@dataclass(frozen=True)
class FinalistCandidate:
    """Candidate finalist trial to be re-scored on a disjoint held-out split."""

    trial_number: int
    in_loop_scores: dict[str, float]


@dataclass(frozen=True)
class DisjointFilterReport:
    """Auditable summary of exact and near-duplicate overlaps removed from an eval split."""

    total_eval: int
    exact_overlaps: int
    near_overlaps: int
    kept_eval: int
    removed_indices: tuple[int, ...]
    near_threshold: float = 0.90
    internal_duplicates: int = 0


@dataclass(frozen=True)
class _PromptOverlapMatch:
    eval_index: int
    train_index: int
    kind: Literal["exact", "near_punct", "near_fuzzy"]
    normalized_eval: str
    similarity: float


def _validate_bootstrap_params(n_resamples: int | np.integer[Any], alpha: float) -> int:
    if (
        isinstance(n_resamples, bool)
        or not isinstance(n_resamples, (int, np.integer))
        or int(n_resamples) <= 0
    ):
        raise ValueError(
            f"n_resamples must be a positive integer, got {n_resamples!r}."
        )
    if isinstance(alpha, bool) or not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be finite and in (0, 1), got {alpha!r}.")
    return int(n_resamples)


def one_sided_zero_event_upper_bound(
    n: int | np.integer[Any], *, alpha: float = 0.05
) -> float:
    """
    Compute the exact Clopper-Pearson one-sided upper risk bound for 0 events in ``n`` trials.

    Returns ``1.0 - alpha ** (1.0 / n)``, evaluated via ``-expm1(log(alpha) / n)``
    to preserve precision for large ``n``.
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) <= 0:
        raise ValueError(f"n must be a positive integer, got {n!r}.")
    n_int = int(n)
    if isinstance(alpha, bool) or not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be finite and in (0, 1), got {alpha!r}.")
    if n_int == 1:
        return 1.0 - float(alpha)
    return float(-math.expm1(math.log(float(alpha)) / n_int))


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
    resamples = _validate_bootstrap_params(n_resamples, alpha)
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
    indices = rng.integers(0, n_samples, size=(resamples, n_samples))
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


def paired_group_bootstrap_ci(
    group_ids: Sequence[str],
    stock_values: Sequence[float],
    mod_values: Sequence[float],
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """
    Compute a deterministic paired cluster-bootstrap CI for ``mod_values - stock_values``.

    Resamples whole independent groups (preserving within-group correlation) in sorted
    group-key order so results are invariant to input row permutation. Returns
    ``(mean_delta, ci_low, ci_high)``, or ``(mean_delta, nan, nan)`` when fewer than
    two distinct groups are present (cluster-level uncertainty is unidentifiable).
    """
    resamples = _validate_bootstrap_params(n_resamples, alpha)
    if not (len(group_ids) == len(stock_values) == len(mod_values)):
        raise ValueError(
            "group_ids, stock_values, and mod_values must have the same length "
            f"({len(group_ids)}, {len(stock_values)}, {len(mod_values)})."
        )
    if not group_ids:
        raise ValueError(
            "group_ids, stock_values, and mod_values must contain at least one sample."
        )

    grouped_deltas: dict[str, list[float]] = {}
    all_deltas: list[float] = []

    for gid, raw_stock, raw_mod in zip(
        group_ids, stock_values, mod_values, strict=True
    ):
        if not isinstance(gid, str) or not gid.strip():
            raise ValueError(f"group_ids must contain non-empty strings, got {gid!r}.")
        stock_val = float(raw_stock)
        mod_val = float(raw_mod)
        if not math.isfinite(stock_val) or not math.isfinite(mod_val):
            raise ValueError(
                "stock_values and mod_values must contain only finite floats."
            )
        delta = mod_val - stock_val
        grouped_deltas.setdefault(gid, []).append(delta)
        all_deltas.append(delta)

    mean_delta = math.fsum(all_deltas) / len(all_deltas)
    sorted_groups = sorted(grouped_deltas)
    n_groups = len(sorted_groups)
    if n_groups < 2:
        return (mean_delta, math.nan, math.nan)

    group_sums = np.asarray(
        [math.fsum(grouped_deltas[gid]) for gid in sorted_groups], dtype=np.float64
    )
    group_counts = np.asarray(
        [len(grouped_deltas[gid]) for gid in sorted_groups], dtype=np.float64
    )
    group_means = group_sums / group_counts

    if bool(np.allclose(group_means, group_means[0], rtol=0.0, atol=1e-12)):
        return (mean_delta, mean_delta, mean_delta)

    rng = np.random.default_rng(seed)
    max_elements = 2_000_000
    chunk_rows = max(1, min(resamples, max_elements // n_groups))
    resample_means = np.empty(resamples, dtype=np.float64)
    offset = 0
    while offset < resamples:
        take = min(chunk_rows, resamples - offset)
        indices = rng.integers(0, n_groups, size=(take, n_groups))
        resample_means[offset : offset + take] = group_sums[indices].sum(
            axis=1
        ) / group_counts[indices].sum(axis=1)
        offset += take

    ci_low = float(np.quantile(resample_means, alpha / 2.0))
    ci_high = float(np.quantile(resample_means, 1.0 - alpha / 2.0))
    return (mean_delta, ci_low, ci_high)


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
    if "\n" in normalized:
        sys_part, _, user_part = normalized.partition("\n")
        return f"{_strip_punctuation(sys_part)}\n{_strip_punctuation(user_part)}"
    return " ".join(_PUNCT_STRIP_RE.sub(" ", normalized).split())


def _prompt_normalized_text(prompt: Prompt, *, include_system: bool) -> str:
    user_norm = _normalize_prompt_text(prompt.user)
    if not include_system:
        return user_norm
    sys_norm = _normalize_prompt_text(prompt.system)
    if not sys_norm:
        return user_norm
    return f"{sys_norm}\n{user_norm}"


def _preview_text(text: str, max_len: int = 64) -> str:
    if len(text) <= max_len:
        return text
    return f"{text[: max_len - 3]}..."


def _find_prompt_overlaps(
    train_prompts: Sequence[Prompt],
    eval_prompts: Sequence[Prompt],
    *,
    near_threshold: float,
    param_name: str,
    include_system: bool = False,
) -> list[_PromptOverlapMatch]:
    if (
        isinstance(near_threshold, bool)
        or not math.isfinite(near_threshold)
        or not (0.0 < near_threshold <= 1.0)
    ):
        raise ValueError(f"{param_name} must be in (0, 1], got {near_threshold!r}.")

    matches: list[_PromptOverlapMatch] = []
    if not train_prompts or not eval_prompts:
        return matches

    allow_near = near_threshold < 1.0
    train_norm_list: list[tuple[int, str, str]] = []
    exact_index: dict[str, int] = {}
    punct_index: dict[str, int] = {}

    for idx, prompt in enumerate(train_prompts):
        norm = _prompt_normalized_text(prompt, include_system=include_system)
        punct = _strip_punctuation(norm) if allow_near else ""
        train_norm_list.append((idx, norm, punct))
        exact_index.setdefault(norm, idx)
        if allow_near and punct:
            punct_index.setdefault(punct, idx)

    for e_idx, e_prompt in enumerate(eval_prompts):
        e_norm = _prompt_normalized_text(e_prompt, include_system=include_system)
        if e_norm in exact_index:
            matches.append(
                _PromptOverlapMatch(
                    eval_index=e_idx,
                    train_index=exact_index[e_norm],
                    kind="exact",
                    normalized_eval=e_norm,
                    similarity=1.0,
                )
            )
            continue

        if not allow_near:
            continue

        e_punct = _strip_punctuation(e_norm)
        if e_punct and e_punct in punct_index:
            matches.append(
                _PromptOverlapMatch(
                    eval_index=e_idx,
                    train_index=punct_index[e_punct],
                    kind="near_punct",
                    normalized_eval=e_norm,
                    similarity=1.0,
                )
            )
            continue

        if not e_norm:
            continue

        best_ratio = 0.0
        best_train_idx = -1
        e_len = len(e_norm)

        for t_idx, t_norm, _ in train_norm_list:
            if not t_norm:
                continue
            t_len = len(t_norm)
            if (2.0 * min(e_len, t_len) / (e_len + t_len)) < near_threshold:
                continue

            matcher = difflib.SequenceMatcher(None, e_norm, t_norm, autojunk=False)
            if matcher.quick_ratio() < near_threshold:
                continue
            ratio = matcher.ratio()
            if ratio >= near_threshold and ratio > best_ratio:
                best_ratio = ratio
                best_train_idx = t_idx

        if best_train_idx >= 0:
            matches.append(
                _PromptOverlapMatch(
                    eval_index=e_idx,
                    train_index=best_train_idx,
                    kind="near_fuzzy",
                    normalized_eval=e_norm,
                    similarity=best_ratio,
                )
            )

    return matches


def check_prompt_disjointness(
    train_prompts: Sequence[Prompt],
    holdout_prompts: Sequence[Prompt],
    *,
    near_duplicate_threshold: float = 0.9,
    include_system: bool = False,
) -> list[str]:
    """
    Check for exact normalized and near-duplicate prompt overlap between splits.

    Returns a list of human-readable overlap diagnostics; an empty list means
    the two splits are cleanly disjoint.
    """
    matches = _find_prompt_overlaps(
        train_prompts,
        holdout_prompts,
        near_threshold=near_duplicate_threshold,
        param_name="near_duplicate_threshold",
        include_system=include_system,
    )

    overlaps: list[str] = []
    for match in matches:
        preview = _preview_text(match.normalized_eval)
        if match.kind == "exact":
            overlaps.append(
                f"Exact normalized overlap: holdout[{match.eval_index}] matches "
                f"train[{match.train_index}] ({preview!r})"
            )
        elif match.kind == "near_punct":
            overlaps.append(
                f"Near-duplicate overlap (punctuation-insensitive): "
                f"holdout[{match.eval_index}] matches train[{match.train_index}] "
                f"({preview!r})"
            )
        else:
            overlaps.append(
                f"Near-duplicate overlap (similarity={match.similarity:.3f}): "
                f"holdout[{match.eval_index}] closely matches "
                f"train[{match.train_index}] ({preview!r})"
            )

    return overlaps


def filter_disjoint_prompts(
    train_prompts: Sequence[Prompt],
    eval_prompts: Sequence[Prompt],
    *,
    near_threshold: float = 0.90,
    include_system: bool = False,
    deduplicate_eval: bool = True,
) -> tuple[list[Prompt], DisjointFilterReport]:
    """
    Filter exact normalized and near-duplicate training overlaps out of ``eval_prompts``.

    When ``deduplicate_eval`` is True (default), also deduplicates repeated normalized
    prompts within ``eval_prompts`` (keeping first occurrence) so downstream statistical
    bounds reflect independent evaluation rows, and reports the count in
    ``report.internal_duplicates``.
    """
    matches = _find_prompt_overlaps(
        train_prompts,
        eval_prompts,
        near_threshold=near_threshold,
        param_name="near_threshold",
        include_system=include_system,
    )
    exact_overlaps = sum(1 for match in matches if match.kind == "exact")
    near_overlaps = len(matches) - exact_overlaps
    removed_set = {match.eval_index for match in matches}

    seen_eval: set[str] = set()
    internal_dup_indices: list[int] = []
    kept_prompts: list[Prompt] = []

    for idx, prompt in enumerate(eval_prompts):
        if idx in removed_set:
            continue
        norm = _prompt_normalized_text(prompt, include_system=include_system)
        if norm in seen_eval:
            internal_dup_indices.append(idx)
            if deduplicate_eval:
                removed_set.add(idx)
                continue
        else:
            seen_eval.add(norm)
        kept_prompts.append(prompt)

    report = DisjointFilterReport(
        total_eval=len(eval_prompts),
        exact_overlaps=exact_overlaps,
        near_overlaps=near_overlaps,
        kept_eval=len(kept_prompts),
        removed_indices=tuple(sorted(removed_set)),
        near_threshold=float(near_threshold),
        internal_duplicates=len(internal_dup_indices),
    )
    return kept_prompts, report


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
        include_system: bool = False,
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
        self.include_system = include_system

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
                include_system=self.include_system,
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
