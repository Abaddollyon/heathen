# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Next-Gen Heretic contributors

"""Staged multi-objective trial gating, deterministic resume seeding, and Sobol/TPE samplers."""

from __future__ import annotations

import hashlib
import math
from typing import TYPE_CHECKING

from optuna import Trial, TrialPruned
from optuna.samplers import BaseSampler, TPESampler
from optuna.study import StudyDirection
from optuna.trial import FrozenTrial

from .contracts import Gate

if TYPE_CHECKING:
    from .config import Settings
    from .evaluator import Evaluator
    from .scorer import Score


def derive_resume_seed(base_seed: int, completed_trials: int) -> int:
    """Derive a deterministic seed that never replays prior startup draws on resume."""
    if completed_trials <= 0:
        return base_seed
    digest = hashlib.sha256(f"{base_seed}:{completed_trials}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def make_study_sampler(settings: Settings, completed_trials: int = 0) -> BaseSampler:
    """Construct the Optuna sampler configured by settings, preserving resume determinism."""
    base_seed = settings.seed if settings.seed is not None else 0
    effective_seed = derive_resume_seed(base_seed, completed_trials)
    remaining_startup = max(0, settings.n_startup_trials - completed_trials)
    return TPESampler(
        n_startup_trials=remaining_startup,
        n_ei_candidates=128,
        multivariate=True,
        seed=effective_seed,
    )


def build_kl_gate(
    settings: Settings,
    evaluator: Evaluator,
    trial: Trial,
) -> Gate | None:
    """Build an optional hard KL feasibility gate for Optuna multi-objective trials."""
    threshold = settings.prune_kl_max
    if threshold is None:
        return None
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError(f"prune_kl_max must be finite and >= 0, got {threshold}")

    target_name = settings.prune_kl_instance or "KL divergence"

    def _gate(scorer_name: str, score: Score) -> None:
        if scorer_name != target_name:
            return
        if not math.isfinite(score.value):
            trial.set_user_attr("prune_reason", "nonfinite_kl")
            trial.set_user_attr("pruned_scorer", scorer_name)
            raise TrialPruned(f"Non-finite KL value from {scorer_name}")
        if score.value > threshold:
            trial.set_user_attr("prune_reason", "kl_exceeds_threshold")
            trial.set_user_attr("pruned_scorer", scorer_name)
            trial.set_user_attr("pruned_value", float(score.value))
            trial.set_user_attr("prune_threshold", float(threshold))
            raise TrialPruned(
                f"{scorer_name}={score.value:.4f} exceeded prune_kl_max={threshold:.4f}"
            )

    return _gate


def sort_pareto_trials(
    trials: list[FrozenTrial],
    objective_names: list[str],
    directions: list[StudyDirection],
) -> list[FrozenTrial]:
    """Sort Pareto trials with best-first ordering per objective direction."""

    def _key(trial: FrozenTrial) -> tuple[float, ...]:
        scores = trial.user_attrs["scores"]
        parts: list[float] = []
        for name, direction in zip(objective_names, directions, strict=True):
            value = next(
                (
                    float(score["score"]["value"])
                    for score in scores
                    if score["name"] == name
                ),
                float("inf"),
            )
            parts.append(-value if direction == StudyDirection.MAXIMIZE else value)
        return tuple(parts)

    return sorted(trials, key=_key)
