# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Next-Gen Heretic contributors

"""Staged multi-objective trial gating, deterministic resume seeding, and Sobol/TPE samplers."""

from __future__ import annotations

import hashlib
import math
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from optuna import Study, Trial, TrialPruned
from optuna.distributions import BaseDistribution
from optuna.exceptions import ExperimentalWarning
from optuna.samplers import BaseSampler, QMCSampler, TPESampler
from optuna.study import StudyDirection
from optuna.trial import FrozenTrial, TrialState

from .contracts import Gate

if TYPE_CHECKING:
    from .config import Settings
    from .evaluator import Evaluator
    from .scorer import Score


def derive_resume_seed(base_seed: int, completed_trials: int) -> int:
    """Derive a deterministic 32-bit unsigned seed that never replays prior startup draws on resume."""
    if completed_trials <= 0:
        return base_seed
    digest = hashlib.sha256(f"{base_seed}:{completed_trials}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


class HybridQmcTpeSampler(BaseSampler):
    """Sobol QMC startup exploration sampler that transitions cleanly to multivariate TPE."""

    def __init__(
        self,
        n_startup_trials: int,
        base_seed: int = 0,
        completed_trials: int = 0,
        *,
        n_ei_candidates: int = 128,
        multivariate: bool = True,
    ) -> None:
        if n_startup_trials < 0:
            raise ValueError(
                f"n_startup_trials must be non-negative, got {n_startup_trials}"
            )
        self.n_startup_trials = n_startup_trials
        self.base_seed = base_seed
        self.completed_trials = max(0, completed_trials)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ExperimentalWarning)
            self._qmc_sampler = QMCSampler(
                qmc_type="sobol",
                scramble=True,
                seed=base_seed,
            )

        self._tpe_sampler = TPESampler(
            n_startup_trials=0,
            n_ei_candidates=n_ei_candidates,
            multivariate=multivariate,
            seed=derive_resume_seed(base_seed, self.completed_trials),
        )

    @property
    def qmc_sampler(self) -> QMCSampler:
        return self._qmc_sampler

    @property
    def tpe_sampler(self) -> TPESampler:
        return self._tpe_sampler

    def _select_sampler(self, trial: FrozenTrial) -> BaseSampler:
        if trial.number < self.n_startup_trials:
            return self._qmc_sampler
        return self._tpe_sampler

    def infer_relative_search_space(
        self,
        study: Study,
        trial: FrozenTrial,
    ) -> dict[str, BaseDistribution]:
        return self._select_sampler(trial).infer_relative_search_space(study, trial)

    def sample_relative(
        self,
        study: Study,
        trial: FrozenTrial,
        search_space: dict[str, BaseDistribution],
    ) -> dict[str, Any]:
        return self._select_sampler(trial).sample_relative(study, trial, search_space)

    def sample_independent(
        self,
        study: Study,
        trial: FrozenTrial,
        param_name: str,
        param_distribution: BaseDistribution,
    ) -> Any:
        return self._select_sampler(trial).sample_independent(
            study, trial, param_name, param_distribution
        )

    def before_trial(self, study: Study, trial: FrozenTrial) -> None:
        self._select_sampler(trial).before_trial(study, trial)

    def after_trial(
        self,
        study: Study,
        trial: FrozenTrial,
        state: TrialState,
        values: Sequence[float] | None,
    ) -> None:
        self._select_sampler(trial).after_trial(study, trial, state, values)

    def reseed_rng(self) -> None:
        self._qmc_sampler.reseed_rng()
        self._tpe_sampler.reseed_rng()


def make_study_sampler(settings: Settings, completed_trials: int = 0) -> BaseSampler:
    """Construct the Optuna sampler configured by settings, preserving resume determinism."""
    base_seed = settings.seed if settings.seed is not None else 0
    completed = max(0, completed_trials)
    if (
        settings.startup_sampler == "sobol"
        and settings.n_startup_trials > 0
        and completed < settings.n_startup_trials
    ):
        return HybridQmcTpeSampler(
            n_startup_trials=settings.n_startup_trials,
            base_seed=base_seed,
            completed_trials=completed,
        )

    effective_seed = derive_resume_seed(base_seed, completed)
    # Optuna's TPESampler already counts existing (COMPLETE, PRUNED) trials against
    # n_startup_trials; pass the configured total directly so resume does not double-subtract.
    return TPESampler(
        n_startup_trials=settings.n_startup_trials,
        n_ei_candidates=128,
        multivariate=True,
        seed=effective_seed,
    )


def resolve_kl_gate_target(settings: Settings, evaluator: Evaluator) -> str:
    """Resolve and validate the scorer display name targeted by the KL pruning gate."""
    entries = evaluator.get_scorer_entries()
    if not entries:
        raise ValueError(
            "Cannot resolve KL pruning gate: evaluator has no configured scorers."
        )

    if settings.prune_kl_instance is not None:
        matched = [
            entry for entry in entries if entry.name == settings.prune_kl_instance
        ]
        if not matched:
            available = ", ".join(repr(entry.name) for entry in entries)
            raise ValueError(
                f"Configured prune_kl_instance={settings.prune_kl_instance!r} "
                f"does not match any configured scorer ({available})."
            )
        if len(matched) > 1:
            raise ValueError(
                f"Configured prune_kl_instance={settings.prune_kl_instance!r} "
                "matched multiple scorers."
            )
        target = matched[0]
    else:
        candidates = [
            entry
            for entry in entries
            if entry.scorer.cost_tier == 0 or "kl" in entry.name.lower()
        ]
        if not candidates:
            available = ", ".join(repr(entry.name) for entry in entries)
            raise ValueError(
                "prune_kl_max is set, but no KL scorer (cost_tier == 0 or name containing 'kl') "
                f"is configured ({available})."
            )
        if len(candidates) == 1:
            target = candidates[0]
        else:
            kl_named = [entry for entry in candidates if "kl" in entry.name.lower()]
            if len(kl_named) > 1:
                names = ", ".join(repr(entry.name) for entry in kl_named)
                raise ValueError(
                    f"Ambiguous KL pruning gate: multiple KL scorers configured ({names}). "
                    "Set prune_kl_instance to choose one explicitly."
                )
            if len(kl_named) == 1:
                target = kl_named[0]
            else:
                names = ", ".join(repr(entry.name) for entry in candidates)
                raise ValueError(
                    f"Ambiguous KL pruning gate: multiple cost_tier == 0 scorers configured "
                    f"({names}) and none is named as a KL scorer. Set prune_kl_instance explicitly."
                )

    if target.config.optimization == "maximize":
        raise ValueError(
            f"KL pruning gate cannot target maximized scorer {target.name!r} "
            "(optimization='maximize')."
        )

    return target.name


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

    target_name = resolve_kl_gate_target(settings, evaluator)

    def _gate(scorer_name: str, score: Score) -> None:
        if scorer_name != target_name:
            return
        if not math.isfinite(score.value):
            trial.set_user_attr("prune_reason", "nonfinite_kl")
            trial.set_user_attr("pruned_scorer", scorer_name)
            trial.set_user_attr("pruned_value", float(score.value))
            trial.set_user_attr("prune_threshold", float(threshold))
            raise TrialPruned(f"Non-finite KL value ({score.value}) from {scorer_name}")
        if score.value > threshold:
            trial.set_user_attr("prune_reason", "kl_exceeds_threshold")
            trial.set_user_attr("pruned_scorer", scorer_name)
            trial.set_user_attr("pruned_value", float(score.value))
            trial.set_user_attr("prune_threshold", float(threshold))
            raise TrialPruned(
                f"{scorer_name}={score.value:.4f} exceeded prune_kl_max={threshold:.4f}"
            )

    return _gate


def can_early_prune_kl(
    partial_kl_sum: float,
    total_prompts: int,
    threshold: float,
    margin: float = 1e-6,
) -> bool:
    """Return True iff the exact nonnegative lower bound proves final mean KL > threshold."""
    if total_prompts <= 0:
        raise ValueError(f"total_prompts must be positive, got {total_prompts}")
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError(f"threshold must be finite and >= 0, got {threshold}")
    if not math.isfinite(margin) or margin < 0:
        raise ValueError(f"margin must be finite and >= 0, got {margin}")
    return (partial_kl_sum / total_prompts) > (threshold + margin)


def sort_pareto_trials(
    trials: Sequence[FrozenTrial],
    objective_names: Sequence[str],
    directions: Sequence[StudyDirection],
) -> list[FrozenTrial]:
    """Sort Pareto trials with best-first ordering per objective direction."""
    if len(objective_names) != len(directions):
        raise ValueError(
            f"objective_names ({len(objective_names)}) and directions ({len(directions)}) "
            "must have the same length"
        )

    def _lookup_value(scores: Sequence[Any], name: str) -> float | None:
        for entry in scores:
            if not isinstance(entry, dict) or entry.get("name") != name:
                continue
            score_payload = entry.get("score")
            if not isinstance(score_payload, dict) or "value" not in score_payload:
                return None
            raw_value = score_payload["value"]
            if raw_value is None:
                return None
            value = float(raw_value)
            if math.isnan(value):
                return None
            return value
        return None

    def _key(trial: FrozenTrial) -> tuple[tuple[int, float], ...]:
        raw_scores = trial.user_attrs.get("scores")
        scores: Sequence[Any] = (
            raw_scores
            if isinstance(raw_scores, Sequence)
            and not isinstance(raw_scores, (str, bytes))
            else ()
        )
        parts: list[tuple[int, float]] = []
        for name, direction in zip(objective_names, directions, strict=True):
            value = _lookup_value(scores, name)
            if value is None:
                parts.append((1, float("inf")))
            elif direction == StudyDirection.MAXIMIZE:
                parts.append((0, -value))
            else:
                parts.append((0, value))
        return tuple(parts)

    return sorted(trials, key=_key)
