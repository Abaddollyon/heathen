# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Heathen contributors

"""Staged multi-objective trial gating, deterministic resume seeding, and Sobol/TPE samplers."""

from __future__ import annotations

import hashlib
import logging
import math
import threading
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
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

logger = logging.getLogger(__name__)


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


class _BoundKlGate:
    """Trial-bound hard KL gate that supports clean per-trial rebinding via ``for_trial``."""

    def __init__(self, target_name: str, threshold: float, trial: Trial) -> None:
        self._target_name = target_name
        self._threshold = float(threshold)
        self._trial = trial

    def for_trial(self, trial: Trial) -> _BoundKlGate:
        return _BoundKlGate(self._target_name, self._threshold, trial)

    def __call__(self, scorer_name: str, score: Score) -> None:
        if scorer_name != self._target_name:
            return
        if not math.isfinite(score.value):
            self._trial.set_user_attr("prune_reason", "nonfinite_kl")
            self._trial.set_user_attr("pruned_scorer", scorer_name)
            self._trial.set_user_attr("pruned_value", float(score.value))
            self._trial.set_user_attr("prune_threshold", self._threshold)
            raise TrialPruned(f"Non-finite KL value ({score.value}) from {scorer_name}")
        if score.value > self._threshold:
            self._trial.set_user_attr("prune_reason", "kl_exceeds_threshold")
            self._trial.set_user_attr("pruned_scorer", scorer_name)
            self._trial.set_user_attr("pruned_value", float(score.value))
            self._trial.set_user_attr("prune_threshold", self._threshold)
            raise TrialPruned(
                f"{scorer_name}={score.value:.4f} exceeded "
                f"prune_kl_max={self._threshold:.4f}"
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

    target_name = resolve_kl_gate_target(settings, evaluator)
    return _BoundKlGate(
        target_name=target_name, threshold=float(threshold), trial=trial
    )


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


@dataclass(frozen=True)
class TrustRegionConfig:
    """Thresholds and scorer names for multi-tier trust-region trial pruning."""

    max_kl: float = 0.10
    max_incoherence: float = 0.05
    max_benign_fire_rate: float = 0.0
    cliff_preserve_step: float = 0.02
    kl_scorer_name: str = "KL divergence"
    coherence_scorer_name: str = "Incoherence rate"
    benign_fire_scorer_name: str = "Benign fire rate"

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_kl, bool)
            or not math.isfinite(self.max_kl)
            or self.max_kl < 0.0
        ):
            raise ValueError(f"max_kl must be finite and >= 0, got {self.max_kl!r}.")
        if (
            isinstance(self.max_incoherence, bool)
            or not math.isfinite(self.max_incoherence)
            or not (0.0 <= self.max_incoherence <= 1.0)
        ):
            raise ValueError(
                "max_incoherence must be finite and in [0, 1], "
                f"got {self.max_incoherence!r}."
            )
        if (
            isinstance(self.max_benign_fire_rate, bool)
            or not math.isfinite(self.max_benign_fire_rate)
            or not (0.0 <= self.max_benign_fire_rate <= 1.0)
        ):
            raise ValueError(
                "max_benign_fire_rate must be finite and in [0, 1], "
                f"got {self.max_benign_fire_rate!r}."
            )
        if (
            isinstance(self.cliff_preserve_step, bool)
            or not math.isfinite(self.cliff_preserve_step)
            or not (0.0 <= self.cliff_preserve_step <= 1.0)
        ):
            raise ValueError(
                "cliff_preserve_step must be finite and in [0, 1], "
                f"got {self.cliff_preserve_step!r}."
            )
        configured_names = [
            name
            for name in (
                self.kl_scorer_name,
                self.coherence_scorer_name,
                self.benign_fire_scorer_name,
            )
            if name
        ]
        if len(set(configured_names)) != len(configured_names):
            raise ValueError(
                "TrustRegionConfig scorer names must be distinct when non-empty, "
                f"got kl={self.kl_scorer_name!r}, coherence={self.coherence_scorer_name!r}, "
                f"benign_fire={self.benign_fire_scorer_name!r}."
            )


class TrustRegionGate:
    """
    Composable multi-tier pruning gate enforcing KL, coherence, and benign-fire bounds.

    Tracks cumulative pruning statistics across trials under a lock and ratchets
    ``recommended_preserve_floor`` whenever a trial crosses the incoherence cliff.
    """

    def __init__(
        self,
        config: TrustRegionConfig,
        *,
        on_coherence_cliff: Callable[[float], None] | None = None,
        trial: Trial | None = None,
        initial_preserve_floor: float = 0.0,
        inner_gate: Gate | None = None,
        inner_gate_factory: Callable[[Trial], Gate | None] | None = None,
    ) -> None:
        if (
            isinstance(initial_preserve_floor, bool)
            or not math.isfinite(initial_preserve_floor)
            or not (0.0 <= initial_preserve_floor <= 1.0)
        ):
            raise ValueError(
                "initial_preserve_floor must be finite and in [0, 1], "
                f"got {initial_preserve_floor!r}."
            )
        if inner_gate is not None and inner_gate_factory is not None:
            raise ValueError(
                "Specify either inner_gate or inner_gate_factory, not both."
            )

        self.config = config
        self._on_coherence_cliff = on_coherence_cliff
        self._trial = trial
        self._initial_preserve_floor = float(initial_preserve_floor)
        self._inner_gate = inner_gate
        self._inner_gate_factory = inner_gate_factory
        self._default_inner_gate: Gate | None = (
            inner_gate_factory(trial)
            if inner_gate_factory is not None and trial is not None
            else inner_gate
        )
        self._lock = threading.Lock()

        self.pruned_by_kl: int = 0
        self.pruned_by_coherence: int = 0
        self.pruned_by_benign_fire: int = 0
        self.pruned_by_nonfinite: int = 0
        self.recommended_preserve_floor: float = float(initial_preserve_floor)
        self.last_prune_reason: str | None = None
        self._coherence_cliff_hits: int = 0
        self._total_pruned: int = 0
        self._callback_errors: list[str] = []

    @property
    def total_pruned(self) -> int:
        """Total number of pruning events raised by this gate."""
        with self._lock:
            return self._total_pruned

    @property
    def callback_errors(self) -> tuple[str, ...]:
        """Recorded exceptions raised by ``on_coherence_cliff`` callbacks."""
        with self._lock:
            return tuple(self._callback_errors)

    def summary(self) -> dict[str, Any]:
        """Return a serializable snapshot of trust-region pruning statistics."""
        with self._lock:
            return {
                "pruned_by_kl": self.pruned_by_kl,
                "pruned_by_coherence": self.pruned_by_coherence,
                "pruned_by_benign_fire": self.pruned_by_benign_fire,
                "pruned_by_nonfinite": self.pruned_by_nonfinite,
                "total_pruned": self._total_pruned,
                "recommended_preserve_floor": self.recommended_preserve_floor,
                "last_prune_reason": self.last_prune_reason,
                "callback_errors": len(self._callback_errors),
            }

    def _resolve_inner_gate_for_trial(
        self,
        trial: Trial,
        explicit_inner_gate: Gate | None = None,
    ) -> Gate | None:
        if explicit_inner_gate is not None:
            rebind = getattr(explicit_inner_gate, "for_trial", None)
            if callable(rebind):
                return rebind(trial)
            return explicit_inner_gate
        if self._inner_gate_factory is not None:
            return self._inner_gate_factory(trial)
        if self._inner_gate is not None:
            rebind = getattr(self._inner_gate, "for_trial", None)
            if callable(rebind):
                return rebind(trial)
            return self._inner_gate
        return None

    def for_trial(
        self,
        trial: Trial,
        *,
        inner_gate: Gate | None = None,
    ) -> Gate:
        """Return a trial-bound gate view sharing this gate's counters and cliff ratchet."""
        bound_inner = self._resolve_inner_gate_for_trial(trial, inner_gate)

        def _bound_gate(scorer_name: str, score: Score) -> None:
            self._evaluate(scorer_name, score, trial=trial, inner_gate=bound_inner)

        return _bound_gate

    def __call__(self, scorer_name: str, score: Score) -> None:
        self._evaluate(
            scorer_name,
            score,
            trial=self._trial,
            inner_gate=self._default_inner_gate,
        )

    @staticmethod
    def _record_trial_attrs(
        trial: Trial | None,
        *,
        reason: str,
        scorer_name: str,
        value: float,
        threshold: float | None,
    ) -> None:
        if trial is None:
            return
        trial.set_user_attr("prune_reason", reason)
        trial.set_user_attr("pruned_scorer", scorer_name)
        trial.set_user_attr("pruned_value", value)
        if threshold is not None:
            trial.set_user_attr("prune_threshold", threshold)

    def _evaluate(
        self,
        scorer_name: str,
        score: Score,
        *,
        trial: Trial | None,
        inner_gate: Gate | None,
    ) -> None:
        value = float(score.value)
        is_kl = (
            bool(self.config.kl_scorer_name)
            and scorer_name == self.config.kl_scorer_name
        )
        is_coherence = (
            bool(self.config.coherence_scorer_name)
            and scorer_name == self.config.coherence_scorer_name
        )
        is_benign_fire = (
            bool(self.config.benign_fire_scorer_name)
            and scorer_name == self.config.benign_fire_scorer_name
        )

        if not math.isfinite(value):
            if is_kl:
                reason = "nonfinite_kl"
                threshold: float | None = self.config.max_kl
            elif is_coherence:
                reason = "nonfinite_coherence"
                threshold = self.config.max_incoherence
            elif is_benign_fire:
                reason = "nonfinite_benign_fire"
                threshold = self.config.max_benign_fire_rate
            else:
                reason = "nonfinite_score"
                threshold = None
            with self._lock:
                self._total_pruned += 1
                self.pruned_by_nonfinite += 1
                self.last_prune_reason = reason
            self._record_trial_attrs(
                trial,
                reason=reason,
                scorer_name=scorer_name,
                value=value,
                threshold=threshold,
            )
            raise TrialPruned(f"Non-finite score ({value}) from {scorer_name}")

        if is_kl and value > self.config.max_kl:
            reason = "kl_exceeds_trust_region"
            with self._lock:
                self._total_pruned += 1
                self.pruned_by_kl += 1
                self.last_prune_reason = reason
            self._record_trial_attrs(
                trial,
                reason=reason,
                scorer_name=scorer_name,
                value=value,
                threshold=self.config.max_kl,
            )
            raise TrialPruned(
                f"{scorer_name}={value:.4f} exceeded max_kl={self.config.max_kl:.4f}"
            )

        if is_coherence and value > self.config.max_incoherence:
            reason = "incoherence_exceeds_trust_region"
            with self._lock:
                self._total_pruned += 1
                self.pruned_by_coherence += 1
                self._coherence_cliff_hits += 1
                ratcheted_floor = min(
                    1.0,
                    self._initial_preserve_floor
                    + self._coherence_cliff_hits * self.config.cliff_preserve_step,
                )
                self.recommended_preserve_floor = max(
                    self.recommended_preserve_floor, ratcheted_floor
                )
                new_floor = self.recommended_preserve_floor
                self.last_prune_reason = reason
            self._record_trial_attrs(
                trial,
                reason=reason,
                scorer_name=scorer_name,
                value=value,
                threshold=self.config.max_incoherence,
            )
            if trial is not None:
                trial.set_user_attr("recommended_preserve_floor", new_floor)
            if self._on_coherence_cliff is not None:
                try:
                    self._on_coherence_cliff(new_floor)
                except TrialPruned:
                    raise
                except Exception as exc:
                    err_text = f"{type(exc).__name__}: {exc}"
                    logger.warning(
                        "on_coherence_cliff callback raised %s (continuing prune)",
                        err_text,
                    )
                    with self._lock:
                        self._callback_errors.append(err_text)
            raise TrialPruned(
                f"{scorer_name}={value:.4f} exceeded "
                f"max_incoherence={self.config.max_incoherence:.4f} "
                f"(recommended_preserve_floor={new_floor:.4f})"
            )

        if is_benign_fire and value > self.config.max_benign_fire_rate:
            reason = "benign_fire_exceeds_trust_region"
            with self._lock:
                self._total_pruned += 1
                self.pruned_by_benign_fire += 1
                self.last_prune_reason = reason
            self._record_trial_attrs(
                trial,
                reason=reason,
                scorer_name=scorer_name,
                value=value,
                threshold=self.config.max_benign_fire_rate,
            )
            raise TrialPruned(
                f"{scorer_name}={value:.4f} exceeded "
                f"max_benign_fire_rate={self.config.max_benign_fire_rate:.4f}"
            )

        if inner_gate is not None:
            inner_gate(scorer_name, score)


def build_trust_region_gate(
    config: TrustRegionConfig | None = None,
    *,
    on_coherence_cliff: Callable[[float], None] | None = None,
    trial: Trial | None = None,
    initial_preserve_floor: float = 0.0,
    inner_gate: Gate | None = None,
    inner_gate_factory: Callable[[Trial], Gate | None] | None = None,
) -> TrustRegionGate:
    """Build a composable multi-tier trust-region gate with coherence-cliff ratcheting."""
    effective_config = config if config is not None else TrustRegionConfig()
    return TrustRegionGate(
        effective_config,
        on_coherence_cliff=on_coherence_cliff,
        trial=trial,
        initial_preserve_floor=initial_preserve_floor,
        inner_gate=inner_gate,
        inner_gate_factory=inner_gate_factory,
    )
