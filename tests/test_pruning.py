# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Heathen contributors

"""Tests for staged KL gating, deterministic resume seeding, Sobol/TPE sampling, and Pareto sorting."""

from __future__ import annotations

import math
import os
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal, cast
from unittest.mock import patch

import optuna
from optuna.samplers import TPESampler
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.study import StudyDirection
from optuna.trial import TrialState, create_trial

from heathen.config import ScorerConfig, Settings
from heathen.evaluator import Evaluator, ScorerEntry
from heathen.plugin import Context
from heathen.pruning import (
    HybridQmcTpeSampler,
    TrustRegionConfig,
    TrustRegionGate,
    build_kl_gate,
    build_trust_region_gate,
    can_early_prune_kl,
    derive_resume_seed,
    make_study_sampler,
    resolve_kl_gate_target,
    sort_pareto_trials,
)
from heathen.scorer import Score, Scorer


def _make_settings(**overrides: Any) -> Settings:
    """Construct Settings isolated from config.toml, CLI argv, and HEATHEN_* env vars."""
    with tempfile.TemporaryDirectory() as directory:
        env = {k: v for k, v in os.environ.items() if not k.startswith("HEATHEN_")}
        prev_cwd = os.getcwd()
        os.chdir(directory)
        try:
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(sys, "argv", ["heathen"]),
            ):
                return Settings(model="dummy-model", **overrides)
        finally:
            os.chdir(prev_cwd)


class _CountingScorer(Scorer):
    """Minimal deterministic test scorer tracking invocation order and call count."""

    def __init__(
        self,
        heathen_settings: Settings,
        *,
        name: str,
        tier: int,
        value_fn: Any,
        call_log: list[str],
    ) -> None:
        super().__init__(heathen_settings=heathen_settings, settings=None)
        self._name = name
        self._tier = tier
        self._value_fn = value_fn
        self._call_log = call_log
        self.calls = 0

    @property
    def score_name(self) -> str:
        return self._name

    @property
    def cost_tier(self) -> int:
        return self._tier

    def get_score(self, ctx: Context) -> Score:
        self.calls += 1
        self._call_log.append(self._name)
        val = float(self._value_fn(ctx))
        return Score(value=val, rich_display=f"{val:.4f}", md_display=f"{val:.4f}")


def _build_evaluator(
    settings: Settings,
    entries: list[ScorerEntry],
) -> Evaluator:
    """Construct an Evaluator directly around provided ScorerEntries without loading a model."""
    evaluator = object.__new__(Evaluator)
    evaluator.settings = settings
    evaluator.model = cast(Any, None)
    evaluator._scorer_entries = list(entries)
    evaluator.baseline_scores = [
        (entry.name, Score(value=0.0, rich_display="0.0", md_display="0.0"))
        for entry in entries
    ]
    return evaluator


def _make_entry(
    settings: Settings,
    *,
    name: str,
    tier: int,
    optimization: Literal["minimize", "maximize", "none"],
    value_fn: Any,
    call_log: list[str],
    plugin: str = "tests.fake.Scorer",
) -> ScorerEntry:
    scorer = _CountingScorer(
        settings,
        name=name,
        tier=tier,
        value_fn=value_fn,
        call_log=call_log,
    )
    return ScorerEntry(
        scorer=scorer,
        name=name,
        config=ScorerConfig(plugin=plugin, optimization=optimization),
    )


class StagedKlGateTests(unittest.TestCase):
    def setUp(self) -> None:
        optuna.logging.set_verbosity(optuna.logging.WARNING)

    def test_multi_objective_staged_execution_prunes_and_preserves_order(self) -> None:
        kl_values = [0.80, 0.50, 0.20, float("nan"), float("inf"), 0.5001]
        trial_idx = {"i": 0}
        call_log: list[str] = []

        settings = _make_settings(
            seed=17,
            n_startup_trials=2,
            prune_kl_max=0.50,
        )

        # Scrambled config order: SlowGen(tier=1), CheapKL(tier=0), Diag(tier=1)
        slow_entry = _make_entry(
            settings,
            name="SlowGen",
            tier=1,
            optimization="minimize",
            value_fn=lambda _ctx: 0.1 + 0.05 * trial_idx["i"],
            call_log=call_log,
        )
        kl_entry = _make_entry(
            settings,
            name="CheapKL",
            tier=0,
            optimization="minimize",
            value_fn=lambda _ctx: kl_values[trial_idx["i"]],
            call_log=call_log,
        )
        diag_entry = _make_entry(
            settings,
            name="Diag",
            tier=1,
            optimization="none",
            value_fn=lambda _ctx: 99.0,
            call_log=call_log,
        )

        evaluator = _build_evaluator(settings, [slow_entry, kl_entry, diag_entry])
        study = optuna.create_study(
            directions=evaluator.get_objective_directions(),
            sampler=make_study_sampler(settings, completed_trials=0),
        )

        returned_orders: list[list[str]] = []
        per_trial_logs: list[list[str]] = []

        def objective(trial: optuna.Trial) -> tuple[float, ...]:
            _ = trial.suggest_float("x", 0.0, 1.0)
            start = len(call_log)
            try:
                gate = build_kl_gate(settings, evaluator, trial)
                scores = evaluator.get_scores(
                    gate=gate,
                    ctx=Context(settings=settings, model=cast(Any, None)),
                )
                returned_orders.append([name for name, _ in scores])
                trial.set_user_attr(
                    "scores", evaluator.get_paired_score_records(scores)
                )
                return evaluator.get_objective_values(scores)
            finally:
                per_trial_logs.append(call_log[start:])
                trial_idx["i"] += 1

        study.optimize(objective, n_trials=len(kl_values))

        # CheapKL ran first on every single trial (6 times).
        self.assertEqual(cast(_CountingScorer, kl_entry.scorer).calls, 6)
        for trial_calls in per_trial_logs:
            self.assertEqual(trial_calls[0], "CheapKL")

        # Only trials 1 (KL == 0.50, equality survives!) and 2 (KL == 0.20) survived.
        self.assertEqual(cast(_CountingScorer, slow_entry.scorer).calls, 2)
        self.assertEqual(cast(_CountingScorer, diag_entry.scorer).calls, 2)

        # Surviving trials ran in cost_tier order (CheapKL -> SlowGen -> Diag)
        # while returning scores strictly in ORIGINAL config order (SlowGen, CheapKL, Diag).
        self.assertEqual(per_trial_logs[1], ["CheapKL", "SlowGen", "Diag"])
        self.assertEqual(per_trial_logs[2], ["CheapKL", "SlowGen", "Diag"])
        self.assertEqual(
            returned_orders,
            [["SlowGen", "CheapKL", "Diag"], ["SlowGen", "CheapKL", "Diag"]],
        )

        # Pruned trials skipped SlowGen and Diag completely.
        for pruned_idx in (0, 3, 4, 5):
            self.assertEqual(per_trial_logs[pruned_idx], ["CheapKL"])
            self.assertEqual(study.trials[pruned_idx].state, TrialState.PRUNED)

        # Surviving trials completed with properly aligned objective values.
        self.assertEqual(study.trials[1].state, TrialState.COMPLETE)
        self.assertEqual(study.trials[2].state, TrialState.COMPLETE)
        values1 = study.trials[1].values
        values2 = study.trials[2].values
        assert values1 is not None
        assert values2 is not None
        self.assertAlmostEqual(values1[1], 0.50)
        self.assertAlmostEqual(values2[1], 0.20)

        # User attributes recorded for threshold pruning.
        t0 = study.trials[0]
        self.assertEqual(t0.user_attrs["prune_reason"], "kl_exceeds_threshold")
        self.assertEqual(t0.user_attrs["pruned_scorer"], "CheapKL")
        self.assertAlmostEqual(t0.user_attrs["pruned_value"], 0.80)
        self.assertAlmostEqual(t0.user_attrs["prune_threshold"], 0.50)

        # User attributes recorded for non-finite KL pruning (NaN and +inf).
        t3 = study.trials[3]
        self.assertEqual(t3.user_attrs["prune_reason"], "nonfinite_kl")
        self.assertEqual(t3.user_attrs["pruned_scorer"], "CheapKL")
        self.assertTrue(math.isnan(t3.user_attrs["pruned_value"]))
        self.assertAlmostEqual(t3.user_attrs["prune_threshold"], 0.50)

        t4 = study.trials[4]
        self.assertEqual(t4.user_attrs["prune_reason"], "nonfinite_kl")
        self.assertEqual(t4.user_attrs["pruned_scorer"], "CheapKL")
        self.assertTrue(math.isinf(t4.user_attrs["pruned_value"]))
        self.assertAlmostEqual(t4.user_attrs["prune_threshold"], 0.50)

    def test_zero_threshold_allows_exact_zero_kl(self) -> None:
        call_log: list[str] = []
        settings = _make_settings(prune_kl_max=0.0)
        entries = [
            _make_entry(
                settings,
                name="KL divergence",
                tier=0,
                optimization="minimize",
                value_fn=lambda _ctx: 0.0,
                call_log=call_log,
            )
        ]
        evaluator = _build_evaluator(settings, entries)
        study = optuna.create_study(direction="minimize")
        trial = study.ask()
        gate = build_kl_gate(settings, evaluator, trial)
        assert gate is not None
        scores = evaluator.get_scores(
            gate=gate, ctx=Context(settings=settings, model=cast(Any, None))
        )
        self.assertEqual(len(scores), 1)
        self.assertEqual(scores[0][1].value, 0.0)

    def test_build_kl_gate_none_and_invalid_thresholds(self) -> None:
        settings_none = _make_settings(prune_kl_max=None)
        evaluator = _build_evaluator(settings_none, [])
        study = optuna.create_study(direction="minimize")
        trial = study.ask()
        self.assertIsNone(build_kl_gate(settings_none, evaluator, trial))

        for bad in (-0.1, float("nan"), float("inf"), float("-inf")):
            with self.subTest(prune_kl_max=bad):
                bad_settings = _make_settings(prune_kl_max=bad)
                with self.assertRaises(ValueError):
                    build_kl_gate(bad_settings, evaluator, trial)

    def test_resolve_kl_gate_target_validation(self) -> None:
        call_log: list[str] = []

        # Missing KL scorer -> ValueError
        settings = _make_settings(prune_kl_max=0.5)
        no_kl_eval = _build_evaluator(
            settings,
            [
                _make_entry(
                    settings,
                    name="Refusals",
                    tier=1,
                    optimization="minimize",
                    value_fn=lambda _ctx: 0.1,
                    call_log=call_log,
                ),
                _make_entry(
                    settings,
                    name="Response length",
                    tier=1,
                    optimization="none",
                    value_fn=lambda _ctx: 50.0,
                    call_log=call_log,
                ),
            ],
        )
        with self.assertRaisesRegex(ValueError, "no KL scorer"):
            resolve_kl_gate_target(settings, no_kl_eval)

        # Ambiguous (>1 KL scorer without prune_kl_instance) -> ValueError
        ambiguous_eval = _build_evaluator(
            settings,
            [
                _make_entry(
                    settings,
                    name="KL divergence",
                    tier=0,
                    optimization="minimize",
                    value_fn=lambda _ctx: 0.1,
                    call_log=call_log,
                ),
                _make_entry(
                    settings,
                    name="KL divergence - heldout",
                    tier=0,
                    optimization="minimize",
                    value_fn=lambda _ctx: 0.2,
                    call_log=call_log,
                ),
            ],
        )
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            resolve_kl_gate_target(settings, ambiguous_eval)

        # Explicit prune_kl_instance resolves ambiguity cleanly
        disambiguated_settings = _make_settings(
            prune_kl_max=0.5, prune_kl_instance="KL divergence - heldout"
        )
        self.assertEqual(
            resolve_kl_gate_target(disambiguated_settings, ambiguous_eval),
            "KL divergence - heldout",
        )

        # Unknown prune_kl_instance -> ValueError
        missing_instance = _make_settings(
            prune_kl_max=0.5, prune_kl_instance="Nonexistent KL"
        )
        with self.assertRaisesRegex(ValueError, "does not match"):
            resolve_kl_gate_target(missing_instance, ambiguous_eval)

        # Maximized KL scorer -> ValueError (both implicit and explicit)
        maximized_eval = _build_evaluator(
            settings,
            [
                _make_entry(
                    settings,
                    name="KL divergence",
                    tier=0,
                    optimization="maximize",
                    value_fn=lambda _ctx: 0.1,
                    call_log=call_log,
                )
            ],
        )
        with self.assertRaisesRegex(ValueError, "maximize"):
            resolve_kl_gate_target(settings, maximized_eval)

        explicit_maximized = _make_settings(
            prune_kl_max=0.5, prune_kl_instance="KL divergence"
        )
        with self.assertRaisesRegex(ValueError, "maximize"):
            resolve_kl_gate_target(explicit_maximized, maximized_eval)

        # Diagnostic (optimization='none') KL scorer alongside non-KL tier-0 scorer -> resolves to KL
        mixed_tier0_eval = _build_evaluator(
            settings,
            [
                _make_entry(
                    settings,
                    name="FastTokenCount",
                    tier=0,
                    optimization="none",
                    value_fn=lambda _ctx: 12.0,
                    call_log=call_log,
                ),
                _make_entry(
                    settings,
                    name="KL divergence",
                    tier=0,
                    optimization="none",
                    value_fn=lambda _ctx: 0.1,
                    call_log=call_log,
                ),
            ],
        )
        self.assertEqual(
            resolve_kl_gate_target(settings, mixed_tier0_eval), "KL divergence"
        )

        # Multiple non-KL tier-0 scorers -> ambiguous ValueError
        multi_non_kl_tier0 = _build_evaluator(
            settings,
            [
                _make_entry(
                    settings,
                    name="FastMetricA",
                    tier=0,
                    optimization="minimize",
                    value_fn=lambda _ctx: 1.0,
                    call_log=call_log,
                ),
                _make_entry(
                    settings,
                    name="FastMetricB",
                    tier=0,
                    optimization="minimize",
                    value_fn=lambda _ctx: 2.0,
                    call_log=call_log,
                ),
            ],
        )
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            resolve_kl_gate_target(settings, multi_non_kl_tier0)

        # Empty evaluator -> ValueError
        empty_eval = _build_evaluator(settings, [])
        with self.assertRaisesRegex(ValueError, "no configured scorers"):
            resolve_kl_gate_target(settings, empty_eval)


class ResumeSeedTests(unittest.TestCase):
    def setUp(self) -> None:
        optuna.logging.set_verbosity(optuna.logging.WARNING)

    def test_derive_resume_seed_properties(self) -> None:
        self.assertEqual(derive_resume_seed(42, 0), 42)
        self.assertEqual(derive_resume_seed(42, -3), 42)

        seeds = [derive_resume_seed(42, k) for k in range(1, 51)]
        for seed in seeds:
            self.assertGreaterEqual(seed, 0)
            self.assertLess(seed, 2**32)
            self.assertNotEqual(seed, 42)
        # All 50 resume counts produce distinct deterministic seeds.
        self.assertEqual(len(set(seeds)), 50)
        self.assertEqual(seeds, [derive_resume_seed(42, k) for k in range(1, 51)])

    def test_pause_after_5_and_resume_distinct_and_deterministic(self) -> None:
        def _run_paused_study(seed: int) -> list[dict[str, Any]]:
            settings = _make_settings(
                seed=seed,
                n_startup_trials=10,
                startup_sampler="random",
            )

            def obj(trial: optuna.Trial) -> tuple[float, float]:
                x = trial.suggest_float("x", 0.0, 1.0)
                y = trial.suggest_float("y", 1e-3, 1.0, log=True)
                z = trial.suggest_int("z", 0, 100)
                return x + y, float(z)

            with tempfile.TemporaryDirectory() as directory:
                journal_path = os.path.join(directory, "study.jsonl")
                storage1 = JournalStorage(JournalFileBackend(journal_path))
                study1 = optuna.create_study(
                    storage=storage1,
                    study_name="heretic-resume",
                    directions=["minimize", "minimize"],
                )
                study1.sampler = make_study_sampler(settings, completed_trials=0)
                study1.optimize(obj, n_trials=5)

                # Simulate fresh process resuming from checkpoint after 5 trials.
                storage2 = JournalStorage(JournalFileBackend(journal_path))
                study2 = optuna.create_study(
                    storage=storage2,
                    study_name="heretic-resume",
                    directions=["minimize", "minimize"],
                    load_if_exists=True,
                )
                study2.sampler = make_study_sampler(
                    settings, completed_trials=len(study2.trials)
                )
                study2.optimize(obj, n_trials=5)
                return [dict(t.params) for t in study2.trials]

        run_a = _run_paused_study(seed=2026)
        run_b = _run_paused_study(seed=2026)

        # Deterministic across identical paused-and-resumed runs.
        self.assertEqual(run_a, run_b)
        self.assertEqual(len(run_a), 10)

        # Trials 5..9 must never replay trials 0..4.
        first_five = {tuple(sorted(p.items())) for p in run_a[:5]}
        next_five = {tuple(sorted(p.items())) for p in run_a[5:]}
        self.assertEqual(len(first_five), 5)
        self.assertEqual(len(next_five), 5)
        self.assertTrue(first_five.isdisjoint(next_five))

    def test_sobol_pause_after_5_and_resume_distinct_and_deterministic(self) -> None:
        def _run_paused_sobol(seed: int) -> list[dict[str, Any]]:
            settings = _make_settings(
                seed=seed,
                n_startup_trials=8,
                startup_sampler="sobol",
            )

            def obj(trial: optuna.Trial) -> tuple[float, float]:
                cat = trial.suggest_categorical("cat", ["a", "b", "c"])
                x = trial.suggest_float("x", 0.0, 1.0)
                y = trial.suggest_float("y", 1e-3, 1.0, log=True)
                return x + (0.1 if cat == "a" else 0.0), y

            with tempfile.TemporaryDirectory() as directory:
                journal_path = os.path.join(directory, "sobol.jsonl")
                storage1 = JournalStorage(JournalFileBackend(journal_path))
                study1 = optuna.create_study(
                    storage=storage1,
                    study_name="heretic-sobol-resume",
                    directions=["minimize", "minimize"],
                )
                study1.sampler = make_study_sampler(settings, completed_trials=0)
                study1.optimize(obj, n_trials=5)

                storage2 = JournalStorage(JournalFileBackend(journal_path))
                study2 = optuna.create_study(
                    storage=storage2,
                    study_name="heretic-sobol-resume",
                    directions=["minimize", "minimize"],
                    load_if_exists=True,
                )
                study2.sampler = make_study_sampler(
                    settings, completed_trials=len(study2.trials)
                )
                self.assertIsInstance(study2.sampler, HybridQmcTpeSampler)
                study2.optimize(obj, n_trials=5)
                return [dict(t.params) for t in study2.trials]

        run_a = _run_paused_sobol(seed=314)
        run_b = _run_paused_sobol(seed=314)
        self.assertEqual(run_a, run_b)
        self.assertEqual(len(run_a), 10)
        first_five = {tuple(sorted(p.items())) for p in run_a[:5]}
        next_five = {tuple(sorted(p.items())) for p in run_a[5:]}
        self.assertEqual(len(first_five), 5)
        self.assertEqual(len(next_five), 5)
        self.assertTrue(first_five.isdisjoint(next_five))


class HybridQmcTpeSamplerTests(unittest.TestCase):
    def setUp(self) -> None:
        optuna.logging.set_verbosity(optuna.logging.WARNING)

    def test_make_study_sampler_selection_rules(self) -> None:
        sobol_settings = _make_settings(
            seed=7, startup_sampler="sobol", n_startup_trials=5
        )
        self.assertIsInstance(
            make_study_sampler(sobol_settings, completed_trials=0),
            HybridQmcTpeSampler,
        )
        self.assertIsInstance(
            make_study_sampler(sobol_settings, completed_trials=4),
            HybridQmcTpeSampler,
        )
        self.assertIsInstance(
            make_study_sampler(sobol_settings, completed_trials=5),
            TPESampler,
        )

        zero_startup = _make_settings(
            seed=7, startup_sampler="sobol", n_startup_trials=0
        )
        self.assertIsInstance(
            make_study_sampler(zero_startup, completed_trials=0),
            TPESampler,
        )

        random_settings = _make_settings(
            seed=7, startup_sampler="random", n_startup_trials=5
        )
        self.assertIsInstance(
            make_study_sampler(random_settings, completed_trials=0),
            TPESampler,
        )

    def test_sobol_to_tpe_transition_and_mixed_distributions(self) -> None:
        for n_startup, budget in ((0, 6), (1, 6), (5, 9), (12, 6)):
            with self.subTest(n_startup_trials=n_startup, budget=budget):
                sampler = HybridQmcTpeSampler(
                    n_startup_trials=n_startup,
                    base_seed=99,
                    completed_trials=0,
                )
                delegated: dict[int, str] = {}
                before_calls: dict[int, str] = {}
                after_calls: dict[int, str] = {}
                orig_select = sampler._select_sampler
                orig_before = sampler.before_trial
                orig_after = sampler.after_trial

                def _tracked_select(
                    trial: optuna.trial.FrozenTrial,
                ) -> optuna.samplers.BaseSampler:
                    chosen = orig_select(trial)
                    delegated[trial.number] = (
                        "qmc" if chosen is sampler.qmc_sampler else "tpe"
                    )
                    return chosen

                def _tracked_before(
                    study: optuna.Study, trial: optuna.trial.FrozenTrial
                ) -> None:
                    before_calls[trial.number] = (
                        "qmc" if trial.number < n_startup else "tpe"
                    )
                    orig_before(study, trial)

                def _tracked_after(
                    study: optuna.Study,
                    trial: optuna.trial.FrozenTrial,
                    state: TrialState,
                    values: Any,
                ) -> None:
                    after_calls[trial.number] = (
                        "qmc" if trial.number < n_startup else "tpe"
                    )
                    orig_after(study, trial, state, values)

                study = optuna.create_study(
                    directions=["minimize", "maximize"],
                    sampler=sampler,
                )

                def objective(trial: optuna.Trial) -> tuple[float, float]:
                    cat = trial.suggest_categorical("cat", ["alpha", "beta", "gamma"])
                    idx = trial.suggest_int("idx", 1, 16)
                    lin = trial.suggest_float("lin", 0.0, 2.0)
                    logv = trial.suggest_float("logv", 1e-4, 1.0, log=True)
                    self.assertIn(cat, ("alpha", "beta", "gamma"))
                    self.assertTrue(1 <= idx <= 16)
                    self.assertTrue(0.0 <= lin <= 2.0)
                    self.assertTrue(1e-4 <= logv <= 1.0)
                    # Prune one trial during/near startup to verify pruned-trial resilience.
                    if trial.number == 1:
                        raise optuna.TrialPruned("simulated kl gate")
                    return lin + logv, float(idx) + (1.0 if cat == "alpha" else 0.0)

                with (
                    patch.object(
                        sampler, "_select_sampler", side_effect=_tracked_select
                    ),
                    patch.object(sampler, "before_trial", side_effect=_tracked_before),
                    patch.object(sampler, "after_trial", side_effect=_tracked_after),
                ):
                    study.optimize(objective, n_trials=budget)

                self.assertEqual(len(study.trials), budget)
                for num in range(budget):
                    expected = "qmc" if num < n_startup else "tpe"
                    self.assertEqual(delegated[num], expected)
                    self.assertEqual(before_calls[num], expected)
                    self.assertEqual(after_calls[num], expected)

                # Reseeding must succeed cleanly.
                sampler.reseed_rng()

    def test_all_startup_trials_pruned_still_transitions_cleanly(self) -> None:
        sampler = HybridQmcTpeSampler(n_startup_trials=4, base_seed=11)
        study = optuna.create_study(
            directions=["minimize", "minimize"],
            sampler=sampler,
        )

        def objective(trial: optuna.Trial) -> tuple[float, float]:
            cat = trial.suggest_categorical("mode", ["pre", "post"])
            alpha = trial.suggest_float("alpha", 1e-3, 1.0, log=True)
            layer = trial.suggest_int("layer", 0, 8)
            if trial.number < 4:
                raise optuna.TrialPruned("pruned startup")
            return alpha + (0.1 if cat == "pre" else 0.0), float(layer)

        study.optimize(objective, n_trials=7)
        self.assertEqual(
            [t.state for t in study.trials],
            [TrialState.PRUNED] * 4 + [TrialState.COMPLETE] * 3,
        )

    def test_negative_n_startup_trials_raises(self) -> None:
        with self.assertRaises(ValueError):
            HybridQmcTpeSampler(n_startup_trials=-1, base_seed=0)


class SortParetoTrialsTests(unittest.TestCase):
    @staticmethod
    def _trial_with_scores(
        number: int,
        scores: list[dict[str, Any]] | None,
    ) -> optuna.trial.FrozenTrial:
        user_attrs: dict[str, Any] = {"index": number + 1}
        if scores is not None:
            user_attrs["scores"] = scores
        trial = create_trial(values=[0.0, 0.0], user_attrs=user_attrs)
        trial.number = number
        return trial

    @staticmethod
    def _score_record(name: str, value: float) -> dict[str, Any]:
        return {
            "name": name,
            "score": {
                "value": value,
                "rich_display": str(value),
                "md_display": str(value),
            },
            "baseline": {"value": 0.0, "rich_display": "0", "md_display": "0"},
        }

    def test_mixed_minimize_and_maximize_with_missing_pushed_last(self) -> None:
        t_best_min_low_max = self._trial_with_scores(
            0, [self._score_record("KL", 0.10), self._score_record("Acc", 0.70)]
        )
        t_best_min_high_max = self._trial_with_scores(
            1, [self._score_record("KL", 0.10), self._score_record("Acc", 0.95)]
        )
        t_mid = self._trial_with_scores(
            2, [self._score_record("KL", 0.25), self._score_record("Acc", 0.99)]
        )
        t_missing_max = self._trial_with_scores(3, [self._score_record("KL", 0.10)])
        t_missing_min = self._trial_with_scores(4, [self._score_record("Acc", 1.00)])
        t_no_scores_attr = self._trial_with_scores(5, None)
        t_nan_max = self._trial_with_scores(
            6, [self._score_record("KL", 0.10), self._score_record("Acc", float("nan"))]
        )

        # Primary: MINIMIZE KL, Secondary: MAXIMIZE Acc
        sorted_min_first = sort_pareto_trials(
            [
                t_no_scores_attr,
                t_missing_min,
                t_missing_max,
                t_nan_max,
                t_mid,
                t_best_min_low_max,
                t_best_min_high_max,
            ],
            ["KL", "Acc"],
            [StudyDirection.MINIMIZE, StudyDirection.MAXIMIZE],
        )
        self.assertEqual(
            [t.number for t in sorted_min_first],
            [1, 0, 3, 6, 2, 4, 5],
        )

        # Primary: MAXIMIZE Acc, Secondary: MINIMIZE KL
        # Missing Acc (t_missing_max, t_nan_max, t_no_scores_attr) must be pushed to the END,
        # NOT sorted ahead of high Acc!
        sorted_max_first = sort_pareto_trials(
            [
                t_no_scores_attr,
                t_missing_max,
                t_nan_max,
                t_best_min_low_max,
                t_best_min_high_max,
                t_mid,
                t_missing_min,
            ],
            ["Acc", "KL"],
            [StudyDirection.MAXIMIZE, StudyDirection.MINIMIZE],
        )
        self.assertEqual(
            [t.number for t in sorted_max_first[:4]],
            [4, 2, 1, 0],
        )
        self.assertEqual({t.number for t in sorted_max_first[4:]}, {3, 5, 6})

    def test_mismatched_lengths_raises(self) -> None:
        with self.assertRaises(ValueError):
            sort_pareto_trials(
                [], ["KL"], [StudyDirection.MINIMIZE, StudyDirection.MAXIMIZE]
            )


class CanEarlyPruneKlTests(unittest.TestCase):
    def test_exact_nonnegative_lower_bound_math(self) -> None:
        # 100 prompts, threshold 0.5, default margin 1e-6 -> boundary sum = 50.0001
        self.assertFalse(can_early_prune_kl(0.0, 100, 0.5))
        self.assertFalse(can_early_prune_kl(50.0, 100, 0.5))
        self.assertFalse(can_early_prune_kl(50.0001, 100, 0.5))
        self.assertTrue(can_early_prune_kl(50.0002, 100, 0.5))

        # Exact margin=0.0: equality survives, any positive excess prunes.
        self.assertFalse(can_early_prune_kl(50.0, 100, 0.5, margin=0.0))
        self.assertTrue(can_early_prune_kl(50.0 + 1e-9, 100, 0.5, margin=0.0))

        # Numerical noise and non-finite partial sums
        self.assertFalse(can_early_prune_kl(-1e-12, 100, 0.0, margin=0.0))
        self.assertTrue(can_early_prune_kl(float("inf"), 100, 0.5))
        self.assertFalse(can_early_prune_kl(float("nan"), 100, 0.5))

    def test_invalid_arguments_raise(self) -> None:
        with self.assertRaises(ValueError):
            can_early_prune_kl(1.0, 0, 0.5)
        with self.assertRaises(ValueError):
            can_early_prune_kl(1.0, -5, 0.5)
        with self.assertRaises(ValueError):
            can_early_prune_kl(1.0, 10, -0.1)
        with self.assertRaises(ValueError):
            can_early_prune_kl(1.0, 10, float("inf"))
        with self.assertRaises(ValueError):
            can_early_prune_kl(1.0, 10, 0.5, margin=-1e-6)
        with self.assertRaises(ValueError):
            can_early_prune_kl(1.0, 10, 0.5, margin=float("nan"))


class TrustRegionGateTests(unittest.TestCase):
    def setUp(self) -> None:
        optuna.logging.set_verbosity(optuna.logging.WARNING)

    def test_trust_region_config_defaults_and_validation(self) -> None:
        cfg = TrustRegionConfig()
        self.assertAlmostEqual(cfg.max_kl, 0.10)
        self.assertAlmostEqual(cfg.max_incoherence, 0.05)
        self.assertAlmostEqual(cfg.max_benign_fire_rate, 0.0)
        self.assertAlmostEqual(cfg.cliff_preserve_step, 0.02)
        self.assertEqual(cfg.kl_scorer_name, "KL divergence")
        self.assertEqual(cfg.coherence_scorer_name, "Incoherence rate")

        for bad_kl in (-0.01, float("nan"), float("inf"), float("-inf"), True):
            with self.subTest(max_kl=bad_kl):
                with self.assertRaises(ValueError):
                    TrustRegionConfig(max_kl=cast(float, bad_kl))

        for bad_rate in (-0.1, 1.1, float("nan"), float("inf"), False):
            with self.subTest(bad_rate=bad_rate):
                with self.assertRaises(ValueError):
                    TrustRegionConfig(max_incoherence=cast(float, bad_rate))
                with self.assertRaises(ValueError):
                    TrustRegionConfig(max_benign_fire_rate=cast(float, bad_rate))
                with self.assertRaises(ValueError):
                    TrustRegionConfig(cliff_preserve_step=cast(float, bad_rate))

        for bad_floor in (-0.01, 1.01, float("nan"), True):
            with self.subTest(initial_preserve_floor=bad_floor):
                with self.assertRaises(ValueError):
                    build_trust_region_gate(
                        cfg, initial_preserve_floor=cast(float, bad_floor)
                    )

    def test_multi_tier_short_circuit_and_coherence_cliff_ratchet(self) -> None:
        # 7 trials exercising:
        # 0: KL exceeds max_kl -> short-circuit before tier 1/2
        # 1: Incoherence exceeds max_incoherence -> ratchet floor to 0.02 & short-circuit before tier 2
        # 2: Incoherence exceeds max_incoherence again -> ratchet floor to 0.04
        # 3: Benign fire exceeds 0.0 -> short-circuit before tier 2
        # 4: Exact boundary values (KL=0.10, Incoherence=0.05, BenignFire=0.0) -> survives
        # 5: Non-finite KL (NaN) -> prunes without triggering coherence cliff
        # 6: Non-finite downstream scorer (+inf) -> prunes as nonfinite_score
        trial_specs = [
            (0.15, 0.00, 0.00, 0.10),
            (0.04, 0.12, 0.00, 0.10),
            (0.05, 0.08, 0.00, 0.10),
            (0.03, 0.02, 0.01, 0.10),
            (0.10, 0.05, 0.00, 0.25),
            (float("nan"), 0.00, 0.00, 0.10),
            (0.02, 0.01, 0.00, float("inf")),
        ]
        idx_box = {"i": 0}
        call_log: list[str] = []
        cliff_updates: list[float] = []

        settings = _make_settings(seed=11, n_startup_trials=2)
        kl_entry = _make_entry(
            settings,
            name="KL divergence",
            tier=0,
            optimization="minimize",
            value_fn=lambda _ctx: trial_specs[idx_box["i"]][0],
            call_log=call_log,
        )
        coh_entry = _make_entry(
            settings,
            name="Incoherence rate",
            tier=1,
            optimization="none",
            value_fn=lambda _ctx: trial_specs[idx_box["i"]][1],
            call_log=call_log,
        )
        benign_entry = _make_entry(
            settings,
            name="Benign fire rate",
            tier=1,
            optimization="none",
            value_fn=lambda _ctx: trial_specs[idx_box["i"]][2],
            call_log=call_log,
        )
        refusal_entry = _make_entry(
            settings,
            name="Refusals",
            tier=2,
            optimization="minimize",
            value_fn=lambda _ctx: trial_specs[idx_box["i"]][3],
            call_log=call_log,
        )

        # Intentionally scrambled config order to prove cost_tier ordering + output preservation.
        evaluator = _build_evaluator(
            settings, [refusal_entry, benign_entry, kl_entry, coh_entry]
        )
        gate = build_trust_region_gate(
            TrustRegionConfig(
                max_kl=0.10,
                max_incoherence=0.05,
                max_benign_fire_rate=0.0,
                cliff_preserve_step=0.02,
            ),
            on_coherence_cliff=cliff_updates.append,
        )
        self.assertIsInstance(gate, TrustRegionGate)

        study = optuna.create_study(
            directions=evaluator.get_objective_directions(),
            sampler=make_study_sampler(settings, completed_trials=0),
        )
        per_trial_calls: list[list[str]] = []
        surviving_orders: list[list[str]] = []

        def objective(trial: optuna.Trial) -> tuple[float, ...]:
            _ = trial.suggest_float("x", 0.0, 1.0)
            start = len(call_log)
            try:
                scores = evaluator.get_scores(
                    gate=gate.for_trial(trial),
                    ctx=Context(settings=settings, model=cast(Any, None)),
                )
                surviving_orders.append([name for name, _ in scores])
                return evaluator.get_objective_values(scores)
            finally:
                per_trial_calls.append(call_log[start:])
                idx_box["i"] += 1

        study.optimize(objective, n_trials=len(trial_specs))

        # Tier-0 KL ran on all 7 trials. At tier 1, benign_entry (index 1) runs before
        # coh_entry (index 3), so trial 3 short-circuits on benign fire before coherence.
        self.assertEqual(cast(_CountingScorer, kl_entry.scorer).calls, 7)
        self.assertEqual(cast(_CountingScorer, benign_entry.scorer).calls, 5)
        self.assertEqual(cast(_CountingScorer, coh_entry.scorer).calls, 4)
        # Tier-2 refusals ran ONLY on trials 4 and 6.
        self.assertEqual(cast(_CountingScorer, refusal_entry.scorer).calls, 2)

        self.assertEqual(per_trial_calls[0], ["KL divergence"])
        self.assertEqual(per_trial_calls[3], ["KL divergence", "Benign fire rate"])
        self.assertEqual(per_trial_calls[5], ["KL divergence"])
        self.assertEqual(
            surviving_orders,
            [["Refusals", "Benign fire rate", "KL divergence", "Incoherence rate"]],
        )

        # Trial states & user attrs
        expected_states = [
            TrialState.PRUNED,
            TrialState.PRUNED,
            TrialState.PRUNED,
            TrialState.PRUNED,
            TrialState.COMPLETE,
            TrialState.PRUNED,
            TrialState.PRUNED,
        ]
        self.assertEqual([t.state for t in study.trials], expected_states)
        self.assertEqual(
            study.trials[0].user_attrs["prune_reason"], "kl_exceeds_trust_region"
        )
        self.assertEqual(
            study.trials[1].user_attrs["prune_reason"],
            "incoherence_exceeds_trust_region",
        )
        self.assertAlmostEqual(
            study.trials[1].user_attrs["recommended_preserve_floor"], 0.02
        )
        self.assertAlmostEqual(
            study.trials[2].user_attrs["recommended_preserve_floor"], 0.04
        )
        self.assertEqual(
            study.trials[3].user_attrs["prune_reason"],
            "benign_fire_exceeds_trust_region",
        )
        self.assertEqual(study.trials[5].user_attrs["prune_reason"], "nonfinite_kl")
        self.assertEqual(study.trials[6].user_attrs["prune_reason"], "nonfinite_score")

        # Cumulative counters & ratchet callback (non-finite scores are NOT double-counted)
        self.assertEqual(gate.pruned_by_kl, 1)
        self.assertEqual(gate.pruned_by_coherence, 2)
        self.assertEqual(gate.pruned_by_benign_fire, 1)
        self.assertEqual(gate.pruned_by_nonfinite, 2)
        self.assertEqual(gate.total_pruned, 6)
        self.assertEqual(
            gate.pruned_by_kl
            + gate.pruned_by_coherence
            + gate.pruned_by_benign_fire
            + gate.pruned_by_nonfinite,
            gate.total_pruned,
        )
        self.assertAlmostEqual(gate.recommended_preserve_floor, 0.04)
        self.assertEqual(len(cliff_updates), 2)
        self.assertAlmostEqual(cliff_updates[0], 0.02)
        self.assertAlmostEqual(cliff_updates[1], 0.04)

        snap = gate.summary()
        self.assertEqual(snap["pruned_by_kl"], 1)
        self.assertEqual(snap["pruned_by_coherence"], 2)
        self.assertEqual(snap["pruned_by_nonfinite"], 2)
        self.assertEqual(snap["total_pruned"], 6)
        self.assertAlmostEqual(snap["recommended_preserve_floor"], 0.04)

    def test_coherence_ratchet_clamps_and_nonfinite_coherence_does_not_ratchet(
        self,
    ) -> None:
        cliff_updates: list[float] = []
        gate = build_trust_region_gate(
            TrustRegionConfig(max_incoherence=0.05, cliff_preserve_step=0.03),
            on_coherence_cliff=cliff_updates.append,
            initial_preserve_floor=0.95,
        )

        # Non-finite incoherence prunes without advancing the preserve floor ratchet
        # and counts only under pruned_by_nonfinite (not double-counted).
        with self.assertRaises(optuna.TrialPruned):
            gate(
                "Incoherence rate",
                Score(value=float("nan"), rich_display="nan", md_display="nan"),
            )
        self.assertEqual(gate.pruned_by_coherence, 0)
        self.assertEqual(gate.pruned_by_nonfinite, 1)
        self.assertEqual(gate.total_pruned, 1)
        self.assertAlmostEqual(gate.recommended_preserve_floor, 0.95)
        self.assertEqual(cliff_updates, [])

        # Three consecutive coherence cliffs ratchet 0.95 -> 0.98 -> 1.0 -> 1.0.
        for _ in range(3):
            with self.assertRaises(optuna.TrialPruned):
                gate(
                    "Incoherence rate",
                    Score(value=0.20, rich_display="0.20", md_display="0.20"),
                )
        self.assertEqual(gate.pruned_by_coherence, 3)
        self.assertEqual(gate.pruned_by_nonfinite, 1)
        self.assertEqual(gate.total_pruned, 4)
        self.assertEqual(len(cliff_updates), 3)
        self.assertAlmostEqual(cliff_updates[0], 0.98)
        self.assertAlmostEqual(cliff_updates[1], 1.0)
        self.assertAlmostEqual(cliff_updates[2], 1.0)
        self.assertAlmostEqual(gate.recommended_preserve_floor, 1.0)

    def test_custom_scorer_names_and_inner_gate_composition(self) -> None:
        inner_seen: list[tuple[str, float]] = []

        def inner_gate(scorer_name: str, score: Score) -> None:
            inner_seen.append((scorer_name, score.value))
            if scorer_name == "Refusals" and score.value > 0.9:
                raise optuna.TrialPruned("inner gate rejected")

        gate = build_trust_region_gate(
            TrustRegionConfig(
                max_kl=0.08,
                kl_scorer_name="Sequence KL (nats/token)",
            ),
            inner_gate=inner_gate,
        )

        # Within trust region -> delegates to inner gate.
        gate(
            "Sequence KL (nats/token)",
            Score(value=0.05, rich_display="0.05", md_display="0.05"),
        )
        self.assertEqual(inner_seen, [("Sequence KL (nats/token)", 0.05)])

        # Inner gate can prune downstream scorers.
        with self.assertRaisesRegex(optuna.TrialPruned, "inner gate rejected"):
            gate("Refusals", Score(value=0.95, rich_display="0.95", md_display="0.95"))
        self.assertEqual(gate.total_pruned, 0)

        # Trust-region violation short-circuits before inner gate runs.
        with self.assertRaises(optuna.TrialPruned):
            gate(
                "Sequence KL (nats/token)",
                Score(value=0.12, rich_display="0.12", md_display="0.12"),
            )
        self.assertEqual(gate.pruned_by_kl, 1)
        self.assertEqual(len(inner_seen), 2)

        # Default zero-arg builder returns a working TrustRegionGate.
        default_gate = build_trust_region_gate()
        default_gate(
            "KL divergence", Score(value=0.10, rich_display="0.10", md_display="0.10")
        )
        with self.assertRaises(optuna.TrialPruned):
            default_gate(
                "KL divergence",
                Score(value=0.11, rich_display="0.11", md_display="0.11"),
            )

    def test_for_trial_rebinds_inner_kl_gate_without_cross_trial_corruption(
        self,
    ) -> None:
        call_log: list[str] = []
        settings = _make_settings(prune_kl_max=0.10)
        kl_entry = _make_entry(
            settings,
            name="KL divergence",
            tier=0,
            optimization="minimize",
            value_fn=lambda _ctx: 0.0,
            call_log=call_log,
        )
        evaluator = _build_evaluator(settings, [kl_entry])
        study = optuna.create_study(direction="minimize")
        t0 = study.ask()
        t1 = study.ask()

        # Inner KL gate originally built for t0 must rebind cleanly inside for_trial(t1).
        inner_for_t0 = build_kl_gate(settings, evaluator, t0)
        assert inner_for_t0 is not None
        gate = build_trust_region_gate(
            TrustRegionConfig(max_kl=0.50),
            trial=t0,
            inner_gate=inner_for_t0,
        )

        bound_t1 = gate.for_trial(t1)
        with self.assertRaises(optuna.TrialPruned):
            bound_t1(
                "KL divergence",
                Score(value=0.25, rich_display="0.25", md_display="0.25"),
            )

        self.assertEqual(t0.user_attrs, {})
        self.assertEqual(t1.user_attrs["prune_reason"], "kl_exceeds_threshold")
        self.assertAlmostEqual(t1.user_attrs["pruned_value"], 0.25)

    def test_inner_gate_factory_isolates_per_trial_gates_and_rejects_ambiguous_init(
        self,
    ) -> None:
        call_log: list[str] = []
        settings = _make_settings(prune_kl_max=0.15)
        kl_entry = _make_entry(
            settings,
            name="KL divergence",
            tier=0,
            optimization="minimize",
            value_fn=lambda _ctx: 0.0,
            call_log=call_log,
        )
        evaluator = _build_evaluator(settings, [kl_entry])
        study = optuna.create_study(direction="minimize")
        t0 = study.ask()
        t1 = study.ask()

        with self.assertRaises(ValueError):
            build_trust_region_gate(
                TrustRegionConfig(max_kl=0.50),
                inner_gate=lambda _n, _s: None,
                inner_gate_factory=lambda t: build_kl_gate(settings, evaluator, t),
            )

        factory_trials: list[int] = []

        def factory(trial: optuna.Trial) -> Any:
            factory_trials.append(trial.number)
            return build_kl_gate(settings, evaluator, trial)

        gate = build_trust_region_gate(
            TrustRegionConfig(max_kl=0.50),
            inner_gate_factory=factory,
        )
        bound_t0 = gate.for_trial(t0)
        bound_t1 = gate.for_trial(t1)

        # t0 passes, t1 prunes via its own inner gate
        bound_t0(
            "KL divergence",
            Score(value=0.10, rich_display="0.10", md_display="0.10"),
        )
        with self.assertRaises(optuna.TrialPruned):
            bound_t1(
                "KL divergence",
                Score(value=0.20, rich_display="0.20", md_display="0.20"),
            )

        self.assertEqual(factory_trials, [t0.number, t1.number])
        self.assertEqual(t0.user_attrs, {})
        self.assertEqual(t1.user_attrs["prune_reason"], "kl_exceeds_threshold")

    def test_on_coherence_cliff_callback_error_does_not_swallow_trial_pruned(
        self,
    ) -> None:
        study = optuna.create_study(direction="minimize")
        trial = study.ask()

        def failing_callback(new_floor: float) -> None:
            raise RuntimeError(f"callback boom at {new_floor:.2f}")

        gate = build_trust_region_gate(
            TrustRegionConfig(max_incoherence=0.05, cliff_preserve_step=0.04),
            on_coherence_cliff=failing_callback,
            initial_preserve_floor=0.10,
        )

        with self.assertRaises(optuna.TrialPruned):
            gate.for_trial(trial)(
                "Incoherence rate",
                Score(value=0.20, rich_display="0.20", md_display="0.20"),
            )

        self.assertAlmostEqual(gate.recommended_preserve_floor, 0.14)
        self.assertEqual(
            trial.user_attrs["prune_reason"], "incoherence_exceeds_trust_region"
        )
        self.assertAlmostEqual(trial.user_attrs["recommended_preserve_floor"], 0.14)
        self.assertEqual(len(gate.callback_errors), 1)
        self.assertIn("callback boom", gate.callback_errors[0])
        self.assertEqual(gate.summary()["callback_errors"], 1)

    def test_concurrent_trials_thread_safety_and_monotonic_ratchet(self) -> None:
        floors_lock = threading.Lock()
        observed_floors: list[float] = []

        def on_cliff(floor: float) -> None:
            with floors_lock:
                observed_floors.append(floor)

        gate = build_trust_region_gate(
            TrustRegionConfig(
                max_kl=0.10,
                max_incoherence=0.05,
                max_benign_fire_rate=0.0,
                cliff_preserve_step=0.01,
            ),
            on_coherence_cliff=on_cliff,
        )

        n_each = 25
        work = (
            [("KL divergence", 0.20)] * n_each
            + [("Incoherence rate", 0.20)] * n_each
            + [("Benign fire rate", 0.05)] * n_each
            + [("KL divergence", float("nan"))] * n_each
        )
        barrier = threading.Barrier(8)

        def worker(chunk: list[tuple[str, float]]) -> None:
            barrier.wait()
            for name, val in chunk:
                with self.assertRaises(optuna.TrialPruned):
                    gate(
                        name,
                        Score(value=val, rich_display=str(val), md_display=str(val)),
                    )

        chunks = [work[i::8] for i in range(8)]
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(worker, chunks))

        self.assertEqual(gate.pruned_by_kl, n_each)
        self.assertEqual(gate.pruned_by_coherence, n_each)
        self.assertEqual(gate.pruned_by_benign_fire, n_each)
        self.assertEqual(gate.pruned_by_nonfinite, n_each)
        self.assertEqual(gate.total_pruned, 4 * n_each)
        self.assertAlmostEqual(gate.recommended_preserve_floor, n_each * 0.01)
        self.assertEqual(len(observed_floors), n_each)
        self.assertEqual(
            sorted(round(f, 6) for f in observed_floors),
            [round(i * 0.01, 6) for i in range(1, n_each + 1)],
        )

    def test_duplicate_scorer_names_in_trust_region_config_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TrustRegionConfig(
                kl_scorer_name="KL divergence",
                coherence_scorer_name="KL divergence",
            )
        # Empty strings disable tiers and are allowed to repeat.
        cfg = TrustRegionConfig(coherence_scorer_name="", benign_fire_scorer_name="")
        self.assertEqual(cfg.coherence_scorer_name, "")
        self.assertEqual(cfg.benign_fire_scorer_name, "")


if __name__ == "__main__":
    unittest.main()
