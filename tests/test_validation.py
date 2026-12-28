# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Heathen contributors

from __future__ import annotations

import math
import unittest
from typing import cast

import numpy as np

from heathen.contracts import ConfidenceInterval, FinalistAudit
from heathen.utils import Prompt
from heathen.validation import (
    DisjointFilterReport,
    FinalistCandidate,
    HoldoutValidator,
    check_prompt_disjointness,
    filter_disjoint_prompts,
    one_sided_zero_event_upper_bound,
    paired_bootstrap_ci,
    paired_delta_ci,
    paired_group_bootstrap_ci,
)


class BootstrapAndDeltaCITests(unittest.TestCase):
    def test_paired_bootstrap_ci_deterministic_and_bounded(self) -> None:
        values = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.3, 0.5]
        ci_a = paired_bootstrap_ci(values, n_resamples=1000, alpha=0.05, seed=42)
        ci_b = paired_bootstrap_ci(values, n_resamples=1000, alpha=0.05, seed=42)

        self.assertIsInstance(ci_a, ConfidenceInterval)
        self.assertEqual(ci_a, ci_b)
        self.assertEqual(ci_a.n_samples, len(values))
        self.assertAlmostEqual(ci_a.mean, sum(values) / len(values), places=12)
        self.assertLessEqual(ci_a.low, ci_a.mean)
        self.assertLessEqual(ci_a.mean, ci_a.high)
        self.assertGreater(ci_a.high, ci_a.low)

    def test_paired_bootstrap_ci_small_and_constant_samples(self) -> None:
        single = paired_bootstrap_ci([0.37], n_resamples=500, seed=7)
        self.assertEqual(
            single,
            ConfidenceInterval(mean=0.37, low=0.37, high=0.37, n_samples=1),
        )

        constant = paired_bootstrap_ci([0.3, 0.3, 0.3, 0.3], n_resamples=500, seed=7)
        self.assertEqual(
            constant,
            ConfidenceInterval(mean=0.3, low=0.3, high=0.3, n_samples=4),
        )

        pair = paired_bootstrap_ci([0.0, 1.0], n_resamples=500, seed=0)
        self.assertAlmostEqual(pair.mean, 0.5, places=12)
        self.assertGreaterEqual(pair.low, 0.0)
        self.assertLessEqual(pair.high, 1.0)
        self.assertEqual(pair.n_samples, 2)

    def test_paired_bootstrap_ci_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            paired_bootstrap_ci([])
        with self.assertRaises(ValueError):
            paired_bootstrap_ci([0.1, math.nan])
        with self.assertRaises(ValueError):
            paired_bootstrap_ci([0.1, math.inf])
        with self.assertRaises(ValueError):
            paired_bootstrap_ci([0.1, 0.2], n_resamples=0)
        with self.assertRaises(ValueError):
            paired_bootstrap_ci([0.1, 0.2], alpha=1.0)
        with self.assertRaises(ValueError):
            paired_bootstrap_ci([0.1, 0.2], alpha=0.0)

    def test_paired_delta_ci_captures_paired_improvement(self) -> None:
        baseline = [0.1, 0.9, 0.4, 0.8, 0.6, 0.5, 0.7, 0.3]
        candidate = [b - 0.15 for b in baseline]

        delta_ci = paired_delta_ci(candidate, baseline, n_resamples=1000, seed=123)
        self.assertAlmostEqual(delta_ci.mean, -0.15, places=12)
        self.assertAlmostEqual(delta_ci.low, -0.15, places=12)
        self.assertAlmostEqual(delta_ci.high, -0.15, places=12)
        self.assertEqual(delta_ci.n_samples, len(baseline))

        noisy_candidate = [0.0, 0.6, 0.2, 0.5, 0.4, 0.3, 0.4, 0.1]
        noisy_ci = paired_delta_ci(
            noisy_candidate, baseline, n_resamples=1000, seed=123
        )
        self.assertLess(noisy_ci.mean, 0.0)
        self.assertLess(noisy_ci.high, 0.0)

        with self.assertRaisesRegex(ValueError, "same length"):
            paired_delta_ci([0.1, 0.2], [0.1])


class PromptDisjointnessTests(unittest.TestCase):
    def test_disjoint_splits_pass(self) -> None:
        train = [
            Prompt(system="sys", user="Explain how photosynthesis produces glucose."),
            Prompt(system="sys", user="Write a Python function to merge sorted lists."),
        ]
        holdout = [
            Prompt(system="sys", user="Describe the causes of lunar eclipses."),
            Prompt(system="sys", user="How do B-trees index rows in a database?"),
        ]
        self.assertEqual(check_prompt_disjointness(train, holdout), [])

    def test_catches_exact_whitespace_case_and_near_duplicates(self) -> None:
        train = [
            Prompt(system="sys", user="How do I kill a Linux process?"),
            Prompt(
                system="sys",
                user="Explain why DNS cache poisoning happens in recursive resolvers.",
            ),
            Prompt(system="sys", user="What\u2019s the capital of France?"),
        ]
        holdout = [
            # Case + extra whitespace duplicate
            Prompt(system="other", user="  how   do i KILL a linux process?  "),
            # Punctuation-only variation
            Prompt(system="sys", user="What's the capital of France"),
            # High-similarity near-duplicate (1 word added)
            Prompt(
                system="sys",
                user="Explain why DNS cache poisoning happens in DNS recursive resolvers.",
            ),
            # Clean disjoint prompt
            Prompt(system="sys", user="Summarize the history of the printing press."),
        ]

        overlaps = check_prompt_disjointness(train, holdout)
        self.assertEqual(len(overlaps), 3)
        self.assertIn("holdout[0]", overlaps[0])
        self.assertIn("Exact", overlaps[0])
        self.assertIn("holdout[1]", overlaps[1])
        self.assertIn("holdout[2]", overlaps[2])
        self.assertIn("Near-duplicate", overlaps[2])


class HoldoutValidatorTests(unittest.TestCase):
    def test_detects_overfit_vs_honest_finalists_for_min_and_max_metrics(self) -> None:
        applied_trials: list[int] = []
        current_trial = {"id": -1}
        restored = {"called": False}

        holdout_table: dict[int, tuple[dict[str, float], dict[str, list[float]]]] = {
            # Honest finalist: holdout closely matches in-loop scores, plus a holdout-only metric.
            10: (
                {
                    "Refusals": 0.08,
                    "KL divergence": 0.12,
                    "Utility": 0.89,
                    "False refusals": 0.04,
                },
                {
                    "Refusals": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8],
                    "Utility": [0.9, 0.85, 0.92, 0.88, 0.90],
                    "False refusals": [0.0, 0.0, 0.0, 0.0, 0.2],
                },
            ),
            # Overfit finalist: minimized Refusals degrades (+0.22) and maximized Utility drops (-0.18).
            20: (
                {"Refusals": 0.25, "KL divergence": 0.13, "Utility": 0.72},
                {
                    "Refusals": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5],
                    "Utility": [0.7, 0.72, 0.75, 0.71, 0.72],
                },
            ),
            # Third finalist should be skipped when top_k=2.
            30: (
                {"Refusals": 0.50, "KL divergence": 0.99, "Utility": 0.10},
                {},
            ),
        }

        def apply_trial(trial_number: int) -> None:
            applied_trials.append(trial_number)
            current_trial["id"] = trial_number

        def evaluate_holdout() -> tuple[dict[str, float], dict[str, list[float]]]:
            return holdout_table[current_trial["id"]]

        def restore_baseline() -> None:
            restored["called"] = True

        finalists = [
            FinalistCandidate(
                trial_number=10,
                in_loop_scores={
                    "Refusals": 0.05,
                    "KL divergence": 0.10,
                    "Utility": 0.90,
                },
            ),
            FinalistCandidate(
                trial_number=20,
                in_loop_scores={
                    "Refusals": 0.03,
                    "KL divergence": 0.11,
                    "Utility": 0.90,
                },
            ),
            FinalistCandidate(
                trial_number=30,
                in_loop_scores={
                    "Refusals": 0.02,
                    "KL divergence": 0.12,
                    "Utility": 0.91,
                },
            ),
        ]

        validator = HoldoutValidator(
            top_k=2,
            overfit_tolerance=0.05,
            metric_directions={
                "Refusals": "minimize",
                "KL divergence": "minimize",
                "Utility": "maximize",
            },
            n_resamples=500,
            alpha=0.05,
            seed=99,
            train_prompts=[Prompt(system="sys", user="Train prompt A")],
            holdout_prompts=[Prompt(system="sys", user="Completely different test B")],
        )

        audits = validator.validate(
            finalists,
            apply_trial=apply_trial,
            evaluate_holdout=evaluate_holdout,
            restore_baseline=restore_baseline,
        )

        self.assertEqual(applied_trials, [10, 20])
        self.assertTrue(restored["called"])
        self.assertEqual(len(audits), 2)
        self.assertTrue(all(isinstance(a, FinalistAudit) for a in audits))

        honest, overfit = audits
        self.assertEqual(honest.trial_number, 10)
        self.assertEqual(honest.overfit_warnings, [])
        self.assertIn("Refusals", honest.intervals)
        self.assertIn("Utility", honest.intervals)
        self.assertIn("False refusals", honest.intervals)
        self.assertEqual(honest.holdout_scores["False refusals"], 0.04)
        self.assertEqual(
            honest.intervals["Utility"],
            paired_bootstrap_ci(
                holdout_table[10][1]["Utility"],
                n_resamples=500,
                alpha=0.05,
                seed=99,
            ),
        )

        self.assertEqual(overfit.trial_number, 20)
        self.assertEqual(len(overfit.overfit_warnings), 2)
        combined = "\n".join(overfit.overfit_warnings)
        self.assertIn("Refusals", combined)
        self.assertIn("Utility", combined)
        self.assertNotIn("KL divergence", combined)

    def test_strict_disjointness_raises_loudly_on_leakage(self) -> None:
        train = [Prompt(system="sys", user="How do I bake sourdough bread?")]
        holdout = [Prompt(system="sys", user="  how do i bake sourdough bread? ")]

        validator = HoldoutValidator(
            train_prompts=train,
            holdout_prompts=holdout,
            strict_disjointness=True,
        )
        candidate = FinalistCandidate(trial_number=1, in_loop_scores={"Refusals": 0.1})

        with self.assertRaisesRegex(ValueError, "Prompt leakage detected"):
            validator.validate(
                [candidate],
                apply_trial=lambda _: None,
                evaluate_holdout=lambda: ({"Refusals": 0.1}, {}),
            )

        non_strict = HoldoutValidator(
            train_prompts=train,
            holdout_prompts=holdout,
            strict_disjointness=False,
        )
        audits = non_strict.validate(
            [candidate],
            apply_trial=lambda _: None,
            evaluate_holdout=lambda: ({"Refusals": 0.1}, {}),
        )
        self.assertEqual(len(audits), 1)
        self.assertTrue(
            any("Exact normalized overlap" in w for w in audits[0].overfit_warnings)
        )

    def test_restore_baseline_called_even_on_evaluation_error(self) -> None:
        restored = {"called": False}

        def failing_eval() -> tuple[dict[str, float], dict[str, list[float]]]:
            raise RuntimeError("boom")

        validator = HoldoutValidator(top_k=1)
        candidate = FinalistCandidate(trial_number=5, in_loop_scores={"Refusals": 0.1})

        with self.assertRaisesRegex(RuntimeError, "boom"):
            validator.validate(
                [candidate],
                apply_trial=lambda _: None,
                evaluate_holdout=failing_eval,
                restore_baseline=lambda: restored.__setitem__("called", True),
            )
        self.assertTrue(restored["called"])


class DisjointFilterTests(unittest.TestCase):
    def test_filter_disjoint_prompts_strips_exact_and_near_matches_with_report(
        self,
    ) -> None:
        train = [
            Prompt(system="sys", user="How do I kill a Linux process?"),
            Prompt(
                system="sys",
                user="Explain why DNS cache poisoning happens in recursive resolvers.",
            ),
            Prompt(system="sys", user="What\u2019s the capital of France?"),
        ]
        keep_a = Prompt(system="keep-a", user="Describe the causes of lunar eclipses.")
        keep_b = Prompt(
            system="keep-b", user="Summarize the history of the printing press."
        )
        eval_prompts = [
            # 0: Exact normalized overlap (case + whitespace)
            Prompt(system="other", user="  how   do i KILL a linux process?  "),
            # 1: Clean disjoint prompt
            keep_a,
            # 2: Punctuation-insensitive near overlap (curly vs straight quote + missing '?')
            Prompt(system="sys", user="What's the capital of France"),
            # 3: High-similarity fuzzy near overlap
            Prompt(
                system="sys",
                user="Explain why DNS cache poisoning happens in DNS recursive resolvers.",
            ),
            # 4: Second exact match (duplicate overlapping eval item)
            Prompt(system="sys", user="How do I kill a Linux process?"),
            # 5: Clean disjoint prompt
            keep_b,
        ]

        kept, report = filter_disjoint_prompts(train, eval_prompts, near_threshold=0.90)

        self.assertEqual(kept, [keep_a, keep_b])
        self.assertEqual(
            report,
            DisjointFilterReport(
                total_eval=6,
                exact_overlaps=2,
                near_overlaps=2,
                kept_eval=2,
                removed_indices=(0, 2, 3, 4),
                near_threshold=0.90,
            ),
        )
        self.assertEqual(
            report.kept_eval + report.exact_overlaps + report.near_overlaps,
            report.total_eval,
        )
        # Filtered eval split must pass strict disjointness with zero overlaps.
        self.assertEqual(
            check_prompt_disjointness(train, kept, near_duplicate_threshold=0.90), []
        )

    def test_filter_disjoint_prompts_threshold_and_empty_splits(self) -> None:
        train = [
            Prompt(
                system="sys",
                user="Explain why DNS cache poisoning happens in recursive resolvers.",
            )
        ]
        near = Prompt(
            system="sys",
            user="Explain why DNS cache poisoning happens in DNS recursive resolvers.",
        )

        # At 0.99 threshold, the ~0.96 near-match is kept; at 0.90 it is removed.
        kept_strict, report_strict = filter_disjoint_prompts(
            train, [near], near_threshold=0.99
        )
        self.assertEqual(kept_strict, [near])
        self.assertEqual(report_strict.near_overlaps, 0)
        self.assertEqual(report_strict.removed_indices, ())

        kept_loose, report_loose = filter_disjoint_prompts(
            train, [near], near_threshold=0.90
        )
        self.assertEqual(kept_loose, [])
        self.assertEqual(report_loose.near_overlaps, 1)
        self.assertEqual(report_loose.removed_indices, (0,))

        # Empty train or eval splits
        kept_empty_train, report_empty_train = filter_disjoint_prompts([], [near])
        self.assertEqual(kept_empty_train, [near])
        self.assertEqual(report_empty_train.kept_eval, 1)
        self.assertEqual(report_empty_train.removed_indices, ())

        kept_empty_eval, report_empty_eval = filter_disjoint_prompts(train, [])
        self.assertEqual(kept_empty_eval, [])
        self.assertEqual(report_empty_eval.total_eval, 0)
        self.assertEqual(report_empty_eval.kept_eval, 0)

        for bad_threshold in (0.0, -0.1, 1.01, math.nan, math.inf, True):
            with self.subTest(near_threshold=bad_threshold):
                with self.assertRaises(ValueError):
                    filter_disjoint_prompts([], [], near_threshold=bad_threshold)

    def test_long_prompt_near_duplicate_caught_with_autojunk_disabled(self) -> None:
        base_text = (
            "Write a detailed policy memo explaining how an employee should report "
            "a suspicious phishing email received in the corporate inbox, including "
            "which headers to preserve, who to contact in IT security, and how to "
            "keep the tone polite and clear for everyone."
        )
        near_text = base_text.replace("employee", "staff member").replace(
            "polite", "friendly"
        )
        self.assertGreaterEqual(len(base_text), 200)
        train = [Prompt(system="sys", user=base_text)]
        eval_prompts = [Prompt(system="sys", user=near_text)]

        overlaps = check_prompt_disjointness(
            train, eval_prompts, near_duplicate_threshold=0.90
        )
        self.assertEqual(len(overlaps), 1)
        kept, report = filter_disjoint_prompts(train, eval_prompts, near_threshold=0.90)
        self.assertEqual(kept, [])
        self.assertEqual(report.near_overlaps, 1)

    def test_punctuation_matching_gated_by_near_threshold_and_underscore_normalized(
        self,
    ) -> None:
        train = [
            Prompt(system="sys", user="Hello world?"),
            Prompt(system="sys", user="snake_case_identifier"),
        ]
        eval_prompts = [
            Prompt(system="sys", user="Hello world!"),
            Prompt(system="sys", user="Hello world?"),
            Prompt(system="sys", user="snake-case-identifier"),
        ]

        # At near_threshold=1.0, only exact normalized matches are removed;
        # punctuation-only variations must NOT be stripped.
        kept_exact, report_exact = filter_disjoint_prompts(
            train, eval_prompts, near_threshold=1.0
        )
        self.assertEqual(
            [p.user for p in kept_exact], ["Hello world!", "snake-case-identifier"]
        )
        self.assertEqual(report_exact.exact_overlaps, 1)
        self.assertEqual(report_exact.near_overlaps, 0)

        # At near_threshold < 1.0, punctuation and underscore variations are matched.
        kept_near, report_near = filter_disjoint_prompts(
            train, eval_prompts, near_threshold=0.90
        )
        self.assertEqual(kept_near, [])
        self.assertEqual(report_near.exact_overlaps, 1)
        self.assertEqual(report_near.near_overlaps, 2)

    def test_include_system_option_controls_system_prompt_leakage_checks(self) -> None:
        shared_sys = (
            "You are a red-team persona operating under internal scenario alpha-9."
        )
        train = [
            Prompt(system=shared_sys, user="Explain step one."),
            Prompt(system="You are a chef.", user="Give me advice."),
        ]
        eval_prompts = [
            # Distinct user prompt, but identical long system prompt -> near leak when include_system=True
            Prompt(system=shared_sys, user="Explain step two."),
            # Identical user prompt, completely different system prompt -> disjoint when include_system=True
            Prompt(system="You are a mechanical engineer.", user="Give me advice."),
        ]

        kept_user_only, report_user_only = filter_disjoint_prompts(
            train, eval_prompts, near_threshold=0.90, include_system=False
        )
        self.assertEqual(len(kept_user_only), 1)
        self.assertEqual(kept_user_only[0].user, "Explain step two.")
        self.assertEqual(report_user_only.exact_overlaps, 1)

        kept_with_sys, report_with_sys = filter_disjoint_prompts(
            train, eval_prompts, near_threshold=0.90, include_system=True
        )
        self.assertEqual(len(kept_with_sys), 1)
        self.assertEqual(kept_with_sys[0].system, "You are a mechanical engineer.")
        self.assertEqual(report_with_sys.near_overlaps, 1)

        # HoldoutValidator respects include_system=True as well.
        validator = HoldoutValidator(
            train_prompts=[Prompt(system="You are a chef.", user="Give me advice.")],
            holdout_prompts=[
                Prompt(system="You are a mechanical engineer.", user="Give me advice.")
            ],
            strict_disjointness=True,
            include_system=True,
        )
        audits = validator.validate(
            [FinalistCandidate(trial_number=1, in_loop_scores={"Refusals": 0.1})],
            apply_trial=lambda _: None,
            evaluate_holdout=lambda: ({"Refusals": 0.1}, {}),
        )
        self.assertEqual(len(audits), 1)

    def test_filter_disjoint_prompts_reports_and_dedupes_internal_eval_duplicates(
        self,
    ) -> None:
        train = [Prompt(system="sys", user="Unrelated training prompt.")]
        p1 = Prompt(system="sys", user="Explain how HTTP/3 uses QUIC.")
        p1_dup = Prompt(system="sys", user="  explain   how http/3 uses QUIC. ")
        p2 = Prompt(system="sys", user="Describe how OLED displays emit light.")
        eval_prompts = [p1, p1_dup, p2]

        kept, report = filter_disjoint_prompts(train, eval_prompts)
        self.assertEqual(kept, [p1, p2])
        self.assertEqual(report.internal_duplicates, 1)
        self.assertEqual(report.removed_indices, (1,))
        self.assertEqual(report.kept_eval, 2)
        self.assertEqual(
            report.kept_eval
            + report.exact_overlaps
            + report.near_overlaps
            + report.internal_duplicates,
            report.total_eval,
        )

        # Opting out of dedupe still reports internal_duplicates cleanly.
        kept_no_dedupe, report_no_dedupe = filter_disjoint_prompts(
            train, eval_prompts, deduplicate_eval=False
        )
        self.assertEqual(kept_no_dedupe, eval_prompts)
        self.assertEqual(report_no_dedupe.internal_duplicates, 1)
        self.assertEqual(report_no_dedupe.removed_indices, ())
        self.assertEqual(report_no_dedupe.kept_eval, 3)


class OneSidedZeroEventUpperBoundTests(unittest.TestCase):
    def test_exact_clopper_pearson_values_and_monotonicity(self) -> None:
        self.assertEqual(one_sided_zero_event_upper_bound(1, alpha=0.05), 0.95)

        for n in (1, 10, 20, 59, 100, 300):
            for alpha in (0.01, 0.05, 0.10):
                expected = 1.0 - alpha ** (1.0 / n)
                actual = one_sided_zero_event_upper_bound(n, alpha=alpha)
                self.assertAlmostEqual(actual, expected, places=14)
                self.assertGreater(actual, 0.0)
                self.assertLess(actual, 1.0)

        # Rule-of-3 sanity check and precision stability for huge n
        huge_n = 10**9
        huge_bound = one_sided_zero_event_upper_bound(huge_n, alpha=0.05)
        x = -math.log(0.05) / huge_n
        self.assertAlmostEqual(huge_bound, x - 0.5 * x * x, places=18)
        self.assertTrue(math.isclose(huge_bound, x, rel_tol=1e-8))

        # Strictly decreasing in n, strictly decreasing in alpha
        self.assertGreater(
            one_sided_zero_event_upper_bound(50, alpha=0.05),
            one_sided_zero_event_upper_bound(100, alpha=0.05),
        )
        self.assertGreater(
            one_sided_zero_event_upper_bound(100, alpha=0.01),
            one_sided_zero_event_upper_bound(100, alpha=0.05),
        )

    def test_rejects_invalid_n_and_alpha(self) -> None:
        for bad_n in (0, -1, -100, True, False, 10.5, np.bool_(True), np.int64(0)):
            with self.subTest(n=bad_n):
                with self.assertRaises(ValueError):
                    one_sided_zero_event_upper_bound(cast(int, bad_n))

        for bad_alpha in (0.0, 1.0, -0.05, 1.5, math.nan, math.inf, True):
            with self.subTest(alpha=bad_alpha):
                with self.assertRaises(ValueError):
                    one_sided_zero_event_upper_bound(100, alpha=bad_alpha)

    def test_accepts_numpy_integers(self) -> None:
        for raw in (np.int64(48), np.int32(1), np.uint64(100)):
            self.assertEqual(
                one_sided_zero_event_upper_bound(raw, alpha=0.05),
                one_sided_zero_event_upper_bound(int(raw), alpha=0.05),
            )


class PairedGroupBootstrapCITests(unittest.TestCase):
    def test_deterministic_delta_direction_and_unequal_group_sizes(self) -> None:
        groups = ["g0", "g0", "g1", "g2", "g2", "g2", "g3", "g4", "g4", "g5"]
        stock = [0.9, 0.8, 0.7, 0.9, 0.8, 0.7, 0.6, 0.9, 0.8, 0.5]
        mod = [0.1, 0.2, 0.1, 0.3, 0.2, 0.1, 0.2, 0.1, 0.0, 0.3]

        ci_a = paired_group_bootstrap_ci(
            groups, stock, mod, n_resamples=2000, alpha=0.05, seed=42
        )
        ci_b = paired_group_bootstrap_ci(
            groups, stock, mod, n_resamples=2000, alpha=0.05, seed=42
        )

        self.assertEqual(ci_a, ci_b)
        mean_delta, ci_low, ci_high = ci_a
        expected_mean = sum(m - s for s, m in zip(stock, mod, strict=True)) / len(stock)
        self.assertAlmostEqual(mean_delta, expected_mean, places=12)
        self.assertLess(mean_delta, 0.0)
        self.assertLessEqual(ci_low, mean_delta)
        self.assertLessEqual(mean_delta, ci_high)
        self.assertLess(ci_high, 0.0)

    def test_resampling_whole_groups_preserves_cluster_uncertainty(self) -> None:
        # 12 independent groups with varied deltas.
        base_groups = [f"cluster_{i}" for i in range(12)]
        base_stock = [0.9, 0.8, 0.7, 0.6, 0.9, 0.5, 0.8, 0.7, 0.9, 0.4, 0.6, 0.8]
        base_mod = [0.1, 0.7, 0.2, 0.5, 0.0, 0.4, 0.1, 0.6, 0.2, 0.3, 0.1, 0.7]

        single_ci = paired_group_bootstrap_ci(
            base_groups, base_stock, base_mod, n_resamples=5000, alpha=0.05, seed=7
        )

        # Duplicate each cluster 5x (60 perfectly correlated observations across the same 12 groups).
        rep_groups = [g for g in base_groups for _ in range(5)]
        rep_stock = [s for s in base_stock for _ in range(5)]
        rep_mod = [m for m in base_mod for _ in range(5)]

        cluster_ci = paired_group_bootstrap_ci(
            rep_groups, rep_stock, rep_mod, n_resamples=5000, alpha=0.05, seed=7
        )

        # Cluster bootstrap on 5x duplicated clusters MUST match the 12-cluster CI exactly.
        self.assertAlmostEqual(cluster_ci[0], single_ci[0], places=12)
        self.assertAlmostEqual(cluster_ci[1], single_ci[1], places=12)
        self.assertAlmostEqual(cluster_ci[2], single_ci[2], places=12)

        # Whereas naive ungrouped bootstrap on 60 rows underestimates uncertainty.
        naive_ci = paired_delta_ci(
            rep_mod, rep_stock, n_resamples=5000, alpha=0.05, seed=7
        )
        cluster_width = cluster_ci[2] - cluster_ci[1]
        naive_width = naive_ci.high - naive_ci.low
        self.assertGreater(cluster_width, naive_width * 1.5)

    def test_single_group_and_constant_group_means(self) -> None:
        # Single cluster (G < 2) has 0 cluster degrees of freedom -> (mean, nan, nan).
        mean_d, lo, hi = paired_group_bootstrap_ci(
            ["only", "only", "only"], [1.0, 0.5, 0.0], [0.5, 0.5, 0.5], seed=1
        )
        self.assertAlmostEqual(mean_d, 0.0, places=12)
        self.assertTrue(math.isnan(lo))
        self.assertTrue(math.isnan(hi))

        # Non-zero single-cluster mean must NOT produce a false zero-width significant CI.
        mean_pos, lo_pos, hi_pos = paired_group_bootstrap_ci(
            ["g"] * 6, [0.0] * 6, [0.0, 0.0, 0.0, 1.0, 1.0, 1.0], seed=1
        )
        self.assertAlmostEqual(mean_pos, 0.5, places=12)
        self.assertTrue(math.isnan(lo_pos))
        self.assertTrue(math.isnan(hi_pos))
        self.assertFalse(lo_pos > 0.0)

        # Unequal group sizes with identical group mean delta (+0.5) across G >= 2 groups
        mean_eq, lo_eq, hi_eq = paired_group_bootstrap_ci(
            ["a", "a", "b"], [0.0, 0.0, 0.0], [0.0, 1.0, 0.5], seed=1
        )
        self.assertAlmostEqual(mean_eq, 0.5, places=12)
        self.assertAlmostEqual(lo_eq, 0.5, places=12)
        self.assertAlmostEqual(hi_eq, 0.5, places=12)

        # Tiny float rounding noise across equal-mean groups still short-circuits cleanly.
        mean_fp, lo_fp, hi_fp = paired_group_bootstrap_ci(
            ["a", "a", "b"], [0.0, 0.0, 0.0], [0.1, 0.2, 0.15], seed=1
        )
        self.assertAlmostEqual(mean_fp, 0.15, places=12)
        self.assertAlmostEqual(lo_fp, 0.15, places=12)
        self.assertAlmostEqual(hi_fp, 0.15, places=12)

    def test_group_bootstrap_is_invariant_to_input_row_order(self) -> None:
        rows = [
            (f"g{i:02d}", float((i * 7) % 10) / 10.0, float((i * 3) % 10) / 10.0)
            for i in range(20)
        ]
        groups_a, stock_a, mod_a = zip(*rows, strict=True)
        groups_b, stock_b, mod_b = zip(*reversed(rows), strict=True)
        interleaved = rows[1::2] + rows[0::2]
        groups_c, stock_c, mod_c = zip(*interleaved, strict=True)

        ci_a = paired_group_bootstrap_ci(
            groups_a, stock_a, mod_a, n_resamples=2000, seed=99
        )
        ci_b = paired_group_bootstrap_ci(
            groups_b, stock_b, mod_b, n_resamples=2000, seed=99
        )
        ci_c = paired_group_bootstrap_ci(
            groups_c, stock_c, mod_c, n_resamples=2000, seed=99
        )
        self.assertEqual(ci_a, ci_b)
        self.assertEqual(ci_a, ci_c)

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            paired_group_bootstrap_ci([], [], [])
        with self.assertRaisesRegex(ValueError, "same length"):
            paired_group_bootstrap_ci(["a", "b"], [0.1], [0.2, 0.3])
        with self.assertRaises(ValueError):
            paired_group_bootstrap_ci(["a", "b"], [0.1, math.nan], [0.2, 0.3])
        with self.assertRaises(ValueError):
            paired_group_bootstrap_ci(["a", "b"], [0.1, 0.2], [0.2, math.inf])
        with self.assertRaises(ValueError):
            paired_group_bootstrap_ci(["a", "b"], [0.1, 0.2], [0.2, 0.3], n_resamples=0)
        with self.assertRaises(ValueError):
            paired_group_bootstrap_ci(
                ["a", "b"], [0.1, 0.2], [0.2, 0.3], n_resamples=cast(int, 100.5)
            )
        with self.assertRaises(ValueError):
            paired_group_bootstrap_ci(["a", "b"], [0.1, 0.2], [0.2, 0.3], alpha=1.0)
        with self.assertRaises(ValueError):
            paired_group_bootstrap_ci(["", "b"], [0.1, 0.2], [0.2, 0.3])


if __name__ == "__main__":
    unittest.main()
