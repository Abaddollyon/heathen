# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Next-Gen Heretic contributors

from __future__ import annotations

import math
import unittest

from heretic.contracts import ConfidenceInterval, FinalistAudit
from heretic.utils import Prompt
from heretic.validation import (
    FinalistCandidate,
    HoldoutValidator,
    check_prompt_disjointness,
    paired_bootstrap_ci,
    paired_delta_ci,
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


if __name__ == "__main__":
    unittest.main()
