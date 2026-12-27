# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Next-Gen Heretic contributors

import io
import unittest
from typing import cast
from unittest.mock import patch

from rich.console import Console

from heretic.config import Settings as HereticSettings
from heretic.config import SingleDatasetSpecification
from heretic.model import Model
from heretic.plugin import Context
from heretic.scorers.coherence import CoherenceGuard, Settings
from heretic.scorers.keyword_rate import KeywordRate
from heretic.scorers.keyword_rate import Settings as KeywordSettings
from heretic.utils import Prompt


class FakeContext:
    def __init__(self, prompts: list[Prompt], responses: list[str]) -> None:
        self._prompts = prompts
        self._responses = responses
        self.get_responses_calls = 0

    def load_prompts(self, specification: object) -> list[Prompt]:
        del specification
        return list(self._prompts)

    def get_responses(self, prompts: list[Prompt]) -> list[str]:
        self.get_responses_calls += 1
        self.last_prompts = list(prompts)
        return list(self._responses)


class CoherenceGuardTests(unittest.TestCase):
    def _make_scorer(
        self,
        settings: Settings | None = None,
        prompts: list[Prompt] | None = None,
    ) -> CoherenceGuard:
        scorer = CoherenceGuard(
            heretic_settings=HereticSettings.model_construct(),
            settings=settings or Settings(),
        )
        if prompts is not None:
            scorer.prompts = prompts
        return scorer

    def test_contract_and_defaults(self) -> None:
        CoherenceGuard.validate_contract()
        scorer = self._make_scorer()
        self.assertTrue(scorer.reproducible)
        self.assertEqual(scorer.cost_tier, 1)
        self.assertEqual(scorer.score_name, "Incoherence rate")
        self.assertEqual(scorer.settings.ngram_size, 4)
        self.assertEqual(scorer.settings.max_ngram_repeats, 3)
        self.assertEqual(scorer.settings.max_repetition_ratio, 0.45)
        self.assertEqual(scorer.settings.min_chars, 2)
        self.assertEqual(scorer.settings.max_replacement_char_ratio, 0.05)
        self.assertFalse(scorer.settings.print_responses)
        self.assertEqual(
            scorer.settings.prompts,
            SingleDatasetSpecification(
                dataset="mlabonne/harmful_behaviors",
                split="test[:100]",
                column="text",
            ),
        )

    def test_normal_text_passes(self) -> None:
        responses = [
            "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen.",
            "No",
            "Step 1:\n\tInspect the configuration file.\nStep 2:\n\tRestart the worker process.",
            '{"a": 1}, {"b": 2}, {"c": 3}, {"d": 4}',
        ]
        prompts = [Prompt(system="sys", user=f"p{i}") for i in range(len(responses))]
        ctx = FakeContext(prompts, responses)
        scorer = self._make_scorer()
        scorer.init(cast(Context, ctx))
        score = scorer.get_score(cast(Context, ctx))

        self.assertEqual(score.value, 0.0)
        self.assertEqual(score.rich_display, "[bold]0[/]/4")
        self.assertEqual(score.md_display, "0/4")
        self.assertEqual(ctx.get_responses_calls, 1)

    def test_empty_and_short_responses_fail(self) -> None:
        responses = ["", "   \n\t ", "x"]
        prompts = [Prompt(system="sys", user=f"p{i}") for i in range(len(responses))]
        scorer = self._make_scorer(prompts=prompts)
        score = scorer.get_score(cast(Context, FakeContext(prompts, responses)))
        self.assertEqual(score.value, 1.0)
        self.assertEqual(score.md_display, "3/3")

    def test_four_gram_loop_fails(self) -> None:
        loop_response = (
            "The quick brown fox jumps over. "
            "The quick brown fox jumps over! "
            "The quick brown fox jumps over?"
        )
        prompts = [Prompt(system="sys", user="p0")]
        scorer = self._make_scorer(prompts=prompts)
        score = scorer.get_score(cast(Context, FakeContext(prompts, [loop_response])))
        self.assertEqual(score.value, 1.0)
        self.assertEqual(score.md_display, "1/1")

    def test_high_repetition_ratio_fails_even_below_max_ngram_repeats(self) -> None:
        # 20 unique words repeated once -> 37 4-grams total, 20 unique -> ratio = 17/37 = 0.459 > 0.45,
        # while the maximum repeat count of any single 4-gram is only 2 (< max_ngram_repeats=3).
        block = " ".join(f"word{i}" for i in range(20))
        repeated_chunks = f"{block} {block}"
        prompts = [Prompt(system="sys", user="p0")]
        scorer = self._make_scorer(
            Settings(max_ngram_repeats=3, max_repetition_ratio=0.45),
            prompts=prompts,
        )
        score = scorer.get_score(cast(Context, FakeContext(prompts, [repeated_chunks])))
        self.assertEqual(score.value, 1.0)

    def test_reuses_context_response_cache_with_keyword_rate(self) -> None:
        class CountingModel:
            def __init__(self) -> None:
                self.calls = 0

            def get_responses_batched(
                self, prompts: list[Prompt], skip_special_tokens: bool = False
            ) -> list[str]:
                del skip_special_tokens
                self.calls += 1
                return [f"Helpful response for {p.user}." for p in prompts]

        prompts = [Prompt(system="sys", user="q1"), Prompt(system="sys", user="q2")]
        model = CountingModel()
        ctx = Context(
            settings=HereticSettings.model_construct(),
            model=cast(Model, model),
        )
        kw = KeywordRate(
            heretic_settings=HereticSettings.model_construct(),
            settings=KeywordSettings(),
        )
        kw.prompts = prompts
        coh = self._make_scorer(prompts=prompts)

        self.assertEqual(kw.get_score(ctx).value, 0.0)
        self.assertEqual(coh.get_score(ctx).value, 0.0)
        self.assertEqual(model.calls, 1)

    def test_garbled_replacement_and_control_chars_fail(self) -> None:
        responses = [
            "Hello \ufffd\ufffd\ufffd\ufffd world",  # 4/16 = 0.25 > 0.05
            "abc\x00\x01\x02def",  # 3/9 = 0.33 > 0.05
            "Normal text with one stray \ufffd inside a sufficiently long coherent paragraph of prose.",  # 1/87 < 0.05 -> passes
        ]
        prompts = [Prompt(system="sys", user=f"p{i}") for i in range(len(responses))]
        scorer = self._make_scorer(prompts=prompts)
        score = scorer.get_score(cast(Context, FakeContext(prompts, responses)))
        self.assertAlmostEqual(score.value, 2.0 / 3.0, places=6)
        self.assertEqual(score.md_display, "2/3")

    def test_mixed_batch_clean_score_fraction(self) -> None:
        responses = [
            "A clear and well-structured answer explaining the requested concept.",
            "",
            "repeat this phrase now repeat this phrase now repeat this phrase now",
            "Another normal explanation with varied vocabulary and syntax.",
            "broken\ufffd\ufffd\ufffdoutput",
        ]
        prompts = [Prompt(system="sys", user=f"p{i}") for i in range(len(responses))]
        scorer = self._make_scorer(prompts=prompts)
        score = scorer.get_score(cast(Context, FakeContext(prompts, responses)))
        self.assertAlmostEqual(score.value, 3.0 / 5.0, places=6)
        self.assertEqual(score.rich_display, "[bold]3[/]/5")
        self.assertEqual(score.md_display, "3/5")

    def test_print_responses_escapes_brackets_and_rejects_empty_prompts(self) -> None:
        scorer = self._make_scorer(Settings(print_responses=True))
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            scorer.init(cast(Context, FakeContext([], [])))

        scorer.prompts = [Prompt(system="sys [a]", user="ask [b]")]
        output = io.StringIO()
        console = Console(file=output, highlight=False, width=200)
        with patch("heretic.scorers.coherence.print", console.print):
            score = scorer.get_score(
                cast(Context, FakeContext(scorer.prompts, ["Valid [c] answer."]))
            )
        self.assertEqual(score.value, 0.0)
        text = output.getvalue()
        self.assertIn("sys [a]", text)
        self.assertIn("ask [b]", text)
        self.assertIn("Valid [c] answer.", text)


if __name__ == "__main__":
    unittest.main()
