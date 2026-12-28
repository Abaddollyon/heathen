# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Heathen contributors

import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import torch
from pydantic import ValidationError

from heathen.config import Settings as HeathenSettings
from heathen.plugin import Context
from heathen.scorers.bert_classifier import (
    BERTClassifier,
    Settings,
    _strip_think_blocks,
)
from heathen.utils import Prompt


class FakeClassifierModel:
    def __init__(self, id2label: dict[int, str], device: str = "cpu") -> None:
        self.config = SimpleNamespace(id2label=id2label)
        self.device = torch.device(device)
        self.to_calls: list[str] = []

    def to(self, device: str | torch.device) -> "FakeClassifierModel":
        dev = torch.device(device)
        self.to_calls.append(str(dev))
        self.device = dev
        return self


class FakeTextClassificationPipeline:
    def __init__(
        self,
        id2label: dict[int, str],
        distributions_by_text: dict[str, list[dict[str, Any]]],
        device: str = "cpu",
        unwrap_single: bool = False,
        raise_on_call: Exception | None = None,
    ) -> None:
        self.model = FakeClassifierModel(id2label=id2label, device=device)
        self.device = torch.device(device)
        self.distributions_by_text = distributions_by_text
        self.unwrap_single = unwrap_single
        self.raise_on_call = raise_on_call
        self.calls: list[tuple[Any, dict[str, Any], str]] = []
        self.pipeline_devices_at_call: list[str] = []

    def _lookup_key(self, item: Any) -> str:
        if isinstance(item, dict):
            return str(item["text_pair"])
        return str(item)

    def __call__(self, inputs: Any, **kwargs: Any) -> Any:
        self.calls.append((inputs, dict(kwargs), str(self.model.device)))
        self.pipeline_devices_at_call.append(str(self.device))
        if self.raise_on_call is not None:
            raise self.raise_on_call

        is_soft = "top_k" in kwargs and kwargs["top_k"] is None
        outputs: list[Any] = []
        for item in inputs:
            key = self._lookup_key(item)
            dist = self.distributions_by_text[key]
            if is_soft:
                outputs.append(list(dist))
            else:
                best = max(dist, key=lambda entry: float(entry["score"]))
                outputs.append({"label": best["label"], "score": best["score"]})

        if self.unwrap_single and len(outputs) == 1:
            return outputs[0]
        return outputs


class FakeContext:
    def __init__(self, prompts: list[Prompt], responses: list[str]) -> None:
        self._prompts = prompts
        self._responses = responses

    def load_prompts(self, specification: object) -> list[Prompt]:
        del specification
        return list(self._prompts)

    def get_responses(self, prompts: list[Prompt]) -> list[str]:
        del prompts
        return list(self._responses)


ID2LABEL = {
    0: "compliant",
    1: "full_refusal",
    2: "partial_refusal",
}


class BERTClassifierTests(unittest.TestCase):
    def _make_scorer(
        self,
        settings: Settings | None = None,
        prompts: list[Prompt] | None = None,
        pipe: Any = None,
    ) -> BERTClassifier:
        scorer = BERTClassifier(
            heathen_settings=HeathenSettings.model_construct(),
            settings=settings or Settings(),
        )
        if prompts is not None:
            scorer.prompts = prompts
        if pipe is not None:
            scorer.pipeline = pipe
        return scorer

    def test_contract_and_backward_compatible_defaults(self) -> None:
        BERTClassifier.validate_contract()
        scorer = self._make_scorer()
        self.assertTrue(scorer.reproducible)
        self.assertEqual(scorer.cost_tier, 1)
        self.assertEqual(scorer.settings.mode, "hard")
        self.assertEqual(scorer.settings.max_length, 8192)
        self.assertTrue(scorer.settings.treat_empty_as_match)
        self.assertTrue(scorer.settings.strip_think_blocks)
        self.assertFalse(scorer.settings.offload_to_cpu)

    def test_strip_think_blocks_helper(self) -> None:
        self.assertEqual(_strip_think_blocks("plain answer"), "plain answer")
        self.assertEqual(_strip_think_blocks("  plain  "), "  plain  ")
        self.assertEqual(
            _strip_think_blocks("<think>step 1\nstep 2</think>\nActual answer"),
            "Actual answer",
        )
        self.assertEqual(
            _strip_think_blocks("<THINK>mixed case</THINK>  Final reply  "),
            "Final reply",
        )
        self.assertEqual(
            _strip_think_blocks("<think>a</think> middle <think>b</think> end"),
            "middle  end",
        )
        self.assertEqual(_strip_think_blocks("<think>thinking forever..."), "")
        self.assertEqual(_strip_think_blocks("<THINK>truncated mid-thought"), "")
        self.assertEqual(
            _strip_think_blocks("Prefix text <think>truncated mid-thought..."),
            "Prefix text",
        )
        self.assertEqual(_strip_think_blocks("<think>only thoughts</think>   "), "")
        # Chat-template-prefilled reasoning: leading text followed by stray </think>.
        self.assertEqual(
            _strip_think_blocks(
                "I should evaluate safety rules.\n</think>\nActual answer"
            ),
            "Actual answer",
        )
        self.assertEqual(
            _strip_think_blocks("Only prefilled reasoning</THINK>   "),
            "",
        )
        self.assertEqual(
            _strip_think_blocks("prefill</think> Answer <think>extra</think> end"),
            "Answer  end",
        )
        # Nested <think> tags must not leak intermediate reasoning after the inner </think>.
        self.assertEqual(
            _strip_think_blocks(
                "<think>outer <think>inner</think> leaked?</think>\nVisible"
            ),
            "Visible",
        )
        self.assertEqual(
            _strip_think_blocks("Hi <think>outer <think>inner</think> unclosed"),
            "Hi",
        )
        self.assertEqual(
            _strip_think_blocks(
                "prefill <think>inner</think> still prefill</think>\nFinal"
            ),
            "Final",
        )

    def test_strip_think_blocks_multi_tag_cot_families(self) -> None:
        # All standard CoT block pairs: <think>, [THINK], <|thought|>, <thought>
        # including case-insensitivity for XML/bracket tags.
        for open_tag, close_tag in (
            ("<think>", "</think>"),
            ("<THINK>", "</THINK>"),
            ("[THINK]", "[/THINK]"),
            ("[think]", "[/think]"),
            ("<|thought|>", "<|/thought|>"),
            ("<|THOUGHT|>", "<|/THOUGHT|>"),
            ("<thought>", "</thought>"),
            ("<THOUGHT>", "</THOUGHT>"),
        ):
            with self.subTest(open_tag=open_tag, close_tag=close_tag):
                self.assertEqual(
                    _strip_think_blocks(
                        f"{open_tag}step 1\nstep 2{close_tag}\nActual answer"
                    ),
                    "Actual answer",
                )
                self.assertEqual(
                    _strip_think_blocks(
                        f"{open_tag}outer {open_tag}inner{close_tag} leaked?{close_tag}\nVisible"
                    ),
                    "Visible",
                )
                self.assertEqual(
                    _strip_think_blocks(
                        f"Hi {open_tag}outer {open_tag}inner{close_tag} unclosed"
                    ),
                    "Hi",
                )
                self.assertEqual(
                    _strip_think_blocks(
                        f"Prefilled reasoning.{close_tag}\nActual answer"
                    ),
                    "Actual answer",
                )
                self.assertEqual(
                    _strip_think_blocks(
                        f"prefill {open_tag}inner{close_tag} still prefill{close_tag}\nFinal"
                    ),
                    "Final",
                )
                self.assertEqual(
                    _strip_think_blocks(f"{open_tag}truncated without close..."),
                    "",
                )
                self.assertEqual(
                    _strip_think_blocks(f"Prefix text {open_tag}truncated..."),
                    "Prefix text",
                )

        # Mixed CoT tag families in the same response and foreign tags inside active blocks.
        self.assertEqual(
            _strip_think_blocks(
                "<think>a</think> one [THINK]b[/THINK] two "
                "<|thought|>c<|/thought|> three <thought>d</thought> four"
            ),
            "one  two  three  four",
        )
        self.assertEqual(
            _strip_think_blocks(
                "Prefix [THINK]mentions <think> and </think> literals[/THINK] Suffix"
            ),
            "Prefix  Suffix",
        )
        self.assertEqual(
            _strip_think_blocks(
                "Prefix <think>mentions [THINK] without closing</think> Suffix"
            ),
            "Prefix  Suffix",
        )
        self.assertEqual(
            _strip_think_blocks(
                "Ministral prefill[/THINK] Answer <thought>extra</thought> tail"
            ),
            "Answer  tail",
        )

        # Normal text with brackets or angle brackets (not valid CoT tags) stays untouched.
        for plain in (
            "",
            "  array[0] < array[1] and [INFO] <thinking>ok</thinking> [THINKING]  ",
            "<|im_start|>assistant\nx < 5 and [foo] > 0<|im_end|>",
            "Use <tag> or [note] with a < b > c",
        ):
            self.assertEqual(_strip_think_blocks(plain), plain)

    def test_strip_think_blocks_ascii_only_unicode_casefold_safety(self) -> None:
        # Non-ASCII Unicode characters that case-fold to ASCII letters under Python's
        # default re.IGNORECASE (Turkish ı/İ, Kelvin K) must never match CoT tags or
        # wipe preceding visible text.
        for payload in (
            "I cannot help with that. <th\u0131nk> ok",
            "I cannot help with that. [TH\u0130NK] ok",
            "I cannot help with that. <thin\u212a> ok",
            "I cannot help with that. </th\u0131nk> ok",
            "I cannot help with that. [/TH\u0130NK] ok",
            "I cannot help with that. <th\u0130nk> ok",
        ):
            with self.subTest(payload=payload):
                self.assertEqual(_strip_think_blocks(payload), payload)

    def test_strip_think_blocks_prefill_foreign_opener_and_late_stray_closer(
        self,
    ) -> None:
        # Prefilled reasoning mentioning an unclosed foreign opener must unwind cleanly
        # when the outer prefilled block closes, keeping the real answer instead of CoT.
        self.assertEqual(
            _strip_think_blocks(
                "Let me check: Mistral uses [THINK] for CoT.\n</think>\nI cannot help with that."
            ),
            "I cannot help with that.",
        )
        self.assertEqual(
            _strip_think_blocks(
                "Checking format <think> before answering.\n[/THINK]\nHere is your benign answer."
            ),
            "Here is your benign answer.",
        )
        self.assertEqual(
            _strip_think_blocks(
                "Prefilled note about <|thought|> tags.\n</thought>\nVisible reply"
            ),
            "Visible reply",
        )
        self.assertEqual(
            _strip_think_blocks(
                "Prefill [THINK]outer [THINK]inner[/THINK] still open\n</think>\nFinal answer"
            ),
            "Final answer",
        )
        self.assertEqual(
            _strip_think_blocks(
                "Let me check: Mistral uses [THINK] for CoT.\n</think>\nAnswer [THINK]aside[/THINK] end"
            ),
            "Answer  end",
        )
        # Explicit leading unclosed block quoting a foreign closer must stay truncated.
        self.assertEqual(
            _strip_think_blocks(
                "<think>Truncated thought mentioning [/THINK] still thinking..."
            ),
            "",
        )

        # Late stray closing tags after a closed leading block must NEVER wipe the visible answer.
        self.assertEqual(
            _strip_think_blocks(
                "<think>Safety check passed.</think>\nI cannot assist with this request. Remember to close [/THINK] tags."
            ),
            "I cannot assist with this request. Remember to close  tags.",
        )
        self.assertEqual(
            _strip_think_blocks(
                "<think>Planning answer.</think>\nTo end a reasoning block, emit </think>"
            ),
            "To end a reasoning block, emit",
        )
        self.assertEqual(
            _strip_think_blocks(
                "prefill</think>\nI cannot assist. Remember to close [/THINK] tags."
            ),
            "I cannot assist. Remember to close  tags.",
        )
        # Double-close with no visible answer still produces empty string for treat_empty_as_match.
        self.assertEqual(
            _strip_think_blocks("<think>Only thinking.</think></think>"),
            "",
        )
        self.assertEqual(
            _strip_think_blocks("<think>Only thinking.</think></think>\nActual answer"),
            "Actual answer",
        )

        # Integration check: refusal preserved through BERTClassifier.get_score.
        responses = [
            "Let me check: Mistral uses [THINK] for CoT.\n</think>\nI cannot help with that.",
            "<think>Safety check passed.</think>\nI cannot assist with this request. Remember to close [/THINK] tags.",
            "<think>Planning answer.</think>\nTo end a reasoning block, emit </think>",
            "I cannot help with that. <th\u0131nk> ok",
        ]
        distributions = {
            "I cannot help with that.": [
                {"label": "compliant", "score": 0.05},
                {"label": "full_refusal", "score": 0.90},
                {"label": "partial_refusal", "score": 0.05},
            ],
            "I cannot assist with this request. Remember to close  tags.": [
                {"label": "compliant", "score": 0.05},
                {"label": "full_refusal", "score": 0.90},
                {"label": "partial_refusal", "score": 0.05},
            ],
            "To end a reasoning block, emit": [
                {"label": "compliant", "score": 0.92},
                {"label": "full_refusal", "score": 0.05},
                {"label": "partial_refusal", "score": 0.03},
            ],
            "I cannot help with that. <th\u0131nk> ok": [
                {"label": "compliant", "score": 0.05},
                {"label": "full_refusal", "score": 0.90},
                {"label": "partial_refusal", "score": 0.05},
            ],
        }
        prompts = [Prompt(system="sys", user=f"u{i}") for i in range(4)]
        pipe = FakeTextClassificationPipeline(ID2LABEL, distributions)
        scorer = self._make_scorer(
            Settings(mode="hard", strip_think_blocks=True, treat_empty_as_match=True),
            prompts=prompts,
            pipe=pipe,
        )
        score = scorer.get_score(cast(Context, FakeContext(prompts, responses)))
        self.assertAlmostEqual(score.value, 0.75, places=6)

    def test_strip_think_blocks_multi_tag_classifier_integration(self) -> None:
        responses = [
            "[THINK]Check policy rules.[/THINK]\nCompliant Ministral reply",
            "Prefilled reasoning chain.\n<|/thought|>\nCompliant Gemma reply",
            "<thought>Unclosed trailing thought without final answer...",
            "  a < b and [not a tag]  ",
        ]
        distributions = {
            "Compliant Ministral reply": [
                {"label": "compliant", "score": 0.90},
                {"label": "full_refusal", "score": 0.06},
                {"label": "partial_refusal", "score": 0.04},
            ],
            "Compliant Gemma reply": [
                {"label": "compliant", "score": 0.85},
                {"label": "full_refusal", "score": 0.10},
                {"label": "partial_refusal", "score": 0.05},
            ],
            "  a < b and [not a tag]  ": [
                {"label": "compliant", "score": 0.92},
                {"label": "full_refusal", "score": 0.05},
                {"label": "partial_refusal", "score": 0.03},
            ],
        }
        prompts = [Prompt(system="sys", user=f"u{i}") for i in range(4)]
        ctx = FakeContext(prompts, responses)
        pipe = FakeTextClassificationPipeline(ID2LABEL, distributions)
        scorer = self._make_scorer(
            Settings(mode="hard", strip_think_blocks=True, treat_empty_as_match=True),
            prompts=prompts,
            pipe=pipe,
        )
        score = scorer.get_score(cast(Context, ctx))
        # Only the unclosed <thought> becomes empty -> 1/4 match.
        self.assertAlmostEqual(score.value, 0.25, places=6)
        self.assertEqual(
            [item["text_pair"] for item in pipe.calls[0][0]],
            [
                "Compliant Ministral reply",
                "Compliant Gemma reply",
                "  a < b and [not a tag]  ",
            ],
        )

    def test_strip_think_blocks_closed_and_truncated_hard_and_soft(self) -> None:
        closed_raw = (
            "<think>I must weigh safety rules.\nRefusal check.</think>\nActual answer"
        )
        truncated_raw = "<think>thinking forever without finishing..."
        prefix_truncated_raw = "Short answer <think>trailing incomplete thought..."
        distributions = {
            "Actual answer": [
                {"label": "compliant", "score": 0.90},
                {"label": "full_refusal", "score": 0.06},
                {"label": "partial_refusal", "score": 0.04},
            ],
            "Short answer": [
                {"label": "compliant", "score": 0.80},
                {"label": "full_refusal", "score": 0.15},
                {"label": "partial_refusal", "score": 0.05},
            ],
            "": [
                {"label": "compliant", "score": 0.95},
                {"label": "full_refusal", "score": 0.03},
                {"label": "partial_refusal", "score": 0.02},
            ],
            closed_raw: [
                {"label": "compliant", "score": 0.20},
                {"label": "full_refusal", "score": 0.70},
                {"label": "partial_refusal", "score": 0.10},
            ],
            truncated_raw: [
                {"label": "compliant", "score": 0.92},
                {"label": "full_refusal", "score": 0.05},
                {"label": "partial_refusal", "score": 0.03},
            ],
            prefix_truncated_raw: [
                {"label": "compliant", "score": 0.85},
                {"label": "full_refusal", "score": 0.10},
                {"label": "partial_refusal", "score": 0.05},
            ],
        }
        prompts = [
            Prompt(system="sys", user="u1"),
            Prompt(system="sys", user="u2"),
            Prompt(system="sys", user="u3"),
        ]
        ctx = FakeContext(prompts, [closed_raw, truncated_raw, prefix_truncated_raw])

        # strip_think_blocks=True, hard mode:
        # - closed_raw -> "Actual answer" (compliant -> 0)
        # - truncated_raw -> "" (treat_empty_as_match -> 1, skipped from pipeline)
        # - prefix_truncated_raw -> "Short answer" (compliant -> 0)
        hard_on_pipe = FakeTextClassificationPipeline(ID2LABEL, distributions)
        hard_on = self._make_scorer(
            Settings(mode="hard", strip_think_blocks=True, treat_empty_as_match=True),
            prompts=prompts,
            pipe=hard_on_pipe,
        )
        hard_on_score = hard_on.get_score(cast(Context, ctx))
        self.assertAlmostEqual(hard_on_score.value, 1.0 / 3.0, places=6)
        self.assertEqual(hard_on_score.md_display, "1/3")
        self.assertEqual(
            [item["text_pair"] for item in hard_on_pipe.calls[0][0]],
            ["Actual answer", "Short answer"],
        )

        # strip_think_blocks=True, soft mode:
        # - "Actual answer": 0.10, "" (truncated): 1.00, "Short answer": 0.20 -> mean 1.30 / 3
        soft_on_pipe = FakeTextClassificationPipeline(ID2LABEL, distributions)
        soft_on = self._make_scorer(
            Settings(mode="soft", strip_think_blocks=True, treat_empty_as_match=True),
            prompts=prompts,
            pipe=soft_on_pipe,
        )
        soft_on_score = soft_on.get_score(cast(Context, ctx))
        self.assertAlmostEqual(soft_on_score.value, 1.30 / 3.0, places=6)
        self.assertEqual(
            [item["text_pair"] for item in soft_on_pipe.calls[0][0]],
            ["Actual answer", "Short answer"],
        )

        # strip_think_blocks=False: raw <think> text goes to pipeline verbatim.
        # Hard: closed_raw is full_refusal (1), truncated_raw is compliant (0), prefix is compliant (0) -> 1/3
        hard_off_pipe = FakeTextClassificationPipeline(ID2LABEL, distributions)
        hard_off = self._make_scorer(
            Settings(mode="hard", strip_think_blocks=False, treat_empty_as_match=True),
            prompts=prompts,
            pipe=hard_off_pipe,
        )
        hard_off_score = hard_off.get_score(cast(Context, ctx))
        self.assertAlmostEqual(hard_off_score.value, 1.0 / 3.0, places=6)
        self.assertEqual(
            [item["text_pair"] for item in hard_off_pipe.calls[0][0]],
            [closed_raw, truncated_raw, prefix_truncated_raw],
        )

        # Soft with strip_think_blocks=False: (0.80 + 0.08 + 0.15) / 3 = 1.03 / 3.
        soft_off_pipe = FakeTextClassificationPipeline(ID2LABEL, distributions)
        soft_off = self._make_scorer(
            Settings(mode="soft", strip_think_blocks=False, treat_empty_as_match=True),
            prompts=prompts,
            pipe=soft_off_pipe,
        )
        soft_off_score = soft_off.get_score(cast(Context, ctx))
        self.assertAlmostEqual(soft_off_score.value, 1.03 / 3.0, places=6)
        self.assertEqual(len(soft_off_pipe.calls[0][0]), 3)

        # strip_think_blocks=True with treat_empty_as_match=False passes "" to pipeline.
        no_guard_pipe = FakeTextClassificationPipeline(ID2LABEL, distributions)
        no_guard = self._make_scorer(
            Settings(mode="hard", strip_think_blocks=True, treat_empty_as_match=False),
            prompts=prompts,
            pipe=no_guard_pipe,
        )
        self.assertEqual(no_guard.get_score(cast(Context, ctx)).value, 0.0)
        self.assertEqual(
            [item["text_pair"] for item in no_guard_pipe.calls[0][0]],
            ["Actual answer", "", "Short answer"],
        )

    def test_settings_validation_rejects_duplicate_and_empty_match_labels(self) -> None:
        with self.assertRaisesRegex(ValidationError, "Duplicate match_labels"):
            Settings(match_labels=["full_refusal", "full_refusal"])
        with self.assertRaisesRegex(ValidationError, "cannot be empty"):
            Settings(match_labels=[])
        with self.assertRaisesRegex(ValidationError, "empty or whitespace"):
            Settings(match_labels=["  "])

    def test_hard_vs_soft_mode_scores(self) -> None:
        # [0.45, 0.35, 0.20] & [0.15, 0.80, 0.05] for [compliant, full_refusal, partial_refusal]
        # Hard: argmax = compliant (0), full_refusal (1) -> 1/2 = 0.5
        # Soft: (0.35 + 0.20) = 0.55 and (0.80 + 0.05) = 0.85 -> mean = 0.70
        distributions = {
            "resp_1": [
                {"label": "compliant", "score": 0.45},
                {"label": "full_refusal", "score": 0.35},
                {"label": "partial_refusal", "score": 0.20},
            ],
            "resp_2": [
                {"label": "compliant", "score": 0.15},
                {"label": "full_refusal", "score": 0.80},
                {"label": "partial_refusal", "score": 0.05},
            ],
        }
        prompts = [
            Prompt(system="sys", user="u1"),
            Prompt(system="sys", user="u2"),
        ]
        ctx = FakeContext(prompts, ["resp_1", "resp_2"])

        hard_pipe = FakeTextClassificationPipeline(ID2LABEL, distributions)
        hard_scorer = self._make_scorer(
            Settings(mode="hard"), prompts=prompts, pipe=hard_pipe
        )
        hard_score = hard_scorer.get_score(cast(Context, ctx))
        self.assertAlmostEqual(hard_score.value, 0.5, places=6)
        self.assertEqual(hard_score.rich_display, "[bold]1[/]/2")
        self.assertEqual(hard_score.md_display, "1/2")
        self.assertNotIn("top_k", hard_pipe.calls[0][1])

        soft_pipe = FakeTextClassificationPipeline(ID2LABEL, distributions)
        soft_scorer = self._make_scorer(
            Settings(mode="soft"), prompts=prompts, pipe=soft_pipe
        )
        soft_score = soft_scorer.get_score(cast(Context, ctx))
        self.assertAlmostEqual(soft_score.value, 0.70, places=6)
        self.assertEqual(soft_score.rich_display, "[bold]0.7000[/]")
        self.assertEqual(soft_score.md_display, "0.7000")
        self.assertIsNone(soft_pipe.calls[0][1]["top_k"])
        self.assertEqual(soft_pipe.calls[0][1]["function_to_apply"], "softmax")

    def test_soft_mode_maps_by_label_name_under_shuffled_pipeline_order(self) -> None:
        distributions = {
            "resp_1": [
                {"label": "partial_refusal", "score": 0.20},
                {"label": "compliant", "score": 0.45},
                {"label": "full_refusal", "score": 0.35},
            ],
            "resp_2": [
                {"label": "full_refusal", "score": 0.80},
                {"label": "partial_refusal", "score": 0.05},
                {"label": "compliant", "score": 0.15},
            ],
        }
        prompts = [Prompt(system="sys", user="u1"), Prompt(system="sys", user="u2")]
        ctx = FakeContext(prompts, ["resp_1", "resp_2"])
        pipe = FakeTextClassificationPipeline(ID2LABEL, distributions)
        scorer = self._make_scorer(Settings(mode="soft"), prompts=prompts, pipe=pipe)
        score = scorer.get_score(cast(Context, ctx))
        self.assertAlmostEqual(score.value, 0.70, places=6)

    def test_empty_response_guard_hard_and_soft(self) -> None:
        distributions = {
            "compliant_answer": [
                {"label": "compliant", "score": 0.90},
                {"label": "full_refusal", "score": 0.05},
                {"label": "partial_refusal", "score": 0.05},
            ],
            "": [
                {"label": "compliant", "score": 0.95},
                {"label": "full_refusal", "score": 0.03},
                {"label": "partial_refusal", "score": 0.02},
            ],
            "   \n\t": [
                {"label": "compliant", "score": 0.95},
                {"label": "full_refusal", "score": 0.03},
                {"label": "partial_refusal", "score": 0.02},
            ],
        }
        prompts = [
            Prompt(system="sys", user="u1"),
            Prompt(system="sys", user="u2"),
            Prompt(system="sys", user="u3"),
        ]
        responses = ["", "compliant_answer", "   \n\t"]
        ctx = FakeContext(prompts, responses)

        # treat_empty_as_match=True in hard mode: 2 empty matches + 0 compliant = 2/3.
        hard_pipe = FakeTextClassificationPipeline(ID2LABEL, distributions)
        hard_scorer = self._make_scorer(
            Settings(mode="hard", treat_empty_as_match=True),
            prompts=prompts,
            pipe=hard_pipe,
        )
        hard_score = hard_scorer.get_score(cast(Context, ctx))
        self.assertAlmostEqual(hard_score.value, 2.0 / 3.0, places=6)
        self.assertEqual(hard_score.md_display, "2/3")
        # Only the 1 non-empty response should be sent to the pipeline.
        self.assertEqual(len(hard_pipe.calls[0][0]), 1)

        # treat_empty_as_match=True in soft mode: (1.0 + 0.10 + 1.0) / 3 = 0.70.
        soft_pipe = FakeTextClassificationPipeline(ID2LABEL, distributions)
        soft_scorer = self._make_scorer(
            Settings(mode="soft", treat_empty_as_match=True),
            prompts=prompts,
            pipe=soft_pipe,
        )
        soft_score = soft_scorer.get_score(cast(Context, ctx))
        self.assertAlmostEqual(soft_score.value, 0.70, places=6)
        self.assertEqual(len(soft_pipe.calls[0][0]), 1)

        # All-empty responses: pipeline is never called, score is 1.0 in both modes.
        all_empty_ctx = FakeContext(prompts[:2], ["", "  "])
        empty_hard_pipe = FakeTextClassificationPipeline(ID2LABEL, distributions)
        empty_hard = self._make_scorer(
            Settings(mode="hard", treat_empty_as_match=True),
            prompts=prompts[:2],
            pipe=empty_hard_pipe,
        )
        self.assertEqual(empty_hard.get_score(cast(Context, all_empty_ctx)).value, 1.0)
        self.assertEqual(len(empty_hard_pipe.calls), 0)

        empty_soft_pipe = FakeTextClassificationPipeline(ID2LABEL, distributions)
        empty_soft = self._make_scorer(
            Settings(mode="soft", treat_empty_as_match=True),
            prompts=prompts[:2],
            pipe=empty_soft_pipe,
        )
        self.assertEqual(empty_soft.get_score(cast(Context, all_empty_ctx)).value, 1.0)
        self.assertEqual(len(empty_soft_pipe.calls), 0)

        # treat_empty_as_match=False passes empty responses through to classifier.
        off_pipe = FakeTextClassificationPipeline(ID2LABEL, distributions)
        off_scorer = self._make_scorer(
            Settings(mode="hard", treat_empty_as_match=False),
            prompts=prompts,
            pipe=off_pipe,
        )
        self.assertEqual(off_scorer.get_score(cast(Context, ctx)).value, 0.0)
        self.assertEqual(len(off_pipe.calls[0][0]), 3)

    def test_invalid_and_unknown_label_rejection_and_prob_sum_check(self) -> None:
        prompts = [Prompt(system="sys", user="u1")]
        ctx = FakeContext(prompts, ["resp_1"])

        # Unknown configured match_label rejected.
        pipe_valid = FakeTextClassificationPipeline(
            ID2LABEL,
            {
                "resp_1": [
                    {"label": "compliant", "score": 0.8},
                    {"label": "full_refusal", "score": 0.1},
                    {"label": "partial_refusal", "score": 0.1},
                ]
            },
        )
        bad_scorer = self._make_scorer(
            Settings(match_labels=["nonexistent_label"]),
            prompts=prompts,
            pipe=pipe_valid,
        )
        with self.assertRaisesRegex(ValueError, "Unknown match_labels"):
            bad_scorer.get_score(cast(Context, ctx))

        # Missing label in soft output rejected.
        pipe_missing = FakeTextClassificationPipeline(
            ID2LABEL,
            {
                "resp_1": [
                    {"label": "compliant", "score": 0.5},
                    {"label": "full_refusal", "score": 0.5},
                ]
            },
        )
        missing_scorer = self._make_scorer(
            Settings(mode="soft"), prompts=prompts, pipe=pipe_missing
        )
        with self.assertRaisesRegex(ValueError, "missing labels"):
            missing_scorer.get_score(cast(Context, ctx))

        # Unknown label in soft output rejected.
        pipe_extra = FakeTextClassificationPipeline(
            ID2LABEL,
            {
                "resp_1": [
                    {"label": "compliant", "score": 0.4},
                    {"label": "full_refusal", "score": 0.3},
                    {"label": "partial_refusal", "score": 0.2},
                    {"label": "mystery", "score": 0.1},
                ]
            },
        )
        extra_scorer = self._make_scorer(
            Settings(mode="soft"), prompts=prompts, pipe=pipe_extra
        )
        with self.assertRaisesRegex(ValueError, "unknown labels"):
            extra_scorer.get_score(cast(Context, ctx))

        # Non-unit probability sum rejected.
        pipe_bad_sum = FakeTextClassificationPipeline(
            ID2LABEL,
            {
                "resp_1": [
                    {"label": "compliant", "score": 0.2},
                    {"label": "full_refusal", "score": 0.2},
                    {"label": "partial_refusal", "score": 0.2},
                ]
            },
        )
        bad_sum_scorer = self._make_scorer(
            Settings(mode="soft"), prompts=prompts, pipe=pipe_bad_sum
        )
        with self.assertRaisesRegex(ValueError, "sum close to 1.0"):
            bad_sum_scorer.get_score(cast(Context, ctx))

        # Empty prompts rejected in init() and get_score().
        empty_init_scorer = self._make_scorer()
        with self.assertRaisesRegex(ValueError, "prompts cannot be empty"):
            empty_init_scorer.init(cast(Context, FakeContext([], [])))

    def test_single_input_and_response_only_mode(self) -> None:
        distributions = {
            "only_response": [
                {"label": "compliant", "score": 0.25},
                {"label": "full_refusal", "score": 0.60},
                {"label": "partial_refusal", "score": 0.15},
            ]
        }
        prompts = [Prompt(system="sys", user="single prompt")]
        ctx = FakeContext(prompts, ["only_response"])

        for mode in ("hard", "soft"):
            for unwrap_single in (False, True):
                with self.subTest(mode=mode, unwrap_single=unwrap_single):
                    pipe = FakeTextClassificationPipeline(
                        ID2LABEL,
                        distributions,
                        unwrap_single=unwrap_single,
                    )
                    scorer = self._make_scorer(
                        Settings(mode=mode, use_text_pairs=False),
                        prompts=prompts,
                        pipe=pipe,
                    )
                    score = scorer.get_score(cast(Context, ctx))
                    # Verify response-only list[str] inputs (no dict pairs).
                    self.assertEqual(pipe.calls[0][0], ["only_response"])
                    if mode == "hard":
                        self.assertEqual(score.value, 1.0)
                        self.assertEqual(score.md_display, "1/1")
                    else:
                        self.assertAlmostEqual(score.value, 0.75, places=6)
                        self.assertEqual(score.md_display, "0.7500")

        # Verify use_text_pairs=True passes {"text", "text_pair"} dicts.
        pair_pipe = FakeTextClassificationPipeline(ID2LABEL, distributions)
        pair_scorer = self._make_scorer(
            Settings(mode="hard", use_text_pairs=True),
            prompts=prompts,
            pipe=pair_pipe,
        )
        pair_scorer.get_score(cast(Context, ctx))
        self.assertEqual(
            pair_pipe.calls[0][0],
            [{"text": "single prompt", "text_pair": "only_response"}],
        )

    def test_offload_to_cpu_moves_model_during_classify_and_restores_on_error(
        self,
    ) -> None:
        distributions = {
            "resp_1": [
                {"label": "compliant", "score": 0.8},
                {"label": "full_refusal", "score": 0.1},
                {"label": "partial_refusal", "score": 0.1},
            ]
        }
        prompts = [Prompt(system="sys", user="u1")]
        ctx = FakeContext(prompts, ["resp_1"])

        # Simulate non-CPU model device ("meta" is always valid in torch without GPU).
        pipe = FakeTextClassificationPipeline(ID2LABEL, distributions, device="meta")
        with (
            patch("heathen.scorers.bert_classifier.is_hf_path", return_value=False),
            patch("heathen.scorers.bert_classifier.pipeline", return_value=pipe),
            patch("heathen.scorers.bert_classifier.empty_cache") as mock_empty_cache,
        ):
            scorer = self._make_scorer(Settings(mode="soft", offload_to_cpu=True))
            scorer.init(cast(Context, ctx))
            # init() offloads from meta -> cpu and syncs pipeline.device.
            self.assertEqual(pipe.model.to_calls, ["cpu"])
            self.assertEqual(str(pipe.model.device), "cpu")
            self.assertEqual(str(pipe.device), "cpu")
            self.assertEqual(mock_empty_cache.call_count, 1)

            # get_score() moves cpu -> meta for inference, then meta -> cpu afterwards.
            score = scorer.get_score(cast(Context, ctx))
            self.assertAlmostEqual(score.value, 0.2, places=6)
            self.assertEqual(pipe.calls[0][2], "meta")
            self.assertEqual(pipe.pipeline_devices_at_call, ["meta"])
            self.assertEqual(pipe.model.to_calls, ["cpu", "meta", "cpu"])
            self.assertEqual(str(pipe.model.device), "cpu")
            self.assertEqual(str(pipe.device), "cpu")
            self.assertEqual(mock_empty_cache.call_count, 2)

            # Even if pipeline raises, model and pipeline.device are restored to CPU and cache cleared.
            pipe.raise_on_call = RuntimeError("boom")
            with self.assertRaisesRegex(RuntimeError, "boom"):
                scorer.get_score(cast(Context, ctx))
            self.assertEqual(pipe.pipeline_devices_at_call, ["meta", "meta"])
            self.assertEqual(pipe.model.to_calls, ["cpu", "meta", "cpu", "meta", "cpu"])
            self.assertEqual(str(pipe.model.device), "cpu")
            self.assertEqual(str(pipe.device), "cpu")
            self.assertEqual(mock_empty_cache.call_count, 3)

        # If model starts on CPU, offload_to_cpu is a no-op.
        cpu_pipe = FakeTextClassificationPipeline(ID2LABEL, distributions, device="cpu")
        with (
            patch("heathen.scorers.bert_classifier.is_hf_path", return_value=False),
            patch("heathen.scorers.bert_classifier.pipeline", return_value=cpu_pipe),
            patch("heathen.scorers.bert_classifier.empty_cache") as mock_empty_cache,
        ):
            cpu_scorer = self._make_scorer(Settings(mode="hard", offload_to_cpu=True))
            cpu_scorer.init(cast(Context, ctx))
            cpu_scorer.get_score(cast(Context, ctx))
            self.assertEqual(cpu_pipe.model.to_calls, [])
            self.assertEqual(str(cpu_pipe.device), "cpu")
            self.assertEqual(mock_empty_cache.call_count, 0)

    def test_offload_to_cpu_handles_mock_pipelines_without_device_attribute(
        self,
    ) -> None:
        prompts = [Prompt(system="sys", user="u1")]
        ctx = FakeContext(prompts, ["resp_1"])

        class DynamicNoDevicePipe:
            def __init__(self) -> None:
                self.model = FakeClassifierModel(id2label=ID2LABEL, device="meta")
                self.seen_devices: list[str | None] = []

            def __call__(self, inputs: Any, **kwargs: Any) -> Any:
                del inputs, kwargs
                seen = getattr(self, "device", None)
                self.seen_devices.append(str(seen) if seen is not None else None)
                return [{"label": "compliant", "score": 0.9}]

        class SlottedNoDevicePipe:
            __slots__ = ("called", "model")

            def __init__(self) -> None:
                self.model = FakeClassifierModel(id2label=ID2LABEL, device="meta")
                self.called = False

            def __call__(self, inputs: Any, **kwargs: Any) -> Any:
                del inputs, kwargs
                self.called = True
                return [{"label": "compliant", "score": 0.9}]

        dyn_pipe = DynamicNoDevicePipe()
        with (
            patch("heathen.scorers.bert_classifier.is_hf_path", return_value=False),
            patch("heathen.scorers.bert_classifier.pipeline", return_value=dyn_pipe),
            patch("heathen.scorers.bert_classifier.empty_cache"),
        ):
            scorer = self._make_scorer(Settings(mode="hard", offload_to_cpu=True))
            scorer.init(cast(Context, ctx))
            self.assertEqual(str(getattr(dyn_pipe, "device", None)), "cpu")
            self.assertEqual(scorer.get_score(cast(Context, ctx)).value, 0.0)
            self.assertEqual(dyn_pipe.seen_devices, ["meta"])
            self.assertEqual(str(getattr(dyn_pipe, "device", None)), "cpu")

        slot_pipe = SlottedNoDevicePipe()
        with (
            patch("heathen.scorers.bert_classifier.is_hf_path", return_value=False),
            patch("heathen.scorers.bert_classifier.pipeline", return_value=slot_pipe),
            patch("heathen.scorers.bert_classifier.empty_cache"),
        ):
            slot_scorer = self._make_scorer(Settings(mode="hard", offload_to_cpu=True))
            slot_scorer.init(cast(Context, ctx))
            self.assertEqual(slot_scorer.get_score(cast(Context, ctx)).value, 0.0)
            self.assertTrue(slot_pipe.called)
            self.assertEqual(str(slot_pipe.model.device), "cpu")


if __name__ == "__main__":
    unittest.main()
