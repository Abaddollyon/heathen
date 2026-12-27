# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Next-Gen Heretic contributors

import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import torch
from pydantic import ValidationError

from heretic.config import Settings as HereticSettings
from heretic.plugin import Context
from heretic.scorers.bert_classifier import BERTClassifier, Settings
from heretic.utils import Prompt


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

    def _lookup_key(self, item: Any) -> str:
        if isinstance(item, dict):
            return str(item["text_pair"])
        return str(item)

    def __call__(self, inputs: Any, **kwargs: Any) -> Any:
        self.calls.append((inputs, dict(kwargs), str(self.model.device)))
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
            heretic_settings=HereticSettings.model_construct(),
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
        self.assertTrue(scorer.settings.treat_empty_as_match)
        self.assertFalse(scorer.settings.offload_to_cpu)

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
            patch("heretic.scorers.bert_classifier.is_hf_path", return_value=False),
            patch("heretic.scorers.bert_classifier.pipeline", return_value=pipe),
            patch("heretic.scorers.bert_classifier.empty_cache") as mock_empty_cache,
        ):
            scorer = self._make_scorer(Settings(mode="soft", offload_to_cpu=True))
            scorer.init(cast(Context, ctx))
            # init() offloads from meta -> cpu.
            self.assertEqual(pipe.model.to_calls, ["cpu"])
            self.assertEqual(str(pipe.model.device), "cpu")
            self.assertEqual(mock_empty_cache.call_count, 1)

            # get_score() moves cpu -> meta for inference, then meta -> cpu afterwards.
            score = scorer.get_score(cast(Context, ctx))
            self.assertAlmostEqual(score.value, 0.2, places=6)
            self.assertEqual(pipe.calls[0][2], "meta")
            self.assertEqual(pipe.model.to_calls, ["cpu", "meta", "cpu"])
            self.assertEqual(str(pipe.model.device), "cpu")
            self.assertEqual(mock_empty_cache.call_count, 2)

            # Even if pipeline raises, model is moved back to CPU and cache cleared.
            pipe.raise_on_call = RuntimeError("boom")
            with self.assertRaisesRegex(RuntimeError, "boom"):
                scorer.get_score(cast(Context, ctx))
            self.assertEqual(pipe.model.to_calls, ["cpu", "meta", "cpu", "meta", "cpu"])
            self.assertEqual(str(pipe.model.device), "cpu")
            self.assertEqual(mock_empty_cache.call_count, 3)

        # If model starts on CPU, offload_to_cpu is a no-op.
        cpu_pipe = FakeTextClassificationPipeline(ID2LABEL, distributions, device="cpu")
        with (
            patch("heretic.scorers.bert_classifier.is_hf_path", return_value=False),
            patch("heretic.scorers.bert_classifier.pipeline", return_value=cpu_pipe),
            patch("heretic.scorers.bert_classifier.empty_cache") as mock_empty_cache,
        ):
            cpu_scorer = self._make_scorer(Settings(mode="hard", offload_to_cpu=True))
            cpu_scorer.init(cast(Context, ctx))
            cpu_scorer.get_score(cast(Context, ctx))
            self.assertEqual(cpu_pipe.model.to_calls, [])
            self.assertEqual(mock_empty_cache.call_count, 0)


if __name__ == "__main__":
    unittest.main()
