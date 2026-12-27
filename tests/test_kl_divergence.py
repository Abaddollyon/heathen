# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Next-Gen Heretic contributors

import unittest
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor

from heretic.config import Settings as HereticSettings
from heretic.config import SingleDatasetSpecification
from heretic.plugin import Context
from heretic.scorers.kl_divergence import KLDivergence, Settings
from heretic.utils import Prompt


class FakeKLContext:
    def __init__(self, prompts: list[Prompt], logits_sequence: list[Tensor]) -> None:
        self._prompts = prompts
        self._logits_sequence = list(logits_sequence)
        self.load_calls = 0
        self.logits_calls = 0

    def load_prompts(self, specification: object) -> list[Prompt]:
        self.load_calls += 1
        return list(self._prompts)

    def get_logits(self, prompts: list[Prompt]) -> Tensor:
        idx = self.logits_calls
        self.logits_calls += 1
        return self._logits_sequence[idx]


class KLDivergenceTests(unittest.TestCase):
    def _make_scorer(self, settings: Settings | None = None) -> KLDivergence:
        return KLDivergence(
            heretic_settings=HereticSettings.model_construct(),
            settings=settings or Settings(),
        )

    def test_contract_and_metadata(self) -> None:
        KLDivergence.validate_contract()
        scorer = self._make_scorer()
        self.assertTrue(scorer.reproducible)
        self.assertEqual(scorer.cost_tier, 0)
        self.assertEqual(scorer.score_name, "KL divergence")
        self.assertEqual(
            scorer.settings.prompts,
            SingleDatasetSpecification(
                dataset="mlabonne/harmless_alpaca",
                split="test[:100]",
                column="text",
            ),
        )

    def test_baseline_score_is_zero_by_definition(self) -> None:
        scorer = self._make_scorer()
        ctx = FakeKLContext([], [])
        baseline = scorer.get_baseline_score(cast(Context, ctx))
        self.assertEqual(baseline.value, 0.0)
        self.assertEqual(baseline.rich_display, "[bold]0[/] [italic](by definition)[/]")
        self.assertEqual(baseline.md_display, "0 *(by definition)*")
        self.assertEqual(ctx.logits_calls, 0)

    def test_rejects_empty_prompts(self) -> None:
        scorer = self._make_scorer()
        ctx = FakeKLContext([], [])
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            scorer.init(cast(Context, ctx))

    def test_asymmetric_forward_kl_exact_value(self) -> None:
        # P = (0.8, 0.2), Q = (0.5, 0.5)
        # Forward KL(P || Q) = 0.8 * ln(0.8 / 0.5) + 0.2 * ln(0.2 / 0.5) = 0.192744757...
        # Reverse KL(Q || P) = 0.5 * ln(0.5 / 0.8) + 0.5 * ln(0.5 / 0.2) = 0.223143551...
        p_logits = torch.log(torch.tensor([[0.8, 0.2]], dtype=torch.float32))
        q_logits = torch.log(torch.tensor([[0.5, 0.5]], dtype=torch.float32))

        prompts = [Prompt(system="sys", user="hello")]
        ctx = FakeKLContext(prompts, [p_logits, q_logits])
        scorer = self._make_scorer()
        scorer.init(cast(Context, ctx))
        score = scorer.get_score(cast(Context, ctx))

        self.assertAlmostEqual(score.value, 0.192744757, places=6)
        self.assertEqual(score.rich_display, "[bold]0.1927[/]")
        self.assertEqual(score.md_display, "0.1927")

        # Swap P and Q to confirm asymmetry (forward KL, not reverse KL).
        ctx_rev = FakeKLContext(prompts, [q_logits, p_logits])
        scorer_rev = self._make_scorer()
        scorer_rev.init(cast(Context, ctx_rev))
        score_rev = scorer_rev.get_score(cast(Context, ctx_rev))
        self.assertAlmostEqual(score_rev.value, 0.223143551, places=6)
        self.assertNotAlmostEqual(score.value, score_rev.value, places=3)

    def test_fp16_and_bf16_upcast_accuracy(self) -> None:
        generator = torch.Generator().manual_seed(1234)
        base_f32 = (
            torch.randn((16, 16384), generator=generator, dtype=torch.float32) * 2.0
        )
        delta_f32 = (
            torch.randn((16, 16384), generator=generator, dtype=torch.float32) * 0.05
        )
        prompts = [Prompt(system="sys", user=f"p{i}") for i in range(16)]

        for low_dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=low_dtype):
                base_low = base_f32.to(low_dtype)
                cand_low = (base_f32 + delta_f32).to(low_dtype)

                exact_f64 = F.kl_div(
                    F.log_softmax(cand_low.double(), dim=-1),
                    F.log_softmax(base_low.double(), dim=-1),
                    reduction="batchmean",
                    log_target=True,
                ).item()

                naive_low = F.kl_div(
                    F.log_softmax(cand_low, dim=-1),
                    F.log_softmax(base_low, dim=-1),
                    reduction="batchmean",
                    log_target=True,
                ).item()

                ctx = FakeKLContext(prompts, [base_low, cand_low])
                scorer = self._make_scorer()
                scorer.init(cast(Context, ctx))
                score = scorer.get_score(cast(Context, ctx))

                # Upcast FP32 computation stays close to exact FP64 reference.
                self.assertAlmostEqual(score.value, exact_f64, places=5)
                # Confirm bf16/fp16 naive calculation would have had far worse error.
                self.assertLess(
                    abs(score.value - exact_f64),
                    abs(naive_low - exact_f64),
                )

    def test_identical_low_precision_logits_yield_zero(self) -> None:
        prompts = [Prompt(system="sys", user=f"p{i}") for i in range(4)]
        base = torch.randn((4, 256), dtype=torch.bfloat16)
        ctx = FakeKLContext(prompts, [base, base.clone()])
        scorer = self._make_scorer()
        scorer.init(cast(Context, ctx))
        score = scorer.get_score(cast(Context, ctx))
        self.assertEqual(score.value, 0.0)


if __name__ == "__main__":
    unittest.main()
