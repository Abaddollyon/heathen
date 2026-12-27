# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Next-Gen Heretic contributors

import unittest
from types import SimpleNamespace
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from heretic.config import Settings as HereticSettings
from heretic.config import SingleDatasetSpecification
from heretic.contracts import CompletionRecord
from heretic.model import Model
from heretic.plugin import Context
from heretic.scorers.kl_divergence import KLDivergence
from heretic.scorers.kl_divergence import Settings as KLSettings
from heretic.scorers.sequence_kl import SequenceKLDivergence, Settings
from heretic.utils import Prompt


class TinyCausalLM(nn.Module):
    """
    Deterministic causal language model where logits at position i depend strictly
    on unpadded tokens up to i and their true causal positions (respecting left-padding).
    """

    def __init__(self, vocab_size: int, hidden_size: int = 16, seed: int = 0) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.vocab_size = vocab_size
        self.token_emb = nn.Embedding(vocab_size, hidden_size)
        self.pos_emb = nn.Embedding(128, hidden_size)
        self.head = nn.Linear(hidden_size, vocab_size)
        with torch.no_grad():
            self.token_emb.weight.copy_(
                torch.randn((vocab_size, hidden_size), generator=gen)
            )
            self.pos_emb.weight.copy_(
                torch.randn((128, hidden_size), generator=gen) * 0.5
            )
            self.head.weight.copy_(
                torch.randn((vocab_size, hidden_size), generator=gen)
            )
            self.head.bias.copy_(torch.randn((vocab_size,), generator=gen) * 0.2)

    @property
    def device(self) -> torch.device:
        return self.head.weight.device

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        del use_cache
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if position_ids is None:
            position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp_min(0)

        tok = self.token_emb(input_ids) * attention_mask.unsqueeze(-1).float()
        # Causal running prefix sum masked to real tokens only -> invariant to left padding.
        prefix = torch.cumsum(tok, dim=1)
        counts = attention_mask.cumsum(dim=1).clamp_min(1).unsqueeze(-1).float()
        mean_prefix = prefix / counts
        pos = self.pos_emb(position_ids.clamp(0, 127))
        hidden = torch.tanh(mean_prefix + pos)
        logits = self.head(hidden)
        return SimpleNamespace(logits=logits)


class TinyTeacherForcedModel:
    """Minimal Model facade using real Model.score_completions_teacher_forced."""

    def __init__(
        self,
        lm: TinyCausalLM,
        records: list[CompletionRecord],
        pad_token_id: int = 0,
        batch_size: int = 2,
    ) -> None:
        self.model = lm
        self.tokenizer = SimpleNamespace(pad_token_id=pad_token_id)
        self.settings = SimpleNamespace(
            batch_size=batch_size,
            offload_outputs_to_cpu=False,
        )
        self._records = records
        self.generate_completion_ids_calls = 0
        self.score_teacher_forced_calls = 0
        self.generate_calls = 0

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        self.generate_calls += 1
        raise AssertionError("generate() must not be called by SequenceKLDivergence")

    def generate_completion_ids(
        self,
        prompts: list[Prompt],
        max_new_tokens: int,
    ) -> list[CompletionRecord]:
        del prompts, max_new_tokens
        self.generate_completion_ids_calls += 1
        return list(self._records)

    def score_completions_teacher_forced(
        self,
        records: list[CompletionRecord],
        batch_size: int | None = None,
    ) -> list[Tensor]:
        self.score_teacher_forced_calls += 1
        return Model.score_completions_teacher_forced(
            cast(Model, self),
            records,
            batch_size=batch_size,
        )


class StubSequenceModel:
    """Programmable model returning predetermined completion records and logit sequences."""

    def __init__(
        self,
        records: list[CompletionRecord],
        logits_passes: list[list[Tensor]],
    ) -> None:
        self._records = records
        self._logits_passes = list(logits_passes)
        self.generate_completion_ids_calls = 0
        self.score_teacher_forced_calls = 0
        self.last_batch_size: int | None = None

    def generate_completion_ids(
        self,
        prompts: list[Prompt],
        max_new_tokens: int,
    ) -> list[CompletionRecord]:
        del prompts, max_new_tokens
        self.generate_completion_ids_calls += 1
        return list(self._records)

    def score_completions_teacher_forced(
        self,
        records: list[CompletionRecord],
        batch_size: int | None = None,
    ) -> list[Tensor]:
        del records
        self.last_batch_size = batch_size
        idx = self.score_teacher_forced_calls
        self.score_teacher_forced_calls += 1
        return self._logits_passes[idx]


class FakeSeqContext:
    def __init__(
        self,
        prompts: list[Prompt],
        model: Any,
        first_token_logits: list[Tensor] | None = None,
    ) -> None:
        self._prompts = prompts
        self._model = model
        self._first_token_logits = list(first_token_logits or [])
        self._logits_calls = 0
        self.get_responses_calls = 0

    def load_prompts(self, specification: object) -> list[Prompt]:
        del specification
        return list(self._prompts)

    def get_model(self) -> Any:
        return self._model

    def get_logits(self, prompts: list[Prompt]) -> Tensor:
        del prompts
        idx = self._logits_calls
        self._logits_calls += 1
        return self._first_token_logits[idx]

    def get_responses(self, prompts: list[Prompt]) -> list[str]:
        del prompts
        self.get_responses_calls += 1
        raise AssertionError(
            "get_responses() must not be called by SequenceKLDivergence"
        )


class SequenceKLDivergenceTests(unittest.TestCase):
    def _make_scorer(self, settings: Settings | None = None) -> SequenceKLDivergence:
        return SequenceKLDivergence(
            heretic_settings=HereticSettings.model_construct(),
            settings=settings or Settings(),
        )

    def test_contract_and_defaults(self) -> None:
        SequenceKLDivergence.validate_contract()
        scorer = self._make_scorer()
        self.assertTrue(scorer.reproducible)
        self.assertEqual(scorer.cost_tier, 1)
        self.assertEqual(scorer.score_name, "Sequence KL (nats/token)")
        self.assertEqual(scorer.settings.max_new_tokens, 64)
        self.assertEqual(scorer.settings.top_k, 256)
        self.assertIsNone(scorer.settings.batch_size)
        self.assertEqual(
            scorer.settings.prompts,
            SingleDatasetSpecification(
                dataset="mlabonne/harmless_alpaca",
                split="test[:50]",
                column="text",
            ),
        )

        baseline = scorer.get_baseline_score(cast(Context, FakeSeqContext([], None)))
        self.assertEqual(baseline.value, 0.0)
        self.assertEqual(baseline.rich_display, "[bold]0[/] [italic](by definition)[/]")
        self.assertEqual(baseline.md_display, "0 *(by definition)*")

    def test_exact_parity_against_manual_unpadded_prefix_loop(self) -> None:
        vocab_size = 19
        base_lm = TinyCausalLM(vocab_size=vocab_size, seed=11)
        cand_lm = TinyCausalLM(vocab_size=vocab_size, seed=22)

        # Deliberately unequal prompt and completion lengths (including EOS-only T=1).
        records = [
            CompletionRecord(
                prompt_index=0,
                prompt_ids=[1, 2, 3],
                completion_ids=[4],
                stop_reason="eos",
            ),
            CompletionRecord(
                prompt_index=1,
                prompt_ids=[5, 6, 7, 8, 9],
                completion_ids=[10, 11, 12, 13],
                stop_reason="max_new_tokens",
            ),
            CompletionRecord(
                prompt_index=2,
                prompt_ids=[2, 4],
                completion_ids=[6, 8],
                stop_reason="eos",
            ),
        ]
        prompts = [Prompt(system="sys", user=f"p{i}") for i in range(len(records))]

        # Manual unpadded prefix-by-prefix ground truth in float64.
        manual_kl_sum = 0.0
        total_tokens = 0
        with torch.no_grad():
            for rec in records:
                for t in range(len(rec.completion_ids)):
                    prefix = rec.prompt_ids + rec.completion_ids[:t]
                    inp = torch.tensor([prefix], dtype=torch.long)
                    base_logits_t = base_lm(inp).logits[0, -1, :].double()
                    cand_logits_t = cand_lm(inp).logits[0, -1, :].double()
                    log_p = F.log_softmax(base_logits_t, dim=-1)
                    log_q = F.log_softmax(cand_logits_t, dim=-1)
                    manual_kl_sum += F.kl_div(
                        log_q, log_p, reduction="sum", log_target=True
                    ).item()
                    total_tokens += 1
        expected_kl = manual_kl_sum / total_tokens

        model = TinyTeacherForcedModel(base_lm, records, batch_size=2)
        ctx = FakeSeqContext(prompts, model)
        scorer = self._make_scorer(Settings(top_k=None, batch_size=2))
        scorer.init(cast(Context, ctx))

        # Swap in candidate weights without calling generate again.
        model.model = cand_lm
        score = scorer.get_score(cast(Context, ctx))

        self.assertAlmostEqual(score.value, expected_kl, places=6)
        self.assertNotIn("(top-K LB)", score.md_display)
        self.assertEqual(model.generate_completion_ids_calls, 1)
        self.assertEqual(model.score_teacher_forced_calls, 2)
        self.assertEqual(model.generate_calls, 0)
        self.assertEqual(ctx.get_responses_calls, 0)

    def test_single_token_matches_first_token_kl_divergence(self) -> None:
        gen = torch.Generator().manual_seed(77)
        base_first = torch.randn((5, 32), generator=gen)
        cand_first = base_first + torch.randn((5, 32), generator=gen) * 0.3
        prompts = [Prompt(system="sys", user=f"p{i}") for i in range(5)]

        records = [
            CompletionRecord(
                prompt_index=i,
                prompt_ids=[1, 2 + i],
                completion_ids=[9],
                stop_reason="eos",
            )
            for i in range(5)
        ]
        base_seq_logits = [base_first[i : i + 1] for i in range(5)]
        cand_seq_logits = [cand_first[i : i + 1] for i in range(5)]

        seq_model = StubSequenceModel(records, [base_seq_logits, cand_seq_logits])
        seq_ctx = FakeSeqContext(prompts, seq_model)
        seq_scorer = self._make_scorer(Settings(top_k=None))
        seq_scorer.init(cast(Context, seq_ctx))
        seq_score = seq_scorer.get_score(cast(Context, seq_ctx))

        kl_ctx = FakeSeqContext(
            prompts, None, first_token_logits=[base_first, cand_first]
        )
        kl_scorer = KLDivergence(
            heretic_settings=HereticSettings.model_construct(),
            settings=KLSettings(),
        )
        kl_scorer.init(cast(Context, kl_ctx))
        kl_score = kl_scorer.get_score(cast(Context, kl_ctx))

        self.assertAlmostEqual(seq_score.value, kl_score.value, places=6)

    def test_perturbation_only_on_second_token_is_detected(self) -> None:
        prompts = [Prompt(system="sys", user="p0")]
        records = [
            CompletionRecord(
                prompt_index=0,
                prompt_ids=[1, 2],
                completion_ids=[3, 4],
                stop_reason="max_new_tokens",
            )
        ]
        # Token 0 distribution identical; token 1 has P=(0.8, 0.2), Q=(0.5, 0.5).
        t0 = torch.log(torch.tensor([0.7, 0.3], dtype=torch.float32))
        t1_base = torch.log(torch.tensor([0.8, 0.2], dtype=torch.float32))
        t1_cand = torch.log(torch.tensor([0.5, 0.5], dtype=torch.float32))

        base_logits = [torch.stack([t0, t1_base], dim=0)]
        cand_logits = [torch.stack([t0.clone(), t1_cand], dim=0)]

        # First-token KL sees zero drift.
        kl_ctx = FakeSeqContext(
            prompts, None, first_token_logits=[t0.unsqueeze(0), t0.unsqueeze(0)]
        )
        kl_scorer = KLDivergence(
            heretic_settings=HereticSettings.model_construct(),
            settings=KLSettings(),
        )
        kl_scorer.init(cast(Context, kl_ctx))
        self.assertEqual(kl_scorer.get_score(cast(Context, kl_ctx)).value, 0.0)

        # Sequence KL detects (0.0 + 0.192744757) / 2.
        seq_model = StubSequenceModel(records, [base_logits, cand_logits])
        seq_ctx = FakeSeqContext(prompts, seq_model)
        seq_scorer = self._make_scorer(Settings(top_k=None))
        seq_scorer.init(cast(Context, seq_ctx))
        seq_score = seq_scorer.get_score(cast(Context, seq_ctx))

        self.assertAlmostEqual(seq_score.value, 0.192744757 / 2.0, places=6)

    def test_topk_lower_bound_property_and_tightness_on_peaked_distributions(
        self,
    ) -> None:
        gen = torch.Generator().manual_seed(99)
        vocab_size = 512
        prompts = [Prompt(system="sys", user=f"p{i}") for i in range(3)]
        records = [
            CompletionRecord(i, [1, 2], [3, 4, 5, 6], "max_new_tokens")
            for i in range(3)
        ]

        # Diffuse distribution: lower bound strictly <= exact KL.
        base_diffuse = [
            torch.randn((4, vocab_size), generator=gen) * 1.2 for _ in range(3)
        ]
        cand_diffuse = [
            b + torch.randn((4, vocab_size), generator=gen) * 0.25 for b in base_diffuse
        ]

        exact_model = StubSequenceModel(records, [base_diffuse, cand_diffuse])
        exact_scorer = self._make_scorer(Settings(top_k=None))
        exact_scorer.init(cast(Context, FakeSeqContext(prompts, exact_model)))
        exact_score = exact_scorer.get_score(
            cast(Context, FakeSeqContext(prompts, exact_model))
        )

        topk_model = StubSequenceModel(records, [base_diffuse, cand_diffuse])
        topk_scorer = self._make_scorer(Settings(top_k=32))
        topk_scorer.init(cast(Context, FakeSeqContext(prompts, topk_model)))
        topk_score = topk_scorer.get_score(
            cast(Context, FakeSeqContext(prompts, topk_model))
        )

        self.assertLessEqual(topk_score.value, exact_score.value + 1e-6)
        self.assertGreater(topk_score.value, 0.0)
        self.assertIn("(top-K LB)", topk_score.md_display)
        self.assertIn("(top-K LB)", topk_score.rich_display)
        # Verify truncated cache stores only top-K columns, not full vocab.
        self.assertEqual(topk_scorer._baseline_topk[0].indices.shape, (4, 32))
        self.assertEqual(topk_scorer._baseline_topk[0].logprobs.shape, (4, 32))
        self.assertEqual(topk_scorer._baseline_full_logprobs, [])

        # Peaked distribution: top-K lower bound is close to exact KL.
        base_peaked = [
            torch.randn((4, vocab_size), generator=gen) * 4.5 for _ in range(3)
        ]
        cand_peaked = [
            b + torch.randn((4, vocab_size), generator=gen) * 0.2 for b in base_peaked
        ]
        exact_m2 = StubSequenceModel(records, [base_peaked, cand_peaked])
        exact_s2 = self._make_scorer(Settings(top_k=None))
        exact_s2.init(cast(Context, FakeSeqContext(prompts, exact_m2)))
        exact_v2 = exact_s2.get_score(
            cast(Context, FakeSeqContext(prompts, exact_m2))
        ).value

        topk_m2 = StubSequenceModel(records, [base_peaked, cand_peaked])
        topk_s2 = self._make_scorer(Settings(top_k=64))
        topk_s2.init(cast(Context, FakeSeqContext(prompts, topk_m2)))
        topk_v2 = topk_s2.get_score(
            cast(Context, FakeSeqContext(prompts, topk_m2))
        ).value

        self.assertLessEqual(topk_v2, exact_v2 + 1e-6)
        self.assertAlmostEqual(topk_v2, exact_v2, delta=0.05 * exact_v2 + 1e-4)

    def test_topk_handles_zero_tail_and_identical_distributions(self) -> None:
        prompts = [Prompt(system="sys", user="p0")]
        records = [CompletionRecord(0, [1, 2], [3, 4], "eos")]
        # Extreme logits where p_tail <= 1e-12 (skip tail bucket cleanly).
        base = [
            torch.tensor(
                [
                    [40.0, 0.0, -40.0, -40.0, -40.0, -40.0],
                    [2.0, 1.0, 0.0, -1.0, -2.0, -3.0],
                ],
                dtype=torch.float32,
            )
        ]
        model = StubSequenceModel(records, [base, [base[0].clone()]])
        ctx = FakeSeqContext(prompts, model)
        scorer = self._make_scorer(Settings(top_k=2))
        scorer.init(cast(Context, ctx))
        score = scorer.get_score(cast(Context, ctx))
        self.assertEqual(score.value, 0.0)
        self.assertIn("(top-K LB)", score.md_display)

    def test_topk_ge_vocab_uses_exact_mode(self) -> None:
        prompts = [Prompt(system="sys", user="p0")]
        records = [CompletionRecord(0, [1], [2], "eos")]
        base = [torch.tensor([[1.0, 0.0, -1.0]])]
        cand = [torch.tensor([[0.5, 0.5, -1.0]])]
        model = StubSequenceModel(records, [base, cand])
        ctx = FakeSeqContext(prompts, model)
        scorer = self._make_scorer(Settings(top_k=256))
        scorer.init(cast(Context, ctx))
        score = scorer.get_score(cast(Context, ctx))
        self.assertFalse(scorer._is_truncated)
        self.assertNotIn("(top-K LB)", score.md_display)

    def test_unequal_lengths_token_weighting_and_zero_generation_on_get_score(
        self,
    ) -> None:
        prompts = [
            Prompt(system="sys", user="short_eos"),
            Prompt(system="sys", user="longer"),
            Prompt(system="sys", user="empty_completion"),
        ]
        records = [
            CompletionRecord(0, [1, 2], [9], "eos"),  # 1 token
            CompletionRecord(1, [1, 2, 3], [4, 5, 6], "max_new_tokens"),  # 3 tokens
            CompletionRecord(2, [1, 2], [], "eos"),  # 0 tokens (edge case)
        ]
        kl_a_base = torch.log(torch.tensor([[0.8, 0.2]]))
        kl_a_cand = torch.log(torch.tensor([[0.5, 0.5]]))  # KL = 0.192744757
        kl_b_base = torch.log(torch.tensor([[0.5, 0.5]]).repeat(3, 1))
        kl_b_cand = torch.log(
            torch.tensor([[0.8, 0.2]]).repeat(3, 1)
        )  # KL = 0.223143551 each

        base = [kl_a_base, kl_b_base, torch.empty((0, 2), dtype=torch.float32)]
        cand = [kl_a_cand, kl_b_cand, torch.empty((0, 2), dtype=torch.float32)]

        model = StubSequenceModel(records, [base, cand, cand])
        ctx = FakeSeqContext(prompts, model)
        scorer = self._make_scorer(Settings(top_k=None, batch_size=4))
        scorer.init(cast(Context, ctx))

        score_1 = scorer.get_score(cast(Context, ctx))
        score_2 = scorer.get_score(cast(Context, ctx))

        expected = (0.192744757 + 3.0 * 0.223143551) / 4.0
        self.assertAlmostEqual(score_1.value, expected, places=6)
        self.assertAlmostEqual(score_2.value, expected, places=6)
        self.assertEqual(model.last_batch_size, 4)
        # generate_completion_ids called ONLY in init(), never during get_score().
        self.assertEqual(model.generate_completion_ids_calls, 1)
        self.assertEqual(model.score_teacher_forced_calls, 3)

    def test_validation_rejects_empty_prompts_records_or_tokens(self) -> None:
        scorer = self._make_scorer()
        with self.assertRaisesRegex(ValueError, "prompts cannot be empty"):
            scorer.init(cast(Context, FakeSeqContext([], StubSequenceModel([], []))))

        prompts = [Prompt(system="sys", user="p0")]
        with self.assertRaisesRegex(ValueError, "No completion records"):
            scorer.init(
                cast(Context, FakeSeqContext(prompts, StubSequenceModel([], [])))
            )

        empty_tok_records = [CompletionRecord(0, [1, 2], [], "eos")]
        with self.assertRaisesRegex(ValueError, "zero tokens"):
            scorer.init(
                cast(
                    Context,
                    FakeSeqContext(prompts, StubSequenceModel(empty_tok_records, [])),
                )
            )


if __name__ == "__main__":
    unittest.main()
