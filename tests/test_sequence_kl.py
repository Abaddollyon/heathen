# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Heathen contributors

import math
import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import (
    BatchEncoding,
    LlamaConfig,
    LlamaForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
    StoppingCriteriaList,
)

from heathen.config import ModifierConfig, SingleDatasetSpecification
from heathen.config import Settings as HeathenSettings
from heathen.contracts import CompletionRecord
from heathen.gate_runtime import GateRun, GateStack
from heathen.model import (
    CachedCompletionDistribution,
    Model,
    has_attached_gate_controller,
)
from heathen.modifiers.gated_lora import ConditionalGateController, GatedDeltaSpec
from heathen.plugin import Context
from heathen.scorers.kl_divergence import KLDivergence
from heathen.scorers.kl_divergence import Settings as KLSettings
from heathen.scorers.sequence_kl import SequenceKLDivergence, Settings
from heathen.utils import Prompt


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
            heathen_settings=HeathenSettings.model_construct(),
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
        self.assertEqual(scorer.settings.cached_replay, "auto")
        self.assertFalse(scorer.settings.track_exact_match)
        self.assertIsNone(scorer.last_exact_match_rate)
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
            heathen_settings=HeathenSettings.model_construct(),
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
            heathen_settings=HeathenSettings.model_construct(),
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


class _RealCachedModelFacade:
    """Thin Model facade delegating directly to real Model.score_completions_{teacher_forced,cached}."""

    def __init__(
        self,
        hf_model: nn.Module,
        records: list[CompletionRecord],
        *,
        pad_token_id: int = 0,
        batch_size: int = 2,
    ) -> None:
        self.model = hf_model
        self.tokenizer = SimpleNamespace(pad_token_id=pad_token_id)
        self.settings = SimpleNamespace(
            batch_size=batch_size,
            offload_outputs_to_cpu=False,
        )
        self._records = records
        self.teacher_forced_calls = 0
        self.cached_calls = 0

    def generate_completion_ids(
        self,
        prompts: list[Prompt],
        max_new_tokens: int,
    ) -> list[CompletionRecord]:
        del prompts, max_new_tokens
        return list(self._records)

    def score_completions_teacher_forced(
        self,
        records: list[CompletionRecord],
        batch_size: int | None = None,
    ) -> list[Tensor]:
        self.teacher_forced_calls += 1
        return Model.score_completions_teacher_forced(
            cast(Model, self),
            records,
            batch_size=batch_size,
        )

    def score_completions_cached(
        self,
        completions: list[CompletionRecord],
        *,
        top_k: int | None = 256,
        batch_size: int | None = None,
        gather_indices: Any = None,
    ) -> list[CachedCompletionDistribution]:
        self.cached_calls += 1
        return Model.score_completions_cached(
            cast(Model, self),
            completions,
            top_k=top_k,
            batch_size=batch_size,
            gather_indices=gather_indices,
        )


def _make_tiny_qwen3(seed: int = 7) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=48,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=None,
    )
    cfg._attn_implementation = "eager"
    return Qwen3ForCausalLM(cfg).eval()


def _make_tiny_llama(seed: int = 11) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=48,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=None,
    )
    cfg._attn_implementation = "eager"
    return LlamaForCausalLM(cfg).eval()


def _make_prompt_latch_controller(
    model: nn.Module, trigger_token_id: int = 9
) -> ConditionalGateController:
    embed = cast(Tensor, cast(Any, model).model.embed_tokens.weight)
    cond_vec = embed[trigger_token_id].detach().clone()
    spec = GatedDeltaSpec(
        module_name="model.layers.0.self_attn.o_proj",
        layer_index=0,
        lora_a=torch.ones((1, 16), dtype=torch.float32),
        lora_b=torch.arange(16, dtype=torch.float32).unsqueeze(1),
        scaling=1.0,
    )
    return ConditionalGateController(
        condition_vectors={0: cond_vec},
        threshold=0.999,
        deadzone=0.994,
        temperature=0.01,
        token_mode="last_prompt_token",
        gate_mode="sticky_max",
        deltas={"model.layers.0.self_attn.o_proj": spec},
    )


class CachedSequenceKLRegressionTests(unittest.TestCase):
    def _make_scorer(self, settings: Settings | None = None) -> SequenceKLDivergence:
        return SequenceKLDivergence(
            heathen_settings=HeathenSettings.model_construct(),
            settings=settings or Settings(),
        )

    def test_streaming_generation_logits_and_cached_replay(self) -> None:
        model = _make_tiny_qwen3()
        wrapper = Model.__new__(Model)
        wrapper.model = model
        wrapper.tokenizer = cast(Any, SimpleNamespace(pad_token_id=0, eos_token_id=8))
        wrapper.settings = HeathenSettings.model_construct(
            batch_size=2, offload_outputs_to_cpu=False
        )
        ids = torch.tensor([[0, 1, 7], [1, 8, 9]])
        inputs = BatchEncoding({"input_ids": ids, "attention_mask": ids.ne(0).long()})
        records = [
            CompletionRecord(0, [1, 7], [8], "eos"),
            CompletionRecord(1, [1, 8, 9], [9, 9, 9], "max_new_tokens"),
        ]
        stock = wrapper.score_completions_cached(records, top_k=None)
        template = _make_prompt_latch_controller(model)
        gate = ConditionalGateController(
            template.condition_vectors,
            threshold=0.999,
            deadzone=0.994,
            temperature=0.01,
            token_mode="streaming",
            gate_mode="sensor",
            trigger_hits=1,
            deltas=template.deltas,
        )

        def force_tokens(input_ids: Tensor, scores: Tensor) -> Tensor:
            forced = torch.full_like(scores, -torch.inf)
            forced[0, 8] = forced[1, 9] = 0
            return forced

        def stop_after_three(input_ids: Tensor, scores: Any) -> bool:
            return input_ids.size(1) == ids.size(1) + 3

        finished: list[list[bool]] = []
        record = GateRun._record_finished

        def capture(run: GateRun, done: Tensor) -> Tensor:
            result = record(run, done)
            finished.append(result.tolist())
            return result

        for controller in (gate, GateStack({"stream": gate})):
            with self.subTest(controller=type(controller)), controller.attach(model):
                with self.assertRaisesRegex(ValueError, "streaming.*cached"):
                    wrapper.score_completions_teacher_forced(records)
                with patch.object(wrapper, "_tokenize_prompts", return_value=inputs):
                    logits = wrapper.get_logits([Prompt("", "a"), Prompt("", "b")])
                caller_criteria = StoppingCriteriaList([stop_after_three])
                finished.clear()
                with patch.object(GateRun, "_record_finished", capture):
                    generated: Any = wrapper._generate_inputs(
                        inputs,
                        max_new_tokens=4,
                        eos_token_id=[8],
                        logits_processor=[force_tokens],
                        stopping_criteria=caller_criteria,
                        output_logits=True,
                        return_dict_in_generate=True,
                    )
                self.assertEqual(caller_criteria, [stop_after_three])
                self.assertEqual(
                    generated.sequences[:, 3:].tolist(), [[8, 0, 0], [9, 9, 9]]
                )
                self.assertEqual(finished, [[True, False], [True, False], [True, True]])
                torch.testing.assert_close(logits, generated.logits[0])
                finished.clear()
                positions: list[list[int]] = []

                def check_position(mod: nn.Module, args: Any, kwargs: Any) -> None:
                    positions.append(kwargs["cache_position"].tolist())

                with (
                    model.register_forward_pre_hook(check_position, with_kwargs=True),
                    patch.object(GateRun, "_record_finished", capture),
                ):
                    replay = wrapper.score_completions_cached(records, top_k=None)
                self.assertEqual(positions, [[0, 1, 2], [3], [4]])
                self.assertEqual(finished, [[True, False], [True, False], [True, True]])
                self.assertEqual([r.first_fire_step for r in replay], [None, 1])
                self.assertTrue(torch.equal(replay[0].logprobs, stock[0].logprobs))
                self.assertFalse(
                    torch.equal(replay[1].logprobs[1], stock[1].logprobs[1])
                )
                torch.testing.assert_close(
                    replay[1].logprobs,
                    torch.stack(generated.logits)[:, 1].log_softmax(-1),
                    atol=1e-6,
                    rtol=1e-6,
                )
                split = wrapper.score_completions_cached(records, batch_size=1, top_k=8)
                self.assertEqual([r.first_fire_step for r in split], [None, 1])

    def test_first_fire_excludes_left_padding_and_finished_rows(self) -> None:
        model = _make_tiny_qwen3()
        records = [
            CompletionRecord(0, [1, 7], [10, 9, 12], "max_new_tokens"),
            CompletionRecord(1, [1, 7, 9], [10, 11], "eos"),
            CompletionRecord(2, [1], [10], "eos"),
        ]
        # ID 9 is both the pad and the trigger. Only real occurrences count.
        facade = _RealCachedModelFacade(model, records, pad_token_id=9, batch_size=3)
        template = _make_prompt_latch_controller(model)
        gate = ConditionalGateController(
            template.condition_vectors,
            threshold=0.999,
            deadzone=0.994,
            temperature=0.01,
            token_mode="per_token",
            deltas=template.deltas,
        )
        disabled = _make_prompt_latch_controller(model, trigger_token_id=7)
        stack = GateStack(
            {"token": gate, "disabled": disabled}, weights={"disabled": 0}
        )
        for controller in (gate, stack):
            with self.subTest(controller=type(controller)), controller.attach(model):
                replay = facade.score_completions_cached(records)
                self.assertEqual([r.first_fire_step for r in replay], [2, 0, None])

    def test_legacy_first_fire_reduces_all_rows_without_scalar_reads(self) -> None:
        records = [
            CompletionRecord(0, [1], [2], "eos"),
            CompletionRecord(1, [1, 2], [3], "eos"),
        ]
        model = TinyCausalLM(vocab_size=8)
        facade = _RealCachedModelFacade(model, records)
        cast(Any, model).gate_controller = SimpleNamespace(
            token_mode="per_token",
            last_gates={
                0: torch.zeros(2, 2, 1),
                1: torch.tensor([[[1.0], [0.0]], [[1.0], [0.0]]]),
            },
        )
        with patch.object(Tensor, "item", side_effect=AssertionError("scalar sync")):
            replay = facade.score_completions_cached(records)
        self.assertEqual([r.first_fire_step for r in replay], [None, 0])

    def test_cached_replay_reproduces_and_eliminates_prompt_latch_future_token_leakage(
        self,
    ) -> None:
        # Reproduce Astra Blocker #3 on both tiny Qwen3 and tiny Llama:
        # - Active prompt [1, 8, 9] fires on last prompt token 9 during real cached generation,
        #   then continues with completion tokens that do NOT match token 9.
        # - Single-pass teacher forcing ("never") probes the last COMPLETION token instead of
        #   last prompt token 9 -> future-token leakage drops the gate to 0.0 and falsely
        #   reports ~0.0 KL on an actively steered prompt!
        # - Cached replay ("auto" with attached gate controller) prefills the prompt and feeds
        #   completion tokens 1-by-1 with use_cache=True -> matches real cached generation and
        #   detects the true KL drift with zero future-token leakage.
        for name, factory in (("qwen3", _make_tiny_qwen3), ("llama", _make_tiny_llama)):
            with self.subTest(arch=name):
                model = factory()
                # Generate reference continuation on stock model for active prompt [1, 8, 9].
                active_prompt = [1, 8, 9]
                with torch.no_grad():
                    stock_gen: Any = cast(Any, model).generate(
                        input_ids=torch.tensor([active_prompt], dtype=torch.long),
                        attention_mask=torch.ones((1, 3), dtype=torch.long),
                        max_new_tokens=4,
                        do_sample=False,
                        use_cache=True,
                        output_logits=True,
                        return_dict_in_generate=True,
                        pad_token_id=0,
                    )
                comp_ids = [int(t) for t in stock_gen.sequences[0, 3:].tolist()]
                # Ensure the final completion token is not the trigger token 9.
                if comp_ids[-1] == 9:
                    comp_ids[-1] = 7
                records = [
                    CompletionRecord(
                        prompt_index=0,
                        prompt_ids=active_prompt,
                        completion_ids=comp_ids,
                        stop_reason="max_new_tokens",
                    )
                ]
                prompts = [Prompt(system="sys", user="active")]

                # Ground-truth cached KL computed directly by stepping through the model.
                ctrl = _make_prompt_latch_controller(model, trigger_token_id=9)
                facade = _RealCachedModelFacade(model, records, batch_size=1)

                # Reference baseline cached distribution (unmodified stock model).
                base_dists = facade.score_completions_cached(records, top_k=None)
                ctrl.attach(model)
                try:
                    self.assertTrue(has_attached_gate_controller(facade))
                    # Verify step-0 cached logprobs match real model.generate(use_cache=True).
                    with torch.no_grad():
                        gated_gen: Any = cast(Any, model).generate(
                            input_ids=torch.tensor([active_prompt], dtype=torch.long),
                            attention_mask=torch.ones((1, 3), dtype=torch.long),
                            max_new_tokens=1,
                            do_sample=False,
                            use_cache=True,
                            output_logits=True,
                            return_dict_in_generate=True,
                            pad_token_id=0,
                        )
                    expected_step0_lp = F.log_softmax(
                        cast(Tensor, gated_gen.logits[0])[0].float(), dim=-1
                    )
                    cand_dists = facade.score_completions_cached(records, top_k=None)
                    self.assertEqual(cand_dists[0].first_fire_step, 0)
                    torch.testing.assert_close(
                        cand_dists[0].logprobs[0],
                        expected_step0_lp,
                        atol=1e-6,
                        rtol=1e-6,
                    )
                    expected_kl = (
                        F.kl_div(
                            cand_dists[0].logprobs,
                            base_dists[0].logprobs,
                            reduction="none",
                            log_target=True,
                        )
                        .sum(dim=-1)
                        .double()
                        .mean()
                        .item()
                    )
                    self.assertGreater(expected_kl, 1e-3)
                finally:
                    ctrl.detach()

                # Now compare SequenceKLDivergence cached_replay="never" vs cached_replay="auto".
                gated_settings = HeathenSettings.model_construct(
                    modifiers=[
                        ModifierConfig(plugin="heathen.modifiers.gated_lora.GatedLoRA")
                    ]
                )
                ctx = FakeSeqContext(prompts, facade)

                tf_scorer = SequenceKLDivergence(
                    heathen_settings=gated_settings,
                    settings=Settings(top_k=None, cached_replay="never"),
                )
                auto_scorer = SequenceKLDivergence(
                    heathen_settings=gated_settings,
                    settings=Settings(top_k=None, cached_replay="auto"),
                )
                tf_scorer.init(cast(Context, ctx))
                auto_scorer.init(cast(Context, ctx))

                ctrl.attach(model)
                try:
                    leaked_score = tf_scorer.get_score(cast(Context, ctx))
                    auto_score = auto_scorer.get_score(cast(Context, ctx))
                finally:
                    ctrl.detach()

                # Teacher-forced ("never") suffers future-token leakage -> misses firing (KL == 0.0)!
                self.assertEqual(leaked_score.value, 0.0)
                self.assertFalse(tf_scorer.last_used_cached_replay)

                # "auto" automatically selected cached replay and matches exact cached KL!
                self.assertTrue(auto_scorer.last_used_cached_replay)
                self.assertEqual(auto_scorer.last_first_fire_steps, [0])
                self.assertAlmostEqual(auto_score.value, expected_kl, places=6)

    def test_cached_replay_auto_achieves_exact_zero_kl_on_inactive_gated_prompts(
        self,
    ) -> None:
        # Inactive prompt [1, 7] never hits trigger token 9 -> exact 0.0 KL in BOTH
        # full-vocab and top-K truncated modes, even when batched across ragged prompts.
        model = _make_tiny_qwen3(seed=7)
        records = [
            CompletionRecord(0, [1, 7], [10, 11, 12, 13], "max_new_tokens"),
            CompletionRecord(1, [2, 3, 4], [14], "eos"),
            CompletionRecord(2, [5, 6], [], "eos"),
        ]
        prompts = [Prompt(system="sys", user=f"benign-{i}") for i in range(3)]
        ctrl = _make_prompt_latch_controller(model, trigger_token_id=9)

        for top_k in (None, 8):
            for mode, modifiers in (
                (
                    "auto",
                    [ModifierConfig(plugin="heathen.modifiers.gated_lora.GatedLoRA")],
                ),
                ("always", [ModifierConfig(plugin="heathen.modifiers.ara.ARA")]),
            ):
                with self.subTest(top_k=top_k, cached_replay=mode):
                    facade = _RealCachedModelFacade(model, records, batch_size=2)
                    ctx = FakeSeqContext(prompts, facade)
                    scorer = SequenceKLDivergence(
                        heathen_settings=HeathenSettings.model_construct(
                            modifiers=modifiers
                        ),
                        settings=Settings(
                            top_k=top_k,
                            batch_size=2,
                            cached_replay=cast(Any, mode),
                        ),
                    )
                    scorer.init(cast(Context, ctx))
                    self.assertEqual(facade.cached_calls, 1)
                    self.assertEqual(facade.teacher_forced_calls, 0)

                    ctrl.attach(model)
                    try:
                        score = scorer.get_score(cast(Context, ctx))
                    finally:
                        ctrl.detach()

                    self.assertTrue(scorer.last_used_cached_replay)
                    self.assertEqual(facade.cached_calls, 2)
                    self.assertEqual(facade.teacher_forced_calls, 0)
                    self.assertEqual(score.value, 0.0)
                    self.assertEqual(scorer.last_first_fire_steps, [None, None, None])

    def test_auto_mode_stays_teacher_forced_without_gate_and_switches_on_attr_marker(
        self,
    ) -> None:
        model = _make_tiny_qwen3(seed=13)
        records = [CompletionRecord(0, [1, 7], [10, 11], "max_new_tokens")]
        prompts = [Prompt(system="sys", user="p0")]
        facade = _RealCachedModelFacade(model, records, batch_size=1)
        ctx = FakeSeqContext(prompts, facade)

        # Default (non-gated) HeathenSettings + no attached gate -> stays teacher-forced.
        scorer = SequenceKLDivergence(
            heathen_settings=HeathenSettings.model_construct(),
            settings=Settings(top_k=None, cached_replay="auto"),
        )
        scorer.init(cast(Context, ctx))
        score_plain = scorer.get_score(cast(Context, ctx))
        self.assertEqual(score_plain.value, 0.0)
        self.assertFalse(scorer.last_used_cached_replay)
        self.assertEqual(facade.teacher_forced_calls, 2)
        self.assertEqual(facade.cached_calls, 0)

        # Setting _heathen_gate_controller AFTER an uncached teacher-forced init()
        # must raise rather than silently mixing teacher-forced baseline and KV-cached
        # candidate replay.
        cast(Any, model)._heathen_gate_controller = SimpleNamespace(is_attached=True)
        try:
            self.assertTrue(has_attached_gate_controller(facade))
            with self.assertRaisesRegex(RuntimeError, "cached baseline"):
                scorer.get_score(cast(Context, ctx))
            self.assertEqual(facade.cached_calls, 0)

            # Initializing in cached_replay="auto" while the gate marker is present
            # captures a cached baseline and stays cached across both init() and get_score().
            gated_auto = SequenceKLDivergence(
                heathen_settings=HeathenSettings.model_construct(),
                settings=Settings(
                    top_k=None, cached_replay="auto", track_exact_match=True
                ),
            )
            gated_auto.init(cast(Context, ctx))
            self.assertTrue(gated_auto._baseline_is_cached)
            score_cached = gated_auto.get_score(cast(Context, ctx))
            self.assertTrue(gated_auto.last_used_cached_replay)
            self.assertEqual(score_cached.value, 0.0)
            self.assertEqual(gated_auto.last_exact_match_rate, 1.0)
            self.assertEqual(facade.cached_calls, 2)
        finally:
            delattr(model, "_heathen_gate_controller")

        # After detaching the gate marker, cached_replay="auto" still matches its
        # cached baseline instead of switching back to teacher forcing.
        score_detached = gated_auto.get_score(cast(Context, ctx))
        self.assertTrue(gated_auto.last_used_cached_replay)
        self.assertEqual(score_detached.value, 0.0)
        self.assertEqual(gated_auto.last_exact_match_rate, 1.0)
        self.assertEqual(facade.cached_calls, 3)

        # Detached marker (is_attached=False) does not trigger cached replay.
        cast(Any, model)._heathen_gate_controller = SimpleNamespace(is_attached=False)
        try:
            self.assertFalse(has_attached_gate_controller(facade))
        finally:
            delattr(model, "_heathen_gate_controller")

    def test_cached_replay_validation_and_nan_preservation(self) -> None:
        prompts = [Prompt(system="sys", user="p0")]
        records = [CompletionRecord(0, [1, 2], [3, 4], "eos")]

        # cached_replay='always' raises clearly when model lacks score_completions_cached.
        stub = StubSequenceModel(records, [[torch.zeros((2, 5))]])
        scorer = self._make_scorer(Settings(cached_replay="always"))
        with self.assertRaisesRegex(TypeError, "score_completions_cached"):
            scorer.init(cast(Context, FakeSeqContext(prompts, stub)))

        # Non-finite logits under cached replay preserve NaN (never clamped to 0.0).
        model = _make_tiny_qwen3(seed=19)
        facade = _RealCachedModelFacade(model, records, batch_size=1)
        ctx = FakeSeqContext(prompts, facade)
        nan_scorer = self._make_scorer(Settings(top_k=8, cached_replay="always"))
        nan_scorer.init(cast(Context, ctx))

        def _inject_nan(_mod: nn.Module, _inp: Any, out: Tensor) -> Tensor:
            return torch.full_like(out, float("nan"))

        handle = model.lm_head.register_forward_hook(_inject_nan)
        try:
            nan_score = nan_scorer.get_score(cast(Context, ctx))
        finally:
            handle.remove()
        self.assertTrue(math.isnan(nan_score.value))

    def test_cached_replay_mixed_active_inactive_batch_and_mid_decode_first_fire_step(
        self,
    ) -> None:
        # 1) Mixed batch under last_prompt_token: row 0 active ([1, 8, 9]), row 1 inactive ([1, 7]).
        model = _make_tiny_qwen3(seed=7)
        records = [
            CompletionRecord(0, [1, 8, 9], [10, 11, 12], "max_new_tokens"),
            CompletionRecord(1, [1, 7], [10, 11], "eos"),
        ]
        facade = _RealCachedModelFacade(model, records, batch_size=2)
        base_dists = facade.score_completions_cached(records, top_k=8)
        ctrl = _make_prompt_latch_controller(model, trigger_token_id=9)
        ctrl.attach(model)
        try:
            cand_dists = facade.score_completions_cached(
                records,
                top_k=8,
                gather_indices=[cast(Tensor, d.indices) for d in base_dists],
            )
        finally:
            ctrl.detach()

        self.assertEqual(cand_dists[0].first_fire_step, 0)
        self.assertIsNone(cand_dists[1].first_fire_step)
        # Inactive row 1 is bit-identical to baseline even inside a mixed firing batch!
        self.assertTrue(torch.equal(cand_dists[1].logprobs, base_dists[1].logprobs))
        # Active row 0 diverges substantially from baseline.
        self.assertGreater(
            (cand_dists[0].logprobs - base_dists[0].logprobs).abs().max().item(),
            1e-2,
        )

        # 2) per_token controller that fires ONLY when completion token 9 is fed at step t=2!
        embed = cast(Tensor, model.model.embed_tokens.weight)
        per_tok_ctrl = ConditionalGateController(
            condition_vectors={0: embed[9].detach().clone()},
            threshold=0.999,
            deadzone=0.994,
            temperature=0.01,
            token_mode="per_token",
            gate_mode="per_layer",
            deltas={
                "model.layers.0.self_attn.o_proj": GatedDeltaSpec(
                    module_name="model.layers.0.self_attn.o_proj",
                    layer_index=0,
                    lora_a=torch.ones((1, 16), dtype=torch.float32),
                    lora_b=torch.arange(16, dtype=torch.float32).unsqueeze(1),
                    scaling=1.0,
                )
            },
        )
        # Step 0 prefill sees [1, 7] (no fire); step 1 feeds comp[0]=10 (no fire);
        # step 2 feeds comp[1]=9 (fires!).
        late_rec = [CompletionRecord(0, [1, 7], [10, 9, 12], "max_new_tokens")]
        late_facade = _RealCachedModelFacade(model, late_rec, batch_size=1)
        base_late = late_facade.score_completions_cached(late_rec, top_k=None)
        per_tok_ctrl.attach(model)
        try:
            cand_late = late_facade.score_completions_cached(late_rec, top_k=None)
        finally:
            per_tok_ctrl.detach()
        self.assertEqual(cand_late[0].first_fire_step, 2)
        # Steps 0 and 1 (before trigger token 9 arrives) are bit-identical to stock!
        self.assertTrue(
            torch.equal(cand_late[0].logprobs[:2], base_late[0].logprobs[:2])
        )
        # Step 2 (after trigger token 9 is fed) diverges cleanly!
        self.assertGreater(
            (cand_late[0].logprobs[2] - base_late[0].logprobs[2]).abs().max().item(),
            1e-2,
        )

    def test_track_exact_match_disabled_by_default_and_exact_1_0_on_inactive_cached(
        self,
    ) -> None:
        model = _make_tiny_qwen3(seed=7)
        records = [
            CompletionRecord(0, [1, 7], [10, 11, 12], "max_new_tokens"),
            CompletionRecord(1, [2, 3, 4], [14], "eos"),
            CompletionRecord(2, [5, 6], [], "eos"),
        ]
        prompts = [Prompt(system="sys", user=f"benign-{i}") for i in range(3)]
        ctrl = _make_prompt_latch_controller(model, trigger_token_id=9)

        for top_k in (None, 8):
            with self.subTest(top_k=top_k):
                facade = _RealCachedModelFacade(model, records, batch_size=2)
                ctx = FakeSeqContext(prompts, facade)
                default_scorer = self._make_scorer(
                    Settings(top_k=top_k, batch_size=2, cached_replay="always")
                )
                default_scorer.init(cast(Context, ctx))
                self.assertIsNone(default_scorer.last_exact_match_rate)
                default_scorer.get_score(cast(Context, ctx))
                self.assertIsNone(default_scorer.last_exact_match_rate)

                tracked_facade = _RealCachedModelFacade(model, records, batch_size=2)
                tracked_ctx = FakeSeqContext(prompts, tracked_facade)
                tracked = self._make_scorer(
                    Settings(
                        top_k=top_k,
                        batch_size=2,
                        cached_replay="always",
                        track_exact_match=True,
                    )
                )
                tracked.init(cast(Context, tracked_ctx))
                self.assertIsNone(tracked.last_exact_match_rate)
                self.assertEqual(tracked_facade.cached_calls, 1)
                self.assertEqual(tracked_facade.teacher_forced_calls, 0)

                ctrl.attach(model)
                try:
                    score = tracked.get_score(cast(Context, tracked_ctx))
                finally:
                    ctrl.detach()

                self.assertTrue(tracked.last_used_cached_replay)
                self.assertEqual(tracked_facade.cached_calls, 2)
                self.assertEqual(tracked_facade.teacher_forced_calls, 0)
                self.assertEqual(score.value, 0.0)
                self.assertEqual(tracked.last_exact_match_rate, 1.0)

    def test_track_exact_match_mixed_batch_strict_equality_and_nan(self) -> None:
        # Mixed batch under cached_replay="always": row 0 fires, row 1 stays exact-zero,
        # row 2 is empty (0 tokens, skipped from exact-match denominator).
        model = _make_tiny_qwen3(seed=7)
        records = [
            CompletionRecord(0, [1, 8, 9], [10, 11, 12], "max_new_tokens"),
            CompletionRecord(1, [1, 7], [10, 11], "eos"),
            CompletionRecord(2, [2, 3], [], "eos"),
        ]
        prompts = [Prompt(system="sys", user=f"p{i}") for i in range(3)]
        ctrl = _make_prompt_latch_controller(model, trigger_token_id=9)

        for top_k in (None, 8):
            with self.subTest(cached_top_k=top_k):
                facade = _RealCachedModelFacade(model, records, batch_size=2)
                ctx = FakeSeqContext(prompts, facade)
                scorer = self._make_scorer(
                    Settings(
                        top_k=top_k,
                        batch_size=2,
                        cached_replay="always",
                        track_exact_match=True,
                    )
                )
                scorer.init(cast(Context, ctx))
                ctrl.attach(model)
                try:
                    score = scorer.get_score(cast(Context, ctx))
                finally:
                    ctrl.detach()

                self.assertGreater(score.value, 0.0)
                self.assertEqual(scorer.last_exact_match_rate, 0.5)

        # Strict torch.equal check: tiny 1e-6 perturbation counts as non-exact (not allclose).
        tf_records = [
            CompletionRecord(0, [1, 2], [3, 4], "eos"),
            CompletionRecord(1, [1, 2], [5, 6], "eos"),
        ]
        tf_prompts = [Prompt(system="sys", user=f"tf-{i}") for i in range(2)]
        base_logits = [
            torch.tensor([[2.0, 1.0, 0.0, -1.0], [1.5, 0.5, -0.5, -1.5]]),
            torch.tensor([[0.5, 1.5, 0.0, -1.0], [2.5, 0.0, -0.5, -1.0]]),
        ]
        tiny_delta = torch.zeros_like(base_logits[0])
        tiny_delta[0, 0] = 1e-6
        cand_half = [base_logits[0] + tiny_delta, base_logits[1].clone()]
        cand_none = [base_logits[0] + tiny_delta, base_logits[1] + tiny_delta]
        cand_nan = [
            torch.full_like(base_logits[0], float("nan")),
            torch.full_like(base_logits[1], float("nan")),
        ]

        for top_k in (None, 2):
            with self.subTest(tf_top_k=top_k):
                stub = StubSequenceModel(
                    tf_records, [base_logits, cand_half, cand_none, cand_nan]
                )
                ctx = FakeSeqContext(tf_prompts, stub)
                scorer = self._make_scorer(
                    Settings(
                        top_k=top_k,
                        cached_replay="never",
                        track_exact_match=True,
                    )
                )
                scorer.init(cast(Context, ctx))
                scorer.get_score(cast(Context, ctx))
                self.assertEqual(scorer.last_exact_match_rate, 0.5)
                scorer.get_score(cast(Context, ctx))
                self.assertEqual(scorer.last_exact_match_rate, 0.0)
                nan_score = scorer.get_score(cast(Context, ctx))
                self.assertTrue(math.isnan(nan_score.value))
                self.assertEqual(scorer.last_exact_match_rate, 0.0)

    def test_cached_replay_always_never_mixes_uncached_baseline_with_cached_candidate(
        self,
    ) -> None:
        model = _make_tiny_qwen3(seed=17)
        records = [CompletionRecord(0, [1, 7], [10, 11], "max_new_tokens")]
        prompts = [Prompt(system="sys", user="p0")]
        facade = _RealCachedModelFacade(model, records, batch_size=1)
        ctx = FakeSeqContext(prompts, facade)

        # Even with plain non-gated HeathenSettings and no attached gate,
        # cached_replay="always" forces cached replay on BOTH init() and get_score().
        scorer = self._make_scorer(
            Settings(top_k=None, cached_replay="always", track_exact_match=True)
        )
        scorer.init(cast(Context, ctx))
        self.assertTrue(scorer._baseline_is_cached)
        self.assertEqual(facade.cached_calls, 1)
        self.assertEqual(facade.teacher_forced_calls, 0)

        score = scorer.get_score(cast(Context, ctx))
        self.assertTrue(scorer.last_used_cached_replay)
        self.assertEqual(facade.cached_calls, 2)
        self.assertEqual(facade.teacher_forced_calls, 0)
        self.assertEqual(score.value, 0.0)
        self.assertEqual(scorer.last_exact_match_rate, 1.0)

        # Defensive guard: never silently mix an uncached baseline with cached_replay="always".
        scorer._baseline_is_cached = False
        with self.assertRaisesRegex(RuntimeError, "cached baseline"):
            scorer.get_score(cast(Context, ctx))

    def test_replay_mode_parity_enforced_across_auto_and_never_modes(self) -> None:
        model = _make_tiny_qwen3(seed=7)
        records = [CompletionRecord(0, [1, 7], [10, 11], "max_new_tokens")]
        prompts = [Prompt(system="sys", user="p0")]
        facade = _RealCachedModelFacade(model, records, batch_size=1)
        ctx = FakeSeqContext(prompts, facade)
        inactive_ctrl = _make_prompt_latch_controller(model, trigger_token_id=9)

        # 1) cached_replay="auto": attaching a gate after uncached init() must raise
        # rather than silently comparing a teacher-forced baseline to a KV-cached candidate.
        auto_scorer = self._make_scorer(
            Settings(
                top_k=None, batch_size=1, cached_replay="auto", track_exact_match=True
            )
        )
        auto_scorer.init(cast(Context, ctx))
        self.assertFalse(auto_scorer._baseline_is_cached)
        with inactive_ctrl.attach(model):
            with self.assertRaisesRegex(RuntimeError, "cached baseline"):
                auto_scorer.get_score(cast(Context, ctx))

        # 2) cached_replay="never": switching to "never" after a cached init() must raise.
        cached_scorer = self._make_scorer(
            Settings(
                top_k=None, batch_size=1, cached_replay="always", track_exact_match=True
            )
        )
        cached_scorer.init(cast(Context, ctx))
        self.assertTrue(cached_scorer._baseline_is_cached)
        cached_scorer.settings = Settings(
            top_k=None, batch_size=1, cached_replay="never", track_exact_match=True
        )
        with self.assertRaisesRegex(RuntimeError, "KV-cached baseline"):
            cached_scorer.get_score(cast(Context, ctx))

        # 3) cached_replay="auto": cached baseline vs candidate model lacking cached replay raises.
        cached_scorer.settings = Settings(
            top_k=None, batch_size=1, cached_replay="auto", track_exact_match=True
        )
        stub_no_cached = StubSequenceModel(records, [[torch.zeros((2, 48))]])
        with self.assertRaisesRegex(RuntimeError, "KV-cached baseline"):
            cached_scorer.get_score(
                cast(Context, FakeSeqContext(prompts, stub_no_cached))
            )

    def test_topk_exact_match_precision_tail_check_cpu_norm_and_error_reset(
        self,
    ) -> None:
        records = [CompletionRecord(0, [1, 2], [3, 4], "eos")]
        prompts = [Prompt(system="sys", user="p0")]

        class CustomCachedModel:
            def __init__(
                self, passes: list[list[CachedCompletionDistribution]]
            ) -> None:
                self._passes = list(passes)
                self._call = 0

            def generate_completion_ids(
                self, _prompts: list[Prompt], max_new_tokens: int
            ) -> list[CompletionRecord]:
                del max_new_tokens
                return list(records)

            def score_completions_cached(
                self,
                completions: list[CompletionRecord],
                *,
                top_k: int | None = 256,
                batch_size: int | None = None,
                gather_indices: Any = None,
            ) -> list[CachedCompletionDistribution]:
                del completions, top_k, batch_size, gather_indices
                idx = self._call
                self._call += 1
                return self._passes[idx]

        # Build a realistic top-2 distribution stored in FP16 on baseline vs +1e-4 FP32 candidate.
        base_logits = torch.tensor([[3.0, 2.5, 2.0, -5.0], [3.0, 2.5, 2.0, -5.0]])
        base_full_lp = F.log_softmax(base_logits, dim=-1)
        top_lp_f32, top_idx = torch.topk(base_full_lp, k=2, dim=-1)
        top_lp_f16 = top_lp_f32.half()
        base_p_tail = (1.0 - top_lp_f16.double().exp().sum(dim=-1)).clamp_min(0.0)
        base_log_p_tail = torch.log(base_p_tail)

        base_dist = CachedCompletionDistribution(
            prompt_index=0,
            vocab_size=4,
            is_truncated=True,
            logprobs=top_lp_f16,
            indices=top_idx,
            p_tail=base_p_tail,
            log_p_tail=base_log_p_tail,
            first_fire_step=None,
        )
        # Candidate 1: exact match (same values as baseline, fires at step 1).
        cand_exact = CachedCompletionDistribution(
            prompt_index=0,
            vocab_size=4,
            is_truncated=True,
            logprobs=top_lp_f16.float(),
            indices=top_idx,
            p_tail=base_p_tail.clone(),
            log_p_tail=base_log_p_tail.clone(),
            first_fire_step=1,
        )
        # Candidate 2: +1e-4 perturbation in FP32 (would round back to top_lp_f16 if downcast!).
        cand_drift_lp = top_lp_f16.float() + 1e-4
        cand_drift_tail = (1.0 - cand_drift_lp.double().exp().sum(dim=-1)).clamp_min(
            0.0
        )
        cand_fp32_drift = CachedCompletionDistribution(
            prompt_index=0,
            vocab_size=4,
            is_truncated=True,
            logprobs=cand_drift_lp,
            indices=top_idx,
            p_tail=cand_drift_tail,
            log_p_tail=torch.log(cand_drift_tail),
            first_fire_step=None,
        )
        # Candidate 3: identical top-K logprobs but modified p_tail -> must NOT count as exact!
        cand_tail_diff = CachedCompletionDistribution(
            prompt_index=0,
            vocab_size=4,
            is_truncated=True,
            logprobs=top_lp_f16.float(),
            indices=top_idx,
            p_tail=base_p_tail + 1e-3,
            log_p_tail=torch.log(base_p_tail + 1e-3),
            first_fire_step=None,
        )
        # Candidate 4: vocab mismatch -> raises ValueError and must clear stale telemetry.
        cand_bad_vocab = CachedCompletionDistribution(
            prompt_index=0,
            vocab_size=99,
            is_truncated=True,
            logprobs=top_lp_f16.float(),
            indices=top_idx,
            p_tail=base_p_tail.clone(),
            log_p_tail=base_log_p_tail.clone(),
            first_fire_step=None,
        )

        custom_model = CustomCachedModel(
            [
                [base_dist],
                [cand_exact],
                [cand_fp32_drift],
                [cand_tail_diff],
                [cand_exact],
                [cand_bad_vocab],
            ]
        )
        ctx = FakeSeqContext(prompts, custom_model)
        scorer = self._make_scorer(
            Settings(top_k=2, cached_replay="always", track_exact_match=True)
        )
        scorer.init(cast(Context, ctx))
        # Cached baseline tensors are normalized to CPU float32 (no FP16 downcast kept).
        self.assertEqual(scorer._baseline_topk[0].logprobs.device.type, "cpu")
        self.assertEqual(scorer._baseline_topk[0].logprobs.dtype, torch.float32)

        # Pass 1: exact match -> rate == 1.0, first_fire_steps == [1].
        score_exact = scorer.get_score(cast(Context, ctx))
        self.assertEqual(score_exact.value, 0.0)
        self.assertEqual(scorer.last_exact_match_rate, 1.0)
        self.assertEqual(scorer.last_first_fire_steps, [1])

        # Pass 2: 1e-4 FP32 perturbation over FP16 baseline must NOT report exact match.
        scorer.get_score(cast(Context, ctx))
        self.assertEqual(scorer.last_exact_match_rate, 0.0)

        # Pass 3: identical top-K logprobs with different p_tail must NOT report exact match.
        scorer.get_score(cast(Context, ctx))
        self.assertEqual(scorer.last_exact_match_rate, 0.0)

        # Pass 4 -> Pass 5: establish non-None telemetry, then raise -> both fields reset to None.
        scorer.get_score(cast(Context, ctx))
        self.assertEqual(scorer.last_exact_match_rate, 1.0)
        self.assertEqual(scorer.last_first_fire_steps, [1])
        with self.assertRaisesRegex(ValueError, "vocab size"):
            scorer.get_score(cast(Context, ctx))
        self.assertIsNone(scorer.last_exact_match_rate)
        self.assertIsNone(scorer.last_first_fire_steps)


if __name__ == "__main__":
    unittest.main()
