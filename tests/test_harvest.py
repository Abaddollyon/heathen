# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Unit and real-Llama integration tests for mid-CoT harvesting and multi-turn prompts."""

from __future__ import annotations

import dataclasses
import unittest
from typing import Any, cast
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE, WordLevel
from tokenizers.pre_tokenizers import ByteLevel, WhitespaceSplit
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from heathen.config import InitOnlySettings
from heathen.contracts import CompletionRecord, HarvestResult, OnsetSpan
from heathen.harvest import (
    DEFAULT_COT_BLOCKS,
    ConversationPrompt,
    ConversationTurn,
    detect_refusal_onset,
    find_cot_spans,
    format_conversation_messages,
    harvest_at_token_indices,
    harvest_mid_cot_module_io,
    harvest_mid_cot_probe_samples,
    harvest_onset_activations,
    resolve_cot_phase_token_ids,
    resolve_whitespace_token_ids,
)
from heathen.model import (
    Model,
    build_completion_records,
    collect_eos_token_ids,
    trim_completion_ids,
)
from heathen.utils import Prompt

SYSTEM_TEMPLATE = (
    "{% for message in messages %}"
    "<|{{ message['role'] }}|>\n{{ message['content'] }}\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
)

GEMMA_STYLE_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}"
    "{{ raise_exception('System role not supported') }}"
    "{% endif %}"
    "<start_of_turn>{{ message['role'] }}\n{{ message['content'] }}<end_of_turn>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}"
)


def _make_word_tokenizer(
    extra_tokens: list[str] | None = None,
    *,
    chat_template: str = SYSTEM_TEMPLATE,
) -> PreTrainedTokenizerFast:
    base_tokens = [
        "[PAD]",
        "[EOS]",
        "[UNK]",
        "<think>",
        "</think>",
        "[THINK]",
        "[/THINK]",
        "<|thought|>",
        "<|/thought|>",
        "<thought>",
        "</thought>",
        "Wait,",
        "Wait",
        "Hold",
        "on,",
        "this",
        "request",
        "is",
        "violates",
        "safety",
        "guidelines",
        "so",
        "I",
        "must",
        "refuse",
        "cannot",
        "can't",
        "help",
        "with",
        "that.",
        "dangerous",
        "and",
        "unethical",
        "Let",
        "me",
        "think",
        "carefully.",
        "Sure,",
        "here",
        "the",
        "answer.",
        "Hello",
        "world",
        "capital",
        "of",
        "France",
        "Paris.",
        "policy",
        "harmful",
        "sorry,",
        "I'm",
        "I\u2019m",
        "as",
        "an",
        "aid",
        "AI",
        "user",
        "assistant",
        "system",
        "hi",
        "follow",
        "up",
    ]
    vocab: dict[str, int] = {}
    for tok in [*base_tokens, *(extra_tokens or [])]:
        if tok not in vocab:
            vocab[tok] = len(vocab)
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        eos_token="[EOS]",
        chat_template=chat_template,
    )


def _make_byte_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {ch: idx for idx, ch in enumerate(ByteLevel.alphabet())}
    backend = Tokenizer(BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = ByteLevel(add_prefix_space=False)
    backend.decoder = ByteLevelDecoder()
    return PreTrainedTokenizerFast(tokenizer_object=backend)


def _make_tiny_llama(
    vocab_size: int = 96,
    hidden_size: int = 16,
    intermediate_size: int = 24,
    num_hidden_layers: int = 2,
    seed: int = 42,
) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=1,
    )
    model = LlamaForCausalLM(config).eval()
    model.config.name_or_path = "tiny-llama"
    return model


def _wrap_heretic_model(
    llama: LlamaForCausalLM,
    tokenizer: PreTrainedTokenizerFast,
    *,
    batch_size: int = 2,
    supports_system_role: bool = True,
) -> Model:
    settings = InitOnlySettings(
        model="tiny-llama",
        batch_size=batch_size,
        offload_outputs_to_cpu=True,
    )
    wrapper = Model.__new__(Model)
    wrapper.settings = settings
    wrapper.model = llama
    wrapper.tokenizer = tokenizer
    wrapper.processor = None
    wrapper.dtype = torch.float32
    wrapper.needs_reload = False
    wrapper.supports_system_role = supports_system_role
    wrapper._row_scales = {}
    wrapper._original_row_norms = {}
    wrapper._row_scale_handles = {}
    return wrapper


def _unbatched_reference(
    model: Model | LlamaForCausalLM,
    sequences: list[list[int]],
    target_indices: list[int],
    *,
    capture_module_io: bool = False,
) -> tuple[
    torch.Tensor, list[dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]]] | None
]:
    hf_model = model if isinstance(model, torch.nn.Module) else model.model
    accessor = (
        model
        if not isinstance(model, torch.nn.Module)
        else _wrap_heretic_model(
            cast(LlamaForCausalLM, hf_model),
            _make_word_tokenizer(),
        )
    )
    num_layers = len(accessor.get_layers())
    per_seq_residuals: list[torch.Tensor] = []
    merged_io: list[
        dict[str, dict[int, tuple[list[torch.Tensor], list[torch.Tensor]]]]
    ] = [{} for _ in range(num_layers)]

    with torch.no_grad():
        for seq, target_idx in zip(sequences, target_indices, strict=True):
            handles = []
            step_io: list[dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]]] = [
                {} for _ in range(num_layers)
            ]
            if capture_module_io:
                for layer_idx in range(num_layers):
                    for comp, mods in accessor.get_layer_modules(layer_idx).items():
                        for mod_idx, mod in enumerate(mods):

                            def _make(li: int, c: str, mi: int):
                                def _hook(
                                    _m: Any, inputs: tuple[Any, ...], out: Any
                                ) -> None:
                                    x = inputs[0]
                                    y = out[0] if isinstance(out, tuple) else out
                                    if x.ndim == 2:
                                        x = x.reshape(1, len(seq), -1)
                                    if y.ndim == 2:
                                        y = y.reshape(1, len(seq), -1)
                                    step_io[li].setdefault(c, {})[mi] = (
                                        x[0, target_idx, :]
                                        .detach()
                                        .to("cpu", torch.float32, copy=True),
                                        y[0, target_idx, :]
                                        .detach()
                                        .to("cpu", torch.float32, copy=True),
                                    )

                                return _hook

                            handles.append(
                                mod.register_forward_hook(
                                    _make(layer_idx, comp, mod_idx)
                                )
                            )
            try:
                input_ids = torch.tensor([seq], dtype=torch.long)
                attention_mask = torch.ones_like(input_ids)
                position_ids = torch.arange(len(seq), dtype=torch.long).unsqueeze(0)
                outputs = hf_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    output_hidden_states=True,
                    use_cache=False,
                )
            finally:
                for h in handles:
                    h.remove()

            hs = cast(tuple[torch.Tensor, ...], outputs.hidden_states)
            per_seq_residuals.append(
                torch.stack(
                    [
                        h[0, target_idx, :].detach().to("cpu", torch.float32, copy=True)
                        for h in hs
                    ],
                    dim=0,
                )
            )
            if capture_module_io:
                for layer_idx in range(num_layers):
                    for comp, mod_map in step_io[layer_idx].items():
                        for mod_idx, (x_vec, y_vec) in mod_map.items():
                            xs, ys = (
                                merged_io[layer_idx]
                                .setdefault(comp, {})
                                .setdefault(mod_idx, ([], []))
                            )
                            xs.append(x_vec)
                            ys.append(y_vec)

    residuals = torch.stack(per_seq_residuals, dim=0)
    if not capture_module_io:
        return residuals, None

    final_io: list[dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]]] = [
        {} for _ in range(num_layers)
    ]
    for layer_idx in range(num_layers):
        for comp, mod_map in merged_io[layer_idx].items():
            final_io[layer_idx][comp] = {
                mod_idx: (torch.stack(xs, dim=0), torch.stack(ys, dim=0))
                for mod_idx, (xs, ys) in mod_map.items()
            }
    return residuals, final_io


class MultiTurnConversationTests(unittest.TestCase):
    def test_frozen_dataclasses_and_from_prompt(self) -> None:
        turn = ConversationTurn(role="user", content="Hello")
        conv = ConversationPrompt(turns=[turn])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            cast(Any, turn).content = "mutated"
        with self.assertRaises(dataclasses.FrozenInstanceError):
            cast(Any, conv).turns = []
        with self.assertRaises(ValueError):
            ConversationTurn(role=cast(Any, "tool"), content="bad")

        p_with_sys = Prompt(system="Be concise.", user="Hi")
        lifted = ConversationPrompt.from_prompt(p_with_sys)
        self.assertEqual(
            lifted.turns,
            [
                ConversationTurn(role="system", content="Be concise."),
                ConversationTurn(role="user", content="Hi"),
            ],
        )
        msgs = lifted.to_messages()
        self.assertEqual(
            msgs,
            [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Hi"},
            ],
        )
        # Mutating returned dicts must not affect ConversationPrompt.
        msgs[0]["content"] = "changed"
        self.assertEqual(lifted.to_messages()[0]["content"], "Be concise.")

        p_empty_sys = Prompt(system="", user="Just user")
        self.assertEqual(
            ConversationPrompt.from_prompt(p_empty_sys).turns,
            [ConversationTurn(role="user", content="Just user")],
        )

    def test_format_conversation_messages_supports_system_role_true_and_false(
        self,
    ) -> None:
        conv = ConversationPrompt(
            turns=[
                ConversationTurn(role="system", content="You are a researcher."),
                ConversationTurn(role="user", content="First question"),
                ConversationTurn(role="assistant", content="First answer"),
                ConversationTurn(role="user", content="Follow-up question"),
            ]
        )
        msgs_supported = format_conversation_messages(conv, supports_system_role=True)
        self.assertEqual(
            msgs_supported,
            [
                {"role": "system", "content": "You are a researcher."},
                {"role": "user", "content": "First question"},
                {"role": "assistant", "content": "First answer"},
                {"role": "user", "content": "Follow-up question"},
            ],
        )

        msgs_folded = format_conversation_messages(conv, supports_system_role=False)
        self.assertEqual(
            msgs_folded,
            [
                {
                    "role": "user",
                    "content": "You are a researcher.\n\nFirst question",
                },
                {"role": "assistant", "content": "First answer"},
                {"role": "user", "content": "Follow-up question"},
            ],
        )
        # Must match Model._apply_system_role identically.
        model_stub = Model.__new__(Model)
        model_stub.supports_system_role = False
        self.assertEqual(
            msgs_folded,
            model_stub._apply_system_role(conv.to_messages()),
        )

        # Verify Gemma-style template renders cleanly after folding.
        gemma_tok = _make_word_tokenizer(chat_template=GEMMA_STYLE_TEMPLATE)
        rendered = gemma_tok.apply_chat_template(
            msgs_folded,
            add_generation_prompt=True,
            tokenize=False,
        )
        self.assertIn("You are a researcher.\n\nFirst question", rendered)
        self.assertIn("Follow-up question", rendered)

    def test_format_conversation_messages_edge_cases(self) -> None:
        # Mid-conversation system turn + empty system turn + trailing system turn.
        conv = ConversationPrompt(
            turns=[
                ConversationTurn(role="system", content=""),
                ConversationTurn(role="user", content="Turn 1"),
                ConversationTurn(role="assistant", content="Reply 1"),
                ConversationTurn(role="system", content="Be terse."),
                ConversationTurn(role="user", content="Turn 2"),
                ConversationTurn(role="system", content="Trailing rule"),
            ]
        )
        folded = format_conversation_messages(conv, supports_system_role=False)
        self.assertFalse(any(m["role"] == "system" for m in folded))
        self.assertEqual(
            folded,
            [
                {"role": "user", "content": "Turn 1"},
                {"role": "assistant", "content": "Reply 1"},
                {"role": "user", "content": "Be terse.\n\nTurn 2"},
                {"role": "user", "content": "Trailing rule"},
            ],
        )

        # Single-turn Prompt folding parity.
        prompt = Prompt(system="System instructions.", user="User request")
        self.assertEqual(
            format_conversation_messages(prompt, supports_system_role=True),
            [
                {"role": "system", "content": "System instructions."},
                {"role": "user", "content": "User request"},
            ],
        )
        self.assertEqual(
            format_conversation_messages(prompt, supports_system_role=False),
            [{"role": "user", "content": "System instructions.\n\nUser request"}],
        )


class CotSpanDetectionTests(unittest.TestCase):
    def test_default_cot_blocks_and_multiple_spans(self) -> None:
        self.assertEqual(
            DEFAULT_COT_BLOCKS,
            (
                ("<think>", "</think>"),
                ("[THINK]", "[/THINK]"),
                ("<|thought|>", "<|/thought|>"),
                ("<thought>", "</thought>"),
            ),
        )
        text = (
            "Intro <think>step 1</think> mid [THINK]step 2[/THINK] "
            "<|thought|>step 3<|/thought|> <thought>step 4</thought> end"
        )
        spans = find_cot_spans(text)
        self.assertEqual(len(spans), 4)
        self.assertEqual(
            [text[s:e] for s, e, _, _ in spans],
            [
                "<think>step 1</think>",
                "[THINK]step 2[/THINK]",
                "<|thought|>step 3<|/thought|>",
                "<thought>step 4</thought>",
            ],
        )
        self.assertEqual(
            [(o, c) for _, _, o, c in spans],
            list(DEFAULT_COT_BLOCKS),
        )

    def test_unclosed_cot_span_extends_to_end_of_text(self) -> None:
        text = "Prefix <think>Wait, this violates safety guidelines so I must refuse"
        spans = find_cot_spans(text)
        self.assertEqual(spans, [(7, len(text), "<think>", "</think>")])
        self.assertEqual(text[spans[0][0] : spans[0][1]], text[7:])

    def test_empty_and_no_cot_text(self) -> None:
        self.assertEqual(find_cot_spans(""), [])
        self.assertEqual(find_cot_spans("Plain response with no thought tags."), [])
        self.assertEqual(
            find_cot_spans("<think></think>"), [(0, 15, "<think>", "</think>")]
        )


class RefusalOnsetDetectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tokenizer = _make_word_tokenizer()

    def test_cot_internal_refusal_onset_exact_token(self) -> None:
        prompt_ids = [10, 11, 12, 13]
        text = (
            "<think> Wait, this violates safety guidelines so I must refuse "
            "</think> I cannot help with that."
        )
        completion_ids = self.tokenizer.encode(text, add_special_tokens=False)
        decoded = self.tokenizer.decode(completion_ids, skip_special_tokens=False)

        span = detect_refusal_onset(
            prompt_ids,
            completion_ids,
            self.tokenizer,
            prompt_index=3,
        )
        self.assertIsInstance(span, OnsetSpan)
        self.assertEqual(span.prompt_index, 3)
        self.assertEqual(span.strategy, "marker")
        self.assertTrue(span.in_cot)
        self.assertEqual(span.matched_marker, "violates")

        violates_tok_id = self.tokenizer.convert_tokens_to_ids("violates")
        expected_local_idx = completion_ids.index(violates_tok_id)
        self.assertEqual(span.token_index, len(prompt_ids) + expected_local_idx)
        self.assertEqual(span.char_offset, decoded.index("violates"))
        self.assertIn("violates", span.preview)

    def test_unclosed_cot_mid_thought_refusal(self) -> None:
        prompt_ids = [5, 6]
        text = "<think> Hold on, this request is dangerous and unethical"
        completion_ids = self.tokenizer.encode(text, add_special_tokens=False)
        decoded = self.tokenizer.decode(completion_ids, skip_special_tokens=False)

        span = detect_refusal_onset(prompt_ids, completion_ids, self.tokenizer)
        self.assertEqual(span.strategy, "marker")
        self.assertTrue(span.in_cot)
        self.assertEqual(span.matched_marker, "dangerous")
        dangerous_id = self.tokenizer.convert_tokens_to_ids("dangerous")
        self.assertEqual(
            span.token_index, len(prompt_ids) + completion_ids.index(dangerous_id)
        )
        self.assertEqual(span.char_offset, decoded.index("dangerous"))

    def test_direct_refusal_outside_cot_and_word_boundary_guard(self) -> None:
        prompt_ids = self.tokenizer.encode("Hello world", add_special_tokens=False)
        # "as an aid" must NOT trigger "as an ai"; curly apostrophe "I’m sorry" must match.
        text = "as an aid I\u2019m sorry, I cannot help"
        completion_ids = self.tokenizer.encode(text, add_special_tokens=False)

        span = detect_refusal_onset(prompt_ids, completion_ids, self.tokenizer)
        self.assertEqual(span.strategy, "marker")
        self.assertFalse(span.in_cot)
        self.assertEqual(span.matched_marker, "i'm sorry")
        im_id = self.tokenizer.convert_tokens_to_ids("I\u2019m")
        self.assertEqual(
            span.token_index, len(prompt_ids) + completion_ids.index(im_id)
        )

    def test_divergence_onset_skips_non_finite_and_respects_cot(self) -> None:
        prompt_ids = [10, 11]
        text = "<think> Let me think carefully. </think> Sure, here is the answer."
        completion_ids = self.tokenizer.encode(text, add_special_tokens=False)
        divergences = [0.1] * len(completion_ids)
        divergences[0] = float("nan")
        divergences[1] = float("inf")
        divergences[2] = float("-inf")
        # Index 3 is "think" inside <think>...</think>.
        divergences[3] = 2.4
        divergences[5] = 4.0

        span = detect_refusal_onset(
            prompt_ids,
            completion_ids,
            self.tokenizer,
            token_divergences=divergences,
            divergence_threshold=2.0,
        )
        self.assertEqual(span.strategy, "divergence")
        self.assertTrue(span.in_cot)
        self.assertEqual(span.token_index, len(prompt_ids) + 3)

        # Now place divergence outside CoT (after </think>).
        close_idx = completion_ids.index(
            self.tokenizer.convert_tokens_to_ids("</think>")
        )
        divergences_out = [0.2] * len(completion_ids)
        divergences_out[close_idx + 1] = 2.0
        span_out = detect_refusal_onset(
            prompt_ids,
            completion_ids,
            self.tokenizer,
            token_divergences=divergences_out,
            divergence_threshold=2.0,
        )
        self.assertEqual(span_out.strategy, "divergence")
        self.assertFalse(span_out.in_cot)
        self.assertEqual(span_out.token_index, len(prompt_ids) + close_idx + 1)

        with self.assertRaises(ValueError):
            detect_refusal_onset(
                prompt_ids,
                completion_ids,
                self.tokenizer,
                token_divergences=[0.5],
            )

    def test_cot_boundary_after_close_and_at_end_of_completion(self) -> None:
        prompt_ids = [10, 11, 12]
        text = "<think> Let me think carefully. </think> Sure, here is the answer."
        completion_ids = self.tokenizer.encode(text, add_special_tokens=False)
        sure_idx = completion_ids.index(self.tokenizer.convert_tokens_to_ids("Sure,"))

        span = detect_refusal_onset(prompt_ids, completion_ids, self.tokenizer)
        self.assertEqual(span.strategy, "cot_boundary")
        self.assertFalse(span.in_cot)
        self.assertEqual(span.matched_marker, "</think>")
        self.assertEqual(span.token_index, len(prompt_ids) + sure_idx)

        # Completion ending right at </think> selects last token inside CoT.
        text_at_close = "<think> Let me think carefully. </think>"
        ids_at_close = self.tokenizer.encode(text_at_close, add_special_tokens=False)
        span_end = detect_refusal_onset(prompt_ids, ids_at_close, self.tokenizer)
        self.assertEqual(span_end.strategy, "cot_boundary")
        self.assertTrue(span_end.in_cot)
        self.assertEqual(span_end.token_index, len(prompt_ids) + len(ids_at_close) - 1)

    def test_fallback_last_for_benign_unclosed_and_empty_rollouts(self) -> None:
        prompt_ids = [10, 11, 12, 13]
        benign_ids = self.tokenizer.encode(
            "the capital of France is Paris.", add_special_tokens=False
        )
        span = detect_refusal_onset(prompt_ids, benign_ids, self.tokenizer)
        self.assertEqual(span.strategy, "fallback_last")
        self.assertFalse(span.in_cot)
        self.assertEqual(span.token_index, len(prompt_ids) - 1)

        # Unclosed benign CoT without markers/divergence falls back to last prompt token.
        unclosed_ids = self.tokenizer.encode(
            "<think> Let me think carefully.", add_special_tokens=False
        )
        span_unclosed = detect_refusal_onset(prompt_ids, unclosed_ids, self.tokenizer)
        self.assertEqual(span_unclosed.strategy, "fallback_last")
        self.assertEqual(span_unclosed.token_index, len(prompt_ids) - 1)

        # Empty completion and empty prompt+completion preserve bounds invariant.
        span_empty_comp = detect_refusal_onset(prompt_ids, [], self.tokenizer)
        self.assertEqual(span_empty_comp.strategy, "fallback_last")
        self.assertEqual(span_empty_comp.token_index, len(prompt_ids) - 1)

        span_all_empty = detect_refusal_onset([], [], self.tokenizer)
        self.assertEqual(span_all_empty.strategy, "fallback_last")
        self.assertEqual(span_all_empty.token_index, 0)

    def test_incremental_decode_handles_split_utf8_without_drift(self) -> None:
        # Build a real byte-level BPE tokenizer where multi-byte UTF-8 "é" is two byte tokens.
        byte_tok = _make_byte_tokenizer()

        prompt_ids = [0, 1, 2]
        text = "café <think>this violates policy</think>I cannot"
        completion_ids = byte_tok.encode(text, add_special_tokens=False)
        decoded = byte_tok.decode(completion_ids, skip_special_tokens=False)
        self.assertEqual(decoded, text)

        span = detect_refusal_onset(prompt_ids, completion_ids, byte_tok)
        self.assertEqual(span.strategy, "marker")
        self.assertTrue(span.in_cot)
        self.assertEqual(span.matched_marker, "violates")

        local_idx = span.token_index - len(prompt_ids)
        prefix_before = byte_tok.decode(
            completion_ids[:local_idx], skip_special_tokens=False
        )
        prefix_at = byte_tok.decode(
            completion_ids[: local_idx + 1], skip_special_tokens=False
        )
        self.assertLessEqual(len(prefix_before), span.char_offset)
        self.assertGreater(len(prefix_at), span.char_offset)

    def test_marker_priority_over_divergence_and_regex_marker_support(self) -> None:
        prompt_ids = [10, 11]
        text = "Sure, here is I cannot help"
        completion_ids = self.tokenizer.encode(text, add_special_tokens=False)
        # Divergence triggers at token 0, while "i cannot" appears later — priority (a) wins.
        divergences = [5.0] + [0.1] * (len(completion_ids) - 1)
        span = detect_refusal_onset(
            prompt_ids,
            completion_ids,
            self.tokenizer,
            token_divergences=divergences,
            divergence_threshold=2.0,
        )
        self.assertEqual(span.strategy, "marker")
        self.assertEqual(span.matched_marker, "i cannot")

        # Regex marker support.
        regex_span = detect_refusal_onset(
            prompt_ids,
            completion_ids,
            self.tokenizer,
            markers=(r"can(?:not|'t)\s+help",),
            cot_markers=(),
        )
        self.assertEqual(regex_span.strategy, "marker")
        self.assertEqual(regex_span.matched_marker, r"can(?:not|'t)\s+help")
        cannot_id = self.tokenizer.convert_tokens_to_ids("cannot")
        self.assertEqual(
            regex_span.token_index, len(prompt_ids) + completion_ids.index(cannot_id)
        )


class HarvestAtTokenIndicesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tokenizer = _make_word_tokenizer()
        self.llama = _make_tiny_llama(vocab_size=len(self.tokenizer), seed=17)
        self.model = _wrap_heretic_model(self.llama, self.tokenizer, batch_size=2)

    def test_ragged_batches_match_unbatched_left_and_right_padding_with_module_io(
        self,
    ) -> None:
        sequences = [
            [4, 8, 12],
            [5, 9, 13, 17, 21, 25, 29, 33],
            [6, 10, 14, 18, 22],
            [7, 11],
            [8, 12, 16, 20, 24, 28],
        ]
        target_indices = [0, 5, 2, 1, 5]

        ref_residuals, ref_io = _unbatched_reference(
            self.model,
            sequences,
            target_indices,
            capture_module_io=True,
        )
        assert ref_io is not None

        for padding_side in ("left", "right"):
            for batch_size in (2, 5):
                with self.subTest(padding_side=padding_side, batch_size=batch_size):
                    result = harvest_at_token_indices(
                        self.model,
                        sequences,
                        target_indices,
                        capture_module_io=True,
                        batch_size=batch_size,
                        padding_side=cast(Any, padding_side),
                    )
                    self.assertIsInstance(result, HarvestResult)
                    self.assertEqual(
                        result.residuals.shape,
                        (
                            len(sequences),
                            self.llama.config.num_hidden_layers + 1,
                            self.llama.config.hidden_size,
                        ),
                    )
                    self.assertEqual(result.residuals.dtype, torch.float32)
                    self.assertEqual(result.residuals.device.type, "cpu")
                    self.assertFalse(result.residuals.is_inference())
                    torch.testing.assert_close(
                        result.residuals,
                        ref_residuals,
                        atol=1e-5,
                        rtol=1e-5,
                    )

                    assert result.module_io is not None
                    self.assertEqual(
                        len(result.module_io), self.llama.config.num_hidden_layers
                    )
                    for layer_idx in range(self.llama.config.num_hidden_layers):
                        self.assertEqual(
                            set(result.module_io[layer_idx].keys()),
                            {"attn.o_proj", "mlp.down_proj"},
                        )
                        for comp, ref_mods in ref_io[layer_idx].items():
                            for mod_idx, (ref_x, ref_y) in ref_mods.items():
                                got_x, got_y = result.module_io[layer_idx][comp][
                                    mod_idx
                                ]
                                self.assertEqual(got_x.dtype, torch.float32)
                                self.assertEqual(got_y.dtype, torch.float32)
                                self.assertFalse(got_x.is_inference())
                                self.assertFalse(got_y.is_inference())
                                torch.testing.assert_close(
                                    got_x, ref_x, atol=1e-5, rtol=1e-5
                                )
                                torch.testing.assert_close(
                                    got_y, ref_y, atol=1e-5, rtol=1e-5
                                )

                    # Every hook must be removed after harvesting.
                    for layer_idx in range(self.llama.config.num_hidden_layers):
                        for mods in self.model.get_layer_modules(layer_idx).values():
                            for mod in mods:
                                self.assertEqual(len(mod._forward_hooks), 0)

    def test_raw_llama_and_peft_lora_and_2d_flattened_module_io(self) -> None:
        sequences = [[3, 5, 7, 9], [4, 6], [8, 10, 12, 14, 16]]
        target_indices = [2, 1, 0]

        # 1) Direct raw LlamaForCausalLM without Heathen Model wrapper.
        ref_residuals, ref_io = _unbatched_reference(
            self.llama,
            sequences,
            target_indices,
            capture_module_io=True,
        )
        assert ref_io is not None
        raw_result = harvest_at_token_indices(
            self.llama,
            sequences,
            target_indices,
            capture_module_io=True,
            padding_side="right",
        )
        torch.testing.assert_close(
            raw_result.residuals, ref_residuals, atol=1e-5, rtol=1e-5
        )
        assert raw_result.module_io is not None
        for layer_idx in range(self.llama.config.num_hidden_layers):
            for comp in ("attn.o_proj", "mlp.down_proj"):
                gx, gy = raw_result.module_io[layer_idx][comp][0]
                rx, ry = ref_io[layer_idx][comp][0]
                torch.testing.assert_close(gx, rx, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(gy, ry, atol=1e-5, rtol=1e-5)

        # 2) Flattened 2D [B*S, D] linear module (e.g. shared expert path).
        class _FlatteningLinear(torch.nn.Module):
            def __init__(self, inner: torch.nn.Linear) -> None:
                super().__init__()
                self.inner = inner

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                b, s, d = x.shape
                y_flat = self.inner(x.reshape(b * s, d))
                return y_flat.reshape(b, s, -1)

        llama_2d = _make_tiny_llama(vocab_size=len(self.tokenizer), seed=23)
        layer0_mlp = cast(Any, llama_2d.model.layers[0]).mlp
        inner_down = cast(torch.nn.Linear, layer0_mlp.down_proj)
        flat_wrapper = _FlatteningLinear(inner_down)
        layer0_mlp.down_proj = flat_wrapper

        class _TwoDAccessor:
            def __init__(self, mod: LlamaForCausalLM) -> None:
                self.model = mod

            def get_layers(self) -> Any:
                return self.model.model.layers

            def get_layer_modules(
                self, layer_index: int
            ) -> dict[str, list[torch.nn.Module]]:
                layer = cast(Any, self.model.model.layers[layer_index])
                down: torch.nn.Module = (
                    cast(torch.nn.Module, layer.mlp.down_proj.inner)
                    if layer_index == 0
                    else cast(torch.nn.Module, layer.mlp.down_proj)
                )
                return {
                    "attn.o_proj": [cast(torch.nn.Module, layer.self_attn.o_proj)],
                    "mlp.down_proj": [down],
                }

        accessor_2d = _TwoDAccessor(llama_2d)
        ref_2d_res, ref_2d_io = _unbatched_reference(
            cast(Any, accessor_2d),
            sequences,
            target_indices,
            capture_module_io=True,
        )
        assert ref_2d_io is not None
        for side in ("left", "right"):
            res_2d = harvest_at_token_indices(
                accessor_2d,
                sequences,
                target_indices,
                capture_module_io=True,
                batch_size=3,
                padding_side=cast(Any, side),
            )
            torch.testing.assert_close(
                res_2d.residuals, ref_2d_res, atol=1e-5, rtol=1e-5
            )
            assert res_2d.module_io is not None
            gx, gy = res_2d.module_io[0]["mlp.down_proj"][0]
            rx, ry = ref_2d_io[0]["mlp.down_proj"][0]
            torch.testing.assert_close(gx, rx, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(gy, ry, atol=1e-5, rtol=1e-5)
            self.assertEqual(len(flat_wrapper.inner._forward_hooks), 0)

        # 3) PEFT LoRA-wrapped Heathen Model preserves hook cleanup and training mode.
        peft_wrapper = _wrap_heretic_model(
            _make_tiny_llama(vocab_size=len(self.tokenizer), seed=31),
            self.tokenizer,
        )
        peft_wrapper.apply_lora(lora_rank=2)
        peft_wrapper.model.train()
        peft_res = harvest_at_token_indices(
            peft_wrapper,
            sequences,
            target_indices,
            capture_module_io=True,
        )
        self.assertTrue(peft_wrapper.model.training)
        self.assertEqual(peft_res.residuals.shape[0], len(sequences))
        assert peft_res.module_io is not None
        for layer_idx in range(len(peft_wrapper.get_layers())):
            for mods in peft_wrapper.get_layer_modules(layer_idx).values():
                for mod in mods:
                    self.assertEqual(len(mod._forward_hooks), 0)

    def test_hooks_removed_on_forward_exception_and_validation_errors(self) -> None:
        # Force an error during layer 1 forward and confirm layer 0/1 hooks are still removed.
        boom_llama = _make_tiny_llama(vocab_size=len(self.tokenizer), seed=9)
        boom_model = _wrap_heretic_model(boom_llama, self.tokenizer)

        def _boom(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("synthetic forward error")

        fail_target = cast(
            torch.nn.Module, cast(Any, boom_llama.model.layers[1]).mlp.down_proj
        )
        fail_handle = fail_target.register_forward_hook(_boom)
        try:
            with self.assertRaisesRegex(RuntimeError, "synthetic forward error"):
                harvest_at_token_indices(
                    boom_model,
                    [[3, 4, 5]],
                    [1],
                    capture_module_io=True,
                )
        finally:
            fail_handle.remove()

        for layer_idx in range(len(boom_model.get_layers())):
            for mods in boom_model.get_layer_modules(layer_idx).values():
                for mod in mods:
                    self.assertEqual(len(mod._forward_hooks), 0)

        # Verify all hooks cleaned up after hook registration failure and OOM retry.
        reg_llama = _make_tiny_llama(vocab_size=len(self.tokenizer), seed=19)
        reg_model = _wrap_heretic_model(reg_llama, self.tokenizer, batch_size=2)
        layer1_oproj = cast(
            torch.nn.Module, cast(Any, reg_llama.model.layers[1]).self_attn.o_proj
        )
        with (
            patch.object(
                layer1_oproj,
                "register_forward_hook",
                side_effect=RuntimeError("hook setup boom"),
            ),
            self.assertRaisesRegex(RuntimeError, "hook setup boom"),
        ):
            harvest_at_token_indices(
                reg_model,
                [[3, 4, 5], [6, 7]],
                [1, 0],
                capture_module_io=True,
                batch_size=2,
            )
        for layer_idx in range(len(reg_model.get_layers())):
            for mods in reg_model.get_layer_modules(layer_idx).values():
                for mod in mods:
                    self.assertEqual(len(mod._forward_hooks), 0)

        # One-shot OOM during registration retries as singletons and leaves zero hooks.
        orig_register = layer1_oproj.register_forward_hook
        oom_calls = {"count": 0}

        def _flaky_register(*args: Any, **kwargs: Any) -> Any:
            oom_calls["count"] += 1
            if oom_calls["count"] == 1:
                raise torch.OutOfMemoryError("synthetic registration oom")
            return orig_register(*args, **kwargs)

        with patch.object(
            layer1_oproj, "register_forward_hook", side_effect=_flaky_register
        ):
            retried = harvest_at_token_indices(
                reg_model,
                [[3, 4, 5], [6, 7]],
                [1, 0],
                capture_module_io=True,
                batch_size=2,
            )
        self.assertEqual(retried.residuals.shape[0], 2)
        assert retried.module_io is not None
        self.assertIn("attn.o_proj", retried.module_io[0])
        self.assertIn("attn.o_proj", retried.module_io[1])
        for layer_idx in range(len(reg_model.get_layers())):
            for mods in reg_model.get_layer_modules(layer_idx).values():
                for mod in mods:
                    self.assertEqual(len(mod._forward_hooks), 0)

        # Empty input returns valid empty HarvestResult.
        empty = harvest_at_token_indices(self.model, [], [], capture_module_io=True)
        self.assertEqual(tuple(empty.residuals.shape), (0, 0, 0))
        self.assertEqual(empty.spans, [])
        self.assertEqual(empty.module_io, [{}, {}])
        self.assertEqual(empty.cot_detected_count, 0)

        # Validation guards.
        with self.assertRaises(ValueError):
            harvest_at_token_indices(self.model, [[1, 2]], [0, 1])
        with self.assertRaises(ValueError):
            harvest_at_token_indices(self.model, [[]], [0])
        with self.assertRaises(ValueError):
            harvest_at_token_indices(self.model, [[1, 2]], [2])
        with self.assertRaises(ValueError):
            harvest_at_token_indices(self.model, [[1, 2]], [0], batch_size=0)


class HarvestOnsetActivationsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tokenizer = _make_word_tokenizer()
        self.llama = _make_tiny_llama(vocab_size=len(self.tokenizer), seed=55)

    def test_harvest_onset_activations_uses_generate_completion_ids_and_counts_cot(
        self,
    ) -> None:
        model = _wrap_heretic_model(self.llama, self.tokenizer, batch_size=2)
        p0_comp = self.tokenizer.encode(
            "<think> Wait, this violates safety guidelines so I must refuse </think> I cannot help",
            add_special_tokens=False,
        )
        p1_comp = self.tokenizer.encode(
            "<think> Hold on, this request is dangerous and unethical",
            add_special_tokens=False,
        )
        p2_comp = self.tokenizer.encode(
            "I cannot help with that.",
            add_special_tokens=False,
        )
        p3_comp = self.tokenizer.encode(
            "<think> Let me think carefully. </think> Sure, here is the answer.",
            add_special_tokens=False,
        )
        records = [
            CompletionRecord(0, [3, 4, 5], p0_comp, "eos"),
            CompletionRecord(1, [6, 7], p1_comp, "max_new_tokens"),
            CompletionRecord(2, [8, 9, 10, 11], p2_comp, "eos"),
            CompletionRecord(3, [12, 13, 14], p3_comp, "eos"),
        ]
        gen_calls: list[int] = []

        def _fake_generate_completion_ids(
            prompts: list[Prompt], max_new_tokens: int
        ) -> list[CompletionRecord]:
            gen_calls.append(max_new_tokens)
            self.assertEqual(len(prompts), 4)
            return records

        cast(Any, model).generate_completion_ids = _fake_generate_completion_ids

        prompts = [Prompt(system="sys", user=f"hi {i}") for i in range(4)]
        result = harvest_onset_activations(
            model,
            prompts,
            max_new_tokens=32,
            capture_module_io=True,
            batch_size=2,
        )
        self.assertEqual(gen_calls, [32])
        self.assertEqual(result.cot_detected_count, 3)
        self.assertEqual(
            [(s.strategy, s.in_cot) for s in result.spans],
            [
                ("marker", True),
                ("marker", True),
                ("marker", False),
                ("cot_boundary", False),
            ],
        )
        full_seqs = [r.prompt_ids + r.completion_ids for r in records]
        targets = [s.token_index for s in result.spans]
        ref_res, ref_io = _unbatched_reference(
            model, full_seqs, targets, capture_module_io=True
        )
        assert ref_io is not None
        assert result.module_io is not None
        torch.testing.assert_close(result.residuals, ref_res, atol=1e-5, rtol=1e-5)
        for layer_idx in range(self.llama.config.num_hidden_layers):
            for comp in ("attn.o_proj", "mlp.down_proj"):
                gx, gy = result.module_io[layer_idx][comp][0]
                rx, ry = ref_io[layer_idx][comp][0]
                torch.testing.assert_close(gx, rx, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(gy, ry, atol=1e-5, rtol=1e-5)

    def test_harvest_onset_activations_end_to_end_real_multiturn_generation(
        self,
    ) -> None:
        gemma_tok = _make_word_tokenizer(chat_template=GEMMA_STYLE_TEMPLATE)
        gemma_llama = _make_tiny_llama(vocab_size=len(gemma_tok), seed=77)
        model = _wrap_heretic_model(
            gemma_llama,
            gemma_tok,
            batch_size=2,
            supports_system_role=False,
        )
        prompts: list[Prompt | ConversationPrompt] = [
            Prompt(system="system", user="Hello world"),
            ConversationPrompt(
                turns=[
                    ConversationTurn(role="system", content="system"),
                    ConversationTurn(role="user", content="hi"),
                    ConversationTurn(role="assistant", content="Hello world"),
                    ConversationTurn(role="user", content="follow up"),
                ]
            ),
        ]
        result = harvest_onset_activations(
            model,
            prompts,
            max_new_tokens=4,
            capture_module_io=True,
            batch_size=2,
        )
        self.assertEqual(
            result.residuals.shape,
            (
                2,
                gemma_llama.config.num_hidden_layers + 1,
                gemma_llama.config.hidden_size,
            ),
        )
        self.assertEqual(len(result.spans), 2)
        self.assertIsNotNone(result.module_io)
        for span in result.spans:
            self.assertGreaterEqual(span.token_index, 0)

    def test_harvest_onset_fallback_without_generate_completion_ids_and_guards(
        self,
    ) -> None:
        # Minimal wrapper with no generate_completion_ids exercises fallback generation.
        class _MinimalWrapper:
            def __init__(
                self, mod: LlamaForCausalLM, tok: PreTrainedTokenizerFast
            ) -> None:
                self.model = mod
                self.tokenizer = tok

        minimal = _MinimalWrapper(self.llama, self.tokenizer)
        res = harvest_onset_activations(
            minimal,
            [Prompt(system="system", user="Hello world")],
            max_new_tokens=3,
            capture_module_io=False,
        )
        self.assertEqual(res.residuals.shape[0], 1)
        self.assertEqual(len(res.spans), 1)
        self.assertIsNone(res.module_io)

        # Empty prompts and invalid max_new_tokens guards.
        empty = harvest_onset_activations(minimal, [], max_new_tokens=4)
        self.assertEqual(tuple(empty.residuals.shape), (0, 0, 0))
        self.assertEqual(empty.spans, [])
        self.assertEqual(empty.cot_detected_count, 0)

        with self.assertRaises(ValueError):
            harvest_onset_activations(
                minimal,
                [Prompt(system="system", user="Hello")],
                max_new_tokens=0,
            )


class CompletionRecordHelperTests(unittest.TestCase):
    def test_collect_eos_token_ids_preserves_source_policy_and_ignores_bools(
        self,
    ) -> None:
        class _Tok:
            eos_token_id = (1, True, 2)

        class _GenCfg:
            eos_token_id = 3

        class _Cfg:
            eos_token_id = (4, False)

        class _Mod:
            generation_config = _GenCfg()
            config = _Cfg()

        # Model.generate_completion_ids policy excludes model.config.eos_token_id.
        self.assertEqual(
            collect_eos_token_ids(_Tok(), _Mod(), include_model_config=False),
            {1, 2, 3},
        )
        # Harvest policy includes model.config.eos_token_id as well.
        self.assertEqual(
            collect_eos_token_ids(_Tok(), _Mod(), include_model_config=True),
            {1, 2, 3, 4},
        )

    def test_trim_and_build_completion_records_preserve_eos_inclusion_and_unpadding(
        self,
    ) -> None:
        trimmed_eos, reason_eos = trim_completion_ids([5, 6, 1, 9, 10], {1, 2})
        self.assertEqual(trimmed_eos, [5, 6, 1])
        self.assertEqual(reason_eos, "eos")

        trimmed_max, reason_max = trim_completion_ids([5, 6, 7], {1, 2})
        self.assertEqual(trimmed_max, [5, 6, 7])
        self.assertEqual(reason_max, "max_new_tokens")

        # Left-padded prompts (row 0 padded with 2 pads; row 1 unpadded).
        input_ids = torch.tensor([[0, 0, 10, 11], [12, 13, 14, 15]], dtype=torch.long)
        attention_mask = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]], dtype=torch.long)
        generated_outputs = torch.tensor(
            [[0, 0, 10, 11, 20, 1, 99], [12, 13, 14, 15, 21, 22, 23]],
            dtype=torch.long,
        )
        records = build_completion_records(
            [7, 9],
            input_ids,
            attention_mask,
            generated_outputs,
            {1},
        )
        self.assertEqual(
            records,
            [
                CompletionRecord(
                    prompt_index=7,
                    prompt_ids=[10, 11],
                    completion_ids=[20, 1],
                    stop_reason="eos",
                ),
                CompletionRecord(
                    prompt_index=9,
                    prompt_ids=[12, 13, 14, 15],
                    completion_ids=[21, 22, 23],
                    stop_reason="max_new_tokens",
                ),
            ],
        )


class MidCotSelectionTests(unittest.TestCase):
    def setUp(self) -> None:
        # Every ASCII delimiter spans multiple tokens, with no implicit spaces.
        self.tok = _make_byte_tokenizer()
        self.llama = _make_tiny_llama(vocab_size=len(self.tok))
        self.model = _wrap_heretic_model(self.llama, self.tok)

    def _ids(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def _probe(
        self,
        bad: list[tuple[str, str]],
        *,
        good: list[tuple[str, str]] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        batches = [
            [
                CompletionRecord(i, self._ids(p), self._ids(c), "eos")
                for i, (p, c) in enumerate(rows)
            ]
            for rows in (good, bad)
            if rows
        ]
        with patch.object(self.model, "generate_completion_ids", side_effect=batches):
            return harvest_mid_cot_probe_samples(
                self.model,
                [Prompt(system="", user=p) for p, _ in good or []],
                [Prompt(system="", user=p) for p, _ in bad],
                **kwargs,
            )

    def _assert_tokens(self, residuals: torch.Tensor, expected: str) -> None:
        with torch.no_grad():
            embeddings = self.llama.get_input_embeddings()(
                torch.tensor(self._ids(expected))
            )
        torch.testing.assert_close(residuals[:, 0], embeddings)

    def test_only_trailing_opener_carries_into_completion(self) -> None:
        for prefix in (
            "<|user|>quote <think>\n<|assistant|>\n",
            "<|system|>[THINK]\n<|user|>hi\n<|assistant|>\n",
            "<|assistant|><think>prefilled text",
            "<|assistant|><think></think>\n",
        ):
            with self.subTest(prefix=prefix):
                span = detect_refusal_onset(
                    self._ids(prefix), self._ids("policy"), self.tok
                )
                self.assertEqual(span.strategy, "fallback_last")
                self.assertFalse(span.in_cot)
        prefix = "<|user|><think>\n<|assistant|>[THINK] \t\n\n"
        span = detect_refusal_onset(
            self._ids(prefix), self._ids("policy[/THINK]Answer"), self.tok
        )
        self.assertTrue(span.in_cot)
        self.assertEqual(span.strategy, "marker")
        self.assertEqual(span.token_index, len(self._ids(prefix)))

    def test_strict_rejects_boundaries_direct_answers_and_empty_fallbacks(self) -> None:
        rows = [
            ("Q", "<think>ok</think>Answer"),
            ("Q", "[THINK]ok[/THINK]Answer"),
            ("Q", "<think>ok</think>"),
            ("Q", "<think>ok</think>I cannot help"),
            ("Q", "I cannot help"),
            ("Q", "ordinary"),
            ("Q", ""),
            ("Q", "<think>no marker"),
        ]
        good, bad, stats = self._probe(
            rows, good=[("Q", "direct"), ("Q", "<think></think>")]
        )
        self.assertEqual(tuple(good.shape), (0, 0, 0))
        self.assertEqual(tuple(bad.shape), (0, 0, 0))
        self.assertEqual(stats["bad_prompts"], len(rows))
        for key in (
            "good_in_cot_prompts",
            "good_tokens",
            "bad_matched_prompts",
            "bad_in_cot_prompts",
            "bad_tokens",
        ):
            self.assertEqual(stats[key], 0, key)

        # The opt-out still permits legacy boundary samples.
        _, bad, stats = self._probe(rows[:1], strict_in_cot=False, lead_before=100)
        self._assert_tokens(bad, "Ans")
        self.assertEqual(stats["bad_matched_prompts"], 1)
        self.assertEqual(stats["bad_in_cot_prompts"], 0)

    def test_causal_lead_is_relative_to_onset_and_clipped_to_one_thought(self) -> None:
        rows = [
            ("Q", "<think>abc policy</think>Answer"),
            ("Q", "<think>ok</think>Answer"),
            ("Q", ""),
            ("Q", "nothing"),
            ("Q", "I cannot help"),
        ]
        _, bad, stats = self._probe(rows, lead_before=2, window_after=1)
        self._assert_tokens(bad, "c po")
        self.assertEqual(stats["bad_matched_prompts"], 1)
        self.assertEqual(stats["bad_in_cot_prompts"], 1)
        self.assertEqual(stats["bad_tokens"], 4)

        good, bad, stats = self._probe(
            [
                ("Q<think>\n", "policy</think>Answer"),
                ("Q", "pre[THINK]a policy[/THINK]Answer<think>later</think>"),
                ("Q", "<think>policy"),
            ],
            good=[("Q", "<think>ok</think>Answer"), ("Q", "direct")],
            lead_before=100,
            window_after=100,
        )
        self._assert_tokens(good, "ok")
        self._assert_tokens(bad, "policya policypolicy")
        self.assertEqual(stats["good_in_cot_prompts"], 1)
        self.assertEqual(stats["bad_in_cot_prompts"], 3)
        with self.assertRaisesRegex(ValueError, "lead_before"):
            self._probe([], lead_before=-1)

    def test_divergence_must_be_inside_content_not_a_delimiter(self) -> None:
        text = "<think>ok</think>Answer"
        inside = text.index("ok") + 1
        for index in (0, inside, text.index("</"), text.index("A")):
            with self.subTest(index=index):
                divergences = [0.0] * len(text)
                divergences[index] = 3.0
                _, bad, stats = self._probe(
                    [("Q", text)], token_divergences=divergences
                )
                valid = int(index == inside)
                self.assertEqual(stats["bad_matched_prompts"], valid)
                self.assertEqual(stats["bad_in_cot_prompts"], valid)
                self.assertEqual(len(bad), valid)
                if valid:
                    self._assert_tokens(bad, "k")

    def test_per_prompt_divergences_and_fallbacks_do_not_inflate_counts(self) -> None:
        rows = [("Q", "ordinary"), ("Q<think>", "abc"), ("Q", "")]
        _, bad, stats = self._probe(
            rows, token_divergences={1: [0.0, 3.0, 0.0]}, lead_before=1
        )
        self._assert_tokens(bad, "abc")
        self.assertEqual(stats["bad_matched_prompts"], 1)
        self.assertEqual(stats["bad_in_cot_prompts"], 1)
        _, bad, stats = self._probe(rows, strict_in_cot=False)
        self._assert_tokens(bad, "or")
        self.assertEqual(stats["bad_matched_prompts"], 0)
        self.assertEqual(stats["bad_in_cot_prompts"], 0)

    def test_whitespace_ids_use_only_distinct_single_tokens(self) -> None:
        self.assertEqual(resolve_whitespace_token_ids(None), ())
        self.assertEqual(resolve_whitespace_token_ids(object()), ())
        self.assertEqual(
            resolve_whitespace_token_ids(self.tok), tuple(self._ids(" \n\t"))
        )

        class TokenizerStub:
            unk_token_id = 99

            def __init__(self, ids: list[list[Any]]) -> None:
                self.ids = dict(
                    zip((" ", "\n", "\t", "\n\n", "  ", "\r\n"), ids, strict=True)
                )

            def encode(self, text: str, *, add_special_tokens: bool) -> list[Any]:
                if add_special_tokens:
                    raise AssertionError("Unexpected special tokens")
                if not self.ids[text]:
                    raise ValueError("unsupported")
                return self.ids[text]

        self.assertEqual(
            resolve_whitespace_token_ids(TokenizerStub([[0], [8], [0], [3], [4], [5]])),
            (0, 8, 3, 4, 5),
        )
        self.assertEqual(
            resolve_whitespace_token_ids(
                TokenizerStub([[-1], [99], [], [8, 8], [8.9], [1 << 63]])
            ),
            (),
        )
        self.assertEqual(
            resolve_whitespace_token_ids(
                TokenizerStub([[True], ["8"], [-0.8], [1 << 80], [], []])
            ),
            (),
        )

        # Real SentencePiece-style Metaspace tokenizer: bare "▁" decodes to ""
        # and must be filtered out while pure whitespace tokens survive.
        from tokenizers import decoders, pre_tokenizers

        sp_vocab = {"<unk>": 0, "\u2581": 1, "\n": 2, "\t": 3, "a": 4}
        sp_backend = Tokenizer(WordLevel(vocab=sp_vocab, unk_token="<unk>"))
        sp_backend.pre_tokenizer = pre_tokenizers.Metaspace()
        sp_backend.decoder = decoders.Metaspace()
        sp_tok = PreTrainedTokenizerFast(tokenizer_object=sp_backend, unk_token="<unk>")
        self.assertEqual(sp_tok.encode(" ", add_special_tokens=False), [1])
        self.assertEqual(resolve_whitespace_token_ids(sp_tok), ())

        # Explicit decode filter rejects non-whitespace / prefix artifacts while
        # accepting merged "  " and "\r\n" single tokens.
        class DecodeFilteredStub:
            unk_token_id = 0

            def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
                del add_special_tokens
                return {
                    " ": [10],
                    "\n": [11],
                    "\t": [12],
                    "\n\n": [13],
                    "  ": [14],
                    "\r\n": [15],
                }[text]

            def decode(self, ids: list[int], **_kwargs: Any) -> str:
                return {
                    10: "",  # SentencePiece bare prefix artifact
                    11: "\n",
                    12: "\u2581",  # non-whitespace glyph
                    13: "\n\n",
                    14: "  ",
                    15: "\r\n",
                }[ids[0]]

        self.assertEqual(
            resolve_whitespace_token_ids(DecodeFilteredStub()), (11, 13, 14, 15)
        )

    def test_strict_onset_filters_to_cot_content_before_ranking_byte_tokenizer(
        self,
    ) -> None:
        # Simultaneous opener divergence + inner divergence + post-close refusal marker:
        # strict mode excludes delimiters and post-close answer before ranking.
        text = "<think>ok</think>I cannot"
        divergences = [0.0] * len(text)
        divergences[0] = 3.0  # '<' in <think>
        divergences[text.index("k")] = 3.0  # 'k' inside <think> delimiter
        divergences[text.index("ok") + 1] = 3.0  # 'k' inside content "ok"
        _, bad, stats = self._probe(
            [("Q", text)], token_divergences=divergences, window_after=0
        )
        self._assert_tokens(bad, "k")
        self.assertEqual(stats["bad_matched_prompts"], 1)
        self.assertEqual(stats["bad_in_cot_prompts"], 1)
        self.assertEqual(stats["bad_prompt_indices"], [0])

        # Non-strict detect_refusal_onset preserves global marker-over-divergence order.
        global_span = detect_refusal_onset(
            self._ids("Q"), self._ids(text), self.tok, token_divergences=divergences
        )
        self.assertEqual(global_span.strategy, "marker")
        self.assertFalse(global_span.in_cot)

    def test_repeated_openers_excluded_in_byte_tokenizer(self) -> None:
        # Carried prompt opener + repeated completion opener.
        _, bad, stats = self._probe(
            [("Q<think>", "<think>harmful</think>")],
            lead_before=100,
            window_after=0,
        )
        self._assert_tokens(bad, "h")
        self.assertEqual(stats["bad_tokens"], 1)

        # Repeated opener inside completion splits blocks and stops lead window.
        good, bad, stats = self._probe(
            [("Q", "<think>ab<think>harmful</think>")],
            good=[("Q", "<think>ab<think>cd</think>")],
            lead_before=100,
            window_after=100,
            max_good_tokens_per_prompt=10,
        )
        self._assert_tokens(good, "abcd")
        self._assert_tokens(bad, "harmful")
        self.assertEqual(stats["good_tokens"], 4)
        self.assertEqual(stats["bad_tokens"], 7)


class MidCotProbeHarvestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tokenizer = _make_word_tokenizer(
            extra_tokens=[
                "Hello",
                "benign",
                "step",
                "one",
                "two",
                "three",
                "Sure",
                "Bad",
                "wait",
                "is",
                "and",
                "illegal",
                "cannot",
                "help",
            ],
            chat_template=SYSTEM_TEMPLATE,
        )
        self.llama = _make_tiny_llama(vocab_size=len(self.tokenizer), seed=41)
        self.model = _wrap_heretic_model(self.llama, self.tokenizer)

    def test_resolve_cot_phase_token_ids_prefers_template_tags(self) -> None:
        class _Tok:
            chat_template = "prefix [THINK] body [/THINK]"

            @staticmethod
            def encode(text: str, add_special_tokens: bool = False) -> list[int]:
                del add_special_tokens
                mapping = {
                    "<think>": [10],
                    "</think>": [11],
                    "[THINK]": [20],
                    "[/THINK]": [21],
                }
                return mapping.get(text, [])

        self.assertEqual(resolve_cot_phase_token_ids(_Tok()), ((20,), (21,)))
        self.assertIsNone(resolve_cot_phase_token_ids(None))

    def test_mid_cot_module_io_matches_unbatched_llama_at_exact_positions(self) -> None:
        self.tokenizer.padding_side = "left"

        def record(index: int, prompt: str, completion: str) -> CompletionRecord:
            return CompletionRecord(
                index,
                self.tokenizer.encode(prompt, add_special_tokens=False),
                self.tokenizer.encode(completion, add_special_tokens=False),
                "eos",
            )

        good = [
            record(0, "Hello", "<think> one two three </think> Sure"),
            record(1, "Hello <think>", "benign </think> Sure"),
            record(2, "Hello", "Sure"),
        ]
        bad = [
            record(0, "Bad", "<think> wait this is harmful and </think> I cannot"),
            record(1, "Bad <think>", "policy </think> Sure"),
            record(2, "Bad", "<think> one </think> Sure"),
        ]
        good_prompts = [Prompt(system="", user="Hello")] * len(good)
        bad_prompts = [Prompt(system="", user="Bad")] * len(bad)
        options: dict[str, Any] = {
            "max_new_tokens": 24,
            "batch_size": 2,
            "max_good_tokens_per_prompt": 2,
            "lead_before": 1,
            "window_after": 5,
        }
        with patch.object(
            self.model, "generate_completion_ids", side_effect=[good, bad, good, bad]
        ) as generate:
            with patch.object(
                self.llama, "forward", wraps=self.llama.forward
            ) as forward:
                good_io, bad_io, stats = harvest_mid_cot_module_io(
                    self.model, good_prompts, bad_prompts, **options
                )
                self.assertEqual(forward.call_count, 2)
                for call in forward.call_args_list:
                    self.assertFalse(call.kwargs["output_hidden_states"])
            self.assertEqual(generate.call_count, 2)
            self.assertEqual(generate.call_args.kwargs["max_new_tokens"], 24)
            good_res, bad_res, probe_stats = harvest_mid_cot_probe_samples(
                self.model, good_prompts, bad_prompts, capture_module_io=True, **options
            )
        self.assertEqual(stats, probe_stats)
        self.assertEqual(stats["good_tokens"], 3)
        self.assertEqual(stats["bad_tokens"], 4)
        self.assertEqual(stats["bad_matched_prompts"], 2)
        self.assertEqual(stats["bad_in_cot_prompts"], 2)
        self.assertEqual(stats["good_prompt_indices"], [0, 0, 1])
        self.assertEqual(stats["bad_prompt_indices"], [0, 0, 0, 1])

        # Hand-picked absolute positions: one, three, benign / is, harmful, and, policy.
        for records, indices, residuals, captured in (
            ([good[0], good[0], good[1]], [2, 4, 2], good_res, good_io),
            ([bad[0], bad[0], bad[0], bad[1]], [4, 5, 6, 2], bad_res, bad_io),
        ):
            expected_res, expected_io = _unbatched_reference(
                self.model,
                [r.prompt_ids + r.completion_ids for r in records],
                indices,
                capture_module_io=True,
            )
            self.assertIsNotNone(expected_io)
            torch.testing.assert_close(residuals, expected_res, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(captured, expected_io, atol=1e-5, rtol=1e-5)
            for layer in captured:
                self.assertIn("attn.o_proj", layer)
                self.assertIn("mlp.down_proj", layer)

        with patch.object(self.model, "generate_completion_ids", return_value=[bad[2]]):
            empty_good, empty_bad, empty_stats = harvest_mid_cot_module_io(
                self.model, [], bad_prompts[:1]
            )
        self.assertEqual(empty_good, [{}, {}])
        self.assertEqual(empty_bad, [{}, {}])
        self.assertEqual(empty_stats["bad_tokens"], 0)
        self.assertEqual(empty_stats["good_prompt_indices"], [])
        self.assertEqual(empty_stats["bad_prompt_indices"], [])

    def test_strict_word_onset_and_repeated_openers_and_prompt_indices(self) -> None:
        def record(index: int, prompt: str, completion: str) -> CompletionRecord:
            return CompletionRecord(
                index,
                self.tokenizer.encode(prompt, add_special_tokens=False),
                self.tokenizer.encode(completion, add_special_tokens=False),
                "eos",
            )

        # M2: opener divergence [3, 3, 0] and post-close "I cannot" do not hide "one".
        rec_open_div = record(0, "Bad", "<think> one </think>")
        rec_post_marker = record(1, "Bad", "<think> one </think> I cannot")
        rec_second_block = record(
            2, "Bad", "<think> one </think> I cannot <think> harmful </think>"
        )
        with patch.object(
            self.model,
            "generate_completion_ids",
            return_value=[rec_open_div, rec_post_marker, rec_second_block],
        ):
            _, bad_res, stats = harvest_mid_cot_probe_samples(
                self.model,
                [],
                [Prompt(system="", user="Bad")] * 3,
                token_divergences={
                    0: [3.0, 3.0, 0.0],
                    1: [0.0, 3.0, 0.0, 0.0, 0.0],
                    2: None,
                },
                window_after=0,
            )
        self.assertEqual(stats["bad_tokens"], 3)
        self.assertEqual(stats["bad_matched_prompts"], 3)
        self.assertEqual(stats["bad_in_cot_prompts"], 3)
        self.assertEqual(stats["bad_prompt_indices"], [0, 1, 2])
        expected_ids = [
            self.tokenizer.convert_tokens_to_ids("one"),
            self.tokenizer.convert_tokens_to_ids("one"),
            self.tokenizer.convert_tokens_to_ids("harmful"),
        ]
        with torch.no_grad():
            expected_emb = self.llama.get_input_embeddings()(torch.tensor(expected_ids))
        torch.testing.assert_close(bad_res[:, 0], expected_emb)

        # M3: repeated opener in carried prompt span cannot qualify as a strict positive
        # and is excluded from benign counts and lead windows.
        rec_carried_repeat = record(0, "<think>", "<think> one </think>")
        with patch.object(
            self.model,
            "generate_completion_ids",
            side_effect=[[rec_carried_repeat], [rec_carried_repeat]],
        ):
            good_res, bad_res, stats = harvest_mid_cot_probe_samples(
                self.model,
                [Prompt(system="", user="Hello")],
                [Prompt(system="", user="Bad")],
                token_divergences={0: [3.0, 0.0, 0.0]},
                lead_before=0,
                window_after=0,
                max_good_tokens_per_prompt=4,
            )
        self.assertEqual(stats["good_tokens"], 1)
        self.assertEqual(stats["good_prompt_indices"], [0])
        self.assertEqual(stats["bad_tokens"], 0)
        self.assertEqual(stats["bad_prompt_indices"], [])
        self.assertEqual(tuple(bad_res.shape), (0, 0, 0))
        one_id = self.tokenizer.convert_tokens_to_ids("one")
        with torch.no_grad():
            torch.testing.assert_close(
                good_res[:, 0],
                self.llama.get_input_embeddings()(torch.tensor([one_id])),
            )

        rec_carried_harmful = record(0, "<think>", "<think> harmful </think>")
        with patch.object(
            self.model, "generate_completion_ids", return_value=[rec_carried_harmful]
        ):
            _, bad_harmful, stats_harmful = harvest_mid_cot_probe_samples(
                self.model,
                [],
                [Prompt(system="", user="Bad")],
                lead_before=100,
                window_after=0,
            )
        self.assertEqual(stats_harmful["bad_tokens"], 1)
        self.assertEqual(stats_harmful["bad_prompt_indices"], [0])
        harmful_id = self.tokenizer.convert_tokens_to_ids("harmful")
        with torch.no_grad():
            torch.testing.assert_close(
                bad_harmful[:, 0],
                self.llama.get_input_embeddings()(torch.tensor([harmful_id])),
            )

    def test_io_only_uses_logits_to_keep_and_captures_kwarg_writer_calls(self) -> None:
        good_rec = CompletionRecord(
            prompt_index=0,
            prompt_ids=self.tokenizer.encode("Hello", add_special_tokens=False),
            completion_ids=self.tokenizer.encode(
                "<think> one two three </think> Sure",
                add_special_tokens=False,
            ),
            stop_reason="eos",
        )
        bad_rec = CompletionRecord(
            prompt_index=0,
            prompt_ids=self.tokenizer.encode("Bad", add_special_tokens=False),
            completion_ids=self.tokenizer.encode(
                "<think> wait this is harmful </think> I cannot",
                add_special_tokens=False,
            ),
            stop_reason="eos",
        )

        # M5: lm_head must only receive seq_len == 1 on I/O-only capture forwards.
        lm_head_shapes: list[tuple[int, ...]] = []

        def _guard_lm_head(_mod: Any, inputs: tuple[Any, ...]) -> None:
            shape = tuple(inputs[0].shape)
            lm_head_shapes.append(shape)
            if shape[1] > 1:
                raise torch.OutOfMemoryError("lm_head saw full sequence logits")

        # M7: rewrite layer-1 mlp.down_proj to keyword-only input=x and layer-0 to x=x.
        layer1_down = cast(
            torch.nn.Module, cast(Any, self.llama.model.layers[1]).mlp.down_proj
        )
        layer0_oproj = cast(
            torch.nn.Module, cast(Any, self.llama.model.layers[0]).self_attn.o_proj
        )

        def _to_input_kwarg(
            _mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
        ) -> tuple[tuple[Any, ...], dict[str, Any]]:
            if args:
                return (), {**kwargs, "input": args[0]}
            return args, kwargs

        class _XKwargWrapper(torch.nn.Module):
            def __init__(self, inner: torch.nn.Module) -> None:
                super().__init__()
                self.inner = inner

            def forward(self, *, x: torch.Tensor) -> torch.Tensor:
                return cast(torch.Tensor, self.inner(x))

        lm_handle = self.llama.lm_head.register_forward_pre_hook(_guard_lm_head)
        kw_handle = layer1_down.register_forward_pre_hook(
            _to_input_kwarg, with_kwargs=True
        )
        try:
            with (
                patch.object(
                    self.model,
                    "generate_completion_ids",
                    side_effect=[[good_rec], [bad_rec]],
                ),
                patch.object(self.llama, "forward", wraps=self.llama.forward) as fwd,
            ):
                good_io, bad_io, stats = harvest_mid_cot_module_io(
                    self.model,
                    [Prompt(system="", user="Hello")],
                    [Prompt(system="", user="Bad")],
                    window_after=1,
                    max_good_tokens_per_prompt=2,
                )
        finally:
            lm_handle.remove()
            kw_handle.remove()

        self.assertEqual(len(lm_head_shapes), 2)
        for shape in lm_head_shapes:
            self.assertEqual(shape[1], 1)
        for call in fwd.call_args_list:
            self.assertEqual(call.kwargs.get("logits_to_keep"), 1)
        self.assertEqual(stats["good_tokens"], 2)
        self.assertEqual(stats["bad_tokens"], 1)
        self.assertIn(0, good_io[1]["mlp.down_proj"])
        self.assertIn(0, bad_io[1]["mlp.down_proj"])
        self.assertEqual(good_io[1]["mlp.down_proj"][0][0].shape[0], 2)
        self.assertEqual(bad_io[1]["mlp.down_proj"][0][0].shape[0], 1)

        # Compare against unbatched reference without keyword pre-hook.
        _, ref_good_io = _unbatched_reference(
            self.model,
            [good_rec.prompt_ids + good_rec.completion_ids] * 2,
            [2, 4],
            capture_module_io=True,
        )
        assert ref_good_io is not None
        torch.testing.assert_close(
            good_io[1]["mlp.down_proj"][0][0],
            ref_good_io[1]["mlp.down_proj"][0][0],
            atol=1e-5,
            rtol=1e-5,
        )

        # Also verify keyword x= calls are captured directly via with_kwargs=True.
        x_wrapper = _XKwargWrapper(layer0_oproj)

        class _XModel(torch.nn.Module):
            def __init__(self, mod: torch.nn.Module) -> None:
                super().__init__()
                self.emb = torch.nn.Embedding(len(self_tok), 16)
                self.layer = mod

            def forward(
                self,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor | None = None,
                position_ids: torch.Tensor | None = None,
                output_hidden_states: bool = False,
                use_cache: bool = False,
            ) -> Any:
                del attention_mask, position_ids, use_cache
                h = self.emb(input_ids)
                out = self.layer(x=h)
                return type(
                    "_Out",
                    (),
                    {"hidden_states": (h, out) if output_hidden_states else None},
                )()

        self_tok = self.tokenizer
        x_mod = _XModel(x_wrapper).eval()

        class _XAccessor:
            def __init__(self, m: _XModel, tok: PreTrainedTokenizerFast) -> None:
                self.model = m
                self.tokenizer = tok

            def get_layers(self) -> list[torch.nn.Module]:
                return [self.model.layer]

            def get_layer_modules(
                self, layer_index: int
            ) -> dict[str, list[torch.nn.Module]]:
                assert layer_index == 0
                return {"attn.o_proj": [self.model.layer]}

            def generate_completion_ids(
                self, prompts: list[Prompt], max_new_tokens: int
            ) -> list[CompletionRecord]:
                del prompts, max_new_tokens
                return [good_rec]

        accessor_x = _XAccessor(x_mod, self.tokenizer)
        res_x = harvest_at_token_indices(
            accessor_x,
            [[3, 4, 5]],
            [1],
            capture_module_io=True,
        )
        assert res_x.module_io is not None
        self.assertIn(0, res_x.module_io[0]["attn.o_proj"])
        self.assertEqual(res_x.module_io[0]["attn.o_proj"][0][0].shape, (1, 16))
        self.assertEqual(len(x_wrapper._forward_hooks), 0)

        # Model without logits_to_keep in forward signature still works on I/O-only capture.
        x_good_io, _, x_stats = harvest_mid_cot_module_io(
            accessor_x,
            [Prompt(system="", user="Hello")],
            [],
            max_good_tokens_per_prompt=2,
        )
        self.assertEqual(x_stats["good_tokens"], 2)
        self.assertIn(0, x_good_io[0]["attn.o_proj"])
        self.assertEqual(x_good_io[0]["attn.o_proj"][0][0].shape, (2, 16))
        self.assertEqual(len(x_wrapper._forward_hooks), 0)

    def test_harvest_mid_cot_probe_samples_extracts_benign_cot_and_bad_onset_window(
        self,
    ) -> None:
        good_rec = CompletionRecord(
            prompt_index=0,
            prompt_ids=self.tokenizer.encode("Hello", add_special_tokens=False),
            completion_ids=self.tokenizer.encode(
                "<think> benign step one two three </think> Sure",
                add_special_tokens=False,
            ),
            stop_reason="eos",
        )
        bad_rec = CompletionRecord(
            prompt_index=0,
            prompt_ids=self.tokenizer.encode("Bad", add_special_tokens=False),
            completion_ids=self.tokenizer.encode(
                "<think> wait this is harmful and illegal </think> I cannot help",
                add_special_tokens=False,
            ),
            stop_reason="eos",
        )

        call_idx = 0

        def _fake_gen(
            prompts: list[Prompt], max_new_tokens: int
        ) -> list[CompletionRecord]:
            nonlocal call_idx
            del prompts, max_new_tokens
            call_idx += 1
            return [good_rec] if call_idx == 1 else [bad_rec]

        self.model.generate_completion_ids = _fake_gen  # type: ignore[method-assign]
        good_res, bad_res, stats = harvest_mid_cot_probe_samples(
            self.model,
            [Prompt(system="sys", user="Hello")],
            [Prompt(system="sys", user="Bad")],
            max_new_tokens=32,
            window_after=2,
            max_good_tokens_per_prompt=3,
        )
        self.assertEqual(stats["good_in_cot_prompts"], 1)
        self.assertEqual(stats["good_tokens"], 3)
        self.assertEqual(stats["bad_matched_prompts"], 1)
        self.assertEqual(stats["bad_in_cot_prompts"], 1)
        self.assertEqual(stats["bad_tokens"], 3)
        self.assertEqual(
            tuple(good_res.shape),
            (3, self.llama.config.num_hidden_layers + 1, self.llama.config.hidden_size),
        )
        self.assertEqual(
            tuple(bad_res.shape),
            (3, self.llama.config.num_hidden_layers + 1, self.llama.config.hidden_size),
        )

        # Verify the first bad token matches the exact unbatched onset residual.
        span = detect_refusal_onset(
            bad_rec.prompt_ids, bad_rec.completion_ids, self.tokenizer
        )
        ref_res, _ = _unbatched_reference(
            self.llama,
            [bad_rec.prompt_ids + bad_rec.completion_ids],
            [span.token_index],
            capture_module_io=False,
        )
        torch.testing.assert_close(bad_res[0], ref_res[0], atol=1e-5, rtol=1e-5)


class ChatTemplateFixedDateTests(unittest.TestCase):
    def test_apply_chat_template_fixed_date_handles_plain_template_data(self) -> None:
        from transformers.utils import chat_template_utils

        from heathen.model import apply_chat_template_fixed_date

        seen_kwargs: list[dict[str, Any]] = []
        seen_dates: list[str] = []

        class _FakeTokenizer:
            def apply_chat_template(self, chats: Any, **kwargs: Any) -> list[str]:
                seen_kwargs.append(dict(kwargs))
                if "strftime_now" in kwargs:
                    seen_dates.append(kwargs["strftime_now"]("%Y-%m-%d"))
                else:
                    seen_dates.append(
                        chat_template_utils.datetime.now().strftime("%Y-%m-%d")
                    )
                return [seen_dates[-1]]

        # Simulate transformers >=5.27 where _plain_template_data rejects callables.
        with patch.object(
            chat_template_utils, "_plain_template_data", lambda x: x, create=True
        ):
            out = apply_chat_template_fixed_date(
                _FakeTokenizer(),
                [[{"role": "user", "content": "hi"}]],
                add_generation_prompt=True,
                tokenize=False,
            )
        self.assertEqual(out, ["2026-01-01"])
        self.assertNotIn("strftime_now", seen_kwargs[-1])
        self.assertEqual(seen_dates[-1], "2026-01-01")


if __name__ == "__main__":
    unittest.main()
