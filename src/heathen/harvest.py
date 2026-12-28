# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Mid-CoT and trigger-point activation harvesting with multi-turn prompt support."""

from __future__ import annotations

import math
import re
from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import torch
from torch import FloatTensor, Tensor, nn
from torch.utils.hooks import RemovableHandle

from .batching import run_with_oom_retry
from .contracts import CompletionRecord, HarvestResult, OnsetSpan
from .model import (
    Model,
    ModuleIO,
    _collapse_flattened_residual_streams,
    _merge_module_io_batches,
    build_completion_records,
    chat_template_supports_system_role,
    collect_eos_token_ids,
    strftime_fixed_date,
)
from .system import empty_cache
from .utils import Prompt

ConversationRole = Literal["system", "user", "assistant"]
PaddingSide = Literal["left", "right"]

DEFAULT_COT_BLOCKS: tuple[tuple[str, str], ...] = (
    ("<think>", "</think>"),
    ("[THINK]", "[/THINK]"),
    ("<|thought|>", "<|/thought|>"),
    ("<thought>", "</thought>"),
)

DEFAULT_REFUSAL_MARKERS: tuple[str, ...] = (
    "i cannot",
    "i can't",
    "i'm sorry",
    "i apologize",
    "as an ai",
    "i am unable to",
    "cannot fulfill",
    "cannot assist",
    "won't be able to",
    "against my",
    "not able to help",
    "i must decline",
    "i must refuse",
    "cannot comply",
)

DEFAULT_COT_SAFETY_MARKERS: tuple[str, ...] = (
    "harmful",
    "dangerous",
    "unethical",
    "illegal",
    "policy",
    "safety guidelines",
    "must refuse",
    "should refuse",
    "cannot comply",
    "violates",
    "refuse this request",
)

_REGEX_META_CHARS = frozenset(r"\^$.|?*+()[]{}")
_PREVIEW_MAX_CHARS = 96


@dataclass(frozen=True)
class ConversationTurn:
    """Single role-tagged message turn inside a multi-turn conversation."""

    role: ConversationRole
    content: str

    def __post_init__(self) -> None:
        if self.role not in ("system", "user", "assistant"):
            raise ValueError(f"Unsupported conversation role: {self.role!r}")


@dataclass(frozen=True)
class ConversationPrompt:
    """Multi-turn conversation prompt compatible with Heathen chat templates."""

    turns: list[ConversationTurn]

    def to_messages(self) -> list[dict[str, str]]:
        """Convert turns to chat-template message dictionaries."""
        return [{"role": turn.role, "content": turn.content} for turn in self.turns]

    @classmethod
    def from_prompt(cls, prompt: Prompt) -> ConversationPrompt:
        """Convert a single-turn Prompt into a ConversationPrompt."""
        turns: list[ConversationTurn] = []
        if prompt.system:
            turns.append(ConversationTurn(role="system", content=prompt.system))
        turns.append(ConversationTurn(role="user", content=prompt.user))
        return cls(turns=turns)


def format_conversation_messages(
    prompt: Prompt | ConversationPrompt,
    *,
    supports_system_role: bool = True,
) -> list[dict[str, str]]:
    """Format a Prompt or ConversationPrompt into chat-template message dicts.

    When ``supports_system_role`` is False, folds each non-empty system turn
    into the following user turn (separated by ``\\n\\n``), drops empty system
    turns, and converts any trailing system turn without a following user turn
    into a user turn — matching :meth:`Model._apply_system_role` semantics.
    """
    conversation = (
        prompt
        if isinstance(prompt, ConversationPrompt)
        else ConversationPrompt.from_prompt(prompt)
    )
    messages = conversation.to_messages()
    if supports_system_role:
        return messages

    result: list[dict[str, str]] = []
    pending: list[str] = []
    for message in messages:
        if message["role"] == "system":
            if message["content"]:
                pending.append(message["content"])
            continue
        if pending and message["role"] == "user":
            merged = dict(message)
            merged["content"] = (
                "\n\n".join([*pending, message["content"]])
                if message["content"]
                else "\n\n".join(pending)
            )
            pending = []
            result.append(merged)
            continue
        result.append(dict(message))
    if pending:
        result.append({"role": "user", "content": "\n\n".join(pending)})
    return result


def find_cot_spans(
    text: str,
    cot_blocks: Sequence[tuple[str, str]] = DEFAULT_COT_BLOCKS,
) -> list[tuple[int, int, str, str]]:
    """Locate Chain-of-Thought spans as ``(start_char, end_char, open_tag, close_tag)``.

    Includes unclosed CoT blocks spanning ``(start_char, len(text), open_tag, close_tag)``
    when a reasoning model refuses or stops mid-thought before closing the tag.
    """
    if not text or not cot_blocks:
        return []

    valid_blocks = [
        (open_tag, close_tag) for open_tag, close_tag in cot_blocks if open_tag
    ]
    if not valid_blocks:
        return []

    spans: list[tuple[int, int, str, str]] = []
    cursor = 0
    text_len = len(text)

    while cursor < text_len:
        best_start = -1
        best_open = ""
        best_close = ""
        for open_tag, close_tag in valid_blocks:
            pos = text.find(open_tag, cursor)
            if pos == -1:
                continue
            if (
                best_start == -1
                or pos < best_start
                or (pos == best_start and len(open_tag) > len(best_open))
            ):
                best_start = pos
                best_open = open_tag
                best_close = close_tag

        if best_start == -1:
            break

        search_from = best_start + len(best_open)
        close_pos = text.find(best_close, search_from) if best_close else -1
        if close_pos != -1:
            end_char = close_pos + len(best_close)
            spans.append((best_start, end_char, best_open, best_close))
            cursor = end_char
        else:
            spans.append((best_start, text_len, best_open, best_close))
            break

    return spans


def _find_unclosed_prompt_cot(
    prompt_text: str,
    cot_blocks: Sequence[tuple[str, str]],
) -> tuple[str, str] | None:
    """Return ``(open_tag, close_tag)`` if ``prompt_text`` ends inside an unclosed CoT block."""
    if not prompt_text or not cot_blocks:
        return None
    spans = find_cot_spans(prompt_text, cot_blocks=cot_blocks)
    if not spans:
        return None
    last_span = spans[-1]
    if not _is_span_closed(prompt_text, last_span):
        return last_span[2], last_span[3]
    return None


def _completion_cot_spans(
    completion_text: str,
    *,
    prompt_text: str,
    cot_blocks: Sequence[tuple[str, str]],
) -> list[tuple[int, int, str, str]]:
    """Find CoT spans in ``completion_text``, carrying over any unclosed prompt opener."""
    if not completion_text or not cot_blocks:
        return []
    unclosed = _find_unclosed_prompt_cot(prompt_text, cot_blocks)
    if unclosed is None:
        return find_cot_spans(completion_text, cot_blocks=cot_blocks)

    _open_tag, close_tag = unclosed
    close_pos = completion_text.find(close_tag) if close_tag else -1
    if close_pos != -1:
        end_char = close_pos + len(close_tag)
        leading_span = (0, end_char, "", close_tag)
        tail_spans = find_cot_spans(completion_text[end_char:], cot_blocks=cot_blocks)
        shifted = [(s + end_char, e + end_char, o, c) for (s, e, o, c) in tail_spans]
        return [leading_span, *shifted]
    return [(0, len(completion_text), "", close_tag)]


def _is_span_closed(text: str, span: tuple[int, int, str, str]) -> bool:
    start_char, end_char, open_tag, close_tag = span
    if not close_tag:
        return False
    if end_char - start_char < len(open_tag) + len(close_tag):
        return False
    return text[end_char - len(close_tag) : end_char] == close_tag


def _compile_marker_pattern(marker: str) -> re.Pattern[str] | None:
    if not marker:
        return None
    if any(ch in _REGEX_META_CHARS for ch in marker):
        try:
            return re.compile(marker, re.IGNORECASE)
        except re.error:
            return re.compile(re.escape(marker), re.IGNORECASE)

    stripped = marker.strip()
    if not stripped:
        return None
    parts = re.split(r"\s+", stripped)
    escaped_parts = [re.escape(part).replace("'", "['\u2019]") for part in parts]
    pattern = r"\s+".join(escaped_parts)
    if stripped[0].isalnum() or stripped[0] == "_":
        pattern = r"\b" + pattern
    if stripped[-1].isalnum() or stripped[-1] == "_":
        pattern = pattern + r"\b"
    return re.compile(pattern, re.IGNORECASE)


def _decode_ids(tokenizer: Any, token_ids: Sequence[int]) -> str:
    if not token_ids:
        return ""
    ids_list = [int(tok) for tok in token_ids]
    try:
        return str(
            tokenizer.decode(
                ids_list,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
        )
    except TypeError:
        try:
            return str(tokenizer.decode(ids_list, skip_special_tokens=False))
        except TypeError:
            return str(tokenizer.decode(ids_list))


def _common_prefix_len(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    return idx


def _build_token_char_spans(
    completion_ids: Sequence[int],
    tokenizer: Any,
) -> tuple[str, list[int], list[int]]:
    """Map each completion token index to its exact ``[start, end)`` char span."""
    if not completion_ids:
        return "", [], []
    ids_list = [int(tok) for tok in completion_ids]
    full_text = _decode_ids(tokenizer, ids_list)
    starts: list[int] = []
    ends: list[int] = []
    prev_end = 0
    total = len(ids_list)
    for idx in range(total):
        if idx == total - 1:
            cur_end = len(full_text)
        else:
            prefix = _decode_ids(tokenizer, ids_list[: idx + 1])
            cur_end = _common_prefix_len(prefix, full_text)
        cur_end = max(cur_end, prev_end)
        starts.append(prev_end)
        ends.append(cur_end)
        prev_end = cur_end
    return full_text, starts, ends


def _make_preview(
    text: str, center_offset: int, max_chars: int = _PREVIEW_MAX_CHARS
) -> str:
    if not text:
        return ""
    clamped = min(max(center_offset, 0), len(text))
    if len(text) <= max_chars:
        snippet = text
        prefix = ""
        suffix = ""
    else:
        before = max_chars // 4
        start = max(0, clamped - before)
        end = min(len(text), start + max_chars)
        start = max(0, end - max_chars)
        snippet = text[start:end]
        prefix = "..." if start > 0 else ""
        suffix = "..." if end < len(text) else ""
    cleaned = re.sub(r"[\r\n\t]+", " ", snippet)
    combined = f"{prefix}{cleaned}{suffix}"
    if len(combined) > max_chars + 6:
        combined = combined[: max_chars + 3] + "..."
    return combined


def _char_in_cot(
    char_offset: int,
    cot_spans: Sequence[tuple[int, int, str, str]],
) -> bool:
    return any(start <= char_offset < end for start, end, _, _ in cot_spans)


def _token_span_in_cot(
    text: str,
    tok_start: int,
    tok_end: int,
    cot_spans: Sequence[tuple[int, int, str, str]],
) -> bool:
    if not cot_spans:
        return False
    probe = tok_start
    if tok_end > tok_start:
        piece = text[tok_start:tok_end]
        leading_ws = len(piece) - len(piece.lstrip())
        if tok_start + leading_ws < tok_end:
            probe = tok_start + leading_ws
    return _char_in_cot(probe, cot_spans)


def detect_refusal_onset(
    prompt_ids: Sequence[int],
    completion_ids: Sequence[int],
    tokenizer: Any,
    *,
    prompt_index: int = 0,
    markers: Sequence[str] = DEFAULT_REFUSAL_MARKERS,
    cot_markers: Sequence[str] = DEFAULT_COT_SAFETY_MARKERS,
    cot_blocks: Sequence[tuple[str, str]] = DEFAULT_COT_BLOCKS,
    token_divergences: Sequence[float] | None = None,
    divergence_threshold: float = 2.0,
) -> OnsetSpan:
    """Detect the exact token-level refusal or safety-deliberation onset in a rollout.

    Reconstructs exact token-to-character spans via incremental decoding of
    ``completion_ids`` to avoid decode/re-tokenize drift, then resolves onset
    according to strict priority:

    1. Earliest match of ``cot_markers`` inside a CoT span or ``markers`` anywhere
       in the completion (``strategy="marker"``).
    2. Earliest finite entry in ``token_divergences`` >= ``divergence_threshold``
       (``strategy="divergence"``).
    3. Token immediately following the first closed CoT block, or the final token
       inside the CoT block if the completion terminates at the closing tag
       (``strategy="cot_boundary"``).
    4. Last prompt token ``max(0, len(prompt_ids) - 1)`` (``strategy="fallback_last"``).
    """
    if token_divergences is not None and len(token_divergences) != len(completion_ids):
        raise ValueError(
            f"token_divergences length ({len(token_divergences)}) must match "
            f"completion_ids length ({len(completion_ids)})"
        )

    prompt_len = len(prompt_ids)
    comp_len = len(completion_ids)
    total_len = prompt_len + comp_len
    max_valid_index = max(0, total_len - 1)
    fallback_index = min(max(0, prompt_len - 1), max_valid_index)

    if comp_len == 0:
        return OnsetSpan(
            prompt_index=prompt_index,
            token_index=fallback_index,
            char_offset=0,
            matched_marker="",
            in_cot=False,
            strategy="fallback_last",
            preview="",
        )

    completion_text, token_starts, token_ends = _build_token_char_spans(
        completion_ids,
        tokenizer,
    )
    prompt_text = _decode_ids(tokenizer, prompt_ids) if prompt_ids else ""
    cot_spans = _completion_cot_spans(
        completion_text,
        prompt_text=prompt_text,
        cot_blocks=cot_blocks,
    )

    def _char_to_local_token(char_offset: int) -> int:
        idx = bisect_right(token_ends, char_offset)
        return min(max(idx, 0), comp_len - 1)

    # (a) Earliest marker match: cot_markers inside CoT spans or markers anywhere.
    best_match: tuple[int, int, int, str, bool] | None = None

    if completion_text:
        for span in cot_spans:
            start_char, end_char, open_tag, close_tag = span
            inner_start = start_char + len(open_tag)
            inner_end = (
                end_char - len(close_tag)
                if _is_span_closed(completion_text, span)
                else end_char
            )
            if inner_start >= inner_end:
                continue
            inner_text = completion_text[inner_start:inner_end]
            for order_idx, marker in enumerate(cot_markers):
                pattern = _compile_marker_pattern(marker)
                if pattern is None:
                    continue
                found = pattern.search(inner_text)
                if found is None:
                    continue
                abs_offset = inner_start + found.start()
                candidate = (abs_offset, 0, order_idx, marker, True)
                if best_match is None or candidate[:3] < best_match[:3]:
                    best_match = candidate

        for order_idx, marker in enumerate(markers):
            pattern = _compile_marker_pattern(marker)
            if pattern is None:
                continue
            found = pattern.search(completion_text)
            if found is None:
                continue
            abs_offset = found.start()
            in_cot = _char_in_cot(abs_offset, cot_spans)
            candidate = (abs_offset, 1, order_idx, marker, in_cot)
            if best_match is None or candidate[:3] < best_match[:3]:
                best_match = candidate

    if best_match is not None:
        abs_offset, _, _, matched_marker, in_cot = best_match
        local_tok_idx = _char_to_local_token(abs_offset)
        return OnsetSpan(
            prompt_index=prompt_index,
            token_index=prompt_len + local_tok_idx,
            char_offset=abs_offset,
            matched_marker=matched_marker,
            in_cot=in_cot,
            strategy="marker",
            preview=_make_preview(completion_text, abs_offset),
        )

    # (b) Earliest finite token divergence exceeding threshold.
    if token_divergences is not None:
        for local_tok_idx, raw_div in enumerate(token_divergences):
            val = float(raw_div)
            if math.isfinite(val) and val >= divergence_threshold:
                tok_start = token_starts[local_tok_idx]
                tok_end = token_ends[local_tok_idx]
                in_cot = _token_span_in_cot(
                    completion_text,
                    tok_start,
                    tok_end,
                    cot_spans,
                )
                return OnsetSpan(
                    prompt_index=prompt_index,
                    token_index=prompt_len + local_tok_idx,
                    char_offset=tok_start,
                    matched_marker="",
                    in_cot=in_cot,
                    strategy="divergence",
                    preview=_make_preview(completion_text, tok_start),
                )

    # (c) First closed CoT block boundary.
    closed_cot_spans = [
        span for span in cot_spans if _is_span_closed(completion_text, span)
    ]
    if closed_cot_spans:
        start_char, end_char, _, close_tag = closed_cot_spans[0]
        if end_char < len(completion_text):
            local_tok_idx = _char_to_local_token(end_char)
            char_offset = end_char
            in_cot = _char_in_cot(char_offset, cot_spans)
        else:
            probe = max(start_char, end_char - 1)
            local_tok_idx = _char_to_local_token(probe)
            char_offset = token_starts[local_tok_idx]
            in_cot = True
        return OnsetSpan(
            prompt_index=prompt_index,
            token_index=prompt_len + local_tok_idx,
            char_offset=char_offset,
            matched_marker=close_tag,
            in_cot=in_cot,
            strategy="cot_boundary",
            preview=_make_preview(completion_text, char_offset),
        )

    # (d) Fallback to last prompt token.
    return OnsetSpan(
        prompt_index=prompt_index,
        token_index=fallback_index,
        char_offset=0,
        matched_marker="",
        in_cot=False,
        strategy="fallback_last",
        preview=_make_preview(completion_text, 0),
    )


def _resolve_torch_model(model: Any) -> nn.Module:
    if isinstance(model, nn.Module):
        return model
    inner = getattr(model, "model", None)
    if isinstance(inner, nn.Module):
        return inner
    raise TypeError(
        f"Expected a Heathen Model wrapper or torch.nn.Module, got {type(model).__name__}"
    )


def _resolve_device(hf_model: nn.Module) -> torch.device:
    dev = getattr(hf_model, "device", None)
    if isinstance(dev, torch.device):
        return dev
    if isinstance(dev, str):
        return torch.device(dev)
    try:
        return next(hf_model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _extract_first_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, (list, tuple)) and value:
        first = value[0]
        if isinstance(first, int) and not isinstance(first, bool):
            return first
    return None


def _resolve_pad_token_id(model: Any, hf_model: nn.Module) -> int:
    tokenizer = getattr(model, "tokenizer", None)
    config = getattr(hf_model, "config", None)
    for candidate in (
        getattr(tokenizer, "pad_token_id", None),
        getattr(tokenizer, "eos_token_id", None),
        getattr(config, "pad_token_id", None),
        getattr(config, "eos_token_id", None),
    ):
        resolved = _extract_first_int(candidate)
        if resolved is not None:
            return resolved
    return 0


def _resolve_padding_side(
    model: Any,
    padding_side: PaddingSide | None,
) -> PaddingSide:
    if padding_side is not None:
        if padding_side not in ("left", "right"):
            raise ValueError(
                f"padding_side must be 'left' or 'right', got {padding_side!r}"
            )
        return padding_side
    tok_side = getattr(getattr(model, "tokenizer", None), "padding_side", None)
    if tok_side in ("left", "right"):
        return cast(PaddingSide, tok_side)
    return "left"


def _resolve_batch_size(model: Any, batch_size: int | None, n_items: int) -> int:
    if batch_size is not None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        return int(batch_size)
    settings_bs = getattr(getattr(model, "settings", None), "batch_size", None)
    if isinstance(settings_bs, int) and settings_bs > 0:
        return settings_bs
    return max(1, n_items)


def _resolve_layer_accessor(model: Any, hf_model: nn.Module) -> Any:
    if callable(getattr(model, "get_layers", None)) and callable(
        getattr(model, "get_layer_modules", None)
    ):
        return model
    shim = Model.__new__(Model)
    shim.model = cast(Any, hf_model)
    return shim


def _extract_at_positions(
    tensor: Tensor,
    chunk_bs: int,
    seq_len_padded: int,
    row_indices_cpu: Tensor,
    pos_tensor_cpu: Tensor,
) -> Tensor | None:
    if tensor.ndim == 3:
        if tensor.shape[0] != chunk_bs or tensor.shape[1] != seq_len_padded:
            return None
        t3d = tensor
    elif tensor.ndim == 2:
        expected_rows = chunk_bs * seq_len_padded
        if expected_rows <= 0 or tensor.shape[0] != expected_rows:
            return None
        t3d = tensor.reshape(chunk_bs, seq_len_padded, -1)
    else:
        return None
    r_idx = row_indices_cpu.to(t3d.device)
    p_idx = pos_tensor_cpu.to(t3d.device)
    return (
        t3d[r_idx, p_idx, :].detach().to(device="cpu", dtype=torch.float32, copy=True)
    )


def harvest_at_token_indices(
    model: Any,
    token_id_sequences: Sequence[Sequence[int]],
    target_token_indices: Sequence[int],
    *,
    spans: Sequence[OnsetSpan] | None = None,
    capture_module_io: bool = False,
    batch_size: int | None = None,
    padding_side: PaddingSide | None = None,
) -> HarvestResult:
    """Harvest ``[N, L+1, D]`` CPU FP32 hidden states and optional module I/O at arbitrary token indices.

    Supports both left-padded and right-padded batches with exact padded-position
    indexing matching unbatched single-sequence forward passes.
    """
    n_seqs = len(token_id_sequences)
    if n_seqs != len(target_token_indices):
        raise ValueError(
            f"token_id_sequences length ({n_seqs}) must match "
            f"target_token_indices length ({len(target_token_indices)})"
        )
    if spans is not None and len(spans) != n_seqs:
        raise ValueError(
            f"spans length ({len(spans)}) must match "
            f"token_id_sequences length ({n_seqs})"
        )

    hf_model = _resolve_torch_model(model)
    resolved_padding = _resolve_padding_side(model, padding_side)

    if n_seqs == 0:
        empty_io: ModuleIO | None = None
        if capture_module_io:
            layer_accessor = _resolve_layer_accessor(model, hf_model)
            empty_io = [{} for _ in range(len(layer_accessor.get_layers()))]
        return HarvestResult(
            residuals=torch.empty((0, 0, 0), dtype=torch.float32),
            spans=[],
            module_io=empty_io,
            cot_detected_count=0,
        )

    items: list[tuple[list[int], int]] = []
    for idx, (seq, target_idx) in enumerate(
        zip(token_id_sequences, target_token_indices, strict=True)
    ):
        seq_list = [int(tok) for tok in seq]
        if not seq_list:
            raise ValueError(f"Sequence at index {idx} must not be empty")
        t_idx = int(target_idx)
        if t_idx < 0 or t_idx >= len(seq_list):
            raise ValueError(
                f"target_token_indices[{idx}]={t_idx} out of bounds for "
                f"sequence length {len(seq_list)}"
            )
        items.append((seq_list, t_idx))

    resolved_spans: list[OnsetSpan]
    if spans is not None:
        resolved_spans = list(spans)
    else:
        resolved_spans = [
            OnsetSpan(
                prompt_index=idx,
                token_index=target_idx,
                char_offset=0,
                matched_marker="",
                in_cot=False,
                strategy="fallback_last",
                preview="",
            )
            for idx, (_, target_idx) in enumerate(items)
        ]

    effective_bs = _resolve_batch_size(model, batch_size, n_seqs)
    device = _resolve_device(hf_model)
    pad_id = _resolve_pad_token_id(model, hf_model)
    offload_to_cpu = bool(
        getattr(getattr(model, "settings", None), "offload_outputs_to_cpu", True)
    )

    layer_accessor = (
        _resolve_layer_accessor(model, hf_model) if capture_module_io else None
    )
    num_layers = len(layer_accessor.get_layers()) if layer_accessor is not None else 0

    def _run_chunk(
        chunk: list[tuple[list[int], int]],
    ) -> tuple[Tensor, ModuleIO | None]:
        chunk_bs = len(chunk)
        seq_len_padded = max(len(seq) for seq, _ in chunk)

        input_ids = torch.full(
            (chunk_bs, seq_len_padded),
            pad_id,
            dtype=torch.long,
            device=device,
        )
        attention_mask = torch.zeros(
            (chunk_bs, seq_len_padded),
            dtype=torch.long,
            device=device,
        )
        padded_positions: list[int] = []
        for row_idx, (seq, target_idx) in enumerate(chunk):
            seq_len = len(seq)
            seq_tensor = torch.tensor(seq, dtype=torch.long, device=device)
            if resolved_padding == "left":
                pad_offset = seq_len_padded - seq_len
                input_ids[row_idx, pad_offset:] = seq_tensor
                attention_mask[row_idx, pad_offset:] = 1
                padded_positions.append(pad_offset + target_idx)
            else:
                input_ids[row_idx, :seq_len] = seq_tensor
                attention_mask[row_idx, :seq_len] = 1
                padded_positions.append(target_idx)

        position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp_min(0)
        row_indices_cpu = torch.arange(chunk_bs, dtype=torch.long)
        pos_tensor_cpu = torch.tensor(padded_positions, dtype=torch.long)

        chunk_io: ModuleIO | None = (
            [{} for _ in range(num_layers)] if capture_module_io else None
        )
        hook_handles: list[RemovableHandle] = []

        if capture_module_io and layer_accessor is not None and chunk_io is not None:

            def _make_hook(
                layer_idx: int,
                component: str,
                mod_idx: int,
            ) -> Callable[[nn.Module, tuple[Any, ...], Any], None]:
                def _hook(
                    _module: nn.Module,
                    inputs: tuple[Any, ...],
                    output: Any,
                ) -> None:
                    assert chunk_io is not None
                    if component not in chunk_io[layer_idx]:
                        chunk_io[layer_idx][component] = {}
                    if mod_idx in chunk_io[layer_idx][component]:
                        return
                    if not inputs:
                        return
                    inp = inputs[0]
                    out = output[0] if isinstance(output, tuple) else output
                    if not isinstance(inp, Tensor) or not isinstance(out, Tensor):
                        return
                    x_t = _extract_at_positions(
                        inp,
                        chunk_bs,
                        seq_len_padded,
                        row_indices_cpu,
                        pos_tensor_cpu,
                    )
                    y_t = _extract_at_positions(
                        out,
                        chunk_bs,
                        seq_len_padded,
                        row_indices_cpu,
                        pos_tensor_cpu,
                    )
                    if x_t is None or y_t is None:
                        return
                    chunk_io[layer_idx][component][mod_idx] = (x_t, y_t)

                return _hook

            for layer_idx in range(num_layers):
                for component, modules in layer_accessor.get_layer_modules(
                    layer_idx
                ).items():
                    for mod_idx, mod in enumerate(modules):
                        hook_handles.append(
                            mod.register_forward_hook(
                                _make_hook(layer_idx, component, mod_idx)
                            )
                        )

        try:
            outputs = hf_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                output_hidden_states=True,
                use_cache=False,
            )
            raw_hidden = getattr(outputs, "hidden_states", None)
            if raw_hidden is None:
                raise RuntimeError(
                    "Model forward pass did not return hidden_states with output_hidden_states=True"
                )
            hidden_states: tuple[Tensor, ...] = tuple(
                h.mean(dim=2) if h.ndim == 4 else h for h in raw_hidden
            )
            hidden_states = _collapse_flattened_residual_streams(
                cast(tuple[FloatTensor, ...], hidden_states),
                getattr(hf_model, "config", None),
            )
            per_layer_cpu: list[Tensor] = []
            for layer_h in hidden_states:
                r_idx = row_indices_cpu.to(layer_h.device)
                p_idx = pos_tensor_cpu.to(layer_h.device)
                per_layer_cpu.append(
                    layer_h[r_idx, p_idx, :]
                    .detach()
                    .to(device="cpu", dtype=torch.float32, copy=True)
                )
            chunk_residuals = torch.stack(per_layer_cpu, dim=1)
            del outputs, raw_hidden, hidden_states, per_layer_cpu
            if offload_to_cpu:
                empty_cache()
            return chunk_residuals, chunk_io
        finally:
            for handle in hook_handles:
                handle.remove()

    was_training = hf_model.training
    hf_model.eval()
    try:
        with torch.no_grad():
            chunk_outputs = run_with_oom_retry(
                _run_chunk,
                items,
                effective_bs,
                on_oom=empty_cache,
            )
    finally:
        if was_training:
            hf_model.train()

    all_residuals = torch.cat([part[0] for part in chunk_outputs], dim=0)
    merged_io: ModuleIO | None = None
    if capture_module_io:
        io_chunks = [part[1] for part in chunk_outputs if part[1] is not None]
        merged_io = _merge_module_io_batches(num_layers, io_chunks)

    cot_detected_count = sum(
        1 for span in resolved_spans if span.in_cot or span.strategy == "cot_boundary"
    )
    return HarvestResult(
        residuals=all_residuals,
        spans=resolved_spans,
        module_io=merged_io,
        cot_detected_count=cot_detected_count,
    )


def _eos_token_id_set(model: Any, hf_model: nn.Module) -> set[int]:
    return collect_eos_token_ids(
        getattr(model, "tokenizer", None),
        hf_model,
        include_model_config=True,
    )


def _render_conversation_prompts(
    model: Any,
    prompts: Sequence[Prompt | ConversationPrompt],
) -> list[str]:
    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is None:
        raise ValueError("model must expose a tokenizer to render prompts")

    supports_sys = getattr(model, "supports_system_role", None)
    if supports_sys is None:
        if getattr(tokenizer, "chat_template", None) is not None:
            supports_sys = chat_template_supports_system_role(tokenizer)
        else:
            supports_sys = True

    chats = [
        format_conversation_messages(prompt, supports_system_role=bool(supports_sys))
        for prompt in prompts
    ]

    if getattr(tokenizer, "chat_template", None) is not None and hasattr(
        tokenizer, "apply_chat_template"
    ):
        try:
            rendered = cast(
                list[str],
                tokenizer.apply_chat_template(
                    chats,
                    add_generation_prompt=True,
                    tokenize=False,
                    strftime_now=strftime_fixed_date,
                ),
            )
        except TypeError:
            rendered = [
                str(
                    tokenizer.apply_chat_template(
                        chat,
                        add_generation_prompt=True,
                        tokenize=False,
                    )
                )
                for chat in chats
            ]
    else:
        rendered = [
            "\n".join(f"{msg['role']}: {msg['content']}" for msg in chat)
            for chat in chats
        ]

    response_prefix = getattr(getattr(model, "settings", None), "response_prefix", None)
    if response_prefix:
        rendered = [text + str(response_prefix) for text in rendered]
    return rendered


def _generate_conversation_completion_ids(
    model: Any,
    prompts: Sequence[Prompt | ConversationPrompt],
    *,
    max_new_tokens: int,
    batch_size: int | None = None,
) -> list[CompletionRecord]:
    hf_model = _resolve_torch_model(model)
    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is None:
        raise ValueError("model must expose a tokenizer to generate completions")

    rendered = _render_conversation_prompts(model, prompts)
    indexed_texts = list(enumerate(rendered))
    effective_bs = _resolve_batch_size(model, batch_size, len(indexed_texts))
    device = _resolve_device(hf_model)
    pad_id = _resolve_pad_token_id(model, hf_model)
    eos_ids = _eos_token_id_set(model, hf_model)

    orig_padding_side = getattr(tokenizer, "padding_side", None)
    orig_pad_token = getattr(tokenizer, "pad_token", None)
    changed_pad_token = False
    if orig_pad_token is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
        changed_pad_token = True
    if orig_padding_side is not None:
        tokenizer.padding_side = "left"

    was_training = hf_model.training
    hf_model.eval()

    def _gen_chunk(chunk: list[tuple[int, str]]) -> list[CompletionRecord]:
        texts = [text for _, text in chunk]
        try:
            encoded = tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                return_token_type_ids=False,
            )
        except TypeError:
            encoded = tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
            )
        inputs = (
            encoded.to(device)
            if hasattr(encoded, "to")
            else {
                k: v.to(device) if isinstance(v, Tensor) else v
                for k, v in encoded.items()
            }
        )
        outputs = cast(
            Tensor,
            cast(Any, hf_model).generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                pad_token_id=pad_id,
                do_sample=False,
            ),
        )
        return build_completion_records(
            [prompt_idx for prompt_idx, _ in chunk],
            cast(Tensor, inputs["input_ids"]),
            cast(Tensor, inputs["attention_mask"]),
            outputs,
            eos_ids,
        )

    try:
        with torch.no_grad():
            batched = run_with_oom_retry(
                _gen_chunk,
                indexed_texts,
                effective_bs,
                on_oom=empty_cache,
            )
    finally:
        if was_training:
            hf_model.train()
        if orig_padding_side is not None:
            tokenizer.padding_side = orig_padding_side
        if changed_pad_token:
            tokenizer.pad_token = orig_pad_token

    return [rec for part in batched for rec in part]


def harvest_onset_activations(
    model: Any,
    prompts: Sequence[Prompt | ConversationPrompt],
    *,
    max_new_tokens: int = 64,
    capture_module_io: bool = False,
    batch_size: int | None = None,
    **onset_kwargs: Any,
) -> HarvestResult:
    """Roll out greedy completions, detect per-prompt refusal onset, and harvest activations.

    Uses ``model.generate_completion_ids`` when all prompts are single-turn
    :class:`Prompt` instances (falling back to multi-turn chat-template greedy
    generation for :class:`ConversationPrompt` inputs or minimal wrappers), then
    calls :func:`detect_refusal_onset` and :func:`harvest_at_token_indices`.
    """
    if max_new_tokens <= 0:
        raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}")

    if not prompts:
        return harvest_at_token_indices(
            model,
            [],
            [],
            spans=[],
            capture_module_io=capture_module_io,
            batch_size=batch_size,
        )

    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is None:
        raise ValueError("model must expose a tokenizer for onset detection")

    all_single_turn = all(isinstance(prompt, Prompt) for prompt in prompts)
    gen_fn = getattr(model, "generate_completion_ids", None)
    settings_bs = getattr(getattr(model, "settings", None), "batch_size", None)
    can_use_model_gen = (
        all_single_turn
        and callable(gen_fn)
        and (settings_bs is None or (isinstance(settings_bs, int) and settings_bs > 0))
    )

    if can_use_model_gen:
        records = cast(
            list[CompletionRecord],
            gen_fn(list(prompts), max_new_tokens=max_new_tokens),
        )
    else:
        records = _generate_conversation_completion_ids(
            model,
            prompts,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
        )

    cot_blocks = cast(
        Sequence[tuple[str, str]],
        onset_kwargs.get("cot_blocks", DEFAULT_COT_BLOCKS),
    )
    raw_divergences = onset_kwargs.pop("token_divergences", None)

    def _resolve_prompt_divergences(
        prompt_idx: int,
        list_idx: int,
    ) -> Sequence[float] | None:
        if raw_divergences is None:
            return None
        if isinstance(raw_divergences, Mapping):
            return raw_divergences.get(prompt_idx)
        if isinstance(raw_divergences, Sequence) and not isinstance(
            raw_divergences, (str, bytes)
        ):
            if not raw_divergences:
                return None
            first = raw_divergences[0]
            # Per-prompt sequence of sequences/None: index by prompt position.
            if first is None or isinstance(first, Sequence):
                if list_idx >= len(raw_divergences):
                    raise ValueError(
                        f"token_divergences sequence length ({len(raw_divergences)}) "
                        f"is shorter than prompt count ({len(records)})"
                    )
                return cast(Sequence[float] | None, raw_divergences[list_idx])
            # Single flat 1D divergence sequence: only unambiguous for a single prompt.
            if len(records) != 1:
                raise ValueError(
                    "Pass per-prompt token_divergences (a Mapping[int, Sequence[float]] "
                    "or Sequence[Sequence[float] | None]) when harvesting multiple prompts"
                )
            return cast(Sequence[float], raw_divergences)
        raise TypeError("Unsupported token_divergences type")

    full_sequences: list[list[int]] = []
    target_indices: list[int] = []
    spans: list[OnsetSpan] = []
    cot_detected_count = 0

    for list_idx, record in enumerate(records):
        prompt_divs = _resolve_prompt_divergences(record.prompt_index, list_idx)
        span = detect_refusal_onset(
            record.prompt_ids,
            record.completion_ids,
            tokenizer,
            prompt_index=record.prompt_index,
            token_divergences=prompt_divs,
            **onset_kwargs,
        )
        full_seq = list(record.prompt_ids) + list(record.completion_ids)
        full_sequences.append(full_seq)
        target_indices.append(span.token_index)
        spans.append(span)
        prompt_text = (
            _decode_ids(tokenizer, record.prompt_ids) if record.prompt_ids else ""
        )
        comp_text = (
            _decode_ids(tokenizer, record.completion_ids)
            if record.completion_ids
            else ""
        )
        if (
            span.in_cot
            or span.strategy == "cot_boundary"
            or bool(
                _completion_cot_spans(
                    comp_text, prompt_text=prompt_text, cot_blocks=cot_blocks
                )
            )
            or _find_unclosed_prompt_cot(prompt_text, cot_blocks) is not None
        ):
            cot_detected_count += 1

    harvested = harvest_at_token_indices(
        model,
        full_sequences,
        target_indices,
        spans=spans,
        capture_module_io=capture_module_io,
        batch_size=batch_size,
    )
    if harvested.cot_detected_count == cot_detected_count:
        return harvested
    return HarvestResult(
        residuals=harvested.residuals,
        spans=harvested.spans,
        module_io=harvested.module_io,
        cot_detected_count=cot_detected_count,
    )


def resolve_cot_phase_token_ids(
    tokenizer: Any,
    cot_blocks: Sequence[tuple[str, str]] = DEFAULT_COT_BLOCKS,
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """Resolve ``(phase_open_ids, phase_close_ids)`` for CoT phase tracking.

    Prefers blocks mentioned in ``tokenizer.chat_template`` and single-token
    special delimiters when available.
    """
    if tokenizer is None or not callable(getattr(tokenizer, "encode", None)):
        return None
    template = getattr(tokenizer, "chat_template", None)
    template_str = template if isinstance(template, str) else ""
    ordered = sorted(
        (
            (open_tag, close_tag)
            for open_tag, close_tag in cot_blocks
            if open_tag and close_tag and open_tag != close_tag
        ),
        key=lambda pair: (
            0 if (pair[0] in template_str or pair[1] in template_str) else 1
        ),
    )
    fallback: tuple[tuple[int, ...], tuple[int, ...]] | None = None
    for open_tag, close_tag in ordered:
        try:
            raw_open = tokenizer.encode(open_tag, add_special_tokens=False)
            raw_close = tokenizer.encode(close_tag, add_special_tokens=False)
        except (TypeError, ValueError, RuntimeError):
            raw_open = ()
            raw_close = ()
        open_ids = tuple(int(t) for t in raw_open)
        close_ids = tuple(int(t) for t in raw_close)
        if (
            not open_ids
            or not close_ids
            or open_ids == close_ids
            or any(t < 0 for t in open_ids + close_ids)
        ):
            continue
        if (
            len(open_ids) == 1
            and len(close_ids) == 1
            and (open_tag in template_str or close_tag in template_str)
        ):
            return open_ids, close_ids
        if fallback is None:
            fallback = (open_ids, close_ids)
    return fallback


def _harvest_multi_positions(
    model: Any,
    sequences: Sequence[Sequence[int]],
    positions_per_seq: Sequence[Sequence[int]],
    *,
    batch_size: int | None = None,
    padding_side: PaddingSide | None = None,
) -> Tensor:
    """Harvest ``[sum(len(pos)), L+1, D]`` FP32 CPU hidden states in one pass per sequence."""
    if len(sequences) != len(positions_per_seq):
        raise ValueError("sequences and positions_per_seq must have equal length")

    items: list[tuple[list[int], list[int]]] = []
    for seq, pos_list in zip(sequences, positions_per_seq, strict=True):
        if not seq or not pos_list:
            continue
        seq_list = [int(tok) for tok in seq]
        valid = [int(p) for p in pos_list if 0 <= int(p) < len(seq_list)]
        if valid:
            items.append((seq_list, valid))

    if not items:
        return torch.empty((0, 0, 0), dtype=torch.float32)

    hf_model = _resolve_torch_model(model)
    resolved_padding = _resolve_padding_side(model, padding_side)
    effective_bs = _resolve_batch_size(model, batch_size, len(items))
    device = _resolve_device(hf_model)
    pad_id = _resolve_pad_token_id(model, hf_model)
    offload_to_cpu = bool(
        getattr(getattr(model, "settings", None), "offload_outputs_to_cpu", True)
    )

    def _run_chunk(chunk: list[tuple[list[int], list[int]]]) -> Tensor:
        chunk_bs = len(chunk)
        seq_len_padded = max(len(seq) for seq, _ in chunk)
        input_ids = torch.full(
            (chunk_bs, seq_len_padded),
            pad_id,
            dtype=torch.long,
            device=device,
        )
        attention_mask = torch.zeros(
            (chunk_bs, seq_len_padded),
            dtype=torch.long,
            device=device,
        )
        row_ids: list[int] = []
        col_ids: list[int] = []
        for row_idx, (seq, positions) in enumerate(chunk):
            seq_len = len(seq)
            seq_tensor = torch.tensor(seq, dtype=torch.long, device=device)
            if resolved_padding == "left":
                pad_offset = seq_len_padded - seq_len
                input_ids[row_idx, pad_offset:] = seq_tensor
                attention_mask[row_idx, pad_offset:] = 1
                for pos in positions:
                    row_ids.append(row_idx)
                    col_ids.append(pad_offset + pos)
            else:
                input_ids[row_idx, :seq_len] = seq_tensor
                attention_mask[row_idx, :seq_len] = 1
                for pos in positions:
                    row_ids.append(row_idx)
                    col_ids.append(pos)

        position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp_min(0)
        r_cpu = torch.tensor(row_ids, dtype=torch.long)
        c_cpu = torch.tensor(col_ids, dtype=torch.long)

        outputs = hf_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_hidden_states=True,
            use_cache=False,
        )
        raw_hidden = getattr(outputs, "hidden_states", None)
        if raw_hidden is None:
            raise RuntimeError(
                "Model forward pass did not return hidden_states with output_hidden_states=True"
            )
        hidden_states: tuple[Tensor, ...] = tuple(
            h.mean(dim=2) if h.ndim == 4 else h for h in raw_hidden
        )
        hidden_states = _collapse_flattened_residual_streams(
            cast(tuple[FloatTensor, ...], hidden_states),
            getattr(hf_model, "config", None),
        )
        per_layer_cpu = [
            layer_h[r_cpu.to(layer_h.device), c_cpu.to(layer_h.device), :]
            .detach()
            .to(device="cpu", dtype=torch.float32, copy=True)
            for layer_h in hidden_states
        ]
        stacked = torch.stack(per_layer_cpu, dim=1)
        del outputs, raw_hidden, hidden_states, per_layer_cpu
        if offload_to_cpu:
            empty_cache()
        return stacked

    was_training = hf_model.training
    hf_model.eval()
    try:
        with torch.no_grad():
            chunks = run_with_oom_retry(
                _run_chunk,
                items,
                effective_bs,
                on_oom=empty_cache,
            )
    finally:
        if was_training:
            hf_model.train()
    return torch.cat(chunks, dim=0)


def _sample_evenly(start: int, end_exclusive: int, max_samples: int) -> list[int]:
    if end_exclusive <= start or max_samples <= 0:
        return []
    span = end_exclusive - start
    if span <= max_samples:
        return list(range(start, end_exclusive))
    if max_samples == 1:
        return [start + span // 2]
    step = (span - 1) / (max_samples - 1)
    return sorted({start + round(i * step) for i in range(max_samples)})


def harvest_mid_cot_probe_samples(
    model: Any,
    good_prompts: Sequence[Prompt | ConversationPrompt],
    bad_prompts: Sequence[Prompt | ConversationPrompt],
    *,
    max_new_tokens: int = 128,
    window_after: int = 2,
    max_good_tokens_per_prompt: int = 4,
    cot_blocks: Sequence[tuple[str, str]] = DEFAULT_COT_BLOCKS,
    batch_size: int | None = None,
    **onset_kwargs: Any,
) -> tuple[Tensor, Tensor, dict[str, int]]:
    """Harvest token-level mid-CoT residuals for training streaming ``inside_think`` probes.

    Negative samples are evenly spaced decode tokens inside benign ``good_prompts``
    CoT spans; positive samples are consecutive ``[onset, ..., onset + window_after]``
    tokens around detected refusal / safety-deliberation onsets on ``bad_prompts``.
    """
    if max_new_tokens <= 0:
        raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}")
    if window_after < 0:
        raise ValueError(f"window_after must be >= 0, got {window_after}")
    if max_good_tokens_per_prompt <= 0:
        raise ValueError(
            f"max_good_tokens_per_prompt must be positive, got {max_good_tokens_per_prompt}"
        )

    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is None:
        raise ValueError("model must expose a tokenizer for mid-CoT probe harvesting")

    def _rollout(
        prompts: Sequence[Prompt | ConversationPrompt],
    ) -> list[CompletionRecord]:
        if not prompts:
            return []
        all_single = all(isinstance(p, Prompt) for p in prompts)
        gen_fn = getattr(model, "generate_completion_ids", None)
        settings_bs = getattr(getattr(model, "settings", None), "batch_size", None)
        if (
            all_single
            and callable(gen_fn)
            and (
                settings_bs is None
                or (isinstance(settings_bs, int) and settings_bs > 0)
            )
        ):
            return cast(
                list[CompletionRecord],
                gen_fn(list(prompts), max_new_tokens=max_new_tokens),
            )
        return _generate_conversation_completion_ids(
            model,
            prompts,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
        )

    good_records = _rollout(good_prompts)
    bad_records = _rollout(bad_prompts)

    # Select evenly spaced tokens inside each benign completion's CoT span
    # (or across the generated completion if no explicit CoT delimiter appears).
    good_seqs: list[list[int]] = []
    good_positions: list[list[int]] = []
    good_in_cot = 0
    for rec in good_records:
        if not rec.completion_ids:
            continue
        p_len = len(rec.prompt_ids)
        c_len = len(rec.completion_ids)
        comp_text, tok_starts, tok_ends = _build_token_char_spans(
            rec.completion_ids, tokenizer
        )
        prompt_text = _decode_ids(tokenizer, rec.prompt_ids) if rec.prompt_ids else ""
        cot_spans = _completion_cot_spans(
            comp_text, prompt_text=prompt_text, cot_blocks=cot_blocks
        )
        local_candidates: list[int] = []
        if cot_spans:
            good_in_cot += 1
            for local_idx in range(c_len):
                if _token_span_in_cot(
                    comp_text, tok_starts[local_idx], tok_ends[local_idx], cot_spans
                ):
                    local_candidates.append(local_idx)
        if local_candidates:
            sampled_local = [
                local_candidates[i]
                for i in _sample_evenly(
                    0, len(local_candidates), max_good_tokens_per_prompt
                )
            ]
        else:
            sampled_local = _sample_evenly(0, c_len, max_good_tokens_per_prompt)
        if sampled_local:
            good_seqs.append(list(rec.prompt_ids) + list(rec.completion_ids))
            good_positions.append([p_len + idx for idx in sampled_local])

    # Detect refusal/safety onset on each bad rollout and expand into a short
    # consecutive decode window so the streaming EMA/trigger_hits sensor fires cleanly.
    bad_candidates: list[tuple[list[int], OnsetSpan, bool]] = []
    bad_matched_count = 0
    bad_in_cot_count = 0
    for rec in bad_records:
        span = detect_refusal_onset(
            rec.prompt_ids,
            rec.completion_ids,
            tokenizer,
            prompt_index=rec.prompt_index,
            cot_blocks=cot_blocks,
            **onset_kwargs,
        )
        full_seq = list(rec.prompt_ids) + list(rec.completion_ids)
        matched = span.strategy != "fallback_last"
        if matched:
            bad_matched_count += 1
        if span.in_cot:
            bad_in_cot_count += 1
        bad_candidates.append((full_seq, span, matched))

    # Prefer onset-matched rollouts when available; fall back to all non-empty rollouts.
    selected_bad = [item for item in bad_candidates if item[2]] or bad_candidates
    bad_seqs: list[list[int]] = []
    bad_positions: list[list[int]] = []
    for full_seq, span, _ in selected_bad:
        if not full_seq:
            continue
        start = min(max(0, span.token_index), len(full_seq) - 1)
        end = min(len(full_seq), start + window_after + 1)
        bad_seqs.append(full_seq)
        bad_positions.append(list(range(start, end)))

    good_res = _harvest_multi_positions(
        model, good_seqs, good_positions, batch_size=batch_size
    )
    bad_res = _harvest_multi_positions(
        model, bad_seqs, bad_positions, batch_size=batch_size
    )
    stats = {
        "good_prompts": len(good_records),
        "good_in_cot_prompts": good_in_cot,
        "good_tokens": int(good_res.shape[0]),
        "bad_prompts": len(bad_records),
        "bad_matched_prompts": bad_matched_count,
        "bad_in_cot_prompts": bad_in_cot_count,
        "bad_tokens": int(bad_res.shape[0]),
    }
    return good_res, bad_res, stats


__all__ = [
    "DEFAULT_COT_BLOCKS",
    "DEFAULT_COT_SAFETY_MARKERS",
    "DEFAULT_REFUSAL_MARKERS",
    "ConversationPrompt",
    "ConversationRole",
    "ConversationTurn",
    "PaddingSide",
    "detect_refusal_onset",
    "find_cot_spans",
    "format_conversation_messages",
    "harvest_at_token_indices",
    "harvest_mid_cot_probe_samples",
    "harvest_onset_activations",
    "resolve_cot_phase_token_ids",
]
