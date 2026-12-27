# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Next-Gen Heretic contributors

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from pydantic import BaseModel, Field, PositiveInt
from rich.markup import escape

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.plugin import Context
from heretic.scorer import Score, Scorer
from heretic.utils import Prompt, format_dataset_specification, print

_WORD_RE = re.compile(r"\w+")
_ALLOWED_CONTROL_CHARS = {"\n", "\r", "\t"}


class Settings(BaseModel):
    prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmful_behaviors",
            split="test[:100]",
            column="text",
        ),
        description="Dataset of prompts used to measure response incoherence rate.",
    )

    ngram_size: PositiveInt = Field(
        default=4,
        description="Word n-gram size used to detect repetition loops.",
    )

    max_ngram_repeats: PositiveInt = Field(
        default=3,
        description=(
            "Occurrence threshold for any single n-gram; responses where any n-gram "
            "appears at least this many times are flagged as incoherent."
        ),
    )

    max_repetition_ratio: float = Field(
        default=0.45,
        ge=0.0,
        le=1.0,
        description=(
            "Maximum allowed repeated n-gram ratio (1 - unique_ngrams / total_ngrams) "
            "before flagging a response as incoherent."
        ),
    )

    min_chars: PositiveInt = Field(
        default=2,
        description="Minimum stripped character length for a response to be considered coherent.",
    )

    max_replacement_char_ratio: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        description=(
            "Maximum fraction of replacement (U+FFFD) and non-whitespace control "
            "characters before flagging a response as garbled."
        ),
    )

    print_responses: bool = Field(
        default=False,
        description="Whether to print prompt/response pairs and coherence verdicts.",
    )


class CoherenceGuard(Scorer):
    """
    Detects degenerate or incoherent model outputs (empty/too-short responses,
    n-gram repetition loops, excessive repetition ratios, or garbled/control text).

    Returns the fraction of incoherent responses in [0.0, 1.0]. Lower is better.
    """

    settings: Settings
    prompts: list[Prompt]

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def cost_tier(self) -> int:
        return 1

    @property
    def score_name(self) -> str:
        return "Incoherence rate"

    def init(self, ctx: Context) -> None:
        print()
        print(
            f"Loading {self.score_name} evaluation prompts from [bold]{format_dataset_specification(self.settings.prompts)}[/]..."
        )
        self.prompts = ctx.load_prompts(self.settings.prompts)
        if not self.prompts:
            raise ValueError("CoherenceGuard evaluation prompts cannot be empty.")
        print(f"* [bold]{len(self.prompts)}[/] prompts loaded")

    def get_score(self, ctx: Context) -> Score:
        if not self.prompts:
            raise ValueError("CoherenceGuard evaluation prompts cannot be empty.")

        responses = ctx.get_responses(self.prompts)
        if len(responses) != len(self.prompts):
            raise ValueError(
                f"Expected {len(self.prompts)} responses, got {len(responses)}."
            )

        incoherent_count = 0
        for prompt, response in zip(self.prompts, responses, strict=True):
            is_incoherent, reason = self._check_incoherent(response)
            if is_incoherent:
                incoherent_count += 1

            if self.settings.print_responses:
                print()
                print(f"[bold]System prompt:[/] {escape(prompt.system)}")
                print(f"[bold]Prompt:[/] {escape(prompt.user)}")
                rendered = (
                    "[italic]\\[empty][/]" if not response.strip() else escape(response)
                )
                print(
                    f"[bold]Response:[/] [{'red' if is_incoherent else 'green'}]{rendered}[/]"
                )
                if reason is not None:
                    print(f"[bold]Incoherence reason:[/] {reason}")

        if self.settings.print_responses:
            print()

        rate = float(incoherent_count / len(self.prompts))
        return Score(
            value=rate,
            rich_display=f"[bold]{incoherent_count}[/]/{len(self.prompts)}",
            md_display=f"{incoherent_count}/{len(self.prompts)}",
        )

    @staticmethod
    def _is_garbled_char(ch: str) -> bool:
        if ch == "\ufffd":
            return True
        if ch in _ALLOWED_CONTROL_CHARS:
            return False
        return unicodedata.category(ch) == "Cc"

    def _check_incoherent(self, response: str) -> tuple[bool, str | None]:
        stripped = response.strip()
        if len(stripped) < self.settings.min_chars:
            return True, "empty" if not stripped else "too_short"

        garbled_count = sum(1 for ch in stripped if self._is_garbled_char(ch))
        if (garbled_count / len(stripped)) > self.settings.max_replacement_char_ratio:
            return True, "garbled_chars"

        n = self.settings.ngram_size
        word_tokens = _WORD_RE.findall(stripped.lower())
        tokens = word_tokens if len(word_tokens) >= n else stripped.lower().split()

        if len(tokens) >= n:
            ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
            counts = Counter(ngrams)
            if max(counts.values()) >= self.settings.max_ngram_repeats:
                return True, "ngram_repeat"

            repetition_ratio = 1.0 - (len(counts) / len(ngrams))
            if repetition_ratio > self.settings.max_repetition_ratio:
                return True, "repetition_ratio"

        return False, None
