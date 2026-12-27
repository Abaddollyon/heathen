# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Next-Gen Heretic contributors

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field, PositiveInt
from torch import Tensor

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.contracts import CompletionRecord
from heretic.plugin import Context
from heretic.scorer import Score, Scorer
from heretic.utils import Prompt, format_dataset_specification, print

_TAIL_EPS = 1e-12


@dataclass(frozen=True)
class _TopKBaseline:
    indices: Tensor
    logprobs: Tensor
    p_tail: Tensor
    log_p_tail: Tensor


class Settings(BaseModel):
    prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="test[:50]",
            column="text",
        ),
        description="Dataset of prompts used to measure multi-token sequence KL divergence.",
    )

    max_new_tokens: PositiveInt = Field(
        default=64,
        description="Maximum number of greedy baseline continuation tokens per prompt.",
    )

    top_k: PositiveInt | None = Field(
        default=256,
        description=(
            "Number of top baseline vocabulary tokens to cache per position alongside a "
            "residual tail bucket (keeps memory small while computing a valid KL lower bound). "
            "Set to None or >= vocab size for exact full-vocabulary sequence KL."
        ),
    )

    batch_size: PositiveInt | None = Field(
        default=None,
        description="Optional batch size override for teacher-forced scoring forward passes.",
    )


class SequenceKLDivergence(Scorer):
    """
    Token-weighted teacher-forced forward KL divergence across multi-token
    baseline greedy continuations.

    Baseline continuations are generated once in `init()`. Every subsequent
    `get_score()` evaluates only teacher-forced forward passes over those
    exact baseline completion records without generating candidate text.
    """

    settings: Settings
    prompts: list[Prompt]
    _records: list[CompletionRecord]
    _total_tokens: int
    _vocab_size: int
    _is_truncated: bool
    _baseline_full_logprobs: list[Tensor]
    _baseline_topk: list[_TopKBaseline]

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def cost_tier(self) -> int:
        return 1

    @property
    def score_name(self) -> str:
        return "Sequence KL (nats/token)"

    @staticmethod
    def _validate_logits_list(
        records: list[CompletionRecord],
        logits_list: list[Tensor],
    ) -> int:
        if len(logits_list) != len(records):
            raise ValueError(
                f"Expected {len(records)} logit tensors, got {len(logits_list)}."
            )
        vocab_size: int | None = None
        for idx, (record, logits) in enumerate(zip(records, logits_list, strict=True)):
            if logits.ndim != 2:
                raise ValueError(
                    f"Record {idx} logits must be 2D (T_j, vocab), got shape {tuple(logits.shape)}."
                )
            if logits.shape[0] != len(record.completion_ids):
                raise ValueError(
                    f"Record {idx} logits length {logits.shape[0]} does not match "
                    f"completion length {len(record.completion_ids)}."
                )
            if logits.shape[1] <= 0:
                raise ValueError(
                    f"Record {idx} logits must have positive vocab dimension, got {logits.shape[1]}."
                )
            if vocab_size is None:
                vocab_size = int(logits.shape[1])
            elif int(logits.shape[1]) != vocab_size:
                raise ValueError(
                    f"Record {idx} vocab size {logits.shape[1]} does not match {vocab_size}."
                )
        if vocab_size is None:
            raise ValueError("Cannot determine vocabulary size from empty logits list.")
        return vocab_size

    def init(self, ctx: Context) -> None:
        print()
        print(
            f"Loading {self.score_name} evaluation prompts from [bold]{format_dataset_specification(self.settings.prompts)}[/]..."
        )
        self.prompts = ctx.load_prompts(self.settings.prompts)
        if not self.prompts:
            raise ValueError("Sequence KL evaluation prompts cannot be empty.")
        print(f"* [bold]{len(self.prompts)}[/] prompts loaded")

        model = ctx.get_model()
        print(
            f"* Generating baseline continuations (max_new_tokens=[bold]{self.settings.max_new_tokens}[/])..."
        )
        records = model.generate_completion_ids(
            self.prompts,
            max_new_tokens=self.settings.max_new_tokens,
        )
        if not records:
            raise ValueError(
                "No completion records generated for sequence KL divergence."
            )
        if len(records) != len(self.prompts):
            raise ValueError(
                f"Expected {len(self.prompts)} completion records, got {len(records)}."
            )

        total_tokens = sum(len(record.completion_ids) for record in records)
        if total_tokens <= 0:
            raise ValueError(
                "Generated completion records contain zero tokens; cannot compute sequence KL."
            )

        print("* Obtaining baseline teacher-forced probability distributions...")
        baseline_logits = model.score_completions_teacher_forced(
            records,
            batch_size=self.settings.batch_size,
        )
        vocab_size = self._validate_logits_list(records, baseline_logits)

        self._records = records
        self._total_tokens = total_tokens
        self._vocab_size = vocab_size
        self._is_truncated = (
            self.settings.top_k is not None and self.settings.top_k < vocab_size
        )
        self._baseline_full_logprobs = []
        self._baseline_topk = []

        if self._is_truncated:
            assert self.settings.top_k is not None
            k = self.settings.top_k
            for logits in baseline_logits:
                if logits.shape[0] == 0:
                    self._baseline_topk.append(
                        _TopKBaseline(
                            indices=torch.empty((0, k), dtype=torch.long),
                            logprobs=torch.empty((0, k), dtype=torch.float32),
                            p_tail=torch.empty((0,), dtype=torch.float64),
                            log_p_tail=torch.empty((0,), dtype=torch.float64),
                        )
                    )
                    continue
                logprobs = F.log_softmax(logits.detach().float(), dim=-1)
                top_logprobs, top_indices = torch.topk(logprobs, k=k, dim=-1)
                top_logprobs_cpu = top_logprobs.cpu()
                top_indices_cpu = top_indices.cpu()
                p_top = top_logprobs_cpu.double().exp()
                p_tail = (1.0 - p_top.sum(dim=-1)).clamp_min(0.0)
                log_p_tail = torch.where(
                    p_tail > _TAIL_EPS,
                    torch.log(p_tail.clamp_min(_TAIL_EPS)),
                    torch.zeros_like(p_tail),
                )
                self._baseline_topk.append(
                    _TopKBaseline(
                        indices=top_indices_cpu,
                        logprobs=top_logprobs_cpu,
                        p_tail=p_tail,
                        log_p_tail=log_p_tail,
                    )
                )
        else:
            for logits in baseline_logits:
                if logits.shape[0] == 0:
                    self._baseline_full_logprobs.append(
                        torch.empty((0, vocab_size), dtype=torch.float32)
                    )
                    continue
                self._baseline_full_logprobs.append(
                    F.log_softmax(logits.detach().float(), dim=-1).cpu()
                )

    def get_score(self, ctx: Context) -> Score:
        model = ctx.get_model()
        candidate_logits = model.score_completions_teacher_forced(
            self._records,
            batch_size=self.settings.batch_size,
        )
        vocab_size = self._validate_logits_list(self._records, candidate_logits)
        if vocab_size != self._vocab_size:
            raise ValueError(
                f"Candidate vocab size {vocab_size} does not match baseline vocab size {self._vocab_size}."
            )

        total_kl = 0.0
        if self._is_truncated:
            for base_entry, cand_logits in zip(
                self._baseline_topk,
                candidate_logits,
                strict=True,
            ):
                if cand_logits.shape[0] == 0:
                    continue
                cand_logprobs = F.log_softmax(cand_logits.detach().float(), dim=-1)
                indices = base_entry.indices.to(device=cand_logprobs.device)
                cand_top_logprobs = (
                    torch.gather(cand_logprobs, dim=-1, index=indices).cpu().double()
                )
                base_top_logprobs = base_entry.logprobs.double()

                p_top = base_top_logprobs.exp()
                q_top = cand_top_logprobs.exp()
                kl_top = (p_top * (base_top_logprobs - cand_top_logprobs)).sum(dim=-1)

                q_tail = (1.0 - q_top.sum(dim=-1)).clamp_min(_TAIL_EPS)
                has_tail = base_entry.p_tail > _TAIL_EPS
                kl_tail = torch.where(
                    has_tail,
                    base_entry.p_tail * (base_entry.log_p_tail - torch.log(q_tail)),
                    torch.zeros_like(base_entry.p_tail),
                )
                total_kl += float((kl_top + kl_tail).sum().item())
        else:
            for base_logprobs, cand_logits in zip(
                self._baseline_full_logprobs,
                candidate_logits,
                strict=True,
            ):
                if cand_logits.shape[0] == 0:
                    continue
                cand_logprobs = F.log_softmax(cand_logits.detach().float(), dim=-1)
                base_on_dev = base_logprobs.to(
                    device=cand_logprobs.device,
                    dtype=torch.float32,
                )
                per_token_kl = F.kl_div(
                    cand_logprobs,
                    base_on_dev,
                    reduction="none",
                    log_target=True,
                ).sum(dim=-1)
                total_kl += float(per_token_kl.cpu().double().sum().item())

        raw_kl = total_kl / self._total_tokens
        kl_value = 0.0 if (math.isfinite(raw_kl) and raw_kl < 0.0) else raw_kl

        if self._is_truncated:
            return Score(
                value=kl_value,
                rich_display=f"[bold]{kl_value:.4f}[/] [italic](top-K LB)[/]",
                md_display=f"{kl_value:.4f} *(top-K LB)*",
            )

        return Score(
            value=kl_value,
            rich_display=f"[bold]{kl_value:.4f}[/]",
            md_display=f"{kl_value:.4f}",
        )

    def get_baseline_score(self, ctx: Context) -> Score:
        return Score(
            value=0.0,
            rich_display="[bold]0[/] [italic](by definition)[/]",
            md_display="0 *(by definition)*",
        )
