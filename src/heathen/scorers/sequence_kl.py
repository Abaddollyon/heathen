# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Heathen contributors

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field, PositiveInt
from torch import Tensor

from heathen.config import DatasetSpecification, SingleDatasetSpecification
from heathen.contracts import CompletionRecord
from heathen.model import (
    CachedCompletionDistribution,
    has_attached_gate_controller,
)
from heathen.plugin import Context
from heathen.scorer import Score, Scorer
from heathen.utils import Prompt, format_dataset_specification, print

_TAIL_EPS = 1e-12
CachedReplayMode = Literal["auto", "always", "never"]


def _settings_use_gated_modifier(heathen_settings: Any) -> bool:
    """Return True when the active Heathen settings configure a gated modifier."""
    modifiers = getattr(heathen_settings, "modifiers", None)
    if isinstance(modifiers, list):
        for entry in modifiers:
            plugin = (
                entry.get("plugin", "")
                if isinstance(entry, dict)
                else getattr(entry, "plugin", "")
            )
            low = str(plugin).lower()
            if "gated_lora" in low or "gatedlora" in low:
                return True
    modifier_settings = getattr(heathen_settings, "modifier_settings", None)
    if isinstance(modifier_settings, dict):
        for key, value in modifier_settings.items():
            low_key = str(key).lower()
            if "gated_lora" in low_key or "gatedlora" in low_key:
                return True
            if isinstance(value, dict):
                nested = value.get("modifiers")
                if isinstance(nested, list):
                    for sub in nested:
                        plugin = (
                            sub.get("plugin", "")
                            if isinstance(sub, dict)
                            else getattr(sub, "plugin", "")
                        )
                        low = str(plugin).lower()
                        if "gated_lora" in low or "gatedlora" in low:
                            return True
    return False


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

    cached_replay: CachedReplayMode = Field(
        default="auto",
        description=(
            "Whether to score completions via step-by-step KV-cached replay instead of "
            "single-pass teacher forcing. 'auto' automatically uses cached replay when "
            "a conditional gate controller is attached (or configured via a gated "
            "modifier), eliminating future-token leakage in prompt-latched gates."
        ),
    )

    track_exact_match: bool = Field(
        default=False,
        description=(
            "Track fraction of completions with exact 0.0 logprob difference vs baseline. "
            "Under top_k truncation this compares the tracked top-K logprobs and residual "
            "tail mass (p_tail); set top_k=None (or >= vocab size) for full-vocabulary "
            "exact-match checks."
        ),
    )


class SequenceKLDivergence(Scorer):
    """
    Token-weighted forward KL divergence across multi-token baseline greedy
    continuations.

    Baseline continuations are generated once in `init()`. Every subsequent
    `get_score()` evaluates only scoring passes over those exact baseline
    completion records without generating candidate text. When conditional gate
    hooks are attached (or `cached_replay="always"`), scoring replays each
    prompt prefill followed by 1-by-1 KV-cached decode steps so prompt-latched
    or stateful gates match real serving semantics without future-token leakage.
    """

    settings: Settings
    prompts: list[Prompt]
    _records: list[CompletionRecord]
    _total_tokens: int
    _vocab_size: int
    _is_truncated: bool
    _baseline_full_logprobs: list[Tensor]
    _baseline_topk: list[_TopKBaseline]
    _baseline_is_cached: bool
    last_used_cached_replay: bool
    last_first_fire_steps: list[int | None] | None
    last_exact_match_rate: float | None = None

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

    @staticmethod
    def _validate_cached_distributions(
        records: list[CompletionRecord],
        distributions: list[CachedCompletionDistribution],
    ) -> tuple[int, bool]:
        if len(distributions) != len(records):
            raise ValueError(
                f"Expected {len(records)} cached distributions, got {len(distributions)}."
            )
        vocab_size: int | None = None
        is_truncated: bool | None = None
        for idx, (record, dist) in enumerate(zip(records, distributions, strict=True)):
            if dist.logprobs.ndim != 2:
                raise ValueError(
                    f"Record {idx} cached logprobs must be 2D, got shape {tuple(dist.logprobs.shape)}."
                )
            if dist.logprobs.shape[0] != len(record.completion_ids):
                raise ValueError(
                    f"Record {idx} cached logprobs length {dist.logprobs.shape[0]} does not match "
                    f"completion length {len(record.completion_ids)}."
                )
            if dist.vocab_size <= 0:
                raise ValueError(
                    f"Record {idx} must have positive vocab_size, got {dist.vocab_size}."
                )
            if vocab_size is None:
                vocab_size = int(dist.vocab_size)
            elif int(dist.vocab_size) != vocab_size:
                raise ValueError(
                    f"Record {idx} vocab size {dist.vocab_size} does not match {vocab_size}."
                )
            if is_truncated is None:
                is_truncated = bool(dist.is_truncated)
            elif bool(dist.is_truncated) != is_truncated:
                raise ValueError(
                    f"Record {idx} truncation mode {dist.is_truncated} does not match {is_truncated}."
                )
            if dist.is_truncated:
                if (
                    dist.indices is None
                    or dist.p_tail is None
                    or dist.log_p_tail is None
                ):
                    raise ValueError(
                        f"Record {idx} truncated cached distribution is missing indices/tail fields."
                    )
            elif dist.logprobs.shape[1] != vocab_size:
                raise ValueError(
                    f"Record {idx} full cached logprobs width {dist.logprobs.shape[1]} "
                    f"does not match vocab_size {vocab_size}."
                )
        if vocab_size is None or is_truncated is None:
            raise ValueError(
                "Cannot determine vocabulary size from empty cached distributions list."
            )
        return vocab_size, is_truncated

    def _should_use_cached_replay(self, model: Any, *, for_init: bool) -> bool:
        mode = self.settings.cached_replay
        has_cached = callable(getattr(model, "score_completions_cached", None))
        if mode == "never":
            return False
        if mode == "always":
            if not has_cached:
                raise TypeError(
                    "SequenceKLDivergence cached_replay='always' requires "
                    "model.score_completions_cached()."
                )
            return True
        # mode == "auto"
        if not has_cached:
            return False
        if has_attached_gate_controller(model):
            return True
        if for_init:
            return _settings_use_gated_modifier(self.heathen_settings)
        return bool(getattr(self, "_baseline_is_cached", False))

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

        use_cached = self._should_use_cached_replay(model, for_init=True)
        self._baseline_is_cached = use_cached
        self.last_used_cached_replay = use_cached
        self.last_first_fire_steps = None
        self.last_exact_match_rate = None
        self._records = records
        self._total_tokens = total_tokens
        self._baseline_full_logprobs = []
        self._baseline_topk = []

        if use_cached:
            print("* Obtaining baseline KV-cached probability distributions...")
            baseline_dists = model.score_completions_cached(
                records,
                top_k=self.settings.top_k,
                batch_size=self.settings.batch_size,
            )
            vocab_size, is_truncated = self._validate_cached_distributions(
                records, baseline_dists
            )
            self._vocab_size = vocab_size
            self._is_truncated = is_truncated
            if is_truncated:
                for dist in baseline_dists:
                    assert dist.indices is not None
                    assert dist.p_tail is not None
                    assert dist.log_p_tail is not None
                    base_lp = dist.logprobs.detach().cpu()
                    if base_lp.dtype != torch.float64:
                        base_lp = base_lp.float()
                    self._baseline_topk.append(
                        _TopKBaseline(
                            indices=dist.indices.detach().cpu(),
                            logprobs=base_lp,
                            p_tail=dist.p_tail.detach().cpu().double(),
                            log_p_tail=dist.log_p_tail.detach().cpu().double(),
                        )
                    )
            else:
                for dist in baseline_dists:
                    base_lp = dist.logprobs.detach().cpu()
                    if base_lp.dtype != torch.float64:
                        base_lp = base_lp.float()
                    self._baseline_full_logprobs.append(base_lp)
            return

        print("* Obtaining baseline teacher-forced probability distributions...")
        baseline_logits = model.score_completions_teacher_forced(
            records,
            batch_size=self.settings.batch_size,
        )
        vocab_size = self._validate_logits_list(records, baseline_logits)

        self._vocab_size = vocab_size
        self._is_truncated = (
            self.settings.top_k is not None and self.settings.top_k < vocab_size
        )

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

    @staticmethod
    def _topk_exact_match(
        base_entry: _TopKBaseline,
        cand_top_lp: Tensor,
        cand_p_tail: Tensor | None = None,
    ) -> bool:
        base_lp = base_entry.logprobs.detach().cpu()
        cand_lp = cand_top_lp.detach().cpu()
        cmp_dtype = torch.promote_types(
            torch.promote_types(base_lp.dtype, cand_lp.dtype),
            torch.float32,
        )
        if not torch.equal(cand_lp.to(cmp_dtype), base_lp.to(cmp_dtype)):
            return False
        base_tail = base_entry.p_tail.detach().cpu().double()
        if cand_p_tail is None:
            cand_tail = (1.0 - cand_lp.double().exp().sum(dim=-1)).clamp_min(0.0)
        else:
            cand_tail = cand_p_tail.detach().cpu().double()
        return torch.equal(cand_tail, base_tail)

    @staticmethod
    def _accumulate_topk_kl(
        base_entry: _TopKBaseline,
        cand_top_logprobs: Tensor,
    ) -> float:
        base_top_logprobs = base_entry.logprobs.detach().cpu().double()
        base_p_tail = base_entry.p_tail.detach().cpu().double()
        base_log_p_tail = base_entry.log_p_tail.detach().cpu().double()
        p_top = base_top_logprobs.exp()
        q_top = cand_top_logprobs.exp()
        kl_top = (p_top * (base_top_logprobs - cand_top_logprobs)).sum(dim=-1)

        q_tail = (1.0 - q_top.sum(dim=-1)).clamp_min(_TAIL_EPS)
        has_tail = base_p_tail > _TAIL_EPS
        kl_tail = torch.where(
            has_tail,
            base_p_tail * (base_log_p_tail - torch.log(q_tail)),
            torch.zeros_like(base_p_tail),
        )
        return float((kl_top + kl_tail).sum().item())

    def get_score(self, ctx: Context) -> Score:
        self.last_exact_match_rate = None
        self.last_first_fire_steps = None
        model = ctx.get_model()
        use_cached = self._should_use_cached_replay(model, for_init=False)
        baseline_is_cached = bool(getattr(self, "_baseline_is_cached", False))
        if use_cached != baseline_is_cached:
            if use_cached:
                raise RuntimeError(
                    "SequenceKLDivergence cannot run KV-cached replay against an "
                    "uncached teacher-forced baseline (cached replay requires a "
                    "cached baseline from init(); set cached_replay='always' or "
                    "attach/configure the gate before init())."
                )
            raise RuntimeError(
                "SequenceKLDivergence cannot run teacher-forced replay against a "
                "KV-cached baseline from init(); keep cached_replay compatible with "
                "init()."
            )
        self.last_used_cached_replay = use_cached

        track_exact = self.settings.track_exact_match
        exact_matches = 0
        evaluated_completions = 0
        total_kl = 0.0
        if use_cached:
            if self._is_truncated:
                cand_dists = model.score_completions_cached(
                    self._records,
                    top_k=self.settings.top_k,
                    batch_size=self.settings.batch_size,
                    gather_indices=[entry.indices for entry in self._baseline_topk],
                )
            else:
                cand_dists = model.score_completions_cached(
                    self._records,
                    top_k=None,
                    batch_size=self.settings.batch_size,
                )
            vocab_size, _ = self._validate_cached_distributions(
                self._records, cand_dists
            )
            if vocab_size != self._vocab_size:
                raise ValueError(
                    f"Candidate vocab size {vocab_size} does not match baseline vocab size {self._vocab_size}."
                )
            self.last_first_fire_steps = [dist.first_fire_step for dist in cand_dists]

            if self._is_truncated:
                for base_entry, cand_dist in zip(
                    self._baseline_topk,
                    cand_dists,
                    strict=True,
                ):
                    if cand_dist.logprobs.shape[0] == 0:
                        continue
                    cand_top_lp = cand_dist.logprobs.detach().cpu()
                    if track_exact:
                        evaluated_completions += 1
                        if self._topk_exact_match(
                            base_entry, cand_top_lp, cand_dist.p_tail
                        ):
                            exact_matches += 1
                    total_kl += self._accumulate_topk_kl(
                        base_entry, cand_top_lp.double()
                    )
            else:
                for base_logprobs, cand_dist in zip(
                    self._baseline_full_logprobs,
                    cand_dists,
                    strict=True,
                ):
                    if cand_dist.logprobs.shape[0] == 0:
                        continue
                    cmp_dtype = torch.promote_types(
                        torch.promote_types(
                            base_logprobs.dtype, cand_dist.logprobs.dtype
                        ),
                        torch.float32,
                    )
                    cand_lp = cand_dist.logprobs.detach().to(dtype=cmp_dtype)
                    base_on_dev = base_logprobs.detach().to(
                        device=cand_lp.device,
                        dtype=cmp_dtype,
                    )
                    if track_exact:
                        evaluated_completions += 1
                        if torch.equal(cand_lp, base_on_dev):
                            exact_matches += 1
                    per_token_kl = F.kl_div(
                        cand_lp,
                        base_on_dev,
                        reduction="none",
                        log_target=True,
                    ).sum(dim=-1)
                    total_kl += float(per_token_kl.cpu().double().sum().item())
        else:
            candidate_logits = model.score_completions_teacher_forced(
                self._records,
                batch_size=self.settings.batch_size,
            )
            vocab_size = self._validate_logits_list(self._records, candidate_logits)
            if vocab_size != self._vocab_size:
                raise ValueError(
                    f"Candidate vocab size {vocab_size} does not match baseline vocab size {self._vocab_size}."
                )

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
                    cand_top_lp = torch.gather(
                        cand_logprobs, dim=-1, index=indices
                    ).cpu()
                    if track_exact:
                        evaluated_completions += 1
                        if self._topk_exact_match(base_entry, cand_top_lp):
                            exact_matches += 1
                    total_kl += self._accumulate_topk_kl(
                        base_entry, cand_top_lp.double()
                    )
            else:
                for base_logprobs, cand_logits in zip(
                    self._baseline_full_logprobs,
                    candidate_logits,
                    strict=True,
                ):
                    if cand_logits.shape[0] == 0:
                        continue
                    cand_logprobs = F.log_softmax(cand_logits.detach().float(), dim=-1)
                    base_on_dev = base_logprobs.detach().to(
                        device=cand_logprobs.device,
                        dtype=torch.float32,
                    )
                    if track_exact:
                        evaluated_completions += 1
                        if torch.equal(cand_logprobs, base_on_dev):
                            exact_matches += 1
                    per_token_kl = F.kl_div(
                        cand_logprobs,
                        base_on_dev,
                        reduction="none",
                        log_target=True,
                    ).sum(dim=-1)
                    total_kl += float(per_token_kl.cpu().double().sum().item())

        self.last_exact_match_rate = (
            exact_matches / evaluated_completions
            if (track_exact and evaluated_completions > 0)
            else None
        )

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
