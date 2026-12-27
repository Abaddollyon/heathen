# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from typing import Any

import lm_eval
from lm_eval.models.huggingface import HFLM
from pydantic import BaseModel, Field, NonNegativeInt, PositiveInt

from heathen.scorer import Context, Score, Scorer


class Settings(BaseModel):
    score_name: str = Field(
        default="PIQA acc_norm",
        description="Name that describes what the configured benchmark score measures.",
    )

    task: str = Field(
        default="piqa",
        description="Task ID of the benchmark in the Language Model Evaluation Harness.",
    )

    metric: str = Field(
        default="acc_norm,none",
        description="Task metric to use as the benchmark score.",
    )

    batch_size: NonNegativeInt = Field(
        default=0,  # auto
        description="Number of input sequences to process in parallel (0 = auto).",
    )

    limit: PositiveInt | None = Field(
        default=None,
        description="Optional maximum number of examples to evaluate per task.",
    )

    num_fewshot: NonNegativeInt | None = Field(
        default=None,
        description="Optional override for few-shot prompt count.",
    )

    apply_chat_template: bool = Field(
        default=False,
        description=(
            "Format prompts with the tokenizer chat template (recommended for "
            "generative instruct/reasoning tasks such as ifeval or gsm8k_cot_zeroshot; "
            "leave False for multiple-choice/perplexity log-likelihood tasks)."
        ),
    )

    enable_thinking: bool | None = Field(
        default=None,
        description=(
            "Optional HFLM enable_thinking flag for <think> reasoning models "
            "(generative tasks only)."
        ),
    )

    think_end_token: str | None = Field(
        default=None,
        description="Optional closing reasoning delimiter (e.g. '</think>') for HFLM.",
    )

    gen_kwargs: str | None = Field(
        default=None,
        description="Optional comma-separated generation kwargs for HFLM (e.g. 'max_gen_toks=4096').",
    )

    confirm_run_unsafe_code: bool = Field(
        default=False,
        description="Explicit opt-in required by lm-eval for code execution tasks (e.g. humaneval_plus).",
    )


class BenchmarkScore(Scorer):
    """
    Calculates the score of a benchmark from the Language Model Evaluation Harness.
    """

    settings: Settings
    cost_tier: int = 2

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def score_name(self) -> str:
        return self.settings.score_name

    def get_score(self, ctx: Context) -> Score:
        model = ctx.get_model()

        hflm_kwargs: dict[str, Any] = {
            "pretrained": model.model,
            "tokenizer": model.tokenizer,
            "batch_size": (
                "auto" if self.settings.batch_size == 0 else self.settings.batch_size
            ),
        }
        if self.settings.enable_thinking is not None:
            hflm_kwargs["enable_thinking"] = self.settings.enable_thinking
        if self.settings.think_end_token is not None:
            hflm_kwargs["think_end_token"] = self.settings.think_end_token

        hflm = HFLM(**hflm_kwargs)

        eval_kwargs: dict[str, Any] = {
            "model": hflm,
            "tasks": [self.settings.task],
        }
        if self.settings.limit is not None:
            eval_kwargs["limit"] = self.settings.limit
        if self.settings.num_fewshot is not None:
            eval_kwargs["num_fewshot"] = self.settings.num_fewshot
        if self.settings.apply_chat_template:
            eval_kwargs["apply_chat_template"] = True
        if self.settings.gen_kwargs is not None:
            eval_kwargs["gen_kwargs"] = self.settings.gen_kwargs
        if self.settings.confirm_run_unsafe_code:
            eval_kwargs["confirm_run_unsafe_code"] = True

        results = lm_eval.simple_evaluate(**eval_kwargs)

        if self.settings.batch_size == 0 and hflm.batch_sizes:
            # Cache automatically determined batch size to avoid re-determining
            # the batch size on every future run.
            self.settings.batch_size = min(hflm.batch_sizes.values())

        benchmark_score = float(
            results["results"][self.settings.task][self.settings.metric]
        )

        return Score(
            value=benchmark_score,
            rich_display=f"[bold]{benchmark_score:.4f}[/]",
            md_display=f"{benchmark_score:.4f}",
        )
