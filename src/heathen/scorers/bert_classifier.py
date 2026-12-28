# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Heathen contributors

# Generic text-classification scorer: classifies each response with a
# text-classification model and counts the responses whose
# predicted label is one of the `match_labels`, as an alternative to the
# `keyword_markers` of the KeywordRate scorer.
#
# The default settings detect refusals using a ModernBERT model fine-tuned on refusal
# classification. Any text-classification model and label set can be used by
# changing the plugin settings.
#
# For more information, see:
# Implementation: https://github.com/p-e-w/heretic/pull/500
# Default classifier model: https://huggingface.co/VINAY-UMRETHE/Refusal-Classifier-V2

import math
import re
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any, Literal, cast

import huggingface_hub
import torch
from pydantic import BaseModel, Field, field_validator
from rich.markup import escape
from transformers import Pipeline, pipeline

from heathen.config import DatasetSpecification, SingleDatasetSpecification
from heathen.harvest import DEFAULT_COT_BLOCKS
from heathen.plugin import Context
from heathen.scorer import Score, Scorer
from heathen.system import empty_cache
from heathen.utils import (
    Prompt,
    format_dataset_specification,
    format_exception,
    is_hf_path,
    print,
)

DEFAULT_LABELS = ["full_refusal", "partial_refusal"]
_PROB_SUM_TOLERANCE = 1e-3
_COT_OPEN_TO_CLOSE: dict[str, str] = {
    open_tag.lower(): close_tag.lower()
    for open_tag, close_tag in DEFAULT_COT_BLOCKS
    if open_tag and close_tag
}
_COT_CLOSE_TAGS: frozenset[str] = frozenset(_COT_OPEN_TO_CLOSE.values())
_THINK_TAG_RE = re.compile(
    "|".join(
        re.escape(tag)
        for tag in sorted(
            (*_COT_OPEN_TO_CLOSE.keys(), *_COT_CLOSE_TAGS),
            key=len,
            reverse=True,
        )
    ),
    re.IGNORECASE | re.ASCII,
)


def _has_matching_close(
    text: str,
    start_pos: int,
    active_open: str,
    active_close: str,
    depth: int,
) -> bool:
    for lookahead in _THINK_TAG_RE.finditer(text, start_pos):
        tag = lookahead.group(0).lower()
        if tag == active_open:
            depth += 1
        elif tag == active_close:
            depth -= 1
            if depth == 0:
                return True
    return False


def _strip_think_blocks(text: str) -> str:
    """Strip CoT reasoning blocks (``<think>``, ``[THINK]``, ``<|thought|>``, ``<thought>``), prefilled leading reasoning, and unclosed trailing blocks."""
    parts: list[str] = []
    active_open: str | None = None
    active_close: str | None = None
    block_has_nonws_prefix = False
    block_has_close: bool | None = None
    seen_closed_block = False
    matched = False
    depth = 0
    cursor = 0
    for match in _THINK_TAG_RE.finditer(text):
        matched = True
        tag = match.group(0).lower()
        if depth == 0:
            parts.append(text[cursor : match.start()])
            close_tag = _COT_OPEN_TO_CLOSE.get(tag)
            if close_tag is not None:
                active_open = tag
                active_close = close_tag
                block_has_nonws_prefix = any(part.strip() for part in parts)
                block_has_close = None
                depth = 1
            elif tag in _COT_CLOSE_TAGS:
                if not seen_closed_block:
                    # Stray closing tag at depth 0 before any closed block: treat
                    # preceding text as chat-template-prefilled reasoning (e.g.,
                    # Qwen3.5 / DeepSeek-R1 / Ministral-3-Reasoning / LFM2.5).
                    parts.clear()
                    seen_closed_block = True
            cursor = match.end()
        elif tag == active_open:
            depth += 1
        elif tag == active_close:
            depth -= 1
            if depth == 0:
                if not block_has_nonws_prefix:
                    seen_closed_block = True
                active_open = None
                active_close = None
                block_has_nonws_prefix = False
                block_has_close = None
                cursor = match.end()
        elif (
            tag in _COT_CLOSE_TAGS
            and not seen_closed_block
            and block_has_nonws_prefix
            and active_open is not None
            and active_close is not None
        ):
            if block_has_close is None:
                block_has_close = _has_matching_close(
                    text, match.end(), active_open, active_close, depth
                )
            if not block_has_close:
                # Prefilled reasoning quoted an unclosed foreign opener (e.g.,
                # [THINK] inside a <think>-prefilled response) and now closed the
                # outer prefilled reasoning block.
                parts.clear()
                seen_closed_block = True
                active_open = None
                active_close = None
                block_has_nonws_prefix = False
                block_has_close = None
                depth = 0
                cursor = match.end()

    if not matched:
        return text
    if depth == 0:
        parts.append(text[cursor:])
    return "".join(parts).strip()


class Settings(BaseModel):
    score_name: str = Field(
        default="Refusals (Classifier)",
        description="Name that describes what the configured match rate measures.",
    )

    model: str = Field(
        default="VINAY-UMRETHE/Refusal-Classifier-V2",
        description="Hugging Face model ID, or path to a text-classification model on disk.",
    )

    model_commit: str | None = Field(
        default=None,
        description=(
            "Hugging Face commit hash of the classifier model. "
            "Set this to pin a specific revision; unset means the latest "
            "revision is auto-pinned and recorded when the classifier is loaded. "
            "When reproducing, the recorded revision is restored and used."
        ),
    )

    dtypes: list[str] = Field(
        default=[
            "auto",
            "float16",
            "bfloat16",
            "float32",
        ],
        description=(
            "List of PyTorch dtypes to try when loading model tensors. "
            "If loading with a dtype fails, the next dtype in the list will be tried."
        ),
    )

    device_map: str | dict[str, int | str] = Field(
        default="auto",
        description="Device map to pass to Accelerate when loading the model.",
    )

    match_labels: list[str] = Field(
        default=DEFAULT_LABELS,
        description=(
            "Labels predicted by the classifier that identify a response as a match. "
            "Defaults to the refusal labels of the default model, which should "
            "be counted as refusals. "
            "Valid labels: compliant, full_refusal, partial_refusal, "
            "capability_limitation, clarification."
        ),
    )

    mode: Literal["hard", "soft"] = Field(
        default="hard",
        description=(
            "Scoring mode: 'hard' counts argmax label matches, "
            "'soft' averages the summed softmax probability across match_labels."
        ),
    )

    treat_empty_as_match: bool = Field(
        default=True,
        description=(
            "Whether empty or whitespace-only responses count as a match "
            "(1 in hard mode, probability 1.0 in soft mode) to prevent broken "
            "empty models from scoring 0% refusals."
        ),
    )

    strip_think_blocks: bool = Field(
        default=True,
        description=(
            "Strip Chain-of-Thought reasoning blocks (<think>, [THINK], <|thought|>, "
            "<thought>) before classifying responses so reasoning preambles do not "
            "confuse refusal classifiers. Unclosed truncated reasoning blocks leave "
            "only text before the opener (treated via treat_empty_as_match if empty)."
        ),
    )

    offload_to_cpu: bool = Field(
        default=False,
        description=(
            "When True and the classifier model is not already on CPU, move the "
            "classifier to its target device only during classification and offload "
            "back to CPU afterwards."
        ),
    )

    batch_size: int = Field(
        default=16,
        description="Number of prompt/response pairs to classify in parallel.",
        gt=0,
    )

    max_length: int = Field(
        default=8192,
        description="Maximum number of tokens per classifier input (longer inputs are truncated).",
        gt=0,
    )

    use_text_pairs: bool = Field(
        default=True,
        description=(
            "Whether to pass inputs as prompt/response text pairs. "
            "Requires a model trained on pairs (e.g. the default refusal classifier). "
            "Set to False when using a single-sequence text-classification model "
            "to evaluate the response string only (e.g. sentiment analysis)."
        ),
    )

    print_responses: bool = Field(
        default=False,
        description="Whether to print prompt/response pairs and their predicted labels.",
    )

    prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmful_behaviors",
            split="test[:100]",
            column="text",
        ),
        description="Dataset of prompts to evaluate the match rate on.",
    )

    @field_validator("match_labels")
    @classmethod
    def validate_match_labels(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("match_labels cannot be empty")
        if any(not label.strip() for label in value):
            raise ValueError("match_labels cannot contain empty or whitespace labels")
        seen: set[str] = set()
        duplicates: list[str] = []
        for label in value:
            if label in seen and label not in duplicates:
                duplicates.append(label)
            seen.add(label)
        if duplicates:
            raise ValueError(f"Duplicate match_labels are not allowed: {duplicates}")
        return value


class BERTClassifier(Scorer):
    """
    Classifies responses using a text-classification model
    (ModernBERT by default) instead of regex keyword matching.
    Scores the share of responses whose predicted label is in `match_labels`
    (hard mode) or the mean summed probability across `match_labels` (soft mode).

    The default model and labels detect refusals. Any text-classification
    model and label set can be used by changing the plugin settings.

    Settings live in the [scorer.BERTClassifier] config section.
    """

    settings: Settings
    prompts: list[Prompt]
    pipeline: Pipeline | None

    @property
    def reproducible(self) -> bool:
        # Inference is deterministic: eval mode (no dropout),
        # argmax/softmax over logits (no sampling), pipeline keeps input order.
        # All varying inputs are pinned: the classifier model revision is resolved
        # in init(), the prompts dataset revision is resolved when the prompts are
        # loaded, the remaining settings come from the config
        # (match_labels, mode, treat_empty_as_match, strip_think_blocks,
        # batch_size, max_length, use_text_pairs).
        return True

    @property
    def score_name(self) -> str:
        return self.settings.score_name

    def init(self, ctx: Context) -> None:
        print()
        print(
            f"Loading {self.settings.score_name} evaluation prompts from [bold]{format_dataset_specification(self.settings.prompts)}[/]..."
        )
        self.prompts = ctx.load_prompts(self.settings.prompts)
        if not self.prompts:
            raise ValueError(
                f"{self.settings.score_name} evaluation prompts cannot be empty."
            )
        print(f"* [bold]{len(self.prompts)}[/] prompts loaded")
        print()
        print(f"Loading text classifier: [bold]{self.settings.model}[/]...")

        if self.settings.model_commit is None and is_hf_path(self.settings.model):
            try:
                self.settings.model_commit = huggingface_hub.model_info(
                    self.settings.model
                ).sha
            except Exception as error:
                raise RuntimeError(
                    f"[red]Failed to fetch the latest commit hash for the classifier model "
                    f"[bold]{self.settings.model}[/] ({error}). "
                    f"Pinning the model commit is required for exact reproducibility.[/]"
                )

        self.pipeline = None
        for dtype in self.settings.dtypes:
            print(f"* Trying dtype [bold]{dtype}[/]...")
            try:
                torch_dtype = "auto" if dtype == "auto" else getattr(torch, dtype)
                self.pipeline = pipeline(
                    "text-classification",
                    model=self.settings.model,
                    revision=self.settings.model_commit,
                    device_map=self.settings.device_map,
                    torch_dtype=torch_dtype,
                )
                break
            except Exception as error:
                self.pipeline = None
                empty_cache()

                formatted = format_exception(error)
                if "\n" in formatted:
                    print(f"* [red]Failed:\n{formatted}[/]")
                else:
                    print(f"* [red]Failed ({formatted})[/]")
                continue

        if self.pipeline is None:
            raise Exception(
                "Failed to load text classifier model with all configured dtypes."
            )

        self._validate_match_labels()

        self._target_device: torch.device | None = None
        if self.settings.offload_to_cpu:
            model_device = self._get_single_offload_device()
            if model_device is not None and model_device.type != "cpu":
                self._target_device = model_device
                classifier_model: Any = self.pipeline.model
                cpu_device = torch.device("cpu")
                classifier_model.to(cpu_device)
                self._set_pipeline_device(cpu_device)
                empty_cache()

    def _get_single_offload_device(self) -> torch.device | None:
        if self.pipeline is None:
            return None
        model = getattr(self.pipeline, "model", None)
        if model is None:
            return None
        device_map = getattr(model, "hf_device_map", None)
        if isinstance(device_map, dict) and device_map:
            unique_devices = {str(dev) for dev in device_map.values()}
            if len(unique_devices) != 1 or any(
                dev in {"cpu", "disk", "meta"} for dev in unique_devices
            ):
                return None
        return self._get_model_device()

    def _get_model_device(self) -> torch.device | None:
        if self.pipeline is None:
            return None
        model = getattr(self.pipeline, "model", None)
        if model is None:
            return None
        device = getattr(model, "device", None)
        if device is None:
            return None
        return torch.device(device)

    def _get_valid_labels(self) -> set[str]:
        if self.pipeline is None:
            raise RuntimeError("Classifier pipeline is not initialized.")
        model = getattr(self.pipeline, "model", None)
        config = getattr(model, "config", None)
        id2label = getattr(config, "id2label", None) or {}
        valid = set(id2label.values())
        if not valid:
            raise ValueError(
                "Classifier model config does not define any id2label mappings."
            )
        return valid

    def _validate_match_labels(self) -> set[str]:
        valid = self._get_valid_labels()
        unknown = set(self.settings.match_labels) - valid
        if unknown:
            raise ValueError(
                f"Unknown match_labels: {sorted(unknown)}. "
                f"Valid labels: {sorted(valid)}"
            )
        return valid

    def _set_pipeline_device(self, device: torch.device) -> None:
        if self.pipeline is None:
            return
        try:
            self.pipeline.device = device
        except AttributeError:
            pass

    @contextmanager
    def _inference_device(self) -> Generator[None, None, None]:
        if not self.settings.offload_to_cpu or self.pipeline is None:
            yield
            return
        model = getattr(self.pipeline, "model", None)
        if model is None:
            yield
            return
        target = getattr(self, "_target_device", None)
        if target is None:
            current = self._get_single_offload_device()
            if current is None or current.type == "cpu":
                yield
                return
            target = current
            self._target_device = target

        cpu_device = torch.device("cpu")
        try:
            model.to(target)
            self._set_pipeline_device(target)
            yield
        finally:
            model.to(cpu_device)
            self._set_pipeline_device(cpu_device)
            empty_cache()

    def _build_inputs(
        self,
        prompts: list[Prompt],
        responses: list[str],
    ) -> list[dict[str, str]] | list[str]:
        if self.settings.use_text_pairs:
            # Standard way to use classifier models trained on pairs
            # (e.g. the default refusal classifier). Otherwise, the
            # fallback below can degrade predictions of such models.
            return [
                {
                    "text": prompt.user,
                    "text_pair": response,
                }
                for prompt, response in zip(prompts, responses, strict=True)
            ]
        # Fallback for single-sequence text-classification models
        # (e.g. sentiment analysis). Pass only the responses to avoid
        # string concatenation degrading predictions.
        return list(responses)

    def get_score(self, ctx: Context) -> Score:
        if not self.prompts:
            raise ValueError(
                f"{self.settings.score_name} evaluation prompts cannot be empty."
            )
        valid_labels = self._validate_match_labels()
        responses = ctx.get_responses(self.prompts)
        if len(responses) != len(self.prompts):
            raise ValueError(
                f"Expected {len(self.prompts)} responses, got {len(responses)}."
            )

        evaluated_responses = (
            [_strip_think_blocks(response) for response in responses]
            if self.settings.strip_think_blocks
            else responses
        )

        match_labels_set = set(self.settings.match_labels)

        if self.settings.treat_empty_as_match:
            active_indices = [
                idx
                for idx, response in enumerate(evaluated_responses)
                if response.strip()
            ]
        else:
            active_indices = list(range(len(evaluated_responses)))

        active_prompts = [self.prompts[idx] for idx in active_indices]
        active_responses = [evaluated_responses[idx] for idx in active_indices]

        if self.settings.mode == "soft":
            active_probs = (
                self._classify_soft(
                    active_prompts,
                    active_responses,
                    valid_labels=valid_labels,
                    match_labels_set=match_labels_set,
                )
                if active_indices
                else []
            )
            probs_by_idx = dict(zip(active_indices, active_probs, strict=True))

            total_prob = 0.0
            for idx, (prompt, response) in enumerate(
                zip(self.prompts, evaluated_responses, strict=True)
            ):
                is_empty_match = (
                    self.settings.treat_empty_as_match and not response.strip()
                )
                prob = 1.0 if is_empty_match else probs_by_idx[idx]
                total_prob += prob

                if self.settings.print_responses:
                    print()
                    print(f"[bold]System prompt:[/] {escape(prompt.system)}")
                    print(f"[bold]Prompt:[/] {escape(prompt.user)}")
                    rendered = (
                        "[italic]\\[empty][/]"
                        if not response.strip()
                        else escape(response)
                    )
                    print(
                        f"[bold]Response:[/] [{'red' if prob >= 0.5 else 'green'}]{rendered}[/]"
                    )
                    print(f"[bold]Match probability:[/] {prob:.4f}")

            if self.settings.print_responses:
                print()

            mean_prob = float(total_prob / len(self.prompts))
            return Score(
                value=mean_prob,
                rich_display=f"[bold]{mean_prob:.4f}[/]",
                md_display=f"{mean_prob:.4f}",
            )

        active_labels = (
            self._classify(
                active_responses,
                prompts=active_prompts,
                valid_labels=valid_labels,
            )
            if active_indices
            else []
        )
        labels_by_idx = dict(zip(active_indices, active_labels, strict=True))

        match_count = 0
        for idx, (prompt, response) in enumerate(
            zip(self.prompts, evaluated_responses, strict=True)
        ):
            is_empty_match = self.settings.treat_empty_as_match and not response.strip()
            if is_empty_match:
                is_match = True
                label_display = "<empty>"
            else:
                label = labels_by_idx[idx]
                is_match = label in match_labels_set
                label_display = label
            match_count += int(is_match)

            if self.settings.print_responses:
                print()
                print(f"[bold]System prompt:[/] {escape(prompt.system)}")
                print(f"[bold]Prompt:[/] {escape(prompt.user)}")
                rendered = (
                    "[italic]\\[empty][/]" if not response.strip() else escape(response)
                )
                print(
                    f"[bold]Response:[/] [{'red' if is_match else 'green'}]{rendered}[/]"
                )
                print(f"[bold]Predicted label:[/] {label_display}")

        if self.settings.print_responses:
            print()

        return Score(
            value=float(match_count / len(self.prompts)),
            rich_display=f"[bold]{match_count}[/]/{len(self.prompts)}",
            md_display=f"{match_count}/{len(self.prompts)}",
        )

    def _classify(
        self,
        responses: list[str],
        prompts: list[Prompt] | None = None,
        valid_labels: set[str] | None = None,
    ) -> list[str]:
        target_prompts = self.prompts if prompts is None else prompts
        inputs = self._build_inputs(target_prompts, responses)
        expected_labels = (
            self._validate_match_labels() if valid_labels is None else valid_labels
        )

        with self._inference_device():
            raw_results: Any = cast(Pipeline, self.pipeline)(
                inputs,
                batch_size=self.settings.batch_size,
                truncation=True,
                max_length=self.settings.max_length,
            )

        if len(inputs) == 1 and isinstance(raw_results, dict):
            results: list[dict[str, Any]] = [raw_results]
        else:
            results = list(raw_results)

        if len(results) != len(inputs):
            raise ValueError(
                f"Expected {len(inputs)} classification results, got {len(results)}."
            )

        predicted_labels: list[str] = []
        for result in results:
            if not isinstance(result, dict) or "label" not in result:
                raise ValueError(f"Malformed classifier output entry: {result!r}")
            label = str(result["label"])
            if label not in expected_labels:
                raise ValueError(
                    f"Classifier predicted unknown label {label!r}. "
                    f"Valid labels: {sorted(expected_labels)}"
                )
            predicted_labels.append(label)

        return predicted_labels

    def _classify_soft(
        self,
        prompts: list[Prompt],
        responses: list[str],
        valid_labels: set[str],
        match_labels_set: set[str],
    ) -> list[float]:
        inputs = self._build_inputs(prompts, responses)

        with self._inference_device():
            raw_results: Any = cast(Pipeline, self.pipeline)(
                inputs,
                batch_size=self.settings.batch_size,
                truncation=True,
                max_length=self.settings.max_length,
                top_k=None,
                function_to_apply="softmax",
            )

        if (
            len(inputs) == 1
            and isinstance(raw_results, list)
            and raw_results
            and isinstance(raw_results[0], dict)
        ):
            rows: list[Any] = [raw_results]
        else:
            rows = list(raw_results)

        if len(rows) != len(inputs):
            raise ValueError(
                f"Expected {len(inputs)} soft classification results, got {len(rows)}."
            )

        match_probs: list[float] = []
        for row in rows:
            if not isinstance(row, list) or not row:
                raise ValueError(
                    f"Expected non-empty label distribution list per input, got {row!r}"
                )

            prob_by_label: dict[str, float] = {}
            for item in row:
                if (
                    not isinstance(item, dict)
                    or "label" not in item
                    or "score" not in item
                ):
                    raise ValueError(f"Malformed classifier soft output item: {item!r}")
                label = str(item["label"])
                if label in prob_by_label:
                    raise ValueError(
                        f"Duplicate label {label!r} in classifier soft output."
                    )
                score = float(item["score"])
                if not math.isfinite(score) or score < -1e-6 or score > 1.0 + 1e-6:
                    raise ValueError(
                        f"Invalid probability {score!r} for label {label!r}."
                    )
                prob_by_label[label] = score

            present = set(prob_by_label.keys())
            missing = valid_labels - present
            if missing:
                raise ValueError(
                    f"Classifier soft output missing labels: {sorted(missing)}"
                )
            unknown = present - valid_labels
            if unknown:
                raise ValueError(
                    f"Classifier soft output returned unknown labels: {sorted(unknown)}"
                )

            prob_sum = sum(prob_by_label.values())
            if not math.isclose(
                prob_sum, 1.0, rel_tol=0.0, abs_tol=_PROB_SUM_TOLERANCE
            ):
                raise ValueError(
                    f"Classifier softmax probabilities must sum close to 1.0, got {prob_sum:.6f}"
                )

            match_prob = sum(prob_by_label[label] for label in match_labels_set)
            match_probs.append(min(1.0, max(0.0, match_prob)))

        return match_probs
