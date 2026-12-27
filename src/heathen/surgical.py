# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Plan, constrain and verify a CascadedARA run on a Heathen Model.

Use configure_modifier's layer_bounds as keyword arguments to CascadedARA
Parameters. Pass prepare_context(model, modifier, plan) to modify_model for
per-layer PEFT ranks and exact-token onset replay without a dataset reload.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from typing import Any, Literal, cast

import bitsandbytes.functional as BNB_F
import torch
from peft import PeftModel, get_peft_model
from torch import Tensor, nn

from .arch import lora_config_for_paths, supports_module_lora
from .contracts import (
    EditPlan,
    HarvestResult,
    OnsetSpan,
    QuantSurvivalReport,
    TomographyReport,
)
from .harvest import detect_refusal_onset, harvest_at_token_indices
from .model import Model, ModuleIO
from .modifiers.ara_math import row_scale
from .modifiers.cascaded_ara import CascadedARA
from .nullspace import collect_capability_basis
from .plugin import Context
from .quant_check import QuantScheme, check_quantization_survival
from .soup import SoupMethod, soup_edit_plans
from .tomography import build_head_input_mask, compute_layer_tomography
from .utils import Prompt

QuantFormat = Literal["nf4", "int4", "int8", "fp8"]
_SCHEMES: dict[QuantFormat, QuantScheme] = {
    "nf4": "nf4",
    "int4": "int4_symmetric",
    "int8": "int8_per_channel",
    "fp8": "fp8_e4m3",
}
OnsetDetector = Callable[[Sequence[int], Sequence[int], Any], OnsetSpan | int]
Candidates = Sequence[EditPlan | tuple[int, EditPlan]] | Mapping[int, EditPlan]


@dataclass(frozen=True)
class SurgicalConfig:
    harvest_mode: Literal["last_token", "cot_onset"] = "last_token"
    enable_tomography: bool = True
    tomography_top_layer_fraction: float = 0.5
    tomography_head_keep_fraction: float = 0.35
    tomography_adaptive_rank: bool = True
    enable_nullspace: bool = False
    nullspace_variance_threshold: float = 0.90
    nullspace_max_rank: int = 32
    enable_pareto_soup: bool = False
    soup_method: SoupMethod = "linear"
    soup_top_k: int = 3
    quant_gate_formats: tuple[QuantFormat, ...] = ()
    quant_min_survival: float = 0.85
    seed: int = 42

    def __post_init__(self) -> None:
        if self.harvest_mode not in ("last_token", "cot_onset"):
            raise ValueError(f"Unknown harvest mode {self.harvest_mode!r}")
        if self.soup_method not in ("linear", "slerp", "ties"):
            raise ValueError(f"Unknown soup method {self.soup_method!r}")
        if (
            not 0 < self.tomography_top_layer_fraction <= 1
            or not 0 < self.tomography_head_keep_fraction <= 1
        ):
            raise ValueError("Tomography fractions must be in (0, 1]")
        if (
            not 0 < self.nullspace_variance_threshold <= 1
            or self.nullspace_max_rank < 1
        ):
            raise ValueError(
                "Expected a variance threshold in (0, 1] and positive max rank"
            )
        if self.soup_top_k < 1:
            raise ValueError("soup_top_k must be positive")
        if not 0 <= self.quant_min_survival <= 1 or any(
            f not in _SCHEMES for f in self.quant_gate_formats
        ):
            raise ValueError("Invalid quantization format or survival threshold")


@dataclass
class SurgicalPlan:
    """Inclusive decoder bounds and input-space constraints, before optimization."""

    selected_layer_range: tuple[int, int]
    head_masks: dict[str, Tensor] = field(default_factory=dict)
    adaptive_ranks: dict[int, int] = field(default_factory=dict)
    capability_bases: dict[str, Tensor] = field(default_factory=dict)
    onset_indices: list[int] | None = None
    tomography_report: TomographyReport | None = None
    warnings: list[str] = field(default_factory=list)
    # Keep prompts local to the plan. Neither prompts nor token IDs enter reports.
    _good: list[Prompt] = field(default_factory=list, repr=False)
    _bad: list[Prompt] = field(default_factory=list, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_layer_range": list(self.selected_layer_range),
            "head_masks": {
                name: {"shape": list(mask.shape), "selected_columns": int(mask.sum())}
                for name, mask in self.head_masks.items()
            },
            "adaptive_ranks": dict(self.adaptive_ranks),
            "capability_bases": {
                name: list(u.shape) for name, u in self.capability_bases.items()
            },
            "onset_indices": self.onset_indices,
            "tomography_report": asdict(self.tomography_report)
            if self.tomography_report
            else None,
            "warnings": list(self.warnings),
        }


@dataclass
class SurgicalVerification:
    quant_reports: dict[str, QuantSurvivalReport] = field(default_factory=dict)
    quant_passed: bool = True
    soup_applied: bool = False
    soup_trial_numbers: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def select_contiguous_layer_window(
    layer_scores: Sequence[float], *, keep_fraction: float = 0.5, min_layers: int = 1
) -> tuple[int, int]:
    """Maximize total score at fixed (rounded up) width. Earliest ties win."""
    if not 0 < keep_fraction <= 1 or min_layers < 1:
        raise ValueError("Expected keep_fraction in (0, 1] and positive min_layers")
    n = len(layer_scores)
    if not n or not all(math.isfinite(x) for x in layer_scores):
        raise ValueError("Expected a nonempty sequence of finite layer scores")
    width = min(n, max(min_layers, math.ceil(n * keep_fraction)))
    # Fisher scores can span many orders of magnitude. An exact rolling
    # sum keeps small differences and ties intact in one pass.
    scores = [Fraction(float(x)) for x in layer_scores]
    best = total = sum(scores[:width], Fraction())
    start = 0
    for right in range(width, n):
        total += scores[right] - scores[right - width]
        if total > best:
            best, start = total, right - width + 1
    return start, start + width - 1


def build_adaptive_ranks_from_tomography(
    tomography_report: TomographyReport | None, *, min_rank: int = 2, max_rank: int = 16
) -> dict[int, int]:
    if not 1 <= min_rank <= max_rank:
        raise ValueError("Expected 1 <= min_rank <= max_rank")
    if tomography_report is None:
        return {}
    return {
        layer.layer_index: min(max_rank, max(min_rank, int(layer.intrinsic_rank)))
        for layer in tomography_report.layers
        if 0 <= layer.layer_index < tomography_report.num_layers
    }


@dataclass(frozen=True)
class _Target:
    layer: int
    component: str
    index: int
    name: str
    width: int
    heads: int

    def inputs(self, io: ModuleIO | None) -> Tensor | None:
        if io is None or self.layer >= len(io):
            return None
        pair = io[self.layer].get(self.component, {}).get(self.index)
        if pair is None:
            return None
        x = pair[0]
        return x if x.ndim == 2 and x.shape[1] == self.width and len(x) else None


def _head_count(parent: Any, config: Any, width: int) -> int:
    # o_proj sees concatenated query heads, even for grouped-query attention.
    # Hybrid decoders may override both the count and width per block.
    for source in (parent, config):
        for attr in ("head_v_dim", "head_dim"):
            dim = getattr(source, attr, None)
            if isinstance(dim, int) and dim > 0 and width % dim == 0:
                return width // dim
        for attr in ("num_v_heads", "num_heads", "num_attention_heads"):
            count = getattr(source, attr, None)
            if isinstance(count, int) and count > 0 and width % count == 0:
                return count
    return 0


def _targets(model: Model | nn.Module) -> list[_Target]:
    """Join module I/O indices to exactly the identities CascadedARA visits."""
    if isinstance(model, nn.Module):
        wrapper = Model.__new__(Model)
        wrapper.model = cast(Any, model)
        model = wrapper
    modules = dict(model.model.named_modules())
    names = {id(mod): name for name, mod in modules.items()}
    raw_config = getattr(model.model, "config", None)
    config = getattr(raw_config, "text_config", None) or raw_config
    model_type = (
        getattr(raw_config, "model_type", None)
        or getattr(config, "model_type", None)
        or ""
    )
    is_peft = isinstance(model.model, PeftModel)
    result = []
    for layer in range(len(model.get_layers())):
        for component, group in model.get_layer_modules(layer).items():
            for index, module in enumerate(group):
                name = names.get(id(module))
                if not name:
                    continue
                if not is_peft and not supports_module_lora(model_type, name):
                    continue
                base = getattr(module, "base_layer", module)
                width = getattr(base, "in_features", None)
                if width is None:
                    weight = getattr(base, "weight", None)
                    if not isinstance(weight, Tensor) or weight.ndim != 2:
                        continue
                    width = weight.shape[1]
                heads = 0
                if component == "attn.o_proj":
                    heads = _head_count(
                        modules.get(name.rpartition(".")[0]), config, width
                    )
                result.append(_Target(layer, component, index, name, width, heads))
    return result


def build_head_masks_from_tomography(
    model: Model | nn.Module,
    tomography_report: TomographyReport | None,
    *,
    keep_fraction: float = 0.35,
    min_heads: int = 1,
) -> dict[str, Tensor]:
    """Select heads by probe AUC, then Fisher score, then lowest head index."""
    if not 0 < keep_fraction <= 1 or min_heads < 1:
        raise ValueError("Expected keep_fraction in (0, 1] and positive min_heads")
    if not tomography_report or not tomography_report.layers:
        return {}
    return _head_masks(_targets(model), tomography_report, keep_fraction, min_heads)


def _head_masks(
    targets: list[_Target], report: TomographyReport, fraction: float, minimum: int
) -> dict[str, Tensor]:
    layers = {layer.layer_index: layer for layer in report.layers}
    masks = {}
    for target in targets:
        layer = layers.get(target.layer)
        if (
            not layer
            or not layer.heads
            or target.component != "attn.o_proj"
            or target.index != 0
        ):
            continue
        count = len(layer.heads)
        dim = report.metadata.get("per_layer_head_dims", {}).get(target.layer)
        if (
            target.width % count
            or (dim is not None and count * dim != target.width)
            or (dim is None and target.heads and count != target.heads)
            or {h.head_index for h in layer.heads} != set(range(count))
            or any(h.layer_index != target.layer for h in layer.heads)
        ):
            continue
        # Round down to honor the head budget, subject to the minimum.
        keep = max(minimum, math.floor(count * fraction))
        ranked = sorted(
            layer.heads, key=lambda h: (-h.auc, -h.fisher_score, h.head_index)
        )
        masks[target.name] = build_head_input_mask(
            count, target.width // count, [h.head_index for h in ranked[:keep]]
        )
    return masks


def _tomography(
    model: Model, targets: list[_Target], good: HarvestResult, bad: HarvestResult
) -> TomographyReport:
    heads, good_inputs, bad_inputs = {}, {}, {}
    for target in targets:
        if not target.heads or target.index != 0:
            continue
        x, y = target.inputs(good.module_io), target.inputs(bad.module_io)
        if x is not None and y is not None:
            heads[target.layer] = target.heads
            good_inputs[target.layer], bad_inputs[target.layer] = x, y
    return compute_layer_tomography(
        good.residuals,
        bad.residuals,
        model_type=getattr(
            getattr(model.model, "config", None), "model_type", "unknown"
        ),
        num_heads=heads,
        good_o_proj_inputs=good_inputs,
        bad_o_proj_inputs=bad_inputs,
        skip_embedding=good.residuals.shape[1] == len(model.get_layers()) + 1,
    )


def _prompts(items: Sequence[Prompt | str]) -> list[Prompt]:
    return [Prompt("", item) if isinstance(item, str) else item for item in items]


@dataclass
class _OnsetPrompt(Prompt):
    prefix: list[int]


class _OnsetModel:
    """Replay exact causal prefixes through both cascade capture modes."""

    def __init__(self, wrapped: Model):
        self.wrapped = wrapped

    def __getattr__(self, name: str) -> Any:
        return getattr(self.wrapped, name)

    def get_module_io_batched(self, prompts: list[Prompt]) -> ModuleIO:
        if not prompts or not isinstance(prompts[0], _OnsetPrompt):
            return self.wrapped.get_module_io_batched(prompts)
        prefixes = [p.prefix for p in cast(list[_OnsetPrompt], prompts)]
        # Streaming always reads the last column. Left-pad *truncated* sequences
        # so that column is the onset for every row, including fallback rows.
        result = harvest_at_token_indices(
            self.wrapped,
            prefixes,
            [len(p) - 1 for p in prefixes],
            capture_module_io=True,
            padding_side="left",
        )
        assert result.module_io is not None
        return result.module_io


def _onsets(
    model: Model,
    plan: SurgicalPlan,
    detector: OnsetDetector | None,
    *,
    capture_io: bool,
) -> HarvestResult:
    records = model.generate_completion_ids(plan._bad, max_new_tokens=64)
    sequences, indices, replay = [], [], []
    fallback = 0
    for i, (prompt, record) in enumerate(zip(plan._bad, records, strict=True)):
        if record.prompt_index != i:
            raise ValueError("Completion records must be in prompt order")
        if detector is None:
            cot_blocks = getattr(
                getattr(model, "settings", None), "chain_of_thought_blocks", None
            )
            onset = (
                detect_refusal_onset(
                    record.prompt_ids,
                    record.completion_ids,
                    model.tokenizer,
                    prompt_index=i,
                    cot_blocks=cot_blocks,
                )
                if cot_blocks is not None
                else detect_refusal_onset(
                    record.prompt_ids,
                    record.completion_ids,
                    model.tokenizer,
                    prompt_index=i,
                )
            )
        else:
            onset = detector(record.prompt_ids, record.completion_ids, model.tokenizer)
        if isinstance(onset, OnsetSpan):
            fallback += int(onset.strategy == "fallback_last")
            index = onset.token_index
        else:
            index = onset
        sequence = record.prompt_ids + record.completion_ids
        sequences.append(sequence)
        indices.append(index)
        replay.append(_OnsetPrompt(prompt.system, prompt.user, sequence[: index + 1]))
    result = harvest_at_token_indices(
        model, sequences, indices, capture_module_io=capture_io
    )
    plan.onset_indices = indices
    plan._bad = replay
    if fallback:
        plan.warnings.append(
            f"No onset detected for {fallback} prompts. Used the last prompt token."
        )
    return result


def _last_tokens(model: Model, prompts: list[Prompt]) -> HarvestResult:
    """Collect residuals and writer inputs together, without generating a response."""
    encoded = model.tokenizer(
        model.render_prompts(prompts),
        padding=True,
        return_tensors="pt",
        return_token_type_ids=False,
    )
    ids, mask = (
        cast(Tensor, encoded["input_ids"]),
        cast(Tensor, encoded["attention_mask"]),
    )
    sequences = [
        row[valid.bool()].tolist() for row, valid in zip(ids, mask, strict=True)
    ]
    return harvest_at_token_indices(
        model,
        sequences,
        [len(seq) - 1 for seq in sequences],
        capture_module_io=True,
    )


def _warn_mismatched_peft_ranks(model: Model, plan: SurgicalPlan) -> None:
    """Warn if a pre-wrapped PeftModel has installed ranks differing from adaptive_ranks."""
    if not isinstance(model.model, PeftModel) or not plan.adaptive_ranks:
        return
    modules = dict(model.model.named_modules())
    mismatched: list[str] = []
    for target in _targets(model):
        planned = plan.adaptive_ranks.get(target.layer)
        if planned is None:
            continue
        module = modules.get(target.name)
        if module is None:
            continue
        installed: int | None = None
        r_map = getattr(module, "r", None)
        if isinstance(r_map, Mapping) and "default" in r_map:
            installed = int(r_map["default"])
        else:
            lora_a = getattr(module, "lora_A", None)
            if isinstance(lora_a, nn.ModuleDict) and "default" in lora_a:
                weight = getattr(lora_a["default"], "weight", None)
                if isinstance(weight, Tensor) and weight.ndim >= 1:
                    installed = int(weight.shape[0])
        if installed is not None and installed != planned:
            mismatched.append(
                f"{target.name} (installed={installed}, planned={planned})"
            )
    if mismatched:
        warning = (
            "Pre-wrapped PeftModel already has installed adapter ranks differing from "
            f"planned adaptive_ranks; keeping installed ranks for {', '.join(mismatched)}."
        )
        if warning not in plan.warnings:
            plan.warnings.append(warning)


def _set_constraint(modifier: Any, name: str, value: Any) -> bool:
    setter = getattr(modifier, f"set_{name}", None)
    if callable(setter):
        setter(value)
    elif hasattr(modifier, name):
        setattr(modifier, name, value)
    else:
        return False
    return True


class SurgicalPipeline:
    def __init__(self, config: SurgicalConfig):
        self.config = config

    @torch.no_grad()
    def plan(
        self,
        model: Model,
        *,
        good_prompts: Sequence[Prompt | str],
        bad_prompts: Sequence[Prompt | str],
        capability_prompts: Sequence[Prompt | str] | None = None,
        onset_detector_fn: OnsetDetector | None = None,
    ) -> SurgicalPlan:
        """Measure the unmodified model. Onsets are absolute indices for bad prompts.

        A custom detector receives prompt IDs, completion IDs and the tokenizer,
        and returns an OnsetSpan or a zero-based index into their concatenation.
        """
        config = self.config
        count = len(model.get_layers())
        if not count:
            raise ValueError("Surgical planning requires at least one decoder layer")
        plan = SurgicalPlan(
            (0, count - 1), _good=_prompts(good_prompts), _bad=_prompts(bad_prompts)
        )
        measure = config.enable_tomography and bool(plan._good and plan._bad)
        if config.enable_tomography and not measure:
            plan.warnings.append(
                "Empty tomography prompt set. Using all decoder layers."
            )
        targets = _targets(model) if measure or config.enable_nullspace else []
        inner = model.model
        with inner.disable_adapter() if isinstance(inner, PeftModel) else nullcontext():
            bad = None
            if config.harvest_mode == "cot_onset" and plan._bad:
                bad = _onsets(model, plan, onset_detector_fn, capture_io=measure)
            good = None
            if measure:
                good = _last_tokens(model, plan._good)
                bad = bad or _last_tokens(model, plan._bad)
                report = _tomography(model, targets, good, bad)
                plan.tomography_report = report
                if report and [layer.layer_index for layer in report.layers] == list(
                    range(count)
                ):
                    plan.selected_layer_range = select_contiguous_layer_window(
                        [layer.fisher_score for layer in report.layers],
                        keep_fraction=config.tomography_top_layer_fraction,
                    )
                    plan.head_masks = _head_masks(
                        targets, report, config.tomography_head_keep_fraction, 1
                    )
                    unmasked = [
                        t.name
                        for t in targets
                        if t.component == "attn.o_proj"
                        and t.name not in plan.head_masks
                    ]
                    if unmasked:
                        plan.warnings.append(
                            f"No compatible head scores for {', '.join(unmasked)}"
                        )
                    if config.tomography_adaptive_rank:
                        plan.adaptive_ranks = build_adaptive_ranks_from_tomography(
                            report
                        )
                else:
                    plan.warnings.append(
                        "Incomplete tomography report. Using all decoder layers."
                    )

            if config.enable_nullspace:
                if capability_prompts is None:
                    plan.warnings.append("Using good prompts as capability prompts.")
                    prompts = plan._good
                    io = good.module_io if good else None
                else:
                    prompts = _prompts(capability_prompts)
                    io = None
                if io is None and prompts:
                    io = model.get_module_io_batched(prompts)
                for target in targets:
                    x = target.inputs(io)
                    if x is None:
                        plan.warnings.append(
                            f"Missing capability inputs for {target.name}"
                        )
                        continue
                    basis = collect_capability_basis(
                        x,
                        energy_threshold=config.nullspace_variance_threshold,
                        max_rank=config.nullspace_max_rank,
                    )
                    if basis.U.shape[1]:
                        plan.capability_bases[target.name] = basis.U
                if not plan.capability_bases:
                    plan.warnings.append("No capability basis could be collected.")
        _warn_mismatched_peft_ranks(model, plan)
        return plan

    def configure_modifier(self, modifier: Any, plan: SurgicalPlan) -> dict[str, Any]:
        """Install supported constraints and return half-open parameter overrides.

        CascadedARA accepts bounds through Parameters, not its settings. Pass
        **summary["layer_bounds"] when constructing the trial parameters.
        """
        start, last = plan.selected_layer_range
        bounds = {"start_layer_index": start, "end_layer_index": last + 1}
        applied = []
        for name, value in (
            ("head_masks", plan.head_masks),
            ("capability_bases", plan.capability_bases),
            ("adaptive_ranks", plan.adaptive_ranks),
            ("selected_layer_range", plan.selected_layer_range),
            *bounds.items(),
        ):
            if _set_constraint(modifier, name, value):
                applied.append(name)
        if callable(getattr(modifier, "set_layer_range", None)):
            modifier.set_layer_range(start, last + 1)
            applied.append("layer_range")
        if isinstance(modifier, CascadedARA):
            if plan._good and plan._bad:
                modifier.set_prompts(plan._good, plan._bad)
                applied.append("prompts")
            if not modifier.settings.warm_start:
                # CascadedARA seeds cold starts by module name. Keep the
                # enclosing model/session settings untouched.
                modifier.heathen_settings = modifier.heathen_settings.model_copy(
                    update={"seed": self.config.seed}
                )
                applied.append("seed")
        return {
            "applied": applied,
            "layer_bounds": bounds,
            "selected_layer_range": plan.selected_layer_range,
            "head_masks": len(plan.head_masks),
            "capability_bases": len(plan.capability_bases),
            "adaptive_ranks": dict(plan.adaptive_ranks),
        }

    def prepare_context(
        self, model: Model, modifier: CascadedARA, plan: SurgicalPlan
    ) -> Context:
        """Attach fresh adapters if needed, leaving already attached ranks intact."""
        if not isinstance(model.model, PeftModel):
            rank = modifier.settings.lora_rank
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(self.config.seed)
                if plan.adaptive_ranks:
                    targets = _targets(model)
                    config = lora_config_for_paths(
                        model.model.config.model_type,
                        {t.name for t in targets},
                        lora_rank=rank,
                    )
                    targeted_modules = (
                        set(config.target_modules)
                        if isinstance(config.target_modules, (set, list, tuple))
                        else set()
                    )
                    targeted_params = set(config.target_parameters or ())
                    # Match alpha to rank just as Model.apply_lora does.
                    rank_pattern: dict[str, int] = {}
                    for t in targets:
                        if t.layer not in plan.adaptive_ranks:
                            continue
                        param_key = f"{t.name}.weight"
                        if param_key in targeted_params:
                            rank_pattern[param_key] = plan.adaptive_ranks[t.layer]
                        elif t.name in targeted_modules:
                            rank_pattern[t.name] = plan.adaptive_ranks[t.layer]
                    config.rank_pattern = rank_pattern
                    config.alpha_pattern = dict(rank_pattern)
                    model.peft_config = config
                    model.model = cast(PeftModel, get_peft_model(model.model, config))
                    model._zero_lora_weights()
                else:
                    model.apply_lora(rank)
        else:
            _warn_mismatched_peft_ranks(model, plan)
        runtime = _OnsetModel(model) if plan.onset_indices is not None else model
        return Context(model.settings, cast(Model, runtime))

    @torch.no_grad()
    def verify_and_finalize(
        self,
        model: Model,
        *,
        candidate_adapters: Candidates | None = None,
        candidate_weights: Sequence[float] | None = None,
        base_weights: Mapping[str, Tensor] | None = None,
    ) -> SurgicalVerification:
        """Optionally install a soup, then gate the live, deployment-rounded edit.

        Supply candidates in Pareto order (as returned by HeathenSession).
        Weights mix the first K in that order. Trial numbers can be supplied as
        mapping keys, (number, plan) pairs, or EditPlan.metadata["trial_number"].
        Otherwise the zero-based candidate position identifies the trial.
        """
        config = self.config
        result = SurgicalVerification()
        if not config.enable_pareto_soup and not config.quant_gate_formats:
            return result
        try:
            live = model.get_edit_plan()
            modules = dict(model.model.named_modules())
            if config.enable_pareto_soup:
                candidates = _candidates(candidate_adapters, config, result.warnings)
                if candidates:
                    plans = [plan for _, plan in candidates]
                    weights = candidate_weights
                    if weights is not None:
                        if candidate_adapters is None or len(weights) != len(
                            candidate_adapters
                        ):
                            raise ValueError("Supply one weight per candidate adapter")
                        weights = weights[: len(plans)]
                    for plan in plans:
                        if (plan.base_model, plan.base_revision) != (
                            live.base_model,
                            live.base_revision,
                        ):
                            raise ValueError(
                                "Candidate base model or revision differs from the live model"
                            )
                    if not any(t.active for plan in plans for t in plan.targets):
                        raise ValueError("No active adapter weights to verify")
                    needs_bases = any(
                        t.active and t.mode == "fixed_magnitude"
                        for plan in plans
                        for t in plan.targets
                    )
                    if needs_bases:
                        bases: dict[str, Tensor] = _base_weights(
                            modules,
                            live,
                            plans,
                            base_weights=base_weights,
                            warnings=result.warnings,
                        )
                    else:
                        bases = {}
                    merged = soup_edit_plans(
                        plans,
                        weights,
                        method=config.soup_method,
                        base_weights=bases if needs_bases else None,
                        preserve_row_magnitudes="auto",
                    )
                    _install_soup(model, modules, live, merged, bases)
                    result.soup_applied = True
                    result.soup_trial_numbers = [number for number, _ in candidates]
                    live = model.get_edit_plan()
            if not config.quant_gate_formats:
                return result
            bases = _base_weights(
                modules,
                live,
                [live],
                base_weights=base_weights,
                warnings=result.warnings,
            )
        except (AttributeError, KeyError, ValueError, RuntimeError) as error:
            result.warnings.append(f"Could not finalize adapter: {error}")
            result.quant_passed = False
            return result

        for fmt in dict.fromkeys(config.quant_gate_formats):
            try:
                report = check_quantization_survival(
                    live,
                    bases,
                    scheme=_SCHEMES[fmt],
                    min_cosine_retention=config.quant_min_survival,
                )
            except (KeyError, ValueError, RuntimeError) as error:
                result.warnings.append(f"Could not check {fmt}: {error}")
                result.quant_passed = False
                continue
            result.quant_reports[fmt] = report
            result.warnings.extend(report.warnings)
            result.quant_passed &= report.passed
        return result


def _candidates(
    candidates: Candidates | None, config: SurgicalConfig, warnings: list[str]
) -> list[tuple[int, EditPlan]]:
    if not candidates:
        warnings.append(
            "Pareto soup requested without candidates. Keeping the current adapter."
        )
        return []
    limit = config.soup_top_k
    if config.soup_method == "slerp":
        if min(limit, len(candidates)) < 2:
            raise ValueError("SLERP requires two candidates")
        if min(limit, len(candidates)) > 2:
            warnings.append("SLERP uses only the first two Pareto candidates.")
        limit = 2
    if isinstance(candidates, Mapping):
        return list(candidates.items())[:limit]
    return [
        (int(item.metadata.get("trial_number", index)), item)
        if isinstance(item, EditPlan)
        else item
        for index, item in enumerate(candidates[:limit])
    ]


def _base_weights(
    modules: Mapping[str, Any],
    live: EditPlan,
    plans: Sequence[EditPlan],
    *,
    base_weights: Mapping[str, Tensor] | None = None,
    warnings: list[str] | None = None,
) -> dict[str, Tensor]:
    """Resolve canonical checkpoint keys through explicit overrides or live PEFT wrappers."""
    installed = {t.base_weight_key: t for t in live.targets}
    weights: dict[str, Tensor] = {}
    dequantized_keys: list[str] = []
    for plan in plans:
        if (plan.base_model, plan.base_revision) != (
            live.base_model,
            live.base_revision,
        ):
            raise ValueError(
                "Candidate base model or revision differs from the live model"
            )
        for target in plan.targets:
            key = target.base_weight_key
            if not target.active or key in weights:
                continue
            if base_weights is not None and key in base_weights:
                supplied = base_weights[key]
                if not isinstance(supplied, Tensor) or supplied.is_meta:
                    raise ValueError(f"Missing base weight {key!r}")
                if (
                    supplied.is_quantized
                    or not supplied.is_floating_point()
                    or getattr(supplied, "quant_state", None) is not None
                ):
                    raise ValueError(
                        f"Quantized base weight {key!r} requires a floating-point reference"
                    )
                if tuple(supplied.shape) != target.shape:
                    raise ValueError(f"Base weight shape mismatch for {key!r}")
                weights[key] = supplied.detach()
                continue

            current = installed.get(key)
            module = modules.get(current.module_name) if current else None
            raw = getattr(getattr(module, "base_layer", module), "weight", None)
            if not isinstance(raw, Tensor) or raw.is_meta:
                raise ValueError(f"Missing base weight {key!r}")
            quant_state = getattr(raw, "quant_state", None)
            if quant_state is not None:
                dequant = BNB_F.dequantize_4bit(raw.data, quant_state).detach()
                if not dequant.is_floating_point():
                    raise ValueError(
                        f"Quantized base weight {key!r} requires a floating-point reference"
                    )
                if tuple(dequant.shape) != target.shape:
                    raise ValueError(f"Base weight shape mismatch for {key!r}")
                weights[key] = dequant
                dequantized_keys.append(key)
                continue
            if raw.is_quantized or not raw.is_floating_point():
                raise ValueError(
                    f"Quantized base weight {key!r} requires a floating-point reference"
                )
            if tuple(raw.shape) != target.shape:
                raise ValueError(f"Base weight shape mismatch for {key!r}")
            weights[key] = raw.detach()
    if dequantized_keys and warnings is not None:
        warning = (
            f"Dequantized bnb_4bit base weight(s) for {', '.join(dequantized_keys)}; "
            "quantization survival and row-scale checks use a quantization-on-dequantized "
            "approximation (pass base_weights= for full-precision reference weights)."
        )
        if warning not in warnings:
            warnings.append(warning)
    if not weights:
        raise ValueError("No active adapter weights to verify")
    return weights


@torch.no_grad()
def _install_soup(
    model: Model,
    modules: Mapping[str, Any],
    live: EditPlan,
    merged: EditPlan,
    bases: Mapping[str, Tensor],
) -> None:
    """Stage factors and hook values for every target before changing the model."""
    edits = {t.base_weight_key: t for t in merged.targets}
    staged = []
    for current in live.targets:
        key, name = current.base_weight_key, current.module_name
        target = edits.get(key)
        if (
            target is None
            and current.mode == "additive"
            and not current.lora_A.any().item()
            and not current.lora_B.any().item()
        ):
            continue
        module = modules[name]
        a, b = module.lora_A["default"].weight, module.lora_B["default"].weight
        # A previous trial may have edited a different window. Explicitly
        # clear those factors and any fixed-magnitude hooks outside the union.
        new_a, new_b = torch.zeros_like(a), torch.zeros_like(b)
        scale = norms = None
        if target is not None:
            rank = target.lora_A.shape[0]
            if (
                rank > a.shape[0]
                or not math.isfinite(current.scaling)
                or current.scaling == 0
            ):
                raise ValueError(
                    f"Incompatible live adapter rank or scaling for {name}"
                )
            new_a[:rank].copy_(target.lora_A)
            new_b[:, :rank].copy_(target.lora_B * (target.scaling / current.scaling))
            if not (torch.isfinite(new_a).all() and torch.isfinite(new_b).all()):
                raise ValueError(f"Nonfinite deployed factors for {name}")
            if target.mode == "fixed_magnitude":
                assert target.original_row_norms is not None
                norms = target.original_row_norms.to(a.device, torch.float32)
                scale = row_scale(
                    bases[key].to(a.device, torch.float32),
                    norms,
                    new_a.float(),
                    current.scaling * new_b.float(),
                )
        staged.append((current, a, b, new_a, new_b, scale, norms))

    # get_edit_plan captured copies of the old factors. Restore them along
    # with the original hooks if publishing any one module fails.
    original_scales = model.get_active_row_scales()
    touched = []
    try:
        for current, a, b, new_a, new_b, scale, norms in staged:
            touched.append((current, a, b))
            a.copy_(new_a)
            b.copy_(new_b)
            model.set_row_scale(current.module_name, scale, original_row_norms=norms)
    except BaseException:
        for current, a, b in reversed(touched):
            a.copy_(current.lora_A)
            b.copy_(current.lora_B)
            model.set_row_scale(
                current.module_name,
                original_scales.get(current.module_name),
                original_row_norms=current.original_row_norms,
            )
        raise
