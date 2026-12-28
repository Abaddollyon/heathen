# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Heathen contributors

"""Composable modifier stacking with trial parameter namespacing."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import bitsandbytes.functional as BNB_F
import torch
from optuna import Trial
from optuna.distributions import CategoricalChoiceType
from optuna.trial import FrozenTrial
from peft import PeftModel
from pydantic import BaseModel
from torch import Tensor

from .config import DatasetSpecification
from .config import Settings as HeathenSettings
from .model import Model
from .modifier import Modifier, ModifierEntry, Serializable
from .modifiers.ara_math import row_scale
from .plugin import Context, load_plugin
from .utils import print


def _format_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _flatten_presentation(
    data: Mapping[str, Any],
    prefix: str,
    out: dict[str, str],
) -> None:
    for key, value in data.items():
        full_key = f"{prefix}.{key}"
        if isinstance(value, Mapping):
            _flatten_presentation(value, full_key, out)
        else:
            out[full_key] = _format_scalar(value)


@dataclass
class CompositeParameters(Serializable):
    """Ordered per-stage parameter dictionaries for a ``CompositeModifier``."""

    stages: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {"stages": [copy.deepcopy(stage) for stage in self.stages]}

    def to_presentation_dict(self) -> dict[str, str]:
        presented: dict[str, str] = {}
        for idx, stage in enumerate(self.stages):
            _flatten_presentation(stage, f"m{idx}", presented)
        return presented

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CompositeParameters:
        if "stages" not in data:
            raise ValueError(
                "CompositeParameters requires a 'stages' list of parameter dicts"
            )
        raw_stages = data["stages"]
        if not isinstance(raw_stages, list):
            raise TypeError(
                f"CompositeParameters 'stages' must be a list, got {type(raw_stages).__name__}"
            )
        stages: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_stages):
            if not isinstance(item, dict):
                raise TypeError(
                    f"CompositeParameters stage {idx} must be a dict, got {type(item).__name__}"
                )
            stages.append(copy.deepcopy(item))
        return cls(stages=stages)


class NamespacedTrial:
    """Proxy wrapping an Optuna ``Trial`` that namespaces parameter suggestions with ``f'{prefix}.'``."""

    def __init__(self, trial: Trial, prefix: str) -> None:
        cleaned = prefix.strip().rstrip(".")
        if not cleaned or any(ch.isspace() for ch in cleaned):
            raise ValueError(
                f"NamespacedTrial prefix must be a non-empty token without whitespace, got {prefix!r}"
            )
        self._trial = trial
        self._prefix = cleaned

    @property
    def prefix(self) -> str:
        return self._prefix

    @property
    def wrapped_trial(self) -> Trial:
        return self._trial

    def _prefixed(self, name: str) -> str:
        return f"{self._prefix}.{name}"

    def suggest_float(
        self,
        name: str,
        low: float,
        high: float,
        *,
        step: float | None = None,
        log: bool = False,
    ) -> float:
        return self._trial.suggest_float(
            self._prefixed(name),
            low,
            high,
            step=step,
            log=log,
        )

    def suggest_int(
        self,
        name: str,
        low: int,
        high: int,
        *,
        step: int = 1,
        log: bool = False,
    ) -> int:
        return self._trial.suggest_int(
            self._prefixed(name),
            low,
            high,
            step=step,
            log=log,
        )

    def suggest_categorical(
        self,
        name: str,
        choices: Sequence[CategoricalChoiceType],
    ) -> CategoricalChoiceType:
        return self._trial.suggest_categorical(self._prefixed(name), choices)

    def set_user_attr(self, key: str, value: Any) -> None:
        self._trial.set_user_attr(self._prefixed(key), value)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._trial, item)


def _is_peft_wrapped(model: Any) -> bool:
    inner = getattr(model, "model", None)
    if isinstance(inner, PeftModel):
        return True
    return bool(getattr(model, "_is_peft_wrapped", False))


_GATED_LORA_COMPOSITION_ERROR = (
    "GatedLoRA cannot be composed inside a multi-stage CompositeModifier because "
    "conditional runtime hooks cannot be statically merged across stages; run "
    "GatedLoRA as a standalone modifier (e.g. with inner_method='ara') or compose "
    "traits with heathen.cartridges."
)


def _is_gated_modifier(
    modifier: Any, plugin: str = "", _visited: set[int] | None = None
) -> bool:
    from .modifiers.gated_lora import ConditionalGateController, GatedLoRA

    if plugin == "GatedLoRA" or plugin.endswith(".GatedLoRA"):
        return True
    if modifier is None:
        return False
    seen = _visited if _visited is not None else set()
    obj_id = id(modifier)
    if obj_id in seen:
        return False
    seen.add(obj_id)

    if isinstance(modifier, GatedLoRA):
        return True
    if isinstance(getattr(modifier, "controller", None), ConditionalGateController):
        return True
    nested_entries = getattr(modifier, "entries", None)
    if isinstance(nested_entries, Sequence) and not isinstance(
        nested_entries, (str, bytes)
    ):
        return any(
            _is_gated_modifier(
                getattr(sub, "modifier", None),
                str(getattr(getattr(sub, "config", None), "plugin", "") or ""),
                seen,
            )
            for sub in nested_entries
        )
    return False


def _iter_attached_gate_controllers(
    modifier: Any, _visited: set[int] | None = None
) -> list[tuple[Any, Any]]:
    """Recursively yield ``(owner_modifier, controller)`` pairs for attached gate controllers."""
    from .modifiers.gated_lora import ConditionalGateController

    if modifier is None:
        return []
    seen = _visited if _visited is not None else set()
    obj_id = id(modifier)
    if obj_id in seen:
        return []
    seen.add(obj_id)

    found: list[tuple[Any, Any]] = []
    controller = getattr(modifier, "controller", None)
    if isinstance(controller, ConditionalGateController):
        found.append((modifier, controller))
    nested_entries = getattr(modifier, "entries", None)
    if isinstance(nested_entries, Sequence) and not isinstance(
        nested_entries, (str, bytes)
    ):
        for sub in nested_entries:
            found.extend(
                _iter_attached_gate_controllers(getattr(sub, "modifier", None), seen)
            )
    return found


class _DeferredLoraModelProxy:
    """Intercepts ``apply_lora`` during multi-stage ``init()`` to avoid double-wrapping PEFT."""

    def __init__(self, model: Any) -> None:
        self._model = model
        self.requested_ranks: list[int] = []

    def apply_lora(self, lora_rank: int) -> None:
        self.requested_ranks.append(int(lora_rank))

    def __getattr__(self, item: str) -> Any:
        return getattr(self._model, item)


class _ProxyContext:
    """Lightweight Context wrapper substituting a managed model proxy."""

    def __init__(self, ctx: Context, model_proxy: Any) -> None:
        self._ctx = ctx
        self._model_proxy = model_proxy

    def get_model(self) -> Any:
        return self._model_proxy

    def __getattr__(self, item: str) -> Any:
        return getattr(self._ctx, item)


class _ResetOnceModelProxy:
    """Intercepts ``reset_model`` and ``apply_lora`` so multi-stage reset executes once cleanly."""

    def __init__(self, model: Any) -> None:
        self._model = model
        self.reset_called = False
        self.fast_path: bool = True
        self.requested_ranks: list[int] = []

    def reset_model(self) -> bool:
        if not self.reset_called:
            self.reset_called = True
            result = self._model.reset_model()
            self.fast_path = bool(result) if result is not None else True
        return self.fast_path

    def apply_lora(self, lora_rank: int) -> None:
        self.requested_ranks.append(int(lora_rank))

    def __getattr__(self, item: str) -> Any:
        return getattr(self._model, item)


class CompositeModifier(Modifier[CompositeParameters]):
    """Sequentially composes an ordered non-empty list of ``ModifierEntry`` stages."""

    def __init__(
        self,
        entries: Sequence[ModifierEntry],
        heathen_settings: HeathenSettings | None = None,
    ) -> None:
        entry_list = list(entries)
        if not entry_list:
            raise ValueError("CompositeModifier requires at least one ModifierEntry")

        resolved_settings = (
            heathen_settings
            if heathen_settings is not None
            else entry_list[0].modifier.heathen_settings
        )
        super().__init__(heathen_settings=resolved_settings, settings=None)
        self.entries: list[ModifierEntry] = entry_list
        self._lora_rank: int | None = None

    @property
    def modifier_name(self) -> str:
        return " + ".join(entry.name for entry in self.entries)

    @property
    def reproducible(self) -> bool:
        return all(entry.modifier.reproducible for entry in self.entries)

    @staticmethod
    def stage_prefix(index: int) -> str:
        return f"m{index}"

    def _validate_multistage_entries(self) -> None:
        if len(self.entries) <= 1:
            return
        for entry in self.entries:
            plugin = getattr(getattr(entry, "config", None), "plugin", "") or ""
            if _is_gated_modifier(entry.modifier, str(plugin)):
                raise ValueError(_GATED_LORA_COMPOSITION_ERROR)

    @staticmethod
    def _reject_attached_gate_controller(
        entry: ModifierEntry,
        model: Any,
        lora_modules: list[tuple[str, Any]],
    ) -> None:
        attached = _iter_attached_gate_controllers(entry.modifier)
        if not attached:
            return
        for owner, controller in attached:
            controller.detach()
            owner.controller = None
        if lora_modules:
            CompositeModifier._zero_stage_state(model, lora_modules)
        elif hasattr(model, "clear_row_scales"):
            model.clear_row_scales()
        raise ValueError(_GATED_LORA_COMPOSITION_ERROR)

    def init(self, ctx: Context) -> None:
        self._validate_multistage_entries()
        model = ctx.get_model()
        already_peft = _is_peft_wrapped(model)
        model_proxy = _DeferredLoraModelProxy(model)
        proxy_ctx = cast(Context, _ProxyContext(ctx, model_proxy))

        for entry in self.entries:
            entry.modifier.init(proxy_ctx)
            if len(self.entries) > 1:
                self._reject_attached_gate_controller(
                    entry, model, self._iter_lora_modules(model)
                )

        if model_proxy.requested_ranks:
            target_rank = sum(model_proxy.requested_ranks)
            self._lora_rank = target_rank
            if not already_peft and not _is_peft_wrapped(model):
                model.apply_lora(target_rank)

    def suggest_parameters(self, ctx: Context, trial: Trial) -> CompositeParameters:
        stage_dicts: list[dict[str, Any]] = []
        for idx, entry in enumerate(self.entries):
            ns_trial = NamespacedTrial(trial, self.stage_prefix(idx))
            stage_params = entry.modifier.suggest_parameters(ctx, cast(Trial, ns_trial))
            stage_dicts.append(stage_params.to_dict())
        return CompositeParameters(stages=stage_dicts)

    @staticmethod
    def _iter_lora_modules(model: Any) -> list[tuple[str, Any]]:
        inner = getattr(model, "model", None)
        if inner is None or not hasattr(inner, "named_modules"):
            return []
        found: list[tuple[str, Any]] = []
        for name, mod in inner.named_modules():
            lora_a = getattr(mod, "lora_A", None)
            lora_b = getattr(mod, "lora_B", None)
            if (
                isinstance(lora_a, torch.nn.ModuleDict)
                and isinstance(lora_b, torch.nn.ModuleDict)
                and "default" in lora_a
                and "default" in lora_b
                and hasattr(mod, "base_layer")
            ):
                found.append((name, mod))
        return found

    @staticmethod
    def _zero_stage_state(model: Any, lora_modules: list[tuple[str, Any]]) -> None:
        if hasattr(model, "clear_row_scales"):
            model.clear_row_scales()
        with torch.no_grad():
            for _, mod in lora_modules:
                cast(Tensor, mod.lora_A["default"].weight).zero_()
                cast(Tensor, mod.lora_B["default"].weight).zero_()

    def modify_model(self, ctx: Context, parameters: CompositeParameters) -> None:
        if len(parameters.stages) != len(self.entries):
            raise ValueError(
                f"CompositeParameters has {len(parameters.stages)} stage(s), "
                f"expected {len(self.entries)} for {self.modifier_name!r}"
            )
        if len(self.entries) == 1:
            stage_params = self.entries[0].modifier.parameters_class.from_dict(
                parameters.stages[0]
            )
            self.entries[0].modifier.modify_model(ctx, stage_params)
            return

        self._validate_multistage_entries()

        model = ctx.get_model()
        lora_modules = self._iter_lora_modules(model)
        if not lora_modules:
            # Non-LoRA / stub test models: execute stages directly in order.
            for entry, stage_dict in zip(self.entries, parameters.stages, strict=True):
                stage_params = entry.modifier.parameters_class.from_dict(stage_dict)
                entry.modifier.modify_model(ctx, stage_params)
                self._reject_attached_gate_controller(entry, model, lora_modules)
            return

        # Capture each stage's LoRA factors and row-magnitude intent cleanly, then
        # compose deltas additively (exact rank concatenation when total rank fits,
        # deterministic SVD compression otherwise) with recomputed final row scales.
        stage_edits: dict[str, list[tuple[Tensor, Tensor, float]]] = {}
        preserved_norms: dict[str, Tensor] = {}

        for stage_idx, (entry, stage_dict) in enumerate(
            zip(self.entries, parameters.stages, strict=True)
        ):
            if stage_idx > 0:
                self._zero_stage_state(model, lora_modules)
            stage_params = entry.modifier.parameters_class.from_dict(stage_dict)
            entry.modifier.modify_model(ctx, stage_params)
            self._reject_attached_gate_controller(entry, model, lora_modules)

            orig_norm_map = getattr(model, "_original_row_norms", {})
            for name, mod in lora_modules:
                weight_A = cast(Tensor, mod.lora_A["default"].weight)
                weight_B = cast(Tensor, mod.lora_B["default"].weight)
                scaling_dict = getattr(mod, "scaling", {"default": 1.0})
                scaling = float(
                    scaling_dict["default"]
                    if isinstance(scaling_dict, dict)
                    else scaling_dict
                )
                A_f32 = weight_A.detach().to(
                    device="cpu", dtype=torch.float32, copy=True
                )
                B_f32 = weight_B.detach().to(
                    device="cpu", dtype=torch.float32, copy=True
                )
                nonzero_cols = (A_f32.abs().sum(dim=1) > 0) & (
                    B_f32.abs().sum(dim=0) > 0
                )
                if bool(nonzero_cols.any().item()):
                    stage_edits.setdefault(name, []).append(
                        (A_f32[nonzero_cols], B_f32[:, nonzero_cols], scaling)
                    )
                if name in orig_norm_map:
                    preserved_norms[name] = (
                        cast(Tensor, orig_norm_map[name])
                        .detach()
                        .to(device="cpu", dtype=torch.float32, copy=True)
                    )

        self._zero_stage_state(model, lora_modules)
        module_by_name = dict(lora_modules)

        with torch.no_grad():
            for name, edits in stage_edits.items():
                mod = module_by_name[name]
                weight_A = cast(Tensor, mod.lora_A["default"].weight)
                weight_B = cast(Tensor, mod.lora_B["default"].weight)
                r_cap = weight_A.shape[0]
                scaling_dict = getattr(mod, "scaling", {"default": 1.0})
                adapter_scaling = float(
                    scaling_dict["default"]
                    if isinstance(scaling_dict, dict)
                    else scaling_dict
                )
                if adapter_scaling == 0.0:
                    raise ValueError(
                        f"Adapter module {name!r} has zero scaling factor."
                    )
                total_rank = sum(a.shape[0] for a, _, _ in edits)
                if total_rank <= r_cap:
                    A_cat = torch.cat([a for a, _, _ in edits], dim=0)
                    B_cat = torch.cat(
                        [(s / adapter_scaling) * b for _, b, s in edits], dim=1
                    )
                    weight_A[:total_rank].copy_(
                        A_cat.to(weight_A.device, weight_A.dtype)
                    )
                    weight_B[:, :total_rank].copy_(
                        B_cat.to(weight_B.device, weight_B.dtype)
                    )
                else:
                    delta = torch.zeros(
                        (weight_B.shape[0], weight_A.shape[1]), dtype=torch.float32
                    )
                    for a, b, s in edits:
                        delta.add_(s * (b @ a))
                    U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
                    k = min(r_cap, S.shape[0])
                    sqrt_s = torch.sqrt(S[:k].clamp_min(0.0))
                    A_comp = sqrt_s[:, None] * Vh[:k]
                    B_comp = (U[:, :k] * sqrt_s[None, :]) / adapter_scaling
                    weight_A[:k].copy_(A_comp.to(weight_A.device, weight_A.dtype))
                    weight_B[:, :k].copy_(B_comp.to(weight_B.device, weight_B.dtype))

                if name in preserved_norms and hasattr(model, "set_row_scale"):
                    base_w = cast(Tensor, mod.base_layer.weight)
                    quant_state = getattr(base_w, "quant_state", None)
                    if quant_state is not None:
                        W = BNB_F.dequantize_4bit(base_w.data, quant_state).to(
                            weight_A.device, torch.float32
                        )
                    else:
                        W = base_w.detach().to(weight_A.device, torch.float32)
                    orig_norms = preserved_norms[name].to(
                        weight_A.device, torch.float32
                    )
                    final_scale = row_scale(
                        W,
                        orig_norms,
                        weight_A.detach().float(),
                        adapter_scaling * weight_B.detach().float(),
                    )
                    model.set_row_scale(
                        name, final_scale, original_row_norms=orig_norms
                    )

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        model_proxy = _ResetOnceModelProxy(model)
        proxy_ctx = cast(Context, _ProxyContext(ctx, model_proxy))

        for entry in self.entries:
            entry.modifier.reset_model(proxy_ctx)

        if not model_proxy.reset_called and hasattr(model, "reset_model"):
            model_proxy.reset_model()

        if not model_proxy.fast_path and not _is_peft_wrapped(model):
            summed_rank = sum(model_proxy.requested_ranks)
            target_rank = max(summed_rank, self._lora_rank or 0)
            if target_rank > 0:
                self._lora_rank = target_rank
                model.apply_lora(target_rank)

    def render_trial_parameters(self, trial: Trial | FrozenTrial) -> dict[str, str]:
        composite = CompositeParameters.from_dict(trial.user_attrs["parameters"])
        if len(composite.stages) != len(self.entries):
            raise ValueError(
                f"Trial parameters contain {len(composite.stages)} stage(s), "
                f"expected {len(self.entries)}"
            )
        rendered: dict[str, str] = {}
        for idx, (entry, stage_dict) in enumerate(
            zip(self.entries, composite.stages, strict=True)
        ):
            prefix = self.stage_prefix(idx)
            stage_params = entry.modifier.parameters_class.from_dict(stage_dict)
            for key, value in stage_params.to_presentation_dict().items():
                rendered[f"{prefix}.{key}"] = value
        return rendered

    def get_dataset_specifications(self) -> list[DatasetSpecification]:
        specifications: list[DatasetSpecification] = []
        for entry in self.entries:
            specifications.extend(entry.modifier.get_dataset_specifications())
        return specifications

    def write_settings_to_config(
        self,
        top_namespace: str = "modifier",
        instance_name: str | None = None,
    ) -> None:
        del instance_name
        for entry in self.entries:
            entry.modifier.write_settings_to_config(
                top_namespace,
                entry.config.instance_name,
            )


def load_and_init_composite_modifier(
    settings: HeathenSettings,
    model: Model,
) -> CompositeModifier:
    """Load one or more configured modifier plugins and initialize them as a ``CompositeModifier``."""
    modifier_configs = settings.modifiers
    if not modifier_configs:
        raise ValueError("No modifiers configured. Set 'modifiers' in config.toml")

    modifier_keys: set[str] = set()
    entries: list[ModifierEntry] = []

    for config in modifier_configs:
        modifier_cls = load_plugin(name=config.plugin, base_class=Modifier)
        modifier_cls.validate_contract()

        instance_name = config.instance_name or None
        print(
            f"* Loaded: [bold]{modifier_cls.__name__}"
            f"{' - ' + instance_name if instance_name else ''}[/bold]"
        )

        raw_settings = modifier_cls.get_settings_raw(
            settings.model_extra,
            "modifier",
            instance_name,
        )
        modifier_settings: BaseModel | None = modifier_cls.validate_settings(
            raw_settings
        )
        modifier = modifier_cls(
            heathen_settings=settings,
            settings=modifier_settings,
        )

        modifier_key = (
            modifier_cls.__name__
            if not instance_name
            else f"{modifier_cls.__name__}_{instance_name}"
        )
        if modifier_key in modifier_keys:
            raise ValueError(
                f"Duplicate modifier instance name: {modifier_key}. "
                "Give each instance a unique `instance_name`."
            )
        modifier_keys.add(modifier_key)

        display_name = (
            f"{modifier.modifier_name} - {instance_name}"
            if instance_name
            else modifier.modifier_name
        )
        entries.append(
            ModifierEntry(modifier=modifier, config=config, name=display_name)
        )

    composite = CompositeModifier(entries, heathen_settings=settings)
    composite.init(Context(settings=settings, model=model))
    return composite
