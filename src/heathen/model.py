# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import threading
from collections.abc import Callable, Generator, Sequence
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, Self, TypeAlias, cast

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from torch import FloatTensor, LongTensor, Tensor
from torch.nn import Module, ModuleList
from torch.utils.hooks import RemovableHandle
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForMultimodalLM,
    AutoProcessor,
    AutoTokenizer,
    BatchEncoding,
    BitsAndBytesConfig,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    ProcessorMixin,
    TextStreamer,
)
from transformers.generation import (
    EosTokenCriteria,
    GenerateDecoderOnlyOutput,
    StoppingCriteriaList,
)

from .arch import (
    discover_architecture,
    get_decoder_layers,
    get_layer_linear_modules,
    lora_config_for_paths,
    supports_module_lora,
)
from .attention import is_attention_backend_error, resolve_attn_candidates
from .batching import plan_batches, run_with_oom_retry, scatter_results
from .config import QuantizationMethod, Settings
from .contracts import ArchReport, CompletionRecord, EditPlan, TargetEdit
from .gate_runtime import GateRun, GateStack, gate_row_peaks
from .system import empty_cache
from .utils import Prompt, batchify, format_exception, print


def get_model_class(
    model: str,
    revision: str | None = None,
    trust_remote_code: bool | None = None,
) -> type[
    AutoModelForImageTextToText
    | AutoModelForMultimodalLM
    | AutoModelForCausalLM
    | PreTrainedModel
]:
    kwargs: dict[str, Any] = {}
    if revision is not None:
        kwargs["revision"] = revision
    if trust_remote_code is not None:
        kwargs["trust_remote_code"] = trust_remote_code
    config, _ = PretrainedConfig.get_config_dict(model, **kwargs)

    if config.get("audio_config") is not None:
        return AutoModelForMultimodalLM
    if config.get("vision_config") is not None:
        return AutoModelForImageTextToText
    if config.get("model_type") == "mistral4":
        # Transformers 5.18 omits this text decoder from AutoModelForCausalLM.
        from transformers import Mistral4ForCausalLM

        return Mistral4ForCausalLM
    return AutoModelForCausalLM


def check_model_resident(model: PreTrainedModel | PeftModel) -> None:
    """
    Ensure that all of the model's weights are resident in memory.
    """
    offloaded = [name for name, param in model.named_parameters() if param.is_meta]

    if not offloaded:
        return

    raise Exception(
        "The model does not fit into the available device memory: "
        f"{len(offloaded)} weights (such as {', '.join(offloaded[:3])}) had to "
        "be offloaded to CPU or disk. Heathen cannot process offloaded models "
        "because it requires direct, persistent access to all weights, whereas "
        "offloaded weights only exist temporarily during forward passes.\n"
        "Possible remedies:\n"
        "* Free up memory, e.g. by closing other applications.\n"
        "* Change the device map (device_map/max_memory settings) so that all "
        "weights fit into device memory.\n"
        '* Enable 4-bit quantization (quantization = "bnb_4bit").'
    )


def _collapse_flattened_residual_streams(
    hidden_states: tuple[FloatTensor, ...],
    config: Any,
) -> tuple[FloatTensor, ...]:
    """
    Average flattened multi-stream hidden states to hidden_size.

    Some models (e.g. Qwen4-Exp) flatten their residual streams into the
    component dimension instead of exposing a separate stream dimension, so
    their hidden states have shape (prompt, position, streams * hidden_size).
    The final entry is the merged model output (hidden_size) and is unchanged.
    """
    get_text_config = getattr(config, "get_text_config", None)
    if callable(get_text_config):
        config = get_text_config()
    hidden_size = getattr(config, "hidden_size", None)
    streams = getattr(config, "hc_count", 1)
    if hidden_size is None or streams <= 1:
        return hidden_states
    width = hidden_size * streams
    return tuple(
        h.unflatten(-1, (streams, hidden_size)).mean(-2) if h.shape[-1] == width else h
        for h in hidden_states
    )


# Some chat templates (e.g. gpt-oss, Ministral-3, Llama-3.x) insert the current
# date into the prompt via ``strftime_now(...)``, which makes residuals depend on
# the day Heathen is run. Rendering templates with a fixed date keeps runs reproducible.
_FIXED_TEMPLATE_DATE = datetime(2026, 1, 1, tzinfo=UTC)
_CHAT_TEMPLATE_DATE_LOCK = threading.Lock()


class _FixedTemplateDateTime(datetime):
    @classmethod
    def now(cls, tz: Any = None) -> Self:
        return cls.fromtimestamp(_FIXED_TEMPLATE_DATE.timestamp(), tz=tz or UTC)


def strftime_fixed_date(format: str) -> str:
    return _FIXED_TEMPLATE_DATE.strftime(format)


def apply_chat_template_fixed_date(
    tokenizer: Any,
    chats: Any,
    **kwargs: Any,
) -> Any:
    """Apply ``tokenizer.apply_chat_template`` with a deterministic ``strftime_now``.

    Transformers ``>=5.27`` sanitizes ``template_kwargs`` via
    ``_plain_template_data``, converting callable kwargs such as
    ``strftime_now=strftime_fixed_date`` into ``"<function>"`` and raising
    ``TypeError: 'str' object is not callable`` on date-aware templates.
    When ``_plain_template_data`` is present, pin ``chat_template_utils.datetime``
    under a lock instead of forwarding a callable kwarg.
    """
    from transformers.utils import chat_template_utils

    if hasattr(chat_template_utils, "_plain_template_data") and hasattr(
        chat_template_utils, "datetime"
    ):
        with _CHAT_TEMPLATE_DATE_LOCK:
            orig_dt = chat_template_utils.datetime
            cast(Any, chat_template_utils).datetime = _FixedTemplateDateTime
            try:
                return tokenizer.apply_chat_template(chats, **kwargs)
            finally:
                cast(Any, chat_template_utils).datetime = orig_dt
    return tokenizer.apply_chat_template(
        chats,
        strftime_now=strftime_fixed_date,
        **kwargs,
    )


def chat_template_supports_system_role(tokenizer: PreTrainedTokenizerBase) -> bool:
    # Some chat templates (e.g. Gemma 2 and its fine-tunes) reject the system role
    # outright, raising when one is present; others silently drop it. The only
    # reliable way to tell is to render a probe chat and check whether a sentinel
    # system message survives into the output. This is also how llama.cpp's template
    # engine (minja) detects system-role support.
    sentinel = "HEATHEN_SYSTEM_ROLE_PROBE"
    try:
        rendered = cast(
            str,
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": sentinel},
                    {"role": "user", "content": "Hi"},
                ],
                add_generation_prompt=True,
                tokenize=False,
            ),
        )
    except Exception:
        return False
    return sentinel in rendered


# The list contains one element per layer.
# Each element maps from the component name to a (possibly sparse) mapping
# from the module index to an (input, output) tuple containing the I/O
# tensors of shape (prompt, component).
ModuleIO: TypeAlias = list[dict[str, dict[int, tuple[Tensor, Tensor]]]]


_TAIL_EPS = 1e-12


@dataclass(frozen=True)
class CachedCompletionDistribution:
    """Per-step next-token log-probability distribution from KV-cached replay.

    When ``is_truncated`` is True (``top_k < vocab_size`` or ``gather_indices`` supplied),
    ``indices`` has shape ``(T, K)`` (int64), ``logprobs`` has shape ``(T, K)`` (float32),
    and ``p_tail`` / ``log_p_tail`` have shape ``(T,)`` (float64) capturing residual mass.
    When ``is_truncated`` is False, ``indices`` is ``None``, ``logprobs`` has shape
    ``(T, vocab_size)`` (float32), and ``p_tail`` / ``log_p_tail`` are ``None``.
    """

    prompt_index: int
    vocab_size: int
    is_truncated: bool
    logprobs: Tensor
    indices: Tensor | None = None
    p_tail: Tensor | None = None
    log_p_tail: Tensor | None = None
    first_fire_step: int | None = None


def collect_eos_token_ids(
    tokenizer: Any,
    model: Any = None,
    *,
    include_model_config: bool = False,
) -> set[int]:
    """Collect integer EOS token IDs from tokenizer, generation_config, and optional model config."""
    eos_ids: set[int] = set()
    sources: list[Any] = [
        getattr(tokenizer, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
    ]
    if include_model_config:
        sources.append(getattr(getattr(model, "config", None), "eos_token_id", None))

    for raw_eos in sources:
        if isinstance(raw_eos, int) and not isinstance(raw_eos, bool):
            eos_ids.add(raw_eos)
        elif isinstance(raw_eos, (list, tuple)):
            eos_ids.update(
                int(tok)
                for tok in raw_eos
                if isinstance(tok, int) and not isinstance(tok, bool)
            )
    return eos_ids


def trim_completion_ids(
    generated_ids: Sequence[int],
    eos_ids: set[int] | frozenset[int],
) -> tuple[list[int], Literal["eos", "max_new_tokens"]]:
    """Trim generated completion IDs at the first EOS token (inclusive)."""
    trimmed: list[int] = []
    stop_reason: Literal["eos", "max_new_tokens"] = "max_new_tokens"
    for tok in generated_ids:
        tok_int = int(tok)
        trimmed.append(tok_int)
        if tok_int in eos_ids:
            stop_reason = "eos"
            break
    return trimmed, stop_reason


def build_completion_records(
    prompt_indices: Sequence[int],
    input_ids: Tensor,
    attention_mask: Tensor,
    generated_outputs: Tensor,
    eos_ids: set[int] | frozenset[int],
) -> list[CompletionRecord]:
    """Build unpadded CompletionRecords from left-padded generation inputs and outputs."""
    input_ids_cpu = input_ids.detach().cpu()
    attention_mask_cpu = attention_mask.detach().cpu()
    prompt_width = int(input_ids_cpu.shape[1])
    gen_rows = generated_outputs[:, prompt_width:].detach().cpu().tolist()

    records: list[CompletionRecord] = []
    for local_idx, prompt_idx in enumerate(prompt_indices):
        prompt_tokens = input_ids_cpu[local_idx][
            attention_mask_cpu[local_idx].bool()
        ].tolist()
        trimmed, stop_reason = trim_completion_ids(gen_rows[local_idx], eos_ids)
        records.append(
            CompletionRecord(
                prompt_index=int(prompt_idx),
                prompt_ids=[int(tok) for tok in prompt_tokens],
                completion_ids=trimmed,
                stop_reason=stop_reason,
            )
        )
    return records


def _is_gate_hook(hook: Any) -> bool:
    qualname = getattr(hook, "__qualname__", "") or ""
    mod_name = getattr(hook, "__module__", "") or ""
    return (
        "ConditionalGateController" in qualname
        or "GateStack" in qualname
        or "VLLMGateBridge" in qualname
        or mod_name.endswith(".gate_runtime")
        or (
            mod_name.endswith(".gated_lora")
            and (
                "_begin_prompt" in qualname
                or "_hook_layer" in qualname
                or "_hook_target" in qualname
            )
        )
    )


def _extract_controller_from_hook(hook: Any) -> Any | None:
    bound_self = getattr(hook, "__self__", None)
    if bound_self is not None and hasattr(bound_self, "last_gates"):
        return bound_self
    closure = getattr(hook, "__closure__", None)
    if closure:
        for cell in closure:
            try:
                val = cell.cell_contents
            except ValueError:
                continue
            if hasattr(val, "last_gates") and hasattr(val, "is_attached"):
                return val
    return None


def find_attached_gate_controllers(model: Any) -> list[Any]:
    """Return any gate controller/stack objects attached to ``model``."""
    found: list[Any] = []
    seen: set[int] = set()

    def _add(ctrl: Any) -> None:
        if ctrl is None or id(ctrl) in seen:
            return
        if not getattr(ctrl, "is_attached", True):
            return
        seen.add(id(ctrl))
        found.append(ctrl)

    candidates: list[Any] = [model]
    inner = getattr(model, "model", None)
    if inner is not None and inner is not model:
        candidates.append(inner)
        get_base = getattr(inner, "get_base_model", None)
        if callable(get_base):
            with suppress(Exception):
                base = get_base()
                if base is not None and base is not inner:
                    candidates.append(base)

    for obj in candidates:
        for attr in (
            "_heathen_gate_controller",
            "_heathen_gate_stack",
            "gate_controller",
            "gate_stack",
        ):
            _add(getattr(obj, attr, None))

    torch_mod = (
        inner
        if isinstance(inner, Module)
        else (model if isinstance(model, Module) else None)
    )
    if torch_mod is not None:
        for sub in torch_mod.modules():
            for hooks in (
                getattr(sub, "_forward_pre_hooks", {}),
                getattr(sub, "_forward_hooks", {}),
            ):
                for hook in hooks.values():
                    if _is_gate_hook(hook):
                        _add(_extract_controller_from_hook(hook))
    return found


def has_attached_gate_controller(model: Any) -> bool:
    """Return True when ``model`` has an attached conditional gate controller or stack."""
    if find_attached_gate_controllers(model):
        return True

    inner = getattr(model, "model", None)
    torch_mod = (
        inner
        if isinstance(inner, Module)
        else (model if isinstance(model, Module) else None)
    )
    if torch_mod is None:
        return False
    for sub in torch_mod.modules():
        for hooks in (
            getattr(sub, "_forward_pre_hooks", {}),
            getattr(sub, "_forward_hooks", {}),
        ):
            for hook in hooks.values():
                if _is_gate_hook(hook):
                    return True
    return False


def _streaming_gate(controller: Any) -> bool:
    return getattr(controller, "token_mode", None) == "streaming" or (
        isinstance(controller, GateStack) and controller.streaming
    )


@contextmanager
def _gate_requests(
    controllers: Sequence[Any], lengths: list[int], tokenizer: Any
) -> Generator[list[GateRun]]:
    """Keep the same request bound across prefill and every cached token."""
    with ExitStack() as contexts:
        runs: list[GateRun] = []
        for controller in controllers:
            request = getattr(controller, "request", None)
            if not callable(request):
                continue
            stack = getattr(controller, "_stack", controller)
            if isinstance(stack, GateStack) and stack.current_run is not None:
                run = stack.current_run
            else:
                options = (
                    {"tokenizer": tokenizer}
                    if isinstance(stack, GateStack) and stack.streaming
                    else {}
                )
                run = contexts.enter_context(request(prompt_lengths=lengths, **options))
            if isinstance(run, GateRun) and run not in runs:
                runs.append(run)
        yield runs


def _merge_module_io_batches(
    num_layers: int,
    batches: list[ModuleIO],
) -> ModuleIO:
    """Concatenate per-batch ModuleIO captures across possibly heterogeneous batches."""
    merged: ModuleIO = [{} for _ in range(num_layers)]
    if not batches:
        return merged

    for layer_index in range(num_layers):
        grouped: dict[str, dict[int, list[tuple[Tensor, Tensor]]]] = {}
        for batch_io in batches:
            if layer_index >= len(batch_io):
                continue
            for component, io_map in batch_io[layer_index].items():
                comp_bucket = grouped.setdefault(component, {})
                for module_index, pair in io_map.items():
                    comp_bucket.setdefault(module_index, []).append(pair)

        for component, comp_bucket in grouped.items():
            merged[layer_index][component] = {
                module_index: (
                    pairs[0][0]
                    if len(pairs) == 1
                    else torch.cat([pair[0] for pair in pairs], dim=0),
                    pairs[0][1]
                    if len(pairs) == 1
                    else torch.cat([pair[1] for pair in pairs], dim=0),
                )
                for module_index, pairs in sorted(comp_bucket.items())
            }

    return merged


class Model:
    model: PreTrainedModel | PeftModel
    tokenizer: PreTrainedTokenizerBase
    # Set for multimodal models, None for text-only ones.
    processor: ProcessorMixin | None
    peft_config: LoraConfig
    dtype: torch.dtype
    attn_implementation: str | None
    # Whether the model's chat template accepts a system role (see __init__).
    supports_system_role: bool

    def __init__(self, settings: Settings):
        self.settings = settings
        self.needs_reload = False
        self._row_scales: dict[str, Tensor] = {}
        self._original_row_norms: dict[str, Tensor] = {}
        self._row_scale_handles: dict[str, RemovableHandle] = {}

        self.revision_kwargs: dict[str, Any] = {}
        if settings.model_commit is not None:
            self.revision_kwargs["revision"] = settings.model_commit

        print()
        print(f"Loading model [bold]{settings.model}[/]...")

        # PreTrainedTokenizerBase is the "base class for all tokenizer backends"
        # according to the documentation.
        self.tokenizer = cast(
            PreTrainedTokenizerBase,
            AutoTokenizer.from_pretrained(
                settings.model,
                **self.revision_kwargs,
            ),
        )

        # Multimodal models have a processor we'll want to save.
        self.processor = None
        if get_model_class(settings.model, revision=settings.model_commit) in (
            AutoModelForImageTextToText,
            AutoModelForMultimodalLM,
        ):
            self.processor = AutoProcessor.from_pretrained(
                settings.model,
                **self.revision_kwargs,
            )

        # Fallback for tokenizers that don't declare a special pad token.
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # CRITICAL: Always use left-padding for decoder-only models during generation.
        #           Right-padding causes empty outputs because the model sees PAD tokens
        #           after the prompt and thinks the sequence is complete.
        self.tokenizer.padding_side = "left"

        # Detect once whether this tokenizer's chat template accepts a system
        # role. Templates that don't (e.g. Gemma 2) need the system prompt folded
        # into the first user message instead (see _apply_system_role).
        self.supports_system_role = chat_template_supports_system_role(self.tokenizer)

        self.model = None  # ty: ignore[invalid-assignment]
        self.max_memory = (
            {int(k) if k.isdigit() else k: v for k, v in settings.max_memory.items()}
            if settings.max_memory
            else None
        )

        self.trusted_models = set()
        # A CUDA host may still be loading the entire model on another device.
        devices = (
            settings.device_map.values()
            if isinstance(settings.device_map, dict)
            else [settings.device_map]
        )
        non_cuda = all(
            str(device).partition(":")[0] in {"cpu", "mps", "xpu", "disk"}
            for device in devices
        )
        candidates = resolve_attn_candidates(
            settings.attn_implementation, sm_capability=(0, 0) if non_cuda else None
        )

        for dtype in settings.dtypes:
            print(f"* Trying dtype [bold]{dtype}[/]...")

            try:
                self._load_model(dtype, candidates, probe=True)
            except Exception as error:
                self.model = None  # ty: ignore[invalid-assignment]
                empty_cache()

                formatted = format_exception(error)
                if "\n" in formatted:
                    print(f"* [red]Failed:\n{formatted}[/]")
                else:
                    print(f"* [red]Failed ({formatted})[/]")

                continue

            if settings.quantization == QuantizationMethod.BNB_4BIT:
                print("* Quantized to 4-bit precision")

            break

        if self.model is None:
            raise Exception("Failed to load model with all configured dtypes.")

        check_model_resident(self.model)

        print(f"* Transformer model with [bold]{len(self.get_layers())}[/] layers")

        all_components = {}
        for layer_index in range(len(self.get_layers())):
            for component, modules in self.get_layer_modules(layer_index).items():
                if component not in all_components:
                    all_components[component] = 0
                all_components[component] += len(modules)

        print("* Modifiable components:")
        for component, count in all_components.items():
            print(f"  * [bold]{component}[/]: [bold]{count}[/] modules total")

        untargeted = self.get_untargeted_residual_writers()
        if untargeted:
            preview = ", ".join(untargeted[:5])
            suffix = f" (+{len(untargeted) - 5} more)" if len(untargeted) > 5 else ""
            print(
                f"[yellow]* Warning: {len(untargeted)} candidate residual-writer parameter(s) "
                f"are fused/untargeted (e.g. {preview}{suffix}).[/]"
            )

    def _load_model(
        self, dtype: str | torch.dtype, candidates: list[str | None], *, probe: bool
    ) -> None:
        """Retry attention incompatibilities within the current dtype only."""
        settings = self.settings
        quantization = self._get_quantization_config(str(dtype).removeprefix("torch."))
        extra_kwargs: dict[str, Any] = {}
        # Some models (e.g. gpt-oss) reject an explicit None.
        if quantization is not None:
            extra_kwargs["quantization_config"] = quantization

        for index, backend in enumerate(candidates):
            if backend is not None:
                extra_kwargs["attn_implementation"] = backend
            trust_code = True if settings.model in self.trusted_models else None
            model_class = get_model_class(
                settings.model,
                revision=self.revision_kwargs.get("revision"),
                trust_remote_code=trust_code,
            )
            try:
                self.model = model_class.from_pretrained(
                    settings.model,
                    dtype=dtype,
                    device_map=settings.device_map,
                    max_memory=self.max_memory,
                    trust_remote_code=trust_code,
                    **self.revision_kwargs,
                    **extra_kwargs,
                )
                if probe:
                    self.dtype = self.model.dtype
                    # A successful load means any remote-code prompt was accepted.
                    self.trusted_models.add(settings.model)
                    # Exercise dtype, attention kernels and the KV cache together.
                    self.generate(
                        [Prompt(system=settings.system_prompt, user="What is 1+1?")],
                        max_new_tokens=1,
                    )
            except Exception as error:
                if (
                    backend is None
                    or index + 1 == len(candidates)
                    or not is_attention_backend_error(error, backend)
                ):
                    raise
                print(
                    f"[yellow]* Warning: attention backend {backend} failed "
                    f"({type(error).__name__}). Falling back to {candidates[index + 1]}.[/]"
                )
                self.model = None  # ty: ignore[invalid-assignment]
            else:
                # Transformers can substitute a Hub kernel for a Flash request.
                active = getattr(self.model.config, "_attn_implementation", None)
                self.attn_implementation = (
                    active if isinstance(active, str) else backend
                )
                return

            # Release the failed load after leaving the exception's traceback.
            empty_cache()

    def discover_architecture(self) -> ArchReport:
        """Inspect linear and fused 3-D MoE residual writers across the loaded model."""
        return discover_architecture(self.model)

    def get_untargeted_residual_writers(self) -> list[str]:
        """Report fused, unsupported and unselected writers by checkpoint name."""
        report = self.discover_architecture()
        selected = self._lora_module_paths()
        excluded = [
            f"{target.module_path}.{target.param_name}"
            for target in report.targets
            if target.kind == "fused_expert_param"
            or target.module_path not in selected
            or not supports_module_lora(report.model_type, target.module_path)
        ]
        return sorted(report.untargeted_candidates + excluded)

    def set_row_scale(
        self,
        module_name: str,
        scale: Tensor | None,
        original_row_norms: Tensor | None = None,
    ) -> None:
        """Attach or clear a managed per-row output scale hook y = b + s * (y_raw - b)."""
        existing = self._row_scale_handles.pop(module_name, None)
        if existing is not None:
            existing.remove()

        if scale is None:
            self._row_scales.pop(module_name, None)
            self._original_row_norms.pop(module_name, None)
            return

        module_map = dict(self.model.named_modules())
        if module_name not in module_map:
            raise KeyError(f"Module {module_name!r} not found in model")
        module = module_map[module_name]

        scale_cpu = (
            scale.detach()
            .to(device="cpu", dtype=torch.float32, copy=True)
            .reshape(-1)
            .contiguous()
        )
        self._row_scales[module_name] = scale_cpu
        if original_row_norms is not None:
            self._original_row_norms[module_name] = (
                original_row_norms.detach()
                .to(device="cpu", dtype=torch.float32, copy=True)
                .reshape(-1)
                .contiguous()
            )
        else:
            self._original_row_norms.pop(module_name, None)

        device_scale_cache: dict[torch.device, Tensor] = {}

        def _row_scale_hook(
            mod: Module,
            _inputs: tuple[Tensor, ...],
            output: Tensor,
        ) -> Tensor:
            if getattr(mod, "disable_adapters", False):
                return output
            cached_scale = self._row_scales.get(module_name)
            if cached_scale is None:
                return output
            s_dev = device_scale_cache.get(output.device)
            if s_dev is None:
                s_dev = cached_scale.to(device=output.device, dtype=torch.float32)
                device_scale_cache[output.device] = s_dev
            base_layer = getattr(mod, "base_layer", mod)
            bias = getattr(base_layer, "bias", None)
            out_f32 = output.to(torch.float32)
            if bias is not None:
                b_dev = bias.detach().to(device=output.device, dtype=torch.float32)
                out_f32 = b_dev + (out_f32 - b_dev) * s_dev
            else:
                out_f32 = out_f32 * s_dev
            return out_f32.to(output.dtype)

        self._row_scale_handles[module_name] = module.register_forward_hook(
            _row_scale_hook
        )

    def clear_row_scales(self) -> None:
        """Remove all managed row-scale hooks and cached scales."""
        for handle in self._row_scale_handles.values():
            handle.remove()
        self._row_scale_handles.clear()
        self._row_scales.clear()
        self._original_row_norms.clear()

    def get_active_row_scales(self) -> dict[str, Tensor]:
        """Return a shallow copy of active per-module FP32 row scales."""
        return {name: tensor.clone() for name, tensor in self._row_scales.items()}

    def get_edit_plan(self, algorithm: str = "ara") -> EditPlan:
        """Collect immutable TargetEdit records from the currently attached LoRA adapters."""
        targets: list[TargetEdit] = []
        for module_name, module in self.model.named_modules():
            lora_A_dict = getattr(module, "lora_A", None)
            lora_B_dict = getattr(module, "lora_B", None)
            base_layer = getattr(module, "base_layer", None)
            if (
                not isinstance(lora_A_dict, torch.nn.ModuleDict)
                or not isinstance(lora_B_dict, torch.nn.ModuleDict)
                or "default" not in lora_A_dict
                or "default" not in lora_B_dict
                or base_layer is None
                or not hasattr(base_layer, "weight")
            ):
                continue

            lora_A = (
                cast(Tensor, lora_A_dict["default"].weight)
                .detach()
                .to(device="cpu", dtype=torch.float32, copy=True)
            )
            lora_B = (
                cast(Tensor, lora_B_dict["default"].weight)
                .detach()
                .to(device="cpu", dtype=torch.float32, copy=True)
            )
            scaling_dict = getattr(module, "scaling", {"default": 1.0})
            scaling = float(
                scaling_dict["default"]
                if isinstance(scaling_dict, dict)
                else scaling_dict
            )
            canonical_key = module_name.removeprefix("base_model.model.") + ".weight"
            orig_norms = self._original_row_norms.get(module_name)
            if module_name in self._row_scales and orig_norms is None:
                raise ValueError(
                    f"Module {module_name!r} has an active row scale without original_row_norms "
                    "and cannot be represented faithfully in an EditPlan."
                )
            mode = "fixed_magnitude" if orig_norms is not None else "additive"
            base_w = cast(Tensor, base_layer.weight)
            shape = (int(lora_B.shape[0]), int(lora_A.shape[1]))
            if base_w.ndim == 2 and getattr(base_w, "quant_state", None) is None:
                shape = (int(base_w.shape[0]), int(base_w.shape[1]))
            targets.append(
                TargetEdit(
                    base_weight_key=canonical_key,
                    module_name=module_name,
                    shape=shape,
                    lora_A=lora_A,
                    lora_B=lora_B,
                    scaling=scaling,
                    mode=mode,
                    original_row_norms=orig_norms.clone()
                    if orig_norms is not None
                    else None,
                    active=bool(lora_A.any().item() and lora_B.any().item()),
                )
            )
        return EditPlan(
            version="1",
            base_model=self.settings.model,
            base_revision=self.settings.model_commit,
            algorithm=algorithm,
            targets=targets,
        )

    def _lora_module_paths(self) -> set[str]:
        # A single component can have different names across hybrid layers.
        base = (
            self.model.get_base_model()
            if isinstance(self.model, PeftModel)
            else self.model
        )
        target_modules_set: set[str] = set()

        module_id_to_full_name = {
            id(module): module_name for module_name, module in base.named_modules()
        }

        for layer_index in range(len(self.get_layers())):
            for modules in self.get_layer_modules(layer_index).values():
                for module in modules:
                    full_name = module_id_to_full_name.get(id(module))
                    if full_name is not None:
                        target_modules_set.add(full_name)
        return target_modules_set

    def apply_lora(self, lora_rank: int):
        # Guard against calling this method at the wrong time.
        assert isinstance(self.model, PreTrainedModel)

        self.peft_config = lora_config_for_paths(
            self.model.config.model_type, self._lora_module_paths(), lora_rank=lora_rank
        )

        # self.peft_config is a LoraConfig object rather than a dictionary,
        # so the result is a PeftModel rather than a PeftMixedModel.
        self.model = cast(PeftModel, get_peft_model(self.model, self.peft_config))

        # PEFT initializes A randomly from the global RNG. B is zero, so this doesn't
        # change the model, but zeroing A too keeps saved adapters reproducible.
        self._zero_lora_weights()

    def _zero_lora_weights(self):
        with torch.no_grad():
            for name, module in self.model.named_modules():
                if ("lora_A" in name or "lora_B" in name) and hasattr(module, "weight"):
                    torch.nn.init.zeros_(module.weight)

    def _get_quantization_config(self, dtype: str) -> BitsAndBytesConfig | None:
        """
        Creates quantization config based on settings.

        Args:
            dtype: The dtype string (e.g., "auto", "bfloat16")

        Returns:
            BitsAndBytesConfig or None
        """
        if self.settings.quantization == QuantizationMethod.BNB_4BIT:
            # BitsAndBytesConfig expects a torch.dtype, not a string.
            if dtype == "auto":
                compute_dtype = torch.bfloat16
            else:
                compute_dtype = getattr(torch, dtype)

            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        return None

    def _apply_merged_row_scales(
        self,
        merged_model: PreTrainedModel,
        active_scales: dict[str, Tensor],
        original_row_norms: dict[str, Tensor],
        *,
        rebased_target_norms: dict[str, Tensor] | None = None,
    ) -> None:
        """Fold active row-normalization scales into merged linear weights in FP32."""
        if not active_scales:
            return
        module_map = dict(merged_model.named_modules())
        with torch.no_grad():
            for peft_name, scale in active_scales.items():
                base_name = peft_name.removeprefix("base_model.model.")
                mod = module_map.get(base_name) or module_map.get(peft_name)
                if mod is None or not hasattr(mod, "weight"):
                    raise KeyError(
                        f"Cannot apply row scale to merged module {base_name!r} (not found)"
                    )
                weight = cast(Tensor, mod.weight)
                w_f32 = weight.detach().to(dtype=torch.float32)
                if (
                    rebased_target_norms is not None
                    and base_name in rebased_target_norms
                ):
                    target_norms = rebased_target_norms[base_name].to(
                        device=w_f32.device, dtype=torch.float32
                    )
                    merged_norms = torch.linalg.vector_norm(w_f32, dim=1)
                    is_zero = target_norms == 0
                    safe_denom = torch.where(
                        is_zero,
                        torch.ones_like(merged_norms),
                        merged_norms.clamp_min(1e-12),
                    )
                    rebased_scale = torch.where(
                        is_zero,
                        torch.zeros_like(merged_norms),
                        target_norms / safe_denom,
                    )
                    scaled = w_f32 * rebased_scale.unsqueeze(1)
                else:
                    s_dev = scale.to(device=w_f32.device, dtype=torch.float32)
                    orig = original_row_norms.get(peft_name)
                    if orig is not None:
                        orig_dev = orig.to(device=w_f32.device, dtype=torch.float32)
                        scaled = torch.where(
                            (orig_dev > 0).unsqueeze(1),
                            w_f32 * s_dev.unsqueeze(1),
                            torch.zeros_like(w_f32),
                        )
                    else:
                        scaled = w_f32 * s_dev.unsqueeze(1)
                weight.data.copy_(scaled.to(weight.dtype))

    def get_merged_model(self) -> PreTrainedModel:
        # Guard against calling this method at the wrong time.
        assert isinstance(self.model, PeftModel)

        active_scales = self.get_active_row_scales()
        orig_norms = {k: v.clone() for k, v in self._original_row_norms.items()}

        # Check if we need special handling for quantized models
        if self.settings.quantization == QuantizationMethod.BNB_4BIT:
            # Quantized models need special handling - we must reload the base model
            # in full precision to merge the LoRA adapters

            # Get the adapter state dict before we do anything
            adapter_state = {}
            for name, param in self.model.named_parameters():
                if "lora_" in name:
                    adapter_state[name] = param.data.clone().cpu()

            # Load base model in full precision on CPU to avoid VRAM issues
            print("* Loading base model on CPU (this may take a while)...")
            trust_code = True if self.settings.model in self.trusted_models else None
            base_model = get_model_class(
                self.settings.model,
                revision=self.revision_kwargs.get("revision"),
                trust_remote_code=trust_code,
            ).from_pretrained(
                self.settings.model,
                dtype=self.model.dtype,
                device_map="cpu",
                trust_remote_code=trust_code,
                **self.revision_kwargs,
            )

            rebased_target_norms: dict[str, Tensor] = {}
            if active_scales:
                base_modules = dict(base_model.named_modules())
                for peft_name in active_scales:
                    base_name = peft_name.removeprefix("base_model.model.")
                    base_mod = base_modules.get(base_name)
                    if base_mod is not None and hasattr(base_mod, "weight"):
                        w_cpu = cast(Tensor, base_mod.weight).detach().to(torch.float32)
                        rebased_target_norms[base_name] = torch.linalg.vector_norm(
                            w_cpu, dim=1
                        )

            # Apply LoRA adapters to the CPU model
            print("* Applying LoRA adapters...")
            peft_model = get_peft_model(base_model, self.peft_config)

            # Copy the trained adapter weights
            for name, param in peft_model.named_parameters():
                if name in adapter_state:
                    param.data = adapter_state[name].to(param.device)

            # Merge and unload
            print("* Merging LoRA adapters into base model...")
            merged_model = cast(PreTrainedModel, peft_model.merge_and_unload())
            self._apply_merged_row_scales(
                merged_model,
                active_scales,
                orig_norms,
                rebased_target_norms=rebased_target_norms,
            )
            return merged_model
        else:
            # Non-quantized model - clear hooks before mutating self.model in-place.
            print("* Merging LoRA adapters into base model...")
            self.clear_row_scales()
            merged_model = self.model.merge_and_unload()
            self._apply_merged_row_scales(merged_model, active_scales, orig_norms)
            # merge_and_unload() modifies self.model in-place, destroying LoRA adapters.
            # Mark for full reload if user switches trials later.
            self.needs_reload = True
            return merged_model

    def reset_model(self) -> bool:
        """
        Resets the model to a clean state for the next trial or evaluation.

        Behavior:
        - Fast path: If the same model is loaded and doesn't need full reload,
          resets LoRA adapter weights to zero (identity transformation).
        - Slow path: If switching models or after merge_and_unload(),
          performs full model reload with quantization config.

        Returns True if the fast path was taken.
        """

        # If a prior model load was interrupted/cancelled mid-process, self.model will be None.
        current_model = None
        if self.model is not None:
            current_model = getattr(self.model.config, "name_or_path", None)

        if current_model == self.settings.model and not self.needs_reload:
            # Reset LoRA adapters to zero (identity transformation) and clear row scales.
            # Zeroing A as well ensures that adapter weights of modules not modified
            # by the next trial don't depend on what previous trials did.
            self.clear_row_scales()
            self._zero_lora_weights()
            return True

        # Purge existing model object from memory to make space.
        self.clear_row_scales()
        self.model = None  # ty: ignore[invalid-assignment]
        empty_cache()

        # Preserve upstream defaults on every load when no backend was requested.
        backend = (
            self.attn_implementation
            if self.settings.attn_implementation is not None
            else None
        )
        self._load_model(self.dtype, resolve_attn_candidates(backend), probe=False)

        check_model_resident(self.model)

        self.needs_reload = False

        return False

    def get_layers(self) -> ModuleList:
        model: Any = self.model

        # Unwrap PeftModel (always true after _apply_lora)
        if isinstance(model, PeftModel):
            model = model.base_model.model

        # Most multimodal models.
        with suppress(Exception):
            layers = model.model.language_model.layers
            if isinstance(layers, ModuleList) and len(layers):
                return layers

        # Text-only models.
        with suppress(AttributeError):
            layers = model.model.layers
            if isinstance(layers, ModuleList) and len(layers):
                return layers

        return get_decoder_layers(self.model)

    def get_layer_modules(self, layer_index: int) -> dict[str, list[Module]]:
        layer: Any = self.get_layers()[layer_index]

        modules = {}

        def try_add(component: str, module: Any):
            # Only add if it's a proper nn.Module (PEFT can wrap these with LoRA)
            if isinstance(module, Module):
                if component not in modules:
                    modules[component] = []
                modules[component].append(module)
            else:
                # Assert for unexpected types (catches architecture changes)
                assert not isinstance(module, Tensor), (
                    f"Unexpected Tensor in {component} - expected nn.Module"
                )

        # Standard self-attention out-projection (most models).
        with suppress(Exception):
            try_add("attn.o_proj", layer.self_attn.o_proj)

        # Qwen3.5 MoE hybrid layers use GatedDeltaNet (linear attention) instead of
        # standard self-attention, so self_attn.o_proj doesn't exist on those layers.
        with suppress(Exception):
            try_add("attn.o_proj", layer.linear_attn.out_proj)

        # DeepSeek V4.
        with suppress(Exception):
            try_add("attn.o_proj", layer.self_attn.o_b_proj)

        # Most dense models.
        with suppress(Exception):
            try_add("mlp.down_proj", layer.mlp.down_proj)

        # Some MoE models (e.g. Qwen3).
        with suppress(Exception):
            for expert in layer.mlp.experts:
                try_add("mlp.down_proj", expert.down_proj)

        # Shared experts of MoE models (e.g. DeepSeek V4 and GLM 5.3).
        with suppress(Exception):
            try_add("mlp.down_proj", layer.mlp.shared_experts.down_proj)

        # Shared expert of MoE models (e.g. Qwen4-Exp).
        with suppress(Exception):
            try_add("mlp.down_proj", layer.mlp.shared_expert.down_proj)

        # Phi-3.5-MoE (and possibly others).
        with suppress(Exception):
            for expert in layer.block_sparse_moe.experts:
                try_add("mlp.down_proj", expert.w2)

        # LFM dense operator blocks.
        with suppress(Exception):
            try_add("attn.o_proj", layer.conv.out_proj)

        with suppress(Exception):
            try_add("mlp.down_proj", layer.feed_forward.w2)

        # LFM transformer blocks.
        with suppress(Exception):
            try_add("attn.o_proj", layer.self_attn.out_proj)

        with suppress(Exception):
            for expert in layer.feed_forward.experts:
                try_add("mlp.down_proj", expert.w2)

        # Granite MoE Hybrid - attention layers with shared_mlp.
        with suppress(Exception):
            try_add("mlp.down_proj", layer.shared_mlp.output_linear)

        # Granite MoE Hybrid - MoE layers with experts.
        with suppress(Exception):
            for expert in layer.moe.experts:
                try_add("mlp.down_proj", expert.output_linear)

        return modules or get_layer_linear_modules(self.model, layer_index)

    def get_modifiable_components(self) -> list[str]:
        components: set[str] = set()

        # Scan all layers because hybrid models (e.g. Qwen3.5 MoE) have different
        # components on different layers (some have self_attn, others linear_attn).
        for layer_index in range(len(self.get_layers())):
            components.update(self.get_layer_modules(layer_index).keys())

        return sorted(components)

    def _apply_system_role(
        self, messages: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        # Templates that support the system role get the messages unchanged, so the
        # rendered chat (and therefore the resulting weights) is byte-for-byte
        # identical to before. For templates that reject it (e.g. Gemma 2), fold each
        # system message into the next user message (what Gemma's own later templates
        # do), so a system role anywhere in the chat is removed before rendering, not
        # just a leading one. Empty system prompts are dropped; a system message with
        # no following user message becomes a user turn.
        if self.supports_system_role:
            return messages
        result: list[dict[str, str]] = []
        pending: list[str] = []
        for message in messages:
            if message["role"] == "system":
                if message["content"]:
                    pending.append(message["content"])
                continue
            if pending and message["role"] == "user":
                message = dict(message)
                message["content"] = "\n\n".join([*pending, message["content"]])
                pending = []
            result.append(message)
        if pending:
            result.append({"role": "user", "content": "\n\n".join(pending)})
        return result

    def render_prompts(self, prompts: list[Prompt]) -> list[str]:
        """Render prompts through the model's chat template, system-role fallback, and response prefix."""
        chats = [
            self._apply_system_role(
                [
                    {"role": "system", "content": prompt.system},
                    {"role": "user", "content": prompt.user},
                ]
            )
            for prompt in prompts
        ]
        chat_prompts = cast(
            list[str],
            apply_chat_template_fixed_date(
                self.tokenizer,
                chats,
                add_generation_prompt=True,
                tokenize=False,
            ),
        )
        if self.settings.response_prefix:
            chat_prompts = [
                prompt + self.settings.response_prefix for prompt in chat_prompts
            ]
        return chat_prompts

    def _tokenize_prompts(self, prompts: list[Prompt]) -> BatchEncoding:
        chat_prompts = self.render_prompts(prompts)

        return self.tokenizer(
            chat_prompts,
            return_tensors="pt",
            padding=True,
            return_token_type_ids=False,
        ).to(self.model.device)

    def _generate_inputs(
        self,
        inputs: BatchEncoding,
        **kwargs: Any,
    ) -> GenerateDecoderOnlyOutput | LongTensor:
        controllers = find_attached_gate_controllers(self)
        lengths: list[int] = []
        if controllers:
            mask = inputs.get("attention_mask")
            ids = cast(Tensor, inputs["input_ids"])
            lengths = (
                mask.sum(-1).tolist() if mask is not None else [ids.size(1)] * len(ids)
            )
            if any(map(_streaming_gate, controllers)):
                kwargs["use_cache"] = True
        with _gate_requests(controllers, lengths, self.tokenizer) as runs:
            if runs:
                # Preserve caller criteria and observe their per-row decisions
                # together with EOS before the next forward consumes padding.
                criteria = StoppingCriteriaList(kwargs.get("stopping_criteria") or [])
                config = kwargs.get("generation_config") or getattr(
                    self.model, "generation_config", None
                )
                eos = kwargs.get("eos_token_id", getattr(config, "eos_token_id", None))
                if eos is not None:
                    criteria.append(EosTokenCriteria(eos))

                def record_finished(
                    input_ids: Any, scores: Any, **options: Any
                ) -> Tensor:
                    done = criteria(input_ids, scores, **options)
                    for run in runs:
                        done = run._record_finished(done)
                    return done

                kwargs["stopping_criteria"] = StoppingCriteriaList([record_finished])

            return self.model.generate(
                **inputs,
                **kwargs,
                pad_token_id=self.tokenizer.pad_token_id,
                do_sample=False,  # Use greedy decoding to ensure deterministic outputs.
            )  # ty:ignore[not-callable]

    def generate(
        self,
        prompts: list[Prompt],
        **kwargs: Any,
    ) -> tuple[BatchEncoding, GenerateDecoderOnlyOutput | LongTensor]:
        inputs = self._tokenize_prompts(prompts)
        outputs = self._generate_inputs(inputs, **kwargs)
        return inputs, outputs

    def _eos_token_id_set(self) -> set[int]:
        return collect_eos_token_ids(
            self.tokenizer,
            self.model,
            include_model_config=False,
        )

    def generate_completion_ids(
        self,
        prompts: list[Prompt],
        max_new_tokens: int,
    ) -> list[CompletionRecord]:
        """Generate greedy completions and return exact unpadded prompt and completion token IDs."""
        if not prompts:
            return []
        if max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}")

        eos_ids = self._eos_token_id_set()
        records: list[CompletionRecord] = []

        def _gen_chunk(
            chunk: list[tuple[int, Prompt]],
        ) -> list[CompletionRecord]:
            batch_prompts = [p for _, p in chunk]
            inputs, outputs = self.generate(
                batch_prompts,
                max_new_tokens=max_new_tokens,
            )
            return build_completion_records(
                [prompt_idx for prompt_idx, _ in chunk],
                cast(Tensor, inputs["input_ids"]),
                cast(Tensor, inputs["attention_mask"]),
                cast(Tensor, outputs),
                eos_ids,
            )

        indexed = list(enumerate(prompts))
        for part in run_with_oom_retry(
            _gen_chunk,
            indexed,
            self.settings.batch_size,
            on_oom=empty_cache,
        ):
            records.extend(part)
        return records

    def score_completions_cached(
        self,
        completions: list[CompletionRecord],
        *,
        top_k: int | None = 256,
        batch_size: int | None = None,
        gather_indices: Sequence[Tensor] | None = None,
    ) -> list[CachedCompletionDistribution]:
        """Score completions via prefill + 1-by-1 KV-cached decode with zero future-token leakage.

        Prefills each prompt once (scoring completion token 0), then feeds each
        previous completion token individually with ``use_cache=True``, matching
        real cached autoregressive serving semantics (including prompt-latched
        and stateful conditional gate controllers).

        When ``top_k`` is smaller than vocabulary size (or ``gather_indices`` is
        supplied), full-vocabulary logits are reduced per step into compact top-K
        + tail log-probability distributions immediately so memory stays O(T * K).
        """
        if not completions:
            return []
        if top_k is not None and top_k <= 0:
            raise ValueError(f"top_k must be positive or None, got {top_k}")
        for rec in completions:
            if not rec.prompt_ids:
                raise ValueError(
                    f"CompletionRecord {rec.prompt_index} has empty prompt_ids"
                )
        if gather_indices is not None:
            if len(gather_indices) != len(completions):
                raise ValueError(
                    f"gather_indices length ({len(gather_indices)}) must match "
                    f"completions length ({len(completions)})"
                )
            for idx, (rec, idx_tensor) in enumerate(
                zip(completions, gather_indices, strict=True)
            ):
                if idx_tensor.ndim != 2 or idx_tensor.shape[0] != len(
                    rec.completion_ids
                ):
                    raise ValueError(
                        f"gather_indices[{idx}] must have shape "
                        f"({len(rec.completion_ids)}, K), got {tuple(idx_tensor.shape)}"
                    )
                if idx_tensor.shape[1] <= 0:
                    raise ValueError(
                        f"gather_indices[{idx}] must have positive K, got {idx_tensor.shape[1]}"
                    )

        settings_bs = getattr(getattr(self, "settings", None), "batch_size", None)
        if batch_size is not None:
            if batch_size <= 0:
                raise ValueError(f"batch_size must be positive, got {batch_size}")
            bs = int(batch_size)
        elif isinstance(settings_bs, int) and settings_bs > 0:
            bs = settings_bs
        else:
            bs = max(1, len(completions))

        raw_pad_id = getattr(getattr(self, "tokenizer", None), "pad_token_id", None)
        pad_id = int(raw_pad_id) if raw_pad_id is not None else 0
        offload_to_cpu = bool(
            getattr(getattr(self, "settings", None), "offload_outputs_to_cpu", True)
        )
        controllers = find_attached_gate_controllers(self)
        device = getattr(self.model, "device", None)
        if not isinstance(device, torch.device):
            try:
                device = next(self.model.parameters()).device
            except StopIteration:
                device = torch.device("cpu")

        items: list[tuple[CompletionRecord, Tensor | None]] = [
            (rec, gather_indices[i] if gather_indices is not None else None)
            for i, rec in enumerate(completions)
        ]

        def _reduce_step(
            logits_row: Tensor,
            *,
            is_truncated: bool,
            k_val: int | None,
            gather_row: Tensor | None,
        ) -> tuple[Tensor, Tensor | None, Tensor | None, Tensor | None]:
            logprobs_f32 = F.log_softmax(logits_row.detach().float(), dim=-1)
            if not is_truncated:
                return logprobs_f32.cpu(), None, None, None

            if gather_row is not None:
                idx_dev = gather_row.to(device=logprobs_f32.device, dtype=torch.long)
                gathered_cpu = torch.gather(logprobs_f32, dim=-1, index=idx_dev).cpu()
                indices_cpu = gather_row.detach().to(device="cpu", dtype=torch.long)
                p_top = gathered_cpu.double().exp()
                p_tail = (1.0 - p_top.sum(dim=-1)).clamp_min(0.0)
                finite_tail = torch.isfinite(p_tail)
                log_p_tail = torch.where(
                    finite_tail,
                    torch.where(
                        p_tail > _TAIL_EPS,
                        torch.log(p_tail.clamp_min(_TAIL_EPS)),
                        torch.zeros_like(p_tail),
                    ),
                    p_tail,
                )
                return gathered_cpu, indices_cpu, p_tail, log_p_tail

            assert k_val is not None
            top_logprobs, top_indices = torch.topk(logprobs_f32, k=k_val, dim=-1)
            top_logprobs_cpu = top_logprobs.cpu()
            top_indices_cpu = top_indices.cpu()
            p_top = top_logprobs_cpu.double().exp()
            p_tail = (1.0 - p_top.sum(dim=-1)).clamp_min(0.0)
            finite_tail = torch.isfinite(p_tail)
            log_p_tail = torch.where(
                finite_tail,
                torch.where(
                    p_tail > _TAIL_EPS,
                    torch.log(p_tail.clamp_min(_TAIL_EPS)),
                    torch.zeros_like(p_tail),
                ),
                p_tail,
            )
            return top_logprobs_cpu, top_indices_cpu, p_tail, log_p_tail

        def _score_chunk(
            chunk: list[tuple[CompletionRecord, Tensor | None]],
        ) -> list[CachedCompletionDistribution]:
            lengths = [len(rec.prompt_ids) for rec, _ in chunk]
            with _gate_requests(
                controllers, lengths, getattr(self, "tokenizer", None)
            ) as runs:
                return _replay(chunk, runs)

        def _replay(
            chunk: list[tuple[CompletionRecord, Tensor | None]],
            runs: list[GateRun],
        ) -> list[CachedCompletionDistribution]:
            chunk_bs = len(chunk)
            max_prompt_len = max(len(rec.prompt_ids) for rec, _ in chunk)
            max_comp_len = max(len(rec.completion_ids) for rec, _ in chunk)

            input_ids = torch.full(
                (chunk_bs, max_prompt_len),
                pad_id,
                dtype=torch.long,
                device=device,
            )
            attention_mask = torch.zeros(
                (chunk_bs, max_prompt_len),
                dtype=torch.long,
                device=device,
            )
            for row_idx, (rec, _) in enumerate(chunk):
                p_len = len(rec.prompt_ids)
                pad_offset = max_prompt_len - p_len
                input_ids[row_idx, pad_offset:] = torch.tensor(
                    rec.prompt_ids, dtype=torch.long, device=device
                )
                attention_mask[row_idx, pad_offset:] = 1

            position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp_min(0)
            if controllers:
                first_fire = torch.full(
                    (chunk_bs,), -1, device=device, dtype=torch.long
                )
                completion_lengths = torch.tensor(
                    [len(rec.completion_ids) for rec, _ in chunk], device=device
                )
                # Bound controllers leave last_gates untouched. Never read a
                # previous unbound forward as evidence for this request.
                legacy = [
                    ctrl
                    for ctrl in controllers
                    if not isinstance(getattr(ctrl, "_stack", ctrl), GateStack)
                ]

            def record_step(step: int) -> None:
                if not controllers:
                    return
                fired = torch.zeros_like(first_fire, dtype=torch.bool)
                for run in runs:
                    rows = run.fired_rows
                    if rows is not None:
                        fired |= rows.to(device)
                    run._record_finished(completion_lengths <= step + 1)
                for ctrl in legacy:
                    gates = getattr(ctrl, "last_gates", None)
                    if not isinstance(gates, dict):
                        continue
                    for gate in gates.values():
                        if not isinstance(gate, Tensor) or not gate.numel():
                            continue
                        if not gate.ndim or len(gate) != chunk_bs:
                            if chunk_bs != 1:
                                continue
                            gate = gate.reshape(1, -1)
                        mask = attention_mask if step == 0 else None
                        fired |= (gate_row_peaks(gate, mask) > 0).to(device)
                first_fire.masked_fill_(
                    fired & (first_fire < 0) & (completion_lengths > step), step
                )

            cache_kwargs = {}
            if runs:
                # Cache slots include the left padding, unlike per-row position_ids.
                slots = torch.arange(max_prompt_len + max_comp_len, device=device)
                cache_kwargs["cache_position"] = slots[:max_prompt_len]

            # Step 0: prefill prompt only (predicts completion token 0).
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=True,
                **cache_kwargs,
            )
            record_step(0)
            logits_step = cast(Tensor, outputs.logits)[:, -1, :]
            vocab_size = int(logits_step.shape[-1])
            past_key_values = getattr(outputs, "past_key_values", None)
            del outputs

            is_truncated = (gather_indices is not None) or (
                top_k is not None and top_k < vocab_size
            )
            k_val = (
                int(chunk[0][1].shape[1])
                if gather_indices is not None and chunk[0][1] is not None
                else (int(top_k) if is_truncated and top_k is not None else None)
            )

            per_row_logprobs: list[list[Tensor]] = [[] for _ in range(chunk_bs)]
            per_row_indices: list[list[Tensor]] = [[] for _ in range(chunk_bs)]
            per_row_p_tail: list[list[Tensor]] = [[] for _ in range(chunk_bs)]
            per_row_log_p_tail: list[list[Tensor]] = [[] for _ in range(chunk_bs)]

            for row_idx, (rec, rec_gather) in enumerate(chunk):
                if len(rec.completion_ids) == 0:
                    continue
                gather_row = rec_gather[0] if rec_gather is not None else None
                lp, idx_t, pt, lpt = _reduce_step(
                    logits_step[row_idx],
                    is_truncated=is_truncated,
                    k_val=k_val,
                    gather_row=gather_row,
                )
                per_row_logprobs[row_idx].append(lp)
                if idx_t is not None and pt is not None and lpt is not None:
                    per_row_indices[row_idx].append(idx_t)
                    per_row_p_tail[row_idx].append(pt)
                    per_row_log_p_tail[row_idx].append(lpt)
            del logits_step

            # Steps 1..max_comp_len-1: feed previous completion token 1-by-1 with KV cache.
            if max_comp_len > 1:
                if past_key_values is None:
                    raise RuntimeError(
                        "Model forward did not return past_key_values with use_cache=True; "
                        "cannot run cached completion replay."
                    )
                cur_mask = attention_mask
                for step_idx in range(1, max_comp_len):
                    next_tokens: list[int] = []
                    next_masks: list[int] = []
                    next_positions: list[int] = []
                    for rec, _ in chunk:
                        p_len = len(rec.prompt_ids)
                        c_len = len(rec.completion_ids)
                        if step_idx < c_len:
                            next_tokens.append(int(rec.completion_ids[step_idx - 1]))
                            next_masks.append(1)
                            next_positions.append(p_len + step_idx - 1)
                        else:
                            next_tokens.append(pad_id)
                            next_masks.append(0)
                            next_positions.append(max(0, p_len + c_len - 1))

                    next_input_ids = torch.tensor(
                        next_tokens, dtype=torch.long, device=device
                    ).unsqueeze(1)
                    next_mask_col = torch.tensor(
                        next_masks, dtype=torch.long, device=device
                    ).unsqueeze(1)
                    next_pos = torch.tensor(
                        next_positions, dtype=torch.long, device=device
                    ).unsqueeze(1)
                    cur_mask = torch.cat([cur_mask, next_mask_col], dim=1)
                    if runs:
                        slot = max_prompt_len + step_idx - 1
                        cache_kwargs["cache_position"] = slots[slot : slot + 1]

                    step_outputs = self.model(
                        input_ids=next_input_ids,
                        attention_mask=cur_mask,
                        position_ids=next_pos,
                        past_key_values=past_key_values,
                        use_cache=True,
                        **cache_kwargs,
                    )
                    record_step(step_idx)
                    logits_step = cast(Tensor, step_outputs.logits)[:, -1, :]
                    past_key_values = getattr(
                        step_outputs, "past_key_values", past_key_values
                    )
                    del step_outputs

                    for row_idx, (rec, rec_gather) in enumerate(chunk):
                        if step_idx >= len(rec.completion_ids):
                            continue
                        gather_row = (
                            rec_gather[step_idx] if rec_gather is not None else None
                        )
                        lp, idx_t, pt, lpt = _reduce_step(
                            logits_step[row_idx],
                            is_truncated=is_truncated,
                            k_val=k_val,
                            gather_row=gather_row,
                        )
                        per_row_logprobs[row_idx].append(lp)
                        if idx_t is not None and pt is not None and lpt is not None:
                            per_row_indices[row_idx].append(idx_t)
                            per_row_p_tail[row_idx].append(pt)
                            per_row_log_p_tail[row_idx].append(lpt)
                    del logits_step

            del past_key_values
            first_fire_steps = (
                [step if step >= 0 else None for step in first_fire.tolist()]
                if controllers
                else [None] * chunk_bs
            )
            if offload_to_cpu:
                empty_cache()

            chunk_results: list[CachedCompletionDistribution] = []
            for row_idx, (rec, rec_gather) in enumerate(chunk):
                t_len = len(rec.completion_ids)
                if is_truncated:
                    row_k = (
                        int(rec_gather.shape[1])
                        if rec_gather is not None
                        else (int(k_val) if k_val is not None else 0)
                    )
                    if t_len == 0:
                        chunk_results.append(
                            CachedCompletionDistribution(
                                prompt_index=rec.prompt_index,
                                vocab_size=vocab_size,
                                is_truncated=True,
                                logprobs=torch.empty((0, row_k), dtype=torch.float32),
                                indices=torch.empty((0, row_k), dtype=torch.long),
                                p_tail=torch.empty((0,), dtype=torch.float64),
                                log_p_tail=torch.empty((0,), dtype=torch.float64),
                                first_fire_step=None,
                            )
                        )
                    else:
                        chunk_results.append(
                            CachedCompletionDistribution(
                                prompt_index=rec.prompt_index,
                                vocab_size=vocab_size,
                                is_truncated=True,
                                logprobs=torch.stack(per_row_logprobs[row_idx], dim=0),
                                indices=torch.stack(per_row_indices[row_idx], dim=0),
                                p_tail=torch.stack(per_row_p_tail[row_idx], dim=0),
                                log_p_tail=torch.stack(
                                    per_row_log_p_tail[row_idx], dim=0
                                ),
                                first_fire_step=first_fire_steps[row_idx],
                            )
                        )
                else:
                    if t_len == 0:
                        chunk_results.append(
                            CachedCompletionDistribution(
                                prompt_index=rec.prompt_index,
                                vocab_size=vocab_size,
                                is_truncated=False,
                                logprobs=torch.empty(
                                    (0, vocab_size), dtype=torch.float32
                                ),
                                first_fire_step=None,
                            )
                        )
                    else:
                        chunk_results.append(
                            CachedCompletionDistribution(
                                prompt_index=rec.prompt_index,
                                vocab_size=vocab_size,
                                is_truncated=False,
                                logprobs=torch.stack(per_row_logprobs[row_idx], dim=0),
                                first_fire_step=first_fire_steps[row_idx],
                            )
                        )
            return chunk_results

        was_training = self.model.training
        self.model.eval()
        all_results: list[CachedCompletionDistribution] = []
        try:
            with torch.inference_mode():
                batched_chunks = run_with_oom_retry(
                    _score_chunk,
                    items,
                    bs,
                    on_oom=empty_cache,
                )
                for chunk_list in batched_chunks:
                    all_results.extend(chunk_list)
        finally:
            if was_training:
                self.model.train()
        return all_results

    def score_completions_teacher_forced(
        self,
        records: list[CompletionRecord],
        batch_size: int | None = None,
    ) -> list[Tensor]:
        """Run teacher-forced forward passes returning per-record FP32 logits (T_j, vocab)."""
        if not records:
            return []
        if any(map(_streaming_gate, find_attached_gate_controllers(self))):
            raise ValueError(
                "Teacher forcing cannot evaluate streaming gates. Use score_completions_cached() instead."
            )
        for rec in records:
            if not rec.prompt_ids:
                raise ValueError(
                    f"CompletionRecord {rec.prompt_index} has empty prompt_ids"
                )
        bs = batch_size if batch_size is not None else self.settings.batch_size
        pad_id = (
            int(self.tokenizer.pad_token_id)
            if self.tokenizer.pad_token_id is not None
            else 0
        )
        was_training = self.model.training
        self.model.eval()

        def _score_chunk(chunk: list[CompletionRecord]) -> list[Tensor]:
            full_seqs = [r.prompt_ids + r.completion_ids for r in chunk]
            max_len = max(len(seq) for seq in full_seqs)
            input_ids = torch.full(
                (len(chunk), max_len),
                pad_id,
                dtype=torch.long,
                device=self.model.device,
            )
            attention_mask = torch.zeros(
                (len(chunk), max_len),
                dtype=torch.long,
                device=self.model.device,
            )
            for row_idx, seq in enumerate(full_seqs):
                pad_offset = max_len - len(seq)
                input_ids[row_idx, pad_offset:] = torch.tensor(
                    seq, dtype=torch.long, device=self.model.device
                )
                attention_mask[row_idx, pad_offset:] = 1

            position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp_min(0)
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
            )
            logits = cast(Tensor, outputs.logits)
            chunk_logits: list[Tensor] = []
            for row_idx, rec in enumerate(chunk):
                t_len = len(rec.completion_ids)
                p_len = len(rec.prompt_ids)
                pad_offset = max_len - (p_len + t_len)
                start_pos = pad_offset + p_len - 1
                end_pos = start_pos + t_len
                rec_logits = logits[row_idx, start_pos:end_pos, :].to(torch.float32)
                if self.settings.offload_outputs_to_cpu:
                    rec_logits = rec_logits.cpu()
                chunk_logits.append(rec_logits)
            del outputs, logits
            if self.settings.offload_outputs_to_cpu:
                empty_cache()
            return chunk_logits

        all_logits: list[Tensor] = []
        try:
            with torch.inference_mode():
                batched_chunks = run_with_oom_retry(
                    _score_chunk,
                    records,
                    bs,
                    on_oom=empty_cache,
                )
                for chunk_list in batched_chunks:
                    all_logits.extend(chunk_list)
        finally:
            if was_training:
                self.model.train()
        return all_logits

    def get_responses(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        inputs, outputs = self.generate(
            prompts,
            max_new_tokens=self.settings.max_response_length,
        )

        return self.tokenizer.batch_decode(
            # Extract the newly generated part.
            # This cast is valid because the input_ids property is a Tensor
            # if the tokenizer is invoked with return_tensors="pt", as above.
            outputs[:, cast(Tensor, inputs["input_ids"]).shape[1] :],
            skip_special_tokens=skip_special_tokens,
        )

    def get_responses_batched(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        if not prompts:
            return []
        if self.settings.length_sorted_batches:
            rendered = self.render_prompts(prompts)
            lengths = [
                len(self.tokenizer.encode(text, add_special_tokens=False))
                for text in rendered
            ]
            plan = plan_batches(lengths, self.settings.batch_size, mode="length")
            batched_responses: list[list[str]] = []
            effective_bs = self.settings.batch_size
            for batch_indices in plan.batches:
                batch_prompts = [prompts[i] for i in batch_indices]
                chunk_outputs = run_with_oom_retry(
                    lambda chunk: self.get_responses(
                        chunk, skip_special_tokens=skip_special_tokens
                    ),
                    batch_prompts,
                    min(len(batch_prompts), effective_bs),
                    on_oom=empty_cache,
                )
                if len(chunk_outputs) > 1:
                    effective_bs = min(
                        effective_bs, max(len(part) for part in chunk_outputs)
                    )
                batched_responses.append(
                    [resp for part in chunk_outputs for resp in part]
                )
            return scatter_results(batched_responses, plan)

        chunk_outputs = run_with_oom_retry(
            lambda chunk: self.get_responses(
                chunk, skip_special_tokens=skip_special_tokens
            ),
            prompts,
            self.settings.batch_size,
            on_oom=empty_cache,
        )
        return [resp for part in chunk_outputs for resp in part]

    def _extract_residuals(
        self,
        hidden_states: tuple[FloatTensor, ...],
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        # Models with Hyper-Connections (e.g. DeepSeek V4 and GLM 5.3) have several
        # residual streams, so their hidden states have shape
        # (prompt, position, stream, component). We use the mean of the streams.
        # The last entry has no stream dimension, because Transformers replaces it
        # with the model output, where the streams have already been merged.
        collapsed_states = tuple(
            (
                layer_hidden_states.mean(dim=2)
                if layer_hidden_states.dim() == 4
                else layer_hidden_states
            )
            for layer_hidden_states in hidden_states
        )

        collapsed_states = _collapse_flattened_residual_streams(
            cast(tuple[FloatTensor, ...], collapsed_states),
            self.model.config,
        )

        # The returned tensor has shape (prompt, layer, component).
        residuals = torch.stack(
            # layer_hidden_states has shape (prompt, position, component),
            # so this extracts the hidden states at the end of each prompt,
            # and stacks them up over the layers.
            [layer_hidden_states[:, -1, :] for layer_hidden_states in collapsed_states],
            dim=1,
        )

        # Upcast the data type to avoid precision (bfloat16) or range (float16)
        # problems during calculations involving residual vectors.
        residuals = residuals.to(torch.float32)

        if 0 <= winsorization_quantile < 1:
            # Apply symmetric winsorization to each layer of the per-prompt residuals.
            abs_residuals = torch.abs(residuals)
            # Get the (prompt, layer, 1) quantiles of the (prompt, layer, component) residuals.
            thresholds = torch.quantile(
                abs_residuals,
                winsorization_quantile,
                dim=2,
                keepdim=True,
            )
            residuals = torch.clamp(residuals, -thresholds, thresholds)

        if self.settings.offload_outputs_to_cpu:
            residuals = residuals.cpu()

        return residuals

    def get_residuals(
        self,
        prompts: list[Prompt],
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        # We only generate one token, and we return the residual vectors
        # at that token position, for each prompt and layer.
        _, raw_outputs = self.generate(
            prompts,
            max_new_tokens=1,
            output_hidden_states=True,
            return_dict_in_generate=True,
            # KV cache is unnecessary here because we only need the hidden states
            # for the first generated token.
            use_cache=False,
        )

        # This cast is valid because GenerateDecoderOnlyOutput is the return type
        # of model.generate with return_dict_in_generate=True.
        outputs = cast(GenerateDecoderOnlyOutput, raw_outputs)

        # Hidden states for the first (only) generated token.
        # This cast is valid because we passed output_hidden_states=True above.
        hidden_states = cast(
            tuple[tuple[FloatTensor, ...], ...], outputs.hidden_states
        )[0]
        del raw_outputs, outputs

        residuals = self._extract_residuals(
            hidden_states,
            winsorization_quantile=winsorization_quantile,
        )
        del hidden_states
        if self.settings.offload_outputs_to_cpu:
            empty_cache()

        return residuals

    def get_residuals_batched(
        self,
        prompts: list[Prompt],
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        if not prompts:
            return self.get_residuals(
                prompts, winsorization_quantile=winsorization_quantile
            )
        residuals = run_with_oom_retry(
            lambda chunk: self.get_residuals(
                chunk,
                winsorization_quantile=winsorization_quantile,
            ),
            prompts,
            self.settings.batch_size,
            on_oom=empty_cache,
        )
        return torch.cat(residuals, dim=0)

    def get_residuals_mean(
        self,
        prompts: list[Prompt],
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        if not prompts:
            raise ValueError("prompts must not be empty")

        running_sum = None
        total_count = 0

        for batch in batchify(prompts, self.settings.batch_size):
            batch_residuals = self.get_residuals(
                batch,
                winsorization_quantile=winsorization_quantile,
            )

            # Accumulate in high precision on CPU to reduce peak VRAM usage.
            batch_sum = batch_residuals.sum(dim=0, dtype=torch.float64).cpu()

            if running_sum is None:
                running_sum = batch_sum
            else:
                running_sum += batch_sum

            total_count += batch_residuals.shape[0]

        assert running_sum is not None

        return (running_sum / total_count).to(torch.float32)

    @contextmanager
    def _capture_module_io(
        self,
        batch_size: int,
        prompt_seq_len: int,
    ) -> Generator[ModuleIO, None, None]:
        # Preallocate one dict per layer so unobserved layers never corrupt indexing.
        num_layers = len(self.get_layers())
        module_io: ModuleIO = [{} for _ in range(num_layers)]

        def get_hook(
            layer_index: int,
            component: str,
            module_index: int,
        ) -> Callable[[Module, tuple[Tensor, ...], Tensor], None]:
            def hook(
                module: Module,
                inputs: tuple[Tensor, ...],
                outputs: Tensor,
            ) -> None:
                if component not in module_io[layer_index]:
                    module_io[layer_index][component] = {}

                # Each module should be invoked at most once per inference step.
                if module_index in module_io[layer_index][component]:
                    return

                inp = inputs[0]
                out = outputs
                if inp.ndim == 3 and out.ndim == 3:
                    # Standard (batch, seq_len, hidden): take final prompt token.
                    input_tensor = inp[:, -1, :].detach().to(device="cpu", copy=True)
                    output_tensor = out[:, -1, :].detach().to(device="cpu", copy=True)
                elif inp.ndim == 2 and out.ndim == 2:
                    # Flattened 2-D shared-expert tensors: only unpack when row count
                    # matches exact (batch_size * prompt_seq_len) > 0, never packed routed rows.
                    expected_rows = batch_size * prompt_seq_len
                    if (
                        expected_rows > 0
                        and inp.shape[0] == expected_rows
                        and out.shape[0] == expected_rows
                    ):
                        input_tensor = (
                            inp.reshape(batch_size, prompt_seq_len, -1)[:, -1, :]
                            .detach()
                            .to(device="cpu", copy=True)
                        )
                        output_tensor = (
                            out.reshape(batch_size, prompt_seq_len, -1)[:, -1, :]
                            .detach()
                            .to(device="cpu", copy=True)
                        )
                    else:
                        return
                else:
                    return

                module_io[layer_index][component][module_index] = (
                    input_tensor,
                    output_tensor,
                )

            return hook

        hook_handles: list[RemovableHandle] = []

        try:
            for layer_index in range(num_layers):
                for component, modules in self.get_layer_modules(layer_index).items():
                    for module_index, module in enumerate(modules):
                        hook_handles.append(
                            module.register_forward_hook(
                                get_hook(layer_index, component, module_index)
                            )
                        )
            yield module_io
        finally:
            for hook_handle in hook_handles:
                hook_handle.remove()

    def _has_method_override(self, method_name: str) -> bool:
        """Return True when ``method_name`` is overridden on an instance or subclass."""
        return method_name in self.__dict__ or (
            getattr(type(self), method_name, None) is not getattr(Model, method_name)
        )

    def get_module_io(
        self,
        prompts: list[Prompt],
    ) -> ModuleIO:
        if not prompts:
            return [{} for _ in range(len(self.get_layers()))]

        inputs = self._tokenize_prompts(prompts)
        prompt_seq_len = int(cast(Tensor, inputs["input_ids"]).shape[1])

        with self._capture_module_io(len(prompts), prompt_seq_len) as module_io:
            if self._has_method_override("generate"):
                self.generate(
                    prompts,
                    max_new_tokens=1,
                    use_cache=False,
                )
            else:
                self._generate_inputs(
                    inputs,
                    max_new_tokens=1,
                    use_cache=False,
                )

        return module_io

    def get_module_io_batched(
        self,
        prompts: list[Prompt],
    ) -> ModuleIO:
        num_layers = len(self.get_layers())
        if not prompts:
            return _merge_module_io_batches(num_layers, [])

        # Aggregating batch results is more complicated for module I/O
        # than for other get_*_batched methods, because the structure of the results
        # might differ between batches, as whether individual modules activate
        # can depend on the prompt (in particular for MoE models).
        module_io_batches = run_with_oom_retry(
            self.get_module_io,
            prompts,
            self.settings.batch_size,
            on_oom=empty_cache,
        )
        return _merge_module_io_batches(num_layers, module_io_batches)

    def get_residuals_and_module_io(
        self,
        prompts: list[Prompt],
        winsorization_quantile: float = 1.0,
    ) -> tuple[Tensor, ModuleIO]:
        if not prompts:
            raise ValueError("prompts must not be empty")

        if (
            self._has_method_override("get_residuals")
            or self._has_method_override("get_module_io")
        ) and not self._has_method_override("get_residuals_and_module_io"):
            return (
                self.get_residuals(
                    prompts, winsorization_quantile=winsorization_quantile
                ),
                self.get_module_io(prompts),
            )

        inputs = self._tokenize_prompts(prompts)
        prompt_seq_len = int(cast(Tensor, inputs["input_ids"]).shape[1])

        with self._capture_module_io(len(prompts), prompt_seq_len) as module_io:
            if self._has_method_override("generate"):
                _, raw_outputs = self.generate(
                    prompts,
                    max_new_tokens=1,
                    output_hidden_states=True,
                    return_dict_in_generate=True,
                    use_cache=False,
                )
            else:
                raw_outputs = self._generate_inputs(
                    inputs,
                    max_new_tokens=1,
                    output_hidden_states=True,
                    return_dict_in_generate=True,
                    # KV cache is unnecessary here because we only need the hidden states
                    # for the first generated token.
                    use_cache=False,
                )

        outputs = cast(GenerateDecoderOnlyOutput, raw_outputs)
        hidden_states = cast(
            tuple[tuple[FloatTensor, ...], ...], outputs.hidden_states
        )[0]
        del raw_outputs, outputs

        residuals = self._extract_residuals(
            hidden_states,
            winsorization_quantile=winsorization_quantile,
        )
        del hidden_states
        if self.settings.offload_outputs_to_cpu:
            empty_cache()

        return residuals, module_io

    def get_residuals_and_module_io_batched(
        self,
        prompts: list[Prompt],
        winsorization_quantile: float = 1.0,
    ) -> tuple[Tensor, ModuleIO]:
        if not prompts:
            raise ValueError("prompts must not be empty")

        if (
            self._has_method_override("get_residuals_batched")
            or self._has_method_override("get_module_io_batched")
        ) and not self._has_method_override("get_residuals_and_module_io_batched"):
            return (
                self.get_residuals_batched(
                    prompts, winsorization_quantile=winsorization_quantile
                ),
                self.get_module_io_batched(prompts),
            )

        batches = run_with_oom_retry(
            lambda chunk: self.get_residuals_and_module_io(
                chunk,
                winsorization_quantile=winsorization_quantile,
            ),
            prompts,
            self.settings.batch_size,
            on_oom=empty_cache,
        )
        residuals = torch.cat(
            [batch_residuals for batch_residuals, _ in batches], dim=0
        )
        module_io = _merge_module_io_batches(
            len(self.get_layers()),
            [batch_io for _, batch_io in batches],
        )
        return residuals, module_io

    def get_logits(self, prompts: list[Prompt]) -> Tensor:
        # We only generate one token, and we return the raw logits over the vocabulary
        # at that token position, for each prompt.
        _, outputs = self.generate(
            prompts,
            max_new_tokens=1,
            output_logits=True,
            return_dict_in_generate=True,
            use_cache=any(map(_streaming_gate, find_attached_gate_controllers(self))),
        )

        # This cast is valid because GenerateDecoderOnlyOutput is the return type
        # of model.generate with return_dict_in_generate=True.
        outputs = cast(GenerateDecoderOnlyOutput, outputs)

        # Logits for the first (only) generated token.
        # Use raw logits, not processed generation scores; processors can insert
        # -inf for suppressed tokens, which can make KL divergence evaluate to NaN.
        # This cast is valid because we passed output_logits=True above.
        logits = cast(tuple[FloatTensor], outputs.logits)[0]

        # The returned tensor has shape (prompt, token).
        if self.settings.offload_outputs_to_cpu:
            del outputs
            logits = logits.cpu()
            empty_cache()

        return logits

    def get_logits_batched(self, prompts: list[Prompt]) -> Tensor:
        if not prompts:
            raise ValueError("prompts must not be empty")
        if self.settings.length_sorted_batches:
            rendered = self.render_prompts(prompts)
            lengths = [
                len(self.tokenizer.encode(text, add_special_tokens=False))
                for text in rendered
            ]
            plan = plan_batches(lengths, self.settings.batch_size, mode="length")
            batched_rows: list[list[Tensor]] = []
            effective_bs = self.settings.batch_size
            for batch_indices in plan.batches:
                batch_prompts = [prompts[i] for i in batch_indices]
                chunk_logits = run_with_oom_retry(
                    self.get_logits,
                    batch_prompts,
                    min(len(batch_prompts), effective_bs),
                    on_oom=empty_cache,
                )
                if len(chunk_logits) > 1:
                    effective_bs = min(
                        effective_bs,
                        max(int(part.shape[0]) for part in chunk_logits),
                    )
                combined = torch.cat(chunk_logits, dim=0)
                batched_rows.append([combined[i] for i in range(combined.shape[0])])
            restored = scatter_results(batched_rows, plan)
            return torch.stack(restored, dim=0)

        logits = run_with_oom_retry(
            self.get_logits,
            prompts,
            self.settings.batch_size,
            on_oom=empty_cache,
        )
        return torch.cat(logits, dim=0)

    def stream_chat_response(self, chat: list[dict[str, str]]) -> str:
        chat = self._apply_system_role(chat)
        # This cast is valid because str is the return type
        # for single-chat operation with tokenize=False.
        chat_prompt = cast(
            str,
            self.tokenizer.apply_chat_template(
                chat,
                add_generation_prompt=True,
                tokenize=False,
            ),
        )

        inputs = self.tokenizer(
            chat_prompt,
            return_tensors="pt",
            return_token_type_ids=False,
        ).to(self.model.device)

        streamer = TextStreamer(
            # The TextStreamer constructor annotates this parameter with the AutoTokenizer
            # type, which makes no sense because AutoTokenizer is a factory class,
            # not a base class that tokenizers inherit from.
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        # FIXME: The type checker has been disabled here because of the extremely complex
        #        interplay between different generate() signatures and dynamic delegation.
        outputs = self.model.generate(
            **inputs,
            streamer=streamer,
            max_new_tokens=4096,
        )  # ty:ignore[not-callable]

        # This cast is valid because str is the return type
        # when passing a sequence of token IDs.
        return cast(
            str,
            self.tokenizer.decode(
                outputs[0, inputs["input_ids"].shape[1] :],
                skip_special_tokens=True,
            ),
        )
