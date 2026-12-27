# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Offline attention dispatch, decoder discovery and CPU LoRA integration."""

import unittest
from contextlib import ExitStack
from typing import Any
from unittest.mock import patch

import torch
from peft import PeftModel
from pydantic import ValidationError
from torch import nn
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForMultimodalLM,
    Mistral4Config,
    Mistral4ForCausalLM,
    PreTrainedConfig,
    PreTrainedModel,
)

from heathen.arch import (
    build_peft_lora_config,
    discover_architecture,
    get_decoder_layers,
    get_layer_linear_modules,
)
from heathen.attention import (
    detect_available_attention_backends,
    detect_gpu_sm_capability,
    resolve_attn_candidates,
    validate_attn_implementation,
)
from heathen.config import InitOnlySettings
from heathen.model import Model, get_model_class

_FLASH = ["flash_attention_4", "flash_attention_3", "flash_attention_2"]
_DEFAULTS = ["sdpa", "eager"]
_KERNEL = "kernels-community/vllm-flash-attn3"


class AttentionTests(unittest.TestCase):
    def test_valid_settings(self) -> None:
        for value in (
            None,
            "auto",
            *_DEFAULTS,
            *_FLASH,
            "flex_attention",
            "paged|flash_attention_3",
            "paged|sdpa",
            "paged|eager",
            "kernels-community/flash-attn3",
            _KERNEL,
            "org/repo.v1:custom_attention",
        ):
            with self.subTest(value=value):
                self.assertEqual(validate_attn_implementation(value), value)
                settings = InitOnlySettings(model="offline", attn_implementation=value)
                self.assertEqual(settings.attn_implementation, value)

    def test_invalid_settings(self) -> None:
        for value in (
            "",
            " ",
            "auto\n",
            " sdpa",
            "flash_attention_5",
            "other",
            "paged|",
            "paged|auto",
            "paged|broken",
            "paged|paged|eager",
            "org/",
            "/repo",
            "../repo",
            "org/a..b",
            "org/-repo",
            "org/repo.git",
            "org/repo/sub",
            "org/repo@rev",
            "org/repo:",
            "org/repo:bad attr",
            "org/repo;ls",
            "org/repo:$(cmd)",
            "org/repo:one:two",
        ):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "attn_implementation"):
                    validate_attn_implementation(value)
                with self.assertRaises(ValidationError):
                    InitOnlySettings(model="offline", attn_implementation=value)

    def test_explicit_and_unset_never_probe(self) -> None:
        with patch("heathen.attention.detect_gpu_sm_capability") as detect:
            for value in (None, *_DEFAULTS):
                self.assertEqual(resolve_attn_candidates(value), [value])
            for value in (
                *_FLASH,
                "flex_attention",
                "paged|flash_attention_3",
                _KERNEL,
            ):
                self.assertEqual(resolve_attn_candidates(value), [value, *_DEFAULTS])
                self.assertEqual(
                    resolve_attn_candidates(value, allow_fallback=False), [value]
                )
            detect.assert_not_called()

    def test_auto_capability_order(self) -> None:
        with patch(
            "importlib.util.find_spec",
            side_effect=lambda name: name if name == "kernels" else None,
        ):
            for sm, supported in (
                ((7, 5), []),
                ((8, 6), _FLASH[2:]),
                ((9, 0), _FLASH[1:]),
                ((10, 0), _FLASH),
            ):
                with self.subTest(sm=sm):
                    expected = [*supported, *_DEFAULTS]
                    self.assertEqual(
                        resolve_attn_candidates("auto", sm_capability=sm), expected
                    )
                    self.assertEqual(
                        resolve_attn_candidates(
                            "auto",
                            sm_capability=sm,
                            available_backends=set(
                                _FLASH + _DEFAULTS + ["flex_attention"]
                            ),
                        ),
                        expected,
                    )

    def test_non_cuda_and_failed_driver_queries(self) -> None:
        for device in ("cpu", "mps", "rocm", "xpu"):
            with (
                self.subTest(device=device),
                patch.object(torch.version, "hip", "6.0" if device == "rocm" else None),
                patch.object(torch.cuda, "is_available", return_value=device == "rocm"),
                patch.object(
                    torch.backends.mps, "is_available", return_value=device == "mps"
                ),
                patch.object(torch.cuda, "get_device_capability") as capability,
            ):
                self.assertIsNone(detect_gpu_sm_capability())
                self.assertEqual(resolve_attn_candidates("auto"), _DEFAULTS)
                capability.assert_not_called()
        with (
            patch.object(torch.version, "hip", None),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(
                torch.cuda,
                "get_device_capability",
                side_effect=[(8, 6), RuntimeError("no driver")],
            ),
        ):
            self.assertEqual(detect_gpu_sm_capability(), (8, 6))
            self.assertIsNone(detect_gpu_sm_capability())

    def test_registry_and_optional_packages(self) -> None:
        for packages, expected in (
            (set(), []),
            ({"flash_attn"}, _FLASH[2:]),
            ({"flash_attn_interface"}, [_FLASH[1]]),
            ({"flash_attn_4", "flash_attn_3"}, _FLASH[:2]),
            ({"kernels"}, _FLASH),
        ):
            with (
                self.subTest(packages=packages),
                patch(
                    "transformers.utils.import_utils.PACKAGE_DISTRIBUTION_MAPPING",
                    {},
                    create=True,
                ),
                patch(
                    "importlib.util.find_spec",
                    side_effect=lambda name: name if name in packages else None,
                ) as find_spec,
            ):
                self.assertEqual(
                    detect_available_attention_backends(sm_capability=(10, 0)),
                    [*expected, *_DEFAULTS],
                )
                self.assertTrue(
                    all("." not in call.args[0] for call in find_spec.call_args_list)
                )
        with (
            patch(
                "transformers.modeling_utils.ALL_ATTENTION_FUNCTIONS",
                {"sdpa": object(), "flash_attention_2": object()},
            ),
            patch("importlib.util.find_spec", return_value=object()),
        ):
            self.assertEqual(
                detect_available_attention_backends(sm_capability=(10, 0)),
                [_FLASH[2], *_DEFAULTS],
            )
        with patch("importlib.util.find_spec", side_effect=ValueError("broken spec")):
            self.assertEqual(
                detect_available_attention_backends(sm_capability=(10, 0)), _DEFAULTS
            )

    def test_flash_four_shared_package_is_not_flash_two(self) -> None:
        with (
            patch(
                "transformers.utils.import_utils.PACKAGE_DISTRIBUTION_MAPPING",
                {"flash_attn": ["flash-attn-4"]},
                create=True,
            ),
            patch(
                "importlib.util.find_spec",
                side_effect=lambda name: name if name == "flash_attn" else None,
            ),
        ):
            self.assertEqual(
                detect_available_attention_backends(sm_capability=(10, 0)),
                [_FLASH[0], *_DEFAULTS],
            )

    def test_missing_package_distribution_mapping_falls_back_to_metadata(self) -> None:
        with (
            patch(
                "transformers.utils.import_utils.PACKAGE_DISTRIBUTION_MAPPING",
                None,
                create=True,
            ),
            patch(
                "importlib.metadata.packages_distributions",
                return_value={"flash_attn": ["flash_attn_4"]},
            ),
            patch(
                "importlib.util.find_spec",
                side_effect=lambda name: name if name == "flash_attn" else None,
            ),
        ):
            self.assertEqual(
                detect_available_attention_backends(sm_capability=(10, 0)),
                [_FLASH[0], *_DEFAULTS],
            )


_TINY: dict[str, Any] = {
    "vocab_size": 32,
    "hidden_size": 16,
    "intermediate_size": 24,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 8,
    "pad_token_id": 0,
    "bos_token_id": 1,
    "eos_token_id": 2,
}


class LoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = InitOnlySettings(
            model="offline", model_commit="revision", dtypes=["auto"], device_map="cpu"
        )
        self.base = AutoModelForCausalLM.from_config(
            AutoConfig.for_model("llama", **_TINY)
        )
        self.base.config._attn_implementation = None
        mocks = ExitStack()
        self.addCleanup(mocks.close)
        self.loader = mocks.enter_context(
            patch.object(
                AutoModelForCausalLM, "from_pretrained", return_value=self.base
            )
        )
        mocks.enter_context(
            patch(
                "heathen.model.PretrainedConfig.get_config_dict", return_value=({}, {})
            )
        )
        mocks.enter_context(patch("heathen.model.AutoTokenizer.from_pretrained"))
        self.generate = mocks.enter_context(patch.object(Model, "generate"))
        mocks.enter_context(patch("heathen.model.empty_cache"))
        self.output = mocks.enter_context(patch("heathen.model.print"))

    def backends(self) -> list[str]:
        return [
            call.kwargs["attn_implementation"] for call in self.loader.call_args_list
        ]

    def test_unset_omits_keyword_on_load_and_reset(self) -> None:
        self.base.config._attn_implementation = "sdpa"
        model = Model(self.settings)
        self.assertEqual(model.attn_implementation, "sdpa")
        model.needs_reload = True
        self.assertFalse(model.reset_model())
        self.assertEqual(self.loader.call_count, 2)
        for call in self.loader.call_args_list:
            self.assertNotIn("attn_implementation", call.kwargs)
            self.assertNotIn("quantization_config", call.kwargs)
            self.assertEqual(call.kwargs["revision"], "revision")

    def test_auto_retries_load_and_first_token_then_reuses_winner(self) -> None:
        self.settings.attn_implementation = "auto"
        self.settings.device_map = "auto"
        self.loader.side_effect = [
            ImportError("FlashAttention4 is unavailable"),
            self.base,
            self.base,
            self.base,
        ]
        self.generate.side_effect = [
            RuntimeError("Flash Attention 3 only supports Hopper"),
            None,
        ]
        with patch(
            "heathen.attention.detect_available_attention_backends",
            return_value=_FLASH + _DEFAULTS,
        ) as probe:
            model = Model(self.settings)
            self.assertEqual(self.backends(), _FLASH)
            self.assertEqual(model.attn_implementation, "flash_attention_2")
            self.assertIn(
                "Falling back to flash_attention_3", str(self.output.call_args_list)
            )
            model.needs_reload = True
            self.assertFalse(model.reset_model())
            probe.assert_called_once()
        self.assertEqual(self.backends(), [*_FLASH, "flash_attention_2"])

    def test_explicit_cpu_placement_does_not_probe_host_cuda(self) -> None:
        self.settings.attn_implementation = "auto"
        with patch("heathen.attention.detect_gpu_sm_capability") as probe:
            Model(self.settings)
            probe.assert_not_called()
        self.assertEqual(self.backends(), ["sdpa"])

    def test_explicit_kernel_falls_back_to_sdpa_then_eager(self) -> None:
        self.settings.attn_implementation = _KERNEL
        self.loader.side_effect = [
            ValueError(f"An error occurred while trying to load from '{_KERNEL}'"),
            ValueError("does not support scaled_dot_product_attention"),
            self.base,
        ]
        model = Model(self.settings)
        self.assertEqual(self.backends(), [_KERNEL, *_DEFAULTS])
        self.assertEqual(model.attn_implementation, "eager")

    def test_transformers_kernel_substitution_is_reused(self) -> None:
        self.settings.attn_implementation = "flash_attention_3"
        self.base.config._attn_implementation = _KERNEL
        model = Model(self.settings)
        self.assertEqual(model.attn_implementation, _KERNEL)
        model.needs_reload = True
        model.reset_model()
        self.assertEqual(self.backends(), ["flash_attention_3", _KERNEL])

    def test_other_errors_remain_dtype_failures(self) -> None:
        self.settings.attn_implementation = "flash_attention_3"
        self.settings.dtypes = ["auto", "float32"]
        for error in (
            OSError("bad checkpoint"),
            RuntimeError("CUDA out of memory in flash_attention_3"),
            ImportError("No module named 'bitsandbytes'"),
        ):
            with self.subTest(error=error):
                self.loader.reset_mock()
                self.loader.side_effect = [error, self.base]
                Model(self.settings)
                self.assertEqual(self.backends(), ["flash_attention_3"] * 2)
                self.assertEqual(
                    [call.kwargs["dtype"] for call in self.loader.call_args_list],
                    self.settings.dtypes,
                )

    def test_flex_fallback_and_strict_sdpa(self) -> None:
        self.settings.attn_implementation = "flex_attention"
        self.loader.side_effect = [
            ValueError("does not support torch's flex_attention"),
            self.base,
        ]
        self.assertEqual(Model(self.settings).attn_implementation, "sdpa")
        self.assertEqual(self.backends(), ["flex_attention", "sdpa"])
        self.settings.attn_implementation = "sdpa"
        self.loader.reset_mock()
        self.loader.side_effect = ValueError("SDPA is unavailable")
        with self.assertRaisesRegex(Exception, "all configured dtypes"):
            Model(self.settings)
        self.assertEqual(self.backends(), ["sdpa"])


class ArchitectureTests(unittest.TestCase):
    @torch.no_grad()
    def check_model(self, model: PreTrainedModel, count: int) -> None:
        self.assertEqual(model.device.type, "cpu")
        wrapper = Model.__new__(Model)
        wrapper.model = model
        report = discover_architecture(model)
        self.assertEqual(report.num_layers, count)
        self.assertEqual({t.layer_index for t in report.targets}, set(range(count)))
        self.assertIs(wrapper.get_layers(), get_decoder_layers(model))
        self.assertEqual(len(wrapper.get_layers()), count)
        expected = set()
        for index in range(count):
            discovered = get_layer_linear_modules(model, index)
            selected = wrapper.get_layer_modules(index)
            self.assertTrue(selected)
            for component, modules in selected.items():
                for module in modules:
                    self.assertIn(module, discovered[component])
                    expected.add(module)
        paths = {name for name, module in model.named_modules() if module in expected}
        if report.model_type == "nemotron_h":
            # PEFT explicitly prohibits this fused SSM projection.
            paths.remove("model.layers.0.mixer.out_proj")
        excluded = sorted(
            f"{t.module_path}.{t.param_name}"
            for t in report.targets
            if t.module_path not in paths
        )
        self.assertEqual(wrapper.get_untargeted_residual_writers(), excluded)
        tokens = torch.tensor([[3, 4, 5]])
        model.eval()
        baseline = model(input_ids=tokens, use_cache=False).logits
        wrapper.apply_lora(lora_rank=2)
        self.assertIsInstance(wrapper.model, PeftModel)
        self.assertEqual(
            {
                name
                for name, module in model.named_modules()
                if hasattr(module, "lora_A")
            },
            paths,
        )
        self.assertEqual(wrapper.discover_architecture(), report)
        self.assertEqual(wrapper.get_untargeted_residual_writers(), excluded)
        torch.testing.assert_close(
            wrapper.model(input_ids=tokens, use_cache=False).logits,
            baseline,
            atol=0,
            rtol=0,
        )
        for index in range(count):
            for modules in wrapper.get_layer_modules(index).values():
                for module in modules:
                    module.get_parameter("lora_A.default.weight").normal_(std=0.1)
                    module.get_parameter("lora_B.default.weight").normal_(std=0.1)
        edited = wrapper.model(input_ids=tokens, use_cache=False).logits
        self.assertTrue(torch.isfinite(edited).all())
        self.assertFalse(torch.equal(edited, baseline))

    def test_tiny_text_models(self) -> None:
        hybrid = {
            "layer_types": ["linear_attention", "full_attention"],
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
        }
        moe = {"num_experts": 3, "num_experts_per_tok": 2, "moe_intermediate_size": 12}
        shared = dict(**moe, shared_expert_intermediate_size=12)
        routed = {
            "n_routed_experts": 4,
            "n_group": 1,
            "topk_group": 1,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 12,
            "first_k_dense_replace": 1,
        }
        mla = dict(
            **routed,
            q_lora_rank=8,
            kv_lora_rank=8,
            v_head_dim=8,
            qk_nope_head_dim=4,
            qk_rope_head_dim=4,
        )
        local = {"num_local_experts": 3, "num_experts_per_tok": 2}
        cases: dict[str, dict[str, Any]] = {
            "llama": {},
            "qwen3": {},
            "qwen3_moe": moe,
            "qwen3_5_text": hybrid,
            "qwen3_5_moe_text": hybrid | shared,
            "qwen3_next": hybrid | shared,
            "gemma4_text": {
                "vocab_size_per_layer_input": 32,
                "hidden_size_per_layer_input": 0,
                "global_head_dim": 8,
                "enable_moe_block": True,
                "num_experts": 3,
                "top_k_experts": 2,
                "moe_intermediate_size": 12,
                "layer_types": ["sliding_attention", "full_attention"],
            },
            "deepseek_v3": mla | {"head_dim": 4, "num_key_value_heads": 2},
            "deepseek_v4": {
                "moe_intermediate_size": 12,
                "q_lora_rank": 8,
                "o_lora_rank": 8,
                "o_groups": 2,
                "index_n_heads": 2,
                "index_head_dim": 8,
                "n_routed_experts": 4,
                "num_experts_per_tok": 2,
                "partial_rotary_factor": 0.5,
            },
            "glm4_moe": routed,
            "kimi_linear": dict(
                **local,
                layer_types=hybrid["layer_types"],
                mlp_layer_types=["dense", "sparse"],
                linear_head_dim=8,
                linear_num_heads=2,
                moe_intermediate_size=12,
                kv_lora_rank=8,
                v_head_dim=8,
                qk_nope_head_dim=4,
                qk_rope_head_dim=4,
            ),
            "llama4_text": dict(**local, intermediate_size_mlp=24),
            "mistral4": mla,
            "gpt_oss": local,
            "mixtral": local,
            "nemotron_h": {
                "layers_block_type": [
                    "linear_attention",
                    "moe",
                    "full_attention",
                    "mlp",
                ],
                "n_routed_experts": 3,
                "moe_intermediate_size": 12,
                "moe_shared_expert_intermediate_size": 12,
                "mamba_num_heads": 4,
                "mamba_head_dim": 8,
                "n_groups": 1,
                "ssm_state_size": 4,
            },
            "olmo_hybrid": hybrid,
            "lfm2_moe": dict(
                **moe, num_dense_layers=1, layer_types=["conv", "full_attention"]
            ),
            "falcon_h1": {"mamba_d_ssm": 32, "mamba_n_heads": 4, "mamba_d_state": 4},
            "granitemoehybrid": dict(
                **local,
                shared_intermediate_size=12,
                mamba_n_heads=4,
                mamba_d_state=4,
                layer_types=hybrid["layer_types"],
            ),
            "gpt_neox": {},
        }
        for family, kwargs in cases.items():
            with self.subTest(family=family), torch.device("cpu"):
                config = AutoConfig.for_model(family, **(_TINY | kwargs))
                if family == "mistral4":
                    assert isinstance(config, Mistral4Config)
                    model = Mistral4ForCausalLM(config)
                else:
                    model = AutoModelForCausalLM.from_config(config)
                self.check_model(model, 4 if family == "nemotron_h" else 2)

    def test_pure_mamba2_reports_peft_limitation_before_injection(self) -> None:
        config = AutoConfig.for_model(
            "mamba2", **_TINY, num_heads=4, state_size=4, n_groups=1
        )
        wrapper = Model.__new__(Model)
        wrapper.model = AutoModelForCausalLM.from_config(config)
        self.assertEqual(len(wrapper.get_layers()), 2)
        for i in range(2):
            self.assertEqual(
                wrapper.get_layer_modules(i),
                {
                    "attn.o_proj": [
                        wrapper.model.get_submodule(
                            f"backbone.layers.{i}.mixer.out_proj"
                        )
                    ]
                },
            )
        with self.assertRaisesRegex(ValueError, "PEFT.*mamba2.*out_proj"):
            wrapper.apply_lora(2)
        with self.assertRaisesRegex(ValueError, "PEFT.*mamba2.*out_proj"):
            build_peft_lora_config(wrapper.discover_architecture(), lora_rank=2)
        self.assertFalse(
            any("lora_" in name for name, _ in wrapper.model.named_parameters())
        )

    def test_tiny_multimodal_decoders(self) -> None:
        vision = {
            "depth": 1,
            "num_heads": 2,
            "hidden_size": 16,
            "intermediate_size": 24,
            "out_hidden_size": 16,
            "projection_intermediate_size": 24,
            "image_size": 16,
            "patch_size": 4,
            "num_position_embeddings": 16,
        }
        hybrid = {"layer_types": ["linear_attention", "full_attention"]}
        for family, settings in (
            (
                "glm5_next",
                {
                    "vision_config": vision.copy(),
                    "text_config": _TINY
                    | hybrid
                    | {
                        "num_key_value_heads": 2,
                        "n_routed_experts": 4,
                        "num_experts_per_tok": 2,
                        "moe_intermediate_size": 12,
                        "q_lora_rank": 8,
                        "kv_lora_rank": 8,
                        "v_head_dim": 8,
                        "qk_nope_head_dim": 4,
                        "qk_rope_head_dim": 0,
                        "mlp_layer_types": ["dense", "sparse"],
                        "linear_head_dim": 8,
                        "linear_num_heads": 2,
                        "index_head_dim": 8,
                        "index_n_heads": 2,
                        "index_kpool": 4,
                    },
                },
            ),
            (
                "qwen3_5",
                {
                    "vision_config": vision.copy(),
                    "text_config": _TINY
                    | hybrid
                    | {
                        "linear_key_head_dim": 8,
                        "linear_value_head_dim": 8,
                        "linear_num_key_heads": 2,
                        "linear_num_value_heads": 2,
                    },
                },
            ),
            (
                "qwen2_audio",
                {
                    "audio_config": {
                        "encoder_layers": 1,
                        "d_model": 16,
                        "encoder_attention_heads": 2,
                        "encoder_ffn_dim": 24,
                        "max_source_positions": 16,
                    },
                    "text_config": _TINY.copy(),
                },
            ),
        ):
            with self.subTest(family=family), torch.device("cpu"):
                config = AutoConfig.for_model(family, **settings)
                loader = (
                    AutoModelForMultimodalLM
                    if family == "qwen2_audio"
                    else AutoModelForImageTextToText
                )
                model = loader.from_config(config)
                self.assertIs(
                    get_decoder_layers(model),
                    model.get_submodule("model.language_model.layers"),
                )
                self.check_model(model, 2)

    def test_model_class_selection(self) -> None:
        for config, expected in (
            ({"vision_config": {}}, AutoModelForImageTextToText),
            ({"audio_config": {}}, AutoModelForMultimodalLM),
            ({"audio_config": {}, "vision_config": {}}, AutoModelForMultimodalLM),
            ({"vision_config": None, "audio_config": None}, AutoModelForCausalLM),
            ({"model_type": "mistral4"}, Mistral4ForCausalLM),
            ({"model_type": "llama"}, AutoModelForCausalLM),
        ):
            with (
                self.subTest(config=config),
                patch(
                    "heathen.model.PretrainedConfig.get_config_dict",
                    return_value=(config, {}),
                ) as read,
            ):
                self.assertIs(
                    get_model_class("offline", revision="r", trust_remote_code=False),
                    expected,
                )
                read.assert_called_once_with(
                    "offline", revision="r", trust_remote_code=False
                )

    def test_nested_and_unknown_decoder_paths(self) -> None:
        for path in (
            "language_model.model.layers",
            "model.language_model.model.layers",
            "novel.blocks",
        ):
            with self.subTest(path=path):
                model = PreTrainedModel(PreTrainedConfig())
                model.config.hidden_size = 8
                model.other = nn.ModuleList([nn.Linear(8, 8)])
                layers = nn.ModuleList([nn.Module(), nn.Module()])
                for layer in layers:
                    attention = nn.Module()
                    attention.finish = nn.Linear(8, 8)
                    attention.q_proj = nn.Linear(8, 8)
                    layer.attention = attention
                parent: nn.Module = model
                for name in path.split(".")[:-1]:
                    child = nn.Module()
                    parent.add_module(name, child)
                    parent = child
                parent.add_module(path.split(".")[-1], layers)
                wrapper = Model.__new__(Model)
                wrapper.model = model
                self.assertIs(wrapper.get_layers(), layers)
                self.assertEqual(
                    wrapper.get_layer_modules(1),
                    {"attn.o_proj": [layers.get_submodule("1.attention.finish")]},
                )

    def test_expert_containers_and_residual_names(self) -> None:
        model = PreTrainedModel(PreTrainedConfig())
        model.config.hidden_size = 8
        layer = nn.Module()
        model.layers = nn.ModuleList([layer])
        self_attn = nn.Module()
        self_attn.dense = nn.Linear(8, 8)
        layer.self_attn = self_attn
        attn = nn.Module()
        attn.o_proj = nn.Linear(8, 8)
        layer.attn = attn
        shared_expert = nn.Module()
        shared_expert.down_proj = nn.Linear(12, 8)
        feed_forward = nn.Module()
        feed_forward.shared_expert = shared_expert
        layer.feed_forward = feed_forward
        for name in ("mlp", "moe", "block_sparse_moe"):
            group = nn.Module()
            expert = nn.Module()
            expert.down_proj = nn.Linear(12, 8)
            group.experts = nn.ModuleList([expert])
            layer.add_module(name, group)
        report = discover_architecture(model)
        self.assertEqual(report.untargeted_candidates, [])
        modules = get_layer_linear_modules(model, 0)
        self.assertEqual(len(modules["attn.o_proj"]), 2)
        self.assertEqual(len(modules["mlp.down_proj"]), 4)
        for name, shape in (
            ("mlp", (3, 8, 12)),
            ("moe", (3, 12, 8)),
            ("block_sparse_moe", (3, 8, 8)),
        ):
            experts = nn.Module()
            experts.down_proj = nn.Parameter(torch.empty(shape))
            experts.gate_up_proj = nn.Parameter(torch.empty(3, 8, 24))
            layer.get_submodule(name).experts = experts
        wrapper = Model.__new__(Model)
        wrapper.model = model
        fused = [
            t
            for t in wrapper.discover_architecture().targets
            if t.kind == "fused_expert_param"
        ]
        self.assertEqual(
            [(t.d_out, t.d_in, t.is_transposed) for t in fused],
            [(8, 12, False), (8, 12, True)],
        )
        self.assertEqual(
            wrapper.get_untargeted_residual_writers(),
            [
                f"layers.0.{name}.experts.down_proj"
                for name in ("block_sparse_moe", "mlp", "moe")
            ],
        )
