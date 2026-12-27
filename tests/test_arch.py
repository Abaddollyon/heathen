# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Next-Gen Heretic contributors

"""Offline CPU checks for decoder discovery, PEFT injection and fused edits."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import cast

import torch
from peft import PeftModel, get_peft_model
from torch import nn
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    GptOssConfig,
    GptOssForCausalLM,
    JambaConfig,
    JambaForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    NemotronHConfig,
    NemotronHForCausalLM,
    PreTrainedConfig,
    PreTrainedModel,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)

from heretic.arch import (
    apply_expert_delta,
    build_peft_lora_config,
    discover_architecture,
    extract_expert_weight,
    format_arch_coverage_summary,
)
from heretic.contracts import ArchReport, ResidualTarget


def _qwen() -> Qwen3MoeForCausalLM:
    return Qwen3MoeForCausalLM(
        Qwen3MoeConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=24,
            moe_intermediate_size=12,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_experts=3,
            num_experts_per_tok=2,
        )
    ).eval()


def _gpt_oss() -> GptOssForCausalLM:
    return GptOssForCausalLM(
        GptOssConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=24,
            head_dim=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_local_experts=3,
            num_experts_per_tok=2,
        )
    ).eval()


class TransformerDiscoveryTests(unittest.TestCase):
    def test_dense_llama(self) -> None:
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=24,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
            )
        )
        report = discover_architecture(model)
        expected = []
        for i in range(2):
            for component, path, width in (
                ("attn.o_proj", "self_attn.o_proj", 16),
                ("mlp.down_proj", "mlp.down_proj", 24),
            ):
                expected.append(
                    ResidualTarget(
                        i,
                        component,
                        f"model.layers.{i}.{path}",
                        "weight",
                        "linear",
                        16,
                        width,
                    )
                )
        self.assertEqual(report, ArchReport("llama", 2, expected))
        config = build_peft_lora_config(report, lora_rank=2)
        self.assertEqual(config.target_modules, {t.module_path for t in expected})
        self.assertIsNone(config.target_parameters)

    def test_gpt2_reports_conv1d_writers(self) -> None:
        model = GPT2LMHeadModel(
            GPT2Config(
                n_embd=16,
                n_head=2,
                n_layer=1,
                n_positions=16,
                vocab_size=32,
                bos_token_id=1,
                eos_token_id=2,
            )
        )
        report = discover_architecture(model)
        self.assertEqual(report.num_layers, 1)
        self.assertFalse(report.targets)
        self.assertEqual(
            report.untargeted_candidates,
            ["transformer.h.0.attn.c_proj.weight", "transformer.h.0.mlp.c_proj.weight"],
        )

    def test_hybrid_decoder_mlp_and_mixer_paths(self) -> None:
        jamba = JambaForCausalLM(
            JambaConfig(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=24,
                num_attention_heads=2,
                num_key_value_heads=1,
                num_hidden_layers=2,
                attn_layer_period=2,
                attn_layer_offset=1,
                num_experts=3,
            )
        )
        nemotron = NemotronHForCausalLM(
            NemotronHConfig(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=24,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
                layers_block_type=["linear_attention", "moe", "full_attention", "mlp"],
                n_routed_experts=3,
                moe_intermediate_size=12,
                moe_shared_expert_intermediate_size=12,
                mamba_num_heads=4,
                mamba_head_dim=8,
                n_groups=1,
                ssm_state_size=4,
            )
        )
        for model, mlp_layers in ((jamba, [0, 1]), (nemotron, [1, 1, 3])):
            with self.subTest(model=model.config.model_type):
                report = discover_architecture(model)
                self.assertEqual(report.untargeted_candidates, [])
                self.assertEqual(
                    [
                        t.layer_index
                        for t in report.targets
                        if t.component == "mlp.down_proj"
                    ],
                    mlp_layers,
                )
                self.assertEqual(
                    sum(t.component == "attn.o_proj" for t in report.targets), 2
                )

    @torch.no_grad()
    def test_real_moe_peft_round_trip(self) -> None:
        tokens = torch.tensor([[3, 4, 5]])
        for factory, transposed, width in ((_qwen, False, 12), (_gpt_oss, True, 24)):
            with (
                self.subTest(model=factory.__name__),
                torch.random.fork_rng(devices=[]),
            ):
                torch.manual_seed(7)
                model = factory()
                baseline = model(tokens).logits
                report = discover_architecture(model)
                attn = "model.layers.0.self_attn.o_proj"
                experts = "model.layers.0.mlp.experts"
                self.assertEqual(report.untargeted_candidates, [])
                self.assertEqual(
                    report.targets,
                    [
                        ResidualTarget(
                            0, "attn.o_proj", attn, "weight", "linear", 16, 16
                        ),
                        ResidualTarget(
                            0,
                            "mlp.down_proj",
                            experts,
                            "down_proj",
                            "fused_expert_param",
                            16,
                            width,
                            3,
                            transposed,
                        ),
                    ],
                )
                config = build_peft_lora_config(report, lora_rank=2)
                self.assertEqual(config.target_modules, {attn})
                self.assertEqual(config.target_parameters, [f"{experts}.down_proj"])
                self.assertEqual(config.r, config.lora_alpha)
                wrapped = cast(PeftModel, get_peft_model(model, config)).eval()
                self.assertEqual(discover_architecture(wrapped), report)
                torch.testing.assert_close(
                    wrapped(tokens).logits, baseline, atol=0, rtol=0
                )

                # Exercise a nonzero expert update independently of attention LoRA.
                adapter = wrapped.get_base_model().get_submodule(experts)
                a = adapter.get_parameter("lora_A.default.weight")
                b = adapter.get_parameter("lora_B.default.weight")
                self.assertEqual(tuple(a.shape), (6, width))
                self.assertEqual(tuple(b.shape), (16, 6))
                b.fill_(0.25)
                logits = wrapped(tokens).logits
                self.assertTrue(torch.isfinite(logits).all())
                self.assertFalse(torch.equal(logits, baseline))

    def test_component_filters_and_parameter_only_peft(self) -> None:
        model = _qwen()
        report = discover_architecture(model)
        config = build_peft_lora_config(
            report, lora_rank=2, include_fused_experts=False
        )
        self.assertIsNone(config.target_parameters)
        self.assertEqual(config.target_modules, {"model.layers.0.self_attn.o_proj"})
        with self.assertRaises(ValueError):
            build_peft_lora_config(report, lora_rank=2, components=["missing"])
        config = build_peft_lora_config(
            report, lora_rank=2, components=["mlp.down_proj"]
        )
        self.assertFalse(config.target_modules)
        self.assertEqual(
            config.target_parameters, ["model.layers.0.mlp.experts.down_proj"]
        )
        wrapped = get_peft_model(model, config)
        trainable = [name for name, p in wrapped.named_parameters() if p.requires_grad]
        self.assertEqual(len(trainable), 2)
        self.assertTrue(all(".experts.lora_" in name for name in trainable))
        self.assertEqual(
            tuple(wrapped(torch.tensor([[1, 2]])).logits.shape), (1, 2, 32)
        )
        summary = format_arch_coverage_summary(report)
        for part in (
            "qwen3_moe",
            "1/1 layers",
            "1 linear",
            "1 fused",
            "3 experts",
            "0 untargeted",
        ):
            self.assertIn(part, summary)


def _tree(**children: nn.Module) -> nn.Module:
    block = nn.Module()
    for name, child in children.items():
        block.add_module(name, child)
    return block


def _model(*layers: nn.Module, path: str = "model.layers") -> PreTrainedModel:
    config = PreTrainedConfig()
    config.hidden_size = 8
    root = PreTrainedModel(config)
    first, *rest = path.split(".")
    stack: nn.Module = nn.ModuleList(layers)
    for name in reversed(rest):
        stack = _tree(**{name: stack})
    root.add_module(first, stack)
    return root


def _unknown_layer() -> nn.Module:
    return _tree(
        attention=_tree(
            finish=nn.Linear(8, 8),
            q_proj=nn.Linear(8, 8),
            wv=nn.Linear(8, 8),
            query_key_value=nn.Linear(8, 8),
            qkv_proj=nn.Linear(8, 8),
        ),
        ffn=_tree(
            shrink=nn.Linear(16, 8),
            expand=nn.Linear(8, 16),
            gate_proj=nn.Linear(8, 8),
            up_proj=nn.Linear(8, 8),
            router=nn.Linear(8, 8),
        ),
        output_norm=nn.Linear(8, 8),
    )


class SyntheticDiscoveryTests(unittest.TestCase):
    def test_decoder_paths_precede_longer_lists(self) -> None:
        for path in (
            "model.language_model.layers",
            "transformer.h",
            "gpt_neox.layers",
            "backbone.layers",
        ):
            with self.subTest(path=path):
                model = _model(_tree(mixer=_tree(out_proj=nn.Linear(12, 8))), path=path)
                model.vision = nn.ModuleList([_unknown_layer(), _unknown_layer()])
                model.config.hidden_size = 24
                model.config.text_config = SimpleNamespace(hidden_size=8)
                report = discover_architecture(model)
                self.assertEqual(report.num_layers, 1)
                self.assertEqual(
                    report.targets[0].module_path, f"{path}.0.mixer.out_proj"
                )
                self.assertEqual(report.targets[0].component, "attn.o_proj")

    def test_static_shared_and_list_experts(self) -> None:
        def experts(name: str) -> nn.ModuleList:
            return nn.ModuleList([_tree(**{name: nn.Linear(12, 8)}) for _ in range(2)])

        model = _model(
            _tree(
                self_attn=_tree(o_b_proj=nn.Linear(8, 8), out_proj=nn.Linear(8, 8)),
                linear_attn=_tree(out_proj=nn.Linear(8, 8)),
                conv=_tree(out_proj=nn.Linear(8, 8)),
                mlp=_tree(
                    shared_expert=_tree(down_proj=nn.Linear(12, 8)),
                    shared_experts=_tree(down_proj=nn.Linear(12, 8)),
                    experts=experts("down_proj"),
                ),
                block_sparse_moe=_tree(experts=experts("w2")),
                feed_forward=_tree(w2=nn.Linear(12, 8), experts=experts("w2")),
                shared_mlp=_tree(output_linear=nn.Linear(12, 8)),
                moe=_tree(experts=experts("output_linear")),
            )
        )
        report = discover_architecture(model)
        self.assertEqual(report.discovery_source, "static")
        self.assertEqual(report.untargeted_candidates, [])
        self.assertEqual(len(report.targets), 16)
        for target in report.targets:
            self.assertEqual(
                target.component, "attn.o_proj" if target.d_in == 8 else "mlp.down_proj"
            )
            self.assertIsInstance(model.get_submodule(target.module_path), nn.Linear)

    def test_longest_repeating_list_and_dynamic_filters(self) -> None:
        model = _model(_unknown_layer(), _unknown_layer(), path="new_decoder.blocks")
        model.other = nn.ModuleList([_unknown_layer()])
        report = discover_architecture(model)
        self.assertEqual(report.discovery_source, "dynamic")
        self.assertEqual(report.num_layers, 2)
        self.assertEqual(report.untargeted_candidates, [])
        self.assertEqual(
            [(t.module_path, t.component) for t in report.targets],
            [
                (f"new_decoder.blocks.{i}.{name}", component)
                for i in range(2)
                for name, component in (
                    ("attention.finish", "attn.o_proj"),
                    ("ffn.shrink", "mlp.down_proj"),
                )
            ],
        )

    def test_fallback_is_layer_local(self) -> None:
        layer = _tree(mlp=_tree(down_proj=nn.Linear(16, 8)), extra=nn.Linear(8, 8))
        report = discover_architecture(_model(layer, _unknown_layer()))
        self.assertEqual(report.discovery_source, "hybrid")
        self.assertEqual([t.layer_index for t in report.targets], [0, 1, 1])
        self.assertEqual(report.untargeted_candidates, ["model.layers.0.extra.weight"])

    def test_explicit_module_and_parameter_selection(self) -> None:
        layer = _tree(mlp=_tree(down_proj=nn.Linear(16, 8)), chosen=nn.Linear(8, 8))
        layer.bank = nn.Parameter(torch.empty(3, 8, 12))
        report = discover_architecture(
            _model(layer), overrides={"custom": ["chosen", "bank"]}
        )
        self.assertEqual([t.component for t in report.targets], ["custom", "custom"])
        self.assertEqual(
            report.untargeted_candidates, ["model.layers.0.mlp.down_proj.weight"]
        )
        config = build_peft_lora_config(report, lora_rank=1)
        self.assertEqual(config.target_modules, {"model.layers.0.chosen"})
        self.assertEqual(config.target_parameters, ["model.layers.0.bank"])

    def test_fused_shapes_ambiguity_and_unsupported_writers(self) -> None:
        class Experts(nn.Module):
            is_transposed: bool

        experts = Experts()
        experts.down_proj = nn.Parameter(torch.empty(2, 8, 8))
        experts.gate_up_proj = nn.Parameter(torch.empty(2, 8, 32))
        layer = _tree(mlp=_tree(experts=experts))
        layer.unknown_bank = nn.Parameter(torch.empty(3, 12, 8))
        layer.w2 = nn.Parameter(torch.empty(2, 8, 16))
        layer.packed_down_proj = nn.Parameter(torch.empty(2, 5, 6))
        layer.output_linear = nn.Parameter(torch.empty(2, 3, 8, 16))
        layer.o_proj = nn.Parameter(torch.empty(8, 8))
        model = _model(layer)
        model.config.hidden_size = 32
        report = discover_architecture(model, hidden_size=8)
        self.assertEqual(
            [
                (t.param_name, t.d_in, t.num_experts, t.is_transposed)
                for t in report.targets
            ],
            [("unknown_bank", 12, 3, True), ("w2", 16, 2, False)],
        )
        self.assertEqual(
            report.untargeted_candidates,
            [
                "model.layers.0.mlp.experts.down_proj",
                "model.layers.0.o_proj",
                "model.layers.0.output_linear",
                "model.layers.0.packed_down_proj",
            ],
        )
        for flag in (True, False):
            experts.is_transposed = flag
            report = discover_architecture(model, hidden_size=8)
            square = next(t for t in report.targets if t.param_name == "down_proj")
            self.assertIs(square.is_transposed, flag)


class ExpertEditTests(unittest.TestCase):
    def test_round_trip_in_original_storage(self) -> None:
        weights = torch.arange(24, dtype=torch.float32).reshape(3, 2, 4)
        delta = torch.tensor([[0.5, 1.0, -0.75, 4.0], [-4.0, -5.0, 3.0, 1.0]])
        for transposed in (False, True):
            for preserve in (False, True):
                for dtype in (torch.float32, torch.bfloat16):
                    with self.subTest(
                        transposed=transposed, preserve=preserve, dtype=dtype
                    ):
                        stored = weights.mT if transposed else weights
                        param = nn.Parameter(
                            stored.to(dtype=dtype, copy=True).contiguous()
                        )
                        before = extract_expert_weight(
                            param, 1, is_transposed=transposed
                        )
                        torch.testing.assert_close(before, weights[1])
                        result = apply_expert_delta(
                            param,
                            1,
                            delta,
                            is_transposed=transposed,
                            preserve_row_magnitudes=preserve,
                        )
                        self.assertIs(result, param)
                        torch.testing.assert_close(before, weights[1])
                        expected = weights.clone()
                        updated = before + delta
                        if preserve:
                            updated = nn.functional.normalize(
                                updated, dim=1
                            ) * before.norm(dim=1, keepdim=True)
                            actual = extract_expert_weight(
                                param, 1, is_transposed=transposed
                            )
                            torch.testing.assert_close(
                                actual.norm(dim=1),
                                before.norm(dim=1),
                                rtol=2 * torch.finfo(dtype).eps,
                                atol=0,
                            )
                        expected[1] = updated
                        stored = expected.mT if transposed else expected
                        torch.testing.assert_close(
                            param, stored.to(dtype), atol=0, rtol=0
                        )

    def test_zero_and_cancelled_rows(self) -> None:
        param = torch.tensor([[[0.0, 0.0], [3.0, 4.0], [0.0, 5.0]]])
        delta = torch.tensor([[5.0, 1.0], [-3.0, -4.0], [4.0, -5.0]])
        apply_expert_delta(
            param, 0, delta, is_transposed=False, preserve_row_magnitudes=True
        )
        torch.testing.assert_close(
            param[0], torch.tensor([[0.0, 0.0], [3.0, 4.0], [5.0, 0.0]])
        )

    def test_invalid_edits_leave_parameter_unchanged(self) -> None:
        param = torch.ones(3, 4, 2)
        with self.assertRaises(ValueError):
            apply_expert_delta(param, 0, torch.ones(1, 2), is_transposed=False)
        with self.assertRaises(IndexError):
            apply_expert_delta(param, -1, torch.ones(4, 2), is_transposed=False)
        with self.assertRaises(ValueError):
            extract_expert_weight(param[0], 0, is_transposed=True)
        torch.testing.assert_close(param, torch.ones_like(param))
