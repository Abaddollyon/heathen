# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Offline CPU tests for frontier offload planning, multimodal surgery, and CoTBudget."""

from __future__ import annotations

import json
import unittest
from typing import Any, cast
from unittest.mock import patch

import optuna
import torch
from peft.tuners.lora.layer import Linear
from torch import Tensor, nn
from transformers import (
    Gemma4Config,
    Gemma4ForConditionalGeneration,
    LlamaConfig,
    LlamaForCausalLM,
    LlavaConfig,
    LlavaForConditionalGeneration,
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration,
    Qwen3_5MoeConfig,
    Qwen3_5MoeForConditionalGeneration,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)

from heathen.arch import discover_architecture
from heathen.config import InitOnlySettings, SingleDatasetSpecification
from heathen.contracts import HarvestResult, OnsetSpan
from heathen.model import Model
from heathen.modifier import Modifier
from heathen.modifiers.cot_budget import (
    CoTBudget,
    CoTBudgetParameters,
    compute_overthinking_subspace,
)
from heathen.modifiers.cot_budget import Settings as CoTBudgetSettings
from heathen.multimodal import (
    MultimodalPrompt,
    apply_projector_ablation,
    capture_projector_activations,
    compute_multimodal_refusal_directions,
    discover_multimodal_projectors,
)
from heathen.offload import (
    build_backbone_offload_plan,
    estimate_model_memory,
    filter_resident_targets,
)
from heathen.plugin import Context, load_plugin
from heathen.utils import Prompt


class _TinyVLM(nn.Module):
    """Lightweight offline VLM+audio fixture with vision encoder, projectors, and Llama decoder."""

    def __init__(
        self,
        *,
        vision_dim: int = 12,
        audio_dim: int = 10,
        text_dim: int = 16,
    ) -> None:
        super().__init__()
        self.vision_tower = nn.Module()
        # Internal vision encoder linear with matching out_features should NOT be discovered.
        self.vision_tower.encoder = nn.Module()
        self.vision_tower.encoder.layers = nn.ModuleList(
            [nn.Linear(vision_dim, text_dim)]
        )
        # Two-stage multimodal projector writing into LM hidden space.
        self.multi_modal_projector = nn.Sequential(
            nn.Linear(vision_dim, text_dim),
            nn.GELU(),
            nn.Linear(text_dim, text_dim),
        )
        # Separate audio projector writing into LM hidden space.
        self.audio_projector = nn.Linear(audio_dim, text_dim)
        self.language_model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=32,
                hidden_size=text_dim,
                intermediate_size=24,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
            )
        )
        self.config = self.language_model.config

    def forward(
        self,
        pixel_values: Tensor | None = None,
        audio_features: Tensor | None = None,
    ) -> Tensor:
        out = None
        if pixel_values is not None:
            out = self.multi_modal_projector(pixel_values)
        if audio_features is not None:
            audio_out = self.audio_projector(audio_features)
            out = audio_out if out is None else out + audio_out
        assert out is not None
        return out


def _make_tiny_context(*, num_layers: int = 4) -> tuple[Context, Model]:
    """Build a real CPU Heathen Model + Context with zero Hub downloads."""
    settings = InitOnlySettings(model="tiny-cot", seed=13)
    model = Model.__new__(Model)
    model.settings = settings
    model.needs_reload = False
    model._row_scales = {}
    model._original_row_norms = {}
    model._row_scale_handles = {}
    model.model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=num_layers,
            num_attention_heads=2,
            num_key_value_heads=2,
            attention_bias=True,
            mlp_bias=True,
        )
    ).eval()
    model.model.config.name_or_path = "tiny-cot"
    return Context(settings, model), model


class SeededTestCase(unittest.TestCase):
    def setUp(self) -> None:
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.manual_seed(42)


class OffloadPlanTests(SeededTestCase):
    def _meta_qwen3_moe(self) -> tuple[Qwen3MoeConfig, Qwen3MoeForCausalLM]:
        cfg = Qwen3MoeConfig(
            vocab_size=2048,
            hidden_size=64,
            intermediate_size=128,
            moe_intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_experts=16,
            num_experts_per_tok=2,
            decoder_sparse_step=1,
            tie_word_embeddings=False,
        )
        with torch.device("meta"):
            model = Qwen3MoeForCausalLM(cfg)
        return cfg, model

    def _meta_llama(
        self, *, tie_word_embeddings: bool = True
    ) -> tuple[LlamaConfig, LlamaForCausalLM]:
        cfg = LlamaConfig(
            vocab_size=2048,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            tie_word_embeddings=tie_word_embeddings,
        )
        with torch.device("meta"):
            model = LlamaForCausalLM(cfg)
        return cfg, model

    def test_estimate_model_memory_meta_qwen3_moe_and_config_parity(self) -> None:
        cfg, model = self._meta_qwen3_moe()
        est_model = estimate_model_memory(
            model, batch_size=8, seq_len=128, available_vram_bytes=256 * 1024
        )
        est_cfg = estimate_model_memory(
            cfg, batch_size=8, seq_len=128, available_vram_bytes=256 * 1024
        )

        # Config estimate should closely match exact meta-model parameter counts.
        rel_err = (
            abs(est_model.total_params - est_cfg.total_params) / est_model.total_params
        )
        self.assertLess(rel_err, 0.02)
        self.assertEqual(
            est_model.backbone_bytes_fp16 + est_model.routed_expert_bytes_fp16,
            est_model.total_bytes_fp16,
        )
        self.assertGreater(
            est_model.routed_expert_bytes_fp16, est_model.backbone_bytes_fp16
        )
        self.assertGreater(
            est_cfg.routed_expert_bytes_fp16, est_cfg.backbone_bytes_fp16
        )
        self.assertLess(est_model.total_bytes_nf4, est_model.total_bytes_fp16)
        self.assertGreater(est_model.estimated_kv_bytes, 0)
        self.assertEqual(est_model.estimated_kv_bytes, est_cfg.estimated_kv_bytes)
        self.assertEqual(est_model.recommended_quantization, "bnb_4bit")
        self.assertTrue(est_model.needs_offload)
        self.assertIn("routed experts", est_model.summary)

        # With abundant VRAM, neither quantization nor offload is needed.
        est_ample = estimate_model_memory(
            model, batch_size=4, seq_len=64, available_vram_bytes=1024 * 1024 * 1024
        )
        self.assertEqual(est_ample.recommended_quantization, "none")
        self.assertFalse(est_ample.needs_offload)

    def test_estimate_model_memory_llama_and_frontier_deepseek_dict(self) -> None:
        cfg, model = self._meta_llama(tie_word_embeddings=False)
        est = estimate_model_memory(model, available_vram_bytes=512 * 1024 * 1024)
        self.assertEqual(est.routed_expert_bytes_fp16, 0)
        self.assertEqual(est.backbone_bytes_fp16, est.total_bytes_fp16)
        self.assertEqual(est.recommended_quantization, "none")
        self.assertFalse(est.needs_offload)

        # Verify config dict path on a DeepSeek-V3/V4 671B-scale sparse MoE spec.
        frontier_cfg = {
            "model_type": "deepseek_v3",
            "vocab_size": 129280,
            "hidden_size": 7168,
            "intermediate_size": 18432,
            "moe_intermediate_size": 2048,
            "num_hidden_layers": 61,
            "first_k_dense_replace": 3,
            "num_attention_heads": 128,
            "num_key_value_heads": 128,
            "n_routed_experts": 256,
            "n_shared_experts": 1,
            "kv_lora_rank": 512,
            "q_lora_rank": 1536,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "tie_word_embeddings": False,
        }
        est_671b = estimate_model_memory(
            frontier_cfg,
            batch_size=8,
            seq_len=512,
            available_vram_bytes=24 * 1024**3,
        )
        self.assertGreater(est_671b.total_params, 600_000_000_000)
        self.assertGreater(
            est_671b.routed_expert_bytes_fp16, 10 * est_671b.backbone_bytes_fp16
        )
        self.assertEqual(est_671b.recommended_quantization, "bnb_4bit")
        self.assertTrue(est_671b.needs_offload)
        self.assertIn("offload=yes", est_671b.summary)

        # Also ensure dense LlamaConfig matches meta model exactly.
        est_llama_cfg = estimate_model_memory(
            cfg, available_vram_bytes=512 * 1024 * 1024
        )
        self.assertEqual(est_llama_cfg.total_params, est.total_params)

    def test_build_backbone_offload_plan_qwen3_moe_gpu_cpu_disk_and_filter(
        self,
    ) -> None:
        _, model = self._meta_qwen3_moe()
        report = discover_architecture(model)

        # Size GPU budget to comfortably hold the shared backbone (~100 KiB),
        # while CPU budget holds only part of the routed experts + embeddings so the
        # rest overflows cleanly to disk.
        gpu_budget = 140 * 1024
        cpu_budget = 1_100 * 1024
        plan = build_backbone_offload_plan(
            model,
            gpu_budget_bytes=gpu_budget,
            cpu_budget_bytes=cpu_budget,
            offload_routed_experts=True,
            offload_embeddings=True,
            dtype_bytes=2,
            gpu_device=0,
        )

        self.assertLessEqual(plan.estimated_gpu_bytes, gpu_budget)
        self.assertLessEqual(plan.estimated_cpu_bytes, cpu_budget)
        self.assertGreater(plan.estimated_gpu_bytes, 0)
        self.assertGreater(plan.estimated_cpu_bytes, 0)
        self.assertGreater(plan.estimated_disk_bytes, 0)
        self.assertTrue(plan.disk_offloaded_modules)
        self.assertTrue(any("disk" in w.lower() for w in plan.warnings))

        # Every targeted shared residual writer (o_proj) must sit on GPU 0,
        # while every routed expert bank and embedding/lm_head is offloaded.
        for layer_idx in range(4):
            o_proj = f"model.layers.{layer_idx}.self_attn.o_proj"
            experts = f"model.layers.{layer_idx}.mlp.experts"
            self.assertEqual(plan.device_map[o_proj], 0)
            self.assertIn(o_proj, plan.gpu_resident_modules)
            self.assertIn(plan.device_map[experts], ("cpu", "disk"))
            self.assertNotIn(experts, plan.gpu_resident_modules)

        self.assertIn(plan.device_map["model.embed_tokens"], ("cpu", "disk"))
        self.assertIn(plan.device_map["lm_head"], ("cpu", "disk"))

        # Validate accelerate device_map invariants: valid submodule keys & zero prefix overlap.
        keys = list(plan.device_map.keys())
        for key in keys:
            self.assertIsNotNone(model.get_submodule(key))
        for i, a in enumerate(keys):
            for j, b in enumerate(keys):
                if i != j:
                    self.assertFalse(b.startswith(f"{a}."))

        # Serialization round-trip check.
        serialized = json.loads(json.dumps(plan.to_dict()))
        self.assertEqual(serialized["estimated_gpu_bytes"], plan.estimated_gpu_bytes)
        self.assertEqual(serialized["device_map"], plan.device_map)

        # filter_resident_targets keeps ONLY GPU-editable o_proj writers and skips experts.
        gpu_targets, offloaded_targets = filter_resident_targets(report.targets, plan)
        self.assertEqual(len(gpu_targets) + len(offloaded_targets), len(report.targets))
        self.assertEqual(len(gpu_targets), 4)
        self.assertEqual(len(offloaded_targets), 4)
        self.assertTrue(all(t.kind == "linear" for t in gpu_targets))
        self.assertTrue(all(t.kind == "fused_expert_param" for t in offloaded_targets))

    def test_build_backbone_offload_plan_llama_target_layers_and_tied_weights(
        self,
    ) -> None:
        _, model = self._meta_llama(tie_word_embeddings=True)
        # Tight GPU budget big enough for targeted layers 1 and 2 residual writers
        # (each o_proj is 8 KiB, down_proj is 16 KiB -> 24 KiB per layer -> 48 KiB total).
        plan = build_backbone_offload_plan(
            model,
            gpu_budget_bytes=56 * 1024,
            cpu_budget_bytes=10 * 1024 * 1024,
            target_layer_indices=[1, 2],
            offload_embeddings=True,
            dtype_bytes=2,
            gpu_device=0,
        )
        self.assertLessEqual(plan.estimated_gpu_bytes, 56 * 1024)
        for idx in (1, 2):
            self.assertEqual(plan.device_map[f"model.layers.{idx}.self_attn.o_proj"], 0)
            self.assertEqual(plan.device_map[f"model.layers.{idx}.mlp.down_proj"], 0)

        # Tied embed_tokens and lm_head share the exact same device and don't double-count.
        self.assertEqual(
            plan.device_map["model.embed_tokens"], plan.device_map["lm_head"]
        )
        self.assertEqual(plan.device_map["model.embed_tokens"], "cpu")
        est = estimate_model_memory(model)
        self.assertEqual(
            plan.estimated_gpu_bytes
            + plan.estimated_cpu_bytes
            + plan.estimated_disk_bytes,
            est.total_bytes_fp16,
        )

        # Prefix lookup in filter_resident_targets handles coarse layer-level device maps.
        coarse_plan = build_backbone_offload_plan(
            model,
            gpu_budget_bytes=0,
            cpu_budget_bytes=10 * 1024 * 1024,
        )
        coarse_plan = type(coarse_plan)(
            device_map={
                "model.layers.0": 0,
                "model.layers.1": "cpu",
                "model.layers.2": 0,
                "model.layers.3": "disk",
            },
            gpu_resident_modules=["model.layers.0", "model.layers.2"],
            cpu_offloaded_modules=["model.layers.1"],
            disk_offloaded_modules=["model.layers.3"],
            estimated_gpu_bytes=0,
            estimated_cpu_bytes=0,
            estimated_disk_bytes=0,
        )
        report = discover_architecture(model)
        gpu_t, off_t = filter_resident_targets(report.targets, coarse_plan)
        self.assertEqual({t.layer_index for t in gpu_t}, {0, 2})
        self.assertEqual({t.layer_index for t in off_t}, {1, 3})

    def test_shared_expert_stays_gpu_resident_while_routed_experts_offload(
        self,
    ) -> None:
        class _SharedAndRoutedMoEBlock(nn.Module):
            def __init__(self, hidden: int = 16) -> None:
                super().__init__()
                self.self_attn = nn.Module()
                self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
                self.mlp = nn.Module()
                self.mlp.shared_experts = nn.Module()
                self.mlp.shared_experts.down_proj = nn.Linear(
                    hidden * 2, hidden, bias=False
                )
                self.mlp.experts = nn.ModuleList(
                    [nn.Linear(hidden * 2, hidden, bias=False) for _ in range(8)]
                )

        class _ToyMoE(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed_tokens = nn.Embedding(128, 16)
                self.layers = nn.ModuleList([_SharedAndRoutedMoEBlock(16)])

        with torch.device("meta"):
            toy = _ToyMoE()

        plan = build_backbone_offload_plan(
            toy,
            gpu_budget_bytes=4096,
            cpu_budget_bytes=8192,
            offload_routed_experts=True,
            offload_embeddings=True,
            dtype_bytes=2,
            gpu_device=0,
        )
        self.assertEqual(plan.device_map["layers.0.self_attn.o_proj"], 0)
        self.assertEqual(plan.device_map["layers.0.mlp.shared_experts.down_proj"], 0)
        for expert_idx in range(8):
            self.assertIn(
                plan.device_map[f"layers.0.mlp.experts.{expert_idx}"], ("cpu", "disk")
            )
        self.assertIn(plan.device_map["embed_tokens"], ("cpu", "disk"))


class MultimodalSurgeryTests(SeededTestCase):
    def test_discover_projectors_on_tiny_vlm_and_real_meta_vlms(self) -> None:
        vlm = _TinyVLM(vision_dim=12, audio_dim=10, text_dim=16)
        targets = discover_multimodal_projectors(vlm)
        by_path = {t.module_path: t for t in targets}

        # Terminal linear of multi_modal_projector + audio_projector discovered;
        # internal vision_tower.encoder and Llama decoder projections excluded.
        self.assertEqual(
            set(by_path.keys()),
            {"multi_modal_projector.2", "audio_projector"},
        )
        self.assertEqual(by_path["multi_modal_projector.2"].modality, "cross_modal")
        self.assertEqual(by_path["multi_modal_projector.2"].in_features, 16)
        self.assertEqual(by_path["multi_modal_projector.2"].out_features, 16)
        self.assertEqual(by_path["audio_projector"].modality, "audio")
        self.assertEqual(by_path["audio_projector"].in_features, 10)
        self.assertEqual(by_path["audio_projector"].out_features, 16)

        # Text-only Llama has zero multimodal projectors.
        self.assertEqual(discover_multimodal_projectors(vlm.language_model), [])

        # Real transformers 5.18 meta-device VLMs.
        with torch.device("meta"):
            llava = LlavaForConditionalGeneration(
                LlavaConfig(
                    text_config={
                        "hidden_size": 64,
                        "intermediate_size": 128,
                        "num_hidden_layers": 1,
                        "num_attention_heads": 4,
                        "num_key_value_heads": 2,
                        "vocab_size": 256,
                        "bos_token_id": 1,
                        "eos_token_id": 2,
                    },
                    vision_config={
                        "hidden_size": 32,
                        "intermediate_size": 64,
                        "num_hidden_layers": 1,
                        "num_attention_heads": 4,
                    },
                )
            )
            qwen25 = Qwen2_5_VLForConditionalGeneration(
                Qwen2_5_VLConfig(
                    text_config={
                        "hidden_size": 64,
                        "intermediate_size": 128,
                        "num_hidden_layers": 1,
                        "num_attention_heads": 4,
                        "num_key_value_heads": 2,
                        "vocab_size": 256,
                        "bos_token_id": 1,
                        "eos_token_id": 2,
                    },
                    vision_config={
                        "depth": 1,
                        "hidden_size": 32,
                        "intermediate_size": 64,
                        "num_heads": 4,
                        "out_hidden_size": 64,
                    },
                )
            )
            qwen35 = Qwen3_5MoeForConditionalGeneration(
                Qwen3_5MoeConfig(
                    text_config={
                        "hidden_size": 64,
                        "intermediate_size": 128,
                        "moe_intermediate_size": 64,
                        "num_hidden_layers": 1,
                        "num_attention_heads": 4,
                        "num_key_value_heads": 2,
                        "num_experts": 4,
                        "vocab_size": 256,
                        "bos_token_id": 1,
                        "eos_token_id": 2,
                        "layer_types": ["full_attention"],
                    },
                    vision_config={
                        "depth": 1,
                        "hidden_size": 32,
                        "intermediate_size": 64,
                        "num_heads": 4,
                        "out_hidden_size": 64,
                    },
                )
            )
            gemma4 = Gemma4ForConditionalGeneration(
                Gemma4Config(
                    text_config={
                        "hidden_size": 64,
                        "intermediate_size": 128,
                        "num_hidden_layers": 1,
                        "num_attention_heads": 4,
                        "num_key_value_heads": 2,
                        "head_dim": 16,
                        "global_head_dim": 16,
                        "vocab_size": 256,
                        "layer_types": ["full_attention"],
                    },
                    vision_config={
                        "hidden_size": 32,
                        "intermediate_size": 64,
                        "num_hidden_layers": 1,
                        "num_attention_heads": 4,
                        "num_key_value_heads": 2,
                        "head_dim": 8,
                    },
                    audio_config={
                        "hidden_size": 32,
                        "num_hidden_layers": 1,
                        "num_attention_heads": 4,
                        "output_proj_dims": 64,
                    },
                )
            )

        self.assertEqual(
            [t.module_path for t in discover_multimodal_projectors(llava)],
            ["model.multi_modal_projector.linear_2"],
        )
        q25_targets = discover_multimodal_projectors(qwen25)
        self.assertEqual(
            [t.module_path for t in q25_targets], ["model.visual.merger.mlp.2"]
        )
        self.assertEqual(q25_targets[0].modality, "vision")

        q35_targets = discover_multimodal_projectors(qwen35)
        self.assertEqual(
            [t.module_path for t in q35_targets], ["model.visual.merger.linear_fc2"]
        )
        self.assertEqual(q35_targets[0].modality, "vision")

        g4_by_path = {t.module_path: t for t in discover_multimodal_projectors(gemma4)}
        self.assertIn("model.embed_vision.embedding_projection", g4_by_path)
        self.assertEqual(
            g4_by_path["model.embed_vision.embedding_projection"].modality, "vision"
        )
        self.assertIn("model.embed_audio.embedding_projection", g4_by_path)
        self.assertEqual(
            g4_by_path["model.embed_audio.embedding_projection"].modality, "audio"
        )

    def test_capture_activations_2d_3d_and_hook_cleanup_on_error(self) -> None:
        vlm = _TinyVLM(vision_dim=12, audio_dim=10, text_dim=16)
        vlm.train()
        targets = [
            t
            for t in discover_multimodal_projectors(vlm)
            if t.module_path == "multi_modal_projector.2"
        ]

        # 3D batched visual inputs [B=2, T=5, D=12] + 2D packed tokens [T=7, D=12].
        x_3d = torch.randn(2, 5, 12)
        x_2d = torch.randn(7, 12)
        prompts = [
            MultimodalPrompt(text="batched", image=x_3d),
            MultimodalPrompt(text="packed", image=x_2d),
        ]

        acts = capture_projector_activations(
            vlm,
            targets,
            prompts,
            forward_fn=lambda m, p: m(pixel_values=p.image),
        )
        # Training state and forward hooks must be restored cleanly.
        self.assertTrue(vlm.training)
        mod = vlm.get_submodule("multi_modal_projector.2")
        self.assertEqual(len(mod._forward_hooks), 0)

        captured = acts["multi_modal_projector.2"]
        self.assertEqual(tuple(captured.shape), (3, 16))
        with torch.no_grad():
            expected_3d = vlm.multi_modal_projector(x_3d).mean(dim=1)
            expected_2d = vlm.multi_modal_projector(x_2d).mean(dim=0, keepdim=True)
            expected = torch.cat((expected_3d, expected_2d), dim=0)
        torch.testing.assert_close(captured, expected, atol=1e-6, rtol=1e-6)

        # Hooks must still be cleaned up if forward_fn raises mid-pass.
        def _failing_forward(_m: nn.Module, _item: Any) -> None:
            raise RuntimeError("boom")

        with self.assertRaisesRegex(RuntimeError, "boom"):
            capture_projector_activations(
                vlm, targets, prompts, forward_fn=_failing_forward
            )
        self.assertEqual(len(mod._forward_hooks), 0)
        self.assertTrue(vlm.training)

    def test_ablation_erasure_row_norm_preservation_and_bit_exact_restore(self) -> None:
        vlm = _TinyVLM(vision_dim=12, audio_dim=10, text_dim=16).eval()
        targets = [
            t
            for t in discover_multimodal_projectors(vlm)
            if t.module_path == "multi_modal_projector.2"
        ]
        proj = cast(nn.Linear, vlm.get_submodule("multi_modal_projector.2"))
        # Zero row 4 to exercise zero-row safety during row-norm preservation.
        with torch.no_grad():
            proj.weight[4].zero_()
        orig_weight = proj.weight.detach().clone()

        good_inputs = [{"pixel_values": torch.randn(1, 6, 12)} for _ in range(8)]
        bad_inputs = [{"pixel_values": torch.randn(1, 6, 12) + 1.5} for _ in range(8)]

        good_acts = capture_projector_activations(vlm, targets, good_inputs)
        bad_acts = capture_projector_activations(vlm, targets, bad_inputs)
        directions = compute_multimodal_refusal_directions(
            good_acts, bad_acts, normalize=True
        )
        d = directions["multi_modal_projector.2"]
        self.assertAlmostEqual(float(d.norm().item()), 1.0, places=5)

        # 1. Additive orthogonal projection (preserve_row_magnitudes=False) annihilates d.
        report_add, restore_add = apply_projector_ablation(
            vlm, targets, directions, strength=1.0, preserve_row_magnitudes=False
        )
        self.assertEqual(report_add.edited_modules, ["multi_modal_projector.2"])
        self.assertFalse(report_add.preserve_row_magnitudes)
        self.assertAlmostEqual(
            report_add.direction_norms["multi_modal_projector.2"], 1.0, places=5
        )
        with torch.no_grad():
            # d^T @ W_edited == 0 to floating-point precision.
            residual_along_d = (d @ proj.weight).abs().max().item()
            self.assertLess(residual_along_d, 1e-5)
            self.assertGreater((proj.weight - orig_weight).abs().max().item(), 1e-3)

        # Bit-for-bit restoration (0.0 max diff) and idempotency.
        restore_add()
        self.assertEqual((proj.weight - orig_weight).abs().max().item(), 0.0)
        self.assertTrue(torch.equal(proj.weight, orig_weight))
        restore_add()
        self.assertTrue(torch.equal(proj.weight, orig_weight))

        # 2. Row-norm-preserving projection preserves every row's exact L2 norm.
        orig_norms = orig_weight.norm(dim=1)
        report_norm, restore_norm = apply_projector_ablation(
            vlm, targets, directions, strength=1.0, preserve_row_magnitudes=True
        )
        self.assertTrue(report_norm.preserve_row_magnitudes)
        self.assertEqual(report_norm.edited_modules, ["multi_modal_projector.2"])
        with torch.no_grad():
            edited_norms = proj.weight.norm(dim=1)
            torch.testing.assert_close(edited_norms, orig_norms, atol=1e-5, rtol=1e-5)
            # Zero row remains exact zero with no NaNs.
            self.assertTrue(torch.isfinite(proj.weight).all())
            self.assertEqual(proj.weight[4].abs().max().item(), 0.0)
            self.assertGreater((proj.weight - orig_weight).abs().max().item(), 1e-3)

        restore_norm()
        self.assertEqual((proj.weight - orig_weight).abs().max().item(), 0.0)
        self.assertTrue(torch.equal(proj.weight, orig_weight))

        # 3. Cancelled-row safety (direction aligned with an entire row) produces finite weights.
        aligned = torch.zeros(16)
        aligned[2] = 1.0
        _, restore_cancel = apply_projector_ablation(
            vlm,
            targets,
            {"multi_modal_projector.2": aligned},
            strength=1.0,
            preserve_row_magnitudes=True,
        )
        self.assertTrue(torch.isfinite(proj.weight).all())
        torch.testing.assert_close(proj.weight[2], orig_weight[2], atol=1e-6, rtol=1e-6)
        restore_cancel()
        self.assertTrue(torch.equal(proj.weight, orig_weight))

        # Validation guards.
        with self.assertRaises(ValueError):
            compute_multimodal_refusal_directions(good_acts, {})
        empty_acts = capture_projector_activations(vlm, targets, [])
        self.assertEqual(tuple(empty_acts["multi_modal_projector.2"].shape), (0, 16))


class CoTBudgetTests(SeededTestCase):
    def test_plugin_contract_settings_and_subspace_protection(self) -> None:
        cls = load_plugin("heathen.modifiers.cot_budget.CoTBudget", Modifier)
        self.assertIs(cls, CoTBudget)
        cls.validate_contract()
        self.assertIs(cls.get_settings_model(), CoTBudgetSettings)
        self.assertNotIn("__init__", CoTBudget.__dict__)

        # Invalid settings bounds must fail validation.
        with self.assertRaises(ValueError):
            cls.validate_settings({"min_strength": 0.5, "max_strength": -0.5})
        with self.assertRaises(ValueError):
            cls.validate_settings(
                {"layer_start_fraction": 0.8, "layer_end_fraction": 0.3}
            )

        # Verify protect_reasoning_subspace orthogonalizes overthinking direction against
        # hard-reasoning capability directions while preserving the orthogonal component.
        d = 16
        u_reason = torch.zeros(d)
        u_reason[0] = 1.0
        u_overthink = torch.zeros(d)
        u_overthink[1] = 1.0

        concise = 0.02 * torch.randn(12, d)
        # Overthinking shift mixes both reasoning (0.8 * e0) and circular looping (1.0 * e1).
        overthinking = concise + 0.8 * u_reason + 1.0 * u_overthink
        reasoning = torch.randn(12, 1) * u_reason + 1e-4 * torch.randn(12, d)

        unprotected = compute_overthinking_subspace(
            concise, overthinking, reasoning=reasoning, protect_reasoning_subspace=False
        )
        protected = compute_overthinking_subspace(
            concise,
            overthinking,
            reasoning=reasoning,
            protect_reasoning_subspace=True,
            reasoning_subspace_rank=1,
            reasoning_ridge=0.0,
        )
        self.assertEqual(tuple(unprotected.shape), (1, d))
        self.assertEqual(tuple(protected.shape), (1, d))
        # Unprotected direction has strong leakage onto the reasoning axis; protected is orthogonal.
        self.assertGreater(abs(float((unprotected[0] @ u_reason).item())), 0.5)
        self.assertLess(abs(float((protected[0] @ u_reason).item())), 1e-3)
        self.assertGreater(abs(float((protected[0] @ u_overthink).item())), 0.99)

        # Identical distributions yield an empty basis cleanly.
        empty = compute_overthinking_subspace(concise, concise)
        self.assertEqual(tuple(empty.shape), (0, d))

    def test_full_lifecycle_suppress_amplify_row_scales_and_reset(self) -> None:
        ctx, model = _make_tiny_context(num_layers=4)
        # Shape: [N, L+1=5, D=16]
        concise_res = torch.randn(8, 5, 16) * 0.2
        overthink_shift = torch.zeros(16)
        overthink_shift[3] = 2.0
        overthink_shift[7] = -1.5
        overthink_res = concise_res + overthink_shift
        reasoning_res = torch.randn(8, 5, 16) * 0.2

        settings = CoTBudgetSettings(
            layer_start_fraction=0.25,
            layer_end_fraction=0.75,
            min_strength=-1.2,
            max_strength=0.8,
            preserve_row_magnitudes=False,
            protect_reasoning_subspace=True,
        )
        modifier = CoTBudget(ctx._settings, settings)
        self.assertTrue(modifier.reproducible)
        self.assertIs(modifier.parameters_class, CoTBudgetParameters)

        with (
            patch.object(
                model,
                "get_residuals_batched",
                side_effect=[concise_res, overthink_res, reasoning_res],
            ),
            patch("heathen.modifiers.cot_budget.print"),
        ):
            modifier.init(ctx)

        ids = torch.tensor([[1, 4, 7, 11]])
        x_mlp = torch.randn(5, 24)
        layer2_mlp = cast(Linear, model.get_layer_modules(2)["mlp.down_proj"][0])
        layer0_mlp = cast(Linear, model.get_layer_modules(0)["mlp.down_proj"][0])
        d_layer2 = modifier.directions[3][0]  # slot = layer_index + 1 = 3
        self.assertAlmostEqual(float(d_layer2.norm().item()), 1.0, places=5)

        with torch.no_grad():
            stock_logits = model.model(ids).logits.clone()
            stock_out = layer2_mlp(x_mlp).clone()
            base_bias = cast(Tensor, cast(nn.Linear, layer2_mlp.base_layer).bias)
            stock_proj = (stock_out - base_bias) @ d_layer2

            # 1. Suppress mode (strength = -1.0) on layers 1..2 eliminates d_layer2.
            suppress_params = CoTBudgetParameters(
                strength=-1.0,
                layer_start=1,
                layer_end=2,
                component_scales={"attn.o_proj": 1.0, "mlp.down_proj": 1.0},
            )
            modifier.modify_model(ctx, suppress_params)
            suppressed_out = layer2_mlp(x_mlp)
            suppressed_proj = (suppressed_out - base_bias) @ d_layer2
            self.assertLess(suppressed_proj.abs().max().item(), 1e-5)
            # Layer 0 is outside [1, 2] and must remain untouched.
            self.assertFalse(layer0_mlp.get_delta_weight("default").any())

            # 2. Amplify mode (strength = +0.75) amplifies projection along d_layer2 by 1.75x.
            amplify_params = CoTBudgetParameters(
                strength=0.75,
                layer_start=1,
                layer_end=2,
                component_scales={"attn.o_proj": 1.0, "mlp.down_proj": 1.0},
            )
            modifier.modify_model(ctx, amplify_params)
            amplified_out = layer2_mlp(x_mlp)
            amplified_proj = (amplified_out - base_bias) @ d_layer2
            torch.testing.assert_close(
                amplified_proj, 1.75 * stock_proj, atol=1e-5, rtol=1e-5
            )
            self.assertGreater(
                (model.model(ids).logits - stock_logits).abs().max().item(), 1e-4
            )

            # 3. Clean reset restores bit-for-bit stock logits and zero row scales.
            modifier.reset_model(ctx)
            self.assertTrue(torch.equal(model.model(ids).logits, stock_logits))
            self.assertFalse(model.get_active_row_scales())

        # 4. Optuna suggest_parameters + JSON serialization + presentation dict.
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=3))
        suggested = modifier.suggest_parameters(ctx, study.ask())
        self.assertGreaterEqual(suggested.strength, settings.min_strength)
        self.assertLessEqual(suggested.strength, settings.max_strength)
        self.assertLessEqual(suggested.layer_start, suggested.layer_end)
        self.assertEqual(
            set(suggested.component_scales.keys()),
            {"attn.o_proj", "mlp.down_proj"},
        )
        roundtrip = CoTBudgetParameters.from_dict(
            json.loads(json.dumps(suggested.to_dict()))
        )
        self.assertEqual(roundtrip, suggested)
        self.assertIn("cot.strength", suggested.to_presentation_dict())
        modifier.modify_model(ctx, suggested)
        modifier.reset_model(ctx)

    def test_row_scale_parity_and_cot_onset_harvest_mode(self) -> None:
        ctx, model = _make_tiny_context(num_layers=2)
        concise_res = torch.randn(6, 3, 16)
        overthink_res = concise_res + 0.9

        settings = CoTBudgetSettings(
            layer_start_fraction=0.0,
            layer_end_fraction=1.0,
            preserve_row_magnitudes=True,
            protect_reasoning_subspace=False,
            use_cot_onset_harvest=True,
        )
        modifier = CoTBudget(ctx._settings, settings)

        dummy_span = OnsetSpan(
            prompt_index=0,
            token_index=4,
            char_offset=10,
            matched_marker="wait,",
            in_cot=True,
            strategy="marker",
            preview="<think>Wait, let me double check",
        )
        fake_concise = HarvestResult(
            residuals=concise_res, spans=[dummy_span] * 6, cot_detected_count=0
        )
        fake_over = HarvestResult(
            residuals=overthink_res, spans=[dummy_span] * 6, cot_detected_count=6
        )

        with (
            patch(
                "heathen.modifiers.cot_budget.harvest_onset_activations",
                side_effect=[fake_concise, fake_over],
            ) as mock_harvest,
            patch("heathen.modifiers.cot_budget.print"),
        ):
            modifier.init(ctx)

        self.assertEqual(mock_harvest.call_count, 2)
        ids = torch.tensor([[2, 5, 8, 12]])
        x_mlp = torch.randn(4, 24)
        layer1_mlp = cast(Linear, model.get_layer_modules(1)["mlp.down_proj"][0])
        base = cast(nn.Linear, layer1_mlp.base_layer)
        d = modifier.directions[2][0]

        with torch.no_grad():
            stock_logits = model.model(ids).logits.clone()
            # Suppress with preserve_row_magnitudes=True uses model.set_row_scale.
            modifier.modify_model(
                ctx,
                CoTBudgetParameters(
                    strength=-0.8,
                    layer_start=1,
                    layer_end=1,
                    component_scales={"attn.o_proj": 1.0, "mlp.down_proj": 1.0},
                ),
            )
            active_scales = model.get_active_row_scales()
            self.assertTrue(active_scales)
            w = base.weight
            target_w = nn.functional.normalize(
                w - 0.8 * torch.outer(d, d @ w), dim=1
            ) * w.norm(dim=1, keepdim=True)
            actual = layer1_mlp(x_mlp)
            expected = nn.functional.linear(x_mlp, target_w, base.bias)
            self.assertLess((actual - expected).abs().max().item(), 1e-5)

            # Amplify with preserve_row_magnitudes=True also matches exact row-norm target.
            modifier.modify_model(
                ctx,
                CoTBudgetParameters(
                    strength=0.5,
                    layer_start=1,
                    layer_end=1,
                    component_scales={"attn.o_proj": 1.0, "mlp.down_proj": 1.0},
                ),
            )
            target_amp = nn.functional.normalize(
                w + 0.5 * torch.outer(d, d @ w), dim=1
            ) * w.norm(dim=1, keepdim=True)
            actual_amp = layer1_mlp(x_mlp)
            expected_amp = nn.functional.linear(x_mlp, target_amp, base.bias)
            self.assertLess((actual_amp - expected_amp).abs().max().item(), 1e-5)

            # Reset restores exact stock logits and clears managed row scales.
            modifier.reset_model(ctx)
            self.assertTrue(torch.equal(model.model(ids).logits, stock_logits))
            self.assertFalse(model.get_active_row_scales())

            # Zero strength acts as an exact no-op identity.
            modifier.modify_model(
                ctx,
                CoTBudgetParameters(strength=0.0, layer_start=0, layer_end=1),
            )
            self.assertTrue(torch.equal(model.model(ids).logits, stock_logits))
            self.assertFalse(model.get_active_row_scales())

    def test_dataset_specification_prompts_and_multirank_subspace(self) -> None:
        ctx, model = _make_tiny_context(num_layers=2)
        concise_res = torch.randn(10, 3, 16) * 0.2
        overthink_res = concise_res + torch.randn(10, 3, 16) * 0.5 + 0.6

        spec = SingleDatasetSpecification(
            dataset="fake/ds", split="train", column="text"
        )
        settings = CoTBudgetSettings(
            concise_prompts=spec,
            overthinking_prompts=spec,
            reasoning_prompts=None,
            subspace_rank=2,
            protect_reasoning_subspace=True,
            preserve_row_magnitudes=False,
        )
        modifier = CoTBudget(ctx._settings, settings)
        self.assertEqual(len(modifier.get_dataset_specifications()), 2)

        prompts = [Prompt(system="", user="hi")]
        with (
            patch.object(ctx, "load_prompts", return_value=prompts) as mock_load,
            patch.object(
                model,
                "get_residuals_batched",
                side_effect=[concise_res, overthink_res],
            ),
            patch("heathen.modifiers.cot_budget.print"),
        ):
            modifier.init(ctx)

        self.assertEqual(mock_load.call_count, 2)
        self.assertEqual(modifier.lora_rank, 2)
        self.assertEqual(modifier.directions[1].shape[0], 2)
        # Orthonormal rows of rank-2 overthinking subspace.
        gram = modifier.directions[1] @ modifier.directions[1].T
        torch.testing.assert_close(gram, torch.eye(2), atol=1e-5, rtol=1e-5)

        modifier.modify_model(
            ctx, CoTBudgetParameters(strength=-0.6, layer_start=0, layer_end=1)
        )
        modifier.reset_model(ctx)


if __name__ == "__main__":
    unittest.main()
