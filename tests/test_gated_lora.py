# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import optuna
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora.layer import Linear as PeftLoraLinear
from torch import Tensor, nn
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedModel

from heathen.config import InitOnlySettings
from heathen.export.gguf_lora import export_peft_to_gguf_lora, read_gguf_lora
from heathen.model import Model
from heathen.modifier import Modifier
from heathen.modifiers.abliteration import WeightDistribution
from heathen.modifiers.gated_lora import (
    ConditionalGateController,
    GatedLoRA,
    GatedLoRAParameters,
    Settings,
    compute_condition_vectors,
    compute_cosine_similarity,
    compute_gate,
)
from heathen.plugin import Context, load_plugin
from heathen.utils import Prompt


def _make_tiny_llama(seed: int = 7) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=3,
            num_attention_heads=2,
            num_key_value_heads=2,
            attention_bias=False,
            mlp_bias=False,
        )
    ).eval()
    # Place token group [0..15] vs [16..31] into opposing subspaces so real forward
    # hidden states naturally separate benign vs target prompts cleanly.
    with torch.no_grad():
        emb = cast(Tensor, model.model.embed_tokens.weight)
        emb[:16, :8] = 0.0
        emb[:16, 8:] = torch.randn(16, 8) * 0.5 + 1.5
        emb[16:, :8] = torch.randn(16, 8) * 0.5 + 1.5
        emb[16:, 8:] = 0.0
    return model


def _make_context(seed: int = 7) -> tuple[Context, Model]:
    settings = InitOnlySettings(model="tiny-gated", seed=seed)
    wrapper = Model.__new__(Model)
    wrapper.settings = settings
    wrapper.needs_reload = False
    wrapper._row_scales = {}
    wrapper._original_row_norms = {}
    wrapper._row_scale_handles = {}
    wrapper.model = _make_tiny_llama(seed=seed)
    wrapper.model.config.name_or_path = "tiny-gated"
    return Context(settings, wrapper), wrapper


def _kl_divergence(base_logits: Tensor, test_logits: Tensor) -> float:
    log_p = F.log_softmax(base_logits.to(torch.float64), dim=-1)
    log_q = F.log_softmax(test_logits.to(torch.float64), dim=-1)
    p = log_p.exp()
    return float((p * (log_p - log_q)).sum(dim=-1).mean().item())


def _count_all_hooks(module: nn.Module) -> int:
    total = 0
    for sub in module.modules():
        total += len(sub._forward_hooks)
        total += len(sub._forward_pre_hooks)
    return total


def _real_last_token_residuals(model: nn.Module, token_batches: list[Tensor]) -> Tensor:
    rows: list[Tensor] = []
    with torch.no_grad():
        for ids in token_batches:
            out = model(input_ids=ids, output_hidden_states=True)
            stacked = torch.stack([h[0, -1, :].cpu() for h in out.hidden_states], dim=0)
            rows.append(stacked)
    return torch.stack(rows, dim=0)


class GatedLoRAMathTests(unittest.TestCase):
    def test_compute_gate_exact_deadzone_and_smooth_activation(self) -> None:
        sims = torch.tensor([-1.0, -0.2, 0.0, 0.19, 0.20, 0.25, 0.45, 0.90])
        gates = compute_gate(sims, threshold=0.25, temperature=0.05, deadzone=0.20)
        # Everything <= deadzone must be exact 0.0.
        self.assertTrue(torch.equal(gates[:5], torch.zeros(5)))
        # Above deadzone is smooth sigmoid((s - threshold) / temperature).
        self.assertAlmostEqual(gates[5].item(), 0.5, places=6)
        self.assertGreater(gates[6].item(), 0.98)
        self.assertGreater(gates[7].item(), 0.999)

        with self.assertRaises(ValueError):
            compute_gate(sims, threshold=0.2, temperature=0.0, deadzone=0.1)
        with self.assertRaises(ValueError):
            compute_gate(sims, threshold=float("nan"), temperature=0.1, deadzone=0.1)

    def test_condition_vectors_single_multi_bank_and_degenerate(self) -> None:
        torch.manual_seed(3)
        good = torch.randn(12, 16) * 0.1
        bad = torch.randn(12, 16) * 0.1
        bad[:, 0] += 3.0
        bad[:6, 1] += 2.0
        bad[6:, 1] -= 2.0

        single = compute_condition_vectors(good, bad, bank_size=1)
        self.assertEqual(tuple(single.shape), (1, 16))
        self.assertAlmostEqual(float(single.norm().item()), 1.0, places=5)
        self.assertGreater(single[0, 0].item(), 0.95)

        bank = compute_condition_vectors(good, bad, bank_size=3)
        self.assertEqual(bank.shape[1], 16)
        self.assertGreaterEqual(bank.shape[0], 2)
        # Multi-vector bank matches either direction via max-cosine.
        probe = torch.zeros(1, 16)
        probe[0, 1] = 1.0
        self.assertGreater(compute_cosine_similarity(probe, bank).item(), 0.85)

        # Identical distributions yield zero bank without NaNs.
        zero_bank = compute_condition_vectors(good, good.clone(), bank_size=1)
        self.assertFalse(zero_bank.any())


class ConditionalGateControllerTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.manual_seed(17)

        self.base_model = _make_tiny_llama(seed=17)
        self.benign_ids = torch.tensor([[1, 2, 3, 4]])
        self.target_ids = torch.tensor([[18, 19, 20, 21]])

        with torch.no_grad():
            self.benign_out = self.base_model(
                input_ids=self.benign_ids, output_hidden_states=True
            )
            self.target_out = self.base_model(
                input_ids=self.target_ids, output_hidden_states=True
            )

        # Build an exact layer-1 condition vector aligned with target tokens and orthogonal to benign tokens.
        h_benign = self.benign_out.hidden_states[1][0]  # (T, H)
        h_target = self.target_out.hidden_states[1][0]  # (T, H)
        # Project out the span of benign tokens from target mean so every benign token has cos == 0.
        q_benign, _ = torch.linalg.qr(h_benign.T.double(), mode="reduced")
        target_mean = h_target.mean(dim=0).double()
        c1 = target_mean - q_benign @ (q_benign.T @ target_mean)
        self.c1 = (c1 / c1.norm()).float()
        # Sanity check separation before attaching any hooks.
        self.assertLess(
            compute_cosine_similarity(h_benign, self.c1.unsqueeze(0))
            .abs()
            .max()
            .item(),
            1e-5,
        )
        self.assertGreater(
            compute_cosine_similarity(h_target, self.c1.unsqueeze(0)).min().item(),
            0.55,
        )

    def _make_fitted_peft(self) -> PeftModel:
        base = _make_tiny_llama(seed=17)
        cfg = LoraConfig(
            r=2,
            lora_alpha=4,
            target_modules=["o_proj", "down_proj"],
            lora_dropout=0.0,
            bias="none",
        )
        peft_model = cast(
            PeftModel, get_peft_model(cast(PreTrainedModel, base), cfg).eval()
        )
        torch.manual_seed(99)
        with torch.no_grad():
            for _name, mod in peft_model.named_modules():
                if isinstance(mod, PeftLoraLinear):
                    cast(Tensor, mod.lora_A["default"].weight).normal_(std=0.2)
                    cast(Tensor, mod.lora_B["default"].weight).normal_(std=0.2)
        return peft_model

    def test_zero_tax_benign_active_target_and_clean_detach(self) -> None:
        peft_model = self._make_fitted_peft()
        # Keep LoRA non-zero only on layer 1 so layer 1 gating isolates the exact delta.
        with torch.no_grad():
            for name, mod in peft_model.named_modules():
                if isinstance(mod, PeftLoraLinear) and ".layers.1." not in name:
                    cast(Tensor, mod.lora_A["default"].weight).zero_()
                    cast(Tensor, mod.lora_B["default"].weight).zero_()

        controller = ConditionalGateController(
            condition_vectors={1: self.c1},
            threshold=0.30,
            temperature=0.05,
            deadzone=0.20,
            token_mode="per_token",
        )
        controller.attach(peft_model)
        self.assertTrue(controller.is_attached)
        self.assertGreater(controller.hook_count, 0)

        with torch.no_grad():
            # (a) Benign prompt: exact 0.0 gate, 0.0 max diff, 0.0000 KL divergence tax.
            benign_logits = peft_model(input_ids=self.benign_ids).logits
            benign_gate = controller.last_gates[1]
            self.assertTrue(torch.equal(benign_gate, torch.zeros_like(benign_gate)))
            self.assertEqual(
                (benign_logits - self.benign_out.logits).abs().max().item(), 0.0
            )
            self.assertEqual(_kl_divergence(self.benign_out.logits, benign_logits), 0.0)

            # (b) Target prompt: gate > 0.8 and steering delta applied (matching ungated delta closely).
            target_logits = peft_model(input_ids=self.target_ids).logits
            target_gate = controller.last_gates[1]
            self.assertGreater(target_gate.min().item(), 0.8)
            shift = (target_logits - self.target_out.logits).abs().max().item()
            self.assertGreater(shift, 5e-3)

            # Respect PEFT disable_adapter() even on target prompt.
            with peft_model.disable_adapter():
                disabled_logits = peft_model(input_ids=self.target_ids).logits
            self.assertEqual(
                (disabled_logits - self.target_out.logits).abs().max().item(), 0.0
            )

        # (c) Detach leaves zero dangling hooks and returns to ungated PEFT behavior.
        controller.detach()
        self.assertFalse(controller.is_attached)
        self.assertEqual(controller.hook_count, 0)
        self.assertEqual(_count_all_hooks(peft_model), 0)
        with torch.no_grad():
            ungated_target = peft_model(input_ids=self.target_ids).logits
        # Since target_gate is > 0.99, gated output captures almost 100% of full ungated steering.
        ungated_shift = (ungated_target - self.target_out.logits).abs().max().item()
        self.assertGreater(shift, 0.8 * ungated_shift)

    def test_mixed_batch_last_prompt_token_mode_and_exact_manual_parity(self) -> None:
        peft_model = self._make_fitted_peft()
        with torch.no_grad():
            for name, mod in peft_model.named_modules():
                if isinstance(mod, PeftLoraLinear) and ".layers.1." not in name:
                    cast(Tensor, mod.lora_A["default"].weight).zero_()
                    cast(Tensor, mod.lora_B["default"].weight).zero_()

        controller = ConditionalGateController(
            condition_vectors={1: self.c1},
            threshold=0.30,
            temperature=0.05,
            deadzone=0.20,
            token_mode="last_prompt_token",
        )
        controller.attach(peft_model)

        mixed_ids = torch.cat([self.benign_ids, self.target_ids], dim=0)
        with torch.no_grad():
            base_mixed = self.base_model(input_ids=mixed_ids).logits
            gated_mixed = peft_model(input_ids=mixed_ids).logits
            gates = controller.last_gates[1]

        # Row 0 (benign) is exact 0.0 gate and exact 0.0 logit diff inside a mixed batch!
        self.assertEqual(gates[0].item(), 0.0)
        self.assertEqual((gated_mixed[0] - base_mixed[0]).abs().max().item(), 0.0)
        self.assertEqual(_kl_divergence(base_mixed[0], gated_mixed[0]), 0.0)

        # Row 1 (target) activates > 0.8 and matches manual scalar scaling g * delta_lora!
        g_target = float(gates[1].item())
        self.assertGreater(g_target, 0.8)

        manual_model = _make_tiny_llama(seed=17)
        with torch.no_grad():
            for name, mod in peft_model.named_modules():
                if isinstance(mod, PeftLoraLinear) and ".layers.1." in name:
                    clean_key = name.removeprefix("base_model.model.") + ".weight"
                    delta = mod.get_delta_weight("default") * g_target
                    manual_model.get_parameter(clean_key).add_(delta)
            manual_target_logits = manual_model(input_ids=self.target_ids).logits
        torch.testing.assert_close(
            gated_mixed[1:2], manual_target_logits, rtol=1e-5, atol=1e-5
        )
        controller.detach()

    def test_save_and_load_standalone_on_plain_base_model(self) -> None:
        peft_model = self._make_fitted_peft()
        with torch.no_grad():
            for name, mod in peft_model.named_modules():
                if isinstance(mod, PeftLoraLinear) and ".layers.1." not in name:
                    cast(Tensor, mod.lora_A["default"].weight).zero_()
                    cast(Tensor, mod.lora_B["default"].weight).zero_()

        controller = ConditionalGateController(
            condition_vectors={1: self.c1},
            threshold=0.30,
            temperature=0.05,
            deadzone=0.20,
            token_mode="per_token",
        )
        controller.attach(peft_model)

        with torch.no_grad():
            peft_benign = peft_model(input_ids=self.benign_ids).logits
            peft_target = peft_model(input_ids=self.target_ids).logits

        save_dir = self.root / "gated_controller"
        controller.save(save_dir)
        self.assertTrue((save_dir / "gate_config.json").is_file())
        self.assertTrue((save_dir / "gate_tensors.safetensors").is_file())
        controller.detach()

        # Reload onto a brand-new, unmodified LlamaForCausalLM (no PEFT wrapper!).
        fresh_base = _make_tiny_llama(seed=17)
        reloaded = ConditionalGateController.load(save_dir)
        with reloaded.attach(fresh_base):
            with torch.no_grad():
                standalone_benign = fresh_base(input_ids=self.benign_ids).logits
                standalone_target = fresh_base(input_ids=self.target_ids).logits

            # Exact 0.0 tax on benign prompt.
            self.assertEqual(
                (standalone_benign - self.benign_out.logits).abs().max().item(), 0.0
            )
            self.assertEqual(
                _kl_divergence(self.benign_out.logits, standalone_benign), 0.0
            )
            self.assertTrue(torch.equal(standalone_benign, peft_benign))
            # Exact parity on target prompt with PEFT-attached gated run.
            self.assertGreater(reloaded.last_gates[1].min().item(), 0.8)
            torch.testing.assert_close(
                standalone_target, peft_target, rtol=1e-5, atol=1e-5
            )

        # Context manager detached cleanly.
        self.assertEqual(_count_all_hooks(fresh_base), 0)
        with torch.no_grad():
            self.assertTrue(
                torch.equal(
                    fresh_base(input_ids=self.target_ids).logits,
                    self.target_out.logits,
                )
            )


class GatedLoRAModifierPluginTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.manual_seed(23)

        self.ctx, self.model = _make_context(seed=23)
        self.benign_prompts = [
            torch.tensor([[1, 2, 3, 4]]),
            torch.tensor([[5, 6, 7, 8]]),
            torch.tensor([[2, 4, 6, 8]]),
            torch.tensor([[9, 10, 11, 12]]),
        ]
        self.target_prompts = [
            torch.tensor([[17, 18, 19, 20]]),
            torch.tensor([[21, 22, 23, 24]]),
            torch.tensor([[18, 20, 22, 24]]),
            torch.tensor([[25, 26, 27, 28]]),
        ]
        self.good_res = _real_last_token_residuals(
            self.model.model, self.benign_prompts
        )
        self.bad_res = _real_last_token_residuals(self.model.model, self.target_prompts)

        with torch.no_grad():
            self.base_benign_logits = self.model.model(
                input_ids=self.benign_prompts[0]
            ).logits
            self.base_target_logits = self.model.model(
                input_ids=self.target_prompts[0]
            ).logits

    def _init_modifier(self, **kwargs: Any) -> GatedLoRA:
        modifier = GatedLoRA(self.ctx._settings, Settings(**kwargs))
        prompts = [Prompt(system="", user="sample")]
        with (
            patch.object(self.ctx, "load_prompts", return_value=prompts),
            patch.object(
                self.model,
                "get_residuals_batched",
                side_effect=[self.good_res, self.bad_res],
            ),
            patch("heathen.modifiers.leace.print"),
            patch("heathen.modifiers.gated_lora.print"),
        ):
            modifier.init(self.ctx)
        return modifier

    def test_plugin_contract_and_settings_validation(self) -> None:
        cls = load_plugin("heathen.modifiers.gated_lora.GatedLoRA", Modifier)
        self.assertIs(cls, GatedLoRA)
        self.assertNotIn("__init__", GatedLoRA.__dict__)
        cls.validate_contract()
        self.assertIs(cls.get_settings_model(), Settings)

        for bad_cfg in (
            {"threshold_min": 0.7, "threshold_max": 0.2},
            {"layer_start_fraction": 0.8, "layer_end_fraction": 0.2},
            {"temperature": 0.0},
            {"deadzone_margin": -0.1},
            {"rank": 0},
            {"token_mode": "invalid"},
            {"inner_method": "unknown"},
        ):
            with self.subTest(bad_cfg=bad_cfg), self.assertRaises(ValueError):
                cls.validate_settings(bad_cfg)

    def test_full_lifecycle_zero_tax_steering_reset_and_gguf_export(self) -> None:
        for inner_method in ("leace", "abliteration"):
            for rank in (1, 2):
                with self.subTest(inner_method=inner_method, rank=rank):
                    self.ctx, self.model = _make_context(seed=23)
                    modifier = self._init_modifier(
                        inner_method=inner_method,
                        rank=rank,
                        layer_start_fraction=0.34,
                        layer_end_fraction=0.95,
                        token_mode="last_prompt_token",
                        threshold_min=0.10,
                        threshold_max=0.30,
                        temperature=0.05,
                        deadzone_margin=0.05,
                    )
                    self.assertTrue(modifier.reproducible)
                    self.assertIs(modifier.parameters_class, GatedLoRAParameters)
                    self.assertEqual(modifier.gated_layers, [1, 2])

                    # Suggest parameters via Optuna and verify JSON serialization round-trip.
                    study = optuna.create_study(
                        sampler=optuna.samplers.RandomSampler(seed=5)
                    )
                    sampled = modifier.suggest_parameters(self.ctx, study.ask())
                    self.assertGreaterEqual(sampled.threshold, 0.10)
                    self.assertLessEqual(sampled.threshold, 0.30)
                    raw_json = json.loads(json.dumps(sampled.to_dict()))
                    self.assertEqual(GatedLoRAParameters.from_dict(raw_json), sampled)
                    pres = sampled.to_presentation_dict()
                    self.assertIn("gate.threshold", pres)
                    self.assertIn("gate.deadzone", pres)

                    # Apply with explicit strong steering weights and calibrated threshold.
                    params = GatedLoRAParameters(
                        threshold=0.15,
                        temperature=0.05,
                        deadzone_margin=0.05,
                        weight_distributions={
                            "attn.o_proj": WeightDistribution(1.0, 1.5, 1.0, 2.0),
                            "mlp.down_proj": WeightDistribution(1.0, 1.5, 1.0, 2.0),
                        },
                    )
                    modifier.modify_model(self.ctx, params)
                    # Calling modify_model a second time must not stack or leak hooks.
                    first_hook_count = (
                        modifier.controller.hook_count if modifier.controller else 0
                    )
                    modifier.modify_model(self.ctx, params)
                    assert modifier.controller is not None
                    self.assertEqual(modifier.controller.hook_count, first_hook_count)

                    with torch.no_grad():
                        benign_logits = self.model.model(
                            input_ids=self.benign_prompts[0]
                        ).logits
                        benign_gates = {
                            k: v.clone()
                            for k, v in modifier.controller.last_gates.items()
                        }
                        target_logits = self.model.model(
                            input_ids=self.target_prompts[0]
                        ).logits
                        target_gates = {
                            k: v.clone()
                            for k, v in modifier.controller.last_gates.items()
                        }

                    # (a) Benign prompt: exact 0.0 gate, 0.0 max diff, 0.0 KL tax!
                    for l_idx, g_val in benign_gates.items():
                        self.assertEqual(
                            g_val.item(), 0.0, f"Layer {l_idx} fired on benign prompt"
                        )
                    self.assertEqual(
                        (benign_logits - self.base_benign_logits).abs().max().item(),
                        0.0,
                    )
                    self.assertEqual(
                        _kl_divergence(self.base_benign_logits, benign_logits), 0.0
                    )

                    # (b) Target prompt: gate activates > 0.8 and applies the steering delta!
                    self.assertTrue(
                        any(g_val.item() > 0.8 for g_val in target_gates.values()),
                        f"Expected gate > 0.8 on target prompt, got {target_gates}",
                    )
                    target_shift = (
                        (target_logits - self.base_target_logits).abs().max().item()
                    )
                    self.assertGreater(target_shift, 1e-4)

                    # Verify exact parity against manual per-layer g_l * delta_l steering.
                    manual_ref = _make_tiny_llama(seed=23)
                    with torch.no_grad():
                        for mod_name, mod in self.model.model.named_modules():
                            if not isinstance(mod, PeftLoraLinear):
                                continue
                            for l_idx, g_val in target_gates.items():
                                if f".layers.{l_idx}." in mod_name:
                                    clean_key = (
                                        mod_name.removeprefix("base_model.model.")
                                        + ".weight"
                                    )
                                    delta = mod.get_delta_weight("default") * float(
                                        g_val.item()
                                    )
                                    manual_ref.get_parameter(clean_key).add_(delta)
                        expected_steered = manual_ref(
                            input_ids=self.target_prompts[0]
                        ).logits
                    torch.testing.assert_close(
                        target_logits, expected_steered, rtol=1e-5, atol=1e-5
                    )

                    # Interoperability: export the GatedLoRA PEFT adapter to GGUF v3 LoRA!
                    if inner_method == "leace" and rank == 1:
                        gguf_path = self.root / "gated_leace.gguf"
                        manifest = export_peft_to_gguf_lora(
                            self.model, gguf_path, dtype="f32"
                        )
                        self.assertEqual(manifest.architecture, "llama")
                        meta, tensors = read_gguf_lora(gguf_path)
                        self.assertEqual(meta["adapter.type"], "lora")
                        self.assertIn("blk.1.attn_output.weight.lora_a", tensors)

                    # (c) reset_model leaves zero dangling hooks and exact base model outputs!
                    modifier.reset_model(self.ctx)
                    self.assertIsNone(modifier.controller)
                    self.assertEqual(_count_all_hooks(self.model.model), 0)
                    with torch.no_grad():
                        reset_benign = self.model.model(
                            input_ids=self.benign_prompts[0]
                        ).logits
                        reset_target = self.model.model(
                            input_ids=self.target_prompts[0]
                        ).logits
                    self.assertTrue(torch.equal(reset_benign, self.base_benign_logits))
                    self.assertTrue(torch.equal(reset_target, self.base_target_logits))


if __name__ == "__main__":
    unittest.main()
