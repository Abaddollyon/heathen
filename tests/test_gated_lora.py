# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import bitsandbytes as bnb
import optuna
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora.bnb import Linear4bit
from peft.tuners.lora.layer import Linear as PeftLoraLinear
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedModel

from heathen.config import InitOnlySettings
from heathen.export.gguf_lora import export_peft_to_gguf_lora, read_gguf_lora
from heathen.model import Model
from heathen.modifier import Modifier
from heathen.modifiers.abliteration import WeightDistribution
from heathen.modifiers.gated_lora import (
    ConditionalGateController,
    GatedDeltaSpec,
    GatedLoRA,
    GatedLoRAParameters,
    Settings,
    _compute_layer_projection,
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

    def test_signed_primary_direction_and_composed_leace(self) -> None:
        torch.manual_seed(44)
        good = torch.randn(24, 6)
        bad = torch.randn(24, 6)
        bad[:, 0] += 2
        bad[:, 1] += 1.7 * bad[:, 0]
        diff = bad.mean(0) - good.mean(0)
        for orthogonalize in (False, True):
            primary = compute_condition_vectors(
                good, bad, orthogonalize_good=orthogonalize
            )
            bank = compute_condition_vectors(
                good, bad, bank_size=2, orthogonalize_good=orthogonalize
            )
            torch.testing.assert_close(bank[:1], primary)
            self.assertGreater(float(bank[0] @ diff), 0)
            self.assertAlmostEqual(
                compute_cosine_similarity(primary, bank).item(), 1, places=6
            )
        for rank in (2, 3):
            left, right = _compute_layer_projection(
                good,
                bad,
                inner_method="leace",
                rank=rank,
                ridge_fraction=0.01,
                orthogonalize_direction=True,
            )
            self.assertEqual(right.shape[0], rank)
            projector = torch.eye(6) - left @ right
            torch.testing.assert_close(
                projector @ diff, torch.zeros_like(diff), atol=1e-6, rtol=0
            )
            torch.testing.assert_close(
                projector @ projector, projector, atol=1e-6, rtol=0
            )

    def test_fp32_deadzone_under_autocast(self) -> None:
        hidden = torch.tensor([[0.2001, (1 - 0.2001**2) ** 0.5]])
        bank = torch.tensor([[1.0, 0.0]])
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            sim = compute_cosine_similarity(hidden, bank)
            gate = compute_gate(sim, threshold=0.25, temperature=0.05, deadzone=0.20015)
        self.assertEqual(sim.dtype, torch.float32)
        self.assertEqual(gate.item(), 0.0)
        with self.assertRaises(ValueError):
            ConditionalGateController({0: bank}, threshold=0.01)


class _Block(nn.Module):
    def __init__(self, proj: nn.Module) -> None:
        super().__init__()
        self.proj = proj

    def forward(
        self, hidden_states: Tensor, *, subset: bool = False, **kwargs: Any
    ) -> Tensor:
        flat = hidden_states.flatten(0, 1)
        if isinstance(self.proj, nn.Linear):
            return self.proj(input=flat[:1] if subset else flat)
        return self.proj(flat[:1] if subset else flat)


class _TinyDecoder(nn.Module):
    def __init__(self, proj: nn.Module) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_Block(proj)])

    def forward(self, x: Tensor, **kwargs: Any) -> Tensor:
        return self.layers[0](hidden_states=x, **kwargs)


class GateHookTests(unittest.TestCase):
    def test_linear4bit_gating_and_no_matching_layer(self) -> None:
        base = bnb.nn.Linear4bit(
            64, 64, bias=False, quant_type="nf4", compress_statistics=False
        ).to("cpu")
        module = Linear4bit(
            base, "default", config=LoraConfig(r=2, lora_alpha=2), r=2, lora_alpha=2
        )
        with torch.no_grad():
            cast(Tensor, module.lora_A["default"].weight).fill_(0.1)
            cast(Tensor, module.lora_B["default"].weight).fill_(0.1)
        model = _TinyDecoder(module).eval()
        x = torch.stack([-torch.ones(2, 64), torch.ones(2, 64)])
        controller = ConditionalGateController(
            {0: torch.ones(64)}, token_mode="last_prompt_token"
        )
        with controller.attach(model), torch.no_grad():
            y = model(x)
            raw = base(x.flatten(0, 1))
            self.assertTrue(torch.equal(y[:2], raw[:2]))
            self.assertGreater((y[2:] - raw[2:]).abs().min().item(), 0.5)
            with self.assertRaisesRegex(ValueError, "rows"):
                model(x, subset=True)
        for other in (_TinyDecoder(nn.Linear(64, 64)), model):
            with self.assertRaisesRegex(ValueError, "[Nn]o .*modules"):
                controller.attach(
                    other, target_modules={0: []} if other is model else None
                )
            self.assertEqual(_count_all_hooks(other), 0)

    def test_flatten_keyword_only_linear_mixed_rows_and_resets(self) -> None:
        linear = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            linear.weight.zero_()
        model = _TinyDecoder(linear)
        name = "layers.0.proj"
        spec = GatedDeltaSpec(name, 0, torch.eye(2), torch.eye(2))
        controller = ConditionalGateController(
            {0: torch.tensor([1.0, 0.0])},
            deltas={name: spec},
            token_mode="last_prompt_token",
        )
        x = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]], [[-1.0, 0.0], [1.0, 0.0]]])
        with controller.attach(model), torch.amp.autocast("cpu", dtype=torch.bfloat16):
            y = model(x)
            self.assertTrue(torch.equal(y[:2], torch.zeros_like(y[:2])))
            torch.testing.assert_close(y[2:].float(), x[1])
            with self.assertRaisesRegex(ValueError, "rows"):
                model(x, subset=True)
            model(x)
            decode = x[:, :1]
            self.assertTrue(
                torch.equal(
                    model(decode, cache_position=torch.tensor([2])).float(),
                    y[[0, 2]].float(),
                )
            )
            reset = model(decode, cache_position=torch.tensor([0]))
            torch.testing.assert_close(
                reset.float(), torch.tensor([[1.0, 0.0], [0.0, 0.0]])
            )
            self.assertEqual(
                model(decode[1:], cache_position=torch.tensor([1])).abs().max().item(),
                0.0,
            )
            model(x)
            empty = model(decode, past_key_values=())
            self.assertTrue(torch.equal(empty, reset))
            valid = torch.tensor([[True, False], [False, False]])
            for mask in (
                valid,
                valid[:, None, None, :],
                torch.where(valid[:, None, None, :], 0.0, -torch.inf),
            ):
                masked = model(x, attention_mask=mask)
                torch.testing.assert_close(masked[:2].float(), x[0])
                self.assertFalse(masked[2:].any())
            cast(Any, linear).merged = True
            self.assertEqual(model(x).abs().max().item(), 0.0)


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

    @torch.no_grad()
    def test_right_padding_and_cached_decode_latch_match_fixed_prefill(self) -> None:
        model = self._make_fitted_peft()
        for name, mod in model.named_modules():
            if isinstance(mod, PeftLoraLinear) and ".layers.1." not in name:
                cast(Tensor, mod.lora_B["default"].weight).zero_()
        controller = ConditionalGateController(
            {1: self.c1}, token_mode="last_prompt_token"
        )
        ids = torch.tensor([[1, 2, 18], [18, 19, 1]])
        mask = torch.tensor([[1, 1, 0], [1, 1, 0]])
        with controller.attach(model):
            prefill = model(input_ids=ids, attention_mask=mask, use_cache=True)
            latched = controller.last_gates[1].clone()
            self.assertEqual(latched[0].item(), 0.0)
            self.assertGreater(latched[1].item(), 0.8)
            continuation = torch.tensor([[19], [2]])
            full_mask = torch.cat((mask, torch.ones_like(continuation)), 1)
            decoded = model(
                input_ids=continuation,
                attention_mask=full_mask,
                past_key_values=prefill.past_key_values,
                use_cache=True,
            )
            self.assertTrue(torch.equal(controller.last_gates[1], latched))
            model(input_ids=continuation, use_cache=True)
            self.assertGreater(controller.last_gates[1][0].item(), 0.8)
            self.assertEqual(controller.last_gates[1][1].item(), 0.0)
        # Compare cached decoding against uncached full sequences with the
        # corresponding prompt's fixed adapter strength on every token.
        full = torch.cat((ids, continuation), 1)
        for row in range(2):
            for mod in model.modules():
                if isinstance(mod, PeftLoraLinear):
                    mod.scaling["default"] = 2.0 * latched[row].item()
            ref = model(
                input_ids=full[row : row + 1],
                attention_mask=full_mask[row : row + 1],
                use_cache=False,
            )
            torch.testing.assert_close(
                decoded.logits[row, -1], ref.logits[0, -1], atol=1e-5, rtol=1e-5
            )

    @torch.no_grad()
    def test_safe_save_after_detach_and_peft_weight_integrity(self) -> None:
        model = self._make_fitted_peft()
        controller = ConditionalGateController({1: self.c1})
        marker = self.root / "unrelated.txt"
        marker.write_text("keep")
        with self.assertRaisesRegex(ValueError, "delta"):
            controller.save(self.root)
        controller.attach(model)
        module = model.get_submodule("base_model.model.model.layers.1.self_attn.o_proj")
        weight = cast(Any, module).lora_B["default"].weight
        original = weight.clone()
        weight.add_(1)
        controller.detach()
        controller.save(self.root)
        controller.save(self.root)
        self.assertEqual(marker.read_text(), "keep")
        reloaded = ConditionalGateController.load(self.root)
        with self.assertRaisesRegex(ValueError, "differ"):
            reloaded.attach(model)
        self.assertEqual(_count_all_hooks(model), 0)
        weight.copy_(original)
        reloaded.attach(model).detach()
        weight.add_(1)
        reloaded.attach(model, allow_adapter_mismatch=True).detach()

    @torch.no_grad()
    def test_standalone_respects_disable_adapter_and_rejects_ungated_edits(
        self,
    ) -> None:
        model = self._make_fitted_peft()
        controller = ConditionalGateController({1: self.c1})
        controller.attach(model).detach()
        controller.save(self.root)
        restored = ConditionalGateController.load(self.root)
        for mod in model.modules():
            if isinstance(mod, PeftLoraLinear):
                cast(Tensor, mod.lora_B["default"].weight).zero_()
        with restored.attach(model):
            self.assertFalse(
                torch.equal(
                    model(input_ids=self.target_ids).logits, self.target_out.logits
                )
            )
            with model.disable_adapter():
                self.assertTrue(
                    torch.equal(
                        model(input_ids=self.target_ids).logits, self.target_out.logits
                    )
                )
        _, wrapper = _make_context()
        wrapper.model = model
        name = "base_model.model.model.layers.1.self_attn.o_proj"
        wrapper.set_row_scale(name, torch.full((16,), 1.1))
        for gate in (controller, restored):
            with self.assertRaisesRegex(ValueError, "row.scale"):
                gate.attach(wrapper)
            with self.assertRaisesRegex(ValueError, "row.scale"):
                gate.attach(model)
        wrapper.clear_row_scales()
        cast(Any, model.get_submodule(name)).merge()
        for gate in (controller, restored):
            with self.assertRaisesRegex(ValueError, "merged"):
                gate.attach(model)
        self.assertEqual(_count_all_hooks(model), 0)

    def test_reject_invalid_saved_deltas_and_condition_layers(self) -> None:
        model = self._make_fitted_peft()
        controller = ConditionalGateController({1: self.c1})
        controller.attach(model).detach()
        controller.save(self.root)
        path = self.root / "gate_tensors.safetensors"
        original = load_file(path)
        key = "delta.0.lora_a"
        a = original[key]
        for corrupt in (
            a[0],
            a[:0],
            a[:1],
            a[:, :-1].contiguous(),
            torch.full_like(a, float("nan")),
        ):
            with self.subTest(shape=corrupt.shape), self.assertRaises(ValueError):
                save_file({**original, key: corrupt}, path)
                ConditionalGateController.load(self.root).attach(model)
            self.assertEqual(_count_all_hooks(model), 0)
        save_file(original, path)
        config = self.root / "gate_config.json"
        data = json.loads(config.read_text())
        for changes in (
            {"layer_index": 2},
            {"scaling": float("inf")},
            {"module_name": "model.layers.0.self_attn.o_proj"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                entry = {**data["deltas"][0], **changes}
                config.write_text(json.dumps({**data, "deltas": [entry]}))
                ConditionalGateController.load(self.root).attach(model)
            self.assertEqual(_count_all_hooks(model), 0)
        config.write_text(json.dumps({**data, "layers": {}}))
        with self.assertRaisesRegex(ValueError, "condition"):
            ConditionalGateController.load(self.root)
        config.write_text(json.dumps({**data, "deltas": []}))
        with self.assertRaises(ValueError):
            ConditionalGateController.load(self.root)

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
            {"threshold_min": 0.04, "deadzone_margin": 0.05},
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

    def test_residual_sink_centering_and_sidecar_roundtrip(self) -> None:
        # Reproduce Qwen3-style high-norm residual sinks where ||mu_bad|| < ||mu_good||
        # makes uncentered cos(h, mu_bad - mu_good) strongly negative for both classes.
        gen = torch.Generator().manual_seed(77)
        hidden = 32
        sink = torch.zeros(hidden)
        sink[0] = 100.0
        refusal_dir = torch.zeros(hidden)
        refusal_dir[1] = 2.0
        good = sink + 0.1 * torch.randn((32, hidden), generator=gen)
        bad = 0.9 * sink + refusal_dir + 0.1 * torch.randn((32, hidden), generator=gen)

        bank = compute_condition_vectors(good, bad, bank_size=1)
        center = 0.5 * (good.mean(dim=0) + bad.mean(dim=0))

        # Uncentered cosines are both strongly negative (gate would never fire).
        self.assertLess(float(compute_cosine_similarity(good, bank).max().item()), -0.5)
        self.assertLess(float(compute_cosine_similarity(bad, bank).max().item()), -0.5)

        # Centered at class midpoint: benign sits near -1 (deadzoned), harmful near +1!
        good_sim = compute_cosine_similarity(good, bank, center=center)
        bad_sim = compute_cosine_similarity(bad, bank, center=center)
        self.assertLess(float(good_sim.max().item()), -0.90)
        self.assertGreater(float(bad_sim.min().item()), 0.90)
        good_gate = compute_gate(
            good_sim, threshold=0.25, temperature=0.05, deadzone=0.15
        )
        bad_gate = compute_gate(
            bad_sim, threshold=0.25, temperature=0.05, deadzone=0.15
        )
        self.assertEqual(float(good_gate.max().item()), 0.0)
        self.assertGreater(float(bad_gate.min().item()), 0.99)

        # Verify ConditionalGateController save/load round-trips condition_centers.
        spec = GatedDeltaSpec(
            module_name="model.layers.0.self_attn.o_proj",
            layer_index=0,
            lora_a=torch.ones((1, hidden)),
            lora_b=torch.ones((hidden, 1)),
            scaling=1.0,
        )
        ctrl = ConditionalGateController(
            condition_vectors={0: bank},
            condition_centers={0: center},
            threshold=0.5,
            temperature=0.05,
            deadzone=0.4,
            deltas={spec.module_name: spec},
        )
        save_dir = self.root / "centered_gate_sidecar"
        ctrl.save(save_dir)
        reloaded = ConditionalGateController.load(save_dir)
        self.assertIn(0, reloaded.condition_centers)
        torch.testing.assert_close(reloaded.condition_centers[0], center)


if __name__ == "__main__":
    unittest.main()
