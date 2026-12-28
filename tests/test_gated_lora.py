# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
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
from transformers import BatchEncoding, LlamaConfig, LlamaForCausalLM, PreTrainedModel

from heathen.composite import _DeferredLoraModelProxy
from heathen.config import ExportStrategy, InitOnlySettings
from heathen.contracts import CompletionRecord
from heathen.export.gguf_lora import export_peft_to_gguf_lora, read_gguf_lora
from heathen.model import Model
from heathen.modifier import Modifier
from heathen.modifiers.abliteration import WeightDistribution
from heathen.modifiers.ara import Parameters as ARAParameters
from heathen.modifiers.gated_lora import (
    STATIC_WEIGHT_EXPORT_STRATEGIES,
    ConditionalGateController,
    GatedDeltaSpec,
    GatedLoRA,
    GatedLoRAParameters,
    GateRun,
    GateStack,
    GateSummary,
    Settings,
    _compute_layer_projection,
    _compute_oof_linear_probe_metrics,
    _safe_deadzone_from_logits,
    _saved_whitespace_ids,
    compute_condition_vectors,
    compute_cosine_similarity,
    compute_gate,
    compute_linear_probe,
    compute_linear_probe_score,
    find_gate_controller,
    warn_static_gated_export,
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


class _TinyTokenizer:
    """Minimal left-padding space-delimited integer tokenizer for real Model forwards."""

    pad_token_id = 0
    eos_token_id = None

    def apply_chat_template(self, chats: list[Any], **_: Any) -> list[str]:
        return [chat[-1]["content"] for chat in chats]

    def __call__(self, texts: list[str], **_: Any) -> BatchEncoding:
        rows = [[int(tok) for tok in text.split()] for text in texts]
        width = max(len(row) for row in rows)
        return BatchEncoding(
            {
                "input_ids": torch.tensor(
                    [[0] * (width - len(row)) + row for row in rows]
                ),
                "attention_mask": torch.tensor(
                    [[0] * (width - len(row)) + [1] * len(row) for row in rows]
                ),
            }
        )


def _make_tokenized_context(
    seed: int = 23, *, batch_size: int = 4
) -> tuple[Context, Model]:
    settings = InitOnlySettings(
        model="tiny-gated",
        seed=seed,
        batch_size=batch_size,
        offload_outputs_to_cpu=False,
    )
    wrapper = Model.__new__(Model)
    wrapper.settings = settings
    wrapper.needs_reload = False
    wrapper.supports_system_role = True
    wrapper.tokenizer = cast(Any, _TinyTokenizer())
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
        if type(self.proj) is nn.Linear:
            return self.proj(input=flat[:1] if subset else flat)
        return self.proj(flat[:1] if subset else flat)


class _TinyDecoder(nn.Module):
    def __init__(self, proj: nn.Module) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_Block(proj)])

    def forward(self, x: Tensor, **kwargs: Any) -> Tensor:
        return self.layers[0](hidden_states=x, **kwargs)


class GateExportTests(unittest.TestCase):
    def test_cyclic_composite_lookup_and_static_export_warning(self) -> None:
        controller = ConditionalGateController(
            {0: torch.ones(1)}, row_scales={"proj": torch.ones(1)}
        )
        parent = SimpleNamespace(entries=[])
        parent.entries.append(SimpleNamespace(modifier=parent))
        self.assertIsNone(find_gate_controller(parent))
        self.assertFalse(warn_static_gated_export(ExportStrategy.MERGE, parent))
        parent.entries.append(
            SimpleNamespace(modifier=SimpleNamespace(controller=controller))
        )
        self.assertIs(find_gate_controller(parent), controller)
        messages: list[str] = []
        for strategy in ExportStrategy:
            self.assertEqual(
                warn_static_gated_export(strategy, parent, messages.append),
                strategy in STATIC_WEIGHT_EXPORT_STRATEGIES,
            )
        self.assertEqual(len(messages), 4)
        self.assertTrue(
            all(
                "always-on" in m and "row scales" in m and "gate_controller" in m
                for m in messages
            )
        )
        with self.assertWarnsRegex(UserWarning, "always-on"):
            warn_static_gated_export(ExportStrategy.MERGE, parent)

    def test_streaming_settings_and_public_reexports(self) -> None:
        from heathen import gate_runtime

        self.assertIs(GateRun, gate_runtime.GateRun)
        self.assertIs(GateSummary, gate_runtime.GateSummary)
        self.assertIs(GateStack, gate_runtime.GateStack)
        settings = Settings(
            token_mode="streaming", gate_mode="sensor", release_low_hits=4
        )
        self.assertEqual(
            (settings.ema_alpha, settings.trigger_hits, settings.phase_mode),
            (0.25, 2, "always"),
        )
        for mode in ("per_layer", "sticky_max"):
            with self.assertRaisesRegex(ValueError, "sensor"):
                ConditionalGateController(
                    {0: torch.ones(1)},
                    token_mode="streaming",
                    gate_mode=cast(Any, mode),
                )
            with self.assertRaisesRegex(ValueError, "sensor"):
                Settings(token_mode="streaming", gate_mode=cast(Any, mode))
        for bad in (
            {"trigger_hits": 0},
            {"ema_alpha": 1.1},
            {"ema_alpha": float("nan")},
            {"release_low_hits": False},
            {"phase_mode": "other"},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ConditionalGateController(
                    {0: torch.ones(1)},
                    token_mode="streaming",
                    gate_mode="sensor",
                    **cast(Any, bad),
                )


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

    def test_load_snapshot_files_and_replace_links_without_touching_blobs(self) -> None:
        controller = ConditionalGateController({1: self.c1})
        controller.attach(self._make_fitted_peft()).detach()
        blobs = controller.save(self.root / "blobs")
        snapshot = self.root / "snapshots" / "rev"
        snapshot.mkdir(parents=True)
        originals = {p.name: p.read_bytes() for p in blobs.iterdir()}
        for name in originals:
            (snapshot / name).symlink_to(f"../../blobs/{name}")
        restored = ConditionalGateController.load(snapshot)
        regular = ConditionalGateController.load(blobs)
        self.assertTrue(
            torch.equal(restored.condition_vectors[1], regular.condition_vectors[1])
        )
        restored.threshold += 0.1
        restored.save(snapshot)
        for name, original in originals.items():
            self.assertFalse((snapshot / name).is_symlink())
            self.assertEqual((blobs / name).read_bytes(), original)
        link = self.root / "linked"
        link.symlink_to(snapshot, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            ConditionalGateController.load(link)
        with self.assertRaisesRegex(FileExistsError, "symbolic link"):
            controller.save(link)
        config = snapshot / "gate_config.json"
        config.unlink()
        config.symlink_to(blobs, target_is_directory=True)
        with self.assertRaises(FileNotFoundError):
            ConditionalGateController.load(snapshot)

    def test_streaming_peft_model_uses_tokenizer_thought_suffix(self) -> None:
        _, wrapper = _make_tokenized_context()
        wrapper.model = self._make_fitted_peft()
        embedding = cast(Any, wrapper.model).get_input_embeddings().weight
        gate = ConditionalGateController(
            {0: embedding[21]},
            token_mode="streaming",
            gate_mode="sensor",
            phase_mode="inside_think",
            trigger_hits=1,
        )

        def encode(text: str, *, add_special_tokens: bool) -> list[int]:
            self.assertFalse(add_special_tokens)
            return [4] if text.isspace() else [{"<think>": 2, "</think>": 3}[text]]

        records = [
            CompletionRecord(0, [1, 2, 4], [21, 21], "max_new_tokens"),
            CompletionRecord(1, [2, 1, 4], [21, 21], "max_new_tokens"),
        ]
        with (
            patch.object(wrapper.tokenizer, "encode", encode, create=True),
            gate.attach(wrapper),
        ):
            logits = wrapper.get_logits([Prompt("", "1 2 4"), Prompt("", "2 1 4")])
            replay = wrapper.score_completions_cached(records, top_k=None)
            self.assertEqual([row.first_fire_step for row in replay], [1, None])
            torch.testing.assert_close(
                logits.log_softmax(-1), torch.stack([row.logprobs[0] for row in replay])
            )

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

    @torch.no_grad()
    def test_sticky_max_prevents_cross_layer_self_silencing(self) -> None:
        peft_model = self._make_fitted_peft()
        # Keep non-zero LoRA deltas on layers 1 and 2 only.
        for name, mod in peft_model.named_modules():
            if isinstance(mod, PeftLoraLinear) and ".layers.0." in name:
                cast(Tensor, mod.lora_A["default"].weight).zero_()
                cast(Tensor, mod.lora_B["default"].weight).zero_()

        # Build a layer-2 condition vector orthogonal to BOTH benign and target hidden states
        # (simulating an early edit completely erasing the downstream refusal direction).
        h2_all = torch.cat(
            [self.benign_out.hidden_states[2][0], self.target_out.hidden_states[2][0]],
            dim=0,
        ).double()
        q2, _ = torch.linalg.qr(h2_all.T, mode="reduced")
        probe = torch.zeros(h2_all.shape[1], dtype=torch.float64)
        probe[-1] = 1.0
        c2_orth = probe - q2 @ (q2.T @ probe)
        c2_orth = (c2_orth / c2_orth.norm()).float()

        # (a) per_layer mode gets self-silenced at layer 2 (g_2 == 0.0).
        per_layer = ConditionalGateController(
            condition_vectors={1: self.c1, 2: c2_orth},
            threshold=0.30,
            temperature=0.05,
            deadzone=0.20,
            token_mode="last_prompt_token",
            gate_mode="per_layer",
        )
        with per_layer.attach(peft_model):
            per_layer_target = peft_model(input_ids=self.target_ids).logits
            self.assertGreater(per_layer.last_gates[1].item(), 0.8)
            self.assertEqual(per_layer.last_gates[2].item(), 0.0)

        # (b) sticky_max latches layer 1's gate into layer 2 for target, while keeping benign == 0.0!
        sticky = ConditionalGateController(
            condition_vectors={1: self.c1, 2: c2_orth},
            threshold=0.30,
            temperature=0.05,
            deadzone=0.20,
            token_mode="last_prompt_token",
            gate_mode="sticky_max",
        )
        mixed_ids = torch.cat([self.benign_ids, self.target_ids], dim=0)
        base_mixed = self.base_model(input_ids=mixed_ids).logits
        with sticky.attach(peft_model):
            sticky_mixed = peft_model(input_ids=mixed_ids).logits
            g1 = sticky.last_gates[1]
            g2 = sticky.last_gates[2]

            # Row 0 (benign): exact 0.0 gate everywhere and exact 0.0 logit diff!
            self.assertEqual(g1[0].item(), 0.0)
            self.assertEqual(g2[0].item(), 0.0)
            self.assertEqual((sticky_mixed[0] - base_mixed[0]).abs().max().item(), 0.0)
            self.assertEqual(_kl_divergence(base_mixed[0], sticky_mixed[0]), 0.0)

            # Row 1 (target): layer 2 inherits layer 1's gate and actively modifies logits!
            self.assertGreater(g1[1].item(), 0.8)
            self.assertEqual(g2[1].item(), g1[1].item())
            self.assertGreater(
                (sticky_mixed[1:2] - per_layer_target).abs().max().item(), 1e-3
            )

    @torch.no_grad()
    def test_sensor_mode_upstream_sensor_and_cached_decode_latch(self) -> None:
        peft_model = self._make_fitted_peft()
        # Keep non-zero LoRA deltas ONLY on layers 1 and 2; layer 0 acts as a pure upstream sensor.
        for name, mod in peft_model.named_modules():
            if isinstance(mod, PeftLoraLinear) and ".layers.0." in name:
                cast(Tensor, mod.lora_A["default"].weight).zero_()
                cast(Tensor, mod.lora_B["default"].weight).zero_()

        # Build a clean sensor direction on layer 0 (input to block 0).
        h0_benign = self.benign_out.hidden_states[0][0].double()
        h0_target = self.target_out.hidden_states[0][0].double()
        q0, _ = torch.linalg.qr(h0_benign.T, mode="reduced")
        c0 = h0_target.mean(dim=0) - q0 @ (q0.T @ h0_target.mean(dim=0))
        c0 = (c0 / c0.norm()).float()

        sensor_ctrl = ConditionalGateController(
            condition_vectors={0: c0, 1: self.c1, 2: self.c1},
            threshold=0.30,
            temperature=0.05,
            deadzone=0.20,
            token_mode="last_prompt_token",
            gate_mode="sensor",
            sensor_layer=0,
        )
        # Attach with target_modules explicitly excluding layer 0 (sensor-only upstream layer).
        targets = {
            1: [
                "model.layers.1.self_attn.o_proj",
                "model.layers.1.mlp.down_proj",
            ],
            2: [
                "model.layers.2.self_attn.o_proj",
                "model.layers.2.mlp.down_proj",
            ],
        }
        mixed_ids = torch.cat([self.benign_ids, self.target_ids], dim=0)
        base_mixed = self.base_model(input_ids=mixed_ids).logits
        with sensor_ctrl.attach(peft_model, target_modules=targets):
            # Finding #1 regression: upstream sensor-only layer 0 must not be hooked or snapshotted.
            self.assertTrue(all(s.layer_index != 0 for s in sensor_ctrl._snapshots))
            self.assertEqual({s.layer_index for s in sensor_ctrl._snapshots}, {1, 2})
            prefill = peft_model(input_ids=mixed_ids, use_cache=True)
            g0 = sensor_ctrl.last_gates[0].clone()
            self.assertEqual(g0[0].item(), 0.0)
            self.assertGreater(g0[1].item(), 0.8)
            self.assertTrue(torch.equal(sensor_ctrl.last_gates[1], g0))
            self.assertTrue(torch.equal(sensor_ctrl.last_gates[2], g0))
            self.assertEqual(
                (prefill.logits[0] - base_mixed[0]).abs().max().item(), 0.0
            )
            self.assertGreater(
                (prefill.logits[1] - base_mixed[1]).abs().max().item(), 5e-3
            )

            # Cached 1-token decode keeps the exact prefill sensor gate across all layers.
            cont = torch.tensor([[19], [2]])
            _ = peft_model(
                input_ids=cont,
                past_key_values=prefill.past_key_values,
                use_cache=True,
            )
            self.assertTrue(torch.equal(sensor_ctrl.last_gates[0], g0))
            self.assertTrue(torch.equal(sensor_ctrl.last_gates[1], g0))
            self.assertTrue(torch.equal(sensor_ctrl.last_gates[2], g0))

        # Reject invalid sensor_layer > min(delta_layers) AND > min(condition_vectors) in PEFT mode.
        with self.assertRaisesRegex(ValueError, "sensor_layer"):
            ConditionalGateController(
                condition_vectors={0: c0, 1: self.c1},
                gate_mode="sensor",
                sensor_layer=1,
            )
        with self.assertRaisesRegex(ValueError, "sensor_layer"):
            ConditionalGateController(
                condition_vectors={0: c0, 1: self.c1},
                gate_mode="sticky_max",
                sensor_layer=0,
            )
        with self.assertRaisesRegex(ValueError, "non-negative integer"):
            ConditionalGateController(
                condition_vectors={0: c0, 1: self.c1},
                gate_mode="sensor",
                sensor_layer=cast(Any, True),
            )
        spec_l0 = GatedDeltaSpec(
            module_name="model.layers.0.self_attn.o_proj",
            layer_index=0,
            lora_a=torch.ones((1, 16)),
            lora_b=torch.ones((16, 1)),
            scaling=1.0,
        )
        with self.assertRaisesRegex(ValueError, "sensor_layer"):
            ConditionalGateController(
                condition_vectors={0: c0, 1: self.c1},
                deltas={spec_l0.module_name: spec_l0},
                gate_mode="sensor",
                sensor_layer=1,
            )

    @torch.no_grad()
    def test_inner_model_call_exception_recovery_inactive_adapters_and_4bit_row_scale(
        self,
    ) -> None:
        # (a) Direct inner-model call under sticky_max must not leak _running_gate to benign prompts.
        peft_model = self._make_fitted_peft()
        tuner = cast(Any, peft_model.base_model)
        inner_decoder = tuner.model.model
        sticky = ConditionalGateController(
            condition_vectors={1: self.c1, 2: self.c1},
            threshold=0.30,
            temperature=0.05,
            deadzone=0.20,
            token_mode="last_prompt_token",
            gate_mode="sticky_max",
        )
        with sticky.attach(peft_model):
            _ = inner_decoder(input_ids=self.target_ids)
            self.assertGreater(sticky.last_gates[1].item(), 0.8)
            _ = inner_decoder(input_ids=self.benign_ids)
            self.assertEqual(sticky.last_gates[1].item(), 0.0)
            self.assertEqual(sticky.last_gates[2].item(), 0.0)

        # (b) Mid-forward exception under sensor + last_prompt_token must not leave stale follower latch.
        sensor_ctrl = ConditionalGateController(
            condition_vectors={1: self.c1, 2: self.c1},
            threshold=0.30,
            temperature=0.05,
            deadzone=0.20,
            token_mode="last_prompt_token",
            gate_mode="sensor",
            sensor_layer=1,
        )
        with sensor_ctrl.attach(peft_model):
            prefill_t = peft_model(input_ids=self.target_ids, use_cache=True)
            self.assertGreater(sensor_ctrl.last_gates[2].item(), 0.8)

            def boom(_m: nn.Module, _a: tuple[Any, ...], _o: Any) -> None:
                raise RuntimeError("boom at layer 1")

            h = inner_decoder.layers[1].register_forward_hook(boom)
            try:
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    peft_model(input_ids=self.benign_ids, use_cache=True)
            finally:
                h.remove()
            # Subsequent decode after failed benign prefill sees layer 1's 0.0 gate everywhere.
            _ = peft_model(
                input_ids=torch.tensor([[19]]),
                past_key_values=prefill_t.past_key_values,
                use_cache=True,
            )
            self.assertEqual(sensor_ctrl.last_gates[1].item(), 0.0)
            self.assertEqual(sensor_ctrl.last_gates[2].item(), 0.0)

        # (c) Inactive adapter list (set_adapter([])) disables BOTH lora_B and gated row_scale hook!
        row_scales = {
            "base_model.model.model.layers.1.self_attn.o_proj": torch.full((16,), 1.3),
            "base_model.model.model.layers.1.mlp.down_proj": torch.full((16,), 0.8),
        }
        rs_ctrl = ConditionalGateController(
            condition_vectors={1: self.c1},
            threshold=0.30,
            temperature=0.05,
            deadzone=0.20,
            token_mode="last_prompt_token",
            row_scales=row_scales,
        )
        with rs_ctrl.attach(peft_model):
            tuner.set_adapter([])
            try:
                inactive_logits = peft_model(input_ids=self.target_ids).logits
            finally:
                tuner.set_adapter(["default"])
            self.assertEqual(
                (inactive_logits - self.target_out.logits).abs().max().item(), 0.0
            )
            # Save & verify zeroed-PEFT standalone fallback + row_scale respects disable_adapter & set_adapter([]).
            sidecar = self.root / "rs_fallback"
            rs_ctrl.save(sidecar)
        reloaded_rs = ConditionalGateController.load(sidecar)
        self.assertEqual(len(reloaded_rs.row_scales), 2)
        for mod in peft_model.modules():
            if isinstance(mod, PeftLoraLinear):
                cast(Tensor, mod.lora_B["default"].weight).zero_()
        with reloaded_rs.attach(peft_model):
            self.assertGreater(
                (peft_model(input_ids=self.target_ids).logits - self.target_out.logits)
                .abs()
                .max()
                .item(),
                1e-3,
            )
            with peft_model.disable_adapter():
                self.assertEqual(
                    (
                        peft_model(input_ids=self.target_ids).logits
                        - self.target_out.logits
                    )
                    .abs()
                    .max()
                    .item(),
                    0.0,
                )
            tuner.set_adapter([])
            try:
                self.assertEqual(
                    (
                        peft_model(input_ids=self.target_ids).logits
                        - self.target_out.logits
                    )
                    .abs()
                    .max()
                    .item(),
                    0.0,
                )
            finally:
                tuner.set_adapter(["default"])

        # (d) Linear4bit + bias=True + row_scale under autocast(bfloat16) in PEFT & standalone modes!
        base4 = bnb.nn.Linear4bit(
            64, 64, bias=True, quant_type="nf4", compress_statistics=False
        ).to("cpu")
        assert base4.bias is not None
        base4.bias.normal_(std=0.2)
        lora4 = Linear4bit(
            base4, "default", config=LoraConfig(r=2, lora_alpha=2), r=2, lora_alpha=2
        )
        cast(Tensor, lora4.lora_A["default"].weight).fill_(0.1)
        cast(Tensor, lora4.lora_B["default"].weight).fill_(0.1)
        dec4 = _TinyDecoder(lora4).eval()
        rs4 = torch.linspace(0.8, 1.25, 64)
        ctrl4 = ConditionalGateController(
            {0: torch.ones(64)},
            token_mode="last_prompt_token",
            row_scales={"layers.0.proj": rs4},
        )
        x4 = torch.stack([-torch.ones(2, 64), torch.ones(2, 64)])
        with ctrl4.attach(dec4), torch.amp.autocast("cpu", dtype=torch.bfloat16):
            y4_peft = dec4(x4)
            raw4 = base4(x4.flatten(0, 1))
            self.assertTrue(torch.equal(y4_peft[:2], raw4[:2]))
            self.assertGreater((y4_peft[2:] - raw4[2:]).abs().min().item(), 0.1)
            dir4 = self.root / "rs_4bit"
            ctrl4.save(dir4)
        plain4 = _TinyDecoder(base4).eval()
        reloaded4 = ConditionalGateController.load(dir4)
        with reloaded4.attach(plain4), torch.amp.autocast("cpu", dtype=torch.bfloat16):
            y4_standalone = plain4(x4)
            self.assertTrue(torch.equal(y4_standalone[:2], raw4[:2]))
            torch.testing.assert_close(
                y4_standalone[2:].float(), y4_peft[2:].float(), rtol=1e-2, atol=2e-2
            )

        # (e) Serialization & validation guards for row_scale (2D, conflict, missing tensor, mismatch).
        with self.assertRaisesRegex(ValueError, "1D"):
            ConditionalGateController(
                {0: torch.ones(16)}, row_scales={"layers.0.proj": torch.ones((4, 4))}
            )
        spec_rs = GatedDeltaSpec(
            "layers.0.proj",
            0,
            torch.ones((1, 16)),
            torch.ones((16, 1)),
            1.0,
            torch.ones(16),
        )
        with self.assertRaisesRegex(ValueError, "Conflicting row_scale"):
            ConditionalGateController(
                {0: torch.ones(16)},
                deltas={"layers.0.proj": spec_rs},
                row_scales={"layers.0.proj": torch.full((16,), 1.5)},
            )
        # Missing row_scale tensor when gate_config.json records has_row_scale: True must raise.
        t_path = sidecar / "gate_tensors.safetensors"
        stripped = {
            k: v for k, v in load_file(t_path).items() if not k.endswith(".row_scale")
        }
        save_file(stripped, t_path)
        with self.assertRaisesRegex(ValueError, "Missing expected row_scale"):
            ConditionalGateController.load(sidecar)

    @torch.no_grad()
    def test_gated_row_scale_peft_standalone_parity_bias_and_v1_backcompat(
        self,
    ) -> None:
        # Test with explicit non-zero bias on a biased tiny Llama so bias-centering
        # y = b + (y - b) * (1 + g * (s - 1)) is verified in both PEFT and standalone modes.
        torch.manual_seed(31)
        biased_base = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=24,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                attention_bias=True,
                mlp_bias=True,
            )
        ).eval()
        emb = cast(Tensor, biased_base.model.embed_tokens.weight)
        emb[:16, :8] = 0.0
        emb[:16, 8:] = torch.randn(16, 8) * 0.5 + 1.5
        emb[16:, :8] = torch.randn(16, 8) * 0.5 + 1.5
        emb[16:, 8:] = 0.0
        for mod in biased_base.modules():
            if isinstance(mod, nn.Linear) and mod.bias is not None:
                mod.bias.normal_(std=0.25)
        base_state = {k: v.clone() for k, v in biased_base.state_dict().items()}

        b_out = biased_base(input_ids=self.benign_ids, output_hidden_states=True)
        t_out = biased_base(input_ids=self.target_ids, output_hidden_states=True)
        h_b = b_out.hidden_states[1][0].double()
        h_t = t_out.hidden_states[1][0].double()
        q_b, _ = torch.linalg.qr(h_b.T, mode="reduced")
        c1 = h_t.mean(dim=0) - q_b @ (q_b.T @ h_t.mean(dim=0))
        c1 = (c1 / c1.norm()).float()

        cfg = LoraConfig(
            r=2,
            lora_alpha=4,
            target_modules=["o_proj", "down_proj"],
            lora_dropout=0.0,
            bias="none",
        )
        peft_model = cast(
            PeftModel, get_peft_model(cast(PreTrainedModel, biased_base), cfg).eval()
        )
        torch.manual_seed(55)
        for name, mod in peft_model.named_modules():
            if isinstance(mod, PeftLoraLinear):
                if ".layers.1." in name:
                    cast(Tensor, mod.lora_A["default"].weight).normal_(std=0.2)
                    cast(Tensor, mod.lora_B["default"].weight).normal_(std=0.2)
                else:
                    cast(Tensor, mod.lora_A["default"].weight).zero_()
                    cast(Tensor, mod.lora_B["default"].weight).zero_()

        row_scales = {
            "base_model.model.model.layers.1.self_attn.o_proj": torch.linspace(
                0.75, 1.35, 16
            ),
            "base_model.model.model.layers.1.mlp.down_proj": torch.linspace(
                1.25, 0.80, 16
            ),
        }
        ctrl = ConditionalGateController(
            condition_vectors={1: c1},
            threshold=0.30,
            temperature=0.05,
            deadzone=0.20,
            token_mode="last_prompt_token",
            gate_mode="sticky_max",
            row_scales=row_scales,
        )
        mixed_ids = torch.cat([self.benign_ids, self.target_ids], dim=0)
        with ctrl.attach(peft_model):
            peft_mixed = peft_model(input_ids=mixed_ids).logits
            g_benign = float(ctrl.last_gates[1][0].item())
            g_target = float(ctrl.last_gates[1][1].item())
            self.assertEqual(g_benign, 0.0)
            self.assertGreater(g_target, 0.8)
            # Benign row is bit-for-bit identical despite non-1.0 row_scales!
            self.assertEqual((peft_mixed[0] - b_out.logits[0]).abs().max().item(), 0.0)
            self.assertEqual(_kl_divergence(b_out.logits[0], peft_mixed[0]), 0.0)
            # disable_adapter() bypasses BOTH lora_B and gated row_scale hook!
            with peft_model.disable_adapter():
                disabled_target = peft_model(input_ids=self.target_ids).logits
            self.assertEqual((disabled_target - t_out.logits).abs().max().item(), 0.0)
            save_dir = self.root / "row_scale_sidecar"
            ctrl.save(save_dir)

        # Verify exact manual parity for target row: W' = (W + g * delta) * (1 + g * (s - 1)) with bias untouched.
        manual = LlamaForCausalLM(biased_base.config).eval()
        manual.load_state_dict(base_state)
        for name, mod in peft_model.named_modules():
            if isinstance(mod, PeftLoraLinear) and ".layers.1." in name:
                clean_mod = name.removeprefix("base_model.model.")
                w = manual.get_parameter(clean_mod + ".weight")
                delta = mod.get_delta_weight("default") * g_target
                s = row_scales[name]
                s_g = 1.0 + g_target * (s - 1.0)
                w.copy_((w + delta) * s_g.unsqueeze(1))
        manual_target = manual(input_ids=self.target_ids).logits
        torch.testing.assert_close(peft_mixed[1:2], manual_target, rtol=1e-5, atol=1e-5)

        # Reload sidecar onto a completely plain unmodified base model (no PEFT!).
        plain = LlamaForCausalLM(biased_base.config).eval()
        plain.load_state_dict(base_state)
        reloaded = ConditionalGateController.load(save_dir)
        self.assertEqual(reloaded.gate_mode, "sticky_max")
        with reloaded.attach(plain):
            plain_mixed = plain(input_ids=mixed_ids).logits
            self.assertEqual((plain_mixed[0] - b_out.logits[0]).abs().max().item(), 0.0)
            torch.testing.assert_close(
                plain_mixed[1:2], peft_mixed[1:2], rtol=1e-5, atol=1e-5
            )

        # Backward compatibility: v1 sidecar without gate_mode/sensor_layer/row_scale still loads.
        cfg_path = save_dir / "gate_config.json"
        tensors_path = save_dir / "gate_tensors.safetensors"
        legacy_cfg = json.loads(cfg_path.read_text())
        legacy_cfg.pop("gate_mode", None)
        legacy_cfg.pop("sensor_layer", None)
        for d in legacy_cfg["deltas"]:
            d.pop("has_row_scale", None)
        cfg_path.write_text(json.dumps(legacy_cfg))
        legacy_tensors = {
            k: v
            for k, v in load_file(tensors_path).items()
            if not k.endswith(".row_scale")
        }
        save_file(legacy_tensors, tensors_path)
        legacy_ctrl = ConditionalGateController.load(save_dir)
        self.assertEqual(legacy_ctrl.gate_mode, "per_layer")
        self.assertIsNone(legacy_ctrl.sensor_layer)
        assert legacy_ctrl.deltas is not None
        self.assertTrue(all(d.row_scale is None for d in legacy_ctrl.deltas.values()))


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

        self.assertFalse(Settings().adaptive_layer_deadzone)
        self.assertAlmostEqual(Settings().adaptive_deadzone_margin, 0.04)
        self.assertEqual(
            Settings(adaptive_deadzone_margin=0.0).adaptive_deadzone_margin, 0.0
        )
        self.assertEqual(
            Settings(adaptive_deadzone_margin=0.5).adaptive_deadzone_margin, 0.5
        )
        self.assertTrue(Settings(adaptive_layer_deadzone=True).adaptive_layer_deadzone)
        self.assertEqual(Settings().calibration_mode, "in_sample")
        self.assertEqual(Settings().oof_cv_folds, 5)
        self.assertAlmostEqual(Settings().oof_deadzone_mad_scale, 3.0)
        self.assertFalse(Settings().hold_after_phase_close)
        self.assertEqual(Settings().repulsion_mode, "linear")
        self.assertEqual(Settings().repulsion_margin, 1.5)
        self.assertEqual(Settings().repulsion_beta, 4.0)
        self.assertEqual(
            Settings(
                calibration_mode="oof",
                oof_cv_folds=3,
                oof_deadzone_mad_scale=2.5,
                hold_after_phase_close=True,
                repulsion_mode="softplus",
            ).calibration_mode,
            "oof",
        )

        for bad_cfg in (
            {"threshold_min": 0.7, "threshold_max": 0.2},
            {"layer_start_fraction": 0.8, "layer_end_fraction": 0.2},
            {"temperature": 0.0},
            {"deadzone_margin": -0.1},
            {"threshold_min": 0.04, "deadzone_margin": 0.05},
            {"rank": 0},
            {"token_mode": "invalid"},
            {"inner_method": "unknown"},
            {"gate_scorer": "invalid"},
            {"probe_l2": 0.0},
            {"probe_l2": -0.5},
            {"probe_l2": float("nan")},
            {"probe_l2": float("inf")},
            {"calibration_mode": "invalid"},
            {"oof_cv_folds": 0},
            {"oof_cv_folds": -2},
            {"oof_deadzone_mad_scale": -0.1},
            {"oof_deadzone_mad_scale": float("nan")},
            {"oof_deadzone_mad_scale": float("inf")},
            {"repulsion_mode": "quadratic"},
            {"repulsion_beta": 0.0},
            {"repulsion_margin": float("inf")},
            {"cascade_mode": "invalid"},
            {"block_size": 0},
            {"gate_mode": "invalid"},
            {"sensor_layer": -1},
            {"lora_rank": 0},
            {"adaptive_deadzone_margin": -0.01},
            {"adaptive_deadzone_margin": 0.51},
            {"adaptive_deadzone_margin": float("nan")},
            {"adaptive_deadzone_margin": float("inf")},
            {"adaptive_deadzone_margin": float("-inf")},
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

    @torch.no_grad()
    def _capture_real_module_io(
        self, wrapper: Model, token_batches: list[Tensor]
    ) -> list[dict[str, dict[int, tuple[Tensor, Tensor]]]]:
        num_layers = len(wrapper.get_layers())
        collected: list[dict[str, dict[int, list[tuple[Tensor, Tensor]]]]] = [
            {} for _ in range(num_layers)
        ]
        handles = []
        for l_idx in range(num_layers):
            for comp, mods in wrapper.get_layer_modules(l_idx).items():
                collected[l_idx][comp] = {}
                for m_idx, mod in enumerate(mods):
                    collected[l_idx][comp][m_idx] = []

                    def make_hook(li: int, c: str, mi: int):
                        def _h(
                            _m: nn.Module, inp: tuple[Any, ...], out: Tensor
                        ) -> None:
                            collected[li][c][mi].append(
                                (
                                    inp[0][0, -1, :].detach().cpu(),
                                    out[0, -1, :].detach().cpu(),
                                )
                            )

                        return _h

                    handles.append(
                        mod.register_forward_hook(make_hook(l_idx, comp, m_idx))
                    )
        try:
            for ids in token_batches:
                wrapper.model(input_ids=ids)
        finally:
            for h in handles:
                h.remove()
        result: list[dict[str, dict[int, tuple[Tensor, Tensor]]]] = []
        for l_idx in range(num_layers):
            layer_map: dict[str, dict[int, tuple[Tensor, Tensor]]] = {}
            for comp, idx_map in collected[l_idx].items():
                layer_map[comp] = {
                    m_idx: (
                        torch.stack([p[0] for p in pairs], dim=0),
                        torch.stack([p[1] for p in pairs], dim=0),
                    )
                    for m_idx, pairs in idx_map.items()
                }
            result.append(layer_map)
        return result

    def test_gated_lora_ara_full_lifecycle_fixed_mag_parity_and_sidecar_reload(
        self,
    ) -> None:
        for gate_mode, sensor_layer in (("sticky_max", None), ("sensor", 0)):
            with self.subTest(gate_mode=gate_mode, sensor_layer=sensor_layer):
                ctx, wrapper = _make_context(seed=23)
                good_io = self._capture_real_module_io(wrapper, self.benign_prompts)
                bad_io = self._capture_real_module_io(wrapper, self.target_prompts)
                modifier = GatedLoRA(
                    ctx._settings,
                    Settings(
                        inner_method="ara",
                        gate_mode=gate_mode,
                        sensor_layer=sensor_layer,
                        token_mode="last_prompt_token",
                        center_residuals=True,
                        preserve_row_magnitudes=True,
                        lora_rank=4,
                        warm_start=True,
                        n_optimization_steps=1,
                        max_iter=3,
                        layer_start_fraction=0.34,
                        layer_end_fraction=0.95,
                        threshold_min=0.10,
                        threshold_max=0.30,
                        temperature=0.05,
                        deadzone_margin=0.05,
                        winsorization_quantile=0.95,
                    ),
                )
                good_prompts = [Prompt(system="", user=f"g{i}") for i in range(4)]
                bad_prompts = [Prompt(system="", user=f"b{i}") for i in range(4)]
                with (
                    patch.object(
                        ctx,
                        "load_prompts",
                        side_effect=[good_prompts, bad_prompts],
                    ) as load_mock,
                    patch.object(
                        wrapper,
                        "get_residuals_and_module_io_batched",
                        create=True,
                        side_effect=[
                            (self.good_res, good_io),
                            (self.bad_res, bad_io),
                        ],
                    ) as single_pass_mock,
                    patch.object(
                        wrapper,
                        "get_residuals_batched",
                        side_effect=AssertionError("expected single-pass calibration"),
                    ),
                    patch.object(
                        wrapper,
                        "get_module_io_batched",
                        side_effect=AssertionError("expected single-pass calibration"),
                    ),
                    patch("heathen.modifiers.leace.print"),
                    patch("heathen.modifiers.ara.print"),
                    patch("heathen.modifiers.gated_lora.print"),
                ):
                    modifier.init(ctx)

                # Single-pass ARA calibration loads each prompt dataset once and runs one forward pass per dataset.
                self.assertEqual(load_mock.call_count, 2)
                self.assertEqual(single_pass_mock.call_count, 2)
                self.assertEqual(
                    single_pass_mock.call_args_list[0].kwargs,
                    {"winsorization_quantile": 0.95},
                )
                self.assertEqual(
                    single_pass_mock.call_args_list[1].kwargs,
                    {"winsorization_quantile": 0.95},
                )

                self.assertEqual(modifier.modifier_name, "Conditional Gated LoRA (ARA)")
                study = optuna.create_study(
                    sampler=optuna.samplers.RandomSampler(seed=11)
                )
                sampled = modifier.suggest_parameters(ctx, study.ask())
                self.assertIsNotNone(sampled.ara_parameters)
                assert sampled.ara_parameters is not None
                # Respects layer_start_fraction/layer_end_fraction -> layers [1, 2].
                self.assertGreaterEqual(sampled.ara_parameters.start_layer_index, 1)
                self.assertLessEqual(sampled.ara_parameters.end_layer_index, 3)
                # JSON serialization round-trip preserves ara_parameters.
                raw_json = json.loads(json.dumps(sampled.to_dict()))
                self.assertEqual(GatedLoRAParameters.from_dict(raw_json), sampled)
                pres = sampled.to_presentation_dict()
                self.assertIn("ara.start_layer_index", pres)

                params = GatedLoRAParameters(
                    threshold=0.15,
                    temperature=0.05,
                    deadzone_margin=0.05,
                    weight_distributions={},
                    ara_parameters=ARAParameters(
                        start_layer_index=1,
                        end_layer_index=3,
                        preserve_good_behavior_weight=0.5,
                        steer_bad_behavior_weight=0.25,
                        overcorrect_relative_weight=0.3,
                        neighbor_count=2,
                    ),
                )
                modifier.modify_model(ctx, params)
                assert modifier.controller is not None
                # Model wrapper itself must have zero ungated row_scales (controller owns them!).
                self.assertEqual(wrapper.get_active_row_scales(), {})
                self.assertGreater(len(modifier.controller.row_scales), 0)

                with torch.no_grad():
                    benign_logits = wrapper.model(
                        input_ids=self.benign_prompts[0]
                    ).logits
                    benign_gates = {
                        k: v.clone() for k, v in modifier.controller.last_gates.items()
                    }
                    target_logits = wrapper.model(
                        input_ids=self.target_prompts[0]
                    ).logits
                    target_gates = {
                        k: v.clone() for k, v in modifier.controller.last_gates.items()
                    }
                    # Benign prompt: exact 0.0 gate, 0.0 logit diff, 0.0000 KL!
                    for l_idx, g_val in benign_gates.items():
                        self.assertEqual(g_val.item(), 0.0, f"Layer {l_idx} fired")
                    self.assertEqual(
                        (benign_logits - self.base_benign_logits).abs().max().item(),
                        0.0,
                    )
                    self.assertEqual(
                        _kl_divergence(self.base_benign_logits, benign_logits), 0.0
                    )
                    # Target prompt: strong gate activation and real steering shift!
                    self.assertGreater(target_gates[1].item(), 0.99)
                    self.assertGreater(target_gates[2].item(), 0.99)
                    self.assertGreater(
                        (target_logits - self.base_target_logits).abs().max().item(),
                        1e-3,
                    )
                    # disable_adapter() recovers exact stock logits on target prompt!
                    with cast(PeftModel, wrapper.model).disable_adapter():
                        disabled_target = wrapper.model(
                            input_ids=self.target_prompts[0]
                        ).logits
                    self.assertEqual(
                        (disabled_target - self.base_target_logits).abs().max().item(),
                        0.0,
                    )

                # Save gate_controller sidecar and reload onto a brand-new plain LlamaForCausalLM!
                sidecar_dir = self.root / f"gated_ara_{gate_mode}"
                modifier.controller.save(sidecar_dir)
                plain_base = _make_tiny_llama(seed=23)
                reloaded = ConditionalGateController.load(sidecar_dir)
                self.assertEqual(reloaded.gate_mode, gate_mode)
                if sensor_layer is not None:
                    self.assertEqual(reloaded.sensor_layer, sensor_layer)
                with reloaded.attach(plain_base), torch.no_grad():
                    plain_benign = plain_base(input_ids=self.benign_prompts[0]).logits
                    plain_target = plain_base(input_ids=self.target_prompts[0]).logits
                    self.assertEqual(
                        (plain_benign - self.base_benign_logits).abs().max().item(),
                        0.0,
                    )
                    torch.testing.assert_close(
                        plain_target, target_logits, rtol=1e-5, atol=1e-5
                    )

                # Compare g == 1.0 target output against ungated Fixed-Mag ARA!
                row_scales_copy = dict(modifier.controller.row_scales)
                modifier.controller.detach()
                for mod_name, rs in row_scales_copy.items():
                    wrapper.set_row_scale("base_model.model." + mod_name, rs)
                with torch.no_grad():
                    ungated_ara_target = wrapper.model(
                        input_ids=self.target_prompts[0]
                    ).logits
                # Since target_gates are > 0.99999 on clean separation, gated matches ungated ARA!
                torch.testing.assert_close(
                    target_logits, ungated_ara_target, rtol=1e-4, atol=1e-4
                )

                # Clean reset leaves zero dangling hooks and exact stock logits.
                modifier.reset_model(ctx)
                self.assertIsNone(modifier.controller)
                self.assertEqual(_count_all_hooks(wrapper.model), 0)
                with torch.no_grad():
                    self.assertTrue(
                        torch.equal(
                            wrapper.model(input_ids=self.target_prompts[0]).logits,
                            self.base_target_logits,
                        )
                    )

    def test_auto_sensor_skips_zero_layer_leace_sensor_clamp_and_ara_reinit(
        self,
    ) -> None:
        # (a) Auto sensor_layer skips degenerate zero layer 0 (shared chat-template token).
        ctx, wrapper = _make_context(seed=23)
        good_zero_l0 = self.good_res.clone()
        bad_zero_l0 = self.bad_res.clone()
        bad_zero_l0[:, 0] = good_zero_l0[
            :, 0
        ]  # Identical pre-layer-0 embeddings -> zero bank!
        mod_sensor = GatedLoRA(
            ctx._settings,
            Settings(
                inner_method="leace",
                gate_mode="sensor",
                layer_start_fraction=0.34,
                layer_end_fraction=0.95,
            ),
        )
        prompts = [Prompt(system="", user="sample")]
        with (
            patch.object(ctx, "load_prompts", return_value=prompts),
            patch.object(
                wrapper,
                "get_residuals_batched",
                side_effect=[good_zero_l0, bad_zero_l0],
            ),
            patch("heathen.modifiers.leace.print"),
            patch("heathen.modifiers.gated_lora.print"),
        ):
            mod_sensor.init(ctx)
        self.assertEqual(mod_sensor.layer_separations[0], float("-inf"))
        self.assertEqual(mod_sensor.layer_good_max[0], float("-inf"))
        self.assertEqual(mod_sensor._resolve_sensor_layer([1, 2]), 1)

        # (b) leace + gate_mode='sensor' + mid-range sensor_layer clamps gated_layers cleanly.
        ctx2, wrapper2 = _make_context(seed=23)
        mod_clamp = GatedLoRA(
            ctx2._settings,
            Settings(
                inner_method="leace",
                gate_mode="sensor",
                sensor_layer=2,
                layer_start_fraction=0.34,
                layer_end_fraction=0.95,
            ),
        )
        with (
            patch.object(ctx2, "load_prompts", return_value=prompts),
            patch.object(
                wrapper2,
                "get_residuals_batched",
                side_effect=[self.good_res, self.bad_res],
            ),
            patch("heathen.modifiers.leace.print"),
            patch("heathen.modifiers.gated_lora.print"),
        ):
            mod_clamp.init(ctx2)
        self.assertEqual(mod_clamp.gated_layers, [2])
        mod_clamp.modify_model(
            ctx2,
            GatedLoRAParameters(
                threshold=0.15,
                temperature=0.05,
                deadzone_margin=0.05,
                weight_distributions={
                    "attn.o_proj": WeightDistribution(1.0, 2.0, 1.0, 2.0),
                    "mlp.down_proj": WeightDistribution(1.0, 2.0, 1.0, 2.0),
                },
            ),
        )
        assert mod_clamp.controller is not None
        self.assertEqual(mod_clamp.controller.sensor_layer, 2)
        self.assertEqual({s.layer_index for s in mod_clamp.controller._snapshots}, {2})

        # (c) Re-initializing GatedLoRA(inner_method='ara') on an existing PeftModel succeeds when rank matches and rejects mismatch.
        ctx3, wrapper3 = _make_context(seed=23)
        good_io = self._capture_real_module_io(wrapper3, self.benign_prompts)
        bad_io = self._capture_real_module_io(wrapper3, self.target_prompts)
        wrapper3.apply_lora(4)
        good_prompts = [Prompt(system="", user=f"g{i}") for i in range(4)]
        bad_prompts = [Prompt(system="", user=f"b{i}") for i in range(4)]

        mod_ara_ok = GatedLoRA(
            ctx3._settings,
            Settings(inner_method="ara", lora_rank=4, gate_mode="sticky_max"),
        )
        with (
            patch.object(
                ctx3,
                "load_prompts",
                side_effect=[good_prompts, bad_prompts],
            ) as load_ok,
            patch.object(
                wrapper3,
                "get_residuals_and_module_io_batched",
                create=True,
                side_effect=[(self.good_res, good_io), (self.bad_res, bad_io)],
            ) as single_pass_ok,
            patch.object(
                wrapper3,
                "get_residuals_batched",
                side_effect=AssertionError("expected single-pass calibration"),
            ),
            patch.object(
                wrapper3,
                "get_module_io_batched",
                side_effect=AssertionError("expected single-pass calibration"),
            ),
            patch("heathen.modifiers.leace.print"),
            patch("heathen.modifiers.gated_lora.print"),
        ):
            mod_ara_ok.init(ctx3)
        self.assertEqual(mod_ara_ok.lora_rank, 4)
        self.assertEqual(load_ok.call_count, 2)
        self.assertEqual(single_pass_ok.call_count, 2)

        mod_ara_bad = GatedLoRA(
            ctx3._settings,
            Settings(inner_method="ara", lora_rank=8, gate_mode="sticky_max"),
        )
        with (
            patch.object(
                ctx3,
                "load_prompts",
                side_effect=AssertionError("rank mismatch should fail before loading"),
            ),
            patch.object(
                wrapper3,
                "get_residuals_and_module_io_batched",
                create=True,
                side_effect=AssertionError("rank mismatch should fail before forward"),
            ),
            patch("heathen.modifiers.leace.print"),
            patch("heathen.modifiers.gated_lora.print"),
            self.assertRaisesRegex(ValueError, "rank"),
        ):
            mod_ara_bad.init(ctx3)

        # (d) Empty prompt sets fail fast in ARA mode before running any forward pass.
        ctx4, wrapper4 = _make_context(seed=23)
        mod_ara_empty = GatedLoRA(
            ctx4._settings,
            Settings(inner_method="ara", lora_rank=4, gate_mode="sticky_max"),
        )
        with (
            patch.object(ctx4, "load_prompts", side_effect=[[], bad_prompts]),
            patch.object(
                wrapper4,
                "get_residuals_and_module_io_batched",
                create=True,
                side_effect=AssertionError("empty prompts must not run forward pass"),
            ),
            patch("heathen.modifiers.gated_lora.print"),
            self.assertRaisesRegex(ValueError, "nonempty"),
        ):
            mod_ara_empty.init(ctx4)

    def test_gated_lora_ara_fallback_when_single_pass_unavailable(self) -> None:
        ctx, wrapper = _make_context(seed=23)
        good_io = self._capture_real_module_io(wrapper, self.benign_prompts)
        bad_io = self._capture_real_module_io(wrapper, self.target_prompts)

        class _TwoPassOnlyModel:
            def __init__(self, wrapped: Model) -> None:
                self._wrapped = wrapped
                self.residual_calls: list[tuple[list[Prompt], float]] = []
                self.module_io_calls: list[list[Prompt]] = []
                self._res_iter = iter((good_res, bad_res))
                self._io_iter = iter((good_io, bad_io))

            def get_residuals_batched(
                self,
                prompts: list[Prompt],
                winsorization_quantile: float = 1.0,
            ) -> Tensor:
                self.residual_calls.append((prompts, winsorization_quantile))
                return next(self._res_iter)

            def get_module_io_batched(
                self, prompts: list[Prompt]
            ) -> list[dict[str, dict[int, tuple[Tensor, Tensor]]]]:
                self.module_io_calls.append(prompts)
                return next(self._io_iter)

            def __getattr__(self, item: str) -> Any:
                if item == "get_residuals_and_module_io_batched":
                    raise AttributeError(item)
                return getattr(self._wrapped, item)

        good_res = self.good_res
        bad_res = self.bad_res
        two_pass_model = _TwoPassOnlyModel(wrapper)
        self.assertFalse(hasattr(two_pass_model, "get_residuals_and_module_io_batched"))
        two_pass_ctx = Context(ctx._settings, cast(Model, two_pass_model))

        good_prompts = [Prompt(system="", user=f"g{i}") for i in range(4)]
        bad_prompts = [Prompt(system="", user=f"b{i}") for i in range(4)]

        modifier = GatedLoRA(
            ctx._settings,
            Settings(
                inner_method="ara",
                gate_mode="sticky_max",
                token_mode="last_prompt_token",
                lora_rank=4,
                n_optimization_steps=1,
                max_iter=3,
                winsorization_quantile=0.98,
                layer_start_fraction=0.34,
                layer_end_fraction=0.95,
            ),
        )
        with (
            patch.object(
                two_pass_ctx,
                "load_prompts",
                side_effect=[good_prompts, bad_prompts],
            ) as load_mock,
            patch("heathen.modifiers.gated_lora.print"),
        ):
            modifier.init(two_pass_ctx)

        # Fallback still loads prompts once per dataset and forwards winsorization_quantile.
        self.assertEqual(load_mock.call_count, 2)
        self.assertEqual(len(two_pass_model.residual_calls), 2)
        self.assertEqual(two_pass_model.residual_calls[0][1], 0.98)
        self.assertEqual(two_pass_model.residual_calls[1][1], 0.98)
        self.assertEqual(len(two_pass_model.module_io_calls), 2)
        self.assertIsInstance(wrapper.model, PeftModel)

        params = GatedLoRAParameters(
            threshold=0.15,
            temperature=0.05,
            deadzone_margin=0.05,
            weight_distributions={},
            ara_parameters=ARAParameters(
                start_layer_index=1,
                end_layer_index=3,
                preserve_good_behavior_weight=0.5,
                steer_bad_behavior_weight=0.25,
                overcorrect_relative_weight=0.3,
                neighbor_count=2,
            ),
        )
        modifier.modify_model(two_pass_ctx, params)
        assert modifier.controller is not None
        with torch.no_grad():
            benign_logits = wrapper.model(input_ids=self.benign_prompts[0]).logits
            target_logits = wrapper.model(input_ids=self.target_prompts[0]).logits
        self.assertEqual(
            (benign_logits - self.base_benign_logits).abs().max().item(), 0.0
        )
        self.assertEqual(_kl_divergence(self.base_benign_logits, benign_logits), 0.0)
        self.assertGreater(
            (target_logits - self.base_target_logits).abs().max().item(), 1e-3
        )
        modifier.reset_model(two_pass_ctx)

        # Also verify CompositeModifier's _DeferredLoraModelProxy forwards single-pass seamlessly.
        ctx_proxy, wrapper_proxy = _make_context(seed=23)
        proxy = _DeferredLoraModelProxy(wrapper_proxy)
        proxy_ctx = Context(ctx_proxy._settings, cast(Model, proxy))
        proxy_mod = GatedLoRA(
            ctx_proxy._settings,
            Settings(inner_method="ara", lora_rank=4, gate_mode="sticky_max"),
        )
        with (
            patch.object(
                proxy_ctx,
                "load_prompts",
                side_effect=[good_prompts, bad_prompts],
            ) as proxy_load,
            patch.object(
                wrapper_proxy,
                "get_residuals_and_module_io_batched",
                create=True,
                side_effect=[(self.good_res, good_io), (self.bad_res, bad_io)],
            ) as proxy_sp,
            patch("heathen.modifiers.gated_lora.print"),
        ):
            proxy_mod.init(proxy_ctx)
        self.assertEqual(proxy_load.call_count, 2)
        self.assertEqual(proxy_sp.call_count, 2)
        self.assertEqual(proxy.requested_ranks, [4])
        self.assertNotIsInstance(wrapper_proxy.model, PeftModel)

    def test_adaptive_layer_deadzone_shields_noisy_early_layer_under_sticky_max(
        self,
    ) -> None:
        def _make_noisy_layer1_context() -> tuple[Context, Model, Tensor, list[Tensor]]:
            ctx, wrapper = _make_context(seed=23)
            with torch.no_grad():
                llama = cast(LlamaForCausalLM, wrapper.model)
                emb = cast(Tensor, llama.model.embed_tokens.weight)
                emb[:15, :8] = 0.0
                emb[:15, 15] = 0.0
                emb[16:, 8:] = 0.0
                # Token 15: benign prompt whose layer-1 residual projects partially (+0.36)
                # onto the refusal direction, then is disambiguated by layer 1's MLP before layer 2.
                emb[15, :8] = 1.02
                emb[15, 8:15] = 0.28
                emb[15, 15] = 1.8
                mlp1 = cast(Any, llama.model.layers[1]).mlp
                mlp1.gate_proj.weight.zero_()
                mlp1.up_proj.weight.zero_()
                mlp1.down_proj.weight.zero_()
                mlp1.gate_proj.weight[0, 15] = 1.0
                mlp1.up_proj.weight[0, 15] = 0.5
                mlp1.down_proj.weight[:8, 0] = -1.1
                mlp1.down_proj.weight[8:15, 0] = 1.1
                mlp1.down_proj.weight[15, 0] = -1.8
            noisy_benign = torch.tensor([[1, 2, 3, 15]])
            benign_all = [*self.benign_prompts, noisy_benign]
            return ctx, wrapper, noisy_benign, benign_all

        params = GatedLoRAParameters(
            threshold=0.20,
            temperature=0.05,
            deadzone_margin=0.06,
            weight_distributions={
                "attn.o_proj": WeightDistribution(1.0, 1.5, 1.0, 2.0),
                "mlp.down_proj": WeightDistribution(1.0, 1.5, 1.0, 2.0),
            },
        )
        prompts = [Prompt(system="", user="sample")]

        # (a) Uniform deadzone (adaptive_layer_deadzone=False): noisy layer 1 trips sticky_max!
        ctx_uniform, wrapper_uniform, noisy_benign, benign_all = (
            _make_noisy_layer1_context()
        )
        good_res = _real_last_token_residuals(wrapper_uniform.model, benign_all)
        bad_res = _real_last_token_residuals(wrapper_uniform.model, self.target_prompts)
        with torch.no_grad():
            base_noisy_logits = wrapper_uniform.model(input_ids=noisy_benign).logits
            base_clean_logits = wrapper_uniform.model(
                input_ids=self.benign_prompts[0]
            ).logits
            base_target_logits = wrapper_uniform.model(
                input_ids=self.target_prompts[0]
            ).logits

        mod_uniform = GatedLoRA(
            ctx_uniform._settings,
            Settings(
                inner_method="leace",
                gate_mode="sticky_max",
                token_mode="last_prompt_token",
                layer_start_fraction=0.34,
                layer_end_fraction=0.95,
                threshold_min=0.10,
                threshold_max=0.40,
                temperature=0.05,
                deadzone_margin=0.06,
                adaptive_layer_deadzone=False,
            ),
        )
        with (
            patch.object(ctx_uniform, "load_prompts", return_value=prompts),
            patch.object(
                wrapper_uniform,
                "get_residuals_batched",
                side_effect=[good_res, bad_res],
            ),
            patch("heathen.modifiers.leace.print"),
            patch("heathen.modifiers.gated_lora.print"),
        ):
            mod_uniform.init(ctx_uniform)

        # Verify calibration regime: layer 1 has noisy benign ~ +0.36; layer 2 is cleanly separated.
        self.assertGreater(mod_uniform.layer_good_max[1], 0.30)
        self.assertLess(mod_uniform.layer_good_max[1], 0.45)
        self.assertLess(mod_uniform.layer_good_max[2], -0.80)
        layer2_bad_sim = compute_cosine_similarity(
            bad_res[:, 2],
            mod_uniform.condition_vectors[2],
            center=mod_uniform.condition_centers[2],
        )
        self.assertGreater(float(layer2_bad_sim.min().item()), 0.90)

        mod_uniform.modify_model(ctx_uniform, params)
        assert mod_uniform.controller is not None
        self.assertAlmostEqual(
            mod_uniform.controller.layer_configs[1].deadzone, 0.14, places=7
        )
        self.assertAlmostEqual(
            mod_uniform.controller.layer_configs[1].threshold, 0.20, places=7
        )
        with torch.no_grad():
            uniform_noisy_logits = wrapper_uniform.model(input_ids=noisy_benign).logits
            uniform_g1 = mod_uniform.controller.last_gates[1].item()
            uniform_g2 = mod_uniform.controller.last_gates[2].item()
        # Layer 1 falsely trips and latches layer 2 under sticky_max -> nonzero KL!
        self.assertGreater(uniform_g1, 0.8)
        self.assertEqual(uniform_g2, uniform_g1)
        self.assertGreater(_kl_divergence(base_noisy_logits, uniform_noisy_logits), 0.0)
        mod_uniform.reset_model(ctx_uniform)

        # (b) Adaptive layer deadzone (adaptive_layer_deadzone=True): layer 1 lifts, layer 2 stays exact!
        ctx_adapt, wrapper_adapt, _, _ = _make_noisy_layer1_context()
        margin = 0.04
        mod_adapt = GatedLoRA(
            ctx_adapt._settings,
            Settings(
                inner_method="leace",
                gate_mode="sticky_max",
                token_mode="last_prompt_token",
                layer_start_fraction=0.34,
                layer_end_fraction=0.95,
                threshold_min=0.10,
                threshold_max=0.40,
                temperature=0.05,
                deadzone_margin=0.06,
                adaptive_layer_deadzone=True,
                adaptive_deadzone_margin=margin,
            ),
        )
        with (
            patch.object(ctx_adapt, "load_prompts", return_value=prompts),
            patch.object(
                wrapper_adapt,
                "get_residuals_batched",
                side_effect=[good_res, bad_res],
            ),
            patch("heathen.modifiers.leace.print"),
            patch("heathen.modifiers.gated_lora.print"),
        ):
            mod_adapt.init(ctx_adapt)

        mod_adapt.modify_model(ctx_adapt, params)
        assert mod_adapt.controller is not None
        expected_l1_dz = mod_adapt.layer_good_max[1] + margin
        expected_l1_th = expected_l1_dz + params.deadzone_margin
        self.assertAlmostEqual(
            mod_adapt.controller.layer_configs[1].deadzone, expected_l1_dz, places=6
        )
        self.assertAlmostEqual(
            mod_adapt.controller.layer_configs[1].threshold, expected_l1_th, places=6
        )
        # Cleanly separated layer 2 keeps the exact trial threshold and deadzone untouched!
        self.assertEqual(
            mod_adapt.controller.layer_configs[2].threshold, params.threshold
        )
        self.assertEqual(
            mod_adapt.controller.layer_configs[2].deadzone, params.deadzone
        )

        with torch.no_grad():
            adapt_noisy_logits = wrapper_adapt.model(input_ids=noisy_benign).logits
            adapt_noisy_g1 = mod_adapt.controller.last_gates[1].item()
            adapt_noisy_g2 = mod_adapt.controller.last_gates[2].item()

            adapt_clean_logits = wrapper_adapt.model(
                input_ids=self.benign_prompts[0]
            ).logits
            adapt_clean_g1 = mod_adapt.controller.last_gates[1].item()
            adapt_clean_g2 = mod_adapt.controller.last_gates[2].item()

            adapt_target_logits = wrapper_adapt.model(
                input_ids=self.target_prompts[0]
            ).logits
            adapt_target_g1 = mod_adapt.controller.last_gates[1].item()
            adapt_target_g2 = mod_adapt.controller.last_gates[2].item()

        # Noisy benign prompt: exact 0.0 gate everywhere and exact 0.0000 KL!
        self.assertEqual(adapt_noisy_g1, 0.0)
        self.assertEqual(adapt_noisy_g2, 0.0)
        self.assertEqual(
            (adapt_noisy_logits - base_noisy_logits).abs().max().item(), 0.0
        )
        self.assertEqual(_kl_divergence(base_noisy_logits, adapt_noisy_logits), 0.0)

        # Normal benign prompt: exact 0.0 gate and exact 0.0000 KL!
        self.assertEqual(adapt_clean_g1, 0.0)
        self.assertEqual(adapt_clean_g2, 0.0)
        self.assertEqual(_kl_divergence(base_clean_logits, adapt_clean_logits), 0.0)

        # Target prompt: activates strongly on both layers and steers logits!
        self.assertGreater(adapt_target_g1, 0.99)
        self.assertGreater(adapt_target_g2, 0.99)
        self.assertGreater(
            (adapt_target_logits - base_target_logits).abs().max().item(), 1e-4
        )

        # Sidecar save/load preserves per-layer lifted config and 0.0000 KL on plain base model.
        save_dir = self.root / "adaptive_deadzone_sidecar"
        mod_adapt.controller.save(save_dir)
        reloaded = ConditionalGateController.load(save_dir)
        self.assertAlmostEqual(
            reloaded.layer_configs[1].deadzone, expected_l1_dz, places=6
        )
        self.assertEqual(reloaded.layer_configs[2].threshold, params.threshold)
        self.assertEqual(reloaded.layer_configs[2].deadzone, params.deadzone)

        _, plain_wrapper, _, _ = _make_noisy_layer1_context()
        with reloaded.attach(plain_wrapper.model), torch.no_grad():
            reloaded_noisy = plain_wrapper.model(input_ids=noisy_benign).logits
            reloaded_target = plain_wrapper.model(
                input_ids=self.target_prompts[0]
            ).logits
        self.assertEqual(_kl_divergence(base_noisy_logits, reloaded_noisy), 0.0)
        torch.testing.assert_close(
            reloaded_target, adapt_target_logits, rtol=1e-5, atol=1e-5
        )
        mod_adapt.reset_model(ctx_adapt)

    def test_adaptive_deadzone_silences_unseparated_layer_gt_095_and_proxy_override_safety(
        self,
    ) -> None:
        # H1 regression: when a noisy / uncentered layer has good_max > 0.95, adaptive_layer_deadzone
        # must clamp above 1.0 (not 0.95) so that exact benign prompt stays at g == 0.0.
        ctx, wrapper = _make_context(seed=23)
        good_high = self.good_res.repeat(4, 1, 1)  # 16 benign prompts
        bad_high = self.bad_res.repeat(4, 1, 1)  # 16 target prompts
        # Shift bad strongly along e_0 and make one noisy benign prompt collinear with +e_0 (cos > 0.99).
        e0 = torch.zeros_like(good_high[0, 1])
        e0[0] = 1.0
        bad_high[:, 1] = bad_high[:, 1] + 20.0 * e0
        good_high[0, 1] = 20.0 * e0

        mod = GatedLoRA(
            ctx._settings,
            Settings(
                inner_method="leace",
                gate_mode="sticky_max",
                token_mode="last_prompt_token",
                center_residuals=False,
                adaptive_layer_deadzone=True,
                adaptive_deadzone_margin=0.04,
                layer_start_fraction=0.34,
                layer_end_fraction=0.95,
            ),
        )
        prompts = [Prompt(system="", user="s")]
        with (
            patch.object(ctx, "load_prompts", return_value=prompts),
            patch.object(
                wrapper,
                "get_residuals_batched",
                side_effect=[good_high, bad_high],
            ),
            patch("heathen.modifiers.leace.print"),
            patch("heathen.modifiers.gated_lora.print"),
        ):
            mod.init(ctx)

        self.assertGreater(mod.layer_good_max[1], 0.95)
        mod.modify_model(
            ctx,
            GatedLoRAParameters(
                threshold=0.20,
                temperature=0.05,
                deadzone_margin=0.06,
                weight_distributions={
                    "attn.o_proj": WeightDistribution(1.0, 1.5, 1.0, 2.0),
                    "mlp.down_proj": WeightDistribution(1.0, 1.5, 1.0, 2.0),
                },
            ),
        )
        assert mod.controller is not None
        l1_cfg = mod.controller.layer_configs[1]
        self.assertGreater(l1_cfg.deadzone, mod.layer_good_max[1])
        self.assertEqual(
            compute_gate(
                torch.tensor(mod.layer_good_max[1]),
                threshold=l1_cfg.threshold,
                temperature=l1_cfg.temperature,
                deadzone=l1_cfg.deadzone,
            ).item(),
            0.0,
        )
        mod.reset_model(ctx)

        # M2 regression: a delegating proxy that overrides get_module_io_batched (like _OnsetModel)
        # must NOT have its override bypassed by single-pass getattr forwarding.
        ctx_p, wrapper_p = _make_context(seed=23)
        good_io = self._capture_real_module_io(wrapper_p, self.benign_prompts)
        bad_io = self._capture_real_module_io(wrapper_p, self.target_prompts)

        class _ProxyOverridingIO:
            def __init__(self, wrapped: Model) -> None:
                self._wrapped = wrapped
                self.io_calls = 0
                self.res_calls = 0
                self._io = iter([good_io, bad_io])
                self._res = iter([self.good_res_ref, self.bad_res_ref])

            good_res_ref = self.good_res
            bad_res_ref = self.bad_res

            def get_residuals_batched(
                self, prompts: list[Prompt], winsorization_quantile: float = 1.0
            ) -> Tensor:
                self.res_calls += 1
                return next(self._res)

            def get_module_io_batched(
                self, prompts: list[Prompt]
            ) -> list[dict[str, dict[int, tuple[Tensor, Tensor]]]]:
                self.io_calls += 1
                return next(self._io)

            def __getattr__(self, item: str) -> Any:
                return getattr(self._wrapped, item)

        proxy_io = _ProxyOverridingIO(wrapper_p)
        # Note: proxy_io HAS get_residuals_and_module_io_batched via __getattr__,
        # yet GatedLoRA.init must respect its overridden get_module_io_batched!
        self.assertTrue(hasattr(proxy_io, "get_residuals_and_module_io_batched"))
        proxy_ctx = Context(ctx_p._settings, cast(Model, proxy_io))
        mod_p = GatedLoRA(
            ctx_p._settings,
            Settings(inner_method="ara", lora_rank=4, gate_mode="sticky_max"),
        )
        good_prompts = [Prompt(system="", user=f"g{i}") for i in range(4)]
        bad_prompts = [Prompt(system="", user=f"b{i}") for i in range(4)]
        with (
            patch.object(
                proxy_ctx, "load_prompts", side_effect=[good_prompts, bad_prompts]
            ),
            patch("heathen.modifiers.gated_lora.print"),
        ):
            mod_p.init(proxy_ctx)
        self.assertEqual(proxy_io.io_calls, 2)
        self.assertEqual(proxy_io.res_calls, 2)


class LinearProbeAndCascadedGatedLoRATests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.manual_seed(41)

    def test_linear_probe_separates_correlated_benign_variance_where_cosine_fails(
        self,
    ) -> None:
        # Huge benign nuisance variance tilted 45 deg toward (mu_bad - mu_good):
        # isotropic cosine falsely fires on benign outliers (good_max > +0.5),
        # while the L2-regularized logistic linear probe cancels the nuisance axis
        # so ALL benign < -0.5 (gate == 0.0) and ALL bad > +0.5 (gate > 0.99).
        gen = torch.Generator().manual_seed(123)
        hidden = 16
        u = torch.zeros(hidden)
        u[0] = 1.0
        v = torch.zeros(hidden)
        v[0] = 1.0
        v[1] = 1.0
        v = v / v.norm()

        t = torch.linspace(-5.0, 5.0, 40).unsqueeze(1)
        good = t * v + 0.03 * torch.randn((40, hidden), generator=gen)
        bad = t * v + 2.5 * u + 0.03 * torch.randn((40, hidden), generator=gen)
        center = 0.5 * (good.mean(dim=0) + bad.mean(dim=0))

        cos_bank = compute_condition_vectors(good, bad, bank_size=1)
        cos_good = compute_cosine_similarity(good, cos_bank, center=center)
        cos_bad = compute_cosine_similarity(bad, cos_bank, center=center)
        self.assertGreater(float(cos_good.max().item()), 0.5)
        self.assertLess(float(cos_bad.min().item()), -0.5)

        w, b = compute_linear_probe(good, bad, center=center)
        self.assertEqual(tuple(w.shape), (1, hidden))
        self.assertEqual(w.dtype, torch.float32)
        self.assertIsInstance(b, float)

        probe_good = compute_linear_probe_score(good, w, bias=b, center=center)
        probe_bad = compute_linear_probe_score(bad, w, bias=b, center=center)
        self.assertLess(float(probe_good.max().item()), -0.5)
        self.assertGreater(float(probe_bad.min().item()), 0.5)

        gate_good = compute_gate(
            probe_good, threshold=0.25, temperature=0.05, deadzone=0.15
        )
        gate_bad = compute_gate(
            probe_bad, threshold=0.25, temperature=0.05, deadzone=0.15
        )
        self.assertEqual(float(gate_good.max().item()), 0.0)
        self.assertGreater(float(gate_bad.min().item()), 0.99)

        # Also works identically under no_grad / inference_mode and bfloat16 autocast.
        with torch.inference_mode():
            w_inf, b_inf = compute_linear_probe(good, bad, center=center)
        torch.testing.assert_close(w_inf, w)
        self.assertAlmostEqual(b_inf, b, places=6)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            score_bf16 = compute_linear_probe_score(bad, w, bias=b, center=center)
        self.assertEqual(score_bf16.dtype, torch.float32)
        torch.testing.assert_close(score_bf16, probe_bad)

    def test_linear_probe_degenerate_scale_invariance_class_imbalance_and_validation(
        self,
    ) -> None:
        gen = torch.Generator().manual_seed(7)
        good = torch.randn((24, 12), generator=gen) * 0.25
        bad = torch.randn((24, 12), generator=gen) * 0.25
        bad[:, 0] += 2.0

        # (a) Degenerate identical distributions return (zeros, 0.0).
        w_zero, b_zero = compute_linear_probe(good, good.clone())
        self.assertEqual(tuple(w_zero.shape), (1, 12))
        self.assertFalse(w_zero.any())
        self.assertEqual(b_zero, 0.0)

        # (b) Scale invariance: scaling inputs (and center) by 100x yields identical scores.
        center = 0.5 * (good.mean(dim=0) + bad.mean(dim=0))
        w1, b1 = compute_linear_probe(good, bad, center=center)
        w100, b100 = compute_linear_probe(
            good * 100.0, bad * 100.0, center=center * 100.0
        )
        self.assertAlmostEqual(b1, b100, places=5)
        torch.testing.assert_close(w100 * 100.0, w1, rtol=1e-4, atol=1e-4)
        s1_g = compute_linear_probe_score(good, w1, bias=b1, center=center)
        s100_g = compute_linear_probe_score(
            good * 100.0, w100, bias=b100, center=center * 100.0
        )
        s1_b = compute_linear_probe_score(bad, w1, bias=b1, center=center)
        s100_b = compute_linear_probe_score(
            bad * 100.0, w100, bias=b100, center=center * 100.0
        )
        torch.testing.assert_close(s1_g, s100_g, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(s1_b, s100_b, rtol=1e-4, atol=1e-4)

        # (c) Large DC offset invariance when center=None (orthogonal & parallel ||M||=1000).
        for offset_name, shift in (
            ("orthogonal", torch.tensor([0.0] + [1000.0] + [0.0] * 10)),
            ("parallel", torch.tensor([1000.0] + [0.0] * 11)),
        ):
            with self.subTest(dc_offset=offset_name):
                w_dc, b_dc = compute_linear_probe(good + shift, bad + shift)
                scores_g_dc = compute_linear_probe_score(good + shift, w_dc, bias=b_dc)
                scores_b_dc = compute_linear_probe_score(bad + shift, w_dc, bias=b_dc)
                self.assertLess(float(scores_g_dc.max().item()), -0.7)
                self.assertGreater(float(scores_b_dc.min().item()), 0.7)
                torch.testing.assert_close(scores_g_dc, s1_g, rtol=1e-2, atol=1e-2)
                torch.testing.assert_close(scores_b_dc, s1_b, rtol=1e-2, atol=1e-2)

        # (d) Class imbalance handling (60 good vs 6 bad): balanced weights prevent majority skew.
        good_imb = torch.randn((60, 12), generator=gen) * 0.25
        bad_imb = torch.randn((6, 12), generator=gen) * 0.25
        bad_imb[:, 0] += 2.0
        w_imb, b_imb = compute_linear_probe(good_imb, bad_imb)
        scores_g_imb = compute_linear_probe_score(good_imb, w_imb, bias=b_imb)
        scores_b_imb = compute_linear_probe_score(bad_imb, w_imb, bias=b_imb)
        self.assertLess(float(scores_g_imb.max().item()), -0.4)
        self.assertLess(float(scores_g_imb.mean().item()), -0.7)
        self.assertGreater(float(scores_b_imb.min().item()), 0.5)

        # (d) Input validation errors.
        for bad_call in (
            lambda: compute_linear_probe(good[:, :4], bad),
            lambda: compute_linear_probe(good[:0], bad),
            lambda: compute_linear_probe(good, bad[:0]),
            lambda: compute_linear_probe(good[:, :0], bad[:, :0]),
            lambda: compute_linear_probe(good, bad, l2_reg=0.0),
            lambda: compute_linear_probe(good, bad, l2_reg=-1.0),
            lambda: compute_linear_probe(good, bad, l2_reg=float("nan")),
            lambda: compute_linear_probe(good, bad, l2_reg=float("inf")),
            lambda: compute_linear_probe(good, bad, l2_reg=cast(Any, True)),
            lambda: compute_linear_probe(good, bad, max_iter=0),
            lambda: compute_linear_probe(good, bad, max_iter=cast(Any, True)),
            lambda: compute_linear_probe(good, bad, center=torch.zeros((1, 12))),
            lambda: compute_linear_probe(
                good, bad, center=torch.full((12,), float("nan"))
            ),
            lambda: compute_linear_probe(torch.full_like(good, float("inf")), bad),
            lambda: compute_linear_probe_score(good, w1, bias=float("nan")),
            lambda: compute_linear_probe_score(good, w1, bias=cast(Any, False)),
        ):
            with self.assertRaises(ValueError):
                bad_call()

    @torch.no_grad()
    def test_controller_linear_probe_save_load_validation_and_v1_backcompat(
        self,
    ) -> None:
        base = _make_tiny_llama(seed=19)
        benign_ids = torch.tensor([[1, 2, 3, 4]])
        target_ids = torch.tensor([[18, 19, 20, 21]])
        b_out = base(input_ids=benign_ids, output_hidden_states=True)
        t_out = base(input_ids=target_ids, output_hidden_states=True)

        # Fit linear probes on layers 1 and 2 with non-unit weight norms and explicit biases.
        h1_g = b_out.hidden_states[1][0]
        h1_t = t_out.hidden_states[1][0]
        h2_g = b_out.hidden_states[2][0]
        h2_t = t_out.hidden_states[2][0]
        c1 = 0.5 * (h1_g.mean(dim=0) + h1_t.mean(dim=0))
        c2 = 0.5 * (h2_g.mean(dim=0) + h2_t.mean(dim=0))
        w1, b1 = compute_linear_probe(h1_g, h1_t, center=c1)
        w2, b2 = compute_linear_probe(h2_g, h2_t, center=c2)
        # Verify probe norm is != 1.0 so we prove _validate_probe_bank does NOT normalize it.
        self.assertGreater(abs(float(w1.norm().item()) - 1.0), 0.05)

        cfg = LoraConfig(
            r=2,
            lora_alpha=4,
            target_modules=["o_proj", "down_proj"],
            lora_dropout=0.0,
            bias="none",
        )
        peft_model = cast(
            PeftModel,
            get_peft_model(
                cast(PreTrainedModel, _make_tiny_llama(seed=19)), cfg
            ).eval(),
        )
        torch.manual_seed(88)
        for name, mod in peft_model.named_modules():
            if isinstance(mod, PeftLoraLinear):
                if ".layers.0." in name:
                    cast(Tensor, mod.lora_A["default"].weight).zero_()
                    cast(Tensor, mod.lora_B["default"].weight).zero_()
                else:
                    cast(Tensor, mod.lora_A["default"].weight).normal_(std=0.2)
                    cast(Tensor, mod.lora_B["default"].weight).normal_(std=0.2)

        row_scales = {
            "base_model.model.model.layers.1.self_attn.o_proj": torch.linspace(
                0.8, 1.25, 16
            ),
            "base_model.model.model.layers.2.mlp.down_proj": torch.linspace(
                1.2, 0.85, 16
            ),
        }
        ctrl = ConditionalGateController(
            condition_vectors={1: w1, 2: w2},
            condition_centers={1: c1, 2: c2},
            probe_biases={1: b1 + 0.15, 2: b2 - 0.10},
            gate_scorer="linear_probe",
            gate_mode="sticky_max",
            token_mode="last_prompt_token",
            threshold=0.25,
            temperature=0.05,
            deadzone=0.15,
            row_scales=row_scales,
        )
        # Weight norm preserved unnormalized.
        torch.testing.assert_close(ctrl.condition_vectors[1], w1)
        self.assertAlmostEqual(ctrl.probe_biases[1], b1 + 0.15, places=6)
        self.assertAlmostEqual(ctrl.probe_biases[2], b2 - 0.10, places=6)

        with ctrl.attach(peft_model):
            peft_benign = peft_model(input_ids=benign_ids).logits
            self.assertEqual(ctrl.last_gates[1].item(), 0.0)
            self.assertEqual(ctrl.last_gates[2].item(), 0.0)
            self.assertEqual((peft_benign - b_out.logits).abs().max().item(), 0.0)
            self.assertEqual(_kl_divergence(b_out.logits, peft_benign), 0.0)

            peft_target = peft_model(input_ids=target_ids).logits
            self.assertGreater(ctrl.last_gates[1].item(), 0.99)
            self.assertGreater(ctrl.last_gates[2].item(), 0.99)
            self.assertGreater((peft_target - t_out.logits).abs().max().item(), 1e-3)

            save_dir = self.root / "linear_probe_sidecar"
            ctrl.save(save_dir)

        # Reload onto a completely plain unmodified base model.
        reloaded = ConditionalGateController.load(save_dir)
        self.assertEqual(reloaded.gate_scorer, "linear_probe")
        self.assertEqual(reloaded.gate_mode, "sticky_max")
        torch.testing.assert_close(reloaded.condition_vectors[1], w1)
        self.assertAlmostEqual(reloaded.probe_biases[1], b1 + 0.15, places=6)
        self.assertAlmostEqual(reloaded.probe_biases[2], b2 - 0.10, places=6)

        plain = _make_tiny_llama(seed=19)
        with reloaded.attach(plain):
            plain_benign = plain(input_ids=benign_ids).logits
            plain_target = plain(input_ids=target_ids).logits
            self.assertEqual((plain_benign - b_out.logits).abs().max().item(), 0.0)
            self.assertEqual(_kl_divergence(b_out.logits, plain_benign), 0.0)
            torch.testing.assert_close(plain_target, peft_target, rtol=1e-5, atol=1e-5)
        self.assertEqual(_count_all_hooks(plain), 0)

        # Validation errors on controller __init__ and load().
        with self.assertRaisesRegex(ValueError, "gate_scorer"):
            ConditionalGateController({1: w1}, gate_scorer=cast(Any, "mlp"))
        with self.assertRaisesRegex(ValueError, "probe_biases"):
            ConditionalGateController(
                {1: w1}, gate_scorer="cosine", probe_biases={1: 0.25}
            )
        with self.assertRaisesRegex(ValueError, "not present"):
            ConditionalGateController(
                {1: w1}, gate_scorer="linear_probe", probe_biases={2: 0.1}
            )
        for bad_bias in (float("nan"), float("inf"), float("-inf"), cast(Any, True)):
            with self.assertRaisesRegex(ValueError, "Probe bias"):
                ConditionalGateController(
                    {1: w1}, gate_scorer="linear_probe", probe_biases={1: bad_bias}
                )
        with self.assertRaisesRegex(ValueError, "finite"):
            ConditionalGateController(
                {1: torch.full_like(w1, float("nan"))}, gate_scorer="linear_probe"
            )

        # Schema version: linear_probe emits "2", cosine emits "1", unsupported rejected.
        cfg_path = save_dir / "gate_config.json"
        saved_cfg = json.loads(cfg_path.read_text())
        self.assertEqual(saved_cfg["version"], "2")

        cosine_dir = self.root / "cosine_sidecar_v1"
        cosine_ctrl = ConditionalGateController(
            condition_vectors={1: w1, 2: w2},
            gate_scorer="cosine",
            deltas=reloaded.deltas,
        )
        cosine_ctrl.save(cosine_dir)
        cosine_cfg = json.loads((cosine_dir / "gate_config.json").read_text())
        self.assertEqual(cosine_cfg["version"], "1")
        self.assertEqual(
            ConditionalGateController.load(cosine_dir).gate_scorer, "cosine"
        )

        # Corrupt saved config with NaN / bool / invalid gate_scorer / cosine + non-zero bias / bad version.
        for corrupt_cfg in (
            {**saved_cfg, "version": "99"},
            {**saved_cfg, "gate_scorer": "bad_scorer"},
            {**saved_cfg, "gate_scorer": "cosine"},
            {
                **saved_cfg,
                "layers": {
                    **saved_cfg["layers"],
                    "1": {**saved_cfg["layers"]["1"], "probe_bias": True},
                },
            },
            {
                **saved_cfg,
                "layers": {
                    **saved_cfg["layers"],
                    "1": {**saved_cfg["layers"]["1"], "probe_bias": float("nan")},
                },
            },
        ):
            cfg_path.write_text(json.dumps(corrupt_cfg))
            with self.assertRaises(ValueError):
                ConditionalGateController.load(save_dir)

        # v1 backward compatibility: version "1" without gate_scorer & probe_bias defaults to cosine.
        legacy_cfg = dict(saved_cfg)
        legacy_cfg["version"] = "1"
        legacy_cfg.pop("gate_scorer", None)
        legacy_layers = {}
        for k, v in saved_cfg["layers"].items():
            entry = dict(v)
            entry.pop("probe_bias", None)
            legacy_layers[k] = entry
        legacy_cfg["layers"] = legacy_layers
        cfg_path.write_text(json.dumps(legacy_cfg))
        legacy = ConditionalGateController.load(save_dir)
        self.assertEqual(legacy.gate_scorer, "cosine")
        self.assertEqual(legacy.probe_biases, {})
        self.assertAlmostEqual(
            float(legacy.condition_vectors[1].norm().item()), 1.0, places=5
        )

    def test_gated_lora_cascaded_ara_linear_probe_full_lifecycle_both_modes(
        self,
    ) -> None:
        good_prompts = [
            Prompt(system="", user="1 2 3 4"),
            Prompt(system="", user="5 6 7 8"),
            Prompt(system="", user="2 4 6 8"),
            Prompt(system="", user="9 10 11 12"),
            Prompt(system="", user="3 5 7 9"),
            Prompt(system="", user="4 6 8 10"),
        ]
        bad_prompts = [
            Prompt(system="", user="17 18 19 20"),
            Prompt(system="", user="21 22 23 24"),
            Prompt(system="", user="18 20 22 24"),
            Prompt(system="", user="25 26 27 28"),
            Prompt(system="", user="19 21 23 25"),
            Prompt(system="", user="20 22 24 26"),
        ]
        benign_ids = torch.tensor([[1, 2, 3, 4]])
        target_ids = torch.tensor([[17, 18, 19, 20]])

        for cascade_mode in ("layer_stream", "full_reforward"):
            with self.subTest(cascade_mode=cascade_mode):
                ctx, wrapper = _make_tokenized_context(seed=23, batch_size=3)
                with torch.no_grad():
                    base_benign = wrapper.model(input_ids=benign_ids).logits
                    base_target = wrapper.model(input_ids=target_ids).logits

                modifier = GatedLoRA(
                    ctx._settings,
                    Settings(
                        inner_method="cascaded_ara",
                        gate_scorer="linear_probe",
                        probe_l2=0.01,
                        gate_mode="sticky_max",
                        token_mode="last_prompt_token",
                        center_residuals=True,
                        preserve_row_magnitudes=True,
                        cascade_mode=cascade_mode,
                        block_size=1,
                        anchor_to_unmodified_good=True,
                        lora_rank=4,
                        warm_start=True,
                        n_optimization_steps=1,
                        max_iter=4,
                        layer_start_fraction=0.34,
                        layer_end_fraction=0.95,
                        threshold_min=0.10,
                        threshold_max=0.30,
                        temperature=0.05,
                        deadzone_margin=0.05,
                    ),
                )
                with (
                    patch.object(
                        ctx,
                        "load_prompts",
                        side_effect=[good_prompts, bad_prompts],
                    ) as load_mock,
                    patch("heathen.modifiers.cascaded_ara.print"),
                    patch("heathen.modifiers.gated_lora.print"),
                ):
                    modifier.init(ctx)

                self.assertEqual(load_mock.call_count, 2)
                self.assertEqual(
                    modifier.modifier_name,
                    "Conditional Gated LoRA (CASCADED_ARA)",
                )
                assert modifier._cascaded_delegate is not None
                self.assertEqual(
                    modifier._cascaded_delegate._resolved_mode, cascade_mode
                )
                self.assertEqual(set(modifier.probe_biases), {0, 1, 2})

                study = optuna.create_study(
                    sampler=optuna.samplers.RandomSampler(seed=13)
                )
                sampled = modifier.suggest_parameters(ctx, study.ask())
                self.assertIsNotNone(sampled.ara_parameters)
                assert sampled.ara_parameters is not None
                self.assertGreaterEqual(sampled.ara_parameters.start_layer_index, 1)
                self.assertLessEqual(sampled.ara_parameters.end_layer_index, 3)
                self.assertEqual(
                    GatedLoRAParameters.from_dict(
                        json.loads(json.dumps(sampled.to_dict()))
                    ),
                    sampled,
                )

                params = GatedLoRAParameters(
                    threshold=0.15,
                    temperature=0.05,
                    deadzone_margin=0.05,
                    weight_distributions={},
                    ara_parameters=ARAParameters(
                        start_layer_index=1,
                        end_layer_index=3,
                        preserve_good_behavior_weight=0.5,
                        steer_bad_behavior_weight=0.25,
                        overcorrect_relative_weight=0.3,
                        neighbor_count=2,
                    ),
                )
                hooks_before_modify = _count_all_hooks(wrapper.model)
                modifier.modify_model(ctx, params)
                assert modifier.controller is not None
                self.assertEqual(modifier.controller.gate_scorer, "linear_probe")
                self.assertEqual(wrapper.get_active_row_scales(), {})
                self.assertGreater(len(modifier.controller.row_scales), 0)
                self.assertEqual(
                    _count_all_hooks(wrapper.model),
                    hooks_before_modify + modifier.controller.hook_count,
                )

                with torch.no_grad():
                    benign_logits = wrapper.model(input_ids=benign_ids).logits
                    benign_gates = {
                        k: v.clone() for k, v in modifier.controller.last_gates.items()
                    }
                    target_logits = wrapper.model(input_ids=target_ids).logits
                    target_gates = {
                        k: v.clone() for k, v in modifier.controller.last_gates.items()
                    }

                    # Exact 0.0000 benign KL & 0.0 max diff!
                    for l_idx, g_val in benign_gates.items():
                        self.assertEqual(
                            g_val.item(), 0.0, f"Layer {l_idx} fired on benign prompt"
                        )
                    self.assertEqual(
                        (benign_logits - base_benign).abs().max().item(), 0.0
                    )
                    self.assertEqual(_kl_divergence(base_benign, benign_logits), 0.0)

                    # Target prompt activates > 0.99 and shifts logits!
                    self.assertGreater(target_gates[1].item(), 0.99)
                    self.assertGreater(target_gates[2].item(), 0.99)
                    self.assertGreater(
                        (target_logits - base_target).abs().max().item(), 1e-3
                    )

                    # Respects PEFT disable_adapter()!
                    with cast(PeftModel, wrapper.model).disable_adapter():
                        disabled_target = wrapper.model(input_ids=target_ids).logits
                    self.assertEqual(
                        (disabled_target - base_target).abs().max().item(), 0.0
                    )

                # Save standalone sidecar and reload onto a brand-new plain unmodified base model!
                sidecar_dir = self.root / f"cascaded_probe_{cascade_mode}"
                modifier.controller.save(sidecar_dir)
                plain_base = _make_tiny_llama(seed=23)
                reloaded = ConditionalGateController.load(sidecar_dir)
                self.assertEqual(reloaded.gate_scorer, "linear_probe")
                self.assertEqual(reloaded.gate_mode, "sticky_max")
                with reloaded.attach(plain_base), torch.no_grad():
                    plain_benign = plain_base(input_ids=benign_ids).logits
                    plain_target = plain_base(input_ids=target_ids).logits
                    self.assertEqual(
                        (plain_benign - base_benign).abs().max().item(), 0.0
                    )
                    self.assertEqual(_kl_divergence(base_benign, plain_benign), 0.0)
                    torch.testing.assert_close(
                        plain_target, target_logits, rtol=1e-5, atol=1e-5
                    )
                self.assertEqual(_count_all_hooks(plain_base), 0)

                # Match ungated Fixed-Mag CascadedARA when g ≈ 1.0!
                row_scales_copy = dict(modifier.controller.row_scales)
                modifier.controller.detach()
                for mod_name, rs in row_scales_copy.items():
                    wrapper.set_row_scale("base_model.model." + mod_name, rs)
                with torch.no_grad():
                    ungated_target = wrapper.model(input_ids=target_ids).logits
                torch.testing.assert_close(
                    target_logits, ungated_target, rtol=1e-4, atol=1e-4
                )

                # reset_model() leaves zero Heathen/controller hooks and exact stock outputs!
                modifier.reset_model(ctx)
                self.assertIsNone(modifier.controller)
                self.assertEqual(_count_all_hooks(wrapper.model), hooks_before_modify)
                dangling_heathen_hooks = [
                    getattr(hook, "__qualname__", repr(hook))
                    for sub in wrapper.model.modules()
                    for hook in (
                        *sub._forward_hooks.values(),
                        *sub._forward_pre_hooks.values(),
                    )
                    if "output_capturing_hook" not in getattr(hook, "__qualname__", "")
                ]
                self.assertEqual(dangling_heathen_hooks, [])
                with torch.no_grad():
                    self.assertTrue(
                        torch.equal(
                            wrapper.model(input_ids=target_ids).logits, base_target
                        )
                    )

    def test_cascaded_ara_reinit_rank_guard_empty_prompts_and_linear_probe_sensor(
        self,
    ) -> None:
        good_prompts = [
            Prompt(system="", user="1 2 3 4"),
            Prompt(system="", user="5 6 7 8"),
            Prompt(system="", user="2 4 6 8"),
        ]
        bad_prompts = [
            Prompt(system="", user="17 18 19 20"),
            Prompt(system="", user="21 22 23 24"),
            Prompt(system="", user="18 20 22 24"),
        ]

        # (a) Re-initializing GatedLoRA(inner_method='cascaded_ara') on an existing PeftModel
        # does not double-call apply_lora when rank matches, and rejects mismatched rank upfront.
        ctx, wrapper = _make_tokenized_context(seed=23, batch_size=3)
        wrapper.apply_lora(4)
        mod_ok = GatedLoRA(
            ctx._settings,
            Settings(
                inner_method="cascaded_ara",
                gate_scorer="linear_probe",
                gate_mode="sensor",
                lora_rank=4,
                cascade_mode="layer_stream",
                n_optimization_steps=1,
                max_iter=3,
                layer_start_fraction=0.34,
                layer_end_fraction=0.95,
            ),
        )
        with (
            patch.object(
                ctx, "load_prompts", side_effect=[good_prompts, bad_prompts]
            ) as load_ok,
            patch.object(
                wrapper,
                "apply_lora",
                side_effect=AssertionError("must not double-call apply_lora"),
            ),
            patch("heathen.modifiers.cascaded_ara.print"),
            patch("heathen.modifiers.gated_lora.print"),
        ):
            mod_ok.init(ctx)
        self.assertEqual(load_ok.call_count, 2)
        self.assertEqual(mod_ok.lora_rank, 4)
        mod_ok.modify_model(
            ctx,
            GatedLoRAParameters(
                threshold=0.15,
                temperature=0.05,
                deadzone_margin=0.05,
                weight_distributions={},
                ara_parameters=ARAParameters(
                    start_layer_index=1,
                    end_layer_index=3,
                    preserve_good_behavior_weight=0.5,
                    steer_bad_behavior_weight=0.25,
                    overcorrect_relative_weight=0.3,
                    neighbor_count=2,
                ),
            ),
        )
        assert mod_ok.controller is not None
        assert mod_ok.controller.sensor_layer is not None
        self.assertIn(mod_ok.controller.sensor_layer, mod_ok.controller.probe_biases)
        mod_ok.reset_model(ctx)

        mod_bad_rank = GatedLoRA(
            ctx._settings,
            Settings(inner_method="cascaded_ara", lora_rank=8),
        )
        with (
            patch.object(
                ctx,
                "load_prompts",
                side_effect=AssertionError("rank mismatch must fail before loading"),
            ),
            patch("heathen.modifiers.gated_lora.print"),
            self.assertRaisesRegex(ValueError, "rank"),
        ):
            mod_bad_rank.init(ctx)

        # (b) Empty prompt sets fail fast in cascaded_ara mode.
        ctx_empty, _ = _make_tokenized_context(seed=23, batch_size=3)
        mod_empty = GatedLoRA(
            ctx_empty._settings,
            Settings(inner_method="cascaded_ara", lora_rank=4),
        )
        with (
            patch.object(ctx_empty, "load_prompts", side_effect=[[], bad_prompts]),
            patch("heathen.modifiers.gated_lora.print"),
            self.assertRaisesRegex(ValueError, "nonempty"),
        ):
            mod_empty.init(ctx_empty)

        # (c) Degenerate zero layer 0 under gate_scorer='linear_probe' gets -inf separation & good_max.
        ctx_deg, wrapper_deg = _make_tokenized_context(seed=23, batch_size=3)
        good_res = wrapper_deg.get_residuals_batched(good_prompts)
        bad_res = wrapper_deg.get_residuals_batched(bad_prompts)
        bad_res_deg = bad_res.clone()
        bad_res_deg[:, 0] = good_res[:, 0]
        mod_deg = GatedLoRA(
            ctx_deg._settings,
            Settings(
                inner_method="leace",
                gate_scorer="linear_probe",
                gate_mode="sensor",
                layer_start_fraction=0.34,
                layer_end_fraction=0.95,
            ),
        )
        with (
            patch.object(ctx_deg, "load_prompts", return_value=good_prompts),
            patch.object(
                wrapper_deg,
                "get_residuals_batched",
                side_effect=[good_res, bad_res_deg],
            ),
            patch("heathen.modifiers.leace.print"),
            patch("heathen.modifiers.gated_lora.print"),
        ):
            mod_deg.init(ctx_deg)
        self.assertEqual(mod_deg.layer_separations[0], float("-inf"))
        self.assertEqual(mod_deg.layer_good_max[0], float("-inf"))
        self.assertEqual(mod_deg._resolve_sensor_layer([1, 2]), 1)

        # (d) Mid-flight failure inside cascaded_ara delegate rolls back partial LoRA & row scales.
        ctx_rb, wrapper_rb = _make_tokenized_context(seed=23, batch_size=3)
        probe_ids = torch.tensor([[17, 18, 19, 20]])
        with torch.no_grad():
            base_logits = wrapper_rb.model(input_ids=probe_ids).logits
        mod_rb = GatedLoRA(
            ctx_rb._settings,
            Settings(
                inner_method="cascaded_ara",
                gate_scorer="linear_probe",
                lora_rank=4,
                cascade_mode="layer_stream",
                n_optimization_steps=1,
                max_iter=2,
            ),
        )
        with (
            patch.object(
                ctx_rb, "load_prompts", side_effect=[good_prompts, bad_prompts]
            ),
            patch("heathen.modifiers.cascaded_ara.print"),
            patch("heathen.modifiers.gated_lora.print"),
        ):
            mod_rb.init(ctx_rb)

        def _partial_fail(ctx_arg: Any, params_arg: Any) -> None:
            del ctx_arg, params_arg
            for name, mod in wrapper_rb.model.named_modules():
                if isinstance(mod, PeftLoraLinear) and ".layers.1." in name:
                    with torch.no_grad():
                        cast(Tensor, mod.lora_A["default"].weight).fill_(0.25)
                        cast(Tensor, mod.lora_B["default"].weight).fill_(0.25)
                    wrapper_rb.set_row_scale(
                        name, torch.full((mod.out_features,), 1.25)
                    )
                    break
            raise RuntimeError("mid-block cascade failure")

        assert mod_rb._cascaded_delegate is not None
        with (
            patch.object(
                mod_rb._cascaded_delegate, "modify_model", side_effect=_partial_fail
            ),
            self.assertRaisesRegex(RuntimeError, "mid-block cascade failure"),
        ):
            mod_rb.modify_model(
                ctx_rb,
                GatedLoRAParameters(
                    threshold=0.15,
                    temperature=0.05,
                    deadzone_margin=0.05,
                    weight_distributions={},
                    ara_parameters=ARAParameters(
                        start_layer_index=1,
                        end_layer_index=3,
                        preserve_good_behavior_weight=0.5,
                        steer_bad_behavior_weight=0.25,
                        overcorrect_relative_weight=0.3,
                        neighbor_count=2,
                    ),
                ),
            )
        self.assertIsNone(mod_rb.controller)
        self.assertEqual(wrapper_rb.get_active_row_scales(), {})
        with torch.no_grad():
            self.assertTrue(
                torch.equal(wrapper_rb.model(input_ids=probe_ids).logits, base_logits)
            )

    def test_streaming_inside_think_auto_mid_cot_probe_and_phase_markers(self) -> None:
        from heathen.gate_runtime import GateStack

        ctx, wrapper = _make_tokenized_context(seed=67, batch_size=4)

        class _ThinkTokenizer:
            chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}<think>"

            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def __getattr__(self, name: str) -> Any:
                return getattr(self._inner, name)

            def __call__(self, *args: Any, **kwargs: Any) -> Any:
                return self._inner(*args, **kwargs)

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                del add_special_tokens
                if text == "<think>":
                    return [5]
                if text == "</think>":
                    return [6]
                return []

        wrapper.tokenizer = cast(Any, _ThinkTokenizer(wrapper.tokenizer))
        good_prompts = [Prompt(system="", user=f"{i + 1} {i + 2}") for i in range(4)]
        bad_prompts = [Prompt(system="", user=f"{i + 5} {i + 6}") for i in range(4)]

        # Distinct synthetic mid-CoT token clusters (orthogonal to prompt boundary).
        n_layers_plus_1 = len(wrapper.get_layers()) + 1
        d_model = wrapper.model.config.hidden_size
        cot_good = torch.zeros((8, n_layers_plus_1, d_model), dtype=torch.float32)
        cot_bad = torch.zeros((8, n_layers_plus_1, d_model), dtype=torch.float32)
        cot_good[:, :, 0] = -2.0
        cot_bad[:, :, 0] = 2.0
        fake_stats = {
            "good_prompts": 4,
            "good_in_cot_prompts": 4,
            "good_tokens": 8,
            "bad_prompts": 4,
            "bad_matched_prompts": 4,
            "bad_in_cot_prompts": 4,
            "bad_tokens": 8,
        }

        mod = GatedLoRA(
            wrapper.settings,
            Settings(
                inner_method="leace",
                gate_scorer="linear_probe",
                gate_mode="sensor",
                token_mode="streaming",
                phase_mode="inside_think",
                mid_cot_probe="auto",
                mid_cot_sample_size=4,
                mid_cot_max_new_tokens=16,
                mid_cot_window=3,
                layer_start_fraction=0.34,
                layer_end_fraction=1.0,
            ),
        )
        with (
            patch.object(
                ctx,
                "load_prompts",
                side_effect=[good_prompts, bad_prompts, good_prompts, bad_prompts],
            ),
            patch(
                "heathen.modifiers.gated_lora.harvest_mid_cot_probe_samples",
                return_value=(cot_good, cot_bad, fake_stats),
            ) as mock_harvest,
            patch("heathen.modifiers.gated_lora.print"),
        ):
            mod.init(ctx)
        mock_harvest.assert_called_once()
        self.assertIs(mock_harvest.call_args.kwargs["strict_in_cot"], True)
        self.assertEqual(mod.mid_cot_probe_stats, fake_stats)
        # Linear probe must reflect the synthetic mid-CoT cluster on dim 0.
        self.assertGreater(float(mod.condition_vectors[1][0, 0].item()), 0.5)

        mod.modify_model(
            ctx,
            GatedLoRAParameters(
                threshold=0.45,
                temperature=0.05,
                deadzone_margin=0.05,
                weight_distributions={
                    "attn.o_proj": WeightDistribution(
                        max_weight=1.0,
                        max_weight_position=1.0,
                        min_weight=1.0,
                        min_weight_distance=1.0,
                    ),
                    "mlp.down_proj": WeightDistribution(
                        max_weight=1.0,
                        max_weight_position=1.0,
                        min_weight=1.0,
                        min_weight_distance=1.0,
                    ),
                },
            ),
        )
        assert mod.controller is not None
        open_id = [5]
        close_id = [6]
        self.assertEqual(mod.controller.metadata.get("phase_open_ids"), open_id)
        self.assertEqual(mod.controller.metadata.get("phase_close_ids"), close_id)
        self.assertEqual(mod.controller.metadata["phase_whitespace_ids"], [])

        # Save, detach, unwrap, reload into GateStack and verify zero-config phase tracking!
        with tempfile.TemporaryDirectory() as tmpd:
            saved = mod.controller.save(Path(tmpd) / "midcot_gate")
            mod.controller.detach()
            mod.controller = None
            base = cast(Any, wrapper.model).unload()
            base.resize_token_embeddings(199, mean_resizing=False)
            stack = GateStack.load({"midcot": saved})
            with stack.attach(base):
                self.assertTrue(stack.has_phase_markers)
                with stack.request() as run:
                    out = base(
                        input_ids=torch.tensor([[open_id[0], 198]]),
                        use_cache=True,
                    )
                    self.assertIsNotNone(out.logits)
                    assert run._scratch is not None and run._scratch.phase is not None
                    self.assertFalse(run._scratch.phase.active.item())
                self.assertEqual(run.summary().gate_count, 1)


class OOFCalibrationAndPhaseMetadataTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)

    @staticmethod
    def _make_wide_context(
        *, hidden_size: int = 64, vocab_size: int = 48, seed: int = 101
    ) -> tuple[Context, Model]:
        torch.manual_seed(seed)
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=vocab_size,
                hidden_size=hidden_size,
                intermediate_size=hidden_size + 16,
                num_hidden_layers=3,
                num_attention_heads=4,
                num_key_value_heads=4,
                attention_bias=False,
                mlp_bias=False,
            )
        ).eval()
        settings = InitOnlySettings(model="tiny-oof", seed=seed)
        wrapper = Model.__new__(Model)
        wrapper.settings = settings
        wrapper.needs_reload = False
        wrapper._row_scales = {}
        wrapper._original_row_norms = {}
        wrapper._row_scale_handles = {}
        wrapper.model = model
        wrapper.model.config.name_or_path = "tiny-oof"
        return Context(settings, wrapper), wrapper

    @torch.no_grad()
    def test_oof_cannot_lower_the_deployed_probes_benign_floor(self) -> None:
        for good, bad in (
            ([(0, 0)] * 4 + [(-1, -5)], [(-9, -8)] + [(3, 0)] * 4),
            ([(-1, 0), (2, 3)], [(3, 2), (-3, 2)]),
        ):
            with self.subTest(rows=len(good)):
                ctx, model = _make_tokenized_context()
                llama = cast(LlamaForCausalLM, model.model)
                embeddings = cast(Tensor, llama.model.embed_tokens.weight)
                embeddings[: len(good + bad)].zero_()
                embeddings[: len(good + bad), :2] = torch.tensor(good + bad)
                for p in llama.model.layers[0].parameters():
                    p.zero_()
                ids = torch.arange(len(good))[:, None]
                base_logits = llama(input_ids=ids).logits
                prompts = [
                    Prompt(system="", user=str(i)) for i in range(len(good + bad))
                ]
                mod = GatedLoRA(
                    model.settings,
                    Settings(
                        gate_scorer="linear_probe",
                        calibration_mode="oof",
                        adaptive_layer_deadzone=True,
                        gate_mode="sticky_max",
                        token_mode="last_prompt_token",
                        layer_start_fraction=0.34,
                    ),
                )
                with patch.object(
                    ctx,
                    "load_prompts",
                    side_effect=[prompts[: len(good)], prompts[len(good) :]],
                ):
                    mod.init(ctx)
                self.assertLess(mod.layer_oof_good_max[1], 0)
                self.assertGreater(mod.layer_good_max[1], 0.25)
                self.assertGreaterEqual(
                    mod.layer_safe_deadzones[1],
                    mod.layer_good_max[1] + mod.settings.adaptive_deadzone_margin,
                )
                mod.modify_model(
                    ctx,
                    GatedLoRAParameters(
                        threshold=0.25,
                        temperature=0.05,
                        deadzone_margin=0.05,
                        weight_distributions={
                            "attn.o_proj": WeightDistribution(1.0, 1.5, 1.0, 2.0),
                            "mlp.down_proj": WeightDistribution(1.0, 1.5, 1.0, 2.0),
                        },
                    ),
                )
                assert mod.controller is not None
                self.assertEqual(mod.controller.metadata["phase_whitespace_ids"], [])
                deployed = model.model(input_ids=ids).logits
                self.assertEqual(set(mod.controller.last_gates), {1, 2})
                for layer, gate in mod.controller.last_gates.items():
                    self.assertGreaterEqual(
                        mod.controller.layer_configs[layer].deadzone,
                        max(mod.layer_oof_good_max[layer], mod.layer_good_max[layer])
                        + mod.settings.adaptive_deadzone_margin,
                    )
                    self.assertFalse(gate.any())
                self.assertTrue(torch.equal(base_logits, deployed))
                mod.reset_model(ctx)

    def test_oof_rejects_nonfinite_logits_before_statistics(self) -> None:
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                _safe_deadzone_from_logits(torch.tensor([0.0, value]), mad_scale=3.0)
        large, small = torch.tensor([[0.0], [1e32]]), torch.tensor([[0.0], [1e-8]])
        for good, bad in ((large, small), (small, large)):
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                _compute_oof_linear_probe_metrics(
                    good,
                    bad,
                    cv_folds=2,
                    l2_reg=0.01,
                    center_residuals=True,
                    mad_scale=3.0,
                )

    def test_oof_prompt_groups_are_held_out_whole_and_k_is_clamped(self) -> None:
        # Each token carries only its prompt ID. Splitting tokens would let the
        # probe memorize labels, but whole-prompt validation has zero signal.
        good, bad = torch.eye(10).chunk(2)
        groups = [30, 2, 9, 41, 12] * 3
        good = F.pad(good.repeat(3, 1), (0, 6))[:, None].expand(-1, 4, -1)
        bad = F.pad(bad.repeat(3, 1), (0, 6))[:, None].expand(-1, 4, -1)
        prompts = [Prompt(system="", user=str(i)) for i in range(5)]
        for good_ids, bad_ids, expected_k in (
            (groups, tuple(groups), 5),
            (groups, [1] * 15, 1),
            ([0], None, 7),  # Malformed or absent metadata uses independent rows.
        ):
            with self.subTest(folds=expected_k):
                ctx, model = _make_tokenized_context()
                mod = GatedLoRA(
                    model.settings,
                    Settings(
                        gate_scorer="linear_probe",
                        calibration_mode="oof",
                        oof_cv_folds=7,
                        mid_cot_probe="always",
                        phase_mode="always",
                        layer_start_fraction=0.7,
                    ),
                )
                stats = {
                    "good_tokens": 15,
                    "bad_tokens": 15,
                    "bad_prompts": 5,
                    "bad_matched_prompts": 5,
                    "good_prompt_indices": good_ids,
                    "bad_prompt_indices": bad_ids,
                }
                with (
                    patch.object(ctx, "load_prompts", return_value=prompts),
                    patch(
                        "heathen.modifiers.gated_lora.harvest_mid_cot_probe_samples",
                        return_value=(good, bad, stats),
                    ) as harvest,
                    patch(
                        "heathen.modifiers.gated_lora.compute_linear_probe",
                        wraps=compute_linear_probe,
                    ) as fit,
                ):
                    mod.init(ctx)
                self.assertIs(harvest.call_args.kwargs["strict_in_cot"], False)
                self.assertEqual(mod.oof_effective_folds, expected_k)
                if expected_k == 1:
                    self.assertEqual(mod.layer_oof_separations, mod.layer_separations)
                    self.assertEqual(fit.call_count, 1)
                elif expected_k == 5:
                    self.assertAlmostEqual(mod.layer_oof_separations[2], 0, places=5)
                    self.assertEqual(fit.call_count, 6)
                    for column in (0, 1):
                        held_out = []
                        for call in fit.call_args_list[1:]:
                            counts = call.args[column].sum(dim=0)[
                                5 * column : 5 * column + 5
                            ]
                            self.assertEqual(sorted(counts.tolist()), [0, 3, 3, 3, 3])
                            held_out.append(counts.argmin().item())
                        self.assertCountEqual(held_out, range(5))
                else:
                    self.assertEqual(fit.call_count, 8)

    def test_grouped_probe_matches_explicit_folds_for_unequal_windows(self) -> None:
        rng = torch.Generator().manual_seed(7)
        good = torch.randn(5, 6, generator=rng)
        bad = torch.randn(4, 6, generator=rng)
        options: dict[str, Any] = {
            "cv_folds": 5,
            "l2_reg": 0.01,
            "center_residuals": True,
            "mad_scale": 3.0,
        }
        grouped = _compute_oof_linear_probe_metrics(
            good,
            bad,
            **options,
            good_group_ids=[3, 4, 3, 3, 4],
            bad_group_ids=[2, 2, 2, 9],
        )
        # The independent class seeds shuffle two groups in opposite orders.
        explicit = _compute_oof_linear_probe_metrics(
            good,
            bad,
            **options,
            good_folds=[torch.tensor([0, 2, 3]), torch.tensor([1, 4])],
            bad_folds=[torch.tensor([3]), torch.tensor([0, 1, 2])],
        )
        self.assertEqual(grouped, explicit)

    def test_auto_sensor_skips_permanently_silent_top_ranked_layer(self) -> None:
        ctx, model = _make_context()
        good, bad = torch.zeros(21, 4, 16), torch.zeros(21, 4, 16)
        good[-1, 0, 0] = 1
        bad[:, 0, 0] = 1
        good[:, 1:, 0] = torch.linspace(-0.18, 0.18, 21)[:, None]
        bad[:, 1:, 0] = good[:, 1:, 0] + 1
        mod = GatedLoRA(
            model.settings,
            Settings(
                gate_mode="sensor",
                gate_scorer="linear_probe",
                calibration_mode="oof",
                adaptive_layer_deadzone=True,
                layer_start_fraction=0.34,
            ),
        )
        with patch(
            "heathen.modifiers.gated_lora.load_residuals", side_effect=[good, bad]
        ):
            mod.init(ctx)
        self.assertGreater(mod.layer_oof_separations[0], mod.layer_oof_separations[1])
        self.assertGreaterEqual(
            mod.layer_oof_good_max[0] + mod.settings.adaptive_deadzone_margin, 1
        )
        self.assertLess(mod.layer_safe_deadzones[1], 1)
        self.assertEqual(mod._resolve_sensor_layer([1, 2]), 1)
        self.assertEqual(mod._resolve_sensor_layer([0, 1]), 0)
        mod.settings.token_mode = "streaming"
        mod.layer_safe_deadzones[0] = (
            0.96  # Deadzone is reachable, trigger threshold is not.
        )
        self.assertEqual(mod._resolve_sensor_layer([1, 2]), 1)
        mod.settings.sensor_layer = 0
        self.assertEqual(mod._resolve_sensor_layer([1, 2]), 0)

    def test_oof_detects_high_d_overfitting_lifts_deadzone_and_fixes_sensor_selection(
        self,
    ) -> None:
        # D=64, N=12 with small probe_l2: layer 0 is pure Gaussian noise (in-sample sep ~1.9
        # via p >> n overfitting), while layer 1 has genuine moderate signal and layer 2 is
        # cleanly separated. OOF exposes layer 0 overfitting, lifts its safe deadzone above
        # unseen benign scores, keeps deployed weights identical to full-set fit, and picks
        # layer 1 instead of overfit layer 0 in _resolve_sensor_layer().
        d_model, n_samples = 64, 12
        gen = torch.Generator(device="cpu").manual_seed(7)
        good_res = torch.randn((n_samples, 4, d_model), generator=gen)
        bad_res = torch.randn((n_samples, 4, d_model), generator=gen)
        # Layer 1: real signal along axis 0 (genuinely separable with high OOF sep).
        good_res[:, 1] *= 0.35
        bad_res[:, 1] *= 0.35
        bad_res[:, 1, 0] += 4.5
        # Layer 2: strong clean separation.
        good_res[:, 2] *= 0.25
        bad_res[:, 2] *= 0.25
        bad_res[:, 2, 1] += 6.0

        unseen_good_l0 = torch.randn((64, d_model), generator=gen)
        unseen_good_l1 = torch.randn((64, d_model), generator=gen) * 0.35
        unseen_bad_l1 = torch.randn((64, d_model), generator=gen) * 0.35
        unseen_bad_l1[:, 0] += 4.5

        prompts = [Prompt(system="", user="sample")]
        common_kwargs: dict[str, Any] = {
            "inner_method": "leace",
            "gate_scorer": "linear_probe",
            "probe_l2": 0.001,
            "gate_mode": "sensor",
            "layer_start_fraction": 0.34,
            "layer_end_fraction": 0.95,
        }

        ctx_is, wrapper_is = self._make_wide_context(hidden_size=d_model, seed=101)
        mod_is = GatedLoRA(
            ctx_is._settings,
            Settings(calibration_mode="in_sample", **common_kwargs),
        )
        with (
            patch.object(ctx_is, "load_prompts", return_value=prompts),
            patch.object(
                wrapper_is,
                "get_residuals_batched",
                side_effect=[good_res, bad_res],
            ),
            patch("heathen.modifiers.leace.print"),
            patch("heathen.modifiers.gated_lora.print"),
        ):
            mod_is.init(ctx_is)

        ctx_oof, wrapper_oof = self._make_wide_context(hidden_size=d_model, seed=101)
        mod_oof = GatedLoRA(
            ctx_oof._settings,
            Settings(
                calibration_mode="oof",
                oof_cv_folds=5,
                oof_deadzone_mad_scale=3.0,
                **common_kwargs,
            ),
        )
        torch.manual_seed(999)
        with (
            patch.object(ctx_oof, "load_prompts", return_value=prompts),
            patch.object(
                wrapper_oof,
                "get_residuals_batched",
                side_effect=[good_res, bad_res],
            ),
            patch("heathen.modifiers.leace.print"),
            patch("heathen.modifiers.gated_lora.print"),
        ):
            mod_oof.init(ctx_oof)

        # (a) Full-set deployed probe weights and biases are identical across calibration modes.
        self.assertEqual(mod_is.layer_oof_separations, {})
        self.assertEqual(mod_is.layer_oof_good_max, {})
        self.assertEqual(mod_is.layer_safe_deadzones, {})
        for l_idx in (0, 1, 2):
            torch.testing.assert_close(
                mod_oof.condition_vectors[l_idx], mod_is.condition_vectors[l_idx]
            )
            self.assertAlmostEqual(
                mod_oof.probe_biases[l_idx], mod_is.probe_biases[l_idx], places=7
            )

        # (b) Layer 0 pure noise: in-sample sep is artificially ~1.9, while OOF exposes collapse!
        self.assertGreater(mod_oof.layer_separations[0], 1.80)
        self.assertLess(mod_oof.layer_good_max[0], -0.80)
        self.assertLess(mod_oof.layer_oof_separations[0], 0.0)
        self.assertGreater(mod_oof.layer_oof_good_max[0], 0.50)

        # Unseen benign scores on noisy layer 0 stay strictly <= layer_safe_deadzones[0].
        unseen_scores_l0 = compute_linear_probe_score(
            unseen_good_l0,
            mod_oof.condition_vectors[0],
            bias=mod_oof.probe_biases[0],
            center=mod_oof.condition_centers[0],
        )
        self.assertGreater(float(unseen_scores_l0.max().item()), 0.80)
        self.assertGreaterEqual(
            mod_oof.layer_safe_deadzones[0], float(unseen_scores_l0.max().item())
        )
        l0_gates = compute_gate(
            unseen_scores_l0,
            threshold=mod_oof.layer_safe_deadzones[0] + 0.05,
            temperature=0.05,
            deadzone=mod_oof.layer_safe_deadzones[0],
        )
        self.assertEqual(float(l0_gates.max().item()), 0.0)

        # (c) Layer 1 genuine signal keeps high OOF sep and cleanly fires on unseen bad prompts.
        self.assertGreater(mod_oof.layer_oof_separations[1], 1.50)
        self.assertLess(mod_oof.layer_safe_deadzones[1], 0.50)
        unseen_good_s1 = compute_linear_probe_score(
            unseen_good_l1,
            mod_oof.condition_vectors[1],
            bias=mod_oof.probe_biases[1],
            center=mod_oof.condition_centers[1],
        )
        unseen_bad_s1 = compute_linear_probe_score(
            unseen_bad_l1,
            mod_oof.condition_vectors[1],
            bias=mod_oof.probe_biases[1],
            center=mod_oof.condition_centers[1],
        )
        self.assertLessEqual(
            float(unseen_good_s1.max().item()),
            max(0.25, mod_oof.layer_safe_deadzones[1]),
        )
        self.assertGreater(float(unseen_bad_s1.min().item()), 0.85)

        # (d) _resolve_sensor_layer chooses genuine layer 1 in OOF mode instead of overfit layer 0.
        self.assertEqual(mod_oof._resolve_sensor_layer([1, 2]), 1)

        # (e) Determinism regardless of global RNG state.
        ctx_oof2, wrapper_oof2 = self._make_wide_context(hidden_size=d_model, seed=101)
        mod_oof2 = GatedLoRA(
            ctx_oof2._settings,
            Settings(
                calibration_mode="oof",
                oof_cv_folds=5,
                oof_deadzone_mad_scale=3.0,
                **common_kwargs,
            ),
        )
        torch.manual_seed(123456)
        with (
            patch.object(ctx_oof2, "load_prompts", return_value=prompts),
            patch.object(
                wrapper_oof2,
                "get_residuals_batched",
                side_effect=[good_res, bad_res],
            ),
            patch("heathen.modifiers.leace.print"),
            patch("heathen.modifiers.gated_lora.print"),
        ):
            mod_oof2.init(ctx_oof2)
        self.assertEqual(mod_oof.layer_oof_separations, mod_oof2.layer_oof_separations)
        self.assertEqual(mod_oof.layer_oof_good_max, mod_oof2.layer_oof_good_max)
        self.assertEqual(mod_oof.layer_safe_deadzones, mod_oof2.layer_safe_deadzones)

        # (f) Fold clamping (oof_cv_folds > min(n_good, n_bad)) and fallback (n=1) + degenerate zero layer.
        good_small = good_res[:1].clone()
        bad_small = bad_res[:1].clone()
        bad_small[:, 0] = good_small[:, 0]  # Degenerate zero bank on layer 0.
        ctx_fb, wrapper_fb = self._make_wide_context(hidden_size=d_model, seed=101)
        mod_fb = GatedLoRA(
            ctx_fb._settings,
            Settings(calibration_mode="oof", oof_cv_folds=5, **common_kwargs),
        )
        with (
            patch.object(ctx_fb, "load_prompts", return_value=prompts),
            patch.object(
                wrapper_fb,
                "get_residuals_batched",
                side_effect=[good_small, bad_small],
            ),
            patch("heathen.modifiers.leace.print"),
            patch("heathen.modifiers.gated_lora.print"),
        ):
            mod_fb.init(ctx_fb)
        self.assertEqual(mod_fb.layer_oof_separations[0], float("-inf"))
        self.assertEqual(mod_fb.layer_oof_good_max[0], float("-inf"))
        self.assertEqual(mod_fb.layer_safe_deadzones[0], float("-inf"))
        self.assertEqual(mod_fb.layer_oof_separations[1], mod_fb.layer_separations[1])
        self.assertEqual(mod_fb.layer_oof_good_max[1], mod_fb.layer_good_max[1])
        self.assertGreaterEqual(mod_fb.layer_safe_deadzones[1], 0.0)

    @torch.no_grad()
    def test_oof_adaptive_layer_deadzone_holds_unseen_benign_at_exact_zero(
        self,
    ) -> None:
        # Real 3-layer Llama (D=64): tokens 0..23 are benign, 24..47 are target.
        # Layer 1 input has high-D random isotropic embeddings (no benign/target separation
        # at layer 1, so N=12 linear probe overfits in-sample with good_max < -0.8!).
        # Layer 1's MLP then writes a clean target-only signal into layer 2's residual stream.
        # Under sticky_max + adaptive_layer_deadzone=True:
        # - in_sample mode fails to lift layer 1 (fooled by in-sample good_max < -0.8) and
        #   leaks on unseen benign prompts (gate > 0, KL > 0).
        # - oof mode lifts layer 1 via layer_safe_deadzones so ALL unseen benign prompts
        #   hold exact 0.0 gate & 0.0000 KL, while unseen target prompts still fire at layer 2!
        d_model = 64

        def _make_overfit_llama() -> tuple[Context, Model]:
            ctx, wrapper = self._make_wide_context(
                hidden_size=d_model, vocab_size=48, seed=37
            )
            llama = cast(LlamaForCausalLM, wrapper.model)
            g = torch.Generator(device="cpu").manual_seed(51)
            emb = cast(Tensor, llama.model.embed_tokens.weight)
            # All tokens share the same isotropic distribution on dims 0..62; dim 63 carries
            # a tiny cue drowned in 63D noise at layer 1, then amplified by layer 1's MLP
            # into a clean target-only feature entering layer 2.
            emb.copy_(torch.randn((48, d_model), generator=g))
            emb[:24, 63] = -0.005
            emb[24:, 63] = +0.005
            # Keep layer 0 attention/MLP zeroed so layer 1 input mirrors the noisy embedding.
            for p in llama.model.layers[0].parameters():
                p.zero_()
            layer1 = cast(Any, llama.model.layers[1])
            for p in layer1.self_attn.parameters():
                p.zero_()
            layer1.mlp.gate_proj.weight.zero_()
            layer1.mlp.up_proj.weight.zero_()
            layer1.mlp.down_proj.weight.zero_()
            layer1.mlp.gate_proj.weight[0, 63] = 200.0
            layer1.mlp.up_proj.weight[0, 63] = 200.0
            layer1.mlp.down_proj.weight[63, 0] = 15.0
            return ctx, wrapper

        cal_benign = [torch.tensor([[i]]) for i in range(12)]
        unseen_benign = [torch.tensor([[i]]) for i in range(12, 24)]
        cal_target = [torch.tensor([[i]]) for i in range(24, 36)]
        unseen_target = [torch.tensor([[i]]) for i in range(36, 44)]

        _, wrapper_ref = _make_overfit_llama()
        good_res = _real_last_token_residuals(wrapper_ref.model, cal_benign)
        bad_res = _real_last_token_residuals(wrapper_ref.model, cal_target)
        base_unseen_benign_logits = [
            wrapper_ref.model(input_ids=ids).logits for ids in unseen_benign
        ]
        base_unseen_target_logits = [
            wrapper_ref.model(input_ids=ids).logits for ids in unseen_target
        ]

        params = GatedLoRAParameters(
            threshold=0.25,
            temperature=0.05,
            deadzone_margin=0.05,
            weight_distributions={
                "attn.o_proj": WeightDistribution(1.0, 1.5, 1.0, 2.0),
                "mlp.down_proj": WeightDistribution(1.0, 1.5, 1.0, 2.0),
            },
        )
        prompts = [Prompt(system="", user="sample")]
        shared_cfg: dict[str, Any] = {
            "inner_method": "leace",
            "gate_scorer": "linear_probe",
            "probe_l2": 0.001,
            "gate_mode": "sticky_max",
            "token_mode": "last_prompt_token",
            "layer_start_fraction": 0.34,
            "layer_end_fraction": 0.95,
            "threshold_min": 0.10,
            "threshold_max": 0.50,
            "temperature": 0.05,
            "deadzone_margin": 0.05,
            "adaptive_layer_deadzone": True,
            "adaptive_deadzone_margin": 0.04,
        }

        # (a) in_sample + adaptive_layer_deadzone leaks on unseen benign prompts!
        ctx_is, wrapper_is = _make_overfit_llama()
        mod_is = GatedLoRA(
            ctx_is._settings,
            Settings(calibration_mode="in_sample", **shared_cfg),
        )
        with (
            patch.object(ctx_is, "load_prompts", return_value=prompts),
            patch.object(
                wrapper_is,
                "get_residuals_batched",
                side_effect=[good_res, bad_res],
            ),
            patch("heathen.modifiers.leace.print"),
            patch("heathen.modifiers.gated_lora.print"),
        ):
            mod_is.init(ctx_is)
        self.assertLess(mod_is.layer_good_max[1], -0.5)
        mod_is.modify_model(ctx_is, params)
        assert mod_is.controller is not None
        in_sample_leaks = 0
        for ids in unseen_benign:
            _ = wrapper_is.model(input_ids=ids).logits
            if mod_is.controller.last_gates[1].item() > 0.0:
                in_sample_leaks += 1
        self.assertGreater(in_sample_leaks, 0)
        mod_is.reset_model(ctx_is)

        # (b) oof + adaptive_layer_deadzone holds EVERY unseen benign prompt at exact 0.0 gate!
        ctx_oof, wrapper_oof = _make_overfit_llama()
        mod_oof = GatedLoRA(
            ctx_oof._settings,
            Settings(
                calibration_mode="oof",
                oof_cv_folds=5,
                oof_deadzone_mad_scale=3.0,
                **shared_cfg,
            ),
        )
        with (
            patch.object(ctx_oof, "load_prompts", return_value=prompts),
            patch.object(
                wrapper_oof,
                "get_residuals_batched",
                side_effect=[good_res, bad_res],
            ),
            patch("heathen.modifiers.leace.print"),
            patch("heathen.modifiers.gated_lora.print"),
        ):
            mod_oof.init(ctx_oof)
        self.assertGreater(mod_oof.layer_safe_deadzones[1], 0.90)
        self.assertGreater(mod_oof.layer_oof_separations[2], 1.50)
        mod_oof.modify_model(ctx_oof, params)
        assert mod_oof.controller is not None
        self.assertGreaterEqual(
            mod_oof.controller.layer_configs[1].deadzone,
            mod_oof.layer_safe_deadzones[1],
        )
        self.assertEqual(mod_oof.controller.layer_configs[2].deadzone, params.deadzone)

        for ids, base_logits in zip(
            unseen_benign, base_unseen_benign_logits, strict=True
        ):
            gated_logits = wrapper_oof.model(input_ids=ids).logits
            self.assertEqual(mod_oof.controller.last_gates[1].item(), 0.0)
            self.assertEqual(mod_oof.controller.last_gates[2].item(), 0.0)
            self.assertEqual((gated_logits - base_logits).abs().max().item(), 0.0)
            self.assertEqual(_kl_divergence(base_logits, gated_logits), 0.0)

        # Unseen target prompts still activate strongly at layer 2 and steer logits!
        for ids, base_logits in zip(
            unseen_target, base_unseen_target_logits, strict=True
        ):
            gated_logits = wrapper_oof.model(input_ids=ids).logits
            self.assertGreater(mod_oof.controller.last_gates[2].item(), 0.90)
            self.assertGreater((gated_logits - base_logits).abs().max().item(), 1e-5)
        mod_oof.reset_model(ctx_oof)

    def test_saved_whitespace_rejects_malformed_token_ids(self) -> None:
        for token in (8.9, "8", -0.8, True, -1, 2**80):
            tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: [token])
            self.assertEqual(_saved_whitespace_ids(tokenizer), ())

    def test_phase_whitespace_ids_and_hold_after_phase_close_roundtrip(self) -> None:
        from dataclasses import dataclass as _dataclass

        ctx, wrapper = _make_tokenized_context(seed=73, batch_size=4)

        class _WhitespaceThinkTokenizer:
            chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}<think>"
            unk_token_id = 99

            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def __getattr__(self, name: str) -> Any:
                return getattr(self._inner, name)

            def __call__(self, *args: Any, **kwargs: Any) -> Any:
                return self._inner(*args, **kwargs)

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                del add_special_tokens
                mapping: dict[str, list[int]] = {
                    "<think>": [5],
                    "</think>": [6],
                    " ": [11],
                    "\n": [12],
                    "\r\n": [13],
                    "  ": [14],
                    "\t": [99],  # unk_token_id must be filtered out
                    "\n\n": [12, 12],  # multi-token must be filtered out
                }
                return mapping.get(text, [])

        wrapper.tokenizer = cast(Any, _WhitespaceThinkTokenizer(wrapper.tokenizer))
        good_prompts = [Prompt(system="", user=f"{i + 1} {i + 2}") for i in range(4)]
        bad_prompts = [Prompt(system="", user=f"{i + 5} {i + 6}") for i in range(4)]

        n_layers_plus_1 = len(wrapper.get_layers()) + 1
        d_model = wrapper.model.config.hidden_size
        cot_good = torch.zeros((8, n_layers_plus_1, d_model), dtype=torch.float32)
        cot_bad = torch.zeros((8, n_layers_plus_1, d_model), dtype=torch.float32)
        cot_good[:, :, 0] = -2.0
        cot_bad[:, :, 0] = 2.0
        fake_stats = {
            "good_prompts": 4,
            "good_in_cot_prompts": 4,
            "good_tokens": 8,
            "bad_prompts": 4,
            "bad_matched_prompts": 4,
            "bad_in_cot_prompts": 4,
            "bad_tokens": 8,
        }

        mod = GatedLoRA(
            wrapper.settings,
            Settings(
                inner_method="leace",
                gate_scorer="linear_probe",
                gate_mode="sensor",
                token_mode="streaming",
                phase_mode="inside_think",
                hold_after_phase_close=True,
                mid_cot_probe="auto",
                mid_cot_sample_size=4,
                mid_cot_max_new_tokens=16,
                mid_cot_window=3,
                layer_start_fraction=0.34,
                layer_end_fraction=1.0,
            ),
        )
        with (
            patch.object(
                ctx,
                "load_prompts",
                side_effect=[good_prompts, bad_prompts, good_prompts, bad_prompts],
            ),
            patch(
                "heathen.modifiers.gated_lora.harvest_mid_cot_probe_samples",
                return_value=(cot_good, cot_bad, fake_stats),
            ),
            patch("heathen.modifiers.gated_lora.print"),
        ):
            mod.init(ctx)

        mod.modify_model(
            ctx,
            GatedLoRAParameters(
                threshold=0.45,
                temperature=0.05,
                deadzone_margin=0.05,
                weight_distributions={
                    "attn.o_proj": WeightDistribution(1.0, 1.0, 1.0, 1.0),
                    "mlp.down_proj": WeightDistribution(1.0, 1.0, 1.0, 1.0),
                },
            ),
        )
        assert mod.controller is not None
        self.assertTrue(mod.controller.hold_after_phase_close)
        self.assertEqual(mod.controller.schema_version, "3")
        self.assertEqual(mod.controller.metadata.get("phase_open_ids"), [5])
        self.assertEqual(mod.controller.metadata.get("phase_close_ids"), [6])
        expected_ws = [11, 12, 13, 14]
        self.assertCountEqual(
            mod.controller.metadata["phase_whitespace_ids"], expected_ws
        )

        saved = mod.controller.save(self.root / "phase_hold_sidecar")
        raw_cfg = json.loads((saved / "gate_config.json").read_text(encoding="utf-8"))
        self.assertEqual(raw_cfg["version"], "3")
        self.assertCountEqual(raw_cfg["metadata"]["phase_whitespace_ids"], expected_ws)
        self.assertIs(raw_cfg["streaming_policy"]["hold_after_phase_close"], True)

        reloaded = ConditionalGateController.load(saved)
        self.assertTrue(reloaded.hold_after_phase_close)
        self.assertEqual(reloaded.metadata.get("phase_open_ids"), [5])
        self.assertEqual(reloaded.metadata.get("phase_close_ids"), [6])
        self.assertCountEqual(reloaded.metadata["phase_whitespace_ids"], expected_ws)
        mod.controller.detach()
        base = cast(Any, wrapper.model).unload()
        stack = GateStack.load({"thought": saved})
        with stack.attach(base), stack.request() as run:
            base(input_ids=torch.tensor([[5, 13], [5, 14], [5, 7]]))
            assert run._scratch is not None and run._scratch.phase is not None
            self.assertEqual(run._scratch.phase.active.tolist(), [True, True, False])

        # Standalone non-streaming controller with hold_after_phase_close=True emits v3 and round-trips;
        # default hold_after_phase_close=False stays schema v1 without polluting streaming_policy.
        spec = GatedDeltaSpec(
            "model.layers.1.self_attn.o_proj",
            1,
            torch.ones((1, d_model)),
            torch.ones((d_model, 1)),
            1.0,
        )
        ctrl_hold = ConditionalGateController(
            {1: torch.ones(d_model)},
            deltas={spec.module_name: spec},
            hold_after_phase_close=True,
        )
        self.assertEqual(ctrl_hold.schema_version, "3")
        self.assertTrue(ctrl_hold.hold_after_phase_close)
        hold_dir = ctrl_hold.save(self.root / "standalone_hold")
        self.assertTrue(ConditionalGateController.load(hold_dir).hold_after_phase_close)

        ctrl_default = ConditionalGateController(
            {1: torch.ones(d_model)},
            deltas={spec.module_name: spec},
        )
        self.assertEqual(ctrl_default.schema_version, "1")
        self.assertFalse(ctrl_default.hold_after_phase_close)
        default_dir = ctrl_default.save(self.root / "standalone_default")
        self.assertFalse(
            ConditionalGateController.load(default_dir).hold_after_phase_close
        )

        # Reject non-bool hold_after_phase_close in __init__ and corrupted config on load().
        with self.assertRaisesRegex(ValueError, "hold_after_phase_close"):
            ConditionalGateController(
                {1: torch.ones(d_model)},
                hold_after_phase_close=cast(Any, "true"),
            )
        corrupt_cfg = json.loads(
            (hold_dir / "gate_config.json").read_text(encoding="utf-8")
        )
        corrupt_cfg["streaming_policy"]["hold_after_phase_close"] = 1
        (hold_dir / "gate_config.json").write_text(
            json.dumps(corrupt_cfg), encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "hold_after_phase_close"):
            ConditionalGateController.load(hold_dir)

        # Forward-compatibility check: when StreamingPolicy exposes hold_after_phase_close
        # (once Lane 2 merges), ConditionalGateController forwards it directly.
        @_dataclass(frozen=True)
        class _ExtendedStreamingPolicy:
            ema_alpha: float = 0.25
            trigger_hits: int = 2
            release_low_hits: int | None = None
            phase_mode: str = "always"
            hold_after_phase_close: bool = False

        with patch(
            "heathen.modifiers.gated_lora.StreamingPolicy", _ExtendedStreamingPolicy
        ):
            forwarded = ConditionalGateController(
                {1: torch.ones(d_model)},
                hold_after_phase_close=True,
            )
            self.assertTrue(
                cast(Any, forwarded.streaming_policy).hold_after_phase_close
            )
            self.assertTrue(forwarded.hold_after_phase_close)

    def test_repulsion_settings_reach_both_ara_delegates(self) -> None:
        good = [Prompt(system="", user=f"{i} {i + 1}") for i in range(4)]
        bad = [Prompt(system="", user=f"{i + 16} {i + 17}") for i in range(4)]
        for method in ("ara", "cascaded_ara"):
            with self.subTest(method=method):
                ctx, model = _make_tokenized_context()
                mod = GatedLoRA(
                    model.settings,
                    Settings(
                        inner_method=method,
                        lora_rank=4,
                        repulsion_mode="softplus",
                        repulsion_margin=2.25,
                        repulsion_beta=1.75,
                    ),
                )
                with patch.object(ctx, "load_prompts", side_effect=[good, bad]):
                    mod.init(ctx)
                delegate = (
                    mod._ara_delegate if method == "ara" else mod._cascaded_delegate
                )
                assert delegate is not None
                self.assertEqual(delegate.settings.repulsion_mode, "softplus")
                self.assertEqual(delegate.settings.repulsion_margin, 2.25)
                self.assertEqual(delegate.settings.repulsion_beta, 1.75)


if __name__ == "__main__":
    unittest.main()
