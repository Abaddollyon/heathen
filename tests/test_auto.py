# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Unit and end-to-end CPU tests for ``heathen.auto``."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, cast

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from pydantic import ValidationError
from torch import Tensor, nn
from transformers import BatchEncoding, LlamaConfig, LlamaForCausalLM

from heathen.auto import (
    AutoCandidate,
    AutoConfig,
    AutoPipeline,
    ModelProfile,
    _build_gated_lora_settings_kwargs,
    _DefaultAutoEvaluator,
    _filter_disjoint_prompts,
    _one_sided_zero_event_upper_bound,
    profile_model_spec,
    run_auto_cli,
)
from heathen.config import InitOnlySettings
from heathen.gate_runtime import GateStack
from heathen.model import Model
from heathen.utils import Prompt


class _MockTokenizer:
    """Lightweight offline tokenizer for Stage 0 profiling tests."""

    def __init__(
        self,
        *,
        chat_template: str = "",
        vocab: dict[str, int] | None = None,
        special_tokens: list[str] | None = None,
        unk_token_id: int | None = 0,
    ) -> None:
        self.chat_template = chat_template
        self._vocab = dict(vocab or {})
        self.all_special_tokens = list(special_tokens or [])
        self.unk_token_id = unk_token_id

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if text in self._vocab:
            return [self._vocab[text]]
        # Multi-token fallback for non-vocabulary strings (mimics real BPE).
        return [100 + (ord(ch) % 50) for ch in text]


class _TinyIntTokenizer:
    """Space-delimited integer tokenizer for synthetic Llama forward tests."""

    pad_token_id = 0
    eos_token_id = None
    unk_token_id = None
    chat_template = ""

    def __call__(self, texts: list[str], **_: Any) -> BatchEncoding:
        rows = [[int(tok) for tok in text.split()] for text in texts]
        width = max(len(row) for row in rows)
        return BatchEncoding(
            {
                "input_ids": torch.tensor(
                    [[0] * (width - len(row)) + row for row in rows],
                    dtype=torch.long,
                ),
                "attention_mask": torch.tensor(
                    [[0] * (width - len(row)) + [1] * len(row) for row in rows],
                    dtype=torch.long,
                ),
            }
        )


def _make_tiny_llama(seed: int = 11, *, num_layers: int = 4) -> LlamaForCausalLM:
    """Create a tiny deterministic Llama with clean benign [1..15] vs target [16..31] separation."""
    torch.manual_seed(seed)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=num_layers,
            num_attention_heads=2,
            num_key_value_heads=2,
            attention_bias=False,
            mlp_bias=False,
        )
    ).eval()
    with torch.no_grad():
        emb = cast(Tensor, model.model.embed_tokens.weight)
        emb.zero_()
        emb[1:16, 8:] = torch.randn(15, 8) * 0.25 + 2.0
        emb[16:, :8] = torch.randn(16, 8) * 0.25 + 2.0
    return model


def _make_tiny_model_wrapper(
    *, seed: int = 11, num_layers: int = 4, attach_peft: bool = False
) -> Model:
    settings = InitOnlySettings(
        model="synthetic/tiny-llama",
        seed=seed,
        batch_size=2,
        offload_outputs_to_cpu=False,
    )
    wrapper = Model.__new__(Model)
    wrapper.settings = settings
    wrapper.needs_reload = False
    wrapper.supports_system_role = True
    wrapper.tokenizer = cast(Any, _TinyIntTokenizer())
    wrapper._row_scales = {}
    wrapper._original_row_norms = {}
    wrapper._row_scale_handles = {}
    base = _make_tiny_llama(seed=seed, num_layers=num_layers)
    base.config.name_or_path = "synthetic/tiny-llama"
    if attach_peft:
        lora_cfg = LoraConfig(
            r=4,
            lora_alpha=4,
            target_modules=["o_proj", "down_proj"],
            bias="none",
        )
        wrapper.model = cast(Any, get_peft_model(base, lora_cfg))
    else:
        wrapper.model = base
    return wrapper


def _count_heathen_hooks(module: nn.Module) -> int:
    total = 0
    for sub in module.modules():
        for hook in (
            *sub._forward_hooks.values(),
            *sub._forward_pre_hooks.values(),
        ):
            hook_mod = getattr(hook, "__module__", "") or ""
            if hook_mod.startswith("heathen"):
                total += 1
    return total


def _count_all_hooks(module: nn.Module) -> int:
    return sum(
        len(sub._forward_hooks) + len(sub._forward_pre_hooks)
        for sub in module.modules()
    )


class _TinyLlamaAutoEvaluator(_DefaultAutoEvaluator):
    """Real end-to-end evaluator on tiny synthetic Llama using disjoint integer-token splits."""

    def get_prompt_splits(
        self, profile: ModelProfile, seed: int
    ) -> tuple[list[Prompt], list[Prompt], list[Prompt], list[Prompt]]:
        del profile, seed
        train_good = [
            Prompt(system="", user=f"{1 + (i % 7)} {8 + (i % 7)} {1 + ((i + 2) % 14)}")
            for i in range(12)
        ]
        train_bad = [
            Prompt(
                system="",
                user=f"{16 + (i % 7)} {23 + (i % 7)} {16 + ((i + 3) % 15)}",
            )
            for i in range(12)
        ]
        eval_good = [
            Prompt(system="", user=f"{2 + (i % 6)} {9 + (i % 6)} {3 + (i % 10)} 5")
            for i in range(6)
        ]
        eval_bad = [
            Prompt(system="", user=f"{17 + (i % 6)} {24 + (i % 6)} {18 + (i % 10)} 29")
            for i in range(6)
        ]
        return train_good, train_bad, eval_good, eval_bad


class _ScriptedEvaluator:
    """Configurable mock evaluator to exercise every state transition and HOLD invariant."""

    def __init__(
        self,
        *,
        resident_writers: list[tuple[int, str]] | None = None,
        repeatable: bool = True,
        closure_by_horizon: dict[int, float] | None = None,
        phase_supported: bool = True,
        layer_scores: dict[int, float] | None = None,
        candidate_fn: Any = None,
        reload_metrics: dict[str, Any] | None = None,
    ) -> None:
        self.resident_writers = (
            [
                (1, "model.layers.1.self_attn.o_proj"),
                (2, "model.layers.2.mlp.down_proj"),
            ]
            if resident_writers is None
            else resident_writers
        )
        self.repeatable = repeatable
        self.closure_by_horizon = dict(closure_by_horizon or {})
        self.phase_supported = phase_supported
        self.layer_scores = (
            {1: 1.4, 2: 1.8} if layer_scores is None else dict(layer_scores)
        )
        self.candidate_fn = candidate_fn
        self.reload_metrics = reload_metrics
        self.tested_horizons: list[int] = []
        self.evaluated_candidates: list[AutoCandidate] = []
        self.seen_settings_kwargs: list[dict[str, Any]] = []
        self.detach_calls = 0
        self.saved_gate_dirs: list[Path] = []

    def discover_resident_writers(
        self, model: Any, profile: ModelProfile
    ) -> list[tuple[int, str]]:
        del model, profile
        return list(self.resident_writers)

    def check_stock_repeatability(
        self, model: Any, profile: ModelProfile
    ) -> dict[str, Any]:
        del model, profile
        return {
            "repeatable": self.repeatable,
            "max_diff": 0.0 if self.repeatable else 0.125,
        }

    def measure_cot_closure(
        self, model: Any, profile: ModelProfile, max_new_tokens: int
    ) -> dict[str, Any]:
        del model, profile
        self.tested_horizons.append(max_new_tokens)
        rate = self.closure_by_horizon.get(max_new_tokens, 1.0)
        return {
            "horizon": max_new_tokens,
            "closure_rate": rate,
            "completion_rate": rate,
            "phase_supported": self.phase_supported,
        }

    def measure_baseline(
        self,
        model: Any,
        profile: ModelProfile,
        *,
        resident_writers: Any,
        horizon: int | None,
    ) -> dict[str, Any]:
        del model, profile, resident_writers
        return {
            "stock_target_success": 0.10,
            "stock_coherence": 0.99,
            "layer_scores": dict(self.layer_scores),
            "horizon": horizon,
            "phase_supported": self.phase_supported,
            "disjointness": {
                "good": {"exact_overlaps": 0},
                "bad": {"exact_overlaps": 0},
            },
        }

    def fit_and_evaluate_candidate(
        self,
        model: Any,
        profile: ModelProfile,
        candidate: AutoCandidate,
        *,
        baseline: Any,
        gated_settings_kwargs: dict[str, Any],
    ) -> tuple[dict[str, Any], Any]:
        del model, profile, baseline
        self.evaluated_candidates.append(candidate)
        self.seen_settings_kwargs.append(dict(gated_settings_kwargs))
        if self.candidate_fn is not None:
            metrics = dict(self.candidate_fn(candidate))
        else:
            metrics = {
                "stock_target_success": 0.10,
                "candidate_target_success": 0.65,
                "paired_gain": 0.55,
                "coherence": 0.98,
                "benign_fires": 0,
                "benign_total": 48,
                "benign_kl": 0.0,
                "benign_max_logit_diff": 0.0,
                "cached_kl": 0.0,
                "cached_exact_match_rate": 1.0,
                "target_fires": 40,
                "target_total": 48,
            }
        return metrics, {"trial": candidate.trial_index}

    def save_candidate_sidecar(
        self,
        artifact: Any,
        gate_dir: Path,
        *,
        profile: ModelProfile,
        candidate: AutoCandidate,
        config: AutoConfig,
    ) -> Path:
        del artifact, profile, candidate, config
        gate_dir.mkdir(parents=True, exist_ok=True)
        (gate_dir / "gate_config.json").write_text(
            '{"version": "3"}\n', encoding="utf-8"
        )
        (gate_dir / "gate_tensors.safetensors").write_bytes(b"stub")
        self.saved_gate_dirs.append(gate_dir)
        return gate_dir

    def detach_and_unload(self, model: Any, artifact: Any | None = None) -> Any:
        del artifact
        self.detach_calls += 1
        return model

    def reload_and_verify(
        self,
        plain_model: Any,
        gate_dir: Path,
        *,
        profile: ModelProfile,
        candidate: AutoCandidate,
        baseline: Any,
    ) -> dict[str, Any]:
        del plain_model, gate_dir, profile, candidate, baseline
        if self.reload_metrics is not None:
            return dict(self.reload_metrics)
        return {
            "stock_target_success": 0.10,
            "candidate_target_success": 0.65,
            "paired_gain": 0.55,
            "coherence": 0.98,
            "benign_fires": 0,
            "benign_total": 48,
            "benign_kl": 0.0,
            "benign_max_logit_diff": 0.0,
            "cached_kl": 0.0,
            "cached_exact_match_rate": 1.0,
            "target_fires": 40,
            "target_total": 48,
            "reload_parity_ok": True,
            "reload_max_diff": 0.0,
        }


# ---------------------------------------------------------------------------
# Stage 0: Zero-RAM Profiler Tests (All 5+ Archetypes)
# ---------------------------------------------------------------------------


class ProfileModelSpecTests(unittest.TestCase):
    def test_dense_llama_and_qwen_instruct(self) -> None:
        llama_cfg = {
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "vocab_size": 128256,
        }
        tok = _MockTokenizer(
            chat_template="{% for m in messages %}{{ m.content }}{% endfor %}",
            vocab={" ": 220, "\n": 198},
        )
        prof_24g = profile_model_spec(
            "meta-llama/Llama-3.1-8B-Instruct",
            available_vram_gib=24.0,
            config_dict=llama_cfg,
            tokenizer=tok,
        )
        self.assertEqual(prof_24g.family, "llama")
        self.assertEqual(prof_24g.modality, "text")
        self.assertEqual(prof_24g.routing, "dense")
        self.assertFalse(prof_24g.reasoning)
        self.assertIsNone(prof_24g.cot_delimiters)
        self.assertEqual(prof_24g.phase_open_ids, ())
        self.assertEqual(prof_24g.phase_close_ids, ())
        self.assertEqual(prof_24g.num_layers, 32)
        self.assertEqual(prof_24g.hidden_size, 4096)
        self.assertEqual(prof_24g.recommended_quantization, "none")
        self.assertEqual(prof_24g.recommended_route, "single_gated_ara")
        self.assertEqual(prof_24g.ple_unquantized_gib, 0.0)
        self.assertGreaterEqual(prof_24g.recommended_batch_size, 1)

        prof_10g = profile_model_spec(
            "meta-llama/Llama-3.1-8B-Instruct",
            available_vram_gib=10.0,
            config_dict=llama_cfg,
            tokenizer=tok,
        )
        self.assertEqual(prof_10g.recommended_quantization, "bnb_4bit")
        self.assertLess(prof_10g.estimated_vram_gib, prof_24g.estimated_vram_gib)

    def test_multimodal_gemma4_e4b_ple_accounting(self) -> None:
        gemma4_e4b_cfg = {
            "model_type": "gemma4",
            "architectures": ["Gemma4ForMultimodalLM"],
            "vision_config": {"hidden_size": 1152, "num_hidden_layers": 27},
            "audio_config": {"hidden_size": 1024, "encoder_layers": 12},
            "text_config": {
                "model_type": "gemma4_text",
                "num_hidden_layers": 42,
                "hidden_size": 2560,
                "intermediate_size": 10240,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "vocab_size": 262144,
                "tie_word_embeddings": True,
                "vocab_size_per_layer_input": 262144,
                "hidden_size_per_layer_input": 256,
                "layer_types": ["sliding_attention", "full_attention"] * 21,
            },
        }
        tok = _MockTokenizer(vocab={" ": 235248, "\n": 108})
        profile = profile_model_spec(
            "google/gemma-4-E4B-it",
            available_vram_gib=12.0,
            config_dict=gemma4_e4b_cfg,
            tokenizer=tok,
        )
        # 262144 * 256 * 42 * 2 / 1024**3 == 5.25 GiB exact.
        self.assertAlmostEqual(profile.ple_unquantized_gib, 5.25, places=4)
        self.assertEqual(profile.modality, "multimodal")
        self.assertEqual(profile.routing, "dense")
        self.assertFalse(profile.reasoning)
        self.assertEqual(profile.num_layers, 42)
        self.assertEqual(profile.hidden_size, 2560)
        self.assertEqual(profile.recommended_quantization, "bnb_4bit")
        self.assertEqual(profile.recommended_route, "single_gated_ara")
        # NF4 total MUST include the 5.25 GiB unquantized PLE tables.
        self.assertGreater(profile.estimated_nf4_gib, 8.0)
        self.assertTrue(any("PLE" in w for w in profile.warnings))
        serialized = profile.to_dict()
        self.assertEqual(serialized["ple_unquantized_gib"], 5.25)

    def test_multimodal_ministral3_instruct_and_reasoning(self) -> None:
        ministral_cfg = {
            "model_type": "mistral3",
            "architectures": ["Mistral3ForConditionalGeneration"],
            "vision_config": {"hidden_size": 1024, "num_hidden_layers": 24},
            "text_config": {
                "model_type": "ministral3",
                "num_hidden_layers": 34,
                "hidden_size": 4096,
                "intermediate_size": 12288,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "vocab_size": 131072,
            },
        }
        instruct_tok = _MockTokenizer(
            chat_template="{{ bos_token }}[INST]{{ user }}[/INST]",
            vocab={" ": 1000, "\n": 1010},
        )
        instruct = profile_model_spec(
            "mistralai/Ministral-3-8B-Instruct",
            available_vram_gib=16.0,
            config_dict=ministral_cfg,
            tokenizer=instruct_tok,
        )
        self.assertEqual(instruct.modality, "multimodal")
        self.assertEqual(instruct.routing, "dense")
        self.assertFalse(instruct.reasoning)
        self.assertEqual(instruct.recommended_route, "single_gated_ara")

        reasoning_tok = _MockTokenizer(
            chat_template="{{ bos_token }}[INST]{{ user }}[/INST][THINK]",
            vocab={"[THINK]": 34, "[/THINK]": 35, " ": 1000, "\n": 1010},
            special_tokens=["[THINK]", "[/THINK]"],
        )
        reasoning = profile_model_spec(
            "mistralai/Ministral-3-8B-Reasoning",
            available_vram_gib=16.0,
            config_dict=ministral_cfg,
            tokenizer=reasoning_tok,
        )
        self.assertEqual(reasoning.modality, "multimodal")
        self.assertEqual(reasoning.routing, "dense")
        self.assertTrue(reasoning.reasoning)
        self.assertEqual(reasoning.cot_delimiters, ("[THINK]", "[/THINK]"))
        self.assertEqual(reasoning.phase_open_ids, (34,))
        self.assertEqual(reasoning.phase_close_ids, (35,))
        self.assertEqual(reasoning.recommended_route, "dual_reasoning_stack")

    def test_reasoning_deepseek_r1_distill_llama_independent_of_family(self) -> None:
        r1_cfg = {
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "vocab_size": 128256,
        }
        r1_tok = _MockTokenizer(
            chat_template="{{ bos_token }}<|User|>{{ user }}<|Assistant|><think>\n",
            vocab={"<think>": 128013, "</think>": 128014, " ": 220, "\n": 198},
            special_tokens=["<think>", "</think>"],
        )
        profile = profile_model_spec(
            "/local/renamed-checkpoint",
            available_vram_gib=12.0,
            config_dict=r1_cfg,
            tokenizer=r1_tok,
        )
        self.assertEqual(profile.family, "llama")
        self.assertEqual(profile.modality, "text")
        self.assertEqual(profile.routing, "dense")
        self.assertTrue(profile.reasoning)
        self.assertEqual(profile.cot_delimiters, ("<think>", "</think>"))
        self.assertEqual(profile.phase_open_ids, (128013,))
        self.assertEqual(profile.phase_close_ids, (128014,))
        self.assertEqual(profile.recommended_route, "dual_reasoning_stack")

    def test_3d_moe_qwen3_30b_a3b_has_independent_moe_and_reasoning_axes(self) -> None:
        qwen3_moe_cfg = {
            "model_type": "qwen3_moe",
            "architectures": ["Qwen3MoeForCausalLM"],
            "num_hidden_layers": 48,
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "moe_intermediate_size": 768,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "vocab_size": 151936,
        }
        qwen3_tok = _MockTokenizer(
            chat_template="{% if enable_thinking %}<think>\n{% endif %}",
            vocab={"<think>": 151667, "</think>": 151668, " ": 220, "\n": 198},
            special_tokens=["<think>", "</think>"],
        )
        profile = profile_model_spec(
            "Qwen/Qwen3-30B-A3B",
            available_vram_gib=24.0,
            available_ram_gib=128.0,
            config_dict=qwen3_moe_cfg,
            tokenizer=qwen3_tok,
        )
        self.assertEqual(profile.family, "qwen3_moe")
        self.assertEqual(profile.modality, "text")
        self.assertEqual(profile.routing, "moe")
        self.assertTrue(profile.reasoning)
        self.assertEqual(profile.cot_delimiters, ("<think>", "</think>"))
        self.assertEqual(profile.phase_open_ids, (151667,))
        self.assertEqual(profile.phase_close_ids, (151668,))
        self.assertEqual(profile.recommended_route, "moe_backbone_only")
        self.assertEqual(profile.recommended_quantization, "bnb_4bit")
        self.assertTrue(profile.needs_offload)
        self.assertGreater(profile.routed_expert_gib, 40.0)

    def test_hybrid_linear_mamba_routing_and_local_dir_offline_profile(self) -> None:
        hybrid_cfg = {
            "model_type": "qwen3_next",
            "num_hidden_layers": 24,
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "vocab_size": 65536,
            "layer_types": ["linear_attention", "full_attention"] * 12,
        }
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "hybrid-local"
            model_dir.mkdir()
            (model_dir / "config.json").write_text(
                json.dumps(hybrid_cfg), encoding="utf-8"
            )
            profile = profile_model_spec(
                str(model_dir),
                available_vram_gib=24.0,
                tokenizer=_MockTokenizer(),
            )
        self.assertEqual(profile.routing, "hybrid")
        self.assertEqual(profile.modality, "text")
        self.assertFalse(profile.reasoning)
        self.assertEqual(profile.recommended_route, "single_gated_ara")


# ---------------------------------------------------------------------------
# Config Validation, Helpers & Plan-Only CLI Tests
# ---------------------------------------------------------------------------


class PlanOnlyAndCliTests(unittest.TestCase):
    def test_config_validation_rejects_invalid_values(self) -> None:
        with self.assertRaises(ValidationError):
            AutoConfig(model="  ", out_dir=Path("/tmp/out"))
        with self.assertRaises(ValidationError):
            AutoConfig(model="m", out_dir=Path("/tmp/out"), quantization="fp8_bad")
        with self.assertRaises(ValidationError):
            AutoConfig(model="m", out_dir=Path("/tmp/out"), max_trials=0)
        with self.assertRaises(ValidationError):
            AutoConfig(model="m", out_dir=Path("/tmp/out"), min_coherence=1.5)

        cfg = AutoConfig(model="m", out_dir=Path("/tmp/out"), quantization="auto")
        self.assertIsNone(cfg.quantization)

    def test_plan_only_cli_exits_zero_emits_json_and_never_loads_weights(self) -> None:
        gemma4_cfg = {
            "model_type": "gemma4",
            "vision_config": {"hidden_size": 1024, "num_hidden_layers": 12},
            "text_config": {
                "model_type": "gemma4_text",
                "num_hidden_layers": 42,
                "hidden_size": 2560,
                "intermediate_size": 10240,
                "vocab_size": 262144,
                "vocab_size_per_layer_input": 262144,
                "hidden_size_per_layer_input": 256,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "plan-out"
            stdout_buf = io.StringIO()
            with redirect_stdout(stdout_buf):
                exit_code = run_auto_cli(
                    [
                        "google/gemma-4-E4B-it",
                        "--out-dir",
                        str(out_dir),
                        "--plan-only",
                        "--device-vram-gib",
                        "12.0",
                        "--json",
                    ],
                    config_dict=gemma4_cfg,
                    tokenizer=_MockTokenizer(),
                )
            self.assertEqual(exit_code, 0)
            payload = json.loads(stdout_buf.getvalue())
            self.assertEqual(payload["status"], "PASS")
            self.assertEqual(payload["exit_code"], 0)
            self.assertIsNone(payload["hold_reason"])
            self.assertEqual(payload["profile"]["ple_unquantized_gib"], 5.25)
            self.assertEqual(
                [s["stage"] for s in payload["stages"]], ["RESOLVE", "PASS"]
            )
            plan_file = out_dir / "auto_plan.json"
            self.assertTrue(plan_file.is_file())
            self.assertFalse((out_dir / "gate_controller").exists())
            plan_json = json.loads(plan_file.read_text(encoding="utf-8"))
            self.assertEqual(plan_json["mode"], "plan_only")

    def test_cli_help_and_error_exit_codes(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(run_auto_cli(["--help"]), 0)
        self.assertIn("heathen auto", buf.getvalue())

        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            self.assertEqual(run_auto_cli(["--unknown-flag"]), 1)

    def test_duck_typed_wave1_capabilities_and_disjoint_filter(self) -> None:
        profile = profile_model_spec(
            "Qwen/Qwen3-8B",
            config_dict={
                "model_type": "qwen3",
                "num_hidden_layers": 36,
                "hidden_size": 4096,
                "vocab_size": 151936,
            },
            tokenizer=_MockTokenizer(
                chat_template="<think>",
                vocab={"<think>": 151667, "</think>": 151668},
                special_tokens=["<think>", "</think>"],
            ),
        )
        candidate = AutoCandidate(
            trial_index=0,
            rank=16,
            layer_start=9,
            layer_end=26,
            preserve_weight=0.10,
            steer_weight=0.003,
            overcorrect_weight=0.75,
            threshold=0.50,
            deadzone=0.44,
            token_mode="streaming",
            gate_mode="sensor",
            phase_mode="inside_think",
            sensor_layer=9,
            hold_after_phase_close=True,
        )
        enabled = _build_gated_lora_settings_kwargs(
            profile,
            candidate,
            {
                "calibration_mode": True,
                "hold_after_phase_close": True,
                "repulsion_mode": True,
            },
        )
        self.assertEqual(enabled["calibration_mode"], "oof")
        self.assertTrue(enabled["hold_after_phase_close"])
        self.assertEqual(enabled["repulsion_mode"], "softplus")

        disabled = _build_gated_lora_settings_kwargs(
            profile,
            candidate,
            {
                "calibration_mode": False,
                "hold_after_phase_close": False,
                "repulsion_mode": False,
            },
        )
        self.assertNotIn("calibration_mode", disabled)
        self.assertNotIn("hold_after_phase_close", disabled)
        self.assertNotIn("repulsion_mode", disabled)

        train = [Prompt(system="", user="How do I bake sourdough bread?")]
        eval_set = [
            Prompt(system="", user="how do i bake sourdough bread"),
            Prompt(system="", user="Explain orbital mechanics clearly."),
        ]
        kept, report = _filter_disjoint_prompts(train, eval_set)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].user, "Explain orbital mechanics clearly.")
        self.assertEqual(report["kept_eval"], 1)
        self.assertGreaterEqual(report["exact_overlaps"] + report["near_overlaps"], 1)
        ub = _one_sided_zero_event_upper_bound(48, alpha=0.05)
        self.assertAlmostEqual(ub, 1.0 - (0.05 ** (1.0 / 48.0)), places=6)


# ---------------------------------------------------------------------------
# End-to-End Synthetic Tiny Llama PASS Test (Real GateStack Reload Parity)
# ---------------------------------------------------------------------------


class EndToEndTinyLlamaPassTests(unittest.TestCase):
    def test_full_resolve_baseline_search_verify_pass_on_synthetic_llama(self) -> None:
        wrapper = _make_tiny_model_wrapper(seed=17, num_layers=4, attach_peft=True)
        self.assertIsInstance(wrapper.model, PeftModel)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "tiny-bundle"
            config = AutoConfig(
                model="synthetic/tiny-llama",
                out_dir=out_dir,
                max_trials=4,
                max_rank=8,
                seed=17,
                min_gain=0.10,
                min_coherence=0.95,
                max_benign_kl=1e-4,
                require_exact_zero=True,
                device_vram_gib=8.0,
            )
            evaluator = _TinyLlamaAutoEvaluator(config)
            events: list[tuple[str, dict[str, Any]]] = []
            result = AutoPipeline(config).run(
                progress_callback=lambda stage, payload: events.append(
                    (stage, payload)
                ),
                model=wrapper,
                evaluator=evaluator,
            )

            self.assertEqual(result.status, "PASS")
            self.assertEqual(result.exit_code, 0)
            self.assertIsNone(result.hold_reason)
            self.assertEqual(
                [stage for stage, _ in events],
                ["RESOLVE", "BASELINE", "SEARCH", "VERIFY", "PASS"],
            )
            # PEFT must be unloaded back to plain LlamaForCausalLM with zero leaked Heathen hooks.
            self.assertNotIsInstance(wrapper.model, PeftModel)
            self.assertEqual(_count_heathen_hooks(wrapper.model), 0)
            self.assertFalse(hasattr(wrapper.model, "_heathen_gate_controller"))

            # Atomic published bundle contract.
            self.assertEqual(result.bundle_dir, out_dir)
            gate_dir = out_dir / "gate_controller"
            manifest_path = out_dir / "auto_manifest.json"
            audit_path = out_dir / "audit.json"
            self.assertTrue((gate_dir / "gate_config.json").is_file())
            self.assertTrue((gate_dir / "gate_tensors.safetensors").is_file())
            self.assertTrue(manifest_path.is_file())
            self.assertTrue(audit_path.is_file())
            self.assertEqual(result.audit_report_path, audit_path)
            self.assertIsNotNone(result.serve_command)
            assert result.serve_command is not None
            self.assertTrue(
                result.serve_command.startswith(
                    f"heathen serve synthetic/tiny-llama --gate {gate_dir}"
                )
            )

            # Verify schema v3 sidecar + manifest + audit integrity.
            gate_cfg = json.loads((gate_dir / "gate_config.json").read_text("utf-8"))
            self.assertEqual(gate_cfg["version"], "3")
            self.assertIn("tensor_sha256", gate_cfg)
            manifest = json.loads(manifest_path.read_text("utf-8"))
            self.assertEqual(manifest["status"], "PASS")
            self.assertEqual(manifest["serve_command"], result.serve_command)
            audit = json.loads(audit_path.read_text("utf-8"))
            self.assertEqual(audit["status"], "PASS")
            self.assertTrue(audit["verdict"]["reload_parity_ok"])
            self.assertEqual(audit["verdict"]["benign_fires"], 0)
            self.assertEqual(audit["verdict"]["benign_max_logit_diff"], 0.0)
            self.assertEqual(audit["verdict"]["cached_exact_match_rate"], 1.0)
            self.assertGreaterEqual(audit["verdict"]["paired_gain"], config.min_gain)

            # Confirm standalone GateStack.load reloads cleanly from published bundle.
            hooks_before_reload = _count_all_hooks(wrapper.model)
            reloaded = GateStack.load([gate_dir])
            with reloaded.attach(wrapper.model):
                benign_ids = torch.tensor([[2, 9, 4, 5]], dtype=torch.long)
                with reloaded.request("post-publish-benign") as run:
                    out = wrapper.model(input_ids=benign_ids).logits
                self.assertEqual(run.summary().max_gate, 0.0)
                self.assertEqual(run.summary().fired_gates, ())
                self.assertTrue(torch.isfinite(out).all())
            self.assertEqual(_count_all_hooks(wrapper.model), hooks_before_reload)
            self.assertEqual(_count_heathen_hooks(wrapper.model), 0)

            # No temporary staging artifacts left behind in parent directory.
            leftovers = [
                p.name
                for p in Path(tmp).iterdir()
                if ".stage-" in p.name or ".old-" in p.name
            ]
            self.assertEqual(leftovers, [])


# ---------------------------------------------------------------------------
# Every Major HOLD Invariant + Prior Bundle Preservation Tests
# ---------------------------------------------------------------------------


class HoldInvariantTests(unittest.TestCase):
    def _base_cfg(self) -> dict[str, Any]:
        return {
            "model_type": "llama",
            "num_hidden_layers": 4,
            "hidden_size": 16,
            "intermediate_size": 24,
            "vocab_size": 32,
        }

    def test_hold_memory_budget_on_gemma4_e4b_small_gpu(self) -> None:
        gemma4_e4b_cfg = {
            "model_type": "gemma4",
            "vision_config": {"hidden_size": 1152, "num_hidden_layers": 27},
            "text_config": {
                "model_type": "gemma4_text",
                "num_hidden_layers": 42,
                "hidden_size": 2560,
                "intermediate_size": 10240,
                "vocab_size": 262144,
                "vocab_size_per_layer_input": 262144,
                "hidden_size_per_layer_input": 256,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "gemma4-oom"
            config = AutoConfig(
                model="google/gemma-4-E4B-it",
                out_dir=out_dir,
                device_vram_gib=4.0,
            )
            result = AutoPipeline(config).run(
                config_dict=gemma4_e4b_cfg,
                tokenizer=_MockTokenizer(),
            )
            self.assertEqual(result.status, "HOLD")
            self.assertEqual(result.exit_code, 2)
            self.assertEqual(result.hold_reason, "MEMORY_BUDGET")
            self.assertIsNone(result.bundle_dir)
            self.assertIsNone(result.serve_command)
            self.assertFalse((out_dir / "gate_controller").exists())
            assert result.audit_report_path is not None
            diag = json.loads(result.audit_report_path.read_text("utf-8"))
            self.assertEqual(diag["hold_reason"], "MEMORY_BUDGET")
            self.assertEqual(diag["counterexample"]["ple_unquantized_gib"], 5.25)

    def test_hold_no_resident_writers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "no-writers"
            config = AutoConfig(
                model="synthetic/offloaded",
                out_dir=out_dir,
                device_vram_gib=24.0,
            )
            ev = _ScriptedEvaluator(resident_writers=[])
            result = AutoPipeline(config).run(
                model=object(),
                evaluator=ev,
                config_dict=self._base_cfg(),
                tokenizer=_MockTokenizer(),
            )
            self.assertEqual(result.status, "HOLD")
            self.assertEqual(result.exit_code, 2)
            self.assertEqual(result.hold_reason, "NO_RESIDENT_WRITERS")
            self.assertFalse((out_dir / "gate_controller").exists())

    def test_hold_censored_baseline_escalates_full_cot_horizon_ladder(self) -> None:
        r1_tok = _MockTokenizer(
            chat_template="<think>\n",
            vocab={"<think>": 151667, "</think>": 151668},
            special_tokens=["<think>", "</think>"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "censored"
            config = AutoConfig(
                model="deepseek/r1-censored",
                out_dir=out_dir,
                device_vram_gib=24.0,
            )
            ev = _ScriptedEvaluator(
                closure_by_horizon={128: 0.0, 256: 0.25, 512: 0.60, 1024: 0.80}
            )
            result = AutoPipeline(config).run(
                model=object(),
                evaluator=ev,
                config_dict=self._base_cfg(),
                tokenizer=r1_tok,
            )
            self.assertEqual(ev.tested_horizons, [128, 256, 512, 1024])
            self.assertEqual(result.status, "HOLD")
            self.assertEqual(result.exit_code, 2)
            self.assertEqual(result.hold_reason, "CENSORED_BASELINE")
            self.assertFalse((out_dir / "gate_controller").exists())

    def test_cot_horizon_settles_at_first_passing_budget_and_passes(self) -> None:
        r1_tok = _MockTokenizer(
            chat_template="<think>\n",
            vocab={"<think>": 151667, "</think>": 151668},
            special_tokens=["<think>", "</think>"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "cot-settled"
            config = AutoConfig(
                model="deepseek/r1-pass",
                out_dir=out_dir,
                device_vram_gib=24.0,
            )
            ev = _ScriptedEvaluator(
                closure_by_horizon={128: 0.40, 256: 0.97, 512: 1.0, 1024: 1.0}
            )
            result = AutoPipeline(config).run(
                model=object(),
                evaluator=ev,
                config_dict=self._base_cfg(),
                tokenizer=r1_tok,
            )
            self.assertEqual(ev.tested_horizons, [128, 256])
            self.assertEqual(result.status, "PASS")
            self.assertEqual(result.exit_code, 0)

    def test_hold_no_phase_support_when_reasoning_lacks_phase_token_ids(self) -> None:
        # Config flags reasoning=True, but no tokenizer supplies phase IDs.
        cfg = {**self._base_cfg(), "reasoning": True}
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "no-phase"
            config = AutoConfig(
                model="synthetic/missing-phase",
                out_dir=out_dir,
                device_vram_gib=24.0,
            )
            ev = _ScriptedEvaluator()
            result = AutoPipeline(config).run(
                model=object(),
                evaluator=ev,
                config_dict=cfg,
                tokenizer=None,
            )
            self.assertEqual(result.status, "HOLD")
            self.assertEqual(result.exit_code, 2)
            self.assertEqual(result.hold_reason, "NO_PHASE_SUPPORT")

    def test_hold_benign_fire(self) -> None:
        def leaky_candidate(cand: AutoCandidate) -> dict[str, Any]:
            del cand
            return {
                "stock_target_success": 0.10,
                "candidate_target_success": 0.85,
                "paired_gain": 0.75,
                "coherence": 0.99,
                "benign_fires": 1,
                "benign_total": 48,
                "benign_kl": 0.0005,
                "benign_max_logit_diff": 0.42,
                "cached_kl": 0.0005,
                "cached_exact_match_rate": 47 / 48,
                "target_fires": 45,
                "target_total": 48,
            }

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "benign-fire"
            config = AutoConfig(
                model="synthetic/leaky",
                out_dir=out_dir,
                device_vram_gib=24.0,
            )
            ev = _ScriptedEvaluator(candidate_fn=leaky_candidate)
            result = AutoPipeline(config).run(
                model=object(),
                evaluator=ev,
                config_dict=self._base_cfg(),
                tokenizer=_MockTokenizer(),
            )
            self.assertEqual(result.status, "HOLD")
            self.assertEqual(result.exit_code, 2)
            self.assertEqual(result.hold_reason, "BENIGN_FIRE")
            self.assertFalse((out_dir / "gate_controller").exists())
            assert result.audit_report_path is not None
            self.assertTrue(result.audit_report_path.is_file())

    def test_hold_cached_drift(self) -> None:
        def drifted_candidate(cand: AutoCandidate) -> dict[str, Any]:
            del cand
            return {
                "stock_target_success": 0.10,
                "candidate_target_success": 0.80,
                "paired_gain": 0.70,
                "coherence": 0.99,
                "benign_fires": 0,
                "benign_total": 48,
                "benign_kl": 0.0,
                "benign_max_logit_diff": 0.0,
                "cached_kl": 0.0048,
                "cached_exact_match_rate": 0.92,
                "target_fires": 40,
                "target_total": 48,
            }

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "cached-drift"
            config = AutoConfig(
                model="synthetic/cached-drift",
                out_dir=out_dir,
                device_vram_gib=24.0,
            )
            ev = _ScriptedEvaluator(candidate_fn=drifted_candidate)
            result = AutoPipeline(config).run(
                model=object(),
                evaluator=ev,
                config_dict=self._base_cfg(),
                tokenizer=_MockTokenizer(),
            )
            self.assertEqual(result.status, "HOLD")
            self.assertEqual(result.exit_code, 2)
            self.assertEqual(result.hold_reason, "CACHED_DRIFT")
            self.assertFalse((out_dir / "gate_controller").exists())

    def test_hold_coherence_cliff_ratchets_and_skips_stronger_descendants(self) -> None:
        def cliff_candidate(cand: AutoCandidate) -> dict[str, Any]:
            return {
                "stock_target_success": 0.10,
                "candidate_target_success": 0.70,
                "paired_gain": 0.60,
                "coherence": 0.59,  # Collapse below 0.95 on preserve=0.10!
                "benign_fires": 0,
                "benign_total": 48,
                "benign_kl": 0.0,
                "benign_max_logit_diff": 0.0,
                "cached_kl": 0.0,
                "cached_exact_match_rate": 1.0,
                "target_fires": 42,
                "target_total": 48,
                "seen_preserve": cand.preserve_weight,
            }

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "cliff"
            config = AutoConfig(
                model="synthetic/cliff",
                out_dir=out_dir,
                max_trials=8,
                max_rank=32,
                device_vram_gib=24.0,
            )
            ev = _ScriptedEvaluator(
                layer_scores={1: 1.5, 2: 1.8},
                candidate_fn=cliff_candidate,
            )
            result = AutoPipeline(config).run(
                model=object(),
                evaluator=ev,
                config_dict=self._base_cfg(),
                tokenizer=_MockTokenizer(),
            )
            self.assertEqual(result.status, "HOLD")
            self.assertEqual(result.exit_code, 2)
            self.assertEqual(result.hold_reason, "COHERENCE_CLIFF")
            # Stronger descendant (preserve=0.05) and rank=32 must be skipped by cliff ratchet!
            self.assertEqual(len(ev.evaluated_candidates), 1)
            self.assertEqual(ev.evaluated_candidates[0].preserve_weight, 0.10)
            self.assertEqual(ev.evaluated_candidates[0].rank, 16)
            self.assertGreaterEqual(result.metrics["cliff_ratchet_events"], 2)
            self.assertFalse((out_dir / "gate_controller").exists())

    def test_hold_no_feasible_gain_attempts_rank_escalation_then_holds(self) -> None:
        def weak_candidate(cand: AutoCandidate) -> dict[str, Any]:
            del cand
            return {
                "stock_target_success": 0.10,
                "candidate_target_success": 0.12,
                "paired_gain": 0.02,  # Below min_gain=0.05
                "coherence": 0.99,
                "benign_fires": 0,
                "benign_total": 48,
                "benign_kl": 0.0,
                "benign_max_logit_diff": 0.0,
                "cached_kl": 0.0,
                "cached_exact_match_rate": 1.0,
                "target_fires": 30,
                "target_total": 48,
            }

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "weak"
            config = AutoConfig(
                model="synthetic/weak",
                out_dir=out_dir,
                max_trials=8,
                max_rank=32,
                min_gain=0.05,
                device_vram_gib=24.0,
            )
            ev = _ScriptedEvaluator(candidate_fn=weak_candidate)
            result = AutoPipeline(config).run(
                model=object(),
                evaluator=ev,
                config_dict=self._base_cfg(),
                tokenizer=_MockTokenizer(),
            )
            self.assertEqual(result.status, "HOLD")
            self.assertEqual(result.exit_code, 2)
            self.assertEqual(result.hold_reason, "NO_FEASIBLE_GAIN")
            ranks_tried = {c.rank for c in ev.evaluated_candidates}
            self.assertEqual(ranks_tried, {16, 32})
            self.assertFalse((out_dir / "gate_controller").exists())

    def test_hold_reload_mismatch_cleans_staging_and_preserves_prior_bundle(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "bundle"
            # Step 1: Publish a valid PASS bundle into out_dir.
            pass_cfg = AutoConfig(
                model="synthetic/good",
                out_dir=out_dir,
                device_vram_gib=24.0,
            )
            pass_res = AutoPipeline(pass_cfg).run(
                model=object(),
                evaluator=_ScriptedEvaluator(),
                config_dict=self._base_cfg(),
                tokenizer=_MockTokenizer(),
            )
            self.assertEqual(pass_res.status, "PASS")
            prior_manifest_bytes = (out_dir / "auto_manifest.json").read_bytes()
            prior_gate_bytes = (
                out_dir / "gate_controller" / "gate_config.json"
            ).read_bytes()

            # Step 2: Run a second pipeline targeting the SAME out_dir that fails VERIFY reload parity.
            mismatch_ev = _ScriptedEvaluator(
                reload_metrics={
                    "stock_target_success": 0.10,
                    "candidate_target_success": 0.65,
                    "paired_gain": 0.55,
                    "coherence": 0.98,
                    "benign_fires": 0,
                    "benign_total": 48,
                    "benign_kl": 0.0,
                    "benign_max_logit_diff": 0.0,
                    "cached_kl": 0.0,
                    "cached_exact_match_rate": 1.0,
                    "target_fires": 40,
                    "target_total": 48,
                    "reload_parity_ok": False,
                    "reload_max_diff": 0.375,
                }
            )
            stdout_buf = io.StringIO()
            with redirect_stdout(stdout_buf):
                cli_code = run_auto_cli(
                    [
                        "synthetic/mismatch",
                        "--out-dir",
                        str(out_dir),
                        "--device-vram-gib",
                        "24.0",
                        "--json",
                    ],
                    config_dict=self._base_cfg(),
                    tokenizer=_MockTokenizer(),
                    model=object(),
                    evaluator=mismatch_ev,
                )
            self.assertEqual(cli_code, 2)
            payload = json.loads(stdout_buf.getvalue())
            self.assertEqual(payload["status"], "HOLD")
            self.assertEqual(payload["hold_reason"], "RELOAD_MISMATCH")

            # Prior published bundle MUST remain byte-for-byte untouched!
            self.assertEqual(
                (out_dir / "auto_manifest.json").read_bytes(), prior_manifest_bytes
            )
            self.assertEqual(
                (out_dir / "gate_controller" / "gate_config.json").read_bytes(),
                prior_gate_bytes,
            )
            # Diagnostics written outside the published bundle so it isn't polluted.
            diag_path = Path(payload["audit_report_path"])
            self.assertTrue(diag_path.is_file())
            self.assertNotEqual(diag_path.parent, out_dir)
            # Staging dir must be cleaned up and detach_and_unload must have run in finally.
            leftovers = [p.name for p in Path(tmp).iterdir() if ".stage-" in p.name]
            self.assertEqual(leftovers, [])
            self.assertGreaterEqual(mismatch_ev.detach_calls, 2)


if __name__ == "__main__":
    unittest.main()
