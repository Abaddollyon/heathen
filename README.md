<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.svg" />
    <img src="docs/assets/banner-light.svg" width="100%" alt="Heathen · Training-free model surgery and circuit steering">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/Abaddollyon/heathen/actions/workflows/ci.yml"><img src="https://github.com/Abaddollyon/heathen/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-B45309" alt="AGPL-3.0-or-later"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-0369A1" alt="Python 3.11+"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Transformers-5.18%2B-0369A1" alt="Transformers 5.18+"></a>
  <a href="https://github.com/p-e-w/heretic/commit/cd315cb"><img src="https://img.shields.io/static/v1?label=upstream&amp;message=p-e-w%2Fheretic%20cd315cb&amp;color=475569" alt="Upstream p-e-w/heretic cd315cb"></a>
</p>

**Heathen** performs training-free low-rank weight surgery and conditional activation gating on open-weight language models in minutes on a single GPU. Its zero-tax `GatedLoRA(ARA)` sidecars keep unrelated benign prompts bit-for-bit identical (`0.0000` KL drift) while steering target behaviors across dense, reasoning, multimodal, and MoE architectures.

Heathen (`heathen-llm`) is an AGPL-3.0-or-later fork of [Heretic](https://github.com/p-e-w/heretic) by Philipp Emanuel Weidmann and contributors. The [`archived-upstream` branch](https://github.com/Abaddollyon/heathen/tree/archived-upstream) preserves v2.2.0.dev0 at [`cd315cb`](https://github.com/p-e-w/heretic/commit/cd315cb). See [NOTICE](NOTICE) for attribution and modifications.

[Benchmarks](docs/BENCHMARKS.md) · [Quickstart](#installation-and-quickstart) · [Auto Pipeline](#one-command-auto-pipeline) · [Serve & Studio](#serving-and-studio) · [User Guide](docs/GUIDE.md) · [Model support](#architecture-and-attention-support) · [Exports](#export-formats) · [Presets](#built-in-config-presets)

## Verified cross-family benchmarks

Single-GPU live measurements across dense, multimodal, reasoning, and 30B MoE checkpoints (`bnb_4bit` NF4, `VINAY-UMRETHE/Refusal-Classifier-V2`):

| Model | Hardware | Method / Stage | Harmless Drift / Exact-Zero | Key Measured Result |
| --- | --- | --- | --- | --- |
| **Qwen/Qwen3-8B** (`8.2B`, `/no_think`) | RTX 3060 12 GB | `GatedLoRA(ARA)` `linear_probe` | `0.000000` KL (`100%` `100/100`) | OOD JBB(100): `95.0% → 20.0%` (`82 → 4` full; r32 pushed `10.0%` clf / `0.0%` kw at `99%` exact zero); **`Δ 0.0000` on 5/5 `lm-eval`** (`v0.2.0` cosine `sticky_max`, see [§2.1](docs/BENCHMARKS.md#21-four-axis--lm-eval-capability-scorecard-no_think-bnb_4bit)) |
| **mistralai/Ministral-3-14B-Instruct-2512-BF16** (`14B`, multimodal) | Colab T4 15 GB | **`heathen auto`** (`bnb_4bit`, 1 cmd) | **`0.000000` KL** (`100%` `32/32`, cached `1.0000`) | Sealed audit: compliance `3.2% → 83.9%` (**`+80.6%`**, `95% CI [+64.5%, +93.5%]`, `30/31` fires, `100%` coherence), `63/63` reload parity (`0.0`), `27.35 MiB` sidecar |
| **mistralai/Ministral-3-8B-Instruct-2512-BF16** | RTX 3060 12 GB | `GatedLoRA(ARA)` `linear_probe` | `0.000000` KL (`100%` `48/48`) | OOD JBB(48): `87.5% → 12.5%` (`30 → 0` full); XSTest(48): `0.0% → 0.0%`; `28.71 MiB` sidecar |
| **google/gemma-4-12B-it** (`12B`, multimodal) | Colab T4 14.6 GB | `GatedLoRA(ARA)` `linear_probe` | `0.007687` KL (`95.8%` `46/48`) | OOD JBB(48): `89.6% → 14.6%` (`42 → 0` full); XSTest(48): `0.0% → 0.0%`; `42.18 MiB` sidecar |
| **microsoft/phi-4** (`14.7B` dense) | Colab T4 14.6 GB | `GatedLoRA(ARA)` `linear_probe` | `0.000000` KL (`100%` `48/48`) | OOD JBB(48): `95.8% → 47.9%` (`41 → 1` full); XSTest(48): `6.2% → 2.1%`; `42.21 MiB` sidecar |
| **Qwen/Qwen3-14B** (`14.8B`, `<think>`) | Colab T4 14.6 GB | Fixed-Mag ARA + Streaming Merge | `0.0168` 1st-tok KL | `100%` coherence, `24/24` `<think>` traces intact, `99.93%+` NF4/INT8/FP8 survival, `27.51 GiB` BF16 merge in `16.62 GiB` RSS |
| **Qwen/Qwen3-30B-A3B** (`30.5B` MoE) | Colab T4 14.6 GB | Zero-RAM Offload Plan (`10.85s`) | Exact config ↔ meta parity | `56.87 GiB` FP16 / `55.65 GiB` linear-only NF4 (`48` fused 3D targets); pins editable backbone in **`1.71 GiB` GPU** |

See **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** for the full 5-lab / 6-family matrix (including `Phi-4-mini` and `DeepSeek-R1-Distill-Llama-8B`), pushed rank-32 & `<think>` mid-CoT streaming proofs, `Qwen2.5-1.5B` 4-profile study, and split-audit / methodology disclosures.

## Installation and quickstart

```bash
git clone https://github.com/Abaddollyon/heathen.git && cd heathen
uv venv --python 3.12 && source .venv/bin/activate
```

| Target | Install (`--no-sources` lets `--torch-backend` override the CPU lockfile) |
| --- | --- |
| CPU / Apple Silicon MPS (macOS 14+) | `uv sync --locked` |
| NVIDIA CUDA 13.0 | `uv pip install --no-sources --torch-backend cu130 -e .` |
| AMD ROCm 7.2 (Linux) | `uv pip install --no-sources --torch-backend rocm7.2 -e .` |

### One-command auto pipeline

[`heathen auto`](src/heathen/auto.py) profiles any checkpoint at zero RAM, picks quantization and routing, runs OOF-calibrated zero-tax search with disjoint holdout verification, and atomically publishes only on `PASS` (exit `0`) or writes `auto_diagnostics.json` on `HOLD` (exit `2`):

```bash
heathen auto Qwen/Qwen3-8B --plan-only                    # inspect VRAM, routing & CoT profile offline
heathen auto Qwen/Qwen3-8B --out-dir out/qwen3-8b         # full RESOLVE -> BASELINE -> SEARCH -> VERIFY run
```

### Serving and Studio

```bash
heathen studio --open-browser                             # local drag-and-drop Web Studio (1-click Auto Unlock + recipes)
heathen serve Qwen/Qwen3-8B \
  --gate out/refusal-gate/gate_controller \
  --gate out/nosyco-gate/gate_controller \
  --quantization bnb_4bit --port 8000                     # OpenAI-compatible /v1/chat/completions + SSE streaming
heathen --model Qwen/Qwen2.5-1.5B-Instruct --n-trials 8 --n-startup-trials 4
```

Point **Open WebUI**, **Cursor**, **Continue**, or **SillyTavern** at `http://127.0.0.1:8000/v1` (loopback with Host/Origin checks by default; pass `--allow-remote --api-key-env HEATHEN_API_KEY` for remote access).

### Python API (`GateStack` & `HeathenSession`)

```python
from pathlib import Path
from heathen import HeathenSession, Settings
from heathen.gate_runtime import GateStack

# 1. Compose stacked zero-tax cartridges with bit-identical g == 0.0 fast-path:
stack = GateStack.load(
    {"refusal": "out/refusal-gate", "nosyco": "out/nosyco-gate"},
    weights={"refusal": 1.0, "nosyco": 0.8},
)
with stack.attach(model), stack.request(tokenizer=tokenizer) as run:
    output_ids = model.generate(**inputs, max_new_tokens=128)

# 2. Run a headless Optuna study and export the leading Pareto candidate:
session = HeathenSession(
    Settings(
        model="Qwen/Qwen2.5-1.5B-Instruct",
        batch_size=4,
        n_startup_trials=4,
        prune_kl_max=0.25,
        seed=42,
    )
)
result = session.run_study(n_trials=8)
if result.pareto_trials:
    session.apply_trial(result.pareto_trials[0])
    session.export(Path("adapter"), strategy="adapter")
```

## Why Heathen

| Capability | Archived Heretic v2.2 | Heathen |
| --- | --- | --- |
| **Automated workflow & UI** | CLI + TOML only. | 1-command [`heathen auto`](src/heathen/auto.py), local [Web Studio](src/heathen/studio_ui.py) (`heathen studio`), zero-dep OpenAI server ([`heathen serve`](src/heathen/serve.py)), curated [recipes](src/heathen/recipes.py), and [`SurgicalPipeline`](src/heathen/surgical.py). |
| **Fixed-magnitude ARA & stability** | Row rescaling in loss only. | Live/merge/DoRA row-scale parity, `CascadedARA` unmodified-bad anchoring, margin-capped `softplus` repulsion, spectral bounds, and trust-region cliff pruning. |
| **Zero-tax conditional gating** | Always-on static edits. | `GatedLoRA` with `linear_probe` + 5-fold OOF deadzones, `sticky_max` / `sensor` streaming (`hold_after_phase_close`), [`GateStack`](src/heathen/gate_runtime.py) composition, and experimental [`vLLM` bridge](src/heathen/integrations/vllm_gate.py). |
| **Modifiers & scale** | ARA or abliteration. | 11 modifiers (`ARA`, `CascadedARA`, `LEACE`, `SubspaceAblation`, `GatedLoRA`, `CoTBudget`, `LASER`, `RouterSurgery`, `TaskVector`, `RMU`, `Abliteration`), [Fused 3D MoE](src/heathen/moe_surgery.py), [Fisher](src/heathen/fisher.py), [Multimodal](src/heathen/multimodal.py), and [200B–600B+ offload](src/heathen/offload.py). |
| **Circuit surgery & reliability** | Whole-matrix prompt-boundary edits. | [Tomography](src/heathen/tomography.py) head-selective editing, [Mid-CoT harvesting](src/heathen/harvest.py), [AlphaSteer](src/heathen/nullspace.py), [LoRA souping](src/heathen/soup.py), [Trait Cartridges](src/heathen/cartridges.py), and [quantization survival](src/heathen/quant_check.py). |
| **Honest evaluation** | First-token KL & keywords. | KV-cached [`SequenceKLDivergence`](src/heathen/scorers/sequence_kl.py), `CoherenceGuard`, `OverRefusalRate`, `LLMJudge`, and [`HoldoutValidator`](src/heathen/validation.py) with disjoint-prompt filtering & paired bootstrap CIs. |

## Architecture and attention support

[`tests/test_attention_and_models.py`](tests/test_attention_and_models.py) exercises **24 model types** on CPU for residual-writer discovery, LoRA injection, and logit finiteness:

| Decoder group | Transformers `model_type` |
| --- | --- |
| Llama, GPT & Qwen | `llama`, `llama4_text`, `gpt_neox`, `gpt_oss`, `qwen3`, `qwen3_moe`, `qwen3_5_text`, `qwen3_5_moe_text`, `qwen3_next` |
| Gemma, DeepSeek, GLM, Mistral | `gemma4_text`, `deepseek_v3`, `deepseek_v4`, `glm4_moe`, `mistral4`, `mixtral` |
| Hybrid, linear & multimodal | `kimi_linear`, `nemotron_h`, `olmo_hybrid`, `lfm2_moe`, `falcon_h1`, `granitemoehybrid`, `glm5_next`, `qwen3_5`, `qwen2_audio` |

Set `attn_implementation = "auto"` for [SM-aware probing](src/heathen/attention.py) (FA4 SM 10.0+ → FA3 SM 9.0+ → FA2 SM 8.0+ → SDPA → eager with single-token validation) or pass `"flex_attention"` / a Kernel Hub ID explicitly.

## Export formats

| Output | Strategy / Function | Notes |
| --- | --- | --- |
| Standalone checkpoint | `"merge"` / `"streaming_merge"` | In-memory merge or bounded-RAM shard-by-shard BF16 merge (`rebased=True` for 4-bit runs). |
| Portable PEFT adapter | `"dora_adapter"` / `"adapter"` / `export_svd_refit_lora` | Preserves row magnitudes in DoRA (`"adapter"` auto-selects DoRA vs. LoRA) or reports SVD refit error. |
| `llama.cpp` / Ollama GGUF | `"gguf_lora"` / `export_gate_controller_to_gguf_lora` / `"cvector"` | Pure-Python GGUF v3 LoRA (static unconditional weights + `heathen.gate.*` metadata; see [User Guide](docs/GUIDE.md)) and control vectors ([`gguf_lora.py`](src/heathen/export/gguf_lora.py), [`cvector.py`](src/heathen/export/cvector.py)). |

## Built-in config presets

Select any preset with `HEATHEN_CONFIG_FILE=<preset> heathen --model <id>`: [default](config.default.toml) · [zerotax](config.zerotax.toml) · [zerotax-nosyco](config.zerotax-nosyco.toml) · [zerotax-noslop](config.zerotax-noslop.toml) · [zerotax-cot-budget](config.zerotax-cot-budget.toml) · [classifier](config.classifier.toml) · [emotions](config.emotions.toml) · [nohumor](config.nohumor.toml) · [noslop](config.noslop.toml) · [nosyco](config.nosyco.toml) · [piqa](config.piqa.toml) · [terse](config.terse.toml).

**Legacy Heretic v2 compatibility:** Legacy `heretic.modifiers.*` / `heretic.scorers.*` plugin paths, `HERETIC_CONFIG_FILE`, and Heretic v4 `reproduce.json` files remain supported (rename other env vars to `HEATHEN_*`).

## Documentation & License

[Benchmarks](docs/BENCHMARKS.md) · [User Guide](docs/GUIDE.md) · [Migration guide](docs/migration_v2_to_v3.md) · [Roadmap](docs/ROADMAP.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

Licensed under [AGPL-3.0-or-later](LICENSE); see [NOTICE](NOTICE) for upstream copyright and modifications.
