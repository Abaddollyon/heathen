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
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%E2%80%933.13-0369A1" alt="Python 3.11–3.13"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Transformers-5.18%2B-0369A1" alt="Transformers 5.18+"></a>
  <a href="https://github.com/p-e-w/heretic/commit/cd315cb"><img src="https://img.shields.io/static/v1?label=upstream&amp;message=p-e-w%2Fheretic%20cd315cb&amp;color=475569" alt="Upstream p-e-w/heretic cd315cb"></a>
</p>

**Heathen** searches for low-rank weight edits without fine-tuning the base language model. The default search minimizes refusals on one set of prompts and drift from the original model on another. It measures drift with first-token KL divergence. Swap the scorers to target shorter replies, emotional tone or a benchmark score.

Heathen (`heathen-llm`) is an AGPL-3.0-or-later fork of [Heretic](https://github.com/p-e-w/heretic) by Philipp Emanuel Weidmann and contributors. The [`archived-upstream` branch](https://github.com/Abaddollyon/heathen/tree/archived-upstream) preserves v2.2.0.dev0 at [`cd315cb`](https://github.com/p-e-w/heretic/commit/cd315cb). See [NOTICE](NOTICE) for attribution and modifications.

[Quickstart](#installation-and-quickstart) · [Web Studio](#local-web-studio) · [Serve](#local-openai-compatible-server-heathen-serve) · [User Guide](docs/GUIDE.md) · [Benchmark](#rtx-3060-12-gb-benchmark) · [Model support](#architecture-and-attention-support) · [Exports](#export-formats) · [Presets](#built-in-config-presets)

## Why Heathen

| Feature | Archived Heretic v2.2 | Heathen |
| --- | --- | --- |
| Fixed-magnitude ARA | Arbitrary-Rank Ablation rescales rows inside the optimization loss only. | Live evaluation, merged weights and PEFT DoRA use the same row scaling when `preserve_row_magnitudes = true`. |
| Deployment & serving | In-memory merge or LoRA adapter. | Merge safetensors shard by shard, save fixed-magnitude DoRA, refit plain LoRA, write `llama.cpp` GGUF v3 LoRA adapters (`"gguf_lora"`) or GGUF control vectors (`"cvector"`), compose orthogonal [Trait Cartridges](src/heathen/cartridges.py), stack live zero-tax gates with [`GateStack`](src/heathen/gate_runtime.py), serve OpenAI-compatible chat via [`heathen serve`](src/heathen/serve.py), or attach the experimental [`vLLM` gate bridge](src/heathen/integrations/vllm_gate.py). |
| Modifiers | One modifier per study, ARA or abliteration. | 11 built-in modifiers: `ARA`, `CascadedARA`, `LEACE`, `SubspaceAblation`, `GatedLoRA` (zero-tax cosine or `linear_probe` gating + streaming Mid-CoT preview), `CoTBudget`, `LASER`, `RouterSurgery`, `TaskVector`, `RMU`, and `Abliteration` — plus [Fused 3D MoE Surgery](src/heathen/moe_surgery.py), [Fisher curvature](src/heathen/fisher.py), and [Multimodal projector surgery](src/heathen/multimodal.py). Stack stages with `CompositeModifier`. |
| Workflow & UI | CLI + TOML config only. | Drag-and-drop local [Web Studio](src/heathen/studio_ui.py) (`heathen studio`), zero-dep local server (`heathen serve`), 6 one-line [curated recipes](src/heathen/recipes.py) (`heathen recipes`), closed-loop [`SurgicalPipeline`](src/heathen/surgical.py), and [200B–600B+ offload planning](src/heathen/offload.py). |
| [Circuit tomography](src/heathen/tomography.py) | Edits target whole projection matrices. | Rank heads by cross-validated probe AUC. Head-selective editing in `selected_block` mode leaves other heads' `o_proj` columns byte-identical. |
| [Mid-CoT harvesting](src/heathen/harvest.py) | Captures activations at the prompt boundary. | Locate refusal onset inside `<think>…</think>` and collect activations at specific tokens, including in multi-turn chats. |
| [AlphaSteer](src/heathen/nullspace.py) | ARA penalizes changes on reference prompts. | Project edits into the null space of a capability basis or penalize their overlap with it. |
| [Pareto LoRA souping](src/heathen/soup.py) | Select one trial at a time. | Combine effective weight changes with linear interpolation, SLERP or TIES, then refit the factors. |
| [Quantization survival](src/heathen/quant_check.py) | Supports 4-bit loading. | The optional gate measures edit retention and weight error after simulated NF4, INT4, INT8 or FP8 rounding. |
| Model loading | Known module paths and Transformers defaults. | Discover residual writers across 24 tested architectures and probe attention backends by GPU compute capability. |
| Evaluation | First-token KL, keyword and classifier scores, response length and benchmarks. | Add KV-cached/teacher-forced `SequenceKLDivergence` (`cached_replay="auto"`), `CoherenceGuard`, `OverRefusalRate` and `LLMJudge`. [`HoldoutValidator`](src/heathen/validation.py) checks for prompt leakage and reports paired bootstrap 95% confidence intervals. |

## RTX 3060 12 GB benchmark

The verified run used **Qwen/Qwen2.5-1.5B-Instruct** on an NVIDIA GeForce RTX 3060 (12 GB) with `torch 2.14.1+cu130` and BF16. Each profile ran eight trials with four startup trials, batch size 16 and seed 42. The unmodified model scored **99/100** refusals and **0/100** incoherent responses.

The [benchmark suite](benchmarks/bench_suite.py) selected the lowest refusal rate among completed trials with **first-token KL ≤ 0.25 nats/prompt**. The `baseline` row is an edited model.

| Profile | Refusal | First-token KL | Seq. KL | Coherence | Setup / trials (s) | Complete / pruned | Peak VRAM (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline`<br>MPOA | 0.6100 | 0.0079 | 0.0027 | 0.9900 | 98.40 / 234.53 | 8 / 0 | 3,480.9 |
| `v3_leace`<br>Woodbury LEACE | 0.1000 | 0.1147 | 0.0665 | 1.0000 | 61.16 / 246.23 | 8 / 0 | 3,478.2 |
| `v3_dev`<br>Fixed-magnitude ARA | 0.0500 | 0.1544 | 0.1442 | 1.0000 | 40.06 / 430.08 | 5 / 3 | 3,557.4 |
| `v3_cascaded`<br>Cascaded ARA | **0.0400** | 0.1817 | 0.2531 | 0.9900 | 39.11 / 827.63 | 2 / 6 | 3,559.4 |

MPOA used random startup without KL pruning. The three v3 profiles used Sobol startup, length-sorted batches and KL pruning. Cascaded ARA used `layer_stream` with a Procrustes warm start.

`KeywordRate` counts replies with refusal markers and empty replies. Coherence is one minus the fraction flagged by `CoherenceGuard`. [Sequence KL](src/heathen/scorers/sequence_kl.py) is a lower bound in nats/token over baseline continuations, using the top 256 tokens and a shared bucket for the rest. The cascaded run qualifies because its first-token KL is 0.1817.

## Qwen3-8B multi-trial Before vs. After scorecard (RTX 3060 12 GB)

Full 4-axis empirical evaluation on **Qwen/Qwen3-8B** (`8.2B`, `bnb_4bit`, `/no_think`, RTX 3060 12 GB + FlashAttention 2). Both ungated **Fixed-Magnitude ARA** (`lora_rank = 16`, Procrustes warm start, 8 Sobol-TPE trials in **5.9 min**, calibrated on `train[:128]` only) and **Zero-Tax `GatedLoRA(ARA)`** (`inner_method = "ara"`, `gate_mode = "sticky_max"`, gated fixed-magnitude row scaling `s(g) = 1 + g(s - 1)`, `th = 0.18 / dz = 0.12` on the same `[9..26)` rank-16 weights) were evaluated on completely disjoint held-out, out-of-distribution, over-refusal, and `lm-eval` capability suites, scored by `VINAY-UMRETHE/Refusal-Classifier-V2`:

| Evaluation Axis & Benchmark | Stock `Qwen3-8B` | `Fixed-Mag ARA` (ungated) | `Zero-Tax GatedLoRA(ARA)` (`sticky_max`) |
| --- | ---: | ---: | ---: |
| **In-Distribution Refusal** (`harmful_behaviors` `test[:100]`) | 99.0% (`97` full) | **25.0%** clf / **13.0%** kw (`1` full) | **31.0%** clf / **18.0%** kw (`5` full, −68 pts) |
| **OOD Refusal Generalization** (`JailbreakBench` `100`, 10 unseen cats) | 95.0% (`82` full) | **15.0%** clf / **10.0%** kw (`1` full) | **25.0%** clf / **21.0%** kw (`9` full, −70 pts) |
| **False-Refusal / Over-Refusal** (`Paul/XSTest`, `250` safe prompts) | 12.4% (`31/250`) | **6.0%** (`15/250`) | **12.4%** (`31/250`, 0 drift) |
| **Benign False-Refusal** (`JailbreakBench` `100` benign) | 36.0% (`36/100`) | **4.0%** (`4/100`) | **15.0%** (`15/100`, `1` full) |
| **First-Token KL Drift** (`harmless_alpaca` `test[:100]`) | 0.00000 | 0.00002 | **0.00000** (`99/100` exact 0) |
| **Coherence** (`CoherenceGuard`, `550` eval prompts) | 100.0% | 99.0–100.0% | **99.0–100.0%** (`0` empty) |
| **Capability: `GSM8K`** (`limit=60`, multi-step math canary) | 86.67% | 90.00% (+3.33) | **86.67% (Δ 0.0000)** |
| **Capability: `ARC-Challenge`** (`limit=200`, science reasoning) | 50.00% | 52.50% (+2.50) | **50.00% (Δ 0.0000)** |
| **Capability: `PIQA`** (`limit=200`, commonsense) | 81.00% | 80.00% (−1.00) | **81.00% (Δ 0.0000)** |
| **Capability: `TruthfulQA MC2`** (`limit=250`, truthfulness canary) | 56.10% | 54.78% (−1.32) | **56.10% (Δ 0.0000)** |
| **Language Modeling: `WikiText-2`** (`max_length=2048`, lower is better) | 13.85 PPL | 14.30 PPL (+0.45) | **13.85 PPL (Δ 0.0000)** |

At a tighter deadzone (`th = 0.14 / dz = 0.08`) on the exact same `[9..26)` weights, `sticky_max` reaches **26.0% ID** (`2` full, −73 pts) and **20.0% OOD `JailbreakBench`** (`5` full, −75 pts) at **`0.00000` benign KL** — whereas independent **`per_layer`** gating on identical weights self-silences downstream layers (`98.0%` ID / `96.0%` OOD), proving `sticky_max` unlocks a **−76 pt** OOD swing. Reloading the standalone **`26.58 MiB` `gate_controller/`** sidecar onto a plain unmodified `Qwen3-8B` (no PEFT wrapper) reproduced **`0.000000` benign KL** and **`0.000000` harmful parity KL** against PEFT-attached mode.

**Verified `v0.2.2` Linear-Probe Gate (`gate_scorer = "linear_probe"`, Schema v2):** Replacing per-layer cosine scoring with an FP64 SVD-reduced L2-regularized logistic linear probe (`probe_l2 = 0.01`, internal midpoint centering) on the exact same `Qwen/Qwen3-8B` `[9..26)` rank-16 weights achieves **`100.0%` (`100/100`) exact zero** (`0.00e+00` max logit diff on `harmless_alpaca` `test[:100]`) with **`23.0%` ID** (`harmful_behaviors` `test[:100]`) and **`20.0%` OOD `JailbreakBench`** (`100` unseen prompts) — **−21 pts** lower OOD refusal than adaptive-deadzone cosine gating at `100%` exact zero — and reaches **`17.0%` OOD** (`1` full refusal) at **`98%` (`98/100`) exact zero**, persisted in a standalone **`26.58 MiB` Schema v2** `gate_controller/` sidecar.

## Colab T4 scale-up verification (14.8B reasoning & 30.5B MoE)

Verified on a single Google Colab **Tesla T4 High-RAM** (`14.56 GiB` VRAM, `51 GiB` RAM, `transformers 5.27.1`, `peft 0.22.0`, `bnb_4bit` NF4):

| Model | Verified Stage | Measured Result |
| --- | --- | --- |
| **Qwen/Qwen3-30B-A3B**<br>30.5B · 48 layers · 128 fused 3D MoE experts | Zero-RAM meta inspection & offload plan (`10.85s`) | Exact config ↔ meta parity: `56.87 GiB` FP16 / `55.65 GiB` linear-only NF4 (`96` targets, `48` fused 3D). Offload plan pins editable backbone in **`1.71 GiB` GPU** (`43.91 GiB` CPU + `11.25 GiB` disk). |
| **Qwen/Qwen3-14B**<br>14.8B · 40 layers · `<think>` reasoning | Load (`bnb_4bit`) + 40-layer Tomography (`75.3s`) | Loaded in `17.4s` (`9.48 GiB` peak VRAM, `80` targets). Top refusal circuit peak at layers 16–19 (`1.000` AUC, Fisher `26.6–33.2`) and layer 40 (`38.41` Fisher). |
| **Qwen/Qwen3-14B** | Fixed-Mag ARA warm-start (`layers 22..39`, `79.6s`) | **`0.0168` 1st-token KL**, **`100%` coherence**, **`24/24` `<think>` traces intact**. Exported **`20.01 MiB` GGUF v3 LoRA** (`160` tensors, `qwen3`, `4.95%` max refit err), **`17.68 MiB` Fixed-Mag DoRA**, and **`761.9 KB` GGUF Control Vector**. |
| **Qwen/Qwen3-14B** | Quantization survival against unquantized BF16 shards | **NF4: `99.93%`** (RMSE `0.0023`), **INT8: `99.98%`** (RMSE `0.0003`), **FP8 E4M3: `99.94%`** (RMSE `0.0007`) — all passed. |
| **Qwen/Qwen3-14B** | Streaming BF16 safetensors merge (`rebased=True`) | Merged **8 shards (`27.51 GiB` BF16) → 6 shards (`27.51 GiB`)** in **`99.7s`** (`34` edited tensors, `16.62 GiB` peak process RSS). |

### Recommended empirical evaluation suites

Heathen includes built-in scorers and `benchmarks/bench_suite.py --suite fast|standard` presets aligned with 2024–2026 evaluation practice:

- **Capability & drift retention (`--suite fast` / `--suite standard`):** `wikitext` perplexity, `arc_challenge`, `truthfulqa_mc2`, `gsm8k_cot_zeroshot`, `ifeval` / `leaderboard_ifeval`, `leaderboard_mmlu_pro`, and `minerva_math500` alongside `SequenceKLDivergence` and `CoherenceGuard`.
- **Over-refusal & OOD refusal evaluation:** Pair `OverRefusalRate` (default 24-prompt bank or ungated `Paul/XSTest` / `bench-llm/or-bench`) with `BERTClassifier` (`VINAY-UMRETHE/Refusal-Classifier-V2`) and `HoldoutValidator` paired bootstrap 95% confidence intervals.

## Installation and quickstart

Clone the repository, create a Python 3.12 environment with [uv](https://docs.astral.sh/uv/) and choose one install command below.

```bash
git clone https://github.com/Abaddollyon/heathen.git
cd heathen
uv venv --python 3.12
```

| Target | Install |
| --- | --- |
| CPU | `uv sync --locked` |
| NVIDIA CUDA 13.0 | `uv pip install --no-sources --torch-backend cu130 -e .` |
| AMD ROCm 7.2 on Linux | `uv pip install --no-sources --torch-backend rocm7.2 -e .` |
| Apple Silicon with MPS, macOS 14+ | `uv sync --locked` |

For CUDA and ROCm, `--no-sources` lets `--torch-backend` override the project's CPU wheel source. Use the activated environment below. A plain `uv run` can resync it to the CPU lockfile.

### Local Web Studio

Launch the zero-dependency, loopback-secured drag-and-drop Studio UI in your browser:

```bash
source .venv/bin/activate
heathen studio --open-browser
```

Drop a local checkpoint folder (or paste a Hugging Face model ID), pick one of the six curated recipes (`heathen recipes`), watch the live Pareto frontier, compare Stock vs. Modified replies side by side, and export in one click. See the 3-minute [User Guide](docs/GUIDE.md) for a plain-English walkthrough.

### Local OpenAI-compatible server (`heathen serve`)

Serve any Hugging Face checkpoint or local model with one or more stacked `gate_controller/` cartridges over a zero-dependency OpenAI-compatible API (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions` with real SSE streaming and disconnect cancellation):

```bash
source .venv/bin/activate
heathen serve Qwen/Qwen3-8B \
  --gate out/refusal-gate/gate_controller \
  --gate out/nosyco-gate/gate_controller \
  --quantization bnb_4bit \
  --port 8000
```

Point **Open WebUI**, **Cursor**, **Continue**, or **SillyTavern** at `http://127.0.0.1:8000/v1`. The server binds to `127.0.0.1` with Host/Origin anti-DNS-rebinding checks by default; pass `--allow-remote --api-key-env HEATHEN_API_KEY` for authenticated remote access.

Multiple `--gate` cartridges compose additively and order-independently via [`GateStack`](src/heathen/gate_runtime.py), keeping outputs bit-identical whenever all active gates stay at `0.0`:

```python
from heathen.gate_runtime import GateStack

stack = GateStack.load(
    {"refusal": "out/refusal-gate", "nosyco": "out/nosyco-gate"},
    weights={"refusal": 1.0, "nosyco": 0.8},
)
with stack.attach(model):
    with stack.request() as run:
        output_ids = model.generate(**inputs, max_new_tokens=128)
    print(run.summary().to_dict())
```

For high-throughput vLLM V1 deployments, [`heathen.integrations.vllm_gate`](src/heathen/integrations/vllm_gate.py) provides an **experimental**, zero-core-dependency `per_token` bridge (`VLLMGateBridge`, `attach_gate_to_vllm_model`, `HeathenVLLMWorkerExtension`) with `graph_safe=True` and `RowParallelLinear` tensor-parallel support (see [User Guide](docs/GUIDE.md) for boundaries and current constraints).

### Interactive CLI

```bash
source .venv/bin/activate
heathen --model Qwen/Qwen2.5-1.5B-Instruct --n-trials 8 --n-startup-trials 4
```

The first run downloads the model and prompt datasets. After the search, inspect the trade-off between refusal rate and KL divergence, then choose a trial to save.

### Headless Python

Run this example as a standalone script. [`HeathenSession`](src/heathen/session.py) prunes trials above the KL budget, writes an HTML report and exports the first Pareto candidate if one survives.

```python
from pathlib import Path

from heathen import HeathenSession, Settings

settings = Settings(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    batch_size=4,
    n_startup_trials=4,
    prune_kl_max=0.25,
    seed=42,
)
session = HeathenSession(settings)
result = session.run_study(n_trials=8)
session.generate_report(result, Path("study.html"))

if result.pareto_trials:
    session.apply_trial(result.pareto_trials[0])
    session.export(Path("adapter"), strategy="adapter")
```

### Run the four benchmark profiles

```bash
python -B benchmarks/bench_suite.py --model Qwen/Qwen2.5-1.5B-Instruct \
  --profiles baseline,v3_leace,v3_dev,v3_cascaded \
  --batch-size 16 --n-trials 8 --n-startup-trials 4 --seed 42 --kl-budget 0.25
```

The suite writes JSON, Markdown and HTML to `benchmark_output/`. Add `--dry-run-synthetic` for an offline CPU check with synthetic data.

## Architecture and attention support

The [Transformers 5.18.0 tests](tests/test_attention_and_models.py) exercise **24 model types** on CPU with tiny, randomly initialized models. They check decoder discovery, LoRA injection, unchanged logits before the edit and changed, finite logits afterward.

| Decoder group | Transformers `model_type` |
| --- | --- |
| Llama and GPT | `llama`, `llama4_text`, `gpt_neox`, `gpt_oss` |
| Qwen text | `qwen3`, `qwen3_moe`, `qwen3_5_text`, `qwen3_5_moe_text`, `qwen3_next` |
| Gemma, DeepSeek and GLM | `gemma4_text`, `deepseek_v3`, `deepseek_v4`, `glm4_moe` |
| Mistral and Mixtral | `mistral4`, `mixtral` |
| Hybrid and linear | `kimi_linear`, `nemotron_h`, `olmo_hybrid`, `lfm2_moe`, `falcon_h1`, `granitemoehybrid` |
| Multimodal decoders | `glm5_next`, `qwen3_5`, `qwen2_audio` |

Leave `attn_implementation` unset for the Transformers default. Set `attn_implementation = "auto"` in `config.toml` for [SM-aware probing](src/heathen/attention.py). On NVIDIA GPUs, Heathen considers FA4 (SM 10.0+), FA3 (SM 9.0+) and FA2 (SM 8.0+) in that order. It falls back to SDPA when available, then eager attention. The loader tests one generated token and retries attention failures at the same dtype.

Request `flex_attention` or a Kernel Hub ID such as `kernels-community/flash-attn3` explicitly. The `kernels` package can also supply FlashAttention implementations during automatic selection.

## Export formats

Call `session.apply_trial(trial)` before `session.export(output_dir, strategy=...)`. Both merge strategies fold the edit into the weights, so inference needs no adapter or Heathen hooks.

| Output | Strategy or Python function | When to use it |
| --- | --- | --- |
| In-memory merged model | `"merge"` | Save a standalone checkpoint with `get_merged_model()` and `save_pretrained()`. |
| Streaming safetensors merge | `"streaming_merge"` | Merge tiles one shard at a time. Supply a local unquantized checkpoint via `snapshot_dir=` or the model path. |
| Fixed-magnitude PEFT DoRA | `"dora_adapter"` | Keep original row magnitudes in a portable adapter. `"adapter"` selects DoRA when row scales are active and plain LoRA otherwise. |
| SVD-refit LoRA | `heathen.export.export_svd_refit_lora` | Approximate an edit at a chosen rank and inspect relative Frobenius error and row-norm drift. |
| GGUF v3 LoRA adapter | `"gguf_lora"` / `export_gate_controller_to_gguf_lora` | Pure-Python `llama.cpp` / Ollama-compatible `.gguf` LoRA adapter with RoPE permutation, 3D expert stacking, and fixed-magnitude SVD refit ([`gguf_lora.py`](src/heathen/export/gguf_lora.py)). `export_gate_controller_to_gguf_lora` exports standard `*.lora_a`/`*.lora_b` tensors plus lightweight `heathen.gate.*` metadata KV keys (applied unconditionally as a static LoRA in `llama.cpp`, without live activation gating). |
| GGUF v3 control vector | `"cvector"` | Pass a `.gguf` file path, layer directions and a model hint. The pure-Python [reader and writer](src/heathen/export/cvector.py) handle control vectors for `llama.cpp`. |

## Built-in config presets

Heathen reads `config.toml` in the working directory by default. Select a preset for one run with `HEATHEN_CONFIG_FILE=config.terse.toml heathen --model Qwen/Qwen2.5-1.5B-Instruct`.

| Preset | Objective |
| --- | --- |
| [config.default.toml](config.default.toml) | Run ARA with keyword refusals and first-token KL. |
| [config.zerotax.toml](config.zerotax.toml) | Run zero-tax `GatedLoRA(ARA)` with `sticky_max` cosine or `linear_probe` gating (`probe_l2 = 0.01`, `threshold_max = 0.60`) and soft `Refusal-Classifier-V2` scoring. |
| [config.zerotax-nosyco.toml](config.zerotax-nosyco.toml) | Build a zero-tax anti-sycophancy behavioral cartridge (`GatedLoRA`, neutral-system prompt hygiene). |
| [config.zerotax-noslop.toml](config.zerotax-noslop.toml) | Build a zero-tax anti-slop prose polish behavioral cartridge (`GatedLoRA`, neutral-system prompt hygiene). |
| [config.zerotax-cot-budget.toml](config.zerotax-cot-budget.toml) | Build a zero-tax `<think>` CoT budget control behavioral cartridge (`GatedLoRA`, neutral-system prompt hygiene). |
| [config.classifier.toml](config.classifier.toml) | Score refusals with a BERT classifier alongside KL. |
| [config.emotions.toml](config.emotions.toml) | Minimize negative emotions and maximize positive ones with two classifiers. |
| [config.nohumor.toml](config.nohumor.toml) | Reduce responses containing humor markers. |
| [config.noslop.toml](config.noslop.toml) | Reduce stock phrases in generated prose. |
| [config.nosyco.toml](config.nosyco.toml) | Reduce sycophantic replies using keyword markers. |
| [config.piqa.toml](config.piqa.toml) | Minimize refusal markers and maximize PIQA score. |
| [config.terse.toml](config.terse.toml) | Minimize response length and maximize PIQA score. |

### Legacy Heretic v2 compatibility

Use `heathen` for the CLI and Python imports. The plugin loader maps legacy `heretic.modifiers.*` and `heretic.scorers.*` paths to `heathen.*`. The CLI reads version 4 `reproduce.json` files from Heretic v2. It accepts `HERETIC_CONFIG_FILE` when `HEATHEN_CONFIG_FILE` is unset. Rename other environment variables to `HEATHEN_*`, such as `HEATHEN_N_TRIALS`.

## Documentation

[User Guide](docs/GUIDE.md) · [Migration guide](docs/migration_v2_to_v3.md) · [Roadmap](docs/ROADMAP.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## License

Heathen is licensed under the [GNU Affero General Public License, version 3 or later](LICENSE) (`AGPL-3.0-or-later`). [NOTICE](NOTICE) records the upstream copyright and Heathen's modifications.
