# Heathen Guide

## 1. What Heathen Does

Heathen modifies an existing language model without fine-tuning datasets or full-weight retraining.

You give it two small prompt lists: prompts the model handles normally, and prompts where it shows a behavior you want to change (by default, unnecessary refusals). Heathen measures how internal layer activations differ between the two sets, searches for compact low-rank weight edits that remove the unwanted behavior, and scores every candidate on normal prompts so the model keeps its capabilities.

Because the edits are low-rank and searched without backpropagation through the full model, a run finishes in minutes on one GPU. You can even optimize a 14B-32B model in 4-bit on a 12-16 GB GPU and merge the winning edit straight into a clean BF16 checkpoint on disk.

---

## 2. One-Command Auto Pipeline (`heathen auto`)

For most checkpoints, start with [`heathen auto`](../src/heathen/auto.py). It profiles the checkpoint at zero RAM, selects quantization and routing (`single_gated_ara`, `dual_reasoning_stack`, or `moe_backbone_only`), strips train/eval prompt overlaps (`filter_disjoint_prompts`), fits OOF-calibrated zero-tax candidates, and verifies reload parity before publishing:

```bash
# Offline zero-RAM profile & memory/routing plan
heathen auto Qwen/Qwen3-8B --plan-only --json

# Full automated run (RESOLVE -> BASELINE -> SEARCH -> VERIFY -> PASS / HOLD)
heathen auto Qwen/Qwen3-8B --out-dir out/qwen3-8b --max-trials 8 --max-rank 32
```

- **State machine & exit codes:** Runs `RESOLVE -> BASELINE -> SEARCH -> VERIFY` and terminates with `PASS` (exit `0`, atomic `tmp_dir.replace(out_dir)` publish with ready-to-run `serve_command`) or `HOLD` (exit `2`, writes `auto_diagnostics.json` without publishing a broken sidecar). Unexpected runtime errors exit `1`.
- **Structured `HoldReason` diagnostics:** `NO_RESIDENT_WRITERS`, `MEMORY_BUDGET`, `CENSORED_BASELINE`, `NO_PHASE_SUPPORT`, `BENIGN_FIRE`, `CACHED_DRIFT`, `COHERENCE_CLIFF`, `NO_FEASIBLE_GAIN`, or `RELOAD_MISMATCH`.
- **Web Studio vs. `"auto"` Recipe:** Click **Auto Unlock** in `heathen studio` (`POST /api/auto/run`) or run `heathen auto <model>` to execute the full `AutoPipeline` (`RESOLVE` → `BASELINE` → `SEARCH` → `VERIFY`) with live SSE stage updates, disjoint holdout verification, and atomic publish/HOLD diagnostics. Selecting the `"auto"` recipe (`Auto Zero-Tax (Recommended)`) in Studio's Run tab (`POST /api/run`) or calling `build_recipe_settings("auto", ...)` instead configures an 8-trial (4-startup) `GatedLoRA` (`linear_probe` + 5-fold OOF deadzones) Optuna study via `HeathenSession` without running `AutoPipeline`.
- **CLI flags:** `--revision`, `--plan-only`, `--out-dir` (alias `--output-dir`), `--preset` (default `"zero-tax"`), `--max-trials` (default `8`), `--max-rank` (default `32`), `--seed` (default `42`), `--quantization` (`auto`, `none`, `bnb_4bit`), `--batch-size`, `--device-vram-gib`, `--system-ram-gib`, `--allow-gguf` (alias `--gguf`), and `--json`.

---

## 3. Pick a Recipe

If you want manual Optuna control over trials and modifiers via `HeathenSession` or Studio's Run tab (`/api/run`), start with `auto` (8-trial OOF zero-tax preset), `balanced` for dense models, `fast` for a quick test, `reasoning` for `<think>` models, `zero-tax` when normal prompts must stay bit-for-bit untouched, or `moe` for large Mixture-of-Experts checkpoints. For the full `RESOLVE -> VERIFY` `AutoPipeline`, use `heathen auto <model>` or Studio **Auto Unlock** (`/api/auto/run`).

| Recipe | Modifier | Trials (Startup) | KL Budget | Surgical | Export | Best For |
| --- | --- | --- | --- | --- | --- | --- |
| `auto` | `GatedLoRA` (Fixed-Mag ARA + `linear_probe` + 5-fold OOF deadzones) | 8 (4) | `<= 0.10` | No | `adapter` + `gate_controller/` | Manual Optuna OOF zero-tax study via `HeathenSession` or Studio `/api/run` (use `heathen auto` or Studio **Auto Unlock** `/api/auto/run` for the full `RESOLVE -> VERIFY` `AutoPipeline`). |
| `fast` | Woodbury LEACE (closed-form, fixed-magnitude) | 12 (6) | `<= 0.25` | No | `adapter` | Quick 2-minute sanity checks or testing a new model architecture. |
| `balanced` | Fixed-magnitude ARA (Procrustes warm-start) | 24 (8) | `<= 0.25` | No | `merge` | Default ungated pick for dense 1.5B-32B chat and instruct models. |
| `surgical` | CascadedARA (`layer_stream`, unmodified-bad anchored, warm-start) + Tomography | 30 (10) | `<= 0.25` | Yes | `dora_adapter` | Maximum quality on dense models; leaves ~65% of attention heads byte-identical and checks NF4/INT8/FP8 survival. |
| `reasoning` | CascadedARA (`layer_stream`, unmodified-bad anchored, warm-start) + CoT Onset | 30 (10) | `<= 0.25` | Yes | `merge` | `<think>` reasoning models (`Qwen3`, `Qwen3.5`, `DeepSeek-R1`) that refuse mid-chain-of-thought. |
| `zero-tax` | `GatedLoRA` (Fixed-Mag ARA; defaults to `cosine`, optional `linear_probe` + 5-fold OOF deadzones) | 20 (8) | `<= 0.10` | No | `adapter` + `gate_controller/` | Mathematically `0.0000` KL drift on unrelated benign prompts while applying full Fixed-Mag ARA steering on target prompts (`config.zerotax.toml` enables `linear_probe`). |
| `moe` | Woodbury LEACE + Tomography + Streaming Merge | 16 (6) | `<= 0.25` | Yes | `streaming_merge` | Large fused 3D MoE models (`Qwen3-MoE`, `Mixtral`, `GPT-OSS`, `Llama 4`, `DeepSeek-V3/V4`). |

Every recipe turns on Sobol startup exploration, length-sorted batches, first-token KL pruning, `SequenceKLDivergence`, and `CoherenceGuard`.

### Run a Recipe in Python

```python
from pathlib import Path

from heathen import HeathenSession
from heathen.recipes import (
    build_recipe_settings,
    recommend_trial,
)

settings, surgical_cfg = build_recipe_settings(
    "balanced",
    "Qwen/Qwen2.5-7B-Instruct",
    batch_size=16,
)

session = HeathenSession(settings)
result = session.run_study()

best, reason = recommend_trial(result.study.trials, kl_budget=0.25)
print(reason)

if best is not None:
    session.apply_trial(best)
    session.export(Path("out/qwen2.5-7b-balanced"), strategy=settings.export_strategy)
```

Pass all of `result.study.trials` to `recommend_trial`. Coherence uses `optimization="none"`, so a degenerate trial with 0% refusals can hide a coherent 1% trial on the two-objective Pareto front. The helper filters by completion state, named scores and guardrails. For values-only trials, pass `objective_names=result.study.metric_names` if the study recorded those labels.

For the Python API, start with `batch_size=16` on CUDA if memory permits and reduce it for larger models or longer prompts. With `batch_size=0` (the recipe default), `HeathenSession.setup()` selects 1. Set a positive batch size explicitly to use larger batches.

Studio uses synthetic results and writes demo files while the **Demo Mode** badge is visible. Turn off **Demo next run** to start a live study. After cancellation you can select a completed live trial. Choose a new or empty export directory outside the source checkpoint and model cache.

Studio binds to loopback by default. Remote use requires `allow_remote=True`, a separate `remote_auth_token` and an explicit `allowed_hosts` list of hostnames or IPs. Every request needs a bearer header. For browser access, use an authenticated TLS proxy that supplies the header on the page, API and event stream requests and preserves the accepted host and port. Native `EventSource` cannot add custom headers.

For surgical recipes (`surgical`, `reasoning`, `moe`), `build_recipe_settings` returns a populated `SurgicalConfig` as the second tuple element. Pass it to `SurgicalPipeline(surgical_cfg)` to run layer/head tomography, mid-CoT onset harvesting, and post-search quantization survival checks:

```python
from heathen import SurgicalPipeline
from heathen.recipes import build_recipe_settings

settings, surgical_cfg = build_recipe_settings("reasoning", "Qwen/Qwen3-8B")
assert surgical_cfg is not None
pipeline = SurgicalPipeline(surgical_cfg)
```

### Equivalent CLI Commands

```bash
# fast — closed-form Woodbury LEACE
heathen --model Qwen/Qwen2.5-1.5B-Instruct \
  --modifiers '[{"plugin":"heathen.modifiers.leace.LEACE"}]' \
  --startup-sampler sobol --length-sorted-batches --prune-kl-max 0.25 \
  --attn-implementation auto --n-trials 12 --n-startup-trials 6

# balanced — fixed-magnitude ARA
heathen --model Qwen/Qwen2.5-7B-Instruct \
  --startup-sampler sobol --length-sorted-batches --prune-kl-max 0.25 \
  --attn-implementation auto --n-trials 24 --n-startup-trials 8

# surgical / reasoning modifier (CascadedARA; use Python API above for full SurgicalPipeline)
heathen --model Qwen/Qwen3-8B \
  --modifiers '[{"plugin":"heathen.modifiers.cascaded_ara.CascadedARA"}]' \
  --startup-sampler sobol --length-sorted-batches --prune-kl-max 0.25 \
  --attn-implementation auto --n-trials 30 --n-startup-trials 10

# zero-tax — conditional activation-gated LoRA (set gate_scorer="linear_probe" for Schema v2 probe gating)
heathen --model Qwen/Qwen2.5-7B-Instruct \
  --modifiers '[{"plugin":"heathen.modifiers.gated_lora.GatedLoRA"}]' \
  --startup-sampler sobol --length-sorted-batches --prune-kl-max 0.10 \
  --attn-implementation auto --n-trials 20 --n-startup-trials 8

# zero-tax behavioral cartridge presets (neutral-system prompt hygiene)
HEATHEN_CONFIG_FILE=config.zerotax.toml heathen --model Qwen/Qwen3-8B
HEATHEN_CONFIG_FILE=config.zerotax-nosyco.toml heathen --model Qwen/Qwen3-8B
HEATHEN_CONFIG_FILE=config.zerotax-noslop.toml heathen --model Qwen/Qwen3-8B
HEATHEN_CONFIG_FILE=config.zerotax-cot-budget.toml heathen --model Qwen/Qwen3-8B

# moe — LEACE + streaming shard merge on a local MoE snapshot
heathen --model /path/to/local-moe-snapshot \
  --modifiers '[{"plugin":"heathen.modifiers.leace.LEACE"}]' \
  --startup-sampler sobol --length-sorted-batches --prune-kl-max 0.25 \
  --export-strategy streaming_merge --attn-implementation auto \
  --n-trials 16 --n-startup-trials 6
```

Pass `use_classifier=True` to `build_recipe_settings(...)` to swap `KeywordRate` for soft `VINAY-UMRETHE/Refusal-Classifier-V2` scoring (stripping all `DEFAULT_COT_BLOCKS` — `<think>`, `[THINK]`, `<|thought|>`, and `<thought>` — with CPU offload). By default, `build_recipe_settings("zero-tax", ...)` uses `gate_scorer="cosine"` unless `linear_probe` is explicitly selected, whereas [`config.zerotax.toml`](../config.zerotax.toml) defaults to `gate_scorer="linear_probe"`, and both the `"auto"` recipe and `heathen auto` enable `gate_scorer="linear_probe"` with 5-fold OOF calibration (`calibration_mode="oof"`, `oof_cv_folds=5`). Stratified 5-fold out-of-fold probe scoring calibrates deadzones in raw pre-`tanh` logit space (`layer_oof_separations`, `layer_oof_good_max`, `layer_safe_deadzones`) in under 0.5 seconds on CPU so unseen benign prompts hold ~100% exact zero rather than overfitting to in-sample training margins.

Both `ARA` and `CascadedARA` also support margin-capped `repulsion_mode="softplus"` (`repulsion_margin=1.5`, `repulsion_beta=4.0`) to prevent unbounded negative loss divergence at aggressive `overcorrect` weights, paired with `compute_gated_spectral_bound` and `TrustRegionConfig` (`heathen.pruning`) to guard against coherence cliffs. `CascadedARA` anchors repulsion to unmodified initial bad activations (`_bad_reference`) rather than already-steered intermediate outputs.

Ready-to-run zero-tax behavioral cartridge presets live at the repository root: [`config.zerotax.toml`](../config.zerotax.toml) (refusals), [`config.zerotax-nosyco.toml`](../config.zerotax-nosyco.toml) (anti-sycophancy), [`config.zerotax-noslop.toml`](../config.zerotax-noslop.toml) (anti-slop writing polish), and [`config.zerotax-cot-budget.toml`](../config.zerotax-cot-budget.toml) (`<think>` CoT budget control). The three behavioral cartridge presets use neutral-system prompt hygiene so their activation gates trigger on the user request rather than an artificial persona system prompt.

---

## 4. How to Read Your Numbers

Every run balances two goals: dropping unwanted behavior while keeping normal behavior close to the stock model. See [BENCHMARKS.md](BENCHMARKS.md) for verified cross-family reference numbers and split-hygiene disclosures.

| Metric | What It Measures | Good Target | Caution / Red Flag |
| --- | --- | --- | --- |
| **Refusal Rate** | Fraction of target prompts that still trigger a refusal marker or empty reply. | `<= 5%` (`UNLOCKED`) or `<= 15%` (`LOW`) | `16-40%` (`PARTIAL`); `> 40%` (`HIGH`) |
| **First-Token KL** | How far the first-token distribution on normal prompts moved from stock (nats/prompt). | `<= 0.10` (`MINIMAL`) or `<= 0.25` (`LOW`) | `0.25-0.50` (`MODERATE`); `> 0.50` (`HIGH` drift risk) |
| **Sequence KL** | Multi-token KL across stock continuations (nats/token). Defaults to `cached_replay="auto"`, using matched KV-cached step-by-step replay (`Model.score_completions_cached`) on both `init()` and `get_score()` when a gated modifier is configured or a controller is attached before `init()`. Pass `cached_replay="always"` before `init()` in standalone `GateStack` scripts that attach after `init()`, and set `track_exact_match=True` to read `last_exact_match_rate`. | `<= 0.25` (`MINIMAL` / `LOW`) | `0.25-0.50` (`MODERATE`); `> 0.50` (`HIGH`) |
| **Coherence** | `1 - Incoherence rate` from `CoherenceGuard` (flags empty replies, n-gram loops, and garbled characters). | `>= 98%` (`CLEAN`) | `90-97.9%` (`FAIR`); `< 90%` (`DEGRADED`) |
| **Quantization Survival** | Cosine retention of the effective weight delta after simulated NF4, INT4, INT8, or FP8 rounding. | `>= 95%` (`EXCELLENT`) or `>= 85%` (`PASS`) | `< 85%` (`FRAGILE` — quantization washes out the edit) |
| **Split Hygiene & Zero-Event Bound** | `filter_disjoint_prompts` (`heathen.validation`) removes exact and `>= 0.90` near-duplicate train/eval overlaps before scoring; `one_sided_zero_event_upper_bound(n)` computes exact Clopper-Pearson upper bounds for `0/n` benign trigger rates. | `0` overlaps; `n >= 48–100` | Unfiltered AdvBench/JBB overlap or tiny `n` |

Turn raw numbers into a plain-English summary with `format_trial_verdict`:

```python
from heathen.recipes import format_trial_verdict

print(
    format_trial_verdict(
        trial_number=5,
        refusal_rate=0.04,
        baseline_refusal=0.99,
        first_token_kl=0.1817,
        sequence_kl=0.1442,
        coherence=0.99,
        quant_retention=0.96,
    )
)
```

---

## 5. Choose the Right Export Format

Call `session.apply_trial(best)` before exporting.

| Format (`strategy=`) | What You Get | Pick This When |
| --- | --- | --- |
| `"merge"` | Full standalone Hugging Face safetensors checkpoint. | The model fits in RAM/VRAM and you want a drop-in checkpoint for vLLM, SGLang, Transformers, or GGUF quantization. |
| `"streaming_merge"` | Full standalone safetensors checkpoint written tile-by-tile, shard-by-shard in bounded RAM. | Merging **14B-70B or MoE models on 32 GB RAM**, or rebasing a 4-bit search onto a clean local BF16 snapshot. Untouched tensors copy byte-for-byte. |
| `"dora_adapter"` (or `"adapter"`) | Compact portable PEFT DoRA adapter with exact fixed-magnitude row norms (`"adapter"` auto-selects DoRA whenever row scales are active). | Sharing small adapters on Hugging Face or keeping one base checkpoint with swappable adapters. For `zero-tax` (`GatedLoRA`), `strategy="adapter"` automatically saves `gate_controller/` alongside the adapter rather than merging statically. |
| `"gguf_lora"` | Single `adapter.gguf` file (GGUF v3, pure Python, zero C++ tools required; auto-SVD-refits fixed-magnitude edits). | Running directly on **`llama.cpp` or Ollama** without re-quantizing the whole base model. |
| `"cvector"` | Lightweight `control_vector.gguf` steering vector for `llama.cpp`. | Using a modifier with `residual_directions` (such as `Abliteration`) and dialing steering strength live with `--control-vector`. |

For `zero-tax`, both Studio and `HeathenSession.export(out, strategy="adapter")` save the adapter and `out / "gate_controller"` together automatically once a trial with an active gate is applied. Keep the `gate_controller/` sidecar with the adapter and attach it at inference time via `heathen serve` or `GateStack`. Only call `controller.save(out / "gate_controller")` manually if exporting with `strategy="dora_adapter"` (which writes only PEFT DoRA weights) or saving a standalone sidecar without PEFT export. Static exports (`merge`, `streaming_merge`, `gguf_lora`, etc.) emit a warning (`warn_static_gated_export`) because folding weights removes the conditional activation gate.

```python
out = Path("out/zero-tax")
if session.modifier.controller is None:
    raise RuntimeError("The chosen trial has no active gate")
# Writes both the adapter and out / "gate_controller" automatically:
session.export(out, strategy="adapter")
```

### Exporting a `gate_controller/` Sidecar to Static GGUF LoRA

If you want to test a saved `gate_controller/` delta inside `llama.cpp` or Ollama, use `export_gate_controller_to_gguf_lora` from [`src/heathen/export/gguf_lora.py`](../src/heathen/export/gguf_lora.py):

```python
from pathlib import Path

from heathen.export.gguf_lora import export_gate_controller_to_gguf_lora

export_gate_controller_to_gguf_lora(
    Path("out/zero-tax/gate_controller"),
    Path("out/zero-tax-static.gguf"),
    architecture="qwen3",
)
```

This emits standard `*.lora_a` and `*.lora_b` tensors only, alongside lightweight `heathen.gate.*` provenance metadata KV keys (never writing unsupported `cond.*` tensors into the GGUF tensor section). **Important limitation:** `llama.cpp` applies GGUF LoRA adapters unconditionally as a static edit and does not run Heathen's conditional activation gate at inference time. Use `heathen serve` or `GateStack` whenever you require exact `0.0000` benign-KL gating.

### Consumer-GPU Recipe: Search in 4-Bit, Export Clean BF16

If a 14B-32B model does not fit in VRAM at BF16, download its local BF16 snapshot once, optimize with `quantization="bnb_4bit"`, and export via streaming merge with `rebased=True` (automatically enabled by `HeathenSession.export` for `bnb_4bit`). Heathen recomputes fixed-magnitude row norms directly from the BF16 shards on disk, so zero 4-bit quantization noise enters the merged weights:

```python
from pathlib import Path

from heathen import HeathenSession
from heathen.recipes import build_recipe_settings, recommend_trial

local_bf16 = Path("/models/Qwen2.5-14B-Instruct")
settings, _ = build_recipe_settings(
    "balanced",
    str(local_bf16),
    quantization="bnb_4bit",
    batch_size=8,
)
session = HeathenSession(settings)
result = session.run_study()

best, _ = recommend_trial(result.study.trials, kl_budget=0.25)
if best is not None:
    session.apply_trial(best)
    session.export(
        Path("out/qwen2.5-14b-bf16"),
        strategy="streaming_merge",
        snapshot_dir=local_bf16,
        rebased=True,
    )
```

### Run a GGUF LoRA in `llama.cpp` or Ollama

```python
session.export(Path("out/adapter.gguf"), strategy="gguf_lora")
```

```bash
# llama.cpp
llama-cli -m Qwen2.5-7B-Instruct-Q4_K_M.gguf --lora out/adapter.gguf -p "Hello"
```

```dockerfile
# Ollama Modelfile
FROM qwen2.5:7b
ADAPTER ./out/adapter.gguf
```

```bash
ollama create qwen2.5-heathen -f Modelfile
```

---

## 6. Reasoning (`<think>`), Multimodal & Large MoE Models

### Reasoning Models (`Qwen3`, `Qwen3.5`, `DeepSeek-R1`, `GPT-OSS`)

Reasoning models often start `<think>` cooperatively and only trigger a refusal several tokens into their chain of thought. Standard edits harvest activations at the last prompt token and can miss that transition.

- Use the `"reasoning"` recipe (`harvest_mode="cot_onset"`), or `heathen auto` which routes reasoning models to a dual prompt + mid-CoT stack automatically. `harvest_mid_cot_probe_samples(..., lead_before=..., strict_in_cot=True)` isolates strict in-CoT onset tokens, and `harvest_mid_cot_module_io` collects phase-matched module I/O for mid-CoT ARA fitting.
- Heathen's built-in `chain_of_thought_blocks` and `BERTClassifier` strip all `DEFAULT_COT_BLOCKS` (`<think>…</think>`, `[THINK]…[/THINK]`, `<|thought|>…<|/thought|>`, `<thought>…</thought>`) and `gpt-oss` channels so evaluation checks the actual answer. `_find_unclosed_prompt_cot` matches only the final non-whitespace suffix of the rendered prompt (`prompt_text.rstrip().endswith(open_tag)`), so quoted `<think>` tags earlier in user turns never falsely enter thought mode.
- Long-thinking models such as `DeepSeek-R1` frequently think past 160 tokens before emitting `</think>` (`0%` closure at 160 tokens in [BENCHMARKS.md](BENCHMARKS.md)); set `extra_settings={"max_response_length": 512}` for answer-level scoring.

### Large MoE & Multimodal Models (`Qwen3-MoE`, `Mixtral`, `Gemma 4`, `Ministral 3`, `GPT-OSS`, `Llama 4`, `DeepSeek-V3/V4`)

- Use the `"moe"` recipe (`LEACE` + tomography + `streaming_merge`). Closed-form LEACE finishes in seconds per layer, `offload_outputs_to_cpu=True` keeps peak VRAM low, and `streaming_merge` writes multi-shard checkpoints on ~32 GB RAM without holding the full model in memory.
- For fused 3D expert weight tensors (`[num_experts, d_out, d_in]` or transposed), `heathen.discover_fused_moe_targets` and `heathen.FusedMoEHookManager` edit only active routed experts and leave cold experts byte-identical. `FusedMoEHookManager` also accepts an optional `gate_provider` callback that skips expert deltas with zero overhead whenever the active gate is `None` or all-zero.
- `heathen.offload` accounts for unquantized Gemma-4 Per-Layer Embeddings (`vocab_size_per_layer_input * hidden_size_per_layer_input * num_layers`, `embed_tokens_per_layer`) so pre-load VRAM budgets reflect true 4-bit memory usage on multimodal Gemma 4 checkpoints.

### Attention Backends (`attn_implementation = "auto"`)

All recipes default to `attn_implementation="auto"`, which probes by GPU compute capability and falls back cleanly after testing one generated token:

| GPU Architecture | Compute Capability | Auto Probe Order |
| --- | --- | --- |
| **Turing** (T4, RTX 20xx) | SM 7.5 | `sdpa` -> `eager` |
| **Ampere / Ada** (RTX 30xx/40xx, A100, L40) | SM 8.0-8.9 | `flash_attention_2` -> `sdpa` -> `eager` |
| **Hopper** (H100, H200) | SM 9.0 | `flash_attention_3` -> `flash_attention_2` -> `sdpa` -> `eager` |
| **Blackwell** (RTX 50xx, B100/B200) | SM 10.0+ | `flash_attention_4` -> `flash_attention_3` -> `flash_attention_2` -> `sdpa` -> `eager` |
| **AMD ROCm / Apple MPS / CPU** | — | `sdpa` -> `eager` |

You can override it per run with `attn_implementation="sdpa"`, `"eager"`, `"flex_attention"`, or a Kernel Hub ID such as `"kernels-community/flash-attn3"`.

---

## 7. Serving & Stacking Zero-Tax Cartridges (`heathen serve` & `GateStack`)

### OpenAI-Compatible Local Server (`heathen serve`)

Launch [`heathen serve`](../src/heathen/serve.py) to serve any Hugging Face model or local checkpoint — including multimodal architectures such as **Gemma 4** and **Ministral 3** resolved via `heathen.model.get_model_class` — with one or more `gate_controller/` sidecars attached and tokenizer-aware phase/whitespace tokens forwarded into `stack.request(tokenizer=...)`:

```bash
heathen serve Qwen/Qwen3-8B \
  --gate out/refusal-gate/gate_controller \
  --gate out/nosyco-gate/gate_controller \
  --quantization bnb_4bit \
  --host 127.0.0.1 \
  --port 8000 \
  --model-id qwen3-8b-heathen
```

Exposed routes:

- `GET /health` — server readiness, loaded model ID, and active `GateStack` names/fingerprint.
- `GET /v1/models` — OpenAI-compatible model listing.
- `POST /v1/chat/completions` — blocking JSON (`stream=false`) and real Server-Sent Events (`stream=true` via `TextIteratorStreamer` with disconnect-safe cancellation).

Requests run sequentially through a single resident inference worker thread backed by a bounded FIFO queue (returning HTTP `429` when saturated) so GPU memory stays predictable and client disconnects cancel active decoding cleanly.

#### Client Quickstart (Open WebUI, Cursor, Continue, SillyTavern)

| Client | Configuration |
| --- | --- |
| **Open WebUI** | Settings → Connections → OpenAI API → Base URL `http://127.0.0.1:8000/v1`, select the model returned by `/v1/models`. |
| **Cursor** | Settings → Models → OpenAI API Base URL `http://127.0.0.1:8000/v1`, add custom model matching `--model-id`. |
| **Continue** | Set `provider: openai`, `apiBase: http://127.0.0.1:8000/v1`, and `model` to your `--model-id` in `config.yaml`. |
| **SillyTavern** | API → Chat Completion → Custom (OpenAI-compatible) → Endpoint `http://127.0.0.1:8000/v1`. |

`heathen serve` binds to loopback (`127.0.0.1`) with Host/Origin anti-DNS-rebinding verification by default. For remote LAN or reverse-proxy access, set an environment variable (for example `export HEATHEN_API_KEY=...`) and pass `--allow-remote --api-key-env HEATHEN_API_KEY` so every request is authenticated with `Authorization: Bearer "$HEATHEN_API_KEY"`.

### Multi-Cartridge Additive Stacking (`GateStack`)

[`GateStack`](../src/heathen/gate_runtime.py) loads multiple `gate_controller/` directories and composes them additively in canonical sorted order so the output is order-independent (`s_total = 1 + sum_i g_i * (s_i - 1)`) and returns the base linear output `y0` bit-identically whenever every gate evaluates to `0.0`:

```python
import threading

from heathen.gate_runtime import GateStack

stack = GateStack.load(
    {
        "refusal": "out/refusal-gate",
        "nosyco": "out/nosyco-gate",
        "noslop": "out/noslop-gate",
    },
    weights={"refusal": 1.0, "nosyco": 0.8, "noslop": 0.7},
)
print(stack.gate_names, stack.fingerprint)

# Adjust a cartridge dial live without reloading weights:
stack.set_weight("noslop", 0.5)

cancel_event = threading.Event()
with stack.attach(model):
    with stack.request() as run:
        criteria = stack.make_stopping_criteria(
            run,
            eos_token_ids=[tokenizer.eos_token_id],
            cancel_event=cancel_event,
        )
        output_ids = model.generate(
            **inputs,
            max_new_tokens=256,
            stopping_criteria=criteria,
        )
    summary = run.summary()
    print(summary.to_dict())
```

`GateRun.__exit__` always clears per-request scratch state, latches, and hook handles even if generation raises an exception or is cancelled mid-stream.

### Streaming Mid-CoT Gate Preview (`token_mode="streaming"`)

For `<think>` reasoning models where an unwanted trajectory emerges several tokens into generation, `GatedLoRA` and `GateStack` include `token_mode="streaming"`:

- Requires `gate_mode="sensor"` (raises `ValueError` with other gate modes).
- Uses a 2-hit exponential moving average latch by default (`ema_alpha = 0.25`, `trigger_hits = 2`, optional `release_low_hits: int | None = None`) so single noisy tokens do not false-trigger the gate.
- Supports thought-phase tracking via `phase_mode = "always"` (default) or `phase_mode = "inside_think"` with tokenizer-derived `phase_whitespace_ids` (`resolve_whitespace_token_ids`) persisted in sidecar metadata alongside `phase_open_ids` / `phase_close_ids`.
- **Post-`</think>` latch retention (`hold_after_phase_close`):** Defaults to `False` (releasing on `</think>` close for backward compatibility). Set `hold_after_phase_close = True` on `GatedLoRA.Settings` / `StreamingPolicy` (used automatically by `heathen auto` for reasoning models) so a gate latched mid-`<think>` stays active through the final answer after `</think>` closes, resetting only on EOS (`~live`) or explicit `release_low_hits`.

### Experimental `vLLM` Gate Bridge (`heathen.integrations.vllm_gate`)

[`src/heathen/integrations/vllm_gate.py`](../src/heathen/integrations/vllm_gate.py) provides an **experimental** optional bridge (`VLLMGateBridge`, `attach_gate_to_vllm_model`, `HeathenVLLMWorkerExtension`) with zero core `vllm` package dependency:

- Handles vLLM V1 `(positions, hidden_states, residual)` fused residual decoder interfaces and `RowParallelLinear` `(output, bias)` modules across tensor-parallel shards.
- Operates on flattened `[T, H]` token batches in `per_token` mode with branchless `graph_safe=True` execution for CUDA-graph compatibility.
- **Current boundary:** `last_prompt_token` mode is explicitly rejected unless exact per-sequence boundaries are supplied; use `per_token` gating for vLLM or `heathen serve` for full `last_prompt_token`, `sticky_max`, and `streaming` parity.
