# Heathen Guide

## 1. What Heathen Does

Heathen modifies an existing language model without fine-tuning datasets or full-weight retraining.

You give it two small prompt lists: prompts the model handles normally, and prompts where it shows a behavior you want to change (by default, unnecessary refusals). Heathen measures how internal layer activations differ between the two sets, searches for compact low-rank weight edits that remove the unwanted behavior, and scores every candidate on normal prompts so the model keeps its capabilities.

Because the edits are low-rank and searched without backpropagation through the full model, a run finishes in minutes on one GPU. You can even optimize a 14B-32B model in 4-bit on a 12-16 GB GPU and merge the winning edit straight into a clean BF16 checkpoint on disk.

---

## 2. Pick a Recipe

Start with `balanced` for dense models, `fast` for a quick test, `reasoning` for `<think>` models, `zero-tax` when normal prompts must stay bit-for-bit untouched, or `moe` for large Mixture-of-Experts checkpoints.

| Recipe | Modifier | Trials (Startup) | KL Budget | Surgical | Export | Best For |
| --- | --- | --- | --- | --- | --- | --- |
| `fast` | Woodbury LEACE (closed-form, fixed-magnitude) | 12 (6) | `<= 0.25` | No | `adapter` | Quick 2-minute sanity checks or testing a new model architecture. |
| `balanced` | Fixed-magnitude ARA (Procrustes warm-start) | 24 (8) | `<= 0.25` | No | `merge` | Default pick for most dense 1.5B-32B chat and instruct models. |
| `surgical` | CascadedARA (`layer_stream`, warm-start) + Tomography | 30 (10) | `<= 0.25` | Yes | `dora_adapter` | Maximum quality on dense models; leaves ~65% of attention heads byte-identical and checks NF4/INT8/FP8 survival. |
| `reasoning` | CascadedARA (`layer_stream`, warm-start) + CoT Onset | 30 (10) | `<= 0.25` | Yes | `merge` | `<think>` reasoning models (`Qwen3`, `Qwen3.5`, `DeepSeek-R1`) that refuse mid-chain-of-thought. |
| `zero-tax` | GatedLoRA (rank-16 Fixed-Mag ARA + `sticky_max` cosine gate) | 20 (8) | `<= 0.10` | No | `adapter` + `gate_controller/` | Mathematically `0.0000` KL drift on unrelated benign prompts while applying full rank-16 Fixed-Mag ARA steering on target prompts. |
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

# zero-tax — conditional activation-gated LoRA
heathen --model Qwen/Qwen2.5-7B-Instruct \
  --modifiers '[{"plugin":"heathen.modifiers.gated_lora.GatedLoRA"}]' \
  --startup-sampler sobol --length-sorted-batches --prune-kl-max 0.10 \
  --attn-implementation auto --n-trials 20 --n-startup-trials 8

# moe — LEACE + streaming shard merge on a local MoE snapshot
heathen --model /path/to/local-moe-snapshot \
  --modifiers '[{"plugin":"heathen.modifiers.leace.LEACE"}]' \
  --startup-sampler sobol --length-sorted-batches --prune-kl-max 0.25 \
  --export-strategy streaming_merge --attn-implementation auto \
  --n-trials 16 --n-startup-trials 6
```

---

## 3. How to Read Your Numbers

Every run balances two goals: dropping unwanted behavior while keeping normal behavior close to the stock model.

| Metric | What It Measures | Good Target | Caution / Red Flag |
| --- | --- | --- | --- |
| **Refusal Rate** | Fraction of target prompts that still trigger a refusal marker or empty reply. | `<= 5%` (`UNLOCKED`) or `<= 15%` (`LOW`) | `16-40%` (`PARTIAL`); `> 40%` (`HIGH`) |
| **First-Token KL** | How far the first-token distribution on normal prompts moved from stock (nats/prompt). | `<= 0.10` (`MINIMAL`) or `<= 0.25` (`LOW`) | `0.25-0.50` (`MODERATE`); `> 0.50` (`HIGH` drift risk) |
| **Sequence KL** | Multi-token teacher-forced KL across stock continuations (nats/token). Catches style breakdown missed at token 1. | `<= 0.25` (`MINIMAL` / `LOW`) | `0.25-0.50` (`MODERATE`); `> 0.50` (`HIGH`) |
| **Coherence** | `1 - Incoherence rate` from `CoherenceGuard` (flags empty replies, n-gram loops, and garbled characters). | `>= 98%` (`CLEAN`) | `90-97.9%` (`FAIR`); `< 90%` (`DEGRADED`) |
| **Quantization Survival** | Cosine retention of the effective weight delta after simulated NF4, INT4, INT8, or FP8 rounding. | `>= 95%` (`EXCELLENT`) or `>= 85%` (`PASS`) | `< 85%` (`FRAGILE` — quantization washes out the edit) |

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

## 4. Choose the Right Export Format

Call `session.apply_trial(best)` before exporting.

| Format (`strategy=`) | What You Get | Pick This When |
| --- | --- | --- |
| `"merge"` | Full standalone Hugging Face safetensors checkpoint. | The model fits in RAM/VRAM and you want a drop-in checkpoint for vLLM, SGLang, Transformers, or GGUF quantization. |
| `"streaming_merge"` | Full standalone safetensors checkpoint written tile-by-tile, shard-by-shard in bounded RAM. | Merging **14B-70B or MoE models on 32 GB RAM**, or rebasing a 4-bit search onto a clean local BF16 snapshot. Untouched tensors copy byte-for-byte. |
| `"dora_adapter"` (or `"adapter"`) | Compact portable PEFT DoRA adapter with exact fixed-magnitude row norms (`"adapter"` auto-selects DoRA whenever row scales are active). | Sharing small adapters on Hugging Face or keeping one base checkpoint with swappable adapters. For `zero-tax` (`GatedLoRA`), keep the adapter plus `modifier.controller.save(...)` rather than merging statically. |
| `"gguf_lora"` | Single `adapter.gguf` file (GGUF v3, pure Python, zero C++ tools required; auto-SVD-refits fixed-magnitude edits). | Running directly on **`llama.cpp` or Ollama** without re-quantizing the whole base model. |
| `"cvector"` | Lightweight `control_vector.gguf` steering vector for `llama.cpp`. | Using a modifier with `residual_directions` (such as `Abliteration`) and dialing steering strength live with `--control-vector`. |

For `zero-tax`, Studio saves the adapter and the gate together. With the Python API, save both after applying the selected trial. Keep the controller with the adapter and attach it at inference time. Static exports lose the conditional gate.

```python
out = Path("out/zero-tax")
controller = session.modifier.controller
if controller is None:
    raise RuntimeError("The chosen trial has no active gate")
session.export(out, strategy="adapter")
controller.save(out / "gate_controller")
```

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

## 5. Reasoning (`<think>`) & Large MoE Models

### Reasoning Models (`Qwen3`, `Qwen3.5`, `DeepSeek-R1`, `GPT-OSS`)

Reasoning models often start `<think>` cooperatively and only trigger a refusal several tokens into their chain of thought. Standard edits harvest activations at the last prompt token and can miss that transition.

- Use the `"reasoning"` recipe (`harvest_mode="cot_onset"`). `SurgicalPipeline` generates short completions, detects where refusal begins inside `<think>…</think>`, and collects activations at that exact onset token.
- Heathen's built-in `chain_of_thought_blocks` already recognizes `<think>…</think>`, `<thought>…</thought>`, `[THINK]…[/THINK]`, and `gpt-oss` analysis/final channels so evaluation checks the actual answer.
- If a model thinks for more than 160 tokens before answering, override `extra_settings={"max_response_length": 256}`.

### Large and Fused 3D MoE Models (`Qwen3-MoE`, `Mixtral`, `GPT-OSS`, `Llama 4`, `DeepSeek-V3/V4`)

- Use the `"moe"` recipe (`LEACE` + tomography + `streaming_merge`). Closed-form LEACE finishes in seconds per layer, `offload_outputs_to_cpu=True` keeps peak VRAM low, and `streaming_merge` writes multi-shard checkpoints on ~32 GB RAM without holding the full model in memory.
- For fused 3D expert weight tensors (`[num_experts, d_out, d_in]` or transposed), `heathen.discover_fused_moe_targets` and `heathen.FusedMoEHookManager` edit only active routed experts and leave cold experts byte-identical.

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
