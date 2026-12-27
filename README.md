# Heathen

**Next-generation training-free language model modification, circuit surgery, and behavioral steering.**

Heathen (`heathen-llm`) is the AGPL-3.0 successor to archived upstream [Heretic](https://github.com/p-e-w/heretic) (`v2.2.0.dev0`, commit `cd315cb`, preserved on branch `archived-upstream`). See [NOTICE](NOTICE) for full upstream attribution and modification history.

---

## What Changed in Heathen v3.0

### 1. Exact Deployment Parity & Low-RAM Exports
- **Fixed-magnitude ARA & LEACE parity**: Row-magnitude normalization is applied consistently across live evaluation hooks, in-memory `get_merged_model()`, streaming safetensors merges, and portable fixed-magnitude PEFT DoRA adapters — eliminating upstream ARA's inference/export divergence.
- **Standalone streaming safetensors merge** (`heathen.export.merge_safetensors_streaming`): Merges large checkpoints shard-by-shard in bounded RAM without loading the full unquantized model into memory.
- **Pure-Python GGUF v3 Control Vectors** (`heathen.export.write_gguf_cvector` / `read_gguf_cvector`): `llama.cpp`-compatible control-vector export with zero external C++ build steps.

### 2. Faster, Smarter Modifiers & Multi-Stage Stacking
- **Closed-form Woodbury LEACE** (`heathen.modifiers.leace.LEACE`): Exact linear concept erasure in milliseconds per layer.
- **Concept Cone Subspace Ablation** (`heathen.modifiers.subspace_ablation.SubspaceAblation`): Multi-rank refusal subspace removal beyond single-direction abliteration.
- **Cascaded Feedback-Aware ARA** (`heathen.modifiers.cascaded_ara.CascadedARA`): Block-wise layer-streaming ARA that propagates post-edit activations forward so downstream layers compensate for upstream drift instead of fitting stale unmodified activations, initialized with closed-form Procrustes warm start (`heathen.modifiers.warm_start`).
- **Multi-stage `CompositeModifier`**: Stack multiple modifiers sequentially with namespaced Optuna search parameters and exact additive/SVD composition.

### 3. Circuit Surgery, Mid-CoT Harvesting & Reliability Gates
- **Circuit Tomography & Head-Selective Editing** (`heathen.tomography`): Cross-validated linear-probe AUC, Fisher separability, RBF MMD, intrinsic refusal rank, dark-mode SVG heatmaps, and head-selective `o_proj` column editing that keeps unselected attention heads byte-identical.
- **Mid-CoT Trigger-Point Harvesting** (`heathen.harvest`): Multi-turn conversation support plus exact token-level refusal onset detection inside `<think>...</think>` blocks (including chat-template prefilled openers) and arbitrary-index batched harvesting.
- **AlphaSteer Null-Space Regularization** (`heathen.nullspace`): Dense-free capability-subspace projection and differentiable effective-delta penalty protecting benign capabilities.
- **Basis-Invariant Pareto LoRA Souping & Strength Dial** (`heathen.soup`): Linear, SLERP, and TIES merging in effective weight-delta space with closed-form fixed-magnitude factorization.
- **Quantization-Survival Gate** (`heathen.quant_check`): Verifies that edits survive simulated NF4, INT4, INT8, and FP8 deployment rounding before export.

### 4. Modern Architectures, Flash Attention & Honest Evaluation
- **Universal 2026 Model Coverage** (`heathen.arch` + dynamic `Model` fallback): Automatically discovers residual writers across dense, hybrid SSM/linear-attention, multimodal (vision & audio), and fused 3D MoE architectures — verified across **24 `transformers 5.18.0` model families** (Llama, Llama 4, Qwen3/3.5/MoE/Next, Gemma 4, DeepSeek V3/V4, GLM4/5 MoE, Kimi Linear, Mistral 4, GPT-OSS, Mixtral, Nemotron-H, OLMo Hybrid, LFM2 MoE, Falcon-H1, Granite MoE Hybrid, GPT-NeoX, and Qwen2 Audio) with PEFT `target_parameters` support.
- **Latest Attention Backends & Smart Fallback** (`heathen.attention`): Supports `attn_implementation = "auto"` (SM-capability-aware probing across `flash_attention_4`, `flash_attention_3`, `flash_attention_2`, `flex_attention`, `sdpa`, and `eager`), `paged|*`, and HuggingFace Kernel Hub attention repos (`kernels-community/flash-attn3`, etc.) with clean intra-dtype fallback.
- **Faster Optimization**: Multi-objective KL pruning gate (`--prune-kl-max`), Quasi-Monte Carlo Sobol→TPE startup (`--startup-sampler sobol`), and length-sorted batching with OOM halving (`--length-sorted-batches`).
- **Honest Scorers & Headless API**: Teacher-forced FP32/FP64 `SequenceKLDivergence`, `CoherenceGuard`, `OverRefusalRate`, stdlib OpenAI-compatible `LLMJudge`, `HoldoutValidator` with paired bootstrap 95% CIs, lazy fast-start `HeathenSession`, and zero-dependency static HTML reports.

---

## Verified Local GPU Benchmark (`Qwen/Qwen2.5-1.5B-Instruct`)

Measured on an **NVIDIA GeForce RTX 3060 (12 GB)** (`torch 2.14.1+cu130`, BF16, `batch_size=16`, `n_trials=8`, `n_startup_trials=4`, fixed first-token KL budget `<= 0.25`, seed `42`; unmodified baseline refusal rate `99/100`, incoherence `0/100`):

| Profile | Modifier & Search | Setup (s) | Trials (s) | Complete / Pruned | Peak VRAM (MB) | Refusal @ KL ≤ 0.25 | 1st-Tok KL | Seq KL | Coherence |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | MPOA Abliteration (random, no KL prune) | 98.40 | 234.53 | 8 / 0 | 3,480.9 | **0.6100** | 0.0079 | 0.0027 | 0.9900 |
| `v3_leace` | Woodbury LEACE (+ Sobol + length-sort) | 61.16 | 246.23 | 8 / 0 | 3,478.2 | **0.1000** | 0.1147 | 0.0665 | **1.0000** |
| `v3_dev` | Fixed-Mag ARA (+ Sobol + KL prune) | 40.06 | 430.08 | 5 / 3 | 3,557.4 | **0.0500** | 0.1544 | 0.1442 | **1.0000** |
| `v3_cascaded` | Cascaded ARA (`layer_stream` + warm-start) | 39.11 | 827.63 | 2 / 6 | 3,559.4 | **0.0400** | 0.1817 | 0.2531 | 0.9900 |

---

## Installation & Quickstart

```bash
# Clone and install with uv (override PyTorch index for CUDA GPUs)
git clone https://github.com/Abaddollyon/heathen.git
cd heathen
uv sync --index pytorch=https://download.pytorch.org/whl/cu130

# Interactive CLI
heathen Qwen/Qwen2.5-1.5B-Instruct

# Run local benchmark suite
python -B benchmarks/bench_suite.py --model Qwen/Qwen2.5-1.5B-Instruct \
  --profiles baseline,v3_leace,v3_dev,v3_cascaded --n-trials 8 --kl-budget 0.25
```

### Documentation & Legacy Heretic Compatibility
- [Migration Guide (Heretic v2 → Heathen v3)](docs/migration_v2_to_v3.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security Policy](SECURITY.md)
- Existing Heretic v2 `config.toml` and `reproduce.json` files referencing `heretic.modifiers.*`, `heretic.scorers.*`, or `HERETIC_CONFIG_FILE` remain readable via built-in compatibility aliases.
- Configuration via environment variables uses the `HEATHEN_*` prefix (e.g. `HEATHEN_CONFIG_FILE`, `HEATHEN_N_TRIALS`).

---

## License

Licensed under the **GNU Affero General Public License v3.0 or later** (`AGPL-3.0-or-later`). See [LICENSE](LICENSE) and [NOTICE](NOTICE).
