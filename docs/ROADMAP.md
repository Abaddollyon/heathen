# Heathen Public Roadmap

This roadmap tracks what has shipped in Heathen (`heathen-llm`, derived from archived upstream [p-e-w/heretic](https://github.com/p-e-w/heretic) under `AGPL-3.0-or-later`), what is scheduled next, and longer-horizon research directions.

Have a proposal, architecture request, or benchmark contribution? Open an issue or start a thread in [GitHub Discussions](https://github.com/Abaddollyon/heathen/discussions) and review [CONTRIBUTING.md](../CONTRIBUTING.md).

---

## Shipped in `v3.0.0-dev`

The `3.0.0.dev0` codebase delivers Sprints 1–3 plus dynamic architecture and attention-backend hardening, verified by the offline unit/integration test suite across Python 3.10–3.13:

### Deployment-Parity Modifiers & Streaming Exports
- **Fixed-magnitude ARA parity** (`heathen.modifiers.ara`, `heathen.modifiers.ara_math`): Exact algebraic low-rank row-norm calculation with FP64 cancellation fallback, live forward row-scale hooks, and matching weight behavior across live evaluation, in-memory `get_merged_model()`, streaming merges, and fixed-magnitude DoRA exports.
- **Portable & bounded-RAM exports** (`heathen.export`):
  - Tile-by-tile, shard-by-shard safetensors merger (`merge_safetensors_streaming`) with atomic staging and private/secret asset filtering.
  - Fixed-magnitude PEFT DoRA (`export_dora_adapter`) and diagnostic SVD-refit plain LoRA (`export_svd_refit_lora`) exporters.
  - Pure-Python GGUF v3 control vector writer/reader (`write_gguf_cvector`, `read_gguf_cvector`) for `llama.cpp`.
- **Closed-form, multi-rank & feedback-aware modifiers**:
  - Closed-form Woodbury/Cholesky `LEACE` (`heathen.modifiers.leace`).
  - Multi-rank orthonormal concept-cone `SubspaceAblation` with optional good-subspace protection (`heathen.modifiers.subspace_ablation`).
  - Procrustes reduced-rank regression warm start (`heathen.modifiers.warm_start`).
  - Feedback-aware block-streaming `CascadedARA` (`heathen.modifiers.cascaded_ara`) with automatic side-output/shared-cache detection and unmodified-good anchoring.
  - Multi-stage `CompositeModifier` stacking (`heathen.composite`) with namespaced Optuna trial parameters.

### Circuit Surgery, Mid-CoT Harvesting & Reliability Gates
- **Circuit tomography & head-selective editing** (`heathen.tomography`): Cross-validated linear-probe AUC, Fisher separability, RBF MMD, unbiased intrinsic refusal rank, dark-mode SVG heatmaps, and head-selective `o_proj` column editing that leaves unselected heads byte-identical.
- **Mid-CoT onset & multi-turn harvesting** (`heathen.harvest`): Multi-turn conversation formatting, token-level refusal onset detection inside thinking blocks (including prefilled openers), and arbitrary-index activation and module-I/O harvesting.
- **AlphaSteer null-space regularization** (`heathen.nullspace`): Dense-free capability subspace basis estimation, null-space projection, and differentiable effective-delta penalties.
- **Effective-delta Pareto LoRA souping** (`heathen.soup`): Basis-invariant linear, SLERP, and TIES merging in effective weight-delta space plus strength scaling (`scale_edit_plan`) with closed-form fixed-magnitude factorization.
- **Quantization-survival gate** (`heathen.quant_check`): Pure-PyTorch simulation of `nf4`, `int4_symmetric`, `int8_per_channel`, and `fp8_e4m3` rounding to check edit survival prior to export.

### Architecture Discovery, Attention Backends & Evaluation
- **24-architecture dynamic discovery** (`heathen.arch`, `heathen.model`): Dynamic residual-writer discovery (`discover_architecture`) and automatic loader dispatch (`get_model_class`) tested offline across 24 dense, hybrid SSM/linear-attention/conv, sparse/fused 3D MoE, and vision/audio multimodal decoder families.
- **SM-aware attention probing** (`heathen.attention`): Validation and ordered fallback across `auto`, `flash_attention_4`, `flash_attention_3`, `flash_attention_2`, `flex_attention`, `sdpa`, `eager`, `paged|*`, and Hugging Face Kernel Hub backends based on CUDA SM capability and installed distributions without eagerly importing GPU kernels.
- **Honest evaluation, fast search & programmatic API**:
  - `SequenceKLDivergence`, `CoherenceGuard`, soft-probability `BERTClassifier`, offline `OverRefusalRate`, and hardened stdlib-only `LLMJudge` (HTTPS remote credential enforcement, redirect rejection, runtime-only `api_key_env`).
  - `HoldoutValidator` (`heathen.validation`) with prompt-leakage detection and deterministic paired bootstrap 95% confidence intervals.
  - Staged KL pruning (`heathen.pruning`), Sobol-TPE startup sampling, deterministic resume seeds, length-sorted batching with OOM halving (`heathen.batching`), headless `HeathenSession` (`heathen.session`), static dark-mode HTML reports (`heathen.report`), and v2 compatibility aliases.

---

## Next Up (`v3.1` / Sprint 4)

Planned engineering priorities for the next milestone:

1. **Fused 3D MoE Live Editing Across `Model` and All Modifiers**
   - Extend live `Model` LoRA injection, activation/I/O capture, row-magnitude hooks, and all built-in modifiers (`ARA`, `CascadedARA`, `LEACE`, `SubspaceAblation`, `Abliteration`) to edit fused 3D MoE expert parameters (e.g. `Qwen3MoE`, transposed `GPT-OSS`, and similar 3D expert layouts) end-to-end with full merge/DoRA/streaming export parity.
2. **End-to-End CLI & `HeathenSession` Wiring for Sprint 3 Surgery Primitives**
   - Expose first-class `config.toml` settings, CLI flags, and `HeathenSession` pipeline hooks for circuit tomography and head-selective targeting, AlphaSteer null-space regularization, mid-CoT onset harvesting, effective-delta Pareto LoRA souping, and pre-export quantization-survival verification.
3. **Larger-Scale 14B–32B & Reasoning-Model GPU Benchmarks (`lm-eval`)**
   - Publish reproducible multi-seed benchmark suites on 14B–32B dense, MoE, and reasoning models comparing baseline vs. Heathen v3 recipes across refusal reduction, `OverRefusalRate`, `SequenceKLDivergence`, `CoherenceGuard`, held-out judge scores, and `lm-eval` capability benchmarks.
4. **Live Flash Attention 2 / 3 / 4 GPU Kernel Throughput Benchmarks**
   - Measure live wall-clock throughput, peak VRAM, and numerical parity across `eager`, `sdpa`, `flash_attention_2`, `flash_attention_3`, `flash_attention_4`, and Kernel Hub attention implementations on Ampere (SM 8.x), Hopper (SM 9.0), and Blackwell (SM 10.0) GPUs.

---

## Future / Labs Track

Exploratory directions tracked beyond `v3.1` (design and scope open for discussion):

- **Orthogonal Trait Cartridges**: Composable, mutually orthogonal low-rank behavioral adapters (e.g. refusal, sycophancy, verbosity, formatting) that can be combined or dialed independently with minimal cross-interference.
- **Curvature-Aware / Fisher-Weighted ARA**: Diagonal or low-rank empirical-Fisher curvature weighting inside ARA and closed-form solves to protect sensitive capability directions tighter than isotropic norm penalties.
- **Multimodal Vision-Projector Surgery**: Extend residual discovery and surgical editing beyond language-model decoder layers into vision/audio multimodal projectors and cross-modal bridges.
- **Optional GGUF LoRA & SAE Plugin Packages**: Complete native `ExportStrategy.GGUF_LORA` writing and explore optional sparse-autoencoder (SAE) feature-level modifier/scorer plugin packages without bloating core `heathen-llm` dependencies.
