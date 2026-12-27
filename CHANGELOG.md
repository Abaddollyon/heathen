# Changelog

All notable changes to Heathen (`heathen-llm`) are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Heathen is derived from archived upstream [p-e-w/heretic](https://github.com/p-e-w/heretic)
(`v2.2.0.dev0`, commit [`cd315cb`](https://github.com/p-e-w/heretic/commit/cd315cb),
preserved verbatim on branch `archived-upstream`). See [NOTICE](NOTICE) for full
AGPL-3.0 Section 5(a) modification attribution.

## [3.0.0.dev0] - Unreleased

### Breaking Changes

- **Package, CLI, and environment prefix rename**: Distribution renamed from `heretic-llm` to `heathen-llm`, import package from `heretic` to `heathen`, CLI entrypoint from `heretic` to `heathen`, and environment variable prefix from `HERETIC_*` to `HEATHEN_*`. See [docs/migration_v2_to_v3.md](docs/migration_v2_to_v3.md).
- **Exact ARA row-magnitude deployment parity**: `ARA` with `preserve_row_magnitudes = true` now applies row-scale renormalization identically during live evaluation, `get_merged_model()`, streaming merges, and fixed-magnitude DoRA exports instead of diverging between live evaluation and exported weights.
- **Strict remote credential transport in `LLMJudge`**: Sending `Authorization` headers over plaintext `http://` to non-loopback hosts is rejected; remote endpoints using `api_key_env` must use `https://`. HTTP redirects on judge POST requests are refused.

### Added

#### Sprint 1 — Deployment Parity, Streaming Exports, Fast Search & Scorers
- **Algebraic low-rank row-norm preservation** (`heathen.modifiers.ara_math`): Exact low-rank row-norm calculation with FP64 cancellation fallback, live forward row-scale hooks, and deployment/export parity across ARA, in-memory merge, streaming merge, and DoRA adapters.
- **Streaming safetensors merger** (`heathen.export.merge_safetensors_streaming`): Merges `EditPlan` targets into unquantized checkpoints tile-by-tile and shard-by-shard in bounded RAM with atomic staging and private/secret asset exclusion.
- **Fixed-magnitude PEFT DoRA & SVD-refit LoRA exporters** (`heathen.export.export_dora_adapter`, `heathen.export.export_svd_refit_lora`): Portable PEFT adapter exports preserving row-magnitude scaling, plus diagnostic Frobenius and row-norm drift reporting for plain LoRA refits.
- **Pure-Python GGUF v3 Control Vectors** (`heathen.export.write_gguf_cvector`, `heathen.export.read_gguf_cvector`): Zero-C++-dependency `llama.cpp`-compatible control vector writer and reader.
- **Multi-token `SequenceKLDivergence` scorer** (`heathen.scorers.sequence_kl.SequenceKLDivergence`): Teacher-forced FP32/FP64 forward KL over greedy baseline continuations with top-k + tail probability caching.
- **`CoherenceGuard` scorer** (`heathen.scorers.coherence.CoherenceGuard`): Detects empty/too-short responses, n-gram repetition loops, excessive repetition ratios, and replacement/control-character corruption.
- **Soft-probability `BERTClassifier` options**: Added `mode = "soft"`, `treat_empty_as_match`, and `offload_to_cpu` settings.
- **Faster optimization & batching**:
  - Staged multi-objective KL pruning gate (`--prune-kl-max`, `--prune-kl-instance`, `heathen.pruning`).
  - Quasi-Monte Carlo Sobol startup transitioning to multivariate TPE (`--startup-sampler sobol`, `HybridQmcTpeSampler`).
  - Deterministic resume seed derivation (`derive_resume_seed`) to prevent replaying startup trials on checkpoint resume.
  - Stable length-sorted prompt batching with automatic OOM halving retry (`--length-sorted-batches`, `heathen.batching`).
  - Optional attention backend selection (`attn_implementation`: `"eager"`, `"sdpa"`, `"flash_attention_2"`).

#### Sprint 2 — Dynamic Architecture Discovery, Closed-Form Modifiers & Evaluation
- **Dynamic residual-writer discovery & fused 3D MoE surgery** (`heathen.arch.discover_architecture`): Discovers residual-stream writers across dense, multimodal, hybrid, and fused 3D MoE checkpoints (`Qwen3MoE`, transposed `GPT-OSS`) using PEFT `target_parameters`.
- **Closed-form Woodbury `LEACE` modifier** (`heathen.modifiers.leace.LEACE`): Exact linear concept erasure using Woodbury/Cholesky solves in milliseconds per layer.
- **Concept Cone `SubspaceAblation` modifier** (`heathen.modifiers.subspace_ablation.SubspaceAblation`): Multi-rank orthonormal refusal subspace removal with optional good-subspace protection (`good_subspace_rank`).
- **Procrustes warm start & ARA regularization** (`heathen.modifiers.warm_start.compute_procrustes_warm_start`): Closed-form reduced-rank regression initialization (`warm_start`, `warm_start_ridge`, `warm_start_steer_strength`) plus `norm_penalty_weight`, `max_row_norm_ratio`, `knn_epsilon`, `normalize_loss_scales`, and `subspace_projection` in `ARA`.
- **Honest evaluation suite**:
  - Stdlib-only OpenAI-compatible `LLMJudge` scorer (`heathen.scorers.llm_judge.LLMJudge`) with runtime-only `api_key_env`, HTTPS remote enforcement, redirect rejection, and error redaction.
  - Offline `OverRefusalRate` scorer (`heathen.scorers.over_refusal.OverRefusalRate`) with a built-in 24-prompt borderline-benign bank and false-positive exemptions.
  - `HoldoutValidator` (`heathen.validation`) with prompt-leakage checking and deterministic paired bootstrap 95% confidence intervals.
- **Programmatic API, stacking, reporting & benchmarks**:
  - Headless `HeathenSession` Python API (`heathen.session`) with zero `questionary` dependency.
  - Multi-stage `CompositeModifier` stacking (`heathen.composite`) with namespaced Optuna parameters.
  - Thread-safe progress reporting (`heathen.progress`), zero-dependency dark-mode HTML reports (`heathen.report`), and local GPU benchmark harness (`benchmarks/bench_suite.py`).

#### Sprint 3 — Circuit Surgery, Mid-CoT Harvesting & Reliability Gates
- **Circuit tomography & head-selective editing** (`heathen.tomography`): Cross-validated linear-probe AUC, Fisher separability, RBF MMD, unbiased intrinsic refusal rank, dark-mode SVG heatmaps, and head-selective `o_proj` column editing keeping unselected heads byte-identical.
- **Cascaded feedback-aware ARA** (`heathen.modifiers.cascaded_ara.CascadedARA`): Block-wise layer-streaming ARA (`auto`, `layer_stream`, `full_reforward`) with automatic side-output and shared-cache detection, unmodified-good anchoring, and Procrustes warm start.
- **Mid-CoT trigger-point & multi-turn harvesting** (`heathen.harvest`): Multi-turn conversation prompts, exact token-level refusal onset detection inside thinking blocks (including chat-template prefilled openers), and arbitrary-index batched activation and module-I/O harvesting.
- **AlphaSteer null-space regularization** (`heathen.nullspace`): Dense-free capability subspace basis, null-space projection, and differentiable effective-delta penalty.
- **Effective-delta Pareto LoRA souping & strength dial** (`heathen.soup`): Basis-invariant linear, SLERP, and TIES merging in effective weight-delta space with closed-form fixed-magnitude factorization.
- **Quantization-survival verification gate** (`heathen.quant_check`): Pure-PyTorch simulation of `nf4`, `int4_symmetric`, `int8_per_channel`, and `fp8_e4m3` rounding to verify edit survival before export.

#### Compatibility & Governance
- **v2 compatibility aliases**: Legacy `heretic.*` plugin import paths automatically map to `heathen.*`, `HERETIC_CONFIG_FILE` works as a fallback when `HEATHEN_CONFIG_FILE` is unset, `Plugin.heretic_settings` aliases `heathen_settings`, and Heretic v4 `reproduce.json` files remain readable.
- Added `NOTICE`, `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`, `docs/migration_v2_to_v3.md`, GitHub issue/PR templates, and `tests/test_config_presets.py`.

### Fixed

- Fixed ARA row-magnitude export/evaluation mismatch across live hooks, `get_merged_model()`, streaming merge, and DoRA exports.
- Added FP64 cancellation fallback for near-singular row norms and guarded KL pruning against `NaN` / non-finite scores.
- Hardened sparse MoE 2D activation capture and added flattened multi-stream residual collapsing (`_collapse_flattened_residual_streams`).
- Fixed Optuna study checkpoint resume repeating initial startup parameter draws.
- Hardened `shard_merge` asset copying against hidden/private files, stale indexes, and escaping symlinks; hardened `LLMJudge` against redirect credential leakage and secret exposure in errors.

## [2.2.0.dev0] - Archived Upstream Baseline (`p-e-w/heretic`)

- Upstream Heretic baseline preserved verbatim on branch `archived-upstream` at commit [`cd315cb`](https://github.com/p-e-w/heretic/commit/cd315cb) (including ARA, MPOA Abliteration, plugin architecture, `BERTClassifier`, `BenchmarkScore`, `ResponseLength`, reproducibility hashing, and optional in-context shell).
