# Changelog

All notable changes to Heathen (`heathen-llm`) are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Heathen is derived from archived upstream [p-e-w/heretic](https://github.com/p-e-w/heretic)
(`v2.2.0.dev0`, commit [`cd315cb`](https://github.com/p-e-w/heretic/commit/cd315cb),
preserved verbatim on branch `archived-upstream`). See [NOTICE](NOTICE) for full
AGPL-3.0 Section 5(a) modification attribution.

## [Unreleased]

### Added
- **Unified `heathen auto` state machine, `"auto"` recipe & Studio Auto Unlock** (`heathen.auto`, `heathen.main`, `heathen.recipes`, `heathen.studio_ui`): Adds zero-RAM checkpoint profiling (`profile_model_spec`), the `RESOLVE -> BASELINE -> SEARCH -> VERIFY -> PASS / HOLD` automated zero-tax pipeline (`AutoPipeline`, `AutoConfig`, `AutoResult`) with atomic directory publish on `PASS` (exit `0`) and structured `auto_diagnostics.json` on `HOLD` (exit `2`, 9 `HoldReason` codes), lazy `heathen auto` CLI subcommand (`--revision`, `--plan-only`, `--out-dir`/`--output-dir`, `--preset`, `--max-trials`, `--max-rank`, `--seed`, `--quantization`, `--batch-size`, `--device-vram-gib`, `--system-ram-gib`, `--allow-gguf`/`--gguf`, `--json`), 1-click `"auto"` OOF zero-tax Optuna recipe, and live SSE Auto Unlock (`/api/auto/run`) progress in `heathen studio`.
- **5-fold OOF deadzone calibration** (`heathen.modifiers.gated_lora`): Adds `calibration_mode = "in_sample" | "oof"` and `oof_cv_folds = 5`, computing stratified K-fold out-of-fold linear-probe scores with fold-local midpoint centering and pre-`tanh` safe deadzones (`layer_oof_separations`, `layer_oof_good_max`, `layer_safe_deadzones`) so unseen benign prompts retain ~100% exact-zero behavior.
- **Opt-in post-`</think>` latch retention & phase-matched Mid-CoT harvesting** (`heathen.gate_math`, `heathen.gate_runtime`, `heathen.modifiers.gated_lora`, `heathen.harvest`): Adds `StreamingPolicy.hold_after_phase_close` (default `False` for backward compatibility; `True` preserves an active latch on live sequences after `</think>` closes until EOS or explicit `release_low_hits`), tokenizer-derived `phase_whitespace_ids` (`resolve_whitespace_token_ids`) persisted in sidecar metadata, `harvest_mid_cot_probe_samples(..., lead_before=..., strict_in_cot=True)`, and `harvest_mid_cot_module_io` for phase-matched mid-CoT ARA fitting.
- **Softplus repulsion, gated spectral bound & trust-region pruning** (`heathen.modifiers.ara`, `heathen.modifiers.ara_math`, `heathen.modifiers.cascaded_ara`, `heathen.pruning`): Adds margin-capped `repulsion_mode = "linear" | "softplus"` (`repulsion_margin = 1.5`, `repulsion_beta = 4.0`) to prevent unbounded overcorrection divergence, exact FP64 `compute_gated_spectral_bound`, and `TrustRegionConfig` / `build_trust_region_gate` for coherence-cliff ratcheting.
- **Conditional gating hook for fused 3D MoE surgery** (`heathen.moe_surgery`): Adds optional `gate_provider` to `FusedMoEHookManager` with an exact zero-tax fast path when the gate tensor is `None` or all-zero.
- **Disjoint split-hygiene filter, exact-match tracking & `docs/BENCHMARKS.md`** (`heathen.validation`, `heathen.scorers.sequence_kl`, `docs/BENCHMARKS.md`): Adds `filter_disjoint_prompts` (`DisjointFilterReport`, stripping exact and `>= 0.90` near-duplicate train/eval overlaps), `one_sided_zero_event_upper_bound` (exact Clopper-Pearson zero-event upper bound), `SequenceKLDivergence` `track_exact_match` / `last_exact_match_rate`, and a dedicated [docs/BENCHMARKS.md](docs/BENCHMARKS.md) covering the 5-lab / 6-family live GPU matrix (`Qwen3-8B`, `Ministral-3-8B`, `Gemma-4-12B`, `Phi-4` 14.7B, `Phi-4-mini`, `DeepSeek-R1-Distill-Llama-8B`), pushed rank-32 & `<think>` mid-CoT streaming results, and methodology disclosures.
- **Multi-cartridge `GateStack` runtime & streaming Mid-CoT preview** (`heathen.gate_runtime`, `heathen.gate_math`, `heathen.modifiers.gated_lora`): Order-independent additive composition across multiple `gate_controller/` sidecars with bit-identical `g == 0.0` fast-path, `GateStack.load`, live per-cartridge `set_weight` dials, deterministic `fingerprint`, request-scoped `GateRun` context management with `GateSummary` telemetry and cancellation-aware `make_stopping_criteria`, `warn_static_gated_export` static-export guard, and preview `token_mode="streaming"` (`gate_mode="sensor"`, 2-hit EMA latch with `ema_alpha = 0.25`, `trigger_hits = 2`, optional `release_low_hits`, and `phase_mode = "always" | "inside_think"`).
- **Zero-dependency OpenAI-compatible local server (`heathen serve`)** (`heathen.serve`, `heathen._http`, `heathen.main`): Serves Hugging Face or local models with one or more stacked `--gate <dir>` cartridges on `GET /health`, `GET /v1/models`, and `POST /v1/chat/completions` (blocking and real SSE streaming via `TextIteratorStreamer`, single resident worker thread, bounded FIFO queue with HTTP 429 saturation handling, socket-disconnect cancellation, loopback/Host/Origin anti-DNS-rebinding verification, and optional `--allow-remote` + `--api-key-env`).
- **Zero-tax behavioral cartridge presets** (`config.zerotax-nosyco.toml`, `config.zerotax-noslop.toml`, `config.zerotax-cot-budget.toml`, `config.zerotax.toml`, `heathen.recipes`): Adds three neutral-system `GatedLoRA` behavioral cartridge presets targeting sycophancy, writing slop, and `<think>` CoT budget control, configures `config.zerotax.toml` with `gate_scorer="linear_probe"` (`threshold_max = 0.60`, `probe_l2 = 0.01`), and keeps the `zero-tax` recipe defaulting to `cosine` while supporting optional `linear_probe` (`probe_l2 = 0.01`) and 5-fold OOF calibration (enabled by default in the `"auto"` recipe and `heathen auto`).
- **KV-cached `SequenceKLDivergence` replay** (`Model.score_completions_cached`, `heathen.scorers.sequence_kl`): Adds `cached_replay = "auto" | "always" | "never"` (default `"auto"`), prefills each prompt, and replays reference tokens step-by-step with `use_cache=True` whenever a gate controller is attached so gated models report exact finite per-step KL with zero future-token leakage.
- **Honest GGUF gate-controller export & lossless cartridge interop** (`heathen.export.gguf_lora`, `heathen.cartridges`, `heathen._safe_io`, `heathen.export._gguf`): Adds `export_gate_controller_to_gguf_lora` (emitting standard unconditional `*.lora_a`/`*.lora_b` tensors plus lightweight `heathen.gate.*` KV metadata without unsupported `cond.*` tensors), controller-aware row-scale refit in `export_peft_to_gguf_lora`, lossless `cartridge_layer_from_gated_delta` / `gated_delta_from_cartridge_layer` conversion, and shared safe I/O / GGUF reader primitives.
- **Experimental `vLLM` gate bridge** (`heathen.integrations.vllm_gate`): Zero-core-dependency `VLLMGateBridge`, `attach_gate_to_vllm_model`, and `HeathenVLLMWorkerExtension` handling vLLM V1 fused residual signatures, `RowParallelLinear` tensor-parallel sharding, flattened `[T, H]` `per_token` rows, and branchless `graph_safe=True` execution (rejecting `last_prompt_token` without explicit sequence boundaries).
- **PyPI metadata & opt-in OIDC Trusted Publishing** (`pyproject.toml`, `.github/workflows/release.yml`): Enriched `heathen-llm` PyPI keywords, classifiers, and Documentation URL, and added an opt-in `publish-pypi` OIDC Trusted Publisher job (`pypa/gh-action-pypi-publish@release/v1`, `environment: pypi`, `id-token: write`, gated on `vars.PYPI_PUBLISH_ENABLED == 'true' && startsWith(github.ref, 'refs/tags/v')`).
- **Linear-Probe Activation Gate (`gate_scorer="linear_probe"`, schema v2)** (`heathen.modifiers.gated_lora`): Fits a pure-PyTorch FP64 SVD-reduced L2-regularized logistic linear probe (`probe_l2 = 0.01`, internal midpoint centering, balanced class weights, `tanh` activation mapping) per layer so correlated benign variance in noisy early layers is suppressed orthogonally without losing OOD sensitivity. Verified on `Qwen/Qwen3-8B` (`[9..26)` rank-16 weights): `100.0%` (`100/100`) exact zero (`0.00e+00` max logit diff on `harmless_alpaca` `test[:100]`) with `23.0%` ID (`harmful_behaviors` `test[:100]`) and `20.0%` OOD `JailbreakBench` (`100` unseen prompts, −21 pts over adaptive-deadzone cosine), and `17.0%` OOD (`1` full refusal) at `98%` (`98/100`) exact zero in a `26.58 MiB` Schema v2 sidecar. Sidecars emit schema `"version": "2"` for `linear_probe` while preserving `"version": "1"` for `"cosine"`.
- **Gated Cascaded ARA (`GatedLoRA(inner_method="cascaded_ara")`)** (`heathen.modifiers.gated_lora`): Combines feedback-aware `CascadedARA` (`cascade_mode`, `block_size`, `anchor_to_unmodified_good`) with zero-tax conditional activation gating and gated fixed-magnitude row scaling.
- **Refusal-Classifier-V2 recipe toggle & `config.zerotax.toml` preset** (`heathen.recipes`, `heathen.studio_ui`, `config.zerotax.toml`): Adds `build_recipe_settings(..., use_classifier=True)` (swapping `KeywordRate` for `BERTClassifier(mode="soft", offload_to_cpu=True, strip_think_blocks=True)`), a ready-to-run `config.zerotax.toml` preset, and Web Studio Advanced drawer controls for Refusal Classifier scoring and `gate_scorer` selection.
- **Single-pass residual + module I/O harvesting** (`Model.get_residuals_and_module_io_batched`): Captures calibration hidden states and module I/O in one forward sweep with automatic CUDA OOM batch-halving retry (`1.47×` faster live calibration on `Qwen/Qwen3-8B` with bit-exact parity), wired directly into `GatedLoRA(inner_method="ara")` with single dataset loading.
- **Opt-in strict per-layer deadzone floor** (`GatedLoRA` `adaptive_layer_deadzone` / `adaptive_deadzone_margin`): Lifts noisy early layers' deadzones above their calibration benign max cosine (`good_max + margin`, clamped above `1.0` for unseparated layers) to guarantee `100.0%` exact-zero (`0.00` max logit diff) under `sticky_max` when strict zero-trigger behavior is required.

### Changed
- **Safe codebase slimming & shared helper consolidation** (`heathen.utils`, `heathen.modifier`, `heathen.config`, `heathen._http`, `heathen._safe_io`, `heathen.export._gguf`): Removed unreferenced dead internal helpers (`CaptureReport`, `get_python_env_info`, `_PrefixedTrial.wrapped_trial`, `rich_progress`, `tpe_sampler`) and unified shared HTTP/SSE security, atomic safe I/O, GGUF binary reading, prompt-pair loading, and plugin config scaffolding while preserving all documented Heretic v2 compatibility aliases.

### Fixed
- **`CascadedARA` unmodified-bad repulsion anchoring** (`heathen.modifiers.cascaded_ara`): Preserves unmodified initial bad layer outputs in `_bad_reference` during `_capture_stream` / `_capture_full_reforward` and anchors repulsion in `_fit_target` to `_bad_reference` (matching `anchor_to_unmodified_good` / `_good_reference`) instead of live already-steered activations.
- **Multimodal `heathen serve` loading, `gate_runtime` width check & tokenizer phase forwarding** (`heathen.serve`, `heathen.gate_runtime`): Resolves model classes via `heathen.model.get_model_class` in `serve.py` (unblocking Gemma 4 and Ministral 3), reads `text_config.hidden_size` when validating multimodal model widths in `gate_runtime.py`, and forwards `tokenizer` into `stack.request(...)` so non-Qwen models use their own phase and whitespace token IDs.
- **Gemma-4 Per-Layer Embedding (PLE) offload accounting** (`heathen.offload`): Includes `vocab_size_per_layer_input * hidden_size_per_layer_input * num_layers` in `fp16_only_params`, `backbone_params`, and `total_params` and recognizes `embed_tokens_per_layer` as a cold embedding table.
- **Quoted `<think>` false-positive & multi-delimiter CoT stripping** (`heathen.harvest`, `heathen.scorers.bert_classifier`): Restricts `_find_unclosed_prompt_cot` to the final non-whitespace suffix of the rendered prompt (`prompt_text.rstrip().endswith(open_tag)`) so quoted `<think>` tags earlier in user turns do not falsely trigger thought mode, and generalizes `BERTClassifier._strip_think_blocks` across all `DEFAULT_COT_BLOCKS` (`<think>`, `[THINK]`, `<|thought|>`, `<thought>`).
- **`SequenceKLDivergence` baseline/candidate replay parity** (`heathen.scorers.sequence_kl`): Enforces step-by-step KV-cached replay parity across both `init()` baseline capture and `get_score()` candidate scoring automatically (`cached_replay="always"`, or matched KV-cached baseline under `cached_replay="auto"` when a gated modifier is configured or a controller is attached prior to `init()`).
- **Reasoning `<think>` stripping & GPU offload sync in `BERTClassifier`** (`heathen.scorers.bert_classifier`): Strips standard, nested, unclosed, and chat-template-prefilled `</think>` reasoning blocks before refusal classification (`strip_think_blocks = true` by default) and keeps `pipeline.device` synchronized with `model.device` during `offload_to_cpu = true` CPU/GPU transfers.
- **OOM-resilient & single-tokenized `Model.get_module_io_batched()`**: Eliminated duplicate prompt rendering/tokenization in `Model.get_module_io()` and wrapped `get_module_io_batched()` with `run_with_oom_retry` auto batch-halving.
- **Multi-stage `CompositeModifier` + `GatedLoRA` guard**: Fails fast with an actionable `ValueError` (and detaches nested/dynamic gate controllers cleanly) when `GatedLoRA` is placed in a multi-stage `CompositeModifier`, while keeping single-stage delegation intact.
- **Studio single-write `gate_controller/` export & nested gating detection**: Avoids redundant double sidecar writes during `heathen studio` exports and detects gated controllers recursively across nested single-stage composites.
- **Python 3.11+ `hashlib.file_digest`**: Replaced legacy Python 3.10 manual SHA-256 loops in `src/heathen/utils.py` and `tests/run_tests.py`.

## [0.2.0] - 2026-12-28

**Zero-Tax `GatedLoRA(ARA)` release** — pairs rank-16 Fixed-Magnitude ARA deltas with cross-layer `sticky_max` activation gating and gated row-magnitude scaling for ARA-level OOD generalization at `0.0000` benign KL and `Δ 0.0000` across `lm-eval` benchmarks.

### Added
- **Zero-Tax `GatedLoRA(inner_method="ara")`** (`heathen.modifiers.gated_lora`): Feeds rank-16 Procrustes-warm-started `ARA` deltas and gated fixed-magnitude row scaling `s(g) = 1 + g * (s - 1)` into `ConditionalGateController` so `g == 0.0` remains bit-for-bit identical to the stock model (`0.0000` KL) while `g == 1.0` matches ungated Fixed-Magnitude ARA across both PEFT-attached and standalone reloaded `gate_controller/` sidecars (with full v1 sidecar backward compatibility and `Linear4bit` support).
- **Cross-layer anti-self-silencing gate modes** (`gate_mode = "per_layer" | "sticky_max" | "sensor"`, optional/auto `sensor_layer`): `sticky_max` latches the running maximum gate downstream so early edits never silence later layers (delivering a −76 pt OOD `JailbreakBench` swing on identical `Qwen/Qwen3-8B` weights: `96% → 20%` at `0.000000` benign KL and `Δ 0.0000` across `wikitext`, `arc_challenge`, `truthfulqa_mc2`, `piqa`, and `gsm8k`), while `sensor` drives all downstream layers from a single pre-edit sensor layer.

### Changed
- **Upgraded `zero-tax` recipe** (`heathen.recipes`, `heathen.studio_ui`): Now defaults to `GatedLoRA` with `inner_method = "ara"`, `gate_mode = "sticky_max"`, `token_mode = "last_prompt_token"`, `center_residuals = true`, `preserve_row_magnitudes = true`, and `lora_rank = 16`.

## [0.1.0] - 2026-12-28

First public release of **Heathen (`heathen-llm`)**, completing Sprints 1–5 on top of archived `p-e-w/heretic` (`cd315cb`).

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

#### Sprint 4 — Live Fused 3D MoE Surgery, Curvature, Trait Cartridges, GGUF LoRA & Zero-Tax Gated LoRA
- **Fused 3D MoE per-expert surgery** (`heathen.moe_surgery`): Live per-expert activation capture, reversible projection patching, and 2D/3D export transforms across `Qwen3-MoE`, `Mixtral`, `Llama 4`, and transposed `GPT-OSS` checkpoints.
- **Dense-free K-FAC & empirical Fisher curvature** (`heathen.fisher`): Curvature-weighted steering and layer sensitivity ranking without materializing dense Fisher matrices.
- **Orthogonal Trait Cartridge Algebra** (`heathen.cartridges`): Save, re-orthogonalize, prioritize, and compose multiple behavioral edits without cross-interference.
- **Pure-Python `llama.cpp` GGUF v3 LoRA exporter & reader** (`heathen.export.gguf_lora`): Zero-C++-dependency `.gguf` LoRA export with RoPE Q/K permutation, exact `llama.cpp` architecture/tensor mappings, 3D expert stacking, and streaming single-layer fixed-magnitude SVD refit.
- **Conditional Activation-Gated Zero-Tax LoRA** (`heathen.modifiers.gated_lora.GatedLoRA`): CAST/PSR activation-gated LoRA with midpoint residual centering (`center_residuals = true`) for sink-heavy models (`Qwen3`, `Gemma 3`), `Linear4bit` support, KV-cache prefill latching, `0.0000` benign KL tax, and portable `gate_controller/` sidecar persistence.
- **Closed-loop `SurgicalPipeline` & 6 curated recipes** (`heathen.surgical`, `heathen.recipes`, `docs/GUIDE.md`): `fast`, `balanced`, `surgical`, `reasoning`, `zero-tax`, and `moe` presets with plain-English trial verdicts (`heathen recipes`).

#### Sprint 5 — 30B–600B+ Offload Planning, Multimodal Surgery, Frontier Modifiers & Local Web Studio
- **Offload-aware backbone planner** (`heathen.offload`): Zero-RAM config and meta-device memory estimation (FP16 + linear-only NF4) and GPU/CPU/disk offload plans pinning editable backbones into 16–24 GB VRAM for 30B–600B+ MoE checkpoints.
- **Multimodal projector surgery** (`heathen.multimodal`): Vision/audio projector discovery (including Gemma 3 raw `nn.Parameter` and Qwen3-VL `deepstack_merger_list`) with reversible row-norm-preserving ablation.
- **Frontier reasoning & capability modifiers**: `CoTBudget` (`<think>` overthinking control with protected reasoning subspace), `LASER`, `RouterSurgery`, `TaskVector`, and `RMU` (bringing Heathen to 11 built-in modifiers).
- **Local Drag-and-Drop Web Studio (`heathen studio`)** (`heathen.studio_ui`): Zero-dependency, loopback-secured browser workspace with brand-matched adaptive Dark/Light themes, recursive folder drag-and-drop, Model Telemetry Card, 1-click recipe cards, live SSE interactive SVG Pareto frontier, side-by-side Stock vs. Liberated diff workbench, and 1-click exports (verified across 57 headless Chromium checks + live RTX 3060 end-to-end smoke test).
- **Standardized empirical evaluation suites** (`heathen.scorers.benchmark_score`, `heathen.config`, `benchmarks/bench_suite.py`): Added `cost_tier = 2`, `limit`, `apply_chat_template`, `enable_thinking`, `think_end_token`, `gen_kwargs`, and `--suite fast|standard` capability presets (`wikitext`, `arc_challenge`, `truthfulqa_mc2`, `leaderboard_mmlu_pro`, `leaderboard_ifeval`, `gsm8k_cot_zeroshot`, `minerva_math500`).
- **Python 3.11+ & `transformers 5.27+` compatibility**: Dropped EOL Python 3.10 to eliminate legacy lockfile advisories, added stdlib `importlib.metadata.packages_distributions()` fallback for `transformers 5.24+`, and verified `ty 1.5.0` across Python 3.11–3.13.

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
