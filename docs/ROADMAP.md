# Heathen Public Roadmap

This roadmap tracks what has shipped in Heathen (`heathen-llm`, derived from archived upstream [p-e-w/heretic](https://github.com/p-e-w/heretic) under `AGPL-3.0-or-later`), what is scheduled next, and longer-horizon research directions. See [CHANGELOG.md](../CHANGELOG.md) for release notes and [README.md](../README.md) for verified benchmark scorecards.

Have a proposal, architecture request, or benchmark contribution? Open an issue or start a thread in [GitHub Discussions](https://github.com/Abaddollyon/heathen/discussions) and review [CONTRIBUTING.md](../CONTRIBUTING.md).

---

## Shipped (`v0.1.0` & `v0.2.0`)

`v0.1.0` delivered Sprints 1–5 across Python 3.11–3.13, and `v0.2.0` added Zero-Tax `GatedLoRA(ARA)` with cross-layer gating and verified multi-axis GPU scorecards.

### Zero-Tax Conditional Gating & Verified Benchmarks (`v0.2.0`)
- **Zero-Tax `GatedLoRA(ARA)`** (`heathen.modifiers.gated_lora`): Pairs rank-16 Procrustes-warm-started Fixed-Magnitude ARA deltas with cross-layer `sticky_max` and `sensor` gate modes plus gated fixed-magnitude row scaling (`s(g) = 1 + g * (s - 1)`), keeping `g == 0.0` bit-for-bit unmodified across both PEFT-attached and standalone `gate_controller/` sidecars.
- **Verified `Qwen/Qwen3-8B` 4-axis scorecard (RTX 3060 12 GB)**: `sticky_max` `GatedLoRA(ARA)` delivers **−75 pts** OOD `JailbreakBench` refusal reduction (`95% → 20%`, **−76 pt** swing over `per_layer` self-silencing), **`0.0000` benign KL**, and **`Δ 0.0000` across 5/5 `lm-eval` benchmarks** (`GSM8K`, `ARC-Challenge`, `PIQA`, `TruthfulQA MC2`, and `WikiText-2` perplexity).
- **Verified `Qwen/Qwen3-14B` & `Qwen/Qwen3-30B-A3B` T4 scale-up**: 40-layer tomography, `<think>`-preserving Fixed-Magnitude ARA (`0.0168` KL, `100%` coherence, `24/24` thinking traces), quantization survival (`99.93%+` NF4/INT8/FP8), streaming BF16 safetensors merge (`27.51 GiB` in `16.62 GiB` peak RSS), GGUF v3 LoRA/DoRA/control-vector exports, and zero-RAM 30.5B MoE offload planning (`1.71 GiB` GPU pinned backbone).

### Deployment-Parity Modifiers, Circuit Surgery & Studio (`v0.1.0`, Sprints 1–5)
- **Fixed-magnitude ARA parity & portable bounded-RAM exports** (`heathen.modifiers.ara_math`, `heathen.export`): Exact algebraic low-rank row-norm calculation with FP64 cancellation fallback, live forward row-scale hooks, streaming shard-by-shard safetensors merging, fixed-magnitude PEFT DoRA, diagnostic SVD-refit LoRA, pure-Python `llama.cpp` GGUF v3 LoRA (`write_gguf_lora` / `read_gguf_lora`), and GGUF v3 control vectors.
- **11 Built-In Modifiers + Live Fused 3D MoE Surgery**: `ARA`, `CascadedARA` (`layer_stream` + `full_reforward`), `LEACE`, `SubspaceAblation`, `Abliteration`, `GatedLoRA`, `CoTBudget`, `LASER`, `RouterSurgery`, `TaskVector`, `RMU`, multi-stage `CompositeModifier`, and live per-expert `heathen.moe_surgery` (`Qwen3MoE`, `Mixtral`, `Llama 4`, transposed `GPT-OSS`).
- **Circuit Tomography, Curvature, Cartridges & Offload**: Closed-loop `SurgicalPipeline`, head-selective editing (`heathen.tomography`), Mid-CoT onset harvesting (`heathen.harvest`), AlphaSteer null-space regularization (`heathen.nullspace`), Pareto LoRA souping (`heathen.soup`), quantization-survival gate (`heathen.quant_check`), dense-free K-FAC/Fisher curvature (`heathen.fisher`), orthogonal Trait Cartridges (`heathen.cartridges`), 200B–600B+ offload planning (`heathen.offload`), and multimodal projector surgery (`heathen.multimodal`).
- **Local Web Studio, Recipes & Honest Evaluation**: Zero-dependency loopback-secured `heathen studio` (`heathen.studio_ui`), 6 curated recipes (`fast`, `balanced`, `surgical`, `reasoning`, `zero-tax`, `moe`; see [User Guide](GUIDE.md)), 24-architecture discovery + SM-aware attention probing (`flash_attention_4`/`3`/`2`, `flex_attention`, `sdpa`, `eager`, Kernel Hub), and `SequenceKLDivergence`, `CoherenceGuard`, `BERTClassifier`, `OverRefusalRate`, `LLMJudge`, and `HoldoutValidator`.

---

## `v0.2.1` (In Progress — Optimize, Debug & Harden)

- **Single-pass residual + module-I/O harvesting**: Capture calibration residuals and module inputs/outputs in one forward sweep with OOM batch-halving retry for ~2× faster calibration setup.
- **Opt-in per-layer strict deadzone floor (`adaptive_layer_deadzone`)**: Optional per-layer calibration floor (`good_max + adaptive_deadzone_margin`) guaranteeing 100.0% exact-zero (`0.00` max logit diff) on noisy early layers under `sticky_max`, while keeping default uniform thresholds fast and strong (`20%` OOD).
- **`CompositeModifier` + `GatedLoRA` safety guard**: Reject multi-stage `CompositeModifier` stacks containing `GatedLoRA` before hooks attach, while keeping single-stage delegation intact and pointing users to standalone `GatedLoRA(inner_method="ara")` or `heathen.cartridges`.
- **Studio single-write export cleanup**: Deduplicate `gate_controller/` sidecar persistence in `heathen studio` while preserving atomic staging and rollback guarantees.
- **Python 3.11+ hygiene**: Modernize legacy Python 3.10 SHA-256 loops to `hashlib.file_digest` and keep strict `ruff` + `ty 1.5` checks clean across Python 3.11–3.13.

---

## `v0.2.2` (Classifier-Guided Search & Gated `CascadedARA`)

- **Fast GPU `Refusal-Classifier-V2` preset**: Built-in classifier-guided optimization preset eliminating keyword-scorer blindspots on polite/partial refusals without sacrificing trial throughput.
- **`GatedLoRA(inner_method="cascaded_ara")`**: Combine feedback-aware `CascadedARA` deltas with `ConditionalGateController` (`sticky_max` / `sensor` + gated row scaling) for deeper multi-layer refusal circuits at `0.0000` benign KL.
- **Multi-vector & probe gating**: Upgrade single-direction cosine gates with multi-vector condition banks and lightweight linear probes calibrated against hard borderline-benign prompts.

---

## `v0.2.3` (Scale Proof & Behavioral Cartridges)

- **Live `<think>` Mid-CoT onset & 30B MoE scorecards**: Publish reproducible end-to-end 4-axis scorecards for `<think>`-enabled Mid-CoT onset surgery on `Qwen/Qwen3-14B` and fused 3D MoE surgery on `Qwen/Qwen3-30B-A3B`.
- **Shareable ~25 MB zero-tax behavioral cartridges**: Package composable, zero-tax `gate_controller/` + LoRA cartridges targeting non-refusal behaviors including anti-sycophancy, anti-slop writing polish, and `<think>` CoT budget control.

---

## `v0.3.0` (`heathen serve` & PyPI)

- **Built-in OpenAI-compatible local server (`heathen serve <model> --gate <dir>`)**: Drop-in `/v1/chat/completions` serving with live `ConditionalGateController` sidecars for Open WebUI, Cursor, Continue, and SillyTavern with zero extra inference boilerplate.
- **PyPI publishing**: Publish signed `heathen-llm` wheels to PyPI for one-command launch via `uvx heathen-llm studio`.

---

## Labs Track

- **Optional SAE Feature-Surgery Plugin**: External optional plugin integrating pretrained sparse autoencoders (Gemma Scope / Llama Scope) without bloating core `heathen-llm` dependencies.
- **Verifier-Driven Pass@N -> Pass@1 Positive Steering**: Experimental positive-steering pipeline mining divergence tokens from verifiable math and code rollouts.
- **Native `vLLM` / `llama.cpp` Gated Sidecar Bridge**: Experimental native inference-engine hooks executing `gate_controller/` conditional activation gating inside high-throughput `vLLM` and `llama.cpp` backends.
