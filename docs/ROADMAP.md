# Heathen Public Roadmap

This roadmap tracks what has shipped in Heathen (`heathen-llm`, derived from archived upstream [p-e-w/heretic](https://github.com/p-e-w/heretic) under `AGPL-3.0-or-later`), what is scheduled next, and longer-horizon research directions.

Have a proposal, architecture request, or benchmark contribution? Open an issue or start a thread in [GitHub Discussions](https://github.com/Abaddollyon/heathen/discussions) and review [CONTRIBUTING.md](../CONTRIBUTING.md).

---

## Shipped in `v3.0.0-dev` (Sprints 1–5 Complete & Cross-Reviewed)

The `3.0.0.dev0` codebase delivers Sprints 1–5 — independently cross-reviewed and hardened across multiple model families, verified across Python 3.11–3.13:

### Deployment-Parity Modifiers, Curvature & Exports
- **Fixed-magnitude ARA parity** (`heathen.modifiers.ara`, `heathen.modifiers.ara_math`): Exact algebraic low-rank row-norm calculation with FP64 cancellation fallback, live forward row-scale hooks, and matching weight behavior across live evaluation, in-memory `get_merged_model()`, streaming merges, and fixed-magnitude DoRA exports.
- **Portable & bounded-RAM exports** (`heathen.export`):
  - Tile-by-tile, shard-by-shard safetensors merger (`merge_safetensors_streaming`) with atomic staging and private/secret asset filtering.
  - Fixed-magnitude PEFT DoRA (`export_dora_adapter`) and diagnostic SVD-refit plain LoRA (`export_svd_refit_lora`) exporters.
  - Pure-Python `llama.cpp` / Ollama GGUF v3 LoRA adapter writer/reader (`write_gguf_lora`, `export_peft_to_gguf_lora`, `read_gguf_lora`) with RoPE Q/K permutation, 3D expert stacking, embedding transpose, and streaming single-layer fixed-magnitude SVD refit.
  - Pure-Python GGUF v3 control vector writer/reader (`write_gguf_cvector`, `read_gguf_cvector`).
- **11 Built-In Modifiers + Live Fused 3D MoE Surgery**:
  - Core & feedback-aware: `ARA`, `CascadedARA` (`layer_stream` + `full_reforward`), `LEACE` (Woodbury/Cholesky), `SubspaceAblation`, `Abliteration`, and multi-stage `CompositeModifier`.
  - Zero-tax & reasoning: `GatedLoRA` (CAST/PSR conditional activation gating with `0.0000` benign KL tax and `gate_controller` sidecar export), `CoTBudget` (`<think>` overthinking control with reasoning-subspace protection).
  - Frontier capability & unlearning: `LASER` (spectral SVD denoising), `RouterSurgery` (surgical MoE `gate` optimization), `TaskVector` (streaming SVD-filtered checkpoint arithmetic), and `RMU` (closed-form representation misdirection with null-space protection).
  - Live per-expert **Fused 3D MoE Surgery** (`heathen.moe_surgery`) supporting standard (`Qwen3MoE`, `Mixtral`, `Llama 4`) and transposed (`GPT-OSS`) fused expert parameters.

### Circuit Surgery, Fisher Curvature, Trait Cartridges & Frontier Offload
- **Closed-loop `SurgicalPipeline`** (`heathen.surgical`), **Circuit Tomography & Head-Selective Editing** (`heathen.tomography`), **Mid-CoT Onset Harvesting** (`heathen.harvest`), **AlphaSteer Null-Space** (`heathen.nullspace`), **Pareto LoRA Souping** (`heathen.soup`), and **Quantization-Survival Gate** (`heathen.quant_check`).
- **Dense-free K-FAC & Empirical Fisher Curvature** (`heathen.fisher`) and **Orthogonal Trait Cartridge Algebra** (`heathen.cartridges`) with priority Gram-Schmidt orthogonalization and closed-form fixed-magnitude composition.
- **200B–600B+ Offload-Aware Backbone Surgery** (`heathen.offload`) separating shared backbone vs. routed MoE experts and **Multimodal Vision/Audio Projector Surgery** (`heathen.multimodal`).

### Zero-Friction UX, Web Studio & Architecture Coverage
- **Drag-and-Drop Local Web Studio** (`heathen studio` / `heathen.studio_ui`): Zero-dependency, loopback-secured single-file SPA with 256-bit CSRF/Origin/CSP-nonce guards, drag-and-drop checkpoint inspection, 6 1-click recipes, live SSE Pareto frontier, side-by-side Stock vs. Modified chat diff, and 1-click export.
- **Curated Named Recipes & Plain-English Guide** (`heathen recipes`, `heathen.recipes`, [User Guide](GUIDE.md)): Six battle-tested recipes (`fast`, `balanced`, `surgical`, `reasoning`, `zero-tax`, `moe`) with plain-English trial verdicts and automatic trial recommendation.
- **24-Architecture Discovery & SM-Aware Attention Probing** (`heathen.arch`, `heathen.attention`, `heathen.model`): Tested offline across 24 dense, hybrid SSM/linear-attention, MoE, and multimodal decoder families with SM-aware fallback across `flash_attention_4`/`3`/`2`, `flex_attention`, `sdpa`, `eager`, `paged|*`, and Kernel Hub backends (`transformers 5.18`–`5.24+`).
- **Honest Evaluation**: `SequenceKLDivergence`, `CoherenceGuard`, soft-probability `BERTClassifier`, `OverRefusalRate`, hardened stdlib `LLMJudge`, and `HoldoutValidator` with paired bootstrap 95% CIs.

---

## Next Up (`v3.1` — Scale Benchmarks & Polish)

1. **Multi-Scale GPU Benchmark Arena (7B–32B+ Dense, Reasoning & MoE)**
   - Publish reproducible multi-seed GPU benchmark suites across 7B–32B dense, `<think>` reasoning (`Qwen3-14B`/`32B`), and fused MoE (`Qwen3-30B-A3B`, `Gemma 3/4`) models comparing baseline vs. Heathen recipes with `lm-eval` capability retention.
2. **Live Flash Attention 2 / 3 / 4 GPU Kernel Throughput Benchmarks**
   - Measure live wall-clock throughput, peak VRAM, and numerical parity across `eager`, `sdpa`, `flash_attention_2`, `flash_attention_3`, `flash_attention_4`, and Kernel Hub backends on Ampere (SM 8.x), Hopper (SM 9.0), and Blackwell (SM 10.0) GPUs.
3. **`ty 1.5+` Strict Typing Modernization & Transitive Lockfile Refresh**
   - Complete the `ty 1.5` rule migration (`missing-attribute` / strict union narrowing in legacy `model.py`/`main.py`) and refresh `uv.lock` transitive dependencies.

---

## Future / Labs Track

- **Optional SAE Feature-Surgery Plugin Package**: External optional plugin integrating pretrained sparse autoencoders (Gemma Scope / Llama Scope) without bloating core `heathen-llm` dependencies.
- **Verifier-Driven Pass@N -> Pass@1 Self-Distillation**: Experimental positive-steering pipeline mining divergence tokens from verifiable math/code rollouts.
- **End-to-End Micro-Grad Surgical Track**: Experimental gradient-checkpointed multi-layer LoRA refinement benchmarked separately from training-free modes.
