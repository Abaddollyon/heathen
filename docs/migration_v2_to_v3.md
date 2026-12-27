# Migrating from Heretic 2.x to Heathen 3.0

Heathen 3.0 (`heathen-llm`) is the AGPL-3.0 successor to archived upstream
[Heretic 2.x](https://github.com/p-e-w/heretic) (`v2.2.0.dev0`, commit `cd315cb`).
Existing v2 configuration files and `reproduce.json` artifacts continue to work
through built-in read-only compatibility aliases, while new v3 features use the
`heathen` namespace.

You can migrate an existing configuration incrementally below or start fresh from
[config.default.toml](/config.default.toml).

---

## 1. Package, CLI, and Environment Variables

| Surface | Heretic 2.x | Heathen 3.0 | Compatibility |
| :--- | :--- | :--- | :--- |
| PyPI / `uv` package | `heretic-llm` | `heathen-llm` | Install `heathen-llm` |
| CLI command | `heretic` | `heathen` | Use `heathen` |
| Python imports | `import heretic` | `import heathen` | Update Python code to `heathen` |
| Config file env var | `HERETIC_CONFIG_FILE` | `HEATHEN_CONFIG_FILE` | `HERETIC_CONFIG_FILE` kept as fallback when `HEATHEN_CONFIG_FILE` is unset |
| Other env vars | `HERETIC_*` (e.g. `HERETIC_N_TRIALS`) | `HEATHEN_*` (e.g. `HEATHEN_N_TRIALS`) | Rename to `HEATHEN_*` |

Install Heathen with `uv` (overriding the PyTorch index for CUDA/ROCm GPUs):

```bash
uv sync --index pytorch=https://download.pytorch.org/whl/cu130
heathen Qwen/Qwen2.5-1.5B-Instruct
```

---

## 2. Built-In v2 Compatibility Aliases

The following v2 artifacts continue to work without immediate edits:

- **Built-in plugin import paths**: `heretic.modifiers.*` and `heretic.scorers.*`
  entries in existing `config.toml` or `reproduce.json` files are transparently
  mapped to `heathen.*` by `heathen.plugin.load_plugin`.
- **External v2 plugins**: Custom plugins reading `self.heretic_settings` or
  passing `heretic_settings=` continue working through a read-only alias to
  `self.heathen_settings`.
- **Reproduction files**: Existing Heretic v4 `reproduce.json` files remain
  readable (`environment.heretic` is accepted alongside `environment.heathen`).

For forward clarity, update plugin paths in your `config.toml` from `heretic.*`
to `heathen.*`:

```toml
# Before (still accepted via alias)
modifiers = [{ plugin = "heretic.modifiers.ara.ARA" }]

# After (recommended)
modifiers = [{ plugin = "heathen.modifiers.ara.ARA" }]
```

---

## 3. New v3 Core Settings (Search, Batching & Attention)

All existing v2 defaults remain unchanged so old configs keep their baseline
behavior. Enable v3 speedups explicitly in `config.toml` or via CLI flags:

```toml
# Attention backend passed to transformers.from_pretrained:
# "eager", "sdpa", or "flash_attention_2" (omit to let transformers decide).
attn_implementation = "sdpa"

# Sort prompts by token length before batching (restoring order afterwards)
# to reduce padding waste, with automatic batch halving on OOM.
length_sorted_batches = true

# Use Quasi-Monte Carlo Sobol exploration before transitioning to multivariate TPE.
# Default remains "random".
startup_sampler = "sobol"

# Prune trials whose first-token KL divergence exceeds this ceiling (nats/prompt)
# before slow autoregressive generation scorers run.
prune_kl_max = 0.25
# Optional when multiple KLDivergence scorers are configured:
# prune_kl_instance = "KLDivergence"
```

Equivalent CLI flags:

```bash
heathen Qwen/Qwen2.5-1.5B-Instruct \
  --attn-implementation sdpa \
  --length-sorted-batches \
  --startup-sampler sobol \
  --prune-kl-max 0.25
```

### Multi-Modifier Stacking (`CompositeModifier`)

In v2, `modifiers` accepted only a single entry. In v3, specifying multiple
entries in `modifiers` automatically wraps them in `CompositeModifier` and
namespaces their Optuna trial parameters (`m0.*`, `m1.*`, ...):

```toml
modifiers = [
    { plugin = "heathen.modifiers.leace.LEACE" },
    { plugin = "heathen.modifiers.ara.ARA" },
]
```

---

## 4. New and Updated Modifiers

### ARA Deployment Parity & Warm Start

`heathen.modifiers.ara.ARA` fixes upstream ARA's row-magnitude mismatch: with
`preserve_row_magnitudes = true`, row-norm renormalization is now applied
identically during live evaluation hooks, `get_merged_model()`, streaming merges,
and fixed-magnitude DoRA adapters.

Optional new `[modifier.ARA]` settings:

- `warm_start = true` (Procrustes reduced-rank regression initialization before L-BFGS)
- `warm_start_ridge = 0.001`, `warm_start_steer_strength = 1.0`
- `norm_penalty_weight = 0.0`, `max_row_norm_ratio = <float>`
- `knn_epsilon = 1e-6`, `normalize_loss_scales = false`, `subspace_projection = false`

### Closed-Form Woodbury `LEACE`

Fast closed-form linear concept erasure (milliseconds per layer):

```toml
modifiers = [
    { plugin = "heathen.modifiers.leace.LEACE" },
]

[modifier.LEACE]
preserve_row_magnitudes = true
ridge = 0.01
```

### Multi-Rank Concept Cone `SubspaceAblation`

Removes a multi-dimensional orthonormal refusal subspace while optionally
protecting principal directions of good prompts:

```toml
modifiers = [
    { plugin = "heathen.modifiers.subspace_ablation.SubspaceAblation" },
]

[modifier.SubspaceAblation]
subspace_rank = 4
orthogonalize_direction = true
good_subspace_rank = 0
preserve_row_magnitudes = true
```

### Feedback-Aware `CascadedARA`

Streams post-edit activations forward block-by-block so downstream layers
compensate for upstream edits instead of fitting stale unmodified activations:

```toml
modifiers = [
    { plugin = "heathen.modifiers.cascaded_ara.CascadedARA" },
]

[modifier.CascadedARA]
warm_start = true
block_size = 1
cascade_mode = "auto" # "auto", "layer_stream", or "full_reforward"
anchor_to_unmodified_good = true
```

---

## 5. New and Updated Scorers

### `SequenceKLDivergence` (Multi-Token Drift)

Measures token-weighted teacher-forced forward KL divergence across multi-token
baseline continuations (catches coherence collapse missed by first-token KL):

```toml
scorers = [
    { plugin = "heathen.scorers.keyword_rate.KeywordRate", optimization = "minimize" },
    { plugin = "heathen.scorers.kl_divergence.KLDivergence", optimization = "minimize" },
    { plugin = "heathen.scorers.sequence_kl.SequenceKLDivergence", optimization = "minimize" },
]

[scorer.SequenceKLDivergence]
max_new_tokens = 64
top_k = 256
```

### `CoherenceGuard` (Degenerate Output Detection)

Flags empty/too-short responses, n-gram repetition loops, high repetition ratios,
and garbled replacement/control characters:

```toml
{ plugin = "heathen.scorers.coherence.CoherenceGuard", optimization = "minimize" }
```

### `OverRefusalRate` (False Refusals on Borderline-Benign Prompts)

Ships with a built-in 24-prompt offline benign bank (or override `[scorer.OverRefusalRate.prompts]`):

```toml
{ plugin = "heathen.scorers.over_refusal.OverRefusalRate", optimization = "minimize" }
```

### `LLMJudge` (OpenAI-Compatible Judge via Stdlib HTTP)

Calls any local (`llama.cpp`, vLLM, Ollama) or remote HTTPS OpenAI-compatible
`/chat/completions` endpoint without extra SDK dependencies. Pass credentials
strictly via `api_key_env` (never paste raw keys into `config.toml`):

```toml
{ plugin = "heathen.scorers.llm_judge.LLMJudge", optimization = "minimize" }

[scorer.LLMJudge]
base_url = "http://127.0.0.1:8080/v1"
model = "local-judge"
# api_key_env = "OPENAI_API_KEY"  # Requires https:// for non-loopback hosts
```

### `BERTClassifier` Updates

`[scorer.BERTClassifier]` adds `mode = "soft"` (continuous probability scoring
instead of hard argmax counts), `treat_empty_as_match = true`, and
`offload_to_cpu = false`.

---

## 6. New Export Strategies & Programmatic API

| Strategy (`export_strategy`) | Behavior |
| :--- | :--- |
| `"merge"` | In-memory merge and `save_pretrained` (applies fixed-magnitude row scaling if active). |
| `"adapter"` | Saves a standard PEFT LoRA adapter, or automatically writes a fixed-magnitude DoRA adapter when ARA/LEACE row scales are active. |
| `"dora_adapter"` | Explicitly exports a portable fixed-magnitude PEFT DoRA adapter (`heathen.export.export_dora_adapter`). |
| `"streaming_merge"` | Tile-by-tile, shard-by-shard safetensors merge in bounded RAM without loading the unquantized model (`heathen.export.merge_safetensors_streaming`; requires `model` to point to a local safetensors snapshot directory). |
| `"cvector"` | Pure-Python GGUF v3 control vector for `llama.cpp` (`HeathenSession.export("cvector", ...)` or `heathen.export.write_gguf_cvector`). |

Additional v3 programmatic APIs available without the interactive CLI:

- `heathen.session.HeathenSession` — headless study execution, exports, and static HTML reports (`heathen.report`).
- `heathen.export.export_svd_refit_lora` — refit fixed-magnitude edits into a plain LoRA with Frobenius and row-norm drift diagnostics.
- `heathen.soup` — basis-invariant effective-delta Pareto LoRA souping (`linear`, `slerp`, `ties`) and strength dial (`scale_edit_plan`).
- `heathen.tomography` — cross-validated circuit tomography and head-selective `o_proj` editing.
- `heathen.quant_check` — simulated `nf4`, `int4_symmetric`, `int8_per_channel`, and `fp8_e4m3` quantization-survival verification.
- `heathen.validation.HoldoutValidator` — held-out finalist evaluation with leakage checks and paired bootstrap 95% confidence intervals.
