# Test Guide

This directory contains two categories of tests:

1. **Unit and integration tests (`tests/test_*.py`)**: fast, offline tests covering Heathen's configuration, plugins, math, architecture discovery, exporters, scorers, modifiers, circuit surgery, and end-to-end Sprint 1–3 pipelines. These run on every PR in CI.
2. **Reproducibility tests (`tests/run_tests.py`)**: end-to-end checkpoint tests that download tiny Hugging Face models and verify SHA-256 weight hashes. These run locally or via manual CI `workflow_dispatch`.

---

## 1. Unit and Integration Tests

All unit and integration tests use Python's built-in `unittest` framework and run completely offline without downloading external models.

### Running the full suite

From the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run python -B -m unittest discover -s tests -p 'test_*.py'
```

Run a single test module verbosely:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run python -B -m unittest discover -s tests -p 'test_config_presets.py' -v
```

### Suite organization

- **Core & configuration**:
  - `test_config.py` — `Settings` precedence, `HEATHEN_CONFIG_FILE` / `HERETIC_CONFIG_FILE` fallback, CLI/env validation, and `model_validate_init_only`.
  - `test_config_presets.py` — TOML parsing, `Settings` loading, and plugin contract/settings validation for every `config.*.toml` preset, plus GitHub workflow/template hygiene checks.
  - `test_plugin.py` — `load_plugin`, legacy `heretic.*` alias mapping, `validate_contract`, and namespace merging.
  - `test_chat_template.py` — chat-template system-role detection and fixed-date rendering.
  - `test_residual_streams.py` — flattened multi-stream residual collapsing.
- **Sprint 1 (Deployment parity, exports, search & scorers)**:
  - `test_ara_correctness.py`, `test_ara_lowrank_equivalence.py` — algebraic low-rank row-norm scaling, FP64 fallback, live/export parity, and MoE guards.
  - `test_export_shard_merge.py`, `test_export_dora.py`, `test_export_cvector.py` — streaming safetensors merge + asset filtering, DoRA/SVD-refit exports, and GGUF v3 control vectors.
  - `test_batching.py`, `test_pruning.py` — length-sorted batching, OOM halving retry, Sobol-TPE sampler, resume seeds, and staged KL pruning.
  - `test_keyword_rate.py`, `test_kl_divergence.py`, `test_sequence_kl.py`, `test_coherence.py`, `test_bert_classifier.py` — scorer correctness and edge cases.
  - `test_sprint1_integration.py` — composed Sprint 1 end-to-end checks.
- **Sprint 2 (Architectures, closed-form modifiers, evaluation & session API)**:
  - `test_arch.py` — dynamic residual-writer discovery and fused 3D MoE expert surgery.
  - `test_leace.py`, `test_subspace_ablation.py`, `test_warm_start.py` — Woodbury LEACE, concept-cone subspace ablation, and Procrustes warm start.
  - `test_llm_judge.py`, `test_over_refusal.py`, `test_validation.py` — stdlib HTTP judge security/parsing, offline over-refusal scoring, and holdout bootstrap CIs.
  - `test_composite.py`, `test_session.py`, `test_progress.py`, `test_report.py` — `CompositeModifier`, headless `HeathenSession`, progress tracking, and static HTML report generation.
  - `test_sprint2_integration.py` — composed Sprint 2 end-to-end checks.
- **Sprint 3 (Circuit surgery, mid-CoT harvesting & reliability gates)**:
  - `test_tomography.py` — cross-validated linear probes, intrinsic rank, SVG heatmaps, and head-selective `o_proj` editing.
  - `test_cascaded_ara.py` — block-wise streaming feedback ARA and non-streamable fallback guards.
  - `test_harvest.py` — multi-turn prompts, mid-CoT refusal onset detection, and arbitrary-index activation harvesting.
  - `test_nullspace.py`, `test_soup.py`, `test_quant_check.py` — AlphaSteer null-space projection, effective-delta LoRA souping/scaling, and low-bit quantization survival gates.
  - `test_sprint3_integration.py` — composed Sprint 3 end-to-end checks.

---

## 2. Reproducibility Tests

Whenever changes touch `src/heathen/model.py`, `src/heathen/main.py`, `src/heathen/modifier.py`, `src/heathen/evaluator.py` *(operations, modifier, evaluation, batch size, etc.)*, or `src/heathen/config.py`, `src/heathen/plugin.py`, `src/heathen/utils.py`, `src/heathen/scorer.py` *(settings, plugin interface, response prefix, chat template, etc.)*, or **anything** that can affect a model's *reproducibility*, run the reproducibility suite to confirm whether outputs remain bit-for-bit identical unless an intentional behavior change occurred.

When an intentional bug fix or algorithm change alters model outputs (for example, changing `response_prefix` logic in `src/heathen/main.py` or ARA row-magnitude parity), update the expected hashes in the corresponding test model's `SHA256SUMS.LABEL` file.

### How to run

```bash
uv run tests/run_tests.py
```

### How to add a new reproducibility test

You may add a new test case with a tiny model when implementing new plugins *(e.g. a new modifier or scorer)* or testing non-default settings *(e.g. `row_normalization` in `src/heathen/modifiers/abliteration.py`, `lora_rank` in `src/heathen/modifiers/ara.py`, etc.)*.

1. Choose a tiny model from the [tiny-random](https://huggingface.co/tiny-random) org (for example, [tiny-random/minicpm5](https://huggingface.co/tiny-random/minicpm5)).

2. Clone that model repository using Git and generate an initial `SHA256SUMS.LABEL` file using `sha256sum`:

> [!IMPORTANT]
> Delete unnecessary non-weight files such as `README.md` and `.gitattributes` before generating the hash file.

* **On Linux**:

```bash
sha256sum -b * > ../SHA256SUMS.LABEL
```

* **On Windows (PowerShell 7+)**:

```powershell
sha256sum * | Out-File -Encoding utf8NoBOM ../SHA256SUMS.LABEL
```

Where `LABEL` identifies the system type, such as:

- `SHA256SUMS.linux`
- `SHA256SUMS.windows`
- `SHA256SUMS.ci`

> [!TIP]
> On Windows, `sha256sum` is included with Git for Windows (`Get-Command sha256sum`). PowerShell 7.x is required for `-Encoding utf8NoBOM`.

3. Run the suite:

```bash
uv run tests/run_tests.py
```

The initial run should **FAIL** against the unmodified `SHA256SUMS.LABEL` hashes because Heathen modifies the model. Without Step 2, the test directory is skipped because `run_tests.py` requires at least one `SHA256SUMS.*` file.

4. Regenerate the expected hashes from the modified output folder `TEST_MODEL_DIR/model`:

```bash
cd TEST_MODEL_DIR/model
sha256sum -b * > ../SHA256SUMS.LABEL  # or use the PowerShell 7+ command on Windows
```

5. Re-run `uv run tests/run_tests.py` and confirm it passes locally.

6. Since PyTorch does not guarantee identical floating-point bit patterns across hardware or OS builds, multiple valid hash files can be kept side by side (for example, `SHA256SUMS.linux`, `SHA256SUMS.windows`, `SHA256SUMS.ci`, `SHA256SUMS.ci2`). You can trigger the manual `reproducibility` workflow in GitHub Actions (`workflow_dispatch`) to verify CI hashes without blocking offline PR checks.
