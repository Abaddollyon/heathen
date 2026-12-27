# Contributing to Heathen

Thanks for helping improve Heathen (`heathen-llm`). This guide covers local setup, required checks, the pull request workflow, plugin conventions, and AGPL-3.0 licensing rules.

## Development Setup

Heathen uses [`uv`](https://docs.astral.sh/uv/) for dependency management and packaging. By default, `pyproject.toml` points the explicit `pytorch` index at CPU wheels so CI stays fast and reproducible.

### CPU / CI Environment

```bash
uv sync --all-extras --dev
```

### GPU / Accelerator Overrides

Override the `pytorch` index URL when syncing on a GPU workstation:

- **NVIDIA CUDA (e.g. CUDA 13.0 or 12.8 / 12.4)**:
  ```bash
  uv sync --all-extras --dev --index pytorch=https://download.pytorch.org/whl/cu130
  ```
- **AMD ROCm (Linux)**:
  ```bash
  uv sync --all-extras --dev --index pytorch=https://download.pytorch.org/whl/rocm6.3
  ```
- **Apple Silicon (MPS / macOS)**:
  ```bash
  uv sync --all-extras --dev --index pytorch=https://pypi.org/simple
  ```

Verify the CLI entrypoint works:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run heathen --help
```

## Required Checks Before Opening a Pull Request

Run all five checks locally and ensure they pass cleanly:

```bash
# 1. Formatting
uv run ruff format --check .

# 2. Linting and import sorting
uv run ruff check --extend-select I .

# 3. Static type checking (warnings treated as errors)
uv run ty check --error-on-warning .

# 4. Unit and integration test suite
PYTHONDONTWRITEBYTECODE=1 uv run python -B -m unittest discover -s tests -p 'test_*.py'

# 5. Lockfile consistency with pyproject.toml
uv lock --check
```

To auto-format code before re-checking:

```bash
uv run ruff format .
```

### Reproducibility Tests

If your changes modify core model loading, chat templating, residual extraction, modifier math, or scoring determinism, also run the end-to-end reproducibility harness documented in [tests/README.md](tests/README.md):

```bash
uv run tests/run_tests.py
```

`tests/run_tests.py` downloads tiny models from Hugging Face and compares SHA-256 weight hashes, so it is kept out of offline PR CI checks and run locally or via manual `workflow_dispatch`.

## Pull Request Workflow

### 1. Branching and Fork Flow

1. Fork [`Abaddollyon/heathen`](https://github.com/Abaddollyon/heathen) and clone your fork locally.
2. Create a topic branch from an up-to-date `main` branch using a descriptive prefix (`fix/`, `feat/`, `docs/`, `chore/`):
   ```bash
   git fetch upstream
   git checkout -b fix/row-norm-fp64 upstream/main
   ```
3. Rebase onto or merge `upstream/main` cleanly before opening or updating your PR so diffs remain easy to review.
4. Target `main` when opening the pull request and fill out [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md).

### 2. Scoped, Atomic PRs and Commit Messages

- Keep each pull request focused on one logical change (avoid mixing refactors, formatting churn, and feature work in the same PR).
- Accompany behavior changes and bug fixes with unit tests covering both normal paths and edge/failure cases.
- Use clear, imperative commit subjects (e.g. `Fix row-norm fallback under bfloat16`, `Add Gemma 4 MoE discovery test`) and explain *why* in the commit body when non-obvious.
- Keep commit messages and PR descriptions clean: do not add AI attribution, "Generated with" footers, or automated `Co-Authored-By:` noise.
- Ensure you have reviewed and can explain every line of code you submit.

### 3. Automated CI and `pr-hygiene` Checks

Every pull request runs two GitHub Actions workflows automatically:

- **CI (`.github/workflows/ci.yml`)** across Python `3.10`, `3.11`, `3.12`, and `3.13`:
  - `uv sync --frozen --all-extras --dev`
  - `ruff format --check .` and `ruff check --extend-select I .`
  - `ty check --error-on-warning .`
  - `heathen --help` CLI smoke check
  - Full offline `unittest` suite (`tests/test_*.py`)
  - `uv build` plus an isolated wheel-install check verifying zero-dependency lazy `import heathen`, `__version__`, and the installed `heathen --help` entrypoint
- **PR Hygiene (`.github/workflows/pr-hygiene.yml`)**:
  - Verifies `uv.lock` matches `pyproject.toml` (`uv lock --check`)
  - Verifies every newly added `.py` file under `src/` or `tests/` starts with `# SPDX-License-Identifier: AGPL-3.0-or-later`
  - Fails if any added or modified file contains private local filesystem paths, committed credentials, private keys, or obvious placeholder secrets

Do not commit secrets, API tokens, model weights, Optuna checkpoints, or machine-specific paths.

### 4. AGPL-3.0 SPDX Header Rules

| File Category | Required Top Lines |
| :--- | :--- |
| **New Python files** (`src/`, `tests/`) | `# SPDX-License-Identifier: AGPL-3.0-or-later` followed by `# Copyright (C) 2026  Heathen contributors` |
| **Modified upstream Heretic files** | Keep `# SPDX-License-Identifier: AGPL-3.0-or-later` and `# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors`; add `# Modifications Copyright (C) 2026  Heathen contributors` when making substantive edits |

See [Licensing and Attribution](#licensing-and-attribution) below for `NOTICE` requirements.

### 5. Architecture and Model-Support PR Checklist

When adding or fixing support for a model family:

- Verify residual-writer discovery (`heathen.arch.discover_architecture`) and loader selection (`heathen.model.get_model_class`) on a `meta` or tiny CPU config without downloading full weights.
- Add an offline tiny-config unit test in `tests/test_attention_and_models.py` or `tests/test_arch.py` covering discovery, LoRA injection, and finite forward-pass output changes.
- Keep `ArchReport.untargeted_candidates` accurate and explicitly document any PEFT constraints (such as non-`nn.Linear` projections or fused 3D MoE expert parameters).
- Never enable `trust_remote_code=True` silently; preserve interactive opt-in semantics.

### 6. Hardware and Benchmark Disclosure Rules

Be explicit in your PR description about what was actually executed:

- **Offline CPU / tiny-config fixture runs** vs. **live GPU runs**: state clearly when verification was limited to CPU unit tests or synthetic tiny configs. Never imply GPU execution or model-quality validation if it was not run.
- **Live GPU, attention-backend, or benchmark claims**: include GPU model and VRAM, driver plus CUDA/ROCm/MPS version, PyTorch and Transformers versions, exact model ID (and pinned revision), dtype and quantization (`none` / `bnb_4bit`), `attn_implementation`, modifier/scorer configuration, random seed, and whether held-out validation (`HoldoutValidator`) or `lm-eval` (`BenchmarkScore`) was measured.

## Authoring Modifier and Scorer Plugins

Plugins live under `src/heathen/modifiers/` or `src/heathen/scorers/`, or externally as `path/to/plugin.py:ClassName` or `module.submodule.ClassName`.

Follow the contract enforced by `heathen.plugin.Plugin`:

1. **Subclass the right base class**:
   - Modifiers subclass `heathen.modifier.Modifier[Parameters]` and implement `suggest_parameters`, `modify_model`, and `reset_model`, where `Parameters` satisfies `heathen.modifier.Serializable` (`to_dict`, `to_presentation_dict`, `from_dict`).
   - Scorers subclass `heathen.scorer.Scorer` and implement `get_score(ctx) -> Score` (and optionally `get_baseline_score(ctx)`).
2. **Do not define `__init__`**: `Plugin.validate_contract()` rejects custom constructors. Put one-time setup (loading prompts, computing baselines, capturing activations) in `init(self, ctx: Context) -> None`.
3. **Declare settings via Pydantic**: Annotate `settings: Settings` where `Settings` is a non-optional `pydantic.BaseModel` subclass. Users configure the plugin under `[modifier.<ClassName>]` or `[scorer.<ClassName>]` (with per-instance overrides under `[modifier.<ClassName>_<instance_name>]` / `[scorer.<ClassName>_<instance_name>]`).
4. **Declare `reproducible` honestly**: `Plugin.reproducible` defaults to `False`. Override it to `True` only when the plugin is bit-for-bit deterministic without depending on external APIs, ambient environment variables, wall-clock time, or unseeded randomness.
5. **Set `cost_tier` on scorers**:
   - `0`: fast forward-pass only (e.g. `KLDivergence`) — runs before pruning gates.
   - `1`: autoregressive generation / token scoring (e.g. `KeywordRate`, `SequenceKLDivergence`, `CoherenceGuard`, `OverRefusalRate`).
   - `2`: heavy secondary models, benchmarks, or external HTTP judges (e.g. `BERTClassifier`, `BenchmarkScore`, `LLMJudge`).
6. **Never serialize secrets**: Any credential must be passed via an environment variable name (like `api_key_env` in `LLMJudge`), resolved only at runtime, and excluded from `Settings` dumps and error logs. See [SECURITY.md](SECURITY.md).

## Licensing and Attribution

Heathen is licensed under **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)**.

- **New Python files** (source and tests) must begin with:
  ```python
  # SPDX-License-Identifier: AGPL-3.0-or-later
  # Copyright (C) 2026  Heathen contributors
  ```
- **Modified upstream files** must retain the original copyright notice:
  ```python
  # SPDX-License-Identifier: AGPL-3.0-or-later
  # Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
  # Modifications Copyright (C) 2026  Heathen contributors
  ```
- **Keep [NOTICE](NOTICE) intact**: Per AGPL-3.0 Section 5(a), do not remove upstream Heretic attribution or the modification log in `NOTICE`. Update `NOTICE` when landing major architectural additions.
