# Contributing to Heathen

Thanks for helping improve Heathen (`heathen-llm`). This guide covers local setup, required checks, plugin conventions, and AGPL-3.0 licensing rules.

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

Run all four checks locally and ensure they pass cleanly:

```bash
# 1. Formatting
uv run ruff format --check .

# 2. Linting and import sorting
uv run ruff check --extend-select I .

# 3. Static type checking (warnings treated as errors)
uv run ty check --error-on-warning .

# 4. Unit and integration test suite
PYTHONDONTWRITEBYTECODE=1 uv run python -B -m unittest discover -s tests -p 'test_*.py'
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

## Pull Request Guidelines

- Keep PRs focused and accompanied by unit tests covering both normal paths and failure/edge cases.
- Do not commit secrets, tokens, model weights, checkpoints, or machine-specific paths.
- Ensure you have reviewed and can explain every line of code you submit.
