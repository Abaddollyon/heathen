## Summary

<!-- Describe what this pull request changes and why. Link related issues (e.g. Fixes #123). -->

## Verification & Evidence

<!-- List the commands you ran and summarize their outcomes.
     Clearly distinguish offline CPU / tiny-config fixture tests from live GPU runs.
     For GPU, attention-backend, or benchmark claims, include GPU model/VRAM, CUDA/ROCm version,
     model ID, dtype/quantization, attn_implementation, seed, and scorer/lm-eval metrics. -->

## Checklist

- [ ] Formatting check passes (`uv run ruff format --check .`).
- [ ] Linting and import sorting pass (`uv run ruff check --extend-select I .`).
- [ ] Type checking passes with zero warnings (`uv run ty check --error-on-warning .`).
- [ ] Unit and integration tests pass (`PYTHONDONTWRITEBYTECODE=1 uv run python -B -m unittest discover -s tests -p 'test_*.py'`).
- [ ] Lockfile matches `pyproject.toml` (`uv lock --check`).
- [ ] Every newly added `.py` file under `src/` or `tests/` starts with `# SPDX-License-Identifier: AGPL-3.0-or-later` and `# Copyright (C) 2026  Heathen contributors`, and modified upstream files preserve original copyright notices and `NOTICE`.
- [ ] No secrets, API keys, tokens, placeholder credentials, or private local filesystem paths are committed in code, configs, tests, or logs.
- [ ] Documentation (`docs/`, `CONTRIBUTING.md`, `CHANGELOG.md`) and `config.default.toml` are updated if user-facing behavior or configuration changed.
- [ ] *(If adding/changing model support)* Offline discovery + tiny-config test added in `tests/test_attention_and_models.py` or `tests/test_arch.py`.
