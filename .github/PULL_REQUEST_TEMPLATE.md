## Summary

<!-- Describe what this pull request changes and why. Link related issues (e.g. Fixes #123). -->

## Verification

<!-- List the commands you ran and summarize the results (unit tests, benchmarks, hardware if applicable). -->

## Checklist

- [ ] Unit and integration tests pass (`PYTHONDONTWRITEBYTECODE=1 uv run python -B -m unittest discover -s tests -p 'test_*.py'`).
- [ ] Formatting check passes (`uv run ruff format --check .`).
- [ ] Linting and import sorting pass (`uv run ruff check --extend-select I .`).
- [ ] Type checking passes with zero warnings (`uv run ty check --error-on-warning .`).
- [ ] Every new Python file includes `# SPDX-License-Identifier: AGPL-3.0-or-later` and `# Copyright (C) 2026  Heathen contributors`, and existing copyright / `NOTICE` attributions are preserved.
- [ ] No secrets, API keys, tokens, or private local filesystem paths are included in code, configs, tests, or logs.
- [ ] Documentation and `config.default.toml` are updated if user-facing behavior or configuration changed.
