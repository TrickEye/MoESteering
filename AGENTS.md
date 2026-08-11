# Repository Guidelines

This repository develops a research project on controllable intervention and editing for Mixture-of-Experts (MoE) models, based on the router-visible (`h_vis`) / router-invisible (`h_blind`) decomposition described in `doc/readme.md`.

## Project Structure & Module Organization

- `readme.md` — symlink to `doc/readme.md`; keep the symlink intact.
- `doc/readme.md` — research proposal and design notes (background, hypotheses, experiments, evaluation protocol). It is the single source of truth for research context.
- Planned, to be added as the project grows: `src/` for implementation (decomposition, steering, patching), `tests/` for unit tests, `scripts/` for experiment pipelines, `data/` for datasets and outputs.

## Build, Test, and Development Commands

No build system or automated tests exist yet. Once Python packaging is added, use:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"   # installs the package and dev dependencies
pytest                    # runs the test suite
```

Update this section when those commands become available.

## Coding Style & Naming Conventions

- Python, PEP 8; 4-space indentation; UTF-8 encoding.
- `snake_case` for functions, variables, and modules; `PascalCase` for classes; `UPPER_SNAKE_CASE` for constants.
- English identifiers and docstrings; keep math notation consistent with `doc/readme.md` (e.g., `h_vis`, `h_blind`, `R_l`).
- No linter or formatter is configured yet; adopt Ruff when tooling is added.

## Testing Guidelines

- Use pytest; name test files `test_*.py` and test functions `test_*`.
- Cover the core invariant: for each layer, `R_l @ h_blind ≈ 0` within machine precision (assert inside forward hooks).
- Keep experiments reproducible: record model names, layers, seeds, and hyperparameters in scripts or run logs.

## Commit & Pull Request Guidelines

The repository has no commits yet, so adopt Conventional Commits going forward:

```
feat: add h_vis/h_blind projection hook
fix: correct SVD truncation for low-rank routers
docs: update evaluation protocol
```

- Use the imperative mood, keep the subject under ~72 characters, and scope with `feat:`, `fix:`, `docs:`, `test:`, `refactor:`, or `chore:`.
- PRs should explain motivation and expected impact, link related issues or experiments, and include result tables or plots where relevant.

## Agent-Specific Instructions

- Read `doc/readme.md` before modifying research content; it defines the terminology and scope.
- Never replace `readme.md` with a regular file.
- Keep changes scoped to the section of the proposal or code you are working on.
- HuggingFace downloads must use the hf-mirror endpoint via a per-command
  environment variable, and must NOT use the proxy:
  `HF_ENDPOINT=https://hf-mirror.com hf download <repo> --local-dir models/<repo>`.
- All other external network access (PyPI, GitHub, etc.) uses the proxy at
  `http://localhost:7897`, preferably as per-command temporary environment
  variables: `HTTPS_PROXY=http://localhost:7897 HTTP_PROXY=http://localhost:7897 <command>`.
