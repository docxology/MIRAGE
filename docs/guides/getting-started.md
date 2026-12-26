# Getting started

MIRAGE: an open, reproducible study of transition learning under perceptual aliasing, with a standalone CPU benchmark, REMAP and SPLICE intervention modules, and an offline explorer.

## Install and run local checks

```bash
uv sync --locked
uv run mirage doctor
```

## Verification

```bash
uv sync --locked
uv run --locked python -m pytest -q
```

Inspect [../verification.md](../verification.md) for what each check proves and
[../repository-standard.md](../repository-standard.md) for the repository
contract. See [../README.md](../README.md) for the documentation front door.
