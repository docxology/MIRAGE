# Contributing to MIRAGE

## Setup

Use Python 3.13 and the locked environment:

```bash
uv sync --locked
uv run pytest -q
```

## Pull requests

- Keep changes focused and include regression tests for behavior changes.
- Update relevant docs (`docs/`) and `CHANGELOG.md`.
- Do not alter frozen campaign evidence or publication artifacts without an explicit verification/regeneration run.
- Follow the citation and license metadata in `CITATION.cff` and `LICENSE`.
