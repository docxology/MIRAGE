# Verification — MIRAGE

Run these checks from a clean checkout:

```bash
uv sync --locked
uv run --locked python -m pytest -q
```

| Surface | Verified by |
| --- | --- |
| Tests | CI uses the locked uv environment and runs the test suite with `uv run --locked python -m pytest -q`. |
| Repository standard | `scripts/check_compliance.py --root .` from the docxology public repository standard tooling |
| Manuscript sources | every section listed in `docs/manuscript/config.yaml` exists, is non-empty, and contains no unresolved placeholders |
| Versioning | development version `2026.12.30` is aligned across `pyproject.toml`, `CITATION.cff`, `CHANGELOG.md`, and package metadata where present |

## Expected results

All commands above pass from a clean checkout. Record exact command output when
changing results, figures, or manuscript claims.
