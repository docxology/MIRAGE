# MIRAGE repository guide

MIRAGE is a public research package with a probabilistic modeling core, test suite, evidence data and publication project.

## Layout

- `src/mirage/` — package implementation (models, campaign, evidence, statistics, remap).
- `tests/` — pytest suite covering models, numerical behavior, evidence and release gates.
- `docs/` — topic documentation; publication sources live in `manuscript/` with this `docs/manuscript/` standard entry point.
- `scripts/` — thin orchestrators for campaign/evidence/manuscript generation.

## Working conventions

- Use the locked environment (`uv sync --locked`) and Python 3.13 as declared in `pyproject.toml`.
- Run `uv run pytest -q` before proposing changes; preserve frozen campaign/evidence artifacts unless an explicit regeneration is reviewed.
- Keep source, evidence and publication claims distinct; do not commit generated caches or private inputs.
- Update docs, CHANGELOG and tests with each behavior change.
