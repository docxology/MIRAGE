# Verification guide — MIRAGE

Run the repository checks from a clean checkout:

```bash
uv sync --locked && uv run pytest -q
```

Record both the exact command and observed outcome in the PR or release note.
See [docs/verification.md](../verification.md) for the maintained verification record.
