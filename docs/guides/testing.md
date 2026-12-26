# Testing

CI uses the locked uv environment and runs the test suite with `uv run --locked python -m pytest -q`.

Run the local test checks with:

```bash
uv sync --locked
uv run --locked python -m pytest -q
```

Keep tests deterministic, offline, and based on real files or crafted temporary fixtures.
