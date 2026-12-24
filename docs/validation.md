# Validation and release decisions

## Software

Install the locked environment. Use a C++17 compiler and set `CXX` to the executable when Clang is unavailable. For the manuscript tests install Pandoc, XeLaTeX, fancyhdr and titlesec. The follow-up figures use TikZ. The following checks run in a single test process. Fixture-driven worker tests also execute real C++ fits, a GRU and a causal Transformer.

```sh
uv sync --locked
uv run ruff check src scripts tests
uv run mypy src/mirage
uv run python -m pytest -q --cov=mirage --cov-report=term-missing
```

Python statement coverage must reach 90%. This percentage excludes native C++ and JavaScript. Separate tests compare native updates with dense reference calculations, check gauge and playback invariants, exercise interruptions and reject corrupt logs. The visual and neural tests check for leakage and incompatible observation or prediction shapes.

For all integration checks supply the independent source archive, the verified extraction and the path to a local headless Chromium executable. The archive path is the original file inside the separate evidence package. It does not refer to the authors' source ZIP.

```sh
export MIRAGE_HISTORY_ZIP=/path/to/Sphere-CSCG-evidence.zip
uv run mirage reproduce "$MIRAGE_HISTORY_ZIP" runs/history --rebuild
export MIRAGE_ARCHIVE="$PWD/runs/history/Sphere-CSCG-evidence"
export MIRAGE_CHROMIUM=/path/to/chromium
uv run python -m pytest -q --cov=mirage -rs
```

Inspect skips before reporting coverage. The [historical receipt](../data/historical-verification.json) records both the archive and optional upstream hash check. See [scope of the rebuild](history.md).

## Pilot and independent checks

```sh
uv run python scripts/pilot.py runs/pilot
uv run mirage verify runs/pilot --partial
uv run mirage analyze runs/pilot output/pilot
uv run mirage report runs/pilot output/pilot-papers
uv run mirage visualize runs/pilot output/pilot.html --history "$MIRAGE_ARCHIVE"
```

The [pilot](../data/pilot/README.md) deliberately leaves the vast majority of planned slots empty. Strict verification must reject it. Statistical generalization remains unresolved even if a pilot reproduces to machine precision. Record CPU and library differences when comparing runs.

## Full evidence

The numerical verifier checks protocol and data hashes, path identities, receipt inventories, per-file digests, common inputs, horizons and the complete set of slots. The public CLI also checks the engine fingerprint, study dimensions, canonical world and split assignments, pose denominators, predictive fields, matched controls, shared references and branch counts. It reads the transferred evidence without compiling or refitting. A partial directory without cell receipts has weaker integrity checks. Verify its external transport manifest as well.

A complete campaign may be local or remote, but every cell must share one frozen protocol, host architecture and toolchain. Never splice cells across protocols or pool a partial archive with a different run. A complete campaign may be local or remote, but every cell must share one frozen protocol, host architecture and toolchain. Never splice cells across protocols or pool a partial archive with a different run. A complete campaign may be local or remote, but every cell must share one frozen protocol, host architecture and toolchain. Never splice cells across protocols or pool a partial archive with a different run. A complete campaign may be local or remote, but every cell must share one frozen protocol, host architecture and toolchain. Never splice cells across protocols or pool a partial archive with a different run. A complete campaign may be local or remote, but every cell must share one frozen protocol, host architecture and toolchain. Never splice cells across protocols or pool a partial archive with a different run. A complete campaign may be local or remote, but every cell must share one frozen protocol, host architecture and toolchain. Never splice cells across protocols or pool a partial archive with a different run. For a final report insist on all of the following.

1. Confirm the transport digest and numerical source fingerprint. Keep the full logs as described in [campaign operations](campaign.md).
2. Run strict verification on the compute host and again from a clean checkout after transfer. Require 650 completed cell directories and 77,350 terminal slots. Inspect every failure and missing contrast separately. A complete inventory may still have failed training runs.
3. Inspect `failures.csv`, `endpoints.csv`, `paired.csv` and `world_effects.csv`. Confirm five paired seeds per included world. Report counts for each track against the denominator of 48 held-out worlds. A loss of eligible pairs can change the comparison population. The omission ranges measure sensitivity and are not confidence intervals.
4. Compare matched displacement errors and shuffled controls before attributing an effect to rescaling. Inspect active and fixed denominators, capacity limits, self-replay and cross-action alignment. Keep development and historical estimates separate from held-out estimates.
5. Review both manuscripts and exercise the offline explorer against the full evidence. A research preview remains unqualified until a human has reviewed scientific limitations and the intended publication boundary.

## Second preview

A partial read may inspect archives from the first engine. The strict release path requires the current engine. The reader reconstructs the observation codes from the saved encoder, checks its training-world membership, verifies the labeled graph and compares reconstruction errors within numeric tolerance. It does not prove how a third party trained the encoder. The verified sources and original parameters remain essential for provenance.

The exchange audit checks all teacher, checkpoint and ordering keys. It verifies count bounds, the pair-sum invariant, empty fields for unavailable effects and the signed mean on measured rows. The dose, direction and continuation readers reject missing or duplicate grid elements, inconsistent starting values on common-direction probes and bad displacement residuals. The [regression case](../data/recovery/README.md) includes both the observed original prefix and a fresh run from the corrected executable.

The standalone manuscript generator treats uploaded flat files as previews. The full release path takes a directory with strict receipts via `--campaign`. A CSV cannot establish that logs and intervention grids passed validation.

## Follow-up experiment

The [research note](direction.md) uses CSVs distributed with the source. The reader tests recompute paired effects, timing windows, controls and the three-component decomposition. They reject missing or duplicate interventions, mismatched budgets, impossible accumulation of path length and teacher digest drift. Native code checks the row sums and displacements before scoring. An exact replay additionally requires the numerical toolchain used to fit the reference teachers. The [data dictionary](../data/direction/README.md) documents that dependency.
