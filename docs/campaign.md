# Run one campaign

The executable design is in [protocol.py](../src/mirage/protocol.py). Read the [scientific protocol](protocol.md) before interpreting any count. A cell is one world, observation track and training seed. A slot is one study entry. Each of the 650 cells has 119 slots at 2,000 updates, including shared references and groups of related probes. The 69,550 historical intervention slots are part of the 77,350 total.

## Install and preflight

From the repository root use Python 3.13 and a C++17 compiler. Install dependencies with `uv sync --locked`. On a GCC host, set `export CXX=/usr/bin/g++`. The default compiler is Clang. Use a writable local POSIX volume, enough free space for retained logs and workers, and no GPU requirement. A worker refuses to start a cell below 1.5 GB of free scratch space. This is an emergency floor. Reserve substantially more for a long campaign.

```sh
uv run mirage doctor
uv run python scripts/compute.py smoke runs/smoke --workers 2
uv run mirage verify runs/smoke --partial
```

The smoke test runs both tracks of one development world for four steps. It omits the long-horizon probe groups. For a complete run, choose a different directory. The controller starts with development worlds, then historical worlds, then the 48 held-out worlds. Do not use interim outcomes to modify the protocol.

```sh
uv run python scripts/compute.py freeze runs/full
uv run python scripts/compute.py run runs/full --workers 4
```

The equivalent full launcher is `uv run mirage benchmark runs/full --workers 4`. Use one launcher per directory. A directory lock prevents two controllers from writing to the same run. A separate path starts a different campaign. Workers use one thread per math library. The parent can schedule one through four workers. Use a finite `--limit` only for an intentionally partial selection.

## Observe and recover

```sh
uv run python scripts/compute.py status runs/full
tail -n 4 runs/full/progress.jsonl
```

The status command counts files. It performs no validation. Each cell directory holds JSON groups, compressed diagnostics and, when fully reconciled, a `complete.json` receipt. A scientific failure retains its label and available prefix. Infrastructure errors get one retry. Investigate those errors before interpreting coverage.

To pause, create an empty `PAUSE` file in the run directory. Active work drains. After the controller exits, move that file out of the directory and repeat the same command there. Interrupted cells keep temporary dependencies under `scratch` and validate those hashes before reuse. Preserve these files during recovery. A completed receipt skips execution on resume. A damaged completed receipt requires investigation and a preserved copy before rerunning the affected cell. Never edit a receipt to pass validation.

Resume with the same host environment, engine, steps, world definitions and encoder. Resume checks include CPU architecture, Python and library versions. The retained records are portable for read-only analysis. A clean Linux campaign and an arm64 pilot belong to different run directories. Never stitch together missing cells from unmatched runs.

## Move and qualify the evidence

The numerical handoff can be regenerated with `uv run python scripts/compute_archive.py numerical.zip`. It includes original numerical code and a launcher. It excludes data, reporting code, machine paths and third-party source. Supply NumPy, SciPy, JAX, jaxlib and CPU PyTorch in the compute environment. The full checkout includes analysis, tests and reporting.

Preserve the complete export with `protocol.json`, `protocol.sha256`, `encoder.npz`, `worlds.json`, `progress.jsonl` and all of `cells` except transient scratch. Include every JSON receipt and every compressed diagnostic. Keep a SHA-256 manifest for transport. An endpoint-only export supports inspection. It lacks the logs needed to verify completed cells.

```sh
uv run python scripts/compute.py verify runs/full
uv run mirage verify runs/full
uv run mirage analyze runs/full output/full --final
uv run mirage visualize runs/full output/explorer.html --final
uv run mirage report runs/full output/manuscripts --final
```

For the full historical sections add `--history runs/history/Sphere-CSCG-evidence` to the last two commands after following the [archive instructions](history.md). Keep the final output separate from the pilot. See [validation](validation.md) for acceptance checks.

## New in the second preview

```sh
uv run mirage status runs/full
uv run mirage support runs/full output/support.csv
```

Status counts terminal records while avoiding scores. The lock flag only describes the instant of inspection. A selected job subset can finish without writing a full cell receipt. A snapshot is not an integrity or scientific gate. Partial reports, including a partial verification summary, suppress held-out measurements.

The support command regenerates the prescribed training and scoring sequences with the supplied encoder. Each row gives counts of absent action–symbol slices and previously unseen transition blocks on four independent evaluation walks. It never modifies the training support. The [local preflight](../data/support.csv) found no missing slices or evaluation blocks in the 650 combinations. The preflight does not measure accuracy, protect against numerical underflow or imply that every pose was visited.

Read the [diagnostic tables](diagnostics.md) and [recovery record](recovery.md) before comparing campaigns from different engines.
