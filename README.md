# MIRAGE

**Map Inference and Recovery in Aliased Graph Environments**

<img src="manuscript/art/cover.png" alt="MIRAGE 1.0.0 cover with a red trajectory on a projected wireframe sphere" width="305" align="right">

Can an agent reconstruct a map when places look alike? MIRAGE tests how the optimizer changes the learned transition graph. It includes a standalone CPU benchmark, REMAP and SPLICE intervention modules, an offline explorer, and two archived publications.

**Public release · 1.0.0 · 24 December 2026**  
Flagship report **MIRAGE** · [PDF](papers/MIRAGE.pdf) · concept DOI [10.5281/zenodo.25615069](https://doi.org/10.5281/zenodo.25615069) · version DOI [10.5281/zenodo.25615070](https://doi.org/10.5281/zenodo.25615070)  
Methods companion **REMAP and SPLICE** · [PDF](papers/REMAP-SPLICE.pdf) · concept DOI [10.5281/zenodo.25615072](https://doi.org/10.5281/zenodo.25615072) · version DOI [10.5281/zenodo.25615073](https://doi.org/10.5281/zenodo.25615073)  
Repository [docxology/MIRAGE](https://github.com/docxology/MIRAGE) · release [v1.0.0](https://github.com/docxology/MIRAGE/releases/tag/v1.0.0) · software [MIT](LICENSE) · publications [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)

The historical audit, the preserved 382-case partial cloud archive, and the fresh local 650-case campaign have separate evidence bases. M06 is **addressed locally** by the local full-campaign verification receipt; **no cloud receipt is claimed**. The [65-world qualification](docs/campaign.md) uses the [corrected exchange test](docs/recovery.md). See [publication records](docs/publication.md) for citation, artifacts and checksums.

**A ranking can reverse when both learners get worse.** On both observation tracks of all twelve development worlds, rescaled logits lost to ordinary logits at update 65. Sharing the movement in each row flipped that ranking. It harmed both learners, especially ordinary logits. [Inspect the absolute changes](docs/transfer.md).

<br clear="right">

| Component | Intended use |
|---|---|
| [MIRAGE](docs/environments.md) | Generate symbolic and rendered worlds, train models and compare predictions and decoded transitions. |
| [REMAP](docs/remap.md) | Replay Experiments on Movement Allocation Policies. Preserve movement amounts while changing destinations or timing. |
| [SPLICE](docs/splice.md) | State and Parameter-Level Interventions for Causal Experiments. Branch checkpoints and exchange state components. |

## What is in version 1.0.0

Version 1.0.0 promotes the locally verified RC5 engine, protocol and 650-case campaign to a public, citable release. Both reports were substantially expanded: the flagship **MIRAGE** adds a 26-entry scholarly bibliography, automatic IEEE-style citations, numbered sections and equations, formal definitions and propositions, a discussion and limitations section, additional held-out contrasts, secondary endpoints, and a reproducibility and author-contributions statement. The companion **REMAP and SPLICE** adds formal replay and feasibility definitions, a capacity proposition, a synthesis of intervention results, a discussion of causal limits and open problems, and a matching reference list. Both PDFs carry final DOI-bearing cover pages, graphical abstracts, and running headers for version 1.0.0.

Release artifacts include the two publication PDFs in [`papers/`](papers/), the compact [evidence summary](evidence/), the source archive, the installable Python wheel, and the complete Git history. The full 1.3 GB campaign archive, per-cell receipts, logs and continuation diagnostics remain in the preserved local evidence store and are summarized in the evidence package.

## Evidence base: the verified local 650-case campaign

A fresh 650-case local campaign on Apple Silicon completed under a distinct local protocol and the frozen RC4 engine source. It passed strict verification and independent readback: all 650 receipts, 77,350 slots, 70,200 result groups and 1,300 masked neural outcomes were reconciled, including all 48 held-out worlds per track (96 world-track combinations; 480 cases). Post-qualification reverse-match and EG failure continuations were checked separately. The preserved 382-case cloud archive remains separate partial evidence; **no cloud receipt is claimed**.

Local protocol `e94c671ad9d06527c0fb40d75a718c2d987246e458c5582b4f0b52c5e0b9cf5b`; local verification receipt `a5bf5d376028d9dc3ffca6f0248039ca04a77251df0af4a5dde8637441a5beeb`. See [the RC5 qualification guide](docs/rc5.md). Because platform and compiler changes can affect signed-root trajectories (the RC4 arithmetic study), local and cloud cells are never spliced or pooled.

## What changed in RC4

On symbolic rooms and mazes the update-65 advantage changed from **+7.68 to −11.75 millibits** when ordinary logits redistributed the same movement across rows. All 40 pairs reversed on both evaluation walks. Symbolic graphs and visual codes behaved differently. The [allocation experiment](scripts/policies/allocation/README.md) and [bilateral control](scripts/policies/bilateral/README.md) explain exactly which policy changed.

In one 160-pose maze, calibration covered 357 of 480 source pairs. Only 312 pairs had a reachable target. The [scoring study](docs/scoring4.md) reports ceilings, alternate calibrations, all-pairs navigation and 240 masked neural comparisons. These are development results at update 200.

Consult the [issue register](docs/rc4.md), [evidence checks](docs/evidence4.md) and [worker and restart guide](docs/operations4.md) before reusing a run. A wheel installs the runtime. Use the matching source project for publication assets and the reviewed snapshots.

## Start here

Use Python 3.13, uv and a C++17 compiler on macOS or Linux. Set the compiler explicitly when using GCC. The lock file selects CPU wheels on Linux. Training and smoke tests have no network dependency after installation.

```sh
uv sync --locked
uv run mirage doctor
uv run mirage generate runs/demo
uv run mirage train runs/demo --world rooms-80-5-0 --arm post --steps 8
uv run mirage remap runs/demo --world rooms-80-5-0 --arm coherent --steps 8
uv run mirage verify runs/demo --partial
uv run mirage visualize runs/demo output/demo.html
```

For Linux without Clang set `CXX=/usr/bin/g++` in the environment. The eight-update example checks execution. The study uses 2,000 updates, including a new run directory for each horizon. Run from this project root for manuscript and explorer defaults.

```python
from mirage import environments, remap, splice

worlds = environments.generate()
encoder = environments.fit_encoder(worlds)
visual_room = encoder.encode(worlds[0])
observations, actions, poses = visual_room.walk(8193, seed=700000)
```

See the [model guide](docs/models.md), [experiment protocol](docs/protocol.md), [offline explorer guide](docs/explorer.md), and [campaign operations](docs/campaign.md).

## Standard manuscript entry point

See [`docs/manuscript/README.md`](docs/manuscript/README.md) for the standard docxology entry point; the publication builder remains under [`manuscript/`](manuscript/README.md).

## Read the research edition

| Question | Evidence to inspect |
|---|---|
| Why does a replay gap of 14.37 points appear? | [Historical sensitivity analysis](docs/robustness.md) with layout and seed reweighting, multiple scores, 100 subpanels and six switch orders |
| What changes at a common checkpoint? | [Direction and movement](docs/direction.md) in the original development room |
| Does the reversal travel? | [Twelve-world experiment](docs/transfer.md), [paired statistics](docs/transfer_statistics.md) and [640 balanced selections](docs/stress.md) per track |
| Does the rendered view expose the hidden pose? | [Known-map audit](docs/observability.md) with full RGB, symbols, frozen codes and frame-preserving permutations |
| Can I inspect every comparison? | [Offline explorer](docs/explorer.md), [raw observations](data/transfer/observations.csv) and [movement summaries](data/transfer/budgets.csv) |

The new experiment pairs five seeds across rooms, mazes and graphs. It uses ten optimizer treatments and two independent evaluation walks per path. A local rule restores the current logit step distance after rescaling. At update 65 it beats ordinary logits on all twelve layouts per track. At 200 it wins on two symbolic layouts and no visual layouts on the first walk. The study retains the original 2,000-step schedule and stops at update 200.

## Reproduce the one-room study

In one 80-pose development room, post-Adam rescaling reduced correct successor probability by **17.17 points with symbolic observations and 8.55 points with visual codes**. At the same starting states its direction improved short-term prediction when movement in each row was held fixed. The difference between those findings motivated the follow-up. Both comparisons use paired seeds. The room was selected for debugging, so it cannot establish performance across layouts.

- [What changed](CHANGELOG.md) and [what the development runs show](docs/results.md)
- [Why an immediate improvement can reverse by update 2,000](docs/direction.md) and [the branch-level data](data/direction/probes.csv)
- [Endpoint estimates and missingness](docs/statistics.md), [checkpoint diagnostics](docs/diagnostics.md) and [transferred evidence checks](docs/validation.md)
- [Replay a failed exchange from the original teachers](docs/recovery.md) or [inspect the measured regression fixture](data/recovery/README.md)

The commands below run the five-seed development case. They are separate from the full research campaign and the earlier two-case pilot.

```sh
uv run python scripts/development.py runs/development --workers 4 --complete-first
uv run mirage status runs/development
uv run mirage verify runs/development --partial
uv run mirage analyze runs/development output/analysis
uv run mirage visualize runs/development output/development.html
uv run python scripts/direction_study.py runs/development output/direction --workers 2
```

## The experiment behind REMAP

The [original paper](https://thestacks.org/publications/gradient-descent-on-the-sphere-learns-cognitive-maps-under-strong-aliasing-01m88e4b9eg2g6mvyj5n4b22vr) compares optimization in square-root and logit coordinates. Our independent tests ask which rows receive movement and which direction they move within a row.

| Historical intervention | Mean active-clone recovery |
|---|---:|
| Replay another learner's row budgets | 75.80% |
| Recalculate budgets on the receiving learner's path | 90.17% |
| Reassign the donor amounts using current requests jointly across actions | 91.02% |

These three interventions used the same five small worlds and five seeds. The joint assignment uses current learner information. It is a diagnostic control that requires feedback. Matching the score does not establish physical clone identity. The [verification receipt](data/historical-verification.json) records overlap between studies, the 25 exact self-playbacks and the unrounded contrasts.

## Reproduce the evidence

The separate `Sphere-CSCG-evidence.zip` contains the independent 48-section review, 80 recorded claims and challenges, raw evaluation records and historical scripts. To verify it and rebuild the summary tables, pass its local path. The authors' own archive is separate and optional.

```sh
uv run mirage reproduce /path/to/Sphere-CSCG-evidence.zip runs/history --rebuild
uv run mirage visualize runs/demo output/full-explorer.html --history runs/history/Sphere-CSCG-evidence
```

See [the historical checks](docs/history.md). The [pilot table](data/pilot/endpoints.csv) and [paired results](data/pilot/paired.csv) are new implementation checks. For the two fixed cases, rescaling the Adam output decreased correct successor mass versus ordinary logits. The full held-out test remains open.

## Run the research program

```sh
uv run mirage splice runs/branches --world original --arm probes
uv run mirage benchmark runs/full --workers 4
uv run mirage verify runs/full
uv run mirage analyze runs/full output/analysis --final
uv run mirage report runs/full output/papers --final
```

The full command schedules 650 combinations of world, track and training seed. It can take days. The CLI resumes in place. New benchmark directories start separate campaigns. For an interrupted campaign, inspect its snapshot and locks before any restart; never mix cells from different protocols, hosts or toolchains.

## Build the manuscripts and test

The fixed publication build checks a reviewed manifest before and after staging, regenerates all seven transfer tables and checks the typeset pages. Use the shipped artwork and locked dependencies for this path. Differences in fonts, typesetting or page links can stop a build. For a new experiment use the campaign reporting command above and a separate output directory. The [RC5 qualification guide](docs/rc5.md) and the historical [RC4 issue register](docs/rc4.md) describe the boundary between these paths.

The [publication project](manuscript/README.md) follows the experiment-tree conventions of [docxology/template](https://github.com/docxology/template). Its runtime is self-contained. Rendering requires Pandoc and XeLaTeX. The follow-up figures also use TikZ. Rebuild the review from the recorded development data with the following commands.

```sh
uv sync --locked --group publication
uv run python scripts/z_generate_manuscript_variables.py --results data/development/records.jsonl --destination output/review
uv run python scripts/review_direction.py output/review/Directions.pdf
uv run --group publication python scripts/edition.py --papers output/review --out output/edition
uv run python scripts/check_supplements.py
uv run ruff check src scripts tests
uv run mypy src/mirage
uv run --group publication python -m pytest -q --cov=mirage
```

The printed research edition combines an audit, a methods companion, the direction study and a transfer study. Each has its own vector cover and graphical abstract. The [manuscript instructions](manuscript/README.md) distinguish the portable record preview from a verified campaign build. The [optional archive and Chromium gates](docs/validation.md) exercise real data. The eleven-view review also requires the extracted independent historical evidence.

```sh
uv run python scripts/review_explorer.py output/review.html --history path/to/Sphere-CSCG-evidence
uv run python scripts/summarize_transfer.py data/transfer/observations.csv output/transfer --regenerate-inputs
uv run python scripts/stress_transfer.py output/stress
uv run python scripts/observability.py output/observability
uv run python scripts/robustness.py output/robustness
```

The [MIT license](LICENSE) covers original software. The publications are licensed [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). Cite the concept DOI for the version series and the version DOI for the exact 1.0.0 files. [CITATION.cff](CITATION.cff) records the software and flagship citation metadata; [docs/publication.md](docs/publication.md) lists both archival records.
