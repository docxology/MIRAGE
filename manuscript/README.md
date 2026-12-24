# Rebuild the MIRAGE manuscripts

The numbered Markdown files form the flagship paper. The numbered files in `methods` form the companion protocol. Both papers use a shared evidence record. This project follows the `template_experiment_tree` layout and uses the `experiment-tree-v1` interchange format. Its generator runs independently of the template repository.

## Illustrated edition

Run from the checkout. Install Pandoc, XeLaTeX, TeX Gyre fonts, pdfpages, fancyhdr, titlesec and TikZ. The publication group adds the PDF drawing and assembly dependencies. The checked-in vector plates use the pinned development data. Put the output in a fresh directory for each candidate.

```sh
uv sync --locked --group publication
uv run --group publication python scripts/edition.py --art-only
uv run python scripts/z_generate_manuscript_variables.py --results data/development/records.jsonl --destination output/review
uv run python scripts/review_direction.py output/review/Directions.pdf
uv run --group publication python scripts/edition.py --papers output/review --out output/edition
```

The portable preview uses the 371 archived slot records and labels their unverified ledger accordingly. To reproduce the reviewed release with compressed diagnostics, substitute the next command for the third command above. Supply the extracted development run and independent historical archive. These artifacts live outside the runtime repository.

```sh
uv run mirage report path/to/development output/review --history path/to/Sphere-CSCG-evidence
```

The print builder restores the original linked title sheets, appends the historical robustness plates, draws the transfer and vision studies and produces four volumes plus a bound edition. Its red contents and page numbers are internal links. Each volume opens with an original projected spherical grid and a graphical abstract. The cover paths are illustrations. The charts on the following pages draw from the versioned evidence. A stale title sheet stops binding. The historical, one-room and transfer analyses retain their own denominators.

## Local build

Install the project's locked Python environment, Pandoc and XeLaTeX. The TeX installation must include the `fancyhdr` and `titlesec` packages. Run these commands from the project root.

```sh
python scripts/z_generate_manuscript_variables.py --inspect E001
python scripts/z_generate_manuscript_variables.py --destination output
```

The default build uses the five SHA-256-pinned historical tables in `manuscript/evidence`. These are independent audit outputs. They contain no third-party source code. You may supply `--history` pointing to the extracted `Sphere-CSCG-evidence` directory instead. A changed source hash stops the build.

The default invocation supplies no new campaign rows and marks its ledger partial. To preview supplied records, pass `--results` with a CSV or JSON Lines file containing one row per study slot. Use a separate destination for each release candidate.

```sh
python scripts/z_generate_manuscript_variables.py \
  --results path/to/slots.jsonl --destination reports/candidate
```

A flat file remains a preview even if it lists all 77,350 slots. For the final analysis, use the complete campaign with its native records, digests, per-cell receipts and compressed diagnostics. The generator routes this mode through `mirage.validation.checked_read(..., final=True)`. Any failed verification stops publication.

```sh
python scripts/z_generate_manuscript_variables.py \
  --campaign path/to/full-run --destination reports/verified
```

The development page reports the matched five-seed room only once both tracks have all five central arm estimates. It falls back to the original seed-zero implementation checks when the panel is incomplete. The paired contrasts require all five seeds for each arm and each track. The exchange table counts combinations of teacher, checkpoint and pairing rule within the same development room. Each track has 120 scheduled settings. The verifier derives status counts from compressed exchange logs. In a flat preview, omitted counts remain unclassified. A blank effect is never treated as zero.

A row needs `world`, `track`, `split`, `seed`, `study`, `arm` and `status`. Successful fits also require `updates` equal to 2000 to enter full-budget summaries. Preserve `next_bits`, `multistep_bits`, `localization` and `fresh_mass` whenever the learner produces those metrics. Reject duplicate keys, unknown arms, split mismatches and nonfinite results. The executable study roster lives in `mirage.protocol`. Output files include the following.

- `MIRAGE.md` and `MIRAGE.pdf` report historical findings and current slot coverage.
- `REMAP-SPLICE.md` and `REMAP-SPLICE.pdf` detail the intervention methods.
- `data/experiment_tree.json` contains historical verification, a frozen protocol and a keyed inventory snapshot. The content-addressed sibling retains the corresponding tree.
- `data/manuscript_variables.json` contains the resolved values. Each empirical variable belongs to exactly one answered node. The generator obtains publication titles from `config.yaml`.
- `manuscript` in the output directory stores the resolved sections for inspection.

## Interpreting a snapshot

E001 answers whether the archived evidence can be read and verified. E002 is a local design declaration and remains frozen. E003 records the coverage of the supplied run inventory. A successful inventory check can report incomplete coverage. The template's `win` field records a passed verification step and says nothing about which optimizer performed better.

The snapshot digest covers lexicographically sorted rows encoded as canonical JSON objects, joined with a newline and no trailing newline. An exported CSV normally has different types from an in-memory row. Use the same input representation for digest comparisons. The archive hashes bind the original bytes, including line endings.

The generator withholds prospective estimates until the campaign passes strict verification, all scheduled identities have terminal statuses, and every successful fit reaches the planned horizon. A complete inventory may contain numerical failures. Each reported contrast uses complete sets of paired seeds, with the resulting denominator in the table. Slot reconciliation does not establish equivalence to external hardware, selection-free inference, or successful release qualification.

## Development supplement

The separate four-page [research note](../docs/direction.md) is limited to the two observation tracks in one development room. It uses the same manuscript typography and adds two TikZ figures from the archived branch summaries. Render it with the following command after checking the [development data](../data/direction/README.md).

```sh
uv run python scripts/review_direction.py output/Directions.pdf
```
