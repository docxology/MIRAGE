# MIRAGE 1.0.0 — evidence summary

This package is the compact public evidence summary for **MIRAGE 1.0.0**
(24 December 2026). It accompanies the flagship report *MIRAGE: Map Inference
and Recovery in Aliased Graph Environments* and the methods companion *REMAP
and SPLICE: Replay and Intervention at a Shared Checkpoint*.

## Provenance

- **Campaign:** fresh local 650-case campaign on Apple Silicon (2 controller sessions, 650 unique case completions, 0 recovered execution errors).
- **Splits:** 120 development, 50 historical, 480 held-out cases (48 held-out worlds in each of two observation tracks, five seeds).
- **Totals:** 77,350 terminal slots, 70,200 result groups, 126 retained direct numerical failures (121 `logit_matched`, 5 `eg`), 1,300/1,300 eligible masked neural outcomes completed.
- **Engine fingerprint:** `c1d8d4b12a435afb3a2400af2b5fd5368dd0524dff2bc1751563f806448782d3`
- **Local protocol digest:** `e94c671ad9d06527c0fb40d75a718c2d987246e458c5582b4f0b52c5e0b9cf5b`
- **Verification receipt SHA-256:** `a5bf5d376028d9dc3ffca6f0248039ca04a77251df0af4a5dde8637441a5beeb`
- **Campaign archive SHA-256:** `a456e92a1fb95dd0d64755b0ee7d4b3554f83989315bca019a30db20c09a2ec8` (148,985 payloads)
- **Endpoint archive SHA-256:** `bb8387c6fabdc2a33a6e53d37c68c38d5142b51a7bdc9a0bd11a97276f02a0e3` (70,855 payloads; all common files agree with the campaign archive)
- **Independent local readback:** `m06_local = verified`; `cloud_receipt_claimed = false`.

## Contents

- `qualification/` — local qualification ledger: Checkpoint, audit HTML/Markdown, findings CSV, delivery verification, readback, continuation checks and file checksums.
- `analysis-summary/` — final local effect tables (`world_effects.csv`, `track_effects.csv`, `contrast_weights.csv`), failure records (`failures.csv`), masked neural outcomes and metric dictionary.
- `readback/local-readback.json` and `readback/failures.json` — independent second-host readback of the delivery archives.
- `continuation/numeric-checks.json`, `continuation/eg-checks.json` — post-qualification exploratory continuations for 121 reverse-match and 5 exponentiated-gradient failures. Original failures remain in the inventory and receive no score.
- `delivery/verification.json` — archive verification record.
- `final-status.json` — final campaign controller snapshot.
- `explorer.html.gz` — gzip-compressed offline explorer; decompress and open in a browser to inspect comparisons.

## Evidence boundary

The 650-case campaign is **local** evidence under one recorded protocol. A separately
preserved 382-case cloud archive (120 development, 50 historical, 212/480 held-out;
45,458 sealed slots; 89 failures) remains partial evidence; **no cloud receipt is
claimed**, and local and cloud cells are never pooled or spliced. The full 1.3 GB
delivery archives (campaign and endpoints zips), per-cell receipts and logs remain in
the preserved local evidence store and are bound by the hashes above. All estimates
are conditional on the frozen worlds, seeds and evaluation walks.

## Primary held-out result

Paired `fresh_mass` at update 2,000 across 48 held-out worlds per track, five paired
seeds per world (positive values favor the named arm over ordinary logits):

| Track | Post-Adam vs logits | Signed roots vs logits |
| --- | ---: | ---: |
| Symbolic | −9.62 pp (0/48 positive; 240/240 paired) | +47.35 pp (48/48 positive; 240/240 paired) |
| Visual | −7.63 pp (0/48 positive; 240/240 paired) | +45.93 pp (48/48 positive; 240/240 paired) |

## Verification commands

From the MIRAGE 1.0.0 source tree:

```sh
python scripts/compute.py verify /path/to/campaign
python scripts/qualify.py /path/to/campaign /path/to/delivery
```
