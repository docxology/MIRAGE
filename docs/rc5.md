# MIRAGE 1.0.0 (RC5) audit and local qualification guide

**M06 is addressed locally. No cloud receipt is claimed.** MIRAGE 1.0.0 is the public release built from the locally verified RC5 campaign. It completes a fresh 650-case campaign on one Apple Silicon host under one frozen local protocol and the RC4 engine source (`c1d8d4b12a435afb3a2400af2b5fd5368dd0524dff2bc1751563f806448782d3`). The preserved 382-case cloud archive is separate partial evidence and is never merged with the local campaign.

**Publication records (24 December 2026):** flagship *MIRAGE* — concept DOI [10.5281/zenodo.25615069](https://doi.org/10.5281/zenodo.25615069), version DOI [10.5281/zenodo.25615070](https://doi.org/10.5281/zenodo.25615070); methods companion *REMAP and SPLICE* — concept DOI [10.5281/zenodo.25615072](https://doi.org/10.5281/zenodo.25615072), version DOI [10.5281/zenodo.25615073](https://doi.org/10.5281/zenodo.25615073). Repository: [docxology/MIRAGE](https://github.com/docxology/MIRAGE).

## What was verified locally

| Item | Result |
|---|---|
| Local protocol | `e94c671ad9d06527c0fb40d75a718c2d987246e458c5582b4f0b52c5e0b9cf5b` (arm64, Apple clang 21.0.0, Python 3.13.18, Torch 2.15.0) |
| Cases / slots / groups | 650 / 77,350 / 70,200 |
| Splits | development 120, historical 50, held-out 480 |
| Failures retained | 126 direct numerical failures; no blocked or reused failures |
| Masked neural outcomes | 1300 completed, 0 failed, 0 absent among 1300 eligible |
| Independent local readback | `m06_local = verified`; protocol/engine archived and matched; both archives reopened |
| Local assignment checks | 4,404 matrices at 520 checkpoints in 130 files; max objective error 1.14e-13 |
| Journal | 2 begins, 650 case completions, 0 recovered execution errors |
| Archives | campaign 148,985 payloads; endpoints 70,855 payloads; all 70,855 common files identical |
| Local verification receipt SHA-256 | `a5bf5d376028d9dc3ffca6f0248039ca04a77251df0af4a5dde8637441a5beeb` |
| Campaign archive SHA-256 | `a456e92a1fb95dd0d64755b0ee7d4b3554f83989315bca019a30db20c09a2ec8` |
| Endpoint archive SHA-256 | `bb8387c6fabdc2a33a6e53d37c68c38d5142b51a7bdc9a0bd11a97276f02a0e3` |
| Post-qualification reverse-match continuations | 121 verified, 0 awaiting |
| Post-qualification EG continuations | 5 verified, 0 awaiting |

## Preserved cloud boundary

The earlier cloud snapshot contains 382/650 receipts: development 120/120, historical
50/50 and held-out 212/480. Its 268 missing held-out cells were not fabricated, continued
on the local protocol, or spliced into the local campaign. The cloud snapshot has no
complete 650-case journal, no cloud delivery archives and no cloud verification receipt;
the historical cloud M06 gate is not claimed as closed.

## Why the local campaign is a separate protocol

RC4's arithmetic study shows that initial-matrix roundoff and compiler contraction can
change signed-root recovery by several percentage points on identical inputs (maximum
11.70 pp across five seeds in that study). The local protocol therefore records its own
CPU, compiler, Python and package versions and uses one local encoder/world manifest. Do
not pool local held-out outcomes with the cloud snapshot, and do not compare local and
cloud cells byte for byte.

## Local results and scope

All held-out estimates here are from the completed local campaign; the pre-specified
primary contrast is paired `fresh_mass` post minus logit at update 2,000, reported by
track over 48 held-out worlds:

- Symbolic: -9.62 pp (positive worlds 0, negative 48, ties 0; scored 240/240)
- Visual: -7.63 pp (positive worlds 0, negative 48, ties 0; scored 240/240)

Signed roots minus logits on the same primary score:

- Symbolic: +47.35 pp (positive worlds 48, negative 0, ties 0; scored 240/240)
- Visual: +45.93 pp (positive worlds 48, negative 0, ties 0; scored 240/240)

The primary post, logit and root arms completed all 240 paired held-out seeds per track.
The 126 retained failures are in the `logit_matched` and `eg` control arms;
failures remain in the inventory and receive no score. Complete-seed pairing and failure
counts are recorded in the analysis tables. This is local evidence for a fixed
65-world roster and does not establish performance on natural scenes or new layouts.

## Reproduce and verify

The local run and its sealed artifacts are preserved under
`/Volumes/GitVault/Local/mirage-20261222/rc5/`. From the extracted RC5 project:

```sh
# strict verification of the original local run directory
python scripts/compute.py verify /Volumes/GitVault/Local/mirage-20261222/rc5/full

# independent readback of the qualification archives (local protocol anchor)
cd work/rc5/tools
python readback_local.py /Volumes/GitVault/Local/mirage-20261222/rc5/delivery \
  /path/to/new-readback.json --extract /path/to/fresh-extraction

# regenerate final local analysis only after strict verification
python -m mirage analyze /Volumes/GitVault/Local/mirage-20261222/rc5/full OUTPUT --final
```

Post-qualification failure continuations are separate diagnostics. They reproduce the
original failed prefix, bind held-out runs to the local verification receipt and add no
benchmark slots or scores; their original failures remain in the campaign.
