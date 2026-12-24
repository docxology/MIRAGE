# Publication records — MIRAGE 1.0.0

**Published 24 December 2026** by Daniel Ari Friedman (Active Inference Institute, ORCID [0000-0001-6232-9096](https://orcid.org/0000-0001-6232-9096)).

| | Flagship report | Methods companion |
|---|---|---|
| **Title** | MIRAGE: Map Inference and Recovery in Aliased Graph Environments | REMAP and SPLICE: Replay and Intervention at a Shared Checkpoint |
| **Version** | 1.0.0 | 1.0.0 |
| **Concept DOI** (version series) | [10.5281/zenodo.25615069](https://doi.org/10.5281/zenodo.25615069) | [10.5281/zenodo.25615072](https://doi.org/10.5281/zenodo.25615072) |
| **Version DOI** (exact files) | [10.5281/zenodo.25615070](https://doi.org/10.5281/zenodo.25615070) | [10.5281/zenodo.25615073](https://doi.org/10.5281/zenodo.25615073) |
| **Zenodo record** | [records/25615070](https://zenodo.org/records/25615070) | [records/25615073](https://zenodo.org/records/25615073) |
| **PDF** | [papers/MIRAGE.pdf](../papers/MIRAGE.pdf) | [papers/REMAP-SPLICE.pdf](../papers/REMAP-SPLICE.pdf) |
| **License** | CC-BY-4.0 | CC-BY-4.0 |
| **Pages** | 26 | 19 |

**Repository:** [github.com/docxology/MIRAGE](https://github.com/docxology/MIRAGE)  
**Release:** [v1.0.0](https://github.com/docxology/MIRAGE/releases/tag/v1.0.0)  
**Software license:** MIT (the source code); the publications are CC-BY-4.0.

Cite the **concept DOI** when referring to the publication series and its latest version; cite the **version DOI** when referring to the exact Version 1.0.0 files. Both Zenodo records include the final PDF, the source archive and the compact evidence summary; the flagship record also includes the installable Python wheel.

## Suggested citations

**Flagship report**

> Friedman, D. A. (2026). *MIRAGE: Map Inference and Recovery in Aliased Graph Environments* (Version 1.0.0) [Publication]. Zenodo. https://doi.org/10.5281/zenodo.25615069

**Methods companion**

> Friedman, D. A. (2026). *REMAP and SPLICE: Replay and Intervention at a Shared Checkpoint* (Version 1.0.0) [Publication]. Zenodo. https://doi.org/10.5281/zenodo.25615072

**Software archive**

> Friedman, D. A. (2026). *MIRAGE* (Version 1.0.0) [Computer software]. GitHub. https://github.com/docxology/MIRAGE/releases/tag/v1.0.0

## BibTeX

```bibtex
@article{friedman2026mirage,
  author  = {Friedman, Daniel Ari},
  title   = {MIRAGE: Map Inference and Recovery in Aliased Graph Environments},
  journal = {Zenodo},
  year    = {2026},
  version = {1.0.0},
  doi     = {10.5281/zenodo.25615069},
  url     = {https://doi.org/10.5281/zenodo.25615069},
  note    = {Version 1.0.0; version DOI 10.5281/zenodo.25615070}
}

@article{friedman2026remap,
  author  = {Friedman, Daniel Ari},
  title   = {REMAP and SPLICE: Replay and Intervention at a Shared Checkpoint},
  journal = {Zenodo},
  year    = {2026},
  version = {1.0.0},
  doi     = {10.5281/zenodo.25615072},
  url     = {https://doi.org/10.5281/zenodo.25615072},
  note    = {Version 1.0.0; version DOI 10.5281/zenodo.25615073}
}
```

## Release artifacts

| Artifact | Location | SHA-256 |
|---|---|---|
| Flagship PDF | [papers/MIRAGE.pdf](../papers/MIRAGE.pdf) · Zenodo · GitHub release | `04382d988660bb8a550f986997ab413b9c461465ff576d2e41ba7d71b1e0501c` |
| Companion PDF | [papers/REMAP-SPLICE.pdf](../papers/REMAP-SPLICE.pdf) · Zenodo · GitHub release | `36db9b43e7326afc53d19744fce8d23cbb0379dd34eb2521486d9233f8fd56bd` |
| Evidence summary | `MIRAGE-1.0.0-evidence-summary.zip` · Zenodo · GitHub release | `26b88e614592cdba59da46a32a99d84db5a5a872501ef7afc5ff5fb0592721d5` |
| Python wheel | `docxology_mirage-1.0.0-py3-none-any.whl` · Zenodo (flagship) · GitHub release | `ea8373e2578a0a4031fae10adb846ba683991447e30fa3f05aecb74598e15821` |
| Source archive | `MIRAGE-1.0.0-source.zip` · Zenodo · GitHub release | listed in the release `SHA256SUMS.txt` |

The evidence summary contains the qualification ledger, independent local readback, post-qualification continuation checks, final effect tables, failure records, masked-outcome summary and the gzip-compressed offline explorer. The full 1.3 GB campaign and endpoint archives and per-cell receipts remain preserved in the local evidence store and are bound by the hashes recorded in the evidence README; they are not distributed in Git.

## Evidence boundary

- **Local campaign:** 650 cases, 77,350 terminal slots, 70,200 result groups; 126 retained direct numerical failures (121 `logit_matched`, 5 `eg`); 1,300/1,300 eligible masked neural outcomes completed.
- **Engine fingerprint:** `c1d8d4b12a435afb3a2400af2b5fd5368dd0524dff2bc1751563f806448782d3`
- **Local protocol digest:** `e94c671ad9d06527c0fb40d75a718c2d987246e458c5582b4f0b52c5e0b9cf5b`
- **Verification receipt SHA-256:** `a5bf5d376028d9dc3ffca6f0248039ca04a77251df0af4a5dde8637441a5beeb`
- **Campaign archive SHA-256:** `a456e92a1fb95dd0d64755b0ee7d4b3554f83989315bca019a30db20c09a2ec8`
- **Endpoint archive SHA-256:** `bb8387c6fabdc2a33a6e53d37c68c38d5142b51a7bdc9a0bd11a97276f02a0e3`

The preserved 382-case cloud archive (120 development, 50 historical, 212/480 held-out; 45,458 sealed slots; 89 failures) is separate partial evidence. **No cloud receipt is claimed**, and local and cloud cells are never pooled or spliced. All estimates are conditional on the frozen worlds, seeds and evaluation walks.

## Reproducing the record

From the source tree, with Python 3.13 and the publication dependency group:

```sh
# 1. Verify the publication input manifest and exact PDFs against the pinned anchor
PYTHONPATH=src python - <<'PY'
import runpy
from pathlib import Path
gate = runpy.run_path("scripts/release_gate.py")
print("verified inputs:", gate["verify"](papers=Path("papers"), recalculate=False))
PY

# 2. Run the manuscript, edition and release-gate tests (requires pymupdf, reportlab)
uv run --group publication python -m pytest -q tests/test_manuscript.py tests/test_release_gate4.py tests/test_edition.py

# 3. Rebuild both papers from a verified campaign (pandoc and xelatex required)
uv run python -m mirage report /path/to/campaign output/papers --final --project . --history /path/to/Sphere-CSCG-evidence
```

The release gate binds the reviewed source tree and the exact typeset MIRAGE and REMAP and SPLICE PDFs. Rebuilding with different fonts, TeX versions or links can change page proofs and will stop the gate; the archived PDFs remain the version of record.
