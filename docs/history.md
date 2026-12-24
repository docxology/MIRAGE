# Verify the historical sphere audit

The independent review of *Gradient Descent on the Sphere Learns Cognitive Maps Under Strong Aliasing* is a frozen input to MIRAGE. The original fits and the prospective benchmark have separate provenance.

## Reproduce the saved evidence checks

Use the project environment with Python 3.13 and NumPy 2.4.4. Supply the historical evidence ZIP separately. Verification is offline.

```python
from pathlib import Path
from mirage.history import verify

receipt = verify(
    Path("Sphere-CSCG-evidence.zip"),
    Path("verified"),
    rebuild=True,
)
print(receipt)
```

The archive SHA-256 is `d725916e33bdc275fb13e7744f65dd284bc6d44c6d1a40d2df1d896f21d18d3d`. The verifier checks this digest before parsing the ZIP. It checks the file inventory and recomputes all 501 member hashes listed in the manifest. A successful call leaves the 502 files, including the manifest, under `verified/Sphere-CSCG-evidence`. Passing an existing destination requires matching files and contents. The verifier refuses to overlay edited or redirected evidence.

The default `rebuild=False` verifies the files, ledger, condition grids and historical aggregates directly. It does not run archived programs. With `rebuild=True`, the verifier additionally executes the pinned independent audit scripts in a temporary extraction. It checks the CPU receipts and compares 44 CSV outputs against the archived copies, including three measured branch inputs carried through by the branch checker. This process does not train models, import the paper's implementation or reproduce hardware timings. A byte mismatch is reported as a failed check.

## Interpret the receipt

| Study | Evidence checked |
|---|---|
| Technical audit | 48 report sections and 80 claims |
| Mechanism | 255 attempts, including 250 endpoints and five incomplete high-budget logit trajectories |
| Branches | 350 endpoints and 7,000 checkpoint probes |
| Replay | 42 arms across five layouts and five seeds, giving 1,050 endpoint records |

The replay means come from per-arm raw endpoint files. Active recovery is 75.80% for donor replay, 90.17% for live calculation and 91.02% for joint reassignment. The live minus donor difference is 14.37 percentage points before display rounding of the two means. Replaying each successful learner's saved schedule reproduces all 25 live matrix hashes.

The three collections contain 1,515 unique final-matrix hashes. Common initial conditions, reused streams and repeated interventions make these dependent observations. Counting different hashes does not establish independent evidence.

For a separately acquired upstream source ZIP, `mirage.history.verify_upstream(path)` checks its SHA-256 against the original source index. The expected hash is `620bea2f3c7fed8762324fbafa1424f8e337561da2c05eadc4d04cfbed70996a`. This function neither extracts nor executes the source.

To exercise the complete integration test, set `MIRAGE_HISTORY_ZIP` to the path of the independent evidence ZIP before running `pytest tests/test_history.py`.
