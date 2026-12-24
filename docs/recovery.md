# Why a legal exchange can be unavailable

## Reproduction

The first cloud run stopped a symbolic development cell in `rooms-80-5-0`, seed 0. Repeating the original executable locally produced the same `permutation` exception twice. The [saved six-row prefix](../data/recovery/original-prefix.csv) covers the logit teacher at updates 10, 50 and 200. Of 240 candidate pairs per checkpoint, 33, 24 and 5 passed the capacity test under usage ordering. At update 500 none did. Random retries could not restore eligibility at a fixed checkpoint.

A pair qualifies if each row can move far enough to take the other row’s budget on both candidate directions. This can fail for all pairs while the global budget remains feasible. A zero-swap test cannot tell us what exchanging assignments would have done. The absence of feasible pairs is itself a result and can depend on the optimizer state.

## Diagnostic correction

The revised kernel still verifies the exact multiset and pair sum before any outcome is recorded. It retains all 24 scheduled combinations of teacher, time and ordering in a successful exchange group. The four measurement states have different meanings.

| State | Condition | Treatment of loss differences |
|---|---|---|
| `estimated` | Positive reallocation distance | Record both direction effects and their mean, including genuine zeros |
| `no_candidates` | No candidate pair | Blank |
| `no_feasible_swap` | Candidates exist but no exchange fits | Blank |
| `equal_budgets` | Feasible exchanges leave allocations unchanged | Blank |

An advantage is swapped loss minus the loss under the original allocation. Positive values favor the original assignment. A blocked exchange has no usage-gap mean. Analyze eligibility before comparing means. An average over only successful exchanges conditions on a feature of the checkpoint. The strict seed table leaves a mean blank unless the same teacher, time and ordering produce a measured exchange in every training seed.

The [recovered table](../data/recovery/recovered.csv) contains 23 estimates and one unavailable exchange. All previously measured values are unchanged. Retraining the teachers locally also reproduced the recovered CSV exactly. The [receipt](../data/recovery/receipt.json) records the source and result hashes.

A second change addresses a different boundary. The matched step solver can select zero. Continuation now accepts a finite zero step while rejecting negative, nonfinite, malformed, misordered or truncated rate records. It still updates the optimizer moments on that step. The original episode failed because of the exchange constraint. The rate check is preventive.

No training gradient, optimizer recursion, temperature, data split, evaluation mask, seed, or treatment roster changed. The numerical handoff differs in two diagnostic headers and the package version. A new engine fingerprint prevents accidental mixing. The first run remains an independent diagnostic archive.

## Repeat the failure on the stored teachers

With the original partial run available in a read-only location, run the following from the new source checkout. The command copies the two teacher directories to temporary space and tests the deliberate rate perturbations there.

```sh
uv run python scripts/check_recovery.py path/to/original-campaign output/recovery
uv run python scripts/development.py runs/development --workers 4 --complete-first
uv run mirage status runs/development
uv run mirage verify runs/development --partial
uv run mirage analyze runs/development output/development
```

The development command covers one room, the same five training seeds in both observation tracks and a targeted set of 24 job groups per case. The optional last phase fills all remaining controls for the original failure case, checking its existing cache receipts first. Those results are a debugging and mechanism study, outside the 48-world holdout.

## Move to a corrected cloud checkout

The previous controller must be stopped or drained. Preserve its log, protocol, progress journal, completed receipts and interrupted scratch. If it is still running, create its `PAUSE` marker and wait for it to release `run.lock`. Do not copy treatment results between versions. Do not edit the previous protocol or clean out the failed case.

The portable handoff includes both original and corrected numerical ZIPs, a readable unified diff and a preparation script. From the handoff directory, set `RUN` to the parent of the original `campaign` directory. The command below checks the lock, previous protocol and both ZIP digests before creating a new sibling directory. It refuses an existing target. It neither runs training nor updates the prior environment.

```sh
python prepare_revision.py MIRAGE-compute-rc1.zip MIRAGE-compute-rc2.zip "$RUN/rc2" "$RUN/campaign"
cd "$RUN/rc2/source"
export CXX=/usr/bin/g++
export JAX_PLATFORMS=cpu
export PYTHONDONTWRITEBYTECODE=1
python scripts/compute.py freeze ../campaign
python scripts/compute.py run ../campaign --workers 4
python scripts/compute.py verify ../campaign
```

Use the original Python environment for this sequence. Verify encoder, world, schedule, split and roster digests against the original freeze before running. A repeat of the run command uses the new checkout and the same new destination. Never start a second controller. Reconcile the resulting full bundle from the public CLI as described in [campaign operations](campaign.md). The numerical verifier alone checks inventories but does not establish exchange eligibility. This procedure does not write to any Git remote.
