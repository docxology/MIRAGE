# How MIRAGE checks a result

A case contains the results for one layout, observation track and training seed. Each version 2 case receipt binds the protocol, engine, compiler identity, case metadata, regenerated training and probe stream digests, pose stream digest, parent checkpoint ledger and local diagnostics. These checks address M02, M03 and M09 in the RC3 audit.

## Follow the parents

Before retiring working files, the worker loads the saved logit and matched-root teacher states. Each complete teacher has a parent at updates 0, 10, 50, 200, 500, 1000 and 1500 in a full run. A parent record contains the SHA-256 of all state bytes, including Adam moments, and a freshly computed next-observation loss. The independent NumPy filter reconstructs each transition matrix from its compact positive support and evaluates the named 8,192 probe transitions with a reset every 32 steps. A mismatch above 10⁻¹⁰ bits stops validation. A failed teacher can have fewer checkpoints if no complete child needs the missing state.

The reader regenerates the world and selected track from the frozen encoder. It replays the generator for the specified seed and horizon and checks input digests and the initial probe loss. It compares the warm, reset, native, tangent, dose and prospective baselines against the named teacher and time. Replacing a probe file and updating its ordinary checksum violates the child binding. Changing both file checksums still leaves the independent parent loss check. The cache holds regenerated metadata and small scalars only. It never caches a verified receipt.

## Validate the scores

Each job filename has an expected set of study and arm pairs. Reused outcomes must match the source row, with explicit accounting for timing. Comparable completed matrices with matching digests inside a case must agree on their scores. The verifier enforces finite typed scores, legal hit counts, consistency between rates and counts, coverage bounds and the separate active-clone and fixed-pair definitions. A record with a numerical failure must give a reason. Its unavailable outcomes remain absent.

The reader checks regular trace times, replay distances, intervention grids and conditional measurement fields, even when no table is being exported. Repair logs allow sparse events. A table exporter runs after case validation. Partial reports omit held-out results. The optional raw posterior overlap arrays remain auxiliary debugging evidence protected by file digests.

## Verify the scope

Use the installed CLI against a case tree prepared with the same software and compatible arithmetic.

```sh
mirage verify /path/to/development --partial
mirage verify /path/to/full-run
python -m pytest -q tests/test_evidence4.py tests/test_recovery.py
```

The strict full-run gate additionally requires the complete protocol inventory. A partial result or an absent receipt cannot establish a final campaign. The two known version 1 engine fingerprints remain available for read-only review. Their archived diagnostics lack the newer checkpoint lineage, so verification uses regenerated inputs, the initial loss and cross-file consistency. Run the final verification in the execution environment if platform-specific floating-point differences prevent exact historical input regeneration.

Checksums detect accidental mixing and preserve an independently reviewable record. Someone able to replace an entire run and every digest can invent a new consistent record. Keep the signed-off release manifest separately, and preserve the original receipt tree. Recreating the optimizer states after scratch retirement requires rerunning the fits.

## Portable initial conditions

A new run retains the exact little-endian matrix used at initialization in each case as `initial.f64.gz`. The verifier regenerates the streams from the world, track and seed. On the original architecture it demands identical matrix bytes. Across architectures it requires the same support, nonnegative entries and absolute error at most 10⁻¹³ per entry, then reconstructs the entire input using the retained bytes and compares its exact digest. The tolerance covers differences in math libraries. It never applies to observations, actions, starts, probe values or the resulting input hash. Eight initial comparisons between the review machines differed by at most 4.89 × 10⁻¹⁵.

The early RC4 development engine can be inspected in partial mode. Only the current engine with the retained matrix can qualify. The local 371-row reference table remains unchanged so a reader can compare the original development statistics. Use the accompanying reproduction receipts for new fits.
