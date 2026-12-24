# Campaign operations (RC4 engine; RC5 local qualification)

Keep the version 1 campaign and its failure logs intact. Use a fresh directory and the frozen version 2 source for new runs. The computation archive includes the validators. Do not swap code, compilers, experimental schedules or observations under a live campaign.

## Inspect the schedule

```sh
python scripts/compute.py run RUN --dry-run --limit 1
mirage benchmark RUN --dry-run --split development
```

These commands read the schedule without writing into RUN. Zero is the default and means all pending cases. A positive limit applies **after** verified completed cases are removed. Negative limits are errors. Check the selected count, cache hits, uncapped pending count and actual pending schedule. A preview reserves no work, ignores the time needed for existing writers to finish and cannot establish that a new run will pass the runtime checks.

## Start or resume

```sh
python scripts/compute.py status RUN
python scripts/compute.py run RUN --workers 4
```

Use status only after the initial freeze. A run uses a controller lock in RUN and a separate advisory file lock for each case in RUN/locks. Every worker obtains its case lock after process creation. Native training subprocesses inherit that lock. A worker checks for a verified receipt again once it acquires the lock. Two controllers cannot write actively to the same case even if the first controller dies while its worker is finishing. This requires local storage that supports POSIX file locks and atomic renames. A lock file can persist when the lock is free. Never remove a lock file to force progress.

For an orderly stop, create RUN/PAUSE and let active workers drain. After an interrupted controller, inspect both `controller_lock` and `active_case_locks` and wait for quiescence before restarting. Preserve existing files. Remove PAUSE only to resume intentionally. Use the original source, command and target directory. Progress is a live inventory, which can include partial cases. Group counts, terminal records, verified cases and independent fits differ.

## Recover without replacing evidence

A completed receipt must pass inventory, file and scientific validation before a case can be skipped. Invalid receipts, altered group outputs, incompatible scratch owners and changed inputs require operator review. Leave those cases intact. Retain a copy of the affected tree and start fresh in a distinct run directory if the original cannot be verified. Within correctly owned scratch, missing or damaged teacher payloads can be regenerated. The restored hashes and measurements must agree with the original. The original recorded timings remain authoritative.

The controller holds the run lock while repairing a torn final journal record. It preserves a malformed tail as `progress.tail-SHA256`, verifies that copy, then truncates only those bytes. It appends a missing newline to a complete final entry. A malformed newline-terminated entry stops recovery. The read-only status command flags an incomplete tail and reports the most recent complete entry.

## Read an outcome

A recognized neural arithmetic failure becomes one terminal `numerical_failure` with phase, reason, and the failing update when available. The completed update count excludes a failed training step. Missing outcomes do not receive zero accuracy. Filesystem, process and other execution errors retain a separate bounded retry path. Check the failure ledger even when the process exits successfully.

The timing group identifies a particular condition within one case. Seconds are wall time. `train_seconds` includes setup and native process I/O. `checkpoint_seconds` is measured separately for neural models and unavailable for native models, whose checkpoint I/O remains within the native duration. `evaluation_seconds` measures evaluation for this arm when attempted. `group_seconds` covers the primary job including evaluation and bookkeeping. It is shared by coupled arms, never apportioned. `seconds` retains that group value for original arms only. Reused records have no independent cost. Their inherited clocks identify their source. Exclude them from cost rankings and count each group only once. A resumed neural job times only the final invocation and carries a flag. Supplementary masked neural clocks are separate.

## Qualify the complete run

```sh
python scripts/compute.py verify RUN
```

Require all 650 cases at 2,000 updates with 77,350 reconciled records, including aliases, probes and failures. A status snapshot, successful worker exit or completion of a limited schedule does not qualify the full campaign.

## Reconcile failures and exports

A failed prerequisite creates an unattempted dependent entry with its blocking job. The status command separates primary numerical failures, unavailable dependants and reused failures. Only their sum gives the number of failed slots. Masked neural outcomes are additional measurements outside that roster. The breakdown records their eligible, completed, failed, absent and unavailable counts by architecture.

After the controller and case locks drain, run `python scripts/qualify.py RUN DESTINATION` in the computation environment. The verifier reconciles slot and neural ledgers, then reopens both ZIPs to verify their contents. Retain the campaign archive, endpoint index and verification JSON together. Only the campaign archive contains the initial matrices and diagnostic traces needed for complete revalidation.


## RC5 local qualification

For a local full campaign, run all 650 cases under one frozen protocol on one host and
toolchain. The local protocol records CPU, compiler, Python and package versions and its
own encoder and worlds digests. Do not splice cells from a different protocol, host or
toolchain, and do not pool local held-out outcomes with the preserved partial cloud
snapshot.

After the controller and case locks drain, run `python scripts/compute.py verify RUN`,
then `python scripts/qualify.py RUN DESTINATION`. A second host verifies the resulting
archives and journal with the local protocol anchor in `work/rc5/tools/readback_local.py`.
Only after original qualification may held-out failure continuations be bound to the
local verification receipt. M06 is then marked **addressed locally**; this is not a cloud
receipt.
