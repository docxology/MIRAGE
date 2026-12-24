# A two-case implementation check

The [pilot launcher](../../scripts/pilot.py) lists the exact 28 job groups selected per case. It uses training seed 0 on the original symbolic room and a visual development room (`rooms-80-5-0`). Each group may generate multiple records. The two worlds have different layouts and different observation systems. Their difference cannot isolate an effect of vision.

| Record type | Count |
|---|---:|
| Completed training endpoints, excluding shared references | 51 |
| Reused references | 12 |
| Checkpoint probe groups | 6 |
| Numerical failures | 1 |
| Total | 70 |

The reverse match `logit_matched` stopped after 479 completed updates with a normalization failure in the symbolic case. The full comparison horizon is 2,000. Results include a reason and observed prefix for this attempt. The exact donor, self-playback and unit-scale checks matched their references. None of these 70 records supplies a held-out estimate.

`records.jsonl` preserves nested diagnostics. `endpoints.csv` flattens scalar fields, `paired.csv` gives within-seed differences as fractions or bits, and `failures.csv` isolates the failure. The protocol, encoder and world manifests describe the enclosing design. There is no five-seed world effect in the pilot. The separate review evidence package includes the compressed step logs. To rebuild the manuscripts from this directory without fitting models, follow the [publication instructions](../../manuscript/README.md).
