# Follow-up experiments on two logit training paths

All runs here are post hoc and confined to one development layout. The numerical handoff archives exclude this work. The code calls the same transition, loss and update kernels as the benchmark. To rerun on the original machine with the complete or partial development export as input, use the commands below from the MIRAGE source root.

```sh
uv run python scripts/direction_study.py runs/development output/direction --workers 2
uv run python scripts/review_direction.py output/Directions.pdf
uv run python -m pytest tests/test_directions.py
```

The first command checks every input and probe digest, replays both teachers to update 2,000, checks their matrix hashes and writes new tables. Exact hashes depend on the compiler, floating-point environment and architecture. On another platform, generate the development data on that platform before running the supplemental experiment. The second command renders the archived note with its locked tables and figures. The third verifies the archived summaries.

| Files | Content |
| --- | --- |
| teachers.csv | All 20 ordinary or rescaled paths, each with three SHA-256 checks. |
| probes.csv | 980 interventions with identical movement per row within a seven-way comparison. Crossing counts describe proposed coordinates before shortening. |
| by_seed.csv, summary.csv, temporal.csv | Paired gains over ordinary logits by seed, path and checkpoint window. A positive gain lowers prediction loss. |
| boundary.csv | 980 interventions in a separate seven-way comparison of raw, guarded and vetoed proposals. The two triplets use native and calibrated rates respectively. |
| repeated.csv | 3,360 observations on 1,120 trajectories at horizons 1, 17 and 65. Free arms use their own movements. Shared arms recalculate the feasible minimum per row at every update. Missing row errors in the free condition are intentional. |
| control_effects.csv | Paired boundary and dose gains over the named reference. Ranges are across seed means. |
| factorial.csv | 1,120 interventions, including all eight choices of total, allocation and direction at each of 140 path checkpoints. L denotes ordinary logits and P denotes post-Adam rescaling. |
| decomposition.csv | Three Shapley contributions averaged over the six orders of switching L to P. Native free-budget residuals refer to the first intervention only. |

The capacity sensitivity in `capacity_sensitivity.csv` drops any starting state where an arm lost requested total movement, excluded original mass above 1e−10 or changed supported row shares above 1e−10 TV. It weights retained states equally. This changes the checkpoint and seed mixture. Treat the selected subset as descriptive. The main decomposition estimates changes in the requested amount or allocation rule with capacity constraints in force.

Losses are in bits per transition. Gains are in thousandths of a bit per transition. The same training states, scoring trajectories and initial seeds recur across tests. Do not pool arms, horizons, tracks, windows or paths as independent layouts. See the [interpretation](../../docs/direction.md).
