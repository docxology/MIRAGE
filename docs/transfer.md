# Does the reversal travel across layouts?

## Design fixed before the development sweep

This exploratory extension follows a result in rooms-80-5-0. Run the complete 12-world development stratum with both observation tracks and five paired training seeds. Separate the originating layout in sensitivity analyses. None of these layouts is a blind holdout. Keep the benchmark engine, cloned emissions, masks, initialization, walks and first 200 updates of the original 2,000-step cosine schedule. Report horizons 65 and 200. No selection of the best horizon or rate. Use the ordinary next-symbol probe and a second independently seeded walk as a measurement check, plus the fixed-pair map decoder at 200. The new walk uses seed 8,100,000 + 100 × world index + training seed and the original 32-step scoring resets.

The primary comparison at update 65 asks whether post-moment scaling relative to ordinary logits gains more with shared row distances than with free updates. In the shared policy three arms (ordinary, scaled and shuffled) receive the minimum proposed distance per row on every update and otherwise follow their own finite directions. This is a coupled three-arm procedure. The earlier study used four arms including a one-step pulse. Report the signed effects of both comparisons as well as their difference. Positive predictive gain denotes lower independent loss. Check the ranking separately per track. At 200 report how often the signs persist and compare map recovery. Signed roots, crossing veto, shuffled scaling and two new local rules are secondary controls.

The local rule uses only the learner's own current state and logit Adam moments. Form the ordinary logit proposal, rescale that same direction after moment estimation, and transfer the ordinary distance to the rescaled probability-space direction row by row. Limit extrapolation at the first simplex face with a relative safety margin. The sham applies the same operations with factors shuffled inside the row. Keep the cap shortfall visible. These treatments use logit moments and probability-space interpolation or extrapolation. They do not require an external teacher.

Averages weight paired seeds equally inside each world and worlds equally within a track. Fifteen or more related measurements of a trajectory cannot increase the number of worlds. Show family heterogeneity, withheld-origin sensitivity, complete sign counts and redistribution of distance. The same seed labels recur by design. Treat any resampling bands as design sensitivity. No efficacy claim about 2,000 updates or held-out worlds follows from these results.

## Outcomes from all 120 cases

The ten arms produced 1,200 training paths with two readings per path. The complete [observations](../data/transfer/observations.csv) are grouped in the [paired results](../data/transfer/summary.csv). The [analysis guide](transfer_statistics.md) defines all estimands. The [additional selection tests](stress.md) are retrospective.

At update 65 the ranking of rescaled and ordinary logits reversed on every world and both walks. Both learners lost against their own free policy. Measuring the performance of the changed baseline explains why the within-policy gain looks encouraging even when imposing sharing is harmful.

| First walk, mbit per transition at update 65 | Symbols | Visual codes |
|---|---:|---:|
| Rescaled vs ordinary, free movement | −93.89 | −154.21 |
| Rescaled vs ordinary, shared movement | +51.97 | +54.82 |
| Difference in relative gains | +145.86 | +209.03 |
| Effect of sharing on ordinary logits | −146.99 | −212.01 |
| Effect of sharing on rescaled logits | −1.14 | −2.98 |
| Shared rescaling vs free ordinary logits | −95.02 | −157.19 |

Positive means the first learner predicts better. The last row is the appropriate comparison if choosing between shared rescaling and leaving ordinary logits free. The three-way constraint changes both paths and future gradients. It cannot identify the independent contribution of direction. Each layout has five training seeds, paired by label and averaged before pooling. The interaction survives omission of the original layout (+153.72 and +209.12). Omitting graphs reduces the symbolic mean to +61.07. The smallest adjusted exploratory reference probability is 0.06348. Even the two primary adjusted values of 0.00098 rely on independence of layout signs. Three family-level signs would have a two-sided resolution of only 0.25.

### What happens later?

At update 200 the first walk shows the reversal in 10 of 12 symbolic and 12 of 12 visual layouts. On the second walk the counts are 11 and 11. Shared rescaling still loses against free ordinary logits by 30.77 and 64.24 mbit on the first walk. Restoration improves prediction by 141.56 and 170.70 mbit at 65, then loses by 8.98 and 39.14 at 200. It trails its shuffled control by 14.69 and 46.40 mbit at 200. A changing advantage across two discrete checkpoints says little about its exact duration.

For a row with n valid entries, logits use the ordinary bias-corrected Adam direction d. Subtract the probability-weighted mean of d, then multiply each coordinate by 1 / sqrt(clip(n p, 1/16, 16)). The shuffled control permutes these factors within the row. At the same step and row dimensions it reuses the same permutation schedule across seeds. Training replicates do not measure variability across new schedules. Restoration rescales the resulting probability chord to match the current unscaled proposal in total variation, subject to positivity. At 65 the cap discards 0.142% and 0.168% of requested movement. The realized paths are 1.098 and 1.125 times those of free logits. This rule restores a local request rather than another trajectory’s distances.

### Recovery and observability

At update 200 vetoing root-coordinate sign crossings improves true successor mass by 3.75 and 3.13 percentage points relative to free roots. Top-choice accuracy changes by −3.22 and −1.84 points. The veto resets the crossing coordinate before normalization. It changes total travel and the rest of the probability row. An isolated sign-bit effect cannot be read from this comparison.

Both large mazes have incomplete fixed-pair coverage, 99.375% for five symbols and 74.375% for ten. A missing prediction contributes zero. One visual code in graph-160-10-0 groups 38 poses into 32 clones. Each target pose has three incoming transitions. At least 6 × 3 out of 480 targets have no available clone, capping both map scores at 96.25%. Removing this graph alone changes the visual root advantage over logits from +49.41 to +47.57 mass points. Excluding both mazes and that visual graph leaves 10 symbolic and 9 visual layouts. The mass ranking reverses on every remaining layout. The respective gains in relative performance are +9.52 and +12.11 points. These are diagnostic exclusions. The main analysis keeps every planned layout.

## Verification

```sh
uv run python scripts/check_transfer.py ../MIRAGE-evidence-rc4/evidence/transfer
uv run python scripts/summarize_transfer.py data/transfer/observations.csv output/transfer --regenerate-inputs
uv run python scripts/transfer.py runs/transfer --workers 4
```

The first command verifies the released bytes and recomputes the input streams. It requires the unpacked evidence directory and the separate endpoints folder. The earlier RC3 receipt format remains inspectable with its matching files. The second rebuilds the seven analysis tables from versioned observations. The third is a fresh training run in a new directory. Use the same platform and toolchain for byte comparisons. The [manifest](../data/transfer/manifest.json) binds the training source, frozen engine, encoder and roster. The 30 free 65-step overlaps with the earlier direction study differ by less than 2 × 10⁻¹⁵ in both loss and path length. At 200 a separate forward evaluator checked first-walk loss to 10⁻¹⁰. Each case receipt contains hashes of its ten endpoint matrices. The separate endpoint ZIP retains these matrices. Extract its endpoints folder alongside the results for a full RC4 rerun check, or use the ZIP directly with the scoring supplement. The 120 supplemental cases contribute no rows to the qualification ledger.
