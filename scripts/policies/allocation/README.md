# Allocating the same movement in a different way

Independent post hoc diagnostic for MIRAGE RC3, local revision `7ce1763e2c60670ec689428e33467859d3422921`. This extension reuses the 12 development layouts, frozen encoder and five training seeds per observation track. It does not add observations to the held-out campaign.

## What changes?

The release compares ordinary logits, rescaled logits and shuffled rescaling. Once per training update, all three compute a finite probability proposal. All three then travel the smallest proposed total variation (TV) in each row. In the original free runs ordinary logits lead rescaled logits at update 65. In the coupled procedure rescaled logits lead. That ranking could depend on the distribution of the movement among rows, its total amount, the third learner or the update directions.

We kept the same 2,000-step schedule and measured prediction at update 65. The first three trajectories exactly repeat that three-way comparison. Two additional trajectories use the same rule but remove the shuffled learner from the minimum. The sixth learner is ordinary logit Adam. At every update this learner computes its own proposal at its current state. For each row let its proposed TV be dᵢ and the original three-way minimum be cᵢ. The learner spends dᵢ × min(1, Σcᵢ / Σdᵢ) along its own finite probability chord. This keeps the three-way total at each update whenever feasible and preserves the learner’s current relative requests. The extra learner never feeds back into any of the other five. It requires access to the three-way path.

The shared rescaled trajectory is unchanged in the proportional comparison. Only the ordinary comparator changes. Both logit implementations use probability-chord interpolation, with the same reference path for the total TV. Each recomputes gradients and moments along its own trajectory. This is an intervention on a row-allocation policy. Its effect includes subsequent changes of state and optimizer history. It cannot isolate an instantaneous direction or imply that the new policy will win as a standalone optimizer. The two-way procedure recomputes both paths from the start. Its effect measures the consequence of including the shuffled competitor when setting the shared budget.

## Results

Positive gain means rescaling has lower prediction loss in thousandths of a bit per transition (mbit). Each case uses equal weight within its group. The comparator in the “proportional” column is ordinary logits spending its own requested row shares. The rescaled arm continues to use the original three-way rule. “Pair wins” counts layout × training-seed combinations favoring rescaling under this new comparison. Neither walk supplies another training replicate.

| Observation and layout | Three-way | Proportional | Pair wins | Second walk, three-way | Second walk, proportional | Pair wins |
|---|---:|---:|---:|---:|---:|---:|
| Symbols, rooms and mazes | +7.68 | −11.75 | 0/40 | +7.04 | −12.38 | 0/40 |
| Symbols, graphs | +140.56 | +149.30 | 20/20 | +140.47 | +148.35 | 20/20 |
| Symbols, pooled | +51.97 | +41.93 | 20/60 | +51.52 | +41.19 | 20/60 |
| Visual codes, rooms and mazes | +37.82 | +30.40 | 40/40 | +38.09 | +30.08 | 40/40 |
| Visual codes, graphs | +88.82 | +79.90 | 20/20 | +90.01 | +84.93 | 20/20 |
| Visual codes, pooled | +54.82 | +46.90 | 60/60 | +55.40 | +47.05 | 60/60 |

On the symbolic grids the comparator improved by 19.43 mbit on the primary walk, enough to reverse the result for every run. Four high-magnitude graph layouts pull the pooled gain in the opposite direction from the other eight symbolic layouts. The same pattern does not appear on visual codes. Removing the shuffled arm changes the prediction contrast by at most 0.0097 mbit across all 240 paired readings. The rescaled learner sets the row minimum in 93.54% of symbolic and 95.70% of visual row-update opportunities, averaging case fractions equally. Ties go to ordinary logits first, then rescaled logits, then shuffled logits. These counts alone cannot identify the source of the loss differences.

This analysis was motivated by the published reversal. A first look used seed zero in the small, five-symbol development room and graph. The full panel includes those pilot cases once each. The grids-versus-graphs contrast followed inspection. There is no preregistered test, new independent sample, or evidence about later training.

## Numerical audit

The two evaluation walks use the release’s seeds, 8,192 transitions apiece and resets every 32 steps. All 720 restored loss readings from the three original coupled arms matched their archived floating-point values exactly. We verified the path length of each against the archived value. Every measured step checks the realized mean row TV of the proportional and original ordinary learner, including when the proposed total could have been too small. The maximum difference was 5.38 × 10⁻¹⁷. No case was unmatched at tolerance 10⁻¹⁰. Clamping at one avoids extrapolation. The verification script rejects any case with a step discrepancy or cumulative positive shortfall above tolerance. This check measures actual movement. It does not imply equality of the per-row allocations.

- `all_cases.csv` contains 120 cases measured twice, with actual losses, the two comparisons, movement, frequency of setting the row minimum and discrepancy diagnostics. Free-arm references come from the release. The six coupled or counterfactual endpoints were recomputed.
- `by_group.csv` contains equal-weight summary results across all layouts, each family, the eight grids and each individual layout. `allocation_gain_logit_mbit` is the decrease in ordinary-logit loss when switching to proportional allocation. `baseline_cost_total_mbit` is the entire change in ordinary-logit loss from free to shared, including both amount and allocation.
- `verify_policy.py` checks the released observations digest, panel identity, matching errors, signs, numerical contrasts and summary arithmetic. It cannot authenticate counterfactual endpoints without rerunning training.
- `policy.cpp` is the numerical loop. `run_all.py` uses RC3’s compiler options, serialized inputs, evaluation walks, observation encoder, filter and optimizer. For convenience only, each isolated case stores its encoded seed-specific inputs as in0.dat and test0.dat. The bytes retain the requested seed.

## Reproduce

Run from the source checkout with the released Python environment and a C++17 compiler. Use the path to this diagnostic folder as D. The final command will create the summary in the new output directory. The released engine, sensory data and script outputs must be isolated from unrelated revisions.

```sh
export D=scripts/policies/allocation
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python "$D/verify_policy.py" --path data/policies/allocation
python "$D/run_all.py" --output output/proportional
python "$D/verify_policy.py" --path output/proportional
cmp data/policies/allocation/all_cases.csv output/proportional/all_cases.csv
```

The three optional `--batch 1`, `--batch 2` and `--batch 3` runs can instead write to one fresh directory, followed by `verify_policy.py --batches --path output/proportional`. The archived result used Apple Silicon and Apple Clang. Floating arithmetic can vary on other machines. The scripts require 10⁻¹⁰ agreement of the three reference learners before accepting new results. Byte comparison requires closer platform agreement.
