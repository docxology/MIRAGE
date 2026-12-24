# Matching two optimizers by total movement

This follow-up asks whether the ranking of ordinary and rescaled logit Adam depends on matching the distance traveled by **every row**. It reuses MIRAGE RC3 at `7ce1763e2c60670ec689428e33467859d3422921`. The analysis arose after observing the early reversal and testing a one-sided change to ordinary logits. It is exploratory and covers all 12 development layouts, both frozen observation tracks and five training seeds. Both walks evaluate the same fitted models.

## Design

The two learners start from the same probabilities, walk and minibatch schedule. They keep separate states, including Adam moments. Each proposes an update at its own current state. The rescaled learner changes the direction after Adam has computed its moments. At each update the proposed distance for each row is half the sum of absolute changes in that row's transition probabilities.

1. Sum the proposed row distances separately for each learner.
2. Take the smaller of the two sums as the common budget.
3. For each learner, divide this budget by its own sum and use that fraction along every proposed probability chord. The native optimizer commits the result and returns to logit coordinates.

The two learners need only each other's proposed total. Neither uses the original shared trajectory, a shuffled arm or later steps. Relative row shares can differ between the learners. The minimum guarantees a feasible target whenever both sums are positive. Training fails on a nonpositive or infeasible budget. We retained the 2,000-update schedule but trained to 200 and measured at updates 65 and 200.

The release supplies two references. Free training uses the original unrestricted proposals. The three-way comparison applies the minimum separately in each row across ordinary, rescaled and shuffled logits. Switching from that reference to the new pair can change the total as well as the allocation of movement. The separately archived one-sided test holds the reference total fixed at update 65 and at all earlier updates.

## Findings

Gain is 1,000 times ordinary loss minus rescaled loss, in thousandths of a bit per transition. Positive values favor rescaling. The first three gain columns use the primary walk. The second walk evaluates the same pair again. Each layout contributes five equally weighted paired seeds. Wins count layout and seed combinations favoring rescaling in the two-learner experiment.

| Track and layouts | Update | Free | Three-way | Pair | Wins | Pair on second walk | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| Symbols, rooms and mazes | 65 | −53.39 | +7.68 | −12.50 | 0/40 | −13.08 | 0/40 |
| Symbols, graphs | 65 | −174.88 | +140.56 | +149.65 | 20/20 | +148.69 | 20/20 |
| Symbols, pooled | 65 | −93.89 | +51.97 | +41.55 | 20/60 | +40.85 | 20/60 |
| Visual codes, pooled | 65 | −154.21 | +54.82 | +46.79 | 60/60 | +47.00 | 60/60 |
| Symbols, rooms and mazes | 200 | −23.36 | +14.98 | +9.67 | 32/40 | +8.60 | 32/40 |
| Symbols, graphs | 200 | +3.30 | +332.29 | +380.73 | 20/20 | +379.65 | 20/20 |
| Symbols, pooled | 200 | −14.48 | +120.75 | +133.35 | 52/60 | +132.28 | 52/60 |
| Visual codes, pooled | 200 | −33.01 | +125.61 | +142.17 | 60/60 | +143.75 | 60/60 |

The rescaled proposal set the smaller budget in **all 24,000 updates**. The rule therefore shortened ordinary updates exclusively. Measured loss for the rescaled arm agreed with free training to within 1.56 × 10⁻¹⁵ bits across 480 readings. Ordinary training improved over its free counterpart in only three readings. Thus the ranking change from free training can be attributed numerically to the changed ordinary trajectory. This design tests performance under a distance constraint imposed by the slower learner. It does not identify an intrinsic direction advantage, show a standalone optimizer improvement, or address map recovery.

At 65 updates the four graph layouts determine the sign of the pooled symbolic gain. Every paired seed on the eight symbolic grid layouts favors ordinary logits under the new rule. By 200 updates rescaling leads on 32 of those 40 pairs on both walks. The primary walk favors rescaling on average in each of the eight grids, the second in seven of eight. Two checkpoints do not locate a crossover time. These layouts were selected for development and the groups were examined post hoc. Results do not estimate effects on unseen layouts or later training.

## Numerical checks and data

- `bilateral.cpp` measures both proposed and realized distance. It checks each arm against the current target and the other learner at every step. The worst absolute error in mean row distance was 5.21 × 10⁻¹⁷ or less. The worst single-row error against its own scaled target was below 9.72 × 10⁻¹⁷. All cases passed the 10⁻¹⁰ threshold.
- `run_bilateral.py` regenerates the release inputs and both walks. It verifies their SHA-256 digests against all five reference arms at both horizons. The native dimensions are checked against the alphabet, 96 rows per symbol and the exact number of initially supported transition entries. For each of 480 endpoint matrices it checks shape, finiteness, nonnegativity, support and row normalization. A separate dense NumPy forward filter scores 8,192 transitions per walk, restarting uniformly across 32 clones every 32 transitions. Maximum discrepancy from the native score was below 1.74 × 10⁻¹⁴ bits per transition.
- `measurements.csv` has one row per case and horizon. Distance columns accumulate the mean row total variation over updates. The 65-update prefixes are included in the 200-update rows. The learner named in `post_limited_steps` or `logit_limited_steps` sets the smaller budget. The file retains matrix hashes and maximum errors. Rechecking the matrices requires refitting.
- `analyze.py` checks the reference file digest, full panel, input digests, dimensions, cumulative budgets, binding counts and loss arithmetic. It recomputes `paired.csv` with 480 comparisons and `summary.csv` with 136 summaries. A positive gain against free or shared training means that same learner's loss decreased under the new rule. Per-layout and pooled summaries overlap.

## Reproduction

Run from the MIRAGE RC3 source root with its Python environment. Set D to this folder. The first Python command checks the archived analysis without fitting. The remaining commands rerun the experiment in a fresh output directory.

```sh
export D=scripts/policies/bilateral
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python "$D/analyze.py" --directory data/policies/bilateral
mkdir -p output/check-bilateral
python "$D/run_bilateral.py" --workers 3 --out output/check-bilateral/measurements.csv
python "$D/analyze.py" --directory output/check-bilateral
cmp data/policies/bilateral/measurements.csv output/check-bilateral/measurements.csv
```

The runner uses clang++ by default or the C++17 compiler named in CXX. Original execution used Apple Silicon and Apple Clang. Byte comparison is sensitive to hardware, library and compiler differences.
