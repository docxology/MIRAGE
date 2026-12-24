# How much can the observations reveal?

A visual code can distinguish two headings in the same room by the doorway in view. It can also give the same code to different surfaces. Before attributing any difference between tracks to optimization, we asked how well an observer that already knows the world could locate itself.

**The visual advantage depends on the environment.** With every four-action sequence given equal weight, a known-map observer gained 25.44 percentage points in rooms and 24.48 in mazes. It lost 0.58 in graphs. These results describe the twelve development layouts only. Neither learner training nor held-out layouts enter this calculation.

## Every four-action sequence

The entries are percentages of correctly inferred current poses under optimal single-guess decoding. They average all possible starts and all 81 four-action sequences exactly for each assignment. Layouts have equal weight. The shuffle column additionally averages 64 sampled assignments per world.

| Family | Symbols | Frozen visual codes | Whole-frame shuffle | Full RGB |
| --- | ---: | ---: | ---: | ---: |
| Rooms | 46.07 | 71.51 | 81.77 | 100.00 |
| Mazes | 39.44 | 63.91 | 72.28 | 97.17 |
| Graphs | 98.91 | 98.33 | 99.41 | 100.00 |
| All | 61.47 | 77.92 | 84.49 | 99.05 |

Full RGB uses equality of the complete rendered frame. It can exploit small differences without learning features. The displayed room value rounds up from below 100%. This oracle gives a ceiling for deterministic per-frame encodings under this prior, map and observation history. Its task and assumptions differ from learned localization and map recovery.

### Can the gains be attributed to the placement of visual codes?

We kept the number of poses carrying each original symbol and visual code combination exactly fixed. Within a world, we grouped identical RGB frames together. We permuted codes among groups with the same original symbol and number of poses. A group could retain its original code. This preserves the entire contingency table and ensures identical images receive identical output labels.

- At four actions, **767 of 768** shuffled assignments allowed higher accuracy than the frozen codes. The average difference was 6.57 points. A single assignment in `maze-80-10-0` scored lower.
- At one action, all 768 assignments scored higher. The same assignments were tested at both horizons.
- A less restrictive shuffle, exchanging codes between individual poses with the same symbol, reached 85.09% at four actions. This check can give identical frames different codes. The whole-frame shuffle avoids that shortcut.

The permutations are synthetic, world-specific lookup tables. They assume stable arbitrary labels and knowledge of the reassigned map. A code that preserves spatial regularities can have neighboring histories that are harder to distinguish. The results do not establish that an encoder trained to generalize across worlds should randomize its output. The 768 assignments reuse twelve layouts and are not independent replications of an experiment on new worlds.

## A longer history with the paired probe actions

Here we integrate over all possible starts but sample action sequences from the benchmark's primary scoring walks. For every development world and each of five seed labels, we divide its 8,192 actions into 256 nonoverlapping windows of 32. Both tracks use the same action windows. At the start of each window the observer uses a new uniform prior over poses. The original probe's realized pose and label sequence are never supplied. This design estimates average ambiguity, not the performance of a decoder on the realized starts.

| Actions | Symbols % | Codes % | Difference, pp | Symbols, bits | Codes, bits | Actions only % |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 7.03 | 8.75 | +1.72 | 4.000 | 3.763 | 0.94 |
| 1 | 25.89 | 30.98 | +5.09 | 2.727 | 2.149 | 1.15 |
| 2 | 44.42 | 54.84 | +10.42 | 1.997 | 1.283 | 1.35 |
| 4 | 61.32 | 77.84 | +16.52 | 1.328 | 0.605 | 1.88 |
| 8 | 77.11 | 90.67 | +13.56 | 0.694 | 0.236 | 3.01 |
| 16 | 91.44 | 97.09 | +5.65 | 0.226 | 0.069 | 5.07 |
| 32 | 98.30 | 99.34 | +1.04 | 0.039 | 0.015 | 7.92 |

The bit columns are expected remaining uncertainty about the current pose. The actions-only baseline knows the transition map and receives no observations. Differences are computed before rounding. The four-action entries use sampled action windows here, so they differ slightly from the exhaustive calculation above.

On `graph-80-10-0`, the visual track reduced one-action accuracy by 30.61 points. On `graph-160-10-0` it reduced accuracy by 25.96. Both graphs have ten original labels and eight occupied visual codes. In contrast, visual codes improved one-action accuracy in both five-symbol graphs. At 32 actions both observation tracks reached 100% on the sampled graph windows.

## What the observer computes

For an action prefix of length $t$, roll all $N$ possible start poses forward deterministically. Include the observation at time zero and each observation after an action. Group starts by their complete history $h$ and count how many end at each current pose $x$. Denote these counts by $n_{hx}$ and the group size by $n_h$. Uniformly weighted starts give posterior probability $n_{hx}/n_h$. When several starts arrive at the same pose, they contribute separate votes. The expected top-choice accuracy and remaining entropy are

$$
A_t=\frac{1}{N}\sum_h\max_x n_{hx},
\qquad
H_t=\frac{\sum_h n_h\log_2 n_h-\sum_{h,x}n_{hx}\log_2 n_{hx}}{N}.
$$

The unique mass counts all starts whose group has exactly one possible current pose. Starting-pose accuracy instead counts distinct histories divided by $N$. These differ if motion merges possible origins. The actions-only observer pools the starts into a single history. At 32 actions it locates 12.91% of room poses on average but remains at chance on graphs because their actions permute the poses.

Every pose has its own future-equivalence class on both tracks of all twelve layouts. For each pair of poses, some action sequence can separate the two. A short random sequence need not be that sequence. Every symbolic label is split across multiple visual codes, and each layout also has visual codes that merge original labels. In the visual version of `graph-160-10-0`, summing occupancy above 32 poses per code gives six excess poses. A one-to-one encoding with 32 clones per code is impossible there. This capacity constraint counts poses and does not impose a numerical ceiling on softer decoders.

## Reproduce and inspect

From the project root run the following commands with the locked environment.

```sh
uv run python scripts/observability.py output/observability
uv run python -m pytest -q tests/test_observability.py
```

The [observer script](../scripts/observability.py) checks the [frozen encoder](../data/transfer/encoder.npz) and the development roster. It uses the same primary walk seeds as the [transfer protocol](transfer.md). For the controls, draw indices 0 through 63 use a deterministic stream keyed by 20261215, world index and draw, with a separate stream for identical-frame assignments.

- [Structure](../data/observability/structure.csv) records symbol counts, equivalence, capacity and split/merge diagnostics. Merge and split counts apply to the visual rows.
- [Seed summaries](../data/observability/seeds.csv) include digests of the actions and the original paired scoring input. [World estimates](../data/observability/worlds.csv), [track contrasts](../data/observability/pairs.csv) and [equal-weight means](../data/observability/summary.csv) preserve the observation and action units.
- [Whole-frame control](../data/observability/image_placement.csv) and [individual assignments](../data/observability/image_shuffles.csv) preserve the stricter constraint. The [pose control](../data/observability/placement.csv) and [its draws](../data/observability/shuffles.csv) use only symbol membership.
