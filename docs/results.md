# Does rescaling Adam’s direction recover the map?

## Development evidence from one room

All comparisons use the same 80-pose room, the same training walks and five matched initial seeds per observation track. We selected this room to reproduce a failed exchange test. The room is part of the development set. It contributes no observations to the held-out estimator.

The score is the probability mass assigned to the true successor, averaged uniformly over 240 pose–action pairs. It counts uncovered pairs as zero. The earlier 14.37-point replay gap used a different score, active-clone recovery.

## Within-seed comparisons

Entries give the mean difference in percentage points and the number of positive seed differences. Positive favors the first method. L denotes logits, R denotes roots. For the two-letter policies, the first letter selects movement allocation and the second selects direction.

| Contrast | Symbolic | Visual codes |
| --- | ---: | ---: |
| Signed roots − logits | +53.21 (5/5) | +25.94 (5/5) |
| Movement-matched roots − logits | +53.57 (5/5) | +25.93 (5/5) |
| Rescaled − logits | -17.17 (0/5) | -8.55 (0/5) |
| Matched rescaling − logits | -20.72 (0/5) | -11.37 (0/5) |
| Rescaled − shuffled | -18.70 (0/5) | -7.78 (0/5) |
| Matched rescaling − matched shuffle | -22.68 (0/5) | -10.79 (0/5) |
| Logit allocation, root direction − LL | +45.59 (5/5) | +24.99 (5/5) |
| Root allocation, logit direction − LL | -13.67 (0/5) | -10.59 (0/5) |
| Root direction at root allocation | +57.33 (5/5) | +35.67 (5/5) |
| Root allocation at root direction | -1.93 (2/5) | +0.09 (5/5) |
| Live allocation − direct replay | +42.07 (5/5) | +21.63 (5/5) |
| Joint reassignment − direct replay | +41.52 (5/5) | +22.31 (5/5) |
| Joint reassignment − live allocation | -0.55 (2/5) | +0.68 (2/5) |

## Individual runs

Correct successor mass at update 2,000, in percent.

| Track | Seed | Logits | Scaled | Matched | Matched shuffle | Roots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Symbolic | 0 | 41.97 | 25.33 | 21.74 | 49.38 | 99.98 |
| Symbolic | 1 | 46.83 | 27.27 | 22.50 | 50.77 | 88.28 |
| Symbolic | 2 | 45.05 | 30.29 | 25.17 | 45.17 | 99.97 |
| Symbolic | 3 | 39.40 | 22.59 | 19.83 | 38.74 | 99.98 |
| Symbolic | 4 | 43.84 | 25.80 | 24.25 | 42.83 | 94.95 |
| Visual | 0 | 73.24 | 68.24 | 63.36 | 73.75 | 99.98 |
| Visual | 1 | 76.78 | 67.51 | 65.77 | 73.87 | 99.98 |
| Visual | 2 | 68.42 | 63.05 | 62.30 | 66.61 | 99.98 |
| Visual | 3 | 75.30 | 62.82 | 60.73 | 75.03 | 99.98 |
| Visual | 4 | 76.46 | 65.82 | 61.19 | 78.06 | 99.98 |

The largest run-level mean absolute difference from the requested mean row displacement among the three matched arms was 2.42e-09. This aggregate check does not establish row-by-row agreement. All ten unit-scale, donor and self-playback checks matched their respective reference transition hashes for each control.

Symbolic rescaling minus logits ranged from -19.56 to -14.76 points. Dropping one training seed at a time placed the mean between -17.77 and -16.57 points.

Visual rescaling minus logits ranged from -12.49 to -5.00 points. Dropping one training seed at a time placed the mean between -9.44 and -7.57 points.

## Local direction and allocation

The following table holds the pre-update state, minibatch and common budget fixed. It averages warm-history immediate effects equally over seven checkpoints within each seed and then over five seeds, separately for each teacher. Values are reductions in predictive loss in thousandths of a bit per prediction. Positive favors the root component. Allocation and direction sum to the total before rounding.

| Track | Teacher | Allocation | Direction | Interaction | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| Symbolic | L | +0.3049 | +0.2328 | -0.0541 | +0.5377 |
| Symbolic | R | +0.3179 | +0.1022 | -0.0616 | +0.4200 |
| Visual | L | +0.3043 | +0.5651 | -0.1118 | +0.8694 |
| Visual | R | +0.2532 | +0.2008 | -0.0873 | +0.4540 |

The endpoint comparisons follow diverging learner trajectories. They cannot by themselves identify the better direction at a common state. The checkpoint comparison is a local intervention on a feasible shared budget, which may be smaller than the teacher’s proposal.

## Same movement in every row

Here all five proposals start from the logit teacher. Every comparison fixes the amount moved in each row. The value is the loss of the logit proposal minus the loss of the indicated direction in thousandths of a bit per prediction. A positive value favors the alternative. An estimate requires all 35 checkpoint–seed combinations.

| Track | Direction | Measured | Gain |
| --- | --- | ---: | ---: |
| Symbolic | post | 35 | +0.1411 |
| Symbolic | post_shuffle | 35 | -0.0025 |
| Symbolic | sqrt_signal_logit | 35 | +0.0160 |
| Symbolic | root | 35 | -1.3642 |
| Visual | post | 35 | +0.3882 |
| Visual | post_shuffle | 35 | -0.0236 |
| Visual | sqrt_signal_logit | 35 | +0.0504 |
| Visual | root | 35 | -4.1404 |

## The ranking reverses at the endpoint

Here the same independent 8,192-transition probe is scored in the same units using the fully trained models. Each loss resets the filter every 32 transitions. Positive values favor the alternative over ordinary logits. The two contrasts differ in state, optimizer history and treatment duration.

| Track | Learner | Gain at update 2,000 | Positive seeds |
| --- | --- | ---: | ---: |
| Symbolic | post | -91.3596 | 0/5 |
| Symbolic | root | +137.8163 | 5/5 |
| Visual | post | -65.8757 | 0/5 |
| Visual | root | +116.0702 | 5/5 |

The immediate gain from rescaling does not establish a training benefit. Likewise, a native-rate root proposal on a logit trajectory does not represent a trained signed-root model. The [follow-up experiment](direction.md) varies the teacher and proposal rate at fixed row movement, then measures persistence over 16 more updates.

## Exchange eligibility

| Track | Measured | Blocked | No candidates | Equal budgets | Scheduled |
| --- | ---: | ---: | ---: | ---: | ---: |
| Symbolic | 119 | 1 | 0 | 0 | 120 |
| Visual | 111 | 9 | 0 | 0 | 120 |

Each track schedules five seeds, two teachers, six checkpoints and two pair orderings. Only a change in allocation has a measurable exchange effect. Infeasibility can depend on the learned state. A mean over feasible exchanges can therefore describe a different population from the full schedule.

## Scope

This is one room. Five training seeds do not supply five independent layouts. Visual codes can separate or merge underlying symbols and change the available information. A difference across tracks cannot identify the effect of pixels alone. No unmeasured effect is filled with zero. See the [analysis rules](statistics.md), [checkpoint formulas](diagnostics.md) and [recovery evidence](recovery.md).
