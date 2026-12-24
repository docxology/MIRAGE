# When better directions lose

## A controlled test of post-Adam rescaling

In one 80-pose room, rescaling Adam’s logit update after moment estimation **hurt prediction over 65 updates** when each learner chose its own movement. Giving every branch the same distance in each row reversed that ranking on both observation tracks. All five seed averages agreed in each comparison.

The starting checkpoint came from either ordinary logits (L) or rescaled logits (P). The outcome is the reduction in independent predictive loss relative to ordinary logits in the same condition. **Positive means better prediction.** Units throughout are thousandths of a bit per transition, abbreviated mbit.

<!-- dose-figure -->

| Track | Path | Free, 65 | Shared, 65 | Shared, pulse | TV kept |
| --- | --- | ---: | ---: | ---: | ---: |
| Symbolic | L | −13.27 | +4.46 | +0.14 | 55.5% |
| Symbolic | P | −18.48 | +3.08 | +0.10 | 53.7% |
| Visual | L | −50.94 | +17.13 | +0.64 | 52.0% |
| Visual | P | −73.62 | +13.46 | +0.54 | 52.2% |

The pulse rescales the first update only. The other rescaled arms repeat the treatment. The shared condition shortens every row to the smallest feasible distance among ordinary, pulse, sustained and shuffled proposals at each step. TV kept is the ratio of summed path lengths under shared and free ordinary logits, measured in total variation.

## Why this matters

The free and shared arms use different amounts and allocations. The shared policy also couples the learners as their states diverge. Its effect is conditional on all four proposals. A positive result under this policy does not by itself justify deploying rescaling as a standalone optimizer.

<!-- page -->

# Separating three effects

## What changes in a single update?

At a common checkpoint we formed the ordinary and rescaled proposals from identical data, probabilities and Adam moments. We crossed three binary choices to create eight updates.

1. **Amount** changes total movement under a fixed allocation rule with capacity limits.
2. **Allocation** sets the requested share for each row.
3. **Direction** determines which probabilities gain or lose mass within each row.

| Track | Path | Amount | Allocation | Direction | Joint | Free |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Symbolic | L | −2.541 | −0.780 | +0.228 | −3.094 | −3.157 |
| Symbolic | P | −3.590 | −1.089 | +0.239 | −4.440 | −4.495 |
| Visual | L | −7.987 | −0.102 | +0.671 | −7.418 | −7.442 |
| Visual | P | −11.027 | −0.230 | +0.584 | −10.673 | −10.683 |

Each of the three component columns averages the marginal effect of a change over all six orders of introducing the three components. The components sum to the joint gain before rounding. This allocation of interactions is a convention. It does not make the three components independent causes.

## The rescaled update moves less

The rescaled proposal moved only **38% to 48%** as far as ordinary logits in the first step, using the ratio of summed distances within each track and path. Shuffling the same factors increased movement to **3.37 to 3.58 times** the ordinary distance. An unadjusted shuffle changes the scale of the update as well as the assignment of factors.

All five seed means on each path favored the new direction. Under the capacity rule, the smaller total and changed allocation both worked against it. This helps explain the immediate reversal. Even after matching mean movement for 2,000 updates, rescaling lost 20.72 points of correct successor mass on the symbolic track and 11.37 on the visual track.

## How close are the hybrids?

We used the same feasible row capacities for both directions. Where a row could not accept its requested allocation, we redistributed the excess proportionally among unsaturated rows. Hybrid directions may extend beyond their original proposal while remaining on the simplex.

All 1,120 branches reached the requested total. Changing it also changed realized shares at 77 of 140 starting states. Adjustments reached 1.91% in total variation. The largest gap between the joint effect and the unconstrained comparison (Free) was 0.413 mbit.

**Sensitivity to capacity.** Among the 63 states with no share adjustment above 1e−10, all four conditional averages still favored the rescaled direction and penalized the smaller total. Allocation changed sign on both L paths. This selected subset is diagnostic. Evidence for a general allocation penalty is weaker.

<!-- page -->

# A step can change direction

## Square-root proposals at the same distance

A finite step in root coordinates produces a curved path in probability space. We measured its direction by joining the starting and proposed probabilities. Shortening that line to a common distance controls movement but retains the effect of the original step size on direction.

| Track | Path | Native | Half | Calibrated | Double | Rescaled |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Symbolic | L | −1.325 | +0.219 | +0.158 | +0.007 | +0.135 |
| Symbolic | P | −1.520 | +0.183 | +0.133 | +0.000 | +0.142 |
| Visual | L | −4.093 | +0.523 | +0.303 | −0.159 | +0.383 |
| Visual | P | −4.314 | +0.448 | +0.283 | −0.086 | +0.335 |

The native root rate is 0.6 times the cosine schedule. The calibrated rate matches the total proposed movement of ordinary logits. Half and double multiply that calibrated rate. Seven directions, including a shuffled control, share the smallest feasible movement in each row. Mean retained fractions range from 32.9% to 38.6% of the logit proposal across the four rows of this table.

## Does crossing zero matter?

In a separate seven-way comparison we changed only the rule at the boundary before row normalization. We kept proposal rates fixed within each triplet. Each column shows immediate gain over ordinary logits under this second common budget.

| Track | Path | Native | Guard | Veto | Calibrated | Guard | Veto |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Symbolic | L | −3.53 | +1.43 | +1.30 | +0.24 | +0.72 | +0.72 |
| Symbolic | P | −4.16 | +1.36 | +1.23 | +0.24 | +0.68 | +0.69 |
| Visual | L | −9.40 | +2.70 | +2.28 | +0.64 | +1.76 | +1.75 |
| Visual | P | −10.70 | +2.13 | +1.72 | +0.59 | +1.57 | +1.56 |

Veto restores a crossing coordinate before normalization. Guard floors it at 1% of its starting magnitude, with an absolute floor of 1e−30, and can also change small positive proposals. Both interventions reversed the average native-rate loss. These comparisons identify a cost of the proposed crossing rule on these paths. They cannot establish the value of retaining signed coordinates or signed momentum over a full run.

<!-- page -->

# Timing and scope

## Early checkpoints dominate the native-rate loss

<!-- timing-figure -->

| Track | Path | All | Exclude step 0 | Steps 200–1,500 | After 16 more |
| --- | --- | ---: | ---: | ---: | ---: |
| Symbolic | L | −1.325 | −0.522 | +0.082 | +0.156 |
| Symbolic | P | −1.520 | −0.750 | +0.296 | +0.041 |
| Visual | L | −4.093 | −2.668 | −0.453 | +0.064 |
| Visual | P | −4.314 | −2.925 | +0.150 | −0.200 |

Native-rate root gains in the seven-direction study remain negative on average when initialization is removed. The exploratory late window changes sign in three of four comparisons. The final column uses all checkpoints, followed by 16 ordinary logit updates with shared starting moments and the same sequence of training windows. The learners then recompute their own gradients.

## Limits on the causal claim

Both paths begin at the same initialization. The root direction uses positive square roots and a running estimate of root moments along each all-logit path. A change of path changes probabilities, moment history and the feasible budget together. No path contrast isolates optimizer memory alone.

All results are exploratory. We followed up a reversal seen in one development room, using the same independent walk for repeated evaluation. Except for the sensitivity analyses, each average weights the seven checkpoints equally within seed and the five seeds equally within track. Step zero is shared across teachers. The 8,192-transition scoring walk resets the filter every 32 transitions. The four experiments describe conditional comparisons within this room. Neither the checkpoint count nor the number of branches measures independent replication across layouts.
