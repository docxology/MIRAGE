# Which findings survive a change of score or panel?

**Live calculation beat donor replay on every one of the 25 historical layout–seed pairs.** The advantage persisted when we changed the scoring denominator and when we selected the least favorable three layouts and three shared training seeds. The evidence for preferring joint reassignment to live calculation was considerably weaker.

This retrospective audit uses the [historical experiments](history.md) and a [separate development room](results.md). It adds no new training runs. All tables are conditional on the fitted models, selected layouts and scoring walks. No held-out benchmarks enter the analysis.

## Does the 14.37-point gap depend on which clones count?

Each cell pairs a recipient using live movement requests with the same recipient rule using recorded donor requests. A positive difference favors live calculation. The first three scores are percentage-point gains. The last is a reduction in thousandths of a bit per prediction.

| Outcome | Mean gain | Positive pairs | Resampling range | Drop one layout and one seed |
| --- | ---: | ---: | ---: | ---: |
| Active-clone recovery | +14.37 | 25/25 | +12.53 to +16.04 | +13.58 to +15.35 |
| Correct action–pose pairs, out of 240 | +20.82 | 25/25 | +17.67 to +23.77 | +19.04 to +22.55 |
| Correct successor probability | +28.09 | 25/25 | +23.72 to +33.35 | +25.10 to +30.04 |
| Independent predictive loss reduction | +69.05 | 25/25 | +56.47 to +87.34 | +59.12 to +73.77 |

For active-clone recovery the selected source clones can differ between learners. Pooling the scored clone–action counts separately within each arm yields **+14.33 points**. This alternative gives learners with more active clones greater weight. It cannot fix a change in which clones qualify. The two scores over all 240 true pose–action pairs address that concern more directly.

## How much depends on layout and seed selection?

We formed every 3 × 3 subset of the 5 × 5 matrix, retaining the same three seeds across three layouts. The 100 overlapping subsets answer how far the mean could move under selective reporting. Their counts do not measure independent replications.

| Active recovery contrast | Full mean, pp | Lowest subset | Highest subset | Positive subsets |
| --- | ---: | ---: | ---: | ---: |
| Live minus donor replay | +14.37 | +12.38 | +16.24 | 100/100 |
| Joint assignment minus live | +0.86 | −0.90 | +2.44 | 90/100 |
| Delayed live tape minus live | −6.05 | −8.76 | −3.94 | 0/100 |
| Delayed donor tape minus donor replay | +0.71 | −1.02 | +2.08 | 85/100 |
| Root direction contribution | +17.14 | +14.22 | +19.27 | 100/100 |
| Root allocation contribution | −2.40 | −3.78 | −0.76 | 0/100 |
| Roots minus logits at coupled row rates | −1.03 | −3.70 | +1.49 | 26/100 |

**Identity.** Joint matching uses current recipient requests to reassign the donor's budgets across clones. It improved recovery over replay by 15.22 points, ahead of occupancy matching (+7.97), posterior overlap (+3.54), true-pose matching (+3.17) and a random fixed reassignment (−5.21). Joint assignment beat live calculation on 15 of 25 pairs. Its resampling range against live spans −0.73 to +2.63 points. The strong result concerns access to current requests. Neither a unique latent identity nor superiority over live calculation follows.

**Timing.** Delaying the successful recorded tape by 32 updates hurt all 25 pairs. A 32-step online delay cost 2.21 points on average. Delaying the donor tape by 32 had no consistent penalty. Using live requests only on updates 101–500 gained 14.41 points over donor replay. Replacing live requests in that window cost only 1.36 points against live. Path dependence makes a successful window intervention a weak test of whether that window is necessary.

**Optimizer history.** After repairing the movement shortfall in the donor-base corner, averaging over six switch orders attributes +10.91 points to the probability base, +2.07 to the current gradient and +1.39 to Adam history. The original allocation was +11.17, +1.94 and +1.26. Switching history first costs 1.65 points of active recovery but gains 0.82 points of successor probability. Switching it last gains 0.99 points of active recovery. This ordering and score dependence limits any causal reading of the decomposition. The recipient's training moments continue on its own path.

## What reverses under row matching?

Matching **mean** movement favored roots by 16.10 active-recovery points in the historical five-layout study. Under pairwise shortening along the native update within each row the difference was −1.03, with nine positive pairs. The corresponding successor probability fell **8.28 points**, with one positive pair. It fell in every 3 × 3 subset, by 5.65 to 11.12 points. On the ring layout, roots gained 3.95 active-recovery points while losing 4.14 points of successor probability.

A distinct repeated intervention crossed row allocation with within-row direction. Root direction gained 13.65 points at logit allocation and 20.63 at root allocation. Conversely, root allocation changed recovery by −5.89 points under logit direction and +1.09 under root direction. The +6.99-point interaction explains why a single average allocation effect can mislead. The four learners diverge after the first update, so these are effects of training policies.

**Sign and memory.** In the original room only, folding signs and reflecting the first moments reproduced all five signed-root matrix hashes. Folding alone lost 11.64 points. Restoring coordinates that would cross zero lost 7.19 points, with four losses and one tie. A positive floor applied only on steps 1–10 cost 0.22 points, including four ties. Applied from step 11 onward, it cost 16.31. These controls differ in duration, and the floor affects some positive proposals too. They address a different outcome from the [single-step direction probes](direction.md).

**Incomplete attempts.** All five reverse matches that tried to force logits to spend the root budget stopped early, between updates 479 and 963. No performance estimate is identifiable for that arm. A guard targeting the root budget finished but missed 6,090 step targets across five runs. These fits cannot establish equivalence of movement. The [exceptions ledger](../data/robustness/exceptions.csv) preserves incomplete attempts and solver misses.

## What transfers to the development room?

In a separate 80-pose room, rescaling after Adam lowered correct successor probability by 17.17 points on symbolic observations and 8.55 on visual codes. Dropping any one training seed puts those differences in [−17.77, −16.57] and [−9.44, −7.57]. Under mean movement matching, rescaling still lost 22.68 and 10.79 points against the corresponding shuffled control. Both tracks use the same room. Their agreement cannot supply evidence across new layouts.

## How to read the statistics

- **Pairing and weights.** Match the layout and training seed before subtraction. Weight the five seed differences equally inside each layout and each layout equally in the historical panel. Score reductions in loss as improvements. Differences within 10⁻¹⁰ in the displayed units count as ties. The seed labels share starts and action sequences across historical layouts. The scoring walks also recur across arms.
- **Resampling range.** Independently draw five layout labels and five training-seed labels with replacement. Take the full Cartesian product and average its paired gains. The code compresses duplicates into 126 count patterns per axis, using their exact multinomial weights. The 2.5th and 97.5th weighted percentiles cover the middle of this discrete distribution of 9,765,625 ordered draws. One-layout studies vary only seed labels. The layouts were chosen deliberately. These ranges describe sensitivity to empirical reweighting and carry no guarantee of population coverage.
- **Deletion.** Drop a whole layout or a whole seed, or both, and recompute the equally weighted mean. Dropping both retains a 4 × 4 panel. The 3 × 3 challenge removes two whole labels on each axis. In one room the corresponding challenge uses all ten seed triples.
- **Exact sign flips.** As a reference calculation, average over seeds within each layout and independently reverse the signs of those five means in all 32 ways. Repeat with the axes exchanged. Count absolute means at least as large as observed, including ties. Even unanimous nonzero differences yield a minimum two-sided probability of 2/32, or 0.0625. The reference assumes sign exchangeability on the axis being flipped. Shared inputs and deliberate layout selection give no randomization guarantee.
- **Multiplicity.** The script fixes 71 contrasts across five study panels for this reanalysis, after earlier outcomes were known. It computes 342 contrast–metric summaries, including 170 with a layout axis of size five. Holm step-down adjustment separately covers all 342 seed-flip and 170 layout-flip values. All adjusted values equal one. No contrast clears 5% even without adjustment. This resolution limit cannot establish equivalence or correct earlier choices of hypotheses.

## Reproduce the tables

Run from the MIRAGE root with the locked environment.

```sh
uv run python scripts/robustness.py output/robustness
uv run python -m pytest -q tests/test_robustness.py
```

The [manifest](../data/robustness/manifest.json) pins six inputs and seven outputs. Four independent archive tables in [inputs](../data/robustness/inputs) preserve the original bytes. In filenames such as `branches_analysis_endpoints.csv`, the first two underscores replace path separators. The script also reads the [replay endpoints](../manuscript/evidence/isolate/summary/endpoints.csv) and the [development endpoints](../data/development/endpoints.csv). These datasets share fits. The verifier checks playback identity, shared donor hashes and the attempt ledger.

Use [summary](../data/robustness/summary.csv) for means, signs, resampling ranges, deletion extrema and sign flips. Join [layouts](../data/robustness/layouts.csv), [pairs](../data/robustness/pairs.csv) and [subsets](../data/robustness/subsets.csv) on study, contrast and metric. Inspect [weights](../data/robustness/weights.csv) for exact arm definitions and [reweighting](../data/robustness/reweighting.csv) for pooled active denominators. In outcome labels, `active` is active-clone recovery, `fixed` is accuracy over 240 pose–action pairs, `mass` is mean correct successor probability, `probe` is independent predictive loss and `test` is test loss. Blank layout sensitivity cells denote one-layout panels.
