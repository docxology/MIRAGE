# How to read the development sweep

The [design](transfer.md) compares treatments in twelve fixed layouts. Each layout has two observation tracks, five training seeds and ten arms. Measuring each trained path at two updates produces 2,400 observations from 1,200 paths. The paired design has twelve layout means per track. The same seed labels, walks and starting states recur across many comparisons.

## The central comparison

At update 65, within each track, compute the gain from rescaling in two settings. Subtract the gain with free movement from the gain with shared movement. A positive difference means sharing movement improves the relative ranking of rescaling. A **reversal** additionally requires that the free gain be negative and the shared gain positive in the same layout. A large interaction alone does not establish that rescaling beat the ordinary learner.

The three shared learners jointly determine what each row can spend on every update. They train in isolation from the free learners. Checking the shared and free baselines separately helps detect a gain caused by slowing down the baseline. The local restoration experiment addresses a different question. It computes distances from the current learner’s own unscaled proposal, then spends what the rescaled direction can accept. After the first step, two learners generally occupy different states and request different budgets.

| Contrast | First learner | Reference or comparison |
| --- | --- | --- |
| free | Rescaled | Ordinary logits |
| shared | Shared rescaled | Shared ordinary logits |
| interaction | Shared gain | Free gain |
| shared_cost | Shared ordinary logits | Ordinary logits |
| restore | Local restoration | Ordinary logits |
| restore_sham | Local restoration | Local restoration with shuffled factors |
| restore_free | Local restoration | Free rescaled |
| free_sham | Free rescaled | Free shuffled |
| shared_sham | Shared rescaled | Shared shuffled |
| root | Signed roots | Ordinary logits |
| veto | Roots with crossing veto | Signed roots |

The sham shuffles scaling factors inside each row. This preserves the factors as a multiset. It can change free movement and how frequently the restoration rule reaches a simplex boundary. The veto changes the finite update before row normalization. These are interventions on learning rules. Neither comparison identifies the value of a stored sign bit alone.

### Could the baseline have declined?

A ranking improvement can occur even when both learners lose. The [paired reversal table](../data/transfer/reversals.csv) bridges the two policies without introducing additional tests. Its baseline shift compares shared ordinary logits against free ordinary logits. Its scaled shift compares shared rescaling against free rescaling. Both follow the same positive-is-better convention as the gains. Subtracting baseline shift from scaled shift gives the interaction. The last column compares shared rescaling directly against free ordinary logits. A loss-to-gain reversal alongside two negative shifts means the baseline deteriorated more. It does not show that the shared procedure improved the scaled learner.

## Pairing and units

For each layout, training seed, observation track and horizon, take the difference of the two scores. Lower loss is better, so subtract the first learner’s loss from its reference loss and multiply by 1,000. Higher map scores are better, so subtract the reference score from the first score and multiply by 100. Subtract the two paired gains for the interaction. The means give each seed one fifth of its layout’s weight and each layout one twelfth of its track’s weight. This balances the two sizes, two aliasing levels and three families by design.

- **bits** and **replicate_bits** measure next-symbol prediction on two walks of 8,192 transitions with 32-transition resets. Gains are in thousandths of a bit per transition (mbit). A second walk tests sensitivity to evaluation data on the same fitted model. It cannot supply a new training replicate.
- **fresh_mass** measures the average probability assigned to the true successor over all pose–action pairs. **accuracy** here means the proportion of those fixed pairs whose decoded top successor is correct. Both use the fixed-pair calibration and occupancy walks. This extension’s accuracy has a different denominator from the archived active-clone measure. Both gains use percentage points (pp) at update 200 only. A missing prediction contributes zero.
- Magnitudes at or below 1e-10 in the reported gain units count as ties for sign summaries. Means use unrounded values. Positive means favor the first side in the table.

## What the uncertainty calculations mean

For each comparison, examine all twelve layout means and their signs. Recalculate the mean after omitting the original room, after dropping each individual layout, after dropping each seed **across all layouts**, and after dropping each family. The crossed check drops a layout and a common seed label at once, leaving 44 pairs for each of 60 such omissions. These are deterministic perturbations of the chosen design. A range from these checks is a sensitivity range with no confidence level. Dropping the originating room changes the measured group. It does not retrain the shared encoder or remove the influence of the original finding on study design.

The two-sided exact sign calculation conditions on the number of non-tied layout means. If there are n such means and k is the smaller of the positive and negative counts, the reference tail is twice the fair-coin binomial probability of at most k successes, capped at one. A fully tied comparison returns one. With twelve non-tied means the smallest possible value is 2/4,096. The observed signs are compared with independent fair signs **as a sensitivity reference**. The layouts are fixed, related through generators, and share training seed labels. The visual encoder was fitted on the development set. Independence and sign symmetry are assumptions of the reference calculation. They are not guaranteed by this experiment. No collection of these tail areas establishes a result in the held-out worlds.

Two families of tests are reported. The primary family contains the two update-65 interactions on the first prediction walk, one per track. The other 130 contrasts form one exploratory family, including the second walk and all update-200 measurements. Within each family, sort the reference values from smallest to largest. Multiply each by the number of remaining tests including itself, take the running maximum and cap at one. This Holm adjustment allows dependence across tests if the test-level probabilities are valid. It does not fix dependence between layouts within a test. The secondary comparisons and these reporting choices are exploratory. The primary question was specified for this sweep after the initial room had been studied.

## Audit and reproduce

From the source checkout, use an output directory distinct from the raw observations.

```sh
uv run python scripts/summarize_transfer.py data/transfer/observations.csv output/transfer --regenerate-inputs
uv run python -m pytest tests/test_transfer_summary.py -q
```

The default reader rejects incomplete or repeated cells, off-design layouts, inconsistent input digests, reused training streams within a layout, identical probe digests, malformed measurements, mismatched shared path lengths, impossible motion budgets and wrong map denominators. Optional input regeneration checks the encoder and numerical engine, then recomputes each training stream and both probes. It requires the generator and numerical environment used for the archived runs. The full matrix hash is recorded at update 200. This reader cannot reconstruct a fitted matrix or the complete movement history from its hash or sums. The native code checks per-row agreement at training time, and the driver independently checks the first loss at update 200 against a separate forward filter.

| File | Reading guide |
| --- | --- |
| [summary.csv](../data/transfer/summary.csv) | One row per track, horizon, metric and contrast. Low and high bound the twelve layout means. Drop ranges omit a layout, common seed, both together or a family. Wins, ties and losses count layouts. |
| [worlds.csv](../data/transfer/worlds.csv) | One mean per layout. Low and high bound the five paired seed differences. Sign counts refer to seeds. |
| [seeds.csv](../data/transfer/seeds.csv) | Individual paired differences. Repeated appearances of an observation are expected. |
| [families.csv](../data/transfer/families.csv) | Mean and win count among four layouts in a family, plus the mean among the other eight. |
| [reversals.csv](../data/transfer/reversals.csv) | Joint sign pattern of free and shared gains within each layout. A tie in either gain is identified separately. |
| [agreement.csv](../data/transfer/agreement.csv) | Direction agreement between walks at each horizon, then between horizons on each walk. Changes are second minus first in mbit. Both-positive and both-negative counts retain the direction. |
| [budgets.csv](../data/transfer/budgets.csv) | One row per layout and one pooled row denoted by all. Path distance sums mean row total variation over updates. Ratios divide sums of path lengths. Limited and extended percentages average fractions of row-update opportunities within runs. |

For the local rules, requested movement is the ordinary logit proposal at that learner’s current state. The cap shortfall is the percentage of that requested distance that could not be spent. Thresholds for counting a limited or extended row are 1e-12 in total variation. Extension means a step went farther than the unadjusted rescaled proposal along its own finite direction. For the shared arms the request is each arm’s free proposal at the corresponding coupled state. Their common minimum is a different restriction, measured by the realized fraction of requested movement. The separate cap shortfall column is zero by construction outside the local rules. Crossing counts refer to accepted sign changes and are not independent samples.
