# Estimating differences across worlds

The primary question is whether scaling a direction **after Adam** increases probability mass assigned to the true successor. In `world_effects.csv`, select the held-out split, one track, `arm=post`, `reference=logit` and `metric=fresh_mass`. Positive differences favor scaling. Multiply a rate difference by 100 to obtain percentage points. A negative loss difference indicates better prediction.

Use `mirage analyze RUN OUTPUT --final` only with the full campaign and its verification receipts. An interim analysis omits held-out data and reports only historical and development estimates. Choose a new destination for each release. The original protocol specifies the primary comparison. The expanded intervention summaries, uncertainty diagnostics and cross-track comparisons are exploratory. They do not provide multiplicity-adjusted tests.

## How pairing works

1. Match endpoints on split, observation track, world identity and training seed. Require all terms of the contrast at 2,000 updates. Shared references are excluded. Checkpoint probes have different units of replication and remain separate from training endpoints.
2. Compute the signed difference or weighted contrast **within the seed**. The primary mass and fixed-pair accuracy use all three actions at every pose, including uncovered cases. A 160-pose world has 480 pairs. The historical active-clone metric has a model-dependent denominator.
3. Average the five seed contrasts for each complete world. If even one seed is missing a required measurement, that world drops out for that contrast and metric. Retain its scored seed differences separately.
4. Give every eligible world equal weight within its track and split. Historical, development and held-out denominators are 5, 12 and 48 worlds per track. A complete held-out estimate therefore uses 240 paired seeds. Shared evaluation walks and common seeds induce dependence. Those seeds, displacements and pose–action pairs are not independent world samples.

| Output | Question answered |
|---|---|
| `contrast_weights.csv` | Which canonical study endpoints and signed weights define each within-track comparison? |
| `paired.csv` | What was the contrast on each full-budget set of endpoints? An unavailable metric stays blank. |
| `by_world.csv` | Which worlds had all five paired values, and what was their mean? |
| `world_effects.csv` | What are the mean effect, support, omissions, sign counts, median and missing-data bounds? |
| `track_pairs.csv`, `track_by_world.csv`, `track_effects.csv` | How does the same learner change when visual codes replace symbols on the same world and seed? |
| `failures.csv`, `endpoints.csv`, `records.jsonl` | Which measurements failed or succeeded, and what diagnostic data were retained? |

Every metric has its own denominator. For each planned set of five seeds per world, count **failed** when any required arm failed, otherwise **missing** when any arm is absent, **short** when any horizon is wrong, **unscored** when a required measurement is absent and **scored** when all are available. These five counts sum to `pairs_planned`. Within the scored count, `pairs_incomplete_world` counts seeds excluded from the equal-world estimate because another seed is unavailable. A zero-world row has a blank estimate, even when some seeds succeeded. The inventory field `complete_seed_contrasts` counts within-track contrast and metric rows with at least one complete world.

## Reading the intervention tests

For a simple comparison take the arm minus the reference. The direct comparisons cover every canonical training endpoint, including sign handling, matched movement, rate controls, activation of feedback, Adam moment histories, identity alignment, replay repair, neural prediction and implementation checks. The zero-weight corners in the remaining comparisons are required for common support.

| Reference label | Meaning of the derived arm |
|---|---|
| `policy`, `policy_F` | In LL, LR, RL and RR, the first letter selects row allocation and the second selects within-row direction. Average each switch over the other letter. Interaction is RR − RL − LR + LL. The F suffix reflects moment memory at a sign change. |
| `moments`, `repaired_moments` | Switch the recipient's first or second history into the budget calculation. The corners are RRD, RRV, RRM and RRR. The repaired analysis substitutes fix_RRV. |
| `inputs`, `repaired_inputs` | Attribute RRR − DDD to probability base, gradient and pre-update history. The repaired analysis substitutes fix_DRR. |
| `windows` | Attribute RRR − DDD to live requests in the first 100 updates, updates 101–500 and the remaining 1,500 updates. |
| `swap`, `late`, `early`, `block` | `gap_change` measures the live-minus-replay gap after perturbing timing minus its original value. |

The three-input attribution averages each marginal change over all six switch orders. At a given switch, the coefficients for zero, one specified or both other inputs already switched are 1/3, 1/6 and 1/3, respectively. The three components sum to the corresponding `gap` on common support. The direct RRR − DDD estimate may use more worlds than this eight-corner decomposition. These are descriptions of the selected interventions. When inputs interact, the share assigned to any component depends on the averaging rule.

## Visual versus symbolic

For `reference=symbolic`, each result is visual minus symbolic for the named arm on identical world and seed keys. The additional `post` versus `logit` row is the **change in the optimization contrast** from symbols to visual codes, requiring all four fits. There is no comparison between unrelated symbolic and visual pilot cases. Only localization is common to the neural and explicit-map arms in these tables. Clone learners also expose correct mass, fixed-pair accuracy (`pair_rate`), active accuracy and coverage. Cross-alphabet prediction losses are excluded. A difference combines the altered observation alphabet, representation and potential clone-capacity effects.

## Uncertainty and missing outcomes

The omission columns give the range of the mean after excluding one eligible world, or after excluding the same one of five seed indices from every eligible world. They hold the original complete-world set fixed except for the intended omission. When fewer than two worlds qualify, leave-one-world results are undefined.

For rates the full-roster bounds retain every scored seed and assign each missing contrast its extreme feasible values. For signed coefficients summing to zero, the maximum magnitude is half the sum of the absolute coefficients. These are conservative identification bounds conditional on outcomes lying in [0, 1]. A failed learner need not possess an interpretable latent score. The bounds illustrate the sensitivity to assigning it one. Unbounded losses have no reported completion bounds.

The nominal 95% median interval inverts a two-sided binomial sign test using independent world means with a common median. It uses the largest integer k with twice the probability of at most k − 1 heads in n fair coin tosses no greater than 0.05. Endpoints are ordered world means k and n + 1 − k. With fewer than six eligible worlds a finite interval would miss the nominal coverage, so both limits remain blank. This interval targets the median, while the main estimate targets the mean. The worlds form a fixed, stratified design and share seeds. Treat this hypothetical independent-world interval as a diagnostic and inspect actual per-world heterogeneity and failure rates before generalizing.
