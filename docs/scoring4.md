# What each RC4 score measures

The original endpoint remains the comparison of unrestricted post-moment scaling and ordinary logits at update 2,000 on successor mass. It uses the original calibration and weighting walks. The supplementary measures below use the same fitted matrices. The new neural comparisons use additional fits. Neither set of measurements adds independent layouts or changes the 119 planned primary slots per case.

## Calibration and weighting

The fixed-pair evaluation asks for the correct successor of **each pose and action**. Its denominator is three times the number of poses. Calibration assigns each active clone its most occupied pose. A second walk estimates the distribution over clones at each source pose. Keeping only clones whose occupancy exceeds one millionth of total calibration occupancy can leave mass unassigned. We keep the original denominator and do not redistribute missing mass. Coverage is the fraction of pairs with any decoded mass.

A correct destination requires both a source distribution and a destination label. We calculate the upper bound in this order.

1. Drop three pairs for each pose absent from the weighting walk.
2. Count incoming edges to each destination from the remaining sources. Remove edges whose destination is absent from calibration.
3. For each observation code, sum the largest 32 remaining incoming counts. A clone can represent one destination. Ties have the same contribution.

Dividing the retained count by all pose–action pairs gives an upper bound on both fixed-pair accuracy and successor mass. The bound can be loose because the actual decoder depends on learned occupation. It does not apply to active-clone accuracy or known-pose navigation. The development maze with 160 poses and ten symbols loses 123 source pairs and 45 additional targets, leaving at most 312 of 480. Its source support alone would suggest 357.

For the original estimate, calibration and weights use seeds 91001 and 91002 with 10,000 positions each. For a separate sensitivity measure, each bank uses 101 independently seeded 100-position walks. Walk number *i* uses its bank seed plus 100,000 times *i*, for *i* from 1 to 101. The last action of each walk is unused. Every restart restores a uniform prior over clones of the initial symbol. Both designs have exactly 9,999 contributing positions per bank. The supplemental banks must cover every source and destination pose in the generated panel. The 32-clone bound can still bind. Changes also reflect differences in history length, label fitting and visit frequencies. The two scores need separate names even when both banks cover every pose.

The localization ceiling is separate. Only calibration labels at positions 8 through 31 of complete 32-transition windows can be predicted by the ridge readout. The ceiling is the fraction of scored probe positions whose pose label occurs in those calibration positions.

## Navigation

We retain the original one-start-per-goal navigation score under `navigation_opposite`. The new `navigation_all_pairs` evaluates every ordered pair of distinct poses. It assumes that the current pose is known. The agent plans along shortest paths in the decoded graph, uses the lowest action index on exact ties and executes in the actual environment. It stays still if a goal is unreachable or already reached. A pose with no decoded mass receives self-loops. The controller needs at most as many transitions as there are poses. A later success would require escaping a cycle under a deterministic stationary policy. Repeated squaring of the policy computes the same terminal success matrix efficiently.

Every pair also enters a stratum defined by its true shortest action distance. Counts and hits across positive distances reconcile with the total. Jointly relabeling an already decoded graph and the reference graph preserves all-pairs success. Changing labels **before** refitting a tied decoder can affect tie-breaking. Those are different interventions.

## Impossible observations

The native filter and the common scorer charge a floor of 10⁻³⁰⁰ for a probability at or below that value. Conditional clone filtering then restarts uniformly among the clones of the observed symbol. A joint forecast always sums over latent alternatives before applying the terminal loss floor. A zero-probability event costs approximately 996.58 bits. Recorded floor counts identify how often the policy applied. Invalid probability tables and nonfinite arithmetic remain errors. The restart preserves the other score channels. Training failures retain a separate failure state.

## Neural support controls

For each GRU and Transformer fit we also train a predictor from the same seed, initialization method, minibatches and update count. The second head masks disallowed destinations before the softmax during both training and inference, including every enumerated forecast prefix. The mask comes only from observed training transitions conditioned on the current observation and action. The clone model already uses that support. A separate predictor distributes probability uniformly over the allowed destinations. Forecasts sum the probabilities of both unknown intermediate tokens.

A campaign neural slot carries the full-alphabet scores plus `masked_*` and `support_only_*` fields. The support-only predictor has no learned parameters and the same values on the two neural records for a given walk. Count it once per walk. Training and evaluation costs for the supplemental fit are separate. A numerical failure of that fit is visible under `masked_status` without deleting the original fit. A failed primary neural record has no corresponding supplementary fit.

The development sweep also masks the full-alphabet head **after** training to separate inference conditioning from training. The stored hashes identify the raw and masked parameter states. Both use Adam at 0.003 with 200 updates from the original 2,000-update batch sequence. This is an exploratory paired comparison. The primary development sweep contains 120 cases, 240 paired neural comparisons and 480 fits. The summary averages five paired seed differences within each layout before averaging layouts. Positive gain means lower loss on the right side of the contrast. Multiplication by 1,000 converts the difference in bits to millibits.

| Contrast | Left loss | Right loss |
|---|---|---|
| output_mask | Unrestricted | Same fit with masked output |
| training_given_mask | Same fit with masked output | Masked during training and evaluation |
| joint_mask | Unrestricted | Masked during training and evaluation |
| masked_over_uniform | Uniform on observed support | Masked during training and evaluation |
| joint_multistep | Unrestricted three-step forecast | Masked three-step forecast |

The first four rows use the next-symbol probe. The first two effects sum to the third on the same observations. A single-observation head can benefit from the mask even without learning a map. Omit-one-layout ranges are descriptive and do not imply independent experimental replication.

## Typed exports

The campaign keeps earlier score fields for historical comparison. Use the long-form `campaign_metrics.csv`, `campaign_navigation.csv` and `metric_dictionary.csv` for new analyses. Every rate has an identifier, version, denominator count, denominator unit, score split and scale. Reused fits and failed slots remain in the campaign inventory and do not enter the long-form scores. The long-form files cover canonical completed fits. Historical rows carry `mirage.legacy.v1` and cannot be aggregated with current `mirage.rc4.v1` rows in a single command.

| Historical field | Metric ID | Denominator |
|---|---|---|
| Campaign accuracy | active_clone_accuracy | Three actions times active source clones in the test walk |
| Campaign fresh divided by denominator, also called pair_rate | fixed_pair_accuracy | Three actions times all poses |
| Original transfer accuracy | fixed_pair_accuracy | Three actions times all poses |
| Campaign and transfer fresh_mass | fixed_pair_mass | Three actions times all poses |
| Campaign navigation | navigation_opposite | One pair per goal |
| Campaign navigation_all_pairs | navigation_all_pairs | All ordered distinct pose pairs |

The helper `mirage.metric_export.mean_metric` accepts seed rows for one layout, metric, variant, split, learner, track and horizon. It rejects mixed identifiers, versions, units, designs or repeated seeds. It weights each observed seed equally. A mean over a partial seed set remains descriptive. Use the campaign's paired estimators for qualified contrasts.

## Reproduce from an extracted source tree

Use the locked environment and a C++17 compiler. Both commands require a fresh output destination.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/transfer_supplements.py --endpoints /path/to/MIRAGE-RC3-endpoints.zip --out output/maps --workers 2
python scripts/masked_sweep.py --out output/masked --workers 2
```

The map command also accepts the extracted `endpoints/` directory. It checks all 1,200 matrix hashes and the original scores against the frozen development observations. It emits `scores.csv`, `navigation.csv`, `support.csv` and `manifest.json`. The support table alone includes held-out **design** information. No held-out outcome enters either development sweep. The neural sweep checks the original training and probe bytes before fitting, writes one row per paired model and creates a separate summary and manifest. Use the manifests to associate results with a precise scorer or driver.

Run `python scripts/check_supplements.py` for the bundled tables or pass `--calibration output/maps --masked output/masked` for regenerated files. The verifier cross-checks matrix identities, map bounds and support ledgers, recomputes distance denominators from the true graph, and reconciles per-distance hits with pooled navigation. It also regenerates training-only support and uniform predictions, checks the complete neural roster and recomputes all 80 neural summaries. These checks establish internal agreement. A pinned publication manifest is needed to detect a consistent replacement of the observations and their local hashes.

### Development calibration results

The table compares post-moment scaling with the corresponding ordinary-logit control after 200 updates. Each entry is a difference in percentage points, averaged over five paired seeds per layout and twelve layout means per track. Positive differences favor scaling.

| Track and movement rule | Original mass | Pose-complete mass | Original navigation | All-pairs navigation |
|---|---:|---:|---:|---:|
| Symbols, unrestricted | −4.24 | −4.12 | −4.10 | −4.22 |
| Symbols, shared row distances | +4.01 | +3.92 | +4.04 | +4.90 |
| Visual codes, unrestricted | −4.97 | −4.74 | −4.94 | −4.69 |
| Visual codes, shared row distances | +5.39 | +5.32 | +5.68 | +5.96 |

The corresponding mass differences keep their signs in every layout after recalibration. Navigation depends more on the start–goal design. In symbolic `maze-80-10-0`, shared scaling moved from 1.75 points behind on one start per goal to 2.47 points ahead across all ordered distinct pairs. These are two evaluations of the same learned graphs.

### Development neural results

All 240 comparisons finished, each with a new unrestricted fit and a new masked fit. No prior checkpoints were required. The sweep recorded 480 state hashes representing 470 distinct states. In the symbolic `graph-160-5-0` world every one of the 75 training blocks was supported. Masking had no effect in either model across all five seeds. Those ten negative controls reproduced the exact unrestricted parameters and losses. No measured next-symbol or three-step outcome required the probability floor.

| Observations and model | Output mask only | Training given mask | Joint gain | Layouts favoring joint mask |
|---|---:|---:|---:|---:|
| Symbols, GRU | +20.40 | +25.14 | +45.54 | 9 of 12 |
| Symbols, Transformer | +9.53 | +12.09 | +21.62 | 11 of 12 |
| Visual codes, GRU | +40.15 | +123.68 | +163.83 | 12 of 12 |
| Visual codes, Transformer | +15.87 | +27.77 | +43.64 | 12 of 12 |

Values are millibits saved per next-symbol prediction at update 200. The additional training effect on the visual GRU is larger than the benefit of conditioning its final output alone. The difference depends on the chosen intervention order. It does not predict the size or sign of the effect at 2,000 updates.
