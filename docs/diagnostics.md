# Interpreting the paired checkpoint data

The training endpoint and the single-step intervention answer different questions. Each training arm can change the states and moments from which its later updates start. A checkpoint branch holds that history fixed. It measures local sensitivity, including cases in which two methods that eventually diverge look similar on the next step.

## Analysis outputs

`mirage analyze RUN DIR` reads the compressed measurement logs, verifies their keyed grids and writes the tables below when those groups have completed. Interim output excludes the held-out split. It also produces the [endpoint and cross-track analysis](statistics.md).

| Table | Unit of observation | Quantity |
|---|---|---|
| checkpoint_effects.csv | Teacher, checkpoint, optimizer history and loss horizon | Two-factor comparison at a shared state and movement budget |
| dose_effects.csv | Teacher, checkpoint, fraction of requested movement and horizon | Effects at 100%, 12.5%, 1% and 0.1% of the initial request |
| common_directions.csv | Logit checkpoint and prospective direction | Loss change at exactly the same feasible per-row displacement |
| exchanges.csv | Teacher, checkpoint and pair ordering | Feasible exchanges, their displacement and conditional effects |
| exchange_support.csv | World, track, teacher, checkpoint and ordering | Scheduled and observed seeds, eligible seeds and a mean only with all five measured |

**Allocation and direction.** The first letter selects the row budgets and the second selects the direction within each row. L denotes the logit proposal, R the signed-root proposal. LL, LR, RL and RR in the checkpoint tables are losses in bits per prediction. The following formulas use the sign convention that positive means lower loss with the indicated root component.

- Allocation equals half the sum of LL minus RL and LR minus RR.
- Direction equals half the sum of LL minus LR and RL minus RR.
- Total equals LL minus RR, the sum of allocation and direction.
- Interaction equals LR plus RL minus RR minus LL. It measures how much the effect of changing one component depends on the other.

Compare the two simple effects as well as the averages. A strong interaction can conceal a reversal of signs. Adjacent checkpoints share the same teacher trajectory. Repeated times, directions, continuation losses and probe rows are dependent measurements.

**Continuation.** The first table reports the immediate update and, for warm histories, the loss after a common logit continuation. The dose table also reports a common root continuation at the full request. These outcomes have distinct baselines. They do not establish a long-run effect of one isolated update.

**Common displacement.** The five prospective directions start at the same logit teacher. The intervention uses a feasible amount for each row bounded by all five proposals and capacities. A positive gain is a reduction in immediate predictive loss compared with the logit direction. It is measured in bits, unlike the percentage-point changes in endpoint mass. Gains are unavailable when total common movement is zero. Compare the realized and requested amounts before drawing conclusions.

**Exchange.** A positive difference means the swapped assignment made loss worse. The estimated effect is conditional on an intervention actually changing the allocation. Missing outcomes are distinct from genuine zero effects. See the [failure analysis and precise support rules](recovery.md).

## Evidence boundaries

The intervention groups retain every scheduled probe row on success. The separate training traces in the evidence ZIP are sampled. For complete 2,000-step logs the writer retains updates 1, 10, 50, 200, 500, 1,000, 1,500 and multiples of 20, deduplicated. Short prefixes are retained. Means and hashes computed during the fit use the original data. An exact per-step replay requires retraining or the original working files.

The independent historical experiments retain their own definitions, layouts and scripts. They should never be pooled with this campaign. Selection of the development room followed the observed engineering failure. All new development analyses are descriptive and do not change the prespecified held-out comparison.

## Can row errors cancel?

In replay, the endpoint field `mean_movement_error` first averages distance across rows, then computes the absolute difference from the target and averages over updates. Positive and negative errors on different rows can cancel. The `replay_fidelity.csv` export reports the full aggregate quantity beside the aggregate and per-row errors on the same 103 retained updates of a complete run. It also gives the largest logged row error, the fraction of logged row requests missed by more than 10⁻¹⁰, the number of affected updates and the mean fraction of donor movement reassigned. The native replay diagnostic compares realized row movement against each arm’s requested allocation. The logged subset cannot rule out a larger error at an unlogged update.

The exchange support file includes all scheduled keys for every visible world under the full-budget design. It separates a recorded numerical group failure, an unrecorded case and an observed but infeasible swap. Unrecorded includes interrupted and unstarted attempts. No eligibility or effect is inferred from an absent file.
