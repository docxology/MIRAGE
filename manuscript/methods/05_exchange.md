# When a swap is unavailable

A checkpoint test can ask whether one allocation is better than another only if the alternative moves mass to different rows. The feasibility filter itself can make that comparison impossible. This is a selection problem, not merely missing data: the comparisons that remain available are those for which both directions had positive capacity at that checkpoint [@cappe2011; @montufar2014].

## Which pairs qualify?

Within each action and observed symbol, keep source clones with positive capacity under both directions. Pair neighboring clones after sorting by usage, then run a separate comparison in index order. Accept a swap only if each row can absorb the other's amount. The total must be preserved and the entire list of amounts must remain a permutation. Failure of either check invalidates the run.

Formally, let $c_i(d)$ be the capacity in Eq. \eqref{eq:capacity} for row $i$ and direction $d$, and let $b_i$ be the requested amount. For a candidate pair $(i,j)$ swapped in direction $d$, feasibility requires

\begin{equation}\label{eq:swap}
b_j \le c_i(d),\qquad b_i \le c_j(d),\qquad
\sum_i b_i\ \text{unchanged},
\end{equation}

together with normalization of every row. If no pair satisfies these inequalities, the checkpoint is blocked and its exchange effect is undefined rather than zero. Mixing blocked checkpoints into a zero-effect reference would bias the comparison toward the null.

## Scheduled comparisons in the development room

Each seed has two teachers, six checkpoints and two pairing rules. The checkpoints follow 10, 50, 200, 500, 1,000 and 1,500 updates. The table counts comparison settings for five seeds of the same room (`rooms-80-5-0`). A setting can contain many candidate pairs.

{{EXP_EXCHANGE}}

**Measured** means the intervention changed the allocation. **Blocked** means pairs existed but no exchange met both capacities. **No pairs** means the eligible rows formed no candidate pair. **Equal** means the feasible swaps left the allocation unchanged. **Missing** means this snapshot has no classification, including older records without support diagnostics.

## What changed in the audit

The original probe stopped when no swap qualified. The revised probe keeps those settings and leaves the effect blank. Treating them as zero would combine an untested hypothesis with evidence of no detectable difference. The continuation probe also accepts a finite zero rate when the matching solver chooses a stationary step. Negative, malformed and nonfinite rates still fail validation.

For a measured exchange, subtract the original loss from the loss after swapping the row budgets. Average the two directional differences. Positive values favor the original assignment. Effects among measured exchanges apply only to the eligible checkpoints. Changing eligibility across training can change that population. This is a local diagnostic of budget targeting; it does not establish that a particular clone corresponds to a physical pose across runs, because clone identities are only defined up to the graph's observation-preserving symmetries [@george2021; @raju2024].
