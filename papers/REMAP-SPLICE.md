# REMAP and SPLICE {-}

## Where should probability move? {-}

*Replay Experiments on Movement Allocation Policies and State and Parameter-Level Interventions for Causal Experiments*

**Daniel Ari Friedman, Active Inference Institute · ORCID 0000-0001-6232-9096**  
Version 1.0.0 · 2026-12-24 · DOI [10.5281/zenodo.25615072](https://doi.org/10.5281/zenodo.25615072) · [https://github.com/docxology/MIRAGE](https://github.com/docxology/MIRAGE) · License CC-BY-4.0

Suppose two transition learners start with identical probabilities. One soon spends its updates changing frequently used rows. The other pushes more strongly toward alternatives that currently have tiny probabilities. A difference in final performance could arise from which rows changed, what happened inside each row, or how these choices interacted with training history [@george2021; @lazaro2026].

REMAP records movement and changes its allocation. SPLICE creates branches at the same checkpoint and varies specified parts of the update. Together they let us compare a single decision with the consequences of applying a policy repeatedly. The design is an intervention analysis on finite optimizer trajectories, not an identification proof of a unique latent graph: clone permutations and observationally equivalent hidden-state refinements can leave all observed likelihoods unchanged [@rabiner1989; @raju2024].

## What the replay tape contains {-}

For a finite proposal $q$ starting at a probability row $p$, define the movement budget and normalized direction

\begin{equation}\label{eq:tape}
b=\tfrac12\sum_i |q_i-p_i|,
\qquad
d=(q-p)/b\quad\text{when } b>0.
\end{equation}

The tape stores the nonnegative scalar $b$ for every step, action, observed symbol and source clone. It records how far a row moved, leaving the recipient responsible for its direction. Zero movement supplies no identifiable direction. TV budgets are a coarse summary of a row: two proposals can share $b$ yet move mass toward different destinations, which is precisely why allocation and direction must be varied separately [@kivinen1997; @amid2020].

## What stays fixed {-}

In the central replay experiment the recipient is always a signed-root learner. A second optimizer estimates distances using logit updates. Using a separate donor trajectory rather than the recipient trajectory changed archived recovery by **14.37 percentage points**. This comparison concerns the transfer of a budget policy between trajectories. The donor's row budgets are not an intrinsic constant of the world: they depend on the donor's probability table, gradient and Adam moments, all of which evolve along a different path [@kingma2015; @cappe2011].

The [original study](https://doi.org/10.82153/8n6a-3y34) motivated the audit. The experiments described here are independent extensions. Their evidence lives in the MIRAGE history bundle. The companion paper reports the historical endpoints, prospective 65-world protocol and limits of interpretation; this document specifies the intervention machinery and its feasibility conditions.

## Formal scope of the interventions {-}

An optimizer step in either coordinate chart can be factored into (i) a row allocation vector $a\in\mathbb{R}_{\ge0}^{A\times K\times K}$ specifying how much TV each row receives, and (ii) a unit-TV direction $d$ per row. Let $T(a)_i$ denote the proposed probability table when row $i$ moves by allocated amount $a_i$ in direction $d_i$. A replay experiment fixes the direction map or the allocation source while varying the other. Because $T(a)$ is generally nonlinear in the step, and because rows share normalization and moment state, the resulting factors are not independent additive components. The factorial decomposition in the flagship report is therefore an arithmetic summary over complete trajectories, not a structural equation with manipulable independent causes [@montufar2014].

\begin{definition}\label{def:replay}
A replay intervention is a map from a recipient path $(p_t,m_t,v_t)_{t=1}^{T}$ and a budget source $\mathcal{B}$ to a new path $(\tilde p_t,\tilde m_t,\tilde v_t)_{t=1}^{T}$, where at each step the recipient keeps its coordinate chart and direction but replaces its row budgets by $b_t(\mathcal{B})$. The source $\mathcal{B}$ may be the recipient's own proposal (live), an independently trained path (donor), or a relabeled or delayed version of either. A causal contrast is the difference in a pre-specified endpoint between two choices of $\mathcal{B}$ with all other inputs held fixed at the divergence point.
\end{definition}

**Keywords:** cognitive maps · perceptual aliasing · spherical optimization · mirror descent · replay interventions · causal mediation · feasibility constraints · reproducibility

# Feasibility before interpretation

## A common checkpoint

Store the pre-update probabilities, parameter coordinates, moments, optimizer age, schedule position and batch identity. A branch starts with the same training example. Resetting moments restarts bias correction while the learning-rate schedule continues at the original step [@kingma2015; @reddi2018].

Compare allocation from logits or roots with each of the two probability directions. Compute each finite proposal before imposing constraints. The sign of a stored root coordinate matters because a root and its negative encode the same probability but require reflected momentum to preserve future dynamics.

## How much of a proposal is feasible?

For a row direction $d$ with zero sum and unit total variation, the largest nonnegative step is the standard simplex trust-region capacity

\begin{equation}\label{eq:capacity}
c(p,d)=\min_{i:d_i<0}\frac{p_i}{-d_i}.
\end{equation}

\begin{proposition}\label{prop:capacity}
Let $p\in\Delta^{K-1}$ and let $d$ have zero sum and unit total variation. Then $p+a d\in\Delta^{K-1}$ for every $a\in[0,c(p,d)]$, and $p+a d\notin\Delta^{K-1}$ for every $a>c(p,d)$. The boundary value $c(p,d)$ is attained by at least one coordinate $i$ with $d_i<0$ whenever $d$ has a negative component.
\end{proposition}

The proposition is immediate from linearity of the simplex constraints: sums remain one because $\sum_i d_i=0$, and nonnegativity holds exactly until the first coordinate reaches zero. It also shows why a common capacity across two directions gives the largest shared step inside the intersection of two row-wise trust regions. When $d_i\ge0$ for all $i$, the feasible step is unbounded above, but a zero-sum unit-TV direction with nonnegative coordinates must be identically zero; hence every nontrivial row policy has a finite capacity.

If either proposal has negligible movement, omit that row from both direction comparisons. Use the smaller capacity across directions, reserve numerical slack and redistribute the remaining requested budget over eligible rows. A constrained logit control can therefore differ from ordinary Adam [@amari1998; @montufar2014]. The capacity depends on the current probability table, so a row that is feasible early in training can become infeasible later.

The repeated replay arms use a separate row-rate solver. It seeks a specified movement along a root update, whose achievable distance can depend on the step length nonlinearly. Report departures from target amounts directly rather than treating every completed trajectory as a successful match. A matched budget only bounds the total mass moved; it does not fix which destinations receive or lose that mass.

| Rule | Mean error % | Missed rows |
| --- | ---: | ---: |
| Replay | 0.0020 | 212 |
| Live | 0.0002 | 26 |
| Joint TV | 0.0019 | 161 |
| Donor base | 1.2482 | 22,160 |
| Repaired base | 0.0000 | 3 |

*Archived replay diagnostics. A miss exceeds $10^{-10}$ TV in a row. Error is the sum of absolute row shortfalls and excesses divided by total requested movement, averaged over fits.*

Repair directs unmet movement to rows with spare capacity. It simultaneously improves total matching and alters allocation. The original and repaired contrasts should be read together. Neither is a controlled test of clone identity: changing which row receives mass changes that row's future gradient, moment updates and posterior beliefs, so downstream differences can compound even when the one-step proposal is held as close as possible.

## Coupling and matching

A common feasible set can be imposed by choosing the lower of the two row capacities and redistributing the deficit. This preserves the total requested movement, but it changes the profile of both learners; it is not a pure "same step" intervention. In contrast, fixing one proposal and solving for a rate along the other's parameter direction avoids importing a distant sign pattern into a barely changed row. We report both chord and rate constructions because they realize different finite transformations with the same local derivative at small steps [@bonnabel2013; @absil2008].

# Which clone gets the budget?

Two runs can learn similar transition structure while numbering their clones differently. To keep the amount distribution fixed, restrict each reassignment to a permutation of clones sharing an observed symbol. Apply the same permutation across actions. This is a symmetry of an aliased clone graph: relabeling clones within one observation class leaves every observable trajectory distribution unchanged [@george2021; @raju2024].

Let $b_{aj}$ be the donor amount for action $a$ and clone $j$. Rescale the live requests $r$ to the donor total. For each observed symbol minimize

\begin{equation}\label{eq:assignment}
\min_{\pi\in\mathfrak{S}(m_y)}\sum_{i=1}^{m_y}\sum_{a=1}^{A}
\left|r_{ai}-b_{a,\pi(i)}\right|,
\end{equation}

where $m_y$ is the number of clones emitting symbol $y$ and $\mathfrak{S}(m_y)$ is the symmetric group on those clones. The assignment uses the current recipient state. A successful match therefore shows the value of targeting rows with live requests. It does not independently establish which clones represent the same physical place, nor prove that a permutation chosen from training requests will generalize to new environments.

Solving Eq. \eqref{eq:assignment} is a small finite assignment problem for the clone counts in the benchmark; we evaluate it directly. Separate per-action ranking is a cheaper relaxation that can disagree across actions even when the same latent correspondence is intended. Because the donor and recipient tables index rows differently, any index-based replay inevitably confounds clone numbering with mathematical direction; we therefore treat live-budget recomputation as the primary control and donor playback as the lower-bound baseline [@collings1994; @amari1998].

## Archived stress tests

| Allocation | Recovery % | Mass % | Loss, bits |
| --- | ---: | ---: | ---: |
| Fixed random | 70.59 | 44.49 | 0.2075 |
| Usage | 83.77 | 57.88 | 0.1617 |
| Posterior | 79.34 | 49.94 | 0.1862 |
| True pose | 78.97 | 49.96 | 0.1864 |
| Donor lag | 76.52 | 49.99 | 0.1848 |
| Live tape lag | 84.12 | 59.04 | 0.1544 |
| Online lag | 87.95 | 71.20 | 0.1332 |
| Live in window | 90.21 | 74.22 | 0.1272 |
| Replay in window | 88.81 | 73.06 | 0.1302 |

*The identity controls use a random permutation, clone occupancy, posterior overlap or true pose conditioning. The last is an oracle diagnostic. The two saved tapes and the online feedback queue are delayed by 32 updates. The window covers updates 101 through 500.*

Separate rank matching abandons cross-action consistency. A fixed random reassignment tests sensitivity to recipient identity. Delays can push a fit off its original trajectory and thereby change all later gradient and moment estimates [@cappe2011]. The presence of a delay effect alone cannot isolate the information carried by time. The oracle true-pose control provides an upper bound on what exact identity information could buy, but it is not a learner available in the benchmark.

## Interpretation boundary

The key distinction is between a *sufficient* control and a *deployable* rule. A joint assignment using current requests and feedback can reduce average loss by choosing a different permutation for each action; that is evidence that index alignment matters, not evidence that a new online algorithm can infer physical clone identity without labels. The informed permutation depends on training-time posterior usage and changes with the trajectory, so its advantage should be understood as an adaptive allocation diagnostic rather than a claim about identifiability.

# What does the optimizer remember?

At every update, independently choose the probability base $P$, current gradient $G$ and pre-update moments $H$ from donor or recipient. The two source histories continue on their own paths. Only the temporary budget calculator mixes the inputs. The recipient still updates its own root moments.

A complete three-factor design has eight combinations. Write $f(S)$ for final recovery when the inputs in $S$ come from the recipient and all remaining inputs come from the donor. The conditional effect of switching factor $i$ given the already recipient-sourced set $S$ is $f(S\cup\{i\})-f(S)$. Averaging that effect over the six switch orders divides shared interactions among terms:

\begin{equation}\label{eq:orders}
\bar\tau_i=\frac{1}{6}\sum_{\pi\in\mathfrak{S}_3}
\left[f\big(S_\pi\cup\{i\}\big)-f(S_\pi)\right].
\end{equation}

This is the Shapley-value formula for three factors; for a three-factor system it is an exact decomposition of $f(\{P,G,H\})-f(\varnothing)$ into order-averaged marginals, but the value function itself is estimated by stochastic optimization endpoints rather than known exactly [@montufar2014; @kingma2015].

| Input | Original, pp | Repaired, pp |
| --- | ---: | ---: |
| Base table | +11.17 | +10.91 |
| Gradient | +1.94 | +2.07 |
| History | +1.26 | +1.39 |

*Percentage points of active-clone recovery. Repair changes the combination of donor base with recipient gradient and history. The contributions sum to the live-minus-replay difference before rounding.*

## Check the mechanism against three alternatives

**Incorrect playback.** Compare final-table hashes after replaying a known successful trajectory's own recorded requests. Agreement checks the recording and deterministic playback path. This is also why the exact self-playback control is a positive control for infrastructure rather than an independent estimate of method quality [@lazaro2026].

**Different optimizer age.** Separate a complete reset from borrowing only the first or second moment. Maintain the original schedule index. A reset also changes the bias-correction denominator [@kingma2015; @reddi2018]. A moving average with stale estimates is not equivalent to a fresh optimizer with the same learning rate, especially at small effective step sizes.

**A moving denominator.** Inspect the distribution of active clones and decode every true pose–action pair using independent calibration walks. A small difference in active-clone recovery can conceal a much larger change in correct probability mass. The fixed-pair score is a proper predictive mass quantity [@gneiting2007], whereas active-clone recovery changes its denominator with the model's decoded support.

The original comparisons share trajectories and evaluation streams. The switch orders are arithmetic transformations of those measurements. They do not provide independent experimental repetitions. We therefore use them to diagnose which trajectory state carries the replayed information, not to assign population-level causal shares to unobserved mechanisms [@amari1998; @cappe2011].

# A test in logit coordinates

The earlier interventions changed the input to Adam or exchanged entire directions. This test modifies a logit direction after moment estimation [@lazaro2026]. For a supported row of width $K$, let $u$ be the bias-corrected Adam descent direction. Define

\begin{equation}\label{eq:rescale}
w_i=\operatorname{clip}\!\left((Kp_i)^{-1/2},\,\tfrac14,\,4\right),
\qquad
z_i' = z_i + \eta_t w_i\left(u_i-\sum_j p_j u_j\right).
\end{equation}

The update stores logits and ordinary logit moments. The probability-weighted centering removes offsets before coordinate-wise rescaling. Smaller probabilities receive larger multipliers until clipping. This can amplify noise as well as useful evidence, and it changes the input direction after Adam's adaptive normalization, so it should be viewed as a new preconditioned optimizer rather than an approximation to logits or roots in the small-step limit [@kingma2015; @amari1998].

## Falsification tests

1. Compare native and unit-weight updates. With constant weights, centering changes only a shared logit offset.
2. Shuffle weights within each row. This keeps their distribution and removes systematic pairing with current probabilities.
3. Match total TV to the logit schedule. Check realized movement before crediting a direction change; a nominal schedule is not evidence that the solver attained its target [@beck2003; @kivinen1997].
4. At shared checkpoints constrain each row to a common feasible distance. Compare with native logits, shuffled weighting, a square-root signal supplied before Adam and a root proposal. The shared state removes trajectory divergence for one step, though it does not remove differences in stored optimizer moments [@absil2008; @bonnabel2013].
5. Evaluate repeated policies on worlds excluded from development. Report correct successor mass, independent predictive loss, coverage and numerical failures. The held-out design fixes 48 worlds per track and five paired seeds per world; multi-seed averages are descriptive conditional on that roster [@lazaro2026].

## Audit trail

The flagship report contains the live run inventory. **Full slot inventory** describes the records available to the generator. The evidence index identifies the exact historical inputs and the digest of submitted rows. Use the accompanying study protocols to distinguish a frozen local design from an exploratory follow-up.

The relevant archived records are the replay endpoint table, movement diagnostics and switch-order effects in the isolate study, together with the policy contrasts in the branch study. The original [authors' files](https://drive.google.com/file/d/1NCvOEZmN5poClp3yM-F7QFrVVAuDfh9g/view?usp=drivesdk) remain a separate source. The historical implementations are treated as fixed software artifacts: numerical trajectories can depend on compiler contraction, CPU architecture and library versions, so cross-environment readings are comparisons of complete runs rather than bitwise replications [@collings1994; @cappe2011].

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

| Track | Plan | Measured | Blocked | No pairs | Equal | Missing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Symbolic | 120 | 119 | 1 | 0 | 0 | 0 |
| Visual | 120 | 111 | 9 | 0 | 0 | 0 |

**Measured** means the intervention changed the allocation. **Blocked** means pairs existed but no exchange met both capacities. **No pairs** means the eligible rows formed no candidate pair. **Equal** means the feasible swaps left the allocation unchanged. **Missing** means this snapshot has no classification, including older records without support diagnostics.

## What changed in the audit

The original probe stopped when no swap qualified. The revised probe keeps those settings and leaves the effect blank. Treating them as zero would combine an untested hypothesis with evidence of no detectable difference. The continuation probe also accepts a finite zero rate when the matching solver chooses a stationary step. Negative, malformed and nonfinite rates still fail validation.

For a measured exchange, subtract the original loss from the loss after swapping the row budgets. Average the two directional differences. Positive values favor the original assignment. Effects among measured exchanges apply only to the eligible checkpoints. Changing eligibility across training can change that population. This is a local diagnostic of budget targeting; it does not establish that a particular clone corresponds to a physical pose across runs, because clone identities are only defined up to the graph's observation-preserving symmetries [@george2021; @raju2024].

# Synthesis of intervention results

## The replay gap across layouts

The central empirical contrast in this companion is whether the requested movement of a row should be transferred from a different trajectory or recomputed on the receiving trajectory. Across the five historical layouts and five paired seeds, direct donor replay recovered 75.80% of active clones, whereas computing logit budgets along the recipient's own path recovered 90.17%; joint within-symbol reassignment of donor amounts reached 91.02%. The following table repeats the endpoint summary from the flagship report so that the method definitions and evidence can be read together.

| Allocation | Recovery % | Mass % | Loss, bits |
| --- | ---: | ---: | ---: |
| Native logits | 76.69 | 56.85 | 0.1842 |
| Donor replay | 75.80 | 48.18 | 0.1937 |
| Live | 90.17 | 76.27 | 0.1247 |
| Live tape | 90.17 | 76.27 | 0.1247 |
| Joint TV match | 91.02 | 76.77 | 0.1243 |
| Separate ranking | 89.35 | 72.12 | 0.1313 |

*Archived symbolic results from the five-layout study. Recovery weights active clones; mass weights every true pose and action pair equally; loss is independent predictive loss in bits per observation. Separate ranking uses a different permutation per action, while joint assignment couples actions. The live-tape row is an exact playback control, not independent evidence.*

Two features of the table matter for interpretation. First, the live-tape row matches the live calculation exactly: replaying a trajectory's own recorded budgets reproduces it, which validates the tape and deterministic playback machinery. Second, the gap between donor replay and live calculation is **14.37 percentage points**, and **25 of 25** paired runs favor live; the direction is consistent even though individual seed magnitudes vary. Joint reassignment improves average recovery over live calculation by a smaller amount and uses the recipient's current requests, so it should be read as an upper-bound diagnostic rather than a deployable algorithm.

## Allocation and direction across layouts

The repeated hybrid experiment crosses the source of row allocation with the source of within-row direction. The main factorial contrast in the flagship report gives a mean direction effect of **+17.14 points** and a mean allocation effect of **-2.40 points**, with an interaction of **+6.99 points** under the common-feasibility rule.

| Allocation | Logit dir. % | Root dir. % | Gain, pp |
| --- | ---: | ---: | ---: |
| Logit | 77.31 | 90.96 | 13.65 |
| Root | 71.42 | 92.05 | 20.63 |

*Accuracy means for the four hybrid policies. The first letter names the allocation source (L for logits, R for roots) and the second the direction source. Imposing a common feasible set changes the proposals, so the extremes are constrained hybrids rather than unmodified native optimizers.*

The pattern explains why a single scalar description of “amount of movement” is insufficient. At the same aggregate movement budget, changing the within-row direction produces a larger and more consistent recovery gain than changing row allocation, while early single-step effects can favor the opposite sign [@amari1998; @beck2003]. The interpretation is consistent with the row-level Fisher geometry: the probability map determines how a unit ambient change is converted into row mass, and adaptive moments determine how far that row can travel. Neither factor is a nuisance parameter to be averaged away.

## Input histories and optimizer memory

| Input | Original, pp | Repaired, pp |
| --- | ---: | ---: |
| Base table | +11.17 | +10.91 |
| Gradient | +1.94 | +2.07 |
| History | +1.26 | +1.39 |

*Order-averaged marginal contributions when the probability base, current gradient and pre-update moments are switched independently from donor to recipient. The repaired column redistributes unmet movement for the donor-base-only condition.*

The probability base dominates the average decomposition, but the three terms are not additive mechanisms: each marginal averages over a different evolving trajectory and the values sum only because the endpoint difference is linear in the table entries [@montufar2014; @kingma2015]. The archives' exact playback checks and common-checkpoint experiments in the flagship report are therefore essential: they show that the gap is not explained by an incorrect recording, a reset optimizer age, or a moving active-clone denominator. Delayed tapes and identity controls further show that timing and clone labeling carry information, but neither recovers the full live advantage on its own [@george2021; @raju2024].

## Scope

All quantitative statements in this companion are summaries of the preserved historical five-layout study and its exact controls. They are conditional on those layouts, five training seeds, the published evaluation walks and the archived algorithms. They do not estimate a population average over arbitrary aliased graphs and do not replace the prospective 65-world protocol of the flagship report [@lazaro2026].

# Discussion, limitations and availability

## What the intervention programme adds

The companion methods isolate three decisions that are entangled in any end-to-end comparison of optimizers for aliased transition models. The first is the distribution of movement across rows (allocation); the second is the direction of probability change within a row; the third is the optimizer state that determines both under Adam [@kingma2015; @reddi2018]. REMAP makes these decisions separately manipulable by recording per-row TV budgets and replaying them on a common support. SPLICE branches at a shared checkpoint so that a single update can be varied while probabilities, minibatch and selected moments remain fixed. Together they turn an optimizer comparison into a sequence of bounded counterfactual tests [@amari1998; @montufar2014].

The most reproducible finding is not that a particular sign trick is universally superior, but that *budget transfer is state dependent*. A budget computed on one learner's probability table and moments is not a portable property of the world; it encodes the donor's confidence, occupancy and numerical history. Recomputing that budget on the recipient's own trajectory raises active-clone recovery by 14.37 points in the historical study and also improves fresh-pair mass and held-out loss. The probability base accounts for the largest order-averaged contribution among the three calculator inputs, with gradient and moment history contributing smaller but non-zero shares. That pattern is consistent with both the Fisher-geometric view of softmax rows and the empirical attenuation of gradients at small probabilities [@amari1998; @mei2020].

## Limitations of causal and statistical inference

The intervention tests are repeated measurements on shared layouts, training seeds and evaluation walks. They are not independent samples from a population of rooms, and the reported sign tests or order averages quantify sensitivity conditional on the archived design [@cappe2011; @collings1994]. A replay budget changes the row's future gradient and moments even when the one-step target is matched; therefore allocation and direction can interact with subsequent belief updates. The coupled row-rate controls hold one notion of distance fixed but can drive two learners to different states, so a reversal between them does not by itself rank local directions at a common state. The flagship report's common-checkpoint factorial and hybrid-policy experiments address that gap directly [@lazaro2026].

Feasibility filters introduce selection: a pair can be exchanged only when both directions have enough capacity, and an unavailable exchange must remain blank rather than become a zero effect. More generally, the mirror-descent interpretation is local to a single row and a single step. Global optimization on a product of simplices has a row-occupancy-weighted metric and can couple rows through latent-state inference [@montufar2014; @absil2008]. Numerical precision adds a further boundary: probabilities can round to zero in float64, roots can cross zero, and compiler contraction or floating-point order can alter long trajectories [@bonnabel2013]. The continuation diagnostics preserve these failures and do not replace them with successful endpoints.

## Open methodological problems

A useful next generation of replay experiments would vary the observation model and topology as experimental factors rather than fixing five hand-constructed layouts: fewer symbols, repeated motifs, stochastic transitions, rare doors, action noise and non-stationary policies [@rabiner1989]. Budgets could be predicted online from the learner's own current state instead of copied from a donor; feasibility could be enforced by a differentiable mirror step or a trust-region solver; and the causal effect of within-row direction could be measured at fixed states across multiple optimizers, including natural-gradient and Riemannian variants [@bonnabel2013; @kivinen1997; @absil2008]. On the modeling side, jointly learned visual encoders [@nikzad2026] and richer clone-graph priors [@george2021; @raju2024] are natural extensions, provided that evaluation keeps calibration, test and goal banks separate.

## Reproducibility, code and data availability

The public repository [https://github.com/docxology/MIRAGE](https://github.com/docxology/MIRAGE) contains the complete Python and C++ source, protocol definitions, tests, manuscript sources, analysis scripts and release artifacts. This companion is archived with version DOI [10.5281/zenodo.25615073](https://doi.org/10.5281/zenodo.25615073) and concept DOI [10.5281/zenodo.25615072](https://doi.org/10.5281/zenodo.25615072); the flagship report and the verified 65-world evidence package are linked from the same repository. The historical five-layout tables, replay endpoints, movement diagnostics and branch records are distributed with the evidence bundle and can be rebuilt without retraining using the commands in the project README. The verified local campaign is preserved separately with its qualification receipt, independent readback, failure records and post-qualification continuations; no cloud receipt is claimed.

## Author contributions, funding and competing interests

Conceptualization, software, formal analysis, investigation, data curation, visualization, writing and project administration: Daniel Ari Friedman. No external funding was received and the author declares no competing interests. No human participants or animal experiments were involved. The authors of the original spherical learning study and the open-source scientific software stack are acknowledged as external inputs and infrastructure; responsibility for the audit and its interpretations remains the author's.

# Reproducibility notes

This companion uses the same evidence tree, historical verification hashes and release provenance as the flagship report. The historical replay endpoints are converted from archived matrices by deterministic scripts; no model is refitted to select a contrast. The complete archive, including the original code and data records, is retained as an external source and is not redistributed as if it were authored here.

# References {.unnumbered}

::: {#refs}
:::
