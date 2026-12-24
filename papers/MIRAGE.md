# MIRAGE {-}

## Map Inference and Recovery in Aliased Graph Environments {-}

*Optimization geometry, adaptive probability allocation and cognitive map learning under perceptual aliasing*

**Daniel Ari Friedman, Active Inference Institute · ORCID 0000-0001-6232-9096**  
Version 1.0.0 · 2026-12-24 · DOI [10.5281/zenodo.25615069](https://doi.org/10.5281/zenodo.25615069) · [https://github.com/docxology/MIRAGE](https://github.com/docxology/MIRAGE) · License CC-BY-4.0

A learner in a room with identical doors must remember how it arrived to tell them apart. Cognitive maps in the brain similarly bind local views to latent positions and headings [@okeefe1971; @moser2008; @behrens2018], while clone-structured causal graphs (CSCGs) formalize this idea by assigning several hidden states, or clones, to one observation [@george2021; @raju2024; @nikzad2026]. Learning a transition map then requires an optimizer to specialize those clones even when several hypotheses predict the same next view.

Our independent audit of the spherical learning study [@lazaro2026] asks which part of the update matters. We combine the published archive, independent CPU replays, common-checkpoint interventions and a complete 65-world benchmark to compare the distance a probability row moves with the direction it moves in. The formal analysis separates three objects that are often conflated: the exact categorical likelihood, the coordinate chart used to represent a row, and the finite optimizer step applied in that chart.

## A replay experiment {-}

Copying row distances from a separate logit run into a signed-root learner reduced active-clone recovery by **14.37 percentage points** compared with calculating distances on that learner's current path. Reassigning the same requested amounts to better-matched rows improved recovery in **25 of 25** paired runs.

| Allocation | Recovery % | Mass % | Loss, bits |
| --- | ---: | ---: | ---: |
| Native logits | 76.69 | 56.85 | 0.1842 |
| Donor replay | 75.80 | 48.18 | 0.1937 |
| Live | 90.17 | 76.27 | 0.1247 |
| Live tape | 90.17 | 76.27 | 0.1247 |
| Joint TV match | 91.02 | 76.77 | 0.1243 |
| Separate ranking | 89.35 | 72.12 | 0.1313 |

*Archived symbolic results. Recovery weights active clones. Mass weights every true pose and action equally. Loss is the independent prediction loss in bits per observation. Separate ranking allows a different permutation for each action. Joint matching couples actions.*

The live tape reproduces the live trajectory because it contains amounts from that very trajectory. This positive control does not show how to obtain those amounts on an unfamiliar path.

## Evidence boundary {-}

The table summarizes an existing five-layout study whose unit of replication is the layout, not the individual slot or replay. The expanded benchmark has a separate, audit-ready ledger in this report. Its status is **Full slot inventory**. All estimates are conditional on the frozen worlds, seeds and evaluation walks; they are not a claim about natural scenes, arbitrary aliasing structures or population-wide significance.

**Keywords:** cognitive maps · perceptual aliasing · clone-structured graphs · spherical optimization · mirror descent · natural gradient · replay interventions · reproducibility

# What changes on the sphere?

A clone-structured graph associates every observation with a group of latent states, or clones [@george2021; @raju2024]. For an inferred belief $b$ over the current clones, an action $a$ selects a transition matrix $T^{(a)}$. Summing predicted mass over the next observed group gives the observation likelihood; renormalizing within that group gives the belief for the following step. This is the familiar hidden Markov filtering recursion [@rabiner1989], sharpened by the requirement that different clones of the same symbol represent distinguishable futures.

## The aliased filtering model

Let $o(c)$ denote the observation emitted by clone $c$, and let $\mathcal{C}(y)=\{c:o(c)=y\}$. For a sequence of observations $y_{1:T}$ and actions $a_{1:T}$ given an initial symbol $y_1$, the predictive recursion is

\begin{equation}\label{eq:filter}
\hat b_t(j)=\sum_{i} b_{t-1}(i)\,T^{(a_t)}_{ij},\qquad
Z_t=\sum_{j\in\mathcal{C}(y_t)}\hat b_t(j),\qquad
b_t(j)=\frac{\hat b_t(j)}{Z_t}\,\mathbf{1}\{o(j)=y_t\},
\end{equation}

with $b_1$ uniform on $\mathcal{C}(y_1)$ and $Z_t=P(y_t\mid y_{1:t-1},a_{1:t})$. The full-sequence negative log-likelihood is

\begin{equation}\label{eq:nll}
\mathcal{L}_{\mathrm{seq}}(\theta)=-\sum_{t=2}^{T}\log Z_t(\theta),
\end{equation}

whereas the finite-window learner restarts beliefs on sampled chunks of length 32 and minimizes the average chunk negative log-likelihood. The two objectives have different boundary terms and effective horizons even when they share the same transition parameterization. Online EM and recursive prediction-error methods make the same distinction in a different notation [@cappe2011; @collings1994].

\begin{definition}\label{def:cscg}
A clone-structured aliased model consists of a finite clone set $\mathcal{C}$ with an observation map $o:\mathcal{C}\to\mathcal{Y}$, a finite action set $\mathcal{A}$, and row-stochastic transition matrices $T^{(a)}\in[0,1]^{|\mathcal{C}|\times|\mathcal{C}|}$ for $a\in\mathcal{A}$. A clone $j$ is compatible with observation $y$ when $o(j)=y$; filtering follows Eq. \eqref{eq:filter} with $b_1$ uniform on $\mathcal{C}(y_1)$. The model is observationally equivalent to another under any bijection of clones that preserves $o$ and the induced action-observation process.
\end{definition}

This procedure lets two histories that end with the same view predict different successors. Several latent graphs can also give similar likelihoods: splitting a hidden state into duplicate clones, or permuting clones within a symbol, can leave every observable probability unchanged. That non-identifiability makes a prediction score insufficient to establish structural recovery, and it motivates evaluating fixed pose–action mass alongside active-clone recovery.

## A row-level calculation

For one action and source clone let $p$ be the supported row, $g$ its loss gradient and $h_i=g_i-\sum_j p_jg_j$ the centered gradient. Logits $z$ and signed roots $x$ encode the same row as

\begin{equation}\label{eq:charts}
p_i=\frac{e^{z_i}}{\sum_j e^{z_j}},\qquad
p_i=\frac{x_i^2}{\lVert x\rVert^2}.
\end{equation}

For the signed-root chart on a row of norm $r=\lVert x\rVert$, differentiation gives the coordinate gradient and the ambient row identities

\begin{equation}\label{eq:grad}
\frac{\partial L}{\partial z_i}=p_i h_i,\qquad
\frac{\partial L}{\partial x_i}=\frac{2x_i}{r^2}h_i,\qquad
g_i=-\frac{\xi_i}{p_i},
\end{equation}

where $\xi$ denotes posterior-expected transition counts for the row and $g$ is the gradient with respect to $p$ on the positive support.

\begin{proposition}\label{prop:grad}
For a categorical row on its positive support, let $\xi$ be posterior-expected counts, $C=\sum_i\xi_i$, $p$ the row and $h_i=g_i-\sum_j p_jg_j$. Then $h_i=C-\xi_i/p_i$, $-p_i h_i=\xi_i-Cp_i$, and the negative log-likelihood gradient with respect to logits is $p_i h_i$. With $x_i$ unrestricted and $p_i=x_i^2/\sum_j x_j^2$, the coordinate gradient is $2x_i h_i/\lVert x\rVert^2$ and is orthogonal to $x$.
\end{proposition}

The proof is the chain rule: $\partial p_j/\partial z_i=p_i(\delta_{ij}-p_j)$, and $\partial p_j/\partial x_i=2x_i(\delta_{ij}-p_j)/\lVert x\rVert^2$, so contracting with $g$ yields Proposition \ref{prop:grad}. Its Fisher-geometric interpretation is equally direct. On the open orthant the categorical Fisher metric for a row pulls back to the Euclidean metric on the sphere of radius $r$:

\begin{equation}\label{eq:fisher}
\sum_i\frac{(dp_i)^2}{p_i}=\sum_i (dx_i)^2,\qquad
p_i=\frac{x_i^2}{\lVert x\rVert^2}.
\end{equation}

\begin{proposition}\label{prop:fisher}
For a row represented by $p_i=x_i^2/\lVert x\rVert^2$ with all $x_i>0$ and fixed norm, the Fisher–Rao line element $\sum_i (dp_i)^2/p_i$ equals $\sum_i dx_i^2$ in the ambient coordinates and $\sum_i du_i^2$ on the tangent sphere at norm $2$. At the boundary $x_i=0$ the differential loses rank, so local curvature alone does not determine the behavior of finite or adaptive steps.
\end{proposition}

This is a categorical metric per row. A joint transition model can weight rows by occupancy and couple them through latent-state inference [@montufar2014]; natural-gradient methods exploit the same Fisher geometry in statistical learning [@amari1998]. If every state emits the same symbol, however, the observed sequence is constant under every transition matrix: its Fisher information is zero while the interior row metric is nonzero. The distinction matters when interpreting the title of the spherical study.

A rare destination attenuates the logit gradient more strongly than the signed-root gradient. Adam then divides by a running estimate of gradient magnitude [@kingma2015], and its finite-step behavior is not described by local curvature alone [@reddi2018; @montufar2014]. Consequently these derivatives, by themselves, cannot predict either the size or the direction of a finite probability update.

## What the audit adds

Squared spherical transition coordinates appeared in recursive hidden Markov model estimation decades ago: Collings, Krishnamurthy and Moore estimated $a(i,j)=s(i,j)^2$ with each transition row constrained to a sphere, and Collings and Rydén developed a related maximum-likelihood gradient method [@collings1994; @collings1998]. The substitution $u=2s$ makes the forward parameterization identical to Eq. \eqref{eq:charts}. Earlier analyses also connect reparameterization to mirror descent [@amid2020], study Hadamard and sphere parameterizations of the simplex [@li2021], and examine slow escape from small softmax probabilities [@mei2020]. Exponentiated gradient and mirror descent provide the classical comparator flows [@kivinen1997; @beck2003], while stochastic Riemannian optimization supplies the finite-step background [@absil2008; @bonnabel2013].

The empirical question here is therefore narrower and sharper: under strong aliasing, with fixed data, support, initialization and training budget, does an adaptive update in signed-root coordinates recover a more useful transition graph than a matched logit update, and which part of the resulting difference is due to probability allocation rather than within-row direction? The answer must respect the distinction between exact likelihood [@rabiner1989; @cappe2011], coordinate geometry [@collings1994; @amari1998; @montufar2014], optimizer dynamics [@kingma2015; @reddi2018], and observable equivalence of latent graphs [@george2021; @raju2024].

We preserve the published analysis, the independent historical experiments and the new benchmark as separate records. The authors' archive is an external input for reproducing published results [@lazaro2026]. The remainder of the paper states the estimands and intervention definitions, reports the paired empirical results, documents the prospective 65-world protocol, and confines interpretation to the frozen roster and the numerical experiments actually performed.

# Related work and scholarly context

## Aliasing, clone states and cognitive maps

Perceptual aliasing is the central obstacle in partially observable sequence models: different underlying states produce the same observation, so a Markov model over observations alone cannot predict which successor follows an action [@rabiner1989]. The CSCG framework addresses this by allowing several clone states to share an emission and by learning transition structure through a likelihood-based objective [@george2021]. Raju et al. extend clone-structured latent-sequence models into a theory of hippocampal function [@raju2024], and recent differentiable CSCGs learn visual encoders end to end rather than fixing a front end [@nikzad2026]. In neuroscience, place and grid fields provide biological evidence for spatial representations that are not simple copies of sensory input [@okeefe1971; @moser2008], and the broader cognitive-map literature links such representations to flexible, inference-based behavior beyond spatial navigation [@behrens2018].

Our study does not claim to introduce clone states, spherical HMM parameterizations or cognitive-map planning. It asks a more specific optimization question inside this established modeling family: when observation evidence is held fixed, can two coordinate choices induce measurably different recovered graphs, and can that difference be attributed to the allocation of probability mass across rows or to the within-row direction of movement?

## Geometry and optimization on the simplex

The map $p_i=x_i^2/\sum_j x_j^2$ turns the positive orthant of the sphere into the relative interior of a probability simplex. It is closely related to the Hadamard parameterization used for constrained optimization [@li2021] and to squared spherical transition rows in recursive HMM identification [@collings1994; @collings1998]. Proposition \ref{prop:fisher} is a row-wise Fisher–Rao statement; conditional probability polytopes have a richer information geometry once shared parameters across rows are taken into account [@montufar2014]. Natural-gradient methods [@amari1998] and mirror-descent analyses [@beck2003; @amid2020] clarify why coordinate choices alter the geometry seen by a finite optimizer even when the forward map is unchanged.

The dual scaling behavior of softmax is equally relevant. A tiny probability $p_i$ multiplies the logit gradient and its moments, slowing the escape of logits from low-probability regions [@mei2020]. Exponentiated gradient uses multiplicative updates in probability space and has a long history in online prediction [@kivinen1997], while stochastic Riemannian optimization gives conditions under which manifold steps track descent directions [@absil2008; @bonnabel2013]. Adam [@kingma2015] and its convergence analyses [@reddi2018] show that adaptive diagonal preconditioning can depart from ordinary gradient descent; the present audit measures those departures rather than assuming either convergence or equivalence.

## Estimation, planning and numerical dynamics

Online EM and recursive prediction-error methods update transition parameters from streaming observations [@cappe2011; @collings1994], whereas the clone-graph studies use batch or minibatch training followed by a calibration and planning stage [@george2021; @raju2024]. The MIRAGE benchmark includes clone EM, online EM, exponentiated gradient, GRU sequence models [@chung2014] and causal Transformers [@vaswani2017] as comparators, with proper scoring rules for probabilistic forecasts [@gneiting2007]. This broader panel is descriptive: different learners are compared only on a common fixed decoder and evaluation walk, and architectural differences are not isolated by a single optimizer contrast.

Finally, the historical bridge from local plasticity to macroscopic weight distributions illustrates why local multiplicative rules need not yield simple global predictions [@loewenstein2011]. We use that analogy only to motivate the empirical separation of local gradient factors, optimizer memory and finite movement; the present experiments do not measure synaptic plasticity or identify biological learning rules.

# Positioning of this audit

The audit makes four bounded contributions. First, it records the direct historical precedent for spherical squared transition coordinates and corrects any impression that the coordinate map itself is new [@collings1994; @collings1998]. Second, it proves and numerically checks row-level identities that separate the ambient gradient, the logit gradient and the Fisher metric [@amari1998; @montufar2014]. Third, it isolates finite movement, row allocation and within-row direction through matched optimizers, shared checkpoints and replay budgets. Fourth, it preserves the empirical boundary between archived symbolic results, development reruns, the complete 65-world benchmark and the unfinished historical cloud snapshot; the companion report and evidence ledger retain the complete accounting.

# Distance, direction and causal contrasts

For each action and source clone, write $p,q\in\Delta^{K-1}$ for the supported old and proposed destination distributions. We measure movement by total variation (TV) and, as a sensitivity metric, by Hellinger distance. A policy specifies both a row budget and a within-row direction, which we formalize as follows.

\begin{definition}\label{def:policy}
Let $p\in\Delta^{K-1}$ be a supported probability row. An admissible finite-step policy is a map $p\mapsto q\in\Delta^{K-1}$ whose row budget $b=d_{\mathrm{TV}}(p,q)$ and unit-TV direction $d=(q-p)/b$ satisfy $d_i\ge -p_i/b$ whenever $b>0$ (equivalently $q\ge0$). A row-allocation policy selects the budgets $b$; a direction policy selects the normalized vectors $d$. Two policies are movement-matched when they produce equal budgets for every controlled row, and direction-matched when they produce equal $d$ and equal budgets.
\end{definition}

\begin{equation}\label{eq:metrics}
d_{\mathrm{TV}}(p,q)=\tfrac12\sum_i |q_i-p_i|,
\qquad
H(p,q)=\frac{1}{\sqrt{2}}\left\|\sqrt{q}-\sqrt{p}\right\|_2 .
\end{equation}

TV bounds the mass transferred between destinations and is insensitive to small changes near zero; Hellinger penalizes relative changes near the boundary. Both define bounded row budgets and can be matched across optimizers. Equal mean TV permits very different allocations across rows, and equal allocation permits different directions within a row. The causal question is therefore not whether roots and logits differ, but which decomposition of the finite update accounts for the difference.

## The post-Adam operator

The prospective intervention in the benchmark modifies a logit direction after Adam has updated its moments [@kingma2015; @lazaro2026]. For a supported row of width $K$, let $u$ be the bias-corrected Adam descent direction and $p$ the current row. With a cosine learning-rate schedule $\eta_t$, the rescaled update is

\begin{equation}\label{eq:post}
w_i=\operatorname{clip}\!\left((Kp_i)^{-1/2},\,\tfrac14,\,4\right),
\qquad
z_i' = z_i + \eta_t\, w_i\left(u_i-\sum_j p_j u_j\right).
\end{equation}

The probability-weighted centering removes a shared logit offset before coordinate-wise rescaling. Small probabilities receive larger multipliers until clipping, which can amplify useful evidence but also noise. The operator stores logits and ordinary logit moments; it changes neither the input gradient nor the moment recursion. The matched-rescaling and shuffled-weight controls restore the native logit step's mean TV or permute weights within rows, so that movement magnitude and systematic pairing with $p_i$ are separated. This is a local finite-step intervention, not a claim that the continuous-time gradient flow differs between coordinates.

## Symmetry, crossing and momentum

For each row let $x$ be a signed-root vector, $p_i=x_i^2/\lVert x\rVert^2$ and $m$ the first Adam moment. For any diagonal sign matrix $D=\operatorname{diag}(\pm1)$, the transformation

\begin{equation}\label{eq:fold}
x\mapsto Dx,\qquad m\mapsto Dm,\qquad v\mapsto v
\end{equation}

leaves $p$ and the squared-gradient accumulator $v$ unchanged. Adam's next direction transforms by $D$ and row normalization commutes with $D$, so folding a negative coordinate to its positive magnitude while reflecting the first moment is an exact change of representation. Folding without reflecting $m$, by contrast, changes future steps. A sign crossing can therefore matter through its effect on optimizer memory even when the instantaneous probability table is unchanged. We use this distinction to test whether stored signs or future movement explain the empirical advantage.

## Archived single-room interventions

| Optimizer | Recovery % | Mass % |
| --- | ---: | ---: |
| Native logits | 77.52 | 58.72 |
| Signed roots | 99.95 | 99.94 |
| Fold and reflect | 99.95 | 99.94 |
| Fold only | 88.30 | 69.51 |
| Mean TV roots | 94.71 | 78.62 |
| Row TV logits | 77.55 | 58.27 |
| Row TV roots | 75.55 | 46.97 |

*Each row averages the same five training seeds. The mean TV intervention follows the logit budget. Row TV uses coupled feasible step lengths. These treatments constrain different aspects of the update.*

The table compares native updates, sign-folded variants, mean-TV-matched roots and coupled row-TV rules in one 80-pose development room. The paired learners start from the same matrices and minibatch streams, but once their probabilities diverge, later gradients and moments differ. A matched aggregate budget therefore does not hold the two trajectories at a common state. We report those contrasts as descriptions of complete training rules, not as estimates of a pure local sign effect.

## Repeated swaps across five layouts

At each step each hybrid computed both proposals on its own training path. The row allocation came from one proposal and the normalized within-row change from the other. Feasibility is imposed through a common capacity bound, described in the companion paper, so that a requested budget cannot move a destination probability below zero.

| Allocation | Logit dir. % | Root dir. % | Gain, pp |
| --- | ---: | ---: | ---: |
| Logit | 77.31 | 90.96 | 13.65 |
| Root | 71.42 | 92.05 | 20.63 |

The mean direction contrast was **+17.14 points**. The mean allocation contrast was **-2.40 points**. The interaction was **+6.99 points**. Imposing common feasibility changes the proposals, so the first and last entries are constrained hybrids rather than unmodified native optimizers.

The single-room row-matching reversal cannot, by itself, identify the better direction. The paired learners rapidly reach different tables. A common checkpoint permits a local comparison before that divergence, and decomposing a policy into allocation and direction at fixed checkpoints then reveals whether an effect that survives long training is already visible in a single update.

## Paired estimands and uncertainty

For a pair of arms $(A,B)$, world $w$ and seed $s$, let $\Delta_{w,s}(A-B)$ be the difference in the pre-specified score on the evaluation walk. The reported world effect is

\begin{equation}\label{eq:paired}
\widehat\Delta_w(A-B)=\frac{1}{5}\sum_{s=0}^{4}\Delta_{w,s}(A-B),
\qquad
\widehat\Delta(A-B)=\frac{1}{W}\sum_{w=1}^{W}\widehat\Delta_w(A-B),
\end{equation}

where $W=48$ held-out worlds per observation track and seeds are paired across arms. Equally weighting seeds within a world and worlds within a track keeps a layout from receiving more weight merely because it retains more active clones or more evaluation pairs. We also inspect fixed pose–action mass, predictive loss, localization and failure counts [@gneiting2007]. Exact paired sign tests and leave-one-world and leave-one-seed ranges describe sensitivity; they are not substitutes for new layouts or independent replications.

# How portable are replay budgets?

The original replay study holds the signed-root learner's update rule fixed. A second optimizer supplies requested movement for every source clone and action. The donor calculates it on another trajectory. The live alternative calculates it on the recipient trajectory. This is a *budget-transfer* experiment: the recipient keeps its own direction and receives a scalar row budget $b_{a,i}$ from either a donor vector $b^{\mathrm{donor}}$ or its own current proposal $b^{\mathrm{live}}$.

| Layout | Replay % | Live % | Joint % | Gap, pp |
| --- | ---: | ---: | ---: | ---: |
| Original | 75.13 | 90.31 | 91.27 | +15.18 |
| Shuffled | 83.02 | 98.18 | 97.88 | +15.16 |
| Partition | 76.85 | 90.62 | 91.74 | +13.77 |
| Strip | 75.04 | 90.32 | 91.03 | +15.28 |
| Ring | 68.96 | 81.40 | 83.19 | +12.45 |

*Archived active-clone recovery. Each layout contributes five seeds. The final column subtracts donor replay from live feedback before rounding. Joint matching uses one within-symbol assignment shared across actions.*

## Dissecting the gap

We exchanged three inputs to the movement calculator. The base probability table determines where a candidate update starts. The gradient provides current evidence. The two Adam moments summarize past evidence. Every input can come from either trajectory. For a set of factors $S$ taken from the recipient and the remaining factors taken from the donor, let $f(S)$ be final recovery under the corresponding mixed calculation [@cappe2011; @collings1994]. The order-averaged marginal contribution of a factor $i\in\{P,G,H\}$ is

\begin{equation}\label{eq:switch}
\tau_i=\frac{1}{6}\sum_{\pi\in\mathfrak{S}_3}
\left[f(S_\pi\cup\{i\})-f(S_\pi)\right],
\end{equation}

where $S_\pi$ are the recipient factors already switched before $i$ in permutation $\pi$. Averaging over all six orders assigns shared interactions symmetrically; it is an arithmetic decomposition of the observed endpoints, not an additive physical mechanism.

| Input | Original, pp | Repaired, pp |
| --- | ---: | ---: |
| Base table | +11.17 | +10.91 |
| Gradient | +1.94 | +2.07 |
| History | +1.26 | +1.39 |

*Contributions average the marginal switch across all six orders, in percentage points. The repaired analysis redistributes unmet movement for the donor-base-only condition.*

The base table accounts for the largest order-averaged change under this design. Its contribution includes interactions with the evolving gradient and optimizer state. It cannot be read as a unique fraction caused by physical clone misidentification. A clone permutation that leaves observable likelihoods unchanged is a symmetry of the likelihood, so matching by index alone is not a test of semantic identity [@george2021; @raju2024]. The joint assignment control uses the recipient's current requests and therefore has access to feedback; it is a diagnostic upper bound on how much better row targeting can look, not a deployable optimizer rule.

The archive contains 1,050 replay endpoints, including repeated fits. Their shared layouts, seeds and evaluation walks rule out treating each row as an independent replicate. The companion paper reports controls for timing, identity and numerical feasibility.

## What the experiment identifies

Three conclusions survive the controls. First, copying row budgets across trajectories is systematically worse than recomputing budgets on the receiving trajectory, and the gap is distributed across layouts with the same sign. Second, the gap is not explained by a single scalar arithmetic factor: swapping the probability base, the current gradient and the prior moments all change the result, with the base table contributing most under this design. Third, much of the apparent advantage of a fixed coordinate system is an *adaptive allocation* phenomenon: the same budget rule can move mass toward informative rows, but which rows are informative changes as the learner's beliefs and clone usage change. This reading is consistent with the row-wise Fisher-geometric picture and with the softmax attenuation analysis of Mei et al. [@mei2020; @montufar2014], while leaving open how much of the effect transfers to larger aliasing structures.

## Relation to prior replay analyses

Replay studies in sequence learning typically distinguish *what* is replayed from *how much* is replayed. Here the donor is not a fixed dataset of trajectories but an online Adam state computing normalized row budgets. The four-way switch therefore resembles a counterfactual mediation analysis more than a standard ablation: each endpoint is generated by a separate stochastic optimization run, and the interventions change later beliefs, moments and data coverage. This is why the archived table averages across five layouts and five seeds and why the companion paper adds common-checkpoint interventions in which the state is held fixed before the one-step intervention [@lazaro2026].

The accent on adaptation also connects the CSCG results to mirror-descent and natural-gradient traditions [@amid2020; @amari1998; @beck2003]. In those literatures, the geometry of the parameter space determines the direction of steepest descent, while the step size controls how far the update travels. Our decomposition separates the budget (step length) from the direction (normalized probability change), and it shows that the ranking of optimizers at a fixed budget need not agree with their ranking under adaptive step sizes. The empirical tables should therefore be read as statements about finite trajectories with specified schedules, not as universal claims about spherical versus Euclidean geometry.

# Expanded benchmark protocol

## Worlds and observation tracks

The design keeps the five historical worlds and adds rooms, mazes and directed graphs. Each family crosses 80 or 160 poses with five or ten observation symbols. Each combination contributes one development world and four held-out worlds. We pair the symbolic and rendered tracks by world and seed.

A 32-by-32 pixel view shows local materials and visible portals. The shared encoder fits a twelve-component projection and ten prototypes on development frames alone. A code can merge two wall colors or distinguish headings at a doorway. For every world the diagnostic record includes code occupancy and behavioral equivalence classes. A bin with more than 32 poses exceeds the one-clone-per-pose capacity.

Topology and observation assignments both vary between the two aliasing levels. We use them as separate test conditions. A comparison across levels does not isolate the causal effect of aliasing. All worlds are synthetic finite-state systems, and every evaluation walk is a deterministic function of a fixed seed rather than a sample from a natural-image distribution.

## Comparisons and endpoints

The planned comparisons include softmax and signed-root Adam [@kingma2015; @collings1994], exponentiated gradient [@kivinen1997], clone-graph expectation maximization and online EM [@cappe2011; @george2021], a GRU [@chung2014] and a causal Transformer [@vaswani2017]. Training uses windows of 32 transitions and batches of 64. Training walks sample actions uniformly at random. Predictors receive observations and actions. A separate diagnostic uses training poses to study clone correspondence; this is an oracle diagnostic and is never available to a learner's training loss. Some walks can miss true poses even when they cover every observed transition block. Support is a learned property of training data, not a guarantee that every evaluation transition has positive probability.

All models share tests of next-observation loss, three-step forecasting and localization with a symbol-conditioned linear readout. The forecast integrates unseen intermediate observations. Neural predictors receive no explicit-transition recovery score. Structural evaluation decodes clones using calibration data and weights them using another walk; predictions are then scored on independent evaluation walks. Planning evaluates navigation from a known pose using the decoded graph, which measures graph utility under a supplied localization assumption rather than end-to-end visual navigation.

## Prospective test and primary estimand

Let $p^{\mathrm{post}}_{w,s,a,x}$ be the calibrated probability of the true successor pose summed over active destination clones for source pose–action pair $(x,a)$ in world $w$ and seed $s$. The primary outcome is the mean probability assigned to the true successor over all pose–action pairs after 2,000 updates. Define the paired world-track effect

\begin{equation}\label{eq:primary}
\Delta^{(k)}_{\mathrm{post}-\mathrm{logit}}
=\frac{1}{48}\sum_{w=1}^{48}\frac{1}{5}\sum_{s=0}^{4}
\left[\frac{1}{3P}\sum_{a,x} p^{\mathrm{post}}_{w,s,a,x}
-\frac{1}{3P}\sum_{a,x} p^{\mathrm{logit}}_{w,s,a,x}\right],
\end{equation}

where $P$ is the number of poses in world $w$, the sum runs over poses $x$ and actions $a$, and the evaluation walk is fixed per world and seed. The hypothesis is $\Delta_{\mathrm{post}-\mathrm{logit}}>0$ if post-Adam rescaling helps, and we report the sign, magnitude, world counts and paired-seed denominators regardless of the observed direction.

The proposed method rescales the centered logit step after Adam has updated its moments as in Eq. \eqref{eq:post}. The companion paper specifies the operator and its controls. Development runs guide implementation checks and are never included in the held-out contrast. The held-out comparison averages paired seeds within each world and then gives worlds equal weight within an observation track. Any comparison that loses a full seed set must disclose the affected world count; failure rows remain in the ledger and receive no score [@gneiting2007].

## Scope of inference

The 48 held-out worlds per track are fixed designs, not a random sample from a population of cognitive maps. Seeds characterize training stochasticity conditional on those layouts. Consequently the paper emphasizes paired effect sizes, signs and sensitivity ranges rather than treating individual slots, clones or poses as independent replications. The broader scholarly framing connects the benchmark to aliased sequence models and cognitive maps [@george2021; @raju2024; @rabiner1989], but the formal estimand is deliberately narrower than a claim about biological or natural-scene learning.

# What the new runs establish

## Full slot inventory

| Split | Planned | Complete | Failed | Absent |
| --- | ---: | ---: | ---: | ---: |
| Historical | 5,950 | 5,918 | 32 | 0 |
| Development | 14,280 | 14,261 | 19 | 0 |
| Heldout | 57,120 | 57,045 | 75 | 0 |

*Counts refer to study slots. Complete includes reused references and checkpoint diagnostics. Failed counts numerical failures. Absent includes unstarted slots, interrupted work and any records excluded from this snapshot. Excluded fits with a short or unspecified horizon total 0. A slot count cannot serve as the number of independent experimental units.*

## Prospective analysis

Paired change in correct successor mass, in percentage points. Each included world has all five paired seeds. Positive changes favor rescaling. Native and TV compare ordinary and matched rescaling with logits. Shuffle tests the placement of scales. TV shuffle repeats that test at matched movement. The planned denominator is 48 worlds per track.

| Track / contrast | Worlds | Change | Positive |
| --- | ---: | ---: | ---: |
| Symbolic / Native | 48 | -9.62 | 0 |
| Symbolic / TV | 48 | -12.35 | 0 |
| Symbolic / Shuffle | 48 | -11.57 | 0 |
| Symbolic / TV shuffle | 48 | -12.26 | 0 |
| Visual / Native | 48 | -7.63 | 0 |
| Visual / TV | 48 | -9.74 | 0 |
| Visual / Shuffle | 48 | -9.21 | 0 |
| Visual / TV shuffle | 48 | -9.49 | 0 |

### Additional held-out contrasts

The table below completes the pre-specified contrast set on the 48 held-out worlds per track from the verified local campaign. Entries are paired mean differences in correct-successor probability mass in percentage points; positive values favor the named arm over ordinary logits. Every included world contributes all five paired seeds. The EG denominator reflects three symbolic held-out fits that terminated with numerical failures; no failed outcome is replaced by zero.

| Track | Arm vs logits | Change (pp) | Positive worlds | Scored pairs | Failures |
| --- | --- | ---: | ---: | ---: | ---: |
| Symbolic | Post-Adam rescaling | -9.62 | 0/48 | 240/240 | 0 |
| Symbolic | Matched post-Adam | -12.35 | 0/48 | 240/240 | 0 |
| Symbolic | Shuffled rescaling | +1.95 | 40/48 | 240/240 | 0 |
| Symbolic | Matched shuffled | -0.09 | 26/48 | 240/240 | 0 |
| Symbolic | Square-root signal to logits | +17.25 | 48/48 | 240/240 | 0 |
| Symbolic | Signed roots | +47.35 | 48/48 | 240/240 | 0 |
| Symbolic | Clone EM | +28.25 | 48/48 | 240/240 | 0 |
| Symbolic | Exponentiated gradient | -35.87 | 0/47 | 237/240 | 3 |
| Visual | Post-Adam rescaling | -7.63 | 0/48 | 240/240 | 0 |
| Visual | Matched post-Adam | -9.74 | 0/48 | 240/240 | 0 |
| Visual | Shuffled rescaling | +1.59 | 43/48 | 240/240 | 0 |
| Visual | Matched shuffled | -0.25 | 20/48 | 240/240 | 0 |
| Visual | Square-root signal to logits | +20.32 | 48/48 | 240/240 | 0 |
| Visual | Signed roots | +45.93 | 48/48 | 240/240 | 0 |
| Visual | Clone EM | +34.02 | 48/48 | 240/240 | 0 |
| Visual | Exponentiated gradient | -42.71 | 0/48 | 240/240 | 0 |

*Source: verified local MIRAGE 1.0.0 campaign analysis (`world_effects.csv`, 48 held-out worlds per track, five paired seeds per world). Control-arm failures remain in the inventory and receive no score.*

### Secondary endpoints

Correct-successor mass is the pre-specified primary endpoint, but a complete interpretation checks whether the ranking depends on the scoring metric. For post-Adam rescaling, the direction is negative on every secondary endpoint and track. Signed roots improve active-clone recovery, localization and predictive loss in both tracks.

| Track | Contrast vs logits | Active-clone recovery (pp) | Localization (pp) | Next-observation bits (lower better) | Three-step bits (lower better) |
| --- | --- | ---: | ---: | ---: | ---: |
| Symbolic | Post-Adam | -7.68 (0/48) | -7.15 (0/48) | +0.0989 (48/48 worse) | +0.1922 (46/48 worse) |
| Symbolic | Signed roots | +35.34 (48/48) | +29.30 (48/48) | -0.3951 (0/48 worse) | -0.9673 (0/48 worse) |
| Visual | Post-Adam | -6.21 (0/48) | -5.10 (0/48) | +0.1181 (48/48 worse) | +0.2097 (48/48 worse) |
| Visual | Signed roots | +32.12 (48/48) | +28.86 (48/48) | -0.4088 (1/48 worse) | -0.9298 (1/48 worse) |

*Positive bit differences mean larger loss for the named arm; parenthetical counts give the number of worlds in the indicated direction.*

## Limits of interpretation

A comparison of final recovery combines the immediate change with all subsequent learning. Checkpoint interventions hold the starting state fixed but answer a shorter-horizon question [@amari1998; @montufar2014]. Both can change sign across training stages. The distinction between local gradient geometry, adaptive preconditioning and finite movement is therefore not a technicality: it determines whether a result is evidence about a coordinate chart, an optimization algorithm or a particular schedule.

Equally weighted pose–action scores protect against a learner appearing better by retaining fewer active clones. A decoder without calibration coverage can still score poorly even when predictions are good. The evaluation should expose coverage, clone capacity, prediction loss and navigation success alongside structural recovery. Non-identifiability remains: permuting clones within a symbol or duplicating a latent state can preserve observable likelihoods [@george2021; @raju2024]. Even an exact decoded graph is a predictive quotient of the latent process, not proof of a unique hidden-state decomposition.

The images are synthetic. Their observation entropy and usable context differ from the symbolic task. Compare learners within each track and report paired differences across representations; neither track establishes performance on natural scenes, changed transition dynamics or biological tissue. The companion paper documents the intervention definitions, feasibility constraints and replay diagnostics. All empirical estimates are conditional on the fixed 65-world roster, the frozen encoder and the published evaluation walks [@lazaro2026].

# Development checks

Training used seeds 0–4 on the same 80-pose development room (`rooms-80-5-0`). Each entry below gives the mean probability mass on the correct successor (%) after 2,000 updates.

| Track | Logits | Rescaled | Matched | Matched shuffle | Roots |
| --- | ---: | ---: | ---: | ---: | ---: |
| Symbolic | 43.42 | 26.25 | 22.70 | 45.38 | 96.63 |
| Visual | 74.04 | 65.49 | 62.67 | 73.46 | 99.98 |

## Paired changes within the room

Entries give the mean difference in percentage points, followed by the number of strictly positive differences among five seeds. A missing partner removes that contrast for the track (n/a).

| First rule minus second | Symbolic | Visual |
| --- | ---: | ---: |
| Rescaled − logits | -17.17 (0/5) | -8.55 (0/5) |
| Matched rescaling − logits | -20.72 (0/5) | -11.37 (0/5) |
| Rescaled − shuffle | -18.70 (0/5) | -7.78 (0/5) |
| Matched rescaling − matched shuffle | -22.68 (0/5) | -10.79 (0/5) |
| Roots − logits | +53.21 (5/5) | +25.94 (5/5) |
| Matched roots − logits | +53.57 (5/5) | +25.93 (5/5) |
| Live − donor replay | +42.07 (5/5) | +21.63 (5/5) |
| Joint assignment − donor replay | +41.52 (5/5) | +22.31 (5/5) |
| LR − LL | +45.59 (5/5) | +24.99 (5/5) |
| RL − LL | -13.67 (0/5) | -10.59 (0/5) |
| LR − RL | +59.25 (5/5) | +35.58 (5/5) |

Rescaling changes the logit direction after Adam. Matched rules target the native logit step's mean TV. Shuffling permutes the multipliers within rows. Joint assignment uses current requests to place donor amounts.

For repeated interventions, the first letter sets the allocation, the second the direction (L for logits, R for roots). Relative to LL, LR changes direction and RL changes allocation. Their difference combines both changes and all later trajectory divergence.

**Scope.** These five seeds measure variation in one room. They cannot establish performance on other layouts. Changing the observation track can alter code occupancy, model size and the difficulty of localization.

# Comparable prediction tasks

## A shared baseline panel

Held-out worlds with full paired baselines. Results are conditional on successful training.

| Learner | Worlds | Next | Third | Pose % |
| --- | ---: | ---: | ---: | ---: |
| Symbolic / Logit | 47 | 0.5299 | 1.0655 | 55.4 |
| Symbolic / Root | 47 | 0.1542 | 0.1361 | 84.7 |
| Symbolic / EG | 47 | 1.3018 | 2.0175 | 27.5 |
| Symbolic / EM | 47 | 0.2018 | 0.3087 | 73.4 |
| Symbolic / GRU | 47 | 0.4910 | 0.9298 | 55.6 |
| Symbolic / Transformer | 47 | 0.6201 | 1.3493 | 40.2 |
| Visual / Logit | 48 | 0.5618 | 1.0443 | 63.9 |
| Visual / Root | 48 | 0.1530 | 0.1144 | 92.8 |
| Visual / EG | 48 | 1.7147 | 2.5190 | 33.4 |
| Visual / EM | 48 | 0.1777 | 0.1854 | 86.6 |
| Visual / GRU | 48 | 0.4657 | 0.7406 | 72.4 |
| Visual / Transformer | 48 | 0.7050 | 1.3472 | 52.2 |

Only worlds with all six baselines at the planned horizon enter the panel for a given observation track. The selection rule removes differences in which worlds contribute to each learner. It can still omit worlds that proved difficult for one learner. The full ledger retains numerical failures.

## How to interpret the scores

**Next** is the average surprise of the next observation in bits. For an evaluation walk with predictions $\hat p_t$ and observations $y_{t+1}$, it is

\begin{equation}\label{eq:next}
L_{\mathrm{next}}=-\frac{1}{N}\sum_{t=1}^{N}\log_2 \hat p_t(y_{t+1}\mid h_t,a_{t+1}),
\end{equation}

where $h_t$ is the learner's available history or finite window. Lower values indicate more probability on the observed outcome. This is a proper scoring rule for probabilistic forecasts [@gneiting2007].

**Third** is surprise three actions ahead. It evaluates the final target while integrating over the two intermediate observations; a model that depends on seeing each intermediate cue may predict well one step ahead and poorly over this horizon. The forecast is a marginal likelihood over latent intermediate observations, not a plug-in prediction using the true intermediate views.

**Pose** reports the percent of correctly decoded positions and headings, or graph states, using a calibrated linear readout conditioned on the observed symbol. Localization performance depends on which states the calibration walk covers and whether the decoder uses training-only or test data; the benchmark fixes calibration and evaluation walks so that the readout is not refit to the test trajectory. It measures how much state information the chosen representation makes linearly accessible, not whether the representation is a unique map.

Neural hidden states and clone beliefs can both support these tasks [@chung2014; @vaswani2017]. Only explicit transition models enter the structural, navigation and row-intervention analyses. Low predictive loss does not by itself establish that the learner recovered a graph suitable for planning: a predictive model can average over aliased states, while a planner must represent the distinctions needed for counterfactual actions. Conversely, a graph can score well on active-clone argmax accuracy while assigning little probability mass to the true successor, which is why the benchmark reports fixed-pair mass and predictive loss alongside structural recovery.

# Discussion and conclusions

## What the replication and interventions establish

The spherical learner is not a new coordinate system: squared spherical transition rows were already used for recursive hidden Markov identification in the 1990s [@collings1994; @collings1998], and the map from positive roots to the simplex is closely related to mirror-descent reparameterizations and Hadamard parameterizations [@amid2020; @li2021]. What the present work establishes is narrower and empirically sharper. Under a fixed aliased clone graph, matched data, matched initialization and matched optimization budgets, the signed-root Adam update recovers the transition graph far more reliably than ordinary softmax logits: the local 65-world campaign (48 held-out worlds per track) gives **+47.35 percentage points** on symbolic observations and **+45.93 points** on visual codes in correct-successor mass, with all **48/48** held-out worlds positive in each track and complete 240/240 paired-seed scoring. The same ranking appears in active-clone recovery, localization and next-observation loss (the campaign results), so the result is not an artifact of the active-clone denominator.

The post-Adam rescaling intervention behaves differently. Rescaling a centered logit Adam direction after the moment update lowers held-out successor mass by **−9.62 points** on symbolic worlds and **−7.63 points** on visual worlds, with all 48 worlds in each track negative. TV-matched rescaling is worse still (−12.35 and −9.74 points), while shuffling the multipliers within each row recovers a small positive mean (+1.95 and +1.59 points) that does not survive movement matching (−0.09 and −0.25 points). These contrasts imply that the sign and magnitude of a finite update cannot be read off from the local derivative alone: the interaction between the probability scale, the running second moment and the clipping rule [@kingma2015; @reddi2018] reverses the local intuition that larger steps toward rare destinations should help.

The replay and shared-checkpoint analyses explain why “movement” is not one quantity. Copying donor row budgets to a signed-root recipient loses **14.37 points** relative to recomputing budgets on the recipient's own trajectory in the historical five-layout study; joint reassignment recovers part of the gap by adapting row targets to current requests. The three-factor input decomposition attributes the largest order-averaged contribution to the probability base (+10.91 points repaired), with smaller contributions from the current gradient (+2.07) and optimizer history (+1.39). These are descriptive Shapley-style averages of coupled trajectories, not additive causal shares in a linear system [@amari1998; @montufar2014]. Their practical message is that a row budget is defined relative to the state and optimizer history that produced it; transferring a scalar budget across learners silently transfers a different optimization problem.

## Relation to learning theory and information geometry

The row-level identities above connect three levels of description. The ambient gradient $g_i=-\xi_i/p_i$ is large on rare destinations when they receive expected count, the logit gradient $p_i h_i$ attenuates it by $p_i$, and the squared-root chart has a Fisher metric equal to the ambient Euclidean metric on the positive orthant of the sphere [@amari1998; @montufar2014]. That geometric fact alone does not predict which optimizer wins under Adam. A local natural-gradient or Riemannian interpretation would require a metric-weighted step and an explicit treatment of the boundary, whereas Adam uses a diagonal adaptive preconditioner plus bias correction [@absil2008; @bonnabel2013; @kingma2015]. Our results should therefore be read as evidence about finite adaptive trajectories in two charts, not as a theorem that one chart is universally superior.

The softmax attenuation literature provides the complementary intuition [@mei2020]. A small probability suppresses the logit gradient and its accumulated moments, whereas the root coordinates keep a larger signal for the same expected-count evidence. Yet the post-Adam intervention shows that simply amplifying small-probability components can hurt: the centered rescaling changes both the relative signal and the interaction with Adam's epsilon and momentum. The strong transfer of the square-root weighting to logits (+17.25 and +20.32 points without changing the output map) supports the view that the signal entering the adaptive moments is a major contributor, while the difference between ordinary logits and signed roots at matched movement shows that the probability map and boundary behavior matter as well.

Non-identifiability limits all structural claims. A clone graph is defined only up to permutation of clones within an observation symbol, and duplicating a hidden state while splitting its incoming mass can preserve every observable likelihood [@george2021; @raju2024]. Exact active-clone recovery is therefore evidence of a useful predictive quotient, not proof that the learned latent variables equal a unique physical state. The benchmark mitigates this by fixing calibration and evaluation walks, reporting fixed pose–action mass, and including clone-EM, neural sequence models and exact replay controls [@cappe2011; @chung2014; @vaswani2017; @gneiting2007]. None of those controls removes the fundamental identifiability boundary.

## Limitations

1. **Fixed world roster.** The 65 worlds span three synthetic families, two sizes, two observation alphabets and two observation tracks, but they are finite designs rather than a random sample. The 48 held-out worlds per track support conditional paired inference, not population-wide generalization to natural scenes or arbitrary POMDPs.
2. **Platform-conditioned numerics.** The verified local campaign ran on Apple Silicon with a recorded arm64/Clang/Python/Torch protocol. An earlier arithmetic study in this project showed that compiler contraction and initial-matrix roundoff can shift signed-root endpoints by several percentage points on identical inputs. Cross-platform readings are therefore comparisons of complete runs, not bitwise replications, and local and cloud cells must not be spliced.
3. **Control-arm failures.** The local campaign retained 126 direct numerical failures: 121 in the `logit_matched` control and 5 in exponentiated gradient. The primary post, logit and root arms were complete, but EG contrasts lose three symbolic pairs and its negative result must be read with that denominator. Reverse-match and EG continuation diagnostics (121 and 5 verified runs) are exploratory and never replace the frozen failures.
4. **Evaluation supervision.** The structural decoder uses calibration walks to label active clones, and the navigation probe uses a known-pose planner. These are diagnostic scores of a learned graph, not end-to-end visual localization or reinforcement-learning results.
5. **Finite-step interventions.** Common-checkpoint and replay interventions hold one aspect of an update fixed at a moment, but subsequent gradients, moments, beliefs and clone identities diverge. They bound mechanisms rather than identify immutable causal fractions.
6. **Visual encoder.** The visual track uses a frozen encoder fitted on development frames alone. End-to-end differentiable CSCGs [@nikzad2026] and joint perceptual learning remain open comparisons.

## Open questions

Four questions follow directly from the results. First, which boundary-aware parameterization best preserves useful signal near zero without amplifying noise: a signed-root chart, a soft floor, a trust-region mirror step, or a log-domain posterior gradient? Second, can the benefit of reconstructing row budgets on the learner's own trajectory be obtained without donor feedback, for example through an online predictor of row information? Third, how does the allocation–direction decomposition change under stochastic transitions, non-uniform action policies, rare doors or changing connectivity? Fourth, do the gains persist for larger worlds, longer horizons and jointly trained visual encoders, where the computational and identifiability tradeoffs differ? A prospective multi-layout study with nested layout and seed variation is the natural next step [@behrens2018; @george2021].

## Reproducibility and availability

The verified local campaign contains 650 cases and 77,350 terminal slots (120 development, 50 historical and 480 held-out cases across two tracks and five seeds). Strict verification, archive qualification and an independent second-host readback passed; both archive manifests agree on all 70,855 common files. The source code, tests, protocol generator, analysis scripts, evidence summary and release artifacts are available in the public repository at [https://github.com/docxology/MIRAGE](https://github.com/docxology/MIRAGE), archived with version DOI [10.5281/zenodo.25615070](https://doi.org/10.5281/zenodo.25615070) and concept DOI [10.5281/zenodo.25615069](https://doi.org/10.5281/zenodo.25615069). The full campaign archive, per-cell receipts, logs and continuation diagnostics remain preserved in the local evidence store and are summarized in the accompanying evidence package.

The release can be checked directly from the repository with:

```sh
python scripts/compute.py verify /path/to/campaign
python scripts/qualify.py /path/to/campaign /path/to/delivery
```

The historical audit, original review claims, archived tables and release-candidate provenance remain separate records; they are not pooled with the prospective campaign.

## Author contributions, funding and competing interests

Conceptualization, software, formal analysis, investigation, data curation, visualization, writing and project administration: Daniel Ari Friedman. The work received no external funding and the author declares no competing interests. No human subjects or animal experiments were involved. The original spherical learning study and its archive are cited as external evidence; the author thanks the developers of the open-source scientific Python, C++ and TeX tools used to build and verify the benchmark. Any errors of interpretation remain the author's responsibility.

# Reproducibility and provenance

## How to trace a result

Start with the independent *Cognitive maps on the sphere* audit. Sections 19–27 document displacement and crossings, 28–36 describe shared checkpoints and 37–48 examine replay. Its claim ledger distinguishes claims in the paper from proposed challenges. The original study's web text, linked manuscript and experiment archive are distinct versions; the audit treats the web version as authoritative for the claims it assesses [@lazaro2026].

The manuscript generator hashes five archived tables before reading them. The experiment tree binds the historical cells to those hashes and records the supplied inventory separately. The local design commitment remains frozen, with no outcome entered into it. No independent preregistration timestamp is claimed. Historical measurements, one-room development reruns and the prospective 65-world benchmark have separate denominators and are never pooled into a single sample size.

The following command recomputes historical tables from saved data without retraining the models.

```sh
python scripts/z_generate_manuscript_variables.py --inspect E001
```

# References {.unnumbered}

::: {#refs}
:::
