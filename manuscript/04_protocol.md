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
