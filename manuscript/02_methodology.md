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

{{EXP_FITS}}

*Each row averages the same five training seeds. The mean TV intervention follows the logit budget. Row TV uses coupled feasible step lengths. These treatments constrain different aspects of the update.*

The table compares native updates, sign-folded variants, mean-TV-matched roots and coupled row-TV rules in one 80-pose development room. The paired learners start from the same matrices and minibatch streams, but once their probabilities diverge, later gradients and moments differ. A matched aggregate budget therefore does not hold the two trajectories at a common state. We report those contrasts as descriptions of complete training rules, not as estimates of a pure local sign effect.

## Repeated swaps across five layouts

At each step each hybrid computed both proposals on its own training path. The row allocation came from one proposal and the normalized within-row change from the other. Feasibility is imposed through a common capacity bound, described in the companion paper, so that a requested budget cannot move a destination probability below zero.

{{EXP_POLICY}}

The mean direction contrast was **{{EXP_DIRECTION}} points**. The mean allocation contrast was **{{EXP_ALLOCATION}} points**. The interaction was **{{EXP_INTERACTION}} points**. Imposing common feasibility changes the proposals, so the first and last entries are constrained hybrids rather than unmodified native optimizers.

The single-room row-matching reversal cannot, by itself, identify the better direction. The paired learners rapidly reach different tables. A common checkpoint permits a local comparison before that divergence, and decomposing a policy into allocation and direction at fixed checkpoints then reveals whether an effect that survives long training is already visible in a single update.

## Paired estimands and uncertainty

For a pair of arms $(A,B)$, world $w$ and seed $s$, let $\Delta_{w,s}(A-B)$ be the difference in the pre-specified score on the evaluation walk. The reported world effect is

\begin{equation}\label{eq:paired}
\widehat\Delta_w(A-B)=\frac{1}{5}\sum_{s=0}^{4}\Delta_{w,s}(A-B),
\qquad
\widehat\Delta(A-B)=\frac{1}{W}\sum_{w=1}^{W}\widehat\Delta_w(A-B),
\end{equation}

where $W=48$ held-out worlds per observation track and seeds are paired across arms. Equally weighting seeds within a world and worlds within a track keeps a layout from receiving more weight merely because it retains more active clones or more evaluation pairs. We also inspect fixed pose–action mass, predictive loss, localization and failure counts [@gneiting2007]. Exact paired sign tests and leave-one-world and leave-one-seed ranges describe sensitivity; they are not substitutes for new layouts or independent replications.
