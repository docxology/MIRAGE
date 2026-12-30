# {{METHODS_TITLE}} {-}

## Where should probability move? {-}

*Replay Experiments on Movement Allocation Policies and State and Parameter-Level Interventions for Causal Experiments*

**{{AUTHOR_LINE}}**  
Version {{PAPER_VERSION}} · {{PAPER_DATE}} · DOI [10.5281/zenodo.25615072](https://doi.org/10.5281/zenodo.25615072) · [https://github.com/docxology/MIRAGE](https://github.com/docxology/MIRAGE) · License {{LICENSE}}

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

In the central replay experiment the recipient is always a signed-root learner. A second optimizer estimates distances using logit updates. Using a separate donor trajectory rather than the recipient trajectory changed archived recovery by **{{EXP_GAP}} percentage points**. This comparison concerns the transfer of a budget policy between trajectories. The donor's row budgets are not an intrinsic constant of the world: they depend on the donor's probability table, gradient and Adam moments, all of which evolve along a different path [@kingma2015; @cappe2011].

The [original study](https://doi.org/10.82153/8n6a-3y34) motivated the audit. The experiments described here are independent extensions. Their evidence lives in the MIRAGE history bundle. The companion paper reports the historical endpoints, prospective 65-world protocol and limits of interpretation; this document specifies the intervention machinery and its feasibility conditions.

## Formal scope of the interventions {-}

An optimizer step in either coordinate chart can be factored into (i) a row allocation vector $a\in\mathbb{R}_{\ge0}^{A\times K\times K}$ specifying how much TV each row receives, and (ii) a unit-TV direction $d$ per row. Let $T(a)_i$ denote the proposed probability table when row $i$ moves by allocated amount $a_i$ in direction $d_i$. A replay experiment fixes the direction map or the allocation source while varying the other. Because $T(a)$ is generally nonlinear in the step, and because rows share normalization and moment state, the resulting factors are not independent additive components. The factorial decomposition in the flagship report is therefore an arithmetic summary over complete trajectories, not a structural equation with manipulable independent causes [@montufar2014].

\begin{definition}\label{def:replay}
A replay intervention is a map from a recipient path $(p_t,m_t,v_t)_{t=1}^{T}$ and a budget source $\mathcal{B}$ to a new path $(\tilde p_t,\tilde m_t,\tilde v_t)_{t=1}^{T}$, where at each step the recipient keeps its coordinate chart and direction but replaces its row budgets by $b_t(\mathcal{B})$. The source $\mathcal{B}$ may be the recipient's own proposal (live), an independently trained path (donor), or a relabeled or delayed version of either. A causal contrast is the difference in a pre-specified endpoint between two choices of $\mathcal{B}$ with all other inputs held fixed at the divergence point.
\end{definition}

**Keywords:** cognitive maps · perceptual aliasing · spherical optimization · mirror descent · replay interventions · causal mediation · feasibility constraints · reproducibility
