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

{{EXP_CONTROLS}}

*The identity controls use a random permutation, clone occupancy, posterior overlap or true pose conditioning. The last is an oracle diagnostic. The two saved tapes and the online feedback queue are delayed by 32 updates. The window covers updates 101 through 500.*

Separate rank matching abandons cross-action consistency. A fixed random reassignment tests sensitivity to recipient identity. Delays can push a fit off its original trajectory and thereby change all later gradient and moment estimates [@cappe2011]. The presence of a delay effect alone cannot isolate the information carried by time. The oracle true-pose control provides an upper bound on what exact identity information could buy, but it is not a learner available in the benchmark.

## Interpretation boundary

The key distinction is between a *sufficient* control and a *deployable* rule. A joint assignment using current requests and feedback can reduce average loss by choosing a different permutation for each action; that is evidence that index alignment matters, not evidence that a new online algorithm can infer physical clone identity without labels. The informed permutation depends on training-time posterior usage and changes with the trajectory, so its advantage should be understood as an adaptive allocation diagnostic rather than a claim about identifiability.
