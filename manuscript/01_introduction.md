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
