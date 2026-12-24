# What does the optimizer remember?

At every update, independently choose the probability base $P$, current gradient $G$ and pre-update moments $H$ from donor or recipient. The two source histories continue on their own paths. Only the temporary budget calculator mixes the inputs. The recipient still updates its own root moments.

A complete three-factor design has eight combinations. Write $f(S)$ for final recovery when the inputs in $S$ come from the recipient and all remaining inputs come from the donor. The conditional effect of switching factor $i$ given the already recipient-sourced set $S$ is $f(S\cup\{i\})-f(S)$. Averaging that effect over the six switch orders divides shared interactions among terms:

\begin{equation}\label{eq:orders}
\bar\tau_i=\frac{1}{6}\sum_{\pi\in\mathfrak{S}_3}
\left[f\big(S_\pi\cup\{i\}\big)-f(S_\pi)\right].
\end{equation}

This is the Shapley-value formula for three factors; for a three-factor system it is an exact decomposition of $f(\{P,G,H\})-f(\varnothing)$ into order-averaged marginals, but the value function itself is estimated by stochastic optimization endpoints rather than known exactly [@montufar2014; @kingma2015].

{{EXP_INPUTS}}

*Percentage points of active-clone recovery. Repair changes the combination of donor base with recipient gradient and history. The contributions sum to the live-minus-replay difference before rounding.*

## Check the mechanism against three alternatives

**Incorrect playback.** Compare final-table hashes after replaying a known successful trajectory's own recorded requests. Agreement checks the recording and deterministic playback path. This is also why the exact self-playback control is a positive control for infrastructure rather than an independent estimate of method quality [@lazaro2026].

**Different optimizer age.** Separate a complete reset from borrowing only the first or second moment. Maintain the original schedule index. A reset also changes the bias-correction denominator [@kingma2015; @reddi2018]. A moving average with stale estimates is not equivalent to a fresh optimizer with the same learning rate, especially at small effective step sizes.

**A moving denominator.** Inspect the distribution of active clones and decode every true pose–action pair using independent calibration walks. A small difference in active-clone recovery can conceal a much larger change in correct probability mass. The fixed-pair score is a proper predictive mass quantity [@gneiting2007], whereas active-clone recovery changes its denominator with the model's decoded support.

The original comparisons share trajectories and evaluation streams. The switch orders are arithmetic transformations of those measurements. They do not provide independent experimental repetitions. We therefore use them to diagnose which trajectory state carries the replayed information, not to assign population-level causal shares to unobserved mechanisms [@amari1998; @cappe2011].
