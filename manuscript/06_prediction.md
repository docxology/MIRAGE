# Comparable prediction tasks

## A shared baseline panel

{{EXP_BASELINES}}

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
