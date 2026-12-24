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

The flagship report contains the live run inventory. **{{EXP_STATUS}}** describes the records available to the generator. The evidence index identifies the exact historical inputs and the digest of submitted rows. Use the accompanying study protocols to distinguish a frozen local design from an exploratory follow-up.

The relevant archived records are the replay endpoint table, movement diagnostics and switch-order effects in the isolate study, together with the policy contrasts in the branch study. The original [authors' files](https://drive.google.com/file/d/1NCvOEZmN5poClp3yM-F7QFrVVAuDfh9g/view?usp=drivesdk) remain a separate source. The historical implementations are treated as fixed software artifacts: numerical trajectories can depend on compiler contraction, CPU architecture and library versions, so cross-environment readings are comparisons of complete runs rather than bitwise replications [@collings1994; @cappe2011].
