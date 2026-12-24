# Scientific protocol

The full matrix has 65 worlds, two observation tracks and five training seeds. Each of the three new families spans 80 and 160 poses, five and ten underlying symbols, and five independent instances per cell. The first instance serves development. The other four supply 48 held-out worlds. The five original worlds remain a separate stratum. The visual alphabet can differ from the underlying one.

| Study | Question | Implementation and evidence |
|---|---|---|
| 01 | Can the historical evidence be verified? | Hash-pinned historical ZIP, 44 checked output tables and matrix-overlap audit. |
| 02 | Do displacement and sign crossings explain recovery? | 51 mechanisms, including reverse-match attempts and moment reflection. |
| 03 | Which matters more, allocation or within-row direction? | 14 training conditions plus shared checkpoint, continuation, dose and exchange measurements. |
| 04 | How portable is replay? | 42 donor, recipient, timing, identity and moment interventions. |
| 05 | Does post-Adam rescaling help? | Five new conditions against native logits and existing root and input-substitution baselines. |
| 06 | Does the mechanism generalize? | Equal-world summaries within tracks and leave-one-world and leave-one-seed sensitivity. |
| 07 | How do learner families compare? | Clone EM, exponentiated gradient, GRU, causal Transformer, signed roots and logits. |
| 08 | How do visual codes change the problem? | Frozen development-only encoder, symbol inventories and capacity diagnostics. |

## Prespecified comparisons

The primary effect is post minus logit probability mass on the actual successor, averaged uniformly over all pose–action pairs, then over all five paired training seeds per world, then equally across held-out worlds within track. Zero is the null comparison. Report signed effects regardless of outcome. Store metrics as fractions and losses in bits. The active-clone score is retained for historical comparisons. Its denominator and argmax treatment of unvisited clone destinations can change with the model. Use the fixed-pair score for interpretation.

The post rule centers the bias-corrected logit descent direction using current probabilities and scales each component by the inverse square root of its probability relative to uniform, clipped to [0.25, 4]. It changes no input gradient or moment recursion. The shuffle control redistributes the factors within a row. The unit ablation uses the algebraically equivalent native direction. An independent dense reference tests explicit unit centering. The matched variants target the same stepwise mean total variation as native logits. Inspect movement errors before interpreting comparisons.

Numerical labels in the shared native engine use a historical filename for the terminal table. The protocol's steps field and observed trace lengths determine the actual horizon. Four-step smoke cases never contribute to the full panel. The branch solver evaluates finite chords with a common feasible distance at 0, 10, 50, 200, 500, 1,000 and 1,500 updates. The prospective directions share the logit teacher. Historical probes use both teachers. No model-fitting step uses the test trajectory. The alignment arm named pose is explicitly privileged.

## Learners and metrics

Native logits and signed roots use cosine peaks 0.1 and 0.6, Adam coefficients 0.9 and 0.999 and epsilon 1e-8. The two epsilon stress tests alter that denominator. Exponentiated gradient applies a centered probability gradient through the log map with a 0.1 cosine peak. Online EM converts the likelihood derivative into expected transition counts, normalizes with 1e-9 smoothing and applies a decaying averaging weight. It preserves rows with zero expected use. The neural learning rate is 0.003. Rates are fixed for this protocol. No hyperparameter search uses test outcomes.

Training walks have 20,000 observations. Minibatches sample 64 windows of 32 transitions. The mask derives from training observations only. Historical initialization uses the original JAX gamma construction. Expanded worlds use NumPy gamma draws with the same concentration parameter. Paired tracks share pose walks, action sequences and minibatch starts. The initialization dimensions can differ when the codebook merges or splits symbols.

The fixed-pair decoder assigns clones to poses using walk 91001 and weights source clones from 91002. Both have 10,000 observations. An uncovered source scores zero. The navigation probe decodes the modal successor graph, computes shortest path actions for known current poses, then executes them in the true world. Goal i starts half a cycle away in the pose ordering. Budget is the pose count. This is a graph-planning diagnostic with supplied localization, not an end-to-end navigation experiment.

## Interpretation

The nine learner and optimizer additions plus three local diagnostic groups bring the per-cell inventory from 107 to 119. Six of the 119 entries explicitly reference existing endpoints. The local groups cover 280 historical checkpoint records, 35 prospective records, 192 dose and continuation records and 24 exchanges. Rows within these files are dependent. Retain denominator, failure and coverage information. The processor keeps scientific failures visible and rejects unknown execution errors. Do not pool completed slots as independent trials.

Use within-track effects. Symbolic worlds with different aliasing levels also have different topologies. Visual renderings can expose neighboring surfaces. Their predictive losses have different alphabets. Ten visual cases in this frozen local inventory have a code with more than 32 poses. Interpret recovery ceilings alongside the code occupancy and equivalence-class results. A comparison between the two illustrative pilot worlds cannot measure the effect of vision alone.
