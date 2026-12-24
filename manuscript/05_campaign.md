# What the new runs establish

## {{EXP_STATUS}}

{{EXP_LEDGER}}

*Counts refer to study slots. Complete includes reused references and checkpoint diagnostics. Failed counts numerical failures. Absent includes unstarted slots, interrupted work and any records excluded from this snapshot. Excluded fits with a short or unspecified horizon total {{EXP_SHORT}}. A slot count cannot serve as the number of independent experimental units.*

## Prospective analysis

{{EXP_NEW}}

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
