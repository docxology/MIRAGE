# Synthesis of intervention results

## The replay gap across layouts

The central empirical contrast in this companion is whether the requested movement of a row should be transferred from a different trajectory or recomputed on the receiving trajectory. Across the five historical layouts and five paired seeds, direct donor replay recovered 75.80% of active clones, whereas computing logit budgets along the recipient's own path recovered 90.17%; joint within-symbol reassignment of donor amounts reached 91.02%. The following table repeats the endpoint summary from the flagship report so that the method definitions and evidence can be read together.

{{EXP_REPLAY}}

*Archived symbolic results from the five-layout study. Recovery weights active clones; mass weights every true pose and action pair equally; loss is independent predictive loss in bits per observation. Separate ranking uses a different permutation per action, while joint assignment couples actions. The live-tape row is an exact playback control, not independent evidence.*

Two features of the table matter for interpretation. First, the live-tape row matches the live calculation exactly: replaying a trajectory's own recorded budgets reproduces it, which validates the tape and deterministic playback machinery. Second, the gap between donor replay and live calculation is **{{EXP_GAP}} percentage points**, and **{{EXP_WINS}} of {{EXP_PAIRS}}** paired runs favor live; the direction is consistent even though individual seed magnitudes vary. Joint reassignment improves average recovery over live calculation by a smaller amount and uses the recipient's current requests, so it should be read as an upper-bound diagnostic rather than a deployable algorithm.

## Allocation and direction across layouts

The repeated hybrid experiment crosses the source of row allocation with the source of within-row direction. The main factorial contrast in the flagship report gives a mean direction effect of **{{EXP_DIRECTION}} points** and a mean allocation effect of **{{EXP_ALLOCATION}} points**, with an interaction of **{{EXP_INTERACTION}} points** under the common-feasibility rule.

{{EXP_POLICY}}

*Accuracy means for the four hybrid policies. The first letter names the allocation source (L for logits, R for roots) and the second the direction source. Imposing a common feasible set changes the proposals, so the extremes are constrained hybrids rather than unmodified native optimizers.*

The pattern explains why a single scalar description of “amount of movement” is insufficient. At the same aggregate movement budget, changing the within-row direction produces a larger and more consistent recovery gain than changing row allocation, while early single-step effects can favor the opposite sign [@amari1998; @beck2003]. The interpretation is consistent with the row-level Fisher geometry: the probability map determines how a unit ambient change is converted into row mass, and adaptive moments determine how far that row can travel. Neither factor is a nuisance parameter to be averaged away.

## Input histories and optimizer memory

{{EXP_INPUTS}}

*Order-averaged marginal contributions when the probability base, current gradient and pre-update moments are switched independently from donor to recipient. The repaired column redistributes unmet movement for the donor-base-only condition.*

The probability base dominates the average decomposition, but the three terms are not additive mechanisms: each marginal averages over a different evolving trajectory and the values sum only because the endpoint difference is linear in the table entries [@montufar2014; @kingma2015]. The archives' exact playback checks and common-checkpoint experiments in the flagship report are therefore essential: they show that the gap is not explained by an incorrect recording, a reset optimizer age, or a moving active-clone denominator. Delayed tapes and identity controls further show that timing and clone labeling carry information, but neither recovers the full live advantage on its own [@george2021; @raju2024].

## Scope

All quantitative statements in this companion are summaries of the preserved historical five-layout study and its exact controls. They are conditional on those layouts, five training seeds, the published evaluation walks and the archived algorithms. They do not estimate a population average over arbitrary aliased graphs and do not replace the prospective 65-world protocol of the flagship report [@lazaro2026].
