# {{TITLE}} {-}

## Map Inference and Recovery in Aliased Graph Environments {-}

*Optimization geometry, adaptive probability allocation and cognitive map learning under perceptual aliasing*

**{{AUTHOR_LINE}}**  
Version {{PAPER_VERSION}} · {{PAPER_DATE}} · DOI [10.5281/zenodo.25615069](https://doi.org/10.5281/zenodo.25615069) · [https://github.com/docxology/MIRAGE](https://github.com/docxology/MIRAGE) · License {{LICENSE}}

A learner in a room with identical doors must remember how it arrived to tell them apart. Cognitive maps in the brain similarly bind local views to latent positions and headings [@okeefe1971; @moser2008; @behrens2018], while clone-structured causal graphs (CSCGs) formalize this idea by assigning several hidden states, or clones, to one observation [@george2021; @raju2024; @nikzad2026]. Learning a transition map then requires an optimizer to specialize those clones even when several hypotheses predict the same next view.

Our independent audit of the spherical learning study [@lazaro2026] asks which part of the update matters. We combine the published archive, independent CPU replays, common-checkpoint interventions and a complete 65-world benchmark to compare the distance a probability row moves with the direction it moves in. The formal analysis separates three objects that are often conflated: the exact categorical likelihood, the coordinate chart used to represent a row, and the finite optimizer step applied in that chart.

## A replay experiment {-}

Copying row distances from a separate logit run into a signed-root learner reduced active-clone recovery by **{{EXP_GAP}} percentage points** compared with calculating distances on that learner's current path. Reassigning the same requested amounts to better-matched rows improved recovery in **{{EXP_WINS}} of {{EXP_PAIRS}}** paired runs.

{{EXP_REPLAY}}

*Archived symbolic results. Recovery weights active clones. Mass weights every true pose and action equally. Loss is the independent prediction loss in bits per observation. Separate ranking allows a different permutation for each action. Joint matching couples actions.*

The live tape reproduces the live trajectory because it contains amounts from that very trajectory. This positive control does not show how to obtain those amounts on an unfamiliar path.

## Evidence boundary {-}

The table summarizes an existing five-layout study whose unit of replication is the layout, not the individual slot or replay. The expanded benchmark has a separate, audit-ready ledger in this report. Its status is **{{EXP_STATUS}}**. All estimates are conditional on the frozen worlds, seeds and evaluation walks; they are not a claim about natural scenes, arbitrary aliasing structures or population-wide significance.

**Keywords:** cognitive maps · perceptual aliasing · clone-structured graphs · spherical optimization · mirror descent · natural gradient · replay interventions · reproducibility
