# Reading the MIRAGE explorer

Open the HTML snapshot in a browser with JavaScript enabled. All tables, charts and extracts are embedded. No server, network or account is needed. The page cannot observe a running experiment. Rebuild it to see later results.

## Start with the overview

When historical replay data are available, **Overview** connects donor playback and live recovery for the same historical layout and seed. Thin lines represent the individual pairs. The thick red line connects their means. Recovery uses the count of active clones in each fit. The two development comparisons below use the fixed-denominator correct-mass score on the same centered scale, so their direction and magnitude can be compared directly. Follow the red links to inspect individual measurements. A standard snapshot without the historical replay table opens on **Benchmark**.

Desktop navigation uses the top row of links. On a phone, select any of the nine standard views or either additional view in the fixed development review from the menu under the masthead. **Reset view** clears the current filters. When the browser permits it, the local address fragment records the selected view and filters. Reopen the same snapshot with that fragment to revisit a comparison. Claim search text, expanded tables and scroll positions are excluded. The explorer requires no local storage. If a browser restricts local file history, the controls continue to work in memory.

## Build the fixed development review

To inspect the two additional experiments in the release, run the following command in the installed source checkout. Supply the extracted independent audit as the history directory.

```sh
python scripts/review_explorer.py review.html --history /path/to/Sphere-CSCG-evidence
```

This builder always reads the fixed files in `data/`. It cannot attach a live campaign. **Development** and **Benchmark** use the archived single-room results. **Movement** and **Observability** add two studies of the twelve development layouts and keep their evidence separate. The 48 held-out layouts have definitions for inspection and no scores here. **Sources** lists the file hashes. The general `mirage visualize` command and Python builder do not import either additional study.

The review builder checks pinned hashes for the original world definitions, development records, transfer observations and observability tables. It checks the development roster, regenerates the training and probe input digests, validates every movement observation and compares four recomputed tables byte-for-byte with the published CSVs. It embeds summaries of those measurements. The raw observation file stays in the release.

### Read movement gains

**Movement** compares the same ten arms at 65 and 200 updates. Each track uses twelve layouts with five training seeds apiece. Average the five paired gains within each layout, then give each layout equal weight. Prediction gains are reductions in loss, in thousandths of a bit per transition (mbit). For the two map scores at update 200, gains are percentage-point increases over all pose–action pairs, including uncovered cases. The second probe walk rescores each same fit. Neither a second reading nor another probe creates a new training replicate.

* **Free gain** compares post-Adam rescaling to ordinary logits when each learner sets its own movement. **Shared gain** makes that comparison when ordinary, rescaled and shuffled learners take the shortest of their proposed row distances at each update.
* **Interaction** subtracts free gain from shared gain. A loss-to-gain reversal requires both a negative free gain and a positive shared gain. The **baseline shift** compares the shared ordinary learner against free ordinary logits. Add this shift to shared gain to obtain **Against free logits**, the result of using shared rescaling in place of the original ordinary learner. The change of reference can reverse the conclusion.
* **Local restoration** measures ordinary movement at the rescaled learner’s current state and restores that distance along its new probability direction, up to the simplex boundary. Compare against ordinary movement, shuffled rescaling and free rescaling. Selecting a row in the restoration table sets both the contrast and the time in the layout plot.
* **Within each layout** exports the selected contrast together with the free and shared gains, both shifts and the absolute comparison. The original eleven contrasts have additional sensitivity summaries. The two derived shifts available via **Shared rescaled − free ordinary** and **Shared rescaled − free rescaled** have descriptive layout values only. Omission ranges measure dependence on layouts, seed labels and families. The two-sided sign reference discards ties and assumes independent fair signs. Holm correction covers the two primary original-walk interactions at 65 updates separately from 130 exploratory tests. These diagnostics describe this fixed set of layouts. The sweep stops at 200 updates.

### Read known-dynamics observability

**Observability** assumes the true deterministic dynamics, a uniform prior over starting poses, the observation labels and the action sequence. It enumerates all starts and computes optimal accuracy and uncertainty for the starting or current pose. Different starts can converge to the same current pose. Unique mass is the probability that only one current pose is possible. The actions-only comparison removes all observations. Profiles average five streams of 256 windows per layout. A positive visual gain means higher accuracy or unique mass, or lower entropy. Rate columns in curve exports are fractions and rate gains are percentage points.

**Does code placement matter?** separately averages over all 81 four-action sequences at the one- or four-action prefix. Its accuracy can differ slightly from the sampled profile. Each of 64 artificial assignments per layout preserves the code histogram within each original symbol. The default moves entire groups of identical frames within the same group size. The relaxed version relocates codes across individual poses, which can assign conflicting labels to the same image. **Raw frames** gives the accuracy of a known-map observer with a unique label per distinct image. These checks probe information in fixed labelings. No visual encoder or learner is retrained. The codebook used the development worlds during fitting.


## Inspect the replay gap

1. **Replay** defaults to live budgets (RRR) compared with donor playback (DDD). The default outcome uses the active clones of each fit. A cell is the comparison minus the reference within one layout and seed. Select a cell to inspect both endpoint scores and matrix hashes.
2. Select **Joint assignment** to reassign a donor's row amounts across clones, using one assignment per observation shared across actions. Compare **Identity**, **32-step lag** and **Adam history** to test more restricted interventions. D and R in a three-input code refer to the probability table, gradient and previous moments in that order. They describe the budget calculation.
3. Change the outcome to **Correct mass** to fix the denominator at all 240 pose–action pairs in each historical world. Lower loss is better. Exported differences retain the original units, so multiplying a rate difference by 100 converts it to percentage points.
4. Select **Checkpoints** to compare four local interventions on a shared state. Here the first letter controls allocation and the second direction. The plotted gain equals loss without the intervention minus loss with it, multiplied by one million. Positive values represent a gain. The 16-step horizon is available for warm histories. The repeated-policy and original-room tables below the chart refer to full runs and retain their original scope regardless of probe filters.

**Sensitivity across layouts** shows the variation inside each layout. A red diamond marks the average paired difference, smaller black dots mark the seeds, and a line spans their observed range. The table removes one entire layout or one shared seed at a time and recomputes the mean over the remaining pairs. It withholds the omission summary for an incomplete layout-by-seed grid. **Export omissions** retains the omitted block and the signed mean with that block removed. The ranges describe sensitivity to individual blocks. They are not confidence intervals.

On **Checkpoints**, choose a visible time window to inspect early or late dynamics. Update 200 is the shared boundary. **Change from LL** sets the logit-allocation, logit-direction gain to zero at each step. The factorial table always uses the original gains relative to no update. **Chart data** exports one row per displayed checkpoint with the selected gain definition and units. **Raw probes** preserves all steps for the filtered subset. Line dashes and open versus filled markers distinguish the proposals in print.

The five historical layouts share the action stream for each training seed and each fit contributes many observations. A count of winning cells is descriptive. Neither the number of checkpoints nor the number of rows is an independent sample size.

## Compare the five development seeds

Choose **Development** or append `#development` to the local file URL. This view fixes the development room to `rooms-80-5-0` and compares symbols with frozen visual codes on the same layout. The response is the probability mass assigned to the true successor, averaged across the same 240 pose–action pairs. Rates in the CSV files are fractions. Multiply differences by 100 for the percentage points shown in the plots.

1. Select a contrast at the top or select a row in **All comparisons**. Both seed plots use the same scale for that contrast. Positive changes favor the first condition. A dot at zero means a tie. An unpaired seed contributes no difference. For complete tracks, the **Export omissions** control gives the four-seed mean after each seed is excluded. The displayed range is an influence check. Expand **Inspect paired scores and missing outcomes** for each arm's original score or the reason it is unavailable.
2. **Export 10 pairs** includes both tracks and all five scheduled seeds per contrast. Each pair requires the same world, observation track, training seed, data streams and pose–action count. The first condition minus the reference gives the paired change. Only complete 2,000-step endpoints enter the comparison. A track's mean remains blank until all five seeds qualify. The comparisons table exports the mean and actual number of eligible seeds for every contrast.
3. **Which exchanges were possible?** counts scheduled checkpoint tests within this development room. A row with no candidates, no feasible swap or identical exchange amounts contributes no measured intervention. If a probe group has no recorded breakdown, its 24 rows are unreported. The export preserves each group's status and separates missing counts from measured zeros. One group is one study slot even though it schedules 24 tests.

Compare the signed-root and logit directions at a fixed allocation policy with **Direction at logit allocation** and **Direction at root allocation**. Their trajectories can diverge after the first update. See **Checkpoints** for the original common-state experiment. These five seeds describe a single development room. Drawing conclusions about unseen worlds requires the held-out study.

## Inspect the current campaign

- **Benchmark** compares condition means within a selected track and split. Check denominators before interpreting the rankings. Select two conditions for the paired comparison on common world and seed identifiers. Expand **Worlds with all five paired seeds** to compare it with an equal-world mean that requires one observed result per seed ID. The selected filters and horizons still apply, so this readout cannot certify completeness. Its available-pair mean weights each observed pair once. A world with four pairs can contribute here even though its complete-five mean in Development is withheld. Use the verified analysis tables for the final equal-world estimates. Neural learners provide predictive and localization metrics, while explicit transition maps can also report structural measures. A blank indicates a missing value. Numerical failures remain in the register. A link to a previously computed condition can represent the same underlying fit.
- **Worlds** orders tiles by pose identifier. Red marks the selection. Black marks all other poses with the same observation. For grid worlds, the spatial layout shows the true walls and cell coordinates. Its four triangles per cell are headings in north, east, south and west order. Cell IDs differ from pose IDs. A graph without physical coordinates retains the pose and transition views. Choose a tile to highlight poses sharing its observation and inspect all outgoing actions. Select an action to move to the successor. Where a diagnostic is present, the arrow annotations and table report the most probable decoded destination and its mass. This quantity can differ from the probability assigned to the true successor. Equivalence classes group poses by their action-conditioned future observations.
- **Fit traces** displays only runs with retained diagnostics. Loss and total variation have separate scales. Occupancy bars are relative to the maximum recorded occupancy in the sample. The table includes the contributing clone and decoded pose.
- **Claim ledger** searches the historical claim, its assessment and supporting evidence. Expand **Assessment counts** to inspect the exact verdict categories in the current selection or filter by selecting one of them. Open the linked audit sections to inspect the argument. **Sources** lists file hashes and independent exports. Its inventory separates embedded records from the 77,350 planned slots and the historical tables. Missing records in a snapshot can include withheld results. Exported tables are reserialized for analysis. Check the original bytes against the evidence archive for integrity verification.

## Build a standalone snapshot

```python
from pathlib import Path

from mirage.environments import describe, generate, visualize
from mirage.explorer import build

worlds = generate()
descriptions = [describe(w) for w in worlds + visualize(worlds)]
build(Path("explorer.html"), descriptions, [], Path("Sphere-CSCG-evidence"))
```

Replace the empty list with result dictionaries from a single campaign to include its measurements. Supply a single record per study, arm, track, world and seed. The last argument is the extracted historical evidence root. Missing historical tables leave their corresponding views empty. World definitions include ground truth for evaluation. Keep held-out worlds separate from model selection.

To exercise the offline interface in the automated tests, set `MIRAGE_CHROMIUM` to an installed Chromium executable and optionally set `MIRAGE_ARCHIVE` to the extracted evidence root. The browser test checks desktop and phone widths, development contrasts, the complete-five rule, omission estimators, spatial heading labels and missing data. It verifies the historical gap, joint assignment, branch chart and claim count when complete evidence is present.

## RC4 development comparisons

In the fixed snapshot, open Movement for the allocation, calibration and masked-prediction comparisons. The release includes 32 additional summary rows. The explorer offers metrics with available observations, keeps original clocks in raw exports and identifies numerator conventions and denominators in comparative exports. Older development records have no independently measured training time. Missing timing fields remain unavailable. A snapshot built with `--preview` cannot certify the historical archive.
