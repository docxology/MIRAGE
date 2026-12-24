> Historical RC4 issue register. RC5 later completed a fresh local 650-case campaign and addresses M06 locally; the cloud M06 gate remains unclosed and no cloud receipt is claimed. See [RC5](rc5.md).

# RC4 audit and reproduction guide

This revision addresses the twenty findings from the third release candidate. Nineteen have local tests or completed experiments. **M06 remains open until the full cloud archive passes verification.** The independent CPU runs, the four-case cloud trial, the smoke tests and the development reruns contribute zero cases to that count. This is a local review candidate.

## Findings and checks

| ID | Change | How to check |
|---|---|---|
| M01 | A worker holds its case lock through the native child process. A replacement checks ownership after acquiring it. | [Controller interruption tests](../tests/test_ops4.py) |
| M02 | Regenerate the streams and check the compiler, protocol, starting matrix and parent ledger. | [Lineage and substitution tests](../tests/test_evidence4.py) |
| M03 | Check typed denominators, count grids, probability bounds and deterministic scores shared by identical matrices. | [Supplemental corruption tests](../tests/test_validation4.py) |
| M04 | Check the source manifest twice, regenerate transfer summaries, compare supplied PDF text, destinations and rendered pages, and stage before replacement. | [Publication mutations](../tests/test_release_gate4.py) |
| M05 | Report effective upper bounds, source and target losses, and calibration sensitivity alongside original scores. | [Calibration, support and bounds](scoring4.md) |
| M06 | Freeze the corrected engine separately. Verify all cases, supplemental outcomes, diagnostics and both archives after workers drain. | **Pending** [qualification receipt](operations4.md) |
| M07 | Compare same-row, proportional and bilateral policies separately by track and family. | [Same total](../scripts/policies/allocation/README.md) and [bilateral](../scripts/policies/bilateral/README.md) |
| M08 | Keep the historical route score and add all ordered distinct pairs, including failures, with distance strata. | [Navigation tests](../tests/test_scoring4.py) |
| M09 | Share the diagnostic reader across verification and downstream consumers. Bound crossing counts, checkpoint baselines and row errors, allowing concentrated requests. | [Replay bounds](../tests/test_recovery.py) and [diagnostic mutations](../tests/test_evidence4.py) |
| M10 | Preserve training and scoring failures separately. Block dependent jobs, publish only complete checkpoints and count masked outcomes. | [Dependency](../tests/test_parent_failure.py), [checkpoint](../tests/test_checkpoint4.py) and [count tests](../tests/test_counts4.py) |
| M11 | Verify cached receipts, retain incomplete journal tails and reject unowned scratch files. | [Recovery procedures](operations4.md) |
| M12 | Compare cached rows with independent observations and verify every endpoint digest before export. | [Transfer receipt tests](../tests/test_transfer_receipts.py) |
| M13 | Require the complete historic inventory for a verified explorer. Label incomplete work as a preview. | [History](../tests/test_history.py) and [offline explorer](../tests/test_explorer.py) |
| M14 | Define the shared scoring floor, recovery rule and floor counts. | [Scoring contract](scoring4.md) |
| M15 | Reject negative limits before creating a directory. A zero limit means the full selection. | [Dry schedule and limit checks](../tests/test_ops4.py) |
| M16 | Separate group, training, checkpoint and evaluation times where measurable. Hide missing clocks and exclude aliases from training comparisons. | [Timing definitions](operations4.md) |
| M17 | Train the same two architectures with and without observed support, condition the unrestricted output separately and compare with uniform support. | [480 fits and paired comparisons](../data/masked/summary.csv) |
| M18 | The installed runtime reports missing publication assets and supports an explicit project directory. | Run `mirage doctor --project /path/to/MIRAGE` followed by `mirage report RUN OUTPUT --project /path/to/MIRAGE`. |
| M19 | Put the full source tree in the evidence ZIP and reopen it to check internal references and content hashes. | [Packaging tests](../tests/test_package_evidence.py) |
| M20 | Give each score a distinct name, unit, evaluation split and denominator in structured exports. | [Score crosswalk](scoring4.md) and [export code](../src/mirage/metric_export.py) |

## Publication boundary

The [input inventory](../data/publication/inputs.json) binds the reviewed data, artwork, manuscripts, analysis and rendering sources. Its SHA-256 is pinned in the [release checker](../scripts/release_gate.py). Before trusting a distribution, compare its source commit or distribution digest with a separately retained receipt. This protects against accidental drift and edited local tables. An actor replacing both source and trust anchor could create another consistent release.

Use the [build commands](../README.md#build-the-manuscripts-and-test) from a clean copy with the reviewed fonts and tools. For the fixed [explorer](explorer.md), supply the extracted historical evidence. A preview or an individual campaign report does not certify a fixed edition. For new editions first reproduce the observations and tables, review the figures and pages, and review changes to both manifest and anchor. Neither publisher updates its own reference.

## Evidence boundaries

The original 371 development records are the fixed reference for the book. Reruns retain their own timings, failure statuses and protocol hashes. Development contrasts describe those layouts. Repeated paths, evaluation walks and aliases are dependent measurements. The five original layouts do not enlarge the held-out set. Only the 48 held-out layouts can contribute to the main held-out contrast. Compare the two observation tracks separately. No held-out learner score was used to choose a control or reported here.

The 65-world campaign has 77,350 scheduled entries and up to 1,300 supplemental masked neural outcomes. The entry count includes controls sharing a fit and jobs blocked by a failed prerequisite. Consult the [failure inventory](operations4.md) before interpreting any count as independent training. Successful verification establishes accounting and consistency. It does not establish a favorable effect.
