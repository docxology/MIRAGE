# How much does the choice of layouts and seeds matter?

The reversal under shared movement survived every balanced subset at update 65. By update 200, the reversal on both prediction walks survived in **466 of 640 symbolic subsets** and **637 of 640 visual subsets**. On either track, shared movement reduced each learner’s performance relative to its own free run in every subset, on every measured endpoint. The scaled learner won within the shared condition because the ordinary learner lost more.

This is a post-hoc sensitivity analysis of the 12 development layouts. It uses the existing transfer trajectories. No held-out layouts enter the analysis.

## What the counts mean

Each subset takes one of four layouts from each of rooms, mazes and graphs, then applies one common three-of-five seed selection to all three layouts. This exhausts 4³ × 10 = 640 choices per track. We average the nine paired differences with equal weights before comparing signs. The same subset is used for both prediction walks and all available endpoints.

**Each layout–seed pair appears 96 times.** The 640 subsets overlap heavily. Counts describe how often a result survives this specific restriction of the observed data. They provide neither additional independent trials nor probabilities of future success. The visual track uses codes from the original frozen encoder. Selecting layouts does not refit that encoder.

Positive gains favor the first arm. For prediction the gain is 1,000 times the decrease in bits, in millibits. For mass and top-choice accuracy it is 100 times the increase in fraction, in percentage points. Absolute gains up to and including 10⁻¹⁰ in the reported unit count as ties. A reversal requires a strict loss with free movement and a strict win under sharing.

## Prediction sensitivity

Each entry counts subsets meeting the criterion on **both** walks. The walks evaluate the same fitted models.

| Criterion | Symbolic 65 | Visual 65 | Symbolic 200 | Visual 200 |
|---|---:|---:|---:|---:|
| Scaled vs ordinary logits reverses from loss to win | 640 | 640 | 466 | 637 |
| Restored movement beats ordinary logits | 640 | 640 | 303 | 0 |
| Restored movement beats shuffled restoration | 640 | 640 | 241 | 0 |
| Signed roots beat ordinary logits | 640 | 640 | 640 | 640 |
| Veto beats signed roots | 640 | 640 | 575 | 640 |

The primary symbolic walk at update 200 illustrates why the result changes. With free movement, scaled logits ranged from **−63.00 to +44.31 millibits** relative to ordinary logits. The maximum occurred with rooms-160-5, maze-160-5 and graph-160-10 using seeds 0, 2 and 4. Sharing favored scaled logits in every subset, so the 174 exceptions on this walk were wins under both policies. On the second walk there were 165 such exceptions. On the visual track there were zero and three respectively.

At update 200, both mass and accuracy showed the loss-to-win reversal in all 640 subsets on each track. The root advantage over ordinary logits also held for both map scores throughout. These are comparisons of subset means. An individual layout or seed can behave differently.

## When veto gains disagree

At update 200, compare veto with signed roots on the **same** layout and seed. Restricting to pairs with gains in both fresh mass and primary prediction gives the following accuracy outcomes.

| Track | Pairs meeting both conditions | Accuracy higher | Tied | Lower |
|---|---:|---:|---:|---:|
| Symbolic | 43 of 60 | 5 | 21 | 17 |
| Visual | 53 of 60 | 4 | 28 | 21 |

A higher mean weight on the correct successor can coexist with a lower fraction of correct top choices. When we first average all five seeds per layout, only one of 12 layouts on each track improves on all three measures. They are `maze-160-10-0` for symbols and `maze-80-5-0` for visual codes. These same layouts qualify on the second walk.

Across the balanced subsets, veto improved mass in 573 symbolic and 640 visual subsets. Accuracy improved in only 60 symbolic subsets (zero ties) and 24 visual subsets (48 ties). The full accuracy range was −11.27 to +1.60 points for symbols and −5.65 to +0.23 for visual codes.

## Reproduce and inspect

From the project root, run `python scripts/stress_transfer.py data/stress` with the Python standard library. The script validates the complete [observation panel](../data/transfer/observations.csv) and checks all 7,920 [seed gains](../data/transfer/seeds.csv) against it before enumerating subsets. Run `python -m pytest -q tests/test_stress_transfer.py` to verify the enumeration, witnesses, paired outcomes and saved tables.

- [Panel ranges](../data/stress/panels.csv) give sign counts and one witness for each extreme. A witness such as `rooms-80-5/maze-80-5/graph-80-5@012` abbreviates each development layout by dropping the final `-0` and identifies seed labels 0, 1 and 2. Equal extrema use the first enumerated witness.
- [Reversals](../data/stress/reversals.csv) classify the free and shared gains jointly and show an example on each side when available. The ordinary learner’s shift from free to shared is `shared_cost`. The scaled learner’s shift is `scaled_shift = shared_cost + shared − free`. All terms are oriented as gains.
- [Walk agreement](../data/stress/walks.csv) counts strict improvements on either or both walks for each contrast. The `loss_to_gain` row instead counts strict reversals. Rows labeled `restore_sham` compare restoration with shuffled restoration.
- [Joint veto outcomes](../data/stress/veto.csv) report every observed combination of signs with one witness, separately by walk and by layout–seed pair or five-seed layout average. Omitted combinations have zero count. The two walk tables share map scores.
