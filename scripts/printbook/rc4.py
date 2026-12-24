"""RC4 diagnostic plates from the signed development tables."""

from statistics import fmean
from .graphics import L, R, K, RED, GREY, PALE, B, M, T, read, signed


def policy(g):
    g.top(
        "Allocation",
        "RC4   /   01",
        "Which rows get to move?",
        "Both learners use logit Adam. One rescales its direction after moment estimation. On symbolic grids the early winner changes when ordinary logits can choose their row shares.",
    )

    def x(z):
        return 396 + z * 9

    profiles = read("policies/robustness.csv")

    def result(t, group, contrast):
        return next(
            r
            for r in profiles
            if r["track"] == t
            and r["group"] == group
            and r["walk"] == "bits"
            and r["contrast"] == contrast
        )

    def gain(t, group, k):
        return float(result(t, group, k)["mean_mbit"])

    t = "symbolic"
    g.heading(193, "Rescaling gain in rooms and mazes")
    g.text(R, 193, "mbit per transition", 9, M, GREY, "right")
    for k in range(-15, 16, 5):
        g.line(x(k), 229, x(k), 395, K if k == 0 else "#dddddd")
        g.text(x(k), 218, str(k), 9, M, GREY, "center")
    for i, (label, code, step) in enumerate(
        (
            ("Same rows", "three_way", 65),
            ("Same total", "proportional", 65),
            ("Bilateral", "bilateral_65", 65),
            ("Bilateral", "bilateral_200", 200),
        )
    ):
        y = 250 + i * 41
        d = gain(t, "grids", code)
        g.text(L, y, label, 12, B)
        g.text(203, y, f"step {step}", 10, M, GREY, "right")
        g.line(x(0), y - 4, x(d), y - 4, RED if d < 0 else K, 4)
        g.dot(x(d), y - 4, 4.1, RED if d < 0 else K)
        g.text(
            x(d) + (9 if d > 0 else -9),
            y,
            signed(d),
            10,
            M,
            RED if d < 0 else K,
            "left" if d > 0 else "right",
        )
    g.para(
        L,
        418,
        "Positive values favor rescaling. For the same-total control, ordinary logits divide the original total in proportion to their own requests. The rescaled path stays fixed. All 40 symbolic grid pairs switch winner on both walks. Removing the shuffled learner from the row minimum alone changes the comparison by less than 0.01 mbit per case.",
        size=11.8,
        leading=15,
    )
    g.line(L, 480, R, 480, K)
    for x0, label in [
        (L, "Panel"),
        (278, "Rows, 65"),
        (374, "Total, 65"),
        (464, "Pair, 65"),
        (R, "Pair, 200"),
    ]:
        g.text(x0, 499, label.upper(), 9, M, GREY, "left" if x0 == L else "right")
    for i, (t, f, n) in enumerate(
        [
            ("symbolic", "grids", "Symbolic grids"),
            ("symbolic", "graph", "Symbolic graphs"),
            ("visual", "grids", "Visual grids"),
            ("visual", "graph", "Visual graphs"),
        ]
    ):
        y = 525 + i * 23
        g.text(L, y, n, 11, B)
        for a, k in zip(
            (278, 374, 464, R),
            ("three_way", "proportional", "bilateral_65", "bilateral_200"),
        ):
            d = gain(t, f, k)
            g.text(a, y, signed(d), 11, M, RED if d < 0 else K, "right")
    g.box(L, 620, R - L, 120, PALE)
    g.text(L + 12, 646, "Only ordinary logits were slowed", 14, B)
    assert all(
        float(r["post_sets_min_share"]) == 1
        for r in read("policies/bilateral/paired.csv")
    )
    g.para(
        L + 12,
        668,
        "In the bilateral test, both learners retain their own row shares. Rescaling proposed the smaller total on all 24,000 steps. At step 200 it won 32 of 40 symbolic grid pairs on each walk. Changing the policy changes future gradients and moments. This experiment cannot identify a direction advantage for signed roots.",
        R - L - 24,
        12,
        T,
        15,
    )
    g.text(
        L,
        765,
        "12 development layouts   /   5 paired seeds   /   First walk   /   Exploratory",
        9,
        M,
        GREY,
    )
    g.bottom(
        "Evidence    /    data/policies    /    Mean of seed means within layouts",
        "RC4   /   01",
    )
    g.done()


def calibration(g):
    g.top(
        "Scoring",
        "RC4   /   02",
        "What can a decoder recover?",
        "A missing source prevents prediction. A missing target can make a correct prediction impossible even when the source is covered. Rescore the same transitions to test sensitivity.",
    )
    scores = read("calibration/scores.csv")
    design = read("calibration/support.csv")
    maze = "maze-160-10-0"
    r = next(r for r in design if r["world"] == maze and r["track"] == "symbolic")
    cap = int(r["fixed_pair_upper_pairs"])
    n = int(r["fixed_pair_denominator"])
    g.heading(191, "One development maze with 160 poses and 10 symbols")
    x = L
    for key, tc in zip(
        (
            "fixed_pair_upper_pairs",
            "excluded_source_pairs",
            "additional_excluded_target_pairs",
        ),
        (K, GREY, RED),
    ):
        p = int(r[key])
        w = (R - L) * p / n
        g.box(x, 213, w - 1, 51, tc)
        g.text(x + w / 2, 245, p, 16, M, "#ffffff", "center")
        x += w
    g.para(
        L,
        286,
        f"Of {n} pose and action pairs, {r['excluded_source_pairs']} have an unseen source. A further {r['additional_excluded_target_pairs']} lack a target label. At most {cap} pairs remain, giving a {100 * cap / n:.0f}% ceiling for fixed accuracy and successor mass. A fitted decoder may do worse.",
        size=12.5,
        leading=16,
    )
    g.heading(359, "Same 1,200 matrices with different calibration walks")
    g.line(L, 376, R, 376, K)
    for x, title in ((L, "Successor mass, pp"), (393, "Original"), (R, "Restarts")):
        g.text(x, 396, title.upper(), 9, M, GREY, "left" if x == L else "right")
    idx = {(r["world"], r["track"], r["arm"], int(r["seed"])): r for r in scores}
    for j, (track, title) in enumerate([("symbolic", "Symbols"), ("visual", "Visual")]):
        for i, (a, b, label) in enumerate(
            [
                ("post", "logit", "free rescaling"),
                ("shared_post", "shared_logit", "shared rescaling"),
                ("root", "logit", "roots in this maze"),
            ]
        ):
            y = 424 + 81 * j + 23 * i
            g.text(L, y, f"{title}   /   {label}", 11.6, B)
            for x, m in [(393, "fresh_mass"), (R, "pose_complete_mass")]:
                gain = 100 * fmean(
                    float(v[m]) - float(idx[w, t, b, s][m])
                    for (w, t, arm, s), v in idx.items()
                    if t == track and arm == a and (a != "root" or w == maze)
                )
                g.text(x, y, signed(gain), 11.7, M, RED if gain < 0 else K, "right")
    g.line(L, 571, R, 571, K)
    g.para(
        L,
        596,
        "Changes are relative to corresponding ordinary logits. The first two rows per track average 12 layouts. The third isolates the maze above. Restarts use 101 walks with 99 contributing positions each. They change occupancy and history as well as pose coverage.",
        size=12,
        leading=15,
    )
    g.heading(676, "What is still hidden?")
    counts = [
        sum(
            r["track"] == t
            and r["split"] == "heldout"
            and float(r["fixed_pair_ceiling"]) < 1
            for r in design
        )
        for t in ("symbolic", "visual")
    ]
    g.para(
        L,
        700,
        f"The original walks cap {counts[0]} symbolic and {counts[1]} visual held-out layouts below 100%. Only design support was inspected. All-pairs navigation and distances accompany the historical route score. The campaign retains the original primary outcome.",
        size=12,
        leading=16,
    )
    g.bottom(
        "Evidence    /    data/calibration    /    One endpoint per arm and seed at step 200",
        "RC4   /   02",
    )
    g.done()


def masked(g):
    g.top(
        "Prediction",
        "RC4   /   03",
        "What does a transition mask buy?",
        "A neural predictor can spend probability on symbol transitions missing from the training walk. We test how much it gains by removing those choices at evaluation and by applying the same constraint during training.",
    )
    rows = {
        (r["track"], r["kind"], r["contrast"]): r
        for r in read("masked/summary.csv")
        if r["family"] == "all"
    }
    g.text(L, 201, "PROBE LOSS SAVED   /   MILLIBITS PER NEXT SYMBOL", 10, M, GREY)
    g.box(L, 219, 12, 12, K)
    g.text(L + 19, 229, "Output conditioning", 11, B)
    g.box(255, 219, 12, 12, RED)
    g.text(275, 229, "Additional effect of masked training", 11, B)
    left = 196
    for n in range(0, 161, 40):
        g.line(left + n * 1.78, 263, left + n * 1.78, 444)
        g.text(left + n * 1.78, 256, str(n), 9, M, GREY, "center")
    for i, (t, a) in enumerate(
        (
            ("symbolic", "gru"),
            ("symbolic", "transformer"),
            ("visual", "gru"),
            ("visual", "transformer"),
        )
    ):
        y = 285 + 45 * i
        name = ("Symbols" if t == "symbolic" else "Visual") + (
            "   /   GRU" if a == "gru" else "   /   Transformer"
        )
        g.text(L, y, name, 11, B)
        x = left
        for c, color in (("output_mask", K), ("training_given_mask", RED)):
            width = 1.78 * float(rows[t, a, c]["gain_mbit"])
            g.box(x, y - 12, width, 16, color)
            x += width
        joint = rows[t, a, "joint_mask"]
        g.text(R, y, signed(joint["gain_mbit"]), 11, M, K, "right")
        g.text(
            left,
            y + 18,
            f"Positive in {joint['positive_layouts']} of 12 layouts",
            9,
            M,
            GREY,
        )
    g.line(L, 463, R, 463, K)
    g.text(L, 489, "Where the effect comes from", 15, B)
    g.para(
        L,
        511,
        "The largest gain comes from training the visual GRU with the mask. Conditioning its original output saves 40.15 millibits. Refitting under the constraint saves another 123.68. This decomposition depends on the order of the interventions.",
        size=12,
        leading=16,
    )
    g.box(L, 588, R - L, 110, PALE)
    g.text(L + 12, 613, "A control where masking should do nothing", 14, B)
    g.para(
        L + 12,
        636,
        "One symbolic graph exposed every possible transition. The two fits produced identical model states in all ten comparisons across two architectures and five seeds. No probability floor was needed in this sweep.",
        R - L - 24,
        11.6,
        T,
        15,
    )
    g.para(
        L,
        726,
        "Each bar averages five paired seeds in each of twelve development layouts at update 200. The 480 fits measure next-symbol prediction. They do not establish map recovery.",
        size=11.4,
        leading=15,
    )
    g.bottom(
        "Evidence    /    data/masked    /    240 paired comparisons", "RC4   /   03"
    )
    g.done()
