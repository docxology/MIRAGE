"""Five-by-five historical panel and score-sensitivity plates."""

from .graphics import K, L, R, RED, WHT, GREY, BORDER, B, S, M, read, robust, signed

LAYOUTS = ("original", "shuffled", "partition", "strip", "ring")


def runs(g):
    g.top(
        "Statistical audit",
        "Historical study",
        "Every pair behind the gap",
        "Each value compares live requests with direct donor replay for the same layout and seed. The outcome is the percentage of correctly recovered active clone-action pairs.",
    )
    data = {
        (x["layout"], int(x["seed"])): float(x["gain"])
        for x in read("robustness/pairs.csv")
        if (x["study"], x["contrast"], x["metric"]) == ("replay", "live", "active")
    }
    assert len(data) == 25
    g.text(L, 198, "LAYOUT", 9, M, GREY)
    for j in range(5):
        x = 176 + j * 69
        g.text(x, 198, f"SEED {j}", 9, M, GREY, "center")
    g.text(R, 198, "MEAN", 9, M, RED, "right")
    g.line(L, 207, R, 207, K)
    for i, w in enumerate(LAYOUTS):
        y = 231 + 32 * i
        g.text(L, y, w.title(), 11, B)
        vals = [data[w, j] for j in range(5)]
        for j, v in enumerate(vals):
            x = 176 + j * 69
            intensity = min(1.0, max(0.0, (v - 7) / 14))
            channels = [round(255 - (255 - q) * intensity) for q in (176, 0, 16)]
            g.box(x - 33, y - 19, 66, 28, "#" + "".join(f"{q:02X}" for q in channels))
            g.text(
                x, y, signed(v, 2), 10.4, M, WHT if intensity >= 0.65 else K, "center"
            )
        g.text(R, y, signed(sum(vals) / 5), 11, M, RED, "right")
    g.line(L, 375, R, 375, K)
    g.text(
        L,
        394,
        "Darker red indicates a larger gain. The final column averages all five seeds.",
        10,
        S,
        GREY,
    )
    g.heading(437, "Does the answer depend on the scoring rule?")
    for x, txt in [
        (L, "OUTCOME"),
        (314, "GAIN"),
        (435, "REWEIGHTED"),
        (R, "DELETE BOTH"),
    ]:
        g.text(x, 465, txt, 8.8, M, GREY, "left" if x == L else "right")
    for j, (key, label) in enumerate(
        [
            ("active", "Active-clone recovery, pp"),
            ("fixed", "Correct pose-action pairs, pp"),
            ("mass", "Correct successor mass, pp"),
            ("probe", "Independent loss reduction, mbit"),
        ]
    ):
        row = robust("replay", "live", key)
        y = 491 + 24 * j
        g.line(L, y - 16, R, y - 16)
        g.text(L, y, label, 10.4, S)
        g.text(314, y, signed(row["mean"]), 10.6, M, RED, "right")
        for x, lo, hi in [(435, "lo", "hi"), (R, "drop_both_low", "drop_both_high")]:
            g.text(
                x,
                y,
                f"{float(row[lo]):.2f} to {float(row[hi]):.2f}",
                9.6,
                M,
                K,
                "right",
            )
    g.line(L, 574, R, 574, K)
    g.para(
        L,
        600,
        "Reweighted shows the middle 95% of means from independent resampling of layout labels and seed labels, keeping their Cartesian product. Delete both spans all 25 ways to omit one full layout and one common seed. These ranges test sensitivity to this panel.",
        size=12.3,
        leading=16,
    )
    g.heading(687, "What five labels can establish")
    g.para(
        L,
        711,
        "All 25 paired differences favor live requests on every score above. Yet with only five independent signs on either axis, the smallest exact two-sided sign-flip probability is 2/32, or 0.0625. This design does not support a 5% rejection on either axis.",
        size=12.3,
        leading=16,
    )
    g.bottom(
        "Reproducible tables    /    data/robustness/pairs.csv and summary.csv",
        "S   /   01",
    )
    g.done()


def forest(g, y, rows, start=-12, stop=24, step=6):
    def scale(v):
        return 217 + 215 * (v - start) / (stop - start)

    for tick in range(start, stop + 1, step):
        x = scale(tick)
        g.line(x, y - 7, x, y + 28 * len(rows) - 6, K if tick == 0 else BORDER, 0.6)
        g.text(x, y - 17, str(tick).replace("-", "−"), 8, M, GREY, "center")
    for x, label in [(L, "PAIRED CHANGE"), (490, "MEAN"), (R, "POSITIVE")]:
        g.text(x, y - 17, label, 8.2, M, GREY, "left" if x == L else "right")
    for j, (study, key, metric, label) in enumerate(rows):
        r = robust(study, key, metric)
        yy = y + 8 + j * 28
        lo, v, hi = [float(r[k]) for k in ("lo", "mean", "hi")]
        if lo < start or hi > stop:
            raise ValueError(label)
        g.text(L, yy + 3.5, label, 10.3, S, limit=171)
        g.line(scale(lo), yy, scale(hi), yy, GREY, 1.2)
        for x in (scale(lo), scale(hi)):
            g.line(x, yy - 3, x, yy + 3, GREY, 1.1)
        if lo <= 0 <= hi:
            g.dot(scale(v), yy, 3.5, WHT, K, 1.4)
        else:
            g.box(scale(v) - 3.25, yy - 3.25, 6.5, 6.5, RED)
        g.text(490, yy + 3, signed(v), 9.7, M, K, "right")
        g.text(R, yy + 3, f"{r['wins']}/{r['n_pairs']}", 9.5, M, K, "right")


def sensitivity(g):
    g.top(
        "Statistical audit",
        "Movement matching",
        "The ranking depends on the score",
        "Positive values favor signed roots over ordinary logits. Mean movement fixes an aggregate distance. Row matching constrains each transition row separately.",
    )
    g.heading(194, "How does the matching rule change recovery?")
    forest(
        g,
        238,
        [
            ("policy", "mean_tv", "active", "Mean TV, active recovery"),
            ("policy", "row_tv", "active", "Row TV, active recovery"),
            ("policy", "row_tv", "fixed", "Row TV, correct pairs"),
            ("policy", "row_tv", "mass", "Row TV, successor mass"),
        ],
    )
    g.para(
        L,
        370,
        "Means in percentage points. Whiskers span the central 95% of the crossed resampling distribution. Open circles mark ranges that include zero. Positive counts use all 25 pairs.",
        size=10.4,
        font=S,
        col=GREY,
        leading=14,
    )
    g.line(L, 412, R, 412, K)
    g.heading(444, "How far could selective reporting move the result?")
    g.para(
        L,
        467,
        "Keep any three layouts and the same three seed labels across them. There are 100 such subsets. Each retains nine paired runs. The ranges below cover every possible choice.",
        size=12.3,
        leading=16,
    )
    allrows = {
        (r["study"], r["contrast"], r["metric"]): r
        for r in read("robustness/subsets.csv")
    }
    for x, txt in [
        (L, "CONTRAST"),
        (341, "MIN"),
        (406, "MAX"),
        (R, "POSITIVE SUBSETS"),
    ]:
        g.text(x, 526, txt, 8.7, M, GREY, "left" if x == L else "right")
    for j, (study, key, metric, label) in enumerate(
        [
            ("replay", "live", "active", "Live vs. direct replay"),
            ("replay", "joint_vs_live", "active", "Joint assignment vs. live"),
            ("policy", "direction", "active", "Root direction"),
            ("policy", "allocation", "active", "Root allocation"),
            ("policy", "row_tv", "active", "Row TV, active recovery"),
            ("policy", "row_tv", "mass", "Row TV, successor mass"),
        ]
    ):
        row = allrows[study, key, metric]
        y = 552 + 23 * j
        g.line(L, y - 15, R, y - 15)
        g.text(L, y, label, 10.4, S)
        g.text(341, y, signed(row["lowest"]), 10, M, K, "right")
        g.text(406, y, signed(row["highest"]), 10, M, K, "right")
        g.text(R, y, f"{row['wins']} / 100", 10, M, RED, "right")
    g.line(L, 681, R, 681, K)
    g.para(
        L,
        705,
        "Active recovery favors roots in 26 subsets under row matching. Successor mass favors roots in none. Only the last row uses mass. All other rows score active recovery. Overlapping subsets probe selection bias and provide no new replications.",
        size=12.4,
        leading=16,
    )
    g.bottom(
        "Sensitivity analysis    /    data/robustness/subsets.csv    /    TV = total variation",
        "S   /   02",
    )
    g.done()


def inputs(g):
    g.top(
        "Statistical audit",
        "Replay",
        "What information travels?",
        "Every intervention below changes the source of the movement requests or their destination. The recipient still chooses its own direction. The baseline is direct replay.",
    )
    g.heading(191, "What restores active-clone recovery?")
    forest(
        g,
        235,
        [
            ("replay", x, "active", n)
            for x, n in [
                ("random", "Random reassignment"),
                ("pose", "Pose-based assignment"),
                ("posterior", "Posterior alignment"),
                ("usage", "Usage ranking"),
                ("live", "Live requests"),
                ("joint", "Joint reassignment"),
            ]
        ],
        -10,
        20,
        5,
    )
    g.para(
        L,
        425,
        "Units are percentage points. Whiskers show the central 95% of means under crossed layout and seed resampling. All assignments are diagnostic interventions.",
        size=10.3,
        font=S,
        col=GREY,
        leading=14,
    )
    g.line(L, 465, R, 465, K)
    g.heading(497, "Which input matters most to the live rule?")
    keys = ("base", "gradient", "history")
    values = [float(robust("replay", k)["mean"]) for k in keys]
    start = L
    for k, v, col in zip(keys, values, (K, RED, "#777777"), strict=True):
        w = (R - L) * v / sum(values)
        g.box(start, 520, w - 1.5, 26, col)
        g.text(start + w / 2, 537, signed(v), 10.3, M, WHT, "center")
        start += w
    for i, (label, col) in enumerate(
        [
            ("Base probabilities", K),
            ("Current gradient", RED),
            ("Adam moments", "#777777"),
        ]
    ):
        x = L + i * 177
        g.box(x, 562, 7, 7, col)
        g.text(x + 14, 569, label, 10, S)
    g.para(
        L,
        604,
        "We averaged each input’s contribution over all six orders of switching from donor to recipient. The three values sum to the live gain before rounding. The base contribution is largest. It includes interactions with the evolving learner.",
        size=12.3,
        leading=16,
    )
    g.heading(686, "Where the explanation stops")
    g.para(
        L,
        710,
        "Joint assignment uses current requests and gains only "
        + signed(robust("replay", "joint_vs_live")["mean"]).lstrip("+")
        + " points over live calculation. Its crossed range includes zero. Using the current state helps target movement, but the intervention cannot identify a unique physical meaning for each clone.",
        size=12.2,
        leading=16,
    )
    g.bottom(
        "Factorial reconstruction    /    data/robustness/weights.csv and summary.csv",
        "S   /   03",
    )
    g.done()
