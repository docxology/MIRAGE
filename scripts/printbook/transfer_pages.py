"""The ten-arm transfer study. All plotted values come from the paired data."""

from statistics import mean
from .graphics import L, R, K, RED, PALE, GREY, BORDER, B, M, S, read, signed
from .front import hero

TRACKS = ("symbolic", "visual")
LABELS = ("Symbols", "Visual codes")
TABLE = {
    (r["track"], int(r["horizon"]), r["metric"], r["contrast"]): r
    for r in read("transfer/summary.csv")
}
BUDGET = {
    (r["track"], int(r["horizon"]), r["arm"]): r
    for r in read("transfer/budgets.csv")
    if r["world"] == "all"
}
RAW = read("transfer/observations.csv")
WORLD = read("transfer/worlds.csv")
REV = read("transfer/reversals.csv")


def panel(t, c, h=65, m="bits", k="mean"):
    return float(TABLE[t, h, m, c][k])


def rows(t, h=65, m="bits"):
    return [
        r
        for r in REV
        if r["track"] == t and r["metric"] == m and int(r["horizon"]) == h
    ]


def val(t, arm, h=65, m="bits"):
    return mean(
        float(r[m])
        for r in RAW
        if (r["track"], r["arm"], int(r["horizon"])) == (t, arm, h)
    )


def bridge(t, k, h=65):
    return mean(float(r[k]) for r in rows(t, h))


def header(g, y, head):
    for i, (x, s) in enumerate(head):
        g.text(x, y, s.upper(), 8.6, M, GREY, "right" if i else "left")
    g.line(L, y + 9, R, y + 9, K, 0.8)


def datum(g, x, y, n, col=K, d=2):
    g.text(x, y, signed(n, d), 10.8, M, col, "right")


def abstract(g):
    g.top(
        "Graphical abstract",
        "Development sweep",
        "Shared row limits reverse the ranking",
        "At update 65 on the first walk, rescaling loses when each learner sets its own step. When three learners share the smallest proposed distance in each row, the ordering flips.",
    )
    ok = [sum(r["pattern"] == "loss_to_gain" for r in rows(t)) for t in TRACKS]
    assert ok == [12, 12] and all(
        float(r[k]) < 0
        for t in TRACKS
        for r in rows(t)
        for k in ("baseline_shift", "scaled_shift")
    )
    hero(
        g,
        234,
        "12 / 12",
        "layouts reverse on each track",
        "On the first walk at update 65, both learners also lose ground in every layout. Ordinary logits lose much more.",
    )
    g.line(L, 263, R, 263, K, 0.8)
    g.heading(291, "Prediction loss before and after the constraint")
    g.text(
        L,
        309,
        "Bits per transition. Lower is better. Averages give the twelve layouts equal weight.",
        10,
        S,
        GREY,
    )
    for j, t in enumerate(TRACKS):
        x = L + 270 * j
        g.text(x, 339, LABELS[j], 11.5, B)
        for v in (0.9, 1.0, 1.1, 1.2, 1.3):
            y = 498 - (v - 0.9) * 360
            g.line(x + 51, y, x + 179, y, BORDER, 0.6)
        for arm, col in [("logit", K), ("post", RED)]:
            a, b = val(t, arm), val(t, "shared_" + arm)
            y1, y2 = 498 - (a - 0.9) * 360, 498 - (b - 0.9) * 360
            g.line(x + 51, y1, x + 179, y2, col, 2.15)
            for xx, y, n, align, dx in [
                (x + 51, y1, a, "right", -9),
                (x + 179, y2, b, "left", 9),
            ]:
                if arm == "logit":
                    g.dot(xx, y, 4, col)
                else:
                    g.box(xx - 4, y - 4, 8, 8, col)
                g.text(xx + dx, y + 3.3, f"{n:.3f}", 10, M, col, align)
        for xx, lab in [(x + 51, "Free"), (x + 179, "Shared")]:
            g.text(xx, 515, lab, 10, B, K, "center")
    g.dot(L + 4, 542, 3.4, K)
    g.text(L + 16, 545, "Ordinary logits", 10, S)
    g.box(L + 147, 539, 7, 7, RED)
    g.text(L + 163, 545, "Rescaled logits", 10, S)
    g.line(L, 565, R, 565, K)
    g.heading(594, "What changed for each learner?")
    header(
        g,
        621,
        [
            (L, "Sharing minus free, gain"),
            (304, "Ordinary"),
            (419, "Rescaled"),
            (R, "Difference"),
        ],
    )
    for j, t in enumerate(TRACKS):
        y = 653 + 24 * j
        g.text(L, y, LABELS[j] + "  /  mbit", 10.7, B)
        for x, n in [
            (304, bridge(t, "baseline_shift")),
            (419, bridge(t, "scaled_shift")),
            (R, panel(t, "interaction")),
        ]:
            datum(g, x, y, n, RED if x == R else K)
    g.line(L, 691, R, 691)
    g.para(
        L,
        715,
        "Each row compares a learner with its own free run. A negative gain means higher loss. The rescaled learner still trails unconstrained ordinary logits by %.2f mbit on symbols and %.2f mbit on visual codes."
        % tuple(-bridge(t, "shared_vs_free_logit") for t in TRACKS),
        size=12.15,
    )
    g.bottom(
        "Five seeds per world    /    Two observation tracks    /    1 mbit = 0.001 bit per transition",
        "04   /   ABSTRACT",
    )
    g.done()


def layouts(g):
    g.top(
        "Transfer",
        "Layout effects",
        "Every layout changes sides",
        "Each segment joins two comparisons of rescaled and ordinary logits. A point to the right of zero favors rescaling. The outcome is mean prediction gain in mbit at update 65.",
    )
    g.dot(L + 4, 185, 3.4, K)
    g.text(L + 15, 188, "Free movement", 10, B)
    g.box(L + 147, 181, 7, 7, RED)
    g.text(L + 163, 188, "Shared movement", 10, B)
    g.text(R, 188, "Each mark averages five paired seeds.", 9.5, S, GREY, "right")
    for j, t in enumerate(TRACKS):
        x = L + 119 + j * 203
        g.text(x, 223, LABELS[j], 12, B)

        def axis(v):
            return x + (v + 350) * 0.303

        for tick in (-300, -150, 0, 150):
            xx = axis(tick)
            g.line(
                xx, 254, xx, 617, K if tick == 0 else BORDER, 0.8 if tick == 0 else 0.5
            )
            g.text(xx, 245, str(tick).replace("-", "−"), 8.3, M, GREY, "center")
        for i, r in enumerate(rows(t)):
            y = 271 + i * 29 + 10 * (i // 4)
            if not j:
                name, n, alias, _ = r["world"].split("-")
                if i % 4 == 0:
                    g.line(L, y - 16, R, y - 16, K, 0.55)
                g.text(L, y + 3, name.title(), 9.7, B)
                g.text(L + 105, y + 3, n + " / " + alias, 9.4, M, GREY, "right")
            a, b = axis(float(r["free"])), axis(float(r["shared"]))
            g.line(a, y, b, y, "#777777", 1.25)
            g.dot(a, y, 3.5, K)
            g.box(b - 3.3, y - 3.3, 6.6, 6.6, RED)
    g.line(L, 627, R, 627, K)
    g.para(
        L,
        650,
        "The labels give pose count and nominal symbol count. Visual codes use the same frozen encoder in every world. Symbolic graphs contribute especially large swings.",
        size=11.2,
        font=S,
        col=GREY,
        leading=14,
    )
    g.heading(708, "What if the original room is removed?")
    g.para(
        L,
        731,
        "The mean change in relative gain is still %s mbit for symbols and %s mbit for visual codes. The other eleven worlds were used for development too. Omitting one result cannot reverse that design choice."
        % tuple(signed(panel(t, "interaction", k="exclude_origin")) for t in TRACKS),
        size=11.8,
    )
    g.bottom(
        "Paired layout means    /    data/transfer/reversals.csv    /    Primary walk",
        "T   /   01",
    )
    g.done()


def uncertainty(g):
    g.top(
        "Transfer",
        "Statistical sensitivity",
        "How much do the graphs matter?",
        "Subtract the free gain from the shared gain, layout by layout. This difference measures the change in relative performance. It can grow when the comparison learner deteriorates.",
    )
    g.heading(190, "Average change in relative gain, mbit")
    fam = read("transfer/families.csv")
    for j, t in enumerate(TRACKS):
        x = L + j * 270
        g.text(x, 219, LABELS[j], 11.5, B)
        for i, f in enumerate(("rooms", "maze", "graph")):
            y = 245 + 27 * i
            (n,) = [
                float(r["mean"])
                for r in fam
                if r["family"] == f
                and r["track"] == t
                and r["horizon"] == "65"
                and r["metric"] == "bits"
                and r["contrast"] == "interaction"
            ]
            g.text(x, y, f.title(), 10, S)
            g.box(x + 50, y - 9, n * 0.42, 10, RED if i == 2 else K)
            g.text(x + 238, y, signed(n, 1), 10, M, K, "right")
        g.line(x + 50, 229, x + 50, 309, K, 0.6)
    g.text(
        L,
        335,
        "Each bar represents four layouts. All six bars start at zero and use the same scale.",
        10,
        S,
        GREY,
    )
    header(
        g, 379, [(L, "Panel sensitivity, mbit"), (381, "Symbols"), (R, "Visual codes")]
    )
    for i, (title, key) in enumerate(
        [
            ("Full mean", "mean"),
            ("Median layout", "median"),
            ("Range of layout means", ""),
            ("Omit one shared seed", "drop_seed_"),
            ("Omit one layout and one seed", "drop_crossed_"),
            ("Omit one family", "drop_family_"),
            ("Repeat on a second walk", "replicate_bits"),
        ]
    ):
        y = 410 + i * 24
        g.text(L, y, title, 10.7, S)
        for j, t in enumerate(TRACKS):
            r = TABLE[t, 65, "bits", "interaction"]
            if key in ("mean", "median"):
                v = signed(r[key])
            elif key == "replicate_bits":
                v = signed(panel(t, "interaction", m=key))
            else:
                v = " to ".join(signed(r[key + k], 1) for k in ["low", "high"])
            g.text((381, R)[j], y, v, 10.2, M, RED if i in (0, 6) else K, "right")
        g.line(L, y + 8, R, y + 8)
    g.heading(604, "A stress test for the inference")
    g.para(
        L,
        629,
        "With twelve positive layout means, the exact two-sided tail under independent fair signs is 2 / 4,096. Holm correction across the two primary tracks gives 0.00098 for each. The other 130 tests are adjusted as a separate exploratory family.",
        size=12.3,
    )
    g.para(
        L,
        699,
        "The layouts share generators, seed labels and an encoder trained on development data. If only three family signs were independent, unanimity would give 2 / 8 = 0.25. The observed consistency is real on this panel. Its population precision depends on assumptions the design cannot test.",
        size=12.3,
    )
    g.bottom(
        "Deletion ranges are sensitivity checks, without a population confidence level.",
        "T   /   02",
    )
    g.done()


def restore(g):
    g.top(
        "Transfer",
        "New optimizer control",
        "A local fix fades by update 200",
        "We gave the rescaled direction the distance proposed by ordinary logits at its own state. This rule needs no donor. Extension stops just before any probability would reach zero.",
    )
    g.heading(192, "Gain over ordinary logits, mbit")
    for j, t in enumerate(TRACKS):
        x = L + 268 * j
        g.text(x, 222, LABELS[j], 11.8, B)
        for v in (-100, 0, 100, 200, 300, 400, 500, 600):
            y = 390 - v * 0.245
            g.line(x + 29, y, x + 215, y, K if v == 0 else BORDER, 0.5)
            g.text(x + 23, y + 3, str(v).replace("-", "−"), 8, M, GREY, "right")
        for w in rows(t):
            a, b = [
                next(
                    float(r["mean"])
                    for r in WORLD
                    if r["track"] == t
                    and r["contrast"] == "restore"
                    and r["metric"] == "bits"
                    and int(r["horizon"]) == h
                    and r["world"] == w["world"]
                )
                for h in (65, 200)
            ]
            g.line(x + 50, 390 - a * 0.245, x + 183, 390 - b * 0.245, "#9A9A9A", 0.8)
        a, b = [panel(t, "restore", h=h) for h in (65, 200)]
        g.line(x + 50, 390 - a * 0.245, x + 183, 390 - b * 0.245, RED, 2.3)
        for xx, n, lab in [(x + 50, a, "65"), (x + 183, b, "200")]:
            g.dot(xx, 390 - n * 0.245, 4, RED)
            g.text(xx, 441, lab + " updates", 9.4, B, K, "center")
        g.text(x + 50, 462, signed(a), 11, M, RED, "center")
        g.text(x + 183, 462, signed(b), 11, M, RED, "center")
    g.text(
        L,
        488,
        "Gray lines join layout means. Red joins the two panel means. Intermediate steps were not scored.",
        10,
        S,
        GREY,
    )
    header(
        g,
        526,
        [
            (L, "Restoration vs."),
            (255, "Update"),
            (399, "Symbols"),
            (R, "Visual codes"),
        ],
    )
    for i, (name, c, h) in enumerate(
        [
            ("Ordinary logits", "restore", 65),
            ("Ordinary logits", "restore", 200),
            ("Shuffled factors", "restore_sham", 65),
            ("Shuffled factors", "restore_sham", 200),
        ]
    ):
        y = 557 + 23 * i
        g.text(L, y, name, 10.5, S)
        g.text(255, y, h, 10, M, GREY, "right")
        for j, t in enumerate(TRACKS):
            r = TABLE[t, h, "bits", c]
            g.text(
                (399, R)[j],
                y,
                f"{signed(r['mean'])}   {r['wins']:>2}/12",
                10.4,
                M,
                RED if h == 200 else K,
                "right",
            )
    g.line(L, 644, R, 644, K)
    g.para(
        L,
        666,
        "Table cells show gain and number of winning layouts. On the second walk at 200, restoration also trails ordinary logits on average by %.2f and %.2f mbit."
        % tuple(-panel(t, "restore", 200, "replicate_bits") for t in TRACKS),
        size=12.1,
    )
    g.para(
        L,
        720,
        "At 65, the boundary cap costs only %.2f%% and %.2f%% of requested travel. Realized paths are still longer than ordinary free paths because later requests arise from different states."
        % tuple(float(BUDGET[t, 65, "restore"]["cap_shortfall_pct"]) for t in TRACKS),
        size=12.1,
    )
    g.bottom(
        "Independent local rule    /    The sham permutes scale factors within each row.",
        "T   /   03",
    )
    g.done()


def tests(g):
    g.top(
        "Transfer",
        "Two walks and two horizons",
        "Where the reversal breaks",
        "Each fitted model predicts the next observation on two fresh walks. Each contains 8,192 transitions. A second walk tests measurement sensitivity without adding more training seeds.",
    )
    g.heading(194, "How many layouts change from a loss to a gain?")
    header(
        g,
        226,
        [
            (L, "Track / updates"),
            (289, "Free"),
            (374, "Shared"),
            (472, "Walk 1"),
            (R, "Walk 2"),
        ],
    )
    for i, (t, h) in enumerate([(t, h) for h in (65, 200) for t in TRACKS]):
        y = 259 + i * 25
        g.text(L, y, LABELS[i % 2] + f"   /   {h}", 10.6, B)
        for x, c in [(289, "free"), (374, "shared")]:
            datum(g, x, y, panel(t, c, h))
        for x, m in [(472, "bits"), (R, "replicate_bits")]:
            n = sum(r["pattern"] == "loss_to_gain" for r in rows(t, h, m))
            g.text(x, y, f"{n:>2} / 12", 10.7, M, RED if n < 12 else K, "right")
        g.line(L, y + 8, R, y + 8)
    g.para(
        L,
        368,
        "Free and shared columns give mean rescaling gains on walk 1 in mbit. The last two columns count layouts where the free gain is negative and the shared gain is positive.",
        size=10.5,
        font=S,
        leading=14,
        col=GREY,
    )
    g.heading(430, "The exceptions at 200 updates")
    exceptions = [
        (t, m, r)
        for t in TRACKS
        for m in ("bits", "replicate_bits")
        for r in rows(t, 200, m)
        if r["pattern"] != "loss_to_gain"
    ]
    assert len(exceptions) == 4
    for i, (t, m, r) in enumerate(exceptions):
        y = 459 + i * 23
        g.text(L, y, "Walk " + ("1" if m == "bits" else "2"), 10.2, S)
        g.text(L + 65, y, t.title(), 10.5, B)
        g.text(L + 150, y, r["world"], 10.5, M)
        g.text(
            R,
            y,
            "Free " + signed(r["free"]) + "   Shared " + signed(r["shared"]),
            10.2,
            M,
            RED,
            "right",
        )
    g.line(L, 548, R, 548, K)
    g.para(
        L,
        574,
        "Rescaling already wins with free movement in these cases. On the second walk, one visual maze crosses zero while a symbolic graph falls below it. All twelve shared gains stay positive on both tracks.",
        size=12.3,
    )
    g.heading(650, "Which result is stable?")
    g.para(
        L,
        675,
        "Sharing raises mean prediction loss for each learner on every layout, on both walks and at both horizons. At update 200, shared rescaling still trails free ordinary logits by %.2f and %.2f mbit on average on walk 1."
        % tuple(-bridge(t, "shared_vs_free_logit", 200) for t in TRACKS),
        size=12.3,
    )
    g.text(
        L,
        762,
        "Positive gain means lower loss. These early checkpoints cannot predict the final ranking.",
        10,
        S,
        GREY,
    )
    g.bottom(
        "First and second prediction walks    /    Same fitted transition matrices",
        "T   /   04",
    )
    g.done()


def maps(g):
    g.top(
        "Transfer",
        "Fixed-pair map audit",
        "Two map scores disagree",
        "At update 200 we also measure probability assigned to the true successor and how often it ranks first. Each pose and action has equal weight. Unscored pairs contribute zero.",
    )
    g.heading(188, "Changes in decoded transition recovery, percentage points")
    for j, label in enumerate(LABELS):
        g.text((331, 494)[j], 218, label, 11.5, B, K, "center")
    header(
        g,
        239,
        [
            (L, "First arm vs. reference"),
            (321, "Mass"),
            (391, "Top 1"),
            (483, "Mass"),
            (R, "Top 1"),
        ],
    )
    for i, (lab, c) in enumerate(
        [
            ("Signed roots vs. logits", "root"),
            ("Veto vs. signed roots", "veto"),
            ("Rescaling vs. logits", "free"),
            ("Shared rescaling vs. shared logits", "shared"),
            ("Local restoration vs. logits", "restore"),
            ("Restoration vs. its sham", "restore_sham"),
        ]
    ):
        y = 271 + 25 * i
        g.text(L, y, lab, 10.4, B if i == 1 else S)
        for j, t in enumerate(TRACKS):
            for x, m in [(321, "fresh_mass"), (391, "accuracy")]:
                datum(g, x + 162 * j, y, panel(t, c, 200, m), RED if i == 1 else K)
        g.line(L, y + 8, R, y + 8)
    g.heading(441, "Preventing sign crossings changes more than signs")
    g.para(
        L,
        465,
        "Vetoing crossings raises mean mass. Top-choice accuracy drops on seven symbolic and six visual layouts, with four and five ties. At 200, signed roots travel %.2f and %.2f times as far as ordinary logits. The veto reduces those ratios to %.2f and %.2f. It changes the update itself."
        % tuple(
            float(BUDGET[t, 200, a]["ratio_vs_free_logit"])
            for a in ("root", "veto")
            for t in TRACKS
        ),
        size=12.15,
    )
    g.heading(559, "Two limits on the decoder")
    g.para(
        L,
        583,
        "The 160-pose mazes have 99.375% and 74.375% source coverage. In the ten-symbol maze, only 312 of 480 pairs can score (65%). In visual graph-160-10-0, 38 poses share 32 clones. At least 18 targets are unreachable, capping both scores at 96.25%.",
        size=12.15,
    )
    g.box(L, 655, R - L, 109, PALE)
    g.box(L, 655, 3, 109, RED)
    vals = []
    for t in TRACKS:
        sample = [
            r
            for r in rows(t, 200, "fresh_mass")
            if not r["world"].startswith("maze-160-")
            and (t == "symbolic" or r["world"] != "graph-160-10-0")
        ]
        assert all(r["pattern"] == "loss_to_gain" for r in sample)
        vals.append(mean(float(r["shared"]) - float(r["free"]) for r in sample))
    g.text(L + 14, 679, "Excluding the affected layouts", 12, B)
    g.para(
        L + 14,
        700,
        "The mass ranking still reverses in 10 of 10 symbolic layouts and 9 of 9 visual layouts. The mean changes in relative gain are %s and %s points. Removing only the over-capacity graph leaves a visual root advantage of 47.57 points."
        % tuple(signed(x) for x in vals),
        width=R - L - 27,
        size=11.8,
        leading=15,
    )
    g.bottom(
        "Mass and top choice use the same fixed denominator. A clone-based score uses a different one.",
        "T   /   05",
    )
    g.done()


def method(g):
    g.top(
        "Transfer",
        "Study design",
        "What was held fixed?",
        "We varied the learner while keeping the world, training walk and initial probabilities paired. We then tested how different restrictions on the update changed the comparison.",
    )
    for i, (x, n, lab) in enumerate(
        [
            (L, "12", "worlds"),
            (L + 100, "2", "tracks"),
            (L + 190, "5", "seeds"),
            (L + 274, "10", "arms"),
            (L + 381, "1,200", "training paths"),
        ]
    ):
        g.text(x, 220, n, 33, B, RED if i == 4 else K, tracking=-1.1)
        g.text(x, 238, lab, 10, S)
        if i < 4:
            g.text(x + [70, 54, 52, 70][i], 215, "×" if i < 3 else "=", 16, B, GREY)
    g.line(L, 260, R, 260, K)
    for i, (name, detail) in enumerate(
        [
            (
                "Seven learners choose their own steps",
                "Ordinary logits, post-Adam rescaling and its shuffled control, signed roots and crossing veto, local restoration and its shuffled control. Each learner updates its own moments. The shuffles reuse one step-indexed permutation schedule for equal row shapes.",
            ),
            (
                "Three learners share one movement limit",
                "Ordinary, rescaled and shuffled logits propose probability updates. For each row, each travels the minimum of their three total variation distances along its own proposal. After one step their states can differ. This isolates a joint policy, with no single fixed path.",
            ),
            (
                "Two checkpoints, one training schedule",
                "Measure the first 65 and 200 updates of the 2,000-update cosine schedule. The observation encoder is frozen. A common training seed stays paired across learners. The method comparison uses the same track, so different alphabets never enter a direct loss contrast.",
            ),
            (
                "Independent checks and their limits",
                "A separate forward filter checked the first walk at update 200. The evidence retains all 120 case records and 1,200 matrix hashes. Rebuilding the inputs checks the data. Verifying new matrix values requires rerunning training. The development runs cannot qualify the broader benchmark.",
            ),
        ]
    ):
        y = 293 + 119 * i
        g.text(L, y, f"0{i + 1}", 10, M, RED)
        g.text(L + 34, y, name, 13.4, B, tracking=-0.22)
        g.para(L + 34, y + 23, detail, width=R - L - 35, size=11.95, leading=15)
        if i < 3:
            g.line(L, y + 95, R, y + 95)
    g.text(
        L,
        765,
        "The next three pages measure observability with a known map, before fitting any learner.",
        10.4,
        B,
        RED,
    )
    g.bottom(
        "Development experiment    /    scripts/transfer.cpp and scripts/transfer.py",
        "T   /   07",
    )
    g.done()


def selection(g):
    g.top(
        "Transfer",
        "Retrospective stress test",
        "Which findings survive selection?",
        "Pick one room, one maze and one graph. Keep any three common seed labels. All 64 choices of layouts and ten choices of seeds give 640 overlapping panels, each with nine paired runs.",
    )
    selected = {
        (r["track"], int(r["horizon"]), r["event"]): int(r["both"])
        for r in read("stress/walks.csv")
    }
    g.heading(193, "Panels showing the same result on both walks")
    g.box(L, 211, 8, 8, K)
    g.text(L + 14, 218, "65 updates", 10, S)
    g.box(L + 109, 211, 8, 8, RED)
    g.text(L + 123, 218, "200 updates", 10, S)
    for j, t in enumerate(TRACKS):
        x = L + 220 + j * 154
        g.text(x, 250, LABELS[j], 10.8, B)
        for i, (c, title) in enumerate(
            [
                ("loss_to_gain", "Rescaling reverses"),
                ("restore", "Restoration beats logits"),
                ("restore_sham", "Restoration beats its sham"),
                ("root", "Roots beat ordinary logits"),
                ("veto", "Veto beats free roots"),
            ]
        ):
            y = 275 + 38 * i
            if j == 0:
                g.text(L, y + 6, title, 10.5, S)
            for h, dy, col in [(65, -5, K), (200, 6, RED)]:
                n = selected[t, h, c]
                g.box(x, y + dy, 102, 7, PALE)
                if n:
                    g.box(x, y + dy, n * 102 / 640, 7, col)
                g.text(x + 133, y + dy + 7, n, 9.3, M, col, "right")
    g.para(
        L,
        476,
        "Counts refer to prediction gain. For a reversal, rescaling has to lose with free movement and win with shared movement on each walk. All bars run from 0 to 640.",
        size=10.4,
        font=S,
        leading=14,
        col=GREY,
    )
    g.line(L, 512, R, 512, K)
    g.heading(540, "Does crossing veto help on all three scores?")
    g.para(
        L,
        563,
        "Among individual paired runs where veto improves both mass and first-walk prediction at update 200, what happens to top-choice accuracy?",
        size=12.2,
        leading=16,
    )
    header(
        g,
        612,
        [
            (L, "Track"),
            (257, "Qualifying"),
            (355, "Better"),
            (445, "Tied"),
            (R, "Worse"),
        ],
    )
    for j, t in enumerate(TRACKS):
        y = 643 + j * 24
        subset = {
            r["accuracy"]: int(r["count"])
            for r in read("stress/veto.csv")
            if (r["track"], r["walk"], r["scope"], r["mass"], r["prediction"])
            == (t, "bits", "pair", "gain", "gain")
        }
        g.text(L, y, LABELS[j], 10.5, B)
        g.text(257, y, f"{sum(subset.values())} / 60", 10.6, M, K, "right")
        for k, x in zip(("gain", "tie", "loss"), (355, 445, R)):
            g.text(x, y, subset.get(k, 0), 10.6, M, RED if k == "loss" else K, "right")
    g.line(L, 683, R, 683, K)
    g.para(
        L,
        708,
        "Only one layout mean per track improves on all three measures. The panels above deliberately reuse the same runs. They reveal which conclusions depend on the selection of examples. They provide no additional independent observations.",
        size=12.1,
    )
    g.bottom(
        "All subsets and witness cases    /    data/stress    /    Equal weights within each panel",
        "T   /   06",
    )
    g.done()


PAGES = (abstract, layouts, uncertainty, restore, tests, maps, selection, method)
