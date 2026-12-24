"""Small explanatory figures placed after the corresponding chapter text."""

from math import exp, sqrt
from .graphics import Plate, H, K, RED, GREY, BORDER, B, S, M, read, signed, robust


class Strip(Plate):
    def __init__(self, path, title, caption, height=135):
        super().__init__(path, title)
        self.c.setPageSize((500, height))
        self.c.translate(0, height - H)
        self.line(0, 1, 500, 1, K, 0.8)
        self.box(0, 10, 6, 6, RED)
        self.text(13, 16, title, 10.5, B, K, limit=485)
        self.text(0, height - 5, caption, 9.2, S, GREY, limit=499)


def mini(g, rows, lo, hi):
    def xx(v):
        return 172 + (v - lo) * 258 / (hi - lo)

    for i, (label, x, unit) in enumerate(rows):
        y = 39 + 74 * i / (len(rows) - 1)
        v = float(x)
        assert lo <= v <= hi
        g.text(0, y + 3, label, 9.5, S, limit=169)
        g.line(172, y, 430, y, BORDER, 0.5)
        g.box(min(xx(0), xx(v)), y - 3.4, abs(xx(v) - xx(0)), 6.8, RED if v > 0 else K)
        g.text(500, y + 3, signed(v) + " " + unit, 9.3, M, K, "right")
    g.line(xx(0), 28, xx(0), 119, K, 0.6)


def draw(out):
    def strip(n, *args):
        return Strip(out / (n + ".pdf"), *args)

    def finish(g):
        g.done()
        g.close()

    def contrast(name, title, caption, items, lo, hi, study="replay"):
        g = strip(name, title, caption, 146)
        mini(g, [(label, robust(study, k)["mean"], "pp") for label, k in items], lo, hi)
        finish(g)

    contrast(
        "00_abstract",
        "Can a different assignment rescue replay?",
        "Change in active-clone recovery against direct replay. Each bar averages 25 paired runs.",
        [
            ("Random reassignment", "random"),
            ("Pose assignment", "pose"),
            ("Live calculation", "live"),
            ("Joint reassignment", "joint"),
        ],
        -6,
        17,
    )
    g = strip(
        "01_introduction",
        "The same starting probability need not imply the same step",
        "Illustration with two outcomes. Hold the other coordinate fixed and add 0.1 to the first coordinate.",
        145,
    )
    for i, p in enumerate([0.0001, 0.01, 0.1, 0.5]):
        x = i * 127
        z = p * exp(0.1) / (1 - p + p * exp(0.1))
        a = (2 * sqrt(p) + 0.1) ** 2
        r = a / (a + 4 * (1 - p))
        g.text(x, 41, f"Start  {100 * p:g}%", 10, B, K)
        for j, (label, v, col) in enumerate([("Logit", z, K), ("Root", r, RED)]):
            y = 64 + j * 33
            g.text(x, y, label, 9, S, col)
            g.text(x + 107, y, "+" + f"{(v - p) * 100:.3f} pp", 8.7, M, col, "right")
            g.box(x, y + 5, (v - p) * 100 * 32, 4, col)
    finish(g)
    g = strip(
        "02_methodology",
        "What changes when matching moves from an average to every row?",
        "Active recovery in percentage points. The red line matches the mean. The black line matches individual rows.",
        122,
    )
    by = {
        (r["layout"], r["contrast"]): float(r["mean"])
        for r in read("robustness/layouts.csv")
        if r["study"] == "policy" and r["metric"] == "active"
    }
    for j, layout in enumerate(["original", "shuffled", "partition", "strip", "ring"]):
        x = 104 * j
        g.text(x, 37, layout.title(), 9.6, B)
        for i, k in enumerate(["mean_tv", "row_tv"]):
            val = by[layout, k]
            y = 56 + i * 25
            col = RED if i == 0 else K
            g.text(x, y, signed(val, 1), 9, M, col)
            g.line(x + 48, y - 9, x + 48, y + 4, GREY, 0.5)
            g.line(x + 48, y - 2, x + 48 + 1.65 * val, y - 2, col, 5)
    finish(g)
    contrast(
        "03_results",
        "Switch the movement calculator from donor inputs to recipient inputs",
        "Marginal effects averaged over six input orders. The unrounded values sum to the live recovery advantage.",
        [
            ("Base probabilities", "base"),
            ("Current gradient", "gradient"),
            ("Moment history", "history"),
        ],
        0,
        11.5,
    )
    g = strip(
        "04_protocol",
        "One benchmark, three roles for the layouts",
        "Every square is one layout, with two observation tracks and five training seeds. The shaded set stays held out.",
    )
    for i, (label, count, col) in enumerate(
        [("Historical", 5, K), ("Development", 12, RED), ("Held out", 48, "#8B8B8B")]
    ):
        y = 36 + 29 * i
        g.text(0, y + 4, label, 10.1, B)
        g.text(112, y + 4, count, 10.1, M, col, "right")
        for j in range(count):
            g.box(127 + j * 7.73, y - 4, 5.7, 8, col)
    finish(g)
    g = strip(
        "05_campaign",
        "An endpoint has to pass four checks before it enters a final estimate",
        "A completed schedule can still contain documented numerical failures. Missing outcomes stay visible.",
    )
    for i, (title, desc) in enumerate(
        [
            (
                "Integrity",
                "Match the world, inputs and engine to their frozen digests.",
            ),
            (
                "Support",
                "Verify observation support and preserve unavailable exchanges.",
            ),
            ("Pairing", "Compare the same track, world, training seed and horizon."),
            (
                "Aggregation",
                "Summarize complete seeds inside each world before combining layouts.",
            ),
        ]
    ):
        y = 37 + 22 * i
        g.text(0, y, f"0{i + 1}", 8.8, M, RED)
        g.text(22, y, title, 9.5, B)
        g.text(120, y, desc, 9.5, S, limit=377)
    finish(g)
    g = strip(
        "00_overview",
        "How a replay intervention changes a row",
        "Schematic. The recipient keeps its direction. Only the requested distance comes from the donor.",
    )
    for j, (txt, sub) in enumerate(
        [
            ("Donor", "Measure distance"),
            ("Tape", "Index by row and time"),
            ("Recipient", "Use its own direction"),
            ("Outcome", "Rescore the map"),
        ]
    ):
        x = j * 130
        g.text(x, 84, txt, 10, B)
        g.text(x, 101, sub, 9, S, GREY)
        if j < 3:
            g.line(x + 84, 50, x + 111, 50, GREY, 0.8)
            g.path([(x + 107, 46), (x + 111, 50), (x + 107, 54)], GREY, 0.8)
        for k, a in enumerate(
            ([1, 1, 1], [0.65, 0.88, 0.46], [0.4, 0.64, 0.37], [0.85, 0.55, 0.78])[j]
        ):
            g.box(
                x, 34 + k * 11, 65 * a, 6, RED if j == 1 or (j == 3 and k == 0) else K
            )
    finish(g)
    g = strip(
        "01_feasibility",
        "Each candidate has a limit on how far it can move",
        "Illustrative TV distances. The shared amount is bounded by the shorter feasible proposal.",
    )
    for i, (name, a, col) in enumerate(
        [
            ("First proposal", 0.08, K),
            ("Second proposal", 0.05, RED),
            ("Shared distance", 0.05, RED),
        ]
    ):
        y = 43 + i * 27
        g.text(0, y + 3, name, 10, S)
        g.box(130, y - 4, 3550 * a, 8, col)
        g.text(490, y + 3, f"{a:.2f}", 10, M, col, "right")
    g.line(307.5, 28, 307.5, 113, GREY, 0.8, (3, 2))
    finish(g)
    contrast(
        "02_identity",
        "Identity information alone leaves much of the gap open",
        "Active recovery relative to direct replay. Joint assignment uses the recipient’s current requests.",
        [
            ("Pose labels", "pose"),
            ("Posterior alignment", "posterior"),
            ("Usage ranking", "usage"),
            ("Joint assignment", "joint"),
        ],
        0,
        16,
    )
    contrast(
        "03_history",
        "The estimated effect of memory depends on what else changes",
        "Historical active recovery. First and last denote when the recipient history replaces donor history.",
        [
            ("History switched first", "history_first"),
            ("History switched last", "history_last"),
            ("First moment", "first_moment"),
            ("Second moment", "second_moment"),
        ],
        -2,
        2,
    )
    g = strip(
        "04_prospective",
        "Why the direction and distance can change together",
        "Scale factor for an entry with probability p in a row of length m. Values are clipped to [0.25, 4].",
        148,
    )
    coords = []
    for i in range(301):
        x = -2 + i / 75
        v = (10**x) ** (-0.5)
        coords.append((35 + i * 1.43, 104 - 18 * min(max(v, 0.25), 4)))
    for i in range(5):
        x = 35 + 107.25 * i
        g.line(x, 31, x, 107, BORDER, 0.5)
        g.text(x, 119, f"mp = {10 ** (i - 2):g}", 8.6, M, GREY, "center")
    for v in [1, 4]:
        g.line(31, 104 - 18 * v, 470, 104 - 18 * v, BORDER, 0.6)
        g.text(22, 107 - 18 * v, f"{v}x", 8.9, M, K, "right")
    g.path(coords, RED, 1.85)
    finish(g)
    g = strip(
        "05_exchange",
        "A feasible pair must pass both distance checks",
        "Illustration. Each requested distance must fit inside the other row’s capacity. An empty test has no score.",
    )
    for j, (txt, cap) in enumerate([("Feasible", 0.09), ("Unavailable", 0.05)]):
        x = 260 * j
        g.text(x, 40, txt, 11, B)
        for i, (name, val) in enumerate([("Request", 0.07), ("Capacity", cap)]):
            y = 65 + 24 * i
            g.text(x, y + 3, name, 9.4, S)
            g.box(x + 58, y - 4, 1350 * val, 8, RED if i == 0 else K)
            g.text(x + 218, y + 3, f"{val:.2f}", 9.3, M, K, "right")
    finish(g)
