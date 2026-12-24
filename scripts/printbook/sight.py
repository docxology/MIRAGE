"""Observation-only diagnostics, distinct from learned map recovery."""

from math import cos, sin, pi
from statistics import mean
import numpy as np
from mirage.environments import Encoder, generate, render
from .graphics import K, L, R, RED, WHT, GREY, BORDER, PALE, B, S, M, DATA, read, signed


def training_trace(w):
    """The initial pose is sampled after the full action stream."""
    return w.walk(20000, 0)[2][:40]


def grid(g, w, x, y):
    for i, (row, col) in enumerate(w.cells):
        xx = x + col * 28
        yy = y + row * 28
        g.box(xx, yy, 27.5, 27.5, "#F5F5F5")
        for j, (a, b, c, d) in enumerate(
            ((0, 0, 28, 0), (28, 0, 28, 28), (0, 28, 28, 28), (0, 0, 0, 28))
        ):
            if w.succ[4 * i + j, 0] == 4 * i + j:
                g.line(xx + a, yy + b, xx + c, yy + d, K, 1)
        g.dot(xx + 14, yy + 14, 1.8, "#777777")
    poses = training_trace(w)
    pts = [
        (x + w.cells[p // 4][1] * 28 + 14, y + w.cells[p // 4][0] * 28 + 14)
        for p in poses
    ]
    g.path(pts, RED, 2.25)
    g.dot(*pts[0], 4, WHT, RED, 1.5)
    g.box(pts[-1][0] - 3.6, pts[-1][1] - 3.6, 7.2, 7.2, RED)


def graph(g, w, x, y):
    cycle = [0]
    for _ in range(79):
        cycle.append(int(w.succ[cycle[-1], 0]))
    pts = {
        p: (x + 56 * cos(2 * pi * i / 80), y + 56 * sin(2 * pi * i / 80))
        for i, p in enumerate(cycle)
    }
    for p in cycle:
        g.line(*pts[p], *pts[w.succ[p, 1]], BORDER, 0.42)
    for p in cycle:
        g.dot(*pts[p], 1.4, K)
    pose = training_trace(w)
    g.path([pts[i] for i in pose], RED, 0.94)
    g.dot(*pts[pose[0]], 3.8, WHT, RED)
    xx, yy = pts[pose[-1]]
    g.box(xx - 3, yy - 3, 6, 6, RED)


def landscape(g):
    g.top(
        "Observation audit",
        "Ground truth",
        "What does a learner see?",
        "A repeated observation can describe several places. A sequence of actions can separate some of them. The observation system determines how much the learner can infer.",
    )
    worlds = {w.name: w for w in generate() if w.split == "development"}
    for j, (fam, name) in enumerate(
        [("rooms", "Rooms"), ("maze", "Maze"), ("graph", "Permutation graph")]
    ):
        x = L + j * 177
        w = worlds[fam + "-80-5-0"]
        g.text(x, 190, name, 12, B)
        if j < 2:
            grid(g, w, x, 209)
        else:
            graph(g, w, x + 70, 265)
    g.para(
        L,
        349,
        "Training seed 0, first 39 actions. Circles mark starts and squares mark ends. In grids, a pose includes heading. The graph is arranged along action 0 with action 1 edges in gray. The red trace uses all actions.",
        size=10.3,
        font=S,
        col=GREY,
        leading=14,
    )
    g.line(L, 402, R, 402, K)
    g.heading(432, "Different views can share the same symbol")
    w = worlds["rooms-80-5-0"]
    enc = Encoder.load(DATA / "transfer/encoder.npz")
    codes = enc.encode(w).obs
    choice = max(np.unique(w.obs), key=lambda o: len(set(codes[w.obs == o])))
    frames = render(w)
    group = np.flatnonzero(w.obs == choice)
    basis = [min(i for i in group if codes[i] == a) for a in sorted(set(codes[group]))]
    poses = (basis + [i for i in group if i not in basis])[:6]
    for j, k in enumerate(poses):
        x = L + j * 87
        g.text(x, 464, f"POSE {k:02}", 8.7, M, GREY)
        image = np.round(frames[k] @ np.array([0.299, 0.587, 0.114])).astype(int)
        for row, values in enumerate(image):
            start = 0
            for u in range(1, 33):
                if u == 32 or values[start] != values[u]:
                    g.box(
                        x + start * 2.25,
                        476 + row * 2.25,
                        (u - start) * 2.25 + 0.035,
                        2.285,
                        "#" + f"{values[start]:02x}" * 3,
                    )
                    start = u
        g.text(x, 568, f"Symbol {choice}", 10, S)
        g.text(x, 586, f"Code {codes[k]}", 10, B, RED)
    g.para(
        L,
        616,
        "Selected poses in the same room. Original 32 × 32 color inputs are shown here in grayscale. The shared encoder receives RGB and assigns discrete codes before any learner trains. Code numbers are local to a world.",
        size=10.3,
        font=S,
        col=GREY,
        leading=14,
    )
    g.heading(694, "The visual track changes the information available")
    g.para(
        L,
        719,
        "A code can split an original symbol or merge views with different symbols. The development encoder emits ten labels in rooms and mazes and eight in graphs. Five and ten in layout names refer to the original symbolic alphabet.",
        size=12.4,
        leading=16,
    )
    g.bottom(
        "World generator    /    Training walk and frames    /    No learned scores on this page",
        "V   /   01",
    )
    g.done()


def oracle(g):
    g.top(
        "Observation audit",
        "Known dynamics",
        "How much can actions reveal?",
        "Give an observer the true transition graph, its observation labels and a uniform prior over all starts. How often could it identify the current pose after seeing the observation history?",
    )
    table = {
        (r["track"], r["family"], int(r["horizon"])): r
        for r in read("observability/summary.csv")
    }

    def val(track, h, f="all", metric="accuracy"):
        return 100 * float(table[track, f, h][metric])

    g.heading(194, "Expected accuracy of the best pose guess")
    g.text(
        L,
        214,
        "Equal weight for each development world. Observations include the starting view.",
        10,
        S,
        GREY,
    )
    g.line(L, 241, L + 20, 241, RED, 2)
    g.text(L + 26, 245, "Visual codes", 10, B, RED)
    g.line(L + 140, 241, L + 160, 241, K, 1.5)
    g.text(L + 166, 245, "Symbols", 10, B)
    g.line(L + 263, 241, L + 283, 241, GREY, 1.25, (3, 2))
    g.text(L + 290, 245, "Actions only", 10, B, GREY)
    horizons = [0, 1, 2, 4, 8, 16, 32]

    def X(i):
        return L + 43 + i * 73

    def Y(a):
        return 455 - a * 1.8

    for tick in (0, 25, 50, 75, 100):
        g.line(X(0), Y(tick), X(6), Y(tick), BORDER)
        g.text(L + 30, Y(tick) + 3, str(tick) + "%", 8.9, M, GREY, "right")
    for i, h in enumerate(horizons):
        g.text(X(i), 474, h, 9, M, K, "center")
    for mode, kind, col in (
        ("symbolic", "blind_accuracy", GREY),
        ("symbolic", "accuracy", K),
        ("visual", "accuracy", RED),
    ):
        pts = [(X(i), Y(val(mode, h, metric=kind))) for i, h in enumerate(horizons)]
        g.path(pts, col, 1.7, (3, 2) if col == GREY else ())
        for x, y in pts:
            if col == RED:
                g.box(x - 2.75, y - 2.75, 5.5, 5.5, RED)
            else:
                g.dot(x, y, 2.7, WHT, col, 1.2)
    g.text(
        L,
        500,
        "Number of actions. Horizons are equally spaced for display.",
        10,
        S,
        GREY,
    )
    g.line(L, 518, R, 518, K)
    g.heading(548, "The advantage varies by family")
    for x, col in [
        (L, "FOUR ACTIONS"),
        (290, "SYMBOLS"),
        (405, "VISUAL"),
        (R, "CHANGE"),
    ]:
        g.text(x, 577, col, 8.8, M, GREY, "right" if x > L else "left")
    for j, fam in enumerate(("rooms", "maze", "graph", "all")):
        y = 602 + j * 23
        a = val("symbolic", 4, fam)
        b = val("visual", 4, fam)
        g.line(L, y - 15, R, y - 15)
        g.text(L, y, fam.title() if j < 3 else "All 12 worlds", 10.3, B)
        for x, v in ((290, a), (405, b)):
            g.text(x, y, f"{v:.2f}%", 10, M, K, "right")
        g.text(R, y, signed(b - a) + " pp", 10, M, RED, "right")
    g.para(
        L,
        710,
        "We enumerate all starting poses for each sampled action string and retain multiplicity when paths merge. Actions alone can reveal position through convergence. Each layout uses 1,280 strings across five seeds. This observer already knows the map.",
        size=12.4,
        leading=16,
    )
    g.bottom(
        "Sampled actions    /    Exact uniform start average    /    data/observability/summary.csv",
        "V   /   02",
    )
    g.done()


def placement(g):
    g.top(
        "Observation audit",
        "Counterfactual",
        "Does code placement help?",
        "Keep every symbol-by-code count fixed. Now reassign codes to groups of identical frames, exchanging groups only inside an original symbol and a common group size.",
    )
    rows = [r for r in read("observability/image_placement.csv") if r["horizon"] == "4"]
    assert len(rows) == 12

    def avg(k):
        return 100 * mean(float(r[k]) for r in rows)

    g.heading(193, "After four actions, with the map given")
    for j, (key, label) in enumerate(
        [
            ("symbolic_accuracy", "Original symbols"),
            ("visual_accuracy", "Frozen codes"),
            ("shuffled_mean", "Frame reassignment"),
            ("rgb_accuracy", "Distinct RGB inputs"),
        ]
    ):
        y = 224 + j * 26
        v = avg(key)
        g.text(L, y + 3, label, 10.4, B)
        g.box(192, y - 5, 294, 10, PALE)
        g.box(192, y - 5, v * 2.94, 10, RED if j == 1 else K)
        g.text(R, y + 3, f"{v:.2f}%", 10, M, K, "right")
    g.text(
        L,
        332,
        "Exact average over all 81 action strings, all starting poses and all 12 layouts.",
        10,
        S,
        GREY,
    )
    g.line(L, 351, R, 351, K)
    g.heading(380, "How often did a reassignment score higher?")
    for x, label in (
        (L, "LAYOUT"),
        (248, "FROZEN"),
        (352, "SHUFFLED"),
        (452, "CHANGE"),
        (R, "HIGHER"),
    ):
        g.text(x, 405, label, 8.6, M, GREY, "right" if x > L else "left")
    for j, r in enumerate(rows):
        y = 427 + 19.7 * j
        if j % 4 == 0:
            g.line(L, y - 14, R, y - 14)
        g.text(L, y, r["world"][:-2], 9.8, M)
        for x, k in [(248, "visual_accuracy"), (352, "shuffled_mean")]:
            g.text(x, y, f"{100 * float(r[k]):.2f}%", 9.7, M, K, "right")
        g.text(
            452,
            y,
            signed(float(r["visual_minus_shuffled_pp"])) + " pp",
            9.7,
            M,
            RED,
            "right",
        )
        g.text(R, y, f"{r['higher_than_visual']} / {r['draws']}", 9.7, M, K, "right")
    g.line(L, 659, R, 659, K)
    wins = sum(int(r["higher_than_visual"]) for r in rows)
    g.para(
        L,
        684,
        f"{wins} of 768 assignments beat the actual codes. Change equals frozen minus shuffled. Identical images always share a label. The synthetic rule still relies on a world-specific lookup, so it is a diagnostic of information placement and cannot establish the performance of a new visual encoder.",
        size=12.5,
        leading=16,
    )
    g.bottom(
        "Exhaustive action histories    /    64 frame-group permutations per layout",
        "V   /   03",
    )
    g.done()
