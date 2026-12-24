"""Cross-check the known-map observer independently of the rank-compression code."""

import csv
import math
import runpy
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
import pytest

from mirage.environments import World

ROOT = Path(__file__).resolve().parents[1]
STUDY = runpy.run_path(str(ROOT / "scripts/observability.py"))
infer = STUDY["infer"]


def rows(name):
    with (ROOT / "data/observability" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def truth(w, windows, h):
    n = len(w.obs)
    N = n * len(windows)
    counts = defaultdict(Counter)
    blind = defaultdict(Counter)
    for i, window in enumerate(windows):
        for start in range(n):
            current = start
            history = [w.obs[current]]
            for a in window[:h]:
                current = w.succ[current, a]
                history.append(w.obs[current])
            counts[(i, tuple(history))][current] += 1
            blind[i][current] += 1

    def bayes(groups):
        return sum(max(v.values()) for v in groups.values()) / N

    def entropy(groups):
        return (
            -sum(
                m * math.log2(m / sum(v.values()))
                for v in groups.values()
                for m in v.values()
            )
            / N
        )

    return dict(
        horizon=h,
        accuracy=bayes(counts),
        entropy_bits=entropy(counts),
        unique_mass=sum(sum(v.values()) for v in counts.values() if len(v) == 1) / N,
        start_accuracy=len(counts) / N,
        start_entropy_bits=sum(
            sum(v.values()) * math.log2(sum(v.values())) for v in counts.values()
        )
        / N,
        blind_accuracy=bayes(blind),
        blind_entropy_bits=entropy(blind),
    )


def test_collisions_retain_posterior_mass():
    w = World(
        "toy",
        "toy",
        "development",
        np.array([[0, 1, 2], [0, 2, 0], [2, 0, 1]]),
        np.zeros(3, dtype=int),
    )
    windows = np.array([[0], [1]])
    r = infer(w, windows, (0, 1))[1]
    assert r == pytest.approx(truth(w, windows, 1))
    assert r["accuracy"] == pytest.approx(0.5)
    assert r["start_accuracy"] == pytest.approx(1 / 3)
    assert r["unique_mass"] == 0
    assert r["blind_accuracy"] == r["accuracy"]


def test_action_only_observer_can_locate():
    w = World(
        "toy",
        "toy",
        "development",
        np.array([[0, 1, 2], [0, 2, 0], [0, 0, 1]]),
        np.zeros(3, dtype=int),
    )
    r = infer(w, np.array([[0]]), (0, 1))[1]
    assert r["accuracy"] == r["blind_accuracy"] == r["unique_mass"] == 1
    assert r["start_entropy_bits"] == pytest.approx(math.log2(3))
    assert r["entropy_bits"] == 0


def test_long_aliased_histories_match_exact_tuples():
    rng = np.random.default_rng(77)
    actions = rng.integers(0, 3, (9, 65))
    i = np.arange(37)
    w = World(
        "toy",
        "toy",
        "development",
        np.column_stack(
            ((i + 1) % len(i), rng.integers(0, 37, len(i)), (i - 1) % len(i))
        ),
        i % 10,
    )
    for r in infer(w, actions, (0, 1, 16, 32, 65)):
        assert r == pytest.approx(truth(w, actions, r["horizon"]), abs=2e-12)
    for bad in (
        np.ones((1, 32), dtype=float),
        np.array([[3]]),
        np.ones((0, 4), dtype=int),
    ):
        with pytest.raises(ValueError, match="invalid"):
            infer(w, bad, (0, 1))


def test_complete_grid_and_diagnostics():
    seeds = rows("seeds")
    assert len(seeds) == 840
    assert len(rows("structure")) == 24
    assert len(rows("worlds")) == 168
    groups = defaultdict(list)
    signatures = defaultdict(set)
    for r in seeds:
        assert r["world"].endswith("-0")
        groups[r["world"], r["track"], r["seed"]].append(r)
        signatures[r["world"], r["seed"]].add(r["actions_sha256"])
    assert len(groups) == 120 and len(signatures) == 60
    assert all(len(v) == 1 for v in signatures.values())
    for records in groups.values():
        assert tuple(int(r["horizon"]) for r in records) == STUDY["HORIZONS"]
        for k in ("accuracy", "unique_mass", "start_accuracy", "blind_accuracy"):
            assert min(np.diff([float(x[k]) for x in records])) >= -1e-12
        for r in records:
            assert 0 <= float(r["unique_mass"]) <= float(r["accuracy"]) <= 1
            assert float(r["accuracy"]) >= max(
                float(r[k]) for k in ("start_accuracy", "blind_accuracy")
            )
            assert (
                float(r["entropy_bits"])
                <= min(
                    float(r[k]) for k in ("start_entropy_bits", "blind_entropy_bits")
                )
                + 1e-12
            )
    for out in rows("summary"):
        panel = [
            r
            for r in seeds
            if r["horizon"] == out["horizon"]
            and r["track"] == out["track"]
            and out["family"] in ("all", r["family"])
        ]
        assert len(panel) == 5 * int(out["worlds"])
        for k in STUDY["METRICS"]:
            assert float(out[k]) == pytest.approx(
                fmean(float(r[k]) for r in panel), abs=2e-12
            )


def test_transfer_scoring_walk_identity():
    source = ROOT / "data/transfer/observations.csv"
    expected = {
        (r["world"], r["track"], r["seed"], r["probe_sha256"]) for r in rows("seeds")
    }
    with source.open() as f:
        measured = {
            (r["world"], r["track"], r["seed"], r["probe_sha256"])
            for r in csv.DictReader(f)
        }
    assert len(expected) == 120 and expected == measured


def test_controlled_code_histograms():
    base = World(
        "toy",
        "toy",
        "development",
        np.array([[0, 1, 2], [0, 2, 0], [2, 0, 1]]),
        np.array([0, 0, 1]),
    )
    visual = World("toy", "toy", "development", base.succ, np.array([0, 1, 1]))
    for draw in range(10):
        synthetic = STUDY["permuted"](base, visual, 0, draw)
        assert Counter(zip(base.obs, visual.obs, strict=True)) == Counter(
            zip(base.obs, synthetic.obs, strict=True)
        )
        assert np.array_equal(synthetic.succ, base.succ)
    profile, trials = STUDY["placement"](base, visual, 0)
    for r in profile:
        panel = [x["accuracy"] for x in trials if r["horizon"] == x["horizon"]]
        assert len(panel) == 64
        assert r["shuffled_mean"] == pytest.approx(fmean(panel))
        if r["horizon"] == 1:
            assert r["symbolic_accuracy"] == pytest.approx(
                truth(base, np.arange(3)[:, None], 1)["accuracy"]
            )


def test_control_distribution():
    records = rows("shuffles")
    placement = rows("placement")
    assert len(placement) == 24 and len(records) == 1536
    for r in placement:
        draws = [
            x
            for x in records
            if (r["world"], r["horizon"]) == (x["world"], x["horizon"])
        ]
        assert {int(x["draw"]) for x in draws} == set(range(64))
        scores = [float(x["accuracy"]) for x in draws]
        assert float(r["shuffled_mean"]) == pytest.approx(fmean(scores))
        assert float(r["shuffled_low"]) == min(scores)
        assert float(r["shuffled_high"]) == max(scores)
        assert int(r["higher_than_visual"]) == sum(
            v > float(r["visual_accuracy"]) for v in scores
        )


def test_frame_preserving_assignment():
    base = next(w for w in STUDY["generate"]() if w.name == "maze-160-5-0")
    visual = STUDY["Encoder"].load(STUDY["ENCODER"]).encode(base)
    raw, groups = STUDY["frame_groups"](base, visual)
    assert len(set(raw.obs)) < len(base.obs)
    contingency = Counter(zip(base.obs, visual.obs, strict=True))
    for i in range(5):
        synthetic = STUDY["frame_permuted"](visual, groups, 0, i)
        assert Counter(zip(base.obs, synthetic.obs, strict=True)) == contingency
        assert len(set(zip(raw.obs, synthetic.obs, strict=True))) == len(set(raw.obs))
    overview = rows("image_placement")
    records = rows("image_shuffles")
    assert len(overview) == 24 and len(records) == 1536
    for r in overview:
        values = [
            float(x["accuracy"])
            for x in records
            if (r["world"], r["horizon"]) == (x["world"], x["horizon"])
        ]
        assert len(values) == 64
        assert fmean(values) == pytest.approx(float(r["shuffled_mean"]))
        assert (
            max(max(values), float(r["visual_accuracy"]), float(r["symbolic_accuracy"]))
            <= float(r["rgb_accuracy"]) + 1e-12
        )


def test_observer_tables_match_text():
    article = (ROOT / "docs/observability.md").read_text()
    found = [
        line
        for line in article.splitlines()
        if line.startswith("| ") and line[2].isalnum()
    ]
    assert len(found) == 13
    for i, (family, key) in enumerate(
        [("Rooms", "rooms"), ("Mazes", "maze"), ("Graphs", "graph"), ("All", "all")]
    ):
        panel = [
            r
            for r in rows("image_placement")
            if r["horizon"] == "4" and key in ("all", r["family"])
        ]
        values = [
            f"{100 * fmean(float(r[k]) for r in panel):.2f}"
            for k in (
                "symbolic_accuracy",
                "visual_accuracy",
                "shuffled_mean",
                "rgb_accuracy",
            )
        ]
        assert found[i + 1] == "| " + " | ".join([family, *values]) + " |"
    for i, h in enumerate(STUDY["HORIZONS"]):
        s, v = [
            r
            for r in rows("summary")
            if r["family"] == "all" and int(r["horizon"]) == h
        ]
        a, b = [float(r["accuracy"]) for r in (s, v)]
        expected = [
            str(h),
            f"{a * 100:.2f}",
            f"{b * 100:.2f}",
            f"{(b - a) * 100:+.2f}",
            f"{float(s['entropy_bits']):.3f}",
            f"{float(v['entropy_bits']):.3f}",
            f"{100 * float(s['blind_accuracy']):.2f}",
        ]
        assert found[i + 6] == "| " + " | ".join(expected) + " |"
    panel = rows("structure")
    assert all(r["poses"] == r["equivalence_classes"] for r in panel)
    assert all(int(r["merged_codes"]) >= 1 for r in panel if r["track"] == "visual")
    assert [
        (r["world"], r["track"], r["excess_poses_at_k32"])
        for r in panel
        if int(r["excess_poses_at_k32"])
    ] == [("graph-160-10-0", "visual", "6")]
    assert (
        sum(
            int(r["higher_than_visual"])
            for r in rows("image_placement")
            if r["horizon"] == "4"
        )
        == 767
    )
