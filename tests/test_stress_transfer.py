"""Test exhaustive balance, paired directions and observed veto patterns."""

from collections import Counter
from itertools import product
from pathlib import Path
from runpy import run_path
from shutil import copyfile
from statistics import fmean

import pytest

ROOT = Path(__file__).resolve().parents[1]
STRESS = run_path(str(ROOT / "scripts/stress_transfer.py"))
TRANSFER = ROOT / "data/transfer"
READ = STRESS["read"]


def test_design_exhaustive_and_balanced():
    panels = dict(STRESS["design"]())
    assert len(panels) == 640
    assert len(set(panels.values())) == 640
    counts = Counter()
    for points in panels.values():
        worlds, seeds = map(set, zip(*points))
        assert len(worlds) == len(seeds) == 3
        assert {w.split("-")[0] for w in worlds} == {"rooms", "maze", "graph"}
        assert set(points) == set(product(worlds, seeds))
        counts.update(points)
    assert len(counts) == 60 and set(counts.values()) == {96}


def test_changed_gains_rejected(tmp_path):
    copyfile(TRANSFER / "observations.csv", tmp_path / "observations.csv")
    rows = (TRANSFER / "seeds.csv").read_text().splitlines()
    rows[1] = rows[1].rsplit(",", 1)[0] + ",0"
    (tmp_path / "seeds.csv").write_text("\n".join(rows) + "\n")
    with pytest.raises(ValueError, match="gain mismatch"):
        STRESS["load"](tmp_path)


def test_release_regenerates(tmp_path):
    STRESS["export"](tmp_path)
    for name in ("panels", "reversals", "walks", "veto"):
        filename = name + ".csv"
        assert (tmp_path / filename).read_bytes() == (
            ROOT / "data/stress" / filename
        ).read_bytes()


def test_witnesses_and_reversals():
    design = dict(STRESS["design"]())
    grid = STRESS["load"](TRANSFER)
    rows = READ(ROOT / "data/stress/panels.csv")
    assert len(rows) == 96
    for row in rows:
        assert sum(int(row[k]) for k in ("wins", "ties", "losses")) == 640
        cases = grid[row["track"], int(row["horizon"]), row["metric"]]
        for extreme in ("low", "high"):
            points = design[row[extreme + "_panel"]]
            assert float(row[extreme]) == fmean(
                cases[p][row["contrast"]] for p in points
            )
    rev = READ(ROOT / "data/stress/reversals.csv")
    assert all(int(r["both_shifts_negative"]) == 640 for r in rev)
    assert [int(r["loss_to_gain"]) for r in rev if r["horizon"] == "200"] == [
        466,
        475,
        640,
        640,
        640,
        637,
        640,
        640,
    ]
    walks = READ(ROOT / "data/stress/walks.csv")
    assert [int(r["both"]) for r in walks if r["event"] == "loss_to_gain"] == [
        640,
        466,
        640,
        637,
    ]


def test_veto_against_raw_outputs():
    table = READ(ROOT / "data/stress/veto.csv")
    obs = {
        (r["track"], r["world"], int(r["seed"]), r["arm"]): r
        for r in READ(TRANSFER / "observations.csv")
        if r["horizon"] == "200" and r["arm"] in ("root", "veto")
    }
    for t, walk, scope in product(
        STRESS["TRACKS"], STRESS["WALKS"], ("pair", "layout")
    ):
        counts = Counter()
        for w in STRESS["WORLDS"]:
            for seeds in [(i,) for i in range(5)] if scope == "pair" else [range(5)]:
                pattern = []
                for field, scale in (
                    ("fresh_mass", 100),
                    ("accuracy", 100),
                    (walk, -1000),
                ):
                    root, veto = (
                        fmean(float(obs[t, w, s, arm][field]) for s in seeds)
                        for arm in ("root", "veto")
                    )
                    delta = scale * (veto - root)
                    pattern.append(
                        "tie"
                        if abs(delta) <= 1e-10
                        else "gain"
                        if delta > 0
                        else "loss"
                    )
                counts[tuple(pattern)] += 1
        observed = {
            (row["mass"], row["accuracy"], row["prediction"]): int(row["count"])
            for row in table
            if (row["track"], row["walk"], row["scope"]) == (t, walk, scope)
        }
        assert counts == observed
        assert counts["gain", "gain", "gain"] == (
            1 if scope == "layout" else 5 if t == "symbolic" else 4
        )
