"""Recompute the supplemental summaries directly from the portable records."""

import csv
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STUDY = runpy.run_path(str(ROOT / "scripts/direction_study.py"))


def read(name):
    with (ROOT / "data/direction" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def check(values, name):
    exported = read(name)
    assert len(values) == len(exported)
    for new, old in zip(values, exported, strict=True):
        assert new.keys() == old.keys()
        for k, v in new.items():
            if v is None:
                assert old[k] == ""
            elif isinstance(v, float):
                assert float(old[k]) == pytest.approx(v, abs=1e-12)
            else:
                assert old[k] == str(v)


def test_direction_pairs():
    trials = read("probes")
    assert len(trials) == 980
    by_seed, averages = STUDY["contrasts"](trials)
    check(by_seed, "by_seed")
    check(averages, "summary")
    check(STUDY["temporal"](trials), "temporal")
    with pytest.raises(ValueError, match="duplicated"):
        STUDY["contrasts"](trials[:-1] + [trials[0]])
    trials[1]["common_tv"] = "1"
    with pytest.raises(ValueError, match="unmatched"):
        STUDY["contrasts"](trials)


def test_stress_controls():
    tables = {k: read(k) for k in ("repeated", "boundary")}
    assert len(tables["boundary"]) == 980
    assert len(tables["repeated"]) == 3360
    check(STUDY["extra_checks"](tables), "control_effects")
    matched = next(
        r for r in tables["repeated"] if r["budget"] == "common" and r["arm"] == "pulse"
    )
    matched["max_row_error"] = "1e-4"
    with pytest.raises(ValueError, match="shared path"):
        STUDY["extra_checks"](tables)
    tables["boundary"].pop()
    with pytest.raises(ValueError, match="boundary grid"):
        STUDY["extra_checks"](tables)


def test_verified_teachers():
    import json

    records = [
        json.loads(line)
        for line in (ROOT / "data/development/records.jsonl").read_text().splitlines()
    ]
    teachers = read("teachers")
    assert len({(row["track"], row["seed"], row["teacher"]) for row in teachers}) == 20
    for r in teachers:
        [ref] = [
            x
            for x in records
            if x["study"] in ("mechanism", "prospective")
            and r["teacher"] == x["arm"]
            and r["track"] == x["track"]
            and int(r["seed"]) == x["seed"]
        ]
        for key in ("sha256", "input_sha256", "probe_sha256"):
            assert ref[key] == r[key]


def test_factorial_completeness():
    tables = {k: read(k) for k in ("factorial", "repeated")}
    assert len(tables["factorial"]) == 1120
    effects = STUDY["decompose"](tables)
    assert len(effects) == 280
    check(effects, "decomposition")
    tables["factorial"][0]["realized_tv"] = "0"
    with pytest.raises(ValueError, match="invalid budget"):
        STUDY["decompose"](tables)


def test_note_numbers():
    """Bind every reported table row to its source and estimand."""
    from statistics import mean

    report = (ROOT / "docs/direction.md").read_text()
    found = [
        [x.strip() for x in line.strip("|").split("|")]
        for line in report.splitlines()
        if line.startswith(("| Symbolic |", "| Visual |"))
    ]
    assert len(found) == 20
    for i, (track, teacher) in enumerate(
        (
            ("symbolic", "logit"),
            ("symbolic", "post"),
            ("visual", "logit"),
            ("visual", "post"),
        )
    ):

        def panel(name):
            return [
                r for r in read(name) if r["teacher"] == teacher and r["track"] == track
            ]

        def compare(idx, values, precision):
            row = found[idx * 4 + i]
            assert row[:2] == [track.title(), {"logit": "L", "post": "P"}[teacher]]
            assert len(row[2:]) == len(values)
            for cell, value in zip(row[2:], values, strict=True):
                assert float(cell.rstrip("%").replace("−", "-")) == pytest.approx(
                    value, abs=0.501 * 10 ** (-1 if "%" in cell else -precision)
                )

        gains = {
            (r["panel"], r["arm"], r["budget"], r["horizon"]): float(r["gain"])
            for r in panel("control_effects")
            if r["reference"] == "logit"
        }

        def distance(budget):
            return sum(
                float(r["path_tv"])
                for r in panel("repeated")
                if r["arm"] == "logit"
                and r["horizon"] == "65"
                and r["budget"] == budget
            )

        compare(
            0,
            [
                gains["repeated", "post", "free", "65"],
                gains["repeated", "post", "common", "65"],
                gains["repeated", "pulse", "common", "65"],
                100 * distance("common") / distance("free"),
            ],
            2,
        )
        compare(
            1,
            [
                mean(float(r[k]) for r in panel("decomposition") if r["horizon"] == "1")
                for k in ("amount", "allocation", "direction", "joint", "free_gain")
            ],
            3,
        )
        vals = {r["arm"]: float(r["loss1_gain"]) for r in panel("summary")}
        compare(
            2,
            [
                vals[a]
                for a in (
                    "root_native",
                    "root_half",
                    "root_match",
                    "root_double",
                    "post",
                )
            ],
            3,
        )
        compare(
            3, [gains["boundary", a, "common", "1"] for a in STUDY["BOUNDARY"][1:]], 2
        )
        times = {r["window"]: r for r in panel("temporal") if r["arm"] == "root_native"}
        compare(
            4,
            [float(times[x]["loss1_gain"]) for x in ("all", "exclude_initial", "late")]
            + [float(times["all"]["loss17_gain"])],
            3,
        )


def test_capacity_sensitivity():
    table = STUDY["capacity_sensitivity"](read("factorial"), read("decomposition"))
    check(table, "capacity_sensitivity")
    now = [r for r in table if r["horizon"] == 1]
    assert [r["states"] for r in now] == [18, 21, 9, 15]
    assert all(r["direction"] > 0 and r["amount"] < 0 for r in now)
    assert all((r["allocation"] > 0) == (r["teacher"] == "logit") for r in now)
