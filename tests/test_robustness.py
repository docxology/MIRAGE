"""Independent checks on the finite-panel audit, including crossed dependencies."""

from __future__ import annotations

import csv
import hashlib
import json
import runpy
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
S = runpy.run_path(str(ROOT / "scripts/robustness.py"))
DATA = ROOT / "data/robustness"


def read(name):
    with (DATA / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def test_bootstrap_matches_all_ordered_draws():
    # 3^3 * 3^3 draws with replacement, explicitly expanded.
    x = np.array([[-4, 1, 6], [0, 11, 2], [3, 8, 1]], float)
    labels = list(product(range(3), repeat=3))
    means = [x[np.ix_(a, b)].mean() for a, b in product(labels, repeat=2)]
    np.testing.assert_allclose(
        S["crossed"](x), np.quantile(means, [0.025, 0.975], method="inverted_cdf")
    )
    draws, weights = S["resample_counts"](5)
    assert draws.shape == (126, 5) and sum(weights) == 3125
    assert sum(weights) ** 2 == 9765625
    # A world copied across five seeds cannot tighten the interval.
    stand = np.arange(5.0).reshape(1, 5)
    np.testing.assert_allclose(
        S["crossed"](np.repeat(stand, 5, axis=0)), S["crossed"](stand)
    )


def test_sign_reference_including_ties():
    assert S["sign_flip"](np.ones(5)) == 0.0625
    assert S["sign_flip"](np.array([1, 2, 3, 4, 0])) == 0.125
    assert S["sign_flip"](np.array([1, -1, 1, -1, 0])) == 1.0
    assert S["sign_flip"](np.zeros(5)) == 1.0
    np.testing.assert_allclose(
        S["holm"]([0.055, 0.02, 0.01, 1, 0.02]), [0.11, 0.08, 0.05, 1.0, 0.08]
    )
    single = S["panel_stats"](np.zeros((1, 5)))
    assert single["layout_flip"] is None and single["drop_both_high"] is None
    assert single["ties"] == 5 and single["wins"] == 0 and single["losses"] == 0


def test_unbalanced_or_modified_inputs_fail_closed(tmp_path):
    for x in [np.zeros((4, 5)), np.zeros((5, 4)), np.full((5, 5), np.nan)]:
        with pytest.raises(ValueError, match="incomplete panel"):
            S["panel_stats"](x)
    panel = [{"layout": "A", "arm": "x", "seed": s} for s in range(5)]
    for data in (panel[:-1], panel[:-1] + panel[:1]):
        with pytest.raises(ValueError, match="grid"):
            S["index"](data, ["A"], ["x"])
    fake = tmp_path / "endpoints.csv"
    fake.write_text("seed,arm\n4,new\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        S["pinned"](fake, "0" * 64)
    for field, bad in (("denominator", "239"), ("fresh", "241"), ("fresh", "nan")):
        with pytest.raises(ValueError):
            S["score"]({"fresh": "200", field: bad}, "fixed")


def test_all_source_bound_outputs_are_reproducible(tmp_path):
    saved = S["compute"]()
    S["save"](tmp_path, saved)
    manifest = json.loads((DATA / "manifest.json").read_text())
    assert manifest["inputs"] == S["PINS"]
    for name, info in manifest["outputs"].items():
        path = DATA / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"]
        assert len(saved[path.stem]) == info["rows"]
        # Last-place printing can differ across numeric platforms.
        with (tmp_path / name).open() as f:
            for r, s in zip(csv.DictReader(f), read(path.stem), strict=True):
                assert r.keys() == s.keys()
                for k, v in s.items():
                    if v != r[k]:
                        assert float(r[k]) == pytest.approx(
                            float(v), rel=1e-10, abs=1e-10
                        )
    assert sum(r["layout_flip"] is not None for r in saved["summary"]) == 170
    assert len(saved["summary"]) == 342
    assert all(
        r["holm_seed"] == 1 and r["holm_layout"] in (1, None) for r in saved["summary"]
    )


def test_contrasts_reconcile_with_independent_readout():
    source = ROOT / "manuscript/evidence/isolate/summary/endpoints.csv"
    with source.open() as f:
        rows = {(r["layout"], int(r["seed"]), r["arm"]): r for r in csv.DictReader(f)}
    gains = defaultdict(dict)
    for r in read("pairs"):
        gains[r["study"], r["layout"], int(r["seed"]), r["metric"]][r["contrast"]] = (
            float(r["gain"])
        )
    for (study, layout, seed, metric), effects in gains.items():
        if study == "replay":
            for suffix in ("", "_raw"):
                assert sum(
                    effects[k + suffix] for k in ("base", "gradient", "history")
                ) == pytest.approx(effects["live"], abs=1e-8)
            assert effects["first_moment"] + effects["second_moment"] == pytest.approx(
                effects["history_last"], abs=1e-8
            )
            a, b = rows[layout, seed, "RRR"], rows[layout, seed, "DDD"]
            key, mult = {
                "active": ("accuracy", 100),
                "fixed": ("fresh", 100 / 240),
                "mass": ("fresh_mass", 100),
                "probe": ("independent", -1000),
                "test": ("test", -1000),
            }[metric]
            assert effects["live"] == pytest.approx(
                mult * (float(a[key]) - float(b[key])), abs=1e-8
            )
        elif study == "policy":
            assert effects["direction"] + effects["allocation"] == pytest.approx(
                effects["joint_policy"], abs=1e-8
            )
            assert effects["direction_at_R"] - effects[
                "direction_at_L"
            ] == pytest.approx(effects["interaction"], abs=1e-8)
    aborted = [x for x in read("exceptions") if x["complete"] == "0"]
    assert len(aborted) == 5 and {x["arm"] for x in aborted} == {"logit_matched"}


def test_distribution_and_adversarial_checks():
    readout = {(r["study"], r["contrast"], r["metric"]): r for r in read("summary")}
    gap = readout["replay", "live", "active"]
    assert float(gap["mean"]) == pytest.approx(14.3656615608)
    assert (gap["wins"], gap["ties"], gap["losses"]) == ("25", "0", "0")
    g = readout["roots", "gauge", "active"]
    assert g["ties"] == "5" and g["n_layouts"] == "1"
    panel = np.array(
        [
            [
                float(x["gain"])
                for x in read("pairs")
                if x["study"] == "replay"
                and x["contrast"] == "live"
                and x["metric"] == "active"
                and x["layout"] == w
            ]
            for w in S["LAYOUTS"]
        ]
    )
    samples = [
        np.delete(np.delete(panel, i, 0), j, 1).mean()
        for i, j in product(range(5), repeat=2)
    ]
    assert float(gap["drop_both_low"]) == pytest.approx(min(samples))
    assert float(gap["drop_both_high"]) == pytest.approx(max(samples))
    subs = {(r["study"], r["contrast"], r["metric"]): r for r in read("subsets")}
    for key, count in [
        (("replay", "live", "active"), 100),
        (("policy", "direction", "active"), 100),
        (("policy", "row_tv", "active"), 26),
        (("policy", "row_tv", "mass"), 0),
    ]:
        assert sum(int(subs[key][k]) for k in ("wins", "ties", "losses")) == 100
        assert int(subs[key]["wins"]) == count
    assert len(S["LAYOUTS"]) == 5


def test_published_table_cells_match_exports():
    """Check every number in both manuscript tables, including displayed signs."""
    rows = [
        [v.strip() for v in line.strip("|").split("|")]
        for line in (ROOT / "docs/robustness.md").read_text().splitlines()
        if line.startswith("| ")
        and not line.startswith(("| ---", "| Active recovery contrast", "| Outcome"))
    ]
    assert len(rows) == 11

    def get(name):
        return {(x["study"], x["contrast"], x["metric"]): x for x in read(name)}

    data = get("summary")
    subs = get("subsets")

    def num(x):
        return f"{float(x):+.2f}".replace("-", "−")

    for row, metric in zip(rows[:4], ["active", "fixed", "mass", "probe"], strict=True):
        x = data["replay", "live", metric]
        assert row[1:] == [
            num(x["mean"]),
            f"{x['wins']}/{x['n_pairs']}",
            f"{num(x['lo'])} to {num(x['hi'])}",
            f"{num(x['drop_both_low'])} to {num(x['drop_both_high'])}",
        ]
    for row, c in zip(
        rows[4:],
        [
            "live",
            "joint_vs_live",
            "live_lag",
            "donor_lag",
            "direction",
            "allocation",
            "row_tv",
        ],
        strict=True,
    ):
        key = ("policy" if c in S["POLICY"] else "replay", c, "active")
        entry = subs[key]
        assert row[1:] == [
            num(data[key]["mean"]),
            num(entry["lowest"]),
            num(entry["highest"]),
            f"{entry['wins']}/{entry['subsets']}",
        ]
