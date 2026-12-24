"""Properties of MIRAGE's paired and factorial estimates."""

import csv
from math import fsum

import pytest

from mirage import analysis as a


def _fit(arm, value, seed=0, world="example", track="visual", **kw):
    data = dict(
        study=a.CANONICAL[arm],
        arm=arm,
        seed=seed,
        world=world,
        track=track,
        split="development",
        status="complete",
        updates=2000,
        fresh_mass=value,
    )
    return data | kw


def _get(file, arm="post", ref="logit", metric="fresh_mass", track="visual"):
    with file.open() as f:
        return next(
            row
            for row in csv.DictReader(f)
            if (row["arm"], row["reference"], row["metric"], row["track"], row["split"])
            == (arm, ref, metric, track, "development")
        )


def test_all_arms_listed_and_weights_centered():
    assert {x for c in a.EFFECTS for x in c.terms} == set(a.CANONICAL)
    assert len({(c.arm, c.reference) for c in a.EFFECTS}) == len(a.EFFECTS)
    for c in a.EFFECTS + a.ACROSS_EFFECTS:
        assert len(c.terms) == len(c.weights)
        assert fsum(c.weights) == pytest.approx(0)


def test_full_factorial_requires_shared_corners():
    for family in (
        "inputs",
        "repaired_inputs",
        "windows",
        "policy",
        "policy_F",
        "moments",
        "repaired_moments",
    ):
        terms = [e for e in a.EFFECTS if e.reference == family]
        assert len(terms) == 4
        fits = {k: _fit(k, (i / 10) ** 2) for i, k in enumerate(terms[0].terms)}
        effects = {c.arm: a._pair(fits, c)[1]["fresh_mass"] for c in terms}
        assert fsum(
            v for k, v in effects.items() if k not in ("interaction", "gap")
        ) == pytest.approx(effects["gap"])
        if family == "policy":
            assert effects["allocation"] == pytest.approx(0.06)
            assert effects["direction"] == pytest.approx(0.03)
        if family == "windows":
            assert terms[0].terms == (
                "DDD",
                "D500",
                "midonly",
                "D100",
                "R100",
                "midout",
                "R500",
                "RRR",
            )
        # Every switch-order attribution has the same denominator as its gap.
        del fits[terms[0].terms[1]]
        assert all(a._pair(fits, c) == ("missing", {}) for c in terms)


def test_conditional_missingness_and_denominators(tmp_path):
    panel = [
        _fit(arm, v, i, world=w)
        for arm, v in (("post", 0.75), ("logit", 0.25))
        for w in ["a", "b"]
        for i in a.SEEDS
    ]
    panel[0]["status"] = "numerical_failure"
    panel[1]["updates"] = 4
    panel[2].pop("fresh_mass")
    panel.append(_fit("post", 0.1, world="incomplete"))
    summary = a.summarize(panel, tmp_path)
    assert summary["complete_seed_contrasts"] == 1
    row = _get(tmp_path / "world_effects.csv")
    assert [
        int(row[k])
        for k in (
            "pairs_failed",
            "pairs_short",
            "pairs_unscored",
            "pairs_missing",
            "pairs_scored",
            "pairs_incomplete_world",
            "worlds",
        )
    ] == [1, 1, 1, 50, 7, 2, 1]
    assert float(row["effect"]) == pytest.approx(0.5)
    assert row["omit_world_low"] == row["median_nominal95_low"] == ""
    assert float(row["roster_low"]) == pytest.approx((3.5 - 53) / 60)
    assert float(row["roster_high"]) == pytest.approx((3.5 + 53) / 60)
    empty = _get(tmp_path / "world_effects.csv", "RRR", "DDD")
    assert (
        empty["worlds"] == "0"
        and empty["effect"] == ""
        and empty["pairs_missing"] == "60"
    )
    with pytest.raises(ValueError, match="duplicate"):
        a.summarize(panel + [panel[0]], tmp_path)
    with pytest.raises(ValueError, match="denominator"):
        a.summarize([_fit("post", 0.2, poses=160, denominator=240, fresh=5)], tmp_path)


def test_cross_track_identity_and_fixed_pair_accuracy(tmp_path):
    panel = [
        _fit(
            arm,
            value,
            seed,
            track=track,
            fresh=round(480 * value),
            poses=160,
            denominator=480,
            next_bits=0.1,
        )
        for arm, track, value in [
            ("post", "visual", 0.75),
            ("post", "symbolic", 0.25),
            ("logit", "visual", 0.5),
            ("logit", "symbolic", 0.25),
        ]
        for seed in a.SEEDS
    ]
    panel.append(_fit("post", 0.1, world="other", track="symbolic"))
    panel.append(_fit("post", 0.4, world="third", track="visual"))
    a.summarize(panel, tmp_path)
    path = tmp_path / "track_effects.csv"
    result = _get(path, ref="symbolic", track="visual_minus_symbolic")
    assert result["pairs_scored"] == "5" and float(result["effect"]) == 0.5
    assert (
        float(_get(path, metric="pair_rate", track="visual_minus_symbolic")["effect"])
        == 0.25
    )
    assert "bits" not in path.read_text() + (tmp_path / "track_pairs.csv").read_text()
    assert len((tmp_path / "track_by_world.csv").read_text().splitlines()) > 1


def test_nominal_interval_and_sensitivity():
    assert a._median_interval([1] * 5) == (None, None)
    assert a._median_interval([2, 3, 9, 4, 5, 6]) == (2, 9)
    stat = a._estimate({"a": [-0.5] * 5, "b": [0.5] * 5, "c": [0.1]})
    assert stat["effect"] == stat["median"] == 0
    assert stat["positive"] == stat["negative"] == 1
    assert (stat["omit_world_low"], stat["omit_world_high"]) == (-0.5, 0.5)
    assert stat["omit_seed_low"] == stat["omit_seed_high"] == 0


def test_preview_never_exposes_heldout_rows(tmp_path):
    hidden = [
        _fit("post", 0.9, i, world="sealed_world", split="heldout") for i in a.SEEDS
    ]
    assert a.summarize(hidden, tmp_path)["exported"] == 0
    for f in tmp_path.iterdir():
        assert "sealed_world" not in f.read_text() and "heldout" not in f.read_text()
    with pytest.raises(ValueError, match="partial"):
        a.summarize(hidden, tmp_path, final=True)


def test_full_inventory_keys_only():
    # Enumerate the roster with no score data or persisted evidence.
    rows = [
        dict(
            world=w.name,
            split=w.split,
            study=study,
            arm=arm,
            seed=seed,
            track=track,
            status="complete",
            updates=2000,
        )
        for w in a.generate()
        for seed in a.SEEDS
        for track in ("visual", "symbolic")
        for study, arm in a.slots()
    ]
    a._require_full_keys(rows)
    rows[1] = rows[0]
    with pytest.raises(ValueError, match="invalid full panel"):
        a._require_full_keys(rows)
