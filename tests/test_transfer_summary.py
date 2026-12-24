"""Audit paired signs, coupling, denominator checks and deterministic exports."""

import csv
import runpy
from itertools import product
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
M = runpy.run_path(str(ROOT / "scripts/summarize_transfer.py"))


@pytest.fixture(scope="module")
def panel():
    """Tiny scalar examples in every cell of the real design, no model fitting."""
    rows = []
    for i, w in enumerate(M["WORLDS"]):
        for t, s, h, a in product(M["TRACKS"], M["SEEDS"], M["HORIZONS"], M["ARMS"]):
            # Free gains -(1..12) mbit averaged over seeds, shared gain 2.
            gain = {
                "post": -(i + 1) + (s - 2) / 10,
                "shared_post": 2,
                "restore": 4,
                "restore_shuffle": 5,
            }.get(a, 0)
            shared = a.startswith("shared_")
            cap = h / 500 if a == "restore" else 0.0
            rows.append(
                dict(
                    world=w,
                    family=w.split("-")[0],
                    track=t,
                    seed=s,
                    horizon=h,
                    arm=a,
                    input_sha256=f"{s + 1:064x}",
                    probe_sha256=f"{s + 11:064x}",
                    replicate_sha256=f"{s + 21:064x}",
                    rows=int(w.split("-")[2]) * 96,
                    bits=1 - gain / 1000,
                    replicate_bits=1 + gain / 1000 if i == 0 else 1 - gain / 1000,
                    fresh_mass=(0.6 if a == "post" else 0.5) if h == 200 else "",
                    accuracy=0.5 if h == 200 else "",
                    coverage=1 if h == 200 else "",
                    sha256="e" * 64 if h == 200 else "",
                    requested_tv=h / 100,
                    path_tv=(h / 200 if shared else h / 100) - cap,
                    limited=2 * h if a == "restore" else 0,
                    extended=0,
                    cap_loss=cap,
                    crossings=h if a == "root" else 0,
                    row_error=0,
                )
            )
    return rows


def pick(rows, **terms):
    [one] = [r for r in rows if all(r[k] == v for k, v in terms.items())]
    return one


def test_units_sensitivity_and_aggregation(panel):
    out = M["analyze"](M["validate"](panel))
    assert len(out["summary"]) == 132
    assert sum(r["test_family"] == "primary" for r in out["summary"]) == 2
    keys = dict(track="symbolic", horizon=65, metric="bits")

    def get(c):
        return pick(out["summary"], contrast=c, **keys)

    assert get("free")["mean"] == pytest.approx(-6.5)
    assert get("shared")["mean"] == pytest.approx(2.0)
    interaction = get("interaction")
    assert interaction["mean"] == pytest.approx(8.5)
    assert interaction["wins"] == 12 and interaction["ties"] == 0
    assert interaction["drop_low"] == pytest.approx(8.0)
    assert interaction["drop_high"] == pytest.approx(9.0)
    assert interaction["exclude_origin"] == pytest.approx(9.0)
    assert interaction["drop_seed_low"] == pytest.approx(8.45)
    assert interaction["drop_seed_high"] == pytest.approx(8.55)
    assert interaction["drop_crossed_low"] == pytest.approx(7.95)
    assert interaction["drop_crossed_high"] == pytest.approx(9.05)
    assert interaction["drop_family_low"] == pytest.approx(6.5)
    assert interaction["drop_family_high"] == pytest.approx(10.5)
    assert interaction["sign_p"] == pytest.approx(2 / 4096)
    assert interaction["holm"] == pytest.approx(4 / 4096)
    assert get("restore_sham")["mean"] == pytest.approx(-1.0)
    assert get("veto")["ties"] == 12 and get("veto")["sign_p"] == 1
    assert get("free")["holm"] == pytest.approx(130 * 2 / 4096)
    mass = pick(
        out["summary"],
        track="visual",
        horizon=200,
        metric="fresh_mass",
        contrast="free",
    )
    assert mass["unit"] == "pp" and mass["mean"] == pytest.approx(10.0)
    assert (
        pick(out["worlds"], **keys, world=M["ORIGIN"], contrast="interaction")[
            "positive_seeds"
        ]
        == 5
    )
    assert (
        pick(out["reversals"], **keys, world=M["ORIGIN"])["pattern"] == "loss_to_gain"
    )
    assert (
        pick(out["agreement"], track="visual", comparison="walk_65", contrast="free")[
            "opposite"
        ]
        == 1
    )
    movement = pick(
        out["budgets"], track="visual", arm="restore", world="all", horizon=200
    )
    assert movement["cap_shortfall_pct"] == pytest.approx(20)
    assert movement["ratio_vs_free_logit"] == pytest.approx(0.8)


@pytest.mark.parametrize(
    ("pos", "replaced", "error"),
    [
        (0, {"world": "rooms-80-5-1"}, "outside development"),
        (0, {"probe_sha256": f"{21:064x}"}, "identical probe"),
        (1, {"replicate_sha256": "c" * 64}, "inconsistent input"),
        (0, {"fresh_mass": 0.4}, "early endpoint"),
        (0, {"bits": "nan"}, "invalid bits"),
        (1, {"replicate_bits": "inf"}, "invalid replicate_bits"),
        (4, {"crossings": 1}, "accepted crossings"),
        (5, {"cap_loss": 0}, "budget mismatch"),
        (5, {"limited": 0}, "cap loss incompatible"),
        (20, {"probe_sha256": f"{11:064x}"}, "reused probe"),
        (7, {"path_tv": 0.5}, "shared movement"),
        (8, {"row_error": 1e-10}, "invalid movement"),
        (10, {"accuracy": 0.501}, "wrong fixed-pair"),
        (11, {"coverage": 0.3}, "coverage"),
        (0, {"rows": 960}, "row count"),
        (13, {"crossings": 1}, "nonmonotone"),
    ],
)
def test_corruption_rejected(panel, pos, replaced, error):
    changed = panel.copy()
    changed[pos] = {**panel[pos], **replaced}
    with pytest.raises(ValueError, match=error):
        M["validate"](changed)


def test_no_missing_or_repeated_pairs(panel):
    with pytest.raises(ValueError, match="duplicate"):
        M["validate"](panel[:-1] + panel[:1])
    with pytest.raises(ValueError, match="incomplete panel"):
        M["validate"](panel[:-1])


def test_reversal_when_both_learners_lose(panel):
    # The shared baseline is 10 mbit worse and shared scaling is 3 mbit
    # worse. Their ranking still flips from -1 to +6 relative to baseline.
    changed = []
    for r in panel:
        if r["arm"] == "shared_logit":
            r = {**r, "bits": 1.010}
        elif r["arm"] == "shared_post":
            r = {**r, "bits": 1.004}
        changed.append(r)
    result = M["analyze"](M["validate"](changed))
    row = pick(
        result["reversals"],
        world=M["ORIGIN"],
        metric="bits",
        track="symbolic",
        horizon=65,
    )
    assert row["pattern"] == "loss_to_gain"
    assert row["baseline_shift"] == pytest.approx(-10)
    assert row["scaled_shift"] == pytest.approx(-3)
    assert row["shared_vs_free_logit"] == pytest.approx(-4)


def test_sign_sensitivity():
    assert M["sign_p"](4, 1) == pytest.approx(0.375)
    assert M["sign_p"](3, 3) == 1
    assert M["sign_p"](0, 0) == 1
    assert M["signs"]([-1, 1e-12, 2]) == (1, 1, 1)
    rows = [{"sign_p": p} for p in (0.03, 0.02, 0.9, 0.031)]
    M["holm"](rows)
    assert [r["holm"] for r in rows] == pytest.approx([0.09, 0.08, 0.9, 0.09])


def test_export_order_invariance(tmp_path, panel):
    source = tmp_path / "observations.csv"
    for folder, ordered in (("a", panel), ("b", reversed(panel))):
        with source.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(panel[0]))
            writer.writeheader()
            writer.writerows(ordered)
        result = M["export"](source, tmp_path / folder)
        assert result["observations"] == 2400
        assert result["tables"] == dict(
            summary=132,
            worlds=1584,
            families=396,
            seeds=7920,
            budgets=520,
            agreement=88,
            reversals=144,
        )
    for name in result["tables"]:
        assert (tmp_path / "a" / (name + ".csv")).read_bytes() == (
            tmp_path / "b" / (name + ".csv")
        ).read_bytes()


def test_published_transfer(tmp_path):
    """Rebuild every published table and cross-check the primary estimate directly."""
    source = ROOT / "data/transfer"
    observations = source / "observations.csv"
    result = M["export"](observations, tmp_path)
    for name in result["tables"]:
        assert (source / (name + ".csv")).read_bytes() == (
            tmp_path / (name + ".csv")
        ).read_bytes(), name
    with observations.open(newline="") as f:
        rows = list(csv.DictReader(f))
    with (tmp_path / "summary.csv").open(newline="") as f:
        summaries = list(csv.DictReader(f))
    for track in ("symbolic", "visual"):
        totals = {
            a: sum(
                float(x["bits"])
                for x in rows
                if x["track"] == track and x["horizon"] == "65" and x["arm"] == a
            )
            for a in ("shared_logit", "shared_post", "logit", "post")
        }
        direct = (
            1000
            * (
                (totals["shared_logit"] - totals["shared_post"])
                - (totals["logit"] - totals["post"])
            )
            / 60
        )
        primary = pick(summaries, test_family="primary", track=track)
        assert float(primary["mean"]) == pytest.approx(direct, abs=1e-9)
