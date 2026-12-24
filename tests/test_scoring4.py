"""Independent checks for the RC4 supplementary metrics and learner controls."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from mirage import models, scoring
from mirage.environments import World, generate


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    so = tmp_path_factory.mktemp("scorer") / "filter.so"
    subprocess.run(
        [
            os.environ.get("CXX", "clang++"),
            "-O3",
            "-std=c++17",
            "-ffp-contract=off",
            "-shared",
            "-fPIC",
            Path(scoring.__file__).parent / "native/scoring.cpp",
            "-o",
            so,
        ],
        check=True,
    )
    return scoring.Filter(so)


@pytest.fixture(scope="module")
def cycle():
    succ = np.array([[1] * 3, [0] * 3])
    world = World("aliases", "test", "development", succ, np.arange(2))
    data = dict(
        cal=world.walk(10000, 91001),
        weights=world.walk(10000, 91002),
        probe=world.walk(8193, 3),
        test=world.walk(4000, 999),
        train=world.walk(2000, 5),
        starts=np.random.default_rng(20).integers(0, 1900, (3, 64)),
    )
    return world, data


def _matrix(switch):
    p = np.array([[1 - switch, switch], [switch, 1 - switch]])
    return np.tile(p.repeat(32, 0).repeat(32, 1) / 32, (3, 1, 1))


def test_identity_on_impossible_edges_preserves_other_metrics(cycle, lib):
    w, data = cycle
    table = np.broadcast_to(np.eye(64), (3, 64, 64))
    scores = scoring.score(table, w, data, lib)
    penalty = -np.log2(1e-300)
    for key in ("test_bits", "independent", "next_bits", "multistep_bits"):
        assert scores[key] == pytest.approx(penalty, abs=1e-9)
    assert scores["probe_floor_count"] == scores["next_floor_count"] == 8192
    assert scores["pose_complete_cal_floor_count"] == 9999
    assert scores["multistep_floor_count"] == 256
    assert scores["test_floor_count"] == 3800
    assert scores["localization"] == scores["coverage"] == 1
    assert scores["fresh_mass"] == scores["navigation_all_pairs"] == 0
    scoring.validate_supplement(dict(scores, arm="root", symbols=2), 2)
    broken = table.copy()
    broken[0, 0, 0] = np.nan
    with pytest.raises(FloatingPointError, match="simplex"):
        scoring.score(broken, w, data, lib)


def test_known_oracle_bounds_and_metric_denominators(cycle, lib):
    w, data = cycle
    row = dict(scoring.score(_matrix(1.0), w, data, lib, True), symbols=2, arm="root")
    scoring.validate_supplement(row, 2)
    assert row["fixed_pair_ceiling"] == row["fixed_pair_accuracy"] == 1
    assert row["pose_complete_mass"] == row["pose_complete_accuracy"] == 1
    assert row["navigation"] == row["navigation_all_pairs"] == 1
    assert row["active_clone_metric"] == "active_clone_accuracy"
    assert row["fixed_pair_metric"] == "fixed_pair_accuracy"
    assert row["active_clone_denominator"] == 192
    assert row["fixed_pair_denominator"] == 6
    assert len(row["diagnostic"]["edges"]) == 6
    for k, v in [
        ("fixed_pair_metric", "active_clone_accuracy"),
        ("active_clone_denominator", 6),
        ("fixed_pair_denominator", True),
        ("navigation_distance_hits", [0, 3]),
        ("navigation_pairs", 4),
        ("pose_complete_upper_pairs", 5),
        ("map_unit", "percent"),
        ("next_floor_count", 1),
        ("unseen_targets", 1),
        ("score_schema", "other"),
        ("active_clone_hits", -1),
        ("pose_complete_mass", 1.01),
    ]:
        with pytest.raises(ValueError, match="scoring supplement"):
            scoring.validate_supplement({**row, k: v}, 2)
    truncated = (np.zeros(2, int),) * 3
    # The reachable bound drops to one target with half the incoming edges.
    limits = scoring.map_support(w, truncated, data["weights"])
    assert limits["fixed_pair_ceiling"] == 0.5
    assert limits["additional_excluded_target_pairs"] == 3
    limits = scoring.map_support(w, truncated, truncated)
    assert limits["fixed_pair_ceiling"] == 0
    assert limits["excluded_source_pairs"] == 3


def test_legacy_maze_support_and_restart_equivalence(lib):
    world = next(w for w in generate() if w.name == "maze-160-10-0")
    legacy = [world.walk(10000, seed) for seed in (91001, 91002)]
    cap = scoring.map_support(world, *legacy)
    assert cap["unseen_sources"] == 41 and cap["unseen_targets"] == 56
    assert cap["fixed_pair_upper_pairs"] == 312 and cap["fixed_pair_ceiling"] == 0.65
    assert cap["additional_excluded_k32_pairs"] == 0
    # Check all three floor policies on the same positive conditional table.
    t = np.random.default_rng(6).random((3, 320, 320))
    t /= t.sum(-1, keepdims=True)
    for seed in (91001, 91002):
        bank = scoring._bank(world, seed)
        uninterrupted = lib.counts(t, bank, 160, restart=100)
        separate = sum(
            lib.counts(t, world.walk(100, seed + 100000 * i), 160)
            for i in range(1, 102)
        )
        np.testing.assert_allclose(uninterrupted, separate, rtol=1e-12, atol=1e-12)
        assert uninterrupted.sum() == pytest.approx(9999)
        assert (uninterrupted.sum(1) > 0).all()
    with pytest.raises(ValueError):
        lib.counts(t, legacy[0], 160, 32, restart=100)


def test_k32_limit_and_missing_label_ledger():
    n = 35
    succ = np.repeat(((np.arange(n) + 1) % n)[:, None], 3, axis=1)
    w = World("ring", "test", "development", succ, np.zeros(n, dtype=int))
    panel = scoring.map_support(w, w.walk(n + 1, 1), w.walk(n + 1, 3))
    assert panel["additional_excluded_k32_pairs"] == 9
    assert panel["pose_complete_ceiling"] == panel["fixed_pair_ceiling"] == 32 / 35
    assert panel["missing_source_ids"] == panel["missing_target_ids"] == []


def test_navigation_distances_invariant_and_ties():
    # If both actions claim to go to 1, action 0 wins and actually stays put.
    succ = np.array([[0, 1, 1], [0, 0, 0]])
    pred = np.array([[1, 1, 1], [0, 0, 0]])
    assert scoring.navigation_panel(pred, succ)["navigation_all_pairs"] == 0.5
    assert (
        scoring.navigation_panel(np.array([[0] * 3, [1] * 3]), succ)[
            "navigation_all_pairs"
        ]
        == 0
    )
    with pytest.raises(ValueError):
        scoring.navigation_panel(pred, pred[:1])
    with pytest.raises(ValueError):
        scoring.navigation_panel(pred, np.array([[0] * 3, [1] * 3]))
    w = next(w for w in generate() if w.name == "rooms-80-5-0")
    n = len(w.obs)
    path = Path(__file__).resolve().parents[1] / "data/development/records.jsonl"
    with path.open() as records:
        r = next(
            row
            for row in map(json.loads, records)
            if row["track"] == "symbolic"
            and row["arm"] == "logit"
            and row["seed"] == 0
            and row["world"] == w.name
        )
    learned = np.empty_like(w.succ)
    for i, j, v, _ in r["diagnostic"]["edges"]:
        learned[i, j] = v
    panel = scoring.navigation_panel(learned, w.succ)
    assert panel["navigation"] == r["navigation"] == 0.6
    assert panel["navigation_hits"] == 2294
    assert sum(panel["navigation_distance_counts"]) == n * (n - 1) == 6320
    p = np.random.default_rng(365).permutation(n)
    permuted = scoring.navigation_panel(
        np.argsort(p)[learned[p]], np.argsort(p)[w.succ[p]]
    )
    assert permuted.pop("navigation") != panel.pop("navigation")
    assert permuted == panel


@pytest.mark.parametrize("kind", ["gru", "transformer"])
def test_masked_pair_support_only_and_restart(kind, cycle, tmp_path):
    w, data = cycle
    path = tmp_path / "masked.pt"
    timings = {}
    full = models.train(
        kind, data["train"], data["starts"], 2, 9, masked=True, timings=timings
    )
    assert timings["checkpoint_seconds"] == 0
    models.train(
        kind, data["train"], data["starts"][:1], 2, 9, masked=True, checkpoint=path
    )
    # A pose sentinel cannot change the trained predictor.
    no_pose = (*data["train"][:2], np.array([-10]))
    resumed = models.train(
        kind,
        no_pose,
        data["starts"],
        2,
        9,
        masked=True,
        checkpoint=path,
        timings=timings,
    )
    assert timings["checkpoint_seconds"] > 0
    for x, y in zip(full.parameters(), resumed.parameters(), strict=True):
        assert torch.equal(x, y)
    with pytest.raises(ValueError, match="checkpoint"):
        models.train(kind, data["train"], data["starts"], 2, 9, checkpoint=path)
    result = models.neural_supplement(kind, data, 2, 2, 9, path)
    assert result["supported_destinations"] == 6
    assert result["masked_status"] == "complete"
    for metric in ("next_bits", "multistep_bits"):
        assert result["support_only_" + metric] == result["masked_" + metric] == 0
    row = dict(result, arm=kind, updates=3, symbols=2, localization=1.0)
    scoring.validate_supplement(row, 2)
    with pytest.raises(ValueError):
        scoring.validate_supplement(dict(row, masked_updates=30), 2)
    # Probe-only outcomes never expand the training mask.
    outlier = dict(data, probe=(np.zeros(8193, int),) * 3)
    alt = models.neural_supplement(kind, outlier, 2, 2, 9, path)
    assert alt["support_sha256"] == result["support_sha256"]
    assert (
        alt["masked_next_floor_count"] == alt["support_only_next_floor_count"] == 8192
    )
    assert alt["masked_next_bits"] == pytest.approx(-np.log2(1e-300))


def test_masked_numerical_failure_isolated(cycle, monkeypatch):
    _, data = cycle

    def fault(*args, **kwargs):
        raise models.NumericalFailure("probe", 2)

    monkeypatch.setattr(models, "train", fault)
    result = models.neural_supplement("gru", data, 2, 2, 0, None)
    assert result["masked_status"] == "numerical_failure"
    assert result["masked_updates"] == 1
    assert "masked_next_bits" not in result
    scoring.validate_supplement(
        dict(result, arm="gru", updates=3, symbols=2, localization=1.0), 2
    )
    with pytest.raises(ValueError, match="support"):
        models.training_support((np.zeros(64, int),) * 3, 2)


def test_metric_export_rejects_mixed_aggregates(cycle, lib, tmp_path):
    import csv
    from mirage import analysis, metric_export

    w, data = cycle
    native = dict(
        scoring.score(_matrix(0.75), w, data, lib),
        symbols=2,
        poses=2,
        arm="logit",
        study="mechanism",
        seed=0,
        world=w.name,
        track="symbolic",
        split=w.split,
        updates=2000,
        status="complete",
    )
    masked = models.neural_supplement("gru", data, 2, 2, 5, None)
    network = dict(
        masked,
        arm="gru",
        study="baselines",
        seed=0,
        world=w.name,
        track="symbolic",
        split=w.split,
        updates=3,
        status="complete",
        poses=2,
        symbols=2,
        localization=0.5,
        next_bits=1.0,
        multistep_bits=1.0,
    )
    rows = [native, dict(native, seed=1), network]
    inv = analysis.summarize(rows, tmp_path)

    def read(file):
        with (tmp_path / file).open() as f:
            return list(csv.DictReader(f))

    ledger = read("campaign_metrics.csv")
    assert inv["metric_exports"]["measurements"] == len(ledger)
    active = [r for r in ledger if r["metric_id"] == "active_clone_accuracy"]
    fixed = [r for r in ledger if r["metric_id"] == "fixed_pair_accuracy"]
    assert metric_export.mean_metric(active) == native["accuracy"]
    assert metric_export.mean_metric(fixed) == native["fresh"] / native["denominator"]
    assert active[0]["denominator"] == "192" and fixed[0]["denominator"] == "6"
    assert {r["variant"] for r in ledger} == {
        "primary",
        "uniform_support",
        "masked_training",
    }
    assert {r["metric_id"] for r in read("metric_dictionary.csv")} == set(
        metric_export.SCHEMA
    )
    distances = read("campaign_navigation.csv")
    assert metric_export.mean_metric(distances) == native["navigation_all_pairs"]
    for bad in (
        [],
        [active[0], fixed[1]],
        [fixed[0], fixed[0]],
        [fixed[0], dict(fixed[1], units="percent")],
        [fixed[0], dict(fixed[1], denominator="8")],
        [dict(active[0], score="nan")],
    ):
        with pytest.raises(ValueError):
            metric_export.mean_metric(bad)
    with pytest.raises(ValueError, match="ambiguous"):
        metric_export.check_schema(
            [dict(accuracy=0.7, status="complete", study="mechanism")]
        )
    with pytest.raises(ValueError, match="mixed"):
        metric_export.check_schema([native, dict(status="complete", study="baselines")])
    with pytest.raises(ValueError, match="unknown"):
        metric_export.check_schema([dict(native, score_schema="unknown")])
    with pytest.raises(ValueError, match="metric"):
        metric_export.check_schema([dict(native, metric_id="fixed_pair_accuracy")])
    with pytest.raises(ValueError, match="invalid"):
        analysis.summarize(
            [dict(native, active_clone_metric="fixed_pair_accuracy")],
            tmp_path / "invalid",
        )
    assert not list((tmp_path / "invalid").iterdir())


def test_legacy_sample_long_export(tmp_path):
    from mirage import metric_export

    source = Path(__file__).resolve().parents[1] / "data/development/records.jsonl"
    rc3 = [json.loads(s) for s in source.read_text().splitlines()]
    result = metric_export.export(rc3, tmp_path)
    assert result["measurements"] > 1000 and result["distance_strata"] == 0
    text = (tmp_path / "campaign_metrics.csv").read_text()
    assert "mirage.legacy.v1,active_clone_accuracy,test999" in text
    assert "mirage.legacy.v1,fixed_pair_accuracy,cal91001_weights91002" in text
    assert "masked_training" not in text


def test_repacked_supplement_and_matrix_checks(tmp_path):
    from runpy import run_path
    from mirage.dataset import digest

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    validate = run_path(str(scripts / "check_supplements.py"))
    readonly = run_path(str(scripts / "transfer_supplements.py"))
    source = tmp_path / "panel.csv"
    source.write_text("score,metric\n0.5,fixed_pair_accuracy\n")
    manifest = dict(files={"panel.csv": dict(rows=1, sha256=digest(source))})
    metadata = tmp_path / "manifest.json"
    metadata.write_text(json.dumps(manifest))
    _manifest = validate["_manifest"]
    valid = _manifest(tmp_path, {}, {}, ["panel.csv"])[0][0]
    assert valid["score"] == "0.5"
    source.write_text("score,metric\n1.5,fixed_pair_accuracy\n")
    with pytest.raises(ValueError, match="changed supplement"):
        _manifest(tmp_path, {}, {}, ["panel.csv"])
    manifest["files"]["panel.csv"]["sha256"] = digest(source)
    metadata.write_text(json.dumps(manifest))
    forged = _manifest(tmp_path, {}, {}, ["panel.csv"])[0][0]
    with pytest.raises(ValueError, match="unexpected score"):
        validate["_matches"](forged, {"score": 0.5})
    w = generate()[0]
    wrong = dict(track="visual", seed=0, arm="logit", sha256="0" * 64)
    with pytest.raises(ValueError, match="matrix digest"):
        readonly["_read"](wrong, w, lambda name: b"replacement")
