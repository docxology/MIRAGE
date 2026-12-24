"""Use the actual observed six-row prefix and the completed development probe."""

import csv
import gzip
import json
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from mirage import cli, diagnostics as diag, support, validation

BASE = Path(__file__).resolve().parents[1] / "data"
CASE = BASE / "recovery"


def _write(path, rows):
    with gzip.open(path, "wt", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def test_corrected_prefix_and_recovery():
    prefix = list(
        csv.DictReader((CASE / "original-prefix.csv").read_text().splitlines())
    )
    receipt = json.loads((CASE / "receipt.json").read_text())
    for label, file in [
        ("original", "original-prefix.csv"),
        ("recovered", "recovered.csv"),
    ]:
        assert (
            hashlib.sha256((CASE / file).read_bytes()).hexdigest()
            == receipt[label + "_sha256"]
        )
    rows = diag.exchanges(CASE / "exchange-exchange.csv.gz")
    assert (
        gzip.decompress((CASE / "exchange-exchange.csv.gz").read_bytes())
        == (CASE / "recovered.csv").read_bytes()
    )
    assert len(prefix) == 6
    assert all(row.items() <= r.items() for row, r in zip(prefix, rows))
    assert len(rows) == 24 and sum(r["status"] == "estimated" for r in rows) == 23
    assert rows[6]["t"] == "500" and rows[6]["pairs"] == "240"
    assert rows[6]["swapped"] == "0" and not rows[6]["adv"]
    assert rows[6]["status"] == "no_feasible_swap"


def test_risk_set_integrity(tmp_path):
    path = tmp_path / "diagnostic.csv.gz"
    rows = diag.exchanges(CASE / "exchange-exchange.csv.gz")
    for i, change in [
        (6, dict(adv="0")),
        (0, dict(swapped="9000")),
        (0, dict(max_pair_error="1e-12")),
        (0, dict(adv="nan")),
        (0, dict(adv="1.21")),
        (0, dict(status="unknown")),
        (6, dict(mean_usage_gap="0")),
        (0, dict(mean_usage_gap="-1")),
    ]:
        malformed = rows.copy()
        malformed[i] = dict(rows[i], **change)
        with pytest.raises(ValueError):
            diag.exchanges(_write(path, malformed))
    with pytest.raises(ValueError):
        diag.exchanges(_write(path, [rows[1], *rows[1:]]))
    rows[6].update(pairs="0", status="no_candidates")
    diag.exchanges(_write(path, rows))
    rows[6].update(pairs="2", swapped="1", mean_usage_gap="0", status="equal_budgets")
    diag.exchanges(_write(path, rows))
    for r in rows:
        r.pop("status")
    rows[6].update(adv_L="0", adv_R="0", adv="0")
    assert diag.exchanges(_write(path, rows), legacy=True)[6]["adv"] == ""
    with pytest.raises(ValueError):
        diag.exchanges(path)


def test_local_factorials_and_support(tmp_path):
    rows = []
    for seed in range(5):
        folder = tmp_path / f"cells/symbolic/rooms-80-5-0/{seed}"
        folder.mkdir(parents=True)
        for path in CASE.glob("*.csv.gz"):
            (folder / path.name).write_bytes(path.read_bytes())
        for arm in ("exchange", "extra", "probes"):
            rows.append(
                dict(
                    study="local",
                    status="complete",
                    track="symbolic",
                    split="development",
                    world="rooms-80-5-0",
                    seed=seed,
                    arm=arm,
                )
            )
    diag.inspect(tmp_path, rows, destination=tmp_path / "tables")
    assert rows[0]["exchange_estimated"] == 23

    def read_csv(name):
        return list(
            csv.DictReader((tmp_path / f"tables/{name}.csv").read_text().splitlines())
        )

    support_grid = read_csv("exchange_support")
    assert (
        len(support_grid) == 24 and sum(not r["mean_bits"] for r in support_grid) == 1
    )
    assert len(read_csv("common_directions")) == 175
    for name, size in [("checkpoint_effects", 350), ("dose_effects", 300)]:
        records = read_csv(name)
        assert len(records) == size
        assert all(
            abs(float(r["direction"]) + float(r["allocation"]) - float(r["total"]))
            < 1e-12
            for r in records
        )
    path = folder / "probes-prospective.csv.gz"
    grid = diag._load(path)
    grid[0]["realized"] = "0"
    with pytest.raises(ValueError, match="unmatched"):
        diag._prospective(_write(path, grid))
    for r in grid:
        r["realized"] = "0"
    assert all(r["gain_bits"] is None for r in diag._prospective(_write(path, grid)))
    grid[0]["row_error"] = "1"
    with pytest.raises(ValueError, match="invalid"):
        diag._prospective(_write(path, grid))
    path = folder / "probes-probes.csv.gz"
    grid = diag._load(path)
    for damaged in (
        grid[1:],
        grid + [grid[0]],
        [dict(grid[0], teacher_error="1"), *grid[1:]],
    ):
        with pytest.raises(ValueError):
            diag._factorial(_write(path, damaged))


def test_support_and_visual_integrity(tmp_path, monkeypatch):
    directory = BASE / "pilot"
    for filename in ("protocol.json", "worlds.json", "encoder.npz"):
        (tmp_path / filename).write_bytes((directory / filename).read_bytes())
    data = json.loads((tmp_path / "worlds.json").read_text())
    bad = next(w for w in data if w["track"] == "visual")
    bad["obs"][0] = (bad["obs"][0] + 1) % bad["symbols"]
    (tmp_path / "worlds.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="world definition"):
        validation.validate(tmp_path, [])
    inventory = list(csv.DictReader((BASE / "support.csv").read_text().splitlines()))
    assert len(inventory) == 650
    assert all(
        not int(value)
        for row in inventory
        for k, value in row.items()
        if k.endswith("_unseen") or k == "empty_rows"
    )
    first = support.generate()[0]
    monkeypatch.setattr(support, "generate", lambda: [first])
    actual = support.scan(directory)
    assert len(actual) == 10 and actual[0]["train_blocks"] == int(
        inventory[0]["train_blocks"]
    )
    summary = cli.dispatch(
        SimpleNamespace(
            command="support", run=directory, output=tmp_path / "support.csv"
        )
    )
    assert summary == {"cells": 10, "empty_training": 0, "unknown_blocks": 0}
    (tmp_path / "encoder.npz").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="encoder hash"):
        support.scan(tmp_path)


def test_snapshot_has_no_scores_and_reports_active_lock(tmp_path):
    import fcntl
    from mirage.progress import inspect

    original = BASE / "pilot"
    for name in ("protocol.json", "protocol.sha256"):
        (tmp_path / name).write_bytes((original / name).read_bytes())
    f = tmp_path / "cells/visual/rooms-80-5-0/0"
    f.mkdir(parents=True)
    (f / "fit-post.json").write_text('[{"status":"complete","fresh_mass":0.31}]')
    (tmp_path / "progress.jsonl").write_text(
        '{"event":"begin","workers":4,"selected":650,"pending":650}\n'
        '{"event":"error","reason":"first attempt"}\n{"partial":'
    )
    (tmp_path / "PAUSE").touch()
    with (tmp_path / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary = cli.dispatch(SimpleNamespace(command="status", run=tmp_path))
    assert summary["controller_lock"] and summary["pause_requested"]
    assert summary["remaining_slots"] == 77349 and summary["execution_errors"] == {
        "first attempt": 1
    }
    assert "fresh_mass" not in json.dumps(summary)
    assert not inspect(tmp_path)["controller_lock"]
    (f / "unknown-test.json").write_text("[]")
    with pytest.raises(ValueError, match="group"):
        inspect(tmp_path)


def test_missing_groups_replace_stale_exports(tmp_path):
    for key in [
        "checkpoint_effects",
        "dose_effects",
        "common_directions",
        "exchanges",
        "exchange_support",
    ]:
        (tmp_path / f"{key}.csv").write_text("stale hidden measurement")
    fail = dict(
        split="development",
        world="w",
        track="visual",
        seed=0,
        study="local",
        arm="exchange",
        status="numerical_failure",
    )
    diag.inspect(tmp_path, [fail], destination=tmp_path)
    for path in tmp_path.glob("*.csv"):
        assert "stale" not in path.read_text()
    rows = list(
        csv.DictReader((tmp_path / "exchange_support.csv").read_text().splitlines())
    )
    assert len(rows) == 24
    assert all(
        r["unrecorded"] == "4" and r["failed"] == "1" and not r["mean_bits"]
        for r in rows
    )


def test_aggregate_movement_can_cancel_row_errors(tmp_path):
    sample = dict(
        step="1",
        target="0.04",
        requested="0.04",
        got="0.04",
        mae="0.02",
        maxerr="0.06",
        misses="32",
        redistribution="0.1",
        loss="0.1",
    )
    meta = dict(
        world="test",
        split="development",
        track="symbolic",
        seed=0,
        arm="DDD",
        updates=1,
        symbols=1,
        mean_movement_error=0,
    )
    path = tmp_path / "replay.csv.gz"
    output = diag.replay_errors(_write(path, [sample]), meta)
    # Aggregate requested TV=1.2/96 and achieved TV=0.12/96.
    concentrated = dict(
        sample,
        target=1.2 / 96,
        requested=1.2 / 96,
        got=0.12 / 96,
        mae=1.08 / 96,
        maxerr=1.08,
        misses=1,
    )
    diag.replay_errors(_write(path, [concentrated]), meta)
    with pytest.raises(ValueError, match="impossible replay"):
        diag.replay_errors(_write(path, [dict(concentrated, maxerr=1.2)]), meta)
    assert output["logged_mean_row_mae"] == 0.02
    assert output["logged_mean_absolute_aggregate_error"] == 0
    assert output["logged_miss_fraction"] == pytest.approx(1 / 3)
    for change in (dict(step="2"), dict(misses=200), dict(maxerr="nan")):
        with pytest.raises(ValueError):
            diag.replay_errors(_write(path, [dict(sample, **change)]), meta)
