"""Attack the evidence handoff with regenerated inputs and altered local copies."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from mirage import campaign, cli, dataset, diagnostics, engine, lineage, validation

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="module")
def records():
    with (DATA / "development/records.jsonl").open() as f:
        return {
            (r["study"], r["arm"]): r
            for r in map(json.loads, f)
            if r["track"] == "symbolic" and r["seed"] == 0
        }


def save(path, rows):
    with gzip.open(path, "wt", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture()
def local(tmp_path, records):
    root = tmp_path / "review"
    folder = root / "cells/symbolic/rooms-80-5-0/0"
    folder.mkdir(parents=True)
    for name in ("worlds.json", "encoder.npz"):
        shutil.copyfile(DATA / "pilot" / name, root / name)
    design = json.loads((DATA / "pilot/protocol.json").read_text())
    design["engine"] = validation.RC3_ENGINE
    engine.atomic(root / "protocol.json", design)
    (root / "protocol.sha256").write_text(dataset.digest(root / "protocol.json") + "\n")
    for path in (DATA / "recovery").glob("*.csv.gz"):
        shutil.copyfile(path, folder / path.name)
    for arm in ("extra", "exchange", "probes"):
        engine.atomic(folder / f"{arm}-{arm}.json", [records["local", arm]])
    return root, folder


def test_all_consumers_refuse_wrong_teacher(local, tmp_path):
    root, folder = local
    assert len(validation.checked_read(root)) == 3
    # Even mutually consistent baselines from the wrong seed must fail.
    f = folder / "probes-probes.csv.gz"
    raw = diagnostics._load(f)
    for r in raw:
        if r["t"] == "0" and r["teacher"] == "L":
            r["no_update"] = "0.5"
    save(f, raw)
    dest = tmp_path / "no-output"
    for cmd in ("verify", "analyze", "visualize", "report"):
        args = [cmd, str(root), "--partial" if cmd == "verify" else str(dest)]
        if cmd == "report":
            args.extend(["--project", str(DATA.parent)])
        with pytest.raises(ValueError, match="teacher baseline L 0"):
            cli.dispatch(cli.parser().parse_args(args))
        assert not dest.exists()


def test_regenerated_inputs_detect_consistent_substitution(local):
    root, folder = local
    for name in ("probes", "extra", "exchange"):
        f = folder / f"{name}-{name}.json"
        row = json.loads(f.read_text())[0]
        engine.atomic(f, [dict(row, input_sha256="a" * 64, probe_sha256="b" * 64)])
    with pytest.raises(ValueError, match="regenerated input"):
        campaign.check_cell(folder, strict=False)
    with pytest.raises(ValueError, match="regenerated input"):
        validation.checked_read(root)


@pytest.mark.parametrize(
    "change",
    [
        {"accuracy": 1.5},
        {"fresh": 241},
        {"coverage": 0},
        {"fresh_mass": 0.99},
        {"fresh": False},
        {"fresh": 12.0},
        {"active": 0},
        {"seconds": -1},
        {"unseen_sources": 80},
        {"independent": float("nan")},
        {"sha256": "?" * 64},
        {"mean_tv": -1},
        {"updates": 1999},
        {"navigation": 0.001},
        {"mean_movement_error": float("inf")},
        {"localization": "0.3"},
    ],
)
def test_impossible_scores_and_equal_matrix_rejection(records, change):
    original = records["mechanism", "logit"]
    twin = records["prospective", "post_unit"]
    design = dict(version=1, steps=2000)
    validation._results([original, twin], design)
    with pytest.raises(ValueError):
        validation._results([original, dict(twin, **change)], design)


@pytest.mark.parametrize(
    "change",
    [
        {"tv": "-2"},
        {"base": "nan"},
        {"after": "-1"},
        {"fd7": "inf"},
        {"linear": "nan"},
        {"root_after": "-1"},
        {"distort_L": "1.2"},
        {"base": "123"},
    ],
)
def test_dose_checks(local, change):
    root, folder = local
    f = folder / "extra-extra.csv.gz"
    rows = diagnostics._load(f)
    rows[0].update(change)
    save(f, rows)
    with pytest.raises(ValueError):
        validation.checked_read(root)


@pytest.mark.parametrize(
    "change",
    [
        {"raw_tv": "-2"},
        {"real_tv": "-2"},
        {"real_tv": "0.9"},
        {"no_update": "nan"},
        {"post": "-1"},
        {"active": "-1"},
        {"fd_gain": "nan"},
    ],
)
def test_probe_checks(local, change):
    root, folder = local
    f = folder / "probes-probes.csv.gz"
    rows = diagnostics._load(f)
    rows[0].update(change)
    save(f, rows)
    with pytest.raises(ValueError):
        validation.checked_read(root)


def test_replay_grid_checked_even_without_exports(tmp_path, records):
    row = records["replay", "RRR"]
    folder = tmp_path / "cells/symbolic/rooms-80-5-0/0"
    folder.mkdir(parents=True)
    f = folder / "RRR-measures.csv.gz"
    record = dict(
        step="888",
        target=".3",
        requested=".3",
        got=".3",
        mae="0",
        maxerr="0",
        misses="0",
        redistribution="0",
        loss=".1",
    )
    save(f, [record])
    output = tmp_path / "bad"
    for dest in (None, output):
        with pytest.raises(ValueError, match="replay trace grid"):
            diagnostics.inspect(tmp_path, [row], destination=dest)
        assert not output.exists()
    for change in (
        {"requested": 0.6},
        {"target": float("nan")},
        {"got": -1},
        {"redistribution": -1},
        {"got": 0.99, "mae": 0, "maxerr": 0},
        {"mae": 0, "maxerr": 0.3},
    ):
        save(f, [dict(record, step=1, **change)])
        with pytest.raises(ValueError):
            diagnostics.inspect(tmp_path, [dict(row, updates=1)])


def test_receipt_ancestry_and_checkpoint_replay(tmp_path):
    """Only the p section of these tiny synthetic parents is scored."""
    w = campaign.freeze(tmp_path, 2000)["symbolic"][5]
    design = json.loads((tmp_path / "protocol.json").read_text())
    folder = tmp_path / "cells" / "symbolic" / w.name / "0"
    work = folder / "scratch"
    p = dataset.prepare(w, "symbolic", 5, 0, work)["initial"]
    with pytest.raises(ValueError, match="missing initial"):
        lineage.expected(tmp_path, folder, design)
    lineage.preserve_initial(folder, p)
    with pytest.raises(ValueError, match="changed during resume"):
        lineage.preserve_initial(folder, p * 2)
    compressed = p[p > 0]
    state = np.zeros(7 * len(compressed) + 1, dtype="<f8")
    state[: len(compressed)] = compressed
    parent = work / "0/logit/state0.bin"
    parent.parent.mkdir(parents=True)
    state.tofile(parent)
    fields, _, initial = lineage.expected(tmp_path, folder, design)
    row = dict(fields, study="mechanism", arm="logit", status="numerical_failure")
    receipt = lineage.seal(tmp_path, folder, fields)
    check = receipt["lineage"]["parents"]["L-0"]
    assert check["before"] == pytest.approx(initial, abs=1e-12)
    assert check["sha256"] == dataset.digest(parent)
    assert (
        lineage.verify(tmp_path, folder, design, [row], receipt)["L", 0]
        == check["before"]
    )
    with pytest.raises(ValueError, match="missing parent"):
        lineage.verify(
            tmp_path, folder, design, [dict(row, status="complete")], receipt
        )
    with pytest.raises(ValueError, match="lineage"):
        lineage.verify(tmp_path, folder, dict(design, compiler="other"), [row], receipt)
    (folder / "probes-probes.csv.gz").write_bytes(b"mismatched child")
    with pytest.raises(ValueError, match="lineage"):
        lineage.verify(tmp_path, folder, design, [row], receipt)
    parent.write_bytes(b"short")
    with pytest.raises(ValueError, match="truncated parent"):
        lineage.seal(tmp_path, folder, fields)


def test_typed_failure_clocks():
    failure = dict(
        study="baselines",
        arm="gru",
        phase="train",
        failed_update=3,
        status="numerical_failure",
        reason="nonfinite loss",
        updates=2,
        group_seconds=1,
        seconds=1,
        checkpoint_seconds=0.2,
        train_seconds=0.8,
        evaluation_seconds=None,
        timing_scope="single",
    )
    validation._metric_checks(failure, 4, 2)
    for change in (
        dict(phase="other"),
        dict(mask="legacy", fresh_mass=0),
        dict(seconds=0.9),
        dict(train_seconds=0.9),
        dict(failed_update=4),
        dict(reason=""),
        dict(train_seconds=-0.5),
    ):
        with pytest.raises(ValueError):
            validation._metric_checks(dict(failure, **change), 4, 2)


def test_crossings_and_row_bounds(tmp_path):
    path = tmp_path / "logit-steps.csv.gz"
    keys = (
        "step loss_pre rate target raw_tv tv row_sd row_max hellinger entropy "
        "proposed_cross accepted_cross cross_mass cross_gain rare_gain rare_adverse_gain "
        "positive_work zero blocked unchanged_rows sign_flip max_row_error missed_rows mae_row"
    )
    sample = dict.fromkeys(keys.split(), 0)
    sample.update(step=1, tv=0.05, row_max=0.2)
    meta = dict(arm="logit", updates=1, study="mechanism", symbols=5)
    save(path, [sample])
    diagnostics._other_logs(tmp_path, meta)
    for change in (
        dict(accepted_cross=1),
        dict(accepted_cross=99999999999),
        dict(unchanged_rows=481),
        dict(row_max=0.049),
        dict(max_row_error=0.9),
    ):
        save(path, [dict(sample, **change)])
        with pytest.raises(ValueError):
            diagnostics._other_logs(tmp_path, meta)
