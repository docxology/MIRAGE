"""Independent status, public analysis and full-qualification inventory checks."""

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import pytest

from mirage import analysis, metric_export, progress


@pytest.fixture
def qualify(monkeypatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    script = Path(__file__).resolve().parents[1] / "scripts" / "qualify.py"
    spec = importlib.util.spec_from_file_location("qualify_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_masked_status_and_export(tmp_path, monkeypatch):
    base = dict(
        study="baselines",
        seed=0,
        world="example",
        track="symbolic",
        split="development",
        arm="gru",
        status="complete",
    )
    rows = [
        dict(base, masked_status="complete", masked_updates=2000),
        dict(
            base,
            seed=1,
            masked_status="numerical_failure",
            masked_reason="arithmetic",
            masked_updates=9,
        ),
        dict(base, seed=2),
        dict(base, arm="transformer", status="numerical_failure", reason="primary"),
    ]
    directory = tmp_path / "run"
    cell = directory / "cells/symbolic/example/0"
    cell.mkdir(parents=True)
    protocol = directory / "protocol.json"
    protocol.write_text(
        json.dumps(dict(steps=2000, engine="test", expected_slots=77350))
    )
    (directory / "protocol.sha256").write_text(
        hashlib.sha256(protocol.read_bytes()).hexdigest()
    )
    (cell / "neural-gru.json").write_text(json.dumps(rows))
    snapshot = progress.inspect(directory)
    assert snapshot["terminal_slots"] == 4
    assert snapshot["numerical_failures"] == 1
    masked = snapshot["masked_supplements"]
    assert masked["primary"] == 4 and masked["eligible"] == 3
    assert [masked[k] for k in ("completed", "failed", "absent", "unavailable")] == [
        1,
        1,
        1,
        1,
    ]
    assert masked["by_arm"]["transformer"]["unavailable"] == 1
    assert masked["by_arm"]["gru"]["failed"] == 1
    # These synthetic rows have no score columns. Isolate ledger/report behavior.
    monkeypatch.setattr(metric_export, "export", lambda *args: {})
    hidden = dict(base, split="heldout", world="other", masked_status="complete")
    output = tmp_path / "out"
    inventory = analysis.summarize(rows + [hidden], output)
    assert inventory["masked_supplements"] == masked
    with (output / "masked_outcomes.csv").open() as f:
        ledger = list(csv.DictReader(f))
    assert [r["outcome"] for r in ledger] == [
        "completed",
        "failed",
        "absent",
        "unavailable",
    ]
    assert ledger[1]["reason"] == "arithmetic" and ledger[3]["reason"] == "primary"
    assert ledger[2]["updates"] == ""
    with pytest.raises(ValueError, match="eligible"):
        progress.outcome_counts([dict(rows[-1], masked_status="complete")])
    with pytest.raises(ValueError, match="unknown masked"):
        progress.outcome_counts([dict(base, masked_status="lost")])


def test_failed_alias_and_parent():
    direct = dict(status="numerical_failure", arm="logit")
    blocked = dict(
        direct, arm="DDD", failure_kind="unavailable_parent", attempted=False
    )
    counts = progress.outcome_counts(
        [
            direct,
            blocked,
            dict(direct, reused_from="mechanism/logit"),
            dict(blocked, reused_from="replay/DDD"),
        ]
    )
    assert counts["failure_slots"] == 4
    assert counts["unavailable_parent"] == 2
    assert counts["reused_failures"] == counts["numerical_failures"] == 1


def test_qualification_reconciles_masks_and_archives_matrices(
    qualify, tmp_path, monkeypatch
):
    rows = [dict(arm="logit", status="complete")] * 76050
    for arm in ("gru", "transformer"):
        rows.extend([dict(arm=arm, status="complete", masked_status="complete")] * 649)
        rows.append(dict(arm=arm, status="numerical_failure"))
    rows[-2] = dict(rows[-2], masked_status="numerical_failure")
    state = dict(
        progress.outcome_counts(rows),
        controller_lock=False,
        active_case_locks=0,
        incomplete_journal_tail=False,
        cells_with_receipts=650,
        terminal_slots=77350,
    )
    qualify.reconcile(rows, state)
    with pytest.raises(ValueError, match="inventory"):
        qualify.reconcile(rows, dict(state, numerical_failures=1))
    absent = rows.copy()
    absent[-2] = dict(arm="transformer", status="complete")
    with pytest.raises(ValueError, match="transformer"):
        qualify.reconcile(absent, progress.outcome_counts(absent))
    root = tmp_path / "run"
    root.mkdir()
    monkeypatch.setattr(qualify, "inspect", lambda run: state)
    monkeypatch.setattr(qualify, "checked_read", lambda run, final: rows)
    out = tmp_path / "archives"
    with pytest.raises(ValueError, match="initial matrix"):
        qualify.qualify(root, out)
    for file in [
        "worlds.json",
        "encoder.npz",
        "protocol.json",
        "protocol.sha256",
        "progress.jsonl",
    ]:
        (root / file).write_bytes(b"fixture")
    for i in range(650):
        folder = root / "cells" / "symbolic" / str(i // 5) / str(i % 5)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "initial.f64.gz").write_bytes(str(i).encode())
    qualify.qualify(root, out)
    for archive, expected in [("campaign", 650), ("endpoints", 0)]:
        with ZipFile(out / (archive + ".zip")) as z:
            assert sum(p.endswith("/initial.f64.gz") for p in z.namelist()) == expected
            assert z.read("SHA256SUMS").count(b"/initial.f64.gz") == expected
