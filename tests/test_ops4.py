"""Operational regressions for RC4. Use temporary inputs and marker workers."""

import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

import pytest

from mirage import campaign, engine, progress

WORLD = "rooms-80-5-0"


def test_limits_and_preview(tmp_path):
    root = tmp_path / "new"
    for invalid in (-1, 0.5, True):
        with pytest.raises(ValueError, match="nonnegative"):
            campaign.run(root, limit=invalid)
    assert not root.exists()
    plan = campaign.run(root, dry_run=True)
    assert plan["unlimited"] and len(plan["schedule"]) == plan["pending"] == 650
    plan = campaign.run(root, limit=1, dry_run=True)
    assert plan["pending"] == 1 and plan["selected"] == 650
    assert plan["schedule"] == [dict(world=WORLD, track="symbolic", seed=0)]
    assert not plan["unlimited"] and not root.exists()
    from mirage.cli import parser

    with pytest.raises(SystemExit):
        parser().parse_args(["benchmark", str(root), "--limit", "-1"])
    script = Path(__file__).resolve().parents[1] / "scripts/compute.py"
    command = [sys.executable, str(script), "run", str(root), "--limit"]
    invalid_arg = subprocess.run([*command, "-1"], capture_output=True, text=True)
    assert invalid_arg.returncode == 2 and "nonnegative" in invalid_arg.stderr
    assert json.loads(subprocess.check_output([*command, "1", "--dry-run"])) == plan
    assert not root.exists()


def test_bad_receipt_and_torn_journal(tmp_path):
    (tmp_path / "PAUSE").touch()
    journal = tmp_path / "progress.jsonl"
    head = b'{"event":"error","reason":"prior"}\n'
    tail = b'{"event":"torn","bytes":"\xf0'
    journal.write_bytes(head + tail)
    campaign.run(tmp_path, limit=1)
    status = progress.inspect(tmp_path)
    assert status["last_event"] == "paused"
    assert status["execution_errors"] == {"prior": 1}
    assert status["latest_selection"]["pending"] == 1
    assert not status["incomplete_journal_tail"]
    assert next(tmp_path.glob("progress.tail-*")).read_bytes() == tail
    journal.write_bytes(head + b'{"event":"kept"}')
    campaign.run(tmp_path, limit=1)
    assert journal.read_bytes().startswith(head + b'{"event":"kept"}\n')
    assert not progress.inspect(tmp_path)["incomplete_journal_tail"]
    journal.write_bytes(head + b'{"oops":\n')
    with pytest.raises(ValueError):
        campaign.run(tmp_path, limit=1)
    assert journal.read_bytes() == head + b'{"oops":\n'
    journal.write_bytes(head)
    folder = tmp_path / "cells/symbolic" / WORLD / "0"
    folder.mkdir(parents=True)
    for body in [b"", b'{"results":', b'{"results":{},"logs":{}}']:
        receipt = folder / "complete.json"
        receipt.write_bytes(body)
        with pytest.raises(ValueError):
            campaign.run(tmp_path, limit=1)
        assert receipt.read_bytes() == body
        assert journal.read_bytes() == head


def test_neural_failure_is_terminal_and_io_separate(tmp_path, monkeypatch):
    tracks = campaign.freeze(tmp_path, 4)
    args = (tracks["symbolic"][5], "symbolic", 5, 0, tmp_path, 4)
    monkeypatch.setattr(engine, "build", lambda *_: (None, None))
    monkeypatch.setattr(engine, "Filter", lambda *_: None)
    attempts = []

    def fail(*a, **kw):
        attempts.append(1)
        raise FloatingPointError("nonfinite training loss at update 3")

    monkeypatch.setattr(engine.models, "train", fail)
    for _ in range(2):
        engine.cell(*args, only=("gru",))
    folder = tmp_path / "cells/symbolic" / WORLD / "0"
    (row,) = json.loads((folder / "neural-gru.json").read_text())
    assert attempts == [1] and row["status"] == "numerical_failure"
    assert row["updates"] == 2 and row["failed_update"] == 3
    assert row["phase"] == "train" and row["evaluation_seconds"] is None
    assert row["train_seconds"] >= 0 and "accuracy" not in row
    assert progress.inspect(tmp_path)["numerical_failures"] == 1

    def offline(*a, **kw):
        raise OSError("missing drive")

    monkeypatch.setattr(engine.models, "train", offline)
    with pytest.raises(OSError, match="drive"):
        engine.cell(*args, only=("transformer",))
    assert not (folder / "neural-transformer.json").exists()
    monkeypatch.setattr(engine.models, "train", lambda *a, **kw: None)
    monkeypatch.setattr(
        engine.models, "evaluate", lambda *a: {"next_bits": float("nan")}
    )
    engine.cell(*args, only=("transformer",))
    (row,) = json.loads((folder / "neural-transformer.json").read_text())
    assert row["status"] == "numerical_failure" and row["phase"] == "evaluate"
    assert row["evaluation_seconds"] >= 0 and row["updates"] == 4
    # Preserve invalid sealed data for operator review.
    altered = folder / "neural-gru.json"
    altered.write_bytes(altered.read_bytes() + b" ")
    with pytest.raises(ValueError, match="digest"):
        engine.cell(*args, only=("gru",))
    assert altered.read_bytes().endswith(b" ")
    owner = folder / "scratch/.mirage"
    owner.write_text("{}")
    with pytest.raises(ValueError, match="scratch identity"):
        engine.cell(*args, only=("gru",))


def _wait(path):
    deadline = monotonic() + 30
    while not path.exists():
        if monotonic() > deadline:
            raise TimeoutError(path)
        sleep(0.05)


def test_coupled_timing_and_reused_references(tmp_path, monkeypatch):
    import numpy as np
    from mirage.protocol import roster

    world = campaign.generate()[5]
    size = 32 * int(world.obs.max() + 1)
    job = next(j for j in roster(3) if j.code == "rate_pair_logit")
    for arm in job.arms:
        folder = tmp_path / "0" / arm
        folder.mkdir(parents=True)
        np.zeros((3, size, size), dtype="<f8").tofile(folder / "T2000.bin")
    monkeypatch.setattr(
        engine.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess([], 0)
    )
    monkeypatch.setattr(engine, "summarize", lambda *a: {"updates": 3})
    monkeypatch.setattr(engine, "score", lambda *a: {})
    ticks = iter((0, 7, 8, 10, 11, 14, 15))
    monkeypatch.setattr(engine, "perf_counter", lambda: next(ticks))
    rows = engine.execute(
        job, None, None, world, tmp_path, tmp_path, 0, {}, dict(alignment_id=25), 3
    )
    primary = [r for r in rows if "reused_from" not in r]
    aliases = [r for r in rows if "reused_from" in r]
    assert len(primary) == len(aliases) == 2
    assert [r["evaluation_seconds"] for r in primary] == [2, 3]
    assert all(r["group_seconds"] == 15 and r["train_seconds"] == 7 for r in rows)
    assert all(r["timing_scope"] == "group" and r["seconds"] == 15 for r in primary)
    assert all(r["timing_scope"] == "reuse" and r["seconds"] is None for r in aliases)


def _dispatched(args, work):
    if os.environ["MIRAGE_TEST_OWNER"] == "second":
        (args[4] / "dispatch").touch()
    return campaign._guarded_worker(args, work)


def _marker(args):
    # The controller can be terminated but this worker must retain its lease.
    root = args[4]
    label = os.environ["MIRAGE_TEST_OWNER"]
    (root / label).touch()
    if label == "first":
        try:
            _wait(root / "release")
        finally:
            (root / "done").touch()
    elif not (root / "done").exists():
        (root / "overlap").touch()
    return label


def test_controller_death_preserves_worker_lease(tmp_path):
    def launch(label):
        return subprocess.Popen(
            [sys.executable, __file__, str(tmp_path)],
            env=dict(os.environ, MIRAGE_TEST_OWNER=label),
            stdout=subprocess.DEVNULL,
        )

    first = launch("first")
    second = None
    try:
        _wait(tmp_path / "first")
        assert progress.inspect(tmp_path)["controller_lock"]
        first.terminate()
        first.wait(10)
        status = progress.inspect(tmp_path)
        assert not status["controller_lock"] and status["active_case_locks"] == 1
        second = launch("second")
        # The replacement must have made it to dispatch before releasing the worker.
        _wait(tmp_path / "dispatch")
        assert (
            second.poll() is None
            and progress.inspect(tmp_path)["active_case_locks"] == 1
        )
        assert not (tmp_path / "second").exists()
        (tmp_path / "release").touch()
        assert second.wait(25) == 0
        assert (tmp_path / "done").exists() and (tmp_path / "second").exists()
        assert not (tmp_path / "overlap").exists()
        assert not progress.inspect(tmp_path)["active_case_locks"]
    finally:
        (tmp_path / "release").touch()
        for child in (first, second):
            if child and child.poll() is None:
                child.terminate()
                child.wait(10)


if __name__ == "__main__":
    campaign._guarded_worker = _dispatched
    campaign._worker = _marker
    campaign.build = lambda *a: None
    campaign.run(
        Path(sys.argv[1]),
        workers=1,
        steps=4,
        world_filter=WORLD,
        track_filter="symbolic",
        seed_filter=0,
    )
