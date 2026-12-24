"""Short real runs. No full-budget or prospective claims follow from these."""

import json
import os
from pathlib import Path

import pytest

from mirage import analysis, campaign, cli, engine, protocol


def invoke(*args):
    return cli.dispatch(cli.parser().parse_args(list(map(str, args))))


def test_scope(tmp_path):
    assert invoke("doctor")["slots_per_cell"] == 119
    assert (
        len(
            [s for s, a in protocol.slots() if s in ("branches", "mechanism", "replay")]
        )
        == 107
    )
    assert {j.code for j in protocol.selected(2000, ("self",))} == {
        "logit",
        "donor",
        "RRR",
        "self",
    }
    assert {j.code for j in protocol.selected(2000, ("guard_matched", "probes"))} == {
        "guard_matched",
        "root",
        "probes",
        "root_matched",
        "logit",
    }
    with pytest.raises(ValueError):
        protocol.selected(4, ("probes",))
    with pytest.raises(ValueError):
        campaign.run(tmp_path, workers=5)
    with pytest.raises(ValueError):
        engine.build(tmp_path, 3, 0)
    with pytest.raises(ValueError):
        campaign.run(tmp_path, only=("unknown",))
    assert invoke("generate", tmp_path) == {"symbolic": 65, "visual": 65}


def test_smoke_resume_and_corruption(tmp_path: Path):
    root = tmp_path / "study"
    cfg = [
        "--steps",
        "4",
        "--world",
        "rooms-80-5-0",
        "--track",
        "symbolic",
        "--seed",
        "0",
        "--workers",
        "1",
    ]
    invoke("remap", root, "--arm", "self", *cfg)
    folder = root / "cells/symbolic/rooms-80-5-0/0"
    tape = folder / "scratch/0/donor/tape.bin"
    expected = engine.digest(tape)
    tape.write_bytes(b"corrupt")
    invoke("train", root, "--arm", "post_match", *cfg)
    invoke("remap", root, "--arm", "RRR", *cfg)
    assert engine.digest(tape) == expected
    invoke("benchmark", root, *cfg)
    invoke("benchmark", root, *cfg)
    assert invoke("verify", root, "--partial")["records"] == 116
    assert invoke("analyze", root, tmp_path / "out")["exported"] == 116
    assert invoke("visualize", root, tmp_path / "explorer.html")["records"] == 116
    with pytest.raises(ValueError):
        invoke("verify", root)
    with pytest.raises(ValueError):
        campaign.freeze(root, 5)
    with pytest.raises(ValueError):
        campaign.run(root, steps=4, world_filter="unknown")
    trace = folder / "logit-steps.csv.gz"
    trace.write_bytes(b"bad")
    with pytest.raises(ValueError, match="digest"):
        campaign.check_cell(folder, 4)
    trace.unlink()
    with pytest.raises(ValueError, match="inventory"):
        campaign.check_cell(folder, 4)
    (root / "protocol.sha256").write_text("bad")
    with pytest.raises(ValueError, match="protocol"):
        campaign.read(root)


def test_pairing(tmp_path):
    panel = [
        {
            "study": study,
            "arm": arm,
            "seed": s,
            "world": world,
            "status": "complete",
            "track": "visual",
            "split": "development",
            "updates": 2000,
            "fresh_mass": (0.5 + s / 100 if arm == "post" else 0.25),
        }
        for study, arm in [("mechanism", "logit"), ("prospective", "post")]
        for world in ["a", "b"]
        for s in range(5)
    ]
    assert analysis.summarize(panel, tmp_path)["complete_seed_contrasts"] == 1
    assert "0.27" in (tmp_path / "world_effects.csv").read_text()
    assert analysis.summarize(panel[:-1], tmp_path)["records"] == 19
    assert json.loads((tmp_path / "inventory.json").read_text())["status"] == "interim"


@pytest.mark.skipif(
    not os.environ.get("MIRAGE_HISTORY_ZIP"),
    reason="download the separate evidence bundle",
)
def test_archive_cli(tmp_path):
    result = invoke("reproduce", os.environ["MIRAGE_HISTORY_ZIP"], tmp_path)
    assert result["playback_matches"] == 25


def test_direct_worker_lifecycle(tmp_path: Path):
    # Direct execution also exercises the worker in a coverage-enabled interpreter.
    tracks = campaign.freeze(tmp_path, 3)
    w = tracks["symbolic"][5]
    task = (w, "symbolic", 5, 0, tmp_path, 3)
    engine.cell(*task, only=("logit",))
    path = tmp_path / "cells/symbolic" / w.name / "0"
    f = path / "fit-logit.json"
    original = json.loads(f.read_text())
    (path / "scratch/0/logit/budget.bin").write_bytes(b"interrupted")
    engine.cell(*task, only=("logit",))
    assert (path / "scratch/0/logit/budget.bin").stat().st_size == 24
    assert [dict(row, seconds=0) for row in json.loads(f.read_text())] == [
        dict(row, seconds=0) for row in original
    ]
    engine.cell(*task)
    assert engine.cell(*task) == "cached"
    assert len(campaign.read(tmp_path)) == 116
    assert not (path / "scratch").exists()
    results = campaign.check_cell(path, 3)
    assert all(row["status"] == "complete" for row in results)
    assert all(row["updates"] == 3 for row in results)
    assert all(
        row["denominator"] == 240
        for row in results
        if row["arm"] not in {"gru", "transformer"}
    )
    assert all(row["alignment_id"] == 25 for row in results)
    f.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        campaign.check_cell(path, 3)


def test_pilot_acceptance_and_forged_metadata(tmp_path):
    from mirage.validation import validate

    directory = Path(__file__).resolve().parents[1] / "data/pilot"
    rows = list(map(json.loads, (directory / "records.jsonl").read_text().splitlines()))
    validate(directory, rows)
    assert len(rows) == 70
    assert sum(row["status"] == "numerical_failure" for row in rows) == 1
    for arm, field, new, message in [
        ("self", "sha256", "a" * 64, "exact control"),
        ("live", "fresh_mass", 0.123, "shared reference"),
        ("probes", "prospective_rows", 0, "checkpoint counts"),
        ("logit", "denominator", 3, "denominator"),
        ("logit", "alignment_id", 800, "metadata"),
        ("logit", "next_bits", float("nan"), "nonfinite"),
    ]:
        forged = [dict(r, **{field: new}) if r["arm"] == arm else r for r in rows]
        with pytest.raises(ValueError, match=message):
            validate(directory, forged)
    design = json.loads((directory / "protocol.json").read_text())
    (tmp_path / "protocol.json").write_text(json.dumps(dict(design, engine="unknown")))
    with pytest.raises(ValueError, match="engine"):
        validate(tmp_path, rows)
