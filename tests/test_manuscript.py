"""Evidence integrity, partial-report disclosure and paired estimators."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from mirage import manuscript as report

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "manuscript/evidence"


def test_evidence_backing(tmp_path: Path) -> None:
    tree = report.experiment_tree([], HISTORY)
    variables = report.variables(tree)
    assert variables["EXP_GAP"] == "14.37"
    assert variables["EXP_WINS"] == variables["EXP_PAIRS"] == "25"
    assert variables["EXP_COUNT"] == "1,050"
    assert variables["EXP_STATUS"] == "Partial inventory"
    assert all(x in variables["EXP_REPLAY"] for x in ("75.80", "90.17", "91.02"))
    assert all(
        x in variables["EXP_POLICY"] for x in ("77.31", "90.96", "71.42", "92.05")
    )
    assert tree["nodes"][1]["answer"] is None
    assert tree["nodes"][1]["status"] == "frozen"
    tree["nodes"].append(tree["nodes"][0])
    with pytest.raises(ValueError, match="Conflicting"):
        report.variables(tree)
    shutil.copytree(HISTORY, tmp_path / "modified")
    (tmp_path / "modified/isolate/summary/endpoints.csv").write_text("damaged")
    with pytest.raises(ValueError, match="Evidence hash"):
        report.experiment_tree([], tmp_path / "modified")


def test_interim_gate() -> None:
    row = {
        "world": "rooms-80-5-1",
        "track": "visual",
        "split": "heldout",
        "arm": "post",
        "seed": 2,
        "study": "prospective",
        "status": "complete",
        "updates": 2000,
    }
    pilot = dict(row, arm="post_shuffle", updates=5)
    failed = dict(row, seed=3, status="numerical_failure")
    progress = report._progress([row, pilot, failed])
    assert "sealed" in progress["EXP_NEW"]
    assert progress["EXP_SHORT"] == "1"
    assert "1 | 1 |" in progress["EXP_LEDGER"]
    with pytest.raises(ValueError, match="Duplicate"):
        report._progress([row, row])
    with pytest.raises(ValueError, match="Unexpected"):
        report._progress([dict(row, split="development")])


def test_equal_world_weighting() -> None:
    # Construct endpoint arithmetic from bounded fractions, independent of any optimizer.
    rows = []
    for world, delta in [("A", 0.10), ("B", -0.02), ("C", 0.75)]:
        for arm in ("post", "post_match", "post_shuffle", "logit"):
            for seed in range(4 if world == "C" else 5):
                rows.append(
                    {
                        "world": world,
                        "track": "symbolic",
                        "seed": seed,
                        "arm": arm,
                        "study": "mechanism" if arm == "logit" else "prospective",
                        "fresh_mass": 0.2 + (delta if arm == "post" else 0),
                        "status": "complete",
                    }
                )
    table = report._paired(rows)
    assert "Symbolic / Native | 2 | +4.00 | 1" in table
    assert "Visual / Native | 0 | n/a | 0" in table
    with pytest.raises(ValueError, match="Invalid"):
        report._paired([dict(rows[0], fresh_mass=1.1)])


def test_complete_baseline_panels() -> None:
    observations = [
        {
            "world": "A",
            "split": "development",
            "study": group,
            "arm": arm,
            "seed": s,
            "updates": 2000,
            "track": "symbolic",
            "status": "complete",
            "next_bits": 1.0,
            "multistep_bits": 2.0,
            "localization": 0.5,
        }
        for group, arm in report.slots()
        if group == "baselines" or (group == "mechanism" and arm in {"logit", "root"})
        for s in range(5)
    ]
    assert "withheld" in report._runtime_table(observations[:-1], False)
    assert "1.0000 | 2.0000 | 50.0" in report._runtime_table(observations, False)
    observations[0]["next_bits"] = float("nan")
    with pytest.raises(ValueError, match="Invalid"):
        report._runtime_table(observations, False)


@pytest.mark.skipif(
    not shutil.which("pandoc") or not shutil.which("xelatex"),
    reason="Both manuscript rendering executables are required",
)
def test_papers_and_tree(tmp_path: Path) -> None:
    report.render(ROOT, [], HISTORY, tmp_path)
    for paper in ("MIRAGE", "REMAP-SPLICE"):
        text = (tmp_path / f"{paper}.md").read_text()
        assert "{{" not in text and "14.37" in text and "Partial inventory" in text
        assert (tmp_path / f"{paper}.pdf").read_bytes().startswith(b"%PDF")
    tree = json.loads((tmp_path / "data/experiment_tree.json").read_text())
    assert tree == report.experiment_tree([], HISTORY)
    assert len(list((tmp_path / "data").glob("tree-*.json"))) == 1


def test_unresolved_token_rejected_before_publication(tmp_path: Path) -> None:
    source = tmp_path / "manuscript"
    source.mkdir()
    shutil.copyfile(ROOT / "manuscript/config.yaml", source / "config.yaml")
    (source / "00_abstract.md").write_text("{{unresolved}}")
    with pytest.raises(ValueError, match="Unresolved"):
        report.render(tmp_path, [], HISTORY, tmp_path / "out")
    assert not (tmp_path / "out/data/experiment_tree.json").exists()


def test_flat_inventory_cannot_release_heldout(monkeypatch) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(
        report, "generate", lambda: [SimpleNamespace(name="treated", split="heldout")]
    )
    monkeypatch.setattr(
        report, "slots", lambda: [("prospective", "post"), ("mechanism", "logit")]
    )
    rows = [
        {
            "world": "treated",
            "track": track,
            "split": "heldout",
            "arm": arm,
            "study": group,
            "seed": seed,
            "status": "complete",
            "updates": 2000,
            "fresh_mass": 0.9 if arm == "post" else 0.5,
        }
        for track in report.TRACKS
        for group, arm in report.slots()
        for seed in range(5)
    ]
    flat = report.variables(report.experiment_tree(rows, HISTORY))
    assert "sealed" in flat["EXP_NEW"]
    assert "+40.00" not in flat["EXP_NEW"]
    assert flat["EXP_STATUS"] == "Partial inventory"
    full = report.variables(report.experiment_tree(rows, HISTORY, verified=True))
    assert "Symbolic / Native | 1 | +40.00 | 1" in full["EXP_NEW"]
    assert "Visual / TV shuffle | 0 | n/a | 0" in full["EXP_NEW"]
    with pytest.raises(ValueError, match="missing full-budget"):
        report.experiment_tree(rows[:-1], HISTORY, verified=True)


def test_development_seed_pairs_and_exchange_support() -> None:
    rows = [
        dict(
            world=report.ROOM,
            track=track,
            split="development",
            arm=arm,
            seed=seed,
            study=study,
            status="complete",
            updates=2000,
            fresh_mass={
                "post": 0.55,
                "post_match": 0.54,
                "LR": 0.9,
                "RL": 0.7,
                "RRR": 0.85,
            }.get(arm, 0.5),
        )
        for track in report.TRACKS
        for seed in range(5)
        for study, arm in report.slots()
        if study != "local"
    ]
    text = report._room(rows)
    assert "Matched rescaling − matched shuffle | +4.00 (5/5)" in text
    assert "LR − RL | +20.00 (5/5)" in text
    assert "Live − donor replay | +35.00 (5/5)" in text
    for row in rows:
        if (row["arm"], row["track"], row["seed"]) == ("LR", "visual", 2):
            row["status"] = "numerical_failure"
    assert "LR − RL | +20.00 (5/5) | n/a" in report._room(rows)
    assert "Paired changes" not in report._room([r for r in rows if r["seed"] < 4])
    exchange = dict(
        world=report.ROOM,
        track="symbolic",
        split="development",
        arm="exchange",
        seed=0,
        study="local",
        status="complete",
        exchange_rows=24,
        exchange_estimated=16,
        exchange_no_feasible_swap=5,
        exchange_no_candidates=1,
        exchange_equal_budgets=2,
    )
    table = report._exchange([exchange])
    assert "Symbolic | 120 | 16 | 5 | 1 | 2 | 96" in table
    assert "Visual | 120 | 0 | 0 | 0 | 0 | 120" in table
    with pytest.raises(ValueError, match="support counts"):
        report._exchange([dict(exchange, exchange_estimated=17)])
    with pytest.raises(ValueError, match="Incomplete"):
        report._exchange([dict(exchange, exchange_estimated="")])
    with pytest.raises(ValueError, match="support counts"):
        report._exchange(
            [dict(exchange, exchange_estimated=-1, exchange_no_candidates=18)]
        )
