"""History tests never retrain a learner or execute the authors' code."""

import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

import pytest

from mirage import history


def test_unpinned_archive_cannot_extract_or_execute(tmp_path: Path) -> None:
    archive = tmp_path / "evidence.zip"
    with ZipFile(archive, "w") as bundle:
        bundle.writestr("../unexpected", "invalid")
        bundle.writestr(
            f"{history.ROOT}/scripts/check_cpu.py", "raise RuntimeError('untrusted')"
        )
    with pytest.raises(ValueError, match="evidence archive SHA-256"):
        history.verify(archive, tmp_path / "out", rebuild=True)
    assert not (tmp_path / "unexpected").exists()
    assert not any((tmp_path / "out").iterdir())
    with pytest.raises(ValueError, match="upstream source SHA-256"):
        history.verify_upstream(archive)


def test_existing_tree_rejects_extra_files_and_redirects(tmp_path: Path) -> None:
    root = tmp_path / "data"
    root.mkdir()
    doc = root / "claims.txt"
    doc.write_bytes(b"evidence")
    expected = {"claims.txt": hashlib.sha256(b"evidence").hexdigest()}
    history._existing(root, expected)
    doc.write_bytes(b"stale")
    with pytest.raises(ValueError, match="has changed"):
        history._existing(root, expected)
    doc.unlink()
    doc.symlink_to(tmp_path / "nonexistent")
    with pytest.raises(ValueError, match="symlink"):
        history._existing(root, expected)
    doc.unlink()
    (root / "extra").write_bytes(b"")
    with pytest.raises(ValueError, match="unexpected file"):
        history._existing(root, expected)


def test_grid_rejects_duplicate_pair() -> None:
    rows = [
        {"layout": layout, "seed": str(seed), "arm": "baseline"}
        for layout in ("original", "shuffled", "partition", "strip", "ring")
        for seed in range(5)
    ]
    assert len(history._checked(rows, 1)) == 25
    rows[-1] = rows[0]
    with pytest.raises(ValueError, match="grid"):
        history._checked(rows, 1)


@pytest.mark.skipif(
    not os.getenv("MIRAGE_HISTORY_ZIP"),
    reason="set MIRAGE_HISTORY_ZIP to the pinned independent evidence ZIP",
)
def test_historical_rebuild(tmp_path: Path) -> None:
    archive = Path(os.environ["MIRAGE_HISTORY_ZIP"])
    summary = history.verify(archive, tmp_path, rebuild=True)
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary
    assert summary["archive_sha256"] == history.ARCHIVE_SHA256
    assert summary["files"] == 502 and summary["rebuilt_tables"] == 44
    assert (summary["claims"], summary["sections"]) == (80, 48)
    assert (
        summary["mechanism_attempts"] == 255 and summary["mechanism_completed"] == 250
    )
    assert (summary["branch_endpoints"], summary["branch_probes"]) == (350, 7000)
    assert (summary["replay_endpoints"], summary["unique_matrices"]) == (1050, 1515)
    assert summary["playback_matches"] == 25
    assert [
        round(summary[k], 2) for k in ("replay_pct", "live_pct", "joint_pct", "gap_pp")
    ] == [75.80, 90.17, 91.02, 14.37]
    assert list(tmp_path.iterdir()) == [tmp_path / history.ROOT]
    plain = history.verify(archive, tmp_path)
    assert plain == {**summary, "rebuilt": False, "rebuilt_tables": 0}
    ledger = tmp_path / history.ROOT / "claims.csv"
    ledger.write_bytes(b"edited")
    with pytest.raises(ValueError, match="has changed"):
        history.verify(archive, tmp_path)
    assert ledger.read_bytes() == b"edited"
