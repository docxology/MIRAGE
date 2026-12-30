"""A table, caption, paper or manifest change must stop a fixed release."""

import json
from pathlib import Path
import runpy
import shutil
import pytest

ROOT = Path(__file__).resolve().parents[1]
GATE = runpy.run_path(str(ROOT / "scripts/release_gate.py"))


def test_each_published_input_is_bound(tmp_path):
    for folder in ("data", "manuscript", "scripts", "src"):
        shutil.copytree(
            ROOT / folder,
            tmp_path / folder,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    archive = tmp_path / GATE["ARCHIVE"]
    archive.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / GATE["ARCHIVE"], archive)
    verify = GATE["verify"]
    assert verify(tmp_path, recalculate=False) > 100
    derived = [
        file
        for file in (tmp_path / "data/transfer").glob("*.csv")
        if file.name != "observations.csv"
    ]
    assert len(derived) == 7
    for path in [
        *derived,
        tmp_path / GATE["VERSION_FILE"],
        *(tmp_path / key for key in GATE["PAPER_FILES"]),
        tmp_path / "data/transfer/observations.csv",
        tmp_path / "scripts/printbook/transfer_pages.py",
        tmp_path / "manuscript/03_results.md",
        tmp_path / "data/publication/inputs.json",
    ]:
        original = path.read_bytes()
        path.write_bytes(original + b"\n999.25")
        with pytest.raises(ValueError, match="publication"):
            verify(tmp_path, recalculate=False)
        path.write_bytes(original)
    inputs = json.loads(archive.read_bytes())
    for key, value in inputs.items():
        corrupt = {**inputs, key: value + "!"}
        archive.write_text(json.dumps(corrupt, indent=2) + "\n")
        with pytest.raises(ValueError, match="publication source archive changed"):
            verify(tmp_path, recalculate=False)
    archive.unlink()
    with pytest.raises(ValueError, match="missing publication"):
        verify(tmp_path, recalculate=False)
    shutil.copyfile(ROOT / GATE["ARCHIVE"], archive)
    assert verify(tmp_path, recalculate=False) > 100


def test_paper_replacement_rejected(tmp_path):
    pdf = pytest.importorskip("pymupdf")
    with pdf.open() as doc:
        doc.new_page().insert_text((100, 100), "999.25")
        doc.save(tmp_path / "MIRAGE.pdf")
    with pytest.raises(ValueError, match="unreviewed paper"):
        GATE["verify"](papers=tmp_path, recalculate=False)
