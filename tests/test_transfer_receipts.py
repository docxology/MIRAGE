"""Check the portable transfer release and attack synthetic external receipts."""

import json
from itertools import batched
from pathlib import Path
from runpy import run_path
from shutil import copyfile

import pytest
from mirage.engine import atomic

ROOT = Path(__file__).resolve().parents[1]
CHECK = run_path(str(ROOT / "scripts/check_transfer.py"))
RELEASE = ROOT / "data/transfer"


@pytest.fixture(scope="module")
def panel():
    return CHECK["panel"]()


def test_30_overlapping_predictions(panel):
    rows, index = panel
    assert len(rows) == len(index) == 2400
    paired = CHECK["overlaps"](index)
    assert paired["trajectories"] == 30
    assert paired["max_abs_bits"] < 1e-12
    assert paired["max_abs_path_tv"] < 1e-12


@pytest.mark.parametrize("field", ["path_tv", "bits", "probe_sha256", "input_sha256"])
def test_changed_overlap_rejected(panel, field):
    _, source = panel
    index = source.copy()
    key = ("rooms-80-5-0", "visual", 4, 65, "post")
    index[key] = dict(index[key], **{field: 0})
    with pytest.raises(ValueError, match="overlap disagreement|digest mismatch"):
        CHECK["overlaps"](index)


def test_disagreeing_teacher_copies_rejected(panel, tmp_path):
    _, index = panel
    original = ROOT / "data/direction"
    copyfile(original / "teachers.csv", tmp_path / "teachers.csv")
    repeated = (original / "repeated.csv").read_text().splitlines()
    for i, line in enumerate(repeated):
        if line.startswith("visual,1,post,0,free,shuffle,65,"):
            repeated[i] = line.rsplit(",", 1)[0] + ",0.1"
            break
    (tmp_path / "repeated.csv").write_text("\n".join(repeated) + "\n")
    with pytest.raises(ValueError, match="teacher copies"):
        CHECK["overlaps"](index, tmp_path)


@pytest.fixture
def synthetic(panel, tmp_path):
    """Use the original writer to simulate the unbundled receipt files."""
    rows, _ = panel
    roster, run = CHECK["protocol"]()
    for name in ("manifest.json", "observations.csv"):
        copyfile(RELEASE / name, tmp_path / name)
    for (world, track, seed), batch in zip(roster, batched(rows, 20), strict=True):
        records = []
        for row in batch:
            record = {k: v for k, v in row.items() if v}
            record["seed"] = seed
            if record["horizon"] == "200":
                for field in ("accuracy", "coverage", "fresh_mass"):
                    record[field] = float(record[field])
            records.append(record)
        atomic(
            tmp_path / "results" / f"{world}-{track}-{seed}.json",
            dict(identity=[world, track, seed], run=run, records=records),
        )
    return tmp_path, roster, run, rows


def test_all_inputs_regenerated_without_recovering_matrices(synthetic):
    report = CHECK["verify"](synthetic[0])
    assert report["input_sets_regenerated"] == report["receipts"] == 120
    assert report["matrix_digests_recorded"] == 1200
    assert report["matrices_reverified"] == 0


def test_corrupt_raw_receipts(synthetic):
    directory, *_ = synthetic
    file = directory / "results/rooms-80-5-0-symbolic-0.json"
    receipt = json.loads(file.read_bytes())
    for target, key, value in [
        (receipt, "run", "a" * 64),
        (receipt, "identity", ["rooms-80-5-0", "symbolic", False]),
        (receipt["records"][0], "seed", "0"),
        (receipt["records"][0], "bits", "0.44"),
        (receipt["records"][0], "replicate_sha256", "f" * 64),
        (receipt["records"][1], "sha256", "0" * 64),
        (receipt, "records", receipt["records"][:-1]),
    ]:
        old = target[key]
        target[key] = value
        atomic(file, receipt)
        with pytest.raises(ValueError, match="receipt disagrees"):
            CHECK["check_receipts"](*synthetic)
        target[key] = old
    file.unlink()
    with pytest.raises(ValueError, match="missing or unexpected"):
        CHECK["check_receipts"](*synthetic)
    atomic(file, receipt)
    atomic(file.with_suffix(".json.part"), receipt)
    with pytest.raises(ValueError, match="missing or unexpected"):
        CHECK["check_receipts"](*synthetic)


@pytest.mark.parametrize("file", ["manifest.json", "observations.csv"])
def test_edited_run_mirror_rejected(synthetic, file):
    with (synthetic[0] / file).open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="release SHA-256"):
        CHECK["check_receipts"](*synthetic)
