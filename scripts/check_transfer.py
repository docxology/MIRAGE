"""Verify a transfer release against its external run directory, without training.

Reconstruct the original atomic JSON receipts from the pinned CSV and manifest.
This checks the recorded endpoint digests only. The driver discarded the matrices.
"""

import argparse
import csv
import hashlib
import io
import json
import math
from itertools import product
from pathlib import Path
from runpy import run_path

from mirage.dataset import digest
from mirage.engine import fingerprint

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "data/transfer"
DIRECTION = ROOT / "data/direction"
SUMMARY = run_path(str(ROOT / "scripts/summarize_transfer.py"))
MANIFEST = "50ad7dd14d9b7f25050e61a4f5774b8aeda41250cf68ed2bfd3a3fcf1635d050"
OBSERVATIONS = "427a32d2ad43a8d93716960816781f5e0f1cd6431dc05f77f78651201a36648b"
OVERLAP_ARMS = {"logit": "logit", "post": "post", "shuffle": "post_shuffle"}


def pinned(path, expected):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"{path} differs from the release SHA-256")
    return payload


def protocol():
    manifest = json.loads(pinned(RELEASE / "manifest.json", MANIFEST))
    expected = dict(
        driver="16a4cd536691268a4089c89ac426ee6ac4bb1f3d8e553a9316e2cd66a5ffbca2",
        kernel=digest(ROOT / "scripts/transfer.cpp"),
        engine="82fefa3e765c7f585141c1a3ccbde89176aed387a41137bc4e35c89f1fd231d9",
        encoder=digest(RELEASE / "encoder.npz"),
        schedule=2000,
        horizons=[65, 200],
        roster=[
            list(i)
            for i in product(SUMMARY["WORLDS"], SUMMARY["TRACKS"], SUMMARY["SEEDS"])
        ],
    )
    for key, value in expected.items():
        if manifest[key] != value:
            raise ValueError(f"release manifest disagrees with {key}")
    # The driver hashes the default JSON serialization, then stores compact JSON.
    run = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    return manifest["roster"], run


def panel():
    data = pinned(RELEASE / "observations.csv", OBSERVATIONS)
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8"), newline="")))
    return rows, SUMMARY["validate"](rows)


def receipt_bytes(identity, run, rows):
    """Reverse transfer.py's DictWriter using the driver's exact JSON field types."""
    records = []
    for row in rows:
        if [row["world"], row["track"], int(row["seed"])] != identity:
            raise ValueError(f"incorrect observation grouping for {identity}")
        record = {k: v for k, v in row.items() if v != ""}
        record["seed"] = int(record["seed"])
        if row["horizon"] == "200":
            for key in SUMMARY["MAP_SCORES"]:
                record[key] = float(record[key])
        records.append(record)
    obj = dict(identity=identity, run=run, records=records)
    return (
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def check_receipts(directory, roster, run, rows):
    pinned(directory / "manifest.json", MANIFEST)
    pinned(directory / "observations.csv", OBSERVATIONS)
    results = directory / "results"
    files = [results / f"{w}-{t}-{s}.json" for w, t, s in roster]
    if set(files) != set(results.iterdir()):
        raise ValueError("missing or unexpected files in results")
    width = len(SUMMARY["ARMS"]) * len(SUMMARY["HORIZONS"])
    if len(rows) != width * len(files):
        raise ValueError("incomplete observation export")
    for i, (path, identity) in enumerate(zip(files, roster, strict=True)):
        batch = rows[i * width : (i + 1) * width]
        if not path.is_file() or path.read_bytes() != receipt_bytes(
            identity, run, batch
        ):
            raise ValueError(
                f"{path.name}: receipt disagrees with release manifest or observations"
            )


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def overlaps(index, direction=DIRECTION):
    """Pair the 30 distinct step-zero trajectories, checking both teacher copies."""
    cases = set(product(SUMMARY["TRACKS"], SUMMARY["SEEDS"], ("logit", "post")))
    origin = SUMMARY["ORIGIN"]
    for row in read_csv(direction / "teachers.csv"):
        track, seed, teacher = row["track"], int(row["seed"]), row["teacher"]
        ref = index[origin, track, seed, 65, teacher]
        if any(row[k] != ref[k] for k in ("input_sha256", "probe_sha256")):
            raise ValueError("direction training or probe digest mismatch")
        cases.remove((track, seed, teacher))
    if cases:
        raise ValueError("missing direction teacher")

    paired = {}
    for row in read_csv(direction / "repeated.csv"):
        if (row["step"], row["budget"], row["horizon"]) != ("0", "free", "65"):
            continue
        if row["arm"] == "pulse":
            continue  # This arm switches treatment after its first update.
        key = row["track"], int(row["seed"]), OVERLAP_ARMS[row["arm"]]
        by_teacher = paired.setdefault(key, {})
        if row["teacher"] in by_teacher:
            raise ValueError(f"duplicate repeated observation {key}")
        by_teacher[row["teacher"]] = float(row["loss"]), float(row["path_tv"])

    expected = set(product(SUMMARY["TRACKS"], SUMMARY["SEEDS"], OVERLAP_ARMS.values()))
    if paired.keys() != expected:
        raise ValueError("incomplete repeated overlap")
    errors = []
    for (track, seed, arm), copies in paired.items():
        if copies.keys() != {"logit", "post"} or copies["logit"] != copies["post"]:
            raise ValueError("missing or inconsistent step-zero teacher copies")
        ref = index[origin, track, seed, 65, arm]
        loss, tv = copies["logit"]
        delta = abs(loss - ref["bits"]), abs(tv - ref["path_tv"])
        if not all(math.isfinite(v) and v <= 1e-12 for v in delta):
            raise ValueError(f"repeated overlap disagreement: {track} {seed} {arm}")
        errors.append(delta)
    return dict(
        trajectories=len(errors),
        max_abs_bits=max(x for x, _ in errors),
        max_abs_path_tv=max(y for _, y in errors),
    )


def check_new(directory, export):
    """A current reproduction binds a new driver and engine to the locked reference."""
    meta = json.loads((directory / "manifest.json").read_text())
    reference = json.loads(pinned(RELEASE / "manifest.json", MANIFEST))
    expected = dict(
        reference, driver=digest(ROOT / "scripts/transfer.py"), engine=fingerprint()
    )
    from mirage.validation import EARLY_RC4

    if meta not in (expected, dict(expected, engine=EARLY_RC4)):
        raise ValueError(
            "new transfer run requires the reference CPU, compiler, NumPy and current engine or RC4 development engine"
        )
    roster, _ = protocol()
    run = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    pinned(export, OBSERVATIONS)
    rows, ix = panel()
    results = directory / "results"
    if {p.name for p in results.iterdir()} != {
        f"{w}-{t}-{s}.json" for w, t, s in roster
    }:
        raise ValueError("unexpected transfer receipt inventory")
    for j, identity in enumerate(roster):
        w, t, s = identity
        key = f"{w}-{t}-{s}"
        f = results / (key + ".json")
        batch = rows[j * 20 : (j + 1) * 20]
        if f.is_symlink() or f.read_bytes() != receipt_bytes(identity, run, batch):
            raise ValueError("receipt disagrees with independent observations")
        for r in batch:
            if r["horizon"] == "200":
                path = directory / "endpoints" / key / (r["arm"] + ".bin")
                if path.is_symlink() or digest(path) != r["sha256"]:
                    raise ValueError("matrix digest changed")
    SUMMARY["regenerate_inputs"](ix)
    return dict(
        manifest_sha256=digest(directory / "manifest.json"),
        run_sha256=run,
        observations_sha256=OBSERVATIONS,
        receipts=len(roster),
        observations=len(ix),
        input_sets_regenerated=len(roster),
        repeated=overlaps(ix),
        matrix_digests_recorded=1200,
        matrices_reverified=1200,
    )


def verify(directory):
    if (directory / "endpoints").is_dir():
        return check_new(directory, directory / "observations.csv")
    roster, run = protocol()
    rows, index = panel()
    check_receipts(directory, roster, run, rows)
    matched = overlaps(index)
    # Regenerate the training and both probe streams in a temporary directory.
    # validate() already binds every arm and horizon to the same case inputs.
    SUMMARY["regenerate_inputs"](index)
    return dict(
        manifest_sha256=MANIFEST,
        run_sha256=run,
        observations_sha256=OBSERVATIONS,
        receipts=len(roster),
        observations=len(index),
        input_sets_regenerated=len(roster),
        repeated=matched,
        matrix_digests_recorded=sum(bool(row["sha256"]) for row in rows),
        matrices_reverified=0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="unpacked transfer run containing results/"
    )
    args = parser.parse_args()
    try:
        report = verify(args.directory)
    except (OSError, ValueError, KeyError, csv.Error) as err:
        parser.error(str(err))
    print(json.dumps(report, sort_keys=True, indent=2))
