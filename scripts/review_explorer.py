"""Build the fixed development review. No training, live run or held-out outcomes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import runpy
from itertools import product
from pathlib import Path

from mirage import explorer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TRANSFER = runpy.run_path(str(ROOT / "scripts/summarize_transfer.py"))
CHECKSUMS = {
    "policies/robustness.csv": "4ae064937090c88f588204190cc05b2f3eabf784e85bbff78bdaa3a3980fdcd2",
    "calibration/scores.csv": "cde4d70aa061621366657df6062be27c2963061c6b55a7b4132d6954502ce530",
    "masked/summary.csv": "cc544fe88c61cb88956852b78c7095ef1ee9ae06d89a2715a615b05e0a5f4c8d",
    "transfer/observations.csv": "427a32d2ad43a8d93716960816781f5e0f1cd6431dc05f77f78651201a36648b",
    "pilot/worlds.json": "f61daf2f22dba9a128b18e2e16a2743bc1f1aeb94acd322162135acd65a204ef",
    "development/records.jsonl": "085e188b08b0858fd16e74b0b6440229e3643a882eab8a365ba7ab9e5aa4db01",
    "observability/worlds.csv": "54e70f70a49b48ef9b67c68efe594197c93dbaea97380022c3d86cbeded0b089",
    "observability/structure.csv": "542658b0f93d7615a816ec01320c6ff3655442c971070f28f7bf42139ab108fe",
    "observability/placement.csv": "4475ff768b9b22e3211e34232e3b71abd8ada55f059da99aaa44ff04108c484b",
    "observability/image_placement.csv": "7f9a9fb33ba6543d7410427c84092b7841d261ff08ee9a6a44a1882fbb12aa05",
}
OBSERVABILITY = ("worlds", "structure", "placement", "image_placement")
MOVEMENT = ("worlds", "summary", "reversals", "budgets")


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _read(root, path, manifest):
    raw = (root / path).read_bytes()
    sha = _digest(raw)
    if path in CHECKSUMS and CHECKSUMS[path] != sha:
        raise ValueError(f"fixed review file changed: {path}")
    manifest[path] = sha
    return raw.decode("utf-8")


def _movement(root, manifest):
    """Validate every observation and embed only reconstructed summaries."""
    raw = _read(root, "transfer/observations.csv", manifest)
    reader = csv.DictReader(io.StringIO(raw, newline=""))
    if len(reader.fieldnames or ()) != len(TRANSFER["COLUMNS"]):
        raise ValueError("duplicate or missing transfer header")
    ix = TRANSFER["validate"](reader)
    TRANSFER["regenerate_inputs"](ix)
    tables = TRANSFER["analyze"](ix)
    for name in MOVEMENT:
        path = f"transfer/{name}.csv"
        text = _read(root, path, manifest)
        expected = io.StringIO(newline="")
        writer = csv.DictWriter(
            expected, fieldnames=list(tables[name][0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(tables[name])
        if expected.getvalue() != text:
            raise ValueError(f"recomputed table differs: {path}")
    return {name: explorer._pack(tables[name]) for name in MOVEMENT}


def _observability(root, manifest, descriptions):
    """The pinned hashes cover the exact schema and all values."""
    tables = {}
    roster = {
        (w["name"], w["track"]): w for w in descriptions if w["split"] == "development"
    }
    for name in OBSERVABILITY:
        text = _read(root, f"observability/{name}.csv", manifest)
        rows = list(csv.DictReader(io.StringIO(text, newline="")))
        tracks = (None,) if "placement" in name else ("symbolic", "visual")
        horizons = {"worlds": (0, 1, 2, 4, 8, 16, 32), "structure": (None,)}.get(
            name, (1, 4)
        )
        expected = set(product(TRANSFER["WORLDS"], tracks, horizons))
        keys = {
            (r["world"], r.get("track"), int(r["horizon"]) if "horizon" in r else None)
            for r in rows
        }
        if keys != expected or len(rows) != len(expected):
            raise ValueError("observability roster mismatch")
        for row in rows:
            if (
                name == "structure"
                and row["world_sha256"] != roster[row["world"], row["track"]]["sha256"]
            ):
                raise ValueError("incompatible world digest")
            for k, v in row.items():
                if k not in {"world", "track", "family", "world_sha256"}:
                    row[k] = float(v)
        tables["known_" + name] = explorer._pack(rows)
    return tables


def build_snapshot(destination: Path, history: Path, *, preview: bool = False) -> None:
    """Opt into the fixed source-tree review. Do not merge another campaign."""
    if not preview:
        from tempfile import TemporaryDirectory

        verify = runpy.run_path(str(ROOT / "scripts/release_gate.py"))["verify"]
        verify()
    files: dict[str, str] = {}
    worlds = json.loads(_read(DATA, "pilot/worlds.json", files))
    locked = _read(DATA, "development/records.jsonl", files)
    records = [json.loads(line) for line in locked.splitlines()]
    if any(
        r["split"] != "development" or r["world"] != explorer._ROOM for r in records
    ):
        raise ValueError("unexpected result outside the development room")
    panels = _observability(DATA, files, worlds)
    panels.update(_movement(DATA, files))
    panels.update(
        explorer._rc4_panels(
            {path: _read(DATA, path, files) for path in explorer.RC4_FILES}
        )
    )

    def render(target):
        explorer._write_snapshot(
            target,
            worlds,
            records,
            history,
            review={"files": files, "tables": panels},
            require_history=not preview,
        )

    if preview:
        render(destination)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as temp:
            page = Path(temp) / destination.name
            render(page)
            verify(recalculate=False)
            page.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--history",
        type=Path,
        required=True,
        help="Extracted historical audit directory",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Mark unverified or incomplete history visibly",
    )
    args = parser.parse_args()
    build_snapshot(args.output, args.history, preview=args.preview)
    print(
        ("Preview" if args.preview else "Verified development explorer")
        + f" written to {args.output}"
    )
