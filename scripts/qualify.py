"""Archive a complete, independently verified RC4 run. Never exports partial outcomes."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mirage.progress import inspect, outcome_counts
from mirage.validation import checked_read
from mirage.engine import atomic


def reconcile(rows: list[dict], state: dict) -> None:
    """The 1,300 expected neural primaries belong to the 77,350 slots."""
    counts = outcome_counts(rows)
    if (
        len(rows) != 77350
        or any(state.get(k) != v for k, v in counts.items())
        or counts["failure_slots"]
        != sum(r["status"] == "numerical_failure" for r in rows)
    ):
        raise ValueError("slot inventory mismatch")
    for arm, ledger in counts["masked_supplements"]["by_arm"].items():
        if (
            ledger["primary"] != 650
            or ledger["absent"]
            or ledger["eligible"] != ledger["completed"] + ledger["failed"]
            or ledger["eligible"] + ledger["unavailable"] != 650
        ):
            raise ValueError(f"unreconciled {arm} masked supplements")


def qualify(run: Path, destination: Path):
    state = inspect(run)
    if state["controller_lock"] or state["active_case_locks"]:
        raise ValueError("wait for controller and workers to finish")
    if (
        state["incomplete_journal_tail"]
        or state["cells_with_receipts"] != 650
        or state["terminal_slots"] != 77350
    ):
        raise ValueError("unreconciled run")
    rows = checked_read(run, final=True)
    reconcile(rows, state)
    initial = sorted((run / "cells").glob("*/*/*/initial.f64.gz"))
    if len(initial) != 650:
        raise ValueError("incomplete initial matrix inventory")
    destination.mkdir(parents=True, exist_ok=True)
    report = {"verification": "complete", "state": state, "files": {}}
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        for key in ("campaign", "endpoints"):
            sums = {}
            file = Path(tmp) / (key + ".zip")
            with zipfile.ZipFile(
                file, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=3
            ) as z:
                payloads = [
                    run / x
                    for x in [
                        "worlds.json",
                        "encoder.npz",
                        "protocol.json",
                        "protocol.sha256",
                        "progress.jsonl",
                    ]
                ]
                payloads += sorted((run / "cells").glob("*/*/*/*.json"))
                if key == "campaign":
                    payloads += sorted((run / "cells").glob("*/*/*/*.csv.gz"))
                    payloads += initial
                for p in payloads:
                    name = p.relative_to(run).as_posix()
                    data = p.read_bytes()
                    z.writestr(name, data)
                    sums[name] = hashlib.sha256(data).hexdigest()
                z.writestr(
                    "SHA256SUMS",
                    "".join(f"{v}  {k}\n" for k, v in sorted(sums.items())),
                )
            with zipfile.ZipFile(file) as z:
                if z.testzip() or any(
                    hashlib.sha256(z.read(k)).hexdigest() != v for k, v in sums.items()
                ):
                    raise ValueError("archive verification failed")
            with file.open("rb") as f:
                report["files"][file.name] = hashlib.file_digest(
                    f, "sha256"
                ).hexdigest()
        if inspect(run) != state:
            raise ValueError("campaign changed while packaging")
        for key in report["files"]:
            (Path(tmp) / key).replace(destination / key)
    atomic(destination / "verification.json", report)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("destination", type=Path)
    opts = ap.parse_args()
    qualify(opts.run, opts.destination)
