"""Compare frozen checkpoints and the repaired reader without modifying either run."""

import argparse
import csv
import gzip
import hashlib
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from mirage.diagnostics import exchanges
from mirage.engine import build, fingerprint


def replay(original: Path, destination: Path) -> None:
    source = original / "cells/symbolic/rooms-80-5-0/0/scratch"
    old = (source / "0/exchange.csv").read_bytes()
    prefix = list(csv.DictReader(old.decode().splitlines()))
    if len(prefix) != 6:
        raise ValueError("expected the preserved six-row prefix")
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as run:
        tmp = Path(run)
        target = tmp / "0"
        for arm in ("logit", "root_matched"):
            shutil.copytree(source / "0" / arm, target / arm)
        exe = build(tmp / "build", 5, 2000)[0]

        def check(name: str, success: bool = True) -> None:
            r = subprocess.run(
                [exe, source, tmp, "0", name, name, "25"],
                timeout=240,
                text=True,
                capture_output=True,
            )
            if r.returncode != int(not success) or (
                not success and r.stderr.strip() != "root rates"
            ):
                raise RuntimeError(
                    f"unexpected exit from {name}: {r.returncode} {r.stderr[:200]}"
                )

        check("exchange")
        log = (target / "exchange.csv").read_bytes()
        (tmp / "exchange.csv.gz").write_bytes(gzip.compress(log, mtime=0))
        rows = exchanges(tmp / "exchange.csv.gz")
        if not all(
            all(record[k] == r[k] for k in record) for record, r in zip(prefix, rows)
        ):
            raise ValueError("the earlier measured rows changed")
        if rows[6]["status"] != "no_feasible_swap" or rows[6]["pairs"] != "240":
            raise ValueError("unexpected failure boundary")
        rates = target / "root_matched/steps.csv"
        lines = rates.read_text().splitlines()
        for rate in ("0", "-1", "nan", "1oops"):
            fields = lines[12].split(",")
            fields[2] = rate
            lines[12] = ",".join(fields)
            rates.write_text("\n".join(lines) + "\n")
            check("extra", rate == "0")
        rates.write_text("\n".join(lines[:6]) + "\n")
        check("extra", False)
        evidence = {
            "engine": fingerprint(),
            "unchanged_prefix": len(prefix),
            "exchange_status": dict(Counter(r["status"] for r in rows)),
            "accepted_rate": ["0"],
            "rejected_rates": ["-1", "nan", "1oops", "truncated"],
            "original_sha256": hashlib.sha256(old).hexdigest(),
            "recovered_sha256": hashlib.sha256(log).hexdigest(),
        }
        (destination / "original-prefix.csv").write_bytes(old)
        (destination / "recovered.csv").write_bytes(log)
        (destination / "receipt.json").write_text(
            json.dumps(evidence, indent=2, sort_keys=True) + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    replay(args.original, args.destination)
