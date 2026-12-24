#!/usr/bin/env python3
"""Rebuild both papers and the evidence-backed variables without template imports."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    from mirage.manuscript import experiment_tree, render

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=ROOT / "manuscript/evidence")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--results", type=Path, help="Preview a CSV or JSON Lines inventory"
    )
    source.add_argument(
        "--campaign",
        type=Path,
        help="Strictly verify the complete campaign including diagnostics before releasing held-out estimates",
    )
    parser.add_argument("--destination", type=Path, default=ROOT / "output")
    parser.add_argument("--inspect", choices=("E001", "E002", "E003"))
    args = parser.parse_args()
    rows = []
    verified = False
    if args.campaign:
        from mirage.validation import checked_read

        rows = checked_read(args.campaign, final=True)
        verified = True
    elif args.results:
        with args.results.open(encoding="utf-8", newline="") as stream:
            rows = (
                list(csv.DictReader(stream))
                if args.results.suffix == ".csv"
                else [json.loads(line) for line in stream if line.strip()]
            )
    if args.inspect:
        tree = experiment_tree(rows, args.history, verified=verified)
        node = next(x for x in tree["nodes"] if x["node_id"] == args.inspect)
        print(json.dumps(node, ensure_ascii=False, indent=2))
    else:
        render(ROOT, rows, args.history, args.destination, verified=verified)


if __name__ == "__main__":
    main()
