"""Launch or inspect the locked research matrix without installing the reporting stack."""

import argparse
import json
import os
from pathlib import Path
import sys

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    from mirage.campaign import run, freeze, nonnegative_limit

    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("freeze", "smoke", "run", "status", "verify"))
    ap.add_argument("directory", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument(
        "--limit",
        type=nonnegative_limit,
        default=0,
        help="maximum pending cases, 0 is unlimited",
    )
    ap.add_argument(
        "--dry-run", action="store_true", help="preview the run without writing"
    )
    args = ap.parse_args()
    if args.command != "run" and (args.limit or args.dry_run):
        ap.error("--limit and --dry-run apply to run only")
    root = args.directory.resolve()
    if args.dry_run:
        print(json.dumps(run(root, args.workers, limit=args.limit, dry_run=True)))
        return
    if args.command == "status":
        from mirage.progress import inspect

        print(json.dumps(inspect(root)))
        return
    if args.command == "smoke":
        run(root, min(2, args.workers), 4, world_filter="rooms-80-5-0", seed_filter=0)
    if args.command == "freeze":
        freeze(root, 2000)
    if args.command == "run":
        run(root, args.workers, limit=args.limit)
    protocol = json.loads((root / "protocol.json").read_text())
    if args.command == "verify":
        from mirage.validation import checked_read

        rows = checked_read(root, final=True)
        print("Verified records", len(rows))
    print(
        json.dumps(
            dict(
                engine=protocol["engine"],
                steps=protocol["steps"],
                expected=protocol["expected_slots"],
                cells_completed=sum(1 for _ in root.glob("cells/*/*/*/complete.json")),
                groups_saved=sum(1 for _ in root.glob("cells/*/*/*/*-*.json")),
            )
        )
    )


if __name__ == "__main__":
    main()
