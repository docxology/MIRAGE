"""Probe the recovered room across both tracks, then exercise its entire first cell."""

import argparse
from pathlib import Path

from mirage.campaign import run

ARMS = tuple(
    "logit root root_matched post post_match post_unit post_shuffle post_shuffle_match "
    "gru transformer eg em probes extra exchange DDD RRR self coherent "
    "LL LR RL RR".split()
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    ap.add_argument("--complete-first", action="store_true")
    args = ap.parse_args()
    world = "rooms-80-5-0"
    run(args.directory, args.workers, world_filter=world, only=ARMS)
    if args.complete_first:
        run(
            args.directory,
            1,
            world_filter=world,
            track_filter="symbolic",
            seed_filter=0,
        )


if __name__ == "__main__":
    main()
