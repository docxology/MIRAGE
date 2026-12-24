"""Repeat the two diagnostic cases. This is a subset of the 2,000-update design."""

from argparse import ArgumentParser
from pathlib import Path

from mirage.campaign import read, run

CASES = (("original", "symbolic"), ("rooms-80-5-0", "visual"))
JOBS = tuple(
    "root logit root_matched post post_match post_unit post_shuffle post_shuffle_match "
    "eg em donor DDD RRR self coherent probes extra exchange gru transformer "
    "sqrt_signal_logit rate_pair_logit LL LR RL RR logit_matched gauge".split()
)


def main(directory: Path) -> None:
    for world, track in CASES:
        run(directory, 1, 2000, world, track, 0, only=JOBS)
    rows = read(directory)
    if len(rows) != 70:
        raise ValueError("The pilot needs a dedicated run directory")
    print(
        len(rows), "records,", sum(r["status"] != "complete" for r in rows), "failures"
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
