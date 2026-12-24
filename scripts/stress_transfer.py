"""Enumerate balanced development subsets and joint veto outcomes, without refitting."""

import argparse
import csv
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path
from runpy import run_path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
STUDY = run_path(str(ROOT / "scripts/summarize_transfer.py"))
WORLDS, TRACKS, SEEDS = (STUDY[k] for k in ("WORLDS", "TRACKS", "SEEDS"))
WALKS = STUDY["LOSSES"]
CONTRASTS = (
    "free",
    "shared",
    "restore",
    "restore_sham",
    "shared_cost",
    "scaled_shift",
    "root",
    "veto",
)
sign = STUDY["sign"]


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load(directory):
    """Check every exported gain against the validated, complete observation panel."""
    obs = STUDY["validate"](read(directory / "observations.csv"))
    expected = STUDY["analyze"](obs)["seeds"]
    rows = read(directory / "seeds.csv")
    if len(rows) != len(expected):
        raise ValueError("incomplete transfer gains")
    grid = defaultdict(dict)
    for row, ref in zip(rows, expected, strict=True):
        if row != {k: str(v) for k, v in ref.items()}:
            raise ValueError(f"gain mismatch at {ref}")
        key = row["track"], int(row["horizon"]), row["metric"]
        point = row["world"], int(row["seed"])
        grid[key].setdefault(point, {})[row["contrast"]] = float(row["gain"])
    for cases in grid.values():
        for gains in cases.values():
            gains["scaled_shift"] = gains["shared_cost"] + gains["interaction"]
    return grid


def design():
    families = [
        tuple(w for w in WORLDS if w.startswith(family + "-"))
        for family in STUDY["FAMILIES"]
    ]
    for layouts, labels in product(product(*families), combinations(SEEDS, 3)):
        names = [w.rsplit("-", 1)[0] for w in layouts]
        name = "/".join(names) + "@" + "".join(map(str, labels))
        yield name, tuple(product(layouts, labels))


def range_row(scores, names):
    low, high = min(scores), max(scores)
    signs = list(map(sign, scores))
    return dict(
        panels=len(scores),
        wins=signs.count(1),
        ties=signs.count(0),
        losses=signs.count(-1),
        low=low,
        high=high,
        low_panel=names[scores.index(low)],
        high_panel=names[scores.index(high)],
    )


def veto_rows(grid):
    """Cross-tabulate all observed sign combinations, averaging before signing."""
    labels = {-1: "loss", 0: "tie", 1: "gain"}
    for track, walk, scope in product(TRACKS, WALKS, ("pair", "layout")):
        groups = [(s,) for s in SEEDS] if scope == "pair" else [tuple(SEEDS)]
        examples = defaultdict(list)
        for world, seeds in product(WORLDS, groups):
            pattern = tuple(
                labels[
                    sign(
                        fmean(
                            grid[track, 200, metric][world, seed]["veto"]
                            for seed in seeds
                        )
                    )
                ]
                for metric in ("fresh_mass", "accuracy", walk)
            )
            examples[pattern].append(
                world + (f"@{seeds[0]}" if scope == "pair" else "")
            )
        for (mass, acc, prediction), members in sorted(examples.items()):
            yield dict(
                track=track,
                walk=walk,
                scope=scope,
                mass=mass,
                accuracy=acc,
                prediction=prediction,
                count=len(members),
                total=len(groups) * len(WORLDS),
                witness=members[0],
            )


def analyze(grid):
    subsets = dict(design())
    names = list(subsets)
    panels, reversals, walks = [], [], []
    events = defaultdict(dict)
    for (track, horizon, metric), cases in grid.items():
        common = dict(track=track, horizon=horizon, metric=metric)
        scores = {}
        for contrast in CONTRASTS:
            vals = [
                fmean(cases[point][contrast] for point in points)
                for points in subsets.values()
            ]
            scores[contrast] = list(map(sign, vals))
            panels.append(
                dict(
                    **common,
                    contrast=contrast,
                    unit="mbit" if metric in WALKS else "pp",
                    **range_row(vals, names),
                )
            )
            if metric in WALKS:
                events[track, horizon, contrast][metric] = [
                    v > 0 for v in scores[contrast]
                ]
        states = list(zip(scores["free"], scores["shared"], strict=True))
        flags = [state == (-1, 1) for state in states]
        if metric in WALKS:
            events[track, horizon, "loss_to_gain"][metric] = flags
        reversals.append(
            dict(
                **common,
                panels=len(names),
                loss_to_gain=sum(flags),
                gain_to_loss=states.count((1, -1)),
                both_win=states.count((1, 1)),
                both_lose=states.count((-1, -1)),
                either_tie=sum(0 in state for state in states),
                both_shifts_negative=sum(
                    a == b == -1
                    for a, b in zip(
                        scores["shared_cost"], scores["scaled_shift"], strict=True
                    )
                ),
                reversal_panel=names[flags.index(True)] if any(flags) else "",
                other_panel=names[flags.index(False)] if not all(flags) else "",
            )
        )
    for (track, horizon, event), by_walk in events.items():
        pairs = list(zip(*(by_walk[w] for w in WALKS), strict=True))
        walks.append(
            dict(
                track=track,
                horizon=horizon,
                event=event,
                both=pairs.count((True, True)),
                primary_only=pairs.count((True, False)),
                second_only=pairs.count((False, True)),
                neither=pairs.count((False, False)),
            )
        )
    return dict(
        panels=panels, reversals=reversals, walks=walks, veto=list(veto_rows(grid))
    )


def export(destination):
    tables = analyze(load(ROOT / "data/transfer"))
    destination.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (destination / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    export(parser.parse_args().output)
