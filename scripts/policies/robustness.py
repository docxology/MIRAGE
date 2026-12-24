"""Paired, layout-level sensitivity for policy and horizon effects."""

import argparse
from collections import defaultdict
from pathlib import Path
import csv
from statistics import mean, median

if not __debug__:
    raise RuntimeError(
        "Run without Python optimization so scientific checks remain enabled."
    )


ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("directory", type=Path)
ap.add_argument("destination", type=Path)
args = ap.parse_args()


def read(file):
    with (args.directory / file).open() as f:
        return list(csv.DictReader(f))


def in_group(track, group, row):
    family = row["world"].split("-")[0]
    return track == row["track"] and (
        group == "all"
        or family == group
        or (group == "grids" and family in ("rooms", "maze"))
    )


A = read("allocation/all_cases.csv")
B = read("bilateral/paired.csv")
result = []
for track in ("symbolic", "visual"):
    for group in ("rooms", "maze", "grids", "graph", "all"):
        for walk in sorted(set(r["metric"] for r in A)):

            def key(r):
                return r["world"], r["seed"]

            a = {
                key(r): r
                for r in A
                if in_group(track, group, r) and r["metric"] == walk
            }
            b = [
                {
                    key(r): r
                    for r in B
                    if in_group(track, group, r)
                    and r["horizon"] == h
                    and r["metric"] == walk
                }
                for h in ("65", "200")
            ]
            assert a.keys() == b[0].keys() == b[1].keys()
            measures = defaultdict(lambda: defaultdict(list))
            for k, r in a.items():
                fixed = float(r["three_way_mbit"])
                prop = float(r["proportional_mbit"])
                x, y = [float(records[k]["bilateral_mbit"]) for records in b]
                for label, gain in [
                    ("three_way", fixed),
                    ("proportional", prop),
                    ("allocation_shift", prop - fixed),
                    ("bilateral_65", x),
                    ("bilateral_200", y),
                    ("horizon_shift", y - x),
                ]:
                    measures[label][k[0]].append(gain)
            for label, groups in measures.items():
                assert all(len(v) == 5 for v in groups.values())
                z = [mean(groups[k]) for k in sorted(groups)]
                omit = [mean(z[:i] + z[i + 1 :]) for i in range(len(z))]
                result.append(
                    dict(
                        track=track,
                        group=group,
                        walk=walk,
                        contrast=label,
                        layouts=len(z),
                        positive_layouts=sum(v > 0 for v in z),
                        mean_mbit=mean(z),
                        median_mbit=median(z),
                        min_mbit=min(z),
                        max_mbit=max(z),
                        omit_min_mbit=min(omit),
                        omit_max_mbit=max(omit),
                    )
                )
with args.destination.open("w") as out:
    writer = csv.DictWriter(out, list(result[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)
