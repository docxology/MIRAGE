"""From MIRAGE root run python [location]/verify_policy.py [--batches].
Only the Python standard library is required for this results check."""

import argparse
import csv
import hashlib
import itertools
import math
from pathlib import Path
import statistics as st

target = Path(__file__).resolve().parent


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def check_panel(path, batches):
    original = Path("data/transfer/observations.csv")
    check(
        hashlib.sha256(original.read_bytes()).hexdigest()
        == "427a32d2ad43a8d93716960816781f5e0f1cd6431dc05f77f78651201a36648b",
        "incorrect release observations",
    )
    baseline = {
        (r["world"], r["track"], r["seed"], r["arm"]): r
        for r in read(original)
        if r["horizon"] == "65"
    }
    worlds = sorted({k[0] for k in baseline})
    tracks = ("symbolic", "visual")
    metrics = ("bits", "replicate_bits")
    seeds = "01234"
    panels = list(itertools.product(worlds, tracks, seeds, metrics))
    ix = {}
    for p in (
        ["policy.csv", "policy2.csv", "policy3.csv"] if batches else ["all_cases.csv"]
    ):
        for row in read(path / p):
            key = tuple(row[k] for k in ("world", "track", "seed", "metric"))
            check(key not in ix, "duplicate")
            ix[key] = row
    check(set(ix) == set(panels) and len(ix) == 240, "panel incomplete")
    for w, t, s, m in panels:
        row = ix[w, t, s, m]
        clean = {
            k: float(v)
            for k, v in row.items()
            if k not in ("world", "track", "seed", "metric")
        }
        check(all(math.isfinite(v) for v in clean.values()), "nonfinite measurements")
        for key in (
            "bind_logit",
            "bind_post",
            "bind_shuffle",
            "path_tv",
            "proportional_tv",
            "total_shortfall",
            "worst_step_error",
        ):
            check(
                row[key] == ix[w, t, s, "bits"][key], "duplicate measurement mismatch"
            )
        check(
            abs(sum(clean[k] for k in ("bind_logit", "bind_post", "bind_shuffle")) - 1)
            < 1e-12,
            "binder fractions",
        )
        check(
            clean["worst_step_error"] < 1e-10 and clean["total_shortfall"] < 1e-10,
            "unmatched case " + str((w, t, s)),
        )
        check(abs(clean["path_tv"] - clean["proportional_tv"]) < 1e-10, "path mismatch")
        err = max(
            abs(clean[k] - float(baseline[w, t, s, k][m]))
            for k in ("shared_logit", "shared_post", "shared_shuffle")
        )
        check(
            err < 1e-10 and err == clean["max_score_difference"],
            "released loss mismatch",
        )
        for k in ("shared_logit", "shared_post", "shared_shuffle"):
            check(
                abs(float(baseline[w, t, s, k]["path_tv"]) - clean["path_tv"]) < 1e-10,
                "released displacement mismatch",
            )
        for k in ("logit", "post"):
            check(
                clean["free_" + k] == float(baseline[w, t, s, k][m]),
                "free reference mismatch",
            )
        for k, a, b in [
            ("three_way_mbit", "shared_logit", "shared_post"),
            ("two_way_mbit", "two_way_logit", "two_way_post"),
            ("proportional_mbit", "proportional_logit", "shared_post"),
            ("allocation_gain_logit_mbit", "shared_logit", "proportional_logit"),
            ("baseline_cost_total_mbit", "shared_logit", "free_logit"),
        ]:
            check(
                abs(clean[k] - 1000 * (clean[a] - clean[b])) < 1e-10,
                "contrast mismatch",
            )
    ordered = [ix[k] for k in panels]
    if batches:
        write(path / "all_cases.csv", ordered)
    results = []
    for t, m in itertools.product(tracks, metrics):
        for label in ["all", "rooms", "maze", "graph", "grids", *worlds]:
            members = [
                w
                for w in worlds
                if label == "all"
                or label == "grids"
                and not w.startswith("graph")
                or w.startswith(label)
            ]
            records = [ix[w, t, s, m] for w, s in itertools.product(members, seeds)]

            def values(k, records=records):
                return [float(r[k]) for r in records]

            def per_world(k):
                return [
                    st.mean(float(ix[w, t, s, m][k]) for s in seeds) for w in members
                ]

            gain = values("proportional_mbit")
            original = values("three_way_mbit")
            dif = [abs(x - y) for x, y in zip(original, values("two_way_mbit"))]
            world_gains = per_world("proportional_mbit")
            record = dict(
                track=t, metric=m, group=label, layouts=len(members), cases=len(records)
            )
            for k in [
                "three_way_mbit",
                "two_way_mbit",
                "proportional_mbit",
                "allocation_gain_logit_mbit",
                "baseline_cost_total_mbit",
                "bind_logit",
                "bind_post",
                "bind_shuffle",
            ]:
                record[k] = st.mean(values(k))
            record.update(
                three_way_wins=sum(x > 1e-10 for x in original),
                proportional_wins=sum(x > 1e-10 for x in gain),
                proportional_ties=sum(abs(x) <= 1e-10 for x in gain),
                winning_worlds=sum(x > 1e-10 for x in world_gains),
                world_min=min(world_gains),
                world_max=max(world_gains),
                pair_min=min(gain),
                pair_max=max(gain),
                max_two_vs_three_mbit=max(dif),
                max_step_error=max(values("worst_step_error")),
                max_score_error=max(values("max_score_difference")),
            )
            results.append(record)
    if batches or not (path / "by_group.csv").exists():
        write(path / "by_group.csv", results)
    else:
        archived = read(path / "by_group.csv")
        check(len(archived) == len(results), "summary incomplete")
        for old, new in zip(archived, results):
            for k, x in new.items():
                check(
                    old[k] == str(x)
                    if isinstance(x, str)
                    else abs(float(old[k]) - x) < 1e-10,
                    "summary mismatch " + k,
                )
    for r in results:
        if r["group"] in ["grids", "graph", "all"]:
            print(
                r["track"],
                r["metric"],
                r["group"],
                *[
                    round(r[k], 5)
                    for k in [
                        "three_way_mbit",
                        "proportional_mbit",
                        "allocation_gain_logit_mbit",
                        "winning_worlds",
                        "proportional_wins",
                        "max_two_vs_three_mbit",
                    ]
                ],
            )
    print(
        "Maximum movement and prediction errors",
        max(r["max_step_error"] for r in results),
        max(r["max_score_error"] for r in results),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--batches",
        action="store_true",
        help="Read separate batches and write the combined panel and group summaries.",
    )
    p.add_argument("--path", type=Path, default=target, help="Location of audit CSVs")
    args = p.parse_args()
    check_panel(args.path, args.batches)
