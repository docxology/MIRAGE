"""Analyze and verify the independent two-arm experiment. Run from MIRAGE RC3."""

import argparse
import csv
import hashlib
import math
import re
from itertools import product
from pathlib import Path
from statistics import fmean
from io import StringIO

ROOT = Path(__file__).resolve().parent
RAW = Path("data/transfer/observations.csv")
PIN = "427a32d2ad43a8d93716960816781f5e0f1cd6431dc05f77f78651201a36648b"
SEEDS = range(5)
TRACKS = ("symbolic", "visual")
HORIZONS = (65, 200)
METRICS = ("bits", "replicate_bits")
TOL = 1e-10


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def export(path, rows):
    f = StringIO()
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = f.getvalue().encode()
    if path.exists():
        require(
            path.read_bytes() == data, "archived summary differs from recomputation"
        )
    else:
        path.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT)
    folder = parser.parse_args().directory
    require(hashlib.sha256(RAW.read_bytes()).hexdigest() == PIN, "RC3 baseline")
    obs = {
        (r["world"], r["track"], int(r["seed"]), int(r["horizon"]), r["arm"]): r
        for r in load(RAW)
    }
    worlds = sorted({k[0] for k in obs})
    source = load(folder / "measurements.csv")
    panel = {
        (r["world"], r["track"], int(r["seed"]), int(r["horizon"])): r for r in source
    }
    require(
        len(panel) == len(source) == 240
        and set(panel) == set(product(worlds, TRACKS, SEEDS, HORIZONS)),
        "incomplete or duplicate panel",
    )
    records = []
    for key, row in panel.items():
        w, t, s, h = key
        ref = obs[*key, "logit"]
        for field in ("input_sha256", "probe_sha256", "replicate_sha256"):
            require(row[field] == ref[field], "input hash mismatch")
        for arm in ("logit", "post"):
            require(
                re.fullmatch("[a-f0-9]{64}", row[arm + "_sha256"]),
                "invalid endpoint hash",
            )
        n = int(row["rows"])
        require(
            n == int(ref["rows"]) == 96 * int(row["alphabet"]), "row dimension mismatch"
        )
        require(
            int(row["supported_parameters"]) % 1024 == 0
            and n * 32 <= int(row["supported_parameters"]) <= n * n / 3,
            "parameter dimension",
        )
        for field in ("step_error", "row_error", "max_filter_error"):
            require(0 <= float(row[field]) < TOL, "failed internal check")
        counts = [
            int(row[k])
            for k in ("post_limited_steps", "logit_limited_steps", "equal_steps")
        ]
        require(min(counts) >= 0 and sum(counts) == h, "invalid binding counts")
        target = float(row["target_tv"])
        require(0 < target <= h, "invalid movement")
        for arm in ("post", "logit"):
            require(
                abs(float(row["realized_" + arm]) - target) < TOL, "unmatched distance"
            )
            require(
                target - TOL <= float(row["requested_" + arm]) <= h + TOL,
                "requested path too small",
            )
            if h == 200:
                for field in (
                    arm + "_limited_steps",
                    "realized_" + arm,
                    "requested_" + arm,
                ):
                    require(
                        float(row[field]) >= float(panel[w, t, s, 65][field]),
                        "decreasing cumulative field",
                    )
        for m in METRICS:

            def gain(arm):
                return float(obs[*key, arm][m])

            pl = float(row["logit_" + m])
            pp = float(row["post_" + m])
            require(
                min(pl, pp) >= 0 and all(map(math.isfinite, (pl, pp))), "invalid loss"
            )
            free = 1000 * (gain("logit") - gain("post"))
            shared = 1000 * (gain("shared_logit") - gain("shared_post"))
            bilateral = 1000 * (pl - pp)
            logit_shift = 1000 * (gain("logit") - pl)
            post_shift = 1000 * (gain("post") - pp)
            require(
                abs(free + post_shift - logit_shift - bilateral) < TOL,
                "inconsistent shifts",
            )
            records.append(
                dict(
                    world=w,
                    track=t,
                    seed=s,
                    horizon=h,
                    metric=m,
                    free_mbit=free,
                    shared_mbit=shared,
                    bilateral_mbit=bilateral,
                    ordinary_gain_vs_free_mbit=logit_shift,
                    rescaled_gain_vs_free_mbit=post_shift,
                    ordinary_gain_vs_shared_mbit=1000 * (gain("shared_logit") - pl),
                    rescaled_gain_vs_shared_mbit=1000 * (gain("shared_post") - pp),
                    bilateral_path_tv=target,
                    shared_path_tv=float(obs[*key, "shared_logit"]["path_tv"]),
                    post_sets_min_share=counts[0] / h,
                )
            )
    out = []
    for t, h, m in product(TRACKS, HORIZONS, METRICS):
        for label in ("all", "rooms", "maze", "grids", "graph", *worlds):
            keep = [
                w
                for w in worlds
                if label == "all"
                or (label == "grids" and not w.startswith("graph"))
                or w.startswith(label)
            ]
            subset = [
                r
                for r in records
                if (r["track"], r["horizon"], r["metric"]) == (t, h, m)
                and r["world"] in keep
            ]
            require(len(subset) == 5 * len(keep), "missing case")
            rec = dict(
                track=t,
                horizon=h,
                metric=m,
                group=label,
                layouts=len(keep),
                cases=len(subset),
            )
            rec.update({k: fmean(r[k] for r in subset) for k in list(subset[0])[5:]})
            for cmp in ("free", "shared", "bilateral"):
                field = cmp + "_mbit"
                values = [r[field] for r in subset]
                means = [
                    fmean(r[field] for r in subset if r["world"] == w) for w in keep
                ]
                rec[cmp + "_winning_layouts"] = sum(x > TOL for x in means)
                rec[cmp + "_winning_seeds"] = sum(x > TOL for x in values)
                rec[cmp + "_tied_seeds"] = sum(abs(x) <= TOL for x in values)
                if cmp == "bilateral":
                    rec.update(
                        weakest_layout=min(means),
                        strongest_layout=max(means),
                        weakest_pair=min(values),
                        strongest_pair=max(values),
                    )
            rec.update(
                max_step_error=max(
                    float(panel[r["world"], t, r["seed"], h]["step_error"])
                    for r in subset
                ),
                max_filter_error=max(
                    float(panel[r["world"], t, r["seed"], h]["max_filter_error"])
                    for r in subset
                ),
            )
            out.append(rec)
    export(folder / "paired.csv", records)
    export(folder / "summary.csv", out)
    for r in out:
        if r["group"] in ("all", "grids", "graph"):
            print(
                r["track"],
                r["horizon"],
                r["metric"],
                r["group"],
                *[
                    round(r[k], 5)
                    for k in (
                        "free_mbit",
                        "shared_mbit",
                        "bilateral_mbit",
                        "bilateral_winning_layouts",
                        "bilateral_winning_seeds",
                        "ordinary_gain_vs_free_mbit",
                        "rescaled_gain_vs_free_mbit",
                        "post_sets_min_share",
                    )
                ],
            )
    print(
        "Worst step, row and filter errors",
        *[
            max(float(r[k]) for r in source)
            for k in ("step_error", "row_error", "max_filter_error")
        ],
    )


if __name__ == "__main__":
    main()
