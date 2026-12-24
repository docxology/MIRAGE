"""Explore finite direction effects on two all-logit paths in a development room."""

import argparse
import csv
import os
import platform
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean

from mirage.dataset import digest, prepare
from mirage.engine import HERE
from mirage.environments import Encoder, generate
from mirage.validation import checked_read

TRACKS = ("symbolic", "visual")
TEACHERS = ("logit", "post")
ARMS = (
    "logit",
    "post",
    "post_shuffle",
    "root_native",
    "root_match",
    "root_half",
    "root_double",
)
TIMES = (0, 10, 50, 200, 500, 1000, 1500)
WORLD = "rooms-80-5-0"


def contrasts(rows):
    index = {
        (r["track"], r["teacher"], int(r["seed"]), int(r["step"]), r["arm"]): r
        for r in rows
    }
    if len(index) != len(rows) or set(index) != set(
        product(TRACKS, TEACHERS, range(5), TIMES, ARMS)
    ):
        raise ValueError("incomplete or duplicated probe grid")
    seeds, summary = [], []
    for track, teacher, arm in product(TRACKS, TEACHERS, ARMS[1:]):
        group = []
        for seed in range(5):
            x = dict(track=track, teacher=teacher, arm=arm, seed=seed)
            for outcome in ["loss1", "loss17"]:
                diffs = []
                for t in TIMES:
                    ref = index[track, teacher, seed, t, "logit"]
                    a = index[track, teacher, seed, t, arm]
                    for row in (a, ref):
                        if not (
                            row["before"] == ref["before"]
                            and row["common_tv"] == ref["common_tv"]
                            and 0 < float(row["common_tv"]) <= 1
                            and 0 <= float(row["max_row_error"]) < 1e-10
                        ):
                            raise ValueError("unmatched comparison")
                    delta = 1000 * (float(ref[outcome]) - float(a[outcome]))
                    if not isfinite(delta):
                        raise ValueError("non-finite loss")
                    diffs.append(delta)
                x[outcome + "_gain"] = mean(diffs)
                x[outcome + "_wins"] = sum(d > 0 for d in diffs)
            seeds.append(x)
            group.append(x)
        y = dict(track=track, teacher=teacher, arm=arm)
        for key in ["loss1", "loss17"]:
            values = [x[key + "_gain"] for x in group]
            y[key + "_gain"] = mean(values)
            y[key + "_positive_seeds"] = sum(v > 0 for v in values)
            y[key + "_positive_probes"] = sum(x[key + "_wins"] for x in group)
        summary.append(y)
    return seeds, summary


BOUNDARY = (
    "logit",
    "native_raw",
    "native_guard",
    "native_veto",
    "match_raw",
    "match_guard",
    "match_veto",
)
DOSES = ("logit", "pulse", "post", "shuffle")
BUDGETS = ("free", "common")
HORIZONS = (1, 17, 65)


def extra_checks(tables):
    """Check the intervention grids and summarize paired differences by seed."""
    b = {
        (r["track"], r["teacher"], int(r["seed"]), int(r["step"]), r["arm"]): r
        for r in tables["boundary"]
    }
    d = {
        (
            r["track"],
            r["teacher"],
            int(r["seed"]),
            int(r["step"]),
            r["budget"],
            r["arm"],
            int(r["horizon"]),
        ): r
        for r in tables["repeated"]
    }
    factors = (TRACKS, TEACHERS, range(5), TIMES)
    for data, name, axes in (
        (b, "boundary", (BOUNDARY,)),
        (d, "repeated", (BUDGETS, DOSES, HORIZONS)),
    ):
        if len(data) != len(tables[name]) or set(data) != set(product(*factors, *axes)):
            raise ValueError("invalid " + name + " grid")
    for prefix in product(*factors):
        for arm in BOUNDARY:
            row = b[*prefix, arm]
            if (
                not 0 < float(row["common_tv"]) <= 1
                or row["common_tv"] != b[*prefix, "logit"]["common_tv"]
                or not 0 <= float(row["max_row_error"]) < 1e-10
                or any(not isfinite(float(row[k])) for k in ("loss1", "loss17"))
            ):
                raise ValueError("invalid boundary measurement")
        for budget in BUDGETS:
            if (
                d[*prefix, budget, "post", 1]["loss"]
                != d[*prefix, budget, "pulse", 1]["loss"]
            ):
                raise ValueError("inconsistent first dose")
            for arm in DOSES:
                prior = 0.0
                for h in HORIZONS:
                    row = d[*prefix, budget, arm, h]
                    if (
                        not isfinite(float(row["loss"]))
                        or not prior < float(row["path_tv"]) <= h
                    ):
                        raise ValueError("invalid dose outcome")
                    prior = float(row["path_tv"])
                    if budget == "common":
                        if (
                            row["path_tv"] != d[*prefix, budget, "logit", h]["path_tv"]
                            or not 0 <= float(row["max_row_error"]) < 1e-10
                        ):
                            raise ValueError("shared path mismatch")
                    elif row["max_row_error"] != "":
                        raise ValueError("unexpected matching statistic")
    # A teacher effect cannot exist before the first step.
    for ix in (b, d):
        for key, r in ix.items():
            if key[3] == 0:
                other = ix[key[0], "post", *key[2:]]
                if any(r[k] != other[k] for k in r if k != "teacher"):
                    raise ValueError("time-zero mismatch")
    estimates = []
    for track, teacher in product(TRACKS, TEACHERS):

        def effect(panel, budget, arm, ref, h):
            gains = []
            for seed in range(5):
                terms = []
                for t in TIMES:

                    def outcome(a):
                        idx = (track, teacher, seed, t)
                        if panel == "boundary":
                            return float(b[*idx, a][f"loss{h}"])
                        return float(d[*idx, budget, a, h]["loss"])

                    terms.append(1000 * (outcome(ref) - outcome(arm)))
                gains.append(mean(terms))
            estimates.append(
                dict(
                    track=track,
                    teacher=teacher,
                    panel=panel,
                    budget=budget,
                    arm=arm,
                    reference=ref,
                    horizon=h,
                    gain=mean(gains),
                    positive_seeds=sum(v > 0 for v in gains),
                    low=min(gains),
                    high=max(gains),
                )
            )

        for h in (1, 17):
            for arm in BOUNDARY[1:]:
                effect("boundary", "common", arm, "logit", h)
                if not arm.endswith("_raw"):
                    effect("boundary", "common", arm, arm.split("_")[0] + "_raw", h)
        for budget, h in product(BUDGETS, HORIZONS):
            for arm, ref in (
                ("pulse", "logit"),
                ("post", "logit"),
                ("shuffle", "logit"),
                ("post", "pulse"),
                ("post", "shuffle"),
            ):
                effect("repeated", budget, arm, ref, h)
    return estimates


def temporal(rows):
    ix = {
        (r["track"], r["teacher"], int(r["seed"]), int(r["step"]), r["arm"]): r
        for r in rows
    }
    effects = []
    for track, teacher, arm in product(TRACKS, TEACHERS, ARMS[1:]):
        for label, steps in [(str(t), (t,)) for t in TIMES] + [
            ("all", TIMES),
            ("exclude_initial", TIMES[1:]),
            ("late", TIMES[3:]),
        ]:
            result = dict(track=track, teacher=teacher, arm=arm, window=label)
            for field in ("loss1", "loss17"):
                gains = []
                for seed in range(5):

                    def change(t):
                        ref = ix[track, teacher, seed, t, "logit"]
                        row = ix[track, teacher, seed, t, arm]
                        return 1000 * (float(ref[field]) - float(row[field]))

                    gains.append(mean(map(change, steps)))
                result[field + "_gain"] = mean(gains)
                result[field + "_positive_seeds"] = sum(v > 0 for v in gains)
            effects.append(result)
    return effects


def decompose(tables):
    """Average marginal gains over the six orders of three changes at one state."""
    from itertools import permutations

    arms = tuple("".join(x) for x in product("LP", repeat=3))
    rows = tables["factorial"]
    ix = {
        (r["track"], r["teacher"], int(r["seed"]), int(r["step"]), r["arm"]): r
        for r in rows
    }
    keys = list(product(TRACKS, TEACHERS, range(5), TIMES))
    if len(ix) != len(rows) or set(ix) != {(*k, a) for k in keys for a in arms}:
        raise ValueError("invalid factorial grid")
    direct = {
        (r["track"], r["teacher"], int(r["seed"]), int(r["step"]), r["arm"]): float(
            r["loss"]
        )
        for r in tables["repeated"]
        if r["budget"] == "free" and r["horizon"] == "1"
    }
    effects = []
    for key in keys:
        for a in arms:
            r = ix[*key, a]
            ref = ix[*key, a[0] + "LL"]
            if any(r[k] != ref[k] for k in ("requested_tv", "realized_tv")) or not (
                0 < float(r["realized_tv"]) <= float(r["requested_tv"]) <= 1
                and 0 <= float(r["max_row_error"]) < 1e-10
                and 0 <= float(r["allocation_error"]) <= 1
                and -1e-10 <= float(r["skipped_share"]) <= 1
            ):
                raise ValueError("invalid budget")
        for h in (1, 17):
            loss = {a: float(ix[*key, a][f"loss{h}"]) for a in arms}
            if not all(map(isfinite, loss.values())):
                raise ValueError("nonfinite outcome")
            delta = [0.0, 0.0, 0.0]
            for order in permutations(range(3)):
                source = "LLL"
                for k in order:
                    target = source[:k] + "P" + source[k + 1 :]
                    delta[k] += 1000 * (loss[source] - loss[target]) / 6
                    source = target
            joint = 1000 * (loss["LLL"] - loss["PPP"])
            if abs(sum(delta) - joint) > 1e-10:
                raise ValueError("factorization error")
            native = (
                1000 * (direct[*key, "logit"] - direct[*key, "post"])
                if h == 1
                else None
            )
            effects.append(
                dict(
                    track=key[0],
                    teacher=key[1],
                    seed=key[2],
                    step=key[3],
                    horizon=h,
                    amount=delta[0],
                    allocation=delta[1],
                    direction=delta[2],
                    joint=joint,
                    free_gain=native,
                    free_minus_joint=None if native is None else native - joint,
                )
            )
    return effects


def capacity_sensitivity(rows, effects):
    """Restrict to checkpoints with unchanged proportional allocations for every arm."""

    def key(r):
        return r["track"], r["teacher"], int(r["seed"]), int(r["step"])

    limited = {
        key(r)
        for r in rows
        if float(r["allocation_error"]) > 1e-10
        or float(r["skipped_share"]) > 1e-10
        or r["requested_tv"] != r["realized_tv"]
    }
    estimates = []
    for track, path, h in product(TRACKS, TEACHERS, (1, 17)):
        group = [
            r
            for r in effects
            if r["track"] == track
            and r["teacher"] == path
            and int(r["horizon"]) == h
            and key(r) not in limited
        ]
        stats = dict(
            track=track,
            teacher=path,
            horizon=h,
            states=len(group),
            represented_seeds=len({r["seed"] for r in group}),
        )
        for column in ("amount", "allocation", "direction", "joint"):
            stats[column] = mean(float(r[column]) for r in group) if group else None
        estimates.append(stats)
    return estimates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    records = checked_read(args.directory)
    base = {
        (r["track"], r["seed"], r["arm"]): r
        for r in records
        if r["world"] == WORLD
        and r["arm"] in TEACHERS
        and r["study"] in ("mechanism", "prospective")
        and r["updates"] == 2000
    }
    if len(base) != 20:
        raise ValueError("missing teacher endpoints")
    world = generate()[5]
    if world.name != WORLD or world.split != "development":
        raise ValueError("world drift")
    worlds = {
        "symbolic": world,
        "visual": Encoder.load(args.directory / "encoder.npz").encode(world),
    }
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for m in sorted({int(w.obs.max()) + 1 for w in worlds.values()}):
            subprocess.run(
                [
                    os.environ.get("CXX", "clang++"),
                    "-O3",
                    "-std=c++17",
                    f"-DMIRAGE_SYMBOLS={m}",
                    "-DMIRAGE_STEPS=2000",
                    "-ffp-contract=fast",
                    "-fno-math-errno",
                    "-mcpu=native"
                    if platform.machine() in ("aarch64", "arm64")
                    else "-march=native",
                    "-I",
                    HERE / "native",
                    Path(__file__).with_name("direction_probe.cpp"),
                    "-o",
                    root / str(m),
                ],
                check=True,
            )

        def trial(key):
            track, seed = key
            w = worlds[track]
            folder = root / track / str(seed)
            prepare(w, track, 5, seed, folder)
            inputs = {
                "input_sha256": digest(folder / f"in{seed}.dat"),
                "probe_sha256": digest(folder / f"test{seed}.dat"),
            }
            if any(
                base[track, seed, a][k] != v
                for k, v in inputs.items()
                for a in TEACHERS
            ):
                raise ValueError("input drift")
            subprocess.run(
                [root / str(int(w.obs.max()) + 1), folder, str(seed)], check=True
            )
            hashes = []
            for teacher in TEACHERS:
                h = digest(folder / teacher / "T2000.bin")
                if h != base[track, seed, teacher]["sha256"]:
                    raise ValueError(f"teacher drift {key} {teacher}")
                hashes.append(
                    dict(track=track, seed=seed, teacher=teacher, **inputs, sha256=h)
                )
            with (folder / "probes.csv").open() as f:
                rows = [dict(track=track, seed=seed, **r) for r in csv.DictReader(f)]
            print(track, seed, len(rows), "probes", flush=True)
            others = {}
            for name in ("boundary", "repeated", "factorial"):
                with (folder / f"{name}.csv").open() as f:
                    others[name] = [
                        dict(track=track, seed=seed, **r) for r in csv.DictReader(f)
                    ]
            return rows, hashes, others

        rows, teachers = [], []
        extras = {"boundary": [], "repeated": [], "factorial": []}
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for batch, hashes, others in ex.map(trial, product(TRACKS, range(5))):
                rows.extend(batch)
                for name, table in others.items():
                    extras[name].extend(table)
                teachers.extend(hashes)
    seeds, stats = contrasts(rows)
    extras["control_effects"] = extra_checks(extras)
    extras["decomposition"] = decompose(extras)
    extras["capacity_sensitivity"] = capacity_sensitivity(
        extras["factorial"], extras["decomposition"]
    )
    extras["temporal"] = temporal(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in dict(
        probes=rows, teachers=teachers, by_seed=seeds, summary=stats, **extras
    ).items():
        with (args.output / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)


if __name__ == "__main__":
    main()
