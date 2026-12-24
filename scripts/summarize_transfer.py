"""Check every paired cell, then summarize the development prefix experiment."""

import argparse
import csv
import hashlib
import json
import re
from itertools import product
from math import comb, fsum, isclose, isfinite
from pathlib import Path
from statistics import fmean, median
from tempfile import TemporaryDirectory

FAMILIES = ("rooms", "maze", "graph")
WORLDS = tuple(
    f"{family}-{size}-{symbols}-0"
    for family, size, symbols in product(FAMILIES, (80, 160), (5, 10))
)
ORIGIN = "rooms-80-5-0"
TRACKS = ("symbolic", "visual")
SEEDS = range(5)
HORIZONS = (65, 200)
ARMS = (
    "logit",
    "post",
    "post_shuffle",
    "root",
    "veto",
    "restore",
    "restore_shuffle",
    "shared_logit",
    "shared_post",
    "shared_shuffle",
)
LOSSES = ("bits", "replicate_bits")
MAP_SCORES = ("fresh_mass", "accuracy", "coverage")
MOVES = ("path_tv", "requested_tv", "cap_loss", "row_error")
COUNTS = ("limited", "extended", "crossings")
DIGESTS = ("input_sha256", "probe_sha256", "replicate_sha256")
COLUMNS = {
    "world",
    "family",
    "track",
    "seed",
    "arm",
    "horizon",
    "rows",
    "sha256",
    *DIGESTS,
    *LOSSES,
    *MAP_SCORES,
    *MOVES,
    *COUNTS,
}
# Positive gains favor the first treatment. The interaction is evaluated on
# paired cells, before any sign or world aggregation.
PAIRS = {
    "free": ("post", "logit"),
    "shared": ("shared_post", "shared_logit"),
    "restore": ("restore", "logit"),
    "restore_sham": ("restore", "restore_shuffle"),
    "root": ("root", "logit"),
    "veto": ("veto", "root"),
    "free_sham": ("post", "post_shuffle"),
    "shared_sham": ("shared_post", "shared_shuffle"),
    "restore_free": ("restore", "post"),
    "shared_cost": ("shared_logit", "logit"),
}
CONTRASTS = (*PAIRS, "interaction")
TOL = 1e-10


def _number(row, field):
    value = float(row[field])
    if not isfinite(value) or value < 0:
        raise ValueError(f"invalid {field}")
    return value


def _validate(row):
    """Normalize CSV text while preserving intentionally absent early scores."""
    if set(row) != COLUMNS or any(v is None for v in row.values()):
        raise ValueError("incorrect observation columns")
    r = row.copy()
    w, t, a = (r[k] for k in ("world", "track", "arm"))
    for k in ("seed", "horizon", "rows", *COUNTS):
        if not re.fullmatch(r"0|[1-9][0-9]*", str(r[k])):
            raise ValueError(f"invalid integer {k}")
        r[k] = int(r[k])
    h = r["horizon"]
    if (
        w not in WORLDS
        or t not in TRACKS
        or a not in ARMS
        or h not in HORIZONS
        or r["seed"] not in SEEDS
        or r["family"] != w.split("-")[0]
    ):
        raise ValueError("observation outside development roster")
    for k in DIGESTS:
        if not re.fullmatch("[0-9a-f]{64}", r[k]):
            raise ValueError(f"invalid {k}")
    if r["probe_sha256"] == r["replicate_sha256"]:
        raise ValueError("identical probe walks")
    m = r["rows"] // 96
    if not (
        1 <= m <= 10
        and r["rows"] == m * 96
        and (t == "visual" or m == int(w.split("-")[2]))
    ):
        raise ValueError("incorrect row count")
    for k in (*LOSSES, *MOVES):
        r[k] = _number(r, k)
    if h == 65:
        if any(r[k] != "" for k in (*MAP_SCORES, "sha256")):
            raise ValueError("unexpected early endpoint")
    else:
        if not re.fullmatch("[0-9a-f]{64}", r["sha256"]):
            raise ValueError("invalid matrix digest")
        for k in MAP_SCORES:
            r[k] = _number(r, k)
            if r[k] > 1 + TOL or r[k] > float(r["coverage"]) + TOL:
                raise ValueError(f"invalid {k} or coverage")
        denominator = int(w.split("-")[1]) * 3
        for k in ("accuracy", "coverage"):
            n = r[k] * denominator
            if abs(n - round(n)) > TOL:
                raise ValueError("wrong fixed-pair denominator")
    if (
        not 0 < r["path_tv"] <= r["requested_tv"] + TOL
        or not 0 < r["requested_tv"] <= h + TOL
        or r["row_error"] >= TOL
    ):
        raise ValueError("invalid movement")
    if any(r[k] > h * r["rows"] for k in ("limited", "extended")):
        raise ValueError("impossible row count")
    if not a.startswith("restore") and any(
        r[k] for k in ("cap_loss", "limited", "extended")
    ):
        raise ValueError("unexpected cap diagnostic")
    if not a.startswith("shared_") and not isclose(
        r["path_tv"] + r["cap_loss"], r["requested_tv"], rel_tol=0, abs_tol=TOL
    ):
        raise ValueError("movement budget mismatch")
    # The driver counts a limited row only above 1e-12 TV. One row
    # can lose at most one TV unit. The logged sum is divided by row count.
    rate = r["limited"] / r["rows"]
    if not 1e-12 * rate <= r["cap_loss"] <= rate + 1e-12 * h + TOL:
        raise ValueError("cap loss incompatible with limited-row count")
    if (a != "root" and r["crossings"]) or r["crossings"] > h * r["rows"] * 32 * m:
        raise ValueError("invalid accepted crossings")
    return r


def validate(rows):
    ix = {}
    for row in rows:
        r = _validate(row)
        key = tuple(r[k] for k in ("world", "track", "seed", "horizon", "arm"))
        if key in ix:
            raise ValueError(f"duplicate intervention {key}")
        ix[key] = r
    expected = set(product(WORLDS, TRACKS, SEEDS, HORIZONS, ARMS))
    if ix.keys() != expected:
        raise ValueError(f"incomplete panel, missing {len(expected - ix.keys())} rows")
    for w, t in product(WORLDS, TRACKS):
        seen = set()
        probes = set()
        for seed in SEEDS:
            ref = ix[w, t, seed, 65, "logit"]
            if ref["input_sha256"] in seen:
                raise ValueError("repeated training stream within a layout")
            seen.add(ref["input_sha256"])
            for key in ("probe_sha256", "replicate_sha256"):
                if ref[key] in probes:
                    raise ValueError("reused probe across training seeds")
                probes.add(ref[key])
            for h, a in product(HORIZONS, ARMS):
                r = ix[w, t, seed, h, a]
                if any(r[k] != ref[k] for k in (*DIGESTS, "rows")):
                    raise ValueError("inconsistent input or probe identity")
                if (
                    a.startswith("shared_")
                    and abs(r["path_tv"] - ix[w, t, seed, h, "shared_logit"]["path_tv"])
                    > TOL
                ):
                    raise ValueError("shared movement mismatch")
                if h == 200:
                    prev = ix[w, t, seed, 65, a]
                    if any(r[k] < prev[k] for k in (*MOVES, *COUNTS)):
                        raise ValueError("nonmonotone trajectory totals")
        if len({ix[w, t, s, 65, "logit"]["rows"] for s in SEEDS}) != 1:
            raise ValueError("inconsistent alphabet size")
    return ix


def regenerate_inputs(ix):
    """Recreate serialized walks and initial transitions without any optimization."""
    import numpy as np
    from mirage.dataset import digest, prepare

    # Import the exact driver from the sibling script, even under runpy or tests.
    from runpy import run_path

    jobs = run_path(str(Path(__file__).with_name("transfer.py")))["design"]()
    checked = set()
    with TemporaryDirectory() as tmp:
        p = Path(tmp)
        for idx, t, w, s in jobs:
            prepare(w, t, idx, s, p)
            probe = w.walk(8193, 8100000 + 100 * idx + s)
            data = b"".join(np.asarray(x, dtype="<i4").tobytes() for x in probe[:2])
            expected = (
                digest(p / f"in{s}.dat"),
                digest(p / f"test{s}.dat"),
                hashlib.sha256(data).hexdigest(),
            )
            row = ix[w.name, t, s, 65, "logit"]
            if tuple(row[k] for k in DIGESTS) != expected or row["rows"] != 96 * int(
                w.obs.max() + 1
            ):
                raise ValueError(f"regenerated inputs disagree in {w.name} {t} {s}")
            checked.add((w.name, t, s))
    if checked != set(product(WORLDS, TRACKS, SEEDS)):
        raise ValueError("incomplete input verification")


def sign(x):
    return int(x > TOL) - int(x < -TOL)


def signs(values):
    flags = [sign(x) for x in values]
    return flags.count(1), flags.count(0), flags.count(-1)


def sign_p(wins, losses):
    """Two-sided tail under independent symmetric signs, excluding ties."""
    n = wins + losses
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)


def holm(group):
    high = 0.0
    for i, r in enumerate(sorted(group, key=lambda r: r["sign_p"])):
        high = max(high, min(1.0, (len(group) - i) * r["sign_p"]))
        r["holm"] = high


def mean_excluding(values):
    return [
        fmean(x for j, x in enumerate(values) if j != i) for i in range(len(values))
    ]


def gain(ix, w, t, s, h, metric):
    factor = -1000 if metric in LOSSES else 100
    result = {
        k: factor * (ix[w, t, s, h, a][metric] - ix[w, t, s, h, b][metric])
        for k, (a, b) in PAIRS.items()
    }
    result["interaction"] = result["shared"] - result["free"]
    return result


def summarize(grid, key):
    means = {w: fmean(grid[w]) for w in WORLDS}
    worlds = []
    for w, vals in grid.items():
        wins, ties, losses = signs(vals)
        worlds.append(
            dict(
                **key,
                world=w,
                family=w.split("-")[0],
                mean=means[w],
                positive_seeds=wins,
                zero_seeds=ties,
                negative_seeds=losses,
                low=min(vals),
                high=max(vals),
            )
        )
    vals = list(means.values())
    wins, ties, losses = signs(vals)
    dropped = mean_excluding(vals)
    seed_means = [fmean(grid[w][s] for w in WORLDS) for s in SEEDS]
    seed_dropped = mean_excluding(seed_means)
    # Drop one layout and one common seed label simultaneously, leaving 44 pairs.
    joint_dropped = [
        fmean(grid[w][s] for w in WORLDS if w != skip_w for s in SEEDS if s != skip_s)
        for skip_w, skip_s in product(WORLDS, SEEDS)
    ]
    families = []
    for family in FAMILIES:
        part = [v for w, v in means.items() if w.startswith(family + "-")]
        rest = [v for w, v in means.items() if not w.startswith(family + "-")]
        families.append(
            dict(
                **key,
                family=family,
                worlds=len(part),
                mean=fmean(part),
                wins=signs(part)[0],
                excluded_mean=fmean(rest),
            )
        )
    primary = (
        key["contrast"] == "interaction"
        and key["horizon"] == 65
        and key["metric"] == "bits"
    )
    summary = dict(
        **key,
        worlds=len(vals),
        mean=fmean(vals),
        median=median(vals),
        wins=wins,
        ties=ties,
        losses=losses,
        low=min(vals),
        high=max(vals),
        exclude_origin=fmean(v for w, v in means.items() if w != ORIGIN),
        drop_low=min(dropped),
        drop_high=max(dropped),
        drop_seed_low=min(seed_dropped),
        drop_seed_high=max(seed_dropped),
        drop_crossed_low=min(joint_dropped),
        drop_crossed_high=max(joint_dropped),
        drop_family_low=min(r["excluded_mean"] for r in families),
        drop_family_high=max(r["excluded_mean"] for r in families),
        positive_seed_blocks=signs(seed_means)[0],
        sign_p=sign_p(wins, losses),
        test_family="primary" if primary else "exploratory",
    )
    return summary, worlds, families


def budgets(ix):
    rows = []
    for t, h, a in product(TRACKS, HORIZONS, ARMS):
        for name in (*WORLDS, "all"):
            members = WORLDS if name == "all" else (name,)
            keys = list(product(members, SEEDS))
            panel = [ix[w, t, s, h, a] for w, s in keys]
            baseline = [ix[w, t, s, h, "logit"] for w, s in keys]
            moved = fsum(r["path_tv"] for r in panel)
            target = fsum(r["requested_tv"] for r in panel)
            rows.append(
                dict(
                    track=t,
                    horizon=h,
                    arm=a,
                    world=name,
                    cases=len(panel),
                    mean_path_tv=moved / len(panel),
                    mean_requested_tv=target / len(panel),
                    fraction_of_requested=moved / target,
                    ratio_vs_free_logit=moved / fsum(r["path_tv"] for r in baseline),
                    cap_shortfall_pct=100 * fsum(r["cap_loss"] for r in panel) / target,
                    limited_pct=100
                    * fmean(r["limited"] / (h * r["rows"]) for r in panel),
                    extended_pct=100
                    * fmean(r["extended"] / (h * r["rows"]) for r in panel),
                    max_row_error=max(r["row_error"] for r in panel),
                    accepted_crossings=sum(r["crossings"] for r in panel),
                )
            )
    return rows


def agreement(index):
    """Contrast the probe walks and track signs at 65 and 200 within layouts."""
    records = []
    for t, c in product(TRACKS, CONTRASTS):
        for dimension in ("walk_65", "walk_200", "time_bits", "time_replicate_bits"):
            if dimension.startswith("walk_"):
                h = int(dimension[5:])
                first, second = (h, "bits"), (h, "replicate_bits")
            else:
                m = dimension[5:]
                first, second = (65, m), (200, m)
            x = [index[t, *first, c, w] for w in WORLDS]
            y = [index[t, *second, c, w] for w in WORLDS]
            pairs = [(sign(a), sign(b)) for a, b in zip(x, y, strict=True)]
            diffs = [b - a for a, b in zip(x, y, strict=True)]
            positive = pairs.count((1, 1))
            negative = pairs.count((-1, -1))
            opposite = pairs.count((1, -1)) + pairs.count((-1, 1))
            records.append(
                dict(
                    track=t,
                    contrast=c,
                    comparison=dimension,
                    both_positive=positive,
                    both_negative=negative,
                    opposite=opposite,
                    either_tied=len(x) - positive - negative - opposite,
                    mean_change_mbit=fmean(diffs),
                    mean_abs_change_mbit=fmean(map(abs, diffs)),
                )
            )
    return records


def reversals(index):
    rows = []
    for t, h in product(TRACKS, HORIZONS):
        for m in LOSSES + (() if h == 65 else ("fresh_mass", "accuracy")):
            base = dict(track=t, horizon=h, metric=m)
            for w in WORLDS:
                free, shared = (index[t, h, m, c, w] for c in ("free", "shared"))
                f, s = sign(free), sign(shared)
                state = {
                    (1, 1): "both_gain",
                    (-1, -1): "both_lose",
                    (-1, 1): "loss_to_gain",
                    (1, -1): "gain_to_loss",
                }.get((f, s), "tie")
                # Arithmetic bridge to the two free learners. A shared-policy
                # win may coincide with losses to both arms in absolute terms.
                baseline = index[t, h, m, "shared_cost", w]
                rows.append(
                    dict(
                        **base,
                        world=w,
                        free=free,
                        shared=shared,
                        pattern=state,
                        baseline_shift=baseline,
                        scaled_shift=baseline + shared - free,
                        shared_vs_free_logit=baseline + shared,
                    )
                )
    return rows


def analyze(ix):
    output = {"summary": [], "worlds": [], "families": [], "seeds": []}
    for t, h in product(TRACKS, HORIZONS):
        for m in LOSSES + (() if h == 65 else ("fresh_mass", "accuracy")):
            gains = {(w, s): gain(ix, w, t, s, h, m) for w, s in product(WORLDS, SEEDS)}
            for c in CONTRASTS:
                key = dict(
                    track=t,
                    horizon=h,
                    metric=m,
                    contrast=c,
                    unit="mbit" if m in LOSSES else "pp",
                )
                grid = {w: [gains[w, s][c] for s in SEEDS] for w in WORLDS}
                summary, worlds, families = summarize(grid, key)
                output["summary"].append(summary)
                output["worlds"].extend(worlds)
                output["families"].extend(families)
                output["seeds"].extend(
                    dict(**key, world=w, seed=s, gain=grid[w][s])
                    for w, s in product(WORLDS, SEEDS)
                )
    for group in ("primary", "exploratory"):
        holm([r for r in output["summary"] if r["test_family"] == group])
    index = {
        (r["track"], r["horizon"], r["metric"], r["contrast"], r["world"]): r["mean"]
        for r in output["worlds"]
    }
    output["budgets"] = budgets(ix)
    output["agreement"] = agreement(index)
    output["reversals"] = reversals(index)
    return output


def export(source, destination, *, regenerate=False):
    with source.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if len(reader.fieldnames or ()) != len(COLUMNS):
            raise ValueError("duplicate or missing observation header")
        ix = validate(reader)
    if regenerate:
        regenerate_inputs(ix)
    results = analyze(ix)
    destination.mkdir(parents=True, exist_ok=True)
    if any(
        source.resolve() == (destination / (name + ".csv")).resolve()
        for name in results
    ):
        raise ValueError("input must not be a summary destination")
    # Build complete outputs on the same filesystem before replacing summaries.
    with TemporaryDirectory(dir=destination) as temp:
        staged = Path(temp)
        for name, rows in results.items():
            with (staged / (name + ".csv")).open(
                "w", newline="", encoding="utf-8"
            ) as f:
                writer = csv.DictWriter(
                    f, fieldnames=list(rows[0]), lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(rows)
        for file in sorted(staged.iterdir()):
            file.replace(destination / file.name)
    return dict(
        observations_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        inputs_regenerated=regenerate,
        observations=len(ix),
        tables={name: len(rows) for name, rows in results.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--regenerate-inputs", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            export(args.observations, args.output, regenerate=args.regenerate_inputs),
            sort_keys=True,
        )
    )
