"""Verify RC4 score supplements against the frozen inputs before publication.

This checks lineage, counts and statistical arithmetic. Recovering learned
states still requires rerunning the fits or loading the optional matrix ZIP.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np

from mirage import models, scoring
from mirage.dataset import digest
from mirage.environments import Encoder, generate

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        keys = reader.fieldnames or []
        rows = list(reader)
    require(
        keys
        and len(keys) == len(set(keys))
        and rows
        and all(None not in r and None not in r.values() for r in rows),
        "invalid CSV " + path.name,
    )
    return rows


def _manifest(directory, sources, expected, names):
    m = json.loads((directory / "manifest.json").read_text())
    require(all(m[k] == v for k, v in expected.items()), "supplement metadata")
    for key, path in sources.items():
        require(m[key] == digest(path), "changed source " + key)
    require(set(m["files"]) == set(names), "unexpected file list")
    out = []
    for name in names:
        table = read(directory / name)
        meta = dict(rows=len(table), sha256=digest(directory / name))
        require(meta == m["files"][name], "changed supplement " + name)
        out.append(table)
    return out


def _matches(actual, expected):
    for key, v in expected.items():
        if isinstance(v, float):
            ok = math.isclose(float(actual[key]), v, rel_tol=0, abs_tol=1e-12)
        elif isinstance(v, list):
            ok = json.loads(actual[key]) == v
        else:
            ok = actual[key] == str(v)
        require(ok, "unexpected " + key)


def _key(row):
    return row["world"], row["track"], int(row["seed"]), row["arm"]


def _worlds():
    encoder = Encoder.load(DATA / "transfer/encoder.npz")
    return {
        (w.name, t): (i, scene)
        for i, w in enumerate(generate())
        for t, scene in (("symbolic", w), ("visual", encoder.encode(w)))
    }


def _reference():
    entries = read(DATA / "transfer/observations.csv")
    index = {_key(r): r for r in entries if r["horizon"] == "200"}
    require(len(index) == 1200, "incomplete development reference")
    return index


def check_maps(directory):
    rows, routes, design = _manifest(
        directory,
        dict(
            script_sha256=ROOT / "scripts/transfer_supplements.py",
            scoring_sha256=Path(scoring.__file__),
            kernel_sha256=Path(scoring.__file__).parent / "native/scoring.cpp",
            encoder_sha256=DATA / "transfer/encoder.npz",
            source_sha256=DATA / "transfer/observations.csv",
        ),
        dict(schema="mirage.map.v1", outcomes="development"),
        ["scores.csv", "navigation.csv", "support.csv"],
    )
    worlds = _worlds()
    ref = _reference()
    require(
        len(design) == 130
        and {(r["world"], r["track"]) for r in design} == set(worlds),
        "support roster",
    )
    require(
        len(rows) == 1200 and {_key(r) for r in rows} == set(ref), "endpoint roster"
    )
    bounds = {}
    distances = {}
    for r in design:
        key = r["world"], r["track"]
        _, w = worlds[key]
        n = len(w.obs)
        bounds[key] = scoring.map_support(w, w.walk(10000, 91001), w.walk(10000, 91002))
        _matches(r, dict(poses=n, split=w.split, **bounds[key]))
        if w.split == "development":
            hist = np.bincount(scoring._distances(w.succ).ravel())
            distances[key] = {i: int(v) for i, v in enumerate(hist) if i and v}
    by_key = {_key(r): {} for r in rows}
    for r in routes:
        key = _key(r)
        d = int(r["distance"])
        n = int(r["pairs"])
        hits = int(r["successes"])
        require(
            key in by_key and d not in by_key[key] and n > 0 and 0 <= hits <= n,
            "route key or count",
        )
        _matches(r, dict(horizon=200, sha256=ref[key]["sha256"], success=hits / n))
        by_key[key][d] = (n, hits)
    for r in rows:
        key = _key(r)
        scene = key[:2]
        _, w = worlds[scene]
        n = len(w.obs)
        require(w.split == "development", "unexpected outcome")
        _matches(r, bounds[scene])
        for field in ("fresh_mass", "coverage", "accuracy"):
            name = "fixed_pair_accuracy" if field == "accuracy" else field
            _matches(r, {name: float(ref[key][field])})
        path = by_key[key]
        require(
            {d: cnt for d, (cnt, _) in path.items()} == distances[scene],
            "navigation bins",
        )
        hits = sum(h for _, h in path.values())
        _matches(
            r,
            dict(
                split="development",
                horizon=200,
                sha256=ref[key]["sha256"],
                map_schema="mirage.map.v1",
                map_split=scoring.MAP_SPLIT,
                map_unit="fraction",
                fixed_pair_metric="fixed_pair_accuracy",
                denominator=3 * n,
                pose_complete_denominator=3 * n,
                navigation_fixed_pairs=n,
                navigation_pairs=n * (n - 1),
                navigation_hits=hits,
                navigation_all_pairs=hits / (n * (n - 1)),
            ),
        )
        for k in (
            "cal_floor_count",
            "weights_floor_count",
            "pose_complete_cal_floor_count",
            "pose_complete_weights_floor_count",
        ):
            require(0 <= int(r[k]) <= 9999, "floor count")
        for base, number, mass, coverage in (
            ("fixed_pair", "fresh", "fresh_mass", "coverage"),
            (
                "pose_complete",
                "pose_complete_hits",
                "pose_complete_mass",
                "pose_complete_coverage",
            ),
        ):
            value = int(r[number])
            _matches(r, {base + "_accuracy": value / (3 * n)})
            cover = float(r[coverage])
            bound = min(float(r[base + "_ceiling"]), cover) + 1e-10
            require(
                0 <= cover <= 1
                and 0 <= value / (3 * n) <= bound
                and 0 <= float(r[mass]) <= bound,
                "map upper bound",
            )
    return dict(matrices=len(rows), designs=len(design), distance_strata=len(routes))


def check_masked(directory):
    rows, summary = _manifest(
        directory,
        dict(
            driver_sha256=ROOT / "scripts/masked_sweep.py",
            engine_sha256=Path(models.__file__),
            encoder_sha256=DATA / "transfer/encoder.npz",
            observations_sha256=DATA / "transfer/observations.csv",
        ),
        dict(
            schema="mirage.neural-mask.v1",
            scope="exploratory development",
            steps=200,
            prefix=2000,
            fits=480,
        ),
        ["scores.csv", "summary.csv"],
    )
    ref = _reference()
    worlds = _worlds()
    expected = {
        (name, t, seed, kind)
        for name, t, seed, arm in ref
        if arm == "logit"
        for kind in ("gru", "transformer")
    }
    require(
        len(rows) == 240
        and {(r["world"], r["track"], int(r["seed"]), r["kind"]) for r in rows}
        == expected,
        "neural roster",
    )
    known = {}
    saturated = 0
    for r in rows:
        key = r["world"], r["track"]
        seed = int(r["seed"])
        i, w = worlds[key]
        require(w.split == "development", "unexpected neural outcome")
        reference = ref[(*key, seed, "logit")]
        if (*key, seed) not in known:
            m, n = int(w.obs.max()) + 1, len(w.obs)
            seen = models.training_support(w.walk(20000, seed), m)
            probe = w.walk(8193, 700000 + 100 * i + seed)
            control = models._uniform_scores(seen, probe, n)
            window = models.window_metadata(
                dict(probe=probe, cal=w.walk(10000, 91001)), n
            )
            known[(*key, seed)] = control | window
        _matches(r, known[(*key, seed)])
        if int(r["support_only_next_floor_count"]) == 0:
            require(
                float(r["conditioned_next_bits"]) <= float(r["raw_next_bits"]) + 1e-12,
                "conditioning increased loss on supported targets",
            )
        if int(r["supported_destinations"]) == 3 * (int(w.obs.max()) + 1) ** 2:
            saturated += 1
            for field in (
                "next_bits",
                "multistep_bits",
                "localization",
                "state_sha256",
            ):
                require(
                    r["masked_" + field] == r["raw_" + field],
                    "full-support negative control",
                )
            require(
                r["raw_next_bits"] == r["conditioned_next_bits"],
                "full-support conditioning",
            )
        _matches(
            r,
            dict(
                family=w.family,
                split=w.split,
                horizon=200,
                input_sha256=reference["input_sha256"],
                probe_sha256=reference["probe_sha256"],
            ),
        )
        require(
            0 <= float(r["conditioned_next_bits"]) <= -math.log2(models.FLOOR) + 1e-10,
            "conditioned loss",
        )
        for prefix in ("raw", "masked"):
            state = r[prefix + "_state_sha256"]
            require(
                len(state) == 64 and all(c in "0123456789abcdef" for c in state),
                "model digest",
            )
            require(
                0
                <= float(r[prefix + "_localization"])
                <= float(r["localization_ceiling"]),
                "localization",
            )
            for name, total in (("next", 8192), ("multistep", 256)):
                require(
                    0
                    <= float(r[prefix + "_" + name + "_bits"])
                    <= -math.log2(models.FLOOR) + 1e-10,
                    "prediction",
                )
                require(
                    0 <= int(r[prefix + "_" + name + "_floor_count"]) <= total,
                    "prediction floor count",
                )
    require(saturated == 10, "full-support control count")
    contrasts = {
        "output_mask": ("raw_next_bits", "conditioned_next_bits"),
        "training_given_mask": ("conditioned_next_bits", "masked_next_bits"),
        "joint_mask": ("raw_next_bits", "masked_next_bits"),
        "masked_over_uniform": ("support_only_next_bits", "masked_next_bits"),
        "joint_multistep": ("raw_multistep_bits", "masked_multistep_bits"),
    }
    index = {(r["track"], r["kind"], r["family"], r["contrast"]): r for r in summary}
    require(len(index) == len(summary) == 80, "summary roster")
    for t in ("symbolic", "visual"):
        for kind in ("gru", "transformer"):
            for family in ("all", "rooms", "maze", "graph"):
                panel = [
                    r
                    for r in rows
                    if r["track"] == t
                    and r["kind"] == kind
                    and family in ("all", r["family"])
                ]
                for effect, (a, b) in contrasts.items():
                    differences = [
                        fmean(
                            1000 * (float(x[a]) - float(x[b]))
                            for x in panel
                            if x["world"] == name
                        )
                        for name in sorted({x["world"] for x in panel})
                    ]
                    leave = [
                        fmean(differences[:k] + differences[k + 1 :])
                        for k in range(len(differences))
                    ]
                    _matches(
                        index[t, kind, family, effect],
                        dict(
                            layouts=len(differences),
                            pairs=len(panel),
                            positive_layouts=sum(v > 0 for v in differences),
                            gain_mbit=fmean(differences),
                            min_mbit=min(differences),
                            max_mbit=max(differences),
                            omit_min_mbit=min(leave),
                            omit_max_mbit=max(leave),
                        ),
                    )
    return dict(
        paired_comparisons=len(rows),
        trained_models=2 * len(rows),
        summaries=len(summary),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--calibration", type=Path, default=DATA / "calibration")
    ap.add_argument("--masked", type=Path, default=DATA / "masked")
    args = ap.parse_args()
    print(
        json.dumps(
            dict(
                calibration=check_maps(args.calibration),
                masked=check_masked(args.masked),
            ),
            sort_keys=True,
        )
    )
