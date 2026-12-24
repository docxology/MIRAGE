"""Finite-panel sensitivity checks on pinned MIRAGE endpoints. No new fits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from functools import cache
from itertools import combinations, combinations_with_replacement, permutations, product
from math import factorial, prod
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "data/robustness"
PINS = {
    "manuscript/evidence/isolate/summary/endpoints.csv": "c1fa1c883a2c4b322227571a3f68a120ba28330045a63c61611a1c0018af28e1",
    "data/robustness/inputs/branches_analysis_endpoints.csv": "cce3408d6c5f791998daee1358b93fb16e8e7d76fe29e7bfdacf11cc037bde76",
    "data/robustness/inputs/mechanism_raw_endpoints.csv": "a91932322c74aa21d59473de51453863a9dc3e1892876af37f97ea328d0661c3",
    "data/robustness/inputs/mechanism_raw_status.csv": "286daff0c9f204c6d315b7429335f4fbd0b816826ec00c19048991926114e529",
    "data/robustness/inputs/mechanism_tables_paths.csv": "4cf5f92837cefd574abee643987ad7913f39187f63cbaeb7c34e5834203e1b4a",
    "data/development/endpoints.csv": "b5c4d49f6f6b42aab84791e7b0647072591acfeeb03a8ad485bd663103117f04",
}
LAYOUTS = ("original", "shuffled", "partition", "strip", "ring")
SEEDS = range(5)
ROOM = "rooms-80-5-0"
METRICS = ("active", "fixed", "mass", "probe", "test")
TOL = 1e-10  # in displayed units
AXES = ("layout", "seed")


def pinned(path, expected):
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != expected:
        raise ValueError(f"input hash mismatch: {path.name}")
    return list(csv.DictReader(io.StringIO(contents.decode())))


def two(arm, reference):
    return {arm: 1.0, reference: -1.0}


def orders(repair):
    """Average marginal effects across the six orders of changing P, G and H."""
    weights = [defaultdict(float) for _ in range(3)]
    for order in permutations(range(3)):
        before = "DDD"
        for index in order:
            after = before[:index] + "R" + before[index + 1 :]
            for a, c in ((after, 1.0), (before, -1.0)):
                weights[index]["fix_DRR" if repair and a == "DRR" else a] += c / 6
            before = after
    return dict(zip(("base", "gradient", "history"), map(dict, weights), strict=True))


# Fixed roster for this post hoc analysis. No contrast filtering by outcome.
REPLAY = {
    "live": two("RRR", "DDD"),
    "joint": two("coherent", "DDD"),
    "joint_vs_live": two("coherent", "RRR"),
    "joint_vs_rank": two("coherent", "rank"),
    "random": two("random", "DDD"),
    "pose": two("pose", "DDD"),
    "posterior": two("posterior", "DDD"),
    "usage": two("usage", "DDD"),
    "online_lag": two("online32", "RRR"),
    "donor_lag": two("Dlate", "DDD"),
    "live_lag": two("Rlate", "RRR"),
    "window": two("midonly", "DDD"),
    "window_removed": two("midout", "RRR"),
    "history_last": two("RRR", "RRD"),
    "history_first": two("DDR", "DDD"),
    "reset_live": two("RRZ", "RRR"),
    "first_moment": {"RRM": 0.5, "RRD": -0.5, "RRR": 0.5, "fix_RRV": -0.5},
    "second_moment": {"fix_RRV": 0.5, "RRD": -0.5, "RRR": 0.5, "RRM": -0.5},
    **orders(True),
    **{k + "_raw": v for k, v in orders(False).items()},
}
POLICY = {
    "mean_tv": two("root_matched", "logit"),
    "row_tv": two("rate_root_vs_logit", "rate_logit"),
    "direction": {"LR": 0.5, "LL": -0.5, "RR": 0.5, "RL": -0.5},
    "allocation": {"RL": 0.5, "LL": -0.5, "RR": 0.5, "LR": -0.5},
    "interaction": {"RR": 1.0, "LL": 1.0, "LR": -1.0, "RL": -1.0},
    "direction_at_L": two("LR", "LL"),
    "direction_at_R": two("RR", "RL"),
    "allocation_at_L": two("RL", "LL"),
    "allocation_at_R": two("RR", "LR"),
    "joint_policy": two("RR", "LL"),
}
ROOTS = {
    "native": two("root", "logit"),
    "gauge": two("root", "gauge"),
    "guard": two("root", "guard"),
    "veto": two("root", "veto"),
    "fold": two("root", "abs_memory"),
    "clear": two("root", "clear"),
    "early": two("root", "guard_early"),
    "late": two("root", "guard_late"),
    "guard_matched_tv": two("root_matched", "guard_slow"),
    "veto_matched_tv": two("root_matched", "veto_slow"),
    "guard_hellinger": two("hell_root", "hell_guard"),
    "veto_hellinger": two("hell_root", "hell_veto"),
    "chord": two("root_vs_logit", "row_logit"),
}
DEVELOPMENT = {
    "native": two("root", "logit"),
    "post": two("post", "logit"),
    "post_match": two("post_match", "logit"),
    "shuffle": two("post", "post_shuffle"),
    "shuffle_match": two("post_match", "post_shuffle_match"),
    **{k: REPLAY[k] for k in ("live", "joint", "joint_vs_live")},
    **{k: POLICY[k] for k in ("direction", "allocation", "interaction", "mean_tv")},
}
ROSTER = {
    "replay": REPLAY,
    "policy": POLICY,
    "roots": ROOTS,
    "symbolic": DEVELOPMENT,
    "visual": DEVELOPMENT,
}


@cache
def resample_counts(n):
    """n draws from n indices. Compress equal multisets with integer multiplicity."""
    counts, weights = [], []
    for indexes in combinations_with_replacement(range(n), n):
        c = np.bincount(indexes, minlength=n)
        counts.append(c)
        weights.append(factorial(n) // prod(factorial(i) for i in c))
    return np.array(counts), np.array(weights)


def crossed(panel):
    """Exact type-1 2.5 and 97.5 percentiles across independently resampled axes."""
    r, rw = resample_counts(panel.shape[0])
    c, cw = resample_counts(panel.shape[1])
    samples = (r @ panel @ c.T / panel.size).ravel()
    weights = np.outer(rw, cw).ravel()
    idx = samples.argsort()
    cumulative = weights[idx].cumsum()
    return samples[
        idx[np.searchsorted(40 * cumulative, cumulative[-1] * np.array([1, 39]))]
    ]


def sign_flip(means):
    """Two-sided reference probability, including equality and zero changes."""
    observed = abs(float(np.mean(means)))
    signs = np.array(list(product((-1.0, 1.0), repeat=len(means))))
    return float(np.mean(abs(signs @ means / len(means)) >= observed - TOL))


def holm(ps):
    """Step-down adjustment over a fixed family."""
    p = np.asarray(ps)
    order = np.argsort(p)
    q = np.empty(len(ps))
    q[order] = np.minimum(
        1.0, np.maximum.accumulate(p[order] * np.arange(len(ps), 0, -1))
    )
    return q


def counts(x):
    plus, minus = int(np.sum(x > TOL)), int(np.sum(x < -TOL))
    return dict(wins=plus, ties=x.size - plus - minus, losses=minus)


def panel_stats(panel):
    if panel.shape not in ((1, 5), (5, 5)) or not np.isfinite(panel).all():
        raise ValueError("incomplete panel")
    lo, hi = crossed(panel)
    result = dict(
        n_layouts=panel.shape[0],
        n_seeds=panel.shape[1],
        n_pairs=panel.size,
        mean=panel.mean(),
        median=np.median(panel),
        **counts(panel),
        lo=lo,
        hi=hi,
    )
    for i, name in enumerate(AXES):
        means = panel.mean(axis=1 - i)
        active = len(means) > 1
        others = (means.sum() - means) / (len(means) - 1) if active else None
        result.update(
            {
                name + "_flip": sign_flip(means) if active else None,
                "drop_" + name + "_low": others.min() if active else None,
                "drop_" + name + "_high": others.max() if active else None,
                "positive_" + name + "s": int(np.sum(means > TOL)),
                "holm_" + name: None,
            }
        )
    deleted = (
        [
            (panel.sum() - panel[i].sum() - panel[:, j].sum() + panel[i, j]) / 16
            for i, j in product(range(5), repeat=2)
        ]
        if panel.shape == (5, 5)
        else []
    )
    result.update(
        drop_both_low=min(deleted, default=None),
        drop_both_high=max(deleted, default=None),
    )
    return result


def subsets(panel, worlds):
    """Adversarial sensitivity. Retain three labels on every five-label axis."""
    n = min(len(worlds), 3)
    labels = list(product(combinations(range(len(worlds)), n), combinations(SEEDS, 3)))
    values = np.array([panel[np.ix_(i, j)].mean() for i, j in labels])
    out = dict(subsets=len(values), **counts(values))
    for name, k in [("lowest", values.argmin()), ("highest", values.argmax())]:
        i, j = labels[k]
        out.update(
            {
                name: values[k],
                name + "_layouts": "|".join(worlds[w] for w in i),
                name + "_seeds": "|".join(map(str, j)),
            }
        )
    return out


def adjust(rows):
    for axis in AXES:
        sample = [r for r in rows if r[axis + "_flip"] is not None]
        for r, q in zip(sample, holm([r[axis + "_flip"] for r in sample]), strict=True):
            r["holm_" + axis] = q


def index(rows, layouts, expected_arms):
    lookup = {
        (r.get("layout", r.get("world", "original")), int(r["seed"]), r["arm"]): r
        for r in rows
    }
    if len(rows) != len(lookup) or set(lookup) != set(
        product(layouts, SEEDS, expected_arms)
    ):
        raise ValueError("incomplete or duplicated endpoint grid")
    return lookup


def score(row, metric):
    # A positive result always favors the arm. Loss differences reverse sign.
    if int(row.get("fresh_denom", row.get("denominator", "240"))) != 240:
        raise ValueError("wrong fixed denominator")
    if metric == "fixed":
        z = float(row.get("fresh", row.get("fresh_pairs"))) / 240
    elif metric == "active":
        z = float(row.get("accuracy", row.get("successor_accuracy")))
    elif metric == "mass":
        z = float(row["fresh_mass"])
    elif metric == "probe":
        z = float(row["independent"])
    else:
        z = float(row.get("test", row.get("test_bps", row.get("test_bits"))))
    if not np.isfinite(z) or z < 0 or (metric not in ("probe", "test") and z > 1):
        raise ValueError("invalid endpoint")
    return z * (-1000 if metric in ("probe", "test") else 100)


def load_inputs(root):
    replay, policy, roots, status, paths, dev = [
        pinned(root / file, d) for file, d in PINS.items()
    ]
    tables = {}
    for name, rows, size in [
        ("replay", replay, 42),
        ("policy", policy, 12),
        ("roots", roots, 50),
    ]:
        arms = {r["arm"] for r in rows}
        if len(arms) != size:
            raise ValueError(f"incorrect roster of {name}")
        tables[name] = index(rows, ("original",) if name == "roots" else LAYOUTS, arms)
    for track in ("symbolic", "visual"):
        arms = set().union(*(set(c) for c in DEVELOPMENT.values()))
        data = [
            r
            for r in dev
            if r["track"] == track and r["arm"] in arms and not r["reused_from"]
        ]
        if not all(
            r["split"] == "development"
            and r["status"] == "complete"
            and int(r["updates"]) == 2000
            for r in data
        ):
            raise ValueError("development selection")
        tables[track] = index(data, (ROOM,), arms)
    for world, s in product(LAYOUTS, SEEDS):

        def sha(study, arm):
            return tables[study][world, s, arm]["sha256"]

        if sha("replay", "self") != sha("replay", "RRR") or sha(
            "replay", "donor"
        ) != sha("policy", "logit"):
            raise ValueError("lost shared references")
    for s in SEEDS:
        if (
            tables["roots"]["original", s, "root"]["T_sha256"]
            != tables["roots"]["original", s, "gauge"]["T_sha256"]
        ):
            raise ValueError("coordinate symmetry failed")
    requested = {r["arm"] for r in status}
    ledgers = [index(x, ("original",), requested) for x in (status, paths)]
    missed = []
    for (_, s, arm), r in ledgers[0].items():
        path = ledgers[1]["original", s, arm]
        complete = ("original", s, arm) in tables["roots"]
        if not (
            complete
            == (r["complete"] == "1")
            == (path["complete"] == "1")
            == (int(r["saved_steps"]) == 2000)
            and path["steps"] == r["saved_steps"]
        ):
            raise ValueError("inconsistent attempt ledger")
        if not complete or int(path["miss"]) or int(path["row_miss"]):
            missed.append(
                dict(
                    arm=arm,
                    seed=s,
                    complete=int(complete),
                    steps=path["steps"],
                    missed_steps=path["miss"],
                    missed_rows=path["row_miss"],
                )
            )
    return tables, missed


def compute(root=ROOT):
    tables, missed = load_inputs(root)
    results = {
        k: []
        for k in ("summary", "layouts", "pairs", "weights", "reweighting", "subsets")
    }
    results["exceptions"] = missed
    for name, contrasts in ROSTER.items():
        table = tables[name]
        worlds = (
            LAYOUTS
            if name in ("replay", "policy")
            else ("original",)
            if name == "roots"
            else (ROOM,)
        )
        for contrast, weights in contrasts.items():
            if abs(sum(weights.values())) > TOL:
                raise ValueError("nonzero weight total")
            for arm, v in weights.items():
                results["weights"].append(
                    dict(study=name, contrast=contrast, arm=arm, weight=v)
                )
            for metric in METRICS:
                if metric == "probe" and name == "roots":
                    continue
                key = dict(
                    study=name,
                    contrast=contrast,
                    metric=metric,
                    unit="mbit" if metric in ("probe", "test") else "pp",
                )
                matrix = np.zeros((len(worlds), 5))
                for a, weight in weights.items():
                    matrix += weight * np.array(
                        [[score(table[w, s, a], metric) for s in SEEDS] for w in worlds]
                    )
                results["subsets"].append(dict(**key, **subsets(matrix, worlds)))
                summary = panel_stats(matrix)
                results["summary"].append(dict(**key, **summary))
                for i, w in enumerate(worlds):
                    results["layouts"].append(
                        dict(
                            **key,
                            layout=w,
                            mean=matrix[i].mean(),
                            **counts(matrix[i]),
                            low=matrix[i].min(),
                            high=matrix[i].max(),
                        )
                    )
                    for j in SEEDS:
                        results["pairs"].append(
                            dict(**key, layout=w, seed=j, gain=matrix[i, j])
                        )
                if metric == "active":
                    # Pool each arm's own denominators to expose ratio sensitivity.
                    pooled = 0.0
                    for arm, weight in weights.items():
                        arm_cases = [
                            table[w, s, arm] for w, s in product(worlds, SEEDS)
                        ]
                        total_counts = [
                            int(c.get("active", c.get("active_clones")))
                            for c in arm_cases
                        ]
                        pooled += weight * np.average(
                            [score(c, metric) for c in arm_cases], weights=total_counts
                        )
                    results["reweighting"].append(
                        dict(
                            **key,
                            balanced=summary["mean"],
                            pooled=pooled,
                            change=pooled - summary["mean"],
                        )
                    )
    adjust(results["summary"])
    return results


def save(output, results):
    output.mkdir(exist_ok=True, parents=True)
    manifest = {"inputs": PINS, "outputs": {}}
    for stem, rows in results.items():
        path = output / (stem + ".csv")
        with path.open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        key: format(v, ".12g")
                        if isinstance(v, (float, np.floating))
                        else v
                        for key, v in row.items()
                    }
                )
        manifest["outputs"][path.name] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "rows": len(rows),
        }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=DEFAULT)
    args = parser.parse_args()
    results = compute()
    save(args.output, results)
    print({k: len(v) for k, v in results.items()})
