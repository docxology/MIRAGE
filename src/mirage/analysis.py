"""Paired endpoint contrasts. The replicate for inference is the world."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product
from math import comb, fsum, isfinite
from pathlib import Path
from statistics import fmean, median

from .engine import atomic
from .environments import generate
from .protocol import roster, slots
from .progress import masked_outcome, outcome_counts

PLANNED = {"historical": 5, "development": 12, "heldout": 48}
SEEDS = range(5)
ACROSS = ("fresh_mass", "accuracy", "pair_rate", "coverage", "localization")
SHARED = ("next_bits", "multistep_bits", "localization")
METRICS = (
    "fresh_mass",
    "accuracy",
    "navigation",
    *SHARED,
    "independent",
    "pair_rate",
    "coverage",
)
RATES = {
    "fresh_mass",
    "pair_rate",
    "coverage",
    "accuracy",
    "navigation",
    "localization",
}
# Canonical fits only. Six branches aliases cannot count as independent measurements.
CANONICAL = {
    arm: job.study for job in roster() if job.study != "local" for arm in job.arms
}


def _contrasts() -> tuple[tuple[str, str, str, str], ...]:
    comparisons = []

    def compare(arms: str, ref: str) -> None:
        for arm in arms.split():
            if arm != ref:
                comparisons.append((CANONICAL[arm], arm, CANONICAL[ref], ref))

    compare(
        "post post_match post_shuffle post_shuffle_match post_unit root root_matched sqrt_signal_logit em eg gru transformer",
        "logit",
    )
    compare("post", "post_shuffle")
    compare("post_match", "post_shuffle_match")
    compare("post_match", "post")
    compare("post", "sqrt_signal_logit")
    compare("gru", "transformer")
    compare("em eg gru transformer post", "root")

    compare(
        "guard veto guard_early guard_late clear abs_memory gauge rare_guard common_guard logit_matched guard_matched p_signal_root root_matched",
        "root",
    )
    compare("guard_slow veto_slow clear_slow abs_slow", "root_matched")
    compare("hell_guard hell_veto hell_abs", "hell_root")
    compare("gauge", "abs_memory")
    compare("p_signal_guard", "p_signal_root")
    compare("p_signal_guard", "guard")
    for prefix in ("half_", "twice_", "pool_", "rotate_", "eps12_", "eps300_"):
        compare(prefix + "root", prefix + "logit")
    for prefix in ("eps12_", "eps300_"):
        compare(prefix + "p_signal_root", prefix + "root")
        compare(prefix + "sqrt_signal_logit", prefix + "logit")
    for arm, ref in [
        ("root_vs_logit", "row_logit"),
        ("root_vs_guard", "row_guard"),
        ("rate_root_vs_logit", "rate_logit"),
        ("rate_root_vs_guard", "rate_guard"),
        ("fixed_root", "fixed_logit"),
    ]:
        compare(arm, ref)
    for suffix in ("", "F"):
        for arm, ref in (
            ("LR", "LL"),
            ("RL", "LL"),
            ("RR", "RL"),
            ("RR", "LR"),
            ("RR", "LL"),
        ):
            compare(arm + suffix, ref + suffix)
    for arm in ("LL", "LR", "RL", "RR"):
        compare(arm + "F", arm)

    replay = " ".join(arm for arm, study in CANONICAL.items() if study == "replay")
    compare(replay, "DDD")
    compare(replay, "RRR")
    compare("donor", "logit")
    compare("RRZ", "DDZ")
    compare("RRM RRV", "RRD")
    compare("fix_DRR", "DRR")
    compare("fix_RRV", "RRV")
    compare("coherent usage rank pose", "posterior")
    compare("rank", "coherent")
    compare("rank", "gini")
    compare("soft", "marginal")
    compare("online32", "Rlate")
    compare("midonly", "midout")
    compare("R500", "R100")
    compare("D100", "D500")
    for delay in ("100", "500", "swap", "late", "early", "block"):
        compare("R" + delay, "D" + delay)
    return tuple(dict.fromkeys(comparisons))


CONTRASTS = _contrasts()


@dataclass(frozen=True)
class Contrast:
    arm: str
    reference: str
    terms: tuple[str, ...]
    weights: tuple[float, ...]

    def metrics(self) -> tuple[str, ...]:
        if self.terms[0].startswith("visual/"):
            return ("localization",) if self.arm in {"gru", "transformer"} else ACROSS
        return SHARED if {"gru", "transformer"}.intersection(self.terms) else METRICS


ACROSS_EFFECTS = tuple(
    Contrast(name, "symbolic", ("visual/" + name, "symbolic/" + name), (1, -1))
    for name in CANONICAL
) + (
    Contrast(
        "post",
        "logit",
        ("visual/post", "visual/logit", "symbolic/post", "symbolic/logit"),
        (1, -1, -1, 1),
    ),
)


def _factorials():
    # Order corners 00, 01, 10, 11. The first digit selects the allocation.
    for label, arms, first, second in [
        ("policy", ("LL", "LR", "RL", "RR"), "allocation", "direction"),
        ("policy_F", ("LLF", "LRF", "RLF", "RRF"), "allocation", "direction"),
        ("moments", ("RRD", "RRV", "RRM", "RRR"), "prior_m", "prior_v"),
        ("repaired_moments", ("RRD", "fix_RRV", "RRM", "RRR"), "prior_m", "prior_v"),
    ]:
        yield Contrast(first, label, arms, (-0.5, -0.5, 0.5, 0.5))
        yield Contrast(second, label, arms, (-0.5, 0.5, -0.5, 0.5))
        yield Contrast("interaction", label, arms, (1, -1, -1, 1))
        yield Contrast("gap", label, arms, (-1, 0, 0, 1))

    # Arithmetic attribution over six switch orders, requiring every corner
    # even for the gap. Thus all contributions use identical observations.
    corners = list(product("DR", repeat=3))
    codes = tuple("".join(c) for c in corners)
    windows = ("DDD", "D500", "midonly", "D100", "R100", "midout", "R500", "RRR")
    for label, arms, factors in [
        ("inputs", codes, ("base", "gradient", "history")),
        (
            "repaired_inputs",
            tuple("fix_DRR" if c == "DRR" else c for c in codes),
            ("base", "gradient", "history"),
        ),
        ("windows", windows, ("early", "middle", "late")),
    ]:
        for i, factor in enumerate(factors):
            weights = []
            for corner in corners:
                others = corner.count("R") - int(corner[i] == "R")
                weights.append(
                    (1 if corner[i] == "R" else -1) / (6 if others == 1 else 3)
                )
            yield Contrast(factor, label, arms, tuple(weights))
        yield Contrast("gap", label, arms, (-1, 0, 0, 0, 0, 0, 0, 1))
    for code in ("swap", "late", "early", "block"):
        yield Contrast(
            "gap_change", code, ("R" + code, "D" + code, "RRR", "DDD"), (1, -1, -1, 1)
        )


EFFECTS = tuple(Contrast(x, y, (x, y), (1, -1)) for _, x, _, y in CONTRASTS) + tuple(
    _factorials()
)


def table(file: Path, rows: list[dict], default: tuple[str, ...] = ()) -> None:
    keys = list(
        dict.fromkeys(k for row in rows for k in row if k != "diagnostic")
    ) or list(default)
    with file.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _median_interval(data: list[float]) -> tuple[float | None, float | None]:
    """Exact central order-statistic interval under independent sampling."""
    ordered = sorted(data)
    n = len(ordered)
    tail = 0
    k = 0
    while k < n and 40 * (tail + comb(n, k)) <= 2**n:
        tail += comb(n, k)
        k += 1
    return (ordered[k - 1], ordered[-k]) if k else (None, None)


def _estimate(values: dict[str, list[float]]) -> dict:
    complete = {w: v for w, v in values.items() if len(v) == len(SEEDS)}
    wm = [fmean(v) for v in complete.values()]
    omit_w = (
        [fmean(wm[:i] + wm[i + 1 :]) for i in range(len(wm))] if len(wm) > 1 else []
    )
    omit_s = (
        [fmean(fmean(v[:i] + v[i + 1 :]) for v in complete.values()) for i in SEEDS]
        if wm
        else []
    )
    lo, hi = _median_interval(wm)
    return {
        "worlds": len(wm),
        "effect": fmean(wm) if wm else None,
        "median": median(wm) if wm else None,
        "median_nominal95_low": lo,
        "median_nominal95_high": hi,
        "positive": sum(v > 0 for v in wm),
        "negative": sum(v < 0 for v in wm),
        "ties": wm.count(0.0),
        "omit_world_low": min(omit_w, default=None),
        "omit_world_high": max(omit_w, default=None),
        "omit_seed_low": min(omit_s, default=None),
        "omit_seed_high": max(omit_s, default=None),
    }


def _pair(fits: dict, contrast: Contrast) -> tuple[str, dict]:
    rows = [fits[a] for a in contrast.terms if a in fits]
    if any(r["status"] != "complete" for r in rows):
        return "failed", {}
    if len(rows) != len(contrast.terms):
        return "missing", {}
    if any(r.get("updates") != 2000 for r in rows):
        return "short", {}
    deltas = {}
    for metric in contrast.metrics():
        if all(r.get(metric) is not None for r in rows):
            deltas[metric] = fsum(
                r[metric] * w for r, w in zip(rows, contrast.weights, strict=True)
            )
            if not isfinite(deltas[metric]):
                raise ValueError("nonfinite endpoint")
    return "scored", deltas


def _panel(split: str, track: str, cells: dict, contrast: Contrast, pairs, individual):
    key = dict(split=split, track=track, arm=contrast.arm, reference=contrast.reference)
    counts: Counter[str] = Counter()
    values: dict = defaultdict(lambda: defaultdict(list))
    for (world, seed), fits in sorted(cells.items()):
        status, deltas = _pair(fits, contrast)
        counts[status] += 1
        if status == "scored":
            pairs.writerow(dict(key, world=world, seed=seed, **deltas))
            for metric, value in deltas.items():
                values[metric][world].append(value)

    planned = PLANNED[split] * len(SEEDS)
    if len(cells) > planned:
        raise ValueError("excess study cells")
    counts["missing"] += planned - len(cells)
    for metric in contrast.metrics():
        worlds = values[metric]
        scored = sum(len(v) for v in worlds.values())
        estimate = _estimate(worlds)
        for w, series in sorted(worlds.items()):
            if len(series) == len(SEEDS):
                individual.writerow(
                    dict(key, metric=metric, world=w, effect=fmean(series))
                )
        # Worst-case completion bounds for the full design, including scored
        # seeds of partially observed worlds. No finite upper bound on losses.
        low = high = None
        if metric in RATES:
            radius = fsum(abs(x) for x in contrast.weights) / 2
            observed = fsum(v for series in worlds.values() for v in series)
            slack = radius * (planned - scored)
            low, high = (observed - slack) / planned, (observed + slack) / planned
        yield dict(
            key,
            metric=metric,
            **estimate,
            worlds_planned=PLANNED[split],
            pairs_planned=planned,
            pairs_scored=scored,
            pairs_failed=counts["failed"],
            pairs_short=counts["short"],
            pairs_missing=counts["missing"],
            pairs_unscored=counts["scored"] - scored,
            pairs_incomplete_world=scored - len(SEEDS) * estimate["worlds"],
            roster_low=low,
            roster_high=high,
        )


def _cross_tracks(destination: Path, panels: dict, splits: list[str]) -> None:
    results = []
    with (
        (destination / "track_pairs.csv").open("w", newline="") as f,
        (destination / "track_by_world.csv").open("w", newline="") as g,
    ):
        common = ("split", "track", "arm", "reference", "world")
        pairs = csv.DictWriter(f, (*common, "seed", *ACROSS))
        individual = csv.DictWriter(g, (*common, "metric", "effect"))
        pairs.writeheader()
        individual.writeheader()
        for split in splits:
            merged: dict = defaultdict(dict)
            for track in ("visual", "symbolic"):
                for cell, fits in panels[split, track].items():
                    merged[cell].update({track + "/" + k: v for k, v in fits.items()})
            for contrast in ACROSS_EFFECTS:
                results.extend(
                    _panel(
                        split,
                        "visual_minus_symbolic",
                        merged,
                        contrast,
                        pairs,
                        individual,
                    )
                )
    table(destination / "track_effects.csv", results)


def _require_full_keys(rows: list[dict]) -> None:
    """Secondary guard. Disk receipts and canonical worlds are checked by the CLI."""
    sites = {w.name: w.split for w in generate()}
    plan = set(slots())
    count = sum(PLANNED.values()) * len(SEEDS) * 2 * len(plan)
    if len(rows) != count:
        raise ValueError("unverified partial panel cannot be finalized")
    keys = set()
    for row in rows:
        ref = (row["study"], row["arm"])
        identity = row["world"], row["track"], row["seed"], ref
        if (
            identity in keys
            or ref not in plan
            or sites.get(row["world"]) != row["split"]
            or row["track"] not in ("symbolic", "visual")
            or row["seed"] not in SEEDS
            or row["status"] not in ("complete", "numerical_failure")
            or (
                row["study"] != "local"
                and row["status"] == "complete"
                and row.get("updates") != 2000
            )
        ):
            raise ValueError("invalid full panel")
        keys.add(identity)


def summarize(rows: list[dict], destination: Path, *, final: bool = False) -> dict:
    """Aggregate validated campaign.read input. The CLI checks final receipts."""
    from . import metric_export

    if final:
        _require_full_keys(rows)
    splits = [key for key in PLANNED if final or key != "heldout"]
    destination.mkdir(parents=True, exist_ok=True)
    public = [r for r in rows if final or r["split"] != "heldout"]
    panels: dict = defaultdict(lambda: defaultdict(dict))
    for row in public:
        if row.get("reused_from") or row["study"] == "local":
            continue
        cell = panels[row["split"], row["track"]][row["world"], row["seed"]]
        arm = row["arm"]
        if (
            CANONICAL.get(arm) != row["study"]
            or arm in cell
            or row["seed"] not in SEEDS
            or row["track"] not in ("symbolic", "visual")
            or row["split"] not in PLANNED
        ):
            raise ValueError("unknown or duplicate study key")
        cell[arm] = row
        if row.get("fresh") is not None:
            if row.get("denominator") != 3 * row["poses"]:
                raise ValueError("incorrect pose-action denominator")
            cell[arm] = dict(row, pair_rate=row["fresh"] / row["denominator"])

    counts = outcome_counts(public)
    if final and counts["masked_supplements"]["absent"]:
        raise ValueError("absent eligible masked supplement")
    manifest = metric_export.export(public, destination)
    masked_rows = []
    keys = ("split", "track", "world", "seed", "study", "arm")
    for row in public:
        outcome = masked_outcome(row)
        if outcome:
            masked_rows.append(
                dict(
                    {k: row[k] for k in keys},
                    primary_status=row["status"],
                    outcome=outcome,
                    updates=row.get("masked_updates"),
                    reason=row.get("reason")
                    if outcome == "unavailable"
                    else row.get("masked_reason"),
                )
            )
    table(
        destination / "masked_outcomes.csv",
        masked_rows,
        (*keys, "primary_status", "outcome", "updates", "reason"),
    )
    default = ("split", "track", "world", "seed", "study", "arm", "status", "reason")
    table(destination / "endpoints.csv", public, default)
    table(
        destination / "failures.csv",
        [r for r in public if r["status"] != "complete"],
        default,
    )
    with (destination / "records.jsonl").open("w") as f:
        for r in public:
            print(json.dumps(r, allow_nan=False, sort_keys=True), file=f)
    table(
        destination / "contrast_weights.csv",
        [
            dict(
                arm=c.arm,
                reference=c.reference,
                study=CANONICAL[term],
                endpoint=term,
                weight=weight,
            )
            for c in EFFECTS
            for term, weight in zip(c.terms, c.weights, strict=True)
        ],
    )
    with (
        (destination / "paired.csv").open("w", newline="") as f,
        (destination / "by_world.csv").open("w", newline="") as g,
    ):
        common = ("split", "track", "world")
        names = ("arm", "reference")
        pairs = csv.DictWriter(f, (*common, "seed", *names, *METRICS))
        individual = csv.DictWriter(g, (*common, *names, "metric", "effect"))
        pairs.writeheader()
        individual.writeheader()
        results = [
            row
            for split in splits
            for track in ("symbolic", "visual")
            for contrast in EFFECTS
            for row in _panel(
                split, track, panels[split, track], contrast, pairs, individual
            )
        ]
    table(destination / "world_effects.csv", results)
    _cross_tracks(destination, panels, splits)
    summary = {
        **counts,
        "metric_exports": manifest,
        "status": "reconciled" if final else "interim",
        "records": len(rows),
        "exported": len(public),
        "status_counts": dict(Counter(r["status"] for r in public)),
        "reused": sum("reused_from" in r for r in public),
        "complete_seed_contrasts": sum(r["worlds"] > 0 for r in results),
    }
    atomic(destination / "inventory.json", summary)
    return summary
