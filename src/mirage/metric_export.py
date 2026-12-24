"""Typed campaign scores. Never join a raw 'accuracy' column across studies."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from statistics import fmean

from .scoring import MAP_SPLIT, validate_supplement

LEGACY = "mirage.legacy.v1"
CURRENT = "mirage.rc4.v1"
IDENTITY = ("split", "track", "world", "seed", "study", "arm", "updates")
KEYS = (
    *IDENTITY,
    "variant",
    "score_schema",
    "metric_id",
    "scoring_split",
    "units",
    "denominator_unit",
    "denominator",
    "score",
)
RESTART_SPLIT = "restarts101x99_91001_91002"
# The ID determines the scale, scoring data and observation unit.
SCHEMA = {
    "active_clone_accuracy": ("test999", "fraction", "active_clone_action"),
    "fixed_pair_accuracy": (MAP_SPLIT, "fraction", "pose_action"),
    "fixed_pair_mass": (MAP_SPLIT, "fraction", "pose_action"),
    "fixed_pair_coverage": (MAP_SPLIT, "fraction", "pose_action"),
    "fixed_pair_ceiling": (MAP_SPLIT, "fraction", "pose_action"),
    "pose_complete_accuracy": (RESTART_SPLIT, "fraction", "pose_action"),
    "pose_complete_mass": (RESTART_SPLIT, "fraction", "pose_action"),
    "pose_complete_coverage": (RESTART_SPLIT, "fraction", "pose_action"),
    "pose_complete_ceiling": (RESTART_SPLIT, "fraction", "pose_action"),
    "navigation_opposite": (MAP_SPLIT, "fraction", "goal"),
    "navigation_all_pairs": (MAP_SPLIT, "fraction", "ordered_nonself_pair"),
    "navigation_by_distance": (MAP_SPLIT, "fraction", "ordered_nonself_pair"),
    "next_bits": ("probe", "bits", "transition"),
    "independent_bits": ("probe", "bits", "transition"),
    "test_bits": ("test999", "bits", "transition"),
    "multistep_bits": ("probe", "bits", "forecast_window"),
    "localization": ("probe", "fraction", "post_burn_in_position"),
    "localization_ceiling": ("probe", "fraction", "post_burn_in_position"),
}


def check_schema(rows: list[dict]) -> None:
    """Validate before emitting any campaign summaries or comparing arms."""
    versions = set()
    for row in rows:
        if row["study"] == "local" or row["status"] != "complete":
            continue
        if "metric_id" in row or "metric" in row:
            raise ValueError("expected campaign records, not metric or transfer rows")
        version = row.get("score_schema", LEGACY)
        if version == CURRENT:
            validate_supplement(row, row["poses"])
        elif version != LEGACY or any(
            k in row
            for k in (
                "map_schema",
                "active_clone_accuracy",
                "fixed_pair_accuracy",
                "fixed_pair_metric",
                "masked_status",
            )
        ):
            raise ValueError("unknown or incomplete campaign metric schema")
        elif "accuracy" in row and not all(
            key in row for key in ("active", "fresh", "denominator", "poses")
        ):
            raise ValueError(
                "ambiguous accuracy without active-clone or fixed-pair denominator"
            )
        versions.add(version)
    if len(versions) > 1:
        raise ValueError("mixed campaign metric schemas")


def _measurement(identity, metric, score, count, variant="primary"):
    split, units, unit = SCHEMA[metric]
    if (
        type(count) is not int
        or count <= 0
        or type(score) not in (int, float)
        or not math.isfinite(score)
        or score < -1e-10
        or (units == "fraction" and score > 1 + 1e-10)
    ):
        raise ValueError(f"invalid score or denominator for {metric}")
    return dict(
        identity,
        variant=variant,
        metric_id=metric,
        scoring_split=split,
        units=units,
        denominator_unit=unit,
        denominator=count,
        score=score,
    )


def _rows(row, identity):
    for prefix, variant in (
        ("", "primary"),
        ("masked_", "masked_training"),
        ("support_only_", "uniform_support"),
    ):
        for metric, count in (
            ("next_bits", 8192),
            ("multistep_bits", 256),
            ("localization", 6144),
        ):
            key = prefix + metric
            if key in row:
                yield _measurement(identity, metric, row[key], count, variant)
    for key, metric, denominator in (
        ("localization_ceiling", "localization_ceiling", 6144),
        ("test_bits", "test_bits", 3800),
        ("independent", "independent_bits", 8192),
    ):
        if key in row:
            yield _measurement(identity, metric, row[key], denominator)
    if "fresh" not in row:
        return
    pairs = row["denominator"]
    if "accuracy" in row:
        yield _measurement(
            identity, "active_clone_accuracy", row["accuracy"], 3 * row["active"]
        )
    yield _measurement(identity, "fixed_pair_accuracy", row["fresh"] / pairs, pairs)
    for key in (
        "fresh_mass",
        "coverage",
        "fixed_pair_ceiling",
        "pose_complete_accuracy",
        "pose_complete_mass",
        "pose_complete_coverage",
        "pose_complete_ceiling",
    ):
        if key in row:
            metric = {
                "fresh_mass": "fixed_pair_mass",
                "coverage": "fixed_pair_coverage",
            }.get(key, key)
            yield _measurement(identity, metric, row[key], pairs)
    if "navigation" in row:
        yield _measurement(
            identity, "navigation_opposite", row["navigation"], row["poses"]
        )
    if "navigation_all_pairs" in row:
        yield _measurement(
            identity,
            "navigation_all_pairs",
            row["navigation_all_pairs"],
            row["navigation_pairs"],
        )


def mean_metric(rows: list[dict]) -> float:
    """Average seed fractions for one metric, world, arm, variant and horizon."""
    if not rows:
        raise ValueError("empty metric panel")
    labels = tuple(k for k in KEYS if k not in ("seed", "denominator", "score")) + (
        "distance",
    )
    expected = tuple(rows[0].get(k) for k in labels)
    seen = set()
    denominators = set()
    values = []
    for row in rows:
        metric = row["metric_id"]
        if (
            tuple(row.get(k) for k in labels) != expected
            or metric not in SCHEMA
            or row["score_schema"] not in (CURRENT, LEGACY)
            or (row["scoring_split"], row["units"], row["denominator_unit"])
            != SCHEMA[metric]
            or (metric == "navigation_by_distance") != ("distance" in row)
        ):
            raise ValueError("mixed metric, unit, split or design")
        seed = int(str(row["seed"]))
        if seed not in range(5) or seed in seen:
            raise ValueError("invalid or duplicate seed")
        seen.add(seed)
        count = int(str(row["denominator"]))
        value = float(row["score"])
        _measurement({}, metric, value, count)
        denominators.add(count)
        if len(denominators) > 1 and metric != "active_clone_accuracy":
            raise ValueError("incompatible denominators in one design")
        values.append(value)
    return fmean(values)


def export(rows: list[dict], destination: Path) -> dict[str, int]:
    """Stream the validated panel. Do not materialize millions of route rows."""
    check_schema(rows)
    aliases = {
        "active_clone_accuracy": "accuracy",
        "fixed_pair_accuracy": "pair_rate",
        "fixed_pair_mass": "fresh_mass",
        "fixed_pair_coverage": "coverage",
        "navigation_opposite": "navigation",
        "next_bits": "next_bits",
        "multistep_bits": "multistep_bits",
        "localization": "localization",
        "independent_bits": "independent",
    }
    with (destination / "metric_dictionary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            (
                "metric_id",
                "scoring_split",
                "units",
                "denominator_unit",
                "legacy_campaign_contrast",
            )
        )
        for metric, description in SCHEMA.items():
            writer.writerow((metric, *description, aliases.get(metric, "")))
    totals = {"measurements": 0, "distance_strata": 0}
    with (
        (destination / "campaign_metrics.csv").open(
            "w", encoding="utf-8", newline=""
        ) as f,
        (destination / "campaign_navigation.csv").open(
            "w", encoding="utf-8", newline=""
        ) as g,
    ):
        scores = csv.DictWriter(f, KEYS, lineterminator="\n")
        distances = csv.DictWriter(g, (*KEYS, "distance", "hits"), lineterminator="\n")
        scores.writeheader()
        distances.writeheader()
        for row in rows:
            if (
                row["study"] == "local"
                or row["status"] != "complete"
                or row.get("reused_from")
            ):
                continue
            identity = {k: row[k] for k in IDENTITY}
            identity["score_schema"] = row.get("score_schema", LEGACY)
            for record in _rows(row, identity):
                scores.writerow(record)
                totals["measurements"] += 1
            for distance, (n, hit) in enumerate(
                zip(
                    row.get("navigation_distance_counts", ()),
                    row.get("navigation_distance_hits", ()),
                    strict=True,
                )
            ):
                if n:
                    item = _measurement(identity, "navigation_by_distance", hit / n, n)
                    distances.writerow(dict(item, distance=distance, hits=hit))
                    totals["distance_strata"] += 1
    return totals
