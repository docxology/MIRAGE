"""Independent release checks on the portable evidence, without recompiling a trainer."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

from . import campaign, diagnostics, lineage, scoring
from .dataset import digest
from .engine import fingerprint, prerequisites
from .protocol import LINKS, roster, slots
from .environments import Encoder, describe, generate

PREVIEW_ENGINE = "5eb8ea3b4bb462b50d39bd2c29aaa2afce41044d80239219dbb7d699cc2eaf7c"
RC3_ENGINE = "82fefa3e765c7f585141c1a3ccbde89176aed387a41137bc4e35c89f1fd231d9"
PILOT_RC4 = "f278eae3243a13936b56f0207c6e8ffc9d735f5a63228862f5febea39fc74f80"
EARLY_RC4 = "c72f20bb6ccf1e9c121e59a47ff1ec20dae5b2dbbd7c63b6d28ec0dac32391e7"
LEGACY = {PREVIEW_ENGINE, RC3_ENGINE}
TOL = 1e-10
LOCAL_COUNTS = {
    "probes": {"probes_rows": 280, "prospective_rows": 35},
    "extra": {"extra_rows": 192},
    "exchange": {"exchange_rows": 24},
}
SCORES = (
    "accuracy",
    "active",
    "fresh",
    "fresh_mass",
    "coverage",
    "unseen_sources",
    "navigation",
    "next_bits",
    "independent",
    "localization",
    "test_bits",
    "multistep_bits",
)


def _design(root: Path) -> dict:
    design = json.loads((root / "protocol.json").read_text())
    steps = design["steps"]
    v = design.get("version")
    if (
        type(steps) is not int
        or not 1 <= steps <= 2000
        or type(v) is not int
        or not (
            (v == 1 and design.get("engine") in LEGACY)
            or (
                v == 2
                and (
                    design.get("engine") == EARLY_RC4
                    or (
                        design.get("engine") in (fingerprint(), PILOT_RC4)
                        and design.get("portable_inputs") is True
                    )
                )
                and isinstance(design.get("compiler"), str)
                and design["compiler"].strip()
            )
        )
    ):
        raise ValueError("unrecognized study design or engine")
    planned = slots(steps)
    expected = {
        "common_checkpoints": [0, 10, 50, 200, 500, 1000, 1500]
        if steps == 2000
        else [],
        "primary": "paired fresh_mass at step 2000, post minus logit, heldout, by track",
        "controls": [
            "post_match",
            "post_shuffle",
            "post_shuffle_match",
            "post_unit",
            "sqrt_signal_logit",
            "root",
        ],
        "batch": 64,
        "horizon": 32,
        "clones": 32,
        "actions": 3,
        "seeds": list(range(5)),
        "splits": {"development": 12, "heldout": 48, "historical": 5},
        "full_budget": steps == 2000,
        "expected_slots": 650 * len(planned),
        "slots": [list(x) for x in planned],
    }
    if any(
        json.dumps(design.get(k), sort_keys=True) != json.dumps(v, sort_keys=True)
        for k, v in expected.items()
    ):
        raise ValueError("unrecognized study design or engine")
    return design


def _number(
    row: dict,
    name: str,
    low: float = 0,
    high: float = math.inf,
    *,
    integer: bool = False,
):
    x = row.get(name)
    if x is None:
        raise ValueError(f"missing score {name}")
    if type(x) not in ((int,) if integer else (int, float)):
        raise ValueError(f"invalid type or missing score {name}")
    if not math.isfinite(x):
        raise ValueError(f"nonfinite outcome {name}")
    if not low <= x <= high:
        raise ValueError(f"out of range {name}")
    return x


def _finite(obj):
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError("nonfinite outcome")
    if isinstance(obj, dict):
        for value in obj.values():
            _finite(value)
    if isinstance(obj, list):
        for value in obj:
            _finite(value)


def _clocks(row: dict, steps: int) -> None:
    if "reused_from" in row:
        return  # Complete object equality to its source is checked separately.
    total = _number(row, "group_seconds")
    if (
        row.get("timing_scope") not in ("single", "group")
        or row.get("seconds") != total
    ):
        raise ValueError("invalid timing scope or duration")
    training = _number(row, "train_seconds", 0, total + 1e-9)
    evaluated = row["study"] != "local" and (
        row["status"] == "complete" or row.get("phase") == "evaluate"
    )
    if evaluated:
        _number(row, "evaluation_seconds", 0, total + 1e-9)
    if row["arm"] in ("gru", "transformer"):
        _number(row, "checkpoint_seconds", 0, total + 1e-9)
    for key in ("evaluation_seconds", "checkpoint_seconds"):
        if row.get(key) is not None:
            training += _number(row, key)
    if training > total + 1e-8:
        raise ValueError("component durations exceed total time")
    if row["status"] == "numerical_failure":
        if row.get("phase") not in ("train", "evaluate"):
            raise ValueError("invalid failure phase")
        if "failed_update" in row:
            update = _number(row, "failed_update", 1, steps, integer=True)
            if row.get("updates") != update - 1:
                raise ValueError("invalid failure step")


def _count_grid(row: dict, key: str, total: int):
    hits = _number(row, key, 0, 1) * total
    if abs(hits - round(hits)) > 1e-8:
        raise ValueError(f"rate incompatible with count: {key}")


@lru_cache(maxsize=325)
def _localization_design(world: str, seed: int):
    # Symbolic and visual runs share the very same pose streams. Only labels
    # retained after burn-in in complete windows enter the localization task.
    i, w = lineage._worlds()[world]

    def positions(length, stream):
        labels = w.walk(length, stream)[2]
        return labels[: ((len(labels) - 1) // 32) * 32].reshape(-1, 32)[:, 8:].ravel()

    known = set(positions(10000, 91001))
    probe = positions(8193, 700000 + 100 * i + seed)
    return len(w.obs) - len(known), sum(p in known for p in probe) / len(probe)


def _check_parents(cell: dict, steps: int):
    """Replay the engine's canonical prerequisite order, independent of disk order."""
    failures: dict[str, dict] = {}
    for job in roster(steps):
        parent = next((failures[k] for k in prerequisites(job) if k in failures), None)
        for arm in job.arms:
            row = cell.get((job.study, arm))
            if row is None:
                continue
            if parent is None:
                if (
                    any(
                        k in row
                        for k in ("blocked_by", "failure_kind", "parent_reason")
                    )
                    or row.get("attempted") is False
                ):
                    raise ValueError(
                        "unavailable_parent without an earlier failed training prerequisite"
                    )
            else:
                key = parent["study"] + "/" + parent["arm"]
                expected = dict(
                    status="numerical_failure",
                    phase="train",
                    failure_kind="unavailable_parent",
                    blocked_by=key,
                    parent_reason=parent["reason"],
                    reason=f"unavailable after {key}: {parent['reason']}",
                    updates=0,
                    group_seconds=0,
                    train_seconds=0,
                    seconds=0,
                    timing_group=job.mode + "/" + job.code,
                )
                if (
                    row.get("attempted") is not False
                    or any(row.get(k) != v for k, v in expected.items())
                    or row.get("evaluation_seconds") is not None
                    or row.get("checkpoint_seconds") is not None
                    or "failed_update" in row
                ):
                    raise ValueError("incorrect unavailable_parent or blocked_by")
        source = cell.get((job.study, job.arms[0]))
        if (
            source
            and source["status"] == "numerical_failure"
            and source.get("phase") == "train"
        ):
            failures[job.code] = source


def _metric_checks(row: dict, steps: int, v: int):
    _finite(row)
    if row["status"] not in ("complete", "numerical_failure"):
        raise ValueError("unknown terminal state")
    if v == 2:
        _clocks(row, steps)
    if row.get("seconds") is not None:
        _number(row, "seconds")
    if row["status"] == "numerical_failure":
        if not isinstance(row.get("reason"), str) or not row["reason"].strip():
            raise ValueError("failure without reason")
        if "updates" in row:
            _number(row, "updates", 0, steps, integer=True)
        if any(k in row for k in SCORES):
            raise ValueError("failure with outcome scores")
        return
    arm = row["arm"]
    if row["study"] == "local":
        if any(
            type(row.get(k)) is not int or row[k] != n
            for k, n in LOCAL_COUNTS[arm].items()
        ):
            raise ValueError("unexpected checkpoint counts")
        return
    _number(row, "updates", steps, steps, integer=True)
    _count_grid(row, "localization", 6144)
    for key in ("next_bits", "multistep_bits"):
        _number(row, key, -1e-12)
    if arm not in ("gru", "transformer"):
        n = row["poses"]
        denom = _number(row, "denominator", 3 * n, 3 * n, integer=True)
        active = _number(row, "active", 1, 32 * row["symbols"], integer=True)
        hits = _number(row, "fresh", 0, denom, integer=True)
        unseen = _number(row, "unseen_sources", 0, n, integer=True)
        covered = _number(row, "coverage", 0, 1)
        accuracy = _number(row, "accuracy", 0, 1)
        mass = _number(row, "fresh_mass", 0, 1 + TOL)
        _number(row, "navigation", 0, 1)
        _number(row, "test_bits", -1e-12)
        _number(row, "mean_tv", 0, 1 + TOL)
        _number(row, "mean_movement_error")
        if abs(_number(row, "independent", -1e-12) - row["next_bits"]) > 1e-9:
            raise ValueError("independent and common forward scores differ")
        if (
            hits / denom > covered + TOL
            or mass > covered + TOL
            or covered > 1 - unseen / n + TOL
        ):
            raise ValueError("inconsistent coverage, hit count or mass")
        for rate, count in (
            (covered, denom),
            (accuracy, 3 * active),
            (row["navigation"], n),
        ):
            if abs(rate * count - round(rate * count)) > 1e-8:
                raise ValueError("rate incompatible with count")
        sha = row.get("sha256")
        if (
            not isinstance(sha, str)
            or len(sha) != 64
            or set(sha) - set("0123456789abcdef")
        ):
            raise ValueError("incorrect matrix hash")
    else:
        _number(row, "parameters", 1, integer=True)
    if v == 2:
        scoring.validate_supplement(row, row["poses"])
        _count_grid(row, "localization_ceiling", 6144)
        if row.get("masked_status") == "complete":
            _count_grid(row, "masked_localization", 6144)
        if arm not in ("gru", "transformer"):
            _count_grid(row, "pose_complete_coverage", 3 * row["poses"])
        missing, upper = _localization_design(row["world"], row["seed"])
        if (
            row["localization_missing_labels"] != missing
            or abs(row["localization_ceiling"] - upper) > 1e-12
        ):
            raise ValueError("incorrect localization design ceiling or missing labels")


def _results(rows: list[dict], design: dict):
    steps = design["steps"]
    v = design["version"]
    cell = {}
    allowed = set(slots(steps))
    for row in rows:
        key = (row["study"], row["arm"])
        if key not in allowed or key in cell:
            raise ValueError("unexpected result metadata")
        cell[key] = row
    matrices: dict[str, dict] = {}
    for (study, arm), row in cell.items():
        if study == "branches" and arm in LINKS:
            source = (
                "replay" if LINKS[arm] in ("RRR", "DDD") else "mechanism",
                LINKS[arm],
            )
            if source not in cell:
                raise ValueError("missing shared reference")
            alias = dict(
                cell[source],
                arm=arm,
                study=study,
                seconds=0,
                reused_from="/".join(source),
            )
            if v == 2:
                alias.update(seconds=None, timing_scope="reuse")
            if row != alias:
                raise ValueError("inconsistent shared reference")
        elif "reused_from" in row:
            raise ValueError("unexpected shared reference")
        _metric_checks(row, steps, v)
        if row["status"] != "complete":
            continue
        if arm in ("self", "donor", "post_unit"):
            control = ("replay", "RRR") if arm == "self" else ("mechanism", "logit")
            if row["sha256"] != cell.get(control, {}).get("sha256"):
                raise ValueError("exact control diverged")
        if "sha256" in row:
            other = matrices.setdefault(row["sha256"], row)
            if v == 2:
                # Same transition matrix and streams imply exactly the same
                # deterministic scores. Training traces and clocks may differ.
                for k in set(row) | set(other):
                    if (
                        k in SCORES
                        or k == "denominator"
                        or k.endswith("_floor_count")
                        or k.startswith(
                            (
                                "active_clone_",
                                "fixed_pair_",
                                "navigation_",
                                "pose_complete_",
                                "unseen_",
                                "missing_",
                                "additional_excluded_",
                                "excluded_",
                                "localization_",
                                "next_",
                                "multistep_",
                                "map_",
                                "score_",
                                "scoring_",
                            )
                        )
                    ):
                        if row.get(k) != other.get(k):
                            raise ValueError(f"same matrix with different {k}")
                if "diagnostic" in row and "diagnostic" in other:
                    for k in ("edges", "clones"):
                        if row["diagnostic"].get(k) != other["diagnostic"].get(k):
                            raise ValueError(f"same matrix with different {k}")
                continue
            for k in SCORES:
                a, b = row[k], other[k]
                if (
                    a != b
                    if isinstance(a, int)
                    else not math.isclose(a, b, abs_tol=1e-12, rel_tol=1e-12)
                ):
                    raise ValueError(f"same matrix with different {k}")

    if v == 2:
        _check_parents(cell, steps)


def _file_slots(folder: Path, steps: int):
    """The filename identifies the producing job, including reused references."""
    jobs = {f"{j.mode}-{j.code}.json": j for j in roster(steps)}
    for path in folder.glob("*-*.json"):
        if path.name not in jobs:
            raise ValueError("unexpected condition file")
        job = jobs[path.name]
        expected = {(job.study, a) for a in job.arms} | {
            ("branches", alias) for alias, arm in LINKS.items() if arm in job.arms
        }
        members = json.loads(path.read_text())
        if {(x["study"], x["arm"]) for x in members} != expected:
            raise ValueError("result grouped with wrong condition")


def validate_cell(
    folder: Path, rows: list[dict], steps: int, strict: bool, receipt: dict | None
) -> None:
    """One validation path for the worker, resume, strict reader and partial consumers."""
    root = folder.parents[3]
    design = _design(root)
    if (
        design["steps"] != steps
        or digest(root / "protocol.json")
        != (root / "protocol.sha256").read_text().strip()
        or (strict and receipt is None)
    ):
        raise ValueError("protocol or receipt mismatch")
    _file_slots(folder, steps)
    before = lineage.verify(root, folder, design, rows, receipt)
    _results(rows, design)
    diagnostics.inspect(
        root, rows, legacy=design["engine"] == PREVIEW_ENGINE, baselines=before
    )


def validate(root: Path, rows: list[dict]) -> None:
    """Check the design and the visible table, also for preassembled review data."""
    design = _design(root)
    worlds = {w.name: (i, w) for i, w in enumerate(generate())}
    session = json.loads((root / "worlds.json").read_text())
    inventory = {(w["name"], w["track"]): w for w in session}
    if len(session) != 130 or set(inventory) != {
        (w, t) for w in worlds for t in ("symbolic", "visual")
    }:
        raise ValueError("unexpected world inventory")
    encoder = Encoder.load(root / "encoder.npz")
    development = {name for name, (_, w) in worlds.items() if w.split == "development"}
    if (
        len(encoder.training_worlds) != 12
        or set(encoder.training_worlds) != development
    ):
        raise ValueError("encoder training worlds")
    for (name, track), entry in inventory.items():
        world = worlds[name][1]
        oracle = describe(world if track == "symbolic" else encoder.encode(world))
        if track == "visual":
            for metric in ("pca_mse", "codebook_mse"):
                observed = entry["visual"].pop(metric)
                expected_value = oracle["visual"].pop(metric)
                if not math.isclose(
                    observed, expected_value, rel_tol=1e-8, abs_tol=1e-13
                ):
                    raise ValueError("visual reconstruction error")
        if entry != oracle:
            raise ValueError("unexpected world definition")
    by_cell: dict[tuple, list[dict]] = {}
    for row in rows:
        name, track, seed = row["world"], row["track"], row["seed"]
        if (
            (name, track) not in inventory
            or type(seed) is not int
            or seed not in range(5)
        ):
            raise ValueError("unexpected result metadata")
        by_cell.setdefault((name, track, seed), []).append(row)
    for (name, track, seed), records in by_cell.items():
        folder = root / "cells" / track / name / str(seed)
        lineage.verify(root, folder, design, records, None)
        _results(records, design)


def checked_read(
    root: Path, *, final: bool = False, diagnostics_dir: Path | None = None
) -> list[dict]:
    """Validate all cells before writing any output, then apply the visibility policy."""
    rows = campaign.read(root, strict=final)
    design = _design(root)
    if final and (design["version"] != 2 or design["engine"] != fingerprint()):
        raise ValueError(
            "legacy preview is read-only and not eligible for final release"
        )
    validate(root, rows)
    if not final:
        rows = [r for r in rows if r["split"] != "heldout"]
    if diagnostics_dir:
        planned: set[tuple[str, str, str]] = set()
        if design["full_budget"]:
            planned = {
                (w["split"], w["track"], w["name"])
                for w in json.loads((root / "worlds.json").read_text())
                if final or w["split"] != "heldout"
            }
        diagnostics.inspect(
            root,
            rows,
            legacy=design["engine"] == PREVIEW_ENGINE,
            destination=diagnostics_dir,
            plan=planned,
        )
    return rows
