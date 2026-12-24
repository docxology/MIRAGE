"""Check the exact intervention grids and distinguish missing swaps from null effects."""

from __future__ import annotations

import csv
import gzip
import math
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean

STEPS = (10, 50, 200, 500, 1000, 1500)
EXCHANGES = tuple(product("LR", STEPS, ("usage", "index")))
STATES = ("estimated", "no_candidates", "no_feasible_swap", "equal_budgets")
PROPOSALS = ("logit", "post", "post_shuffle", "sqrt_signal_logit", "root")


def _load(path: Path, *, allow_empty: bool = False) -> list[dict]:
    with gzip.open(path, "rt", newline="", encoding="utf8") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(
            reader.fieldnames
        ):
            raise ValueError(f"invalid diagnostic columns {path.name}")
        records = list(reader)
    if (not records and not allow_empty) or any(
        None in r or None in r.values() for r in records
    ):
        raise ValueError(f"malformed diagnostic {path.name}")
    return records


def _number(r: dict, key: str) -> float:
    if key not in r:
        raise ValueError(f"missing {key}")
    value = float(r[key])
    if not math.isfinite(value):
        raise ValueError(f"nonfinite {key}")
    return value


def exchanges(path: Path, *, legacy: bool = False) -> list[dict]:
    records = _load(path)
    keys = [(r["teacher"], int(r["t"]), r["group"]) for r in records]
    if len(keys) != len(EXCHANGES) or set(keys) != set(EXCHANGES):
        raise ValueError("incomplete or duplicate exchange grid")
    for r in records:
        pairs, hits = int(r["pairs"]), int(r["swapped"])
        change, error = _number(r, "changed_tv"), _number(r, "max_pair_error")
        if not (0 <= hits <= pairs and 0 <= change <= 1 + 1e-10 and 0 <= error < 1e-14):
            raise ValueError("exchange count or conservation error")
        if not hits and (change or r["mean_usage_gap"]):
            raise ValueError("movement or mean without a swap")
        if hits and _number(r, "mean_usage_gap") < 0:
            raise ValueError("negative usage gap")
        expected = (
            "estimated"
            if change
            else "no_candidates"
            if not pairs
            else "no_feasible_swap"
            if not hits
            else "equal_budgets"
        )
        if legacy and "status" not in r:
            if not hits:
                raise ValueError("legacy exchange could not emit a zero-swap row")
            if not change:
                for col in ("adv_L", "adv_R", "adv"):
                    if _number(r, col) != 0:
                        raise ValueError("legacy effect without a change")
                    r[col] = ""
            r["status"] = expected
        if r.get("status") != expected:
            raise ValueError("inconsistent exchange status")
        if expected == "estimated":
            left, right, mid = (_number(r, k) for k in ("adv_L", "adv_R", "adv"))
            if not math.isclose((left + right) / 2, mid, abs_tol=1e-15, rel_tol=1e-12):
                raise ValueError("incorrect mean exchange effect")
        elif any(r[k] for k in ("adv_L", "adv_R", "adv")):
            raise ValueError("effect imputed without a change")
    return records


def _check_baseline(baselines, letter, t, value):
    if value < -1e-12:
        raise ValueError("negative baseline loss")
    if baselines is not None:
        prior = baselines.setdefault((letter, t), value)
        if abs(prior - value) > 1e-10:
            raise ValueError(f"mismatched teacher baseline {letter} {t}")


def _interval(row, keys, lower=0.0, upper=1.0 + 1e-10):
    for name in keys:
        if not lower <= _number(row, name) <= upper:
            raise ValueError(f"invalid {name}")


def _factorial(path: Path, *, dose: bool = False, baselines=None) -> list[dict]:
    raw = _load(path)
    expected: set[tuple] = set()
    if dose:
        expected.update(
            product("LR", STEPS, ("1", "0.125", "0.01", "0.001"), "LR", "LR")
        )
    else:
        for h in ("warm", "native", "reset", "tangent"):
            expected.update(
                product("LR", (0, *STEPS), (h,), "LRPV" if h == "warm" else "LR", "LR")
            )
    groups: dict[tuple, dict] = defaultdict(dict)
    for r in raw:
        group = (r["teacher"], int(r["t"]), r["scale" if dose else "history"])
        key = (*group, r["A"], r["D"])
        if key not in expected:
            raise ValueError(f"unexpected checkpoint {key}")
        expected.remove(key)
        if not dose and any(
            not 0 <= _number(r, col) < 1e-10 for col in ("row_error", "teacher_error")
        ):
            raise ValueError("checkpoint control diverged")
        _check_baseline(
            baselines, group[0], group[1], _number(r, "base" if dose else "no_update")
        )
        if dose:
            _interval(r, ("tv", "distort_L", "distort_R", "gap"))
            _interval(r, ("after",), -1e-12, math.inf)
            _number(r, "linear")
            extra = ("root_skip", "root_after", "fd6", "fd7")
            if group[2] == "1":
                _interval(r, extra[:2], -1e-12, math.inf)
                for k in extra[2:]:
                    _number(r, k)
            elif any(r.get(k) != "" for k in extra):
                raise ValueError("unexpected dose continuation")
        else:
            _interval(
                r,
                (
                    "real_tv",
                    "raw_tv",
                    "share_lost_L",
                    "share_lost_R",
                    "actual_gap",
                    "allocation_gap",
                    "distortion_L",
                    "distortion_R",
                    "weight_distortion",
                ),
            )
            if _number(r, "real_tv") > _number(r, "raw_tv") + 1e-10:
                raise ValueError("realized TV exceeds requested TV")
            _interval(r, ("post", "root_proposal_tv"), -1e-12, math.inf)
            if int(r["active"]) < 0:
                raise ValueError("negative active rows")
            _number(r, "raw_linear_gain")
            _number(r, "feasible_linear_gain")
            extras = ("after16", "after16_none", "centered_gain", "fd_gain")
            if group[2] == "warm":
                _interval(r, extras[:2], -1e-12, math.inf)
                for k in extras[2:]:
                    _number(r, k)
            elif any(r.get(k) != "" for k in extras):
                raise ValueError("unexpected probe continuation")
        groups[group][r["A"] + r["D"]] = r
    if expected:
        raise ValueError("missing checkpoint")
    out = []
    for (teacher, t, policy), block in groups.items():
        shared = (
            ["base", "tv", "distort_L", "distort_R", "gap"]
            if dose
            else [
                "no_update",
                "raw_tv",
                "real_tv",
                "active",
                "teacher_error",
                "root_proposal_tv",
                "after16_none",
            ]
        )
        if dose and policy == "1":
            shared.append("root_skip")
        for name in shared:
            if len({r[name] for r in block.values()}) != 1:
                raise ValueError(f"inconsistent checkpoint {name}")
        fields = ["after" if dose else "post"]
        if policy == "warm":
            fields.append("after16")
        if dose and policy == "1":
            fields.append("root_after")
        for field in fields:
            v = {k: _number(row, field) for k, row in block.items()}
            ll, lr, rl, rr = (v[k] for k in ("LL", "LR", "RL", "RR"))
            # Sign convention: positive means lower loss with the root component.
            allocation = ((ll - rl) + (lr - rr)) / 2
            direction = ((ll - lr) + (rl - rr)) / 2
            out.append(
                dict(
                    teacher=teacher,
                    step=t,
                    policy=policy,
                    outcome=field,
                    allocation=allocation,
                    direction=direction,
                    interaction=lr + rl - rr - ll,
                    total=ll - rr,
                    **v,
                )
            )
    return out


def _prospective(path: Path, *, baselines=None) -> list[dict]:
    arms = {(t, a) for t in (0, *STEPS) for a in PROPOSALS}
    rows: dict[int, dict] = defaultdict(dict)
    for r in _load(path):
        k = (int(r["step"]), r["arm"])
        if k not in arms or not 0 <= _number(r, "row_error") < 1e-10:
            raise ValueError("invalid prospective grid or displacement")
        arms.remove(k)
        _check_baseline(baselines, "L", k[0], _number(r, "before"))
        _interval(r, ("requested", "realized"))
        _interval(r, ("after",), -1e-12, math.inf)
        rows[k[0]][k[1]] = r
    if arms:
        raise ValueError("missing prospective arm")
    out = []
    for t, values in rows.items():
        if any(
            len({_number(v, key) for v in values.values()}) != 1
            for key in ("realized", "before", "requested")
        ):
            raise ValueError("unmatched prospective displacement")
        r = values["logit"]
        moved = _number(r, "realized")
        if moved < 0 or moved > _number(r, "requested") + 1e-10:
            raise ValueError("invalid prospective displacement")
        for arm, other in values.items():
            diff = _number(r, "after") - _number(other, "after")
            out.append(
                dict(
                    step=t,
                    arm=arm,
                    realized=moved,
                    requested=float(r["requested"]),
                    gain_bits=diff if moved else None,
                    estimable=bool(moved),
                )
            )
    return out


REPLAY_FIELDS = (
    "world",
    "track",
    "split",
    "seed",
    "arm",
    "training_steps",
    "logged_steps",
    "full_mean_absolute_aggregate_error",
    "logged_mean_absolute_aggregate_error",
    "logged_mean_row_mae",
    "logged_max_row_error",
    "logged_steps_with_misses",
    "logged_miss_fraction",
    "logged_mean_redistribution",
)


def _steps(steps: int) -> list[int]:
    if steps == 2000:
        return sorted({1, 10, 50, 200, 500, 1000, 1500, *range(20, 2001, 20)})
    return list(range(1, steps + 1))


def _other_logs(folder: Path, row: dict):
    """Validate native grid and finite values, allowing sparse repair events."""
    arm = row["arm"]
    update = row["updates"]
    if row["study"] == "replay" and arm != "donor":
        if arm.startswith("fix_"):
            repairs = _load(folder / f"{arm}-changes.csv.gz", allow_empty=True)
            times = [int(r["step"]) for r in repairs]
            if times != sorted(set(times)) or any(not 1 <= t <= update for t in times):
                raise ValueError("invalid repair times")
            for r in repairs:
                _interval(r, ("target", "shift"))
                _number(r, "shortfall")
        if arm in ("usage", "posterior", "marginal", "pose", "soft"):
            logs = _load(folder / f"{arm}-align.csv.gz")
            if [int(r["step"]) for r in logs] != list(range(1, update + 1, 25)):
                raise ValueError("alignment trace grid")
            for r in logs:
                _interval(
                    r,
                    (
                        "train_raw",
                        "train_fit",
                        "raw",
                        "fit",
                        "usage",
                        "random",
                        "fraction_reassigned",
                        "source_recovery",
                        "score_loss",
                    ),
                )
                if (
                    _number(r, "train_fit") + 1e-9 < _number(r, "train_raw")
                    or _number(r, "score_loss") > 1e-8
                ):
                    raise ValueError("alignment control")
        return
    nrows = 3 * 32 * row["symbols"]
    max_entries = nrows * 32 * row["symbols"]
    policy = row["study"] == "branches"
    kind = "policy" if policy else "steps"
    records = _load(folder / f"{arm}-{kind}.csv.gz")
    if [int(r["t" if policy else "step"]) for r in records] != _steps(update):
        raise ValueError(f"unexpected {kind} trace grid")
    for r in records:
        for key in r:
            _number(r, key)
        if policy:
            _interval(
                r,
                (
                    "budget",
                    "reached",
                    "donor_gap",
                    "actual_gap",
                    "distortion",
                    "skipped",
                    "local_L",
                    "local_R",
                ),
            )
            _interval(r, ("row_err",), 0, 1e-10)
            if (
                _number(r, "reached") > _number(r, "budget") + 1e-10
                or not 0 <= int(r["crossings"]) <= max_entries
                or _number(r, "root_rate") < 0
            ):
                raise ValueError("invalid policy trace")
        else:
            _interval(r, ("target", "raw_tv", "tv", "row_sd", "row_max", "hellinger"))
            _interval(
                r,
                (
                    "loss_pre",
                    "rate",
                    "entropy",
                    "cross_mass",
                    "max_row_error",
                    "mae_row",
                ),
                -1e-12,
                math.inf,
            )
            if any(
                not 0
                <= int(r[k])
                <= (nrows if k in ("unchanged_rows", "missed_rows") else max_entries)
                for k in (
                    "proposed_cross",
                    "accepted_cross",
                    "zero",
                    "blocked",
                    "unchanged_rows",
                    "sign_flip",
                    "missed_rows",
                )
            ):
                raise ValueError("invalid step count")
            if (
                int(r["accepted_cross"]) > int(r["proposed_cross"])
                or _number(r, "tv") > _number(r, "row_max") + 1e-10
                or not _number(r, "mae_row")
                <= _number(r, "max_row_error") + 1e-10
                <= min(1.0, nrows * _number(r, "mae_row")) + 2e-10
            ):
                raise ValueError("inconsistent movement or crossing count")


def replay_errors(path: Path, row: dict) -> dict:
    """Compute diagnostics on the retained steps, exposing cancellation across rows."""
    records = _load(path)
    steps = row["updates"]
    expected = _steps(steps)
    if [int(r["step"]) for r in records] != expected:
        raise ValueError("unexpected replay trace grid")
    errors = []
    max_errors = []
    aggregate = []
    deltas = []
    misses = []
    nrows = 3 * 32 * row["symbols"]
    for r in records:
        loss = _number(r, "loss")
        err, maximum, skips = _number(r, "mae"), _number(r, "maxerr"), int(r["misses"])
        if not (0 <= err <= maximum + 1e-12 and 0 <= skips <= nrows and loss >= -1e-10):
            raise ValueError("invalid replay fidelity")
        _interval(r, ("target", "requested", "got", "redistribution"))
        if abs(_number(r, "target") - _number(r, "requested")) > 1e-10:
            raise ValueError("inconsistent replay request")
        # Replay preserves a mean budget. One request may exceed one after
        # redistribution even though a realized row TV cannot.
        got, requested = _number(r, "got"), _number(r, "requested")
        if (
            abs(got - requested) > err + 1e-10
            or err > got + requested + 1e-10
            or maximum > min(max(1.0, nrows * requested), nrows * err) + 1e-10
        ):
            raise ValueError("impossible replay row error")
        aggregate.append(abs(_number(r, "got") - _number(r, "target")))
        deltas.append(_number(r, "redistribution"))
        errors.append(err)
        max_errors.append(maximum)
        misses.append(skips)
    return dict(
        **{k: row[k] for k in ("world", "track", "split", "seed", "arm")},
        training_steps=steps,
        logged_steps=len(records),
        full_mean_absolute_aggregate_error=row["mean_movement_error"],
        logged_mean_absolute_aggregate_error=fmean(aggregate),
        logged_mean_row_mae=fmean(errors),
        logged_max_row_error=max(max_errors),
        logged_steps_with_misses=sum(n > 0 for n in misses),
        logged_miss_fraction=fmean(misses) / nrows,
        logged_mean_redistribution=fmean(deltas),
    )


def inspect(
    root: Path,
    rows: list[dict],
    *,
    legacy: bool = False,
    baselines: dict | None = None,
    destination: Path | None = None,
    plan: set[tuple[str, str, str]] | None = None,
) -> None:
    """Validate raw diagnostic files. Derive support counts on copies in memory."""
    outputs: dict[str, list] = defaultdict(list)
    fidelity = []
    states: dict[Path, dict] = {}
    for row in rows:
        if row["status"] != "complete":
            continue
        folder = root / "cells" / row["track"] / row["world"] / str(row["seed"])
        before = states.setdefault(folder, dict(baselines or {}))
        if (
            row["study"] != "local"
            and row["arm"] not in ("gru", "transformer")
            and not row.get("reused_from")
        ):
            _other_logs(folder, row)
        if (
            row["study"] == "replay"
            and row["status"] == "complete"
            and row["arm"] != "donor"
        ):
            path = (
                root
                / "cells"
                / row["track"]
                / row["world"]
                / str(row["seed"])
                / (row["arm"] + "-measures.csv.gz")
            )
            fidelity.append(replay_errors(path, row))
        if row["study"] != "local" or row["status"] != "complete":
            continue
        meta = {k: row[k] for k in ("world", "track", "split", "seed")}
        arm = row["arm"]
        path = folder / f"{arm}-{arm}.csv.gz"
        if arm == "exchange":
            records = exchanges(path, legacy=legacy)
            counts = Counter(r["status"] for r in records)
            for key in STATES:
                row["exchange_" + key] = counts[key]
            derived = {"exchanges": records}
        elif arm == "extra":
            derived = {"dose_effects": _factorial(path, dose=True, baselines=before)}
        else:
            derived = {
                "checkpoint_effects": _factorial(path, baselines=before),
                "common_directions": _prospective(
                    folder / "probes-prospective.csv.gz", baselines=before
                ),
            }
        if destination:
            for name, records in derived.items():
                outputs[name].extend({**meta, **r} for r in records)
    if destination:
        from .analysis import table

        destination.mkdir(exist_ok=True, parents=True)
        table(destination / "replay_fidelity.csv", fidelity, REPLAY_FIELDS)
        base = ("world", "track", "split", "seed")
        factorial = (
            "teacher",
            "step",
            "policy",
            "outcome",
            "allocation",
            "direction",
            "interaction",
            "total",
            "LL",
            "LR",
            "RL",
            "RR",
        )
        headers = {
            "checkpoint_effects": (*factorial, "PL", "PR", "VL", "VR"),
            "dose_effects": factorial,
            "common_directions": (
                "step",
                "arm",
                "realized",
                "requested",
                "gain_bits",
                "estimable",
            ),
            "exchanges": (
                "teacher",
                "t",
                "group",
                "pairs",
                "swapped",
                "changed_tv",
                "mean_usage_gap",
                "max_pair_error",
                "adv_L",
                "adv_R",
                "adv",
                "status",
            ),
        }
        for name, columns in headers.items():
            table(destination / (name + ".csv"), outputs[name], base + columns)
        if plan is None:
            plan = {(r["split"], r["track"], r["world"]) for r in rows}
        failed = Counter(
            (r["split"], r["track"], r["world"])
            for r in rows
            if r["study"] == "local"
            and r["arm"] == "exchange"
            and r["status"] != "complete"
        )
        panel: dict[tuple, dict] = defaultdict(dict)
        for r in outputs["exchanges"]:
            cell_key = (
                r["split"],
                r["track"],
                r["world"],
                r["teacher"],
                int(r["t"]),
                r["group"],
            )
            panel[cell_key][r["seed"]] = r
        coverage = []
        for suite in sorted(plan):
            for trial in EXCHANGES:
                s = panel[(*suite, *trial)]
                valid = [
                    float(row["adv"])
                    for row in s.values()
                    if row["status"] == "estimated"
                ]
                counts = Counter(row["status"] for row in s.values())
                coverage.append(
                    dict(
                        zip(
                            ("split", "track", "world", "teacher", "step", "group"),
                            (*suite, *trial),
                        ),
                        scheduled_seeds=5,
                        observed=len(s),
                        failed=failed[suite],
                        unrecorded=5 - len(s) - failed[suite],
                        **{k: counts[k] for k in STATES},
                        mean_bits=fmean(valid) if len(valid) == 5 else None,
                    )
                )
        table(
            destination / "exchange_support.csv",
            coverage,
            (
                "split",
                "track",
                "world",
                "teacher",
                "step",
                "group",
                "scheduled_seeds",
                "observed",
                "failed",
                "unrecorded",
                *STATES,
                "mean_bits",
            ),
        )
