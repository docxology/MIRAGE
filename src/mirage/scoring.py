"""Independent clone decoding, topology planning and fixed-support sensitivity."""

from __future__ import annotations

import ctypes as c
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from . import models
from .environments import World

MAP_SPLIT = "cal91001_weights91002"
RESTART_LENGTH = 100
RESTARTS = 101


class Filter:
    def __init__(self, library: Path):
        fn = c.CDLL(str(library.resolve())).passes_counted
        fn.argtypes = [c.c_void_p] * 4 + [
            c.c_int,
            c.c_int,
            c.c_void_p,
            c.c_int,
            c.c_void_p,
            c.c_int,
        ]
        fn.restype = c.c_double
        self.fn = fn

    def counts(
        self,
        T: np.ndarray,
        walk: tuple,
        n: int,
        seg: int = 0,
        *,
        restart: int = 0,
        events: dict | None = None,
        key: str = "floor_count",
    ) -> Any:
        o, a, s = (np.ascontiguousarray(x, dtype=np.int32) for x in walk)
        T = np.require(T, dtype=np.float64, requirements=["C"])
        m = T.shape[1] // 32
        if (
            T.shape != (3, m * 32, m * 32)
            or any(x.shape != o.shape for x in (a, s))
            or o.ndim != 1
            or not len(o) > max(1, seg)
            or seg < 0
            or (restart and (restart < 2 or seg or len(o) % restart))
            or any(
                x.min() < 0 or x.max() >= limit for x, limit in [(o, m), (a, 3), (s, n)]
            )
        ):
            raise ValueError("invalid sequence or transition dimensions")
        N = len(o) - 1
        if seg:
            N -= N % seg
        C = np.zeros((n, 32 * m))
        floored = c.c_int()
        value = self.fn(
            T.ctypes.data,
            o.ctypes.data,
            a.ctypes.data,
            s.ctypes.data,
            N,
            seg,
            C.ctypes.data,
            m,
            c.byref(floored),
            restart,
        )
        if not np.isfinite(value):
            raise FloatingPointError("invalid forward probability")
        if events is not None:
            events[key] = floored.value
        return value if seg else C


def _distances(succ: np.ndarray) -> np.ndarray:
    n = len(succ)
    if (
        succ.shape != (n, 3)
        or succ.dtype.kind not in "iu"
        or n < 2
        or succ.min() < 0
        or succ.max() >= n
    ):
        raise ValueError("expected a pose by action graph with at least two poses")
    distance = np.full((n, n), n + 1, dtype=np.int32)
    np.fill_diagonal(distance, 0)
    for _ in range(n - 1):
        step = np.minimum(distance, 1 + distance[succ].min(axis=1))
        if np.array_equal(step, distance):
            break
        distance = step
    return distance


def _routes(pred: np.ndarray, succ: np.ndarray) -> np.ndarray:
    if pred.shape != succ.shape:
        raise ValueError("graph shapes differ")
    n = len(succ)
    distance = _distances(pred)
    goals = np.arange(n)[None, :]
    states = np.arange(n)[:, None]
    choices = distance[pred]
    action = choices.argmin(axis=1)
    # Unreachable starts stay put, as do goals. Lowest action wins ties.
    moves = np.where(choices.min(axis=1) < distance, succ[states, action], states)
    # Square the deterministic policy until at least n steps. By then a
    # non-goal state has entered a cycle and cannot newly hit this goal.
    for _ in range((n - 1).bit_length()):
        moves = moves[moves, goals]
    return moves == goals


def _opposite(hits: np.ndarray) -> float:
    n = len(hits)
    goals = np.arange(n)
    return float(hits[(goals + n // 2) % n, goals].mean())


def navigation(pred: np.ndarray, succ: np.ndarray) -> float:
    """Legacy one-start-per-goal score. Its value depends on pose numbering."""
    return _opposite(_routes(pred, succ))


def navigation_panel(
    pred: np.ndarray, succ: np.ndarray, *, truth: np.ndarray | None = None
) -> dict:
    """All ordered non-self routes, stratified by the true shortest action distance."""
    distance = _distances(succ) if truth is None else truth
    if distance.max() >= len(succ):
        raise ValueError("true graph disconnected")
    hits = _routes(pred, succ)
    count = np.bincount(distance.ravel())
    successes = np.bincount(distance[hits], minlength=len(count))
    count[0] = successes[0] = 0
    return dict(
        navigation=_opposite(hits),
        navigation_fixed_pairs=len(succ),
        navigation_all_pairs=float(successes.sum() / count.sum()),
        navigation_pairs=int(count.sum()),
        navigation_hits=int(successes.sum()),
        navigation_distance_counts=count.tolist(),
        navigation_distance_hits=successes.tolist(),
    )


@lru_cache(maxsize=8)
def _truth(w: World) -> np.ndarray:
    return _distances(w.succ)


@lru_cache(maxsize=16)
def _bank(w: World, seed: int) -> tuple[np.ndarray, ...]:
    parts = [w.walk(RESTART_LENGTH, seed + 100000 * i) for i in range(1, RESTARTS + 1)]
    data = tuple(np.concatenate(column) for column in zip(*parts, strict=True))
    support = np.unique(data[2].reshape(RESTARTS, RESTART_LENGTH)[:, :-1])
    if len(support) != len(w.obs):
        raise ValueError("incomplete supplemental pose bank")
    return data


def _capacity(w: World, incoming: np.ndarray) -> int:
    return sum(
        int(np.sort(incoming[w.obs == k])[-models.CLONES :].sum())
        for k in np.unique(w.obs)
    )


def map_support(w: World, calibration: tuple, weights: tuple) -> dict:
    """Upper bounds apply to fixed-pair accuracy and mass, never active clones."""
    n = len(w.obs)
    source = np.bincount(weights[2][:-1], minlength=n) > 0
    target = np.bincount(calibration[2][:-1], minlength=n) > 0
    incoming = np.bincount(w.succ[source].ravel(), minlength=n)
    bound = _capacity(w, incoming * target)
    cap = _capacity(w, np.bincount(w.succ.ravel(), minlength=n))
    return dict(
        fixed_pair_denominator=3 * n,
        unseen_sources=int((~source).sum()),
        unseen_targets=int((~target).sum()),
        missing_source_ids=np.flatnonzero(~source).tolist(),
        missing_target_ids=np.flatnonzero(~target).tolist(),
        excluded_source_pairs=3 * int((~source).sum()),
        additional_excluded_target_pairs=int(incoming[~target].sum()),
        additional_excluded_k32_pairs=int(incoming[target].sum()) - bound,
        fixed_pair_upper_pairs=bound,
        fixed_pair_ceiling=bound / (3 * n),
        pose_complete_upper_pairs=cap,
        pose_complete_ceiling=cap / (3 * n),
    )


def _decoder(model: np.ndarray, w: World, a: np.ndarray, b: np.ndarray) -> tuple:
    n = len(w.obs)
    decoder = np.eye(n)[a.argmax(0)] * (a.sum(0) > a.sum() * 1e-6)[:, None]
    posterior = b / np.where(b.sum(1, keepdims=True) > 0, b.sum(1, keepdims=True), 1.0)
    G = (posterior @ model) @ decoder
    pred = G.argmax(2)
    live = G.sum(2) > 0
    hit = int(((pred == w.succ.T) & live).sum())
    mass = np.take_along_axis(G, w.succ.T[:, :, None], axis=2).squeeze(-1)
    pred = np.where(live, pred, np.arange(n))
    return hit, float(mass.mean()), float(live.mean()), pred, G


def _simplex(model: np.ndarray) -> None:
    if (
        not np.isfinite(model).all()
        or model.min() < 0
        or np.max(abs(model.sum(-1) - 1)) > 1e-10
    ):
        raise FloatingPointError("transition simplex error")


def map_supplement(
    model: np.ndarray, w: World, data: dict, lib: Filter, *, example: bool = False
) -> dict[str, Any]:
    """Legacy 9,999 transitions per bank and 101 starts × 99 steps per bank."""
    _simplex(model)
    n = len(w.obs)
    result = map_support(w, data["cal"], data["weights"])
    legacy = [
        lib.counts(model, data[key], n, events=result, key=key + "_floor_count")
        for key in ("cal", "weights")
    ]
    full = [
        lib.counts(
            model,
            _bank(w, seed),
            n,
            restart=RESTART_LENGTH,
            events=result,
            key="pose_complete_" + key + "_floor_count",
        )
        for seed, key in ((91001, "cal"), (91002, "weights"))
    ]
    hit, mass, coverage, pred, G = _decoder(model, w, *legacy)
    restored, mass2, coverage2, _, _ = _decoder(model, w, *full)
    result.update(
        map_split=MAP_SPLIT,
        map_schema="mirage.map.v1",
        fixed_pair_metric="fixed_pair_accuracy",
        map_unit="fraction",
        fresh=hit,
        denominator=n * 3,
        fresh_mass=mass,
        coverage=coverage,
        fixed_pair_accuracy=hit / (3 * n),
        pose_complete_denominator=n * 3,
        pose_complete_hits=restored,
        pose_complete_accuracy=restored / (3 * n),
        pose_complete_mass=mass2,
        pose_complete_coverage=coverage2,
    )
    result.update(navigation_panel(pred.T, w.succ, truth=_truth(w)))
    if example:
        result["diagnostic"] = {
            "edges": [
                [i, j, int(pred[j, i]), round(float(G[j, i, pred[j, i]]), 6)]
                for i in range(n)
                for j in range(3)
            ]
        }
    return result


def score(
    model: np.ndarray, w: World, data: dict, lib: Filter, example: bool = False
) -> dict[str, Any]:
    n = len(w.obs)
    results = map_supplement(model, w, data, lib, example=example)
    results.update(models.window_metadata(data, n))
    occupancy = lib.counts(
        model, data["test"], n, events=results, key="test_occupancy_floor_count"
    )
    labels = occupancy.argmax(0)
    used = occupancy.sum(0) > 1.0
    if not used.any():
        raise FloatingPointError("no active clones")
    correct = labels[model[:, used].argmax(-1)] == w.succ[labels[used]].T
    results.update(
        accuracy=float(correct.mean()),
        active=int(used.sum()),
        active_clone_accuracy=float(correct.mean()),
        active_clone_denominator=int(correct.size),
        active_clone_hits=int(correct.sum()),
        active_clone_metric="active_clone_accuracy",
        active_clone_split="test999",
        independent=lib.counts(
            model, data["probe"], n, 32, events=results, key="probe_floor_count"
        ),
        test_bits=lib.counts(
            model, data["test"], n, 200, events=results, key="test_floor_count"
        ),
    )
    results.update(
        models.evaluate(model, data["cal"], data["probe"], n, events=results)
    )
    if example:
        results["diagnostic"]["clones"] = [
            [int(i), int(labels[i]), round(float(occupancy[:, i].sum()), 3)]
            for i in np.flatnonzero(used)
        ]
    return results


def validate_supplement(row: dict, poses: int) -> None:
    """Require count identities and valid rates in every complete RC4 result."""

    def expect(ok, key):
        if not ok:
            raise ValueError("invalid scoring supplement: " + key)

    def count(key, upper=None):
        value = row.get(key)
        expect(
            type(value) is int and 0 <= value and (upper is None or value <= upper), key
        )
        return value

    def rate(key, upper=1.0):
        value = row.get(key)
        expect(type(value) in (int, float) and 0 <= value <= upper + 1e-10, key)
        return value

    def fraction(key, num, den):
        expect(den > 0 and abs(rate(key) - num / den) <= 1e-12, key)

    def same(key, value):
        expect(row.get(key) == value and type(row[key]) is type(value), key)

    same("score_schema", "mirage.rc4.v1")
    same("scoring_split", "probe")
    same("next_denominator", 8192)
    same("multistep_denominator", 256)
    same("localization_denominator", 6144)
    count("localization_missing_labels", poses)
    ceiling = rate("localization_ceiling")
    rate("localization", ceiling)
    if row["arm"] in ("gru", "transformer"):
        symbols = count("symbols")
        same("support_rows", 3 * symbols)
        expect(
            count("supported_destinations", 3 * symbols * symbols) >= 3 * symbols,
            "training support",
        )
        sig = row.get("support_sha256")
        expect(
            isinstance(sig, str)
            and len(sig) == 64
            and all(c in "0123456789abcdef" for c in sig),
            "support identity",
        )
        for metric, limit in (("next", 8192), ("multistep", 256)):
            rate("support_only_" + metric + "_bits", -np.log2(models.FLOOR))
            count("support_only_" + metric + "_floor_count", limit)
        step = count("masked_updates", row["updates"])
        for key in (
            "masked_train_seconds",
            "masked_evaluation_seconds",
            "masked_checkpoint_seconds",
        ):
            rate(key, np.finfo(float).max)
        if row.get("masked_status") == "numerical_failure":
            expect(
                bool(row.get("masked_reason"))
                and all(
                    key not in row
                    for key in (
                        "masked_next_bits",
                        "masked_multistep_bits",
                        "masked_localization",
                    )
                ),
                "masked failure",
            )
        else:
            same("masked_status", "complete")
            expect(step == row["updates"], "masked updates")
            rate("masked_localization", ceiling)
            for metric, limit in (("next", 8192), ("multistep", 256)):
                rate("masked_" + metric + "_bits", -np.log2(models.FLOOR))
                count("masked_" + metric + "_floor_count", limit)
        return
    same("active_clone_metric", "active_clone_accuracy")
    same("active_clone_split", "test999")
    same("fixed_pair_metric", "fixed_pair_accuracy")
    same("map_unit", "fraction")
    same("map_schema", "mirage.map.v1")
    same("map_split", MAP_SPLIT)
    active = count("active", 32 * row["symbols"])
    same("active_clone_denominator", 3 * active)
    fraction(
        "active_clone_accuracy", count("active_clone_hits", 3 * active), 3 * active
    )
    expect(rate("accuracy") == row["active_clone_accuracy"], "active clone legacy")
    for key in (
        "cal_floor_count",
        "weights_floor_count",
        "pose_complete_cal_floor_count",
        "pose_complete_weights_floor_count",
    ):
        count(key, 9999)
    count("test_occupancy_floor_count", 3999)
    count("test_floor_count", 3800)
    count("multistep_floor_count", 256)
    same("probe_floor_count", count("next_floor_count", 8192))
    for group in ("source", "target"):
        ids = row.get("missing_" + group + "_ids")
        expect(
            isinstance(ids, list)
            and all(type(x) is int and 0 <= x < poses for x in ids)
            and ids == sorted(set(ids)),
            "missing " + group,
        )
        same("unseen_" + group + "s", len(row["missing_" + group + "_ids"]))
    same("excluded_source_pairs", 3 * row["unseen_sources"])
    lost = (
        row["excluded_source_pairs"]
        + count("additional_excluded_target_pairs")
        + count("additional_excluded_k32_pairs")
    )
    same("fixed_pair_upper_pairs", 3 * poses - lost)
    for full in (False, True):
        prefix = "pose_complete" if full else "fixed_pair"
        same(prefix + "_denominator", 3 * poses)
        cap = count(prefix + "_upper_pairs", 3 * poses)
        fraction(prefix + "_ceiling", cap, 3 * poses)
        hits = count("pose_complete_hits" if full else "fresh", cap)
        fraction(prefix + "_accuracy", hits, 3 * poses)
        limit = min(
            rate("pose_complete_coverage" if full else "coverage"), cap / (3 * poses)
        )
        rate(prefix + "_accuracy", limit)
        rate("pose_complete_mass" if full else "fresh_mass", limit)
    expect(
        row["pose_complete_upper_pairs"] >= row["fixed_pair_upper_pairs"],
        "structural ceiling",
    )
    same("navigation_fixed_pairs", poses)
    same("navigation_pairs", poses * (poses - 1))
    by_distance = row.get("navigation_distance_counts")
    hits_by_distance = row.get("navigation_distance_hits")
    expect(
        isinstance(by_distance, list)
        and isinstance(hits_by_distance, list)
        and len(by_distance) == len(hits_by_distance)
        and 1 < len(by_distance) <= poses
        and by_distance[0] == 0
        and all(
            type(h) is int and type(n) is int and 0 <= h <= n
            for h, n in zip(hits_by_distance, by_distance)
        )
        and sum(by_distance) == row["navigation_pairs"],
        "navigation strata",
    )
    same("navigation_hits", sum(row["navigation_distance_hits"]))
    fraction("navigation_all_pairs", row["navigation_hits"], row["navigation_pairs"])
