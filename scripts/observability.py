"""Known-map observer with exact marginalization over all equally likely start poses."""

from __future__ import annotations

import argparse
import csv
import hashlib
from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import fmean

import numpy as np

from mirage.dataset import digest
from mirage.environments import Encoder, World, describe, generate, render

ROOT = Path(__file__).resolve().parents[1]
ENCODER = ROOT / "data/transfer/encoder.npz"
EXPECTED = "103f219190043bb18f84c9f46351f693c68c50e2c4bd8c90f9fba9d06a19d925"
HORIZONS = (0, 1, 2, 4, 8, 16, 32)
SEEDS = range(5)
TRACKS = ("symbolic", "visual")
WINDOWS = 256
SHUFFLES = 64
METRICS = (
    "accuracy",
    "entropy_bits",
    "unique_mass",
    "start_accuracy",
    "start_entropy_bits",
    "blind_accuracy",
    "blind_entropy_bits",
)


def _compact(history: np.ndarray) -> np.ndarray:
    """Rank distinct prefixes per window to extend the exact integer encoding safely."""
    order = np.argsort(history, axis=1)
    ordered = np.take_along_axis(history, order, axis=1)
    cuts = np.zeros_like(ordered, dtype=np.int64)
    cuts[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
    ranks = np.empty_like(cuts)
    np.put_along_axis(ranks, order, cuts.cumsum(axis=1), axis=1)
    return ranks


def _posterior(history: np.ndarray, pose: np.ndarray) -> dict:
    """Group starts by window, history and current pose, counting every start once."""
    windows, n = history.shape
    total = windows * n
    order = np.lexsort((pose, history), axis=1)
    h = np.take_along_axis(history, order, axis=1).ravel()
    x = np.take_along_axis(pose, order, axis=1).ravel()
    first = np.ones(total, dtype=bool)
    first[1:] = h[1:] != h[:-1]
    first[::n] = True  # Never combine histories across action windows.
    joint = first.copy()
    joint[1:] |= x[1:] != x[:-1]
    starts = np.flatnonzero(joint)
    history_index = np.flatnonzero(first[starts])
    counts = np.diff(starts, append=total)
    groups = np.diff(starts[history_index], append=total)
    modes = np.maximum.reduceat(counts, history_index)
    # If three starts merge at one pose, the posterior retains all three votes.
    table = np.arange(n + 1, dtype=float)
    table[1:] *= np.log2(table[1:])
    start_bits = table[groups].sum() / total
    current_bits = start_bits - table[counts].sum() / total
    # Baseline conditions on the action plan, but sees no labels, even at t=0.
    flat = (pose + np.arange(windows)[:, None] * n).ravel()
    blind = np.bincount(flat, minlength=total).reshape(windows, n)
    return dict(
        accuracy=int(modes.sum()) / total,
        entropy_bits=max(0.0, float(current_bits)),
        unique_mass=int(groups[groups == modes].sum()) / total,
        start_accuracy=len(groups) / total,
        start_entropy_bits=float(start_bits),
        blind_accuracy=int(blind.max(axis=1).sum()) / total,
        blind_entropy_bits=max(0.0, float(np.log2(n) - table[blind].sum() / total)),
    )


def infer(w: World, actions: np.ndarray, horizons=HORIZONS) -> list[dict]:
    """Condition on the observed symbol at t=0 and after each action through h."""
    if (
        actions.ndim != 2
        or not actions.size
        or not np.issubdtype(actions.dtype, np.integer)
        or actions.min() < 0
        or actions.max() >= w.succ.shape[1]
        or not horizons
        or tuple(horizons) != tuple(sorted(set(horizons)))
        or any(type(h) is not int or h < 0 or h > actions.shape[1] for h in horizons)
    ):
        raise ValueError("invalid actions or horizons")
    n = len(w.obs)
    shape = (len(actions), n)
    poses = np.broadcast_to(np.arange(n, dtype=np.int64), shape)
    history = np.broadcast_to(w.obs, shape).copy()
    alphabet = int(w.obs.max()) + 1
    capacity = alphabet
    results = []
    for step in range(horizons[-1] + 1):
        if step:
            poses = w.succ[poses, actions[:, step - 1, None]]
            if capacity * alphabet > np.iinfo(np.int64).max:
                history = _compact(history)
                capacity = n
            history *= alphabet
            history += w.obs[poses]
            capacity *= alphabet
        if step in horizons:
            metrics = _posterior(history, poses)
            results.append(dict(horizon=step, **metrics))
    return results


def _metadata(w: World, track: str) -> dict:
    info = describe(w)
    visual = w.visual or {}
    return dict(
        world=w.name,
        family=w.family,
        track=track,
        poses=info["poses"],
        symbols=info["symbols"],
        equivalence_classes=info["equivalence_classes"],
        ambiguous_poses=info["ambiguous_poses"],
        collision_rate=info["collision_rate"],
        excess_poses_at_k32=info["excess_poses_at_k32"],
        split_symbols=visual.get("split_symbols", 0),
        merged_codes=visual.get("merged_codes", 0),
        world_sha256=info["sha256"],
    )


def _average(rows):
    return {k: fmean(row[k] for row in rows) for k in METRICS}


def permuted(base: World, visual: World, index: int, draw: int):
    """Keep each original symbol's histogram of visual codes exactly fixed."""
    rng = np.random.default_rng([20261215, index, draw])
    out = visual.obs.copy()
    for symbol in np.unique(base.obs):
        group = np.flatnonzero(base.obs == symbol)
        out[group] = rng.permutation(visual.obs[group])
    # This synthetic counterfactual has no associated rendered image.
    return replace(visual, obs=out, visual=None)


def frame_groups(base: World, visual: World):
    """Whole RGB frames are the finest labels discoverable by a static encoder."""
    labels = {}
    poses = []
    for image in render(base):
        poses.append(labels.setdefault(image.tobytes(), len(labels)))
    frame_ids = np.asarray(poses, dtype=np.int64)
    groups = {}
    for label in range(len(labels)):
        idx = np.flatnonzero(frame_ids == label)
        if len(np.unique(base.obs[idx])) != 1 or len(np.unique(visual.obs[idx])) != 1:
            raise ValueError("one frame has more than one symbol or code")
        groups.setdefault((int(base.obs[idx[0]]), len(idx)), []).append(idx)
    return replace(base, obs=frame_ids), [np.stack(group) for group in groups.values()]


def frame_permuted(visual: World, groups, index: int, draw: int):
    """Permute whole identical-frame sets inside symbol and multiplicity strata."""
    out = visual.obs.copy()
    rng = np.random.default_rng([20261215, index, draw, 2])
    for group in groups:
        ids = visual.obs[group[:, 0]]
        out[group] = rng.permutation(ids)[:, None]
    return replace(visual, obs=out, visual=None)


def placement(base, visual, index, *, preserve_frames=False):
    """Exact over every 4-action sequence. The label permutations are sampled."""
    actions = np.array(list(product(range(3), repeat=4)), dtype=np.int64)
    symbolic = infer(base, actions, (1, 4))
    observed = infer(visual, actions, (1, 4))
    if preserve_frames:
        rgb, groups = frame_groups(base, visual)
        raw = {row["horizon"]: row for row in infer(rgb, actions, (1, 4))}
    records = []
    for draw in range(SHUFFLES):
        synthetic = (
            frame_permuted(visual, groups, index, draw)
            if preserve_frames
            else permuted(base, visual, index, draw)
        )
        for r in infer(synthetic, actions, (1, 4)):
            records.append(dict(world=base.name, family=base.family, draw=draw, **r))
    overview = []
    for s, v in zip(symbolic, observed, strict=True):
        acc = [r["accuracy"] for r in records if r["horizon"] == s["horizon"]]
        overview.append(
            dict(
                world=base.name,
                family=base.family,
                horizon=s["horizon"],
                symbolic_accuracy=s["accuracy"],
                visual_accuracy=v["accuracy"],
                shuffled_mean=fmean(acc),
                shuffled_low=min(acc),
                shuffled_high=max(acc),
                visual_minus_symbolic_pp=100 * (v["accuracy"] - s["accuracy"]),
                visual_minus_shuffled_pp=100 * (v["accuracy"] - fmean(acc)),
                higher_than_visual=sum(x > v["accuracy"] for x in acc),
                tied_with_visual=sum(x == v["accuracy"] for x in acc),
                draws=len(acc),
            )
        )
        if preserve_frames:
            ceiling = raw[s["horizon"]]["accuracy"]
            if max(max(acc), s["accuracy"], v["accuracy"]) > ceiling + 1e-12:
                raise ValueError("compressed code more informative than raw image")
            overview[-1].update(
                distinct_frames=int(rgb.obs.max()) + 1, rgb_accuracy=ceiling
            )
    return overview, records


def collect():
    if digest(ENCODER) != EXPECTED:
        raise ValueError("frozen encoder changed")
    encoder = Encoder.load(ENCODER)
    worlds = [(i, w) for i, w in enumerate(generate()) if w.split == "development"]
    if len(worlds) != 12 or {w.name for i, w in worlds} != set(encoder.training_worlds):
        raise ValueError("development roster drift")
    structure, obs, by_world, pairs, summary = [], [], [], [], []
    controlled, shuffles, images, assignments = [], [], [], []
    for i, base in worlds:
        visual = encoder.encode(base)
        if not np.array_equal(visual.succ, base.succ):
            raise ValueError("unpaired world")
        profile, trials = placement(base, visual, i)
        controlled.extend(profile)
        shuffles.extend(trials)
        image, draws = placement(base, visual, i, preserve_frames=True)
        images.extend(image)
        assignments.extend(draws)
        action_digest = {}
        for w, track in zip((base, visual), TRACKS, strict=True):
            meta = _metadata(w, track)
            structure.append(meta)
            key = {k: meta[k] for k in ("world", "family", "track", "poses", "symbols")}
            block = []
            for seed in SEEDS:
                walk_seed = 700000 + 100 * i + seed
                symbols, act, _ = w.walk(WINDOWS * HORIZONS[-1] + 1, walk_seed)
                b = np.asarray(act, dtype="<i4").tobytes()
                sha = hashlib.sha256(b).hexdigest()
                if action_digest.setdefault(seed, sha) != sha:
                    raise ValueError("unpaired policy")
                probe = hashlib.sha256(
                    np.asarray(symbols, dtype="<i4").tobytes() + b
                ).hexdigest()
                for r in infer(w, act[:-1].reshape(WINDOWS, -1)):
                    block.append(
                        dict(
                            **key,
                            seed=seed,
                            probe_seed=walk_seed,
                            windows=WINDOWS,
                            actions_sha256=sha,
                            probe_sha256=probe,
                            **r,
                        )
                    )
            obs.extend(block)
            for h in HORIZONS:
                rows = [r for r in block if r["horizon"] == h]
                by_world.append(dict(**key, horizon=h, **_average(rows)))
        for h in HORIZONS:
            s, v = [
                r for r in by_world if r["world"] == base.name and r["horizon"] == h
            ]
            if (s["blind_accuracy"], s["blind_entropy_bits"]) != (
                v["blind_accuracy"],
                v["blind_entropy_bits"],
            ):
                raise ValueError("blind inference mismatch")
            pairs.append(
                dict(
                    world=base.name,
                    family=base.family,
                    horizon=h,
                    visual_minus_symbolic_pp=100 * (v["accuracy"] - s["accuracy"]),
                    entropy_reduction_bits=s["entropy_bits"] - v["entropy_bits"],
                    unique_gain_pp=100 * (v["unique_mass"] - s["unique_mass"]),
                )
            )
    for family in ("all", "rooms", "maze", "graph"):
        for track in TRACKS:
            for h in HORIZONS:
                records = [
                    r
                    for r in by_world
                    if r["track"] == track
                    and r["horizon"] == h
                    and (family == "all" or r["family"] == family)
                ]
                summary.append(
                    dict(
                        track=track,
                        horizon=h,
                        family=family,
                        worlds=len(records),
                        **_average(records),
                    )
                )
    return dict(
        structure=structure,
        seeds=obs,
        worlds=by_world,
        pairs=pairs,
        summary=summary,
        placement=controlled,
        shuffles=shuffles,
        image_placement=images,
        image_shuffles=assignments,
    )


def export(dest):
    tables = collect()
    dest.mkdir(parents=True, exist_ok=True)
    for name, records in tables.items():
        with (dest / f"{name}.csv").open("w", newline="") as f:
            out = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(records)
    return {name: len(rows) for name, rows in tables.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    print(export(p.parse_args().destination))
