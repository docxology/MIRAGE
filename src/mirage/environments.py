"""Deterministic aliased worlds and an independent development-only visual fit.

A pose is a state. Rows of succ are indexed by pose and columns by action.
Symbols and codebook indices are local to an environment. No pose labels,
actions or transition arrays enter the visual encoder.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

Index = NDArray[np.int64]
Pixels = NDArray[np.uint8]
Float = NDArray[np.float64]
Cell = tuple[int, int]
Edge = tuple[int, int]
DIRECTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))
HISTORICAL = ("original", "shuffled", "partition", "strip", "ring")
FAMILIES = ("rooms", "maze", "graph")
HISTOGRAM = (1, 5, 5, 5, 2, 7, 0, 0, 0, 8, 7, 0, 0, 0, 8, 3, 6, 6, 6, 4)


def _digest(*values: np.ndarray) -> str:
    h = hashlib.sha256()
    for value in values:
        h.update(str((value.shape, value.dtype.str)).encode())
        h.update(value.tobytes())
    return h.hexdigest()


def _connected(succ: Index) -> bool:
    """Check reachability from pose zero in the forward and reversed graphs."""
    tail = np.repeat(np.arange(len(succ)), 3)
    head = succ.ravel()
    for src, dest in ((tail, head), (head, tail)):
        seen = np.zeros(len(succ), dtype=bool)
        seen[0] = True
        while not seen.all():
            old = seen.sum()
            seen[dest[seen[src]]] = True
            if old == seen.sum():
                return False
    return True


@dataclass(frozen=True, eq=False)
class World:
    name: str
    family: str
    split: str
    succ: Index
    obs: Index
    cells: tuple[Cell, ...] = ()
    visual: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        n = self.obs.size
        if (
            self.obs.shape != (n,)
            or n < 1
            or self.succ.shape != (n, 3)
            or self.succ.dtype != np.int64
            or self.obs.dtype != np.int64
            or self.succ.min() < 0
            or self.succ.max() >= n
            or not np.array_equal(
                np.unique(self.obs), np.arange(len(np.unique(self.obs)))
            )
        ):
            raise ValueError(
                "Expected contiguous symbol IDs, valid poses and three actions"
            )
        if not _connected(self.succ):
            raise ValueError("World is not strongly connected")
        self.succ.flags.writeable = self.obs.flags.writeable = False

    def walk(self, n: int, seed: int) -> tuple[Index, Index, Index]:
        """Return n observations, n actions, n pose labels. The last action is unused."""
        rng = np.random.default_rng(seed)
        actions = rng.integers(3, size=n, dtype=np.int64)
        s = int(rng.integers(len(self.obs)))
        poses = np.empty(n, dtype=np.int64)
        for i, a in enumerate(actions):
            poses[i] = s
            s = self.succ[s, a]
        return self.obs[poses], actions, poses

    def classes(self) -> Index:
        """Coarsest state partition preserving every future action-conditioned view."""
        labels = self.obs.copy()
        while True:
            rows = np.column_stack((labels, labels[self.succ]))
            ids = np.unique(rows, axis=0, return_inverse=True)[1].ravel()
            if np.array_equal(labels, ids):
                return labels
            labels = ids


def describe(w: World) -> dict[str, Any]:
    """Generate JSON-compatible ground truth. Withhold it from learners."""
    labels = w.classes()
    sizes = np.bincount(labels)
    n = len(w.obs)
    symbols = np.bincount(w.obs)
    edges = np.zeros((3, len(symbols), len(symbols)), dtype=bool)
    edges[np.arange(3), w.obs[:, None], w.obs[w.succ]] = True
    return {
        "name": w.name,
        "family": w.family,
        "split": w.split,
        "track": "visual" if w.visual else "symbolic",
        "poses": n,
        "symbols": len(symbols),
        "obs": w.obs.tolist(),
        "succ": w.succ.tolist(),
        "cells": [list(cell) for cell in w.cells],
        "symbol_counts": symbols.tolist(),
        "required_clones_per_symbol": int(symbols.max()),
        "excess_poses_at_k32": int(np.maximum(symbols - 32, 0).sum()),
        "equivalence_classes": len(sizes),
        "class_ids": labels.tolist(),
        "ambiguous_poses": int((sizes > 1) @ sizes),
        "collision_rate": float(symbols @ (symbols - 1) / (n * (n - 1)))
        if n > 1
        else 0.0,
        "blocks": int(edges.sum()),
        "sha256": _digest(w.succ, w.obs),
        "visual": w.visual,
    }


def _grid_edges(cells: tuple[Cell, ...]) -> list[Edge]:
    pos = {c: i for i, c in enumerate(cells)}
    return [
        (i, pos[c])
        for i, (r, col) in enumerate(cells)
        for c in ((r + 1, col), (r, col + 1))
        if c in pos
    ]


def _grid(cells: tuple[Cell, ...], edges: list[Edge]) -> Index:
    """Four heading poses per cell, ordered north, east, south, west."""
    succ = np.empty((4 * len(cells), 3), dtype=np.int64)
    for p in range(len(succ)):
        base, d = divmod(p, 4)
        succ[p] = [p, 4 * base + (d - 1) % 4, 4 * base + (d + 1) % 4]
    for i, j in edges:
        dr = cells[j][0] - cells[i][0]
        dc = cells[j][1] - cells[i][1]
        d = DIRECTIONS.index((dr, dc))
        opposite = (d + 2) % 4
        succ[4 * i + d, 0] = 4 * j + d
        succ[4 * j + opposite, 0] = 4 * i + opposite
    return succ


def _historical(name: str) -> World:
    cells = tuple(divmod(i, 10 if name == "strip" else 5) for i in range(20))
    if name == "ring":
        cells = tuple(
            (r, c) for r in range(6) for c in range(6) if r in (0, 5) or c in (0, 5)
        )
    edges = _grid_edges(cells)
    if name == "partition":
        edges = [
            (a, b) for a, b in edges if not (b == a + 1 and a % 5 == 1 and a // 5 != 2)
        ]
    obs = np.array(HISTOGRAM, dtype=np.int64)
    if name == "shuffled":
        obs = np.random.default_rng(4611).permutation(obs)
    return World(
        name, "historical", "historical", _grid(cells, edges), obs.repeat(4), cells
    )


def _rooms(cells: tuple[Cell, ...], rng: np.random.Generator) -> list[Edge]:
    """Cut each axis once, retaining one or more doorways per wall segment."""
    boundaries = [int(rng.integers(1, size + 1)) for size in cells[-1]]
    doors: dict[tuple[int, int], list[Edge]] = {}
    edges: list[Edge] = []
    for a, b in _grid_edges(cells):
        d = int(cells[a][1] != cells[b][1])
        if cells[b][d] == boundaries[d]:
            region = int(cells[a][1 - d] >= boundaries[1 - d])
            doors.setdefault((d, region), []).append((a, b))
        else:
            edges.append((a, b))
    for options in doors.values():
        edges.append(options[int(rng.integers(len(options)))])
    return edges


def _maze(cells: tuple[Cell, ...], rng: np.random.Generator) -> list[Edge]:
    """Randomized Kruskal spanning tree with one short-cut per ten cells."""
    groups = np.arange(len(cells))
    candidates = _grid_edges(cells)
    result: list[Edge] = []
    spare: list[Edge] = []
    for k in rng.permutation(len(candidates)):
        a, b = candidates[k]
        if groups[a] != groups[b]:
            groups[groups == groups[b]] = groups[a]
            result.append((a, b))
        else:
            spare.append((a, b))
    return result + spare[: len(cells) // 10]


def _generated(family: str, poses: int, symbols: int, index: int) -> World:
    rng = np.random.default_rng(
        [20161215, FAMILIES.index(family), poses, symbols, index]
    )
    split = "development" if index == 0 else "heldout"
    name = f"{family}-{poses}-{symbols}-{index}"
    if family == "graph":
        # Three action-specific permutations. A Hamiltonian first action ensures reachability.
        cycle = rng.permutation(poses)
        succ = np.empty((poses, 3), dtype=np.int64)
        succ[cycle, 0] = np.roll(cycle, 1)
        succ[:, 1:] = np.column_stack((rng.permutation(poses), rng.permutation(poses)))
        obs = rng.permutation(np.arange(poses, dtype=np.int64) % symbols)
        return World(name, family, split, succ, obs)
    cells = tuple(divmod(i, 5 if poses == 80 else 8) for i in range(poses // 4))
    edges = (_maze if family == "maze" else _rooms)(cells, rng)
    obs = rng.permutation(np.arange(len(cells), dtype=np.int64) % symbols).repeat(4)
    return World(name, family, split, _grid(cells, edges), obs, cells)


def generate() -> list[World]:
    """The five reference worlds then 3 families × 2 sizes × 2 alias levels × 5 instances."""
    return [_historical(name) for name in HISTORICAL] + [
        _generated(*spec) for spec in product(FAMILIES, (80, 160), (5, 10), range(5))
    ]


# RGB reflectance of the ten local wall materials. Same palette in every world.
_PALETTE = np.array(
    [
        (68, 125, 181),
        (214, 95, 78),
        (75, 164, 113),
        (217, 170, 67),
        (150, 113, 190),
        (53, 161, 181),
        (191, 100, 102),
        (110, 151, 79),
        (225, 135, 83),
        (145, 119, 165),
    ],
    dtype=np.float64,
)


def render(w: World) -> Pixels:
    """32×32 RGB first-person views. All randomness is in the world construction."""
    if w.visual is not None:
        raise ValueError(
            "Render the paired symbolic world, not its encoded observations"
        )
    y, x = np.indices((32, 32))
    side = np.minimum(x, 31 - x)
    depth = np.minimum(side, np.minimum(y, 31 - y))
    wall = (depth == side) | (depth >= 7)
    gain = 0.70 + 0.24 * np.minimum(depth, 7) / 7 + 0.06 * (y % 4 != 0)
    room = np.where((y < 16)[..., None], [203, 216, 217], [109, 98, 86])
    image = np.where(
        wall[..., None],
        _PALETTE[w.obs, None, None, :] * gain[..., None],
        room * (0.6 + 0.4 * depth / 7)[..., None],
    )
    # Left, front, right portals reveal the surface color one step beyond a doorway.
    # In a graph the three portals correspond to actions 1, 0, 2.
    positions = np.arange(len(w.obs))
    for act, lo, hi, top in ((1, 1, 6, 5), (0, 10, 22, 8), (2, 26, 31, 5)):
        facing = w.succ[:, act] if w.cells and act != 0 else positions
        through = w.succ[facing, 0 if w.cells else act]
        visible = through != facing
        height = 32 - top
        image[visible, top:height, lo:hi] = [44, 39, 39]
        image[visible, top + 1 : height - 1, lo + 1 : hi - 1] = (
            _PALETTE[w.obs[through[visible]], None, None, :] * 0.85
        )
    return np.rint(image).clip(0, 255).astype(np.uint8)


def _features(views: Pixels) -> Float:
    return views.reshape(-1, 8, 4, 8, 4, 3).mean(axis=(2, 4)).reshape(-1, 192) / 255


def _assign(points: Float, centers: Float) -> Index:
    return ((points[:, None] - centers[None]) ** 2).sum(axis=2).argmin(axis=1)


@dataclass(frozen=True, eq=False)
class Encoder:
    """An immutable low-resolution PCA projection and 10-prototype quantizer."""

    mean: Float
    basis: Float
    centers: Float
    training_worlds: tuple[str, ...]

    def __post_init__(self) -> None:
        self.mean.flags.writeable = self.basis.flags.writeable = (
            self.centers.flags.writeable
        ) = False

    @property
    def fingerprint(self) -> str:
        return _digest(
            self.mean, self.basis, self.centers, np.asarray(self.training_worlds)
        )

    def save(self, path: Path) -> None:
        """Persist fitted parameters independently of the linear-algebra runtime."""
        with path.open("xb") as stream:
            np.savez(
                stream,
                mean=self.mean,
                basis=self.basis,
                centers=self.centers,
                training_worlds=np.array(self.training_worlds),
                fingerprint=self.fingerprint,
            )

    @classmethod
    def load(cls, path: Path) -> Encoder:
        with np.load(path, allow_pickle=False) as saved:
            model = cls(
                saved["mean"],
                saved["basis"],
                saved["centers"],
                tuple(saved["training_worlds"].tolist()),
            )
            if str(saved["fingerprint"]) != model.fingerprint:
                raise ValueError("Visual encoder fingerprint mismatch")
            return model

    def encode(self, w: World) -> World:
        pixels = render(w)
        features = _features(pixels) - self.mean
        z = features @ self.basis
        code = _assign(z, self.centers)
        used, labels = np.unique(code, return_inverse=True)
        # Evaluation only. The encoder above never sees pose or symbol labels.
        counts = np.zeros((len(used), int(w.obs.max()) + 1), int)
        np.add.at(counts, (labels, w.obs), 1)
        metrics = {
            "encoder_sha256": self.fingerprint,
            "fit_worlds": list(self.training_worlds),
            "frames_sha256": _digest(pixels),
            "code_ids": used.tolist(),
            "oracle_codes": counts.tolist(),
            "merged_codes": int(((counts > 0).sum(1) > 1).sum()),
            "split_symbols": int(((counts > 0).sum(0) > 1).sum()),
            "oracle_impurity": float(1.0 - counts.max(axis=1).sum() / len(labels)),
            "pca_mse": float(((features - z @ self.basis.T) ** 2).mean()),
            "codebook_mse": float(
                ((features - self.centers[code] @ self.basis.T) ** 2).mean()
            ),
        }
        return replace(w, obs=labels.ravel().astype(np.int64), visual=metrics)


def fit_encoder(worlds: Sequence[World]) -> Encoder:
    """Fit one view encoder using only development images. Stable ordering protects splits."""
    dev = sorted((w for w in worlds if w.split == "development"), key=lambda w: w.name)
    if not dev or len({w.name for w in dev}) != len(dev):
        raise ValueError("Expected a nonempty set of unique development worlds")
    x = np.concatenate([_features(render(w)) for w in dev])
    mean = x.mean(axis=0)
    x -= mean
    basis = np.linalg.eigh(x.T @ x)[1][:, -12:].copy()
    basis *= np.sign(basis[np.abs(basis).argmax(axis=0), np.arange(12)])
    z = x @ basis
    # Farthest-first seeding avoids random restarts and hidden hyperparameter selection.
    chosen = [int((z**2).sum(1).argmax())]
    distances = np.full(len(z), np.inf)
    for _ in range(9):
        distances = np.minimum(distances, ((z - z[chosen[-1]]) ** 2).sum(axis=1))
        if distances.max() < 1e-15:
            raise ValueError("Not enough distinct views for a ten-way codebook")
        chosen.append(int(distances.argmax()))
    centers = z[chosen]
    labels = np.full(len(z), -1, dtype=int)
    for _ in range(100):
        updated = _assign(z, centers)
        if np.array_equal(labels, updated):
            break
        labels = updated
        for i in range(len(centers)):
            if np.any(labels == i):
                centers[i] = z[labels == i].mean(axis=0)
    return Encoder(mean, basis, centers, tuple(w.name for w in dev))


def visualize(worlds: Sequence[World]) -> list[World]:
    """Fit a single encoder, then substitute visual codes with no transition changes."""
    encoder = fit_encoder(worlds)
    return [encoder.encode(w) for w in worlds]
