"""REMAP. Measure, align and play back movement in probability space."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment  # type: ignore[import-untyped]

from .splice import Checkpoint

ORDER = ("step", "action", "symbol", "clone")


def _amounts(x: np.ndarray, ndim: int) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != ndim or not a.size or not np.isfinite(a).all() or a.min() < 0:
        raise ValueError(f"expected finite nonnegative {ndim}-axis amounts")
    return a


def _probability_pair(
    before: np.ndarray, after: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    p, q = np.asarray(before, dtype=np.float64), np.asarray(after, dtype=np.float64)
    if p.shape != q.shape or not p.size or p.ndim < 2:
        raise ValueError("expected aligned probability rows")
    for x in (p, q):
        if x.min() < 0 or not np.allclose(x.sum(-1), 1, atol=1e-10, rtol=0):
            raise ValueError(
                "probability rows must be finite, nonnegative and sum to one"
            )
    return p, q


def row_tv(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Total variation displacement for each row along the last axis."""
    p, q = _probability_pair(before, after)
    return np.abs(q - p).sum(-1) / 2


def _rescale(profile: np.ndarray, total: float) -> np.ndarray:
    current = profile.sum()
    if not np.isfinite(current) or not np.isfinite(total):
        raise ValueError("nonfinite total movement")
    if current == total:
        return profile.copy()
    if current == 0:
        raise ValueError("cannot spend a positive budget with an empty profile")
    return profile * (total / current)


def match(donor: np.ndarray, live: np.ndarray) -> np.ndarray:
    """Return donor indices for each recipient clone, shared across actions."""
    source, goal = _amounts(donor, 3), _amounts(live, 3)
    if source.shape != goal.shape:
        raise ValueError("mismatched donor and live profile shapes")
    target = _rescale(goal, float(source.sum()))
    _, symbols, k = source.shape
    order = np.empty((symbols, k), dtype=np.int64)
    for m in range(symbols):
        cost = np.abs(target[:, m, :, None] - source[:, m, None, :]).sum(axis=0)
        row, col = linear_sum_assignment(cost)
        order[m, row] = col
    return order


def permute(profile: np.ndarray, permutation: np.ndarray) -> np.ndarray:
    """Apply one bijection per symbol, identically for each action."""
    x, idx = _amounts(profile, 3), np.asarray(permutation)
    if (
        idx.shape != x.shape[1:]
        or idx.dtype.kind not in "iu"
        or not np.all(np.sort(idx, axis=1) == np.arange(x.shape[-1]))
    ):
        raise ValueError("expected a within-symbol clone permutation")
    return np.take_along_axis(x, idx[None], axis=2)


@dataclass(frozen=True, eq=False)
class Tape:
    """Read-only movement requests in [step, action, symbol, clone] order."""

    amounts: np.ndarray
    provenance: str

    def __post_init__(self) -> None:
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise ValueError("missing tape provenance")
        a = _amounts(self.amounts, 4)
        frozen = np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)
        object.__setattr__(self, "amounts", frozen)

    @classmethod
    def record(cls, trajectory: np.ndarray, provenance: str) -> Tape:
        """Record TV from a path indexed by state, action, symbol, clone, destination."""
        path = np.asarray(trajectory)
        return cls(row_tv(path[:-1], path[1:]), provenance)

    def save(self, path: str | Path) -> None:
        header = json.dumps(
            {"schema": "remap/1", "order": ORDER, "provenance": self.provenance},
            sort_keys=True,
        )
        Checkpoint({"amounts": self.amounts}, len(self.amounts), 0, header).save(path)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        shape: tuple[int, ...] | None = None,
        provenance: str | None = None,
    ) -> Tape:
        cp = Checkpoint.load(path)
        h = json.loads(cp.provenance)
        if (
            h.get("schema") != "remap/1"
            or h.get("order") != list(ORDER)
            or set(cp.arrays) != {"amounts"}
            or cp.step != len(cp.arrays["amounts"])
        ):
            raise ValueError("unexpected tape layout")
        if shape is not None and cp.arrays["amounts"].shape != tuple(shape):
            raise ValueError("unexpected tape dimensions")
        if provenance is not None and h["provenance"] != provenance:
            raise ValueError("unexpected tape provenance")
        return cls(cp.arrays["amounts"], h["provenance"])

    @classmethod
    def legacy(
        cls,
        path: str | Path,
        *,
        provenance: str,
        shape: tuple[int, ...] = (2000, 3, 9, 32),
        order: tuple[str, ...] = ORDER,
    ) -> Tape:
        """Import a headerless, little-endian float64 historical tape."""
        if tuple(order) != ORDER or len(shape) != 4 or any(i <= 0 for i in shape):
            raise ValueError("invalid legacy dimensions or axis order")
        if Path(path).stat().st_size != 8 * np.prod(shape):
            raise ValueError("legacy tape length does not match declared dimensions")
        return cls(np.fromfile(path, dtype="<f8").reshape(shape), provenance)

    def replay(
        self,
        step: int,
        *,
        lag: int = 0,
        swap: int = 0,
        live: np.ndarray | None = None,
        permutation: np.ndarray | None = None,
    ) -> np.ndarray:
        """Replay a profile at the current total, optionally reassigning recipients.

        Positive lags read earlier steps. Swap exchanges adjacent groups of
        the supplied size, keeping the final incomplete pair untouched.
        """
        n = len(self.amounts)
        if not all(isinstance(k, (int, np.integer)) for k in (step, lag, swap)):
            raise ValueError("step, lag and swap must be integers")
        if not 0 <= step < n or swap < 0 or (lag and swap):
            raise ValueError("invalid step or conflicting time controls")
        if live is not None and permutation is not None:
            raise ValueError("use live alignment or a supplied permutation")
        i = max(0, min(n - 1, step - lag))
        if swap and step < n // (2 * swap) * (2 * swap):
            i = step + (swap if step // swap % 2 == 0 else -swap)
        profile = _rescale(self.amounts[i], float(self.amounts[step].sum()))
        if live is not None:
            permutation = match(profile, live)
        return profile if permutation is None else permute(profile, permutation)


@dataclass(frozen=True, eq=False)
class Allocation:
    probabilities: np.ndarray
    requested: np.ndarray
    realized: np.ndarray
    capacity: np.ndarray


def allocate(
    before: np.ndarray, proposal: np.ndarray, amounts: np.ndarray
) -> Allocation:
    """Follow each probability chord to the requested TV or the simplex boundary.

    No implicit redistribution. A zero direction or exhausted capacity yields
    a measurable shortfall in that row.
    """
    p, q = _probability_pair(before, proposal)
    requested = _amounts(amounts, p.ndim - 1).copy()
    if requested.shape != p.shape[:-1]:
        raise ValueError("amounts must specify one distance per row")
    delta = q - p
    peak = p.argmax(axis=-1, keepdims=True)
    corrected = np.take_along_axis(delta, peak, axis=-1) - delta.sum(-1, keepdims=True)
    np.put_along_axis(delta, peak, corrected, axis=-1)
    length = np.abs(delta).sum(-1, keepdims=True) / 2
    direction = np.divide(delta, length, where=length > 1e-13, out=np.zeros_like(delta))
    limits = np.divide(p, -direction, where=direction < 0, out=np.full_like(p, np.inf))
    capacity = limits.min(-1)
    capacity[~np.isfinite(capacity)] = 0
    result = np.maximum(p + direction * np.minimum(capacity, requested)[..., None], 0)
    result /= result.sum(-1, keepdims=True)
    result = np.where((requested == 0)[..., None] | (length <= 1e-13), p, result)
    return Allocation(result, requested, row_tv(p, result), capacity)
