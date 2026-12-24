"""SPLICE. Immutable named-array checkpoints and controlled Adam interventions."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np


def _snapshot(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x)
    if a.dtype.kind not in "buifc" or not np.isfinite(a).all():
        raise ValueError("state must consist of finite numeric or boolean arrays")
    # Bytes ownership makes it impossible to set the write flag back to True.
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


@dataclass(frozen=True, eq=False)
class Checkpoint:
    """An exact, immutable state prior to a scheduled update.

    Both counters are counts of *completed* updates. The schedule counter
    need not equal the optimizer age after a moment reset.
    """

    arrays: Mapping[str, np.ndarray]
    step: int
    adam_step: int
    provenance: str

    def __post_init__(self) -> None:
        for k in ("step", "adam_step"):
            v = getattr(self, k)
            if not isinstance(v, (int, np.integer)) or isinstance(v, bool) or v < 0:
                raise ValueError("counters must be nonnegative integers")
            object.__setattr__(self, k, int(v))
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise ValueError("missing provenance")
        if not self.arrays or not all(isinstance(k, str) and k for k in self.arrays):
            raise ValueError("each state array requires a name")
        values = {k: _snapshot(self.arrays[k]) for k in sorted(self.arrays)}
        object.__setattr__(self, "arrays", MappingProxyType(values))

    def _manifest(self) -> dict:
        return {
            "schema": "splice/1",
            "provenance": self.provenance,
            "step": self.step,
            "adam_step": self.adam_step,
            "fields": [
                [
                    name,
                    a.dtype.str,
                    list(a.shape),
                    hashlib.sha256(a.tobytes()).hexdigest(),
                ]
                for name, a in self.arrays.items()
            ],
        }

    @property
    def digest(self) -> str:
        return hashlib.sha256(
            json.dumps(self._manifest(), sort_keys=True).encode()
        ).hexdigest()

    def save(self, path: str | Path) -> None:
        """Atomically publish one checkpoint. The filename is used verbatim."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".partial")
        with tmp.open("wb") as f:
            np.savez(
                f,
                *self.arrays.values(),
                manifest=json.dumps(self._manifest()),
                digest=self.digest,
            )
        tmp.replace(dest)

    @classmethod
    def load(cls, path: str | Path) -> Checkpoint:
        """Validate names, array content and metadata without loading Python objects."""
        with np.load(path, allow_pickle=False) as f:
            h = json.loads(f["manifest"].item())
            fields = h["fields"]
            keys = {"manifest", "digest"} | {f"arr_{i}" for i in range(len(fields))}
            if set(f.files) != keys or len(f.files) != len(keys):
                raise ValueError("unexpected checkpoint members")
            arrays = {field[0]: f[f"arr_{i}"] for i, field in enumerate(fields)}
            state = cls(arrays, h["step"], h["adam_step"], h["provenance"])
            if h != state._manifest() or f["digest"].item() != state.digest:
                raise ValueError("invalid checkpoint schema or digest")
            return state

    def branch(
        self,
        replacements: Mapping[str, np.ndarray] | None = None,
        *,
        step: int | None = None,
        adam_step: int | None = None,
    ) -> Checkpoint:
        """Substitute selected arrays. Reject accidental reshaping or casting."""
        arrays = dict(self.arrays)
        for k, x in (replacements or {}).items():
            ref, new = arrays[k], np.asarray(x)
            if ref.shape != new.shape or ref.dtype != new.dtype:
                raise ValueError(f"incompatible shape or dtype for {k}")
            arrays[k] = new
        return Checkpoint(
            arrays,
            self.step if step is None else step,
            self.adam_step if adam_step is None else adam_step,
            self.provenance,
        )


def mix(
    recipient: Checkpoint,
    donor: Checkpoint,
    fields: Sequence[str] = ("m", "v"),
    *,
    counter: str = "recipient",
) -> Checkpoint:
    """Transplant named fields and optionally optimizer age. Preserve schedule time."""
    if counter not in {"recipient", "donor"}:
        raise ValueError("counter must be recipient or donor")
    if isinstance(fields, str) or len(set(fields)) != len(fields):
        raise ValueError("fields must be a sequence of distinct names")
    age = donor.adam_step if counter == "donor" else recipient.adam_step
    return recipient.branch({k: donor.arrays[k] for k in fields}, adam_step=age)


def reset_adam(state: Checkpoint) -> Checkpoint:
    """Clear moments and bias-correction age while retaining schedule time."""
    return state.branch(
        {key: np.zeros_like(state.arrays[key]) for key in ("m", "v")}, adam_step=0
    )


def adam_proposal(
    state: Checkpoint,
    gradient: np.ndarray,
    *,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> tuple[np.ndarray, Checkpoint]:
    """Return a descent direction and updated moments without advancing the schedule.

    Apply the chosen parameterization and increment the schedule explicitly
    when committing the proposal, or discard the returned state to roll back.
    """
    if not (0 <= beta1 < 1 and 0 <= beta2 < 1 and np.isfinite(eps) and eps > 0):
        raise ValueError("invalid Adam hyperparameters")
    m, v = state.arrays["m"], state.arrays["v"]
    g = np.asarray(gradient)
    if (
        g.shape != m.shape
        or m.shape != v.shape
        or m.dtype != v.dtype
        or m.dtype.kind != "f"
        or g.dtype.kind != "f"
        or np.any(v < 0)
    ):
        raise ValueError("invalid or incompatible Adam arrays")
    grad = g.astype(m.dtype, copy=False)
    t = state.adam_step + 1
    first = beta1 * m + (1 - beta1) * grad
    second = beta2 * v + (1 - beta2) * grad**2
    after = state.branch({"m": first, "v": second}, adam_step=t)
    direction = -(first / (1 - beta1**t)) / (np.sqrt(second / (1 - beta2**t)) + eps)
    return direction, after
