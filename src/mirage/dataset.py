"""No external source code is required to generate the paired streams."""

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from .environments import World


def digest(file: Path) -> str:
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def initialize(mask: np.ndarray, seed: int, legacy: bool) -> np.ndarray:
    if legacy:
        import jax
        import jax.numpy as jnp

        jax.config.update("jax_enable_x64", True)
        support = jnp.array(mask)
        alpha = 2.5 / jnp.maximum(support.sum(-1, keepdims=True), 1)
        g = jax.random.gamma(jax.random.PRNGKey(seed), alpha, support.shape)
        row = jnp.where(support, jnp.maximum(g, 1e-30), 0.0)
        return np.asarray(row / row.sum(-1, keepdims=True))
    rng = np.random.default_rng(seed + 34000)
    random_gamma = rng.gamma(2.5 / mask.sum(-1, keepdims=True), size=mask.shape)
    p = np.where(mask, np.maximum(random_gamma, 1e-30), 0.0)
    return p / p.sum(-1, keepdims=True)


def prepare(
    world: World, track: str, idx: int, seed: int, folder: Path, steps: int = 2000
) -> dict[str, Any]:
    tr = world.walk(20000, seed)
    obs, acts, poses = tr
    m = int(world.obs.max() + 1)
    seen = np.zeros((3, m, m), bool)
    seen[acts[:-1], obs[:-1], obs[1:]] = True
    if not np.all(seen.any(axis=2)):
        raise ValueError("empty training support")
    mask = np.repeat(np.repeat(seen, 32, axis=1), 32, axis=2)
    p = initialize(mask, seed, world.split == "historical")
    starts = np.random.default_rng(1000 + seed).integers(
        0, len(acts) - 33, size=(steps, 64)
    )
    probe = world.walk(8193, 700000 + 100 * idx + seed)
    folder.mkdir(parents=True, exist_ok=True)

    def put(file, arrays):
        with (folder / file).open("wb") as out:
            for a in arrays:
                np.asarray(a, dtype="<f8" if a.dtype.kind == "f" else "<i4").tofile(out)

    put(f"in{seed}.dat", [p, obs, acts, starts])
    put(f"pose{seed}.dat", [poses])
    put(f"test{seed}.dat", probe[:2])
    return {
        "train": tr,
        "starts": starts,
        "probe": probe,
        "cal": world.walk(10000, 91001),
        "weights": world.walk(10000, 91002),
        "test": world.walk(4000, 999),
        "initial": p,
    }
