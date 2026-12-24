"""Audit realized walk support without training models or releasing test scores."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .dataset import digest
from .environments import Encoder, generate


def scan(directory: Path) -> list[dict]:
    protocol = json.loads((directory / "protocol.json").read_text())
    if digest(directory / "encoder.npz") != protocol["encoder"]:
        raise ValueError("encoder hash")
    encoder = Encoder.load(directory / "encoder.npz")
    records = []
    for i, oracle in enumerate(generate()):
        for track, world in (("symbolic", oracle), ("visual", encoder.encode(oracle))):
            m = int(world.obs.max()) + 1

            def blocks(length: int, seed: int) -> np.ndarray:
                obs, actions, _ = world.walk(length, seed)
                seen = np.zeros((3, m, m), bool)
                seen[actions[:-1], obs[:-1], obs[1:]] = True
                return seen

            shared = dict(
                calibration=blocks(10000, 91001),
                weights=blocks(10000, 91002),
                test=blocks(4000, 999),
            )
            for s in range(5):
                train = blocks(20000, s)
                checks = dict(shared, probe=blocks(8193, 700000 + 100 * i + s))
                records.append(
                    dict(
                        world=world.name,
                        track=track,
                        split=world.split,
                        seed=s,
                        empty_rows=int((~train.any(axis=-1)).sum()),
                        train_blocks=int(train.sum()),
                        **{
                            k + "_unseen": int((v & ~train).sum())
                            for k, v in checks.items()
                        },
                    )
                )
    return records
