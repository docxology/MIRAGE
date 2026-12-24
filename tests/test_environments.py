"""Ground truth and split-integrity tests for MIRAGE worlds."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mirage.environments import (
    Encoder,
    World,
    describe,
    fit_encoder,
    generate,
    render,
    visualize,
)

# Archived independent probes, seed 0, branches/worlds.jsonl.
REFERENCE = (
    "f14819ea0ba9e3b64c75f04523cbbcb8ac021c02e56351963088035d6f8dfd0b",
    "4a1c55b99a3bf2ba619fa54910c1a1813417679f770dd0eb6d1d9b1e739459fd",
    "790758f34dfe961bf9f894db19f4b3e8512ddcaa64ea2249eeb02942e608c47b",
    "ccbf0688151fe9f7d3bec38107c38a3ad6986b8795cf3689336cbdf587b7d11c",
    "712fee3f850a509d2264db5941f4637154d1a02562d00b86c81649a114d17688",
)


def test_historical_probes() -> None:
    for i, w in enumerate(generate()[:5]):
        obs, acts, poses = w.walk(8193, 700000 + 100 * i)
        assert np.array_equal(w.succ[poses[:-1], acts[:-1]], poses[1:])
        data = obs.astype("<i4").tobytes() + acts.astype("<i4").tobytes()
        assert hashlib.sha256(data).hexdigest() == REFERENCE[i]


def test_design_and_reachability() -> None:
    worlds = generate()
    assert len(worlds) == len({w.name for w in worlds}) == 65
    assert len({describe(w)["sha256"] for w in worlds}) == 65
    assert Counter(w.split for w in worlds) == {
        "historical": 5,
        "development": 12,
        "heldout": 48,
    }
    groups = Counter((w.family, len(w.obs), len(np.unique(w.obs))) for w in worlds[5:])
    assert len(groups) == 12 and set(groups.values()) == {5}
    for w in worlds:
        d = describe(w)
        json.dumps(d, allow_nan=False)
        assert d["equivalence_classes"] == len(w.obs)
        assert d["required_clones_per_symbol"] <= 32
        if w.cells:
            np.testing.assert_array_equal(
                w.succ[w.succ[:, 1], 2], np.arange(len(w.obs))
            )
        else:
            assert all(len(np.unique(c)) == len(w.obs) for c in w.succ.T)
        with pytest.raises(ValueError):
            w.obs[0] = 0


def test_intrinsic_ambiguity_and_invalid_worlds() -> None:
    w = World(
        "pair",
        "graph",
        "development",
        np.array([[1, 0, 0], [0, 1, 1]]),
        np.array([0, 0]),
    )
    d = describe(w)
    assert d["equivalence_classes"] == 1
    assert d["ambiguous_poses"] == 2 and d["collision_rate"] == 1.0
    with pytest.raises(ValueError, match="connected"):
        replace(w, succ=np.array([[0, 1, 1], [1, 1, 1]]))
    with pytest.raises(ValueError, match="contiguous"):
        replace(w, obs=np.array([0, 2]))
    with pytest.raises(ValueError, match="distinct"):
        fit_encoder([w])


def test_fit_is_blind_to_heldout_and_historical_worlds(tmp_path: Path) -> None:
    worlds = generate()
    dev = [w for w in worlds if w.split == "development"]
    encoder = fit_encoder(worlds)
    assert set(encoder.training_worlds) == {w.name for w in dev}
    assert encoder.fingerprint == fit_encoder(dev[::-1]).fingerprint
    with pytest.raises(ValueError, match="development"):
        fit_encoder(worlds[:5])
    with pytest.raises(ValueError):
        encoder.centers[0, 0] = 0
    path = tmp_path / "encoder.npz"
    encoder.save(path)
    loaded = Encoder.load(path)
    assert loaded.fingerprint == encoder.fingerprint
    assert describe(loaded.encode(worlds[-1])) == describe(encoder.encode(worlds[-1]))
    with pytest.raises(FileExistsError):
        encoder.save(path)
    with np.load(path, allow_pickle=False) as z:
        invalid = dict(z)
    invalid["centers"] *= 0
    np.savez(tmp_path / "tampered.npz", **invalid)
    with pytest.raises(ValueError, match="fingerprint"):
        Encoder.load(tmp_path / "tampered.npz")


def test_paired_tracks() -> None:
    worlds = generate()
    visual = visualize(worlds)
    assert len(visual) == 65
    assert any(describe(w)["excess_poses_at_k32"] for w in visual)
    assert any(w.visual and w.visual["merged_codes"] for w in visual)
    for w, v in zip(worlds, visual, strict=True):
        assert w.name == v.name and v.succ is w.succ
        assert render(w).shape == (len(w.obs), 32, 32, 3)
        assert 2 <= len(np.unique(v.obs)) <= 10
        assert v.visual
        assert v.visual["pca_mse"] <= v.visual["codebook_mse"] + 1e-12
        np.testing.assert_array_equal(
            np.array(v.visual["oracle_codes"]).sum(axis=1), np.bincount(v.obs)
        )
        np.testing.assert_array_equal(w.walk(300, 2)[1:], v.walk(300, 2)[1:])
        json.dumps(describe(v), allow_nan=False)
    with pytest.raises(ValueError, match="paired"):
        render(visual[0])
