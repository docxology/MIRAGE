"""Independent fixtures for movement, assignment and tape integrity."""

import itertools
import json

import numpy as np
import pytest

from mirage import remap, splice


def amounts():
    return np.random.default_rng(107).uniform(0, 0.2, size=(7, 3, 2, 4))


def test_measure_allocate_and_clip():
    p = np.array([[0.5, 0.5], [0.2, 0.8], [0.1, 0.9]])
    q = np.array([[0.4, 0.6], [0.1, 0.9], [0.1, 0.9]])
    movement = np.array([0.3, 0.9, 0.5])
    saved = [a.copy() for a in (p, q, movement)]
    result = remap.allocate(p, q, movement)
    np.testing.assert_allclose(result.probabilities, [[0.2, 0.8], [0, 1], [0.1, 0.9]])
    np.testing.assert_allclose(result.capacity, [0.5, 0.2, 0])
    np.testing.assert_allclose(result.realized, [0.3, 0.2, 0])
    np.testing.assert_allclose(
        remap.allocate(p, q, remap.row_tv(p, q)).probabilities, q
    )
    for u, v in zip(saved, (p, q, movement), strict=True):
        np.testing.assert_array_equal(u, v)
    with pytest.raises(ValueError):
        remap.allocate(p, q, movement[:2])
    with pytest.raises(ValueError):
        remap.row_tv(p, q[:2])
    with pytest.raises(ValueError):
        remap.row_tv(p, q * 2)


def test_tape_round_trip_binary_and_shape(tmp_path):
    a = amounts()
    raw = tmp_path / "tape.bin"
    a.astype("<f8").tofile(raw)
    source = remap.Tape.legacy(raw, provenance="fit-x", shape=a.shape)
    dest = tmp_path / "new.tape"
    source.save(dest)
    loaded = remap.Tape.load(dest, shape=a.shape, provenance="fit-x")
    np.testing.assert_array_equal(a, loaded.amounts)
    a.fill(0)
    assert loaded.amounts.sum() > 0
    for query in ({"shape": (7, 2, 3, 4)}, {"provenance": "fit-y"}):
        with pytest.raises(ValueError):
            remap.Tape.load(dest, **query)
    with pytest.raises(ValueError):
        remap.Tape.legacy(raw, provenance="fit-x")
    with pytest.raises(ValueError):
        remap.Tape.legacy(
            raw,
            provenance="fit-x",
            shape=a.shape,
            order=("clone", "symbol", "action", "step"),
        )
    invalid = json.dumps(
        {"schema": "remap/1", "order": ["step", "symbol", "action", "clone"]}
    )
    splice.Checkpoint({"amounts": a}, len(a), 0, invalid).save(dest)
    with pytest.raises(ValueError):
        remap.Tape.load(dest)
    with pytest.raises(ValueError):
        remap.Tape(a, "")
    with pytest.raises(ValueError):
        remap.Tape(-amounts(), "fit-x")


def test_record_and_time_interventions():
    p = amounts()
    path = np.stack((p, 1 - p), axis=-1)
    tape = remap.Tape.record(path, "path")
    np.testing.assert_allclose(tape.amounts, np.abs(np.diff(p, axis=0)))
    request = tape.replay(0)
    np.testing.assert_array_equal(request, tape.amounts[0])
    request.fill(0)
    assert tape.amounts[0].sum() > 0
    for t, opts, expected in [
        (0, {"lag": 1}, 0),
        (1, {"lag": 1}, 0),
        (2, {"lag": -4}, 5),
        (2, {"swap": 1}, 3),
        (3, {"swap": 2}, 1),
        (1, {"swap": 2}, 3),
        (4, {"swap": 2}, 4),
    ]:
        a = tape.replay(t, **opts)
        assert a.sum() == pytest.approx(tape.amounts[t].sum())
        np.testing.assert_allclose(
            a / a.sum(), tape.amounts[expected] / tape.amounts[expected].sum()
        )
    for params in [
        {"step": -1},
        {"step": 1, "swap": 1, "lag": -1},
        {"step": 1.5},
        {"step": 2, "live": p[0], "permutation": np.ones((2, 4))},
    ]:
        with pytest.raises(ValueError):
            tape.replay(**params)


def test_shared_alignment_against_exhaustive_assignments():
    a = amounts()
    donor, live = a[0], a[1]
    target = live * (donor.sum() / live.sum())
    tape = remap.Tape(a, "fit")
    actual = tape.replay(0, live=live)
    order = remap.match(donor, live)
    np.testing.assert_array_equal(actual, tape.replay(0, permutation=order))
    np.testing.assert_array_equal(np.sort(actual), np.sort(donor))
    for m in range(2):
        costs = [
            np.abs(target[:, m] - donor[:, m, list(pi)]).sum()
            for pi in itertools.permutations(range(4))
        ]
        assert np.abs(target[:, m] - actual[:, m]).sum() == pytest.approx(min(costs))
    # An exact known relabeling should be recovered despite amplitude scaling.
    changed = remap.permute(donor, np.array([[2, 1, 0, 3], [0, 2, 3, 1]]))
    np.testing.assert_array_equal(tape.replay(0, live=changed * 2), changed)
    np.testing.assert_array_equal(a, tape.amounts)
    with pytest.raises(ValueError):
        remap.match(donor, live[:1])
    with pytest.raises(ValueError):
        remap.match(donor, np.zeros_like(donor))
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="nonfinite total"):
        remap.match(donor, np.full_like(donor, 1e308))
    with pytest.raises(ValueError):
        remap.permute(donor, np.zeros((2, 4), dtype=int))
