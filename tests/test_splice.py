"""Counterfactual state tests without an optimizer backend."""

import numpy as np
import pytest

from mirage import splice


def state(x=1, age=12):
    return splice.Checkpoint(
        {
            "m": np.full(2, x, dtype=float),
            "v": np.full(2, x**2, dtype=float),
            "p": np.array([0.1 * x, 1 - 0.1 * x]),
            "random": np.array([111, 222], dtype=np.uint64),
        },
        30 + age,
        age,
        f"run-{x}",
    )


def test_exact_round_trip_and_integrity(tmp_path):
    f = tmp_path / "data" / "state"
    original = state()
    original.save(f)
    restored = splice.Checkpoint.load(f)
    assert original.digest == restored.digest
    assert original.step == restored.step and original.provenance == restored.provenance
    for name, a in original.arrays.items():
        b = restored.arrays[name]
        assert a.tobytes() == b.tobytes() and a.dtype == b.dtype
        assert not np.shares_memory(a, b)
    with np.load(f, allow_pickle=False) as data:
        fields = dict(data)
    fields["arr_0"][0] += 1
    with f.open("wb") as out:
        np.savez(out, **fields)
    with pytest.raises(ValueError, match="digest"):
        splice.Checkpoint.load(f)
    with f.open("wb") as out:
        np.savez(out, **fields, extra=np.ones(1))
    with pytest.raises(ValueError, match="members"):
        splice.Checkpoint.load(f)


def test_mix_age_reset_and_schedule_are_independent():
    r, d = state(), state(2, 7)
    baseline = r.digest
    mixed = splice.mix(r, d, ["m"])
    np.testing.assert_array_equal(mixed.arrays["m"], d.arrays["m"])
    np.testing.assert_array_equal(mixed.arrays["v"], r.arrays["v"])
    assert mixed.adam_step == r.adam_step
    whole = splice.mix(r, d, counter="donor")
    assert whole.step == r.step and whole.adam_step == d.adam_step
    assert whole.provenance == r.provenance
    np.testing.assert_array_equal(whole.arrays["v"], d.arrays["v"])
    assert r.digest == baseline
    with pytest.raises(ValueError):
        whole.arrays["m"].setflags(write=True)
    with pytest.raises(TypeError):
        whole.arrays["p"] = np.ones(2)
    cleared = splice.reset_adam(mixed)
    assert cleared.step == r.step and cleared.adam_step == 0
    g = np.array([-2.0, 0.03])
    delta, after = splice.adam_proposal(cleared, g)
    np.testing.assert_allclose(delta, -g / (np.abs(g) + 1e-8))
    np.testing.assert_allclose(after.arrays["v"], 0.001 * g**2)
    assert after.adam_step == 1 and after.step == r.step
    committed = after.branch(step=after.step + 1)
    assert committed.step == r.step + 1


def test_incompatible_states_fail_closed():
    src = state()
    for key, value in [
        ("m", np.array([np.nan, 2.0])),
        ("v", np.zeros(3)),
        ("m", np.zeros(2, dtype=int)),
    ]:
        with pytest.raises(ValueError):
            src.branch({key: value})
    for args in [({}, 1, 1, "a"), (src.arrays, -1, 1, "a"), (src.arrays, 0, 0, "")]:
        with pytest.raises(ValueError):
            splice.Checkpoint(*args)
    with pytest.raises(ValueError):
        splice.mix(src, src, fields=["m", "m"])
    with pytest.raises(ValueError):
        splice.mix(src, src, counter="unknown")
    with pytest.raises(ValueError):
        splice.adam_proposal(src, np.ones(3))
    with pytest.raises(ValueError):
        splice.adam_proposal(src, np.ones(2), beta1=1)
