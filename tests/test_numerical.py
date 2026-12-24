"""Independent dense references for the sparse CPU engine.

Three real updates suffice to exercise gradient history and sign changes.
No published archive, saved scores or held-out worlds enter these checks.
"""

import subprocess

import numpy as np
import pytest

from mirage import dataset, engine, environments, protocol, scoring

STEPS = 3
SEED = 1


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    root = tmp_path_factory.mktemp("mirage-numerical")
    worlds = environments.generate()
    idx = next(i for i, w in enumerate(worlds) if w.split == "development")
    w = worlds[idx]
    inp = dataset.prepare(w, "symbolic", idx, SEED, root, STEPS)
    exe, so = engine.build(root / "bin", int(w.obs.max()) + 1, STEPS)
    arms = (
        "logit",
        "post",
        "post_unit",
        "post_match",
        "post_shuffle_match",
        "root",
        "gauge",
        "abs_memory",
        "pair_logit",
        "rate_pair_logit",
        "donor",
        "RRR",
        "self",
        "coherent",
    )
    for job in protocol.selected(STEPS, arms):
        subprocess.run(
            [exe, root, root, str(SEED), job.code, job.mode, str(5 * idx + SEED)],
            check=True,
            timeout=15,
        )
    run = root / str(SEED)
    return w, inp, run, scoring.Filter(so)


def _array(path, data):
    return np.fromfile(path, dtype="<f8").reshape(data["initial"].shape)


def _records(run, arm, name="steps"):
    return np.genfromtxt(run / arm / f"{name}.csv", delimiter=",", names=True)


def test_dense_adam_and_rescaling(native):
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    _, data, run, _ = native
    p0 = data["initial"]
    mask = p0 > 0
    support = mask.sum(axis=2, keepdims=True)
    assert np.unique(support).size > 1
    symbols = jnp.arange(p0.shape[-1]) // 32

    def loss(z, observations, actions):
        # Dense matrix products over every clone and action. Differentiate the
        # predictive likelihood directly, without the kernel's backward messages.
        transition = jax.nn.softmax(jnp.where(mask, z, -jnp.inf), axis=-1)
        initial = (observations[:, :1] == symbols) / jnp.float64(32)

        def step(posterior, frame):
            act, target = frame
            pred = jnp.einsum("bi,aij->abj", posterior, transition)
            joint = pred[act, jnp.arange(len(act))] * (symbols == target[:, None])
            mass = joint.sum(axis=-1, keepdims=True)
            return joint / mass, -jnp.log2(mass)

        _, costs = jax.lax.scan(step, initial, (actions.T, observations[:, 1:].T))
        return costs.mean(), transition

    differentiate = jax.jit(jax.value_and_grad(loss, has_aux=True))
    obs, acts, _ = data["train"]
    for arm in ("post", "post_unit"):
        log = _records(run, arm)
        z = np.log(p0 + 1e-30)
        first = np.zeros_like(z)
        second = np.zeros_like(z)
        for t, starts in enumerate(data["starts"]):
            ix = starts[:, None] + np.arange(33)
            (cost, transition), gradient = differentiate(z, obs[ix], acts[ix[:, :-1]])
            g, p = np.asarray(gradient), np.asarray(transition)
            assert g.dtype == np.float64
            if t == 0:
                compiled = _array(run / "logit/grad.bin", data)
                np.testing.assert_allclose(compiled, g, atol=1e-13, rtol=1e-10)
                assert np.max(np.abs(g)) > 1e-6
            assert log["loss_pre"][t] == pytest.approx(float(cost), abs=1e-11)
            first = 0.9 * first + 0.1 * g
            second = 0.999 * second + 0.001 * g**2
            u = -(first / (1 - 0.9 ** (t + 1))) / (
                np.sqrt(second / (1 - 0.999 ** (t + 1))) + 1e-8
            )
            centered = u - (u * p).sum(-1, keepdims=True)
            if arm == "post":
                # The multiplier comes after the two ordinary logit recurrences.
                centered *= np.clip(
                    1 / np.sqrt(support * np.maximum(p, 1e-100)), 0.25, 4.0
                )
            z = z + 0.05 * (1 + np.cos(np.pi * t / STEPS)) * centered
        prob = np.exp(np.where(mask, z, -np.inf))
        expected = prob / prob.sum(axis=-1, keepdims=True)
        actual = _array(run / arm / "T2000.bin", data)
        np.testing.assert_allclose(actual, expected, atol=2e-11, rtol=2e-10)
        assert not actual[~mask].any()
    np.testing.assert_array_equal(
        _array(run / "post_unit/T2000.bin", data),
        _array(run / "logit/T2000.bin", data),
    )
    assert np.max(abs(actual - _array(run / "post/T2000.bin", data))) > 1e-5


def test_signed_root_gauge_requires_reflecting_memory(native):
    _, data, run, _ = native
    root = _array(run / "root/T2000.bin", data)
    reflected = _array(run / "gauge/T2000.bin", data)
    unreflected = _array(run / "abs_memory/T2000.bin", data)
    # A comparison with no crossings would have no power to detect the bug.
    assert _records(run, "root")["sign_flip"][0] > 0
    assert _records(run, "gauge")["sign_flip"].sum() == 0
    np.testing.assert_array_equal(reflected, root)
    assert np.max(abs(unreflected - root)) > 1e-4


def test_matched_steps_and_exact_replay(native):
    _, data, run, _ = native
    target = _records(run, "logit")["tv"]
    for arm in ("post_match", "post_shuffle_match"):
        log = _records(run, arm)
        np.testing.assert_allclose(log["target"], target, atol=1e-13)
        np.testing.assert_allclose(log["tv"], target, atol=1e-12, rtol=1.1e-5)
    for a, b in [("root_vs_logit", "row_logit"), ("rate_root_vs_logit", "rate_logit")]:
        left, right = _records(run, a), _records(run, b)
        assert max(left["max_row_error"].max(), right["max_row_error"].max()) < 1e-10
        np.testing.assert_allclose(left["tv"], right["tv"], rtol=0, atol=1e-10)
        assert left["tv"].min() > 0
    for reference, replay in [("logit", "donor"), ("RRR", "self")]:
        np.testing.assert_array_equal(
            _array(run / reference / "T2000.bin", data),
            _array(run / replay / "T2000.bin", data),
        )
    for arm in ("RRR", "coherent"):
        log = _records(run, arm, "measures")
        np.testing.assert_allclose(log["requested"], target, rtol=0, atol=1e-13)
        assert np.all(np.abs(log["requested"] - log["got"]) <= log["mae"] + 1e-13)


def _dense_filter(table, walk, n, segment=0):
    """Condition dense forecasts on symbols without indexing transition blocks."""
    obs, actions, poses = walk
    length = len(obs) - 1
    if segment:
        length -= length % segment
    symbols = np.arange(table.shape[1]) // 32
    counts = np.zeros((n, len(symbols)))
    loss = 0.0
    for t in range(length):
        if t == 0 or (segment and t % segment == 0):
            posterior = (symbols == obs[t]) / 32.0
        counts[poses[t]] += posterior
        joint = (posterior @ table[actions[t]]) * (symbols == obs[t + 1])
        mass = joint.sum()
        posterior = joint / mass
        loss -= np.log2(mass)
    return counts, loss / length


def test_float64_filter_and_fixed_pair_scorer(native):
    w, data, run, lib = native
    n = len(w.obs)
    table = _array(run / "post/T2000.bin", data)
    ratings = scoring.score(table, w, data, lib)
    for split, seg, key in [("probe", 32, "independent"), ("test", 200, "test_bits")]:
        _, bits = _dense_filter(table, data[split], n, seg)
        assert ratings[key] == pytest.approx(bits, abs=1e-11)
    assert ratings["next_bits"] == pytest.approx(ratings["independent"], abs=1e-11)
    labels, _ = _dense_filter(table, data["cal"], n)
    sources, _ = _dense_filter(table, data["weights"], n)
    np.testing.assert_allclose(
        lib.counts(table, data["cal"], n), labels, rtol=1e-10, atol=1e-10
    )
    assigned = np.where(labels.sum(0) > labels.sum() * 1e-6, labels.argmax(0), -1)
    masses = []
    for pose, row in enumerate(sources):
        belief = row / row.sum() if row.sum() else row
        for act, true_pose in enumerate(w.succ[pose]):
            destination = belief @ table[act]
            masses.append(destination[assigned == true_pose].sum())
    assert ratings["denominator"] == len(masses) == 3 * n
    assert ratings["fresh_mass"] == pytest.approx(np.mean(masses), abs=1e-11)
