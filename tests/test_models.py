"""Leakage, analytic likelihood and deterministic restart tests on real models."""

from itertools import product

import numpy as np
import pytest
import torch

from mirage import models


def cycle(n=257, phase=0):
    s = (np.arange(n) + phase) % 4
    return s // 2, np.zeros_like(s), s


def batches(n=3):
    return np.random.default_rng(2).integers(225, size=(n, 64))


def binary_table(probability=0.5):
    dist = np.repeat([1 - probability, probability], 32) / 32
    return np.tile(dist, (3, 64, 1))


def test_uniform_codes_and_pose_calibration():
    stream = cycle()
    flat = binary_table()
    score = models.evaluate(flat, stream, stream, 4)
    assert score == {"next_bits": 1, "multistep_bits": 1, "localization": 0.5}
    # Collapse each pair of aliased poses. The observation suffices now.
    simple = (stream[0], stream[1], stream[0])
    assert models.evaluate(flat, simple, simple, 2)["localization"] == 1
    # A hidden-state table can remember which aliased pose was occupied.
    table = np.zeros_like(flat)
    table[:, 0:32:2, 1] = 1
    table[:, 1:32:2, 32] = 1
    table[:, 32:64:2, 33] = 1
    table[:, 33:64:2, 0] = 1
    recovered = models.evaluate(table, stream, cycle(phase=1), 4)
    assert recovered["next_bits"] == 1 / 32
    assert recovered["multistep_bits"] == 0
    assert recovered["localization"] == 1


def test_clone_marginal_matches_three_step_markov_matrix():
    p = np.array([[0.9, 0.1], [0.7, 0.3]])
    t = np.tile(p.repeat(32, 0).repeat(32, 1) / 32, (3, 1, 1))
    data = cycle(33)
    actual = models.evaluate(t, data, data, 4)
    z = data[0]
    expected = -np.log2(np.linalg.matrix_power(p, 3)[z[-4], z[-1]])
    assert actual["multistep_bits"] == pytest.approx(expected)
    assert actual["next_bits"] == pytest.approx(-np.log2(p[z[:-1], z[1:]]).mean())


def test_impossible_events_penalized_without_dropping_unseen_poses():
    calibration = (np.zeros(65, dtype=int),) * 3
    test = cycle()
    out = models.evaluate(binary_table(0), calibration, test, 4)
    assert out["next_bits"] == pytest.approx(-np.log2(models.FLOOR) / 2)
    assert out["localization"] == 0.25
    assert np.isfinite(
        list(models.evaluate(np.zeros((3, 64, 64)), calibration, test, 4).values())
    ).all()


@pytest.mark.parametrize("kind", ["gru", "transformer"])
def test_training_and_resume_identical_without_using_pose_labels(kind, tmp_path):
    data = cycle()
    starts = batches(8)
    before = torch.random.get_rng_state()
    full = models.train(kind, data, starts, 2, 19)
    assert torch.equal(torch.random.get_rng_state(), before)
    ckpt = tmp_path / "resume" / "state.pt"
    warm = models.train(kind, data, starts[:2], 2, 19, checkpoint=ckpt)
    # The pose array is intentionally misaligned. It never enters training.
    new_walk = (data[0], data[1], np.array([-3]))
    resume = models.train(kind, new_walk, starts, 2, 19, checkpoint=ckpt)
    assert resume.steps == 8 and resume.lr == 0.003
    assert not resume.training
    for a, b in zip(full.parameters(), resume.parameters(), strict=True):
        assert torch.equal(a, b)
    assert (
        models.evaluate(full, data, cycle(phase=2), 4)["next_bits"]
        < models.evaluate(warm, data, cycle(phase=2), 4)["next_bits"]
    )
    changed = starts.copy()
    changed[0, 0] += 1
    with pytest.raises(ValueError, match="checkpoint"):
        models.train(kind, data, changed, 2, 19, checkpoint=ckpt)


@pytest.mark.parametrize("kind", ["gru", "transformer"])
def test_causal_and_exact_forecasts(kind):
    model = models.train(kind, cycle(), batches(), 2, 0)
    rng = np.random.default_rng(751)
    x, a = rng.integers(2, size=(1, 33)), rng.integers(3, size=(1, 32))
    changed = x.copy()
    changed[:, 30:32] = 1 - changed[:, 30:32]
    features, p, future = models._neural_scores(model, x, a, True)
    other, other_p, other_future = models._neural_scores(model, changed, a, True)
    np.testing.assert_allclose(features[:, :30], other[:, :30], atol=1e-6)
    np.testing.assert_allclose(p[:, :29], other_p[:, :29], atol=1e-6)
    np.testing.assert_allclose(future, other_future, atol=1e-6)
    # Independent enumeration via truncated contexts. Change each outgoing
    # action and verify it cannot enter localization at that same position.
    switched = a.copy()
    switched[:, 12] = (switched[:, 12] + 1) % 3
    switched_f, *_ = models._neural_scores(model, x, switched, False)
    np.testing.assert_allclose(features[:, :13], switched_f[:, :13], atol=1e-6)
    exact = 0.0
    with torch.inference_mode():
        for pair in product(range(2), repeat=2):
            seq = x.copy()
            seq[:, 30:32] = pair
            pr = 1.0
            for pos in range(29, 32):
                logits, _ = model(
                    torch.from_numpy(seq[:, : pos + 1]),
                    torch.from_numpy(a[:, : pos + 1]),
                )
                pr *= logits[0, -1].double().softmax(-1)[seq[0, pos + 1]].item()
            exact += pr
    assert future[0] == pytest.approx(exact, abs=1e-6)


def test_invalid_inputs():
    data = cycle()
    for kind, starts, lr in [
        ("future", batches(), 0.003),
        ("gru", batches(), float("nan")),
        ("gru", batches()[:, :1], 0.003),
        ("gru", batches() + 256, 0.003),
    ]:
        with pytest.raises(ValueError):
            models.train(kind, data, starts, 2, 1, lr=lr)
    for invalid in [
        np.ones((2, 64, 64)),
        np.ones((3, 64, 64)),
        -binary_table(),
        np.full((3, 64, 64), np.nan),
    ]:
        with pytest.raises(ValueError):
            models.evaluate(invalid, data, data, 4)
    for walk in [cycle(12), (*data[:2], np.zeros(10, dtype=int))]:
        with pytest.raises(ValueError):
            models.evaluate(binary_table(), data, walk, 4)
