"""Small causal predictors and fixed-window probes shared with clone graphs.

Only training or evaluating a neural model imports PyTorch. Clone tables are
[action, source, destination] in contiguous blocks of 32 clones per symbol.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

Walk = tuple[np.ndarray, np.ndarray, np.ndarray]

WINDOW = 32
CLONES = 32
WIDTH = 32
ACTIONS = 3
FORECAST = 3
BURN_IN = 8
FLOOR = 1e-300


def _integers(a: np.ndarray, bound: int, name: str) -> np.ndarray:
    x = np.asarray(a)
    if x.dtype.kind not in "iu" or x.size == 0 or x.min() < 0 or x.max() >= bound:
        raise ValueError(f"invalid {name}, expected integers in [0, {bound})")
    return np.ascontiguousarray(x, dtype=np.int64)


def _observations(walk: Walk, symbols: int) -> tuple[np.ndarray, np.ndarray]:
    obs = _integers(walk[0], symbols, "observations")
    act = _integers(walk[1], ACTIONS, "actions")
    if obs.ndim != 1 or obs.shape != act.shape or len(obs) < WINDOW + 1:
        raise ValueError("a walk needs aligned vectors with at least 33 positions")
    return obs, act


class NumericalFailure(FloatingPointError):
    """A failed Adam update, distinct from an I/O or configuration error."""

    def __init__(self, message: str, update: int):
        super().__init__(f"{message} at update {update}")
        self.update = update


def training_support(train_walk: Walk, symbols: int) -> np.ndarray:
    """The observed action, source symbol and destination symbol blocks only."""
    obs, acts = _observations(train_walk, symbols)
    seen = np.zeros((ACTIONS, symbols, symbols), dtype=bool)
    seen[acts[:-1], obs[:-1], obs[1:]] = True
    if not seen.any(-1).all():
        raise ValueError("empty training support")
    return seen


def _network(kind: str, symbols: int) -> Any:
    import torch
    from torch import nn

    class Predictor(nn.Module):
        mask: torch.Tensor
        allowed: torch.Tensor

        def __init__(self) -> None:
            super().__init__()
            self.kind = kind
            self.n_symbols = symbols
            self.embed = nn.Embedding((ACTIONS + 1) * symbols, WIDTH)
            if kind == "gru":
                self.gru = nn.GRU(WIDTH, WIDTH, batch_first=True)
            else:
                self.position = nn.Parameter(0.02 * torch.randn(WINDOW, WIDTH))
                self.block = nn.TransformerEncoderLayer(
                    WIDTH,
                    4,
                    2 * WIDTH,
                    dropout=0.0,
                    batch_first=True,
                    activation="gelu",
                )
                self.register_buffer(
                    "mask", torch.ones(WINDOW, WINDOW, dtype=torch.bool).triu(1)
                )
            self.readout = nn.Linear(WIDTH, ACTIONS * symbols)

        def forward(self, obs: Any, actions: Any) -> tuple[Any, Any]:
            # The last action determines the requested output head only.
            previous = torch.cat(
                (torch.full_like(actions[:, :1], ACTIONS), actions[:, :-1]), dim=1
            )
            x = self.embed(obs * (ACTIONS + 1) + previous)
            if self.kind == "gru":
                features = self.gru(x)[0]
            else:
                n = x.shape[1]
                features = self.block(x + self.position[:n], src_mask=self.mask[:n, :n])
            heads = self.readout(features).view(*x.shape[:2], ACTIONS, symbols)
            logits = heads.gather(
                2, actions[..., None, None].expand(-1, -1, 1, symbols)
            )
            requested = logits.squeeze(2)
            if hasattr(self, "allowed"):
                requested = requested.masked_fill(
                    ~self.allowed[actions, obs], -torch.inf
                )
            return requested, features

    return Predictor()


def _signature(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for array in arrays:
        h.update(str(array.shape).encode())
        h.update(array.tobytes())
    return h.hexdigest()


def train(
    kind: str,
    train_walk: Walk,
    starts: np.ndarray,
    n_symbols: int,
    seed: int,
    *,
    checkpoint: str | Path | None = None,
    lr: float = 0.003,
    masked: bool = False,
    timings: dict[str, float] | None = None,
) -> Any:
    """Fit a deterministic CPU predictor. Resume only from the same data prefix."""
    import torch

    if kind not in {"gru", "transformer"} or not np.isfinite(lr) or lr <= 0:
        raise ValueError("expected gru or transformer and a positive learning rate")
    obs, acts = _observations(train_walk, n_symbols)
    indices = _integers(starts, len(obs) - WINDOW, "batch starts")
    if indices.ndim != 2 or indices.shape[1] != 64:
        raise ValueError("batch starts must have shape [updates, 64]")
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(int(seed))
        model = _network(kind, n_symbols)
    if masked:
        # Recreate this buffer from the authenticated training stream on resume.
        allowed = torch.from_numpy(training_support(train_walk, n_symbols))
        model.register_buffer("allowed", allowed, persistent=False)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    dest = Path(checkpoint) if checkpoint is not None else None
    params = (kind, int(n_symbols), int(seed), float(lr), WIDTH, 2 if masked else 1)
    begin = 0
    if timings is not None:
        timings["checkpoint_seconds"] = 0.0
    if dest is not None and dest.exists():
        checkpoint_start = perf_counter()
        saved = torch.load(dest, map_location="cpu", weights_only=True)
        begin = saved["step"]
        if (
            saved["params"] != params
            or not 0 < begin <= len(indices)
            or saved["data"] != _signature(obs, acts, indices[:begin])
        ):
            raise ValueError(
                "checkpoint differs in learner, observations, actions or batch schedule"
            )
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["adam"])
        if timings is not None:
            timings["checkpoint_seconds"] += perf_counter() - checkpoint_start
    x, a = torch.from_numpy(obs), torch.from_numpy(acts)
    offsets = torch.arange(WINDOW)
    for t in range(begin, len(indices)):
        ix = torch.from_numpy(indices[t])[:, None] + offsets
        opt.zero_grad(set_to_none=True)
        logits, _ = model(x[ix], a[ix])
        loss = torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), x[ix + 1].flatten()
        )
        if not torch.isfinite(loss):
            raise NumericalFailure("nonfinite training loss", t + 1)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(norm):
            raise NumericalFailure("nonfinite gradient norm", t + 1)
        opt.step()
        if dest is not None and ((t + 1) % 250 == 0 or t + 1 == len(indices)):
            checkpoint_start = perf_counter()
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_suffix(dest.suffix + ".partial")
            torch.save(
                {
                    "params": params,
                    "step": t + 1,
                    "model": model.state_dict(),
                    "adam": opt.state_dict(),
                    "data": _signature(obs, acts, indices[: t + 1]),
                },
                temp,
            )
            temp.replace(dest)
            if timings is not None:
                timings["checkpoint_seconds"] += perf_counter() - checkpoint_start
    model.lr, model.seed, model.steps = float(lr), int(seed), len(indices)
    return model.eval()


def _windows(walk: Walk, symbols: int, poses: int) -> tuple[np.ndarray, ...]:
    x, a = _observations(walk, symbols)
    s = _integers(walk[2], poses, "pose labels")
    if s.shape != x.shape:
        raise ValueError("pose labels must align with observations")
    n = (len(x) - 1) // WINDOW
    ix = np.arange(n)[:, None] * WINDOW + np.arange(WINDOW + 1)
    return x[ix], a[ix[:, :-1]], s[ix[:, :-1]]


def _blocks(table: np.ndarray) -> np.ndarray:
    """Group by the observed source and destination to accelerate filtering."""
    if (
        table.ndim != 3
        or table.shape[0] != ACTIONS
        or table.shape[1] != table.shape[2]
        or not table.shape[1]
        or table.shape[1] % CLONES
    ):
        raise ValueError("table shape must be [3, symbols*32, symbols*32]")
    sums = table.sum(-1)
    if (
        not np.isfinite(sums).all()
        or table.min() < 0
        or np.any((sums != 0) & (np.abs(sums - 1) > 1e-8))
    ):
        raise ValueError("invalid clone probabilities")
    m = table.shape[1] // CLONES
    return np.ascontiguousarray(
        table.reshape(ACTIONS, m, CLONES, m, CLONES).swapaxes(2, 3)
    )


def _clone_scores(
    table: np.ndarray, blocks: np.ndarray, x: np.ndarray, a: np.ndarray, forecast: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(x)
    alpha = np.full((n, CLONES), 1 / CLONES)
    features = np.empty((n, WINDOW, CLONES))
    prob = np.empty((n, WINDOW))
    for t in range(WINDOW):
        features[:, t] = alpha
        sub = blocks[a[:, t], x[:, t], x[:, t + 1]]
        nxt = (alpha[:, None, :] @ sub)[:, 0, :]
        total = prob[:, t] = nxt.sum(1)
        # Impossible transitions incur the full floor penalty, then restart.
        valid = total > FLOOR
        np.divide(nxt, total[:, None], out=alpha, where=valid[:, None])
        alpha[~valid] = 1 / CLONES

    horizon = np.empty(0)
    if forecast:
        # Open-loop recursion on the full latent space, with no observation
        # beyond the forecast origin fed back to the predictor.
        start = WINDOW - FORECAST
        latent = np.zeros((n, table.shape[1]))
        latent.reshape(n, -1, CLONES)[np.arange(n), x[:, start]] = features[:, start]
        for t in range(start, WINDOW):
            for action in range(ACTIONS):
                mask = a[:, t] == action
                latent[mask] = latent[mask] @ table[action]
        horizon = latent.reshape(n, -1, CLONES)[np.arange(n), x[:, -1]].sum(1)
    return features, prob, horizon


def _neural_scores(
    model: Any, x: np.ndarray, a: np.ndarray, forecast: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import torch

    with torch.inference_mode():
        obs, act = torch.from_numpy(x), torch.from_numpy(a)
        logits, features = model(obs[:, :-1], act)
        probs = logits.double().softmax(-1)
        next_prob = probs.gather(-1, obs[:, 1:, None]).squeeze(-1)
        horizon = np.empty(0)
        if forecast:
            # Enumerate the two missing tokens exactly. Chunk the prefix
            # expansion to bound attention memory even at the largest alphabet.
            m = model.n_symbols
            n = len(x)
            start = WINDOW - FORECAST
            weights = probs[:, start].reshape(-1)
            contexts = obs[:, : start + 1]
            for t in range(start + 1, WINDOW):
                contexts = torch.cat(
                    (
                        contexts.repeat_interleave(m, 0),
                        torch.arange(m).repeat(len(contexts))[:, None],
                    ),
                    dim=1,
                )
                actions = act[:, : t + 1].repeat_interleave(len(contexts) // n, 0)
                p = torch.cat(
                    [
                        model(c, u)[0][:, -1].double().softmax(-1)
                        for c, u in zip(
                            contexts.split(512), actions.split(512), strict=True
                        )
                    ]
                )
                weights = (weights[:, None] * p).reshape(-1)
            marginal = weights.reshape(n, -1, m).sum(1)
            horizon = marginal[torch.arange(n), obs[:, -1]].numpy()
        return features.double().numpy(), next_prob.numpy(), horizon


def _localize(
    calibration: tuple[np.ndarray, np.ndarray, np.ndarray],
    test: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> float:
    """A symbol-conditional ridge readout with an unpenalized intercept."""
    x, s, f = calibration
    u, y, h = test
    correct = 0
    for symbol in np.unique(u):
        fit = x == symbol
        if not fit.any():
            continue
        use = u == symbol
        labels, ids = np.unique(s[fit], return_inverse=True)
        a = f[fit]
        mean = a.mean(0)
        a = a - mean
        gram = a.T @ a
        scale = max(np.trace(gram) / len(gram), 1e-12)
        gram.flat[:: len(gram) + 1] += 0.01 * scale
        target = np.eye(len(labels))[ids]
        weights = np.linalg.solve(gram, a.T @ target)
        estimate = (h[use] - mean) @ weights + target.mean(0)
        correct += int((labels[estimate.argmax(1)] == y[use]).sum())
    return correct / y.size


def evaluate(
    model: Any,
    calibration: Walk,
    test: Walk,
    n_poses: int,
    *,
    events: dict | None = None,
) -> dict[str, float]:
    """Score neural models or clone tables on identical observation windows."""
    is_graph = isinstance(model, np.ndarray)
    if is_graph:
        blocks = _blocks(model)
        m = blocks.shape[1]
    else:
        m = model.n_symbols
        model.eval()
    features = []
    for walk, forecast in ((calibration, False), (test, True)):
        x, a, states = _windows(walk, m, n_poses)
        if is_graph:
            f, p, future = _clone_scores(model, blocks, x, a, forecast)
        else:
            f, p, future = _neural_scores(model, x, a, forecast)
        features.append((x[:, BURN_IN:-1], states[:, BURN_IN:], f[:, BURN_IN:]))
    if not np.isfinite(p).all() or not np.isfinite(future).all():
        raise FloatingPointError("nonfinite evaluation")
    if events is not None:
        events.update(
            next_floor_count=int((p <= FLOOR).sum()),
            multistep_floor_count=int((future <= FLOOR).sum()),
        )
    return {
        "next_bits": float(-np.log2(p.clip(FLOOR, 1)).mean()),
        "multistep_bits": float(-np.log2(future.clip(FLOOR, 1)).mean()),
        "localization": _localize(features[0], features[1]),
    }


def window_metadata(data: dict, n_poses: int) -> dict[str, Any]:
    """Counts refer to complete windows and the positions retained after burn-in."""

    def used(key):
        poses = _integers(data[key][2], n_poses, "pose labels")
        length = ((len(poses) - 1) // WINDOW) * WINDOW
        return poses[:length].reshape(-1, WINDOW)[:, BURN_IN:].ravel()

    calibration, probe = used("cal"), used("probe")
    windows = (len(data["probe"][0]) - 1) // WINDOW
    return dict(
        score_schema="mirage.rc4.v1",
        scoring_split="probe",
        next_denominator=windows * WINDOW,
        multistep_denominator=windows,
        localization_denominator=len(probe),
        localization_ceiling=float(np.isin(probe, calibration).mean()),
        localization_missing_labels=n_poses - len(np.unique(calibration)),
    )


def _uniform_scores(seen: np.ndarray, probe: Walk, n_poses: int) -> dict[str, Any]:
    """Uniform over observed outcomes. Forecast sums over unobserved intermediate tokens."""
    m = seen.shape[-1]
    p = seen / seen.sum(axis=-1, keepdims=True)
    x, a, _ = _windows(probe, m, n_poses)
    one = p[a, x[:, :-1], x[:, 1:]]
    latent = np.eye(m)[x[:, WINDOW - FORECAST]]
    index = np.arange(len(a))
    for step in range(WINDOW - FORECAST, WINDOW):
        latent = (latent[:, None, :] @ p[a[:, step]])[:, 0, :]
    future = latent[index, x[:, -1]]
    return dict(
        supported_destinations=int(seen.sum()),
        support_rows=int(m * ACTIONS),
        support_sha256=_signature(seen),
        support_only_next_bits=float(-np.log2(one.clip(FLOOR, 1)).mean()),
        support_only_multistep_bits=float(-np.log2(future.clip(FLOOR, 1)).mean()),
        support_only_next_floor_count=int((one <= FLOOR).sum()),
        support_only_multistep_floor_count=int((future <= FLOOR).sum()),
    )


def neural_supplement(
    kind: str,
    data: dict,
    n_symbols: int,
    n_poses: int,
    seed: int,
    checkpoint: Path | None,
) -> dict[str, Any]:
    """Pair the full-alphabet arm with a fresh, same-seed masked arm and a null predictor."""
    seen = training_support(data["train"], n_symbols)
    result = window_metadata(data, n_poses)
    result.update(_uniform_scores(seen, data["probe"], n_poses))
    times: dict[str, float] = {}
    start = perf_counter()
    end_fit = None
    steps = len(data["starts"])
    try:
        fitted = train(
            kind,
            data["train"],
            data["starts"],
            n_symbols,
            seed,
            checkpoint=checkpoint,
            masked=True,
            timings=times,
        )
        end_fit = perf_counter()
        counts: dict = {}
        ratings = evaluate(fitted, data["cal"], data["probe"], n_poses, events=counts)
        result.update({"masked_" + k: v for k, v in (ratings | counts).items()})
        result.update(masked_status="complete", masked_updates=steps)
    except FloatingPointError as failure:
        result.update(
            masked_status="numerical_failure",
            masked_reason=str(failure),
            masked_updates=steps
            if end_fit is not None
            else max(0, getattr(failure, "update", 1) - 1),
        )
    finish = perf_counter()
    stop = end_fit if end_fit is not None else finish
    result.update(
        masked_train_seconds=stop - start - times.get("checkpoint_seconds", 0.0),
        masked_evaluation_seconds=finish - stop,
        masked_checkpoint_seconds=times.get("checkpoint_seconds", 0.0),
    )
    return result
