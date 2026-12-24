"""Bind the observation stream and checkpoint ancestry to each completed case."""

from __future__ import annotations

from functools import cache, lru_cache
import gzip
import platform
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .dataset import digest, prepare
from .environments import Encoder, generate

LOCAL = ("probes-probes", "probes-prospective", "extra-extra", "exchange-exchange")
TEACHERS = {"L": "logit", "R": "root_matched"}


def _hash(data: dict) -> str:
    return hashlib.sha256(
        json.dumps(
            data, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


@cache
def _worlds():
    return {world.name: (i, world) for i, world in enumerate(generate())}


def _loss(matrix, observations, actions):
    """Independent probe likelihood with the native 32-step filter resets."""
    m = matrix.shape[-1] // 32
    blocks = matrix.reshape(3, m, 32, m, 32).swapaxes(2, 3)
    alpha = np.full((256, 32), 1 / 32)
    total = 0.0
    for step in range(32):
        t = np.arange(step, 8192, 32)
        z = blocks[actions[t], observations[t], observations[t + 1]]
        alpha = (alpha[:, None, :] @ z)[:, 0, :]
        mass = alpha.sum(axis=1)
        if not np.all(np.isfinite(mass) & (mass > 1e-300)):
            raise ValueError("invalid checkpoint probe")
        total -= float(np.log2(mass).sum())
        alpha /= mass[:, None]
    return total / 8192


def preserve_initial(folder: Path, matrix: np.ndarray):
    """Retain the bytes that entered training, including backend-specific roundoff."""
    path = folder / "initial.f64.gz"
    raw = matrix.astype("<f8", copy=False).tobytes()
    if path.exists():
        with gzip.open(path, "rb") as stream:
            if stream.read(len(raw) + 1) != raw:
                raise ValueError("initialization changed during resume")
        return
    pending = path.with_suffix(".part")
    pending.write_bytes(gzip.compress(raw, compresslevel=1, mtime=0))
    pending.replace(path)


@lru_cache(maxsize=1024)
def _regenerate(
    encoder: Path,
    sha: str,
    world: str,
    track: str,
    seed: int,
    steps: int,
    witness: Path | None,
    proof: str,
    cpu: str,
):
    # Cache generated facts only, keyed by the actual encoder bytes. Never cache a receipt.
    idx, w = _worlds()[world]
    if track == "visual":
        w = Encoder.load(encoder).encode(w)
    with TemporaryDirectory() as tmp:
        temp = Path(tmp)
        data = prepare(w, track, idx, seed, temp, steps)
        if witness is not None:
            expected_matrix = data["initial"]
            with gzip.open(witness, "rb") as stream:
                raw = stream.read(expected_matrix.nbytes + 1)
            if len(raw) != expected_matrix.nbytes or digest(witness) != proof:
                raise ValueError("invalid initial matrix length or digest")
            matrix = np.frombuffer(raw, dtype="<f8").reshape(expected_matrix.shape)
            if cpu == platform.machine():
                valid = raw == expected_matrix.astype("<f8", copy=False).tobytes()
            else:
                valid = (
                    np.array_equal(matrix > 0, expected_matrix > 0)
                    and np.all(matrix >= 0)
                    and np.allclose(matrix, expected_matrix, rtol=0, atol=1e-13)
                )
            if not valid:
                raise ValueError("initial matrix differs from generator")
            with (temp / f"in{seed}.dat").open("r+b") as stream:
                stream.write(raw)
            data["initial"] = matrix
        inputs = {k: digest(temp / f"{k}{seed}.dat") for k in ("in", "test", "pose")}
    return (
        dict(
            world=world,
            track=track,
            seed=seed,
            alignment_id=5 * idx + seed,
            poses=len(w.obs),
            family=w.family,
            split=w.split,
            symbols=int(w.obs.max() + 1),
            input_sha256=inputs["in"],
            probe_sha256=inputs["test"],
        ),
        inputs["pose"],
        _loss(data["initial"], *data["probe"][:2]),
    )


def expected(root: Path, folder: Path, design: dict):
    track, world, s = folder.parts[-3:]
    if (
        track not in ("symbolic", "visual")
        or world not in _worlds()
        or s not in {"0", "1", "2", "3", "4"}
    ):
        raise ValueError("unknown case identity")
    encoder = root / "encoder.npz"
    sha = digest(encoder)
    if sha != design["encoder"] or digest(root / "worlds.json") != design["worlds"]:
        raise ValueError("case generation files do not match protocol")
    witness = folder / "initial.f64.gz" if design.get("portable_inputs") else None
    if witness is not None and not witness.is_file():
        raise ValueError("missing initial matrix")
    return _regenerate(
        encoder,
        sha,
        world,
        track,
        int(s),
        design["steps"],
        witness,
        digest(witness) if witness else "",
        design.get("cpu", ""),
    )


def _identity(root: Path, design: dict, meta: dict, pose: str):
    return dict(
        protocol_sha256=digest(root / "protocol.json"),
        engine=design["engine"],
        compiler=design["compiler"],
        pose_sha256=pose,
        case=meta,
    )


def _logs(folder: Path):
    logs = {
        k: digest(folder / (k + ".csv.gz"))
        for k in LOCAL
        if (folder / (k + ".csv.gz")).is_file()
    }
    witness = folder / "initial.f64.gz"
    if witness.exists():
        logs["initial"] = digest(witness)
    return logs


def _checkpoints(folder: Path, design: dict, meta: dict):
    """Read the parent files before scratch retirement and independently score their p."""
    checkpoints: dict[str, dict] = {}
    if not design["common_checkpoints"]:
        return checkpoints
    work = folder / "scratch"
    s = meta["seed"]
    k = 32 * meta["symbols"]
    initial = np.fromfile(work / f"in{s}.dat", dtype="<f8", count=3 * k * k).reshape(
        3, k, k
    )
    support = initial > 0
    length = int(support.sum())
    obs, acts = np.fromfile(work / f"test{s}.dat", dtype="<i4").reshape(2, 8193)
    for letter, arm in TEACHERS.items():
        for t in design["common_checkpoints"]:
            path = work / str(s) / arm / f"state{t}.bin"
            # A numerical failure can interrupt a parent before a scheduled checkpoint.
            if not path.exists():
                continue
            if path.stat().st_size != 8 * (7 * length + 1):
                raise ValueError("truncated parent checkpoint")
            p = np.zeros_like(initial)
            p[support] = np.fromfile(path, dtype="<f8", count=length)
            if not (
                np.isfinite(p).all()
                and p.min() >= 0
                and np.max(abs(p.sum(2) - 1)) < 1e-9
            ):
                raise ValueError("invalid parent transition")
            checkpoints[f"{letter}-{t}"] = dict(
                sha256=digest(path), before=_loss(p, obs, acts)
            )
    return checkpoints


def seal(root: Path, folder: Path, meta: dict) -> dict:
    """Construct the v2 receipt binding before any working files are removed."""
    design = json.loads((root / "protocol.json").read_text())
    fields, pose, _ = expected(root, folder, design)
    if any(meta.get(k) != v for k, v in fields.items()):
        raise ValueError("incorrect generator inputs at seal")
    details = dict(
        **_identity(root, design, fields, pose),
        parents=_checkpoints(folder, design, fields),
        diagnostics=_logs(folder),
    )
    return dict(lineage=details, lineage_sha256=_hash(details))


def verify(
    root: Path, folder: Path, design: dict, rows: list[dict], receipt: dict | None
):
    fields, pose, initial = expected(root, folder, design)
    for row in rows:
        if any(
            type(row.get(k)) is not type(v) or row[k] != v for k, v in fields.items()
        ):
            raise ValueError("regenerated input or case metadata mismatch")
    baselines = {(letter, 0): initial for letter in TEACHERS}
    if receipt is None or design["version"] == 1:
        return baselines
    data = receipt.get("lineage")
    if (
        not isinstance(data, dict)
        or receipt.get("lineage_sha256") != _hash(data)
        or any(
            data.get(k) != v for k, v in _identity(root, design, fields, pose).items()
        )
        or data.get("diagnostics") != _logs(folder)
    ):
        raise ValueError("case lineage, compiler or diagnostic digest mismatch")
    parents = data.get("parents")
    if not isinstance(parents, dict):
        raise ValueError("missing parent ledger")
    completed = {
        r["arm"] for r in rows if r["status"] == "complete" and r["study"] == "local"
    }
    teachers = {
        r["arm"]
        for r in rows
        if r["status"] == "complete" and r["study"] == "mechanism"
    }
    allowed = set()
    for letter, name in TEACHERS.items():
        for t in design["common_checkpoints"]:
            key = f"{letter}-{t}"
            allowed.add(key)
            if key not in parents:
                if name in teachers or "probes" in completed or (t and completed):
                    raise ValueError("missing parent checkpoint")
                continue
            obj = parents[key]
            value = obj.get("before")
            sha = obj.get("sha256")
            if (
                not isinstance(sha, str)
                or len(sha) != 64
                or set(sha) - set("0123456789abcdef")
                or type(value) not in (float, int)
                or not math.isfinite(value)
                or value < -1e-12
            ):
                raise ValueError("invalid parent checkpoint")
            if not t and abs(value - initial) > 1e-10:
                raise ValueError(
                    "teacher initial likelihood differs from regenerated data"
                )
            baselines[letter, t] = value
    if set(parents) - allowed:
        raise ValueError("unexpected parent checkpoint")
    return baselines
