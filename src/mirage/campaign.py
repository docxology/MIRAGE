"""Fixed, resumable campaign with per-cell verification and no remote services."""

from __future__ import annotations

import argparse
import fcntl
import importlib.metadata as md
import json
import multiprocessing as mp
import os
import platform
import shutil
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import time

from .dataset import digest
from .engine import atomic, build, case_lock, cell, compiler, fingerprint
from .environments import Encoder, describe, fit_encoder, generate
from .protocol import required_logs, roster, slots


def suite(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    worlds = generate()
    source = root / "encoder.npz"
    if not source.exists():
        fitted = fit_encoder(worlds)
        fitted.save(source)
    encoder = Encoder.load(source)
    if set(encoder.training_worlds) != {
        w.name for w in worlds if w.split == "development"
    }:
        raise ValueError("encoder training set mismatch")
    tracks = {"symbolic": worlds, "visual": [encoder.encode(w) for w in worlds]}
    rows = [describe(w) for group in tracks.values() for w in group]
    out = root / "worlds.json"
    if out.exists() and json.loads(out.read_text()) != rows:
        raise ValueError("world drift")
    if not out.exists():
        atomic(out, rows)
    return tracks


def freeze(root: Path, steps: int):
    tracks = suite(root)
    design = {
        "engine": fingerprint(),
        "steps": steps,
        "version": 2,
        "portable_inputs": True,
        "compiler": compiler(),
        "actions": 3,
        "clones": 32,
        "seeds": list(range(5)),
        "batch": 64,
        "horizon": 32,
        "splits": dict(Counter(w.split for w in tracks["symbolic"])),
        "primary": "paired fresh_mass at step 2000, post minus logit, heldout, by track",
        "controls": [
            "post_match",
            "post_shuffle",
            "post_shuffle_match",
            "post_unit",
            "sqrt_signal_logit",
            "root",
        ],
        "common_checkpoints": [0, 10, 50, 200, 500, 1000, 1500]
        if steps == 2000
        else [],
        "selection": "Prespecified fixed rates, no test tuning. Development used for numerical validation.",
        "worlds": digest(root / "worlds.json"),
        "encoder": digest(root / "encoder.npz"),
        "slots": [list(x) for x in slots(steps)],
        "expected_slots": 650 * len(slots(steps)),
        "full_budget": steps == 2000,
        "python": platform.python_version(),
        "cpu": platform.machine(),
        "versions": {
            k: md.version(k) for k in ("numpy", "scipy", "torch", "jax", "jaxlib")
        },
    }
    file = root / "protocol.json"
    if file.exists():
        if design != json.loads(file.read_text()):
            raise ValueError("run configuration changed, use another directory")
        if (
            not (root / "protocol.sha256").is_file()
            or digest(file) != (root / "protocol.sha256").read_text().strip()
        ):
            raise ValueError("unsealed protocol")
    else:
        if (root / "cells").exists():
            raise ValueError("orphaned results")
        atomic(file, design)
        (root / "protocol.sha256").write_text(digest(file) + "\n")
    return tracks


def check_cell(
    folder: Path,
    steps: int = 2000,
    strict: bool = True,
    *,
    candidate: dict | None = None,
) -> list[dict]:
    from .validation import validate_cell

    receipt = folder / "complete.json"
    paths = sorted(folder.glob("*-*.json"))
    if strict:
        d = json.loads(receipt.read_text()) if candidate is None else candidate
        files = {f.name for f in paths}
        expected = {j.mode + "-" + j.code + ".json" for j in roster(steps)}
        if (
            files != expected
            or set(d["results"]) != expected
            or set(d["logs"]) != {f.name for f in folder.glob("*.csv.gz")}
        ):
            raise ValueError("receipt inventory")
        for job in roster(steps):
            outputs = json.loads(
                (folder / (job.mode + "-" + job.code + ".json")).read_text()
            )
            if all(r["status"] == "complete" for r in outputs) and not required_logs(
                job
            ) <= set(d["logs"]):
                raise ValueError("missing diagnostic log")
        for file, sha in (d["results"] | d["logs"]).items():
            if digest(folder / file) != sha:
                raise ValueError("result digest")
    rows = [r for f in paths for r in json.loads(f.read_text())]
    keys = [(r["study"], r["arm"]) for r in rows]
    if len(set(keys)) != len(keys) or (strict and set(keys) != set(slots(steps))):
        raise ValueError("duplicate or missing result")
    for r in rows:
        if (r["track"], r["world"], str(r["seed"])) != folder.parts[-3:] or r[
            "status"
        ] not in ("complete", "numerical_failure"):
            raise ValueError("result identity")
        if (
            r["status"] == "complete"
            and r["study"] != "local"
            and r["updates"] != steps
        ):
            raise ValueError("truncated fit")
    if len({(r["input_sha256"], r["probe_sha256"]) for r in rows}) > 1:
        raise ValueError("input mismatch")
    validate_cell(folder, rows, steps, strict, d if strict else None)
    return rows


def read(root: Path, strict: bool = False) -> list[dict]:
    protocol = json.loads((root / "protocol.json").read_text())
    if digest(root / "protocol.json") != (root / "protocol.sha256").read_text().strip():
        raise ValueError("protocol drift")
    worlds = json.loads((root / "worlds.json").read_text())
    if (
        digest(root / "worlds.json") != protocol["worlds"]
        or digest(root / "encoder.npz") != protocol["encoder"]
    ):
        raise ValueError("world manifest")
    folders = {
        root / "cells" / w["track"] / w["name"] / str(s)
        for w in worlds
        for s in range(5)
    }
    present = {p for p in (root / "cells").glob("*/*/*") if p.is_dir()}
    if not present <= folders:
        raise ValueError("unknown cell")
    if strict and protocol["engine"] != fingerprint():
        raise ValueError("full qualification requires the current engine")
    if strict and (
        len(folders) != 650 or folders != present or not protocol["full_budget"]
    ):
        raise ValueError("not a complete full-budget campaign")
    return [
        r
        for folder in sorted(present)
        for r in check_cell(
            folder, protocol["steps"], strict or (folder / "complete.json").exists()
        )
    ]


def _worker(args):
    world, track, idx, seed, root, steps, only = args
    if shutil.disk_usage(root).free < 1_500_000_000:
        raise OSError("insufficient scratch space")
    return cell(world, track, idx, seed, root, steps, only)


def _guarded_worker(args, work):
    """Take the worker lease after spawning, even for custom worker functions."""
    w, track, idx, seed, root, steps, only = args
    folder = root / "cells" / track / w.name / str(seed)
    with case_lock(folder):
        if (folder / "complete.json").exists():
            check_cell(folder, steps)
            return "cached"
        return work(args)


def nonnegative_limit(value: str) -> int:
    limit = int(value)
    if limit < 0:
        raise argparse.ArgumentTypeError("limit must be nonnegative (0 is unlimited)")
    return limit


def _selection(
    root,
    tracks,
    steps,
    only,
    world_filter,
    track_filter,
    seed_filter,
    split_filter,
    limit,
):
    queue = []
    for split in ("development", "historical", "heldout"):
        for seed in range(5):
            for i in range(65):
                for key, ws in tracks.items():
                    w = ws[i]
                    if (
                        w.split != split
                        or (split_filter and split_filter != split)
                        or (world_filter and world_filter != w.name)
                        or (track_filter and track_filter != key)
                        or seed_filter not in (-1, seed)
                    ):
                        continue
                    queue.append((w, key, i, seed, root, steps, only))
    if not queue:
        raise ValueError("empty selection")
    todo = []
    for a in queue:
        folder = root / "cells" / a[1] / a[0].name / str(a[3])
        if (folder / "complete.json").exists():
            # Receipts are atomically published. Never accept existence alone.
            check_cell(folder, steps)
        else:
            todo.append(a)
    planned = todo[:limit] if limit else todo
    info = dict(
        selected=len(queue),
        cached=len(queue) - len(todo),
        uncapped_pending=len(todo),
        pending=len(planned),
        limit=limit,
        unlimited=limit == 0,
    )
    return planned, info


def run(
    root: Path,
    workers: int = 4,
    steps: int = 2000,
    world_filter: str = "",
    track_filter: str = "",
    seed_filter: int = -1,
    only: tuple[str, ...] = (),
    limit: int = 0,
    split_filter: str = "",
    dry_run: bool = False,
) -> dict:
    if type(limit) is not int or limit < 0:
        raise ValueError("limit must be a nonnegative integer (0 is unlimited)")
    if (
        not 1 <= workers <= 4
        or not 1 <= steps <= 2000
        or seed_filter not in range(-1, 5)
    ):
        raise ValueError("worker, step or seed range")
    if set(only) - {j.code for j in roster(steps)}:
        raise ValueError("unknown condition")
    root = root.resolve()
    scope = (steps, only, world_filter, track_filter, seed_filter, split_filter, limit)
    if dry_run:
        # Both tracks have the same world identities and splits. A preview must
        # neither train the encoder nor create a destination or acquire locks.
        worlds = generate()
        planned, info = _selection(root, {"symbolic": worlds, "visual": worlds}, *scope)
        return dict(
            info,
            dry_run=True,
            workers=workers,
            steps=steps,
            paused=(root / "PAUSE").exists(),
            schedule=[dict(world=a[0].name, track=a[1], seed=a[3]) for a in planned],
        )
    for name in [
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ]:
        os.environ[name] = "1"
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tracks = freeze(root, steps)
        from .progress import repair_tail

        recovered = repair_tail(root)
        todo, info = _selection(root, tracks, *scope)
        for m in sorted(
            {int(a[0].obs.max()) + 1 for a in todo if not (root / "PAUSE").exists()}
        ):
            build(root / "bin", m, steps)

        def log(event, **details):
            with (root / "progress.jsonl").open("a") as f:
                print(json.dumps(dict(event=event, time=time(), **details)), file=f)
                f.flush()
                os.fsync(f.fileno())
            print(event, details, flush=True)

        log(
            "begin",
            **info,
            recovered_journal_tail=recovered,
            pid=os.getpid(),
            workers=workers,
        )
        if not todo:
            return dict(
                info,
                dry_run=False,
                workers=workers,
                steps=steps,
                paused=(root / "PAUSE").exists(),
            )
        errors = []
        retries = set()
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context("spawn")
        ) as pool:
            # Keep the queue bounded, stop cleanly after the active cells when requested.
            waiting = {}
            iterator = iter(todo)

            def submit():
                if (root / "PAUSE").exists():
                    return
                a = next(iterator, None)
                if a:
                    waiting[pool.submit(_guarded_worker, a, _worker)] = (
                        a[0].name,
                        a[1],
                        a[3],
                        a,
                    )

            for _ in range(workers):
                submit()
            while waiting:
                f = next(as_completed(waiting))
                name, key, seed, item = waiting.pop(f)
                try:
                    log("cell", path=f.result())
                except (
                    OSError,
                    ArithmeticError,
                    RuntimeError,
                    ValueError,
                    subprocess.SubprocessError,
                ) as exc:
                    msg = str(exc)[:350]
                    log("error", world=name, track=key, seed=seed, reason=msg)
                    identity = (name, key, seed)
                    if identity not in retries and not (root / "PAUSE").exists():
                        retries.add(identity)
                        waiting[pool.submit(_guarded_worker, item, _worker)] = (
                            name,
                            key,
                            seed,
                            item,
                        )
                        continue
                    errors.append(msg)
                if len(errors) < 4:
                    submit()
        if errors:
            raise RuntimeError(f"{len(errors)} execution errors: {errors[0]}")
        log("paused" if (root / "PAUSE").exists() else "selection_finished")
        return dict(
            info,
            dry_run=False,
            workers=workers,
            steps=steps,
            paused=(root / "PAUSE").exists(),
        )
