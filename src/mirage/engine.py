"""Compile the CPU kernels, bind input digests and run resumable condition groups."""

import csv
import fcntl
import re
from contextlib import contextmanager
from contextvars import ContextVar
import gzip
import hashlib
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from . import models
from .dataset import digest, prepare
from .environments import World
from .protocol import LINKS, Job, required_logs, selected
from .scoring import Filter, score

HERE = Path(__file__).parent
NUMERICAL = {
    "zero or nonfinite prediction",
    "normalization",
    "row normalization",
    "invalid probability",
    "shortened logit hit zero",
    "nonfinite in commit",
    "holdout probability",
    "forward scaling",
    "backward scaling",
    "insufficient room",
    "zero capacity",
    "no active rows",
    "budget",
}


# Numerical results are retained even for the deliberately excessive reverse match.
def atomic(file: Path, data: Any) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(file.suffix + ".part")
    tmp.write_text(
        json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    )
    tmp.replace(file)


def fingerprint() -> str:
    h = hashlib.sha256()
    for path in sorted(
        [
            HERE / (x + ".py")
            for x in (
                "campaign",
                "lineage",
                "validation",
                "diagnostics",
                "dataset",
                "environments",
                "models",
                "protocol",
                "engine",
                "scoring",
            )
        ]
        + list((HERE / "native").glob("*"))
    ):
        if path.is_file():
            h.update(path.name.encode())
            h.update(path.read_bytes())
    return h.hexdigest()


def compiler() -> str:
    return (
        subprocess.check_output([os.environ.get("CXX", "clang++"), "--version"])
        .splitlines()[0]
        .decode()
    )


# A controller lease dies with the controller. Acquire an independent, process-
# local lease after dispatch. Keep the descriptor open across native execs so
# even the death of the Python worker cannot race its surviving C++ writer.
_lease: ContextVar[tuple[Path, int] | None] = ContextVar("case_lease", default=None)


@contextmanager
def case_lock(folder: Path):
    folder = folder.resolve()
    held = _lease.get()
    if held is not None:
        if held[0] != folder:
            raise RuntimeError("nested lease for a different case")
        yield
        return
    locks = folder.parents[3] / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    path = locks / ("-".join(folder.parts[-3:]) + ".lock")
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        token = _lease.set((folder, f.fileno()))
        try:
            yield
        finally:
            _lease.reset(token)
            # Close instead of explicit LOCK_UN, as an inherited writer may live.


def build(cache: Path, m: int, steps: int) -> tuple[Path, Path]:
    if m not in range(1, 101) or not 1 <= steps <= 2000:
        raise ValueError("unsupported engine dimensions")
    cc = os.environ.get("CXX", "clang++")
    cache.mkdir(parents=True, exist_ok=True)
    tool = compiler().encode()
    key = hashlib.sha256(
        tool + platform.machine().encode() + fingerprint().encode()
    ).hexdigest()[:16]
    exe = cache / f"engine-{m}-{steps}-{key}"
    so = cache / f"filter-{key}.so"
    for path, src, flags in [
        (
            exe,
            "engine.cpp",
            [
                f"-DMIRAGE_SYMBOLS={m}",
                f"-DMIRAGE_STEPS={steps}",
                "-ffp-contract=fast",
                "-fno-math-errno",
                "-mcpu=native"
                if platform.machine() in ("aarch64", "arm64")
                else "-march=native",
            ],
        ),
        (so, "scoring.cpp", ["-shared", "-fPIC", "-ffp-contract=off"]),
    ]:
        if not path.exists():
            temp = path.with_suffix("." + str(os.getpid()) + ".tmp")
            subprocess.run(
                [cc, "-O3", "-std=c++17", *flags, HERE / "native" / src, "-o", temp],
                check=True,
            )
            temp.replace(path)
    return exe.resolve(), so.resolve()


def summarize(path: Path, arm: str, steps: int) -> dict:
    log = path / "steps.csv"
    if not log.exists():
        log = path / (
            "policy.csv" if (path / "policy.csv").exists() else "measures.csv"
        )
    if arm == "donor":
        log = path / "fixed_logit/steps.csv"
    if not log.is_file():
        return {}
    records = np.genfromtxt(log, delimiter=",", names=True, encoding="utf8", ndmin=1)
    if not len(records):
        return {"updates": 0}
    cols = records.dtype.names or ()
    reported = "reached" if "reached" in cols else ("got" if "got" in cols else "tv")
    target = "budget" if "budget" in cols else "target"
    loss = "loss_pre" if "loss_pre" in cols else "loss"
    if arm == "logit" and len(records) == steps:
        records["hellinger"].astype("<f8").tofile(path / "hellinger.bin")
    movement = records[reported]
    if loss not in cols:
        trace = []
    else:
        trace = [
            [int(i) + 1, float(records[loss][i]), float(movement[i])]
            for i in np.unique(np.linspace(0, len(records) - 1, 25, dtype=int))
        ]
    discrepancy = abs(movement - records[target])
    if arm.startswith("hell_"):
        discrepancy = abs(records["hellinger"] - records[target])
    return {
        "updates": len(records),
        "mean_tv": float(movement.mean()),
        "mean_movement_error": float(discrepancy.mean()),
        "crossings": int(records["accepted_cross"].sum())
        if "accepted_cross" in cols
        else None,
        "trace": trace,
    }


def archive_logs(source: Path, target: Path, stem: str, local: bool) -> None:
    logs = [source / (stem + ".csv")] if local else list(source.glob("*.csv"))
    if stem == "probes":
        logs.append(source / "prospective.csv")
    if stem == "donor":
        logs.append(source / "fixed_logit" / "steps.csv")
    for log in logs:
        if not log.is_file():
            continue
        dest = target / (stem + "-" + log.name + ".gz")
        raw = log.read_bytes()
        if not local and log.name in (
            "steps.csv",
            "policy.csv",
            "measures.csv",
            "changes.csv",
        ):
            # Store a compact trace on small cloud disks. Keep all failures and
            # initial/terminal steps, plus an evenly spaced sample of successes.
            lines = raw.splitlines(keepends=True)
            if len(lines) == 2001:
                raw = b"".join(
                    lines[i]
                    for i in sorted(
                        {0, 1, 10, 50, 200, 500, 1000, 1500, *range(20, 2001, 20)}
                    )
                )
        dest.write_bytes(gzip.compress(raw, compresslevel=4, mtime=0))


def execute(
    job: Job,
    exe: Path,
    lib: Filter,
    world: World,
    folder: Path,
    scratch: Path,
    seed: int,
    data: dict,
    meta: dict,
    steps: int,
) -> list[dict]:
    start = perf_counter()
    run = scratch / str(seed)
    m = int(world.obs.max() + 1)
    reason = ""
    results = []
    if job.mode == "neural":
        timings: dict[str, float] = {}
        row: dict[str, Any] = dict(
            meta,
            study=job.study,
            arm=job.code,
            timing_scope="single",
            timing_group=job.mode + "/" + job.code,
        )
        checkpoint = run / (job.code + ".pt")
        row["resumed_checkpoint"] = checkpoint.exists()
        phase = "train"
        try:
            network = models.train(
                job.code,
                data["train"],
                data["starts"],
                m,
                seed,
                checkpoint=checkpoint,
                timings=timings,
            )
            eval_start = perf_counter()
            phase = "evaluate"
            row["updates"] = steps
            metrics = models.evaluate(
                network, data["cal"], data["probe"], len(world.obs)
            )
            if any(
                isinstance(x, float) and not np.isfinite(x) for x in metrics.values()
            ):
                raise FloatingPointError("nonfinite evaluation")
            row.update(metrics)
            row["parameters"] = sum(p.numel() for p in network.parameters())
            row["status"] = "complete"
        except FloatingPointError as exc:
            row.update(
                status="numerical_failure",
                phase=phase,
                reason=str(exc) or "nonfinite neural " + phase,
            )
            if phase == "train":
                update = getattr(exc, "update", None)
                match = re.search(r"at update (\d+)", str(exc))
                if update is None and match:
                    update = int(match[1])
                if update is not None:
                    row.update(failed_update=update, updates=update - 1)
        end = perf_counter()
        eval_time = end - eval_start if phase == "evaluate" else None
        checkpoint_time = timings.get("checkpoint_seconds", 0.0)
        row.update(
            group_seconds=end - start,
            seconds=end - start,
            checkpoint_seconds=checkpoint_time,
            train_seconds=max(0.0, end - start - (eval_time or 0.0) - checkpoint_time),
            evaluation_seconds=eval_time,
        )
        if row["status"] == "complete":
            row.update(
                models.neural_supplement(
                    job.code,
                    data,
                    m,
                    len(world.obs),
                    seed,
                    run / (job.code + "-masked.pt"),
                )
            )
        return [row]
    lease = _lease.get()
    p = subprocess.run(
        [
            exe,
            scratch,
            scratch,
            str(seed),
            job.code,
            job.mode,
            str(meta["alignment_id"]),
        ],
        timeout=1800,
        pass_fds=(lease[1],) if lease is not None else (),
        check=False,
        capture_output=True,
        text=True,
    )
    if p.returncode:
        reason = p.stderr.strip()
        if p.returncode != 1 or reason not in NUMERICAL:
            raise RuntimeError(f"{job.code}: exit {p.returncode}: {reason[:250]}")
    elapsed = perf_counter() - start
    process_error = reason
    for arm in job.arms:
        reason = process_error
        row = dict(
            meta,
            study=job.study,
            arm=arm,
            train_seconds=elapsed,
            evaluation_seconds=None,
            checkpoint_seconds=None,
            timing_scope="single" if len(job.arms) == 1 else "group",
            timing_group=job.mode + "/" + job.code,
        )

        path = run if job.study == "local" else run / arm
        archive_logs(path, folder, arm, job.study == "local")
        if job.study == "local":
            if not reason:
                for probe_file, expected in {
                    "probes": [("probes", 280), ("prospective", 35)],
                    "extra": [("extra", 192)],
                    "exchange": [("exchange", 24)],
                }[arm]:
                    with (run / (probe_file + ".csv")).open() as f:
                        count = sum(1 for _ in csv.DictReader(f))
                    if count != expected:
                        raise RuntimeError("incomplete branch probes")
                    row[probe_file + "_rows"] = count
        else:
            stats = summarize(path, arm, steps)
            trace = stats.pop("trace", [])
            row.update(stats)
            if not reason:
                file = path / "T2000.bin"
                if row.get("updates") != steps:
                    raise RuntimeError("incomplete step log")
                table = np.fromfile(file, dtype="<f8").reshape(3, 32 * m, 32 * m)
                row["sha256"] = digest(file)
                example = seed == 0 and arm in (
                    "logit",
                    "root",
                    "post",
                    "RRR",
                    "DDD",
                    "coherent",
                )
                evaluation = perf_counter()
                try:
                    row.update(score(table, world, data, lib, example))
                except FloatingPointError as error:
                    reason = str(error) or "nonfinite evaluation"
                row["evaluation_seconds"] = perf_counter() - evaluation
                if example and "diagnostic" in row:
                    row["diagnostic"]["trace"] = trace
                if arm in ("donor", "post_unit", "self") and not reason:
                    ref = "RRR" if arm == "self" else "logit"
                    if digest(run / ref / "T2000.bin") != row["sha256"]:
                        raise RuntimeError("exact control diverged: " + arm)
        row["status"] = "numerical_failure" if reason else "complete"
        if reason:
            row["reason"] = reason
            row["phase"] = "train" if process_error else "evaluate"
        results.extend(_with_references(row))
    # Never split a coupled computation into invented per-arm training times.
    duration = perf_counter() - start
    for row in results:
        row["group_seconds"] = duration
        if "reused_from" not in row:
            row["seconds"] = duration
    return results


def _with_references(row: dict) -> list[dict]:
    return [row] + [
        dict(
            row,
            study="branches",
            arm=alias,
            reused_from=row["study"] + "/" + source,
            seconds=None,
            timing_scope="reuse",
        )
        for alias, source in LINKS.items()
        if source == row["arm"]
    ]


def prerequisites(job: Job) -> tuple[str, ...]:
    """Actual data dependencies, narrower than the selected comparison roster."""
    code = job.code
    if job.study == "local":
        return ("root_matched", "logit")
    if job.mode == "replay":
        if code == "donor":
            return ("logit",)  # The exact endpoint control in execute.
        if code in ("self", "Rswap", "Rlate", "Rearly", "Rblock"):
            return ("donor", "RRR")
        return ("donor",)
    if code in ("guard_matched", "logit_matched"):
        return ("root",)
    # fit.h loads logit budgets even for the rotated and pooled variants.
    if (
        job.mode == "policy"
        or code in ("post_match", "post_shuffle_match", "root_matched", "post_unit")
        or code.startswith(("eps", "hell_", "half_", "twice_", "rotate_", "pool_"))
        or code.endswith("_slow")
        or "_signal_" in code
    ):
        return ("logit",)
    return ()


def _unavailable(job: Job, meta: dict, parent: dict) -> list[dict]:
    """A failed prerequisite invalidates an attempted match, never a raw score."""
    key = parent["study"] + "/" + parent["arm"]
    rows = []
    for arm in job.arms:
        row = dict(
            meta,
            study=job.study,
            arm=arm,
            status="numerical_failure",
            phase="train",
            failure_kind="unavailable_parent",
            attempted=False,
            blocked_by=key,
            parent_reason=parent["reason"],
            reason=f"unavailable after {key}: {parent['reason']}",
            updates=0,
            seconds=0.0,
            group_seconds=0.0,
            train_seconds=0.0,
            evaluation_seconds=None,
            checkpoint_seconds=None,
            timing_scope="single" if len(job.arms) == 1 else "group",
            timing_group=job.mode + "/" + job.code,
        )
        rows.extend(_with_references(row))
    return rows


def cell(
    world: World,
    track: str,
    idx: int,
    seed: int,
    root: Path,
    steps: int,
    only: tuple[str, ...] = (),
) -> str:
    folder = root / "cells" / track / world.name / str(seed)
    with case_lock(folder):
        return _locked_cell(world, track, idx, seed, root, steps, only, folder)


def _locked_cell(world, track, idx, seed, root, steps, only, folder):
    from .campaign import check_cell

    folder.mkdir(parents=True, exist_ok=True)
    complete = folder / "complete.json"
    if complete.exists():
        check_cell(folder, steps)
        return "cached"
    protocol = root / "protocol.json"
    binding = dict(
        protocol=digest(protocol),
        engine=fingerprint(),
        compiler=compiler(),
        steps=steps,
        track=track,
        world=world.name,
        seed=seed,
    )
    design = json.loads(protocol.read_text())
    if binding["protocol"] != (root / "protocol.sha256").read_text().strip() or any(
        binding[k] != design[k] for k in ("engine", "compiler", "steps")
    ):
        raise ValueError("worker differs from frozen protocol")
    scratch = folder / "scratch"
    scratch.mkdir(exist_ok=True)
    owner = scratch / ".mirage"
    if owner.exists():
        if owner.is_symlink() or json.loads(owner.read_text()) != binding:
            raise ValueError("scratch identity mismatch")
    elif any(scratch.iterdir()) or any(folder.glob("*-*.json")):
        raise ValueError("unowned work directory")
    else:
        atomic(owner, binding)

    (scratch / str(seed)).mkdir(exist_ok=True)
    exe, so = build(root / "bin", int(world.obs.max() + 1), steps)
    lib = Filter(so)
    data = prepare(world, track, idx, seed, scratch, steps)
    from .lineage import preserve_initial

    preserve_initial(folder, data["initial"])
    meta = {
        "world": world.name,
        "alignment_id": 5 * idx + seed,
        "track": track,
        "split": world.split,
        "family": world.family,
        "seed": seed,
        "poses": len(world.obs),
        "symbols": int(world.obs.max() + 1),
        "input_sha256": digest(scratch / f"in{seed}.dat"),
        "probe_sha256": digest(scratch / f"test{seed}.dat"),
    }
    signatures = {}
    failures: dict[str, dict] = {}
    for job in selected(steps, only):
        out = folder / (job.mode + "-" + job.code + ".json")
        stamp = scratch / (out.stem + ".receipt")
        parent = next((failures[k] for k in prerequisites(job) if k in failures), None)
        identity = dict(
            binding=binding,
            inputs=meta,
            group=out.name,
            blocked_by=parent["timing_group"] if parent else None,
        )
        old = None
        if out.exists():
            # Only regenerable scratch is repaired in place. Inconsistencies in
            # any result, log or stamp require preserving the case for review.
            if not stamp.is_file():
                raise ValueError("unsealed interrupted result")
            receipt = json.loads(stamp.read_text())
            if receipt.get("identity") != identity:
                raise ValueError("resume identity mismatch")
            old = json.loads(out.read_text())
            if not old or any(
                any(row.get(k) != v for k, v in meta.items()) for row in old
            ):
                raise ValueError("resume data mismatch")
            expected = {out.name} | required_logs(job)
            files = {name for name in expected if (folder / name).exists()}
            if (
                set(receipt["outputs"]) != files
                or (
                    all(row["status"] == "complete" for row in old)
                    and files != expected
                )
                or any(
                    digest(folder / name) != sha
                    for name, sha in receipt["outputs"].items()
                )
            ):
                raise ValueError("invalid cached group digest")
            if all(
                (scratch / name).is_file() and digest(scratch / name) == sha
                for name, sha in receipt["work"].items()
            ):
                signatures[out.name] = digest(out)
                if (
                    old[0]["status"] == "numerical_failure"
                    and old[0]["phase"] == "train"
                ):
                    failures[job.code] = old[0]
                continue
        # Training failure can leave partial tapes. Never feed them to another
        # fit. Evaluation failure leaves the complete training products intact.
        # Missing data from a successful fit must still raise an execution error.
        if parent is None:
            rows = execute(
                job, exe, lib, world, folder, scratch, seed, data, meta, steps
            )
        else:
            rows = _unavailable(job, meta, parent)
        if rows[0]["status"] == "numerical_failure" and rows[0]["phase"] == "train":
            failures[job.code] = rows[0]
        outputs = {
            name: digest(folder / name)
            for name in required_logs(job)
            if (folder / name).is_file()
        }
        if all(row["status"] == "complete" for row in rows) and set(
            outputs
        ) != required_logs(job):
            raise ValueError("missing output log")
        workfiles = []
        if job.code in ("logit", "root", "root_matched", "donor", "RRR"):
            work = scratch / str(seed) / job.code
            workfiles.extend(work.glob("*.bin"))
            if job.code == "root_matched" and (work / "steps.csv").exists():
                workfiles.append(work / "steps.csv")
        hashes = {str(f.relative_to(scratch)): digest(f) for f in workfiles}
        if old is not None:
            # Retraining to restore a disposable teacher checkpoint must
            # reproduce the original measurements. Keep original clocks.
            def measurements(items):
                return [
                    {k: v for k, v in r.items() if not k.endswith("seconds")}
                    for r in items
                ]

            if (
                measurements(old) != measurements(rows)
                or hashes != receipt["work"]
                or any(receipt["outputs"].get(k) != v for k, v in outputs.items())
            ):
                raise ValueError("regenerated teacher differs from receipt")
        else:
            pending = out.with_suffix(".pending")
            atomic(pending, rows)
            outputs[out.name] = digest(pending)
            atomic(stamp, dict(identity=identity, outputs=outputs, work=hashes))
            pending.replace(out)
        signatures[out.name] = digest(out)
    if not only:
        from .lineage import seal

        final = {
            "results": signatures,
            "logs": {f.name: digest(f) for f in folder.glob("*.csv.gz")},
            **seal(root, folder, meta),
        }
        check_cell(folder, steps, candidate=final)
        atomic(complete, final)
        # This directory contains only regenerable per-fit working files.
        shutil.rmtree(scratch)
    return str(folder.relative_to(root))
