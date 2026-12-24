"""Run the frozen 200-update prefix on the complete development set, locally."""

import argparse
from runpy import run_path
import csv
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from mirage.dataset import prepare, digest
from mirage.engine import HERE, fingerprint, atomic
from mirage.environments import Encoder, generate
from mirage.scoring import Filter

ROOT = Path(__file__).resolve().parents[1]
ARMS = "logit post post_shuffle root veto restore restore_shuffle shared_logit shared_post shared_shuffle".split()
ENC = ROOT / "data/transfer/encoder.npz"
VERIFY = run_path(str(ROOT / "scripts/check_transfer.py"))


def design():
    if (
        digest(ENC)
        != "103f219190043bb18f84c9f46351f693c68c50e2c4bd8c90f9fba9d06a19d925"
    ):
        raise ValueError("training engine or visual encoder changed")
    enc = Encoder.load(ENC)
    worlds = generate()
    if set(enc.training_worlds) != {w.name for w in worlds if w.split == "development"}:
        raise ValueError("encoder provenance")
    return [
        (i, t, w if t == "symbolic" else enc.encode(w), s)
        for i, w in enumerate(worlds)
        if w.split == "development"
        for t in ("symbolic", "visual")
        for s in range(5)
    ]


def compile_kernel(folder, jobs):
    cc = os.environ.get("CXX", "clang++")
    folder.mkdir(parents=True, exist_ok=True)
    args = [cc, "-O3", "-std=c++17"]
    for m in sorted({int(w.obs.max()) + 1 for _, _, w, _ in jobs}):
        subprocess.run(
            [
                *args,
                "-ffp-contract=fast",
                "-fno-math-errno",
                "-mcpu=native"
                if platform.machine() in ("aarch64", "arm64")
                else "-march=native",
                f"-DMIRAGE_SYMBOLS={m}",
                "-DMIRAGE_STEPS=2000",
                "-I",
                HERE / "native",
                ROOT / "scripts/transfer.cpp",
                "-o",
                folder / f"run{m}",
            ],
            check=True,
        )
    subprocess.run(
        [
            *args,
            "-ffp-contract=off",
            "-shared",
            "-fPIC",
            HERE / "native/scoring.cpp",
            "-o",
            folder / "filter.so",
        ],
        check=True,
    )
    return subprocess.check_output([cc, "--version"], text=True).splitlines()[0]


def evaluate(lib, folder, arm, m, w, data):
    file = folder / (arm + ".bin")
    matrix = np.fromfile(file, dtype="<f8").reshape(3, m * 32, m * 32)
    if (
        matrix.min() < 0
        or not np.isfinite(matrix).all()
        or np.max(np.abs(matrix.sum(-1) - 1)) > 1e-10
    ):
        raise ValueError("invalid matrix")
    n = len(w.obs)
    a, b = [lib.counts(matrix, data[k], n) for k in ("cal", "weights")]
    decoder = np.eye(n)[a.argmax(0)] * (a.sum(0) > a.sum() * 1e-6)[:, None]
    weights = b / np.where(b.sum(1, keepdims=True) > 0, b.sum(1, keepdims=True), 1.0)
    g = weights @ matrix @ decoder
    live = g.sum(2) > 0
    mass = np.take_along_axis(g, w.succ.T[:, :, None], axis=2).squeeze(-1)
    return dict(
        sha256=digest(file),
        fresh_mass=float(mass.mean()),
        accuracy=float(((g.argmax(2) == w.succ.T) & live).mean()),
        coverage=float(live.mean()),
        check_bits=lib.counts(matrix, data["probe"], n, 32),
    )


def validate_cached(dest, identity, runhash, expected):
    """Reconstruct the entire typed receipt independently from released observations."""
    payload = dest.read_bytes()
    if dest.is_symlink() or payload != VERIFY["receipt_bytes"](
        identity, runhash, expected
    ):
        raise ValueError(
            f"{dest.name}: receipt disagrees with pinned transfer observations"
        )
    return json.loads(payload)


def run_one(root, item, runhash, lib, expected):
    idx, track, w, s = item
    m = int(w.obs.max()) + 1
    dest = root / "results" / f"{w.name}-{track}-{s}.json"
    if dest.is_file():
        record = validate_cached(dest, [w.name, track, s], runhash, expected)
        for entry in expected:
            if entry["horizon"] == "200":
                path = root / "endpoints" / dest.stem / (entry["arm"] + ".bin")
                if (
                    path.is_symlink()
                    or not path.is_file()
                    or digest(path) != entry["sha256"]
                ):
                    raise ValueError(f"{dest.name}: missing or modified endpoint")
        return record
    with tempfile.TemporaryDirectory(dir=root) as temp:
        folder = Path(temp)
        data = prepare(w, track, idx, s, folder)
        test = w.walk(8193, 8100000 + 100 * idx + s)
        support = data["initial"][:, ::32, ::32]
        if not (support[test[1][:-1], test[0][:-1], test[0][1:]] > 0).all():
            raise ValueError("second walk left support")
        with (folder / "replicate.dat").open("wb") as f:
            for arr in test[:2]:
                np.asarray(arr, dtype="<i4").tofile(f)
        subprocess.run([root / "bin" / f"run{m}", folder, str(s)], check=True)
        with (folder / "transfer.csv").open() as f:
            records = list(csv.DictReader(f))
        inputs = dict(
            input_sha256=digest(folder / f"in{s}.dat"),
            probe_sha256=digest(folder / f"test{s}.dat"),
            replicate_sha256=digest(folder / "replicate.dat"),
        )
        for row in records:
            row.update(world=w.name, family=w.family, track=track, seed=s, **inputs)
            if row["horizon"] == "200":
                result = evaluate(lib, folder, row["arm"], m, w, data)
                if abs(result.pop("check_bits") - float(row["bits"])) > 1e-10:
                    raise ValueError("independent score mismatch")
                row.update(result)
        evidence = dict(identity=[w.name, track, s], run=runhash, records=records)
        # No cache entry becomes visible until its independent reconstruction passes.
        staged = folder / "receipt.json"
        atomic(staged, evidence)
        validate_cached(staged, evidence["identity"], runhash, expected)
        endpoints = root / "endpoints" / dest.stem
        endpoints.mkdir(parents=True, exist_ok=True)
        for arm in ARMS:
            raw = folder / (arm + ".bin")
            raw.replace(endpoints / raw.name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        staged.replace(dest)
        return evidence


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    args = p.parse_args()
    path = args.directory.resolve()
    jobs = design()
    reference, ix = VERIFY["panel"]()
    VERIFY["SUMMARY"]["regenerate_inputs"](ix)
    VERIFY["overlaps"](ix)
    roster, _ = VERIFY["protocol"]()
    if roster != [[w.name, t, s] for _, t, w, s in jobs]:
        raise ValueError("different layout or seed sequence")
    compiler = compile_kernel(path / "bin", jobs)
    manifest = dict(
        engine=fingerprint(),
        encoder=digest(ENC),
        kernel=digest(ROOT / "scripts/transfer.cpp"),
        driver=digest(Path(__file__)),
        schedule=2000,
        horizons=[65, 200],
        platform=platform.machine(),
        compiler=compiler,
        numpy=np.__version__,
        roster=[[w.name, t, s] for i, t, w, s in jobs],
    )
    runhash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    if (path / "manifest.json").exists() and json.loads(
        (path / "manifest.json").read_text()
    ) != manifest:
        raise ValueError("different protocol")
    atomic(path / "manifest.json", manifest)
    lib = Filter(path / "bin/filter.so")
    allrows = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                run_one, path, job, runhash, lib, reference[i * 20 : (i + 1) * 20]
            ): i
            for i, job in enumerate(jobs)
        }
        for f in as_completed(futures):
            run = f.result()
            allrows[futures[f]] = run["records"]
            print(len(allrows), *run["identity"], flush=True)
    records = [r for i in range(len(jobs)) for r in allrows[i]]
    if len(records) != 2400:
        raise ValueError("incomplete panel")
    output = path / "observations.csv.part"
    with output.open("w", newline="") as f:
        keys = ["world", "family", "track", "seed"] + [
            k for k in records[1] if k not in ("world", "family", "track", "seed")
        ]
        # Cache replay uses sorted JSON keys. Preserve a canonical export schema.
        keys = keys[:4] + sorted(keys[4:])
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    VERIFY["check_new"](path, output)
    output.replace(path / "observations.csv")


if __name__ == "__main__":
    main()
