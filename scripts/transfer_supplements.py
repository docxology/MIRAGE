"""Rescore the 1,200 frozen RC3 development matrices using the RC4 map supplement."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import tempfile
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import product
from pathlib import Path

import numpy as np

from mirage.dataset import digest
from mirage.environments import Encoder, World, generate
from mirage import scoring

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/transfer/observations.csv"
ENCODER = ROOT / "data/transfer/encoder.npz"
REFERENCE = "427a32d2ad43a8d93716960816781f5e0f1cd6431dc05f77f78651201a36648b"
ENCODER_SHA = "103f219190043bb18f84c9f46351f693c68c50e2c4bd8c90f9fba9d06a19d925"
NATIVE = Path(scoring.__file__).parent / "native/scoring.cpp"
ARMS = "logit post post_shuffle root veto restore restore_shuffle shared_logit shared_post shared_shuffle".split()


def _csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return dict(rows=len(rows), sha256=digest(path))


def _serializable(fields):
    return {
        k: json.dumps(v, separators=(",", ":")) if isinstance(v, list) else v
        for k, v in fields.items()
    }


def _read(record: dict, w: World, fetch: Callable[[str], bytes]) -> np.ndarray:
    cell = f"{w.name}-{record['track']}-{record['seed']}"
    key = f"{cell}/{record['arm']}.bin"
    payload = fetch(key)
    if hashlib.sha256(payload).hexdigest() != record["sha256"]:
        raise ValueError("matrix digest mismatch " + key)
    k = 32 * (int(w.obs.max()) + 1)
    return np.frombuffer(payload, dtype="<f8").reshape(3, k, k)


def _banks(w):
    return dict(cal=w.walk(10000, 91001), weights=w.walk(10000, 91002))


def run(endpoints: Path, destination: Path, workers: int = 2) -> dict:
    if workers not in range(1, 5):
        raise ValueError("expected 1–4 workers")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("use a fresh destination")
    if digest(SOURCE) != REFERENCE or digest(ENCODER) != ENCODER_SHA:
        raise ValueError("unexpected reference observations or encoder")
    encoder = Encoder.load(ENCODER)
    worlds = {
        (w.name, t): w if t == "symbolic" else encoder.encode(w)
        for w in generate()
        for t in ("symbolic", "visual")
    }
    if set(encoder.training_worlds) != {
        w.name for w in worlds.values() if w.split == "development"
    }:
        raise ValueError("wrong encoder provenance")
    banks = {key: _banks(w) for key, w in worlds.items()}
    design = []
    for (name, t), w in worlds.items():
        # Design support only. No learned table or outcome for a held-out world.
        for seed in (91001, 91002):
            scoring._bank(w, seed)
        bounds = scoring.map_support(
            w, banks[name, t]["cal"], banks[name, t]["weights"]
        )
        design.append(
            _serializable(
                dict(world=name, track=t, split=w.split, poses=len(w.obs), **bounds)
            )
        )
    with SOURCE.open() as f:
        records = [r for r in csv.DictReader(f) if r["horizon"] == "200"]
    actual = {(r["world"], r["track"], int(r["seed"]), r["arm"]) for r in records}
    expected = {
        (name, t, s, a)
        for (name, t), w in worlds.items()
        if w.split == "development"
        for s, a in product(range(5), ARMS)
    }
    if len(design) != 130 or len(records) != 1200 or expected != actual:
        raise ValueError("unexpected development panel")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(dir=destination.parent) as work,
        ExitStack() as stack,
    ):
        work = Path(work)
        if endpoints.is_file():
            archive = stack.enter_context(zipfile.ZipFile(endpoints))
            if len(archive.namelist()) != len(set(archive.namelist())):
                raise ValueError("duplicate endpoints")

            def fetch(name):
                key = "endpoints/" + name
                if archive.getinfo(key).file_size > 3 * 320 * 320 * 8:
                    raise ValueError("oversize endpoint")
                return archive.read(key)
        else:

            def fetch(name):
                return (endpoints / name).read_bytes()

        compiler = os.environ.get("CXX", "clang++")
        binary = work / "filter.so"
        subprocess.run(
            [
                compiler,
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-shared",
                "-fPIC",
                NATIVE,
                "-o",
                binary,
            ],
            check=True,
        )
        lib = scoring.Filter(binary)

        def measure(record):
            key = record["world"], record["track"]
            w = worlds[key]
            model = _read(record, w, fetch)
            result = scoring.map_supplement(model, w, banks[key], lib)
            for source, target in (
                ("accuracy", "fixed_pair_accuracy"),
                ("fresh_mass", "fresh_mass"),
                ("coverage", "coverage"),
            ):
                if not math.isclose(
                    float(record[source]), result[target], rel_tol=0, abs_tol=1e-12
                ):
                    raise ValueError(f"legacy {source} changed for {key}")
            identity = {
                k: record[k]
                for k in ("world", "track", "seed", "arm", "horizon", "sha256")
            }
            counts = result.pop("navigation_distance_counts")
            hits = result.pop("navigation_distance_hits")
            distances = [
                dict(
                    identity,
                    distance=d,
                    pairs=den,
                    successes=hits[d],
                    success=hits[d] / den,
                )
                for d, den in enumerate(counts)
                if den
            ]
            return _serializable(dict(identity, split=w.split, **result)), distances

        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(measure, records))
        output = work / "complete"
        output.mkdir()
        payloads = {
            "scores.csv": _csv(output / "scores.csv", [r for r, _ in rows]),
            "navigation.csv": _csv(
                output / "navigation.csv", [d for _, ds in rows for d in ds]
            ),
            "support.csv": _csv(output / "support.csv", design),
        }
        manifest = dict(
            schema="mirage.map.v1",
            source_sha256=REFERENCE,
            encoder_sha256=ENCODER_SHA,
            scoring_sha256=digest(Path(scoring.__file__)),
            kernel_sha256=digest(NATIVE),
            script_sha256=digest(Path(__file__)),
            compiler=subprocess.check_output(
                [compiler, "--version"], text=True
            ).splitlines()[0],
            outcomes="development",
            scored_pairs="all pose-action pairs",
            navigation="all ordered non-self pairs",
            files=payloads,
        )
        (output / "manifest.json").write_text(
            json.dumps(manifest, sort_keys=True, indent=2) + "\n"
        )
        output.rename(destination)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--endpoints",
        type=Path,
        required=True,
        help="Endpoint ZIP or extracted endpoints/ directory",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    print(json.dumps(run(args.endpoints, args.out, args.workers)["files"], indent=2))
