"""Paired neural support controls on the 200-update development prefix only."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from mirage import models
from mirage.dataset import digest, prepare
from mirage.environments import Encoder, generate

ROOT = Path(__file__).resolve().parents[1]
ENCODER = ROOT / "data/transfer/encoder.npz"
OBS = ROOT / "data/transfer/observations.csv"
REFERENCE = "427a32d2ad43a8d93716960816781f5e0f1cd6431dc05f77f78651201a36648b"
ENC_SHA = "103f219190043bb18f84c9f46351f693c68c50e2c4bd8c90f9fba9d06a19d925"
STEPS = 200
TRACKS = ("symbolic", "visual")
FAMILIES = ("rooms", "maze", "graph")
KINDS = ("gru", "transformer")
CONTRASTS = {
    "output_mask": ("raw_next_bits", "conditioned_next_bits"),
    "training_given_mask": ("conditioned_next_bits", "masked_next_bits"),
    "joint_mask": ("raw_next_bits", "masked_next_bits"),
    "masked_over_uniform": ("support_only_next_bits", "masked_next_bits"),
    "joint_multistep": ("raw_multistep_bits", "masked_multistep_bits"),
}


def design():
    if digest(OBS) != REFERENCE or digest(ENCODER) != ENC_SHA:
        raise ValueError("expected frozen development inputs and codebook")
    encoder = Encoder.load(ENCODER)
    worlds = generate()
    if set(encoder.training_worlds) != {
        w.name for w in worlds if w.split == "development"
    }:
        raise ValueError("encoder provenance")
    with OBS.open() as source:
        checks = {
            (r["world"], r["track"], int(r["seed"])): (
                r["input_sha256"],
                r["probe_sha256"],
            )
            for r in csv.DictReader(source)
            if r["arm"] == "logit" and r["horizon"] == "200"
        }
    items = []
    for i, world in enumerate(worlds):
        if world.split != "development":
            continue
        for track, w in zip(TRACKS, (world, encoder.encode(world)), strict=True):
            for seed in range(5):
                items.append((i, track, w, seed, checks[w.name, track, seed]))
    if len(checks) != len(items) or len(items) != 120:
        raise ValueError("expected 120 paired development cases")
    return items


def _state_sha(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode() + b"\0")
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _pair(job):
    index, track, w, seed, expected = job
    torch.set_num_threads(1)
    m = int(w.obs.max()) + 1
    n = len(w.obs)
    with TemporaryDirectory() as work:
        here = Path(work)
        data = prepare(w, track, index, seed, here, steps=2000)
        actual = (digest(here / f"in{seed}.dat"), digest(here / f"test{seed}.dat"))
    if actual != expected:
        raise ValueError("input changed")
    starts = data["starts"][:STEPS].copy()
    support = models.training_support(data["train"], m)
    result = models._uniform_scores(support, data["probe"], n)
    window = models.window_metadata(data, n)
    rows = []
    for kind in KINDS:
        record = dict(
            world=w.name,
            family=w.family,
            track=track,
            seed=seed,
            kind=kind,
            split=w.split,
            horizon=STEPS,
            input_sha256=actual[0],
            probe_sha256=actual[1],
            **window,
            **result,
        )
        for prefix, masked in (("raw", False), ("masked", True)):
            learner = models.train(kind, data["train"], starts, m, seed, masked=masked)
            events = {}
            scores = models.evaluate(
                learner, data["cal"], data["probe"], n, events=events
            )
            record.update({prefix + "_" + k: v for k, v in (scores | events).items()})
            record[prefix + "_state_sha256"] = _state_sha(learner)
            if not masked:
                # Change the output distribution only after all training. No
                # calibration or probe information enters the training mask.
                learner.register_buffer(
                    "allowed", torch.from_numpy(support), persistent=False
                )
                x, a, _ = models._windows(data["probe"], m, n)
                _, p, _ = models._neural_scores(learner, x, a, False)
                record["conditioned_next_bits"] = float(
                    -np.log2(p.clip(models.FLOOR, 1)).mean()
                )
        if not all(np.isfinite(x) for x in record.values() if isinstance(x, float)):
            raise FloatingPointError("nonfinite score")
        rows.append(record)
    return rows


def summaries(rows):
    expected = {
        (w.name, t, s, k)
        for w in generate()
        if w.split == "development"
        for t in TRACKS
        for s in range(5)
        for k in KINDS
    }
    if (
        len(rows) != 240
        or {(r["world"], r["track"], int(r["seed"]), r["kind"]) for r in rows}
        != expected
    ):
        raise ValueError("incomplete paired neural panel")
    output = []
    for track in TRACKS:
        for kind in KINDS:
            for group in (*FAMILIES, "all"):
                selected = [
                    r
                    for r in rows
                    if r["track"] == track
                    and r["kind"] == kind
                    and (group == "all" or r["family"] == group)
                ]
                worlds = sorted({r["world"] for r in selected})
                if len(worlds) != (12 if group == "all" else 4):
                    raise ValueError("wrong layout count")
                for contrast, (left, right) in CONTRASTS.items():
                    gains = [
                        fmean(
                            1000 * (float(r[left]) - float(r[right]))
                            for r in selected
                            if r["world"] == w
                        )
                        for w in worlds
                    ]
                    omit = [
                        fmean(gains[:i] + gains[i + 1 :]) for i in range(len(gains))
                    ]
                    output.append(
                        dict(
                            track=track,
                            kind=kind,
                            family=group,
                            contrast=contrast,
                            layouts=len(worlds),
                            pairs=len(selected),
                            positive_layouts=sum(x > 0 for x in gains),
                            gain_mbit=fmean(gains),
                            min_mbit=min(gains),
                            max_mbit=max(gains),
                            omit_min_mbit=min(omit),
                            omit_max_mbit=max(omit),
                        )
                    )
    return output


def _csv(path, rows):
    with path.open("x", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    return dict(rows=len(rows), sha256=digest(path))


def run(destination, workers):
    if workers not in (1, 2) or destination.exists() and any(destination.iterdir()):
        raise ValueError("use one or two workers and a fresh destination")
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    jobs = design()
    destination.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    rows = []
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    ) as pool:
        for i, pair in enumerate(pool.map(_pair, jobs), 1):
            rows.extend(pair)
            if i in (1, 2, 4) or i % 10 == 0:
                print(
                    f"{i}/120 cases, {len(rows) * 2} fits in {perf_counter() - start:.1f}s",
                    flush=True,
                )
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "complete"
        stage.mkdir()
        outputs = {
            "scores.csv": _csv(stage / "scores.csv", rows),
            "summary.csv": _csv(stage / "summary.csv", summaries(rows)),
        }
        metadata = dict(
            schema="mirage.neural-mask.v1",
            scope="exploratory development",
            engine_sha256=digest(Path(models.__file__)),
            driver_sha256=digest(Path(__file__)),
            torch_version=str(torch.__version__),
            numpy_version=np.__version__,
            encoder_sha256=ENC_SHA,
            observations_sha256=REFERENCE,
            steps=STEPS,
            fits=len(rows) * 2,
            prefix=2000,
            files=outputs,
        )
        (stage / "manifest.json").write_text(
            json.dumps(metadata, sort_keys=True, indent=2) + "\n"
        )
        stage.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    run(args.out, args.workers)
