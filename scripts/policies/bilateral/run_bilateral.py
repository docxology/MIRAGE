"""Run only the autonomous pair on the frozen 120 development cases.
Use the MIRAGE RC3 checkout as cwd with PYTHONPATH=src. Requires C++17.
"""

from pathlib import Path
import platform
import os
from concurrent.futures import ThreadPoolExecutor
import csv
import argparse
import tempfile
import subprocess
import runpy
import numpy as np
from mirage.dataset import prepare, digest
from mirage.engine import HERE

ROOT = Path(__file__).resolve().parent
RAW = Path("data/transfer/observations.csv")
PIN = "427a32d2ad43a8d93716960816781f5e0f1cd6431dc05f77f78651201a36648b"
METRICS = ("bits", "replicate_bits")
IDS = ("input_sha256", "probe_sha256", "replicate_sha256")
NAMES = "horizon alphabet rows supported_parameters requested_logit requested_post target_tv realized_logit realized_post step_error row_error post_limited_steps logit_limited_steps equal_steps logit_bits logit_replicate_bits post_bits post_replicate_bits".split()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def score(T, walk):
    """Separate dense NumPy forward filter, 256 independent windows in parallel."""
    obs, act = walk[:2]
    m = T.shape[1] // 32
    blocks = T.reshape(3, m, 32, m, 32).transpose(0, 1, 3, 2, 4)
    alpha = np.full((256, 32), 1 / 32.0)
    bits = 0.0
    for i in range(32):
        t = np.arange(i, 8192, 32)
        A = blocks[act[t], obs[t], obs[t + 1]]
        updated = np.einsum("ij,ijk->ik", alpha, A)
        z = updated.sum(axis=1)
        require(np.all(z > 0), "nonpositive probability")
        bits -= np.log2(z).sum()
        alpha = updated / z[:, None]
    return float(bits / 8192)


def run(case, obs, binpath):
    idx, track, w, seed = case
    m = int(w.obs.max() + 1)
    with tempfile.TemporaryDirectory(dir=binpath) as temp:
        p = Path(temp)
        data = prepare(w, track, idx, seed, p)
        replica = w.walk(8193, 8100000 + 100 * idx + seed)
        np.asarray(replica[:2], dtype="<i4").tofile(p / "replica.dat")
        ids = [
            digest(p / f) for f in (f"in{seed}.dat", f"test{seed}.dat", "replica.dat")
        ]
        key = w.name, track, str(seed)
        for h in ("65", "200"):
            for arm in (
                "logit",
                "post",
                "shared_logit",
                "shared_post",
                "shared_shuffle",
            ):
                ref = obs[*key, h, arm]
                require(
                    int(ref["rows"]) == 96 * m and [ref[f] for f in IDS] == ids,
                    "released inputs",
                )
        emitted = subprocess.check_output(
            [binpath / f"run{m}", p, str(seed)], text=True
        ).splitlines()
        records = []
        for horizon, line in zip((65, 200), emitted, strict=True):
            row = dict(zip(NAMES, line.split(","), strict=True))
            require(
                (
                    int(row["horizon"]),
                    int(row["alphabet"]),
                    int(row["rows"]),
                    int(row["supported_parameters"]),
                )
                == (horizon, m, 96 * m, int(np.count_nonzero(data["initial"]))),
                "model dimensions",
            )
            errors = []
            for arm in ("logit", "post"):
                path = p / (arm + str(horizon) + ".bin")
                T = np.fromfile(path, dtype="<f8").reshape(3, m * 32, m * 32)
                require(
                    np.isfinite(T).all()
                    and (T >= 0).all()
                    and np.max(abs(T.sum(-1) - 1)) < 1e-10
                    and (T[data["initial"] == 0] == 0).all(),
                    "matrix check",
                )
                row[arm + "_sha256"] = digest(path)
                for metric, walk in zip(METRICS, [data["probe"], replica], strict=True):
                    error = abs(float(row[arm + "_" + metric]) - score(T, walk))
                    require(error < 1e-10, "forward-filter mismatch")
                    errors.append(error)
            records.append(
                dict(
                    world=w.name,
                    track=track,
                    seed=seed,
                    **row,
                    **dict(zip(IDS, ids, strict=True)),
                    max_filter_error=max(errors),
                )
            )
        return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1, choices=[1, 2, 3])
    args = parser.parse_args()
    require(digest(RAW) == PIN, "RC3 inputs")
    with RAW.open() as f:
        obs = {
            (r["world"], r["track"], r["seed"], r["horizon"], r["arm"]): r
            for r in csv.DictReader(f)
        }
    jobs = runpy.run_path("scripts/transfer.py")["design"]()
    require(len(jobs) == 120, "incomplete design")
    if args.out.exists():
        raise FileExistsError(args.out)
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        for m in sorted({int(w.obs.max() + 1) for _, _, w, _ in jobs}):
            subprocess.run(
                [
                    os.environ.get("CXX", "clang++"),
                    "-O3",
                    "-std=c++17",
                    "-ffp-contract=fast",
                    "-fno-math-errno",
                    "-mcpu=native"
                    if platform.machine() in ("arm64", "aarch64")
                    else "-march=native",
                    f"-DMIRAGE_SYMBOLS={m}",
                    "-DMIRAGE_STEPS=2000",
                    "-I",
                    HERE / "native",
                    ROOT / "bilateral.cpp",
                    "-o",
                    tmp / f"run{m}",
                ],
                check=True,
            )
        with (
            ThreadPoolExecutor(max_workers=args.workers) as pool,
            args.out.open("x", newline="") as f,
        ):
            for i, recs in enumerate(pool.map(lambda job: run(job, obs, tmp), jobs)):
                if not i:
                    writer = csv.DictWriter(
                        f, fieldnames=list(recs[0]), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerows(recs)
                f.flush()
                if i % 10 == 9:
                    print(i + 1, flush=True)


if __name__ == "__main__":
    main()
