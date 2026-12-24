"""Use from a MIRAGE RC3 checkout with PYTHONPATH=src python /path/to/run_all.py --output a_fresh_directory. No source edits. Single-worker diagnostics."""

import tempfile
import subprocess
import platform
import os
import csv
import numpy as np
import argparse
from pathlib import Path
from mirage.environments import generate, Encoder
from mirage.dataset import prepare

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--batch",
    type=int,
    choices=(0, 1, 2, 3),
    default=0,
    help="0 for all cases. Batches 1 to 3 partition the same 120-case study.",
)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
batch = args.batch
args.output.mkdir(parents=True, exist_ok=True)
src = Path(__file__).parent
enc = Encoder.load(Path("data/transfer/encoder.npz"))
rows = {
    (r["world"], r["track"], int(r["seed"]), r["arm"]): r
    for r in csv.DictReader(open("data/transfer/observations.csv"))
    if r["horizon"] == "65"
}
columns = [
    "world",
    "track",
    "seed",
    "metric",
    "bind_logit",
    "bind_post",
    "bind_shuffle",
    "path_tv",
    "proportional_tv",
    "total_shortfall",
    "worst_step_error",
    "max_score_difference",
    "shared_logit",
    "shared_post",
    "shared_shuffle",
    "two_way_logit",
    "two_way_post",
    "proportional_logit",
    "free_logit",
    "free_post",
    "three_way_mbit",
    "two_way_mbit",
    "proportional_mbit",
    "allocation_gain_logit_mbit",
    "baseline_cost_total_mbit",
]
with (
    tempfile.TemporaryDirectory() as temp,
    (
        args.output
        / (
            "all_cases.csv"
            if batch == 0
            else "policy.csv"
            if batch == 1
            else f"policy{batch}.csv"
        )
    ).open("x", newline="") as out,
):
    tmp = Path(temp)
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(columns)
    for index, base in enumerate(generate()):
        if base.split != "development":
            continue
        if batch:
            spec = base.name.split("-")[1:3]
            group = (
                1
                if spec == ["80", "5"]
                else 2
                if spec == ["80", "10"]
                or spec == ["160", "5"]
                and base.family != "graph"
                else 3
            )
            if group != batch:
                continue
        for track, w in [("symbolic", base), ("visual", enc.encode(base))]:
            m = int(w.obs.max() + 1)
            exe = tmp / f"test{m}"
            if not exe.exists():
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
                        "src/mirage/native",
                        str(src / "policy.cpp"),
                        "-o",
                        str(exe),
                    ],
                    check=True,
                )
            for s in range(5):
                with tempfile.TemporaryDirectory(dir=tmp) as sc:
                    folder = Path(sc)
                    prepare(w, track, index, s, folder)
                    if s:
                        for name in ("in", "test"):
                            (folder / f"{name}{s}.dat").rename(folder / f"{name}0.dat")
                    np.asarray(
                        w.walk(8193, 8100000 + index * 100 + s)[:2], dtype="<i4"
                    ).tofile(folder / "replicate.dat")
                    data = list(
                        map(
                            float,
                            subprocess.check_output([exe, folder], text=True)
                            .strip()
                            .split(","),
                        )
                    )
                    for off, metric in ((7, "bits"), (13, "replicate_bits")):
                        shared_logit, p, q, l2, p2, lm = data[off : off + 6]

                        def ref(a):
                            return float(rows[w.name, track, s, a][metric])

                        err = max(
                            abs(x - ref(a))
                            for a, x in [
                                ("shared_logit", shared_logit),
                                ("shared_post", p),
                                ("shared_shuffle", q),
                            ]
                        )
                        if err >= 1e-10:
                            raise ValueError((w.name, track, s, data[6], err))
                        writer.writerow(
                            [
                                w.name,
                                track,
                                s,
                                metric,
                                *data[:7],
                                err,
                                shared_logit,
                                p,
                                q,
                                l2,
                                p2,
                                lm,
                                ref("logit"),
                                ref("post"),
                                *[
                                    x * 1000
                                    for x in [
                                        shared_logit - p,
                                        l2 - p2,
                                        lm - p,
                                        shared_logit - lm,
                                        shared_logit - ref("logit"),
                                    ]
                                ],
                            ]
                        )
                        out.flush()
            print(w.name, track, "OK", flush=True)

# Match the stable world ordering used for the archived panel.
if batch == 0:
    panel = args.output / "all_cases.csv"
    with panel.open() as source:
        ordered = sorted(
            csv.DictReader(source), key=lambda row: tuple(row[k] for k in columns[:4])
        )
    with panel.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(ordered)
