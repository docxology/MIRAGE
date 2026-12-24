"""A proposal that fails after the six-vector prefix must leave no usable state."""

import os
import shutil
import subprocess

from mirage.dataset import prepare
from mirage.environments import generate
from mirage import engine


def test_native_proposal_failure_leaves_no_parent(tmp_path):
    src = tmp_path / "native"
    shutil.copytree(engine.HERE / "native", src)
    fit = src / "fit.h"
    # Only the test copy can inject a recognized numerical failure.
    hook = "          a.propose(t);"
    code = fit.read_text()
    assert code.count(hook) == 1
    fit.write_text(
        code.replace(
            hook, '          if (t==10) check(false,"normalization");\n' + hook
        )
    )
    binary = tmp_path / "test"
    subprocess.run(
        [
            os.environ.get("CXX", "clang++"),
            "-std=c++17",
            "-O1",
            "-DMIRAGE_SYMBOLS=5",
            "-DMIRAGE_STEPS=11",
            str(src / "engine.cpp"),
            "-o",
            str(binary),
        ],
        check=True,
    )
    w = generate()[5]
    prepare(w, "symbolic", 5, 0, tmp_path, 11)
    dest = tmp_path / "0" / "logit"
    dest.mkdir(parents=True)
    r = subprocess.run(
        [binary, tmp_path, tmp_path, "0", "logit", "fit", "25"],
        text=True,
        capture_output=True,
    )
    assert r.returncode == 1 and r.stderr.strip() == "normalization"
    assert (dest / "state0.bin").is_file()
    assert (dest / "state10.bin.part").stat().st_size > 0
    assert not (dest / "state10.bin").exists()
