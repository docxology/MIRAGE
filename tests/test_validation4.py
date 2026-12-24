"""Counterexamples for score identity, retry causality and the RC4 launch gate."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from mirage import campaign, engine, protocol, scoring, validation


@pytest.fixture(scope="module")
def endpoint(tmp_path_factory):
    root = tmp_path_factory.mktemp("validation4")
    library = root / "filter.so"
    subprocess.run(
        [
            os.environ.get("CXX", "clang++"),
            "-shared",
            "-fPIC",
            "-std=c++17",
            "-O3",
            Path(scoring.__file__).parent / "native/scoring.cpp",
            "-o",
            library,
        ],
        check=True,
    )
    world = next(w for w in validation.generate() if w.name == "rooms-80-5-0")
    index = next(i for i, w in enumerate(validation.generate()) if w.name == world.name)
    data = dict(
        cal=world.walk(10000, 91001),
        weights=world.walk(10000, 91002),
        test=world.walk(4000, 999),
        probe=world.walk(8193, 700000 + index * 100),
    )
    m = int(world.obs.max()) + 1
    matrix = np.full((3, m * 32, m * 32), 1 / (m * 32))
    scores = scoring.score(matrix, world, data, scoring.Filter(library))
    return dict(
        scores,
        arm="logit",
        study="mechanism",
        world=world.name,
        poses=len(world.obs),
        symbols=m,
        status="complete",
        updates=3,
        seed=0,
        seconds=1.0,
        group_seconds=1.0,
        timing_scope="single",
        train_seconds=0.5,
        evaluation_seconds=0.5,
        mean_tv=0.1,
        mean_movement_error=0.0,
        sha256="a" * 64,
    )


@pytest.mark.parametrize(
    "key",
    [
        "coverage",
        "pose_complete_coverage",
        "localization",
        "localization_ceiling",
        "localization_missing_labels",
    ],
)
def test_count_grid_and_ceiling(endpoint, key):
    validation._metric_checks(endpoint, 3, 2)
    value = 1 if key == "localization_missing_labels" else 0.999999
    with pytest.raises(ValueError):
        validation._metric_checks(dict(endpoint, **{key: value}), 3, 2)


@pytest.mark.parametrize(
    "key",
    [
        "pose_complete_coverage",
        "cal_floor_count",
        "test_floor_count",
        "test_occupancy_floor_count",
        "weights_floor_count",
        "pose_complete_cal_floor_count",
        "pose_complete_weights_floor_count",
        "multistep_floor_count",
    ],
)
def test_duplicate_matrix_checks_every_score(endpoint, key):
    twin = dict(endpoint, study="prospective", arm="post_unit")
    plan = dict(version=2, steps=3)
    validation._results([endpoint, twin], plan)
    # This coverage change respects the count grid and the bounds in isolation.
    changed = dict(twin, **{key: 239 / 240 if key == "pose_complete_coverage" else 1})
    with pytest.raises(ValueError, match="same matrix"):
        validation._results([endpoint, changed], plan)


def test_earlier_failed_parent_required():
    jobs = {j.code: j for j in protocol.roster(3)}
    failed = dict(
        study="replay",
        arm="donor",
        phase="train",
        status="numerical_failure",
        reason="budget",
    )
    blocked = engine._unavailable(jobs["DDD"], {}, failed)[0]
    child = ("replay", "DDD")
    parent = ("replay", "donor")
    cell = {child: blocked, parent: failed}
    validation._check_parents(cell, 3)
    # The root cause may itself have been blocked by an unavailable parent.
    source = dict(failed, study="mechanism", arm="logit")
    intermediate = engine._unavailable(jobs["donor"], {}, source)[0]
    validation._check_parents(
        {
            child: engine._unavailable(jobs["DDD"], {}, intermediate)[0],
            parent: intermediate,
            ("mechanism", "logit"): source,
        },
        3,
    )
    for invalid in [
        {child: blocked},
        {child: blocked, parent: dict(failed, phase="evaluate")},
        {child: blocked, parent: dict(failed, status="complete")},
        {child: dict(blocked, blocked_by="replay/RRR"), parent: failed},
        {child: dict(blocked, parent_reason="forged"), parent: failed},
        {child: dict(blocked, attempted=True), parent: failed},
        {child: dict(blocked, status="complete"), parent: failed},
        {child: dict(blocked, updates=1), parent: failed},
    ]:
        with pytest.raises(ValueError, match="unavailable_parent"):
            validation._check_parents(invalid, 3)


def test_early_development_engine_read_only(tmp_path, monkeypatch):
    plan = json.loads(
        (Path(__file__).resolve().parents[1] / "data/pilot/protocol.json").read_text()
    )
    plan.update(engine=validation.EARLY_RC4, compiler="test", version=2)
    protocol_file = tmp_path / "protocol.json"
    protocol_file.write_text(json.dumps(plan))
    assert validation._design(tmp_path) == plan
    monkeypatch.setattr(campaign, "read", lambda *args, **kwargs: [])
    with pytest.raises(ValueError, match="read-only"):
        validation.checked_read(tmp_path, final=True)
    plan["engine"] = engine.fingerprint()
    for flag in (False, 1, None, "yes"):
        protocol_file.write_text(json.dumps(dict(plan, portable_inputs=flag)))
        with pytest.raises(ValueError, match="design"):
            validation._design(tmp_path)
    plan["portable_inputs"] = True
    protocol_file.write_text(json.dumps(plan))
    assert validation._design(tmp_path) == plan
