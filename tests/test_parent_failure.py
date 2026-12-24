"""Keep an unavailable donor separate from a broken file or a failed evaluation."""

from pathlib import Path
import subprocess

import pytest

from mirage import campaign, engine, protocol, validation


def test_dependency_closure():
    for job in protocol.roster(2000):
        launch = [j.code for j in protocol.selected(2000, (job.code,))]
        assert set(engine.prerequisites(job)) <= set(launch[: launch.index(job.code)])
    parents = {j.code: engine.prerequisites(j) for j in protocol.roster(2000)}
    for independent in (
        "post",
        "root",
        "em",
        "eg",
        "fixed",
        "guard",
        "rate_pair_logit",
    ):
        assert parents[independent] == ()
    for live in ("self", "Rlate", "Rswap", "Rearly", "Rblock"):
        assert parents[live] == ("donor", "RRR")
    for replay in ("DDD", "RRR", "Dlate", "rank"):
        assert parents[replay] == ("donor",)
    assert parents["guard_matched"] == ("root",)
    assert parents["root_matched"] == ("logit",)
    assert parents["exchange"] == ("root_matched", "logit")


@pytest.fixture(scope="module")
def build_once(tmp_path_factory):
    return engine.build(tmp_path_factory.mktemp("native"), 5, 3)


@pytest.fixture
def tiny(build_once, tmp_path, monkeypatch):
    tracks = campaign.freeze(tmp_path, 3)
    w = tracks["symbolic"][5]
    assert w.name == "rooms-80-5-0"
    monkeypatch.setattr(engine, "build", lambda *_: build_once)

    def run(*only):
        engine.cell(w, "symbolic", 5, 0, tmp_path, 3, only=only)
        return {(r["study"], r["arm"]): r for r in validation.checked_read(tmp_path)}

    return run


def test_failed_donor_resume_and_independent_control(tiny, monkeypatch):
    calls = []
    real = subprocess.run

    def fail_donor(argv, *args, **kwargs):
        if len(argv) == 7 and argv[5] in ("fit", "replay"):
            calls.append(argv[4])
            if argv[4] == "donor":
                return subprocess.CompletedProcess(
                    argv, 1, "", "zero or nonfinite prediction"
                )
        return real(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", fail_donor)
    rows = tiny("DDD", "post_unit")
    assert rows == tiny("DDD", "post_unit")
    assert calls == ["logit", "post_unit", "donor"]
    parent = rows["replay", "donor"]
    child = rows["replay", "DDD"]
    assert parent["reason"] == "zero or nonfinite prediction"
    assert child["status"] == "numerical_failure"
    assert child["failure_kind"] == "unavailable_parent"
    assert child["blocked_by"] == "replay/donor"
    assert child["parent_reason"] == parent["reason"]
    assert child["attempted"] is False and child["updates"] == 0
    assert "next_bits" not in child and "fresh_mass" not in child
    assert rows["branches", "replay"] == dict(
        child,
        arm="replay",
        study="branches",
        seconds=None,
        timing_scope="reuse",
        reused_from="replay/DDD",
    )
    assert rows["prospective", "post_unit"]["status"] == "complete"
    # Resume with a previously unrequested condition. Read the failed parent
    # from its checked stamp, never invoke a native path with a partial tape.
    more = tiny("Rswap", "post")
    assert more["replay", "Rswap"]["blocked_by"] == "replay/donor"
    assert more["branches", "live"]["attempted"] is False
    assert more["prospective", "post"]["status"] == "complete"
    assert calls == ["logit", "post_unit", "donor", "post"]


def test_evaluation_failure_preserves_tape(tiny, monkeypatch):
    score = engine.score
    called = []

    def faulty_score(*args, **kwargs):
        called.append(1)
        if len(called) == 2:
            raise FloatingPointError("nonfinite evaluation")
        return score(*args, **kwargs)

    monkeypatch.setattr(engine, "score", faulty_score)
    rows = tiny("DDD")
    assert rows["replay", "donor"]["phase"] == "evaluate"
    assert rows["replay", "DDD"]["status"] == "complete"


def test_missing_tape_despite_success_is_execution_error(tiny, monkeypatch):
    real = subprocess.run

    def lose_tape(argv, *args, **kwargs):
        if len(argv) == 7 and argv[4] == "DDD":
            (Path(argv[1]) / argv[3] / "donor/tape.bin").unlink()
        return real(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", lose_tape)
    with pytest.raises(RuntimeError, match="DDD: exit 1: input length"):
        tiny("DDD")
