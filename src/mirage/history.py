"""Verify the frozen sphere audit without importing the paper's implementation."""

from __future__ import annotations

import csv
import hashlib
import math
import os
import re
import stat
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path, PurePosixPath
from statistics import fmean
from typing import Any
from zipfile import ZipFile

ARCHIVE_SHA256 = "d725916e33bdc275fb13e7744f65dd284bc6d44c6d1a40d2df1d896f21d18d3d"
UPSTREAM_SHA256 = "620bea2f3c7fed8762324fbafa1424f8e337561da2c05eadc4d04cfbed70996a"
ROOT = "Sphere-CSCG-evidence"
_LAYOUTS = ("original", "shuffled", "partition", "strip", "ring")
type Row = dict[str, str]
type Key = tuple[str, str, str]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Historical evidence failed verification: {message}")


def _sha(file: Path) -> str:
    with file.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_upstream(path: Path) -> str:
    """Identify the optional upstream archive by bytes. Never execute its contents."""
    digest = _sha(path)
    _require(digest == UPSTREAM_SHA256, "unexpected upstream source SHA-256")
    return digest


def _extract(archive: Path, base: Path) -> dict[str, str]:
    # Check the immutable outer digest before parsing a member or trusting a manifest.
    with archive.open("rb") as handle:
        _require(
            hashlib.file_digest(handle, "sha256").hexdigest() == ARCHIVE_SHA256,
            "unexpected evidence archive SHA-256",
        )
        handle.seek(0)
        with ZipFile(handle) as bundle:
            entries = bundle.infolist()
            _require(
                len(entries) == len(set(bundle.namelist())) == 502, "ZIP inventory"
            )
            digests = {}
            for member in entries:
                p = PurePosixPath(member.filename)
                _require(
                    len(p.parts) > 1
                    and p.parts[0] == ROOT
                    and ".." not in p.parts
                    and p.as_posix() == member.filename
                    and "\\" not in member.filename
                    and stat.S_IFMT(member.external_attr >> 16) in (0, stat.S_IFREG),
                    "unsafe member",
                )
                target = base.joinpath(*p.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as dest:
                    dest.write(bundle.read(member))
                digests[p.relative_to(ROOT).as_posix()] = _sha(target)
    hashes = (base / ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines()
    listed = {name: digest for digest, name in (line.split("  ", 1) for line in hashes)}
    _require(
        len(hashes) == len(listed) == 501 and "SHA256SUMS" not in listed,
        "manifest inventory",
    )
    _require(
        listed
        == {name: digest for name, digest in digests.items() if name != "SHA256SUMS"},
        "SHA256SUMS mismatch",
    )
    return digests


def _existing(folder: Path, digests: dict[str, str]) -> None:
    """Never overlay an existing directory or execute code from an old extraction."""
    _require(not folder.is_symlink() and folder.is_dir(), "invalid extraction root")
    actual = {}
    for f in folder.rglob("*"):
        _require(not f.is_symlink(), "symlink in existing evidence")
        if f.is_dir():
            continue
        name = f.relative_to(folder).as_posix()
        _require(
            f.is_file() and name in digests, "unexpected file in existing evidence"
        )
        actual[name] = _sha(f)
    _require(actual == digests, "existing evidence has changed")


EXTRACTED_MANIFEST = "e26c0e9b81ed3bd1a7cab91e9f06f09e94b8fc916ac942bc2a23726ea76ce101"


def verify_extracted(folder: Path) -> None:
    """Bind the complete unpacked history to the manifest of the pinned ZIP."""
    path = folder / "SHA256SUMS"
    _require(
        path.is_file() and not path.is_symlink() and _sha(path) == EXTRACTED_MANIFEST,
        "verified history requires the complete pinned Sphere-CSCG-evidence extraction",
    )
    inventory = {
        name: digest
        for digest, name in (
            s.split("  ", 1) for s in path.read_text(encoding="utf8").splitlines()
        )
    }
    _require(len(inventory) == 501, "historical inventory")
    _existing(folder, dict(inventory, SHA256SUMS=EXTRACTED_MANIFEST))


def _rows(path: Path) -> list[Row]:
    with path.open(encoding="utf8", newline="") as src:
        return list(csv.DictReader(src))


def _key(r: Row) -> Key:
    return r["layout"], r["seed"], r["arm"]


def _checked(rows: list[Row], n_arms: int) -> dict[Key, Row]:
    records = {_key(r): r for r in rows}
    arms = {r["arm"] for r in rows}
    _require(
        len(arms) == n_arms
        and len(records) == len(rows)
        and set(records)
        == {(w, str(seed), a) for w in _LAYOUTS for seed in range(5) for a in arms},
        "layout × seed × arm grid",
    )
    return records


def _pair_checks(current: dict[Key, Row], previous: dict[Key, Row]) -> dict[str, Any]:
    scores: dict[str, list[float]] = {k: [] for k in ("DDD", "RRR", "coherent")}
    for layout in _LAYOUTS:
        for seed in map(str, range(5)):
            for arm, name in {
                "DDD": "replay",
                "RRR": "live",
                "donor": "logit",
                "self": "live",
            }.items():
                a = current[layout, seed, arm]
                b = previous[layout, seed, name]
                _require(
                    a["sha256"] == b["sha256"]
                    and all(
                        abs(float(a[k]) - float(b[k])) < 1e-11
                        for k in (
                            "accuracy",
                            "fresh",
                            "fresh_mass",
                            "test",
                            "independent",
                            "active",
                            "poses",
                        )
                    ),
                    f"{layout}/{seed} {arm} cross-study match",
                )
            for key, values in scores.items():
                values.append(100 * float(current[layout, seed, key]["accuracy"]))
    replay, live, joint = (scores[k] for k in ("DDD", "RRR", "coherent"))
    gap = [x - y for x, y in zip(live, replay, strict=True)]
    gain = [x - y for x, y in zip(joint, replay, strict=True)]
    checks = {
        "replay_pct": (fmean(replay), 75.8002094594924),
        "live_pct": (fmean(live), 90.16587102029665),
        "joint_pct": (fmean(joint), 91.02248998627239),
        "gap_pp": (fmean(gap), 14.365661560804266),
        "joint_gap_pp": (fmean(gain), 15.222280526780011),
    }
    _require(min(gap) > 0 and min(gain) > 0, "paired signs")
    for name, (value, target) in checks.items():
        _require(math.isclose(value, target, rel_tol=0, abs_tol=1e-12), name)
    return {name: value for name, (value, _) in checks.items()} | {
        "playback_matches": len(gap)
    }


def _summarize(root: Path) -> dict[str, Any]:
    claims = _rows(root / "claims.csv")
    sections = re.findall(
        r"(?m)^## (\d+)\. ", (root / "Review.md").read_text(encoding="utf8")
    )
    _require(sections == list(map(str, range(1, 49))), "report sections")
    _require(
        len(claims) == 80 and all(all(r.values()) for r in claims), "claims ledger"
    )
    _require(
        f"{UPSTREAM_SHA256}  Z"
        in (root / "source-hashes.txt").read_text().splitlines(),
        "upstream digest in report",
    )
    status = _rows(root / "mechanism/raw/status.csv")
    first = _rows(root / "mechanism/raw/endpoints.csv")
    successes = {(r["seed"], r["arm"]) for r in status if r["complete"] == "1"}
    failures = {(r["seed"], r["arm"]) for r in status if r["complete"] == "0"}
    _require(
        len(status) == 255
        and len(first) == len(successes) == 250
        and successes == {(r["seed"], r["arm"]) for r in first}
        and failures == {(str(s), "logit_matched") for s in range(5)},
        "mechanism attempts",
    )
    branches = _checked(
        _rows(root / "branches/analysis/endpoints.csv")
        + _rows(root / "branches/allocation.csv"),
        14,
    )
    raw = [r for p in sorted((root / "isolate/raw").glob("*.csv")) for r in _rows(p)]
    endpoints = _checked(raw, 42)
    _require(
        endpoints == _checked(_rows(root / "isolate/summary/endpoints.csv"), 42),
        "raw replay versus summary",
    )
    probes = _rows(root / "branches/analysis/probes.csv")
    _require(
        len(probes) == 7000
        and Counter(r["history"] for r in probes)
        == {"warm": 2800, "reset": 1400, "native": 1400, "tangent": 1400},
        "checkpoint probe counts",
    )
    one = {r["T_sha256"] for r in first}
    two = {r["sha256"] for r in branches.values()}
    three = {r["sha256"] for r in raw}
    _require(
        (
            len(one),
            len(two),
            len(three),
            len(one & two),
            len(two & three),
            len(one & three),
            len(one | two | three),
        )
        == (240, 350, 1025, 25, 75, 10, 1515),
        "matrix overlap",
    )
    return {
        "claims": len(claims),
        "sections": len(sections),
        "mechanism_attempts": len(status),
        "mechanism_completed": len(first),
        "branch_endpoints": len(branches),
        "branch_probes": len(probes),
        "replay_endpoints": len(endpoints),
        "unique_matrices": len(one | two | three),
        "mechanism_branch_overlap": len(one & two),
        "branch_replay_overlap": len(two & three),
        "mechanism_replay_overlap": len(one & three),
        **_pair_checks(endpoints, branches),
    }


def _rebuild(root: Path) -> int:
    """Use only the pinned audit scripts and their saved measurements."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
    )
    steps = [
        ["scripts/check_cpu.py"],
        ["mechanism/aggregate.py", "mechanism/raw", "../mechanism-rebuild"],
        ["mechanism/sanity.py"],
        ["branches/check.py", "../branch-rebuild"],
        ["isolate/check.py", "../replay-rebuild"],
    ]
    for step in steps:
        result = subprocess.run(
            [sys.executable, "-B", "-s", *step],
            cwd=root,
            capture_output=True,
            timeout=600,
            env=env,
            check=False,
        )
        if result.returncode:
            tail = result.stderr[-800:].decode("utf8", "replace")
            raise RuntimeError(
                f"Audit check {step[0]} failed ({result.returncode})\n{tail}"
            )
    total = 0
    for src, target in (
        ("mechanism/tables", "mechanism-rebuild"),
        ("branches/analysis", "branch-rebuild"),
        ("isolate/summary", "replay-rebuild"),
    ):
        saved = {p.name: _sha(p) for p in (root / src).glob("*.csv")}
        generated = {p.name: _sha(p) for p in (root.parent / target).glob("*.csv")}
        # Some branch diagnostics are measured inputs. Only the derived subset is regenerated.
        _require(
            bool(generated)
            and (
                (len(generated) == 27 and generated.items() <= saved.items())
                if target == "branch-rebuild"
                else generated == saved
            ),
            f"{target} tables",
        )
        total += len(generated)
    return total


def verify(
    archive: Path, destination: Path, *, rebuild: bool = False
) -> dict[str, Any]:
    """Validate the archive and publish its verified extraction in *destination*."""
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / ROOT
    with tempfile.TemporaryDirectory(prefix=".mirage-verify-", dir=destination) as temp:
        scratch = Path(temp).resolve()
        digests = _extract(archive, scratch)
        root = scratch / ROOT
        summary = _summarize(root)
        count = _rebuild(root) if rebuild else 0
        if output.exists() or output.is_symlink():
            _existing(output, digests)
        else:
            if rebuild:
                _existing(root, digests)
            root.rename(output)
    return {
        "archive_sha256": ARCHIVE_SHA256,
        "files": len(digests),
        "rebuilt": rebuild,
        "rebuilt_tables": count,
        **summary,
    }
