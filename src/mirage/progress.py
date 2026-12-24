"""Read-only campaign inventory and controller-side torn journal recovery."""

import fcntl
import json
import os
import hashlib
from collections import Counter
from pathlib import Path

from .dataset import digest
from .protocol import roster, slots


def repair_tail(root: Path) -> str | None:
    """Under the exclusive controller lock, salvage only a final torn entry."""
    journal = root / "progress.jsonl"
    if not journal.exists():
        return None
    data = journal.read_bytes()
    prefix, _, tail = data.rpartition(b"\n")
    for line in prefix.split(b"\n") if b"\n" in data else ():
        if not isinstance(json.loads(line)["event"], str):
            raise ValueError("invalid journal entry")
    if not tail:
        return None
    try:
        if not isinstance(json.loads(tail)["event"], str):
            raise ValueError("invalid journal entry")
    except (UnicodeDecodeError, ValueError, KeyError, TypeError):
        # Keep the exact bytes before dropping them from the next append.
        backup = root / ("progress.tail-" + hashlib.sha256(tail).hexdigest())
        if not backup.exists():
            with backup.open("xb") as f:
                f.write(tail)
                f.flush()
                os.fsync(f.fileno())
        if backup.read_bytes() != tail:
            raise ValueError("invalid journal tail backup")
        with journal.open("r+b") as f:
            f.truncate(len(data) - len(tail))
            os.fsync(f.fileno())
        return backup.name
    with journal.open("ab") as f:
        f.write(b"\n")
        f.flush()
        os.fsync(f.fileno())
    return "completed final newline"


def _held(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    except FileNotFoundError:
        pass
    return False


NEURAL_ARMS = ("gru", "transformer")


def masked_outcome(row: dict) -> str | None:
    """Describe the paired supplement separately from its primary record."""
    if row.get("arm") not in NEURAL_ARMS or "reused_from" in row:
        return None
    status = row.get("masked_status")
    if row["status"] != "complete":
        if status is not None:
            raise ValueError("masked result without an eligible primary")
        return "unavailable"
    if status is None:
        return "absent"
    if status == "complete":
        return "completed"
    if status == "numerical_failure":
        return "failed"
    raise ValueError("unknown masked outcome")


class OutcomeCounts:
    """A streaming ledger. Supplements never add primary slots."""

    def __init__(self):
        self.failures: Counter[str] = Counter()
        self.masked: dict[str, Counter[str]] = {arm: Counter() for arm in NEURAL_ARMS}

    def add(self, row: dict) -> None:
        if row["status"] == "numerical_failure":
            if row.get("failure_kind") == "unavailable_parent":
                self.failures["unavailable_parent"] += 1
            elif "reused_from" in row:
                self.failures["reused_failures"] += 1
            else:
                self.failures["numerical_failures"] += 1
        elif row["status"] != "complete":
            raise ValueError("unknown result state")
        outcome = masked_outcome(row)
        if outcome:
            self.masked[row["arm"]][outcome] += 1

    def summary(self) -> dict:
        def stats(counter):
            return dict(
                primary=sum(counter.values()),
                eligible=sum(counter.values()) - counter["unavailable"],
                **{
                    key: counter[key]
                    for key in ("completed", "failed", "absent", "unavailable")
                },
            )

        totals: Counter[str] = Counter()
        for count in self.masked.values():
            totals.update(count)
        return dict(
            failure_slots=sum(self.failures.values()),
            numerical_failures=self.failures["numerical_failures"],
            unavailable_parent=self.failures["unavailable_parent"],
            reused_failures=self.failures["reused_failures"],
            masked_supplements=dict(
                stats(totals), by_arm={k: stats(v) for k, v in self.masked.items()}
            ),
        )


def outcome_counts(rows: list[dict]) -> dict:
    counts = OutcomeCounts()
    for row in rows:
        counts.add(row)
    return counts.summary()


def inspect(root: Path) -> dict:
    """Supply counts for a live snapshot, separately from receipt verification."""
    protocol = root / "protocol.json"
    if digest(protocol) != (root / "protocol.sha256").read_text().strip():
        raise ValueError("protocol drift")
    design = json.loads(protocol.read_text())
    scope = len(slots(design["steps"]))
    jobs = {f"{j.mode}-{j.code}.json" for j in roster(design["steps"])}
    if design["expected_slots"] != 650 * scope:
        raise ValueError("unexpected roster")
    locked = _held(root / "run.lock")
    worker_locks = sum(_held(f) for f in (root / "locks").glob("*.lock"))
    counts = OutcomeCounts()
    total = 0
    cells = 0
    groups = 0
    active = 0
    for p in (root / "cells").glob("*/*/*"):
        if not p.is_dir():
            continue
        finished = (p / "complete.json").exists()
        cells += int(finished)
        active += int(not finished)
        paths = sorted(p.glob("*-*.json"))
        if any(q.name not in jobs for q in paths):
            raise ValueError("unexpected result group")
        for q in paths:
            items = json.loads(q.read_text())
            for item in items:
                counts.add(item)
                total += 1
        groups += len(paths)
    failures: Counter[str] = Counter()
    last = None
    latest_begin = None
    journal = root / "progress.jsonl"
    journal_tail = False
    if journal.exists():
        for line in journal.read_bytes().splitlines(keepends=True):
            if not line.endswith(b"\n"):
                journal_tail = True
                break
            item = json.loads(line)
            last = item["event"]
            if last == "error":
                failures[item["reason"][:160]] += 1
            elif last == "begin":
                latest_begin = {
                    k: item[k]
                    for k in (
                        "workers",
                        "selected",
                        "pending",
                        "cached",
                        "uncapped_pending",
                        "limit",
                        "unlimited",
                    )
                    if k in item
                }
    if total > 650 * scope or cells + active > 650:
        raise ValueError("unexpected campaign size")
    return dict(
        kind="snapshot",
        controller_lock=locked,
        active_case_locks=worker_locks,
        incomplete_journal_tail=journal_tail,
        pause_requested=(root / "PAUSE").exists(),
        steps=design["steps"],
        engine=design["engine"],
        latest_selection=latest_begin,
        last_event=last,
        cells_with_receipts=cells,
        cells_without_receipts=active,
        expected_cells=650,
        observed_groups=groups,
        terminal_slots=total,
        remaining_slots=650 * scope - total,
        expected_slots=650 * scope,
        **counts.summary(),
        execution_errors=dict(failures),
    )
