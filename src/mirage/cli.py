"""Public command-line API. No network or publishing commands."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
from pathlib import Path

from . import __version__, campaign, history
from .analysis import summarize
from .engine import atomic, fingerprint
from .protocol import roster, slots
from .validation import checked_read


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mirage", description="Cognitive-map learning under perceptual aliasing"
    )
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)
    doctor = sub.add_parser(
        "doctor", help="inspect toolchain, runtime and planned slots"
    )
    doctor.add_argument("--project", type=Path, default=Path.cwd())
    status = sub.add_parser(
        "status", help="read a live snapshot without reporting any scores"
    )
    status.add_argument("run", type=Path)
    support = sub.add_parser(
        "support",
        help="audit training and evaluation transition support without fitting models",
    )
    support.add_argument("run", type=Path)
    support.add_argument("output", type=Path)
    w = sub.add_parser("generate", help="produce world inventory and frozen encoder")
    w.add_argument("run", type=Path)
    a = sub.add_parser(
        "reproduce", help="verify original audit and optionally regenerate summaries"
    )
    a.add_argument("archive", type=Path)
    a.add_argument("destination", type=Path)
    a.add_argument("--rebuild", action="store_true")
    a.add_argument("--upstream", type=Path)
    for mode, help_text in [
        ("benchmark", "run or resume the full campaign"),
        ("train", "fit a condition with prerequisites"),
        ("remap", "run a replay counterfactual"),
        ("splice", "branch from two shared teacher trajectories"),
    ]:
        cmd = sub.add_parser(mode, help=help_text)
        cmd.add_argument("run", type=Path)
        cmd.add_argument("--workers", type=int, default=4, choices=range(1, 5))
        full = mode == "benchmark"
        cmd.add_argument("--world", default="" if full else "original")
        cmd.add_argument(
            "--track",
            choices=("symbolic", "visual"),
            default="" if full else "symbolic",
        )
        cmd.add_argument("--seed", type=int, default=-1 if full else 0)
        cmd.add_argument("--steps", type=int, default=2000)
        if full:
            cmd.add_argument(
                "--limit",
                type=campaign.nonnegative_limit,
                default=0,
                help="Maximum pending cases. Zero means unlimited.",
            )
            cmd.add_argument(
                "--dry-run",
                action="store_true",
                help="Show the selection without creating a run",
            )
            cmd.add_argument(
                "--split", choices=("historical", "development", "heldout"), default=""
            )
        else:
            choice = {
                "train": ("neural", "fit"),
                "remap": ("replay",),
                "splice": ("policy", "probes", "extra", "exchange"),
            }[mode]
            cmd.add_argument(
                "--arm",
                choices=[j.code for j in roster() if j.mode in choice],
                default={"train": "post", "remap": "coherent", "splice": "probes"}[
                    mode
                ],
            )
    for name, description in [
        ("verify", "verify all 650 cells, or a partial selection"),
        ("analyze", "paired effects and sensitivity"),
        ("visualize", "write a portable interactive HTML explorer"),
        ("report", "render the two research manuscripts"),
    ]:
        q = sub.add_parser(name, help=description)
        q.add_argument("run", type=Path)
        if name == "verify":
            q.add_argument("--partial", action="store_true")
        else:
            q.add_argument("output", type=Path)
            q.add_argument("--final", action="store_true")
        if name in ("report", "visualize"):
            q.add_argument("--project", type=Path, default=Path.cwd())
            q.add_argument("--history", type=Path)
    return p


def publication(project: Path) -> dict:
    source = project / "manuscript"
    config = source / "config.yaml"
    return {
        "config": str(config),
        "templates": config.is_file() and (source / "methods").is_dir(),
        "pandoc": bool(shutil.which("pandoc")),
        "xelatex": bool(shutil.which("xelatex")),
        "usage": "mirage report RUN OUTPUT --project /path/to/extracted/MIRAGE",
    }


def dispatch(a: argparse.Namespace) -> dict:
    mode = a.command
    if mode == "doctor":
        return {
            "version": __version__,
            "publication": publication(getattr(a, "project", Path.cwd())),
            "python": platform.python_version(),
            "engine": fingerprint(),
            "slots_per_cell": len(slots()),
            "planned_cells": 650,
            "tools": {x: shutil.which(x) for x in ("clang++", "pandoc", "xelatex")},
        }
    if mode == "status":
        from .progress import inspect

        return inspect(a.run)
    if mode == "support":
        from .support import scan
        from .analysis import table

        records = scan(a.run)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        table(a.output, records)
        return {
            "cells": len(records),
            "empty_training": sum(bool(r["empty_rows"]) for r in records),
            "unknown_blocks": sum(
                any(v for k, v in r.items() if k.endswith("_unseen")) for r in records
            ),
        }
    if mode == "generate":
        worlds = campaign.suite(a.run)
        return {t: len(ws) for t, ws in worlds.items()}
    if mode == "reproduce":
        result = history.verify(a.archive, a.destination, rebuild=a.rebuild)
        if a.upstream:
            result["upstream"] = history.verify_upstream(a.upstream)
        atomic(a.destination / "historical-verification.json", result)
        return result
    if mode in ("benchmark", "train", "remap", "splice"):
        schedule = campaign.run(
            a.run,
            a.workers,
            a.steps,
            a.world,
            a.track,
            a.seed,
            (a.arm,) if hasattr(a, "arm") else (),
            getattr(a, "limit", 0),
            getattr(a, "split", ""),
            dry_run=getattr(a, "dry_run", False),
        )
        if getattr(a, "dry_run", False):
            return schedule
        return {"directory": str(a.run), "steps": a.steps}
    if mode == "verify":
        rows = checked_read(a.run, final=not a.partial)
        return {
            "records": len(rows),
            "strict": not a.partial,
            "scope": "development and historical" if a.partial else "all",
            "exchange_rows": sum(r.get("exchange_rows", 0) for r in rows),
            "estimated_exchanges": sum(r.get("exchange_estimated", 0) for r in rows),
            "failures": sum(r["status"] != "complete" for r in rows),
        }
    rows = checked_read(
        a.run, final=a.final, diagnostics_dir=a.output if mode == "analyze" else None
    )
    if mode == "analyze":
        return summarize(rows, a.output, final=a.final)
    history_root = a.history or a.project / "manuscript/evidence"
    if mode == "report":
        from .manuscript import render

        render(a.project, rows, history_root, a.output, verified=a.final)
    else:
        from .explorer import build

        a.output.parent.mkdir(parents=True, exist_ok=True)
        build(
            a.output,
            json.loads((a.run / "worlds.json").read_text()),
            rows,
            history_root,
            verified=a.final,
        )
    return {"output": str(a.output), "records": len(rows)}


def main(argv: list[str] | None = None) -> None:
    command = parser()
    args = command.parse_args(argv)
    if args.command == "report" and not publication(args.project)["templates"]:
        command.error(
            "Missing manuscript/config.yaml or manuscript/methods. Extract the MIRAGE project and pass --project /path/to/MIRAGE."
        )
    try:
        output = dispatch(args)
    except (ValueError, OSError) as exc:
        command.error(str(exc))
    print(json.dumps(output, indent=2))
