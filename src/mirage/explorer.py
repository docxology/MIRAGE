"""Self-contained MIRAGE explorer. No runtime assets, server or network access."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from pathlib import Path
from statistics import fmean
from typing import Any

_TABLES = {
    "replay": "isolate/summary/endpoints.csv",
    "rules": "isolate/summary/reader.csv",
    "movement": "isolate/summary/movement.csv",
    "probes": "branches/analysis/probes.csv",
    "policies": "branches/analysis/policy_means.csv",
    "claims": "claims.csv",
    "mechanism": "mechanism/tables/means.csv",
    "attempts": "mechanism/raw/status.csv",
}


def _pack(records: list[dict[str, Any]]) -> list[Any]:
    """Store names once. Missing values stay null, distinct from zero."""
    keys = list(dict.fromkeys(k for row in records for k in row))
    return [keys, [[row.get(k) for k in keys] for row in records]]


RC4_FILES = (
    "policies/robustness.csv",
    "calibration/scores.csv",
    "masked/summary.csv",
)


def _rc4_panels(sources: dict[str, str]) -> dict[str, list[Any]]:
    """Compact fixed review. The caller supplies the three hash-checked tables."""
    policy, maps, neural = (
        list(csv.DictReader(io.StringIO(sources[path], newline="")))
        for path in RC4_FILES
    )
    rows: list[dict[str, Any]] = []
    for table, source, keys in (
        (
            policy,
            RC4_FILES[0],
            {"three_way", "proportional", "bilateral_65", "bilateral_200"},
        ),
        (neural, RC4_FILES[2], {"output_mask", "joint_mask"}),
    ):
        for row in table:
            if row["contrast"] not in keys:
                continue
            if table is policy:
                if row["group"] not in ("grids", "graph") or row["walk"] != "bits":
                    continue
                cohort, gain = row["group"], row["mean_mbit"]
                step = 200 if row["contrast"] == "bilateral_200" else 65
            else:
                if row["family"] != "all":
                    continue
                cohort, gain, step = row["kind"], row["gain_mbit"], 200
            n = int(row["layouts"])
            rows.append(
                dict(
                    split="development",
                    track=row["track"],
                    source=source,
                    score_schema="mirage.legacy.v1"
                    if table is policy
                    else "mirage.rc4.v1",
                    contrast=row["contrast"],
                    cohort=cohort,
                    horizon=step,
                    metric_id="next_bits",
                    scoring_split="probe",
                    unit="mbit",
                    denominator_unit="transition",
                    denominator=8192,
                    layouts=n,
                    pairs=5 * n,
                    positive_layouts=int(row["positive_layouts"]),
                    gain=float(gain),
                )
            )
    if any(r["split"] != "development" or r["horizon"] != "200" for r in maps):
        raise ValueError("unexpected RC4 calibration scope")
    ix = {(r["track"], r["world"], r["arm"], int(r["seed"])): r for r in maps}
    if len(ix) != len(maps) or len(ix) != 1200:
        raise ValueError("incomplete RC4 calibration roster")
    for track in _TRACKS:
        worlds = sorted({r["world"] for r in maps if r["track"] == track})
        if len(worlds) != 12:
            raise ValueError("incomplete RC4 layouts")
        for prefix in ("", "shared_"):
            for key, metric, split in (
                ("fresh_mass", "fixed_pair_mass", "cal91001_weights91002"),
                (
                    "pose_complete_mass",
                    "pose_complete_mass",
                    "restarts101x99_91001_91002",
                ),
            ):
                gains = [
                    100
                    * fmean(
                        float(ix[track, w, prefix + "post", i][key])
                        - float(ix[track, w, prefix + "logit", i][key])
                        for i in range(5)
                    )
                    for w in worlds
                ]
                rows.append(
                    dict(
                        split="development",
                        track=track,
                        source=RC4_FILES[1],
                        score_schema="mirage.map.v1",
                        contrast=prefix + "post",
                        cohort="all",
                        horizon=200,
                        metric_id=metric,
                        scoring_split=split,
                        unit="pp",
                        denominator_unit="pose_action",
                        denominators_by_world={
                            w: int(ix[track, w, "logit", 0]["denominator"])
                            for w in worlds
                        },
                        layouts=12,
                        pairs=60,
                        positive_layouts=sum(g > 0 for g in gains),
                        gain=fmean(gains),
                    )
                )
    if len(rows) != 32:
        raise ValueError("incomplete RC4 comparison roster")
    return {"rc4": _pack(rows)}


def _history(root: Path) -> dict[str, Any]:
    """Make missing source tables explicit in partial or fresh installations."""
    files: dict[str, Any] = {}
    tables: dict[str, Any] = {}
    for code, name in _TABLES.items():
        path = root / name
        rows: list[dict[str, Any]] = []
        if path.is_file():
            with path.open(encoding="utf-8-sig", newline="") as source:
                rows = list(csv.DictReader(source))
            files[code] = [
                name,
                hashlib.sha256(path.read_bytes()).hexdigest(),
                len(rows),
            ]
        tables[code] = _pack(rows)
    report = root / "Review.md"
    sections = {}
    if report.is_file():
        text = report.read_text(encoding="utf-8")
        for part in re.split(r"(?m)^## (?=\d+\. )", text)[1:]:
            sections[part.split(".", 1)[0]] = part.strip()
        files["report"] = [
            "Review.md",
            hashlib.sha256(report.read_bytes()).hexdigest(),
            len(sections),
        ]
    return {"tables": tables, "files": files, "sections": sections}


def _safe_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        key: None if isinstance(value, float) and not math.isfinite(value) else value
        for key, value in record.items()
    }


_ROOM = "rooms-80-5-0"
_TRACKS = ("symbolic", "visual")
# Qualify every condition. 'branches/logit' and other aliases are shared references.
_COMPARISONS = (
    ("Post-Adam versus logits", "prospective/post", "mechanism/logit"),
    ("Matched post versus logits", "prospective/post_match", "mechanism/logit"),
    ("Post versus shuffled scales", "prospective/post", "prospective/post_shuffle"),
    (
        "Matched post versus matched shuffle",
        "prospective/post_match",
        "prospective/post_shuffle_match",
    ),
    ("Unit scale versus logits", "prospective/post_unit", "mechanism/logit"),
    ("Signed roots versus logits", "mechanism/root", "mechanism/logit"),
    ("Matched roots versus logits", "mechanism/root_matched", "mechanism/logit"),
    ("Live versus replay", "replay/RRR", "replay/DDD"),
    ("Joint assignment versus replay", "replay/coherent", "replay/DDD"),
    ("Joint assignment versus live", "replay/coherent", "replay/RRR"),
    ("Self-playback versus live", "replay/self", "replay/RRR"),
    ("Direction at logit allocation", "branches/LR", "branches/LL"),
    ("Allocation at logit direction", "branches/RL", "branches/LL"),
    ("Direction at root allocation", "branches/RR", "branches/RL"),
    ("Allocation at root direction", "branches/RR", "branches/LR"),
)


def _endpoint(row: dict[str, Any] | None) -> tuple[str, float | None]:
    if row is None:
        return "absent", None
    if row.get("status") != "complete":
        return str(row.get("status") or "unknown"), None
    if str(row.get("updates")) != "2000":
        return "short horizon", None
    mass = row.get("fresh_mass")
    if (
        not isinstance(mass, (float, int))
        or isinstance(mass, bool)
        or not 0 <= mass <= 1 + 1e-12
    ):
        return "missing score", None
    return "complete", float(mass)


def _development(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Join intact pairs regardless of partial archives. Every seed has one row."""
    cases: dict[tuple[str, int, str], dict[str, Any]] = {}
    for r in records:
        if (
            r.get("world") != _ROOM
            or r.get("split") != "development"
            or r.get("reused_from")
            or r.get("track") not in _TRACKS
        ):
            continue
        if str(r.get("seed")) not in {"0", "1", "2", "3", "4"}:
            raise ValueError("unexpected development seed")
        key = r["track"], int(r["seed"]), f"{r['study']}/{r['arm']}"
        if key in cases:
            raise ValueError("duplicate development record")
        cases[key] = r
    result: dict[str, Any] = {
        "room": _ROOM,
        "pairs": [],
        "summaries": [],
        "exchange": [],
    }
    for track in _TRACKS:
        for title, arm, reference in _COMPARISONS:
            info = dict(
                world=_ROOM,
                track=track,
                split="development",
                metric_id="fixed_pair_mass",
                score_schema=next(
                    (r["score_schema"] for r in cases.values() if "score_schema" in r),
                    "mirage.legacy.v1",
                ),
                scoring_split="cal91001_weights91002",
                unit="fraction",
                denominator=240,
                denominator_unit="pose_action",
                contrast=title,
                comparison=arm,
                reference=reference,
            )
            effects: list[float] = []
            for seed in range(5):
                a = cases.get((track, seed, arm))
                b = cases.get((track, seed, reference))
                status_a, x = _endpoint(a)
                status_b, y = _endpoint(b)
                delta = None
                if x is not None and y is not None:
                    if (
                        a is not None
                        and b is not None
                        and any(
                            a.get(k) != b.get(k)
                            for k in ("input_sha256", "probe_sha256", "denominator")
                        )
                    ):
                        raise ValueError("incompatible development pair")
                    delta = x - y
                    effects.append(delta)
                result["pairs"].append(
                    dict(
                        **info,
                        seed=seed,
                        comparison_status=status_a,
                        reference_status=status_b,
                        comparison_mass=x,
                        reference_mass=y,
                        difference=delta,
                    )
                )
            result["summaries"].append(
                dict(
                    **info,
                    seeds=len(effects),
                    mean_difference=math.fsum(effects) / 5
                    if len(effects) == 5
                    else None,
                )
            )
        for seed in range(5):
            probe = cases.get((track, seed, "local/exchange"))
            status = str(probe.get("status") or "unknown") if probe else "absent"
            entry = dict(world=_ROOM, track=track, seed=seed, status=status)
            if probe and status == "complete":
                keys = (
                    "estimated",
                    "no_candidates",
                    "no_feasible_swap",
                    "equal_budgets",
                )
                values = [probe.get(f"exchange_{k}") for k in keys]
                if any(v is not None for v in values):
                    if (
                        not all(type(v) is int and v >= 0 for v in values)
                        or sum(int(v) for v in values if v is not None) != 24
                        or probe.get("exchange_rows") != 24
                    ):
                        raise ValueError("inconsistent exchange coverage")
                    entry.update(zip(keys, values))
                else:
                    entry["status"] = "counts unavailable"
            result["exchange"].append(entry)
    return result


def build(
    destination: Path,
    worlds: list[dict[str, Any]],
    results: list[dict[str, Any]],
    history: Path,
    *,
    verified: bool = False,
) -> None:
    """Write an offline HTML snapshot of recorded cases and the independent audit."""
    if not verified:
        results = [r for r in results if r.get("split") != "heldout"]
    else:
        from .analysis import _require_full_keys

        _require_full_keys(results)
    _write_snapshot(destination, worlds, results, history, require_history=verified)


def _write_snapshot(
    destination: Path,
    worlds: list[dict[str, Any]],
    results: list[dict[str, Any]],
    history: Path,
    *,
    review: dict[str, Any] | None = None,
    require_history: bool = False,
) -> None:
    """Write after the standard gate or the fixed review's stronger checks."""
    from .history import verify_extracted

    if require_history:
        verify_extracted(history)
    archive = _history(history)
    archive["history_status"] = "verified" if require_history else "preview"
    archive["missing_history"] = [
        name for key, name in _TABLES.items() if key not in archive["files"]
    ]
    if "report" not in archive["files"]:
        archive["missing_history"].append("Review.md")
    if review is not None:
        if any(r.get("split") != "development" for r in results):
            raise ValueError("fixed review is development only")
        archive["review"] = review
    archive["development"] = _development(results)
    archive.update(worlds=worlds, results=_pack([_safe_record(r) for r in results]))
    payload = json.dumps(
        archive, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    # Embedded strings are data, never executable HTML. Escape the script terminator.
    destination.parent.mkdir(parents=True, exist_ok=True)
    if require_history:
        verify_extracted(history)
    import tempfile

    with tempfile.TemporaryDirectory(dir=destination.parent) as base:
        stage = Path(base) / "explorer.html"
        stage.write_text(
            _PAGE.replace("##MIRAGE_DATA##", payload.replace("<", r"\u003c")),
            encoding="utf-8",
        )
        stage.replace(destination)


_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">
<title>MIRAGE · Research explorer</title>
<style>
:root{--ink:#111;--mid:#555;--red:#bc101e;--line:#d7d7d7;--paper:#fff;--mono:"SFMono-Regular",Consolas,"Liberation Mono",monospace;--sans:"Helvetica Neue",Helvetica,Arial,sans-serif;--serif:Georgia,"Times New Roman",serif;accent-color:var(--red)}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.46 var(--sans);font-variant-numeric:tabular-nums}
::selection{background:#ffccd0;color:#111}
main,.wrap{width:min(92%,1312px);margin:auto}
header{border-bottom:1px solid var(--ink);background:white}
.brand,.row,.nav,.links,.fields,.pairhead,.mastside{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.brand{padding:19px 0;gap:22px}
.mark{display:flex;align-items:center;gap:10px;font-size:28px;line-height:1;letter-spacing:-.04em;font-weight:900}
.mark svg{width:35px;height:35px}
.sub{font-size:14px;line-height:1.2;border-left:1px solid var(--line);padding-left:20px;max-width:267px}
.pill,.tag{display:inline-flex;align-items:center;gap:8px;color:#111;font:600 11px/1.5 var(--mono);text-transform:uppercase;letter-spacing:.045em;overflow-wrap:anywhere;max-width:100%}
.tag{background:#f3f3f3;padding:4px 8px}
.pill::before{content:'';display:block;width:9px;height:9px;background:var(--red);border-radius:50%}
.space{justify-content:space-between}
.nav{gap:clamp(14px,2.5vw,42px);border-top:1px solid var(--line);flex-wrap:nowrap;overflow-x:auto;scrollbar-width:thin;overscroll-behavior-x:contain;scrollbar-color:#aaa #fff}
.nav a{color:var(--ink);font-size:14px;line-height:1.4;font-weight:600;white-space:nowrap;padding:12px 0;border-bottom:3px solid transparent;text-decoration:none}
.nav a[aria-current=page],.nav a:hover{border-color:var(--red);color:var(--red)}
.nav a:focus-visible{outline-offset:-3px}
a,button.link,summary{color:var(--red);cursor:pointer;font-weight:600;text-decoration:underline;text-underline-offset:3px;text-decoration-thickness:1px}
a:hover,button.link:hover,summary:hover{text-decoration-thickness:2px;color:#830610}
button,select,input{font:500 14px/1.4 var(--sans);color:var(--ink);border:1px solid #aaa;background:white;max-width:100%;padding:10px 11px;border-radius:2px}
button,select{cursor:pointer}
button:hover{border-color:var(--red);color:var(--red)}
:focus-visible{outline:3px solid var(--red);outline-offset:3px}
button.primary,button.active{background:var(--ink);border-color:var(--ink);color:white}
button.primary:hover,button.active:hover{background:var(--red)}
button.link.reset{font-size:13px} button.link{background:none;border:0;padding:0;font-size:inherit;text-align:left}
button[data-save]{border:0;border-bottom:1px solid currentColor;border-radius:0;padding:4px 0;color:var(--red);font:600 12px/1.5 var(--sans)}
button[data-save]::after{content:' ↓';font-size:14px}
button[data-save]:hover{color:#850810}
main:focus{outline:none}
main{padding:35px 0 44px;min-height:75vh}
h1,h2,h3,p{margin:0}
h1{font:400 clamp(38px,4.9vw,68px)/1.03 var(--serif);letter-spacing:-.047em;margin:12px 0 14px}
h2{font:680 22px/1.2 var(--sans);letter-spacing:-.028em}
h3{font:600 17px/1.3 var(--sans);letter-spacing:-.01em;margin-bottom:6px}
p{max-width:80ch}
.intro{margin-bottom:26px}
.intro p.muted{font-size:17px;color:#333;line-height:1.5;max-width:80ch}
.eyebrow,label,.meta,th,.index{font:600 11px/1.45 var(--mono);letter-spacing:.07em;text-transform:uppercase;color:var(--mid)}
.eyebrow,.index{color:var(--red);letter-spacing:.125em}
.muted,small,.caption,.note{color:#505050;font-size:14px;line-height:1.5}
.note{margin-top:11px}
.cards,.grid,.tracks{display:grid;align-items:start;gap:clamp(20px,3.3vw,48px)}
.grid{grid-template-columns:minmax(0,1.34fr) minmax(0,1fr)}
.tracks{grid-template-columns:repeat(2,minmax(0,1fr))}
.grid>*,.tracks>*{min-width:0}
.cards{grid-template-columns:repeat(3,minmax(0,1fr));align-items:stretch;gap:1px;background:#454545;border:1px solid var(--ink)}
.stat{background:#121212;color:white;padding:20px 25px;min-width:0}
.stat .meta{color:#d5d5d5}.stat .caption{color:#ddd;font-size:13px}
.number{font-size:clamp(27px,3vw,43px);line-height:1.3;letter-spacing:-.05em;font-weight:570;margin:3px 0 4px}
.stat:last-child{background:var(--red)}
.stat:last-child :is(.meta,.caption){color:white}
.panel{border-top:1px solid var(--ink);padding-top:14px;min-width:0;margin:26px 0 0}
.fields{align-items:flex-end;gap:12px 16px;margin-top:20px;padding:15px 18px;background:#f5f5f5}
.fields .fields{padding:0}
.fields button[data-save]{margin:0 0 5px;background:none}
label{display:flex;flex-direction:column;gap:5px;min-width:120px;max-width:100%;flex:1}
select,input{text-transform:none;letter-spacing:normal;overflow:hidden;text-overflow:ellipsis;width:100%}
label.wide{flex:1.8;min-width:min(220px,100%)}
.side{min-width:0}
.pairgrid{display:grid;gap:5px;margin:16px 0 12px;align-items:stretch}
.pairgrid button{font:600 clamp(11px,1.1vw,14px) var(--mono);min-height:46px;padding:7px 1px;border:0;white-space:nowrap}
.pairgrid .meta{text-transform:none;font-size:12px;letter-spacing:0;align-self:center;text-align:center}
.pairgrid button:hover,.pairgrid .chosen{outline:2px solid var(--ink);outline-offset:1px;box-shadow:inset 0 0 0 2px white}
.negative{color:var(--red)}
.positive{color:var(--ink)}
.rule{margin:14px 0;border-top:1px solid var(--line)}
.inset,.notice{background:#f5f5f5;padding:14px 17px;margin-top:15px;border-left:3px solid #111}
.bar{height:6px;background:#ebebeb;overflow:hidden;min-width:55px}
.bar i{display:block;height:100%;background:var(--ink)}
.selected .bar i{background:var(--red)}
code,.mono,td{font:13px/1.42 var(--mono)}
code,.mono{overflow-wrap:anywhere}
.scroll{max-width:100%;overflow:auto;max-height:485px;margin:12px 0 4px;scrollbar-color:#999 #f3f3f3}
table{border-collapse:separate;border-spacing:0;width:100%;text-align:right;font-variant-numeric:tabular-nums}
td,th{padding:10px 10px;border-bottom:1px solid #ddd;white-space:nowrap}
td:first-child,th:first-child{text-align:left;padding-left:4px}
th{position:sticky;top:0;background:white;z-index:1}
td.text,th.text{white-space:normal;text-align:left;min-width:164px;font:14px/1.42 var(--sans)}
tr.selected{background:#fff1f2;box-shadow:inset 3px 0 var(--red)}
tr.selected td:first-child{padding-left:10px}
tbody tr:hover{background:#f3f3f3}
.notice{border-color:var(--red);font-size:14px;color:#333;background:#fff3f4}
.legend{display:inline-block;width:12px;height:10px;margin-right:6px}
svg{display:block;width:100%;height:auto}
.chart{margin-top:12px}
.chart text{font:12px var(--mono);fill:#333}
.chart .legend{height:8px;width:25px;vertical-align:middle}
.posegrid{display:grid;gap:4px;margin:16px 0}
.posegrid button{min-width:0;outline-offset:1px;padding:9px 1px;font:13px var(--mono);border:1px solid transparent;background:#f0f0f0}
.posegrid .alias{background:#111;color:white}
.posegrid button.sel{background:var(--red);color:#fff;outline:2px solid var(--red)}
.posegrid button:hover{border-color:var(--red);box-shadow:inset 0 0 0 1px white}
pre{font:16px/1.6 var(--serif);white-space:pre-wrap;overflow-wrap:anywhere}
footer{font-size:13px;color:var(--mid);padding:16px 0 35px;border-top:1px solid var(--line)}
.seedplot{display:grid;align-items:center;grid-template-columns:45px 1fr 82px;gap:7px 12px;margin:20px 0 13px;font:13px var(--mono)}
.seedplot .axis{display:flex;justify-content:space-between;gap:4px;font-size:11px;color:var(--mid)}
.seedplot .rail{height:26px;background:#f4f4f4;position:relative}
.seedplot .rail:before{content:'';position:absolute;left:50%;height:100%;border-left:1px solid #777}
.seedplot i{height:12px;position:absolute;top:7px}
.seedplot .pos{background:var(--ink)}
.seedplot .neg{background:var(--red)}
.seedplot .tie{background:var(--ink);height:6px;width:6px!important;transform:translate(-3px,3px)}
.seedplot .miss{position:absolute;inset:0;background:#eee;text-align:center;line-height:26px;font-size:11px}
.seedplot strong{text-align:right}
.tracks .scroll{max-height:none}
.devpick{display:flex;align-items:center;gap:10px;margin:14px 0 2px}
.devpick .tracknum{font-size:31px;letter-spacing:-.045em;font-weight:600;line-height:1.1}
.mast{background:var(--ink);color:white;display:grid;grid-template-columns:1fr 1.12fr;gap:4%;align-items:center;padding:clamp(21px,3.5vw,50px);border-top:5px solid #e51b2a}
.mast h1{font-size:clamp(45px,4.4vw,65px)}
.mast p{font-size:16px;line-height:1.48;color:#e3e3e3}
.mast .eyebrow{color:#ff7d83}
.mast .caption{font-size:12px;line-height:1.4;color:#dedede}
.mastside{gap:8px}
.mastside svg{max-height:345px}
.mastcopy,.mastside{min-width:0}
.mast a{display:inline-flex;gap:15px;margin-top:20px;padding:12px 17px;background:#cf1421;color:white;font-size:14px;text-decoration:none}
.mast a:hover{background:white;color:var(--red)}
.issue{display:grid;grid-template-columns:1fr 1fr 1fr;gap:clamp(18px,3.3vw,44px);margin-top:34px}
.issue section{padding-top:14px;border-top:2px solid #111;min-width:0}
.issue h2{font:400 28px/1.15 var(--serif);letter-spacing:-.035em;margin:10px 0}
.issue .reading{font:600 clamp(26px,3vw,41px)/1.25 var(--sans);letter-spacing:-.04em;margin:8px 0}
.issue p{font-size:15px;margin:10px 0;color:#373737}
.issue a{display:inline-block;margin-top:5px;font-size:15px}
.inline{display:flex;align-items:center;gap:16px;flex-wrap:wrap}
.trackBar{display:flex;align-items:center;gap:10px;margin-top:10px}
.trackBar>span{width:74px;font-size:13px;color:#333}
.trackBar .bar{flex:1;height:9px;min-width:20px}
.trackBar b{font:600 13px var(--mono)}
.trackBar .bar i{margin-left:auto;background:var(--red)}
.shortcut{display:flex;gap:8px;flex-wrap:wrap;margin:14px 0}
.shortcut button{padding:8px 11px;font-size:13px}
.loss{font-variant-numeric:tabular-nums}
.gapplot{display:grid;grid-template-columns:minmax(62px,auto) minmax(102px,1fr) minmax(60px,auto);gap:7px 10px;align-items:center;margin:16px 0 12px;font:13px var(--mono)}
.gapplot .rail{height:27px;background:#f5f5f5;position:relative}
.gapplot .segment{position:absolute;top:13px;height:1px;background:#888}
.gapplot .dot{width:7px;height:7px;position:absolute;top:10px;transform:translateX(-50%);border-radius:50%;background:#333}
.gapplot .dot.center{background:var(--red);border:1px solid #fff;width:12px;height:12px;top:7px;border-radius:0;transform:translateX(-50%) rotate(45deg)}
.gapplot .value{text-align:right}
.gapplot .axis{display:flex;justify-content:space-between;color:#555;font-size:11px}
.gapplot .axis span:last-child{text-align:right}
.gapplot .zero{position:absolute;height:100%;border-left:1px solid #777}
.gapplot .partial{color:#555}
.chartControls{margin:8px 0;gap:5px;display:flex;flex-wrap:wrap}
.chartControls button{font:12px var(--mono);padding:8px}
@media(max-width:1050px){.mast{grid-template-columns:1fr 1fr;gap:2.8%}.mastside .caption{font-size:11px}.mast h1{font-size:43px}.grid{grid-template-columns:1fr 1fr}.issue h2{font-size:25px}}
@media(max-width:875px){.grid,.tracks,.mast,.issue{grid-template-columns:minmax(0,1fr);gap:0}.mastside{margin-top:20px}.issue{margin-top:6px}.issue section{margin-top:23px}.stat{padding:13px}.nav a{padding:12px 0}.brand{gap:12px}.cards{gap:1px}.stat .meta{font-size:10px}.seedplot{gap:6px;grid-template-columns:39px 1fr 69px}.seedplot .axis{font-size:10px}.fields .wide{min-width:min(240px,100%)}.intro p.muted{font-size:15px}.sub{display:none}}
#jump{display:none} @media(max-width:600px){#jump{display:block;font-weight:600;font-size:16px;min-height:43px;color:var(--red);border-color:#111;margin-bottom:12px}.nav{display:none}.brand{padding:13px 0}.cards{grid-template-columns:1fr}.stat{display:grid;grid-template-columns:minmax(0,1fr) auto;align-items:center}.stat .caption{grid-column:1/-1}.fields{padding:12px;gap:12px}.fields label{min-width:min(125px,100%)}main{padding-top:19px}.pairgrid{gap:4px;overflow:auto;padding:3px}.pairgrid .meta{font-size:10px}.pairgrid button{font-size:10px;min-height:40px}.mark{font-size:22px}.mark svg{width:26px;height:26px}.pill{font-size:10px}.posegrid button{font-size:11px;min-height:35px}.row{gap:8px}.number{font-size:23px}.nav{gap:19px}.mast{padding:22px 17px 18px}.mast h1{font-size:clamp(35px,9.5vw,46px)}.mast p{font-size:15px}.mast .caption{font-size:12px}.intro{margin-bottom:18px}td,code,.mono{font-size:12px}.gapplot{font-size:12px;gap:6px}.gapplot .axis{font-size:10px}h2{font-size:20px}.notice,.inset{padding:12px}.chart text{font-size:14px}}
.nav:has(#n-movement){gap:clamp(14px,1.7vw,31px)}
.bridges{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(65px,1.6fr) minmax(67px,auto);gap:8px 10px;align-items:center;margin:18px 0;font:13px var(--mono)}
.bridges b{text-align:right}
.bridges.placement{max-width:850px;grid-template-columns:minmax(70px,.6fr) minmax(102px,2fr) auto}
.placement .row{font-size:10px;gap:1px}
.placement i{position:absolute;top:7px;width:10px;height:10px;transform:translateX(-50%) rotate(45deg);z-index:1;outline:1px solid white}
.axisline{position:relative;display:block;height:24px;background:#f3f3f3}
.axisline::after{content:'';position:absolute;left:50%;height:100%;border-left:1px solid #777}
.axisline>span{position:absolute;height:10px;top:7px}
.equation{font:600 clamp(14px,1.35vw,20px)/1.4 var(--mono);margin:7px 0;overflow-wrap:anywhere}
.reviewlane{display:flex;align-items:center;gap:18px 32px;flex-wrap:wrap;border-bottom:1px solid var(--ink);margin-top:4px;padding:15px 0 18px}
.reviewlane div{flex:1 1 320px}.reviewlane p{margin:2px 0 0;color:#555;font-size:14px}.reviewlane a{font-weight:700}
@media(max-width:600px){.bridges{grid-template-columns:minmax(75px,1.1fr) minmax(45px,1.3fr) auto;font-size:12px;gap:6px}.reviewlane{gap:12px 19px}.reviewlane a{font-size:14px}}

@media print{body{background:white}.nav,.fields,.links,footer,.pill,button[data-save],.shortcut{display:none}.scroll{max-height:none}.grid,.tracks{display:block}.panel{break-inside:avoid}.mast,.issue section,.stat{break-inside:avoid}*{print-color-adjust:exact}}
</style>
</head>
<body>
<header><div class="wrap">
<div class="brand"><div class="mark">
<svg aria-hidden="true" viewBox="0 0 36 36"><path d="M2 33V4L18 20L34 4V33" fill="none" stroke="#111" stroke-width="4"/><path d="M8 32L18 22L28 32" fill="none" stroke="#bd101d" stroke-width="4"/><circle cx="18" cy="20" r="5" fill="#bd101d"/></svg>
MIRAGE</div><div class="sub">Map Inference and Recovery in Aliased Graph Environments</div>
<span style="margin-left:auto" class="pill">OFFLINE EXPLORER</span></div>
<select id="jump" aria-label="Choose a research view"></select><nav class="nav" id="nav" aria-label="Research views"></nav></div></header>
<div id="history-status" class="wrap note" role="status"></div>
<main id="main" tabindex="-1"><noscript>Open this local snapshot with JavaScript enabled to explore its embedded evidence.</noscript></main>
<footer class="wrap row space"><span>Independent research • Historical records and new runs are evaluated separately.</span>
<button data-go="sources">View embedded sources</button></footer>
<script id="evidence" type="application/json">##MIRAGE_DATA##</script>
<script>
"use strict";
const $=id=>document.getElementById(id),data=JSON.parse($('evidence').textContent);
$('history-status').textContent=data.history_status==='verified'?'Historical archive verified · 502 files':'Preview · historical archive unverified'+(data.missing_history.length?' · Missing '+data.missing_history.join(', '):'');
const unpack=([names,rows])=>rows.map(row=>Object.fromEntries(names.map((n,i)=>[n,row[i]])));
const J=Object.fromEntries(Object.entries(data.review?.tables||{}).map(([k,v])=>[k,unpack(v)]));
const H=Object.fromEntries(Object.entries(data.tables).map(([k,v])=>[k,unpack(v)])),R=unpack(data.results),W=data.worlds;
const e=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const ok=x=>x!=null&&x!==''&&Number.isFinite(+x),num=(x,n=2)=>ok(x)?Number(x).toFixed(n):'—',pct=x=>ok(x)?num(100*x)+'%':'—',sign=(x,n=2)=>ok(x)?(x>0?'+':'')+num(x,n):'—',count=n=>n.toLocaleString('en-US');
const uniq=x=>[...new Set(x)],mean=x=>{const a=x.filter(ok);return a.length?a.reduce((s,v)=>s+(+v),0)/a.length:null};
const group=(rows,key)=>{const d=new Map;for(const r of rows){const k=key(r);if(!d.has(k))d.set(k,[]);d.get(k).push(r)}return d};
const S={};let V={},exportsMap={};
const tabs={overview:'Overview',...(data.review?{movement:'Movement',observability:'Observability'}:{}),replay:'Replay',probes:'Checkpoints',development:'Development',benchmark:'Benchmark',maps:'Worlds',trace:'Fit traces',claims:'Claim ledger',sources:'Sources'};
const defaultPage=data.review||H.replay.length?'overview':'benchmark';
const allowedKeys=new Set('a b m pair teacher h layout seed delay stage window mode contrast track split world study metric family fit pose verdict horizon length shuffle steps'.split(' '));
function readPage(){
 const [name,query]=location.hash.slice(1).split('?');
 const target=Object.hasOwn(tabs,name)?name:defaultPage;
 if(query&&target===name)S[target]=Object.fromEntries([...new URLSearchParams(query)].filter(([k,v])=>allowedKeys.has(k)&&v.length<300));
 return target;
}
function remember(){
 if(location.protocol!=='file:')return;
 const params=new URLSearchParams(Object.entries(V).filter(([k])=>allowedKeys.has(k)));
 const fragment='#'+page+(params.size?'?'+params:'');
 if(location.hash!==fragment){
  try{history.replaceState(null,'',fragment)}catch{/* Some browsers restrict file history. */}
 }
}
let page=readPage();
const intro=(source,title,description)=>`<section class="intro"><div class="row space"><div class="eyebrow">${source}</div>${['sources','overview'].includes(page)?'':'<button class="link reset" data-key="reset">Reset view</button>'}</div><h1>${title}</h1><p class="muted">${description}</p></section>`;
const cards=items=>`<div class="cards">${items.map(([k,v,c])=>`<div class="stat"><div class="meta">${k}</div><div class="number">${v}</div><div class="caption">${c}</div></div>`).join('')}</div>`;
const tag=t=>`<span class="tag">${e(t)}</span>`;
const blank=t=>`<div class="panel muted">${e(t)}</div>`;
const opts=(k,title,items,initial,wide=false)=>{
 const choices=items.map(x=>Array.isArray(x)?x:[x,x]);
 if(!choices.some(([v])=>String(v)===V[k]))V[k]=String(choices.some(([v])=>v===initial)?initial:choices[0]?.[0]??'');
 return `<label class="${wide?'wide':''}">${title}<select data-field="${k}" id="f-${k}">${choices.map(([v,t])=>`<option value="${e(v)}" ${V[k]===String(v)?'selected':''}>${e(t)}</option>`).join('')}</select></label>`;
};
const button=(k,v,t,style='link')=>`<button class="${style}" data-key="${k}" data-value="${e(v)}">${e(t)}</button>`;
const save=(name,rows,label='Export CSV')=>{exportsMap[name]=rows;return `<button data-save="${e(name)}">${label}</button>`};
const table=(cols,rows)=>`<div class="scroll"><table><thead><tr>${cols.map(c=>`<th>${e(c)}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody></table></div>`;
const tr=(cells,selected=false)=>`<tr class="${selected?'selected':''}">${cells.map(c=>`<td>${c}</td>`).join('')}</tr>`;
const bar=(n,max=1)=>`<div class="bar"><i style="width:${Math.max(0,Math.min(100,100*n/(max||1)))}%"></i></div>`;
const panel=(title,content,right='')=>`<section class="panel"><div class="row space"><h2>${title}</h2>${right}</div>${content}</section>`;
const pairKey=r=>JSON.stringify([r.world??r.layout,r.track,r.seed,r.split,r.score_schema??'mirage.legacy.v1']);
const mapSplit='cal91001_weights91002',restartSplit='restarts101x99_91001_91002';
function metricInfo(key,row,historical=false){
 const n=historical?80:row.poses,pairs=row.denominator??(n?3*n:null);
 const metric=key.replace(/^(masked_|support_only_)/,'');
 const variant=key.startsWith('masked_')?'masked_training':key.startsWith('support_only_')?'uniform_support':'primary';
 const definitions={
   accuracy:['active_clone_accuracy','test999','fraction','active_clone_action',ok(row.active)?3*row.active:null],
   fresh_mass:['fixed_pair_mass',mapSplit,'fraction','pose_action',pairs],
   fresh:['fixed_pair_hits',mapSplit,'count','pose_action',pairs],
   pair_rate:['fixed_pair_accuracy',mapSplit,'fraction','pose_action',pairs],
   coverage:['fixed_pair_coverage',mapSplit,'fraction','pose_action',pairs],
   navigation:['navigation_opposite',mapSplit,'fraction','goal',n],
   navigation_all_pairs:['navigation_all_pairs',mapSplit,'fraction','ordered_nonself_pair',row.navigation_pairs],
   next_bits:['next_bits','probe','bits','transition',8192],
   multistep_bits:['multistep_bits','probe','bits','forecast_window',256],
   localization:['localization','probe','fraction','post_burn_in_position',6144],
   active:['active_clone_count','test999','count','fit',1],
   single_train_seconds:['train_seconds','training','s','single_fit',1],
   independent:['independent_bits','probe','bits','transition',8192],
   test:['test_bits','test999','bits','transition',3800]
 };
 const [metric_id,scoring_split,unit,denominator_unit,denominator]=definitions[metric]??[metric,metric.startsWith('pose_complete')?restartSplit:mapSplit,'fraction','pose_action',pairs];
 return {metric_id,variant,score_schema:row.score_schema??'mirage.legacy.v1',split:row.split??(historical?'historical':null),scoring_split,unit,denominator_unit,denominator};
}
function paired(rows,a,b,metric,key=r=>r.arm){
 const refs=new Map(rows.filter(r=>key(r)===b&&ok(r[metric])).map(r=>[pairKey(r),r]));
 return rows.filter(r=>key(r)===a&&ok(r[metric])&&refs.has(pairKey(r))).map(r=>{
  const base=refs.get(pairKey(r)),historical=r.layout!=null&&r.world==null;
  const left=metricInfo(metric,r,historical),right=metricInfo(metric,base,historical);
  return {...left,denominator:left.denominator===right.denominator?left.denominator:null,left_denominator:left.denominator,right_denominator:right.denominator,left_updates:r.updates,right_updates:base.updates,world:r.world??r.layout,track:r.track,seed:r.seed,comparison:a,reference:b,metric,left:+r[metric],right:+base[metric],difference:r[metric]-base[metric],left_hash:r.sha256,right_hash:base.sha256}
 });
}
const fullLabel=(k,v)=>k+' · '+v;
const labelMap=Object.fromEntries(H.rules.map(r=>[r.Code,r['Budget rule']]));
const layouts={original:'Original',shuffled:'Shuffled',partition:'Partition',strip:'Strip',ring:'Ring'};
const measures={accuracy:'Active recovery',fresh_mass:'Correct mass',fresh:'Correct of 240',independent:'Probe loss',test:'Test loss',active:'Active clones'};
const isLoss=m=>m.includes('bits')||['independent','test'].includes(m);
const isRate=m=>['accuracy','fresh_mass','localization','navigation','coverage','pair_rate','pose_complete_mass','pose_complete_accuracy','fixed_pair_ceiling','navigation_all_pairs','masked_localization'].includes(m);
const fmt=(v,m)=>isRate(m)?pct(v):num(v,isLoss(m)?5:2);
const units=m=>isRate(m)?'pp':isLoss(m)?'bits':m==='single_train_seconds'?'s':'count';
const scale=(x,m)=>ok(x)?x*(isRate(m)?100:1):null;
const delta=(x,m)=>sign(scale(x,m),isLoss(m)?5:2);

function findings(){
 const byTrack=['symbolic','visual'].map(track=>{
  const group=J.reversals.filter(r=>r.track===track&&r.horizon===65&&r.metric==='bits');
  const score=k=>mean(group.map(r=>r[k]));
  const restored=h=>J.summary.find(r=>r.track===track&&r.horizon===h&&r.metric==='bits'&&r.contrast==='restore').mean;
  return {track,free:score('free'),shared:score('shared'),absolute:score('shared_vs_free_logit'),early:restored(65),later:restored(200)};
 });
 const compare=(label,key)=>tr([label,...byTrack.map(r=>`<span class="${r[key]<0?'negative':''}">${sign(r[key],2)}</span>`)]);
 const h4=J.known_image_placement.filter(r=>r.horizon===4);
 const exact=k=>pct(mean(h4.map(r=>r[k])));
 return `<section class="reviewlane"><div><b>12 development layouts</b><p>Fixed experiments · separate from the campaign</p></div><a href="#movement">Movement sweep ↗</a><a href="#observability">Known dynamics ↗</a></section>
 <div class="issue">
 <section><div class="index">Rescaling &nbsp; / &nbsp; 65 updates</div><h2>Which baseline?</h2>
 ${table(['Gain · mbit','Symbols','Visual'],[compare('Free','free'),compare('Shared','shared'),compare('Shared vs free logits','absolute')])}
 <p>The first two rows compare rescaling with ordinary logits under each rule. The last holds the reference at free logits.</p><a href="#movement?contrast=absolute">Compare the baselines ↗</a></section>
 <section><div class="index">Local restoration &nbsp; / &nbsp; Two readings</div><h2>Does timing matter?</h2>
 ${table(['Gain · mbit','Symbols','Visual'],[compare('65 updates','early'),compare('200 updates','later')])}
 <p>Restore each row’s ordinary movement after rescaling. Both panels report reductions in prediction loss against their respective references, in thousandths of a bit per prediction.</p><a href="#movement?contrast=restore&horizon=200">Inspect restoration ↗</a></section>
 <section><div class="index">Known map &nbsp; / &nbsp; Four actions</div><h2>How much is visible?</h2>
 ${table(['Observation','Pose accuracy'],[['Symbols','symbolic_accuracy'],['Visual codes','visual_accuracy'],['Relabeled frames','shuffled_mean']].map(([label,k])=>tr([label,exact(k)])))}
 <p>Average over all 81 action sequences. Artificial relabeling keeps identical images together. This observer already knows the dynamics.</p><a href="#observability?steps=4&shuffle=images">Inspect the control ↗</a></section></div>`;
}

function overview(){
 const rows=paired(H.replay,'RRR','DDD','accuracy');
 const worlds=uniq(rows.map(r=>r.world)).length,seeds=uniq(rows.map(r=>r.seed)).length;
 const dev=data.development.summaries;
 const heading=intro('MIRAGE  /  Research index','Learning maps under aliasing','Inspect a replay intervention, then compare the paired development runs. Every comparison below uses only the measurements embedded here.');
 const to=(target,label)=>`<a href="#${target}">${e(label)} <span aria-hidden="true">↗</span></a>`;
 const slope=()=>{
  const average=side=>mean(rows.map(r=>r[side]))*100;
  const x1=111,x2=378,y=v=>278-(v-floor)/(100-floor)*209;
  const floor=Math.min(90,Math.max(0,10*Math.floor(Math.min(...rows.flatMap(q=>[q.left,q.right]))*10)-10));
  const stamps=[floor,(100+floor)/2,100];
  return `<svg viewBox="0 0 490 323" role="img" aria-label="Mean active recovery moves from ${num(average('right'))}% in replay to ${num(average('left'))}% in the live condition across ${rows.length} pairs">
   <g font-family="Helvetica,Arial,sans-serif" font-size="17" text-anchor="middle" fill="white" font-weight="600"><text x="${x1}" y="22">Replay</text><text x="${x2}" y="22">Live</text></g>
   <g font-family="monospace" fill="#bbb" font-size="14">${stamps.map(v=>`<line x1="58" x2="437" y1="${y(v)}" y2="${y(v)}" stroke="#555" stroke-dasharray="3 4"/><text x="52" y="${y(v)+5}" text-anchor="end">${v}%</text>`).join('')}</g>
   ${rows.map(r=>`<g stroke="#ddd" stroke-width="1.25" opacity="0.62"><title>${e(r.world)}, seed ${e(r.seed)} · ${pct(r.right)} → ${pct(r.left)}</title><path d="M${x1},${y(100*r.right)} L${x2},${y(100*r.left)}"/><circle cx="${x1}" cy="${y(100*r.right)}" r="2" fill="#fff"/><circle cx="${x2}" cy="${y(100*r.left)}" r="2" fill="#fff"/></g>`).join('')}
   <line x1="${x1}" y1="${y(average('right'))}" x2="${x2}" y2="${y(average('left'))}" stroke="#ff3d47" stroke-width="5"/>
   ${[['right',x1],['left',x2]].map(([key,x])=>`<circle cx="${x}" cy="${y(average(key))}" r="7" fill="#ff3d47" stroke="white" stroke-width="2"/><text x="${x}" y="46" font-size="21" font-weight="600" font-family="monospace" fill="#ff8088" text-anchor="middle">${num(average(key))}%</text>`).join('')}
   <text x="245" y="311" font-family="monospace" text-anchor="middle" fill="#ddd" font-size="15">Active recovery (%)</text>
  </svg>`;
 };
 const feature=rows.length?`<div class="mast"><div class="mastcopy"><div class="eyebrow">REMAP &nbsp; / &nbsp; Historical experiment</div><h1>${delta(mean(rows.map(r=>r.difference)),'accuracy')} pp<br>with live updates</h1><p>Computing each row’s movement on the current model yielded higher active recovery than replaying a donor’s distances in ${rows.filter(r=>r.left>r.right).length} of ${rows.length} paired fits. The difference is in percentage points (pp).</p>${to('replay','Inspect the paired fits')}</div><div class="mastside">${slope()}<p class="caption">Each thin line represents one layout and seed. The thick red line connects the means. The ${worlds} layouts share the same ${seeds} action streams.</p></div></div>`:heading;
 const measure=(contrast,label)=>{
   const both=dev.filter(r=>r.contrast===contrast);
   return `<section><div class="index">Development &nbsp; / &nbsp; Correct mass</div><h2>${label}</h2>${both.map(r=>{
      const value=r.mean_difference;
      return `<div class="trackBar"><span>${r.track==='symbolic'?'Symbolic':'Visual'}</span><div class="bar" role="presentation">${ok(value)?`<i style="margin-left:${value<0?50+50*value:50}%;width:${50*Math.abs(value)}%;background:${value<0?'var(--red)':'var(--ink)'}"></i>`:''}</div><b>${ok(value)?delta(value,'fresh_mass')+' pp':'Withheld'}</b></div>`;
    }).join('')}<p>Mean change from logits at step 2,000. The centered scale spans ±100 percentage points. Each track requires all five seeds.</p><a href="#development" data-contrast="${e(contrast)}">Compare the seeds ↗</a></section>`;
 };
 return feature+(data.review?findings():'')+`<div class="issue">${measure('Signed roots versus logits','Signed roots under Adam')}${measure('Post-Adam versus logits','Rescaling after Adam')}<section><div class="index">Snapshot &nbsp; / &nbsp; Coverage</div><h2>${count(R.length)} study records</h2><p>${count(uniq(R.map(pairKey)).length)} combinations of world, track and seed. ${count(R.filter(r=>r.reused_from).length)} records reuse a result. ${count(R.filter(r=>r.status==='numerical_failure').length)} numerical failures.</p>${to('sources','Read the inventory')}</section></div>
 <p class="notice" style="max-width:none">Active recovery uses each fit’s active clones. Correct mass averages probability on the true successor over all 240 pose–action pairs of one development room. Do not pool these outcomes. A training seed is not an independent layout.</p>
 <div class="inline" style="margin-top:22px">${to('probes','Change a checkpoint')}${to('maps','Explore a world')}${to('trace','Trace a fit')}${to('claims','Audit the claims')}</div>`;
}
function rangeText(vals,m){
 const low=Math.min(...vals),high=Math.max(...vals);
 return vals.length?delta(low,m)+' to '+delta(high,m)+' '+units(m):'—';
}
function blocks(p,key){
 const grouped=group(p,r=>r[key]);
 return [...grouped].map(([level,rows])=>({
   dimension:key,omitted:level,condition:rows[0].comparison,reference:rows[0].reference,metric:rows[0].metric,
   pairs_omitted:rows.length,mean_omitted_group:mean(rows.map(r=>r.difference)),
   remaining_mean:mean(p.filter(r=>r[key]!==level).map(r=>r.difference))
 }));
}
function layoutPanel(p,m){
 const byWorld=group(p,r=>r.world),bySeed=group(p,r=>r.seed);
 const width=Math.max(...p.map(r=>Math.abs(r.difference)))||1;
 const X=d=>50+46*d/width;
 const rows=[...byWorld].map(([k,items])=>{
  const values=items.map(r=>r.difference),lo=X(Math.min(...values)),hi=X(Math.max(...values)),av=mean(values);
  return `<span>${e(layouts[k]||k)}</span><div class="rail"><span class="zero" style="left:50%"></span><span class="segment" style="left:${lo}%;width:${hi-lo}%"></span>${items.map(r=>`<span class="dot" style="left:${X(r.difference)}%" title="Seed ${e(r.seed)} · ${delta(r.difference,m)}"></span>`).join('')}<span class="dot center" style="left:${X(av)}%"></span></div><span class="value">${delta(av,m)}</span>`;
 }).join('');
 const worldOmit=blocks(p,'world'),seedOmit=blocks(p,'seed');
 const axis=sign(scale(width,m),isLoss(m)?3:1).replace('+','');
 const balanced=p.length===byWorld.size*bySeed.size&&[...byWorld.values()].every(g=>uniq(g.map(r=>r.seed)).length===bySeed.size);
 const ranges=balanced?table(['Omit one','Range of remaining means'],[['Layout',worldOmit],['Seed',seedOmit]].map(([name,rows])=>tr([name,rangeText(rows.map(r=>r.remaining_mean).filter(ok),m)]))):blank('The layout and seed grid is incomplete. Stability ranges are withheld.');
 return panel('Sensitivity across layouts',`<p class="note">Black dots show individual seeds. The red diamond marks each layout mean. Overlapping seeds can share a position.</p>
   <div class="gapplot"><span>Layout</span><div class="axis"><span>−${axis}</span><span>0</span><span>+${axis}</span></div><span class="value">Δ ${units(m)}</span>${rows}</div>
   ${ranges}<p class="note">The ranges omit each entire layout or shared seed in turn. They measure sensitivity to those choices, not population uncertainty.</p>`,balanced?save('replay-omissions',worldOmit.concat(seedOmit),'Export omissions'):'');
}
function heat(x,cap,m){
 const ratio=Math.min(1,Math.abs(x)/(cap||1)),better=x*(isLoss(m)?-1:1)>0;
 const c=(better?[12,12,12]:[166,9,26]).map(v=>Math.round(246*(1-ratio)+v*ratio));
 const luma=c.map(v=>v/255).map(v=>v<=.04045?v/12.92:((v+.055)/1.055)**2.4);
 return `background:rgb(${c.join(',')});color:${.2126*luma[0]+.7152*luma[1]+.0722*luma[2]>.179?'#000':'#fff'}`;
}

function replay(){
 const head=intro('Historical audit &nbsp; / &nbsp; REMAP','Where should probability move?','Compare two rules for allocating movement across transition rows. Each cell pairs fits from the same layout and training seed.');
 if(!H.replay.length)return head+blank('Replay records were not included in this snapshot.');
 const rows=H.replay,arms=uniq(rows.map(r=>r.arm)),choices=arms.map(k=>[k,fullLabel(k,labelMap[k]||k)]);
 const fields=`<div class="fields">${opts('a','Comparison',choices,'RRR',true)}${opts('b','Reference',choices,'DDD',true)}${opts('m','Outcome',Object.entries(measures),'accuracy')}</div>`;
 const m=V.m,a=V.a,b=V.b,p=paired(rows,a,b,m),diffs=p.map(x=>x.difference);
 if(!p.length)return head+fields+blank('No pairs contain both requested measurements.');
 const av=mean(diffs),cap=Math.max(...diffs.map(Math.abs)),up=diffs.filter(x=>x>1e-12).length,down=diffs.filter(x=>x< -1e-12).length;
 const top=cards([[e(b)+' · reference',fmt(mean(p.map(x=>x.right)),m),e(labelMap[b])],[e(a)+' · comparison',fmt(mean(p.map(x=>x.left)),m),e(labelMap[a])],['Mean paired difference',delta(av,m)+' '+units(m),`${up} above · ${down} below · ${p.length-up-down} tied`]]);
 const seeds=uniq(p.map(x=>x.seed)).sort(),names=uniq(p.map(x=>x.world));
 const idx=+(V.pair??0);const q=p[idx]??p[0];
 const matrix=`<div class="pairgrid" style="grid-template-columns:1.5fr repeat(${seeds.length},minmax(37px,1fr))"><span></span>${seeds.map(s=>`<span class="meta">Seed ${e(s)}</span>`).join('')}${names.map(w=>`<span class="meta" style="text-align:left">${e(layouts[w]||w)}</span>`+seeds.map(s=>{
  const i=p.findIndex(x=>x.world===w&&s===x.seed);if(i===-1)return '<span>—</span>';
  const d=p[i].difference;
  return `<button data-key="pair" data-value="${i}" aria-label="${e(w)}, seed ${e(s)}, ${delta(d,m)} ${units(m)}" style="${heat(d,cap,m)};font-size:${isLoss(m)?'11px':''}" class="${p[i]===q?'chosen':''}">${isLoss(m)?sign(d,3):delta(d,m)}</button>`;
 }).join('')).join('')}</div>`;
 const cases=[['RRR','DDD','Live'],['coherent','DDD','Joint assignment'],['posterior','DDD','Identity'],['Dlate','DDD','32-step lag'],['RRD','RRR','Adam history'],['self','RRR','Self-playback']];
 const buttons=cases.filter(([x,y])=>arms.includes(x)&&arms.includes(y)).map(([x,y,t])=>button('case',x+','+y,t,a===x&&b===y?'active':'')).join('');
 const detail=`<div class="inset"><div class="row space"><strong>${e(layouts[q.world]||q.world)} · seed ${e(q.seed)}</strong>${tag(delta(q.difference,m)+' '+units(m))}</div><p class="note">${e(a)} &nbsp; ${fmt(q.left,m)} &nbsp; − &nbsp; ${e(b)} &nbsp; ${fmt(q.right,m)}</p><details class="note"><summary>Final matrix SHA-256 hashes</summary><code>${e(q.left_hash)}<br>${e(q.right_hash)}</code></details></div>`;
 const policies=arms.map(k=>({k,v:mean(rows.filter(r=>r.arm===k).map(r=>r[m]))})).filter(x=>ok(x.v)).sort((x,y)=>(isLoss(m)?1:-1)*(x.v-y.v));
 const max=Math.max(...policies.map(x=>x.v));
 const ranking=`<p class="note">Select a rule to compare it with ${e(b)}. Ranked by mean ${e(measures[m].toLowerCase())}.</p>`+table(['Arm','Mean','Relative scale'],policies.map(t=>tr([button('a',t.k,t.k),fmt(t.v,m),bar(t.v,max)],t.k===a)));
 const miss=H.movement.find(r=>r.arm===a);
 return head+top+fields+`<div class="shortcut">${buttons}</div><div class="grid"><div>${panel('Paired differences',`<div class="note">${e(a)} minus ${e(b)} (${units(m)}). Select a cell to inspect a pair.</div>${matrix}<div class="row space caption"><span><span class="legend" style="background:#b3101e"></span>${isLoss(m)?'Higher loss':'Lower value'}</span><span>Scale ±${num(scale(cap,m),isLoss(m)?5:2)} ${units(m)}</span><span><span class="legend" style="background:#111"></span>${isLoss(m)?'Lower loss':'Higher value'}</span></div>${detail}`,save('matched-replay',p))}
 ${layoutPanel(p,m)}${panel('How to read a rule',`<p class="note">D selects a donor input. R selects a recipient input. The three positions represent probability table, gradient and prior Adam moments, in that order.</p>${miss?`<p class="note">${e(a)} missed ${count(+miss.misses)} row requests. Mean relative movement error was ${num(+miss.mean_error*100,5)}%.</p>`:''}`)}</div><div>${panel('All budget rules',ranking,tag(policies.length+' arms'))}</div></div>
 <p class="note">Historical means weight each paired layout and seed equally. Shared training walks and reused layouts limit generalization. The active-clone denominator varies by learner. Correct mass uses a fixed 240 pose–action pairs.</p>`;
}

function lineChart(series,chosen,axis='Training update →'){
 const points=series.flatMap(s=>s.points).filter(p=>ok(p[0])&&ok(p[1]));
 if(!points.length)return blank('No finite measurements.');
 const xs=points.map(p=>+p[0]),ys=points.map(p=>+p[1]),xmin=Math.min(...xs),xmax=Math.max(...xs);
 const lo=Math.min(...ys),hi=Math.max(...ys),span=hi-lo||Math.max(.01,Math.abs(lo)*.1);
 const X=x=>94+418*(x-xmin)/(xmax-xmin||1),Y=y=>203-173*(y-lo)/span;
 const dashes=['','8 4','2 3','12 3 3 3'];
 const sample=x=>+x.toPrecision(4);
 const marks=(s,i)=>{
  const pts=s.points.filter(p=>ok(p[0])&&ok(p[1]));
  const one=(x,y)=>`<circle cx="${X(x)}" cy="${Y(y)}" r="${+chosen===+x?5:3.4}" stroke="${s.color}" stroke-width="2" fill="${i>=2?'#fff':s.color}"><title>${e(s.name)} at step ${e(x)} · ${e(y)}</title></circle>`;
  return `<polyline points="${pts.map(([x,y])=>[X(x),Y(y)].join(',')).join(' ')}" fill="none" stroke="${s.color}" stroke-width="2.4" stroke-dasharray="${dashes[i]}"/>`+(pts.length<90?pts.map(([x,y])=>one(x,y)).join(''):'');
 };
 const spark=`<div class="chart"><svg viewBox="0 0 550 244" role="img" aria-label="${e(series.map(s=>s.name).join(', '))} by step. Values from ${sample(lo)} to ${sample(hi)}.">
 ${[0,.25,.5,.75,1].map(q=>`<line x1="94" x2="512" y1="${Y(lo+q*span)}" y2="${Y(lo+q*span)}" stroke="#ddd"/><text text-anchor="end" x="84" y="${Y(lo+q*span)+4}">${sample(lo+q*span)}</text>`).join('')}
 ${[xmin,Math.round((xmin+xmax)/2),xmax].filter((v,i,z)=>z.indexOf(v)===i).map(t=>`<text x="${X(t)}" text-anchor="middle" y="229">${t}</text>`).join('')}
 ${lo<0&&hi>0?`<line x1="94" y1="${Y(0)}" x2="512" y2="${Y(0)}" stroke="#111"/>`:''}
 ${ok(chosen)?`<line x1="${X(chosen)}" y1="20" x2="${X(chosen)}" y2="209" stroke="#777"/><text text-anchor="middle" x="${X(chosen)}" y="14">${e(chosen)}</text>`:''}
 ${series.map(marks).join('')}</svg></div>`;
 const key=series.length===1?`<span><i class="legend" style="background:${series[0].color};height:3px"></i>${e(series[0].name)}</span>`:series.map((s,i)=>`<span><svg class="legend" viewBox="0 0 32 10" aria-hidden="true"><path stroke="${s.color}" d="M0,5 H32" stroke-width="2.6" stroke-dasharray="${dashes[i]}"/><circle cx="16" cy="5" r="3.5" fill="${i>=2?'white':s.color}" stroke="${s.color}" stroke-width="2"/></svg>${e(s.name)}</span>`).join('');
 return spark+`<div class="row caption">${key}<span style="margin-left:auto">${e(axis)}</span></div>`;
}

function probes(){
 const head=intro('Historical audit &nbsp; / &nbsp; SPLICE','Same state, different updates','At a common checkpoint, switch which rows receive movement and which direction they take. Gains compare each intervention with making no update.');
 const P=H.probes;
 if(!P.length)return head+blank('No checkpoint observations in this snapshot.');
 const fields=`<div class="fields">${opts('teacher','Teacher',[['L','Logits'],['R','Signed roots']])}${opts('h','Proposal',[['warm','Warm history'],['reset','Reset moments'],['native','Native chord'],['tangent','Tangent']])}${opts('layout','Layout',[['*','All layouts'],...uniq(P.map(r=>r.layout))])}${opts('seed','Seed',[['*','All seeds'],...uniq(P.map(r=>r.seed))])}${opts('delay','Evaluation',V.h==='warm'?[['now','Immediate'],['later','After 16 steps']]:[['now','Immediate']])}</div>`;
 const f=P.filter(r=>r.teacher===V.teacher&&r.history===V.h&&(V.layout==='*'||r.layout===V.layout)&&(V.seed==='*'||r.seed===V.seed));
 if(!f.length)return head+fields+blank('No matching probes.');
 const delayed=V.delay==='later',base=delayed?'after16_none':'no_update',end=delayed?'after16':'post';
 const stages=uniq(f.map(r=>r.t)).sort((a,b)=>a-b);
 const codes=['LL','LR','RL','RR'],colors=['#111','#bd101d','#111','#bd101d'];
 const byStep=stages.map(t=>{
  const entry={step:+t};
  for(const k of codes)entry[k]=mean(f.filter(r=>r.t===t&&r.A+r.D===k&&ok(r[base])&&ok(r[end])).map(r=>(r[base]-r[end])*1e6));
  return entry;
 });
 const view=opts('window','Visible updates',[['all','All checkpoints'],['late','200 onward'],['early','First 200']]);
 const mode=opts('mode','Chart value',[['raw','Gain over no update'],['relative','Change from LL']],undefined,true);
 const visible=byStep.filter(r=>V.window==='all'||(V.window==='late'?r.step>=200:r.step<=200));
 if(!visible.length)return head+fields+`<div class="fields">${view}${mode}</div>`+blank('No observations in this time window.');
 const stage=opts('stage','Inspect update',visible.map(r=>String(r.step)),'200'),row=visible.find(r=>r.step===+V.stage);
 const shown=visible.map(r=>Object.fromEntries([['step',r.step],...codes.map(k=>[k,V.mode==='raw'?r[k]:ok(r[k])&&ok(r.LL)?r[k]-r.LL:null])]));
 const chartExport=shown.map(row=>({teacher:V.teacher,history:V.h,layout:V.layout,seed:V.seed,horizon:V.delay,unit:'microbits',basis:V.mode==='relative'?'LL':'no update',...row}));
 const basis=V.mode==='relative'?'Change from LL':'Probe gain';
 const {LL,LR,RL,RR}=row;
 const effects=[((RL-LL)+(RR-LR))/2,((LR-LL)+(RR-RL))/2,RR-RL-LR+LL];
 const complete=codes.every(k=>ok(row[k]));
 const chart=lineChart(codes.map((name,i)=>({name,color:colors[i],points:shown.map(r=>[r.step,r[name]])})),V.stage);
 const local=`<p class="note">Gains are relative to no update. The first letter controls allocation. The second controls direction. L uses logits and R uses roots.</p>`+
 table(['Gain · µbits','Logit direction','Root direction'],[tr(['Logits',num(LL,3),num(LR,3)]),tr(['Roots',num(RL,3),num(RR,3)])])+
 (complete?table(['Factorial contrast','Gain (µbits)'],['Allocation','Direction','Interaction'].map((label,i)=>tr([label,sign(effects[i],3)]))):blank('Missing factorial cells.'))+`<p class="note">Each main effect averages the switch over both levels of the other factor. Positive means lower loss.</p>`;
 const policies=H.policies.filter(r=>r.metric==='accuracy');
 const mech=H.mechanism;
 return head+fields+`<div class="grid"><div>${panel(basis+' · microbits per prediction',`<div class="fields">${view}${mode}</div>`+chart+`<div class="chartControls"  aria-label="Inspect checkpoint">${visible.map(r=>button('stage',r.step,r.step,+V.stage===r.step?'active':'')).join('')}</div><p class="note">${V.mode==='raw'?'Gains subtract the selected loss from loss without an update.':'The chart subtracts LL gain from each gain. Positive values beat LL. The table retains the original gains.'} Select an update to inspect the factorial table. Checkpoints reuse the same fits. Lines connect sampled steps.</p><div class="inline">${save('checkpoint-probes',f,'Raw probes · all steps')}</div>`,save('checkpoint-window',chartExport,'Chart data'))}</div><div>${panel('Factorial comparison',local,stage)}</div></div>`+
 (policies.length?panel('Repeated policies',`<p class="note">Separate full training runs at update 2,000. Percentages show historical active recovery over all five layouts and seeds. Contrasts use percentage points. Probe filters do not affect these results.</p>`+table(['Moment treatment','LL','LR','RL','RR','Allocation','Direction','Interaction'],policies.map(r=>tr([r.memory==='positive'?'Positive roots':'Reflected moment',...codes.map(k=>pct(r[k])),...['allocation','direction','interaction'].map(k=>sign(100*r[k]))]))),save('policies',H.policies)):'')+
 (mech.length?panel('Original room · movement and sign controls',`<p class="note">${mech.length} condition means from completed fits. The attempt log also retains failed prefixes.</p>`+table(['Rule','Recovery','Correct mass','Cumulative TV','Crossings','Stored flips'],mech.map(r=>tr([e(r.arm),pct(r.successor_accuracy),pct(r.fresh_mass),num(r.tv,4),num(r.cross,1),num(r.stored_flips,1)]))),save('attempts',H.attempts,'Export attempt log')):'');
}
function development(){
 const {room,pairs,summaries,exchange}=data.development;
 const header=intro('Development &nbsp; / &nbsp; '+e(room),'How stable is the effect across seeds?','One 80-pose room, two observation tracks, five training seeds. Each comparison measures the change in probability mass on the correct successor across 240 pose–action pairs after 2,000 updates.');
 const tracks=[['symbolic','Oracle symbols'],['visual','Visual codes']];
 const choices=summaries.filter(r=>r.track==='symbolic').map(r=>r.contrast);
 const choose=opts('contrast','Paired comparison',choices,choices[0],true);
 const selection=pairs.filter(r=>r.contrast===V.contrast);
 const selected=summaries.filter(r=>r.contrast===V.contrast);
 const magnitude=Math.max(0,...selection.filter(r=>ok(r.difference)).map(r=>Math.abs(r.difference)*100));
 const extent=magnitude<=1?1:Math.ceil(magnitude/5)*5;
 const points=x=>ok(x)?sign(x*100,3):'—';
 const mass=x=>ok(x)?num(x*100,3)+'%':'—';
 const controls=`<div class="fields">${choose}${save('seed-pairs',selection,'Export 10 pairs')}</div>`;
 const directions=`<p class="note"><code>${e(selected[0].comparison)}</code> minus <code>${e(selected[0].reference)}</code> in percentage points (pp). Black extends right for more correct mass. Red extends left for less. The mean requires all five paired seeds on that track. A dash indicates unavailable data.</p>`;
 const charts=tracks.map(([track,label])=>{
  const stats=selected.find(r=>r.track===track),rows=selection.filter(r=>r.track===track);
  const score=ok(stats.mean_difference)?points(stats.mean_difference)+' pp':'Withheld';
  const drops=rows.map(r=>({...metricInfo('fresh_mass',r),world:room,track,contrast:V.contrast,omitted_seed:r.seed,remaining_mean:stats.seeds===5?mean(rows.filter(q=>q.seed!==r.seed).map(q=>q.difference)):null}));
  const stability=stats.seeds===5?`<p class="note">Omitting one seed at a time gives means from ${rangeText(drops.map(r=>r.remaining_mean),'fresh_mass')}. This range describes sensitivity within the room.</p>${save(track+'-seed-omissions',drops,'Export omissions')}`:'';
  const plot=rows.map(r=>{
   const v=scale(r.difference,'fresh_mass');
   const width=50*Math.abs(v)/extent;
   const mark=ok(v)?`<i class="${v>0?'pos':v<0?'neg':'tie'}" style="left:${v<0?50-width:50}%;width:${width}%"></i>`:'<span class="miss">Unpaired</span>';
   return `<span>${r.seed}</span><div class="rail" aria-hidden="true">${mark}</div><strong class="${v>0?'positive':v<0?'negative':''}">${points(r.difference)}</strong>`;
  }).join('');
  const bars=`<div class="seedplot"><span>Seed</span><span class="axis"><span>−${extent}</span><span>0</span><span>+${extent}</span></span><strong>Δ pp</strong>${plot}</div>`;
  const entry=(value,status)=>ok(value)?mass(value):e(status.replaceAll('_',' '));
  const sheet=table(['Seed','Comparison','Reference','Δ pp'],rows.map(r=>tr([r.seed,entry(r.comparison_mass,r.comparison_status),entry(r.reference_mass,r.reference_status),points(r.difference)])));
  return panel(label,`<div class="devpick"><span class="tracknum">${score}</span><span class="caption">five-seed mean</span></div>${bars}${stability}<details><summary class="note">Inspect paired scores and missing outcomes</summary>${sheet}</details>`,tag(stats.seeds+' / 5 paired'));
 }).join('');
 const summary=table(['Contrast','Symbolic · pp','Seeds','Visual · pp','Seeds'],choices.map(label=>{
  const both=tracks.flatMap(([track])=>{
   const q=summaries.find(r=>r.track===track&&r.contrast===label);
   return [points(q.mean_difference),q.seeds+'/5'];
  });
  return tr([button('contrast',label,label),...both],V.contrast===label);
 }));
 const matrix=panel('All comparisons',`<p class="note">Select a contrast to update the seed plots. Direction changes hold the allocation rule fixed. Allocation changes hold the direction rule fixed. These repeated policies share a starting point and can diverge over training.</p>${summary}`,save('five-seed-means',summaries));
 const counts=tracks.map(([track,label])=>{
  const reports=exchange.filter(r=>r.track===track&&ok(r.estimated));
  const sum=k=>reports.length?reports.reduce((n,r)=>n+r[k],0):'—';
  return tr([e(label),reports.length+'/5',sum('estimated'),sum('no_candidates'),sum('no_feasible_swap'),sum('equal_budgets'),(5-reports.length)*24]);
 });
 const support=panel('Which exchanges were possible?',`<p class="note">Each seed schedules 24 tests across two teachers, six checkpoints and two pairing rules. Only tests that move mass provide an effect estimate. The remaining columns distinguish unavailable swaps from unreported rows. These counts measure support and do not represent independent replicates.</p>`+
 table(['Track','Seeds reported','Estimated','No candidates','No feasible swap','Equal budgets','Unreported'],counts),save('exchange-support',exchange,'Export seed counts'));
 return header+controls+directions+`<div class="tracks">${charts}</div>`+
 `<p class="notice" style="max-width:none">These are development checks. Both tracks use the same room and action sequence for each seed, but visual coding can split or merge symbols. The five seeds describe this room only. Held-out performance remains a separate question.</p>`+matrix+support;
}
function benchmark(){
 const title=intro('MIRAGE &nbsp; / &nbsp; Campaign snapshot','Compare recorded fits','Filter by observation track and split before comparing learners. All summaries use only the results embedded in this file.');
 if(!R.length)return title+blank('No new fits are attached. The historical audit is available independently when its files were included.');
 const measures={fresh_mass:'Correct mass',accuracy:'Active recovery',next_bits:'Next loss',multistep_bits:'Multi-step loss',localization:'Localization',pair_rate:'Fixed-pair accuracy',coverage:'Decoded coverage',navigation:'Navigation',active:'Active clones',single_train_seconds:'Single fit training (s)',navigation_all_pairs:'All-pairs navigation',fixed_pair_ceiling:'Fixed-pair ceiling',pose_complete_accuracy:'Complete-bank accuracy',pose_complete_mass:'Complete-bank mass',masked_next_bits:'Masked next loss · probe',masked_multistep_bits:'Masked multi-step loss · probe',support_only_next_bits:'Support-only loss · probe',support_only_multistep_bits:'Support-only multi-step loss · probe',masked_localization:'Masked localization'};
 let rows=R.map(r=>({...r,pair_rate:ok(r.fresh)&&r.denominator>0?r.fresh/r.denominator:null,single_train_seconds:!r.reused_from&&r.study!=='local'&&r.timing_scope==='single'?r.train_seconds:null}));
 const filter=(k,t,all=true)=>{
  const values=uniq(rows.map(r=>r[k]).filter(v=>v!=null));
  if(!values.length)return '';
  const field=opts(k,t,[...(all?[['*','All']]:[]),...values]);
  if(V[k]!=='*')rows=rows.filter(r=>String(r[k])===V[k]);
  return field;
 };
 const filters=filter('track','Track',false)+filter('split','Split',false)+filter('world','World')+filter('seed','Seed')+filter('study','Study');
 const measured=rows.filter(r=>r.status==='complete'),fails=rows.filter(r=>r.status==='numerical_failure');
 const choices=Object.entries(measures).filter(([k])=>measured.some(r=>ok(r[k])));
 const fields='<div class="fields">'+filters+(choices.length?opts('metric','Outcome',choices,'fresh_mass'):'')+'</div>';
 if(!choices.length)return title+fields+panel('No scored outcomes',`<p class="note">${rows.length} records, ${fails.length} numerical failures. Local checkpoint groups have no endpoint scores. Raw clocks remain in the export.</p>`,save('selected-fits',rows,'Export all selected fits'));
 const m=V.metric;
 const top=cards([['Records in selection',count(rows.length),count(uniq(rows.map(r=>r.world)).length)+' distinct worlds'],['Completed records',count(measured.length),count(fails.length)+' numerical failures'],['With this outcome',count(measured.filter(r=>ok(r[m])).length),measures[m]]]);
 const name=r=>(r.study?String(r.study)+' / ':'')+r.arm;
 const ranking=[...group(rows,name)].map(([key,run])=>{
  const a=run.filter(r=>r.status==='complete'&&ok(r[m]));
  return {condition:key,records:run.length,measured:a.length,mean:mean(a.map(r=>r[m])),numerical_failures:run.filter(r=>r.status==='numerical_failure').length}
 }).sort((x,y)=>!ok(x.mean)?!ok(y.mean)?0:1:!ok(y.mean)?-1:(isLoss(m)||m==='single_train_seconds'?1:-1)*(x.mean-y.mean));
 const names=ranking.filter(r=>r.measured).map(r=>r.condition);
 const compare=opts('a','Comparison',names,'prospective / post',true);
 const eligible=new Set(measured.filter(r=>name(r)===V.a&&ok(r[m])).map(pairKey));
 const references=uniq(measured.filter(r=>name(r)!==V.a&&ok(r[m])&&eligible.has(pairKey(r))).map(name));
 const choice='<div class="fields">'+compare+(references.length?opts('b','Reference',references,references.includes('mechanism / logit')?'mechanism / logit':references.find(k=>k.endsWith('/ logit')),true):'')+'</div>';
 const p=references.length?paired(measured,V.a,V.b,m,name):[];
 const maxMean=Math.max(0,...ranking.map(x=>x.mean||0));
 const matched=p.length?`<div class="inset"><div class="row space"><strong>Available-pair mean</strong>${tag(delta(mean(p.map(r=>r.difference)),m)+' '+(m==='single_train_seconds'?'s':units(m)))}</div><p class="note">Comparison minus reference across ${p.length} matched world and seed pairs. Every available pair counts once, including worlds with fewer than five seeds. Open Development for the complete five-seed comparison in the 80-pose room.</p></div>`+
 worldSummary(p,m)+table(['World','Seed','Comparison','Reference','Change'],p.map(r=>tr([e(r.world),e(r.seed),fmt(r.left,m),fmt(r.right,m),delta(r.difference,m)]))):blank('No matched pairs with this measurement. Try a predictive loss to compare neural learners with explicit maps.');
 const summary=table(['Study / arm','Mean','Relative','Scored','Records','Failed'],ranking.map(r=>tr([r.measured?button('a',r.condition,r.condition):e(r.condition),fmt(r.mean,m),ok(r.mean)?bar(r.mean,maxMean):'—',r.measured,r.records,r.numerical_failures],r.condition===V.a)));
 const log=rows.filter(r=>name(r)===V.a);
 return title+top+fields+`<p class="note">Raw seconds retain the recorded clock. Legacy timings mix scopes. Only single-fit training times enter the timing comparison. Group clocks, reused fits and local checkpoints are excluded. Records include shared references and groups of checkpoint probes. Each record is a study slot. Missing outcomes remain blank. Means with different coverage are not paired comparisons. Loss is measured in bits. Neural predictors do not have explicit clone scores.</p><div class="grid"><div>${panel(e(measures[m])+' by condition',summary,save('selected-fits',rows,'Export all selected fits'))}</div><div>${panel('Match by world and seed',choice+matched,p.length?save('benchmark-pairs',p):'')}</div></div>`+
 panel('Run register · '+e(V.a),table(['World','Seed','Status','Correct mass','Recovery','Next bits','Multi-step bits','Localization','Clock scope','Raw s','Single fit training s'],log.map(r=>tr([e(r.world),e(r.seed),e(r.status),pct(r.fresh_mass),pct(r.accuracy),num(r.next_bits,4),num(r.multistep_bits,4),pct(r.localization),e(r.reused_from?'reuse':r.timing_scope??(ok(r.seconds)?'legacy mixed':'—')),num(r.seconds),num(r.single_train_seconds)]))),save('run-register',log));
}

function floorplan(w,pose){
 if(!w.cells?.length||w.cells.length*4!==w.obs.length)return '';
 const h=Math.max(...w.cells.map(([r])=>+r))+1,b=Math.max(...w.cells.map(([,c])=>+c))+1;
 const direction=['North','East','South','West'],walls=['M0,0H70','M70,0V70','M0,70H70','M0,0V70'];
 const map=w.cells.map(([r,c],id)=>{
   const cell=4*id;
   const markers=direction.map((d,i)=>{
    const p=cell+i,hit=w.obs[p]===w.obs[pose];
    return `<g transform="rotate(${i*90} 35 35)"><path d="M35 8 L43 21 L27 21Z" fill="${p===pose?'#ce1525':hit?'#111':'#d8d8d8'}"><title>Pose ${p} · ${d} · symbol ${e(w.obs[p])}</title></path></g>`;
   }).join('');
   const blocked=walls.map((path,i)=>w.succ[cell+i][0]===cell+i?`<path d="${path}" fill="none" stroke="#111" stroke-width="2.8" stroke-linecap="square"/>`:'').join('');
   return `<g transform="translate(${70*+c} ${70*+r})"><rect width="70" height="70" fill="${cell===pose-pose%4?'#ffe6e8':'white'}" stroke="#dedede"/>${markers}${blocked}<text x="35" y="39" text-anchor="middle" fill="#111" font-family="monospace" font-size="13">${id}</text></g>`;
 }).join('');
 return `<div class="inset" style="background:white;border:0;padding:0"><div class="row space"><h3>Spatial layout</h3>${tag('cell '+Math.floor(pose/4)+' · '+direction[pose%4])}</div><svg style="max-height:345px;margin:8px auto" viewBox="-4 -4 ${70*b+8} ${70*h+8}" role="img" aria-label="Physical cells and headings with matching observations. Pose ${pose} highlighted in red.">${map}</svg><p class="note">Numbers identify cells. Each triangle is a heading. Red marks this pose, black marks the same observation, and heavy lines are walls. Choose a pose below or follow an action.</p></div>`;
}
function worldSummary(p,m){
 const worlds=[...group(p,r=>r.world)].map(([world,items])=>{
   const complete=items.length===5&&new Set(items.map(r=>+r.seed)).size===5&&items.every(r=>Number.isInteger(+r.seed)&&+r.seed>=0&&+r.seed<5);
   const first=items[0];
   return {world,track:first.track,split:first.split,score_schema:first.score_schema,metric_id:first.metric_id,variant:first.variant,unit:first.unit,scoring_split:first.scoring_split,denominator_unit:first.denominator_unit,
    denominators_by_seed:Object.fromEntries(items.map(r=>[r.seed,[r.left_denominator,r.right_denominator]])),comparison:items[0].comparison,reference:items[0].reference,metric:m,pairs:items.length,complete_five_mean:complete?mean(items.map(r=>r.difference)):null};
 });
 const full=worlds.filter(r=>ok(r.complete_five_mean));
 return `<details style="margin-top:13px"><summary>Worlds with all five paired seeds</summary>
 <p class="note">${full.length} of ${worlds.length} worlds with pairs have all five seed IDs. ${full.length?'Equal-world change '+delta(mean(full.map(r=>r.complete_five_mean)),m)+' '+units(m)+'.':'No five-seed mean.'} The selected filters and run horizons still apply. This is a descriptive snapshot.</p>
 ${table(['World','Pairs','Five-seed change'],worlds.map(r=>tr([e(r.world),r.pairs,delta(r.complete_five_mean,m)])))}${save('complete-worlds',worlds,'Export by world')}</details>`;
}

function maps(){
 const head=intro('MIRAGE &nbsp; / &nbsp; State space','Which places look alike?','Each numbered tile is a pose. Red marks the selection and black marks matching observations. Select a pose to follow its three ground-truth transitions and inspect the corresponding learned map when a diagnostic is present.');
 if(!W.length)return head+blank('No world definitions in this snapshot.');
 const trk=opts('track','Track',uniq(W.map(w=>w.track)));
 const family=opts('family','Family',[['*','All families'],...uniq(W.map(w=>w.family))]);
 const pool=W.filter(w=>w.track===V.track&&(V.family==='*'||w.family===V.family));
 if(!pool.length)return head+`<div class="fields">${trk}${family}</div>`+blank('No worlds match these filters.');
 const world=opts('world','World',pool.map(w=>w.name),pool[0].name,true),w=pool.find(w=>w.name===V.world),n=w.obs.length;
 const pose=(Number.isInteger(+V.pose)&&+V.pose>=0&&+V.pose<n)?+V.pose:0;
 const runs=R.filter(r=>r.world===w.name&&r.track===w.track&&r.diagnostic?.edges?.length);
 const chooser=runs.length?opts('fit','Learned fit',runs.map((r,i)=>[i,`${r.study} / ${r.arm} · seed ${r.seed}`]),0,true):'';
 const diagnostic=runs[+V.fit]?.diagnostic;
 const grid=`<div class="posegrid" style="grid-template-columns:repeat(${n>10?10:Math.min(n,8)},minmax(0,1fr))">${w.obs.map((m,i)=>`<button data-key="pose" data-value="${i}" title="Pose ${i} · symbol ${e(m)}" aria-label="Pose ${i} · symbol ${e(m)}" aria-pressed="${pose===i}" class="${pose===i?'sel':w.obs[pose]===m?'alias':''}" >${i}</button>`).join('')}</div>`;
 const aliases=w.obs.flatMap((m,i)=>m===w.obs[pose]?[i]:[]);
 const fields=`<div class="fields">${trk}${family}${world}${chooser}</div>`;
 const edges=diagnostic?.edges?.filter(r=>+r[0]===pose)??[];
 const graph=`<svg class="chart" viewBox="0 0 500 255" role="img" aria-label="Outgoing state transitions">
 <defs><marker id="arrow" orient="auto" markerWidth="7" markerHeight="7" refX="6" refY="3"><path d="M0 0L6 3L0 6Z" fill="#444"/></marker></defs>
 ${w.succ[pose].map((d,i)=>{
   const y=44+i*84;
   const prediction=edges.find(p=>p[1]===i);
   const dest=prediction?.[2],mass=prediction?.[3];
   const caption=prediction?(mass>0?'fit → '+dest+' · '+pct(mass):'no decoded mass'):'';
   const tint=dest===d&&mass>0?'#111':'#bd101d';
   return `<path d="M105 128 C135 128 140 ${y} 190 ${y} H340" fill="none" stroke="#444" stroke-width="1.7" marker-end="url(#arrow)"/><text x="254" y="${y-8}" text-anchor="middle">action ${i}</text>
   ${prediction?`<text x="260" y="${y+22}" text-anchor="middle" style="fill:${tint}">${e(caption)}</text>`:''}
   <g><rect x="348" y="${y-25}" rx="11" width="132" height="50" fill="${w.obs[d]===w.obs[pose]?'#ffdcde':'#eee'}" /><text text-anchor="middle" x="414" y="${y-3}" style="fill:#111;font-weight:bold">Pose ${e(d)}</text><text x="414" y="${y+13}" text-anchor="middle">symbol ${e(w.obs[d])}</text></g>`;
 }).join('')}<circle cx="62" cy="128" r="44" fill="#ffdcde" stroke="#bd101d" stroke-width="2"/><text x="62" y="126" text-anchor="middle" style="fill:#111;font-weight:bold">Pose ${pose}</text><text x="62" y="143" text-anchor="middle">symbol ${e(w.obs[pose])}</text></svg>`;
 const predicted=edges.length?table(['Action','True pose','Learned pose','Mass'],edges.map(([,a,d,p])=>tr([e(a),e(w.succ[pose][a]),+p>0?e(d):'—',pct(p)]))):`<p class="note">No learned edges attached for this pose.</p>`;
 return head+cards([['Latent poses',n,e(w.family===w.split?w.split:w.family+' · '+w.split)],['Observation symbols',uniq(w.obs).length,e(w.track)+' track'],['Equivalence classes',e(w.equivalence_classes??'—'),'Distinct action-conditioned futures']])+fields+
 `<div class="grid"><div>${panel('Poses in ID order',floorplan(w,pose)+grid+`<p class="note">${aliases.length} poses share symbol ${e(w.obs[pose])}. The tile order follows pose IDs and need not reflect spatial distance.</p>`,save('world-'+w.name,w.obs.map((obs,i)=>({pose:i,obs,successors:w.succ[i],equivalence:w.class_ids?.[i]}))))}</div>
 <div>${panel('True transitions',graph+`<div class="links">${w.succ[pose].map((d,i)=>button('pose',d,`${w.cells?.length?['Forward','Left','Right'][i]:'Action '+i} → ${d}`,'')).join('')}</div><div class="rule"></div><h3>Decoded predictions</h3>${predicted}`,tag('pose '+pose))}</div></div>`;
}
function trace(){
 const head=intro('MIRAGE &nbsp; / &nbsp; Instrumentation','Inside a training run','Inspect probability movement, recorded losses and clone occupancy. The plots use sampled steps and omit intervening updates. Only runs with attached diagnostic samples appear here.');
 const rows=R.filter(r=>r.diagnostic&&(r.diagnostic.trace?.length||r.diagnostic.clones?.length));
 if(!rows.length)return head+blank('This snapshot contains no sampled fit diagnostics. Endpoint scores remain available in the benchmark.');
 const pick=opts('fit','Example trajectory',rows.map((r,i)=>[i,`${r.world} · ${r.track} · ${r.study} / ${r.arm} · seed ${r.seed}`]),0,true);
 const {trace=[],clones=[]}=rows[+V.fit].diagnostic;
 const traceTab=trace.map(([step,loss,realized_tv])=>({step,loss,realized_tv}));
 const cloneTab=clones.map(([clone,pose,occupancy])=>({clone,pose,occupancy})).sort((a,b)=>b.occupancy-a.occupancy);
 const chart=(name,color,i)=>lineChart([{name,color,points:trace.map(x=>[x[0],x[i]])}]);
 return head+`<div class="fields">${pick}${save('trajectory',traceTab)}</div><div class="grid"><div>${panel('Training loss',chart('Recorded loss','#111',1))}</div><div>${panel('Realized displacement',chart('Total variation','#bd101d',2))}</div></div>`+
 panel('Clone specialization',`<p class="note">Recorded occupancy for each decoded clone. Bars are scaled to the largest observed occupancy in the sample.</p>`+table(['Clone','Pose','Occupancy','Relative'],cloneTab.map(r=>tr([e(r.clone),e(r.pose),num(r.occupancy,6),bar(r.occupancy,cloneTab[0]?.occupancy)]))),save('occupancy',cloneTab))+
 panel('Sampled updates',table(['Step','Loss','Realized TV'],traceTab.map(r=>tr([e(r.step),num(r.loss,7),num(r.realized_tv,8)]))));
}
function claims(){
 const head=intro('Historical audit &nbsp; / &nbsp; Evidence ledger','What does the evidence support?','Review author claims alongside independent tests and counterexamples. Each assessment retains its original wording, scope and audit page reference.');
 if(!H.claims.length)return head+blank('No claim ledger was supplied.');
 const filters=`<div class="fields"><label class="wide">Search claims and evidence<input id="search" type="search" placeholder="e.g. Adam, aliasing, timing" value="${e(V.search)}"></label>${opts('verdict','Assessment',[['*','All verdicts'],...uniq(H.claims.map(r=>r.verdict)).sort()])}</div>`;
 const q=(V.search||'').trim().toLowerCase();
 const found=H.claims.filter(r=>(V.verdict==='*'||r.verdict===V.verdict)&&Object.values(r).join(' ').toLowerCase().includes(q));
 if(!found.length)return head+filters+blank('No matching claims. Clear the search or change the verdict filter.');
 const c=found[+V.claim]||found[0];
 const verdicts=[...group(found,r=>r.verdict)].map(([key,rows])=>({assessment:key,claims:rows.length})).sort((a,b)=>b.claims-a.claims);
 const counts=panel('Assessment counts',`<details><summary style="margin-top:10px">${verdicts.length} assessments across ${found.length} matching claims</summary>${table(['Assessment','Claims','Share'],verdicts.map(r=>tr([button('verdict',r.assessment,r.assessment),r.claims,bar(r.claims,found.length)])))}</details>`,save('assessment-counts',verdicts));
 const pages=String(c.report_page).split(',').flatMap(s=>{const [a,b]=s.trim().split('-').map(Number);return Object.keys(data.sections).filter(n=>+n>=a&&+n<=(b||a))});
 const links=pages.map(n=>button('section',n,'§'+n,V.section===n?'active':'')).join('');
 const rows=found.map((r,i)=>`<tr class="${c===r?'selected':''}"><td>${H.claims.indexOf(r)+1}</td><td class="text">${button('claim',i,r.proposition)}</td><td>${e(r.verdict)}</td></tr>`);
 const detail=`<p class="note">${e(c.locator)} · audit pp. ${e(c.report_page)}</p><div class="rule"></div><h3>${e(c.proposition)}</h3><p class="muted">${e(c.basis)}</p><div class="inset"><h3>Scope or discriminating check</h3><p class="muted">${e(c['scope or discriminating check'])}</p></div><div class="links" style="margin-top:16px">${links?'Read the audit '+links:''}</div>`;
 const section=pages.includes(V.section)?V.section:pages[0];
 return head+filters+counts+`<div class="grid"><div>${panel(found.length+' matching claims',table(['ID','Proposition','Assessment'],rows),save('claims',found))}</div><div>${panel('Claim '+(H.claims.indexOf(c)+1),detail,tag(c.verdict))}</div></div>`+
 (section?panel('Audit excerpt · §'+e(section),`<pre>${e(data.sections[section])}</pre>`):'');
}

function sweepBars(rows){
 const max=Math.max(1e-8,...rows.map(r=>Math.abs(r.value)));
 const extent=Math.ceil(max*100)/100;
 return `<div class="bridges">${rows.map(r=>{
  const width=50*Math.abs(r.value)/extent;
  const value=Math.abs(r.value)<1e-10?0:r.value;
  return `<span>${e(r.label)}</span>
   <span class="axisline" aria-hidden="true"><span style="left:${r.value<0?50-width:50}%;width:${width}%;background:${value<0?'var(--red)':'#111'}"></span></span>
   <b class="${r.value<0?'negative':''}">${sign(value,3)}</b>`;
 }).join('')}</div><p class="note">One common scale from −${num(extent)} to +${num(extent)}. Red extends left for a loss, black extends right for a gain.</p>`;
}
const niceWorld=name=>name.split('-').slice(0,3).map((v,i)=>!i?v[0].toUpperCase()+v.slice(1):v).join(' · ');
const sweepConditions={free:'Rescaled − ordinary',shared:'Rescaled − ordinary, both shared',shared_cost:'Shared ordinary − free ordinary',absolute:'Shared rescaled − free ordinary',interaction:'Shared gain − free gain',scaled_shift:'Shared rescaled − free rescaled',root:'Signed roots − ordinary',veto:'Veto − signed roots',restore:'Local restoration − ordinary',restore_sham:'Restoration − shuffled restoration',restore_free:'Restoration − free rescaling',free_sham:'Rescaling − shuffled, both free',shared_sham:'Rescaling − shuffled, both shared'};
function movementScore(r){
 const result={...r,split:'development',score_schema:'mirage.legacy.v1',seeds_per_layout:5};
 if(r.metric==='bits'||r.metric==='replicate_bits')return {...result,metric_id:'next_bits',scoring_split:r.metric==='bits'?'probe':'replicate_probe',unit:'mbit',denominator_unit:'transition',denominator:8192};
 const counts=Object.fromEntries(W.filter(w=>w.track===r.track&&w.split==='development').map(w=>[w.name,3*w.obs.length]));
 return {...result,metric_id:r.metric==='accuracy'?'fixed_pair_accuracy':'fixed_pair_mass',scoring_split:mapSplit,unit:'pp',denominator_unit:'pose_action',denominator:counts[r.world]??null,denominators_by_world:r.world?undefined:counts};
}
function rc4Review(){
 if(!J.rc4)return '';
 const rows=J.rc4.filter(r=>r.track===V.track);
 const get=(cohort,contrast,metric='next_bits')=>rows.find(r=>r.cohort===cohort&&r.contrast===contrast&&r.metric_id===metric);
 const value=r=>`<b class="${r.gain<0?'negative':''}">${sign(r.gain,2)}</b>`;
 const grid=['three_way','proportional','bilateral_65','bilateral_200'];
 const policies=table(['Layout family','Same rows · 65','Same total · 65','Two learners · 65','Two learners · 200'],
  [['grids','8 grids'],['graph','4 graphs']].map(([k,label])=>tr([label,...grid.map(c=>value(get(k,c)))])));
 const maps=table(['Rescaling','Original walks','Pose restarts'],
  [['post','Free'],['shared_post','Shared']].map(([c,label])=>tr([label,...['fixed_pair_mass','pose_complete_mass'].map(m=>value(get('all',c,m)))])));
 const neural=table(['Learner','Output mask','Train + output','Layouts up'],
  [['gru','GRU'],['transformer','Transformer']].map(([k,label])=>{
   const joint=get(k,'joint_mask');
   return tr([label,value(get(k,'output_mask')),value(joint),joint.positive_layouts+' / '+joint.layouts]);
  }));
 return panel('RC4 · What changes the result?',`<p class="note"><b>${V.track==='symbolic'?'Oracle symbols':'Visual codes'}</b> · Exploratory development checks. Only the track filter applies here. Each layout contributes five paired seeds. The panels reuse layouts and compare fixed horizons.</p>
 <h3>Who assigns row distances?</h3><p class="note">Rescaling gain over ordinary logits in mbit per probe transition. With the same total, ordinary logits choose their own row shares. The two-learner rule also removes the shuffled learner from the budget calculation. Positive values mean lower loss.</p>`+policies+
 `<div class="grid"><div><h3>Map calibration · 200 updates</h3><p class="note">Change in successor mass, in percentage points. The same matrices are decoded with original walks and restarts from each pose.</p>${maps}</div>
 <div><h3>Support masks · 200 updates</h3><p class="note">Probe loss reduction against unmasked training, in mbit per transition. The last column counts gains with both masks.</p>${neural}</div></div>
 <p class="note">Both lower tables average 12 layouts. No held-out outcomes or full 2,000-update comparisons enter these checks. Sources lists all three input hashes.</p>`,save('rc4-checks',rows,'Export RC4 checks'));
}
function movement(){
 const title=intro('Fixed review &nbsp; / &nbsp; 12 development layouts','Does sharing movement help?','Free learners choose their own movement. Shared learners take the same distance in each row. Compare post-Adam rescaling against ordinary logits under each rule, then check it against the original free baseline.');
 const track=opts('track','Observation track',[['symbolic','Oracle symbols'],['visual','Visual codes']]);
 const time=opts('horizon','Training updates',['65','200']);
 const endpoint=V.horizon==='200';
 const scores=[['bits','Prediction · original walk'],['replicate_bits','Prediction · second walk']];
 if(endpoint)scores.push(['fresh_mass','Correct successor mass'],['accuracy','Fixed-pair accuracy']);
 const outcome=opts('metric','Outcome',scores,'bits',true);
 const controls=`<div class="fields">${track}${time}${outcome}</div>`;
 const unit=['bits','replicate_bits'].includes(V.metric)?'mbit':'pp';
 const keep=r=>r.track===V.track&&r.horizon===+V.horizon&&r.metric===V.metric;
 const rev=J.reversals.filter(keep).map(movementScore);
 const panelWorld=J.worlds.filter(keep);
 const summary=J.summary.filter(keep).map(movementScore);
 if(!rev.length)return title+controls+blank('Missing paired results.');
 const index=Object.fromEntries(summary.map(r=>[r.contrast,r]));
 const abs=mean(rev.map(r=>r.shared_vs_free_logit)),baseline=mean(rev.map(r=>r.baseline_shift)),scaled=mean(rev.map(r=>r.scaled_shift));
 const countPositive=arr=>arr.filter(r=>r>1e-10).length;
 const headline=cards([
  ['Free gain',sign(index.free.mean,3)+' '+unit,'Rescaled minus ordinary'],
  ['Shared gain',sign(index.shared.mean,3)+' '+unit,'Both under shared distances'],
  ['Against free logits',sign(abs,3)+' '+unit,'Shared rescaling versus free logits']
 ]);
 const units=unit==='mbit'?'Gains measure the reduction in predictive loss in thousandths of a bit per transition. Each probe has 8,192 transitions, with resets every 32. The second walk scores the same fits.':'Changes are in percentage points across all pose–action pairs, including uncovered pairs. Accuracy uses the fixed denominator here.';
 const pattern={loss_to_gain:'Loss → gain',gain_to_loss:'Gain → loss',both_gain:'Both gain',both_lose:'Both lose',tie:'Includes tie'};
 const breakdown=[
  {label:'Free gain',value:index.free.mean},{label:'Shared gain',value:index.shared.mean},
  {label:'Interaction',value:index.interaction.mean},{label:'Baseline shift',value:baseline},
  {label:'Rescaled shift',value:scaled},{label:'Against free logits',value:abs}
 ];
 const changed=rev.filter(r=>r.pattern==='loss_to_gain');
 const shifts=changed.filter(r=>r.shared_vs_free_logit < -1e-10);
 const bridge=panel('Where the gap comes from',sweepBars(breakdown)+`<div class="inset"><strong>Shared gain + baseline shift</strong><div class="equation">${num(index.shared.mean,3)} + (${sign(baseline,3)}) ≈ ${sign(abs,3)} ${unit}</div><p class="note">The baseline shift compares shared ordinary logits with free ordinary logits. The rescaled shift compares the two rescaled learners. Their difference, rescaled shift minus baseline shift, equals the interaction.</p></div>`);
 const gains=panel('Does the ranking reverse?',`<div class="devpick"><span class="tracknum">${changed.length} / ${rev.length}</span><span class="caption">layouts go from loss to gain</span></div>
 <p class="note">Shared rescaling still loses to ordinary free logits in ${shifts.length} of the ${changed.length} reversals. It beats ordinary free logits in ${countPositive(rev.map(r=>r.shared_vs_free_logit))} of ${rev.length} layouts overall.</p>
 <p class="note">A reversal requires a negative free gain and a positive shared gain in the same layout. The interaction alone cannot establish one.</p>`+
 table(['Change','Layouts'],Object.entries(pattern).map(([k,label])=>tr([label,rev.filter(r=>r.pattern===k).length]))));
 const chosen=opts('contrast','Plot a contrast',Object.entries(sweepConditions),'absolute',true);
 const values=rev.map(r=>{
  const k=V.contrast,val=panelWorld.find(x=>x.contrast===k&&x.world===r.world);
  return {...r,contrast:k,unit,value:val?val.mean:k==='absolute'?r.shared_vs_free_logit:r.scaled_shift};
 });
 const effects=panel('Within each layout',`<div class="fields">${chosen}</div><div class="row">${[['absolute','Against free'],['interaction','Interaction'],['shared_cost','Baseline shift'],['restore','Restoration']].map(([id,name])=>button('contrast',id,name,V.contrast===id?'active':'')).join('')}</div>
 <p class="note">Family · number of poses · original alphabet size. Each mark shows the five-seed mean in ${unit}. The visual codebook may change alphabet size.</p>`+
 sweepBars(values.map(v=>({label:niceWorld(v.world),value:v.value})))+`<details><summary class="note">See decomposition by layout</summary>`+
 table(['Layout','Free','Shared','Baseline shift','Shared vs free logits','Signs'],rev.map(r=>tr([e(r.world),sign(r.free,3),sign(r.shared,3),sign(r.baseline_shift,3),sign(r.shared_vs_free_logit,3),e(pattern[r.pattern])])))+'</details>',save('movement-layouts',values,'Export layouts'));
 const selected=index[V.contrast];
 const influence=selected?table(['Omit one','Low','High'],[['Layout','drop'],['Seed label','drop_seed'],['Layout and seed','drop_crossed'],['Family','drop_family']].map(([name,k])=>tr([name,sign(selected[k+'_low'],3),sign(selected[k+'_high'],3)])))+`<p class="note">Removing the originating room gives ${sign(selected.exclude_origin,3)} ${unit}. Ranges describe sensitivity to exclusions. They are not confidence intervals.</p>
 <details><summary>Layout sign check</summary><p class="note">Two-sided sign p = ${num(selected.sign_p,5)}, Holm-adjusted p = ${num(selected.holm,5)} within ${selected.test_family==='primary'?'two primary interaction tests at update 65':'130 exploratory tests'}. Tied layouts drop out. This reference assumes independent fair signs. Layouts are fixed and seed streams may be shared, so use this as a descriptive check.</p></details>`:
 `<p class="note">This contrast is a descriptive sum or difference of mean gains. Its derivation has no separate sign test or omission summary.</p>`;
 const sensitivity=panel('How consistent is the contrast?',`<p class="note">${e(sweepConditions[V.contrast])}</p><div class="devpick"><span class="tracknum">${sign(mean(values.map(r=>r.value)),3)} ${unit}</span><span class="caption">mean across layouts</span></div>
 <p class="note">${countPositive(values.map(r=>r.value))} positive, ${countPositive(values.map(r=>-r.value))} negative, ${values.filter(r=>Math.abs(r.value)<=1e-10).length} tied. Each layout contributes equally. The same seed labels recur across layouts.</p>`+influence+
 `<details style="margin-top:12px"><summary>Compare the tested rules</summary>`+table(['Contrast','Mean','Positive','Tied','Negative'],summary.map(r=>tr([button('contrast',r.contrast,sweepConditions[r.contrast]),sign(r.mean,3),r.wins,r.ties,r.losses],r.contrast===V.contrast)))+'</details>',save('movement-contrasts',summary));
 const restoreKeys=['restore','restore_sham','restore_free'];
 const restoration=J.summary.filter(r=>r.track===V.track&&r.metric===V.metric&&restoreKeys.includes(r.contrast)).map(movementScore);
 const plain=restoration.filter(r=>r.contrast==='restore');
 const restorationPanel=panel('Does local restoration last?',`<p class="note">Start from one learner’s current state. Measure the ordinary Adam proposal’s distance in each row. Rescale the direction after Adam, then travel the original distance along the new probability direction wherever feasible. The shuffled control scrambles the scale factors. No other trajectory supplies movement.</p>`+
 sweepBars(plain.map(r=>({label:r.horizon+' updates',value:r.mean})))+
 `<p class="note">Restoration versus ordinary logits in ${unit}. ${plain.length===1?'Map outcomes are available only at update 200.':'The two readings share trajectories. A gain at 65 updates may change by 200.'} Select a rule to inspect the individual layouts at that update.</p>`+
 table(['Contrast','Update','Gain · '+unit,'Layouts up','Ties','Down'],restoration.map(r=>tr([`<button class="link" data-key="contrast" data-value="${e(r.contrast)}" data-update="${r.horizon}">${e(sweepConditions[r.contrast])}</button>`,r.horizon,sign(r.mean,3),r.wins,r.ties,r.losses],r.contrast===V.contrast&&r.horizon===+V.horizon))),save('movement-restoration',restoration,'Export restoration'));

 const budgets=J.budgets.filter(r=>r.track===V.track&&r.horizon===+V.horizon&&r.world==='all');
 const amounts=panel('How far did each learner move?',`<p class="note">Ratios use summed path lengths over the same paired runs. The shared rule takes the smallest feasible per-row distance across ordinary, rescaled and shuffled logits at every step. Local restoration instead uses its own ordinary proposal, limited by the available distance to the simplex boundary. Only restoration has a separate cap shortfall.</p>`+
 table(['Arm','Mean path TV','Vs free logit','Spent / requested','Cap shortfall'],budgets.map(r=>tr([e(r.arm),num(r.mean_path_tv,4),num(r.ratio_vs_free_logit,3)+'×',pct(r.fraction_of_requested),r.arm.startsWith('restore')?num(r.cap_shortfall_pct,4)+'%':'—']))),save('movement-budgets',budgets.map(r=>({...r,metric_id:'mean_path_tv',score_schema:'mirage.legacy.v1',unit:'TV',denominator_unit:'fit',denominator:r.cases,split:'development',scoring_split:'training'}))));
 return title+headline+controls+`<p class="note">Positive gains favor the first learner. ${units}</p>
 <div class="grid"><div>${bridge}</div><div>${gains}</div></div><div class="grid"><div>${effects}</div><div>${sensitivity}</div></div>`+rc4Review()+restorationPanel+amounts+
 `<p class="notice" style="max-width:none">Fixed development data. Ten arms share initial conditions across five seeds per layout. Updates 65 and 200 are two readings of the same training paths. The coupled three-arm comparison differs from the earlier four-arm experiment in one room. These results cannot establish performance after 2,000 updates or on held-out layouts.</p>`;
}


function placementPlot(rows){
 const data=rows.map(r=>({world:r.world,low:100*(r.visual_accuracy-r.shuffled_high),high:100*(r.visual_accuracy-r.shuffled_low),mean:r.visual_minus_shuffled_pp}));
 const cap=Math.max(.01,Math.ceil(10*Math.max(...data.flatMap(r=>[Math.abs(r.low),Math.abs(r.high)])))/10);
 const x=v=>50+(v/cap)*49;
 return `<div class="bridges placement"><b>Δ pp</b><div class="row space"><span>−${cap}</span><span>0</span><span>+${cap}</span></div><b>Mean</b>${data.map(r=>`<span>${e(niceWorld(r.world))}</span>
 <span class="axisline" aria-hidden="true"><span style="left:${x(r.low)}%;width:${x(r.high)-x(r.low)}%;height:2px;top:11px;background:#111"></span>
 <i style="left:${x(r.mean)}%;background:${r.mean<0?'var(--red)':'#111'}"></i></span><b class="${r.mean<0?'negative':''}">${sign(r.mean)}</b>`).join('')}</div>
 <p class="note">Diamonds show visual accuracy minus mean relabeled accuracy, in percentage points. The line spans the observed differences across all sampled relabelings. Left of zero favors the artificial assignments. The table below gives the underlying accuracy ranges.</p>`;
}

function observability(){
 const title=intro('Fixed review &nbsp; / &nbsp; Known dynamics','How much can an observation reveal?','Assume the map, observation labels and actions are already known. Enumerate every possible starting pose with equal weight. The best attainable inference in this model is different from a trained learner’s score.');
 const records=J.known_worlds;
 const places=uniq(records.map(r=>r.world));
 const selectLayout=opts('world','Layout',[['*','All 12 layouts'],...places.map(k=>[k,niceWorld(k)])],'*',true);
 const outcome=opts('metric','Quantity',[['accuracy','Current pose · best accuracy'],['start_accuracy','Start pose · best accuracy'],['unique_mass','Current pose · unique'],['entropy_bits','Current pose · uncertainty'],['start_entropy_bits','Start pose · uncertainty']],'accuracy',true);
 const lengths=uniq(records.map(r=>r.horizon)).sort((a,b)=>a-b);
 const chosen=opts('length','Actions',lengths.map(String),'4');
 const metric=V.metric,bits=metric.includes('bits'),matches=r=>V.world==='*'||r.world===V.world;
 const unit=bits?'bits':'pp',display=x=>bits?num(x,3)+' bits':pct(x);
 const convert=x=>bits?x:100*x;
 const profile=lengths.map(h=>{
   const subset=records.filter(r=>matches(r)&&r.horizon===h);
   const read=track=>mean(subset.filter(r=>r.track===track).map(r=>r[metric]));
   const sym=read('symbolic'),vis=read('visual');
   return {world:V.world,horizon:h,metric,symbolic:sym,visual:vis,visual_gain:convert(bits?sym-vis:vis-sym),gain_unit:unit,actions_only:metric==='accuracy'?mean(subset.map(r=>r.blind_accuracy)):metric==='entropy_bits'?mean(subset.map(r=>r.blind_entropy_bits)):null};
 });
 const included=profile.find(r=>r.horizon===+V.length);
 const top=cards([['Symbolic',display(included.symbolic),V.length+' actions'],['Visual codes',display(included.visual),V.length+' actions'],['Visual gain',sign(included.visual_gain,3)+' '+unit,bits?'Reduction in uncertainty':'Percentage-point difference']]);
 const curves=[['symbolic','Symbols','#111'],['visual','Visual codes','#bd101d']];
 if(ok(included.actions_only))curves.push(['actions_only','Actions only','#555']);
 const chart=lineChart(curves.map(([id,name,color])=>({name,color,points:profile.map(r=>[r.horizon,convert(r[id])])})),V.length,'Actions observed →');
 const trace=panel(bits?'Posterior uncertainty · bits':'Inference rate · %',chart+`<div class="chartControls">${lengths.map(k=>button('length',k,k,+V.length===k?'active':'')).join('')}</div><p class="note">Zero actions includes the first observation. At each horizon, histories with identical observations under the same actions are grouped. The actions-only baseline sees no labels. Each world averages five streams of 256 sampled windows.</p>`,save('known-dynamics',profile,'Export curve'));
 const explanations={
    accuracy:'Current accuracy chooses the most probable final pose. Several starts can converge at a wall or junction. This can make the current pose easier to infer.',
    start_accuracy:'Starting accuracy asks which original pose generated the observed history, even when different starts led to the same final pose.',
    unique_mass:'Unique mass is the probability of a history allowing exactly one current pose. A tie between multiple current poses cannot contribute.',
    entropy_bits:'Current uncertainty is the conditional entropy of the current pose in bits. A positive gain means less uncertainty with visual codes.',
    start_entropy_bits:'Starting uncertainty retains distinctions between all possible starting poses. A positive gain means less uncertainty with visual codes.'
 };
 const numbers=panel('Read the curve',table(['Actions','Symbols','Visual','Visual gain'],profile.map(r=>tr([button('length',r.horizon,r.horizon),display(r.symbolic),display(r.visual),sign(r.visual_gain,3)+' '+unit],r===included)))+`<p class="note">${e(explanations[metric])}</p><p class="note">Means weight the selected layouts equally. Repeated windows and horizons cannot supply additional independent layouts.</p>`);
 const raw=J.known_worlds.filter(r=>matches(r)&&r.horizon===+V.length);
 const structures=J.known_structure.filter(matches);
 const panelData=raw.map(r=>({...r,...structures.find(s=>s.world===r.world&&s.track===r.track)}));
 const structure=panel('What changes across layouts?',`<p class="note">All rows use ${e(V.length)} actions. Equivalence classes group poses with identical futures for every action sequence. The excess count sums poses beyond the 32-clone capacity within each observation. Larger codebooks alone cannot explain how the labels are arranged.</p>`+
 table(['World','Track','Score','Poses','Labels','Classes','Excess','Split symbols','Merged codes'],panelData.map(r=>tr([button('world',r.world,r.world),e(r.track),display(r[metric]),r.poses,r.symbols,r.equivalence_classes,r.excess_poses_at_k32,r.split_symbols,r.merged_codes]))),save('known-structure',panelData));
 const mode=opts('shuffle','Artificial relabeling',[['images','Identical frames stay together'],['poses','Shuffle each pose within its symbol']],'images',true);
 const len=opts('steps','Actions · exact check',['1','4'],'4');
 const images=V.shuffle==='images';
 const assignment=images?J.known_image_placement:J.known_placement;
 const rows=assignment.filter(r=>matches(r)&&r.horizon===+V.steps);
 const field=k=>mean(rows.map(r=>r[k]));
 const larger=rows.filter(r=>r.visual_minus_shuffled_pp>1e-10).length;
 const control=panel('Does code placement matter?',`<div class="fields">${mode}${len}</div>
 <p class="note">This separate accuracy check enumerates all 81 four-action sequences and reads their selected prefix. It uses ${rows[0].draws} sampled assignments per layout. ${images?'Identical RGB frames keep a common code. Whole frame groups exchange codes only inside the same symbol and group size. Raw frames show the accuracy available if every distinct RGB frame receives its own label.':'Codes move among individual poses sharing a symbol. This can give different labels to identical images.'} Both controls preserve the code histogram within each symbol. Neither is a newly trained visual encoder.</p>
 <div class="devpick"><span class="tracknum">${sign(field('visual_minus_shuffled_pp'),2)} pp</span><span class="caption">visual minus mean relabeled accuracy</span></div><p class="note">The actual codes exceed the relabeling mean in ${larger} of ${rows.length} selected layouts. Ranges span the sampled assignments within each layout.</p>`+
 placementPlot(rows)+table(['World','Symbolic','Visual',...(images?['Raw frames']:[]),'Relabeled mean','Range','Δ pp','Higher / draws'],rows.map(r=>tr([e(r.world),pct(r.symbolic_accuracy),pct(r.visual_accuracy),...(images?[pct(r.rgb_accuracy)]:[]),pct(r.shuffled_mean),pct(r.shuffled_low)+' – '+pct(r.shuffled_high),sign(r.visual_minus_shuffled_pp),r.higher_than_visual+' / '+r.draws])))+
 `<p class="note">Higher counts assignments with strictly better accuracy than the observed codes. These counts are descriptive. They are not evidence of independent training runs.</p>`, save('known-placement',rows.map(r=>({...r,control:V.shuffle}))));
 return title+top+`<div class="fields">${selectLayout}${outcome}${chosen}</div><div class="grid"><div>${trace}</div><div>${numbers}</div></div>`+control+structure+
 `<p class="notice" style="max-width:none">The codebook used the 12 development layouts during fitting. The symbolic and visual tracks can contain different information. Results describe how informative each labeling is given the true dynamics. This view measures neither learned maps nor held-out performance.</p>`;
}
function reviewFiles(){
 if(!data.review)return '';
 const rows=Object.entries(data.review.files).map(([file,sha256])=>({file,sha256}));
 return panel('Fixed development snapshot',`<p class="note">The movement and observability views use archived development files, separate from the main campaign inventory. The builder recomputes the movement summaries from checked records and validates the known-dynamics inputs against pinned hashes. No held-out score or live run is attached.</p>`+table(['Source file','SHA-256'],rows.map(r=>tr([e(r.file),`<code>${e(r.sha256)}</code>`]))),save('review-files',rows,'Export hashes'));
}

function sources(){
 const inventory=[['historical','Original worlds',5],['development','Development',12],['heldout','Held-out',48]].map(([split,title,n])=>{
  const rows=R.filter(r=>r.split===split);
  return tr([title,count(n*2*5*119),count(rows.length),count(rows.filter(r=>r.status==='complete').length),count(rows.filter(r=>r.status==='numerical_failure').length),count(rows.filter(r=>r.reused_from).length)]);
 });

 return intro('Provenance &nbsp; / &nbsp; Snapshot','Embedded sources','Historical hashes identify the CSV files and report used to construct this view. The downloadable tables reserialize their contents. Verify original file bytes against the evidence archive.')+
 reviewFiles()+panel(data.review?'Archived campaign records':'Current campaign',`<p class="note">${count(R.length)} embedded records from ${count(uniq(R.map(pairKey)).length)} world, track and seed combinations. The full 2,000-update plan has 77,350 slots across 650 combinations. Short runs can populate this display but cannot qualify the full campaign. The ${count(W.length)} world definitions are indexed by observation track. Duplicate conditions and reused trajectories should not be counted as independent replications.</p><div class="links" style="margin-top:12px">${save('campaign',R,'All records')}${save('worlds',W,'All worlds')}</div>`)+
 panel('Study inventory',table(['Split','Planned slots','Embedded','Complete','Failed','Reused'],inventory)+'<p class="note">Planned counts include all conditions for both tracks and five seeds. Embedded counts reflect this file only. A missing held-out record may be deliberately withheld. The original-world stratum in the new campaign is separate from the independent historical tables below.</p>')+
 panel('Historical tables',Object.keys(data.files).length?table(['Source','Rows or sections','SHA-256','Download'],Object.entries(data.files).map(([k,[file,sha,n]])=>tr([e(file),count(n),`<code>${e(sha)}</code>`,k==='report'?'See claim ledger':save(k,H[k])]))):blank('No historical data was attached.'))+
 panel('Reading the results',`<p class="note">Rates appear as percentages. Differences of rates are percentage points. Loss is measured in bits per prediction, with lower values preferred. Raw endpoint and campaign exports retain fractions. The historical reader table already reports percent and percentage points.</p><p class="note">Early stopping, missing metrics, numerical failures, and changing coverage can all alter the set of pairs. Use shared pairs for contrasts. No population significance is implied.</p>`);
}
function download(name){
 const rows=exportsMap[name]||[];
 const keys=uniq(rows.flatMap(r=>Object.keys(r)));
 const field=x=>{
  let s=typeof x==='object'&&x!=null?JSON.stringify(x):String(x??'');
  if(!ok(x)&&/^[\s]*[=+@-]/.test(s))s="'"+s;
  return '"'+s.replaceAll('"','""')+'"';
 };
 const csv=[keys.map(field).join(','),...rows.map(r=>keys.map(k=>field(r[k])).join(','))].join('\r\n');
 const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));
 const a=document.createElement('a');a.href=url;a.download='mirage-'+name.replace(/[^a-z0-9_-]/gi,'-')+'.csv';
 a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function render(){
 const old=document.activeElement?.id,navScroll=$('nav').scrollLeft,scrolls=[...document.querySelectorAll('.scroll')].map(n=>[n.scrollTop,n.scrollLeft]);
 V=S[page]??={};exportsMap={};
 $('nav').innerHTML=Object.entries(tabs).map(([k,v])=>`<a href="#${k}" id="n-${k}" ${k===page?'aria-current="page"':''}>${v}</a>`).join('');
 $('nav').scrollLeft=navScroll;
 $('main').innerHTML=({overview,movement,observability,replay,probes,development,benchmark,maps,trace,claims,sources})[page]();
 document.querySelectorAll('.scroll').forEach((n,i)=>{if(scrolls[i]){n.scrollTop=scrolls[i][0];n.scrollLeft=scrolls[i][1]}});
 if(old&&$(old))$(old).focus({preventScroll:true});
 remember();
 $('jump').innerHTML=Object.entries(tabs).map(([k,v])=>`<option value="${k}" ${page===k?'selected':''}>${v}</option>`).join('');
 document.title=tabs[page]+' · MIRAGE';
 document.querySelectorAll('.scroll').forEach(n=>{n.tabIndex=0;n.setAttribute('role','region');n.setAttribute('aria-label',n.closest('section')?.querySelector('h2')?.innerText||'Scrollable table')});
}
document.addEventListener('click',ev=>{
 const link=ev.target.closest('[data-contrast]');
 if(link){S.development??={};S.development.contrast=link.dataset.contrast}
 const b=ev.target.closest('button');if(!b)return;
 const {go,key,value,save:filename}=b.dataset;
 if(key==='reset'){S[page]={};render();window.scrollTo(0,0);return}
 if(go){if(location.hash!=='#'+go)location.hash=go;return}
 if(filename){download(filename);return}
 if(!key)return;
 if(key==='case'){[V.a,V.b]=value.split(',')}else{V[key]=value}
 if(key==='contrast'&&page==='movement'&&b.dataset.update)V.horizon=b.dataset.update;
 if(key==='claim')delete V.section;
 if(key==='verdict'){delete V.section;delete V.claim}
 if(['a','b','case'].includes(key))delete V.pair;
 render();
 if(key==='contrast'){$('f-contrast').focus({preventScroll:true});$('f-contrast').scrollIntoView({block:'center'})}
});
window.addEventListener('hashchange',()=>{
 page=readPage();
 $('main').innerHTML='';render();window.scrollTo(0,0);
 $('n-'+page).scrollIntoView({block:'nearest',inline:'nearest'});
 $('main').focus({preventScroll:true});
});
document.addEventListener('change',ev=>{
 if(ev.target.id==='jump'){location.hash=ev.target.value;return}
 const k=ev.target.dataset.field;if(!k)return;
 V[k]=ev.target.value;
 if(k==='verdict'){delete V.claim;delete V.section}
 if(['world','track','family'].includes(k)){delete V.pose;delete V.fit}
 if(['a','b','m'].includes(k))delete V.pair;
 render();
});
document.addEventListener('input',ev=>{
 if(ev.target.id!=='search')return;
 const cursor=ev.target.selectionStart;V.search=ev.target.value;delete V.claim;delete V.section;render();
 $('search').setSelectionRange(cursor,cursor);
});
render();
</script>
</body>
</html>
"""
