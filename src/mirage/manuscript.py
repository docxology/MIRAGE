"""Build two papers from pinned observations and the current campaign snapshot.

Every empirical token must have one answered parent in an experiment-tree-v1
record. Snapshots are content addressed. Never back-fill a frozen node.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from statistics import fmean
from typing import Any

import yaml

from .environments import generate
from .protocol import slots

Row = dict[str, Any]
HISTORY = {
    "mechanism/tables/means.csv": "459d96891af24dd5e9db8c4900d418bcce48306fff3502f0b249a1beaa651fd0",
    "isolate/summary/endpoints.csv": "c1fa1c883a2c4b322227571a3f68a120ba28330045a63c61611a1c0018af28e1",
    "isolate/summary/effects.csv": "50dfc01f48cfb40ab4b449901344c223e95d0b225510037d9ed2369398f8f23c",
    "branches/analysis/policy_means.csv": "455a3c317ae4acf556c93afd4be0289c25025cccb206b07185d5a56a966e89fb",
    "isolate/summary/movement.csv": "b845b9218cfdb48e46463f9e7ea179ed70d916993252d55829d976de1f347b16",
}
TRACKS = ("symbolic", "visual")
SPLITS = ("historical", "development", "heldout")


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _table(header: str, rows: list[list[str]]) -> str:
    columns = header.split("|")
    lines = [columns, ["---"] + ["---:"] * (len(columns) - 1), *rows]
    return "\n".join("| " + " | ".join(row) + " |" for row in lines)


def _history(folder: Path) -> dict[str, str]:
    def read(name: str) -> list[Row]:
        raw = (folder / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != HISTORY[name]:
            raise ValueError(f"Evidence hash mismatch for {name}")
        return list(csv.DictReader(io.StringIO(raw.decode())))

    fits = {r["arm"]: r for r in read("mechanism/tables/means.csv")}
    policy = next(
        r
        for r in read("branches/analysis/policy_means.csv")
        if r["metric"] == "accuracy" and r["memory"] == "positive"
    )
    endpoint = read("isolate/summary/endpoints.csv")
    effects = {
        r["term"]: float(r["mean"])
        for r in read("isolate/summary/effects.csv")
        if r["metric"] == "accuracy" and r["layout"] == "all"
    }
    movement = {r["arm"]: r for r in read("isolate/summary/movement.csv")}
    arms = [
        ("Native logits", "donor"),
        ("Donor replay", "DDD"),
        ("Live", "RRR"),
        ("Live tape", "self"),
        ("Joint TV match", "coherent"),
        ("Separate ranking", "rank"),
    ]
    controls = [
        ("Fixed random", "random"),
        ("Usage", "usage"),
        ("Posterior", "posterior"),
        ("True pose", "pose"),
        ("Donor lag", "Dlate"),
        ("Live tape lag", "Rlate"),
        ("Online lag", "online32"),
        ("Live in window", "midonly"),
        ("Replay in window", "midout"),
    ]

    def mean(arm: str, metric: str, layout: str = "") -> float:
        return fmean(
            float(r[metric])
            for r in endpoint
            if r["arm"] == arm and (not layout or r["layout"] == layout)
        )

    def replay_table(items: list[tuple[str, str]]) -> str:
        return _table(
            "Allocation|Recovery %|Mass %|Loss, bits",
            [
                [
                    label,
                    f"{100 * mean(code, 'accuracy'):.2f}",
                    f"{100 * mean(code, 'fresh_mass'):.2f}",
                    f"{mean(code, 'independent'):.4f}",
                ]
                for label, code in items
            ],
        )

    pairs = {(r["layout"], int(r["seed"]), r["arm"]): r for r in endpoint}
    layouts = list(dict.fromkeys(r["layout"] for r in endpoint))
    wins = sum(
        float(r["accuracy"]) > float(pairs[w, s, "DDD"]["accuracy"])
        for (w, s, a), r in pairs.items()
        if a == "coherent"
    )
    layout_rows = []
    for w in layouts:
        d, r, c = (100 * mean(a, "accuracy", w) for a in ("DDD", "RRR", "coherent"))
        layout_rows.append(
            [w.title(), f"{d:.2f}", f"{r:.2f}", f"{c:.2f}", f"{r - d:+.2f}"]
        )
    m_arms = [
        ("Native logits", "logit"),
        ("Signed roots", "root"),
        ("Fold and reflect", "gauge"),
        ("Fold only", "abs_memory"),
        ("Mean TV roots", "root_matched"),
        ("Row TV logits", "rate_logit"),
        ("Row TV roots", "rate_root_vs_logit"),
    ]
    return {
        "EXP_REPLAY": replay_table(arms),
        "EXP_CONTROLS": replay_table(controls),
        "EXP_LAYOUTS": _table("Layout|Replay %|Live %|Joint %|Gap, pp", layout_rows),
        "EXP_COUNT": f"{len(endpoint):,}",
        "EXP_WINS": str(wins),
        "EXP_PAIRS": str(sum(r["arm"] == "coherent" for r in endpoint)),
        "EXP_GAP": f"{effects['gap']:.2f}",
        "EXP_MOVEMENT": _table(
            "Rule|Mean error %|Missed rows",
            [
                [
                    label,
                    f"{100 * float(movement[a]['mean_error']):.4f}",
                    f"{int(movement[a]['misses']):,}",
                ]
                for label, a in [
                    ("Replay", "DDD"),
                    ("Live", "RRR"),
                    ("Joint TV", "coherent"),
                    ("Donor base", "DRR"),
                    ("Repaired base", "fix_DRR"),
                ]
            ],
        ),
        "EXP_FITS": _table(
            "Optimizer|Recovery %|Mass %",
            [
                [
                    label,
                    f"{100 * float(fits[a]['successor_accuracy']):.2f}",
                    f"{100 * float(fits[a]['fresh_mass']):.2f}",
                ]
                for label, a in m_arms
            ],
        ),
        "EXP_POLICY": _table(
            "Allocation|Logit dir. %|Root dir. %|Gain, pp",
            [
                [
                    label,
                    *[
                        f"{100 * float(policy[a]):.2f}"
                        for a in (k + "L", k + "R", "dir_" + k)
                    ],
                ]
                for label, k in [("Logit", "L"), ("Root", "R")]
            ],
        ),
        "EXP_INPUTS": _table(
            "Input|Original, pp|Repaired, pp",
            [
                [
                    label,
                    f"{effects['order_' + k]:+.2f}",
                    f"{effects['repair_order_' + k]:+.2f}",
                ]
                for label, k in [
                    ("Base table", "P"),
                    ("Gradient", "G"),
                    ("History", "H"),
                ]
            ],
        ),
        "EXP_DIRECTION": f"{100 * float(policy['direction']):+.2f}",
        "EXP_ALLOCATION": f"{100 * float(policy['allocation']):+.2f}",
        "EXP_INTERACTION": f"{100 * float(policy['interaction']):+.2f}",
    }


def _paired(held: list[Row]) -> str:
    """Paired changes, requiring all five seeds per included held-out world."""
    scores: dict[tuple[str, str, str, int], float] = {}
    for r in held:
        if (
            r["study"] == "prospective"
            or (r["study"], r["arm"]) == ("mechanism", "logit")
        ) and r["status"] == "complete":
            v = _mass(r)
            scores[r["track"], r["arm"], r["world"], int(r["seed"])] = v
    output = []
    for track in TRACKS:
        for a, b, label in [
            ("post", "logit", "Native"),
            ("post_match", "logit", "TV"),
            ("post", "post_shuffle", "Shuffle"),
            ("post_match", "post_shuffle_match", "TV shuffle"),
        ]:
            values = []
            for w in sorted({r["world"] for r in held}):
                try:
                    values.append(
                        100
                        * fmean(
                            scores[track, a, w, s] - scores[track, b, w, s]
                            for s in range(5)
                        )
                    )
                except KeyError:
                    continue
            output.append(
                [
                    track.title() + " / " + label,
                    str(len(values)),
                    f"{fmean(values):+.2f}" if values else "n/a",
                    str(sum(x > 0 for x in values)),
                ]
            )
    return (
        "Paired change in correct successor mass, in percentage points. "
        "Each included world has all five paired seeds. Positive changes favor rescaling. "
        "Native and TV compare ordinary and matched rescaling with logits. "
        "Shuffle tests the placement of scales. TV shuffle repeats that test at matched movement. The planned denominator is 48 worlds per track.\n\n"
        + _table("Track / contrast|Worlds|Change|Positive", output)
    )


def _runtime_table(rows: list[Row], final: bool) -> str:
    """Compare common tasks on complete, matched baseline panels only."""
    entries = (
        ("mechanism", "logit", "Logit"),
        ("mechanism", "root", "Root"),
        ("baselines", "eg", "EG"),
        ("baselines", "em", "EM"),
        ("baselines", "gru", "GRU"),
        ("baselines", "transformer", "Transformer"),
    )
    split = "heldout" if final else "development"
    values = {
        (r["world"], r["track"], int(r["seed"]), r["study"], r["arm"]): r
        for r in rows
        if r["split"] == split
        and r["status"] == "complete"
        and str(r.get("updates")) == "2000"
    }
    worlds = {k[0] for k in values}
    output = []
    for track in TRACKS:
        complete = [
            w
            for w in sorted(worlds)
            if all(
                (w, track, s, study, arm) in values
                for s in range(5)
                for study, arm, _ in entries
            )
        ]
        if not complete:
            continue
        for study, arm, name in entries:
            runs = [values[w, track, s, study, arm] for w in complete for s in range(5)]
            metrics = []
            for field in ("next_bits", "multistep_bits", "localization"):
                x = fmean(float(r[field]) for r in runs)
                if not math.isfinite(x) or x < 0 or (field == "localization" and x > 1):
                    raise ValueError(f"Invalid {field}")
                metrics.append(
                    f"{100 * x:.1f}" if field == "localization" else f"{x:.4f}"
                )
            output.append([track.title() + " / " + name, str(len(complete)), *metrics])
    label = "Held-out" if final else "Development"
    if not output:
        return (
            label
            + " scores are withheld until a world has full-length observations for "
            "every baseline and seed in the same track. Missing scores are not zeros."
        )
    return (
        label
        + " worlds with full paired baselines. Results are conditional on successful training.\n\n"
        + _table("Learner|Worlds|Next|Third|Pose %", output)
    )


def _pilot(rows: list[Row]) -> str:
    """Preselected integration cases, never part of the held-out estimator."""
    checks = [
        ("original", "symbolic", "Original room"),
        ("rooms-80-5-0", "visual", "Visual room"),
    ]
    values = []
    for world, track, label in checks:
        records = {
            r["arm"]: r
            for r in rows
            if r["world"] == world
            and r["track"] == track
            and int(r["seed"]) == 0
            and r["study"] in ("mechanism", "prospective")
            and r["status"] == "complete"
            and str(r.get("updates")) == "2000"
        }
        methods = ["logit", "post", "post_match", "post_shuffle", "root"]
        if all(code in records and "fresh_mass" in records[code] for code in methods):
            values.append(
                [
                    label,
                    *(f"{100 * _mass(records[code]):.2f}" for code in methods),
                ]
            )
    if not values:
        return "These cases require all five variants at the full training horizon. The supplied records do not yet meet that threshold."
    return (
        _table("Pilot|Logits|Scaled|TV match|Shuffled|Roots", values)
        + "\n\n"
        + (
            "Correct successor probability mass (%), training seed 0, update 2,000. "
            "The diagnostic cases are the original symbolic room and the first 80-pose, five-symbol development room encoded visually. Only complete cases appear. "
            "Scaled applies the proposed rule. TV match additionally matches the ordinary logits’ mean row displacement. "
            "Shuffled permutes scale factors within each row. These are implementation checks on different worlds. They cannot estimate an average effect or isolate the cost of perception."
        )
    )


ROOM = "rooms-80-5-0"
ROOM_CONTRASTS = (
    ("Rescaled − logits", "post", "logit"),
    ("Matched rescaling − logits", "post_match", "logit"),
    ("Rescaled − shuffle", "post", "post_shuffle"),
    ("Matched rescaling − matched shuffle", "post_match", "post_shuffle_match"),
    ("Roots − logits", "root", "logit"),
    ("Matched roots − logits", "root_matched", "logit"),
    ("Live − donor replay", "RRR", "DDD"),
    ("Joint assignment − donor replay", "coherent", "DDD"),
    ("LR − LL", "LR", "LL"),
    ("RL − LL", "RL", "LL"),
    ("LR − RL", "LR", "RL"),
)


def _mass(r: Row) -> float:
    value = float(r["fresh_mass"])
    if not 0 <= value <= 1 + 1e-9:
        raise ValueError("Invalid correct mass")
    return value


def _room(rows: list[Row]) -> str:
    """One named development world, with all five paired seeds per reported contrast."""
    canonical = {
        arm: study
        for study, arm in slots()
        if study != "branches" or arm in {"LL", "LR", "RL", "RR"}
    }
    scores = {
        (r["track"], int(r["seed"]), r["arm"]): _mass(r)
        for r in rows
        if r["world"] == ROOM
        and r["split"] == "development"
        and r["status"] == "complete"
        and r["study"] == canonical.get(r["arm"])
        and str(r.get("updates")) == "2000"
        and r.get("fresh_mass") not in (None, "")
    }
    levels = []
    for track in TRACKS:
        try:
            means = [
                fmean(100 * scores[track, seed, arm] for seed in range(5))
                for arm in ("logit", "post", "post_match", "post_shuffle_match", "root")
            ]
        except KeyError:
            return _pilot(rows)
        levels.append([track.title(), *(f"{v:.2f}" for v in means)])
    results = []
    for label, arm, control in ROOM_CONTRASTS:
        record = [label]
        for track in TRACKS:
            try:
                changes = [
                    100 * (scores[track, s, arm] - scores[track, s, control])
                    for s in range(5)
                ]
            except KeyError:
                record.append("n/a")
                continue
            record.append(f"{fmean(changes):+.2f} ({sum(v > 0 for v in changes)}/5)")
        results.append(record)
    return (
        "Training used seeds 0–4 on the same 80-pose development room "
        "(`rooms-80-5-0`). Each entry below gives the mean probability mass on "
        "the correct successor (%) after 2,000 updates.\n\n"
        + _table("Track|Logits|Rescaled|Matched|Matched shuffle|Roots", levels)
        + "\n\n## Paired changes within the room\n\n"
        "Entries give the mean difference in percentage points, followed by the "
        "number of strictly positive differences among five seeds. A missing "
        "partner removes that contrast for the track (n/a).\n\n"
        + _table("First rule minus second|Symbolic|Visual", results)
        + "\n\nRescaling changes the logit direction after Adam. Matched rules target "
        "the native logit step's mean TV. Shuffling permutes the multipliers "
        "within rows. Joint assignment uses current requests to place donor amounts."
        "\n\nFor repeated interventions, the first letter sets the allocation, "
        "the second the direction (L for logits, R for roots). Relative to LL, "
        "LR changes direction and RL changes allocation. Their difference combines "
        "both changes and all later trajectory divergence."
        "\n\n**Scope.** These five seeds measure variation in one room. They cannot "
        "establish performance on other layouts. Changing the observation track "
        "can alter code occupancy, model size and the difficulty of localization."
    )


def _exchange(rows: list[Row]) -> str:
    """Separate unsuccessful interventions from missing diagnostics and measured zeros."""
    fields = ("estimated", "no_feasible_swap", "no_candidates", "equal_budgets")
    panel = []
    for track in TRACKS:
        totals = [0] * len(fields)
        for r in rows:
            if not (
                r["world"] == ROOM
                and r["split"] == "development"
                and r["track"] == track
                and r["status"] == "complete"
                and (r["study"], r["arm"]) == ("local", "exchange")
            ):
                continue
            raw = [r.get("exchange_" + key) for key in fields]
            if all(v in (None, "") for v in raw):
                continue
            if any(v in (None, "") for v in raw):
                raise ValueError("Incomplete exchange support fields")
            counts = [int(str(v)) for v in raw]
            if (
                min(counts) < 0
                or sum(counts) != 24
                or str(r.get("exchange_rows")) != "24"
            ):
                raise ValueError("Invalid exchange support counts")
            totals = [a + b for a, b in zip(totals, counts)]
        scheduled = 5 * 24
        panel.append(
            [
                track.title(),
                str(scheduled),
                *map(str, totals),
                str(scheduled - sum(totals)),
            ]
        )
    return _table("Track|Plan|Measured|Blocked|No pairs|Equal|Missing", panel)


def _progress(rows: list[Row], *, verified: bool = False) -> dict[str, str]:
    worlds = {w.name: w.split for w in generate()}
    plan = set(slots())
    expected = len(worlds) * len(TRACKS) * 5 * len(plan)
    keys = set()
    counts: Counter[tuple[str, str]] = Counter()
    held: list[Row] = []
    shortened = 0
    for r in rows:
        world, track, split, study, arm, status = (
            r[k] for k in ("world", "track", "split", "study", "arm", "status")
        )
        key = (world, track, int(r["seed"]), study, arm)
        if (
            worlds.get(world) != split
            or track not in TRACKS
            or key[2] not in range(5)
            or (study, arm) not in plan
            or status not in ("complete", "numerical_failure")
        ):
            raise ValueError(f"Unexpected campaign row {key}")
        if key in keys:
            raise ValueError(f"Duplicate campaign row {key}")
        if (
            study != "local"
            and status == "complete"
            and str(r.get("updates")) != "2000"
        ):
            shortened += 1
            keys.add(key)
            continue
        keys.add(key)
        counts[split, status] += 1
        if split == "heldout":
            held.append(r)
    table = []
    for split in SPLITS:
        n = list(worlds.values()).count(split) * len(TRACKS) * 5 * len(plan)
        ok = counts[split, "complete"]
        failed = counts[split, "numerical_failure"]
        table.append(
            [split.title(), f"{n:,}", f"{ok:,}", f"{failed:,}", f"{n - ok - failed:,}"]
        )
    complete = len(keys) == expected and not shortened
    if verified and not complete:
        raise ValueError("Strict campaign is missing full-budget slots")
    final = complete and verified
    return {
        "EXP_SHORT": f"{shortened:,}",
        "EXP_BASELINES": _runtime_table(rows, final),
        "EXP_PILOT": _room(rows),
        "EXP_EXCHANGE": _exchange(rows),
        "EXP_LEDGER": _table("Split|Planned|Complete|Failed|Absent", table),
        "EXP_STATUS": ("Full slot inventory" if final else "Partial inventory"),
        "EXP_NEW": (
            _paired(held)
            if final
            else "Held-out effect estimates remain sealed in this report. "
            "Release requires the full inventory, per-cell receipts and verified diagnostic logs. "
            "The archived comparisons cannot establish performance on the new worlds."
        ),
    }


def experiment_tree(rows: list[Row], history: Path, *, verified: bool = False) -> Row:
    """Create an immutable projection of historical, prospective and tracking evidence."""
    series = sorted(_json(r) for r in rows)
    signature = hashlib.sha256("\n".join(series).encode()).hexdigest()

    def node(
        name: str,
        title: str,
        parent: str | None,
        values: dict[str, str] | None,
        notes: list[str],
    ) -> Row:
        return {
            "node_id": name,
            "title": title,
            "parent_id": parent,
            "status": "answered" if values is not None else "frozen",
            "run_command": f"python scripts/z_generate_manuscript_variables.py --inspect {name}",
            "answer": _json(values) if values is not None else None,
            "outcome": "win" if values is not None else None,
            "round_number": 1 if parent is None else 2,
            "notes": notes,
        }

    protocol = node(
        "E002",
        "Held-out analysis plan",
        "E001",
        None,
        [
            "Keep five paired seeds per world. Compare post and matched post against logits and post against shuffle.",
            "This local declaration is not an external preregistration.",
        ],
    )
    return {
        "schema_version": "experiment-tree-v1",
        "nodes": [
            node(
                "E001",
                "Can the historical tables be reconstructed?",
                None,
                _history(history),
                [f"{k} {v}" for k, v in HISTORY.items()],
            ),
            protocol,
            node(
                "E003",
                "Can the supplied slots be reconciled?",
                "E001",
                _progress(rows, verified=verified),
                [
                    "Sorted row SHA-256 " + signature,
                    "Strict campaign verification."
                    if verified
                    else "Preview only. Slot identities checked. No release authorization.",
                ],
            ),
        ],
    }


def variables(tree: Row) -> dict[str, str]:
    values: dict[str, str] = {}
    for n in tree["nodes"]:
        if n["status"] == "answered":
            additions = json.loads(n["answer"])
            if values.keys() & additions.keys():
                raise ValueError("Conflicting experiment tokens")
            values.update(additions)
    return values


def _pdf(md: str, header: Path, destination: Path, front: Path | None = None) -> None:
    # The standalone interior still builds if no archival artwork is present.
    if front is not None and front.exists():
        path = front.resolve().as_posix()
        if any(c in path for c in ("{", "}", "%", "\n", "\r", "\\")):
            raise ValueError("unsupported artwork path")
        md = (
            r"\includepdf[pages=-,pagecommand={\thispagestyle{empty}}]{\detokenize{"
            + path
            + "}}\n\n"
            + md
        )
    command = [
        "pandoc",
        "--from=markdown-raw_html",
        "--pdf-engine=xelatex",
        "--citeproc",
        "--bibliography",
        str(header.parent / "references.bib"),
        "--csl",
        str(header.parent / "ieee.csl"),
        "--number-sections",
        "--include-in-header",
        str(header),
        "-V",
        "geometry:margin=0.85in",
        "-V",
        "fontsize=11pt",
        "-V",
        "papersize=a4",
        "-V",
        "colorlinks",
        "-V",
        "urlcolor=red",
        "--output",
        str(destination),
    ]
    env = {**os.environ, "SOURCE_DATE_EPOCH": "1797292800", "FORCE_SOURCE_DATE": "1"}
    subprocess.run(
        command,
        input=md,
        text=True,
        capture_output=False,
        check=True,
        env=env,
        timeout=300,
    )


def render(
    root: Path,
    results: list[dict],
    history: Path,
    destination: Path,
    *,
    verified: bool = False,
) -> None:
    """Write MIRAGE and REMAP-SPLICE papers, resolved templates and evidence sidecars."""
    if verified:
        from .history import verify_extracted

        verify_extracted(history)
    source = root / "manuscript"
    cfg = yaml.safe_load((source / "config.yaml").read_text(encoding="utf-8"))
    tree = experiment_tree(results, history, verified=verified)
    tokens = variables(tree)
    tokens["TITLE"] = cfg["paper"]["title"]
    tokens["METHODS_TITLE"] = cfg["companion"]["title"]
    authors = cfg.get("authors", [])
    author_line = " · ".join(
        "{}{}{}".format(
            a.get("name", ""),
            f", {a['affiliation']}" if a.get("affiliation") else "",
            f" · ORCID {a['orcid']}" if a.get("orcid") else "",
        )
        for a in authors
    ) or "MIRAGE contributors"
    publication = cfg.get("publication", {})
    doi = str(publication.get("doi") or "")
    version_doi = str(publication.get("version_doi") or "")
    companion_doi = str(publication.get("companion_doi") or doi)
    companion_version_doi = str(publication.get("companion_version_doi") or version_doi)
    repo = publication.get("repository_url") or (
        f"https://github.com/{publication['github_repository']}"
        if publication.get("github_repository")
        else ""
    )
    tokens.update(
        {
            "PAPER_VERSION": str(cfg["paper"].get("version", "")),
            "PAPER_DATE": str(cfg["paper"].get("date", "")),
            "AUTHOR_LINE": author_line,
            "DOI": doi or "DOI pending",
            "DOI_URL": f"https://doi.org/{doi}" if doi else "DOI pending",
            "VERSION_DOI": version_doi,
            "COMPANION_DOI": companion_doi or "DOI pending",
            "COMPANION_DOI_URL": f"https://doi.org/{companion_doi}"
            if companion_doi
            else "DOI pending",
            "COMPANION_VERSION_DOI": companion_version_doi,
            "REPO_URL": repo,
            "LICENSE": str(
                cfg.get("metadata", {}).get("license", publication.get("license", ""))
            ),
            "PAPER_TITLE": cfg["paper"]["title"],
            "PAPER_SUBTITLE": cfg["paper"].get("subtitle", ""),
            "COMPANION_SUBTITLE": cfg["companion"].get("subtitle", ""),
            "CORRESPONDING": next(
                (
                    a.get("email", "")
                    for a in authors
                    if a.get("corresponding")
                ),
                "",
            ),
        }
    )
    digest = hashlib.sha256(_json(tree).encode()).hexdigest()
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        out = Path(tmp)
        data = out / "data"
        data.mkdir()
        for fname, content in [
            ("experiment_tree", tree),
            ("manuscript_variables", tokens),
            ("tree-" + digest, tree),
        ]:
            (data / (fname + ".json")).write_text(
                json.dumps(content, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        for slug, folder in [("MIRAGE", source), ("REMAP-SPLICE", source / "methods")]:
            resolved = out / "manuscript" / slug
            resolved.mkdir(parents=True)
            parts = []
            illustrated = []
            for path in sorted(folder.glob("[0-9][0-9]_*.md")):
                text = re.sub(
                    r"\{\{([A-Z0-9_]+)\}\}",
                    lambda m: tokens[m[1]],
                    path.read_text(encoding="utf-8"),
                )
                if "{{" in text:
                    raise ValueError("Unresolved manuscript token")
                (resolved / path.name).write_text(text, encoding="utf-8")
                parts.append(text.strip())
                art = source / "art" / (path.stem + ".pdf")
                appendix = ""
                if art.is_file():
                    p = art.resolve().as_posix()
                    if any(c in p for c in ("{", "}", "%", "\n", "\r", "\\")):
                        raise ValueError("unsupported artwork path")
                    appendix = (
                        "\n\n"
                        + r"\vfill\noindent\includegraphics[width=\linewidth]{\detokenize{"
                        + p
                        + "}}"
                    )
                illustrated.append(text.strip() + appendix)
            (out / (slug + ".md")).write_text(
                "\n\n".join(parts) + "\n", encoding="utf-8"
            )
            _pdf(
                "\n\n\\newpage\n\n".join(illustrated),
                source / "style.tex",
                out / (slug + ".pdf"),
                source / "art" / (slug + ".pdf"),
            )
        for item in out.rglob("*"):
            if item.is_file():
                dest = destination / item.relative_to(out)
                dest.parent.mkdir(parents=True, exist_ok=True)
                item.replace(dest)
