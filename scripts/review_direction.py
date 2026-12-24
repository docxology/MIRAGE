"""Render the development-room research note using the verified CSV summaries."""

import argparse
import csv
import tempfile
from pathlib import Path

from mirage.manuscript import _pdf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/direction"
PATHS = (
    ("symbolic", "logit"),
    ("symbolic", "post"),
    ("visual", "logit"),
    ("visual", "post"),
)
NAMES = ("Symbolic L", "Symbolic P", "Visual L", "Visual P")


def rows(name):
    with (DATA / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def dose_figure():
    records = rows("control_effects")
    index = {
        (r["track"], r["teacher"], r["budget"]): float(r["gain"])
        for r in records
        if r["panel"] == "repeated"
        and r["horizon"] == "65"
        and r["arm"] == "post"
        and r["reference"] == "logit"
    }
    lines = [
        r"\begin{center}\begin{tikzpicture}[x=0.117cm,y=0.78cm,font=\sffamily\small]",
        r"\definecolor{rust}{HTML}{111111}",
        r"\node[anchor=east,text=rust] at (-3,4) {Free movement};",
        r"\node[anchor=west,text=accent] at (1,4) {Shared movement};",
    ]
    for x in (-75, -50, -25, 0, 25):
        lines.append(
            rf"\draw[muted!28] ({x},-0.45) -- ({x},3.55) node[below,pos=0,text=muted] {{\footnotesize {x}}};"
        )
    for j, key in enumerate(PATHS):
        y = 3 - j
        a, b = index[*key, "free"], index[*key, "common"]
        if not -80 < a < 0 < b < 22:
            raise ValueError("update chart limits")
        lines += [
            rf"\node[anchor=east] at (-79,{y}) {{{NAMES[j]}}};",
            rf"\draw[rust,line width=5pt] (0,{y}) -- ({a:.5f},{y});",
            rf"\draw[accent,line width=5pt] (0,{y}) -- ({b:.5f},{y});",
        ]
    lines += [r"\draw[ink] (0,-.45) -- (0,3.55);", r"\end{tikzpicture}\end{center}"]
    return "\n".join(lines)


def timing_figure():
    index = {
        (r["track"], r["teacher"], r["window"]): float(r["loss1_gain"])
        for r in rows("temporal")
        if r["arm"] == "root_native"
    }
    lines = [
        r"\begin{center}\begin{tikzpicture}[x=1.035cm,y=0.23cm,font=\sffamily\footnotesize]"
    ]
    times = ("0", "10", "50", "200", "500", "1000", "1500")
    for j, track in enumerate(("symbolic", "visual")):
        x = 8 * j
        lines.append(
            rf"\node[text=ink] at ({x + 3},3.2) {{\bfseries {track.title()} observation}};"
        )
        for v in (-12, -8, -4, 0):
            lines.append(
                rf"\draw[muted!35] ({x},{v}) -- ({x + 6},{v}) node[left,pos=0,text=muted] {{{v}}};"
            )
        for n, t in enumerate(times):
            lines.append(rf"\node[text=muted] at ({x + n},-14.5) {{{t}}};")
        for teacher, color, style in [
            ("logit", "ink", "solid"),
            ("post", "accent", "dashed"),
        ]:
            values = [index[track, teacher, t] for t in times]
            if not all(-13.5 < v < 1 for v in values):
                raise ValueError("update timing limits")
            coords = " ".join(f"({x + n},{v:.6f})" for n, v in enumerate(values))
            lines.append(
                rf"\draw[{color},line width=1pt,{style}] plot coordinates {{{coords}}};"
            )
            for n, v in enumerate(values):
                lines.append(rf"\fill[{color}] ({x + n},{v:.6f}) circle (1.4pt);")
    lines += [
        r"\end{tikzpicture}\par",
        r"{\footnotesize\sffamily\color{muted}Gain in mbit by training update. Checkpoints are equally spaced for display. Solid lines show L and dashed lines show P.\par}",
        r"\end{center}",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    text = (ROOT / "docs/direction.md").read_text()
    for marker, content in (
        ("dose-figure", dose_figure()),
        ("timing-figure", timing_figure()),
        ("page", r"\newpage"),
    ):
        text = text.replace(f"<!-- {marker} -->", content)
    if "<!--" in text:
        raise ValueError("unresolved manuscript markers")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        header = Path(tmp) / "header.tex"
        header.write_text(
            (ROOT / "manuscript/style.tex")
            .read_text()
            .replace("Research draft", "Development study")
            + "\n"
            + r"\usepackage{tikz}"
            + "\n"
        )
        _pdf(text, header, args.output, ROOT / "manuscript/art/Directions.pdf")


if __name__ == "__main__":
    main()
