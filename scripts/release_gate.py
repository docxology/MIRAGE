"""Validate the reviewed edition without refreshing its own baselines."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "data/publication/inputs.json"
ANCHOR = "d951043932e625a3bf7260dfb67375e8b4fda149a05add2b1e63352ee5502b77"
PAPERS = ("MIRAGE", "REMAP-SPLICE")


def sources(root):
    items = {}
    for key in ("data", "manuscript", "src/mirage", "scripts"):
        for path in sorted((root / key).rglob("*")):
            rel = path.relative_to(root).as_posix()
            if (
                rel in (MANIFEST, "scripts/release_gate.py")
                or "__pycache__" in path.parts
                or path.name.startswith(".")
            ):
                continue
            if path.is_symlink():
                raise ValueError(f"unexpected symbolic link {rel}")
            if path.is_file():
                items[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return items


def proof(path):
    import pymupdf as pdf

    pages = []
    with pdf.open(path) as doc:
        if doc.embfile_count() or doc.is_form_pdf:
            raise ValueError("unexpected interactive content")
        for page in doc:
            links = []
            for link in page.get_links():
                link.pop("xref", None)
                link.pop("id", None)
                links.append(link)
            h = hashlib.sha256(page.get_text().encode())
            h.update(json.dumps(links, sort_keys=True, default=str).encode())
            h.update(page.get_pixmap(dpi=96).samples)
            pages.append(h.hexdigest())
    return pages


def verify(root: Path = ROOT, papers: Path | None = None, *, recalculate=True):
    raw = (root / MANIFEST).read_bytes()
    if hashlib.sha256(raw).hexdigest() != ANCHOR:
        raise ValueError("publication manifest differs from reviewed anchor")
    expected = json.loads(raw)
    current = sources(root)
    if current != expected["sources"]:
        changed = sorted(
            k
            for k in set(current) | set(expected["sources"])
            if current.get(k) != expected["sources"].get(k)
        )
        raise ValueError("publication inputs changed: " + ", ".join(changed[:8]))
    if papers is not None:
        for name in PAPERS:
            if proof(papers / (name + ".pdf")) != expected["papers"][name]:
                raise ValueError("unreviewed paper text, links or appearance: " + name)
    if recalculate:
        export = runpy.run_path(str(root / "scripts/summarize_transfer.py"))["export"]
        with TemporaryDirectory() as temp:
            staged = Path(temp)
            export(root / "data/transfer/observations.csv", staged, regenerate=True)
            for file in staged.glob("*.csv"):
                if (
                    file.read_bytes()
                    != (root / "data/transfer" / file.name).read_bytes()
                ):
                    raise ValueError(
                        "publication table disagrees with observations: " + file.name
                    )
    return len(current)
