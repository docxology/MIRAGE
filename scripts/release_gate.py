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

ARCHIVE = "docs/releases/v1.0.0/source-inputs.json"
VERSION_FILE = "src/mirage/__init__.py"
PAPER_FILES = (
    "manuscript/00_abstract.md",
    "manuscript/07_discussion.md",
    "manuscript/methods/00_overview.md",
    "manuscript/methods/07_discussion.md",
)
LINKS = {
    "[{{DOI}}]({{DOI_URL}})": "[10.5281/zenodo.25615069](https://doi.org/10.5281/zenodo.25615069)",
    "[{{COMPANION_DOI}}]({{COMPANION_DOI_URL}})": "[10.5281/zenodo.25615072](https://doi.org/10.5281/zenodo.25615072)",
    "[{{REPO_URL}}]({{REPO_URL}})": "[https://github.com/docxology/MIRAGE](https://github.com/docxology/MIRAGE)",
}


def development_sources(root, published):
    """Derive the only allowed live inputs from authenticated release bytes."""
    archive = root / ARCHIVE
    if archive.is_symlink() or not archive.is_file():
        raise ValueError("missing publication source archive")
    raw = archive.read_bytes()
    originals = json.loads(raw)
    if (
        not isinstance(originals, dict)
        or set(originals) != {VERSION_FILE, *PAPER_FILES}
        or raw != (json.dumps(originals, indent=2) + "\n").encode()
    ):
        raise ValueError("unexpected publication source archive")
    expected = published.copy()
    for key, text in originals.items():
        if not isinstance(text, str) or hashlib.sha256(text.encode()).hexdigest() != published[key]:
            raise ValueError(f"publication source archive changed at {key}")
        if key == VERSION_FILE:
            text = text.replace('__version__ = "1.0.0"', '__version__ = "2026.12.30"')
        else:
            for template, link in LINKS.items():
                text = text.replace(template, link)
        expected[key] = hashlib.sha256(text.encode()).hexdigest()
    return expected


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
    live = development_sources(root, expected["sources"])
    current = sources(root)
    if current != live:
        changed = sorted(
            k
            for k in set(current) | set(live)
            if current.get(k) != live.get(k)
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
