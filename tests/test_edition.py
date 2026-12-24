"""Publication checks use the optional publication dependencies."""

from pathlib import Path
import importlib
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_graphical_abstracts(tmp_path, monkeypatch):
    pdf = pytest.importorskip("pymupdf")
    pytest.importorskip("reportlab")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    book = importlib.import_module("edition")
    book.front.fronts(tmp_path)
    for stem in book.BOOKS[:3]:
        path = tmp_path / (stem + ".pdf")
        assert path.read_bytes() == (book.ART / path.name).read_bytes()
        with pdf.open(path) as d:
            assert len(d) == 2
            assert "GRAPHICAL ABSTRACT" in d[1].get_text().upper()
            assert len(d[0].get_drawings()) > 10
    with pdf.open(tmp_path / "MIRAGE.pdf") as d:
        assert "+14.37" in d[1].get_text()
        assert any(
            a.get("uri", "").startswith("https://doi.org/") for a in d[1].get_links()
        )


def test_transfer_graphics(tmp_path, monkeypatch):
    pdf = pytest.importorskip("pymupdf")
    pytest.importorskip("reportlab")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    book = importlib.import_module("edition")
    tx = importlib.import_module("printbook.transfer_pages")
    path = tmp_path / "results.pdf"
    book.panel(path, "Evidence", *tx.PAGES, book.sight.placement)
    with pdf.open(path) as d:
        assert len(d) == 9
        assert "12 / 12" in d[0].get_text()
        assert "637" in d[6].get_text()
        assert "767 of 768" in d[-1].get_text()
        for p in d:
            assert len(p.get_text()) > 480
            assert all(
                -1 < x0 < x1 < p.rect.width + 1 and -1 < y0 < y1 < p.rect.height + 1
                for x0, y0, x1, y1, *_ in p.get_text("words")
            )


def test_routes_use_actual_training_prefix(tmp_path, monkeypatch):
    import csv
    import hashlib
    import numpy as np
    from mirage.dataset import prepare
    from mirage.environments import generate

    pytest.importorskip("reportlab")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    sight = importlib.import_module("printbook.sight")
    with (ROOT / "data/transfer/observations.csv").open() as f:
        expected = {
            r["world"]: r["input_sha256"]
            for r in csv.DictReader(f)
            if r["seed"] == "0" and r["track"] == "symbolic"
        }
    endings = {"rooms-80-5-0": 14, "maze-80-5-0": 10, "graph-80-5-0": 12}
    seen = set()
    for i, w in enumerate(generate()):
        if w.name not in endings:
            continue
        d = tmp_path / w.name
        prepare(w, "symbolic", i, 0, d)
        assert (
            hashlib.sha256((d / "in0.dat").read_bytes()).hexdigest() == expected[w.name]
        )
        poses = np.fromfile(d / "pose0.dat", dtype="<i4")
        route = sight.training_trace(w)
        assert np.array_equal(route, poses[:40])
        assert (route[0], route[-1]) == (17, endings[w.name])
        seen.add(w.name)
    assert seen == set(endings)
