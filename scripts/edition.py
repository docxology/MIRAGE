"""Build vector front matter and bind the independently typeset research reports."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import pymupdf as pdf
from printbook.graphics import ROOT, Plate, L, R, RED, K, GREY, B, M, T, WHT, cover
from printbook import front, strips, statistics, sight, rc4
import release_gate

ART = ROOT / "manuscript/art"
BOOKS = ("MIRAGE", "REMAP-SPLICE", "Directions", "Transfer")
FILENAMES = ("MIRAGE", "REMAP-SPLICE", "MIRAGE-directions", "MIRAGE-transfer")


def panel(path, title, *functions):
    page = Plate(path, title)
    for fn in functions:
        fn(page)
    page.close()


def art():
    front.fronts(ART)
    strips.draw(ART)
    with pdf.open(ART / "MIRAGE.pdf") as d:
        d[0].get_pixmap(matrix=pdf.Matrix(1.3, 1.3)).save(ART / "cover.png")


def index(g, entries):
    g.top(
        "Reading guide",
        "Local review   /   RC 04",
        "Four studies, three evidence sets",
        "Select a red title to open a section. Select a page number at the foot of a page to return here. Page numbers here count from the first cover. Each paper keeps its own internal numbering.",
    )
    for i, (name, description, target) in enumerate(entries):
        y = 195 + i * 70
        g.line(L, y - 15, R, y - 15, K, 0.7)
        g.text(L, y + 6, f"{i + 1:02d}", 10, M, GREY)
        g.text(L + 37, y + 6, name, 16, B, RED, tracking=-0.38, limit=397)
        g.text(R, y + 6, f"{target + 1:02d}", 13, M, RED, "right")
        g.para(L + 37, y + 25, description, R - L - 43, 11.6, T, 13.3)
    g.box(L, 610, R - L, 133, K)
    g.text(L + 14, 637, "Which result applies where?", 15, B, WHT, tracking=-0.2)
    g.para(
        L + 14,
        659,
        "The historical test uses five layouts with five paired seeds each. The longer development experiment uses one room, two observation tracks and five seeds. The transfer experiment covers twelve development worlds through update 200, including that same room. All three analyses reuse observations within their respective panels.",
        R - L - 30,
        11.9,
        T,
        15,
        WHT,
    )
    g.text(
        L + 14,
        727,
        "The 65-world campaign remains open. No held-out learner scores are reported.",
        10.6,
        B,
        WHT,
    )
    g.link(L, 772, "Original paper and publication record")
    g.bottom(
        "MIRAGE    /    Map Inference and Recovery in Aliased Graph Environments",
        "READING GUIDE",
    )
    g.done()


def save(doc, path, toc):
    doc.set_toc(toc)
    doc.set_metadata(
        dict(
            title=path.stem.replace("-rc4", "").replace("-", " "),
            author="MIRAGE contributors",
            subject="Independent audit and experiments on cognitive map learning",
        )
    )
    doc.save(path, garbage=4, deflate=True, no_new_id=True)
    with pdf.open(path) as check:
        assert len(check) == len(doc)
        for i, p in enumerate(check):
            if len(p.get_text().strip()) < 90:
                raise ValueError((path, i, "missing text"))
            for link in p.get_links():
                if link["kind"] == pdf.LINK_GOTO and not 0 <= link["page"] < len(check):
                    raise ValueError((path, i, "missing destination"))
                if link.get("uri", "").startswith(("file:", "/")):
                    raise ValueError((path, "unportable link"))
        print(
            path.name,
            len(check),
            "pages",
            sum(len(p.get_links()) for p in check),
            "links",
        )


def edition(papers, out, tmp):
    release_gate.verify(papers=papers)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as staging:
        _bind(papers, Path(staging), tmp)
        release_gate.verify(papers=papers, recalculate=False)
        out.mkdir(parents=True, exist_ok=True)
        for item in sorted(Path(staging).iterdir()):
            item.replace(out / item.name)


def _bind(papers, out, tmp):
    from printbook import transfer_pages as tx

    out.mkdir(exist_ok=True, parents=True)
    panel(
        tmp / "Stats.pdf",
        "Statistical audit",
        statistics.runs,
        statistics.sensitivity,
        statistics.inputs,
    )
    panel(
        tmp / "Transfer.pdf",
        "Transfer",
        lambda g: cover(g, 3),
        *tx.PAGES[:-1],
        rc4.policy,
        rc4.calibration,
        rc4.masked,
        tx.PAGES[-1],
        sight.landscape,
        sight.oracle,
        sight.placement,
    )
    titles = (
        "MIRAGE   /   Research report",
        "REMAP + SPLICE   /   Methods",
        "Direction   /   Shared checkpoints",
        "Transfer   /   Twelve development worlds",
    )
    toc = []
    docs = []
    starts = []
    for i, name in enumerate(BOOKS):
        d = pdf.open()
        if i == 3:
            with pdf.open(tmp / "Transfer.pdf") as f:
                d.insert_pdf(f)
        else:
            with (
                pdf.open(ART / (name + ".pdf")) as a,
                pdf.open(papers / (name + ".pdf")) as b,
            ):
                if len(a) != 2 or len(b) < 4:
                    raise ValueError("missing fronts")
                for k in range(2):
                    if "".join(a[k].get_text().split()) != "".join(
                        b[k].get_text().split()
                    ):
                        raise ValueError(
                            f"rebuild {name} with current illustrated front matter"
                        )
                d.insert_pdf(a)
                d.insert_pdf(b, from_page=2)
        subs = [[1, titles[i], 1], [2, "Graphical abstract", 2], [2, "Study", 3]]
        if i == 0:
            stats = len(d)
            subs.append([2, "Statistical audit", stats + 1])
            with pdf.open(tmp / "Stats.pdf") as f:
                d.insert_pdf(f)
        if i == 3:
            subs.extend(
                [
                    [2, name, len(d) - 6 + n]
                    for n, name in enumerate(
                        ("Row allocation", "Calibration limits", "Masked prediction")
                    )
                ]
            )
            subs.append([2, "Observation audit", len(d) - 2])
        starts.append(sum(len(x) for x in docs) + (1 if i else 0))
        toc.extend(
            [
                [level, t, p + starts[-1] + int(i == 0 and p >= 3)]
                for level, t, p in subs
            ]
        )
        fn = out / (FILENAMES[i] + "-rc4.pdf")
        save(d, fn, subs)
        docs.append(d)
    entries = [
        (
            "The historical audit",
            "What the original sphere result establishes, which score changes it and how the new benchmark tests it.",
            3,
        ),
        (
            "Statistical audit",
            "All 25 live–replay pairs, deletion tests, score sensitivity and a comparison of competing explanations.",
            stats + 1,
        ),
        (
            "REMAP + SPLICE",
            "How to exchange movement, clone assignments and optimizer state while keeping the comparisons interpretable.",
            starts[1],
        ),
        (
            "Direction",
            "In one room the apparent benefit depends on whether competitors must spend the same amount.",
            starts[2],
        ),
        (
            "Transfer",
            "Do the rankings persist in rooms, mazes and graphs? Compare each learner with its own starting policy.",
            starts[3],
        ),
        (
            "The observation audit",
            "What the rendered images reveal about location before learning, and what the frozen encoder discards.",
            starts[3] + len(docs[3]) - 3,
        ),
    ]
    panel(tmp / "Index.pdf", "Reading guide", lambda g: index(g, entries))
    master = pdf.open()
    master.insert_pdf(docs[0], to_page=1)
    with pdf.open(tmp / "Index.pdf") as f:
        master.insert_pdf(f)
    master.insert_pdf(docs[0], from_page=2)
    for doc in docs[1:]:
        master.insert_pdf(doc)
    for i, (_, _, target) in enumerate(entries):
        y = 195 + i * 70
        master[2].insert_link(
            {
                "kind": pdf.LINK_GOTO,
                "from": pdf.Rect(L + 30, y - 12, R, y + 13),
                "page": target,
                "to": pdf.Point(0, 0),
            }
        )
    # Every bound page has a separate, clickable physical folio in the foot margin.
    for i, p in enumerate(master):
        if i == 2:
            continue
        color = (1.0, 1.0, 1.0) if i in [0, starts[2]] else (0.74, 0.025, 0.085)
        x, y = p.rect.width - 68, p.rect.height - 11
        p.insert_text(
            (x, y),
            f"{i + 1:02d} / {len(master)}",
            fontsize=7.5,
            fontname="hebo",
            color=color,
        )
        p.insert_link(
            dict(
                kind=pdf.LINK_GOTO,
                **{
                    "from": pdf.Rect(x - 15, y - 11, x + 36, y + 5),
                    "page": 2,
                    "to": pdf.Point(0, 0),
                },
            )
        )
    toc.insert(2, [2, "Reading guide", 3])
    save(master, out / "MIRAGE-Research-Edition-rc4.pdf", toc)
    for i, what in enumerate(("cover", "abstract")):
        docs[0][i].get_pixmap(matrix=pdf.Matrix(3, 3)).save(
            out / ("MIRAGE-" + what + "-rc4.png")
        )
    docs[3][1].get_pixmap(matrix=pdf.Matrix(3, 3)).save(
        out / "MIRAGE-transfer-abstract-rc4.png"
    )
    for doc in [*docs, master]:
        doc.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--art-only", action="store_true")
    parser.add_argument("--papers", type=Path, default=Path("output/review"))
    parser.add_argument("--out", type=Path, default=Path("output/edition"))
    args = parser.parse_args()
    if args.art_only:
        art()
    else:
        with TemporaryDirectory() as scratch:
            edition(args.papers, args.out, Path(scratch))
