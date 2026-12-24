"""A4 vector typesetting. All coordinates use points from the upper left."""

from __future__ import annotations
import csv
from math import pi, sin, cos
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
W, H = A4
L, R = 42, W - 42
K = "#101010"
BLACK = "#080808"
RED = "#C81022"
SIGNAL = "#FF3342"
GREY = "#555555"
BORDER = "#CCCCCC"
WHT = "#FFFFFF"
PALE = "#F2F2F2"
B = "Helvetica-Bold"
S = "Helvetica"
T = "Times-Roman"
M = "Courier-Bold"
URL = "https://doi.org/10.82153/8n6a-3y34"


def read(name):
    with (DATA / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def robust(study, contrast, metric="active"):
    (r,) = [
        r
        for r in read("robustness/summary.csv")
        if (r["study"], r["contrast"], r["metric"]) == (study, contrast, metric)
    ]
    return r


def signed(n, d=2):
    return f"{float(n):+.{d}f}".replace("-", "−")


class Plate:
    def __init__(self, path, title):
        self.c = Canvas(str(path), pagesize=A4, invariant=1, pageCompression=1)
        self.c.setTitle(title)
        self.c.setAuthor("MIRAGE contributors")
        self.c.setSubject(
            "Independent experiments on optimization under perceptual aliasing"
        )

    def color(self, v):
        self.c.setFillColor(HexColor(v))

    def text(self, x, y, s, size=10, font=S, col=K, align="left", tracking=0, limit=0):
        s = str(s)
        width = stringWidth(s, font, size) + tracking * max(0, len(s) - 1)
        if limit and width > limit + 0.02:
            raise ValueError(f"{s} width {width:.2f} > {limit}")
        x -= {"left": 0, "center": 0.5, "right": 1}[align] * width
        if x < -0.5 or x + width > W + 0.5:
            raise ValueError(f"off page {s}")
        self.color(col)
        t = self.c.beginText(x, H - y)
        t.setFont(font, size)
        t.setCharSpace(tracking)
        t.textOut(s)
        t.setCharSpace(0)
        self.c.drawText(t)
        return width

    def para(self, x, y, s, width=R - L, size=12, font=T, leading=16, col=K):
        words = s.split()
        line = ""
        for word in words:
            trial = (line + " " + word).strip()
            if stringWidth(trial, font, size) > width and line:
                self.text(x, y, line, size, font, col, limit=width)
                y += leading
                line = word
            else:
                line = trial
        if line:
            self.text(x, y, line, size, font, col, limit=width)
        return y

    def line(self, x, y, u, v, col=BORDER, w=0.55, dash=()):
        self.c.setStrokeColor(HexColor(col))
        self.c.setLineWidth(w)
        self.c.setDash(dash)
        self.c.line(x, H - y, u, H - v)

    def path(self, pts, col=K, w=1, dash=()):
        self.c.setStrokeColor(HexColor(col))
        self.c.setLineWidth(w)
        self.c.setDash(dash)
        p = self.c.beginPath()
        p.moveTo(pts[0][0], H - pts[0][1])
        for x, y in pts[1:]:
            p.lineTo(x, H - y)
        self.c.drawPath(p)

    def box(self, x, y, w, h, col=K):
        self.color(col)
        self.c.rect(x, H - y - h, w, h, stroke=0, fill=1)

    def dot(self, x, y, r, col=K, edge=None, lw=1):
        self.color(col)
        self.c.setStrokeColor(HexColor(edge or col))
        self.c.setLineWidth(lw)
        self.c.setDash([])
        self.c.circle(x, H - y, r, fill=1, stroke=int(edge is not None))

    def link(self, x, y, label, url=URL):
        width = self.text(x, y, label, 9, B, RED)
        self.line(x, y + 2, x + width, y + 2, RED, 0.45)
        self.c.linkURL(
            url, (x, H - y - 4, x + width, H - y + 10), relative=0, thickness=0
        )

    def top(self, section, tag, title, subtitle):
        self.box(L, 34, 9, 9, RED)
        self.text(L + 16, 42, "MIRAGE", 10, B)
        self.text(L + 79, 42, section.upper(), 8.7, M, GREY, tracking=0.3)
        self.text(R, 42, tag.upper(), 8.7, M, RED, "right", 0.3)
        self.line(L, 55, R, 55, K, 1)
        self.text(L - 1, 101, title, 29, B, K, tracking=-1.05, limit=R - L + 1)
        y = self.para(L, 128, subtitle, size=13.5, leading=17)
        if y > 165:
            raise ValueError("shorten subtitle")

    def bottom(self, label, folio):
        self.line(L, 792, R, 792, K, 0.8)
        self.text(L, 809, label, 8.6, S, GREY, limit=393)
        self.text(R, 809, folio, 9, M, RED, "right")

    def heading(self, y, label):
        self.text(L, y, label, 14, B, K, tracking=-0.2, limit=R - L)

    def done(self):
        self.c.showPage()

    def close(self):
        self.c.save()


def projected(a, b, tilt, spin):
    x, y, z = cos(a) * cos(b), sin(b), sin(a) * cos(b)
    y, z = y * cos(tilt) - z * sin(tilt), y * sin(tilt) + z * cos(tilt)
    return x * cos(spin) - y * sin(spin), x * sin(spin) + y * cos(spin), z


def orb(g, variant):
    """Projected latitude grid, with visible and occluded parts drawn separately."""
    ink = WHT if variant in (0, 2) else K
    back = ("#333333", "#DADADA", "#AB1020", "#DDDDDD")[variant]
    accent = (SIGNAL, RED, BLACK, RED)[variant]
    cx, cy, rad = 300, 425, 195
    tilt, spin = (0.31 + variant * 0.17, -0.38 + variant * 0.31)

    def point(a, b):
        x, y, z = projected(a, b, tilt, spin)
        return cx + rad * x, cy + rad * y, z

    def stroke(pts, front, col, lw):
        line = []
        for x, y, z in pts:
            if (z >= 0) == front:
                line.append((x, y))
            elif line:
                if len(line) > 1:
                    g.path(line, col, lw)
                line = []
        if len(line) > 1:
            g.path(line, col, lw)

    meridians = [
        [point(a * pi / 24, b * pi / 216) for b in range(-108, 109)] for a in range(48)
    ]
    parallels = [
        [point(a * pi / 225, b * pi / 32) for a in range(451)] for b in range(-15, 16)
    ]
    way = []
    for k in range(601):
        a = 2 * pi * k / 600
        x, y, z = projected(a, 0, 0.29 + variant * 0.12, -0.5 + variant * 0.32)
        way.append((cx + 275 * x, cy + 275 * y, z))
    for front in (False, True):
        if not front:
            stroke(way, False, accent, 2.5)
        for curve in meridians + parallels:
            stroke(curve, front, ink if front else back, 0.5 if front else 0.35)
        if front:
            stroke(way, True, accent, 2.5)
            for k in (34, 91, 137, 191, 245):
                x, y, _ = way[k]
                g.dot(x, y, 4, accent)
    for u, v in (
        (0.22, 0.32),
        (1.57, -0.49),
        (1.82, 0.53),
        (2.86, 0.16),
        (0.79, -0.11),
    ):
        x, y, z = point(u, v)
        if z > 0:
            g.dot(x, y, 4.1, accent, ink, 1)
    # Red finite chord that tracks a changing angle in root coordinates.
    path = [
        point(0.24 + 2.54 * i / 100, 0.38 * sin(0.094 * i) - 0.03)[:2]
        for i in range(101)
    ]
    g.path(path, accent, 3.3)
    for i in (0, 25, 50, 75, 100):
        g.dot(*path[i], 4.4, accent, ink, 1.1)


def orb_scaled(g, variant, cx, cy, rad):
    """The projected sphere motif at a custom centre and radius."""
    ink = WHT if variant in (0, 2) else K
    back = ("#333333", "#DADADA", "#AB1020", "#DDDDDD")[variant]
    accent = (SIGNAL, RED, BLACK, RED)[variant]
    s = rad / 195.0
    tilt, spin = (0.31 + variant * 0.17, -0.38 + variant * 0.31)

    def point(a, b):
        x, y, z = projected(a, b, tilt, spin)
        return cx + rad * x, cy + rad * y, z

    def stroke(pts, front, col, lw):
        line = []
        for x, y, z in pts:
            if (z >= 0) == front:
                line.append((x, y))
            elif line:
                if len(line) > 1:
                    g.path(line, col, lw)
                line = []
        if len(line) > 1:
            g.path(line, col, lw)

    meridians = [
        [point(a * pi / 24, b * pi / 216) for b in range(-108, 109)] for a in range(48)
    ]
    parallels = [
        [point(a * pi / 225, b * pi / 32) for a in range(451)] for b in range(-15, 16)
    ]
    way = []
    scale = rad * 275.0 / 195.0
    for k in range(601):
        a = 2 * pi * k / 600
        x, y, z = projected(a, 0, 0.29 + variant * 0.12, -0.5 + variant * 0.32)
        way.append((cx + scale * x, cy + scale * y, z))
    for front in (False, True):
        if not front:
            stroke(way, False, accent, 2.5 * s)
        for curve in meridians + parallels:
            stroke(curve, front, ink if front else back, (0.5 if front else 0.35) * s)
        if front:
            stroke(way, True, accent, 2.5 * s)
            for k in (34, 91, 137, 191, 245):
                x, y, _ = way[k]
                g.dot(x, y, 4 * s, accent)
    for u, v in (
        (0.22, 0.32),
        (1.57, -0.49),
        (1.82, 0.53),
        (2.86, 0.16),
        (0.79, -0.11),
    ):
        x, y, z = point(u, v)
        if z > 0:
            g.dot(x, y, 4.1 * s, accent, ink, 1)
    path = [
        point(0.24 + 2.54 * i / 100, 0.38 * sin(0.094 * i) - 0.03)[:2]
        for i in range(101)
    ]
    g.path(path, accent, 3.3 * s)
    for i in (0, 25, 50, 75, 100):
        g.dot(*path[i], 4.4 * s, accent, ink, 1.1)


def cover(g, n):
    bg = (BLACK, WHT, RED, WHT)[n]
    ink = WHT if n in (0, 2) else K
    accent = (SIGNAL, RED, BLACK, RED)[n]
    g.box(0, 0, W, H, bg)
    g.box(L, 36, 10, 10, accent)
    g.text(L + 18, 45, "DOCXOLOGY     /     MIRAGE", 9, M, ink, tracking=0.4)
    g.text(
        R,
        45,
        ("RESEARCH REPORT", "METHODS", "CAUSAL STUDY", "DEVELOPMENT SWEEP")[n]
        + "    0"
        + str(n + 1),
        9,
        M,
        ink,
        "right",
        0.35,
    )
    g.line(L, 60, R, 60, ink, 0.75)
    title, size, kern = [
        ("MIRAGE", 128, -7.8),
        ("REMAP", 123, -7.1),
        ("Direction", 111, -5),
        ("Transfer", 112, -5.5),
    ][n]
    g.text(L - 4, 170, title, size, B, ink, tracking=kern, limit=R - L + 6)
    if n == 1:
        g.text(R, 167, "+ SPLICE", 24, B, RED, "right", -1)
    orb(g, n)
    subtitles = [
        ("Map inference and recovery", "in aliased graph environments"),
        ("Replay and intervention", "at a shared checkpoint"),
        ("When better directions lose", "under Adam"),
        ("Does the reversal travel", "across layouts?"),
    ]
    for j, s in enumerate(subtitles[n]):
        g.text(L - 1, 689 + 32 * j, s, 29, B, ink, tracking=-0.85, limit=R - L + 1)
    g.line(L, 751, R, 751, ink, 0.75)
    g.text(
        L,
        773,
        (
            "An independent audit of cognitive map learning",
            "A guide to row allocation, direction and optimizer state",
            "Four experiments in one development room",
            "Twelve development worlds, two observation tracks, five seeds",
        )[n],
        11.5,
        S,
        ink,
    )
    g.text(L, 803, "MIRAGE CONTRIBUTORS", 8.5, M, ink, tracking=0.25)
    g.text(R, 803, "DECEMBER 2026    /    RC 04", 8.5, M, ink, "right", 0.25)
    g.done()
