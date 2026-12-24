"""Graphical abstracts. All measured marks are read from the study tables."""

from collections import defaultdict
from datetime import date as _date
from statistics import mean
import yaml
from reportlab.pdfbase.pdfmetrics import stringWidth
from .graphics import (
    BLACK,
    K,
    L,
    R,
    RED,
    SIGNAL,
    WHT,
    GREY,
    BORDER,
    PALE,
    B,
    S,
    T,
    M,
    ROOT,
    read,
    robust,
    signed,
    cover,
    orb_scaled,
    Plate,
)


def hero(g, y, value, label, detail):
    g.text(L - 2, y, value, 66, B, RED, tracking=-3.2, limit=232)
    g.text(276, y - 36, label, 16, B, tracking=-0.38, limit=R - 276)
    g.para(276, y - 14, detail, width=R - 276, size=11.7, leading=14)


def main_abstract(g):
    g.top(
        "Graphical abstract",
        "Historical study",
        "A replay gap in five layouts",
        "If an optimizer moves the same amount, does it matter where that movement goes? We replayed a logit learner’s row distances on a signed-root learner.",
    )
    gap = robust("replay", "live")
    hero(
        g,
        234,
        signed(gap["mean"]),
        "percentage points recovered",
        "Computing budgets on the current path improved active-clone recovery in all 25 paired runs.",
    )
    g.line(L, 265, R, 265, K)
    g.heading(292, "How large was the gain in each layout?")
    g.text(
        L,
        310,
        "Active-clone recovery, live minus replay, in percentage points",
        10,
        S,
        GREY,
    )
    pairs = defaultdict(list)
    for r in read("robustness/pairs.csv"):
        if (r["study"], r["contrast"], r["metric"]) == ("replay", "live", "active"):
            pairs[r["layout"]].append(float(r["gain"]))
    assert len(pairs) == 5 and all(len(v) == 5 for v in pairs.values())

    def scale(v):
        return 136 + v * 13.6

    for tick in range(0, 26, 5):
        x = scale(tick)
        g.line(x, 339, x, 509, GREY if tick == 0 else BORDER, 0.65)
        g.text(x, 332, tick, 8, M, GREY, "center")
    for i, (label, values) in enumerate(pairs.items()):
        y = 358 + i * 33
        g.text(L, y + 3, label.title(), 11, B)
        g.line(scale(min(values)), y, scale(max(values)), y, GREY, 0.75)
        for j, v in enumerate(values):
            g.dot(scale(v), y + ((j % 3) - 1) * 3.4, 2.55, WHT, K, 1.1)
        g.box(scale(mean(values)) - 3.7, y - 3.7, 7.4, 7.4, RED)
        g.text(R, y + 3, signed(mean(values)), 10, M, RED, "right")
    g.dot(L + 3, 530, 2.6, WHT, K, 1)
    g.text(L + 13, 533, "One seed", 9, S)
    g.box(L + 92, 527, 6, 6, RED)
    g.text(L + 105, 533, "Layout mean", 9, S)
    g.text(R, 533, "Lines span the five observed seed values.", 9, S, GREY, "right")
    g.line(L, 554, R, 554, K)
    g.heading(582, "What closes the gap?")
    g.para(
        L,
        605,
        "Jointly reassigning the donor distances across actions gained "
        + signed(robust("replay", "joint")["mean"]).lstrip("+")
        + " points over direct replay. It used the recipient’s current requests, so it could correct targeting even without recovering a unique identity for each clone.",
        size=12.5,
        leading=16,
    )
    g.box(L, 662, R - L, 77, PALE)
    g.box(L, 662, 3, 77, RED)
    g.para(
        L + 14,
        684,
        "The five layouts share the same five seed labels. They are deliberate stress tests. A second score that gives every pose and action equal weight answers a different question. Both scores are reported.",
        R - L - 32,
        11.7,
        T,
        15,
    )
    g.link(L, 768, "Read the original study")
    g.text(
        R, 768, "Independent reconstruction and intervention study", 9, S, GREY, "right"
    )
    g.bottom(
        "Historical evidence   /   Paired runs at 2,000 updates", "01   /   ABSTRACT"
    )
    g.done()


def methods_abstract(g):
    g.top(
        "Graphical abstract",
        "Methods",
        "Where should movement go?",
        "Each action and source clone defines one row of next-state probabilities. Two optimizers may change the same total mass but put it in different places.",
    )
    g.heading(195, "01     Swap two decisions separately")
    g.text(
        L,
        215,
        "Illustration with three rows and four destinations. Bar length is movement.",
        10,
        S,
        GREY,
    )
    for j, (title, amounts, angles) in enumerate(
        [
            ("Starting policy", [0.75, 0.35, 0.53], [0, 1, 2]),
            ("New allocation", [0.35, 0.53, 0.75], [0, 1, 2]),
            ("New direction", [0.75, 0.35, 0.53], [2, 3, 0]),
        ]
    ):
        x = L + 176 * j
        g.text(x, 246, title, 11, B, K)
        for i, v in enumerate(amounts):
            y = 269 + 23 * i
            g.text(x, y + 2, str(i + 1), 8, M, GREY)
            g.box(x + 17, y - 4, 78, 7, PALE)
            g.box(x + 17, y - 4, v * 78, 7, RED if j == 1 else K)
            for k in range(4):
                hot = k == angles[i]
                g.dot(
                    x + 108 + k * 11,
                    y - 0.5,
                    3 if hot else 1.7,
                    (RED if j == 2 else K) if hot else BORDER,
                )
    g.text(
        L,
        346,
        "Each large dot marks the destination receiving mass in this simplified example.",
        10,
        S,
        GREY,
    )
    g.line(L, 365, R, 365, K)
    g.heading(393, "02     Repeat the choices during training")
    g.para(
        L,
        416,
        "Start from the logit policy. Change either component to the root choice, or change both. The four cells show gains in active-clone recovery relative to the all-logit policy.",
        size=12.6,
    )
    data = [
        0,
        float(robust("policy", "direction_at_L")["mean"]),
        float(robust("policy", "allocation_at_L")["mean"]),
        float(robust("policy", "joint_policy")["mean"]),
    ]
    for j, name in enumerate(("Logit direction", "Root direction")):
        g.text(264 + j * 179, 471, name, 10, B, K, "center")
    for i, name in enumerate(("Logit allocation", "Root allocation")):
        g.text(L, 512 + i * 58, name, 11, B, K)
        for j in (0, 1):
            x = 180 + j * 179
            y = 482 + i * 58
            v = data[2 * i + j]
            g.box(x, y, 169, 51, K if j == 1 else PALE)
            g.text(
                x + 84,
                y + 34,
                "Baseline" if i == j == 0 else signed(v) + " pp",
                19,
                B,
                WHT if j else K,
                "center",
                -0.4,
            )
    g.para(
        L,
        622,
        "The effect of allocation changes with direction. Switching to root allocation changes the score by "
        + signed(data[2])
        + " points under logit direction but "
        + signed(data[3] - data[1])
        + " under root direction. The combination matters.",
        size=12.6,
        leading=16,
    )
    g.line(L, 682, R, 682, K)
    g.heading(710, "03     Return to a common checkpoint")
    g.para(
        L,
        732,
        "SPLICE holds probabilities, inputs and selected optimizer history fixed. A branch estimates an immediate effect. Repeated policies also change the states seen later.",
        size=12.4,
        leading=16,
    )
    g.bottom(
        "Historical evidence   /   Five layouts and five paired seeds   /   pp = percentage points",
        "02   /   ABSTRACT",
    )
    g.done()


def direction_abstract(g):
    g.top(
        "Graphical abstract",
        "One room",
        "One change, two rankings",
        "Multiply Adam’s logit direction by a probability-dependent factor after updating its moments. The result depends on which movements we let that change influence.",
    )
    gain = {
        (r["track"], r["teacher"], r["budget"]): float(r["gain"])
        for r in read("direction/control_effects.csv")
        if r["panel"] == "repeated"
        and r["arm"] == "post"
        and r["reference"] == "logit"
        and r["horizon"] == "65"
    }
    g.text(
        L,
        194,
        "Prediction gain over ordinary logits after 65 updates",
        14,
        B,
        K,
        tracking=-0.25,
    )
    g.text(
        L,
        216,
        "Thousandths of a bit per transition. Positive values favor rescaling.",
        10,
        S,
        GREY,
    )
    for j, t in enumerate(("symbolic", "visual")):
        x = L + j * 264
        g.text(x, 262, t.title() + " observations", 12, B)
        g.line(x, 270, x + 242, 270, K)
        for a in range(-80, 21, 20):
            y = 324 - a * 1.78
            g.line(x + 51, y, x + 183, y, K if a == 0 else BORDER, 0.65)
            g.text(x + 21, y + 3, str(a).replace("-", "−"), 8, M, GREY, "right")
        for i, path in enumerate(("logit", "post")):
            left, right = x + 58, x + 175
            v1, v2 = gain[t, path, "free"], gain[t, path, "common"]
            a, b = 324 - 1.78 * v1, 324 - 1.78 * v2
            col = K if i == 0 else RED
            g.line(left, a, right, b, col, 1.6, () if not i else (4, 2))
            for u, v in [(left, a), (right, b)]:
                if i:
                    g.box(u - 3, v - 3, 6, 6, col)
                else:
                    g.dot(u, v, 3, col)
            g.text(
                left - 7,
                a + (2 if t == "visual" or not i else 7),
                signed(v1, 1),
                8.3,
                M,
                col,
                "right",
            )
            g.text(right + 8, b + (-3 if not i else 9), signed(v2, 1), 8.3, M, col)
        g.text(x + 58, 498, "Free", 10, B, K, "center")
        g.text(x + 175, 498, "Shared", 10, B, K, "center")
    g.dot(L + 4, 526, 3, K)
    g.text(L + 14, 529, "Start on the ordinary logit path", 9.7, S)
    g.box(L + 264, 523, 6, 6, RED)
    g.text(L + 278, 529, "Start on the rescaled path", 9.7, S)
    g.line(L, 551, R, 551, K)
    g.heading(580, "Why the distinction matters")
    g.para(
        L,
        604,
        "In the free condition each learner picks its own distance. In the shared condition, four branches move by the same amount in every row, using the smallest feasible proposal. Rescaling wins the second comparison even though its unrestricted update loses.",
        size=12.5,
        leading=16,
    )
    g.heading(687, "A local result with a long-run counterexample")
    g.para(
        L,
        711,
        "After 2,000 updates, rescaling assigned less probability to the correct successor than ordinary logits on both tracks. The short-run prediction result is conditional on the shared policy. A separate sweep tests its portability.",
        size=12.5,
        leading=16,
    )
    g.bottom(
        "Exploratory   /   One room, five training seeds and seven checkpoints per teacher",
        "03   /   ABSTRACT",
    )
    g.done()


def _cover_link(g, x, y, label, url, size=9.8, font=B, col=K, tracking=0):
    width = g.text(x, y, label, size, font, col, tracking=tracking)
    g.c.linkURL(
        url,
        (x, 842 - y - 3, x + width, 842 - y + 11),
        relative=0,
        thickness=0,
    )
    return width


def publication_cover(g, n, cfg):
    """The public-release cover: archival identifiers, author and citation."""
    paper = cfg["paper"]
    pub = cfg.get("publication", {})
    author = cfg.get("authors", [{}])[0]
    version = str(paper.get("version", "1.0.0"))
    iso = str(paper.get("date", "2026-12-24"))
    try:
        when = _date.fromisoformat(iso).strftime("%-d %B %Y")
    except ValueError:
        when = iso
    license_name = cfg.get("metadata", {}).get("license", pub.get("license", "CC-BY-4.0"))
    repo = pub.get("repository_url", "https://github.com/docxology/MIRAGE")
    if n == 0:
        tag = "RESEARCH REPORT 01"
        title, title_size, title_track = "MIRAGE", 88, -5.4
        plus = None
        subtitle = ("Map inference and recovery", "in aliased graph environments")
        doi = pub.get("doi", "DOI pending")
        vdoi = pub.get("version_doi", "")
        variant = 0
        bg, ink = BLACK, WHT
        blurb = (
            "An independent audit and controlled experimental study of spherical transition "
            "coordinates, perceptual aliasing, optimization allocation and cognitive-map inference."
        )
        cite_title = "MIRAGE: Map Inference and Recovery in Aliased Graph Environments"
        citation = (
            f"Friedman, D. A. (2026). {cite_title} (Version {version}) [Publication]. "
            f"Zenodo. https://doi.org/{doi}"
        )
        footer = "MIRAGE  ·  cognitive maps under perceptual aliasing  ·  open-source research"
    else:
        tag = "METHODS COMPANION 02"
        title, title_size, title_track = "REMAP", 84, -5.1
        plus = "+ SPLICE"
        subtitle = ("Replay and intervention", "at a shared checkpoint")
        doi = pub.get("companion_doi", "DOI pending")
        vdoi = pub.get("companion_version_doi", "")
        variant = 1
        bg, ink = WHT, K
        blurb = (
            "A formal methods companion on movement budgets, feasible allocation, direction, "
            "optimizer memory, state- and parameter-level interventions, and exact replay controls."
        )
        cite_title = "REMAP and SPLICE: Replay and Intervention at a Shared Checkpoint"
        citation = (
            f"Friedman, D. A. (2026). {cite_title} (Version {version}) [Publication]. "
            f"Zenodo. https://doi.org/{doi}"
        )
        footer = "REMAP + SPLICE  ·  movement, direction and optimizer state  ·  methods companion"

    # Upper title field and projected sphere.
    g.box(0, 0, 595.2756, 500, bg)
    g.box(L, 33, 9, 9, SIGNAL if n == 0 else RED)
    g.text(L + 16, 41, "DOCXOLOGY     /     MIRAGE", 9, B, ink, tracking=0.4)
    g.text(R, 41, tag, 8.8, M, RED if n == 0 else RED, "right", 0.35)
    g.line(L, 54, R, 54, ink, 0.75)
    g.text(L - 3, 143, title, title_size, B, ink, tracking=title_track, limit=R - L + 4)
    if plus:
        g.text(R, 141, plus, 25, B, RED, "right", -1.0)
    g.text(L - 1, 180, subtitle[0], 22, B, ink, tracking=-0.62, limit=R - L + 1)
    g.text(L - 1, 206, subtitle[1], 22, B, ink, tracking=-0.62, limit=R - L + 1)
    orb_scaled(g, variant, 300, 355, 119)

    # Lower metadata field.
    g.box(0, 500, 595.2756, 342, PALE)
    g.box(0, 497, 595.2756, 3, RED)
    g.text(L, 528, author.get("name", "MIRAGE contributors"), 15.5, B, K)
    aff = author.get("affiliation", "")
    orcid = author.get("orcid", "")
    who = aff + (f"  ·  ORCID {orcid}" if orcid else "")
    g.text(L, 545, who, 8.9, S, GREY, limit=R - L)
    stamp = f"Version {version}  ·  {when}  ·  License {license_name}"
    g.text(L, 561, stamp, 8.9, S, GREY, limit=R - L)
    g.text(R, 561, repo, 8.6, S, GREY, "right", limit=270)

    # Archival identifiers panel.
    g.box(L, 577, R - L, 62, WHT)
    g.box(L, 577, 3, 62, RED)
    g.text(L + 14, 593, "ARCHIVAL IDENTIFIERS", 7.7, B, RED, tracking=0.55)
    g.text(L + 14, 610, "Concept DOI", 9.1, S, GREY)
    _cover_link(g, L + 114, 610, doi, f"https://doi.org/{doi}", size=9.9, font=B, col=K)
    g.text(L + 14, 627, "Version DOI", 9.1, S, GREY)
    _cover_link(g, L + 114, 627, vdoi, f"https://doi.org/{vdoi}", size=9.9, font=B, col=K)
    g.text(R - 14, 610, "Cite for the series", 7.8, S, GREY, "right")
    g.text(R - 14, 627, "Cite for exact files", 7.8, S, GREY, "right")

    # About, citation and keywords.
    y = 659
    g.text(L, y, "ABOUT THIS PUBLICATION", 7.9, B, K, tracking=0.45)
    y = g.para(L, y + 13, blurb, width=R - L, size=9.0, leading=11.4, col=K) + 16
    g.line(L, y, R, y, BORDER, 0.55)
    y += 13
    g.text(L, y, "SUGGESTED CITATION", 7.9, B, K, tracking=0.45)
    y = g.para(L, y + 13, citation, width=R - L, size=8.5, leading=10.7, col=K) + 15
    g.text(L, y, "KEYWORDS", 7.9, B, K, tracking=0.45)
    kws = "  ·  ".join(cfg.get("keywords", []))
    g.para(L, y + 12, kws, width=R - L, size=7.6, leading=9.5, col=GREY)

    # Footer bar.
    g.box(0, 814, 595.2756, 28, BLACK)
    g.text(L, 832, footer, 7.5, S, WHT, limit=410)
    g.text(R, 832, f"{tag}  /  {version}", 7.4, M, WHT, "right")
    g.done()


def fronts(out):
    out.mkdir(exist_ok=True, parents=True)
    cfg = yaml.safe_load((ROOT / "manuscript/config.yaml").read_text(encoding="utf-8"))
    for i, (name, fn) in enumerate(
        [
            ("MIRAGE", main_abstract),
            ("REMAP-SPLICE", methods_abstract),
            ("Directions", direction_abstract),
        ]
    ):
        g = Plate(out / (name + ".pdf"), name + " | Cover and graphical abstract")
        if i < 2:
            publication_cover(g, i, cfg)
        else:
            cover(g, i)
        fn(g)
        g.close()
