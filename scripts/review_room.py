"""Build the one-room, five-seed supplement from checked diagnostic and fit records."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean

from mirage import diagnostics
from mirage.validation import checked_read

ROOM = "rooms-80-5-0"
TRACKS = ("symbolic", "visual")
SEEDS = range(5)
PAIRS = (
    ("Signed roots − logits", "root", "logit"),
    ("Movement-matched roots − logits", "root_matched", "logit"),
    ("Rescaled − logits", "post", "logit"),
    ("Matched rescaling − logits", "post_match", "logit"),
    ("Rescaled − shuffled", "post", "post_shuffle"),
    ("Matched rescaling − matched shuffle", "post_match", "post_shuffle_match"),
    ("Logit allocation, root direction − LL", "LR", "LL"),
    ("Root allocation, logit direction − LL", "RL", "LL"),
    ("Root direction at root allocation", "RR", "RL"),
    ("Root allocation at root direction", "RR", "LR"),
    ("Live allocation − direct replay", "RRR", "DDD"),
    ("Joint reassignment − direct replay", "coherent", "DDD"),
    ("Joint reassignment − live allocation", "coherent", "RRR"),
)


def render(directory: Path) -> str:
    records = checked_read(directory)
    fits = {
        (r["track"], r["seed"], r["arm"]): r
        for r in records
        if r["world"] == ROOM
        and not r.get("reused_from")
        and r["study"] != "local"
        and r["status"] == "complete"
        and r.get("updates") == 2000
    }

    def scores(t, a):
        return [100 * fits[t, s, a]["fresh_mass"] for s in SEEDS]

    def delta(t, a, b):
        return [x - y for x, y in zip(scores(t, a), scores(t, b), strict=True)]

    def sign(x):
        return f"{x:+.2f}"

    def estimate(t, a, b):
        x = delta(t, a, b)
        return f"{sign(fmean(x))} ({sum(v > 0 for v in x)}/5)"

    def tab(*fields):
        return "| " + " | ".join(str(x) for x in fields) + " |"

    parts = [
        "# Does rescaling Adam’s direction recover the map?",
        "## Development evidence from one room",
        "All comparisons use the same 80-pose room, the same training walks and five matched initial seeds per observation track. We selected this room to reproduce a failed exchange test. The room is part of the development set. It contributes no observations to the held-out estimator.",
        "The score is the probability mass assigned to the true successor, averaged uniformly over 240 pose–action pairs. It counts uncovered pairs as zero. The earlier 14.37-point replay gap used a different score, active-clone recovery.",
        "## Within-seed comparisons",
        "Entries give the mean difference in percentage points and the number of positive seed differences. Positive favors the first method. L denotes logits, R denotes roots. For the two-letter policies, the first letter selects movement allocation and the second selects direction.",
        "\n".join(
            [
                tab("Contrast", "Symbolic", "Visual codes"),
                tab("---", "---:", "---:"),
                *[
                    tab(label, *(estimate(t, a, b) for t in TRACKS))
                    for label, a, b in PAIRS
                ],
            ]
        ),
    ]
    detail = [
        tab("Track", "Seed", "Logits", "Scaled", "Matched", "Matched shuffle", "Roots"),
        tab("---", "---:", "---:", "---:", "---:", "---:", "---:"),
    ]
    for t in TRACKS:
        for s in SEEDS:
            detail.append(
                tab(
                    t.title(),
                    s,
                    *(
                        f"{scores(t, a)[s]:.2f}"
                        for a in (
                            "logit",
                            "post",
                            "post_match",
                            "post_shuffle_match",
                            "root",
                        )
                    ),
                )
            )
    parts.extend(
        [
            "## Individual runs",
            "Correct successor mass at update 2,000, in percent.",
            "\n".join(detail),
        ]
    )
    maxerr = max(
        fits[t, s, a]["mean_movement_error"]
        for t in TRACKS
        for s in SEEDS
        for a in ("post_match", "post_shuffle_match", "root_matched")
    )
    if not all(
        fits[t, s, a]["sha256"] == fits[t, s, b]["sha256"]
        for t in TRACKS
        for s in SEEDS
        for a, b in (("post_unit", "logit"), ("donor", "logit"), ("self", "RRR"))
    ):
        raise ValueError("exact regression control mismatch")
    parts.append(
        f"The largest run-level mean absolute difference from the requested mean row displacement among the three matched arms was {maxerr:.3g}. This aggregate check does not establish row-by-row agreement. All ten unit-scale, donor and self-playback checks matched their respective reference transition hashes for each control."
    )
    for t in TRACKS:
        changes = delta(t, "post", "logit")
        omit = [fmean(changes[:i] + changes[i + 1 :]) for i in SEEDS]
        parts.append(
            f"{t.title()} rescaling minus logits ranged from {sign(min(changes))} to {sign(max(changes))} points. Dropping one training seed at a time placed the mean between {sign(min(omit))} and {sign(max(omit))} points."
        )
    parts.extend(
        [
            "## Local direction and allocation",
            "The following table holds the pre-update state, minibatch and common budget fixed. It averages warm-history immediate effects equally over seven checkpoints within each seed and then over five seeds, separately for each teacher. Values are reductions in predictive loss in thousandths of a bit per prediction. Positive favors the root component. Allocation and direction sum to the total before rounding.",
        ]
    )
    table = [
        tab("Track", "Teacher", "Allocation", "Direction", "Interaction", "Total"),
        tab("---", "---", "---:", "---:", "---:", "---:"),
    ]
    support = []
    prospect = []
    for t in TRACKS:
        groups = []
        common = []
        observed = Counter()
        for s in SEEDS:
            directory_cell = directory / "cells" / t / ROOM / str(s)
            groups.extend(
                diagnostics._factorial(directory_cell / "probes-probes.csv.gz")
            )
            common.extend(
                diagnostics._prospective(directory_cell / "probes-prospective.csv.gz")
            )
            observed.update(
                r["status"]
                for r in diagnostics.exchanges(
                    directory_cell / "exchange-exchange.csv.gz"
                )
            )
        for teacher in "LR":
            records_at_state = [
                r
                for r in groups
                if r["teacher"] == teacher
                and r["policy"] == "warm"
                and r["outcome"] == "post"
            ]
            if len(records_at_state) != 35:
                raise ValueError("missing checkpoint")
            table.append(
                tab(
                    t.title(),
                    teacher,
                    *(
                        f"{1000 * fmean(r[k] for r in records_at_state):+.4f}"
                        for k in ("allocation", "direction", "interaction", "total")
                    ),
                )
            )
        support.append(
            tab(
                t.title(),
                *(
                    observed[k]
                    for k in (
                        "estimated",
                        "no_feasible_swap",
                        "no_candidates",
                        "equal_budgets",
                    )
                ),
                sum(observed.values()),
            )
        )
        for a in ("post", "post_shuffle", "sqrt_signal_logit", "root"):
            diffs = [r["gain_bits"] for r in common if r["arm"] == a and r["estimable"]]
            prospect.append(
                tab(
                    t.title(),
                    a,
                    len(diffs),
                    f"{1000 * fmean(diffs):+.4f}"
                    if len(diffs) == 35
                    else "unavailable",
                )
            )
    horizon = [
        tab("Track", "Learner", "Gain at update 2,000", "Positive seeds"),
        tab("---", "---", "---:", "---:"),
    ]
    for track in TRACKS:
        for arm in ("post", "root"):
            values = [
                1000
                * (
                    fits[track, s, "logit"]["independent"]
                    - fits[track, s, arm]["independent"]
                )
                for s in SEEDS
            ]
            horizon.append(
                tab(
                    track.title(),
                    arm,
                    f"{fmean(values):+.4f}",
                    f"{sum(v > 0 for v in values)}/5",
                )
            )
    parts.extend(
        [
            "\n".join(table),
            "The endpoint comparisons follow diverging learner trajectories. They cannot by themselves identify the better direction at a common state. The checkpoint comparison is a local intervention on a feasible shared budget, which may be smaller than the teacher’s proposal.",
            "## Same movement in every row",
            "Here all five proposals start from the logit teacher. Every comparison fixes the amount moved in each row. The value is the loss of the logit proposal minus the loss of the indicated direction in thousandths of a bit per prediction. A positive value favors the alternative. An estimate requires all 35 checkpoint–seed combinations.",
            "\n".join(
                [
                    tab("Track", "Direction", "Measured", "Gain"),
                    tab("---", "---", "---:", "---:"),
                    *prospect,
                ]
            ),
            "## The ranking reverses at the endpoint",
            "Here the same independent 8,192-transition probe is scored in the same units using the fully trained models. Each loss resets the filter every 32 transitions. Positive values favor the alternative over ordinary logits. The two contrasts differ in state, optimizer history and treatment duration.",
            "\n".join(horizon),
            "The immediate gain from rescaling does not establish a training benefit. Likewise, a native-rate root proposal on a logit trajectory does not represent a trained signed-root model. The [follow-up experiment](direction.md) varies the teacher and proposal rate at fixed row movement, then measures persistence over 16 more updates.",
            "## Exchange eligibility",
            "\n".join(
                [
                    tab(
                        "Track",
                        "Measured",
                        "Blocked",
                        "No candidates",
                        "Equal budgets",
                        "Scheduled",
                    ),
                    tab("---", "---:", "---:", "---:", "---:", "---:"),
                    *support,
                ]
            ),
            "Each track schedules five seeds, two teachers, six checkpoints and two pair orderings. Only a change in allocation has a measurable exchange effect. Infeasibility can depend on the learned state. A mean over feasible exchanges can therefore describe a different population from the full schedule.",
            "## Scope",
            "This is one room. Five training seeds do not supply five independent layouts. Visual codes can separate or merge underlying symbols and change the available information. A difference across tracks cannot identify the effect of pixels alone. No unmeasured effect is filled with zero. See the [analysis rules](statistics.md), [checkpoint formulas](diagnostics.md) and [recovery evidence](recovery.md).",
        ]
    )
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(render(args.directory), encoding="utf8")
