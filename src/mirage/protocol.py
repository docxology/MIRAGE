"""The fixed experiment roster. Namespaces are essential: RRR is not RR."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Job:
    mode: str
    code: str
    arms: tuple[str, ...]
    study: str


def roster(steps: int = 2000) -> list[Job]:
    jobs: list[Job] = []

    def add(group, mode, names):
        for x in names.split():
            jobs.append(Job(mode, x, (x,), group))

    add("mechanism", "fit", "logit root root_matched")
    add(
        "prospective",
        "fit",
        "post post_match post_shuffle post_shuffle_match post_unit",
    )
    add("baselines", "fit", "em eg")
    add("replay", "replay", "donor RRR DDD self coherent")
    add("baselines", "neural", "gru transformer")
    add(
        "mechanism",
        "fit",
        "guard veto guard_early guard_late clear abs_memory gauge logit_matched guard_matched guard_slow veto_slow clear_slow abs_slow rare_guard common_guard",
    )
    for cmd, pair in [
        ("pair_guard", "root_vs_guard row_guard"),
        ("pair_logit", "root_vs_logit row_logit"),
        ("fixed", "fixed_root fixed_logit"),
        ("rate_pair_logit", "rate_root_vs_logit rate_logit"),
        ("rate_pair_guard", "rate_root_vs_guard rate_guard"),
    ]:
        jobs.append(Job("fit", cmd, tuple(pair.split()), "mechanism"))
    add(
        "mechanism",
        "fit",
        "hell_root hell_guard hell_veto hell_abs half_root half_logit twice_root twice_logit p_signal_root p_signal_guard sqrt_signal_logit rotate_root rotate_logit pool_root pool_logit",
    )
    for prefix in ("eps12_", "eps300_"):
        add(
            "mechanism",
            "fit",
            " ".join(
                prefix + x
                for x in ("root", "logit", "p_signal_root", "sqrt_signal_logit")
            ),
        )
    add("branches", "policy", "LL LR RL RR LLF LRF RLF RRF")
    add(
        "replay",
        "replay",
        "RDD DRR RRD RDR DDR DRD RRM RRV RRZ DDZ rank Dswap Rswap Dlate Rlate Dearly Rearly online32 D100 R100 D500 R500 posterior usage random soft marginal Dblock Rblock Dhalf D128lag fix_DRR pose gini midonly midout fix_RRV",
    )
    if steps == 2000:
        for mode in ("probes", "extra", "exchange"):
            add("local", mode, mode)
    return jobs


# Six reference fits are deliberately shared across studies and flagged as such.
LINKS = {
    "logit": "logit",
    "root_matched": "root_matched",
    "rate_logit": "rate_logit",
    "rate_root_vs_logit": "rate_root_vs_logit",
    "live": "RRR",
    "replay": "DDD",
}


def slots(steps: int = 2000) -> list[tuple[str, str]]:
    return [(j.study, a) for j in roster(steps) for a in j.arms] + [
        ("branches", arm) for arm in LINKS
    ]


def selected(steps: int, only: tuple[str, ...]) -> list[Job]:
    """Dependency closure in canonical launch order, including playback invariants."""
    jobs = roster(steps)
    if not only:
        return jobs
    chosen = set(only)
    if chosen - {j.code for j in jobs}:
        raise ValueError("unknown arm")
    for j in reversed(jobs):
        if j.code not in chosen:
            continue
        if j.study == "local":
            chosen.add("root_matched")
        if j.mode == "replay":
            chosen.add("donor")
            if j.code in ("self", "Rswap", "Rlate", "Rearly", "Rblock"):
                chosen.add("RRR")
        if j.code in ("guard_matched", "logit_matched"):
            chosen.add("root")
        if j.code not in (
            "gru",
            "transformer",
            "root",
            "em",
            "eg",
            "post",
            "post_shuffle",
        ):
            chosen.add("logit")
    return [j for j in jobs if j.code in chosen]


def required_logs(job: Job) -> set[str]:
    if job.mode == "neural":
        return set()
    if job.study == "local":
        return {job.code + "-" + job.code + ".csv.gz"} | (
            {"probes-prospective.csv.gz"} if job.code == "probes" else set()
        )
    suffix = (
        "policy"
        if job.mode == "policy"
        else "measures"
        if job.mode == "replay" and job.code != "donor"
        else "steps"
    )
    result = {arm + "-" + suffix + ".csv.gz" for arm in job.arms}
    if job.code.startswith("fix_"):
        result.add(job.code + "-changes.csv.gz")
    if job.code in ("usage", "posterior", "marginal", "pose", "soft"):
        result.add(job.code + "-align.csv.gz")
    return result
