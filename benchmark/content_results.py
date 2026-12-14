"""Assigned-case endpoints and randomization inference for supplied skill content."""

from collections import Counter
from itertools import combinations


def joint(science, artifact, applicable, absence):
    """Use three-valued AND; abstention requires verified absence, not an N/A grade."""
    delivery = artifact["pass"] if applicable else absence
    if delivery is False:
        return {
            "pass": False,
            "reason": "handoff_failed" if applicable else "unexpected_handoff",
        }
    if science["pass"] is False:
        return {"pass": False, "reason": "science_failed"}
    if delivery is None:
        return {
            "pass": None,
            "reason": "handoff_unknown" if applicable else "absence_unknown",
        }
    if science["pass"] is None:
        return {"pass": None, "reason": "science_unknown"}
    return {"pass": True, "reason": "usable_handoff" if applicable else "abstained"}


def _balanced_assignment_p(joints, observed):
    """Hold first/second outcomes fixed under the sharp null; randomize labels only."""
    # Differences are in execution order, *not* skills-minus-control order.
    deltas = [a["pass"] - b["pass"] for a, b in (p.values() for p in joints.values())]
    total = sum(deltas)
    # The statistic is six times the paired mean, so ties are exact integers.
    extreme = sum(
        abs(2 * sum(treated_first) - total) >= abs(observed)
        for treated_first in combinations(deltas, 3)
    )
    return extreme / 20


def _failures(records):
    """Count observed component failures, which may overlap within one attempt."""
    counts = {
        key: Counter()
        for key in ("science", "science_run_selection", "handoff", "abstention")
    }
    for r in records:
        if r["pass"] is False:
            counts["science"][r["reason"]] += 1
        selection = r.get("science_run_selection")
        if selection in {
            "wrong_run",
            "incorrect_abstention",
            "unexpected_run",
            "invalid_input",
        }:
            counts["science_run_selection"][selection] += 1
        if r["handoff"]["pass"] is False:
            counts["handoff"][r["handoff"]["reason"]] += 1
        if r["joint"]["reason"] == "unexpected_handoff":
            counts["abstention"]["unexpected_handoff"] += 1
    return {key: dict(counter) for key, counter in counts.items()}


def summarize(pairs, paired):
    """Only the full six-pair workflow has a balanced assignment test."""
    joints = {
        key: {arm: record["joint"] for arm, record in pair.items()}
        for key, pair in pairs.items()
    }
    summary = paired(joints)
    n = len(pairs)
    complete = summary["known_pairs"] == n
    summary["unresolved_pairs"] = n - summary["known_pairs"]
    summary["balanced_assignment_p"] = (
        _balanced_assignment_p(joints, summary["skills_wins"] - summary["control_wins"])
        if complete and n == 6
        else None
    )
    summary["task_fit"] = (
        "ceiling"
        if n and summary["both_pass"] == n
        else "floor"
        if n and summary["both_fail"] == n
        else None
    )
    result = {
        "joint": summary,
        "component_failures_by_arm": {
            arm: _failures(p[arm] for p in pairs.values())
            for arm in ("skills", "control")
        },
    }
    # Applicability is fixture truth, including for unseen attempts. It is not
    # determined from a participant's recommendation or artifact.
    strata = {"eligible": {}, "abstention": {}}
    for key, pair in pairs.items():
        applicable = pair["control"]["handoff"]["reason"] != "not_applicable"
        name = "eligible" if applicable else "abstention"
        strata[name][key] = joints[key]
    if strata["abstention"]:
        result["joint_by_stratum"] = {
            name: {
                **paired(group),
                "science": paired({key: pairs[key] for key in group}),
            }
            for name, group in strata.items()
        }
    return result
