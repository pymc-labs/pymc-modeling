"""Synthetic complete and incomplete six-pair tables; no participant evidence."""

import json

import pytest

from benchmark import study
from benchmark.content_results import joint


@pytest.mark.parametrize(
    "science,delivery,expected",
    [
        (True, True, True),
        (True, False, False),
        (False, True, False),
        (False, False, False),
        (True, None, None),
        (None, True, None),
        (False, None, False),
        (None, False, False),
        (None, None, None),
    ],
)
def test_joint_requires_both_components(science, delivery, expected):
    answer = {"pass": science, "reason": "graded"}
    for applicable in (False, True):
        artifact = {
            "pass": delivery if applicable else None,
            "reason": "graded" if applicable else "not_applicable",
        }
        grade = joint(answer, artifact, applicable, False if applicable else delivery)
        assert grade["pass"] is expected
        if not applicable and delivery is False:
            assert grade["reason"] == "unexpected_handoff"


def _record(science, handoff=True, *, reason=None, selection=None, absent=True):
    applicable = reason != "not_applicable"
    r = {"pass": science, "reason": "infrastructure" if science is None else "graded"}
    r["handoff"] = {
        "pass": handoff if applicable else None,
        "reason": reason or "ok",
    }
    if selection is not None:
        r["science_run_selection"] = selection
    r["joint"] = joint(r, r["handoff"], applicable, absent)
    return r


def _report(tmp_path, pairs, tracking=False):
    """Use the real paired estimator and report's manifest-order reconstruction."""
    task = "pymc-mlflow" if tracking else "pymc-modeling"
    slots = []
    for i, (skills, control) in enumerate(pairs):
        order = (("skills", skills), ("control", control))
        for arm, record in order if i % 2 == 0 else reversed(order):
            slot_id = f"{i}-{arm}"
            slots.append(
                {
                    "id": slot_id,
                    "task": task,
                    "arm": arm,
                    "pair": f"fixture-{i}",
                    "handoff_applicable": not tracking or i < 4,
                }
            )
            if record is not None:
                (tmp_path / f"{slot_id}.result.json").write_text(json.dumps(record))
    manifest = dict(protocol=3, identity={}, revision={}, pilot=False, slots=slots)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return study.report(tmp_path)["tasks"][task]


@pytest.mark.parametrize(
    "skills,control,p,fit",
    [(True, False, 0.1, None), (True, True, 1, "ceiling"), (False, False, 1, "floor")],
)
def test_exact_balanced_all_wins_or_ties(tmp_path, skills, control, p, fit):
    pairs = [(_record(skills), _record(control))] * 6
    result = _report(tmp_path, pairs)["joint"]
    difference = int(skills) - int(control)
    assert result["assigned_difference_bounds"] == [difference, difference]
    assert result["balanced_assignment_p"] == p
    assert result["task_fit"] == fit


def _mixed():
    # First-minus-second by position: +1, +1, +1, -1, 0, -1. Skills goes
    # first on 0, 2, 4. The observed four wins and one loss give a sum of 3.
    return [
        (_record(x), _record(y))
        for x, y in [
            (True, False),
            (False, True),
            (True, False),
            (True, False),
            (True, True),
            (True, False),
        ]
    ]


def test_exact_balanced_randomization_preserves_first_positions(tmp_path):
    result = _report(tmp_path, _mixed())["joint"]
    assert result["known_pair_difference"] == 0.5
    assert result["assigned_difference_bounds"] == [0.5, 0.5]
    # Positive tail: choose all three +1s, or two +1s and the zero (3 ways).
    # The complement assignments give the negative tail, hence 8 of 20.
    assert result["balanced_assignment_p"] == 0.4


def test_unobserved_slot_bounds_the_assigned_effect_without_testing(tmp_path):
    pairs = _mixed()
    pairs[0] = (None, pairs[0][1])
    row = _report(tmp_path, pairs)
    result = row["joint"]
    assert result["balanced_assignment_p"] is None
    assert result["known_pair_difference"] == 2 / 5
    assert result["assigned_difference_bounds"] == [2 / 6, 3 / 6]
    assert result["unresolved_pairs"] == 1
    assert row["component_failures_by_arm"]["skills"]["science"] == {"graded": 1}


def test_tracking_strata_and_distinct_failure_reasons(tmp_path):
    good = _record(True, selection="correct_run")
    no_run = _record(True, reason="not_applicable", selection="correct_abstention")
    pairs = [
        (_record(True, False, reason="altered_draws", selection="correct_run"), good),
        (_record(False, selection="wrong_run"), good),
        (good, good),
        (good, good),
        (
            _record(
                False, reason="not_applicable", selection="unexpected_run", absent=False
            ),
            no_run,
        ),
        (no_run, _record(True, reason="not_applicable", absent=None)),
    ]
    result = _report(tmp_path, pairs, tracking=True)
    strata = result["joint_by_stratum"]
    eligible, abstention = strata["eligible"], strata["abstention"]
    assert eligible["assigned_pairs"] == 4
    assert eligible["assigned_difference_bounds"] == [-0.5, -0.5]
    assert abstention["assigned_pairs"] == 2 and abstention["known_pairs"] == 1
    assert abstention["assigned_difference_bounds"] == [-0.5, 0]
    assert abstention["science"]["both_pass"] == 1
    assert result["joint"]["balanced_assignment_p"] is None
    assert result["component_failures_by_arm"]["skills"] == {
        "science": {"graded": 2},
        "science_run_selection": {"wrong_run": 1, "unexpected_run": 1},
        "handoff": {"altered_draws": 1},
        "abstention": {"unexpected_handoff": 1},
    }
