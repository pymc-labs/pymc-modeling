"""Frozen H1/H4 qualification. All slot outcomes in this file are synthetic."""

import json
import os
from collections import Counter

import pytest
from test_benchmark_study import IDENTITY, preflight
from test_benchmark_tracked_handoff import tracking_payload

from benchmark import handoff, study

SCHEDULE = [
    ("pymc-modeling", 7229265987085887411),
    ("pymc-modeling", 2797566070375923040),
    ("pymc-mlflow", 4395831007920635271),
    ("pymc-modeling", 5380749594200711087),
    ("pymc-mlflow", 8375863019091255160),
    ("pymc-mlflow", 4654914671926303961),
]


def test_frozen_exports_and_original_grades(tmp_path):
    run = tmp_path / "run"
    manifest = study.plan(run, IDENTITY, 0, handoff_mode=True)
    slots = manifest["slots"]
    assert [(s["task"], s["seed"]) for s in slots[::2]] == SCHEDULE
    assert Counter(s["arm"] for s in slots[::2]) == {"skills": 3, "control": 3}
    for first, second in zip(slots[::2], slots[1::2], strict=True):
        assert (
            first["fixture_sha256"] == second["fixture_sha256"]
            and first["arm"] != second["arm"]
        )
        case = study.TASKS[first["task"]](first["seed"])
        dest = tmp_path / first["id"]
        study.export(run, first["id"], dest)
        for name, data in case.inputs.items():
            assert (dest / name).read_bytes() == data
        assert (dest / "TASK.md").read_text().startswith(case.prompt.rstrip() + "\n")
        assert (dest / "handoff_model.py").is_file()
        assert "handoff.json" in (dest / "TASK.md").read_text()
        assert case.grade(case.answer) and not case.grade({})
    with pytest.raises(ValueError, match="fixes seed"):
        study.plan(tmp_path / "bad", IDENTITY, 1, handoff_mode=True)


def test_controller_keeps_both_endpoints_and_pair_denominators(tmp_path, monkeypatch):
    pytest.importorskip("pymc")
    from contextlib import contextmanager

    scratch = handoff.tempfile.TemporaryDirectory
    run = tmp_path / "run"
    slots = study.plan(run, IDENTITY, 0, handoff_mode=True)["slots"]
    empty = study.report(run)["tasks"]["pymc-mlflow"]
    assert empty["assigned_pairs"] == 3 and empty["handoff"]["assigned_pairs"] == 2
    assert empty["handoff"]["assigned_difference_bounds"] == [-1, 1]
    with pytest.raises(ValueError, match="route qualification"):
        study.start(run, slots[0]["id"], preflight(slots[0]))
    approval_file = run / "handoff-qualification.json"
    approval = dict(
        decision="approved",
        purpose_ledger=True,
        zero_auxiliary_requests=True,
        manifest_sha256=study.digest((run / "manifest.json").read_bytes()),
        accounting_reference="test/ledger",
        protected_route_reference="test/protection",
        owner_authorization_reference="test/simulation-only",
    )
    for changed in (
        {"decision": "blocked"},
        {"purpose_ledger": False},
        {"owner_authorization_reference": ""},
        {"manifest_sha256": "different assignment"},
    ):
        approval_file.write_text(json.dumps({**approval, **changed}))
        with pytest.raises(ValueError, match="route qualification"):
            study.start(
                run,
                slots[0]["id"],
                {
                    **preflight(slots[0]),
                    "handoff_qualification_sha256": study.digest(
                        approval_file.read_bytes()
                    ),
                },
            )
    approval_file.write_text(json.dumps(approval))
    approval_sha = study.digest(approval_file.read_bytes())
    for idx, s in enumerate(slots):
        study.start(
            run,
            s["id"],
            {**preflight(s), "handoff_qualification_sha256": approval_sha},
        )
        answer = tmp_path / "answer.json"
        artifact = tmp_path / "handoff.json"
        case = study.TASKS[s["task"]](s["seed"])
        answer.write_text(json.dumps(case.answer))
        artifact.write_text("{")
        status, sec = "submitted", 4
        if idx in (
            0,
            1,
        ):  # Science succeeds despite consumer scratch creation/cleanup faults.

            @contextmanager
            def unavailable_scratch(*args, **kwargs):
                if idx == 0:
                    raise OSError("no space for consumer scratch")
                with scratch(*args, **kwargs) as directory:
                    yield directory
                raise OSError("cannot finish consumer scratch cleanup")
        elif idx in (2, 3):  # A failed attempt versus a broken worker.
            status, sec = ("timeout", 900) if idx == 2 else ("infrastructure", 5)
            artifact = answer = None
        elif idx in (4, 5):  # N/A even if the answer and artifact are both wrong.
            answer.write_text("{}")
        elif idx in (6, 7):  # Delivered files after deadline: both fail without reload.
            sec = 901
        elif idx in (
            8,
            9,
        ):  # Real reload paired against science-only, opposite outcomes.
            if s["arm"] == "skills":
                answer.unlink()
                answer.symlink_to(artifact)
                artifact.write_text(json.dumps(tracking_payload(case)))
            else:
                artifact.write_text("NaN")
        else:  # Both forecasts wrong, both artifacts absent; selection is still observable.
            answer.write_text(
                json.dumps(
                    {
                        "run_id": case.answer["run_id"]
                        if s["arm"] == "skills"
                        else "0" * 32
                    }
                )
            )
            artifact = None
        with monkeypatch.context() as patch:
            if idx in (0, 1):
                patch.setattr(
                    handoff.tempfile, "TemporaryDirectory", unavailable_scratch
                )
            r = study.finish(
                run, s["id"], status, sec, "offline-test", answer, artifact
            )
        if idx in (0, 1):
            assert r["pass"] and r["handoff"]["pass"] is None
            assert r["handoff"]["reason"] == "consumer_infrastructure"
        if idx in (8, 9):
            assert (r["pass"], r["handoff"]["pass"]) == (
                (False, True) if s["arm"] == "skills" else (True, False)
            )
        if idx in (4, 5):
            assert r["pass"] is False and r["handoff"]["reason"] == "not_applicable"
        if answer is not None and answer.is_symlink():
            answer.unlink()
    rows = study.report(run)["tasks"]
    grouped = rows["pymc-modeling"]
    tracking = rows["pymc-mlflow"]
    assert grouped["both_pass"] == 1 and grouped["both_fail"] == 1
    assert grouped["handoff"]["both_fail"] == 1
    assert tracking["control_wins"] == tracking["handoff"]["skills_wins"] == 1
    assert tracking["both_fail"] == 2 and tracking["assigned_pairs"] == 3
    assert tracking["science_run_selection_by_arm"]["control"]["wrong_run"] == 1
    assert tracking["science_run_selection_by_arm"]["skills"]["correct_run"] == 1
    assert tracking["eligible_handoff_reasons_by_science_selection"] == {
        "control": {
            "wrong_run": {"missing": 1},
            "correct_run": {"invalid_transport": 1},
        },
        "skills": {"unobserved": {"ok": 1}, "correct_run": {"missing": 1}},
    }
    assert (
        tracking["handoff"]["assigned_pairs"] == 2
        and tracking["handoff"]["not_applicable_pairs"] == 1
    )
    assert tracking["handoff"]["assigned_difference_bounds"] == [0.5, 0.5]


def test_unsafe_input_is_not_opened_or_credited(tmp_path):
    regular = tmp_path / "regular"
    regular.write_text("{}")
    link = tmp_path / "link"
    link.symlink_to(regular)
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    oversize = tmp_path / "huge"
    oversize.touch()
    with oversize.open("wb") as f:
        f.truncate(handoff.MAX_BYTES + 1)
    for path, reason in [
        (link, "unsafe_file"),
        (fifo, "unsafe_file"),
        (tmp_path, "unsafe_file"),
        (oversize, "oversize"),
        (None, "missing"),
    ]:
        assert handoff.read_submission(path, handoff.MAX_BYTES) == (None, reason)


@pytest.mark.parametrize("operation", ["open", "fstat"])
def test_inbox_device_errors_are_unknown_not_bad_submissions(
    tmp_path, monkeypatch, operation
):
    import errno

    p = tmp_path / "intake"
    p.write_text("{}")

    def broken(*args, **kwargs):
        raise OSError(errno.EIO, "device fault")

    with monkeypatch.context() as patch:
        patch.setattr(os, operation, broken)
        assert study.score_file(p, None) == (None, "intake_infrastructure", None)
        assert handoff.assess("pymc-modeling", 0, p, object()) == handoff.record(
            None, "intake_infrastructure"
        )
