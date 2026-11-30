import json

import pytest
from test_benchmark_study import IDENTITY

from benchmark import study


def test_supplied_content_reaches_only_assigned_arm_and_contradictory_abstentions_fail(
    tmp_path,
):
    run = tmp_path / "assessor"
    identity = {**IDENTITY, "harness": "omp"}
    slots = study.plan(run, identity, 92061, supplied_mode=True)["slots"]
    first = slots[0]
    for slot in slots[:2]:
        dest = tmp_path / slot["id"]
        study.export(run, slot["id"], dest)
        assert not (dest / ".omp").exists()
        message = study.first_message(run, slot["id"])
        assert study.digest(message) == slot["first_message_sha256"]
        files = {
            f.relative_to(dest).as_posix(): f.read_bytes()
            for f in (dest / "references").rglob("*")
            if f.is_file()
        }
        assert bool(files) is (slot["arm"] == "skills")
        assert slot["references_sha256"] == study.fixture_id(files)
    assert (tmp_path / slots[0]["id"] / "TASK.md").read_bytes() == (
        tmp_path / slots[1]["id"] / "TASK.md"
    ).read_bytes()
    preflight = dict(
        identity=identity,
        discovered_skills=[],
        isolated_worker=True,
        subscription_only=True,
        no_hooks_commands_or_subagents=True,
        preflight_reference="isolated simulation only",
        first_message_sha256=first["first_message_sha256"],
        references_sha256=first["references_sha256"],
    )
    with pytest.raises(ValueError, match="route qualification"):
        study.start(run, first["id"], preflight)
    receipt = run / "handoff-qualification.json"
    study.save(
        receipt,
        dict(
            decision="approved",
            purpose_ledger=True,
            zero_auxiliary_requests=True,
            manifest_sha256=study.digest((run / "manifest.json").read_bytes()),
            accounting_reference="simulation",
            protected_route_reference="simulation",
            owner_authorization_reference="simulation only",
        ),
    )
    preflight["handoff_qualification_sha256"] = study.digest(receipt.read_bytes())
    for override in (
        {"first_message_sha256": "mismatch"},
        {"references_sha256": "mismatch"},
        {"discovered_skills": ["pymc-modeling"]},
    ):
        with pytest.raises(ValueError, match="no start"):
            study.start(run, first["id"], {**preflight, **override})
    study.start(run, first["id"], preflight)
    assert not list(run.glob("*.result.json"))
    assert study.blind_packet(run) == []
    nulls = [s for s in slots if not s["handoff_applicable"]]
    assert len(nulls) == 4
    for slot, artifact, expected in zip(
        nulls,
        ("absent", "malformed", "contradiction", "lost-inbox"),
        (True, False, False, None),
        strict=True,
    ):
        # Isolate finish/report: these start records simulate reservations, not worker/route verification.
        reservation = run / f"{slot['id']}.start.json"
        if not reservation.exists():
            study.save(reservation, {"simulation": True})
        case = study.TASKS[slot["task"]](slot["seed"])
        answer = tmp_path / artifact / "answer.json"
        p = tmp_path / artifact / "handoff.json"
        if artifact != "lost-inbox":
            p.parent.mkdir()
            answer.write_text(json.dumps(case.answer))
        if artifact == "malformed":
            p.write_text("{")
        if artifact == "contradiction":
            p.write_text(json.dumps({"run_id": "a" * 32}))
        result = study.finish(
            run, slot["id"], "submitted", 1, "SIMULATION ONLY", answer, p
        )
        assert result["pass"] is (None if artifact == "lost-inbox" else True)
        assert result["handoff"]["reason"] == "not_applicable"
        assert result["joint"]["pass"] is expected
    packet = study.blind_packet(run)
    assert {row["joint"]["pass"] for row in packet} == {None, True, False}
    assert all(
        set(row)
        == {
            "case_id",
            "workflow",
            "handoff_applicable",
            "science",
            "selection",
            "handoff",
            "joint",
        }
        for row in packet
    )
    assert len({row["case_id"] for row in packet}) == 4
    summary = study.report(run)["tasks"]["pymc-mlflow"]
    assert summary["joint"]["balanced_assignment_p"] is None
    assert summary["joint_by_stratum"]["abstention"]["assigned_pairs"] == 2
    assert summary["joint_by_stratum"]["eligible"]["assigned_pairs"] == 4


def test_eligible_missing_observation_suppresses_complete_case_inference(tmp_path):
    run = tmp_path / "operator"
    slots = study.plan(run, {**IDENTITY, "harness": "omp"}, 11630, supplied_mode=True)[
        "slots"
    ]
    grouped = [s for s in slots if s["task"] == "pymc-modeling"]
    focal = grouped[0]
    answer = tmp_path / "answer.json"
    answer.write_text(json.dumps(study.TASKS[focal["task"]](focal["seed"]).answer))
    for slot in grouped[1:]:
        # Freeze the other eleven joint outcomes; the focal case alone controls completeness.
        study.save(
            run / f"{slot['id']}.result.json",
            {
                "pass": True,
                "reason": "graded",
                "handoff": study.handoff.record(True, "graded"),
                "joint": {"pass": True, "reason": "usable_handoff"},
            },
        )
    study.save(run / f"{focal['id']}.start.json", {"simulation": True})
    result = study.finish(
        run,
        focal["id"],
        "submitted",
        5,
        "isolated simulation",
        answer,
        tmp_path / "lost-inbox" / "handoff.json",
    )
    assert result["pass"] is True
    assert result["handoff"] == study.handoff.record(None, "intake_infrastructure")
    assert result["joint"]["pass"] is None
    summary = study.report(run)["tasks"]["pymc-modeling"]["joint"]
    assert summary["unresolved_pairs"] == 1
    assert summary["balanced_assignment_p"] is None


def test_observation_distinguishes_absent_file_from_unavailable_inbox(tmp_path):
    read = study.handoff.observe_submission
    assert read(tmp_path / "absent", 12) == (None, "missing")
    assert read(tmp_path / "not-transferred" / "absent", 12) == (
        None,
        "intake_infrastructure",
    )
    assert read(None, 12) == (None, "intake_infrastructure")
    leaf = tmp_path / "unusable-handoff"
    leaf.symlink_to(tmp_path / "nonexistent-target")
    assert read(leaf) == (None, "present")
    assert read(leaf, 12) == (None, "unsafe_file")
