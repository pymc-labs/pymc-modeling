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
        answer = tmp_path / "answer.json"
        answer.write_text(json.dumps(case.answer))
        p = tmp_path / artifact / "handoff.json"
        if artifact != "lost-inbox":
            p.parent.mkdir()
        if artifact == "malformed":
            p.write_text("{")
        if artifact == "contradiction":
            p.write_text(json.dumps({"run_id": "a" * 32}))
        result = study.finish(
            run, slot["id"], "submitted", 1, "SIMULATION ONLY", answer, p
        )
        assert result["pass"] and result["handoff"]["reason"] == "not_applicable"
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
