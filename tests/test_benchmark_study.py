import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from benchmark import study
from benchmark.case import close

IDENTITY = dict(
    harness="claude",
    harness_version="fixture-cli-1",
    model="offline-test",
    runtime="fixture-runtime",
    tool_policy="fixture-policy",
    billing_route="offline-test-only",
)


def preflight(slot):
    return dict(
        identity=IDENTITY,
        discovered_skills=sorted(study.TASKS) if slot["arm"] == "skills" else [],
        subscription_only=True,
        isolated_worker=True,
        no_hooks_commands_or_subagents=True,
        preflight_reference="test-only; not a real worker",
    )


def test_pilot_freezes_comparable_instances(tmp_path):
    m = study.plan(tmp_path / "private", IDENTITY, 7123, pilot=True)
    assert len(m["slots"]) == 4 and {s["task"] for s in m["slots"]} == set(study.PILOT)
    for left, right in zip(m["slots"][::2], m["slots"][1::2]):
        assert left["arm"] != right["arm"]
        for key in ["task", "seed", "fixture_sha256", "pair"]:
            assert left[key] == right[key]
    assert m["slots"][0]["arm"] != m["slots"][2]["arm"]
    assert study.plan(tmp_path / "other", IDENTITY, 7123, pilot=True) == m
    with pytest.raises(FileExistsError):
        study.plan(tmp_path / "private", IDENTITY, 7231, pilot=True)
    with pytest.raises(ValueError):
        study.plan(tmp_path / "wide", IDENTITY, 1, repeats=2, pilot=True)


def test_report_reconciles_assigned_arms(tmp_path):
    run = tmp_path / "private"
    task = "prior-elicitation"
    m = study.plan(run, IDENTITY, 11, repeats=7, tasks=[task])
    # First three known pairs: win, loss, tie. Fourth only control known and
    # fails; fifth only skills known and fails. Sixth both fail, seventh unstarted.
    outcome = [
        dict(skills=1, control=0),
        dict(skills=0, control=1),
        dict(skills=1, control=1),
        dict(skills=None, control=0),
        dict(skills=0, control=None),
        dict(skills=0, control=0),
    ]
    for idx, slot in enumerate(m["slots"][:-2]):
        slot_id = slot["id"]
        wanted = outcome[idx // 2][slot["arm"]]
        if wanted is None:
            study.finish(run, slot_id, "unavailable", 0, "test/worker-unavailable")
            with pytest.raises(ValueError, match="closed"):
                study.start(run, slot_id, preflight(slot))
            continue
        study.start(run, slot_id, preflight(slot))
        path = tmp_path / (slot_id + ".json")
        if wanted:
            path.write_text(json.dumps(study.TASKS[task](slot["seed"]).answer))
        elif idx // 2 == 5:
            path.write_text("{}")  # completed but wrong
        if wanted == 0 and idx // 2 == 0:
            status, seconds, answer = "timeout", 900, None
        else:
            status, seconds, answer = "submitted", 20, path
        result = study.finish(run, slot_id, status, seconds, "test/intake", answer)
        assert result["pass"] is bool(wanted)
        with pytest.raises(FileExistsError):
            study.finish(run, slot_id, status, seconds, "test/retry", answer)
    report = study.report(run)
    row = report["tasks"][task]
    assert [
        row[k]
        for k in (
            "assigned_pairs",
            "known_pairs",
            "skills_wins",
            "control_wins",
            "ties",
        )
    ] == [7, 4, 1, 1, 2]
    assert row["known_pair_difference"] == 0
    assert row["assigned_difference_bounds"] == pytest.approx([-2 / 7, 2 / 7])
    assert row["arms"] == dict(
        skills={"pass": 2, "fail": 3, "unknown": 2},
        control={"pass": 2, "fail": 3, "unknown": 2},
    )
    assert report["slot_status_counts"]["unstarted"] == 2
    assert report["slot_status_counts"]["timeout"] == 1
    assert report["slot_status_counts"]["unavailable"] == 2
    for arm in study.ARMS:
        assert row["reasons_by_arm"][arm]["unavailable"] == 1
        assert row["reasons_by_arm"][arm]["unstarted"] == 1
    assert report["slot_status_counts"]["missing"] > 0


def test_start_and_prelaunch_closure_are_mutually_exclusive(tmp_path):
    run = tmp_path / "private"
    a = study.plan(run, IDENTITY, 10, pilot=True)["slots"][0]
    barrier = Barrier(2)

    def attempt(which):
        barrier.wait(timeout=5)
        try:
            if which == "start":
                study.start(run, a["id"], preflight(a))
            else:
                study.finish(run, a["id"], "unavailable", 0, "test/prelaunch")
        except ValueError:
            return False
        return True

    with ThreadPoolExecutor(2) as executor:
        assert sum(executor.map(attempt, ["start", "unavailable"])) == 1
    counts = study.report(run)["slot_status_counts"]
    assert counts.get("reserved_unresolved", 0) + counts.get("unavailable", 0) == 1


def test_reservation_and_deadline(tmp_path):
    run = tmp_path / "private"
    a, b, *_ = study.plan(run, IDENTITY, 10, pilot=True)["slots"]
    with pytest.raises(ValueError, match="earlier"):
        study.start(run, b["id"], preflight(b))
    with pytest.raises(ValueError, match="reserved"):
        study.finish(run, a["id"], "agent_error", 1, "test")
    for key, value in [
        ("subscription_only", False),
        ("isolated_worker", False),
        ("discovered_skills", ["wrong"]),
        ("no_hooks_commands_or_subagents", False),
        ("identity", {**IDENTITY, "model": "different"}),
        ("preflight_reference", ""),
    ]:
        with pytest.raises(ValueError, match="no start"):
            study.start(run, a["id"], {**preflight(a), key: value})
    study.start(run, a["id"], preflight(a))
    assert study.report(run)["slot_status_counts"]["reserved_unresolved"] == 1
    with pytest.raises(ValueError, match="reserved"):
        study.finish(run, a["id"], "unavailable", 0, "test/prelaunch")
    with pytest.raises(FileExistsError):
        study.start(run, a["id"], preflight(a))
    valid = tmp_path / "valid"
    valid.write_text(json.dumps(study.TASKS[a["task"]](a["seed"]).answer))
    assert (
        study.finish(run, a["id"], "submitted", 901, "test", valid)["reason"]
        == "timeout"
    )
    study.start(run, b["id"], preflight(b))
    assert study.finish(run, b["id"], "agent_error", 42, "test")["pass"] is False


def test_intake_limits(tmp_path):
    case = study.TASKS["prior-elicitation"](531)
    p = tmp_path / "answer"
    for raw in [
        "[]",
        '{"v":1,"v":2}',
        '{"bad": NaN}',
        '{"bad": 1e999}',
        "{",
        '"' + "x" * study.MAX_ANSWER + '"',
    ]:
        p.write_text(raw)
        assert study.score_file(p, case)[:2] == (
            False,
            "oversize" if len(raw) > study.MAX_ANSWER else "invalid",
        )
    symlink = tmp_path / "link"
    symlink.symlink_to(p)
    with pytest.raises(ValueError, match="nonsymlink"):
        study.score_file(symlink, case)
    assert not close([True], [1])
    assert not close([1], [True])
    assert not close(float("nan"), 3)
    assert not close(10**4000, 3)
    assert not close([1, 2], [1])
    assert close({"x": [1.01]}, {"x": [1]}, atol=0.02)


def test_offline_worker_intake_and_catalog(tmp_path):
    catalog = study.load(study.REPO / ".claude-plugin/marketplace.json")
    declared = next(p["skills"] for p in catalog["plugins"] if p["name"] == "pymc-all")
    assert sorted(Path(s).name for s in declared) == sorted(study.TASKS)
    run = tmp_path / "study"
    a, b, *_ = study.plan(run, IDENTITY, 2, pilot=True)["slots"]
    for s in (a, b):
        dest = tmp_path / s["id"]
        study.export(run, s["id"], dest)
        case = study.TASKS[s["task"]](s["seed"])
        for name, value in study.casefiles(case).items():
            assert (dest / name).read_bytes() == value
        assert not (dest / "answer.json").exists()
        assert not (dest / "manifest.json").exists()
        assert not (dest / "benchmark").exists()
        assert not (dest / ".git").exists()
        with pytest.raises(FileExistsError):
            study.export(run, s["id"], dest)
        study.start(run, s["id"], preflight(s))
        submitted = tmp_path / (s["id"] + ".json")
        submitted.write_text(json.dumps(case.answer))
        assert (
            study.finish(run, s["id"], "submitted", 20, "offline-oracle", submitted)[
                "pass"
            ]
            is True
        )
    assert study.report(run)["tasks"][a["task"]]["ties"] == 1


def test_no_scoring_against_a_changed_fixture(tmp_path, monkeypatch):
    run = tmp_path / "assessor"
    slot = study.plan(run, IDENTITY, 45, pilot=True)["slots"][0]
    original = study.TASKS[slot["task"]]
    monkeypatch.setitem(study.TASKS, slot["task"], lambda seed: original(seed + 1))
    with pytest.raises(ValueError, match="fixture differs"):
        study.export(run, slot["id"], tmp_path / "worker")
    assert not (tmp_path / "worker").exists()


@pytest.mark.parametrize("task", sorted(study.TASKS))
def test_portable_fixture_and_host_only_scores(task, tmp_path):
    generator = study.TASKS[task]
    case = generator(720321)
    files = study.casefiles(case)
    assert study.fixture_id(files) == study.fixture_id(
        study.casefiles(generator(720321))
    )
    assert study.fixture_id(files) != study.fixture_id(
        study.casefiles(generator(230881))
    )
    assert all(isinstance(data, bytes) for data in files.values())
    answer = tmp_path / "answer.json"
    for value, expected in [
        (case.answer, True),
        ({}, False),
        ({"success": True}, False),
    ]:
        answer.write_bytes(study.encoded(value))
        assert study.score_file(answer, case)[0] is expected


def test_runtime_pinned_per_pair(tmp_path):
    run = tmp_path / "assessor"
    profiles = {"core": "core-image", "causalpy": "causalpy-image"}
    with pytest.raises(ValueError, match="runtime for each profile"):
        study.plan(run, {**IDENTITY, "runtime": {"core": "only-core"}}, 3, pilot=True)
    slots = study.plan(run, {**IDENTITY, "runtime": profiles}, 3, pilot=True)["slots"]
    for s in slots:
        expected = profiles["core" if s["task"] == "prior-elicitation" else "causalpy"]
        assert s["runtime"] == expected
        with pytest.raises(ValueError, match="no start"):
            study.start(run, s["id"], preflight(s))
        study.start(
            run,
            s["id"],
            {**preflight(s), "identity": {**IDENTITY, "runtime": expected}},
        )
        study.finish(run, s["id"], "agent_error", 40, "test-only")
