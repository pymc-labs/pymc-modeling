"""Offline comparisons; fixture receipts do not qualify any actual route."""

import subprocess
from collections import defaultdict
from itertools import permutations

import pytest
from test_benchmark_study import IDENTITY
from test_benchmark_tracked_handoff import tracking_payload

from benchmark import exposure, revisions, study


@pytest.fixture
def plan(tmp_path, monkeypatch):
    repo = tmp_path / "source"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "pixi.lock").write_text("fixture assessor lock\n")
    monkeypatch.setattr(study, "REPO", repo)
    revision_path = "plugins/test/skills/pymc-modeling/SKILL.md"

    def file(path, data, mode="100644"):
        return f"M {mode} inline {path}\ndata {len(data)}\n{data}\n"

    def commit(description, files):
        return (
            f"commit refs/heads/fixtures\ncommitter Fixture <fixture@example.invalid> 1 +0000\n"
            f"data {len(description)}\n{description}\n{files}\n"
        )

    original = "---\nname: pymc-modeling\n---\nOriginal instructions.\n"
    updated = original.replace("Original", "Changed")
    subprocess.run(
        ["git", "-C", str(repo), "fast-import", "--quiet"],
        input=(
            commit(
                "initial",
                "".join(
                    file(
                        f"plugins/test/skills/{skill}/SKILL.md",
                        f"---\nname: {skill}\n---\nOriginal instructions.\n",
                    )
                    for skill in exposure.SKILLS
                )
                + file(
                    "plugins/test/skills/pymc-modeling/scripts/tool.sh",
                    "#!/bin/sh\n",
                    mode="100755",
                ),
            )
            + commit(
                "non-skill edit",
                file("plugins/test/hooks/hook.sh", "not for workers\n"),
            )
            + commit("skill edit", file(revision_path, updated))
        ).encode(),
        check=True,
    )

    def make(run, tasks, repeats, **kwargs):
        return study.plan(
            run,
            {**IDENTITY, "effort": "fixture-effort"},
            1462,
            repeats,
            tasks,
            compare=kwargs.pop("compare", ("fixtures~2", "fixtures")),
            **kwargs,
        )

    return make


def _receipt(run):
    receipt = run / "handoff-qualification.json"
    cards = {
        "control": study.digest(study.encoded([])),
        "previous": study.digest(study.encoded(["original fixture cards"])),
        "candidate": study.digest(study.encoded(["changed fixture cards"])),
    }
    study.save(
        receipt,
        {
            "decision": "approved",
            "manifest_sha256": study.digest((run / "manifest.json").read_bytes()),
            "purpose_ledger": True,
            "zero_auxiliary_requests": True,
            "accounting_reference": "test only",
            "protected_route_reference": "test only",
            "owner_authorization_reference": "test only",
            "card_policy_reference": "test only",
            "expected_cards_sha256": cards,
        },
    )
    return study.digest(receipt.read_bytes()), cards


def _evidence(run, manifest, slot, receipt):
    arm = slot["arm"]
    receipt_hash, cards = receipt
    expected = (
        manifest["skill_revisions"][arm]["exposure_sha256"]
        if arm != "control"
        else study.digest(b"")
    )
    return {
        "identity": {**manifest["identity"], "runtime": slot["runtime"]},
        "discovered_skills": sorted(exposure.SKILLS) if arm != "control" else [],
        "isolated_worker": True,
        "subscription_only": True,
        "no_hooks_commands_or_subagents": True,
        "preflight_reference": "test-only fixture evidence",
        "handoff_qualification_sha256": receipt_hash,
        "cards_sha256": cards[arm],
        "exposure_sha256": expected,
        "resolved_exposure_sha256": expected,
        "resolved_staged_origins": True,
        "fixture_sha256": slot["fixture_sha256"],
        "first_message_sha256": study.digest(study.first_message(run, slot["id"])),
    }


def test_frozen_git_snapshots_are_distinct_and_public_cases_match(
    tmp_path, plan, monkeypatch
):
    run = tmp_path / "private"
    task = "prior-elicitation"
    with pytest.raises(ValueError, match="identical skill exposure"):
        plan(run, [task], 1, compare=("fixtures~2", "fixtures~1"))
    assert not run.exists()
    with pytest.raises(ValueError, match="cannot be combined"):
        plan(run, [task], 1, pilot=True)
    with pytest.raises(ValueError, match="pinned full commit IDs"):
        plan(run, [task], 1, purpose="held-out")

    commits = tuple(
        subprocess.check_output(
            ["git", "-C", str(study.REPO), "rev-parse", ref], text=True
        ).strip()
        for ref in ("fixtures~2", "fixtures")
    )
    subprocess.run(["git", "-C", str(study.REPO), "replace", *commits], check=True)
    site = tmp_path / "custom-packages"
    metadata = site / "fixture_controller_only-1.0.dist-info"
    metadata.mkdir(parents=True)
    (metadata / "METADATA").write_text("Name: fixture-controller-only\nVersion: 1.0\n")
    monkeypatch.syspath_prepend(str(site))
    manifest = plan(run, [task], 1, compare=commits, purpose="held-out")
    environments = manifest["revision"]["assessor_environment"]
    assert environments["controller_packages"]["fixture-controller-only"] == [
        "1.0",
        str(site),
    ]
    assert "fixture-controller-only" not in environments["isolated_consumer_packages"]
    assert (
        manifest["skill_revisions"]["previous"]["commit"]
        != manifest["skill_revisions"]["candidate"]["commit"]
    )
    observed = {}
    for slot in manifest["slots"]:
        arm = slot["arm"]
        dest = tmp_path / f"export-{arm}"
        study.export(run, slot["id"], dest)
        observed[arm] = (
            (dest / "TASK.md").read_bytes(),
            study.first_message(run, slot["id"]),
        )
        root = dest / exposure.SKILL_ROOTS[IDENTITY["harness"]]
        if arm == "control":
            assert not root.exists()
        else:
            assert {p.name for p in root.iterdir()} == set(exposure.SKILLS)
            assert (root / "pymc-modeling/scripts/tool.sh").stat().st_mode & 0o111
            text = (root / "pymc-modeling/SKILL.md").read_text()
            assert text.endswith(
                f"{'Original' if arm == 'previous' else 'Changed'} instructions.\n"
            )
        assert not list(dest.rglob("hook.sh"))
    assert len(set(observed.values())) == 1
    frozen = run / "candidate/plugins/test/skills/pymc-modeling/SKILL.md"
    frozen.write_text(frozen.read_text() + "unexpected edit\n")
    cand = next(s["id"] for s in manifest["slots"] if s["arm"] == "candidate")
    rejected = tmp_path / "rejected"
    with pytest.raises(ValueError, match="frozen revision"):
        study.export(run, cand, rejected)
    assert not list(rejected.iterdir())
    (study.REPO / "pixi.lock").write_text("changed assessor lock\n")
    with pytest.raises(ValueError, match="assessor environment"):
        study.export(run, cand, tmp_path / "changed-environment")


def test_snapshot_does_not_fetch_promised_blobs(tmp_path, plan):
    repo = study.REPO
    subprocess.run(
        ["git", "-C", str(repo), "config", "uploadpack.allowFilter", "true"],
        check=True,
    )
    partial = tmp_path / "partial"
    subprocess.run(
        [
            "git",
            "clone",
            "-q",
            "--config",
            "protocol.file.allow=always",
            "--filter=blob:none",
            "--no-checkout",
            "--branch",
            "fixtures",
            repo.as_uri(),
            str(partial),
        ],
        check=True,
    )
    with pytest.raises(ValueError, match="skill revision|committed blob"):
        revisions.snapshot(partial, "fixtures", tmp_path / "skills")


def test_three_arm_assignment_balances_order_and_freezes_both_tracking_strata():
    tasks = ("prior-elicitation", "pymc-mlflow")
    rows = list(revisions.schedule(67, tasks, 6))
    assert [row[0] for row in rows] == list(tasks) * 6
    assert len({seed for _, seed, _ in rows}) == 12
    by_task = defaultdict(list)
    for task, seed, order in rows:
        by_task[task].append((seed, order))
    assert all(
        {order for _, order in values} == set(permutations(revisions.ARMS))
        for values in by_task.values()
    )
    assert sum(seed % 4 == 3 for seed, _ in by_task["pymc-mlflow"]) == 2


def test_preflight_and_report_keep_contrasts_known_independently(tmp_path, plan):
    run = tmp_path / "private"
    task = "prior-elicitation"
    manifest = plan(run, [task], 5)
    first = manifest["slots"][0]
    with pytest.raises(ValueError, match="route qualification"):
        study.start(run, first["id"], {})
    receipt = _receipt(run)
    first_evidence = _evidence(run, manifest, first, receipt)
    for field in (
        "handoff_qualification_sha256",
        "cards_sha256",
        "exposure_sha256",
        "resolved_exposure_sha256",
        "first_message_sha256",
        "resolved_staged_origins",
    ):
        with pytest.raises(ValueError, match="no start"):
            study.start(run, first["id"], {**first_evidence, field: None})
    wrong_case = next(
        slot
        for slot in manifest["slots"]
        if slot["pair"] != first["pair"] and slot["arm"] == first["arm"]
    )
    with pytest.raises(ValueError, match="fixture"):
        study.start(
            run,
            first["id"],
            {**first_evidence, "fixture_sha256": wrong_case["fixture_sha256"]},
        )
    assert not (run / f"{first['id']}.start.json").exists()
    wanted = [
        {"control": False, "previous": False, "candidate": True},
        {"control": True, "previous": True, "candidate": False},
        {"control": True, "previous": True, "candidate": True},
        {"control": False, "previous": False, "candidate": False},
        {"control": None, "previous": False, "candidate": True},
    ]
    for idx, slot in enumerate(manifest["slots"]):
        sid = slot["id"]
        expected = wanted[idx // 3][slot["arm"]]
        if expected is None:
            study.finish(run, sid, "unavailable", 0, "offline worker unavailable")
            continue
        ev = _evidence(run, manifest, slot, receipt)
        study.start(run, sid, ev)
        if idx == 0:
            with pytest.raises(FileExistsError):
                study.start(run, sid, ev)
        answer = tmp_path / f"{sid}.json"
        study.save(answer, study.TASKS[task](slot["seed"]).answer if expected else {})
        assert (
            study.finish(run, sid, "submitted", 1, "offline intake", answer)["pass"]
            is expected
        )
        if idx == 0:
            with pytest.raises(FileExistsError):
                study.finish(run, sid, "submitted", 1, "offline duplicate", answer)
    row = study.report(run)["tasks"][task]
    assert row["primary"] == "science"
    cc = row["science"]["candidate_minus_control"]
    assert (
        cc["known_pairs"],
        cc["candidate_wins"],
        cc["control_wins"],
        cc["both_pass"],
        cc["both_fail"],
    ) == (4, 1, 1, 1, 1)
    assert cc["assigned_difference_bounds"] == [0, 0.2]
    pc = row["science"]["previous_minus_control"]
    assert pc["assigned_difference_bounds"] == [-0.2, 0]
    cp = row["science"]["candidate_minus_previous"]
    assert cp["known_pairs"] == 5
    assert cp["assigned_difference_bounds"] == [0.2, 0.2]


def test_joint_tracking_distinguishes_usable_handoff_from_abstention(tmp_path, plan):
    run = tmp_path / "private"
    task = "pymc-mlflow"
    manifest = plan(run, [task], 2)
    receipt = _receipt(run)
    for slot in manifest["slots"]:
        sid, arm = slot["id"], slot["arm"]
        study.start(run, sid, _evidence(run, manifest, slot, receipt))
        case = study.TASKS[task](slot["seed"])
        files = tmp_path / sid
        files.mkdir()
        answer, handoff = files / "answer.json", files / "handoff.json"
        science_ok = slot["handoff_applicable"] or arm != "candidate"
        study.save(answer, case.answer if science_ok else {})
        if slot["handoff_applicable"]:
            if arm == "candidate":
                study.save(handoff, tracking_payload(case))
            want = arm == "candidate"
        elif arm == "candidate":
            handoff = files / "lost-inbox" / "handoff.json"
            want = False
        elif arm == "previous":
            handoff.write_text("unreadable submission")
            want = False
        else:
            want = True
        result = study.finish(
            run, sid, "submitted", 1, "offline intake", answer, handoff
        )
        assert result["pass"] is science_ok
        assert result["joint"]["pass"] is want, result
    row = study.report(run)["tasks"][task]
    assert row["primary"] == "joint"
    assert row["handoff_not_applicable_cases"] == 1
    assert row["handoff"]["candidate_minus_control"]["assigned_difference_bounds"] == [
        1,
        1,
    ]
    assert row["by_eligibility"]["eligible"]["joint"]["candidate_minus_control"][
        "assigned_difference_bounds"
    ] == [1, 1]
    abstention = row["by_eligibility"]["abstention"]["joint"]
    assert abstention["candidate_minus_control"]["known_pairs"] == 1
    assert abstention["previous_minus_control"]["assigned_difference_bounds"] == [
        -1,
        -1,
    ]
    absence = row["by_eligibility"]["abstention"]["handoff_absence"]
    assert absence["candidate_minus_control"]["known_pairs"] == 0
    assert absence["candidate_minus_control"]["assigned_difference_bounds"] == [-1, 0]
    assert absence["previous_minus_control"]["assigned_difference_bounds"] == [-1, -1]
