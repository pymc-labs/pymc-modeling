"""Offline comparisons; fixture receipts do not qualify any actual route."""

import fcntl
import http.client
import http.server
import os
import stat
import subprocess
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from itertools import permutations

import pytest
from test_benchmark_study import IDENTITY
from test_benchmark_tracked_handoff import tracking_payload

from benchmark import dispatch_gate, exposure, revisions, study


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


def _receipt(run, **policy):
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
            **policy,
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


def test_authorized_route_and_parallel_case_order_are_bound_to_receipt(tmp_path, plan):
    run = tmp_path / "authorized"
    manifest = plan(run, ["prior-elicitation"], 2)
    first, second, _, other, *_ = manifest["slots"]
    route = manifest["identity"]["billing_route"]
    receipt = _receipt(
        run,
        billing_policy="operator-authorized",
        authorized_route=route,
        execution_order="parallel-matched-cases",
    )

    def evidence(slot):
        observed = _evidence(run, manifest, slot, receipt)
        del observed["subscription_only"]
        return {**observed, "authorized_route": route}

    with pytest.raises(ValueError, match="authorized route mismatch"):
        study.start(run, other["id"], {**evidence(other), "authorized_route": "other"})
    with pytest.raises(ValueError, match="earlier scheduled slot"):
        study.start(run, second["id"], evidence(second))
    study.start(run, other["id"], evidence(other))
    study.start(run, first["id"], evidence(first))
    study.finish(run, first["id"], "agent_error", 0.1, "test only")
    study.start(run, second["id"], evidence(second))


@pytest.fixture
def wire_slot(tmp_path, plan):
    run = tmp_path / "wire"
    manifest = plan(run, ["prior-elicitation"], 1)
    slot = manifest["slots"][0]
    evidence = _evidence(run, manifest, slot, _receipt(run))
    body = study.encoded({"input": manifest["request"]})
    route = dispatch_gate.Route(
        manifest["identity"]["billing_route"], "test-account", "http://127.0.0.1"
    )
    grant = dispatch_gate.Grant(
        slot["id"],
        study.digest((run / "manifest.json").read_bytes()),
        study.digest(study.encoded(evidence) + b"\n"),
        "test-native-session",
        route,
        0,
        study.digest(body),
        dispatch_gate.boot_id(),
        dispatch_gate.elapsed_ns() + 60_000_000_000,
    )
    return run, slot, evidence, grant, body


def _dispatch(run, grant, body, transmit, *, route=None, session=None):
    return dispatch_gate.forward_once(
        run,
        grant,
        native_session=grant.native_session if session is None else session,
        route=grant.route if route is None else route,
        body=body,
        transmit=transmit,
    )


def test_wire_rejects_unreserved_wrong_route_session_or_exact_bytes(wire_slot):
    run, slot, evidence, grant, body = wire_slot

    def must_not_send(*_):
        pytest.fail("unapproved request reached the sender")

    with pytest.raises(dispatch_gate.DispatchDenied, match="not reserved"):
        _dispatch(run, grant, body, must_not_send)
    study.start(run, slot["id"], evidence)
    for changed in (
        replace(grant.route, account_reference="other-account"),
        replace(grant.route, endpoint="http://127.0.0.1:42"),
    ):
        with pytest.raises(dispatch_gate.DispatchDenied, match="authorized"):
            _dispatch(run, grant, body, must_not_send, route=changed)
    with pytest.raises(dispatch_gate.DispatchDenied, match="authorized"):
        _dispatch(run, grant, body, must_not_send, session="other-session")
    with pytest.raises(dispatch_gate.DispatchDenied, match="authorized"):
        _dispatch(run, grant, body + b"\n", must_not_send)
    with pytest.raises(dispatch_gate.DispatchDenied, match="expired"):
        _dispatch(run, replace(grant, deadline_ns=0), body, must_not_send)
    with pytest.raises(dispatch_gate.DispatchDenied, match="reservation differs"):
        _dispatch(run, replace(grant, reservation_sha256="wrong"), body, must_not_send)
    with pytest.raises(dispatch_gate.DispatchDenied, match="manifest differs"):
        _dispatch(run, replace(grant, manifest_sha256="wrong"), body, must_not_send)
    with pytest.raises(dispatch_gate.DispatchDenied, match="different kernel boot"):
        _dispatch(run, replace(grant, boot_id="past-boot"), body, must_not_send)


def test_one_wire_send_on_ambiguous_delivery_and_fresh_sender(wire_slot):
    run, slot, evidence, grant, body = wire_slot
    study.start(run, slot["id"], evidence)
    claim = run / f"{slot['id']}.dispatch-0.json"
    deliveries = []

    class Drop(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            wire = self.rfile.read(int(self.headers["Content-Length"]))
            deliveries.append((wire, study.load(claim)))
            self.close_connection = True

    with http.server.HTTPServer(("127.0.0.1", 0), Drop) as fixture:
        fixture.timeout = 2
        host, port = fixture.server_address
        route = replace(grant.route, endpoint=f"http://{host}:{port}/codex/responses")
        grant = replace(grant, route=route)

        def transmit(selected, wire, _):
            _, target = selected.endpoint.split("://", 1)
            authority, leaf = target.split("/", 1)
            conn = http.client.HTTPConnection(authority, timeout=2)
            try:
                conn.request("POST", f"/{leaf}", wire)
                return conn.getresponse().status
            finally:
                conn.close()

        with ThreadPoolExecutor(max_workers=1) as pool:
            served = pool.submit(fixture.handle_request)
            with pytest.raises(http.client.RemoteDisconnected):
                _dispatch(run, grant, body, transmit)
            served.result(timeout=3)
        fresh = subprocess.run(
            [
                sys.executable,
                "-c",
                """import sys
from pathlib import Path
from benchmark import dispatch_gate, study
raw = study.decode(sys.stdin.buffer.read())
route = dispatch_gate.Route(**raw.pop("route"))
grant = dispatch_gate.Grant(route=route, **raw)
try:
    dispatch_gate.forward_once(Path(sys.argv[1]), grant,
        native_session=grant.native_session, route=route, body=sys.argv[2].encode(),
        transmit=lambda *_: sys.exit("unexpected resend"))
except dispatch_gate.DispatchDenied as exc:
    print(exc)
else:
    sys.exit("unexpected admission")
""",
                str(run),
                body.decode(),
            ],
            input=study.encoded(asdict(grant)),
            capture_output=True,
            check=True,
            timeout=10,
        )
        assert b"refusing replay" in fresh.stdout
        result = study.finish(run, slot["id"], "infrastructure", 1, "fixture wire loss")
        assert result["pass"] is None and result["reason"] == "infrastructure"

    [(wire, observed)] = deliveries
    assert wire == body
    assert observed["purpose"] == "initial"
    assert observed["wire_sha256"] == study.digest(wire)


def test_wire_requires_contiguous_grants_from_one_session(wire_slot):
    run, slot, evidence, grant, body = wire_slot
    study.start(run, slot["id"], evidence)
    output = study.encoded({"call_id": "expected", "output": "reader result"})
    next_grant = replace(grant, ordinal=1, wire_sha256=study.digest(output))
    seen = []

    def transmit(_route, wire, _deadline_ns):
        seen.append(wire)

    with pytest.raises(dispatch_gate.DispatchDenied, match="no preceding claim"):
        _dispatch(run, next_grant, output, transmit)
    _dispatch(run, grant, body, transmit)
    with pytest.raises(dispatch_gate.DispatchDenied, match="preceding session"):
        _dispatch(run, replace(next_grant, native_session="new"), output, transmit)
    with pytest.raises(dispatch_gate.DispatchDenied, match="authorized"):
        _dispatch(run, next_grant, output.replace(b"reader", b"forged"), transmit)
    _dispatch(run, next_grant, output, transmit)
    assert seen == [body, output]


def test_wire_rejects_replay_while_the_first_send_is_in_flight(wire_slot):
    run, slot, evidence, grant, body = wire_slot
    study.start(run, slot["id"], evidence)
    in_flight = threading.Event()
    release = threading.Event()

    def transmit(_route, wire, _deadline_ns):
        in_flight.set()
        assert release.wait(5)
        return wire

    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(_dispatch, run, grant, body, transmit)
        try:
            assert in_flight.wait(5)
            replay = pool.submit(_dispatch, run, grant, body, transmit)
        finally:
            release.set()
        assert pending.result(timeout=5) == body
        with pytest.raises(dispatch_gate.DispatchDenied, match="replay"):
            replay.result(timeout=5)


def test_wire_keeps_terminal_transition_locked_through_transport(wire_slot):
    run, slot, evidence, grant, body = wire_slot
    study.start(run, slot["id"], evidence)

    def transmit(_, wire, deadline_ns):
        assert deadline_ns == grant.deadline_ns
        with (run / f"{slot['id']}.lock").open("a") as closer:
            with pytest.raises(BlockingIOError):
                fcntl.flock(closer, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return wire

    assert _dispatch(run, grant, body, transmit) == body
    study.finish(run, slot["id"], "infrastructure", 1, "fixture terminal")
    with pytest.raises(dispatch_gate.DispatchDenied, match="closed"):
        _dispatch(run, replace(grant, ordinal=1), body, transmit)


def test_wire_does_not_send_if_elapsed_deadline_passes_during_claim(
    wire_slot, monkeypatch
):
    run, slot, evidence, grant, body = wire_slot
    study.start(run, slot["id"], evidence)
    clock = iter((grant.deadline_ns - 1, grant.deadline_ns))
    monkeypatch.setattr(dispatch_gate, "elapsed_ns", lambda: next(clock))
    with pytest.raises(
        dispatch_gate.DispatchDenied, match="expired before transmission"
    ):
        _dispatch(run, grant, body, lambda *_: pytest.fail("late dispatch"))


@pytest.mark.parametrize("parent", [False, True])
def test_wire_fails_closed_when_ledger_directory_cannot_sync(
    wire_slot, monkeypatch, parent
):
    run, slot, evidence, grant, body = wire_slot
    study.start(run, slot["id"], evidence)
    fsync = os.fsync
    target = (run.parent if parent else run).stat()

    def fail_directory(fd):
        info = os.fstat(fd)
        if stat.S_ISDIR(info.st_mode) and info.st_ino == target.st_ino:
            raise OSError("fixture disk failure")
        return fsync(fd)

    def must_not_send(*_):
        pytest.fail("request sent without durable admission")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail_directory)
        with pytest.raises(dispatch_gate.DispatchDenied, match="durably record"):
            _dispatch(run, grant, body, must_not_send)
    if not parent:
        with pytest.raises(dispatch_gate.DispatchDenied, match="replay"):
            _dispatch(run, grant, body, must_not_send)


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
    pytest.importorskip("pymc")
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
