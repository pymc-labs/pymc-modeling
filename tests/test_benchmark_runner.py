"""Offline tests for the hardened Protocol 5 read-only bubblewrap sandbox."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from benchmark import dispatch_gate, exposure, outcomes, revisions, study
from benchmark.runner import campaign, sandbox
from benchmark.tasks import hsgp_scale

RUNTIME_ROOT = Path(__file__).resolve().parents[1] / "worker-runtime"


def test_dispatch_gate_admits_protocol_5_grant_and_rejects_replay(
    tmp_path, monkeypatch
):
    def fake_snapshot(repo, ref, dest):
        for skill, src in exposure.inventory(repo).items():
            for p in src.rglob("*"):
                if p.is_file() and "__pycache__" not in p.parts:
                    rel = p.relative_to(repo)
                    tgt = dest / rel
                    tgt.parent.mkdir(parents=True, exist_ok=True)
                    data = p.read_bytes()
                    if (
                        ref == "cand"
                        and skill == "pymc-modeling"
                        and p.name == "SKILL.md"
                    ):
                        data = data + b"\n<!-- candidate -->\n"
                    tgt.write_bytes(data)
                    tgt.chmod(0o644)
        return {
            "commit": f"{ref}-commit",
            "exposure_sha256": exposure.source_digest(dest),
        }

    monkeypatch.setattr(revisions, "snapshot", fake_snapshot)
    run = tmp_path / "study"
    identity = {
        "harness": "omp",
        "harness_version": "test-1.0",
        "model": "gpt-5.4",
        "effort": "medium",
        "runtime": {"core": "core-lock-v1"},
        "tool_policy": "isolated-ro-inputs",
        "billing_route": "openai-codex",
    }
    study.plan(
        run,
        identity,
        seed=20261208,
        repeats=1,
        tasks=[hsgp_scale.TASK_ID],
        compare=("prev", "cand"),
        purpose="regression",
        outcomes_mode=True,
    )
    manifest = study.load(run / "manifest.json")
    manifest_sha = study.digest((run / "manifest.json").read_bytes())
    cards = {
        "control": revisions.EMPTY_CARDS,
        "previous": study.digest(b"prev-cards"),
        "candidate": study.digest(b"cand-cards"),
    }
    qual = {
        "decision": "approved",
        "purpose_ledger": True,
        "zero_auxiliary_requests": True,
        "manifest_sha256": manifest_sha,
        "accounting_reference": "acct-test",
        "protected_route_reference": "route-test",
        "owner_authorization_reference": "owner-test",
        "billing_policy": "operator-authorized",
        "authorized_route": "openai-codex",
        "card_policy_reference": "card-test",
        "expected_cards_sha256": cards,
    }
    study.save(run / "handoff-qualification.json", qual)
    qual_sha = study.digest((run / "handoff-qualification.json").read_bytes())
    slot = manifest["slots"][0]
    arm = slot["arm"]
    evidence = {
        "identity": {**manifest["identity"], "runtime": slot["runtime"]},
        "discovered_skills": [] if arm == "control" else sorted(exposure.SKILLS),
        "isolated_worker": True,
        "no_hooks_commands_or_subagents": True,
        "readonly_inputs_and_skills": True,
        "authorized_route": "openai-codex",
        "preflight_reference": f"pf-{slot['id']}",
        "handoff_qualification_sha256": qual_sha,
        "cards_sha256": cards[arm],
        "exposure_sha256": revisions.expected_exposure(manifest, arm),
        "resolved_exposure_sha256": revisions.expected_exposure(manifest, arm),
        "resolved_staged_origins": True,
        "fixture_sha256": slot["fixture_sha256"],
        "first_message_sha256": study.digest(manifest["request"].encode()),
    }
    study.start(run, slot["id"], evidence)
    route = dispatch_gate.Route(
        name="openai-codex",
        account_reference="acct-test",
        endpoint="https://example.invalid/responses",
    )
    body = b'{"model":"gpt-5.4","input":"test"}'
    grant = dispatch_gate.Grant(
        slot=slot["id"],
        manifest_sha256=manifest_sha,
        reservation_sha256=study.digest(
            (run / f"{slot['id']}.start.json").read_bytes()
        ),
        native_session="sess-1",
        route=route,
        ordinal=0,
        wire_sha256=study.digest(body),
        boot_id=dispatch_gate.boot_id(),
        deadline_ns=dispatch_gate.elapsed_ns() + 60_000_000_000,
    )
    sent = []
    resp = dispatch_gate.forward_once(
        run,
        grant,
        native_session="sess-1",
        route=route,
        body=body,
        transmit=lambda r, b, d: sent.append((r.name, len(b))) or "ok",
    )
    assert resp == "ok"
    assert sent == [("openai-codex", len(body))]
    with pytest.raises(dispatch_gate.DispatchDenied, match="replay"):
        dispatch_gate.forward_once(
            run,
            grant,
            native_session="sess-1",
            route=route,
            body=body,
            transmit=lambda r, b, d: "should-not-send",
        )


@pytest.mark.parametrize("profile", ["core", "extras", "marketing", "causalpy"])
def test_readonly_bwrap_sandbox_blocks_input_and_skill_writes_allows_output(
    tmp_path, profile
):
    try:
        sandbox.find_bwrap()
    except FileNotFoundError:
        pytest.skip("bubblewrap (bwrap) not installed")
    prefix = RUNTIME_ROOT / ".pixi/envs" / profile
    if not (prefix / "bin/python").is_file():
        pytest.skip(f"locked worker-runtime {profile} environment not present locally")
    case = hsgp_scale.build_case(100)
    work = tmp_path / f"work_{profile}"
    repo = Path(__file__).resolve().parents[1]
    try:
        outcomes.export_workspace(
            work,
            outcomes.casefiles(case),
            harness="omp",
            arm="candidate",
            skill_source=repo,
            expected_sha256=exposure.source_digest(repo),
        )
        rc, out = asyncio.run(
            sandbox.run_worker(
                prefix,
                work,
                ["/opt/runtime/bin/python", "-I", "-c", campaign.PROBE],
                timeout=60,
            )
        )
        assert rc == 0, out
        assert out.strip() == campaign.EXPECTED_PYMC[profile]
    finally:
        outcomes.cleanup_workspace(work)


def test_sanitize_tool_text_strips_binary_control_bytes_and_crlf():
    raw = "col1,col2\r\n1,2\r\nDownloading: 0%\rDownloading: 100%\n;PackBits\x00\x01\x07\x1b[31mmaxdepth\r\n"
    cleaned = campaign.sanitize_tool_text(raw)
    assert "\r" not in cleaned
    assert "\x00" not in cleaned
    assert "\x07" not in cleaned
    assert "col1,col2\n1,2\n" in cleaned
    assert "Downloading: 0%Downloading: 100%\n" in cleaned


def test_bound_tool_text_truncates_oversized_shell_output_preserving_head_and_tail():
    short = "hello world"
    assert campaign.bound_tool_text(short, max_chars=100) == short

    head = "HEAD_" + ("a" * 20000)
    tail = ("z" * 20000) + "_TAIL"
    big = head + tail
    bounded = campaign.bound_tool_text(big, max_chars=24000)
    assert len(bounded) <= 24000
    assert bounded.startswith("HEAD_aaaa")
    assert bounded.endswith("zzzz_TAIL")
    assert "truncated" in bounded
