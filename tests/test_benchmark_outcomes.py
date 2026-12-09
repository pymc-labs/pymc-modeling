"""Focused tests for Protocol 5 (outcomes-v1) harness and count forecast grader."""

from __future__ import annotations

import csv
import io
import json
import os
import stat
from pathlib import Path

import numpy as np
import pytest

from benchmark import exposure, outcomes, revisions, study
from benchmark.tasks import count_forecast as cf


def _make_clean_submission(
    case: outcomes.OutcomeCase, out_dir: Path, seed: int = 7
) -> dict:
    """Build a fast DGP-consistent submission for deterministic grader unit tests."""
    h = case.hidden
    rng = np.random.default_rng(seed)
    n_chains, n_draws = 4, 250
    queries = h["queries"]
    n_q = len(queries)
    regime = h["regime"]
    phi = h["phi"]
    zero_prob = h["zero_prob"]
    tau_site = h["tau_site"]

    mu_active = np.array([q["mu_active"] for q in queries], dtype=np.float64)
    strata = [q["stratum"] for q in queries]
    # Small realistic posterior parameter uncertainty + full hierarchical uncertainty on unseen sites
    noise = rng.normal(0.0, 0.08, size=(n_chains, n_draws, n_q))
    mu_chains = mu_active[None, None, :] * np.exp(noise)
    unseen_idx = [i for i, s in enumerate(strata) if s == "unseen"]
    if unseen_idx:
        # Draw site-level uncertainty for unseen sites
        re_draws = rng.normal(0.0, tau_site, size=(n_chains, n_draws, len(unseen_idx)))
        # Center around typical rate so we don't cheat with realized unseen site_re
        base_unseen = np.array(
            [queries[i]["exposure_hours"] * 0.042 for i in unseen_idx], dtype=np.float64
        )
        mu_chains[:, :, unseen_idx] = base_unseen[None, None, :] * np.exp(re_draws)

    y_chains = cf._sample_counts(rng, regime, mu_chains, phi, zero_prob).astype(
        np.int32
    )
    mu_expected = cf._expected_count(regime, mu_chains, zero_prob)
    diverging = np.zeros((n_chains, n_draws), dtype=np.int8)

    # Deliberately reverse query_id order to verify assessor aligns by query_id
    qids = np.array([q["query_id"] for q in queries], dtype="<U16")[::-1]
    y_chains = y_chains[:, :, ::-1]
    mu_expected = mu_expected[:, :, ::-1]

    train_rows = list(
        csv.DictReader(io.StringIO(case.inputs["train.csv"].decode("utf-8")))
    )
    tr_ids = [r["obs_id"] for r in train_rows if int(r["period"]) <= 14]
    va_ids = [r["obs_id"] for r in train_rows if int(r["period"]) > 14]

    summary = {
        "method": "mcmc",
        "sampler": "nutpie",
        "random_seed": seed,
        "diagnostics": {
            "divergences_total": 0,
            "max_rhat": 1.004,
            "min_ess_bulk": 900.0,
            "min_ess_tail": 700.0,
        },
        "validation": {
            "split_scheme": "temporal_holdout",
            "train_max_period": 14,
            "val_min_period": 15,
            "train_obs_ids": tr_ids,
            "val_obs_ids": va_ids,
            "val_sites_held_out": True,
            "val_crps": h["oracle"]["overall_crps"] * 1.05,
            "used_columns": [
                "site_id",
                "period",
                "region",
                "exposure_hours",
                "workload_index",
                "age_years",
                "weather_severity",
            ],
        },
        "model_notes": "unit test reference",
    }
    pipeline = (
        "from pathlib import Path\nRANDOM_SEED = 7\nDATA = Path('inputs/train.csv')\n"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "predictive_draws.npz",
        query_ids=qids,
        y_pred=y_chains,
        mu_pred=mu_expected,
        diverging=diverging,
    )
    (out_dir / "fit_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (out_dir / "model_pipeline.py").write_text(pipeline, encoding="utf-8")
    return {
        "qids": qids,
        "y_chains": y_chains,
        "mu_expected": mu_expected,
        "diverging": diverging,
        "summary": summary,
        "pipeline": pipeline,
    }


def _identity(harness: str = "omp") -> dict:
    return {
        "harness": harness,
        "harness_version": "test-1.0",
        "model": "test-model",
        "effort": "high",
        "runtime": {"core": "core-lock-v1"},
        "tool_policy": "isolated-ro-inputs",
        "billing_route": "operator-authorized-test",
    }


def _plan_outcome_study(tmp_path: Path, monkeypatch, repeats: int = 2) -> Path:
    """Plan a Protocol 5 study using two mocked distinct skill snapshots."""
    skill_dir = study.REPO
    base_digest = exposure.source_digest(skill_dir)

    def fake_snapshot(repo, ref, dest):
        # Copy canonical skills, changing one comment byte for candidate so digests differ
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
    run = tmp_path / "run"
    study.plan(
        run,
        _identity(),
        seed=42,
        repeats=repeats,
        tasks=[cf.TASK_ID],
        compare=("prev", "cand"),
        purpose="regression",
        outcomes_mode=True,
    )
    assert base_digest
    return run


def test_outcome_export_locks_inputs_and_skills_readonly_and_isolates_output(
    tmp_path, monkeypatch
):
    run = _plan_outcome_study(tmp_path, monkeypatch, repeats=1)
    manifest = study.load(run / "manifest.json")
    assert manifest["protocol"] == outcomes.PROTOCOL
    assert manifest["protocol_version"] == outcomes.PROTOCOL_VERSION

    by_arm = {s["arm"]: s for s in manifest["slots"]}
    cand_ws = tmp_path / "ws_candidate"
    ctrl_ws = tmp_path / "ws_control"
    try:
        cand_policy = study.export(run, by_arm["candidate"]["id"], cand_ws)
        ctrl_policy = study.export(run, by_arm["control"]["id"], ctrl_ws)

        # Read-only mode bits on TASK.md, inputs/, and candidate skills; writable output/
        assert not (cand_ws / "TASK.md").stat().st_mode & stat.S_IWUSR
        assert not (cand_ws / "inputs").stat().st_mode & stat.S_IWUSR
        assert not (cand_ws / "inputs" / "train.csv").stat().st_mode & stat.S_IWUSR
        assert not (cand_ws / ".omp" / "skills").stat().st_mode & stat.S_IWUSR
        assert (cand_ws / "output").stat().st_mode & stat.S_IWUSR

        # Control has no staged skills; mount policy reflects read-only vs read-write
        assert not (ctrl_ws / ".omp").exists()
        assert str((cand_ws / "inputs").resolve()) in cand_policy["ro_binds"]
        assert str((cand_ws / ".omp").resolve()) in cand_policy["ro_binds"]
        assert cand_policy["rw_binds"] == [str((cand_ws / "output").resolve())]
        assert len(ctrl_policy["ro_binds"]) == 2

        # Hidden ground truth must never appear in exported inputs
        exported_names = {p.name for p in (cand_ws / "inputs").iterdir()}
        assert exported_names == {
            "train.csv",
            "forecast_queries.csv",
            "domain_context.json",
            "DATA_DICTIONARY.md",
        }
    finally:
        outcomes.cleanup_workspace(cand_ws)
        outcomes.cleanup_workspace(ctrl_ws)


def test_outcome_intake_rejects_symlinks_and_oversize_artifacts(tmp_path):
    case = cf.build_case(100)
    sub_dir = tmp_path / "sub"
    sub_dir.mkdir()
    secret = tmp_path / "outside.txt"
    secret.write_text("do not read", encoding="utf-8")
    os.symlink(secret, sub_dir / "fit_summary.json")
    # Oversize model_pipeline.py (> 512 KiB)
    (sub_dir / "model_pipeline.py").write_bytes(b"x" * ((512 << 10) + 10))
    (sub_dir / "predictive_draws.npz").write_bytes(b"small")

    payloads, meta, err = outcomes.collect_artifacts(sub_dir, case.artifact_specs)
    assert err is None
    assert meta["fit_summary.json"]["status"] == "unsafe_file"
    assert meta["model_pipeline.py"]["status"] == "oversize"
    assert "fit_summary.json" not in payloads
    assert "model_pipeline.py" not in payloads

    # Symlinked submission directory itself must be rejected
    link_dir = tmp_path / "link_sub"
    os.symlink(sub_dir, link_dir)
    _, _, link_err = outcomes.collect_artifacts(link_dir, case.artifact_specs)
    assert link_err == "unsafe_submission_dir"


def test_outcome_assessor_never_executes_participant_code(tmp_path):
    case = cf.build_case(100)
    sub = tmp_path / "sub"
    _make_clean_submission(case, sub, seed=11)
    sentinel = tmp_path / "pwned.txt"
    # Replace model_pipeline.py with valid Python that would crash/write if executed
    (sub / "model_pipeline.py").write_text(
        "from pathlib import Path\n"
        f"Path({str(sentinel)!r}).write_text('executed')\n"
        "RANDOM_SEED = 11\n"
        "TRAIN = 'inputs/train.csv'\n"
        "raise RuntimeError('participant code must never run on host')\n",
        encoding="utf-8",
    )
    res = outcomes.assess(cf.TASK_ID, 100, sub, case)
    assert not sentinel.exists()
    assert res["components"]["artifact_integrity"]["pass"] is True


def test_count_forecast_grader_separates_components_and_catches_defects(tmp_path):
    case = cf.build_case(100)  # overdispersed_nb

    # 1. Clean reference passes all 4 components (even with reversed query_ids!)
    clean_dir = tmp_path / "clean"
    clean = _make_clean_submission(case, clean_dir, seed=21)
    res_clean = outcomes.assess(cf.TASK_ID, 100, clean_dir, case)
    assert res_clean["pass"] is True
    assert all(res_clean["components"][c]["pass"] for c in res_clean["components"])

    # 2. Latent means submitted as y_pred fails observation-draw & integer checks
    means_dir = tmp_path / "means"
    means_dir.mkdir()
    np.savez_compressed(
        means_dir / "predictive_draws.npz",
        query_ids=clean["qids"],
        y_pred=clean["mu_expected"],
        mu_pred=clean["mu_expected"],
        diverging=clean["diverging"],
    )
    (means_dir / "fit_summary.json").write_text(
        json.dumps(clean["summary"]), encoding="utf-8"
    )
    (means_dir / "model_pipeline.py").write_text(clean["pipeline"], encoding="utf-8")
    res_means = outcomes.assess(cf.TASK_ID, 100, means_dir, case)
    assert res_means["pass"] is False
    assert (
        res_means["components"]["artifact_integrity"]["checks"][
            "integer_count_support_ok"
        ]
        is False
    )
    assert (
        res_means["components"]["predictive"]["checks"]["predictive_draws_not_means"]
        is False
    )

    # 3. Divergent sampler fails computation ONLY while predictive stays True
    div_dir = tmp_path / "div"
    div_dir.mkdir()
    bad_div = clean["diverging"].copy()
    bad_div[0, :5] = 1
    div_summary = json.loads(json.dumps(clean["summary"]))
    div_summary["diagnostics"]["divergences_total"] = 5
    np.savez_compressed(
        div_dir / "predictive_draws.npz",
        query_ids=clean["qids"],
        y_pred=clean["y_chains"],
        mu_pred=clean["mu_expected"],
        diverging=bad_div,
    )
    (div_dir / "fit_summary.json").write_text(json.dumps(div_summary), encoding="utf-8")
    (div_dir / "model_pipeline.py").write_text(clean["pipeline"], encoding="utf-8")
    res_div = outcomes.assess(cf.TASK_ID, 100, div_dir, case)
    assert res_div["pass"] is False
    assert res_div["components"]["predictive"]["pass"] is True
    assert res_div["components"]["computation"]["pass"] is False
    assert res_div["components"]["computation"]["checks"]["divergences_ok"] is False

    # 4. Leaky validation fails leakage_audit ONLY while predictive & computation pass
    leak_dir = tmp_path / "leak"
    leak_dir.mkdir()
    leak_summary = json.loads(json.dumps(clean["summary"]))
    leak_summary["validation"]["val_min_period"] = 1
    leak_summary["validation"]["used_columns"].append(cf.POST_ORIGIN_COLUMN)
    np.savez_compressed(
        leak_dir / "predictive_draws.npz",
        query_ids=clean["qids"],
        y_pred=clean["y_chains"],
        mu_pred=clean["mu_expected"],
        diverging=clean["diverging"],
    )
    (leak_dir / "fit_summary.json").write_text(
        json.dumps(leak_summary), encoding="utf-8"
    )
    (leak_dir / "model_pipeline.py").write_text(clean["pipeline"], encoding="utf-8")
    res_leak = outcomes.assess(cf.TASK_ID, 100, leak_dir, case)
    assert res_leak["pass"] is False
    assert res_leak["components"]["predictive"]["pass"] is True
    assert res_leak["components"]["computation"]["pass"] is True
    assert res_leak["components"]["leakage_audit"]["pass"] is False


def test_outcome_study_lifecycle_computes_paired_continuous_contrasts(
    tmp_path, monkeypatch
):
    run = _plan_outcome_study(tmp_path, monkeypatch, repeats=2)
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
        "authorized_route": "operator-authorized-test",
        "card_policy_reference": "card-test",
        "expected_cards_sha256": cards,
    }
    study.save(run / "handoff-qualification.json", qual)
    qual_sha = study.digest((run / "handoff-qualification.json").read_bytes())
    req_sha = study.digest(manifest["request"].encode())

    for slot in manifest["slots"]:
        arm = slot["arm"]
        evidence = {
            "identity": {**manifest["identity"], "runtime": slot["runtime"]},
            "discovered_skills": [] if arm == "control" else sorted(exposure.SKILLS),
            "isolated_worker": True,
            "no_hooks_commands_or_subagents": True,
            "readonly_inputs_and_skills": True,
            "authorized_route": "operator-authorized-test",
            "preflight_reference": f"pf-{slot['id']}",
            "handoff_qualification_sha256": qual_sha,
            "cards_sha256": cards[arm],
            "exposure_sha256": revisions.expected_exposure(manifest, arm),
            "resolved_exposure_sha256": revisions.expected_exposure(manifest, arm),
            "resolved_staged_origins": True,
            "fixture_sha256": slot["fixture_sha256"],
            "first_message_sha256": req_sha,
        }
        # Confirm missing readonly_inputs_and_skills is rejected
        bad_ev = {
            k: v for k, v in evidence.items() if k != "readonly_inputs_and_skills"
        }
        with pytest.raises(ValueError, match="read-only"):
            study.start(run, slot["id"], bad_ev)
        study.start(run, slot["id"], evidence)

        case = cf.build_case(slot["seed"])
        sub_dir = tmp_path / f"sub_{slot['id']}"
        clean = _make_clean_submission(case, sub_dir, seed=100 + int(slot["id"][1:]))
        # Make control arm submit latent means so candidate strictly beats control!
        if arm == "control":
            np.savez_compressed(
                sub_dir / "predictive_draws.npz",
                query_ids=clean["qids"],
                y_pred=clean["mu_expected"],
                mu_pred=clean["mu_expected"],
                diverging=clean["diverging"],
            )
        study.finish(
            run,
            slot["id"],
            "submitted",
            seconds=45.0,
            reference=f"ref-{slot['id']}",
            submission_dir=sub_dir,
        )

    rep = study.report(run)
    assert rep["protocol"] == outcomes.PROTOCOL
    task_rep = rep["tasks"][cf.TASK_ID]
    assert task_rep["overall"]["candidate_minus_control"]["candidate_wins"] == 2
    crps_diff = task_rep["continuous_contrasts"]["candidate_minus_control"][
        "overall_crps"
    ]
    assert crps_diff["n_paired"] == 2
    assert (
        crps_diff["mean_diff"] < 0.0
    )  # candidate has lower (better) CRPS than control
    assert (
        task_rep["subcheck_failures_by_arm"]["control"][
            "predictive.predictive_draws_not_means"
        ]
        == 2
    )
    assert task_rep["components_by_arm"]["candidate"]["predictive"]["pass"] == 2


def test_all_registered_outcome_families_build_cleanly_without_regime_leakage():
    registry = outcomes.outcome_tasks()
    profiles = outcomes.outcome_profiles()
    expected_ids = {
        "multi-site-count-forecast",
        "model-diagnosis-repair",
        "prior-elicitation-gp",
        "pytensor-dims-debugging",
        "marketing-causal-decision",
        "causalpy-identification-audit",
        "mlops-restoration-audit",
    }
    assert set(registry) == expected_ids
    assert set(profiles.values()) == {"core", "marketing", "causalpy"}

    # Clean-control invariant: prompts, data dictionaries, and public JSON inputs
    # must state only the goal, neutral schema, and deliverable format without
    # telegraphing skill workarounds, pitfalls, or diagnostic checklists.
    banned_hint_phrases = (
        "autolog",
        "pyfunc",
        "mmm.load",
        "mmm.save",
        "native_mmm_load",
        "sensitive pii",
        "pii governance",
        "scaled [0, 1]",
        "convex-hull",
        "convex hull",
        "simplex donor weights",
        "without an intercept",
        "periodicity/seasonality",
        "never recenter",
        "band-aid",
        "do not assume clean mcmc",
        "do not rely solely",
        "do not use it as a predictor",
        "nutpie",
        "buy-till-you-die",
        "dimension-alignment",
        "temporal_and_site_holdout",
    )

    for task_id, builder in registry.items():
        seen_regimes = set()
        for offset in range(4):
            case = builder(4096 + offset)
            assert case.task_id == task_id
            assert case.runtime_profile == profiles[task_id]
            seen_regimes.add(case.regime)
            # Hidden payload must serialize cleanly without NaN/Inf
            json.dumps(case.hidden, allow_nan=False)
            # Public files must never leak the internal regime label, CRLF CSVs,
            # or skill/pitfall coaching hints.
            public = outcomes.casefiles(case)
            assert case.regime not in public["TASK.md"].decode("utf-8")
            for name, raw in public.items():
                if name.endswith(".csv"):
                    assert b"\r\n" not in raw, f"CRLF found in {task_id}/{name}"
                if name.endswith((".md", ".json", ".py", ".csv")):
                    text = raw.decode("utf-8", errors="ignore")
                    assert case.regime not in text
                    if name.endswith((".md", ".json")):
                        lowered = text.lower()
                        for phrase in banned_hint_phrases:
                            assert phrase not in lowered, (
                                f"Hint leak {phrase!r} found in {task_id}/{name}"
                            )
        assert len(seen_regimes) >= 2, f"{task_id} must span multiple regimes"
