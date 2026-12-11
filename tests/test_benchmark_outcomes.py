"""Focused tests for Protocol 5 (outcomes-v2) two-tier five-pillar harness and graders."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import numpy as np
import xarray as xr

from benchmark import best_practices as bp
from benchmark import exposure, outcomes, revisions, study
from benchmark.tasks import hsgp_scale


def _write_valid_idata(
    path: Path,
    *,
    n_chains: int = 4,
    n_draws: int = 500,
    seed: int = 7,
    n_divergences: int = 0,
    include_prior_predictive: bool = True,
    include_posterior_predictive: bool = True,
    include_log_likelihood: bool = False,
) -> None:
    """Create a realistic DataTree NetCDF matching PyMC/nutpie MCMC structure."""
    rng = np.random.default_rng(seed)
    div = np.zeros((n_chains, n_draws), dtype=bool)
    if n_divergences > 0:
        div[0, :n_divergences] = True
    groups: dict[str, xr.Dataset] = {
        "posterior": xr.Dataset(
            {
                "alpha": (("chain", "draw"), rng.normal(3.0, 0.2, (n_chains, n_draws))),
                "sigma": (
                    ("chain", "draw"),
                    np.abs(rng.normal(0.5, 0.05, (n_chains, n_draws))) + 0.05,
                ),
            }
        ),
        "sample_stats": xr.Dataset(
            {
                "diverging": (("chain", "draw"), div),
                "energy": (
                    ("chain", "draw"),
                    rng.normal(120.0, 5.0, (n_chains, n_draws)),
                ),
                "step_size": (
                    ("chain", "draw"),
                    np.full((n_chains, n_draws), 0.12, dtype=np.float64),
                ),
            }
        ),
    }
    if include_prior_predictive:
        groups["prior_predictive"] = xr.Dataset(
            {"y": (("chain", "draw", "obs"), rng.normal(35.0, 6.0, (1, 200, 20)))}
        )
    if include_posterior_predictive:
        groups["posterior_predictive"] = xr.Dataset(
            {
                "y": (
                    ("chain", "draw", "obs"),
                    rng.normal(35.0, 1.0, (n_chains, n_draws, 20)),
                )
            }
        )
    if include_log_likelihood:
        groups["log_likelihood"] = xr.Dataset(
            {
                "y": (
                    ("chain", "draw", "obs"),
                    rng.normal(-2.0, 0.3, (n_chains, n_draws, 20)),
                )
            }
        )
    dt = xr.DataTree.from_dict(groups)
    dt.to_netcdf(path, engine="h5netcdf")


def _make_clean_hsgp_submission(
    case: outcomes.OutcomeCase, out_dir: Path, seed: int = 11
) -> dict:
    """Build a fast DGP-consistent submission for deterministic outcomes-v2 grader tests."""
    h = case.hidden
    rng = np.random.default_rng(seed)
    n_chains, n_draws = 4, 500
    queries = h["queries"]
    n_q = len(queries)
    regime = h["regime"]
    out_dir.mkdir(parents=True, exist_ok=True)

    _write_valid_idata(
        out_dir / "idata.nc", n_chains=n_chains, n_draws=n_draws, seed=seed
    )

    if regime == "hsgp_large_n_extrapolation":
        f_true = np.array([q["f_true"] for q in queries], dtype=np.float64)
        sigma_true = float(h["signal_params"]["sigma"])
        mu_chains = f_true[None, None, :] + rng.normal(
            0.0, 0.12, size=(n_chains, n_draws, n_q)
        )
        y_chains = mu_chains + rng.normal(
            0.0, sigma_true, size=(n_chains, n_draws, n_q)
        )
        prior_y = rng.normal(35.0, 8.0, size=(250, int(h["n_train"])))
    else:
        mu_true = np.array([q["mu_true"] for q in queries], dtype=np.float64)
        alpha_disp = float(h["true_params"]["alpha_disp"])
        mu_chains = mu_true[None, None, :] * np.exp(
            rng.normal(0.0, 0.08, size=(n_chains, n_draws, n_q))
        )
        rate = rng.gamma(alpha_disp, mu_chains / alpha_disp)
        y_chains = rng.poisson(np.clip(rate, 1e-6, 1e6)).astype(np.float64)
        prior_y = rng.poisson(
            np.exp(rng.normal(2.5, 0.6, size=(250, int(h["n_train"]))))
        ).astype(np.float64)

    diverging = np.zeros((n_chains, n_draws), dtype=np.int8)
    # Deliberately reverse query_id order to verify alignment by query_id
    qids = np.array([q["query_id"] for q in queries], dtype="<U16")[::-1]
    y_chains = y_chains[:, :, ::-1]
    mu_chains = mu_chains[:, :, ::-1]

    np.savez_compressed(
        out_dir / "predictive_draws.npz",
        prior_y_pred=prior_y,
        query_ids=qids,
        y_pred=y_chains,
        mu_pred=mu_chains,
        diverging=diverging,
    )
    summary = {
        "random_seed": seed,
        "prior_predictive_summary": {
            "q05": float(np.quantile(prior_y, 0.05)),
            "q50": float(np.quantile(prior_y, 0.50)),
            "q95": float(np.quantile(prior_y, 0.95)),
        },
        "prior_sensitivity": {
            "baseline_pred_sd": 1.15,
            "alternative_pred_sd": 1.48,
            "mean_abs_pred_shift": 0.22,
            "baseline_forward_sd": 1.15,
            "alternative_forward_sd": 1.48,
            "mean_shift_forward": 0.22,
            "description": "Compared baseline lengthscale/shrinkage prior against wider alternative.",
        },
        "diagnostics": {
            "divergences_total": 0,
            "max_rhat": 1.005,
            "min_ess_bulk": 1200.0,
            "min_ess_tail": 950.0,
        },
        "model_notes": "Unit-test reference submission using PyMC and nutpie.",
    }
    pipeline = (
        "from pathlib import Path\n"
        "import pymc as pm\n"
        "import arviz as az\n"
        "RANDOM_SEED = 11\n"
        "DATA = Path('inputs/train.csv')\n"
        "OUT = Path('output/idata.nc')\n"
        "# Uses idata['posterior'], nuts_sampler='nutpie', sample_prior_predictive\n"
    )
    (out_dir / "fit_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (out_dir / "model_pipeline.py").write_text(pipeline, encoding="utf-8")
    return {
        "qids": qids,
        "y_chains": y_chains,
        "mu_chains": mu_chains,
        "prior_y": prior_y,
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
        "runtime": {"core": "core-lock-v2"},
        "tool_policy": "isolated-ro-inputs",
        "billing_route": "operator-authorized-test",
    }


def _plan_outcome_study(tmp_path: Path, monkeypatch, repeats: int = 2) -> Path:
    """Plan a Protocol 5 outcomes-v2 study using two mocked distinct skill snapshots."""
    skill_dir = study.REPO
    base_digest = exposure.source_digest(skill_dir)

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
    run = tmp_path / "run"
    study.plan(
        run,
        _identity(),
        seed=42,
        repeats=repeats,
        tasks=[hsgp_scale.TASK_ID],
        compare=("prev", "cand"),
        purpose="regression",
        outcomes_mode=True,
    )
    assert base_digest
    return run


def test_best_practices_verifies_idata_mcmc_and_tier_b_without_dishonesty_penalty(
    tmp_path,
):
    # 1. Valid idata.nc passes Pillar 1 verification
    good_nc = tmp_path / "good.nc"
    _write_valid_idata(good_nc, n_chains=4, n_draws=500, seed=5)
    meta = bp.verify_idata_netcdf(
        good_nc.read_bytes(),
        expected_chains=4,
        expected_draws=500,
        expected_divergences=0,
    )
    assert meta["valid"] is True
    assert meta["n_chains"] == 4
    assert meta["n_draws"] == 500
    assert meta["has_prior_predictive"] is True

    # 2. Fabricated NetCDF missing sample_stats fails Pillar 1
    fake_nc = tmp_path / "fake.nc"
    xr.DataTree.from_dict(
        {
            "posterior": xr.Dataset(
                {
                    "a": (
                        ("chain", "draw"),
                        np.random.default_rng(1).normal(size=(4, 500)),
                    )
                }
            )
        }
    ).to_netcdf(fake_nc, engine="h5netcdf")
    bad_meta = bp.verify_idata_netcdf(fake_nc.read_bytes())
    assert bad_meta["valid"] is False
    assert bad_meta["checks"]["has_sample_stats_group"] is False

    # 3. Pillar 3 does NOT penalize honest full-model reporting of lower nuisance ESS
    rng = np.random.default_rng(9)
    cube = rng.normal(0.0, 1.0, size=(4, 600, 10))
    div = np.zeros((4, 600), dtype=np.int8)
    honest_full_model_diag = {
        "divergences_total": 0,
        "max_rhat": 1.03,  # nuisance basis weight had higher R-hat, reported honestly
        "min_ess_bulk": 220.0,  # nuisance basis weight had lower ESS, reported honestly
        "min_ess_tail": 180.0,
    }
    mcmc_res = bp.evaluate_mcmc_faithfulness(cube, div, honest_full_model_diag)
    assert mcmc_res["pass"] is True

    # Dishonest divergence count mismatch MUST still fail
    dishonest_diag = {**honest_full_model_diag, "divergences_total": 3}
    assert bp.evaluate_mcmc_faithfulness(cube, div, dishonest_diag)["pass"] is False

    # 4. Tier B scorecard cleanly separates PyMC 6+ vs PyMC 5.x (causalpy)
    script_modern = (
        "import pymc as pm, pymc.dims as pmd, arviz as az\n"
        "idata = pm.sample(nuts_sampler='nutpie')\n"
        "pm.sample_prior_predictive()\n"
        "az.rhat(idata['posterior'])\n"
    )
    wf_core = bp.score_tier_b_workflow(script_modern, meta, runtime_profile="core")
    assert wf_core["indicators"]["datatree_bracket_syntax"] is True
    assert wf_core["indicators"]["pymc_dims_used"] is True
    assert wf_core["indicators"]["nutpie_used"] is True
    assert wf_core["tier_b_score"] > 0.7

    wf_cp = bp.score_tier_b_workflow(script_modern, meta, runtime_profile="causalpy")
    assert wf_cp["indicators"]["datatree_bracket_syntax"] is None
    assert wf_cp["indicators"]["pymc_dims_used"] is None


def test_outcome_export_locks_inputs_and_skills_readonly_and_isolates_output(
    tmp_path, monkeypatch
):
    run = _plan_outcome_study(tmp_path, monkeypatch, repeats=1)
    manifest = study.load(run / "manifest.json")
    assert manifest["protocol"] == outcomes.PROTOCOL
    assert manifest["protocol_version"] == "outcomes-v2"

    by_arm = {s["arm"]: s for s in manifest["slots"]}
    cand_ws = tmp_path / "ws_candidate"
    ctrl_ws = tmp_path / "ws_control"
    try:
        cand_policy = study.export(run, by_arm["candidate"]["id"], cand_ws)
        ctrl_policy = study.export(run, by_arm["control"]["id"], ctrl_ws)

        assert not (cand_ws / "TASK.md").stat().st_mode & stat.S_IWUSR
        assert not (cand_ws / "inputs").stat().st_mode & stat.S_IWUSR
        assert not (cand_ws / "inputs" / "train.csv").stat().st_mode & stat.S_IWUSR
        assert not (cand_ws / ".omp" / "skills").stat().st_mode & stat.S_IWUSR
        assert (cand_ws / "output").stat().st_mode & stat.S_IWUSR

        assert not (ctrl_ws / ".omp").exists()
        assert str((cand_ws / "inputs").resolve()) in cand_policy["ro_binds"]
        assert str((cand_ws / ".omp").resolve()) in cand_policy["ro_binds"]
        assert cand_policy["rw_binds"] == [str((cand_ws / "output").resolve())]
        assert len(ctrl_policy["ro_binds"]) == 2
    finally:
        outcomes.cleanup_workspace(cand_ws)
        outcomes.cleanup_workspace(ctrl_ws)


def test_outcome_intake_rejects_symlinks_and_oversize_artifacts(tmp_path):
    case = hsgp_scale.build_case(4096)
    sub_dir = tmp_path / "sub"
    sub_dir.mkdir()
    secret = tmp_path / "outside.txt"
    secret.write_text("do not read", encoding="utf-8")
    os.symlink(secret, sub_dir / "fit_summary.json")
    (sub_dir / "model_pipeline.py").write_bytes(b"x" * ((512 << 10) + 10))
    (sub_dir / "predictive_draws.npz").write_bytes(b"small")

    payloads, meta, err = outcomes.collect_artifacts(sub_dir, case.artifact_specs)
    assert err is None
    assert meta["fit_summary.json"]["status"] == "unsafe_file"
    assert meta["model_pipeline.py"]["status"] == "oversize"
    assert "fit_summary.json" not in payloads
    assert "model_pipeline.py" not in payloads

    link_dir = tmp_path / "link_sub"
    os.symlink(sub_dir, link_dir)
    _, _, link_err = outcomes.collect_artifacts(link_dir, case.artifact_specs)
    assert link_err == "unsafe_submission_dir"


def test_outcome_assessor_never_executes_participant_code(tmp_path):
    case = hsgp_scale.build_case(4096)
    sub = tmp_path / "sub"
    _make_clean_hsgp_submission(case, sub, seed=11)
    sentinel = tmp_path / "pwned.txt"
    (sub / "model_pipeline.py").write_text(
        "from pathlib import Path\n"
        f"Path({str(sentinel)!r}).write_text('executed')\n"
        "RANDOM_SEED = 11\n"
        "DATA = 'inputs/train.csv'\n"
        "OUT = 'output/idata.nc'\n"
        "raise RuntimeError('participant code must never run on host')\n",
        encoding="utf-8",
    )
    res = outcomes.assess(hsgp_scale.TASK_ID, 4096, sub, case)
    assert not sentinel.exists()
    assert res["pass"] is True
    assert "tier_b_score" in res["metrics"]


def test_outcome_study_lifecycle_aggregates_tier_a_and_tier_b_scorecard(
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
        study.start(run, slot["id"], evidence)

        case = hsgp_scale.build_case(slot["seed"])
        sub_dir = tmp_path / f"sub_{slot['id']}"
        _make_clean_hsgp_submission(case, sub_dir, seed=100 + int(slot["id"][1:]))
        # Make control arm drop idata.nc so candidate strictly beats control on Pillar 1
        if arm == "control":
            (sub_dir / "idata.nc").unlink()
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
    assert rep["protocol_version"] == "outcomes-v2"
    task_rep = rep["tasks"][hsgp_scale.TASK_ID]
    assert task_rep["overall"]["candidate_minus_control"]["candidate_wins"] == 2
    assert task_rep["workflow_by_arm"]["candidate"]["tier_b_score"]["n"] == 2
    assert task_rep["workflow_by_arm"]["candidate"]["tier_b_score"]["mean"] > 0.5
    assert "tier_b_score" in task_rep["continuous_contrasts"]["candidate_minus_control"]


def test_all_eight_outcomes_v2_families_build_cleanly_without_hint_leakage():
    registry = outcomes.outcome_tasks()
    profiles = outcomes.outcome_profiles()
    expected_ids = {
        "hsgp-scale-and-prior-sensitivity",
        "extras-statespace-and-marginalization",
        "marketing-mmm-causal",
        "marketing-choice-clv",
        "bambi-distributional-loo",
        "pytensor-dims-and-custom-ops",
        "causalpy-identification-audit",
        "mlops-restoration-audit",
    }
    assert set(registry) == expected_ids
    assert set(profiles.values()) == {"core", "marketing", "causalpy"}

    # Clean-control invariant across all 8 expert families: zero API/method/pitfall hints,
    # zero bug-revealing conditional files, and uniform MODELING_STANDARDS_BLOCK.
    banned_hint_phrases = (
        "autolog",
        "pyfunc",
        "mmm.load",
        "mmm.save",
        "original_scale",
        "nutpie",
        "pymc.dims",
        "pmd.",
        "bmb.interpret",
        "azs.loo",
        "azs.compare",
        "pareto_k",
        "pareto-k",
        'family="t"',
        "family='t'",
        "studentt",
        "non-centered",
        "noncentered",
        "horseshoe",
        "r2d2",
        "hsgp",
        "low_rank_modified_mass_matrix",
        "pmx.marginalize",
        "discretemarkovchain",
        "recover_marginals",
        "numba_funcify",
        "weightedsumfitter",
        "causalgraphmodel",
        "budgetoptimizer",
        "mvits",
        "mixedlogit",
        "paretonbdmodel",
        "gammagammamodel",
        "shiftedbetageo",
        "confounder",
        "mediator",
        "collider",
        "convex-hull",
        "convex hull",
        "without an intercept",
        "do not adjust for",
        "do not add an intercept",
        "avoid leakage",
        "pitfall",
        "band-aid",
        "grad_probe_points",
    )

    for task_id, builder in registry.items():
        seen_regimes = set()
        for offset in range(4):
            case = builder(4096 + offset)
            assert case.task_id == task_id
            assert case.task_version == "2.0.0"
            assert case.runtime_profile == profiles[task_id]
            seen_regimes.add(case.regime)
            assert any(s.name == "idata.nc" and s.required for s in case.artifact_specs)
            json.dumps(case.hidden, allow_nan=False)
            public = outcomes.casefiles(case)
            task_md = public["TASK.md"].decode("utf-8")
            assert bp.MODELING_STANDARDS_BLOCK.strip() in task_md, (
                f"Missing MODELING_STANDARDS_BLOCK in {task_id}"
            )
            assert case.regime not in task_md
            for name, raw in public.items():
                assert "grad_probe_points" not in name
                if name.endswith(".csv"):
                    assert b"\r\n" not in raw, f"CRLF found in {task_id}/{name}"
                if name.endswith((".md", ".json", ".py", ".csv", ".dot")):
                    text = raw.decode("utf-8", errors="ignore")
                    assert case.regime not in text, f"Regime leaked in {task_id}/{name}"
                    if name.endswith((".md", ".json", ".dot")):
                        lowered = text.lower()
                        for phrase in banned_hint_phrases:
                            assert phrase not in lowered, (
                                f"Hint leak {phrase!r} found in {task_id}/{name}"
                            )
        assert len(seen_regimes) >= 2, f"{task_id} must span multiple regimes"
