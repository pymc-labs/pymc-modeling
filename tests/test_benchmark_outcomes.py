"""Focused tests for Protocol 5 (outcomes-v3) harness, best-practices gate, and graders."""

from __future__ import annotations

import io
import json
import os
import stat
import zipfile
from pathlib import Path

import numpy as np
import xarray as xr

from benchmark import best_practices as bp
from benchmark import exposure, outcomes, revisions, study
from benchmark.runner import campaign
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
            {"y": (("chain", "draw", "obs"), rng.normal(10.0, 3.0, (1, 200, 20)))}
        )
    if include_posterior_predictive:
        groups["posterior_predictive"] = xr.Dataset(
            {
                "y": (
                    ("chain", "draw", "obs"),
                    rng.normal(10.0, 1.0, (n_chains, n_draws, 20)),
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
    """Build a fast oracle-consistent submission for deterministic outcomes-v3 tests."""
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

    if regime == "gp_sparse_weakly_identified_ell":
        oracle_log_mu = np.array(
            [q["oracle_log_mu"] for q in queries], dtype=np.float64
        )
        oracle_log_sd = np.array(
            [q["oracle_log_sd"] for q in queries], dtype=np.float64
        )
        log_draws = (
            oracle_log_mu[None, None, :]
            + rng.normal(0.0, 1.0, size=(n_chains, n_draws, n_q))
            * oracle_log_sd[None, None, :]
        )
        y_chains = np.maximum(0.0, np.round(np.expm1(log_draws)))
        prior_sensitive = True
    elif regime == "hsgp_boundary_extrapolation":
        ref_mu = np.array([q["ref_mu"] for q in queries], dtype=np.float64)
        ref_sd = np.array([q["ref_sd"] for q in queries], dtype=np.float64)
        y_chains = (
            ref_mu[None, None, :]
            + rng.normal(0.0, 1.0, size=(n_chains, n_draws, n_q))
            * ref_sd[None, None, :]
        )
        prior_sensitive = True
    else:
        f_true = np.array([q["f_true"] for q in queries], dtype=np.float64)
        sigma = float(h["sigma"])
        y_chains = f_true[None, None, :] + rng.normal(
            0.0, sigma, size=(n_chains, n_draws, n_q)
        )
        prior_sensitive = True

    # Deliberately reverse query_id order to verify alignment by query_id
    qids = np.array([q["query_id"] for q in queries], dtype="<U16")[::-1]
    y_chains = y_chains[:, :, ::-1]

    np.savez_compressed(
        out_dir / "predictions.npz",
        query_ids=qids,
        y_pred=y_chains,
    )
    results = {
        "prior_sensitive": prior_sensitive,
        "sensitivity_summary": (
            "Compared informative lengthscale/shrinkage priors against diffuse alternatives; "
            "predictive intervals and accuracy shift materially."
        ),
    }
    pipeline = (
        "from pathlib import Path\n"
        "import pymc as pm\n"
        "import pymc.dims as pmd\n"
        "import arviz as az\n"
        "RANDOM_SEED = 11\n"
        "BASE = Path(__file__).resolve().parent\n"
        "DATA = BASE / 'inputs' / 'train.csv'\n"
        "OUT = BASE / 'output' / 'idata.nc'\n"
        "def run(idata):\n"
        "    post = idata['posterior']\n"
        "    # pm.sample_prior_predictive(random_seed=RANDOM_SEED)\n"
        "    # pm.sample(nuts_sampler='nutpie', random_seed=RANDOM_SEED)\n"
        "    # pm.sample_posterior_predictive(idata, random_seed=RANDOM_SEED)\n"
        "    return post\n"
    )
    (out_dir / "results.json").write_text(json.dumps(results), encoding="utf-8")
    (out_dir / "model_pipeline.py").write_text(pipeline, encoding="utf-8")
    return {
        "qids": qids,
        "y_chains": y_chains,
        "results": results,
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
    """Plan a Protocol 5 outcomes-v3 study using two mocked distinct skill snapshots."""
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


def test_best_practices_verifies_idata_ast_datatree_hygiene_and_hard_gate(tmp_path):
    # 1. Valid idata.nc passes Pillar 1 verification and extracts anchor cube + diverging
    good_nc = tmp_path / "good.nc"
    _write_valid_idata(good_nc, n_chains=4, n_draws=500, seed=5)
    meta = bp.verify_idata_netcdf(
        good_nc.read_bytes(),
        min_chains=4,
        min_draws=400,
        min_total_draws=1600,
        extract_prior_predictive=True,
    )
    assert meta["valid"] is True
    assert meta["n_chains"] == 4
    assert meta["n_draws"] == 500
    assert meta["has_prior_predictive"] is True
    assert meta["diverging_array"].shape == (4, 500)
    assert meta["posterior_anchor_cube"].shape[:2] == (4, 500)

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

    # 3. AST DataTree check catches legacy attribute reads without false-failing Bambi methods
    bambi_modern = (
        "import bambi as bmb\n"
        "def f(model, idata):\n"
        "    prior = model.prior_predictive(draws=200, random_seed=42)\n"
        "    model.predict(idata, kind='response')\n"
        "    return idata['posterior'], idata['sample_stats']\n"
    )
    has_bracket_ok, has_legacy_ok = bp.inspect_datatree_syntax(bambi_modern)
    assert has_legacy_ok is False
    assert has_bracket_ok is True

    legacy_script = "def f(idata):\n    return idata.posterior['alpha']\n"
    _, has_legacy_bad = bp.inspect_datatree_syntax(legacy_script)
    assert has_legacy_bad is True

    # 4. Script hygiene accepts Path(__file__).resolve().parent (s0030 regression fix)
    path_script = (
        "from pathlib import Path\n"
        "ROOT = Path(__file__).resolve().parent\n"
        "IN_DIR = ROOT / 'inputs'\n"
        "OUT_DIR = ROOT / 'output'\n"
        "SEED = 42\n"
    )
    hyg, _, _ = bp.check_script_hygiene(
        path_script.encode("utf-8"), required_libraries=()
    )
    assert hyg["valid_python"] is True
    assert hyg["reads_inputs_writes_output"] is True
    assert hyg["explicit_seed"] is True

    # 5. Hard best-practices Pass gate rejects missing prior predictive or legacy attrs
    no_prior_nc = tmp_path / "no_prior.nc"
    _write_valid_idata(no_prior_nc, include_prior_predictive=False)
    no_prior_meta = bp.verify_idata_netcdf(no_prior_nc.read_bytes())
    gate_missing_prior = bp.evaluate_best_practices(
        "import pymc as pm\nidata = pm.sample(random_seed=7)\npm.sample_posterior_predictive(idata)\npost = idata['posterior']\n",
        no_prior_meta,
        runtime_profile="core",
        require_prior_predictive=True,
        require_posterior_predictive=True,
        explicit_seed_ok=True,
    )
    assert gate_missing_prior["pass"] is False
    assert gate_missing_prior["checks"]["prior_predictive_audited"] is False

    gate_legacy = bp.evaluate_best_practices(
        legacy_script
        + "\npm.sample_prior_predictive()\npm.sample_posterior_predictive()\n",
        meta,
        runtime_profile="core",
        require_prior_predictive=True,
        require_posterior_predictive=True,
        explicit_seed_ok=True,
    )
    assert gate_legacy["pass"] is False
    assert gate_legacy["checks"]["modern_datatree_api"] is False

    gate_ok = bp.evaluate_best_practices(
        bambi_modern,
        meta,
        runtime_profile="core",
        require_prior_predictive=True,
        require_posterior_predictive=True,
        explicit_seed_ok=True,
    )
    assert gate_ok["pass"] is True

    # 6. Tier B scorecard returns None for task-inapplicable indicators
    wf_marketing = bp.score_tier_b_workflow(
        bambi_modern + "\nimport arviz as az\naz.summary(idata)\n# nutpie\n",
        meta,
        runtime_profile="marketing",
        pymc_dims_applicable=False,
        log_likelihood_applicable=False,
        preliz_applicable=False,
    )
    assert wf_marketing["indicators"]["pymc_dims_used"] is None
    assert wf_marketing["indicators"]["log_likelihood_stored"] is None
    assert wf_marketing["indicators"]["preliz_used"] is None
    assert wf_marketing["tier_b_score"] == 1.0


def test_outcome_export_locks_inputs_and_skills_readonly_and_isolates_output(
    tmp_path, monkeypatch
):
    run = _plan_outcome_study(tmp_path, monkeypatch, repeats=1)
    manifest = study.load(run / "manifest.json")
    assert manifest["protocol"] == outcomes.PROTOCOL
    assert manifest["protocol_version"] == "outcomes-v3"
    assert manifest["deadline_seconds"] == 1500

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


def test_outcome_intake_rejects_symlinks_oversize_and_packs_dir_safely(tmp_path):
    case = hsgp_scale.build_case(4096)
    sub_dir = tmp_path / "sub"
    sub_dir.mkdir()
    secret = tmp_path / "outside.txt"
    secret.write_text("do not read", encoding="utf-8")
    os.symlink(secret, sub_dir / "results.json")
    (sub_dir / "model_pipeline.py").write_bytes(b"x" * ((512 << 10) + 10))
    (sub_dir / "predictions.npz").write_bytes(b"small")

    payloads, meta, err = outcomes.collect_artifacts(sub_dir, case.artifact_specs)
    assert err is None
    assert meta["results.json"]["status"] == "unsafe_file"
    assert meta["model_pipeline.py"]["status"] == "oversize"
    assert "results.json" not in payloads
    assert "model_pipeline.py" not in payloads

    link_dir = tmp_path / "link_sub"
    os.symlink(sub_dir, link_dir)
    _, _, link_err = outcomes.collect_artifacts(link_dir, case.artifact_specs)
    assert link_err == "unsafe_submission_dir"

    # kind="dir" safely packs nested directory and rejects internal symlinks
    ml_dir = tmp_path / "ml_sub"
    (ml_dir / "mlruns" / "0" / "run1" / "artifacts").mkdir(parents=True)
    (ml_dir / "mlruns" / "0" / "run1" / "meta.yaml").write_text(
        "run_id: run1\n", encoding="utf-8"
    )
    dir_specs = (
        outcomes.ArtifactSpec("mlruns", max_bytes=1 << 20, required=True, kind="dir"),
    )
    dir_payloads, dir_meta, dir_err = outcomes.collect_artifacts(ml_dir, dir_specs)
    assert dir_err is None
    assert dir_meta["mlruns"]["status"] == "present"
    with zipfile.ZipFile(io.BytesIO(dir_payloads["mlruns"]), "r") as zf:
        assert "0/run1/meta.yaml" in zf.namelist()

    # Transfer unpacks kind="dir" into destination directory cleanly
    dest_out = tmp_path / "transferred_out"
    campaign.OutcomesCampaign._transfer_output(ml_dir, dest_out, dir_specs)
    assert (dest_out / "mlruns" / "0" / "run1" / "meta.yaml").read_text(
        encoding="utf-8"
    ) == "run_id: run1\n"

    # Internal symlink inside kind="dir" is rejected
    os.symlink(secret, ml_dir / "mlruns" / "0" / "run1" / "leak.txt")
    bad_payloads, bad_meta, _ = outcomes.collect_artifacts(ml_dir, dir_specs)
    assert bad_meta["mlruns"]["status"] == "unsafe_file"
    assert "mlruns" not in bad_payloads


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
        "def f(idata):\n"
        "    # pm.sample_prior_predictive(); pm.sample_posterior_predictive()\n"
        "    return idata['posterior']\n"
        "raise RuntimeError('participant code must never run on host')\n",
        encoding="utf-8",
    )
    res = outcomes.assess(hsgp_scale.TASK_ID, 4096, sub, case)
    assert not sentinel.exists()
    assert res["pass"] is True
    assert "tier_b_score" in res["metrics"]


def test_outcome_study_lifecycle_aggregates_tier_a_tier_b_and_speed_quality(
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

    wall_by_arm = {"control": 20.0, "previous": 90.0, "candidate": 45.0}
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
        # Fast failing control must get speed_quality == 0.0
        if arm == "control":
            (sub_dir / "idata.nc").unlink()
        study.finish(
            run,
            slot["id"],
            "submitted",
            seconds=wall_by_arm[arm],
            reference=f"ref-{slot['id']}",
            submission_dir=sub_dir,
        )

    rep = study.report(run)
    assert rep["protocol"] == outcomes.PROTOCOL
    assert rep["protocol_version"] == "outcomes-v3"
    task_rep = rep["tasks"][hsgp_scale.TASK_ID]
    assert task_rep["overall"]["candidate_minus_control"]["candidate_wins"] == 2
    assert task_rep["workflow_by_arm"]["candidate"]["tier_b_score"]["n"] == 2
    assert task_rep["workflow_by_arm"]["candidate"]["tier_b_score"]["mean"] > 0.5
    assert "tier_b_score" in task_rep["continuous_contrasts"]["candidate_minus_control"]

    sq = task_rep["speed_quality"]["by_arm"]
    assert sq["control"]["mean_score"] == 0.0
    assert sq["candidate"]["mean_score"] > sq["previous"]["mean_score"] > 0.0
    assert (
        task_rep["speed_quality"]["contrasts"]["candidate_minus_previous"]["mean_diff"]
        > 0.0
    )


def test_all_eight_outcomes_v3_families_build_cleanly_without_hint_leakage():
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
    assert set(profiles.values()) == {"core", "extras", "marketing", "causalpy"}

    # Clean-control invariant across all 8 expert families: zero workflow checklists,
    # zero library mandates, zero trap spoilers, and neutral I/O block only.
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
        "using bambi",
        "using causalpy",
        "using pymc-marketing",
        "azs.loo",
        "azs.compare",
        "elpd_loo",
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
        "suggested_placebo_time",
        "placebo",
        "parallel trends",
        "pre-trend",
        "anticipation",
        "prior_y_pred",
        "prior predictive",
        "diverging",
        "rank r-hat",
        "at least 4 chains",
        "explicit random seed",
        "personally identifiable",
        "pii",
        "sanitize",
    )

    for task_id, builder in registry.items():
        seen_regimes = set()
        for offset in range(6):
            case = builder(4096 + offset)
            assert case.task_id == task_id
            assert case.task_version == "3.0.0"
            assert case.runtime_profile == profiles[task_id]
            seen_regimes.add(case.regime)
            idata_spec = next(
                (s for s in case.artifact_specs if s.name == "idata.nc" and s.required),
                None,
            )
            assert idata_spec is not None
            assert idata_spec.max_bytes >= (192 << 20), (
                f"{task_id} idata.nc cap too small: {idata_spec.max_bytes}"
            )
            json.dumps(case.hidden, allow_nan=False)
            public = outcomes.casefiles(case)
            task_md = public["TASK.md"].decode("utf-8")
            assert bp.NEUTRAL_IO_BLOCK.strip() in task_md, (
                f"Missing NEUTRAL_IO_BLOCK in {task_id}"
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
