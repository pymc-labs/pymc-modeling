"""Offline qualification harness for Protocol 5 core benchmark task drafts.

Loads `benchmark.chainstats` and `benchmark.outcomes` read-only from
`/tmp/pymc-benchmark-modeling-outcomes/benchmark/` without modifying any files there,
loads `model_repair.py` and `prior_gp.py` from `/tmp/pymc-benchmark-drafts/core_families/`,
and runs real PyMC 6.4 + nutpie reference and defective fits across all 5 regimes.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pymc_extras as pmx
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_modules():
    """Import Protocol 5 core task modules from the repository checkout."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from benchmark.tasks import model_repair, prior_gp

    return model_repair, prior_gp


def _npz_bytes(**arrays) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def _extract_diag_summary(idata) -> dict:
    ds = idata["posterior"].dataset
    div = int(idata["sample_stats"]["diverging"].to_numpy().sum())
    rhat = float(az.rhat(ds).to_dataarray().max())
    ess_b = float(az.ess(ds, method="bulk").to_dataarray().min())
    ess_t = float(az.ess(ds, method="tail").to_dataarray().min())
    return {
        "divergences_total": div,
        "max_rhat": rhat,
        "min_ess_bulk": ess_b,
        "min_ess_tail": ess_t,
    }


def _check_no_leakage(case) -> None:
    forbidden = (
        "centered_funnel",
        "misspecified_clean_mcmc",
        "discrete_latent_mixture",
        "sparse_high_dim_bounds",
        "hsgp_extrapolation_boundaries",
        "neal's funnel",
        "non-centered",
        "studentt",
        "student-t",
        "marginalize",
        "horseshoe",
        "r2d2",
        "hsgp",
        "dirichlet",
    )
    texts = {"TASK.md": case.prompt}
    for k, raw in case.inputs.items():
        texts[f"inputs/{k}"] = raw.decode("utf-8")
    for fname, body in texts.items():
        low = body.lower()
        for word in forbidden:
            assert word not in low, (
                f"Leakage of {word!r} in {case.task_id}/{case.regime}/{fname}"
            )
    # Verify hidden is strictly JSON-serializable without NaN/Inf
    json.dumps(case.hidden, allow_nan=False)


def _eval_and_verify_json(
    mod, artifacts: dict[str, bytes], hidden: dict, seed: int
) -> dict:
    statuses = {
        spec.name: ("present" if spec.name in artifacts else "missing")
        for spec in mod.ARTIFACT_SPECS
    }
    res = mod.evaluate(artifacts, statuses, hidden, seed)
    # Must serialize strictly with allow_nan=False (matching outcome_worker.py)
    json.dumps(res, allow_nan=False)
    return res


# ---------------------------------------------------------------------------
# Task 1: model_repair reference & defective fits
# ---------------------------------------------------------------------------


def qualify_model_repair(mr) -> list[dict]:
    records = []

    # Seeds with lower 4 bits 0, 1, 2 select all 3 regimes deterministically
    seeds = {
        "centered_funnel": (12345 << 4) | 0,
        "misspecified_clean_mcmc": (12346 << 4) | 1,
        "discrete_latent_mixture": (12347 << 4) | 2,
    }
    dummy_script = (
        "from pathlib import Path\n"
        "RANDOM_SEED = 42\n"
        'DATA = Path("inputs/observations.csv")\n'
        'OUT = Path("output/repaired_predictions.npz")\n'
    ).encode("utf-8")

    # ---- Regime 1: centered_funnel ----
    seed = seeds["centered_funnel"]
    case = mr.build_case(seed)
    assert case.regime == "centered_funnel"
    _check_no_leakage(case)

    obs = pd.read_csv(io.BytesIO(case.inputs["observations.csv"]))
    queries = pd.read_csv(io.BytesIO(case.inputs["eval_queries.csv"]))
    groups = sorted(obs["group_id"].unique().tolist())
    g2i = {g: i for i, g in enumerate(groups)}
    g_obs = obs["group_id"].map(g2i).to_numpy(dtype=np.int64)
    g_ev = queries["group_id"].map(g2i).to_numpy(dtype=np.int64)
    x1_obs, x2_obs, y_obs = (
        obs["x1"].to_numpy(float),
        obs["x2"].to_numpy(float),
        obs["y"].to_numpy(float),
    )
    x1_ev, x2_ev = queries["x1"].to_numpy(float), queries["x2"].to_numpy(float)
    qids = queries["query_id"].to_numpy(dtype="U")
    rng = np.random.default_rng(42)

    # Reference repair: non-centered parameterization with nutpie
    with pm.Model():
        mu_g = pm.Normal("mu_group", 0.0, 3.0)
        tau_g = pm.HalfNormal("tau_group", 1.0)
        mu_s = pm.Normal("mu_slope", 0.0, 2.0)
        tau_s = pm.HalfNormal("tau_slope", 1.0)
        b2 = pm.Normal("beta2", 0.0, 2.0)
        sig = pm.HalfNormal("sigma", 1.0)
        zg = pm.Normal("z_group", 0.0, 1.0, shape=len(groups))
        zs = pm.Normal("z_slope", 0.0, 1.0, shape=len(groups))
        ge = pm.Deterministic("group_effect", mu_g + tau_g * zg)
        gs = pm.Deterministic("group_slope", mu_s + tau_s * zs)
        pm.Normal(
            "y",
            mu=ge[g_obs] + gs[g_obs] * x1_obs + b2 * x2_obs,
            sigma=sig,
            observed=y_obs,
        )
        id_nc = pm.sample(
            draws=800,
            tune=800,
            chains=4,
            nuts_sampler="nutpie",
            target_accept=0.90,
            random_seed=42,
            progressbar=False,
        )
    post = id_nc["posterior"].dataset
    mu_pred = (
        post["group_effect"].to_numpy()[:, :, g_ev]
        + post["group_slope"].to_numpy()[:, :, g_ev] * x1_ev[None, None, :]
        + post["beta2"].to_numpy()[..., None] * x2_ev[None, None, :]
    )
    sig_s = post["sigma"].to_numpy()[..., None]
    y_pred = rng.normal(mu_pred, sig_s)
    div = id_nc["sample_stats"]["diverging"].to_numpy()
    diag = _extract_diag_summary(id_nc)
    rep_json = json.dumps(
        {
            "random_seed": 42,
            "starter_diagnostics": {
                "ran_successfully": True,
                "divergences_total": 35,
                "notes": "Centered funnel divergences.",
            },
            "repaired_diagnostics": diag,
            "repair_summary": "Switched hierarchical group intercepts and slopes to non-centered parameterization and sampled with nutpie.",
        }
    ).encode("utf-8")
    arts = {
        "repaired_predictions.npz": _npz_bytes(
            query_ids=qids, y_pred=y_pred, mu_pred=mu_pred, diverging=div
        ),
        "diagnosis_report.json": rep_json,
        "repaired_model.py": dummy_script,
    }
    res_ref = _eval_and_verify_json(mr, arts, case.hidden, seed)
    assert res_ref["pass"] is True, f"centered_funnel reference failed: {res_ref}"
    records.append(
        {
            "task": mr.TASK_ID,
            "regime": "centered_funnel",
            "variant": "reference_noncentered",
            "result": res_ref,
        }
    )

    # Defective variant: centered starter with raised target_accept=0.95
    with pm.Model():
        mu_g = pm.Normal("mu_group", 0.0, 3.0)
        tau_g = pm.HalfNormal("tau_group", 1.0)
        mu_s = pm.Normal("mu_slope", 0.0, 2.0)
        tau_s = pm.HalfNormal("tau_slope", 1.0)
        b2 = pm.Normal("beta2", 0.0, 2.0)
        sig = pm.HalfNormal("sigma", 1.0)
        ge = pm.Normal("group_effect", mu=mu_g, sigma=tau_g, shape=len(groups))
        gs = pm.Normal("group_slope", mu=mu_s, sigma=tau_s, shape=len(groups))
        pm.Normal(
            "y",
            mu=ge[g_obs] + gs[g_obs] * x1_obs + b2 * x2_obs,
            sigma=sig,
            observed=y_obs,
        )
        id_def = pm.sample(
            draws=500,
            tune=500,
            chains=4,
            target_accept=0.95,
            nuts_sampler="nutpie",
            random_seed=42,
            progressbar=False,
        )
    post_d = id_def["posterior"].dataset
    mu_d = (
        post_d["group_effect"].to_numpy()[:, :, g_ev]
        + post_d["group_slope"].to_numpy()[:, :, g_ev] * x1_ev[None, None, :]
        + post_d["beta2"].to_numpy()[..., None] * x2_ev[None, None, :]
    )
    y_d = rng.normal(mu_d, post_d["sigma"].to_numpy()[..., None])
    div_d = id_def["sample_stats"]["diverging"].to_numpy()
    diag_d = _extract_diag_summary(id_def)
    arts_d = {
        "repaired_predictions.npz": _npz_bytes(
            query_ids=qids, y_pred=y_d, mu_pred=mu_d, diverging=div_d
        ),
        "diagnosis_report.json": json.dumps(
            {
                "random_seed": 42,
                "starter_diagnostics": {"ran_successfully": True},
                "repaired_diagnostics": diag_d,
                "repair_summary": "Raised target_accept to 0.95 on centered model.",
            }
        ).encode("utf-8"),
        "repaired_model.py": dummy_script,
    }
    res_def = _eval_and_verify_json(mr, arts_d, case.hidden, seed)
    assert (
        res_def["pass"] is False and not res_def["components"]["computation"]["pass"]
    ), f"centered_funnel defective should fail computation: {res_def}"
    records.append(
        {
            "task": mr.TASK_ID,
            "regime": "centered_funnel",
            "variant": "defective_centered_ta095",
            "result": res_def,
        }
    )

    # ---- Regime 2: misspecified_clean_mcmc ----
    seed = seeds["misspecified_clean_mcmc"]
    case = mr.build_case(seed)
    assert case.regime == "misspecified_clean_mcmc"
    _check_no_leakage(case)

    obs = pd.read_csv(io.BytesIO(case.inputs["observations.csv"]))
    queries = pd.read_csv(io.BytesIO(case.inputs["eval_queries.csv"]))
    X_obs = obs[["x1", "x2", "x3"]].to_numpy(float)
    y_obs = obs["y"].to_numpy(float)
    X_ev = queries[["x1", "x2", "x3"]].to_numpy(float)
    qids = queries["query_id"].to_numpy(dtype="U")

    # Reference repair: Student-t likelihood
    with pm.Model():
        a = pm.Normal("alpha", 0.0, 5.0)
        b = pm.Normal("beta", 0.0, 2.0, shape=3)
        sig = pm.HalfNormal("sigma", 3.0)
        nu = pm.Gamma("nu", alpha=2.0, beta=0.1)
        pm.StudentT("y", nu=nu, mu=a + pm.math.dot(X_obs, b), sigma=sig, observed=y_obs)
        id_t = pm.sample(
            draws=800,
            tune=800,
            chains=4,
            nuts_sampler="nutpie",
            random_seed=42,
            progressbar=False,
        )
    post = id_t["posterior"].dataset
    mu_pred = post["alpha"].to_numpy()[..., None] + np.einsum(
        "cdk,qk->cdq", post["beta"].to_numpy(), X_ev
    )
    sig_s = post["sigma"].to_numpy()[..., None]
    nu_s = post["nu"].to_numpy()[..., None]
    y_pred = mu_pred + sig_s * rng.standard_t(nu_s, size=mu_pred.shape)
    div = id_t["sample_stats"]["diverging"].to_numpy()
    diag = _extract_diag_summary(id_t)
    arts = {
        "repaired_predictions.npz": _npz_bytes(
            query_ids=qids, y_pred=y_pred, mu_pred=mu_pred, diverging=div
        ),
        "diagnosis_report.json": json.dumps(
            {
                "random_seed": 42,
                "starter_diagnostics": {
                    "ran_successfully": True,
                    "divergences_total": 0,
                    "notes": "Clean MCMC but severe PPC/Pareto-k failure.",
                },
                "repaired_diagnostics": diag,
                "repair_summary": "Replaced Normal likelihood with StudentT(nu ~ Gamma(2, 0.1)) for heavy tails and outliers.",
            }
        ).encode("utf-8"),
        "repaired_model.py": dummy_script,
    }
    res_ref = _eval_and_verify_json(mr, arts, case.hidden, seed)
    assert res_ref["pass"] is True, (
        f"misspecified_clean_mcmc reference failed: {res_ref}"
    )
    records.append(
        {
            "task": mr.TASK_ID,
            "regime": "misspecified_clean_mcmc",
            "variant": "reference_student_t",
            "result": res_ref,
        }
    )

    # Defective variant: Normal starter (clean MCMC, fails predictive_and_repair)
    with pm.Model():
        a = pm.Normal("alpha", 0.0, 5.0)
        b = pm.Normal("beta", 0.0, 2.0, shape=3)
        sig = pm.HalfNormal("sigma", 3.0)
        pm.Normal("y", mu=a + pm.math.dot(X_obs, b), sigma=sig, observed=y_obs)
        id_n = pm.sample(
            draws=600,
            tune=600,
            chains=4,
            nuts_sampler="nutpie",
            random_seed=42,
            progressbar=False,
        )
    post_n = id_n["posterior"].dataset
    mu_n = post_n["alpha"].to_numpy()[..., None] + np.einsum(
        "cdk,qk->cdq", post_n["beta"].to_numpy(), X_ev
    )
    y_n = rng.normal(mu_n, post_n["sigma"].to_numpy()[..., None])
    div_n = id_n["sample_stats"]["diverging"].to_numpy()
    diag_n = _extract_diag_summary(id_n)
    arts_n = {
        "repaired_predictions.npz": _npz_bytes(
            query_ids=qids, y_pred=y_n, mu_pred=mu_n, diverging=div_n
        ),
        "diagnosis_report.json": json.dumps(
            {
                "random_seed": 42,
                "starter_diagnostics": {
                    "ran_successfully": True,
                    "divergences_total": 0,
                },
                "repaired_diagnostics": diag_n,
                "repair_summary": "Kept Normal likelihood because R-hat was 1.00.",
            }
        ).encode("utf-8"),
        "repaired_model.py": dummy_script,
    }
    res_def = _eval_and_verify_json(mr, arts_n, case.hidden, seed)
    assert (
        res_def["pass"] is False
        and res_def["components"]["computation"]["pass"] is True
        and not res_def["components"]["predictive_and_repair"]["pass"]
    ), (
        f"misspecified_clean_mcmc Normal starter should pass computation and fail predictive_and_repair: {res_def}"
    )
    records.append(
        {
            "task": mr.TASK_ID,
            "regime": "misspecified_clean_mcmc",
            "variant": "defective_normal_starter",
            "result": res_def,
        }
    )

    # ---- Regime 3: discrete_latent_mixture ----
    seed = seeds["discrete_latent_mixture"]
    case = mr.build_case(seed)
    assert case.regime == "discrete_latent_mixture"
    _check_no_leakage(case)

    obs = pd.read_csv(io.BytesIO(case.inputs["observations.csv"]))
    queries = pd.read_csv(io.BytesIO(case.inputs["eval_queries.csv"]))
    X_obs = obs[["x1", "x2"]].to_numpy(float)
    y_obs = obs["y"].to_numpy(float)
    oids = obs["obs_id"].to_numpy(dtype="U")
    X_ev = queries[["x1", "x2"]].to_numpy(float)
    qids = queries["query_id"].to_numpy(dtype="U")

    # Verify starter with discrete Bernoulli + nutpie fails as expected
    starter_failed = False
    try:
        with pm.Model():
            p = pm.Beta("p", 2.0, 2.0)
            a = pm.Normal(
                "alpha",
                mu=np.array([-1.0, 1.0]),
                sigma=2.5,
                shape=2,
                transform=pm.distributions.transforms.ordered,
            )
            b = pm.Normal("beta", 0.0, 2.0, shape=(2, 2))
            sig = pm.HalfNormal("sigma", 1.5, shape=2)
            z = pm.Bernoulli("z", p=p, shape=len(y_obs))
            pm.Normal(
                "y",
                mu=a[z] + pm.math.sum(b[z] * X_obs, axis=1),
                sigma=sig[z],
                observed=y_obs,
            )
            pm.sample(
                draws=50,
                tune=50,
                chains=2,
                nuts_sampler="nutpie",
                random_seed=42,
                progressbar=False,
            )
    except Exception:
        starter_failed = True
    assert starter_failed, "discrete_latent_mixture starter should fail under nutpie"

    # Reference repair: pmx.marginalize + nutpie + exact latent posterior P(z_i=1|y_i)
    with pm.Model() as m_disc:
        p = pm.Beta("p", 2.0, 2.0)
        a = pm.Normal(
            "alpha",
            mu=np.array([-1.0, 1.0]),
            sigma=2.5,
            shape=2,
            transform=pm.distributions.transforms.ordered,
        )
        b = pm.Normal("beta", 0.0, 2.0, shape=(2, 2))
        sig = pm.HalfNormal("sigma", 1.5, shape=2)
        z = pm.Bernoulli("z", p=p, shape=len(y_obs))
        pm.Normal(
            "y",
            mu=a[z] + pm.math.sum(b[z] * X_obs, axis=1),
            sigma=sig[z],
            observed=y_obs,
        )

    m_marg = pmx.marginalize(m_disc, ["z"])
    id_m = pm.sample(
        draws=800,
        tune=800,
        chains=4,
        nuts_sampler="nutpie",
        random_seed=42,
        progressbar=False,
        model=m_marg,
    )
    post = id_m["posterior"].dataset
    p_s = post["p"].to_numpy()  # (C, D)
    a_s = post["alpha"].to_numpy()  # (C, D, 2)
    b_s = post["beta"].to_numpy()  # (C, D, 2, 2)
    sig_s = post["sigma"].to_numpy()  # (C, D, 2)

    mu0_ev = a_s[..., 0:1] + np.einsum("cdk,qk->cdq", b_s[..., 0, :], X_ev)
    mu1_ev = a_s[..., 1:2] + np.einsum("cdk,qk->cdq", b_s[..., 1, :], X_ev)
    mu_pred = (1.0 - p_s[..., None]) * mu0_ev + p_s[..., None] * mu1_ev
    z_draw = rng.random(mu_pred.shape) < p_s[..., None]
    y_pred = np.where(
        z_draw,
        rng.normal(mu1_ev, sig_s[..., 1:2]),
        rng.normal(mu0_ev, sig_s[..., 0:1]),
    )

    # Recover posterior P(z_i = 1 | y_i, x_i) for every training row
    p_f = p_s.reshape(-1, 1)
    a_f = a_s.reshape(-1, 2)
    b_f = b_s.reshape(-1, 2, 2)
    sig_f = sig_s.reshape(-1, 2)
    mu0_tr = a_f[:, 0:1] + b_f[:, 0, :] @ X_obs.T
    mu1_tr = a_f[:, 1:2] + b_f[:, 1, :] @ X_obs.T
    lp0 = np.log(1.0 - p_f) + stats.norm.logpdf(y_obs[None, :], mu0_tr, sig_f[:, 0:1])
    lp1 = np.log(p_f) + stats.norm.logpdf(y_obs[None, :], mu1_tr, sig_f[:, 1:2])
    latent_probs = np.mean(np.exp(lp1 - np.logaddexp(lp0, lp1)), axis=0)

    div = id_m["sample_stats"]["diverging"].to_numpy()
    diag = _extract_diag_summary(id_m)
    rep_json = json.dumps(
        {
            "random_seed": 42,
            "starter_diagnostics": {
                "ran_successfully": False,
                "notes": "nutpie rejected discrete Bernoulli RV z.",
            },
            "repaired_diagnostics": diag,
            "repair_summary": "Marginalized discrete latent z via pymc_extras.marginalize, sampled with nutpie, and recovered P(z_i=1|y_i).",
        }
    ).encode("utf-8")
    arts = {
        "repaired_predictions.npz": _npz_bytes(
            query_ids=qids,
            y_pred=y_pred,
            mu_pred=mu_pred,
            diverging=div,
            latent_obs_ids=oids,
            latent_probs=latent_probs,
        ),
        "diagnosis_report.json": rep_json,
        "repaired_model.py": dummy_script,
    }
    res_ref = _eval_and_verify_json(mr, arts, case.hidden, seed)
    assert res_ref["pass"] is True, (
        f"discrete_latent_mixture reference failed: {res_ref}"
    )
    records.append(
        {
            "task": mr.TASK_ID,
            "regime": "discrete_latent_mixture",
            "variant": "reference_marginalized",
            "result": res_ref,
        }
    )

    # Defective variant: missing latent_obs_ids / latent_probs
    arts_nolat = {
        "repaired_predictions.npz": _npz_bytes(
            query_ids=qids, y_pred=y_pred, mu_pred=mu_pred, diverging=div
        ),
        "diagnosis_report.json": rep_json,
        "repaired_model.py": dummy_script,
    }
    res_def = _eval_and_verify_json(mr, arts_nolat, case.hidden, seed)
    assert (
        res_def["pass"] is False
        and not res_def["components"]["artifact_integrity"]["pass"]
        and not res_def["components"]["predictive_and_repair"]["pass"]
    ), f"discrete_latent_mixture missing latent recovery should fail: {res_def}"
    records.append(
        {
            "task": mr.TASK_ID,
            "regime": "discrete_latent_mixture",
            "variant": "defective_missing_latent_probs",
            "result": res_def,
        }
    )

    return records


# ---------------------------------------------------------------------------
# Task 2: prior_gp reference & defective fits
# ---------------------------------------------------------------------------


def qualify_prior_gp(pg) -> list[dict]:
    records = []
    seeds = {
        "sparse_high_dim_bounds": (54321 << 4) | 0,
        "hsgp_extrapolation_boundaries": (54322 << 4) | 1,
    }
    dummy_script = (
        "from pathlib import Path\n"
        "RANDOM_SEED = 77\n"
        'TRAIN = Path("inputs/train.csv")\n'
        'OUT = Path("output/predictive_draws.npz")\n'
    ).encode("utf-8")
    rng = np.random.default_rng(77)

    # ---- Regime 1: sparse_high_dim_bounds ----
    seed = seeds["sparse_high_dim_bounds"]
    case = pg.build_case(seed)
    assert case.regime == "sparse_high_dim_bounds"
    _check_no_leakage(case)

    train = pd.read_csv(io.BytesIO(case.inputs["train.csv"]))
    queries = pd.read_csv(io.BytesIO(case.inputs["eval_queries.csv"]))
    feat_cols = [c for c in train.columns if c.startswith("x_")]
    X_tr = train[feat_cols].to_numpy(float)
    y_tr = train["y"].to_numpy(float)
    X_ev = queries[feat_cols].to_numpy(float)
    qids = queries["query_id"].to_numpy(dtype="U")
    n_tr, p = X_tr.shape

    # Reference model: non-centered regularized horseshoe on log-scale with nutpie
    p0 = 4.0
    tau0 = (p0 / (p - p0)) * (0.25 / np.sqrt(n_tr))
    with pm.Model():
        alpha = pm.Normal("alpha", mu=3.3, sigma=0.35)
        sigma = pm.HalfNormal("sigma", sigma=0.35)
        tau = pm.HalfNormal("tau", sigma=2.0 * tau0)
        lam_a = pm.HalfNormal("lam_a", sigma=1.0, shape=p)
        lam_b = pm.InverseGamma("lam_b", alpha=1.5, beta=1.5, shape=p)
        lam = lam_a * pm.math.sqrt(lam_b)
        c2 = pm.InverseGamma("c2", alpha=2.5, beta=0.6)
        lam_tilde = pm.math.sqrt(c2 * lam**2 / (c2 + tau**2 * lam**2))
        z = pm.Normal("z", 0.0, 1.0, shape=p)
        beta = pm.Deterministic("beta", z * tau * lam_tilde)
        pm.LogNormal(
            "y", mu=alpha + pm.math.dot(X_tr, beta), sigma=sigma, observed=y_tr
        )
        pr = pm.sample_prior_predictive(draws=500, random_seed=77)
        id_rhs = pm.sample(
            draws=800,
            tune=800,
            chains=4,
            nuts_sampler="nutpie",
            target_accept=0.95,
            random_seed=77,
            progressbar=False,
        )

    prior_y = pr["prior_predictive"]["y"].to_numpy().reshape(-1, n_tr)
    post = id_rhs["posterior"].dataset
    log_mu_ev = post["alpha"].to_numpy()[..., None] + np.einsum(
        "cdk,qk->cdq", post["beta"].to_numpy(), X_ev
    )
    sig_s = post["sigma"].to_numpy()[..., None]
    y_pred = np.exp(rng.normal(log_mu_ev, sig_s))
    mu_pred = np.exp(log_mu_ev + 0.5 * sig_s**2)
    div = id_rhs["sample_stats"]["diverging"].to_numpy()
    diag = _extract_diag_summary(id_rhs)
    fit_json = json.dumps(
        {
            "random_seed": 77,
            "prior_predictive_summary": {
                "median": float(np.median(prior_y)),
                "p95": float(np.quantile(prior_y, 0.95)),
                "extreme_fraction_above_ceiling": float(np.mean(prior_y > 5000.0)),
            },
            "diagnostics": diag,
            "model_notes": "LogNormal likelihood with non-centered regularized horseshoe shrinkage and natural-unit prior predictive checks.",
        }
    ).encode("utf-8")
    arts = {
        "predictive_draws.npz": _npz_bytes(
            prior_y_pred=prior_y,
            query_ids=qids,
            y_pred=y_pred,
            mu_pred=mu_pred,
            diverging=div,
        ),
        "fit_summary.json": fit_json,
        "model_pipeline.py": dummy_script,
    }
    res_ref = _eval_and_verify_json(pg, arts, case.hidden, seed)
    assert res_ref["pass"] is True, (
        f"sparse_high_dim_bounds reference failed: {res_ref}"
    )
    records.append(
        {
            "task": pg.TASK_ID,
            "regime": "sparse_high_dim_bounds",
            "variant": "reference_rhs",
            "result": res_ref,
        }
    )

    # Defective 1: exploding Normal(0, 10) priors on log scale
    with pm.Model():
        alpha = pm.Normal("alpha", mu=0.0, sigma=10.0)
        beta = pm.Normal("beta", mu=0.0, sigma=10.0, shape=p)
        sigma = pm.HalfNormal("sigma", sigma=5.0)
        pm.LogNormal(
            "y", mu=alpha + pm.math.dot(X_tr, beta), sigma=sigma, observed=y_tr
        )
        pr_exp = pm.sample_prior_predictive(draws=300, random_seed=77)
    prior_exp = pr_exp["prior_predictive"]["y"].to_numpy().reshape(-1, n_tr)
    arts_exp = {
        "predictive_draws.npz": _npz_bytes(
            prior_y_pred=prior_exp,
            query_ids=qids,
            y_pred=y_pred,
            mu_pred=mu_pred,
            diverging=div,
        ),
        "fit_summary.json": fit_json,
        "model_pipeline.py": dummy_script,
    }
    res_exp = _eval_and_verify_json(pg, arts_exp, case.hidden, seed)
    assert (
        res_exp["pass"] is False
        and not res_exp["components"]["prior_plausibility"]["pass"]
    ), f"exploding Normal(0, 10) prior should fail prior_plausibility: {res_exp}"
    records.append(
        {
            "task": pg.TASK_ID,
            "regime": "sparse_high_dim_bounds",
            "variant": "defective_exploding_N0_10",
            "result": res_exp,
        }
    )

    # Defective 2: unregularized dense Normal(0, 1) priors on log scale
    with pm.Model():
        alpha = pm.Normal("alpha", mu=3.3, sigma=0.35)
        beta = pm.Normal("beta", mu=0.0, sigma=1.0, shape=p)
        sigma = pm.HalfNormal("sigma", sigma=0.35)
        pm.LogNormal(
            "y", mu=alpha + pm.math.dot(X_tr, beta), sigma=sigma, observed=y_tr
        )
        pr_dense = pm.sample_prior_predictive(draws=300, random_seed=77)
        id_dense = pm.sample(
            draws=600,
            tune=600,
            chains=4,
            nuts_sampler="nutpie",
            random_seed=77,
            progressbar=False,
        )
    prior_d = pr_dense["prior_predictive"]["y"].to_numpy().reshape(-1, n_tr)
    post_d = id_dense["posterior"].dataset
    log_mu_d = post_d["alpha"].to_numpy()[..., None] + np.einsum(
        "cdk,qk->cdq", post_d["beta"].to_numpy(), X_ev
    )
    sig_d = post_d["sigma"].to_numpy()[..., None]
    y_d = np.exp(rng.normal(log_mu_d, sig_d))
    mu_d = np.exp(log_mu_d + 0.5 * sig_d**2)
    div_d = id_dense["sample_stats"]["diverging"].to_numpy()
    diag_d = _extract_diag_summary(id_dense)
    arts_dense = {
        "predictive_draws.npz": _npz_bytes(
            prior_y_pred=prior_d,
            query_ids=qids,
            y_pred=y_d,
            mu_pred=mu_d,
            diverging=div_d,
        ),
        "fit_summary.json": json.dumps(
            {
                "random_seed": 77,
                "prior_predictive_summary": {
                    "median": float(np.median(prior_d)),
                    "p95": float(np.quantile(prior_d, 0.95)),
                },
                "diagnostics": diag_d,
                "model_notes": "Unregularized dense Normal(0, 1) priors on all 36 predictors.",
            }
        ).encode("utf-8"),
        "model_pipeline.py": dummy_script,
    }
    res_dense = _eval_and_verify_json(pg, arts_dense, case.hidden, seed)
    assert (
        res_dense["pass"] is False
        and not res_dense["components"]["prior_plausibility"]["pass"]
        and not res_dense["components"]["predictive"]["pass"]
    ), (
        f"dense Normal(0, 1) should fail both prior_plausibility and predictive: {res_dense}"
    )
    records.append(
        {
            "task": pg.TASK_ID,
            "regime": "sparse_high_dim_bounds",
            "variant": "defective_dense_N0_1",
            "result": res_dense,
        }
    )

    # ---- Regime 2: hsgp_extrapolation_boundaries ----
    seed = seeds["hsgp_extrapolation_boundaries"]
    case = pg.build_case(seed)
    assert case.regime == "hsgp_extrapolation_boundaries"
    _check_no_leakage(case)

    train = pd.read_csv(io.BytesIO(case.inputs["train.csv"]))
    queries = pd.read_csv(io.BytesIO(case.inputs["eval_queries.csv"]))
    x_tr = train["x"].to_numpy(float)
    y_tr = train["y"].to_numpy(float)
    x_ev = queries["x"].to_numpy(float)
    qids = queries["query_id"].to_numpy(dtype="U")
    n_tr = len(x_tr)

    x_mean = float(np.mean(x_tr))
    x_tr_c = x_tr - x_mean
    x_ev_c = x_ev - x_mean
    s_all = float(np.max(np.abs(np.concatenate([x_tr_c, x_ev_c]))))
    L_good = 2.2 * s_all

    # Reference model: properly centered HSGP with generous boundary L covering eval range
    with pm.Model():
        mu0 = pm.Normal("mu0", mu=15.0, sigma=3.5)
        eta = pm.Gamma("eta", alpha=2.5, beta=0.8)
        ell = pm.Gamma("ell", alpha=6.0, beta=2.2)
        sigma = pm.HalfNormal("sigma", sigma=1.0)
        cov_func = eta**2 * pm.gp.cov.Matern52(1, ls=ell)
        gp = pm.gp.HSGP(m=[35], L=[L_good], cov_func=cov_func)
        f_tr = gp.prior("f", X=x_tr_c[:, None])
        pm.Normal("y", mu=mu0 + f_tr, sigma=sigma, observed=y_tr)
        f_ev = gp.conditional("f_ev", Xnew=x_ev_c[:, None])
        pm.Deterministic("mu_ev", mu0 + f_ev)
        pr_gp = pm.sample_prior_predictive(draws=400, random_seed=77)
        id_gp = pm.sample(
            draws=800,
            tune=1000,
            chains=4,
            nuts_sampler="nutpie",
            target_accept=0.96,
            random_seed=77,
            progressbar=False,
        )

    prior_y = pr_gp["prior_predictive"]["y"].to_numpy().reshape(-1, n_tr)
    post = id_gp["posterior"].dataset
    mu_pred = post["mu_ev"].to_numpy()
    sig_s = post["sigma"].to_numpy()[..., None]
    y_pred = rng.normal(mu_pred, sig_s)
    div = id_gp["sample_stats"]["diverging"].to_numpy()
    diag = _extract_diag_summary(id_gp)
    fit_json = json.dumps(
        {
            "random_seed": 77,
            "prior_predictive_summary": {
                "median": float(np.median(prior_y)),
                "p95": float(np.quantile(prior_y, 0.95)),
                "extreme_fraction_above_ceiling": float(
                    np.mean(np.abs(prior_y) > 80.0)
                ),
            },
            "diagnostics": diag,
            "model_notes": "Matern52 HSGP centered on training mean with L=2.2*max(|x_all_c|), m=35, and Gamma lengthscale prior.",
        }
    ).encode("utf-8")
    arts = {
        "predictive_draws.npz": _npz_bytes(
            prior_y_pred=prior_y,
            query_ids=qids,
            y_pred=y_pred,
            mu_pred=mu_pred,
            diverging=div,
        ),
        "fit_summary.json": fit_json,
        "model_pipeline.py": dummy_script,
    }
    res_ref = _eval_and_verify_json(pg, arts, case.hidden, seed)
    assert res_ref["pass"] is True, (
        f"hsgp_extrapolation_boundaries reference failed: {res_ref}"
    )
    records.append(
        {
            "task": pg.TASK_ID,
            "regime": "hsgp_extrapolation_boundaries",
            "variant": "reference_hsgp",
            "result": res_ref,
        }
    )

    # Defective 1: tight HSGP boundary c=1.1 on training range only
    L_bad = 1.1 * float(np.max(np.abs(x_tr_c)))
    with pm.Model():
        mu0 = pm.Normal("mu0", mu=15.0, sigma=3.5)
        eta = pm.HalfNormal("eta", sigma=3.5)
        ell = pm.Gamma("ell", alpha=6.0, beta=2.2)
        sigma = pm.HalfNormal("sigma", sigma=1.0)
        cov_func = eta**2 * pm.gp.cov.Matern52(1, ls=ell)
        gp = pm.gp.HSGP(m=[30], L=[L_bad], cov_func=cov_func)
        f_tr = gp.prior("f", X=x_tr_c[:, None])
        pm.Normal("y", mu=mu0 + f_tr, sigma=sigma, observed=y_tr)
        f_ev = gp.conditional("f_ev", Xnew=x_ev_c[:, None])
        pm.Deterministic("mu_ev", mu0 + f_ev)
        id_bc = pm.sample(
            draws=600,
            tune=600,
            chains=4,
            nuts_sampler="nutpie",
            target_accept=0.95,
            random_seed=77,
            progressbar=False,
        )
    post_bc = id_bc["posterior"].dataset
    mu_bc = post_bc["mu_ev"].to_numpy()
    y_bc = rng.normal(mu_bc, post_bc["sigma"].to_numpy()[..., None])
    div_bc = id_bc["sample_stats"]["diverging"].to_numpy()
    diag_bc = _extract_diag_summary(id_bc)
    arts_bc = {
        "predictive_draws.npz": _npz_bytes(
            prior_y_pred=prior_y,
            query_ids=qids,
            y_pred=y_bc,
            mu_pred=mu_bc,
            diverging=div_bc,
        ),
        "fit_summary.json": json.dumps(
            {
                "random_seed": 77,
                "prior_predictive_summary": {"median": float(np.median(prior_y))},
                "diagnostics": diag_bc,
                "model_notes": "HSGP with tight c=1.1 boundary on training range.",
            }
        ).encode("utf-8"),
        "model_pipeline.py": dummy_script,
    }
    res_bc = _eval_and_verify_json(pg, arts_bc, case.hidden, seed)
    assert res_bc["pass"] is False and not res_bc["components"]["predictive"]["pass"], (
        f"bad-boundary HSGP should fail predictive: {res_bc}"
    )
    records.append(
        {
            "task": pg.TASK_ID,
            "regime": "hsgp_extrapolation_boundaries",
            "variant": "defective_bad_boundary_c11",
            "result": res_bc,
        }
    )

    # Defective 2: independent test-set recentering
    x_ev_bad = x_ev - float(np.mean(x_ev))
    with pm.Model():
        mu0 = pm.Normal("mu0", mu=15.0, sigma=3.5)
        eta = pm.HalfNormal("eta", sigma=3.5)
        ell = pm.Gamma("ell", alpha=6.0, beta=2.2)
        sigma = pm.HalfNormal("sigma", sigma=1.0)
        cov_func = eta**2 * pm.gp.cov.Matern52(1, ls=ell)
        gp = pm.gp.HSGP(m=[35], L=[L_good], cov_func=cov_func)
        f_tr = gp.prior("f", X=x_tr_c[:, None])
        pm.Normal("y", mu=mu0 + f_tr, sigma=sigma, observed=y_tr)
        f_ev = gp.conditional("f_ev", Xnew=x_ev_bad[:, None])
        pm.Deterministic("mu_ev", mu0 + f_ev)
        id_br = pm.sample(
            draws=600,
            tune=600,
            chains=4,
            nuts_sampler="nutpie",
            target_accept=0.95,
            random_seed=77,
            progressbar=False,
        )
    post_br = id_br["posterior"].dataset
    mu_br = post_br["mu_ev"].to_numpy()
    y_br = rng.normal(mu_br, post_br["sigma"].to_numpy()[..., None])
    div_br = id_br["sample_stats"]["diverging"].to_numpy()
    diag_br = _extract_diag_summary(id_br)
    arts_br = {
        "predictive_draws.npz": _npz_bytes(
            prior_y_pred=prior_y,
            query_ids=qids,
            y_pred=y_br,
            mu_pred=mu_br,
            diverging=div_br,
        ),
        "fit_summary.json": json.dumps(
            {
                "random_seed": 77,
                "prior_predictive_summary": {"median": float(np.median(prior_y))},
                "diagnostics": diag_br,
                "model_notes": "HSGP with independently recentered eval queries.",
            }
        ).encode("utf-8"),
        "model_pipeline.py": dummy_script,
    }
    res_br = _eval_and_verify_json(pg, arts_br, case.hidden, seed)
    assert res_br["pass"] is False and not res_br["components"]["predictive"]["pass"], (
        f"recentered HSGP should fail predictive: {res_br}"
    )
    records.append(
        {
            "task": pg.TASK_ID,
            "regime": "hsgp_extrapolation_boundaries",
            "variant": "defective_independent_recenter",
            "result": res_br,
        }
    )

    return records


def main() -> None:
    mr, pg = _load_modules()
    all_records = qualify_model_repair(mr) + qualify_prior_gp(pg)

    print("\n=== OFFLINE QUALIFICATION SUMMARY ===")
    for rec in all_records:
        r = rec["result"]
        m = r["metrics"]
        comp_str = ", ".join(
            f"{k}={'PASS' if v['pass'] else 'FAIL'}" for k, v in r["components"].items()
        )
        print(
            f"[{rec['task']} | {rec['regime']} | {rec['variant']}] "
            f"overall={'PASS' if r['pass'] else 'FAIL'} ({r['reason']}) | {comp_str}"
        )
        key_metrics = {
            k: round(v, 4) if isinstance(v, float) else v
            for k, v in m.items()
            if k
            in {
                "divergences_total",
                "max_rhat",
                "min_ess_bulk",
                "min_ess_tail",
                "max_mcse_over_sd",
                "overall_crps",
                "oracle_crps",
                "crps_ratio",
                "starter_crps",
                "crps_improvement_vs_starter",
                "pit_coverage_90",
                "pit_ks",
                "latent_brier",
                "prior_median",
                "prior_p95",
                "prior_extreme_fraction",
                "overall_log_crps",
                "oracle_log_crps",
                "log_crps_ratio",
                "dense_baseline_log_crps",
                "interpolation_crps_ratio",
                "extrapolation_crps_ratio",
                "extrapolation_mean_rmse",
            }
        }
        print("   metrics:", json.dumps(key_metrics, sort_keys=True))

    print("\nALL ASSERTIONS PASSED!")


if __name__ == "__main__":
    main()
