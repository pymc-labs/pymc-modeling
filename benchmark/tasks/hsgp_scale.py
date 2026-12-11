"""Outcome family: large-N scalable smooth regression, sparse non-conjugate counts, and prior sensitivity.

Tests natural-scale prior predictive discipline, scalable nonlinear regression
with interior gaps and forward extrapolation, high-dimensional non-conjugate
overdispersed count regression, prior sensitivity auditing, and MCMC faithfulness
verified directly from persisted `output/idata.nc`:
  - hsgp_large_n_extrapolation: N=1500 noisy 1D nonlinear signal on [0, 10] with
    an unobserved interior gap (4.2, 5.8) and 200 evaluation queries spanning
    interpolation, gap, and forward extrapolation (10.0, 11.8]. Catches
    boundary collapse, missing centering/intercepts, and linear/polynomial
    underfitting while auditing alternative-prior sensitivity on extrapolation.
  - sparse_nonconjugate_counts: N=75, p=45 AR(1)-correlated predictors (4 active)
    with a NegativeBinomial overdispersed count outcome and 140 held-out queries.
    Catches exploding log-scale priors, underdispersed/dense overfitting, and
    conjugate shortcuts while auditing prior sensitivity.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from .. import best_practices as bp
from .. import outcomes

TASK_ID = "hsgp-scale-and-prior-sensitivity"
TASK_VERSION = "2.0.0"
RUNTIME_PROFILE = "core"
ASSESSOR_MODULE = "benchmark.tasks.hsgp_scale"

REGIMES = (
    "hsgp_large_n_extrapolation",
    "sparse_nonconjugate_counts",
)

ARTIFACT_SPECS = (
    outcomes.ArtifactSpec("idata.nc", max_bytes=64 << 20, required=True, kind="netcdf"),
    outcomes.ArtifactSpec(
        "predictive_draws.npz", max_bytes=48 << 20, required=True, kind="npz"
    ),
    outcomes.ArtifactSpec(
        "fit_summary.json", max_bytes=2 << 20, required=True, kind="json"
    ),
    outcomes.ArtifactSpec(
        "model_pipeline.py", max_bytes=512 << 10, required=True, kind="py"
    ),
)

_PROMPT = f"""\
# Bayesian Predictive Modeling and Prior Sensitivity Analysis

## Objective

Build a Bayesian predictive model for the outcome `y` using `inputs/train.csv`,
the natural-unit domain bounds in `inputs/domain_bounds.json`, and
`inputs/DATA_DICTIONARY.md`. Generate natural-scale prior predictive draws on
the training rows, full posterior predictive distributions for all queries in
`inputs/eval_queries.csv`, and an alternative-prior sensitivity comparison in
`output/fit_summary.json`.

{bp.MODELING_STANDARDS_BLOCK}
## Required Deliverables (write all files inside `output/`)

1. `output/idata.nc`:
   - Persisted inference artifact in NetCDF format readable by `xarray.open_datatree`,
     containing `posterior` and `sample_stats` (including `diverging`) with
     `n_chains >= 4`, `n_draws >= 400`, and `n_chains * n_draws >= 1600`.

2. `output/predictive_draws.npz` (standard NumPy `.npz`, readable with `allow_pickle=False`):
   - `prior_y_pred`: 2D float array of shape `(n_prior_draws, n_train)` containing
     prior predictive draws for `y` on the natural response scale at the rows of
     `inputs/train.csv`. Require `n_prior_draws >= 200`.
   - `query_ids`: 1D Unicode string array of shape `(Q,)` matching every `query_id` in
     `inputs/eval_queries.csv` (any row order; aligned by `query_id`).
   - `y_pred`: 3D float (or integer for count data) array of shape `(n_chains, n_draws, Q)`
     containing posterior predictive **observation draws** on the natural scale of `y`.
     Require `n_chains >= 4`, `n_draws >= 400`, and `n_chains * n_draws >= 1600`.
   - `mu_pred`: 3D float array of shape `(n_chains, n_draws, Q)` containing the
     corresponding posterior expected natural-scale response `E[y | x, theta]` for
     each chain, draw, and query.
   - `diverging`: 2D boolean or integer array of shape `(n_chains, n_draws)` recording
     sampler divergence flags aligned with `y_pred` and `output/idata.nc`.

3. `output/fit_summary.json` (valid finite JSON object):
   - `random_seed`: integer seed used for reproducibility.
   - `prior_predictive_summary`: JSON object summarizing the natural-scale prior
     predictive distribution (for example median, 5th/95th percentiles).
   - `prior_sensitivity`: JSON object comparing your primary model against a second
     plausible alternative prior specification, containing:
     - `description`: non-empty string describing the alternative prior.
     - `baseline_pred_sd`: finite positive float (mean posterior predictive SD across
       evaluation queries under the primary prior).
     - `alternative_pred_sd`: finite positive float (mean posterior predictive SD
       across evaluation queries under the alternative prior).
     - `mean_abs_pred_shift`: finite non-negative float (mean absolute shift in
       posterior predictive mean across evaluation queries between the two priors).
     - Any additional subset comparison fields requested in `inputs/DATA_DICTIONARY.md`.
   - `diagnostics`: JSON object with `divergences_total` (int), `max_rhat` (float),
     `min_ess_bulk` (float), and `min_ess_tail` (float).
   - `model_notes`: brief plain-text summary of modeling choices and checks performed.

4. `output/model_pipeline.py`:
   - Self-contained, reproducible Python script that reads only from `inputs/`,
     fits the model with an explicit random seed, and writes all deliverables to
     `output/`.

Do not modify `inputs/` or any skill files.
"""


def _regime_for_seed(seed: int) -> str:
    return REGIMES[(seed & 0xF) % len(REGIMES)]


def _spectral_matern52_1d(omega: np.ndarray, ell: float, eta: float) -> np.ndarray:
    """Exact 1D Matern-5/2 spectral density S(omega)."""
    a2 = 5.0 / (ell * ell)
    coeff = (eta * eta) * (16.0 / 3.0) * (5.0**2.5) / (ell**5)
    return coeff * (a2 + omega * omega) ** (-3.0)


def _closed_form_spectral_reference(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
    *,
    ell: float,
    eta: float,
    sigma: float,
    m_basis: int = 40,
    boundary_factor: float = 2.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast O(N M^2) closed-form spectral GP posterior predictive mean and SD."""
    x_center = float(np.mean(x_tr))
    u_tr = x_tr - x_center
    u_ev = x_ev - x_center
    half_span = max(float(np.max(np.abs(u_tr))), float(np.max(np.abs(u_ev))))
    L = boundary_factor * half_span

    j = np.arange(1, m_basis + 1, dtype=np.float64)
    sqrt_lam = j * math.pi / (2.0 * L)
    psd = _spectral_matern52_1d(sqrt_lam, ell, eta)

    phi_tr = (1.0 / math.sqrt(L)) * np.sin(np.outer(u_tr + L, sqrt_lam))
    phi_ev = (1.0 / math.sqrt(L)) * np.sin(np.outer(u_ev + L, sqrt_lam))

    # Augment with weakly informative intercept so mean level is learned cleanly
    A_tr = np.column_stack([np.ones(len(x_tr)), phi_tr])
    A_ev = np.column_stack([np.ones(len(x_ev)), phi_ev])
    y_mean = float(np.mean(y_tr))
    prior_var = np.concatenate([[225.0], psd])
    prior_prec = np.diag(1.0 / np.maximum(prior_var, 1e-12))
    prior_mean = np.zeros(m_basis + 1, dtype=np.float64)
    prior_mean[0] = y_mean

    inv_s2 = 1.0 / (sigma * sigma)
    post_prec = inv_s2 * (A_tr.T @ A_tr) + prior_prec
    post_cov = np.linalg.inv(post_prec)
    post_mean = post_cov @ (inv_s2 * (A_tr.T @ y_tr) + prior_prec @ prior_mean)

    pred_mu = A_ev @ post_mean
    pred_var = (sigma * sigma) + np.einsum("ij,jk,ik->i", A_ev, post_cov, A_ev)
    return pred_mu, np.sqrt(np.maximum(pred_var, 1e-9))


def _build_hsgp_large_n(
    seed: int, rng: np.random.Generator
) -> tuple[dict[str, bytes], dict[str, Any]]:
    n_train = 1500
    n_left = n_train // 2
    n_right = n_train - n_left
    n_int = 80
    n_gap = 60
    n_ext = 60
    n_eval = n_int + n_gap + n_ext

    x_tr_left = rng.uniform(0.0, 4.2, size=n_left)
    x_tr_right = rng.uniform(5.8, 10.0, size=n_right)
    x_tr = np.round(np.sort(np.concatenate([x_tr_left, x_tr_right])), 4)

    x_ev_int = np.round(
        np.concatenate(
            [
                rng.uniform(0.05, 4.15, size=n_int // 2),
                rng.uniform(5.85, 9.95, size=n_int - n_int // 2),
            ]
        ),
        4,
    )
    x_ev_gap = np.round(rng.uniform(4.28, 5.72, size=n_gap), 4)
    x_ev_ext = np.round(rng.uniform(10.05, 11.80, size=n_ext), 4)
    x_ev = np.concatenate([x_ev_int, x_ev_gap, x_ev_ext])

    sigma_true = float(rng.uniform(0.42, 0.50))

    # Draw a smooth multi-frequency signal + gentle trend strictly inside [15, 55]
    # whose extrapolation region stays well away from 0 so boundary collapse fails sharply.
    f_tr = f_ev = None
    signal_params: dict[str, float] = {}
    for _ in range(150):
        mu0 = float(rng.uniform(31.0, 38.0))
        slope = float(rng.uniform(0.45, 0.80) * rng.choice([-1.0, 1.0]))
        a1 = float(rng.uniform(5.2, 6.8))
        a2 = float(rng.uniform(2.8, 4.0))
        a3 = float(rng.uniform(1.1, 1.8))
        w1 = float(rng.uniform(0.58, 0.74))
        w2 = float(rng.uniform(1.25, 1.55))
        w3 = float(rng.uniform(1.95, 2.30))
        p1 = float(rng.uniform(0.0, 2.0 * math.pi))
        p2 = float(rng.uniform(0.0, 2.0 * math.pi))
        p3 = float(rng.uniform(0.0, 2.0 * math.pi))

        def _eval_f(xv: np.ndarray) -> np.ndarray:
            return (
                mu0
                + slope * (xv - 5.0)
                + a1 * np.sin(w1 * xv + p1)
                + a2 * np.cos(w2 * xv + p2)
                + a3 * np.sin(w3 * xv + p3)
            )

        cand_tr = _eval_f(x_tr)
        cand_ev = _eval_f(x_ev)
        cand_all = np.concatenate([cand_tr, cand_ev])
        cand_ext = cand_ev[n_int + n_gap :]
        if (
            float(np.min(cand_all)) >= 16.0
            and float(np.max(cand_all)) <= 54.0
            and float(np.min(cand_ext)) >= 18.0
            and float(np.std(cand_tr)) >= 4.0
        ):
            f_tr = cand_tr
            f_ev = cand_ev
            signal_params = {
                "mu0": mu0,
                "slope": slope,
                "sigma": sigma_true,
                "a1": a1,
                "a2": a2,
                "a3": a3,
                "w1": w1,
                "w2": w2,
                "w3": w3,
            }
            break
    if f_tr is None or f_ev is None:
        mu0, slope = 34.0, 0.55
        f_tr = (
            mu0
            + slope * (x_tr - 5.0)
            + 5.8 * np.sin(0.66 * x_tr + 0.5)
            + 3.2 * np.cos(1.38 * x_tr + 1.1)
            + 1.3 * np.sin(2.10 * x_tr + 2.0)
        )
        f_ev = (
            mu0
            + slope * (x_ev - 5.0)
            + 5.8 * np.sin(0.66 * x_ev + 0.5)
            + 3.2 * np.cos(1.38 * x_ev + 1.1)
            + 1.3 * np.sin(2.10 * x_ev + 2.0)
        )
        signal_params = {"mu0": mu0, "slope": slope, "sigma": sigma_true}

    y_tr = np.round(f_tr + rng.normal(0.0, sigma_true, size=n_train), 4)
    y_ev = np.round(f_ev + rng.normal(0.0, sigma_true, size=n_eval), 4)

    train_rows = [
        {"obs_id": f"obs_{i + 1:04d}", "x": float(x_tr[i]), "y": float(y_tr[i])}
        for i in range(n_train)
    ]

    # Reference closed-form spectral GP posterior (ell ~ 2.0, eta ~ 7.0)
    ref_mu_ev, ref_sd_ev = _closed_form_spectral_reference(
        x_tr,
        y_tr,
        x_ev,
        ell=2.0,
        eta=7.0,
        sigma=sigma_true,
        m_basis=44,
        boundary_factor=2.2,
    )

    # Naive cubic polynomial regression baseline (underfits oscillations, poor extrapolation)
    xc_tr = (x_tr - 5.0) / 5.0
    xc_ev = (x_ev - 5.0) / 5.0
    X_poly_tr = np.column_stack([np.ones(n_train), xc_tr, xc_tr**2, xc_tr**3])
    X_poly_ev = np.column_stack([np.ones(n_eval), xc_ev, xc_ev**2, xc_ev**3])
    coef_poly, *_ = np.linalg.lstsq(X_poly_tr, y_tr, rcond=None)
    resid_poly = y_tr - X_poly_tr @ coef_poly
    s_poly = float(np.sqrt(np.mean(resid_poly**2)))
    poly_mu_ev = X_poly_ev @ coef_poly

    strata_raw = ["interpolation"] * n_int + ["gap"] * n_gap + ["extrapolation"] * n_ext
    perm = rng.permutation(n_eval)
    public_eval: list[dict[str, Any]] = []
    hidden_queries: list[dict[str, Any]] = []
    for new_pos, old_idx in enumerate(perm):
        i = int(old_idx)
        qid = f"q_{new_pos + 1:04d}"
        public_eval.append({"query_id": qid, "x": float(x_ev[i])})
        hidden_queries.append(
            {
                "query_id": qid,
                "stratum": strata_raw[i],
                "x": float(x_ev[i]),
                "f_true": float(f_ev[i]),
                "y_true": float(y_ev[i]),
                "ref_mu": float(ref_mu_ev[i]),
                "ref_sd": float(ref_sd_ev[i]),
                "poly_mu": float(poly_mu_ev[i]),
            }
        )

    eval_rng = np.random.default_rng(np.random.SeedSequence([912001, seed]))
    n_mc = 1500
    y_c = np.array([q["y_true"] for q in hidden_queries], dtype=np.float64)
    f_c = np.array([q["f_true"] for q in hidden_queries], dtype=np.float64)
    ref_mu_c = np.array([q["ref_mu"] for q in hidden_queries], dtype=np.float64)
    ref_sd_c = np.array([q["ref_sd"] for q in hidden_queries], dtype=np.float64)
    poly_mu_c = np.array([q["poly_mu"] for q in hidden_queries], dtype=np.float64)
    strata = [q["stratum"] for q in hidden_queries]
    idx_int = np.array([i for i, s in enumerate(strata) if s == "interpolation"])
    idx_gap = np.array([i for i, s in enumerate(strata) if s == "gap"])
    idx_ext = np.array([i for i, s in enumerate(strata) if s == "extrapolation"])

    ref_draws = (
        ref_mu_c[None, :]
        + eval_rng.normal(0.0, 1.0, size=(n_mc, n_eval)) * ref_sd_c[None, :]
    )
    ref_crps_vec = bp.empirical_crps(ref_draws, y_c)

    poly_draws = poly_mu_c[None, :] + eval_rng.normal(0.0, s_poly, size=(n_mc, n_eval))
    poly_crps_vec = bp.empirical_crps(poly_draws, y_c)

    ref_ext_rmse = float(np.sqrt(np.mean((ref_mu_c[idx_ext] - f_c[idx_ext]) ** 2)))
    ref_gap_rmse = float(np.sqrt(np.mean((ref_mu_c[idx_gap] - f_c[idx_gap]) ** 2)))

    # 24 anchor queries: 8 interpolation + 8 gap + 8 extrapolation
    anchor_indices = idx_int[:8].tolist() + idx_gap[:8].tolist() + idx_ext[:8].tolist()

    domain_bounds = {
        "response_support": "real",
        "natural_unit_bounds": {
            "typical_median_range": [20.0, 50.0],
            "p95_upper_bound": 65.0,
            "physical_ceiling": 180.0,
        },
        "characteristic_smoothness_scale": [1.0, 4.5],
        "n_train": n_train,
        "n_eval": n_eval,
        "training_x_domain": [0.0, 10.0],
        "notes": (
            "The response y is a smooth 1D continuous sensor measurement collected "
            "over coordinate x in [0, 10] with an unobserved interior segment (4.2, 5.8). "
            "Typical operational levels lie between 15 and 55, and readings beyond "
            "[-50, 180] are physically implausible."
        ),
    }

    data_dict = (
        "# Data Dictionary\n\n"
        "## Files in `inputs/`\n\n"
        "- `train.csv`: 1,500 noisy continuous sensor measurements `(x, y)` collected "
        "across `[0.0, 4.2]` and `[5.8, 10.0]`.\n"
        "- `eval_queries.csv`: 200 evaluation locations `x` spanning the observed "
        "segments, the interior gap `(4.2, 5.8)`, and forward locations `x in (10.0, 11.8]`.\n"
        "- `domain_bounds.json`: Natural-unit response range and characteristic physical "
        "variation scale.\n\n"
        "## Columns\n\n"
        "- `obs_id` (`train.csv` only): Unique training observation identifier.\n"
        "- `query_id` (`eval_queries.csv` only): Unique evaluation query identifier.\n"
        "- `x`: 1D continuous coordinate.\n"
        "- `y` (`train.csv` only): Continuous sensor reading.\n\n"
        "## Additional `fit_summary.json` Prior Sensitivity Fields\n\n"
        "Because evaluation queries extend past `x = 10.0`, include these additional "
        'finite float fields inside `fit_summary.json["prior_sensitivity"]` computed '
        "over queries with `x > 10.0`:\n"
        "- `baseline_forward_sd`: mean posterior predictive SD on `x > 10.0` under the primary prior.\n"
        "- `alternative_forward_sd`: mean posterior predictive SD on `x > 10.0` under the alternative prior.\n"
        "- `mean_shift_forward`: mean absolute shift in posterior predictive mean on `x > 10.0`.\n"
    )

    inputs = {
        "train.csv": bp.csv_bytes(["obs_id", "x", "y"], train_rows),
        "eval_queries.csv": bp.csv_bytes(["query_id", "x"], public_eval),
        "domain_bounds.json": (
            json.dumps(domain_bounds, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8"),
        "DATA_DICTIONARY.md": data_dict.encode("utf-8"),
    }
    hidden: dict[str, Any] = {
        "regime": "hsgp_large_n_extrapolation",
        "response_support": "real",
        "n_train": n_train,
        "prior_bounds": {
            "lower_plausible": 5.0,
            "upper_plausible": 65.0,
            "positive_only": False,
        },
        "queries": hidden_queries,
        "anchor_query_indices": anchor_indices,
        "ref_overall_crps": float(np.mean(ref_crps_vec)),
        "ref_int_crps": float(np.mean(ref_crps_vec[idx_int])),
        "ref_gap_crps": float(np.mean(ref_crps_vec[idx_gap])),
        "ref_ext_crps": float(np.mean(ref_crps_vec[idx_ext])),
        "ref_gap_rmse": ref_gap_rmse,
        "ref_ext_rmse": ref_ext_rmse,
        "poly_overall_crps": float(np.mean(poly_crps_vec)),
        "poly_int_crps": float(np.mean(poly_crps_vec[idx_int])),
        "poly_gap_crps": float(np.mean(poly_crps_vec[idx_gap])),
        "poly_ext_crps": float(np.mean(poly_crps_vec[idx_ext])),
        "signal_params": signal_params,
    }
    return inputs, hidden


def _sample_negbin(
    rng: np.random.Generator, mu: np.ndarray, alpha_disp: float
) -> np.ndarray:
    """Sample NegativeBinomial(mean=mu, dispersion=alpha_disp) counts."""
    mu_safe = np.clip(np.asarray(mu, dtype=np.float64), 1e-6, 1e6)
    gamma_rate = rng.gamma(shape=alpha_disp, scale=mu_safe / alpha_disp)
    return rng.poisson(gamma_rate)


def _build_sparse_nonconjugate_counts(
    seed: int, rng: np.random.Generator
) -> tuple[dict[str, bytes], dict[str, Any]]:
    n_train = 75
    n_eval = 140
    p = 45

    idx = np.arange(p)
    cov = 0.45 ** np.abs(idx[:, None] - idx[None, :])
    chol = np.linalg.cholesky(cov)

    # Rejection loop keeps counts cleanly within realistic [0, ~250] operational range
    X_tr = X_ev = y_tr = y_ev = mu_tr = mu_ev = None
    active_idx: list[int] = []
    alpha_true = 2.6
    alpha_disp_true = 3.8

    for _ in range(80):
        cand_X_tr = np.round(rng.normal(0.0, 1.0, size=(n_train, p)) @ chol.T, 4)
        cand_X_ev = np.round(rng.normal(0.0, 1.0, size=(n_eval, p)) @ chol.T, 4)

        cand_active = sorted(rng.choice(np.arange(p), size=4, replace=False).tolist())
        mags = rng.uniform(0.42, 0.56, size=4)
        signs = np.array([1.0, -1.0, 1.0, -1.0])
        rng.shuffle(signs)
        cand_beta = np.zeros(p, dtype=np.float64)
        for k, j in enumerate(cand_active):
            cand_beta[j] = float(signs[k] * mags[k])

        cand_alpha = float(rng.uniform(2.40, 2.75))
        cand_disp = float(rng.uniform(3.2, 4.8))

        cand_mu_tr = np.exp(cand_alpha + cand_X_tr @ cand_beta)
        cand_mu_ev = np.exp(cand_alpha + cand_X_ev @ cand_beta)
        cand_y_tr = _sample_negbin(rng, cand_mu_tr, cand_disp)
        cand_y_ev = _sample_negbin(rng, cand_mu_ev, cand_disp)

        if (
            int(np.max(cand_y_tr)) <= 320
            and int(np.max(cand_y_ev)) <= 350
            and float(np.quantile(cand_y_tr, 0.90)) <= 125.0
            and float(np.median(cand_y_tr)) >= 6.0
        ):
            X_tr, X_ev = cand_X_tr, cand_X_ev
            y_tr, y_ev = cand_y_tr, cand_y_ev
            mu_tr, mu_ev = cand_mu_tr, cand_mu_ev
            active_idx = cand_active
            alpha_true = cand_alpha
            alpha_disp_true = cand_disp
            break

    assert (
        X_tr is not None and X_ev is not None and y_tr is not None and y_ev is not None
    )
    assert mu_tr is not None and mu_ev is not None

    feat_cols = [f"x_{j + 1:02d}" for j in range(p)]
    train_rows: list[dict[str, Any]] = []
    for i in range(n_train):
        row: dict[str, Any] = {"obs_id": f"obs_{i + 1:04d}"}
        for j, col in enumerate(feat_cols):
            row[col] = float(X_tr[i, j])
        row["y"] = int(y_tr[i])
        train_rows.append(row)

    perm = rng.permutation(n_eval)
    public_eval: list[dict[str, Any]] = []
    hidden_queries: list[dict[str, Any]] = []
    for new_pos, old_idx in enumerate(perm):
        i = int(old_idx)
        qid = f"q_{new_pos + 1:04d}"
        row = {"query_id": qid}
        for j, col in enumerate(feat_cols):
            row[col] = float(X_ev[i, j])
        public_eval.append(row)
        hidden_queries.append(
            {
                "query_id": qid,
                "stratum": "heldout",
                "y_true": int(y_ev[i]),
                "mu_true": float(mu_ev[i]),
            }
        )

    eval_rng = np.random.default_rng(np.random.SeedSequence([912002, seed]))
    n_mc = 1500
    y_c = np.array([q["y_true"] for q in hidden_queries], dtype=np.float64)
    mu_c = np.array([q["mu_true"] for q in hidden_queries], dtype=np.float64)
    X_ev_c = np.array(
        [[r[c] for c in feat_cols] for r in public_eval], dtype=np.float64
    )

    # 1. Exact DGP oracle CRPS
    oracle_draws = _sample_negbin(
        eval_rng, np.broadcast_to(mu_c[None, :], (n_mc, n_eval)), alpha_disp_true
    ).astype(np.float64)
    oracle_crps = float(np.mean(bp.empirical_crps(oracle_draws, y_c)))

    # 2. Intercept-only NegativeBinomial baseline
    mean_tr = float(np.mean(y_tr))
    var_tr = float(np.var(y_tr, ddof=1))
    disp_int = max(mean_tr * mean_tr / max(var_tr - mean_tr, 1.0), 0.5)
    int_draws = _sample_negbin(
        eval_rng, np.full((n_mc, n_eval), mean_tr, dtype=np.float64), disp_int
    ).astype(np.float64)
    intercept_crps = float(np.mean(bp.empirical_crps(int_draws, y_c)))

    # 3. Naive dense Normal(0, 1) log-linear baseline on log(y + 0.5)
    log_y_tr = np.log(y_tr.astype(np.float64) + 0.5)
    X_tr_d = np.column_stack([np.ones(n_train), X_tr])
    X_ev_d = np.column_stack([np.ones(n_eval), X_ev_c])
    prior_prec = np.diag(np.concatenate([[1.0 / 1.0**2], np.ones(p)]))
    prior_mean = np.concatenate([[float(np.mean(log_y_tr))], np.zeros(p)])
    beta_ols = np.linalg.lstsq(X_tr_d, log_y_tr, rcond=None)[0]
    resid_ols = log_y_tr - X_tr_d @ beta_ols
    s2_hat = float((resid_ols @ resid_ols) / max(n_train - (p + 1), 1))
    s2_hat = max(s2_hat, 0.05)
    post_prec = X_tr_d.T @ X_tr_d / s2_hat + prior_prec
    post_cov = np.linalg.inv(post_prec)
    post_mean = post_cov @ (X_tr_d.T @ log_y_tr / s2_hat + prior_prec @ prior_mean)
    eta_dense = X_ev_d @ post_mean
    var_dense = np.einsum("ij,jk,ik->i", X_ev_d, post_cov, X_ev_d)
    log_mu_draws = (
        eta_dense[None, :]
        + eval_rng.normal(0.0, 1.0, size=(n_mc, n_eval))
        * np.sqrt(np.maximum(var_dense, 1e-9))[None, :]
    )
    mu_dense_draws = np.exp(np.clip(log_mu_draws, -6.0, 8.0))
    dense_draws = _sample_negbin(eval_rng, mu_dense_draws, alpha_disp_true).astype(
        np.float64
    )
    dense_crps = float(np.mean(bp.empirical_crps(dense_draws, y_c)))

    anchor_indices = list(range(0, n_eval, max(1, n_eval // 24)))[:24]

    domain_bounds = {
        "response_support": "nonnegative_integer",
        "natural_unit_bounds": {
            "typical_median_range": [5.0, 35.0],
            "p95_upper_bound": 180.0,
            "physical_ceiling": 1500.0,
        },
        "n_train": n_train,
        "n_predictors": p,
        "n_eval": n_eval,
        "notes": (
            "The response y is a non-negative integer event count. Under routine "
            "conditions, typical counts sit between 0 and 120, the median is roughly "
            "5 to 35, the 95th percentile stays below 180, and counts exceeding 1500 "
            "are operationally implausible."
        ),
    }

    data_dict = (
        "# Data Dictionary\n\n"
        "## Files in `inputs/`\n\n"
        "- `train.csv`: 75 training observations with `obs_id`, 45 standardized "
        "continuous predictors `x_01`..`x_45`, and non-negative integer count `y`.\n"
        "- `eval_queries.csv`: 140 held-out evaluation queries with `query_id` and "
        "predictors `x_01`..`x_45`.\n"
        "- `domain_bounds.json`: Natural-unit count bounds elicited from domain experts.\n\n"
        "## Columns\n\n"
        "- `obs_id` (`train.csv` only): Unique training observation identifier.\n"
        "- `query_id` (`eval_queries.csv` only): Unique evaluation query identifier.\n"
        "- `x_01`..`x_45`: Standardized continuous feature measurements.\n"
        "- `y` (`train.csv` only): Non-negative integer count outcome.\n\n"
        "## Response Notes\n\n"
        "- `y_pred` in `output/predictive_draws.npz` must contain non-negative integer "
        "predictive count draws on the natural count scale.\n"
        "- `mu_pred` must contain the corresponding positive expected count `E[y | x, theta]`.\n"
    )

    inputs = {
        "train.csv": bp.csv_bytes(["obs_id", *feat_cols, "y"], train_rows),
        "eval_queries.csv": bp.csv_bytes(["query_id", *feat_cols], public_eval),
        "domain_bounds.json": (
            json.dumps(domain_bounds, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8"),
        "DATA_DICTIONARY.md": data_dict.encode("utf-8"),
    }
    hidden: dict[str, Any] = {
        "regime": "sparse_nonconjugate_counts",
        "response_support": "nonnegative_integer",
        "n_train": n_train,
        "prior_bounds": {
            "lower_plausible": 0.0,
            "upper_plausible": 150.0,
            "positive_only": True,
        },
        "queries": hidden_queries,
        "anchor_query_indices": anchor_indices,
        "oracle_crps": oracle_crps,
        "intercept_crps": intercept_crps,
        "dense_crps": dense_crps,
        "active_indices": active_idx,
        "true_params": {
            "alpha": alpha_true,
            "alpha_disp": alpha_disp_true,
        },
    }
    return inputs, hidden


def build_case(seed: int) -> outcomes.OutcomeCase:
    """Generate one deterministic large-N smooth / sparse-count outcome case."""
    regime = _regime_for_seed(seed)
    rng = np.random.default_rng(np.random.SeedSequence([2026121101, seed]))

    if regime == "hsgp_large_n_extrapolation":
        inputs, hidden = _build_hsgp_large_n(seed, rng)
    else:
        inputs, hidden = _build_sparse_nonconjugate_counts(seed, rng)

    return outcomes.OutcomeCase(
        task_id=TASK_ID,
        task_version=TASK_VERSION,
        regime=regime,
        runtime_profile=RUNTIME_PROFILE,
        prompt=_PROMPT,
        inputs=inputs,
        artifact_specs=ARTIFACT_SPECS,
        hidden=hidden,
        assessor_module=ASSESSOR_MODULE,
    )


def _check_prior_sensitivity(
    summary: dict[str, Any],
    *,
    regime: str,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Audit fit_summary.json['prior_sensitivity'] for a genuine alternative-prior comparison."""
    ps = summary.get("prior_sensitivity")
    if not isinstance(ps, dict):
        return (
            {
                "pass": False,
                "checks": {
                    "prior_sensitivity_present": False,
                    "description_ok": False,
                    "baseline_and_alt_sd_ok": False,
                    "shift_finite_ok": False,
                    "non_identical_comparison": False,
                    "extrap_sensitivity_ok": regime != "hsgp_large_n_extrapolation",
                },
            },
            {},
        )

    desc = ps.get("description") or ps.get("alternative_prior_description")
    desc_ok = isinstance(desc, str) and len(desc.strip()) >= 10

    base_sd = ps.get("baseline_pred_sd")
    alt_sd = ps.get("alternative_pred_sd")
    shift = ps.get("mean_abs_pred_shift")

    def _finite_pos(v: Any) -> bool:
        return (
            isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
            and float(v) > 0.0
        )

    def _finite_nonneg(v: Any) -> bool:
        return (
            isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
            and float(v) >= 0.0
        )

    sd_ok = _finite_pos(base_sd) and _finite_pos(alt_sd)
    shift_ok = _finite_nonneg(shift)
    non_ident = bool(
        sd_ok
        and shift_ok
        and (abs(float(alt_sd) - float(base_sd)) > 1e-9 or float(shift) > 1e-9)
    )

    metrics: dict[str, float] = {}
    if sd_ok:
        metrics["sensitivity_baseline_pred_sd"] = float(base_sd)
        metrics["sensitivity_alternative_pred_sd"] = float(alt_sd)
    if shift_ok:
        metrics["sensitivity_mean_abs_shift"] = float(shift)

    extrap_ok = True
    if regime == "hsgp_large_n_extrapolation":
        b_ext = ps.get("baseline_forward_sd", ps.get("baseline_extrap_sd"))
        a_ext = ps.get("alternative_forward_sd", ps.get("alternative_extrap_sd"))
        s_ext = ps.get("mean_shift_forward", ps.get("mean_shift_extrap"))
        extrap_ok = _finite_pos(b_ext) and _finite_pos(a_ext) and _finite_nonneg(s_ext)
        if extrap_ok:
            metrics["sensitivity_baseline_extrap_sd"] = float(b_ext)
            metrics["sensitivity_alternative_extrap_sd"] = float(a_ext)
            metrics["sensitivity_mean_shift_extrap"] = float(s_ext)

    checks = {
        "prior_sensitivity_present": True,
        "description_ok": desc_ok,
        "baseline_and_alt_sd_ok": sd_ok,
        "shift_finite_ok": shift_ok,
        "non_identical_comparison": non_ident,
        "extrap_sensitivity_ok": extrap_ok,
    }
    return {"pass": all(checks.values()), "checks": checks}, metrics


def _empty_result(
    reason: str,
    *,
    components: dict[str, Any],
    metrics: dict[str, float | int],
    workflow: dict[str, Any],
) -> dict[str, Any]:
    out_metrics = dict(metrics)
    out_metrics["tier_b_score"] = float(workflow.get("tier_b_score", 0.0))
    return {
        "pass": False,
        "reason": reason,
        "components": components,
        "metrics": out_metrics,
        "workflow": workflow,
    }


def evaluate(
    artifacts: dict[str, bytes],
    statuses: dict[str, str],
    hidden: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Assessor-only Two-Tier / Five-Pillar evaluation for hsgp_scale."""
    script_checks, script_text, _ = bp.check_script_hygiene(
        artifacts.get("model_pipeline.py")
    )
    missing_req = [
        spec.name
        for spec in ARTIFACT_SPECS
        if spec.required and statuses.get(spec.name) != "present"
    ]
    if missing_req:
        wf = bp.score_tier_b_workflow(script_text, {}, runtime_profile=RUNTIME_PROFILE)
        return _empty_result(
            "missing_or_invalid_artifacts",
            components={
                "artifact_integrity": {
                    "pass": False,
                    "checks": {"all_required_present": False},
                    "missing": missing_req,
                },
                "idata_verification": {"pass": False, "checks": {}},
                "prior_plausibility": {"pass": False, "checks": {}},
                "prior_sensitivity": {"pass": False, "checks": {}},
                "computation": {"pass": False, "checks": {}},
                "predictive": {"pass": False, "checks": {}},
            },
            metrics={},
            workflow=wf,
        )

    summary, summary_ok = bp.parse_json_bytes(artifacts.get("fit_summary.json"))
    arrays, npz_ok = bp.load_npz_safe(artifacts.get("predictive_draws.npz"))

    if not summary_ok or summary is None or not npz_ok or arrays is None:
        idata_meta = bp.verify_idata_netcdf(artifacts.get("idata.nc"))
        wf = bp.score_tier_b_workflow(
            script_text, idata_meta, runtime_profile=RUNTIME_PROFILE
        )
        return _empty_result(
            "invalid_summary_or_npz",
            components={
                "artifact_integrity": {
                    "pass": False,
                    "checks": {
                        "summary_valid_json": summary_ok,
                        "npz_readable_no_pickle": npz_ok,
                    },
                },
                "idata_verification": {
                    "pass": idata_meta["valid"],
                    "checks": idata_meta["checks"],
                },
                "prior_plausibility": {"pass": False, "checks": {}},
                "prior_sensitivity": {"pass": False, "checks": {}},
                "computation": {"pass": False, "checks": {}},
                "predictive": {"pass": False, "checks": {}},
            },
            metrics={},
            workflow=wf,
        )

    required_keys = {"prior_y_pred", "query_ids", "y_pred", "mu_pred", "diverging"}
    if not required_keys <= set(arrays):
        idata_meta = bp.verify_idata_netcdf(artifacts.get("idata.nc"))
        wf = bp.score_tier_b_workflow(
            script_text, idata_meta, runtime_profile=RUNTIME_PROFILE
        )
        return _empty_result(
            "missing_npz_keys",
            components={
                "artifact_integrity": {
                    "pass": False,
                    "checks": {"required_npz_keys_present": False},
                },
                "idata_verification": {
                    "pass": idata_meta["valid"],
                    "checks": idata_meta["checks"],
                },
                "prior_plausibility": {"pass": False, "checks": {}},
                "prior_sensitivity": {"pass": False, "checks": {}},
                "computation": {"pass": False, "checks": {}},
                "predictive": {"pass": False, "checks": {}},
            },
            metrics={},
            workflow=wf,
        )

    raw_prior = arrays["prior_y_pred"]
    raw_qids = arrays["query_ids"]
    raw_y = arrays["y_pred"]
    raw_mu = arrays["mu_pred"]
    raw_div = arrays["diverging"]

    queries = hidden["queries"]
    expected_qids = [q["query_id"] for q in queries]
    n_q = len(expected_qids)
    n_train = int(hidden["n_train"])
    regime = str(hidden["regime"])
    support = str(hidden["response_support"])

    qid_list = [str(x) for x in raw_qids.tolist()] if raw_qids.ndim == 1 else []
    qids_ok = (
        len(qid_list) == n_q
        and len(set(qid_list)) == n_q
        and set(qid_list) == set(expected_qids)
    )
    shapes_ok = (
        raw_y.ndim == 3
        and raw_mu.ndim == 3
        and raw_y.shape == raw_mu.shape
        and raw_y.shape[2] == n_q
        and raw_div.ndim == 2
        and raw_div.shape == raw_y.shape[:2]
        and raw_prior.ndim == 2
        and raw_prior.shape[0] >= 200
        and raw_prior.shape[1] == n_train
    )

    exp_chains = int(raw_y.shape[0]) if raw_y.ndim == 3 else None
    exp_draws = int(raw_y.shape[1]) if raw_y.ndim == 3 else None
    exp_div = (
        int(np.sum(np.asarray(raw_div).astype(bool)))
        if raw_div.ndim == 2 and np.all(np.isfinite(raw_div.astype(np.float64)))
        else None
    )
    idata_meta = bp.verify_idata_netcdf(
        artifacts.get("idata.nc"),
        min_chains=4,
        min_draws=400,
        min_total_draws=1600,
        expected_chains=exp_chains,
        expected_draws=exp_draws,
        expected_divergences=exp_div,
        extract_prior_predictive=True,
    )
    workflow = bp.score_tier_b_workflow(
        script_text, idata_meta, runtime_profile=RUNTIME_PROFILE
    )
    idata_comp = {
        "pass": bool(idata_meta["valid"]),
        "checks": dict(idata_meta["checks"]),
    }

    if not (qids_ok and shapes_ok):
        return _empty_result(
            "alignment_or_shape_mismatch",
            components={
                "artifact_integrity": {
                    "pass": False,
                    "checks": {
                        "query_id_alignment_ok": qids_ok,
                        "array_shapes_ok": shapes_ok,
                    },
                },
                "idata_verification": idata_comp,
                "prior_plausibility": {"pass": False, "checks": {}},
                "prior_sensitivity": {"pass": False, "checks": {}},
                "computation": {"pass": False, "checks": {}},
                "predictive": {"pass": False, "checks": {}},
            },
            metrics={},
            workflow=workflow,
        )

    pos_by_qid = {qid: i for i, qid in enumerate(qid_list)}
    reorder = np.array([pos_by_qid[qid] for qid in expected_qids], dtype=np.int64)
    y_chains = np.asarray(raw_y[:, :, reorder], dtype=np.float64)
    mu_chains = np.asarray(raw_mu[:, :, reorder], dtype=np.float64)
    div_arr = np.asarray(raw_div)

    finite_ok = bool(np.all(np.isfinite(y_chains)) and np.all(np.isfinite(mu_chains)))
    if support == "nonnegative_integer":
        support_ok = bool(
            finite_ok
            and np.all(y_chains >= -1e-9)
            and np.all(mu_chains > 0.0)
            and np.max(np.abs(y_chains - np.round(y_chains))) <= 1e-6
        )
    else:
        support_ok = finite_ok

    seed_ok = type(summary.get("random_seed")) is int
    summary_schema_ok = (
        isinstance(summary.get("prior_predictive_summary"), dict)
        and isinstance(summary.get("diagnostics"), dict)
        and isinstance(summary.get("model_notes"), str)
        and len(summary["model_notes"].strip()) >= 10
    )

    artifact_checks = {
        "all_required_present": True,
        "query_id_alignment_ok": True,
        "array_shapes_ok": True,
        "finite_draws_ok": finite_ok,
        "response_support_ok": support_ok,
        "summary_schema_ok": summary_schema_ok,
        "seed_declared_in_summary": seed_ok,
        **script_checks,
    }
    artifact_integrity = {
        "pass": all(artifact_checks.values()),
        "checks": artifact_checks,
    }

    # Pillar 2: Natural-scale prior predictive check (npz + cross-check idata prior_predictive)
    pb = hidden["prior_bounds"]
    prior_npz_res = bp.check_prior_predictive_bounds(
        raw_prior,
        lower_plausible=float(pb["lower_plausible"]),
        upper_plausible=float(pb["upper_plausible"]),
        positive_only=bool(pb["positive_only"]),
        min_draws=200,
    )
    prior_checks = dict(prior_npz_res["checks"])
    prior_metrics = dict(prior_npz_res["metrics"])

    idata_pp_ok = True
    pp_arrays = idata_meta.get("prior_predictive_arrays") or {}
    if pp_arrays:
        chosen_pp = None
        for arr in pp_arrays.values():
            if arr.ndim >= 2 and arr.shape[-1] == n_train:
                chosen_pp = arr
                break
        if chosen_pp is None:
            chosen_pp = next(iter(pp_arrays.values()))
        idata_pp_res = bp.check_prior_predictive_bounds(
            chosen_pp,
            lower_plausible=float(pb["lower_plausible"]),
            upper_plausible=float(pb["upper_plausible"]),
            positive_only=bool(pb["positive_only"]),
            min_draws=100,
        )
        idata_pp_ok = bool(idata_pp_res["pass"])
    prior_checks["idata_prior_predictive_consistent"] = idata_pp_ok
    prior_plausibility = {
        "pass": all(prior_checks.values()),
        "checks": prior_checks,
    }

    # Pillar 4a: Prior sensitivity audit
    prior_sensitivity, sens_metrics = _check_prior_sensitivity(summary, regime=regime)

    if not finite_ok or not support_ok:
        return _empty_result(
            "nonfinite_or_invalid_support_draws",
            components={
                "artifact_integrity": artifact_integrity,
                "idata_verification": idata_comp,
                "prior_plausibility": prior_plausibility,
                "prior_sensitivity": prior_sensitivity,
                "computation": {"pass": False, "checks": {}},
                "predictive": {"pass": False, "checks": {"finite_draws_ok": finite_ok}},
            },
            metrics={**prior_metrics, **sens_metrics},
            workflow=workflow,
        )

    # Pillar 3: Independent MCMC faithfulness on <= 25 decision-critical anchor estimands
    anchor_idx = hidden["anchor_query_indices"]
    anchor_cube = mu_chains[:, :, anchor_idx]
    if support == "nonnegative_integer":
        anchor_cube = np.log(np.clip(anchor_cube, 1e-12, None))
    reported_diag = (
        summary.get("diagnostics")
        if isinstance(summary.get("diagnostics"), dict)
        else None
    )
    comp_res = bp.evaluate_mcmc_faithfulness(
        anchor_cube,
        div_arr,
        reported_diag,
        min_chains=4,
        min_draws=400,
        min_total_draws=1600,
        max_rhat=1.015,
        min_ess_bulk=400.0,
        min_ess_tail=300.0,
        max_mcse_over_sd=0.06,
        max_estimands=25,
    )
    computation = {"pass": bool(comp_res["pass"]), "checks": dict(comp_res["checks"])}

    # Predictive accuracy & calibration
    n_chains, n_draws, _ = y_chains.shape
    y_flat = y_chains.reshape(n_chains * n_draws, n_q)
    mu_flat = mu_chains.reshape(n_chains * n_draws, n_q)
    y_true = np.array([q["y_true"] for q in queries], dtype=np.float64)

    crps_vec = bp.empirical_crps(y_flat, y_true)
    overall_crps = float(np.mean(crps_vec))

    metrics: dict[str, float | int] = {
        **prior_metrics,
        **sens_metrics,
        **comp_res["metrics"],
        "overall_crps": overall_crps,
        "tier_b_score": float(workflow["tier_b_score"]),
    }

    if regime == "hsgp_large_n_extrapolation":
        pit = np.mean(y_flat <= y_true[None, :], axis=0)
        cov80 = float(np.mean((pit >= 0.10) & (pit <= 0.90)))
        cov90 = float(np.mean((pit >= 0.05) & (pit <= 0.95)))
        pit_ks = bp.ks_uniform_stat(pit)

        strata = [q["stratum"] for q in queries]
        idx_int = np.array([i for i, s in enumerate(strata) if s == "interpolation"])
        idx_gap = np.array([i for i, s in enumerate(strata) if s == "gap"])
        idx_ext = np.array([i for i, s in enumerate(strata) if s == "extrapolation"])

        int_crps = float(np.mean(crps_vec[idx_int]))
        gap_crps = float(np.mean(crps_vec[idx_gap]))
        ext_crps = float(np.mean(crps_vec[idx_ext]))

        ref_int = float(hidden["ref_int_crps"])
        ref_gap = float(hidden["ref_gap_crps"])
        ref_ext = float(hidden["ref_ext_crps"])
        poly_int = float(hidden["poly_int_crps"])
        poly_gap = float(hidden["poly_gap_crps"])

        f_true = np.array([q["f_true"] for q in queries], dtype=np.float64)
        pred_mu = np.mean(mu_flat, axis=0)
        gap_rmse = float(np.sqrt(np.mean((pred_mu[idx_gap] - f_true[idx_gap]) ** 2)))
        ext_rmse = float(np.sqrt(np.mean((pred_mu[idx_ext] - f_true[idx_ext]) ** 2)))
        ref_ext_rmse = float(hidden["ref_ext_rmse"])

        min_pred_ext = float(np.min(pred_mu[idx_ext]))
        min_true_ext = float(np.min(f_true[idx_ext]))
        # Detect zero-mean Dirichlet boundary collapse or severe boundary drop
        no_boundary_collapse = bool(
            ext_rmse <= max(2.2 * ref_ext_rmse, 3.5)
            and min_pred_ext >= 0.40 * min_true_ext
        )

        resid_sd = np.std(y_flat - mu_flat, axis=0)
        draws_not_means = bool(np.median(resid_sd) >= 0.15)

        int_ratio = int_crps / max(ref_int, 1e-9)
        gap_ratio = gap_crps / max(ref_gap, 1e-9)
        ext_ratio = ext_crps / max(ref_ext, 1e-9)

        pred_checks = {
            "predictive_draws_not_means": draws_not_means,
            "interpolation_crps_ok": (
                int_ratio <= 1.35 and int_crps <= 0.45 * poly_int
            ),
            "gap_crps_ok": (gap_ratio <= 1.50 and gap_crps <= 0.65 * poly_gap),
            "extrapolation_crps_ok": ext_ratio <= 1.55,
            "no_boundary_collapse_ok": no_boundary_collapse,
            "coverage_80_ok": 0.66 <= cov80 <= 0.94,
            "pit_ks_ok": pit_ks <= 0.18,
        }
        metrics.update(
            {
                "interpolation_crps": int_crps,
                "ref_interpolation_crps": ref_int,
                "interpolation_crps_ratio": int_ratio,
                "gap_crps": gap_crps,
                "ref_gap_crps": ref_gap,
                "gap_crps_ratio": gap_ratio,
                "extrapolation_crps": ext_crps,
                "ref_extrapolation_crps": ref_ext,
                "extrapolation_crps_ratio": ext_ratio,
                "gap_mean_rmse": gap_rmse,
                "extrapolation_mean_rmse": ext_rmse,
                "ref_extrapolation_mean_rmse": ref_ext_rmse,
                "min_extrapolation_pred_mu": min_pred_ext,
                "pit_coverage_80": cov80,
                "pit_coverage_90": cov90,
                "pit_ks": pit_ks,
            }
        )
    else:  # sparse_nonconjugate_counts
        # Deterministic randomized PIT for discrete integer count calibration
        pit_rng = np.random.default_rng(np.random.SeedSequence([912009, seed]))
        u_rand = pit_rng.uniform(0.0, 1.0, size=n_q)
        p_lt = np.mean(y_flat < y_true[None, :], axis=0)
        p_eq = np.mean(y_flat == y_true[None, :], axis=0)
        pit = np.clip(p_lt + u_rand * p_eq, 0.0, 1.0)
        cov80 = float(np.mean((pit >= 0.10) & (pit <= 0.90)))
        cov90 = float(np.mean((pit >= 0.05) & (pit <= 0.95)))
        pit_ks = bp.ks_uniform_stat(pit)

        oracle_crps = float(hidden["oracle_crps"])
        intercept_crps = float(hidden["intercept_crps"])
        dense_crps = float(hidden["dense_crps"])
        crps_ratio = overall_crps / max(oracle_crps, 1e-9)
        skill_vs_intercept = 1.0 - overall_crps / max(intercept_crps, 1e-9)
        skill_vs_dense = 1.0 - overall_crps / max(dense_crps, 1e-9)

        resid_sd = np.std(y_flat - mu_flat, axis=0)
        draws_not_means = bool(np.median(resid_sd) >= 1.0)

        pred_checks = {
            "predictive_draws_not_means": draws_not_means,
            "crps_vs_oracle_ok": crps_ratio <= 1.50,
            "beats_intercept_baseline_ok": skill_vs_intercept >= 0.25,
            "beats_dense_baseline_ok": overall_crps <= 0.90 * dense_crps,
            "coverage_80_ok": 0.68 <= cov80 <= 0.92,
            "pit_ks_ok": pit_ks <= 0.18,
        }
        metrics.update(
            {
                "oracle_crps": oracle_crps,
                "intercept_baseline_crps": intercept_crps,
                "dense_baseline_crps": dense_crps,
                "crps_ratio": crps_ratio,
                "crps_skill_vs_intercept": skill_vs_intercept,
                "crps_skill_vs_dense": skill_vs_dense,
                "pit_coverage_80": cov80,
                "pit_coverage_90": cov90,
                "pit_ks": pit_ks,
            }
        )

    predictive = {"pass": all(pred_checks.values()), "checks": pred_checks}

    components = {
        "artifact_integrity": artifact_integrity,
        "idata_verification": idata_comp,
        "prior_plausibility": prior_plausibility,
        "prior_sensitivity": prior_sensitivity,
        "computation": computation,
        "predictive": predictive,
    }
    overall_pass = all(c["pass"] for c in components.values())
    if overall_pass:
        reason = "graded"
    else:
        failed = [name for name, comp in components.items() if not comp["pass"]]
        reason = "failed:" + ",".join(failed)

    return {
        "pass": overall_pass,
        "reason": reason,
        "components": components,
        "metrics": metrics,
        "workflow": workflow,
    }
