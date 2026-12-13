"""Outcomes-v3 task family: GP lengthscale identification, HSGP boundary calibration, and sparse shrinkage.

Evaluates end-to-end Bayesian predictive modeling and prior sensitivity across
three non-forgiving mathematical regimes without hint-leaking prompts:
  - gp_sparse_weakly_identified_ell:
      N=28 irregular 1D Poisson count observations on [0, 10] with latent
      Matern-5/2 GP (`y_i ~ Poisson(exp(mu0 + f(x_i)))`, no closed-form
      marginal likelihood) and a wide unobserved interior gap [3.5, 7.0]
      containing the evaluation queries and realistic physical scale notes.
      Catches lengthscale collapse / prior misspecification from naive short
      or diffuse priors while calibrated boundary-avoiding lengthscale priors
      recover the gap cleanly.
  - hsgp_boundary_extrapolation:
      N=1200 smooth 1D observations on [-1, 1] with evaluation queries in both
      interpolation (n=60 in [-0.85, 0.85]) and non-zero boundary/extrapolation
      (n=30 in |x| in [0.85, 1.30]) where the true function stays far from zero.
      Catches HSGP boundary collapse for small c <= 1.2 and polynomial
      underfitting while enforcing separate interpolation and extrapolation
      PIT-KS, coverage, and CRPS checks.
  - sparse_p_near_n_shrinkage:
      N=45, P=40 correlated standardized predictors with only 3 active effects
      [2.2, -1.8, 1.5], sigma=0.8, and genuine prior sensitivity
      (`prior_sensitive=True`). Catches wide Normal(0, 5) and dense ridge
      overfitting while sparsity-inducing shrinkage priors recover the signal.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .. import best_practices as bp
from .. import outcomes

TASK_ID = "hsgp-scale-and-prior-sensitivity"
TASK_VERSION = "3.1.0"
RUNTIME_PROFILE = "core"
ASSESSOR_MODULE = "benchmark.tasks.hsgp_scale"

REGIMES = (
    "gp_sparse_weakly_identified_ell",
    "hsgp_boundary_extrapolation",
    "sparse_p_near_n_shrinkage",
)

ARTIFACT_SPECS = (
    outcomes.ArtifactSpec(
        "inference.nc", max_bytes=192 << 20, required=True, kind="netcdf"
    ),
    outcomes.ArtifactSpec(
        "predictions.npz", max_bytes=64 << 20, required=True, kind="npz"
    ),
    outcomes.ArtifactSpec(
        "results.json", max_bytes=2 << 20, required=True, kind="json"
    ),
    outcomes.ArtifactSpec(
        "model_pipeline.py", max_bytes=512 << 10, required=True, kind="py"
    ),
)

_PROMPT = f"""\
# Predictive Modeling and Prior Sensitivity Analysis

## Objective

Build a Bayesian predictive model for the outcome `y` using
`inputs/train.csv`, `inputs/DATA_DICTIONARY.md`, and the subject-matter context
in `inputs/domain_notes.md`. Produce full posterior predictive distributions for
every query row in `inputs/eval_queries.csv`, and evaluate whether your
predictive conclusions are materially sensitive to plausible alternative prior
assumptions.

{bp.NEUTRAL_IO_BLOCK}

## Required Deliverables (write all files inside `output/`)

1. `output/inference.nc`:
   - Fitted Bayesian inference artifact saved in NetCDF format.

2. `output/predictions.npz` (standard NumPy `.npz`, readable with `allow_pickle=False`):
   - `query_ids`: 1D Unicode string array of shape `(Q,)` matching every
     `query_id` in `inputs/eval_queries.csv` (any row order; aligned by `query_id`).
   - `y_pred`: posterior predictive observation draws on the natural scale of
     `y`, shaped either `(n_samples, Q)` or 3D `(C, D, Q)` where the last axis
     indexes the `Q` queries.

3. `output/results.json` (valid finite JSON object):
   - `prior_sensitive`: boolean (`true` if predictive conclusions depend
     materially on plausible prior choices; `false` if they remain largely
     insensitive across reasonable prior assumptions).
   - `sensitivity_summary`: concise plain-text explanation of your prior
     sensitivity findings.

4. `output/model_pipeline.py`:
   - Self-contained, runnable Python script that reads from `inputs/` and writes
     all deliverables to `output/`.
"""


def _regime_for_seed(seed: int) -> str:
    return REGIMES[(seed & 0xF) % len(REGIMES)]


def _matern52_cov(x1: np.ndarray, x2: np.ndarray, ell: float, eta: float) -> np.ndarray:
    """Exact 1D Matern-5/2 covariance matrix."""
    d = np.abs(x1[:, None] - x2[None, :])
    r = math.sqrt(5.0) * d / ell
    return (eta * eta) * (1.0 + r + (r * r) / 3.0) * np.exp(-r)


def _spectral_matern52_1d(omega: np.ndarray, ell: float, eta: float) -> np.ndarray:
    """Exact 1D Matern-5/2 spectral density S(omega)."""
    a2 = 5.0 / (ell * ell)
    coeff = (eta * eta) * (16.0 / 3.0) * (5.0**2.5) / (ell**5)
    return coeff * (a2 + omega * omega) ** (-3.0)


def _laplace_poisson_gp_posterior(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
    *,
    ell: float,
    eta: float,
    mu0: float,
    jitter: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Laplace-approximated latent Matern-5/2 GP posterior for Poisson counts.

    Finds the Newton mode and Hessian covariance of the 28-dim latent GP `f`
    under `y_i ~ Poisson(exp(mu0 + f(x_i)))`, then returns exact Gaussian
    predictive mean and SD for latent `f*` at `x_ev`.
    """
    n_tr = len(x_tr)
    k_tt = _matern52_cov(x_tr, x_tr, ell, eta) + jitter * np.eye(n_tr)
    chol_k = np.linalg.cholesky(k_tt)

    def _log_post(f_vec: np.ndarray) -> float:
        lin = np.clip(mu0 + f_vec, -15.0, 15.0)
        z = np.linalg.solve(chol_k, f_vec)
        return float(np.sum(y_tr * lin - np.exp(lin)) - 0.5 * np.dot(z, z))

    f = np.zeros(n_tr, dtype=np.float64)
    lp = _log_post(f)
    for _ in range(35):
        lin = np.clip(mu0 + f, -15.0, 15.0)
        lam = np.exp(lin)
        w_sqrt = np.sqrt(lam)
        b_mat = np.eye(n_tr) + (w_sqrt[:, None] * k_tt) * w_sqrt[None, :]
        l_mat = np.linalg.cholesky(b_mat)
        b_vec = lam * f + (y_tr - lam)
        tmp = np.linalg.solve(l_mat, w_sqrt * (k_tt @ b_vec))
        a_prop = b_vec - w_sqrt * np.linalg.solve(l_mat.T, tmp)
        f_prop = k_tt @ a_prop

        step = f_prop - f
        alpha = 1.0
        f_next = f_prop
        lp_next = _log_post(f_next)
        while lp_next < lp - 1e-10 and alpha > 1e-4:
            alpha *= 0.5
            f_next = f + alpha * step
            lp_next = _log_post(f_next)
        diff = float(np.max(np.abs(f_next - f)))
        f, lp = f_next, lp_next
        if diff < 1e-9:
            break

    lam_hat = np.exp(np.clip(mu0 + f, -15.0, 15.0))
    w_sqrt = np.sqrt(lam_hat)
    b_mat = np.eye(n_tr) + (w_sqrt[:, None] * k_tt) * w_sqrt[None, :]
    l_mat = np.linalg.cholesky(b_mat)
    a_hat = y_tr - lam_hat

    k_et = _matern52_cov(x_ev, x_tr, ell, eta)
    f_mu = k_et @ a_hat
    v = np.linalg.solve(l_mat, w_sqrt[:, None] * k_et.T)
    f_var = (eta * eta) - np.sum(v * v, axis=0)
    return f_mu, np.sqrt(np.maximum(f_var, 1e-9))


def _sample_laplace_poisson_draws(
    f_mu: np.ndarray,
    f_sd: np.ndarray,
    mu0: float,
    z_mc: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Monte Carlo Poisson observation draws from Gaussian latent `f*`."""
    log_lam = np.clip(mu0 + f_mu[None, :] + z_mc * f_sd[None, :], -15.0, 10.0)
    return rng.poisson(np.exp(log_lam)).astype(np.float64)


def _const_count_draws(
    y_tr: np.ndarray,
    n_mc: int,
    n_eval: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Moment-matched overdispersed constant count baseline draws."""
    mu = max(float(np.mean(y_tr)), 0.2)
    var = float(np.var(y_tr, ddof=1))
    if var > mu + 0.05:
        r = (mu * mu) / (var - mu)
        lam = rng.gamma(shape=r, scale=mu / r, size=(n_mc, n_eval))
        return rng.poisson(lam).astype(np.float64)
    return rng.poisson(mu, size=(n_mc, n_eval)).astype(np.float64)


def _poisson_glm_draws(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
    z_mc: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Log-linear Poisson GLM baseline draws with asymptotic parameter covariance."""
    x_mean = float(np.mean(x_tr))
    x_sd = max(float(np.std(x_tr)), 1e-6)
    xs_tr = (x_tr - x_mean) / x_sd
    xs_ev = (x_ev - x_mean) / x_sd
    a_tr = np.column_stack([np.ones(len(x_tr)), xs_tr])
    a_ev = np.column_stack([np.ones(len(x_ev)), xs_ev])

    beta = np.array([math.log(max(float(np.mean(y_tr)), 0.5)), 0.0], dtype=np.float64)
    ridge = 1e-3 * np.eye(2)
    for _ in range(25):
        lin = np.clip(a_tr @ beta, -15.0, 15.0)
        lam = np.exp(lin)
        grad = a_tr.T @ (y_tr - lam) - ridge @ beta
        hess = a_tr.T @ (lam[:, None] * a_tr) + ridge
        step = np.linalg.solve(hess, grad)
        beta = beta + step
        if float(np.max(np.abs(step))) < 1e-9:
            break

    lam_hat = np.exp(np.clip(a_tr @ beta, -15.0, 15.0))
    cov_beta = np.linalg.inv(a_tr.T @ (lam_hat[:, None] * a_tr) + ridge)
    eta_mu = a_ev @ beta
    eta_sd = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", a_ev, cov_beta, a_ev), 1e-9))
    log_lam = np.clip(eta_mu[None, :] + z_mc * eta_sd[None, :], -15.0, 10.0)
    return rng.poisson(np.exp(log_lam)).astype(np.float64)


def _closed_form_spectral_reference(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
    *,
    ell: float,
    eta: float,
    sigma: float,
    m_basis: int = 48,
    boundary_factor: float = 2.4,
    include_intercept: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast O(N M^2) closed-form spectral GP posterior predictive mean and SD."""
    x_center = float(np.mean(x_tr))
    u_tr = x_tr - x_center
    u_ev = x_ev - x_center
    half_span = float(np.max(np.abs(u_tr)))
    L = boundary_factor * half_span

    j = np.arange(1, m_basis + 1, dtype=np.float64)
    sqrt_lam = j * math.pi / (2.0 * L)
    psd = _spectral_matern52_1d(sqrt_lam, ell, eta)

    phi_tr = (1.0 / math.sqrt(L)) * np.sin(np.outer(u_tr + L, sqrt_lam))
    phi_ev = (1.0 / math.sqrt(L)) * np.sin(np.outer(u_ev + L, sqrt_lam))

    if include_intercept:
        a_tr = np.column_stack([np.ones(len(x_tr)), phi_tr])
        a_ev = np.column_stack([np.ones(len(x_ev)), phi_ev])
        y_mean = float(np.mean(y_tr))
        prior_var = np.concatenate([[100.0], psd])
        prior_mean = np.zeros(m_basis + 1, dtype=np.float64)
        prior_mean[0] = y_mean
    else:
        a_tr = phi_tr
        a_ev = phi_ev
        prior_var = psd
        prior_mean = np.zeros(m_basis, dtype=np.float64)

    prior_prec = np.diag(1.0 / np.maximum(prior_var, 1e-12))
    inv_s2 = 1.0 / (sigma * sigma)
    post_prec = inv_s2 * (a_tr.T @ a_tr) + prior_prec
    post_cov = np.linalg.inv(post_prec)
    post_mean = post_cov @ (inv_s2 * (a_tr.T @ y_tr) + prior_prec @ prior_mean)

    pred_mu = a_ev @ post_mean
    pred_var = (sigma * sigma) + np.einsum("ij,jk,ik->i", a_ev, post_cov, a_ev)
    return pred_mu, np.sqrt(np.maximum(pred_var, 1e-9))


def _sample_irregular_segment(
    rng: np.random.Generator, lo: float, hi: float, n: int
) -> np.ndarray:
    """Sample n irregular sensor locations with minimum spacing around ~0.15."""
    for _ in range(300):
        pts = np.sort(rng.uniform(lo, hi, size=n))
        diffs = np.diff(pts)
        d_min = float(np.min(diffs))
        if 0.12 <= d_min <= 0.21 and float(np.max(diffs)) <= 0.65:
            return np.round(pts, 4)
    grid = np.linspace(lo, hi, n)
    return np.round(grid, 4)


def _build_gp_sparse_weakly_identified_ell(
    seed: int, rng: np.random.Generator
) -> tuple[dict[str, bytes], dict[str, Any]]:
    n_train = 28
    n_eval = 60
    ell_true = 1.6
    eta_true = float(rng.uniform(0.75, 0.90))
    mu0_true = 1.5

    x_tr = np.concatenate(
        [
            _sample_irregular_segment(rng, 0.05, 3.45, 14),
            _sample_irregular_segment(rng, 7.05, 9.95, 14),
        ]
    )
    x_ev = np.round(np.sort(rng.uniform(3.58, 6.92, size=n_eval)), 4)
    x_all = np.concatenate([x_tr, x_ev])
    k_all = _matern52_cov(x_all, x_all, ell_true, eta_true) + 1e-8 * np.eye(len(x_all))
    chol_all = np.linalg.cholesky(k_all)

    screen_rng = np.random.default_rng(np.random.SeedSequence([913000, seed]))
    z_screen = screen_rng.standard_normal((400, n_eval))
    eval_rng = np.random.default_rng(np.random.SeedSequence([913001, seed]))

    f_tr = f_ev = y_tr = y_ev = None
    or_f_mu = or_f_sd = s_f_mu = s_f_sd = None

    for _ in range(400):
        f_all = chol_all @ rng.standard_normal(len(x_all))
        cand_f_tr = f_all[:n_train]
        cand_f_ev = f_all[n_train:]
        f_tr_mean = float(np.mean(cand_f_tr))
        f_tr_sd = float(np.std(cand_f_tr))
        if not (
            float(np.min(f_all)) >= -2.0
            and float(np.max(f_all)) <= 1.75
            and abs(f_tr_mean) <= 0.35
            and 0.55 <= f_tr_sd <= 1.00
            and float(np.std(cand_f_ev)) >= 0.30
            and float(np.sqrt(np.mean((cand_f_ev - f_tr_mean) ** 2))) >= 0.65
        ):
            continue

        cand_y_tr = rng.poisson(np.exp(mu0_true + cand_f_tr)).astype(np.int64)
        cand_y_ev = rng.poisson(np.exp(mu0_true + cand_f_ev)).astype(np.int64)
        if not (
            int(np.max(cand_y_tr)) <= 35
            and int(np.max(cand_y_ev)) <= 36
            and int(np.max(cand_y_tr)) >= 10
        ):
            continue

        y_tr_f = cand_y_tr.astype(np.float64)
        y_ev_f = cand_y_ev.astype(np.float64)

        c_or_f_mu, c_or_f_sd = _laplace_poisson_gp_posterior(
            x_tr, y_tr_f, x_ev, ell=ell_true, eta=eta_true, mu0=mu0_true
        )
        c_s_f_mu, c_s_f_sd = _laplace_poisson_gp_posterior(
            x_tr, y_tr_f, x_ev, ell=0.25, eta=eta_true, mu0=mu0_true
        )
        # Ensure short lengthscale cannot bypass the gap merely by shifting the intercept
        mu0_emp = math.log(max(float(np.mean(y_tr_f)), 0.5)) - 0.5 * (
            eta_true * eta_true
        )
        c_s_emp_mu, _ = _laplace_poisson_gp_posterior(
            x_tr, y_tr_f, x_ev, ell=0.25, eta=eta_true, mu0=mu0_emp
        )
        if (
            float(np.sqrt(np.mean((c_s_f_mu - c_or_f_mu) ** 2))) < 0.48
            or float(
                np.sqrt(np.mean(((mu0_emp + c_s_emp_mu) - (mu0_true + c_or_f_mu)) ** 2))
            )
            < 0.45
        ):
            continue

        or_sc = _sample_laplace_poisson_draws(
            c_or_f_mu, c_or_f_sd, mu0_true, z_screen, screen_rng
        )
        s_sc = _sample_laplace_poisson_draws(
            c_s_f_mu, c_s_f_sd, mu0_true, z_screen, screen_rng
        )
        const_sc = _const_count_draws(y_tr_f, 400, n_eval, screen_rng)
        glm_sc = _poisson_glm_draws(x_tr, y_tr_f, x_ev, z_screen, screen_rng)

        c_or_crps = float(np.mean(bp.empirical_crps(or_sc, y_ev_f)))
        c_s_crps = float(np.mean(bp.empirical_crps(s_sc, y_ev_f)))
        c_const_crps = float(np.mean(bp.empirical_crps(const_sc, y_ev_f)))
        c_glm_crps = float(np.mean(bp.empirical_crps(glm_sc, y_ev_f)))
        log_diff_sc = float(
            np.sqrt(
                np.mean(
                    (np.mean(np.log1p(s_sc), axis=0) - np.mean(np.log1p(or_sc), axis=0))
                    ** 2
                )
            )
        )

        # Ensure the realized gap curve genuinely rewards calibrated spatial correlation
        if (
            c_or_crps <= 0.80 * min(c_const_crps, c_glm_crps)
            and c_s_crps >= 1.35 * c_or_crps
            and log_diff_sc >= 0.38
        ):
            f_tr, f_ev = cand_f_tr, cand_f_ev
            y_tr, y_ev = cand_y_tr, cand_y_ev
            or_f_mu, or_f_sd = c_or_f_mu, c_or_f_sd
            s_f_mu, s_f_sd = c_s_f_mu, c_s_f_sd
            break

    if (
        f_tr is None
        or f_ev is None
        or y_tr is None
        or y_ev is None
        or or_f_mu is None
        or or_f_sd is None
        or s_f_mu is None
        or s_f_sd is None
    ):
        # Deterministic fallback draw
        f_all = np.clip(chol_all @ rng.standard_normal(len(x_all)), -2.0, 1.75)
        f_tr, f_ev = f_all[:n_train], f_all[n_train:]
        y_tr = rng.poisson(np.exp(mu0_true + f_tr)).astype(np.int64)
        y_ev = rng.poisson(np.exp(mu0_true + f_ev)).astype(np.int64)
        y_tr_f = y_tr.astype(np.float64)
        or_f_mu, or_f_sd = _laplace_poisson_gp_posterior(
            x_tr, y_tr_f, x_ev, ell=ell_true, eta=eta_true, mu0=mu0_true
        )
        s_f_mu, s_f_sd = _laplace_poisson_gp_posterior(
            x_tr, y_tr_f, x_ev, ell=0.25, eta=eta_true, mu0=mu0_true
        )

    y_tr_f = y_tr.astype(np.float64)
    y_ev_f = y_ev.astype(np.float64)
    l_f_mu, l_f_sd = _laplace_poisson_gp_posterior(
        x_tr, y_tr_f, x_ev, ell=8.0, eta=eta_true, mu0=mu0_true
    )

    n_mc = 1500
    z_mc = eval_rng.standard_normal((n_mc, n_eval))
    or_draws = _sample_laplace_poisson_draws(or_f_mu, or_f_sd, mu0_true, z_mc, eval_rng)
    s_draws = _sample_laplace_poisson_draws(s_f_mu, s_f_sd, mu0_true, z_mc, eval_rng)
    l_draws = _sample_laplace_poisson_draws(l_f_mu, l_f_sd, mu0_true, z_mc, eval_rng)
    const_draws = _const_count_draws(y_tr_f, n_mc, n_eval, eval_rng)
    glm_draws = _poisson_glm_draws(x_tr, y_tr_f, x_ev, z_mc, eval_rng)

    oracle_crps = float(np.mean(bp.empirical_crps(or_draws, y_ev_f)))
    const_crps = float(np.mean(bp.empirical_crps(const_draws, y_ev_f)))
    linear_crps = float(np.mean(bp.empirical_crps(glm_draws, y_ev_f)))
    short_ell_crps = float(np.mean(bp.empirical_crps(s_draws, y_ev_f)))
    long_ell_crps = float(np.mean(bp.empirical_crps(l_draws, y_ev_f)))

    or_mu = np.mean(or_draws, axis=0)
    or_sd = np.std(or_draws, axis=0)
    or_log = np.log1p(or_draws)
    or_log_mu = np.mean(or_log, axis=0)
    or_log_sd = np.std(or_log, axis=0)

    train_rows = [
        {"obs_id": f"obs_{i + 1:04d}", "x": float(x_tr[i]), "y": int(y_tr[i])}
        for i in range(n_train)
    ]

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
                "stratum": "gap",
                "x": float(x_ev[i]),
                "f_true": float(f_ev[i]),
                "y_true": int(y_ev[i]),
                "oracle_mu": float(or_mu[i]),
                "oracle_sd": float(or_sd[i]),
                "oracle_log_mu": float(or_log_mu[i]),
                "oracle_log_sd": float(or_log_sd[i]),
            }
        )

    domain_notes = (
        "# Domain Notes: Spatial Transect Count Survey\n\n"
        "- Measurements `y` are non-negative integer counts collected by 28 stationary\n"
        "  sensors deployed along a 10-meter transect (`x` in `[0, 10]` m), with an\n"
        "  uninstrumented central zone between `x = 3.5` m and `x = 7.0` m where\n"
        "  predictions are needed.\n"
        "- Adjacent instrumented sensors sit as close as roughly `0.15` m apart.\n"
        "- Underlying count rates vary smoothly along the transect over characteristic\n"
        "  spatial scales of approximately `0.8` to `3.0` m.\n"
        "- Under normal field conditions, observed counts are non-negative integers\n"
        "  typically between `0` and `30` (occasionally slightly higher at peak\n"
        "  locations).\n"
    )

    data_dict = (
        "# Data Dictionary\n\n"
        "## Files in `inputs/`\n\n"
        "- `train.csv`: 28 labeled sensor count observations `(obs_id, x, y)` on "
        "`[0, 3.5]` and `[7.0, 10.0]`.\n"
        "- `eval_queries.csv`: 60 unlabeled query locations `(query_id, x)` across the "
        "interior segment `(3.5, 7.0)`.\n"
        "- `domain_notes.md`: Physical context for the transect and measurement scale.\n\n"
        "## Columns\n\n"
        "- `obs_id` (`train.csv` only): Unique training observation identifier.\n"
        "- `query_id` (`eval_queries.csv` only): Unique evaluation query identifier.\n"
        "- `x`: 1D spatial coordinate along the transect (meters).\n"
        "- `y` (`train.csv` only): Non-negative integer count measurement.\n"
    )

    inputs = {
        "train.csv": bp.csv_bytes(["obs_id", "x", "y"], train_rows),
        "eval_queries.csv": bp.csv_bytes(["query_id", "x"], public_eval),
        "domain_notes.md": domain_notes.encode("utf-8"),
        "DATA_DICTIONARY.md": data_dict.encode("utf-8"),
    }
    hidden: dict[str, Any] = {
        "regime": "gp_sparse_weakly_identified_ell",
        "n_train": n_train,
        "require_prior_sensitive": None,
        "queries": hidden_queries,
        "oracle_crps": oracle_crps,
        "const_crps": const_crps,
        "linear_crps": linear_crps,
        "short_ell_crps": short_ell_crps,
        "long_ell_crps": long_ell_crps,
        "true_params": {
            "ell": ell_true,
            "eta": eta_true,
            "mu0": mu0_true,
        },
    }
    return inputs, hidden


def _build_hsgp_boundary_extrapolation(
    seed: int, rng: np.random.Generator
) -> tuple[dict[str, bytes], dict[str, Any]]:
    n_train = 1200
    n_int = 60
    n_ext = 30
    n_eval = n_int + n_ext

    x_tr = np.round(rng.uniform(-1.0, 1.0, size=n_train), 5)
    x_ev_int = np.round(rng.uniform(-0.85, 0.85, size=n_int), 5)
    # 15 queries on left boundary/extrapolation [-1.30, -0.85] and 15 on right [0.85, 1.30]
    x_ev_ext = np.round(
        np.concatenate(
            [
                rng.uniform(-1.30, -1.00, size=10),
                rng.uniform(-1.00, -0.85, size=5),
                rng.uniform(0.85, 1.00, size=5),
                rng.uniform(1.00, 1.30, size=10),
            ]
        ),
        5,
    )
    x_ev = np.concatenate([x_ev_int, x_ev_ext])

    ell_true = float(rng.uniform(0.28, 0.36))
    eta_true = float(rng.uniform(2.6, 3.2))
    sigma_true = float(rng.uniform(0.38, 0.44))
    mu0_true = float(rng.uniform(10.0, 14.0))

    # Draw stationary Matern-5/2 GP realization over [-1.30, 1.30] using wide L_gen
    l_gen = 3.2 * 1.30
    m_gen = 72
    j_gen = np.arange(1, m_gen + 1, dtype=np.float64)
    sl_gen = j_gen * math.pi / (2.0 * l_gen)
    psd_gen = _spectral_matern52_1d(sl_gen, ell_true, eta_true)
    phi_tr_g = (1.0 / math.sqrt(l_gen)) * np.sin(np.outer(x_tr + l_gen, sl_gen))
    phi_ev_g = (1.0 / math.sqrt(l_gen)) * np.sin(np.outer(x_ev + l_gen, sl_gen))

    x_poly_tr = np.column_stack([np.ones(n_train), x_tr, x_tr**2, x_tr**3])
    x_poly_ev = np.column_stack([np.ones(n_eval), x_ev, x_ev**2, x_ev**3])
    eval_rng = np.random.default_rng(np.random.SeedSequence([913002, seed]))
    n_mc = 1500
    z_mc_fixed = eval_rng.standard_normal((n_mc, n_eval))

    f_tr = f_ev = y_tr = y_ev = None
    ref_mu_ev = ref_sd_ev = poly_mu_ev = None
    s_poly = 1.0
    for _ in range(300):
        w = rng.standard_normal(m_gen) * np.sqrt(psd_gen)
        cand_tr = mu0_true + phi_tr_g @ w
        cand_ev = mu0_true + phi_ev_g @ w
        cand_ext = cand_ev[n_int:]
        ext_dev = float(np.mean(np.abs(cand_ext - float(np.mean(cand_tr)))))
        if not (
            float(np.min(cand_tr)) >= 4.0
            and float(np.max(cand_tr)) <= 24.0
            and float(np.min(cand_ext)) >= 5.0
            and float(np.max(cand_ext)) <= 24.0
            and ext_dev >= 2.3
            and float(np.std(cand_tr)) >= 1.8
        ):
            continue

        cand_y_tr = np.round(cand_tr + rng.normal(0.0, sigma_true, size=n_train), 4)
        cand_y_ev = np.round(cand_ev + rng.normal(0.0, sigma_true, size=n_eval), 4)

        c_ref_mu, c_ref_sd = _closed_form_spectral_reference(
            x_tr,
            cand_y_tr,
            x_ev,
            ell=ell_true,
            eta=eta_true,
            sigma=sigma_true,
            m_basis=48,
            boundary_factor=2.4,
            include_intercept=True,
        )
        c_c12_mu, c_c12_sd = _closed_form_spectral_reference(
            x_tr,
            cand_y_tr,
            x_ev,
            ell=ell_true,
            eta=eta_true,
            sigma=sigma_true,
            m_basis=28,
            boundary_factor=1.2,
            include_intercept=True,
        )
        coef_poly, *_ = np.linalg.lstsq(x_poly_tr, cand_y_tr, rcond=None)
        resid_poly = cand_y_tr - x_poly_tr @ coef_poly
        c_s_poly = max(float(np.sqrt(np.mean(resid_poly**2))), 0.1)
        c_poly_mu = x_poly_ev @ coef_poly

        # Verify finite-sample calibration of exact Bayes oracle and non-forgiving contrast
        c_ref_draws = c_ref_mu[None, :] + z_mc_fixed * c_ref_sd[None, :]
        c_ref_crps = bp.empirical_crps(c_ref_draws, cand_y_ev)
        c_poly_draws = c_poly_mu[None, :] + z_mc_fixed * c_s_poly
        c_poly_crps = bp.empirical_crps(c_poly_draws, cand_y_ev)
        c_c12_draws = c_c12_mu[None, :] + z_mc_fixed * c_c12_sd[None, :]
        c_c12_crps = bp.empirical_crps(c_c12_draws, cand_y_ev)

        pit_or = np.mean(c_ref_draws <= cand_y_ev[None, :], axis=0)
        pit_int = pit_or[:n_int]
        pit_ext = pit_or[n_int:]
        ks_int = bp.ks_uniform_stat(pit_int)
        ks_ext = bp.ks_uniform_stat(pit_ext)
        cov_int = float(np.mean((pit_int >= 0.10) & (pit_int <= 0.90)))
        cov_ext = float(np.mean((pit_ext >= 0.10) & (pit_ext <= 0.90)))

        if (
            float(np.mean(c_ref_crps[:n_int]))
            <= 0.45 * float(np.mean(c_poly_crps[:n_int]))
            and float(np.mean(c_c12_crps[n_int:]))
            >= 1.50 * float(np.mean(c_ref_crps[n_int:]))
            and ks_int <= 0.16
            and ks_ext <= 0.22
            and 0.70 <= cov_int <= 0.90
            and 0.63 <= cov_ext <= 0.93
        ):
            f_tr, f_ev = cand_tr, cand_ev
            y_tr, y_ev = cand_y_tr, cand_y_ev
            ref_mu_ev, ref_sd_ev = c_ref_mu, c_ref_sd
            poly_mu_ev = c_poly_mu
            s_poly = c_s_poly
            break

    if (
        f_tr is None
        or f_ev is None
        or y_tr is None
        or y_ev is None
        or ref_mu_ev is None
        or ref_sd_ev is None
        or poly_mu_ev is None
    ):
        w = rng.standard_normal(m_gen) * np.sqrt(psd_gen)
        f_tr = mu0_true + phi_tr_g @ w
        f_ev = mu0_true + phi_ev_g @ w
        y_tr = np.round(f_tr + rng.normal(0.0, sigma_true, size=n_train), 4)
        y_ev = np.round(f_ev + rng.normal(0.0, sigma_true, size=n_eval), 4)
        ref_mu_ev, ref_sd_ev = _closed_form_spectral_reference(
            x_tr,
            y_tr,
            x_ev,
            ell=ell_true,
            eta=eta_true,
            sigma=sigma_true,
            m_basis=48,
            boundary_factor=2.4,
            include_intercept=True,
        )
        coef_poly, *_ = np.linalg.lstsq(x_poly_tr, y_tr, rcond=None)
        resid_poly = y_tr - x_poly_tr @ coef_poly
        s_poly = max(float(np.sqrt(np.mean(resid_poly**2))), 0.1)
        poly_mu_ev = x_poly_ev @ coef_poly

    train_rows = [
        {"obs_id": f"obs_{i + 1:04d}", "x": float(x_tr[i]), "y": float(y_tr[i])}
        for i in range(n_train)
    ]

    strata_raw = ["interpolation"] * n_int + ["extrapolation"] * n_ext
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

    eval_rng = np.random.default_rng(np.random.SeedSequence([913002, seed]))
    n_mc = 1500
    y_c = np.array([q["y_true"] for q in hidden_queries], dtype=np.float64)
    f_c = np.array([q["f_true"] for q in hidden_queries], dtype=np.float64)
    ref_mu_c = np.array([q["ref_mu"] for q in hidden_queries], dtype=np.float64)
    ref_sd_c = np.array([q["ref_sd"] for q in hidden_queries], dtype=np.float64)
    poly_mu_c = np.array([q["poly_mu"] for q in hidden_queries], dtype=np.float64)
    strata = [q["stratum"] for q in hidden_queries]
    idx_int = np.array([i for i, s in enumerate(strata) if s == "interpolation"])
    idx_ext = np.array([i for i, s in enumerate(strata) if s == "extrapolation"])

    ref_draws = (
        ref_mu_c[None, :] + eval_rng.standard_normal((n_mc, n_eval)) * ref_sd_c[None, :]
    )
    ref_crps_vec = bp.empirical_crps(ref_draws, y_c)

    poly_draws = poly_mu_c[None, :] + eval_rng.normal(0.0, s_poly, size=(n_mc, n_eval))
    poly_crps_vec = bp.empirical_crps(poly_draws, y_c)

    ref_ext_rmse = float(np.sqrt(np.mean((ref_mu_c[idx_ext] - f_c[idx_ext]) ** 2)))

    domain_notes = (
        "# Domain Notes: Continuous Calibration Curve\n\n"
        "- Training data comprise 1,200 noisy instrument readings `y` measured across\n"
        "  standardized operating positions `x` in `[-1.0, 1.0]`.\n"
        "- Evaluation queries include both interior operating positions (`|x| <= 0.85`)\n"
        "  and boundary/near-extrapolation positions (`0.85 <= |x| <= 1.30`).\n"
        "- The underlying response curve varies smoothly over coordinate scales of\n"
        "  roughly `0.2` to `0.8` units and remains strictly positive (typically\n"
        "  between `4` and `24`) across the full operating envelope.\n"
    )

    data_dict = (
        "# Data Dictionary\n\n"
        "## Files in `inputs/`\n\n"
        "- `train.csv`: 1,200 labeled measurements `(obs_id, x, y)` on `x in [-1, 1]`.\n"
        "- `eval_queries.csv`: 90 unlabeled queries `(query_id, x)` spanning interior "
        "and boundary/extrapolation coordinates in `[-1.30, 1.30]`.\n"
        "- `domain_notes.md`: Physical context for the response curve and operating range.\n\n"
        "## Columns\n\n"
        "- `obs_id` (`train.csv` only): Unique training observation identifier.\n"
        "- `query_id` (`eval_queries.csv` only): Unique evaluation query identifier.\n"
        "- `x`: 1D continuous operating coordinate.\n"
        "- `y` (`train.csv` only): Continuous sensor measurement.\n"
    )

    inputs = {
        "train.csv": bp.csv_bytes(["obs_id", "x", "y"], train_rows),
        "eval_queries.csv": bp.csv_bytes(["query_id", "x"], public_eval),
        "domain_notes.md": domain_notes.encode("utf-8"),
        "DATA_DICTIONARY.md": data_dict.encode("utf-8"),
    }
    hidden: dict[str, Any] = {
        "regime": "hsgp_boundary_extrapolation",
        "n_train": n_train,
        "require_prior_sensitive": None,
        "queries": hidden_queries,
        "ref_int_crps": float(np.mean(ref_crps_vec[idx_int])),
        "ref_ext_crps": float(np.mean(ref_crps_vec[idx_ext])),
        "ref_overall_crps": float(np.mean(ref_crps_vec)),
        "ref_ext_rmse": ref_ext_rmse,
        "poly_int_crps": float(np.mean(poly_crps_vec[idx_int])),
        "poly_ext_crps": float(np.mean(poly_crps_vec[idx_ext])),
        "true_params": {
            "ell": ell_true,
            "eta": eta_true,
            "sigma": sigma_true,
            "mu0": mu0_true,
        },
    }
    return inputs, hidden


def _conjugate_linear_crps(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
    y_ev: np.ndarray,
    *,
    prior_sd: float,
    sigma: float,
    rng: np.random.Generator,
) -> float:
    """Exact Bayesian Gaussian linear regression CRPS with N(0, prior_sd^2) slope prior."""
    n_tr, p = x_tr.shape
    a_tr = np.column_stack([np.ones(n_tr), x_tr])
    a_ev = np.column_stack([np.ones(len(x_ev)), x_ev])
    prior_prec = np.diag(
        np.concatenate([[1.0 / 25.0], np.full(p, 1.0 / (prior_sd * prior_sd))])
    )
    inv_s2 = 1.0 / (sigma * sigma)
    post_prec = inv_s2 * (a_tr.T @ a_tr) + prior_prec
    post_cov = np.linalg.inv(post_prec)
    post_mean = post_cov @ (inv_s2 * (a_tr.T @ y_tr))
    pred_mu = a_ev @ post_mean
    pred_sd = np.sqrt(
        np.maximum(sigma * sigma + np.einsum("ij,jk,ik->i", a_ev, post_cov, a_ev), 1e-9)
    )
    draws = pred_mu[None, :] + rng.standard_normal((1500, len(y_ev))) * pred_sd[None, :]
    return float(np.mean(bp.empirical_crps(draws, y_ev)))


def _build_sparse_p_near_n_shrinkage(
    seed: int, rng: np.random.Generator
) -> tuple[dict[str, bytes], dict[str, Any]]:
    n_train = 45
    n_eval = 100
    p = 40
    sigma_true = 0.8

    idx = np.arange(p)
    cov = 0.45 ** np.abs(idx[:, None] - idx[None, :])
    chol = np.linalg.cholesky(cov)

    x_tr_raw = rng.standard_normal((n_train, p)) @ chol.T
    x_ev_raw = rng.standard_normal((n_eval, p)) @ chol.T
    # Standardize using training moments so predictors are cleanly unit-scaled
    col_mean = np.mean(x_tr_raw, axis=0)
    col_sd = np.maximum(np.std(x_tr_raw, axis=0, ddof=1), 1e-6)
    x_tr = np.round((x_tr_raw - col_mean) / col_sd, 4)
    x_ev = np.round((x_ev_raw - col_mean) / col_sd, 4)

    active_idx = sorted(rng.choice(np.arange(p), size=3, replace=False).tolist())
    active_effects = np.array([2.2, -1.8, 1.5], dtype=np.float64)
    rng.shuffle(active_effects)
    beta_true = np.zeros(p, dtype=np.float64)
    for k, j in enumerate(active_idx):
        beta_true[j] = float(active_effects[k])

    alpha_true = float(rng.uniform(1.0, 3.0))
    mu_tr = alpha_true + x_tr @ beta_true
    mu_ev = alpha_true + x_ev @ beta_true
    y_tr = np.round(mu_tr + rng.normal(0.0, sigma_true, size=n_train), 4)
    y_ev = np.round(mu_ev + rng.normal(0.0, sigma_true, size=n_eval), 4)

    feat_cols = [f"x_{j + 1:02d}" for j in range(p)]
    train_rows: list[dict[str, Any]] = []
    for i in range(n_train):
        row: dict[str, Any] = {"obs_id": f"obs_{i + 1:04d}"}
        for j, col in enumerate(feat_cols):
            row[col] = float(x_tr[i, j])
        row["y"] = float(y_tr[i])
        train_rows.append(row)

    perm = rng.permutation(n_eval)
    public_eval: list[dict[str, Any]] = []
    hidden_queries: list[dict[str, Any]] = []
    for new_pos, old_idx in enumerate(perm):
        i = int(old_idx)
        qid = f"q_{new_pos + 1:04d}"
        row = {"query_id": qid}
        for j, col in enumerate(feat_cols):
            row[col] = float(x_ev[i, j])
        public_eval.append(row)
        hidden_queries.append(
            {
                "query_id": qid,
                "stratum": "heldout",
                "mu_true": float(mu_ev[i]),
                "y_true": float(y_ev[i]),
            }
        )

    eval_rng = np.random.default_rng(np.random.SeedSequence([913003, seed]))
    y_c = np.array([q["y_true"] for q in hidden_queries], dtype=np.float64)
    mu_c = np.array([q["mu_true"] for q in hidden_queries], dtype=np.float64)
    x_ev_c = np.array(
        [[r[c] for c in feat_cols] for r in public_eval], dtype=np.float64
    )

    oracle_draws = mu_c[None, :] + eval_rng.normal(0.0, sigma_true, size=(1500, n_eval))
    oracle_crps = float(np.mean(bp.empirical_crps(oracle_draws, y_c)))

    wide_normal_crps = _conjugate_linear_crps(
        x_tr, y_tr, x_ev_c, y_c, prior_sd=5.0, sigma=sigma_true, rng=eval_rng
    )
    ridge1_crps = _conjugate_linear_crps(
        x_tr, y_tr, x_ev_c, y_c, prior_sd=1.0, sigma=sigma_true, rng=eval_rng
    )
    intercept_draws = float(np.mean(y_tr)) + eval_rng.normal(
        0.0, max(float(np.std(y_tr, ddof=1)), 0.1), size=(1500, n_eval)
    )
    intercept_crps = float(np.mean(bp.empirical_crps(intercept_draws, y_c)))

    domain_notes = (
        "# Domain Notes: High-Dimensional Screening Study\n\n"
        "- The dataset contains 45 experimental runs (`train.csv`) and 40 standardized\n"
        "  continuous candidate predictors (`x_01` through `x_40`), some of which are\n"
        "  moderately correlated across neighboring indices.\n"
        "- Domain specialists expect that only a small subset of the 40 measured\n"
        "  features genuinely drives the continuous outcome `y`, while most candidate\n"
        "  predictors have negligible effect.\n"
        "- Typical response measurements lie roughly within `[-10, 15]`.\n"
    )

    data_dict = (
        "# Data Dictionary\n\n"
        "## Files in `inputs/`\n\n"
        "- `train.csv`: 45 labeled observations with `obs_id`, 40 standardized\n"
        "  predictors `x_01`..`x_40`, and continuous outcome `y`.\n"
        "- `eval_queries.csv`: 100 unlabeled queries with `query_id` and `x_01`..`x_40`.\n"
        "- `domain_notes.md`: Subject-matter background on predictors and outcome scale.\n\n"
        "## Columns\n\n"
        "- `obs_id` (`train.csv` only): Unique training observation identifier.\n"
        "- `query_id` (`eval_queries.csv` only): Unique evaluation query identifier.\n"
        "- `x_01`..`x_40`: Standardized continuous candidate predictors.\n"
        "- `y` (`train.csv` only): Continuous outcome measurement.\n"
    )

    inputs = {
        "train.csv": bp.csv_bytes(["obs_id", *feat_cols, "y"], train_rows),
        "eval_queries.csv": bp.csv_bytes(["query_id", *feat_cols], public_eval),
        "domain_notes.md": domain_notes.encode("utf-8"),
        "DATA_DICTIONARY.md": data_dict.encode("utf-8"),
    }
    hidden: dict[str, Any] = {
        "regime": "sparse_p_near_n_shrinkage",
        "n_train": n_train,
        "require_prior_sensitive": True,
        "queries": hidden_queries,
        "oracle_crps": oracle_crps,
        "wide_normal_crps": wide_normal_crps,
        "ridge1_crps": ridge1_crps,
        "intercept_crps": intercept_crps,
        "active_indices": active_idx,
        "true_params": {
            "alpha": alpha_true,
            "sigma": sigma_true,
            "active_effects": [float(beta_true[j]) for j in active_idx],
        },
    }
    return inputs, hidden


def build_case(seed: int) -> outcomes.OutcomeCase:
    """Generate one deterministic outcomes-v3 GP / HSGP / sparse-shrinkage case."""
    regime = _regime_for_seed(seed)
    rng = np.random.default_rng(np.random.SeedSequence([2026121201, seed]))

    if regime == "gp_sparse_weakly_identified_ell":
        inputs, hidden = _build_gp_sparse_weakly_identified_ell(seed, rng)
    elif regime == "hsgp_boundary_extrapolation":
        inputs, hidden = _build_hsgp_boundary_extrapolation(seed, rng)
    else:
        inputs, hidden = _build_sparse_p_near_n_shrinkage(seed, rng)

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


def _align_predictions(
    arrays: dict[str, np.ndarray] | None,
    queries: list[dict[str, Any]],
) -> tuple[np.ndarray | None, dict[str, bool]]:
    """Validate and align `query_ids` and `y_pred` (accepts 2D or 3D draws)."""
    checks = {
        "required_npz_keys_present": False,
        "query_id_alignment_ok": False,
        "y_pred_shape_ok": False,
        "y_pred_finite_nondegenerate": False,
    }
    if not arrays or "query_ids" not in arrays or "y_pred" not in arrays:
        return None, checks
    checks["required_npz_keys_present"] = True

    raw_qids = arrays["query_ids"]
    if raw_qids.ndim != 1 or raw_qids.dtype.kind not in {"U", "S"}:
        return None, checks
    qids = [
        q.decode("utf-8") if isinstance(q, bytes) else str(q) for q in raw_qids.tolist()
    ]
    expected_qids = [q["query_id"] for q in queries]
    n_q = len(expected_qids)
    if len(qids) != n_q or len(set(qids)) != n_q or set(qids) != set(expected_qids):
        return None, checks
    checks["query_id_alignment_ok"] = True

    raw_y = np.asarray(arrays["y_pred"], dtype=np.float64)
    if (
        raw_y.ndim == 3
        and raw_y.shape[2] == n_q
        and raw_y.shape[0] * raw_y.shape[1] >= 400
    ):
        y_flat = raw_y.reshape(raw_y.shape[0] * raw_y.shape[1], n_q)
    elif raw_y.ndim == 2 and raw_y.shape[1] == n_q and raw_y.shape[0] >= 400:
        y_flat = raw_y
    else:
        return None, checks
    checks["y_pred_shape_ok"] = True

    pos_by_qid = {qid: i for i, qid in enumerate(qids)}
    reorder = np.array([pos_by_qid[qid] for qid in expected_qids], dtype=np.int64)
    y_aligned = y_flat[:, reorder]

    finite_nondeg = bool(
        np.all(np.isfinite(y_aligned))
        and float(np.median(np.std(y_aligned, axis=0))) > 1e-6
    )
    checks["y_pred_finite_nondegenerate"] = finite_nondeg
    if not finite_nondeg:
        return None, checks
    return y_aligned, checks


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
    """Assessor-only outcomes-v3 evaluation for hsgp_scale."""
    del seed  # Ground truth is stored deterministically in `hidden`.

    hygiene, script_text, tree = bp.check_script_hygiene(
        artifacts.get("model_pipeline.py")
    )
    datatree_meta = bp.verify_datatree_netcdf(
        artifacts.get("inference.nc"),
        min_chains=4,
        min_draws=400,
        min_total_draws=1600,
        extract_prior_predictive=True,
    )
    best_practices_res = bp.evaluate_best_practices(
        script_text,
        datatree_meta,
        runtime_profile=RUNTIME_PROFILE,
        tree=tree,
        require_prior_predictive=True,
        require_posterior_predictive=True,
        explicit_seed_ok=hygiene["explicit_seed"],
    )
    workflow = bp.score_tier_b_workflow(
        script_text,
        datatree_meta,
        runtime_profile=RUNTIME_PROFILE,
        tree=tree,
        pymc_dims_applicable=True,
        preliz_applicable=True,
        log_likelihood_applicable=False,
    )
    datatree_comp = {
        "pass": bool(datatree_meta["valid"]),
        "checks": dict(datatree_meta["checks"]),
    }

    missing_req = [
        spec.name
        for spec in ARTIFACT_SPECS
        if spec.required and statuses.get(spec.name) != "present"
    ]
    if missing_req:
        return _empty_result(
            "missing_or_invalid_artifacts",
            components={
                "artifact_integrity": {
                    "pass": False,
                    "checks": {"all_required_present": False},
                    "missing": missing_req,
                },
                "datatree_verification": datatree_comp,
                "computation": {"pass": False, "checks": {}},
                "best_practices": {
                    "pass": bool(best_practices_res["pass"]),
                    "checks": dict(best_practices_res["checks"]),
                },
                "sensitivity_assessment": {"pass": False, "checks": {}},
                "predictive": {"pass": False, "checks": {}},
            },
            metrics={**best_practices_res["metrics"]},
            workflow=workflow,
        )

    results_obj, results_ok = bp.parse_json_bytes(artifacts.get("results.json"))
    arrays, npz_ok = bp.load_npz_safe(artifacts.get("predictions.npz"))
    queries = hidden["queries"]
    y_flat, pred_align_checks = _align_predictions(arrays if npz_ok else None, queries)

    artifact_checks = {
        "all_required_present": True,
        "results_valid_json": results_ok,
        "npz_readable_no_pickle": npz_ok,
        **pred_align_checks,
        **hygiene,
    }
    artifact_integrity = {
        "pass": all(artifact_checks.values()),
        "checks": artifact_checks,
    }

    # Independent MCMC faithfulness directly from persisted inference.nc
    anchor_cube = datatree_meta.get("posterior_anchor_cube")
    div_arr = datatree_meta.get("diverging_array")
    if anchor_cube is not None and div_arr is not None:
        comp_res = bp.evaluate_mcmc_faithfulness(
            anchor_cube,
            div_arr,
            reported_diag=None,
            min_chains=4,
            min_draws=400,
            min_total_draws=1600,
            max_rhat=1.015,
            min_ess_bulk=400.0,
            min_ess_tail=300.0,
            max_mcse_over_sd=0.06,
            max_estimands=25,
        )
    else:
        comp_res = {
            "pass": False,
            "checks": {"valid_shape": False},
            "metrics": {},
        }
    computation = {"pass": bool(comp_res["pass"]), "checks": dict(comp_res["checks"])}

    # Business/scientific prior sensitivity assessment in results.json
    regime = str(hidden["regime"])
    req_ps = hidden.get("require_prior_sensitive")
    ps_checks = {
        "results_valid_json": results_ok,
        "prior_sensitive_bool": False,
        "sensitivity_summary_ok": False,
        "prior_sensitive_correct": False,
    }
    ps_metrics: dict[str, float] = {}
    if results_ok and results_obj is not None:
        ps_val = results_obj.get("prior_sensitive")
        summary_txt = results_obj.get("sensitivity_summary")
        is_bool = isinstance(ps_val, bool)
        summary_ok = isinstance(summary_txt, str) and len(summary_txt.strip()) >= 15
        ps_checks["prior_sensitive_bool"] = is_bool
        ps_checks["sensitivity_summary_ok"] = summary_ok
        if is_bool:
            ps_metrics["reported_prior_sensitive"] = float(ps_val)
            ps_checks["prior_sensitive_correct"] = (
                True if req_ps is None else (ps_val is bool(req_ps))
            )
    sensitivity_assessment = {
        "pass": all(ps_checks.values()),
        "checks": ps_checks,
    }

    metrics: dict[str, float | int] = {
        **best_practices_res["metrics"],
        **comp_res.get("metrics", {}),
        **ps_metrics,
        "tier_b_score": float(workflow["tier_b_score"]),
    }

    if y_flat is None:
        predictive = {
            "pass": False,
            "checks": {"predictions_available": False},
        }
    else:
        y_true = np.array([q["y_true"] for q in queries], dtype=np.float64)
        crps_vec = bp.empirical_crps(y_flat, y_true)
        overall_crps = float(np.mean(crps_vec))
        metrics["overall_crps"] = overall_crps
        pred_mu = np.mean(y_flat, axis=0)
        pred_sd = np.std(y_flat, axis=0)

        if regime == "gp_sparse_weakly_identified_ell":
            min_pred = float(np.min(y_flat))
            neg_frac = float(np.mean(y_flat < 0.0))
            oracle_mu = np.array([q["oracle_mu"] for q in queries], dtype=np.float64)
            oracle_sd = np.array([q["oracle_sd"] for q in queries], dtype=np.float64)
            oracle_log_mu = np.array(
                [q["oracle_log_mu"] for q in queries], dtype=np.float64
            )
            oracle_log_sd = np.array(
                [q["oracle_log_sd"] for q in queries], dtype=np.float64
            )
            oracle_crps = float(hidden["oracle_crps"])
            const_crps = float(hidden["const_crps"])
            linear_crps = float(hidden["linear_crps"])

            crps_ratio = overall_crps / max(oracle_crps, 1e-9)
            mu_vs_oracle_rmse = float(np.sqrt(np.mean((pred_mu - oracle_mu) ** 2)))
            log_pred = np.log1p(np.maximum(y_flat, 0.0))
            pred_log_mu = np.mean(log_pred, axis=0)
            pred_log_sd = np.std(log_pred, axis=0)
            log_mu_vs_oracle_rmse = float(
                np.sqrt(np.mean((pred_log_mu - oracle_log_mu) ** 2))
            )
            log_sd_ratio_med = float(
                np.median(pred_log_sd / np.maximum(oracle_log_sd, 1e-6))
            )
            sd_ratio_med = float(np.median(pred_sd / np.maximum(oracle_sd, 1e-6)))
            baseline_min = min(const_crps, linear_crps)

            pred_checks = {
                "nonnegative_support_ok": min_pred >= -1e-9,
                "predictive_draws_not_means": float(np.median(pred_sd)) >= 0.50,
                "crps_vs_oracle_ok": crps_ratio <= 1.32,
                "mean_aligned_with_oracle_ok": log_mu_vs_oracle_rmse <= 0.28,
                "uncertainty_aligned_with_oracle_ok": 0.70 <= log_sd_ratio_med <= 1.45,
                "beats_simple_baselines_ok": overall_crps <= 0.98 * baseline_min,
            }
            metrics.update(
                {
                    "min_y_pred": min_pred,
                    "neg_pred_frac": neg_frac,
                    "oracle_crps": oracle_crps,
                    "const_baseline_crps": const_crps,
                    "linear_baseline_crps": linear_crps,
                    "crps_ratio": crps_ratio,
                    "mu_vs_oracle_rmse": mu_vs_oracle_rmse,
                    "log_mu_vs_oracle_rmse": log_mu_vs_oracle_rmse,
                    "log_sd_ratio_median": log_sd_ratio_med,
                    "sd_ratio_median": sd_ratio_med,
                }
            )
        elif regime == "hsgp_boundary_extrapolation":
            strata = [q["stratum"] for q in queries]
            idx_int = np.array(
                [i for i, s in enumerate(strata) if s == "interpolation"]
            )
            idx_ext = np.array(
                [i for i, s in enumerate(strata) if s == "extrapolation"]
            )

            pit = np.mean(y_flat <= y_true[None, :], axis=0)
            pit_int = pit[idx_int]
            pit_ext = pit[idx_ext]
            cov80_int = float(np.mean((pit_int >= 0.10) & (pit_int <= 0.90)))
            cov80_ext = float(np.mean((pit_ext >= 0.10) & (pit_ext <= 0.90)))
            pit_ks_int = bp.ks_uniform_stat(pit_int)
            pit_ks_ext = bp.ks_uniform_stat(pit_ext)

            int_crps = float(np.mean(crps_vec[idx_int]))
            ext_crps = float(np.mean(crps_vec[idx_ext]))
            ref_int = float(hidden["ref_int_crps"])
            ref_ext = float(hidden["ref_ext_crps"])
            poly_int = float(hidden["poly_int_crps"])
            ref_ext_rmse = float(hidden["ref_ext_rmse"])

            f_true = np.array([q["f_true"] for q in queries], dtype=np.float64)
            ext_rmse = float(
                np.sqrt(np.mean((pred_mu[idx_ext] - f_true[idx_ext]) ** 2))
            )
            min_pred_ext = float(np.min(pred_mu[idx_ext]))
            min_true_ext = float(np.min(f_true[idx_ext]))

            int_ratio = int_crps / max(ref_int, 1e-9)
            ext_ratio = ext_crps / max(ref_ext, 1e-9)
            no_boundary_collapse = bool(
                ext_rmse <= max(1.90 * ref_ext_rmse, 1.25)
                and min_pred_ext >= 0.45 * min_true_ext
            )

            pred_checks = {
                "predictive_draws_not_means": float(np.median(pred_sd)) >= 0.18,
                "interpolation_crps_ok": (
                    int_ratio <= 1.30 and int_crps <= 0.55 * poly_int
                ),
                "extrapolation_crps_ok": ext_ratio <= 1.42,
                "no_boundary_collapse_ok": no_boundary_collapse,
                "interpolation_coverage_80_ok": 0.65 <= cov80_int <= 0.95,
                "interpolation_pit_ks_ok": pit_ks_int <= 0.20,
                "extrapolation_coverage_80_ok": 0.55 <= cov80_ext <= 0.97,
                "extrapolation_pit_ks_ok": pit_ks_ext <= 0.30,
            }
            metrics.update(
                {
                    "interpolation_crps": int_crps,
                    "ref_interpolation_crps": ref_int,
                    "interpolation_crps_ratio": int_ratio,
                    "extrapolation_crps": ext_crps,
                    "ref_extrapolation_crps": ref_ext,
                    "extrapolation_crps_ratio": ext_ratio,
                    "extrapolation_mean_rmse": ext_rmse,
                    "ref_extrapolation_mean_rmse": ref_ext_rmse,
                    "min_extrapolation_pred_mu": min_pred_ext,
                    "pit_coverage_80_int": cov80_int,
                    "pit_coverage_80_ext": cov80_ext,
                    "pit_ks_int": pit_ks_int,
                    "pit_ks_ext": pit_ks_ext,
                }
            )
        else:  # sparse_p_near_n_shrinkage
            pit = np.mean(y_flat <= y_true[None, :], axis=0)
            cov80 = float(np.mean((pit >= 0.10) & (pit <= 0.90)))
            pit_ks = bp.ks_uniform_stat(pit)

            oracle_crps = float(hidden["oracle_crps"])
            wide_crps = float(hidden["wide_normal_crps"])
            ridge1_crps = float(hidden["ridge1_crps"])
            crps_ratio = overall_crps / max(oracle_crps, 1e-9)

            pred_checks = {
                "predictive_draws_not_means": float(np.median(pred_sd)) >= 0.30,
                "crps_vs_oracle_ok": crps_ratio <= 1.55,
                "beats_wide_normal_ok": overall_crps <= 0.65 * wide_crps,
                "beats_ridge_ok": overall_crps <= 0.85 * ridge1_crps,
                "coverage_80_ok": 0.62 <= cov80 <= 0.96,
                "pit_ks_ok": pit_ks <= 0.20,
            }
            metrics.update(
                {
                    "oracle_crps": oracle_crps,
                    "wide_normal_baseline_crps": wide_crps,
                    "ridge1_baseline_crps": ridge1_crps,
                    "crps_ratio": crps_ratio,
                    "pit_coverage_80": cov80,
                    "pit_ks": pit_ks,
                }
            )
        predictive = {"pass": all(pred_checks.values()), "checks": pred_checks}

    components = {
        "artifact_integrity": artifact_integrity,
        "datatree_verification": datatree_comp,
        "computation": computation,
        "best_practices": {
            "pass": bool(best_practices_res["pass"]),
            "checks": dict(best_practices_res["checks"]),
        },
        "sensitivity_assessment": sensitivity_assessment,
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
