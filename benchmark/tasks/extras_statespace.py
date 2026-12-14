"""Outcome family (outcomes-v3): discrete-state marginalization, sequential regime forecasting, and missing-block state-space modeling.

Evaluates genuine Bayesian inference via persisted `output/inference.nc`, independent
MCMC faithfulness on <= 25 posterior anchor estimands, non-prescriptive general
Bayesian best practices, and predictive recovery across three non-forgiving regimes:
  - high_dim_discrete_occupancy_zip:
      200 sites x 4 repeated visits hierarchical occupancy / zero-inflated Poisson
      count panel (200 site-level binary latent states z_i in {0, 1}, ~55%
      structural zeros, site covariates driving both occupancy probability psi_i
      and Poisson count rate lambda_ij, plus visit effort covariate). Held-out
      queries test both visit 5 at existing sites and visit 1 at new sites.
  - hmm_regime_recovery:
      120 sequential observations from a 3-state persistent Gaussian HMM with
      40 held-out next-step queries providing 3-step lag context. Graded with
      oracle-anchored CRPS thresholds, state Brier score, accuracy, and posterior
      state probability alignment vs exact forward-filter oracle.
  - statespace_missing_blocks:
      Monthly 84-month series (2017-01..2023-12) with local linear trend +
      12-month seasonality + two 6-month missing blocks and 12-month future
      forecast (Q=24). Graded on imputation & forecast CRPS vs exact Kalman
      oracle, seasonal-naive, and AR(1) baselines plus 80% coverage.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .. import best_practices as bp
from .. import outcomes

TASK_ID = "extras-statespace-and-marginalization"
TASK_VERSION = "3.1.0"
RUNTIME_PROFILE = "extras"
ASSESSOR_MODULE = "benchmark.tasks.extras_statespace"

REGIMES = (
    "high_dim_discrete_occupancy_zip",
    "hmm_regime_recovery",
    "statespace_missing_blocks",
)

ARTIFACT_SPECS = (
    outcomes.ArtifactSpec(
        "inference.nc", max_bytes=192 << 20, required=True, kind="netcdf"
    ),
    outcomes.ArtifactSpec(
        "predictions.npz", max_bytes=48 << 20, required=True, kind="npz"
    ),
    outcomes.ArtifactSpec(
        "model_pipeline.py", max_bytes=512 << 10, required=True, kind="py"
    ),
)


def _prompt_occupancy() -> str:
    return f"""\
# Hierarchical Count Modeling for Repeated Site Surveys

## Objective

We have repeated survey count data (`y`) collected across 200 sites in
`inputs/train.csv` (see `inputs/DATA_DICTIONARY.md`). Each site was visited
4 times. Some sites are structurally unoccupied and always produce zero counts
across visits, while occupied sites produce counts whose rate depends on site
and visit covariates.

Fit a Bayesian model to `inputs/train.csv` and generate predictive count
distributions for all queries in `inputs/eval_queries.csv`, which include both
an additional visit to previously surveyed sites and initial visits to new sites.

{bp.NEUTRAL_IO_BLOCK}

## Deliverables

Write the following files inside `output/`:

1. `output/inference.nc`: Fitted Bayesian inference object saved as NetCDF.
2. `output/predictions.npz`: NumPy archive (`allow_pickle=False`) containing:
   - `query_ids`: 1D string array of shape `(Q,)` matching every `query_id` in
     `inputs/eval_queries.csv`.
   - `y_pred`: Numeric array of predictive count draws for each query, shaped
     either `(n_samples, Q)` or `(chains, draws, Q)`.
3. `output/model_pipeline.py`: Runnable Python script that reads from `inputs/`
   and produces the outputs in `output/`.
"""


def _prompt_hmm() -> str:
    return f"""\
# Sequential Regime Forecasting

## Objective

We have sequential sensor measurements (`y`) in `inputs/train.csv` from a system
that transitions among 3 distinct persistent operating modes (see
`inputs/DATA_DICTIONARY.md`). Each row in `inputs/eval_queries.csv` provides the
3 consecutive readings immediately preceding an unobserved target step.

Fit a Bayesian model to `inputs/train.csv` and predict both the next-step
measurement distribution and the next-step operating-mode probabilities for
every query in `inputs/eval_queries.csv`.

{bp.NEUTRAL_IO_BLOCK}

## Deliverables

Write the following files inside `output/`:

1. `output/inference.nc`: Fitted Bayesian inference object saved as NetCDF.
2. `output/predictions.npz`: NumPy archive (`allow_pickle=False`) containing:
   - `query_ids`: 1D string array of shape `(Q,)` matching every `query_id` in
     `inputs/eval_queries.csv`.
   - `y_pred`: Float array of predictive draws for `y`, shaped either
     `(n_samples, Q)` or `(chains, draws, Q)`.
   - `state_probs`: 2D float array of shape `(Q, 3)` aligned with `query_ids`,
     giving the predicted probability of each operating mode at the target step,
     ordered by ascending mode emission mean (column 0 lowest, column 1 middle,
     column 2 highest; rows summing to 1).
3. `output/model_pipeline.py`: Runnable Python script that reads from `inputs/`
   and produces the outputs in `output/`.
"""


def _prompt_statespace() -> str:
    return f"""\
# Monthly Time-Series Imputation and Forecasting

## Objective

We have a monthly measurement series (`y`) in `inputs/train.csv` spanning
2017-01 through 2023-12 with two multi-month outage intervals where `y` is
missing (see `inputs/DATA_DICTIONARY.md`).

Fit a Bayesian time-series model to `inputs/train.csv` and generate predictive
distributions for all queries in `inputs/eval_queries.csv`, covering both the
missing historical months and the 12 future months of 2024.

{bp.NEUTRAL_IO_BLOCK}

## Deliverables

Write the following files inside `output/`:

1. `output/inference.nc`: Fitted Bayesian inference object saved as NetCDF.
2. `output/predictions.npz`: NumPy archive (`allow_pickle=False`) containing:
   - `query_ids`: 1D string array of shape `(Q,)` matching every `query_id` in
     `inputs/eval_queries.csv`.
   - `y_pred`: Float array of predictive draws for `y`, shaped either
     `(n_samples, Q)` or `(chains, draws, Q)`.
3. `output/model_pipeline.py`: Runnable Python script that reads from `inputs/`
   and produces the outputs in `output/`.
"""


def _regime_for_seed(seed: int) -> str:
    return REGIMES[(seed & 0xF) % len(REGIMES)]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _fit_poisson_glm_irls(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Simple damped Newton-Raphson / IRLS fit for a plain Poisson log-linear GLM."""
    n, p = X.shape
    beta = np.zeros(p, dtype=np.float64)
    beta[0] = math.log(max(float(np.mean(y)), 0.1))
    ridge = 1e-4 * np.eye(p, dtype=np.float64)
    for _ in range(30):
        eta = np.clip(X @ beta, -12.0, 12.0)
        mu = np.exp(eta)
        grad = X.T @ (y - mu) - 1e-4 * beta
        hess = (X.T * mu) @ X + ridge
        step = np.linalg.solve(hess, grad)
        beta = beta + step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    return beta


def _build_occupancy_zip(
    seed: int, rng: np.random.Generator
) -> tuple[str, dict[str, bytes], dict[str, Any]]:
    n_sites = 200
    n_visits = 4
    n_existing_q = 60
    n_new_q = 60
    n_q = n_existing_q + n_new_q

    gamma0 = float(rng.uniform(-0.42, -0.18))
    gamma = np.array(
        [
            float(rng.uniform(1.15, 1.50)),
            float(rng.uniform(-1.35, -0.95)),
            float(rng.uniform(0.60, 0.95)),
        ],
        dtype=np.float64,
    )
    beta0 = float(rng.uniform(1.80, 2.10))
    beta = np.array(
        [
            float(rng.uniform(-0.55, -0.35)),
            float(rng.uniform(0.32, 0.50)),
            float(rng.uniform(0.25, 0.42)),
        ],
        dtype=np.float64,
    )
    beta_effort = float(rng.uniform(0.30, 0.45))

    # Draw site covariates and occupancy states ensuring ~55% structural zeros
    X_site = np.zeros((n_sites, 3), dtype=np.float64)
    psi_site = np.zeros(n_sites, dtype=np.float64)
    z_site = np.zeros(n_sites, dtype=int)
    for _ in range(40):
        cand_X = np.round(rng.normal(0.0, 1.0, size=(n_sites, 3)), 5)
        cand_psi = _sigmoid(gamma0 + cand_X @ gamma)
        cand_z = rng.binomial(1, cand_psi)
        zero_frac = float(np.mean(cand_z == 0))
        X_site = cand_X
        psi_site = cand_psi
        z_site = cand_z
        if 0.49 <= zero_frac <= 0.61:
            break

    effort_tr = np.round(rng.normal(0.0, 1.0, size=(n_sites, n_visits)), 5)
    log_lam_tr = beta0 + (X_site @ beta)[:, None] + beta_effort * effort_tr
    lam_tr = np.exp(np.clip(log_lam_tr, -6.0, 6.0))
    y_tr = rng.poisson(z_site[:, None] * lam_tr)

    train_rows: list[dict[str, Any]] = []
    X_glm_tr: list[list[float]] = []
    y_glm_tr: list[float] = []
    obs_idx = 0
    for i in range(n_sites):
        sid = f"SITE_{i + 1:03d}"
        for v in range(n_visits):
            obs_idx += 1
            train_rows.append(
                {
                    "obs_id": f"obs_{obs_idx:04d}",
                    "site_id": sid,
                    "visit": v + 1,
                    "x1": float(X_site[i, 0]),
                    "x2": float(X_site[i, 1]),
                    "x3": float(X_site[i, 2]),
                    "effort": float(effort_tr[i, v]),
                    "y": int(y_tr[i, v]),
                }
            )
            X_glm_tr.append(
                [
                    1.0,
                    float(X_site[i, 0]),
                    float(X_site[i, 1]),
                    float(X_site[i, 2]),
                    float(effort_tr[i, v]),
                ]
            )
            y_glm_tr.append(float(y_tr[i, v]))

    # Fit plain Poisson GLM baseline on training counts
    beta_pois = _fit_poisson_glm_irls(
        np.asarray(X_glm_tr, dtype=np.float64), np.asarray(y_glm_tr, dtype=np.float64)
    )

    # Exact site-level posterior occupancy probability P(z_i = 1 | y_{i,1:4}, true params)
    site_sum_y = np.sum(y_tr, axis=1)
    site_sum_lam = np.sum(lam_tr, axis=1)
    p_occ_post = np.ones(n_sites, dtype=np.float64)
    all_zero_mask = site_sum_y == 0
    num = psi_site[all_zero_mask] * np.exp(-site_sum_lam[all_zero_mask])
    den = (1.0 - psi_site[all_zero_mask]) + num
    p_occ_post[all_zero_mask] = num / np.maximum(den, 1e-15)

    # Select 60 existing sites (balanced across zero-total and positive-total sites)
    zero_sites = np.where(site_sum_y == 0)[0]
    pos_sites = np.where(site_sum_y > 0)[0]
    n_ex_zero = min(32, len(zero_sites))
    n_ex_pos = n_existing_q - n_ex_zero
    chosen_existing = np.concatenate(
        [
            rng.choice(zero_sites, size=n_ex_zero, replace=False),
            rng.choice(pos_sites, size=n_ex_pos, replace=False),
        ]
    )

    effort_ex = np.round(rng.normal(0.0, 1.0, size=n_existing_q), 5)
    lam_ex = np.exp(
        np.clip(
            beta0 + X_site[chosen_existing] @ beta + beta_effort * effort_ex, -6.0, 6.0
        )
    )
    y_ex = rng.poisson(z_site[chosen_existing] * lam_ex)

    # Generate 60 brand-new sites
    X_new = np.round(rng.normal(0.0, 1.0, size=(n_new_q, 3)), 5)
    effort_new = np.round(rng.normal(0.0, 1.0, size=n_new_q), 5)
    psi_new = _sigmoid(gamma0 + X_new @ gamma)
    z_new = rng.binomial(1, psi_new)
    lam_new = np.exp(
        np.clip(beta0 + X_new @ beta + beta_effort * effort_new, -6.0, 6.0)
    )
    y_new = rng.poisson(z_new * lam_new)

    raw_queries: list[dict[str, Any]] = []
    for k in range(n_existing_q):
        s_i = int(chosen_existing[k])
        p_or = float(p_occ_post[s_i])
        lam_q = float(lam_ex[k])
        x_vec = X_site[s_i]
        eff_q = float(effort_ex[k])
        pois_lam = float(
            np.exp(
                np.clip(
                    beta_pois @ np.array([1.0, x_vec[0], x_vec[1], x_vec[2], eff_q]),
                    -6.0,
                    6.0,
                )
            )
        )
        raw_queries.append(
            {
                "site_id": f"SITE_{s_i + 1:03d}",
                "visit": n_visits + 1,
                "x1": float(x_vec[0]),
                "x2": float(x_vec[1]),
                "x3": float(x_vec[2]),
                "effort": eff_q,
                "stratum": "existing_site",
                "y_true": int(y_ex[k]),
                "oracle_p_occ": p_or,
                "oracle_lam": lam_q,
                "oracle_p_zero": float((1.0 - p_or) + p_or * math.exp(-lam_q)),
                "obs_zip_p_occ": float(psi_site[s_i]),
                "poisson_lam": pois_lam,
            }
        )
    for k in range(n_new_q):
        p_or = float(psi_new[k])
        lam_q = float(lam_new[k])
        x_vec = X_new[k]
        eff_q = float(effort_new[k])
        pois_lam = float(
            np.exp(
                np.clip(
                    beta_pois @ np.array([1.0, x_vec[0], x_vec[1], x_vec[2], eff_q]),
                    -6.0,
                    6.0,
                )
            )
        )
        raw_queries.append(
            {
                "site_id": f"SITE_{n_sites + k + 1:03d}",
                "visit": 1,
                "x1": float(x_vec[0]),
                "x2": float(x_vec[1]),
                "x3": float(x_vec[2]),
                "effort": eff_q,
                "stratum": "new_site",
                "y_true": int(y_new[k]),
                "oracle_p_occ": p_or,
                "oracle_lam": lam_q,
                "oracle_p_zero": float((1.0 - p_or) + p_or * math.exp(-lam_q)),
                "obs_zip_p_occ": p_or,
                "poisson_lam": pois_lam,
            }
        )

    perm = rng.permutation(n_q)
    public_eval: list[dict[str, Any]] = []
    hidden_queries: list[dict[str, Any]] = []
    for new_pos, old_pos in enumerate(perm):
        q = raw_queries[int(old_pos)]
        qid = f"q_{new_pos + 1:04d}"
        public_eval.append(
            {
                "query_id": qid,
                "site_id": q["site_id"],
                "visit": q["visit"],
                "x1": q["x1"],
                "x2": q["x2"],
                "x3": q["x3"],
                "effort": q["effort"],
            }
        )
        hidden_queries.append({"query_id": qid, **q})

    # Compute exact oracle & baseline CRPS across strata
    eval_rng = np.random.default_rng(np.random.SeedSequence([933001, seed]))
    n_mc = 2000
    y_c = np.array([q["y_true"] for q in hidden_queries], dtype=np.float64)
    idx_ex = np.array(
        [i for i, q in enumerate(hidden_queries) if q["stratum"] == "existing_site"]
    )
    idx_new = np.array(
        [i for i, q in enumerate(hidden_queries) if q["stratum"] == "new_site"]
    )

    p_or_v = np.array([q["oracle_p_occ"] for q in hidden_queries], dtype=np.float64)
    lam_or_v = np.array([q["oracle_lam"] for q in hidden_queries], dtype=np.float64)
    z_or = eval_rng.binomial(1, p_or_v[None, :], size=(n_mc, n_q))
    or_draws = eval_rng.poisson(z_or * lam_or_v[None, :]).astype(np.float64)
    or_crps_v = bp.empirical_crps(or_draws, y_c)

    p_oz_v = np.array([q["obs_zip_p_occ"] for q in hidden_queries], dtype=np.float64)
    z_oz = eval_rng.binomial(1, p_oz_v[None, :], size=(n_mc, n_q))
    oz_draws = eval_rng.poisson(z_oz * lam_or_v[None, :]).astype(np.float64)
    oz_crps_v = bp.empirical_crps(oz_draws, y_c)

    lam_pois_v = np.array([q["poisson_lam"] for q in hidden_queries], dtype=np.float64)
    pois_draws = eval_rng.poisson(
        np.broadcast_to(lam_pois_v[None, :], (n_mc, n_q))
    ).astype(np.float64)
    pois_crps_v = bp.empirical_crps(pois_draws, y_c)

    data_dict = (
        "# Data Dictionary\n\n"
        "## Files in `inputs/`\n\n"
        "- `train.csv`: 800 repeated count surveys across 200 sites "
        "(`SITE_001`..`SITE_200`), with 4 visits per site. Each site has a "
        "persistent latent occupancy status across visits: unoccupied sites "
        "always yield zero counts on every visit, whereas occupied sites yield "
        "positive-rate counts that vary with site covariates and survey effort.\n"
        "- `eval_queries.csv`: 120 held-out survey queries combining 60 visit-5 "
        "queries at previously observed sites (`SITE_001`..`SITE_200`) and 60 "
        "visit-1 queries at newly surveyed sites (`SITE_201`..`SITE_260`).\n\n"
        "## Columns\n\n"
        "- `obs_id` (`train.csv` only): Unique training observation ID.\n"
        "- `query_id` (`eval_queries.csv` only): Unique evaluation query ID.\n"
        "- `site_id`: Site identifier (`SITE_001`..`SITE_260`).\n"
        "- `visit`: Visit index at the site (`1`..`4` in train; `5` for existing "
        "sites and `1` for new sites in eval).\n"
        "- `x1`, `x2`, `x3`: Standardized site-level environmental covariates "
        "(constant across visits to the same site).\n"
        "- `effort`: Standardized visit-level survey effort covariate.\n"
        "- `y` (`train.csv` only): Non-negative integer survey count.\n"
    )

    inputs = {
        "train.csv": bp.csv_bytes(
            ["obs_id", "site_id", "visit", "x1", "x2", "x3", "effort", "y"], train_rows
        ),
        "eval_queries.csv": bp.csv_bytes(
            ["query_id", "site_id", "visit", "x1", "x2", "x3", "effort"], public_eval
        ),
        "DATA_DICTIONARY.md": data_dict.encode("utf-8"),
    }
    hidden: dict[str, Any] = {
        "regime": "high_dim_discrete_occupancy_zip",
        "n_sites": n_sites,
        "n_visits": n_visits,
        "structural_zero_frac": float(np.mean(z_site == 0)),
        "queries": hidden_queries,
        "oracle_overall_crps": float(np.mean(or_crps_v)),
        "oracle_existing_crps": float(np.mean(or_crps_v[idx_ex])),
        "oracle_new_crps": float(np.mean(or_crps_v[idx_new])),
        "poisson_overall_crps": float(np.mean(pois_crps_v)),
        "poisson_existing_crps": float(np.mean(pois_crps_v[idx_ex])),
        "poisson_new_crps": float(np.mean(pois_crps_v[idx_new])),
        "obs_zip_overall_crps": float(np.mean(oz_crps_v)),
        "obs_zip_existing_crps": float(np.mean(oz_crps_v[idx_ex])),
        "true_params": {
            "gamma0": gamma0,
            "gamma": [float(x) for x in gamma],
            "beta0": beta0,
            "beta": [float(x) for x in beta],
            "beta_effort": beta_effort,
        },
    }
    return _prompt_occupancy(), inputs, hidden


def _month_str(t_idx: int, start_year: int = 2017) -> tuple[str, int]:
    year = start_year + (t_idx // 12)
    month = (t_idx % 12) + 1
    return f"{year:04d}-{month:02d}", month


def _kalman_filter_smoother(
    y_obs: np.ndarray,
    F: np.ndarray,
    H: np.ndarray,
    Q: np.ndarray,
    R: float,
    m0: np.ndarray,
    P0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact linear-Gaussian forward filter + RTS smoother with NaN missing support."""
    T = len(y_obs)
    d = len(m0)
    m_pred = np.zeros((T, d), dtype=np.float64)
    P_pred = np.zeros((T, d, d), dtype=np.float64)
    m_filt = np.zeros((T, d), dtype=np.float64)
    P_filt = np.zeros((T, d, d), dtype=np.float64)

    for t in range(T):
        if t == 0:
            mp = m0.copy()
            Pp = P0.copy()
        else:
            mp = F @ m_filt[t - 1]
            Pp = F @ P_filt[t - 1] @ F.T + Q
        m_pred[t] = mp
        P_pred[t] = Pp

        if np.isfinite(y_obs[t]):
            v = float(y_obs[t] - H @ mp)
            S = float(H @ Pp @ H.T + R)
            K = (Pp @ H.T) / S
            mf = mp + K * v
            IKH = np.eye(d) - np.outer(K, H)
            Pf = IKH @ Pp @ IKH.T + R * np.outer(K, K)
        else:
            mf = mp
            Pf = Pp
        m_filt[t] = mf
        P_filt[t] = 0.5 * (Pf + Pf.T)

    m_smooth = m_filt.copy()
    P_smooth = P_filt.copy()
    for t in range(T - 2, -1, -1):
        C = P_filt[t] @ F.T @ np.linalg.inv(P_pred[t + 1] + 1e-10 * np.eye(d))
        m_smooth[t] = m_filt[t] + C @ (m_smooth[t + 1] - m_pred[t + 1])
        Ps = P_filt[t] + C @ (P_smooth[t + 1] - P_pred[t + 1]) @ C.T
        P_smooth[t] = 0.5 * (Ps + Ps.T)

    y_mu = m_smooth @ H
    y_var = np.einsum("i,tij,j->t", H, P_smooth, H) + R
    return y_mu, np.sqrt(np.maximum(y_var, 1e-9))


def _build_statespace_missing_blocks(
    seed: int, rng: np.random.Generator
) -> tuple[str, dict[str, bytes], dict[str, Any]]:
    T_train = 84
    H_fcst = 12
    T_all = T_train + H_fcst

    w1 = 2.0 * math.pi / 12.0
    w2 = 4.0 * math.pi / 12.0
    F = np.zeros((6, 6), dtype=np.float64)
    F[0:2, 0:2] = np.array([[1.0, 1.0], [0.0, 1.0]])
    F[2:4, 2:4] = np.array(
        [[math.cos(w1), math.sin(w1)], [-math.sin(w1), math.cos(w1)]]
    )
    F[4:6, 4:6] = np.array(
        [[math.cos(w2), math.sin(w2)], [-math.sin(w2), math.cos(w2)]]
    )
    H = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=np.float64)

    sigma_level = float(rng.uniform(0.35, 0.55))
    sigma_slope = float(rng.uniform(0.018, 0.032))
    sigma_seas = 0.06
    sigma_obs = float(rng.uniform(1.00, 1.35))
    Q_mat = np.diag(
        [
            sigma_level**2,
            sigma_slope**2,
            sigma_seas**2,
            sigma_seas**2,
            sigma_seas**2,
            sigma_seas**2,
        ]
    )

    level0 = float(rng.uniform(46.0, 54.0))
    slope0 = float(rng.uniform(0.20, 0.30))
    amp1 = float(rng.uniform(5.2, 6.8))
    ph1 = float(rng.uniform(0.0, 2.0 * math.pi))
    amp2 = float(rng.uniform(1.8, 2.6))
    ph2 = float(rng.uniform(0.0, 2.0 * math.pi))

    y_true_all = np.zeros(T_all, dtype=np.float64)
    mu_true = np.zeros(T_all, dtype=np.float64)
    missing_idx: list[int] = []
    missing_set: set[int] = set()
    or_mu = np.zeros(T_all, dtype=np.float64)
    or_sd = np.ones(T_all, dtype=np.float64)

    m0_prior = np.array([50.0, 0.2, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    P0_prior = np.diag([225.0, 4.0, 64.0, 64.0, 25.0, 25.0])
    q_sd = np.sqrt(np.diag(Q_mat))

    def _compute_baselines_and_crps(
        y_all_c: np.ndarray,
        miss_c: list[int],
        miss_set_c: set[int],
        or_mu_c: np.ndarray,
        or_sd_c: np.ndarray,
        trial_rng: np.random.Generator,
    ) -> tuple[dict[str, float], Any, Any]:
        obs_idx_c = np.array(
            [t for t in range(T_train) if t not in miss_set_c], dtype=int
        )
        obs_y_c = y_all_c[obs_idx_c]
        yoy_diffs = [
            y_all_c[t] - y_all_c[t - 12]
            for t in range(12, T_train)
            if (t not in miss_set_c) and ((t - 12) not in miss_set_c)
        ]
        sd_yoy = float(np.std(yoy_diffs, ddof=1)) if len(yoy_diffs) >= 4 else 3.5

        def _snaive(t_q: int) -> tuple[float, float]:
            same_m = [t for t in obs_idx_c if (t % 12) == (t_q % 12)]
            ref_t = (
                max(same_m)
                if t_q >= T_train
                else min(same_m, key=lambda t: abs(t - t_q))
            )
            years_gap = max(1.0, abs(t_q - ref_t) / 12.0)
            return float(y_all_c[ref_t]), sd_yoy * math.sqrt(years_gap)

        y_interp = np.interp(np.arange(T_train), obs_idx_c, obs_y_c)
        X_ar = np.column_stack([np.ones(T_train - 1), y_interp[:-1]])
        ar_coef, *_ = np.linalg.lstsq(X_ar, y_interp[1:], rcond=None)
        c_ar = float(ar_coef[0])
        phi_ar = float(np.clip(ar_coef[1], -0.95, 0.98))
        resid_ar = y_interp[1:] - (c_ar + phi_ar * y_interp[:-1])
        s_ar = float(np.std(resid_ar, ddof=2))

        def _ar1(t_q: int) -> tuple[float, float]:
            if t_q < T_train:
                dist = int(np.min(np.abs(obs_idx_c - t_q)))
                return float(y_interp[t_q]), max(s_ar * math.sqrt(max(dist, 1)), 0.5)
            h = t_q - (T_train - 1)
            val = float(y_interp[-1])
            var = 0.0
            for step in range(h):
                val = c_ar + phi_ar * val
                var += (phi_ar ** (2 * step)) * (s_ar**2)
            return val, math.sqrt(max(var, 0.25))

        q_t = miss_c + list(range(T_train, T_all))
        y_q = y_all_c[q_t]
        n_q_c = len(q_t)
        idx_i = np.arange(len(miss_c))
        idx_f = np.arange(len(miss_c), n_q_c)
        eps = trial_rng.normal(0.0, 1.0, size=(1200, n_q_c))

        or_m = or_mu_c[q_t]
        or_s = or_sd_c[q_t]
        sn_pairs = [_snaive(t) for t in q_t]
        sn_m = np.array([p[0] for p in sn_pairs], dtype=np.float64)
        sn_s = np.array([p[1] for p in sn_pairs], dtype=np.float64)
        ar_pairs = [_ar1(t) for t in q_t]
        ar_m = np.array([p[0] for p in ar_pairs], dtype=np.float64)
        ar_s = np.array([p[1] for p in ar_pairs], dtype=np.float64)

        or_cv = bp.empirical_crps(or_m[None, :] + eps * or_s[None, :], y_q)
        sn_cv = bp.empirical_crps(sn_m[None, :] + eps * sn_s[None, :], y_q)
        ar_cv = bp.empirical_crps(ar_m[None, :] + eps * ar_s[None, :], y_q)
        stats = {
            "or_imp": float(np.mean(or_cv[idx_i])),
            "or_fcst": float(np.mean(or_cv[idx_f])),
            "sn_imp": float(np.mean(sn_cv[idx_i])),
            "sn_fcst": float(np.mean(sn_cv[idx_f])),
            "ar_imp": float(np.mean(ar_cv[idx_i])),
            "ar_fcst": float(np.mean(ar_cv[idx_f])),
        }
        return stats, _snaive, _ar1

    snaive_fn = None
    ar1_fn = None
    trial_rng = np.random.default_rng(np.random.SeedSequence([933003, seed]))
    for _ in range(60):
        cand_x = np.zeros((T_all, 6), dtype=np.float64)
        cand_x[0] = np.array(
            [
                level0,
                slope0,
                amp1 * math.cos(ph1),
                amp1 * math.sin(ph1),
                amp2 * math.cos(ph2),
                amp2 * math.sin(ph2),
            ],
            dtype=np.float64,
        )
        for t in range(1, T_all):
            cand_x[t] = F @ cand_x[t - 1] + rng.normal(0.0, q_sd)
        cand_mu = cand_x @ H
        cand_y = np.round(cand_mu + rng.normal(0.0, sigma_obs, size=T_all), 4)

        b1_cand = int(rng.integers(18, 25))
        b2_cand = int(rng.integers(52, 60))
        miss_cand = sorted(
            list(range(b1_cand, b1_cand + 6)) + list(range(b2_cand, b2_cand + 6))
        )
        miss_set_cand = set(miss_cand)
        y_masked = np.full(T_all, np.nan, dtype=np.float64)
        for t in range(T_train):
            if t not in miss_set_cand:
                y_masked[t] = cand_y[t]
        cand_or_mu, cand_or_sd = _kalman_filter_smoother(
            y_masked, F, H, Q_mat, sigma_obs**2, m0_prior, P0_prior
        )
        q_idx_cand = np.array(miss_cand + list(range(T_train, T_all)), dtype=int)
        z_abs = np.abs(
            (cand_y[q_idx_cand] - cand_or_mu[q_idx_cand]) / cand_or_sd[q_idx_cand]
        )
        or_cov80 = float(np.mean(z_abs <= 1.28155))
        stats_c, sn_c, ar_c = _compute_baselines_and_crps(
            cand_y, miss_cand, miss_set_cand, cand_or_mu, cand_or_sd, trial_rng
        )
        mu_true = cand_mu
        y_true_all = cand_y
        missing_idx = miss_cand
        missing_set = miss_set_cand
        or_mu = cand_or_mu
        or_sd = cand_or_sd
        snaive_fn = sn_c
        ar1_fn = ar_c
        best_imp = min(stats_c["sn_imp"], stats_c["ar_imp"])
        best_fcst = min(stats_c["sn_fcst"], stats_c["ar_fcst"])
        if (
            0.66 <= or_cov80 <= 0.92
            and float(np.min(cand_y)) >= 20.0
            and float(np.max(cand_y)) <= 120.0
            and stats_c["or_imp"] <= 0.72 * best_imp
            and stats_c["or_fcst"] <= 0.75 * best_fcst
        ):
            break

    assert snaive_fn is not None and ar1_fn is not None
    train_rows: list[dict[str, Any]] = []
    for t in range(T_train):
        dstr, m_num = _month_str(t)
        train_rows.append(
            {
                "obs_id": f"obs_{t + 1:04d}",
                "t_idx": t,
                "date": dstr,
                "month": m_num,
                "y": "" if t in missing_set else float(y_true_all[t]),
            }
        )

    query_t_list = missing_idx + list(range(T_train, T_all))
    n_q = len(query_t_list)
    perm = rng.permutation(n_q)

    public_eval: list[dict[str, Any]] = []
    hidden_queries: list[dict[str, Any]] = []
    for new_pos, old_pos in enumerate(perm):
        t_q = int(query_t_list[int(old_pos)])
        qid = f"q_{new_pos + 1:04d}"
        dstr, m_num = _month_str(t_q)
        stratum = "imputation" if t_q < T_train else "forecast"
        sn_mu, sn_sd = snaive_fn(t_q)
        ar_mu, ar_sd = ar1_fn(t_q)
        public_eval.append(
            {"query_id": qid, "t_idx": t_q, "date": dstr, "month": m_num}
        )
        hidden_queries.append(
            {
                "query_id": qid,
                "t_idx": t_q,
                "stratum": stratum,
                "y_true": float(y_true_all[t_q]),
                "mu_true": float(mu_true[t_q]),
                "oracle_mu": float(or_mu[t_q]),
                "oracle_sd": float(or_sd[t_q]),
                "snaive_mu": sn_mu,
                "snaive_sd": sn_sd,
                "ar1_mu": ar_mu,
                "ar1_sd": ar_sd,
            }
        )

    eval_rng = np.random.default_rng(np.random.SeedSequence([922001, seed]))
    n_mc = 2000
    y_c = np.array([q["y_true"] for q in hidden_queries], dtype=np.float64)
    strata = [q["stratum"] for q in hidden_queries]
    idx_imp = np.array([i for i, s in enumerate(strata) if s == "imputation"])
    idx_fcst = np.array([i for i, s in enumerate(strata) if s == "forecast"])

    def _mc_crps(mu_key: str, sd_key: str) -> tuple[float, float, float]:
        m_v = np.array([q[mu_key] for q in hidden_queries], dtype=np.float64)
        s_v = np.array([q[sd_key] for q in hidden_queries], dtype=np.float64)
        draws = (
            m_v[None, :] + eval_rng.normal(0.0, 1.0, size=(n_mc, n_q)) * s_v[None, :]
        )
        cv = bp.empirical_crps(draws, y_c)
        return (
            float(np.mean(cv)),
            float(np.mean(cv[idx_imp])),
            float(np.mean(cv[idx_fcst])),
        )

    or_all, or_imp, or_fcst = _mc_crps("oracle_mu", "oracle_sd")
    sn_all, sn_imp, sn_fcst = _mc_crps("snaive_mu", "snaive_sd")
    ar_all, ar_imp, ar_fcst = _mc_crps("ar1_mu", "ar1_sd")

    data_dict = (
        "# Data Dictionary\n\n"
        "## Files in `inputs/`\n\n"
        "- `train.csv`: 84 monthly records (`2017-01` through `2023-12`, `t_idx = 0..83`). "
        "Two 6-month intervals have missing (blank) `y` entries.\n"
        "- `eval_queries.csv`: 24 evaluation months covering both the 12 missing historical "
        "months (`t_idx < 84`) and the 12 future months (`2024-01`..`2024-12`, `t_idx = 84..95`).\n\n"
        "## Columns\n\n"
        "- `obs_id` (`train.csv` only): Unique monthly row identifier.\n"
        "- `query_id` (`eval_queries.csv` only): Unique evaluation query identifier.\n"
        "- `t_idx`: Integer monthly time index (`0` = `2017-01`, `95` = `2024-12`).\n"
        "- `date`: Year-month string (`YYYY-MM`).\n"
        "- `month`: Calendar month integer (`1`..`12`).\n"
        "- `y` (`train.csv` only): Continuous monthly measurement (blank when unobserved).\n"
    )

    inputs = {
        "train.csv": bp.csv_bytes(
            ["obs_id", "t_idx", "date", "month", "y"], train_rows
        ),
        "eval_queries.csv": bp.csv_bytes(
            ["query_id", "t_idx", "date", "month"], public_eval
        ),
        "DATA_DICTIONARY.md": data_dict.encode("utf-8"),
    }
    hidden: dict[str, Any] = {
        "regime": "statespace_missing_blocks",
        "n_train_rows": T_train,
        "n_train_observed": T_train - len(missing_idx),
        "queries": hidden_queries,
        "oracle_overall_crps": or_all,
        "oracle_imp_crps": or_imp,
        "oracle_fcst_crps": or_fcst,
        "snaive_overall_crps": sn_all,
        "snaive_imp_crps": sn_imp,
        "snaive_fcst_crps": sn_fcst,
        "ar1_overall_crps": ar_all,
        "ar1_imp_crps": ar_imp,
        "ar1_fcst_crps": ar_fcst,
    }
    return _prompt_statespace(), inputs, hidden


def _stationary_distribution(P: np.ndarray) -> np.ndarray:
    """Compute exact stationary distribution pi satisfying pi @ P = pi."""
    vals, vecs = np.linalg.eig(P.T)
    idx = int(np.argmin(np.abs(vals - 1.0)))
    pi = np.real(vecs[:, idx])
    pi = np.abs(pi)
    return pi / np.sum(pi)


def _forward_next_step_probs(
    lags: np.ndarray,
    mu_states: np.ndarray,
    sigma: float,
    P: np.ndarray,
    pi0: np.ndarray,
) -> np.ndarray:
    """Exact forward filter on observed lags followed by one-step transition @ P."""
    log_p = np.log(np.clip(pi0, 1e-12, 1.0))
    log_P = np.log(np.clip(P, 1e-12, 1.0))
    log_alpha = log_p.copy()
    for step, y_val in enumerate(lags):
        log_emit = -0.5 * ((y_val - mu_states) / sigma) ** 2 - math.log(
            sigma * math.sqrt(2.0 * math.pi)
        )
        if step == 0:
            log_alpha = log_p + log_emit
        else:
            mat = log_alpha[:, None] + log_P
            m = np.max(mat, axis=0)
            log_alpha = m + np.log(np.sum(np.exp(mat - m[None, :]), axis=0)) + log_emit
        log_alpha = log_alpha - float(np.max(log_alpha))
        log_alpha = log_alpha - math.log(float(np.sum(np.exp(log_alpha))))
    alpha = np.exp(log_alpha)
    alpha = alpha / np.sum(alpha)
    next_p = alpha @ P
    return next_p / np.sum(next_p)


def _build_hmm_regime_recovery(
    seed: int, rng: np.random.Generator
) -> tuple[str, dict[str, bytes], dict[str, Any]]:
    T_train = 120
    n_eval = 40
    K = 3

    mu_states = np.array(
        [
            float(rng.uniform(-3.25, -2.75)),
            float(rng.uniform(-0.20, 0.20)),
            float(rng.uniform(2.95, 3.45)),
        ],
        dtype=np.float64,
    )
    sigma_true = float(rng.uniform(0.60, 0.70))

    P = np.zeros((K, K), dtype=np.float64)
    for i in range(K):
        stay = float(rng.uniform(0.82, 0.88))
        rem = 1.0 - stay
        split = float(rng.uniform(0.35, 0.65))
        others = [j for j in range(K) if j != i]
        P[i, i] = stay
        P[i, others[0]] = rem * split
        P[i, others[1]] = rem * (1.0 - split)
    pi_stat = _stationary_distribution(P)

    # Sample contiguous training sequence ensuring all 3 states are well represented
    s_tr = np.zeros(T_train, dtype=int)
    for _ in range(120):
        cand_s = np.zeros(T_train, dtype=int)
        cand_s[0] = int(rng.choice(K, p=pi_stat))
        for t in range(1, T_train):
            cand_s[t] = int(rng.choice(K, p=P[cand_s[t - 1]]))
        counts = np.bincount(cand_s, minlength=K)
        if int(np.min(counts)) >= 18:
            s_tr = cand_s
            break
    y_tr = np.round(mu_states[s_tr] + rng.normal(0.0, sigma_true, size=T_train), 4)

    # Sample 40 independent 4-step evaluation snippets with clean separation between
    # exact forward-filter oracle and static mixture baseline.
    lags_ev = np.zeros((n_eval, 3), dtype=np.float64)
    s_ev = np.zeros(n_eval, dtype=int)
    y_ev = np.zeros(n_eval, dtype=np.float64)
    trial_rng = np.random.default_rng(np.random.SeedSequence([933002, seed]))
    for _ in range(120):
        cand_lags = np.zeros((n_eval, 3), dtype=np.float64)
        cand_s_prev = np.zeros(n_eval, dtype=int)
        cand_s_tgt = np.zeros(n_eval, dtype=int)
        cand_y_tgt = np.zeros(n_eval, dtype=np.float64)
        for q in range(n_eval):
            seq_s = np.zeros(4, dtype=int)
            seq_s[0] = int(rng.choice(K, p=pi_stat))
            for step in range(1, 4):
                seq_s[step] = int(rng.choice(K, p=P[seq_s[step - 1]]))
            seq_y = np.round(mu_states[seq_s] + rng.normal(0.0, sigma_true, size=4), 4)
            cand_lags[q] = seq_y[:3]
            cand_s_prev[q] = seq_s[2]
            cand_s_tgt[q] = seq_s[3]
            cand_y_tgt[q] = seq_y[3]
        n_switch = int(np.sum(cand_s_tgt != cand_s_prev))
        state_counts = np.bincount(cand_s_tgt, minlength=K)
        if not (3 <= n_switch <= 10 and int(np.min(state_counts)) >= 6):
            continue
        cand_or_p = np.array(
            [
                _forward_next_step_probs(
                    cand_lags[q], mu_states, sigma_true, P, pi_stat
                )
                for q in range(n_eval)
            ],
            dtype=np.float64,
        )
        one_hot_c = np.eye(K, dtype=np.float64)[cand_s_tgt]
        or_brier_c = float(np.mean(np.sum((cand_or_p - one_hot_c) ** 2, axis=1)))
        st_brier_c = float(np.mean(np.sum((pi_stat[None, :] - one_hot_c) ** 2, axis=1)))
        or_draws_c = np.zeros((800, n_eval), dtype=np.float64)
        st_draws_c = np.zeros((800, n_eval), dtype=np.float64)
        for q in range(n_eval):
            st_o = trial_rng.choice(K, size=800, p=cand_or_p[q])
            or_draws_c[:, q] = mu_states[st_o] + trial_rng.normal(
                0.0, sigma_true, size=800
            )
            st_s = trial_rng.choice(K, size=800, p=pi_stat)
            st_draws_c[:, q] = mu_states[st_s] + trial_rng.normal(
                0.0, sigma_true, size=800
            )
        or_crps_c = float(np.mean(bp.empirical_crps(or_draws_c, cand_y_tgt)))
        st_crps_c = float(np.mean(bp.empirical_crps(st_draws_c, cand_y_tgt)))
        pit_c = np.mean(or_draws_c <= cand_y_tgt[None, :], axis=0)
        cov80_c = float(np.mean((pit_c >= 0.10) & (pit_c <= 0.90)))
        lags_ev = cand_lags
        s_ev = cand_s_tgt
        y_ev = cand_y_tgt
        if (
            or_crps_c <= 0.72 * st_crps_c
            and or_brier_c <= 0.55 * st_brier_c
            and 0.675 <= cov80_c <= 0.925
        ):
            break

    train_rows = [
        {"obs_id": f"obs_{t + 1:04d}", "t_idx": t, "y": float(y_tr[t])}
        for t in range(T_train)
    ]

    perm = rng.permutation(n_eval)
    public_eval: list[dict[str, Any]] = []
    hidden_queries: list[dict[str, Any]] = []
    oracle_probs = np.zeros((n_eval, K), dtype=np.float64)

    for new_pos, old_idx in enumerate(perm):
        i = int(old_idx)
        qid = f"q_{new_pos + 1:04d}"
        p_or = _forward_next_step_probs(lags_ev[i], mu_states, sigma_true, P, pi_stat)
        oracle_probs[new_pos] = p_or
        public_eval.append(
            {
                "query_id": qid,
                "y_lag3": float(lags_ev[i, 0]),
                "y_lag2": float(lags_ev[i, 1]),
                "y_lag1": float(lags_ev[i, 2]),
            }
        )
        hidden_queries.append(
            {
                "query_id": qid,
                "stratum": "next_step",
                "true_state": int(s_ev[i]),
                "y_true": float(y_ev[i]),
                "oracle_mu": float(p_or @ mu_states),
                "oracle_state_probs": [float(x) for x in p_or],
            }
        )

    eval_rng = np.random.default_rng(np.random.SeedSequence([922002, seed]))
    n_mc = 2000
    y_c = np.array([q["y_true"] for q in hidden_queries], dtype=np.float64)
    s_c = np.array([q["true_state"] for q in hidden_queries], dtype=int)
    one_hot = np.eye(K, dtype=np.float64)[s_c]

    or_draws = np.zeros((n_mc, n_eval), dtype=np.float64)
    for q in range(n_eval):
        st = eval_rng.choice(K, size=n_mc, p=oracle_probs[q])
        or_draws[:, q] = mu_states[st] + eval_rng.normal(0.0, sigma_true, size=n_mc)
    oracle_crps = float(np.mean(bp.empirical_crps(or_draws, y_c)))
    oracle_brier = float(np.mean(np.sum((oracle_probs - one_hot) ** 2, axis=1)))
    oracle_acc = float(np.mean(np.argmax(oracle_probs, axis=1) == s_c))

    static_probs = np.broadcast_to(pi_stat[None, :], (n_eval, K))
    st_draws = np.zeros((n_mc, n_eval), dtype=np.float64)
    for q in range(n_eval):
        st = eval_rng.choice(K, size=n_mc, p=pi_stat)
        st_draws[:, q] = mu_states[st] + eval_rng.normal(0.0, sigma_true, size=n_mc)
    static_crps = float(np.mean(bp.empirical_crps(st_draws, y_c)))
    static_brier = float(np.mean(np.sum((static_probs - one_hot) ** 2, axis=1)))

    data_dict = (
        "# Data Dictionary\n\n"
        "## Files in `inputs/`\n\n"
        "- `train.csv`: 120 consecutive sequential sensor observations (`t_idx = 0..119`) "
        "from a system that transitions among 3 persistent discrete operating modes with "
        "distinct emission levels.\n"
        "- `eval_queries.csv`: 40 held-out next-step evaluation queries. Each row provides "
        "the 3 consecutive observed readings immediately preceding an unobserved target "
        "step `t` (`y_lag3 = y_{t-3}`, `y_lag2 = y_{t-2}`, `y_lag1 = y_{t-1}`).\n\n"
        "## Columns\n\n"
        "- `obs_id` (`train.csv` only): Unique training observation identifier.\n"
        "- `t_idx` (`train.csv` only): Sequential integer time index (`0`..`119`).\n"
        "- `y` (`train.csv` only): Continuous sensor reading.\n"
        "- `query_id` (`eval_queries.csv` only): Unique evaluation query identifier.\n"
        "- `y_lag3`, `y_lag2`, `y_lag1` (`eval_queries.csv` only): The 3 consecutive "
        "observed readings immediately prior to the target step `t`.\n"
    )

    inputs = {
        "train.csv": bp.csv_bytes(["obs_id", "t_idx", "y"], train_rows),
        "eval_queries.csv": bp.csv_bytes(
            ["query_id", "y_lag3", "y_lag2", "y_lag1"], public_eval
        ),
        "DATA_DICTIONARY.md": data_dict.encode("utf-8"),
    }
    hidden: dict[str, Any] = {
        "regime": "hmm_regime_recovery",
        "n_train_rows": T_train,
        "n_train_observed": T_train,
        "queries": hidden_queries,
        "oracle_crps": oracle_crps,
        "oracle_brier": oracle_brier,
        "oracle_acc": oracle_acc,
        "static_crps": static_crps,
        "static_brier": static_brier,
        "true_params": {
            "mu_states": [float(x) for x in mu_states],
            "sigma": sigma_true,
            "P": P.tolist(),
            "pi_stat": pi_stat.tolist(),
        },
    }
    return _prompt_hmm(), inputs, hidden


def build_case(seed: int) -> outcomes.OutcomeCase:
    """Generate one deterministic structured/sequential outcome case for `seed`."""
    regime = _regime_for_seed(seed)
    rng = np.random.default_rng(np.random.SeedSequence([2026121202, seed]))

    if regime == "high_dim_discrete_occupancy_zip":
        prompt, inputs, hidden = _build_occupancy_zip(seed, rng)
    elif regime == "hmm_regime_recovery":
        prompt, inputs, hidden = _build_hmm_regime_recovery(seed, rng)
    else:
        prompt, inputs, hidden = _build_statespace_missing_blocks(seed, rng)

    return outcomes.OutcomeCase(
        task_id=TASK_ID,
        task_version=TASK_VERSION,
        regime=regime,
        runtime_profile=RUNTIME_PROFILE,
        prompt=prompt,
        inputs=inputs,
        artifact_specs=ARTIFACT_SPECS,
        hidden=hidden,
        assessor_module=ASSESSOR_MODULE,
    )


def _extract_predictions(
    arrays: dict[str, np.ndarray],
    queries: list[dict[str, Any]],
    *,
    require_state_probs: bool = False,
) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, bool]]:
    """Align `predictions.npz` by `query_ids` and accept (S, Q) or (C, D, Q) `y_pred`."""
    checks = {
        "required_npz_keys_present": False,
        "query_id_alignment_ok": False,
        "array_shapes_ok": False,
        "finite_draws_ok": False,
        "state_probs_valid_simplex": not require_state_probs,
    }
    req = {"query_ids", "y_pred"}
    if require_state_probs:
        req.add("state_probs")
    if not req <= set(arrays):
        return None, None, checks
    checks["required_npz_keys_present"] = True

    raw_qids = arrays["query_ids"]
    if raw_qids.ndim != 1 or raw_qids.dtype.kind not in {"U", "S"}:
        return None, None, checks
    qid_list = [
        q.decode("utf-8") if isinstance(q, bytes) else str(q) for q in raw_qids.tolist()
    ]
    expected_qids = [q["query_id"] for q in queries]
    n_q = len(expected_qids)
    qids_ok = (
        len(qid_list) == n_q
        and len(set(qid_list)) == n_q
        and set(qid_list) == set(expected_qids)
    )
    checks["query_id_alignment_ok"] = qids_ok
    if not qids_ok:
        return None, None, checks

    pos_by_qid = {qid: i for i, qid in enumerate(qid_list)}
    reorder = np.array([pos_by_qid[qid] for qid in expected_qids], dtype=np.int64)

    raw_y = arrays["y_pred"]
    if raw_y.ndim == 2 and raw_y.shape[1] == n_q and raw_y.shape[0] >= 400:
        y_flat = np.asarray(raw_y[:, reorder], dtype=np.float64)
        shapes_ok = True
    elif (
        raw_y.ndim == 3
        and raw_y.shape[2] == n_q
        and raw_y.shape[0] >= 1
        and raw_y.shape[1] >= 1
        and raw_y.shape[0] * raw_y.shape[1] >= 400
    ):
        y_flat = np.asarray(raw_y[:, :, reorder], dtype=np.float64).reshape(-1, n_q)
        shapes_ok = True
    else:
        y_flat = None
        shapes_ok = False

    state_probs: np.ndarray | None = None
    if require_state_probs:
        raw_sp = arrays["state_probs"]
        if raw_sp.ndim == 2 and raw_sp.shape == (n_q, 3):
            state_probs = np.asarray(raw_sp[reorder, :], dtype=np.float64)
        else:
            shapes_ok = False

    checks["array_shapes_ok"] = shapes_ok
    if not shapes_ok or y_flat is None:
        return None, None, checks

    finite_ok = bool(np.all(np.isfinite(y_flat)))
    checks["finite_draws_ok"] = finite_ok
    if require_state_probs:
        assert state_probs is not None
        row_sums = np.sum(state_probs, axis=1)
        sp_ok = bool(
            np.all(np.isfinite(state_probs))
            and np.all(state_probs >= -1e-6)
            and np.all(state_probs <= 1.0 + 1e-6)
            and np.max(np.abs(row_sums - 1.0)) <= 1e-3
        )
        checks["state_probs_valid_simplex"] = sp_ok
        if not sp_ok:
            return None, None, checks
    if not finite_ok:
        return None, None, checks
    return y_flat, state_probs, checks


def evaluate(
    artifacts: dict[str, bytes],
    statuses: dict[str, str],
    hidden: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Assessor-only outcomes-v3 evaluation for `extras-statespace-and-marginalization`."""
    regime = str(hidden["regime"])
    queries = hidden["queries"]

    hygiene, script_text, tree = bp.check_script_hygiene(
        artifacts.get("model_pipeline.py"),
        required_libraries=("pymc",),
    )
    datatree_meta = bp.verify_datatree_netcdf(
        artifacts.get("inference.nc"),
        min_chains=4,
        min_draws=400,
        min_total_draws=1600,
        extract_prior_predictive=True,
    )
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
            "checks": {
                "valid_shape": False,
                "divergences_zero": False,
                "rhat_ok": False,
                "ess_bulk_ok": False,
                "ess_tail_ok": False,
                "mcse_ok": False,
                "reported_consistent": True,
            },
            "metrics": {},
        }

    bp_res = bp.evaluate_best_practices(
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
        preliz_applicable=False,
        log_likelihood_applicable=False,
    )

    missing_req = [
        spec.name
        for spec in ARTIFACT_SPECS
        if spec.required and statuses.get(spec.name) != "present"
    ]
    arrays, npz_ok = bp.load_npz_safe(artifacts.get("predictions.npz"))
    if arrays is not None and npz_ok:
        y_flat, state_probs, pred_struct = _extract_predictions(
            arrays,
            queries,
            require_state_probs=(regime == "hmm_regime_recovery"),
        )
    else:
        y_flat, state_probs = None, None
        pred_struct = {
            "required_npz_keys_present": False,
            "query_id_alignment_ok": False,
            "array_shapes_ok": False,
            "finite_draws_ok": False,
            "state_probs_valid_simplex": regime != "hmm_regime_recovery",
        }

    artifact_checks = {
        "all_required_present": len(missing_req) == 0,
        "npz_readable_no_pickle": npz_ok,
        **pred_struct,
        **hygiene,
    }
    artifact_integrity = {
        "pass": all(artifact_checks.values()),
        "checks": artifact_checks,
    }
    datatree_comp = {
        "pass": bool(datatree_meta["valid"]),
        "checks": dict(datatree_meta["checks"]),
    }
    computation = {
        "pass": bool(comp_res["pass"]),
        "checks": dict(comp_res["checks"]),
    }
    best_practices = {
        "pass": bool(bp_res["pass"]),
        "checks": dict(bp_res["checks"]),
    }

    metrics: dict[str, float | int] = {
        **comp_res.get("metrics", {}),
        **bp_res.get("metrics", {}),
        "tier_b_score": float(workflow["tier_b_score"]),
    }

    if y_flat is None:
        predictive = {"pass": False, "checks": dict(pred_struct)}
    else:
        y_true = np.array([q["y_true"] for q in queries], dtype=np.float64)
        crps_vec = bp.empirical_crps(y_flat, y_true)
        overall_crps = float(np.mean(crps_vec))

        if regime == "high_dim_discrete_occupancy_zip":
            # Randomized PIT is exact Uniform(0, 1) for discrete count distributions.
            pit_rng = np.random.default_rng(np.random.SeedSequence([933999, seed]))
            lo_cdf = np.mean(y_flat < (y_true[None, :] - 1e-9), axis=0)
            hi_cdf = np.mean(y_flat <= (y_true[None, :] + 1e-9), axis=0)
            pit = lo_cdf + pit_rng.random(len(y_true)) * np.maximum(
                hi_cdf - lo_cdf, 0.0
            )
            cov80 = float(np.mean((pit >= 0.10) & (pit <= 0.90)))
            cov90 = float(np.mean((pit >= 0.05) & (pit <= 0.95)))
            pit_ks = bp.ks_uniform_stat(pit)

            strata = [q["stratum"] for q in queries]
            idx_ex = np.array([i for i, s in enumerate(strata) if s == "existing_site"])
            idx_new = np.array([i for i, s in enumerate(strata) if s == "new_site"])
            ex_crps = float(np.mean(crps_vec[idx_ex]))
            new_crps = float(np.mean(crps_vec[idx_new]))

            or_all = float(hidden["oracle_overall_crps"])
            or_ex = float(hidden["oracle_existing_crps"])
            or_new = float(hidden["oracle_new_crps"])
            pois_all = float(hidden["poisson_overall_crps"])
            pois_new = float(hidden["poisson_new_crps"])
            oz_ex = float(hidden["obs_zip_existing_crps"])

            p0_pred = np.mean(y_flat < 0.5, axis=0)
            p0_oracle = np.array(
                [q["oracle_p_zero"] for q in queries], dtype=np.float64
            )
            zero_prob_mae = float(np.mean(np.abs(p0_pred - p0_oracle)))

            pred_checks = {
                "nonnegative_counts_ok": float(np.min(y_flat)) >= -0.5,
                "predictive_spread_ok": float(np.quantile(np.std(y_flat, axis=0), 0.75))
                >= 0.50,
                "overall_crps_vs_oracle_ok": overall_crps
                <= max(or_all * 1.25, or_all + 0.12),
                "beats_poisson_baseline_ok": overall_crps <= 0.75 * pois_all,
                "existing_site_crps_ok": (
                    ex_crps <= max(or_ex * 1.35, or_ex + 0.12)
                    and ex_crps <= 0.75 * oz_ex
                ),
                "new_site_crps_ok": new_crps <= max(or_new * 1.25, or_new + 0.15),
                "zero_prob_calibration_ok": zero_prob_mae <= 0.12,
                "coverage_80_ok": 0.65 <= cov80 <= 0.94,
                "pit_ks_ok": pit_ks <= 0.18,
            }
            metrics.update(
                {
                    "overall_crps": overall_crps,
                    "oracle_crps": or_all,
                    "poisson_baseline_crps": pois_all,
                    "existing_site_crps": ex_crps,
                    "oracle_existing_crps": or_ex,
                    "obs_zip_existing_crps": oz_ex,
                    "new_site_crps": new_crps,
                    "oracle_new_crps": or_new,
                    "poisson_new_crps": pois_new,
                    "zero_prob_mae": zero_prob_mae,
                    "pit_coverage_80": cov80,
                    "pit_coverage_90": cov90,
                    "pit_ks": pit_ks,
                }
            )
        elif regime == "hmm_regime_recovery":
            assert state_probs is not None
            pit = np.mean(y_flat <= y_true[None, :], axis=0)
            cov80 = float(np.mean((pit >= 0.10) & (pit <= 0.90)))
            cov90 = float(np.mean((pit >= 0.05) & (pit <= 0.95)))
            pit_ks = bp.ks_uniform_stat(pit)

            true_states = np.array([q["true_state"] for q in queries], dtype=int)
            oracle_sp = np.array(
                [q["oracle_state_probs"] for q in queries], dtype=np.float64
            )
            one_hot = np.eye(3, dtype=np.float64)[true_states]

            brier = float(np.mean(np.sum((state_probs - one_hot) ** 2, axis=1)))
            acc = float(np.mean(np.argmax(state_probs, axis=1) == true_states))
            mean_l1_vs_oracle = float(
                np.mean(np.sum(np.abs(state_probs - oracle_sp), axis=1))
            )

            oracle_crps = float(hidden["oracle_crps"])
            static_crps = float(hidden["static_crps"])
            oracle_brier = float(hidden["oracle_brier"])
            static_brier = float(hidden["static_brier"])
            oracle_acc = float(hidden["oracle_acc"])
            crps_ratio = overall_crps / max(oracle_crps, 1e-9)

            pred_checks = {
                "predictive_spread_ok": float(np.median(np.std(y_flat, axis=0)))
                >= 0.35,
                "crps_vs_oracle_ok": overall_crps
                <= max(oracle_crps * 1.15, oracle_crps + 0.08),
                "beats_static_mixture_crps_ok": overall_crps <= 0.85 * static_crps,
                "state_brier_ok": (
                    brier <= max(oracle_brier + 0.12, 1.45 * oracle_brier)
                    and brier <= 0.68 * static_brier
                ),
                "state_accuracy_ok": acc >= max(oracle_acc - 0.12, 0.65),
                "state_probs_match_oracle_ok": mean_l1_vs_oracle <= 0.24,
                "coverage_80_ok": 0.60 <= cov80 <= 0.96,
            }
            metrics.update(
                {
                    "overall_crps": overall_crps,
                    "oracle_crps": oracle_crps,
                    "static_baseline_crps": static_crps,
                    "crps_ratio": crps_ratio,
                    "state_brier": brier,
                    "oracle_brier": oracle_brier,
                    "static_baseline_brier": static_brier,
                    "state_accuracy": acc,
                    "oracle_accuracy": oracle_acc,
                    "state_probs_l1_vs_oracle": mean_l1_vs_oracle,
                    "pit_coverage_80": cov80,
                    "pit_coverage_90": cov90,
                    "pit_ks": pit_ks,
                }
            )
        else:  # statespace_missing_blocks
            pit = np.mean(y_flat <= y_true[None, :], axis=0)
            cov80 = float(np.mean((pit >= 0.10) & (pit <= 0.90)))
            cov90 = float(np.mean((pit >= 0.05) & (pit <= 0.95)))
            pit_ks = bp.ks_uniform_stat(pit)

            strata = [q["stratum"] for q in queries]
            idx_imp = np.array([i for i, s in enumerate(strata) if s == "imputation"])
            idx_fcst = np.array([i for i, s in enumerate(strata) if s == "forecast"])

            imp_crps = float(np.mean(crps_vec[idx_imp]))
            fcst_crps = float(np.mean(crps_vec[idx_fcst]))
            or_imp = float(hidden["oracle_imp_crps"])
            or_fcst = float(hidden["oracle_fcst_crps"])
            sn_imp = float(hidden["snaive_imp_crps"])
            sn_fcst = float(hidden["snaive_fcst_crps"])
            ar_imp = float(hidden["ar1_imp_crps"])
            ar_fcst = float(hidden["ar1_fcst_crps"])

            imp_ratio = imp_crps / max(or_imp, 1e-9)
            fcst_ratio = fcst_crps / max(or_fcst, 1e-9)
            best_naive_imp = min(sn_imp, ar_imp)
            best_naive_fcst = min(sn_fcst, ar_fcst)

            pred_checks = {
                "predictive_spread_ok": float(np.median(np.std(y_flat, axis=0)))
                >= 0.50,
                "imputation_crps_vs_oracle_ok": imp_ratio <= 1.55,
                "imputation_beats_baselines_ok": imp_crps <= 0.85 * best_naive_imp,
                "forecast_crps_vs_oracle_ok": fcst_ratio <= 1.65,
                "forecast_beats_baselines_ok": fcst_crps <= 0.88 * best_naive_fcst,
                "coverage_80_ok": 0.54 <= cov80 <= 0.98,
            }
            metrics.update(
                {
                    "overall_crps": overall_crps,
                    "imputation_crps": imp_crps,
                    "oracle_imputation_crps": or_imp,
                    "imputation_crps_ratio": imp_ratio,
                    "forecast_crps": fcst_crps,
                    "oracle_forecast_crps": or_fcst,
                    "forecast_crps_ratio": fcst_ratio,
                    "snaive_imputation_crps": sn_imp,
                    "snaive_forecast_crps": sn_fcst,
                    "ar1_imputation_crps": ar_imp,
                    "ar1_forecast_crps": ar_fcst,
                    "pit_coverage_80": cov80,
                    "pit_coverage_90": cov90,
                    "pit_ks": pit_ks,
                }
            )
        predictive = {"pass": all(pred_checks.values()), "checks": pred_checks}

    components = {
        "artifact_integrity": artifact_integrity,
        "datatree_verification": datatree_comp,
        "computation": computation,
        "best_practices": best_practices,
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
