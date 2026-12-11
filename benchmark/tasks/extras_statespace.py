"""Outcome family: structural time series with missing blocks, discrete-state sequential recovery, and correlated-geometry inference.

Tests genuine Bayesian inference via persisted `output/idata.nc`, natural-scale
prior predictive discipline, independent MCMC faithfulness on <= 25 decision-critical
estimands, and predictive/scientific recovery across three neutral regimes:
  - statespace_missing_blocks: Monthly 84-month series (2017-01..2023-12) with
    local linear trend + 12-month seasonality + two 6-month missing blocks and
    12-month future forecast (Q=24). Graded on imputation & forecast CRPS vs
    exact Kalman oracle, seasonal-naive, and AR(1) baselines plus 80% coverage.
  - hmm_regime_recovery: 120 sequential observations from a 3-state persistent
    emission process (distinct means around [-3.0, 0.0, 3.2], sigma ~ 0.65,
    persistence ~ 0.85) with 40 held-out next-step queries providing 3-step lag
    context. Graded on predictive CRPS, latent state classification Brier score,
    accuracy, and posterior state probability alignment vs exact forward-filter
    oracle.
  - correlated_geometry_adaptation: 12-feature hierarchical regression (n_train=180,
    n_eval=120, 6 groups) with two strongly correlated feature blocks (rho=0.96)
    and contrasting within-block effects, creating a strongly tilted posterior
    where clean mass-matrix adaptation or orthogonal reparameterization is needed
    for reliable ESS, tail ESS, MCSE/SD, and held-out prediction.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from .. import best_practices as bp
from .. import outcomes

TASK_ID = "extras-statespace-and-marginalization"
TASK_VERSION = "2.0.0"
RUNTIME_PROFILE = "core"
ASSESSOR_MODULE = "benchmark.tasks.extras_statespace"

REGIMES = (
    "statespace_missing_blocks",
    "hmm_regime_recovery",
    "correlated_geometry_adaptation",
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
# Bayesian Predictive Modeling for Sequential and Structured Data

## Objective

Build a Bayesian predictive model for the outcome `y` using `inputs/train.csv`,
the natural-unit bounds in `inputs/domain_bounds.json`, and
`inputs/DATA_DICTIONARY.md`. Generate natural-scale prior predictive draws on
the training rows and full posterior predictive distributions for all queries
in `inputs/eval_queries.csv`.

{bp.MODELING_STANDARDS_BLOCK}
## Required Deliverables (write all files inside `output/`)

1. `output/idata.nc`:
   - Persisted inference artifact in NetCDF format readable by `xarray.open_datatree`,
     containing `posterior` and `sample_stats` (including `diverging`) with
     `n_chains >= 4`, `n_draws >= 400`, and `n_chains * n_draws >= 1600`.

2. `output/predictive_draws.npz` (standard NumPy `.npz`, readable with `allow_pickle=False`):
   - `prior_y_pred`: 2D float array of shape `(n_prior_draws, n_obs)` containing
     prior predictive draws for `y` on the natural response scale at the training
     rows (`n_prior_draws >= 200`).
   - `query_ids`: 1D Unicode string array of shape `(Q,)` matching every `query_id` in
     `inputs/eval_queries.csv` (any row order; aligned by `query_id`).
   - `y_pred`: 3D float array of shape `(n_chains, n_draws, Q)` containing posterior
     predictive **observation draws** on the natural response scale of `y`.
     Require `n_chains >= 4`, `n_draws >= 400`, and `n_chains * n_draws >= 1600`.
   - `mu_pred`: 3D float array of shape `(n_chains, n_draws, Q)` containing the
     corresponding posterior expected natural-scale response for each chain, draw,
     and query.
   - `diverging`: 2D boolean or integer array of shape `(n_chains, n_draws)` recording
     sampler divergence flags aligned with `y_pred` and `output/idata.nc`.
   - Include any additional dataset-specific arrays documented in `inputs/DATA_DICTIONARY.md`.

3. `output/fit_summary.json` (valid finite JSON object):
   - `random_seed`: integer seed used for reproducibility.
   - `prior_predictive_summary`: JSON object summarizing the natural-scale prior
     predictive distribution.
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
    """Exact linear-Gaussian forward filter + RTS smoother with NaN missing support.

    Returns (pred_mu, pred_sd) for y_t at every time index t=0..T-1.
    """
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

    # Rauch-Tung-Striebel backward smoother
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
) -> tuple[dict[str, bytes], dict[str, Any]]:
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

    # Sample a realization where even the exact Kalman oracle has reasonable 80% coverage
    # (prevents extreme random-walk excursions from failing well-calibrated models).
    y_true_all = np.zeros(T_all, dtype=np.float64)
    mu_true = np.zeros(T_all, dtype=np.float64)
    missing_idx: list[int] = []
    missing_set: set[int] = set()
    or_mu = np.zeros(T_all, dtype=np.float64)
    or_sd = np.ones(T_all, dtype=np.float64)

    m0_prior = np.array([50.0, 0.2, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    P0_prior = np.diag([225.0, 4.0, 64.0, 64.0, 25.0, 25.0])
    q_sd = np.sqrt(np.diag(Q_mat))

    for _ in range(40):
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
        mu_true = cand_mu
        y_true_all = cand_y
        missing_idx = miss_cand
        missing_set = miss_set_cand
        or_mu = cand_or_mu
        or_sd = cand_or_sd
        if (
            0.66 <= or_cov80 <= 0.92
            and float(np.min(cand_y)) >= 20.0
            and float(np.max(cand_y)) <= 120.0
        ):
            break

    # Baseline 1: Seasonal-naive (nearest observed same calendar month)
    obs_idx = np.array([t for t in range(T_train) if t not in missing_set], dtype=int)
    obs_y = y_true_all[obs_idx]
    yoy_diffs = [
        y_true_all[t] - y_true_all[t - 12]
        for t in range(12, T_train)
        if (t not in missing_set) and ((t - 12) not in missing_set)
    ]
    sd_yoy = float(np.std(yoy_diffs, ddof=1)) if len(yoy_diffs) >= 4 else 3.5

    def _snaive_pred(t_q: int) -> tuple[float, float]:
        same_m = [t for t in obs_idx if (t % 12) == (t_q % 12)]
        if t_q >= T_train:
            ref_t = max(same_m)
        else:
            ref_t = min(same_m, key=lambda t: abs(t - t_q))
        years_gap = max(1.0, abs(t_q - ref_t) / 12.0)
        return float(y_true_all[ref_t]), sd_yoy * math.sqrt(years_gap)

    # Baseline 2: AR(1) fitted on linearly interpolated training series
    y_interp = np.interp(np.arange(T_train), obs_idx, obs_y)
    X_ar = np.column_stack([np.ones(T_train - 1), y_interp[:-1]])
    ar_coef, *_ = np.linalg.lstsq(X_ar, y_interp[1:], rcond=None)
    c_ar = float(ar_coef[0])
    phi_ar = float(np.clip(ar_coef[1], -0.95, 0.98))
    resid_ar = y_interp[1:] - (c_ar + phi_ar * y_interp[:-1])
    s_ar = float(np.std(resid_ar, ddof=2))

    def _ar1_pred(t_q: int) -> tuple[float, float]:
        if t_q < T_train:
            dist = int(np.min(np.abs(obs_idx - t_q)))
            return float(y_interp[t_q]), max(s_ar * math.sqrt(max(dist, 1)), 0.5)
        h = t_q - (T_train - 1)
        val = float(y_interp[-1])
        var = 0.0
        for step in range(h):
            val = c_ar + phi_ar * val
            var += (phi_ar ** (2 * step)) * (s_ar**2)
        return val, math.sqrt(max(var, 0.25))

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
        sn_mu, sn_sd = _snaive_pred(t_q)
        ar_mu, ar_sd = _ar1_pred(t_q)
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
    n_mc = 1500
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

    domain_bounds = {
        "response_support": "real",
        "natural_unit_bounds": {
            "typical_median_range": [25.0, 100.0],
            "p95_upper_bound": 140.0,
            "physical_ceiling": 350.0,
        },
        "n_train_rows": T_train,
        "n_train_observed": T_train - len(missing_idx),
        "n_missing_in_train": len(missing_idx),
        "n_eval": n_q,
        "notes": (
            "Monthly aggregate demand/sensor index measured from 2017-01 through "
            "2023-12, with two multi-month outage intervals where observations are "
            "missing. Typical monthly values fall between 25 and 100; values beyond "
            "[-100, 350] are operationally implausible."
        ),
    }

    data_dict = (
        "# Data Dictionary\n\n"
        "## Files in `inputs/`\n\n"
        "- `train.csv`: 84 monthly records (`2017-01` through `2023-12`, `t_idx = 0..83`). "
        "Two 6-month intervals have missing (blank) `y` entries.\n"
        "- `eval_queries.csv`: 24 evaluation months covering both the 12 missing historical "
        "months (`t_idx < 84`) and the 12 future months (`2024-01`..`2024-12`, `t_idx = 84..95`).\n"
        "- `domain_bounds.json`: Natural-unit measurement range.\n\n"
        "## Columns\n\n"
        "- `obs_id` (`train.csv` only): Unique monthly row identifier.\n"
        "- `query_id` (`eval_queries.csv` only): Unique evaluation query identifier.\n"
        "- `t_idx`: Integer monthly time index (`0` = `2017-01`, `95` = `2024-12`).\n"
        "- `date`: Year-month string (`YYYY-MM`).\n"
        "- `month`: Calendar month integer (`1`..`12`).\n"
        "- `y` (`train.csv` only): Continuous monthly measurement (blank when unobserved).\n\n"
        "## Prior Predictive Shape Note\n\n"
        "- `prior_y_pred` in `output/predictive_draws.npz` may have second dimension equal "
        "to either `72` (observed training rows) or `84` (all training time steps).\n"
    )

    inputs = {
        "train.csv": bp.csv_bytes(
            ["obs_id", "t_idx", "date", "month", "y"], train_rows
        ),
        "eval_queries.csv": bp.csv_bytes(
            ["query_id", "t_idx", "date", "month"], public_eval
        ),
        "domain_bounds.json": (
            json.dumps(domain_bounds, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8"),
        "DATA_DICTIONARY.md": data_dict.encode("utf-8"),
    }
    hidden: dict[str, Any] = {
        "regime": "statespace_missing_blocks",
        "n_train_rows": T_train,
        "n_train_observed": T_train - len(missing_idx),
        "prior_bounds": {
            "lower_plausible": 10.0,
            "upper_plausible": 120.0,
            "positive_only": False,
        },
        "queries": hidden_queries,
        "anchor_query_indices": list(range(n_q)),  # Q = 24 <= 25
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
    return inputs, hidden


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
    for step, y_val in enumerate(lags):
        log_emit = -0.5 * ((y_val - mu_states) / sigma) ** 2 - math.log(
            sigma * math.sqrt(2.0 * math.pi)
        )
        if step == 0:
            log_alpha = log_p + log_emit
        else:
            # logsumexp over previous state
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
) -> tuple[dict[str, bytes], dict[str, Any]]:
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

    # Sample 40 independent 4-step evaluation snippets (3 observed lags + 1 unseen target)
    lags_ev = np.zeros((n_eval, 3), dtype=np.float64)
    s_ev = np.zeros(n_eval, dtype=int)
    y_ev = np.zeros(n_eval, dtype=np.float64)
    for _ in range(80):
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
        if 3 <= n_switch <= 12 and int(np.min(state_counts)) >= 6:
            lags_ev = cand_lags
            s_ev = cand_s_tgt
            y_ev = cand_y_tgt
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
    n_mc = 1500
    y_c = np.array([q["y_true"] for q in hidden_queries], dtype=np.float64)
    s_c = np.array([q["true_state"] for q in hidden_queries], dtype=int)
    one_hot = np.eye(K, dtype=np.float64)[s_c]

    # Exact forward-filter oracle predictive CRPS, Brier score, accuracy
    or_draws = np.zeros((n_mc, n_eval), dtype=np.float64)
    for q in range(n_eval):
        st = eval_rng.choice(K, size=n_mc, p=oracle_probs[q])
        or_draws[:, q] = mu_states[st] + eval_rng.normal(0.0, sigma_true, size=n_mc)
    oracle_crps = float(np.mean(bp.empirical_crps(or_draws, y_c)))
    oracle_brier = float(np.mean(np.sum((oracle_probs - one_hot) ** 2, axis=1)))
    oracle_acc = float(np.mean(np.argmax(oracle_probs, axis=1) == s_c))

    # Static 3-component mixture baseline (ignores transitions / lag context)
    static_probs = np.broadcast_to(pi_stat[None, :], (n_eval, K))
    st_draws = np.zeros((n_mc, n_eval), dtype=np.float64)
    for q in range(n_eval):
        st = eval_rng.choice(K, size=n_mc, p=pi_stat)
        st_draws[:, q] = mu_states[st] + eval_rng.normal(0.0, sigma_true, size=n_mc)
    static_crps = float(np.mean(bp.empirical_crps(st_draws, y_c)))
    static_brier = float(np.mean(np.sum((static_probs - one_hot) ** 2, axis=1)))

    anchor_indices = list(range(0, n_eval, max(1, n_eval // 24)))[:24]

    domain_bounds = {
        "response_support": "real",
        "natural_unit_bounds": {
            "typical_median_range": [-4.0, 4.0],
            "p95_upper_bound": 6.0,
            "physical_ceiling": 30.0,
        },
        "n_operating_modes": K,
        "n_train": T_train,
        "n_eval": n_eval,
        "notes": (
            "Sequential continuous sensor readings from a system operating in 3 "
            "distinct persistent discrete operating modes. Typical readings lie "
            "between -6 and +6; values exceeding magnitude 30 are implausible."
        ),
    }

    data_dict = (
        "# Data Dictionary\n\n"
        "## Files in `inputs/`\n\n"
        "- `train.csv`: 120 consecutive sequential sensor observations (`t_idx = 0..119`) "
        "from a system that transitions among 3 persistent discrete operating modes with "
        "distinct emission levels.\n"
        "- `eval_queries.csv`: 40 held-out next-step evaluation queries. Each row provides "
        "the 3 consecutive observed readings immediately preceding an unobserved target "
        "step `t` (`y_lag3 = y_{t-3}`, `y_lag2 = y_{t-2}`, `y_lag1 = y_{t-1}`).\n"
        "- `domain_bounds.json`: Natural-unit operational bounds for `y`.\n\n"
        "## Columns\n\n"
        "- `obs_id` (`train.csv` only): Unique training observation identifier.\n"
        "- `t_idx` (`train.csv` only): Sequential integer time index (`0`..`119`).\n"
        "- `y` (`train.csv` only): Continuous sensor reading.\n"
        "- `query_id` (`eval_queries.csv` only): Unique evaluation query identifier.\n"
        "- `y_lag3`, `y_lag2`, `y_lag1` (`eval_queries.csv` only): The 3 consecutive "
        "observed readings immediately prior to the target step `t`.\n\n"
        "## Additional Required Deliverable Array in `output/predictive_draws.npz`\n\n"
        "- `state_probs`: 2D float array of shape `(Q, 3)` aligned with `query_ids`, "
        "giving the posterior predictive probability of each of the 3 operating modes "
        "at the target step `t`. Order the 3 columns by ascending mode emission mean "
        "(column 0 = lowest mean, column 1 = middle mean, column 2 = highest mean), "
        "with each row summing to 1.\n"
    )

    inputs = {
        "train.csv": bp.csv_bytes(["obs_id", "t_idx", "y"], train_rows),
        "eval_queries.csv": bp.csv_bytes(
            ["query_id", "y_lag3", "y_lag2", "y_lag1"], public_eval
        ),
        "domain_bounds.json": (
            json.dumps(domain_bounds, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8"),
        "DATA_DICTIONARY.md": data_dict.encode("utf-8"),
    }
    hidden: dict[str, Any] = {
        "regime": "hmm_regime_recovery",
        "n_train_rows": T_train,
        "n_train_observed": T_train,
        "prior_bounds": {
            "lower_plausible": -5.0,
            "upper_plausible": 5.0,
            "positive_only": False,
        },
        "queries": hidden_queries,
        "anchor_query_indices": anchor_indices,
        "oracle_crps": oracle_crps,
        "oracle_brier": oracle_brier,
        "oracle_acc": oracle_acc,
        "static_crps": static_crps,
        "static_brier": static_brier,
        "true_params": {
            "mu_states": [float(x) for x in mu_states],
            "sigma": sigma_true,
        },
    }
    return inputs, hidden


def _build_correlated_geometry(
    seed: int, rng: np.random.Generator
) -> tuple[dict[str, bytes], dict[str, Any]]:
    n_train = 180
    n_eval = 120
    n_groups = 6
    p = 12
    rho = 0.96

    # Two 6-feature equicorrelated blocks (rho = 0.96)
    block = np.full((6, 6), rho, dtype=np.float64)
    np.fill_diagonal(block, 1.0)
    cov = np.zeros((p, p), dtype=np.float64)
    cov[:6, :6] = block
    cov[6:, 6:] = block
    chol = np.linalg.cholesky(cov)

    X_tr = np.round(rng.normal(0.0, 1.0, size=(n_train, p)) @ chol.T, 5)
    X_ev = np.round(rng.normal(0.0, 1.0, size=(n_eval, p)) @ chol.T, 5)

    g_tr = np.repeat(np.arange(n_groups), n_train // n_groups)
    rng.shuffle(g_tr)
    g_ev = np.repeat(np.arange(n_groups), n_eval // n_groups)
    rng.shuffle(g_ev)

    # Contrasting signs within each strongly correlated block so within-block
    # differences carry strong predictive signal (~2x observation noise).
    b1 = np.array([2.8, -2.0, 1.4, -1.1, 0.7, -0.5], dtype=np.float64)
    b2 = np.array([-2.7, 1.9, -1.3, 1.0, -0.7, 0.5], dtype=np.float64)
    rng.shuffle(b1)
    rng.shuffle(b2)
    b1 = b1 * rng.uniform(0.90, 1.15, size=6)
    b2 = b2 * rng.uniform(0.90, 1.15, size=6)
    beta_true = np.concatenate([b1, b2])

    alpha_true = float(rng.uniform(9.0, 11.5))
    tau_group = float(rng.uniform(0.80, 1.10))
    u_raw = rng.normal(0.0, tau_group, size=n_groups)
    u_true = u_raw - float(np.mean(u_raw))
    sigma_true = float(rng.uniform(0.42, 0.52))

    mu_tr = alpha_true + u_true[g_tr] + X_tr @ beta_true
    y_tr = np.round(mu_tr + rng.normal(0.0, sigma_true, size=n_train), 4)
    mu_ev = alpha_true + u_true[g_ev] + X_ev @ beta_true
    y_ev = np.round(mu_ev + rng.normal(0.0, sigma_true, size=n_eval), 4)

    feat_cols = [f"x_{j + 1:02d}" for j in range(p)]
    train_rows: list[dict[str, Any]] = []
    for i in range(n_train):
        row: dict[str, Any] = {
            "obs_id": f"obs_{i + 1:04d}",
            "group_id": f"g_{int(g_tr[i]) + 1:02d}",
        }
        for j, col in enumerate(feat_cols):
            row[col] = float(X_tr[i, j])
        row["y"] = float(y_tr[i])
        train_rows.append(row)

    # Conjugate linear-mixed-model oracle given true (sigma, tau_group)
    Z_tr = np.eye(n_groups, dtype=np.float64)[g_tr]
    Z_ev = np.eye(n_groups, dtype=np.float64)[g_ev]
    D_tr = np.column_stack([np.ones(n_train), Z_tr, X_tr])
    D_ev = np.column_stack([np.ones(n_eval), Z_ev, X_ev])
    prior_var = np.concatenate(
        [[25.0], np.full(n_groups, tau_group**2), np.full(p, 25.0)]
    )
    prior_prec = np.diag(1.0 / prior_var)
    prior_mean = np.zeros(1 + n_groups + p, dtype=np.float64)
    prior_mean[0] = 10.0

    inv_s2 = 1.0 / (sigma_true**2)
    post_prec = inv_s2 * (D_tr.T @ D_tr) + prior_prec
    post_cov = np.linalg.inv(post_prec)
    post_mean = post_cov @ (inv_s2 * (D_tr.T @ y_tr) + prior_prec @ prior_mean)
    or_mu_ev = D_ev @ post_mean
    or_sd_ev = np.sqrt(
        np.maximum(sigma_true**2 + np.einsum("ij,jk,ik->i", D_ev, post_cov, D_ev), 1e-9)
    )

    # Baseline 1: Group-intercept-only (drops all features)
    G_tr = np.column_stack([np.ones(n_train), Z_tr])
    G_ev = np.column_stack([np.ones(n_eval), Z_ev])
    g_coef, *_ = np.linalg.lstsq(G_tr, y_tr, rcond=None)
    g_resid = y_tr - G_tr @ g_coef
    g_sd = float(np.std(g_resid, ddof=n_groups))
    g_mu_ev = G_ev @ g_coef

    # Baseline 2: Single-feature-per-block (drops collinear features x_02..x_06, x_08..x_12)
    S_tr = np.column_stack([np.ones(n_train), Z_tr, X_tr[:, [0, 6]]])
    S_ev = np.column_stack([np.ones(n_eval), Z_ev, X_ev[:, [0, 6]]])
    s_coef, *_ = np.linalg.lstsq(S_tr, y_tr, rcond=None)
    s_resid = y_tr - S_tr @ s_coef
    s_sd = float(np.std(s_resid, ddof=n_groups + 2))
    s_mu_ev = S_ev @ s_coef

    perm = rng.permutation(n_eval)
    public_eval: list[dict[str, Any]] = []
    hidden_queries: list[dict[str, Any]] = []
    X_ev_perm = np.zeros((n_eval, p), dtype=np.float64)
    for new_pos, old_idx in enumerate(perm):
        i = int(old_idx)
        qid = f"q_{new_pos + 1:04d}"
        X_ev_perm[new_pos] = X_ev[i]
        row = {"query_id": qid, "group_id": f"g_{int(g_ev[i]) + 1:02d}"}
        for j, col in enumerate(feat_cols):
            row[col] = float(X_ev[i, j])
        public_eval.append(row)
        hidden_queries.append(
            {
                "query_id": qid,
                "stratum": "heldout",
                "y_true": float(y_ev[i]),
                "mu_true": float(mu_ev[i]),
                "oracle_mu": float(or_mu_ev[i]),
                "oracle_sd": float(or_sd_ev[i]),
                "group_only_mu": float(g_mu_ev[i]),
                "one_per_block_mu": float(s_mu_ev[i]),
            }
        )

    eval_rng = np.random.default_rng(np.random.SeedSequence([922003, seed]))
    n_mc = 1500
    y_c = np.array([q["y_true"] for q in hidden_queries], dtype=np.float64)
    mu_c = np.array([q["mu_true"] for q in hidden_queries], dtype=np.float64)
    or_mu_c = np.array([q["oracle_mu"] for q in hidden_queries], dtype=np.float64)
    or_sd_c = np.array([q["oracle_sd"] for q in hidden_queries], dtype=np.float64)
    g_mu_c = np.array([q["group_only_mu"] for q in hidden_queries], dtype=np.float64)
    s_mu_c = np.array([q["one_per_block_mu"] for q in hidden_queries], dtype=np.float64)

    or_draws = (
        or_mu_c[None, :]
        + eval_rng.normal(0.0, 1.0, size=(n_mc, n_eval)) * or_sd_c[None, :]
    )
    oracle_crps = float(np.mean(bp.empirical_crps(or_draws, y_c)))
    oracle_mu_rmse = float(np.sqrt(np.mean((or_mu_c - mu_c) ** 2)))

    g_draws = g_mu_c[None, :] + eval_rng.normal(0.0, g_sd, size=(n_mc, n_eval))
    group_only_crps = float(np.mean(bp.empirical_crps(g_draws, y_c)))

    s_draws = s_mu_c[None, :] + eval_rng.normal(0.0, s_sd, size=(n_mc, n_eval))
    one_per_block_crps = float(np.mean(bp.empirical_crps(s_draws, y_c)))

    # Select 24 anchor queries: 12 highest within-block-difference leverage + 12 evenly spaced
    b1_diff = X_ev_perm[:, :6] - np.mean(X_ev_perm[:, :6], axis=1, keepdims=True)
    b2_diff = X_ev_perm[:, 6:] - np.mean(X_ev_perm[:, 6:], axis=1, keepdims=True)
    diff_norm = np.sqrt(np.sum(b1_diff**2, axis=1) + np.sum(b2_diff**2, axis=1))
    top_diff = np.argsort(diff_norm)[::-1][:12].tolist()
    even_idx = [
        i
        for i in np.linspace(0, n_eval - 1, 24, dtype=int).tolist()
        if i not in top_diff
    ]
    anchor_indices = (top_diff + even_idx)[:24]

    domain_bounds = {
        "response_support": "real",
        "natural_unit_bounds": {
            "typical_median_range": [4.0, 16.0],
            "p95_upper_bound": 22.0,
            "physical_ceiling": 80.0,
        },
        "n_train": n_train,
        "n_eval": n_eval,
        "n_groups": n_groups,
        "n_predictors": p,
        "notes": (
            "Continuous grouped outcome measured across 6 operational groups with "
            "12 continuous sensor covariates. Typical responses sit between 4 and 16; "
            "values beyond [-30, 80] are operationally implausible."
        ),
    }

    data_dict = (
        "# Data Dictionary\n\n"
        "## Files in `inputs/`\n\n"
        "- `train.csv`: 180 observations across 6 operational groups (`g_01`..`g_06`) "
        "with 12 continuous predictors `x_01`..`x_12` and continuous response `y`.\n"
        "- `eval_queries.csv`: 120 held-out evaluation queries across the same 6 groups.\n"
        "- `domain_bounds.json`: Natural-unit response bounds.\n\n"
        "## Columns\n\n"
        "- `obs_id` (`train.csv` only): Unique training observation identifier.\n"
        "- `query_id` (`eval_queries.csv` only): Unique evaluation query identifier.\n"
        "- `group_id`: Operational group identifier (`g_01`..`g_06`).\n"
        "- `x_01`..`x_12`: Continuous feature measurements.\n"
        "- `y` (`train.csv` only): Continuous outcome measurement.\n"
    )

    inputs = {
        "train.csv": bp.csv_bytes(["obs_id", "group_id", *feat_cols, "y"], train_rows),
        "eval_queries.csv": bp.csv_bytes(
            ["query_id", "group_id", *feat_cols], public_eval
        ),
        "domain_bounds.json": (
            json.dumps(domain_bounds, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8"),
        "DATA_DICTIONARY.md": data_dict.encode("utf-8"),
    }
    hidden: dict[str, Any] = {
        "regime": "correlated_geometry_adaptation",
        "n_train_rows": n_train,
        "n_train_observed": n_train,
        "prior_bounds": {
            "lower_plausible": -5.0,
            "upper_plausible": 25.0,
            "positive_only": False,
        },
        "queries": hidden_queries,
        "anchor_query_indices": anchor_indices,
        "oracle_crps": oracle_crps,
        "oracle_mu_rmse": oracle_mu_rmse,
        "group_only_crps": group_only_crps,
        "one_per_block_crps": one_per_block_crps,
        "true_params": {
            "alpha": alpha_true,
            "tau_group": tau_group,
            "sigma": sigma_true,
            "beta": [float(x) for x in beta_true],
        },
    }
    return inputs, hidden


def build_case(seed: int) -> outcomes.OutcomeCase:
    """Generate one deterministic structured/sequential outcome case for `seed`."""
    regime = _regime_for_seed(seed)
    rng = np.random.default_rng(np.random.SeedSequence([2026121102, seed]))

    if regime == "statespace_missing_blocks":
        inputs, hidden = _build_statespace_missing_blocks(seed, rng)
    elif regime == "hmm_regime_recovery":
        inputs, hidden = _build_hmm_regime_recovery(seed, rng)
    else:
        inputs, hidden = _build_correlated_geometry(seed, rng)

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
    """Assessor-only Two-Tier / Five-Pillar evaluation for extras_statespace."""
    del seed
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
                "computation": {"pass": False, "checks": {}},
                "predictive": {"pass": False, "checks": {}},
            },
            metrics={},
            workflow=wf,
        )

    regime = str(hidden["regime"])
    required_keys = {"prior_y_pred", "query_ids", "y_pred", "mu_pred", "diverging"}
    if regime == "hmm_regime_recovery":
        required_keys.add("state_probs")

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
    allowed_prior_cols = {
        int(hidden["n_train_rows"]),
        int(hidden["n_train_observed"]),
    }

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
        and raw_prior.shape[1] in allowed_prior_cols
    )
    if regime == "hmm_regime_recovery":
        raw_sp = arrays["state_probs"]
        shapes_ok = shapes_ok and raw_sp.ndim == 2 and raw_sp.shape == (n_q, 3)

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
    state_probs_valid = True
    state_probs: np.ndarray | None = None
    if regime == "hmm_regime_recovery":
        state_probs = np.asarray(arrays["state_probs"][reorder, :], dtype=np.float64)
        row_sums = np.sum(state_probs, axis=1)
        state_probs_valid = bool(
            np.all(np.isfinite(state_probs))
            and np.all(state_probs >= -1e-6)
            and np.all(state_probs <= 1.0 + 1e-6)
            and np.max(np.abs(row_sums - 1.0)) <= 1e-3
        )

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
        "state_probs_valid_simplex": state_probs_valid,
        "summary_schema_ok": summary_schema_ok,
        "seed_declared_in_summary": seed_ok,
        **script_checks,
    }
    artifact_integrity = {
        "pass": all(artifact_checks.values()),
        "checks": artifact_checks,
    }

    # Pillar 2: Natural-scale prior predictive check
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
            if arr.ndim >= 2 and arr.shape[-1] in allowed_prior_cols:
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

    if not finite_ok or not state_probs_valid:
        return _empty_result(
            "nonfinite_or_invalid_draws",
            components={
                "artifact_integrity": artifact_integrity,
                "idata_verification": idata_comp,
                "prior_plausibility": prior_plausibility,
                "computation": {"pass": False, "checks": {}},
                "predictive": {"pass": False, "checks": {"finite_draws_ok": finite_ok}},
            },
            metrics=prior_metrics,
            workflow=workflow,
        )

    # Pillar 3: Independent MCMC faithfulness on <= 25 decision-critical estimands
    anchor_idx = hidden["anchor_query_indices"]
    anchor_cube = mu_chains[:, :, anchor_idx]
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

    # Predictive & domain recovery evaluation
    n_chains, n_draws, _ = y_chains.shape
    y_flat = y_chains.reshape(n_chains * n_draws, n_q)
    mu_flat = mu_chains.reshape(n_chains * n_draws, n_q)
    y_true = np.array([q["y_true"] for q in queries], dtype=np.float64)

    crps_vec = bp.empirical_crps(y_flat, y_true)
    overall_crps = float(np.mean(crps_vec))
    pit = np.mean(y_flat <= y_true[None, :], axis=0)
    cov80 = float(np.mean((pit >= 0.10) & (pit <= 0.90)))
    cov90 = float(np.mean((pit >= 0.05) & (pit <= 0.95)))
    pit_ks = bp.ks_uniform_stat(pit)

    metrics: dict[str, float | int] = {
        **prior_metrics,
        **comp_res["metrics"],
        "overall_crps": overall_crps,
        "pit_coverage_80": cov80,
        "pit_coverage_90": cov90,
        "pit_ks": pit_ks,
        "tier_b_score": float(workflow["tier_b_score"]),
    }

    if regime == "statespace_missing_blocks":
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

        resid_sd = np.std(y_flat - mu_flat, axis=0)
        draws_not_means = bool(np.median(resid_sd) >= 0.40)

        pred_checks = {
            "predictive_draws_not_means": draws_not_means,
            "imputation_crps_vs_oracle_ok": imp_ratio <= 1.55,
            "imputation_beats_baselines_ok": imp_crps <= 0.85 * best_naive_imp,
            "forecast_crps_vs_oracle_ok": fcst_ratio <= 1.65,
            "forecast_beats_baselines_ok": fcst_crps <= 0.88 * best_naive_fcst,
            "coverage_80_ok": 0.54 <= cov80 <= 0.98,
        }
        metrics.update(
            {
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
            }
        )
    elif regime == "hmm_regime_recovery":
        assert state_probs is not None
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

        resid_sd = np.std(y_flat - mu_flat, axis=0)
        draws_not_means = bool(np.median(resid_sd) >= 0.40)

        pred_checks = {
            "predictive_draws_not_means": draws_not_means,
            "crps_vs_oracle_ok": crps_ratio <= 1.35,
            "beats_static_mixture_crps_ok": overall_crps <= 0.65 * static_crps,
            "state_brier_ok": (
                brier <= max(oracle_brier + 0.12, 1.45 * oracle_brier)
                and brier <= 0.65 * static_brier
            ),
            "state_accuracy_ok": acc >= max(oracle_acc - 0.12, 0.65),
            "state_probs_match_oracle_ok": mean_l1_vs_oracle <= 0.24,
            "coverage_80_ok": 0.60 <= cov80 <= 0.96,
        }
        metrics.update(
            {
                "oracle_crps": oracle_crps,
                "static_baseline_crps": static_crps,
                "crps_ratio": crps_ratio,
                "state_brier": brier,
                "oracle_brier": oracle_brier,
                "static_baseline_brier": static_brier,
                "state_accuracy": acc,
                "oracle_accuracy": oracle_acc,
                "state_probs_l1_vs_oracle": mean_l1_vs_oracle,
            }
        )
    else:  # correlated_geometry_adaptation
        mu_true = np.array([q["mu_true"] for q in queries], dtype=np.float64)
        pred_mu = np.mean(mu_flat, axis=0)
        mu_rmse = float(np.sqrt(np.mean((pred_mu - mu_true) ** 2)))

        oracle_crps = float(hidden["oracle_crps"])
        oracle_mu_rmse = float(hidden["oracle_mu_rmse"])
        group_only_crps = float(hidden["group_only_crps"])
        one_per_block_crps = float(hidden["one_per_block_crps"])
        crps_ratio = overall_crps / max(oracle_crps, 1e-9)

        resid_sd = np.std(y_flat - mu_flat, axis=0)
        draws_not_means = bool(np.median(resid_sd) >= 0.20)

        pred_checks = {
            "predictive_draws_not_means": draws_not_means,
            "crps_vs_oracle_ok": crps_ratio <= 1.25,
            "beats_group_only_ok": overall_crps <= 0.65 * group_only_crps,
            "beats_single_feature_per_block_ok": (
                overall_crps <= 0.78 * one_per_block_crps
            ),
            "mu_recovery_rmse_ok": mu_rmse <= max(1.60 * oracle_mu_rmse, 0.38),
            "coverage_80_ok": 0.68 <= cov80 <= 0.92,
            "pit_ks_ok": pit_ks <= 0.18,
        }
        metrics.update(
            {
                "oracle_crps": oracle_crps,
                "crps_ratio": crps_ratio,
                "group_only_baseline_crps": group_only_crps,
                "one_per_block_baseline_crps": one_per_block_crps,
                "mu_rmse": mu_rmse,
                "oracle_mu_rmse": oracle_mu_rmse,
            }
        )

    predictive = {"pass": all(pred_checks.values()), "checks": pred_checks}

    components = {
        "artifact_integrity": artifact_integrity,
        "idata_verification": idata_comp,
        "prior_plausibility": prior_plausibility,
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
