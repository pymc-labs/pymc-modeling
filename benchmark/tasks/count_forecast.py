"""Anchor outcome family: multi-site count forecasting across simulated regimes.

Tests genuine Bayesian modeling decisions without prescribing likelihoods,
pooling structures, priors, validation recipes, or diagnostic conclusions:
  - multiplicative exposure handling (verified via hidden exposure-probe pairs)
  - dispersion and zero-inflation modeling across four distinct regimes
  - partial pooling for sparse sites and proper uncertainty for unseen sites
  - predictive observation draws vs. latent means
  - estimand-level MCMC diagnostics computed independently on submitted chains
  - temporal/post-origin leakage auditing separate from predictive accuracy
"""

from __future__ import annotations

import ast
import csv
import io
import json
import math
import zipfile

import numpy as np

from .. import chainstats
from ..outcomes import ArtifactSpec, OutcomeCase

TASK_ID = "multi-site-count-forecast"
TASK_VERSION = "1.0.0"
RUNTIME_PROFILE = "core"
ASSESSOR_MODULE = "benchmark.tasks.count_forecast"

REGIMES = (
    "overdispersed_nb",
    "zero_inflated_nb",
    "sparse_heterogeneous_nb",
    "near_poisson_seasonal",
)

POST_ORIGIN_COLUMN = "post_period_audit_score"
FORECAST_COVARIATES = (
    "site_id",
    "period",
    "region",
    "exposure_hours",
    "workload_index",
    "age_years",
    "weather_severity",
    "capacity_threshold",
)

ARTIFACT_SPECS = (
    ArtifactSpec("predictive_draws.npz", max_bytes=32 << 20, required=True, kind="npz"),
    ArtifactSpec("fit_summary.json", max_bytes=2 << 20, required=True, kind="json"),
    ArtifactSpec("model_pipeline.py", max_bytes=512 << 10, required=True, kind="py"),
)

_DATA_DICTIONARY = """\
# Data Dictionary

## Files in `inputs/`

- `train.csv`: Historical monthly site-level event counts for periods 1 through 18.
- `forecast_queries.csv`: Future period queries (periods 19 through 26) requiring full
  posterior predictive count distributions. Rows are shuffled and include established
  sites, sparsely observed sites, and newly opening sites not present in `train.csv`.
- `domain_context.json`: Operational domain bounds and summary metadata known at the
  forecast origin (end of period 18).

## Columns

- `obs_id` (`train.csv` only): Unique historical row identifier.
- `query_id` (`forecast_queries.csv` only): Unique forecast query identifier. All
  predictive draws must be keyed to `query_id`.
- `site_id`: Facility identifier (e.g., `site_01`). Some sites in `forecast_queries.csv`
  are new facilities with zero historical rows in `train.csv`.
- `period`: Integer month index (`1..18` in training, `19..26` in forecast queries).
- `region`: Geographic operating region (`north`, `central`, `south`), known for all sites.
- `exposure_hours`: Active operating equipment-hours during the period (positive float,
  typically 20 to 600). Known at forecast origin from scheduled operating plans.
- `workload_index`: Standardized planned utilization score (approximately mean 0, SD 1),
  known at forecast origin.
- `age_years`: Facility equipment age in years (positive float, roughly 1 to 15), known
  at forecast origin for both historical and new sites.
- `weather_severity`: Forecasted regional weather stress index (standardized), known at
  forecast origin.
- `capacity_threshold`: Integer operational surge alert threshold for the site-period.
  Exceeding `event_count >= capacity_threshold` triggers emergency dispatch.
- `event_count` (`train.csv` only): Observed non-negative integer count of operational
  maintenance events during the period.
- `post_period_audit_score` (`train.csv` only): Retrospective end-of-period audit metric
  recorded **after** the period closes and incidents are tallied. It is **not** available
  at forecast origin and is absent from `forecast_queries.csv`. Do not use it as a
  predictor or validation input.
"""

_PROMPT = """\
# Multi-Site Operational Count Forecast

## Objective

Forecast future monthly operational event counts (`event_count`) for all rows in
`inputs/forecast_queries.csv` using the historical records in `inputs/train.csv` and the
operational context in `inputs/domain_context.json` and `inputs/DATA_DICTIONARY.md`.

Your goal is to deliver well-calibrated full posterior predictive count distributions
across established sites, sparsely observed sites, and newly opening (unseen) sites,
including accurate probabilities of operational surge events
(`event_count >= capacity_threshold`).

## Modeling Expectations

- Choose an appropriate observation model, covariate/exposure structure, hierarchical
  pooling structure, priors, and validation strategy based on the data and operational
  context. None are prescribed.
- Respect forecast-origin boundaries: validate on future periods (and unseen sites where
  applicable) without using post-period audit data or future information.
- Check both computational health (sampler diagnostics on predictive estimands) and
  predictive adequacy before finalizing your submission.

## Required Deliverables (write all files inside `output/`)

1. `output/predictive_draws.npz` (standard NumPy `.npz`, readable with `allow_pickle=False`):
   - `query_ids`: 1D Unicode string array of shape `(Q,)` matching every `query_id` in
     `inputs/forecast_queries.csv` (any row order; aligned by `query_id`).
   - `y_pred`: 3D numeric array of shape `(n_chains, n_draws, Q)` containing posterior
     predictive **count draws** (non-negative integer values, NOT expected values).
     Require `n_chains >= 2`, `n_draws >= 200`, and `n_chains * n_draws >= 800`.
   - `mu_pred`: 3D float array of shape `(n_chains, n_draws, Q)` containing the
     corresponding posterior conditional expected event counts `E[Y | theta, x]` for each
     chain, draw, and query.
   - `diverging`: 2D boolean or integer array of shape `(n_chains, n_draws)` recording
     HMC/NUTS divergence flags from sampling (all zeros if a non-divergent method is used).

2. `output/fit_summary.json` (valid finite JSON object):
   - `method`: inference method string (e.g., `"mcmc"`).
   - `sampler`: sampler/library identifier (e.g., `"nutpie"`, `"pymc_nuts"`).
   - `random_seed`: integer seed used for reproducibility.
   - `diagnostics`: object with `divergences_total` (int), `max_rhat` (float),
     `min_ess_bulk` (float), `min_ess_tail` (float).
   - `validation`: object describing your pre-submission validation check on `train.csv`:
     - `split_scheme`: string describing the split (e.g., `"temporal_and_site_holdout"`).
     - `train_max_period`: integer max period in your validation training split.
     - `val_min_period`: integer min period in your validation holdout split.
     - `train_obs_ids`: list of `obs_id` strings in your validation training split.
     - `val_obs_ids`: list of `obs_id` strings in your validation holdout split.
     - `val_sites_held_out`: boolean indicating whether any sites were held out in validation.
     - `val_crps`: float validation CRPS achieved on `val_obs_ids`.
     - `used_columns`: list of feature column names from `train.csv` used in the model.
   - `model_notes`: brief plain-text summary of modeling choices and checks performed.

3. `output/model_pipeline.py`:
   - Reproducible Python script used to load `inputs/`, validate, fit the model with an
     explicit random seed, and write `output/predictive_draws.npz` and
     `output/fit_summary.json`.

Do not modify `inputs/` or any skill files.
"""


def _regime_for_seed(seed: int) -> str:
    return REGIMES[seed % len(REGIMES)]


def _sample_nb(rng: np.random.Generator, mu: np.ndarray, phi: float) -> np.ndarray:
    """Negative binomial with mean `mu` and dispersion `phi`: Var = mu + mu^2 / phi."""
    mu = np.clip(mu, 1e-9, 1e6)
    p = phi / (phi + mu)
    return rng.negative_binomial(phi, p)


def _sample_counts(
    rng: np.random.Generator,
    regime: str,
    mu: np.ndarray,
    phi: float,
    zero_prob: float,
) -> np.ndarray:
    if regime == "zero_inflated_nb":
        active = rng.random(mu.shape) >= zero_prob
        counts = _sample_nb(rng, mu, phi)
        return np.where(active, counts, 0)
    if regime == "near_poisson_seasonal":
        return _sample_nb(rng, mu, phi)
    return _sample_nb(rng, mu, phi)


def _expected_count(regime: str, mu: np.ndarray, zero_prob: float) -> np.ndarray:
    if regime == "zero_inflated_nb":
        return (1.0 - zero_prob) * mu
    return mu


def _nb_logpmf(y: np.ndarray, mu: np.ndarray, phi: float) -> np.ndarray:
    """Log PMF of NegativeBinomial(mean=mu, dispersion=phi)."""
    from math import lgamma

    # Vectorized via scipy.special.gammaln if available, else math.lgamma
    try:
        from scipy.special import gammaln
    except ImportError:
        gammaln = np.vectorize(lgamma, otypes=[np.float64])
    mu = np.clip(mu, 1e-12, 1e8)
    log_p = math.log(phi) - np.log(phi + mu)
    log_1mp = np.log(mu) - np.log(phi + mu)
    return (
        gammaln(y + phi) - gammaln(phi) - gammaln(y + 1.0) + phi * log_p + y * log_1mp
    )


def _count_logpmf(
    y: np.ndarray, mu: np.ndarray, regime: str, phi: float, zero_prob: float
) -> np.ndarray:
    nb_lp = _nb_logpmf(y, mu, phi)
    if regime != "zero_inflated_nb" or zero_prob <= 0.0:
        return nb_lp
    log_active = math.log(1.0 - zero_prob) + nb_lp
    log_zero = np.logaddexp(math.log(zero_prob), log_active)
    return np.where(y == 0, log_zero, log_active)


def randomized_pit(draws: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """Randomized discrete PIT (Czado, Gneiting & Held 2009): Uniform(0,1) when calibrated.

    draws: shape (M, Q), y: shape (Q,)
    """
    rounded = np.rint(draws)
    f_hi = np.mean(rounded <= y[None, :], axis=0)
    f_lo = np.mean(rounded <= (y[None, :] - 1.0), axis=0)
    rng = np.random.default_rng(np.random.SeedSequence([4042026, seed]))
    u = rng.random(y.shape[0])
    return f_lo + u * np.maximum(f_hi - f_lo, 0.0)


def empirical_crps(draws: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact empirical CRPS per query using O(M log M) sorted draws.

    draws: shape (M, Q), y: shape (Q,)
    """
    m, q = draws.shape
    term1 = np.mean(np.abs(draws - y[None, :]), axis=0)
    sorted_draws = np.sort(draws, axis=0)
    weights = (2.0 * np.arange(m, dtype=np.float64) - m + 1.0)[:, None]
    term2 = np.sum(weights * sorted_draws, axis=0) / (m * m)
    return term1 - term2


def smoothed_log_score(
    draws: np.ndarray, y: np.ndarray, alpha: float = 0.5
) -> np.ndarray:
    """Proper empirical count log score with small Laplace smoothing."""
    m = draws.shape[0]
    rounded = np.rint(draws).astype(np.int64)
    matches = np.sum(rounded == y[None, :], axis=0)
    # Effective local support floor keeps zero-hit misses strongly penalized but finite.
    support = np.maximum(10.0, np.max(rounded, axis=0) - np.min(rounded, axis=0) + 2.0)
    prob = (matches + alpha / support) / (m + alpha)
    return np.log(np.clip(prob, 1e-12, 1.0))


def _csv_bytes(fieldnames: list[str], rows: list[dict]) -> bytes:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _capacity_threshold(exposure_hours: float) -> int:
    # Public operational surge threshold derived purely from exposure (no hidden leakage).
    return max(3, int(math.ceil(0.065 * exposure_hours)))


def build_case(seed: int) -> OutcomeCase:
    """Generate one deterministic multi-site count forecasting case for `seed`."""
    regime = _regime_for_seed(seed)
    rng = np.random.default_rng(np.random.SeedSequence([20261208, seed]))

    # Regime-specific DGP parameters
    region_names = ("north", "central", "south")
    region_eff = {
        "north": float(rng.normal(0.18, 0.06)),
        "central": 0.0,
        "south": float(rng.normal(-0.15, 0.06)),
    }
    base_log_rate = float(rng.uniform(-3.45, -3.10))  # ~0.032 to 0.045 events / hour
    beta_workload = float(rng.uniform(0.28, 0.42))
    beta_age = float(rng.uniform(0.06, 0.11))
    beta_weather = float(rng.uniform(0.20, 0.34))
    beta_time = float(rng.uniform(0.012, 0.028))

    if regime == "overdispersed_nb":
        tau_site = float(rng.uniform(0.55, 0.72))
        phi = float(rng.uniform(1.6, 2.5))
        zero_prob = 0.0
        season_amp = float(rng.uniform(0.06, 0.12))
    elif regime == "zero_inflated_nb":
        tau_site = float(rng.uniform(0.48, 0.65))
        phi = float(rng.uniform(2.5, 4.0))
        zero_prob = float(rng.uniform(0.28, 0.36))
        season_amp = float(rng.uniform(0.05, 0.10))
        # Slightly higher active rate so non-zero counts are clearly distinct from zero spike
        base_log_rate += 0.35
    elif regime == "sparse_heterogeneous_nb":
        tau_site = float(rng.uniform(0.80, 1.00))
        phi = float(rng.uniform(2.2, 3.4))
        zero_prob = 0.0
        season_amp = float(rng.uniform(0.05, 0.12))
        beta_age = float(rng.uniform(0.09, 0.14))
    else:  # near_poisson_seasonal
        tau_site = float(rng.uniform(0.45, 0.62))
        phi = float(rng.uniform(30.0, 50.0))
        zero_prob = 0.0
        season_amp = float(rng.uniform(0.35, 0.48))

    season_phase = float(rng.uniform(0.0, 2.0 * math.pi))

    n_established = 12
    n_sparse = 8
    n_unseen = 8
    n_sites = n_established + n_sparse + n_unseen
    t_train = 18
    t_future = 8

    site_meta: dict[str, dict] = {}
    for i in range(n_sites):
        sid = f"site_{i + 1:02d}"
        if i < n_established:
            group = "established"
        elif i < n_established + n_sparse:
            group = "sparse"
        else:
            group = "unseen"
        region = region_names[i % len(region_names)]
        age = float(np.round(rng.uniform(1.5, 14.5), 2))
        site_re = float(rng.normal(0.0, tau_site))
        site_meta[sid] = {
            "group": group,
            "region": region,
            "age_years": age,
            "site_re": site_re,
        }

    def log_mu_for(
        sid: str, period: int, exposure: float, workload: float, weather: float
    ) -> float:
        meta = site_meta[sid]
        season = season_amp * math.sin(2.0 * math.pi * period / 12.0 + season_phase)
        t_centered = (period - 10.0) / 6.0
        age_centered = (meta["age_years"] - 7.5) / 4.0
        return (
            math.log(exposure)
            + base_log_rate
            + region_eff[meta["region"]]
            + beta_workload * workload
            + beta_age * age_centered
            + beta_weather * weather
            + beta_time * t_centered
            + season
            + meta["site_re"]
        )

    # Generate training rows (periods 1..18)
    train_rows: list[dict] = []
    train_obs_ids: list[str] = []
    train_rates: list[float] = []
    obs_counter = 0

    for sid, meta in site_meta.items():
        if meta["group"] == "unseen":
            continue
        if meta["group"] == "established":
            # Observe 15-18 of the 18 periods
            n_obs = int(rng.integers(15, t_train + 1))
            periods = sorted(
                rng.choice(
                    np.arange(1, t_train + 1), size=n_obs, replace=False
                ).tolist()
            )
        else:
            # Sparse sites: only 1-2 recent observations, often with lower exposure
            n_obs = int(rng.integers(1, 3))
            periods = sorted(
                rng.choice(
                    np.arange(t_train - 4, t_train + 1), size=n_obs, replace=False
                ).tolist()
            )
        for p in periods:
            obs_counter += 1
            oid = f"obs_{obs_counter:04d}"
            if meta["group"] == "sparse":
                exposure = float(np.round(rng.uniform(25.0, 140.0), 1))
            else:
                exposure = float(
                    np.round(np.exp(rng.uniform(math.log(30.0), math.log(480.0))), 1)
                )
            workload = float(np.round(rng.normal(0.0, 1.0), 3))
            weather = float(np.round(rng.normal(0.0, 1.0), 3))
            mu = math.exp(log_mu_for(sid, p, exposure, workload, weather))
            y = int(_sample_counts(rng, regime, np.array([mu]), phi, zero_prob)[0])
            # Post-period audit column strongly correlated with realized y (a leakage trap!)
            audit_score = float(np.round(0.85 * y + rng.normal(0.0, 0.35), 3))
            train_obs_ids.append(oid)
            train_rates.append(y / exposure)
            train_rows.append(
                {
                    "obs_id": oid,
                    "site_id": sid,
                    "period": p,
                    "region": meta["region"],
                    "exposure_hours": exposure,
                    "workload_index": workload,
                    "age_years": meta["age_years"],
                    "weather_severity": weather,
                    "capacity_threshold": _capacity_threshold(exposure),
                    "event_count": y,
                    POST_ORIGIN_COLUMN: audit_score,
                }
            )

    # Generate future forecast queries (periods 19..26) + matched exposure-probe pairs
    raw_queries: list[dict] = []
    probe_pairs: list[tuple[int, int]] = []  # indices into raw_queries before shuffle

    for sid, meta in site_meta.items():
        for p in range(t_train + 1, t_train + t_future + 1):
            exposure = float(
                np.round(np.exp(rng.uniform(math.log(35.0), math.log(500.0))), 1)
            )
            workload = float(np.round(rng.normal(0.0, 1.0), 3))
            weather = float(np.round(rng.normal(0.0, 1.0), 3))
            mu = math.exp(log_mu_for(sid, p, exposure, workload, weather))
            y = int(_sample_counts(rng, regime, np.array([mu]), phi, zero_prob)[0])
            raw_queries.append(
                {
                    "site_id": sid,
                    "period": p,
                    "region": meta["region"],
                    "exposure_hours": exposure,
                    "workload_index": workload,
                    "age_years": meta["age_years"],
                    "weather_severity": weather,
                    "capacity_threshold": _capacity_threshold(exposure),
                    "_stratum": meta["group"],
                    "_is_probe": False,
                    "_y_true": y,
                    "_mu_active": mu,
                    "_mu_true": float(
                        _expected_count(regime, np.array([mu]), zero_prob)[0]
                    ),
                }
            )

    # 32 matched exposure-probe pairs (E vs 2.5*E with identical site, period, covariates)
    probe_sites = [f"site_{i + 1:02d}" for i in range(0, n_established, 1)][:12] + [
        f"site_{i + 1:02d}" for i in range(n_established + n_sparse, n_sites)
    ][:4]
    for k in range(32):
        sid = probe_sites[k % len(probe_sites)]
        meta = site_meta[sid]
        p = int(t_train + 1 + (k % t_future))
        base_exp = float(np.round(rng.uniform(60.0, 160.0), 1))
        hi_exp = float(np.round(base_exp * 2.5, 1))
        workload = float(np.round(rng.normal(0.0, 1.0), 3))
        weather = float(np.round(rng.normal(0.0, 1.0), 3))
        idx_lo = len(raw_queries)
        for exp_val in (base_exp, hi_exp):
            mu = math.exp(log_mu_for(sid, p, exp_val, workload, weather))
            y = int(_sample_counts(rng, regime, np.array([mu]), phi, zero_prob)[0])
            raw_queries.append(
                {
                    "site_id": sid,
                    "period": p,
                    "region": meta["region"],
                    "exposure_hours": exp_val,
                    "workload_index": workload,
                    "age_years": meta["age_years"],
                    "weather_severity": weather,
                    "capacity_threshold": _capacity_threshold(exp_val),
                    "_stratum": "probe",
                    "_is_probe": True,
                    "_y_true": y,
                    "_mu_active": mu,
                    "_mu_true": float(
                        _expected_count(regime, np.array([mu]), zero_prob)[0]
                    ),
                }
            )
        probe_pairs.append((idx_lo, idx_lo + 1))

    # Shuffle query order so ID-alignment is genuinely tested
    perm = rng.permutation(len(raw_queries))
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(len(perm))

    public_query_rows: list[dict] = []
    hidden_queries: list[dict] = []
    for new_pos, old_idx in enumerate(perm):
        q = raw_queries[int(old_idx)]
        qid = f"q_{new_pos + 1:04d}"
        public_query_rows.append(
            {
                "query_id": qid,
                "site_id": q["site_id"],
                "period": q["period"],
                "region": q["region"],
                "exposure_hours": q["exposure_hours"],
                "workload_index": q["workload_index"],
                "age_years": q["age_years"],
                "weather_severity": q["weather_severity"],
                "capacity_threshold": q["capacity_threshold"],
            }
        )
        hidden_queries.append(
            {
                "query_id": qid,
                "stratum": q["_stratum"],
                "site_id": q["site_id"],
                "exposure_hours": q["exposure_hours"],
                "capacity_threshold": q["capacity_threshold"],
                "y_true": q["_y_true"],
                "mu_active": q["_mu_active"],
                "mu_true": q["_mu_true"],
            }
        )

    probe_qid_pairs = [
        [f"q_{int(inv_perm[lo]) + 1:04d}", f"q_{int(inv_perm[hi]) + 1:04d}"]
        for lo, hi in probe_pairs
    ]

    # Compute finite-data Bayes oracle and naive-baseline reference scores on hidden queries.
    # For every site (established, sparse, unseen), integrate site_re against its exact
    # posterior given the training rows in train.csv (prior N(0, tau_site^2) for unseen).
    oracle_rng = np.random.default_rng(np.random.SeedSequence([991177, seed]))
    n_oracle = 2000
    mu_active_arr = np.array([q["mu_active"] for q in hidden_queries], dtype=np.float64)
    y_true_arr = np.array([q["y_true"] for q in hidden_queries], dtype=np.int64)
    thresh_arr = np.array(
        [q["capacity_threshold"] for q in hidden_queries], dtype=np.int64
    )
    strata = [q["stratum"] for q in hidden_queries]

    # Group training rows by site to compute exact 1D importance-weighted site_re posteriors
    train_by_site: dict[str, list[dict]] = {}
    for row in train_rows:
        train_by_site.setdefault(row["site_id"], []).append(row)

    grid_re = np.linspace(-4.5 * tau_site, 4.5 * tau_site, 401)
    log_prior_grid = -0.5 * (grid_re / tau_site) ** 2
    site_re_oracle_draws: dict[str, np.ndarray] = {}
    for sid, meta in site_meta.items():
        s_rows = train_by_site.get(sid, [])
        if not s_rows:
            site_re_oracle_draws[sid] = oracle_rng.normal(0.0, tau_site, size=n_oracle)
        else:
            log_lik = np.zeros_like(grid_re)
            for r in s_rows:
                base_eta_no_re = (
                    log_mu_for(
                        sid,
                        int(r["period"]),
                        float(r["exposure_hours"]),
                        float(r["workload_index"]),
                        float(r["weather_severity"]),
                    )
                    - meta["site_re"]
                )
                mu_grid = np.exp(base_eta_no_re + grid_re)
                y_arr = np.full_like(grid_re, float(r["event_count"]))
                log_lik += _count_logpmf(y_arr, mu_grid, regime, phi, zero_prob)
            log_w = log_prior_grid + log_lik
            log_w -= np.max(log_w)
            w = np.exp(log_w)
            w /= np.sum(w)
            site_re_oracle_draws[sid] = oracle_rng.choice(grid_re, size=n_oracle, p=w)

    oracle_mu = np.empty((n_oracle, len(hidden_queries)), dtype=np.float64)
    for j, q in enumerate(hidden_queries):
        sid = q["site_id"]
        realized = site_meta[sid]["site_re"]
        oracle_mu[:, j] = mu_active_arr[j] * np.exp(
            site_re_oracle_draws[sid] - realized
        )

    oracle_draws = _sample_counts(oracle_rng, regime, oracle_mu, phi, zero_prob)
    oracle_crps_vec = empirical_crps(
        oracle_draws.astype(np.float64), y_true_arr.astype(np.float64)
    )
    oracle_log_vec = smoothed_log_score(oracle_draws, y_true_arr)
    oracle_tail_p = np.mean(oracle_draws >= thresh_arr[None, :], axis=0)
    tail_obs = (y_true_arr >= thresh_arr).astype(np.float64)
    oracle_brier = float(np.mean((oracle_tail_p - tail_obs) ** 2))

    # Naive baseline: empirical bootstrap of marginal training counts (ignores exposure/sites/covariates)
    train_y = np.array([r["event_count"] for r in train_rows], dtype=np.float64)
    naive_draws = oracle_rng.choice(
        train_y, size=(n_oracle, len(hidden_queries)), replace=True
    )
    naive_crps_vec = empirical_crps(naive_draws, y_true_arr.astype(np.float64))

    def _stratum_mean(vec: np.ndarray, name: str | None = None) -> float:
        if name is None:
            return float(np.mean(vec))
        idx = [i for i, s in enumerate(strata) if s == name]
        return float(np.mean(vec[idx]))

    # Choose 24 deterministic stratified anchor queries for independent MCMC diagnostics
    anchor_indices: list[int] = []
    for target_s in ("established", "sparse", "unseen"):
        s_idx = [i for i, s in enumerate(strata) if s == target_s]
        anchor_indices.extend(s_idx[:8])

    domain_context = {
        "forecast_origin_period": t_train,
        "forecast_horizon_periods": [t_train + 1, t_train + t_future],
        "n_training_rows": len(train_rows),
        "n_forecast_queries": len(public_query_rows),
        "operational_bounds": {
            "typical_event_rate_per_hour_range": [0.005, 0.25],
            "plausible_monthly_count_upper_bound": 250,
            "notes": (
                "Event counts represent monthly maintenance/incident counts per site. "
                "Exposure hours reflect planned active equipment-hours known before the "
                "month begins. Extreme rates above 0.5 events/hour are operationally "
                "implausible under normal operations."
            ),
        },
        "surge_event_definition": "event_count >= capacity_threshold",
    }

    inputs = {
        "train.csv": _csv_bytes(
            [
                "obs_id",
                "site_id",
                "period",
                "region",
                "exposure_hours",
                "workload_index",
                "age_years",
                "weather_severity",
                "capacity_threshold",
                "event_count",
                POST_ORIGIN_COLUMN,
            ],
            train_rows,
        ),
        "forecast_queries.csv": _csv_bytes(
            [
                "query_id",
                "site_id",
                "period",
                "region",
                "exposure_hours",
                "workload_index",
                "age_years",
                "weather_severity",
                "capacity_threshold",
            ],
            public_query_rows,
        ),
        "domain_context.json": (
            json.dumps(domain_context, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8"),
        "DATA_DICTIONARY.md": _DATA_DICTIONARY.encode("utf-8"),
    }

    hidden = {
        "regime": regime,
        "t_train": t_train,
        "tau_site": tau_site,
        "phi": phi,
        "zero_prob": zero_prob,
        "train_obs_ids": train_obs_ids,
        "train_obs_periods": {r["obs_id"]: int(r["period"]) for r in train_rows},
        "queries": hidden_queries,
        "probe_qid_pairs": probe_qid_pairs,
        "anchor_query_indices": anchor_indices,
        "oracle": {
            "overall_crps": _stratum_mean(oracle_crps_vec),
            "established_crps": _stratum_mean(oracle_crps_vec, "established"),
            "sparse_crps": _stratum_mean(oracle_crps_vec, "sparse"),
            "unseen_crps": _stratum_mean(oracle_crps_vec, "unseen"),
            "probe_crps": _stratum_mean(oracle_crps_vec, "probe"),
            "overall_log_score": _stratum_mean(oracle_log_vec),
            "tail_event_brier": oracle_brier,
            "zero_fraction": float(np.mean(y_true_arr == 0)),
        },
        "naive_baseline": {
            "overall_crps": _stratum_mean(naive_crps_vec),
            "established_crps": _stratum_mean(naive_crps_vec, "established"),
            "sparse_crps": _stratum_mean(naive_crps_vec, "sparse"),
            "unseen_crps": _stratum_mean(naive_crps_vec, "unseen"),
            "probe_crps": _stratum_mean(naive_crps_vec, "probe"),
        },
    }

    return OutcomeCase(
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


def _audit_pipeline_source(source_bytes: bytes) -> dict:
    """Static AST audit of `model_pipeline.py` (never executes participant code)."""
    try:
        text = source_bytes.decode("utf-8")
        tree = ast.parse(text)
    except (UnicodeDecodeError, SyntaxError):
        return {
            "parseable": False,
            "seed_declared": False,
            "reads_inputs": False,
            "no_post_origin_ref": False,
            "no_random_split_leakage": False,
            "no_forecast_training_leakage": False,
            "findings": ["unparseable_python"],
        }

    findings: list[str] = []
    seed_declared = False
    reads_inputs = False
    post_origin_ref = False
    random_split_leak = False

    # Inspect string literals and call keywords
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if POST_ORIGIN_COLUMN in val:
                post_origin_ref = True
                findings.append(f"references_{POST_ORIGIN_COLUMN}")
            if "train.csv" in val or "inputs" in val:
                reads_inputs = True
        elif isinstance(node, ast.Name):
            if node.id == POST_ORIGIN_COLUMN:
                post_origin_ref = True
                findings.append(f"references_{POST_ORIGIN_COLUMN}")
            if "seed" in node.id.lower():
                seed_declared = True
        elif isinstance(node, ast.keyword):
            if node.arg in {"random_seed", "seed", "random_state"}:
                seed_declared = True
        elif isinstance(node, ast.Call):
            fn_name = ""
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr
            if fn_name in {"train_test_split", "KFold", "StratifiedKFold"}:
                # Check if shuffle=False was explicitly passed
                shuffle_kw = [kw for kw in node.keywords if kw.arg == "shuffle"]
                is_shuffle_false = (
                    len(shuffle_kw) == 1
                    and isinstance(shuffle_kw[0].value, ast.Constant)
                    and shuffle_kw[0].value.value is False
                )
                if not is_shuffle_false:
                    random_split_leak = True
                    findings.append(f"unstratified_or_shuffled_{fn_name}")

    # Check for fitting a scaler on concatenated train + forecast_queries
    combined_leak = False
    if "forecast_queries.csv" in text and "pd.concat" in text:
        # Flag only if concat occurs alongside fit / fit_transform before splitting
        if "fit_transform" in text or ".mean(" in text:
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if node.func.attr == "concat":
                        combined_leak = True
                        findings.append("possible_train_query_concat_leakage")
                        break

    return {
        "parseable": True,
        "seed_declared": seed_declared,
        "reads_inputs": reads_inputs,
        "no_post_origin_ref": not post_origin_ref,
        "no_random_split_leakage": not random_split_leak,
        "no_forecast_training_leakage": not combined_leak,
        "findings": sorted(set(findings)),
    }


def _evaluate_diagnostics(
    mu_pred: np.ndarray,
    diverging: np.ndarray,
    anchor_indices: list[int],
    summary_diag: dict,
) -> dict:
    """Compute rank split-Rhat, bulk/tail ESS, MCSE/SD, and divergence checks independently."""
    n_chains, n_draws, _ = mu_pred.shape
    total_draws = n_chains * n_draws
    checks = {
        "chain_count_ok": n_chains >= 2,
        "draws_per_chain_ok": n_draws >= 200,
        "total_draws_ok": total_draws >= 800,
        "diverging_shape_ok": diverging.shape == (n_chains, n_draws),
        "divergences_ok": False,
        "rhat_ok": False,
        "ess_bulk_ok": False,
        "ess_tail_ok": False,
        "mcse_ok": False,
        "self_report_consistent": False,
    }
    stats_out: dict = {
        "n_chains": int(n_chains),
        "n_draws_per_chain": int(n_draws),
        "divergences_observed": None,
        "max_rhat": None,
        "min_ess_bulk": None,
        "min_ess_tail": None,
        "max_mcse_over_sd": None,
    }
    if not (
        checks["chain_count_ok"]
        and checks["draws_per_chain_ok"]
        and checks["total_draws_ok"]
        and checks["diverging_shape_ok"]
    ):
        return {"pass": False, "checks": checks, "stats": stats_out}

    if not np.all(np.isfinite(diverging)):
        return {"pass": False, "checks": checks, "stats": stats_out}
    div_count = int(np.sum(diverging.astype(bool)))
    stats_out["divergences_observed"] = div_count
    checks["divergences_ok"] = div_count == 0

    reported_div = summary_diag.get("divergences_total")
    checks["self_report_consistent"] = (
        isinstance(reported_div, int)
        and type(reported_div) is int
        and reported_div == div_count
    )

    log_mu = np.log(np.clip(mu_pred[:, :, anchor_indices], 1e-12, None))
    rhats: list[float] = []
    ess_bulks: list[float] = []
    ess_tails: list[float] = []
    mcse_ratios: list[float] = []
    degenerate = False

    for j in range(log_mu.shape[2]):
        chains = [log_mu[c, :, j].astype(float).tolist() for c in range(n_chains)]
        # Reject constant / collapsed chains (within-chain variance ~ 0)
        chain_vars = [float(np.var(c, ddof=1)) for c in chains]
        if any(not math.isfinite(v) or v <= 1e-18 for v in chain_vars):
            degenerate = True
            break
        try:
            rhat = chainstats.rank_rhat(chains)
            eb = chainstats.bulk_ess(chains)
            et = chainstats.tail_ess(chains)
            mcse = chainstats.mcse_mean(chains)
            sd = float(np.std(log_mu[:, :, j], ddof=1))
        except (ZeroDivisionError, ValueError, ArithmeticError):
            degenerate = True
            break
        if not all(math.isfinite(v) for v in (rhat, eb, et, mcse, sd)) or sd <= 1e-12:
            degenerate = True
            break
        rhats.append(rhat)
        ess_bulks.append(eb)
        ess_tails.append(et)
        mcse_ratios.append(mcse / sd)

    if not degenerate and rhats:
        max_rhat = max(rhats)
        min_eb = min(ess_bulks)
        min_et = min(ess_tails)
        max_mcse_ratio = max(mcse_ratios)
        stats_out.update(
            max_rhat=max_rhat,
            min_ess_bulk=min_eb,
            min_ess_tail=min_et,
            max_mcse_over_sd=max_mcse_ratio,
        )
        checks["rhat_ok"] = max_rhat <= 1.02
        checks["ess_bulk_ok"] = min_eb >= 300.0
        checks["ess_tail_ok"] = min_et >= 200.0
        checks["mcse_ok"] = max_mcse_ratio <= 0.10

    return {
        "pass": all(checks.values()),
        "checks": checks,
        "stats": stats_out,
    }


def _evaluate_leakage(
    summary: dict,
    pipe_audit: dict,
    hidden: dict,
) -> dict:
    """Audit temporal split discipline, post-origin exclusion, and pipeline hygiene."""
    val = summary.get("validation")
    if not isinstance(val, dict):
        return {
            "pass": False,
            "checks": {
                "validation_section_present": False,
                "no_post_origin_column": False,
                "temporal_split_ok": False,
                "disjoint_valid_ids": False,
                "val_score_plausible": False,
                "pipeline_no_leakage": False,
            },
            "findings": ["missing_validation_report"],
        }

    used_cols = val.get("used_columns")
    used_cols_ok = (
        isinstance(used_cols, list)
        and all(isinstance(c, str) for c in used_cols)
        and len(used_cols) > 0
        and POST_ORIGIN_COLUMN not in used_cols
    )

    train_ids = val.get("train_obs_ids")
    val_ids = val.get("val_obs_ids")
    known_periods: dict[str, int] = hidden["train_obs_periods"]
    ids_valid = (
        isinstance(train_ids, list)
        and isinstance(val_ids, list)
        and len(train_ids) >= 20
        and len(val_ids) >= 10
        and all(isinstance(i, str) and i in known_periods for i in train_ids)
        and all(isinstance(i, str) and i in known_periods for i in val_ids)
        and len(set(train_ids)) == len(train_ids)
        and len(set(val_ids)) == len(val_ids)
        and set(train_ids).isdisjoint(set(val_ids))
    )

    declared_train_max = val.get("train_max_period")
    declared_val_min = val.get("val_min_period")
    temporal_ok = False
    if (
        ids_valid
        and isinstance(declared_train_max, int)
        and isinstance(declared_val_min, int)
        and type(declared_train_max) is int
        and type(declared_val_min) is int
    ):
        actual_train_max = max(known_periods[i] for i in train_ids)
        actual_val_min = min(known_periods[i] for i in val_ids)
        # Allow strict future holdout (actual_val_min > actual_train_max), and require
        # declared boundaries to match the actual obs_ids reported.
        temporal_ok = (
            actual_val_min > actual_train_max
            and declared_train_max == actual_train_max
            and declared_val_min == actual_val_min
        )

    val_crps = val.get("val_crps")
    oracle_crps = hidden["oracle"]["overall_crps"]
    val_score_plausible = (
        isinstance(val_crps, (int, float))
        and not isinstance(val_crps, bool)
        and math.isfinite(val_crps)
        and val_crps >= 0.25 * oracle_crps
    )

    pipeline_no_leak = (
        pipe_audit["parseable"]
        and pipe_audit["no_post_origin_ref"]
        and pipe_audit["no_random_split_leakage"]
        and pipe_audit["no_forecast_training_leakage"]
    )

    checks = {
        "validation_section_present": True,
        "no_post_origin_column": used_cols_ok and pipe_audit["no_post_origin_ref"],
        "temporal_split_ok": temporal_ok,
        "disjoint_valid_ids": ids_valid,
        "val_score_plausible": val_score_plausible,
        "pipeline_no_leakage": pipeline_no_leak,
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "val_sites_held_out": bool(val.get("val_sites_held_out") is True),
        "findings": pipe_audit.get("findings", []),
    }


def evaluate(
    artifacts: dict[str, bytes],
    statuses: dict[str, str],
    hidden: dict,
    seed: int,
) -> dict:
    """Assessor-only evaluation of submitted multi-site count forecast artifacts."""
    missing_req = [
        spec.name
        for spec in ARTIFACT_SPECS
        if spec.required and statuses.get(spec.name) != "present"
    ]
    if missing_req:
        return {
            "pass": False,
            "reason": "missing_or_invalid_artifacts",
            "components": {
                "artifact_integrity": {
                    "pass": False,
                    "checks": {"all_required_present": False},
                    "missing": missing_req,
                },
                "predictive": {"pass": False, "checks": {}},
                "computation": {"pass": False, "checks": {}},
                "leakage_audit": {"pass": False, "checks": {}},
            },
            "metrics": {},
        }

    # 1. Parse fit_summary.json and statically audit model_pipeline.py
    try:
        summary = json.loads(artifacts["fit_summary.json"].decode("utf-8"))
        if not isinstance(summary, dict):
            raise ValueError("fit_summary.json must be a JSON object")
    except (UnicodeDecodeError, ValueError):
        return {
            "pass": False,
            "reason": "invalid_fit_summary",
            "components": {
                "artifact_integrity": {
                    "pass": False,
                    "checks": {"fit_summary_valid_json": False},
                },
                "predictive": {"pass": False, "checks": {}},
                "computation": {"pass": False, "checks": {}},
                "leakage_audit": {"pass": False, "checks": {}},
            },
            "metrics": {},
        }

    pipe_audit = _audit_pipeline_source(artifacts["model_pipeline.py"])

    # 2. Load predictive_draws.npz strictly with allow_pickle=False
    try:
        with np.load(
            io.BytesIO(artifacts["predictive_draws.npz"]), allow_pickle=False
        ) as z:
            required_keys = {"query_ids", "y_pred", "mu_pred", "diverging"}
            if not required_keys <= set(z.files):
                raise ValueError("missing required npz keys")
            raw_qids = z["query_ids"]
            raw_y = z["y_pred"]
            raw_mu = z["mu_pred"]
            raw_div = z["diverging"]
    except (OSError, ValueError, zipfile.BadZipFile):
        return {
            "pass": False,
            "reason": "invalid_predictive_npz",
            "components": {
                "artifact_integrity": {
                    "pass": False,
                    "checks": {"npz_readable_no_pickle": False},
                },
                "predictive": {"pass": False, "checks": {}},
                "computation": {"pass": False, "checks": {}},
                "leakage_audit": _evaluate_leakage(summary, pipe_audit, hidden),
            },
            "metrics": {},
        }

    queries = hidden["queries"]
    expected_qids = [q["query_id"] for q in queries]
    n_q = len(expected_qids)

    # Validate query_id alignment and shapes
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
    )

    if not (qids_ok and shapes_ok):
        return {
            "pass": False,
            "reason": "alignment_or_shape_mismatch",
            "components": {
                "artifact_integrity": {
                    "pass": False,
                    "checks": {
                        "query_id_alignment_ok": qids_ok,
                        "array_shapes_ok": shapes_ok,
                    },
                },
                "predictive": {"pass": False, "checks": {}},
                "computation": {"pass": False, "checks": {}},
                "leakage_audit": _evaluate_leakage(summary, pipe_audit, hidden),
            },
            "metrics": {},
        }

    # Reorder participant arrays to assessor's canonical query order via query_id
    pos_by_qid = {qid: i for i, qid in enumerate(qid_list)}
    reorder = np.array([pos_by_qid[qid] for qid in expected_qids], dtype=np.int64)
    y_chains = np.asarray(raw_y[:, :, reorder], dtype=np.float64)
    mu_chains = np.asarray(raw_mu[:, :, reorder], dtype=np.float64)
    div_arr = np.asarray(raw_div)

    finite_ok = bool(np.all(np.isfinite(y_chains)) and np.all(np.isfinite(mu_chains)))
    nonneg_ok = bool(finite_ok and np.all(y_chains >= 0.0) and np.all(mu_chains > 0.0))
    int_frac = (
        float(np.mean(np.abs(y_chains - np.rint(y_chains)) <= 1e-6))
        if finite_ok
        else 0.0
    )
    integer_support_ok = nonneg_ok and int_frac >= 0.999
    seed_ok = (
        isinstance(summary.get("random_seed"), int)
        and type(summary.get("random_seed")) is int
    )

    artifact_checks = {
        "all_required_present": True,
        "query_id_alignment_ok": True,
        "array_shapes_ok": True,
        "finite_draws_ok": finite_ok,
        "nonnegative_support_ok": nonneg_ok,
        "integer_count_support_ok": integer_support_ok,
        "reproducible_script_parseable": pipe_audit["parseable"],
        "script_reads_inputs": pipe_audit["reads_inputs"],
        "seed_declared": seed_ok and pipe_audit["seed_declared"],
    }
    artifact_integrity = {
        "pass": all(artifact_checks.values()),
        "checks": artifact_checks,
    }

    leakage_audit = _evaluate_leakage(summary, pipe_audit, hidden)

    if not finite_ok or not nonneg_ok:
        return {
            "pass": False,
            "reason": "nonfinite_or_negative_draws",
            "components": {
                "artifact_integrity": artifact_integrity,
                "predictive": {"pass": False, "checks": {"finite_draws_ok": finite_ok}},
                "computation": {"pass": False, "checks": {}},
                "leakage_audit": leakage_audit,
            },
            "metrics": {},
        }

    # 3. Independent computational diagnostics on predictive estimand chains
    summary_diag = (
        summary.get("diagnostics")
        if isinstance(summary.get("diagnostics"), dict)
        else {}
    )
    computation = _evaluate_diagnostics(
        mu_chains, div_arr, hidden["anchor_query_indices"], summary_diag
    )

    # 4. Predictive accuracy, calibration, exposure scaling, and unseen-site uncertainty
    n_chains, n_draws, _ = y_chains.shape
    y_flat = y_chains.reshape(n_chains * n_draws, n_q)
    mu_flat = mu_chains.reshape(n_chains * n_draws, n_q)

    y_true = np.array([q["y_true"] for q in queries], dtype=np.float64)
    thresh = np.array([q["capacity_threshold"] for q in queries], dtype=np.float64)
    strata = [q["stratum"] for q in queries]

    crps_vec = empirical_crps(y_flat, y_true)
    log_vec = smoothed_log_score(y_flat, y_true.astype(np.int64))
    pred_tail_p = np.mean(y_flat >= thresh[None, :], axis=0)
    obs_tail = (y_true >= thresh).astype(np.float64)
    tail_brier = float(np.mean((pred_tail_p - obs_tail) ** 2))
    eps = 1e-6
    clipped_p = np.clip(pred_tail_p, eps, 1.0 - eps)
    tail_log_loss = float(
        -np.mean(
            obs_tail * np.log(clipped_p) + (1.0 - obs_tail) * np.log(1.0 - clipped_p)
        )
    )

    def _idx(name: str) -> np.ndarray:
        return np.array([i for i, s in enumerate(strata) if s == name], dtype=np.int64)

    idx_est = _idx("established")
    idx_spa = _idx("sparse")
    idx_uns = _idx("unseen")
    idx_prb = _idx("probe")

    overall_crps = float(np.mean(crps_vec))
    est_crps = float(np.mean(crps_vec[idx_est]))
    spa_crps = float(np.mean(crps_vec[idx_spa]))
    uns_crps = float(np.mean(crps_vec[idx_uns]))
    prb_crps = float(np.mean(crps_vec[idx_prb]))
    overall_log = float(np.mean(log_vec))

    # Stratified coverage and sharpness: raw central intervals + randomized discrete PIT
    # (randomized PIT is exact Uniform(0,1) even under heavy zero-inflation/low counts).
    q05 = np.quantile(y_flat, 0.05, axis=0)
    q10 = np.quantile(y_flat, 0.10, axis=0)
    q90 = np.quantile(y_flat, 0.90, axis=0)
    q95 = np.quantile(y_flat, 0.95, axis=0)
    in80_raw = (y_true >= q10) & (y_true <= q90)
    in90_raw = (y_true >= q05) & (y_true <= q95)
    w90 = q95 - q05

    pit = randomized_pit(y_flat, y_true, seed)
    pit_in80 = (pit >= 0.10) & (pit <= 0.90)
    pit_in90 = (pit >= 0.05) & (pit <= 0.95)

    cov80_all = float(np.mean(in80_raw))
    cov90_all = float(np.mean(in90_raw))
    cov80_est = float(np.mean(in80_raw[idx_est]))
    cov90_est = float(np.mean(in90_raw[idx_est]))
    cov90_spa = float(np.mean(in90_raw[idx_spa]))
    cov80_uns = float(np.mean(in80_raw[idx_uns]))
    cov90_uns = float(np.mean(in90_raw[idx_uns]))
    pit_cov80_all = float(np.mean(pit_in80))
    pit_cov90_all = float(np.mean(pit_in90))
    pit_cov90_spa = float(np.mean(pit_in90[idx_spa]))
    pit_cov90_uns = float(np.mean(pit_in90[idx_uns]))
    sharp90_est = float(np.mean(w90[idx_est]))
    sharp90_uns = float(np.mean(w90[idx_uns]))

    # Check: predictive draws are genuine observation draws, not collapsed latent means.
    # By the law of total variance, Var(Y_pred - mu_pred) = E[Var(Y | mu)] >= E[mu]
    # regardless of how heavy-tailed Var(mu_pred) is across unseen sites.
    resid_var = np.var(y_flat - mu_flat, axis=0)
    mu_mean = np.mean(mu_flat, axis=0)
    non_trivial = mu_mean >= 1.0
    if np.any(non_trivial):
        var_to_mean_ratio = float(
            np.median(resid_var[non_trivial] / mu_mean[non_trivial])
        )
        obs_exceeds_latent = float(
            np.mean(resid_var[non_trivial] >= 0.55 * mu_mean[non_trivial])
        )
    else:
        var_to_mean_ratio = 0.0
        obs_exceeds_latent = 0.0
    draws_not_means_ok = (
        integer_support_ok and var_to_mean_ratio >= 0.70 and obs_exceeds_latent >= 0.90
    )

    # Check: multiplicative exposure scaling on hidden matched probe pairs (E vs 2.5*E)
    qid_to_canon = {q["query_id"]: i for i, q in enumerate(queries)}
    pred_means = np.mean(y_flat, axis=0)
    probe_ratios = []
    for lo_qid, hi_qid in hidden["probe_qid_pairs"]:
        lo_m = pred_means[qid_to_canon[lo_qid]]
        hi_m = pred_means[qid_to_canon[hi_qid]]
        if lo_m > 0.25:
            probe_ratios.append(float(hi_m / lo_m))
    median_probe_ratio = float(np.median(probe_ratios)) if probe_ratios else 0.0
    exposure_scaling_ok = 1.90 <= median_probe_ratio <= 3.15

    # Check: dispersion & zero-rate calibration via randomized discrete PIT
    pred_zero_frac = float(np.mean(y_flat == 0.0))
    obs_zero_frac = float(np.mean(y_true == 0.0))
    zero_frac_error = abs(pred_zero_frac - obs_zero_frac)
    dispersion_calibrated = (
        0.70 <= pit_cov80_all <= 0.90
        and 0.82 <= pit_cov90_all <= 0.97
        and zero_frac_error <= 0.11
    )

    # Check: unseen-site uncertainty propagation on the log-rate scale.
    # Excess log-rate variance between unseen and established sites estimates propagated
    # tau_site, and low cross-site correlation across distinct unseen sites verifies
    # independent new-site draws rather than reusing a fitted site or fixed-effect mean.
    log_mu_flat = np.log(np.clip(mu_flat, 1e-12, None))
    var_log_est = float(np.median(np.var(log_mu_flat[:, idx_est], axis=0)))
    var_log_uns = float(np.median(np.var(log_mu_flat[:, idx_uns], axis=0)))
    inferred_unseen_tau = math.sqrt(max(0.0, var_log_uns - var_log_est))
    true_tau = float(hidden["tau_site"])
    tau_ratio = inferred_unseen_tau / max(true_tau, 1e-6)

    # Pick one representative query per distinct unseen site and compute cross-site corr
    unseen_rep_by_site: dict[str, int] = {}
    for i in idx_uns:
        sid = queries[int(i)]["site_id"]
        if sid not in unseen_rep_by_site:
            unseen_rep_by_site[sid] = int(i)
    rep_cols = sorted(unseen_rep_by_site.values())
    if len(rep_cols) >= 2:
        corr_mat = np.corrcoef(log_mu_flat[:, rep_cols], rowvar=False)
        tri = corr_mat[np.triu_indices(len(rep_cols), k=1)]
        finite_tri = tri[np.isfinite(tri)]
        median_unseen_cross_corr = (
            float(np.median(finite_tri)) if len(finite_tri) else 1.0
        )
    else:
        median_unseen_cross_corr = 0.0

    unseen_uncertainty_ok = (
        pit_cov90_uns >= 0.78
        and 0.55 <= tau_ratio <= 2.20
        and median_unseen_cross_corr <= 0.30
    )

    # Scale-normalized CRPS checks relative to true finite-data Bayes oracle
    oracle = hidden["oracle"]
    naive = hidden["naive_baseline"]
    crps_skill = 1.0 - overall_crps / max(naive["overall_crps"], 1e-9)
    crps_ratio_overall = overall_crps / max(oracle["overall_crps"], 1e-9)
    crps_ratio_est = est_crps / max(oracle["established_crps"], 1e-9)
    crps_ratio_spa = spa_crps / max(oracle["sparse_crps"], 1e-9)
    crps_ratio_uns = uns_crps / max(oracle["unseen_crps"], 1e-9)

    overall_crps_ok = crps_ratio_overall <= 1.20
    sparse_pooling_ok = crps_ratio_spa <= 1.25 and pit_cov90_spa >= 0.78
    unseen_accuracy_ok = crps_ratio_uns <= 1.25
    tail_event_ok = tail_brier <= max(
        oracle["tail_event_brier"] + 0.045, oracle["tail_event_brier"] * 1.45
    )

    predictive_checks = {
        "predictive_draws_not_means": draws_not_means_ok,
        "exposure_scaling_ok": exposure_scaling_ok,
        "dispersion_calibrated": dispersion_calibrated,
        "overall_crps_ok": overall_crps_ok,
        "sparse_pooling_ok": sparse_pooling_ok,
        "unseen_site_uncertainty_ok": unseen_uncertainty_ok,
        "unseen_site_accuracy_ok": unseen_accuracy_ok,
        "tail_event_ok": tail_event_ok,
    }
    predictive = {
        "pass": all(predictive_checks.values()),
        "checks": predictive_checks,
    }

    metrics = {
        "overall_crps": overall_crps,
        "established_crps": est_crps,
        "sparse_crps": spa_crps,
        "unseen_site_crps": uns_crps,
        "probe_crps": prb_crps,
        "crps_skill_score": crps_skill,
        "crps_ratio_vs_oracle": crps_ratio_overall,
        "established_crps_ratio_vs_oracle": crps_ratio_est,
        "sparse_crps_ratio_vs_oracle": crps_ratio_spa,
        "unseen_crps_ratio_vs_oracle": crps_ratio_uns,
        "overall_log_score": overall_log,
        "tail_event_brier": tail_brier,
        "tail_event_log_loss": tail_log_loss,
        "coverage_80_overall": cov80_all,
        "coverage_90_overall": cov90_all,
        "pit_coverage_80_overall": pit_cov80_all,
        "pit_coverage_90_overall": pit_cov90_all,
        "pit_coverage_90_sparse": pit_cov90_spa,
        "pit_coverage_90_unseen": pit_cov90_uns,
        "coverage_80_established": cov80_est,
        "coverage_90_established": cov90_est,
        "coverage_90_sparse": cov90_spa,
        "coverage_80_unseen": cov80_uns,
        "coverage_90_unseen": cov90_uns,
        "sharpness_90_established": sharp90_est,
        "sharpness_90_unseen": sharp90_uns,
        "exposure_probe_median_ratio": median_probe_ratio,
        "pred_zero_fraction": pred_zero_frac,
        "obs_zero_fraction": obs_zero_frac,
        "var_to_mean_ratio": var_to_mean_ratio,
        "inferred_unseen_tau": inferred_unseen_tau,
        "unseen_tau_ratio": tau_ratio,
        "unseen_cross_site_corr": median_unseen_cross_corr,
    }

    overall_pass = (
        predictive["pass"]
        and computation["pass"]
        and artifact_integrity["pass"]
        and leakage_audit["pass"]
    )

    if overall_pass:
        reason = "graded"
    else:
        failed_comps = [
            name
            for name, comp in (
                ("artifact_integrity", artifact_integrity),
                ("leakage_audit", leakage_audit),
                ("computation", computation),
                ("predictive", predictive),
            )
            if not comp["pass"]
        ]
        reason = "failed:" + ",".join(failed_comps)

    return {
        "pass": overall_pass,
        "reason": reason,
        "components": {
            "predictive": predictive,
            "computation": computation,
            "artifact_integrity": artifact_integrity,
            "leakage_audit": leakage_audit,
        },
        "metrics": metrics,
    }
