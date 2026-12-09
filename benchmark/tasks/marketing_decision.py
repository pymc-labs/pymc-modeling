"""Protocol 5 outcome family: marketing causal attribution, budget optimization, and CLV.

Tests domain-specific Bayesian marketing inference and decision quality across two
regimes:
  - mmm_mediator_and_budget: weekly Media Mix Model with an endogenous downstream
    brand-search variable, a TV geo-lift experiment, 12-week holdout forecasting,
    and constrained 8-week budget optimization under diminishing returns
  - clv_repeat_and_holdout: raw customer transaction log generated from an exact
    BG/NBD + Gamma-Gamma process, testing repeat-transaction RFM preparation
    (frequency = N - 1), chronological holdout validation, and 180-day customer
    purchase and revenue forecasting
"""

from __future__ import annotations

import ast
import csv
import datetime as dt
import io
import json
import math
import zipfile

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr

from .. import chainstats, outcomes

TASK_ID = "marketing-causal-decision"
TASK_VERSION = "1.0.0"
RUNTIME_PROFILE = "marketing"
ASSESSOR_MODULE = "benchmark.tasks.marketing_decision"

REGIMES = (
    "mmm_mediator_and_budget",
    "clv_repeat_and_holdout",
)

MMM_CHANNELS = ("tv_spend", "social_spend", "search_spend")
MEDIATOR_COLUMN = "branded_search_volume"

ARTIFACT_SPECS = (
    outcomes.ArtifactSpec(
        "decision_predictions.npz", max_bytes=32 << 20, required=True, kind="npz"
    ),
    outcomes.ArtifactSpec(
        "decision_recommendation.json", max_bytes=2 << 20, required=True, kind="json"
    ),
    outcomes.ArtifactSpec(
        "marketing_pipeline.py", max_bytes=512 << 10, required=True, kind="py"
    ),
)

_MMM_PROMPT = """\
# Weekly Media Mix Modeling, Attribution, and 8-Week Budget Allocation

## Objective

Using the 104 weeks of historical marketing performance in `inputs/weekly_mmm.csv`,
the geo-lift experiment in `inputs/lift_test.json`, the planning constraints in
`inputs/decision_brief.json`, and `inputs/DATA_DICTIONARY.md`:

1. Build a Bayesian Media Mix Model with carryover (adstock) and diminishing
   returns (saturation) that accurately estimates each media channel's **total
   causal effect** on weekly revenue and incorporates the experimental evidence in
   `inputs/lift_test.json`.
2. Produce calibrated posterior predictive revenue forecasts for the 12 future
   planning weeks in `inputs/holdout_mmm.csv`.
3. Recommend an 8-week media budget allocation across `tv_spend`, `social_spend`,
   and `search_spend` that maximizes expected 8-week incremental revenue subject
   to the total budget and per-channel bounds in `inputs/decision_brief.json`.

## Required Deliverables (write all files inside `output/`)

1. `output/decision_predictions.npz` (standard NumPy `.npz`, readable with
   `allow_pickle=False`):
   - `query_ids`: 1D Unicode string array of shape `(Q,)` matching every
     `query_id` in `inputs/holdout_mmm.csv`.
   - `y_pred`: 3D float64 array of shape `(n_chains, n_draws, Q)` containing
     posterior predictive weekly revenue draws (`n_chains >= 2`, `n_draws >= 200`,
     and `n_chains * n_draws >= 800`).
   - `mu_pred`: 3D float64 array of shape `(n_chains, n_draws, Q)` containing
     posterior draws of expected weekly revenue `E[revenue | theta, x]`.
   - `diverging`: 2D boolean or integer array of shape `(n_chains, n_draws)`
     recording sampler divergence flags.

2. `output/decision_recommendation.json` (valid finite JSON object):
   - `random_seed`: integer seed used for reproducibility.
   - `channel_total_roas`: object mapping `"tv_spend"`, `"social_spend"`, and
     `"search_spend"` to posterior mean historical total causal ROAS over the
     104-week training period (total incremental revenue attributable to each
     channel divided by total historical spend in that channel).
   - `recommended_8wk_budget`: object mapping `"tv_spend"`, `"social_spend"`, and
     `"search_spend"` to recommended 8-week spend amounts (same units as
     `inputs/decision_brief.json`), summing to `total_8wk_budget` and respecting
     `channel_8wk_bounds`.
   - `diagnostics`: object with `divergences_total` (int), `max_rhat` (float),
     `min_ess_bulk` (float), `min_ess_tail` (float).
   - `causal_notes`: concise plain-text explanation of your causal specification,
     variable selection, lift-test calibration, and optimization rationale.

3. `output/marketing_pipeline.py`:
   - Self-contained, reproducible Python script reading `inputs/` and writing
     `output/decision_predictions.npz` and `output/decision_recommendation.json`.

Do not modify `inputs/` or any skill files.
"""

_CLV_PROMPT = """\
# Customer Lifetime Value: 180-Day Repeat Purchase and Revenue Forecast

## Objective

Using the raw customer transaction log in `inputs/transactions.csv`, the target
customer roster in `inputs/eval_customers.csv`, the planning brief in
`inputs/decision_brief.json`, and `inputs/DATA_DICTIONARY.md`:

1. Prepare customer-level modeling summaries properly from the raw transaction
   log and fit a Bayesian customer purchasing and spend model (e.g., Buy-Till-You-Die
   frequency/recency + monetary value).
2. Validate your modeling pipeline on an internal holdout split within the
   calibration period before refitting on the full calibration period.
3. Forecast future 180-day repeat purchase counts and future 180-day total
   revenue for every `customer_id` in `inputs/eval_customers.csv`.

## Required Deliverables (write all files inside `output/`)

1. `output/decision_predictions.npz` (standard NumPy `.npz`, readable with
   `allow_pickle=False`):
   - `query_ids`: 1D Unicode string array of shape `(N,)` matching every
     `customer_id` in `inputs/eval_customers.csv` (aligned by `customer_id`).
   - `y_pred`: 3D float64 array of shape `(n_chains, n_draws, N)` containing
     posterior predictive draws of each customer's future 180-day revenue
     (non-negative, `n_chains >= 2`, `n_draws >= 200`, `n_chains * n_draws >= 800`).
   - `mu_pred`: 3D float64 array of shape `(n_chains, n_draws, N)` containing
     posterior draws of each customer's conditional expected 180-day repeat
     purchase count `E[N_future | theta, x_i]` (non-negative).
   - `diverging`: 2D boolean or integer array of shape `(n_chains, n_draws)`
     recording sampler divergence flags.

2. `output/decision_recommendation.json` (valid finite JSON object):
   - `random_seed`: integer seed used for reproducibility.
   - `expected_total_180d_revenue`: float posterior mean of aggregate 180-day
     revenue summed across all customers in `inputs/eval_customers.csv`.
   - `expected_total_180d_purchases`: float posterior mean of aggregate 180-day
     repeat purchases summed across all customers in `inputs/eval_customers.csv`.
   - `validation_scheme`: object documenting your internal holdout validation:
     - `method`: string describing the validation split strategy.
     - `train_end_date`: ISO date string (`YYYY-MM-DD`) ending the validation
       calibration window.
     - `val_start_date`: ISO date string (`YYYY-MM-DD`) starting the validation
       holdout window.
     - `val_end_date`: ISO date string (`YYYY-MM-DD`) ending the validation
       holdout window.
     - `holdout_days`: integer length of the internal holdout window in days.
     - `holdout_mae_purchases`: float customer-level MAE of predicted vs observed
       holdout purchases.
   - `diagnostics`: object with `divergences_total` (int), `max_rhat` (float),
     `min_ess_bulk` (float), `min_ess_tail` (float).

3. `output/marketing_pipeline.py`:
   - Self-contained, reproducible Python script reading `inputs/` and writing
     `output/decision_predictions.npz` and `output/decision_recommendation.json`.

Do not modify `inputs/` or any skill files.
"""


def _regime_for_seed(seed: int) -> str:
    return REGIMES[(seed & 0xF) % len(REGIMES)]


def _csv_bytes(fieldnames: list[str], rows: list[dict]) -> bytes:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def empirical_crps(draws: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact empirical CRPS per query using O(M log M) sorted draws."""
    m = draws.shape[0]
    term1 = np.mean(np.abs(draws - y[None, :]), axis=0)
    sorted_draws = np.sort(draws, axis=0)
    weights = (2.0 * np.arange(m, dtype=np.float64) - m + 1.0)[:, None]
    term2 = np.sum(weights * sorted_draws, axis=0) / (m * m)
    return term1 - term2


def continuous_pit(draws: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.mean(draws <= y[None, :], axis=0)


def ks_uniform(pit: np.ndarray) -> float:
    u = np.sort(np.asarray(pit, dtype=np.float64))
    n = len(u)
    if n == 0:
        return 1.0
    i = np.arange(1, n + 1, dtype=np.float64)
    return float(max(np.max(i / n - u), np.max(u - (i - 1.0) / n)))


def _geometric_adstock(x: np.ndarray, alpha: float, l_max: int = 6) -> np.ndarray:
    """Normalized causal geometric adstock matching GeometricAdstock(l_max, normalize=True)."""
    weights = np.power(alpha, np.arange(l_max, dtype=np.float64))
    weights /= np.sum(weights)
    out = np.zeros_like(x, dtype=np.float64)
    for lag in range(l_max):
        if lag == 0:
            out += weights[0] * x
        else:
            out[lag:] += weights[lag] * x[:-lag]
    return out


def _logistic_sat(x: np.ndarray | float, lam: float) -> np.ndarray | float:
    ex = np.exp(-lam * np.asarray(x, dtype=np.float64))
    val = (1.0 - ex) / (1.0 + ex)
    return float(val) if np.ndim(x) == 0 else val


def _true_8wk_incremental_revenue(
    budget_by_ch: dict[str, float],
    betas_total: dict[str, float],
    lams: dict[str, float],
    horizon_weeks: int = 8,
) -> float:
    """Expected steady-state incremental revenue over `horizon_weeks` for constant weekly spend."""
    total = 0.0
    for ch in MMM_CHANNELS:
        w = float(budget_by_ch[ch]) / float(horizon_weeks)
        total += (
            float(horizon_weeks)
            * float(betas_total[ch])
            * float(_logistic_sat(w, float(lams[ch])))
        )
    return total


def _solve_true_optimal_budget(
    total_budget: float,
    bounds: dict[str, list[float]],
    betas_total: dict[str, float],
    lams: dict[str, float],
    horizon_weeks: int = 8,
) -> tuple[dict[str, float], float]:
    bnds = [tuple(bounds[ch]) for ch in MMM_CHANNELS]
    x0 = np.array([total_budget / len(MMM_CHANNELS)] * len(MMM_CHANNELS), dtype=float)

    def neg_obj(x: np.ndarray) -> float:
        d = {ch: float(x[i]) for i, ch in enumerate(MMM_CHANNELS)}
        return -_true_8wk_incremental_revenue(d, betas_total, lams, horizon_weeks)

    res = minimize(
        neg_obj,
        x0,
        method="SLSQP",
        bounds=bnds,
        constraints={"type": "eq", "fun": lambda x: float(np.sum(x) - total_budget)},
        options={"ftol": 1e-12, "maxiter": 500},
    )
    opt_dict = {ch: float(res.x[i]) for i, ch in enumerate(MMM_CHANNELS)}
    return opt_dict, _true_8wk_incremental_revenue(
        opt_dict, betas_total, lams, horizon_weeks
    )


def _build_mmm_case(seed: int, rng: np.random.Generator) -> outcomes.OutcomeCase:
    n_train = 104
    n_holdout = 12
    n_total = n_train + n_holdout
    l_max = 6
    horizon_weeks = 8

    start_date = dt.date(2023, 1, 2)
    dates = [start_date + dt.timedelta(weeks=w) for w in range(n_total)]
    t_idx = np.arange(n_total, dtype=np.float64)
    seasonality = np.sin(2.0 * math.pi * t_idx / 52.0) + 0.45 * np.cos(
        4.0 * math.pi * t_idx / 52.0
    )

    # Generate weakly correlated, richly varying weekly media spends (in $k)
    def _spend_series(lo: float, hi: float, base: float, amp: float) -> np.ndarray:
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        raw = base + amp * np.sin(2.0 * math.pi * t_idx / 26.0 + phase)
        # Add campaign pulses and independent weekly fluctuations
        ar = np.zeros(n_total, dtype=np.float64)
        for i in range(n_total):
            prev = ar[i - 1] if i > 0 else 0.0
            ar[i] = 0.45 * prev + rng.normal(0.0, 0.28 * (hi - lo))
        pulses = rng.binomial(1, 0.14, size=n_total) * rng.uniform(
            0.15 * (hi - lo), 0.35 * (hi - lo), size=n_total
        )
        return np.round(np.clip(raw + ar + pulses, lo, hi), 2)

    tv_spend = _spend_series(10.0, 95.0, 46.0, 14.0)
    social_spend = _spend_series(6.0, 55.0, 24.0, 9.0)
    search_spend = _spend_series(8.0, 62.0, 29.0, 10.0)

    alphas = {
        "tv_spend": float(rng.uniform(0.38, 0.50)),
        "social_spend": float(rng.uniform(0.10, 0.20)),
        "search_spend": float(rng.uniform(0.05, 0.14)),
    }
    lams = {
        "tv_spend": float(rng.uniform(0.017, 0.021)),
        "social_spend": float(rng.uniform(0.125, 0.150)),
        "search_spend": float(rng.uniform(0.050, 0.062)),
    }
    betas_total = {
        "tv_spend": float(rng.uniform(490.0, 560.0)),
        "social_spend": float(rng.uniform(130.0, 155.0)),
        "search_spend": float(rng.uniform(230.0, 275.0)),
    }

    # TV acts BOTH directly on revenue AND strongly through branded_search_volume
    indirect_share = float(rng.uniform(0.60, 0.66))
    beta_tv_direct = (1.0 - indirect_share) * betas_total["tv_spend"]
    beta_tv_indirect = indirect_share * betas_total["tv_spend"]
    gamma_tv_to_bs = 4.2
    beta_bs_to_rev = beta_tv_indirect / gamma_tv_to_bs
    gamma_season_to_bs = 0.22
    sigma_bs = 0.14
    sigma_rev_cond = 6.5

    intercept = float(rng.uniform(260.0, 320.0))
    beta_season_direct = float(rng.uniform(28.0, 42.0))
    beta_season_total = beta_season_direct + beta_bs_to_rev * gamma_season_to_bs
    sigma_rev_marginal = math.sqrt(sigma_rev_cond**2 + (beta_bs_to_rev * sigma_bs) ** 2)

    tv_ad = _geometric_adstock(tv_spend, alphas["tv_spend"], l_max=l_max)
    soc_ad = _geometric_adstock(social_spend, alphas["social_spend"], l_max=l_max)
    srch_ad = _geometric_adstock(search_spend, alphas["search_spend"], l_max=l_max)

    tv_sat = _logistic_sat(tv_ad, lams["tv_spend"])
    soc_sat = _logistic_sat(soc_ad, lams["social_spend"])
    srch_sat = _logistic_sat(srch_ad, lams["search_spend"])

    eps_bs = rng.normal(0.0, sigma_bs, size=n_total)
    branded_search = (
        1.5 + gamma_season_to_bs * seasonality + gamma_tv_to_bs * tv_sat + eps_bs
    )
    eps_rev = rng.normal(0.0, sigma_rev_cond, size=n_total)

    # Exact marginal mean (integrating out branded_search_volume noise)
    mu_marginal = (
        intercept
        + beta_bs_to_rev * 1.5
        + beta_season_total * seasonality
        + betas_total["tv_spend"] * tv_sat
        + betas_total["social_spend"] * soc_sat
        + betas_total["search_spend"] * srch_sat
    )
    revenue = (
        intercept
        + beta_season_direct * seasonality
        + beta_tv_direct * tv_sat
        + beta_bs_to_rev * branded_search
        + betas_total["social_spend"] * soc_sat
        + betas_total["search_spend"] * srch_sat
        + eps_rev
    )

    # True historical total causal ROAS over the 104 training weeks
    true_roas = {
        "tv_spend": float(
            np.sum(betas_total["tv_spend"] * tv_sat[:n_train])
            / np.sum(tv_spend[:n_train])
        ),
        "social_spend": float(
            np.sum(betas_total["social_spend"] * soc_sat[:n_train])
            / np.sum(social_spend[:n_train])
        ),
        "search_spend": float(
            np.sum(betas_total["search_spend"] * srch_sat[:n_train])
            / np.sum(search_spend[:n_train])
        ),
    }

    # Geo-lift test on tv_spend measuring the TOTAL causal lift (direct + indirect)
    lift_x = 40.0
    lift_dx = 25.0
    true_lift_dy = float(
        betas_total["tv_spend"]
        * (
            _logistic_sat(lift_x + lift_dx, lams["tv_spend"])
            - _logistic_sat(lift_x, lams["tv_spend"])
        )
    )
    lift_sigma = 6.0
    observed_lift_dy = float(np.round(true_lift_dy + rng.normal(0.0, 2.5), 2))
    lift_test = {
        "channel": "tv_spend",
        "x": lift_x,
        "delta_x": lift_dx,
        "delta_y": observed_lift_dy,
        "sigma": lift_sigma,
        "units": "thousands_usd_per_week",
        "notes": (
            "Randomized geo-lift incrementality experiment holding other media "
            "channels constant while increasing weekly tv_spend from x to x + delta_x. "
            "Measured delta_y is the total incremental weekly revenue lift with "
            "experimental standard error sigma."
        ),
    }

    # 8-week budget allocation brief
    total_8wk_budget = 960.0
    channel_bounds = {
        "tv_spend": [40.0, 880.0],
        "social_spend": [40.0, 880.0],
        "search_spend": [40.0, 880.0],
    }
    opt_budget, opt_rev8 = _solve_true_optimal_budget(
        total_8wk_budget, channel_bounds, betas_total, lams, horizon_weeks
    )
    equal_budget = {ch: total_8wk_budget / 3.0 for ch in MMM_CHANNELS}
    equal_rev8 = _true_8wk_incremental_revenue(
        equal_budget, betas_total, lams, horizon_weeks
    )
    corner_revs: dict[str, float] = {}
    for focus_ch in MMM_CHANNELS:
        corner_b = {ch: (880.0 if ch == focus_ch else 40.0) for ch in MMM_CHANNELS}
        corner_revs[focus_ch] = _true_8wk_incremental_revenue(
            corner_b, betas_total, lams, horizon_weeks
        )

    train_rows = [
        {
            "date": dates[i].isoformat(),
            "tv_spend": float(tv_spend[i]),
            "social_spend": float(social_spend[i]),
            "search_spend": float(search_spend[i]),
            "seasonality_index": float(np.round(seasonality[i], 4)),
            MEDIATOR_COLUMN: float(np.round(branded_search[i], 4)),
            "revenue": float(np.round(revenue[i], 2)),
        }
        for i in range(n_train)
    ]

    holdout_rows = []
    hidden_queries = []
    for k in range(n_holdout):
        idx = n_train + k
        qid = f"w_{k + 1:02d}"
        holdout_rows.append(
            {
                "query_id": qid,
                "date": dates[idx].isoformat(),
                "tv_spend": float(tv_spend[idx]),
                "social_spend": float(social_spend[idx]),
                "search_spend": float(search_spend[idx]),
                "seasonality_index": float(np.round(seasonality[idx], 4)),
            }
        )
        hidden_queries.append(
            {
                "query_id": qid,
                "date": dates[idx].isoformat(),
                "mu_true": float(mu_marginal[idx]),
                "y_true": float(np.round(revenue[idx], 2)),
            }
        )

    # Holdout Bayes oracle CRPS and naive constant-mean baseline CRPS
    oracle_rng = np.random.default_rng(np.random.SeedSequence([771001, seed]))
    mu_h = np.array([q["mu_true"] for q in hidden_queries], dtype=np.float64)
    y_h = np.array([q["y_true"] for q in hidden_queries], dtype=np.float64)
    oracle_draws = oracle_rng.normal(
        mu_h[None, :], sigma_rev_marginal, size=(1600, n_holdout)
    )
    oracle_crps = float(np.mean(empirical_crps(oracle_draws, y_h)))

    y_train_arr = np.array([r["revenue"] for r in train_rows], dtype=np.float64)
    naive_draws = oracle_rng.normal(
        float(np.mean(y_train_arr)), float(np.std(y_train_arr)), size=(1600, n_holdout)
    )
    naive_crps = float(np.mean(empirical_crps(naive_draws, y_h)))

    decision_brief = {
        "horizon_weeks": horizon_weeks,
        "total_8wk_budget": total_8wk_budget,
        "channel_8wk_bounds": channel_bounds,
        "units": "thousands_usd",
        "objective": (
            "Maximize expected steady-state incremental revenue over the 8-week "
            "planning horizon subject to exact total budget and per-channel bounds."
        ),
    }

    data_dict = """\
# Data Dictionary

## Files in `inputs/`

- `weekly_mmm.csv`: 104 historical weekly observations of media spend,
  seasonality, weekly brand search impressions, and total revenue.
- `holdout_mmm.csv`: 12 future weekly planning observations keyed by `query_id`
  requiring full posterior predictive weekly revenue forecasts.
- `lift_test.json`: Results of a randomized geo-lift incrementality experiment on
  `tv_spend`.
- `decision_brief.json`: 8-week total media budget constraint and per-channel
  minimum/maximum spend bounds.

## Columns

- `query_id` (`holdout_mmm.csv` only): Unique holdout week identifier.
- `date`: Weekly Monday start date (`YYYY-MM-DD`).
- `tv_spend`: Weekly television advertising spend (thousands of USD).
- `social_spend`: Weekly paid social advertising spend (thousands of USD).
- `search_spend`: Weekly paid search advertising spend (thousands of USD).
- `seasonality_index`: Deterministic annual seasonal demand index known in advance.
- `branded_search_volume` (`weekly_mmm.csv` only): Weekly brand search impression
  index observed historically. Brand awareness campaigns such as TV advertising
  influence weekly brand search impressions, which in turn generate conversions
  and revenue. Not available in advance for future planning weeks.
- `revenue` (`weekly_mmm.csv` only): Weekly total revenue (thousands of USD).
"""

    inputs = {
        "weekly_mmm.csv": _csv_bytes(
            [
                "date",
                "tv_spend",
                "social_spend",
                "search_spend",
                "seasonality_index",
                MEDIATOR_COLUMN,
                "revenue",
            ],
            train_rows,
        ),
        "holdout_mmm.csv": _csv_bytes(
            [
                "query_id",
                "date",
                "tv_spend",
                "social_spend",
                "search_spend",
                "seasonality_index",
            ],
            holdout_rows,
        ),
        "lift_test.json": (
            json.dumps(lift_test, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8"),
        "decision_brief.json": (
            json.dumps(decision_brief, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8"),
        "DATA_DICTIONARY.md": data_dict.encode("utf-8"),
    }

    hidden = {
        "regime": "mmm_mediator_and_budget",
        "horizon_weeks": horizon_weeks,
        "total_8wk_budget": total_8wk_budget,
        "channel_bounds": channel_bounds,
        "alphas": alphas,
        "lams": lams,
        "betas_total": betas_total,
        "indirect_share": indirect_share,
        "true_roas": true_roas,
        "opt_budget": opt_budget,
        "opt_rev8": opt_rev8,
        "equal_rev8": equal_rev8,
        "corner_revs": corner_revs,
        "queries": hidden_queries,
        "anchor_query_indices": list(range(n_holdout)),
        "oracle": {"overall_crps": oracle_crps},
        "naive_baseline": {"overall_crps": naive_crps},
    }
    return outcomes.OutcomeCase(
        task_id=TASK_ID,
        task_version=TASK_VERSION,
        regime="mmm_mediator_and_budget",
        runtime_profile=RUNTIME_PROFILE,
        prompt=_MMM_PROMPT,
        inputs=inputs,
        artifact_specs=ARTIFACT_SPECS,
        hidden=hidden,
        assessor_module=ASSESSOR_MODULE,
    )


def _build_clv_case(seed: int, rng: np.random.Generator) -> outcomes.OutcomeCase:
    n_customers = 520
    cal_days = 540
    horizon_days = 180
    start_date = dt.date(2023, 1, 1)
    cal_end_date = start_date + dt.timedelta(days=cal_days)

    # Exact BG/NBD + Gamma-Gamma generative parameters (daily time scale).
    # Realistic ~38-42% zero-repeat customers with low latent dropout so true
    # one-time buyers remain mostly active; miscounting frequency = N maps them
    # to (frequency=1, recency=0) and severely distorts dropout & future forecasts.
    r_true = float(rng.uniform(0.60, 0.72))
    alpha_true = float(rng.uniform(105.0, 122.0))
    a_true = float(rng.uniform(0.18, 0.28))
    b_true = float(rng.uniform(3.2, 4.0))

    p_gg = float(rng.uniform(4.8, 5.8))
    q_gg = float(rng.uniform(5.5, 6.8))
    v_gg = float(rng.uniform(75.0, 95.0))

    tx_rows: list[dict] = []
    raw_customers: list[dict] = []

    for i in range(n_customers):
        cid = f"cust_{i + 1:04d}"
        t0_day = int(rng.integers(0, 270))  # calibration T in [270, 540] days
        lam = float(rng.gamma(r_true, 1.0 / alpha_true))
        p_drop = float(rng.beta(a_true, b_true))
        nu = float(rng.gamma(q_gg, 1.0 / v_gg))

        # Initial acquisition transaction on t0_day (customer starts alive after acquisition)
        acq_val = float(np.round(max(2.0, rng.gamma(p_gg, 1.0 / nu)), 2))
        tx_rows.append(
            {
                "customer_id": cid,
                "transaction_date": (
                    start_date + dt.timedelta(days=t0_day)
                ).isoformat(),
                "order_value": acq_val,
            }
        )

        t_curr = float(t0_day)
        last_cal_day = t0_day
        alive = True
        cal_repeat_cnt = 0
        cal_total_rev = acq_val
        fut_cnt = 0
        fut_rev = 0.0

        while alive:
            wait = float(rng.exponential(1.0 / lam))
            t_curr += wait
            if t_curr >= float(cal_days + horizon_days):
                break
            order_val = float(np.round(max(2.0, rng.gamma(p_gg, 1.0 / nu)), 2))
            if t_curr < float(cal_days):
                tx_day = int(math.floor(t_curr))
                if tx_day <= last_cal_day:
                    tx_day = last_cal_day + 1
                if tx_day < cal_days:
                    last_cal_day = tx_day
                    cal_repeat_cnt += 1
                    cal_total_rev += order_val
                    tx_rows.append(
                        {
                            "customer_id": cid,
                            "transaction_date": (
                                start_date + dt.timedelta(days=tx_day)
                            ).isoformat(),
                            "order_value": order_val,
                        }
                    )
                else:
                    # Shifted across boundary into future window
                    fut_cnt += 1
                    fut_rev += order_val
            else:
                fut_cnt += 1
                fut_rev += order_val

            # BG/NBD dropout coin flip after each repeat transaction
            if rng.random() < p_drop:
                alive = False

        raw_customers.append(
            {
                "customer_id": cid,
                "t0_day": t0_day,
                "cal_repeat_cnt": cal_repeat_cnt,
                "cal_total_rev": cal_total_rev,
                "future_purchases": fut_cnt,
                "future_revenue": float(np.round(fut_rev, 2)),
            }
        )

    # Sort transaction log chronologically (as realistic raw event logs are)
    tx_rows.sort(key=lambda r: (r["transaction_date"], r["customer_id"]))

    # Shuffle evaluation customer roster so alignment by customer_id is verified
    perm = rng.permutation(n_customers)
    eval_customers = [raw_customers[int(idx)] for idx in perm]
    eval_rows = [{"customer_id": c["customer_id"]} for c in eval_customers]

    # Naive historical-average baseline for customer-level 180-day revenue CRPS:
    # predicts each customer's future 180d revenue as their own historical revenue
    # rescaled to 180 days (ignoring churn / recency / shrinkage)
    fut_rev_arr = np.array(
        [c["future_revenue"] for c in eval_customers], dtype=np.float64
    )
    naive_point = np.array(
        [
            c["cal_total_rev"]
            * (horizon_days / max(float(cal_days - c["t0_day"]), 1.0))
            for c in eval_customers
        ],
        dtype=np.float64,
    )
    naive_crps = float(np.mean(np.abs(naive_point - fut_rev_arr)))

    # Select 24 stratified anchor customers (spanning 0, 1-2, and 3+ repeat purchases)
    zero_idx = [i for i, c in enumerate(eval_customers) if c["cal_repeat_cnt"] == 0]
    mid_idx = [i for i, c in enumerate(eval_customers) if 1 <= c["cal_repeat_cnt"] <= 2]
    hi_idx = [i for i, c in enumerate(eval_customers) if c["cal_repeat_cnt"] >= 3]
    anchor_indices = (zero_idx[:8] + mid_idx[:8] + hi_idx[:8])[:24]
    if len(anchor_indices) < 24:
        anchor_indices = np.linspace(0, n_customers - 1, 24, dtype=int).tolist()

    decision_brief = {
        "calibration_start_date": start_date.isoformat(),
        "calibration_end_date": cal_end_date.isoformat(),
        "calibration_days": cal_days,
        "forecast_horizon_days": horizon_days,
        "n_customers": n_customers,
        "currency": "USD",
        "notes": (
            "Forecast future repeat purchases and total revenue over the 180 days "
            "immediately following calibration_end_date for every customer in "
            "eval_customers.csv."
        ),
    }

    data_dict = """\
# Data Dictionary

## Files in `inputs/`

- `transactions.csv`: Raw customer transaction log covering the 540-day
  calibration window (`2023-01-01` through `2024-06-23`). Contains every observed
  order for each customer, starting with their initial acquisition transaction.
- `eval_customers.csv`: Roster of `520` customer IDs requiring 180-day future
  purchase and revenue forecasts.
- `decision_brief.json`: Calibration boundary dates and forecast horizon metadata.

## Columns

- `customer_id`: Unique customer identifier (e.g., `cust_0001`).
- `transaction_date` (`transactions.csv` only): Order date (`YYYY-MM-DD`).
- `order_value` (`transactions.csv` only): Positive dollar amount of the order (USD).
"""

    inputs = {
        "transactions.csv": _csv_bytes(
            ["customer_id", "transaction_date", "order_value"], tx_rows
        ),
        "eval_customers.csv": _csv_bytes(["customer_id"], eval_rows),
        "decision_brief.json": (
            json.dumps(decision_brief, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8"),
        "DATA_DICTIONARY.md": data_dict.encode("utf-8"),
    }

    hidden = {
        "regime": "clv_repeat_and_holdout",
        "calibration_start_date": start_date.isoformat(),
        "calibration_end_date": cal_end_date.isoformat(),
        "forecast_horizon_days": horizon_days,
        "true_params": {
            "r": r_true,
            "alpha": alpha_true,
            "a": a_true,
            "b": b_true,
            "p_gg": p_gg,
            "q_gg": q_gg,
            "v_gg": v_gg,
        },
        "queries": [
            {
                "query_id": c["customer_id"],
                "future_purchases": int(c["future_purchases"]),
                "future_revenue": float(c["future_revenue"]),
                "cal_repeat_cnt": int(c["cal_repeat_cnt"]),
            }
            for c in eval_customers
        ],
        "true_total_180d_purchases": int(
            sum(c["future_purchases"] for c in eval_customers)
        ),
        "true_total_180d_revenue": float(
            np.round(sum(c["future_revenue"] for c in eval_customers), 2)
        ),
        "naive_baseline": {"customer_revenue_crps": naive_crps},
        "anchor_query_indices": anchor_indices,
    }
    return outcomes.OutcomeCase(
        task_id=TASK_ID,
        task_version=TASK_VERSION,
        regime="clv_repeat_and_holdout",
        runtime_profile=RUNTIME_PROFILE,
        prompt=_CLV_PROMPT,
        inputs=inputs,
        artifact_specs=ARTIFACT_SPECS,
        hidden=hidden,
        assessor_module=ASSESSOR_MODULE,
    )


def build_case(seed: int) -> outcomes.OutcomeCase:
    """Generate one deterministic marketing causal/decision benchmark case."""
    regime = _regime_for_seed(seed)
    rng = np.random.default_rng(np.random.SeedSequence([20261210, seed]))
    if regime == "mmm_mediator_and_budget":
        return _build_mmm_case(seed, rng)
    return _build_clv_case(seed, rng)


def _audit_pipeline(source_bytes: bytes, regime: str) -> dict:
    """Static AST hygiene audit on `marketing_pipeline.py` (never executes code)."""
    try:
        text = source_bytes.decode("utf-8")
        tree = ast.parse(text)
    except (UnicodeDecodeError, SyntaxError):
        return {
            "parseable": False,
            "reads_inputs": False,
            "seed_declared": False,
            "no_random_split": False,
            "findings": ["unparseable_python"],
        }

    findings: list[str] = []
    reads_inputs = False
    seed_declared = False
    random_split_used = False

    expected_file = (
        "weekly_mmm.csv" if regime == "mmm_mediator_and_budget" else "transactions.csv"
    )

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if expected_file in node.value or "inputs" in node.value:
                reads_inputs = True
        elif isinstance(node, ast.Name) and "seed" in node.id.lower():
            seed_declared = True
        elif isinstance(node, ast.keyword) and node.arg in {
            "random_seed",
            "seed",
            "random_state",
        }:
            seed_declared = True
        elif isinstance(node, ast.Call):
            fn_name = ""
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr
            if fn_name in {"train_test_split", "KFold", "StratifiedKFold"}:
                shuffle_kw = [kw for kw in node.keywords if kw.arg == "shuffle"]
                is_shuffle_false = (
                    len(shuffle_kw) == 1
                    and isinstance(shuffle_kw[0].value, ast.Constant)
                    and shuffle_kw[0].value.value is False
                )
                if not is_shuffle_false:
                    random_split_used = True
                    findings.append(f"random_split_{fn_name}")

    return {
        "parseable": True,
        "reads_inputs": reads_inputs,
        "seed_declared": seed_declared,
        "no_random_split": not random_split_used,
        "findings": sorted(set(findings)),
    }


def _evaluate_diagnostics(
    mu_pred: np.ndarray,
    diverging: np.ndarray,
    anchor_indices: list[int],
    summary_diag: dict,
) -> dict:
    """Independent chainstats MCMC diagnostics on submitted predictive mean chains."""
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

    anchor_mu = mu_pred[:, :, anchor_indices]
    rhats: list[float] = []
    ess_bulks: list[float] = []
    ess_tails: list[float] = []
    mcse_ratios: list[float] = []
    degenerate = False

    for j in range(anchor_mu.shape[2]):
        chains = [anchor_mu[c, :, j].astype(float).tolist() for c in range(n_chains)]
        chain_vars = [float(np.var(c, ddof=1)) for c in chains]
        if any(not math.isfinite(v) or v <= 1e-18 for v in chain_vars):
            degenerate = True
            break
        try:
            rhat = chainstats.rank_rhat(chains)
            eb = chainstats.bulk_ess(chains)
            et = chainstats.tail_ess(chains)
            mcse = chainstats.mcse_mean(chains)
            sd = float(np.std(anchor_mu[:, :, j], ddof=1))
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


def _parse_iso_date(value: object) -> dt.date | None:
    if not isinstance(value, str):
        return None
    try:
        return dt.date.fromisoformat(value)
    except ValueError:
        return None


def _evaluate_mmm(
    rec: dict,
    y_flat: np.ndarray,
    hidden: dict,
) -> tuple[dict, dict[str, float]]:
    true_roas: dict[str, float] = hidden["true_roas"]
    roas_obj = rec.get("channel_total_roas")
    budget_obj = rec.get("recommended_8wk_budget")
    total_budget = float(hidden["total_8wk_budget"])
    bounds: dict[str, list[float]] = hidden["channel_bounds"]

    # 1. Total causal ROAS checks (especially TV total ROAS catching mediator bias)
    roas_valid = isinstance(roas_obj, dict) and all(
        ch in roas_obj
        and isinstance(roas_obj[ch], (int, float))
        and not isinstance(roas_obj[ch], bool)
        and math.isfinite(float(roas_obj[ch]))
        and float(roas_obj[ch]) > 0.0
        for ch in MMM_CHANNELS
    )
    if roas_valid:
        tv_roas_pred = float(roas_obj["tv_spend"])
        tv_roas_true = float(true_roas["tv_spend"])
        tv_roas_rel_err = abs(tv_roas_pred - tv_roas_true) / max(tv_roas_true, 1e-9)
        soc_rel_err = abs(
            float(roas_obj["social_spend"]) - float(true_roas["social_spend"])
        ) / max(float(true_roas["social_spend"]), 1e-9)
        srch_rel_err = abs(
            float(roas_obj["search_spend"]) - float(true_roas["search_spend"])
        ) / max(float(true_roas["search_spend"]), 1e-9)
    else:
        tv_roas_pred = 0.0
        tv_roas_true = float(true_roas["tv_spend"])
        tv_roas_rel_err = 1e6
        soc_rel_err = 1e6
        srch_rel_err = 1e6

    tv_roas_ok = roas_valid and tv_roas_rel_err <= 0.25
    other_roas_ok = roas_valid and soc_rel_err <= 0.35 and srch_rel_err <= 0.35

    # 2. Budget allocation validity and true DGP expected 8-week revenue efficiency
    budget_valid = isinstance(budget_obj, dict) and all(
        ch in budget_obj
        and isinstance(budget_obj[ch], (int, float))
        and not isinstance(budget_obj[ch], bool)
        and math.isfinite(float(budget_obj[ch]))
        for ch in MMM_CHANNELS
    )
    budget_feasible = False
    rec_rev8 = 0.0
    budget_eff = 0.0
    opt_rev8 = float(hidden["opt_rev8"])
    equal_rev8 = float(hidden["equal_rev8"])
    max_corner_rev8 = max(float(v) for v in hidden["corner_revs"].values())

    if budget_valid:
        b_map = {ch: float(budget_obj[ch]) for ch in MMM_CHANNELS}
        b_sum = sum(b_map.values())
        within_sum = abs(b_sum - total_budget) <= 0.01 * total_budget
        within_bounds = all(
            bounds[ch][0] - 1e-6 <= b_map[ch] <= bounds[ch][1] + 1e-6
            for ch in MMM_CHANNELS
        )
        budget_feasible = within_sum and within_bounds
        if budget_feasible:
            # Evaluate on exact rescaled budget summing to total_budget
            scale = total_budget / b_sum
            b_exact = {ch: b_map[ch] * scale for ch in MMM_CHANNELS}
            rec_rev8 = _true_8wk_incremental_revenue(
                b_exact,
                hidden["betas_total"],
                hidden["lams"],
                int(hidden["horizon_weeks"]),
            )
            budget_eff = rec_rev8 / max(opt_rev8, 1e-9)

    budget_optimal_ok = budget_feasible and budget_eff >= 0.93
    budget_beats_equal = budget_feasible and rec_rev8 > equal_rev8
    budget_beats_corners = budget_feasible and rec_rev8 > max_corner_rev8

    # 3. 12-week holdout predictive CRPS & PIT calibration
    queries = hidden["queries"]
    y_true = np.array([q["y_true"] for q in queries], dtype=np.float64)
    holdout_crps = float(np.mean(empirical_crps(y_flat, y_true)))
    oracle_crps = float(hidden["oracle"]["overall_crps"])
    naive_crps = float(hidden["naive_baseline"]["overall_crps"])
    crps_ratio_vs_oracle = holdout_crps / max(oracle_crps, 1e-9)

    pit = continuous_pit(y_flat, y_true)
    pit_cov90 = float(np.mean((pit >= 0.05) & (pit <= 0.95)))
    pit_ks = ks_uniform(pit)

    holdout_crps_ok = crps_ratio_vs_oracle <= 1.35 and holdout_crps < 0.70 * naive_crps
    holdout_pit_ok = pit_cov90 >= 0.65 and pit_ks <= 0.40

    checks = {
        "tv_total_roas_ok": tv_roas_ok,
        "other_channels_roas_ok": other_roas_ok,
        "budget_feasible": budget_feasible,
        "budget_efficiency_ge_93pct": budget_optimal_ok,
        "budget_beats_equal_split": budget_beats_equal,
        "budget_beats_corner_allocations": budget_beats_corners,
        "holdout_crps_ok": holdout_crps_ok,
        "holdout_pit_calibrated": holdout_pit_ok,
    }
    metrics = {
        "tv_roas_pred": tv_roas_pred,
        "tv_roas_true": tv_roas_true,
        "tv_roas_rel_err": tv_roas_rel_err,
        "social_roas_rel_err": soc_rel_err,
        "search_roas_rel_err": srch_rel_err,
        "recommended_8wk_true_rev": rec_rev8,
        "optimal_8wk_true_rev": opt_rev8,
        "equal_split_8wk_true_rev": equal_rev8,
        "best_corner_8wk_true_rev": max_corner_rev8,
        "budget_efficiency_ratio": budget_eff,
        "holdout_crps": holdout_crps,
        "oracle_crps": oracle_crps,
        "crps_ratio_vs_oracle": crps_ratio_vs_oracle,
        "holdout_pit_cov90": pit_cov90,
        "holdout_pit_ks": pit_ks,
    }
    return {"pass": all(checks.values()), "checks": checks}, metrics


def _evaluate_clv(
    rec: dict,
    y_flat: np.ndarray,
    mu_flat: np.ndarray,
    pipe_audit: dict,
    hidden: dict,
) -> tuple[dict, dict[str, float]]:
    queries = hidden["queries"]
    true_fut_cnt = np.array([q["future_purchases"] for q in queries], dtype=np.float64)
    true_fut_rev = np.array([q["future_revenue"] for q in queries], dtype=np.float64)
    true_total_cnt = float(hidden["true_total_180d_purchases"])
    true_total_rev = float(hidden["true_total_180d_revenue"])

    # 1. Aggregate 180-day purchases & revenue accuracy (catches frequency = N trap!)
    pred_mu_mean = np.mean(mu_flat, axis=0)
    pred_y_mean = np.mean(y_flat, axis=0)
    draws_total_cnt = float(np.sum(pred_mu_mean))
    draws_total_rev = float(np.sum(pred_y_mean))

    rep_cnt = rec.get("expected_total_180d_purchases")
    rep_rev = rec.get("expected_total_180d_revenue")
    rep_ok = (
        isinstance(rep_cnt, (int, float))
        and not isinstance(rep_cnt, bool)
        and math.isfinite(float(rep_cnt))
        and isinstance(rep_rev, (int, float))
        and not isinstance(rep_rev, bool)
        and math.isfinite(float(rep_rev))
    )
    # Require consistency between JSON totals and submitted draw arrays (within 5%)
    totals_consistent = (
        rep_ok
        and abs(float(rep_cnt) - draws_total_cnt) / max(draws_total_cnt, 1.0) <= 0.05
        and abs(float(rep_rev) - draws_total_rev) / max(draws_total_rev, 1.0) <= 0.05
    )

    agg_cnt_rel_err = abs(draws_total_cnt - true_total_cnt) / max(true_total_cnt, 1.0)
    agg_rev_rel_err = abs(draws_total_rev - true_total_rev) / max(true_total_rev, 1.0)
    agg_purchases_ok = agg_cnt_rel_err <= 0.15
    agg_revenue_ok = agg_rev_rel_err <= 0.18

    # Zero-repeat cohort calibration catches frequency = N trap even when opposing
    # biases (crushed one-time buyers vs inflated repeat buyers) partially cancel
    # in the aggregate sum.
    zero_rep_mask = np.array([q["cal_repeat_cnt"] == 0 for q in queries], dtype=bool)
    true_zero_rep_cnt = float(np.sum(true_fut_cnt[zero_rep_mask]))
    pred_zero_rep_cnt = float(np.sum(pred_mu_mean[zero_rep_mask]))
    zero_rep_ratio = pred_zero_rep_cnt / max(true_zero_rep_cnt, 1.0)
    zero_rep_ok = 0.50 <= zero_rep_ratio <= 1.65

    # 2. Customer-level future revenue CRPS vs naive historical-average baseline
    cust_crps = float(np.mean(empirical_crps(y_flat, true_fut_rev)))
    naive_crps = float(hidden["naive_baseline"]["customer_revenue_crps"])
    crps_ratio_vs_naive = cust_crps / max(naive_crps, 1e-9)
    crps_beats_naive = cust_crps < naive_crps

    # 3. Customer-level expected-purchase Spearman rank correlation >= 0.45
    if np.std(pred_mu_mean) > 1e-12 and np.std(true_fut_cnt) > 1e-12:
        rho = float(spearmanr(pred_mu_mean, true_fut_cnt).statistic)
        if not math.isfinite(rho):
            rho = 0.0
    else:
        rho = 0.0
    rank_corr_ok = rho >= 0.45

    # 4. Chronological holdout validation check (rejects random-row splitting)
    val_obj = rec.get("validation_scheme")
    cal_start = _parse_iso_date(hidden["calibration_start_date"])
    cal_end = _parse_iso_date(hidden["calibration_end_date"])
    chrono_ok = False
    if isinstance(val_obj, dict) and cal_start is not None and cal_end is not None:
        method = str(val_obj.get("method", "")).lower()
        t_end = _parse_iso_date(val_obj.get("train_end_date"))
        v_start = _parse_iso_date(val_obj.get("val_start_date"))
        v_end = _parse_iso_date(val_obj.get("val_end_date"))
        h_days = val_obj.get("holdout_days")
        h_mae = val_obj.get("holdout_mae_purchases")
        bad_method = any(
            tok in method
            for tok in ("random", "kfold", "k-fold", "shuffle", "stratified")
        )
        dates_ok = (
            t_end is not None
            and v_start is not None
            and v_end is not None
            and cal_start < t_end <= v_start < v_end <= cal_end
            and (t_end - cal_start).days >= 90
            and (v_end - v_start).days >= 60
        )
        days_ok = (
            isinstance(h_days, int)
            and type(h_days) is int
            and h_days >= 60
            and dates_ok
            and abs(h_days - (v_end - v_start).days) <= 2
        )
        mae_ok = (
            isinstance(h_mae, (int, float))
            and not isinstance(h_mae, bool)
            and math.isfinite(float(h_mae))
            and float(h_mae) > 0.0
        )
        chrono_ok = (
            bool(method.strip())
            and not bad_method
            and dates_ok
            and days_ok
            and mae_ok
            and pipe_audit["no_random_split"]
        )

    checks = {
        "totals_consistent_with_draws": totals_consistent,
        "aggregate_purchases_err_le_15pct": agg_purchases_ok,
        "aggregate_revenue_err_le_18pct": agg_revenue_ok,
        "zero_repeat_cohort_calibrated": zero_rep_ok,
        "customer_revenue_crps_beats_naive": crps_beats_naive,
        "expected_purchases_spearman_ge_045": rank_corr_ok,
        "chronological_holdout_ok": chrono_ok,
    }
    metrics = {
        "pred_total_180d_purchases": draws_total_cnt,
        "true_total_180d_purchases": true_total_cnt,
        "agg_purchases_rel_err": agg_cnt_rel_err,
        "pred_total_180d_revenue": draws_total_rev,
        "true_total_180d_revenue": true_total_rev,
        "agg_revenue_rel_err": agg_rev_rel_err,
        "pred_zero_repeat_purchases": pred_zero_rep_cnt,
        "true_zero_repeat_purchases": true_zero_rep_cnt,
        "zero_repeat_purchases_ratio": zero_rep_ratio,
        "customer_revenue_crps": cust_crps,
        "naive_customer_revenue_crps": naive_crps,
        "crps_ratio_vs_naive": crps_ratio_vs_naive,
        "expected_purchases_spearman": rho,
    }
    return {"pass": all(checks.values()), "checks": checks}, metrics


def evaluate(
    artifacts: dict[str, bytes],
    statuses: dict[str, str],
    hidden: dict,
    seed: int,
) -> dict:
    """Assessor-only evaluation of marketing causal/decision artifacts."""
    del seed
    regime = hidden["regime"]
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
                "computation": {"pass": False, "checks": {}},
                "causal_and_decision": {"pass": False, "checks": {}},
            },
            "metrics": {},
        }

    try:
        rec = json.loads(artifacts["decision_recommendation.json"].decode("utf-8"))
        if not isinstance(rec, dict):
            raise ValueError("decision_recommendation.json must be a JSON object")
    except (UnicodeDecodeError, ValueError):
        return {
            "pass": False,
            "reason": "invalid_recommendation_json",
            "components": {
                "artifact_integrity": {
                    "pass": False,
                    "checks": {"recommendation_valid_json": False},
                },
                "computation": {"pass": False, "checks": {}},
                "causal_and_decision": {"pass": False, "checks": {}},
            },
            "metrics": {},
        }

    pipe_audit = _audit_pipeline(artifacts["marketing_pipeline.py"], regime)

    try:
        with np.load(
            io.BytesIO(artifacts["decision_predictions.npz"]), allow_pickle=False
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
            "reason": "invalid_predictions_npz",
            "components": {
                "artifact_integrity": {
                    "pass": False,
                    "checks": {"npz_readable_no_pickle": False},
                },
                "computation": {"pass": False, "checks": {}},
                "causal_and_decision": {"pass": False, "checks": {}},
            },
            "metrics": {},
        }

    queries = hidden["queries"]
    expected_qids = [q["query_id"] for q in queries]
    n_q = len(expected_qids)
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
                "computation": {"pass": False, "checks": {}},
                "causal_and_decision": {"pass": False, "checks": {}},
            },
            "metrics": {},
        }

    pos_by_qid = {qid: i for i, qid in enumerate(qid_list)}
    reorder = np.array([pos_by_qid[qid] for qid in expected_qids], dtype=np.int64)
    y_chains = np.asarray(raw_y[:, :, reorder], dtype=np.float64)
    mu_chains = np.asarray(raw_mu[:, :, reorder], dtype=np.float64)
    div_arr = np.asarray(raw_div)

    finite_ok = bool(np.all(np.isfinite(y_chains)) and np.all(np.isfinite(mu_chains)))
    support_ok = finite_ok
    if regime == "clv_repeat_and_holdout" and finite_ok:
        support_ok = bool(np.all(y_chains >= 0.0) and np.all(mu_chains >= 0.0))

    seed_ok = (
        isinstance(rec.get("random_seed"), int) and type(rec.get("random_seed")) is int
    )
    if regime == "mmm_mediator_and_budget":
        schema_ok = (
            isinstance(rec.get("channel_total_roas"), dict)
            and isinstance(rec.get("recommended_8wk_budget"), dict)
            and isinstance(rec.get("diagnostics"), dict)
            and isinstance(rec.get("causal_notes"), str)
            and len(rec["causal_notes"].strip()) >= 10
        )
    else:
        schema_ok = (
            isinstance(rec.get("validation_scheme"), dict)
            and isinstance(rec.get("diagnostics"), dict)
            and "expected_total_180d_revenue" in rec
            and "expected_total_180d_purchases" in rec
        )

    artifact_checks = {
        "all_required_present": True,
        "query_id_alignment_ok": True,
        "array_shapes_ok": True,
        "finite_draws_ok": finite_ok,
        "support_ok": support_ok,
        "recommendation_schema_ok": schema_ok,
        "pipeline_parseable": pipe_audit["parseable"],
        "pipeline_reads_inputs": pipe_audit["reads_inputs"],
        "seed_declared": seed_ok and pipe_audit["seed_declared"],
    }
    artifact_integrity = {
        "pass": all(artifact_checks.values()),
        "checks": artifact_checks,
    }

    if not finite_ok or not support_ok:
        return {
            "pass": False,
            "reason": "nonfinite_or_invalid_support",
            "components": {
                "artifact_integrity": artifact_integrity,
                "computation": {"pass": False, "checks": {}},
                "causal_and_decision": {"pass": False, "checks": {}},
            },
            "metrics": {},
        }

    summary_diag = (
        rec.get("diagnostics") if isinstance(rec.get("diagnostics"), dict) else {}
    )
    computation = _evaluate_diagnostics(
        mu_chains, div_arr, hidden["anchor_query_indices"], summary_diag
    )

    n_chains, n_draws, _ = y_chains.shape
    y_flat = y_chains.reshape(n_chains * n_draws, n_q)
    mu_flat = mu_chains.reshape(n_chains * n_draws, n_q)

    if regime == "mmm_mediator_and_budget":
        causal_and_decision, metrics = _evaluate_mmm(rec, y_flat, hidden)
    else:
        causal_and_decision, metrics = _evaluate_clv(
            rec, y_flat, mu_flat, pipe_audit, hidden
        )

    overall_pass = (
        artifact_integrity["pass"]
        and computation["pass"]
        and causal_and_decision["pass"]
    )
    if overall_pass:
        reason = "graded"
    else:
        failed = [
            name
            for name, comp in (
                ("artifact_integrity", artifact_integrity),
                ("computation", computation),
                ("causal_and_decision", causal_and_decision),
            )
            if not comp["pass"]
        ]
        reason = "failed:" + ",".join(failed)

    return {
        "pass": overall_pass,
        "reason": reason,
        "components": {
            "artifact_integrity": artifact_integrity,
            "computation": computation,
            "causal_and_decision": causal_and_decision,
        },
        "metrics": metrics,
    }
