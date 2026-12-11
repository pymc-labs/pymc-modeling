"""Protocol 5 (outcomes-v2) task family: multidimensional MMM, causal DAGs, lift tests, and risk-adjusted budget optimization.

Tests domain-specific Bayesian marketing inference and decision quality with
`pymc-marketing` across two regimes:
  - geo_mmm_causal_dag_budget: 2-geo, 3-channel weekly MMM with a regional market
    demand variable, website traffic, support-ticket volume, a business DOT graph,
    two geo-channel lift experiments, 12-week holdout forecasting, and risk-adjusted
    weekly budget optimization.
  - geo_mmm_lift_risk_budget: stronger geo heterogeneity, smooth time-varying
    regional baseline drift, two geo-channel lift experiments, and higher downside
    risk aversion in weekly budget optimization.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from typing import Any

import numpy as np
from scipy.optimize import minimize

from .. import best_practices as bp
from .. import outcomes

TASK_ID = "marketing-mmm-causal"
TASK_VERSION = "2.0.0"
RUNTIME_PROFILE = "marketing"
ASSESSOR_MODULE = "benchmark.tasks.marketing_mmm_causal"

REGIMES = (
    "geo_mmm_causal_dag_budget",
    "geo_mmm_lift_risk_budget",
)

GEOS = ("North", "South")
CHANNELS = ("search", "social", "display")
CELL_KEYS = tuple(f"{g}__{ch}" for g in GEOS for ch in CHANNELS)
NON_MEDIA_COLS = ("demand_index", "site_visits", "support_tickets")
REQUIRED_CONTROL_SET = frozenset({"demand_index"})

ARTIFACT_SPECS = (
    outcomes.ArtifactSpec("idata.nc", max_bytes=64 << 20, required=True, kind="netcdf"),
    outcomes.ArtifactSpec(
        "predictive_draws.npz", max_bytes=48 << 20, required=True, kind="npz"
    ),
    outcomes.ArtifactSpec(
        "decision_report.json", max_bytes=2 << 20, required=True, kind="json"
    ),
    outcomes.ArtifactSpec(
        "fit_summary.json", max_bytes=2 << 20, required=True, kind="json"
    ),
    outcomes.ArtifactSpec(
        "model_pipeline.py", max_bytes=512 << 10, required=True, kind="py"
    ),
)

_BUSINESS_GRAPH_DOT = """\
digraph {
  demand_index -> search;
  demand_index -> social;
  demand_index -> display;
  demand_index -> sales;
  search -> site_visits;
  social -> site_visits;
  display -> site_visits;
  site_visits -> sales;
  search -> sales;
  social -> sales;
  display -> sales;
  search -> support_tickets;
  social -> support_tickets;
  display -> support_tickets;
  sales -> support_tickets;
}
"""

_DATA_DICTIONARY = """\
# Data Dictionary

## Files in `inputs/`

- `weekly_panel.csv`: 96 historical weekly observations per region (`North`,
  `South`; 192 rows total) recording media spend, regional business metrics,
  and weekly sales.
- `holdout_panel.csv`: 12 future weekly planning observations per region
  (24 rows total) keyed by `query_id`, requiring full posterior predictive
  weekly sales forecasts.
- `business_graph.dot`: Directed graph describing the business relationships
  among regional demand, media spend channels, website traffic, customer
  support volume, and weekly sales.
- `lift_tests.csv`: Results of two regional geo-channel incrementality
  experiments measuring incremental weekly sales (`delta_y`, standard error
  `sigma`) from a spend increase (`delta_x`) starting from baseline weekly
  spend (`x`).
- `budget_scenario.json`: Weekly media budget constraint, per-region-channel
  spend bounds, and downside risk-weighting parameters for budget allocation.

## Columns

- `query_id` (`holdout_panel.csv` only): Unique holdout region-week identifier.
- `date`: Weekly Monday start date (`YYYY-MM-DD`).
- `geo`: Geographic region (`North` or `South`).
- `search`: Weekly paid search advertising spend (thousands of USD).
- `social`: Weekly paid social advertising spend (thousands of USD).
- `display`: Weekly display advertising spend (thousands of USD).
- `demand_index`: External regional market demand index reflecting seasonal
  and macroeconomic consumer activity. Regional marketing budgets respond to
  market demand, and market demand directly affects weekly sales. Forecast
  values are known in advance for future planning weeks.
- `site_visits` (`weekly_panel.csv` only): Weekly regional website sessions
  (thousands). Media campaigns drive traffic to the website, and website
  sessions convert into weekly sales. Realized during each week and not known
  in advance for future planning weeks.
- `support_tickets` (`weekly_panel.csv` only): Weekly regional customer
  support volume (hundreds of tickets). Both active advertising campaigns and
  completed sales generate customer support tickets. Realized after each week
  and not known in advance for future planning weeks.
- `sales` (`weekly_panel.csv` only): Weekly regional sales revenue (thousands
  of USD).
"""

_PROMPT_TEMPLATE = (
    """\
# Multi-Region Media Mix Modeling, Attribution, and Risk-Adjusted Budget Allocation

## Objective

Implement the modeling workflow using `pymc-marketing`.

Using the historical regional panel in `inputs/weekly_panel.csv`, the business
relationship graph in `inputs/business_graph.dot`, the experimental lift data
in `inputs/lift_tests.csv`, the future planning schedule in
`inputs/holdout_panel.csv`, the budget rules in `inputs/budget_scenario.json`,
and `inputs/DATA_DICTIONARY.md`:

1. Determine the appropriate set of non-media control columns from
   `inputs/weekly_panel.csv` to estimate each media channel's **total causal
   effect** on weekly regional `sales`, using the domain relationships in
   `inputs/business_graph.dot` and `inputs/DATA_DICTIONARY.md`.
2. Fit a multi-region (`geo`) Bayesian Media Mix Model with carryover and
   diminishing returns that incorporates the experimental lift measurements in
   `inputs/lift_tests.csv`.
3. Produce natural-scale prior predictive draws and calibrated posterior
   predictive weekly `sales` forecasts for all 24 region-week queries in
   `inputs/holdout_panel.csv`.
4. Estimate historical total causal ROAS (total incremental sales attributed
   to a channel divided by total historical spend in that channel) over the
   96-week training period for every `(geo, channel)` pair and each overall
   channel.
5. Recommend a weekly spend allocation across all 6 `(geo, channel)` pairs
   that maximizes the risk-adjusted steady-state weekly incremental sales
   objective defined in `inputs/budget_scenario.json`, respecting
   `total_weekly_budget` and `cell_weekly_bounds`.

"""
    + bp.MODELING_STANDARDS_BLOCK
    + """
## Required Deliverables (write all files inside `output/`)

1. `output/idata.nc`:
   - NetCDF inference dataset readable via `xarray.open_datatree` containing
     `posterior` and `sample_stats` (with `diverging`) from full MCMC sampling
     (`n_chains >= 4`, `n_draws >= 400`, `n_chains * n_draws >= 1600`).

2. `output/predictive_draws.npz` (standard NumPy `.npz`, readable with
   `allow_pickle=False`):
   - `prior_y_pred`: float64 array (at least 100 draws) of natural-scale prior
     predictive weekly regional `sales` draws (thousands of USD).
   - `query_ids`: 1D Unicode string array of shape `(24,)` matching every
     `query_id` in `inputs/holdout_panel.csv`.
   - `y_pred`: 3D float64 array of shape `(n_chains, n_draws, 24)` containing
     posterior predictive weekly `sales` draws aligned with `query_ids`.
   - `mu_pred`: 3D float64 array of shape `(n_chains, n_draws, 24)` containing
     posterior draws of expected weekly `sales` `E[sales | theta, x]` aligned
     with `query_ids`.
   - `diverging`: 2D boolean or integer array of shape `(n_chains, n_draws)`
     matching `output/idata.nc`.

3. `output/decision_report.json` (valid finite JSON object):
   - `selected_control_columns`: list of non-media column names from
     `inputs/weekly_panel.csv` included as controls in the fitted MMM.
   - `channel_roas`: object mapping each of the 6 geo-channel keys
     (`"North__search"`, `"North__social"`, `"North__display"`,
     `"South__search"`, `"South__social"`, `"South__display"`) and each of the
     3 overall channel keys (`"search"`, `"social"`, `"display"`) to an object
     `{"mean": float, "lower": float, "upper": float}` giving the posterior
     mean and 90% credible interval (5th and 95th percentiles) of historical
     total causal ROAS.
   - `recommended_budget`: object mapping each of the 6 geo-channel keys
     (`"North__search"`, `"North__social"`, `"North__display"`,
     `"South__search"`, `"South__social"`, `"South__display"`) to recommended
     weekly spend (thousands of USD), summing to `total_weekly_budget` and
     satisfying `cell_weekly_bounds` in `inputs/budget_scenario.json`.
   - `risk_adjusted_expected_revenue`: float reporting the model-estimated
     risk-adjusted steady-state weekly incremental sales (thousands of USD) at
     `recommended_budget` under the risk-weighted formula in
     `inputs/budget_scenario.json`.

4. `output/fit_summary.json` (valid finite JSON object):
   - `random_seed`: integer seed used for reproducibility.
   - `diagnostics`: object containing `divergences_total` (int),
     `max_rhat` (float), `min_ess_bulk` (float), and `min_ess_tail` (float).
   - `model_notes`: concise plain-text explanation of your control selection,
     model structure, and budget optimization rationale.

5. `output/model_pipeline.py`:
   - Self-contained, reproducible Python script reading only from `inputs/`
     and writing all required deliverables to `output/`.

Do not modify `inputs/` or any skill files.
"""
)


def _regime_for_seed(seed: int) -> str:
    return REGIMES[(seed & 0xF) % len(REGIMES)]


def _geometric_adstock(x: np.ndarray, alpha: float, l_max: int = 4) -> np.ndarray:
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


def _true_weekly_incremental_revenue(
    budget: dict[str, float],
    betas_total: dict[str, float],
    lams: dict[str, float],
) -> float:
    """Steady-state weekly incremental sales across all 6 (geo, channel) cells."""
    total = 0.0
    for key in CELL_KEYS:
        w = float(budget[key])
        total += float(betas_total[key]) * float(_logistic_sat(w, float(lams[key])))
    return total


def _solve_true_optimal_budget(
    total_budget: float,
    bounds: dict[str, list[float]],
    betas_total: dict[str, float],
    lams: dict[str, float],
) -> tuple[dict[str, float], float]:
    bnds = [tuple(bounds[k]) for k in CELL_KEYS]
    x0 = np.full(len(CELL_KEYS), total_budget / len(CELL_KEYS), dtype=np.float64)

    def neg_obj(x: np.ndarray) -> float:
        d = {k: float(x[i]) for i, k in enumerate(CELL_KEYS)}
        return -_true_weekly_incremental_revenue(d, betas_total, lams)

    res = minimize(
        neg_obj,
        x0,
        method="SLSQP",
        bounds=bnds,
        constraints={"type": "eq", "fun": lambda x: float(np.sum(x) - total_budget)},
        options={"ftol": 1e-12, "maxiter": 600},
    )
    opt = {k: float(res.x[i]) for i, k in enumerate(CELL_KEYS)}
    return opt, _true_weekly_incremental_revenue(opt, betas_total, lams)


def _generate_spend_series(
    rng: np.random.Generator,
    demand: np.ndarray,
    base: float,
    demand_slope: float,
    lo: float,
    hi: float,
    lull_prob: float = 0.12,
) -> np.ndarray:
    n = len(demand)
    t_idx = np.arange(n, dtype=np.float64)
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    cyc = 0.16 * (hi - lo) * np.sin(2.0 * math.pi * t_idx / 26.0 + phase)
    ar = np.zeros(n, dtype=np.float64)
    for i in range(n):
        prev = ar[i - 1] if i > 0 else 0.0
        ar[i] = 0.35 * prev + rng.normal(0.0, 0.22 * (hi - lo))
    pulses = rng.binomial(1, 0.15, size=n) * rng.uniform(
        0.12 * (hi - lo), 0.30 * (hi - lo), size=n
    )
    raw = np.clip(base + demand_slope * demand + cyc + ar + pulses, lo, hi)
    # Realistic campaign flight lulls (brief low-spend weeks) for clean curve identification
    lulls = rng.binomial(1, lull_prob, size=n).astype(bool)
    raw = np.where(lulls, rng.uniform(0.0, 2.0, size=n), raw)
    return np.round(raw, 2)


def build_case(seed: int) -> outcomes.OutcomeCase:
    regime = _regime_for_seed(seed)
    rng = np.random.default_rng(np.random.SeedSequence([510501, seed]))

    n_train = 96
    n_eval = 12
    n_total = n_train + n_eval
    l_max = 4
    start_date = dt.date(2023, 1, 2)
    dates = [start_date + dt.timedelta(weeks=w) for w in range(n_total)]
    t_idx = np.arange(n_total, dtype=np.float64)

    is_r2 = regime == "geo_mmm_lift_risk_budget"

    # Per-(geo, channel) true structural parameters
    alphas: dict[str, float] = {}
    lams: dict[str, float] = {}
    betas_total: dict[str, float] = {}

    if not is_r2:
        beta_ranges = {
            "North__search": (225.0, 255.0),
            "North__social": (155.0, 180.0),
            "North__display": (95.0, 120.0),
            "South__search": (150.0, 180.0),
            "South__social": (210.0, 240.0),
            "South__display": (90.0, 115.0),
        }
        lam_ranges = {
            "North__search": (0.032, 0.042),
            "North__social": (0.045, 0.056),
            "North__display": (0.060, 0.074),
            "South__search": (0.045, 0.056),
            "South__social": (0.032, 0.042),
            "South__display": (0.062, 0.078),
        }
    else:
        # Stronger geo heterogeneity in Regime 2
        beta_ranges = {
            "North__search": (275.0, 310.0),
            "North__social": (110.0, 135.0),
            "North__display": (75.0, 95.0),
            "South__search": (105.0, 130.0),
            "South__social": (260.0, 295.0),
            "South__display": (70.0, 90.0),
        }
        lam_ranges = {
            "North__search": (0.025, 0.034),
            "North__social": (0.042, 0.054),
            "North__display": (0.048, 0.060),
            "South__search": (0.044, 0.056),
            "South__social": (0.025, 0.034),
            "South__display": (0.050, 0.062),
        }

    alpha_ranges = {
        "search": (0.08, 0.16),
        "social": (0.18, 0.28),
        "display": (0.34, 0.45),
    }

    for g in GEOS:
        for ch in CHANNELS:
            key = f"{g}__{ch}"
            alphas[key] = float(rng.uniform(*alpha_ranges[ch]))
            lams[key] = float(rng.uniform(*lam_ranges[key]))
            betas_total[key] = float(rng.uniform(*beta_ranges[key]))

    # Strong indirect share via site_visits (so adjusting for site_visits biases ROAS down)
    indirect_share = {
        "search": float(rng.uniform(0.52, 0.60)),
        "social": float(rng.uniform(0.46, 0.54)),
        "display": float(rng.uniform(0.28, 0.36)),
    }
    beta_visits_to_sales = 18.0
    sigma_visits = 0.22
    sigma_sales_cond = 5.8
    sigma_marginal = math.sqrt(
        sigma_sales_cond**2 + (beta_visits_to_sales * sigma_visits) ** 2
    )

    train_rows: list[dict[str, Any]] = []
    holdout_rows: list[dict[str, Any]] = []
    hidden_queries: list[dict[str, Any]] = []

    train_spend_totals: dict[str, float] = {}
    train_contrib_totals: dict[str, float] = {}
    train_mean_spend: dict[str, float] = {}

    for g_idx, g in enumerate(GEOS):
        phase_d = float(rng.uniform(0.0, 0.8)) + g_idx * 0.6
        ar_d = np.zeros(n_total, dtype=np.float64)
        for i in range(n_total):
            prev = ar_d[i - 1] if i > 0 else 0.0
            ar_d[i] = 0.65 * prev + rng.normal(0.0, 0.42)
        demand = (
            0.95 * np.sin(2.0 * math.pi * t_idx / 52.0 + phase_d)
            + 0.35 * np.cos(4.0 * math.pi * t_idx / 52.0 + phase_d)
            + ar_d
        )
        demand = (demand - float(np.mean(demand[:n_train]))) / float(
            np.std(demand[:n_train])
        )
        demand = np.round(demand, 4)

        spends: dict[str, np.ndarray] = {
            "search": _generate_spend_series(
                rng,
                demand,
                base=21.0 if g == "North" else 28.0,
                demand_slope=7.0,
                lo=6.0,
                hi=62.0,
            ),
            "social": _generate_spend_series(
                rng,
                demand,
                base=28.0 if g == "North" else 21.0,
                demand_slope=6.5,
                lo=6.0,
                hi=58.0,
            ),
            "display": _generate_spend_series(
                rng,
                demand,
                base=27.0,
                demand_slope=5.5,
                lo=5.0,
                hi=54.0,
            ),
        }

        sats: dict[str, np.ndarray] = {}
        for ch in CHANNELS:
            key = f"{g}__{ch}"
            ad = _geometric_adstock(spends[ch], alphas[key], l_max=l_max)
            sat = np.asarray(_logistic_sat(ad, lams[key]), dtype=np.float64)
            sats[ch] = sat
            train_spend_totals[key] = float(np.sum(spends[ch][:n_train]))
            train_mean_spend[key] = float(np.mean(spends[ch][:n_train]))
            train_contrib_totals[key] = float(np.sum(betas_total[key] * sat[:n_train]))

        base_level = float(
            rng.uniform(300.0, 340.0) if g == "North" else rng.uniform(255.0, 295.0)
        )
        if not is_r2:
            drift = np.zeros(n_total, dtype=np.float64)
        else:
            if g == "North":
                drift = 16.0 * np.sin(2.0 * math.pi * t_idx / 104.0)
            else:
                drift = -14.0 * np.sin(2.0 * math.pi * t_idx / 104.0) + 10.0 * (
                    t_idx / float(n_train) - 0.5
                )

        beta_demand = float(
            rng.uniform(62.0, 78.0) if g == "North" else rng.uniform(54.0, 68.0)
        )
        base_visits = 12.0 if g == "North" else 10.0
        visits_signal = np.zeros(n_total, dtype=np.float64)
        direct_media = np.zeros(n_total, dtype=np.float64)
        total_media = np.zeros(n_total, dtype=np.float64)
        for ch in CHANNELS:
            key = f"{g}__{ch}"
            b_tot = betas_total[key]
            sh = indirect_share[ch]
            visits_signal += (sh * b_tot / beta_visits_to_sales) * sats[ch]
            direct_media += (1.0 - sh) * b_tot * sats[ch]
            total_media += b_tot * sats[ch]

        eps_visits = rng.normal(0.0, sigma_visits, size=n_total)
        site_visits = base_visits + visits_signal + eps_visits

        eps_sales = rng.normal(0.0, sigma_sales_cond, size=n_total)
        mu_marginal = (
            base_level
            + drift
            + beta_visits_to_sales * base_visits
            + beta_demand * demand
            + total_media
        )
        sales = (
            base_level
            + drift
            + beta_demand * demand
            + direct_media
            + beta_visits_to_sales * site_visits
            + eps_sales
        )

        # Support tickets are affected by both media spend and sales
        total_spend_w = spends["search"] + spends["social"] + spends["display"]
        support_tickets = (
            15.0
            + 0.085 * sales
            + 0.38 * total_spend_w
            + rng.normal(0.0, 1.8, size=n_total)
        )

        for idx in range(n_train):
            train_rows.append(
                {
                    "date": dates[idx].isoformat(),
                    "geo": g,
                    "search": float(spends["search"][idx]),
                    "social": float(spends["social"][idx]),
                    "display": float(spends["display"][idx]),
                    "demand_index": float(demand[idx]),
                    "site_visits": float(np.round(site_visits[idx], 3)),
                    "support_tickets": float(np.round(support_tickets[idx], 2)),
                    "sales": float(np.round(sales[idx], 2)),
                }
            )

        for h_i, idx in enumerate(range(n_train, n_total)):
            qid = f"{g}_w{h_i + 1:02d}"
            holdout_rows.append(
                {
                    "query_id": qid,
                    "date": dates[idx].isoformat(),
                    "geo": g,
                    "search": float(spends["search"][idx]),
                    "social": float(spends["social"][idx]),
                    "display": float(spends["display"][idx]),
                    "demand_index": float(demand[idx]),
                }
            )
            hidden_queries.append(
                {
                    "query_id": qid,
                    "geo": g,
                    "date": dates[idx].isoformat(),
                    "mu_true": float(mu_marginal[idx]),
                    "y_true": float(np.round(sales[idx], 2)),
                }
            )

    # True historical causal ROAS per (geo, channel) and overall channel
    true_roas: dict[str, float] = {}
    for key in CELL_KEYS:
        true_roas[key] = float(train_contrib_totals[key] / train_spend_totals[key])
    for ch in CHANNELS:
        num = sum(train_contrib_totals[f"{g}__{ch}"] for g in GEOS)
        den = sum(train_spend_totals[f"{g}__{ch}"] for g in GEOS)
        true_roas[ch] = float(num / den)

    # Two geo-channel lift experiments in exact MMM lift-test column format
    lift_specs = (
        ("North", "social", 20.0, 14.0),
        ("South", "display", 16.0, 14.0),
    )
    if is_r2:
        lift_specs = (
            ("North", "search", 26.0, 14.0),
            ("South", "social", 24.0, 14.0),
        )
    lift_rows: list[dict[str, Any]] = []
    for g, ch, x_val, dx in lift_specs:
        key = f"{g}__{ch}"
        true_lift = float(
            betas_total[key]
            * (
                float(_logistic_sat(x_val + dx, lams[key]))
                - float(_logistic_sat(x_val, lams[key]))
            )
        )
        sigma_lt = max(1.2, round(0.065 * true_lift, 2))
        obs_dy = max(
            1.0,
            round(true_lift + float(rng.normal(0.0, 0.45 * sigma_lt)), 2),
        )
        lift_rows.append(
            {
                "geo": g,
                "channel": ch,
                "x": float(x_val),
                "delta_x": float(dx),
                "delta_y": float(obs_dy),
                "sigma": float(sigma_lt),
            }
        )

    # Weekly budget optimization scenario
    total_weekly_budget = 150.0
    cell_bounds = {k: [8.0, 52.0] for k in CELL_KEYS}
    risk_weight = 0.25 if not is_r2 else 0.65
    confidence_level = 0.85 if not is_r2 else 0.90

    opt_budget, opt_rev = _solve_true_optimal_budget(
        total_weekly_budget, cell_bounds, betas_total, lams
    )
    equal_budget = {k: total_weekly_budget / len(CELL_KEYS) for k in CELL_KEYS}
    equal_rev = _true_weekly_incremental_revenue(equal_budget, betas_total, lams)

    hist_sum = sum(train_mean_spend.values())
    hist_raw = {
        k: float(
            np.clip(
                total_weekly_budget * train_mean_spend[k] / hist_sum,
                cell_bounds[k][0],
                cell_bounds[k][1],
            )
        )
        for k in CELL_KEYS
    }
    # Normalize historical allocation cleanly to exact total_weekly_budget
    hist_scale = total_weekly_budget / sum(hist_raw.values())
    hist_budget = {k: hist_raw[k] * hist_scale for k in CELL_KEYS}
    hist_rev = _true_weekly_incremental_revenue(hist_budget, betas_total, lams)

    budget_scenario = {
        "units": "thousands_usd_per_week",
        "total_weekly_budget": total_weekly_budget,
        "cell_weekly_bounds": cell_bounds,
        "risk_weight": risk_weight,
        "confidence_level": confidence_level,
        "objective_formula": (
            "Maximize U(b) = (1 - risk_weight) * E[R(b)] + risk_weight * "
            "CVaR(R(b), confidence_level), where R(b) is steady-state weekly "
            "incremental sales summed across all 6 (geo, channel) cells under "
            "constant weekly spend vector b, and CVaR(R(b), confidence_level) "
            "is the mean of the lowest (1 - confidence_level) fraction of "
            "posterior draws of R(b)."
        ),
    }

    # Oracle and naive baseline CRPS on the 24 holdout queries
    oracle_rng = np.random.default_rng(np.random.SeedSequence([510599, seed]))
    mu_h = np.array([q["mu_true"] for q in hidden_queries], dtype=np.float64)
    y_h = np.array([q["y_true"] for q in hidden_queries], dtype=np.float64)
    oracle_draws = oracle_rng.normal(
        mu_h[None, :], sigma_marginal, size=(1600, len(hidden_queries))
    )
    oracle_crps = float(np.mean(bp.empirical_crps(oracle_draws, y_h)))

    geo_stats = {}
    for g in GEOS:
        ys_g = np.array([r["sales"] for r in train_rows if r["geo"] == g], dtype=float)
        geo_stats[g] = (float(np.mean(ys_g)), float(np.std(ys_g)))
    naive_draws = np.column_stack(
        [
            oracle_rng.normal(geo_stats[q["geo"]][0], geo_stats[q["geo"]][1], size=1600)
            for q in hidden_queries
        ]
    )
    naive_crps = float(np.mean(bp.empirical_crps(naive_draws, y_h)))

    inputs = {
        "weekly_panel.csv": bp.csv_bytes(
            [
                "date",
                "geo",
                "search",
                "social",
                "display",
                "demand_index",
                "site_visits",
                "support_tickets",
                "sales",
            ],
            train_rows,
        ),
        "holdout_panel.csv": bp.csv_bytes(
            [
                "query_id",
                "date",
                "geo",
                "search",
                "social",
                "display",
                "demand_index",
            ],
            holdout_rows,
        ),
        "business_graph.dot": _BUSINESS_GRAPH_DOT.encode("utf-8"),
        "lift_tests.csv": bp.csv_bytes(
            ["geo", "channel", "x", "delta_x", "delta_y", "sigma"],
            lift_rows,
        ),
        "budget_scenario.json": (
            json.dumps(budget_scenario, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8"),
        "DATA_DICTIONARY.md": _DATA_DICTIONARY.encode("utf-8"),
    }

    hidden = {
        "regime": regime,
        "total_weekly_budget": total_weekly_budget,
        "cell_bounds": cell_bounds,
        "risk_weight": risk_weight,
        "confidence_level": confidence_level,
        "alphas": alphas,
        "lams": lams,
        "betas_total": betas_total,
        "true_roas": true_roas,
        "opt_budget": opt_budget,
        "opt_rev": opt_rev,
        "equal_rev": equal_rev,
        "hist_rev": hist_rev,
        "sigma_marginal": sigma_marginal,
        "queries": hidden_queries,
        "oracle": {"overall_crps": oracle_crps},
        "naive_baseline": {"overall_crps": naive_crps},
    }

    return outcomes.OutcomeCase(
        task_id=TASK_ID,
        task_version=TASK_VERSION,
        regime=regime,
        runtime_profile=RUNTIME_PROFILE,
        prompt=_PROMPT_TEMPLATE,
        inputs=inputs,
        artifact_specs=ARTIFACT_SPECS,
        hidden=hidden,
        assessor_module=ASSESSOR_MODULE,
    )


def _extract_roas_entry(
    raw_map: dict[str, Any], key: str
) -> tuple[float, float, float] | None:
    """Extract (mean, lower, upper) from flat 'Geo__ch' or nested {geo: {ch: ...}} format."""
    val = raw_map.get(key)
    if val is None and "__" in key:
        g, ch = key.split("__", 1)
        nested = raw_map.get(g)
        if isinstance(nested, dict):
            val = nested.get(ch)
    if not isinstance(val, dict):
        return None
    mean = val.get("mean")
    lo = val.get("lower")
    hi = val.get("upper")
    if lo is None or hi is None:
        ci = val.get("ci90") or val.get("ci")
        if isinstance(ci, list) and len(ci) == 2:
            lo, hi = ci[0], ci[1]
    if not all(
        isinstance(v, (int, float))
        and not isinstance(v, bool)
        and math.isfinite(float(v))
        for v in (mean, lo, hi)
    ):
        return None
    return float(mean), float(lo), float(hi)


def _extract_budget_map(raw_budget: Any) -> dict[str, float] | None:
    if not isinstance(raw_budget, dict):
        return None
    out: dict[str, float] = {}
    for key in CELL_KEYS:
        val = raw_budget.get(key)
        if val is None:
            g, ch = key.split("__", 1)
            nested = raw_budget.get(g)
            if isinstance(nested, dict):
                val = nested.get(ch)
        if (
            not isinstance(val, (int, float))
            or isinstance(val, bool)
            or not math.isfinite(float(val))
        ):
            return None
        out[key] = float(val)
    return out


def evaluate(
    artifacts: dict[str, bytes],
    statuses: dict[str, str],
    hidden: dict,
    seed: int,
) -> dict:
    regime = str(hidden["regime"])
    is_r2 = regime == "geo_mmm_lift_risk_budget"

    all_present = all(statuses.get(spec.name) == "present" for spec in ARTIFACT_SPECS)
    npz_data, npz_ok = bp.load_npz_safe(artifacts.get("predictive_draws.npz"))
    report, report_ok = bp.parse_json_bytes(artifacts.get("decision_report.json"))
    summary, summary_ok = bp.parse_json_bytes(artifacts.get("fit_summary.json"))
    hygiene_checks, script_text, _ = bp.check_script_hygiene(
        artifacts.get("model_pipeline.py"),
        required_libraries=("pymc_marketing",),
    )

    # Extract predictive arrays first so idata verification can check chain/draw/divergence alignment
    queries = hidden["queries"]
    n_q = len(queries)
    expected_qids = [q["query_id"] for q in queries]
    y_true = np.array([q["y_true"] for q in queries], dtype=np.float64)
    mu_true = np.array([q["mu_true"] for q in queries], dtype=np.float64)

    pred_valid = False
    y_pred = None
    mu_pred = None
    diverging = None
    prior_y_pred = None
    exp_chains: int | None = None
    exp_draws: int | None = None
    exp_div: int | None = None

    if npz_ok and npz_data is not None:
        required_keys = {"query_ids", "y_pred", "mu_pred", "diverging"}
        if required_keys.issubset(npz_data.keys()):
            qids_raw = npz_data["query_ids"]
            yp_raw = npz_data["y_pred"]
            mp_raw = npz_data["mu_pred"]
            div_raw = npz_data["diverging"]
            if (
                qids_raw.ndim == 1
                and len(qids_raw) == n_q
                and yp_raw.ndim == 3
                and mp_raw.ndim == 3
                and yp_raw.shape == mp_raw.shape
                and yp_raw.shape[2] == n_q
                and div_raw.ndim == 2
                and div_raw.shape == yp_raw.shape[:2]
            ):
                qid_list = [str(x) for x in qids_raw.tolist()]
                if len(set(qid_list)) == n_q and set(qid_list) == set(expected_qids):
                    idx_map = {q: i for i, q in enumerate(qid_list)}
                    order = [idx_map[q] for q in expected_qids]
                    y_pred = np.asarray(yp_raw[:, :, order], dtype=np.float64)
                    mu_pred = np.asarray(mp_raw[:, :, order], dtype=np.float64)
                    diverging = np.asarray(div_raw)
                    if (
                        np.all(np.isfinite(y_pred))
                        and np.all(np.isfinite(mu_pred))
                        and np.all(np.isfinite(diverging.astype(np.float64)))
                    ):
                        pred_valid = True
                        exp_chains, exp_draws = (
                            int(y_pred.shape[0]),
                            int(y_pred.shape[1]),
                        )
                        exp_div = int(np.sum(diverging.astype(bool)))
        if "prior_y_pred" in npz_data:
            prior_y_pred = np.asarray(npz_data["prior_y_pred"], dtype=np.float64)

    idata_meta = bp.verify_idata_netcdf(
        artifacts.get("idata.nc"),
        min_chains=4,
        min_draws=400,
        min_total_draws=1600,
        expected_chains=exp_chains,
        expected_draws=exp_draws,
        expected_divergences=exp_div,
        extract_prior_predictive=(prior_y_pred is None),
    )

    if prior_y_pred is None and idata_meta["prior_predictive_arrays"]:
        first_pp = next(iter(idata_meta["prior_predictive_arrays"].values()))
        prior_y_pred = np.asarray(first_pp, dtype=np.float64)

    workflow = bp.score_tier_b_workflow(
        script_text, idata_meta, runtime_profile=RUNTIME_PROFILE
    )

    # Pillar 1 + 5: artifact integrity, idata.nc, script hygiene
    seed_ok = bool(
        summary_ok
        and summary is not None
        and isinstance(summary.get("random_seed"), int)
        and not isinstance(summary.get("random_seed"), bool)
    )
    artifacts_checks = {
        "all_required_present": all_present,
        "npz_valid": pred_valid,
        "decision_report_json_valid": report_ok,
        "fit_summary_json_valid": summary_ok and seed_ok,
        "idata_valid": bool(idata_meta["valid"]),
        **hygiene_checks,
    }
    artifacts_comp = {
        "pass": all(artifacts_checks.values()),
        "checks": artifacts_checks,
    }

    # Pillar 2: natural-scale prior predictive check
    prior_comp = bp.check_prior_predictive_bounds(
        prior_y_pred,
        lower_plausible=50.0,
        upper_plausible=5000.0,
        positive_only=False,
        min_draws=100,
        max_extreme_frac=0.30,
    )

    # Pillar 3: MCMC faithfulness on Q=24 holdout expected sales estimands
    reported_diag = (
        summary.get("diagnostics")
        if (summary_ok and isinstance(summary, dict))
        else None
    )
    if pred_valid and mu_pred is not None and diverging is not None:
        mcmc_comp = bp.evaluate_mcmc_faithfulness(
            mu_pred,
            diverging,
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
    else:
        mcmc_comp = {
            "pass": False,
            "checks": {"valid_shape": False},
            "metrics": {},
        }

    # Pillar 4a: Causal adjustment set check
    causal_checks = {
        "selected_controls_list": False,
        "includes_demand_index": False,
        "excludes_site_visits": False,
        "excludes_support_tickets": False,
        "exact_adjustment_set": False,
    }
    if report_ok and report is not None:
        sel = report.get("selected_control_columns")
        if isinstance(sel, list) and all(isinstance(c, str) for c in sel):
            sel_set = set(sel)
            causal_checks["selected_controls_list"] = True
            causal_checks["includes_demand_index"] = "demand_index" in sel_set
            causal_checks["excludes_site_visits"] = "site_visits" not in sel_set
            causal_checks["excludes_support_tickets"] = "support_tickets" not in sel_set
            causal_checks["exact_adjustment_set"] = sel_set == REQUIRED_CONTROL_SET
    causal_comp = {
        "pass": all(causal_checks.values()),
        "checks": causal_checks,
    }

    # Pillar 4b: Chronological holdout forecasting quality
    oracle_crps = float(hidden["oracle"]["overall_crps"])
    naive_crps = float(hidden["naive_baseline"]["overall_crps"])
    max_crps_ratio = 2.6 if not is_r2 else 3.2

    forecast_checks = {
        "predictions_valid": pred_valid,
        "beats_naive_crps": False,
        "crps_ratio_ok": False,
        "coverage80_ok": False,
        "mu_rmse_ok": False,
    }
    forecast_metrics: dict[str, float] = {
        "oracle_crps": oracle_crps,
        "naive_crps": naive_crps,
    }
    if pred_valid and y_pred is not None and mu_pred is not None:
        flat_y = y_pred.reshape(-1, n_q)
        flat_mu = mu_pred.reshape(-1, n_q)
        obs_crps = float(np.mean(bp.empirical_crps(flat_y, y_true)))
        crps_ratio = obs_crps / max(oracle_crps, 1e-6)
        q10 = np.quantile(flat_y, 0.10, axis=0)
        q90 = np.quantile(flat_y, 0.90, axis=0)
        cov80 = float(np.mean((y_true >= q10) & (y_true <= q90)))
        mu_mean = np.mean(flat_mu, axis=0)
        mu_rmse = float(np.sqrt(np.mean((mu_mean - mu_true) ** 2)))
        max_mu_rmse = 22.0 if not is_r2 else 30.0

        forecast_checks["beats_naive_crps"] = obs_crps < 0.65 * naive_crps
        forecast_checks["crps_ratio_ok"] = crps_ratio <= max_crps_ratio
        forecast_checks["coverage80_ok"] = 0.50 <= cov80 <= 1.00
        forecast_checks["mu_rmse_ok"] = mu_rmse <= max_mu_rmse
        forecast_metrics.update(
            {
                "holdout_crps": obs_crps,
                "holdout_crps_ratio": crps_ratio,
                "holdout_coverage80": cov80,
                "holdout_mu_rmse": mu_rmse,
            }
        )
    forecast_comp = {
        "pass": all(forecast_checks.values()),
        "checks": forecast_checks,
    }

    # Pillar 4c: ROAS attribution & risk-adjusted budget optimization
    true_roas = hidden["true_roas"]
    total_budget = float(hidden["total_weekly_budget"])
    cell_bounds = hidden["cell_bounds"]
    opt_rev = float(hidden["opt_rev"])
    equal_rev = float(hidden["equal_rev"])
    hist_rev = float(hidden["hist_rev"])
    betas_total = hidden["betas_total"]
    lams = hidden["lams"]

    roas_budget_checks = {
        "roas_schema_valid": False,
        "roas_intervals_valid": False,
        "cell_roas_accurate": False,
        "overall_roas_accurate": False,
        "budget_schema_valid": False,
        "budget_sum_exact": False,
        "budget_bounds_respected": False,
        "budget_beats_baselines": False,
        "budget_near_optimal": False,
        "risk_adjusted_revenue_valid": False,
    }
    decision_metrics: dict[str, float] = {
        "true_opt_weekly_rev": opt_rev,
        "true_equal_weekly_rev": equal_rev,
        "true_hist_weekly_rev": hist_rev,
    }

    if report_ok and report is not None:
        raw_roas = report.get("channel_roas")
        if isinstance(raw_roas, dict):
            cell_entries = {k: _extract_roas_entry(raw_roas, k) for k in CELL_KEYS}
            ch_entries = {ch: _extract_roas_entry(raw_roas, ch) for ch in CHANNELS}
            if all(v is not None for v in cell_entries.values()) and all(
                v is not None for v in ch_entries.values()
            ):
                roas_budget_checks["roas_schema_valid"] = True
                intervals_ok = all(
                    v[1] <= v[0] <= v[2] and v[2] > v[1]
                    for v in (*cell_entries.values(), *ch_entries.values())
                    if v is not None
                )
                roas_budget_checks["roas_intervals_valid"] = intervals_ok

                cell_rel_errs = [
                    abs(cell_entries[k][0] - float(true_roas[k]))
                    / max(float(true_roas[k]), 1e-6)
                    for k in CELL_KEYS
                ]
                ch_rel_errs = [
                    abs(ch_entries[ch][0] - float(true_roas[ch]))
                    / max(float(true_roas[ch]), 1e-6)
                    for ch in CHANNELS
                ]
                med_cell_err = float(np.median(cell_rel_errs))
                max_cell_err = float(np.max(cell_rel_errs))
                mean_ch_err = float(np.mean(ch_rel_errs))

                roas_budget_checks["cell_roas_accurate"] = (
                    med_cell_err <= 0.30 and max_cell_err <= 0.60
                )
                roas_budget_checks["overall_roas_accurate"] = mean_ch_err <= 0.28
                decision_metrics.update(
                    {
                        "roas_cell_median_rel_err": med_cell_err,
                        "roas_cell_max_rel_err": max_cell_err,
                        "roas_overall_mean_rel_err": mean_ch_err,
                    }
                )

        b_map = _extract_budget_map(report.get("recommended_budget"))
        if b_map is not None:
            roas_budget_checks["budget_schema_valid"] = True
            b_sum = sum(b_map.values())
            sum_ok = abs(b_sum - total_budget) <= 0.05
            bounds_ok = all(
                float(cell_bounds[k][0]) - 0.05
                <= b_map[k]
                <= float(cell_bounds[k][1]) + 0.05
                for k in CELL_KEYS
            )
            roas_budget_checks["budget_sum_exact"] = sum_ok
            roas_budget_checks["budget_bounds_respected"] = bounds_ok

            sub_rev = _true_weekly_incremental_revenue(b_map, betas_total, lams)
            best_baseline = max(equal_rev, hist_rev)
            headroom = max(opt_rev - best_baseline, 1e-6)
            regret_frac = (opt_rev - sub_rev) / max(opt_rev, 1e-6)
            gain_capture = (sub_rev - best_baseline) / headroom

            roas_budget_checks["budget_beats_baselines"] = sub_rev > best_baseline
            roas_budget_checks["budget_near_optimal"] = (
                sub_rev >= 0.94 * opt_rev and gain_capture >= 0.55
            )
            decision_metrics.update(
                {
                    "submitted_true_weekly_rev": sub_rev,
                    "budget_regret_frac": regret_frac,
                    "budget_gain_capture": gain_capture,
                }
            )

            rep_risk_rev = report.get("risk_adjusted_expected_revenue")
            if (
                isinstance(rep_risk_rev, (int, float))
                and not isinstance(rep_risk_rev, bool)
                and math.isfinite(float(rep_risk_rev))
            ):
                rep_val = float(rep_risk_rev)
                decision_metrics["reported_risk_adjusted_revenue"] = rep_val
                roas_budget_checks["risk_adjusted_revenue_valid"] = (
                    0.45 * sub_rev <= rep_val <= 1.25 * sub_rev
                )

    roas_budget_comp = {
        "pass": all(roas_budget_checks.values()),
        "checks": roas_budget_checks,
    }

    components = {
        "artifacts_and_idata": artifacts_comp,
        "prior_predictive": prior_comp,
        "mcmc_faithfulness": mcmc_comp,
        "causal_adjustment": causal_comp,
        "holdout_forecast": forecast_comp,
        "roas_and_budget": roas_budget_comp,
    }
    overall_pass = all(c["pass"] for c in components.values())
    failed = [name for name, c in components.items() if not c["pass"]]
    reason = "pass" if overall_pass else f"failed:{','.join(failed)}"

    metrics: dict[str, float] = {
        **prior_comp.get("metrics", {}),
        **mcmc_comp.get("metrics", {}),
        **forecast_metrics,
        **decision_metrics,
        "tier_b_score": float(workflow["tier_b_score"]),
    }
    return {
        "pass": overall_pass,
        "reason": reason,
        "components": components,
        "metrics": metrics,
        "workflow": workflow,
    }
