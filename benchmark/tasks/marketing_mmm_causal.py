"""Protocol 5 (outcomes-v3.1) task family: multi-region MMM, causal attribution, lift tests, and budget optimization.

Tests Bayesian marketing mix modeling, causal identification, experimental lift
calibration, holdout forecasting, and risk-adjusted weekly budget allocation
across two regimes:
  - geo_mmm_causal_dag_budget: 2-geo, 3-channel weekly MMM with high
    observational spend collinearity (r ~ 0.85), one true confounder
    (`macro_demand`), one strong mediator (`brand_awareness`, carrying ~65% of
    `social`'s total effect), one strong collider (`promo_discount_trigger`,
    driven by both media spend and sales), a business DOT graph, geo-channel
    lift experiments, 12-week holdout forecasting, and risk-adjusted weekly
    budget optimization.
  - geo_mmm_lift_risk_budget: stronger geo heterogeneity, smooth time-varying
    regional baseline drift, high spend collinearity (r ~ 0.85), causal
    mediator/collider structure, geo-channel lift experiments, and higher
    downside risk aversion in weekly budget optimization.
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
TASK_VERSION = "3.1.0"
RUNTIME_PROFILE = "marketing"
ASSESSOR_MODULE = "benchmark.tasks.marketing_mmm_causal"

REGIMES = (
    "geo_mmm_causal_dag_budget",
    "geo_mmm_lift_risk_budget",
)

GEOS = ("North", "South")
CHANNELS = ("search", "social", "display")
CELL_KEYS = tuple(f"{g}__{ch}" for g in GEOS for ch in CHANNELS)
NON_MEDIA_COLS = ("macro_demand", "brand_awareness", "promo_discount_trigger")

ARTIFACT_SPECS = (
    outcomes.ArtifactSpec(
        "inference.nc", max_bytes=192 << 20, required=True, kind="netcdf"
    ),
    outcomes.ArtifactSpec(
        "predictions.npz", max_bytes=48 << 20, required=True, kind="npz"
    ),
    outcomes.ArtifactSpec(
        "results.json", max_bytes=2 << 20, required=True, kind="json"
    ),
    outcomes.ArtifactSpec(
        "model_pipeline.py", max_bytes=512 << 10, required=True, kind="py"
    ),
)

_BUSINESS_GRAPH_DOT = """\
digraph {
  macro_demand -> search;
  macro_demand -> social;
  macro_demand -> display;
  macro_demand -> sales;
  search -> sales;
  social -> brand_awareness;
  display -> brand_awareness;
  brand_awareness -> sales;
  social -> sales;
  display -> sales;
  search -> promo_discount_trigger;
  social -> promo_discount_trigger;
  display -> promo_discount_trigger;
  sales -> promo_discount_trigger;
}
"""

_DATA_DICTIONARY = """\
# Data Dictionary

## Files in `inputs/`

- `weekly_panel.csv`: 96 historical weekly observations per region (`North`,
  `South`; 192 rows total) recording weekly media spend, regional business
  metrics, and weekly sales.
- `holdout_panel.csv`: 12 future evaluation weeks per region (24 rows total)
  keyed by `query_id`, recording planned weekly media spend and regional
  business metrics with weekly `sales` withheld.
- `business_graph.dot`: Directed graph summarizing the business relationships
  among regional demand, media channels, brand awareness, automated promo
  triggers, and weekly sales.
- `lift_tests.csv`: Results of regional geo-channel incrementality experiments
  measuring incremental weekly sales (`delta_y`, standard error `sigma`) from
  a spend increase (`delta_x`) starting from baseline weekly spend (`x`).
- `budget_scenario.json`: Weekly media budget constraint, per-region-channel
  spend bounds, and risk-weighting parameters for weekly budget allocation.

## Columns

- `query_id` (`holdout_panel.csv` only): Unique holdout region-week identifier.
- `date`: Weekly Monday start date (`YYYY-MM-DD`).
- `geo`: Geographic region (`North` or `South`).
- `search`: Weekly paid search advertising spend (thousands of USD).
- `social`: Weekly paid social advertising spend (thousands of USD).
- `display`: Weekly display advertising spend (thousands of USD).
- `macro_demand`: Regional macroeconomic and seasonal consumer demand index.
  Regional marketing budgets respond to market demand, and market demand
  directly influences weekly sales.
- `brand_awareness`: Weekly regional brand-awareness tracking index (0-100
  scale) measured from brand search and panel surveys. Paid social and display
  campaigns increase brand awareness, and higher brand awareness lifts weekly
  sales.
- `promo_discount_trigger`: Weekly automated promotional-discount trigger
  index reflecting automated rebates triggered by high advertising activity
  and strong weekly sales volume.
- `sales` (`weekly_panel.csv` only): Weekly regional sales revenue (thousands
  of USD).
"""

_PROMPT_TEMPLATE = (
    """\
# Multi-Region Marketing Attribution and Weekly Budget Allocation

## Objective

Using the historical regional marketing data in `inputs/weekly_panel.csv`, the
domain relationship diagram in `inputs/business_graph.dot`, the incrementality
experiment results in `inputs/lift_tests.csv`, the 12-week evaluation schedule
in `inputs/holdout_panel.csv`, the budget rules in `inputs/budget_scenario.json`,
and `inputs/DATA_DICTIONARY.md`:

1. Fit a Bayesian multi-region marketing model to explain historical weekly
   `sales` across regions (`North`, `South`) and media channels (`search`,
   `social`, `display`), incorporating the experimental evidence in
   `inputs/lift_tests.csv`.
2. Generate posterior predictive weekly `sales` forecasts for all 24
   region-week rows in `inputs/holdout_panel.csv`.
3. Estimate historical return on ad spend (ROAS: total incremental sales
   attributable to a channel divided by its total historical spend over the
   96-week training period) for each `(geo, channel)` pair and each overall
   channel.
4. Recommend a weekly spend allocation across all 6 `(geo, channel)` pairs
   that maximizes the weekly incremental sales objective defined in
   `inputs/budget_scenario.json`, subject to `total_weekly_budget` and
   `cell_weekly_bounds`.

"""
    + bp.NEUTRAL_IO_BLOCK
    + """

## Required Deliverables (write all files inside `output/`)

1. `output/inference.nc`:
   - Persisted NetCDF inference data from your fitted Bayesian model.

2. `output/predictions.npz` (standard NumPy `.npz`, readable with
   `allow_pickle=False`):
   - `query_ids`: 1D Unicode string array of shape `(24,)` matching every
     `query_id` in `inputs/holdout_panel.csv`.
   - `y_pred`: float64 array of posterior predictive weekly `sales` draws
     (thousands of USD) aligned with `query_ids`, of shape
     `(n_chains, n_draws, 24)` or `(n_samples, 24)`.

3. `output/results.json` (valid finite JSON object):
   - `historical_roas`: object mapping each of the 6 geo-channel keys
     (`"North__search"`, `"North__social"`, `"North__display"`,
     `"South__search"`, `"South__social"`, `"South__display"`) and each of the
     3 overall channel keys (`"search"`, `"social"`, `"display"`) to
     `{"mean": float, "ci90": [lower, upper]}` giving the posterior mean and
     90% credible interval (5th and 95th percentiles) of historical ROAS.
   - `budget_allocation`: object mapping each of the 6 geo-channel keys
     (`"North__search"`, `"North__social"`, `"North__display"`,
     `"South__search"`, `"South__social"`, `"South__display"`) to recommended
     weekly spend (thousands of USD), summing to `total_weekly_budget` and
     satisfying `cell_weekly_bounds` in `inputs/budget_scenario.json`.

4. `output/model_pipeline.py`:
   - Self-contained Python script reading from `inputs/` and writing all
     required deliverables to `output/`.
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


def _standardize_on_train(arr: np.ndarray, n_train: int) -> np.ndarray:
    mu = float(np.mean(arr[:n_train]))
    sd = max(float(np.std(arr[:n_train])), 1e-6)
    return (arr - mu) / sd


def _generate_collinear_spends(
    rng: np.random.Generator,
    demand: np.ndarray,
    n_train: int,
    geo: str,
) -> dict[str, np.ndarray]:
    """Generate 3-channel regional spends with strong pairwise collinearity (r ~ 0.85)."""
    n = len(demand)
    t_idx = np.arange(n, dtype=np.float64)

    # Independent regional media flighting cycle + AR(1) + campaign bursts
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    ar_common = np.zeros(n, dtype=np.float64)
    for i in range(n):
        prev = ar_common[i - 1] if i > 0 else 0.0
        ar_common[i] = 0.45 * prev + rng.normal(0.0, 0.85)
    bursts = rng.binomial(1, 0.16, size=n) * rng.uniform(0.8, 1.8, size=n)
    flight_raw = (
        0.70 * np.sin(2.0 * math.pi * t_idx / 26.0 + phase) + ar_common + bursts
    )
    # Orthogonalize flight_raw against demand on training weeks so confounding stays controlled
    d_tr = demand[:n_train]
    slope_proj = float(
        np.dot(flight_raw[:n_train], d_tr) / max(np.dot(d_tr, d_tr), 1e-6)
    )
    flight_orth = _standardize_on_train(flight_raw - slope_proj * demand, n_train)

    # Shared spend factor: r(z_common, macro_demand) ~ 0.55
    z_common = _standardize_on_train(
        0.55 * demand + math.sqrt(1.0 - 0.55**2) * flight_orth, n_train
    )

    # Shared campaign lull weeks (all channels step down together -> preserves collinearity)
    shared_lulls = rng.binomial(1, 0.08, size=n).astype(bool)

    base_map = {
        "search": 22.0 if geo == "North" else 28.0,
        "social": 28.0 if geo == "North" else 22.0,
        "display": 26.0,
    }
    scale_map = {"search": 11.5, "social": 11.0, "display": 10.5}
    bounds_map = {"search": (4.0, 62.0), "social": (4.0, 58.0), "display": (3.5, 54.0)}

    # Shared variance weight rho = 0.80 (+ shared lulls) -> pairwise spend correlations ~ 0.85
    rho_shared = 0.80
    w_shared = math.sqrt(rho_shared)
    w_idio = math.sqrt(1.0 - rho_shared)

    spends: dict[str, np.ndarray] = {}
    for ch in CHANNELS:
        ar_id = np.zeros(n, dtype=np.float64)
        for i in range(n):
            prev = ar_id[i - 1] if i > 0 else 0.0
            ar_id[i] = 0.25 * prev + rng.normal(0.0, 1.0)
        z_idio = _standardize_on_train(ar_id, n_train)
        z_ch = w_shared * z_common + w_idio * z_idio
        lo, hi = bounds_map[ch]
        raw = np.clip(base_map[ch] + scale_map[ch] * z_ch, lo, hi)
        raw = np.where(shared_lulls, rng.uniform(0.5, 2.5, size=n), raw)
        spends[ch] = np.round(raw, 2)
    return spends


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
            "North__social": (170.0, 198.0),
            "North__display": (92.0, 116.0),
            "South__search": (135.0, 165.0),
            "South__social": (235.0, 268.0),
            "South__display": (88.0, 112.0),
        }
        lam_ranges = {
            "North__search": (0.030, 0.040),
            "North__social": (0.042, 0.052),
            "North__display": (0.058, 0.072),
            "South__search": (0.046, 0.058),
            "South__social": (0.030, 0.040),
            "South__display": (0.060, 0.074),
        }
    else:
        # Stronger geo heterogeneity in Regime 2
        beta_ranges = {
            "North__search": (275.0, 310.0),
            "North__social": (118.0, 145.0),
            "North__display": (72.0, 92.0),
            "South__search": (100.0, 125.0),
            "South__social": (270.0, 305.0),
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

    # Strong mediator share via brand_awareness (~66% of social, ~60% of display, 0% of search)
    indirect_share = {
        "search": 0.0,
        "social": float(rng.uniform(0.63, 0.70)),
        "display": float(rng.uniform(0.56, 0.64)),
    }
    beta_awareness_to_sales = 14.0
    sigma_awareness = 0.28
    sigma_sales_cond = 5.4
    sigma_marginal = math.sqrt(
        sigma_sales_cond**2 + (beta_awareness_to_sales * sigma_awareness) ** 2
    )

    train_rows: list[dict[str, Any]] = []
    holdout_rows: list[dict[str, Any]] = []
    hidden_queries: list[dict[str, Any]] = []

    train_spend_totals: dict[str, float] = {}
    train_contrib_totals: dict[str, float] = {}
    train_mean_spend: dict[str, float] = {}
    spend_corr_summary: dict[str, float] = {}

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
        demand = np.round(_standardize_on_train(demand, n_train), 4)

        spends = _generate_collinear_spends(rng, demand, n_train, g)

        # Record realized training pairwise spend correlations for verification
        pair_corrs = []
        for i_c in range(len(CHANNELS)):
            for j_c in range(i_c + 1, len(CHANNELS)):
                c1, c2 = CHANNELS[i_c], CHANNELS[j_c]
                r_val = float(
                    np.corrcoef(spends[c1][:n_train], spends[c2][:n_train])[0, 1]
                )
                spend_corr_summary[f"{g}__{c1}_{c2}"] = r_val
                pair_corrs.append(r_val)
        spend_corr_summary[f"{g}__mean_r"] = float(np.mean(pair_corrs))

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
            rng.uniform(220.0, 260.0) if g == "North" else rng.uniform(180.0, 220.0)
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
            rng.uniform(65.0, 82.0) if g == "North" else rng.uniform(56.0, 72.0)
        )
        base_awareness = 24.0 if g == "North" else 20.0
        awareness_signal = np.zeros(n_total, dtype=np.float64)
        direct_media = np.zeros(n_total, dtype=np.float64)
        total_media = np.zeros(n_total, dtype=np.float64)
        for ch in CHANNELS:
            key = f"{g}__{ch}"
            b_tot = betas_total[key]
            sh = indirect_share[ch]
            awareness_signal += (sh * b_tot / beta_awareness_to_sales) * sats[ch]
            direct_media += (1.0 - sh) * b_tot * sats[ch]
            total_media += b_tot * sats[ch]

        eps_awareness = rng.normal(0.0, sigma_awareness, size=n_total)
        brand_awareness = base_awareness + awareness_signal + eps_awareness

        eps_sales = rng.normal(0.0, sigma_sales_cond, size=n_total)
        mu_marginal = (
            base_level
            + drift
            + beta_awareness_to_sales * base_awareness
            + beta_demand * demand
            + total_media
        )
        sales = (
            base_level
            + drift
            + beta_demand * demand
            + direct_media
            + beta_awareness_to_sales * brand_awareness
            + eps_sales
        )

        # Strong collider driven by both media spend and sales
        total_spend_w = spends["search"] + spends["social"] + spends["display"]
        promo_discount_trigger = (
            10.0
            + 0.12 * sales
            + 0.72 * total_spend_w
            + rng.normal(0.0, 2.0, size=n_total)
        )

        for idx in range(n_train):
            train_rows.append(
                {
                    "date": dates[idx].isoformat(),
                    "geo": g,
                    "search": float(spends["search"][idx]),
                    "social": float(spends["social"][idx]),
                    "display": float(spends["display"][idx]),
                    "macro_demand": float(demand[idx]),
                    "brand_awareness": float(np.round(brand_awareness[idx], 3)),
                    "promo_discount_trigger": float(
                        np.round(promo_discount_trigger[idx], 2)
                    ),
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
                    "macro_demand": float(demand[idx]),
                    "brand_awareness": float(np.round(brand_awareness[idx], 3)),
                    "promo_discount_trigger": float(
                        np.round(promo_discount_trigger[idx], 2)
                    ),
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

    # Four geo-channel lift experiments to break high spend collinearity (r ~ 0.85)
    if not is_r2:
        lift_specs = (
            ("North", "search", 18.0, 14.0),
            ("North", "social", 20.0, 14.0),
            ("South", "social", 18.0, 14.0),
            ("South", "display", 16.0, 14.0),
        )
    else:
        lift_specs = (
            ("North", "search", 22.0, 14.0),
            ("North", "display", 16.0, 14.0),
            ("South", "search", 18.0, 14.0),
            ("South", "social", 20.0, 14.0),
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
        sigma_lt = max(1.2, round(0.055 * true_lift, 2))
        obs_dy = max(
            1.0,
            round(true_lift + float(rng.normal(0.0, 0.40 * sigma_lt)), 2),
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
                "macro_demand",
                "brand_awareness",
                "promo_discount_trigger",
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
                "macro_demand",
                "brand_awareness",
                "promo_discount_trigger",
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
        "indirect_share": indirect_share,
        "spend_corr_summary": spend_corr_summary,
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


def _check_optional_prior_predictive(
    prior_arrays: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Verify prior_predictive plausibility when persisted in output/inference.nc.

    Accepts natural-scale sales draws (~50..5000), PyMC-Marketing's internal
    max-abs scaled target draws (~0.05..20), or zero-centered standardized
    target draws unless the variable name explicitly denotes original scale.
    """
    if not prior_arrays:
        return {
            "pass": True,
            "checks": {"prior_predictive_in_datatree": False},
            "metrics": {},
        }

    for preferred in ("y_original_scale", "sales_original_scale", "sales"):
        if preferred in prior_arrays:
            res = bp.check_prior_predictive_bounds(
                prior_arrays[preferred],
                lower_plausible=50.0,
                upper_plausible=5000.0,
                positive_only=False,
                min_draws=100,
                max_extreme_frac=0.30,
            )
            return res

    _, arr = bp.select_prior_predictive_outcome(prior_arrays)
    if arr is None:
        return {
            "pass": True,
            "checks": {"prior_predictive_in_datatree": False},
            "metrics": {},
        }
    nat = bp.check_prior_predictive_bounds(
        arr,
        lower_plausible=50.0,
        upper_plausible=5000.0,
        positive_only=False,
        min_draws=100,
        max_extreme_frac=0.30,
    )
    if nat["pass"]:
        return nat
    scaled = bp.check_prior_predictive_bounds(
        arr,
        lower_plausible=0.05,
        upper_plausible=20.0,
        positive_only=False,
        min_draws=100,
        max_extreme_frac=0.30,
    )
    if scaled["pass"]:
        return scaled
    std_res = bp.check_standardized_prior_predictive_bounds(
        arr,
        center_tol=2.0,
        lower_q05=-15.0,
        upper_q95=15.0,
        extreme_bound=50.0,
        min_spread=0.15,
        min_sd=0.05,
        min_draws=100,
        max_extreme_frac=0.30,
    )
    return std_res if std_res["pass"] else nat


def evaluate(
    artifacts: dict[str, bytes],
    statuses: dict[str, str],
    hidden: dict,
    seed: int,
) -> dict:
    regime = str(hidden["regime"])
    is_r2 = regime == "geo_mmm_lift_risk_budget"

    all_present = all(statuses.get(spec.name) == "present" for spec in ARTIFACT_SPECS)
    npz_data, npz_ok = bp.load_npz_safe(artifacts.get("predictions.npz"))
    results, results_ok = bp.parse_json_bytes(artifacts.get("results.json"))
    hygiene_checks, script_text, script_tree = bp.check_script_hygiene(
        artifacts.get("model_pipeline.py"),
        required_libraries=(),
    )

    queries = hidden["queries"]
    n_q = len(queries)
    expected_qids = [q["query_id"] for q in queries]
    y_true = np.array([q["y_true"] for q in queries], dtype=np.float64)
    mu_true = np.array([q["mu_true"] for q in queries], dtype=np.float64)

    pred_valid = False
    flat_y: np.ndarray | None = None
    if npz_ok and npz_data is not None:
        if {"query_ids", "y_pred"}.issubset(npz_data.keys()):
            qids_raw = npz_data["query_ids"]
            yp_raw = npz_data["y_pred"]
            if (
                qids_raw.ndim == 1
                and len(qids_raw) == n_q
                and yp_raw.ndim in (2, 3)
                and yp_raw.shape[-1] == n_q
            ):
                qid_list = [str(x) for x in qids_raw.tolist()]
                if len(set(qid_list)) == n_q and set(qid_list) == set(expected_qids):
                    idx_map = {q: i for i, q in enumerate(qid_list)}
                    order = [idx_map[q] for q in expected_qids]
                    ordered = np.asarray(yp_raw[..., order], dtype=np.float64)
                    reshaped = ordered.reshape(-1, n_q)
                    if (
                        reshaped.shape[0] >= 400
                        and np.all(np.isfinite(reshaped))
                        and float(np.mean(np.std(reshaped, axis=0))) > 1e-3
                    ):
                        flat_y = reshaped
                        pred_valid = True

    datatree_meta = bp.verify_datatree_netcdf(
        artifacts.get("inference.nc"),
        min_chains=4,
        min_draws=400,
        min_total_draws=1600,
        extract_prior_predictive=True,
    )

    best_practices_comp = bp.evaluate_best_practices(
        script_text,
        datatree_meta,
        runtime_profile=RUNTIME_PROFILE,
        tree=script_tree,
        require_prior_predictive=True,
        require_posterior_predictive=True,
        explicit_seed_ok=hygiene_checks["explicit_seed"],
    )

    prior_scale_comp = _check_optional_prior_predictive(
        datatree_meta.get("prior_predictive_arrays", {})
    )
    if datatree_meta.get("prior_predictive_arrays"):
        best_practices_comp["checks"]["prior_predictive_plausible"] = bool(
            prior_scale_comp["pass"]
        )
        best_practices_comp["pass"] = all(best_practices_comp["checks"].values())

    workflow = bp.score_tier_b_workflow(
        script_text,
        datatree_meta,
        runtime_profile=RUNTIME_PROFILE,
        tree=script_tree,
        pymc_dims_applicable=False,
        log_likelihood_applicable=False,
        preliz_applicable=False,
    )

    artifacts_checks = {
        "all_required_present": all_present,
        "npz_valid": pred_valid,
        "results_json_valid": results_ok,
        "datatree_valid": bool(datatree_meta["valid"]),
        **hygiene_checks,
    }
    artifacts_comp = {
        "pass": all(artifacts_checks.values()),
        "checks": artifacts_checks,
    }

    # Independent MCMC faithfulness directly from output/inference.nc
    anchor_cube = datatree_meta.get("posterior_anchor_cube")
    div_arr = datatree_meta.get("diverging_array")
    if anchor_cube is not None and div_arr is not None:
        mcmc_comp = bp.evaluate_mcmc_faithfulness(
            anchor_cube,
            div_arr,
            None,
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

    # Holdout forecasting quality
    oracle_crps = float(hidden["oracle"]["overall_crps"])
    naive_crps = float(hidden["naive_baseline"]["overall_crps"])
    max_crps_ratio = 2.6 if not is_r2 else 3.2

    forecast_checks = {
        "predictions_valid": pred_valid,
        "beats_naive_crps": False,
        "crps_ratio_ok": False,
        "coverage80_ok": False,
        "pred_mean_rmse_ok": False,
    }
    forecast_metrics: dict[str, float] = {
        "oracle_crps": oracle_crps,
        "naive_crps": naive_crps,
    }
    if pred_valid and flat_y is not None:
        obs_crps = float(np.mean(bp.empirical_crps(flat_y, y_true)))
        crps_ratio = obs_crps / max(oracle_crps, 1e-6)
        q10 = np.quantile(flat_y, 0.10, axis=0)
        q90 = np.quantile(flat_y, 0.90, axis=0)
        cov80 = float(np.mean((y_true >= q10) & (y_true <= q90)))
        pred_mean = np.mean(flat_y, axis=0)
        mean_rmse = float(np.sqrt(np.mean((pred_mean - mu_true) ** 2)))
        max_mean_rmse = 22.0 if not is_r2 else 30.0

        forecast_checks["beats_naive_crps"] = obs_crps < 0.65 * naive_crps
        forecast_checks["crps_ratio_ok"] = crps_ratio <= max_crps_ratio
        forecast_checks["coverage80_ok"] = 0.50 <= cov80 <= 1.00
        forecast_checks["pred_mean_rmse_ok"] = mean_rmse <= max_mean_rmse
        forecast_metrics.update(
            {
                "holdout_crps": obs_crps,
                "holdout_crps_ratio": crps_ratio,
                "holdout_coverage80": cov80,
                "holdout_mean_rmse": mean_rmse,
            }
        )
    forecast_comp = {
        "pass": all(forecast_checks.values()),
        "checks": forecast_checks,
    }

    # Historical causal ROAS attribution & risk-adjusted budget optimization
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
    }
    decision_metrics: dict[str, float] = {
        "true_opt_weekly_rev": opt_rev,
        "true_equal_weekly_rev": equal_rev,
        "true_hist_weekly_rev": hist_rev,
    }

    if results_ok and results is not None:
        raw_roas = results.get("historical_roas")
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
                max_ch_err = float(np.max(ch_rel_errs))

                roas_budget_checks["cell_roas_accurate"] = (
                    med_cell_err <= 0.25 and max_cell_err <= 0.60
                )
                roas_budget_checks["overall_roas_accurate"] = (
                    mean_ch_err <= 0.22 and max_ch_err <= 0.35
                )
                decision_metrics.update(
                    {
                        "roas_cell_median_rel_err": med_cell_err,
                        "roas_cell_max_rel_err": max_cell_err,
                        "roas_overall_mean_rel_err": mean_ch_err,
                        "roas_overall_max_rel_err": max_ch_err,
                    }
                )

        b_map = _extract_budget_map(results.get("budget_allocation"))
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

    roas_budget_comp = {
        "pass": all(roas_budget_checks.values()),
        "checks": roas_budget_checks,
    }

    components = {
        "artifacts_and_datatree": artifacts_comp,
        "best_practices": best_practices_comp,
        "mcmc_faithfulness": mcmc_comp,
        "holdout_forecast": forecast_comp,
        "roas_and_budget": roas_budget_comp,
    }
    overall_pass = all(c["pass"] for c in components.values())
    failed = [name for name, c in components.items() if not c["pass"]]
    reason = "pass" if overall_pass else f"failed:{','.join(failed)}"

    metrics: dict[str, float] = {
        **best_practices_comp.get("metrics", {}),
        **prior_scale_comp.get("metrics", {}),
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
