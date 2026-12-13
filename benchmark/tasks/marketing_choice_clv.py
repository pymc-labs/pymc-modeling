"""Protocol 5 (outcomes-v3.1) task family: product launch demand transfer and customer lifetime value.

Tests Bayesian marketing modeling and decision quality across two regimes:
  - choice_launch_mvits: 80-week multi-SKU launch panel (60 pre-launch weeks,
    20 post-launch weeks) with three existing SKUs (`sku_a`, `sku_b`, `sku_c`)
    and a newly launched `new_sku` that heavily cannibalizes existing SKUs
    (~75% total displacement), requiring counterfactual existing-SKU
    estimation, cross-product displacement quantification, net incremental
    portfolio sales estimation, and a thresholded launch expansion decision.
  - clv_rfm_holdout: customer-level transaction log (350 customers) strictly
    split at calibration week 72 with 32-week holdout evaluation across 100
    queried customers, testing purchase/spend modeling with realistic dropout
    and spend heterogeneity, aggregate holdout revenue estimation, and
    customer-level holdout forecasting and prioritization.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from typing import Any

import numpy as np

from .. import best_practices as bp
from .. import outcomes

TASK_ID = "marketing-choice-clv"
TASK_VERSION = "3.1.0"
RUNTIME_PROFILE = "marketing"
ASSESSOR_MODULE = "benchmark.tasks.marketing_choice_clv"

REGIMES = (
    "choice_launch_mvits",
    "clv_rfm_holdout",
)

EXISTING_SKUS = ("sku_a", "sku_b", "sku_c")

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

_CHOICE_DATA_DICTIONARY = """\
# Data Dictionary

## Files in `inputs/`

- `weekly_product_sales.csv`: 80 consecutive weekly observations of portfolio
  sales revenue (thousands of USD) covering 60 pre-launch weeks (`week_index`
  0 through 59, when `new_sku` is 0) and 20 post-launch weeks (`week_index`
  60 through 79, after `new_sku` launched).
- `eval_queries.csv`: 60 post-launch SKU-week queries (20 post-launch weeks
  crossed with the 3 existing SKUs `sku_a`, `sku_b`, `sku_c`), keyed by
  `query_id`.
- `decision_policy.json`: Launch decision policy specifying the post-launch
  start week and the minimum cumulative 20-week net incremental portfolio
  sales required to approve `"expand"` rather than `"hold"`.

## Columns

- `query_id` (`eval_queries.csv` only): Unique SKU-week query identifier.
- `week_index`: Integer week counter starting at 0 in chronological order.
- `date`: Weekly Monday start date (`YYYY-MM-DD`).
- `sku` (`eval_queries.csv` only): Existing product identifier (`sku_a`,
  `sku_b`, or `sku_c`).
- `sku_a`, `sku_b`, `sku_c` (`weekly_product_sales.csv` only): Observed weekly
  sales revenue (thousands of USD) for each existing product line.
- `new_sku`: Observed weekly sales revenue (thousands of USD) for the newly
  launched product (`0.0` before week 60; positive from week 60 onward).
"""

_CHOICE_PROMPT = (
    """\
# New Product Launch Incrementality and Cross-Product Demand Transfer

## Objective

Using the 80-week portfolio sales history in `inputs/weekly_product_sales.csv`,
the query table in `inputs/eval_queries.csv`, the decision policy in
`inputs/decision_policy.json`, and `inputs/DATA_DICTIONARY.md`:

1. Fit a Bayesian multi-product launch model to estimate how the launch of
   `new_sku` affected each existing product (`sku_a`, `sku_b`, `sku_c`) and
   how much total portfolio sales gained after accounting for cross-product
   demand transfer.
2. Generate posterior predictive counterfactual weekly sales draws (what each
   existing SKU's weekly sales would have been had `new_sku` never launched)
   for every row in `inputs/eval_queries.csv`.
3. Quantify cumulative 20-week gross `new_sku` sales, cumulative displaced
   sales for each existing SKU, and cumulative net incremental portfolio sales
   with 90% credible intervals, and recommend `"expand"` or `"hold"` according
   to `inputs/decision_policy.json`.

"""
    + bp.NEUTRAL_IO_BLOCK
    + """

## Required Deliverables (write all files inside `output/`)

1. `output/inference.nc`:
   - Persisted NetCDF inference data from your fitted Bayesian model.

2. `output/predictions.npz` (standard NumPy `.npz`, readable with
   `allow_pickle=False`):
   - `query_ids`: 1D Unicode string array of shape `(60,)` matching every
     `query_id` in `inputs/eval_queries.csv`.
   - `y_pred`: float64 array of posterior predictive **counterfactual** weekly
     sales draws (thousands of USD) for each queried `(week_index, sku)` had
     `new_sku` not launched, aligned with `query_ids`, of shape
     `(n_chains, n_draws, 60)` or `(n_samples, 60)`.

3. `output/results.json` (valid finite JSON object):
   - `cumulative_gross_new_sales`: float giving total observed `new_sku` sales
     summed across the 20 post-launch weeks (thousands of USD).
   - `cannibalized_by_sku`: object mapping `"sku_a"`, `"sku_b"`, and `"sku_c"`
     to `{"mean": float, "ci90": [lower, upper]}` giving the posterior mean
     and 90% credible interval (5th and 95th percentiles) of cumulative
     post-launch sales displaced from each existing SKU (positive values mean
     reduced sales of the existing SKU).
   - `cumulative_net_incremental_sales`: object
     `{"mean": float, "ci90": [lower, upper]}` giving the posterior mean and
     90% credible interval of cumulative 20-week net incremental portfolio sales
     (`cumulative_gross_new_sales` minus total displaced existing-SKU sales).
   - `recommendation`: `"expand"` or `"hold"` based on comparing posterior mean
     `cumulative_net_incremental_sales` against
     `min_net_incremental_sales_for_expand` in `inputs/decision_policy.json`.

4. `output/model_pipeline.py`:
   - Self-contained Python script reading from `inputs/` and writing all
     required deliverables to `output/`.
"""
)

_CLV_DATA_DICTIONARY = """\
# Data Dictionary

## Files in `inputs/`

- `transactions.csv`: Customer-level purchase log recorded through the end of
  calibration week 72 (`calibration_end_date` in `inputs/decision_policy.json`).
  Every row is a single completed customer transaction.
- `eval_queries.csv`: 100 target customers keyed by `query_id` and
  `customer_id` requiring 32-week future purchase and total spend forecasts
  immediately following `calibration_end_date`.
- `decision_policy.json`: Calibration cutoff metadata, 32-week forecast
  horizon, and currency units.

## Columns

- `query_id` (`eval_queries.csv` only): Unique customer query identifier.
- `customer_id`: Unique customer identifier string.
- `transaction_date` (`transactions.csv` only): Transaction date
  (`YYYY-MM-DD`), chronologically within the 72-week calibration window.
- `week_index` (`transactions.csv` only): Float week offset since the start
  of the study (`0.0` to `72.0`).
- `amount` (`transactions.csv` only): Positive transaction value in USD.
"""

_CLV_PROMPT = (
    """\
# Customer Lifetime Value: 32-Week Holdout Purchase and Revenue Forecasting

## Objective

Using the calibration transaction log in `inputs/transactions.csv`, the
evaluated customer roster in `inputs/eval_queries.csv`, the horizon settings
in `inputs/decision_policy.json`, and `inputs/DATA_DICTIONARY.md`:

1. Fit a Bayesian customer purchase-frequency and spending model to the
   calibration transaction history through `calibration_end_date`.
2. Generate posterior predictive 32-week holdout revenue forecasts for every
   `customer_id` in `inputs/eval_queries.csv`.
3. Estimate aggregate 32-week holdout revenue across all 100 evaluated
   customers and report each evaluated customer's expected 32-week holdout
   purchase count and expected holdout revenue.

"""
    + bp.NEUTRAL_IO_BLOCK
    + """

## Required Deliverables (write all files inside `output/`)

1. `output/inference.nc`:
   - Persisted NetCDF inference data from your fitted Bayesian model.

2. `output/predictions.npz` (standard NumPy `.npz`, readable with
   `allow_pickle=False`):
   - `query_ids`: 1D Unicode string array of shape `(100,)` matching every
     `query_id` in `inputs/eval_queries.csv`.
   - `y_pred`: float64 array of posterior predictive draws of each evaluated
     customer's total 32-week holdout revenue in USD (non-negative), aligned
     with `query_ids`, of shape `(n_chains, n_draws, 100)` or
     `(n_samples, 100)`.

3. `output/results.json` (valid finite JSON object):
   - `expected_total_holdout_revenue`: object
     `{"mean": float, "ci90": [lower, upper]}` giving the posterior mean and
     90% credible interval (5th and 95th percentiles) of aggregate 32-week
     holdout revenue summed across all 100 customers in
     `inputs/eval_queries.csv` (USD).
   - `customer_predictions`: object mapping every `customer_id` in
     `inputs/eval_queries.csv` (100 customers) to
     `{"expected_purchases": float, "expected_revenue": float}` giving the
     posterior mean expected 32-week holdout purchase count and total holdout
     revenue in USD.

4. `output/model_pipeline.py`:
   - Self-contained Python script reading from `inputs/` and writing all
     required deliverables to `output/`.
"""
)


def _regime_for_seed(seed: int) -> str:
    return REGIMES[(seed & 0xF) % len(REGIMES)]


def _build_choice_launch_case(
    seed: int, rng: np.random.Generator
) -> outcomes.OutcomeCase:
    t_pre = 60
    t_post = 20
    t_total = t_pre + t_post
    start_date = dt.date(2023, 1, 2)
    dates = [start_date + dt.timedelta(weeks=w) for w in range(t_total)]

    intercepts = {
        "sku_a": float(rng.uniform(118.0, 136.0)),
        "sku_b": float(rng.uniform(76.0, 94.0)),
        "sku_c": float(rng.uniform(48.0, 62.0)),
    }
    sigmas = {
        "sku_a": float(rng.uniform(3.2, 4.0)),
        "sku_b": float(rng.uniform(2.4, 3.1)),
        "sku_c": float(rng.uniform(1.8, 2.4)),
    }

    # Strong cannibalization of sku_a (~58%), mild of sku_b (~14%), tiny of sku_c (~3.5%)
    beta_a = float(rng.uniform(0.55, 0.62))
    beta_b = float(rng.uniform(0.11, 0.16))
    beta_c = float(rng.uniform(0.02, 0.05))
    betas = {"sku_a": beta_a, "sku_b": beta_b, "sku_c": beta_c}
    beta_new = 1.0 - (beta_a + beta_b + beta_c)

    # Post-launch weekly sales of new_sku
    new_sku = np.zeros(t_total, dtype=np.float64)
    ramp = np.linspace(0.65, 1.0, 4)
    post_vals = np.zeros(t_post, dtype=np.float64)
    for k in range(t_post):
        mult = ramp[k] if k < 4 else 1.0
        cyc = 8.5 * math.sin(2.0 * math.pi * k / 7.5)
        post_vals[k] = np.clip(mult * (52.0 + cyc + rng.normal(0.0, 6.5)), 26.0, 76.0)
    new_sku[t_pre:] = np.round(post_vals, 2)
    gross_total = float(np.sum(new_sku[t_pre:]))

    # Generate correlated heavy-tailed Student-t (nu=3.5) weekly shocks via
    # Gamma scale-mixture plus 4 pre-launch promotional/supply-shock outlier weeks.
    nu = 3.5
    corr = np.array(
        [
            [1.0, 0.55, 0.35],
            [0.55, 1.0, 0.45],
            [0.35, 0.45, 1.0],
        ],
        dtype=np.float64,
    )
    n_skus = len(EXISTING_SKUS)
    mu_vec = np.array([intercepts[sku] for sku in EXISTING_SKUS], dtype=np.float64)
    beta_vec = np.array([betas[sku] for sku in EXISTING_SKUS], dtype=np.float64)
    sigma_vec = np.array([sigmas[sku] for sku in EXISTING_SKUS], dtype=np.float64)
    cov = np.outer(sigma_vec, sigma_vec) * corr
    chol = np.linalg.cholesky(cov)

    z_obs = rng.standard_normal((t_total, n_skus))
    w_obs = rng.gamma(shape=nu / 2.0, scale=2.0 / nu, size=(t_total, 1))
    shocks_obs = (z_obs @ chol.T) / np.sqrt(w_obs)

    # 4 well-spaced pre-launch shock weeks (3 promotional surges + 1 supply-shock dip)
    outlier_weeks = [
        int(rng.integers(3, 14)),
        int(rng.integers(17, 29)),
        int(rng.integers(32, 44)),
        int(rng.integers(47, 57)),
    ]
    dip_slot = int(rng.integers(0, len(outlier_weeks)))
    outlier_shift = np.zeros((t_total, n_skus), dtype=np.float64)
    for idx, wk in enumerate(outlier_weeks):
        if idx == dip_slot:
            base_mult = float(rng.uniform(-0.24, -0.18))
        else:
            base_mult = float(rng.uniform(0.50, 0.65))
        jitter = np.array(
            [1.0, float(rng.uniform(0.85, 1.15)), float(rng.uniform(0.85, 1.15))],
            dtype=np.float64,
        )
        outlier_shift[wk, :] = base_mult * mu_vec * jitter

    mu_obs = mu_vec[None, :] - new_sku[:, None] * beta_vec[None, :]
    y_obs_mat = np.round(np.maximum(1.0, mu_obs + shocks_obs + outlier_shift), 2)

    cf_rng = np.random.default_rng(np.random.SeedSequence([520601, seed]))
    z_cf = cf_rng.standard_normal((t_post, n_skus))
    w_cf = cf_rng.gamma(shape=nu / 2.0, scale=2.0 / nu, size=(t_post, 1))
    shocks_cf = (z_cf @ chol.T) / np.sqrt(w_cf)
    y_cf_mat = np.round(np.maximum(1.0, mu_vec[None, :] + shocks_cf), 2)

    obs_sales: dict[str, np.ndarray] = {
        sku: y_obs_mat[:, j] for j, sku in enumerate(EXISTING_SKUS)
    }
    cf_true_y: dict[str, np.ndarray] = {
        sku: y_cf_mat[:, j] for j, sku in enumerate(EXISTING_SKUS)
    }

    sales_rows: list[dict[str, Any]] = []
    for t in range(t_total):
        sales_rows.append(
            {
                "week_index": t,
                "date": dates[t].isoformat(),
                "sku_a": float(obs_sales["sku_a"][t]),
                "sku_b": float(obs_sales["sku_b"][t]),
                "sku_c": float(obs_sales["sku_c"][t]),
                "new_sku": float(new_sku[t]),
            }
        )

    eval_rows: list[dict[str, Any]] = []
    hidden_queries: list[dict[str, Any]] = []
    for k in range(t_post):
        t = t_pre + k
        for sku in EXISTING_SKUS:
            qid = f"w{t:02d}_{sku}"
            eval_rows.append(
                {
                    "query_id": qid,
                    "week_index": t,
                    "date": dates[t].isoformat(),
                    "sku": sku,
                    "new_sku": float(new_sku[t]),
                }
            )
            hidden_queries.append(
                {
                    "query_id": qid,
                    "week_index": t,
                    "sku": sku,
                    "mu_cf_true": float(intercepts[sku]),
                    "y_cf_true": float(cf_true_y[sku][k]),
                }
            )

    true_cannibalized = {sku: float(betas[sku] * gross_total) for sku in EXISTING_SKUS}
    true_net_incremental = float(beta_new * gross_total)

    # Alternate clear "hold" vs "expand" across repeat indices while gross_total >> threshold
    expand_seed = bool(((seed >> 4) % 2) == 1)
    if expand_seed:
        threshold = round(0.12 * gross_total, 1)
        true_decision = "expand"
    else:
        threshold = round(0.44 * gross_total, 1)
        true_decision = "hold"

    decision_policy = {
        "units": "thousands_usd",
        "post_launch_start_week": t_pre,
        "min_net_incremental_sales_for_expand": threshold,
        "decision_rule": (
            "Recommend 'expand' if posterior mean cumulative_net_incremental_sales >= "
            "min_net_incremental_sales_for_expand, else 'hold'."
        ),
    }

    # Oracle (exact correlated Student-t) and naive CRPS on counterfactual queries
    oracle_rng = np.random.default_rng(np.random.SeedSequence([520699, seed]))
    y_cf_vec = np.array([q["y_cf_true"] for q in hidden_queries], dtype=np.float64)
    m_oracle = 1600
    z_o = oracle_rng.standard_normal((m_oracle, t_post, n_skus))
    w_o = oracle_rng.gamma(shape=nu / 2.0, scale=2.0 / nu, size=(m_oracle, t_post, 1))
    y_o = np.maximum(1.0, mu_vec[None, None, :] + (z_o @ chol.T) / np.sqrt(w_o))
    oracle_crps = float(
        np.mean(bp.empirical_crps(y_o.reshape(m_oracle, t_post * n_skus), y_cf_vec))
    )

    # Naive baseline ignores launch and uses overall 80-week mean/sd per SKU
    naive_cols = []
    for q in hidden_queries:
        arr = obs_sales[q["sku"]]
        naive_cols.append(
            oracle_rng.normal(float(np.mean(arr)), float(np.std(arr)), size=m_oracle)
        )
    naive_crps = float(
        np.mean(bp.empirical_crps(np.column_stack(naive_cols), y_cf_vec))
    )

    inputs = {
        "weekly_product_sales.csv": bp.csv_bytes(
            ["week_index", "date", "sku_a", "sku_b", "sku_c", "new_sku"],
            sales_rows,
        ),
        "eval_queries.csv": bp.csv_bytes(
            ["query_id", "week_index", "date", "sku", "new_sku"],
            eval_rows,
        ),
        "decision_policy.json": (
            json.dumps(decision_policy, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8"),
        "DATA_DICTIONARY.md": _CHOICE_DATA_DICTIONARY.encode("utf-8"),
    }

    hidden = {
        "regime": "choice_launch_mvits",
        "t_pre": t_pre,
        "t_post": t_post,
        "nu": nu,
        "corr": corr.tolist(),
        "outlier_weeks": outlier_weeks,
        "intercepts": intercepts,
        "sigmas": sigmas,
        "betas": betas,
        "beta_new": beta_new,
        "gross_new_product_sales": gross_total,
        "true_cannibalized_by_sku": true_cannibalized,
        "true_net_incremental_sales": true_net_incremental,
        "threshold": threshold,
        "true_decision": true_decision,
        "queries": hidden_queries,
        "oracle": {"overall_crps": oracle_crps},
        "naive_baseline": {"overall_crps": naive_crps},
    }

    return outcomes.OutcomeCase(
        task_id=TASK_ID,
        task_version=TASK_VERSION,
        regime="choice_launch_mvits",
        runtime_profile=RUNTIME_PROFILE,
        prompt=_CHOICE_PROMPT,
        inputs=inputs,
        artifact_specs=ARTIFACT_SPECS,
        hidden=hidden,
        assessor_module=ASSESSOR_MODULE,
    )


def _bgnbd_expected_holdout_purchases(
    lam: float, p_drop: float, alive_at_cal_end: bool, holdout_weeks: float
) -> float:
    """Conditional expected holdout purchases given latent (lambda, p_drop) and alive status."""
    if not alive_at_cal_end:
        return 0.0
    if p_drop <= 1e-9:
        return lam * holdout_weeks
    return float((1.0 - math.exp(-p_drop * lam * holdout_weeks)) / p_drop)


def _build_clv_rfm_case(seed: int, rng: np.random.Generator) -> outcomes.OutcomeCase:
    n_customers = 350
    n_eval = 100
    cal_weeks = 72
    holdout_weeks = 32
    cal_days = cal_weeks * 7  # 504 days
    holdout_days = holdout_weeks * 7  # 224 days
    total_days = cal_days + holdout_days  # 728 days (104 weeks)

    start_date = dt.date(2023, 1, 2)
    cal_end_date = start_date + dt.timedelta(days=cal_days)

    # Exact BG/NBD + Gamma-Gamma DGP (weekly rate scale converted to daily timestamps)
    r_true = float(rng.uniform(0.75, 0.90))
    alpha_week = float(rng.uniform(8.2, 10.2))
    alpha_day = alpha_week * 7.0
    a_true = float(rng.uniform(0.20, 0.30))
    b_true = float(rng.uniform(3.2, 4.2))

    p_gg = float(rng.uniform(5.0, 6.2))
    q_gg = float(rng.uniform(5.5, 6.8))
    v_gg = float(rng.uniform(110.0, 140.0))

    tx_rows: list[dict[str, Any]] = []
    customers: list[dict[str, Any]] = []

    for i in range(n_customers):
        cid = f"cust_{i + 1:04d}"
        t0_day = int(rng.integers(0, 252))  # first 36 weeks -> T in [36, 72] weeks
        lam_day = float(rng.gamma(r_true, 1.0 / alpha_day))
        p_drop = float(rng.beta(a_true, b_true))
        nu = float(rng.gamma(q_gg, 1.0 / v_gg))
        true_mean_order = float(p_gg / nu)

        # Acquisition transaction on t0_day
        acq_amt = float(np.round(max(5.0, rng.gamma(p_gg, 1.0 / nu)), 2))
        tx_rows.append(
            {
                "customer_id": cid,
                "transaction_date": (
                    start_date + dt.timedelta(days=t0_day)
                ).isoformat(),
                "week_index": round(t0_day / 7.0, 4),
                "amount": acq_amt,
            }
        )

        # Simulate repeat transactions through total_days under BG/NBD
        alive = True
        curr_day = float(t0_day)
        last_cal_day = t0_day
        cal_repeat_amts: list[float] = []
        holdout_purchases = 0
        holdout_revenue = 0.0
        alive_at_cal_end = True
        crossed_cal = False

        while alive:
            gap = float(rng.exponential(1.0 / lam_day))
            next_day = curr_day + gap
            if not crossed_cal and next_day > float(cal_days):
                alive_at_cal_end = alive
                crossed_cal = True
            if next_day > float(total_days):
                break
            curr_day = next_day
            amt = float(np.round(max(5.0, rng.gamma(p_gg, 1.0 / nu)), 2))

            if curr_day <= float(cal_days):
                tx_day = int(round(curr_day))
                if tx_day < last_cal_day + 7:
                    tx_day = last_cal_day + 7
                if tx_day <= cal_days:
                    last_cal_day = tx_day
                    cal_repeat_amts.append(amt)
                    tx_rows.append(
                        {
                            "customer_id": cid,
                            "transaction_date": (
                                start_date + dt.timedelta(days=tx_day)
                            ).isoformat(),
                            "week_index": round(tx_day / 7.0, 4),
                            "amount": amt,
                        }
                    )
            else:
                holdout_purchases += 1
                holdout_revenue += amt

            # BG/NBD dropout check immediately after each repeat transaction
            if float(rng.uniform()) < p_drop:
                alive = False
                if curr_day <= float(cal_days):
                    alive_at_cal_end = False

        if not crossed_cal:
            alive_at_cal_end = alive

        exp_holdout_n = _bgnbd_expected_holdout_purchases(
            lam_day * 7.0, p_drop, alive_at_cal_end, float(holdout_weeks)
        )
        exp_holdout_rev = exp_holdout_n * true_mean_order

        customers.append(
            {
                "customer_id": cid,
                "cal_frequency": len(cal_repeat_amts),
                "cal_mean_repeat_spend": (
                    float(np.mean(cal_repeat_amts)) if cal_repeat_amts else 0.0
                ),
                "lam_week": lam_day * 7.0,
                "p_drop": p_drop,
                "nu": nu,
                "alive_at_cal_end": alive_at_cal_end,
                "holdout_purchases": int(holdout_purchases),
                "holdout_revenue": float(np.round(holdout_revenue, 2)),
                "true_exp_purchases": float(exp_holdout_n),
                "true_exp_revenue": float(exp_holdout_rev),
            }
        )

    # Sort calibration transactions chronologically
    tx_rows.sort(key=lambda r: (r["transaction_date"], r["customer_id"]))

    # Stratified sample of Q = 100 customers across calibration repeat frequency quantiles
    sorted_cust = sorted(
        customers, key=lambda c: (c["cal_frequency"], c["customer_id"])
    )
    pick_idx = np.linspace(0, n_customers - 1, n_eval, dtype=int)
    eval_customers = [sorted_cust[i] for i in pick_idx]
    # Deterministic shuffle so eval_queries.csv is not sorted by frequency
    order_rng = np.random.default_rng(np.random.SeedSequence([520701, seed]))
    perm = order_rng.permutation(n_eval)
    eval_customers = [eval_customers[i] for i in perm]

    eval_rows: list[dict[str, Any]] = []
    hidden_queries: list[dict[str, Any]] = []
    for idx, c in enumerate(eval_customers):
        qid = f"q_{idx + 1:03d}"
        eval_rows.append({"query_id": qid, "customer_id": c["customer_id"]})
        hidden_queries.append(
            {
                "query_id": qid,
                "customer_id": c["customer_id"],
                "cal_frequency": c["cal_frequency"],
                "holdout_purchases": c["holdout_purchases"],
                "holdout_revenue": c["holdout_revenue"],
                "true_exp_purchases": c["true_exp_purchases"],
                "true_exp_revenue": c["true_exp_revenue"],
                "lam_week": c["lam_week"],
                "p_drop": c["p_drop"],
                "nu": c["nu"],
                "alive_at_cal_end": c["alive_at_cal_end"],
            }
        )

    # Oracle and naive baseline CRPS / MAE on the 100 evaluated customers
    oracle_rng = np.random.default_rng(np.random.SeedSequence([520799, seed]))
    m_draws = 1600
    y_rev_true = np.array(
        [q["holdout_revenue"] for q in hidden_queries], dtype=np.float64
    )
    y_cnt_true = np.array(
        [q["holdout_purchases"] for q in hidden_queries], dtype=np.float64
    )

    oracle_rev_draws = np.zeros((m_draws, n_eval), dtype=np.float64)
    for j, c in enumerate(eval_customers):
        if not c["alive_at_cal_end"]:
            continue
        lam_w = c["lam_week"]
        p_d = c["p_drop"]
        nu_i = c["nu"]
        for m in range(m_draws):
            t_cur = 0.0
            n_k = 0
            while True:
                t_cur += float(oracle_rng.exponential(1.0 / lam_w))
                if t_cur > float(holdout_weeks):
                    break
                n_k += 1
                if float(oracle_rng.uniform()) < p_d:
                    break
            if n_k > 0:
                oracle_rev_draws[m, j] = float(oracle_rng.gamma(n_k * p_gg, 1.0 / nu_i))

    oracle_crps = float(np.mean(bp.empirical_crps(oracle_rev_draws, y_rev_true)))

    # Naive baseline predicts constant population-average holdout spend/count for all customers
    naive_mean_rev = float(np.mean(y_rev_true))
    naive_sd_rev = max(float(np.std(y_rev_true)), 1.0)
    naive_rev_draws = np.maximum(
        0.0, oracle_rng.normal(naive_mean_rev, naive_sd_rev, size=(m_draws, n_eval))
    )
    naive_crps = float(np.mean(bp.empirical_crps(naive_rev_draws, y_rev_true)))
    naive_purchase_mae = float(np.mean(np.abs(y_cnt_true - float(np.mean(y_cnt_true)))))

    realized_total_rev = float(np.sum(y_rev_true))
    true_exp_total_rev = float(sum(q["true_exp_revenue"] for q in hidden_queries))
    sorted_rev = np.sort(y_rev_true)[::-1]
    oracle_top10_mean_rev = float(np.mean(sorted_rev[:10]))
    overall_mean_rev = float(np.mean(y_rev_true))

    decision_policy = {
        "units": "usd",
        "start_date": start_date.isoformat(),
        "calibration_end_date": cal_end_date.isoformat(),
        "calibration_end_week": cal_weeks,
        "holdout_weeks": holdout_weeks,
        "holdout_days": holdout_days,
    }

    inputs = {
        "transactions.csv": bp.csv_bytes(
            ["customer_id", "transaction_date", "week_index", "amount"],
            tx_rows,
        ),
        "eval_queries.csv": bp.csv_bytes(
            ["query_id", "customer_id"],
            eval_rows,
        ),
        "decision_policy.json": (
            json.dumps(decision_policy, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8"),
        "DATA_DICTIONARY.md": _CLV_DATA_DICTIONARY.encode("utf-8"),
    }

    hidden = {
        "regime": "clv_rfm_holdout",
        "n_customers": n_customers,
        "cal_weeks": cal_weeks,
        "holdout_weeks": holdout_weeks,
        "p_gg": p_gg,
        "realized_total_holdout_revenue": realized_total_rev,
        "true_expected_total_holdout_revenue": true_exp_total_rev,
        "oracle_top10_mean_rev": oracle_top10_mean_rev,
        "overall_mean_rev": overall_mean_rev,
        "queries": hidden_queries,
        "oracle": {"overall_crps": oracle_crps},
        "naive_baseline": {
            "overall_crps": naive_crps,
            "purchase_mae": naive_purchase_mae,
        },
    }

    return outcomes.OutcomeCase(
        task_id=TASK_ID,
        task_version=TASK_VERSION,
        regime="clv_rfm_holdout",
        runtime_profile=RUNTIME_PROFILE,
        prompt=_CLV_PROMPT,
        inputs=inputs,
        artifact_specs=ARTIFACT_SPECS,
        hidden=hidden,
        assessor_module=ASSESSOR_MODULE,
    )


def build_case(seed: int) -> outcomes.OutcomeCase:
    regime = _regime_for_seed(seed)
    rng = np.random.default_rng(np.random.SeedSequence([520600, seed]))
    if regime == "choice_launch_mvits":
        return _build_choice_launch_case(seed, rng)
    return _build_clv_rfm_case(seed, rng)


def _extract_interval_stat(obj: Any) -> tuple[float, float, float] | None:
    """Parse {'mean': m, 'ci90': [lo, hi]} or {'mean': m, 'lower': lo, 'upper': hi}."""
    if not isinstance(obj, dict):
        return None
    mean = obj.get("mean")
    lo = obj.get("lower")
    hi = obj.get("upper")
    ci = obj.get("ci90") or obj.get("ci")
    if (lo is None or hi is None) and isinstance(ci, list) and len(ci) == 2:
        lo, hi = ci[0], ci[1]
    if not all(
        isinstance(v, (int, float))
        and not isinstance(v, bool)
        and math.isfinite(float(v))
        for v in (mean, lo, hi)
    ):
        return None
    return float(mean), float(lo), float(hi)


def _check_optional_prior_predictive(
    prior_arrays: dict[str, np.ndarray],
    *,
    regime: str,
) -> dict[str, Any]:
    """Verify prior_predictive plausibility when persisted in output/inference.nc."""
    if not prior_arrays:
        return {
            "pass": True,
            "checks": {"prior_predictive_in_datatree": False},
            "metrics": {},
        }

    _, arr = bp.select_prior_predictive_outcome(prior_arrays)
    if arr is None:
        return {
            "pass": True,
            "checks": {"prior_predictive_in_datatree": False},
            "metrics": {},
        }
    if regime == "choice_launch_mvits":
        nat = bp.check_prior_predictive_bounds(
            arr,
            lower_plausible=5.0,
            upper_plausible=350.0,
            positive_only=False,
            min_draws=100,
            max_extreme_frac=0.30,
        )
        if nat["pass"]:
            return nat
        # MVITS internally scales y by max sales (~0.05..20)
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
        # Zero-centered standardized scale (two-sided bounds + non-collapsed spread)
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

    return bp.check_prior_predictive_bounds(
        arr,
        lower_plausible=0.0,
        upper_plausible=25000.0,
        positive_only=True,
        min_draws=100,
        max_extreme_frac=0.35,
    )


def _parse_common_artifacts(
    artifacts: dict[str, bytes],
    statuses: dict[str, str],
    expected_qids: list[str],
    *,
    regime: str,
) -> dict[str, Any]:
    all_present = all(statuses.get(spec.name) == "present" for spec in ARTIFACT_SPECS)
    npz_data, npz_ok = bp.load_npz_safe(artifacts.get("predictions.npz"))
    results, results_ok = bp.parse_json_bytes(artifacts.get("results.json"))
    hygiene_checks, script_text, script_tree = bp.check_script_hygiene(
        artifacts.get("model_pipeline.py"),
        required_libraries=(),
    )

    n_q = len(expected_qids)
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
        datatree_meta.get("prior_predictive_arrays", {}),
        regime=regime,
    )
    if datatree_meta.get("prior_predictive_arrays"):
        best_practices_comp["checks"]["prior_predictive_plausible"] = bool(
            prior_scale_comp["pass"]
        )
        best_practices_comp["pass"] = all(best_practices_comp["checks"].values())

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
        mcmc_comp = {"pass": False, "checks": {"valid_shape": False}, "metrics": {}}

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

    return {
        "artifacts_comp": {
            "pass": all(artifacts_checks.values()),
            "checks": artifacts_checks,
        },
        "best_practices_comp": best_practices_comp,
        "prior_scale_comp": prior_scale_comp,
        "mcmc_comp": mcmc_comp,
        "pred_valid": pred_valid,
        "flat_y": flat_y,
        "results": results,
        "results_ok": results_ok,
        "workflow": workflow,
    }


def _evaluate_choice_launch(
    artifacts: dict[str, bytes],
    statuses: dict[str, str],
    hidden: dict,
) -> dict:
    queries = hidden["queries"]
    expected_qids = [q["query_id"] for q in queries]
    y_cf_true = np.array([q["y_cf_true"] for q in queries], dtype=np.float64)
    mu_cf_true = np.array([q["mu_cf_true"] for q in queries], dtype=np.float64)

    common = _parse_common_artifacts(
        artifacts, statuses, expected_qids, regime="choice_launch_mvits"
    )
    pred_valid = common["pred_valid"]
    flat_y = common["flat_y"]
    results = common["results"]
    results_ok = common["results_ok"]
    workflow = common["workflow"]

    # Counterfactual prediction quality
    oracle_crps = float(hidden["oracle"]["overall_crps"])
    naive_crps = float(hidden["naive_baseline"]["overall_crps"])
    cf_checks = {
        "predictions_valid": pred_valid,
        "beats_naive_crps": False,
        "crps_ratio_ok": False,
        "coverage80_ok": False,
        "mu_cf_mae_ok": False,
    }
    cf_metrics: dict[str, float] = {
        "oracle_crps": oracle_crps,
        "naive_crps": naive_crps,
    }
    if pred_valid and flat_y is not None:
        obs_crps = float(np.mean(bp.empirical_crps(flat_y, y_cf_true)))
        crps_ratio = obs_crps / max(oracle_crps, 1e-6)
        q10 = np.quantile(flat_y, 0.10, axis=0)
        q90 = np.quantile(flat_y, 0.90, axis=0)
        cov80 = float(np.mean((y_cf_true >= q10) & (y_cf_true <= q90)))
        mu_mae = float(np.mean(np.abs(np.mean(flat_y, axis=0) - mu_cf_true)))

        cf_checks["beats_naive_crps"] = obs_crps < 0.85 * naive_crps
        cf_checks["crps_ratio_ok"] = crps_ratio <= 1.50
        cf_checks["coverage80_ok"] = 0.60 <= cov80 <= 0.98
        cf_checks["mu_cf_mae_ok"] = mu_mae <= 3.0
        cf_metrics.update(
            {
                "cf_crps": obs_crps,
                "cf_crps_ratio": crps_ratio,
                "cf_coverage80": cov80,
                "cf_mu_mae": mu_mae,
            }
        )
    cf_comp = {"pass": all(cf_checks.values()), "checks": cf_checks}

    # Incrementality, cannibalization, and launch decision
    true_gross = float(hidden["gross_new_product_sales"])
    true_cann = hidden["true_cannibalized_by_sku"]
    true_net = float(hidden["true_net_incremental_sales"])
    true_decision = str(hidden["true_decision"])

    inc_checks = {
        "gross_sales_accurate": False,
        "cannibalized_schema_valid": False,
        "sku_a_cannibalization_accurate": False,
        "sku_b_c_cannibalization_accurate": False,
        "net_incremental_schema_valid": False,
        "net_incremental_accurate": False,
        "net_incremental_ci90_covers_true": False,
        "recommendation_correct": False,
    }
    inc_metrics: dict[str, float] = {
        "true_gross_new_sales": true_gross,
        "true_net_incremental_sales": true_net,
    }

    if results_ok and results is not None:
        rep_gross = results.get("cumulative_gross_new_sales")
        if (
            isinstance(rep_gross, (int, float))
            and not isinstance(rep_gross, bool)
            and math.isfinite(float(rep_gross))
        ):
            inc_metrics["reported_gross_new_sales"] = float(rep_gross)
            inc_checks["gross_sales_accurate"] = (
                abs(float(rep_gross) - true_gross) <= 0.02 * true_gross
            )

        cann_map = results.get("cannibalized_by_sku")
        if isinstance(cann_map, dict):
            parsed = {
                sku: _extract_interval_stat(cann_map.get(sku)) for sku in EXISTING_SKUS
            }
            if all(v is not None for v in parsed.values()):
                intervals_ok = all(
                    v[1] <= v[0] <= v[2] for v in parsed.values() if v is not None
                )
                inc_checks["cannibalized_schema_valid"] = intervals_ok
                err_a = abs(parsed["sku_a"][0] - float(true_cann["sku_a"]))
                err_b = abs(parsed["sku_b"][0] - float(true_cann["sku_b"]))
                err_c = abs(parsed["sku_c"][0] - float(true_cann["sku_c"]))
                inc_metrics["cann_sku_a_abs_err"] = err_a
                inc_metrics["cann_sku_b_abs_err"] = err_b
                inc_metrics["cann_sku_c_abs_err"] = err_c
                inc_checks["sku_a_cannibalization_accurate"] = err_a <= max(
                    65.0, 0.14 * true_cann["sku_a"]
                )
                inc_checks["sku_b_c_cannibalization_accurate"] = (
                    err_b <= 55.0 and err_c <= 45.0
                )

        net_stat = _extract_interval_stat(
            results.get("cumulative_net_incremental_sales")
        )
        if net_stat is not None:
            net_mean, net_lo, net_hi = net_stat
            inc_metrics["reported_net_incremental_sales"] = net_mean
            inc_metrics["net_incremental_abs_err"] = abs(net_mean - true_net)
            inc_checks["net_incremental_schema_valid"] = (
                net_lo <= net_mean <= net_hi and (net_hi - net_lo) > 1.0
            )
            inc_checks["net_incremental_accurate"] = (
                abs(net_mean - true_net) <= max(70.0, 0.28 * true_net)
                and net_mean < 0.70 * true_gross
            )
            width = max(net_hi - net_lo, 20.0)
            inc_checks["net_incremental_ci90_covers_true"] = (
                (net_lo - 0.35 * width) <= true_net <= (net_hi + 0.35 * width)
            )

        dec = results.get("recommendation")
        inc_checks["recommendation_correct"] = (
            isinstance(dec, str) and dec.strip().lower() == true_decision
        )

    inc_comp = {"pass": all(inc_checks.values()), "checks": inc_checks}

    components = {
        "artifacts_and_datatree": common["artifacts_comp"],
        "best_practices": common["best_practices_comp"],
        "mcmc_faithfulness": common["mcmc_comp"],
        "counterfactual_predictions": cf_comp,
        "incrementality_and_decision": inc_comp,
    }
    overall_pass = all(c["pass"] for c in components.values())
    failed = [name for name, c in components.items() if not c["pass"]]
    reason = "pass" if overall_pass else f"failed:{','.join(failed)}"

    metrics: dict[str, float] = {
        **common["best_practices_comp"].get("metrics", {}),
        **common["prior_scale_comp"].get("metrics", {}),
        **common["mcmc_comp"].get("metrics", {}),
        **cf_metrics,
        **inc_metrics,
        "tier_b_score": float(workflow["tier_b_score"]),
    }
    return {
        "pass": overall_pass,
        "reason": reason,
        "components": components,
        "metrics": metrics,
        "workflow": workflow,
    }


def _tie_averaged_top_k_mean(
    scores: dict[str, float], realized: dict[str, float], k: int = 10
) -> float:
    """Compute expected realized mean of top-k items, averaging uniformly across ties."""
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    cutoff = ordered[k - 1][1]
    strictly_above = [realized[cid] for cid, sc in ordered if sc > cutoff + 1e-12]
    tied = [realized[cid] for cid, sc in ordered if abs(sc - cutoff) <= 1e-12]
    rem = k - len(strictly_above)
    total = sum(strictly_above) + rem * float(np.mean(tied))
    return float(total / k)


def _evaluate_clv_rfm(
    artifacts: dict[str, bytes],
    statuses: dict[str, str],
    hidden: dict,
) -> dict:
    queries = hidden["queries"]
    expected_qids = [q["query_id"] for q in queries]
    expected_cids = [q["customer_id"] for q in queries]
    y_rev_true = np.array([q["holdout_revenue"] for q in queries], dtype=np.float64)
    y_cnt_true = np.array([q["holdout_purchases"] for q in queries], dtype=np.float64)
    cid_to_rev = {q["customer_id"]: float(q["holdout_revenue"]) for q in queries}

    common = _parse_common_artifacts(
        artifacts, statuses, expected_qids, regime="clv_rfm_holdout"
    )
    pred_valid = common["pred_valid"]
    flat_y = common["flat_y"]
    results = common["results"]
    results_ok = common["results_ok"]
    workflow = common["workflow"]

    # Parse customer_predictions once for purchase MAE and top-decile ranking
    cust_preds_ok = False
    pred_purchases: np.ndarray | None = None
    pred_revenues: dict[str, float] = {}
    if results_ok and results is not None:
        raw_cp = results.get("customer_predictions")
        if isinstance(raw_cp, dict) and set(expected_cids).issubset(raw_cp.keys()):
            p_list: list[float] = []
            r_map: dict[str, float] = {}
            all_ok = True
            for cid in expected_cids:
                entry = raw_cp.get(cid)
                if not isinstance(entry, dict):
                    all_ok = False
                    break
                ep = entry.get("expected_purchases")
                er = entry.get("expected_revenue")
                if not (
                    isinstance(ep, (int, float))
                    and not isinstance(ep, bool)
                    and math.isfinite(float(ep))
                    and float(ep) >= -1e-6
                    and isinstance(er, (int, float))
                    and not isinstance(er, bool)
                    and math.isfinite(float(er))
                    and float(er) >= -1e-6
                ):
                    all_ok = False
                    break
                p_list.append(max(0.0, float(ep)))
                r_map[cid] = max(0.0, float(er))
            if all_ok:
                cust_preds_ok = True
                pred_purchases = np.array(p_list, dtype=np.float64)
                pred_revenues = r_map

    # Customer-level holdout forecasting accuracy
    oracle_crps = float(hidden["oracle"]["overall_crps"])
    naive_crps = float(hidden["naive_baseline"]["overall_crps"])
    naive_purchase_mae = float(hidden["naive_baseline"]["purchase_mae"])

    acc_checks = {
        "predictions_valid": pred_valid,
        "non_negative_predictions": False,
        "beats_naive_crps": False,
        "crps_ratio_ok": False,
        "purchase_mae_beats_naive": False,
    }
    acc_metrics: dict[str, float] = {
        "oracle_crps": oracle_crps,
        "naive_crps": naive_crps,
        "naive_purchase_mae": naive_purchase_mae,
    }
    if pred_valid and flat_y is not None:
        non_neg = float(np.min(flat_y)) >= -1e-6
        acc_checks["non_negative_predictions"] = non_neg
        flat_y_pos = np.maximum(0.0, flat_y)

        obs_crps = float(np.mean(bp.empirical_crps(flat_y_pos, y_rev_true)))
        crps_ratio = obs_crps / max(oracle_crps, 1e-6)
        acc_checks["beats_naive_crps"] = obs_crps < 0.85 * naive_crps
        acc_checks["crps_ratio_ok"] = crps_ratio <= 1.55
        acc_metrics.update(
            {
                "holdout_rev_crps": obs_crps,
                "holdout_rev_crps_ratio": crps_ratio,
            }
        )

    if cust_preds_ok and pred_purchases is not None:
        purchase_mae = float(np.mean(np.abs(pred_purchases - y_cnt_true)))
        acc_checks["purchase_mae_beats_naive"] = (
            purchase_mae < 0.85 * naive_purchase_mae
        )
        acc_metrics["holdout_purchase_mae"] = purchase_mae

    acc_comp = {"pass": all(acc_checks.values()), "checks": acc_checks}

    # Aggregate revenue calibration and top-decile ranking lift
    realized_total = float(hidden["realized_total_holdout_revenue"])
    true_exp_total = float(hidden["true_expected_total_holdout_revenue"])
    overall_mean_rev = float(hidden["overall_mean_rev"])
    oracle_top10_mean = float(hidden["oracle_top10_mean_rev"])

    dec_checks = {
        "aggregate_revenue_schema_valid": False,
        "aggregate_revenue_calibrated": False,
        "customer_predictions_schema_valid": cust_preds_ok,
        "top_decile_lift_ok": False,
    }
    dec_metrics: dict[str, float] = {
        "realized_total_holdout_revenue": realized_total,
        "true_expected_total_holdout_revenue": true_exp_total,
    }

    if results_ok and results is not None:
        agg_stat = _extract_interval_stat(results.get("expected_total_holdout_revenue"))
        if agg_stat is not None:
            agg_mean, agg_lo, agg_hi = agg_stat
            dec_metrics["reported_total_holdout_revenue"] = agg_mean
            rel_err_real = abs(agg_mean - realized_total) / max(realized_total, 1.0)
            rel_err_exp = abs(agg_mean - true_exp_total) / max(true_exp_total, 1.0)
            dec_metrics["agg_rev_rel_err_realized"] = rel_err_real
            dec_metrics["agg_rev_rel_err_expected"] = rel_err_exp
            dec_checks["aggregate_revenue_schema_valid"] = (
                agg_lo <= agg_mean <= agg_hi
                and (agg_hi - agg_lo) > 10.0
                and agg_lo >= 0.0
            )
            ci_band_ok = agg_lo <= 1.25 * max(
                realized_total, true_exp_total
            ) and agg_hi >= 0.75 * min(realized_total, true_exp_total)
            dec_checks["aggregate_revenue_calibrated"] = (
                rel_err_real <= 0.25 and rel_err_exp <= 0.22 and ci_band_ok
            )

    if cust_preds_ok and pred_revenues:
        top10_mean_rev = _tie_averaged_top_k_mean(pred_revenues, cid_to_rev, k=10)
        lift = top10_mean_rev / max(overall_mean_rev, 1e-6)
        oracle_capture = top10_mean_rev / max(oracle_top10_mean, 1e-6)
        dec_metrics["top_decile_realized_lift"] = lift
        dec_metrics["top_decile_oracle_capture"] = oracle_capture
        dec_checks["top_decile_lift_ok"] = lift >= 1.60 and oracle_capture >= 0.50

    dec_comp = {"pass": all(dec_checks.values()), "checks": dec_checks}

    components = {
        "artifacts_and_datatree": common["artifacts_comp"],
        "best_practices": common["best_practices_comp"],
        "mcmc_faithfulness": common["mcmc_comp"],
        "clv_holdout_accuracy": acc_comp,
        "clv_decision_and_ranking": dec_comp,
    }
    overall_pass = all(c["pass"] for c in components.values())
    failed = [name for name, c in components.items() if not c["pass"]]
    reason = "pass" if overall_pass else f"failed:{','.join(failed)}"

    metrics: dict[str, float] = {
        **common["best_practices_comp"].get("metrics", {}),
        **common["prior_scale_comp"].get("metrics", {}),
        **common["mcmc_comp"].get("metrics", {}),
        **acc_metrics,
        **dec_metrics,
        "tier_b_score": float(workflow["tier_b_score"]),
    }
    return {
        "pass": overall_pass,
        "reason": reason,
        "components": components,
        "metrics": metrics,
        "workflow": workflow,
    }


def evaluate(
    artifacts: dict[str, bytes],
    statuses: dict[str, str],
    hidden: dict,
    seed: int,
) -> dict:
    regime = str(hidden["regime"])
    if regime == "choice_launch_mvits":
        return _evaluate_choice_launch(artifacts, statuses, hidden)
    return _evaluate_clv_rfm(artifacts, statuses, hidden)
