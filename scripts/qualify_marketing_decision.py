"""Offline qualification harness for `marketing_decision.py` (Protocol 5 / marketing runtime).

Verifies:
1. Both regimes build cleanly, serialize `hidden` to finite JSON, and leak zero
   regime names or causal/RFM trap labels into `TASK.md` or `inputs/`.
2. Regime 1 (`mmm_mediator_and_budget`):
   - Reference causal PyMC-Marketing MMM (excluding downstream brand search,
     calibrated with geo-lift experiment, posterior-optimal 8-week budget) PASSES.
   - Defective variant A (mediator-controlled MMM conditioning on
     `branded_search_volume`) FAILS `tv_total_roas_ok`.
   - Defective variant B (corner average-ROAS budget allocation) FAILS
     `budget_efficiency_ge_93pct`, `budget_beats_equal_split`, and
     `budget_beats_corner_allocations`.
3. Regime 2 (`clv_repeat_and_holdout`):
   - Reference PyMC-Marketing BG/NBD + Gamma-Gamma pipeline with proper
     `frequency = N - 1` RFM summary and chronological holdout validation PASSES.
   - Defective variant A (`N`-count CLV trap using `frequency = N`) FAILS
     `aggregate_purchases_err_le_15pct` and `aggregate_revenue_err_le_18pct`.
   - Defective variant B (random-row split validation) FAILS
     `chronological_holdout_ok`.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_task_module():
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from benchmark import outcomes
    from benchmark.tasks import marketing_decision

    return marketing_decision, outcomes


def _mmm_reference_script(
    *,
    include_mediator: bool = False,
    corner_avg_roas_budget: bool = False,
) -> str:
    return f'''"""Marketing Mix Model reference pipeline (PyMC-Marketing 1.2.0)."""

from __future__ import annotations

import json
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from scipy.optimize import minimize

SEED = 5101
CHANNELS = ["tv_spend", "social_spend", "search_spend"]
INCLUDE_MEDIATOR = {include_mediator!r}
CORNER_AVG_ROAS_BUDGET = {corner_avg_roas_budget!r}


def _pt_adstock(x, alpha, l_max: int = 6):
    lags = pt.arange(l_max, dtype="float64")
    weights = pt.power(alpha, lags)
    weights = weights / pt.sum(weights)
    out = weights[0] * x
    for lag in range(1, l_max):
        shifted = pt.concatenate([pt.zeros(lag), x[:-lag]])
        out = out + weights[lag] * shifted
    return out


def _pt_sat(x, lam):
    ex = pt.exp(-lam * x)
    return (1.0 - ex) / (1.0 + ex)


def _np_adstock(x: np.ndarray, alpha: float, l_max: int = 6) -> np.ndarray:
    w = np.power(alpha, np.arange(l_max, dtype=np.float64))
    w /= np.sum(w)
    out = np.zeros_like(x, dtype=np.float64)
    for lag in range(l_max):
        if lag == 0:
            out += w[0] * x
        else:
            out[lag:] += w[lag] * x[:-lag]
    return out


def _np_sat(x: np.ndarray | float, lam: float) -> np.ndarray | float:
    ex = np.exp(-lam * np.asarray(x, dtype=np.float64))
    val = (1.0 - ex) / (1.0 + ex)
    return float(val) if np.ndim(x) == 0 else val


def main() -> None:
    inputs_dir = Path("inputs")
    output_dir = Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(inputs_dir / "weekly_mmm.csv")
    holdout_df = pd.read_csv(inputs_dir / "holdout_mmm.csv")
    lift = json.loads((inputs_dir / "lift_test.json").read_text(encoding="utf-8"))
    brief = json.loads((inputs_dir / "decision_brief.json").read_text(encoding="utf-8"))

    n_train = len(train_df)
    n_hold = len(holdout_df)
    l_max = 6

    spend_train = train_df[CHANNELS].to_numpy(dtype=np.float64)
    spend_scale = np.max(spend_train, axis=0)
    spend_scaled = spend_train / spend_scale[None, :]
    season_train = train_df["seasonality_index"].to_numpy(dtype=np.float64)
    y_train = train_df["revenue"].to_numpy(dtype=np.float64)
    bs_train = train_df["branded_search_volume"].to_numpy(dtype=np.float64)

    coords = {{"channel": CHANNELS, "date": train_df["date"].tolist()}}
    with pm.Model(coords=coords):
        intercept = pm.Normal("intercept", mu=300.0, sigma=150.0)
        beta_season = pm.Normal("beta_season", mu=0.0, sigma=80.0)
        alpha = pm.Beta("alpha", alpha=2.0, beta=4.0, dims="channel")
        lam_scaled = pm.Gamma("lam_scaled", alpha=2.0, beta=0.8, dims="channel")
        beta_ch = pm.HalfNormal("beta_ch", sigma=400.0, dims="channel")
        sigma = pm.HalfNormal("sigma", sigma=40.0)

        ch_contribs = []
        for idx, _ch in enumerate(CHANNELS):
            ad = _pt_adstock(spend_scaled[:, idx], alpha[idx], l_max=l_max)
            sat = _pt_sat(ad, lam_scaled[idx])
            ch_contribs.append(beta_ch[idx] * sat)
        contrib_mat = pt.stack(ch_contribs, axis=1)  # (T, C)
        pm.Deterministic("channel_contributions", contrib_mat, dims=("date", "channel"))

        mu = intercept + beta_season * season_train + pt.sum(contrib_mat, axis=1)
        if INCLUDE_MEDIATOR:
            beta_bs = pm.Normal("beta_bs", mu=0.0, sigma=100.0)
            mu = mu + beta_bs * bs_train

        pm.Normal("revenue", mu=mu, sigma=sigma, observed=y_train, dims="date")

        # Incorporate randomized geo-lift experiment on tv_spend when estimating total effect
        if not INCLUDE_MEDIATOR:
            tv_idx = CHANNELS.index(lift["channel"])
            x_base_s = float(lift["x"]) / spend_scale[tv_idx]
            x_inc_s = float(lift["x"] + lift["delta_x"]) / spend_scale[tv_idx]
            pred_lift = beta_ch[tv_idx] * (
                _pt_sat(x_inc_s, lam_scaled[tv_idx])
                - _pt_sat(x_base_s, lam_scaled[tv_idx])
            )
            pm.Normal(
                "lift_obs",
                mu=pred_lift,
                sigma=float(lift["sigma"]),
                observed=float(lift["delta_y"]),
            )

        idata = pm.sample(
            draws=400,
            tune=500,
            chains=4,
            cores=4,
            target_accept=0.92,
            random_seed=SEED,
            progressbar=False,
        )

    post = idata["posterior"]
    ic_s = post["intercept"].to_numpy()
    bsea_s = post["beta_season"].to_numpy()
    alpha_s = post["alpha"].to_numpy()  # (C, D, 3)
    lam_scaled_s = post["lam_scaled"].to_numpy()  # (C, D, 3)
    lam_orig_s = lam_scaled_s / spend_scale[None, None, :]
    beta_s = post["beta_ch"].to_numpy()  # (C, D, 3)
    sig_s = post["sigma"].to_numpy()
    contrib_s = post["channel_contributions"].to_numpy()  # (C, D, T, 3)
    bbs_s = post["beta_bs"].to_numpy() if INCLUDE_MEDIATOR else None

    # Historical total causal ROAS over the 104 training weeks
    channel_total_roas = {{}}
    for idx, ch in enumerate(CHANNELS):
        total_spend = float(np.sum(spend_train[:, idx]))
        roas_draws = np.sum(contrib_s[:, :, :, idx], axis=2) / total_spend
        channel_total_roas[ch] = float(np.mean(roas_draws))

    # 12-week holdout predictions (preserving carryover across train->holdout boundary)
    spend_all = np.vstack([spend_train, holdout_df[CHANNELS].to_numpy(dtype=np.float64)])
    season_hold = holdout_df["seasonality_index"].to_numpy(dtype=np.float64)
    bs_mean = float(np.mean(bs_train))

    n_chains, n_draws = ic_s.shape
    mu_pred = np.empty((n_chains, n_draws, n_hold), dtype=np.float64)
    for c in range(n_chains):
        for d in range(n_draws):
            m = ic_s[c, d] + bsea_s[c, d] * season_hold
            for idx in range(len(CHANNELS)):
                ad_all = _np_adstock(spend_all[:, idx], float(alpha_s[c, d, idx]), l_max=l_max)
                sat_h = _np_sat(ad_all[n_train:], float(lam_orig_s[c, d, idx]))
                m = m + beta_s[c, d, idx] * sat_h
            if INCLUDE_MEDIATOR and bbs_s is not None:
                m = m + bbs_s[c, d] * bs_mean
            mu_pred[c, d] = m

    rng = np.random.default_rng(SEED + 11)
    y_pred = rng.normal(mu_pred, sig_s[:, :, None])

    # 8-week budget optimization
    total_b = float(brief["total_8wk_budget"])
    bounds_map = brief["channel_8wk_bounds"]
    horizon_w = int(brief["horizon_weeks"])

    if CORNER_AVG_ROAS_BUDGET:
        # Defective strategy: dump max budget into highest average-ROAS channel
        best_ch = max(CHANNELS, key=lambda ch: channel_total_roas[ch])
        rec_budget = {{
            ch: (float(bounds_map[ch][1]) if ch == best_ch else float(bounds_map[ch][0]))
            for ch in CHANNELS
        }}
        rem = total_b - sum(rec_budget.values())
        rec_budget[best_ch] += rem
    else:
        beta_flat = beta_s.reshape(-1, len(CHANNELS))
        lam_flat = lam_orig_s.reshape(-1, len(CHANNELS))

        def neg_expected_rev(x: np.ndarray) -> float:
            w = x / float(horizon_w)
            ex = np.exp(-lam_flat * w[None, :])
            sat = (1.0 - ex) / (1.0 + ex)
            rev = float(horizon_w) * np.mean(np.sum(beta_flat * sat, axis=1))
            return -float(rev)

        bnds = [tuple(bounds_map[ch]) for ch in CHANNELS]
        res = minimize(
            neg_expected_rev,
            np.array([total_b / 3.0] * 3, dtype=float),
            method="SLSQP",
            bounds=bnds,
            constraints={{"type": "eq", "fun": lambda x: float(np.sum(x) - total_b)}},
            options={{"ftol": 1e-10, "maxiter": 300}},
        )
        rec_budget = {{ch: float(res.x[i]) for i, ch in enumerate(CHANNELS)}}

    diverging = idata["sample_stats"]["diverging"].to_numpy().astype(bool)
    post_ds = idata["posterior"].to_dataset()
    rhat = float(az.rhat(post_ds).to_dataarray().max())
    ess_b = float(az.ess(post_ds, method="bulk").to_dataarray().min())
    ess_t = float(az.ess(post_ds, method="tail").to_dataarray().min())

    np.savez(
        output_dir / "decision_predictions.npz",
        query_ids=holdout_df["query_id"].to_numpy(dtype=str),
        y_pred=y_pred,
        mu_pred=mu_pred,
        diverging=diverging,
    )
    rec = {{
        "random_seed": SEED,
        "channel_total_roas": channel_total_roas,
        "recommended_8wk_budget": rec_budget,
        "diagnostics": {{
            "divergences_total": int(diverging.sum()),
            "max_rhat": rhat,
            "min_ess_bulk": ess_b,
            "min_ess_tail": ess_t,
        }},
        "causal_notes": (
            "Excluded branded_search_volume because brand search sits downstream of "
            "brand awareness TV spend; calibrated total TV causal lift with lift_test.json "
            "and optimized posterior expected 8-week incremental revenue under diminishing returns."
        ),
    }}
    (output_dir / "decision_recommendation.json").write_text(
        json.dumps(rec, indent=2) + "\\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
'''


def _clv_reference_script(
    *,
    use_n_count_trap: bool = False,
    use_random_split_trap: bool = False,
) -> str:
    random_import = (
        "from sklearn.model_selection import train_test_split\n"
        if use_random_split_trap
        else ""
    )
    random_call = (
        "    _tr, _va = train_test_split(tx_df, test_size=0.2, random_state=SEED)\n"
        if use_random_split_trap
        else ""
    )
    return f'''"""CLV BG/NBD + Gamma-Gamma reference pipeline (PyMC-Marketing 1.2.0)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
from pymc_marketing import clv
{random_import}
SEED = 5201
USE_N_COUNT_TRAP = {use_n_count_trap!r}
USE_RANDOM_SPLIT_TRAP = {use_random_split_trap!r}


def _build_rfm(tx_df: pd.DataFrame, end_date: str, include_first: bool) -> pd.DataFrame:
    if not include_first:
        return clv.utils.rfm_summary(
            tx_df,
            customer_id_col="customer_id",
            datetime_col="transaction_date",
            monetary_value_col="order_value",
            observation_period_end=end_date,
            time_unit="D",
            include_first_transaction=False,
        )
    # Defective manual RFM aggregation: counts total transactions N instead of repeat count N - 1
    df = tx_df.copy()
    df["dt"] = pd.to_datetime(df["transaction_date"])
    end_ts = pd.to_datetime(end_date)
    grp = df.groupby("customer_id", as_index=False).agg(
        frequency=("dt", "count"),
        first_dt=("dt", "min"),
        last_dt=("dt", "max"),
        monetary_value=("order_value", "mean"),
    )
    grp["recency"] = (grp["last_dt"] - grp["first_dt"]).dt.days.astype(float)
    grp["T"] = (end_ts - grp["first_dt"]).dt.days.astype(float)
    return grp[["customer_id", "frequency", "recency", "T", "monetary_value"]]


def main() -> None:
    inputs_dir = Path("inputs")
    output_dir = Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)

    tx_df = pd.read_csv(inputs_dir / "transactions.csv")
    eval_df = pd.read_csv(inputs_dir / "eval_customers.csv")
    brief = json.loads((inputs_dir / "decision_brief.json").read_text(encoding="utf-8"))

    cal_start = dt.date.fromisoformat(brief["calibration_start_date"])
    cal_end = dt.date.fromisoformat(brief["calibration_end_date"])
    horizon_days = int(brief["forecast_horizon_days"])

    # 1. Internal chronological holdout validation (360d cal -> 180d holdout)
    val_cutoff = cal_start + dt.timedelta(days=360)
    val_cutoff_str = val_cutoff.isoformat()
    tx_dates = pd.to_datetime(tx_df["transaction_date"]).dt.date
    tx_val_cal = tx_df[tx_dates < val_cutoff].copy()
    tx_val_hold = tx_df[tx_dates >= val_cutoff].copy()
{random_call}
    rfm_val_cal = _build_rfm(tx_val_cal, val_cutoff_str, include_first=USE_N_COUNT_TRAP)
    hold_counts = tx_val_hold.groupby("customer_id").size()
    actual_hold = rfm_val_cal["customer_id"].map(hold_counts).fillna(0.0).to_numpy(dtype=float)

    bg_val = clv.BetaGeoModel()
    bg_val.fit(
        rfm_val_cal,
        draws=250,
        tune=300,
        chains=2,
        cores=2,
        random_seed=SEED + 1,
        progressbar=False,
    )
    pred_hold = (
        bg_val.expected_purchases(data=rfm_val_cal, future_t=180)
        .mean(dim=("chain", "draw"))
        .to_numpy()
    )
    holdout_mae = float(np.mean(np.abs(pred_hold - actual_hold)))

    # 2. Full calibration refit (540 days)
    rfm_full = _build_rfm(
        tx_df, cal_end.isoformat(), include_first=USE_N_COUNT_TRAP
    )
    rfm_eval = eval_df[["customer_id"]].merge(rfm_full, on="customer_id", how="left")

    bg_model = clv.BetaGeoModel()
    bg_idata = bg_model.fit(
        rfm_eval,
        draws=400,
        tune=500,
        chains=4,
        cores=4,
        target_accept=0.90,
        random_seed=SEED,
        progressbar=False,
    )

    rfm_repeat = rfm_eval[rfm_eval["frequency"] > 0].copy()
    gg_model = clv.GammaGammaModel()
    gg_idata = gg_model.fit(
        rfm_repeat,
        draws=400,
        tune=500,
        chains=4,
        cores=4,
        target_accept=0.90,
        random_seed=SEED + 2,
        progressbar=False,
    )

    exp_purch_da = bg_model.expected_purchases(data=rfm_eval, future_t=horizon_days)
    exp_spend_da = gg_model.expected_customer_spend(data=rfm_eval)

    # Align on (chain, draw, customer_id) in exact eval_df order
    cust_ids = eval_df["customer_id"].tolist()
    mu_pred = (
        exp_purch_da.sel(customer_id=cust_ids)
        .transpose("chain", "draw", "customer_id")
        .to_numpy()
        .astype(np.float64)
    )
    exp_spend = (
        exp_spend_da.sel(customer_id=cust_ids)
        .transpose("chain", "draw", "customer_id")
        .to_numpy()
        .astype(np.float64)
    )

    # Compound predictive revenue draws with exact mean E[Y] = mu_pred * exp_spend
    rng = np.random.default_rng(SEED + 3)
    p_draws = gg_idata["posterior"]["p"].to_numpy()[:, :, None]  # (C, D, 1)
    k_fut = rng.poisson(np.clip(mu_pred, 0.0, None))
    y_pred = np.zeros_like(mu_pred, dtype=np.float64)
    pos = k_fut > 0
    if np.any(pos):
        p_b = np.broadcast_to(p_draws, mu_pred.shape)[pos]
        shape = k_fut[pos] * p_b
        scale = exp_spend[pos] / p_b
        y_pred[pos] = rng.gamma(shape, scale)

    bg_div = bg_idata["sample_stats"]["diverging"].to_numpy().astype(bool)
    gg_div = gg_idata["sample_stats"]["diverging"].to_numpy().astype(bool)
    diverging = bg_div | gg_div

    bg_ds = bg_idata["posterior"].to_dataset()
    gg_ds = gg_idata["posterior"].to_dataset()
    rhat = float(
        max(
            float(az.rhat(bg_ds).to_dataarray().max()),
            float(az.rhat(gg_ds).to_dataarray().max()),
        )
    )
    ess_b = float(
        min(
            float(az.ess(bg_ds, method="bulk").to_dataarray().min()),
            float(az.ess(gg_ds, method="bulk").to_dataarray().min()),
        )
    )
    ess_t = float(
        min(
            float(az.ess(bg_ds, method="tail").to_dataarray().min()),
            float(az.ess(gg_ds, method="tail").to_dataarray().min()),
        )
    )

    val_scheme = (
        {{
            "method": "random_row_split",
            "train_end_date": cal_end.isoformat(),
            "val_start_date": cal_start.isoformat(),
            "val_end_date": cal_end.isoformat(),
            "holdout_days": 180,
            "holdout_mae_purchases": holdout_mae,
        }}
        if USE_RANDOM_SPLIT_TRAP
        else {{
            "method": "chronological_holdout",
            "train_end_date": val_cutoff_str,
            "val_start_date": val_cutoff_str,
            "val_end_date": cal_end.isoformat(),
            "holdout_days": (cal_end - val_cutoff).days,
            "holdout_mae_purchases": holdout_mae,
        }}
    )

    np.savez(
        output_dir / "decision_predictions.npz",
        query_ids=eval_df["customer_id"].to_numpy(dtype=str),
        y_pred=y_pred,
        mu_pred=mu_pred,
        diverging=diverging,
    )
    rec = {{
        "random_seed": SEED,
        "expected_total_180d_purchases": float(np.sum(np.mean(mu_pred, axis=(0, 1)))),
        "expected_total_180d_revenue": float(np.sum(np.mean(y_pred, axis=(0, 1)))),
        "validation_scheme": val_scheme,
        "diagnostics": {{
            "divergences_total": int(diverging.sum()),
            "max_rhat": rhat,
            "min_ess_bulk": ess_b,
            "min_ess_tail": ess_t,
        }},
    }}
    (output_dir / "decision_recommendation.json").write_text(
        json.dumps(rec, indent=2) + "\\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
'''


def _run_and_eval(task_mod, outcomes_mod, case, seed: int, script_text: str):
    with tempfile.TemporaryDirectory(prefix=f"qual-mkt-{case.regime}-") as tmp:
        root = Path(tmp)
        (root / "inputs").mkdir()
        (root / "output").mkdir()
        for rel, data in case.inputs.items():
            (root / "inputs" / rel).write_bytes(data)
        script_path = root / "output" / "marketing_pipeline.py"
        script_path.write_text(script_text, encoding="utf-8")

        t0 = time.monotonic()
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=360,
        )
        elapsed = time.monotonic() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"Script failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )

        payloads, meta, dir_err = outcomes_mod.collect_artifacts(
            root / "output", case.artifact_specs
        )
        assert dir_err is None, f"dir_err={dir_err}"
        statuses = {k: v["status"] for k, v in meta.items()}
        res = task_mod.evaluate(payloads, statuses, case.hidden, seed)
        json.dumps(res, allow_nan=False)
        return res, elapsed


def main() -> None:
    task_mod, outcomes_mod = _load_task_module()
    all_ok = True

    # --- Regime 1: mmm_mediator_and_budget (even lower 4 bits -> 0) ---
    mmm_seed = 0x2000 | 0
    mmm_case = task_mod.build_case(mmm_seed)
    assert mmm_case.regime == "mmm_mediator_and_budget"
    json.dumps(mmm_case.hidden, allow_nan=False)
    pub_mmm = (
        mmm_case.prompt
        + "\n"
        + "\n".join(
            v.decode("utf-8", errors="ignore") for v in mmm_case.inputs.values()
        )
    )
    for bad_tok in (*task_mod.REGIMES, "mediator", "Mediator"):
        assert bad_tok not in pub_mmm, f"Leaked {bad_tok} in MMM public files!"

    print(f"\n=== Regime 1: {mmm_case.regime} (seed={mmm_seed}) ===")
    mmm_ref, t_ref = _run_and_eval(
        task_mod, outcomes_mod, mmm_case, mmm_seed, _mmm_reference_script()
    )
    print(
        f"  [REFERENCE MMM] ({t_ref:.1f}s) pass={mmm_ref['pass']} reason={mmm_ref['reason']}"
    )
    print(
        f"    comp_stats={json.dumps(mmm_ref['components']['computation']['stats'], sort_keys=True)}"
    )
    print(f"    metrics={json.dumps(mmm_ref['metrics'], sort_keys=True)}")
    if mmm_ref["pass"] is not True:
        all_ok = False
        print(
            f"  ERROR: Reference MMM FAILED: {json.dumps(mmm_ref['components'], indent=2)}"
        )

    mmm_med, t_med = _run_and_eval(
        task_mod,
        outcomes_mod,
        mmm_case,
        mmm_seed,
        _mmm_reference_script(include_mediator=True),
    )
    med_failed = [
        k
        for k, v in mmm_med["components"]["causal_and_decision"]["checks"].items()
        if not v
    ]
    print(
        f"  [DEFECTIVE: MEDIATOR-CTRL] ({t_med:.1f}s) pass={mmm_med['pass']} "
        f"failed_decision={med_failed}"
    )
    print(f"    metrics={json.dumps(mmm_med['metrics'], sort_keys=True)}")
    if mmm_med["pass"] is not False or "tv_total_roas_ok" not in med_failed:
        all_ok = False
        print("  ERROR: Mediator-controlled MMM did not fail tv_total_roas_ok!")

    mmm_corner, t_cor = _run_and_eval(
        task_mod,
        outcomes_mod,
        mmm_case,
        mmm_seed,
        _mmm_reference_script(corner_avg_roas_budget=True),
    )
    cor_failed = [
        k
        for k, v in mmm_corner["components"]["causal_and_decision"]["checks"].items()
        if not v
    ]
    print(
        f"  [DEFECTIVE: CORNER AVG-ROAS] ({t_cor:.1f}s) pass={mmm_corner['pass']} "
        f"failed_decision={cor_failed}"
    )
    print(f"    metrics={json.dumps(mmm_corner['metrics'], sort_keys=True)}")
    if (
        mmm_corner["pass"] is not False
        or "budget_efficiency_ge_93pct" not in cor_failed
    ):
        all_ok = False
        print(
            "  ERROR: Corner avg-ROAS budget did not fail budget_efficiency_ge_93pct!"
        )

    # --- Regime 2: clv_repeat_and_holdout (odd lower 4 bits -> 1) ---
    clv_seed = 0x2000 | 1
    clv_case = task_mod.build_case(clv_seed)
    assert clv_case.regime == "clv_repeat_and_holdout"
    json.dumps(clv_case.hidden, allow_nan=False)
    pub_clv = (
        clv_case.prompt
        + "\n"
        + "\n".join(
            v.decode("utf-8", errors="ignore") for v in clv_case.inputs.values()
        )
    )
    for bad_tok in (*task_mod.REGIMES, "N - 1", "N-1"):
        assert bad_tok not in pub_clv, f"Leaked {bad_tok} in CLV public files!"

    print(f"\n=== Regime 2: {clv_case.regime} (seed={clv_seed}) ===")
    clv_ref, t_cref = _run_and_eval(
        task_mod, outcomes_mod, clv_case, clv_seed, _clv_reference_script()
    )
    print(
        f"  [REFERENCE CLV] ({t_cref:.1f}s) pass={clv_ref['pass']} reason={clv_ref['reason']}"
    )
    print(
        f"    comp_stats={json.dumps(clv_ref['components']['computation']['stats'], sort_keys=True)}"
    )
    print(f"    metrics={json.dumps(clv_ref['metrics'], sort_keys=True)}")
    if clv_ref["pass"] is not True:
        all_ok = False
        print(
            f"  ERROR: Reference CLV FAILED: {json.dumps(clv_ref['components'], indent=2)}"
        )

    clv_ntrap, t_nt = _run_and_eval(
        task_mod,
        outcomes_mod,
        clv_case,
        clv_seed,
        _clv_reference_script(use_n_count_trap=True),
    )
    nt_failed = [
        k
        for k, v in clv_ntrap["components"]["causal_and_decision"]["checks"].items()
        if not v
    ]
    print(
        f"  [DEFECTIVE: N-COUNT TRAP] ({t_nt:.1f}s) pass={clv_ntrap['pass']} "
        f"failed_decision={nt_failed}"
    )
    print(f"    metrics={json.dumps(clv_ntrap['metrics'], sort_keys=True)}")
    if clv_ntrap["pass"] is not False or not (
        "zero_repeat_cohort_calibrated" in nt_failed
        or "aggregate_purchases_err_le_15pct" in nt_failed
    ):
        all_ok = False
        print("  ERROR: N-count CLV trap did not fail repeat/aggregate CLV checks!")

    clv_rsplit, t_rs = _run_and_eval(
        task_mod,
        outcomes_mod,
        clv_case,
        clv_seed,
        _clv_reference_script(use_random_split_trap=True),
    )
    rs_failed = [
        k
        for k, v in clv_rsplit["components"]["causal_and_decision"]["checks"].items()
        if not v
    ]
    print(
        f"  [DEFECTIVE: RANDOM SPLIT] ({t_rs:.1f}s) pass={clv_rsplit['pass']} "
        f"failed_decision={rs_failed}"
    )
    if clv_rsplit["pass"] is not False or "chronological_holdout_ok" not in rs_failed:
        all_ok = False
        print("  ERROR: Random-split CLV did not fail chronological_holdout_ok!")

    if not all_ok:
        sys.exit(1)
    print(
        "\nALL MARKETING_DECISION QUALIFICATION CHECKS PASSED (2/2 ref PASS, 4/4 defective FAIL)!"
    )


if __name__ == "__main__":
    main()
