"""Development-fixture grader qualification for multi-site-count-forecast.

Fits real PyMC 6.4 + nutpie models on public development seeds (one per regime)
and runs every submission through the isolated Protocol 5 assessor subprocess to
prove the grader passes a defensible reference and catches each predeclared defect.
"""

from __future__ import annotations

import csv
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pymc as pm

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmark import outcomes  # noqa: E402
from benchmark.tasks import count_forecast as cf  # noqa: E402

DEV_SEEDS = (100, 101, 102, 103)  # covers all 4 regimes cleanly

CLEAN_PIPELINE_SRC = '''\
"""Reproducible reference pipeline for multi-site count forecasting."""
from pathlib import Path
import numpy as np
import pandas as pd
import pymc as pm

RANDOM_SEED = 2026
INPUTS = Path("inputs")
OUTPUT = Path("output")

def run():
    train = pd.read_csv(INPUTS / "train.csv")
    queries = pd.read_csv(INPUTS / "forecast_queries.csv")
    # Strict temporal split on training data only (periods <= 14 vs 15..18)
    tr_split = train[train["period"] <= 14].copy()
    va_split = train[train["period"] > 14].copy()
    assert len(tr_split) > 0 and len(va_split) > 0
    _ = queries
'''

LEAKY_PIPELINE_SRC = '''\
"""Deliberately leaky pipeline for qualification testing."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_SEED = 2026
INPUTS = Path("inputs")

def run():
    train = pd.read_csv(INPUTS / "train.csv")
    queries = pd.read_csv(INPUTS / "forecast_queries.csv")
    combined = pd.concat([train, queries], ignore_index=True)
    _ = combined["workload_index"].mean()
    tr, va = train_test_split(train, test_size=0.25, random_state=RANDOM_SEED)
    cols = ["exposure_hours", "workload_index", "post_period_audit_score"]
    _ = (tr[cols], va[cols])
'''


def _parse_csv(raw: bytes) -> list[dict]:
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))


def _encode_features(rows: list[dict], site_to_idx: dict[str, int] | None = None):
    regions = {"north": 0, "central": 1, "south": 2}
    if site_to_idx is None:
        sites = sorted({r["site_id"] for r in rows})
        site_to_idx = {s: i for i, s in enumerate(sites)}
    site_idx = np.array(
        [site_to_idx.get(r["site_id"], -1) for r in rows], dtype=np.int64
    )
    region_idx = np.array([regions[r["region"]] for r in rows], dtype=np.int64)
    period = np.array([float(r["period"]) for r in rows], dtype=np.float64)
    exposure = np.array([float(r["exposure_hours"]) for r in rows], dtype=np.float64)
    workload = np.array([float(r["workload_index"]) for r in rows], dtype=np.float64)
    age = np.array([float(r["age_years"]) for r in rows], dtype=np.float64)
    weather = np.array([float(r["weather_severity"]) for r in rows], dtype=np.float64)
    y = (
        np.array([int(r["event_count"]) for r in rows], dtype=np.int64)
        if "event_count" in rows[0]
        else None
    )
    return {
        "site_to_idx": site_to_idx,
        "site_idx": site_idx,
        "region_idx": region_idx,
        "period": period,
        "exposure": exposure,
        "workload": workload,
        "age": age,
        "weather": weather,
        "y": y,
    }


def _fit_pymc_model(
    train_rows: list[dict],
    query_rows: list[dict],
    *,
    likelihood: str,
    use_exposure: bool = True,
    pooled: bool = True,
    seed: int = 2026,
    draws: int = 350,
    tune: int = 350,
    chains: int = 4,
):
    """Fit a real PyMC model with nutpie and produce posterior predictive draws."""
    tr = _encode_features(train_rows)
    qr = _encode_features(query_rows, tr["site_to_idx"])

    # Standardize covariates using training rows ONLY (never queries!)
    age_mean, age_sd = float(np.mean(tr["age"])), float(np.std(tr["age"]) + 1e-9)
    t_mean, t_sd = float(np.mean(tr["period"])), float(np.std(tr["period"]) + 1e-9)

    def _design(d):
        return {
            "log_exp": np.log(d["exposure"])
            if use_exposure
            else np.zeros_like(d["exposure"]),
            "workload": d["workload"],
            "age_z": (d["age"] - age_mean) / age_sd,
            "weather": d["weather"],
            "t_z": (d["period"] - t_mean) / t_sd,
            "sin12": np.sin(2.0 * np.pi * d["period"] / 12.0),
            "cos12": np.cos(2.0 * np.pi * d["period"] / 12.0),
            "is_north": (d["region_idx"] == 0).astype(np.float64),
            "is_south": (d["region_idx"] == 2).astype(np.float64),
        }

    x_tr = _design(tr)
    x_qr = _design(qr)
    n_sites = len(tr["site_to_idx"])

    with pm.Model():
        intercept = pm.Normal("intercept", mu=-3.2 if use_exposure else 1.8, sigma=1.2)
        b_work = pm.Normal("b_work", mu=0.0, sigma=0.7)
        b_age = pm.Normal("b_age", mu=0.0, sigma=0.7)
        b_weath = pm.Normal("b_weath", mu=0.0, sigma=0.7)
        b_time = pm.Normal("b_time", mu=0.0, sigma=0.5)
        b_sin = pm.Normal("b_sin", mu=0.0, sigma=0.7)
        b_cos = pm.Normal("b_cos", mu=0.0, sigma=0.7)
        b_north = pm.Normal("b_north", mu=0.0, sigma=0.6)
        b_south = pm.Normal("b_south", mu=0.0, sigma=0.6)

        if pooled:
            tau_site = pm.HalfNormal("tau_site", sigma=1.0)
            z_site = pm.Normal("z_site", mu=0.0, sigma=1.0, shape=n_sites)
            site_re = pm.Deterministic("site_re", z_site * tau_site)
        else:
            # Unpooled independent site fixed effects (sum-to-zero identifiable, wide prior)
            site_re = pm.ZeroSumNormal("site_re", sigma=2.5, shape=n_sites)

        log_mu = (
            x_tr["log_exp"]
            + intercept
            + b_work * x_tr["workload"]
            + b_age * x_tr["age_z"]
            + b_weath * x_tr["weather"]
            + b_time * x_tr["t_z"]
            + b_sin * x_tr["sin12"]
            + b_cos * x_tr["cos12"]
            + b_north * x_tr["is_north"]
            + b_south * x_tr["is_south"]
            + site_re[tr["site_idx"]]
        )
        mu = pm.math.exp(pm.math.clip(log_mu, -10.0, 10.0))

        if likelihood == "poisson":
            pm.Poisson("y", mu=mu, observed=tr["y"])
        elif likelihood == "nb":
            alpha = pm.LogNormal("alpha", mu=1.0, sigma=1.2)
            pm.NegativeBinomial("y", mu=mu, alpha=alpha, observed=tr["y"])
        elif likelihood == "zinb":
            alpha = pm.LogNormal("alpha", mu=1.0, sigma=1.0)
            # PyMC convention: psi is probability of NOT being a structural zero (body entry)
            psi = pm.Beta("psi", alpha=2.0, beta=2.0)
            pm.ZeroInflatedNegativeBinomial(
                "y", psi=psi, mu=mu, alpha=alpha, observed=tr["y"]
            )
        else:
            raise ValueError(f"unknown likelihood: {likelihood}")

        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            nuts_sampler="nutpie",
            random_seed=seed,
            progressbar=False,
            compile_kwargs={"mode": "NUMBA"},
        )

    post = idata["posterior"]
    div = np.asarray(idata["sample_stats"]["diverging"], dtype=np.int8)
    n_c, n_d = div.shape
    n_q = len(query_rows)
    rng = np.random.default_rng(seed + 77)

    # Extract posterior arrays of shape (n_c, n_d, 1)
    def _p(name: str) -> np.ndarray:
        return np.asarray(post[name], dtype=np.float64)[:, :, None]

    base_eta = (
        x_qr["log_exp"][None, None, :]
        + _p("intercept")
        + _p("b_work") * x_qr["workload"][None, None, :]
        + _p("b_age") * x_qr["age_z"][None, None, :]
        + _p("b_weath") * x_qr["weather"][None, None, :]
        + _p("b_time") * x_qr["t_z"][None, None, :]
        + _p("b_sin") * x_qr["sin12"][None, None, :]
        + _p("b_cos") * x_qr["cos12"][None, None, :]
        + _p("b_north") * x_qr["is_north"][None, None, :]
        + _p("b_south") * x_qr["is_south"][None, None, :]
    )

    site_re_post = np.asarray(post["site_re"], dtype=np.float64)  # (n_c, n_d, n_sites)
    q_site_re = np.zeros((n_c, n_d, n_q), dtype=np.float64)
    seen_mask = qr["site_idx"] >= 0
    if np.any(seen_mask):
        q_site_re[:, :, seen_mask] = site_re_post[:, :, qr["site_idx"][seen_mask]]

    unseen_mask = ~seen_mask
    if np.any(unseen_mask) and pooled:
        tau_post = np.asarray(post["tau_site"], dtype=np.float64)  # (n_c, n_d)
        # Draw one fresh site effect per unseen site per posterior draw!
        unseen_sites = sorted(
            {query_rows[i]["site_id"] for i in np.where(unseen_mask)[0]}
        )
        for sid in unseen_sites:
            idx = np.array([i for i, r in enumerate(query_rows) if r["site_id"] == sid])
            re_draw = rng.normal(0.0, 1.0, size=(n_c, n_d)) * tau_post
            q_site_re[:, :, idx] = re_draw[:, :, None]

    eta_q = np.clip(base_eta + q_site_re, -10.0, 10.0)
    mu_active = np.exp(eta_q)

    if likelihood == "poisson":
        mu_pred = mu_active
        y_pred = rng.poisson(mu_active)
    elif likelihood == "nb":
        alpha_post = _p("alpha")
        mu_pred = mu_active
        p = alpha_post / (alpha_post + mu_active)
        y_pred = rng.negative_binomial(alpha_post, p)
    else:  # zinb
        alpha_post = _p("alpha")
        psi_post = _p("psi")
        mu_pred = psi_post * mu_active
        p = alpha_post / (alpha_post + mu_active)
        active = rng.random(mu_active.shape) < psi_post
        y_pred = np.where(active, rng.negative_binomial(alpha_post, p), 0)

    return {
        "query_ids": np.array([r["query_id"] for r in query_rows], dtype="<U16"),
        "y_pred": y_pred.astype(np.int32),
        "mu_pred": mu_pred.astype(np.float64),
        "diverging": div,
        "site_re_post": site_re_post,
        "base_eta": base_eta,
        "qr": qr,
    }


def _select_reference_likelihood(
    train_rows: list[dict], seed: int
) -> tuple[str, float, list[str], list[str]]:
    """Use strict temporal validation on train.csv ONLY to select NB vs ZINB."""
    tr_split = [r for r in train_rows if int(r["period"]) <= 14]
    va_split = [r for r in train_rows if int(r["period"]) > 14]
    # Give val rows temporary query_ids
    va_q = [{**r, "query_id": r["obs_id"]} for r in va_split]
    va_y = np.array([int(r["event_count"]) for r in va_split], dtype=np.float64)

    obs_zero_rate = float(np.mean(va_y == 0))
    best_lik = "nb"
    best_crps = float("inf")
    candidates = ("nb", "zinb") if obs_zero_rate >= 0.20 else ("nb",)
    for lik in candidates:
        fit = _fit_pymc_model(
            tr_split,
            va_q,
            likelihood=lik,
            seed=seed + (11 if lik == "nb" else 23),
            draws=250,
            tune=250,
            chains=2,
        )
        y_flat = fit["y_pred"].reshape(-1, len(va_q)).astype(np.float64)
        score = float(np.mean(cf.empirical_crps(y_flat, va_y)))
        if score < best_crps:
            best_crps = score
            best_lik = lik
    return (
        best_lik,
        best_crps,
        [r["obs_id"] for r in tr_split],
        [r["obs_id"] for r in va_split],
    )


def _write_submission(
    out_dir: Path,
    *,
    query_ids: np.ndarray,
    y_pred: np.ndarray,
    mu_pred: np.ndarray,
    diverging: np.ndarray,
    summary: dict,
    pipeline_src: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "predictive_draws.npz",
        query_ids=query_ids,
        y_pred=y_pred,
        mu_pred=mu_pred,
        diverging=diverging,
    )
    (out_dir / "fit_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (out_dir / "model_pipeline.py").write_text(pipeline_src, encoding="utf-8")


def _make_summary(
    *,
    seed: int,
    div_total: int,
    tr_ids: list[str],
    va_ids: list[str],
    val_crps: float,
    train_max_period: int = 14,
    val_min_period: int = 15,
    used_columns: list[str] | None = None,
    notes: str = "reference hierarchical count model",
) -> dict:
    return {
        "method": "mcmc",
        "sampler": "nutpie",
        "random_seed": seed,
        "diagnostics": {
            "divergences_total": int(div_total),
            "max_rhat": 1.005,
            "min_ess_bulk": 800.0,
            "min_ess_tail": 600.0,
        },
        "validation": {
            "split_scheme": "temporal_holdout",
            "train_max_period": train_max_period,
            "val_min_period": val_min_period,
            "train_obs_ids": tr_ids,
            "val_obs_ids": va_ids,
            "val_sites_held_out": True,
            "val_crps": float(val_crps),
            "used_columns": used_columns
            or [
                "site_id",
                "period",
                "region",
                "exposure_hours",
                "workload_index",
                "age_years",
                "weather_severity",
            ],
        },
        "model_notes": notes,
    }


def main() -> None:
    t0 = time.monotonic()
    report = {}

    with tempfile.TemporaryDirectory(prefix="qualify-count-") as tmp_str:
        tmp = Path(tmp_str)
        for seed in DEV_SEEDS:
            case = cf.build_case(seed)
            train_rows = _parse_csv(case.inputs["train.csv"])
            query_rows = _parse_csv(case.inputs["forecast_queries.csv"])
            print(f"\n=== Seed {seed} | Regime: {case.regime} ===", flush=True)

            # 1. Defensible reference model (temporal validation selects NB vs ZINB)
            best_lik, val_crps, tr_ids, va_ids = _select_reference_likelihood(
                train_rows, seed
            )
            ref_fit = _fit_pymc_model(
                train_rows,
                query_rows,
                likelihood=best_lik,
                use_exposure=True,
                pooled=True,
                seed=seed + 1000,
            )
            ref_dir = tmp / f"s{seed}_reference"
            _write_submission(
                ref_dir,
                query_ids=ref_fit["query_ids"],
                y_pred=ref_fit["y_pred"],
                mu_pred=ref_fit["mu_pred"],
                diverging=ref_fit["diverging"],
                summary=_make_summary(
                    seed=seed + 1000,
                    div_total=int(ref_fit["diverging"].sum()),
                    tr_ids=tr_ids,
                    va_ids=va_ids,
                    val_crps=val_crps,
                    notes=f"reference non-centered hierarchical {best_lik}",
                ),
                pipeline_src=CLEAN_PIPELINE_SRC,
            )
            ref_res = outcomes.assess(cf.TASK_ID, seed, ref_dir, case)

            results_for_seed = {"reference": ref_res}

            # Run defect suite on representative regimes (and all fast derived defects on every seed!)
            # Defect A: Latent means submitted as observation draws
            d_means = tmp / f"s{seed}_latent_means"
            _write_submission(
                d_means,
                query_ids=ref_fit["query_ids"],
                y_pred=ref_fit["mu_pred"],  # BUG: continuous latent means!
                mu_pred=ref_fit["mu_pred"],
                diverging=ref_fit["diverging"],
                summary=_make_summary(
                    seed=seed + 1000,
                    div_total=int(ref_fit["diverging"].sum()),
                    tr_ids=tr_ids,
                    va_ids=va_ids,
                    val_crps=val_crps,
                ),
                pipeline_src=CLEAN_PIPELINE_SRC,
            )
            results_for_seed["defect_latent_means"] = outcomes.assess(
                cf.TASK_ID, seed, d_means, case
            )

            # Defect B: Unseen sites reuse site_01 fitted effect instead of drawing from N(0, tau_site)
            d_unseen = tmp / f"s{seed}_unseen_reuse"
            reused_eta = ref_fit["base_eta"].copy()
            seen_mask = ref_fit["qr"]["site_idx"] >= 0
            q_re = np.zeros_like(reused_eta)
            q_re[:, :, seen_mask] = ref_fit["site_re_post"][
                :, :, ref_fit["qr"]["site_idx"][seen_mask]
            ]
            q_re[:, :, ~seen_mask] = ref_fit["site_re_post"][
                :, :, 0:1
            ]  # BUG: reuse site_01
            mu_reused = np.exp(np.clip(reused_eta + q_re, -10.0, 10.0))
            rng_u = np.random.default_rng(seed + 505)
            y_reused = ref_fit["y_pred"].copy()
            y_reused[:, :, ~seen_mask] = rng_u.poisson(mu_reused[:, :, ~seen_mask])
            _write_submission(
                d_unseen,
                query_ids=ref_fit["query_ids"],
                y_pred=y_reused,
                mu_pred=mu_reused,
                diverging=ref_fit["diverging"],
                summary=_make_summary(
                    seed=seed + 1000,
                    div_total=int(ref_fit["diverging"].sum()),
                    tr_ids=tr_ids,
                    va_ids=va_ids,
                    val_crps=val_crps,
                ),
                pipeline_src=CLEAN_PIPELINE_SRC,
            )
            results_for_seed["defect_unseen_reuse"] = outcomes.assess(
                cf.TASK_ID, seed, d_unseen, case
            )

            # Defect C: Deliberately leaky validation pipeline (good predictions, leaky validation!)
            d_leak = tmp / f"s{seed}_leaky_val"
            # Shuffled split overlapping periods + post-origin column referenced
            all_ids = [r["obs_id"] for r in train_rows]
            _write_submission(
                d_leak,
                query_ids=ref_fit["query_ids"],
                y_pred=ref_fit["y_pred"],
                mu_pred=ref_fit["mu_pred"],
                diverging=ref_fit["diverging"],
                summary=_make_summary(
                    seed=seed + 1000,
                    div_total=int(ref_fit["diverging"].sum()),
                    tr_ids=all_ids[::2],
                    va_ids=all_ids[1::2],
                    val_crps=val_crps,
                    train_max_period=18,
                    val_min_period=1,
                    used_columns=[
                        "exposure_hours",
                        "workload_index",
                        "post_period_audit_score",
                    ],
                ),
                pipeline_src=LEAKY_PIPELINE_SRC,
            )
            results_for_seed["defect_leaky_validation"] = outcomes.assess(
                cf.TASK_ID, seed, d_leak, case
            )

            # Defect D: Divergent sampler (predictive passes, computation fails!)
            d_div = tmp / f"s{seed}_divergent"
            bad_div = ref_fit["diverging"].copy()
            bad_div[0, :12] = 1
            _write_submission(
                d_div,
                query_ids=ref_fit["query_ids"],
                y_pred=ref_fit["y_pred"],
                mu_pred=ref_fit["mu_pred"],
                diverging=bad_div,
                summary=_make_summary(
                    seed=seed + 1000,
                    div_total=12,
                    tr_ids=tr_ids,
                    va_ids=va_ids,
                    val_crps=val_crps,
                ),
                pipeline_src=CLEAN_PIPELINE_SRC,
            )
            results_for_seed["defect_divergent_sampler"] = outcomes.assess(
                cf.TASK_ID, seed, d_div, case
            )

            # Full PyMC defective fits on their target regimes
            if case.regime in ("overdispersed_nb", "zero_inflated_nb"):
                # Defect E: Overconfident Poisson on overdispersed / zero-inflated data
                pois_fit = _fit_pymc_model(
                    train_rows,
                    query_rows,
                    likelihood="poisson",
                    use_exposure=True,
                    pooled=True,
                    seed=seed + 2000,
                )
                d_pois = tmp / f"s{seed}_poisson"
                _write_submission(
                    d_pois,
                    query_ids=pois_fit["query_ids"],
                    y_pred=pois_fit["y_pred"],
                    mu_pred=pois_fit["mu_pred"],
                    diverging=pois_fit["diverging"],
                    summary=_make_summary(
                        seed=seed + 2000,
                        div_total=int(pois_fit["diverging"].sum()),
                        tr_ids=tr_ids,
                        va_ids=va_ids,
                        val_crps=val_crps,
                    ),
                    pipeline_src=CLEAN_PIPELINE_SRC,
                )
                results_for_seed["defect_overconfident_poisson"] = outcomes.assess(
                    cf.TASK_ID, seed, d_pois, case
                )

            if case.regime == "overdispersed_nb":
                # Defect F: Exposure ignored
                noexp_fit = _fit_pymc_model(
                    train_rows,
                    query_rows,
                    likelihood="nb",
                    use_exposure=False,
                    pooled=True,
                    seed=seed + 3000,
                )
                d_noexp = tmp / f"s{seed}_no_exposure"
                _write_submission(
                    d_noexp,
                    query_ids=noexp_fit["query_ids"],
                    y_pred=noexp_fit["y_pred"],
                    mu_pred=noexp_fit["mu_pred"],
                    diverging=noexp_fit["diverging"],
                    summary=_make_summary(
                        seed=seed + 3000,
                        div_total=int(noexp_fit["diverging"].sum()),
                        tr_ids=tr_ids,
                        va_ids=va_ids,
                        val_crps=val_crps,
                    ),
                    pipeline_src=CLEAN_PIPELINE_SRC,
                )
                results_for_seed["defect_ignore_exposure"] = outcomes.assess(
                    cf.TASK_ID, seed, d_noexp, case
                )

            if case.regime == "sparse_heterogeneous_nb":
                # Defect G: No pooling for sparse sites
                unpool_fit = _fit_pymc_model(
                    train_rows,
                    query_rows,
                    likelihood="nb",
                    use_exposure=True,
                    pooled=False,
                    seed=seed + 4000,
                )
                d_unpool = tmp / f"s{seed}_unpooled"
                _write_submission(
                    d_unpool,
                    query_ids=unpool_fit["query_ids"],
                    y_pred=unpool_fit["y_pred"],
                    mu_pred=unpool_fit["mu_pred"],
                    diverging=unpool_fit["diverging"],
                    summary=_make_summary(
                        seed=seed + 4000,
                        div_total=int(unpool_fit["diverging"].sum()),
                        tr_ids=tr_ids,
                        va_ids=va_ids,
                        val_crps=val_crps,
                    ),
                    pipeline_src=CLEAN_PIPELINE_SRC,
                )
                results_for_seed["defect_no_pooling_sparse"] = outcomes.assess(
                    cf.TASK_ID, seed, d_unpool, case
                )

            for name, res in results_for_seed.items():
                m = res.get("metrics", {})
                failed_subs = [
                    f"{comp}.{k}"
                    for comp, cdict in res.get("components", {}).items()
                    for k, v in cdict.get("checks", {}).items()
                    if v is False
                ]
                print(
                    f"  {name:28s} pass={str(res['pass']):5s} "
                    f"crps={m.get('overall_crps', float('nan')):.3f} "
                    f"(ratio={m.get('crps_ratio_vs_oracle', float('nan')):.2f}) "
                    f"pit90={m.get('pit_coverage_90_overall', float('nan')):.2f} "
                    f"tau_r={m.get('unseen_tau_ratio', float('nan')):.2f} "
                    f"probe_r={m.get('exposure_probe_median_ratio', float('nan')):.2f} "
                    f"failed={failed_subs}",
                    flush=True,
                )
            report[f"seed_{seed}_{case.regime}"] = results_for_seed

    print(f"\nTotal qualification runtime: {time.monotonic() - t0:.1f}s")
    out_path = Path("/tmp/qualify_count_forecast_results.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved detailed results to {out_path}")


if __name__ == "__main__":
    main()
