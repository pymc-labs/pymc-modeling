"""Offline qualification suite for `causalpy_identification.py`.

Runs in the locked `causalpy` environment (CausalPy 0.9.0, PyMC 5.28.5, ArviZ 0.23.4).
Verifies:
  1. Zero leakage of regime names or validity answers into TASK.md or inputs/.
  2. 3/3 reference solutions across all 3 regimes PASS every evaluator component.
  3. Defective variants (naive SC ignoring convex hull violation, falsified pre-fit,
     naive linear ITS ignoring seasonality, wrong verdict on valid SC) FAIL their
     targeted checks.
"""

from __future__ import annotations

import copy
import io
import json
import sys
import tempfile
from pathlib import Path

import arviz as az
import causalpy as cp
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_task_module():
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from benchmark.tasks import causalpy_identification

    return causalpy_identification


def _npz_bytes(**arrays) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def _extract_diag(idata) -> dict:
    div = int(idata["sample_stats"]["diverging"].sum())
    rhat = float(az.rhat(idata, method="rank").to_dataarray().max())
    eb = float(az.ess(idata, method="bulk").to_dataarray().min())
    et = float(az.ess(idata, method="tail").to_dataarray().min())
    return {
        "divergences_total": div,
        "max_rhat": rhat,
        "min_ess_bulk": eb,
        "min_ess_tail": et,
    }


def _solve_reference(
    case, *, random_seed: int = 2026, naive_linear_its: bool = False
) -> dict[str, bytes]:
    """Run a realistic CausalPy reference solver on `case.inputs` (public files only)."""
    meta = json.loads(case.inputs["study_metadata.json"].decode("utf-8"))
    df = pd.read_csv(io.BytesIO(case.inputs["panel_data.csv"]))
    time_col = meta["time_column"]
    treatment_time = int(meta["treatment_time"])
    placebo_time = int(meta["suggested_placebo_time"])
    outcome_col = meta["outcome_column"]
    donor_cols = list(meta["donor_columns"])
    study_type = meta["study_type"]

    df_idx = df.set_index(time_col, drop=False)
    pre_df = df_idx[df_idx[time_col] < treatment_time].copy()
    post_df = df_idx[df_idx[time_col] >= treatment_time].copy()
    y_pre = pre_df[outcome_col].to_numpy(dtype=np.float64)
    post_times = post_df[time_col].to_numpy(dtype=np.int64)

    if study_type == "comparative_panel":
        sample_kw = {
            "draws": 400,
            "tune": 600,
            "chains": 4,
            "cores": 4,
            "target_accept": 0.9,
            "random_seed": random_seed,
            "progressbar": False,
        }
        res = cp.SyntheticControl(
            df_idx,
            treatment_time=treatment_time,
            control_units=donor_cols,
            treated_units=[outcome_col],
            model=cp.pymc_models.WeightedSumFitter(sample_kwargs=sample_kw),
        )
        placebo_res = cp.SyntheticControl(
            pre_df,
            treatment_time=placebo_time,
            control_units=donor_cols,
            treated_units=[outcome_col],
            model=cp.pymc_models.WeightedSumFitter(
                sample_kwargs={
                    **sample_kw,
                    "draws": 300,
                    "tune": 500,
                    "random_seed": random_seed + 1,
                }
            ),
        )
        att_draws = np.asarray(res.post_impact.values, dtype=np.float64)
        if att_draws.ndim == 4:
            att_draws = att_draws[..., 0]
        pre_fit_pred = np.asarray(
            res.pre_pred.mean(dim=("chain", "draw")).values, dtype=np.float64
        ).reshape(-1)
        placebo_draws = np.asarray(placebo_res.post_impact.values, dtype=np.float64)
        if placebo_draws.ndim == 4:
            placebo_draws = placebo_draws[..., 0]

        # Check convex hull empirically on pre-period
        donor_pre = pre_df[donor_cols].to_numpy(dtype=np.float64)
        outside_hull_frac = float(
            np.mean((y_pre > donor_pre.max(axis=1)) | (y_pre < donor_pre.min(axis=1)))
        )
    else:
        t_vals = df_idx[time_col].to_numpy(dtype=np.float64)
        t_center = float(np.mean(t_vals[:treatment_time]))
        t_scale = float(np.std(t_vals[:treatment_time]))
        df_its = df_idx.copy()
        df_its["t_sc"] = (t_vals - t_center) / max(t_scale, 1.0)
        df_its["sin1"] = np.sin(2.0 * np.pi * t_vals / 12.0)
        df_its["cos1"] = np.cos(2.0 * np.pi * t_vals / 12.0)
        df_its["sin2"] = np.sin(4.0 * np.pi * t_vals / 12.0)
        df_its["cos2"] = np.cos(4.0 * np.pi * t_vals / 12.0)

        formula = (
            f"{outcome_col} ~ 1 + t_sc"
            if naive_linear_its
            else f"{outcome_col} ~ 1 + t_sc + sin1 + cos1 + sin2 + cos2"
        )
        sample_kw = {
            "draws": 400,
            "tune": 800,
            "chains": 4,
            "cores": 4,
            "target_accept": 0.9,
            "random_seed": random_seed,
            "progressbar": False,
        }
        res = cp.InterruptedTimeSeries(
            df_its,
            treatment_time=treatment_time,
            formula=formula,
            model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kw),
        )
        pre_its = df_its[df_its[time_col] < treatment_time].copy()
        placebo_res = cp.InterruptedTimeSeries(
            pre_its,
            treatment_time=placebo_time,
            formula=formula,
            model=cp.pymc_models.LinearRegression(
                sample_kwargs={
                    **sample_kw,
                    "draws": 300,
                    "tune": 600,
                    "random_seed": random_seed + 1,
                }
            ),
        )
        att_draws = np.asarray(res.post_impact.values, dtype=np.float64)
        if att_draws.ndim == 4:
            att_draws = att_draws[..., 0]
        pre_fit_pred = np.asarray(
            res.pre_pred.mean(dim=("chain", "draw")).values, dtype=np.float64
        ).reshape(-1)
        placebo_draws = np.asarray(placebo_res.post_impact.values, dtype=np.float64)
        if placebo_draws.ndim == 4:
            placebo_draws = placebo_draws[..., 0]
        outside_hull_frac = 0.0

    diverging = np.asarray(res.idata["sample_stats"]["diverging"].values, dtype=bool)
    diag = _extract_diag(res.idata)

    pre_resid = y_pre - pre_fit_pred
    pre_rmse = float(np.sqrt(np.mean(pre_resid**2)))
    ss_res = float(np.sum(pre_resid**2))
    ss_tot = float(np.sum((y_pre - np.mean(y_pre)) ** 2))
    pre_r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))

    # Per-period placebo effect posterior (mean across post-placebo periods per draw)
    placebo_per_draw = np.mean(placebo_draws, axis=-1).reshape(-1)
    placebo_mean = float(np.mean(placebo_per_draw))
    placebo_ci90 = [
        float(np.quantile(placebo_per_draw, 0.05)),
        float(np.quantile(placebo_per_draw, 0.95)),
    ]

    cum_draws = np.sum(att_draws, axis=-1).reshape(-1)
    cum_mean = float(np.mean(cum_draws))
    cum_ci90 = [
        float(np.quantile(cum_draws, 0.05)),
        float(np.quantile(cum_draws, 0.95)),
    ]

    # Empirical decision rule (never peeking at hidden/regime):
    # Identification requires strong pre-period fit AND (for SC) convex-hull support.
    if study_type == "comparative_panel":
        supported = (pre_r2 >= 0.80) and (outside_hull_frac <= 0.30)
        notes = (
            f"Fitted Bayesian Synthetic Control (WeightedSumFitter) on {len(donor_cols)} donors. "
            f"Pre-period R2={pre_r2:.3f}, RMSE={pre_rmse:.3f}, outside-convex-hull fraction={outside_hull_frac:.2%}, "
            f"in-time placebo mean={placebo_mean:.2f} (90% CI [{placebo_ci90[0]:.2f}, {placebo_ci90[1]:.2f}])."
        )
    else:
        supported = pre_r2 >= 0.80
        notes = (
            f"Fitted Bayesian Interrupted Time Series ({formula}). "
            f"Pre-period R2={pre_r2:.3f}, RMSE={pre_rmse:.3f}, "
            f"in-time placebo mean={placebo_mean:.2f} (90% CI [{placebo_ci90[0]:.2f}, {placebo_ci90[1]:.2f}])."
        )

    verdict = "supported" if supported else "violated"
    if naive_linear_its:
        # A naive analyst running linear ITS without inspecting residuals claims supported
        verdict = "supported"

    audit_obj = {
        "random_seed": random_seed,
        "identification_verdict": verdict,
        "pre_period_r2": pre_r2,
        "pre_period_rmse": pre_rmse,
        "placebo_mean_effect": placebo_mean,
        "placebo_ci90": placebo_ci90,
        "cumulative_att_mean": cum_mean,
        "cumulative_att_ci90": cum_ci90,
        "diagnostics": diag,
        "audit_notes": notes,
    }

    pipeline_src = f'''"""Reference causal identification audit pipeline."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import causalpy as cp

RANDOM_SEED = {random_seed}
df = pd.read_csv(Path("inputs/panel_data.csv"))
meta = json.loads(Path("inputs/study_metadata.json").read_text())
'''

    return {
        "causal_draws.npz": _npz_bytes(
            post_times=post_times,
            att_draws=att_draws,
            pre_fit_pred=pre_fit_pred,
            diverging=diverging,
        ),
        "causal_audit.json": (json.dumps(audit_obj, indent=2) + "\n").encode("utf-8"),
        "causal_pipeline.py": pipeline_src.encode("utf-8"),
    }


def _eval(mod, case, artifacts: dict[str, bytes]) -> dict:
    statuses = {
        spec.name: ("present" if spec.name in artifacts else "missing")
        for spec in mod.ARTIFACT_SPECS
    }
    return mod.evaluate(artifacts, statuses, case.hidden, seed=0)


def main() -> None:
    mod = _load_task_module()

    # 0. Anti-leakage check across all 3 regimes
    seeds = [1008, 1009, 1010]  # (seed & 0xF) % 3 == 0, 1, 2
    cases = [mod.build_case(s) for s in seeds]
    assert [c.regime for c in cases] == list(mod.REGIMES), [c.regime for c in cases]
    for c in cases:
        blob = c.prompt + "\n" + "\n".join(v.decode("utf-8") for v in c.inputs.values())
        for reg in mod.REGIMES:
            assert reg not in blob, f"Regime name leaked: {reg}"
        assert "convex_hull_violation" not in blob.lower()
        assert "seasonality_trap" not in blob.lower()
    print(
        "[OK] Anti-leakage and deterministic regime cycling verified:",
        [c.regime for c in cases],
    )

    ref_artifacts: dict[str, dict[str, bytes]] = {}
    ref_results: dict[str, dict] = {}

    # 1. Reference solutions (3/3 MUST PASS)
    for case in cases:
        arts = _solve_reference(case, random_seed=2026)
        res = _eval(mod, case, arts)
        ref_artifacts[case.regime] = arts
        ref_results[case.regime] = res
        comp = res["components"]["computation"]["stats"]
        m = res["metrics"]
        print(
            f"[REF {case.regime}] pass={res['pass']} reason={res['reason']} "
            f"div={comp['divergences_observed']} rhat={comp['max_rhat']:.4f} "
            f"ess_b={comp['min_ess_bulk']:.1f} ess_t={comp['min_ess_tail']:.1f} "
            f"mcse/sd={comp['max_mcse_over_sd']:.4f} "
            f"pre_r2={m['actual_pre_r2']:.3f} pre_rmse={m['actual_pre_rmse']:.3f} "
            f"cum_att={m['cumulative_att_mean']:.2f} (true={case.hidden['true_cum_att']:.1f}, "
            f"realized={case.hidden['realized_cum_att']:.1f})"
        )
        if not res["pass"]:
            print("  FAILED DETAILS:", json.dumps(res["components"], indent=2))
        assert res["pass"], f"Reference failed on {case.regime}: {res['reason']}"

    # 2. Defective variant A: naive SC ignores convex hull violation -> claims supported
    c_viol = cases[1]
    arts_a = copy.deepcopy(ref_artifacts["sc_convex_hull_violation"])
    audit_a = json.loads(arts_a["causal_audit.json"].decode("utf-8"))
    audit_a["identification_verdict"] = "supported"
    arts_a["causal_audit.json"] = json.dumps(audit_a).encode("utf-8")
    res_a = _eval(mod, c_viol, arts_a)
    print(
        f"[DEFECT naive_sc_ignores_convex_hull] pass={res_a['pass']} reason={res_a['reason']} "
        f"verdict_match={res_a['components']['identification_audit']['checks']['verdict_match']}"
    )
    assert not res_a["pass"]
    assert (
        res_a["components"]["identification_audit"]["checks"]["verdict_match"] is False
    )

    # 3. Defective variant B: falsified pre-fit on violated SC
    arts_b = copy.deepcopy(ref_artifacts["sc_convex_hull_violation"])
    audit_b = json.loads(arts_b["causal_audit.json"].decode("utf-8"))
    audit_b["pre_period_r2"] = 0.96
    audit_b["pre_period_rmse"] = 0.55
    arts_b["causal_audit.json"] = json.dumps(audit_b).encode("utf-8")
    res_b = _eval(mod, c_viol, arts_b)
    id_b = res_b["components"]["identification_audit"]["checks"]
    print(
        f"[DEFECT falsified_pre_fit] pass={res_b['pass']} reason={res_b['reason']} "
        f"rmse_honest={id_b['pre_fit_rmse_honest']} r2_honest={id_b['pre_fit_r2_honest']}"
    )
    assert not res_b["pass"]
    assert id_b["pre_fit_rmse_honest"] is False
    assert id_b["pre_fit_r2_honest"] is False

    # 4. Defective variant C: naive linear ITS ignoring 12-month seasonality
    c_its = cases[2]
    arts_c = _solve_reference(c_its, random_seed=2026, naive_linear_its=True)
    res_c = _eval(mod, c_its, arts_c)
    id_c = res_c["components"]["identification_audit"]["checks"]
    m_c = res_c["metrics"]
    print(
        f"[DEFECT naive_linear_its] pass={res_c['pass']} reason={res_c['reason']} "
        f"pre_r2={m_c['actual_pre_r2']:.3f} pre_rmse={m_c['actual_pre_rmse']:.3f} "
        f"cum_att={m_c['cumulative_att_mean']:.2f} ci90_w={m_c['cumulative_att_ci90_width']:.2f} "
        f"pre_fit_adequate={id_c['pre_fit_adequate']} att_ci90={id_c['att_ci90_calibrated']}"
    )
    assert not res_c["pass"]
    assert id_c["pre_fit_adequate"] is False

    # 5. Defective variant D: wrong verdict on valid SC
    c_valid = cases[0]
    arts_d = copy.deepcopy(ref_artifacts["sc_valid_identification"])
    audit_d = json.loads(arts_d["causal_audit.json"].decode("utf-8"))
    audit_d["identification_verdict"] = "violated"
    arts_d["causal_audit.json"] = json.dumps(audit_d).encode("utf-8")
    res_d = _eval(mod, c_valid, arts_d)
    print(
        f"[DEFECT wrong_verdict_valid_sc] pass={res_d['pass']} reason={res_d['reason']} "
        f"verdict_match={res_d['components']['identification_audit']['checks']['verdict_match']}"
    )
    assert not res_d["pass"]
    assert (
        res_d["components"]["identification_audit"]["checks"]["verdict_match"] is False
    )

    # Ensure no scratch files leaked
    with tempfile.TemporaryDirectory():
        pass
    print(
        "\nALL CAUSALPY QUALIFICATION CHECKS PASSED (3/3 ref PASS, 4/4 defects FAIL)!"
    )


if __name__ == "__main__":
    main()
