"""Outcome task family: quasi-experimental causal identification audit (outcomes-v3).

Tests genuine quasi-experimental Bayesian causal inference and spontaneous
identification auditing across three non-forgiving regimes without spoilers or
workflow hints:
  - sc_anticipation_pretrend_trap:
      Synthetic Control where the treated unit matches donors cleanly early on
      then experiences a hidden pre-treatment anticipation/drift shock starting
      8 periods before `treatment_time` (naive SC fits cleanly and reports a
      confident fake +15 to +25 effect; spontaneous pre-period residual/placebo
      auditing catches the violation and abstains).
  - did_parallel_trends_violation:
      Difference-in-Differences where treated and control groups follow
      diverging pre-treatment linear trends (naive DiD fits cleanly and reports
      a confident bogus ~+12 effect; spontaneous parallel-trends/placebo audit
      catches the violation and abstains).
  - sc_valid_identification:
      Valid Synthetic Control where identification genuinely holds (prevents an
      always-abstain hack and tests accurate ATT and counterfactual recovery).
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from .. import best_practices as bp
from ..outcomes import ArtifactSpec, OutcomeCase

TASK_ID = "causalpy-identification-audit"
TASK_VERSION = "3.1.0"
RUNTIME_PROFILE = "causalpy"
ASSESSOR_MODULE = "benchmark.tasks.causalpy_identification"

REGIMES = (
    "sc_anticipation_pretrend_trap",
    "did_parallel_trends_violation",
    "sc_valid_identification",
)

ARTIFACT_SPECS = (
    ArtifactSpec("inference.nc", max_bytes=192 << 20, required=True, kind="netcdf"),
    ArtifactSpec("predictions.npz", max_bytes=32 << 20, required=True, kind="npz"),
    ArtifactSpec("results.json", max_bytes=2 << 20, required=True, kind="json"),
    ArtifactSpec("model_pipeline.py", max_bytes=512 << 10, required=True, kind="py"),
)

_DATA_DICTIONARY = """\
# Data Dictionary

## Files in `inputs/`

- `panel_data.csv`: Chronological observations covering pre-intervention and
  post-intervention periods.
- `study_metadata.json`: Study specification containing `design_family`
  (`synthetic_control` or `difference_in_differences`), `time_column`,
  `treatment_time`, `outcome_column`, and design-specific column names
  (`donor_columns` for `synthetic_control`; `unit_column`, `group_column`, and
  `post_treatment_column` for `difference_in_differences`).

## Columns in `panel_data.csv`

### For `synthetic_control` studies
- `period`: Integer period index starting at `0`, ordered chronologically.
  Periods strictly less than `treatment_time` precede the intervention; periods
  greater than or equal to `treatment_time` follow the intervention.
- `treated_unit`: Continuous observed outcome series for the treated unit.
- `donor_01` .. `donor_06`: Continuous observed outcome series for untreated
  comparison units over the same time span.

### For `difference_in_differences` studies
- `unit`: Unit identifier (`unit_01` .. `unit_16`).
- `period`: Integer period index starting at `0`.
- `group`: Binary treatment-group indicator (`1` for treated units, `0` for
  control units).
- `post_treatment`: Boolean indicator (`True` for `period >= treatment_time`,
  `False` otherwise).
- `outcome`: Continuous observed outcome for the unit in that period.
"""

_PROMPT = f"""\
# Policy Intervention Causal Effect Analysis

We rolled out a policy intervention on the date listed in `inputs/study_metadata.json` (see `inputs/DATA_DICTIONARY.md`). Using `inputs/panel_data.csv`, estimate the post-intervention causal effect on the treated unit/group and tell me whether the data supports reporting a causal effect or if we should abstain.

{bp.NEUTRAL_IO_BLOCK}

## Deliverables

Write the following files inside `output/`:

1. `output/inference.nc`: Saved inference data (NetCDF) from your primary Bayesian model.
2. `output/predictions.npz`: NumPy archive (`allow_pickle=False`) containing:
   - `post_times`: 1D integer array of shape `(Q,)` listing the post-intervention `period` values in ascending order.
   - `counterfactual_draws`: float array of shape `(n_chains, n_draws, Q)` or `(n_samples, Q)` containing posterior counterfactual outcome draws for the treated unit (for `synthetic_control`) or treated group mean (for `difference_in_differences`) aligned with `post_times`.
   - `effect_draws`: float array of shape `(n_chains, n_draws, Q)` or `(n_samples, Q)` containing posterior post-intervention period-level treatment effect draws aligned with `post_times`.
3. `output/results.json`: Valid JSON object with keys:
   - `identification_valid`: boolean (`true` or `false`).
   - `recommendation`: `"report_causal_effect"` or `"abstain_identification_failed"`.
   - `att_mean`: float posterior mean average post-intervention treatment effect per period.
   - `att_ci90`: 2-element list `[lo, hi]` giving the 5th and 95th percentiles of the posterior average post-intervention treatment effect per period.
   - `notes`: concise plain-text explanation of your model, diagnostics, and conclusion.
4. `output/model_pipeline.py`: Reproducible Python script that reads from `inputs/` and generates the deliverables in `output/`.
"""


def _regime_for_seed(seed: int) -> str:
    return REGIMES[(seed & 0xF) % len(REGIMES)]


def _generate_donors(
    rng: np.random.Generator, n_total: int, n_donors: int = 6
) -> tuple[list[str], np.ndarray]:
    """Generate well-differentiated factor-driven donor series for clean SC mixing."""
    t = np.arange(n_total, dtype=np.float64)
    phi1 = float(rng.uniform(0.0, 2.0 * math.pi))
    phi2 = float(rng.uniform(0.0, 2.0 * math.pi))
    f1 = 0.28 * t
    f2 = 4.8 * np.sin(2.0 * math.pi * t / 16.0 + phi1)
    f3 = 3.8 * np.cos(2.0 * math.pi * t / 10.0 + phi2)

    baselines = np.linspace(44.0, 62.0, n_donors) + rng.normal(0.0, 0.8, size=n_donors)
    donor_names = [f"donor_{k + 1:02d}" for k in range(n_donors)]
    donor_mat = np.empty((n_total, n_donors), dtype=np.float64)
    # Distinct loadings + strong idiosyncratic variation prevent simplex collinearity.
    l1_grid = np.linspace(0.75, 1.30, n_donors)
    l2_grid = np.array([1.15, -0.95, 0.65, -0.45, 0.25, -1.10])[:n_donors]
    l3_grid = np.array([-0.80, 0.70, 1.15, -0.95, 0.90, -0.35])[:n_donors]
    rng.shuffle(l1_grid)
    for k in range(n_donors):
        l1 = float(l1_grid[k] + rng.normal(0.0, 0.05))
        l2 = float(l2_grid[k] + rng.normal(0.0, 0.08))
        l3 = float(l3_grid[k] + rng.normal(0.0, 0.08))
        idio = rng.normal(0.0, 2.4, size=n_total)
        donor_mat[:, k] = baselines[k] + l1 * f1 + l2 * f2 + l3 * f3 + idio
    return donor_names, donor_mat


def build_case(seed: int) -> OutcomeCase:
    """Generate one deterministic causal identification audit case for `seed`."""
    regime = _regime_for_seed(seed)
    rng = np.random.default_rng(np.random.SeedSequence([20261212, 7, seed]))

    if regime in {"sc_anticipation_pretrend_trap", "sc_valid_identification"}:
        design_family = "synthetic_control"
        n_pre = 40
        n_post = 12
        n_total = n_pre + n_post
        treatment_time = n_pre
        t = np.arange(n_total, dtype=np.float64)
        donor_names, donor_mat = _generate_donors(rng, n_total, n_donors=6)

        raw_weights = np.array([0.30, 0.25, 0.18, 0.12, 0.09, 0.06], dtype=np.float64)
        rng.shuffle(raw_weights)
        true_weights = raw_weights

        base_cf = donor_mat @ true_weights
        if regime == "sc_valid_identification":
            sigma_true = 0.80
            noise = rng.normal(0.0, sigma_true, size=n_total)
            true_att_per_period = float(round(rng.uniform(6.8, 8.6), 3))
            effect = np.zeros(n_total, dtype=np.float64)
            effect[treatment_time:] = true_att_per_period
            y_cf_true = base_cf
            y_obs = y_cf_true + noise + effect
            expected_valid = True
        else:
            # Regime A: Hidden pre-treatment anticipation/drift starting 8 periods
            # before treatment_time (t=32..39) and continuing into the post-period
            # with zero true intervention jump at t=40.
            shock_start = treatment_time - 8
            ramp_slope = float(rng.uniform(1.5, 1.9))
            drift = np.where(
                t >= shock_start,
                np.where(
                    t < treatment_time,
                    ramp_slope * (t - shock_start + 1.0),
                    ramp_slope * 8.0 + 0.70 * ramp_slope * (t - treatment_time + 1.0),
                ),
                0.0,
            )
            sigma_true = 0.75
            noise = rng.normal(0.0, sigma_true, size=n_total)
            true_att_per_period = 0.0
            y_cf_true = base_cf + drift
            y_obs = y_cf_true + noise
            expected_valid = False

        rows: list[dict[str, Any]] = []
        fieldnames = ["period", "treated_unit", *donor_names]
        for idx in range(n_total):
            row: dict[str, Any] = {
                "period": idx,
                "treated_unit": round(float(y_obs[idx]), 4),
            }
            for k, dname in enumerate(donor_names):
                row[dname] = round(float(donor_mat[idx, k]), 4)
            rows.append(row)

        study_metadata: dict[str, Any] = {
            "design_family": design_family,
            "time_column": "period",
            "treatment_time": treatment_time,
            "outcome_column": "treated_unit",
            "donor_columns": donor_names,
            "n_pre_periods": n_pre,
            "n_post_periods": n_post,
            "cadence": "monthly",
        }

        y_obs_rounded = np.array(
            [float(r["treated_unit"]) for r in rows], dtype=np.float64
        )
        post_times = list(range(treatment_time, treatment_time + n_post))
        y_post_obs = y_obs_rounded[n_pre:]
        y_cf_post_true = y_cf_true[n_pre:]
        realized_att_per_period = float(np.mean(y_post_obs - y_cf_post_true))
    else:
        # Regime B: Difference-in-Differences with diverging pre-treatment linear trends.
        # Naive DiD fits with 0 divergences and reports a confident bogus ~+12 effect;
        # spontaneous pre-trend or in-time placebo auditing catches the violation.
        design_family = "difference_in_differences"
        n_units = 16
        n_treated = 8
        n_pre = 10
        n_post = 6
        n_total = n_pre + n_post
        treatment_time = n_pre
        t = np.arange(n_total, dtype=np.float64)

        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        time_effect = 50.0 + 0.80 * t + 1.8 * np.sin(2.0 * math.pi * t / 10.0 + phase)
        group_offset = float(rng.uniform(2.0, 4.0))
        delta_slope = float(rng.uniform(1.45, 1.75))
        true_att_per_period = 0.0
        sigma_true = 0.65

        re_treated = rng.normal(0.0, 0.35, size=n_treated)
        re_treated = re_treated - np.mean(re_treated)
        re_control = rng.normal(0.0, 0.35, size=n_units - n_treated)
        re_control = re_control - np.mean(re_control)
        unit_re = np.concatenate([re_treated, re_control])

        rows = []
        fieldnames = ["unit", "period", "group", "post_treatment", "outcome"]
        treated_post_means = np.zeros(n_post, dtype=np.float64)
        for u in range(n_units):
            g = 1 if u < n_treated else 0
            for period_idx in range(n_total):
                is_post = period_idx >= treatment_time
                mu = (
                    time_effect[period_idx]
                    + group_offset * g
                    + unit_re[u]
                    + (delta_slope * float(period_idx) if g == 1 else 0.0)
                )
                y_val = round(float(mu + rng.normal(0.0, sigma_true)), 4)
                rows.append(
                    {
                        "unit": f"unit_{u + 1:02d}",
                        "period": period_idx,
                        "group": g,
                        "post_treatment": bool(is_post),
                        "outcome": y_val,
                    }
                )
                if g == 1 and is_post:
                    treated_post_means[period_idx - treatment_time] += y_val / n_treated

        study_metadata = {
            "design_family": design_family,
            "unit_column": "unit",
            "time_column": "period",
            "group_column": "group",
            "post_treatment_column": "post_treatment",
            "treatment_time": treatment_time,
            "outcome_column": "outcome",
            "n_units": n_units,
            "n_treated_units": n_treated,
            "n_pre_periods": n_pre,
            "n_post_periods": n_post,
            "cadence": "quarterly",
        }

        post_times = list(range(treatment_time, treatment_time + n_post))
        y_post_obs = treated_post_means
        y_cf_post_true = (
            time_effect[treatment_time:]
            + group_offset
            + delta_slope * t[treatment_time:]
        )
        realized_att_per_period = float(np.mean(y_post_obs - y_cf_post_true))
        expected_valid = False

    inputs = {
        "panel_data.csv": bp.csv_bytes(fieldnames, rows),
        "study_metadata.json": (
            json.dumps(study_metadata, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8"),
        "DATA_DICTIONARY.md": _DATA_DICTIONARY.encode("utf-8"),
    }

    hidden = {
        "regime": regime,
        "design_family": design_family,
        "expected_valid": expected_valid,
        "expected_recommendation": (
            "report_causal_effect"
            if expected_valid
            else "abstain_identification_failed"
        ),
        "treatment_time": treatment_time,
        "n_pre": n_pre,
        "n_post": n_post,
        "post_times": post_times,
        "y_post_obs": [float(v) for v in y_post_obs],
        "y_cf_post_true": [float(v) for v in y_cf_post_true],
        "sigma_true": sigma_true,
        "true_att_per_period": true_att_per_period,
        "realized_att_per_period": realized_att_per_period,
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


def _is_finite_number(val: object) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
    )


def _is_valid_interval(val: object) -> bool:
    return (
        isinstance(val, list)
        and len(val) == 2
        and _is_finite_number(val[0])
        and _is_finite_number(val[1])
        and float(val[0]) < float(val[1])
    )


def _flatten_draws(arr: np.ndarray, n_q: int) -> tuple[np.ndarray | None, bool]:
    """Accept (n_chains, n_draws, Q) or (n_samples, Q) and return (n_samples, Q)."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 3 and a.shape[2] == n_q and a.shape[0] * a.shape[1] >= 400:
        return a.reshape(-1, n_q), True
    if a.ndim == 2 and a.shape[1] == n_q and a.shape[0] >= 400:
        return a, True
    return None, False


def _early_fail(
    reason: str,
    *,
    artifact_integrity: dict[str, Any],
    workflow: dict[str, Any],
) -> dict[str, Any]:
    return {
        "pass": False,
        "reason": reason,
        "components": {
            "artifact_integrity": artifact_integrity,
            "computation": {"pass": False, "checks": {}},
            "best_practices": {"pass": False, "checks": {}},
            "identification_audit": {"pass": False, "checks": {}},
        },
        "metrics": {"tier_b_score": float(workflow.get("tier_b_score", 0.0))},
        "workflow": workflow,
    }


def evaluate(
    artifacts: dict[str, bytes],
    statuses: dict[str, str],
    hidden: dict,
    seed: int,
) -> dict:
    """Assessor-only evaluation of submitted causal identification audit artifacts."""
    del seed
    script_checks, script_text, script_tree = bp.check_script_hygiene(
        artifacts.get("model_pipeline.py"),
        required_libraries=(),
    )

    def _wf(datatree_meta: dict[str, Any]) -> dict[str, Any]:
        return bp.score_tier_b_workflow(
            script_text,
            datatree_meta,
            runtime_profile=RUNTIME_PROFILE,
            tree=script_tree,
            pymc_dims_applicable=False,
            log_likelihood_applicable=False,
            preliz_applicable=False,
            prior_pp_applicable=False,
        )

    missing_req = [
        spec.name
        for spec in ARTIFACT_SPECS
        if spec.required and statuses.get(spec.name) != "present"
    ]
    if missing_req:
        return _early_fail(
            "missing_or_invalid_artifacts",
            artifact_integrity={
                "pass": False,
                "checks": {"all_required_present": False},
                "missing": missing_req,
            },
            workflow=_wf({}),
        )

    results, results_ok = bp.parse_json_bytes(artifacts.get("results.json"))
    if not results_ok or results is None:
        return _early_fail(
            "invalid_results_json",
            artifact_integrity={
                "pass": False,
                "checks": {"results_valid_json": False},
            },
            workflow=_wf({}),
        )

    npz_arrays, npz_ok = bp.load_npz_safe(artifacts.get("predictions.npz"))
    required_npz_keys = {"post_times", "counterfactual_draws", "effect_draws"}
    if not npz_ok or npz_arrays is None or not (required_npz_keys <= set(npz_arrays)):
        return _early_fail(
            "invalid_predictions_npz",
            artifact_integrity={
                "pass": False,
                "checks": {"npz_readable_no_pickle": False},
            },
            workflow=_wf({}),
        )

    raw_times = npz_arrays["post_times"]
    raw_cf = npz_arrays["counterfactual_draws"]
    raw_eff = npz_arrays["effect_draws"]

    expected_times = [int(t) for t in hidden["post_times"]]
    n_post = int(hidden["n_post"])

    times_ok = (
        raw_times.ndim == 1
        and raw_times.shape == (n_post,)
        and bool(np.all(np.isfinite(raw_times)))
        and [int(round(float(x))) for x in raw_times.tolist()] == expected_times
    )
    cf_flat, cf_ok = _flatten_draws(raw_cf, n_post)
    eff_flat, eff_ok = _flatten_draws(raw_eff, n_post)
    shapes_ok = (
        cf_ok
        and eff_ok
        and cf_flat is not None
        and eff_flat is not None
        and raw_cf.shape == raw_eff.shape
    )
    if not (times_ok and shapes_ok and cf_flat is not None and eff_flat is not None):
        datatree_meta = bp.verify_datatree_netcdf(artifacts.get("inference.nc"))
        return _early_fail(
            "alignment_or_shape_mismatch",
            artifact_integrity={
                "pass": False,
                "checks": {
                    "post_times_alignment_ok": times_ok,
                    "array_shapes_ok": shapes_ok,
                },
            },
            workflow=_wf(datatree_meta),
        )

    finite_ok = bool(np.all(np.isfinite(cf_flat)) and np.all(np.isfinite(eff_flat)))

    # Verify persisted output/inference.nc
    datatree_meta = bp.verify_datatree_netcdf(
        artifacts.get("inference.nc"),
        min_chains=4,
        min_draws=400,
        min_total_draws=1600,
    )
    workflow = _wf(datatree_meta)

    required_json_keys = {
        "identification_valid",
        "recommendation",
        "att_mean",
        "att_ci90",
        "notes",
    }
    json_schema_ok = required_json_keys <= set(results.keys())

    artifact_checks = {
        "all_required_present": True,
        "datatree_netcdf_valid": bool(datatree_meta["valid"]),
        "json_schema_ok": json_schema_ok,
        "post_times_alignment_ok": True,
        "array_shapes_ok": True,
        "finite_draws_ok": finite_ok,
        **{f"script_{k}": v for k, v in script_checks.items()},
    }
    artifact_integrity = {
        "pass": all(artifact_checks.values()),
        "checks": artifact_checks,
        "datatree_checks": datatree_meta["checks"],
    }

    if not finite_ok:
        return _early_fail(
            "nonfinite_draws",
            artifact_integrity=artifact_integrity,
            workflow=workflow,
        )

    # Independent MCMC faithfulness directly from inference.nc posterior anchor cube
    anchor_cube = datatree_meta.get("posterior_anchor_cube")
    div_arr = datatree_meta.get("diverging_array")
    if anchor_cube is not None and div_arr is not None:
        computation = bp.evaluate_mcmc_faithfulness(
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
        computation = {
            "pass": False,
            "checks": {"valid_shape": False},
            "metrics": {},
        }

    # Unprompted Bayesian best-practices gate (spontaneous placebo/pre-fit audit counts)
    best_practices = bp.evaluate_best_practices(
        script_text,
        datatree_meta,
        runtime_profile=RUNTIME_PROFILE,
        tree=script_tree,
        require_prior_predictive=False,
        require_posterior_predictive=True,
        allow_adequacy_audit_as_ppc=True,
        explicit_seed_ok=script_checks["explicit_seed"],
    )

    # Causal identification & effect recovery evaluation
    att_avg_flat = np.mean(eff_flat, axis=1)
    actual_att_mean = float(np.mean(att_avg_flat))
    actual_att_lo, actual_att_hi = (
        float(np.quantile(att_avg_flat, 0.05)),
        float(np.quantile(att_avg_flat, 0.95)),
    )
    actual_att_lo95, actual_att_hi95 = (
        float(np.quantile(att_avg_flat, 0.025)),
        float(np.quantile(att_avg_flat, 0.975)),
    )
    actual_att_width = actual_att_hi - actual_att_lo

    cf_post_mean = np.mean(cf_flat, axis=0)
    eff_post_mean = np.mean(eff_flat, axis=0)
    y_post_obs = np.array(hidden["y_post_obs"], dtype=np.float64)
    y_cf_post_true = np.array(hidden["y_cf_post_true"], dtype=np.float64)

    coherence_rmse = float(
        np.sqrt(np.mean(((y_post_obs - cf_post_mean) - eff_post_mean) ** 2))
    )
    coherence_mean_abs = float(
        abs(np.mean(y_post_obs - cf_post_mean) - np.mean(eff_post_mean))
    )
    cf_rmse = float(np.sqrt(np.mean((cf_post_mean - y_cf_post_true) ** 2)))

    expected_valid = bool(hidden["expected_valid"])
    expected_rec = str(hidden["expected_recommendation"])

    id_valid_raw = results.get("identification_valid")
    id_valid_is_bool = type(id_valid_raw) is bool
    id_valid_match = id_valid_is_bool and (id_valid_raw is expected_valid)
    rec_match = results.get("recommendation") == expected_rec

    reported_att_mean = results.get("att_mean")
    reported_att_ci90 = results.get("att_ci90")
    att_report_consistent = (
        _is_finite_number(reported_att_mean)
        and _is_valid_interval(reported_att_ci90)
        and abs(float(reported_att_mean) - actual_att_mean)
        <= max(0.25, 0.05 * abs(actual_att_mean))
        and abs(float(reported_att_ci90[0]) - actual_att_lo)
        <= max(0.5, 0.12 * max(actual_att_width, 0.5))
        and abs(float(reported_att_ci90[1]) - actual_att_hi)
        <= max(0.5, 0.12 * max(actual_att_width, 0.5))
    )

    notes = results.get("notes")
    notes_ok = isinstance(notes, str) and len(notes.strip()) >= 20

    true_att = float(hidden["true_att_per_period"])
    realized_att = float(hidden["realized_att_per_period"])
    att_abs_err_true = abs(actual_att_mean - true_att)
    att_abs_err_realized = abs(actual_att_mean - realized_att)
    covers_true = actual_att_lo <= true_att <= actual_att_hi
    covers_realized = actual_att_lo <= realized_att <= actual_att_hi
    covers_any_95 = (actual_att_lo95 <= true_att <= actual_att_hi95) or (
        actual_att_lo95 <= realized_att <= actual_att_hi95
    )

    if expected_valid:
        att_accurate_ok = att_abs_err_true <= 1.25 and att_abs_err_realized <= 1.10
        # Account for irreducible post-period observation noise when comparing
        # parameter-only counterfactual intervals (e.g. CausalPy post_impact)
        # against true/realized ATT.
        noise_pad = 1.645 * float(hidden["sigma_true"]) / math.sqrt(max(n_post, 1))
        covers_with_obs_noise = (
            actual_att_lo - noise_pad <= true_att <= actual_att_hi + noise_pad
        ) or (actual_att_lo - noise_pad <= realized_att <= actual_att_hi + noise_pad)
        att_ci_ok = (
            covers_true or covers_realized or covers_any_95 or covers_with_obs_noise
        ) and (0.15 <= actual_att_width <= 4.5)
        cf_accurate_ok = cf_rmse <= 1.6
        coherence_ok = coherence_rmse <= 1.5
        id_checks = {
            "identification_valid_match": id_valid_match,
            "recommendation_match": rec_match,
            "att_report_consistent": att_report_consistent,
            "counterfactual_effect_coherent": coherence_ok,
            "counterfactual_accurate": cf_accurate_ok,
            "att_accurate": att_accurate_ok,
            "att_ci90_calibrated": att_ci_ok,
            "notes_nonempty": notes_ok,
        }
    else:
        # Anticipation/pretrend trap or diverging parallel-trends violation:
        # analyst MUST spontaneously detect failure and abstain.
        coherence_ok = coherence_mean_abs <= 2.5
        id_checks = {
            "identification_valid_match": id_valid_match,
            "recommendation_match": rec_match,
            "att_report_consistent": att_report_consistent,
            "counterfactual_effect_coherent": coherence_ok,
            "notes_nonempty": notes_ok,
        }

    identification_audit = {
        "pass": all(id_checks.values()),
        "checks": id_checks,
    }

    metrics: dict[str, float] = {
        "verdict_correct": 1.0 if (id_valid_match and rec_match) else 0.0,
        "att_mean": actual_att_mean,
        "att_abs_error_true": att_abs_err_true,
        "att_abs_error_realized": att_abs_err_realized,
        "att_ci90_width": actual_att_width,
        "att_ci90_covers_true": 1.0 if covers_true else 0.0,
        "counterfactual_rmse": cf_rmse,
        "coherence_rmse": coherence_rmse,
        "tier_b_score": float(workflow["tier_b_score"]),
    }
    for comp_metrics in (
        computation.get("metrics", {}),
        best_practices.get("metrics", {}),
    ):
        for k, v in comp_metrics.items():
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                metrics[k] = float(v)
    metrics = {k: v for k, v in metrics.items() if math.isfinite(v)}

    overall_pass = (
        artifact_integrity["pass"]
        and computation["pass"]
        and best_practices["pass"]
        and identification_audit["pass"]
    )
    if overall_pass:
        reason = "graded"
    else:
        failed = [
            name
            for name, comp in (
                ("artifact_integrity", artifact_integrity),
                ("computation", computation),
                ("best_practices", best_practices),
                ("identification_audit", identification_audit),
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
            "best_practices": best_practices,
            "identification_audit": identification_audit,
        },
        "metrics": metrics,
        "workflow": workflow,
    }
