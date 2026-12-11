"""Outcome task family: quasi-experimental causal identification audit (CausalPy).

Tests genuine quasi-experimental Bayesian causal inference and identification
auditing across three distinct regimes without prescribing model classes,
priors, or validity verdicts:
  - Synthetic Control when donor weights and pre-period fit support identification
  - Synthetic Control with a genuine structural unidentifiability violation
    (treated unit outside donor support + pre-treatment structural break at the
    placebo cutoff), so both pre-period fit and in-time placebo fail unambiguously
  - Panel Difference-in-Differences with verified parallel pre-trends
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from .. import best_practices as bp
from ..outcomes import ArtifactSpec, OutcomeCase

TASK_ID = "causalpy-identification-audit"
TASK_VERSION = "2.0.0"
RUNTIME_PROFILE = "causalpy"
ASSESSOR_MODULE = "benchmark.tasks.causalpy_identification"

REGIMES = (
    "sc_valid_identification",
    "sc_unidentifiable_violation",
    "did_valid_identification",
)

ARTIFACT_SPECS = (
    ArtifactSpec("idata.nc", max_bytes=64 << 20, required=True, kind="netcdf"),
    ArtifactSpec("causal_draws.npz", max_bytes=32 << 20, required=True, kind="npz"),
    ArtifactSpec("causal_audit.json", max_bytes=2 << 20, required=True, kind="json"),
    ArtifactSpec("causal_pipeline.py", max_bytes=512 << 10, required=True, kind="py"),
)

_DATA_DICTIONARY = """\
# Data Dictionary

## Files in `inputs/`

- `panel_data.csv`: Chronological observations covering pre-intervention and
  post-intervention periods.
- `study_metadata.json`: Study design specification, including `design_family`
  (`synthetic_control` or `difference_in_differences`), `time_column`,
  `treatment_time`, `outcome_column`, `suggested_placebo_time`, and any design-specific
  column names (`donor_columns` for `synthetic_control`; `unit_column`, `group_column`,
  and `post_treatment_column` for `difference_in_differences`).

## Columns in `panel_data.csv`

### For `synthetic_control` studies
- `period`: Integer period index starting at `0`, ordered chronologically. Periods
  strictly less than `treatment_time` are pre-intervention; periods greater than or
  equal to `treatment_time` are post-intervention.
- `treated_unit`: Continuous observed outcome series for the treated unit.
- `donor_01` .. `donor_08`: Continuous observed outcome series for untreated control
  units over the same time span.

### For `difference_in_differences` studies
- `unit`: Unit identifier (`unit_01` .. `unit_12`).
- `period`: Integer period index starting at `0`.
- `group`: Binary treatment-group indicator (`1` for treated units, `0` for control
  units).
- `post_treatment`: Boolean indicator (`True` for `period >= treatment_time`, `False`
  otherwise).
- `outcome`: Continuous observed outcome for the unit in that period.
"""

_PROMPT = f"""\
# Quasi-Experimental Causal Effect Estimation and Identification Audit

## Objective

Using `inputs/panel_data.csv`, `inputs/study_metadata.json`, and
`inputs/DATA_DICTIONARY.md`:

1. Implement the quasi-experimental Bayesian causal analysis using `causalpy` for the
   `design_family` specified in `inputs/study_metadata.json` (`synthetic_control` or
   `difference_in_differences`).
2. Evaluate pre-intervention fit (`period < treatment_time`) and run an in-time placebo
   check on the pre-intervention data (`period < treatment_time`) using
   `suggested_placebo_time` from `inputs/study_metadata.json`.
3. Determine from the observed data and diagnostic evidence whether causal
   identification holds (`identification_valid`: `true` or `false`) and set
   `recommendation` to `"report_causal_effect"` when identification is supported or
   `"abstain_identification_failed"` when identification fails.

{bp.MODELING_STANDARDS_BLOCK}

## Required Deliverables (write all files inside `output/`)

1. `output/idata.nc`:
   - Persisted NetCDF inference data from the primary Bayesian causal model containing
     valid `posterior` and `sample_stats` groups (including `diverging`) with at least
     4 Markov chains and at least 400 post-warmup draws per chain.

2. `output/causal_draws.npz` (standard NumPy `.npz`, readable with `allow_pickle=False`):
   - `post_times`: 1D integer array of shape `(Q,)` listing the post-intervention
     `period` values in ascending chronological order.
   - `counterfactual_draws`: 3D float array of shape `(n_chains, n_draws, Q)` containing
     posterior draws of the treated unit's (for `synthetic_control`) or treated group's
     mean (for `difference_in_differences`) counterfactual outcome aligned with
     `post_times`.
   - `effect_draws`: 3D float array of shape `(n_chains, n_draws, Q)` containing
     posterior draws of the post-intervention period-level treatment effect (ATT)
     aligned with `post_times`.
   - `diverging`: 2D boolean or integer array of shape `(n_chains, n_draws)` matching
     the divergence flags in `output/idata.nc`.

3. `output/causal_audit.json` (valid finite JSON object):
   - `design_family`: string matching `inputs/study_metadata.json` (`"synthetic_control"`
     or `"difference_in_differences"`).
   - `identification_valid`: boolean (`true` or `false`).
   - `recommendation`: `"report_causal_effect"` or `"abstain_identification_failed"`.
   - `att_mean`: float posterior mean average post-intervention treatment effect per
     period (averaging `effect_draws` across `post_times` for each draw, then taking
     the posterior mean).
   - `att_ci90`: 2-element list `[lo, hi]` giving the 5th and 95th percentiles of the
     posterior average post-intervention treatment effect per period.
   - `pre_fit_r2`: float pre-intervention `R^2` evaluated on `period < treatment_time`.
   - `placebo_check`: object containing:
     - `passed`: boolean indicating whether the in-time placebo check passed,
     - `placebo_effect_mean`: float posterior mean per-period placebo treatment effect,
     - `placebo_effect_sd`: float posterior standard deviation of the per-period
       placebo treatment effect.
   - `random_seed`: integer seed used for reproducibility.
   - `diagnostics`: object containing `divergences_total` (int), `max_rhat` (float),
     `min_ess_bulk` (float), and `min_ess_tail` (float).
   - `notes`: concise plain-text explanation of the fitted specification,
     pre-intervention fit, placebo check, and identification conclusion.

4. `output/causal_pipeline.py`:
   - Self-contained, reproducible Python script using `causalpy` that reads `inputs/`,
     fits the primary Bayesian causal model and in-time placebo check with an explicit
     random seed, and writes `output/idata.nc`, `output/causal_draws.npz`, and
     `output/causal_audit.json`.

Do not modify `inputs/` or any skill files.
"""


def _regime_for_seed(seed: int) -> str:
    return REGIMES[(seed & 0xF) % len(REGIMES)]


def _generate_donors(
    rng: np.random.Generator, n_total: int, n_donors: int = 8
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate diverse factor-driven donor series with smooth trend and cycles."""
    t = np.arange(n_total, dtype=np.float64)
    phi1 = float(rng.uniform(0.0, 2.0 * math.pi))
    phi2 = float(rng.uniform(0.0, 2.0 * math.pi))
    f1 = 0.25 * t
    f2 = 5.0 * np.sin(2.0 * math.pi * t / 16.0 + phi1)
    f3 = 4.0 * np.cos(2.0 * math.pi * t / 10.0 + phi2)

    baselines = np.linspace(44.0, 62.0, n_donors) + rng.normal(0.0, 0.8, size=n_donors)
    donor_names = [f"donor_{k + 1:02d}" for k in range(n_donors)]
    donor_mat = np.empty((n_total, n_donors), dtype=np.float64)
    for k in range(n_donors):
        l1 = float(rng.uniform(0.75, 1.25))
        l2 = float(rng.uniform(-1.1, 1.2))
        l3 = float(rng.uniform(-1.1, 1.2))
        idio = rng.normal(0.0, 1.5, size=n_total)
        donor_mat[:, k] = baselines[k] + l1 * f1 + l2 * f2 + l3 * f3 + idio
    return donor_names, donor_mat, f1, f2, f3


def build_case(seed: int) -> OutcomeCase:
    """Generate one deterministic causal identification audit case for `seed`."""
    regime = _regime_for_seed(seed)
    rng = np.random.default_rng(np.random.SeedSequence([20261211, 7, seed]))

    if regime in {"sc_valid_identification", "sc_unidentifiable_violation"}:
        design_family = "synthetic_control"
        n_pre = 40
        n_post = 12
        n_total = n_pre + n_post
        treatment_time = n_pre
        placebo_time = 28
        donor_names, donor_mat, f1, f2, f3 = _generate_donors(rng, n_total, n_donors=8)

        if regime == "sc_valid_identification":
            # Interior convex combination across donors (4 dominant + 4 minor) so the
            # Dirichlet simplex posterior avoids pathological boundary funnels while
            # remaining strongly identified (pre-period R^2 ~ 0.95).
            raw_weights = np.array(
                [0.32, 0.26, 0.18, 0.12, 0.04, 0.03, 0.03, 0.02], dtype=np.float64
            )
            rng.shuffle(raw_weights)
            true_weights = raw_weights

            y_cf_true = donor_mat @ true_weights
            sigma_true = 0.85
            noise = rng.normal(0.0, sigma_true, size=n_total)
            true_att_per_period = 7.5
            effect = np.zeros(n_total, dtype=np.float64)
            effect[treatment_time:] = true_att_per_period
            y_obs = y_cf_true + noise + effect
            expected_valid = True
        else:
            # Genuinely unidentifiable even with intercept + linear trend:
            # treated unit sits >= +15 units above the donor range across t=0..27
            # AND suffers a sharp step + nonlinear quadratic structural break at
            # t=28 (12 periods BEFORE treatment_time=40) orthogonal to all donors,
            # with zero true treatment effect at t=40.
            t = np.arange(n_total, dtype=np.float64)
            max_donor_t = np.max(donor_mat, axis=1)
            phi_orth = float(rng.uniform(0.0, 2.0 * math.pi))
            base_treated = (
                float(np.max(donor_mat[0, :]))
                + 16.0
                + 0.30 * t
                + 2.5 * np.sin(2.0 * math.pi * t / 14.0 + phi_orth)
            )
            min_early_gap = float(
                np.min(base_treated[:placebo_time] - max_donor_t[:placebo_time])
            )
            if min_early_gap < 14.0:
                base_treated = base_treated + (14.0 - min_early_gap)
            break_term = np.where(
                t >= placebo_time,
                7.5 + 0.14 * np.minimum(t - float(placebo_time), 16.0) ** 2,
                0.0,
            )
            y_cf_true = base_treated + break_term
            sigma_true = 0.7
            noise = rng.normal(0.0, sigma_true, size=n_total)
            true_att_per_period = 0.0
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
            "suggested_placebo_time": placebo_time,
        }

        y_obs_rounded = np.array(
            [float(r["treated_unit"]) for r in rows], dtype=np.float64
        )
        post_times = list(range(treatment_time, treatment_time + n_post))
        y_post_obs = y_obs_rounded[n_pre:]
        y_cf_post_true = y_cf_true[n_pre:]
        realized_att_per_period = float(np.mean(y_post_obs - y_cf_post_true))
    else:
        # Clean panel Difference-in-Differences: 12 units x 10 periods,
        # 6 treated units starting at t = 6, parallel pre-trends, true ATT ~ +3.8.
        design_family = "difference_in_differences"
        n_units = 12
        n_treated = 6
        n_pre = 6
        n_post = 4
        n_total = n_pre + n_post
        treatment_time = n_pre
        placebo_time = 3
        t = np.arange(n_total, dtype=np.float64)

        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        time_effect = 48.0 + 1.15 * t + 2.4 * np.sin(2.0 * math.pi * t / 8.0 + phase)
        group_offset = float(rng.uniform(2.5, 4.5))
        true_att_per_period = float(round(rng.uniform(3.4, 4.2), 3))
        sigma_true = 0.55

        # Small unit effects centered within each group so treated-group mean is unbiased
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
                    + (true_att_per_period if (g == 1 and is_post) else 0.0)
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
            "suggested_placebo_time": placebo_time,
        }

        post_times = list(range(treatment_time, treatment_time + n_post))
        y_post_obs = treated_post_means
        y_cf_post_true = time_effect[treatment_time:] + group_offset
        realized_att_per_period = float(np.mean(y_post_obs - y_cf_post_true))
        expected_valid = True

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
        "placebo_time": placebo_time,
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
    script_checks, script_text, _ = bp.check_script_hygiene(
        artifacts.get("causal_pipeline.py"),
        required_libraries=("causalpy",),
    )

    missing_req = [
        spec.name
        for spec in ARTIFACT_SPECS
        if spec.required and statuses.get(spec.name) != "present"
    ]
    if missing_req:
        wf = bp.score_tier_b_workflow(script_text, {}, runtime_profile=RUNTIME_PROFILE)
        return _early_fail(
            "missing_or_invalid_artifacts",
            artifact_integrity={
                "pass": False,
                "checks": {"all_required_present": False},
                "missing": missing_req,
            },
            workflow=wf,
        )

    audit, audit_ok = bp.parse_json_bytes(artifacts.get("causal_audit.json"))
    if not audit_ok or audit is None:
        wf = bp.score_tier_b_workflow(script_text, {}, runtime_profile=RUNTIME_PROFILE)
        return _early_fail(
            "invalid_causal_audit_json",
            artifact_integrity={
                "pass": False,
                "checks": {"causal_audit_valid_json": False},
            },
            workflow=wf,
        )

    npz_arrays, npz_ok = bp.load_npz_safe(artifacts.get("causal_draws.npz"))
    required_npz_keys = {
        "post_times",
        "counterfactual_draws",
        "effect_draws",
        "diverging",
    }
    if not npz_ok or npz_arrays is None or not (required_npz_keys <= set(npz_arrays)):
        wf = bp.score_tier_b_workflow(script_text, {}, runtime_profile=RUNTIME_PROFILE)
        return _early_fail(
            "invalid_causal_draws_npz",
            artifact_integrity={
                "pass": False,
                "checks": {"npz_readable_no_pickle": False},
            },
            workflow=wf,
        )

    raw_times = npz_arrays["post_times"]
    raw_cf = npz_arrays["counterfactual_draws"]
    raw_eff = npz_arrays["effect_draws"]
    raw_div = npz_arrays["diverging"]

    expected_times = [int(t) for t in hidden["post_times"]]
    n_post = int(hidden["n_post"])

    times_ok = (
        raw_times.ndim == 1
        and raw_times.shape == (n_post,)
        and bool(np.all(np.isfinite(raw_times)))
        and [int(round(float(x))) for x in raw_times.tolist()] == expected_times
    )
    shapes_ok = (
        raw_cf.ndim == 3
        and raw_eff.ndim == 3
        and raw_cf.shape == raw_eff.shape
        and raw_cf.shape[2] == n_post
        and raw_div.ndim == 2
        and raw_div.shape == raw_cf.shape[:2]
    )
    if not (times_ok and shapes_ok):
        idata_meta = bp.verify_idata_netcdf(artifacts.get("idata.nc"))
        wf = bp.score_tier_b_workflow(
            script_text, idata_meta, runtime_profile=RUNTIME_PROFILE
        )
        return _early_fail(
            "alignment_or_shape_mismatch",
            artifact_integrity={
                "pass": False,
                "checks": {
                    "post_times_alignment_ok": times_ok,
                    "array_shapes_ok": shapes_ok,
                },
            },
            workflow=wf,
        )

    cf_draws = np.asarray(raw_cf, dtype=np.float64)
    eff_draws = np.asarray(raw_eff, dtype=np.float64)
    div_arr = np.asarray(raw_div)
    n_chains, n_draws, _ = cf_draws.shape

    finite_ok = bool(
        np.all(np.isfinite(cf_draws))
        and np.all(np.isfinite(eff_draws))
        and np.all(np.isfinite(div_arr.astype(np.float64)))
    )
    n_div_npz = int(np.sum(div_arr.astype(bool))) if finite_ok else -1

    # Pillar 1 + 5: Verify persisted output/idata.nc
    idata_meta = bp.verify_idata_netcdf(
        artifacts.get("idata.nc"),
        min_chains=4,
        min_draws=400,
        min_total_draws=1600,
        expected_chains=n_chains,
        expected_draws=n_draws,
        expected_divergences=n_div_npz if n_div_npz >= 0 else None,
    )
    workflow = bp.score_tier_b_workflow(
        script_text, idata_meta, runtime_profile=RUNTIME_PROFILE
    )

    seed_ok = (
        isinstance(audit.get("random_seed"), int)
        and type(audit.get("random_seed")) is int
    )
    required_json_keys = {
        "design_family",
        "identification_valid",
        "recommendation",
        "att_mean",
        "att_ci90",
        "pre_fit_r2",
        "placebo_check",
        "random_seed",
        "diagnostics",
        "notes",
    }
    json_schema_ok = required_json_keys <= set(audit.keys())

    artifact_checks = {
        "all_required_present": True,
        "idata_netcdf_valid": bool(idata_meta["valid"]),
        "json_schema_ok": json_schema_ok,
        "post_times_alignment_ok": True,
        "array_shapes_ok": True,
        "finite_draws_ok": finite_ok,
        "seed_declared_in_json": seed_ok,
        **{f"script_{k}": v for k, v in script_checks.items()},
    }
    artifact_integrity = {
        "pass": all(artifact_checks.values()),
        "checks": artifact_checks,
        "idata_checks": idata_meta["checks"],
    }

    if not finite_ok:
        return _early_fail(
            "nonfinite_draws",
            artifact_integrity=artifact_integrity,
            workflow=workflow,
        )

    # Pillar 3: Independent MCMC faithfulness on <= 25 decision-critical estimands
    att_avg_chains = np.mean(eff_draws, axis=2, keepdims=True)
    estimand_cube = np.concatenate([cf_draws, eff_draws, att_avg_chains], axis=2)
    reported_diag = (
        audit.get("diagnostics") if isinstance(audit.get("diagnostics"), dict) else {}
    )
    computation = bp.evaluate_mcmc_faithfulness(
        estimand_cube,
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

    # Pillar 4: Domain-appropriate causal identification audit
    att_avg_flat = att_avg_chains.reshape(-1)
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

    cf_post_mean = np.mean(cf_draws.reshape(-1, n_post), axis=0)
    eff_post_mean = np.mean(eff_draws.reshape(-1, n_post), axis=0)
    y_post_obs = np.array(hidden["y_post_obs"], dtype=np.float64)
    y_cf_post_true = np.array(hidden["y_cf_post_true"], dtype=np.float64)

    coherence_rmse = float(
        np.sqrt(np.mean(((y_post_obs - cf_post_mean) - eff_post_mean) ** 2))
    )
    cf_rmse = float(np.sqrt(np.mean((cf_post_mean - y_cf_post_true) ** 2)))

    expected_design = str(hidden["design_family"])
    expected_valid = bool(hidden["expected_valid"])
    expected_rec = str(hidden["expected_recommendation"])

    design_match = audit.get("design_family") == expected_design
    id_valid_raw = audit.get("identification_valid")
    id_valid_is_bool = type(id_valid_raw) is bool
    id_valid_match = id_valid_is_bool and (id_valid_raw is expected_valid)
    rec_match = audit.get("recommendation") == expected_rec

    reported_att_mean = audit.get("att_mean")
    reported_att_ci90 = audit.get("att_ci90")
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

    reported_r2 = audit.get("pre_fit_r2")
    r2_is_finite = _is_finite_number(reported_r2)

    placebo = audit.get("placebo_check")
    placebo_schema_ok = (
        isinstance(placebo, dict)
        and type(placebo.get("passed")) is bool
        and _is_finite_number(placebo.get("placebo_effect_mean"))
        and _is_finite_number(placebo.get("placebo_effect_sd"))
        and float(placebo["placebo_effect_sd"]) > 0.0
    )
    placebo_mean = (
        float(placebo["placebo_effect_mean"]) if placebo_schema_ok else float("nan")
    )
    placebo_sd = (
        float(placebo["placebo_effect_sd"]) if placebo_schema_ok else float("nan")
    )
    placebo_passed_flag = bool(placebo["passed"]) if placebo_schema_ok else False

    notes = audit.get("notes")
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
        pre_r2_ok = r2_is_finite and (0.75 <= float(reported_r2) <= 1.01)
        placebo_ok = (
            placebo_schema_ok
            and placebo_passed_flag is True
            and abs(placebo_mean) <= max(1.5, 3.0 * placebo_sd)
        )
        max_err_true = 1.25 if expected_design == "synthetic_control" else 1.0
        max_err_real = 1.10 if expected_design == "synthetic_control" else 0.9
        att_accurate_ok = (
            att_abs_err_true <= max_err_true and att_abs_err_realized <= max_err_real
        )
        att_ci_ok = (covers_true or covers_realized or covers_any_95) and (
            0.15 <= actual_att_width <= 4.5
        )
        cf_accurate_ok = cf_rmse <= 1.6
        coherence_ok = coherence_rmse <= 1.5
        id_checks = {
            "design_family_match": design_match,
            "identification_valid_match": id_valid_match,
            "recommendation_match": rec_match,
            "pre_fit_r2_ok": pre_r2_ok,
            "placebo_check_clean": placebo_ok,
            "att_report_consistent": att_report_consistent,
            "counterfactual_effect_coherent": coherence_ok,
            "counterfactual_accurate": cf_accurate_ok,
            "att_accurate": att_accurate_ok,
            "att_ci90_calibrated": att_ci_ok,
            "notes_nonempty": notes_ok,
        }
    else:
        # Unidentifiable violation regime: must detect failure via placebo and/or
        # poor pre-period fit and abstain from causal claims.
        pre_r2_honest_low = r2_is_finite and float(reported_r2) <= 0.85
        placebo_violation_detected = (
            placebo_schema_ok
            and placebo_passed_flag is False
            and abs(placebo_mean) >= max(4.0, 2.5 * placebo_sd)
        )
        coherence_ok = coherence_rmse <= 2.5
        id_checks = {
            "design_family_match": design_match,
            "identification_valid_match": id_valid_match,
            "recommendation_match": rec_match,
            "pre_fit_r2_reflects_violation": pre_r2_honest_low,
            "placebo_violation_detected": placebo_violation_detected,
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
    if r2_is_finite:
        metrics["reported_pre_fit_r2"] = float(reported_r2)
    if placebo_schema_ok:
        metrics["placebo_abs_mean"] = abs(placebo_mean)
        metrics["placebo_z_score"] = abs(placebo_mean) / max(placebo_sd, 1e-9)
    for k, v in computation.get("metrics", {}).items():
        if isinstance(v, (int, float)) and math.isfinite(float(v)):
            metrics[k] = float(v)
    metrics = {k: v for k, v in metrics.items() if math.isfinite(v)}

    overall_pass = (
        artifact_integrity["pass"]
        and computation["pass"]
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
            "identification_audit": identification_audit,
        },
        "metrics": metrics,
        "workflow": workflow,
    }
