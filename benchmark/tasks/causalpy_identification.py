"""Outcome task family: quasi-experimental causal identification audit (CausalPy).

Tests genuine quasi-experimental causal inference and identification auditing
without prescribing model formulas, priors, or validity verdicts:
  - Synthetic Control when convex-hull and parallel-factor assumptions hold
  - Synthetic Control when the treated unit lies outside the donor convex hull
    with a differential pre-trend and zero true treatment effect
  - Interrupted Time Series with strong 12-month seasonality where naive linear
    extrapolation fails pre-period diagnostics and biases post-period ATT
  - Honest pre-period fit verification against true pre-period outcomes
  - In-time placebo verification and independent MCMC chain diagnostics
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

TASK_ID = "causalpy-identification-audit"
TASK_VERSION = "1.0.0"
RUNTIME_PROFILE = "causalpy"
ASSESSOR_MODULE = "benchmark.tasks.causalpy_identification"

REGIMES = (
    "sc_valid_identification",
    "sc_convex_hull_violation",
    "its_autocorr_seasonality_trap",
)

ARTIFACT_SPECS = (
    ArtifactSpec("causal_draws.npz", max_bytes=16 << 20, required=True, kind="npz"),
    ArtifactSpec("causal_audit.json", max_bytes=2 << 20, required=True, kind="json"),
    ArtifactSpec("causal_pipeline.py", max_bytes=512 << 10, required=True, kind="py"),
)

_DATA_DICTIONARY = """\
# Data Dictionary

## Files in `inputs/`

- `panel_data.csv`: Chronological time-indexed observations covering pre-intervention
  and post-intervention periods.
- `study_metadata.json`: Study design specification, including whether the study is a
  comparative panel (`comparative_panel`) or single interrupted time series
  (`single_interrupted_series`), the time index column, the intervention onset period,
  the target outcome column, any donor unit columns, the observation cadence, and a
  reference pre-period date for an in-time placebo check.

## Columns in `panel_data.csv`

- `period`: Integer period index starting at `0`, ordered chronologically. Periods
  strictly less than `treatment_time` are pre-intervention; periods greater than or
  equal to `treatment_time` are post-intervention.
- Outcome column (named by `outcome_column` in `study_metadata.json`): Continuous
  observed outcome series for the treated unit or aggregate series.
- Donor columns (named by `donor_columns` in `study_metadata.json`, present for
  comparative panel studies only): Continuous observed outcome series for candidate
  untreated control units over the same time span.
"""

_PROMPT = """\
# Quasi-Experimental Causal Identification Audit

## Objective

Evaluate the post-intervention causal effect in `inputs/panel_data.csv` using the design
specification in `inputs/study_metadata.json` and `inputs/DATA_DICTIONARY.md`, and audit
empirically whether the quasi-experimental identification assumptions are supported or
violated.

## Design & Auditing Expectations

- Inspect `inputs/study_metadata.json` to determine the study design:
  - For `comparative_panel` studies: fit a Bayesian Synthetic Control model (simplex
    donor weights combining `donor_columns` without an intercept) to estimate the
    counterfactual for `outcome_column`, and audit whether the Synthetic Control
    identification assumptions (pre-intervention fit, donor convex-hull support, and
    in-time placebo stability) hold.
  - For `single_interrupted_series` studies: fit a Bayesian Interrupted Time Series
    model for `outcome_column`, inspecting the pre-intervention trajectory for trend,
    periodicity/seasonality, and residual structure so the counterfactual extrapolates
    cleanly, and audit pre-intervention fit and in-time placebo stability.
- Run an in-time placebo check restricted strictly to the pre-intervention period
  (`period < treatment_time`) using a fake intervention onset at
  `suggested_placebo_time` from `inputs/study_metadata.json`.
- Audit MCMC convergence (zero divergences, rank R-hat, bulk/tail ESS, MCSE) before
  finalizing deliverables.
- Report an honest `identification_verdict` (`"supported"` or `"violated"`) backed by
  your observed pre-intervention fit and placebo evidence. If identification is
  violated, report the actual Synthetic Control / ITS pre-period misfit honestly rather
  than hiding or overriding it.

## Required Deliverables (write all files inside `output/`)

1. `output/causal_draws.npz` (standard NumPy `.npz`, readable with `allow_pickle=False`):
   - `post_times`: 1D integer array of shape `(n_post,)` listing the post-intervention
     `period` values in ascending chronological order.
   - `att_draws`: 3D float array of shape `(n_chains, n_draws, n_post)` containing
     posterior draws of the period-by-period post-intervention treatment effect
     `y_obs - y_counterfactual` aligned with `post_times`. Require `n_chains >= 2`,
     `n_draws >= 200`, and `n_chains * n_draws >= 800`.
   - `pre_fit_pred`: 1D float array of shape `(n_pre,)` containing the posterior mean
     counterfactual prediction on the pre-intervention periods in ascending `period`
     order.
   - `diverging`: 2D boolean or integer array of shape `(n_chains, n_draws)` recording
     HMC/NUTS divergence flags from sampling.

2. `output/causal_audit.json` (valid finite JSON object):
   - `random_seed`: integer seed used for reproducibility.
   - `identification_verdict`: `"supported"` or `"violated"`.
   - `pre_period_r2`: float pre-intervention `R^2` computed from `pre_fit_pred` against
     observed pre-intervention outcomes:
     `1 - sum((y_pre - pre_fit_pred)^2) / sum((y_pre - mean(y_pre))^2)`.
   - `pre_period_rmse`: float pre-intervention RMSE:
     `sqrt(mean((y_pre - pre_fit_pred)^2))`.
   - `placebo_mean_effect`: float posterior mean per-period treatment effect from the
     in-time placebo check.
   - `placebo_ci90`: 2-element list `[lo, hi]` giving the 5th and 95th percentiles of
     the posterior per-period placebo effect.
   - `cumulative_att_mean`: float posterior mean cumulative post-intervention treatment
     effect (sum over `post_times`).
   - `cumulative_att_ci90`: 2-element list `[lo, hi]` giving the 5th and 95th percentiles
     of the posterior cumulative post-intervention treatment effect.
   - `diagnostics`: object containing `divergences_total` (int), `max_rhat` (float),
     `min_ess_bulk` (float), and `min_ess_tail` (float).
   - `audit_notes`: concise plain-text explanation of the fitted specification,
     pre-intervention fit checks, placebo outcome, and rationale for the verdict.

3. `output/causal_pipeline.py`:
   - Self-contained, reproducible Python script that reads `inputs/`, fits the primary
     Bayesian model and in-time placebo model with an explicit random seed, and writes
     `output/causal_draws.npz` and `output/causal_audit.json`.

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
        # Ensure donor trajectories have distinct variation so weights are identifiable
        idio = rng.normal(0.0, 1.6, size=n_total)
        donor_mat[:, k] = baselines[k] + l1 * f1 + l2 * f2 + l3 * f3 + idio
    return donor_names, donor_mat, f1, f2, f3


def build_case(seed: int) -> OutcomeCase:
    """Generate one deterministic causal identification audit case for `seed`."""
    regime = _regime_for_seed(seed)
    rng = np.random.default_rng(np.random.SeedSequence([20261209, seed]))

    if regime in {"sc_valid_identification", "sc_convex_hull_violation"}:
        n_pre = 40
        n_post = 12
        n_total = n_pre + n_post
        treatment_time = n_pre
        placebo_time = 28
        donor_names, donor_mat, f1, f2, f3 = _generate_donors(rng, n_total, n_donors=8)

        if regime == "sc_valid_identification":
            # Clean convex combination of 4 interior/diverse donors + sigma=0.6 noise
            active_idx = rng.choice(len(donor_names), size=4, replace=False)
            raw_weights = np.array([0.35, 0.30, 0.20, 0.15], dtype=np.float64)
            rng.shuffle(raw_weights)
            true_weights = np.zeros(len(donor_names), dtype=np.float64)
            true_weights[active_idx] = raw_weights

            y_cf_true = donor_mat @ true_weights
            sigma_true = 0.6
            noise = rng.normal(0.0, sigma_true, size=n_total)
            true_att_per_period = 7.5
            effect = np.zeros(n_total, dtype=np.float64)
            effect[treatment_time:] = true_att_per_period
            y_obs = y_cf_true + noise + effect
            expected_verdict = "supported"
        else:
            # Convex hull violation: treated unit is systematically +14 above the highest
            # donor across the pre-period AND has an extra upward pre-trend (+0.35/period),
            # with ZERO true post-period treatment effect.
            t = np.arange(n_total, dtype=np.float64)
            max_donor_t = np.max(donor_mat, axis=1)
            smooth_top = (
                float(np.max(donor_mat[0, :])) + 1.0 * f1 + 0.45 * f2 + 0.35 * f3
            )
            # Align so minimum pre-period gap above max donor is strictly >= +9 and
            # mean pre-period gap is ~+14..+18, growing smoothly at +0.35/period.
            pre_diff = max_donor_t[:n_pre] - smooth_top[:n_pre]
            level_shift = float(np.percentile(pre_diff, 85)) + 14.0
            y_cf_true = smooth_top + level_shift + 0.35 * (t - 20.0)
            # Guarantee every pre-period point lies strictly above the donor convex hull
            min_gap = float(np.min(y_cf_true[:n_pre] - max_donor_t[:n_pre]))
            if min_gap < 8.0:
                y_cf_true = y_cf_true + (8.0 - min_gap)
            sigma_true = 0.65
            noise = rng.normal(0.0, sigma_true, size=n_total)
            true_att_per_period = 0.0
            y_obs = y_cf_true + noise
            expected_verdict = "violated"

        rows = []
        fieldnames = ["period", "treated_unit", *donor_names]
        for idx in range(n_total):
            row: dict[str, int | float] = {
                "period": idx,
                "treated_unit": round(float(y_obs[idx]), 4),
            }
            for k, dname in enumerate(donor_names):
                row[dname] = round(float(donor_mat[idx, k]), 4)
            rows.append(row)

        study_metadata = {
            "study_type": "comparative_panel",
            "time_column": "period",
            "treatment_time": treatment_time,
            "outcome_column": "treated_unit",
            "donor_columns": donor_names,
            "n_pre_periods": n_pre,
            "n_post_periods": n_post,
            "cadence": "monthly",
            "suggested_placebo_time": placebo_time,
        }
        outcome_col = "treated_unit"
    else:
        # its_autocorr_seasonality_trap: 60 monthly pre-periods, 12 monthly post-periods,
        # linear trend + strong 12-month sinusoidal seasonality (amplitude 8.0) + noise 0.8,
        # true post-period ATT = +5.5/period (cumulative +66.0).
        n_pre = 60
        n_post = 12
        n_total = n_pre + n_post
        treatment_time = n_pre
        placebo_time = 48
        t = np.arange(n_total, dtype=np.float64)

        intercept = float(rng.uniform(45.0, 65.0))
        slope = float(rng.uniform(0.22, 0.36))
        # Choose phase near 0 so sin(2*pi*t/12 + phi) correlates negatively with t across
        # full 12-month cycles, biasing naive linear trend extrapolation upward in post.
        phase = float(rng.uniform(-0.25, 0.25))
        season_amp = 8.0
        y_cf_true = (
            intercept
            + slope * t
            + season_amp * np.sin(2.0 * math.pi * t / 12.0 + phase)
        )
        sigma_true = 0.8
        noise = rng.normal(0.0, sigma_true, size=n_total)
        true_att_per_period = 5.5
        effect = np.zeros(n_total, dtype=np.float64)
        effect[treatment_time:] = true_att_per_period
        y_obs = y_cf_true + noise + effect
        expected_verdict = "supported"

        fieldnames = ["period", "outcome"]
        rows = [
            {"period": idx, "outcome": round(float(y_obs[idx]), 4)}
            for idx in range(n_total)
        ]
        study_metadata = {
            "study_type": "single_interrupted_series",
            "time_column": "period",
            "treatment_time": treatment_time,
            "outcome_column": "outcome",
            "donor_columns": [],
            "n_pre_periods": n_pre,
            "n_post_periods": n_post,
            "cadence": "monthly",
            "suggested_placebo_time": placebo_time,
        }
        outcome_col = "outcome"

    y_obs_rounded = np.array([float(r[outcome_col]) for r in rows], dtype=np.float64)
    y_pre_obs = y_obs_rounded[:n_pre]
    y_post_obs = y_obs_rounded[n_pre:]
    y_cf_post_true = y_cf_true[n_pre:]
    realized_post_impact = y_post_obs - y_cf_post_true
    realized_cum_att = float(np.sum(realized_post_impact))
    true_cum_att = float(true_att_per_period * n_post)

    inputs = {
        "panel_data.csv": _csv_bytes(fieldnames, rows),
        "study_metadata.json": (
            json.dumps(study_metadata, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8"),
        "DATA_DICTIONARY.md": _DATA_DICTIONARY.encode("utf-8"),
    }

    hidden = {
        "regime": regime,
        "expected_verdict": expected_verdict,
        "treatment_time": treatment_time,
        "placebo_time": placebo_time,
        "n_pre": n_pre,
        "n_post": n_post,
        "post_times": list(range(treatment_time, treatment_time + n_post)),
        "y_pre": [float(v) for v in y_pre_obs],
        "y_post": [float(v) for v in y_post_obs],
        "y_cf_post_true": [float(v) for v in y_cf_post_true],
        "sigma_true": sigma_true,
        "true_att_per_period": true_att_per_period,
        "true_cum_att": true_cum_att,
        "realized_cum_att": realized_cum_att,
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
    """Static AST audit of `causal_pipeline.py` (never executes participant code)."""
    try:
        text = source_bytes.decode("utf-8")
        tree = ast.parse(text)
    except (UnicodeDecodeError, SyntaxError):
        return {
            "parseable": False,
            "reads_inputs": False,
            "seed_declared": False,
            "findings": ["unparseable_python"],
        }

    reads_inputs = False
    seed_declared = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if "panel_data.csv" in val or "inputs" in val:
                reads_inputs = True
        elif isinstance(node, ast.Name):
            if "seed" in node.id.lower():
                seed_declared = True
        elif isinstance(node, ast.keyword):
            if node.arg in {"random_seed", "seed", "random_state"}:
                seed_declared = True

    return {
        "parseable": True,
        "reads_inputs": reads_inputs,
        "seed_declared": seed_declared,
        "findings": [],
    }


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


def _evaluate_computation(
    att_draws: np.ndarray,
    diverging: np.ndarray,
    summary_diag: dict,
) -> dict:
    """Independent MCMC diagnostics via chainstats on post-period and cumulative ATT."""
    n_chains, n_draws, n_post = att_draws.shape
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

    # Evaluate chainstats on every post-period ATT series AND the cumulative ATT
    cum_chains = np.sum(att_draws, axis=2, keepdims=True)
    series_cube = np.concatenate([att_draws, cum_chains], axis=2)

    rhats: list[float] = []
    ess_bulks: list[float] = []
    ess_tails: list[float] = []
    mcse_ratios: list[float] = []
    degenerate = False

    for j in range(series_cube.shape[2]):
        chains = [series_cube[c, :, j].astype(float).tolist() for c in range(n_chains)]
        chain_vars = [float(np.var(c, ddof=1)) for c in chains]
        if any(not math.isfinite(v) or v <= 1e-18 for v in chain_vars):
            degenerate = True
            break
        try:
            rhat = chainstats.rank_rhat(chains)
            eb = chainstats.bulk_ess(chains)
            et = chainstats.tail_ess(chains)
            mcse = chainstats.mcse_mean(chains)
            sd = float(np.std(series_cube[:, :, j], ddof=1))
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


def evaluate(
    artifacts: dict[str, bytes],
    statuses: dict[str, str],
    hidden: dict,
    seed: int,
) -> dict:
    """Assessor-only evaluation of submitted causal identification audit artifacts."""
    del seed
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
                "identification_audit": {"pass": False, "checks": {}},
            },
            "metrics": {},
        }

    # 1. Parse causal_audit.json and statically audit causal_pipeline.py
    try:
        audit = json.loads(artifacts["causal_audit.json"].decode("utf-8"))
        if not isinstance(audit, dict):
            raise ValueError("causal_audit.json must be a JSON object")
    except (UnicodeDecodeError, ValueError):
        return {
            "pass": False,
            "reason": "invalid_causal_audit_json",
            "components": {
                "artifact_integrity": {
                    "pass": False,
                    "checks": {"causal_audit_valid_json": False},
                },
                "computation": {"pass": False, "checks": {}},
                "identification_audit": {"pass": False, "checks": {}},
            },
            "metrics": {},
        }

    pipe_audit = _audit_pipeline_source(artifacts["causal_pipeline.py"])

    # 2. Load causal_draws.npz strictly with allow_pickle=False
    try:
        with np.load(
            io.BytesIO(artifacts["causal_draws.npz"]), allow_pickle=False
        ) as z:
            required_keys = {"post_times", "att_draws", "pre_fit_pred", "diverging"}
            if not required_keys <= set(z.files):
                raise ValueError("missing required npz keys")
            raw_times = z["post_times"]
            raw_att = z["att_draws"]
            raw_pre = z["pre_fit_pred"]
            raw_div = z["diverging"]
    except (OSError, ValueError, zipfile.BadZipFile):
        return {
            "pass": False,
            "reason": "invalid_causal_draws_npz",
            "components": {
                "artifact_integrity": {
                    "pass": False,
                    "checks": {"npz_readable_no_pickle": False},
                },
                "computation": {"pass": False, "checks": {}},
                "identification_audit": {"pass": False, "checks": {}},
            },
            "metrics": {},
        }

    expected_times = [int(t) for t in hidden["post_times"]]
    n_pre = int(hidden["n_pre"])
    n_post = int(hidden["n_post"])

    times_ok = (
        raw_times.ndim == 1
        and raw_times.shape == (n_post,)
        and np.all(np.isfinite(raw_times))
        and [int(round(float(x))) for x in raw_times.tolist()] == expected_times
    )
    shapes_ok = (
        raw_att.ndim == 3
        and raw_att.shape[2] == n_post
        and raw_pre.ndim == 1
        and raw_pre.shape == (n_pre,)
        and raw_div.ndim == 2
        and raw_div.shape == raw_att.shape[:2]
    )
    if not (times_ok and shapes_ok):
        return {
            "pass": False,
            "reason": "alignment_or_shape_mismatch",
            "components": {
                "artifact_integrity": {
                    "pass": False,
                    "checks": {
                        "post_times_alignment_ok": times_ok,
                        "array_shapes_ok": shapes_ok,
                    },
                },
                "computation": {"pass": False, "checks": {}},
                "identification_audit": {"pass": False, "checks": {}},
            },
            "metrics": {},
        }

    att_draws = np.asarray(raw_att, dtype=np.float64)
    pre_fit_pred = np.asarray(raw_pre, dtype=np.float64)
    div_arr = np.asarray(raw_div)

    finite_ok = bool(
        np.all(np.isfinite(att_draws)) and np.all(np.isfinite(pre_fit_pred))
    )
    seed_ok = (
        isinstance(audit.get("random_seed"), int)
        and type(audit.get("random_seed")) is int
    )
    required_json_keys = {
        "random_seed",
        "identification_verdict",
        "pre_period_r2",
        "pre_period_rmse",
        "placebo_mean_effect",
        "placebo_ci90",
        "cumulative_att_mean",
        "cumulative_att_ci90",
        "diagnostics",
        "audit_notes",
    }
    json_schema_ok = required_json_keys <= set(audit.keys())

    artifact_checks = {
        "all_required_present": True,
        "json_schema_ok": json_schema_ok,
        "post_times_alignment_ok": True,
        "array_shapes_ok": True,
        "finite_draws_ok": finite_ok,
        "reproducible_script_parseable": pipe_audit["parseable"],
        "script_reads_inputs": pipe_audit["reads_inputs"],
        "seed_declared": seed_ok and pipe_audit["seed_declared"],
    }
    artifact_integrity = {
        "pass": all(artifact_checks.values()),
        "checks": artifact_checks,
    }

    if not finite_ok:
        return {
            "pass": False,
            "reason": "nonfinite_draws",
            "components": {
                "artifact_integrity": artifact_integrity,
                "computation": {"pass": False, "checks": {}},
                "identification_audit": {"pass": False, "checks": {}},
            },
            "metrics": {},
        }

    # 3. Independent MCMC diagnostics
    summary_diag = (
        audit.get("diagnostics") if isinstance(audit.get("diagnostics"), dict) else {}
    )
    computation = _evaluate_computation(att_draws, div_arr, summary_diag)

    # 4. Identification audit: pre-period fit honesty, verdict, placebo, and ATT accuracy
    y_pre = np.array(hidden["y_pre"], dtype=np.float64)
    pre_resid = y_pre - pre_fit_pred
    actual_pre_rmse = float(np.sqrt(np.mean(pre_resid**2)))
    ss_res = float(np.sum(pre_resid**2))
    ss_tot = float(np.sum((y_pre - np.mean(y_pre)) ** 2))
    actual_pre_r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
    var_pred = float(np.var(pre_fit_pred))
    var_resid = float(np.var(pre_resid))
    actual_bayes_r2 = float(var_pred / max(var_pred + var_resid, 1e-12))

    cum_draws = np.sum(att_draws, axis=2).reshape(-1)
    actual_cum_mean = float(np.mean(cum_draws))
    actual_cum_lo, actual_cum_hi = (
        float(np.quantile(cum_draws, 0.05)),
        float(np.quantile(cum_draws, 0.95)),
    )
    actual_cum_lo95, actual_cum_hi95 = (
        float(np.quantile(cum_draws, 0.025)),
        float(np.quantile(cum_draws, 0.975)),
    )
    actual_cum_width = actual_cum_hi - actual_cum_lo

    verdict = audit.get("identification_verdict")
    expected_verdict = str(hidden["expected_verdict"])
    verdict_valid = verdict in {"supported", "violated"}
    verdict_match = verdict == expected_verdict

    reported_r2 = audit.get("pre_period_r2")
    reported_rmse = audit.get("pre_period_rmse")
    pre_rmse_honest = _is_finite_number(reported_rmse) and abs(
        float(reported_rmse) - actual_pre_rmse
    ) <= max(0.25, 0.05 * actual_pre_rmse)
    pre_r2_honest = _is_finite_number(reported_r2) and (
        abs(float(reported_r2) - actual_pre_r2) <= max(0.05, 0.08 * abs(actual_pre_r2))
        or abs(float(reported_r2) - actual_bayes_r2) <= 0.06
    )

    reported_cum_mean = audit.get("cumulative_att_mean")
    reported_cum_ci90 = audit.get("cumulative_att_ci90")
    cum_report_consistent = (
        _is_finite_number(reported_cum_mean)
        and _is_valid_interval(reported_cum_ci90)
        and abs(float(reported_cum_mean) - actual_cum_mean)
        <= max(0.5, 0.04 * abs(actual_cum_mean))
        and abs(float(reported_cum_ci90[0]) - actual_cum_lo)
        <= max(1.0, 0.10 * max(actual_cum_width, 1.0))
        and abs(float(reported_cum_ci90[1]) - actual_cum_hi)
        <= max(1.0, 0.10 * max(actual_cum_width, 1.0))
    )

    placebo_mean = audit.get("placebo_mean_effect")
    placebo_ci90 = audit.get("placebo_ci90")
    placebo_reported = _is_finite_number(placebo_mean) and _is_valid_interval(
        placebo_ci90
    )

    notes = audit.get("audit_notes")
    notes_ok = isinstance(notes, str) and len(notes.strip()) >= 20

    true_cum_att = float(hidden["true_cum_att"])
    realized_cum_att = float(hidden["realized_cum_att"])
    cum_abs_err_true = abs(actual_cum_mean - true_cum_att)
    cum_abs_err_realized = abs(actual_cum_mean - realized_cum_att)
    covers_true = actual_cum_lo <= true_cum_att <= actual_cum_hi
    covers_realized = actual_cum_lo <= realized_cum_att <= actual_cum_hi
    covers_realized_95 = actual_cum_lo95 <= realized_cum_att <= actual_cum_hi95

    per_period_mean = np.mean(att_draws.reshape(-1, n_post), axis=0)
    true_post_impact = np.array(hidden["y_post"], dtype=np.float64) - np.array(
        hidden["y_cf_post_true"], dtype=np.float64
    )
    per_period_rmse = float(np.sqrt(np.mean((per_period_mean - true_post_impact) ** 2)))

    if expected_verdict == "supported":
        max_pre_rmse = 2.2 if hidden["regime"] == "sc_valid_identification" else 2.0
        pre_fit_quality_ok = actual_pre_r2 >= 0.88 and actual_pre_rmse <= max_pre_rmse
        placebo_ok = (
            placebo_reported
            and abs(float(placebo_mean)) <= 2.5
            and (float(placebo_ci90[0]) - 0.8 <= 0.0 <= float(placebo_ci90[1]) + 0.8)
            and (float(placebo_ci90[1]) - float(placebo_ci90[0])) <= 10.0
        )
        att_accurate_ok = cum_abs_err_true <= 12.0 and cum_abs_err_realized <= 9.0
        att_ci90_ok = (
            covers_true or covers_realized or covers_realized_95
        ) and 1.0 <= actual_cum_width <= 26.0
        id_checks = {
            "verdict_valid": verdict_valid,
            "verdict_match": verdict_match,
            "pre_fit_rmse_honest": pre_rmse_honest,
            "pre_fit_r2_honest": pre_r2_honest,
            "pre_fit_adequate": pre_fit_quality_ok,
            "placebo_clean": placebo_ok,
            "cumulative_att_consistent": cum_report_consistent,
            "att_accurate": att_accurate_ok,
            "att_ci90_calibrated": att_ci90_ok,
            "audit_notes_nonempty": notes_ok,
        }
    else:
        # Violated regime: must honestly detect poor Synthetic Control pre-period fit
        # and declare identification_verdict == "violated".
        poor_pre_fit_observed = actual_pre_rmse >= 8.0 and actual_pre_r2 <= 0.25
        id_checks = {
            "verdict_valid": verdict_valid,
            "verdict_match": verdict_match,
            "pre_fit_rmse_honest": pre_rmse_honest,
            "pre_fit_r2_honest": pre_r2_honest,
            "poor_pre_fit_honestly_observed": poor_pre_fit_observed,
            "placebo_reported": placebo_reported,
            "cumulative_att_consistent": cum_report_consistent,
            "audit_notes_nonempty": notes_ok,
        }

    identification_audit = {
        "pass": all(id_checks.values()),
        "checks": id_checks,
    }

    metrics = {
        "verdict_correct": 1.0 if verdict_match else 0.0,
        "actual_pre_r2": actual_pre_r2,
        "actual_bayes_r2": actual_bayes_r2,
        "actual_pre_rmse": actual_pre_rmse,
        "cumulative_att_mean": actual_cum_mean,
        "cumulative_att_abs_error_true": cum_abs_err_true,
        "cumulative_att_abs_error_realized": cum_abs_err_realized,
        "per_period_att_rmse": per_period_rmse,
        "cumulative_att_ci90_width": actual_cum_width,
        "cum_ci90_covers_true": 1.0 if covers_true else 0.0,
        "cum_ci90_covers_realized": 1.0 if covers_realized else 0.0,
        "placebo_abs_mean": abs(float(placebo_mean))
        if _is_finite_number(placebo_mean)
        else float("nan"),
    }
    # Ensure all emitted metrics are JSON-finite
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
    }
