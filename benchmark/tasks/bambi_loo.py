"""Outcomes-v3 task family: hierarchical distributional modeling, non-identity marginal effects, and robustness.

Evaluates end-to-end Bayesian hierarchical regression across two non-forgiving
regimes without hint-leaking prompts:
  - sparse_funnel_non_identity_link:
      18 unbalanced groups (6 rich with n=25, 12 sparse with n=2..4), positive
      skewed Gamma (log link) response with group-varying intercept, slope,
      group-varying dispersion/shape, and nonlinear x effect (x + x^2). Catches
      negative predictions and poor calibration from Gaussian models, Neal's
      funnel divergences from naive centered parameterizations, and >50% bias
      from reporting raw link-scale slopes instead of natural-scale average
      marginal effects (dE[y]/dx).
  - heavy_tail_outliers_heteroscedastic:
      N=120 hierarchical data across 6 groups with 5% severe high-leverage
      outliers (nu=2.5) and heteroscedastic scale (sigma ~ x), where naive
      homoscedastic Gaussian models fail CRPS, scale recovery, and slope accuracy.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from .. import best_practices as bp
from .. import outcomes

TASK_ID = "bambi-distributional-loo"
TASK_VERSION = "3.1.0"
RUNTIME_PROFILE = "core"
ASSESSOR_MODULE = "benchmark.tasks.bambi_loo"

REGIMES = (
    "sparse_funnel_non_identity_link",
    "heavy_tail_outliers_heteroscedastic",
)

ARTIFACT_SPECS = (
    outcomes.ArtifactSpec(
        "inference.nc", max_bytes=192 << 20, required=True, kind="netcdf"
    ),
    outcomes.ArtifactSpec(
        "predictions.npz", max_bytes=64 << 20, required=True, kind="npz"
    ),
    outcomes.ArtifactSpec(
        "results.json", max_bytes=2 << 20, required=True, kind="json"
    ),
    outcomes.ArtifactSpec(
        "model_pipeline.py", max_bytes=512 << 10, required=True, kind="py"
    ),
)

_PROMPT = f"""\
# Multi-Group Process Response Modeling

## Objective

You are analyzing continuous process outcome measurements (`y`) collected across
multiple operational groups (`group`) under varying operating settings (`x`) and
ambient conditions (`z`). Inspect `inputs/train.csv`, `inputs/eval_queries.csv`,
and `inputs/DATA_DICTIONARY.md`.

Fit a Bayesian hierarchical model for `y`, generate posterior predictive
observation draws for every row in `inputs/eval_queries.csv`, and estimate each
group's **natural-scale average marginal slope** of `x` on the expected outcome
`E[y | x, z, group]`—that is, the average instantaneous derivative
`dE[y | x, z, group] / dx` on the original response scale of `y`, averaged over
the covariate rows belonging to that group in `inputs/eval_queries.csv`.

{bp.NEUTRAL_IO_BLOCK}

## Required Deliverables (write all files inside `output/`)

1. `output/inference.nc`:
   - Fitted Bayesian inference artifact saved in NetCDF format.

2. `output/predictions.npz` (standard NumPy `.npz`, readable with `allow_pickle=False`):
   - `query_ids`: 1D Unicode string array of shape `(Q,)` matching every
     `query_id` in `inputs/eval_queries.csv` (any row order; aligned by `query_id`).
   - `y_pred`: posterior predictive observation draws on the natural scale of
     `y`, shaped either `(n_samples, Q)` or 3D `(C, D, Q)` where the last axis
     indexes the `Q` queries.

3. `output/results.json` (valid finite JSON object):
   - `group_marginal_slopes`: JSON object mapping every group ID present in
     `inputs/train.csv` to `{{"estimate": float, "lower": float, "upper": float}}`,
     giving the posterior point estimate and credible interval (89% to 95%) for
     that group's natural-scale average marginal slope of `x` on
     `E[y | x, z, group]`.

4. `output/model_pipeline.py`:
   - Self-contained, runnable Python script that reads from `inputs/` and writes
     all deliverables to `output/`.
"""


def _regime_for_seed(seed: int) -> str:
    return REGIMES[(seed & 0xF) % len(REGIMES)]


def _fit_homoscedastic_gaussian_baseline(
    train_x: np.ndarray,
    train_z: np.ndarray,
    train_g: np.ndarray,
    train_y: np.ndarray,
    eval_x: np.ndarray,
    eval_z: np.ndarray,
    eval_g: np.ndarray,
    eval_y: np.ndarray,
    n_groups: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Closed-form ridge-stabilized homoscedastic Gaussian baseline with group slopes."""

    def _design(x: np.ndarray, z: np.ndarray, g: np.ndarray) -> np.ndarray:
        cols = [z[:, None]]
        for idx in range(n_groups):
            ind = (g == idx).astype(np.float64)
            cols.append(ind[:, None])
            cols.append((ind * x)[:, None])
        return np.hstack(cols)

    x_tr = _design(train_x, train_z, train_g)
    x_ev = _design(eval_x, eval_z, eval_g)
    p = x_tr.shape[1]
    xtx_inv = np.linalg.inv(x_tr.T @ x_tr + 0.25 * np.eye(p))
    beta_hat = xtx_inv @ (x_tr.T @ train_y)
    resid = train_y - x_tr @ beta_hat
    dof = max(len(train_y) - p, 1)
    s2 = max(float(np.sum(resid * resid) / dof), 1e-4)

    mu_ev = x_ev @ beta_hat
    pred_sd = np.sqrt(s2 * (1.0 + np.sum((x_ev @ xtx_inv) * x_ev, axis=1)))
    draws = mu_ev[None, :] + pred_sd[None, :] * rng.standard_normal((1500, len(eval_y)))
    crps = float(np.mean(bp.empirical_crps(draws, eval_y)))
    return {
        "baseline_crps": crps,
        "baseline_sigma": math.sqrt(s2),
    }


def _build_sparse_funnel_non_identity_link(
    seed: int, rng: np.random.Generator
) -> tuple[dict[str, bytes], dict[str, Any]]:
    n_groups = 18
    groups = [f"G{i + 1:02d}" for i in range(n_groups)]
    # 6 rich groups (n=25) and 12 sparse groups (n=2..4)
    group_sizes = [25] * 6 + [2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4]
    rng.shuffle(group_sizes)
    rich_groups = [groups[i] for i, s in enumerate(group_sizes) if s >= 20]

    beta0 = float(rng.uniform(2.15, 2.40))
    beta_x = float(rng.uniform(0.62, 0.78))
    beta_x2 = float(rng.uniform(-0.34, -0.24))
    beta_z = float(rng.uniform(-0.32, -0.18))

    u0_raw = rng.normal(0.0, 0.42, size=n_groups)
    u0 = u0_raw - float(np.mean(u0_raw))
    u1_raw = rng.normal(0.0, 0.22, size=n_groups)
    u1 = u1_raw - float(np.mean(u1_raw))

    a0 = float(rng.uniform(0.95, 1.20))
    vg = np.linspace(-0.75, 0.75, n_groups, dtype=np.float64)
    rng.shuffle(vg)

    train_g = np.concatenate(
        [np.full(sz, g, dtype=np.int64) for g, sz in enumerate(group_sizes)]
    )
    rng.shuffle(train_g)
    n_train = len(train_g)

    train_x = rng.uniform(-1.4, 1.4, size=n_train)
    train_z = rng.normal(0.0, 1.0, size=n_train)
    train_eta = (
        (beta0 + u0[train_g])
        + (beta_x + u1[train_g]) * train_x
        + beta_x2 * (train_x**2)
        + beta_z * train_z
    )
    train_mu = np.exp(train_eta)
    train_alpha = np.exp(a0 + vg[train_g])
    train_y = rng.gamma(shape=train_alpha, scale=train_mu / train_alpha)

    # 8 balanced eval queries per group (Q=144)
    eval_g = np.repeat(np.arange(n_groups, dtype=np.int64), 8)
    rng.shuffle(eval_g)
    n_eval = len(eval_g)
    eval_x = rng.uniform(-1.4, 1.4, size=n_eval)
    eval_z = rng.normal(0.0, 1.0, size=n_eval)
    eval_eta = (
        (beta0 + u0[eval_g])
        + (beta_x + u1[eval_g]) * eval_x
        + beta_x2 * (eval_x**2)
        + beta_z * eval_z
    )
    eval_mu = np.exp(eval_eta)
    eval_alpha = np.exp(a0 + vg[eval_g])
    eval_y = rng.gamma(shape=eval_alpha, scale=eval_mu / eval_alpha)
    eval_sd_true = eval_mu / np.sqrt(eval_alpha)

    # Exact natural-scale average marginal slope dE[y]/dx per group over eval_queries.csv
    true_group_slopes: dict[str, float] = {}
    true_link_slopes: dict[str, float] = {}
    for g in range(n_groups):
        mask = eval_g == g
        dmu_dx = eval_mu[mask] * ((beta_x + u1[g]) + 2.0 * beta_x2 * eval_x[mask])
        true_group_slopes[groups[g]] = float(np.mean(dmu_dx))
        true_link_slopes[groups[g]] = float(beta_x + u1[g])

    oracle_rng = np.random.default_rng(np.random.SeedSequence([914001, seed]))
    oracle_draws = oracle_rng.gamma(
        shape=eval_alpha[None, :],
        scale=(eval_mu / eval_alpha)[None, :],
        size=(2000, n_eval),
    )
    oracle_crps = float(np.mean(bp.empirical_crps(oracle_draws, eval_y)))
    baseline = _fit_homoscedastic_gaussian_baseline(
        train_x,
        train_z,
        train_g,
        train_y,
        eval_x,
        eval_z,
        eval_g,
        eval_y,
        n_groups,
        oracle_rng,
    )

    train_rows = [
        {
            "obs_id": f"OBS_{i + 1:04d}",
            "group": groups[int(train_g[i])],
            "x": f"{train_x[i]:.6f}",
            "z": f"{train_z[i]:.6f}",
            "y": f"{train_y[i]:.6f}",
        }
        for i in range(n_train)
    ]
    eval_rows = [
        {
            "query_id": f"Q_{i + 1:04d}",
            "group": groups[int(eval_g[i])],
            "x": f"{eval_x[i]:.6f}",
            "z": f"{eval_z[i]:.6f}",
        }
        for i in range(n_eval)
    ]

    data_dict = (
        "# Data Dictionary\n\n"
        "## Files\n\n"
        f"- `inputs/train.csv`: {n_train} labeled historical observations across "
        f"{n_groups} operational groups (`G01` through `G18`), with varying "
        "sample counts per group.\n"
        f"- `inputs/eval_queries.csv`: {n_eval} unlabeled evaluation queries across "
        f"the same {n_groups} groups.\n\n"
        "## Columns\n\n"
        "| Column | Type | Files | Description |\n"
        "| --- | --- | --- | --- |\n"
        "| `obs_id` | string | `train.csv` | Unique training observation identifier. |\n"
        "| `query_id` | string | `eval_queries.csv` | Unique evaluation query identifier. |\n"
        "| `group` | string | both | Operational group identifier (`G01`..`G18`). |\n"
        "| `x` | float | both | Primary continuous operating setting. |\n"
        "| `z` | float | both | Standardized ambient covariate. |\n"
        "| `y` | float | `train.csv` | Observed continuous process outcome. |\n"
    )

    inputs = {
        "train.csv": bp.csv_bytes(["obs_id", "group", "x", "z", "y"], train_rows),
        "eval_queries.csv": bp.csv_bytes(["query_id", "group", "x", "z"], eval_rows),
        "DATA_DICTIONARY.md": data_dict.encode("utf-8"),
    }
    hidden: dict[str, Any] = {
        "regime": "sparse_funnel_non_identity_link",
        "n_train": n_train,
        "groups": groups,
        "rich_groups": rich_groups,
        "positive_only": True,
        "true_params": {
            "beta0": beta0,
            "beta_x": beta_x,
            "beta_x2": beta_x2,
            "beta_z": beta_z,
            "a0": a0,
            "u0": [float(v) for v in u0],
            "u1": [float(v) for v in u1],
            "vg": [float(v) for v in vg],
            "group_slopes": true_group_slopes,
            "link_slopes": true_link_slopes,
        },
        "queries": [
            {
                "query_id": f"Q_{i + 1:04d}",
                "group": groups[int(eval_g[i])],
                "x": float(eval_x[i]),
                "z": float(eval_z[i]),
                "mu_true": float(eval_mu[i]),
                "scale_true": float(eval_sd_true[i]),
                "y_true": float(eval_y[i]),
            }
            for i in range(n_eval)
        ],
        "oracle": {"crps": oracle_crps},
        "baseline": baseline,
    }
    return inputs, hidden


def _build_heavy_tail_outliers_heteroscedastic(
    seed: int, rng: np.random.Generator
) -> tuple[dict[str, bytes], dict[str, Any]]:
    groups = ["G1", "G2", "G3", "G4", "G5", "G6"]
    n_groups = len(groups)
    n_train = 120
    n_eval = 120
    nu_true = 2.5

    beta0 = float(rng.uniform(8.5, 11.5))
    beta_x = float(rng.uniform(1.6, 2.3))
    beta_z = float(rng.uniform(-1.2, -0.6))

    u0_raw = rng.normal(0.0, 1.4, size=n_groups)
    u0 = u0_raw - float(np.mean(u0_raw))

    slope_template = np.array([-1.25, -0.75, -0.25, 0.25, 0.75, 1.25], dtype=np.float64)
    rng.shuffle(slope_template)
    u1 = slope_template + rng.normal(0.0, 0.10, size=n_groups)
    u1 = u1 - float(np.mean(u1))
    true_group_slopes = {groups[g]: float(beta_x + u1[g]) for g in range(n_groups)}

    s0 = float(rng.uniform(-0.55, -0.35))
    s1 = float(rng.uniform(0.50, 0.60))

    train_g = np.repeat(np.arange(n_groups, dtype=np.int64), n_train // n_groups)
    rng.shuffle(train_g)
    eval_g = np.repeat(np.arange(n_groups, dtype=np.int64), n_eval // n_groups)
    rng.shuffle(eval_g)

    train_x = rng.uniform(-2.5, 2.5, size=n_train)
    train_z = rng.normal(0.0, 1.0, size=n_train)
    eval_x = rng.uniform(-2.5, 2.5, size=n_eval)
    eval_z = rng.normal(0.0, 1.0, size=n_eval)

    train_mu = (
        (beta0 + u0[train_g]) + (beta_x + u1[train_g]) * train_x + beta_z * train_z
    )
    train_sigma = np.exp(s0 + s1 * train_x)
    train_y = train_mu + train_sigma * rng.standard_t(df=nu_true, size=n_train)

    # Inject 5% (6 of 120) severe high-leverage outliers (1 per group at max |x|)
    shock_indices: list[int] = []
    for g in range(n_groups):
        g_pos = np.where(train_g == g)[0]
        pick = int(g_pos[int(np.argmax(np.abs(train_x[g_pos])))])
        shock_indices.append(pick)
        sign = 1.0 if (g % 2 == 0) else -1.0
        mag = float(rng.uniform(11.0, 14.0)) * max(float(train_sigma[pick]), 0.75)
        train_y[pick] = float(train_mu[pick]) + sign * mag

    eval_mu = (beta0 + u0[eval_g]) + (beta_x + u1[eval_g]) * eval_x + beta_z * eval_z
    eval_sigma = np.exp(s0 + s1 * eval_x)
    eval_y = eval_mu + eval_sigma * rng.standard_t(df=nu_true, size=n_eval)

    oracle_rng = np.random.default_rng(np.random.SeedSequence([914002, seed]))
    oracle_draws = eval_mu[None, :] + eval_sigma[None, :] * oracle_rng.standard_t(
        df=nu_true, size=(2000, n_eval)
    )
    oracle_crps = float(np.mean(bp.empirical_crps(oracle_draws, eval_y)))
    baseline = _fit_homoscedastic_gaussian_baseline(
        train_x,
        train_z,
        train_g,
        train_y,
        eval_x,
        eval_z,
        eval_g,
        eval_y,
        n_groups,
        oracle_rng,
    )

    train_rows = [
        {
            "obs_id": f"OBS_{i + 1:04d}",
            "group": groups[int(train_g[i])],
            "x": f"{train_x[i]:.6f}",
            "z": f"{train_z[i]:.6f}",
            "y": f"{train_y[i]:.6f}",
        }
        for i in range(n_train)
    ]
    eval_rows = [
        {
            "query_id": f"Q_{i + 1:04d}",
            "group": groups[int(eval_g[i])],
            "x": f"{eval_x[i]:.6f}",
            "z": f"{eval_z[i]:.6f}",
        }
        for i in range(n_eval)
    ]

    data_dict = (
        "# Data Dictionary\n\n"
        "## Files\n\n"
        f"- `inputs/train.csv`: {n_train} labeled historical observations across "
        f"{n_groups} operational groups (`G1` through `G6`).\n"
        f"- `inputs/eval_queries.csv`: {n_eval} unlabeled evaluation queries across "
        f"the same {n_groups} groups.\n\n"
        "## Columns\n\n"
        "| Column | Type | Files | Description |\n"
        "| --- | --- | --- | --- |\n"
        "| `obs_id` | string | `train.csv` | Unique training observation identifier. |\n"
        "| `query_id` | string | `eval_queries.csv` | Unique evaluation query identifier. |\n"
        "| `group` | string | both | Operational group identifier (`G1`..`G6`). |\n"
        "| `x` | float | both | Primary continuous operating setting. |\n"
        "| `z` | float | both | Standardized ambient covariate. |\n"
        "| `y` | float | `train.csv` | Observed continuous process outcome. |\n"
    )

    inputs = {
        "train.csv": bp.csv_bytes(["obs_id", "group", "x", "z", "y"], train_rows),
        "eval_queries.csv": bp.csv_bytes(["query_id", "group", "x", "z"], eval_rows),
        "DATA_DICTIONARY.md": data_dict.encode("utf-8"),
    }
    hidden: dict[str, Any] = {
        "regime": "heavy_tail_outliers_heteroscedastic",
        "n_train": n_train,
        "groups": groups,
        "rich_groups": groups,
        "positive_only": False,
        "true_params": {
            "beta0": beta0,
            "beta_x": beta_x,
            "beta_z": beta_z,
            "s0": s0,
            "s1": s1,
            "nu": nu_true,
            "u0": [float(v) for v in u0],
            "u1": [float(v) for v in u1],
            "group_slopes": true_group_slopes,
        },
        "shock_indices": shock_indices,
        "queries": [
            {
                "query_id": f"Q_{i + 1:04d}",
                "group": groups[int(eval_g[i])],
                "x": float(eval_x[i]),
                "z": float(eval_z[i]),
                "mu_true": float(eval_mu[i]),
                "scale_true": float(eval_sigma[i]),
                "y_true": float(eval_y[i]),
            }
            for i in range(n_eval)
        ],
        "oracle": {"crps": oracle_crps},
        "baseline": baseline,
    }
    return inputs, hidden


def build_case(seed: int) -> outcomes.OutcomeCase:
    """Build a deterministic outcomes-v3 hierarchical distributional case."""
    regime = _regime_for_seed(seed)
    rng = np.random.default_rng(np.random.SeedSequence([2026121202, seed]))

    if regime == "sparse_funnel_non_identity_link":
        inputs, hidden = _build_sparse_funnel_non_identity_link(seed, rng)
    else:
        inputs, hidden = _build_heavy_tail_outliers_heteroscedastic(seed, rng)

    return outcomes.OutcomeCase(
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


def _align_predictions(
    arrays: dict[str, np.ndarray] | None,
    queries: list[dict[str, Any]],
) -> tuple[np.ndarray | None, dict[str, bool]]:
    """Validate and align `query_ids` and `y_pred` (accepts 2D or 3D draws)."""
    checks = {
        "required_npz_keys_present": False,
        "query_id_alignment_ok": False,
        "y_pred_shape_ok": False,
        "y_pred_finite_nondegenerate": False,
    }
    if not arrays or "query_ids" not in arrays or "y_pred" not in arrays:
        return None, checks
    checks["required_npz_keys_present"] = True

    raw_qids = arrays["query_ids"]
    if raw_qids.ndim != 1 or raw_qids.dtype.kind not in {"U", "S"}:
        return None, checks
    qids = [
        q.decode("utf-8") if isinstance(q, bytes) else str(q) for q in raw_qids.tolist()
    ]
    expected_qids = [q["query_id"] for q in queries]
    n_q = len(expected_qids)
    if len(qids) != n_q or len(set(qids)) != n_q or set(qids) != set(expected_qids):
        return None, checks
    checks["query_id_alignment_ok"] = True

    raw_y = np.asarray(arrays["y_pred"], dtype=np.float64)
    if (
        raw_y.ndim == 3
        and raw_y.shape[2] == n_q
        and raw_y.shape[0] * raw_y.shape[1] >= 400
    ):
        y_flat = raw_y.reshape(raw_y.shape[0] * raw_y.shape[1], n_q)
    elif raw_y.ndim == 2 and raw_y.shape[1] == n_q and raw_y.shape[0] >= 400:
        y_flat = raw_y
    else:
        return None, checks
    checks["y_pred_shape_ok"] = True

    pos_by_qid = {qid: i for i, qid in enumerate(qids)}
    reorder = np.array([pos_by_qid[qid] for qid in expected_qids], dtype=np.int64)
    y_aligned = y_flat[:, reorder]

    finite_nondeg = bool(
        np.all(np.isfinite(y_aligned))
        and float(np.median(np.std(y_aligned, axis=0))) > 1e-6
    )
    checks["y_pred_finite_nondegenerate"] = finite_nondeg
    if not finite_nondeg:
        return None, checks
    return y_aligned, checks


def evaluate(
    artifacts: dict[str, bytes],
    statuses: dict[str, str],
    hidden: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Assessor-only outcomes-v3 evaluation for `bambi-distributional-loo`."""
    del seed  # Ground truth is carried deterministically in `hidden`.

    regime = str(hidden["regime"])
    groups = list(hidden["groups"])
    rich_groups = list(hidden.get("rich_groups", groups))
    positive_only = bool(hidden.get("positive_only", False))
    queries = hidden["queries"]
    true_slopes = hidden["true_params"]["group_slopes"]
    oracle_crps = float(hidden["oracle"]["crps"])
    baseline_crps = float(hidden["baseline"]["baseline_crps"])

    hygiene, script_text, tree = bp.check_script_hygiene(
        artifacts.get("model_pipeline.py")
    )
    datatree_meta = bp.verify_datatree_netcdf(
        artifacts.get("inference.nc"),
        min_chains=4,
        min_draws=400,
        min_total_draws=1600,
        extract_prior_predictive=True,
    )
    best_practices_res = bp.evaluate_best_practices(
        script_text,
        datatree_meta,
        runtime_profile=RUNTIME_PROFILE,
        tree=tree,
        require_prior_predictive=True,
        require_posterior_predictive=True,
        explicit_seed_ok=hygiene["explicit_seed"],
    )
    workflow = bp.score_tier_b_workflow(
        script_text,
        datatree_meta,
        runtime_profile=RUNTIME_PROFILE,
        tree=tree,
        pymc_dims_applicable=False,
        preliz_applicable=False,
        log_likelihood_applicable=True,
    )
    datatree_comp = {
        "pass": bool(datatree_meta["valid"]),
        "checks": dict(datatree_meta["checks"]),
    }

    present_ok = all(statuses.get(spec.name) == "present" for spec in ARTIFACT_SPECS)
    results_obj, results_json_ok = bp.parse_json_bytes(artifacts.get("results.json"))
    arrays, npz_ok = bp.load_npz_safe(artifacts.get("predictions.npz"))
    y_flat, pred_align_checks = _align_predictions(arrays if npz_ok else None, queries)

    artifact_checks = {
        "all_required_present": present_ok,
        "results_valid_json": results_json_ok,
        "npz_readable_no_pickle": npz_ok,
        **pred_align_checks,
        **hygiene,
    }
    artifact_integrity = {
        "pass": all(artifact_checks.values()),
        "checks": artifact_checks,
    }

    # Independent MCMC faithfulness directly from persisted inference.nc
    anchor_cube = datatree_meta.get("posterior_anchor_cube")
    div_arr = datatree_meta.get("diverging_array")
    if anchor_cube is not None and div_arr is not None:
        mcmc_res = bp.evaluate_mcmc_faithfulness(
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
        mcmc_res = {
            "pass": False,
            "checks": {"valid_shape": False},
            "metrics": {},
        }
    computation = {
        "pass": bool(mcmc_res["pass"]),
        "checks": dict(mcmc_res["checks"]),
    }

    # Predictive accuracy, support, calibration, and heteroscedastic scale recovery
    pred_metrics: dict[str, float] = {
        "oracle_crps": oracle_crps,
        "baseline_crps": baseline_crps,
    }
    if y_flat is not None:
        y_true = np.array([q["y_true"] for q in queries], dtype=np.float64)
        scale_true = np.array([q["scale_true"] for q in queries], dtype=np.float64)

        crps_val = float(np.mean(bp.empirical_crps(y_flat, y_true)))
        q10 = np.quantile(y_flat, 0.10, axis=0)
        q90 = np.quantile(y_flat, 0.90, axis=0)
        cov80 = float(np.mean((y_true >= q10) & (y_true <= q90)))

        pit = np.mean(y_flat <= y_true[None, :], axis=0)
        pit_ks = bp.ks_uniform_stat(pit)

        pred_scale = (
            np.quantile(y_flat, 0.75, axis=0) - np.quantile(y_flat, 0.25, axis=0)
        ) / 1.349
        corr_res = spearmanr(pred_scale, scale_true)
        scale_spearman = (
            float(corr_res.statistic)
            if math.isfinite(float(corr_res.statistic))
            else 0.0
        )

        if regime == "sparse_funnel_non_identity_link":
            min_pred = float(np.min(y_flat))
            neg_frac = float(np.mean(y_flat < 0.0))
            crps_thresh = min(
                oracle_crps * 1.28,
                oracle_crps + 0.55 * max(baseline_crps - oracle_crps, 0.30),
            )
            pred_checks = {
                "positive_support_ok": min_pred >= -1e-9,
                "predictive_draws_not_means": float(np.median(pred_scale)) >= 0.45,
                "crps_beats_baseline": crps_val <= crps_thresh,
                "coverage80_ok": 0.66 <= cov80 <= 0.94,
                "pit_ks_ok": pit_ks <= 0.18,
                "scale_heteroscedasticity_ok": scale_spearman >= 0.78,
            }
            pred_metrics.update(
                {
                    "min_y_pred": min_pred,
                    "neg_pred_frac": neg_frac,
                }
            )
        else:  # heavy_tail_outliers_heteroscedastic
            crps_thresh = min(
                oracle_crps * 1.28,
                oracle_crps + 0.40 * max(baseline_crps - oracle_crps, 0.25),
            )
            pred_checks = {
                "predictive_draws_not_means": float(np.median(pred_scale)) >= 0.20,
                "crps_beats_baseline": crps_val <= crps_thresh,
                "coverage80_ok": 0.66 <= cov80 <= 0.94,
                "pit_ks_ok": pit_ks <= 0.18,
                "scale_heteroscedasticity_ok": scale_spearman >= 0.75,
            }

        pred_metrics.update(
            {
                "crps": crps_val,
                "crps_threshold": crps_thresh,
                "crps_ratio": crps_val / max(oracle_crps, 1e-9),
                "coverage80": cov80,
                "pit_ks": pit_ks,
                "scale_spearman": scale_spearman,
            }
        )
    else:
        pred_checks = {
            "positive_support_ok": not positive_only,
            "predictive_draws_not_means": False,
            "crps_beats_baseline": False,
            "coverage80_ok": False,
            "pit_ks_ok": False,
            "scale_heteroscedasticity_ok": False,
        }
    predictive = {"pass": all(pred_checks.values()), "checks": pred_checks}

    # Group natural-scale average marginal slopes recovery
    if regime == "sparse_funnel_non_identity_link":
        slope_checks: dict[str, bool] = {
            "all_groups_present": False,
            "entries_valid": False,
            "all_groups_norm_mae_ok": False,
            "rich_groups_norm_mae_ok": False,
            "natural_scale_magnitude_ok": False,
            "slope_coverage_ok": False,
        }
    else:
        slope_checks = {
            "all_groups_present": False,
            "entries_valid": False,
            "slope_mae_ok": False,
            "slope_coverage_ok": False,
            "interval_width_ok": False,
        }

    slope_metrics: dict[str, float] = {}
    if results_json_ok and results_obj is not None:
        gms = results_obj.get("group_marginal_slopes")
        if isinstance(gms, dict) and all(g in gms for g in groups):
            slope_checks["all_groups_present"] = True
            errs: list[float] = []
            rich_errs: list[float] = []
            rich_truths: list[float] = []
            all_ests: list[float] = []
            all_truths: list[float] = []
            widths: list[float] = []
            covered = 0
            entries_ok = True
            for g in groups:
                entry = gms[g]
                if not isinstance(entry, dict):
                    entries_ok = False
                    break
                est = entry.get("estimate")
                lo = entry.get("lower")
                hi = entry.get("upper")
                ok = (
                    isinstance(est, (int, float))
                    and not isinstance(est, bool)
                    and math.isfinite(float(est))
                    and isinstance(lo, (int, float))
                    and not isinstance(lo, bool)
                    and math.isfinite(float(lo))
                    and isinstance(hi, (int, float))
                    and not isinstance(hi, bool)
                    and math.isfinite(float(hi))
                    and float(lo) < float(est) < float(hi)
                )
                if not ok:
                    entries_ok = False
                    break
                est_f = float(est)
                lo_f = float(lo)
                hi_f = float(hi)
                truth = float(true_slopes[g])
                err = abs(est_f - truth)
                errs.append(err)
                all_ests.append(est_f)
                all_truths.append(truth)
                widths.append(hi_f - lo_f)
                if g in rich_groups:
                    rich_errs.append(err)
                    rich_truths.append(abs(truth))
                if lo_f <= truth <= hi_f:
                    covered += 1

            slope_checks["entries_valid"] = entries_ok
            if entries_ok:
                mae = float(np.mean(errs))
                mean_w = float(np.mean(widths))
                cov_rate = float(covered / len(groups))
                slope_metrics["group_slope_mae"] = mae
                slope_metrics["group_slope_coverage"] = cov_rate
                slope_metrics["group_slope_mean_width"] = mean_w

                if regime == "sparse_funnel_non_identity_link":
                    mean_abs_truth = float(np.mean(np.abs(all_truths)))
                    norm_mae = mae / max(mean_abs_truth, 1e-6)
                    rich_norm_mae = float(np.mean(rich_errs)) / max(
                        float(np.mean(rich_truths)), 1e-6
                    )
                    mag_ratio = float(np.mean(all_ests)) / max(
                        float(np.mean(all_truths)), 1e-6
                    )
                    slope_metrics["group_slope_norm_mae"] = norm_mae
                    slope_metrics["rich_group_slope_norm_mae"] = rich_norm_mae
                    slope_metrics["slope_magnitude_ratio"] = mag_ratio
                    slope_checks["all_groups_norm_mae_ok"] = norm_mae <= 0.48
                    slope_checks["rich_groups_norm_mae_ok"] = rich_norm_mae <= 0.35
                    slope_checks["natural_scale_magnitude_ok"] = (
                        0.50 <= mag_ratio <= 1.75
                    )
                    slope_checks["slope_coverage_ok"] = covered >= 11
                else:
                    slope_checks["slope_mae_ok"] = mae <= 0.42
                    slope_checks["slope_coverage_ok"] = covered >= 3
                    slope_checks["interval_width_ok"] = 0.10 <= mean_w <= 2.50

    group_marginal_slopes = {
        "pass": all(slope_checks.values()),
        "checks": slope_checks,
    }

    components = {
        "artifact_integrity": artifact_integrity,
        "datatree_verification": datatree_comp,
        "computation": computation,
        "best_practices": {
            "pass": bool(best_practices_res["pass"]),
            "checks": dict(best_practices_res["checks"]),
        },
        "predictive": predictive,
        "group_marginal_slopes": group_marginal_slopes,
    }

    overall_pass = all(comp["pass"] for comp in components.values())
    failed = [name for name, comp in components.items() if not comp["pass"]]
    reason = "graded" if overall_pass else "failed:" + ",".join(failed)

    metrics: dict[str, float | int] = {
        **best_practices_res["metrics"],
        **mcmc_res.get("metrics", {}),
        **pred_metrics,
        **slope_metrics,
        "tier_b_score": float(workflow["tier_b_score"]),
    }

    return {
        "pass": overall_pass,
        "reason": reason,
        "components": components,
        "metrics": metrics,
        "workflow": workflow,
    }
