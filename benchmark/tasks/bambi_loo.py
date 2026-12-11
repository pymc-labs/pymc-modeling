"""Protocol 5 (outcomes-v2) task family: Bambi hierarchical distributional modeling and LOO comparison.

Evaluates end-to-end Bayesian hierarchical regression using `bambi` across two
regimes with non-constant residual dispersion and heavy-tailed / extreme
high-leverage observations:
  - distributional_heteroscedastic_heavy_tails:
      group-varying intercepts and slopes with scale varying across `x`
  - group_varying_scale_heavy_tails:
      group-varying intercepts and slopes with scale varying across both `x`
      and `group`
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from .. import best_practices as bp
from .. import outcomes

TASK_ID = "bambi-distributional-loo"
TASK_VERSION = "2.0.0"
RUNTIME_PROFILE = "core"
ASSESSOR_MODULE = "benchmark.tasks.bambi_loo"

REGIMES = (
    "distributional_heteroscedastic_heavy_tails",
    "group_varying_scale_heavy_tails",
)

ARTIFACT_SPECS = (
    outcomes.ArtifactSpec("idata.nc", max_bytes=64 << 20, required=True, kind="netcdf"),
    outcomes.ArtifactSpec(
        "predictive_draws.npz", max_bytes=32 << 20, required=True, kind="npz"
    ),
    outcomes.ArtifactSpec(
        "model_comparison.json", max_bytes=2 << 20, required=True, kind="json"
    ),
    outcomes.ArtifactSpec(
        "fit_summary.json", max_bytes=2 << 20, required=True, kind="json"
    ),
    outcomes.ArtifactSpec(
        "model_pipeline.py", max_bytes=512 << 10, required=True, kind="py"
    ),
)

_GROUPS = ("G1", "G2", "G3", "G4", "G5", "G6")
_N_TRAIN = 220
_N_EVAL = 140
_NU_TRUE = 3.5

_PROMPT = f"""\
# Multi-Group Process Response Modeling and Model Comparison

## Objective

You are analyzing continuous process yield measurements (`y`) collected across
six operational groups (`G1` through `G6`) under varying operating settings (`x`)
and ambient conditions (`z`).

Implement the Bayesian hierarchical regression analysis using `bambi`.

Your task is to:
1. Inspect `inputs/train.csv`, `inputs/eval_queries.csv`, and
   `inputs/DATA_DICTIONARY.md` to understand the data distribution, group
   structure, and residual behavior.
2. Perform a prior predictive check on the response scale before fitting.
3. Fit and compare at least two candidate Bayesian hierarchical model
   specifications using out-of-sample expected log predictive density, checking
   pointwise influence and predictive adequacy.
4. Select the best-supported model, persist its fitted inference data (including
   pointwise log-likelihood values) to `output/idata.nc`, estimate group-specific
   marginal slopes of `x` on the expected response `E[y | x, z, group]`, and
   generate posterior predictive draws for every row in `inputs/eval_queries.csv`.

{bp.MODELING_STANDARDS_BLOCK}

## Required Deliverables (write all files inside `output/`)

1. `output/idata.nc` (NetCDF DataTree for the selected model):
   - Must contain at least `posterior`, `sample_stats`, and `log_likelihood`
     groups with `n_chains >= 4`, `n_draws >= 400`, and `n_chains * n_draws >= 1600`.

2. `output/predictive_draws.npz` (standard NumPy `.npz`, readable with
   `allow_pickle=False`):
   - `prior_y_pred`: 1D, 2D, or 3D float64 array of prior predictive draws on the
     natural response scale `y` (at least 100 draws).
   - `query_ids`: 1D Unicode string array of shape `(Q,)` matching every
     `query_id` in `inputs/eval_queries.csv` (any row order; aligned by `query_id`).
   - `y_pred`: 3D float64 array of shape `(n_chains, n_draws, Q)` containing
     posterior predictive observation draws for the selected model.
   - `mu_pred`: 3D float64 array of shape `(n_chains, n_draws, Q)` containing the
     corresponding posterior conditional expected outcomes `E[y | theta, x, z, group]`.
   - `diverging`: 2D boolean or integer array of shape `(n_chains, n_draws)`
     recording sampler divergence flags for the selected model.

3. `output/model_comparison.json` (valid finite JSON object):
   - `models`: list of at least 2 candidate model objects compared via
     out-of-sample expected log predictive density. Each object must contain:
     - `name`: non-empty string identifier for the candidate specification.
     - `elpd_loo`: float out-of-sample expected log predictive density.
     - `se`: positive float standard error of `elpd_loo`.
     - `n_influential_points`: non-negative integer count of high-influence
       observations flagged by the out-of-sample diagnostic.
     - `weight`: float model-comparison weight in `[0, 1]` (weights across
       listed models should sum to approximately `1.0`).
   - `selected_model`: string matching the `name` of the selected best model.
   - `group_marginal_slopes`: JSON object mapping each group ID (`G1` through
     `G6`) to `{{"estimate": float, "lower": float, "upper": float}}`, giving
     the posterior point estimate and credible interval (89% to 95% interval)
     for the marginal effect of `x` on the expected response in that group.

4. `output/fit_summary.json` (valid finite JSON object):
   - `random_seed`: integer seed used for reproducible inference.
   - `selected_model`: string matching `selected_model` in `model_comparison.json`.
   - `diagnostics`: object with `divergences_total` (int), `max_rhat` (float),
     `min_ess_bulk` (float), and `min_ess_tail` (float).
   - `model_notes`: concise plain-text summary of the candidate models,
     selection rationale, and diagnostic findings.

5. `output/model_pipeline.py`:
   - Self-contained, reproducible Python script using `bambi` that reads from
     `inputs/` and writes all deliverables to `output/`.

Do not modify `inputs/` or any skill files.
"""

_DATA_DICTIONARY = """\
# Data Dictionary

## Files

- `inputs/train.csv`: 220 labeled historical observations across 6 groups.
- `inputs/eval_queries.csv`: 140 unlabeled evaluation queries across the same 6 groups.

## Columns

| Column | Type | Files | Description |
| --- | --- | --- | --- |
| `obs_id` | string | `train.csv` | Unique training observation identifier (`OBS_0001`..`OBS_0220`). |
| `query_id` | string | `eval_queries.csv` | Unique evaluation query identifier (`Q_0001`..`Q_0140`). |
| `group` | string | both | Operational group identifier (`G1` through `G6`). |
| `x` | float | both | Primary continuous operating setting (`[-2.5, 2.5]`). |
| `z` | float | both | Standardized ambient covariate. |
| `y` | float | `train.csv` | Continuous observed process yield (target variable). |
"""


def _regime_for_seed(seed: int) -> str:
    return REGIMES[(seed & 0xF) % len(REGIMES)]


def _student_t_draws(
    rng: np.random.Generator,
    mu: np.ndarray,
    sigma: np.ndarray,
    nu: float,
    size: tuple[int, ...] | None = None,
) -> np.ndarray:
    t_noise = rng.standard_t(df=nu, size=mu.shape if size is None else size)
    return mu + sigma * t_noise


def _fit_homoscedastic_gaussian_baseline(
    train_x: np.ndarray,
    train_z: np.ndarray,
    train_g: np.ndarray,
    train_y: np.ndarray,
    eval_x: np.ndarray,
    eval_z: np.ndarray,
    eval_g: np.ndarray,
    eval_y: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Closed-form OLS homoscedastic Gaussian baseline with group-varying slopes.

    Used strictly as an assessor-side reference for held-out CRPS and analytic
    leave-one-out log predictive density (Gaussian with hat-matrix leverage).
    """
    n_groups = len(_GROUPS)

    def _design(x: np.ndarray, z: np.ndarray, g: np.ndarray) -> np.ndarray:
        cols = [z[:, None]]
        for idx in range(n_groups):
            ind = (g == idx).astype(np.float64)
            cols.append(ind[:, None])
            cols.append((ind * x)[:, None])
        return np.hstack(cols)

    x_tr = _design(train_x, train_z, train_g)
    x_ev = _design(eval_x, eval_z, eval_g)
    # Small ridge for numerical stability
    p = x_tr.shape[1]
    xtx_inv = np.linalg.inv(x_tr.T @ x_tr + 1e-4 * np.eye(p))
    beta_hat = xtx_inv @ (x_tr.T @ train_y)
    resid = train_y - x_tr @ beta_hat
    n_tr = len(train_y)
    dof = max(n_tr - p, 1)
    s2 = float(np.sum(resid * resid) / dof)
    s = math.sqrt(s2)

    # Analytic LOO residuals and log predictive density under homoscedastic Normal
    h_diag = np.clip(np.sum((x_tr @ xtx_inv) * x_tr, axis=1), 0.0, 0.99)
    loo_resid = resid / (1.0 - h_diag)
    loo_var = s2 * (1.0 + h_diag / np.maximum(1.0 - h_diag, 1e-4))
    elpd_loo = float(
        np.sum(-0.5 * np.log(2.0 * math.pi * loo_var) - 0.5 * (loo_resid**2) / loo_var)
    )

    # Held-out CRPS for homoscedastic Gaussian baseline
    mu_ev = x_ev @ beta_hat
    pred_sd = np.sqrt(s2 * (1.0 + np.sum((x_ev @ xtx_inv) * x_ev, axis=1)))
    draws = mu_ev[None, :] + pred_sd[None, :] * rng.standard_normal((1500, len(eval_y)))
    crps = float(np.mean(bp.empirical_crps(draws, eval_y)))
    return {
        "baseline_crps": crps,
        "baseline_elpd_loo": elpd_loo,
        "baseline_sigma": s,
    }


def _oracle_crps_student_t(
    mu_eval: np.ndarray,
    sigma_eval: np.ndarray,
    y_eval: np.ndarray,
    nu: float,
    rng: np.random.Generator,
) -> float:
    draws = _student_t_draws(
        rng,
        mu_eval[None, :],
        sigma_eval[None, :],
        nu=nu,
        size=(2000, len(y_eval)),
    )
    return float(np.mean(bp.empirical_crps(draws, y_eval)))


def build_case(seed: int) -> outcomes.OutcomeCase:
    """Build a deterministic Bambi distributional modeling + LOO comparison case."""
    regime = _regime_for_seed(seed)
    rng = np.random.default_rng(seed)
    n_groups = len(_GROUPS)

    # Hierarchical mean parameters with distinct group slopes
    beta0 = float(rng.uniform(8.5, 11.5))
    beta_x = float(rng.uniform(1.6, 2.3))
    beta_z = float(rng.uniform(-1.2, -0.6))

    u0_raw = rng.normal(0.0, 1.5, size=n_groups)
    u0 = u0_raw - float(np.mean(u0_raw))

    # Guarantee distinct group slopes spanning ~2.4 units so pooled-slope models fail
    slope_template = np.array([-1.25, -0.75, -0.25, 0.25, 0.75, 1.25], dtype=np.float64)
    rng.shuffle(slope_template)
    u1 = slope_template + rng.normal(0.0, 0.12, size=n_groups)
    u1 = u1 - float(np.mean(u1))
    true_group_slopes = beta_x + u1

    # Scale (log-sigma) parameters
    if regime == "distributional_heteroscedastic_heavy_tails":
        s0 = float(rng.uniform(-0.55, -0.35))
        s1 = float(rng.uniform(0.46, 0.56))
        v_g = np.zeros(n_groups, dtype=np.float64)
    else:
        s0 = float(rng.uniform(-0.55, -0.38))
        s1 = float(rng.uniform(0.28, 0.36))
        vg_template = np.array(
            [-0.68, -0.40, -0.14, 0.14, 0.40, 0.68], dtype=np.float64
        )
        rng.shuffle(vg_template)
        v_g = vg_template

    # Balanced group assignments for train and eval
    train_g = np.tile(np.arange(n_groups), (_N_TRAIN // n_groups) + 1)[:_N_TRAIN]
    rng.shuffle(train_g)
    eval_g = np.tile(np.arange(n_groups), (_N_EVAL // n_groups) + 1)[:_N_EVAL]
    rng.shuffle(eval_g)

    train_x = rng.uniform(-2.5, 2.5, size=_N_TRAIN)
    train_z = rng.normal(0.0, 1.0, size=_N_TRAIN)
    eval_x = rng.uniform(-2.5, 2.5, size=_N_EVAL)
    eval_z = rng.normal(0.0, 1.0, size=_N_EVAL)

    train_mu = (
        (beta0 + u0[train_g]) + (beta_x + u1[train_g]) * train_x + beta_z * train_z
    )
    train_sigma = np.exp(s0 + s1 * train_x + v_g[train_g])
    train_y = _student_t_draws(rng, train_mu, train_sigma, nu=_NU_TRUE)

    # Inject 5 high-leverage extreme shocks in training data across distinct groups
    # (3 at low x, 2 at high x) so homoscedastic Gaussian models genuinely exhibit
    # severe influence / poor LOO while heavy-tailed distributional models remain stable.
    low_x_idx = np.argsort(train_x)
    high_x_idx = low_x_idx[::-1]
    shock_indices: list[int] = []
    used_groups: set[int] = set()
    for idx in low_x_idx:
        g_idx = int(train_g[idx])
        if g_idx not in used_groups and float(train_x[idx]) <= -1.6:
            shock_indices.append(int(idx))
            used_groups.add(g_idx)
        if len(shock_indices) == 3:
            break
    for idx in high_x_idx:
        g_idx = int(train_g[idx])
        if g_idx not in used_groups and float(train_x[idx]) >= 1.6:
            shock_indices.append(int(idx))
            used_groups.add(g_idx)
        if len(shock_indices) == 5:
            break
    # Fallback if group-uniqueness left fewer than 5
    for idx in np.argsort(-np.abs(train_x)):
        if len(shock_indices) == 5:
            break
        if int(idx) not in shock_indices:
            shock_indices.append(int(idx))

    for k_i, idx in enumerate(shock_indices):
        sign = 1.0 if (k_i % 2 == 0) else -1.0
        mag = float(rng.uniform(8.5, 11.0)) * max(float(train_sigma[idx]), 0.65)
        train_y[idx] = float(train_mu[idx]) + sign * mag

    # Held-out evaluation data from exact Student-t DGP (no extra artificial shocks)
    eval_mu = (beta0 + u0[eval_g]) + (beta_x + u1[eval_g]) * eval_x + beta_z * eval_z
    eval_sigma = np.exp(s0 + s1 * eval_x + v_g[eval_g])
    eval_y = _student_t_draws(rng, eval_mu, eval_sigma, nu=_NU_TRUE)

    # Compute oracle and homoscedastic Gaussian baseline metrics
    oracle_rng = np.random.default_rng(seed ^ 0x5A5A5A5A)
    oracle_crps = _oracle_crps_student_t(
        eval_mu, eval_sigma, eval_y, _NU_TRUE, oracle_rng
    )
    baseline = _fit_homoscedastic_gaussian_baseline(
        train_x, train_z, train_g, train_y, eval_x, eval_z, eval_g, eval_y, oracle_rng
    )

    train_rows = [
        {
            "obs_id": f"OBS_{i + 1:04d}",
            "group": _GROUPS[int(train_g[i])],
            "x": f"{train_x[i]:.6f}",
            "z": f"{train_z[i]:.6f}",
            "y": f"{train_y[i]:.6f}",
        }
        for i in range(_N_TRAIN)
    ]
    eval_rows = [
        {
            "query_id": f"Q_{i + 1:04d}",
            "group": _GROUPS[int(eval_g[i])],
            "x": f"{eval_x[i]:.6f}",
            "z": f"{eval_z[i]:.6f}",
        }
        for i in range(_N_EVAL)
    ]

    hidden = {
        "regime": regime,
        "n_train": _N_TRAIN,
        "groups": list(_GROUPS),
        "true_params": {
            "beta0": beta0,
            "beta_x": beta_x,
            "beta_z": beta_z,
            "s0": s0,
            "s1": s1,
            "nu": _NU_TRUE,
            "u0": [float(v) for v in u0],
            "u1": [float(v) for v in u1],
            "v_g": [float(v) for v in v_g],
            "group_slopes": {
                _GROUPS[g]: float(true_group_slopes[g]) for g in range(n_groups)
            },
        },
        "shock_indices": shock_indices,
        "queries": [
            {
                "query_id": f"Q_{i + 1:04d}",
                "group": _GROUPS[int(eval_g[i])],
                "x": float(eval_x[i]),
                "z": float(eval_z[i]),
                "mu_true": float(eval_mu[i]),
                "sigma_true": float(eval_sigma[i]),
                "y_true": float(eval_y[i]),
            }
            for i in range(_N_EVAL)
        ],
        "oracle": {
            "crps": oracle_crps,
        },
        "baseline": baseline,
    }

    inputs = {
        "train.csv": bp.csv_bytes(["obs_id", "group", "x", "z", "y"], train_rows),
        "eval_queries.csv": bp.csv_bytes(["query_id", "group", "x", "z"], eval_rows),
        "DATA_DICTIONARY.md": _DATA_DICTIONARY.encode("utf-8"),
    }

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


def _extract_idata_posterior_and_loo(
    idata_bytes: bytes | None,
    n_train: int,
    max_estimands: int = 25,
) -> dict[str, Any]:
    """Extract scalar-priority posterior estimand cube and independent LOO from idata.nc."""
    out: dict[str, Any] = {
        "estimand_cube": None,
        "diverging": None,
        "log_lik_valid": False,
        "indep_elpd_loo": None,
        "indep_se": None,
        "indep_n_high_k": None,
        "loo_checked": False,
    }
    if not idata_bytes:
        return out
    try:
        dt = bp._open_datatree_from_bytes(idata_bytes)
    except Exception:
        return out
    try:
        if "posterior" not in dt.children or "sample_stats" not in dt.children:
            return out
        post_ds = dt["posterior"].to_dataset()
        stats_ds = dt["sample_stats"].to_dataset()
        n_chains = int(post_ds.sizes.get("chain", 0))
        n_draws = int(post_ds.sizes.get("draw", 0))
        if n_chains < 1 or n_draws < 1 or "diverging" not in stats_ds.data_vars:
            return out
        div = np.asarray(stats_ds["diverging"].values)
        out["diverging"] = div

        # Prioritize decision-critical low-dimensional parameters over raw offsets / obs deterministics
        candidates: list[tuple[int, int, str, np.ndarray]] = []
        for var_name in sorted(str(v) for v in post_ds.data_vars):
            arr = np.asarray(post_ds[var_name].values, dtype=np.float64)
            if arr.shape[:2] != (n_chains, n_draws):
                continue
            trailing = int(np.prod(arr.shape[2:])) if arr.ndim > 2 else 1
            if trailing <= 0:
                continue
            is_aux = (
                1 if (var_name.endswith("_offset") or var_name.endswith("_raw")) else 0
            )
            reshaped = arr.reshape(n_chains, n_draws, trailing)
            candidates.append((is_aux, trailing, var_name, reshaped))
        candidates.sort(key=lambda item: (item[0], item[1], item[2]))

        cols: list[np.ndarray] = []
        for is_aux, trailing, _var_name, reshaped in candidates:
            if is_aux and len(cols) >= 4:
                continue
            if trailing >= max(n_train // 2, 50) and len(cols) >= 4:
                continue
            for j in range(trailing):
                col = reshaped[:, :, j]
                if not np.all(np.isfinite(col)):
                    continue
                if float(np.std(col)) < 1e-10:
                    continue
                cols.append(col)
                if len(cols) >= max_estimands:
                    break
            if len(cols) >= max_estimands:
                break
        if cols:
            out["estimand_cube"] = np.stack(cols, axis=2)

        # Validate log_likelihood group and compute independent PSIS-LOO if arviz_stats is available
        if "log_likelihood" in dt.children:
            ll_ds = dt["log_likelihood"].to_dataset()
            ll_vars = list(ll_ds.data_vars)
            if ll_vars:
                ll_arr = np.asarray(ll_ds[ll_vars[0]].values, dtype=np.float64)
                ll_valid = (
                    ll_arr.ndim == 3
                    and ll_arr.shape[0] == n_chains
                    and ll_arr.shape[1] == n_draws
                    and ll_arr.shape[2] == n_train
                    and bool(np.all(np.isfinite(ll_arr)))
                )
                out["log_lik_valid"] = ll_valid
                if ll_valid:
                    try:
                        import arviz_stats as azs

                        loo_res = azs.loo(dt, pointwise=True)
                        elpd_val = float(loo_res.elpd)
                        se_val = float(loo_res.se)
                        pk = np.asarray(loo_res.pareto_k, dtype=np.float64)
                        if math.isfinite(elpd_val) and math.isfinite(se_val):
                            out["indep_elpd_loo"] = elpd_val
                            out["indep_se"] = se_val
                            out["indep_n_high_k"] = int(np.sum(pk > 0.7))
                            out["loo_checked"] = True
                    except Exception:
                        pass
        return out
    finally:
        dt.close()


def _align_queries(
    arrays: dict[str, np.ndarray],
    queries: list[dict[str, Any]],
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, dict[str, bool]]:
    """Validate and align `query_ids`, `y_pred`, `mu_pred`, and `diverging`."""
    checks = {
        "required_arrays_present": False,
        "query_ids_exact": False,
        "shapes_valid": False,
        "finite_draws": False,
    }
    req = ("query_ids", "y_pred", "mu_pred", "diverging")
    if not all(k in arrays for k in req):
        return None, None, None, checks
    checks["required_arrays_present"] = True

    qids_raw = arrays["query_ids"]
    if qids_raw.ndim != 1 or qids_raw.dtype.kind not in {"U", "S"}:
        return None, None, None, checks
    qids = [
        q.decode("utf-8") if isinstance(q, bytes) else str(q) for q in qids_raw.tolist()
    ]
    expected_qids = [q["query_id"] for q in queries]
    if len(qids) != len(expected_qids) or len(set(qids)) != len(expected_qids):
        return None, None, None, checks
    if set(qids) != set(expected_qids):
        return None, None, None, checks
    checks["query_ids_exact"] = True

    idx_map = {qid: i for i, qid in enumerate(qids)}
    perm = [idx_map[qid] for qid in expected_qids]

    y_pred = np.asarray(arrays["y_pred"], dtype=np.float64)
    mu_pred = np.asarray(arrays["mu_pred"], dtype=np.float64)
    div = np.asarray(arrays["diverging"])
    n_q = len(expected_qids)
    shapes_ok = (
        y_pred.ndim == 3
        and mu_pred.ndim == 3
        and y_pred.shape == mu_pred.shape
        and y_pred.shape[2] == n_q
        and div.ndim == 2
        and div.shape == y_pred.shape[:2]
    )
    checks["shapes_valid"] = shapes_ok
    if not shapes_ok:
        return None, None, None, checks

    y_aligned = y_pred[:, :, perm]
    mu_aligned = mu_pred[:, :, perm]
    finite_ok = bool(
        np.all(np.isfinite(y_aligned))
        and np.all(np.isfinite(mu_aligned))
        and np.all(np.isfinite(div.astype(np.float64)))
    )
    checks["finite_draws"] = finite_ok
    if not finite_ok:
        return None, None, None, checks
    return y_aligned, mu_aligned, div, checks


def evaluate(
    artifacts: dict[str, bytes],
    statuses: dict[str, str],
    hidden: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Evaluate submitted artifacts for `bambi-distributional-loo`."""
    del seed  # Ground truth is carried deterministically in `hidden`.

    regime = str(hidden["regime"])
    n_train = int(hidden["n_train"])
    queries = hidden["queries"]
    true_slopes = hidden["true_params"]["group_slopes"]
    oracle_crps = float(hidden["oracle"]["crps"])
    baseline_crps = float(hidden["baseline"]["baseline_crps"])
    baseline_elpd = float(hidden["baseline"]["baseline_elpd_loo"])

    # 1. Presence & parsing
    present_ok = all(statuses.get(spec.name) == "present" for spec in ARTIFACT_SPECS)
    arrays, npz_ok = bp.load_npz_safe(artifacts.get("predictive_draws.npz"))
    comp_obj, comp_json_ok = bp.parse_json_bytes(artifacts.get("model_comparison.json"))
    summary_obj, summary_json_ok = bp.parse_json_bytes(
        artifacts.get("fit_summary.json")
    )

    script_checks, script_text, _ = bp.check_script_hygiene(
        artifacts.get("model_pipeline.py"),
        required_libraries=("bambi",),
    )

    # Align predictive draws
    if npz_ok and arrays is not None:
        y_pred, mu_pred, div_npz, pred_struct_checks = _align_queries(arrays, queries)
    else:
        y_pred, mu_pred, div_npz = None, None, None
        pred_struct_checks = {
            "required_arrays_present": False,
            "query_ids_exact": False,
            "shapes_valid": False,
            "finite_draws": False,
        }

    exp_chains = int(y_pred.shape[0]) if y_pred is not None else None
    exp_draws = int(y_pred.shape[1]) if y_pred is not None else None
    exp_div = int(np.sum(div_npz.astype(bool))) if div_npz is not None else None

    # 2. Pillar 1: Genuine persisted idata.nc with log_likelihood
    idata_meta = bp.verify_idata_netcdf(
        artifacts.get("idata.nc"),
        min_chains=4,
        min_draws=400,
        min_total_draws=1600,
        expected_chains=exp_chains,
        expected_draws=exp_draws,
        expected_divergences=exp_div,
        require_log_likelihood=True,
    )
    idata_extra = _extract_idata_posterior_and_loo(
        artifacts.get("idata.nc"), n_train=n_train, max_estimands=25
    )
    idata_checks = dict(idata_meta["checks"])
    idata_checks["log_likelihood_shape_finite"] = bool(idata_extra["log_lik_valid"])
    pillar1_pass = bool(idata_meta["valid"]) and bool(idata_extra["log_lik_valid"])

    # 3. Pillar 2: Natural-scale prior predictive discipline
    prior_draws = (
        arrays.get("prior_y_pred") if (npz_ok and arrays is not None) else None
    )
    prior_res = bp.check_prior_predictive_bounds(
        prior_draws,
        lower_plausible=-20.0,
        upper_plausible=45.0,
        positive_only=False,
        min_draws=100,
        max_extreme_frac=0.25,
    )

    # 4. Pillar 3: Independent MCMC faithfulness on <= 25 decision-critical estimands
    reported_diag = (
        summary_obj.get("diagnostics") if isinstance(summary_obj, dict) else None
    )
    if (
        idata_extra["estimand_cube"] is not None
        and idata_extra["diverging"] is not None
    ):
        mcmc_res = bp.evaluate_mcmc_faithfulness(
            idata_extra["estimand_cube"],
            idata_extra["diverging"],
            reported_diag=reported_diag,
            min_chains=4,
            min_draws=400,
            min_total_draws=1600,
            max_rhat=1.015,
            min_ess_bulk=400.0,
            min_ess_tail=300.0,
            max_mcse_over_sd=0.06,
            max_estimands=25,
        )
    elif mu_pred is not None and div_npz is not None:
        mcmc_res = bp.evaluate_mcmc_faithfulness(
            mu_pred,
            div_npz,
            reported_diag=reported_diag,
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

    # 5. Pillar 4a: Predictive accuracy, calibration, and heteroscedastic scale recovery
    pred_checks = dict(pred_struct_checks)
    pred_metrics: dict[str, float] = {
        "oracle_crps": oracle_crps,
        "baseline_crps": baseline_crps,
    }
    if y_pred is not None and mu_pred is not None:
        y_flat = y_pred.reshape(-1, y_pred.shape[2])
        y_true = np.array([q["y_true"] for q in queries], dtype=np.float64)
        mu_true = np.array([q["mu_true"] for q in queries], dtype=np.float64)
        sigma_true = np.array([q["sigma_true"] for q in queries], dtype=np.float64)

        crps_val = float(np.mean(bp.empirical_crps(y_flat, y_true)))
        mu_hat = np.mean(mu_pred.reshape(-1, mu_pred.shape[2]), axis=0)
        mu_rmse = float(np.sqrt(np.mean((mu_hat - mu_true) ** 2)))

        q10 = np.quantile(y_flat, 0.10, axis=0)
        q90 = np.quantile(y_flat, 0.90, axis=0)
        cov80 = float(np.mean((y_true >= q10) & (y_true <= q90)))

        pit = np.mean(y_flat <= y_true[None, :], axis=0)
        pit_ks = bp.ks_uniform_stat(pit)

        # Robust predictive scale (IQR / 1.349) avoids variance blowup on Student-t draws
        pred_scale = (
            np.quantile(y_flat, 0.75, axis=0) - np.quantile(y_flat, 0.25, axis=0)
        ) / 1.349
        corr_res = spearmanr(pred_scale, sigma_true)
        scale_spearman = (
            float(corr_res.statistic)
            if math.isfinite(float(corr_res.statistic))
            else 0.0
        )

        # Threshold cleanly separates distributional Student-t from homoscedastic Gaussian
        crps_thresh = min(
            oracle_crps * 1.24,
            oracle_crps + 0.42 * max(baseline_crps - oracle_crps, 0.15),
        )
        scale_thresh = 0.72 if regime == "group_varying_scale_heavy_tails" else 0.75

        pred_checks.update(
            {
                "crps_beats_baseline": crps_val <= crps_thresh,
                "mu_rmse_ok": mu_rmse <= 0.65,
                "coverage80_ok": 0.68 <= cov80 <= 0.92,
                "pit_ks_ok": pit_ks <= 0.16,
                "scale_heteroscedasticity_ok": scale_spearman >= scale_thresh,
            }
        )
        pred_metrics.update(
            {
                "crps": crps_val,
                "crps_threshold": crps_thresh,
                "mu_rmse": mu_rmse,
                "coverage80": cov80,
                "pit_ks": pit_ks,
                "scale_spearman": scale_spearman,
            }
        )
    else:
        pred_checks.update(
            {
                "crps_beats_baseline": False,
                "mu_rmse_ok": False,
                "coverage80_ok": False,
                "pit_ks_ok": False,
                "scale_heteroscedasticity_ok": False,
            }
        )
    pred_pass = all(pred_checks.values())

    # 6. Pillar 4b: Model comparison (LOO + influence + consistency with idata.nc)
    comp_checks = {
        "json_valid": comp_json_ok,
        "at_least_two_models": False,
        "model_entries_valid": False,
        "weights_sum_ok": False,
        "selected_model_best": False,
        "meaningful_elpd_contrast": False,
        "selected_beats_baseline_elpd": False,
        "idata_loo_consistent": False,
        "idata_influence_controlled": False,
    }
    comp_metrics: dict[str, float] = {
        "baseline_elpd_loo": baseline_elpd,
    }
    selected_name: str | None = None
    if comp_json_ok and comp_obj is not None:
        models_list = comp_obj.get("models")
        selected_name = comp_obj.get("selected_model")
        if isinstance(models_list, list) and len(models_list) >= 2:
            comp_checks["at_least_two_models"] = True
            parsed_models: list[dict[str, Any]] = []
            entries_ok = True
            seen_names: set[str] = set()
            for entry in models_list:
                if not isinstance(entry, dict):
                    entries_ok = False
                    break
                name = entry.get("name")
                elpd = entry.get("elpd_loo")
                se = entry.get("se")
                n_inf = entry.get("n_influential_points")
                weight = entry.get("weight")
                ok = (
                    isinstance(name, str)
                    and len(name.strip()) > 0
                    and name not in seen_names
                    and isinstance(elpd, (int, float))
                    and not isinstance(elpd, bool)
                    and math.isfinite(float(elpd))
                    and isinstance(se, (int, float))
                    and not isinstance(se, bool)
                    and math.isfinite(float(se))
                    and float(se) > 0.0
                    and isinstance(n_inf, int)
                    and not isinstance(n_inf, bool)
                    and n_inf >= 0
                    and isinstance(weight, (int, float))
                    and not isinstance(weight, bool)
                    and math.isfinite(float(weight))
                    and -1e-6 <= float(weight) <= 1.0 + 1e-6
                )
                if not ok:
                    entries_ok = False
                    break
                seen_names.add(name)
                parsed_models.append(
                    {
                        "name": name,
                        "elpd_loo": float(elpd),
                        "se": float(se),
                        "n_influential_points": int(n_inf),
                        "weight": float(weight),
                    }
                )
            comp_checks["model_entries_valid"] = entries_ok
            if entries_ok:
                w_sum = sum(m["weight"] for m in parsed_models)
                comp_checks["weights_sum_ok"] = 0.95 <= w_sum <= 1.05
                by_name = {m["name"]: m for m in parsed_models}
                max_elpd = max(m["elpd_loo"] for m in parsed_models)
                min_elpd = min(m["elpd_loo"] for m in parsed_models)
                elpd_spread = max_elpd - min_elpd
                comp_metrics["reported_elpd_spread"] = elpd_spread
                comp_metrics["reported_best_elpd"] = max_elpd
                comp_checks["meaningful_elpd_contrast"] = elpd_spread >= 15.0

                if isinstance(selected_name, str) and selected_name in by_name:
                    sel = by_name[selected_name]
                    comp_checks["selected_model_best"] = (
                        sel["elpd_loo"] >= max_elpd - 0.5
                    )
                    comp_metrics["selected_elpd_loo"] = sel["elpd_loo"]
                    comp_metrics["selected_n_influential"] = float(
                        sel["n_influential_points"]
                    )
                    # Beats homoscedastic Gaussian baseline ELPD-LOO by a clear margin
                    comp_checks["selected_beats_baseline_elpd"] = (
                        sel["elpd_loo"] >= baseline_elpd + 25.0
                    )

                    if idata_extra["loo_checked"]:
                        indep_elpd = float(idata_extra["indep_elpd_loo"])
                        indep_se = float(idata_extra["indep_se"])
                        indep_hk = int(idata_extra["indep_n_high_k"])
                        comp_metrics["idata_indep_elpd_loo"] = indep_elpd
                        comp_metrics["idata_indep_n_high_k"] = float(indep_hk)
                        tol = max(12.0, 1.5 * indep_se)
                        comp_checks["idata_loo_consistent"] = (
                            abs(sel["elpd_loo"] - indep_elpd) <= tol
                            and indep_elpd >= baseline_elpd + 25.0
                        )
                        comp_checks["idata_influence_controlled"] = indep_hk <= 3
                    else:
                        # Fallback if arviz_stats is absent in a stripped assessor env
                        comp_checks["idata_loo_consistent"] = bool(
                            idata_extra["log_lik_valid"]
                        )
                        comp_checks["idata_influence_controlled"] = (
                            sel["n_influential_points"] <= 3
                        )
    comp_pass = all(comp_checks.values())

    # 7. Pillar 4c: Group marginal slopes recovery
    slope_checks = {
        "all_groups_present": False,
        "entries_valid": False,
        "slope_mae_ok": False,
        "slope_coverage_ok": False,
        "interval_width_ok": False,
    }
    slope_metrics: dict[str, float] = {}
    if comp_json_ok and comp_obj is not None:
        gms = comp_obj.get("group_marginal_slopes")
        if isinstance(gms, dict) and all(g in gms for g in _GROUPS):
            slope_checks["all_groups_present"] = True
            errs: list[float] = []
            widths: list[float] = []
            covered = 0
            entries_ok = True
            for g in _GROUPS:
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
                truth = float(true_slopes[g])
                errs.append(abs(float(est) - truth))
                widths.append(float(hi) - float(lo))
                if float(lo) <= truth <= float(hi):
                    covered += 1
            slope_checks["entries_valid"] = entries_ok
            if entries_ok:
                mae = float(np.mean(errs))
                mean_w = float(np.mean(widths))
                slope_metrics["group_slope_mae"] = mae
                slope_metrics["group_slope_coverage"] = float(covered / len(_GROUPS))
                slope_metrics["group_slope_mean_width"] = mean_w
                slope_checks["slope_mae_ok"] = mae <= 0.35
                slope_checks["slope_coverage_ok"] = covered >= 4
                slope_checks["interval_width_ok"] = 0.10 <= mean_w <= 2.2
    slope_pass = all(slope_checks.values())

    # 8. Pillar 5: Reproducibility & script hygiene
    summary_checks = {
        "summary_json_valid": summary_json_ok,
        "random_seed_int": False,
        "selected_model_matches": False,
        "model_notes_present": False,
    }
    if summary_json_ok and summary_obj is not None:
        rs = summary_obj.get("random_seed")
        summary_checks["random_seed_int"] = isinstance(rs, int) and not isinstance(
            rs, bool
        )
        sm = summary_obj.get("selected_model")
        summary_checks["selected_model_matches"] = (
            isinstance(sm, str) and selected_name is not None and sm == selected_name
        )
        notes = summary_obj.get("model_notes")
        summary_checks["model_notes_present"] = (
            isinstance(notes, str) and len(notes.strip()) >= 15
        )

    repro_checks = {
        "all_artifacts_present": present_ok,
        **script_checks,
        **summary_checks,
    }
    repro_pass = all(repro_checks.values())

    # 9. Tier B workflow telemetry (never gates Tier A pass/fail)
    workflow = bp.score_tier_b_workflow(
        script_text, idata_meta, runtime_profile=RUNTIME_PROFILE
    )

    components = {
        "inference_artifact": {"pass": pillar1_pass, "checks": idata_checks},
        "prior_predictive": {
            "pass": bool(prior_res["pass"]),
            "checks": prior_res["checks"],
        },
        "mcmc_faithfulness": {
            "pass": bool(mcmc_res["pass"]),
            "checks": mcmc_res["checks"],
        },
        "predictive_accuracy": {"pass": pred_pass, "checks": pred_checks},
        "model_comparison": {"pass": comp_pass, "checks": comp_checks},
        "group_marginal_slopes": {"pass": slope_pass, "checks": slope_checks},
        "reproducibility": {"pass": repro_pass, "checks": repro_checks},
    }

    overall_pass = all(comp["pass"] for comp in components.values())
    failed = [name for name, comp in components.items() if not comp["pass"]]
    reason = "passed" if overall_pass else "failed:" + ",".join(failed)

    metrics: dict[str, float] = {
        **prior_res.get("metrics", {}),
        **mcmc_res.get("metrics", {}),
        **pred_metrics,
        **comp_metrics,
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
