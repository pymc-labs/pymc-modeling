"""Outcome family: prior elicitation, shrinkage, and GP boundary extrapolation.

Tests prior-predictive checking on natural response scales, high-dimensional shrinkage,
and GP/HSGP boundary and centering discipline without leaking regime identities:
  - sparse_high_dim_bounds: positive LogNormal response with n=70, p=36 correlated
    predictors (only 4 active) and domain natural-unit bounds. Catches exploding
    log-scale priors (e.g., Normal(0, 10)) and unregularized dense Normal(0, 1)
    priors while rewarding principled shrinkage (regularized horseshoe / R2D2).
  - hsgp_extrapolation_boundaries: 1D smooth nonlinear sensor signal on x in [0, 10]
    evaluated on both interpolation [0, 10] and extrapolation (10.0, 12.2]. Catches
    independent test-set recentering, undersized HSGP boundaries causing Dirichlet
    collapse, and implausible natural-unit or lengthscale priors.
"""

from __future__ import annotations

import ast
import csv
import io
import json
import math
import zipfile

import numpy as np

from .. import chainstats, outcomes

TASK_ID = "prior-elicitation-gp"
TASK_VERSION = "1.0.0"
RUNTIME_PROFILE = "core"
ASSESSOR_MODULE = "benchmark.tasks.prior_gp"

REGIMES = (
    "sparse_high_dim_bounds",
    "hsgp_extrapolation_boundaries",
)

ARTIFACT_SPECS = (
    outcomes.ArtifactSpec(
        "predictive_draws.npz", max_bytes=32 << 20, required=True, kind="npz"
    ),
    outcomes.ArtifactSpec(
        "fit_summary.json", max_bytes=2 << 20, required=True, kind="json"
    ),
    outcomes.ArtifactSpec(
        "model_pipeline.py", max_bytes=512 << 10, required=True, kind="py"
    ),
)

_PROMPT = """\
# Prior Elicitation and Predictive Modeling Under Domain Bounds

## Objective

Build a Bayesian predictive model for the continuous outcome `y` in `inputs/train.csv`
and produce calibrated full posterior predictive distributions for all queries in
`inputs/eval_queries.csv`, respecting the natural-unit domain knowledge in
`inputs/domain_bounds.json` and the schema in `inputs/DATA_DICTIONARY.md`.

## Modeling Expectations

- Elicit priors on meaningful scales and verify **prior predictive plausibility** on
  the natural response scale of `y` against `inputs/domain_bounds.json` before fitting.
- Choose an appropriate likelihood, regularization or functional representation,
  coordinate/feature preprocessing, and sampler settings from the data structure and
  domain bounds. None are prescribed.
- Apply any feature centering or scaling strictly from training-set statistics (never
  recenter evaluation queries independently).
- Check MCMC convergence diagnostics on predictive estimands and posterior predictive
  calibration before finalizing your deliverables.

## Required Deliverables (write all files inside `output/`)

1. `output/predictive_draws.npz` (standard NumPy `.npz`, readable with `allow_pickle=False`):
   - `prior_y_pred`: 2D float array of shape `(n_prior_draws, n_train)` containing
     prior predictive draws for `y` on the natural response scale at the training rows
     of `inputs/train.csv`. Require `n_prior_draws >= 200`.
   - `query_ids`: 1D Unicode string array of shape `(Q,)` matching every `query_id` in
     `inputs/eval_queries.csv` (any row order; aligned by `query_id`).
   - `y_pred`: 3D float array of shape `(n_chains, n_draws, Q)` containing posterior
     predictive **observation draws** on the natural response scale of `y`.
     Require `n_chains >= 2`, `n_draws >= 200`, and `n_chains * n_draws >= 800`.
   - `mu_pred`: 3D float array of shape `(n_chains, n_draws, Q)` containing the
     corresponding posterior conditional expected (or median, for log-scale positive
     responses) natural-scale response for each chain, draw, and query.
   - `diverging`: 2D boolean or integer array of shape `(n_chains, n_draws)` recording
     HMC/NUTS divergence flags from sampling.

2. `output/fit_summary.json` (valid finite JSON object):
   - `random_seed`: integer seed used for reproducibility.
   - `prior_predictive_summary`: JSON object summarizing your prior predictive check
     on the natural scale (e.g., `median`, `p95`, `extreme_fraction_above_ceiling`).
   - `diagnostics`: JSON object with `divergences_total` (int), `max_rhat` (float),
     `min_ess_bulk` (float), and `min_ess_tail` (float).
   - `model_notes`: brief plain-text summary of prior elicitation, model choices,
     and diagnostic checks performed.

3. `output/model_pipeline.py`:
   - Self-contained, reproducible Python script that reads `inputs/`, runs prior
     predictive checks, fits the model with an explicit random seed, and writes
     `output/predictive_draws.npz` and `output/fit_summary.json`.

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


def empirical_crps(draws: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact empirical CRPS per query using O(M log M) sorted draws.

    draws: shape (M, Q), y: shape (Q,)
    """
    m = draws.shape[0]
    term1 = np.mean(np.abs(draws - y[None, :]), axis=0)
    sorted_draws = np.sort(draws, axis=0)
    weights = (2.0 * np.arange(m, dtype=np.float64) - m + 1.0)[:, None]
    term2 = np.sum(weights * sorted_draws, axis=0) / (m * m)
    return term1 - term2


def _ks_uniform_stat(values: np.ndarray) -> float:
    """One-sample Kolmogorov-Smirnov statistic against Uniform(0, 1)."""
    u = np.sort(np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0))
    n = len(u)
    if n == 0:
        return 1.0
    grid_hi = np.arange(1, n + 1, dtype=np.float64) / n
    grid_lo = np.arange(0, n, dtype=np.float64) / n
    return float(max(np.max(np.abs(grid_hi - u)), np.max(np.abs(u - grid_lo))))


def _build_sparse_high_dim(
    seed: int, rng: np.random.Generator
) -> tuple[dict[str, bytes], dict]:
    n_train = 70
    n_eval = 120
    p = 36

    idx = np.arange(p)
    cov = 0.45 ** np.abs(idx[:, None] - idx[None, :])
    chol = np.linalg.cholesky(cov)

    X_tr = np.round(rng.normal(0.0, 1.0, size=(n_train, p)) @ chol.T, 4)
    X_ev = np.round(rng.normal(0.0, 1.0, size=(n_eval, p)) @ chol.T, 4)

    # 4 well-separated active predictors with mixed signs
    active_idx = sorted(rng.choice(np.arange(p), size=4, replace=False).tolist())
    mags = rng.uniform(0.36, 0.54, size=4)
    signs = np.array([1.0, -1.0, 1.0, -1.0])
    rng.shuffle(signs)
    beta_true = np.zeros(p, dtype=np.float64)
    for k, j in enumerate(active_idx):
        beta_true[j] = float(signs[k] * mags[k])

    alpha_true = float(rng.uniform(3.22, 3.48))  # exp(alpha) in ~[25, 32.5]
    sigma_true = float(rng.uniform(0.22, 0.27))

    log_mu_tr = alpha_true + X_tr @ beta_true
    log_y_tr = log_mu_tr + rng.normal(0.0, sigma_true, size=n_train)
    y_tr = np.round(np.exp(log_y_tr), 4)

    log_mu_ev = alpha_true + X_ev @ beta_true
    log_y_ev = log_mu_ev + rng.normal(0.0, sigma_true, size=n_eval)
    y_ev = np.round(np.exp(log_y_ev), 4)

    feat_cols = [f"x_{j + 1:02d}" for j in range(p)]
    train_rows: list[dict] = []
    for i in range(n_train):
        row: dict = {"obs_id": f"obs_{i + 1:04d}"}
        for j, col in enumerate(feat_cols):
            row[col] = float(X_tr[i, j])
        row["y"] = float(y_tr[i])
        train_rows.append(row)

    perm = rng.permutation(n_eval)
    public_eval: list[dict] = []
    hidden_queries: list[dict] = []
    for new_pos, old_idx in enumerate(perm):
        i = int(old_idx)
        qid = f"q_{new_pos + 1:04d}"
        row = {"query_id": qid}
        for j, col in enumerate(feat_cols):
            row[col] = float(X_ev[i, j])
        public_eval.append(row)
        hidden_queries.append(
            {
                "query_id": qid,
                "stratum": "heldout",
                "y_true": float(y_ev[i]),
                "log_y_true": float(math.log(y_ev[i])),
                "log_mu_true": float(log_mu_ev[i]),
            }
        )

    oracle_rng = np.random.default_rng(np.random.SeedSequence([881001, seed]))
    n_oracle = 2000
    log_mu_c = np.array([q["log_mu_true"] for q in hidden_queries], dtype=np.float64)
    log_y_c = np.array([q["log_y_true"] for q in hidden_queries], dtype=np.float64)
    y_c = np.array([q["y_true"] for q in hidden_queries], dtype=np.float64)
    X_ev_c = np.array(
        [[r[c] for c in feat_cols] for r in public_eval], dtype=np.float64
    )

    or_log_draws = log_mu_c[None, :] + oracle_rng.normal(
        0.0, sigma_true, size=(n_oracle, n_eval)
    )
    oracle_log_crps = float(np.mean(empirical_crps(or_log_draws, log_y_c)))
    oracle_crps = float(np.mean(empirical_crps(np.exp(or_log_draws), y_c)))

    # Analytical dense Normal(0, 1) Bayesian linear regression baseline on log(y)
    X_tr_d = np.column_stack([np.ones(n_train), X_tr])
    X_ev_d = np.column_stack([np.ones(n_eval), X_ev_c])
    prior_prec = np.diag(np.concatenate([[1.0 / 0.35**2], np.ones(p)]))
    prior_mean = np.concatenate([[3.3], np.zeros(p)])
    # Empirical Bayes / plug-in variance estimate from OLS residuals
    beta_ols = np.linalg.lstsq(X_tr_d, np.log(y_tr), rcond=None)[0]
    resid_ols = np.log(y_tr) - X_tr_d @ beta_ols
    s2_hat = float((resid_ols @ resid_ols) / max(n_train - (p + 1), 1))
    post_prec = X_tr_d.T @ X_tr_d / s2_hat + prior_prec
    post_cov = np.linalg.inv(post_prec)
    post_mean = post_cov @ (X_tr_d.T @ np.log(y_tr) / s2_hat + prior_prec @ prior_mean)
    pred_mu_dense = X_ev_d @ post_mean
    pred_var_dense = s2_hat + np.einsum("ij,jk,ik->i", X_ev_d, post_cov, X_ev_d)
    dense_log_draws = (
        pred_mu_dense[None, :]
        + oracle_rng.normal(0.0, 1.0, size=(n_oracle, n_eval))
        * np.sqrt(np.maximum(pred_var_dense, 1e-9))[None, :]
    )
    dense_log_crps = float(np.mean(empirical_crps(dense_log_draws, log_y_c)))
    dense_crps = float(np.mean(empirical_crps(np.exp(dense_log_draws), y_c)))

    anchor_indices = list(range(0, n_eval, max(1, n_eval // 24)))[:24]

    domain_bounds = {
        "response_support": "positive",
        "natural_unit_bounds": {
            "typical_median_range": [15.0, 45.0],
            "p95_upper_bound": 200.0,
            "physical_ceiling": 5000.0,
            "max_extreme_fraction_above_ceiling": 0.02,
        },
        "n_train": n_train,
        "n_predictors": p,
        "n_eval": n_eval,
        "notes": (
            "The response y is a strictly positive physical measurement. Under routine "
            "operating conditions, the median response lies roughly between 15 and 45, "
            "the 95th percentile stays below 200, and values above 5000 are physically "
            "implausible (less than 2% prior probability)."
        ),
    }

    data_dict = (
        "# Data Dictionary\n\n"
        "## Files in `inputs/`\n\n"
        "- `train.csv`: Training dataset with `obs_id`, 36 standardized predictors "
        "`x_01`..`x_36`, and strictly positive continuous response `y`.\n"
        "- `eval_queries.csv`: Held-out evaluation queries with `query_id` and "
        "predictors `x_01`..`x_36`.\n"
        "- `domain_bounds.json`: Natural-unit operational bounds for `y` elicited from "
        "domain experts.\n\n"
        "## Columns\n\n"
        "- `obs_id` (`train.csv` only): Unique training observation identifier.\n"
        "- `query_id` (`eval_queries.csv` only): Unique query identifier.\n"
        "- `x_01`..`x_36`: Standardized continuous feature measurements (mean ~ 0, SD ~ 1).\n"
        "- `y` (`train.csv` only): Strictly positive continuous response measurement.\n"
    )

    inputs = {
        "train.csv": _csv_bytes(["obs_id", *feat_cols, "y"], train_rows),
        "eval_queries.csv": _csv_bytes(["query_id", *feat_cols], public_eval),
        "domain_bounds.json": (
            json.dumps(domain_bounds, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8"),
        "DATA_DICTIONARY.md": data_dict.encode("utf-8"),
    }
    hidden = {
        "regime": "sparse_high_dim_bounds",
        "response_support": "positive",
        "n_train": n_train,
        "domain_bounds": domain_bounds["natural_unit_bounds"],
        "queries": hidden_queries,
        "anchor_query_indices": anchor_indices,
        "oracle_log_crps": oracle_log_crps,
        "oracle_crps": oracle_crps,
        "dense_log_crps": dense_log_crps,
        "dense_crps": dense_crps,
        "active_indices": active_idx,
    }
    return inputs, hidden


def _matern52_cov(x1: np.ndarray, x2: np.ndarray, ell: float, eta: float) -> np.ndarray:
    d = np.abs(x1[:, None] - x2[None, :])
    r = math.sqrt(5.0) * d / ell
    return (eta**2) * (1.0 + r + (r**2) / 3.0) * np.exp(-r)


def _build_hsgp_extrapolation(
    seed: int, rng: np.random.Generator
) -> tuple[dict[str, bytes], dict]:
    n_train = 80
    n_int = 65
    n_ext = 35
    n_eval = n_int + n_ext

    x_tr = np.round(np.sort(rng.uniform(0.0, 10.0, size=n_train)), 4)
    x_ev_int = np.round(rng.uniform(0.0, 10.0, size=n_int), 4)
    x_ev_ext = np.round(rng.uniform(10.05, 12.2, size=n_ext), 4)
    x_ev = np.concatenate([x_ev_int, x_ev_ext])
    x_all = np.concatenate([x_tr, x_ev])

    ell_true = float(rng.uniform(2.1, 3.0))
    eta_true = float(rng.uniform(2.5, 3.3))
    mu0_true = float(rng.uniform(12.5, 16.0))
    sigma_true = float(rng.uniform(0.40, 0.52))

    K_all = _matern52_cov(x_all, x_all, ell_true, eta_true) + 1e-8 * np.eye(len(x_all))
    chol_k = np.linalg.cholesky(K_all)

    # Sample a smooth signal whose extrapolation segment is clearly nonzero and away
    # from the training mean so Dirichlet boundary collapse is unambiguously detectable.
    f_all = None
    for _ in range(100):
        cand = mu0_true + chol_k @ rng.normal(0.0, 1.0, size=len(x_all))
        f_ext_cand = cand[n_train + n_int :]
        f_tr_cand = cand[:n_train]
        if (
            float(np.min(cand)) >= 3.5
            and float(np.max(cand)) <= 28.0
            and abs(float(np.mean(f_ext_cand)) - float(np.mean(f_tr_cand))) >= 1.8
        ):
            f_all = cand
            break
    if f_all is None:
        f_all = mu0_true + chol_k @ rng.normal(0.0, 1.0, size=len(x_all))

    f_tr = f_all[:n_train]
    f_ev = f_all[n_train:]
    y_tr = np.round(f_tr + rng.normal(0.0, sigma_true, size=n_train), 5)
    y_ev = np.round(f_ev + rng.normal(0.0, sigma_true, size=n_eval), 5)

    train_rows = [
        {
            "obs_id": f"obs_{i + 1:04d}",
            "x": float(x_tr[i]),
            "y": float(y_tr[i]),
        }
        for i in range(n_train)
    ]

    # Exact GP oracle posterior predictive on x_ev given (x_tr, y_tr)
    K_tt = K_all[:n_train, :n_train] + (sigma_true**2) * np.eye(n_train)
    K_et = K_all[n_train:, :n_train]
    K_ee = K_all[n_train:, n_train:]
    L_tt = np.linalg.cholesky(K_tt)
    alpha_vec = np.linalg.solve(L_tt.T, np.linalg.solve(L_tt, y_tr - mu0_true))
    or_mu_ev = mu0_true + K_et @ alpha_vec
    V = np.linalg.solve(L_tt, K_et.T)
    or_cov_ev = K_ee - V.T @ V + (sigma_true**2) * np.eye(n_eval)
    or_sd_ev = np.sqrt(np.maximum(np.diag(or_cov_ev), 1e-9))

    # Shuffle eval queries so query_id alignment is genuinely tested
    perm = rng.permutation(n_eval)
    public_eval: list[dict] = []
    hidden_queries: list[dict] = []
    for new_pos, old_idx in enumerate(perm):
        i = int(old_idx)
        qid = f"q_{new_pos + 1:04d}"
        stratum = "interpolation" if i < n_int else "extrapolation"
        public_eval.append({"query_id": qid, "x": float(x_ev[i])})
        hidden_queries.append(
            {
                "query_id": qid,
                "stratum": stratum,
                "x": float(x_ev[i]),
                "f_true": float(f_ev[i]),
                "y_true": float(y_ev[i]),
                "oracle_mu": float(or_mu_ev[i]),
                "oracle_sd": float(or_sd_ev[i]),
            }
        )

    oracle_rng = np.random.default_rng(np.random.SeedSequence([881002, seed]))
    n_oracle = 2000
    or_mu_c = np.array([q["oracle_mu"] for q in hidden_queries], dtype=np.float64)
    or_sd_c = np.array([q["oracle_sd"] for q in hidden_queries], dtype=np.float64)
    y_c = np.array([q["y_true"] for q in hidden_queries], dtype=np.float64)
    f_c = np.array([q["f_true"] for q in hidden_queries], dtype=np.float64)
    strata = [q["stratum"] for q in hidden_queries]
    idx_int = np.array([i for i, s in enumerate(strata) if s == "interpolation"])
    idx_ext = np.array([i for i, s in enumerate(strata) if s == "extrapolation"])

    or_draws = (
        or_mu_c[None, :]
        + oracle_rng.normal(0.0, 1.0, size=(n_oracle, n_eval)) * or_sd_c[None, :]
    )
    or_crps_vec = empirical_crps(or_draws, y_c)
    oracle_crps = float(np.mean(or_crps_vec))
    oracle_int_crps = float(np.mean(or_crps_vec[idx_int]))
    oracle_ext_crps = float(np.mean(or_crps_vec[idx_ext]))
    oracle_ext_mean_rmse = float(
        np.sqrt(np.mean((or_mu_c[idx_ext] - f_c[idx_ext]) ** 2))
    )

    # Anchor queries: 12 interpolation + 12 extrapolation
    anchor_indices = idx_int[:12].tolist() + idx_ext[:12].tolist()

    domain_bounds = {
        "response_support": "real",
        "natural_unit_bounds": {
            "typical_median_range": [8.0, 22.0],
            "p95_upper_bound": 35.0,
            "physical_ceiling": 80.0,
            "max_extreme_fraction_above_ceiling": 0.02,
        },
        "characteristic_lengthscale_range": [1.2, 4.5],
        "n_train": n_train,
        "n_eval": n_eval,
        "training_x_domain": [0.0, 10.0],
        "notes": (
            "The response y is a smooth 1D sensor signal measured along coordinate x. "
            "Typical baseline levels lie between 8 and 22, 95% of readings stay below "
            "35, and readings with magnitude above 80 are physically implausible. "
            "Physical calibration indicates smooth variation with characteristic "
            "lengthscale between 1.2 and 4.5 coordinate units."
        ),
    }

    data_dict = (
        "# Data Dictionary\n\n"
        "## Files in `inputs/`\n\n"
        "- `train.csv`: Noisy sensor observations `(x, y)` collected over the "
        "calibration range `x in [0, 10]`.\n"
        "- `eval_queries.csv`: Held-out sensor evaluation locations `x`, spanning "
        "both interior and boundary-adjacent coordinates.\n"
        "- `domain_bounds.json`: Natural-unit response bounds and physical "
        "characteristic smoothness scale.\n\n"
        "## Columns\n\n"
        "- `obs_id` (`train.csv` only): Unique training observation identifier.\n"
        "- `query_id` (`eval_queries.csv` only): Unique evaluation query identifier.\n"
        "- `x`: 1D continuous sensor coordinate.\n"
        "- `y` (`train.csv` only): Noisy continuous sensor reading.\n"
    )

    inputs = {
        "train.csv": _csv_bytes(["obs_id", "x", "y"], train_rows),
        "eval_queries.csv": _csv_bytes(["query_id", "x"], public_eval),
        "domain_bounds.json": (
            json.dumps(domain_bounds, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8"),
        "DATA_DICTIONARY.md": data_dict.encode("utf-8"),
    }
    hidden = {
        "regime": "hsgp_extrapolation_boundaries",
        "response_support": "real",
        "n_train": n_train,
        "domain_bounds": domain_bounds["natural_unit_bounds"],
        "queries": hidden_queries,
        "anchor_query_indices": anchor_indices,
        "oracle_crps": oracle_crps,
        "oracle_int_crps": oracle_int_crps,
        "oracle_ext_crps": oracle_ext_crps,
        "oracle_ext_mean_rmse": oracle_ext_mean_rmse,
        "true_params": {
            "ell": ell_true,
            "eta": eta_true,
            "mu0": mu0_true,
            "sigma": sigma_true,
        },
    }
    return inputs, hidden


def build_case(seed: int) -> outcomes.OutcomeCase:
    """Generate one deterministic prior elicitation / GP case for `seed`."""
    regime = _regime_for_seed(seed)
    rng = np.random.default_rng(np.random.SeedSequence([20261210, seed]))

    if regime == "sparse_high_dim_bounds":
        inputs, hidden = _build_sparse_high_dim(seed, rng)
    else:
        inputs, hidden = _build_hsgp_extrapolation(seed, rng)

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


def _audit_pipeline_script(source_bytes: bytes) -> dict:
    """Static AST audit of `model_pipeline.py` (never executes participant code)."""
    try:
        text = source_bytes.decode("utf-8")
        tree = ast.parse(text)
    except (UnicodeDecodeError, SyntaxError):
        return {
            "parseable": False,
            "seed_declared": False,
            "reads_inputs": False,
            "writes_output": False,
        }

    seed_declared = False
    reads_inputs = False
    writes_output = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if "train.csv" in val or "inputs" in val:
                reads_inputs = True
            if "predictive_draws.npz" in val or "output" in val:
                writes_output = True
        elif isinstance(node, ast.Name):
            if "seed" in node.id.lower():
                seed_declared = True
        elif isinstance(node, ast.keyword):
            if node.arg in {"random_seed", "seed", "random_state"}:
                seed_declared = True

    return {
        "parseable": True,
        "seed_declared": seed_declared,
        "reads_inputs": reads_inputs,
        "writes_output": writes_output,
    }


def _evaluate_diagnostics(
    mu_pred: np.ndarray,
    diverging: np.ndarray,
    anchor_indices: list[int],
    summary_diag: dict,
    *,
    use_log_scale: bool,
) -> dict:
    """Compute rank split-Rhat, bulk/tail ESS, MCSE/SD, and divergence checks independently."""
    n_chains, n_draws, _ = mu_pred.shape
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
        type(reported_div) is int and reported_div == div_count
    )

    anchor_arr = mu_pred[:, :, anchor_indices]
    if use_log_scale:
        anchor_arr = np.log(np.clip(anchor_arr, 1e-12, None))

    rhats: list[float] = []
    ess_bulks: list[float] = []
    ess_tails: list[float] = []
    mcse_ratios: list[float] = []
    degenerate = False

    for j in range(anchor_arr.shape[2]):
        chains = [anchor_arr[c, :, j].astype(float).tolist() for c in range(n_chains)]
        chain_vars = [float(np.var(c, ddof=1)) for c in chains]
        if any(not math.isfinite(v) or v <= 1e-18 for v in chain_vars):
            degenerate = True
            break
        try:
            rhat = chainstats.rank_rhat(chains)
            eb = chainstats.bulk_ess(chains)
            et = chainstats.tail_ess(chains)
            mcse = chainstats.mcse_mean(chains)
            sd = float(np.std(anchor_arr[:, :, j], ddof=1))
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
            max_rhat=float(max_rhat),
            min_ess_bulk=float(min_eb),
            min_ess_tail=float(min_et),
            max_mcse_over_sd=float(max_mcse_ratio),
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


def _evaluate_prior_plausibility(
    prior_y: np.ndarray,
    hidden: dict,
) -> tuple[dict, dict]:
    """Evaluate natural-unit prior predictive plausibility against domain bounds."""
    bounds = hidden["domain_bounds"]
    support = hidden["response_support"]
    n_train = int(hidden["n_train"])

    shape_ok = (
        prior_y.ndim == 2 and prior_y.shape[0] >= 200 and prior_y.shape[1] == n_train
    )
    if not shape_ok:
        return (
            {
                "pass": False,
                "checks": {
                    "prior_shape_ok": False,
                    "prior_finite_ok": False,
                    "prior_support_ok": False,
                    "prior_non_degenerate_ok": False,
                    "prior_median_ok": False,
                    "prior_p95_ok": False,
                    "prior_extreme_rate_ok": False,
                },
            },
            {},
        )

    arr = np.asarray(prior_y, dtype=np.float64)
    finite_mask = np.isfinite(arr)
    finite_frac = float(np.mean(finite_mask))
    finite_ok = bool(finite_frac == 1.0)

    if not finite_ok:
        # Still record clipped extreme rate for diagnostics
        extreme_frac = float(1.0 - finite_frac)
        return (
            {
                "pass": False,
                "checks": {
                    "prior_shape_ok": True,
                    "prior_finite_ok": False,
                    "prior_support_ok": False,
                    "prior_non_degenerate_ok": False,
                    "prior_median_ok": False,
                    "prior_p95_ok": False,
                    "prior_extreme_rate_ok": False,
                },
            },
            {"prior_extreme_fraction": extreme_frac},
        )

    support_ok = bool(np.all(arr > 0.0)) if support == "positive" else True
    med = float(np.median(arr))
    q25 = float(np.quantile(arr, 0.25))
    q75 = float(np.quantile(arr, 0.75))
    iqr = q75 - q25
    p95 = float(np.quantile(arr, 0.95))
    ceiling = float(bounds["physical_ceiling"])
    if support == "positive":
        extreme_frac = float(np.mean(arr > ceiling))
    else:
        extreme_frac = float(np.mean(np.abs(arr) > ceiling))

    med_lo, med_hi = bounds["typical_median_range"]
    p95_ub = float(bounds["p95_upper_bound"])
    p95_mult = 3.0 if support == "positive" else 2.0

    checks = {
        "prior_shape_ok": True,
        "prior_finite_ok": True,
        "prior_support_ok": support_ok,
        "prior_non_degenerate_ok": bool(iqr >= 1.0),
        "prior_median_ok": bool(0.5 * med_lo <= med <= 2.0 * med_hi),
        "prior_p95_ok": bool(p95 <= p95_mult * p95_ub),
        "prior_extreme_rate_ok": bool(extreme_frac <= 0.05),
    }
    prior_metrics = {
        "prior_median": med,
        "prior_p95": p95,
        "prior_iqr": iqr,
        "prior_extreme_fraction": extreme_frac,
    }
    return {"pass": all(checks.values()), "checks": checks}, prior_metrics


def evaluate(
    artifacts: dict[str, bytes],
    statuses: dict[str, str],
    hidden: dict,
    seed: int,
) -> dict:
    """Assessor-only evaluation of submitted prior-elicitation / GP artifacts."""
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
                "prior_plausibility": {"pass": False, "checks": {}},
                "predictive": {"pass": False, "checks": {}},
            },
            "metrics": {},
        }

    # 1. Parse fit_summary.json and statically audit model_pipeline.py
    try:
        summary = json.loads(artifacts["fit_summary.json"].decode("utf-8"))
        if not isinstance(summary, dict):
            raise ValueError("fit_summary.json must be a JSON object")
    except (UnicodeDecodeError, ValueError):
        return {
            "pass": False,
            "reason": "invalid_fit_summary",
            "components": {
                "artifact_integrity": {
                    "pass": False,
                    "checks": {"fit_summary_valid_json": False},
                },
                "computation": {"pass": False, "checks": {}},
                "prior_plausibility": {"pass": False, "checks": {}},
                "predictive": {"pass": False, "checks": {}},
            },
            "metrics": {},
        }

    script_audit = _audit_pipeline_script(artifacts["model_pipeline.py"])

    # 2. Load predictive_draws.npz strictly with allow_pickle=False
    try:
        with np.load(
            io.BytesIO(artifacts["predictive_draws.npz"]), allow_pickle=False
        ) as z:
            required_keys = {
                "prior_y_pred",
                "query_ids",
                "y_pred",
                "mu_pred",
                "diverging",
            }
            if not required_keys <= set(z.files):
                raise ValueError("missing required npz keys")
            raw_prior = z["prior_y_pred"]
            raw_qids = z["query_ids"]
            raw_y = z["y_pred"]
            raw_mu = z["mu_pred"]
            raw_div = z["diverging"]
    except (OSError, ValueError, zipfile.BadZipFile):
        return {
            "pass": False,
            "reason": "invalid_predictive_npz",
            "components": {
                "artifact_integrity": {
                    "pass": False,
                    "checks": {"npz_readable_no_pickle": False},
                },
                "computation": {"pass": False, "checks": {}},
                "prior_plausibility": {"pass": False, "checks": {}},
                "predictive": {"pass": False, "checks": {}},
            },
            "metrics": {},
        }

    queries = hidden["queries"]
    expected_qids = [q["query_id"] for q in queries]
    n_q = len(expected_qids)
    n_train = int(hidden["n_train"])
    support = hidden["response_support"]

    qid_list = [str(x) for x in raw_qids.tolist()] if raw_qids.ndim == 1 else []
    qids_ok = (
        len(qid_list) == n_q
        and len(set(qid_list)) == n_q
        and set(qid_list) == set(expected_qids)
    )
    shapes_ok = (
        raw_y.ndim == 3
        and raw_mu.ndim == 3
        and raw_y.shape == raw_mu.shape
        and raw_y.shape[2] == n_q
        and raw_div.ndim == 2
        and raw_div.shape == raw_y.shape[:2]
        and raw_prior.ndim == 2
        and raw_prior.shape[0] >= 200
        and raw_prior.shape[1] == n_train
    )

    if not (qids_ok and shapes_ok):
        prior_comp, prior_metrics = _evaluate_prior_plausibility(raw_prior, hidden)
        return {
            "pass": False,
            "reason": "alignment_or_shape_mismatch",
            "components": {
                "artifact_integrity": {
                    "pass": False,
                    "checks": {
                        "query_id_alignment_ok": qids_ok,
                        "array_shapes_ok": shapes_ok,
                    },
                },
                "computation": {"pass": False, "checks": {}},
                "prior_plausibility": prior_comp,
                "predictive": {"pass": False, "checks": {}},
            },
            "metrics": prior_metrics,
        }

    pos_by_qid = {qid: i for i, qid in enumerate(qid_list)}
    reorder = np.array([pos_by_qid[qid] for qid in expected_qids], dtype=np.int64)
    y_chains = np.asarray(raw_y[:, :, reorder], dtype=np.float64)
    mu_chains = np.asarray(raw_mu[:, :, reorder], dtype=np.float64)
    div_arr = np.asarray(raw_div)

    finite_ok = bool(np.all(np.isfinite(y_chains)) and np.all(np.isfinite(mu_chains)))
    support_ok = (
        bool(finite_ok and np.all(y_chains > 0.0) and np.all(mu_chains > 0.0))
        if support == "positive"
        else finite_ok
    )
    seed_ok = type(summary.get("random_seed")) is int
    summary_schema_ok = (
        isinstance(summary.get("prior_predictive_summary"), dict)
        and isinstance(summary.get("diagnostics"), dict)
        and isinstance(summary.get("model_notes"), str)
        and len(summary["model_notes"].strip()) >= 10
    )

    artifact_checks = {
        "all_required_present": True,
        "query_id_alignment_ok": True,
        "array_shapes_ok": True,
        "finite_draws_ok": finite_ok,
        "response_support_ok": support_ok,
        "summary_schema_ok": summary_schema_ok,
        "reproducible_script_parseable": script_audit["parseable"],
        "script_reads_inputs": script_audit["reads_inputs"],
        "seed_declared": seed_ok and script_audit["seed_declared"],
    }
    artifact_integrity = {
        "pass": all(artifact_checks.values()),
        "checks": artifact_checks,
    }

    # 3. Prior predictive plausibility on natural response scale
    prior_plausibility, prior_metrics = _evaluate_prior_plausibility(raw_prior, hidden)

    if not finite_ok or not support_ok:
        return {
            "pass": False,
            "reason": "nonfinite_or_invalid_support_draws",
            "components": {
                "artifact_integrity": artifact_integrity,
                "computation": {"pass": False, "checks": {}},
                "prior_plausibility": prior_plausibility,
                "predictive": {
                    "pass": False,
                    "checks": {"finite_draws_ok": finite_ok},
                },
            },
            "metrics": prior_metrics,
        }

    # 4. Independent computational diagnostics on predictive estimand chains
    summary_diag = (
        summary.get("diagnostics")
        if isinstance(summary.get("diagnostics"), dict)
        else {}
    )
    computation = _evaluate_diagnostics(
        mu_chains,
        div_arr,
        hidden["anchor_query_indices"],
        summary_diag,
        use_log_scale=(support == "positive"),
    )

    # 5. Predictive accuracy, calibration, and regime-specific scientific checks
    regime = hidden["regime"]
    n_chains, n_draws, _ = y_chains.shape
    y_flat = y_chains.reshape(n_chains * n_draws, n_q)
    mu_flat = mu_chains.reshape(n_chains * n_draws, n_q)
    y_true = np.array([q["y_true"] for q in queries], dtype=np.float64)

    crps_vec = empirical_crps(y_flat, y_true)
    overall_crps = float(np.mean(crps_vec))
    oracle_crps = float(hidden["oracle_crps"])
    crps_ratio = overall_crps / max(oracle_crps, 1e-9)

    pit = np.mean(y_flat <= y_true[None, :], axis=0)
    pit_cov90 = float(np.mean((pit >= 0.05) & (pit <= 0.95)))
    pit_cov80 = float(np.mean((pit >= 0.10) & (pit <= 0.90)))
    pit_ks = _ks_uniform_stat(pit)

    metrics: dict[str, float | int] = {
        **prior_metrics,
        "overall_crps": overall_crps,
        "oracle_crps": oracle_crps,
        "crps_ratio": crps_ratio,
        "pit_coverage_90": pit_cov90,
        "pit_coverage_80": pit_cov80,
        "pit_ks": pit_ks,
    }

    comp_stats = computation["stats"]
    if comp_stats.get("max_rhat") is not None:
        metrics["max_rhat"] = float(comp_stats["max_rhat"])
    if comp_stats.get("min_ess_bulk") is not None:
        metrics["min_ess_bulk"] = float(comp_stats["min_ess_bulk"])
    if comp_stats.get("min_ess_tail") is not None:
        metrics["min_ess_tail"] = float(comp_stats["min_ess_tail"])
    if comp_stats.get("max_mcse_over_sd") is not None:
        metrics["max_mcse_over_sd"] = float(comp_stats["max_mcse_over_sd"])
    if comp_stats.get("divergences_observed") is not None:
        metrics["divergences_total"] = int(comp_stats["divergences_observed"])

    if regime == "sparse_high_dim_bounds":
        log_y_flat = np.log(np.clip(y_flat, 1e-12, None))
        log_mu_flat = np.log(np.clip(mu_flat, 1e-12, None))
        log_y_true = np.array([q["log_y_true"] for q in queries], dtype=np.float64)

        log_crps = float(np.mean(empirical_crps(log_y_flat, log_y_true)))
        oracle_log_crps = float(hidden["oracle_log_crps"])
        dense_log_crps = float(hidden["dense_log_crps"])
        dense_crps = float(hidden["dense_crps"])
        log_crps_ratio = log_crps / max(oracle_log_crps, 1e-9)

        resid_log_sd = np.std(log_y_flat - log_mu_flat, axis=0)
        draws_not_means_ok = bool(np.median(resid_log_sd) >= 0.08)

        dense_gap = max(dense_log_crps - oracle_log_crps, 0.0)
        dense_cutoff = max(
            0.88 * dense_log_crps,
            oracle_log_crps + 0.50 * dense_gap,
        )
        pred_checks = {
            "predictive_draws_not_means": draws_not_means_ok,
            "log_crps_vs_oracle_ok": log_crps_ratio <= 1.28,
            "natural_crps_vs_oracle_ok": crps_ratio <= 1.32,
            "beats_dense_baseline_ok": (
                log_crps <= dense_cutoff and log_crps <= 0.95 * dense_log_crps
            ),
            "pit_coverage_90_ok": 0.78 <= pit_cov90 <= 0.98,
        }
        metrics.update(
            {
                "overall_log_crps": log_crps,
                "oracle_log_crps": oracle_log_crps,
                "log_crps_ratio": log_crps_ratio,
                "dense_baseline_log_crps": dense_log_crps,
                "dense_baseline_crps": dense_crps,
                "log_crps_improvement_vs_dense": dense_log_crps - log_crps,
            }
        )
    else:  # hsgp_extrapolation_boundaries
        strata = [q["stratum"] for q in queries]
        idx_int = np.array([i for i, s in enumerate(strata) if s == "interpolation"])
        idx_ext = np.array([i for i, s in enumerate(strata) if s == "extrapolation"])

        int_crps = float(np.mean(crps_vec[idx_int]))
        ext_crps = float(np.mean(crps_vec[idx_ext]))
        oracle_int = float(hidden["oracle_int_crps"])
        oracle_ext = float(hidden["oracle_ext_crps"])
        int_ratio = int_crps / max(oracle_int, 1e-9)
        ext_ratio = ext_crps / max(oracle_ext, 1e-9)

        f_true = np.array([q["f_true"] for q in queries], dtype=np.float64)
        pred_mu_ext = np.mean(mu_flat[:, idx_ext], axis=0)
        true_f_ext = f_true[idx_ext]
        ext_mean_rmse = float(np.sqrt(np.mean((pred_mu_ext - true_f_ext) ** 2)))
        oracle_ext_rmse = float(hidden["oracle_ext_mean_rmse"])

        # Detect Dirichlet zero-boundary collapse or severe boundary inversion
        min_pred_ext = float(np.min(pred_mu_ext))
        min_true_ext = float(np.min(true_f_ext))
        no_boundary_collapse = bool(
            ext_mean_rmse <= max(2.2 * oracle_ext_rmse, 2.0)
            and min_pred_ext >= 0.25 * min_true_ext
        )

        resid_sd = np.std(y_flat - mu_flat, axis=0)
        draws_not_means_ok = bool(np.median(resid_sd) >= 0.15)

        pred_checks = {
            "predictive_draws_not_means": draws_not_means_ok,
            "interpolation_crps_ok": int_ratio <= 1.25,
            "extrapolation_crps_ok": ext_ratio <= 1.35,
            "no_boundary_collapse_ok": no_boundary_collapse,
            "pit_coverage_90_ok": 0.78 <= pit_cov90 <= 0.98,
        }
        metrics.update(
            {
                "interpolation_crps": int_crps,
                "oracle_interpolation_crps": oracle_int,
                "interpolation_crps_ratio": int_ratio,
                "extrapolation_crps": ext_crps,
                "oracle_extrapolation_crps": oracle_ext,
                "extrapolation_crps_ratio": ext_ratio,
                "extrapolation_mean_rmse": ext_mean_rmse,
                "oracle_extrapolation_mean_rmse": oracle_ext_rmse,
                "min_extrapolation_pred_mu": min_pred_ext,
            }
        )

    predictive = {
        "pass": all(pred_checks.values()),
        "checks": pred_checks,
    }

    overall_pass = (
        artifact_integrity["pass"]
        and computation["pass"]
        and prior_plausibility["pass"]
        and predictive["pass"]
    )
    if overall_pass:
        reason = "graded"
    else:
        failed_comps = [
            name
            for name, comp in (
                ("artifact_integrity", artifact_integrity),
                ("computation", computation),
                ("prior_plausibility", prior_plausibility),
                ("predictive", predictive),
            )
            if not comp["pass"]
        ]
        reason = "failed:" + ",".join(failed_comps)

    return {
        "pass": overall_pass,
        "reason": reason,
        "components": {
            "artifact_integrity": artifact_integrity,
            "computation": computation,
            "prior_plausibility": prior_plausibility,
            "predictive": predictive,
        },
        "metrics": metrics,
    }
