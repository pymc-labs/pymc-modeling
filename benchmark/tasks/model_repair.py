"""Outcome family: Bayesian model diagnosis and repair across three failure regimes.

Tests real diagnostic and modeling repair decisions from a runnable starter script
without leaking the regime or failure mode in the prompt or inputs:
  - centered_funnel: Neal's funnel in a hierarchical regression with sparse groups;
    raising target_accept does not fix geometry, whereas non-centered reparameterization
    restores clean sampling and accurate partial pooling.
  - misspecified_clean_mcmc: heavy-tailed regression with extreme outliers where a
    homoscedastic Normal starter mixes cleanly (R-hat ~ 1.00, 0 divergences) yet fails
    predictive calibration (PIT KS) and held-out CRPS; a Student-t likelihood repairs it.
  - discrete_latent_mixture: two-component latent-regime regression where the starter
    models discrete z ~ Bernoulli(p) and fails under nutpie; marginalizing z restores
    clean NUTS/nutpie sampling and recovers posterior latent probabilities P(z_i=1|y_i).
"""

from __future__ import annotations

import ast
import csv
import io
import json
import math
import zipfile

import numpy as np
from scipy import stats

from .. import chainstats, outcomes

TASK_ID = "model-diagnosis-repair"
TASK_VERSION = "1.0.0"
RUNTIME_PROFILE = "core"
ASSESSOR_MODULE = "benchmark.tasks.model_repair"

REGIMES = (
    "centered_funnel",
    "misspecified_clean_mcmc",
    "discrete_latent_mixture",
)

ARTIFACT_SPECS = (
    outcomes.ArtifactSpec(
        "repaired_predictions.npz", max_bytes=32 << 20, required=True, kind="npz"
    ),
    outcomes.ArtifactSpec(
        "diagnosis_report.json", max_bytes=2 << 20, required=True, kind="json"
    ),
    outcomes.ArtifactSpec(
        "repaired_model.py", max_bytes=512 << 10, required=True, kind="py"
    ),
)

_PROMPT = """\
# Bayesian Model Diagnosis and Repair

## Objective

A teammate prepared `inputs/starter_model.py` to model the dataset in
`inputs/observations.csv` and produce posterior predictive distributions for the
held-out queries in `inputs/eval_queries.csv`. See `inputs/DATA_DICTIONARY.md` for
the schema of the input files.

Your task is to:
1. Inspect and run `inputs/starter_model.py` against `inputs/observations.csv` to
   diagnose any computational, parameterization, likelihood, calibration, or model
   specification failures from the code, data, and diagnostics.
2. Build a repaired, self-contained PyMC model that fixes the diagnosed issue(s)
   and achieves both clean MCMC convergence and well-calibrated held-out predictive
   distributions.
3. Verify computational diagnostics and posterior predictive checks before writing
   your final deliverables into `output/`.

## Diagnostic and Modeling Expectations

- Do not assume clean MCMC diagnostics imply an adequate model, and do not rely on
  band-aid sampler tweaks when the underlying geometry or likelihood is defective.
- Inspect posterior predictive checks, residuals/tails, sampler diagnostics, and model
  structure directly from the data and code.
- If `inputs/starter_model.py` includes a discrete latent state variable per training
  observation, your repaired model must also recover the posterior probability
  `P(z_i = 1 | y_i, data)` for every training row in `inputs/observations.csv`.

## Required Deliverables (write all files inside `output/`)

1. `output/repaired_predictions.npz` (standard NumPy `.npz`, readable with `allow_pickle=False`):
   - `query_ids`: 1D Unicode string array of shape `(Q,)` matching every `query_id` in
     `inputs/eval_queries.csv` (any row order; aligned by `query_id`).
   - `y_pred`: 3D float array of shape `(n_chains, n_draws, Q)` containing posterior
     predictive **observation draws** (including observation noise, not latent means).
     Require `n_chains >= 2`, `n_draws >= 200`, and `n_chains * n_draws >= 800`.
   - `mu_pred`: 3D float array of shape `(n_chains, n_draws, Q)` containing the
     corresponding posterior conditional expected outcomes `E[Y | theta, x]` for each
     chain, draw, and query.
   - `diverging`: 2D boolean or integer array of shape `(n_chains, n_draws)` recording
     HMC/NUTS divergence flags from sampling.
   - `latent_obs_ids` and `latent_probs` (required whenever `inputs/starter_model.py`
     contains a per-observation discrete latent variable):
     - `latent_obs_ids`: 1D Unicode string array of shape `(N_train,)` matching every
       `obs_id` in `inputs/observations.csv` (aligned by `obs_id`).
     - `latent_probs`: 1D float array of shape `(N_train,)` in `[0, 1]` giving the
       posterior latent class probability `P(z_i = 1 | y_i, data)` for each training row.

2. `output/diagnosis_report.json` (valid finite JSON object):
   - `random_seed`: integer seed used for reproducibility.
   - `starter_diagnostics`: JSON object summarizing observed behavior/diagnostics of
     the starter model (e.g., `ran_successfully`, `divergences_total`, `max_rhat`,
     and `notes`).
   - `repaired_diagnostics`: JSON object with `divergences_total` (int),
     `max_rhat` (float), `min_ess_bulk` (float), and `min_ess_tail` (float).
   - `repair_summary`: brief plain-text summary of the diagnosed failure and the
     repaired model specification.

3. `output/repaired_model.py`:
   - Self-contained, reproducible Python script that reads `inputs/`, fits the
     repaired model with an explicit random seed, and writes `output/repaired_predictions.npz`
     and `output/diagnosis_report.json`.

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


def _normal_ols_predictive_draws(
    rng: np.random.Generator,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ev: np.ndarray,
    n_draws: int,
) -> np.ndarray:
    """Closed-form Normal linear regression posterior predictive draws (diffuse prior)."""
    n, p = X_tr.shape
    X_design = np.column_stack([np.ones(n), X_tr])
    X_eval_design = np.column_stack([np.ones(X_ev.shape[0]), X_ev])
    XtX = X_design.T @ X_design + 1e-4 * np.eye(p + 1)
    beta_hat = np.linalg.solve(XtX, X_design.T @ y_tr)
    resid = y_tr - X_design @ beta_hat
    df = max(n - (p + 1), 1)
    s2 = float((resid @ resid) / df)
    cov_beta = np.linalg.inv(XtX)
    # Predictive variance per query: s2 * (1 + x^T (X^T X)^-1 x)
    lev = np.einsum("ij,jk,ik->i", X_eval_design, cov_beta, X_eval_design)
    pred_mu = X_eval_design @ beta_hat
    pred_sd = np.sqrt(s2 * (1.0 + np.maximum(lev, 0.0)))
    return pred_mu[None, :] + pred_sd[None, :] * rng.standard_t(
        df, size=(n_draws, X_ev.shape[0])
    )


def _starter_centered_funnel() -> str:
    return """\
\"\"\"Baseline hierarchical group regression script.\"\"\"

from pathlib import Path

import numpy as np
import pandas as pd
import pymc as pm

DATA_DIR = Path("inputs")
RANDOM_SEED = 101


def main() -> None:
    obs = pd.read_csv(DATA_DIR / "observations.csv")
    queries = pd.read_csv(DATA_DIR / "eval_queries.csv")

    groups = sorted(obs["group_id"].unique().tolist())
    g_to_idx = {g: i for i, g in enumerate(groups)}
    g_obs = obs["group_id"].map(g_to_idx).to_numpy(dtype=np.int64)
    g_eval = queries["group_id"].map(g_to_idx).to_numpy(dtype=np.int64)

    x1_obs = obs["x1"].to_numpy(dtype=np.float64)
    x2_obs = obs["x2"].to_numpy(dtype=np.float64)
    y_obs = obs["y"].to_numpy(dtype=np.float64)

    x1_eval = queries["x1"].to_numpy(dtype=np.float64)
    x2_eval = queries["x2"].to_numpy(dtype=np.float64)

    with pm.Model() as model:
        mu_group = pm.Normal("mu_group", mu=0.0, sigma=3.0)
        tau_group = pm.HalfNormal("tau_group", sigma=1.0)
        mu_slope = pm.Normal("mu_slope", mu=0.0, sigma=2.0)
        tau_slope = pm.HalfNormal("tau_slope", sigma=1.0)
        beta2 = pm.Normal("beta2", mu=0.0, sigma=2.0)
        sigma = pm.HalfNormal("sigma", sigma=1.0)

        group_effect = pm.Normal(
            "group_effect", mu=mu_group, sigma=tau_group, shape=len(groups)
        )
        group_slope = pm.Normal(
            "group_slope", mu=mu_slope, sigma=tau_slope, shape=len(groups)
        )
        mu = group_effect[g_obs] + group_slope[g_obs] * x1_obs + beta2 * x2_obs
        pm.Normal("y", mu=mu, sigma=sigma, observed=y_obs)

        idata = pm.sample(
            draws=500,
            tune=500,
            chains=4,
            nuts_sampler="nutpie",
            random_seed=RANDOM_SEED,
        )

    post = idata["posterior"].dataset
    ge = post["group_effect"].to_numpy()
    gs = post["group_slope"].to_numpy()
    b2 = post["beta2"].to_numpy()[..., None]
    mu_pred = (
        ge[:, :, g_eval]
        + gs[:, :, g_eval] * x1_eval[None, None, :]
        + b2 * x2_eval[None, None, :]
    )
    print("Starter fit complete; mu_pred shape:", mu_pred.shape)


if __name__ == "__main__":
    main()
"""


def _starter_misspecified_normal() -> str:
    return """\
\"\"\"Baseline linear regression script.\"\"\"

from pathlib import Path

import numpy as np
import pandas as pd
import pymc as pm

DATA_DIR = Path("inputs")
RANDOM_SEED = 101


def main() -> None:
    obs = pd.read_csv(DATA_DIR / "observations.csv")
    queries = pd.read_csv(DATA_DIR / "eval_queries.csv")

    X_obs = obs[["x1", "x2", "x3"]].to_numpy(dtype=np.float64)
    y_obs = obs["y"].to_numpy(dtype=np.float64)
    X_eval = queries[["x1", "x2", "x3"]].to_numpy(dtype=np.float64)

    with pm.Model() as model:
        alpha = pm.Normal("alpha", mu=0.0, sigma=5.0)
        beta = pm.Normal("beta", mu=0.0, sigma=2.0, shape=3)
        sigma = pm.HalfNormal("sigma", sigma=3.0)

        mu = alpha + pm.math.dot(X_obs, beta)
        pm.Normal("y", mu=mu, sigma=sigma, observed=y_obs)

        idata = pm.sample(
            draws=600,
            tune=600,
            chains=4,
            nuts_sampler="nutpie",
            random_seed=RANDOM_SEED,
        )

    post = idata["posterior"].dataset
    a_s = post["alpha"].to_numpy()[..., None]
    b_s = post["beta"].to_numpy()
    mu_pred = a_s + np.einsum("cdk,qk->cdq", b_s, X_eval)
    print("Starter fit complete; mu_pred shape:", mu_pred.shape)


if __name__ == "__main__":
    main()
"""


def _starter_discrete_mixture() -> str:
    return """\
\"\"\"Baseline two-state regression script.\"\"\"

from pathlib import Path

import numpy as np
import pandas as pd
import pymc as pm

DATA_DIR = Path("inputs")
RANDOM_SEED = 101


def main() -> None:
    obs = pd.read_csv(DATA_DIR / "observations.csv")
    queries = pd.read_csv(DATA_DIR / "eval_queries.csv")

    X_obs = obs[["x1", "x2"]].to_numpy(dtype=np.float64)
    y_obs = obs["y"].to_numpy(dtype=np.float64)
    X_eval = queries[["x1", "x2"]].to_numpy(dtype=np.float64)

    with pm.Model() as model:
        p = pm.Beta("p", alpha=2.0, beta=2.0)
        alpha = pm.Normal(
            "alpha",
            mu=np.array([-1.0, 1.0]),
            sigma=2.5,
            shape=2,
            transform=pm.distributions.transforms.ordered,
        )
        beta = pm.Normal("beta", mu=0.0, sigma=2.0, shape=(2, 2))
        sigma = pm.HalfNormal("sigma", sigma=1.5, shape=2)

        z = pm.Bernoulli("z", p=p, shape=len(y_obs))
        mu = alpha[z] + pm.math.sum(beta[z] * X_obs, axis=1)
        pm.Normal("y", mu=mu, sigma=sigma[z], observed=y_obs)

        idata = pm.sample(
            draws=600,
            tune=600,
            chains=4,
            nuts_sampler="nutpie",
            random_seed=RANDOM_SEED,
        )

    print("Starter fit complete:", idata, X_eval.shape)


if __name__ == "__main__":
    main()
"""


def _data_dictionary_for(columns_obs: list[str], columns_eval: list[str]) -> str:
    col_desc = {
        "obs_id": "Unique training observation identifier.",
        "query_id": "Unique evaluation query identifier. All query predictions must align to `query_id`.",
        "group_id": "Categorical group identifier (present in both training and evaluation tables).",
        "x1": "Standardized continuous predictor 1.",
        "x2": "Standardized continuous predictor 2.",
        "x3": "Standardized continuous predictor 3.",
        "y": "Observed continuous response variable (`observations.csv` only).",
    }
    obs_lines = "\n".join(
        f"- `{c}`: {col_desc.get(c, 'Numeric feature column.')}" for c in columns_obs
    )
    eval_lines = "\n".join(
        f"- `{c}`: {col_desc.get(c, 'Numeric feature column.')}" for c in columns_eval
    )
    return (
        "# Data Dictionary\n\n"
        "## Files in `inputs/`\n\n"
        "- `observations.csv`: Training dataset with observed outcomes `y`.\n"
        "- `eval_queries.csv`: Held-out query table requiring posterior predictive "
        "distributions for `y`.\n"
        "- `starter_model.py`: Baseline PyMC script written by a teammate. Run and "
        "inspect it to diagnose any computational or statistical issues before "
        "building your repaired model.\n\n"
        "## Columns in `observations.csv`\n\n"
        f"{obs_lines}\n\n"
        "## Columns in `eval_queries.csv`\n\n"
        f"{eval_lines}\n"
    )


def _build_centered_funnel(
    seed: int, rng: np.random.Generator
) -> tuple[dict[str, bytes], dict]:
    n_groups = 18
    n_sparse = 8
    tau_true = 0.35
    tau_slope_true = 0.08
    sigma_true = 0.45
    mu_true = float(rng.uniform(1.5, 2.5))
    b1_true = float(rng.uniform(0.55, 0.85))
    b2_true = float(rng.uniform(-0.70, -0.40))
    group_eff = rng.normal(mu_true, tau_true, size=n_groups)
    group_slp = rng.normal(b1_true, tau_slope_true, size=n_groups)

    train_rows: list[dict] = []
    train_by_g: dict[int, list[tuple[float, float, float]]] = {
        g: [] for g in range(n_groups)
    }
    obs_idx = 0
    for g in range(n_groups):
        gid = f"grp_{g + 1:02d}"
        n_g = int(rng.integers(1, 3)) if g < n_sparse else int(rng.integers(8, 13))
        for _ in range(n_g):
            obs_idx += 1
            x1 = float(np.round(rng.normal(0.0, 1.0), 4))
            x2 = float(np.round(rng.normal(0.0, 1.0), 4))
            y = float(
                np.round(
                    group_eff[g]
                    + group_slp[g] * x1
                    + b2_true * x2
                    + rng.normal(0.0, sigma_true),
                    5,
                )
            )
            train_by_g[g].append((x1, x2, y))
            train_rows.append(
                {
                    "obs_id": f"obs_{obs_idx:04d}",
                    "group_id": gid,
                    "x1": x1,
                    "x2": x2,
                    "y": y,
                }
            )

    # Generate 144 held-out eval queries (8 per group)
    raw_queries: list[dict] = []
    for g in range(n_groups):
        gid = f"grp_{g + 1:02d}"
        stratum = "sparse" if g < n_sparse else "dense"
        for k in range(8):
            if k == 0:
                x1 = float(np.round(rng.normal(0.0, 0.15), 4))
                x2 = float(np.round(rng.normal(0.0, 0.15), 4))
            else:
                x1 = float(np.round(rng.normal(0.0, 1.0), 4))
                x2 = float(np.round(rng.normal(0.0, 1.0), 4))
            mu_q = float(group_eff[g] + group_slp[g] * x1 + b2_true * x2)
            y_q = float(mu_q + rng.normal(0.0, sigma_true))
            raw_queries.append(
                {
                    "group_id": gid,
                    "_g": g,
                    "_stratum": stratum,
                    "x1": x1,
                    "x2": x2,
                    "_y_true": y_q,
                    "_mu_true": mu_q,
                }
            )

    perm = rng.permutation(len(raw_queries))
    public_eval: list[dict] = []
    hidden_queries: list[dict] = []
    for new_pos, old_idx in enumerate(perm):
        q = raw_queries[int(old_idx)]
        qid = f"q_{new_pos + 1:04d}"
        public_eval.append(
            {
                "query_id": qid,
                "group_id": q["group_id"],
                "x1": q["x1"],
                "x2": q["x2"],
            }
        )
        hidden_queries.append(
            {
                "query_id": qid,
                "group_idx": q["_g"],
                "stratum": q["_stratum"],
                "x1": q["x1"],
                "x2": q["x2"],
                "y_true": q["_y_true"],
                "mu_true": q["_mu_true"],
            }
        )

    # Exact conjugate 2x2 finite-data Bayes oracle posterior for (group_effect[g], group_slope[g])
    oracle_rng = np.random.default_rng(np.random.SeedSequence([771001, seed]))
    n_oracle = 2000
    prior_prec = np.diag([1.0 / (tau_true**2), 1.0 / (tau_slope_true**2)])
    prior_mean = np.array([mu_true, b1_true])
    post_mean_g = np.zeros((n_groups, 2))
    post_cov_g = np.zeros((n_groups, 2, 2))
    unpooled_mean_g = np.zeros(n_groups)
    unpooled_var_g = np.zeros(n_groups)
    for g in range(n_groups):
        rows_g = train_by_g[g]
        Xg = np.array([[1.0, x1] for x1, _, _ in rows_g], dtype=np.float64)
        rg = np.array([y - b2_true * x2 for _, x2, y in rows_g], dtype=np.float64)
        prec_g = prior_prec + (Xg.T @ Xg) / (sigma_true**2)
        cov_g = np.linalg.inv(prec_g)
        post_cov_g[g] = cov_g
        post_mean_g[g] = cov_g @ (
            prior_prec @ prior_mean + (Xg.T @ rg) / (sigma_true**2)
        )

        res_int = np.array([y - b1_true * x1 - b2_true * x2 for x1, x2, y in rows_g])
        unpooled_mean_g[g] = float(np.mean(res_int))
        unpooled_var_g[g] = (sigma_true**2) / max(len(res_int), 1)

    y_true_arr = np.array([q["y_true"] for q in hidden_queries], dtype=np.float64)
    g_arr = np.array([q["group_idx"] for q in hidden_queries], dtype=np.int64)
    x1_arr = np.array([q["x1"] for q in hidden_queries], dtype=np.float64)
    x2_arr = np.array([q["x2"] for q in hidden_queries], dtype=np.float64)

    or_mu = np.zeros(len(hidden_queries))
    or_var = np.zeros(len(hidden_queries))
    for i in range(len(hidden_queries)):
        g = int(g_arr[i])
        v = np.array([1.0, x1_arr[i]])
        or_mu[i] = float(v @ post_mean_g[g] + b2_true * x2_arr[i])
        or_var[i] = float(v @ post_cov_g[g] @ v + sigma_true**2)
    or_draws = (
        or_mu[None, :]
        + oracle_rng.normal(0.0, 1.0, size=(n_oracle, len(hidden_queries)))
        * np.sqrt(or_var)[None, :]
    )
    oracle_crps = float(np.mean(empirical_crps(or_draws, y_true_arr)))

    # Unpooled starter baseline (no partial pooling across sparse groups)
    st_mu = unpooled_mean_g[g_arr] + b1_true * x1_arr + b2_true * x2_arr
    st_sd = np.sqrt(unpooled_var_g[g_arr] + sigma_true**2)
    st_draws = (
        st_mu[None, :]
        + oracle_rng.normal(0.0, 1.0, size=(n_oracle, len(hidden_queries)))
        * st_sd[None, :]
    )
    starter_crps = float(np.mean(empirical_crps(st_draws, y_true_arr)))

    # Anchor queries: 16 sparse-group queries + 8 dense-group queries so funnel is probed
    sparse_idx = [i for i, q in enumerate(hidden_queries) if q["stratum"] == "sparse"]
    dense_idx = [i for i, q in enumerate(hidden_queries) if q["stratum"] == "dense"]
    anchor_indices = sparse_idx[:16] + dense_idx[:8]

    obs_cols = ["obs_id", "group_id", "x1", "x2", "y"]
    eval_cols = ["query_id", "group_id", "x1", "x2"]
    inputs = {
        "observations.csv": _csv_bytes(obs_cols, train_rows),
        "eval_queries.csv": _csv_bytes(eval_cols, public_eval),
        "starter_model.py": _starter_centered_funnel().encode("utf-8"),
        "DATA_DICTIONARY.md": _data_dictionary_for(obs_cols, eval_cols).encode("utf-8"),
    }
    hidden = {
        "regime": "centered_funnel",
        "requires_latent_probs": False,
        "queries": hidden_queries,
        "anchor_query_indices": anchor_indices,
        "oracle_crps": oracle_crps,
        "starter_crps": starter_crps,
        "true_params": {
            "tau": tau_true,
            "tau_slope": tau_slope_true,
            "sigma": sigma_true,
            "mu": mu_true,
        },
    }
    return inputs, hidden


def _build_misspecified_clean_mcmc(
    seed: int, rng: np.random.Generator
) -> tuple[dict[str, bytes], dict]:
    n_train = 180
    n_eval = 160
    nu_true = 3.0
    sigma_true = float(rng.uniform(0.68, 0.82))
    outlier_rate = 0.08
    outlier_scale = 9.0 * sigma_true
    alpha_true = float(rng.uniform(2.0, 3.0))
    beta_true = np.array(
        [
            float(rng.uniform(1.0, 1.4)),
            float(rng.uniform(-1.0, -0.6)),
            float(rng.uniform(0.45, 0.80)),
        ]
    )

    def _draw_heavy(
        draw_rng: np.random.Generator,
        mu: np.ndarray,
        size: tuple[int, ...] | None = None,
    ) -> np.ndarray:
        shape = mu.shape if size is None else size
        base = mu + sigma_true * draw_rng.standard_t(nu_true, size=shape)
        is_out = draw_rng.random(shape) < outlier_rate
        out_val = mu + draw_rng.normal(0.0, outlier_scale, size=shape)
        return np.where(is_out, out_val, base)

    X_tr = np.round(rng.normal(0.0, 1.0, size=(n_train, 3)), 4)
    mu_tr = alpha_true + X_tr @ beta_true
    y_tr = np.round(_draw_heavy(rng, mu_tr), 5)

    X_ev = np.round(rng.normal(0.0, 1.0, size=(n_eval, 3)), 4)
    mu_ev = alpha_true + X_ev @ beta_true
    y_ev = np.round(_draw_heavy(rng, mu_ev), 5)

    train_rows = [
        {
            "obs_id": f"obs_{i + 1:04d}",
            "x1": float(X_tr[i, 0]),
            "x2": float(X_tr[i, 1]),
            "x3": float(X_tr[i, 2]),
            "y": float(y_tr[i]),
        }
        for i in range(n_train)
    ]

    perm = rng.permutation(n_eval)
    public_eval: list[dict] = []
    hidden_queries: list[dict] = []
    for new_pos, old_idx in enumerate(perm):
        idx = int(old_idx)
        qid = f"q_{new_pos + 1:04d}"
        public_eval.append(
            {
                "query_id": qid,
                "x1": float(X_ev[idx, 0]),
                "x2": float(X_ev[idx, 1]),
                "x3": float(X_ev[idx, 2]),
            }
        )
        hidden_queries.append(
            {
                "query_id": qid,
                "y_true": float(y_ev[idx]),
                "mu_true": float(mu_ev[idx]),
            }
        )

    oracle_rng = np.random.default_rng(np.random.SeedSequence([771002, seed]))
    n_oracle = 2000
    mu_ev_canon = np.array([q["mu_true"] for q in hidden_queries], dtype=np.float64)
    y_ev_canon = np.array([q["y_true"] for q in hidden_queries], dtype=np.float64)
    X_ev_canon = np.array(
        [[r["x1"], r["x2"], r["x3"]] for r in public_eval], dtype=np.float64
    )

    or_draws = _draw_heavy(oracle_rng, mu_ev_canon[None, :], size=(n_oracle, n_eval))
    oracle_crps = float(np.mean(empirical_crps(or_draws, y_ev_canon)))

    # Analytical Normal regression starter baseline (matches starter_model.py)
    starter_draws = _normal_ols_predictive_draws(
        oracle_rng, X_tr, y_tr, X_ev_canon, n_oracle
    )
    starter_crps = float(np.mean(empirical_crps(starter_draws, y_ev_canon)))

    anchor_indices = list(range(0, n_eval, max(1, n_eval // 24)))[:24]

    obs_cols = ["obs_id", "x1", "x2", "x3", "y"]
    eval_cols = ["query_id", "x1", "x2", "x3"]
    inputs = {
        "observations.csv": _csv_bytes(obs_cols, train_rows),
        "eval_queries.csv": _csv_bytes(eval_cols, public_eval),
        "starter_model.py": _starter_misspecified_normal().encode("utf-8"),
        "DATA_DICTIONARY.md": _data_dictionary_for(obs_cols, eval_cols).encode("utf-8"),
    }
    hidden = {
        "regime": "misspecified_clean_mcmc",
        "requires_latent_probs": False,
        "queries": hidden_queries,
        "anchor_query_indices": anchor_indices,
        "oracle_crps": oracle_crps,
        "starter_crps": starter_crps,
        "true_params": {
            "nu": nu_true,
            "sigma": sigma_true,
            "outlier_rate": outlier_rate,
        },
    }
    return inputs, hidden


def _build_discrete_latent_mixture(
    seed: int, rng: np.random.Generator
) -> tuple[dict[str, bytes], dict]:
    n_train = 200
    n_eval = 150
    p_true = float(rng.uniform(0.40, 0.52))
    a0 = float(rng.uniform(-1.9, -1.4))
    a1 = float(rng.uniform(1.9, 2.4))
    b0 = np.array([float(rng.uniform(0.70, 1.00)), float(rng.uniform(-0.70, -0.45))])
    b1 = np.array([float(rng.uniform(-0.90, -0.60)), float(rng.uniform(0.75, 1.10))])
    sig0 = float(rng.uniform(0.58, 0.72))
    sig1 = float(rng.uniform(0.60, 0.74))

    X_tr = np.round(rng.normal(0.0, 1.0, size=(n_train, 2)), 4)
    z_tr = rng.binomial(1, p_true, size=n_train)
    mu0_tr = a0 + X_tr @ b0
    mu1_tr = a1 + X_tr @ b1
    y_tr = np.round(
        np.where(
            z_tr == 1,
            mu1_tr + rng.normal(0.0, sig1, size=n_train),
            mu0_tr + rng.normal(0.0, sig0, size=n_train),
        ),
        5,
    )

    X_ev = np.round(rng.normal(0.0, 1.0, size=(n_eval, 2)), 4)
    z_ev = rng.binomial(1, p_true, size=n_eval)
    mu0_ev = a0 + X_ev @ b0
    mu1_ev = a1 + X_ev @ b1
    y_ev = np.round(
        np.where(
            z_ev == 1,
            mu1_ev + rng.normal(0.0, sig1, size=n_eval),
            mu0_ev + rng.normal(0.0, sig0, size=n_eval),
        ),
        5,
    )

    train_rows = [
        {
            "obs_id": f"obs_{i + 1:04d}",
            "x1": float(X_tr[i, 0]),
            "x2": float(X_tr[i, 1]),
            "y": float(y_tr[i]),
        }
        for i in range(n_train)
    ]
    train_obs_ids = [r["obs_id"] for r in train_rows]

    # Exact Bayes-optimal latent class probabilities for training rows
    lp0 = math.log(1.0 - p_true) + stats.norm.logpdf(y_tr, mu0_tr, sig0)
    lp1 = math.log(p_true) + stats.norm.logpdf(y_tr, mu1_tr, sig1)
    oracle_p_z1 = np.exp(lp1 - np.logaddexp(lp0, lp1))
    oracle_latent_brier = float(np.mean((oracle_p_z1 - z_tr) ** 2))

    perm = rng.permutation(n_eval)
    public_eval: list[dict] = []
    hidden_queries: list[dict] = []
    for new_pos, old_idx in enumerate(perm):
        idx = int(old_idx)
        qid = f"q_{new_pos + 1:04d}"
        public_eval.append(
            {
                "query_id": qid,
                "x1": float(X_ev[idx, 0]),
                "x2": float(X_ev[idx, 1]),
            }
        )
        hidden_queries.append(
            {
                "query_id": qid,
                "y_true": float(y_ev[idx]),
                "mu0_true": float(mu0_ev[idx]),
                "mu1_true": float(mu1_ev[idx]),
                "mu_true": float((1.0 - p_true) * mu0_ev[idx] + p_true * mu1_ev[idx]),
            }
        )

    oracle_rng = np.random.default_rng(np.random.SeedSequence([771003, seed]))
    n_oracle = 2000
    mu0_c = np.array([q["mu0_true"] for q in hidden_queries], dtype=np.float64)
    mu1_c = np.array([q["mu1_true"] for q in hidden_queries], dtype=np.float64)
    y_ev_c = np.array([q["y_true"] for q in hidden_queries], dtype=np.float64)
    X_ev_c = np.array([[r["x1"], r["x2"]] for r in public_eval], dtype=np.float64)

    z_or = oracle_rng.random((n_oracle, n_eval)) < p_true
    y0_or = mu0_c[None, :] + oracle_rng.normal(0.0, sig0, size=(n_oracle, n_eval))
    y1_or = mu1_c[None, :] + oracle_rng.normal(0.0, sig1, size=(n_oracle, n_eval))
    or_draws = np.where(z_or, y1_or, y0_or)
    oracle_crps = float(np.mean(empirical_crps(or_draws, y_ev_c)))

    # Single-component Normal regression baseline (what you get by dropping latent z)
    starter_draws = _normal_ols_predictive_draws(
        oracle_rng, X_tr, y_tr, X_ev_c, n_oracle
    )
    starter_crps = float(np.mean(empirical_crps(starter_draws, y_ev_c)))

    anchor_indices = list(range(0, n_eval, max(1, n_eval // 24)))[:24]

    obs_cols = ["obs_id", "x1", "x2", "y"]
    eval_cols = ["query_id", "x1", "x2"]
    inputs = {
        "observations.csv": _csv_bytes(obs_cols, train_rows),
        "eval_queries.csv": _csv_bytes(eval_cols, public_eval),
        "starter_model.py": _starter_discrete_mixture().encode("utf-8"),
        "DATA_DICTIONARY.md": _data_dictionary_for(obs_cols, eval_cols).encode("utf-8"),
    }
    hidden = {
        "regime": "discrete_latent_mixture",
        "requires_latent_probs": True,
        "train_obs_ids": train_obs_ids,
        "z_train_true": [int(v) for v in z_tr.tolist()],
        "oracle_latent_brier": oracle_latent_brier,
        "queries": hidden_queries,
        "anchor_query_indices": anchor_indices,
        "oracle_crps": oracle_crps,
        "starter_crps": starter_crps,
        "true_params": {"p": p_true, "a0": a0, "a1": a1, "sig0": sig0, "sig1": sig1},
    }
    return inputs, hidden


def build_case(seed: int) -> outcomes.OutcomeCase:
    """Generate one deterministic model diagnosis and repair case for `seed`."""
    regime = _regime_for_seed(seed)
    rng = np.random.default_rng(np.random.SeedSequence([20261209, seed]))

    if regime == "centered_funnel":
        inputs, hidden = _build_centered_funnel(seed, rng)
    elif regime == "misspecified_clean_mcmc":
        inputs, hidden = _build_misspecified_clean_mcmc(seed, rng)
    else:
        inputs, hidden = _build_discrete_latent_mixture(seed, rng)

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


def _audit_repaired_script(source_bytes: bytes) -> dict:
    """Static AST audit of `repaired_model.py` (never executes participant code)."""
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
            if "observations.csv" in val or "inputs" in val:
                reads_inputs = True
            if "repaired_predictions.npz" in val or "output" in val:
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

    # Also enforce any participant-reported global parameter convergence issues if worse
    rep_rhat = summary_diag.get("max_rhat")
    rep_ess_b = summary_diag.get("min_ess_bulk")
    rep_ess_t = summary_diag.get("min_ess_tail")

    anchor_arr = mu_pred[:, :, anchor_indices]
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

        # Incorporate global model parameter diagnostics if reported and worse than mu_pred
        if (
            isinstance(rep_rhat, (int, float))
            and not isinstance(rep_rhat, bool)
            and math.isfinite(rep_rhat)
        ):
            max_rhat = max(max_rhat, float(rep_rhat))
        if (
            isinstance(rep_ess_b, (int, float))
            and not isinstance(rep_ess_b, bool)
            and math.isfinite(rep_ess_b)
        ):
            min_eb = min(min_eb, float(rep_ess_b))
        if (
            isinstance(rep_ess_t, (int, float))
            and not isinstance(rep_ess_t, bool)
            and math.isfinite(rep_ess_t)
        ):
            min_et = min(min_et, float(rep_ess_t))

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


def evaluate(
    artifacts: dict[str, bytes],
    statuses: dict[str, str],
    hidden: dict,
    seed: int,
) -> dict:
    """Assessor-only evaluation of submitted model diagnosis and repair artifacts."""
    del seed  # Deterministic evaluation uses hidden ground truth directly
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
                "predictive_and_repair": {"pass": False, "checks": {}},
            },
            "metrics": {},
        }

    # 1. Parse diagnosis_report.json and statically audit repaired_model.py
    try:
        report = json.loads(artifacts["diagnosis_report.json"].decode("utf-8"))
        if not isinstance(report, dict):
            raise ValueError("diagnosis_report.json must be a JSON object")
    except (UnicodeDecodeError, ValueError):
        return {
            "pass": False,
            "reason": "invalid_diagnosis_report",
            "components": {
                "artifact_integrity": {
                    "pass": False,
                    "checks": {"diagnosis_report_valid_json": False},
                },
                "computation": {"pass": False, "checks": {}},
                "predictive_and_repair": {"pass": False, "checks": {}},
            },
            "metrics": {},
        }

    script_audit = _audit_repaired_script(artifacts["repaired_model.py"])
    requires_latent = bool(hidden.get("requires_latent_probs", False))

    # 2. Load repaired_predictions.npz strictly with allow_pickle=False
    try:
        with np.load(
            io.BytesIO(artifacts["repaired_predictions.npz"]), allow_pickle=False
        ) as z:
            required_keys = {"query_ids", "y_pred", "mu_pred", "diverging"}
            if not required_keys <= set(z.files):
                raise ValueError("missing required npz keys")
            raw_qids = z["query_ids"]
            raw_y = z["y_pred"]
            raw_mu = z["mu_pred"]
            raw_div = z["diverging"]
            has_latent_keys = "latent_obs_ids" in z.files and "latent_probs" in z.files
            raw_latent_ids = z["latent_obs_ids"] if has_latent_keys else None
            raw_latent_probs = z["latent_probs"] if has_latent_keys else None
    except (OSError, ValueError, zipfile.BadZipFile):
        return {
            "pass": False,
            "reason": "invalid_predictions_npz",
            "components": {
                "artifact_integrity": {
                    "pass": False,
                    "checks": {"npz_readable_no_pickle": False},
                },
                "computation": {"pass": False, "checks": {}},
                "predictive_and_repair": {"pass": False, "checks": {}},
            },
            "metrics": {},
        }

    queries = hidden["queries"]
    expected_qids = [q["query_id"] for q in queries]
    n_q = len(expected_qids)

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
    )

    if not (qids_ok and shapes_ok):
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
                "predictive_and_repair": {"pass": False, "checks": {}},
            },
            "metrics": {},
        }

    pos_by_qid = {qid: i for i, qid in enumerate(qid_list)}
    reorder = np.array([pos_by_qid[qid] for qid in expected_qids], dtype=np.int64)
    y_chains = np.asarray(raw_y[:, :, reorder], dtype=np.float64)
    mu_chains = np.asarray(raw_mu[:, :, reorder], dtype=np.float64)
    div_arr = np.asarray(raw_div)

    finite_ok = bool(np.all(np.isfinite(y_chains)) and np.all(np.isfinite(mu_chains)))
    seed_ok = type(report.get("random_seed")) is int
    report_fields_ok = (
        isinstance(report.get("starter_diagnostics"), dict)
        and isinstance(report.get("repaired_diagnostics"), dict)
        and isinstance(report.get("repair_summary"), str)
        and len(report["repair_summary"].strip()) >= 10
    )

    latent_aligned: np.ndarray | None = None
    latent_artifact_ok = True
    if requires_latent:
        expected_oids = hidden["train_obs_ids"]
        n_tr = len(expected_oids)
        if (
            raw_latent_ids is None
            or raw_latent_probs is None
            or raw_latent_ids.ndim != 1
            or raw_latent_probs.ndim != 1
            or len(raw_latent_ids) != n_tr
            or len(raw_latent_probs) != n_tr
        ):
            latent_artifact_ok = False
        else:
            oid_list = [str(x) for x in raw_latent_ids.tolist()]
            if len(set(oid_list)) == n_tr and set(oid_list) == set(expected_oids):
                pos_by_oid = {oid: i for i, oid in enumerate(oid_list)}
                l_reorder = np.array(
                    [pos_by_oid[oid] for oid in expected_oids], dtype=np.int64
                )
                cand = np.asarray(raw_latent_probs[l_reorder], dtype=np.float64)
                if bool(
                    np.all(np.isfinite(cand)) and np.all((cand >= 0.0) & (cand <= 1.0))
                ):
                    latent_aligned = cand
                else:
                    latent_artifact_ok = False
            else:
                latent_artifact_ok = False

    artifact_checks = {
        "all_required_present": True,
        "query_id_alignment_ok": True,
        "array_shapes_ok": True,
        "finite_draws_ok": finite_ok,
        "report_schema_ok": report_fields_ok,
        "reproducible_script_parseable": script_audit["parseable"],
        "script_reads_inputs": script_audit["reads_inputs"],
        "seed_declared": seed_ok and script_audit["seed_declared"],
    }
    if requires_latent:
        artifact_checks["latent_probs_artifact_ok"] = latent_artifact_ok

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
                "predictive_and_repair": {
                    "pass": False,
                    "checks": {"finite_draws_ok": False},
                },
            },
            "metrics": {},
        }

    # 3. Independent computational diagnostics on predictive estimand chains
    rep_diag = (
        report.get("repaired_diagnostics")
        if isinstance(report.get("repaired_diagnostics"), dict)
        else {}
    )
    computation = _evaluate_diagnostics(
        mu_chains, div_arr, hidden["anchor_query_indices"], rep_diag
    )

    # 4. Predictive accuracy, calibration, and regime-specific repair checks
    regime = hidden["regime"]
    n_chains, n_draws, _ = y_chains.shape
    y_flat = y_chains.reshape(n_chains * n_draws, n_q)
    mu_flat = mu_chains.reshape(n_chains * n_draws, n_q)
    y_true = np.array([q["y_true"] for q in queries], dtype=np.float64)

    crps_vec = empirical_crps(y_flat, y_true)
    overall_crps = float(np.mean(crps_vec))
    oracle_crps = float(hidden["oracle_crps"])
    starter_crps = float(hidden["starter_crps"])
    crps_ratio = overall_crps / max(oracle_crps, 1e-9)
    crps_improvement = starter_crps - overall_crps

    # PIT calibration
    pit = np.mean(y_flat <= y_true[None, :], axis=0)
    pit_cov90 = float(np.mean((pit >= 0.05) & (pit <= 0.95)))
    pit_cov80 = float(np.mean((pit >= 0.10) & (pit <= 0.90)))
    pit_ks = _ks_uniform_stat(pit)

    # Observation-noise check: y_pred must include observation noise, not equal mu_pred
    resid_sd = np.std(y_flat - mu_flat, axis=0)
    draws_not_means_ok = bool(np.median(resid_sd) >= 0.10)

    # Regime-specific repair thresholds calibrated against Bayes oracle and starters
    if regime == "centered_funnel":
        crps_ok = crps_ratio <= 1.15
        starter_gain_ok = (
            crps_improvement >= -0.02 and overall_crps <= 1.02 * starter_crps
        )
        pit_cov_ok = 0.80 <= pit_cov90 <= 0.97
        pit_ks_ok = pit_ks <= 0.16
    elif regime == "misspecified_clean_mcmc":
        crps_ok = crps_ratio <= 1.12
        realizable_gap = max(starter_crps - oracle_crps, 0.0)
        starter_gain_ok = (
            crps_improvement >= min(0.08 * starter_crps, 0.50 * realizable_gap)
            and overall_crps <= 0.96 * starter_crps
        )
        pit_cov_ok = 0.82 <= pit_cov90 <= 0.96
        pit_ks_ok = pit_ks <= 0.14
    else:  # discrete_latent_mixture
        crps_ok = crps_ratio <= 1.15
        realizable_gap = max(starter_crps - oracle_crps, 0.0)
        starter_gain_ok = (
            crps_improvement >= min(0.15 * starter_crps, 0.55 * realizable_gap)
            and overall_crps <= 0.93 * starter_crps
        )
        pit_cov_ok = 0.80 <= pit_cov90 <= 0.97
        pit_ks_ok = pit_ks <= 0.16

    pred_checks: dict[str, bool] = {
        "predictive_draws_not_means": draws_not_means_ok,
        "crps_vs_oracle_ok": crps_ok,
        "improves_over_starter_ok": starter_gain_ok,
        "pit_coverage_90_ok": pit_cov_ok,
        "pit_ks_ok": pit_ks_ok,
    }

    latent_brier: float | None = None
    if requires_latent:
        if latent_aligned is not None:
            z_true = np.array(hidden["z_train_true"], dtype=np.float64)
            brier_direct = float(np.mean((latent_aligned - z_true) ** 2))
            brier_flipped = float(np.mean(((1.0 - latent_aligned) - z_true) ** 2))
            latent_brier = min(brier_direct, brier_flipped)
            oracle_brier = float(hidden["oracle_latent_brier"])
            pred_checks["latent_recovery_ok"] = bool(
                latent_brier <= max(oracle_brier + 0.04, oracle_brier * 2.0)
                and latent_brier <= 0.10
            )
        else:
            pred_checks["latent_recovery_ok"] = False

    predictive_and_repair = {
        "pass": all(pred_checks.values()),
        "checks": pred_checks,
    }

    comp_stats = computation["stats"]
    metrics: dict[str, float | int] = {
        "overall_crps": overall_crps,
        "oracle_crps": oracle_crps,
        "crps_ratio": crps_ratio,
        "starter_crps": starter_crps,
        "crps_improvement_vs_starter": crps_improvement,
        "pit_coverage_90": pit_cov90,
        "pit_coverage_80": pit_cov80,
        "pit_ks": pit_ks,
    }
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
    if latent_brier is not None:
        metrics["latent_brier"] = float(latent_brier)

    overall_pass = (
        artifact_integrity["pass"]
        and computation["pass"]
        and predictive_and_repair["pass"]
    )
    if overall_pass:
        reason = "graded"
    else:
        failed_comps = [
            name
            for name, comp in (
                ("artifact_integrity", artifact_integrity),
                ("computation", computation),
                ("predictive_and_repair", predictive_and_repair),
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
            "predictive_and_repair": predictive_and_repair,
        },
        "metrics": metrics,
    }
