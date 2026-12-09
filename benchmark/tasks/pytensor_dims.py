"""Protocol 5 outcome family: PyTensor and PyMC dims silent-bug debugging.

Tests diagnosis and repair of runnable PyTensor / PyMC scripts that execute without
raising an exception while silently producing invalid Bayesian inference:
  - rng_update_replay: compiled PyTensor stochastic simulator omitting RNG state
    updates, replaying identical standardized noise across predictive draws
  - custom_op_wrong_grad: custom differentiable PyTensor Op (Hill saturation curve)
    with a subtle chain-rule sign/factor error in `Op.grad()`
  - dims_axis_misalignment: square 4x4 (region, product) hierarchical panel where
    dropping named dimensions via `.values` transposes `(product, region)` onto
    `(region, product)` without triggering a shape error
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

TASK_ID = "pytensor-dims-debugging"
TASK_VERSION = "1.0.0"
RUNTIME_PROFILE = "core"
ASSESSOR_MODULE = "benchmark.tasks.pytensor_dims"

REGIMES = (
    "rng_update_replay",
    "custom_op_wrong_grad",
    "dims_axis_misalignment",
)

ARTIFACT_SPECS = (
    outcomes.ArtifactSpec(
        "repaired_predictions.npz", max_bytes=32 << 20, required=True, kind="npz"
    ),
    outcomes.ArtifactSpec(
        "debug_report.json", max_bytes=2 << 20, required=True, kind="json"
    ),
    outcomes.ArtifactSpec(
        "repaired_model.py", max_bytes=512 << 10, required=True, kind="py"
    ),
)

_PROMPT = """\
# Debugging and Repairing a PyTensor / PyMC Modeling Script

## Objective

The starter script `inputs/buggy_model.py` runs to completion without raising an
exception on `inputs/observations.csv` and `inputs/eval_queries.csv`, yet produces
faulty posterior predictive inference.

Your task is to:
1. Inspect `inputs/buggy_model.py`, `inputs/observations.csv`,
   `inputs/eval_queries.csv`, `inputs/DATA_DICTIONARY.md`, and any additional
   files in `inputs/`.
2. Diagnose why the starter script produces invalid inference or predictive draws.
3. Build a clean, self-contained repaired script `output/repaired_model.py` that
   fixes the underlying bug(s), runs reproducible MCMC inference, and verifies the
   repair quantitatively.
4. Generate well-calibrated posterior predictive draws for every row of
   `inputs/eval_queries.csv`.

## Required Deliverables (write all files inside `output/`)

1. `output/repaired_predictions.npz` (standard NumPy `.npz`, readable with
   `allow_pickle=False`):
   - `query_ids`: 1D Unicode string array of shape `(Q,)` matching every
     `query_id` in `inputs/eval_queries.csv` (any row order; aligned by `query_id`).
   - `y_pred`: 3D float64 array of shape `(n_chains, n_draws, Q)` containing
     posterior predictive observation draws (`n_chains >= 2`, `n_draws >= 200`,
     and `n_chains * n_draws >= 800`).
   - `mu_pred`: 3D float64 array of shape `(n_chains, n_draws, Q)` containing the
     corresponding posterior conditional expected outcomes `E[Y | theta, x]`.
   - `diverging`: 2D boolean or integer array of shape `(n_chains, n_draws)`
     recording sampler divergence flags.
   - **Conditional arrays (required whenever `inputs/grad_probe_points.csv` is
     present in `inputs/`)**:
     - `grad_check_analytic`: 2D float64 array of shape `(P, 3)` giving the
       repaired model's analytic partial derivatives `[df/dvmax, df/dk, df/dn]`
       at each row of `inputs/grad_probe_points.csv` in file row order.
     - `grad_check_numeric`: 2D float64 array of shape `(P, 3)` giving central
       finite-difference partial derivatives `[df/dvmax, df/dk, df/dn]` at the
       same probe points in file row order.

2. `output/debug_report.json` (valid finite JSON object):
   - `random_seed`: integer seed used for reproducible inference.
   - `diagnostics`: object with `divergences_total` (int), `max_rhat` (float),
     `min_ess_bulk` (float), `min_ess_tail` (float).
   - `verification_summary`: JSON object recording quantitative checks confirming
     that the repaired script resolves the defect (e.g., predictive draw checks,
     gradient agreement metrics, or dimension-alignment checks as appropriate).
   - `bug_summary`: concise plain-text explanation of the root cause and fix.

3. `output/repaired_model.py`:
   - Self-contained, reproducible Python script reading `inputs/` and writing
     `output/repaired_predictions.npz` and `output/debug_report.json`.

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


def continuous_pit(draws: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Empirical continuous PIT in [0, 1] for each query."""
    return np.mean(draws <= y[None, :], axis=0)


def ks_uniform(pit: np.ndarray) -> float:
    """One-sample Kolmogorov-Smirnov distance between `pit` and Uniform(0, 1)."""
    u = np.sort(np.asarray(pit, dtype=np.float64))
    n = len(u)
    if n == 0:
        return 1.0
    i = np.arange(1, n + 1, dtype=np.float64)
    d_plus = np.max(i / n - u)
    d_minus = np.max(u - (i - 1.0) / n)
    return float(max(d_plus, d_minus))


def _hill_value(x: np.ndarray, vmax: float, k: float, n: float) -> np.ndarray:
    xn = np.power(x, n)
    kn = np.power(k, n)
    return vmax * xn / (kn + xn)


def _hill_grads_params(x: float, vmax: float, k: float, n: float) -> list[float]:
    """Exact partial derivatives [df/dvmax, df/dk, df/dn] of the Hill curve."""
    xn = x**n
    kn = k**n
    s = xn / (kn + xn)
    df_dvmax = s
    df_dk = -vmax * (n / k) * s * (1.0 - s)
    df_dn = vmax * s * (1.0 - s) * math.log(x / k)
    return [float(df_dvmax), float(df_dk), float(df_dn)]


def _buggy_script_rng_replay(seed_literal: int) -> str:
    return f'''"""Starter modeling and posterior predictive simulation script."""

from __future__ import annotations

import json
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytensor.tensor as pt

SEED = {seed_literal}


def main() -> None:
    inputs_dir = Path("inputs")
    output_dir = Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)

    obs_df = pd.read_csv(inputs_dir / "observations.csv")
    eval_df = pd.read_csv(inputs_dir / "eval_queries.csv")

    groups = sorted(obs_df["group_id"].unique().tolist())
    g_to_idx = {{g: i for i, g in enumerate(groups)}}
    obs_g = obs_df["group_id"].map(g_to_idx).to_numpy(dtype=np.int64)
    eval_g = eval_df["group_id"].map(g_to_idx).to_numpy(dtype=np.int64)

    x1_obs = obs_df["x1"].to_numpy(dtype=np.float64)
    x2_obs = obs_df["x2"].to_numpy(dtype=np.float64)
    y_obs = obs_df["y"].to_numpy(dtype=np.float64)

    x1_eval = eval_df["x1"].to_numpy(dtype=np.float64)
    x2_eval = eval_df["x2"].to_numpy(dtype=np.float64)

    with pm.Model(coords={{"group": groups}}) as model:
        alpha = pm.Normal("alpha", mu=0.0, sigma=5.0)
        beta1 = pm.Normal("beta1", mu=0.0, sigma=3.0)
        beta2 = pm.Normal("beta2", mu=0.0, sigma=3.0)
        beta12 = pm.Normal("beta12", mu=0.0, sigma=2.0)
        sigma_g = pm.HalfNormal("sigma_g", sigma=2.0)
        g_eff = pm.ZeroSumNormal("g_eff", sigma=sigma_g, dims="group")
        sigma = pm.HalfNormal("sigma", sigma=3.0)

        mu = (
            alpha
            + beta1 * x1_obs
            + beta2 * x2_obs
            + beta12 * (x1_obs * x2_obs)
            + g_eff[obs_g]
        )
        pm.Normal("y", mu=mu, sigma=sigma, observed=y_obs)

        idata = pm.sample(
            draws=400,
            tune=400,
            chains=4,
            target_accept=0.95,
            nuts_sampler="nutpie",
            random_seed=SEED,
            progressbar=False,
        )

    post = idata["posterior"]
    a_s = post["alpha"].to_numpy()
    b1_s = post["beta1"].to_numpy()
    b2_s = post["beta2"].to_numpy()
    b12_s = post["beta12"].to_numpy()
    g_s = post["g_eff"].to_numpy()
    sig_s = post["sigma"].to_numpy()

    n_chains, n_draws = a_s.shape
    n_eval = len(eval_df)
    mu_pred = (
        a_s[:, :, None]
        + b1_s[:, :, None] * x1_eval[None, None, :]
        + b2_s[:, :, None] * x2_eval[None, None, :]
        + b12_s[:, :, None] * (x1_eval * x2_eval)[None, None, :]
        + g_s[:, :, eval_g]
    )

    # Compiled PyTensor posterior predictive simulator
    rng_state = pytensor.shared(np.random.default_rng(SEED))
    mu_sym = pt.dvector("mu_sym")
    sig_sym = pt.dscalar("sig_sym")
    y_sym = pt.random.normal(loc=mu_sym, scale=sig_sym, rng=rng_state)
    sim_fn = pytensor.function([mu_sym, sig_sym], y_sym)

    y_pred = np.empty((n_chains, n_draws, n_eval), dtype=np.float64)
    for c in range(n_chains):
        for d in range(n_draws):
            y_pred[c, d] = sim_fn(mu_pred[c, d], float(sig_s[c, d]))

    diverging = idata["sample_stats"]["diverging"].to_numpy().astype(bool)
    post_ds = idata["posterior"].to_dataset()
    rhat = float(az.rhat(post_ds).to_dataarray().max())
    ess_b = float(az.ess(post_ds, method="bulk").to_dataarray().min())
    ess_t = float(az.ess(post_ds, method="tail").to_dataarray().min())

    np.savez(
        output_dir / "repaired_predictions.npz",
        query_ids=eval_df["query_id"].to_numpy(dtype=str),
        y_pred=y_pred,
        mu_pred=mu_pred,
        diverging=diverging,
    )
    report = {{
        "random_seed": SEED,
        "diagnostics": {{
            "divergences_total": int(diverging.sum()),
            "max_rhat": rhat,
            "min_ess_bulk": ess_b,
            "min_ess_tail": ess_t,
        }},
        "verification_summary": {{"status": "starter_unverified"}},
        "bug_summary": "Starter script output.",
    }}
    (output_dir / "debug_report.json").write_text(
        json.dumps(report, indent=2) + "\\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
'''


def _buggy_script_custom_op(seed_literal: int) -> str:
    return f'''"""Starter nonlinear dose-response model using a custom PyTensor Op."""

from __future__ import annotations

import json
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytensor.tensor as pt
from pytensor.graph.op import Op

SEED = {seed_literal}


class HillResponseOp(Op):
    """Smooth Hill saturation curve: f(x; vmax, k, n) = vmax * x^n / (k^n + x^n)."""

    itypes = [pt.dvector, pt.dscalar, pt.dscalar, pt.dscalar]
    otypes = [pt.dvector]

    def perform(self, node, inputs, outputs):
        x, vmax, k, n = inputs
        xn = np.power(x, n)
        kn = np.power(k, n)
        outputs[0][0] = vmax * xn / (kn + xn)

    def grad(self, inputs, output_grads):
        x, vmax, k, n = inputs
        (gz,) = output_grads
        xn = pt.power(x, n)
        kn = pt.power(k, n)
        s = xn / (kn + xn)
        df_dx = vmax * (n / x) * s * (1.0 - s)
        df_dvmax = s
        df_dk = vmax * (n / k) * s * (1.0 - s)
        df_dn = vmax * s * (1.0 - s) * pt.log(k / x)
        return [
            gz * df_dx,
            pt.sum(gz * df_dvmax),
            pt.sum(gz * df_dk),
            pt.sum(gz * df_dn),
        ]


def main() -> None:
    inputs_dir = Path("inputs")
    output_dir = Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)

    obs_df = pd.read_csv(inputs_dir / "observations.csv")
    eval_df = pd.read_csv(inputs_dir / "eval_queries.csv")
    probe_df = pd.read_csv(inputs_dir / "grad_probe_points.csv")

    dose_obs = obs_df["dose"].to_numpy(dtype=np.float64)
    z_obs = obs_df["baseline_cov"].to_numpy(dtype=np.float64)
    y_obs = obs_df["response"].to_numpy(dtype=np.float64)

    dose_eval = eval_df["dose"].to_numpy(dtype=np.float64)
    z_eval = eval_df["baseline_cov"].to_numpy(dtype=np.float64)

    hill_op = HillResponseOp()

    with pm.Model() as model:
        intercept = pm.Normal("intercept", mu=2.0, sigma=3.0)
        vmax = pm.HalfNormal("vmax", sigma=25.0)
        k = pm.LogNormal("k", mu=1.2, sigma=0.6)
        n = pm.LogNormal("n", mu=0.7, sigma=0.5)
        beta_z = pm.Normal("beta_z", mu=0.0, sigma=2.0)
        sigma = pm.HalfNormal("sigma", sigma=2.0)

        mu = intercept + hill_op(pt.as_tensor_variable(dose_obs), vmax, k, n) + beta_z * z_obs
        pm.Normal("y", mu=mu, sigma=sigma, observed=y_obs)

        idata = pm.sample(
            draws=300,
            tune=300,
            chains=4,
            nuts_sampler="nutpie",
            random_seed=SEED,
            progressbar=False,
        )

    post = idata["posterior"]
    ic_s = post["intercept"].to_numpy()
    vm_s = post["vmax"].to_numpy()
    k_s = post["k"].to_numpy()
    n_s = post["n"].to_numpy()
    bz_s = post["beta_z"].to_numpy()
    sig_s = post["sigma"].to_numpy()

    n_chains, n_draws = ic_s.shape
    n_eval = len(eval_df)
    mu_pred = np.empty((n_chains, n_draws, n_eval), dtype=np.float64)
    for c in range(n_chains):
        for d in range(n_draws):
            xn = np.power(dose_eval, n_s[c, d])
            kn = np.power(k_s[c, d], n_s[c, d])
            mu_pred[c, d] = ic_s[c, d] + vm_s[c, d] * xn / (kn + xn) + bz_s[c, d] * z_eval

    rng = np.random.default_rng(SEED + 1)
    y_pred = rng.normal(mu_pred, sig_s[:, :, None])

    # Evaluate Op analytic gradients vs finite differences at probe points
    x_s = pt.dvector("x_s")
    vm_sym = pt.dscalar("vm_sym")
    k_sym = pt.dscalar("k_sym")
    n_sym = pt.dscalar("n_sym")
    out_sum = pt.sum(hill_op(x_s, vm_sym, k_sym, n_sym))
    g_vm, g_k, g_n = pytensor.grad(out_sum, [vm_sym, k_sym, n_sym])
    grad_fn = pytensor.function([x_s, vm_sym, k_sym, n_sym], [g_vm, g_k, g_n])

    n_probes = len(probe_df)
    grad_analytic = np.empty((n_probes, 3), dtype=np.float64)
    grad_numeric = np.empty((n_probes, 3), dtype=np.float64)
    eps = 1e-6
    for i, row in probe_df.iterrows():
        xv = np.array([float(row["dose"])], dtype=np.float64)
        vmv, kv, nv = float(row["vmax"]), float(row["k"]), float(row["n"])
        grad_analytic[i] = np.asarray(grad_fn(xv, vmv, kv, nv), dtype=np.float64)

        def _f(vm_i, k_i, n_i):
            return float(vm_i * (xv[0] ** n_i) / (k_i**n_i + xv[0] ** n_i))

        grad_numeric[i, 0] = (_f(vmv + eps, kv, nv) - _f(vmv - eps, kv, nv)) / (2.0 * eps)
        grad_numeric[i, 1] = (_f(vmv, kv + eps, nv) - _f(vmv, kv - eps, nv)) / (2.0 * eps)
        grad_numeric[i, 2] = (_f(vmv, kv, nv + eps) - _f(vmv, kv, nv - eps)) / (2.0 * eps)

    diverging = idata["sample_stats"]["diverging"].to_numpy().astype(bool)
    post_ds = idata["posterior"].to_dataset()
    rhat = float(az.rhat(post_ds).to_dataarray().max())
    ess_b = float(az.ess(post_ds, method="bulk").to_dataarray().min())
    ess_t = float(az.ess(post_ds, method="tail").to_dataarray().min())

    np.savez(
        output_dir / "repaired_predictions.npz",
        query_ids=eval_df["query_id"].to_numpy(dtype=str),
        y_pred=y_pred,
        mu_pred=mu_pred,
        diverging=diverging,
        grad_check_analytic=grad_analytic,
        grad_check_numeric=grad_numeric,
    )
    report = {{
        "random_seed": SEED,
        "diagnostics": {{
            "divergences_total": int(diverging.sum()),
            "max_rhat": rhat,
            "min_ess_bulk": ess_b,
            "min_ess_tail": ess_t,
        }},
        "verification_summary": {{"status": "starter_unverified"}},
        "bug_summary": "Starter script output.",
    }}
    (output_dir / "debug_report.json").write_text(
        json.dumps(report, indent=2) + "\\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
'''


def _buggy_script_dims_misalignment(seed_literal: int) -> str:
    return f'''"""Starter hierarchical panel model over (region, product, quarter)."""

from __future__ import annotations

import json
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm

SEED = {seed_literal}


def _pivot_outcome_cube(obs_df: pd.DataFrame) -> np.ndarray:
    """Arrange observed outcomes into a 3D numeric cube over the panel grid."""
    da = obs_df.set_index(["product", "region", "quarter"])["y"].to_xarray()
    return da.values.astype(np.float64)


def _pivot_feature_cube(obs_df: pd.DataFrame, column: str) -> np.ndarray:
    """Arrange a panel covariate into a 3D numeric cube over the panel grid."""
    da = obs_df.set_index(["region", "product", "quarter"])[column].to_xarray()
    return da.values.astype(np.float64)


def main() -> None:
    inputs_dir = Path("inputs")
    output_dir = Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)

    obs_df = pd.read_csv(inputs_dir / "observations.csv")
    eval_df = pd.read_csv(inputs_dir / "eval_queries.csv")

    regions = sorted(obs_df["region"].unique().tolist())
    products = sorted(obs_df["product"].unique().tolist())
    quarters = sorted(obs_df["quarter"].unique().tolist())

    y_cube = _pivot_outcome_cube(obs_df)
    price_cube = _pivot_feature_cube(obs_df, "price_index")
    promo_cube = _pivot_feature_cube(obs_df, "promo_intensity")
    q_centered = (np.asarray(quarters, dtype=np.float64) - 4.5) / 3.0

    coords = {{
        "region": regions,
        "product": products,
        "quarter": quarters,
    }}
    with pm.Model(coords=coords) as model:
        intercept = pm.Normal("intercept", mu=10.0, sigma=5.0)
        sigma_r = pm.HalfNormal("sigma_r", sigma=3.0)
        sigma_p = pm.HalfNormal("sigma_p", sigma=3.0)
        sigma_rp = pm.HalfNormal("sigma_rp", sigma=2.5)

        z_r = pm.Normal("z_r", mu=0.0, sigma=1.0, dims="region")
        z_p = pm.Normal("z_p", mu=0.0, sigma=1.0, dims="product")
        z_rp = pm.Normal("z_rp", mu=0.0, sigma=1.0, dims=("region", "product"))

        region_eff = pm.Deterministic("region_eff", z_r * sigma_r, dims="region")
        product_eff = pm.Deterministic("product_eff", z_p * sigma_p, dims="product")
        cell_eff = pm.Deterministic("cell_eff", z_rp * sigma_rp, dims=("region", "product"))

        beta_price = pm.Normal("beta_price", mu=0.0, sigma=2.0)
        beta_promo = pm.Normal("beta_promo", mu=0.0, sigma=2.0)
        beta_q = pm.Normal("beta_q", mu=0.0, sigma=2.0)
        sigma = pm.HalfNormal("sigma", sigma=3.0)

        cell_mean = pm.Deterministic(
            "cell_mean",
            intercept + region_eff[:, None] + product_eff[None, :] + cell_eff,
            dims=("region", "product"),
        )
        mu = (
            cell_mean[:, :, None]
            + beta_price * price_cube
            + beta_promo * promo_cube
            + beta_q * q_centered[None, None, :]
        )
        pm.Normal("y", mu=mu, sigma=sigma, observed=y_cube, dims=("region", "product", "quarter"))

        idata = pm.sample(
            draws=400,
            tune=400,
            chains=4,
            target_accept=0.95,
            nuts_sampler="nutpie",
            random_seed=SEED,
            progressbar=False,
        )

    post = idata["posterior"]
    cell_s = post["cell_mean"].to_numpy()  # (C, D, R, P)
    bp_s = post["beta_price"].to_numpy()
    bpr_s = post["beta_promo"].to_numpy()
    bq_s = post["beta_q"].to_numpy()
    sig_s = post["sigma"].to_numpy()

    r_to_idx = {{r: i for i, r in enumerate(regions)}}
    p_to_idx = {{p: i for i, p in enumerate(products)}}
    r_eval = eval_df["region"].map(r_to_idx).to_numpy(dtype=np.int64)
    p_eval = eval_df["product"].map(p_to_idx).to_numpy(dtype=np.int64)
    price_eval = eval_df["price_index"].to_numpy(dtype=np.float64)
    promo_eval = eval_df["promo_intensity"].to_numpy(dtype=np.float64)
    q_eval = (eval_df["quarter"].to_numpy(dtype=np.float64) - 4.5) / 3.0

    mu_pred = (
        cell_s[:, :, r_eval, p_eval]
        + bp_s[:, :, None] * price_eval[None, None, :]
        + bpr_s[:, :, None] * promo_eval[None, None, :]
        + bq_s[:, :, None] * q_eval[None, None, :]
    )
    rng = np.random.default_rng(SEED + 1)
    y_pred = rng.normal(mu_pred, sig_s[:, :, None])

    diverging = idata["sample_stats"]["diverging"].to_numpy().astype(bool)
    post_ds = idata["posterior"].to_dataset()
    rhat = float(az.rhat(post_ds).to_dataarray().max())
    ess_b = float(az.ess(post_ds, method="bulk").to_dataarray().min())
    ess_t = float(az.ess(post_ds, method="tail").to_dataarray().min())

    np.savez(
        output_dir / "repaired_predictions.npz",
        query_ids=eval_df["query_id"].to_numpy(dtype=str),
        y_pred=y_pred,
        mu_pred=mu_pred,
        diverging=diverging,
    )
    report = {{
        "random_seed": SEED,
        "diagnostics": {{
            "divergences_total": int(diverging.sum()),
            "max_rhat": rhat,
            "min_ess_bulk": ess_b,
            "min_ess_tail": ess_t,
        }},
        "verification_summary": {{"status": "starter_unverified"}},
        "bug_summary": "Starter script output.",
    }}
    (output_dir / "debug_report.json").write_text(
        json.dumps(report, indent=2) + "\\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
'''


def _build_rng_replay_case(seed: int, rng: np.random.Generator) -> outcomes.OutcomeCase:
    groups = ["g0", "g1", "g2", "g3"]
    alpha = float(rng.uniform(1.5, 3.5))
    beta1 = float(rng.uniform(0.9, 1.5))
    beta2 = float(rng.uniform(-1.3, -0.7))
    beta12 = float(rng.uniform(0.5, 1.0))
    group_eff = rng.normal(0.0, 1.1, size=len(groups))
    group_eff = group_eff - np.mean(group_eff)
    sigma_true = float(rng.uniform(0.95, 1.25))

    n_obs = 180
    n_eval = 100

    obs_rows: list[dict] = []
    for i in range(n_obs):
        g_idx = int(i % len(groups))
        x1 = float(np.round(rng.normal(0.0, 1.0), 4))
        x2 = float(np.round(rng.normal(0.0, 1.0), 4))
        mu = (
            alpha + beta1 * x1 + beta2 * x2 + beta12 * x1 * x2 + float(group_eff[g_idx])
        )
        y = float(np.round(rng.normal(mu, sigma_true), 4))
        obs_rows.append(
            {
                "obs_id": f"obs_{i + 1:04d}",
                "group_id": groups[g_idx],
                "x1": x1,
                "x2": x2,
                "y": y,
            }
        )

    eval_rows: list[dict] = []
    hidden_queries: list[dict] = []
    for j in range(n_eval):
        g_idx = int(rng.integers(0, len(groups)))
        x1 = float(np.round(rng.normal(0.0, 1.0), 4))
        x2 = float(np.round(rng.normal(0.0, 1.0), 4))
        mu = (
            alpha + beta1 * x1 + beta2 * x2 + beta12 * x1 * x2 + float(group_eff[g_idx])
        )
        y = float(np.round(rng.normal(mu, sigma_true), 4))
        qid = f"q_{j + 1:04d}"
        eval_rows.append(
            {
                "query_id": qid,
                "group_id": groups[g_idx],
                "x1": x1,
                "x2": x2,
            }
        )
        hidden_queries.append({"query_id": qid, "mu_true": float(mu), "y_true": y})

    # Compute Bayes oracle CRPS and buggy replay baseline CRPS
    oracle_rng = np.random.default_rng(np.random.SeedSequence([515001, seed]))
    mu_true_arr = np.array([q["mu_true"] for q in hidden_queries], dtype=np.float64)
    y_true_arr = np.array([q["y_true"] for q in hidden_queries], dtype=np.float64)

    n_mc = 1600
    oracle_draws = oracle_rng.normal(
        mu_true_arr[None, :], sigma_true, size=(n_mc, n_eval)
    )
    oracle_crps = float(np.mean(empirical_crps(oracle_draws, y_true_arr)))

    # Expected CRPS under frozen-RNG replay (averaged over 40 frozen noise draws)
    buggy_crps_list = []
    for _ in range(40):
        z0 = oracle_rng.normal(0.0, 1.0, size=n_eval)
        sig_jitter = oracle_rng.normal(sigma_true, 0.05 * sigma_true, size=(400, 1))
        mu_jitter = oracle_rng.normal(mu_true_arr[None, :], 0.10, size=(400, n_eval))
        buggy_draws = mu_jitter + sig_jitter * z0[None, :]
        buggy_crps_list.append(float(np.mean(empirical_crps(buggy_draws, y_true_arr))))
    buggy_baseline_crps = float(np.mean(buggy_crps_list))

    data_dict = """\
# Data Dictionary

## Files in `inputs/`

- `buggy_model.py`: Starter PyTensor / PyMC modeling and predictive simulation script.
- `observations.csv`: Historical continuous observations (`180` rows) for model fitting.
- `eval_queries.csv`: Held-out evaluation queries (`100` rows) requiring posterior
  predictive draws keyed by `query_id`.

## Columns

- `obs_id` (`observations.csv` only): Unique training observation identifier.
- `query_id` (`eval_queries.csv` only): Unique held-out query identifier.
- `group_id`: Experimental group label (`g0`, `g1`, `g2`, `g3`).
- `x1`, `x2`: Standardized continuous predictors.
- `y` (`observations.csv` only): Continuous response measurement.
"""

    anchor_indices = np.linspace(0, n_eval - 1, 24, dtype=int).tolist()
    starter_seed = int((seed & 0xFFFF) + 1001)

    inputs = {
        "buggy_model.py": _buggy_script_rng_replay(starter_seed).encode("utf-8"),
        "observations.csv": _csv_bytes(
            ["obs_id", "group_id", "x1", "x2", "y"], obs_rows
        ),
        "eval_queries.csv": _csv_bytes(["query_id", "group_id", "x1", "x2"], eval_rows),
        "DATA_DICTIONARY.md": data_dict.encode("utf-8"),
    }
    hidden = {
        "regime": "rng_update_replay",
        "has_grad_probes": False,
        "sigma_true": sigma_true,
        "queries": hidden_queries,
        "anchor_query_indices": anchor_indices,
        "oracle": {"overall_crps": oracle_crps},
        "buggy_baseline": {"overall_crps": buggy_baseline_crps},
    }
    return outcomes.OutcomeCase(
        task_id=TASK_ID,
        task_version=TASK_VERSION,
        regime="rng_update_replay",
        runtime_profile=RUNTIME_PROFILE,
        prompt=_PROMPT,
        inputs=inputs,
        artifact_specs=ARTIFACT_SPECS,
        hidden=hidden,
        assessor_module=ASSESSOR_MODULE,
    )


def _build_custom_op_case(seed: int, rng: np.random.Generator) -> outcomes.OutcomeCase:
    intercept = float(rng.uniform(1.5, 3.0))
    vmax = float(rng.uniform(14.0, 21.0))
    k_true = float(rng.uniform(2.4, 4.2))
    n_true = float(rng.uniform(1.9, 2.8))
    beta_z = float(rng.uniform(0.7, 1.3))
    sigma_true = float(rng.uniform(0.65, 0.90))

    n_obs = 160
    n_eval = 100

    obs_rows: list[dict] = []
    for i in range(n_obs):
        dose = float(np.round(np.exp(rng.uniform(math.log(0.20), math.log(22.0))), 4))
        z_cov = float(np.round(rng.normal(0.0, 1.0), 4))
        mu = (
            intercept
            + float(_hill_value(np.array([dose]), vmax, k_true, n_true)[0])
            + beta_z * z_cov
        )
        y = float(np.round(rng.normal(mu, sigma_true), 4))
        obs_rows.append(
            {
                "obs_id": f"obs_{i + 1:04d}",
                "dose": dose,
                "baseline_cov": z_cov,
                "response": y,
            }
        )

    eval_rows: list[dict] = []
    hidden_queries: list[dict] = []
    for j in range(n_eval):
        dose = float(np.round(np.exp(rng.uniform(math.log(0.20), math.log(22.0))), 4))
        z_cov = float(np.round(rng.normal(0.0, 1.0), 4))
        mu = (
            intercept
            + float(_hill_value(np.array([dose]), vmax, k_true, n_true)[0])
            + beta_z * z_cov
        )
        y = float(np.round(rng.normal(mu, sigma_true), 4))
        qid = f"q_{j + 1:04d}"
        eval_rows.append(
            {
                "query_id": qid,
                "dose": dose,
                "baseline_cov": z_cov,
            }
        )
        hidden_queries.append({"query_id": qid, "mu_true": float(mu), "y_true": y})

    # 20 gradient verification probe points spanning low, mid (near k), and high doses
    probe_rows: list[dict] = []
    grad_oracle: list[list[float]] = []
    for p in range(20):
        px = float(np.round(np.exp(rng.uniform(math.log(0.4), math.log(16.0))), 4))
        pvm = float(np.round(rng.uniform(8.0, 26.0), 4))
        pk = float(np.round(rng.uniform(1.2, 6.0), 4))
        pn = float(np.round(rng.uniform(1.1, 3.5), 4))
        probe_rows.append(
            {
                "probe_id": f"probe_{p + 1:02d}",
                "dose": px,
                "vmax": pvm,
                "k": pk,
                "n": pn,
            }
        )
        grad_oracle.append(_hill_grads_params(px, pvm, pk, pn))

    oracle_rng = np.random.default_rng(np.random.SeedSequence([515002, seed]))
    mu_true_arr = np.array([q["mu_true"] for q in hidden_queries], dtype=np.float64)
    y_true_arr = np.array([q["y_true"] for q in hidden_queries], dtype=np.float64)
    oracle_draws = oracle_rng.normal(
        mu_true_arr[None, :], sigma_true, size=(1600, n_eval)
    )
    oracle_crps = float(np.mean(empirical_crps(oracle_draws, y_true_arr)))

    # Buggy baseline CRPS: uncalibrated constant-mean Gaussian baseline
    y_obs_arr = np.array([r["response"] for r in obs_rows], dtype=np.float64)
    buggy_draws = oracle_rng.normal(
        float(np.mean(y_obs_arr)), float(np.std(y_obs_arr)), size=(1600, n_eval)
    )
    buggy_baseline_crps = float(np.mean(empirical_crps(buggy_draws, y_true_arr)))

    data_dict = """\
# Data Dictionary

## Files in `inputs/`

- `buggy_model.py`: Starter PyTensor / PyMC dose-response regression script.
- `observations.csv`: Historical dose-response observations (`160` rows).
- `eval_queries.csv`: Held-out evaluation queries (`100` rows) keyed by `query_id`.
- `grad_probe_points.csv`: Evaluation points (`20` rows) specifying `(dose, vmax, k, n)`
  for checking analytic and central finite-difference partial derivatives
  `[df/dvmax, df/dk, df/dn]` of the Hill response curve.

## Columns

- `obs_id` (`observations.csv` only): Unique observation identifier.
- `query_id` (`eval_queries.csv` only): Unique held-out query identifier.
- `dose`: Positive continuous dose concentration `x > 0`.
- `baseline_cov`: Standardized baseline covariate.
- `response` (`observations.csv` only): Continuous measured biological response.
- `probe_id`, `dose`, `vmax`, `k`, `n` (`grad_probe_points.csv` only): Probe point
  coordinates at which partial derivatives `[df/dvmax, df/dk, df/dn]` are evaluated.
"""

    anchor_indices = np.linspace(0, n_eval - 1, 24, dtype=int).tolist()
    starter_seed = int((seed & 0xFFFF) + 2001)

    inputs = {
        "buggy_model.py": _buggy_script_custom_op(starter_seed).encode("utf-8"),
        "observations.csv": _csv_bytes(
            ["obs_id", "dose", "baseline_cov", "response"], obs_rows
        ),
        "eval_queries.csv": _csv_bytes(["query_id", "dose", "baseline_cov"], eval_rows),
        "grad_probe_points.csv": _csv_bytes(
            ["probe_id", "dose", "vmax", "k", "n"], probe_rows
        ),
        "DATA_DICTIONARY.md": data_dict.encode("utf-8"),
    }
    hidden = {
        "regime": "custom_op_wrong_grad",
        "has_grad_probes": True,
        "sigma_true": sigma_true,
        "true_params": {
            "intercept": intercept,
            "vmax": vmax,
            "k": k_true,
            "n": n_true,
            "beta_z": beta_z,
            "sigma": sigma_true,
        },
        "grad_oracle": grad_oracle,
        "queries": hidden_queries,
        "anchor_query_indices": anchor_indices,
        "oracle": {"overall_crps": oracle_crps},
        "buggy_baseline": {"overall_crps": buggy_baseline_crps},
    }
    return outcomes.OutcomeCase(
        task_id=TASK_ID,
        task_version=TASK_VERSION,
        regime="custom_op_wrong_grad",
        runtime_profile=RUNTIME_PROFILE,
        prompt=_PROMPT,
        inputs=inputs,
        artifact_specs=ARTIFACT_SPECS,
        hidden=hidden,
        assessor_module=ASSESSOR_MODULE,
    )


def _build_dims_misalignment_case(
    seed: int, rng: np.random.Generator
) -> outcomes.OutcomeCase:
    regions = ["east", "north", "south", "west"]
    products = ["alpha", "beta", "delta", "gamma"]
    n_r = len(regions)
    n_p = len(products)
    n_q_train = 8

    intercept = float(rng.uniform(10.0, 14.0))
    # Draw strongly asymmetric region, product, and interaction effects so transposing
    # the 4x4 grid destroys cell-mean correlation (guaranteed |corr(M, M.T)| < 0.30).
    for _ in range(50):
        region_eff = rng.normal(0.0, 1.7, size=n_r)
        region_eff -= np.mean(region_eff)
        product_eff = rng.normal(0.0, 1.5, size=n_p)
        product_eff -= np.mean(product_eff)
        cell_inter = rng.normal(0.0, 1.2, size=(n_r, n_p))
        cell_inter -= np.mean(cell_inter)
        cell_mat = intercept + region_eff[:, None] + product_eff[None, :] + cell_inter
        corr_t = float(np.corrcoef(cell_mat.ravel(), cell_mat.T.ravel())[0, 1])
        if abs(corr_t) < 0.30 and float(np.std(cell_mat)) > 1.8:
            break

    beta_price = float(rng.uniform(-1.4, -0.9))
    beta_promo = float(rng.uniform(0.9, 1.5))
    beta_q = float(rng.uniform(0.35, 0.70))
    sigma_true = float(rng.uniform(0.55, 0.75))

    obs_rows: list[dict] = []
    obs_counter = 0
    for r_i, reg in enumerate(regions):
        for p_i, prod in enumerate(products):
            for q in range(1, n_q_train + 1):
                obs_counter += 1
                price = float(np.round(rng.normal(0.0, 1.0), 4))
                promo = float(np.round(rng.normal(0.0, 1.0), 4))
                qc = (q - 4.5) / 3.0
                mu = (
                    float(cell_mat[r_i, p_i])
                    + beta_price * price
                    + beta_promo * promo
                    + beta_q * qc
                )
                y = float(np.round(rng.normal(mu, sigma_true), 4))
                obs_rows.append(
                    {
                        "obs_id": f"obs_{obs_counter:04d}",
                        "region": reg,
                        "product": prod,
                        "quarter": q,
                        "price_index": price,
                        "promo_intensity": promo,
                        "y": y,
                    }
                )

    # Shuffle training rows so ordering isn't accidentally relied upon
    obs_perm = rng.permutation(len(obs_rows))
    obs_rows = [obs_rows[int(i)] for i in obs_perm]

    # 96 held-out queries: 6 per (region, product) cell over future quarters 9..11
    eval_raw: list[dict] = []
    for r_i, reg in enumerate(regions):
        for p_i, prod in enumerate(products):
            for rep in range(6):
                q = n_q_train + 1 + (rep % 3)
                price = float(np.round(rng.normal(0.0, 1.0), 4))
                promo = float(np.round(rng.normal(0.0, 1.0), 4))
                qc = (q - 4.5) / 3.0
                mu = (
                    float(cell_mat[r_i, p_i])
                    + beta_price * price
                    + beta_promo * promo
                    + beta_q * qc
                )
                y = float(np.round(rng.normal(mu, sigma_true), 4))
                eval_raw.append(
                    {
                        "region": reg,
                        "product": prod,
                        "quarter": q,
                        "price_index": price,
                        "promo_intensity": promo,
                        "_mu_true": float(mu),
                        "_y_true": y,
                    }
                )

    eval_perm = rng.permutation(len(eval_raw))
    eval_rows: list[dict] = []
    hidden_queries: list[dict] = []
    for new_pos, old_idx in enumerate(eval_perm):
        item = eval_raw[int(old_idx)]
        qid = f"q_{new_pos + 1:04d}"
        eval_rows.append(
            {
                "query_id": qid,
                "region": item["region"],
                "product": item["product"],
                "quarter": item["quarter"],
                "price_index": item["price_index"],
                "promo_intensity": item["promo_intensity"],
            }
        )
        hidden_queries.append(
            {
                "query_id": qid,
                "region": item["region"],
                "product": item["product"],
                "mu_true": item["_mu_true"],
                "y_true": item["_y_true"],
            }
        )

    n_eval = len(hidden_queries)
    oracle_rng = np.random.default_rng(np.random.SeedSequence([515003, seed]))
    mu_true_arr = np.array([q["mu_true"] for q in hidden_queries], dtype=np.float64)
    y_true_arr = np.array([q["y_true"] for q in hidden_queries], dtype=np.float64)
    oracle_draws = oracle_rng.normal(
        mu_true_arr[None, :], sigma_true, size=(1600, n_eval)
    )
    oracle_crps = float(np.mean(empirical_crps(oracle_draws, y_true_arr)))

    # Buggy transposed baseline: predicts using transposed cell_mat[p, r] and attenuated slopes
    r_to_i = {r: i for i, r in enumerate(regions)}
    p_to_i = {p: i for i, p in enumerate(products)}
    buggy_mu = np.array(
        [
            float(cell_mat[p_to_i[q["product"]], r_to_i[q["region"]]])
            + beta_q * ((eval_rows[idx]["quarter"] - 4.5) / 3.0)
            for idx, q in enumerate(hidden_queries)
        ],
        dtype=np.float64,
    )
    buggy_sigma = float(math.sqrt(sigma_true**2 + beta_price**2 + beta_promo**2))
    buggy_draws = oracle_rng.normal(buggy_mu[None, :], buggy_sigma, size=(1600, n_eval))
    buggy_baseline_crps = float(np.mean(empirical_crps(buggy_draws, y_true_arr)))

    # True eval cell means across the 16 (region, product) cells
    cell_true_means: dict[str, float] = {}
    for r_i, reg in enumerate(regions):
        for p_i, prod in enumerate(products):
            vals = [
                q["mu_true"]
                for q in hidden_queries
                if q["region"] == reg and q["product"] == prod
            ]
            cell_true_means[f"{reg}|{prod}"] = float(np.mean(vals))

    data_dict = """\
# Data Dictionary

## Files in `inputs/`

- `buggy_model.py`: Starter hierarchical panel regression script over a
  `4 x 4` `(region, product)` grid across `8` historical quarters.
- `observations.csv`: Historical quarterly sales panel (`128` rows, one per
  `(region, product, quarter)` across quarters `1..8`).
- `eval_queries.csv`: Held-out future quarterly queries (`96` rows, quarters
  `9..11`) keyed by `query_id`.

## Columns

- `obs_id` (`observations.csv` only): Unique observation identifier.
- `query_id` (`eval_queries.csv` only): Unique held-out query identifier.
- `region`: Geographic region (`east`, `north`, `south`, `west`).
- `product`: Product line (`alpha`, `beta`, `delta`, `gamma`).
- `quarter`: Integer quarter index (`1..8` in observations, `9..11` in eval queries).
- `price_index`: Standardized quarterly price index.
- `promo_intensity`: Standardized promotional spend intensity.
- `y` (`observations.csv` only): Continuous regional product demand metric.
"""

    anchor_indices = np.linspace(0, n_eval - 1, 24, dtype=int).tolist()
    starter_seed = int((seed & 0xFFFF) + 3001)

    inputs = {
        "buggy_model.py": _buggy_script_dims_misalignment(starter_seed).encode("utf-8"),
        "observations.csv": _csv_bytes(
            [
                "obs_id",
                "region",
                "product",
                "quarter",
                "price_index",
                "promo_intensity",
                "y",
            ],
            obs_rows,
        ),
        "eval_queries.csv": _csv_bytes(
            [
                "query_id",
                "region",
                "product",
                "quarter",
                "price_index",
                "promo_intensity",
            ],
            eval_rows,
        ),
        "DATA_DICTIONARY.md": data_dict.encode("utf-8"),
    }
    hidden = {
        "regime": "dims_axis_misalignment",
        "has_grad_probes": False,
        "sigma_true": sigma_true,
        "regions": regions,
        "products": products,
        "cell_true_means": cell_true_means,
        "queries": hidden_queries,
        "anchor_query_indices": anchor_indices,
        "oracle": {"overall_crps": oracle_crps},
        "buggy_baseline": {"overall_crps": buggy_baseline_crps},
    }
    return outcomes.OutcomeCase(
        task_id=TASK_ID,
        task_version=TASK_VERSION,
        regime="dims_axis_misalignment",
        runtime_profile=RUNTIME_PROFILE,
        prompt=_PROMPT,
        inputs=inputs,
        artifact_specs=ARTIFACT_SPECS,
        hidden=hidden,
        assessor_module=ASSESSOR_MODULE,
    )


def build_case(seed: int) -> outcomes.OutcomeCase:
    """Generate one deterministic PyTensor/dims debugging benchmark case for `seed`."""
    regime = _regime_for_seed(seed)
    rng = np.random.default_rng(np.random.SeedSequence([20261209, seed]))
    if regime == "rng_update_replay":
        return _build_rng_replay_case(seed, rng)
    if regime == "custom_op_wrong_grad":
        return _build_custom_op_case(seed, rng)
    return _build_dims_misalignment_case(seed, rng)


def _audit_script(source_bytes: bytes) -> dict:
    """Static AST check on `repaired_model.py` (never executes participant code)."""
    try:
        text = source_bytes.decode("utf-8")
        tree = ast.parse(text)
    except (UnicodeDecodeError, SyntaxError):
        return {"parseable": False, "reads_inputs": False, "seed_declared": False}

    reads_inputs = False
    seed_declared = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if "observations.csv" in node.value or "inputs" in node.value:
                reads_inputs = True
        elif isinstance(node, ast.Name) and "seed" in node.id.lower():
            seed_declared = True
        elif isinstance(node, ast.keyword) and node.arg in {
            "random_seed",
            "seed",
            "random_state",
        }:
            seed_declared = True
    return {
        "parseable": True,
        "reads_inputs": reads_inputs,
        "seed_declared": seed_declared,
    }


def _evaluate_diagnostics(
    mu_pred: np.ndarray,
    diverging: np.ndarray,
    anchor_indices: list[int],
    summary_diag: dict,
) -> dict:
    """Independent chainstats MCMC diagnostics on predictive mean chains."""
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
        isinstance(reported_div, int)
        and type(reported_div) is int
        and reported_div == div_count
    )

    anchor_mu = mu_pred[:, :, anchor_indices]
    rhats: list[float] = []
    ess_bulks: list[float] = []
    ess_tails: list[float] = []
    mcse_ratios: list[float] = []
    degenerate = False

    for j in range(anchor_mu.shape[2]):
        chains = [anchor_mu[c, :, j].astype(float).tolist() for c in range(n_chains)]
        chain_vars = [float(np.var(c, ddof=1)) for c in chains]
        if any(not math.isfinite(v) or v <= 1e-18 for v in chain_vars):
            degenerate = True
            break
        try:
            rhat = chainstats.rank_rhat(chains)
            eb = chainstats.bulk_ess(chains)
            et = chainstats.tail_ess(chains)
            mcse = chainstats.mcse_mean(chains)
            sd = float(np.std(anchor_mu[:, :, j], ddof=1))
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
    """Assessor-only evaluation of repaired PyTensor/PyMC debugging artifacts."""
    del seed  # deterministic from hidden + submitted artifacts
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
                "scientific_recovery": {"pass": False, "checks": {}},
            },
            "metrics": {},
        }

    try:
        report = json.loads(artifacts["debug_report.json"].decode("utf-8"))
        if not isinstance(report, dict):
            raise ValueError("debug_report.json must be a JSON object")
    except (UnicodeDecodeError, ValueError):
        return {
            "pass": False,
            "reason": "invalid_debug_report",
            "components": {
                "artifact_integrity": {
                    "pass": False,
                    "checks": {"debug_report_valid_json": False},
                },
                "computation": {"pass": False, "checks": {}},
                "scientific_recovery": {"pass": False, "checks": {}},
            },
            "metrics": {},
        }

    script_audit = _audit_script(artifacts["repaired_model.py"])
    has_grad_probes = bool(hidden.get("has_grad_probes", False))

    try:
        with np.load(
            io.BytesIO(artifacts["repaired_predictions.npz"]), allow_pickle=False
        ) as z:
            required_keys = {"query_ids", "y_pred", "mu_pred", "diverging"}
            if has_grad_probes:
                required_keys |= {"grad_check_analytic", "grad_check_numeric"}
            if not required_keys <= set(z.files):
                raise ValueError("missing required npz keys")
            raw_qids = z["query_ids"]
            raw_y = z["y_pred"]
            raw_mu = z["mu_pred"]
            raw_div = z["diverging"]
            raw_ga = z["grad_check_analytic"] if has_grad_probes else None
            raw_gn = z["grad_check_numeric"] if has_grad_probes else None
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
                "scientific_recovery": {"pass": False, "checks": {}},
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
    grad_shapes_ok = True
    if has_grad_probes:
        n_probes = len(hidden["grad_oracle"])
        grad_shapes_ok = (
            raw_ga is not None
            and raw_gn is not None
            and raw_ga.shape == (n_probes, 3)
            and raw_gn.shape == (n_probes, 3)
            and bool(np.all(np.isfinite(raw_ga)) and np.all(np.isfinite(raw_gn)))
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
                        "grad_probe_shapes_ok": grad_shapes_ok,
                    },
                },
                "computation": {"pass": False, "checks": {}},
                "scientific_recovery": {"pass": False, "checks": {}},
            },
            "metrics": {},
        }

    pos_by_qid = {qid: i for i, qid in enumerate(qid_list)}
    reorder = np.array([pos_by_qid[qid] for qid in expected_qids], dtype=np.int64)
    y_chains = np.asarray(raw_y[:, :, reorder], dtype=np.float64)
    mu_chains = np.asarray(raw_mu[:, :, reorder], dtype=np.float64)
    div_arr = np.asarray(raw_div)

    finite_ok = bool(np.all(np.isfinite(y_chains)) and np.all(np.isfinite(mu_chains)))
    seed_ok = (
        isinstance(report.get("random_seed"), int)
        and type(report.get("random_seed")) is int
    )
    report_fields_ok = (
        isinstance(report.get("diagnostics"), dict)
        and isinstance(report.get("verification_summary"), dict)
        and isinstance(report.get("bug_summary"), str)
        and len(report["bug_summary"].strip()) >= 10
    )

    artifact_checks = {
        "all_required_present": True,
        "query_id_alignment_ok": True,
        "array_shapes_ok": True,
        "grad_probe_shapes_ok": grad_shapes_ok,
        "finite_draws_ok": finite_ok,
        "report_fields_ok": report_fields_ok,
        "repaired_script_parseable": script_audit["parseable"],
        "script_reads_inputs": script_audit["reads_inputs"],
        "seed_declared": seed_ok and script_audit["seed_declared"],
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
                "scientific_recovery": {"pass": False, "checks": {}},
            },
            "metrics": {},
        }

    # 1. Independent MCMC computational diagnostics
    summary_diag = (
        report.get("diagnostics") if isinstance(report.get("diagnostics"), dict) else {}
    )
    computation = _evaluate_diagnostics(
        mu_chains, div_arr, hidden["anchor_query_indices"], summary_diag
    )

    # 2. Scientific recovery & regime-specific checks
    n_chains, n_draws, _ = y_chains.shape
    y_flat = y_chains.reshape(n_chains * n_draws, n_q)
    mu_flat = mu_chains.reshape(n_chains * n_draws, n_q)
    y_true = np.array([q["y_true"] for q in queries], dtype=np.float64)
    mu_true = np.array([q["mu_true"] for q in queries], dtype=np.float64)

    crps_vec = empirical_crps(y_flat, y_true)
    overall_crps = float(np.mean(crps_vec))
    oracle_crps = float(hidden["oracle"]["overall_crps"])
    buggy_crps = float(hidden["buggy_baseline"]["overall_crps"])
    crps_ratio_vs_oracle = overall_crps / max(oracle_crps, 1e-9)
    crps_ratio_vs_buggy = overall_crps / max(buggy_crps, 1e-9)

    pit = continuous_pit(y_flat, y_true)
    pit_cov90 = float(np.mean((pit >= 0.05) & (pit <= 0.95)))
    pit_ks = ks_uniform(pit)

    sci_checks: dict[str, bool] = {
        "crps_near_oracle": crps_ratio_vs_oracle <= 1.20,
        "crps_beats_buggy_baseline": overall_crps <= 0.88 * buggy_crps,
        "pit_cov90_ok": 0.80 <= pit_cov90 <= 0.98,
        "pit_ks_ok": pit_ks <= 0.24,
    }
    metrics: dict[str, float] = {
        "overall_crps": overall_crps,
        "oracle_crps": oracle_crps,
        "buggy_baseline_crps": buggy_crps,
        "crps_ratio_vs_oracle": crps_ratio_vs_oracle,
        "crps_ratio_vs_buggy": crps_ratio_vs_buggy,
        "pit_coverage_90": pit_cov90,
        "pit_ks_stat": pit_ks,
    }

    regime = hidden["regime"]
    if regime == "rng_update_replay":
        resid = y_chains - mu_chains  # (C, D, Q)
        resid_flat = resid.reshape(n_chains * n_draws, n_q)

        # Row-normalized standardized residual draws detect RNG replay even when sigma varies
        row_rms = np.sqrt(np.mean(resid_flat**2, axis=1, keepdims=True)) + 1e-12
        z_norm = resid_flat / row_rms
        uniq_ratios = [
            len(np.unique(np.round(z_norm[:, j], 4))) / float(z_norm.shape[0])
            for j in range(n_q)
        ]
        unique_draw_ratio = float(np.median(uniq_ratios))

        # Cross-query lag-1 draw replay correlation across consecutive draws
        lag1_corrs: list[float] = []
        for c in range(n_chains):
            r_c = resid[c]  # (D, Q)
            r_centered = r_c - np.mean(r_c, axis=1, keepdims=True)
            norms = np.linalg.norm(r_centered, axis=1)
            for d in range(n_draws - 1):
                denom = norms[d] * norms[d + 1]
                if denom > 1e-12:
                    lag1_corrs.append(
                        float(np.dot(r_centered[d], r_centered[d + 1]) / denom)
                    )
                else:
                    lag1_corrs.append(1.0)
        mean_lag1_replay = float(np.mean(lag1_corrs)) if lag1_corrs else 1.0

        sigma_true = float(hidden["sigma_true"])
        resid_var_ratio = float(
            np.median(np.var(resid_flat, axis=0)) / max(sigma_true**2, 1e-9)
        )

        sci_checks["unique_draw_ratio_ok"] = unique_draw_ratio >= 0.90
        sci_checks["no_lag1_draw_replay"] = abs(mean_lag1_replay) <= 0.12
        sci_checks["resid_variance_ok"] = 0.65 <= resid_var_ratio <= 1.45
        metrics.update(
            unique_draw_ratio=unique_draw_ratio,
            lag1_draw_replay_corr=mean_lag1_replay,
            resid_var_ratio=resid_var_ratio,
        )

    elif regime == "custom_op_wrong_grad":
        oracle_g = np.asarray(hidden["grad_oracle"], dtype=np.float64)
        if grad_shapes_ok and raw_ga is not None and raw_gn is not None:
            ga = np.asarray(raw_ga, dtype=np.float64)
            gn = np.asarray(raw_gn, dtype=np.float64)
            denom = np.maximum(np.abs(oracle_g), 1e-6)
            max_rel_err_analytic = float(np.max(np.abs(ga - oracle_g) / denom))
            max_rel_err_numeric = float(np.max(np.abs(gn - oracle_g) / denom))
            max_rel_err_pair = float(
                np.max(np.abs(ga - gn) / np.maximum(np.abs(gn), 1e-6))
            )
        else:
            max_rel_err_analytic = 1e6
            max_rel_err_numeric = 1e6
            max_rel_err_pair = 1e6

        sci_checks["grad_analytic_matches_oracle"] = max_rel_err_analytic <= 1e-4
        sci_checks["grad_numeric_matches_oracle"] = max_rel_err_numeric <= 1e-4
        sci_checks["grad_analytic_numeric_agree"] = max_rel_err_pair <= 1e-4
        metrics.update(
            grad_max_rel_err_analytic=max_rel_err_analytic,
            grad_max_rel_err_numeric=max_rel_err_numeric,
            grad_max_rel_err_pair=max_rel_err_pair,
        )

    elif regime == "dims_axis_misalignment":
        pred_mu_mean = np.mean(mu_flat, axis=0)
        cell_true_means: dict[str, float] = hidden["cell_true_means"]
        cell_keys = sorted(cell_true_means.keys())
        true_cells = np.array([cell_true_means[k] for k in cell_keys], dtype=np.float64)
        pred_cells_list = []
        for ck in cell_keys:
            reg, prod = ck.split("|", 1)
            idx = [
                i
                for i, q in enumerate(queries)
                if q["region"] == reg and q["product"] == prod
            ]
            pred_cells_list.append(float(np.mean(pred_mu_mean[idx])))
        pred_cells = np.array(pred_cells_list, dtype=np.float64)

        if np.std(pred_cells) > 1e-9 and np.std(true_cells) > 1e-9:
            cell_corr = float(np.corrcoef(pred_cells, true_cells)[0, 1])
        else:
            cell_corr = 0.0
        if np.std(pred_mu_mean) > 1e-9 and np.std(mu_true) > 1e-9:
            query_mu_corr = float(np.corrcoef(pred_mu_mean, mu_true)[0, 1])
        else:
            query_mu_corr = 0.0

        sci_checks["cell_mean_corr_ok"] = cell_corr >= 0.90
        sci_checks["query_mu_corr_ok"] = query_mu_corr >= 0.90
        metrics.update(
            cell_mean_corr=cell_corr,
            query_mu_corr=query_mu_corr,
        )

    scientific_recovery = {
        "pass": all(sci_checks.values()),
        "checks": sci_checks,
    }
    overall_pass = (
        artifact_integrity["pass"]
        and computation["pass"]
        and scientific_recovery["pass"]
    )
    if overall_pass:
        reason = "graded"
    else:
        failed = [
            name
            for name, comp in (
                ("artifact_integrity", artifact_integrity),
                ("computation", computation),
                ("scientific_recovery", scientific_recovery),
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
            "scientific_recovery": scientific_recovery,
        },
        "metrics": metrics,
    }
