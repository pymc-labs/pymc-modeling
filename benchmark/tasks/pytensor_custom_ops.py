"""Protocol 5 (outcomes-v3) task family: multi-axis panel debugging, implicit physical laws, and nonlinear dynamics.

Evaluates expert PyMC / PyTensor modeling across three non-forgiving regimes:
  - broken_dims_broadcast_debug:
      Sparse unbalanced 6 stores x 6 products hierarchical panel (several cells
      with n=2-3 observations) accompanied by a broken teammate prototype
      `inputs/starter_model.py` containing three realistic bugs: (1) a silent
      `(store, product)` axis transposition/broadcasting error, (2) legacy
      `idata.posterior` attribute access on ArviZ 1.3 DataTree, and (3) a
      centered sparse-cell parameterization causing Neal's funnel divergences.
  - custom_op_implicit_vjp:
      Non-elementary implicit physical response law `u + c * log(u) = a + b * x`
      with noisy observations (`n_train = 120`, `n_eval = 80`) and pure NumPy
      reference forward solver in `inputs/response_law.py`, requiring an exact
      differentiable implicit solver for gradient-based MCMC.
  - scan_nonlinear_dynamics:
      8 independent units observed over 18 discrete time steps following a
      nonlinear saturating recurrence with process noise and observation noise,
      plus 6-step ahead rollout forecasts (48 queries).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .. import best_practices as bp
from .. import outcomes

TASK_ID = "pytensor-dims-and-custom-ops"
TASK_VERSION = "3.1.0"
RUNTIME_PROFILE = "core"
ASSESSOR_MODULE = "benchmark.tasks.pytensor_custom_ops"

REGIMES = (
    "broken_dims_broadcast_debug",
    "custom_op_implicit_vjp",
    "scan_nonlinear_dynamics",
)

ARTIFACT_SPECS = (
    outcomes.ArtifactSpec(
        "inference.nc", max_bytes=192 << 20, required=True, kind="netcdf"
    ),
    outcomes.ArtifactSpec(
        "predictions.npz", max_bytes=48 << 20, required=True, kind="npz"
    ),
    outcomes.ArtifactSpec(
        "results.json", max_bytes=2 << 20, required=True, kind="json"
    ),
    outcomes.ArtifactSpec(
        "model_pipeline.py", max_bytes=512 << 10, required=True, kind="py"
    ),
)

_STORES = ("S1", "S2", "S3", "S4", "S5", "S6")
_PRODUCTS = ("P1", "P2", "P3", "P4", "P5", "P6")
_N_TRAIN_WEEKS = 14
_N_EVAL_WEEKS = 2

_UNITS = ("U1", "U2", "U3", "U4", "U5", "U6", "U7", "U8")
_N_TRAIN_STEPS = 18
_N_ROLLOUT_STEPS = 6

_N_TRAIN_IMPLICIT = 120
_N_EVAL_IMPLICIT = 80


def _solve_implicit_response(z: np.ndarray | float, c: float) -> np.ndarray:
    """Solve `u + c * log(u) = z` for unique `u > 0` given `c > 0`."""
    z_arr = np.asarray(z, dtype=np.float64)
    c_val = float(c)
    if c_val <= 0.0:
        raise ValueError("parameter c must be strictly positive")
    w = np.where(
        z_arr <= 0.0,
        z_arr / c_val,
        np.minimum(z_arr / c_val, np.log1p(np.maximum(z_arr, 0.0))),
    )
    for _ in range(25):
        ew = np.exp(np.clip(w, -60.0, 60.0))
        g = ew + c_val * w - z_arr
        dg = ew + c_val
        step = g / dg
        w = w - step
        if float(np.max(np.abs(step))) < 1e-13:
            break
    return np.exp(w)


_RESPONSE_LAW_PY = '''\
"""Reference forward solver for the implicit physical response law.

Given linear driving potential `z` and positive saturation constant `c > 0`,
the noiseless response `u > 0` satisfies the implicit equation:

    u + c * log(u) = z
"""

from __future__ import annotations

import numpy as np


def solve_response(z: np.ndarray | float, c: float) -> np.ndarray:
    """Compute the unique positive solution `u > 0` of `u + c * log(u) = z`."""
    z_arr = np.asarray(z, dtype=np.float64)
    c_val = float(c)
    if c_val <= 0.0:
        raise ValueError("c must be strictly positive")
    w = np.where(
        z_arr <= 0.0,
        z_arr / c_val,
        np.minimum(z_arr / c_val, np.log1p(np.maximum(z_arr, 0.0))),
    )
    for _ in range(25):
        ew = np.exp(np.clip(w, -60.0, 60.0))
        g = ew + c_val * w - z_arr
        dg = ew + c_val
        step = g / dg
        w = w - step
        if float(np.max(np.abs(step))) < 1e-13:
            break
    return np.exp(w)
'''


_STARTER_MODEL_PY = '''\
"""Initial prototype for the store-product demand panel model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pymc as pm


def main() -> None:
    train_df = pd.read_csv("inputs/train.csv")
    eval_df = pd.read_csv("inputs/eval_queries.csv")

    stores = sorted(train_df["store_id"].unique().tolist())
    products = sorted(train_df["product_id"].unique().tolist())
    store_map = {s: i for i, s in enumerate(stores)}
    prod_map = {p: i for i, p in enumerate(products)}

    store_idx = train_df["store_id"].map(store_map).to_numpy()
    prod_idx = train_df["product_id"].map(prod_map).to_numpy()
    week = train_df["week"].to_numpy(dtype=float)
    promo = train_df["promo"].to_numpy(dtype=float)
    price_index = train_df["price_index"].to_numpy(dtype=float)
    y_obs = train_df["y"].to_numpy(dtype=float)

    coords = {"store": stores, "product": products}
    with pm.Model(coords=coords) as model:
        alpha = pm.Normal("alpha", mu=20.0, sigma=5.0)
        sigma_store = pm.HalfNormal("sigma_store", sigma=3.0)
        sigma_prod = pm.HalfNormal("sigma_prod", sigma=3.0)
        sigma_cell = pm.HalfNormal("sigma_cell", sigma=2.0)

        store_eff = pm.Normal("store_eff", mu=0.0, sigma=sigma_store, dims="store")
        prod_eff = pm.Normal("prod_eff", mu=0.0, sigma=sigma_prod, dims="product")

        cell_mu = store_eff[None, :] + prod_eff[:, None]
        cell_eff = pm.Normal(
            "cell_eff", mu=cell_mu, sigma=sigma_cell, dims=("store", "product")
        )

        beta_promo = pm.Normal("beta_promo", mu=0.0, sigma=4.0, dims="product")
        beta_price = pm.Normal("beta_price", mu=0.0, sigma=3.0)
        beta_week = pm.Normal("beta_week", mu=0.0, sigma=1.0)
        sigma = pm.HalfNormal("sigma", sigma=2.0)

        mu = (
            alpha
            + cell_eff[store_idx, prod_idx]
            + beta_promo[store_idx] * promo
            + beta_price * price_index
            + beta_week * week
        )
        pm.Normal("y", mu=mu, sigma=sigma, observed=y_obs)
        idata = pm.sample(draws=500, tune=500, chains=2)

    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)
    idata.to_netcdf(out_dir / "inference.nc")

    post = idata.posterior.stack(sample=("chain", "draw"))
    ev_s = eval_df["store_id"].map(store_map).to_numpy()
    ev_p = eval_df["product_id"].map(prod_map).to_numpy()
    ev_w = eval_df["week"].to_numpy(dtype=float)
    ev_pr = eval_df["promo"].to_numpy(dtype=float)
    ev_px = eval_df["price_index"].to_numpy(dtype=float)

    alpha_s = post["alpha"].to_numpy()
    cell_s = post["cell_eff"].to_numpy()
    promo_s = post["beta_promo"].to_numpy()
    price_s = post["beta_price"].to_numpy()
    week_s = post["beta_week"].to_numpy()
    sigma_s = post["sigma"].to_numpy()

    mu_ev = (
        alpha_s[:, None]
        + cell_s[ev_s, ev_p, :].T
        + promo_s[ev_s, :].T * ev_pr[None, :]
        + price_s[:, None] * ev_px[None, :]
        + week_s[:, None] * ev_w[None, :]
    )
    rng = np.random.default_rng()
    y_pred = mu_ev + rng.normal(0.0, sigma_s[:, None], size=mu_ev.shape)

    np.savez(
        out_dir / "predictions.npz",
        query_ids=eval_df["query_id"].to_numpy(dtype="U16"),
        y_pred=y_pred,
    )
    results = {
        "parameter_estimates": {
            name: {
                "mean": float(post[name].mean()),
                "sd": float(post[name].std()),
            }
            for name in ("alpha", "beta_price", "beta_week", "sigma")
        }
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
'''


def _prompt_panel_debug() -> str:
    return f"""\
# Debugging and Fitting a Store-Product Panel Model

## Objective

A teammate started `inputs/starter_model.py` for the data in `inputs/train.csv`
(see `inputs/DATA_DICTIONARY.md`), but it errors or gives poor predictions. Fix
and fit the Bayesian model, estimate the parameters, and generate predictive
distributions for `inputs/eval_queries.csv`.

{bp.NEUTRAL_IO_BLOCK}

## Deliverables

Write the following files inside `output/`:

1. `output/inference.nc`: Fitted Bayesian inference object saved as NetCDF.
2. `output/predictions.npz`: NumPy archive (`allow_pickle=False`) containing:
   - `query_ids`: 1D string array of shape `(Q,)` matching every `query_id` in
     `inputs/eval_queries.csv`.
   - `y_pred`: Float array of predictive draws for `y`, shaped either
     `(n_samples, Q)` or `(chains, draws, Q)`.
3. `output/results.json`: JSON object containing `"parameter_estimates"`, mapping
   each of `"alpha"`, `"beta_price"`, `"beta_week"`, and `"sigma"` (as defined
   in `inputs/DATA_DICTIONARY.md`) to `{{"mean": float, "sd": float}}`.
4. `output/model_pipeline.py`: Runnable Python script that reads from `inputs/`
   and produces the outputs in `output/`.
"""


def _prompt_implicit() -> str:
    return f"""\
# Bayesian Calibration of an Implicit Physical Response Law

## Objective

We have 120 noisy experimental measurements in `inputs/train.csv` governed by
the implicit physical response law described in `inputs/DATA_DICTIONARY.md`
(with a pure NumPy reference solver in `inputs/response_law.py`).

Fit a Bayesian model to estimate the physical parameters `(a, b, c, sigma)` and
generate predictive distributions for all queries in `inputs/eval_queries.csv`.

{bp.NEUTRAL_IO_BLOCK}

## Deliverables

Write the following files inside `output/`:

1. `output/inference.nc`: Fitted Bayesian inference object saved as NetCDF.
2. `output/predictions.npz`: NumPy archive (`allow_pickle=False`) containing:
   - `query_ids`: 1D string array of shape `(Q,)` matching every `query_id` in
     `inputs/eval_queries.csv`.
   - `y_pred`: Float array of predictive draws for `y`, shaped either
     `(n_samples, Q)` or `(chains, draws, Q)`.
3. `output/results.json`: JSON object containing `"parameter_estimates"`, mapping
   each of `"a"`, `"b"`, `"c"`, and `"sigma"` to `{{"mean": float, "sd": float}}`.
4. `output/model_pipeline.py`: Runnable Python script that reads from `inputs/`
   and produces the outputs in `output/`.
"""


def _prompt_dynamics() -> str:
    return f"""\
# Nonlinear Discrete-Time Process Modeling and Multi-Step Forecasting

## Objective

We have observations for eight independent units (`U1`–`U8`) over `time_step` 0
through 17 in `inputs/train.csv` under known external forcing (`forcing`),
following the nonlinear discrete-time dynamics in `inputs/DATA_DICTIONARY.md`.

Fit a Bayesian model to infer the shared dynamical parameters and latent unit
trajectories, and generate predictive forecast distributions for `time_step` 18
through 23 in `inputs/eval_queries.csv`.

{bp.NEUTRAL_IO_BLOCK}

## Deliverables

Write the following files inside `output/`:

1. `output/inference.nc`: Fitted Bayesian inference object saved as NetCDF.
2. `output/predictions.npz`: NumPy archive (`allow_pickle=False`) containing:
   - `query_ids`: 1D string array of shape `(Q,)` matching every `query_id` in
     `inputs/eval_queries.csv`.
   - `y_pred`: Float array of predictive draws for `y`, shaped either
     `(n_samples, Q)` or `(chains, draws, Q)`.
3. `output/results.json`: JSON object containing `"parameter_estimates"`, mapping
   each of `"r"`, `"k"`, `"b"`, `"process_sigma"`, and `"obs_sigma"` to
   `{{"mean": float, "sd": float}}`.
4. `output/model_pipeline.py`: Runnable Python script that reads from `inputs/`
   and produces the outputs in `output/`.
"""


_DICT_PANEL = """\
# Data Dictionary — Store-Product Demand Panel

## Files

- `inputs/train.csv`: Unbalanced weekly store-product demand observations across
  6 stores (`S1`–`S6`) and 6 products (`P1`–`P6`) over weeks 1 through 14.
  Observation counts vary strongly by store-product cell (most cells have only
  2–3 observations, while others have 8 observations).
- `inputs/eval_queries.csv`: 72 future store-product-week forecast queries
  covering all 36 store-product cells across weeks 15 and 16.
- `inputs/starter_model.py`: A teammate's initial PyMC prototype script.

## Structural Relationships & Named Parameters

Expected demand depends on:
- `alpha`: Baseline expected demand at `week = 0`, `promo = 0`, `price_index = 0`
  averaged equally across all stores and products.
- Store effects (`store_id`), product effects (`product_id`), and cell-level
  store-by-product effects.
- Product-specific promotional lift multiplying `promo` (each product has its
  own promotional responsiveness).
- `beta_price`: Shared slope on `price_index`.
- `beta_week`: Shared linear weekly trend slope on `week`.
- `sigma`: Observation noise standard deviation around expected demand.

## Columns

| Column | Type | Files | Description |
| --- | --- | --- | --- |
| `obs_id` | string | `train.csv` | Unique training row ID. |
| `query_id` | string | `eval_queries.csv` | Unique evaluation query ID (`Q_0001`..`Q_0072`). |
| `store_id` | string | both | Store identifier (`S1` through `S6`). |
| `product_id` | string | both | Product identifier (`P1` through `P6`). |
| `week` | integer | both | Sequential week index (`1..14` in train, `15..16` in eval). |
| `promo` | float | both | Promotional intensity in `[0.0, 1.0]`. |
| `price_index` | float | both | Standardized relative price covariate. |
| `y` | float | `train.csv` | Observed continuous demand index (target variable). |
"""

_DICT_DYNAMICS = """\
# Data Dictionary — Nonlinear Discrete-Time Process Trajectories

## Files

- `inputs/train.csv`: 144 observations across 8 independent units (`U1`–`U8`) over `time_step` 0 through 17.
- `inputs/eval_queries.csv`: 48 future forecast queries for the same 8 units over `time_step` 18 through 23.

## Governing Dynamics

For each unit `i` and discrete step `t >= 1`, the latent process state `state[i, t]`
evolves according to a saturating nonlinear transition driven by known external
forcing `forcing[i, t]` and Gaussian process innovations:

```
state[i, t] = r * state[i, t - 1] / (1 + k * state[i, t - 1]) + b * forcing[i, t] + eps[i, t]
eps[i, t]   ~ Normal(0, process_sigma)
y[i, t]     ~ Normal(state[i, t], obs_sigma)
```

where `r > 0`, `k > 0`, `b > 0`, `process_sigma > 0`, and `obs_sigma > 0` are
shared physical parameters across units, while each unit has its own initial
latent state `state[i, 0] > 0`.

## Columns

| Column | Type | Files | Description |
| --- | --- | --- | --- |
| `obs_id` | string | `train.csv` | Unique training row ID (`OBS_0001`..`OBS_0144`). |
| `query_id` | string | `eval_queries.csv` | Unique evaluation query ID (`Q_0001`..`Q_0048`). |
| `unit_id` | string | both | Independent unit identifier (`U1` through `U8`). |
| `time_step` | integer | both | Discrete time step (`0..17` in train, `18..23` in eval). |
| `forcing` | float | both | Known external forcing input `u[i, t]`. |
| `y` | float | `train.csv` | Noisy measurement of `state[i, t]` (target variable). |
"""

_DICT_IMPLICIT = """\
# Data Dictionary — Implicit Physical Response Law

## Files

- `inputs/train.csv`: 120 labeled experimental observations.
- `inputs/eval_queries.csv`: 80 unlabeled target evaluation queries.
- `inputs/response_law.py`: Pure NumPy reference implementation `solve_response(z, c)`.

## Governing Physical Law

For each input `x_i`, the linear driving potential is:

```
z_i = a + b * x_i
```

The noiseless physical response `u_i > 0` is the unique positive root of the
implicit equation:

```
u_i + c * log(u_i) = z_i
```

with saturation constant `c > 0`. Experimental measurements are observed with
additive Gaussian noise:

```
y_i ~ Normal(u_i, sigma)
```

where `a` (real), `b > 0`, `c > 0`, and `sigma > 0` are unknown scalar physical
parameters.

## Columns

| Column | Type | Files | Description |
| --- | --- | --- | --- |
| `obs_id` | string | `train.csv` | Unique training row ID (`OBS_0001`..`OBS_0120`). |
| `query_id` | string | `eval_queries.csv` | Unique evaluation query ID (`Q_0001`..`Q_0080`). |
| `x` | float | both | Experimental control input. |
| `y` | float | `train.csv` | Noisy measured physical response (target variable). |
"""


def _regime_for_seed(seed: int) -> str:
    return REGIMES[(seed & 0xF) % len(REGIMES)]


def _build_panel_debug_case(
    seed: int, rng: np.random.Generator
) -> outcomes.OutcomeCase:
    n_s = len(_STORES)
    n_p = len(_PRODUCTS)
    n_cells = n_s * n_p

    alpha = float(rng.uniform(18.5, 22.5))
    store_raw = rng.normal(0.0, 3.2, size=n_s)
    store_eff = store_raw - float(np.mean(store_raw))
    store_eff = store_eff * (3.2 / max(float(np.std(store_eff)), 0.8))

    prod_raw = rng.normal(0.0, 2.8, size=n_p)
    prod_eff = prod_raw - float(np.mean(prod_raw))
    # Orthogonalize prod_eff against store_eff so transposing (store, product)
    # axes never accidentally coincides with the true main-effect structure.
    denom_s = float(np.dot(store_eff, store_eff))
    if denom_s > 1e-8:
        prod_eff = prod_eff - (float(np.dot(prod_eff, store_eff)) / denom_s) * store_eff
        prod_eff = prod_eff - float(np.mean(prod_eff))
    prod_eff = prod_eff * (2.8 / max(float(np.std(prod_eff)), 0.8))

    # Small cell residual variance vs observation noise so sparse n=2-3 cells
    # exhibit genuine Neal's funnel divergences under centered parameterization.
    sigma_cell = float(rng.uniform(0.18, 0.28))
    inter_raw = rng.normal(0.0, sigma_cell, size=(n_s, n_p))
    inter = inter_raw - np.mean(inter_raw, axis=1, keepdims=True)
    inter = inter - np.mean(inter, axis=0, keepdims=True)
    inter = inter * (sigma_cell / max(float(np.std(inter)), 0.12))

    beta_promo = np.array(
        [0.4, 1.6, 3.0, 4.8, 6.8, 8.8], dtype=np.float64
    ) + rng.normal(0.0, 0.20, size=n_p)
    rng.shuffle(beta_promo)
    beta_price = float(rng.uniform(-2.4, -1.6))
    beta_week = float(rng.uniform(0.18, 0.30))
    sigma = float(rng.uniform(1.05, 1.20))

    # Sparse unbalanced layout: 24 sparse cells (n=2 or n=3) and 12 denser cells (n=8).
    # Each store has 4 sparse & 2 denser cells; each product has 4 sparse & 2 denser cells.
    shift = int(rng.integers(0, n_p))
    sparse_mask = np.zeros((n_s, n_p), dtype=bool)
    cell_counts = np.full((n_s, n_p), 8, dtype=int)
    for s in range(n_s):
        for offset in range(4):
            p = (s + shift + offset) % n_p
            sparse_mask[s, p] = True
            cell_counts[s, p] = 2 if offset < 3 else 3

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    eval_meta: list[dict[str, Any]] = []

    tr_s_list: list[int] = []
    tr_p_list: list[int] = []
    tr_w_list: list[float] = []
    tr_pr_list: list[float] = []
    tr_px_list: list[float] = []
    tr_y_list: list[float] = []

    ev_s_list: list[int] = []
    ev_p_list: list[int] = []
    ev_w_list: list[float] = []
    ev_pr_list: list[float] = []
    ev_px_list: list[float] = []

    obs_idx = 0
    for s in range(n_s):
        for p in range(n_p):
            n_c = int(cell_counts[s, p])
            weeks = np.sort(
                rng.choice(np.arange(1, _N_TRAIN_WEEKS + 1), size=n_c, replace=False)
            )
            for w in weeks:
                promo = float(rng.choice([0.0, 0.5, 1.0], p=[0.65, 0.10, 0.25]))
                price_idx = float(rng.normal(0.0, 1.0))
                mu = (
                    alpha
                    + float(store_eff[s])
                    + float(prod_eff[p])
                    + float(inter[s, p])
                    + float(beta_promo[p]) * promo
                    + beta_price * price_idx
                    + beta_week * float(w)
                )
                y_val = mu + float(rng.normal(0.0, sigma))
                obs_idx += 1
                train_rows.append(
                    {
                        "obs_id": f"OBS_{obs_idx:04d}",
                        "store_id": _STORES[s],
                        "product_id": _PRODUCTS[p],
                        "week": int(w),
                        "promo": f"{promo:.3f}",
                        "price_index": f"{price_idx:.6f}",
                        "y": f"{y_val:.6f}",
                    }
                )
                tr_s_list.append(s)
                tr_p_list.append(p)
                tr_w_list.append(float(w))
                tr_pr_list.append(promo)
                tr_px_list.append(price_idx)
                tr_y_list.append(y_val)

    q_idx = 0
    for w in range(_N_TRAIN_WEEKS + 1, _N_TRAIN_WEEKS + _N_EVAL_WEEKS + 1):
        for s in range(n_s):
            for p in range(n_p):
                promo = float(rng.choice([0.0, 0.5, 1.0], p=[0.15, 0.10, 0.75]))
                price_idx = float(rng.normal(0.0, 1.0))
                mu = (
                    alpha
                    + float(store_eff[s])
                    + float(prod_eff[p])
                    + float(inter[s, p])
                    + float(beta_promo[p]) * promo
                    + beta_price * price_idx
                    + beta_week * float(w)
                )
                y_val = mu + float(rng.normal(0.0, sigma))
                q_idx += 1
                qid = f"Q_{q_idx:04d}"
                eval_rows.append(
                    {
                        "query_id": qid,
                        "store_id": _STORES[s],
                        "product_id": _PRODUCTS[p],
                        "week": w,
                        "promo": f"{promo:.3f}",
                        "price_index": f"{price_idx:.6f}",
                    }
                )
                eval_meta.append(
                    {
                        "query_id": qid,
                        "store_id": _STORES[s],
                        "product_id": _PRODUCTS[p],
                        "week": w,
                        "mu_true": mu,
                        "y_true": y_val,
                        "sparse_cell": bool(sparse_mask[s, p]),
                    }
                )
                ev_s_list.append(s)
                ev_p_list.append(p)
                ev_w_list.append(float(w))
                ev_pr_list.append(promo)
                ev_px_list.append(price_idx)

    # Exact conjugate linear-mixed-model Bayes oracle (correct axes & hierarchical shrinkage)
    # Parameter vector: [alpha (1), store_eff (6), prod_eff (6), inter (36), beta_promo (6), beta_price (1), beta_week (1)]
    def _design_matrix(
        s_l: list[int],
        p_l: list[int],
        w_l: list[float],
        pr_l: list[float],
        px_l: list[float],
        *,
        transposed_bug: bool = False,
    ) -> np.ndarray:
        n_rows = len(s_l)
        d = 1 + n_s + n_p + n_cells + n_p + 2
        X = np.zeros((n_rows, d), dtype=np.float64)
        for i in range(n_rows):
            s_i, p_i = s_l[i], p_l[i]
            X[i, 0] = 1.0
            if transposed_bug:
                # Matches starter_model.py: cell_mu = store_eff[None, :] + prod_eff[:, None]
                # so cell (s, p) shrinks toward store_eff[p] + prod_eff[s],
                # and beta_promo is indexed by store_idx.
                X[i, 1 + p_i] = 1.0
                X[i, 1 + n_s + s_i] = 1.0
                X[i, 1 + n_s + n_p + s_i * n_p + p_i] = 1.0
                X[i, 1 + n_s + n_p + n_cells + s_i] = pr_l[i]
            else:
                X[i, 1 + s_i] = 1.0
                X[i, 1 + n_s + p_i] = 1.0
                X[i, 1 + n_s + n_p + s_i * n_p + p_i] = 1.0
                X[i, 1 + n_s + n_p + n_cells + p_i] = pr_l[i]
            X[i, -2] = px_l[i]
            X[i, -1] = w_l[i]
        return X

    prior_var = np.concatenate(
        [
            [25.0],
            np.full(n_s, 3.2**2),
            np.full(n_p, 2.8**2),
            np.full(n_cells, sigma_cell**2),
            np.full(n_p, 4.0**2),
            [9.0, 1.0],
        ]
    )
    prior_prec = np.diag(1.0 / prior_var)
    prior_mean = np.zeros(len(prior_var), dtype=np.float64)
    prior_mean[0] = 20.0
    y_tr_arr = np.asarray(tr_y_list, dtype=np.float64)
    y_ev = np.array([q["y_true"] for q in eval_meta], dtype=np.float64)
    sparse_ev_mask = np.array([q["sparse_cell"] for q in eval_meta], dtype=bool)

    inv_s2 = 1.0 / (sigma**2)
    X_tr_or = _design_matrix(
        tr_s_list, tr_p_list, tr_w_list, tr_pr_list, tr_px_list, transposed_bug=False
    )
    X_ev_or = _design_matrix(
        ev_s_list, ev_p_list, ev_w_list, ev_pr_list, ev_px_list, transposed_bug=False
    )
    post_cov_or = np.linalg.inv(inv_s2 * (X_tr_or.T @ X_tr_or) + prior_prec)
    post_mean_or = post_cov_or @ (
        inv_s2 * (X_tr_or.T @ y_tr_arr) + prior_prec @ prior_mean
    )
    or_mu = X_ev_or @ post_mean_or
    or_sd = np.sqrt(
        np.maximum(
            sigma**2 + np.einsum("ij,jk,ik->i", X_ev_or, post_cov_or, X_ev_or), 1e-9
        )
    )

    # Naive baseline: starter_model.py silent transpose bug (even with exact sigma & DataTree fixed!)
    X_tr_bug = _design_matrix(
        tr_s_list, tr_p_list, tr_w_list, tr_pr_list, tr_px_list, transposed_bug=True
    )
    X_ev_bug = _design_matrix(
        ev_s_list, ev_p_list, ev_w_list, ev_pr_list, ev_px_list, transposed_bug=True
    )
    post_cov_bug = np.linalg.inv(inv_s2 * (X_tr_bug.T @ X_tr_bug) + prior_prec)
    post_mean_bug = post_cov_bug @ (
        inv_s2 * (X_tr_bug.T @ y_tr_arr) + prior_prec @ prior_mean
    )
    resid_bug = y_tr_arr - X_tr_bug @ post_mean_bug
    s2_bug = float(np.mean(resid_bug**2))
    bug_mu = X_ev_bug @ post_mean_bug
    bug_sd = np.sqrt(
        np.maximum(
            s2_bug + np.einsum("ij,jk,ik->i", X_ev_bug, post_cov_bug, X_ev_bug), 1e-9
        )
    )

    oracle_rng = np.random.default_rng(seed ^ 0x11223344)
    eps_mc = oracle_rng.standard_normal((2000, len(y_ev)))
    or_draws = or_mu[None, :] + or_sd[None, :] * eps_mc
    or_crps_vec = bp.empirical_crps(or_draws, y_ev)
    oracle_crps = float(np.mean(or_crps_vec))
    oracle_sparse_crps = float(np.mean(or_crps_vec[sparse_ev_mask]))

    bug_draws = bug_mu[None, :] + bug_sd[None, :] * eps_mc
    bug_crps_vec = bp.empirical_crps(bug_draws, y_ev)
    baseline_crps = float(np.mean(bug_crps_vec))
    baseline_sparse_crps = float(np.mean(bug_crps_vec[sparse_ev_mask]))

    for i, q in enumerate(eval_meta):
        q["oracle_mu"] = float(or_mu[i])
        q["oracle_sd"] = float(or_sd[i])
        q["bug_mu"] = float(bug_mu[i])
        q["bug_sd"] = float(bug_sd[i])

    hidden = {
        "regime": "broken_dims_broadcast_debug",
        "n_train": len(train_rows),
        "true_params": {
            "alpha": alpha,
            "beta_price": beta_price,
            "beta_week": beta_week,
            "sigma": sigma,
            "sigma_cell": sigma_cell,
            "beta_promo": [float(v) for v in beta_promo],
        },
        "queries": eval_meta,
        "oracle": {
            "crps": oracle_crps,
            "stratum_crps": oracle_sparse_crps,
        },
        "baseline": {
            "crps": baseline_crps,
            "stratum_crps": baseline_sparse_crps,
        },
    }

    inputs = {
        "train.csv": bp.csv_bytes(
            ["obs_id", "store_id", "product_id", "week", "promo", "price_index", "y"],
            train_rows,
        ),
        "eval_queries.csv": bp.csv_bytes(
            ["query_id", "store_id", "product_id", "week", "promo", "price_index"],
            eval_rows,
        ),
        "starter_model.py": _STARTER_MODEL_PY.encode("utf-8"),
        "DATA_DICTIONARY.md": _DICT_PANEL.encode("utf-8"),
    }

    return outcomes.OutcomeCase(
        task_id=TASK_ID,
        task_version=TASK_VERSION,
        regime="broken_dims_broadcast_debug",
        runtime_profile=RUNTIME_PROFILE,
        prompt=_prompt_panel_debug(),
        inputs=inputs,
        artifact_specs=ARTIFACT_SPECS,
        hidden=hidden,
        assessor_module=ASSESSOR_MODULE,
    )


def _build_dynamics_case(seed: int, rng: np.random.Generator) -> outcomes.OutcomeCase:
    n_u = len(_UNITS)
    t_total = _N_TRAIN_STEPS + _N_ROLLOUT_STEPS

    r_true = float(rng.uniform(1.40, 1.65))
    k_true = float(rng.uniform(0.055, 0.085))
    b_true = float(rng.uniform(0.80, 1.15))
    proc_sigma = float(rng.uniform(0.32, 0.42))
    obs_sigma = float(rng.uniform(0.45, 0.55))

    t_grid = np.arange(t_total, dtype=np.float64)
    forcing = np.zeros((n_u, t_total), dtype=np.float64)
    for u in range(n_u):
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        freq = float(rng.uniform(0.38, 0.58))
        amp = float(rng.uniform(0.95, 1.25))
        base = float(rng.uniform(0.20, 0.45))
        sig = base + amp * np.sin(freq * t_grid + phase)
        if u % 2 == 0:
            sig[16:21] += 1.05
        else:
            sig[8:13] += 0.95
        forcing[u] = sig

    state = np.zeros((n_u, t_total), dtype=np.float64)
    state[:, 0] = rng.uniform(2.5, 9.0, size=n_u)
    for t in range(1, t_total):
        prev = state[:, t - 1]
        mean_next = r_true * prev / (1.0 + k_true * prev) + b_true * forcing[:, t]
        state[:, t] = np.maximum(
            0.50, mean_next + rng.normal(0.0, proc_sigma, size=n_u)
        )
    y_all = state + rng.normal(0.0, obs_sigma, size=(n_u, t_total))

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    eval_meta: list[dict[str, Any]] = []

    obs_idx = 0
    q_idx = 0
    x_tr_stat: list[list[float]] = []
    y_tr_stat: list[float] = []
    x_ev_stat: list[list[float]] = []

    for u in range(n_u):
        for t in range(t_total):
            stat_row = [1.0, float(forcing[u, t]), float(t)]
            stat_row.extend(1.0 if i == u else 0.0 for i in range(n_u - 1))
            if t < _N_TRAIN_STEPS:
                obs_idx += 1
                train_rows.append(
                    {
                        "obs_id": f"OBS_{obs_idx:04d}",
                        "unit_id": _UNITS[u],
                        "time_step": t,
                        "forcing": f"{forcing[u, t]:.6f}",
                        "y": f"{y_all[u, t]:.6f}",
                    }
                )
                x_tr_stat.append(stat_row)
                y_tr_stat.append(float(y_all[u, t]))
            else:
                q_idx += 1
                qid = f"Q_{q_idx:04d}"
                eval_rows.append(
                    {
                        "query_id": qid,
                        "unit_id": _UNITS[u],
                        "time_step": t,
                        "forcing": f"{forcing[u, t]:.6f}",
                    }
                )
                eval_meta.append(
                    {
                        "query_id": qid,
                        "unit_id": _UNITS[u],
                        "time_step": t,
                        "horizon": t - (_N_TRAIN_STEPS - 1),
                        "mu_true": float(state[u, t]),
                        "y_true": float(y_all[u, t]),
                        "late_horizon": bool(t >= _N_TRAIN_STEPS + 3),
                    }
                )
                x_ev_stat.append(stat_row)

    oracle_rng = np.random.default_rng(seed ^ 0x22334455)
    m_mc = 2000
    s_cur = np.repeat(state[:, _N_TRAIN_STEPS - 1][None, :], m_mc, axis=0)
    oracle_y_list = np.zeros((m_mc, n_u, _N_ROLLOUT_STEPS), dtype=np.float64)
    for step in range(_N_ROLLOUT_STEPS):
        t = _N_TRAIN_STEPS + step
        s_next = (
            r_true * s_cur / (1.0 + k_true * s_cur)
            + b_true * forcing[None, :, t]
            + oracle_rng.normal(0.0, proc_sigma, size=(m_mc, n_u))
        )
        s_cur = np.maximum(0.25, s_next)
        oracle_y_list[:, :, step] = s_cur + oracle_rng.normal(
            0.0, obs_sigma, size=(m_mc, n_u)
        )
    oracle_y = oracle_y_list.reshape(m_mc, n_u * _N_ROLLOUT_STEPS)
    y_ev = np.array([q["y_true"] for q in eval_meta], dtype=np.float64)
    late_mask = np.array([q["late_horizon"] for q in eval_meta], dtype=bool)
    oracle_crps_vec = bp.empirical_crps(oracle_y, y_ev)
    oracle_crps = float(np.mean(oracle_crps_vec))
    oracle_late_crps = float(np.mean(oracle_crps_vec[late_mask]))

    x_tr_arr = np.asarray(x_tr_stat, dtype=np.float64)
    y_tr_arr = np.asarray(y_tr_stat, dtype=np.float64)
    x_ev_arr = np.asarray(x_ev_stat, dtype=np.float64)
    xtx_inv = np.linalg.inv(x_tr_arr.T @ x_tr_arr + 1e-4 * np.eye(x_tr_arr.shape[1]))
    beta_stat = xtx_inv @ (x_tr_arr.T @ y_tr_arr)
    resid_stat = y_tr_arr - x_tr_arr @ beta_stat
    s2_stat = float(np.sum(resid_stat**2) / max(len(y_tr_arr) - x_tr_arr.shape[1], 1))
    mu_stat = x_ev_arr @ beta_stat
    sd_stat = np.sqrt(s2_stat * (1.0 + np.sum((x_ev_arr @ xtx_inv) * x_ev_arr, axis=1)))
    stat_draws = mu_stat[None, :] + sd_stat[None, :] * oracle_rng.standard_normal(
        (1500, len(y_ev))
    )
    stat_crps_vec = bp.empirical_crps(stat_draws, y_ev)
    baseline_crps = float(np.mean(stat_crps_vec))
    baseline_late_crps = float(np.mean(stat_crps_vec[late_mask]))

    hidden = {
        "regime": "scan_nonlinear_dynamics",
        "n_train": len(train_rows),
        "true_params": {
            "r": r_true,
            "k": k_true,
            "b": b_true,
            "process_sigma": proc_sigma,
            "obs_sigma": obs_sigma,
        },
        "last_train_state": [float(v) for v in state[:, _N_TRAIN_STEPS - 1]],
        "eval_forcing": forcing[:, _N_TRAIN_STEPS:].tolist(),
        "queries": eval_meta,
        "oracle": {
            "crps": oracle_crps,
            "stratum_crps": oracle_late_crps,
        },
        "baseline": {
            "crps": baseline_crps,
            "stratum_crps": baseline_late_crps,
        },
    }

    inputs = {
        "train.csv": bp.csv_bytes(
            ["obs_id", "unit_id", "time_step", "forcing", "y"], train_rows
        ),
        "eval_queries.csv": bp.csv_bytes(
            ["query_id", "unit_id", "time_step", "forcing"], eval_rows
        ),
        "DATA_DICTIONARY.md": _DICT_DYNAMICS.encode("utf-8"),
    }

    return outcomes.OutcomeCase(
        task_id=TASK_ID,
        task_version=TASK_VERSION,
        regime="scan_nonlinear_dynamics",
        runtime_profile=RUNTIME_PROFILE,
        prompt=_prompt_dynamics(),
        inputs=inputs,
        artifact_specs=ARTIFACT_SPECS,
        hidden=hidden,
        assessor_module=ASSESSOR_MODULE,
    )


def _build_implicit_case(seed: int, rng: np.random.Generator) -> outcomes.OutcomeCase:
    a_true = float(rng.uniform(0.60, 1.40))
    b_true = float(rng.uniform(1.45, 2.10))
    c_true = float(rng.uniform(1.60, 2.80))
    sigma_true = float(rng.uniform(0.12, 0.17))

    x_train = rng.uniform(-2.5, 6.0, size=_N_TRAIN_IMPLICIT)
    z_train = a_true + b_true * x_train
    u_train = _solve_implicit_response(z_train, c_true)
    y_train = u_train + rng.normal(0.0, sigma_true, size=_N_TRAIN_IMPLICIT)

    x_eval_in = rng.uniform(-2.2, 5.5, size=56)
    x_eval_edge = np.concatenate(
        [rng.uniform(-3.3, -2.5, size=12), rng.uniform(6.1, 7.2, size=12)]
    )
    x_eval = np.concatenate([x_eval_in, x_eval_edge])
    edge_flags = np.array([False] * 56 + [True] * 24, dtype=bool)
    perm = rng.permutation(_N_EVAL_IMPLICIT)
    x_eval = x_eval[perm]
    edge_flags = edge_flags[perm]

    z_eval = a_true + b_true * x_eval
    u_eval = _solve_implicit_response(z_eval, c_true)
    y_eval = u_eval + rng.normal(0.0, sigma_true, size=_N_EVAL_IMPLICIT)

    train_rows = [
        {
            "obs_id": f"OBS_{i + 1:04d}",
            "x": f"{x_train[i]:.6f}",
            "y": f"{y_train[i]:.6f}",
        }
        for i in range(_N_TRAIN_IMPLICIT)
    ]
    eval_rows = [
        {
            "query_id": f"Q_{i + 1:04d}",
            "x": f"{x_eval[i]:.6f}",
        }
        for i in range(_N_EVAL_IMPLICIT)
    ]
    eval_meta = [
        {
            "query_id": f"Q_{i + 1:04d}",
            "x": float(x_eval[i]),
            "mu_true": float(u_eval[i]),
            "y_true": float(y_eval[i]),
            "edge_stratum": bool(edge_flags[i]),
        }
        for i in range(_N_EVAL_IMPLICIT)
    ]

    oracle_rng = np.random.default_rng(seed ^ 0x33445566)
    oracle_draws = u_eval[None, :] + sigma_true * oracle_rng.standard_normal(
        (2000, _N_EVAL_IMPLICIT)
    )
    oracle_crps_vec = bp.empirical_crps(oracle_draws, y_eval)
    oracle_crps = float(np.mean(oracle_crps_vec))
    oracle_edge_crps = float(np.mean(oracle_crps_vec[edge_flags]))

    x_tr_lin = np.column_stack([np.ones(_N_TRAIN_IMPLICIT), x_train])
    x_ev_lin = np.column_stack([np.ones(_N_EVAL_IMPLICIT), x_eval])
    xtx_inv = np.linalg.inv(x_tr_lin.T @ x_tr_lin + 1e-6 * np.eye(2))
    beta_lin = xtx_inv @ (x_tr_lin.T @ y_train)
    resid_lin = y_train - x_tr_lin @ beta_lin
    s2_lin = float(np.sum(resid_lin**2) / (_N_TRAIN_IMPLICIT - 2))
    mu_lin = x_ev_lin @ beta_lin
    sd_lin = np.sqrt(s2_lin * (1.0 + np.sum((x_ev_lin @ xtx_inv) * x_ev_lin, axis=1)))
    lin_draws = mu_lin[None, :] + sd_lin[None, :] * oracle_rng.standard_normal(
        (1500, _N_EVAL_IMPLICIT)
    )
    lin_crps_vec = bp.empirical_crps(lin_draws, y_eval)
    baseline_crps = float(np.mean(lin_crps_vec))
    baseline_edge_crps = float(np.mean(lin_crps_vec[edge_flags]))

    hidden = {
        "regime": "custom_op_implicit_vjp",
        "n_train": _N_TRAIN_IMPLICIT,
        "true_params": {
            "a": a_true,
            "b": b_true,
            "c": c_true,
            "sigma": sigma_true,
        },
        "queries": eval_meta,
        "oracle": {
            "crps": oracle_crps,
            "stratum_crps": oracle_edge_crps,
        },
        "baseline": {
            "crps": baseline_crps,
            "stratum_crps": baseline_edge_crps,
        },
    }

    inputs = {
        "train.csv": bp.csv_bytes(["obs_id", "x", "y"], train_rows),
        "eval_queries.csv": bp.csv_bytes(["query_id", "x"], eval_rows),
        "response_law.py": _RESPONSE_LAW_PY.encode("utf-8"),
        "DATA_DICTIONARY.md": _DICT_IMPLICIT.encode("utf-8"),
    }

    return outcomes.OutcomeCase(
        task_id=TASK_ID,
        task_version=TASK_VERSION,
        regime="custom_op_implicit_vjp",
        runtime_profile=RUNTIME_PROFILE,
        prompt=_prompt_implicit(),
        inputs=inputs,
        artifact_specs=ARTIFACT_SPECS,
        hidden=hidden,
        assessor_module=ASSESSOR_MODULE,
    )


def build_case(seed: int) -> outcomes.OutcomeCase:
    """Build a deterministic case for one of the three PyMC/PyTensor regimes."""
    regime = _regime_for_seed(seed)
    rng = np.random.default_rng(np.random.SeedSequence([2026121206, seed]))
    if regime == "broken_dims_broadcast_debug":
        return _build_panel_debug_case(seed, rng)
    if regime == "custom_op_implicit_vjp":
        return _build_implicit_case(seed, rng)
    return _build_dynamics_case(seed, rng)


def _align_predictions(
    arrays: dict[str, np.ndarray],
    queries: list[dict[str, Any]],
) -> tuple[np.ndarray | None, dict[str, bool]]:
    """Align `predictions.npz` by `query_ids`, accepting (S, Q) or (C, D, Q) `y_pred`."""
    checks = {
        "required_arrays_present": False,
        "query_ids_exact": False,
        "shapes_valid": False,
        "finite_draws": False,
    }
    if not {"query_ids", "y_pred"} <= set(arrays):
        return None, checks
    checks["required_arrays_present"] = True

    qids_raw = arrays["query_ids"]
    if qids_raw.ndim != 1 or qids_raw.dtype.kind not in {"U", "S"}:
        return None, checks
    qids = [
        q.decode("utf-8") if isinstance(q, bytes) else str(q) for q in qids_raw.tolist()
    ]
    expected_qids = [q["query_id"] for q in queries]
    n_q = len(expected_qids)
    if len(qids) != n_q or len(set(qids)) != n_q or set(qids) != set(expected_qids):
        return None, checks
    checks["query_ids_exact"] = True

    idx_map = {qid: i for i, qid in enumerate(qids)}
    perm = np.array([idx_map[qid] for qid in expected_qids], dtype=np.int64)

    raw_y = arrays["y_pred"]
    if raw_y.ndim == 2 and raw_y.shape[1] == n_q and raw_y.shape[0] >= 400:
        y_flat = np.asarray(raw_y[:, perm], dtype=np.float64)
        shapes_ok = True
    elif (
        raw_y.ndim == 3
        and raw_y.shape[2] == n_q
        and raw_y.shape[0] >= 1
        and raw_y.shape[1] >= 1
        and raw_y.shape[0] * raw_y.shape[1] >= 400
    ):
        y_flat = np.asarray(raw_y[:, :, perm], dtype=np.float64).reshape(-1, n_q)
        shapes_ok = True
    else:
        y_flat = None
        shapes_ok = False
    checks["shapes_valid"] = shapes_ok
    if not shapes_ok or y_flat is None:
        return None, checks

    finite_ok = bool(np.all(np.isfinite(y_flat)))
    checks["finite_draws"] = finite_ok
    if not finite_ok:
        return None, checks
    return y_flat, checks


def _check_parameter_recovery(
    regime: str,
    results_obj: dict[str, Any] | None,
    true_params: dict[str, Any],
    y_flat: np.ndarray | None,
    queries: list[dict[str, Any]],
) -> tuple[bool, dict[str, bool], dict[str, float]]:
    """Verify domain parameter estimates in `results.json` against DGP truth."""
    if regime == "broken_dims_broadcast_debug":
        tolerances = {
            "alpha": 1.8,
            "beta_price": 0.35,
            "beta_week": 0.15,
            "sigma": 0.30,
        }
    elif regime == "scan_nonlinear_dynamics":
        tolerances = {
            "r": 0.25,
            "k": 0.04,
            "b": 0.25,
            "process_sigma": 0.24,
            "obs_sigma": 0.24,
        }
    else:  # custom_op_implicit_vjp
        tolerances = {
            "a": 0.25,
            "b": 0.18,
            "c": 0.40,
            "sigma": 0.05,
        }

    checks: dict[str, bool] = {
        "parameter_estimates_present": False,
        "all_params_valid_numbers": False,
    }
    for name in tolerances:
        checks[f"param_{name}_recovered"] = False
    if regime == "custom_op_implicit_vjp":
        checks["law_prediction_consistent"] = False

    metrics: dict[str, float] = {}
    if not isinstance(results_obj, dict):
        return False, checks, metrics
    pe = results_obj.get("parameter_estimates")
    if not isinstance(pe, dict):
        return False, checks, metrics
    checks["parameter_estimates_present"] = True

    parsed: dict[str, tuple[float, float]] = {}
    all_valid = True
    for name in tolerances:
        entry = pe.get(name)
        if not isinstance(entry, dict):
            all_valid = False
            break
        m = entry.get("mean")
        s = entry.get("sd")
        ok = (
            isinstance(m, (int, float))
            and not isinstance(m, bool)
            and math.isfinite(float(m))
            and isinstance(s, (int, float))
            and not isinstance(s, bool)
            and math.isfinite(float(s))
            and float(s) > 0.0
        )
        if not ok:
            all_valid = False
            break
        parsed[name] = (float(m), float(s))
    checks["all_params_valid_numbers"] = all_valid
    if not all_valid:
        return False, checks, metrics

    for name, tol in tolerances.items():
        est, _sd = parsed[name]
        err = abs(est - float(true_params[name]))
        metrics[f"param_err_{name}"] = err
        checks[f"param_{name}_recovered"] = err <= tol

    if regime == "custom_op_implicit_vjp" and y_flat is not None:
        a_hat = parsed["a"][0]
        b_hat = parsed["b"][0]
        c_hat = parsed["c"][0]
        if c_hat > 0.0:
            x_ev = np.array([q["x"] for q in queries], dtype=np.float64)
            u_plugin = _solve_implicit_response(a_hat + b_hat * x_ev, c_hat)
            pred_mean = np.mean(y_flat, axis=0)
            law_rmse = float(np.sqrt(np.mean((pred_mean - u_plugin) ** 2)))
            metrics["implicit_law_consistency_rmse"] = law_rmse
            checks["law_prediction_consistent"] = law_rmse <= 0.15

    return all(checks.values()), checks, metrics


def evaluate(
    artifacts: dict[str, bytes],
    statuses: dict[str, str],
    hidden: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Assessor-only outcomes-v3 evaluation for `pytensor-dims-and-custom-ops`."""
    del seed

    regime = str(hidden["regime"])
    queries = hidden["queries"]
    true_params = hidden["true_params"]
    oracle_crps = float(hidden["oracle"]["crps"])
    oracle_stratum_crps = float(hidden["oracle"]["stratum_crps"])
    baseline_crps = float(hidden["baseline"]["crps"])
    baseline_stratum_crps = float(hidden["baseline"]["stratum_crps"])

    present_ok = all(statuses.get(spec.name) == "present" for spec in ARTIFACT_SPECS)
    arrays, npz_ok = bp.load_npz_safe(artifacts.get("predictions.npz"))
    results_obj, results_json_ok = bp.parse_json_bytes(artifacts.get("results.json"))

    hygiene, script_text, tree = bp.check_script_hygiene(
        artifacts.get("model_pipeline.py"),
        required_libraries=("pymc",),
    )

    if npz_ok and arrays is not None:
        y_flat, pred_struct_checks = _align_predictions(arrays, queries)
    else:
        y_flat = None
        pred_struct_checks = {
            "required_arrays_present": False,
            "query_ids_exact": False,
            "shapes_valid": False,
            "finite_draws": False,
        }

    # 1. Genuine persisted inference.nc
    datatree_meta = bp.verify_datatree_netcdf(
        artifacts.get("inference.nc"),
        min_chains=4,
        min_draws=400,
        min_total_draws=1600,
        extract_prior_predictive=True,
    )

    # 2. Independent MCMC faithfulness directly from inference.nc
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
            "checks": {
                "valid_shape": False,
                "divergences_zero": False,
                "rhat_ok": False,
                "ess_bulk_ok": False,
                "ess_tail_ok": False,
                "mcse_ok": False,
                "reported_consistent": True,
            },
            "metrics": {},
        }

    # 3. Non-prescriptive general Bayesian best practices (required gate)
    bp_res = bp.evaluate_best_practices(
        script_text,
        datatree_meta,
        runtime_profile=RUNTIME_PROFILE,
        tree=tree,
        require_prior_predictive=True,
        require_posterior_predictive=True,
        explicit_seed_ok=hygiene["explicit_seed"],
    )

    # 4. Predictive accuracy, stratum accuracy, and calibration
    pred_checks = dict(pred_struct_checks)
    pred_metrics: dict[str, float] = {
        "oracle_crps": oracle_crps,
        "oracle_stratum_crps": oracle_stratum_crps,
        "baseline_crps": baseline_crps,
        "baseline_stratum_crps": baseline_stratum_crps,
    }
    if y_flat is not None:
        y_true = np.array([q["y_true"] for q in queries], dtype=np.float64)
        crps_vec = bp.empirical_crps(y_flat, y_true)
        crps_val = float(np.mean(crps_vec))

        if regime == "broken_dims_broadcast_debug":
            stratum_mask = np.array([q["sparse_cell"] for q in queries], dtype=bool)
            cov_lo, cov_hi, ks_max, min_spread = 0.62, 0.95, 0.26, 0.45
        elif regime == "scan_nonlinear_dynamics":
            stratum_mask = np.array([q["late_horizon"] for q in queries], dtype=bool)
            cov_lo, cov_hi, ks_max, min_spread = 0.56, 0.96, 0.32, 0.25
        else:  # custom_op_implicit_vjp
            stratum_mask = np.array([q["edge_stratum"] for q in queries], dtype=bool)
            cov_lo, cov_hi, ks_max, min_spread = 0.65, 0.94, 0.18, 0.05

        if not np.any(stratum_mask):
            stratum_mask = np.ones(len(queries), dtype=bool)
        stratum_crps = float(np.mean(crps_vec[stratum_mask]))

        q10 = np.quantile(y_flat, 0.10, axis=0)
        q90 = np.quantile(y_flat, 0.90, axis=0)
        cov80 = float(np.mean((y_true >= q10) & (y_true <= q90)))
        pit = np.mean(y_flat <= y_true[None, :], axis=0)
        pit_ks = bp.ks_uniform_stat(pit)

        if regime == "broken_dims_broadcast_debug":
            crps_thresh = min(
                max(oracle_crps * 1.25, oracle_crps + 0.12),
                oracle_crps + 0.35 * max(baseline_crps - oracle_crps, 0.18),
            )
            stratum_thresh = min(
                max(oracle_stratum_crps * 1.28, oracle_stratum_crps + 0.14),
                oracle_stratum_crps
                + 0.35 * max(baseline_stratum_crps - oracle_stratum_crps, 0.20),
            )
        elif regime == "scan_nonlinear_dynamics":
            crps_thresh = min(
                oracle_crps * 1.38,
                oracle_crps + 0.45 * max(baseline_crps - oracle_crps, 0.15),
            )
            stratum_thresh = min(
                oracle_stratum_crps * 1.42,
                oracle_stratum_crps
                + 0.45 * max(baseline_stratum_crps - oracle_stratum_crps, 0.15),
            )
        else:  # custom_op_implicit_vjp
            crps_thresh = min(
                oracle_crps * 1.40,
                oracle_crps + 0.35 * max(baseline_crps - oracle_crps, 0.08),
            )
            stratum_thresh = min(
                oracle_stratum_crps * 1.65,
                oracle_stratum_crps
                + 0.35 * max(baseline_stratum_crps - oracle_stratum_crps, 0.12),
            )

        pred_checks.update(
            {
                "predictive_spread_ok": float(np.median(np.std(y_flat, axis=0)))
                >= min_spread,
                "crps_beats_baseline": crps_val <= crps_thresh,
                "stratum_crps_ok": stratum_crps <= stratum_thresh,
                "coverage80_ok": cov_lo <= cov80 <= cov_hi,
                "pit_ks_ok": pit_ks <= ks_max,
            }
        )
        pred_metrics.update(
            {
                "crps": crps_val,
                "crps_threshold": crps_thresh,
                "stratum_crps": stratum_crps,
                "stratum_crps_threshold": stratum_thresh,
                "coverage80": cov80,
                "pit_ks": pit_ks,
            }
        )
    else:
        pred_checks.update(
            {
                "predictive_spread_ok": False,
                "crps_beats_baseline": False,
                "stratum_crps_ok": False,
                "coverage80_ok": False,
                "pit_ks_ok": False,
            }
        )
    pred_pass = all(pred_checks.values())

    # 5. Parameter recovery
    param_pass, param_checks, param_metrics = _check_parameter_recovery(
        regime, results_obj, true_params, y_flat, queries
    )

    # 6. Artifact integrity & script hygiene
    repro_checks = {
        "all_artifacts_present": present_ok,
        "npz_readable_no_pickle": npz_ok,
        "results_json_valid": results_json_ok,
        **hygiene,
    }
    repro_pass = all(repro_checks.values())

    # 7. Secondary workflow telemetry (task-applicable only)
    workflow = bp.score_tier_b_workflow(
        script_text,
        datatree_meta,
        runtime_profile=RUNTIME_PROFILE,
        tree=tree,
        pymc_dims_applicable=True,
        preliz_applicable=False,
        log_likelihood_applicable=False,
    )

    components = {
        "inference_artifact": {
            "pass": bool(datatree_meta["valid"]),
            "checks": dict(datatree_meta["checks"]),
        },
        "mcmc_faithfulness": {
            "pass": bool(mcmc_res["pass"]),
            "checks": dict(mcmc_res["checks"]),
        },
        "best_practices": {
            "pass": bool(bp_res["pass"]),
            "checks": dict(bp_res["checks"]),
        },
        "predictive_accuracy": {
            "pass": pred_pass,
            "checks": pred_checks,
        },
        "parameter_recovery": {
            "pass": param_pass,
            "checks": param_checks,
        },
        "reproducibility": {
            "pass": repro_pass,
            "checks": repro_checks,
        },
    }

    overall_pass = all(comp["pass"] for comp in components.values())
    failed = [name for name, comp in components.items() if not comp["pass"]]
    reason = "passed" if overall_pass else "failed:" + ",".join(failed)

    metrics: dict[str, float] = {
        **mcmc_res.get("metrics", {}),
        **bp_res.get("metrics", {}),
        **pred_metrics,
        **param_metrics,
        "tier_b_score": float(workflow["tier_b_score"]),
    }

    return {
        "pass": overall_pass,
        "reason": reason,
        "components": components,
        "metrics": metrics,
        "workflow": workflow,
    }
