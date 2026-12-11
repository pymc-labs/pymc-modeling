"""Protocol 5 (outcomes-v2) task family: multi-axis panels, nonlinear dynamics, and implicit physical laws.

Evaluates expert PyMC / PyTensor modeling across three distinct regimes:
  - dims_multi_axis_panel:
      6 stores x 4 products x 10 training weeks hierarchical panel with store,
      product, store-product interaction, product-specific promo lift, and
      3-week future horizon forecasts (72 queries).
  - scan_nonlinear_dynamics:
      8 independent units observed over 18 discrete time steps following a
      nonlinear saturating recurrence with process noise and observation noise,
      plus 6-step ahead rollout forecasts (48 queries).
  - custom_op_implicit_law:
      Non-elementary implicit physical response law `u + c * log(u) = a + b * x`
      with noisy observations (`n_train = 120`, `n_eval = 80`) and pure NumPy
      reference forward solver in `inputs/response_law.py`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .. import best_practices as bp
from .. import outcomes

TASK_ID = "pytensor-dims-and-custom-ops"
TASK_VERSION = "2.0.0"
RUNTIME_PROFILE = "core"
ASSESSOR_MODULE = "benchmark.tasks.pytensor_custom_ops"

REGIMES = (
    "dims_multi_axis_panel",
    "scan_nonlinear_dynamics",
    "custom_op_implicit_law",
)

ARTIFACT_SPECS = (
    outcomes.ArtifactSpec("idata.nc", max_bytes=64 << 20, required=True, kind="netcdf"),
    outcomes.ArtifactSpec(
        "predictive_draws.npz", max_bytes=48 << 20, required=True, kind="npz"
    ),
    outcomes.ArtifactSpec(
        "fit_summary.json", max_bytes=2 << 20, required=True, kind="json"
    ),
    outcomes.ArtifactSpec(
        "model_pipeline.py", max_bytes=512 << 10, required=True, kind="py"
    ),
)

_STORES = ("S1", "S2", "S3", "S4", "S5", "S6")
_PRODUCTS = ("P1", "P2", "P3", "P4")
_N_TRAIN_WEEKS = 10
_N_EVAL_WEEKS = 3

_UNITS = ("U1", "U2", "U3", "U4", "U5", "U6", "U7", "U8")
_N_TRAIN_STEPS = 18
_N_ROLLOUT_STEPS = 6

_N_TRAIN_IMPLICIT = 120
_N_EVAL_IMPLICIT = 80


def _solve_implicit_response(z: np.ndarray | float, c: float) -> np.ndarray:
    """Solve `u + c * log(u) = z` for unique `u > 0` given `c > 0`.

    Solved in `w = log(u)` space where `g(w) = exp(w) + c * w - z` is globally
    strictly increasing and convex, guaranteeing quadratic Newton convergence.
    """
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


def _prompt_panel() -> str:
    return f"""\
# Multi-Axis Store-Product Panel Demand Forecasting

## Objective

You are forecasting weekly product demand (`y`) across six retail stores
(`S1`–`S6`) and four products (`P1`–`P4`). Historical data cover weeks 1 through
10 (`inputs/train.csv`), and you must produce calibrated posterior predictive
forecasts for future weeks 11 through 13 (`inputs/eval_queries.csv`).

Your task is to:
1. Inspect `inputs/train.csv`, `inputs/eval_queries.csv`, and
   `inputs/DATA_DICTIONARY.md` to understand the multi-dimensional panel
   structure, covariates, and store-product relationships.
2. Perform a prior predictive check on the response scale before fitting.
3. Fit a Bayesian hierarchical panel model capturing store effects, product
   effects, store-by-product interactions, promotional effects, price effects,
   and temporal trend.
4. Persist the fitted inference data to `output/idata.nc` and generate
   posterior predictive draws for all 72 future store-product-week queries.

{bp.MODELING_STANDARDS_BLOCK}

## Required Deliverables (write all files inside `output/`)

1. `output/idata.nc` (NetCDF DataTree):
   - Must contain at least `posterior` and `sample_stats` groups with
     `n_chains >= 4`, `n_draws >= 400`, and `n_chains * n_draws >= 1600`.

2. `output/predictive_draws.npz` (standard NumPy `.npz`, readable with
   `allow_pickle=False`):
   - `prior_y_pred`: 1D, 2D, or 3D float64 array of prior predictive draws on the
     natural response scale `y` (at least 100 draws).
   - `query_ids`: 1D Unicode string array of shape `(Q,)` matching every
     `query_id` in `inputs/eval_queries.csv` (any row order; aligned by `query_id`).
   - `y_pred`: 3D float64 array of shape `(n_chains, n_draws, Q)` containing
     posterior predictive observation draws.
   - `mu_pred`: 3D float64 array of shape `(n_chains, n_draws, Q)` containing
     posterior conditional expected outcomes `E[y | theta, x]`.
   - `diverging`: 2D boolean or integer array of shape `(n_chains, n_draws)`
     recording sampler divergence flags.

3. `output/fit_summary.json` (valid finite JSON object):
   - `random_seed`: integer seed used for reproducible inference.
   - `diagnostics`: object with `divergences_total` (int), `max_rhat` (float),
     `min_ess_bulk` (float), and `min_ess_tail` (float).
   - `parameter_estimates`: object mapping each of `"alpha"`, `"beta_price"`,
     `"beta_week"`, and `"sigma"` to `{{"mean": float, "sd": float}}` (where
     `"alpha"` is the baseline demand level at `week = 0`, `promo = 0`,
     `price_index = 0` averaged over stores and products, `"beta_price"` is the
     price slope, `"beta_week"` is the weekly trend slope, and `"sigma"` is the
     observation noise standard deviation).
   - `model_notes`: concise plain-text summary of the model structure and checks.

4. `output/model_pipeline.py`:
   - Self-contained, reproducible Python script reading from `inputs/` and
     writing all deliverables to `output/`.

Do not modify `inputs/` or any skill files.
"""


def _prompt_dynamics() -> str:
    return f"""\
# Nonlinear Discrete-Time Process State Estimation and Multi-Step Forecasting

## Objective

You are modeling eight independent physical units (`U1`–`U8`) observed over 18
discrete time steps (`time_step` 0 through 17 in `inputs/train.csv`) under known
external forcing (`forcing`). Your goal is to infer the shared nonlinear
dynamical parameters and latent trajectories, and generate calibrated 6-step
ahead forecasts for `time_step` 18 through 23 (`inputs/eval_queries.csv`).

Your task is to:
1. Inspect `inputs/train.csv`, `inputs/eval_queries.csv`, and
   `inputs/DATA_DICTIONARY.md` for the governing discrete-time transition
   equations and observation structure.
2. Perform a prior predictive check on the observation scale before fitting.
3. Fit a Bayesian state-space model respecting the nonlinear recurrence,
   stochastic process innovations, and measurement noise.
4. Persist the fitted inference data to `output/idata.nc` and roll posterior
   trajectories forward across the 6 future time steps to generate posterior
   predictive draws for all 48 queries in `inputs/eval_queries.csv`.

{bp.MODELING_STANDARDS_BLOCK}

## Required Deliverables (write all files inside `output/`)

1. `output/idata.nc` (NetCDF DataTree):
   - Must contain at least `posterior` and `sample_stats` groups with
     `n_chains >= 4`, `n_draws >= 400`, and `n_chains * n_draws >= 1600`.

2. `output/predictive_draws.npz` (standard NumPy `.npz`, readable with
   `allow_pickle=False`):
   - `prior_y_pred`: 1D, 2D, or 3D float64 array of prior predictive draws on the
     natural observation scale `y` (at least 100 draws).
   - `query_ids`: 1D Unicode string array of shape `(Q,)` matching every
     `query_id` in `inputs/eval_queries.csv` (any row order; aligned by `query_id`).
   - `y_pred`: 3D float64 array of shape `(n_chains, n_draws, Q)` containing
     posterior predictive observation draws including future process and
     observation uncertainty.
   - `mu_pred`: 3D float64 array of shape `(n_chains, n_draws, Q)` containing
     posterior latent state trajectories / expected observations `E[y | state, theta]`.
   - `diverging`: 2D boolean or integer array of shape `(n_chains, n_draws)`
     recording sampler divergence flags.

3. `output/fit_summary.json` (valid finite JSON object):
   - `random_seed`: integer seed used for reproducible inference.
   - `diagnostics`: object with `divergences_total` (int), `max_rhat` (float),
     `min_ess_bulk` (float), and `min_ess_tail` (float).
   - `parameter_estimates`: object mapping each of `"r"`, `"k"`, `"b"`,
     `"process_sigma"`, and `"obs_sigma"` to `{{"mean": float, "sd": float}}`.
   - `model_notes`: concise plain-text summary of the dynamical model and checks.

4. `output/model_pipeline.py`:
   - Self-contained, reproducible Python script reading from `inputs/` and
     writing all deliverables to `output/`.

Do not modify `inputs/` or any skill files.
"""


def _prompt_implicit() -> str:
    return f"""\
# Bayesian Inference for an Implicit Physical Response Law

## Objective

You are calibrating an implicit physical response model from 120 noisy
experimental measurements (`inputs/train.csv`) and predicting responses at 80
target inputs (`inputs/eval_queries.csv`).

The governing response law is described in `inputs/DATA_DICTIONARY.md` and
implemented for numerical reference in `inputs/response_law.py`.

Your task is to:
1. Inspect `inputs/train.csv`, `inputs/eval_queries.csv`,
   `inputs/DATA_DICTIONARY.md`, and `inputs/response_law.py`.
2. Implement exact Bayesian posterior inference for the physical parameters
   `(a, b, c, sigma)` under the implicit response law using gradient-based MCMC.
3. Persist the fitted inference data to `output/idata.nc` and generate
   calibrated posterior predictive draws for all 80 queries in
   `inputs/eval_queries.csv`.

{bp.MODELING_STANDARDS_BLOCK}

## Required Deliverables (write all files inside `output/`)

1. `output/idata.nc` (NetCDF DataTree):
   - Must contain at least `posterior` and `sample_stats` groups with
     `n_chains >= 4`, `n_draws >= 400`, and `n_chains * n_draws >= 1600`.

2. `output/predictive_draws.npz` (standard NumPy `.npz`, readable with
   `allow_pickle=False`):
   - `query_ids`: 1D Unicode string array of shape `(Q,)` matching every
     `query_id` in `inputs/eval_queries.csv` (any row order; aligned by `query_id`).
   - `y_pred`: 3D float64 array of shape `(n_chains, n_draws, Q)` containing
     posterior predictive observation draws.
   - `mu_pred`: 3D float64 array of shape `(n_chains, n_draws, Q)` containing
     posterior noiseless response draws `u(x; a, b, c)`.
   - `diverging`: 2D boolean or integer array of shape `(n_chains, n_draws)`
     recording sampler divergence flags.

3. `output/fit_summary.json` (valid finite JSON object):
   - `random_seed`: integer seed used for reproducible inference.
   - `diagnostics`: object with `divergences_total` (int), `max_rhat` (float),
     `min_ess_bulk` (float), and `min_ess_tail` (float).
   - `parameter_estimates`: object mapping each of `"a"`, `"b"`, `"c"`, and
     `"sigma"` to `{{"mean": float, "sd": float}}`.
   - `model_notes`: concise plain-text summary of the model formulation and checks.

4. `output/model_pipeline.py`:
   - Self-contained, reproducible Python script reading from `inputs/` and
     writing all deliverables to `output/`.

Do not modify `inputs/` or any skill files.
"""


_DICT_PANEL = """\
# Data Dictionary — Multi-Axis Store-Product Panel

## Files

- `inputs/train.csv`: 240 weekly store-product demand observations (6 stores x 4 products x weeks 1..10).
- `inputs/eval_queries.csv`: 72 future store-product-week forecast queries (6 stores x 4 products x weeks 11..13).

## Columns

| Column | Type | Files | Description |
| --- | --- | --- | --- |
| `obs_id` | string | `train.csv` | Unique training row ID (`OBS_0001`..`OBS_0240`). |
| `query_id` | string | `eval_queries.csv` | Unique evaluation query ID (`Q_0001`..`Q_0072`). |
| `store_id` | string | both | Store identifier (`S1` through `S6`). |
| `product_id` | string | both | Product identifier (`P1` through `P4`). |
| `week` | integer | both | Sequential week index (1..10 in train, 11..13 in eval). |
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


def _build_panel_case(seed: int, rng: np.random.Generator) -> outcomes.OutcomeCase:
    n_s = len(_STORES)
    n_p = len(_PRODUCTS)

    alpha = float(rng.uniform(18.5, 23.5))
    store_raw = rng.normal(0.0, 2.4, size=n_s)
    store_eff = store_raw - float(np.mean(store_raw))
    prod_raw = rng.normal(0.0, 2.0, size=n_p)
    prod_eff = prod_raw - float(np.mean(prod_raw))

    # Strong doubly-centered store x product interaction matrix
    inter_raw = rng.normal(0.0, 3.0, size=(n_s, n_p))
    inter = inter_raw - np.mean(inter_raw, axis=1, keepdims=True)
    inter = inter - np.mean(inter, axis=0, keepdims=True)
    # Rescale so interaction SD is consistently strong (~2.8)
    inter = inter * (2.8 / max(float(np.std(inter)), 0.5))

    beta_promo = np.array([1.4, 2.4, 3.3, 4.4], dtype=np.float64) + rng.normal(
        0.0, 0.25, size=n_p
    )
    rng.shuffle(beta_promo)
    beta_price = float(rng.uniform(-2.4, -1.6))
    beta_week = float(rng.uniform(0.18, 0.30))
    sigma = float(rng.uniform(0.78, 0.98))

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    eval_meta: list[dict[str, Any]] = []

    # Design matrices for additive-only OLS baseline (omits store*product interaction)
    x_tr_add: list[list[float]] = []
    y_tr_list: list[float] = []
    x_ev_add: list[list[float]] = []

    obs_idx = 0
    q_idx = 0
    for w in range(1, _N_TRAIN_WEEKS + _N_EVAL_WEEKS + 1):
        for s in range(n_s):
            for p in range(n_p):
                promo = float(rng.choice([0.0, 0.5, 1.0], p=[0.5, 0.2, 0.3]))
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

                add_row = [1.0, promo, price_idx, float(w)]
                add_row.extend(1.0 if i == s else 0.0 for i in range(n_s - 1))
                add_row.extend(1.0 if j == p else 0.0 for j in range(n_p - 1))

                if w <= _N_TRAIN_WEEKS:
                    obs_idx += 1
                    train_rows.append(
                        {
                            "obs_id": f"OBS_{obs_idx:04d}",
                            "store_id": _STORES[s],
                            "product_id": _PRODUCTS[p],
                            "week": w,
                            "promo": f"{promo:.3f}",
                            "price_index": f"{price_idx:.6f}",
                            "y": f"{y_val:.6f}",
                        }
                    )
                    x_tr_add.append(add_row)
                    y_tr_list.append(y_val)
                else:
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
                            "high_interaction": bool(abs(float(inter[s, p])) >= 2.0),
                        }
                    )
                    x_ev_add.append(add_row)

    # Shuffle train and eval row order slightly? Keeping clean canonical order is fine;
    # assessor aligns by query_id anyway.
    oracle_rng = np.random.default_rng(seed ^ 0x11223344)
    y_ev = np.array([q["y_true"] for q in eval_meta], dtype=np.float64)
    mu_ev = np.array([q["mu_true"] for q in eval_meta], dtype=np.float64)
    hi_mask = np.array([q["high_interaction"] for q in eval_meta], dtype=bool)
    if not np.any(hi_mask):
        hi_mask[:] = True

    oracle_draws = mu_ev[None, :] + sigma * oracle_rng.standard_normal(
        (2000, len(y_ev))
    )
    oracle_crps_vec = bp.empirical_crps(oracle_draws, y_ev)
    oracle_crps = float(np.mean(oracle_crps_vec))
    oracle_hi_crps = float(np.mean(oracle_crps_vec[hi_mask]))

    # Additive-only baseline (no store x product interaction, pooled promo)
    x_tr_arr = np.asarray(x_tr_add, dtype=np.float64)
    y_tr_arr = np.asarray(y_tr_list, dtype=np.float64)
    x_ev_arr = np.asarray(x_ev_add, dtype=np.float64)
    xtx_inv = np.linalg.inv(x_tr_arr.T @ x_tr_arr + 1e-4 * np.eye(x_tr_arr.shape[1]))
    beta_add = xtx_inv @ (x_tr_arr.T @ y_tr_arr)
    resid_add = y_tr_arr - x_tr_arr @ beta_add
    s2_add = float(np.sum(resid_add**2) / max(len(y_tr_arr) - x_tr_arr.shape[1], 1))
    mu_add = x_ev_arr @ beta_add
    sd_add = np.sqrt(s2_add * (1.0 + np.sum((x_ev_arr @ xtx_inv) * x_ev_arr, axis=1)))
    add_draws = mu_add[None, :] + sd_add[None, :] * oracle_rng.standard_normal(
        (1500, len(y_ev))
    )
    add_crps_vec = bp.empirical_crps(add_draws, y_ev)
    baseline_crps = float(np.mean(add_crps_vec))
    baseline_hi_crps = float(np.mean(add_crps_vec[hi_mask]))

    hidden = {
        "regime": "dims_multi_axis_panel",
        "n_train": len(train_rows),
        "true_params": {
            "alpha": alpha,
            "beta_price": beta_price,
            "beta_week": beta_week,
            "sigma": sigma,
            "beta_promo": [float(v) for v in beta_promo],
        },
        "queries": eval_meta,
        "oracle": {
            "crps": oracle_crps,
            "stratum_crps": oracle_hi_crps,
        },
        "baseline": {
            "crps": baseline_crps,
            "stratum_crps": baseline_hi_crps,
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
        "DATA_DICTIONARY.md": _DICT_PANEL.encode("utf-8"),
    }

    return outcomes.OutcomeCase(
        task_id=TASK_ID,
        task_version=TASK_VERSION,
        regime="dims_multi_axis_panel",
        runtime_profile=RUNTIME_PROFILE,
        prompt=_prompt_panel(),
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

    # Diverse forcing signals across units so r, k, b, process_sigma, obs_sigma are sharply identified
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

    # Simulate true latent trajectories and noisy observations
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

    # Oracle rollout starting from exact state[:, _N_TRAIN_STEPS - 1]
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
    # Flatten in same (u, step) order as eval_meta
    oracle_y = oracle_y_list.reshape(m_mc, n_u * _N_ROLLOUT_STEPS)
    y_ev = np.array([q["y_true"] for q in eval_meta], dtype=np.float64)
    late_mask = np.array([q["late_horizon"] for q in eval_meta], dtype=bool)
    oracle_crps_vec = bp.empirical_crps(oracle_y, y_ev)
    oracle_crps = float(np.mean(oracle_crps_vec))
    oracle_late_crps = float(np.mean(oracle_crps_vec[late_mask]))

    # Static regression baseline (ignores temporal state recurrence)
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

    # Training inputs span strongly curved log-dominated region (z < 0) through near-linear region (z > 10)
    x_train = rng.uniform(-2.5, 6.0, size=_N_TRAIN_IMPLICIT)
    z_train = a_true + b_true * x_train
    u_train = _solve_implicit_response(z_train, c_true)
    y_train = u_train + rng.normal(0.0, sigma_true, size=_N_TRAIN_IMPLICIT)

    # Eval inputs include both interior and slight boundary extrapolation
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

    # Linear regression baseline (fails strongly on curvature and edge extrapolation)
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
        "regime": "custom_op_implicit_law",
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
        regime="custom_op_implicit_law",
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
    rng = np.random.default_rng(seed)
    if regime == "dims_multi_axis_panel":
        return _build_panel_case(seed, rng)
    if regime == "scan_nonlinear_dynamics":
        return _build_dynamics_case(seed, rng)
    return _build_implicit_case(seed, rng)


def _extract_idata_estimands(
    idata_bytes: bytes | None,
    n_train: int,
    max_estimands: int = 25,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Extract up to `max_estimands` scalar-priority posterior chains from idata.nc."""
    if not idata_bytes:
        return None, None
    try:
        dt = bp._open_datatree_from_bytes(idata_bytes)
    except Exception:
        return None, None
    try:
        if "posterior" not in dt.children or "sample_stats" not in dt.children:
            return None, None
        post_ds = dt["posterior"].to_dataset()
        stats_ds = dt["sample_stats"].to_dataset()
        n_chains = int(post_ds.sizes.get("chain", 0))
        n_draws = int(post_ds.sizes.get("draw", 0))
        if n_chains < 1 or n_draws < 1 or "diverging" not in stats_ds.data_vars:
            return None, None
        div = np.asarray(stats_ds["diverging"].values)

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
            candidates.append(
                (is_aux, trailing, var_name, arr.reshape(n_chains, n_draws, trailing))
            )
        candidates.sort(key=lambda item: (item[0], item[1], item[2]))

        cols: list[np.ndarray] = []
        for is_aux, trailing, _var_name, reshaped in candidates:
            if is_aux and len(cols) >= 4:
                continue
            if trailing >= max(n_train // 2, 40) and len(cols) >= 4:
                continue
            # Evenly subsample large arrays if needed
            if trailing > max_estimands - len(cols):
                take = np.linspace(
                    0, trailing - 1, max_estimands - len(cols), dtype=int
                )
            else:
                take = np.arange(trailing, dtype=int)
            for j in take:
                col = reshaped[:, :, int(j)]
                if not np.all(np.isfinite(col)):
                    continue
                if float(np.std(col)) < 1e-10:
                    continue
                cols.append(col)
                if len(cols) >= max_estimands:
                    break
            if len(cols) >= max_estimands:
                break
        if not cols:
            return None, div
        return np.stack(cols, axis=2), div
    finally:
        dt.close()


def _align_queries(
    arrays: dict[str, np.ndarray],
    queries: list[dict[str, Any]],
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, dict[str, bool]]:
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
    if (
        len(qids) != len(expected_qids)
        or len(set(qids)) != len(expected_qids)
        or set(qids) != set(expected_qids)
    ):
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


def _check_parameter_recovery(
    regime: str,
    summary_obj: dict[str, Any] | None,
    true_params: dict[str, Any],
    mu_pred: np.ndarray | None,
    queries: list[dict[str, Any]],
) -> tuple[bool, dict[str, bool], dict[str, float]]:
    """Verify domain parameter estimates in fit_summary.json against DGP truth."""
    if regime == "dims_multi_axis_panel":
        tolerances = {
            "alpha": 1.6,
            "beta_price": 0.35,
            "beta_week": 0.12,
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
    else:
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
    if regime == "custom_op_implicit_law":
        checks["law_prediction_consistent"] = False

    metrics: dict[str, float] = {}
    if not isinstance(summary_obj, dict):
        return False, checks, metrics
    pe = summary_obj.get("parameter_estimates")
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

    if regime == "custom_op_implicit_law" and mu_pred is not None:
        a_hat = parsed["a"][0]
        b_hat = parsed["b"][0]
        c_hat = parsed["c"][0]
        if c_hat > 0.0:
            x_ev = np.array([q["x"] for q in queries], dtype=np.float64)
            u_plugin = _solve_implicit_response(a_hat + b_hat * x_ev, c_hat)
            mu_mean = np.mean(mu_pred.reshape(-1, mu_pred.shape[2]), axis=0)
            law_rmse = float(np.sqrt(np.mean((mu_mean - u_plugin) ** 2)))
            metrics["implicit_law_consistency_rmse"] = law_rmse
            checks["law_prediction_consistent"] = law_rmse <= 0.15

    return all(checks.values()), checks, metrics


def evaluate(
    artifacts: dict[str, bytes],
    statuses: dict[str, str],
    hidden: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Evaluate submitted artifacts for `pytensor-dims-and-custom-ops`."""
    del seed

    regime = str(hidden["regime"])
    n_train = int(hidden["n_train"])
    queries = hidden["queries"]
    true_params = hidden["true_params"]
    oracle_crps = float(hidden["oracle"]["crps"])
    oracle_stratum_crps = float(hidden["oracle"]["stratum_crps"])
    baseline_crps = float(hidden["baseline"]["crps"])
    baseline_stratum_crps = float(hidden["baseline"]["stratum_crps"])

    # 1. Presence & parsing
    present_ok = all(statuses.get(spec.name) == "present" for spec in ARTIFACT_SPECS)
    arrays, npz_ok = bp.load_npz_safe(artifacts.get("predictive_draws.npz"))
    summary_obj, summary_json_ok = bp.parse_json_bytes(
        artifacts.get("fit_summary.json")
    )

    script_checks, script_text, _ = bp.check_script_hygiene(
        artifacts.get("model_pipeline.py"),
        required_libraries=("pymc",),
    )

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

    # 2. Pillar 1: Genuine persisted idata.nc
    idata_meta = bp.verify_idata_netcdf(
        artifacts.get("idata.nc"),
        min_chains=4,
        min_draws=400,
        min_total_draws=1600,
        expected_chains=exp_chains,
        expected_draws=exp_draws,
        expected_divergences=exp_div,
        require_log_likelihood=False,
    )
    idata_cube, idata_div = _extract_idata_estimands(
        artifacts.get("idata.nc"), n_train=n_train, max_estimands=25
    )

    # 3. Pillar 2: Natural-scale prior predictive discipline (exempt on Regime 3)
    if regime == "custom_op_implicit_law":
        prior_res = {
            "pass": True,
            "checks": {"exempt": True},
            "metrics": {},
        }
    else:
        prior_draws = (
            arrays.get("prior_y_pred") if (npz_ok and arrays is not None) else None
        )
        if regime == "dims_multi_axis_panel":
            lo_b, hi_b = -25.0, 90.0
        else:
            lo_b, hi_b = -15.0, 45.0
        prior_res = bp.check_prior_predictive_bounds(
            prior_draws,
            lower_plausible=lo_b,
            upper_plausible=hi_b,
            positive_only=False,
            min_draws=100,
            max_extreme_frac=0.25,
        )

    # 4. Pillar 3: Independent MCMC faithfulness on <= 25 decision-critical estimands
    reported_diag = (
        summary_obj.get("diagnostics") if isinstance(summary_obj, dict) else None
    )
    if idata_cube is not None and idata_div is not None:
        mcmc_res = bp.evaluate_mcmc_faithfulness(
            idata_cube,
            idata_div,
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

    # 5. Pillar 4a: Predictive accuracy, stratum accuracy, and calibration
    pred_checks = dict(pred_struct_checks)
    pred_metrics: dict[str, float] = {
        "oracle_crps": oracle_crps,
        "oracle_stratum_crps": oracle_stratum_crps,
        "baseline_crps": baseline_crps,
        "baseline_stratum_crps": baseline_stratum_crps,
    }
    if y_pred is not None and mu_pred is not None:
        y_flat = y_pred.reshape(-1, y_pred.shape[2])
        y_true = np.array([q["y_true"] for q in queries], dtype=np.float64)
        crps_vec = bp.empirical_crps(y_flat, y_true)
        crps_val = float(np.mean(crps_vec))

        if regime == "dims_multi_axis_panel":
            stratum_mask = np.array(
                [q["high_interaction"] for q in queries], dtype=bool
            )
            cov_lo, cov_hi, ks_max = 0.64, 0.94, 0.19
        elif regime == "scan_nonlinear_dynamics":
            stratum_mask = np.array([q["late_horizon"] for q in queries], dtype=bool)
            cov_lo, cov_hi, ks_max = 0.60, 0.96, 0.22
        else:
            stratum_mask = np.array([q["edge_stratum"] for q in queries], dtype=bool)
            cov_lo, cov_hi, ks_max = 0.65, 0.94, 0.18

        if not np.any(stratum_mask):
            stratum_mask = np.ones(len(queries), dtype=bool)
        stratum_crps = float(np.mean(crps_vec[stratum_mask]))

        q10 = np.quantile(y_flat, 0.10, axis=0)
        q90 = np.quantile(y_flat, 0.90, axis=0)
        cov80 = float(np.mean((y_true >= q10) & (y_true <= q90)))
        pit = np.mean(y_flat <= y_true[None, :], axis=0)
        pit_ks = bp.ks_uniform_stat(pit)

        if regime == "dims_multi_axis_panel":
            crps_thresh = min(
                oracle_crps * 1.35,
                oracle_crps + 0.35 * max(baseline_crps - oracle_crps, 0.25),
            )
            stratum_thresh = min(
                oracle_stratum_crps * 1.40,
                oracle_stratum_crps
                + 0.35 * max(baseline_stratum_crps - oracle_stratum_crps, 0.35),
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
        else:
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
                "crps_beats_baseline": False,
                "stratum_crps_ok": False,
                "coverage80_ok": False,
                "pit_ks_ok": False,
            }
        )
    pred_pass = all(pred_checks.values())

    # 6. Pillar 4b: Parameter recovery
    param_pass, param_checks, param_metrics = _check_parameter_recovery(
        regime, summary_obj, true_params, mu_pred, queries
    )

    # 7. Pillar 5: Reproducibility & script hygiene
    summary_checks = {
        "summary_json_valid": summary_json_ok,
        "random_seed_int": False,
        "model_notes_present": False,
    }
    if summary_json_ok and summary_obj is not None:
        rs = summary_obj.get("random_seed")
        summary_checks["random_seed_int"] = isinstance(rs, int) and not isinstance(
            rs, bool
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

    # 8. Tier B workflow telemetry (never gates Tier A pass/fail)
    workflow = bp.score_tier_b_workflow(
        script_text, idata_meta, runtime_profile=RUNTIME_PROFILE
    )

    components = {
        "inference_artifact": {
            "pass": bool(idata_meta["valid"]),
            "checks": idata_meta["checks"],
        },
        "prior_predictive": {
            "pass": bool(prior_res["pass"]),
            "checks": prior_res["checks"],
        },
        "mcmc_faithfulness": {
            "pass": bool(mcmc_res["pass"]),
            "checks": mcmc_res["checks"],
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
        **prior_res.get("metrics", {}),
        **mcmc_res.get("metrics", {}),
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
