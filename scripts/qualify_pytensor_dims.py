"""Offline qualification harness for `pytensor_dims.py` (Protocol 5 / core runtime).

Verifies:
1. All 3 regimes build cleanly, serialize `hidden` to finite JSON, and leak zero
   regime names or bug hints into `TASK.md` or `inputs/`.
2. Running the exact `inputs/buggy_model.py` starter exits 0 (silent bug!) and
   FAILS targeted evaluator checks on 3/3 regimes.
3. Clean repaired reference solutions PASS 3/3 regimes on all components
   (`artifact_integrity`, `computation`, `scientific_recovery`).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_task_module():
    """Import `pytensor_dims` and `outcomes` from the repository checkout."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from benchmark import outcomes
    from benchmark.tasks import pytensor_dims

    return pytensor_dims, outcomes


def _repaired_script_rng_replay() -> str:
    return '''"""Repaired posterior predictive simulation with proper PyTensor RNG updates."""

from __future__ import annotations

import json
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytensor.tensor as pt

SEED = 4201


def main() -> None:
    inputs_dir = Path("inputs")
    output_dir = Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)

    obs_df = pd.read_csv(inputs_dir / "observations.csv")
    eval_df = pd.read_csv(inputs_dir / "eval_queries.csv")

    groups = sorted(obs_df["group_id"].unique().tolist())
    g_to_idx = {g: i for i, g in enumerate(groups)}
    obs_g = obs_df["group_id"].map(g_to_idx).to_numpy(dtype=np.int64)
    eval_g = eval_df["group_id"].map(g_to_idx).to_numpy(dtype=np.int64)

    x1_obs = obs_df["x1"].to_numpy(dtype=np.float64)
    x2_obs = obs_df["x2"].to_numpy(dtype=np.float64)
    y_obs = obs_df["y"].to_numpy(dtype=np.float64)

    x1_eval = eval_df["x1"].to_numpy(dtype=np.float64)
    x2_eval = eval_df["x2"].to_numpy(dtype=np.float64)

    with pm.Model(coords={"group": groups}):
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
            draws=500,
            tune=500,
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

    # Fix: pass explicit RNG state update `(rng_state, next_rng)` to pytensor.function
    rng_state = pytensor.shared(np.random.default_rng(SEED + 7))
    mu_sym = pt.dvector("mu_sym")
    sig_sym = pt.dscalar("sig_sym")
    y_sym = pt.random.normal(loc=mu_sym, scale=sig_sym, rng=rng_state)
    next_rng = y_sym.owner.outputs[0]
    sim_fn = pytensor.function([mu_sym, sig_sym], y_sym, updates=[(rng_state, next_rng)])

    y_pred = np.empty((n_chains, n_draws, n_eval), dtype=np.float64)
    for c in range(n_chains):
        for d in range(n_draws):
            y_pred[c, d] = sim_fn(mu_pred[c, d], float(sig_s[c, d]))

    # Verification: check consecutive draw residual correlation is near zero
    resid = y_pred - mu_pred
    r0, r1 = resid[0, 0], resid[0, 1]
    lag1_check = float(np.corrcoef(r0, r1)[0, 1])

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
    report = {
        "random_seed": SEED,
        "diagnostics": {
            "divergences_total": int(diverging.sum()),
            "max_rhat": rhat,
            "min_ess_bulk": ess_b,
            "min_ess_tail": ess_t,
        },
        "verification_summary": {
            "sample_lag1_residual_corr": lag1_check,
            "rng_state_updates_propagated": True,
        },
        "bug_summary": (
            "Starter compiled pt.random.normal with a shared rng_state without passing "
            "updates=[(rng_state, next_rng)] to pytensor.function, causing identical "
            "standardized noise to replay across every predictive draw. Added explicit "
            "RNG state updates so each draw samples fresh observation noise."
        ),
    }
    (output_dir / "debug_report.json").write_text(
        json.dumps(report, indent=2) + "\\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
'''


def _repaired_script_custom_op() -> str:
    return '''"""Repaired Hill response model with finite-difference-verified Op gradient."""

from __future__ import annotations

import json
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytensor.tensor as pt
from pytensor.gradient import verify_grad
from pytensor.graph.op import Op

SEED = 4202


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
        df_dk = -vmax * (n / k) * s * (1.0 - s)
        df_dn = vmax * s * (1.0 - s) * pt.log(x / k)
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

    # Verify Op.grad against finite differences with pytensor.gradient.verify_grad
    verify_grad(
        lambda vm, k_v, n_v: hill_op(
            pt.as_tensor_variable(np.array([0.8, 3.0, 9.5], dtype=np.float64)),
            vm,
            k_v,
            n_v,
        ),
        [np.float64(16.0), np.float64(3.2), np.float64(2.1)],
        rng=np.random.default_rng(SEED),
    )

    with pm.Model():
        intercept = pm.Normal("intercept", mu=2.0, sigma=3.0)
        vmax = pm.HalfNormal("vmax", sigma=25.0)
        k = pm.LogNormal("k", mu=1.2, sigma=0.6)
        n = pm.LogNormal("n", mu=0.7, sigma=0.5)
        beta_z = pm.Normal("beta_z", mu=0.0, sigma=2.0)
        sigma = pm.HalfNormal("sigma", sigma=2.0)

        mu = intercept + hill_op(pt.as_tensor_variable(dose_obs), vmax, k, n) + beta_z * z_obs
        pm.Normal("y", mu=mu, sigma=sigma, observed=y_obs)

        idata = pm.sample(
            draws=500,
            tune=500,
            chains=4,
            target_accept=0.95,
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

    max_rel = float(
        np.max(
            np.abs(grad_analytic - grad_numeric)
            / np.maximum(np.abs(grad_numeric), 1e-6)
        )
    )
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
    report = {
        "random_seed": SEED,
        "diagnostics": {
            "divergences_total": int(diverging.sum()),
            "max_rhat": rhat,
            "min_ess_bulk": ess_b,
            "min_ess_tail": ess_t,
        },
        "verification_summary": {
            "verify_grad_passed": True,
            "max_probe_rel_err": max_rel,
        },
        "bug_summary": (
            "HillResponseOp.grad had inverted signs on both df/dk (+ instead of -) and "
            "df/dn (log(k/x) instead of log(x/k)). Fixed both derivatives and verified "
            "agreement with central finite differences and pytensor.gradient.verify_grad."
        ),
    }
    (output_dir / "debug_report.json").write_text(
        json.dumps(report, indent=2) + "\\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
'''


def _repaired_script_dims_misalignment() -> str:
    return '''"""Repaired hierarchical panel model with explicit named-dimension alignment."""

from __future__ import annotations

import json
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pymc.dims as pmd

SEED = 4203


def _aligned_cube(obs_df: pd.DataFrame, column: str, regions, products, quarters) -> np.ndarray:
    """Pivot and explicitly align dims to (region, product, quarter)."""
    da = (
        obs_df.set_index(["region", "product", "quarter"])[column]
        .to_xarray()
        .sel(region=regions, product=products, quarter=quarters)
        .transpose("region", "product", "quarter")
    )
    return da.to_numpy().astype(np.float64)


def main() -> None:
    inputs_dir = Path("inputs")
    output_dir = Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)

    obs_df = pd.read_csv(inputs_dir / "observations.csv")
    eval_df = pd.read_csv(inputs_dir / "eval_queries.csv")

    regions = sorted(obs_df["region"].unique().tolist())
    products = sorted(obs_df["product"].unique().tolist())
    quarters = sorted(obs_df["quarter"].unique().tolist())

    y_cube = _aligned_cube(obs_df, "y", regions, products, quarters)
    price_cube = _aligned_cube(obs_df, "price_index", regions, products, quarters)
    promo_cube = _aligned_cube(obs_df, "promo_intensity", regions, products, quarters)
    q_centered = (np.asarray(quarters, dtype=np.float64) - 4.5) / 3.0

    coords = {
        "region": regions,
        "product": products,
        "quarter": quarters,
    }
    with pm.Model(coords=coords):
        intercept = pmd.Normal("intercept", mu=10.0, sigma=5.0)
        sigma_r = pmd.HalfNormal("sigma_r", sigma=3.0)
        sigma_p = pmd.HalfNormal("sigma_p", sigma=3.0)
        sigma_rp = pmd.HalfNormal("sigma_rp", sigma=2.5)

        region_eff = pmd.ZeroSumNormal("region_eff", sigma=sigma_r, core_dims="region")
        product_eff = pmd.ZeroSumNormal("product_eff", sigma=sigma_p, core_dims="product")
        cell_eff = pmd.ZeroSumNormal("cell_eff", sigma=sigma_rp, core_dims=("region", "product"))

        beta_price = pmd.Normal("beta_price", mu=0.0, sigma=2.0)
        beta_promo = pmd.Normal("beta_promo", mu=0.0, sigma=2.0)
        beta_q = pmd.Normal("beta_q", mu=0.0, sigma=2.0)
        sigma = pmd.HalfNormal("sigma", sigma=3.0)

        cell_mean = pmd.Deterministic(
            "cell_mean",
            intercept + region_eff + product_eff + cell_eff,
        )
        price_x = pmd.as_xtensor(price_cube, dims=("region", "product", "quarter"))
        promo_x = pmd.as_xtensor(promo_cube, dims=("region", "product", "quarter"))
        q_x = pmd.as_xtensor(q_centered, dims=("quarter",))
        y_x = pmd.as_xtensor(y_cube, dims=("region", "product", "quarter"))

        mu = cell_mean + beta_price * price_x + beta_promo * promo_x + beta_q * q_x
        pmd.Normal(
            "y",
            mu=mu,
            sigma=sigma,
            observed=y_x,
        )

        idata = pm.sample(
            draws=500,
            tune=800,
            chains=4,
            target_accept=0.97,
            nuts_sampler="nutpie",
            random_seed=SEED,
            progressbar=False,
        )

    post = idata["posterior"]
    cell_da = post["cell_mean"].transpose("chain", "draw", "region", "product")
    cell_s = cell_da.to_numpy()
    bp_s = post["beta_price"].to_numpy()
    bpr_s = post["beta_promo"].to_numpy()
    bq_s = post["beta_q"].to_numpy()
    sig_s = post["sigma"].to_numpy()

    r_to_idx = {r: i for i, r in enumerate(regions)}
    p_to_idx = {p: i for i, p in enumerate(products)}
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

    # Verification: cell posterior means match empirical training cell means
    obs_cell_means = (
        obs_df.groupby(["region", "product"])["y"]
        .mean()
        .to_xarray()
        .sel(region=regions, product=products)
        .to_numpy()
    )
    fit_cell_corr = float(
        np.corrcoef(cell_s.mean(axis=(0, 1)).ravel(), obs_cell_means.ravel())[0, 1]
    )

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
    report = {
        "random_seed": SEED,
        "diagnostics": {
            "divergences_total": int(diverging.sum()),
            "max_rhat": rhat,
            "min_ess_bulk": ess_b,
            "min_ess_tail": ess_t,
        },
        "verification_summary": {
            "train_cell_mean_corr": fit_cell_corr,
            "explicit_dim_order": ["region", "product", "quarter"],
        },
        "bug_summary": (
            "Starter pivoted y as (product, region, quarter) and dropped dimension names "
            "via .values before passing to a (region, product, quarter) model on a square "
            "4x4 grid, silently transposing region and product axes. Aligned all cubes "
            "explicitly to (region, product, quarter) and used pymc.dims named broadcasting."
        ),
    }
    (output_dir / "debug_report.json").write_text(
        json.dumps(report, indent=2) + "\\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
'''


def _run_script_and_eval(task_mod, outcomes_mod, case, seed: int, script_text: str):
    with tempfile.TemporaryDirectory(prefix=f"qual-pt-{case.regime}-") as tmp:
        root = Path(tmp)
        (root / "inputs").mkdir()
        (root / "output").mkdir()
        for rel, data in case.inputs.items():
            (root / "inputs" / rel).write_bytes(data)
        script_path = root / "output" / "repaired_model.py"
        script_path.write_text(script_text, encoding="utf-8")

        t0 = time.monotonic()
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=240,
        )
        elapsed = time.monotonic() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"Script failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )

        payloads, meta, dir_err = outcomes_mod.collect_artifacts(
            root / "output", case.artifact_specs
        )
        assert dir_err is None, f"dir_err={dir_err}"
        statuses = {k: v["status"] for k, v in meta.items()}
        res = task_mod.evaluate(payloads, statuses, case.hidden, seed)
        # Ensure assessor result is strictly finite JSON
        json.dumps(res, allow_nan=False)
        return res, elapsed


def main() -> None:
    task_mod, outcomes_mod = _load_task_module()

    repaired_scripts = {
        "rng_update_replay": _repaired_script_rng_replay(),
        "custom_op_wrong_grad": _repaired_script_custom_op(),
        "dims_axis_misalignment": _repaired_script_dims_misalignment(),
    }

    # Lower 4 bits select each of the 3 regimes deterministically
    regime_seeds = [0x1000 | 0, 0x1000 | 1, 0x1000 | 2]
    all_ok = True

    for seed in regime_seeds:
        case = task_mod.build_case(seed)
        # 1. Verify hidden JSON serialization and zero regime-name leakage
        json.dumps(case.hidden, allow_nan=False)
        public_blob = (
            case.prompt
            + "\n"
            + "\n".join(
                v.decode("utf-8", errors="ignore") for v in case.inputs.values()
            )
        )
        for reg_name in task_mod.REGIMES:
            assert reg_name not in public_blob, f"Leaked regime name {reg_name}!"

        print(f"\n=== Regime: {case.regime} (seed={seed}) ===")

        # 2. Run buggy starter script and verify exit 0 + evaluator FAIL
        buggy_text = case.inputs["buggy_model.py"].decode("utf-8")
        buggy_res, buggy_s = _run_script_and_eval(
            task_mod, outcomes_mod, case, seed, buggy_text
        )
        failed_sci = [
            k
            for k, v in buggy_res["components"]["scientific_recovery"]["checks"].items()
            if not v
        ]
        failed_comp = [
            k
            for k, v in buggy_res["components"]["computation"]["checks"].items()
            if not v
        ]
        print(
            f"  [BUGGY STARTER] ({buggy_s:.1f}s) pass={buggy_res['pass']} "
            f"reason={buggy_res['reason']} "
            f"failed_comp={failed_comp} failed_sci={failed_sci}"
        )
        print(f"    metrics={json.dumps(buggy_res['metrics'], sort_keys=True)}")
        if buggy_res["pass"] is not False:
            all_ok = False
            print("  ERROR: Buggy starter unexpectedly PASSED!")

        # 3. Run repaired reference solution and verify PASS
        rep_res, rep_s = _run_script_and_eval(
            task_mod, outcomes_mod, case, seed, repaired_scripts[case.regime]
        )
        comp_stats = rep_res["components"]["computation"]["stats"]
        print(
            f"  [REPAIRED REF ] ({rep_s:.1f}s) pass={rep_res['pass']} "
            f"reason={rep_res['reason']}"
        )
        print(f"    comp_stats={json.dumps(comp_stats, sort_keys=True)}")
        print(f"    metrics={json.dumps(rep_res['metrics'], sort_keys=True)}")
        if rep_res["pass"] is not True:
            all_ok = False
            print(
                f"  ERROR: Repaired reference FAILED: {json.dumps(rep_res['components'], indent=2)}"
            )

    if not all_ok:
        sys.exit(1)
    print(
        "\nALL PYTENSOR_DIMS QUALIFICATION CHECKS PASSED (3/3 repaired PASS, 3/3 buggy FAIL)!"
    )


if __name__ == "__main__":
    main()
