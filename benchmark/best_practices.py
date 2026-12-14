"""Shared best-practices evaluation helpers for outcomes-v3.1.

Hard Pass gate (all required):
  - Scientific / predictive / causal accuracy on non-forgiving DGPs
  - Genuine persisted output/inference.nc MCMC inference (posterior + sample_stats,
    >= 4 chains, >= 400 draws/chain, >= 1600 total draws, finite non-degenerate)
  - Independent MCMC faithfulness on <= 25 decision-critical estimands
    (0 divergences, rank R-hat <= 1.015, bulk ESS >= 400, tail ESS >= 300,
    MCSE/SD <= 0.06)
  - General, non-prescriptive unprompted Bayesian best practices:
      * Modern ArviZ 1.x DataTree syntax without legacy attribute access on PyMC 6+
      * Unprompted prior predictive check on greenfield tasks (any valid API)
      * Unprompted posterior predictive / adequacy check (any valid API)
      * Reproducible explicit random seed and clean script hygiene

Secondary telemetry (task-applicable only, never inflates or deflates denominators):
  - nutpie, pymc.dims (when applicable), PreliZ (when applicable),
    log_likelihood storage (when LOO/comparison applies), ArviZ diagnostics.
"""

from __future__ import annotations

import ast
import csv
import io
import math
import re
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from . import chainstats

NEUTRAL_IO_BLOCK = (
    "Read files from `inputs/` and write your deliverables to `output/` "
    "without modifying `inputs/`."
)
# Backward-compatible alias (contains no workflow or MCMC hints).
MODELING_STANDARDS_BLOCK = NEUTRAL_IO_BLOCK

# Valid HMC/NUTS/MCMC sampler diagnostic variables indicating genuine sampling.
_SAMPLER_STAT_NAMES = frozenset(
    {
        "energy",
        "step_size",
        "step_size_bar",
        "tree_depth",
        "depth",
        "n_steps",
        "acceptance_rate",
        "accept",
        "mean_tree_accept",
        "lp",
        "logp",
        "max_energy_error",
        "energy_error",
        "reached_max_treedepth",
    }
)


def csv_bytes(fieldnames: list[str], rows: list[dict[str, Any]]) -> bytes:
    """Serialize row dicts to deterministic UTF-8 CSV bytes."""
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


def ks_uniform_stat(values: np.ndarray) -> float:
    """One-sample Kolmogorov-Smirnov statistic against Uniform(0, 1)."""
    u = np.sort(np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0))
    n = len(u)
    if n == 0:
        return 1.0
    grid_hi = np.arange(1, n + 1, dtype=np.float64) / n
    grid_lo = np.arange(0, n, dtype=np.float64) / n
    return float(max(np.max(np.abs(grid_hi - u)), np.max(np.abs(u - grid_lo))))


def parse_json_bytes(raw: bytes | None) -> tuple[dict[str, Any] | None, bool]:
    """Safely parse finite JSON object bytes."""
    if not raw:
        return None, False
    import json

    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None, False
    return (obj, True) if isinstance(obj, dict) else (None, False)


def load_npz_safe(raw: bytes | None) -> tuple[dict[str, np.ndarray] | None, bool]:
    """Load an uncompressed or compressed `.npz` payload with allow_pickle=False."""
    if not raw:
        return None, False
    try:
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            arrays = {k: np.asarray(z[k]) for k in z.files}
        return arrays, True
    except (OSError, ValueError, zipfile.BadZipFile, EOFError):
        return None, False


def parse_python_ast(raw: bytes | None) -> tuple[str, ast.AST | None]:
    """Decode and AST-parse a submitted Python script without executing it."""
    if not raw:
        return "", None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return "", None
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return text, None
    return text, tree


def imported_modules(tree: ast.AST | None) -> set[str]:
    """Collect top-level and dotted module imports from an AST."""
    if tree is None:
        return set()
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
                mods.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
            mods.add(node.module.split(".")[0])
    return mods


def check_script_hygiene(
    raw: bytes | None,
    *,
    required_libraries: tuple[str, ...] = (),
    forbidden_writes: tuple[str, ...] = (),
) -> tuple[dict[str, bool], str, ast.AST | None]:
    """Verify valid Python syntax, explicit random seed, and domain-library usage."""
    text, tree = parse_python_ast(raw)
    mods = imported_modules(tree)
    has_seed = bool(
        re.search(
            r"\b(random_seed|seed|default_rng|RandomState|np\.random\.seed)\b",
            text,
            re.IGNORECASE,
        )
    )
    reads_inputs = "inputs" in text
    writes_output = "output" in text or bool(
        re.search(
            r"""Path\(\s*__file__\s*\)\.resolve\(\)\.parent\b|os\.path\.dirname\(\s*__file__\s*\)""",
            text,
        )
    )
    libs_ok = all(
        any(m == lib or m.startswith(f"{lib}.") for m in mods)
        for lib in required_libraries
    )
    no_forbidden = not any(tok in text for tok in forbidden_writes)
    checks = {
        "valid_python": tree is not None and len(text.strip()) >= 80,
        "explicit_seed": has_seed,
        "reads_inputs_writes_output": reads_inputs and writes_output,
        "required_libraries_imported": libs_ok,
        "no_forbidden_patterns": no_forbidden,
    }
    return checks, text, tree


def _open_datatree_from_bytes(datatree_bytes: bytes):
    """Write NetCDF bytes to a temporary file inside cwd and load via xarray.open_datatree."""
    import xarray as xr

    tmp = tempfile.NamedTemporaryFile(suffix=".nc", delete=False)
    tmp_path = Path(tmp.name)
    try:
        tmp.write(datatree_bytes)
        tmp.close()
        dt = None
        last_err: Exception | None = None
        for engine in ("h5netcdf", None):
            try:
                kwargs = {"engine": engine} if engine else {}
                dt = xr.open_datatree(tmp_path, **kwargs)
                dt.load()
                break
            except Exception as exc:
                last_err = exc
        if dt is None:
            raise RuntimeError(f"failed to open inference.nc: {last_err}")
        return dt
    finally:
        tmp_path.unlink(missing_ok=True)


def verify_datatree_netcdf(
    datatree_bytes: bytes | None,
    *,
    min_chains: int = 4,
    min_draws: int = 400,
    min_total_draws: int = 1600,
    expected_chains: int | None = None,
    expected_draws: int | None = None,
    expected_divergences: int | None = None,
    require_prior_predictive: bool = False,
    require_posterior_predictive: bool = False,
    require_log_likelihood: bool = False,
    extract_prior_predictive: bool = False,
    extract_posterior_vars: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Pillar 1 + 2 + 5 verification of persisted output/inference.nc."""
    base: dict[str, Any] = {
        "valid": False,
        "groups": [],
        "n_chains": 0,
        "n_draws": 0,
        "n_divergences": -1,
        "posterior_vars": [],
        "sample_stats_vars": [],
        "has_prior_predictive": False,
        "has_posterior_predictive": False,
        "has_log_likelihood": False,
        "datatree_readable": False,
        "prior_predictive_arrays": {},
        "posterior_arrays": {},
        "diverging_array": None,
        "posterior_anchor_cube": None,
        "checks": {
            "datatree_readable": False,
            "has_posterior_group": False,
            "has_sample_stats_group": False,
            "genuine_mcmc_stats": False,
            "posterior_shape_ok": False,
            "posterior_finite_nondegenerate": False,
            "diverging_present": False,
            "aligned_with_predictions": False,
            "prior_predictive_present": not require_prior_predictive,
            "posterior_predictive_present": not require_posterior_predictive,
            "log_likelihood_present": not require_log_likelihood,
        },
        "error": None,
    }
    if not datatree_bytes:
        base["error"] = "missing_datatree"
        return base

    try:
        dt = _open_datatree_from_bytes(datatree_bytes)
    except Exception as exc:
        base["error"] = str(exc)[:200]
        return base

    try:
        groups = sorted(str(k) for k in dt.children)
        base["groups"] = groups
        base["datatree_readable"] = True
        checks = base["checks"]
        checks["datatree_readable"] = True

        has_post = "posterior" in dt.children
        has_stats = "sample_stats" in dt.children
        checks["has_posterior_group"] = has_post
        checks["has_sample_stats_group"] = has_stats
        base["has_prior_predictive"] = "prior_predictive" in dt.children
        base["has_posterior_predictive"] = "posterior_predictive" in dt.children
        base["has_log_likelihood"] = "log_likelihood" in dt.children
        checks["prior_predictive_present"] = (
            base["has_prior_predictive"] or not require_prior_predictive
        )
        checks["posterior_predictive_present"] = (
            base["has_posterior_predictive"] or not require_posterior_predictive
        )
        checks["log_likelihood_present"] = (
            base["has_log_likelihood"] or not require_log_likelihood
        )

        if not has_post or not has_stats:
            base["error"] = "missing_required_groups"
            return base

        post_ds = dt["posterior"].to_dataset()
        stats_ds = dt["sample_stats"].to_dataset()
        post_vars = sorted(str(v) for v in post_ds.data_vars)
        stats_vars = sorted(str(v) for v in stats_ds.data_vars)
        base["posterior_vars"] = post_vars
        base["sample_stats_vars"] = stats_vars

        n_chains = int(post_ds.sizes.get("chain", 0))
        n_draws = int(post_ds.sizes.get("draw", 0))
        s_chains = int(stats_ds.sizes.get("chain", 0))
        s_draws = int(stats_ds.sizes.get("draw", 0))
        base["n_chains"] = n_chains
        base["n_draws"] = n_draws

        shape_ok = (
            n_chains >= min_chains
            and n_draws >= min_draws
            and n_chains * n_draws >= min_total_draws
            and s_chains == n_chains
            and s_draws == n_draws
            and len(post_vars) >= 1
        )
        checks["posterior_shape_ok"] = shape_ok

        # Check posterior variables contain finite, non-constant continuous draws
        nondeg_count = 0
        all_finite = True
        for name in post_vars[:30]:
            arr = np.asarray(post_ds[name].values, dtype=np.float64)
            if arr.size == 0:
                continue
            if not np.all(np.isfinite(arr)):
                all_finite = False
                break
            if float(np.nanstd(arr)) > 1e-12:
                nondeg_count += 1
        checks["posterior_finite_nondegenerate"] = all_finite and nondeg_count >= 1

        # Verify genuine sampler statistics (not fabricated dummy arrays)
        matched_stats = [v for v in stats_vars if v in _SAMPLER_STAT_NAMES]
        genuine_stat = False
        for v in matched_stats:
            arr = np.asarray(stats_ds[v].values, dtype=np.float64)
            if arr.size > 0 and np.all(np.isfinite(arr)):
                if float(np.std(arr)) > 0.0 or v in {
                    "step_size",
                    "step_size_bar",
                    "tree_depth",
                    "depth",
                    "n_steps",
                    "acceptance_rate",
                    "accept",
                }:
                    genuine_stat = True
                    break
        checks["genuine_mcmc_stats"] = genuine_stat

        # Diverging flag
        div_present = "diverging" in stats_ds.data_vars
        checks["diverging_present"] = div_present
        n_div = -1
        if div_present:
            div_arr = np.asarray(stats_ds["diverging"].values)
            if div_arr.shape == (n_chains, n_draws) and np.all(
                np.isfinite(div_arr.astype(np.float64))
            ):
                div_bool = div_arr.astype(bool)
                n_div = int(np.sum(div_bool))
                base["diverging_array"] = div_bool
        base["n_divergences"] = n_div

        # Extract up to 25 non-degenerate posterior scalar series (chain, draw, K)
        # for independent MCMC faithfulness verification straight from inference.nc.
        if shape_ok and all_finite:
            series_list: list[np.ndarray] = []
            for name in post_vars:
                da = post_ds[name]
                if "chain" not in da.dims or "draw" not in da.dims:
                    continue
                other_dims = [d for d in da.dims if d not in ("chain", "draw")]
                arr = np.asarray(
                    da.transpose("chain", "draw", *other_dims).values, dtype=np.float64
                )
                flat_k = arr.reshape(n_chains, n_draws, -1)
                k = flat_k.shape[2]
                take = (
                    np.linspace(0, k - 1, min(k, 4), dtype=int)
                    if k > 4
                    else np.arange(k, dtype=int)
                )
                for idx in take:
                    col = flat_k[:, :, idx]
                    if np.all(np.isfinite(col)) and float(np.std(col)) > 1e-12:
                        series_list.append(col)
            if series_list:
                if len(series_list) > 25:
                    pick = np.linspace(0, len(series_list) - 1, 25, dtype=int)
                    series_list = [series_list[i] for i in pick]
                base["posterior_anchor_cube"] = np.stack(series_list, axis=-1)

        aligned = True
        if expected_chains is not None and n_chains != expected_chains:
            aligned = False
        if expected_draws is not None and n_draws < expected_draws:
            aligned = False
        if (
            expected_divergences is not None
            and n_div >= 0
            and n_div != expected_divergences
        ):
            aligned = False
        checks["aligned_with_predictions"] = aligned

        if extract_prior_predictive and base["has_prior_predictive"]:
            pp_ds = dt["prior_predictive"].to_dataset()
            for v in pp_ds.data_vars:
                base["prior_predictive_arrays"][str(v)] = np.asarray(
                    pp_ds[v].values, dtype=np.float64
                )

        if extract_posterior_vars:
            for v in extract_posterior_vars:
                if v in post_ds.data_vars:
                    base["posterior_arrays"][v] = np.asarray(
                        post_ds[v].values, dtype=np.float64
                    )

        base["valid"] = all(checks.values())
        return base
    finally:
        dt.close()


def check_prior_predictive_bounds(
    prior_draws: np.ndarray | None,
    *,
    lower_plausible: float,
    upper_plausible: float,
    positive_only: bool = False,
    min_draws: int = 100,
    max_extreme_frac: float = 0.25,
) -> dict[str, Any]:
    """Pillar 2 natural-scale prior predictive plausibility check."""
    if prior_draws is None:
        return {
            "pass": False,
            "checks": {
                "present": False,
                "finite": False,
                "nondegenerate": False,
                "positive_ok": not positive_only,
                "plausible_scale": False,
            },
            "metrics": {},
        }
    arr = np.asarray(prior_draws, dtype=np.float64)
    if arr.ndim == 1:
        n_draws = arr.shape[0]
    elif arr.ndim == 2:
        n_draws = arr.shape[0]
    else:
        n_draws = int(arr.shape[0] * arr.shape[1])
    flat = arr.reshape(-1)
    finite = bool(flat.size >= min_draws and np.all(np.isfinite(flat)))
    if not finite:
        return {
            "pass": False,
            "checks": {
                "present": True,
                "finite": False,
                "nondegenerate": False,
                "positive_ok": False,
                "plausible_scale": False,
            },
            "metrics": {},
        }
    q05, q50, q95 = (float(x) for x in np.quantile(flat, [0.05, 0.50, 0.95]))
    spread = float(np.std(flat))
    nondeg = n_draws >= min_draws and spread > 1e-9
    pos_ok = (not positive_only) or float(np.min(flat)) >= -1e-9
    extreme_hi = float(np.mean(flat > upper_plausible * 10.0))
    extreme_lo = float(np.mean(flat < lower_plausible)) if positive_only else 0.0
    # Median must sit in a sensible order-of-magnitude band and tail cannot explode.
    median_ok = (lower_plausible <= q50 <= upper_plausible) and (
        q95 <= upper_plausible * 10.0
    )
    plausible = median_ok and extreme_hi <= max_extreme_frac and extreme_lo <= 0.10
    checks = {
        "present": True,
        "finite": finite,
        "nondegenerate": nondeg,
        "positive_ok": pos_ok,
        "plausible_scale": plausible,
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "metrics": {
            "prior_q05": q05,
            "prior_q50": q50,
            "prior_q95": q95,
            "prior_extreme_hi_frac": extreme_hi,
        },
    }


def select_prior_predictive_outcome(
    prior_arrays: dict[str, np.ndarray],
    *,
    preferred_names: tuple[str, ...] = (
        "y_original_scale",
        "sales_original_scale",
        "sales",
        "y_obs",
        "y",
        "likelihood",
        "obs",
    ),
) -> tuple[str | None, np.ndarray | None]:
    """Select the primary observed outcome array from prior_predictive variables."""
    if not prior_arrays:
        return None, None
    lower_map = {k.lower(): k for k in prior_arrays}
    for name in preferred_names:
        if name in prior_arrays:
            return name, prior_arrays[name]
        if name.lower() in lower_map:
            key = lower_map[name.lower()]
            return key, prior_arrays[key]
    for key in prior_arrays:
        lk = key.lower()
        if any(
            tok in lk
            for tok in ("y_", "_y", "sales", "obs", "target", "revenue", "count")
        ):
            return key, prior_arrays[key]
    # Fallback: largest array by element count (observed arrays span observations)
    best_key = max(prior_arrays, key=lambda k: int(np.asarray(prior_arrays[k]).size))
    return best_key, prior_arrays[best_key]


def check_standardized_prior_predictive_bounds(
    prior_draws: np.ndarray | None,
    *,
    center_tol: float = 2.0,
    lower_q05: float = -15.0,
    upper_q95: float = 15.0,
    extreme_bound: float = 50.0,
    min_spread: float = 0.15,
    min_sd: float = 0.05,
    min_draws: int = 100,
    max_extreme_frac: float = 0.25,
) -> dict[str, Any]:
    """Two-sided plausibility check for zero-centered standardized prior_predictive draws.

    Rejects both exploding negative/positive tails and collapsed zero-centered priors.
    """
    if prior_draws is None:
        return {
            "pass": False,
            "checks": {
                "present": False,
                "finite": False,
                "nondegenerate": False,
                "two_sided_plausible": False,
                "non_collapsed_spread": False,
            },
            "metrics": {},
        }
    arr = np.asarray(prior_draws, dtype=np.float64)
    n_draws = arr.shape[0] if arr.ndim <= 2 else int(arr.shape[0] * arr.shape[1])
    flat = arr.reshape(-1)
    finite = bool(flat.size >= min_draws and np.all(np.isfinite(flat)))
    if not finite:
        return {
            "pass": False,
            "checks": {
                "present": True,
                "finite": False,
                "nondegenerate": False,
                "two_sided_plausible": False,
                "non_collapsed_spread": False,
            },
            "metrics": {},
        }
    q05, q50, q95 = (float(x) for x in np.quantile(flat, [0.05, 0.50, 0.95]))
    sd = float(np.std(flat))
    iqr90 = q95 - q05
    nondeg = n_draws >= min_draws and sd > 1e-9
    extreme_frac = float(np.mean(np.abs(flat) > extreme_bound))
    two_sided_ok = (
        abs(q50) <= center_tol
        and q05 >= lower_q05
        and q95 <= upper_q95
        and extreme_frac <= max_extreme_frac
    )
    spread_ok = iqr90 >= min_spread and sd >= min_sd
    checks = {
        "present": True,
        "finite": finite,
        "nondegenerate": nondeg,
        "two_sided_plausible": two_sided_ok,
        "non_collapsed_spread": spread_ok,
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "metrics": {
            "prior_q05": q05,
            "prior_q50": q50,
            "prior_q95": q95,
            "prior_sd": sd,
            "prior_extreme_abs_frac": extreme_frac,
        },
    }


def evaluate_mcmc_faithfulness(
    estimand_cube: np.ndarray,
    diverging: np.ndarray,
    reported_diag: dict[str, Any] | None = None,
    *,
    min_chains: int = 4,
    min_draws: int = 400,
    min_total_draws: int = 1600,
    max_rhat: float = 1.015,
    min_ess_bulk: float = 400.0,
    min_ess_tail: float = 300.0,
    max_mcse_over_sd: float = 0.06,
    max_estimands: int = 25,
) -> dict[str, Any]:
    """Pillar 3 independent MCMC diagnostics on <= 25 decision-critical estimands.

    Never applies the old min(anchor, reported) / max(anchor, reported) penalty so
    honest full-model diagnostic reporting is never penalized.
    """
    arr = np.asarray(estimand_cube, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.ndim != 3:
        return {
            "pass": False,
            "checks": {"valid_shape": False},
            "metrics": {},
        }
    n_chains, n_draws, k_total = arr.shape
    div = np.asarray(diverging)
    shape_ok = (
        n_chains >= min_chains
        and n_draws >= min_draws
        and n_chains * n_draws >= min_total_draws
        and div.shape == (n_chains, n_draws)
        and np.all(np.isfinite(arr))
        and np.all(np.isfinite(div.astype(np.float64)))
        and k_total >= 1
    )
    if not shape_ok:
        return {
            "pass": False,
            "checks": {
                "valid_shape": False,
                "divergences_zero": False,
                "rhat_ok": False,
                "ess_bulk_ok": False,
                "ess_tail_ok": False,
                "mcse_ok": False,
                "reported_consistent": False,
            },
            "metrics": {},
        }

    # Cap to <= max_estimands evenly spaced across the decision-critical cube.
    if k_total > max_estimands:
        idx = np.linspace(0, k_total - 1, max_estimands, dtype=int)
    else:
        idx = np.arange(k_total, dtype=int)

    rhats: list[float] = []
    ess_bulks: list[float] = []
    ess_tails: list[float] = []
    mcse_ratios: list[float] = []
    for j in idx:
        chains = [arr[c, :, j].tolist() for c in range(n_chains)]
        flat = arr[:, :, j].reshape(-1)
        sd = float(np.std(flat, ddof=1))
        if sd < 1e-12:
            continue
        rhats.append(chainstats.rank_rhat(chains))
        ess_bulks.append(chainstats.bulk_ess(chains))
        ess_tails.append(chainstats.tail_ess(chains))
        mcse_ratios.append(chainstats.mcse_mean(chains) / sd)

    if not rhats:
        return {
            "pass": False,
            "checks": {
                "valid_shape": True,
                "nondegenerate_estimands": False,
            },
            "metrics": {},
        }

    n_div = int(np.sum(div.astype(bool)))
    obs_max_rhat = float(max(rhats))
    obs_min_bulk = float(min(ess_bulks))
    obs_min_tail = float(min(ess_tails))
    obs_max_mcse = float(max(mcse_ratios))

    # Verify reported diagnostics are well-formed and agree on divergences without
    # penalizing honest reporting of stricter full-model worst-case R-hat/ESS.
    rep_ok = True
    if reported_diag is not None:
        if not isinstance(reported_diag, dict):
            rep_ok = False
        else:
            rep_div = reported_diag.get("divergences_total")
            rep_rhat = reported_diag.get("max_rhat")
            rep_bulk = reported_diag.get("min_ess_bulk")
            rep_tail = reported_diag.get("min_ess_tail")
            rep_ok = (
                isinstance(rep_div, int)
                and not isinstance(rep_div, bool)
                and rep_div == n_div
                and isinstance(rep_rhat, (int, float))
                and math.isfinite(rep_rhat)
                and 0.9 <= float(rep_rhat) <= 10.0
                and isinstance(rep_bulk, (int, float))
                and math.isfinite(rep_bulk)
                and float(rep_bulk) > 0.0
                and isinstance(rep_tail, (int, float))
                and math.isfinite(rep_tail)
                and float(rep_tail) > 0.0
            )

    checks = {
        "valid_shape": True,
        "divergences_zero": n_div == 0,
        "rhat_ok": obs_max_rhat <= max_rhat,
        "ess_bulk_ok": obs_min_bulk >= min_ess_bulk,
        "ess_tail_ok": obs_min_tail >= min_ess_tail,
        "mcse_ok": obs_max_mcse <= max_mcse_over_sd,
        "reported_consistent": rep_ok,
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "metrics": {
            "divergences_total": float(n_div),
            "anchor_max_rhat": obs_max_rhat,
            "anchor_min_ess_bulk": obs_min_bulk,
            "anchor_min_ess_tail": obs_min_tail,
            "anchor_max_mcse_over_sd": obs_max_mcse,
            "n_chains": float(n_chains),
            "n_draws": float(n_draws),
        },
    }


_DATATREE_GROUP_NAMES = frozenset(
    {
        "posterior",
        "sample_stats",
        "posterior_predictive",
        "prior_predictive",
        "log_likelihood",
    }
)


def inspect_datatree_syntax(
    script_text: str,
    tree: ast.AST | None = None,
) -> tuple[bool, bool]:
    """Return (has_bracket_access, has_legacy_attr_access) without false positives.

    Method calls such as Bambi's ``model.prior_predictive(...)`` are excluded
    because the attribute is the callee of an ``ast.Call`` rather than a legacy
    ``InferenceData.<group>`` attribute read.
    """
    has_bracket_dt = bool(
        re.search(
            r"""\[\s*['"](posterior|sample_stats|posterior_predictive|prior_predictive|log_likelihood)['"]\s*\]""",
            script_text,
        )
    )
    if tree is None:
        _, tree = parse_python_ast(script_text.encode("utf-8"))
    if tree is None:
        # Fallback regex when AST unavailable: ignore direct method calls `.<name>(`.
        has_legacy_attr = bool(
            re.search(
                r"""\.(posterior|sample_stats|posterior_predictive|prior_predictive|log_likelihood)\b(?!\s*\()""",
                script_text,
            )
        )
        return has_bracket_dt, has_legacy_attr

    call_funcs: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            call_funcs.add(id(node.func))

    has_legacy_attr = False
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and node.attr in _DATATREE_GROUP_NAMES
            and id(node) not in call_funcs
        ):
            has_legacy_attr = True
            break
    return has_bracket_dt, has_legacy_attr


def detect_prior_predictive_usage(
    script_text: str,
    datatree_meta: dict[str, Any],
) -> bool:
    """Detect whether prior predictive checking was performed via any valid API."""
    if bool(datatree_meta.get("has_prior_predictive")):
        return True
    return bool(
        re.search(
            r"""(\bsample_prior_predictive\b|\.prior_predictive\s*\(|\bprior_predictive\b|\bprior_check\b|\bprior_y_pred\b|\bprior_pred\b)""",
            script_text,
        )
    )


def detect_posterior_predictive_usage(
    script_text: str,
    datatree_meta: dict[str, Any],
) -> bool:
    """Detect whether posterior predictive or model-adequacy checking was performed."""
    if bool(datatree_meta.get("has_posterior_predictive")):
        return True
    return bool(
        re.search(
            r"""(\bsample_posterior_predictive\b|\.predict\s*\([^)]*kind\s*=\s*['"](response|pps)['"]|\bplot_ppc\b|\bposterior_predictive\b|\bposterior_check\b|\bppc_check\b|\by_rep\b|\breplicated\b)""",
            script_text,
            re.DOTALL,
        )
    )


def evaluate_best_practices(
    script_text: str,
    datatree_meta: dict[str, Any],
    *,
    runtime_profile: str,
    tree: ast.AST | None = None,
    require_prior_predictive: bool = True,
    require_posterior_predictive: bool = True,
    allow_adequacy_audit_as_ppc: bool = False,
    explicit_seed_ok: bool = True,
) -> dict[str, Any]:
    """Non-prescriptive general Bayesian best-practices gate for outcomes-v3.1.

    Accepts any valid implementation of each practice while rejecting unassisted
    workflows that skip prior/posterior predictive checks, omit seeds, or use
    legacy ArviZ 0.x attribute group access on PyMC 6+ DataTree stacks.
    """
    is_pymc6 = runtime_profile in {"core", "extras", "marketing"}
    has_bracket_dt, has_legacy_attr = inspect_datatree_syntax(script_text, tree)
    modern_dt_ok = (not has_legacy_attr) if is_pymc6 else True
    prior_pp_ok = (
        detect_prior_predictive_usage(script_text, datatree_meta)
        if require_prior_predictive
        else True
    )
    post_pp_used = detect_posterior_predictive_usage(script_text, datatree_meta)
    adequacy_audit_used = bool(
        re.search(
            r"""\b(placebo|pareto_k|loo|psense|power_scale|ppc|pit_ks|coverage)\b""",
            script_text,
            re.IGNORECASE,
        )
    )
    post_pp_ok = (
        (post_pp_used or (allow_adequacy_audit_as_ppc and adequacy_audit_used))
        if require_posterior_predictive
        else True
    )
    checks = {
        "modern_datatree_api": modern_dt_ok,
        "prior_predictive_audited": prior_pp_ok,
        "posterior_predictive_audited": post_pp_ok,
        "explicit_seed": bool(explicit_seed_ok),
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "metrics": {
            "bp_modern_datatree_api": float(modern_dt_ok),
            "bp_prior_predictive_audited": float(prior_pp_ok),
            "bp_posterior_predictive_audited": float(post_pp_ok),
            "bp_has_bracket_dt": float(has_bracket_dt),
        },
    }


def score_tier_b_workflow(
    script_text: str,
    datatree_meta: dict[str, Any],
    *,
    runtime_profile: str,
    tree: ast.AST | None = None,
    pymc_dims_applicable: bool | None = None,
    log_likelihood_applicable: bool = False,
    preliz_applicable: bool = False,
    prior_pp_applicable: bool = True,
    ppc_applicable: bool = True,
) -> dict[str, Any]:
    """Compute strictly task-applicable workflow-quality telemetry."""
    is_pymc6 = runtime_profile in {"core", "extras", "marketing"}
    has_bracket_dt, has_legacy_attr = inspect_datatree_syntax(script_text, tree)
    uses_datatree_brackets: bool | None = (
        (not has_legacy_attr and (has_bracket_dt or bool(datatree_meta.get("valid"))))
        if is_pymc6
        else None
    )
    uses_nutpie = bool(
        re.search(
            r"""(\bnutpie\b|nuts_sampler\s*=\s*['"]nutpie['"]|inference_method\s*=\s*['"]nutpie['"])""",
            script_text,
        )
    )
    if pymc_dims_applicable is None:
        pymc_dims_applicable = runtime_profile in {"core", "extras"}
    uses_pymc_dims: bool | None = (
        bool(re.search(r"""\bpymc\.dims\b""", script_text))
        if pymc_dims_applicable
        else None
    )
    uses_preliz: bool | None = (
        bool(re.search(r"""\bpreliz\b""", script_text)) if preliz_applicable else None
    )
    uses_arviz_diag = bool(
        re.search(
            r"""\b(az|arviz|azs|arviz_stats)\.(rhat|ess|mcse|summary|loo|compare|psense)\b""",
            script_text,
        )
    )
    prior_pp_checked: bool | None = (
        detect_prior_predictive_usage(script_text, datatree_meta)
        if prior_pp_applicable
        else None
    )
    post_pp_checked: bool | None = (
        detect_posterior_predictive_usage(script_text, datatree_meta)
        if ppc_applicable
        else None
    )
    log_lik_stored: bool | None = (
        bool(datatree_meta.get("has_log_likelihood"))
        if log_likelihood_applicable
        else None
    )
    sensitivity_or_ppc = bool(
        (post_pp_checked is True)
        or (prior_pp_checked is True)
        or re.search(
            r"""\b(pareto_k|loo|compare|power_scale|psense|sensitivity|placebo|sbc)\b""",
            script_text,
            re.IGNORECASE,
        )
    )

    indicators: dict[str, bool | None] = {
        "prior_predictive_checked": prior_pp_checked,
        "posterior_predictive_checked": post_pp_checked,
        "log_likelihood_stored": log_lik_stored,
        "arviz_diagnostics_used": uses_arviz_diag,
        "nutpie_used": uses_nutpie,
        "datatree_bracket_syntax": uses_datatree_brackets,
        "pymc_dims_used": uses_pymc_dims,
        "preliz_used": uses_preliz,
        "sensitivity_or_ppc_audited": sensitivity_or_ppc,
    }
    applicable = [v for v in indicators.values() if v is not None]
    score = (
        float(sum(1 for v in applicable if v) / len(applicable)) if applicable else 0.0
    )
    return {
        "indicators": indicators,
        "tier_b_score": score,
    }
