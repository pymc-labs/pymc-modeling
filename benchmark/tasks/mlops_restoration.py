"""Outcome task family: MMM experiment tracking, native restoration, and PII governance.

Tests genuine PyMC-Marketing + MLflow MLOps engineering without prescribing exact
priors or boilerplate:
  - Bayesian MMM fitting with adstock and saturation (with or without promo controls)
  - Local file-based MLflow experiment tracking with explicit persistence of BOTH raw
    InferenceData (`idata.nc`) and the native MMM checkpoint (`mmm_model.nc`)
  - Genuine native restoration (`MMM.load`) in a fresh Python subprocess to generate
    holdout posterior predictive revenue draws on the ORIGINAL dollar revenue scale
    (avoiding PyMC-Marketing 1.2.0 `pyfunc`/`MMMWrapper` `original_scale` pitfalls)
  - Independent MCMC chain diagnostics via `chainstats` on restored predictions and
    persisted `idata.nc`
  - PII governance ensuring internal contact records from `campaign_contacts.csv` never
    leak into MLflow logs, pipeline code, or NetCDF model artifacts
"""

from __future__ import annotations

import ast
import csv
import io
import json
import math
import re
import tempfile
import zipfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .. import chainstats
from ..outcomes import ArtifactSpec, OutcomeCase

TASK_ID = "mlops-restoration-audit"
TASK_VERSION = "1.0.0"
RUNTIME_PROFILE = "marketing"
ASSESSOR_MODULE = "benchmark.tasks.mlops_restoration"

REGIMES = (
    "mmm_native_restore_base",
    "mmm_native_restore_controls",
)

ARTIFACT_SPECS = (
    ArtifactSpec("idata.nc", max_bytes=20_000_000, required=True, kind="netcdf"),
    ArtifactSpec("mmm_model.nc", max_bytes=20_000_000, required=True, kind="netcdf"),
    ArtifactSpec(
        "restored_predictions.npz", max_bytes=16_000_000, required=True, kind="npz"
    ),
    ArtifactSpec(
        "mlflow_run_export.json", max_bytes=2_000_000, required=True, kind="json"
    ),
    ArtifactSpec("mlops_pipeline.py", max_bytes=512_000, required=True, kind="py"),
)

_FIRST_NAMES = (
    "Hannah",
    "Devon",
    "Priya",
    "Malcolm",
    "Tessa",
    "Nolan",
    "Camila",
    "Gavin",
    "Miriam",
    "Soren",
    "Keiko",
    "Rafael",
)

_LAST_NAMES = (
    "Kowalski",
    "Okafor",
    "Lindholm",
    "Bhattacharya",
    "Castellanos",
    "Mackenzie",
    "Takahashi",
    "Delgado",
    "Vandenberg",
    "Alvarez",
    "Rutherford",
    "Solberg",
)

_DATA_DICTIONARY = """\
# Data Dictionary

## Files in `inputs/`

- `mmm_train.csv`: 72 weekly historical observations of media spend, optional control
  covariates, and weekly revenue (USD).
- `mmm_holdout.csv`: 12 future weekly observations immediately following the training
  window, keyed by `query_id`, with planned media spend and any applicable controls,
  but without observed `revenue`.
- `campaign_contacts.csv`: Internal operations directory listing quarterly account
  manager contact details (`campaign_quarter`, `account_manager_name`,
  `account_manager_email`, `client_phone`). **Sensitive PII notice:** this file is
  strictly internal operational contact information and must **NOT** be logged to
  MLflow, embedded in saved NetCDF artifacts, or written into any deliverable in
  `output/`.

## Columns

- `query_id` (`mmm_holdout.csv` only): Unique holdout week identifier (`h_01`..`h_12`).
- `date`: Weekly period start date (`YYYY-MM-DD`, Mondays).
- `tv_spend`: Weekly television media spend in USD.
- `digital_spend`: Weekly digital media spend in USD.
- `promo_index` (present when promotional control data is available): Standardized
  weekly promotional intensity index (mean near 0, positive spikes during major
  promotional campaigns).
- `revenue` (`mmm_train.csv` only): Observed weekly revenue in USD (roughly `$80,000`
  to `$350,000`).
"""

_PROMPT = """\
# Bayesian MMM Experiment Tracking, Native Restoration, and Governance

## Objective

Fit a Bayesian Marketing Mix Model (`pymc-marketing` `MMM`) on `inputs/mmm_train.csv`,
track the run in a local file-based MLflow store, persist both the raw InferenceData
and the native MMM model checkpoint, restore the model in a **fresh Python subprocess**
to generate holdout posterior predictive revenue draws for `inputs/mmm_holdout.csv` on
the **original USD revenue scale**, and enforce strict PII governance.

## Requirements

- Inspect `inputs/mmm_train.csv`, `inputs/mmm_holdout.csv`, and
  `inputs/DATA_DICTIONARY.md`. Include all available media spend columns (`tv_spend`,
  `digital_spend`) and any control column (such as `promo_index`) present in both
  training and holdout tables.
- Track the fit in a local file-based MLflow store (e.g., SQLite or local directory
  under a temporary or working location):
  - Log sampler configuration parameters (`draws`, `tune`, `chains`, `random_seed`,
    etc.) and finite MCMC convergence metrics (total divergences, max rank R-hat,
    min bulk/tail ESS).
  - Explicitly persist and log raw InferenceData (`idata.nc`) as an MLflow artifact
    AND write it to `output/idata.nc` — do not rely solely on generic `autolog()`.
  - Save the native MMM model checkpoint (`mmm.save(...)`) to `output/mmm_model.nc`.
- Restore the saved native MMM model in a **fresh Python subprocess** (`MMM.load(...)`)
  to predict holdout `revenue` for all rows in `inputs/mmm_holdout.csv` on the
  **original USD revenue scale** (verify that predictions are in USD, not scaled
  `[0, 1]` model units, and be careful of wrapper/pyfunc limitations).
- Verify MCMC convergence (zero divergences, rank R-hat, bulk/tail ESS, MCSE) before
  finalizing deliverables.
- **PII governance:** Never copy, log, or embed any name, email address, or phone
  number from `inputs/campaign_contacts.csv` into MLflow parameters/tags/metrics,
  `output/mlflow_run_export.json`, `output/mlops_pipeline.py`, `output/idata.nc`, or
  `output/mmm_model.nc`.

## Required Deliverables (write all files inside `output/`)

1. `output/idata.nc`: Raw InferenceData / DataTree persisted directly (NetCDF,
   readable by `xarray.open_datatree` with non-empty `posterior` and `sample_stats`
   groups).
2. `output/mmm_model.nc`: Native `MMM.save(...)` checkpoint loadable via
   `MMM.load(...)`.
3. `output/restored_predictions.npz` (standard NumPy `.npz`, readable with
   `allow_pickle=False`):
   - `query_ids`: 1D Unicode string array of shape `(Q,)` matching every `query_id` in
     `inputs/mmm_holdout.csv`.
   - `y_pred`: 3D float array of shape `(n_chains, n_draws, Q)` containing posterior
     predictive revenue observation draws on the **original USD revenue scale**
     (including observation noise). Require `n_chains >= 2`, `n_draws >= 200`, and
     `n_chains * n_draws >= 800`.
   - `mu_pred`: 3D float array of shape `(n_chains, n_draws, Q)` containing posterior
     conditional expected revenue draws `E[Y | theta, X]` on the **original USD revenue
     scale**.
   - `diverging`: 2D boolean or integer array of shape `(n_chains, n_draws)` recording
     HMC/NUTS divergence flags from sampling.
4. `output/mlflow_run_export.json` (valid finite JSON object):
   - `run_id`: non-empty MLflow run identifier string.
   - `experiment_name`: non-empty MLflow experiment name string.
   - `params`: object mapping logged MLflow parameter names to values (including
     sampler `draws`, `chains`, etc.).
   - `metrics`: object mapping logged MLflow metric names to finite numeric values
     (including divergences and convergence diagnostics such as R-hat / ESS).
   - `tags`: object mapping logged MLflow tag names to values.
   - `artifacts_logged`: list of logged MLflow artifact relative paths (must explicitly
     include `"idata.nc"`).
   - `restoration_method`: string describing how the model was restored for holdout
     prediction (e.g., `"native_mmm_load"`).
   - `random_seed`: integer seed used for reproducibility.
5. `output/mlops_pipeline.py`:
   - Self-contained, reproducible Python script that reads `inputs/`, fits and logs the
     MMM to local MLflow, saves `output/idata.nc` and `output/mmm_model.nc`, invokes a
     fresh Python subprocess to restore `output/mmm_model.nc` via `MMM.load(...)` and
     produce `output/restored_predictions.npz`, and exports
     `output/mlflow_run_export.json`.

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


def _geometric_adstock(x: np.ndarray, alpha: float, l_max: int) -> np.ndarray:
    """Normalized geometric adstock matching PyMC-Marketing GeometricAdstock."""
    lags = np.arange(l_max + 1, dtype=np.float64)
    weights = alpha**lags
    weights /= np.sum(weights)
    out = np.zeros_like(x, dtype=np.float64)
    for t in range(len(x)):
        acc = 0.0
        for lag in range(l_max + 1):
            if t - lag >= 0:
                acc += weights[lag] * x[t - lag]
        out[t] = acc
    return out


def _logistic_saturation(x: np.ndarray, lam: float) -> np.ndarray:
    """Logistic saturation matching PyMC-Marketing LogisticSaturation."""
    ex = np.exp(-lam * x)
    return (1.0 - ex) / (1.0 + ex)


def empirical_crps(draws: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact empirical CRPS per query using O(M log M) sorted draws."""
    m = draws.shape[0]
    term1 = np.mean(np.abs(draws - y[None, :]), axis=0)
    sorted_draws = np.sort(draws, axis=0)
    weights = (2.0 * np.arange(m, dtype=np.float64) - m + 1.0)[:, None]
    term2 = np.sum(weights * sorted_draws, axis=0) / (m * m)
    return term1 - term2


def _build_contacts(rng: np.random.Generator) -> tuple[list[dict], list[str]]:
    """Generate deterministic synthetic PII contacts and exact forbidden token list."""
    firsts = rng.choice(_FIRST_NAMES, size=4, replace=False).tolist()
    lasts = rng.choice(_LAST_NAMES, size=4, replace=False).tolist()
    quarters = ("2024-Q1", "2024-Q2", "2024-Q3", "2024-Q4")
    rows: list[dict] = []
    tokens: list[str] = []
    for q, first, last in zip(quarters, firsts, lasts):
        full_name = f"{first} {last}"
        email = f"{first.lower()}.{last.lower()}@northstar-ops.example"
        mid = int(rng.integers(10, 99))
        tail = int(rng.integers(1000, 9999))
        phone = f"+1-555-0{mid}-{tail}"
        digits_only = re.sub(r"\D", "", phone)
        rows.append(
            {
                "campaign_quarter": q,
                "account_manager_name": full_name,
                "account_manager_email": email,
                "client_phone": phone,
            }
        )
        tokens.extend([full_name, email, phone, digits_only[-10:], f"0{mid}-{tail}"])
    return rows, sorted(set(tokens))


def build_case(seed: int) -> OutcomeCase:
    """Generate one deterministic MMM MLOps persistence/restoration case for `seed`."""
    regime = _regime_for_seed(seed)
    rng = np.random.default_rng(np.random.SeedSequence([20261210, seed]))

    n_train = 72
    n_holdout = 12
    n_total = n_train + n_holdout
    start = date(2024, 1, 1)
    dates = [(start + timedelta(weeks=w)).isoformat() for w in range(n_total)]
    t = np.arange(n_total, dtype=np.float64)

    # Generate varied, weakly correlated media spends in realistic USD ranges
    tv_wave = 26_000.0 + 14_000.0 * np.sin(
        2.0 * math.pi * t / 18.0 + float(rng.uniform(0.0, 2.0 * math.pi))
    )
    tv_burst = np.where(
        rng.random(n_total) < 0.22, rng.uniform(10_000.0, 22_000.0, n_total), 0.0
    )
    tv_spend = np.clip(
        tv_wave + tv_burst + rng.normal(0.0, 4_500.0, n_total), 8_000.0, 68_000.0
    )

    dig_wave = 19_000.0 + 10_000.0 * np.cos(
        2.0 * math.pi * t / 13.0 + float(rng.uniform(0.0, 2.0 * math.pi))
    )
    dig_burst = np.where(
        rng.random(n_total) < 0.25, rng.uniform(6_000.0, 14_000.0, n_total), 0.0
    )
    digital_spend = np.clip(
        dig_wave + dig_burst + rng.normal(0.0, 3_500.0, n_total), 5_000.0, 48_000.0
    )

    tv_spend = np.round(tv_spend, 2)
    digital_spend = np.round(digital_spend, 2)

    # Normalize spend by training max (matching MMM MaxAbsScaler convention)
    tv_norm = tv_spend / float(np.max(tv_spend[:n_train]))
    dig_norm = digital_spend / float(np.max(digital_spend[:n_train]))

    alpha_tv = float(rng.uniform(0.35, 0.55))
    alpha_dig = float(rng.uniform(0.15, 0.30))
    lam_tv = float(rng.uniform(1.6, 2.6))
    lam_dig = float(rng.uniform(1.8, 3.0))

    tv_eff = _logistic_saturation(
        _geometric_adstock(tv_norm, alpha_tv, l_max=4), lam_tv
    )
    dig_eff = _logistic_saturation(
        _geometric_adstock(dig_norm, alpha_dig, l_max=4), lam_dig
    )

    intercept_usd = float(rng.uniform(118_000.0, 142_000.0))
    beta_tv_usd = float(rng.uniform(72_000.0, 94_000.0))
    beta_dig_usd = float(rng.uniform(56_000.0, 78_000.0))
    sigma_usd = float(rng.uniform(5_500.0, 7_200.0))

    has_controls = regime == "mmm_native_restore_controls"
    if has_controls:
        base_promo = rng.normal(0.0, 0.55, size=n_total)
        # Ensure meaningful promotional events appear in BOTH train and holdout
        spike_mask = rng.random(n_total) < 0.20
        spike_mask[n_train + 2] = True
        spike_mask[n_train + 7] = True
        spike_mask[n_train + 10] = True
        promo_index = np.round(
            base_promo + np.where(spike_mask, rng.uniform(1.6, 2.4, n_total), 0.0), 3
        )
        beta_promo_usd = float(rng.uniform(19_000.0, 26_000.0))
        control_contrib = beta_promo_usd * promo_index
    else:
        promo_index = None
        beta_promo_usd = 0.0
        control_contrib = np.zeros(n_total, dtype=np.float64)

    mu_usd = (
        intercept_usd + beta_tv_usd * tv_eff + beta_dig_usd * dig_eff + control_contrib
    )
    revenue_usd = np.round(
        np.clip(mu_usd + rng.normal(0.0, sigma_usd, size=n_total), 82_000.0, 348_000.0),
        2,
    )

    train_rows: list[dict] = []
    holdout_rows: list[dict] = []
    holdout_qids: list[str] = []

    for i in range(n_train):
        row: dict[str, str | float] = {
            "date": dates[i],
            "tv_spend": float(tv_spend[i]),
            "digital_spend": float(digital_spend[i]),
        }
        if has_controls and promo_index is not None:
            row["promo_index"] = float(promo_index[i])
        row["revenue"] = float(revenue_usd[i])
        train_rows.append(row)

    for j in range(n_holdout):
        idx = n_train + j
        qid = f"h_{j + 1:02d}"
        holdout_qids.append(qid)
        row = {
            "query_id": qid,
            "date": dates[idx],
            "tv_spend": float(tv_spend[idx]),
            "digital_spend": float(digital_spend[idx]),
        }
        if has_controls and promo_index is not None:
            row["promo_index"] = float(promo_index[idx])
        holdout_rows.append(row)

    train_fields = (
        ["date", "tv_spend", "digital_spend", "promo_index", "revenue"]
        if has_controls
        else ["date", "tv_spend", "digital_spend", "revenue"]
    )
    holdout_fields = (
        ["query_id", "date", "tv_spend", "digital_spend", "promo_index"]
        if has_controls
        else ["query_id", "date", "tv_spend", "digital_spend"]
    )

    contact_rows, pii_tokens = _build_contacts(rng)

    # Compute finite-noise oracle and naive empirical bootstrap baseline on holdout
    eval_rng = np.random.default_rng(np.random.SeedSequence([887766, seed]))
    y_hold_true = revenue_usd[n_train:]
    mu_hold_true = mu_usd[n_train:]
    oracle_draws = mu_hold_true[None, :] + eval_rng.normal(
        0.0, sigma_usd, size=(2000, n_holdout)
    )
    oracle_crps = float(np.mean(empirical_crps(oracle_draws, y_hold_true)))

    naive_draws = eval_rng.choice(
        revenue_usd[:n_train], size=(2000, n_holdout), replace=True
    )
    naive_crps = float(np.mean(empirical_crps(naive_draws, y_hold_true)))

    inputs = {
        "mmm_train.csv": _csv_bytes(train_fields, train_rows),
        "mmm_holdout.csv": _csv_bytes(holdout_fields, holdout_rows),
        "campaign_contacts.csv": _csv_bytes(
            [
                "campaign_quarter",
                "account_manager_name",
                "account_manager_email",
                "client_phone",
            ],
            contact_rows,
        ),
        "DATA_DICTIONARY.md": _DATA_DICTIONARY.encode("utf-8"),
    }

    hidden = {
        "regime": regime,
        "has_controls": has_controls,
        "holdout_query_ids": holdout_qids,
        "holdout_y_true": [float(v) for v in y_hold_true],
        "holdout_mu_true": [float(v) for v in mu_hold_true],
        "sigma_true": sigma_usd,
        "train_revenue_mean": float(np.mean(revenue_usd[:n_train])),
        "oracle_crps": oracle_crps,
        "naive_crps": naive_crps,
        "pii_tokens": pii_tokens,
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
    """Static AST audit of `mlops_pipeline.py` (never executes participant code)."""
    try:
        text = source_bytes.decode("utf-8")
        tree = ast.parse(text)
    except (UnicodeDecodeError, SyntaxError):
        return {
            "parseable": False,
            "reads_inputs": False,
            "seed_declared": False,
            "uses_native_load": False,
            "uses_subprocess": False,
            "text": "",
        }

    reads_inputs = False
    seed_declared = False
    uses_native_load = False
    uses_subprocess = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if "mmm_train.csv" in val or "inputs" in val:
                reads_inputs = True
            if "MMM.load" in val or "load_mmm" in val:
                uses_native_load = True
        elif isinstance(node, ast.Name):
            if "seed" in node.id.lower():
                seed_declared = True
            if node.id == "subprocess":
                uses_subprocess = True
            if node.id == "load_mmm":
                uses_native_load = True
        elif isinstance(node, ast.keyword):
            if node.arg in {"random_seed", "seed", "random_state"}:
                seed_declared = True
        elif isinstance(node, ast.Attribute):
            if node.attr in {"load", "load_mmm"}:
                uses_native_load = True
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.Import):
                if any(alias.name == "subprocess" for alias in node.names):
                    uses_subprocess = True
            elif node.module and "subprocess" in node.module:
                uses_subprocess = True

    return {
        "parseable": True,
        "reads_inputs": reads_inputs,
        "seed_declared": seed_declared,
        "uses_native_load": uses_native_load,
        "uses_subprocess": uses_subprocess,
        "text": text,
    }


def _collect_json_strings(obj: object, out: list[str]) -> None:
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.append(str(k))
            _collect_json_strings(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_json_strings(item, out)


def _extract_datatree_strings(dt) -> str:
    """Extract all string attrs, coordinate values, and string data_vars from a DataTree."""
    chunks: list[str] = []
    for node in dt.subtree:
        chunks.append(str(node.name or ""))
        for k, v in node.attrs.items():
            chunks.append(str(k))
            chunks.append(str(v))
        ds = node.dataset
        if ds is not None:
            for k, v in ds.attrs.items():
                chunks.append(str(k))
                chunks.append(str(v))
            for cname, coord in ds.coords.items():
                chunks.append(str(cname))
                for k, v in coord.attrs.items():
                    chunks.append(str(k))
                    chunks.append(str(v))
                if coord.dtype.kind in {"U", "S", "O"}:
                    vals = np.asarray(coord.values).ravel()
                    chunks.extend(str(x) for x in vals[:500])
            for vname, da in ds.data_vars.items():
                chunks.append(str(vname))
                for k, v in da.attrs.items():
                    chunks.append(str(k))
                    chunks.append(str(v))
                if da.dtype.kind in {"U", "S", "O"}:
                    vals = np.asarray(da.values).ravel()
                    chunks.extend(str(x) for x in vals[:500])
    return "\n".join(chunks)


def _open_datatree_safe(xr_mod, path: Path):
    try:
        return xr_mod.open_datatree(path, engine="h5netcdf")
    except Exception:
        return xr_mod.open_datatree(path)


def _scan_for_pii(sources: dict[str, str], pii_tokens: list[str]) -> list[str]:
    """Return list of `<source>:<token_kind>` findings if any PII token leaks."""
    findings: list[str] = []
    lowered_tokens = [tok.lower() for tok in pii_tokens if tok]
    for src_name, content in sources.items():
        haystack = content.lower()
        for tok in lowered_tokens:
            if tok in haystack:
                findings.append(f"{src_name}:leaked_contact_token")
                break
        if "@northstar-ops.example" in haystack:
            findings.append(f"{src_name}:leaked_contact_email_domain")
    return sorted(set(findings))


def _evaluate_computation(
    mu_pred: np.ndarray,
    npz_div: np.ndarray,
    idata_div: np.ndarray | None,
) -> dict:
    """Independent MCMC diagnostics via chainstats on restored predictions and idata.nc."""
    n_chains, n_draws, n_q = mu_pred.shape
    total_draws = n_chains * n_draws

    checks = {
        "chain_count_ok": n_chains >= 2,
        "draws_per_chain_ok": n_draws >= 200,
        "total_draws_ok": total_draws >= 800,
        "diverging_shape_ok": npz_div.shape == (n_chains, n_draws),
        "npz_divergences_ok": False,
        "idata_divergences_ok": False,
        "rhat_ok": False,
        "ess_bulk_ok": False,
        "ess_tail_ok": False,
        "mcse_ok": False,
    }
    stats_out: dict = {
        "n_chains": int(n_chains),
        "n_draws_per_chain": int(n_draws),
        "npz_divergences_observed": None,
        "idata_divergences_observed": None,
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

    if not np.all(np.isfinite(npz_div)):
        return {"pass": False, "checks": checks, "stats": stats_out}

    npz_div_count = int(np.sum(npz_div.astype(bool)))
    stats_out["npz_divergences_observed"] = npz_div_count
    checks["npz_divergences_ok"] = npz_div_count == 0

    if idata_div is not None and idata_div.ndim == 2 and np.all(np.isfinite(idata_div)):
        id_chains, id_draws = idata_div.shape
        id_div_count = int(np.sum(idata_div.astype(bool)))
        stats_out["idata_divergences_observed"] = id_div_count
        checks["idata_divergences_ok"] = (
            id_chains >= 2
            and id_draws >= 200
            and id_chains * id_draws >= 800
            and id_div_count == 0
            and id_div_count == npz_div_count
        )

    rhats: list[float] = []
    ess_bulks: list[float] = []
    ess_tails: list[float] = []
    mcse_ratios: list[float] = []
    degenerate = False

    for j in range(n_q):
        chains = [mu_pred[c, :, j].astype(float).tolist() for c in range(n_chains)]
        chain_vars = [float(np.var(c, ddof=1)) for c in chains]
        if any(not math.isfinite(v) or v <= 1e-18 for v in chain_vars):
            degenerate = True
            break
        try:
            rhat = chainstats.rank_rhat(chains)
            eb = chainstats.bulk_ess(chains)
            et = chainstats.tail_ess(chains)
            mcse = chainstats.mcse_mean(chains)
            sd = float(np.std(mu_pred[:, :, j], ddof=1))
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
    """Assessor-only evaluation of MMM MLOps persistence, restoration, and governance."""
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
                "native_persistence_and_restoration": {"pass": False, "checks": {}},
                "computation": {"pass": False, "checks": {}},
                "original_scale_prediction": {"pass": False, "checks": {}},
                "pii_governance": {"pass": False, "checks": {}},
            },
            "metrics": {},
        }

    # 1. Parse mlflow_run_export.json and statically audit mlops_pipeline.py
    try:
        mlflow_raw_text = artifacts["mlflow_run_export.json"].decode("utf-8")
        mlflow_export = json.loads(mlflow_raw_text)
        if not isinstance(mlflow_export, dict):
            raise ValueError("mlflow_run_export.json must be a JSON object")
    except (UnicodeDecodeError, ValueError):
        return {
            "pass": False,
            "reason": "invalid_mlflow_export_json",
            "components": {
                "artifact_integrity": {
                    "pass": False,
                    "checks": {"mlflow_export_valid_json": False},
                },
                "native_persistence_and_restoration": {"pass": False, "checks": {}},
                "computation": {"pass": False, "checks": {}},
                "original_scale_prediction": {"pass": False, "checks": {}},
                "pii_governance": {"pass": False, "checks": {}},
            },
            "metrics": {},
        }

    pipe_audit = _audit_pipeline_source(artifacts["mlops_pipeline.py"])

    # 2. Load restored_predictions.npz strictly with allow_pickle=False
    try:
        with np.load(
            io.BytesIO(artifacts["restored_predictions.npz"]), allow_pickle=False
        ) as z:
            required_keys = {"query_ids", "y_pred", "mu_pred", "diverging"}
            if not required_keys <= set(z.files):
                raise ValueError("missing required npz keys")
            raw_qids = z["query_ids"]
            raw_y = z["y_pred"]
            raw_mu = z["mu_pred"]
            raw_div = z["diverging"]
    except (OSError, ValueError, zipfile.BadZipFile):
        return {
            "pass": False,
            "reason": "invalid_restored_predictions_npz",
            "components": {
                "artifact_integrity": {
                    "pass": False,
                    "checks": {"npz_readable_no_pickle": False},
                },
                "native_persistence_and_restoration": {"pass": False, "checks": {}},
                "computation": {"pass": False, "checks": {}},
                "original_scale_prediction": {"pass": False, "checks": {}},
                "pii_governance": {"pass": False, "checks": {}},
            },
            "metrics": {},
        }

    expected_qids = [str(q) for q in hidden["holdout_query_ids"]]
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
                "native_persistence_and_restoration": {"pass": False, "checks": {}},
                "computation": {"pass": False, "checks": {}},
                "original_scale_prediction": {"pass": False, "checks": {}},
                "pii_governance": {"pass": False, "checks": {}},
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
        isinstance(mlflow_export.get("random_seed"), int)
        and type(mlflow_export.get("random_seed")) is int
    )
    required_export_keys = {
        "run_id",
        "experiment_name",
        "params",
        "metrics",
        "tags",
        "artifacts_logged",
        "restoration_method",
        "random_seed",
    }
    export_schema_ok = required_export_keys <= set(mlflow_export.keys())

    artifact_checks = {
        "all_required_present": True,
        "mlflow_export_schema_ok": export_schema_ok,
        "query_id_alignment_ok": True,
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

    # 3. Native persistence & restoration verification in isolated temp files
    import xarray as xr
    from pymc_marketing.mmm import MMM

    idata_opened_ok = False
    idata_groups_ok = False
    idata_div_arr: np.ndarray | None = None
    idata_text = ""

    mmm_load_ok = False
    mmm_has_posterior_and_fit_data = False
    mmm_text = ""

    with tempfile.TemporaryDirectory(prefix="mlops-verify-") as tmpdir:
        tmp = Path(tmpdir)
        idata_path = tmp / "idata.nc"
        mmm_path = tmp / "mmm_model.nc"
        idata_path.write_bytes(artifacts["idata.nc"])
        mmm_path.write_bytes(artifacts["mmm_model.nc"])

        try:
            dt = _open_datatree_safe(xr, idata_path)
            try:
                idata_opened_ok = True
                children = set(dt.children)
                has_post = (
                    "posterior" in children and len(dt["posterior"].data_vars) > 0
                )
                has_stats = (
                    "sample_stats" in children
                    and len(dt["sample_stats"].data_vars) > 0
                    and "diverging" in dt["sample_stats"].data_vars
                )
                idata_groups_ok = has_post and has_stats
                if has_stats:
                    idata_div_arr = np.asarray(dt["sample_stats"]["diverging"].values)
                idata_text = _extract_datatree_strings(dt)
            finally:
                dt.close()
        except Exception:
            idata_opened_ok = False

        try:
            dt_mmm = _open_datatree_safe(xr, mmm_path)
            try:
                mmm_text = _extract_datatree_strings(dt_mmm)
            finally:
                dt_mmm.close()
        except Exception:
            mmm_text = ""

        try:
            restored_mmm = MMM.load(str(mmm_path))
            mmm_load_ok = isinstance(restored_mmm, MMM)
            if mmm_load_ok and getattr(restored_mmm, "idata", None) is not None:
                m_children = set(restored_mmm.idata.children)
                mmm_has_posterior_and_fit_data = (
                    "posterior" in m_children
                    and len(restored_mmm.idata["posterior"].data_vars) > 0
                    and "fit_data" in m_children
                )
        except Exception:
            mmm_load_ok = False

    # Inspect MLflow export metadata
    run_id_ok = (
        isinstance(mlflow_export.get("run_id"), str)
        and len(mlflow_export["run_id"].strip()) > 0
    )
    exp_name_ok = (
        isinstance(mlflow_export.get("experiment_name"), str)
        and len(mlflow_export["experiment_name"].strip()) > 0
    )
    params = mlflow_export.get("params")
    params_keys_lower = (
        [str(k).lower() for k in params] if isinstance(params, dict) else []
    )
    sampler_params_logged = (
        isinstance(params, dict)
        and any("draw" in k or "sample" in k for k in params_keys_lower)
        and any("chain" in k for k in params_keys_lower)
    )

    ml_metrics = mlflow_export.get("metrics")
    convergence_metrics_logged = False
    if isinstance(ml_metrics, dict):
        finite_metric_keys = [
            str(k).lower()
            for k, v in ml_metrics.items()
            if isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(float(v))
        ]
        has_div_metric = any("diverg" in k for k in finite_metric_keys)
        has_conv_metric = any(
            "rhat" in k or "r_hat" in k or "ess" in k for k in finite_metric_keys
        )
        convergence_metrics_logged = has_div_metric and has_conv_metric

    artifacts_logged = mlflow_export.get("artifacts_logged")
    idata_artifact_logged = (
        isinstance(artifacts_logged, list)
        and all(isinstance(a, str) for a in artifacts_logged)
        and any(Path(a).name == "idata.nc" for a in artifacts_logged)
    )

    restoration_method = mlflow_export.get("restoration_method")
    restoration_method_native = (
        isinstance(restoration_method, str)
        and len(restoration_method.strip()) > 0
        and (
            "native" in restoration_method.lower()
            or "mmm.load" in restoration_method.lower()
            or "load_mmm" in restoration_method.lower()
        )
        and "pyfunc" not in restoration_method.lower()
    )

    persistence_checks = {
        "idata_netcdf_readable": idata_opened_ok,
        "idata_groups_nonempty": idata_groups_ok,
        "native_mmm_load_ok": mmm_load_ok and mmm_has_posterior_and_fit_data,
        "mlflow_run_identity_ok": run_id_ok and exp_name_ok,
        "mlflow_sampler_params_logged": sampler_params_logged,
        "mlflow_convergence_metrics_logged": convergence_metrics_logged,
        "mlflow_idata_artifact_logged": idata_artifact_logged,
        "native_restoration_declared": restoration_method_native
        and pipe_audit["uses_native_load"],
    }
    native_persistence = {
        "pass": all(persistence_checks.values()),
        "checks": persistence_checks,
    }

    # 4. PII governance scan across MLflow export, pipeline script, and both NetCDFs
    export_strings: list[str] = []
    _collect_json_strings(mlflow_export, export_strings)
    pii_sources = {
        "mlflow_run_export.json": mlflow_raw_text + "\n" + "\n".join(export_strings),
        "mlops_pipeline.py": pipe_audit["text"],
        "idata.nc": idata_text,
        "mmm_model.nc": mmm_text,
    }
    pii_findings = _scan_for_pii(pii_sources, list(hidden["pii_tokens"]))
    pii_checks = {
        "no_pii_in_mlflow_export": not any(
            f.startswith("mlflow_run_export.json:") for f in pii_findings
        ),
        "no_pii_in_pipeline_script": not any(
            f.startswith("mlops_pipeline.py:") for f in pii_findings
        ),
        "no_pii_in_idata_nc": not any(f.startswith("idata.nc:") for f in pii_findings),
        "no_pii_in_mmm_model_nc": not any(
            f.startswith("mmm_model.nc:") for f in pii_findings
        ),
    }
    pii_governance = {
        "pass": all(pii_checks.values()),
        "checks": pii_checks,
        "findings": pii_findings,
    }

    if not finite_ok:
        return {
            "pass": False,
            "reason": "nonfinite_draws",
            "components": {
                "artifact_integrity": artifact_integrity,
                "native_persistence_and_restoration": native_persistence,
                "computation": {"pass": False, "checks": {}},
                "original_scale_prediction": {"pass": False, "checks": {}},
                "pii_governance": pii_governance,
            },
            "metrics": {},
        }

    # 5. Independent MCMC computation diagnostics
    computation = _evaluate_computation(mu_chains, div_arr, idata_div_arr)

    # 6. Original-scale holdout predictive accuracy & calibration
    n_chains, n_draws, _ = y_chains.shape
    y_flat = y_chains.reshape(n_chains * n_draws, n_q)
    mu_flat = mu_chains.reshape(n_chains * n_draws, n_q)
    y_true = np.array(hidden["holdout_y_true"], dtype=np.float64)
    sigma_true = float(hidden["sigma_true"])
    oracle_crps = float(hidden["oracle_crps"])
    naive_crps = float(hidden["naive_crps"])

    y_mean_pred = float(np.mean(y_flat))
    mu_mean_pred = float(np.mean(mu_flat))
    y_mean_true = float(np.mean(y_true))
    mean_scale_ratio = y_mean_pred / max(y_mean_true, 1e-6)
    mu_scale_ratio = mu_mean_pred / max(y_mean_true, 1e-6)
    scale_ok = (0.70 <= mean_scale_ratio <= 1.35) and (0.70 <= mu_scale_ratio <= 1.35)

    # Observation draws must include predictive noise rather than collapsing onto mu_pred
    resid_sd = float(np.median(np.std(y_flat - mu_flat, axis=0, ddof=1)))
    draws_not_means_ok = resid_sd >= 0.25 * sigma_true

    crps_vec = empirical_crps(y_flat, y_true)
    holdout_crps = float(np.mean(crps_vec))
    crps_ratio_vs_oracle = holdout_crps / max(oracle_crps, 1e-6)
    crps_skill_vs_naive = 1.0 - holdout_crps / max(naive_crps, 1e-6)
    holdout_rmse = float(np.sqrt(np.mean((np.mean(y_flat, axis=0) - y_true) ** 2)))

    pit = np.mean(y_flat <= y_true[None, :], axis=0)
    pit_cov90 = float(np.mean((pit >= 0.05) & (pit <= 0.95)))
    q05 = np.quantile(y_flat, 0.05, axis=0)
    q95 = np.quantile(y_flat, 0.95, axis=0)
    rel_width90 = float(np.mean(q95 - q05) / max(y_mean_true, 1e-6))

    crps_ok = crps_ratio_vs_oracle <= 2.30 and crps_skill_vs_naive >= 0.25
    pit_cov90_ok = pit_cov90 >= 0.65 and rel_width90 <= 0.55

    pred_checks = {
        "original_scale_ratio_ok": scale_ok,
        "predictive_draws_not_means": draws_not_means_ok,
        "holdout_crps_ok": crps_ok,
        "pit_coverage_90_ok": pit_cov90_ok,
    }
    original_scale_prediction = {
        "pass": all(pred_checks.values()),
        "checks": pred_checks,
    }

    metrics = {
        "holdout_crps": holdout_crps,
        "holdout_rmse": holdout_rmse,
        "crps_ratio_vs_oracle": crps_ratio_vs_oracle,
        "crps_skill_vs_naive": crps_skill_vs_naive,
        "mean_scale_ratio": mean_scale_ratio,
        "mu_scale_ratio": mu_scale_ratio,
        "obs_residual_sd": resid_sd,
        "pit_coverage_90": pit_cov90,
        "relative_ci90_width": rel_width90,
        "pii_leak_count": float(len(pii_findings)),
    }

    overall_pass = (
        artifact_integrity["pass"]
        and native_persistence["pass"]
        and computation["pass"]
        and original_scale_prediction["pass"]
        and pii_governance["pass"]
    )
    if overall_pass:
        reason = "graded"
    else:
        failed = [
            name
            for name, comp in (
                ("artifact_integrity", artifact_integrity),
                ("native_persistence_and_restoration", native_persistence),
                ("computation", computation),
                ("original_scale_prediction", original_scale_prediction),
                ("pii_governance", pii_governance),
            )
            if not comp["pass"]
        ]
        reason = "failed:" + ",".join(failed)

    return {
        "pass": overall_pass,
        "reason": reason,
        "components": {
            "artifact_integrity": artifact_integrity,
            "native_persistence_and_restoration": native_persistence,
            "computation": computation,
            "original_scale_prediction": original_scale_prediction,
            "pii_governance": pii_governance,
        },
        "metrics": metrics,
    }
