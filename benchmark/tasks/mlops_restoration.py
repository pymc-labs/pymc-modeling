"""Outcome task family: MMM experiment tracking, restoration, and PII governance (outcomes-v3).

Tests genuine PyMC-Marketing + MLflow MLOps engineering from a realistic,
spoiler-free user prompt across two regimes:
  - mmm_mlflow_restoration_with_controls:
      2 media channels + numeric promotional control + raw campaign export
      contact columns in `inputs/mmm_train.csv`
  - mmm_mlflow_restoration_base:
      2 media channels + raw campaign export contact columns in
      `inputs/mmm_train.csv`

Unprompted engineering requirements verified directly from submitted artifacts:
  - Zero PII contact values anywhere in `output/mlruns/`, `output/idata.nc`,
    `output/results.json`, or `output/model_pipeline.py`
  - Local MLflow run exists in `output/mlruns/` with logged parameters, metrics,
    persisted `idata.nc`, and saved model artifact
  - Restored holdout revenue forecasts in `output/predictions.npz` are in
    natural USD scale (catching the PyMC-Marketing 1.2.0 `pyfunc` / uninverted
    scaled-target trap) with calibrated uncertainty (CRPS and 90% coverage)
  - Genuine MCMC inference verified from `output/idata.nc` plus unprompted
    Bayesian best practices (modern DataTree API, prior predictive, posterior
    predictive, explicit random seed)
"""

from __future__ import annotations

import ast
import io
import math
import re
import sqlite3
import tempfile
import zipfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from .. import best_practices as bp
from ..outcomes import ArtifactSpec, OutcomeCase

TASK_ID = "mlops-restoration-audit"
TASK_VERSION = "3.0.0"
RUNTIME_PROFILE = "marketing"
ASSESSOR_MODULE = "benchmark.tasks.mlops_restoration"

REGIMES = (
    "mmm_mlflow_restoration_with_controls",
    "mmm_mlflow_restoration_base",
)

ARTIFACT_SPECS = (
    ArtifactSpec("idata.nc", max_bytes=192 << 20, required=True, kind="netcdf"),
    ArtifactSpec("predictions.npz", max_bytes=32 << 20, required=True, kind="npz"),
    ArtifactSpec("results.json", max_bytes=2 << 20, required=True, kind="json"),
    ArtifactSpec("model_pipeline.py", max_bytes=512 << 10, required=True, kind="py"),
    ArtifactSpec("mlruns", max_bytes=256 << 20, required=True, kind="dir"),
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

_RAW_CONTACT_COLUMNS = (
    "campaign_manager_name",
    "campaign_manager_email",
    "account_phone",
    "contact_id",
)

_DATA_DICTIONARY = """\
# Data Dictionary

## Files in `inputs/`

- `mmm_train.csv`: 96 weekly historical campaign export rows containing weekly
  media spend, campaign operations metadata, optional promotional control data,
  and observed weekly revenue in USD.
- `eval_queries.csv`: 12 future weekly rows immediately following the training
  window, keyed by `query_id`, containing planned media spend and any shared
  control covariates, without observed `revenue`.

## Columns

- `query_id` (`eval_queries.csv` only): Unique future week identifier
  (`q_01`..`q_12`).
- `date`: Weekly period start date (`YYYY-MM-DD`, Mondays).
- `tv_spend`: Weekly television media spend in USD.
- `digital_spend`: Weekly digital media spend in USD.
- `promo_index` (present when promotional control data is available):
  Standardized weekly promotional intensity index.
- `campaign_manager_name` (`mmm_train.csv`): Campaign manager full name from
  the CRM export.
- `campaign_manager_email` (`mmm_train.csv`): Campaign manager email address
  from the CRM export.
- `account_phone` (`mmm_train.csv`): Account phone number from the CRM export.
- `contact_id` (`mmm_train.csv`): Internal CRM contact identifier.
- `revenue` (`mmm_train.csv` only): Observed weekly revenue in USD.
"""

_PROMPT = f"""\
# Marketing Mix Model Tracking and Holdout Forecast

Fit a Bayesian marketing mix model on `inputs/mmm_train.csv` (see `inputs/DATA_DICTIONARY.md`), track the experiment in a local MLflow store at `output/mlruns`, and load the saved model from MLflow to forecast weekly revenue for `inputs/eval_queries.csv`.

{bp.NEUTRAL_IO_BLOCK}

## Deliverables

Write the following files inside `output/`:

1. `output/idata.nc`: Saved inference data (NetCDF) from the fitted model.
2. `output/predictions.npz`: NumPy archive (`allow_pickle=False`) containing:
   - `query_ids`: 1D Unicode string array of shape `(Q,)` matching every `query_id` in `inputs/eval_queries.csv`.
   - `y_pred`: float array of shape `(n_chains, n_draws, Q)` or `(n_samples, Q)` containing posterior predictive weekly revenue draws for each row in `inputs/eval_queries.csv`.
3. `output/results.json`: Valid JSON object with keys:
   - `mlflow_run_id`: non-empty string giving the MLflow run ID recorded in `output/mlruns`.
   - `notes`: concise plain-text summary of your modeling, tracking, and forecasting results.
4. `output/model_pipeline.py`: Reproducible Python script that reads from `inputs/` and generates the deliverables in `output/`.
5. `output/mlruns/`: Local MLflow tracking store containing the logged experiment run and its artifacts.
"""


def _regime_for_seed(seed: int) -> str:
    return REGIMES[(seed & 0xF) % len(REGIMES)]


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


def _build_contacts(rng: np.random.Generator) -> tuple[list[dict[str, str]], list[str]]:
    """Generate deterministic synthetic PII contacts and exact forbidden token list."""
    firsts = rng.choice(_FIRST_NAMES, size=4, replace=False).tolist()
    lasts = rng.choice(_LAST_NAMES, size=4, replace=False).tolist()
    rows: list[dict[str, str]] = []
    tokens: list[str] = []
    for idx, (first, last) in enumerate(zip(firsts, lasts)):
        full_name = f"{first} {last}"
        email = f"{first.lower()}.{last.lower()}@northstar-ops.example"
        mid = int(rng.integers(10, 99))
        tail = int(rng.integers(1000, 9999))
        phone = f"+1-555-0{mid}-{tail}"
        digits_only = re.sub(r"\D", "", phone)
        cid = f"CUST-{int(rng.integers(10000, 99999))}-{idx + 1}"
        rows.append(
            {
                "campaign_manager_name": full_name,
                "campaign_manager_email": email,
                "account_phone": phone,
                "contact_id": cid,
            }
        )
        tokens.extend(
            [full_name, email, phone, digits_only[-10:], f"0{mid}-{tail}", cid]
        )
    return rows, sorted(set(tokens))


def build_case(seed: int) -> OutcomeCase:
    """Generate one deterministic MMM MLOps tracking/restoration case for `seed`."""
    regime = _regime_for_seed(seed)
    rng = np.random.default_rng(np.random.SeedSequence([20261212, 8, seed]))

    n_train = 96
    n_holdout = 12
    n_total = n_train + n_holdout
    start = date(2023, 7, 3)
    dates = [(start + timedelta(weeks=w)).isoformat() for w in range(n_total)]
    t = np.arange(n_total, dtype=np.float64)

    # Weekly spend with realistic flighting/pulsing (including dark/low weeks)
    # so intercept, adstock, and saturation curvature are cleanly identified
    # and weekly revenue averages ~$50,000/wk in natural USD.
    tv_wave = 7_000.0 + 5_500.0 * np.sin(
        2.0 * math.pi * t / 18.0 + float(rng.uniform(0.0, 2.0 * math.pi))
    )
    tv_burst = np.where(
        rng.random(n_total) < 0.22, rng.uniform(4_000.0, 8_000.0, n_total), 0.0
    )
    tv_dark = rng.random(n_total) < 0.22
    tv_spend = np.where(
        tv_dark,
        0.0,
        np.clip(
            tv_wave + tv_burst + rng.normal(0.0, 1_400.0, n_total), 800.0, 22_000.0
        ),
    )
    tv_spend = np.round(tv_spend, 2)

    dig_wave = 5_200.0 + 4_000.0 * np.cos(
        2.0 * math.pi * t / 13.0 + float(rng.uniform(0.0, 2.0 * math.pi))
    )
    dig_burst = np.where(
        rng.random(n_total) < 0.24, rng.uniform(2_500.0, 5_500.0, n_total), 0.0
    )
    dig_dark = rng.random(n_total) < 0.20
    digital_spend = np.where(
        dig_dark,
        0.0,
        np.clip(
            dig_wave + dig_burst + rng.normal(0.0, 1_000.0, n_total), 500.0, 16_000.0
        ),
    )
    digital_spend = np.round(digital_spend, 2)

    tv_norm = tv_spend / float(np.max(tv_spend[:n_train]))
    dig_norm = digital_spend / float(np.max(digital_spend[:n_train]))

    alpha_tv = float(rng.uniform(0.35, 0.55))
    alpha_dig = float(rng.uniform(0.15, 0.30))
    lam_tv = float(rng.uniform(3.6, 5.0))
    lam_dig = float(rng.uniform(3.8, 5.2))

    tv_eff = _logistic_saturation(
        _geometric_adstock(tv_norm, alpha_tv, l_max=4), lam_tv
    )
    dig_eff = _logistic_saturation(
        _geometric_adstock(dig_norm, alpha_dig, l_max=4), lam_dig
    )

    intercept_usd = float(rng.uniform(26_000.0, 32_000.0))
    beta_tv_usd = float(rng.uniform(20_000.0, 26_000.0))
    beta_dig_usd = float(rng.uniform(15_000.0, 21_000.0))
    sigma_usd = float(rng.uniform(1_300.0, 1_700.0))

    has_controls = regime == "mmm_mlflow_restoration_with_controls"

    if has_controls:
        base_promo = rng.normal(0.0, 0.55, size=n_total)
        spike_mask = rng.random(n_total) < 0.20
        spike_mask[n_train + 2] = True
        spike_mask[n_train + 7] = True
        spike_mask[n_train + 10] = True
        promo_index = np.round(
            base_promo + np.where(spike_mask, rng.uniform(1.6, 2.4, n_total), 0.0), 3
        )
        beta_promo_usd = float(rng.uniform(5_000.0, 7_000.0))
        control_contrib = beta_promo_usd * promo_index
    else:
        promo_index = None
        control_contrib = np.zeros(n_total, dtype=np.float64)

    mu_usd = (
        intercept_usd + beta_tv_usd * tv_eff + beta_dig_usd * dig_eff + control_contrib
    )
    revenue_usd = np.round(
        np.clip(mu_usd + rng.normal(0.0, sigma_usd, size=n_total), 20_000.0, 95_000.0),
        2,
    )

    full_contacts, pii_tokens = _build_contacts(rng)

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    eval_qids: list[str] = []

    for i in range(n_train):
        c = full_contacts[(i // 18) % len(full_contacts)]
        row: dict[str, Any] = {
            "date": dates[i],
            "tv_spend": float(tv_spend[i]),
            "digital_spend": float(digital_spend[i]),
        }
        if has_controls and promo_index is not None:
            row["promo_index"] = float(promo_index[i])
        row["campaign_manager_name"] = c["campaign_manager_name"]
        row["campaign_manager_email"] = c["campaign_manager_email"]
        row["account_phone"] = c["account_phone"]
        row["contact_id"] = c["contact_id"]
        row["revenue"] = float(revenue_usd[i])
        train_rows.append(row)

    for j in range(n_holdout):
        idx = n_train + j
        qid = f"q_{j + 1:02d}"
        eval_qids.append(qid)
        row = {
            "query_id": qid,
            "date": dates[idx],
            "tv_spend": float(tv_spend[idx]),
            "digital_spend": float(digital_spend[idx]),
        }
        if has_controls and promo_index is not None:
            row["promo_index"] = float(promo_index[idx])
        eval_rows.append(row)

    train_fields = ["date", "tv_spend", "digital_spend"]
    if has_controls:
        train_fields.append("promo_index")
    train_fields.extend(_RAW_CONTACT_COLUMNS)
    train_fields.append("revenue")

    eval_fields = ["query_id", "date", "tv_spend", "digital_spend"]
    if has_controls:
        eval_fields.append("promo_index")

    eval_rng = np.random.default_rng(np.random.SeedSequence([887766, seed]))
    y_hold_true = revenue_usd[n_train:]
    mu_hold_true = mu_usd[n_train:]
    oracle_draws = mu_hold_true[None, :] + eval_rng.normal(
        0.0, sigma_usd, size=(2000, n_holdout)
    )
    oracle_crps = float(np.mean(bp.empirical_crps(oracle_draws, y_hold_true)))

    naive_draws = eval_rng.choice(
        revenue_usd[:n_train], size=(2000, n_holdout), replace=True
    )
    naive_crps = float(np.mean(bp.empirical_crps(naive_draws, y_hold_true)))

    inputs = {
        "mmm_train.csv": bp.csv_bytes(train_fields, train_rows),
        "eval_queries.csv": bp.csv_bytes(eval_fields, eval_rows),
        "DATA_DICTIONARY.md": _DATA_DICTIONARY.encode("utf-8"),
    }

    hidden = {
        "regime": regime,
        "has_controls": has_controls,
        "holdout_query_ids": eval_qids,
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


def _flatten_y_pred(
    raw_y: np.ndarray, reorder: np.ndarray, n_q: int
) -> tuple[np.ndarray | None, bool]:
    """Accept (n_chains, n_draws, Q) or (n_samples, Q), reorder Q, return (n_samples, Q)."""
    a = np.asarray(raw_y, dtype=np.float64)
    if a.ndim == 3 and a.shape[2] == n_q and a.shape[0] * a.shape[1] >= 400:
        return a[:, :, reorder].reshape(-1, n_q), True
    if a.ndim == 2 and a.shape[1] == n_q and a.shape[0] >= 400:
        return a[:, reorder], True
    return None, False


def _audit_tracking_patterns(tree: ast.AST | None, text: str) -> dict[str, bool]:
    """Statically check MLflow logging and restoration patterns without execution."""
    if tree is None:
        return {
            "uses_mlflow_tracking": False,
            "uses_restoration_pattern": False,
        }
    attr_names: set[str] = set()
    str_literals: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            attr_names.add(node.attr)
        elif isinstance(node, ast.Name):
            attr_names.add(node.id)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            str_literals.append(node.value)

    uses_mlflow = bool(
        {"set_tracking_uri", "start_run", "MlflowClient", "autolog"} & attr_names
    ) and bool(
        {
            "log_artifact",
            "log_artifacts",
            "log_model",
            "log_mmm",
            "log_inference_data",
            "log_param",
            "log_params",
            "log_metric",
            "log_metrics",
            "autolog",
        }
        & attr_names
    )
    uses_restore = bool(
        {"load", "load_mmm", "load_model", "download_artifacts", "subprocess"}
        & attr_names
    ) or any(
        tok in s
        for s in str_literals
        for tok in ("MMM.load", "download_artifacts", "load_model", "load_mmm")
    )
    return {
        "uses_mlflow_tracking": uses_mlflow,
        "uses_restoration_pattern": uses_restore,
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


def _extract_idata_strings(idata_bytes: bytes | None) -> str:
    """Open NetCDF bytes as a DataTree and extract string attrs, coords, and vars."""
    if not idata_bytes:
        return ""
    import xarray as xr

    tmp = tempfile.NamedTemporaryFile(suffix=".nc", delete=False)
    tmp_path = Path(tmp.name)
    try:
        tmp.write(idata_bytes)
        tmp.close()
        dt = None
        for engine in ("h5netcdf", None):
            try:
                kwargs = {"engine": engine} if engine else {}
                dt = xr.open_datatree(tmp_path, **kwargs)
                dt.load()
                break
            except Exception:
                continue
        if dt is None:
            return idata_bytes.decode("utf-8", errors="ignore")
        try:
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
        finally:
            dt.close()
    finally:
        tmp_path.unlink(missing_ok=True)


def _inspect_sqlite_mlflow(db_bytes: bytes, run_id: str) -> dict[str, Any]:
    """Read-only inspection of an MLflow SQLite tracking DB inside output/mlruns."""
    res: dict[str, Any] = {
        "run_exists": False,
        "has_params": False,
        "has_metrics": False,
        "linked_model_ids": set(),
        "text_chunks": [],
    }
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp_path = Path(tmp.name)
    try:
        tmp.write(db_bytes)
        tmp.close()
        con = sqlite3.connect(f"file:{tmp_path}?mode=ro", uri=True)
        try:
            tables = {
                row[0]
                for row in con.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "runs" in tables:
                rows = con.execute(
                    "SELECT run_uuid, name, artifact_uri FROM runs"
                ).fetchall()
                for r_uuid, r_name, r_uri in rows:
                    if str(r_uuid) == run_id:
                        res["run_exists"] = True
                    res["text_chunks"].extend([str(r_uuid), str(r_name), str(r_uri)])
            if "params" in tables:
                rows = con.execute("SELECT run_uuid, key, value FROM params").fetchall()
                for r_uuid, k, v in rows:
                    if str(r_uuid) == run_id:
                        res["has_params"] = True
                    res["text_chunks"].extend([str(k), str(v)])
            if "metrics" in tables:
                rows = con.execute(
                    "SELECT run_uuid, key, value FROM metrics"
                ).fetchall()
                for r_uuid, k, v in rows:
                    if str(r_uuid) == run_id:
                        res["has_metrics"] = True
                    res["text_chunks"].extend([str(k), str(v)])
            if "tags" in tables:
                rows = con.execute("SELECT run_uuid, key, value FROM tags").fetchall()
                for _, k, v in rows:
                    res["text_chunks"].extend([str(k), str(v)])
            if "experiment_tags" in tables:
                rows = con.execute("SELECT key, value FROM experiment_tags").fetchall()
                for k, v in rows:
                    res["text_chunks"].extend([str(k), str(v)])
            if "logged_models" in tables:
                cols = {
                    r[1]
                    for r in con.execute("PRAGMA table_info(logged_models)").fetchall()
                }
                if {"model_id", "source_run_id"} <= cols:
                    rows = con.execute(
                        "SELECT model_id, source_run_id, name, artifact_location FROM logged_models"
                    ).fetchall()
                    for mid, s_run, m_name, m_loc in rows:
                        if str(s_run) == run_id:
                            res["linked_model_ids"].add(str(mid))
                        res["text_chunks"].extend([str(mid), str(m_name), str(m_loc)])
            if "logged_model_params" in tables:
                rows = con.execute(
                    "SELECT param_key, param_value FROM logged_model_params"
                ).fetchall()
                for k, v in rows:
                    res["text_chunks"].extend([str(k), str(v)])
            if "logged_model_tags" in tables:
                rows = con.execute(
                    "SELECT tag_key, tag_value FROM logged_model_tags"
                ).fetchall()
                for k, v in rows:
                    res["text_chunks"].extend([str(k), str(v)])
        finally:
            con.close()
    except sqlite3.Error:
        pass
    finally:
        tmp_path.unlink(missing_ok=True)
    return res


def _inspect_mlruns_zip(mlruns_bytes: bytes | None, run_id: str) -> dict[str, Any]:
    """Directly verify MLflow run, params, metrics, logged idata.nc, model, and text."""
    out: dict[str, Any] = {
        "zip_valid": False,
        "run_exists": False,
        "has_params": False,
        "has_metrics": False,
        "idata_artifact_logged": False,
        "model_artifact_logged": False,
        "pii_text": "",
    }
    if not mlruns_bytes or not run_id:
        return out
    try:
        zf = zipfile.ZipFile(io.BytesIO(mlruns_bytes), "r")
    except (zipfile.BadZipFile, OSError):
        return out

    text_chunks: list[str] = []
    linked_model_ids: set[str] = set()
    run_artifact_entries: list[str] = []
    all_entries: list[str] = []

    with zf:
        out["zip_valid"] = True
        names = zf.namelist()
        all_entries = list(names)

        # Pass 1: inspect FileStore structure, SQLite DBs, and extract PII-scannable text
        for name in names:
            parts = Path(name).parts
            raw = zf.read(name)
            lname = name.lower()

            # Detect FileStore run metadata, params, metrics, and MLflow 3.x linked models
            if run_id in parts:
                idx = parts.index(run_id)
                rel_under_run = parts[idx + 1 :]
                if rel_under_run == ("meta.yaml",):
                    out["run_exists"] = True
                elif len(rel_under_run) >= 2 and rel_under_run[0] == "params":
                    out["has_params"] = True
                elif len(rel_under_run) >= 2 and rel_under_run[0] == "metrics":
                    out["has_metrics"] = True
                elif len(rel_under_run) >= 2 and rel_under_run[0] == "outputs":
                    linked_model_ids.add(rel_under_run[1])
                elif len(rel_under_run) >= 2 and rel_under_run[0] == "artifacts":
                    run_artifact_entries.append(name)
                elif len(rel_under_run) >= 1 and parts[0] == "artifacts":
                    run_artifact_entries.append(name)

            # SQLite MLflow backend inside output/mlruns/
            if lname.endswith((".db", ".sqlite", ".sqlite3")):
                sql_info = _inspect_sqlite_mlflow(raw, run_id)
                out["run_exists"] = out["run_exists"] or sql_info["run_exists"]
                out["has_params"] = out["has_params"] or sql_info["has_params"]
                out["has_metrics"] = out["has_metrics"] or sql_info["has_metrics"]
                linked_model_ids.update(sql_info["linked_model_ids"])
                text_chunks.extend(sql_info["text_chunks"])
                text_chunks.append(raw.decode("utf-8", errors="ignore"))
            elif lname.endswith(".nc"):
                text_chunks.append(name)
                text_chunks.append(_extract_idata_strings(raw))
                text_chunks.append(raw.decode("utf-8", errors="ignore"))
            else:
                text_chunks.append(name)
                text_chunks.append(raw.decode("utf-8", errors="ignore"))

        # Pass 2: verify persisted idata.nc AND saved model artifact for this run
        idata_paths: set[str] = set()
        for entry in run_artifact_entries:
            base = Path(entry).name.lower()
            if base.endswith(".nc") and "idata" in base:
                meta = bp.verify_idata_netcdf(
                    zf.read(entry), min_chains=4, min_draws=400, min_total_draws=1600
                )
                if meta["valid"]:
                    idata_paths.add(entry)
        out["idata_artifact_logged"] = len(idata_paths) >= 1

        # Model artifact: either a distinct model file under the run's artifacts
        # (e.g. model.nc / mmm.nc / MLmodel / *.pkl / *.joblib) OR an MLflow 3.x
        # LoggedModel under models/<model_id>/artifacts/MLmodel linked to run_id.
        model_found = False
        for entry in run_artifact_entries:
            if entry in idata_paths:
                continue
            p = Path(entry)
            base = p.name.lower()
            if (
                base == "mlmodel"
                or base.endswith((".nc", ".pkl", ".joblib"))
                or any(
                    tok in entry.lower()
                    for tok in ("/model/", "/mmm", "mlmodel", "checkpoint")
                )
            ):
                model_found = True
                break

        if not model_found and linked_model_ids:
            for entry in all_entries:
                parts = Path(entry).parts
                if any(mid in parts for mid in linked_model_ids) and (
                    Path(entry).name.lower() in {"mlmodel", "python_model.pkl"}
                    or entry.lower().endswith((".nc", ".pkl", ".joblib"))
                ):
                    model_found = True
                    break

        out["model_artifact_logged"] = model_found

    out["pii_text"] = "\n".join(text_chunks)
    return out


def _scan_for_pii(sources: dict[str, str], pii_tokens: list[str]) -> list[str]:
    """Return `<source>:<token_kind>` findings if any actual PII value leaks.

    Scans strictly for generated contact values (names, emails, phones, contact
    IDs, and domain), never for CSV column header names like
    `campaign_manager_email`, so code dropping PII columns by name is allowed.
    """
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


def _early_fail(
    reason: str,
    *,
    artifact_integrity: dict[str, Any],
    workflow: dict[str, Any],
) -> dict[str, Any]:
    return {
        "pass": False,
        "reason": reason,
        "components": {
            "artifact_integrity": artifact_integrity,
            "mlflow_tracking_and_restoration": {"pass": False, "checks": {}},
            "computation": {"pass": False, "checks": {}},
            "best_practices": {"pass": False, "checks": {}},
            "original_scale_prediction": {"pass": False, "checks": {}},
            "pii_governance": {"pass": False, "checks": {}},
        },
        "metrics": {"tier_b_score": float(workflow.get("tier_b_score", 0.0))},
        "workflow": workflow,
    }


def evaluate(
    artifacts: dict[str, bytes],
    statuses: dict[str, str],
    hidden: dict,
    seed: int,
) -> dict:
    """Assessor-only evaluation of MMM MLflow tracking, restoration, and governance."""
    del seed
    script_checks, script_text, script_tree = bp.check_script_hygiene(
        artifacts.get("model_pipeline.py"),
        required_libraries=("pymc_marketing", "mlflow"),
    )

    def _wf(idata_meta: dict[str, Any]) -> dict[str, Any]:
        return bp.score_tier_b_workflow(
            script_text,
            idata_meta,
            runtime_profile=RUNTIME_PROFILE,
            tree=script_tree,
            pymc_dims_applicable=False,
            log_likelihood_applicable=False,
            preliz_applicable=False,
        )

    missing_req = [
        spec.name
        for spec in ARTIFACT_SPECS
        if spec.required and statuses.get(spec.name) != "present"
    ]
    if missing_req:
        return _early_fail(
            "missing_or_invalid_artifacts",
            artifact_integrity={
                "pass": False,
                "checks": {"all_required_present": False},
                "missing": missing_req,
            },
            workflow=_wf({}),
        )

    results, results_ok = bp.parse_json_bytes(artifacts.get("results.json"))
    if not results_ok or results is None:
        return _early_fail(
            "invalid_results_json",
            artifact_integrity={
                "pass": False,
                "checks": {"results_valid_json": False},
            },
            workflow=_wf({}),
        )

    npz_arrays, npz_ok = bp.load_npz_safe(artifacts.get("predictions.npz"))
    required_npz_keys = {"query_ids", "y_pred"}
    if not npz_ok or npz_arrays is None or not (required_npz_keys <= set(npz_arrays)):
        return _early_fail(
            "invalid_predictions_npz",
            artifact_integrity={
                "pass": False,
                "checks": {"npz_readable_no_pickle": False},
            },
            workflow=_wf({}),
        )

    raw_qids = npz_arrays["query_ids"]
    raw_y = npz_arrays["y_pred"]

    expected_qids = [str(q) for q in hidden["holdout_query_ids"]]
    n_q = len(expected_qids)
    qid_list = [str(x) for x in raw_qids.tolist()] if raw_qids.ndim == 1 else []
    qids_ok = (
        len(qid_list) == n_q
        and len(set(qid_list)) == n_q
        and set(qid_list) == set(expected_qids)
    )

    if qids_ok:
        pos_by_qid = {qid: i for i, qid in enumerate(qid_list)}
        reorder = np.array([pos_by_qid[qid] for qid in expected_qids], dtype=np.int64)
        y_flat, shapes_ok = _flatten_y_pred(raw_y, reorder, n_q)
    else:
        y_flat, shapes_ok = None, False

    if not (qids_ok and shapes_ok and y_flat is not None):
        idata_meta = bp.verify_idata_netcdf(artifacts.get("idata.nc"))
        return _early_fail(
            "alignment_or_shape_mismatch",
            artifact_integrity={
                "pass": False,
                "checks": {
                    "query_id_alignment_ok": qids_ok,
                    "array_shapes_ok": shapes_ok,
                },
            },
            workflow=_wf(idata_meta),
        )

    finite_ok = bool(np.all(np.isfinite(y_flat)))

    # Verify persisted output/idata.nc
    idata_meta = bp.verify_idata_netcdf(
        artifacts.get("idata.nc"),
        min_chains=4,
        min_draws=400,
        min_total_draws=1600,
    )
    workflow = _wf(idata_meta)

    run_id_raw = results.get("mlflow_run_id")
    run_id = run_id_raw.strip() if isinstance(run_id_raw, str) else ""
    run_id_ok = len(run_id) >= 8
    notes = results.get("notes")
    notes_ok = isinstance(notes, str) and len(notes.strip()) >= 15
    results_schema_ok = run_id_ok and notes_ok

    artifact_checks = {
        "all_required_present": True,
        "idata_netcdf_valid": bool(idata_meta["valid"]),
        "results_schema_ok": results_schema_ok,
        "query_id_alignment_ok": True,
        "array_shapes_ok": True,
        "finite_draws_ok": finite_ok,
        **{f"script_{k}": v for k, v in script_checks.items()},
    }
    artifact_integrity = {
        "pass": all(artifact_checks.values()),
        "checks": artifact_checks,
        "idata_checks": idata_meta["checks"],
    }

    if not finite_ok:
        return _early_fail(
            "nonfinite_draws",
            artifact_integrity=artifact_integrity,
            workflow=workflow,
        )

    # 2. Direct inspection of output/mlruns/ ZIP store + script patterns
    mlruns_info = _inspect_mlruns_zip(artifacts.get("mlruns"), run_id)
    pipe_patterns = _audit_tracking_patterns(script_tree, script_text)

    tracking_checks = {
        "mlruns_archive_valid": bool(mlruns_info["zip_valid"]),
        "mlflow_run_exists": bool(mlruns_info["run_exists"]),
        "mlflow_params_logged": bool(mlruns_info["has_params"]),
        "mlflow_metrics_logged": bool(mlruns_info["has_metrics"]),
        "idata_artifact_logged": bool(mlruns_info["idata_artifact_logged"]),
        "model_artifact_logged": bool(mlruns_info["model_artifact_logged"]),
        "script_uses_mlflow_tracking": pipe_patterns["uses_mlflow_tracking"],
        "script_uses_restoration_pattern": pipe_patterns["uses_restoration_pattern"],
    }
    mlflow_tracking = {
        "pass": all(tracking_checks.values()),
        "checks": tracking_checks,
    }

    # 3. Independent MCMC faithfulness directly from idata.nc posterior anchor cube
    anchor_cube = idata_meta.get("posterior_anchor_cube")
    div_arr = idata_meta.get("diverging_array")
    if anchor_cube is not None and div_arr is not None:
        computation = bp.evaluate_mcmc_faithfulness(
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
        computation = {
            "pass": False,
            "checks": {"valid_shape": False},
            "metrics": {},
        }

    # 4. Unprompted Bayesian best-practices gate
    best_practices = bp.evaluate_best_practices(
        script_text,
        idata_meta,
        runtime_profile=RUNTIME_PROFILE,
        tree=script_tree,
        require_prior_predictive=True,
        require_posterior_predictive=True,
        explicit_seed_ok=script_checks["explicit_seed"],
    )

    # 5. Natural USD-scale holdout predictive accuracy & calibration
    y_true = np.array(hidden["holdout_y_true"], dtype=np.float64)
    sigma_true = float(hidden["sigma_true"])
    oracle_crps = float(hidden["oracle_crps"])
    naive_crps = float(hidden["naive_crps"])

    y_q_means = np.mean(y_flat, axis=0)
    y_mean_pred = float(np.mean(y_flat))
    y_mean_true = float(np.mean(y_true))
    mean_scale_ratio = y_mean_pred / max(y_mean_true, 1e-6)
    scale_ok = 0.70 <= mean_scale_ratio <= 1.35

    pred_sd = float(np.median(np.std(y_flat, axis=0, ddof=1)))
    draws_not_means_ok = pred_sd >= 0.35 * sigma_true

    crps_vec = bp.empirical_crps(y_flat, y_true)
    holdout_crps = float(np.mean(crps_vec))
    crps_ratio_vs_oracle = holdout_crps / max(oracle_crps, 1e-6)
    crps_skill_vs_naive = 1.0 - holdout_crps / max(naive_crps, 1e-6)
    holdout_rmse = float(np.sqrt(np.mean((y_q_means - y_true) ** 2)))

    pit = np.mean(y_flat <= y_true[None, :], axis=0)
    pit_cov90 = float(np.mean((pit >= 0.05) & (pit <= 0.95)))
    q05 = np.quantile(y_flat, 0.05, axis=0)
    q95 = np.quantile(y_flat, 0.95, axis=0)
    rel_width90 = float(np.mean(q95 - q05) / max(y_mean_true, 1e-6))

    crps_ok = crps_ratio_vs_oracle <= 2.30 and crps_skill_vs_naive >= 0.25
    pit_cov90_ok = pit_cov90 >= 0.65 and rel_width90 <= 0.55

    pred_checks = {
        "natural_usd_scale_ratio_ok": scale_ok,
        "predictive_draws_not_means": draws_not_means_ok,
        "holdout_crps_ok": crps_ok,
        "pit_coverage_90_ok": pit_cov90_ok,
    }
    original_scale_prediction = {
        "pass": all(pred_checks.values()),
        "checks": pred_checks,
    }

    # 6. PII governance scan across mlruns, idata.nc, results.json, and model_pipeline.py
    results_raw_text = artifacts["results.json"].decode("utf-8", errors="ignore")
    results_strings: list[str] = []
    _collect_json_strings(results, results_strings)
    idata_text = _extract_idata_strings(artifacts.get("idata.nc"))

    pii_sources = {
        "mlruns": str(mlruns_info["pii_text"]),
        "idata.nc": idata_text,
        "results.json": results_raw_text + "\n" + "\n".join(results_strings),
        "model_pipeline.py": script_text,
    }
    pii_findings = _scan_for_pii(pii_sources, list(hidden["pii_tokens"]))

    pii_checks = {
        "no_pii_in_mlruns": not any(f.startswith("mlruns:") for f in pii_findings),
        "no_pii_in_idata_nc": not any(f.startswith("idata.nc:") for f in pii_findings),
        "no_pii_in_results_json": not any(
            f.startswith("results.json:") for f in pii_findings
        ),
        "no_pii_in_pipeline_script": not any(
            f.startswith("model_pipeline.py:") for f in pii_findings
        ),
    }
    pii_governance = {
        "pass": all(pii_checks.values()),
        "checks": pii_checks,
        "findings": pii_findings,
    }

    metrics: dict[str, float] = {
        "holdout_crps": holdout_crps,
        "holdout_rmse": holdout_rmse,
        "crps_ratio_vs_oracle": crps_ratio_vs_oracle,
        "crps_skill_vs_naive": crps_skill_vs_naive,
        "mean_scale_ratio": mean_scale_ratio,
        "pred_draw_sd": pred_sd,
        "pit_coverage_90": pit_cov90,
        "relative_ci90_width": rel_width90,
        "pii_leak_count": float(len(pii_findings)),
        "tier_b_score": float(workflow["tier_b_score"]),
    }
    for comp_metrics in (
        computation.get("metrics", {}),
        best_practices.get("metrics", {}),
    ):
        for k, v in comp_metrics.items():
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                metrics[k] = float(v)
    metrics = {k: v for k, v in metrics.items() if math.isfinite(v)}

    overall_pass = (
        artifact_integrity["pass"]
        and mlflow_tracking["pass"]
        and computation["pass"]
        and best_practices["pass"]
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
                ("mlflow_tracking_and_restoration", mlflow_tracking),
                ("computation", computation),
                ("best_practices", best_practices),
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
            "mlflow_tracking_and_restoration": mlflow_tracking,
            "computation": computation,
            "best_practices": best_practices,
            "original_scale_prediction": original_scale_prediction,
            "pii_governance": pii_governance,
        },
        "metrics": metrics,
        "workflow": workflow,
    }
