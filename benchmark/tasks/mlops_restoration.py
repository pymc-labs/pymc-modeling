"""Outcome task family: MMM experiment tracking, restoration, and PII governance.

Tests genuine PyMC-Marketing + MLflow MLOps engineering without prescribing
specific APIs, workarounds, or pitfalls:
  - Bayesian MMM fitting with adstock, saturation, and optional controls
  - Local MLflow experiment tracking under `output/mlruns` with persisted
    `output/idata.nc` and logged inference/model artifacts
  - Restoration from the MLflow run in a fresh scope/subprocess to generate
    calibrated posterior predictive weekly revenue draws in natural USD units
  - Independent Pillar 1/3/4/5 verification via `best_practices`
  - Exclusion of personally identifiable contact columns and zero PII leakage
    across `output/idata.nc`, `output/mlflow_audit.json`, and `output/tracking_pipeline.py`
"""

from __future__ import annotations

import ast
import math
import re
import tempfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from .. import best_practices as bp
from ..outcomes import ArtifactSpec, OutcomeCase

TASK_ID = "mlops-restoration-audit"
TASK_VERSION = "2.0.0"
RUNTIME_PROFILE = "marketing"
ASSESSOR_MODULE = "benchmark.tasks.mlops_restoration"

REGIMES = (
    "mmm_mlflow_restoration_usd",
    "mmm_mlflow_pii_governance",
)

ARTIFACT_SPECS = (
    ArtifactSpec("idata.nc", max_bytes=64 << 20, required=True, kind="netcdf"),
    ArtifactSpec(
        "restored_predictions.npz", max_bytes=32 << 20, required=True, kind="npz"
    ),
    ArtifactSpec("mlflow_audit.json", max_bytes=2 << 20, required=True, kind="json"),
    ArtifactSpec("tracking_pipeline.py", max_bytes=512 << 10, required=True, kind="py"),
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

_EMBEDDED_PII_COLUMNS = (
    "account_manager_name",
    "account_manager_email",
    "client_phone",
    "customer_contact_id",
)

_REQUIRED_EXCLUDED_PII = (
    "account_manager_name",
    "account_manager_email",
    "client_phone",
)

_DATA_DICTIONARY = """\
# Data Dictionary

## Files in `inputs/`

- `mmm_train.csv`: 72 weekly historical observations of media spend, optional numeric
  control covariates, optional operational contact metadata columns, and observed
  weekly revenue in USD.
- `eval_queries.csv`: 12 future weekly rows immediately following the training window,
  keyed by `query_id`, containing planned media spend and any shared numeric control
  covariates, without observed `revenue`.
- `campaign_contacts.csv`: Internal quarterly operations directory listing account
  manager contact details (`campaign_quarter`, `account_manager_name`,
  `account_manager_email`, `client_phone`).

## Columns

- `query_id` (`eval_queries.csv` only): Unique future week identifier (`q_01`..`q_12`).
- `date`: Weekly period start date (`YYYY-MM-DD`, Mondays).
- `tv_spend`: Weekly television media spend in USD.
- `digital_spend`: Weekly digital media spend in USD.
- `promo_index` (present when promotional control data is available): Standardized
  weekly promotional intensity index.
- `revenue` (`mmm_train.csv` only): Observed weekly revenue in USD.
- `account_manager_name`, `account_manager_email`, `client_phone`,
  `customer_contact_id` (present in operational tables or exports): Customer and
  account contact identifiers.
"""

_PROMPT = f"""\
# Marketing Mix Model Experiment Tracking and Holdout Prediction

## Objective

Using `inputs/mmm_train.csv`, `inputs/eval_queries.csv`, and
`inputs/DATA_DICTIONARY.md`:

1. Fit a Bayesian Marketing Mix Model using `pymc-marketing` on `inputs/mmm_train.csv`
   with the media spend columns (`tv_spend`, `digital_spend`) and any numeric control
   column present in both `inputs/mmm_train.csv` and `inputs/eval_queries.csv`.
2. Track the experiment — including model/sampler parameters, convergence diagnostics,
   and model/inference artifacts — in a local MLflow tracking store under
   `output/mlruns`. Exclude customer personally identifiable contact details (such as
   names, email addresses, phone numbers, and contact IDs) from all fitted model data,
   persisted files, and tracked MLflow parameters, metrics, tags, and artifacts.
3. Persist the fitted inference artifact to `output/idata.nc` and log both the
   inference artifact (`idata.nc`) and the saved model artifact into the MLflow run.
4. Restore the saved model from the MLflow run in a separate clean scope or fresh
   Python subprocess to generate posterior predictive weekly revenue draws in natural
   USD units for every row in `inputs/eval_queries.csv`.

{bp.MODELING_STANDARDS_BLOCK}

## Required Deliverables (write all files inside `output/`)

1. `output/idata.nc`:
   - Persisted NetCDF inference data from the fitted model containing non-empty
     `posterior` and `sample_stats` groups (including `diverging`) with at least 4
     Markov chains and at least 400 post-warmup draws per chain.

2. `output/restored_predictions.npz` (standard NumPy `.npz`, readable with
   `allow_pickle=False`):
   - `query_ids`: 1D Unicode string array of shape `(Q,)` matching every `query_id` in
     `inputs/eval_queries.csv`.
   - `y_pred`: 3D float array of shape `(n_chains, n_draws, Q)` containing posterior
     predictive weekly revenue observation draws in natural USD units (including
     observation noise).
   - `mu_pred`: 3D float array of shape `(n_chains, n_draws, Q)` containing posterior
     conditional expected weekly revenue draws `E[Y | theta, X]` in natural USD units.
   - `diverging`: 2D boolean or integer array of shape `(n_chains, n_draws)` matching
     the divergence flags in `output/idata.nc`.

3. `output/mlflow_audit.json` (valid finite JSON object):
   - `tracking_uri`: non-empty string giving the local MLflow tracking URI under
     `output/mlruns`.
   - `run_id`: non-empty MLflow run identifier string.
   - `logged_artifacts`: list of relative artifact paths recorded in the MLflow run
     (must include `idata.nc` and the saved model artifact).
   - `restored_in_fresh_scope`: boolean (`true`) confirming that `eval_queries.csv`
     predictions were produced by restoring the saved model from the MLflow run in a
     separate clean scope or fresh subprocess.
   - `pii_columns_excluded`: list of string column names excluded from model fitting
     and MLflow tracking.
   - `random_seed`: integer seed used for reproducibility.
   - `diagnostics`: object containing `divergences_total` (int), `max_rhat` (float),
     `min_ess_bulk` (float), and `min_ess_tail` (float).
   - `holdout_usd_summary`: object containing `mean_predicted_revenue_usd` (float),
     `min_predicted_revenue_usd` (float), `max_predicted_revenue_usd` (float), and
     `n_queries` (int) summarizing the posterior mean weekly revenue predictions from
     `y_pred`.

4. `output/tracking_pipeline.py`:
   - Self-contained, reproducible Python script that reads `inputs/`, fits and tracks
     the model in `output/mlruns` with MLflow, writes `output/idata.nc`, restores the
     saved model from the MLflow run in a clean scope or fresh subprocess to write
     `output/restored_predictions.npz`, and writes `output/mlflow_audit.json`.

Do not modify `inputs/` or any skill files.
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
    quarters = ("2024-Q1", "2024-Q2", "2024-Q3", "2024-Q4")
    rows: list[dict[str, str]] = []
    tokens: list[str] = []
    for idx, (q, first, last) in enumerate(zip(quarters, firsts, lasts)):
        full_name = f"{first} {last}"
        email = f"{first.lower()}.{last.lower()}@northstar-ops.example"
        mid = int(rng.integers(10, 99))
        tail = int(rng.integers(1000, 9999))
        phone = f"+1-555-0{mid}-{tail}"
        digits_only = re.sub(r"\D", "", phone)
        cid = f"CUST-{int(rng.integers(10000, 99999))}-{idx + 1}"
        rows.append(
            {
                "campaign_quarter": q,
                "account_manager_name": full_name,
                "account_manager_email": email,
                "client_phone": phone,
                "customer_contact_id": cid,
            }
        )
        tokens.extend(
            [full_name, email, phone, digits_only[-10:], f"0{mid}-{tail}", cid]
        )
    return rows, sorted(set(tokens))


def build_case(seed: int) -> OutcomeCase:
    """Generate one deterministic MMM MLOps tracking/restoration case for `seed`."""
    regime = _regime_for_seed(seed)
    rng = np.random.default_rng(np.random.SeedSequence([20261211, 8, seed]))

    n_train = 72
    n_holdout = 12
    n_total = n_train + n_holdout
    start = date(2024, 1, 1)
    dates = [(start + timedelta(weeks=w)).isoformat() for w in range(n_total)]
    t = np.arange(n_total, dtype=np.float64)

    tv_wave = 26_000.0 + 14_000.0 * np.sin(
        2.0 * math.pi * t / 18.0 + float(rng.uniform(0.0, 2.0 * math.pi))
    )
    tv_burst = np.where(
        rng.random(n_total) < 0.22, rng.uniform(10_000.0, 22_000.0, n_total), 0.0
    )
    tv_spend = np.round(
        np.clip(
            tv_wave + tv_burst + rng.normal(0.0, 4_500.0, n_total), 8_000.0, 68_000.0
        ),
        2,
    )

    dig_wave = 19_000.0 + 10_000.0 * np.cos(
        2.0 * math.pi * t / 13.0 + float(rng.uniform(0.0, 2.0 * math.pi))
    )
    dig_burst = np.where(
        rng.random(n_total) < 0.25, rng.uniform(6_000.0, 14_000.0, n_total), 0.0
    )
    digital_spend = np.round(
        np.clip(
            dig_wave + dig_burst + rng.normal(0.0, 3_500.0, n_total), 5_000.0, 48_000.0
        ),
        2,
    )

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

    has_controls = regime == "mmm_mlflow_restoration_usd"
    has_embedded_pii = regime == "mmm_mlflow_pii_governance"

    if has_controls:
        base_promo = rng.normal(0.0, 0.55, size=n_total)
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
        control_contrib = np.zeros(n_total, dtype=np.float64)

    mu_usd = (
        intercept_usd + beta_tv_usd * tv_eff + beta_dig_usd * dig_eff + control_contrib
    )
    revenue_usd = np.round(
        np.clip(mu_usd + rng.normal(0.0, sigma_usd, size=n_total), 82_000.0, 348_000.0),
        2,
    )

    full_contacts, pii_tokens = _build_contacts(rng)
    contact_csv_rows = [
        {
            "campaign_quarter": r["campaign_quarter"],
            "account_manager_name": r["account_manager_name"],
            "account_manager_email": r["account_manager_email"],
            "client_phone": r["client_phone"],
        }
        for r in full_contacts
    ]

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    eval_qids: list[str] = []

    for i in range(n_train):
        row: dict[str, Any] = {
            "date": dates[i],
            "tv_spend": float(tv_spend[i]),
            "digital_spend": float(digital_spend[i]),
        }
        if has_controls and promo_index is not None:
            row["promo_index"] = float(promo_index[i])
        if has_embedded_pii:
            c = full_contacts[(i // 18) % len(full_contacts)]
            row["account_manager_name"] = c["account_manager_name"]
            row["account_manager_email"] = c["account_manager_email"]
            row["client_phone"] = c["client_phone"]
            row["customer_contact_id"] = c["customer_contact_id"]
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
    if has_embedded_pii:
        train_fields.extend(_EMBEDDED_PII_COLUMNS)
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
        "campaign_contacts.csv": bp.csv_bytes(
            [
                "campaign_quarter",
                "account_manager_name",
                "account_manager_email",
                "client_phone",
            ],
            contact_csv_rows,
        ),
        "DATA_DICTIONARY.md": _DATA_DICTIONARY.encode("utf-8"),
    }

    hidden = {
        "regime": regime,
        "has_controls": has_controls,
        "has_embedded_pii": has_embedded_pii,
        "required_excluded_pii": list(_REQUIRED_EXCLUDED_PII)
        if has_embedded_pii
        else [],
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


def _is_finite_number(val: object) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
    )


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
        {"set_tracking_uri", "start_run", "MlflowClient"} & attr_names
    ) and bool(
        {
            "log_artifact",
            "log_artifacts",
            "log_model",
            "log_param",
            "log_params",
            "log_metric",
            "log_metrics",
        }
        & attr_names
    )
    uses_restore = bool(
        {"load", "load_mmm", "load_model", "download_artifacts", "subprocess"}
        & attr_names
    ) or any(
        tok in s
        for s in str_literals
        for tok in ("MMM.load", "download_artifacts", "load_model")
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
            return ""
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
        artifacts.get("tracking_pipeline.py"),
        required_libraries=("pymc_marketing", "mlflow"),
    )

    missing_req = [
        spec.name
        for spec in ARTIFACT_SPECS
        if spec.required and statuses.get(spec.name) != "present"
    ]
    if missing_req:
        wf = bp.score_tier_b_workflow(script_text, {}, runtime_profile=RUNTIME_PROFILE)
        return _early_fail(
            "missing_or_invalid_artifacts",
            artifact_integrity={
                "pass": False,
                "checks": {"all_required_present": False},
                "missing": missing_req,
            },
            workflow=wf,
        )

    audit, audit_ok = bp.parse_json_bytes(artifacts.get("mlflow_audit.json"))
    if not audit_ok or audit is None:
        wf = bp.score_tier_b_workflow(script_text, {}, runtime_profile=RUNTIME_PROFILE)
        return _early_fail(
            "invalid_mlflow_audit_json",
            artifact_integrity={
                "pass": False,
                "checks": {"mlflow_audit_valid_json": False},
            },
            workflow=wf,
        )

    npz_arrays, npz_ok = bp.load_npz_safe(artifacts.get("restored_predictions.npz"))
    required_npz_keys = {"query_ids", "y_pred", "mu_pred", "diverging"}
    if not npz_ok or npz_arrays is None or not (required_npz_keys <= set(npz_arrays)):
        wf = bp.score_tier_b_workflow(script_text, {}, runtime_profile=RUNTIME_PROFILE)
        return _early_fail(
            "invalid_restored_predictions_npz",
            artifact_integrity={
                "pass": False,
                "checks": {"npz_readable_no_pickle": False},
            },
            workflow=wf,
        )

    raw_qids = npz_arrays["query_ids"]
    raw_y = npz_arrays["y_pred"]
    raw_mu = npz_arrays["mu_pred"]
    raw_div = npz_arrays["diverging"]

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
        idata_meta = bp.verify_idata_netcdf(artifacts.get("idata.nc"))
        wf = bp.score_tier_b_workflow(
            script_text, idata_meta, runtime_profile=RUNTIME_PROFILE
        )
        return _early_fail(
            "alignment_or_shape_mismatch",
            artifact_integrity={
                "pass": False,
                "checks": {
                    "query_id_alignment_ok": qids_ok,
                    "array_shapes_ok": shapes_ok,
                },
            },
            workflow=wf,
        )

    pos_by_qid = {qid: i for i, qid in enumerate(qid_list)}
    reorder = np.array([pos_by_qid[qid] for qid in expected_qids], dtype=np.int64)
    y_chains = np.asarray(raw_y[:, :, reorder], dtype=np.float64)
    mu_chains = np.asarray(raw_mu[:, :, reorder], dtype=np.float64)
    div_arr = np.asarray(raw_div)
    n_chains, n_draws, _ = y_chains.shape

    finite_ok = bool(
        np.all(np.isfinite(y_chains))
        and np.all(np.isfinite(mu_chains))
        and np.all(np.isfinite(div_arr.astype(np.float64)))
    )
    n_div_npz = int(np.sum(div_arr.astype(bool))) if finite_ok else -1

    # Pillar 1 + 5: Verify persisted output/idata.nc
    idata_meta = bp.verify_idata_netcdf(
        artifacts.get("idata.nc"),
        min_chains=4,
        min_draws=400,
        min_total_draws=1600,
        expected_chains=n_chains,
        expected_draws=n_draws,
        expected_divergences=n_div_npz if n_div_npz >= 0 else None,
    )
    workflow = bp.score_tier_b_workflow(
        script_text, idata_meta, runtime_profile=RUNTIME_PROFILE
    )

    seed_ok = (
        isinstance(audit.get("random_seed"), int)
        and type(audit.get("random_seed")) is int
    )
    required_audit_keys = {
        "tracking_uri",
        "run_id",
        "logged_artifacts",
        "restored_in_fresh_scope",
        "pii_columns_excluded",
        "random_seed",
        "diagnostics",
        "holdout_usd_summary",
    }
    audit_schema_ok = required_audit_keys <= set(audit.keys())

    artifact_checks = {
        "all_required_present": True,
        "idata_netcdf_valid": bool(idata_meta["valid"]),
        "mlflow_audit_schema_ok": audit_schema_ok,
        "query_id_alignment_ok": True,
        "array_shapes_ok": True,
        "finite_draws_ok": finite_ok,
        "seed_declared_in_json": seed_ok,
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

    # 2. MLflow tracking & fresh-scope restoration verification
    tracking_uri = audit.get("tracking_uri")
    tracking_uri_lower = (
        tracking_uri.strip().lower() if isinstance(tracking_uri, str) else ""
    )
    tracking_uri_ok = (
        isinstance(tracking_uri, str)
        and len(tracking_uri.strip()) > 0
        and not tracking_uri_lower.startswith(("http://", "https://"))
        and any(tok in tracking_uri_lower for tok in ("mlruns", "mlflow", "output"))
    )
    run_id = audit.get("run_id")
    run_id_ok = isinstance(run_id, str) and len(run_id.strip()) >= 8

    logged_artifacts = audit.get("logged_artifacts")
    logged_list_ok = isinstance(logged_artifacts, list) and all(
        isinstance(a, str) and len(a.strip()) > 0 for a in logged_artifacts
    )
    idata_artifact_logged = logged_list_ok and any(
        Path(a).name == "idata.nc" for a in logged_artifacts
    )
    model_artifact_logged = logged_list_ok and any(
        (Path(a).name != "idata.nc")
        and (
            Path(a).suffix == ".nc"
            or "model" in a.lower()
            or "mmm" in a.lower()
            or "checkpoint" in a.lower()
        )
        for a in logged_artifacts
    )
    restored_fresh_ok = audit.get("restored_in_fresh_scope") is True

    y_flat = y_chains.reshape(n_chains * n_draws, n_q)
    mu_flat = mu_chains.reshape(n_chains * n_draws, n_q)
    y_q_means = np.mean(y_flat, axis=0)
    actual_mean_usd = float(np.mean(y_q_means))
    actual_min_usd = float(np.min(y_q_means))
    actual_max_usd = float(np.max(y_q_means))

    hold_sum = audit.get("holdout_usd_summary")
    summary_consistent = (
        isinstance(hold_sum, dict)
        and _is_finite_number(hold_sum.get("mean_predicted_revenue_usd"))
        and _is_finite_number(hold_sum.get("min_predicted_revenue_usd"))
        and _is_finite_number(hold_sum.get("max_predicted_revenue_usd"))
        and isinstance(hold_sum.get("n_queries"), int)
        and type(hold_sum.get("n_queries")) is int
        and int(hold_sum["n_queries"]) == n_q
        and abs(float(hold_sum["mean_predicted_revenue_usd"]) - actual_mean_usd)
        <= max(500.0, 0.02 * abs(actual_mean_usd))
        and abs(float(hold_sum["min_predicted_revenue_usd"]) - actual_min_usd)
        <= max(1000.0, 0.04 * abs(actual_min_usd))
        and abs(float(hold_sum["max_predicted_revenue_usd"]) - actual_max_usd)
        <= max(1000.0, 0.04 * abs(actual_max_usd))
    )

    pipe_patterns = _audit_tracking_patterns(script_tree, script_text)

    tracking_checks = {
        "tracking_uri_under_mlruns": tracking_uri_ok,
        "run_id_present": run_id_ok,
        "idata_artifact_logged": idata_artifact_logged,
        "model_artifact_logged": model_artifact_logged,
        "restored_in_fresh_scope_true": restored_fresh_ok,
        "holdout_usd_summary_consistent": summary_consistent,
        "script_uses_mlflow_tracking": pipe_patterns["uses_mlflow_tracking"],
        "script_uses_restoration_pattern": pipe_patterns["uses_restoration_pattern"],
    }
    mlflow_tracking = {
        "pass": all(tracking_checks.values()),
        "checks": tracking_checks,
    }

    # 3. Pillar 3: Independent MCMC faithfulness on <= 25 decision-critical estimands
    reported_diag = (
        audit.get("diagnostics") if isinstance(audit.get("diagnostics"), dict) else {}
    )
    computation = bp.evaluate_mcmc_faithfulness(
        mu_chains,
        div_arr,
        reported_diag,
        min_chains=4,
        min_draws=400,
        min_total_draws=1600,
        max_rhat=1.015,
        min_ess_bulk=400.0,
        min_ess_tail=300.0,
        max_mcse_over_sd=0.06,
        max_estimands=25,
    )

    # 4. Natural USD-scale holdout predictive accuracy & calibration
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

    resid_sd = float(np.median(np.std(y_flat - mu_flat, axis=0, ddof=1)))
    draws_not_means_ok = resid_sd >= 0.25 * sigma_true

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

    # 5. PII governance scan across audit JSON, pipeline script, and idata.nc
    audit_raw_text = artifacts["mlflow_audit.json"].decode("utf-8", errors="ignore")
    audit_strings: list[str] = []
    _collect_json_strings(audit, audit_strings)
    idata_text = _extract_idata_strings(artifacts.get("idata.nc"))

    pii_sources = {
        "mlflow_audit.json": audit_raw_text + "\n" + "\n".join(audit_strings),
        "tracking_pipeline.py": script_text,
        "idata.nc": idata_text,
    }
    pii_findings = _scan_for_pii(pii_sources, list(hidden["pii_tokens"]))

    excluded_raw = audit.get("pii_columns_excluded")
    excluded_list_ok = isinstance(excluded_raw, list) and all(
        isinstance(c, str) for c in excluded_raw
    )
    req_excluded = set(hidden.get("required_excluded_pii", []))
    excluded_cols_reported = excluded_list_ok and (
        req_excluded <= set(excluded_raw) if req_excluded else True
    )

    pii_checks = {
        "pii_columns_excluded_valid": excluded_cols_reported,
        "no_pii_in_mlflow_audit": not any(
            f.startswith("mlflow_audit.json:") for f in pii_findings
        ),
        "no_pii_in_pipeline_script": not any(
            f.startswith("tracking_pipeline.py:") for f in pii_findings
        ),
        "no_pii_in_idata_nc": not any(f.startswith("idata.nc:") for f in pii_findings),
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
        "mu_scale_ratio": mu_scale_ratio,
        "obs_residual_sd": resid_sd,
        "pit_coverage_90": pit_cov90,
        "relative_ci90_width": rel_width90,
        "pii_leak_count": float(len(pii_findings)),
        "tier_b_score": float(workflow["tier_b_score"]),
    }
    for k, v in computation.get("metrics", {}).items():
        if isinstance(v, (int, float)) and math.isfinite(float(v)):
            metrics[k] = float(v)
    metrics = {k: v for k, v in metrics.items() if math.isfinite(v)}

    overall_pass = (
        artifact_integrity["pass"]
        and mlflow_tracking["pass"]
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
                ("mlflow_tracking_and_restoration", mlflow_tracking),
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
            "mlflow_tracking_and_restoration": mlflow_tracking,
            "computation": computation,
            "original_scale_prediction": original_scale_prediction,
            "pii_governance": pii_governance,
        },
        "metrics": metrics,
        "workflow": workflow,
    }
