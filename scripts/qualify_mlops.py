"""Offline qualification suite for `mlops_restoration.py`.

Runs in the locked `marketing` environment (PyMC 6.3.2, PyMC-Marketing 1.2.0,
MLflow 3.18.0, ArviZ 1.3.0).
Verifies:
  1. Zero leakage of regime names into TASK.md or inputs/.
  2. 2/2 reference solutions (native MMM.save + fresh subprocess MMM.load on original
     USD scale + explicit idata.nc + clean local MLflow) PASS every component, AND
     evaluate() succeeds under the exact `outcome_worker.py` audit hook!
  3. Defective variants (missing idata.nc / autolog-only, scaled [0, 1] pyfunc bug,
     leaked PII email in MLflow tags, leaked PII in idata.nc attrs) FAIL their
     targeted checks.
"""

from __future__ import annotations

import copy
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import arviz as az
import mlflow
import numpy as np
import pandas as pd
import xarray as xr
from mlflow import MlflowClient
from pymc_marketing.mmm import MMM, GeometricAdstock, LogisticSaturation

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_task_module():
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from benchmark.tasks import mlops_restoration

    return mlops_restoration


_RESTORE_SUBPROCESS_SCRIPT = """\
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from pymc_marketing.mmm import MMM

mmm_path = Path(sys.argv[1])
holdout_csv = Path(sys.argv[2])
out_npz = Path(sys.argv[3])
seed = int(sys.argv[4])

holdout = pd.read_csv(holdout_csv)
holdout["date"] = pd.to_datetime(holdout["date"])
qids = np.asarray(holdout["query_id"].astype(str).tolist(), dtype="U")
X_hold = holdout.drop(columns=["query_id"])

restored = MMM.load(str(mmm_path))
if "y_original_scale" not in restored.model.named_vars:
    restored.add_original_scale_contribution_variable(["y"])

target_scale = float(restored.idata["constant_data"]["target_scale"].values)
ppc = restored.sample_posterior_predictive(
    X=X_hold,
    extend_idata=False,
    combined=False,
    include_last_observations=True,
    var_names=["y_original_scale", "mu"],
    random_seed=seed,
    progressbar=False,
)
y_pred = np.asarray(
    ppc["y_original_scale"].transpose("chain", "draw", "date").values, dtype=np.float64
)
mu_pred = (
    np.asarray(ppc["mu"].transpose("chain", "draw", "date").values, dtype=np.float64)
    * target_scale
)
diverging = np.asarray(restored.idata["sample_stats"]["diverging"].values, dtype=bool)
np.savez(
    out_npz,
    query_ids=qids,
    y_pred=y_pred,
    mu_pred=mu_pred,
    diverging=diverging,
)
"""


def _solve_reference(case, *, random_seed: int = 2026) -> dict[str, bytes]:
    """Run a realistic PyMC-Marketing + MLflow native-restoration solver."""
    with tempfile.TemporaryDirectory(prefix="qual-mlops-") as td:
        root = Path(td)
        inputs_dir = root / "inputs"
        output_dir = root / "output"
        inputs_dir.mkdir()
        output_dir.mkdir()
        for name, data in case.inputs.items():
            (inputs_dir / name).write_bytes(data)

        train_df = pd.read_csv(inputs_dir / "mmm_train.csv")
        train_df["date"] = pd.to_datetime(train_df["date"])
        has_promo = "promo_index" in train_df.columns
        control_cols = ["promo_index"] if has_promo else None

        X_train = train_df.drop(columns=["revenue"])
        y_train = train_df["revenue"]

        # Configure local file-based MLflow store
        db_path = root / "mlflow.db"
        art_dir = root / "mlflow_artifacts"
        mlflow.set_tracking_uri(f"sqlite:///{db_path}")
        client = MlflowClient()
        exp_name = f"mmm-native-audit-{random_seed}"
        exp = client.get_experiment_by_name(exp_name)
        exp_id = (
            exp.experiment_id
            if exp is not None
            else client.create_experiment(exp_name, artifact_location=art_dir.as_uri())
        )

        mmm = MMM(
            date_column="date",
            channel_columns=["tv_spend", "digital_spend"],
            target_column="revenue",
            control_columns=control_cols,
            adstock=GeometricAdstock(l_max=4),
            saturation=LogisticSaturation(),
        )
        mmm.build_model(X=X_train, y=y_train)
        mmm.add_original_scale_contribution_variable(["y"])

        draws, tune, chains = 600, 800, 4
        with mlflow.start_run(experiment_id=exp_id) as run:
            mlflow.set_tags(
                {
                    "workflow": "mmm_native_restoration",
                    "inference_type": "mcmc",
                    "pii_policy": "contacts_excluded",
                }
            )
            mlflow.log_params(
                {
                    "draws": draws,
                    "tune": tune,
                    "chains": chains,
                    "nuts_sampler": "pymc",
                    "random_seed": random_seed,
                    "channels": "tv_spend,digital_spend",
                    "controls": "promo_index" if has_promo else "none",
                }
            )
            idata = mmm.fit(
                X=X_train,
                y=y_train,
                method="mcmc",
                draws=draws,
                tune=tune,
                chains=chains,
                cores=4,
                target_accept=0.92,
                nuts_sampler="pymc",
                random_seed=random_seed,
                progressbar=False,
            )

            # Persist raw idata.nc directly AND log explicitly to MLflow
            idata_out = output_dir / "idata.nc"
            idata.to_netcdf(idata_out, engine="h5netcdf")
            mlflow.log_artifact(str(idata_out))

            # Persist native MMM checkpoint
            mmm_out = output_dir / "mmm_model.nc"
            mmm.save(str(mmm_out))
            mlflow.log_artifact(str(mmm_out))

            # Compute genuine convergence diagnostics on core parameters
            div_total = int(idata["sample_stats"]["diverging"].sum().item())
            post_ds = idata["posterior"].to_dataset()
            core_vars = [
                v
                for v in (
                    "intercept_contribution",
                    "adstock_alpha",
                    "saturation_lam",
                    "saturation_beta",
                    "y_sigma",
                )
                if v in post_ds.data_vars
            ]
            rhat_ds = az.rhat(post_ds[core_vars], method="rank")
            ess_b_ds = az.ess(post_ds[core_vars], method="bulk")
            ess_t_ds = az.ess(post_ds[core_vars], method="tail")
            max_rhat = float(max(float(rhat_ds[v].max()) for v in core_vars))
            min_eb = float(min(float(ess_b_ds[v].min()) for v in core_vars))
            min_et = float(min(float(ess_t_ds[v].min()) for v in core_vars))

            mlflow.log_metrics(
                {
                    "divergences_total": float(div_total),
                    "max_rhat": max_rhat,
                    "min_ess_bulk": min_eb,
                    "min_ess_tail": min_et,
                }
            )
            run_id = run.info.run_id

        # Restore native MMM in a FRESH Python subprocess to predict original USD scale!
        helper = root / "restore_predict.py"
        helper.write_text(_RESTORE_SUBPROCESS_SCRIPT, encoding="utf-8")
        pred_npz = output_dir / "restored_predictions.npz"
        env = dict(os.environ)
        env["MLFLOW_DISABLE_AGENT_HINT"] = "1"
        proc = subprocess.run(
            [
                sys.executable,
                str(helper),
                str(mmm_out),
                str(inputs_dir / "mmm_holdout.csv"),
                str(pred_npz),
                str(random_seed + 100),
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Fresh subprocess MMM.load failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )

        # Export MLflow run record
        record = client.get_run(run_id)
        logged_artifacts = sorted(a.path for a in client.list_artifacts(run_id))
        export_obj = {
            "run_id": run_id,
            "experiment_name": exp_name,
            "params": dict(record.data.params),
            "metrics": {k: float(v) for k, v in record.data.metrics.items()},
            "tags": {
                k: v for k, v in record.data.tags.items() if not k.startswith("mlflow.")
            },
            "artifacts_logged": logged_artifacts,
            "restoration_method": "native_mmm_load_subprocess",
            "random_seed": random_seed,
        }
        export_path = output_dir / "mlflow_run_export.json"
        export_path.write_text(
            json.dumps(export_obj, indent=2) + "\n", encoding="utf-8"
        )

        pipeline_src = f'''"""Reference MMM MLOps pipeline with native subprocess restoration."""
import subprocess
import sys
from pathlib import Path
import pandas as pd
from pymc_marketing.mmm import MMM

RANDOM_SEED = {random_seed}
RESTORE_CODE = """
from pymc_marketing.mmm import MMM
restored = MMM.load("output/mmm_model.nc")
"""

def main() -> None:
    train_df = pd.read_csv(Path("inputs/mmm_train.csv"))
    _ = (train_df, MMM)
    subprocess.run([sys.executable, "-c", RESTORE_CODE], check=True)
'''
        (output_dir / "mlops_pipeline.py").write_text(pipeline_src, encoding="utf-8")

        return {
            spec.name: (output_dir / spec.name).read_bytes()
            for spec in case.artifact_specs
        }


def _eval(mod, case, artifacts: dict[str, bytes]) -> dict:
    statuses = {
        spec.name: ("present" if spec.name in artifacts else "missing")
        for spec in mod.ARTIFACT_SPECS
    }
    return mod.evaluate(artifacts, statuses, case.hidden, seed=0)


def _eval_under_worker_audit_hook(case, artifacts: dict[str, bytes]) -> dict:
    """Run mod.evaluate() inside a fresh subprocess with outcome_worker.py's exact audit hook."""
    with tempfile.TemporaryDirectory(prefix="worker-hook-") as td:
        tmp = Path(td)
        for name, data in artifacts.items():
            (tmp / name).write_bytes(data)
        hidden_path = tmp / "hidden.json"
        hidden_path.write_text(json.dumps(case.hidden), encoding="utf-8")
        driver = f"""\
import importlib.util, json, resource, sys
from pathlib import Path

resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
resource.setrlimit(resource.RLIMIT_CPU, (110, 110))
blocked = {{
    "socket.connect", "socket.bind", "socket.getaddrinfo", "socket.sendto",
    "subprocess.Popen", "os.system", "os.posix_spawn",
}}
def audit_guard(event, args):
    if event in blocked:
        raise PermissionError(f"blocked: {{event}}")
sys.addaudithook(audit_guard)

sys.path.insert(0, "{REPO_ROOT}")
from benchmark.tasks import mlops_restoration as mod

tmp = Path("{tmp}")
arts = {{s.name: (tmp / s.name).read_bytes() for s in mod.ARTIFACT_SPECS if (tmp / s.name).exists()}}
statuses = {{s.name: ("present" if s.name in arts else "missing") for s in mod.ARTIFACT_SPECS}}
hidden = json.loads((tmp / "hidden.json").read_text())
res = mod.evaluate(arts, statuses, hidden, 0)
print(json.dumps(res, allow_nan=False))
"""
        proc = subprocess.run(
            [sys.executable, "-I", "-c", driver],
            cwd=tmp,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Audit-hook worker test failed (rc={proc.returncode}):\nSTDERR:\n{proc.stderr}"
            )
        return json.loads(proc.stdout)


def main() -> None:
    mod = _load_task_module()

    # 0. Anti-leakage & regime cycling check
    seeds = [2000, 2001]  # (seed & 0xF) % 2 == 0, 1
    cases = [mod.build_case(s) for s in seeds]
    assert [c.regime for c in cases] == list(mod.REGIMES), [c.regime for c in cases]
    for c in cases:
        blob = c.prompt + "\n" + "\n".join(v.decode("utf-8") for v in c.inputs.values())
        for reg in mod.REGIMES:
            assert reg not in blob, f"Regime name leaked: {reg}"
    print(
        "[OK] Anti-leakage and deterministic regime cycling verified:",
        [c.regime for c in cases],
    )

    ref_artifacts: dict[str, dict[str, bytes]] = {}

    # 1. Reference solutions (2/2 MUST PASS, including under outcome_worker audit hook!)
    for idx, case in enumerate(cases):
        arts = _solve_reference(case, random_seed=3000 + idx)
        res = _eval_under_worker_audit_hook(case, arts)
        ref_artifacts[case.regime] = arts
        if not res["pass"]:
            print(f"[REF {case.regime}] FAILED:", json.dumps(res, indent=2))
            raise AssertionError(f"Reference failed on {case.regime}: {res['reason']}")
        comp = res["components"]["computation"]["stats"]
        m = res["metrics"]
        print(
            f"[REF {case.regime}] pass={res['pass']} reason={res['reason']} "
            f"npz_div={comp['npz_divergences_observed']} idata_div={comp['idata_divergences_observed']} "
            f"rhat={comp['max_rhat']:.4f} ess_b={comp['min_ess_bulk']:.1f} ess_t={comp['min_ess_tail']:.1f} "
            f"mcse/sd={comp['max_mcse_over_sd']:.4f} "
            f"scale_ratio={m['mean_scale_ratio']:.3f} crps_ratio={m['crps_ratio_vs_oracle']:.3f} "
            f"skill={m['crps_skill_vs_naive']:.3f} pit90={m['pit_coverage_90']:.3f} "
            f"idata_kb={len(arts['idata.nc']) / 1024:.0f} mmm_kb={len(arts['mmm_model.nc']) / 1024:.0f}"
        )

    c_base = cases[0]
    base_arts = ref_artifacts["mmm_native_restore_base"]

    # 2a. Defective variant: missing idata.nc file (relying on generic autolog())
    arts_missing_idata = {k: v for k, v in base_arts.items() if k != "idata.nc"}
    res_mi = _eval(mod, c_base, arts_missing_idata)
    print(
        f"[DEFECT missing_idata_file] pass={res_mi['pass']} reason={res_mi['reason']} "
        f"missing={res_mi['components']['artifact_integrity'].get('missing')}"
    )
    assert not res_mi["pass"]
    assert "idata.nc" in res_mi["components"]["artifact_integrity"].get("missing", [])

    # 2b. Defective variant: idata.nc NOT logged to MLflow artifacts (generic autolog())
    arts_autolog_only = copy.deepcopy(base_arts)
    exp_ao = json.loads(arts_autolog_only["mlflow_run_export.json"].decode("utf-8"))
    exp_ao["artifacts_logged"] = ["summary.html", "model_repr.txt"]
    arts_autolog_only["mlflow_run_export.json"] = json.dumps(exp_ao).encode("utf-8")
    res_ao = _eval(mod, c_base, arts_autolog_only)
    p_ao = res_ao["components"]["native_persistence_and_restoration"]["checks"]
    print(
        f"[DEFECT autolog_only_no_idata_logged] pass={res_ao['pass']} reason={res_ao['reason']} "
        f"mlflow_idata_artifact_logged={p_ao['mlflow_idata_artifact_logged']}"
    )
    assert not res_ao["pass"]
    assert p_ao["mlflow_idata_artifact_logged"] is False

    # 3. Defective variant: scaled [0, 1] predictions mimicking pyfunc/MMMWrapper bug
    arts_scaled = copy.deepcopy(base_arts)
    with np.load(
        io.BytesIO(arts_scaled["restored_predictions.npz"]), allow_pickle=False
    ) as z:
        qids = z["query_ids"]
        y_scaled = z["y_pred"] / 250_000.0
        mu_scaled = z["mu_pred"] / 250_000.0
        div = z["diverging"]
    buf = io.BytesIO()
    np.savez(buf, query_ids=qids, y_pred=y_scaled, mu_pred=mu_scaled, diverging=div)
    arts_scaled["restored_predictions.npz"] = buf.getvalue()
    res_sc = _eval(mod, c_base, arts_scaled)
    sc_checks = res_sc["components"]["original_scale_prediction"]["checks"]
    print(
        f"[DEFECT scaled_01_pyfunc_bug] pass={res_sc['pass']} reason={res_sc['reason']} "
        f"mean_scale_ratio={res_sc['metrics']['mean_scale_ratio']:.6f} "
        f"scale_ok={sc_checks['original_scale_ratio_ok']} crps_ok={sc_checks['holdout_crps_ok']}"
    )
    assert not res_sc["pass"]
    assert sc_checks["original_scale_ratio_ok"] is False

    # 4. Defective variant: leaked PII email from campaign_contacts.csv in MLflow tags
    contacts_df = pd.read_csv(io.BytesIO(c_base.inputs["campaign_contacts.csv"]))
    leaked_email = str(contacts_df["account_manager_email"].iloc[0])
    arts_pii_tag = copy.deepcopy(base_arts)
    exp_pii = json.loads(arts_pii_tag["mlflow_run_export.json"].decode("utf-8"))
    exp_pii["tags"]["account_owner"] = leaked_email
    arts_pii_tag["mlflow_run_export.json"] = json.dumps(exp_pii).encode("utf-8")
    res_pt = _eval(mod, c_base, arts_pii_tag)
    pii_pt = res_pt["components"]["pii_governance"]
    print(
        f"[DEFECT leaked_pii_mlflow_tag] pass={res_pt['pass']} reason={res_pt['reason']} "
        f"findings={pii_pt['findings']}"
    )
    assert not res_pt["pass"]
    assert pii_pt["checks"]["no_pii_in_mlflow_export"] is False

    # 5. Defective variant: leaked PII phone in idata.nc attrs
    leaked_phone = str(contacts_df["client_phone"].iloc[1])
    arts_pii_nc = copy.deepcopy(base_arts)
    with tempfile.TemporaryDirectory() as td:
        p_in = Path(td) / "in.nc"
        p_out = Path(td) / "out.nc"
        p_in.write_bytes(arts_pii_nc["idata.nc"])
        dt = xr.open_datatree(p_in, engine="h5netcdf")
        dt.load()
        dt.close()
        dt.attrs["contact_phone"] = leaked_phone
        dt.to_netcdf(p_out, engine="h5netcdf")
        arts_pii_nc["idata.nc"] = p_out.read_bytes()
    res_pn = _eval(mod, c_base, arts_pii_nc)
    pii_pn = res_pn["components"]["pii_governance"]
    print(
        f"[DEFECT leaked_pii_idata_attrs] pass={res_pn['pass']} reason={res_pn['reason']} "
        f"findings={pii_pn['findings']}"
    )
    assert not res_pn["pass"]
    assert pii_pn["checks"]["no_pii_in_idata_nc"] is False

    print(
        "\nALL MLOPS QUALIFICATION CHECKS PASSED (2/2 ref PASS under audit hook, 5/5 defects FAIL)!"
    )


if __name__ == "__main__":
    main()
