"""Regenerate and verify MLflow fixture evidence with a *real* MLflow install.

This script is run by a maintainer, never by participants or the scorer, in an
environment that has ``mlflow`` (any build supporting the SQL tracking store),
``sqlalchemy`` and ``alembic``. The benchmark's own code never imports MLflow.

    python benchmark/fixtures/mlflow/generate.py schema
    python benchmark/fixtures/mlflow/generate.py reference
    python benchmark/fixtures/mlflow/generate.py verify [seed ...]

``schema`` asks MLflow to create a fresh SQLite tracking database and dumps its
DDL plus MLflow's own baseline rows to ``schema.sql``. ``reference`` replays the
logical runs of seed 0 through the MLflow client API (create_run, log_batch,
log_artifact, set_terminated) and stores the normalised table rows MLflow wrote
as ``reference.json``; ``tests/test_benchmark_tracking.py`` requires the
hand-seeded store of ``benchmark.tracking`` to reproduce them exactly. ``verify``
opens seeded stores with MLflow itself: it searches runs by numeric metric and
tag filters, downloads artifacts through MLflow and reproduces the reference
answer from the downloaded draws.
"""

import hashlib
import io
import json
import os
import sqlite3
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from benchmark import tracking  # noqa: E402


def _mlflow():
    import mlflow
    from mlflow.entities import Metric, Param, RunTag
    from mlflow.tracking import MlflowClient

    return mlflow, MlflowClient, Metric, Param, RunTag


def schema() -> None:
    mlflow, client_cls, *_ = _mlflow()
    with tempfile.TemporaryDirectory() as tmp:
        mlflow.set_tracking_uri(f"sqlite:///{tmp}/fresh.db")
        client_cls().search_experiments()  # creates and migrates the schema
        conn = sqlite3.connect(f"{tmp}/fresh.db")
        conn.execute(
            "UPDATE experiments SET artifact_location = 'mlartifacts/0' "
            "WHERE experiment_id = 0"
        )
        conn.commit()
        dump = "\n".join(conn.iterdump()) + "\n"
        conn.close()
    (HERE / "schema.sql").write_text(
        f"-- MLflow {mlflow.__version__} fresh SQLite tracking database.\n"
        "-- Written by generate.py schema; do not edit.\n" + dump
    )
    print("schema.sql", mlflow.__version__, len(dump), "bytes")


def _extract(store: bytes, root: Path) -> Path:
    with zipfile.ZipFile(io.BytesIO(store)) as archive:
        archive.extractall(root)
    return root / "tracking_store"


def reference() -> None:
    mlflow, client_cls, Metric, Param, RunTag = _mlflow()
    plan = tracking.build_plan(0)
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        mlflow.set_tracking_uri("sqlite:///real.db")
        client = client_cls()
        experiment = client.create_experiment(
            tracking.EXPERIMENT_NAME, artifact_location="mlartifacts/1"
        )
        assert experiment == "1"
        for run in plan.runs:
            created = client.create_run(
                experiment,
                start_time=run.start_time,
                tags={key: value for key, value in run.tags.items()},
                run_name=run.name,
            )
            run_id = created.info.run_id
            client.log_batch(
                run_id,
                metrics=[
                    Metric(key, value, run.metric_time, 0)
                    for key, value in run.metrics.items()
                ],
                params=[Param(key, value) for key, value in run.params.items()],
            )
            for path, payload in run.artifacts.items():
                local = Path(tmp) / "stage" / path
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(payload)
                folder = str(Path(path).parent)
                client.log_artifact(
                    run_id, str(local), None if folder == "." else folder
                )
            client.set_terminated(run_id, run.status, end_time=run.end_time)
        conn = sqlite3.connect("real.db")
        conn.execute(  # same relocation rewrite as ``schema`` applies to the baseline
            "UPDATE experiments SET artifact_location = 'mlartifacts/0' "
            "WHERE experiment_id = 0"
        )
        conn.commit()
        conn.close()
        rows = tracking.normalized_rows(Path("real.db").read_bytes())
        # Artifact bytes as MLflow serves them back.
        hashes = {}
        for created in client.search_runs([experiment]):
            name = created.info.run_name
            hashes[name] = {}
            for path in plan_paths(plan, name):
                local = mlflow.artifacts.download_artifacts(
                    run_id=created.info.run_id, artifact_path=path, dst_path="dl"
                )
                hashes[name][path] = hashlib.sha256(
                    Path(local).read_bytes()
                ).hexdigest()
    document = {
        "mlflow": mlflow.__version__,
        "seed": 0,
        "tables": rows,
        "artifact_sha256": hashes,
    }
    (HERE / "reference.json").write_text(
        json.dumps(document, indent=1, sort_keys=True) + "\n"
    )
    print("reference.json", len(plan.runs), "runs, MLflow", mlflow.__version__)


def plan_paths(plan, name: str):
    return next(run for run in plan.runs if run.name == name).artifacts


def check_provenance(mlflow, dst: Path) -> None:
    """Logged data-provenance params of every run must match its artifacts."""
    import numpy as np

    runs = mlflow.search_runs(experiment_names=[tracking.EXPERIMENT_NAME])
    assert len(runs) == 9, len(runs)
    for _, row in runs.iterrows():
        got = {}
        for path in ("data/observations.csv", "data/holdout.csv", tracking.ARTIFACT):
            local = mlflow.artifacts.download_artifacts(
                run_id=row["run_id"],
                artifact_path=path,
                dst_path=str(dst / row["run_id"]),
            )
            got[path] = Path(local).read_bytes()
        data = got["data/observations.csv"]
        assert row["params.data_sha256"] == hashlib.sha256(data).hexdigest()
        assert (
            row["params.holdout_sha256"]
            == hashlib.sha256(got["data/holdout.csv"]).hexdigest()
        )
        rows = len(data.decode().splitlines()) - 1
        if row["tags.inference_type"] == "mock":  # prior samples: no training rows
            assert row["params.n_observations"] == "0", row["run_id"]
        else:
            assert row["params.n_observations"] == str(rows), (row["run_id"], rows)
        assert not {"random_seed", "tune", "target_accept"} & {
            key.removeprefix("params.")
            for key in row.index
            if key.startswith("params.")
        }
        with np.load(io.BytesIO(got[tracking.ARTIFACT])) as draws:
            shape = (int(row["params.chains"]), int(row["params.draws"]))
            assert all(draws[k].shape == shape for k in ("alpha", "beta", "sigma"))
            assert row["metrics.retained_draws_total"] == shape[0] * shape[1]


def verify(seeds: list[int]) -> None:
    """Open seeded stores with MLflow and recover the reference answer."""
    import numpy as np

    mlflow, client_cls, *_ = _mlflow()
    home = os.getcwd()
    for seed in seeds:
        case = tracking.TASKS["pymc-mlflow"](seed)
        with tempfile.TemporaryDirectory() as tmp:
            root = _extract(case.inputs["tracking_store.zip"], Path(tmp))
            os.chdir(root)
            mlflow.set_tracking_uri(f"sqlite:///{root}/tracking.db")
            check_provenance(mlflow, Path(tmp) / "provenance")
            frame = mlflow.search_runs(
                experiment_names=[tracking.EXPERIMENT_NAME],
                filter_string=(
                    "tags.run_type = 'reportable' AND tags.inference_type = 'mcmc'"
                    " AND attributes.status = 'FINISHED'"
                    " AND metrics.rhat_max <= 1.01 AND metrics.ess_bulk_min >= 400"
                    " AND metrics.divergences = 0"
                ),
                order_by=["metrics.holdout_mlpd DESC"],
            )
            data_sha = hashlib.sha256(case.inputs["observations.csv"]).hexdigest()
            frame = frame[frame["params.data_sha256"] == data_sha]
            expected = case.answer
            if expected["run_id"] is None:
                assert frame.empty, (seed, frame["run_id"].tolist())
                print(seed, "abstain confirmed through MLflow search")
                os.chdir(home)
                continue
            run_id = frame["run_id"].iloc[0]
            assert run_id == expected["run_id"], (seed, run_id)
            local = Path(
                mlflow.artifacts.download_artifacts(
                    run_id=run_id,
                    artifact_path="inference/posterior.npz",
                    dst_path=str(Path(tmp) / "downloads"),
                )
            )
            digest = hashlib.sha256(local.read_bytes()).hexdigest()
            assert digest == expected["artifact_sha256"], seed
            with np.load(local) as draws:
                alpha, beta, sigma = (
                    draws[k].ravel() for k in ("alpha", "beta", "sigma")
                )
            plan = tracking.build_plan(seed)
            mu = alpha[:, None] + beta[:, None] * np.array(plan.x_new)
            assert np.allclose(mu.mean(axis=0), expected["mean_prediction"], atol=1e-9)
            from math import erfc, sqrt

            tail = np.array(
                [
                    [
                        0.5 * erfc((t - m) / (s * sqrt(2)))
                        for m, t in zip(row, plan.thresholds)
                    ]
                    for row, s in zip(mu, sigma)
                ]
            )
            assert np.allclose(
                tail.mean(axis=0), expected["exceedance_probability"], atol=1e-9
            )
            print(
                seed, "MLflow", mlflow.__version__, "reproduced", run_id[:8], digest[:8]
            )
        os.chdir(home)


if __name__ == "__main__":
    command, *rest = sys.argv[1:] or ["verify"]
    if command == "schema":
        schema()
    elif command == "reference":
        reference()
    elif command == "verify":
        verify([int(s) for s in rest] or [0, 1, 2, 3])
    else:
        raise SystemExit(__doc__)
