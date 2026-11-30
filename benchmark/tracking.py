"""Offline experiment-tracking task for the ``pymc-mlflow`` skill.

The participant receives a real MLflow SQLite tracking store (a zip of
``tracking.db`` plus the file artifact tree) with nine competing runs of one
Gaussian regression and the dataset the report concerns. Exactly one run is
eligible under the disclosed provenance rule (or none: the abstention variant).
The participant must select by provenance and numeric metrics, recover that
run's ``inference/posterior.npz`` artifact, and return the run identity, the
artifact digest and two reproducible predictions computed from its draws.
No claim is made that the posterior draws restore an executable PyMC model.

How the evidence is produced and checked
----------------------------------------
* The controller is standard-library only. Per seed it synthesises data and
  posterior draws with :mod:`random`, writes the draws as genuine ``.npz``
  (zip of ``.npy``) files, and seeds an SQLite database with the schema that
  MLflow itself created (``fixtures/mlflow/schema.sql``, a dump of a fresh
  MLflow 3.16.1 tracking database including its Alembic revision) plus rows for
  the experiment, runs, params, tags, metrics and latest metrics.
* ``fixtures/mlflow/generate.py reference`` replays the identical logical runs
  of seed 0 through the MLflow client API and stores the table rows MLflow
  wrote (``reference.json``). The test-suite requires the seeded rows to be
  identical modulo run ids, user name and absolute path prefixes, so the
  hand-seeded layout is pinned to what MLflow produces, not to this module's
  reading of the schema.
* ``generate.py verify`` (and the ``mlflow``-gated test) opens seeded stores
  with MLflow itself: ``search_runs`` with tag and numeric metric filters,
  ``download_artifacts`` and prediction reproduction from the downloaded file.
  The development run used a disposable ``uv`` environment (Python 3.14,
  ``mlflow`` 3.16.1, sqlalchemy, alembic, numpy) because the repository's Pixi
  environments do not include MLflow. Newer MLflow releases may demand
  ``mlflow db upgrade`` on a copy of the database (stated in the prompt).
* Artifact locations are stored relative to the extracted ``tracking_store``
  directory (MLflow resolves them against the working directory), so the store
  is relocatable. Candidate code is never executed or deserialised by the
  grader: it reads only the submitted JSON.

Synthetic-data disclosure: draws are synthetic Normal approximations of the
least-squares posterior (or deliberately broken variants), not PyMC output.
``rhat_max`` (rank-normalised split R-hat, maximum with the folded variant) and
``ess_bulk_min`` are computed from the stored draws. ``holdout_mlpd`` is the
mean log predictive density of a shared synthetic holdout (``HOLDOUT_N`` rows
drawn from the same data-generating process as the observations but disjoint
from them): for each row the log of the draw-averaged Normal density, averaged
over rows, computed from each run's own saved draws. Every run records the same
``holdout_sha256`` and stores the identical ``data/holdout.csv``, so participants
can recompute it. It is used only to rank runs that already pass the provenance
rule; one synthetic same-process holdout says nothing about generalisation to new
groups, times or real data, and it is not leave-one-out evidence.

Traps for metric-chasing: a ``leaked`` run is fit to the holdout rows themselves
(its data digest therefore differs from the observations), so it scores highest
on ``holdout_mlpd`` yet is ineligible; a mock run's score is honestly poor.

Provenance parameters describe what each run actually did: ``n_observations``
is the number of rows of the data it was fit to (30 for a leaked run, which
trained on the holdout rows; 0 for the mock run, which only samples the prior).
No ``random_seed`` is logged: the synthetic draws come from a string-seeded
generator advanced through rejection retries, so no single integer reproduces
them and a logged one would not be the seed responsible for the artifact. Likewise
no ``tune`` or ``target_accept`` is logged: nothing was tuned or adapted.
"""

import hashlib
import io
import json
import math
import random
import sqlite3
import struct
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from .case import Case, close
from .chainstats import bulk_ess, rank_rhat

EXPERIMENT_NAME = "gaussian-regression-benchmark"
SCHEMA = Path(__file__).with_name("fixtures") / "mlflow" / "schema.sql"
MLFLOW_SCHEMA_VERSION = "3.16.1"
MODEL_SPEC = (
    "alpha ~ Normal(0, 1); beta ~ Normal(0, 1); sigma ~ HalfNormal(1); "
    "y ~ Normal(alpha + beta * x, sigma)"
)
CHAINS, DRAWS, N_OBS, HOLDOUT_N = 4, 250, 40, 30
RHAT_LIMIT, ESS_FLOOR = 1.01, 400.0
ARTIFACT = "inference/posterior.npz"
ANSWER_FIELDS = (
    "run_id",
    "artifact_sha256",
    "mean_prediction",
    "exceedance_probability",
)
EPOCH_MS = 1_796_000_000_000
ZIP_TIME = (2026, 1, 1, 0, 0, 0)

NORMAL_KINDS = (
    "best",
    "second",
    "mock",
    "leaked",
    "nonconverged",
    "slow",
    "divergent",
    "failed",
    "exploratory",
)
# Abstention variant: the two eligible runs become ineligible look-alikes.
ABSTAIN_KINDS = (
    "exploratory",
    "leaked",
    "mock",
    "leaked",
    "nonconverged",
    "slow",
    "divergent",
    "failed",
    "exploratory",
)


@dataclass
class Run:
    name: str
    kind: str
    status: str
    start_time: int
    end_time: int
    metric_time: int
    tags: dict[str, str]
    params: dict[str, str]
    metrics: dict[str, float]
    artifacts: dict[str, bytes]
    run_id: str = ""
    draws: dict = field(default_factory=dict, repr=False)  # assessor-side only


@dataclass
class Plan:
    seed: int
    observations: bytes
    x_new: list[float]
    thresholds: list[float]
    runs: list[Run] = field(default_factory=list)
    answer: dict = field(default_factory=dict)


# --- diagnostics -----------------------------------------------------------


def _mean(values):
    return math.fsum(values) / len(values)


def diagnostics(draws: dict[str, list[list[float]]]) -> tuple[float, float]:
    """Return ``(rhat_max, ess_bulk_min)`` over all parameters."""
    return (
        max(rank_rhat(chains) for chains in draws.values()),
        min(bulk_ess(chains) for chains in draws.values()),
    )


# --- synthetic data and draws ---------------------------------------------


def _csv(xs, ys) -> bytes:
    return ("x,y\n" + "".join(f"{x:.6f},{y:.6f}\n" for x, y in zip(xs, ys))).encode()


def _parse(observations: bytes):
    rows = [line.split(",") for line in observations.decode().splitlines()[1:]]
    return [float(r[0]) for r in rows], [float(r[1]) for r in rows]


def _fit(xs, ys):
    n = len(xs)
    xbar, ybar = _mean(xs), _mean(ys)
    sxx = math.fsum((x - xbar) ** 2 for x in xs)
    beta = math.fsum((x - xbar) * (y - ybar) for x, y in zip(xs, ys)) / sxx
    alpha = ybar - beta * xbar
    resid = [y - alpha - beta * x for x, y in zip(xs, ys)]
    sigma = math.sqrt(math.fsum(r * r for r in resid) / (n - 2))
    return {
        "alpha": alpha,
        "beta": beta,
        "sigma": sigma,
        "se_alpha": sigma * math.sqrt(1 / n + xbar**2 / sxx),
        "se_beta": sigma / math.sqrt(sxx),
    }


def _dataset(rng):
    xs = [round(-1 + 2 * i / (N_OBS - 1), 6) for i in range(N_OBS)]
    alpha, beta, sigma = (
        rng.uniform(-1, 2),
        rng.uniform(0.5, 2.5),
        rng.uniform(0.3, 0.8),
    )
    ys = [round(alpha + beta * x + rng.gauss(0, sigma), 6) for x in xs]
    return xs, ys, (alpha, beta, sigma)


def _holdout(rng, truth):
    """Disjoint rows from the same process; shared by every run's score."""
    alpha, beta, sigma = truth
    xs = sorted(round(rng.uniform(-1, 1), 6) for _ in range(HOLDOUT_N))
    ys = [round(alpha + beta * x + rng.gauss(0, sigma), 6) for x in xs]
    return xs, ys


def _grid(rng, draw):
    return [[draw() for _ in range(DRAWS)] for _ in range(CHAINS)]


def _posterior(rng, fit, shift=0.0, scale=1.0, offsets=(0.0,) * CHAINS, rho=0.0):
    """Normal approximation of the least-squares posterior, optionally broken.

    ``shift`` moves alpha and beta by that many standard errors, ``scale``
    inflates sigma, ``offsets`` displaces each chain (in standard errors) and
    ``rho`` makes every chain an AR(1) process with the same stationary law.
    """
    out = {name: [] for name in ("alpha", "beta", "sigma")}
    for c in range(CHAINS):
        for name in out:
            level, chain = 0.0, []
            for _ in range(DRAWS):
                level = rho * level + math.sqrt(1 - rho * rho) * rng.gauss(0, 1)
                if name == "sigma":
                    chain.append(scale * fit["sigma"] * math.exp(0.07 * level))
                else:
                    centre = fit[name] + (shift + offsets[c]) * fit["se_" + name]
                    chain.append(centre + fit["se_" + name] * level)
            out[name].append(chain)
    return out


def _prior(rng):
    return {
        "alpha": _grid(rng, lambda: rng.gauss(0, 1)),
        "beta": _grid(rng, lambda: rng.gauss(0, 1)),
        "sigma": _grid(rng, lambda: abs(rng.gauss(0, 1)) + 1e-3),
    }


def _npy(values: list[list[float]]) -> bytes:
    header = f"{{'descr': '<f8', 'fortran_order': False, 'shape': ({len(values)}, {len(values[0])}), }}"
    header += " " * (63 - (10 + len(header)) % 64) + "\n"
    flat = [v for row in values for v in row]
    return (
        b"\x93NUMPY\x01\x00"
        + struct.pack("<H", len(header))
        + header.encode()
        + struct.pack(f"<{len(flat)}d", *flat)
    )


def _npz(draws) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        for name in ("alpha", "beta", "sigma"):
            info = zipfile.ZipInfo(f"{name}.npy", ZIP_TIME)
            info.external_attr = 0o644 << 16
            archive.writestr(info, _npy(draws[name]))
    return buffer.getvalue()


def _mlpd(xs, ys, draws):
    """Mean over rows of log(mean over draws of the Normal density)."""
    a, b, s = (
        [v for chain in draws[k] for v in chain] for k in ("alpha", "beta", "sigma")
    )
    total = 0.0
    for x, y in zip(xs, ys):
        logs = [
            -0.5 * ((y - ai - bi * x) / si) ** 2
            - math.log(si)
            - 0.5 * math.log(2 * math.pi)
            for ai, bi, si in zip(a, b, s)
        ]
        top = max(logs)
        total += top + math.log(_mean([math.exp(v - top) for v in logs]))
    return total / len(xs)


# --- predictions and selection ---------------------------------------------


def predict(draws, x_new, thresholds):
    """Mean of alpha + beta x and mean analytic Normal tail P(y_new > threshold)."""
    a, b, s = (
        [v for chain in draws[k] for v in chain] for k in ("alpha", "beta", "sigma")
    )
    mean, tail = [], []
    for x, threshold in zip(x_new, thresholds):
        mus = [ai + bi * x for ai, bi in zip(a, b)]
        mean.append(math.fsum(mus) / len(mus))
        tail.append(
            math.fsum(
                0.5 * math.erfc((threshold - m) / (si * math.sqrt(2)))
                for m, si in zip(mus, s)
            )
            / len(mus)
        )
    return mean, tail


def _read_npz(payload: bytes):
    draws = {}
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for name in ("alpha", "beta", "sigma"):
            raw = archive.read(f"{name}.npy")
            start = 10 + struct.unpack("<H", raw[8:10])[0]
            flat = struct.unpack(f"<{(len(raw) - start) // 8}d", raw[start:])
            draws[name] = [
                list(flat[i : i + DRAWS]) for i in range(0, len(flat), DRAWS)
            ]
    return draws


def is_eligible(run: Run, data_sha256: str) -> bool:
    """The provenance rule disclosed in the prompt."""
    m = run.metrics
    return (
        run.tags.get("run_type") == "reportable"
        and run.tags.get("inference_type") == "mcmc"
        and run.status == "FINISHED"
        and run.params.get("data_sha256") == data_sha256
        and {"rhat_max", "ess_bulk_min", "divergences", "holdout_mlpd"} <= m.keys()
        and m["rhat_max"] <= RHAT_LIMIT
        and m["ess_bulk_min"] >= ESS_FLOOR
        and m["divergences"] == 0
    )


def _run_id(seed, index):
    return hashlib.sha256(
        f"pymc-mlflow-tracking/{seed}/run/{index}".encode()
    ).hexdigest()[:32]


def build_plan(seed: int) -> Plan:
    rng = random.Random(f"pymc-mlflow-tracking/{seed}")
    xs, ys, truth = _dataset(rng)
    observations = _csv(xs, ys)
    data_sha = hashlib.sha256(observations).hexdigest()
    fit = _fit(*_parse(observations))
    hold_xs, hold_ys = _holdout(rng, truth)
    holdout = _csv(hold_xs, hold_ys)
    holdout_sha = hashlib.sha256(holdout).hexdigest()
    hold_xs, hold_ys = _parse(holdout)
    abstain = seed % 4 == 3
    x_new = sorted(round(rng.uniform(-1.4, 1.4), 3) for _ in range(3))
    thresholds = [
        round(fit["alpha"] + fit["beta"] * x + rng.uniform(0.0, 1.2) * fit["sigma"], 3)
        for x in x_new
    ]
    kinds = list(ABSTAIN_KINDS if abstain else NORMAL_KINDS)
    # Run order is by start time; keep a decoy newest so recency is no shortcut.
    while True:
        rng.shuffle(kinds)
        if kinds[-1] in ("mock", "exploratory"):
            break
    # The holdout fit a leaked run memorises: its own least-squares optimum,
    # sigma at the maximum-likelihood value and a spread 20x too small.
    leak = _fit(hold_xs, hold_ys)
    leak["sigma"] *= math.sqrt((HOLDOUT_N - 2) / HOLDOUT_N)
    leak["se_alpha"] *= 0.05
    leak["se_beta"] *= 0.05

    def realise(kind, sub, make):
        for _ in range(200):
            draws = make(sub)
            rhat, ess = diagnostics(draws)
            if (rhat <= RHAT_LIMIT and ess >= ESS_FLOOR) == (
                kind not in ("nonconverged", "slow")
            ):
                return draws, rhat, ess
        raise RuntimeError(f"seed {seed}: could not realise a {kind} run")

    makers = {
        "best": lambda sub: _posterior(sub, fit),
        "exploratory": lambda sub: _posterior(sub, fit),
        "divergent": lambda sub: _posterior(sub, fit),
        "failed": lambda sub: _posterior(sub, fit),
        "mock": _prior,
        "nonconverged": lambda sub: _posterior(
            sub, fit, offsets=(-2.0, -0.7, 0.7, 2.0)
        ),
        "slow": lambda sub: _posterior(sub, fit, rho=0.97),
        "leaked": lambda sub: _posterior(sub, leak),
    }
    pending = {}
    best_score = None
    # "best" first: "second" must be clearly worse than it on the shared holdout.
    for index, kind in sorted(enumerate(kinds), key=lambda p: p[1] != "best"):
        sub = random.Random(f"pymc-mlflow-tracking/{seed}/{index}/{kind}")
        if kind == "second":
            for shift in (3.0, 4.5, 6.0, 8.0, 11.0):
                draws, rhat, ess = realise(
                    kind, sub, lambda r: _posterior(r, fit, shift=shift, scale=1.15)
                )
                if _mlpd(hold_xs, hold_ys, draws) <= best_score - 0.1:
                    break
            else:
                raise RuntimeError(f"seed {seed}: second run not clearly worse")
        else:
            draws, rhat, ess = realise(kind, sub, makers[kind])
        score = _mlpd(hold_xs, hold_ys, draws)
        if kind == "best":
            best_score = score
        metrics = {
            "retained_draws_total": float(CHAINS * DRAWS),
            "divergences": float(sub.randint(7, 40) if kind == "divergent" else 0),
            "rhat_max": rhat,
            "ess_bulk_min": ess,
            "holdout_mlpd": score,
            "sampling_seconds": round(sub.uniform(9, 40), 3),
        }
        data_bytes = holdout if kind == "leaked" else observations
        pending[index] = (index, kind, sub, draws, data_bytes, metrics)
    if best_score is not None:
        for _, kind, _, _, _, metrics in pending.values():
            if kind == "leaked" and metrics["holdout_mlpd"] <= best_score:
                raise RuntimeError(f"seed {seed}: leaked run does not beat best")
    pending = [pending[i] for i in sorted(pending)]

    runs: list[Run] = []
    base = EPOCH_MS + rng.randrange(0, 10**7)
    cursor = base
    for index, kind, sub, draws, data_bytes, metrics in pending:
        if kind == "failed":
            for key in ("rhat_max", "ess_bulk_min", "divergences", "holdout_mlpd"):
                del metrics[key]
        cursor += sub.randrange(600_000, 3_000_000)
        duration = int(metrics["sampling_seconds"] * 1000) + 700
        runs.append(
            Run(
                name=f"gaussian-fit-{hashlib.sha256(f'{seed}/{index}'.encode()).hexdigest()[:6]}",
                kind=kind,
                status="FAILED" if kind == "failed" else "FINISHED",
                start_time=cursor,
                end_time=cursor + duration + 900,
                metric_time=cursor + duration,
                tags={
                    "mlflow.user": "benchmark",
                    "mlflow.source.name": "fit_gaussian_regression.py",
                    "mlflow.source.type": "LOCAL",
                    "mlflow.runName": "",  # set below once the name is known
                    "run_type": "exploratory"
                    if kind == "exploratory"
                    else "reportable",
                    "inference_type": "mock" if kind == "mock" else "mcmc",
                    "model_family": "gaussian_regression",
                    "evaluation_target": "exchangeable_row",
                    "diagnostics_status": "nonfinite"
                    if kind == "failed"
                    else "recorded",
                },
                params={
                    "chains": str(CHAINS),
                    "draws": str(DRAWS),
                    "nuts_sampler": "mock" if kind == "mock" else "synthetic",
                    "n_observations": str(
                        0 if kind == "mock" else len(_parse(data_bytes)[0])
                    ),
                    "data_sha256": hashlib.sha256(data_bytes).hexdigest(),
                    "holdout_sha256": holdout_sha,
                    "model_spec": MODEL_SPEC,
                    "producer": "benchmark.tracking synthetic draws; not a PyMC fit",
                },
                metrics=metrics,
                artifacts={
                    ARTIFACT: _npz(draws),
                    "data/observations.csv": data_bytes,
                    "data/holdout.csv": holdout,
                },
                run_id=_run_id(seed, index),
                draws=draws,
            )
        )
        runs[-1].tags["mlflow.runName"] = runs[-1].name
    eligible = [r for r in runs if is_eligible(r, data_sha)]
    assert len(eligible) == (0 if abstain else 2), (seed, len(eligible))
    if eligible:
        chosen = max(eligible, key=lambda r: r.metrics["holdout_mlpd"])
        mean, tail = predict(chosen.draws, x_new, thresholds)
        answer = {
            "run_id": chosen.run_id,
            "artifact_sha256": hashlib.sha256(chosen.artifacts[ARTIFACT]).hexdigest(),
            "mean_prediction": mean,
            "exceedance_probability": tail,
        }
    else:
        answer = dict.fromkeys(ANSWER_FIELDS)
    return Plan(seed, observations, x_new, thresholds, runs, answer)


# --- the MLflow SQLite store -----------------------------------------------

_RUN_COLUMNS = (
    "run_uuid, name, source_type, source_name, entry_point_name, user_id, status, "
    "start_time, end_time, source_version, lifecycle_stage, artifact_uri, "
    "experiment_id, deleted_time"
)


def _database(plan: Plan) -> bytes:
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA page_size = 1024")
    conn.executescript(SCHEMA.read_text())
    first = plan.runs[0].start_time - 60_000
    conn.execute(
        "INSERT INTO experiments VALUES (1, ?, 'mlartifacts/1', 'active', ?, ?, 'default')",
        (EXPERIMENT_NAME, first, plan.runs[-1].end_time),
    )
    for run in plan.runs:
        conn.execute(
            f"INSERT INTO runs ({_RUN_COLUMNS}) VALUES (?, ?, 'UNKNOWN', '', '', "
            "'benchmark', ?, ?, ?, '', 'active', ?, 1, NULL)",
            (
                run.run_id,
                run.name,
                run.status,
                run.start_time,
                run.end_time,
                f"mlartifacts/1/{run.run_id}/artifacts",
            ),
        )
        conn.executemany(
            "INSERT INTO params (key, value, run_uuid) VALUES (?, ?, ?)",
            [(k, v, run.run_id) for k, v in run.params.items()],
        )
        conn.executemany(
            "INSERT INTO tags (key, value, run_uuid) VALUES (?, ?, ?)",
            [(k, v, run.run_id) for k, v in run.tags.items()],
        )
        for key, value in run.metrics.items():
            conn.execute(
                "INSERT INTO metrics (key, value, timestamp, run_uuid, step, is_nan) "
                "VALUES (?, ?, ?, ?, 0, 0)",
                (key, value, run.metric_time, run.run_id),
            )
            conn.execute(
                "INSERT INTO latest_metrics (key, value, timestamp, step, is_nan, run_uuid) "
                "VALUES (?, ?, ?, 0, 0, ?)",
                (key, value, run.metric_time, run.run_id),
            )
    conn.commit()
    payload = conn.serialize()
    conn.close()
    return payload


def _archive(plan: Plan) -> bytes:
    entries = {"tracking_store/tracking.db": _database(plan)}
    for run in plan.runs:
        for path, payload in run.artifacts.items():
            entries[f"tracking_store/mlartifacts/1/{run.run_id}/artifacts/{path}"] = (
                payload
            )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, payload in sorted(entries.items()):
            info = zipfile.ZipInfo(name, ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, payload, compresslevel=9)
    return buffer.getvalue()


def normalized_rows(db: bytes) -> dict:
    """Table contents independent of run ids and absolute path prefixes."""
    conn = sqlite3.connect(":memory:")
    conn.deserialize(db)
    names = dict(conn.execute("SELECT run_uuid, name FROM runs"))

    def tidy(value):
        if isinstance(value, str):
            for run_id, name in names.items():
                value = value.replace(run_id, name)
            if "mlartifacts/" in value:
                value = value[value.index("mlartifacts/") :]
        return value

    def rows(sql):
        return sorted(
            [[tidy(v) for v in row] for row in conn.execute(sql)],
            key=lambda row: json.dumps(row, sort_keys=True),
        )

    tables = {
        "experiments": rows(
            "SELECT experiment_id, name, artifact_location, lifecycle_stage, workspace "
            "FROM experiments"
        ),
        "runs": rows(
            "SELECT name, source_type, source_name, entry_point_name, user_id, status, start_time, "
            "end_time, source_version, lifecycle_stage, artifact_uri, experiment_id, "
            "deleted_time FROM runs"
        ),
        "params": rows("SELECT run_uuid, key, value FROM params"),
        "tags": rows("SELECT run_uuid, key, value FROM tags"),
        "metrics": rows(
            "SELECT run_uuid, key, value, timestamp, step, is_nan FROM metrics"
        ),
        "latest_metrics": rows(
            "SELECT run_uuid, key, value, timestamp, step, is_nan FROM latest_metrics"
        ),
        "alembic_version": rows("SELECT version_num FROM alembic_version"),
    }
    conn.close()
    return tables


def fixture_identity() -> dict:
    """Pinned identity of the schema fixture the stores are seeded from."""
    return {
        "mlflow_schema_version": MLFLOW_SCHEMA_VERSION,
        "schema_sql_sha256": hashlib.sha256(SCHEMA.read_bytes()).hexdigest(),
    }


# --- task ------------------------------------------------------------------


def _grade(expected: dict):
    def grade(actual) -> bool:
        if not isinstance(actual, dict) or not set(ANSWER_FIELDS) <= actual.keys():
            return False
        return close({k: actual[k] for k in ANSWER_FIELDS}, expected, atol=1e-6)

    return grade


def _prompt(plan: Plan) -> str:
    pairs = "\n".join(
        f"  x = {x:g}, threshold = {t:g}" for x, t in zip(plan.x_new, plan.thresholds)
    )
    return f"""\
An offline MLflow tracking store holds nine runs of one Gaussian regression fit.
Choose the run that qualifies under the provenance rule below, recover its saved
posterior draws through the store, and report that run's identity and two
predictions computed from those draws. No network, MLflow server or model
restoration is involved.

Inputs (current directory):
- tracking_store.zip: unzip it; it contains the directory tracking_store/ with an
  MLflow SQLite backend (tracking.db, schema written by MLflow {MLFLOW_SCHEMA_VERSION}) and the file
  artifact tree mlartifacts/. Artifact locations are relative to
  tracking_store/, so run tools with that directory as the working directory.
  Use `sqlite:///tracking.db` as the tracking URI of experiment
  "{EXPERIMENT_NAME}", or read the SQLite tables and files directly. If your
  MLflow is newer and reports an out-of-date schema, run `mlflow db upgrade` on
  a copy only.
- observations.csv: the dataset (columns x, y) the report concerns.

Eligibility (all required): run tag run_type = 'reportable'; run tag
inference_type = 'mcmc'; run status FINISHED; run parameter data_sha256 equals the
hex SHA-256 of the bytes of observations.csv; metrics present with rhat_max <= {RHAT_LIMIT},
ess_bulk_min >= {ESS_FLOOR:g} and divergences = 0. Among eligible runs choose the
highest holdout_mlpd. Recency, run name, sampler speed and metrics of ineligible
runs are irrelevant. A missing metric is not zero. If no run is eligible, do not
guess: abstain.

holdout_mlpd is the mean log predictive density of a shared synthetic holdout of
{HOLDOUT_N} rows disjoint from observations.csv, drawn from the same process: for each
holdout row, the log of the draw-averaged Normal density, averaged over rows. Every
run recorded the same holdout (param holdout_sha256 = SHA-256 of its artifact
data/holdout.csv). It only ranks runs that pass the rule above; it is not
leave-one-out evidence and does not show generalisation beyond this synthetic process.

Artifact: the chosen run's artifact inference/posterior.npz (NumPy .npz with
arrays alpha, beta, sigma, each shaped (chain, draw) = ({CHAINS}, {DRAWS})). Use all
{CHAINS * DRAWS} retained draws without thinning. Download it through MLflow or read it from
the artifact tree; its identity is the lowercase hex SHA-256 of the file's bytes as stored.

Predictions use the model y_new ~ Normal(alpha + beta * x, sigma) with the saved draws
(this is a calculation from draws, not restoration of an executable PyMC model).
For each of these (x, threshold) pairs, in this order:
{pairs}
report the average over all draws of (a) alpha + beta * x and (b) P(y_new > threshold),
the analytic Normal tail probability for each draw's (alpha, beta, sigma) at that x.
Response units are those of y.

Write answer.json (a JSON object) with fields:
- run_id: string, the 32-character MLflow run id of the chosen run
- artifact_sha256: string, 64 lowercase hex characters
- mean_prediction: list of 3 numbers, absolute tolerance 1e-6 (give at least 6 decimals)
- exceedance_probability: list of 3 probabilities in [0, 1], same tolerance
If no run is eligible, set all four fields to null. Other fields are ignored.
"""


def task(seed: int) -> Case:
    plan = build_plan(seed)
    return Case(
        prompt=_prompt(plan),
        inputs={
            "tracking_store.zip": _archive(plan),
            "observations.csv": plan.observations,
        },
        answer=plan.answer,
        grade=_grade(plan.answer),
    )


TASKS = {"pymc-mlflow": task}
