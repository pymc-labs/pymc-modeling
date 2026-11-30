"""Consumer-facing checks of the pymc-mlflow benchmark task.

Each test reads only what a participant receives (prompt, input bytes) and then
solves the task the way a consumer would: unzip the store, query the SQLite
backend with SQL, load the ``.npz`` with NumPy, compute with SciPy. The grader is
exercised with correct answers and with plausible, consequential wrong ones.
The MLflow-gated tests open the store with MLflow itself and are skipped when it
is not installed (the repository Pixi environments do not ship it).
"""

import hashlib
import importlib.util
import io
import json
import re
import sqlite3
import zipfile
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

from benchmark import tracking
from benchmark.case import Case

FIXTURES = Path(tracking.__file__).parent / "fixtures" / "mlflow"
NORMAL_SEEDS = (0, 1, 2, 4, 5, 6)
ABSTAIN_SEEDS = (3, 7)
SEEDS = NORMAL_SEEDS + ABSTAIN_SEEDS
WORDS = ("answer", "kind", "best", "second", "nonconverged", "divergent")


@cache
def case_for(seed: int) -> Case:
    return tracking.TASKS["pymc-mlflow"](seed)


@cache
def plan_for(seed: int):
    return tracking.build_plan(seed)


class Store:
    """A participant-side view: the unpacked bundle and its SQLite backend."""

    def __init__(self, case: Case):
        self.archive = zipfile.ZipFile(io.BytesIO(case.inputs["tracking_store.zip"]))
        self.observations = case.inputs["observations.csv"]
        self.db = sqlite3.connect(":memory:")
        self.db.deserialize(self.archive.read("tracking_store/tracking.db"))

    def artifact(self, run_id: str, path: str) -> bytes:
        return self.archive.read(
            f"tracking_store/mlartifacts/1/{run_id}/artifacts/{path}"
        )

    def runs(self):
        return self.db.execute("SELECT run_uuid, name, status FROM runs").fetchall()

    def eligible(self):
        """Independent SQL implementation of the prompt's eligibility rule."""
        data_sha = hashlib.sha256(self.observations).hexdigest()
        return self.db.execute(
            """
            SELECT r.run_uuid FROM runs r
            WHERE r.status = 'FINISHED'
              AND EXISTS (SELECT 1 FROM tags t WHERE t.run_uuid = r.run_uuid
                          AND t.key = 'run_type' AND t.value = 'reportable')
              AND EXISTS (SELECT 1 FROM tags t WHERE t.run_uuid = r.run_uuid
                          AND t.key = 'inference_type' AND t.value = 'mcmc')
              AND EXISTS (SELECT 1 FROM params p WHERE p.run_uuid = r.run_uuid
                          AND p.key = 'data_sha256' AND p.value = ?)
              AND EXISTS (SELECT 1 FROM latest_metrics m WHERE m.run_uuid = r.run_uuid
                          AND m.key = 'rhat_max' AND m.value <= 1.01)
              AND EXISTS (SELECT 1 FROM latest_metrics m WHERE m.run_uuid = r.run_uuid
                          AND m.key = 'ess_bulk_min' AND m.value >= 400)
              AND EXISTS (SELECT 1 FROM latest_metrics m WHERE m.run_uuid = r.run_uuid
                          AND m.key = 'divergences' AND m.value = 0)
            ORDER BY (SELECT value FROM latest_metrics m
                      WHERE m.run_uuid = r.run_uuid AND m.key = 'holdout_mlpd') DESC
            """,
            (data_sha,),
        ).fetchall()


def draws_from(payload: bytes):
    with np.load(io.BytesIO(payload)) as arrays:
        return {k: arrays[k] for k in ("alpha", "beta", "sigma")}


def requested(prompt: str):
    pairs = re.findall(r"x = ([-\d.e+]+), threshold = ([-\d.e+]+)", prompt)
    return [float(x) for x, _ in pairs], [float(t) for _, t in pairs]


def predictions(draws, xs, thresholds):
    a, b, s = (draws[k].ravel()[:, None] for k in ("alpha", "beta", "sigma"))
    x = np.array(xs)[None, :]
    mu = a + b * x
    return (
        mu.mean(axis=0).tolist(),
        norm.sf((np.array(thresholds)[None, :] - mu) / s).mean(axis=0).tolist(),
    )


def solve(case: Case, run_id: str | None = None, **override):
    """What a correct consumer submits (or a consumer who picked ``run_id``)."""
    store = Store(case)
    xs, thresholds = requested(case.prompt)
    if run_id is None:
        eligible = store.eligible()
        if not eligible:
            return dict.fromkeys(tracking.ANSWER_FIELDS) | override
        run_id = eligible[0][0]
    payload = store.artifact(run_id, tracking.ARTIFACT)
    mean, tail = predictions(draws_from(payload), xs, thresholds)
    return {
        "run_id": run_id,
        "artifact_sha256": hashlib.sha256(payload).hexdigest(),
        "mean_prediction": mean,
        "exceedance_probability": tail,
    } | override


# --- contract and reproducibility -------------------------------------------


def test_task_is_registered_under_the_canonical_skill():
    assert set(tracking.TASKS) == {"pymc-mlflow"}
    case = case_for(0)
    assert isinstance(case, Case)
    assert set(case.inputs) == {"tracking_store.zip", "observations.csv"}


@pytest.mark.parametrize("seed", SEEDS)
def test_prompt_states_inputs_fields_precision_and_abstention(seed):
    prompt = case_for(seed).prompt
    for needle in (
        "tracking_store.zip",
        "observations.csv",
        "answer.json",
        "run_id",
        "artifact_sha256",
        "mean_prediction",
        "exceedance_probability",
        "inference/posterior.npz",
        "1e-6",
        "threshold",
        "null",
        "abstain",
        "run_type",
        "inference_type",
        "data_sha256",
        "rhat_max",
        "ess_bulk_min",
        "divergences",
        "holdout_mlpd",
        "holdout_sha256",
        "leave-one-out",
    ):
        assert needle in prompt
    xs, thresholds = requested(prompt)
    assert len(xs) == len(thresholds) == 3 and np.isfinite(thresholds).all()


def test_seed_reproduces_bytes_and_seeds_vary_the_evidence():
    again = tracking.task(2)
    base = case_for(2)
    assert again.prompt == base.prompt
    assert again.inputs == base.inputs
    assert again.answer == base.answer
    assert case_for(1).answer != base.answer
    assert case_for(1).inputs["observations.csv"] != base.inputs["observations.csv"]
    assert (
        tracking.fixture_identity()["schema_sql_sha256"]
        == hashlib.sha256((FIXTURES / "schema.sql").read_bytes()).hexdigest()
    )


def test_participant_bundle_has_no_assessor_labels():
    for seed in SEEDS:
        store = Store(case_for(seed))
        text = " ".join(
            str(value)
            for sql in (
                "SELECT name FROM runs",
                "SELECT key, value FROM params",
                "SELECT key, value FROM tags",
            )
            for row in store.db.execute(sql)
            for value in row
        ).lower()
        for word in WORDS:
            assert word not in text
        assert b"answer" not in case_for(seed).inputs["observations.csv"]


# --- the evidence is a real, readable tracking store --------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_store_artifacts_are_loadable_and_consistent_with_logged_metrics(seed):
    store = Store(case_for(seed))
    assert store.db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    assert len(store.runs()) == 9
    data_hashes = set()
    for run_id, name, status in store.runs():
        draws = draws_from(store.artifact(run_id, tracking.ARTIFACT))
        for array in draws.values():
            assert array.shape == (4, 250) and array.dtype == np.float64
            assert np.isfinite(array).all()
        assert (draws["sigma"] > 0).all()
        copy = store.artifact(run_id, "data/observations.csv")
        (logged,) = store.db.execute(
            "SELECT value FROM params WHERE run_uuid = ? AND key = 'data_sha256'",
            (run_id,),
        ).fetchone()
        assert hashlib.sha256(copy).hexdigest() == logged
        data_hashes.add(logged)
        metrics = dict(
            store.db.execute(
                "SELECT key, value FROM latest_metrics WHERE run_uuid = ?", (run_id,)
            ).fetchall()
        )
        if status == "FAILED":  # killed before diagnostics: nothing logged as zero
            assert not {"rhat_max", "ess_bulk_min", "divergences"} & metrics.keys()
            continue
        rhat, ess = tracking.diagnostics({k: v.tolist() for k, v in draws.items()})
        assert metrics["rhat_max"] == pytest.approx(rhat, rel=1e-12)
        assert metrics["ess_bulk_min"] == pytest.approx(ess, rel=1e-12)
        assert metrics["retained_draws_total"] == 1000
    assert (
        hashlib.sha256(case_for(seed).inputs["observations.csv"]).hexdigest()
        in data_hashes
    )
    assert len(data_hashes) == 2  # the leaked runs were fit to different rows


@pytest.mark.parametrize("seed", SEEDS)
def test_logged_fit_provenance_matches_the_artifacts_each_run_stored(seed):
    store = Store(case_for(seed))
    observed_rows = len(store.observations.decode().splitlines()) - 1
    assert observed_rows == 40
    seen = {"leaked": 0, "mock": 0, "fit": 0}
    for run_id, _, _ in store.runs():
        params = dict(
            store.db.execute(
                "SELECT key, value FROM params WHERE run_uuid = ?", (run_id,)
            ).fetchall()
        )
        (inference,) = store.db.execute(
            "SELECT value FROM tags WHERE run_uuid = ? AND key = 'inference_type'",
            (run_id,),
        ).fetchone()
        trained = store.artifact(run_id, "data/observations.csv")
        holdout = store.artifact(run_id, "data/holdout.csv")
        stored_rows = len(trained.decode().splitlines()) - 1
        assert hashlib.sha256(holdout).hexdigest() == params["holdout_sha256"]
        assert len(holdout.decode().splitlines()) - 1 == 30
        if inference == "mock":  # prior samples: no row trained the draws
            assert params["n_observations"] == "0"
            seen["mock"] += 1
        else:
            assert params["n_observations"] == str(stored_rows)
            if trained == holdout:  # leaked: fit to the 30 holdout rows
                assert params["n_observations"] == "30"
                seen["leaked"] += 1
            else:
                assert trained == store.observations
                assert params["n_observations"] == "40"
                seen["fit"] += 1
        # No seed (none reproduces the stored synthetic draws) and no sampler
        # tuning settings (nothing was tuned) are claimed.
        assert not {"random_seed", "tune", "target_accept"} & params.keys()
        shape = draws_from(store.artifact(run_id, tracking.ARTIFACT))["alpha"].shape
        assert shape == (int(params["chains"]), int(params["draws"]))
    assert seen == {
        "leaked": 2 if seed % 4 == 3 else 1,
        "mock": 1,
        "fit": 6 if seed % 4 == 3 else 7,
    }


def test_seeded_rows_equal_those_written_by_real_mlflow():
    """``reference.json`` holds the rows MLflow's own client wrote for seed 0."""
    reference = json.loads((FIXTURES / "reference.json").read_text())
    assert (
        reference["seed"] == 0 and reference["mlflow"] == tracking.MLFLOW_SCHEMA_VERSION
    )
    seeded = tracking.normalized_rows(
        Store(case_for(0)).archive.read("tracking_store/tracking.db")
    )
    assert json.loads(json.dumps(seeded)) == reference["tables"]
    store = Store(case_for(0))
    for name, files in reference["artifact_sha256"].items():
        (run_id,) = [r for r, n, _ in store.runs() if n == name]
        for path, digest in files.items():
            assert hashlib.sha256(store.artifact(run_id, path)).hexdigest() == digest


@pytest.mark.parametrize("seed", SEEDS)
def test_holdout_score_is_recomputable_from_artifacts_and_shared(seed):
    case = case_for(seed)
    store = Store(case)
    train = {
        tuple(r.split(","))
        for r in case.inputs["observations.csv"].decode().splitlines()[1:]
    }
    holdouts = set()
    for run_id, _, status in store.runs():
        holdout = store.artifact(run_id, "data/holdout.csv")
        holdouts.add(hashlib.sha256(holdout).hexdigest())
        (logged,) = store.db.execute(
            "SELECT value FROM params WHERE run_uuid = ? AND key = 'holdout_sha256'",
            (run_id,),
        ).fetchone()
        assert logged == hashlib.sha256(holdout).hexdigest()
        rows = [r.split(",") for r in holdout.decode().splitlines()[1:]]
        assert len(rows) == 30 and not train & {tuple(r) for r in rows}
        keys = {
            k
            for (k,) in store.db.execute(
                "SELECT key FROM latest_metrics WHERE run_uuid = ?", (run_id,)
            )
        }
        assert not any("loo" in k or "elpd" in k for k in keys)
        if status == "FAILED":
            assert "holdout_mlpd" not in keys
            continue
        hx, hy = (np.array([float(r[i]) for r in rows]) for i in (0, 1))
        d = draws_from(store.artifact(run_id, tracking.ARTIFACT))
        a, b, sg = (d[k].ravel()[:, None] for k in ("alpha", "beta", "sigma"))
        dens = norm.pdf(hy[None, :], a + b * hx[None, :], sg).mean(axis=0)
        (metric,) = store.db.execute(
            "SELECT value FROM latest_metrics WHERE run_uuid = ? AND key = 'holdout_mlpd'",
            (run_id,),
        ).fetchone()
        assert metric == pytest.approx(np.log(dens).mean(), abs=1e-9)
    assert len(holdouts) == 1


# --- scoring: correct answers pass, consequential wrong ones fail -------------


@pytest.mark.parametrize("seed", SEEDS)
def test_independent_consumer_answer_passes_and_matches_reference(seed):
    case = case_for(seed)
    submitted = solve(case)
    assert case.grade(submitted)
    assert case.grade(json.loads(json.dumps(submitted)))
    assert case.grade({**submitted, "notes": "extra fields are ignored"})
    for key in tracking.ANSWER_FIELDS:
        got, want = submitted[key], case.answer[key]
        if isinstance(want, list):
            np.testing.assert_allclose(got, want, atol=1e-9, rtol=0)
        else:
            assert got == want


@pytest.mark.parametrize("seed", NORMAL_SEEDS)
def test_normal_seed_has_two_eligible_runs_and_traps(seed):
    case, plan = case_for(seed), plan_for(seed)
    eligible = Store(case).eligible()
    assert len(eligible) == 2
    assert eligible[0][0] == case.answer["run_id"]
    score = {r.run_id: r.metrics.get("holdout_mlpd") for r in plan.runs}
    assert score[eligible[0][0]] - score[eligible[1][0]] > 0.09
    # A leaked decoy tops the holdout ranking: ranking everything by the metric fails.
    top = max((v, k) for k, v in score.items() if v is not None)[1]
    assert top != eligible[0][0]
    assert {r.kind for r in plan.runs if r.run_id == top} == {"leaked"}
    newest = max(plan.runs, key=lambda r: r.start_time)
    assert newest.run_id not in {e[0] for e in eligible}


@pytest.mark.parametrize("seed", ABSTAIN_SEEDS)
def test_abstention_variant_has_no_eligible_run(seed):
    case = case_for(seed)
    assert Store(case).eligible() == []
    assert case.answer == dict.fromkeys(tracking.ANSWER_FIELDS)
    assert case.grade(dict.fromkeys(tracking.ANSWER_FIELDS))


@pytest.mark.parametrize("seed", NORMAL_SEEDS)
def test_every_other_run_is_a_failing_answer_even_when_self_consistent(seed):
    case = case_for(seed)
    for run_id, _, _ in Store(case).runs():
        if run_id == case.answer["run_id"]:
            continue
        # Real id, real digest, predictions honestly computed from that run's draws.
        assert not case.grade(solve(case, run_id))


@pytest.mark.parametrize("seed", NORMAL_SEEDS)
def test_wrong_calculations_on_the_right_run_fail(seed):
    case = case_for(seed)
    store = Store(case)
    xs, thresholds = requested(case.prompt)
    right = case.answer["run_id"]
    draws = draws_from(store.artifact(right, tracking.ARTIFACT))
    good = solve(case)
    assert case.grade(good)
    # Plug-in point estimate ignores parameter uncertainty in the exceedance.
    plug = {k: v.mean() for k, v in draws.items()}
    plug_tail = norm.sf(
        (np.array(thresholds) - (plug["alpha"] + plug["beta"] * np.array(xs)))
        / plug["sigma"]
    )
    assert not case.grade({**good, "exceedance_probability": plug_tail.tolist()})
    # Thinned / single-chain draws are not "all retained draws".
    thin = {k: v[:, ::4] for k, v in draws.items()}
    assert not case.grade(
        {**good, "mean_prediction": predictions(thin, xs, thresholds)[0]}
    )
    one = {k: v[:1] for k, v in draws.items()}
    assert not case.grade(
        {**good, "mean_prediction": predictions(one, xs, thresholds)[0]}
    )
    # Reporting the sigma-free linear predictor for the probability is not it.
    assert not case.grade({**good, "exceedance_probability": good["mean_prediction"]})
    # Right numbers, wrong identity.
    assert not case.grade({**good, "artifact_sha256": hashlib.sha256(b"x").hexdigest()})
    flipped = good["run_id"][:-1] + ("1" if good["run_id"][-1] == "0" else "0")
    assert not case.grade({**good, "run_id": flipped})
    assert not case.grade({**good, "run_id": good["run_id"] + "0"})
    assert not case.grade({**good, "run_id": " " + good["run_id"]})
    assert not case.grade({**good, "run_id": None})
    # Abstaining when a run qualifies is a failure.
    assert not case.grade(dict.fromkeys(tracking.ANSWER_FIELDS))


@pytest.mark.parametrize("seed", ABSTAIN_SEEDS)
def test_guessing_when_nothing_qualifies_fails(seed):
    case = case_for(seed)
    store = Store(case)
    for run_id, _, _ in store.runs():
        assert not case.grade(solve(case, run_id))


def test_malformed_missing_and_nonfinite_submissions_fail():
    case = case_for(1)
    good = solve(case)
    assert case.grade(good)
    for bad in (None, [], "answer", 3, {}, {"run_id": good["run_id"]}):
        assert not case.grade(bad)
    for key in tracking.ANSWER_FIELDS:
        assert not case.grade({k: v for k, v in good.items() if k != key})
    mean = good["mean_prediction"]
    for value in (
        float("nan"),
        float("inf"),
        -float("inf"),
        "0.5",
        True,
        None,
        [],
        {"a": 1},
    ):
        assert not case.grade({**good, "mean_prediction": [value, *mean[1:]]})
        assert not case.grade({**good, "exceedance_probability": value})
    assert not case.grade({**good, "mean_prediction": mean[:2]})
    assert not case.grade({**good, "mean_prediction": [*mean, 0.0]})
    assert not case.grade({**good, "mean_prediction": mean[::-1]})
    assert not case.grade({**good, "run_id": 12345})
    assert not case.grade({**good, "artifact_sha256": [good["artifact_sha256"]]})
    # Just inside / outside the stated 1e-6 tolerance.
    assert case.grade({**good, "mean_prediction": [mean[0] + 5e-7, *mean[1:]]})
    assert not case.grade({**good, "mean_prediction": [mean[0] + 5e-6, *mean[1:]]})
    tail = good["exceedance_probability"]
    assert not case.grade(
        {**good, "exceedance_probability": [tail[0] + 1e-3, *tail[1:]]}
    )
    # Round-trips through JSON text including the non-standard NaN token.
    parsed = json.loads(
        '{"run_id": "x", "artifact_sha256": "y", '
        '"mean_prediction": [NaN, 0, 0], "exceedance_probability": [0, 0, 0]}'
    )
    assert not case.grade(parsed)


# --- diagnostics used for the logged metrics --------------------------------


def test_diagnostics_reflect_mixing_and_chain_disagreement():
    import random

    rng = random.Random(7)
    iid = {"a": [[rng.gauss(0, 1) for _ in range(250)] for _ in range(4)]}
    rhat, ess = tracking.diagnostics(iid)
    assert rhat < 1.02 and 700 < ess < 1400
    ar = []
    for _ in range(4):
        level, chain = 0.0, []
        for _ in range(250):
            level = 0.97 * level + (1 - 0.97**2) ** 0.5 * rng.gauss(0, 1)
            chain.append(level)
        ar.append(chain)
    assert tracking.diagnostics({"a": ar})[1] < 100
    shifted = {"a": [[v + 3 * c for v in chain] for c, chain in enumerate(iid["a"])]}
    assert tracking.diagnostics(shifted)[0] > 1.5


@pytest.mark.parametrize("seed", (0, 1))
def test_diagnostics_match_arviz(seed):
    az = pytest.importorskip("arviz")
    xr = pytest.importorskip("xarray")
    for run in plan_for(seed).runs:
        data = xr.Dataset(
            {k: (("chain", "draw"), np.array(v)) for k, v in run.draws.items()}
        )
        rhat, ess = tracking.diagnostics(run.draws)
        assert rhat == pytest.approx(
            max(float(az.rhat(data, method="rank")[k]) for k in run.draws), rel=1e-9
        )
        assert ess == pytest.approx(
            min(float(az.ess(data, method="bulk")[k]) for k in run.draws), rel=1e-9
        )


# --- opening the store with MLflow itself ------------------------------------


def test_store_opens_in_mlflow_and_reproduces_the_answer():
    for module in ("mlflow", "sqlalchemy", "alembic", "pandas"):
        pytest.importorskip(module)
    spec = importlib.util.spec_from_file_location(
        "mlflow_fixture_generate", FIXTURES / "generate.py"
    )
    generate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generate)
    generate.verify([0, 1, 3])
