"""H2: a Gaussian reference fit, transported to the real fresh PyMC consumer."""

import csv
import io
import json
import os
import subprocess
import sys
from functools import lru_cache
from textwrap import dedent

import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid

pytest.importorskip("pymc")
pytest.importorskip("xarray")

from benchmark.core import _pool_case  # noqa: E402
from benchmark.group_handoff import check  # noqa: E402
from benchmark.handoff import assess, materials  # noqa: E402
from benchmark.study import casefiles  # noqa: E402

# H1: plan seed 0, (pymc-modeling, pymc-mlflow), three repeats.
GROUP_SEEDS = (7229265987085887411, 2797566070375923040, 5380749594200711087)


@lru_cache(maxsize=3)
def fixture_case(seed):
    return _pool_case(seed)


def golden_handoff(case, seed, *, chains=2, draws=2400):
    """Produce joint draws solely from public observations and model hyperparameters.

    Integrate the multivariate density of lab sample means given tau. Invert
    its trapezoid CDF, then sample the two conjugate conditionals mu and theta.
    No grader grid, answer table, or participant implementation is used.
    """
    obs = list(csv.DictReader(io.StringIO(case.inputs["observations.csv"].decode())))
    model = json.loads(case.inputs["model.json"])
    sigma, m0, s0, scale = (model[k] for k in ("sigma", "m0", "s0", "tau_scale"))
    # Deliberately serialize noncanonical lab order: correct reindexing must pass.
    labs = sorted({row["lab"] for row in obs}, reverse=True)
    samples = [[float(r["y"]) for r in obs if r["lab"] == lab] for lab in labs]
    y = np.array([np.mean(group) for group in samples])
    sampling_var = sigma**2 / np.array([len(group) for group in samples])

    grid = np.linspace(0, 9 * scale, 2401)
    covariance = s0**2 + (grid[:, None, None] ** 2 + sampling_var) * np.eye(len(labs))
    lower = np.linalg.cholesky(covariance)
    whitened = np.linalg.solve(lower, (y - m0)[:, None])[..., 0]
    logweight = -0.5 * (np.sum(whitened**2, axis=1) + (grid / scale) ** 2) - np.log(
        np.diagonal(lower, axis1=1, axis2=2)
    ).sum(axis=1)
    cdf = cumulative_trapezoid(np.exp(logweight - logweight.max()), grid, initial=0)
    rng = np.random.default_rng(seed)
    tau = np.interp(rng.random((chains, draws)), cdf / cdf[-1], grid)
    tau2 = tau[..., None] ** 2
    precision = 1 / (tau2 + sampling_var)
    mu_var = 1 / (1 / s0**2 + precision.sum(axis=-1))
    mu = rng.normal(mu_var * (m0 / s0**2 + precision @ y), np.sqrt(mu_var))
    shrink = tau2 / (tau2 + sampling_var)
    theta = rng.normal(
        (1 - shrink) * mu[..., None] + shrink * y, np.sqrt(shrink * sampling_var)
    )
    return {
        "version": 1,
        "coords": {
            "chain": list(range(chains)),
            "draw": list(range(draws)),
            "lab": labs,
        },
        "posterior": {
            name: {
                "dims": ["chain", "draw", "lab"]
                if name == "theta"
                else ["chain", "draw"],
                "values": values.tolist(),
            }
            for name, values in (("mu", mu), ("tau", tau), ("theta", theta))
        },
    }


def round_trip(tmp_path, case, seed, payload):
    path = tmp_path / "handoff.json"
    path.write_text(json.dumps(payload, allow_nan=False, separators=(",", ":")))
    result = assess("pymc-modeling", seed, path, case)
    return result["pass"], result["reason"]


@pytest.mark.parametrize(("seed", "draws"), list(zip(GROUP_SEEDS, (2000, 2400, 12000))))
def test_independent_labeled_fit_in_clean_process(tmp_path, seed, draws):
    case = fixture_case(seed)
    payload = golden_handoff(case, seed, draws=draws)
    assert round_trip(tmp_path, case, seed, payload) == (True, "ok")


def test_exported_constructor_predicts_without_training_store(tmp_path):
    seed = GROUP_SEEDS[1]
    case = fixture_case(seed)
    exported = materials(casefiles(case), "pymc-modeling", case)
    # Transfer the trusted, unmodified constructor and numeric posterior, nothing else.
    (tmp_path / "handoff_model.py").write_bytes(exported["handoff_model.py"])
    (tmp_path / "handoff.json").write_text(json.dumps(golden_handoff(case, seed)))
    client = dedent(
        """
        import json
        import sys
        from pathlib import Path

        import numpy as np

        sys.modules["benchmark"] = None
        sys.path.insert(0, str(Path.cwd()))
        from handoff_model import predict_group_handoff

        payload = json.loads(Path("handoff.json").read_text())
        labs = payload["coords"]["lab"]  # valid, deliberately noncanonical order
        query = [labs[0], "future", labs[-1], "future"]
        location, response = predict_group_handoff(payload, query, seed=711)
        theta = np.asarray(payload["posterior"]["theta"]["values"]).reshape(-1, len(labs))
        np.testing.assert_array_equal(location[:, 0], theta[:, 0])
        np.testing.assert_array_equal(location[:, 2], theta[:, -1])
        np.testing.assert_array_equal(location[:, 1], location[:, 3])
        assert location.shape == response.shape == (len(theta), len(query))
        print(float(np.std(response - location)))

        payload["coords"]["draw"].reverse()
        try:
            predict_group_handoff(payload, query, seed=711)
        except ValueError:
            pass
        else:
            raise AssertionError("scrambled draw coordinates were accepted")
        """
    )
    run = subprocess.run(
        [sys.executable, "-I", "-c", client],
        cwd=tmp_path,
        env={
            "HOME": str(tmp_path),
            "TMPDIR": str(tmp_path),
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "PYTENSOR_FLAGS": "cxx=,mode=FAST_COMPILE",
            "PATH": os.defpath,
        },
        capture_output=True,
        text=True,
        check=True,
        timeout=90,
    )
    # Only the test oracle, not the transferred client, knows the fixture's sigma.
    assert float(run.stdout) == pytest.approx(
        json.loads(case.inputs["model.json"])["sigma"], rel=0.05
    )


@pytest.mark.parametrize("mistake", ["swapped_labels", "lost_group_uncertainty"])
def test_plausible_but_unusable_posterior(tmp_path, mistake):
    seed = GROUP_SEEDS[0]
    case = fixture_case(seed)
    payload = golden_handoff(case, seed)
    variables = payload["posterior"]
    if mistake == "swapped_labels":
        # Exchange identities of separated labs, not the matching data columns.
        means = np.mean(variables["theta"]["values"], axis=(0, 1))
        i, j = means.argmin(), means.argmax()
        labels = payload["coords"]["lab"]
        labels[i], labels[j] = labels[j], labels[i]
    else:
        # Even the new-lab *marginal* remains correct. Misallocate all variation
        # between labs to the shared global intercept: now distinct labs co-move.
        tau = np.asarray(variables["tau"]["values"])
        mu = np.asarray(variables["mu"]["values"])
        variables["mu"]["values"] = (
            mu + tau * np.random.default_rng(907).normal(size=tau.shape)
        ).tolist()
        variables["tau"]["values"] = np.full(tau.shape, 1e-8).tolist()
    assert round_trip(tmp_path, case, seed, payload) == (False, "prediction_mismatch")


@pytest.mark.parametrize(
    ("keys", "invalid"),
    [
        (("version",), True),
        (("coords", "chain", 0), False),
        (("coords", "lab", 1), "lab_08"),  # duplicate a valid identity
        (("posterior", "theta", "dims"), ["lab", "chain", "draw"]),
        (("posterior", "theta", "values", 0, 0), []),
        (("posterior", "mu", "values", 1, 0), True),
        (("posterior", "tau", "values", 0, 0), "1"),
        (("posterior", "tau", "values", 0, 0), 0),
        (("posterior", "theta", "values", 1, 0, 2), float("inf")),
    ],
)
def test_invalid_labeled_transport(keys, invalid):
    seed = GROUP_SEEDS[1]
    case = fixture_case(seed)
    payload = golden_handoff(case, seed, draws=2000)
    container = payload
    for key in keys[:-1]:
        container = container[key]
    container[keys[-1]] = invalid
    assert check(payload, case, seed) == (False, "invalid_transport")


@pytest.mark.parametrize("draws", [3999, 24001])
def test_draw_limits_are_enforced_on_well_shaped_arrays(draws):
    seed = GROUP_SEEDS[2]
    case = fixture_case(seed)
    payload = golden_handoff(case, seed, chains=1, draws=draws)
    assert check(payload, case, seed) == (False, "invalid_transport")
