"""H3: package actual fixture bytes and exercise clean PyMC prediction and rejection."""

import base64
import io
import json
import shutil
from functools import cache
from zipfile import ZipFile

import numpy as np
import pytest

from benchmark import handoff as handoff_consumer
from benchmark import tracking
from benchmark.handoff import assess
from benchmark.tracked_handoff import check, classify_selection

# The two eligible tracking pairs under plan seed 0, not hand-picked successes.
ELIGIBLE_SEEDS = (8375863019091255160, 4654914671926303961)
ABSTENTION_SEED = 4395831007920635271


@cache
def _case(seed):
    return tracking.task(seed)


def tracking_payload(case, run_id=None):
    """Pack original store bytes plus a separate labeled JSON copy (eligible case)."""
    run_id = case.answer["run_id"] if run_id is None else run_id
    with ZipFile(io.BytesIO(case.inputs["tracking_store.zip"])) as store:
        raw = store.read(
            f"tracking_store/mlartifacts/1/{run_id}/artifacts/inference/posterior.npz"
        )
    with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
        posterior = {
            name: {"dims": ["chain", "draw"], "values": arrays[name].tolist()}
            for name in ("alpha", "beta", "sigma")
        }
    return {
        "version": 1,
        "run_id": run_id,
        "npz_base64": base64.b64encode(raw).decode("ascii"),
        "coords": {"chain": list(range(4)), "draw": list(range(250))},
        "posterior": posterior,
    }


@pytest.mark.parametrize("seed", ELIGIBLE_SEEDS)
def test_clean_consumer_predicts_from_transferred_synthetic_draws(tmp_path, seed):
    pytest.importorskip("pymc")
    case = _case(seed)
    handoff = tmp_path / "handoff.json"
    handoff.write_text(json.dumps(tracking_payload(case)))
    # No answer.json or tracking store exists in the consumer's working directory.
    result = assess("pymc-mlflow", seed, handoff, case=case)
    assert result["pass"] is True, result


def test_clean_consumer_does_not_import_checkout_shadow(tmp_path, monkeypatch):
    pytest.importorskip("pymc")
    checkout = tmp_path / "checkout"
    worker_package = checkout / "benchmark"
    shutil.copytree(
        handoff_consumer.HERE,
        worker_package,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    monkeypatch.setattr(handoff_consumer, "HERE", worker_package)
    marker = checkout / "shadow-imported"
    (checkout / "pymc.py").write_text(
        f"open({str(marker)!r}, 'w').close()\nraise ImportError('checkout shadow')\n"
    )
    seed = ELIGIBLE_SEEDS[0]
    case = _case(seed)
    handoff = tmp_path / "handoff.json"
    handoff.write_text(json.dumps(tracking_payload(case)))

    result = assess("pymc-mlflow", seed, handoff, case=case)

    assert not marker.exists(), "numeric consumer imported checkout-local pymc.py"
    assert (result["pass"], result["reason"]) == (True, "ok"), result


def test_utf16_handoff_is_invalid_transport(tmp_path):
    seed = ELIGIBLE_SEEDS[0]
    case = _case(seed)
    handoff = tmp_path / "handoff.json"
    handoff.write_bytes(json.dumps(tracking_payload(case)).encode("utf-16"))
    result = assess("pymc-mlflow", seed, handoff, case=case)
    assert (result["pass"], result["reason"]) == (False, "invalid_transport")


def test_abstention_ignores_submission(tmp_path):
    seed = ABSTENTION_SEED
    handoff = tmp_path / "handoff.json"
    handoff.write_text("not JSON")
    result = assess("pymc-mlflow", seed, handoff, case=_case(seed))
    assert (result["pass"], result["reason"]) == (None, "not_applicable")


@pytest.mark.parametrize(
    ("value", "expected", "outcome"),
    [
        ("a" * 32, "a" * 32, "correct_run"),
        ("0" * 32, "a" * 32, "wrong_run"),
        (None, None, "correct_abstention"),
        (None, "a" * 32, "incorrect_abstention"),
        ("0" * 32, None, "unexpected_run"),
        (f"runs:/{'a' * 32}/inference/posterior.npz", "a" * 32, "invalid_input"),
        ("A" * 32, None, "invalid_input"),
        ("a" * 31, None, "invalid_input"),
        ("a" * 32 + "\n", None, "invalid_input"),
        ("g" * 32, None, "invalid_input"),
        (123, None, "invalid_input"),
        (False, "a" * 32, "invalid_input"),
    ],
)
def test_classify_selection(value, expected, outcome):
    assert classify_selection(value, expected) == outcome


def test_wrong_run_is_distinct_from_damaged_transport():
    seed = ELIGIBLE_SEEDS[0]
    case = _case(seed)
    with ZipFile(io.BytesIO(case.inputs["tracking_store.zip"])) as store:
        other_id = next(
            name.split("/")[3]
            for name in store.namelist()
            if name.endswith("/inference/posterior.npz")
            and case.answer["run_id"] not in name
        )
    other = tracking_payload(case, other_id)
    assert check(other, case, seed) == (False, "wrong_run")
    other["run_id"] = f"runs:/{other_id}/inference/posterior.npz"
    assert check(other, case, seed) == (False, "invalid_transport")
    other["run_id"] = case.answer["run_id"]
    assert check(other, case, seed) == (False, "altered_artifact")
    # Even non-archive bytes are classified by digest, before NumPy or ZIP parsing.
    other["npz_base64"] = base64.b64encode(b"not a zip archive").decode("ascii")
    assert check(other, case, seed) == (False, "altered_artifact")
    other["npz_base64"] = "***"
    assert check(other, case, seed) == (False, "invalid_transport")


def test_draw_changes_even_without_a_marginal_change_do_not_reload():
    seed = ELIGIBLE_SEEDS[0]
    case = _case(seed)
    payload = tracking_payload(case)
    row = payload["posterior"]["sigma"]["values"][0]
    row[0], row[1] = row[1], row[0]
    assert check(payload, case, seed) == (False, "altered_draws")


@pytest.mark.parametrize(
    "damage",
    [
        lambda p: p.pop("posterior"),
        lambda p: p["posterior"].pop("beta"),
        lambda p: p["coords"]["draw"].reverse(),
        lambda p: p["coords"]["chain"].__setitem__(0, False),
        lambda p: p["posterior"]["beta"]["dims"].reverse(),
        lambda p: p["posterior"]["alpha"]["values"][0].pop(),
        lambda p: p["posterior"]["sigma"]["values"][0].__setitem__(0, float("nan")),
        lambda p: p["posterior"]["sigma"]["values"][0].__setitem__(0, "1"),
    ],
    ids=[
        "no_posterior",
        "no_beta",
        "reversed_draws",
        "boolean_label",
        "wrong_dims",
        "short_chain",
        "nan",
        "string",
    ],
)
def test_incomplete_or_mislabeled_posterior_is_invalid(damage):
    seed = ELIGIBLE_SEEDS[1]
    case = _case(seed)
    payload = tracking_payload(case)
    damage(payload)
    assert check(payload, case, seed) == (False, "invalid_transport")
