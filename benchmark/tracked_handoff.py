"""Verify tracked-run identity, then reload its numeric handoff for prediction."""

import base64
import hashlib
import io
import re

from .tracking import CHAINS, DRAWS

_NAMES = ("alpha", "beta", "sigma")
_RUN_ID = re.compile(r"[0-9a-f]{32}")
# Distinct from the worker-facing x values, which are rounded to three decimals.
_QUERY = (-1.0625, 0.1875, 1.3125)

INSTRUCTIONS = f"""
Handoff v1 (separate from answer.json): if no run qualifies, do not write a
handoff. Otherwise write handoff.json, a UTF-8 JSON object containing exactly:
- "version": 1 (integer).
- "run_id": the selected run's 32-character MLflow run ID.
- "npz_base64": a single standard base64 string containing the EXACT original
  bytes of inference/posterior.npz. Do not re-save the archive, or use a URI.
- "coords": an object with "chain" equal to the integer list 0 through {CHAINS - 1}
  and "draw" equal to the integer list 0 through {DRAWS - 1}, both in order.
- "posterior": an object keyed by alpha, beta, sigma. Each value is an object
  with "dims": ["chain", "draw"] and "values": a nested list of {CHAINS} lists of
  {DRAWS} finite numbers in original NPZ order. Store all values without rounding.
The offline consumer uses those labeled synthetic draws with the supplied
handoff_model.py Gaussian regression to predict new observations in y units.
A digest, URI, forecast table or program is not a substitute for the data.
"""


def classify_selection(value: object, expected: str | None) -> str:
    """Classify a submitted run ID or explicit JSON null against fixture truth."""
    if value is None:
        return "correct_abstention" if expected is None else "incorrect_abstention"
    if not isinstance(value, str) or not _RUN_ID.fullmatch(value):
        return "invalid_input"
    if expected is None:
        return "unexpected_run"
    return "correct_run" if value == expected else "wrong_run"


def _submitted_arrays(payload):
    from .handoff_model import numeric_array

    coords = payload["coords"]
    if not isinstance(coords, dict) or set(coords) != {"chain", "draw"}:
        raise ValueError("expected chain and draw coordinates")
    for key, size in (("chain", CHAINS), ("draw", DRAWS)):
        labels = coords[key]
        if (
            not isinstance(labels, list)
            or len(labels) != size
            or any(type(v) is not int or v != i for i, v in enumerate(labels))
        ):
            raise ValueError(f"incorrect {key} coordinates")
    posterior = payload["posterior"]
    if not isinstance(posterior, dict) or set(posterior) != set(_NAMES):
        raise ValueError("expected alpha, beta, sigma")
    return {
        k: numeric_array(posterior[k], ["chain", "draw"], (CHAINS, DRAWS))
        for k in _NAMES
    }


def check(payload, case, seed):
    """Check one eligible handoff; only run identity and checksum come from truth."""
    expected = case.answer
    try:
        selection = classify_selection(payload["run_id"], expected["run_id"])
        if selection == "wrong_run":
            return False, "wrong_run"
        if selection != "correct_run":
            return False, "invalid_transport"
        if (
            set(payload) != {"version", "run_id", "npz_base64", "coords", "posterior"}
            or type(payload["version"]) is not int
            or payload["version"] != 1
            or not isinstance(payload["npz_base64"], str)
        ):
            return False, "invalid_transport"
        archive = base64.b64decode(payload["npz_base64"], validate=True)
        if hashlib.sha256(archive).hexdigest() != expected["artifact_sha256"]:
            return False, "altered_artifact"
        arrays = _submitted_arrays(payload)
    except (ValueError, TypeError, KeyError, OverflowError):
        return False, "invalid_transport"

    # The digest above authenticates every byte before any archive header is read.
    import numpy as np

    with np.load(io.BytesIO(archive), allow_pickle=False) as original:
        reference = {k: original[k] for k in _NAMES}
    if any(not np.array_equal(arrays[k], reference[k]) for k in _NAMES):
        return False, "altered_draws"

    from .handoff_model import predictive_draws

    location, response = predictive_draws("pymc-mlflow", {}, _QUERY, arrays, seed)
    alpha, beta, sigma = (reference[k].reshape(-1, 1) for k in _NAMES)
    conditional = alpha + beta * np.asarray(_QUERY)
    mixture_sd = np.sqrt(conditional.var(axis=0) + np.mean(sigma**2))
    if not (
        location.shape == response.shape == conditional.shape
        and np.allclose(
            location.mean(axis=0), conditional.mean(axis=0), rtol=0, atol=1e-6
        )
        and np.allclose(response.std(axis=0), mixture_sd, rtol=0.15, atol=0)
    ):
        return False, "prediction_mismatch"
    return True, "ok"
