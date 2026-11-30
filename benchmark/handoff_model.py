"""Public PyMC 6 prediction graphs for handoff-v1. No assessor targets here."""

import math

# The exported grouped constructor binds this to the fixture's public parameters.
MODEL_CONFIG = None


def numeric_array(entry, dims, shape):
    """Load a numeric JSON variable only after checking its dimensions and leaves."""
    import numpy as np

    if (
        not isinstance(entry, dict)
        or entry.keys() != {"dims", "values"}
        or entry["dims"] != list(dims)
    ):
        raise ValueError("unexpected variable dimensions")

    def check(value, depth):
        if depth == len(shape):
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("invalid numeric value")
        elif not isinstance(value, list) or len(value) != shape[depth]:
            raise ValueError("unexpected variable extent")
        else:
            for item in value:
                check(item, depth + 1)

    check(entry["values"], 0)
    return np.asarray(entry["values"], dtype=np.float64)


class InvalidGroupHandoff(ValueError):
    """The supplied posterior does not conform to the grouped JSON format."""


def _group_posterior(payload, labs):
    if (
        not isinstance(payload, dict)
        or payload.keys() != {"version", "coords", "posterior"}
        or type(payload["version"]) is not int
        or payload["version"] != 1
    ):
        raise ValueError("unsupported grouped handoff")
    coords, posterior = payload["coords"], payload["posterior"]
    if not isinstance(coords, dict) or coords.keys() != {"chain", "draw", "lab"}:
        raise ValueError("invalid coordinates")
    if not isinstance(posterior, dict) or posterior.keys() != {"mu", "tau", "theta"}:
        raise ValueError("invalid variables")
    chain, draw = coords["chain"], coords["draw"]
    if not isinstance(chain, list) or not isinstance(draw, list):
        raise ValueError("invalid sampling coordinates")
    shape = (len(chain), len(draw))
    if not 4000 <= shape[0] * shape[1] <= 24000:
        raise ValueError("invalid posterior draw count")
    for axis in (chain, draw):
        if any(type(label) is not int or label != i for i, label in enumerate(axis)):
            raise ValueError("invalid sampling coordinates")
    labels = coords["lab"]
    if (
        not isinstance(labels, list)
        or len(labels) != len(labs)
        or any(not isinstance(label, str) for label in labels)
        or set(labels) != set(labs)
    ):
        raise ValueError("invalid lab coordinates")

    dims = ("chain", "draw")
    arrays = {k: numeric_array(posterior[k], dims, shape) for k in ("mu", "tau")}
    if arrays["tau"].min() <= 0:
        raise ValueError("tau must be positive")
    theta = numeric_array(posterior["theta"], (*dims, "lab"), (*shape, len(labs)))
    # Ordinary PyMC dims label positional tensors; align identities before graph use.
    arrays["theta"] = (
        theta
        if labels == labs
        else theta.take([labels.index(k) for k in labs], axis=-1)
    )
    return arrays


def predict_group_handoff(payload, query, seed, config=None):
    """Predict from decoded handoff.json and a sequence of lab identifiers.

    Return (location, response) arrays shaped (joint samples, len(query)).
    Observed labs reuse their labeled theta. Repeated new labels share an effect
    within each sample, with independent noise for each requested observation.
    The exported file supplies config; no training data or assessor is needed.
    """
    if config is None:
        config = MODEL_CONFIG
    if config is None:
        raise ValueError("use the exported constructor or supply its public config")
    try:
        arrays = _group_posterior(payload, config["labs"])
    except (ValueError, OverflowError) as exc:
        raise InvalidGroupHandoff(str(exc)) from exc
    return predictive_draws("pymc-modeling", config, query, arrays, seed)


def prediction_model(task, config, query):
    """query is a sequence of regression x values or laboratory identifiers."""
    import numpy as np
    import pymc as pm
    import pytensor.tensor as pt

    with pm.Model() as model:
        if task == "pymc-mlflow":
            alpha = pm.Normal("alpha", 0, 1)
            beta = pm.Normal("beta", 0, 1)
            sigma = pm.HalfNormal("sigma", 1)
            location = alpha + beta * np.asarray(query)
        else:
            labs = config["labs"]
            model.add_coord("lab", labs)
            mu = pm.Normal("mu", config["m0"], config["s0"])
            tau = pm.HalfNormal("tau", config["tau_scale"])
            theta = pm.Normal("theta", mu, tau, dims="lab")
            new = sorted(set(query) - set(labs))
            effects = theta
            if new:
                effects = pt.concatenate(
                    [theta, pm.Normal("new_effect", mu, tau, shape=len(new))]
                )
            ids = labs + new
            location = effects[[ids.index(label) for label in query]]
            sigma = config["sigma"]
        mean = pm.Deterministic("location", location)
        pm.Normal("response", mean, sigma, shape=len(query))
    return model


def predictive_draws(task, config, query, arrays, seed):
    """Use explicit chain/draw axes, conditioning on the supplied labeled draws."""
    import pymc as pm
    import xarray as xr

    dataset = xr.Dataset(
        {
            k: (("chain", "draw", "lab") if k == "theta" else ("chain", "draw"), v)
            for k, v in arrays.items()
        },
        coords={"lab": config["labs"]} if "labs" in config else {},
    )
    tree = xr.DataTree.from_dict({"posterior": dataset})
    prediction = pm.sample_posterior_predictive(
        tree,
        model=prediction_model(task, config, query),
        var_names=["location", "response"],
        freeze_vars=list(arrays),
        predictions=True,
        random_seed=seed,
        progressbar=False,
    )["predictions"]
    return tuple(
        prediction[k].values.reshape(-1, len(query)) for k in ("location", "response")
    )
