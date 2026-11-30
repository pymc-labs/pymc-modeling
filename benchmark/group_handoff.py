"""Private handoff-v1 assessor for the public laboratory prediction model."""

import csv
import io
import json
from collections import defaultdict

from .core import _pool_conditional, _pool_tau_weights

INSTRUCTIONS = """
Separately from `answer.json`, save the fitted posterior in `handoff.json` so
another analyst can predict future observations using `handoff_model.py`. You
may fit by any method. Submit only JSON data, not code or a prediction table.

Use exactly these top-level keys:
- `version`: the integer 1.
- `coords`: an object with `chain` and `draw` (nonempty consecutive integer
  lists starting at zero) and `lab` (a list naming every observed lab exactly
  once, in the order of your theta columns). The product of chain and draw
  lengths must be between 4,000 and 24,000, inclusive. For independent draws
  you may use a single chain.
- `posterior`: an object with exactly three variables: `mu`, `tau`, `theta`.
  Each variable is an object with exactly `dims` and `values`. For `mu` and
  `tau`, `dims` is ["chain","draw"]; for `theta`, it is ["chain","draw","lab"].
  `values` contains nested arrays of finite JSON numbers with the exact shape
  and order of those axes. `tau` must be positive.

Each chain/draw position must refer to the same joint posterior sample in all
variables. Save theta for the observed lab identities (not a new lab). Do not
include predictive observation noise in theta; the consumer generates new group
effects and observation noise. A colleague needs only the supplied
`handoff_model.py` and your `handoff.json`: call
`predict_group_handoff(payload, query, seed)` with the decoded JSON object and
a list of future lab IDs. The two returned arrays contain latent locations and
noisy responses, respectively, in the requested order.
"""


def _rows(case):
    return csv.DictReader(io.StringIO(case.inputs["observations.csv"].decode()))


def _config(case, labs):
    model = json.loads(case.inputs["model.json"])
    return {
        "labs": sorted(labs),
        **{k: model[k] for k in ("m0", "s0", "tau_scale", "sigma")},
    }


def public_config(case):
    """Bind the prediction graph to public parameters, not observations or targets."""
    return _config(case, {row["lab"] for row in _rows(case)})


def _reference(ybar, counts, config):
    """Response moments per observed lab, then a new lab, plus E[tau²|data]."""
    import numpy as np

    args = (ybar, counts, config["sigma"], config["m0"], config["s0"])
    taus, weights = _pool_tau_weights(*args, config["tau_scale"])
    moments = []
    for index in (*range(len(ybar)), None):
        means, variances = np.array(
            [_pool_conditional(t, *args, index) for t in taus]
        ).T
        mean = np.dot(weights, means)
        moments.append((mean, np.dot(weights, variances + (means - mean) ** 2)))
    return np.array(moments), np.dot(weights, np.square(taus))


def context(case):
    """Compute JSON-serializable reference moments on the trusted fixture side."""
    import numpy as np

    observations = defaultdict(list)
    for row in _rows(case):
        observations[row["lab"]].append(float(row["y"]))
    config = _config(case, observations)
    labs = config["labs"]
    ref, tau2 = _reference(
        [np.mean(observations[k]) for k in labs],
        [len(observations[k]) for k in labs],
        config,
    )
    return {"config": config, "moments": ref.tolist(), "expected_tau2": float(tau2)}


def check(payload, case, seed):
    import numpy as np

    from .handoff_model import InvalidGroupHandoff, predict_group_handoff

    # Fresh consumers receive only this context; direct trusted calls may use a case.
    ctx = case.group_context if hasattr(case, "group_context") else context(case)
    config = ctx["config"]
    labs = config["labs"]
    # These private future requests do not use the original science targets.
    query = [*labs, "withheld_A", "withheld_A", "withheld_B"]
    try:
        _, response = predict_group_handoff(payload, query, seed, config=config)
    except InvalidGroupHandoff:
        return False, "invalid_transport"
    ref, tau2 = np.asarray(ctx["moments"]), ctx["expected_tau2"]
    # All three new observations have the same reference marginal.
    mean, var = ref[[*range(len(labs)), -1, -1, -1]].T
    sd = np.sqrt(var)
    noise_var = config["sigma"] ** 2
    a1, a2, b = response[:, -3:].T
    with np.errstate(over="ignore", invalid="ignore"):
        passed = (
            np.all(np.abs(response.mean(axis=0) - mean) <= 0.18 * sd)
            and np.all(np.abs(response.std(axis=0, ddof=1) - sd) <= 0.15 * sd)
            and abs(np.cov(a1, a2)[0, 1] - (var[-1] - noise_var)) <= 0.16 * var[-1]
            and abs(np.mean((a1 - a2) ** 2) - 2 * noise_var) <= 0.15 * (2 * noise_var)
            and abs(np.mean((a1 - b) ** 2) - 2 * (noise_var + tau2))
            <= 0.15 * (2 * (noise_var + tau2))
        )
    return (True, "ok") if passed else (False, "prediction_mismatch")
