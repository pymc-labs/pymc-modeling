"""Core-library workflows: pymc-modeling, prior-elicitation, bambi-modeling, pymc-extras.

Every case is a seeded, synthetic, offline request with a numerical reference
computed in the standard library by a method that is different from the usual
participant routes (grid quadrature, closed forms, forward-backward recursions).
Participants may use any scientifically equivalent tool; only the decision-bearing
numbers in ``answer.json`` are graded, with disclosed tolerances.

Scope limits: one synthetic model family per seed and skill; the Bambi draws are
generated, not exported from a fitted model, and use Bambi-style names; elicitation
statements are rounded to three significant figures and the reference is computed
from the rounded numbers. Generators redraw (deterministically) until the named
plausible wrong approaches are separated from the reference by more than the
grading tolerance; that selects favourable instances and does not represent the
difficulty of real projects. Tolerances are disclosed in each prompt so that
simulation error is not penalised, and the graders are strict about key sets.
"""

import csv
import io
import json
import math
import random
from statistics import NormalDist

from .case import Case, close

_N01 = NormalDist()
_SQRT2 = math.sqrt(2.0)
_TINY = 1e-300


# --------------------------------------------------------------------- helpers


def _json(value):
    return (json.dumps(value, indent=2) + "\n").encode()


def _csv(header, rows):
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows([["" if v is None else v for v in row] for row in rows])
    return buffer.getvalue().encode()


def _sig(x, digits=3):
    if x == 0:
        return 0.0
    return round(x, digits - 1 - math.floor(math.log10(abs(x))))


def _phi(x):
    return 0.5 * (1.0 + math.erf(x / _SQRT2))


def _is_num(x):
    return type(x) in (int, float) and math.isfinite(x)


def _bisect(f, lo, hi, iterations=200):
    """Root of a function with a sign change on [lo, hi]."""
    flo = f(lo)
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _gammainc(a, x):
    """Regularized lower incomplete gamma P(a, x)."""
    if x <= 0:
        return 0.0
    log_front = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1:
        term = total = 1.0 / a
        ap = a
        for _ in range(100000):
            ap += 1
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-17:
                break
        return total * math.exp(log_front)
    b = x + 1 - a
    c = 1.0 / _TINY
    d = 1.0 / b
    h = d
    for i in range(1, 100000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = _TINY if abs(d) < _TINY else d
        c = b + an / c
        c = _TINY if abs(c) < _TINY else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-16:
            break
    return 1.0 - math.exp(log_front) * h


def _betacf(a, b, x):
    qab, qap, qam = a + b, a + 1, a - 1
    c = 1.0
    d = 1 - qab * x / qap
    d = 1.0 / (_TINY if abs(d) < _TINY else d)
    h = d
    for m in range(1, 100000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = _TINY if abs(d) < _TINY else d
        c = 1 + aa / c
        c = _TINY if abs(c) < _TINY else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = _TINY if abs(d) < _TINY else d
        c = 1 + aa / c
        c = _TINY if abs(c) < _TINY else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-16:
            break
    return h


def _betainc(a, b, x):
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    if x < (a + 1) / (a + b + 2):
        return math.exp(log_bt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(log_bt) * _betacf(b, a, 1 - x) / b


def _check(actual, expected, tolerance):
    """Exact key set, then per-field tolerance; anything malformed fails."""
    if not isinstance(actual, dict) or actual.keys() != expected.keys():
        return False
    for key, value in expected.items():
        atol, rtol = tolerance.get(key, (1e-6, 0.0))
        if not close(actual[key], value, atol, rtol):
            return False
    return True


# ------------------------------------------------------------- pymc-modeling

# Hierarchical normal model with known observation SD and a HalfNormal prior on
# the between-group SD. Integrating the group means analytically leaves a one
# dimensional integral over tau, evaluated on a fine grid; each grid point gives a
# Gaussian predictive component. MCMC or any other accurate scheme should agree
# within the stated tolerances.

_POOL_TOL = {  # relative to the reference predictive SD unless noted
    "mean": 0.12,
    "sd": 0.10,
    "quantile": 0.25,
    "prob": 0.05,
}
_POOL_GRID = 800


def _pool_conditional(tau, ybar, n, sigma, m0, s0, k):
    """Gaussian predictive (mean, variance) of a new observation given tau.

    ``k`` is a group index, or None for a group not in the data.
    """
    w = [1.0 / (tau * tau + sigma * sigma / ni) for ni in n]
    a_all = 1.0 / (s0 * s0) + sum(w)
    b_all = m0 / (s0 * s0) + sum(wi * yi for wi, yi in zip(w, ybar))
    if k is None:
        return b_all / a_all, tau * tau + 1.0 / a_all + sigma * sigma
    a_k = a_all - w[k]
    b_k = b_all - w[k] * ybar[k]
    prior_mean = b_k / a_k
    prior_var = tau * tau + 1.0 / a_k
    precision = 1.0 / prior_var + n[k] / (sigma * sigma)
    mean = (prior_mean / prior_var + n[k] * ybar[k] / (sigma * sigma)) / precision
    return mean, 1.0 / precision + sigma * sigma


def _pool_tau_weights(ybar, n, sigma, m0, s0, tau_scale):
    tau_max = 6.0 * tau_scale
    h = tau_max / _POOL_GRID
    taus = [(i + 0.5) * h for i in range(_POOL_GRID)]
    logw = []
    for tau in taus:
        v = [tau * tau + sigma * sigma / ni for ni in n]
        w = [1.0 / vi for vi in v]
        a_all = 1.0 / (s0 * s0) + sum(w)
        b_all = m0 / (s0 * s0) + sum(wi * yi for wi, yi in zip(w, ybar))
        quad = sum(wi * yi * yi for wi, yi in zip(w, ybar)) + m0 * m0 / (s0 * s0)
        loglik = (
            -0.5 * sum(math.log(vi) for vi in v)
            - 0.5 * math.log(a_all)
            - 0.5 * (quad - b_all * b_all / a_all)
        )
        logw.append(loglik - 0.5 * (tau / tau_scale) ** 2)
    top = max(logw)
    raw = [math.exp(x - top) for x in logw]
    total = sum(raw)
    return taus, [r / total for r in raw]


def _mixture_summary(weights, comps, threshold):
    mean = sum(w * m for w, (m, _) in zip(weights, comps))
    var = sum(w * (v + m * m) for w, (m, v) in zip(weights, comps)) - mean * mean
    sds = [math.sqrt(v) for _, v in comps]

    def cdf(x):
        return sum(w * _phi((x - m) / s) for w, (m, _), s in zip(weights, comps, sds))

    lo = min(m - 10 * s for (m, _), s in zip(comps, sds))
    hi = max(m + 10 * s for (m, _), s in zip(comps, sds))

    def quantile(p):
        return _bisect(lambda x: cdf(x) - p, lo, hi, 60)

    return {
        "mean": mean,
        "sd": math.sqrt(var),
        "q05": quantile(0.05),
        "q95": quantile(0.95),
        "p_exceed": 1.0 - cdf(threshold),
    }


def _pool_reference(ybar, n, spec, targets):
    taus, weights = _pool_tau_weights(
        ybar, n, spec["sigma"], spec["m0"], spec["s0"], spec["tau_scale"]
    )
    out = {}
    for name, (k, threshold) in targets.items():
        comps = [
            _pool_conditional(t, ybar, n, spec["sigma"], spec["m0"], spec["s0"], k)
            for t in taus
        ]
        out[name] = _mixture_summary(weights, comps, threshold)
    return out


def _pool_case(seed):
    for attempt in range(500):
        rng = random.Random(f"pymc-modeling:{seed}:{attempt}")
        sigma = float(rng.choice([4, 5, 6, 8]))
        tau_scale = float(rng.choice([4, 6, 8]))
        m0, s0 = float(rng.choice([40, 48, 60])), 20.0
        tau_true = tau_scale * rng.uniform(0.6, 1.5)
        mu_true = m0 + rng.gauss(0, 5)
        sizes = [rng.choice([1, 2]), rng.choice([4, 5, 6]), rng.choice([14, 16, 18])]
        sizes += [rng.randint(3, 12) for _ in range(5)]
        rng.shuffle(sizes)
        labs = [f"lab_{i + 1:02d}" for i in range(len(sizes))]
        rows, ybar = [], []
        for lab, size in zip(labs, sizes):
            theta = rng.gauss(mu_true, tau_true)
            ys = [round(rng.gauss(theta, sigma), 2) for _ in range(size)]
            rows += [(lab, y) for y in ys]
            ybar.append(sum(ys) / size)
        roles = {
            "sparse": sizes.index(next(s for s in sizes if s <= 2)),
            "moderate": sizes.index(next(s for s in sizes if 4 <= s <= 6)),
            "rich": sizes.index(next(s for s in sizes if s >= 14)),
        }
        spec = {"sigma": sigma, "m0": m0, "s0": s0, "tau_scale": tau_scale}
        # Decision cutoffs are policy values in hours, drawn around the public
        # prior mean before any posterior summary exists; the case is kept only
        # if every resulting exceedance probability is informative.
        thresholds = {
            r: round(m0 + rng.uniform(-10.0, 10.0), 1) for r in (*roles, "new")
        }
        probe = {r: (k, thresholds[r]) for r, k in roles.items()}
        probe["new"] = (None, thresholds["new"])
        ref = _pool_reference(ybar, sizes, spec, probe)
        # Plausible wrong approaches must be separated from the reference.
        k = roles["sparse"]
        pooled = sum(s * y for s, y in zip(sizes, ybar)) / sum(sizes)
        sd = ref["sparse"]["sd"]
        no_pool_gap = abs(ybar[k] - ref["sparse"]["mean"]) / sd
        pool_gap = abs(pooled - ref["sparse"]["mean"]) / sd
        _, v0 = _pool_conditional(1e-9, ybar, sizes, sigma, m0, s0, None)
        sd_no_tau = math.sqrt(v0)
        latent_gap = min(
            1 - math.sqrt(max(r["sd"] ** 2 - sigma**2, 0.0)) / r["sd"]
            for r in ref.values()
        )
        if (
            no_pool_gap >= 0.3
            and pool_gap >= 0.3
            and latent_gap >= 0.12
            and abs(sd_no_tau - ref["new"]["sd"]) / ref["new"]["sd"] >= 0.2
            and all(0.1 <= r["p_exceed"] <= 0.9 for r in ref.values())
        ):
            break
    else:  # pragma: no cover - deterministic generator exhausted its search
        raise RuntimeError(f"no admissible pymc-modeling case for seed {seed}")

    targets = []
    for role in ("sparse", "moderate", "rich"):
        targets.append(
            {
                "id": labs[roles[role]],
                "kind": "observed_group",
                "threshold": thresholds[role],
            }
        )
    targets.append(
        {"id": "new_lab", "kind": "new_group", "threshold": thresholds["new"]}
    )
    final = _pool_reference(
        ybar,
        sizes,
        spec,
        {
            t["id"]: (
                None if t["kind"] == "new_group" else labs.index(t["id"]),
                t["threshold"],
            )
            for t in targets
        },
    )
    model = {
        "description": (
            "Two-level normal model for turnaround time (hours) of laboratories. "
            "y[i] ~ Normal(theta[lab[i]], sigma) with known sigma; "
            "theta[g] ~ Normal(mu, tau); mu ~ Normal(m0, s0); "
            "tau ~ HalfNormal(tau_scale)."
        ),
        "sigma": sigma,
        "m0": m0,
        "s0": s0,
        "tau_scale": tau_scale,
        "targets": targets,
    }
    prompt = (
        "A hospital network audits turnaround time (hours) at laboratories. Files in "
        "the working directory: `observations.csv` (columns `lab`, `y`; one row per "
        "audited sample) and `model.json` (the full Bayesian model with every "
        "hyperparameter, plus the prediction targets). Take that model as given.\n\n"
        "For each target in `model.json`, report the posterior predictive "
        "distribution of ONE new observation y_new (an observation, not the "
        "latent lab mean): for kind `observed_group` the new observation comes "
        "from that laboratory (conditional on its own latent mean); for kind "
        "`new_group` it comes from a laboratory that is not in the data. Uncertainty "
        "in mu and tau must be propagated. Report `mean`, `sd` (posterior "
        "predictive standard deviation), `q05` and `q95` (5th/95th percentiles) and "
        "`p_exceed` = P(y_new > threshold) using the target's `threshold`.\n\n"
        "Write `answer.json` in the working directory: "
        '{"predictions": {"<target id>": {"mean": ..., "sd": ..., "q05": ..., '
        '"q95": ..., "p_exceed": ...}, ...}} with exactly the target ids from '
        "`model.json` and exactly those five fields, in hours / probability units "
        "as plain JSON numbers. Answers are checked against a numerical integration "
        "of the model: mean within 12% of the reference predictive SD, sd within "
        "10%, quantiles within 25% of the reference SD, probability within 0.05, "
        "so a well-converged MCMC fit passes; an approximation that ignores the "
        "partial pooling or the uncertainty in tau does not."
    )
    answer = {"predictions": final}
    tol = {
        "mean": (_POOL_TOL["mean"], 0.0),
        "sd": (0.0, _POOL_TOL["sd"]),
        "q05": (_POOL_TOL["quantile"], 0.0),
        "q95": (_POOL_TOL["quantile"], 0.0),
        "p_exceed": (_POOL_TOL["prob"], 0.0),
    }

    def grade(submitted):
        if not isinstance(submitted, dict) or submitted.keys() != {"predictions"}:
            return False
        preds = submitted["predictions"]
        if not isinstance(preds, dict) or preds.keys() != final.keys():
            return False
        for name, ref_row in final.items():
            row = preds[name]
            if not isinstance(row, dict) or row.keys() != ref_row.keys():
                return False
            sd = ref_row["sd"]
            for field, value in ref_row.items():
                atol, rtol = tol[field]
                scaled = atol * sd if field in ("mean", "q05", "q95") else atol
                if not close(row[field], value, scaled, rtol):
                    return False
        return True

    inputs = {
        "observations.csv": _csv(("lab", "y"), rows),
        "model.json": _json(model),
    }
    return Case(prompt, inputs, answer, grade)


# ---------------------------------------------------------- prior-elicitation

_ELICIT_TOL_EVENT = 0.005
_ELICIT_RTOL = 0.01

_NORMAL_SCENARIOS = (
    (
        "mean change in fasting plasma glucose after an intervention",
        "mg/dL",
        "mmol/L",
        0.0,
        0.0555,
        (-12, -3),
        (5, 12),
    ),
    (
        "mean nightly cabin temperature during a field season",
        "degrees Fahrenheit",
        "degrees Celsius",
        -160.0 / 9.0,
        5.0 / 9.0,
        (62, 68),
        (1.5, 3.5),
    ),
    (
        "monthly change in revenue of a pilot store",
        "thousand USD",
        "USD",
        0.0,
        1000.0,
        (-2, 6),
        (3, 8),
    ),
)
_LOGNORMAL_SCENARIOS = (
    ("duration of a support call", "minutes", "hours", 1 / 60, (20, 60), (0.4, 0.8)),
    ("particulate mass on an air filter", "mg", "g", 0.001, (150, 600), (0.5, 0.9)),
    ("cost of one insurance claim", "cents", "USD", 0.01, (8000, 40000), (0.6, 1.0)),
)
_GAMMA_SCENARIOS = (
    (
        "waiting time for a laboratory result",
        "minutes",
        "hours",
        1 / 60,
        (15, 45),
        (2.5, 6.0),
    ),
    ("rainfall on a wet day", "mm", "cm", 0.1, (6, 14), (1.5, 4.0)),
)
_BETA_SCENARIOS = (
    (
        "share of site visitors who convert",
        "percent",
        "fraction",
        0.01,
        (0.02, 0.08),
        (15, 60),
    ),
    (
        "share of manufactured units that are defective",
        "percent",
        "fraction",
        0.01,
        (0.01, 0.05),
        (15, 60),
    ),
)


def _gamma_alpha(mean, q95):
    ratio = q95 / mean
    return _bisect(lambda a: _gammainc(a, a * ratio) - 0.95, 0.02, 5000.0, 300)


def _gamma_implied_event(mean, q95, event):
    """Event probability implied by submitted Gamma parameters, or None.

    For a given mean and 95th percentile the shape equation can have two
    positive roots (a moderate-shape one and a very small-shape one), so the
    submission is not compared with one reference root. It is accepted when its
    own parameters reproduce both statements; the reported event probability
    must then be the one those same parameters imply.
    """
    threshold, direction = event

    def implied(params):
        alpha, beta = params["alpha"], params["beta"]
        if not (_is_num(alpha) and _is_num(beta) and alpha > 0 and beta > 0):
            return None
        try:
            if abs(alpha / beta - mean) > _ELICIT_RTOL * mean:
                return None
            # The CDF is monotone, so 0.95 between its values at q95 * (1 -/+ rtol)
            # means the submitted 95th percentile is within rtol of the statement.
            low = _gammainc(alpha, beta * q95 * (1 - _ELICIT_RTOL))
            high = _gammainc(alpha, beta * q95 * (1 + _ELICIT_RTOL))
            if not low <= 0.95 <= high:
                return None
            cdf = _gammainc(alpha, beta * threshold)
        except (OverflowError, ValueError, ZeroDivisionError):
            return None  # parameters outside the numerically meaningful range
        return cdf if direction == "below" else 1.0 - cdf

    return implied


def _beta_k(mean, threshold, tail):
    def f(k):
        return 1.0 - _betainc(mean * k, (1 - mean) * k, threshold) - tail

    return _bisect(f, 0.05, 1e5, 300)


def _quantity_normal(rng, qid):
    desc, su, au, off, scale, mu_r, sd_r = rng.choice(_NORMAL_SCENARIOS)
    mu, sd = rng.uniform(*mu_r), rng.uniform(*sd_r)
    mass = rng.choice([0.8, 0.9, 0.95])
    z = _N01.inv_cdf((1 + mass) / 2)
    lower, upper = _sig(mu - z * sd), _sig(mu + z * sd)
    lo, hi = off + scale * lower, off + scale * upper
    m, s = (lo + hi) / 2, (hi - lo) / (2 * z)
    below = rng.random() < 0.5
    t = _sig(m + (-1 if below else 1) * s * rng.uniform(0.8, 1.5))
    z_t = (t - m) / s
    event_p = _phi(z_t) if below else 1 - _phi(z_t)
    spec = {
        "id": qid,
        "description": desc,
        "family": "Normal",
        "parameterization": {"mu": "mean", "sigma": "standard deviation"},
        "statement_unit": su,
        "answer_unit": au,
        "conversion": {
            "offset": off,
            "scale": scale,
            "rule": "answer_value = offset + scale * statement_value",
        },
        "statements": [
            {"type": "central_interval", "mass": mass, "lower": lower, "upper": upper}
        ],
        "event": {
            "direction": "below" if below else "above",
            "threshold": t,
            "unit": au,
        },
    }
    ref = {
        "status": "ok",
        "family": "Normal",
        "parameters": {"mu": m, "sigma": s},
        "event_probability": event_p,
    }
    tol = {"mu": (0.01 * s, 0.0), "sigma": (0.0, _ELICIT_RTOL)}
    return spec, ref, tol


def _quantity_lognormal(rng, qid):
    desc, su, au, scale, med_r, sig_r = rng.choice(_LOGNORMAL_SCENARIOS)
    median, sigma = rng.uniform(*med_r), rng.uniform(*sig_r)
    p = rng.choice([0.9, 0.95])
    z = _N01.inv_cdf(p)
    q50, qp = _sig(median), _sig(median * math.exp(sigma * z))
    mu = math.log(scale * q50)
    s = (math.log(scale * qp) - mu) / z
    t = _sig(math.exp(mu + s * rng.uniform(0.5, 1.0)))
    spec = {
        "id": qid,
        "description": desc,
        "family": "LogNormal",
        "parameterization": {
            "mu": "mean of log(X) where X is the numeric value in the answer unit",
            "sigma": "standard deviation of log(X)",
        },
        "statement_unit": su,
        "answer_unit": au,
        "conversion": {
            "offset": 0.0,
            "scale": scale,
            "rule": "answer_value = offset + scale * statement_value",
        },
        "statements": [
            {"type": "quantile", "p": 0.5, "value": q50},
            {"type": "quantile", "p": p, "value": qp},
        ],
        "event": {"direction": "above", "threshold": t, "unit": au},
    }
    ref = {
        "status": "ok",
        "family": "LogNormal",
        "parameters": {"mu": mu, "sigma": s},
        "event_probability": 1 - _phi((math.log(t) - mu) / s),
    }
    return spec, ref, {"mu": (0.01, 0.0), "sigma": (0.0, _ELICIT_RTOL)}


def _quantity_gamma(rng, qid):
    desc, su, au, scale, mean_r, shape_r = rng.choice(_GAMMA_SCENARIOS)
    mean, shape = rng.uniform(*mean_r), rng.uniform(*shape_r)
    true_q95 = _bisect(
        lambda x: _gammainc(shape, shape * x / mean) - 0.95, 1e-9, 100 * mean
    )
    m_s, q_s = _sig(mean), _sig(true_q95)
    alpha = _gamma_alpha(m_s, q_s)
    beta = alpha / (scale * m_s)
    t = _sig(scale * m_s * rng.uniform(1.25, 1.6))
    spec = {
        "id": qid,
        "description": desc,
        "family": "Gamma",
        "parameterization": {"alpha": "shape", "beta": "rate (1 / answer unit)"},
        "statement_unit": su,
        "answer_unit": au,
        "conversion": {
            "offset": 0.0,
            "scale": scale,
            "rule": "answer_value = offset + scale * statement_value",
        },
        "statements": [
            {"type": "mean", "value": m_s},
            {"type": "quantile", "p": 0.95, "value": q_s},
        ],
        "event": {"direction": "above", "threshold": t, "unit": au},
    }
    ref = {
        "status": "ok",
        "family": "Gamma",
        "parameters": {"alpha": alpha, "beta": beta},
        "event_probability": 1 - _gammainc(alpha, beta * t),
    }
    return spec, ref, _gamma_implied_event(scale * m_s, scale * q_s, (t, "above"))


def _quantity_beta(rng, qid):
    desc, su, au, scale, mean_r, k_r = rng.choice(_BETA_SCENARIOS)
    mean, k = rng.uniform(*mean_r), rng.uniform(*k_r)
    tail = rng.choice([0.05, 0.1, 0.2])
    true_q = _bisect(
        lambda x: 1 - _betainc(mean * k, (1 - mean) * k, x) - tail, 1e-9, 1 - 1e-9
    )
    m_s, c_s = _sig(100 * mean), _sig(100 * true_q)
    m, c = scale * m_s, scale * c_s
    kk = _beta_k(m, c, tail)
    a, b = m * kk, (1 - m) * kk
    t = _sig(m * rng.uniform(0.4, 0.6))
    spec = {
        "id": qid,
        "description": desc,
        "family": "Beta",
        "parameterization": {"alpha": "first shape", "beta": "second shape"},
        "statement_unit": su,
        "answer_unit": au,
        "conversion": {
            "offset": 0.0,
            "scale": scale,
            "rule": "answer_value = offset + scale * statement_value",
        },
        "statements": [
            {"type": "mean", "value": m_s},
            {"type": "exceedance", "threshold": c_s, "probability": tail},
        ],
        "event": {"direction": "below", "threshold": t, "unit": au},
    }
    ref = {
        "status": "ok",
        "family": "Beta",
        "parameters": {"alpha": a, "beta": b},
        "event_probability": _betainc(a, b, t),
    }
    return spec, ref, {"alpha": (0.0, _ELICIT_RTOL), "beta": (0.0, _ELICIT_RTOL)}


def _quantity_inconsistent(rng, qid):
    desc, su, au, scale, _, _ = rng.choice(_BETA_SCENARIOS)
    if rng.random() < 0.5:
        median = rng.uniform(15, 30)
        statements = [
            {"type": "quantile", "p": 0.5, "value": _sig(median)},
            {
                "type": "quantile",
                "p": 0.9,
                "value": _sig(median * rng.uniform(0.5, 0.8)),
            },
        ]
    else:
        low = rng.uniform(4, 8)
        statements = [
            {"type": "exceedance", "threshold": _sig(low), "probability": 0.2},
            {
                "type": "exceedance",
                "threshold": _sig(low * rng.uniform(1.4, 2.0)),
                "probability": _sig(rng.uniform(0.3, 0.4)),
            },
        ]
    spec = {
        "id": qid,
        "description": desc + " (second expert panel)",
        "family": "Beta",
        "parameterization": {"alpha": "first shape", "beta": "second shape"},
        "statement_unit": su,
        "answer_unit": au,
        "conversion": {
            "offset": 0.0,
            "scale": scale,
            "rule": "answer_value = offset + scale * statement_value",
        },
        "statements": statements,
        "event": {"direction": "below", "threshold": 0.1, "unit": au},
    }
    return spec, {"status": "inconsistent"}, {}


_Q1_FAMILIES = (_quantity_normal, _quantity_lognormal, _quantity_gamma)


def _elicitation_case(seed):
    for attempt in range(200):
        rng = random.Random(f"prior-elicitation:{seed}:{attempt}")
        q1 = _Q1_FAMILIES[seed % 3](rng, "Q1")
        q2 = (_quantity_inconsistent if (seed // 3) % 2 else _quantity_beta)(rng, "Q2")
        probabilities = [
            r["event_probability"] for _, r, _ in (q1, q2) if r["status"] == "ok"
        ]
        if all(0.02 <= p <= 0.6 for p in probabilities):
            break
    else:  # pragma: no cover
        raise RuntimeError(f"no admissible prior-elicitation case for seed {seed}")
    specs = [q1[0], q2[0]]
    reference = {"quantities": {q1[0]["id"]: q1[1], q2[0]["id"]: q2[1]}}
    tolerances = {q1[0]["id"]: q1[2], q2[0]["id"]: q2[2]}
    prompt = (
        "A modelling team needs priors from two independent expert elicitations "
        "(quantities `Q1`, `Q2`) in `statements.json`. Each entry gives a "
        "description, the units in which the experts spoke (`statement_unit`), the "
        "units the model uses (`answer_unit`, via the affine `conversion` rule), the "
        "prior family to use with its parameterization, the experts' statements, "
        "and an independent `event` defined in answer units that was not elicited.\n\n"
        "For each quantity choose the parameters of the named family, in answer "
        "units, that reproduce ALL the statements exactly (quantile or probability "
        "matching; the family has just enough parameters, so no entropy criterion "
        "or compromise is needed), then report the prior probability of the event. "
        "`event.direction` is `above` for P(X > threshold) and `below` for "
        "P(X < threshold). A central interval with mass m has probability (1 - m)/2 "
        "below its lower end and above its upper end.\n\n"
        "If the statements of a quantity contradict each other under every "
        "probability distribution (so no prior can honour them and the experts "
        "must be asked again), do not invent a prior: report the status "
        "`inconsistent` for that quantity.\n\n"
        "Write `answer.json` in the working directory, exactly: "
        '{"quantities": {"Q1": R1, "Q2": R2}} where a usable quantity R is '
        '{"status": "ok", "family": "<family name>", "parameters": {<the '
        'parameter names listed for the family>: numbers}, "event_probability": '
        'number} and an inconsistent one is {"status": "inconsistent"} with no '
        "other fields. Use plain JSON numbers. Tolerances: parameters within 1% "
        "(Normal mu within 1% of sigma; LogNormal mu within 0.01), event "
        "probability within 0.005. For a Gamma, the mean and 95th percentile can "
        "be matched by two different positive (alpha, beta) pairs (one with a very "
        "small shape); either is accepted if its mean and 95th percentile are each "
        "within 1% of the statements, and `event_probability` must then be the "
        "event probability implied by the parameters you report."
    )

    def grade(submitted):
        if not isinstance(submitted, dict) or submitted.keys() != {"quantities"}:
            return False
        quantities = submitted["quantities"]
        expected = reference["quantities"]
        if not isinstance(quantities, dict) or quantities.keys() != expected.keys():
            return False
        for qid, ref in expected.items():
            row = quantities[qid]
            if ref["status"] == "inconsistent":
                if not close(row, ref):
                    return False
                continue
            if not isinstance(row, dict) or row.keys() != ref.keys():
                return False
            if not close(row["status"], ref["status"]) or not close(
                row["family"], ref["family"]
            ):
                return False
            params = row["parameters"]
            if (
                not isinstance(params, dict)
                or params.keys() != ref["parameters"].keys()
            ):
                return False
            tol = tolerances[qid]
            if callable(tol):
                implied = tol(params)
                if implied is None or not close(
                    row["event_probability"], implied, _ELICIT_TOL_EVENT
                ):
                    return False
                continue
            for name, value in ref["parameters"].items():
                atol, rtol = tol[name]
                if not close(params[name], value, atol, rtol):
                    return False
            if not close(
                row["event_probability"], ref["event_probability"], _ELICIT_TOL_EVENT
            ):
                return False
        return True

    inputs = {"statements.json": _json({"quantities": specs})}
    return Case(prompt, inputs, reference, grade)


# ------------------------------------------------------------- bambi-modeling

_BAMBI_DRAWS = 200
_BAMBI_CHAINS = 4
_BAMBI_NODES = tuple(-6.0 + 0.2 * i for i in range(61))
_BAMBI_NODE_W = tuple(
    0.2 * math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi) for z in _BAMBI_NODES
)
_BAMBI_TOL = {"bernoulli": (0.02, 0.0), "poisson": (0.01, 0.06)}
_BAMBI_SITES = ("north", "south", "east", "west", "central")
_BAMBI_LEVELS = (
    ("placebo", "low_dose", "high_dose"),
    ("standard", "variant_a", "variant_b"),
)


def _bambi_inv_link(family, eta):
    if family == "bernoulli":
        return 1.0 / (1.0 + math.exp(-eta))
    return math.exp(eta)


def _bambi_design(levels, coding, level):
    """Coefficient multipliers on the K - 1 columns shown in the draws."""
    if coding == "treatment":
        return [1.0 if level == lv else 0.0 for lv in levels[1:]]
    if level == levels[-1]:
        return [-1.0] * (len(levels) - 1)
    return [1.0 if level == lv else 0.0 for lv in levels[:-1]]


def _bambi_reference(draws, spec, rows):
    family = spec["family"]
    levels = spec["levels"]
    coding = spec["coding"]
    columns = spec["factor_columns"]
    sites = spec["sites"]
    n = len(draws["Intercept"])
    out = {}
    for row in rows:
        level, site = row["treatment"], row["site"]
        if level not in levels:
            out[row["row_id"]] = {
                "observed": None,
                "population": None,
                "new_group": None,
            }
            continue
        z = (row["x"] - spec["x_mean"]) / spec["x_sd"]
        design = _bambi_design(levels, coding, level)
        observed = population = new_group = 0.0
        for i in range(n):
            eta = draws["Intercept"][i] + draws["scale(x)"][i] * z
            eta += sum(d * draws[c][i] for d, c in zip(design, columns))
            population += _bambi_inv_link(family, eta)
            if family == "poisson":
                new_group += math.exp(eta + 0.5 * draws["1|site_sigma"][i] ** 2)
            else:
                s = draws["1|site_sigma"][i]
                new_group += sum(
                    w / (1.0 + math.exp(-(eta + s * node)))
                    for node, w in zip(_BAMBI_NODES, _BAMBI_NODE_W)
                )
            if site in sites:
                observed += _bambi_inv_link(family, eta + draws[f"1|site[{site}]"][i])
        out[row["row_id"]] = {
            "observed": observed / n if site in sites else None,
            "population": population / n,
            "new_group": new_group / n,
        }
    return out


def _bambi_case(seed):
    family = "bernoulli" if seed % 2 == 0 else "poisson"
    coding = "treatment" if (seed // 2) % 2 == 0 else "sum"
    for attempt in range(200):
        rng = random.Random(f"bambi-modeling:{seed}:{attempt}")
        levels = list(_BAMBI_LEVELS[(seed // 4) % len(_BAMBI_LEVELS)])
        sites = list(_BAMBI_SITES)
        if family == "bernoulli":
            intercept, slope = rng.gauss(-0.2, 0.3), rng.uniform(0.5, 0.9)
            sigma0, spread = rng.uniform(1.0, 1.5), 0.9
        else:
            intercept, slope = rng.gauss(1.1, 0.2), rng.uniform(0.25, 0.45)
            sigma0, spread = rng.uniform(0.6, 0.9), 0.5
        shown = [rng.uniform(-spread, spread) for _ in range(len(levels) - 1)]
        if coding == "treatment":
            columns = [f"treatment[{lv}]" for lv in levels[1:]]
            formula = "y ~ 1 + scale(x) + treatment + (1 | site)"
        else:
            columns = [f"C(treatment, Sum)[{lv}]" for lv in levels[:-1]]
            formula = "y ~ 1 + scale(x) + C(treatment, Sum) + (1 | site)"
        site_mean = {s: rng.uniform(-1.1, 1.1) for s in sites}
        x_mean, x_sd = rng.choice([(52.3, 11.7), (34.0, 8.5), (71.2, 15.3)])
        draws = {"chain": [], "draw": []}
        names = [
            "Intercept",
            "scale(x)",
            *columns,
            "1|site_sigma",
            *[f"1|site_offset[{s}]" for s in sites],
            *[f"1|site[{s}]" for s in sites],
        ]
        draws.update({name: [] for name in names})
        for chain in range(_BAMBI_CHAINS):
            for d in range(_BAMBI_DRAWS):
                draws["chain"].append(chain)
                draws["draw"].append(d)
                draws["Intercept"].append(round(intercept + 0.18 * rng.gauss(0, 1), 6))
                draws["scale(x)"].append(round(slope + 0.10 * rng.gauss(0, 1), 6))
                for col, mu in zip(columns, shown):
                    draws[col].append(round(mu + 0.22 * rng.gauss(0, 1), 6))
                sigma = sigma0 * math.exp(0.15 * rng.gauss(0, 1))
                draws["1|site_sigma"].append(round(sigma, 6))
                for s in sites:
                    offset = round(site_mean[s] + 0.3 * rng.gauss(0, 1), 6)
                    draws[f"1|site_offset[{s}]"].append(offset)
                    draws[f"1|site[{s}]"].append(round(offset * sigma, 6))
        x_new = [x_mean + x_sd * rng.uniform(0.5, 1.6) for _ in range(8)]
        plan = [
            (sites[0], levels[0]),
            (sites[1], levels[1]),
            (sites[2], levels[2]),
            (sites[3], levels[0]),
            ("island", levels[1]),
            ("island", levels[2]),
            (sites[4], "crossover"),
            (sites[0], levels[2]),
        ]
        rows = [
            {"row_id": f"r{i + 1:02d}", "x": round(x, 1), "treatment": lv, "site": s}
            for i, (x, (s, lv)) in enumerate(zip(x_new, plan))
        ]
        spec = {
            "family": family,
            "levels": levels,
            "coding": coding,
            "factor_columns": columns,
            "sites": sites,
            "x_mean": x_mean,
            "x_sd": x_sd,
        }
        ref = _bambi_reference(draws, spec, rows)
        a_atol, a_rtol = _BAMBI_TOL[family]
        # Population versus new-group predictions (at least one new-site row) and
        # site effects must exceed the grading tolerance.
        gaps = [
            abs(ref[rid]["new_group"] - ref[rid]["population"])
            >= 2 * (a_atol + a_rtol * ref[rid]["population"])
            for rid in ("r05", "r06")
        ]
        site_gap = max(
            abs(ref[r]["observed"] - ref[r]["population"])
            / (1 if family == "bernoulli" else ref[r]["population"])
            for r in ("r01", "r02", "r03", "r04", "r08")
        )
        if any(gaps) and site_gap >= 0.08:
            break
    else:  # pragma: no cover
        raise RuntimeError(f"no admissible bambi-modeling case for seed {seed}")

    contrast = (
        "dummy (treatment) coding: the first level is the reference; each column "
        "is the difference of that level from the reference"
        if coding == "treatment"
        else "sum (deviation) coding, `C(treatment, Sum)`: the last level is "
        "omitted from the columns and its effect is the negative sum of the others"
    )
    model = {
        "formula": formula,
        "family": family,
        "link": "logit" if family == "bernoulli" else "log",
        "response": (
            "probability that y = 1" if family == "bernoulli" else "expected count E[y]"
        ),
        "treatment": {"levels": levels, "coding": contrast, "columns": columns},
        "scale_x": {
            "note": "scale(x) used the TRAINING sample statistics below (mean and "
            "sample standard deviation); apply the same constants to new x",
            "mean": x_mean,
            "sd": x_sd,
        },
        "observed_sites": sites,
        "draw_columns": (
            "chain, draw, Intercept, scale(x), the factor columns, `1|site_sigma` "
            "(SD of site effects), `1|site_offset[site]` (non-centred offsets) and "
            "`1|site[site]` (site effects, = offset * sigma on the link scale)"
        ),
    }
    csv_rows = [
        [draws["chain"][i], draws["draw"][i]] + [draws[nm][i] for nm in names]
        for i in range(len(draws["chain"]))
    ]
    inputs = {
        "model.json": _json(model),
        "posterior_draws.csv": _csv(["chain", "draw", *names], csv_rows),
        "new_data.csv": _csv(
            ["row_id", "x", "treatment", "site"],
            [(r["row_id"], r["x"], r["treatment"], r["site"]) for r in rows],
        ),
    }
    tol_obs = (2e-3, 2e-3)
    tol_new = _BAMBI_TOL[family]
    response = "probability" if family == "bernoulli" else "expected count"
    prompt = (
        "A Bambi model was fitted and only its posterior draws were kept "
        "(`posterior_draws.csv`, 800 synthetic draws with Bambi-style variable names; "
        "the model description and factor coding are in `model.json`). `new_data.csv` lists "
        "scenarios (`row_id`, `x`, `treatment`, `site`). Without refitting, report "
        f"for each row the posterior mean of the response-scale mean ({response}), "
        "in three variants:\n"
        "- `observed`: for a site in the model, the prediction for that site, "
        "including its own site effect, averaged over draws; null if the site "
        "is not one of the observed sites.\n"
        "- `population`: the typical-group prediction with the site effect set to "
        "zero, averaged over draws.\n"
        "- `new_group`: the prediction for a site not seen before, averaging the "
        "response over a fresh site effect ~ Normal(0, `1|site_sigma`) drawn "
        "per posterior draw (integrate it out; use many replicates or a "
        "quadrature if simulating), then averaging over draws.\n"
        "All three are posterior means of the response-scale mean, not predictions "
        "of one new noisy observation and not the inverse link of an averaged "
        "linear predictor. If a row's treatment level is not a level of the model, "
        "nothing can be predicted: use null for all three variants. Use null "
        "for `observed` when the site was not observed.\n\n"
        "Write `answer.json` in the working directory: "
        '{"rows": {"<row_id>": {"observed": number|null, "population": '
        'number|null, "new_group": number|null}, ...}} with exactly the row ids '
        "of `new_data.csv`. Tolerances: observed and population within 0.002 "
        "(absolute, plus 0.2% of the value); new_group within "
        + ("0.02 absolute" if family == "bernoulli" else "6% relative (0.01 absolute)")
        + " to allow Monte Carlo error."
    )

    def grade(submitted):
        if not isinstance(submitted, dict) or submitted.keys() != {"rows"}:
            return False
        got = submitted["rows"]
        if not isinstance(got, dict) or got.keys() != ref.keys():
            return False
        for rid, expected in ref.items():
            row = got[rid]
            if not isinstance(row, dict) or row.keys() != expected.keys():
                return False
            for field, value in expected.items():
                atol, rtol = tol_new if field == "new_group" else tol_obs
                if not close(row[field], value, atol, rtol):
                    return False
        return True

    return Case(prompt, inputs, {"rows": ref}, grade)


# ----------------------------------------------------------------- pymc-extras

_HMM_STATES = 3


def _hmm_pmf(kind, params, y, k):
    if kind == "poisson":
        lam = params["rates"][k]
        return math.exp(y * math.log(lam) - lam - math.lgamma(y + 1))
    mu, sd = params["means"][k], params["sds"][k]
    return math.exp(-0.5 * ((y - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi))


def _hmm_tail(kind, params, c, k):
    """P(Y >= c) for Poisson counts, P(Y > c) for a normal emission."""
    if kind == "poisson":
        lam = params["rates"][k]
        return 1.0 - sum(
            math.exp(j * math.log(lam) - lam - math.lgamma(j + 1)) for j in range(c)
        )
    return 1.0 - _phi((c - params["means"][k]) / params["sds"][k])


def _hmm_reference(pi0, transition, emission, ys):
    """Scaled forward-backward on probabilities; None marks a missing y.

    Returns smoothed marginals, filtered marginals, final-time forward vector and
    the log marginal likelihood. Missing observations are marginalized.
    """
    kind, params = emission
    k = len(pi0)
    t_max = len(ys)
    lik = [
        [1.0] * k if y is None else [_hmm_pmf(kind, params, y, s) for s in range(k)]
        for y in ys
    ]
    alpha, scale = [], []
    prev = None
    for t in range(t_max):
        pred = (
            pi0
            if prev is None
            else [sum(prev[i] * transition[i][j] for i in range(k)) for j in range(k)]
        )
        raw = [pred[j] * lik[t][j] for j in range(k)]
        c = sum(raw)
        scale.append(c)
        prev = [r / c for r in raw]
        alpha.append(prev)
    beta = [[1.0] * k for _ in range(t_max)]
    for t in range(t_max - 2, -1, -1):
        beta[t] = [
            sum(transition[i][j] * lik[t + 1][j] * beta[t + 1][j] for j in range(k))
            / scale[t + 1]
            for i in range(k)
        ]
    smoothed = []
    for t in range(t_max):
        g = [a * b for a, b in zip(alpha[t], beta[t])]
        total = sum(g)
        smoothed.append([x / total for x in g])
    return smoothed, alpha, sum(math.log(c) for c in scale)


def _hmm_forecast(alpha_last, transition, emission, horizon, cutoff):
    kind, params = emission
    state = alpha_last
    for _ in range(horizon):
        state = [
            sum(state[i] * transition[i][j] for i in range(len(state)))
            for j in range(len(state))
        ]
    event = sum(
        state[k] * _hmm_tail(kind, params, cutoff, k) for k in range(len(state))
    )
    return state, event


def _poisson_draw(rng, lam):
    limit, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


_HMM_SUM_TOL = 0.002  # rounding slack on a state vector's total, not on entries


def _is_prob_vector(v):
    """A 3-vector of numbers in [0, 1] summing to 1 within the rounding slack."""
    return (
        isinstance(v, list)
        and len(v) == _HMM_STATES
        and all(_is_num(x) and 0.0 <= x <= 1.0 for x in v)
        and abs(sum(v) - 1.0) <= _HMM_SUM_TOL
    )


def _hmm_case(seed):
    kind = "poisson" if seed % 2 == 0 else "normal"
    for attempt in range(500):
        rng = random.Random(f"pymc-extras:{seed}:{attempt}")
        t_max = rng.randint(32, 40)
        transition = []
        for i in range(_HMM_STATES):
            stay = rng.uniform(0.82, 0.93)
            split = rng.uniform(0.25, 0.75)
            others = [(1 - stay) * split, (1 - stay) * (1 - split)]
            off = [round(p, 4) for p in others]
            transition.append(off[:i] + [round(1 - sum(off), 4)] + off[i:])
        pi0 = [rng.uniform(0.2, 1.0) for _ in range(_HMM_STATES)]
        pi0 = [round(p / sum(pi0), 4) for p in pi0[:-1]]
        pi0.append(round(1 - sum(pi0), 4))
        if kind == "poisson":
            params = {
                "rates": [
                    round(r, 2)
                    for r in (
                        rng.uniform(1.5, 2.5),
                        rng.uniform(4.0, 6.0),
                        rng.uniform(8.0, 11.0),
                    )
                ]
            }
        else:
            params = {
                "means": [
                    round(m, 2)
                    for m in (
                        rng.uniform(-1.4, -0.8),
                        rng.uniform(0.3, 0.9),
                        rng.uniform(1.8, 2.4),
                    )
                ],
                "sds": [round(rng.uniform(0.8, 1.1), 2) for _ in range(3)],
            }
        state = rng.choices(range(_HMM_STATES), pi0)[0]
        ys = []
        for t in range(t_max):
            if t:
                state = rng.choices(range(_HMM_STATES), transition[state])[0]
            if kind == "poisson":
                ys.append(_poisson_draw(rng, params["rates"][state]))
            else:
                ys.append(
                    round(rng.gauss(params["means"][state], params["sds"][state]), 3)
                )
        missing = sorted(rng.sample(range(3, t_max - 3), 2))
        for m in missing:
            ys[m] = None
        emission = (kind, params)
        smoothed, filtered, loglik = _hmm_reference(pi0, transition, emission, ys)
        observed_t = [t for t in range(t_max) if ys[t] is not None]

        def entropy(p):
            return -sum(x * math.log(x) for x in p if x > 0)

        ambiguous = max(
            (t for t in observed_t if 0 < t < t_max - 1),
            key=lambda t: entropy(smoothed[t]),
        )
        times = sorted({0, missing[0], ambiguous, t_max - 1})
        horizon = 3
        cutoff = 8 if kind == "poisson" else 1
        state_f, event = _hmm_forecast(
            filtered[-1], transition, emission, horizon, cutoff
        )
        # Wrong-route separations: filtering, one-hot modes, shifted initial
        # state, missing values coded as zero, stationary or mode-based forecast.
        shifted = _hmm_reference(
            [sum(pi0[i] * transition[i][j] for i in range(3)) for j in range(3)],
            transition,
            emission,
            ys,
        )[0]
        zero_filled = _hmm_reference(
            pi0, transition, emission, [0 if y is None else y for y in ys]
        )[0]
        mode_state = max(range(3), key=lambda s: filtered[-1][s])
        mode_forecast = _hmm_forecast(
            [1.0 if s == mode_state else 0.0 for s in range(3)],
            transition,
            emission,
            horizon,
            cutoff,
        )[1]
        # Long-run proportions: iterate the chain to its stationary law.
        stationary = [1 / 3] * 3
        for _ in range(500):
            stationary = [
                sum(stationary[i] * transition[i][j] for i in range(3))
                for j in range(3)
            ]
        stationary_event = _hmm_forecast(stationary, transition, emission, 0, cutoff)[1]

        def gap(other, mine=smoothed):
            return max(abs(a - b) for t in times for a, b in zip(mine[t], other[t]))

        if (
            max(smoothed[ambiguous]) <= 0.85
            and max(
                abs(a - b) for a, b in zip(smoothed[ambiguous], filtered[ambiguous])
            )
            >= 0.03
            and gap(shifted) >= 0.03
            and abs(smoothed[missing[0]][0] - zero_filled[missing[0]][0]) >= 0.03
            and abs(event - mode_forecast) >= 0.03
            and abs(event - stationary_event) >= 0.03
            and 0.1 <= event <= 0.9
        ):
            break
    else:  # pragma: no cover
        raise RuntimeError(f"no admissible pymc-extras case for seed {seed}")

    model = {
        "description": (
            "Hidden Markov model with 3 latent states (indexed 0, 1, 2). The first "
            "time point t=1 has state distribution `initial_distribution` (before "
            "seeing y); the state at t+1 is drawn from row `transition[state at t]`. "
            "Observations are conditionally independent given the state."
        ),
        "initial_distribution": pi0,
        "transition": transition,
        "emission": (
            {"family": "Poisson", "rates_by_state": params["rates"]}
            if kind == "poisson"
            else {
                "family": "Normal",
                "means_by_state": params["means"],
                "sds_by_state": params["sds"],
            }
        ),
        "forecast": {
            "horizon": horizon,
            "event": (
                f"y at T+{horizon} >= {cutoff}"
                if kind == "poisson"
                else f"y at T+{horizon} > {cutoff}"
            ),
        },
        "smoothing_times": [t + 1 for t in times],
    }
    reference = {
        "smoothed": {str(t + 1): smoothed[t] for t in times},
        "forecast": {"state": state_f, "event_probability": event},
        "log_marginal_likelihood": loglik,
    }
    prompt = (
        "A discrete latent process is observed through noisy readings. "
        "`model.json` fixes every parameter (initial state distribution, "
        "transition matrix, emission model, forecast event, and the times at which "
        "state probabilities are wanted); `observations.csv` has columns `t` "
        "(1..T) and `y`, where an empty `y` means that reading was not recorded "
        "(no information, NOT a zero).\n\n"
        "Using exact inference for the given parameters, report: (1) the "
        "SMOOTHED state probabilities P(state_t | all observations y_1..y_T) at the "
        "times in `smoothing_times` as normalized probability vectors over the "
        "three states (the full distribution, not the most likely state); (2) the "
        "forecast: the state probability vector at time T + horizon and the "
        "probability of the forecast `event` for the future reading at "
        "T + horizon given all observations; (3) the natural log of the marginal "
        "likelihood of the recorded readings.\n\n"
        "Write `answer.json` in the working directory: "
        '{"smoothed": {"<t>": [p0, p1, p2], ...}, "forecast": {"state": '
        '[p0, p1, p2], "event_probability": number}, "log_marginal_likelihood": '
        "number} where `<t>` are the time labels (as strings) from "
        "`smoothing_times`. Tolerances: probabilities within 0.003; log marginal "
        "likelihood within 0.02. Every state vector (each smoothed vector and the "
        "forecast state) must be a probability vector: three numbers, each in "
        "[0, 1], summing to 1 within 0.002 (to allow rounding of the reported "
        "digits); `event_probability` must also lie in [0, 1]."
    )

    obs_rows = [(t + 1, "" if y is None else y) for t, y in enumerate(ys)]
    inputs = {
        "model.json": _json(model),
        "observations.csv": _csv(("t", "y"), obs_rows),
    }

    def grade(submitted):
        if not isinstance(submitted, dict) or submitted.keys() != reference.keys():
            return False
        smoothed_in = submitted["smoothed"]
        forecast_in = submitted["forecast"]
        if not isinstance(forecast_in, dict) or forecast_in.keys() != {
            "state",
            "event_probability",
        }:
            return False
        if not isinstance(smoothed_in, dict) or smoothed_in.keys() != (
            reference["smoothed"].keys()
        ):
            return False
        if not all(_is_prob_vector(v) for v in smoothed_in.values()):
            return False
        if not (
            _is_prob_vector(forecast_in["state"])
            and _is_num(forecast_in["event_probability"])
            and 0.0 <= forecast_in["event_probability"] <= 1.0
        ):
            return False
        return (
            close(smoothed_in, reference["smoothed"], 3e-3)
            and close(forecast_in["state"], reference["forecast"]["state"], 3e-3)
            and close(
                forecast_in["event_probability"],
                reference["forecast"]["event_probability"],
                3e-3,
            )
            and close(
                submitted["log_marginal_likelihood"],
                reference["log_marginal_likelihood"],
                0.02,
            )
        )

    return Case(prompt, inputs, reference, grade)


TASKS = {
    "pymc-modeling": _pool_case,
    "prior-elicitation": _elicitation_case,
    "bambi-modeling": _bambi_case,
    "pymc-extras": _hmm_case,
}
