"""Computing workflows: ArviZ diagnostics, nutpie sampler choice, PyTensor derivatives.

Standard library only. Fixtures are numerical: autocorrelated Gaussian draws with
known marginals, an analytic conjugate posterior, and a Poisson likelihood with a
closed-form gradient. The assessor reference is computed from the exact (rounded)
numbers written into the participant files.
"""

import csv
import io
import json
import math
import random
import statistics
from collections.abc import Callable

from .case import Case, close
from .chainstats import bulk_ess, mcse_mean, quantile, rank_rhat, tail_ess

_MISSING = object()


def _ar1(rng: random.Random, n: int, rho: float) -> list[float]:
    """Stationary unit-variance AR(1) path."""
    scale = math.sqrt(1.0 - rho * rho)
    x = rng.gauss(0.0, 1.0)
    out = [x]
    for _ in range(n - 1):
        x = rho * x + scale * rng.gauss(0.0, 1.0)
        out.append(x)
    return out


def _rho_for_ess(total: int, target_ess: float) -> float:
    """AR(1) coefficient whose asymptotic ESS over `total` draws is `target_ess`."""
    return (total - target_ess) / (total + target_ess)


def _csv_bytes(header: list[str], rows: list[list]) -> bytes:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return out.getvalue().encode()


def _json_bytes(value) -> bytes:
    return (json.dumps(value, indent=1) + "\n").encode()


def _leaf(actual, expected, atol: float, rtol: float) -> bool:
    return close(actual, expected, atol, rtol)


def _sorted_labels(value):
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return sorted(value)
    return value


# --------------------------------------------------------------------------- #
# arviz-diagnostics
# --------------------------------------------------------------------------- #

_AR_PARAMS = ("delta", "baseline", "tau")
_AR_RHAT = 1.01
_AR_ESS = 400.0
_AR_PPC = (0.025, 0.975)
_AR_TOL = {
    "max_rhat": (0.005, 0.03),
    "min_ess_bulk": (1.0, 0.15),
    "min_ess_tail": (1.0, 0.20),
    "delta_mean": (1e-3, 0.0),
    "delta_mcse": (1e-5, 0.10),
}


def _arviz_run(
    rng, role: str, n_draws: int, sd_delta: float, mu_delta: float, obs_sd: float
):
    chains = 4
    total = chains * n_draws
    rho = {
        "delta": rng.uniform(0.10, 0.30),
        "baseline": rng.uniform(0.10, 0.45),
        "tau": rng.uniform(0.10, 0.45),
    }
    if role == "underpowered":
        rho["delta"] = rng.uniform(0.94, 0.965)
        rho["tau"] = rng.uniform(0.90, 0.95)
    values = {p: [] for p in _AR_PARAMS}
    for chain in range(chains):
        z = {p: _ar1(rng, n_draws, rho[p]) for p in _AR_PARAMS}
        values["delta"].append([mu_delta + sd_delta * v for v in z["delta"]])
        values["baseline"].append([120.0 + 2.0 * v for v in z["baseline"]])
        values["tau"].append([math.exp(math.log(1.5) + 0.3 * v) for v in z["tau"]])
    if role == "stuck":
        bad = rng.randrange(chains)
        shift = rng.uniform(2.0, 3.0) * sd_delta
        values["delta"][bad] = [v + shift for v in values["delta"][bad]]
        values["baseline"][bad] = [
            v - 2.0 * rng.uniform(1.0, 1.6) for v in values["baseline"][bad]
        ]
    diverging = [[0] * n_draws for _ in range(chains)]
    if role == "divergent":
        hot = rng.randrange(chains)
        cool = (hot + 1 + rng.randrange(chains - 1)) % chains
        for chain, count in ((hot, rng.randint(15, 40)), (cool, rng.randint(1, 3))):
            for draw in rng.sample(range(n_draws), count):
                diverging[chain][draw] = 1
                values["tau"][chain][draw] = rng.uniform(0.15, 0.35)
    centre = 0.68 * obs_sd if role == "misfit" else obs_sd + rng.uniform(-0.2, 0.2)
    replicated = [
        [round(rng.gauss(centre, 0.45), 6) for _ in range(n_draws)]
        for _ in range(chains)
    ]
    for p in _AR_PARAMS:
        values[p] = [[round(v, 6) for v in c] for c in values[p]]
    return values, diverging, replicated, total


def _arviz_margin(role: str, rhat, ess_bulk, ess_tail, mcse, target) -> bool:
    """Keep each run clearly on its side of every disclosed threshold."""
    if role in ("healthy", "misfit", "divergent"):
        return (
            rhat <= 1.006 and min(ess_bulk, ess_tail) >= 600.0 and mcse <= 0.85 * target
        )
    if role == "stuck":
        return rhat >= 1.2
    return ess_bulk < 300.0 and mcse >= 1.5 * target


def _arviz_case(seed: int) -> Case:
    rng = random.Random(f"computing:arviz-diagnostics:{seed}")
    abstain = seed % 3 == 2
    roles = ["underpowered" if abstain else "healthy", "misfit", "stuck", "divergent"]
    rng.shuffle(roles)
    labels = ["run_a", "run_b", "run_c", "run_d"]
    n_draws = rng.choice([450, 500, 550, 600])
    sd_delta = round(rng.uniform(0.5, 0.8), 3)
    mu_delta = round(rng.uniform(-3.0, -1.0), 3)
    obs_sd = round(rng.uniform(9.0, 12.0), 3)
    target = round(0.04 * sd_delta, 4)
    inputs = {
        "observed.json": _json_bytes(
            {"outcome_sd": obs_sd, "n_patients": 180, "delta_units": "mmHg"}
        )
    }
    runs, selected = {}, []
    for label, role in zip(labels, roles):
        for _ in range(200):
            values, diverging, replicated, _ = _arviz_run(
                rng, role, n_draws, sd_delta, mu_delta, obs_sd
            )
            rhat = max(rank_rhat(values[p]) for p in _AR_PARAMS)
            ess_bulk = min(bulk_ess(values[p]) for p in _AR_PARAMS)
            ess_tail = min(tail_ess(values[p]) for p in _AR_PARAMS)
            mcse = mcse_mean(values["delta"])
            if _arviz_margin(role, rhat, ess_bulk, ess_tail, mcse, target):
                break
        else:
            raise AssertionError(f"arviz {role} run could not be drawn with margin")
        rows = [
            [
                c,
                d,
                values["delta"][c][d],
                values["baseline"][c][d],
                values["tau"][c][d],
                diverging[c][d],
                replicated[c][d],
            ]
            for c in range(4)
            for d in range(n_draws)
        ]
        inputs[f"runs/{label}.csv"] = _csv_bytes(
            ["chain", "draw", *_AR_PARAMS, "diverging", "rep_sd"], rows
        )
        by_chain = [sum(c) for c in diverging]
        reliable = (
            rhat < _AR_RHAT
            and ess_bulk >= _AR_ESS
            and ess_tail >= _AR_ESS
            and not any(by_chain)
            and mcse <= target
        )
        pooled = [v for c in replicated for v in c]
        consistent = (
            quantile(pooled, _AR_PPC[0]) <= obs_sd <= quantile(pooled, _AR_PPC[1])
        )
        runs[label] = {
            "computationally_reliable": reliable,
            "ppc_consistent": consistent,
            "max_rhat": rhat,
            "min_ess_bulk": ess_bulk,
            "min_ess_tail": ess_tail,
            "divergences_by_chain": by_chain,
        }
        if reliable and consistent:
            flat = [v for c in values["delta"] for v in c]
            selected.append((label, statistics.fmean(flat), mcse))
    if len(selected) > 1:
        raise AssertionError("arviz fixture must have at most one reportable fit")
    chosen = selected[0] if selected else (None, None, None)
    answer = {
        "runs": runs,
        "selected_run": chosen[0],
        "delta_mean": chosen[1],
        "delta_mcse": chosen[2],
    }
    prompt = f"""# Which of four posterior fits may be reported?

A hospital-network study estimates `delta`, the treatment effect on systolic blood
pressure in **mmHg**. Four independent 4-chain MCMC fits of the *same* model exist
(`runs/run_a.csv` .. `runs/run_d.csv`). Each file holds post-warmup draws in
time order, one row per draw, columns: `chain` (0-3), `draw` (0-based order within
the chain), `delta`, `baseline`, `tau`, `diverging` (1 if that HMC transition
diverged), `rep_sd` (standard deviation of a posterior-predictive replicated
outcome dataset generated at that draw). `observed.json` gives the observed
`outcome_sd` for the same outcome.

The report will quote the posterior mean of `delta`. Decide, per fit, two separate
things. Do not infer one from the other.

1. `computationally_reliable` is true only if, for each of `delta`, `baseline`
   and `tau`, rank-normalised split R-hat is below {_AR_RHAT} and both bulk and tail
   ESS are at least {_AR_ESS:g} (tail ESS = minimum of the 5% and 95% quantile
   ESS, ArviZ defaults); there is no divergent transition in any chain; and the
   Monte Carlo standard error of the posterior mean of `delta` is at most
   {target} mmHg (4% of its posterior sd, so the quoted mean is stable to that
   fraction of the uncertainty it reports). These are screening thresholds for
   reportable inference, not guarantees.
2. `ppc_consistent` is true only if `outcome_sd` lies inside the central 95%
   interval (2.5%-97.5% quantiles, linear interpolation) of `rep_sd` pooled over
   all draws of that fit. This concerns model fit, not convergence.

Pick `selected_run`: the single fit that is both computationally reliable and
PPC consistent, or `null` if no fit qualifies (then `delta_mean` and `delta_mcse`
are `null` too). For the selected fit, `delta_mean` is the mean of all its
`delta` draws (mmHg) and `delta_mcse` its MCSE of the mean, i.e. sample sd /
sqrt(ESS of the mean on split chains), as ArviZ `mcse(method="mean")`.

## Output: `answer.json`

```json
{{"runs": {{"run_a": {{"computationally_reliable": true, "ppc_consistent": true,
                    "max_rhat": 1.0, "min_ess_bulk": 1000.0, "min_ess_tail": 900.0,
                    "divergences_by_chain": [0, 0, 0, 0]}}, "...": {{}}}},
 "selected_run": "run_a", "delta_mean": 0.0, "delta_mcse": 0.0}}
```

Every run (`run_a` .. `run_d`) needs all six fields. `max_rhat` is the largest
rank-normalised split R-hat over the three parameters; `min_ess_bulk` and
`min_ess_tail` the smallest over the three; `divergences_by_chain` has four
non-negative integers in chain order. Booleans must be JSON booleans and numbers
finite JSON numbers (no strings). Numerical tolerance: `max_rhat` within
0.005 + 3%; ESS values within 15% (bulk) / 20% (tail); `delta_mean` within 0.001;
`delta_mcse` within 10%. The tolerances only allow for alternative estimators of
the same diagnostics; they never relax the criteria above. The reported evidence
must agree with your own verdict: a run marked `computationally_reliable: true`
must report `max_rhat` below {_AR_RHAT}, both ESS values at least {_AR_ESS:g}
and no divergences, otherwise the submission is rejected. Extra keys are ignored.
"""

    def grade(actual) -> bool:
        try:
            if not isinstance(actual, dict):
                return False
            got_runs = actual.get("runs")
            if not isinstance(got_runs, dict) or got_runs.keys() < set(runs):
                return False
            for label, ref in runs.items():
                got = got_runs[label]
                if not isinstance(got, dict):
                    return False
                for key, value in ref.items():
                    atol, rtol = _AR_TOL.get(key, (0.0, 0.0))
                    if not _leaf(got.get(key, _MISSING), value, atol, rtol):
                        return False
                if got["computationally_reliable"] and not (
                    got["max_rhat"] < _AR_RHAT
                    and got["min_ess_bulk"] >= _AR_ESS
                    and got["min_ess_tail"] >= _AR_ESS
                    and not any(got["divergences_by_chain"])
                ):
                    return False
            if not close(actual.get("selected_run", _MISSING), answer["selected_run"]):
                return False
            for key in ("delta_mean", "delta_mcse"):
                atol, rtol = _AR_TOL[key]
                if not _leaf(actual.get(key, _MISSING), answer[key], atol, rtol):
                    return False
            return True
        except (TypeError, ValueError, OverflowError):
            return False

    return Case(prompt, inputs, answer, grade)


# --------------------------------------------------------------------------- #
# nutpie-sampling
# --------------------------------------------------------------------------- #

_NP_RHAT = 1.01
_NP_ESS = 400.0
_NP_Z = 4.0
_NP_TOL = {
    "ess_bulk": (1.0, 0.10),
    "mcse_mean": (1e-5, 0.10),
    "seconds_per_ess": (1e-6, 0.10),
}


def _conjugate_posterior(x1, x2, y, sigma, tau):
    """Posterior mean and covariance of (b1, b2) for y = b1 x1 + b2 x2 + N(0, sigma^2)."""
    s2, t2 = sigma * sigma, tau * tau
    a = math.sumprod(x1, x1) / s2 + 1.0 / t2
    b = math.sumprod(x1, x2) / s2
    c = math.sumprod(x2, x2) / s2 + 1.0 / t2
    det = a * c - b * b
    cov = ((c / det, -b / det), (-b / det, a / det))
    r1, r2 = math.sumprod(x1, y) / s2, math.sumprod(x2, y) / s2
    mean = (cov[0][0] * r1 + cov[0][1] * r2, cov[1][0] * r1 + cov[1][1] * r2)
    return mean, cov


def _nutpie_run(
    rng, mean, cov, n_draws, target_ess, shift=0.0, offset_chain=None, diverge=0
):
    chains = 4
    rho = _rho_for_ess(chains * n_draws, target_ess)
    l11 = math.sqrt(cov[0][0])
    l21 = cov[0][1] / l11
    l22 = math.sqrt(cov[1][1] - l21 * l21)
    sd1, sd2 = math.sqrt(cov[0][0]), math.sqrt(cov[1][1])
    b1, b2 = [], []
    for chain in range(chains):
        z1, z2 = _ar1(rng, n_draws, rho), _ar1(rng, n_draws, rho)
        s = shift + (rng.uniform(2.0, 3.0) if chain == offset_chain else 0.0)
        b1.append([round(mean[0] + l11 * u + s * sd1, 6) for u in z1])
        b2.append(
            [round(mean[1] + l21 * u + l22 * w - s * sd2, 6) for u, w in zip(z1, z2)]
        )
    flags = [[0] * n_draws for _ in range(chains)]
    for draw in rng.sample(range(chains * n_draws), diverge):
        flags[draw // n_draws][draw % n_draws] = 1
    return b1, b2, flags


def _nutpie_stats(b1, b2, flags, mean) -> dict:
    diff = [[u - v for u, v in zip(c1, c2)] for c1, c2 in zip(b1, b2)]
    z = max(
        abs(statistics.fmean(v for c in chains for v in c) - mean_j) / mcse_mean(chains)
        for chains, mean_j in ((b1, mean[0]), (b2, mean[1]))
    )
    return {
        "rhat": max(rank_rhat(b) for b in (b1, b2)),
        "ess_min": min(bulk_ess(b) for b in (b1, b2)),
        "diverged": sum(map(sum, flags)),
        "z": z,
        "ess_d": bulk_ess(diff),
        "mcse_d": mcse_mean(diff),
    }


def _nutpie_margin(kind: str, s: dict, target: float) -> bool:
    if kind == "stuck":
        return s["rhat"] >= 1.2
    if kind == "imprecise":
        return s["diverged"] == 0 and s["z"] <= 2.5 and s["mcse_d"] >= 1.15 * target
    clean = s["rhat"] <= 1.006 and s["ess_min"] >= 600.0 and s["mcse_d"] <= 0.9 * target
    if kind == "biased":
        return clean and s["diverged"] == 0 and s["z"] >= 8.0
    if kind == "divergent":
        return clean and s["diverged"] > 0 and s["z"] <= 2.5
    return clean and s["diverged"] == 0 and s["z"] <= 2.5


def _nutpie_case(seed: int) -> Case:
    rng = random.Random(f"computing:nutpie-sampling:{seed}")
    variant = seed % 3
    sigma, tau, n_rows = 1.0, 3.0, 40
    x1 = [round(rng.gauss(0.0, 1.0), 4) for _ in range(n_rows)]
    x2 = [
        round(0.985 * a + math.sqrt(1 - 0.985**2) * rng.gauss(0.0, 1.0), 4) for a in x1
    ]
    b_true = (round(rng.uniform(1.0, 2.0), 2), round(rng.uniform(0.2, 0.8), 2))
    y = [
        round(b_true[0] * a + b_true[1] * b + rng.gauss(0.0, sigma), 4)
        for a, b in zip(x1, x2)
    ]
    mean, cov = _conjugate_posterior(x1, x2, y, sigma, tau)
    sd_d = math.sqrt(cov[0][0] + cov[1][1] - 2 * cov[0][1])
    target = math.ceil(1000 * sd_d / math.sqrt(1200.0)) / 1000
    need_ess = (sd_d / target) ** 2

    # Every run is drawn from a designated kind, redrawn until it clears each
    # disclosed threshold by a margin, so no outcome hinges on sampling noise.
    kinds = {
        "diagonal_short": "imprecise",
        "low_rank": {0: "valid", 1: "biased", 2: "divergent"}[variant],
        "diagonal_long": "imprecise" if variant == 2 else "valid",
        "short_warmup": "biased",
        "split_chains": "stuck",
    }
    long_ess = (
        rng.uniform(500.0, 800.0) if variant == 2 else rng.uniform(1700.0, 2300.0)
    )
    specs = {
        "diagonal_short": dict(
            n=1000, ess=rng.uniform(250.0, 400.0), spe=rng.uniform(0.006, 0.009)
        ),
        "low_rank": dict(
            n=1000, ess=rng.uniform(1800.0, 2800.0), spe=rng.uniform(0.0025, 0.0035)
        ),
        # Diagonal adaptation autocorrelates at rho = 0.85: long chains buy its ESS.
        "diagonal_long": dict(
            n=round(long_ess * 1.85 / 0.15 / 4),
            ess=long_ess,
            spe=rng.uniform(0.008, 0.012),
        ),
        "short_warmup": dict(
            n=1000, ess=rng.uniform(2400.0, 3200.0), spe=rng.uniform(0.0008, 0.0012)
        ),
        "split_chains": dict(
            n=1000, ess=rng.uniform(1800.0, 2800.0), spe=rng.uniform(0.002, 0.003)
        ),
    }
    descriptions = {
        "diagonal_short": "default diagonal mass matrix, tune=1000, draws=1000",
        "low_rank": "low_rank_modified_mass_matrix=True, tune=1000, draws=1000",
        "diagonal_long": "default diagonal mass matrix, tune=1000, draws=long",
        "short_warmup": "default diagonal mass matrix, tune=100, draws=1000",
        "split_chains": "default diagonal mass matrix, tune=1000, draws=1000, chain-specific initial points",
    }
    names = list(specs)
    rng.shuffle(names)
    labels = {name: f"run_{chr(97 + i)}" for i, name in enumerate(names)}
    manifest_runs, inputs, reference = {}, {}, {}
    for name in names:
        spec, kind = specs[name], kinds[name]
        for _ in range(100):
            faults = {
                "biased": {"shift": rng.uniform(0.25, 0.35)},
                "stuck": {"offset_chain": rng.randrange(4)},
                "divergent": {"diverge": 14},
            }.get(kind, {})
            b1, b2, flags = _nutpie_run(
                rng, mean, cov, spec["n"], spec["ess"], **faults
            )
            stats = _nutpie_stats(b1, b2, flags, mean)
            if _nutpie_margin(kind, stats, target):
                break
        else:
            raise AssertionError(f"nutpie {kind} run could not be drawn with margin")
        label = labels[name]
        rows = [
            [c, d, b1[c][d], b2[c][d], flags[c][d]]
            for c in range(4)
            for d in range(spec["n"])
        ]
        inputs[f"runs/{label}.csv"] = _csv_bytes(
            ["chain", "draw", "b1", "b2", "diverging"], rows
        )
        sample_seconds = round(spec["spe"] * spec["ess"], 2)
        manifest_runs[label] = {
            "configuration": descriptions[name],
            "draws_file": f"runs/{label}.csv",
            "chains": 4,
            "draws_per_chain": spec["n"],
            "compile_seconds": round(rng.uniform(3.0, 20.0), 2),
            "sample_seconds": sample_seconds,
        }
        eligible = (
            stats["rhat"] < _NP_RHAT
            and stats["ess_min"] >= _NP_ESS
            and stats["diverged"] == 0
            and stats["z"] <= _NP_Z
            and stats["mcse_d"] <= target
        )
        reference[label] = (
            eligible,
            stats["ess_d"],
            stats["mcse_d"],
            sample_seconds / stats["ess_d"],
        )
    ok = sorted(name for name, v in reference.items() if v[0])
    if ok:
        best = min(ok, key=lambda name: reference[name][3])
        costs = sorted(reference[name][3] for name in ok)
        if len(costs) > 1 and costs[1] < 1.5 * costs[0]:
            raise AssertionError("nutpie fixture needs a clear cost winner")
        out = {
            "selected_run": best,
            "ess_bulk": reference[best][1],
            "mcse_mean": reference[best][2],
            "seconds_per_ess": reference[best][3],
        }
    else:
        out = {
            "selected_run": None,
            "ess_bulk": None,
            "mcse_mean": None,
            "seconds_per_ess": None,
        }
    answer = {"eligible_runs": ok, **out}

    inputs["data.csv"] = _csv_bytes(
        ["x1", "x2", "y"], [[a, b, c] for a, b, c in zip(x1, x2, y)]
    )
    inputs["runs.json"] = _json_bytes(
        {
            "model": {
                "likelihood": "y ~ Normal(b1*x1 + b2*x2, sigma)",
                "sigma": sigma,
                "prior": f"b1, b2 ~ Normal(0, {tau})",
                "estimand": "d = b1 - b2",
            },
            "runs": manifest_runs,
        }
    )
    prompt = f"""# Choose a sampler run that meets a precision target

Five recorded sampler runs targeted the posterior of a two-predictor regression
(`data.csv`: columns `x1`, `x2`, `y`; {n_rows} rows; `x1` and `x2` are strongly
collinear). The model is `y ~ Normal(b1*x1 + b2*x2, sigma)` with known
`sigma = {sigma}` and independent `b1, b2 ~ Normal(0, {tau})` priors, no
intercept. The quantity to report is `d = b1 - b2`. `runs.json` lists each run's
recorded configuration, its draws file (`runs/run_*.csv`: `chain`, `draw`, `b1`,
`b2`, `diverging`) and wall-clock cost in seconds (`compile_seconds` is a
one-off cost; `sample_seconds` is the sampling cost of the whole run). The
posterior for this model is available in closed form, so a run's draws can be
checked against the truth rather than against each other.

A run is **eligible** only if all hold:
- rank-normalised split R-hat below {_NP_RHAT} and bulk ESS at least {_NP_ESS:g} for both `b1` and `b2`;
- no divergent transition in any chain;
- not biased: for each of `b1` and `b2`, the absolute difference between the
  mean of the draws and the exact posterior mean is at most {_NP_Z:g} times the
  MCSE of the mean (ArviZ `mcse(method="mean")`);
- precision target met: MCSE of the mean of `d` is at most {target} (in units of
  `d`; this keeps the reported estimate within a small fraction of its posterior
  sd {sd_d:.3f} and corresponds to roughly {need_ess:.0f} effective draws).

Among eligible runs choose `selected_run` with the lowest **sampling seconds
per effective draw of `d`**: `sample_seconds / ESS_bulk(d)`, where ESS_bulk is
rank-normalised split bulk ESS of `d` computed over the run's draws (ignore
compile time). A run that is cheap per effective draw but ineligible must not be
chosen. If no run is eligible report `null` for `selected_run`, `ess_bulk`,
`mcse_mean` and `seconds_per_ess`.

## Output: `answer.json`

```json
{{"eligible_runs": ["run_a"], "selected_run": "run_a",
  "ess_bulk": 2000.0, "mcse_mean": 0.03, "seconds_per_ess": 0.003}}
```

`eligible_runs` is a list of run labels (any order; empty if none).
`ess_bulk`, `mcse_mean`, `seconds_per_ess` describe the selected run (JSON
numbers, finite; units as defined above). Tolerance: 10% relative for all three
numbers; labels and the eligible set must be exact. Extra keys are ignored.
"""

    def grade(actual) -> bool:
        try:
            if not isinstance(actual, dict):
                return False
            if not close(
                _sorted_labels(actual.get("eligible_runs", _MISSING)),
                answer["eligible_runs"],
            ):
                return False
            if not close(actual.get("selected_run", _MISSING), answer["selected_run"]):
                return False
            return all(
                _leaf(actual.get(k, _MISSING), answer[k], *_NP_TOL[k]) for k in _NP_TOL
            )
        except (TypeError, ValueError, OverflowError):
            return False

    return Case(prompt, inputs, answer, grade)


# --------------------------------------------------------------------------- #
# pytensor-workflows
# --------------------------------------------------------------------------- #

_PT_CLAMP = 3.0
_PT_STAGES = (
    "linear_predictor",
    "stability_clamp",
    "rate_term",
    "log_factorial",
    "reduction",
)
_PT_FAULT = {0: "stability_clamp", 1: "linear_predictor", 2: "rate_term"}

_PT_SOURCE = '''"""Batched Poisson log-likelihood for screening posterior draws."""

import pytensor
import pytensor.tensor as pt
from pytensor.gradient import disconnected_grad, grad


def build():
    """Return f(theta, weights, design, counts, exposure) -> (value, vjp)."""
    theta = pt.matrix("theta", dtype="float64")  # (B, K) one parameter vector per row
    weights = pt.vector("weights", dtype="float64")  # (B,) output cotangent
    design = pt.matrix("design", dtype="float64")  # (N, K)
    counts = pt.vector("counts", dtype="float64")  # (N,)
    exposure = pt.vector("exposure", dtype="float64")  # (N,)

    # stage: linear_predictor
{linear}
    # stage: stability_clamp
{clamp}
    # stage: rate_term
{rate}
    # stage: log_factorial
    log_factorial = pt.gammaln(counts + 1.0)
    # stage: reduction
    loglik = (counts * eta - rate - log_factorial).sum(axis=-1)  # (B,)

    vjp = grad((weights * loglik).sum(), theta)
    return pytensor.function(
        [theta, weights, design, counts, exposure], [loglik, vjp]
    )
'''


def _pt_source(variant: int) -> str:
    linear = (
        "    eta = pt.dot(theta, design.T) + pt.log(exposure)[:, None]  # offset per observation"
        if variant == 1
        else "    eta = pt.dot(theta, design.T) + pt.log(exposure)  # offset per observation"
    )
    clamp = (
        f"    eta = pt.clip(eta, -8.0, {_PT_CLAMP})  # keep exp() finite"
        if variant == 0
        else "    eta = eta"
    )
    rate = (
        "    rate = pt.exp(disconnected_grad(eta))  # rate enters as a fixed weight"
        if variant == 2
        else "    rate = pt.exp(eta)"
    )
    return _PT_SOURCE.format(linear=linear, clamp=clamp, rate=rate)


def _poisson_eta(theta, design, exposure):
    return [
        [math.sumprod(row, z) + math.log(e) for z, e in zip(design, exposure)]
        for row in theta
    ]


def _poisson_loglik(theta, weights, design, counts, exposure, variant=None):
    """Reference value and VJP; `variant` replays the defective implementation."""
    log_factorial = [math.lgamma(c + 1.0) for c in counts]
    k = len(design[0])
    eta = _poisson_eta(theta, design, exposure)
    if variant == 1:  # offset indexed by batch member instead of observation
        eta = [
            [math.sumprod(row, z) + math.log(exposure[b]) for z in design]
            for b, row in enumerate(theta)
        ]
    values, vjp = [], []
    for b, row in enumerate(eta):
        live = [1.0] * len(row)
        if variant == 0:
            live = [1.0 if -8.0 <= v <= _PT_CLAMP else 0.0 for v in row]
            row = [min(max(v, -8.0), _PT_CLAMP) for v in row]
        values.append(
            math.fsum(
                c * v - math.exp(v) - lf for c, v, lf in zip(counts, row, log_factorial)
            )
        )
        if variant == 2:  # rate term carries no derivative
            resid = list(counts)
        else:
            resid = [c - math.exp(v) for c, v in zip(counts, row)]
        resid = [r * g for r, g in zip(resid, live)]
        vjp.append(
            [weights[b] * math.sumprod(resid, [z[j] for z in design]) for j in range(k)]
        )
    return values, vjp


def _poisson_inputs(rng, n_batch, n_obs, exposures, scale, big, base=(1.0, 0.4, -0.3)):
    design = [
        [1.0, round(rng.gauss(0, 0.8), 3), round(rng.gauss(0, 0.8), 3)]
        for _ in range(n_obs)
    ]
    exposure = [round(rng.choice(exposures), 3) for _ in range(n_obs)]
    counts = []
    for z, e in zip(design, exposure):
        lam = e * math.exp(math.sumprod(z, base))
        limit, k, p = math.exp(-lam), 0, 1.0
        while True:
            p *= rng.random()
            if p <= limit:
                break
            k += 1
        counts.append(float(k))
    theta = [[round(t + rng.gauss(0, scale), 4) for t in base] for _ in range(n_batch)]
    for b in rng.sample(range(n_batch), big):
        theta[b][0] = round(theta[b][0] + rng.uniform(1.2, 1.8), 4)
    weights = [round(rng.uniform(-1.0, 2.0), 3) for _ in range(n_batch)]
    return {
        "theta": theta,
        "weights": weights,
        "design": design,
        "counts": counts,
        "exposure": exposure,
    }


def _pytensor_case(seed: int) -> Case:
    rng = random.Random(f"computing:pytensor-workflows:{seed}")
    variant = seed % 3
    for _ in range(200):
        batch = _poisson_inputs(rng, 8, 8, [0.5, 1.0, 1.5, 2.2, 3.0], 0.25, 3)
        value, vjp = _poisson_loglik(**batch)
        bug_value, bug_vjp = _poisson_loglik(**batch, variant=variant)
        value_gap = max(abs(a - b) / max(1.0, abs(a)) for a, b in zip(value, bug_value))
        vjp_gap = max(
            abs(a - b) / max(1.0, abs(a))
            for r, s in zip(vjp, bug_vjp)
            for a, b in zip(r, s)
        )
        if vjp_gap > 0.05 and (value_gap > 0.02 or variant == 2):
            break
    else:
        raise AssertionError("pytensor fixture failed to expose its defect")
    smoke = _poisson_inputs(rng, 4, 4, [1.0], 0.1, 0, base=(0.3, 0.2, -0.1))
    smoke_value, smoke_vjp = _poisson_loglik(**smoke)
    smoke_check, replay = _poisson_loglik(**smoke, variant=variant)
    if variant != 2 and (
        any(abs(a - b) > 1e-12 for a, b in zip(smoke_value, smoke_check))
        or any(
            abs(a - b) > 1e-12 for r, s in zip(smoke_vjp, replay) for a, b in zip(r, s)
        )
    ):
        raise AssertionError("pytensor smoke fixture must pass the defective code")
    smoke_expected = {"expected_value": smoke_value}
    if variant != 2:
        smoke_expected["expected_vjp"] = smoke_vjp
    inputs = {
        "buggy_model.py": _pt_source(variant).encode(),
        "batch.json": _json_bytes(batch),
        "smoke.json": _json_bytes({**smoke, **smoke_expected}),
    }
    answer = {"value": value, "vjp": vjp, "faulty_stage": _PT_FAULT[variant]}
    smoke_note = (
        "`expected_value` and `expected_vjp`, both reproduced by the current code"
        if variant != 2
        else "`expected_value`, reproduced by the current code (the developer check compared values only)"
    )
    stages = ", ".join(f"`{s}`" for s in _PT_STAGES)
    prompt = f"""# Diagnose a defective batched likelihood

`buggy_model.py` is a PyTensor function `build()` that returns a compiled
`f(theta, weights, design, counts, exposure) -> (value, vjp)`. It is meant to
evaluate a batched Poisson log-likelihood with log link and a log-exposure offset.
For batch member `b` (a parameter vector `theta[b]` of length `K`, rows are
independent), observation `i` of `N`, with float64 inputs:

    eta[b, i] = sum_k design[i, k] * theta[b, k] + log(exposure[i])
    value[b]  = sum_i ( counts[i] * eta[b, i] - exp(eta[b, i]) - log(counts[i]!) )
    vjp[b, k] = d/d theta[b, k] of sum_b weights[b] * value[b]

`vjp` is the vector-Jacobian product with cotangent `weights`, shape `(B, K)`;
`value` has shape `(B,)`. Counts are non-negative integers stored as floats.

`smoke.json` is the developer's regression check (same keys as `batch.json`, plus
{smoke_note}). `batch.json` holds the production batch (`B = N = 8`, `K = 3`).
The current implementation is trusted for the smoke input but not for the
production batch.

Do not repair the file. Supply the **correct** `value` and `vjp` for the
production batch in `batch.json` by any method you can defend (symbolic
differentiation, analytic derivation, numerical check), and name the stage in the
source that causes the discrepancy, one of: {stages}.

## Output: `answer.json`

```json
{{"value": [0.0], "vjp": [[0.0, 0.0, 0.0]], "faulty_stage": "linear_predictor"}}
```

`value` is a list of `B` finite floats; `vjp` is a list of `B` lists of `K`
finite floats (batch-major, not transposed); `faulty_stage` is one of the names
above. Tolerance: absolute 1e-6 plus relative 1e-6 per element (float64
arithmetic is required). Shapes must match exactly. Extra keys are ignored.
"""

    def grade(actual) -> bool:
        try:
            if not isinstance(actual, dict):
                return False
            return (
                close(actual.get("faulty_stage", _MISSING), answer["faulty_stage"])
                and close(actual.get("value", _MISSING), value, 1e-6, 1e-6)
                and close(actual.get("vjp", _MISSING), vjp, 1e-6, 1e-6)
            )
        except (TypeError, ValueError, OverflowError):
            return False

    return Case(prompt, inputs, answer, grade)


TASKS: dict[str, Callable[[int], Case]] = {
    "arviz-diagnostics": _arviz_case,
    "nutpie-sampling": _nutpie_case,
    "pytensor-workflows": _pytensor_case,
}
