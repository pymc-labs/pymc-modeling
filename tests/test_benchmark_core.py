"""Consumer-facing and quantitative tests for the core-library benchmark tasks.

Each test reads only what a participant receives (``prompt`` and ``inputs``),
recomputes the answer with numpy/scipy by a different route than the generator,
and then checks that the grader accepts equivalent answers and rejects the
plausible consequential mistakes named in the module under test.
"""

import copy
import csv
import io
import json
import math

import pytest

np = pytest.importorskip("numpy")
stats = pytest.importorskip("scipy.stats")
special = pytest.importorskip("scipy.special")
optimize = pytest.importorskip("scipy.optimize")

from benchmark import core  # noqa: E402
from benchmark.case import Case  # noqa: E402

SKILLS = ("pymc-modeling", "prior-elicitation", "bambi-modeling", "pymc-extras")
SEEDS = range(8)


def make(skill, seed):
    return core.TASKS[skill](seed)


def rows_of(case, name):
    return list(csv.DictReader(io.StringIO(case.inputs[name].decode())))


def json_of(case, name):
    return json.loads(case.inputs[name])


def roundtrip(value):
    return json.loads(json.dumps(value))


# ------------------------------------------------------------------ interface


def test_registry_covers_exactly_the_four_core_skills():
    assert set(core.TASKS) == set(SKILLS)


@pytest.mark.parametrize("skill", SKILLS)
def test_case_is_reproducible_and_seed_dependent(skill):
    a, b, c = make(skill, 3), make(skill, 3), make(skill, 4)
    assert isinstance(a, Case)
    assert (a.prompt, a.inputs, a.answer) == (b.prompt, b.inputs, b.answer)
    assert a.inputs != c.inputs and a.answer != c.answer


@pytest.mark.parametrize("skill", SKILLS)
@pytest.mark.parametrize("seed", SEEDS)
def test_participant_surface_names_files_and_hides_the_reference(skill, seed):
    case = make(skill, seed)
    assert "answer.json" in case.prompt
    for name in case.inputs:
        assert f"`{name}`" in case.prompt
    visible = case.prompt + b"".join(case.inputs.values()).decode()

    def leaves(value):
        if isinstance(value, dict):
            for v in value.values():
                yield from leaves(v)
        elif isinstance(value, list):
            for v in value:
                yield from leaves(v)
        elif isinstance(value, float):
            yield value

    for number in leaves(case.answer):
        if len(repr(number)) > 8:  # round values can occur by coincidence
            assert repr(number) not in visible


def _mutations(answer):
    """Every single-field corruption of the reference: wrong type, nonfinite,
    deleted key, extra key. Yields (description, submission)."""

    def walk(node, path):
        if isinstance(node, dict):
            for key, value in node.items():
                yield from walk(value, path + (key,))
            yield path + ("+extra",), "extra"
            for key in node:
                yield path + (key,), "delete"
        elif isinstance(node, list):
            for i, value in enumerate(node):
                yield from walk(value, path + (i,))
        else:
            yield path, "leaf"

    def at(root, path):
        for key in path:
            root = root[key]
        return root

    for path, kind in walk(answer, ()):
        if kind == "extra":
            doc = copy.deepcopy(answer)
            at(doc, path[:-1])["unexpected"] = 1.0
            yield f"extra at {path}", doc
        elif kind == "delete":
            doc = copy.deepcopy(answer)
            del at(doc, path[:-1])[path[-1]]
            yield f"delete {path}", doc
        else:
            original = at(answer, path)
            if original is None:
                bad = [0.0, False, "null", [], {}]
            elif isinstance(original, str):
                bad = [1, None, original + "x", [original]]
            else:
                bad = [
                    math.nan,
                    math.inf,
                    -math.inf,
                    str(original),
                    True,
                    None,
                    [original],
                    {"v": original},
                ]
            for value in bad:
                doc = copy.deepcopy(answer)
                at(doc, path[:-1])[path[-1]] = value
                yield f"leaf {path} -> {value!r}", doc


@pytest.mark.parametrize("skill", SKILLS)
@pytest.mark.parametrize("seed", (0, 1, 3, 4))
def test_reference_passes_and_every_malformed_variant_fails(skill, seed):
    case = make(skill, seed)
    assert case.grade(roundtrip(case.answer))
    for bad in (None, [], "x", 3, {}, {"unrelated": 1}, [case.answer]):
        assert case.grade(bad) is False
    for label, doc in _mutations(case.answer):
        assert case.grade(doc) is False, label


# -------------------------------------------------------------- pymc-modeling


def pool_oracle(case):
    """Full-data Gaussian conditioning for each tau, integrated by trapezoid."""
    obs = rows_of(case, "observations.csv")
    model = json_of(case, "model.json")
    labs = list(dict.fromkeys(r["lab"] for r in obs))
    index = {lab: i for i, lab in enumerate(labs)}
    y = np.array([float(r["y"]) for r in obs])
    g = np.array([index[r["lab"]] for r in obs])
    sigma, m0, s0, scale = (model[k] for k in ("sigma", "m0", "s0", "tau_scale"))
    n_groups, n_obs = len(labs), len(y)
    onehot = np.eye(n_groups)[g]
    taus = np.linspace(1e-5, 6 * scale, 4001)
    comps = {t["id"]: [] for t in model["targets"]}
    logw = []
    for tau in taus:
        cov_theta = s0**2 + tau**2 * np.eye(n_groups)
        cov_y = onehot @ cov_theta @ onehot.T + sigma**2 * np.eye(n_obs)
        logw.append(
            stats.multivariate_normal.logpdf(y, np.full(n_obs, m0), cov_y)
            - 0.5 * (tau / scale) ** 2
        )
        solve_y = np.linalg.solve(cov_y, y - m0)
        for t in model["targets"]:
            if t["kind"] == "new_group":
                cov = np.full(n_obs, s0**2)
                prior_var = s0**2 + tau**2 + sigma**2
            else:
                k = index[t["id"]]
                cov = (cov_theta @ onehot.T)[k]
                prior_var = cov_theta[k, k] + sigma**2
            mean = m0 + cov @ solve_y
            var = prior_var - cov @ np.linalg.solve(cov_y, cov)
            comps[t["id"]].append((mean, math.sqrt(var)))
    w = np.exp(np.array(logw) - max(logw))
    w /= w.sum()
    out = {}
    for t in model["targets"]:
        m, s = np.array(comps[t["id"]]).T
        mean = w @ m
        sd = math.sqrt(w @ (s**2 + m**2) - mean**2)

        def cdf(x):
            return w @ stats.norm.cdf((x - m) / s)

        out[t["id"]] = {
            "mean": mean,
            "sd": sd,
            "q05": optimize.brentq(
                lambda x: cdf(x) - 0.05, m.min() - 10 * s.max(), m.max() + 10 * s.max()
            ),
            "q95": optimize.brentq(
                lambda x: cdf(x) - 0.95, m.min() - 10 * s.max(), m.max() + 10 * s.max()
            ),
            "p_exceed": 1 - cdf(t["threshold"]),
        }
    return out, (w, comps)


@pytest.mark.parametrize("seed", range(4))
def test_pymc_modeling_reference_matches_raw_data_gaussian_conditioning(seed):
    case = make("pymc-modeling", seed)
    oracle, _ = pool_oracle(case)
    for name, row in case.answer["predictions"].items():
        sd = oracle[name]["sd"]
        assert row["sd"] == pytest.approx(sd, rel=2e-3)
        for field in ("mean", "q05", "q95"):
            assert abs(row[field] - oracle[name][field]) < 2e-3 * sd
        assert row["p_exceed"] == pytest.approx(oracle[name]["p_exceed"], abs=2e-3)


def test_pymc_modeling_reference_matches_monte_carlo_draws():
    case = make("pymc-modeling", 1)
    oracle, (w, comps) = pool_oracle(case)
    rng = np.random.default_rng(0)
    for t in json_of(case, "model.json")["targets"]:
        m, s = np.array(comps[t["id"]]).T
        pick = rng.choice(len(w), size=400_000, p=w)
        draws = rng.normal(m[pick], s[pick])
        ref = case.answer["predictions"][t["id"]]
        assert abs(draws.mean() - ref["mean"]) < 0.02 * ref["sd"]
        assert draws.std() == pytest.approx(ref["sd"], rel=0.01)
        q05, q95 = np.quantile(draws, [0.05, 0.95])
        assert abs(q05 - ref["q05"]) < 0.03 * ref["sd"]
        assert abs(q95 - ref["q95"]) < 0.03 * ref["sd"]
        assert (draws > t["threshold"]).mean() == pytest.approx(
            ref["p_exceed"], abs=0.005
        )


@pytest.mark.parametrize("seed", range(6))
def test_pymc_modeling_grader_accepts_mcmc_noise_and_rejects_wrong_pooling(seed):
    case = make("pymc-modeling", seed)
    ref = case.answer["predictions"]
    model = json_of(case, "model.json")
    obs = rows_of(case, "observations.csv")
    sigma = model["sigma"]

    def shifted(fraction_mean, rel_sd, fraction_q, dp):
        doc = roundtrip(case.answer)
        for row in doc["predictions"].values():
            sd = row["sd"]
            row["mean"] += fraction_mean * sd
            row["sd"] *= 1 + rel_sd
            row["q05"] -= fraction_q * sd
            row["q95"] += fraction_q * sd
            row["p_exceed"] += dp
        return doc

    assert case.grade(shifted(0.09, 0.07, 0.2, 0.04))
    assert case.grade(shifted(-0.09, -0.07, -0.2, -0.04))
    for args in ((0.2, 0, 0, 0), (0, 0.15, 0, 0), (0, 0, 0.35, 0), (0, 0, 0, 0.08)):
        assert not case.grade(shifted(*args))

    # Consequential misanalyses, built from the participant files only.
    by_lab = {}
    for r in obs:
        by_lab.setdefault(r["lab"], []).append(float(r["y"]))
    grand = float(np.mean([float(r["y"]) for r in obs]))
    targets = {t["id"]: t for t in model["targets"]}
    sparse = min((k for k in by_lab), key=lambda k: len(by_lab[k]))

    def gaussian_row(mean, sd, threshold):
        return {
            "mean": mean,
            "sd": sd,
            "q05": mean - 1.6448536 * sd,
            "q95": mean + 1.6448536 * sd,
            "p_exceed": float(stats.norm.sf(threshold, mean, sd)),
        }

    # No pooling: each lab's own mean (flat prior); the new lab has no answer, so
    # keep the reference there to isolate the observed-group error.
    unpooled = roundtrip(case.answer)
    for lab, ys in by_lab.items():
        if lab in targets:
            unpooled["predictions"][lab] = gaussian_row(
                float(np.mean(ys)),
                math.sqrt(sigma**2 + sigma**2 / len(ys)),
                targets[lab]["threshold"],
            )
    assert not case.grade(unpooled)

    # Complete pooling (tau = 0) for every target, including the new lab.
    complete = roundtrip(case.answer)
    n_total = len(obs)
    post_var = 1.0 / (1.0 / model["s0"] ** 2 + n_total / sigma**2)
    post_mean = post_var * (model["m0"] / model["s0"] ** 2 + grand * n_total / sigma**2)
    for t in model["targets"]:
        complete["predictions"][t["id"]] = gaussian_row(
            post_mean, math.sqrt(sigma**2 + post_var), t["threshold"]
        )
    assert not case.grade(complete)
    only_sparse = roundtrip(case.answer)
    only_sparse["predictions"][sparse] = complete["predictions"][sparse]
    assert not case.grade(only_sparse)

    # Latent-mean uncertainty reported as the predictive spread of a new reading.
    latent = roundtrip(case.answer)
    for name, row in latent["predictions"].items():
        sd = math.sqrt(row["sd"] ** 2 - sigma**2)
        row.update(
            sd=sd, q05=row["mean"] - 1.6448536 * sd, q95=row["mean"] + 1.6448536 * sd
        )
    assert not case.grade(latent)

    # New lab predicted as an average lab (ignoring between-lab SD).
    no_tau = roundtrip(case.answer)
    no_tau["predictions"]["new_lab"] = complete["predictions"]["new_lab"]
    assert not case.grade(no_tau)
    assert ref["new_lab"]["sd"] > complete["predictions"]["new_lab"]["sd"]


def test_pymc_modeling_targets_span_sparse_to_rich_groups_and_a_new_group():
    case = make("pymc-modeling", 2)
    model = json_of(case, "model.json")
    sizes = {}
    for r in rows_of(case, "observations.csv"):
        sizes[r["lab"]] = sizes.get(r["lab"], 0) + 1
    observed = [
        sizes[t["id"]] for t in model["targets"] if t["kind"] == "observed_group"
    ]
    assert min(observed) <= 2 and max(observed) >= 14
    assert [t["kind"] for t in model["targets"]].count("new_group") == 1
    assert "new_lab" not in sizes


@pytest.mark.parametrize("seed", range(8))
def test_pymc_modeling_thresholds_are_independent_policy_values(seed):
    case = make("pymc-modeling", seed)
    model = json_of(case, "model.json")
    z = []
    for t in model["targets"]:
        row = case.answer["predictions"][t["id"]]
        # Cutoffs lie around the disclosed prior mean, whatever the posterior is,
        # and each gives an informative exceedance probability.
        assert abs(t["threshold"] - model["m0"]) <= 10.0 + 1e-9
        assert 0.1 <= row["p_exceed"] <= 0.9
        z.append((t["threshold"] - row["mean"]) / row["sd"])
    # No fixed offset in predictive-SD units (the earlier mean + 0.5 SD rule).
    assert max(z) - min(z) > 0.5
    assert not all(abs(x - 0.5) < 0.05 for x in z)


# ----------------------------------------------------------- prior-elicitation


def scipy_dist(family, params):
    if family == "Normal":
        return stats.norm(params["mu"], params["sigma"])
    if family == "LogNormal":
        return stats.lognorm(s=params["sigma"], scale=math.exp(params["mu"]))
    if family == "Gamma":
        return stats.gamma(params["alpha"], scale=1 / params["beta"])
    return stats.beta(params["alpha"], params["beta"])


def convert(spec, value):
    c = spec["conversion"]
    return c["offset"] + c["scale"] * value


def event_probability(spec, dist):
    e = spec["event"]
    return (
        dist.cdf(e["threshold"])
        if e["direction"] == "below"
        else dist.sf(e["threshold"])
    )


def statement_residuals(spec, dist):
    out = []
    for s in spec["statements"]:
        if s["type"] == "central_interval":
            lo, hi = convert(spec, s["lower"]), convert(spec, s["upper"])
            out += [
                dist.cdf(lo) - (1 - s["mass"]) / 2,
                dist.cdf(hi) - (1 + s["mass"]) / 2,
            ]
        elif s["type"] == "quantile":
            out.append(dist.cdf(convert(spec, s["value"])) - s["p"])
        elif s["type"] == "mean":
            out.append((dist.mean() - convert(spec, s["value"])) / dist.std())
        else:
            out.append(dist.sf(convert(spec, s["threshold"])) - s["probability"])
    return out


def is_contradictory(spec):
    s = spec["statements"]
    if not (
        all(x["type"] == "quantile" for x in s)
        or all(x["type"] == "exceedance" for x in s)
    ):
        return False
    if all(x["type"] == "quantile" for x in s):
        ordered = sorted(s, key=lambda x: x["p"])
        return any(a["value"] >= b["value"] for a, b in zip(ordered, ordered[1:]))
    ordered = sorted(s, key=lambda x: x["threshold"])
    return any(
        a["probability"] <= b["probability"] for a, b in zip(ordered, ordered[1:])
    )


@pytest.mark.parametrize("seed", range(12))
def test_elicited_priors_reproduce_every_statement_and_the_event(seed):
    case = make("prior-elicitation", seed)
    specs = {q["id"]: q for q in json_of(case, "statements.json")["quantities"]}
    for qid, ref in case.answer["quantities"].items():
        spec = specs[qid]
        if ref["status"] == "inconsistent":
            assert is_contradictory(spec)
            continue
        assert not is_contradictory(spec)
        dist = scipy_dist(ref["family"], ref["parameters"])
        assert ref["family"] == spec["family"]
        assert set(ref["parameters"]) == set(spec["parameterization"])
        for residual in statement_residuals(spec, dist):
            assert abs(residual) < 2e-6
        assert ref["event_probability"] == pytest.approx(
            event_probability(spec, dist), abs=1e-9
        )
        assert 0.02 <= ref["event_probability"] <= 0.6


def test_elicitation_seed_cycle_covers_every_family_and_both_second_panels():
    seen = set()
    for seed in range(6):
        quantities = make("prior-elicitation", seed).answer["quantities"]
        seen.add((quantities["Q1"]["family"], quantities["Q2"]["status"]))
    assert seen == {
        (f, s) for f in ("Normal", "LogNormal", "Gamma") for s in ("ok", "inconsistent")
    }


@pytest.mark.parametrize("seed", range(12))
def test_elicitation_grader_accepts_numerical_slack_and_rejects_misreadings(seed):
    case = make("prior-elicitation", seed)
    specs = {q["id"]: q for q in json_of(case, "statements.json")["quantities"]}
    ref = case.answer["quantities"]

    def scaled(factor):
        """Shape/scale parameters change by `factor` relative; locations by
        `factor` times the parameter's tolerance unit (sigma, or 1 on log scale)."""
        doc = roundtrip(case.answer)
        for q in doc["quantities"].values():
            if q["status"] != "ok":
                continue
            p = q["parameters"]
            for key, value in p.items():
                if key == "mu":
                    unit = p["sigma"] if q["family"] == "Normal" else 1.0
                    p[key] = value + 0.01 * unit * (factor - 1) / 0.004 * 0.5
                else:
                    p[key] = value * factor
        return doc

    assert case.grade(scaled(1.004)) and case.grade(scaled(0.996))
    assert not case.grade(scaled(1.05)) and not case.grade(scaled(0.9))

    doc = roundtrip(case.answer)
    doc["quantities"]["Q1"]["event_probability"] += 0.004
    assert case.grade(doc)
    doc["quantities"]["Q1"]["event_probability"] += 0.004
    assert not case.grade(doc)

    # Flip the event direction.
    flipped = roundtrip(case.answer)
    flipped["quantities"]["Q1"]["event_probability"] = (
        1 - ref["Q1"]["event_probability"]
    )
    assert not case.grade(flipped)

    # Abstaining where a prior is possible, or inventing one where it is not.
    wrong = roundtrip(case.answer)
    wrong["quantities"]["Q1"] = {"status": "inconsistent"}
    assert not case.grade(wrong)
    q2 = roundtrip(case.answer)
    if ref["Q2"]["status"] == "ok":
        q2["quantities"]["Q2"] = {"status": "inconsistent"}
    else:
        q2["quantities"]["Q2"] = {
            "status": "ok",
            "family": "Beta",
            "parameters": {"alpha": 2.0, "beta": 20.0},
            "event_probability": 0.3,
        }
    assert not case.grade(q2)

    # Elicitation misreadings on Q1, solved independently with scipy.
    spec = specs["Q1"]
    q = ref["Q1"]
    family = spec["family"]

    def with_params(params):
        d = roundtrip(case.answer)
        d["quantities"]["Q1"]["parameters"] = params
        d["quantities"]["Q1"]["event_probability"] = float(
            event_probability(spec, scipy_dist(family, params))
        )
        return d

    if family == "Normal":
        st = spec["statements"][0]
        lo, hi = convert(spec, st["lower"]), convert(spec, st["upper"])
        # Interval read as +/- one SD, and numbers left in the elicitation unit.
        assert not case.grade(
            with_params({"mu": (lo + hi) / 2, "sigma": (hi - lo) / 2})
        )
        assert not case.grade(
            with_params(
                {
                    "mu": (st["lower"] + st["upper"]) / 2,
                    "sigma": (st["upper"] - st["lower"])
                    / (2 * stats.norm.ppf((1 + st["mass"]) / 2)),
                }
            )
        )
    elif family == "LogNormal":
        (a, b) = spec["statements"]
        z = stats.norm.ppf(b["p"])
        mu_unconverted = math.log(a["value"])
        sigma = (math.log(b["value"]) - mu_unconverted) / z
        assert not case.grade(with_params({"mu": mu_unconverted, "sigma": sigma}))
        # Median read as a mean: mu = ln(median) - sigma^2 / 2 mismatch.
        assert not case.grade(
            with_params({"mu": q["parameters"]["mu"] - sigma**2 / 2, "sigma": sigma})
        )
    else:
        alpha, beta = q["parameters"]["alpha"], q["parameters"]["beta"]
        c = spec["conversion"]["scale"]
        assert not case.grade(with_params({"alpha": alpha, "beta": beta * c}))
        # Moment-matching a rough SD guess instead of the stated 95th percentile.
        assert not case.grade(
            with_params(
                {"alpha": 1.0, "beta": 1.0 / (spec["statements"][0]["value"] * c)}
            )
        )


def gamma_roots(spec):
    """Both positive shapes with the stated mean and 95th percentile (scipy)."""
    mean = convert(spec, spec["statements"][0]["value"])
    q95 = convert(spec, spec["statements"][1]["value"])

    def gap(a):
        return stats.gamma(a, scale=mean / a).ppf(0.95) - q95

    # The 95th-percentile curve rises to about 5.8 means near shape 0.1, then falls.
    return {
        "small": optimize.brentq(gap, 1e-3, 0.1),
        "large": optimize.brentq(gap, 0.1, 500),
    }, mean


@pytest.mark.parametrize("seed", range(6))
def test_beta_root_is_unique_and_gamma_has_two_roots_found_by_scipy(seed):
    case = make("prior-elicitation", seed)
    specs = {q["id"]: q for q in json_of(case, "statements.json")["quantities"]}
    for qid, ref in case.answer["quantities"].items():
        spec = specs[qid]
        if ref["status"] != "ok" or spec["family"] not in ("Gamma", "Beta"):
            continue
        mean = convert(spec, spec["statements"][0]["value"])
        second = spec["statements"][1]
        if spec["family"] == "Gamma":
            roots, mean = gamma_roots(spec)
            assert roots["small"] < 0.05 < 1.0 < roots["large"]
            assert ref["parameters"]["alpha"] == pytest.approx(roots["large"], rel=1e-6)
            assert ref["parameters"]["beta"] == pytest.approx(
                roots["large"] / mean, rel=1e-6
            )
        else:
            c = convert(spec, second["threshold"])
            k = optimize.brentq(
                lambda k: (
                    stats.beta(mean * k, (1 - mean) * k).sf(c) - second["probability"]
                ),
                0.1,
                1e4,
            )
            assert ref["parameters"]["alpha"] == pytest.approx(mean * k, rel=1e-6)
            assert ref["parameters"]["beta"] == pytest.approx((1 - mean) * k, rel=1e-6)


@pytest.mark.parametrize("seed", (2, 5, 8, 11))
def test_gamma_grader_accepts_either_root_with_its_own_event_and_rejects_mismatches(
    seed,
):
    case = make("prior-elicitation", seed)
    spec = json_of(case, "statements.json")["quantities"][0]
    assert spec["family"] == "Gamma"
    roots, mean = gamma_roots(spec)

    def submit(alpha, beta, event=None, digits=None):
        if digits:
            alpha, beta = (float(f"{x:.{digits}g}") for x in (alpha, beta))
        if event is None:
            event = float(event_probability(spec, stats.gamma(alpha, scale=1 / beta)))
        doc = roundtrip(case.answer)
        doc["quantities"]["Q1"] = {
            "status": "ok",
            "family": "Gamma",
            "parameters": {"alpha": alpha, "beta": beta},
            "event_probability": event,
        }
        return doc

    events = {}
    for name, alpha in roots.items():
        beta = alpha / mean
        events[name] = float(
            event_probability(spec, stats.gamma(alpha, scale=1 / beta))
        )
        assert case.grade(submit(alpha, beta))
        assert case.grade(submit(alpha, beta, digits=4))  # realistic rounding
    # The two solutions imply different, both informative, events.
    assert abs(events["small"] - events["large"]) > 0.1
    assert case.grade(roundtrip(case.answer))

    for name, other in (("small", "large"), ("large", "small")):
        alpha = roots[name]
        # Parameters of one root with the event of the other do not agree.
        assert not case.grade(submit(alpha, alpha / mean, event=events[other]))
        # Statement mismatches are rejected even with a self-consistent event.
        assert case.grade(submit(alpha, alpha / mean * 1.008))
        assert not case.grade(submit(alpha, alpha / mean * 1.03))  # mean 3% high
        assert not case.grade(submit(alpha * 1.5, alpha * 1.5 / mean))  # q95 shifted
    # Mean-preserving shapes between or beyond the roots miss the 95th percentile.
    for alpha in (0.3, 1.0, 8.0, 40.0):
        assert not case.grade(submit(alpha, alpha / mean))
    # Degenerate or non-positive parameters never pass.
    for alpha, beta in ((-roots["large"], -roots["large"] / mean), (0.0, 1.0)):
        assert not case.grade(submit(alpha, beta, event=events["large"]))
    assert not case.grade(submit(1e300, 1e300 / mean, event=events["large"]))
    assert not case.grade(submit(roots["large"], 5e-324, event=events["large"]))


def test_special_function_helpers_match_scipy_across_regimes():
    for a, x in [(0.3, 0.01), (2.5, 1.0), (4.0, 40.0), (150.0, 130.0), (0.05, 7.0)]:
        assert core._gammainc(a, x) == pytest.approx(special.gammainc(a, x), abs=1e-12)
    for a, b, x in [
        (0.5, 0.5, 0.2),
        (3.0, 40.0, 0.05),
        (40.0, 3.0, 0.95),
        (12.0, 18.0, 0.4),
        (200.0, 300.0, 0.41),
    ]:
        assert core._betainc(a, b, x) == pytest.approx(
            special.betainc(a, b, x), abs=1e-12
        )


# -------------------------------------------------------------- bambi-modeling


def parse_draws(case):
    rows = list(csv.reader(io.StringIO(case.inputs["posterior_draws.csv"].decode())))
    header, body = rows[0], np.array(rows[1:], dtype=float)
    return {name: body[:, i] for i, name in enumerate(header)}


def treatment_matrix(coding, n_levels):
    if coding.startswith("dummy"):
        return np.vstack([np.zeros(n_levels - 1), np.eye(n_levels - 1)])
    return np.vstack([np.eye(n_levels - 1), -np.ones(n_levels - 1)])


def bambi_oracle(case, *, coding=None, x_stats=None):
    model = json_of(case, "model.json")
    draws = parse_draws(case)
    levels = model["treatment"]["levels"]
    coding = coding or model["treatment"]["coding"]
    columns = np.column_stack([draws[c] for c in model["treatment"]["columns"]])
    contrast = treatment_matrix(coding, len(levels))
    mean, sd = x_stats or (model["scale_x"]["mean"], model["scale_x"]["sd"])
    sigma = draws["1|site_sigma"]
    link = model["link"]

    def inverse(eta):
        return special.expit(eta) if link == "logit" else np.exp(eta)

    nodes, weights = np.polynomial.hermite_e.hermegauss(80)
    weights = weights / weights.sum()
    out = {}
    for r in rows_of(case, "new_data.csv"):
        if r["treatment"] not in levels:
            out[r["row_id"]] = {"observed": None, "population": None, "new_group": None}
            continue
        eta = (
            draws["Intercept"]
            + draws["scale(x)"] * (float(r["x"]) - mean) / sd
            + columns @ contrast[levels.index(r["treatment"])]
        )
        if link == "logit":
            marginal = (
                inverse(eta[:, None] + sigma[:, None] * nodes[None, :]) @ weights
            ).mean()
        else:
            marginal = np.exp(eta + sigma**2 / 2).mean()
        site_col = f"1|site[{r['site']}]"
        out[r["row_id"]] = {
            "observed": float(inverse(eta + draws[site_col]).mean())
            if site_col in draws
            else None,
            "population": float(inverse(eta).mean()),
            "new_group": float(marginal),
        }
    return out


def assert_rows_close(rows, expected, atol, rtol=0.0):
    assert rows.keys() == expected.keys()
    for rid, row in rows.items():
        for field, value in row.items():
            if value is None:
                assert expected[rid][field] is None
            else:
                assert value == pytest.approx(expected[rid][field], abs=atol, rel=rtol)


@pytest.mark.parametrize("seed", SEEDS)
def test_bambi_reference_matches_vectorized_quadrature_oracle(seed):
    case = make("bambi-modeling", seed)
    draws = parse_draws(case)
    sites = json_of(case, "model.json")["observed_sites"]
    for s in sites:  # file is internally consistent: effect = offset * sigma
        np.testing.assert_allclose(
            draws[f"1|site[{s}]"],
            draws[f"1|site_offset[{s}]"] * draws["1|site_sigma"],
            atol=2e-6,
        )
    assert_rows_close(case.answer["rows"], bambi_oracle(case), atol=1e-6, rtol=1e-8)


@pytest.mark.parametrize("seed", (0, 1, 2, 3))
def test_bambi_new_group_reference_matches_simulation_of_new_site_effects(seed):
    case = make("bambi-modeling", seed)
    model = json_of(case, "model.json")
    draws = parse_draws(case)
    levels = model["treatment"]["levels"]
    contrast = treatment_matrix(model["treatment"]["coding"], len(levels))
    columns = np.column_stack([draws[c] for c in model["treatment"]["columns"]])
    rng = np.random.default_rng(11)
    for r in rows_of(case, "new_data.csv"):
        if r["treatment"] not in levels:
            continue
        eta = (
            draws["Intercept"]
            + draws["scale(x)"]
            * (float(r["x"]) - model["scale_x"]["mean"])
            / model["scale_x"]["sd"]
            + columns @ contrast[levels.index(r["treatment"])]
        )
        eta = eta[:, None] + draws["1|site_sigma"][:, None] * rng.standard_normal(
            (len(eta), 300)
        )
        sim = float(
            (special.expit(eta) if model["link"] == "logit" else np.exp(eta)).mean()
        )
        ref = case.answer["rows"][r["row_id"]]["new_group"]
        assert abs(sim - ref) < (0.01 if model["link"] == "logit" else 0.03 * ref)


@pytest.mark.parametrize("seed", SEEDS)
def test_bambi_grader_accepts_monte_carlo_slack_and_rejects_each_conceptual_error(seed):
    case = make("bambi-modeling", seed)
    model = json_of(case, "model.json")
    ref = case.answer["rows"]
    poisson = model["family"] == "poisson"

    def rebuilt(source):
        return {"rows": source}

    # Within the disclosed tolerance on new_group only.
    ok = roundtrip(case.answer)
    for row in ok["rows"].values():
        if row["new_group"] is not None:
            row["new_group"] *= 1.04 if poisson else 1.0
            row["new_group"] += 0.0 if poisson else 0.015
        for f in ("observed", "population"):
            if row[f] is not None:
                row[f] += 0.0015
    assert case.grade(ok)
    bad = roundtrip(case.answer)
    bad["rows"]["r01"]["population"] += 0.05
    assert not case.grade(bad)

    # Wrong factor coding, wrong x scaling, population used for a new group.
    other = "dummy" if model["treatment"]["coding"].startswith("sum") else "sum"
    assert not case.grade(rebuilt(bambi_oracle(case, coding=other)))
    rows = rows_of(case, "new_data.csv")
    xs = np.array([float(r["x"]) for r in rows])
    assert not case.grade(
        rebuilt(bambi_oracle(case, x_stats=(xs.mean(), xs.std(ddof=1))))
    )
    population_as_new = roundtrip(case.answer)
    for row in population_as_new["rows"].values():
        row["new_group"] = row["population"]
    assert not case.grade(population_as_new)

    # Site effects ignored for observed sites; null where a value is required.
    no_site = roundtrip(case.answer)
    for row in no_site["rows"].values():
        if row["observed"] is not None:
            row["observed"] = row["population"]
    assert not case.grade(no_site)
    imputed = roundtrip(case.answer)
    imputed["rows"]["r07"] = {"observed": None, "population": 0.5, "new_group": 0.5}
    assert not case.grade(imputed)
    missing_obs = roundtrip(case.answer)
    missing_obs["rows"]["r01"]["observed"] = None
    assert not case.grade(missing_obs)
    new_site_observed = roundtrip(case.answer)
    new_site_observed["rows"]["r05"]["observed"] = ref["r05"]["population"]
    assert not case.grade(new_site_observed)

    # Raw offsets used as site effects (forgetting the multiplication by sigma).
    draws = parse_draws(case)
    levels = model["treatment"]["levels"]
    columns = np.column_stack([draws[c] for c in model["treatment"]["columns"]])
    contrast = treatment_matrix(model["treatment"]["coding"], len(levels))
    offsets = roundtrip(case.answer)
    for r in rows:
        col = f"1|site_offset[{r['site']}]"
        if col in draws and r["treatment"] in levels:
            eta = (
                draws["Intercept"]
                + draws["scale(x)"]
                * (float(r["x"]) - model["scale_x"]["mean"])
                / model["scale_x"]["sd"]
                + columns @ contrast[levels.index(r["treatment"])]
            )
            link = special.expit if model["link"] == "logit" else np.exp
            offsets["rows"][r["row_id"]]["observed"] = float(
                link(eta + draws[col]).mean()
            )
    assert not case.grade(offsets)


@pytest.mark.parametrize("seed", SEEDS)
def test_bambi_inverse_link_of_mean_linear_predictor_is_not_the_requested_quantity(
    seed,
):
    case = make("bambi-modeling", seed)
    model = json_of(case, "model.json")
    draws = parse_draws(case)
    levels = model["treatment"]["levels"]
    columns = np.column_stack([draws[c] for c in model["treatment"]["columns"]])
    contrast = treatment_matrix(model["treatment"]["coding"], len(levels))
    link = special.expit if model["link"] == "logit" else np.exp
    plug_in = roundtrip(case.answer)
    for r in rows_of(case, "new_data.csv"):
        if r["treatment"] not in levels:
            continue
        eta = (
            draws["Intercept"]
            + draws["scale(x)"]
            * (float(r["x"]) - model["scale_x"]["mean"])
            / model["scale_x"]["sd"]
            + columns @ contrast[levels.index(r["treatment"])]
        )
        plug_in["rows"][r["row_id"]]["population"] = float(link(eta.mean()))
        if f"1|site[{r['site']}]" in draws:
            plug_in["rows"][r["row_id"]]["observed"] = float(
                link((eta + draws[f"1|site[{r['site']}]"]).mean())
            )
    assert not case.grade(plug_in)


def test_bambi_seed_cycle_covers_family_and_coding_and_rows_include_holdouts():
    seen = set()
    for seed in range(4):
        model = json_of(make("bambi-modeling", seed), "model.json")
        seen.add((model["family"], model["treatment"]["coding"].split()[0]))
    assert len(seen) == 4
    case = make("bambi-modeling", 0)
    rows = rows_of(case, "new_data.csv")
    model = json_of(case, "model.json")
    assert any(r["site"] not in model["observed_sites"] for r in rows)
    assert any(r["treatment"] not in model["treatment"]["levels"] for r in rows)
    assert len(parse_draws(case)["chain"]) == 800


# ------------------------------------------------------------------ pymc-extras


def parse_hmm(case):
    model = json_of(case, "model.json")
    ys = []
    for r in rows_of(case, "observations.csv"):
        ys.append(None if r["y"] == "" else float(r["y"]))
    return model, ys


def emission_logpmf(model, ys):
    e = model["emission"]
    out = np.zeros((len(ys), 3))
    for t, y in enumerate(ys):
        if y is None:
            continue
        for k in range(3):
            if e["family"] == "Poisson":
                out[t, k] = stats.poisson.logpmf(int(y), e["rates_by_state"][k])
            else:
                out[t, k] = stats.norm.logpdf(
                    y, e["means_by_state"][k], e["sds_by_state"][k]
                )
    return out


def log_forward_backward(pi0, trans, loglik):
    """Log-space forward-backward with scipy.special.logsumexp."""
    t_max = len(loglik)
    log_a = np.zeros((t_max, 3))
    log_b = np.zeros((t_max, 3))
    log_t = np.log(trans)
    log_a[0] = np.log(pi0) + loglik[0]
    for t in range(1, t_max):
        log_a[t] = special.logsumexp(log_a[t - 1][:, None] + log_t, axis=0) + loglik[t]
    for t in range(t_max - 2, -1, -1):
        log_b[t] = special.logsumexp(
            log_t + (loglik[t + 1] + log_b[t + 1])[None, :], axis=1
        )
    smoothed = np.exp(
        log_a + log_b - special.logsumexp(log_a + log_b, axis=1, keepdims=True)
    )
    return smoothed, log_a, special.logsumexp(log_a[-1])


def forecast_oracle(model, log_a_last, horizon_override=None):
    trans = np.array(model["transition"])
    state = np.exp(log_a_last - special.logsumexp(log_a_last))
    state = state @ np.linalg.matrix_power(
        trans, horizon_override or model["forecast"]["horizon"]
    )
    e = model["emission"]
    cut = float(model["forecast"]["event"].split()[-1])
    if e["family"] == "Poisson":
        tail = stats.poisson.sf(cut - 1, e["rates_by_state"])
    else:
        tail = stats.norm.sf(cut, e["means_by_state"], e["sds_by_state"])
    return state, float(state @ tail)


@pytest.mark.parametrize("seed", SEEDS)
def test_pymc_extras_reference_matches_log_space_forward_backward(seed):
    case = make("pymc-extras", seed)
    model, ys = parse_hmm(case)
    smoothed, log_a, loglik = log_forward_backward(
        np.array(model["initial_distribution"]),
        np.array(model["transition"]),
        emission_logpmf(model, ys),
    )
    ref = case.answer
    assert set(ref["smoothed"]) == {str(t) for t in model["smoothing_times"]}
    for t in model["smoothing_times"]:
        np.testing.assert_allclose(ref["smoothed"][str(t)], smoothed[t - 1], atol=1e-10)
        assert sum(ref["smoothed"][str(t)]) == pytest.approx(1.0, abs=1e-12)
    state, event = forecast_oracle(model, log_a[-1])
    np.testing.assert_allclose(ref["forecast"]["state"], state, atol=1e-10)
    assert ref["forecast"]["event_probability"] == pytest.approx(event, abs=1e-10)
    assert ref["log_marginal_likelihood"] == pytest.approx(loglik, abs=1e-9)


def test_hmm_helper_matches_exhaustive_path_enumeration_with_missing_values():
    import itertools

    pi0 = [0.5, 0.3, 0.2]
    trans = [[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.05, 0.15, 0.8]]
    emission = ("poisson", {"rates": [1.5, 5.0, 9.0]})
    ys = [2, None, 6, 11, None, 4]
    smoothed, filtered, loglik = core._hmm_reference(pi0, trans, emission, ys)
    paths = list(itertools.product(range(3), repeat=len(ys)))
    weights = []
    for path in paths:
        w = pi0[path[0]]
        for a, b in zip(path, path[1:]):
            w *= trans[a][b]
        for s, y in zip(path, ys):
            if y is not None:
                w *= stats.poisson.pmf(y, emission[1]["rates"][s])
        weights.append(w)
    total = sum(weights)
    assert loglik == pytest.approx(math.log(total), abs=1e-12)
    for t in range(len(ys)):
        marginal = [
            sum(w for p, w in zip(paths, weights) if p[t] == k) / total
            for k in range(3)
        ]
        assert smoothed[t] == pytest.approx(marginal, abs=1e-12)


def test_hmm_helper_matches_pymc_extras_marginalized_log_density():
    pm = pytest.importorskip("pymc")
    pmx = pytest.importorskip("pymc_extras")
    from pymc_extras.distributions import DiscreteMarkovChain

    pi0 = np.array([0.5, 0.3, 0.2])
    trans = np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.05, 0.15, 0.8]])
    means, sds = [-1.0, 0.5, 2.0], [0.9, 1.0, 1.1]
    ys = [0.2, -1.1, 0.4, 2.2, 1.9, -0.7]
    with pm.Model() as hmm:
        states = DiscreteMarkovChain(
            "states", P=trans, init_dist=pm.Categorical.dist(p=pi0), steps=len(ys) - 1
        )
        pm.Normal(
            "y",
            mu=pm.math.stack(means)[states],
            sigma=pm.math.stack(sds)[states],
            observed=np.array(ys),
        )
    marginal = pmx.marginalize(hmm, ["states"])
    logp = float(marginal.compile_logp(vars=[marginal["y"]])({}))
    _, _, ref = core._hmm_reference(
        list(pi0), trans.tolist(), ("normal", {"means": means, "sds": sds}), ys
    )
    assert logp == pytest.approx(ref, abs=1e-6)


@pytest.mark.parametrize("seed", SEEDS)
def test_pymc_extras_grader_accepts_rounding_and_rejects_non_posterior_answers(seed):
    case = make("pymc-extras", seed)
    model, ys = parse_hmm(case)
    pi0, trans = np.array(model["initial_distribution"]), np.array(model["transition"])
    loglik_matrix = emission_logpmf(model, ys)
    smoothed, log_a, loglik = log_forward_backward(pi0, trans, loglik_matrix)
    times = model["smoothing_times"]
    answer = case.answer

    rounded = roundtrip(answer)
    for t in times:
        rounded["smoothed"][str(t)] = [round(p, 4) for p in rounded["smoothed"][str(t)]]
    rounded["forecast"]["state"] = [round(p, 4) for p in rounded["forecast"]["state"]]
    rounded["forecast"]["event_probability"] = round(
        rounded["forecast"]["event_probability"], 4
    )
    rounded["log_marginal_likelihood"] = round(rounded["log_marginal_likelihood"], 2)
    assert case.grade(rounded)

    def with_smoothed(matrix):
        doc = roundtrip(answer)
        for t in times:
            doc["smoothed"][str(t)] = [float(x) for x in matrix[t - 1]]
        return doc

    # Filtering instead of smoothing.
    _, filt_log, _ = log_forward_backward(pi0, trans, loglik_matrix)
    filtered = np.exp(filt_log - special.logsumexp(filt_log, axis=1, keepdims=True))
    assert not case.grade(with_smoothed(filtered))
    # Most likely marginal state only (a mode, not a distribution).
    modes = np.eye(3)[smoothed.argmax(axis=1)]
    assert not case.grade(with_smoothed(modes))
    # Unnormalized forward-backward products.
    unnormalized = np.exp(log_a)
    assert not case.grade(with_smoothed(unnormalized))
    # Initial distribution applied one step too early (as the state before t=1).
    shifted, _, _ = log_forward_backward(pi0 @ trans, trans, loglik_matrix)
    assert not case.grade(with_smoothed(shifted))
    # Missing readings imputed as zero instead of marginalized.
    zero_filled = emission_logpmf(model, [0.0 if y is None else y for y in ys])
    assert not case.grade(
        with_smoothed(log_forward_backward(pi0, trans, zero_filled)[0])
    )

    # Forecast built from the most likely end state or the long-run proportions.
    mode_state = np.exp(log_a[-1] - special.logsumexp(log_a[-1])).argmax()
    one_hot = np.full(3, -np.inf)
    one_hot[mode_state] = 0.0
    long_run = np.log(np.linalg.matrix_power(trans, 500)[0])
    for log_start in (one_hot, long_run):
        state, event = forecast_oracle(model, log_start)
        doc = roundtrip(answer)
        doc["forecast"] = {"state": state.tolist(), "event_probability": event}
        assert not case.grade(doc)
    # Event threshold read as the other inequality.
    doc = roundtrip(answer)
    e = model["emission"]
    cut = float(model["forecast"]["event"].split()[-1])
    state, _ = forecast_oracle(model, log_a[-1])
    if e["family"] == "Poisson":
        tail = stats.poisson.sf(cut, e["rates_by_state"])
    else:
        tail = stats.norm.cdf(cut, e["means_by_state"], e["sds_by_state"])
    doc["forecast"]["event_probability"] = float(state @ tail)
    assert not case.grade(doc)
    # Forecast one step short and the likelihood of an incomplete data set.
    doc = roundtrip(answer)
    short_state, short_event = forecast_oracle(model, log_a[-1], horizon_override=2)
    doc["forecast"] = {"state": short_state.tolist(), "event_probability": short_event}
    assert not case.grade(doc)
    doc = roundtrip(answer)
    doc["log_marginal_likelihood"] += 0.05
    assert not case.grade(doc)


def test_pymc_extras_targets_include_the_hard_marginals():
    case = make("pymc-extras", 5)
    model, ys = parse_hmm(case)
    times = model["smoothing_times"]
    first, last = times[0], times[-1]
    assert first == 1 and last == len(ys)
    missing = [t + 1 for t, y in enumerate(ys) if y is None]
    assert set(missing) & set(times)
    assert any(max(case.answer["smoothed"][str(t)]) < 0.9 for t in times)


def _hmm_with(case, mutate):
    doc = roundtrip(case.answer)
    mutate(doc)
    return case.grade(doc)


@pytest.mark.parametrize("seed", SEEDS)
def test_pymc_extras_grader_accepts_coarse_rounding_but_not_oversum_vectors(
    seed,
):
    case = make("pymc-extras", seed)
    times = list(case.answer["smoothed"])

    def rounded(doc, digits):
        for t in times:
            doc["smoothed"][t] = [round(p, digits) for p in doc["smoothed"][t]]
        doc["forecast"]["state"] = [round(p, digits) for p in doc["forecast"]["state"]]

    # Three-decimal output shifts a vector's total by up to 0.0015.
    assert _hmm_with(case, lambda doc: rounded(doc, 3))

    # Each component stays within the 0.003 per-component tolerance, but the
    # vector totals 1.0087: not a probability vector.
    def oversum_forecast(doc):
        doc["forecast"]["state"] = [p + 0.0029 for p in doc["forecast"]["state"]]

    def oversum_smoothed(doc):
        doc["smoothed"][times[0]] = [p + 0.0029 for p in doc["smoothed"][times[0]]]

    def undersum_smoothed(doc):
        doc["smoothed"][times[-1]] = [p - 0.0029 for p in doc["smoothed"][times[-1]]]

    for mutate in (oversum_forecast, oversum_smoothed, undersum_smoothed):
        assert not _hmm_with(case, mutate)

    # Small excess that rounding could explain is still accepted.
    def rounding_sized_excess(doc):
        doc["forecast"]["state"][0] += 0.0015

    assert _hmm_with(case, rounding_sized_excess)


@pytest.mark.parametrize("seed", (3, 7))
def test_pymc_extras_grader_rejects_a_negative_entry_even_when_the_vector_sums_to_one(
    seed,
):
    case = make("pymc-extras", seed)
    # Smoothed vectors here have an entry below the 0.003 per-component tolerance.
    time, vector = min(case.answer["smoothed"].items(), key=lambda item: min(item[1]))
    low = min(range(3), key=vector.__getitem__)
    assert vector[low] < 0.0025

    def negative(doc):
        shifted = doc["smoothed"][time]
        shifted[(low + 1) % 3] += vector[low] + 0.0005
        shifted[low] = -0.0005

    doc = roundtrip(case.answer)
    negative(doc)
    assert sum(doc["smoothed"][time]) == pytest.approx(1.0, abs=1e-12)
    assert abs(doc["smoothed"][time][low] - vector[low]) < 0.003
    assert case.grade(doc) is False
    # The same shift to a nonnegative value is within tolerance and accepted.
    doc["smoothed"][time][low] = 0.0
    doc["smoothed"][time][(low + 1) % 3] = vector[(low + 1) % 3] + vector[low]
    assert case.grade(doc)
