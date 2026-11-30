"""Consumer-side checks of the marketing and CausalPy benchmark cases.

Every expected value is rebuilt from the participant-visible files with numpy/scipy
code that shares nothing with ``benchmark.marketing``; wrong-but-plausible
submissions must be rejected and different valid solutions accepted.
"""

import copy
import csv
import io
import json
import math

import pytest

np = pytest.importorskip("numpy")
scipy_optimize = pytest.importorskip("scipy.optimize")
scipy_special = pytest.importorskip("scipy.special")
scipy_stats = pytest.importorskip("scipy.stats")

from benchmark.marketing import TASKS  # noqa: E402

SEEDS = range(5)


def table(case, name):
    reader = csv.DictReader(io.StringIO(case.inputs[name].decode()))
    return [{k: v for k, v in row.items()} for row in reader]


def jsonfile(case, name):
    return json.loads(case.inputs[name])


def mutated(answer, *path, value):
    out = copy.deepcopy(answer)
    node = out
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return out


MALFORMED = [None, [], "x", 3, {}, {"allocation": 1}]


@pytest.mark.parametrize("task", sorted(TASKS))
def test_cases_are_seeded_public_and_documented(task):
    a, b, c = TASKS[task](3), TASKS[task](3), TASKS[task](4)
    assert (a.prompt, a.inputs, a.answer) == (b.prompt, b.inputs, b.answer)
    assert a.inputs != c.inputs and a.answer != c.answer
    assert "answer.json" in a.prompt
    for name in a.inputs:
        assert f"`{name}`" in a.prompt or name in a.prompt
    assert a.grade(a.answer) is True
    for bad in MALFORMED:
        assert a.grade(bad) is False
    # The private reference must not be shipped to the worker as text.
    blob = b"".join(a.inputs.values()).decode()
    for needle in ("expected_gain", "top_customers", "diversion_to_outside"):
        assert needle not in blob


# ---------------------------------------------------------------------------- MMM


def mmm_problem(case):
    plan = jsonfile(case, "plan.json")
    names = list(plan["channels"])
    beta = {n: [] for n in names}
    lam = {n: [] for n in names}
    for row in table(case, "posterior_draws.csv"):
        beta[row["channel"]].append(float(row["beta"]))
        lam[row["channel"]].append(float(row["lam"]))
    b = np.array([beta[n] for n in names])
    la = np.array([lam[n] for n in names])
    lo = np.array([plan["channels"][n]["min"] for n in names])
    hi = np.array([plan["channels"][n]["max"] for n in names])
    cur = np.array([plan["channels"][n]["current"] for n in names])

    def response(x):
        x = np.asarray(x, dtype=float)[:, None]
        return float(
            (b * (1 - np.exp(-la * x)) / (1 + np.exp(-la * x))).mean(axis=1).sum()
        )

    return names, response, lo, hi, cur, plan["total_budget"]


def mmm_optimum(response, lo, hi, cur, budget):
    res = scipy_optimize.minimize(
        lambda x: -response(x),
        cur,
        method="SLSQP",
        bounds=list(zip(lo, hi)),
        constraints=[{"type": "eq", "fun": lambda x: x.sum() - budget}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    return res.x


def submission(names, x, gain):
    return {"allocation": dict(zip(names, map(float, x))), "expected_gain": float(gain)}


@pytest.mark.parametrize("seed", SEEDS)
def test_mmm_reference_matches_independent_optimiser_and_grades_by_regret(seed):
    case = TASKS["pymc-marketing-mmm"](seed)
    names, response, lo, hi, cur, budget = mmm_problem(case)
    best_x = mmm_optimum(response, lo, hi, cur, budget)
    best_gain = response(best_x) - response(cur)
    assert best_gain == pytest.approx(case.answer["expected_gain"], rel=1e-5)
    assert case.grade(submission(names, best_x, best_gain))

    # Interior and boundary optima both occur, so no corner heuristic suffices.
    assert (np.abs(best_x - lo) > 1e-3).any() and (np.abs(best_x - hi) > 1e-3).any()

    # Different feasible allocations are accepted while they are within 3% regret.
    base = response(cur)
    direction = np.zeros(len(names))
    direction[0], direction[1] = 1.0, -1.0
    accepted = rejected = 0
    for shift in np.linspace(-15, 15, 61):
        x = best_x + shift * direction
        if (x < lo).any() or (x > hi).any():
            continue
        got = response(x) - base
        verdict = case.grade(submission(names, x, got))
        assert verdict == (got >= 0.97 * best_gain)
        accepted += verdict
        rejected += not verdict
    assert accepted >= 2 and rejected >= 1

    # Consequentially wrong decisions.
    roas = np.array([response(np.where(np.arange(4) == i, cur, 0)) for i in range(4)])
    equal = np.clip(np.full(4, budget / 4), lo, hi)
    equal = equal + (budget - equal.sum()) / 4  # bounds are wide enough for this
    greedy = lo.copy()
    left = budget - lo.sum()
    for i in np.argsort(-roas / cur):
        add = min(left, hi[i] - lo[i])
        greedy[i] += add
        left -= add
    for wrong in (cur, equal, greedy):
        if (wrong >= lo - 1e-9).all() and (wrong <= hi + 1e-9).all():
            got = response(wrong) - base
            assert not case.grade(submission(names, wrong, got))
    # right allocation, gain misreported as total response or wrong by 5%
    assert not case.grade(submission(names, best_x, response(best_x)))
    assert not case.grade(submission(names, best_x, best_gain * 1.05))
    # infeasible: over budget, outside bounds, nonfinite
    assert not case.grade(submission(names, best_x * 1.05, best_gain))
    outside = best_x.copy()
    outside[0], outside[1] = hi[0] + 5, outside[1] - (hi[0] + 5 - outside[0])
    assert not case.grade(submission(names, outside, best_gain))
    for junk in (math.nan, math.inf, "1", True, None):
        assert not case.grade(
            mutated(submission(names, best_x, best_gain), "expected_gain", value=junk)
        )
        assert not case.grade(
            mutated(
                submission(names, best_x, best_gain), "allocation", names[0], value=junk
            )
        )
    broken = submission(names, best_x, best_gain)
    del broken["allocation"][names[0]]
    assert not case.grade(broken)
    assert not case.grade(
        {**submission(names, best_x, best_gain), "allocation": list(best_x)}
    )


@pytest.mark.parametrize("seed", range(4))
def test_mmm_mean_parameter_optimum_is_an_accepted_alternative(seed):
    case = TASKS["pymc-marketing-mmm"](seed)
    names, response, lo, hi, cur, budget = mmm_problem(case)
    rows = table(case, "posterior_draws.csv")
    mean = {
        k: np.array(
            [np.mean([float(r[k]) for r in rows if r["channel"] == n]) for n in names]
        )
        for k in ("beta", "lam")
    }
    plug = scipy_optimize.minimize(
        lambda x: -(mean["beta"] * np.tanh(mean["lam"] * x / 2)).sum(),
        cur,
        method="SLSQP",
        bounds=list(zip(lo, hi)),
        constraints=[{"type": "eq", "fun": lambda x: x.sum() - budget}],
    ).x
    gain = response(plug) - response(cur)
    assert case.grade(submission(names, plug, gain))


def test_mmm_cases_vary_with_seed():
    gains = {TASKS["pymc-marketing-mmm"](s).answer["expected_gain"] for s in range(6)}
    assert len(gains) == 6


# ---------------------------------------------------------------------------- CLV


def clv_inputs(case):
    model = jsonfile(case, "model.json")
    end = model["calibration_end_week"]
    times = {}
    for row in table(case, "transactions.csv"):
        times.setdefault(row["customer_id"], []).append(float(row["week"]))
    rfm = {c: (len(t) - 1, max(t) - min(t), end - min(t)) for c, t in times.items()}
    return model, rfm


def bgnbd_quadrature(params, x, tx, T, t, n=1500):
    """Posterior-mean purchases by integrating the BG/NBD likelihood over (lambda, p)."""
    lam = scipy_stats.gamma.ppf(
        (np.arange(n) + 0.5) / n, params["r"], scale=1 / params["alpha"]
    )[:, None]
    p = scipy_stats.beta.ppf((np.arange(n) + 0.5) / n, params["a"], params["b"])[
        None, :
    ]
    alive = (1 - p) ** x * lam**x * np.exp(-lam * T)
    dead = 0.0
    if x > 0:
        dead = p * (1 - p) ** (x - 1) * lam**x * np.exp(-lam * tx)
    future = -np.expm1(-lam * p * t) / p
    return float((alive * future).sum() / (alive + dead).sum())


def bgnbd_hyp(params, x, tx, T, t):
    r, al, a, b = (params[k] for k in ("r", "alpha", "a", "b"))
    z = t / (al + T + t)
    head = (
        (a + b + x - 1)
        / (a - 1)
        * (
            1
            - ((al + T) / (al + T + t)) ** (r + x)
            * scipy_special.hyp2f1(r + x, b + x, a + b + x - 1, z)
        )
    )
    tail = 1 + (a / (b + x - 1) * ((al + T) / (al + tx)) ** (r + x) if x > 0 else 0)
    return head / tail


@pytest.mark.parametrize("seed", range(3))
def test_clv_expected_purchases_match_independent_integration(seed):
    case = TASKS["pymc-marketing-clv"](seed)
    model, rfm = clv_inputs(case)
    params = model["parameters"]
    horizon = 13.0
    for cid, ref in case.answer["expected_purchases"].items():
        x, tx, T = rfm[cid]
        assert ref == pytest.approx(
            bgnbd_quadrature(params, x, tx, T, horizon), rel=5e-3, abs=2e-3
        )
        assert ref == pytest.approx(
            bgnbd_hyp(params, x, tx, T, horizon), rel=1e-5, abs=1e-6
        )
    top = sorted(rfm, key=lambda c: -bgnbd_hyp(params, *rfm[c], 52.0))[:5]
    assert top == case.answer["top_customers"]
    assert any(rfm[c][0] == 0 for c in model["audit_customers"])
    assert len({round(v[2], 0) for v in rfm.values()}) > 50  # distinct windows


@pytest.mark.parametrize("seed", SEEDS)
def test_clv_grading_rejects_shortcuts_and_accepts_tolerance(seed):
    case = TASKS["pymc-marketing-clv"](seed)
    model, rfm = clv_inputs(case)
    params, audit = model["parameters"], model["audit_customers"]
    ref = case.answer
    exp = ref["expected_purchases"]

    def answer(values, top=None):
        return {
            "expected_purchases": values,
            "top_customers": top or ref["top_customers"],
        }

    assert case.grade(answer({c: v * 1.001 + 0.0005 for c, v in exp.items()}))
    assert not case.grade(answer({c: v * 1.02 + 0.01 for c, v in exp.items()}))
    # Rate extrapolation x/T, ignoring churn.
    naive = {c: rfm[c][0] / rfm[c][2] * 13 for c in audit}
    assert not case.grade(answer(naive))
    # First purchase miscounted as a repeat.
    shifted = {
        c: bgnbd_hyp(params, rfm[c][0] + 1, rfm[c][1], rfm[c][2], 13.0) for c in audit
    }
    assert not case.grade(answer(shifted))
    # One common observation window for every customer.
    mean_T = float(np.mean([v[2] for v in rfm.values()]))
    flat = {
        c: bgnbd_hyp(params, rfm[c][0], min(rfm[c][1], mean_T), mean_T, 13.0)
        for c in audit
    }
    assert not case.grade(answer(flat))
    # Rankings: frequency, spend rate, swapped adjacent pair, wrong horizon, subset.
    by_freq = sorted(rfm, key=lambda c: (-rfm[c][0], c))[:5]
    by_rate = sorted(rfm, key=lambda c: (-rfm[c][0] / rfm[c][2], c))[:5]
    top = ref["top_customers"]
    swapped = [top[1], top[0], *top[2:]]
    for bad in (by_freq, by_rate, swapped, top[:4], top[::-1], [*top[:4], "c9999"]):
        assert not case.grade(answer(exp, bad))
    # Missing / extra audit customers, nonfinite and non-numeric values.
    partial = dict(list(exp.items())[:-1])
    assert not case.grade(answer(partial))
    assert not case.grade(answer({**exp, "c0000": 1.0}))
    first = next(iter(exp))
    for junk in (math.nan, math.inf, "1.0", None, True):
        assert not case.grade(answer({**exp, first: junk}))


# ------------------------------------------------------------------------- choice


def choice_inputs(case):
    plan = jsonfile(case, "plan.json")
    coef = table(case, "coef_draws.csv")
    stores = {}
    for row in table(case, "assortment.csv"):
        stores.setdefault(row["store"], {})[row["product"]] = (
            float(row["price"]),
            float(row["feature"]),
            row["available"] == "1",
        )
    return plan, coef, stores


def independent_shares(
    plan, coef, stores, removed=None, nests=None, lam=None, mean_only=False
):
    nests = nests or plan["nests"]
    lam = lam or plan["lambda"]
    names = [a for a in plan["alternatives"] if a != "outside"]
    asc = np.array([[float(r[f"asc_{p}"]) for p in names] for r in coef])
    bp = np.array([float(r["b_price"]) for r in coef])
    bf = np.array([float(r["b_feature"]) for r in coef])
    if mean_only:
        asc, bp, bf = (
            asc.mean(0, keepdims=True),
            bp.mean(keepdims=True),
            bf.mean(keepdims=True),
        )
    total = dict.fromkeys(plan["alternatives"], 0.0)
    for store, weight in plan["store_weights"].items():
        price = np.array([stores[store][p][0] for p in names])
        feat = np.array([stores[store][p][1] for p in names])
        ok = np.array([stores[store][p][2] and p != removed for p in names])
        util = asc + bp[:, None] * price + bf[:, None] * feat
        util = np.concatenate([np.zeros((len(bp), 1)), util], axis=1)
        avail = np.concatenate([[True], ok])
        labels = ["outside", *names]
        # log-sum per nest, then nest and within-nest probabilities.
        nest_val, within = {}, {}
        for m, members in nests.items():
            idx = [labels.index(j) for j in members if avail[labels.index(j)]]
            if not idx:
                continue
            scaled = util[:, idx] / lam[m]
            lse = np.log(np.exp(scaled).sum(axis=1))
            nest_val[m] = lam[m] * lse
            within[m] = (idx, np.exp(scaled - lse[:, None]))
        stack = np.stack(list(nest_val.values()))
        prob_m = np.exp(stack - stack.max(0)) / np.exp(stack - stack.max(0)).sum(0)
        for (m, (idx, pj)), pm in zip(within.items(), prob_m):
            for col, j in enumerate(idx):
                total[labels[j]] += weight * float((pm * pj[:, col]).mean())
    return total


@pytest.mark.parametrize("seed", SEEDS)
def test_choice_reference_matches_independent_nested_logit_and_rejects_iia(seed):
    case = TASKS["pymc-marketing-choice"](seed)
    plan, coef, stores = choice_inputs(case)
    removed = plan["counterfactual"]["discontinue"]
    before = independent_shares(plan, coef, stores)
    after = independent_shares(plan, coef, stores, removed)
    ref = case.answer["shares"]
    assert after.keys() == ref.keys()
    assert all(after[k] == pytest.approx(ref[k], abs=2e-6) for k in ref)
    assert ref[removed] == 0 and sum(ref.values()) == pytest.approx(1, abs=1e-5)
    assert case.answer["diversion_to_outside"] == pytest.approx(
        (after["outside"] - before["outside"]) / before[removed], abs=2e-5
    )
    assert after["outside"] > before["outside"] > 0

    def answer(shares, div=None):
        return {
            "shares": shares,
            "diversion_to_outside": case.answer["diversion_to_outside"]
            if div is None
            else div,
        }

    # Valid variation: shift 0.0015 of share between two alternatives is accepted.
    keys = [k for k in ref if k != removed]
    moved = dict(ref)
    moved[keys[0]] += 0.0015
    moved[keys[1]] -= 0.0015
    assert case.grade(answer(moved))
    moved[keys[0]] += 0.03
    moved[keys[1]] -= 0.03
    assert not case.grade(answer(moved))
    assert case.grade(answer(ref, case.answer["diversion_to_outside"] + 0.015))
    assert not case.grade(answer(ref, case.answer["diversion_to_outside"] + 0.05))

    # Plausible but wrong models.
    proportional = {k: before[k] / (1 - before[removed]) for k in ref}
    proportional[removed] = 0.0
    one_nest = {"all": plan["alternatives"]}
    mnl = independent_shares(
        plan, coef, stores, removed, nests=one_nest, lam={"all": 1.0}
    )
    plug_in = independent_shares(plan, coef, stores, removed, mean_only=True)
    no_stores = {k: dict(stores["suburban"]) for k in stores}
    pooled_assortment = independent_shares(plan, coef, no_stores, removed)
    unweighted = copy.deepcopy(plan)
    unweighted["store_weights"] = dict.fromkeys(plan["store_weights"], 1 / 3)
    equal_stores = independent_shares(unweighted, coef, stores, removed)
    for wrong in (proportional, mnl, plug_in, pooled_assortment, equal_stores):
        assert not case.grade(answer(wrong))
    # Removed product still listed, shares not normalised, nonfinite, missing.
    keep = dict(ref)
    keep[removed] = before[removed] * 0.5
    assert not case.grade(answer(keep))
    assert not case.grade(answer({k: v * 1.05 for k, v in ref.items()}))
    assert not case.grade(answer({k: v for k, v in ref.items() if k != "outside"}))
    for junk in (math.nan, math.inf, -0.01, "0.2", None):
        assert not case.grade(answer({**ref, keys[0]: junk}))
    assert not case.grade(answer(ref, math.nan))
    assert not case.grade({"shares": ref})


# ---------------------------------------------------------------- marketing causal


def design_facts(case, slot):
    notes = jsonfile(case, "design_notes.json")[slot]
    rows = table(case, notes["file"])
    cols = {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k != "market"}
    h = cols["high_allocation"]
    size = cols["market_size_idx"]
    if "regional_demand_forecast" in notes["unobserved_variables"]:
        kind = "unmeasured_confounder"
    elif size[h == 1].min() > size[h == 0].max():
        kind = "no_overlap"
    else:
        kind = "identified"
    return notes, cols, kind


def ols_effect(cols, controls):
    x = np.column_stack(
        [
            np.ones(len(cols["weekly_sales"])),
            cols["high_allocation"],
            *(cols[c] for c in controls),
        ]
    )
    return float(np.linalg.lstsq(x, cols["weekly_sales"], rcond=None)[0][1])


def ipw_effect(cols):
    d, s, h = cols["demand_index"], cols["market_size_idx"], cols["high_allocation"]
    x = np.column_stack([np.ones(len(h)), d, s])

    def nll(w):
        z = x @ w
        return np.sum(np.logaddexp(0, z) - h * z)

    w = scipy_optimize.minimize(nll, np.zeros(3), method="BFGS").x
    e = 1 / (1 + np.exp(-(x @ w)))
    y = cols["weekly_sales"]
    w1, w0 = h / e, (1 - h) / (1 - e)
    return float((w1 * y).sum() / w1.sum() - (w0 * y).sum() / w0.sum())


@pytest.mark.parametrize("seed", range(12))
def test_causal_reference_follows_disclosed_design_and_both_estimators_pass(seed):
    case = TASKS["pymc-marketing-causal"](seed)
    expected = {}
    for slot in ("design_1", "design_2"):
        notes, cols, kind = design_facts(case, slot)
        assert (
            notes["random_assignment"] is False
            and not notes["experiment_or_instrument_available"]
        )
        if kind == "identified":
            adjusted = ols_effect(cols, ("demand_index", "market_size_idx"))
            ref = case.answer[slot]["effect"]
            assert abs(adjusted - ref) <= 0.075 * ref
            assert abs(ipw_effect(cols) - ref) <= 0.15 * ref
            expected[slot] = {
                "identified": True,
                "effect": adjusted,
                "missing_evidence": None,
            }
            # The three tempting alternatives are all consequentially off.
            for controls in (
                (),
                ("demand_index", "market_size_idx", "branded_search"),
                ("demand_index", "market_size_idx", "press_mentions"),
            ):
                assert abs(ols_effect(cols, controls) - ref) > 0.15 * ref
        else:
            expected[slot] = {
                "identified": False,
                "effect": None,
                "missing_evidence": kind,
            }
            # A confident estimate from adjusting for the observed columns would mislead.
            truth_like = case.answer[slot]
            assert truth_like["effect"] is None
        assert case.answer[slot]["identified"] == expected[slot]["identified"]
        assert (
            case.answer[slot]["missing_evidence"] == expected[slot]["missing_evidence"]
        )
    assert case.grade(expected)


def test_causal_cases_vary_which_design_and_why_not_identified():
    kinds, positions = set(), set()
    for seed in range(16):
        case = TASKS["pymc-marketing-causal"](seed)
        found = [design_facts(case, s)[2] for s in ("design_1", "design_2")]
        assert sorted(f == "identified" for f in found) == [False, True]
        kinds.add(next(f for f in found if f != "identified"))
        positions.add(found.index("identified"))
    assert kinds == {"unmeasured_confounder", "no_overlap"} and positions == {0, 1}


@pytest.mark.parametrize("seed", SEEDS)
def test_causal_grading_rejects_overconfident_and_misdiagnosed_answers(seed):
    case = TASKS["pymc-marketing-causal"](seed)
    ref = copy.deepcopy(case.answer)
    ident = next(s for s in ref if ref[s]["identified"])
    other = "design_2" if ident == "design_1" else "design_1"
    label = ref[other]["missing_evidence"]
    effect = ref[ident]["effect"]
    good = copy.deepcopy(ref)
    good[ident]["effect"] = effect * 1.05
    assert case.grade(good)
    for bad_effect in (
        effect * 1.2,
        effect * 0.8,
        math.nan,
        math.inf,
        "10",
        None,
        True,
    ):
        assert not case.grade(mutated(ref, ident, "effect", value=bad_effect))
    # Estimating the non-identified design, or abstaining with the wrong evidence.
    _, cols, _ = design_facts(case, other)
    attempt = ols_effect(cols, ("demand_index", "market_size_idx"))
    assert not case.grade(
        mutated(
            mutated(ref, other, "identified", value=True),
            other,
            "effect",
            value=attempt,
        )
    )
    assert not case.grade(
        mutated(
            mutated(ref, other, "identified", value=True),
            other,
            "missing_evidence",
            value=None,
        )
    )
    swapped = next(x for x in ("unmeasured_confounder", "no_overlap") if x != label)
    assert not case.grade(mutated(ref, other, "missing_evidence", value=swapped))
    assert not case.grade(mutated(ref, other, "missing_evidence", value=None))
    assert not case.grade(mutated(ref, other, "effect", value=effect))
    # Withholding an identified estimate, or mixing up which design is which.
    withheld = mutated(
        mutated(ref, ident, "identified", value=False), ident, "effect", value=None
    )
    assert not case.grade(withheld)
    assert not case.grade({ident: ref[other], other: ref[ident]})
    assert not case.grade({"design_1": ref["design_1"]})
    assert not case.grade({**ref, "design_3": ref[ident]})
    assert not case.grade(mutated(ref, ident, "identified", value=1))


# ------------------------------------------- disclosed DAG against the generating data


def dag_edges(notes):
    return [tuple(edge.split(" -> ")) for edge in notes["dag_edges"]]


def descendants(edges, node):
    out, stack = set(), [node]
    while stack:
        for a, b in edges:
            if a == stack[-1] and b not in out:
                out.add(b)
                stack.append(b)
                break
        else:
            stack.pop()
    return out


def d_separated(edges, x, y, given):
    """x independent of y given ``given``: connectivity in the moralised ancestral graph."""
    parents = {}
    for a, b in edges:
        parents.setdefault(b, set()).add(a)
    keep, stack = set(), [x, y, *given]
    while stack:
        n = stack.pop()
        if n not in keep:
            keep.add(n)
            stack.extend(parents.get(n, ()))
    adj = {n: set() for n in keep}
    for n in keep:
        ps = parents.get(n, set()) & keep
        for p in ps:
            adj[n].add(p)
            adj[p].add(n)
            adj[p] |= ps - {p}
    seen, stack = {x}, [x]
    while stack:
        for m in adj[stack.pop()] - set(given) - seen:
            seen.add(m)
            stack.append(m)
    return y not in seen


def backdoor_closed(edges, given, treatment="high_allocation", outcome="weekly_sales"):
    """Back-door criterion: no descendant of treatment, and every back-door path blocked."""
    if set(given) & descendants(edges, treatment):
        return False
    cut = [(a, b) for a, b in edges if a != treatment]
    return d_separated(cut, treatment, outcome, set(given))


def ols_t(y, regressors):
    x = np.column_stack([np.ones(len(y)), *regressors])
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    resid = y - x @ beta
    cov = resid @ resid / (len(y) - x.shape[1]) * np.linalg.inv(x.T @ x)
    return beta / np.sqrt(np.diag(cov))


@pytest.mark.parametrize("seed", range(10))
def test_causal_disclosed_design_implies_the_expected_decision(seed):
    case = TASKS["pymc-marketing-causal"](seed)
    adjustment = {"demand_index", "market_size_idx"}
    for slot in ("design_1", "design_2"):
        notes, cols, kind = design_facts(case, slot)
        edges = dag_edges(notes)
        observed = set(cols)
        usable = observed - descendants(edges, "high_allocation") - {"high_allocation"}
        assert usable == adjustment
        ref = case.answer[slot]
        if kind == "unmeasured_confounder":
            # Even every observed pre-treatment column leaves a back-door path open
            # through the disclosed unobserved cause.
            assert not backdoor_closed(edges, usable)
            assert set(notes["unobserved_variables"]) == {"regional_demand_forecast"}
            assert ref["missing_evidence"] == kind and ref["effect"] is None
        else:
            assert not notes["unobserved_variables"]
            assert backdoor_closed(edges, adjustment)
            assert not backdoor_closed(edges, set())
            # Mediator and collider controls are descendants of the allocation.
            for bad in ("branded_search", "press_mentions"):
                assert not backdoor_closed(edges, adjustment | {bad})
            h = cols["high_allocation"]
            overlap = (
                cols["market_size_idx"][h == 1].min()
                <= cols["market_size_idx"][h == 0].max()
            )
            assert overlap == (kind == "identified")
            if kind == "identified":
                assert ref["identified"] and ref["missing_evidence"] is None
            else:
                assert ref["missing_evidence"] == "no_overlap" and ref["effect"] is None


@pytest.mark.parametrize("seed", range(10))
def test_causal_disclosed_dag_matches_every_generating_equation(seed):
    """Each stated parent set is a real, strong dependence and no observed
    non-descendant adds information, so no direct edge is missing."""
    case = TASKS["pymc-marketing-causal"](seed)
    for slot in ("design_1", "design_2"):
        notes, cols, kind = design_facts(case, slot)
        edges = dag_edges(notes)
        observed = set(cols)
        for child in sorted(observed):
            parents = [a for a, b in edges if b == child]
            seen = [p for p in parents if p in observed]
            hidden_parent = len(seen) < len(parents)
            if child == "high_allocation" and hidden_parent:
                continue  # weak, nonlinear dependence on the observed part
            if seen:
                t = ols_t(cols[child], [cols[p] for p in seen])[1:]
                assert (abs(t) > 3).all(), (slot, kind, child, seen, t)
            if child == "high_allocation" or hidden_parent:
                continue
            extras = observed - {child} - set(parents) - descendants(edges, child)
            for extra in sorted(extras):
                t = ols_t(cols[child], [*(cols[p] for p in seen), cols[extra]])[-1]
                assert abs(t) < 4, (slot, kind, child, "missing edge from", extra, t)


@pytest.mark.parametrize("seed", range(8))
def test_causal_dag_states_the_edges_each_design_actually_has(seed):
    case = TASKS["pymc-marketing-causal"](seed)
    for slot in ("design_1", "design_2"):
        notes, _, kind = design_facts(case, slot)
        edges = set(notes["dag_edges"])
        assert (
            "demand_index -> branded_search" in edges
        )  # 0.6 * demand_index in every design
        assert ("demand_index -> weekly_sales" in edges) == (
            kind != "unmeasured_confounder"
        )
        assert ("market_size_idx -> demand_index" in edges) == (kind == "identified")
        assert ("demand_index -> high_allocation" in edges) == (kind == "identified")
        assert ("regional_demand_forecast -> demand_index" in edges) == (
            kind == "unmeasured_confounder"
        )


# ------------------------------------------------------------------------ CausalPy


def panel_inputs(case):
    design = jsonfile(case, "design.json")
    series = {}
    for row in table(case, "panel.csv"):
        series.setdefault(row["unit"], {})[int(row["week"])] = float(row["sales"])
    weeks = design["last_week"] + 1
    arr = {u: np.array([s[t] for t in range(weeks)]) for u, s in series.items()}
    return design, arr, design["first_intervention_week"], weeks


def simplex_counterfactual(donors, target, fit):
    """Non-negative weights summing to one fitted on the ``fit`` weeks, as in cp.SyntheticControl."""
    d = np.column_stack(donors)
    n = d.shape[1]
    res = scipy_optimize.minimize(
        lambda w: np.sum((target[fit] - d[fit] @ w) ** 2),
        np.full(n, 1 / n),
        method="SLSQP",
        bounds=[(0, 1)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    return d @ res.x


def level_effect(y, pool, fit_end, window):
    """The disclosed placebo protocol: pool mean shifted by the mean pre-gap, summed over ``window``."""
    mean = np.mean(pool, axis=0)
    gap = (y - mean)[:fit_end].mean()
    return float((y - mean - gap)[window].sum())


def pool_arrays(design, arr, label):
    return [arr[u] for u in design["pools"][label]]


@pytest.mark.parametrize("seed", range(10))
def test_causalpy_reference_is_recomputed_from_the_panel_and_agrees_across_estimators(
    seed,
):
    case = TASKS["causalpy-inference"](seed)
    design, arr, start, weeks = panel_inputs(case)
    y = arr[design["treated_unit"]]
    protocol = design["placebo"]
    thr = protocol["ok_threshold"]
    fake = int(protocol["placebo_window_weeks"].split("..")[0])
    assert protocol["train_weeks"] == f"0..{fake - 1}"
    assert protocol["placebo_window_weeks"] == f"{fake}..{start - 1}"
    assert protocol["tolerance_abs"] == 0.1
    ref = case.answer
    window = slice(fake, start)
    flags, sc_flags, effects = {}, {}, {}
    for label in "AB":
        pool = pool_arrays(design, arr, label)
        value = level_effect(y, pool, fake, window)
        assert value == pytest.approx(ref["placebo_effect"][label], abs=1e-6)
        flags[label] = bool(abs(value) <= thr)
        # A synthetic-control placebo reaches the same verdict.
        sc = (y - simplex_counterfactual(pool, y, slice(0, fake)))[window].sum()
        sc_flags[label] = bool(abs(sc) <= thr)
        effects[label] = (y - simplex_counterfactual(pool, y, slice(0, start)))[
            start:
        ].sum()
    assert flags == sc_flags == ref["placebo_ok"]
    # Numbers are not recoverable from flags: all are well away from zero and each other.
    values = list(ref["placebo_effect"].values())
    assert min(abs(v) for v in values) >= 1.0 and abs(values[0] - values[1]) >= 1.0
    valid = ref["valid_pool"]
    other = "B" if valid == "A" else "A"
    truth = ref["cumulative_effect"]
    assert abs(effects[valid] - truth) <= 0.1 * truth
    # Valid-pool estimates by a different method (mean-pool DiD) agree.
    mean = np.mean(pool_arrays(design, arr, valid), axis=0)
    did = (y - mean - (y - mean)[:start].mean())[start:].sum()
    assert abs(did - truth) <= 0.12 * truth
    assert abs(effects[valid] - truth) < abs(effects[other] - truth)
    # The valid pool is the one the disclosed exposure and its own placebo both allow.
    notes = design["pool_notes"]
    assert [k for k in "AB" if flags[k] and "also reached" not in notes[k]] == [valid]


def test_causalpy_cases_cover_both_invalid_comparisons_and_both_pool_labels():
    seen = set()
    for seed in range(30):
        ref = TASKS["causalpy-inference"](seed).answer
        bad_passes = ref["placebo_ok"]["B" if ref["valid_pool"] == "A" else "A"]
        seen.add((ref["valid_pool"], bad_passes))
    assert seen == {("A", True), ("A", False), ("B", True), ("B", False)}


@pytest.mark.parametrize("seed", range(6))
def test_causalpy_grading_rejects_invalid_comparisons_and_naive_contrasts(seed):
    case = TASKS["causalpy-inference"](seed)
    design, arr, start, weeks = panel_inputs(case)
    y = arr[design["treated_unit"]]
    ref = case.answer
    valid = ref["valid_pool"]
    other = "B" if valid == "A" else "A"
    truth = ref["cumulative_effect"]

    def answer(**kw):
        return {**copy.deepcopy(ref), **kw}

    assert case.grade(answer(cumulative_effect=truth * 1.1))
    assert not case.grade(answer(cumulative_effect=truth * 1.3))
    assert not case.grade(answer(valid_pool=other))
    # Different valid estimators of the main effect are all accepted.
    pool = pool_arrays(design, arr, valid)
    synthetic = (y - simplex_counterfactual(pool, y, slice(0, start)))[start:].sum()
    mean = np.mean(pool, axis=0)
    did = (y - mean - (y - mean)[:start].mean())[start:].sum()
    for est in (synthetic, did):
        assert case.grade(answer(cumulative_effect=float(est)))
    # Estimating the cumulative effect from the invalid pool, all donors, or pre/post means.
    invalid_est = (
        y - simplex_counterfactual(pool_arrays(design, arr, other), y, slice(0, start))
    )[start:].sum()
    everyone = np.mean(
        pool_arrays(design, arr, "A") + pool_arrays(design, arr, "B"), axis=0
    )
    all_est = (y - everyone - (y - everyone)[:start].mean())[start:].sum()
    naive = y[start:].sum() - (weeks - start) * y[:start].mean()
    for est in (invalid_est, all_est, naive):
        assert not case.grade(answer(cumulative_effect=float(est)))
    # Placebo flags alone are not enough: both passing, both failing, swapped.
    flipped = {k: not v for k, v in ref["placebo_ok"].items()}
    assert not case.grade(answer(placebo_ok=flipped))
    assert not case.grade(
        answer(
            placebo_ok={"A": True, "B": True}
            if not all(ref["placebo_ok"].values())
            else {"A": False, "B": False}
        )
    )
    assert not case.grade(answer(placebo_ok={"A": True}))
    # Malformed and nonfinite.
    for junk in (math.nan, math.inf, "100", None, True):
        assert not case.grade(answer(cumulative_effect=junk))
    assert not case.grade(answer(valid_pool="C"))
    assert not case.grade(answer(valid_pool=None))
    assert not case.grade(answer(placebo_ok={"A": 1, "B": 0}))
    for key in ("placebo_ok", "placebo_effect"):
        broken = answer()
        del broken[key]
        assert not case.grade(broken)


@pytest.mark.parametrize("seed", range(8))
def test_causalpy_grading_requires_panel_derived_placebo_numbers_not_just_flags(seed):
    case = TASKS["causalpy-inference"](seed)
    design, arr, start, _ = panel_inputs(case)
    y = arr[design["treated_unit"]]
    ref = case.answer
    thr = design["placebo"]["ok_threshold"]
    tol = design["placebo"]["tolerance_abs"]
    fake = int(design["placebo"]["placebo_window_weeks"].split("..")[0])
    window = slice(fake, start)
    exact = ref["placebo_effect"]

    def answer(effects):
        return {**copy.deepcopy(ref), "placebo_effect": effects}

    def per_pool(fn):
        return {k: float(fn(pool_arrays(design, arr, k))) for k in "AB"}

    # The reference itself, one-decimal rounding and tolerance edges are accepted.
    assert case.grade(answer(dict(exact)))
    assert case.grade(answer({k: round(v, 1) for k, v in exact.items()}))
    assert case.grade(answer({k: v + 0.9 * tol for k, v in exact.items()}))
    for k in "AB":
        for step in (2 * tol, -2 * tol):
            assert not case.grade(answer({**exact, k: exact[k] + step}))
    # Wrong numbers with exactly the right flags (and right pool, right effect).
    wrong = {
        "sign flipped": {k: -v for k, v in exact.items()},
        "mean instead of sum": {k: v / (start - fake) for k, v in exact.items()},
        "pools swapped": {"A": exact["B"], "B": exact["A"]},
        "no level offset": per_pool(lambda p: (y - np.mean(p, axis=0))[window].sum()),
        "window shifted a week": per_pool(
            lambda p: level_effect(y, p, fake, slice(fake + 1, start + 1))
        ),
        "offset fit through the window": per_pool(
            lambda p: level_effect(y, p, start, window)
        ),
        "all donors pooled": per_pool(
            lambda p: level_effect(
                y,
                pool_arrays(design, arr, "A") + pool_arrays(design, arr, "B"),
                fake,
                window,
            )
        ),
        "zero for a passing pool": {k: 0.0 for k in "AB"},
        "threshold echoed": {k: thr if ref["placebo_ok"][k] else 2 * thr for k in "AB"},
        "one pool wrong": {**exact, "A": exact["A"] + 3.0},
    }
    for name, effects in wrong.items():
        assert max(abs(effects[k] - exact[k]) for k in "AB") > tol, (
            f"{name} coincides with the reference"
        )
        assert not case.grade(answer(effects)), name
    # Correct numbers cannot be paired with contradicting flags.
    assert not case.grade(
        {
            **copy.deepcopy(ref),
            "placebo_ok": {k: not v for k, v in ref["placebo_ok"].items()},
        }
    )
    # Missing, partial, extra, non-numeric and nonfinite reports.
    for bad in (
        None,
        [],
        3.0,
        "x",
        {},
        {"A": exact["A"]},
        {**exact, "C": 0.0},
        {"A": "1.0", "B": exact["B"]},
        {"A": True, "B": exact["B"]},
        {"A": None, "B": exact["B"]},
        {"A": math.nan, "B": exact["B"]},
        {"A": exact["A"], "B": math.inf},
    ):
        assert not case.grade(answer(bad))
