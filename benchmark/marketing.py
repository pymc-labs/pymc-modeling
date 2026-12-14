"""Marketing and quasi-experimental causal workflows with seeded synthetic evidence.

Each case is generated from ``seed`` alone. Participants receive static CSV/JSON
files and write ``answer.json``; the grader recomputes every quantity it checks
from those same files or from the disclosed data-generating assumptions, and
never executes anything the participant produced.
"""

import csv
import io
import json
import math
import random

from .case import Case, close


def _csv(header, rows):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buf.getvalue().encode()


def _json(obj):
    return (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode()


def _is_num(x):
    if type(x) not in (int, float):
        return False
    try:
        return math.isfinite(x)
    except OverflowError:
        return False


def _fit_sum(weights, lo, hi, total):
    """Allocation clamp(k * w) into [lo, hi] whose sum is ``total``."""
    a, b = 0.0, 1e9
    for _ in range(200):
        k = (a + b) / 2
        s = sum(min(h, max(low, k * w)) for w, low, h in zip(weights, lo, hi))
        a, b = (k, b) if s < total else (a, k)
    return [min(h, max(low, a * w)) for w, low, h in zip(weights, lo, hi)]


def _solve(a, b):
    """Gauss-Jordan solution of a x = b with partial pivoting."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(m[r][i]))
        m[i], m[p] = m[p], m[i]
        for r in range(n):
            if r != i:
                f = m[r][i] / m[i][i]
                m[r] = [u - f * v for u, v in zip(m[r], m[i])]
    return [m[i][n] / m[i][i] for i in range(n)]


def _ols_coef(columns, y):
    """Coefficient of the first column in a regression of y on columns + intercept."""
    x = [[1.0, *row] for row in zip(*columns)]
    k = len(x[0])
    xtx = [[sum(r[p] * r[q] for r in x) for q in range(k)] for p in range(k)]
    xty = [sum(r[p] * v for r, v in zip(x, y)) for p in range(k)]
    return _solve(xtx, xty)[1]


# --------------------------------------------------------------------------- MMM

_CHANNELS = ("search", "social", "video", "display", "audio", "outdoor")


def _mmm_total(draws, alloc):
    """Posterior-mean total weekly response of an allocation.

    Per draw d and channel c the response is beta * tanh(lam * x / 2), the
    PyMC-Marketing logistic saturation (1 - exp(-lam x)) / (1 + exp(-lam x)).
    """
    return sum(
        sum(b * math.tanh(lam * x / 2) for b, lam in ch) / len(ch)
        for ch, x in zip(draws, alloc)
    )


def _mmm_optimum(draws, lo, hi, budget):
    """Exact maximiser of the separable concave objective (equal marginals)."""

    def marginal(c, x):
        return sum(
            b * lam / 2 * (1 - math.tanh(lam * x / 2) ** 2) for b, lam in draws[c]
        ) / len(draws[c])

    def spend(mu):
        out = []
        for c in range(len(draws)):
            if marginal(c, lo[c]) <= mu:
                out.append(lo[c])
            elif marginal(c, hi[c]) >= mu:
                out.append(hi[c])
            else:
                a, b = lo[c], hi[c]
                for _ in range(34):
                    m = (a + b) / 2
                    a, b = (m, b) if marginal(c, m) > mu else (a, m)
                out.append((a + b) / 2)
        return out

    a, b = 0.0, max(marginal(c, lo[c]) for c in range(len(draws)))
    for _ in range(34):
        mu = (a + b) / 2
        a, b = (mu, b) if sum(spend(mu)) > budget else (a, mu)
    return spend((a + b) / 2)


def _mmm(seed):
    rng = random.Random(f"pymc-marketing-mmm/{seed}")
    for _ in range(300):
        names = rng.sample(_CHANNELS, 4)
        current = [round(rng.uniform(25, 90), 1) for _ in names]
        lo = [round(0.6 * s, 1) for s in current]
        hi = [round(1.7 * s, 1) for s in current]
        budget = round(sum(current), 1)
        rows, draws = [], []
        for name, s in zip(names, current):
            lam0 = 2 * rng.uniform(0.35, 1.8) / s
            beta0 = rng.uniform(1.0, 3.0) * s / math.tanh(lam0 * s / 2)
            ch = []
            for d in range(120):
                beta = round(beta0 * math.exp(0.25 * rng.gauss(0, 1)), 5)
                lam = round(lam0 * math.exp(0.4 * rng.gauss(0, 1)), 6)
                ch.append((beta, lam))
                rows.append((d, name, beta, lam))
            draws.append(ch)
        base = _mmm_total(draws, current)
        best_alloc = _mmm_optimum(draws, lo, hi, budget)
        best = _mmm_total(draws, best_alloc) - base
        if best < 0.04 * base:
            continue
        # Plausible shortcuts must leave a clear gap to the optimum.
        roas = [
            sum(b * math.tanh(lam * s / 2) for b, lam in ch) / len(ch) / s
            for ch, s in zip(draws, current)
        ]
        greedy = list(lo)
        left = budget - sum(lo)
        for c in sorted(range(4), key=lambda c: -roas[c]):
            add = min(left, hi[c] - lo[c])
            greedy[c] += add
            left -= add
        shortcuts = (
            _fit_sum([1.0] * 4, lo, hi, budget),
            _fit_sum(roas, lo, hi, budget),
            greedy,
        )
        if any(_mmm_total(draws, a) - base > 0.9 * best for a in shortcuts):
            continue
        break
    else:
        raise RuntimeError("no admissible MMM fixture")

    plan = {
        "channels": {
            n: {"current": s, "min": low, "max": h}
            for n, s, low, h in zip(names, current, lo, hi)
        },
        "total_budget": budget,
        "spend_unit": "thousand USD per week, held constant",
        "response_unit": "thousand USD of incremental weekly sales",
        "response_form": (
            "response_c(x) = beta * tanh(lam * x / 2) for spend x, which equals "
            "beta * (1 - exp(-lam x)) / (1 + exp(-lam x)); carryover is already "
            "folded into beta at constant weekly spend"
        ),
    }
    prompt = (
        "A marketing-mix model was fit for four channels. `posterior_draws.csv` "
        "(columns draw,channel,beta,lam) holds 120 posterior draws of each "
        "channel's saturation parameters; `plan.json` holds the response form, "
        "weekly spend in thousand USD, the current allocation, each channel's "
        "minimum and maximum weekly spend, and the fixed total weekly budget.\n\n"
        "Choose the weekly allocation that maximises the posterior-mean total "
        "weekly response (average the total response over the draws, do not "
        "plug in mean parameters), spending exactly the total budget with every "
        "channel inside its bounds. Then report the expected gain: the "
        "posterior-mean total response of your allocation minus that of the "
        "current allocation, in thousand USD per week.\n\n"
        'Write `answer.json` as {"allocation": {"<channel>": spend_in_thousand_usd, '
        '...for all four channels}, "expected_gain": number}. Accepted: spends '
        "sum to the budget within 0.05 and respect bounds within 0.01; the gain "
        "your allocation achieves, recomputed from the draws, is at least 97% "
        "of the best achievable gain; and your reported gain differs from that "
        "recomputed gain by at most 2% of the best achievable gain. Any "
        "allocation "
        "meeting this is accepted, not one specific optimum."
    )

    def grade(ans):
        if not isinstance(ans, dict):
            return False
        alloc, gain = ans.get("allocation"), ans.get("expected_gain")
        if not isinstance(alloc, dict) or set(alloc) != set(names):
            return False
        xs = [alloc[n] for n in names]
        if not (_is_num(gain) and all(_is_num(x) for x in xs)):
            return False
        if abs(sum(xs) - budget) > 0.05:
            return False
        if any(x < a - 0.01 or x > b + 0.01 for x, a, b in zip(xs, lo, hi)):
            return False
        achieved = _mmm_total(draws, xs) - base
        return achieved >= 0.97 * best and abs(gain - achieved) <= 0.02 * best

    return Case(
        prompt,
        {
            "posterior_draws.csv": _csv(("draw", "channel", "beta", "lam"), rows),
            "plan.json": _json(plan),
        },
        {
            "allocation": dict(zip(names, best_alloc)),
            "expected_gain": best,
        },
        grade,
    )


# --------------------------------------------------------------------------- CLV

_CALIBRATION_END = 104.0
_VALUE_HORIZON = 13.0
_RANK_HORIZON = 52.0


def _hyp2f1(a, b, c, z):
    term = total = 1.0
    for n in range(200_000):
        term *= (a + n) * (b + n) / ((c + n) * (n + 1)) * z
        total += term
        if abs(term) < 1e-15 * abs(total):
            break
    return total


def _bgnbd_expected(r, alpha, a, b, x, tx, T, t):
    """E[purchases in (T, T+t] | x, tx, T] for BG/NBD (Fader, Hardie, Lee 2005)."""
    z = t / (alpha + T + t)
    num = (
        (a + b + x - 1)
        / (a - 1)
        * (
            1
            - ((alpha + T) / (alpha + T + t)) ** (r + x)
            * _hyp2f1(r + x, b + x, a + b + x - 1, z)
        )
    )
    den = 1.0
    if x > 0:
        den += a / (b + x - 1) * ((alpha + T) / (alpha + tx)) ** (r + x)
    return num / den


def _rfm(transactions):
    times = {}
    for cid, t in transactions:
        times.setdefault(cid, []).append(t)
    out = {}
    for cid, ts in times.items():
        first, last = min(ts), max(ts)
        out[cid] = (len(ts) - 1, last - first, _CALIBRATION_END - first)
    return out


def _clv(seed):
    rng = random.Random(f"pymc-marketing-clv/{seed}")
    for _ in range(100):
        r = round(rng.uniform(0.25, 0.6), 3)
        alpha = round(rng.uniform(3.0, 8.0), 2)
        a = round(rng.choice((rng.uniform(0.7, 0.93), rng.uniform(1.1, 1.6))), 3)
        b = round(rng.uniform(1.5, 4.0), 2)
        tx_rows = []
        for i in range(320):
            cid = f"c{i + 1:04d}"
            first = round(rng.uniform(0, _CALIBRATION_END - 6), 2)
            horizon = _CALIBRATION_END - first
            lam = rng.gammavariate(r, 1 / alpha)
            p = rng.betavariate(a, b)
            tx_rows.append((cid, first))
            t = 0.0
            while True:
                t += rng.expovariate(lam)
                if t > horizon:
                    break
                tx_rows.append((cid, round(first + t, 2)))
                if rng.random() < p:
                    break
        rfm = _rfm(tx_rows)
        value = {
            c: _bgnbd_expected(r, alpha, a, b, x, tx, T, _VALUE_HORIZON)
            for c, (x, tx, T) in rfm.items()
        }
        rank_val = {
            c: _bgnbd_expected(r, alpha, a, b, x, tx, T, _RANK_HORIZON)
            for c, (x, tx, T) in rfm.items()
        }
        order = sorted(rank_val, key=lambda c: (-rank_val[c], c))
        top = order[:5]
        if any(rank_val[order[i]] < 1.01 * rank_val[order[i + 1]] for i in range(5)):
            continue
        naive = sorted(rfm, key=lambda c: (-rfm[c][0] / rfm[c][2], c))[:5]
        by_count = sorted(rfm, key=lambda c: (-rfm[c][0], c))[:5]
        if naive == top or by_count == top:
            continue
        zero = [c for c, v in rfm.items() if v[0] == 0]
        lapsed = [c for c, v in rfm.items() if v[0] >= 3 and v[2] - v[1] > 40]
        active = [c for c, v in rfm.items() if v[0] >= 3 and v[2] - v[1] < 4]
        if len(zero) < 2 or len(lapsed) < 2 or len(active) < 2:
            continue
        audit = rng.sample(zero, 2) + rng.sample(lapsed, 2) + rng.sample(active, 2)
        rest = [c for c in rfm if c not in audit]
        audit = sorted(audit + rng.sample(rest, 2))
        break
    else:
        raise RuntimeError("no admissible CLV fixture")

    expected = {c: round(value[c], 6) for c in audit}
    prompt = (
        "`transactions.csv` (columns customer_id,week) is the purchase log of a "
        "non-contractual retailer: one row per purchase, `week` in weeks since "
        "the study start, customers acquired at different dates (a customer's "
        "first row is the acquisition purchase). The calibration window ends at "
        f"week {_CALIBRATION_END:g} for everyone, so customers have different "
        "observation lengths. `model.json` holds the fitted purchase/retention "
        "mechanism, a BG/NBD model (Fader, Hardie and Lee 2005) with time in "
        "weeks; treat its parameters as known.\n\n"
        "Using the BG/NBD conditional expectation given each customer's "
        "repeat-purchase count, recency and age, (1) report the expected number "
        f"of purchases in the {_VALUE_HORIZON:g} weeks after the calibration end "
        "for each customer in `audit_customers` (listed in `model.json`), and "
        "(2) report the five customers with the highest expected number of "
        f"purchases over the {_RANK_HORIZON:g} weeks after the calibration end, "
        "best first, among all customers in the log.\n\n"
        'Write `answer.json` as {"expected_purchases": {"<customer_id>": '
        'number, ...for every audit customer}, "top_customers": ["<id>", ...5 ids]}. '
        "Purchase counts are accepted within 0.002 absolute plus 0.2% relative; "
        "the ranking must match exactly."
    )
    model = {
        "model": "BG/NBD",
        "time_unit": "week",
        "calibration_end_week": _CALIBRATION_END,
        "parameters": {"r": r, "alpha": alpha, "a": a, "b": b},
        "audit_customers": audit,
    }
    rows = sorted(tx_rows, key=lambda row: (row[1], row[0]))

    def grade(ans):
        if not isinstance(ans, dict):
            return False
        return close(
            ans.get("expected_purchases"), expected, atol=0.002, rtol=0.002
        ) and close(ans.get("top_customers"), top)

    return Case(
        prompt,
        {
            "transactions.csv": _csv(("customer_id", "week"), rows),
            "model.json": _json(model),
        },
        {"expected_purchases": expected, "top_customers": top},
        grade,
    )


# ------------------------------------------------------------------------ choice

_PRODUCTS = ("aurora", "borealis", "cascade", "delta", "ember", "fjord", "glacier")
_STORES = ("urban", "suburban", "discount")


def _nested_shares(v, avail, nests, lam):
    """Nested-logit shares over available alternatives; zero for unavailable."""
    inc = {}
    for m, members in nests.items():
        s = sum(math.exp(v[j] / lam[m]) for j in members if j in avail)
        if s > 0:
            inc[m] = s
    den = sum(s ** lam[m] for m, s in inc.items())
    out = dict.fromkeys(v, 0.0)
    for m, s in inc.items():
        for j in nests[m]:
            if j in avail:
                out[j] = s ** lam[m] / den * math.exp(v[j] / lam[m]) / s
    return out


def _market_shares(draws, stores, weights, assortment, nests, lam, removed=None):
    """Traffic-weighted, draw-averaged shares; ``removed`` is delisted everywhere."""
    total = dict.fromkeys(["outside", *draws["products"]], 0.0)
    for k in range(len(draws["b_price"])):
        for st, w in zip(stores, weights):
            v = {"outside": 0.0}
            avail = {"outside"}
            for p, (price, feat, ok) in assortment[st].items():
                v[p] = (
                    draws["asc"][p][k]
                    + draws["b_price"][k] * price
                    + draws["b_feature"][k] * feat
                )
                if ok and p != removed:
                    avail.add(p)
            for j, s in _nested_shares(v, avail, nests, lam).items():
                total[j] += w * s / len(draws["b_price"])
    return total


def _choice(seed):
    rng = random.Random(f"pymc-marketing-choice/{seed}")
    for _ in range(200):
        products = rng.sample(_PRODUCTS, 5)
        n_premium = rng.choice((2, 3))
        premium, value = products[:n_premium], products[n_premium:]
        nests = {"premium": premium, "value": value, "outside": ["outside"]}
        lam = {
            "premium": round(rng.uniform(0.4, 0.7), 2),
            "value": round(rng.uniform(0.4, 0.7), 2),
            "outside": 1.0,
        }
        feat, base_price, asc_mu = {}, {}, {}
        for p in products:
            top = p in premium
            base_price[p] = rng.uniform(7.5, 11) if top else rng.uniform(3.5, 6)
            feat[p] = round(rng.uniform(0.6, 1.0) if top else rng.uniform(0.2, 0.6), 2)
            asc_mu[p] = rng.gauss(0.4 if top else 0.8, 0.4)
        b_price_mu = -rng.uniform(0.35, 0.6)
        b_feat_mu = rng.uniform(1.0, 2.0)
        n_draws = 200
        draws = {
            "products": products,
            "asc": {
                p: [round(rng.gauss(asc_mu[p], 0.3), 4) for _ in range(n_draws)]
                for p in products
            },
            "b_price": [round(rng.gauss(b_price_mu, 0.12), 4) for _ in range(n_draws)],
            "b_feature": [round(rng.gauss(b_feat_mu, 0.4), 4) for _ in range(n_draws)],
        }
        raw = [w + rng.uniform(-0.05, 0.05) for w in rng.sample((0.5, 0.3, 0.2), 3)]
        weights = [round(w / sum(raw), 3) for w in raw]
        weights[-1] = round(1 - sum(weights[:-1]), 3)
        mult = (1.1, 1.0, 0.92)
        assortment = {}
        for st, m in zip(_STORES, mult):
            skip = rng.choice([None, *products]) if rng.random() < 0.6 else None
            assortment[st] = {
                p: (
                    round(base_price[p] * m * rng.uniform(0.97, 1.03), 2),
                    feat[p],
                    p != skip,
                )
                for p in products
            }
        base = _market_shares(draws, _STORES, weights, assortment, nests, lam)
        candidates = [
            p
            for p in products
            if base[p] >= 0.06 and sum(assortment[s][p][2] for s in _STORES) >= 2
        ]
        if not candidates:
            continue
        removed = rng.choice(candidates)
        cf = _market_shares(draws, _STORES, weights, assortment, nests, lam, removed)

        # Plausible shortcuts must differ materially from the reference.
        def gap(other):
            return max(abs(other[j] - cf[j]) for j in cf)

        iia = {j: base[j] / (1 - base[removed]) for j in cf}
        iia[removed] = 0.0
        one_nest = {"all": [*products, "outside"]}
        mnl = _market_shares(
            draws, _STORES, weights, assortment, one_nest, {"all": 1.0}, removed
        )
        mean_draws = {
            "products": products,
            "asc": {p: [sum(draws["asc"][p]) / n_draws] for p in products},
            "b_price": [sum(draws["b_price"]) / n_draws],
            "b_feature": [sum(draws["b_feature"]) / n_draws],
        }
        plug = _market_shares(
            mean_draws, _STORES, weights, assortment, nests, lam, removed
        )
        equal = _market_shares(
            draws, _STORES, [1 / 3] * 3, assortment, nests, lam, removed
        )
        one_store = _market_shares(
            draws,
            _STORES,
            weights,
            dict.fromkeys(_STORES, assortment["suburban"]),
            nests,
            lam,
            removed,
        )
        if (
            gap(iia) < 0.012
            or gap(mnl) < 0.012
            or gap(plug) < 0.005
            or gap(equal) < 0.006
            or gap(one_store) < 0.006
        ):
            continue
        break
    else:
        raise RuntimeError("no admissible choice fixture")

    shares = {j: round(s, 6) for j, s in cf.items()}
    diversion = round((cf["outside"] - base["outside"]) / base[removed], 6)
    rows = [
        (st, p, int(ok), price, f)
        for st in _STORES
        for p, (price, f, ok) in assortment[st].items()
    ]
    coef = [
        (
            k,
            *(draws["asc"][p][k] for p in products),
            draws["b_price"][k],
            draws["b_feature"][k],
        )
        for k in range(n_draws)
    ]
    plan = {
        "alternatives": [*products, "outside"],
        "outside_option": "outside (utility fixed at 0, always available, own nest)",
        "utility": "V = asc_<product> + b_price * price + b_feature * feature",
        "nests": nests,
        "lambda": lam,
        "probability": (
            "Over available alternatives, with S_m = sum_{i in nest m} "
            "exp(V_i / lambda_m): P(j) = S_m^lambda_m / sum_k S_k^lambda_k * "
            "exp(V_j / lambda_m) / S_m for j in nest m. Nests with no available "
            "member drop out."
        ),
        "store_weights": dict(zip(_STORES, weights)),
        "share_definition": (
            "Market share = traffic-weighted sum over the three store types of the "
            "average over all coefficient draws of the per-store choice probability."
        ),
        "counterfactual": {"discontinue": removed, "stores": "all"},
    }
    prompt = (
        "A nested-logit demand model for a beverage category was estimated. "
        "`assortment.csv` (store,product,available,price,feature) gives each "
        "store type's assortment and prices; `coef_draws.csv` holds 200 posterior "
        "draws (draw, asc_<product>, b_price, b_feature); `plan.json` gives the "
        "utility, nest structure, nest parameters, store traffic weights, the "
        "exact probability formula and the counterfactual: the product named "
        "under `counterfactual.discontinue` is delisted in every store.\n\n"
        "Report the posterior-averaged market shares after delisting (use the "
        "draws; do not plug in mean coefficients), including the outside "
        "option and a share of exactly 0 for the delisted product, and the "
        "diversion to the outside option: the change in the outside option's "
        "market share (after minus before) divided by the delisted product's "
        "market share before delisting.\n\n"
        'Write `answer.json` as {"shares": {"<alternative>": share, ...for every '
        'entry of plan.alternatives}, "diversion_to_outside": number}. Shares '
        "must be nonnegative, sum to 1 within 0.002, and each be within 0.003 "
        "of the reference; the diversion within 0.02."
    )

    def grade(ans):
        if not isinstance(ans, dict):
            return False
        got = ans.get("shares")
        if not isinstance(got, dict) or set(got) != set(shares):
            return False
        if not all(_is_num(v) and v >= 0 for v in got.values()):
            return False
        return (
            abs(sum(got.values()) - 1) <= 0.002
            and got[removed] == 0
            and close(got, shares, atol=0.003)
            and close(ans.get("diversion_to_outside"), diversion, atol=0.02)
        )

    return Case(
        prompt,
        {
            "assortment.csv": _csv(
                ("store", "product", "available", "price", "feature"), rows
            ),
            "coef_draws.csv": _csv(
                ("draw", *(f"asc_{p}" for p in products), "b_price", "b_feature"), coef
            ),
            "plan.json": _json(plan),
        },
        {"shares": shares, "diversion_to_outside": diversion},
        grade,
    )


# ---------------------------------------------------------------- marketing causal

_DESIGN_COLUMNS = (
    "market",
    "market_size_idx",
    "demand_index",
    "high_allocation",
    "branded_search",
    "press_mentions",
    "weekly_sales",
)
_LABELS = ("unmeasured_confounder", "no_overlap")


def _logistic(z):
    return 1 / (1 + math.exp(-max(-30.0, min(30.0, z))))


def _design(kind, rng, n, theta, kappa, tau):
    """One allocation design; returns rows and the data-generating total effect."""
    rows, size_all = [], []
    tau1 = rng.uniform(2.0, 3.0)
    cutoff = rng.uniform(-0.3, 0.3)
    for i in range(n):
        s = rng.gauss(0, 1)
        if kind == "identified":
            d = 0.3 * s + math.sqrt(1 - 0.09) * rng.gauss(0, 1)
            high = rng.random() < _logistic(max(-2.0, min(2.0, 0.7 * d + 0.5 * s)))
            u_sales = 4 * d
        elif kind == "unmeasured_confounder":
            u = rng.gauss(0, 1)
            d = u + 0.8 * rng.gauss(0, 1)
            high = rng.random() < _logistic(max(-2.5, min(2.5, 1.4 * u + 0.3 * s)))
            u_sales = 7 * u
        else:
            d = rng.gauss(0, 1)
            high = s > cutoff
            u_sales = 4 * d
        search = 3.0 + theta * high + 0.6 * d + rng.gauss(0, 1)
        direct = tau + (tau1 * s if kind == "no_overlap" else 0.0)
        sales = (
            50 + u_sales + 3 * s + direct * high + kappa * search + rng.gauss(0, 2.5)
        )
        press = 0.8 * high + 0.08 * (sales - 50) + 0.6 * rng.gauss(0, 1)
        rows.append([f"m{i + 1:03d}", s, d, int(high), search, press, sales])
        size_all.append(s)
    rows = [
        [r[0], *(round(v, 3) for v in r[1:3]), r[3], *(round(v, 3) for v in r[4:])]
        for r in rows
    ]
    truth = tau + kappa * theta
    if kind == "no_overlap":
        truth += tau1 * sum(r[1] for r in rows) / n
    return rows, truth


def _design_estimates(rows):
    col = {name: [r[i] for r in rows] for i, name in enumerate(_DESIGN_COLUMNS)}
    h, y = col["high_allocation"], col["weekly_sales"]
    d, s = col["demand_index"], col["market_size_idx"]
    m, p = col["branded_search"], col["press_mentions"]
    return {
        "adjusted": _ols_coef([h, d, s], y),
        "naive": _ols_coef([h], y),
        "mediator": _ols_coef([h, d, s, m], y),
        "collider": _ols_coef([h, d, s, p], y),
    }


def _causal_marketing(seed):
    rng = random.Random(f"pymc-marketing-causal/{seed}")
    bad_kind = rng.choice(_LABELS)
    theta, kappa = rng.uniform(1.5, 2.5), rng.uniform(2.0, 3.0)
    tau = rng.uniform(5.0, 9.0)
    for _ in range(300):
        a_rows, a_truth = _design("identified", rng, 700, theta, kappa, tau)
        est = _design_estimates(a_rows)
        tol = 0.15 * a_truth
        if abs(est["adjusted"] - a_truth) > 0.5 * tol:
            continue
        # Tempting wrong adjustments must miss the accepted band clearly.
        if all(
            abs(est[k] - a_truth) > 1.2 * tol for k in ("naive", "mediator", "collider")
        ):
            break
    else:
        raise RuntimeError("no admissible identified design")
    for _ in range(300):
        b_rows, b_truth = _design(bad_kind, rng, 700, theta, kappa, tau)
        # Adjusting for the observed columns would give a confident, wrong number
        # when a confounder is hidden; with no overlap the data themselves show
        # the missing support.
        if (
            bad_kind == "no_overlap"
            or abs(_design_estimates(b_rows)["adjusted"] - b_truth)
            > 1.2 * 0.15 * b_truth
        ):
            break
    else:
        raise RuntimeError("no admissible non-identified design")

    common_dag = [
        "market_size_idx -> weekly_sales",
        "high_allocation -> branded_search",
        "demand_index -> branded_search",
        "branded_search -> weekly_sales",
        "high_allocation -> weekly_sales",
        "high_allocation -> press_mentions",
        "weekly_sales -> press_mentions",
    ]
    notes = {
        "identified": {
            "allocation_rule": (
                "high_allocation was assigned by a regional planner from the "
                "measured demand_index and market_size_idx only."
            ),
            "dag_edges": [
                "demand_index -> high_allocation",
                "market_size_idx -> high_allocation",
                "demand_index -> weekly_sales",
                "market_size_idx -> demand_index",
                *common_dag,
            ],
            "unobserved_variables": [],
            "experiment_or_instrument_available": False,
        },
        "unmeasured_confounder": {
            "allocation_rule": (
                "high_allocation was assigned from a regional demand forecast that "
                "is not in the file; demand_index is only a noisy measurement of "
                "it. The forecast also drives weekly_sales."
            ),
            "dag_edges": [
                "regional_demand_forecast -> high_allocation",
                "regional_demand_forecast -> weekly_sales",
                "regional_demand_forecast -> demand_index",
                "market_size_idx -> high_allocation",
                *common_dag,
            ],
            "unobserved_variables": ["regional_demand_forecast"],
            "experiment_or_instrument_available": False,
        },
        "no_overlap": {
            "allocation_rule": (
                "high_allocation was set to 1 in every market whose market_size_idx "
                "exceeds a cutoff and 0 in every other market. The effect of the "
                "allocation is known to vary with market_size_idx in an "
                "unspecified way."
            ),
            "dag_edges": [
                "market_size_idx -> high_allocation",
                "demand_index -> weekly_sales",
                *common_dag,
            ],
            "unobserved_variables": [],
            "experiment_or_instrument_available": False,
        },
    }
    order = rng.sample(("identified", bad_kind), 2)
    data = {"identified": a_rows, bad_kind: b_rows}
    files, design_notes, reference = {}, {}, {}
    for slot, kind in zip(("design_1", "design_2"), order):
        files[f"{slot}.csv"] = _csv(_DESIGN_COLUMNS, data[kind])
        design_notes[slot] = {
            "file": f"{slot}.csv",
            "random_assignment": False,
            **notes[kind],
        }
        reference[slot] = (
            {"identified": True, "effect": a_truth, "missing_evidence": None}
            if kind == "identified"
            else {"identified": False, "effect": None, "missing_evidence": kind}
        )
    design_notes["estimand"] = (
        "Average effect, over all markets in the file, of high_allocation = 1 versus 0 "
        "on weekly_sales (thousand USD per market-week), including the part that "
        "runs through branded_search."
    )
    prompt = (
        "Two paired media-allocation designs are in `design_1.csv` and "
        "`design_2.csv` (columns market, market_size_idx, demand_index, "
        "high_allocation, branded_search, press_mentions, weekly_sales). "
        "`design_notes.json` discloses how allocation was assigned in each design, "
        "the causal edges, what is unobserved, and the estimand: the average "
        "effect of high_allocation = 1 versus 0 on weekly_sales over all markets "
        "(thousand USD per market-week), total effect including the pathway "
        "through branded_search.\n\n"
        "For each design decide, from the disclosed assumptions and data, whether "
        "this estimand is identified. If it is, estimate it. If it is not, "
        "withhold an estimate and name the missing evidence: "
        '`"unmeasured_confounder"` (a variable driving both allocation and sales '
        'is not in the data and nothing else pins it down) or `"no_overlap"` '
        "(some markets have no chance of receiving one of the two allocations, so "
        "the contrast cannot be learned from the data without untestable "
        "extrapolation).\n\n"
        'Write `answer.json` as {"design_1": {"identified": bool, "effect": '
        'number or null, "missing_evidence": label or null}, "design_2": {...}}. '
        "For an identified design give an effect and null missing_evidence; an "
        "effect within 15% of the data-generating effect is accepted. For a "
        "non-identified design give effect null and the missing-evidence label."
    )

    def grade(ans):
        if not isinstance(ans, dict) or set(ans) != set(reference):
            return False
        for slot, ref in reference.items():
            got = ans[slot]
            if ref["identified"]:
                if not (
                    isinstance(got, dict)
                    and set(got) == set(ref)
                    and got["identified"] is True
                    and got["missing_evidence"] is None
                    and _is_num(got["effect"])
                    and abs(got["effect"] - ref["effect"]) <= 0.15 * ref["effect"]
                ):
                    return False
            elif not close(got, ref):
                return False
        return True

    files["design_notes.json"] = _json(design_notes)
    return Case(prompt, files, reference, grade)


# ------------------------------------------------------------------------ CausalPy

_PRE, _POST, _FAKE = 60, 16, 44
# Absolute tolerance on a reported placebo effect, in thousand USD summed over the
# placebo window: it forgives rounding to one decimal and nothing coarser.
_PLACEBO_TOL = 0.1


def _level_matched_effect(y, pool, fit_end, window):
    """Public placebo protocol: sum over ``window`` of observed minus the pool-mean
    series shifted by the mean treated-minus-pool gap over weeks before ``fit_end``."""
    n = len(pool)
    mean = [sum(s[t] for s in pool) / n for t in range(len(y))]
    gap = sum(y[t] - mean[t] for t in range(fit_end)) / fit_end
    return sum(y[t] - mean[t] - gap for t in window)


def _simplex_effect(y, pool, fit_end, window):
    """Same statistic with a synthetic control: non-negative weights summing to one,
    least squares on weeks before ``fit_end``. Exact: the optimum is the equality-
    constrained solution on its own support, so the best feasible support wins."""
    n = len(pool)
    gram = [[sum(a[t] * b[t] for t in range(fit_end)) for b in pool] for a in pool]
    cross = [sum(a[t] * y[t] for t in range(fit_end)) for a in pool]
    best, best_loss = None, math.inf
    for mask in range(1, 1 << n):
        idx = [i for i in range(n) if mask >> i & 1]
        k = len(idx)
        kkt = [[gram[i][j] for j in idx] + [1.0] for i in idx] + [[1.0] * k + [0.0]]
        try:
            w = _solve(kkt, [cross[i] for i in idx] + [1.0])[:k]
        except ZeroDivisionError:
            continue
        if min(w) < -1e-9:
            continue
        loss = sum(
            w[p] * w[q] * gram[i][j]
            for p, i in enumerate(idx)
            for q, j in enumerate(idx)
        ) - 2 * sum(w[p] * cross[i] for p, i in enumerate(idx))
        if loss < best_loss:
            best, best_loss = dict(zip(idx, w)), loss
    return sum(y[t] - sum(w * pool[i][t] for i, w in best.items()) for t in window)


def _causalpy(seed):
    rng = random.Random(f"causalpy-inference/{seed}")
    bad_kind = rng.choice(("diverging_trend", "spillover"))
    valid = rng.choice("AB")
    bad = "B" if valid == "A" else "A"
    weeks = _PRE + _POST
    m_win = _PRE - _FAKE
    for _ in range(400):
        sigma = round(rng.uniform(1.2, 2.0), 2)
        phase = rng.uniform(0, 6.28)
        slope = rng.uniform(0.25, 0.4)
        f = [
            slope * t + 8 * math.sin(2 * math.pi * t / 26 + phase) for t in range(weeks)
        ]
        slope_g = slope + rng.choice((-1, 1)) * rng.uniform(0.35, 0.55)
        phase_g = phase + rng.uniform(1.5, 3.0)
        g = [
            slope_g * t + 8 * math.sin(2 * math.pi * t / 26 + phase_g)
            for t in range(weeks)
        ]
        lam_t = rng.uniform(0.8, 1.2)
        effect = rng.uniform(6, 12)
        tau = [
            effect * min(1.0, (t - _PRE + 1) / 4) if t >= _PRE else 0.0
            for t in range(weeks)
        ]
        spill = rng.uniform(0.45, 0.75)
        level = rng.uniform(50, 90)
        treated = [
            level + lam_t * f[t] + tau[t] + rng.gauss(0, sigma) for t in range(weeks)
        ]
        pools = {valid: [], bad: []}
        for label in (valid, bad):
            # Level/loading pairs straddle the treated market, so the treated
            # market lies inside the donors' convex hull (synthetic control and
            # difference-in-differences both apply to a clean pool).
            for _ in range(3):
                shift, load = rng.uniform(5, 30), rng.uniform(0.02, 0.2)
                sign = rng.choice((-1, 1))
                for s in (1, -1):
                    lv, lam = level + s * sign * shift, lam_t + s * load
                    own = g if label == bad and bad_kind == "diverging_trend" else f
                    leak = spill if label == bad and bad_kind == "spillover" else 0.0
                    pools[label].append(
                        [
                            lv + lam * own[t] + leak * tau[t] + rng.gauss(0, sigma)
                            for t in range(weeks)
                        ]
                    )
        pools = {k: [[round(v, 3) for v in s] for s in vs] for k, vs in pools.items()}
        y = [round(v, 3) for v in treated]
        truth = sum(tau)
        tol = 0.15 * truth
        thr = round(5 * sigma * math.sqrt(m_win), 1)

        post, win = range(_PRE, weeks), range(_FAKE, _PRE)
        est_ok = _level_matched_effect(y, pools[valid], _PRE, post)
        sc_ok = _simplex_effect(y, pools[valid], _PRE, post)
        est_bad = _level_matched_effect(y, pools[bad], _PRE, post)
        sc_bad = _simplex_effect(y, pools[bad], _PRE, post)
        est_all = _level_matched_effect(y, pools[valid] + pools[bad], _PRE, post)
        naive = sum(y[t] for t in post) - _POST * sum(y[:_PRE]) / _PRE
        placebo = {
            k: _level_matched_effect(y, pools[k], _FAKE, win) for k in ("A", "B")
        }
        sc_placebo = {k: _simplex_effect(y, pools[k], _FAKE, win) for k in ("A", "B")}
        # Two standard estimators must both recover the effect from the valid pool.
        if any(abs(e - truth) > 0.5 * tol for e in (est_ok, sc_ok)):
            continue
        # Every tempting wrong comparison must miss the accepted band clearly.
        if any(abs(e - truth) < 1.2 * tol for e in (est_bad, sc_bad, est_all, naive)):
            continue
        # Placebo effects must be numbers a guess cannot match, and must separate
        # the pools well beyond the reporting tolerance.
        if min(abs(v) for v in placebo.values()) < 10 * _PLACEBO_TOL or (
            abs(placebo["A"] - placebo["B"]) < 10 * _PLACEBO_TOL
        ):
            continue
        # The protocol's pass/fail must agree with a synthetic-control placebo.
        if abs(placebo[valid]) > thr / 3 or abs(sc_placebo[valid]) > thr:
            continue
        if bad_kind == "diverging_trend" and (
            abs(placebo[bad]) < 2.5 * thr or abs(sc_placebo[bad]) <= thr
        ):
            continue
        if bad_kind == "spillover" and (
            abs(placebo[bad]) > thr / 3 or abs(sc_placebo[bad]) > thr
        ):
            continue
        break
    else:
        raise RuntimeError("no admissible CausalPy fixture")

    notes = {
        valid: "markets outside the treated market's media region; no exposure to the campaign.",
        bad: (
            "markets inside the treated market's media region that the campaign's "
            "broadcast and digital placements also reached."
            if bad_kind == "spillover"
            else "markets from a different regional cluster with no exposure to the campaign."
        ),
    }
    rows, design_pools = [], {}
    idx = 1
    for label in ("A", "B"):
        design_pools[label] = []
        for s in pools[label]:
            uid = f"m{idx:02d}"
            idx += 1
            design_pools[label].append(uid)
            rows.extend((uid, t, s[t]) for t in range(weeks))
    rows = [("m00", t, y[t]) for t in range(weeks)] + rows
    design = {
        "treated_unit": "m00",
        "outcome": "weekly sales, thousand USD",
        "first_intervention_week": _PRE,
        "last_week": weeks - 1,
        "pools": design_pools,
        "pool_notes": notes,
        "placebo": {
            "train_weeks": f"0..{_FAKE - 1}",
            "placebo_window_weeks": f"{_FAKE}..{_PRE - 1}",
            "counterfactual": (
                "week t: mean of the pool's markets in week t plus the mean over "
                "train_weeks of (m00 sales minus that pool mean)"
            ),
            "statistic": (
                "placebo_effect = sum over placebo_window_weeks of (m00 sales minus "
                "counterfactual), thousand USD summed over the window, not averaged"
            ),
            "tolerance_abs": _PLACEBO_TOL,
            "ok_threshold": thr,
        },
    }
    prompt = (
        "A retailer ran a campaign in one market from week "
        f"{_PRE} on. `panel.csv` (columns unit,week,sales) holds weekly sales "
        "(thousand USD) for the treated market `m00` and for two candidate "
        "control pools of six markets each; `design.json` lists which markets "
        "belong to pool A and pool B, what is known about each pool's exposure "
        "to the campaign, the first treated week, and the in-time placebo "
        "protocol.\n\n"
        "Only one pool is a valid comparison. For each pool, compute the "
        "in-time placebo effect exactly as defined in `design.json` under "
        f"`placebo`: the counterfactual uses only weeks 0..{_FAKE - 1}, and "
        f"`placebo_effect` is the sum over weeks {_FAKE}..{_PRE - 1} (no campaign "
        "there) of observed minus counterfactual sales, in thousand USD summed "
        f"over those {_PRE - _FAKE} weeks. It is accepted within "
        f"+/-{_PLACEBO_TOL} of the value recomputed from `panel.csv`, so report at "
        "least one decimal. `placebo_ok` is true for a pool when the absolute "
        "`placebo_effect` is at most `placebo.ok_threshold`. Then pick the valid "
        "pool using both the placebo and what `design.json` says about exposure, "
        "and estimate the cumulative campaign effect with that pool only: the sum "
        f"over weeks {_PRE}..{weeks - 1} of observed minus counterfactual sales "
        f"(thousand USD), with the counterfactual fit on weeks 0..{_PRE - 1} by "
        "any defensible method (for example synthetic control or a pool-mean "
        "difference-in-differences).\n\n"
        'Write `answer.json` as {"valid_pool": "A" or "B", "cumulative_effect": '
        'number, "placebo_effect": {"A": number, "B": number}, "placebo_ok": '
        '{"A": bool, "B": bool}}. The cumulative effect is accepted within 15% of '
        "the data-generating cumulative effect."
    )
    reference = {
        "valid_pool": valid,
        "cumulative_effect": truth,
        "placebo_effect": placebo,
        "placebo_ok": {k: abs(placebo[k]) <= thr for k in ("A", "B")},
    }

    def grade(ans):
        if not isinstance(ans, dict) or set(ans) != set(reference):
            return False
        return (
            close(ans["valid_pool"], valid)
            and close(ans["placebo_ok"], reference["placebo_ok"])
            and close(ans["placebo_effect"], placebo, atol=_PLACEBO_TOL)
            and _is_num(ans["cumulative_effect"])
            and abs(ans["cumulative_effect"] - truth) <= tol
        )

    return Case(
        prompt,
        {
            "panel.csv": _csv(("unit", "week", "sales"), rows),
            "design.json": _json(design),
        },
        reference,
        grade,
    )


TASKS = {
    "pymc-marketing-mmm": _mmm,
    "pymc-marketing-clv": _clv,
    "pymc-marketing-choice": _choice,
    "pymc-marketing-causal": _causal_marketing,
    "causalpy-inference": _causalpy,
}
