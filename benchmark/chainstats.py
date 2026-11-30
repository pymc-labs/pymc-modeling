"""Stdlib MCMC diagnostics matching ArviZ: rank-normalised split R-hat and ESS/MCSE.

Inputs are `chains`: a list of equal-length lists of floats, one per chain, in draw
order. Algorithms follow Vehtari et al. (2021) and ArviZ 1.3 (`az.rhat(method="rank")`,
`az.ess(method="bulk" | "tail" | "mean")`, `az.mcse(method="mean")`).
"""

import math
import statistics

_NORMAL = statistics.NormalDist()


def _split(chains: list[list[float]]) -> list[list[float]]:
    half = len(chains[0]) // 2
    return [c[:half] for c in chains] + [c[-half:] for c in chains]


def quantile(values: list[float], prob: float) -> float:
    """Linear-interpolation (R-7) quantile of an unsorted sequence."""
    ordered = sorted(values)
    position = prob * (len(ordered) - 1)
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (position - low) * (ordered[high] - ordered[low])


def _z_scale(chains: list[list[float]]) -> list[list[float]]:
    flat = [v for c in chains for v in c]
    order = sorted(range(len(flat)), key=flat.__getitem__)
    ranks = [0.0] * len(flat)
    start = 0
    while start < len(order):
        stop = start
        while stop + 1 < len(order) and flat[order[stop + 1]] == flat[order[start]]:
            stop += 1
        for position in range(start, stop + 1):
            ranks[order[position]] = (start + stop) / 2 + 1.0
        start = stop + 1
    size = len(flat)
    z = [_NORMAL.inv_cdf((r - 0.375) / (size - 0.75 + 1.0)) for r in ranks]
    width = len(chains[0])
    return [z[i * width : (i + 1) * width] for i in range(len(chains))]


def _rhat(chains: list[list[float]]) -> float:
    n = len(chains[0])
    means = [math.fsum(c) / n for c in chains]
    within = statistics.fmean(statistics.variance(c) for c in chains)
    between = n * statistics.variance(means)
    return math.sqrt((between / within + n - 1) / n)


def rank_rhat(chains: list[list[float]]) -> float:
    split = _split(chains)
    bulk = _rhat(_z_scale(split))
    center = statistics.median(v for c in split for v in c)
    tail = _rhat(_z_scale([[abs(v - center) for v in c] for c in split]))
    return max(bulk, tail)


def _ess(chains: list[list[float]]) -> float:
    """Effective sample size with Geyer's initial monotone positive sequence."""
    m, n = len(chains), len(chains[0])
    flat = [v for c in chains for v in c]
    if max(flat) - min(flat) < 1e-15:
        return float(m * n)
    means = [math.fsum(c) / n for c in chains]
    centered = [[v - mu for v in c] for c, mu in zip(chains, means)]
    cache: dict[int, float] = {}

    def acov(lag: int) -> float:
        if lag not in cache:
            cache[lag] = math.fsum(
                math.sumprod(c[: n - lag], c[lag:]) for c in centered
            ) / (m * n)
        return cache[lag]

    mean_var = acov(0) * n / (n - 1.0)
    var_plus = mean_var * (n - 1.0) / n
    if m > 1:
        var_plus += statistics.variance(means)
    rho = [0.0] * n
    even = 1.0
    rho[0] = even
    odd = 1.0 - (mean_var - acov(1)) / var_plus
    rho[1] = odd
    t = 1
    while t < n - 3 and even + odd > 0.0:
        even = 1.0 - (mean_var - acov(t + 1)) / var_plus
        odd = 1.0 - (mean_var - acov(t + 2)) / var_plus
        if even + odd >= 0.0:
            rho[t + 1] = even
            rho[t + 2] = odd
        t += 2
    max_t = t - 2
    if even > 0.0:
        rho[max_t + 1] = even
    t = 1
    while t <= max_t - 2:
        if rho[t + 1] + rho[t + 2] > rho[t - 1] + rho[t]:
            rho[t + 1] = (rho[t - 1] + rho[t]) / 2.0
            rho[t + 2] = rho[t + 1]
        t += 2
    total = m * n
    tau = -1.0 + 2.0 * math.fsum(rho[: max_t + 1]) + rho[max_t + 1]
    tau = max(tau, 1.0 / math.log10(total))
    return total / tau


def bulk_ess(chains: list[list[float]]) -> float:
    return _ess(_z_scale(_split(chains)))


def mean_ess(chains: list[list[float]]) -> float:
    return _ess(_split(chains))


def tail_ess(chains: list[list[float]], probs=(0.05, 0.95)) -> float:
    flat = [v for c in chains for v in c]
    out = []
    for prob in probs:
        cut = quantile(flat, prob)
        indicator = [[1.0 if v <= cut else 0.0 for v in c] for c in chains]
        out.append(_ess(_split(indicator)))
    return min(out)


def mcse_mean(chains: list[list[float]]) -> float:
    flat = [v for c in chains for v in c]
    return statistics.stdev(flat) / math.sqrt(mean_ess(chains))
