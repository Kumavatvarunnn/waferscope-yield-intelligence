"""Statistical process control: charts, run rules and capability."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import gamma, sqrt

import numpy as np
from scipy.stats import norm


def c4(n: int) -> float:
    """Bias correction for the sample standard deviation: E[s] = c4 * sigma."""
    if n < 2:
        raise ValueError("c4 needs a subgroup size of at least 2")
    return sqrt(2 / (n - 1)) * gamma(n / 2) / gamma((n - 1) / 2)


D2_MOVING_RANGE = 2 / sqrt(np.pi)  # expected range of two normal values, in sigma (1.128)

RULES = {
    1: "One point beyond 3 sigma",
    2: "Nine points in a row on one side of the centre line",
    3: "Six points in a row rising or falling",
    5: "Two of three points beyond 2 sigma on the same side",
    6: "Four of five points beyond 1 sigma on the same side",
}


@dataclass
class Chart:
    """Plotted values with centre line, limits and the rule numbers each point violates."""

    name: str
    values: np.ndarray
    centre: float
    lcl: np.ndarray
    ucl: np.ndarray
    violations: dict[int, list[int]] = field(default_factory=dict)

    @property
    def flagged(self) -> list[int]:
        return sorted(self.violations)


def run_rules(values: np.ndarray, centre: float, sigma, rules=(1, 2, 3, 5, 6)) -> dict:
    """Apply Nelson rules. Returns ``{point index: [rule numbers]}``.

    Each extra rule finds small shifts sooner but also raises the false alarm rate.
    """
    unknown = set(rules) - set(RULES)
    if unknown:
        raise ValueError(f"unsupported rules: {sorted(unknown)}")
    values = np.asarray(values, float)
    sigma = np.broadcast_to(np.asarray(sigma, float), values.shape)
    if (sigma <= 0).any():
        raise ValueError("sigma must be positive")
    z = (values - centre) / sigma
    hits: dict[int, list[int]] = {}

    def flag(i: int, rule: int) -> None:
        if rule in rules:
            hits.setdefault(i, []).append(rule)

    for i in range(len(z)):
        if abs(z[i]) > 3:
            flag(i, 1)
        if i >= 8 and ((z[i - 8 : i + 1] > 0).all() or (z[i - 8 : i + 1] < 0).all()):
            flag(i, 2)
        if i >= 5:
            step = np.diff(values[i - 5 : i + 1])
            if (step > 0).all() or (step < 0).all():
                flag(i, 3)
        for rule, window, need, limit in ((5, 3, 2, 2), (6, 5, 4, 1)):
            if i >= window - 1:
                recent = z[i - window + 1 : i + 1]
                for side in (1, -1):
                    if side * z[i] > limit and (side * recent > limit).sum() >= need:
                        flag(i, rule)
    return hits


def _baseline(n: int, baseline: int | None) -> int:
    k = n if baseline is None else min(baseline, n)
    if k < 2:
        raise ValueError("need at least two baseline points to set limits")
    return k


def xbar_s(subgroups: np.ndarray, baseline: int | None = None) -> tuple[Chart, Chart]:
    """X-bar and S charts for a ``(subgroup, measurement)`` array.

    Limits come from the first ``baseline`` subgroups (Phase I) and are then held fixed.
    They use within-subgroup spread only. If lots differ naturally, X-bar gives many alarms;
    ``individuals`` applied to the subgroup means is the usual alternative.
    """
    x = np.asarray(subgroups, float)
    if x.ndim != 2 or x.shape[1] < 2:
        raise ValueError("subgroups must be a 2-D array with at least 2 values per row")
    n, k = x.shape[1], _baseline(len(x), baseline)
    means, sds = x.mean(axis=1), x.std(axis=1, ddof=1)
    s_bar, centre = sds[:k].mean(), means[:k].mean()
    sigma = s_bar / c4(n)
    se = sigma / sqrt(n)
    s_se = sigma * sqrt(1 - c4(n) ** 2)
    ones = np.ones(len(x))
    xbar = Chart(
        "X-bar",
        means,
        centre,
        ones * (centre - 3 * se),
        ones * (centre + 3 * se),
        run_rules(means, centre, se),
    )
    s_chart = Chart(
        "S",
        sds,
        s_bar,
        ones * max(0.0, s_bar - 3 * s_se),
        ones * (s_bar + 3 * s_se),
        run_rules(sds, s_bar, s_se, rules=(1, 2)),
    )
    return xbar, s_chart


def individuals(values: np.ndarray, baseline: int | None = None) -> Chart:
    """Individuals chart with sigma from the average moving range of the baseline."""
    x = np.asarray(values, float)
    k = _baseline(len(x), baseline)
    centre = x[:k].mean()
    sigma = np.abs(np.diff(x[:k])).mean() / D2_MOVING_RANGE
    ones = np.ones(len(x))
    return Chart(
        "Individuals",
        x,
        centre,
        ones * (centre - 3 * sigma),
        ones * (centre + 3 * sigma),
        run_rules(x, centre, sigma),
    )


def ewma(values: np.ndarray, baseline: int | None = None, lam: float = 0.2, width: float = 3.0):
    """Exponentially weighted moving average chart, sensitive to small sustained shifts."""
    if not 0 < lam <= 1:
        raise ValueError("lam must be in (0, 1]")
    x = np.asarray(values, float)
    k = _baseline(len(x), baseline)
    centre = x[:k].mean()
    sigma = np.abs(np.diff(x[:k])).mean() / D2_MOVING_RANGE
    z = np.empty(len(x))
    previous = centre
    for i, value in enumerate(x):
        previous = z[i] = lam * value + (1 - lam) * previous
    t = np.arange(1, len(x) + 1)
    se = sigma * np.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * t)))
    out = np.abs(z - centre) > width * se
    # Run rules assume independent points, which EWMA values are not, so only limits are used.
    return Chart(
        "EWMA",
        z,
        centre,
        centre - width * se,
        centre + width * se,
        {int(i): [1] for i in np.flatnonzero(out)},
    )


def p_chart(
    failed: np.ndarray, total: np.ndarray, baseline: int | None = None, laney: bool = True
) -> tuple[Chart, float]:
    """Chart of the failed fraction. Returns the chart and the overdispersion ratio.

    The classic p-chart assumes independent dies. Failures cluster, and with thousands of dies
    per lot the binomial limits become far too tight. Laney's p' chart multiplies them by the
    observed between-lot spread (``sigma_z``). A ratio near 1 means binomial limits were fine.
    """
    failed, total = np.asarray(failed, float), np.asarray(total, float)
    if (total <= 0).any() or (failed < 0).any() or (failed > total).any():
        raise ValueError("need 0 <= failed <= total and total > 0")
    k = _baseline(len(failed), baseline)
    p = failed / total
    centre = failed[:k].sum() / total[:k].sum()
    if not 0 < centre < 1:
        raise ValueError("baseline failure fraction must be strictly between 0 and 1")
    binomial = np.sqrt(centre * (1 - centre) / total)
    z = (p - centre) / binomial
    sigma_z = float(np.abs(np.diff(z[:k])).mean() / D2_MOVING_RANGE)
    sigma = binomial * (sigma_z if laney else 1.0)
    chart = Chart(
        "p' (Laney)" if laney else "p",
        p,
        centre,
        np.maximum(0, centre - 3 * sigma),
        np.minimum(1, centre + 3 * sigma),
        run_rules(p, centre, sigma, rules=(1, 2)),
    )
    return chart, sigma_z


def capability(subgroups: np.ndarray, lsl: float, usl: float) -> dict:
    """Cp and Cpk (within-subgroup sigma) and Pp and Ppk (overall sigma).

    The indices describe a stable, roughly normal process. On an unstable process they are
    only a summary of the past, so check the control chart first.
    """
    if not lsl < usl:
        raise ValueError("lsl must be below usl")
    x = np.asarray(subgroups, float)
    mean = x.mean()
    within = x.std(axis=1, ddof=1).mean() / c4(x.shape[1])
    overall = x.std(ddof=1)

    def indices(sigma: float) -> tuple[float, float]:
        return (usl - lsl) / (6 * sigma), min(usl - mean, mean - lsl) / (3 * sigma)

    cp, cpk = indices(within)
    pp, ppk = indices(overall)
    expected = norm.cdf((lsl - mean) / overall) + norm.sf((usl - mean) / overall)
    return {
        "mean": float(mean),
        "sigma_within": float(within),
        "sigma_overall": float(overall),
        "cp": float(cp),
        "cpk": float(cpk),
        "pp": float(pp),
        "ppk": float(ppk),
        "expected_ppm": float(expected * 1e6),
        "observed_ppm": float(((x < lsl) | (x > usl)).mean() * 1e6),
    }
