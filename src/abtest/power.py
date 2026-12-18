"""Sample-size and power calculations for comparing two proportions.

The formulas are the standard normal-approximation ones (Fleiss, Levin and
Paik, *Statistical Methods for Rates and Proportions*), with an optional
continuity correction. They assume a two-sided test unless stated otherwise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy import optimize, stats


@dataclass(frozen=True)
class SampleSizeResult:
    """Required sample size for a two-proportion test.

    Attributes:
        n_a: Units needed in control.
        n_b: Units needed in the variant (``ratio * n_a``, rounded up).
        total: ``n_a + n_b``.
        p_a, p_b: Baseline and target conversion rates.
        alpha, power: Design parameters.
        ratio: Allocation ratio ``n_b / n_a``.
    """

    n_a: int
    n_b: int
    total: int
    p_a: float
    p_b: float
    alpha: float
    power: float
    ratio: float


def _check_rate(name: str, p: float) -> None:
    if not 0 < p < 1:
        raise ValueError(f"{name} must be strictly between 0 and 1")


def _z_alpha(alpha: float, two_sided: bool) -> float:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    return float(stats.norm.ppf(1 - alpha / 2 if two_sided else 1 - alpha))


def _components(p_a: float, p_b: float, ratio: float) -> tuple[float, float]:
    """Return the null and alternative standard-deviation terms (per sqrt(n_a))."""
    p_bar = (p_a + ratio * p_b) / (1 + ratio)
    sd_null = math.sqrt(p_bar * (1 - p_bar) * (1 + 1 / ratio))
    sd_alt = math.sqrt(p_a * (1 - p_a) + p_b * (1 - p_b) / ratio)
    return sd_null, sd_alt


def sample_size_proportions(
    p_a: float,
    p_b: float,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
    two_sided: bool = True,
    continuity_correction: bool = False,
) -> SampleSizeResult:
    """Sample size needed to detect a change from ``p_a`` to ``p_b``.

    Args:
        p_a: Baseline conversion rate.
        p_b: Conversion rate you want to be able to detect.
        alpha: Significance level.
        power: Desired probability of detecting the effect if it is real.
        ratio: Allocation ratio ``n_b / n_a`` (1 means an even split).
        two_sided: Whether the planned test is two-sided.
        continuity_correction: Apply the Fleiss continuity correction, which
            gives slightly larger, more conservative sizes.

    Returns:
        A :class:`SampleSizeResult` with sizes rounded up to whole units.

    Example:
        The textbook case of 10% against 15% at alpha 0.05 and 80% power:

        >>> sample_size_proportions(0.10, 0.15).n_a
        686
    """
    _check_rate("p_a", p_a)
    _check_rate("p_b", p_b)
    if p_a == p_b:
        raise ValueError("p_a and p_b must differ")
    if not 0 < power < 1:
        raise ValueError("power must be between 0 and 1")
    if ratio <= 0:
        raise ValueError("ratio must be positive")

    z_a = _z_alpha(alpha, two_sided)
    z_b = float(stats.norm.ppf(power))
    delta = abs(p_b - p_a)
    sd_null, sd_alt = _components(p_a, p_b, ratio)
    n_a = (z_a * sd_null + z_b * sd_alt) ** 2 / delta**2

    if continuity_correction:
        n_a = n_a / 4 * (1 + math.sqrt(1 + 2 * (ratio + 1) / (n_a * ratio * delta))) ** 2

    n_a_int = math.ceil(n_a - 1e-9)
    n_b_int = math.ceil(ratio * n_a_int - 1e-9)
    return SampleSizeResult(
        n_a=n_a_int,
        n_b=n_b_int,
        total=n_a_int + n_b_int,
        p_a=p_a,
        p_b=p_b,
        alpha=alpha,
        power=power,
        ratio=ratio,
    )


def power_proportions(
    p_a: float,
    p_b: float,
    n_a: float,
    alpha: float = 0.05,
    ratio: float = 1.0,
    two_sided: bool = True,
) -> float:
    """Approximate power of a two-proportion z-test.

    For a two-sided test both rejection regions are included, so the power of a
    zero effect equals ``alpha``.

    Args:
        p_a: Baseline conversion rate.
        p_b: True conversion rate in the variant.
        n_a: Units in control; the variant has ``ratio * n_a``.
        alpha: Significance level.
        ratio: Allocation ratio ``n_b / n_a``.
        two_sided: Whether the test is two-sided.

    Returns:
        Power as a probability between 0 and 1.
    """
    _check_rate("p_a", p_a)
    _check_rate("p_b", p_b)
    if n_a <= 0:
        raise ValueError("n_a must be positive")
    z_a = _z_alpha(alpha, two_sided)
    sd_null, sd_alt = _components(p_a, p_b, ratio)
    delta = p_b - p_a
    root_n = math.sqrt(n_a)
    upper = stats.norm.sf((z_a * sd_null - delta * root_n) / sd_alt)
    if not two_sided:
        return float(upper)
    lower = stats.norm.cdf((-z_a * sd_null - delta * root_n) / sd_alt)
    return float(upper + lower)


def minimum_detectable_effect(
    p_a: float,
    n_a: float,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
    two_sided: bool = True,
) -> float:
    """Smallest absolute increase over ``p_a`` detectable with the given power.

    Solves ``power_proportions(p_a, p_a + mde, n_a) == power`` for ``mde``.
    """
    _check_rate("p_a", p_a)
    if not 0 < power < 1:
        raise ValueError("power must be between 0 and 1")

    def gap(d: float) -> float:
        return power_proportions(p_a, p_a + d, n_a, alpha, ratio, two_sided) - power

    upper = 1 - p_a - 1e-9
    if gap(upper) < 0:
        raise ValueError("no detectable effect at this sample size")
    return float(optimize.brentq(gap, 1e-9, upper, xtol=1e-10))
