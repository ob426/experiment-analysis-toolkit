"""Frequentist tests for two-arm experiments.

* :func:`two_proportion_ztest` for binary metrics such as conversion.
* :func:`welch_ttest` for continuous metrics such as order value.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

Alternative = Literal["two-sided", "larger", "smaller"]


def _p_value(statistic: float, alternative: Alternative, dist) -> float:
    """Return a p-value for ``statistic`` under a symmetric reference distribution.

    ``"larger"`` tests whether B is larger than A, ``"smaller"`` whether it is smaller.
    """
    if alternative == "two-sided":
        return float(2 * dist.sf(abs(statistic)))
    if alternative == "larger":
        return float(dist.sf(statistic))
    if alternative == "smaller":
        return float(dist.cdf(statistic))
    raise ValueError(f"Unknown alternative: {alternative!r}")


@dataclass(frozen=True)
class ProportionTestResult:
    """Result of a two-proportion z-test (B compared with A).

    Attributes:
        rate_a, rate_b: Observed conversion rates.
        absolute_diff: ``rate_b - rate_a``.
        relative_lift: ``(rate_b - rate_a) / rate_a`` (``nan`` if ``rate_a`` is 0).
        z: Test statistic, computed with the pooled standard error.
        p_value: p-value for the chosen alternative.
        ci_low, ci_high: Wald confidence interval for ``absolute_diff``
            (unpooled standard error) at level ``1 - alpha``.
        alpha: Significance level used for the interval and ``significant``.
        alternative: ``"two-sided"``, ``"larger"`` or ``"smaller"``.
    """

    conversions_a: int
    n_a: int
    conversions_b: int
    n_b: int
    rate_a: float
    rate_b: float
    absolute_diff: float
    relative_lift: float
    z: float
    p_value: float
    ci_low: float
    ci_high: float
    alpha: float
    alternative: Alternative

    @property
    def significant(self) -> bool:
        """Whether ``p_value < alpha``."""
        return self.p_value < self.alpha


def two_proportion_ztest(
    conversions_a: int,
    n_a: int,
    conversions_b: int,
    n_b: int,
    alpha: float = 0.05,
    alternative: Alternative = "two-sided",
) -> ProportionTestResult:
    """Compare two conversion rates with a two-proportion z-test.

    The test statistic uses the pooled proportion under the null hypothesis
    ``p_a == p_b``. The confidence interval for the difference uses the
    unpooled (Wald) standard error, which is the usual reporting choice.

    Args:
        conversions_a: Number of successes in control.
        n_a: Number of units in control.
        conversions_b: Number of successes in the variant.
        n_b: Number of units in the variant.
        alpha: Significance level, between 0 and 1.
        alternative: ``"two-sided"`` (default), ``"larger"`` (B > A) or
            ``"smaller"`` (B < A). The confidence interval is always two-sided.

    Returns:
        A :class:`ProportionTestResult`.

    Example:
        >>> r = two_proportion_ztest(100, 1000, 130, 1000)
        >>> round(r.z, 3), round(r.p_value, 4)
        (2.103, 0.0355)
    """
    for name, k, n in (("a", conversions_a, n_a), ("b", conversions_b, n_b)):
        if n <= 0:
            raise ValueError(f"n_{name} must be positive")
        if not 0 <= k <= n:
            raise ValueError(f"conversions_{name} must be between 0 and n_{name}")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")

    p_a = conversions_a / n_a
    p_b = conversions_b / n_b
    diff = p_b - p_a

    pooled = (conversions_a + conversions_b) / (n_a + n_b)
    se_pooled = np.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    if se_pooled == 0:
        z = 0.0
        p_value = 1.0
    else:
        z = float(diff / se_pooled)
        p_value = _p_value(z, alternative, stats.norm)

    se_unpooled = np.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    z_crit = stats.norm.ppf(1 - alpha / 2)
    lift = diff / p_a if p_a > 0 else float("nan")

    return ProportionTestResult(
        conversions_a=conversions_a,
        n_a=n_a,
        conversions_b=conversions_b,
        n_b=n_b,
        rate_a=p_a,
        rate_b=p_b,
        absolute_diff=diff,
        relative_lift=lift,
        z=z,
        p_value=p_value,
        ci_low=float(diff - z_crit * se_unpooled),
        ci_high=float(diff + z_crit * se_unpooled),
        alpha=alpha,
        alternative=alternative,
    )


@dataclass(frozen=True)
class WelchTestResult:
    """Result of Welch's unequal-variances t-test (B compared with A).

    Attributes:
        mean_a, mean_b: Sample means.
        diff: ``mean_b - mean_a``.
        relative_lift: ``diff / mean_a`` (``nan`` if ``mean_a`` is 0).
        t: Test statistic.
        df: Welch-Satterthwaite degrees of freedom.
        p_value: p-value for the chosen alternative.
        ci_low, ci_high: Two-sided ``1 - alpha`` confidence interval for ``diff``.
    """

    n_a: int
    n_b: int
    mean_a: float
    mean_b: float
    diff: float
    relative_lift: float
    t: float
    df: float
    p_value: float
    ci_low: float
    ci_high: float
    alpha: float
    alternative: Alternative

    @property
    def significant(self) -> bool:
        """Whether ``p_value < alpha``."""
        return self.p_value < self.alpha


def welch_ttest(
    a: ArrayLike,
    b: ArrayLike,
    alpha: float = 0.05,
    alternative: Alternative = "two-sided",
) -> WelchTestResult:
    """Compare the means of a continuous metric with Welch's t-test.

    Welch's test does not assume equal variances, which makes it a safer
    default than Student's t-test for experiment data.

    Args:
        a: Observations from control (1-D, at least two values).
        b: Observations from the variant (1-D, at least two values).
        alpha: Significance level.
        alternative: ``"two-sided"``, ``"larger"`` (B > A) or ``"smaller"``.

    Returns:
        A :class:`WelchTestResult`.
    """
    x = np.asarray(a, dtype=float).ravel()
    y = np.asarray(b, dtype=float).ravel()
    if x.size < 2 or y.size < 2:
        raise ValueError("each group needs at least two observations")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("inputs must be finite")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")

    n_a, n_b = x.size, y.size
    m_a, m_b = float(x.mean()), float(y.mean())
    va, vb = x.var(ddof=1) / n_a, y.var(ddof=1) / n_b
    se = float(np.sqrt(va + vb))
    if se == 0:
        raise ValueError("both groups have zero variance; the test is undefined")
    df = float((va + vb) ** 2 / (va**2 / (n_a - 1) + vb**2 / (n_b - 1)))
    diff = m_b - m_a
    t = diff / se
    dist = stats.t(df)
    t_crit = float(dist.ppf(1 - alpha / 2))

    return WelchTestResult(
        n_a=n_a,
        n_b=n_b,
        mean_a=m_a,
        mean_b=m_b,
        diff=diff,
        relative_lift=diff / m_a if m_a != 0 else float("nan"),
        t=float(t),
        df=df,
        p_value=_p_value(t, alternative, dist),
        ci_low=diff - t_crit * se,
        ci_high=diff + t_crit * se,
        alpha=alpha,
        alternative=alternative,
    )
