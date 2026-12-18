"""Bootstrap confidence intervals for the difference and relative lift."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike

Statistic = Callable[[np.ndarray], np.ndarray]


def _mean_rows(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=1)


@dataclass(frozen=True)
class BootstrapResult:
    """Percentile bootstrap intervals for B compared with A.

    Attributes:
        estimate_a, estimate_b: The statistic on the original samples.
        diff: ``estimate_b - estimate_a``.
        diff_ci: ``(low, high)`` percentile interval for ``diff``.
        lift: ``diff / estimate_a``.
        lift_ci: ``(low, high)`` percentile interval for ``lift``.
        confidence: Confidence level, e.g. 0.95.
        n_resamples: Number of bootstrap resamples.
    """

    estimate_a: float
    estimate_b: float
    diff: float
    diff_ci: tuple[float, float]
    lift: float
    lift_ci: tuple[float, float]
    confidence: float
    n_resamples: int


def _resample_stats(
    x: np.ndarray, rng: np.random.Generator, n_resamples: int, statistic: Statistic, chunk: int
) -> np.ndarray:
    out = np.empty(n_resamples)
    for start in range(0, n_resamples, chunk):
        stop = min(start + chunk, n_resamples)
        idx = rng.integers(0, x.size, size=(stop - start, x.size))
        out[start:stop] = statistic(x[idx])
    return out


def bootstrap_ci(
    a: ArrayLike,
    b: ArrayLike,
    statistic: Statistic = _mean_rows,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int | None = None,
    chunk_size: int = 1_000,
) -> BootstrapResult:
    """Estimate percentile bootstrap intervals for a difference and a relative lift.

    Each group is resampled independently with replacement, the statistic is
    computed on every resample, and the interval is read off the empirical
    quantiles of ``stat_b - stat_a`` and ``(stat_b - stat_a) / stat_a``.

    Args:
        a: Control observations (1-D). For a conversion metric pass 0/1 values.
        b: Variant observations (1-D).
        statistic: Vectorised function mapping a 2-D array of shape
            ``(n_resamples, n)`` to one value per row. Defaults to the row mean;
            for example ``lambda x: np.median(x, axis=1)`` gives the median.
        n_resamples: Number of bootstrap resamples.
        confidence: Interval level between 0 and 1.
        seed: Seed for the random number generator, for reproducibility.
        chunk_size: Resamples drawn at once, to bound memory use.

    Returns:
        A :class:`BootstrapResult`.
    """
    x = np.asarray(a, dtype=float).ravel()
    y = np.asarray(b, dtype=float).ravel()
    if x.size == 0 or y.size == 0:
        raise ValueError("both groups need at least one observation")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if n_resamples < 100:
        raise ValueError("use at least 100 resamples")

    rng = np.random.default_rng(seed)
    est_a = float(statistic(x[None, :])[0])
    est_b = float(statistic(y[None, :])[0])
    boot_a = _resample_stats(x, rng, n_resamples, statistic, chunk_size)
    boot_b = _resample_stats(y, rng, n_resamples, statistic, chunk_size)

    diffs = boot_b - boot_a
    with np.errstate(divide="ignore", invalid="ignore"):
        lifts = diffs / boot_a
    lifts = lifts[np.isfinite(lifts)]

    tail = (1 - confidence) / 2 * 100
    q = [tail, 100 - tail]
    d_lo, d_hi = np.percentile(diffs, q)
    if lifts.size:
        l_lo, l_hi = np.percentile(lifts, q)
    else:
        l_lo = l_hi = float("nan")

    return BootstrapResult(
        estimate_a=est_a,
        estimate_b=est_b,
        diff=est_b - est_a,
        diff_ci=(float(d_lo), float(d_hi)),
        lift=(est_b - est_a) / est_a if est_a != 0 else float("nan"),
        lift_ci=(float(l_lo), float(l_hi)),
        confidence=confidence,
        n_resamples=n_resamples,
    )
