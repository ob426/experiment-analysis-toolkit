"""Bayesian beta-binomial analysis of conversion experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import integrate, stats


@dataclass(frozen=True)
class BetaPosterior:
    """A Beta(alpha, beta) posterior for a conversion rate."""

    alpha: float
    beta: float

    @property
    def mean(self) -> float:
        """Posterior mean, ``alpha / (alpha + beta)``."""
        return self.alpha / (self.alpha + self.beta)

    def credible_interval(self, level: float = 0.95) -> tuple[float, float]:
        """Equal-tailed credible interval at the given level."""
        tail = (1 - level) / 2
        dist = stats.beta(self.alpha, self.beta)
        return float(dist.ppf(tail)), float(dist.ppf(1 - tail))


@dataclass(frozen=True)
class BayesianResult:
    """Summary of a beta-binomial comparison of B against A.

    Attributes:
        posterior_a, posterior_b: Beta posteriors for each arm.
        prob_b_beats_a: Posterior probability that ``p_b > p_a``.
        expected_loss_b: Expected conversion-rate loss if B is shipped,
            ``E[max(p_a - p_b, 0)]``. Small values mean little is at risk.
        expected_loss_a: Expected loss if A is kept, ``E[max(p_b - p_a, 0)]``.
        lift_mean: Posterior mean of the relative lift ``(p_b - p_a) / p_a``.
        lift_ci: Equal-tailed credible interval for the relative lift.
        level: Level used for ``lift_ci``.
        n_samples: Monte Carlo draws used for the summaries.
    """

    posterior_a: BetaPosterior
    posterior_b: BetaPosterior
    prob_b_beats_a: float
    expected_loss_b: float
    expected_loss_a: float
    lift_mean: float
    lift_ci: tuple[float, float]
    level: float
    n_samples: int


def beta_binomial(
    conversions_a: int,
    n_a: int,
    conversions_b: int,
    n_b: int,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
    n_samples: int = 200_000,
    level: float = 0.95,
    seed: int | None = None,
) -> BayesianResult:
    """Analyse a conversion experiment with conjugate Beta priors.

    With a Beta(prior_alpha, prior_beta) prior and ``k`` conversions out of
    ``n``, the posterior for each arm is Beta(prior_alpha + k,
    prior_beta + n - k). Comparisons between arms are estimated by Monte Carlo
    sampling from the two independent posteriors.

    Args:
        conversions_a, n_a: Control conversions and sample size.
        conversions_b, n_b: Variant conversions and sample size.
        prior_alpha, prior_beta: Parameters of the shared Beta prior. The
            default Beta(1, 1) is uniform.
        n_samples: Number of posterior draws.
        level: Credible-interval level.
        seed: Seed for reproducibility.

    Returns:
        A :class:`BayesianResult`.
    """
    for name, k, n in (("a", conversions_a, n_a), ("b", conversions_b, n_b)):
        if n <= 0 or not 0 <= k <= n:
            raise ValueError(f"invalid counts for arm {name}")
    if prior_alpha <= 0 or prior_beta <= 0:
        raise ValueError("prior parameters must be positive")

    post_a = BetaPosterior(prior_alpha + conversions_a, prior_beta + n_a - conversions_a)
    post_b = BetaPosterior(prior_alpha + conversions_b, prior_beta + n_b - conversions_b)

    rng = np.random.default_rng(seed)
    draws_a = rng.beta(post_a.alpha, post_a.beta, n_samples)
    draws_b = rng.beta(post_b.alpha, post_b.beta, n_samples)
    lift = (draws_b - draws_a) / draws_a
    tail = (1 - level) / 2

    return BayesianResult(
        posterior_a=post_a,
        posterior_b=post_b,
        prob_b_beats_a=float(np.mean(draws_b > draws_a)),
        expected_loss_b=float(np.mean(np.maximum(draws_a - draws_b, 0))),
        expected_loss_a=float(np.mean(np.maximum(draws_b - draws_a, 0))),
        lift_mean=float(lift.mean()),
        lift_ci=(float(np.quantile(lift, tail)), float(np.quantile(lift, 1 - tail))),
        level=level,
        n_samples=n_samples,
    )


def prob_b_beats_a_exact(post_a: BetaPosterior, post_b: BetaPosterior) -> float:
    """Compute ``P(p_b > p_a)`` by numerical integration (no sampling).

    Uses ``P(p_b > p_a) = integral of f_b(x) * F_a(x) dx`` over [0, 1]. Useful as a
    check on the Monte Carlo estimate.
    """
    a = stats.beta(post_a.alpha, post_a.beta)
    b = stats.beta(post_b.alpha, post_b.beta)
    lo = min(a.ppf(1e-10), b.ppf(1e-10))
    hi = max(a.ppf(1 - 1e-10), b.ppf(1 - 1e-10))
    value, _ = integrate.quad(lambda x: b.pdf(x) * a.cdf(x), lo, hi, limit=200)
    return float(value)
