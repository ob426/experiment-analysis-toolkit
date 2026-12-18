import numpy as np
import pytest
from scipy import stats

from abtest import BetaPosterior, beta_binomial, prob_b_beats_a_exact


def test_conjugate_update():
    r = beta_binomial(40, 500, 55, 520, prior_alpha=2, prior_beta=8, seed=0)
    assert r.posterior_a == BetaPosterior(42, 468)
    assert r.posterior_b == BetaPosterior(57, 473)


def test_posterior_mean_and_interval():
    post = BetaPosterior(11, 91)
    assert post.mean == pytest.approx(11 / 102)
    lo, hi = post.credible_interval(0.9)
    assert lo == pytest.approx(stats.beta(11, 91).ppf(0.05))
    assert hi == pytest.approx(stats.beta(11, 91).ppf(0.95))


def test_monte_carlo_matches_numerical_integration():
    r = beta_binomial(120, 1500, 150, 1500, n_samples=400_000, seed=1)
    exact = prob_b_beats_a_exact(r.posterior_a, r.posterior_b)
    assert r.prob_b_beats_a == pytest.approx(exact, abs=0.003)


def test_exact_probability_known_value():
    # Two identical posteriors: P(B > A) = 0.5 by symmetry.
    post = BetaPosterior(30, 270)
    assert prob_b_beats_a_exact(post, post) == pytest.approx(0.5, abs=1e-8)
    # Beta(2,1) vs Beta(1,1): P(X > U) = E[X] = 2/3 where X ~ Beta(2,1), U ~ Uniform.
    assert prob_b_beats_a_exact(BetaPosterior(1, 1), BetaPosterior(2, 1)) == pytest.approx(2 / 3, abs=1e-8)


def test_expected_loss_identity():
    # E[max(b-a,0)] - E[max(a-b,0)] = E[b] - E[a]
    r = beta_binomial(80, 1000, 95, 1000, n_samples=400_000, seed=4)
    diff_means = r.posterior_b.mean - r.posterior_a.mean
    assert r.expected_loss_a - r.expected_loss_b == pytest.approx(diff_means, abs=2e-4)
    assert r.expected_loss_b >= 0 and r.expected_loss_a >= 0


def test_strong_evidence_gives_high_probability():
    r = beta_binomial(500, 10_000, 650, 10_000, seed=2)
    assert r.prob_b_beats_a > 0.999
    assert r.expected_loss_b < 1e-5
    assert r.lift_ci[0] > 0


def test_lift_interval_contains_observed_lift():
    r = beta_binomial(100, 2000, 120, 2000, seed=9)
    observed = (120 / 2000 - 100 / 2000) / (100 / 2000)
    assert r.lift_ci[0] < observed < r.lift_ci[1]


def test_reproducible():
    assert beta_binomial(10, 100, 12, 100, seed=3) == beta_binomial(10, 100, 12, 100, seed=3)


@pytest.mark.parametrize("args", [(5, 0, 1, 10), (11, 10, 1, 10)])
def test_invalid_counts(args):
    with pytest.raises(ValueError):
        beta_binomial(*args)


def test_invalid_prior():
    with pytest.raises(ValueError):
        beta_binomial(1, 10, 1, 10, prior_alpha=0)
