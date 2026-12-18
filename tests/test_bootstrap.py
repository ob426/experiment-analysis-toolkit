import numpy as np
import pytest

from abtest import bootstrap_ci, welch_ttest


def test_reproducible_with_seed():
    rng = np.random.default_rng(0)
    a, b = rng.normal(10, 2, 200), rng.normal(11, 2, 200)
    r1 = bootstrap_ci(a, b, n_resamples=2000, seed=7)
    r2 = bootstrap_ci(a, b, n_resamples=2000, seed=7)
    assert r1 == r2


def test_point_estimates():
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([2.0, 3.0, 4.0])
    r = bootstrap_ci(a, b, n_resamples=500, seed=1)
    assert r.estimate_a == pytest.approx(2.0)
    assert r.estimate_b == pytest.approx(3.0)
    assert r.diff == pytest.approx(1.0)
    assert r.lift == pytest.approx(0.5)


def test_interval_close_to_welch_for_normal_data():
    rng = np.random.default_rng(3)
    a, b = rng.normal(100, 15, 800), rng.normal(104, 15, 800)
    boot = bootstrap_ci(a, b, n_resamples=10_000, seed=11)
    welch = welch_ttest(a, b)
    assert boot.diff_ci[0] == pytest.approx(welch.ci_low, abs=0.25)
    assert boot.diff_ci[1] == pytest.approx(welch.ci_high, abs=0.25)


def test_coverage_on_seeded_simulation():
    """Over many seeded datasets the 95% interval should contain the truth about 95% of the time."""
    rng = np.random.default_rng(2026)
    true_diff, reps, hits = 2.0, 300, 0
    for i in range(reps):
        a = rng.normal(20, 5, 150)
        b = rng.normal(22, 5, 150)
        lo, hi = bootstrap_ci(a, b, n_resamples=1000, seed=i).diff_ci
        hits += lo <= true_diff <= hi
    coverage = hits / reps
    assert 0.90 <= coverage <= 0.98


def test_lift_interval_brackets_lift_for_conversion_data():
    rng = np.random.default_rng(5)
    a = rng.binomial(1, 0.10, 5000)
    b = rng.binomial(1, 0.12, 5000)
    r = bootstrap_ci(a, b, n_resamples=4000, seed=2)
    assert r.lift_ci[0] < r.lift < r.lift_ci[1]
    assert r.diff_ci[0] < r.diff < r.diff_ci[1]


def test_custom_statistic_median():
    rng = np.random.default_rng(8)
    a, b = rng.exponential(10, 300), rng.exponential(12, 300)
    r = bootstrap_ci(a, b, statistic=lambda x: np.median(x, axis=1), n_resamples=2000, seed=3)
    assert r.estimate_a == pytest.approx(np.median(a))
    assert r.estimate_b == pytest.approx(np.median(b))


def test_rejects_bad_arguments():
    with pytest.raises(ValueError):
        bootstrap_ci([], [1.0, 2.0])
    with pytest.raises(ValueError):
        bootstrap_ci([1.0], [1.0], confidence=1.5)
    with pytest.raises(ValueError):
        bootstrap_ci([1.0], [1.0], n_resamples=10)
