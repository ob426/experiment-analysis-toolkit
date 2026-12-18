import numpy as np
import pytest
from scipy import stats

from abtest import srm_check


def test_balanced_split_passes():
    r = srm_check([5012, 4988])
    assert not r.mismatch
    assert r.p_value > 0.5


def test_hand_calculation():
    # 10,000 expected per arm; observed 10,300 vs 9,700 -> chi2 = 2 * 300^2 / 10,000 = 18
    r = srm_check([10_300, 9_700])
    assert r.chi2 == pytest.approx(18.0)
    assert r.p_value == pytest.approx(stats.chi2(1).sf(18.0))
    assert r.mismatch


def test_unequal_planned_split():
    # 90/10 split that is on plan should pass; the same counts under 50/50 should fail.
    counts = [9_020, 980]
    assert not srm_check(counts, [0.9, 0.1]).mismatch
    assert srm_check(counts).mismatch


def test_ratios_are_normalised():
    a = srm_check([600, 400], [3, 2])
    b = srm_check([600, 400], [0.6, 0.4])
    assert a.p_value == pytest.approx(b.p_value)


def test_three_arms_matches_scipy():
    obs = [3400, 3300, 3150]
    r = srm_check(obs)
    ref = stats.chisquare(obs)
    assert r.chi2 == pytest.approx(ref.statistic)
    assert r.p_value == pytest.approx(ref.pvalue)


def test_false_alarm_rate_is_low_under_correct_assignment():
    rng = np.random.default_rng(0)
    flags = [srm_check(list(rng.multinomial(20_000, [0.5, 0.5]))).mismatch for _ in range(3000)]
    assert np.mean(flags) < 0.005


def test_small_leak_is_only_detectable_at_scale():
    # A logging bug that drops 1% of variant users is invisible at 100k users
    # but clearly flagged at 1m users.
    assert not srm_check([50_000, 49_500]).mismatch
    assert srm_check([500_000, 495_000]).mismatch


@pytest.mark.parametrize(
    "observed, ratios",
    [([10], None), ([-1, 5], None), ([0, 0], None), ([5, 5], [1.0]), ([5, 5], [1.0, 0.0])],
)
def test_invalid(observed, ratios):
    with pytest.raises(ValueError):
        srm_check(observed, ratios)
