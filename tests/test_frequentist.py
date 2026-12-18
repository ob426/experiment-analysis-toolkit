import math

import numpy as np
import pytest
from scipy import stats

from abtest import two_proportion_ztest, welch_ttest


class TestTwoProportionZTest:
    def test_matches_hand_calculation(self):
        # 100/1000 against 130/1000: pooled p = 0.115
        se = math.sqrt(0.115 * 0.885 * (1 / 1000 + 1 / 1000))
        z_hand = 0.03 / se
        p_hand = 2 * (1 - stats.norm.cdf(z_hand))
        r = two_proportion_ztest(100, 1000, 130, 1000)
        assert r.z == pytest.approx(z_hand, rel=1e-12)
        assert r.p_value == pytest.approx(p_hand, rel=1e-9)
        assert r.absolute_diff == pytest.approx(0.03)
        assert r.relative_lift == pytest.approx(0.3)
        assert r.significant

    def test_z_squared_equals_uncorrected_chi_square(self):
        table = np.array([[230, 4770], [281, 4719]])
        chi2, p, _, _ = stats.chi2_contingency(table, correction=False)
        r = two_proportion_ztest(230, 5000, 281, 5000)
        assert r.z**2 == pytest.approx(chi2, rel=1e-10)
        assert r.p_value == pytest.approx(p, rel=1e-9)

    def test_confidence_interval_uses_unpooled_se(self):
        r = two_proportion_ztest(50, 400, 70, 420, alpha=0.10)
        pa, pb = 50 / 400, 70 / 420
        se = math.sqrt(pa * (1 - pa) / 400 + pb * (1 - pb) / 420)
        z = stats.norm.ppf(0.95)
        assert r.ci_low == pytest.approx(pb - pa - z * se)
        assert r.ci_high == pytest.approx(pb - pa + z * se)

    def test_one_sided_alternatives(self):
        two = two_proportion_ztest(100, 1000, 130, 1000)
        larger = two_proportion_ztest(100, 1000, 130, 1000, alternative="larger")
        smaller = two_proportion_ztest(100, 1000, 130, 1000, alternative="smaller")
        assert larger.p_value == pytest.approx(two.p_value / 2)
        assert smaller.p_value == pytest.approx(1 - two.p_value / 2)

    def test_identical_arms_give_z_zero(self):
        r = two_proportion_ztest(50, 500, 50, 500)
        assert r.z == 0
        assert r.p_value == pytest.approx(1.0)

    def test_degenerate_all_zero(self):
        r = two_proportion_ztest(0, 100, 0, 100)
        assert r.p_value == 1.0
        assert math.isnan(r.relative_lift)

    @pytest.mark.parametrize(
        "args",
        [(5, 0, 1, 10), (11, 10, 1, 10), (-1, 10, 1, 10), (1, 10, 1, 10, 1.5)],
    )
    def test_invalid_inputs(self, args):
        with pytest.raises(ValueError):
            two_proportion_ztest(*args)

    def test_type_one_error_close_to_alpha(self):
        rng = np.random.default_rng(1)
        n, p, reps = 2000, 0.1, 4000
        a = rng.binomial(n, p, reps)
        b = rng.binomial(n, p, reps)
        rejections = np.mean([two_proportion_ztest(x, n, y, n).significant for x, y in zip(a, b)])
        assert 0.04 < rejections < 0.06


class TestWelch:
    @pytest.fixture
    def samples(self):
        rng = np.random.default_rng(42)
        return rng.normal(50, 10, 120), rng.normal(53, 18, 90)

    def test_matches_scipy(self, samples):
        a, b = samples
        ref = stats.ttest_ind(b, a, equal_var=False)
        r = welch_ttest(a, b)
        assert r.t == pytest.approx(ref.statistic, rel=1e-10)
        assert r.p_value == pytest.approx(ref.pvalue, rel=1e-8)
        assert r.df == pytest.approx(ref.df, rel=1e-10)

    def test_confidence_interval_matches_scipy(self, samples):
        a, b = samples
        ci = stats.ttest_ind(b, a, equal_var=False).confidence_interval(0.95)
        r = welch_ttest(a, b)
        assert r.ci_low == pytest.approx(ci.low, rel=1e-9)
        assert r.ci_high == pytest.approx(ci.high, rel=1e-9)

    @pytest.mark.parametrize("alt, scipy_alt", [("larger", "greater"), ("smaller", "less")])
    def test_one_sided_matches_scipy(self, samples, alt, scipy_alt):
        a, b = samples
        ref = stats.ttest_ind(b, a, equal_var=False, alternative=scipy_alt)
        assert welch_ttest(a, b, alternative=alt).p_value == pytest.approx(ref.pvalue, rel=1e-8)

    def test_hand_calculation_small_example(self):
        a = [1.0, 2.0, 3.0, 4.0]
        b = [2.0, 4.0, 6.0, 8.0, 10.0]
        va, vb = np.var(a, ddof=1) / 4, np.var(b, ddof=1) / 5
        df = (va + vb) ** 2 / (va**2 / 3 + vb**2 / 4)
        r = welch_ttest(a, b)
        assert r.diff == pytest.approx(3.5)
        assert r.t == pytest.approx(3.5 / math.sqrt(va + vb))
        assert r.df == pytest.approx(df)

    def test_rejects_bad_input(self):
        with pytest.raises(ValueError):
            welch_ttest([1.0], [1.0, 2.0])
        with pytest.raises(ValueError):
            welch_ttest([1.0, np.nan], [1.0, 2.0])
        with pytest.raises(ValueError):
            welch_ttest([1.0, 1.0], [2.0, 2.0])
