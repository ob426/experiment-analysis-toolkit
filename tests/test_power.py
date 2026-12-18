import numpy as np
import pytest

from abtest import minimum_detectable_effect, power_proportions, sample_size_proportions


class TestSampleSize:
    def test_fleiss_textbook_example(self):
        # Fleiss, Levin & Paik: p1 = 0.10, p2 = 0.15, alpha = 0.05 two-sided,
        # power = 0.80 -> 686 per group without, 726 with continuity correction.
        assert sample_size_proportions(0.10, 0.15).n_a == 686
        assert sample_size_proportions(0.10, 0.15, continuity_correction=True).n_a == 726

    def test_hand_calculation(self):
        z_a, z_b = 1.959963984540054, 0.8416212335729143
        p1, p2 = 0.20, 0.30
        pbar = 0.25
        n = (z_a * np.sqrt(2 * pbar * (1 - pbar)) + z_b * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / 0.01
        assert sample_size_proportions(p1, p2).n_a == int(np.ceil(n))

    def test_symmetric_in_direction(self):
        assert sample_size_proportions(0.10, 0.15).n_a == sample_size_proportions(0.15, 0.10).n_a

    def test_unequal_allocation(self):
        res = sample_size_proportions(0.10, 0.15, ratio=2)
        assert res.n_b == pytest.approx(2 * res.n_a, abs=1)
        # Unequal allocation needs more units in total than an even split.
        assert res.total > sample_size_proportions(0.10, 0.15).total
        assert power_proportions(0.10, 0.15, res.n_a, ratio=2) >= 0.8

    def test_more_power_or_smaller_alpha_needs_more_units(self):
        base = sample_size_proportions(0.05, 0.06).n_a
        assert sample_size_proportions(0.05, 0.06, power=0.9).n_a > base
        assert sample_size_proportions(0.05, 0.06, alpha=0.01).n_a > base
        assert sample_size_proportions(0.05, 0.06, two_sided=False).n_a < base

    @pytest.mark.parametrize("args", [(0, 0.1), (0.1, 0.1), (0.1, 1.2)])
    def test_invalid(self, args):
        with pytest.raises(ValueError):
            sample_size_proportions(*args)


class TestPower:
    def test_round_trip_with_sample_size(self):
        n = sample_size_proportions(0.08, 0.095, power=0.8).n_a
        assert 0.8 <= power_proportions(0.08, 0.095, n) < 0.801

    def test_zero_effect_power_equals_alpha(self):
        assert power_proportions(0.1, 0.1, 5000) == pytest.approx(0.05)

    def test_monotonic_in_n(self):
        powers = [power_proportions(0.1, 0.12, n) for n in (500, 1000, 2000, 4000)]
        assert all(x < y for x, y in zip(powers, powers[1:]))

    def test_matches_simulation(self):
        rng = np.random.default_rng(12)
        n, p_a, p_b, reps = 1500, 0.10, 0.13, 6000
        ca = rng.binomial(n, p_a, reps)
        cb = rng.binomial(n, p_b, reps)
        pooled = (ca + cb) / (2 * n)
        z = (cb - ca) / n / np.sqrt(pooled * (1 - pooled) * 2 / n)
        simulated = np.mean(np.abs(z) > 1.959963984540054)
        assert simulated == pytest.approx(power_proportions(p_a, p_b, n), abs=0.02)


class TestMDE:
    def test_inverse_of_power(self):
        mde = minimum_detectable_effect(0.08, 5570)
        assert power_proportions(0.08, 0.08 + mde, 5570) == pytest.approx(0.8, abs=1e-6)
        assert mde == pytest.approx(0.015, abs=2e-4)

    def test_shrinks_with_n(self):
        assert minimum_detectable_effect(0.1, 10_000) < minimum_detectable_effect(0.1, 1_000)
