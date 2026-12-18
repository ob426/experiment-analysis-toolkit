"""abtest: a small toolkit for analysing A/B tests."""

from .bayesian import BayesianResult, BetaPosterior, beta_binomial, prob_b_beats_a_exact
from .bootstrap import BootstrapResult, bootstrap_ci
from .frequentist import ProportionTestResult, WelchTestResult, two_proportion_ztest, welch_ttest
from .power import SampleSizeResult, minimum_detectable_effect, power_proportions, sample_size_proportions
from .srm import SRMResult, srm_check

__all__ = [
    "BayesianResult",
    "BetaPosterior",
    "BootstrapResult",
    "ProportionTestResult",
    "SRMResult",
    "SampleSizeResult",
    "WelchTestResult",
    "beta_binomial",
    "bootstrap_ci",
    "minimum_detectable_effect",
    "power_proportions",
    "prob_b_beats_a_exact",
    "sample_size_proportions",
    "srm_check",
    "two_proportion_ztest",
    "welch_ttest",
]

__version__ = "0.1.0"
