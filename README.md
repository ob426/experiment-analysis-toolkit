# Experiment Analysis Toolkit

A small, tested Python library for analysing A/B tests, plus a worked case study that takes a (simulated) experiment from sample-size planning through to a recommendation a non-technical stakeholder can act on.

## Overview

I built this to bring together the parts of experiment analysis I use most, in one place, with tests that check each method against an independent reference:

- frequentist tests for conversion rates and continuous metrics;
- bootstrap intervals for the difference and the relative lift;
- a Bayesian beta-binomial view (probability that B beats A, expected loss);
- sample-size and power calculations;
- a sample-ratio-mismatch (SRM) check;
- two simulations that show *why* the process matters as much as the maths: the peeking problem, and power curves validated by simulation.

Everything runs on NumPy, SciPy, pandas and Matplotlib. There are no other dependencies.

## Why it matters

A/B tests look simple: split traffic, compare two numbers. In practice most bad decisions come from the process rather than the formula:

- **Underpowered tests** that could never have detected a realistic effect, so a "no difference" result means very little.
- **Peeking**: checking the dashboard every day and stopping as soon as p < 0.05. My simulation below shows this turns a 5% false-positive rate into roughly 25% with 20 looks.
- **Broken randomisation** (a sample-ratio mismatch), which silently biases everything downstream.
- **Ignoring guardrails**: shipping a change that lifts the headline metric while hurting something the business cares about.

The toolkit and case study are built around avoiding those mistakes, not just computing a p-value.

## Features

| Module | Function | What it does |
| --- | --- | --- |
| `abtest.frequentist` | `two_proportion_ztest` | Pooled z-test for two conversion rates, Wald CI for the difference, relative lift, one- or two-sided |
| | `welch_ttest` | Welch's unequal-variances t-test with Welch–Satterthwaite df and CI |
| `abtest.bootstrap` | `bootstrap_ci` | Percentile bootstrap CIs for the difference and relative lift, any vectorised statistic (mean, median, ...) |
| `abtest.bayesian` | `beta_binomial` | Beta posteriors, P(B > A), expected loss of each choice, credible interval for the lift |
| | `prob_b_beats_a_exact` | P(B > A) by numerical integration, as a check on the Monte Carlo estimate |
| `abtest.power` | `sample_size_proportions` | Users needed per arm (Fleiss formula, optional continuity correction, unequal allocation) |
| | `power_proportions` / `minimum_detectable_effect` | Power for a given size, and the smallest effect detectable |
| `abtest.srm` | `srm_check` | Chi-square goodness-of-fit test on arm sizes against the planned split |

Every function returns a frozen dataclass with named fields and has a docstring explaining the method and its assumptions.

## Quick start

```python
from abtest import two_proportion_ztest, beta_binomial, sample_size_proportions, srm_check

# 1. Was traffic split as planned?
srm = srm_check([10_050, 9_950])
print(f"SRM p-value: {srm.p_value:.3f}, mismatch: {srm.mismatch}")

# 2. Did the variant convert better?
res = two_proportion_ztest(conversions_a=820, n_a=10_050, conversions_b=905, n_b=9_950)
print(f"Lift: {res.relative_lift:.1%}, p = {res.p_value:.4f}")
print(f"95% CI for the difference: [{res.ci_low:+.4f}, {res.ci_high:+.4f}]")

# 3. The same data, Bayesian view
bayes = beta_binomial(820, 10_050, 905, 9_950, seed=1)
print(f"P(B beats A): {bayes.prob_b_beats_a:.3f}")

# 4. Planning the next test
plan = sample_size_proportions(p_a=0.08, p_b=0.09, power=0.8)
print(f"Users per arm needed: {plan.n_a:,}")
```

Output:

```text
SRM p-value: 0.480, mismatch: False
Lift: 11.5%, p = 0.0184
95% CI for the difference: [+0.0016, +0.0171]
P(B beats A): 0.991
Users per arm needed: 12,208
```

## Case study: a sign-up flow for a small cleaning business

> **The data in this case study is simulated.** The business is fictional and no real customers or results are involved. I generate the data with a fixed seed (`scripts/case_study.py`, seed 2026) so every number below can be reproduced exactly.

### The question

A small home-cleaning business takes bookings online. Its current sign-up flow (**A**) asks for account details first. The proposed flow (**B**) asks for a postcode first and shows available cleaning slots before asking anyone to create an account. Does B get more visitors to sign up, without confusing people into contacting support?

### The plan, fixed before the data came in

| Step | Rule |
| --- | --- |
| Sample size | Baseline conversion 8.0%; smallest uplift worth acting on 8.0% → 9.5%. At α = 0.05 (two-sided) and 80% power this needs **5,570 visitors per arm**. |
| Data quality | SRM check on the 50/50 split, flagged at p < 0.001. |
| Primary metric | Sign-up conversion. Ship only if B is significantly better at α = 0.05. |
| Guardrail | Share of visitors who contact support during sign-up. B must be non-inferior: the upper end of the 90% CI for (B − A) must sit below **+1.0 percentage point**. |
| Secondary | Value of the first booking among those who sign up. Reported, not used for the decision. |

### What happened

The test ran to 11,540 visitors (5,728 in A, 5,812 in B).

**1. Randomisation looks healthy.** The SRM check gives χ² = 0.61, p = 0.43, so there is no sign of a broken split.

**2. The primary metric improved clearly.**

| | A (current) | B (postcode-first) |
| --- | --- | --- |
| Visitors | 5,728 | 5,812 |
| Sign-ups | 438 | 561 |
| Conversion | 7.65% | 9.65% |

- Difference: **+2.01 percentage points**, 95% CI [+0.98, +3.03], z = 3.83, p = 0.0001.
- Relative lift: **+26.2%**, bootstrap 95% CI [+12.2%, +42.7%].
- Bayesian view (uniform prior): P(B beats A) = 99.99%, and the expected loss from shipping B is negligible (under 0.0001 percentage points). The 95% credible interval for the lift is [+12.0%, +42.2%], almost identical to the bootstrap.

**3. The guardrail failed.**

| | A | B |
| --- | --- | --- |
| Support contacts | 151 (2.64%) | 209 (3.60%) |

The difference is +0.96 pp with a 90% CI of [+0.43, +1.49]. The upper end is above the +1.0 pp margin agreed in advance, so I cannot rule out a meaningful increase in support load.

**4. Secondary metric.** First-booking value was £66.11 in A (n = 438) and £63.06 in B (n = 561): a difference of −£3.05, 95% CI [−£6.00, −£0.09], p = 0.043 (Welch); the bootstrap interval [−£6.08, −£0.11] agrees. This is a secondary metric, compared among people who chose to sign up (so the groups are not randomised), and with several metrics in play one borderline result is not unusual. I would note it, not act on it.

![Effect estimates for the primary metric and the guardrail](figures/case_study_effects.png)

![Bayesian posteriors for each arm and for the relative lift](figures/case_study_bayesian.png)

### How I would present it to the business owner

> The new sign-up flow works: about **two extra sign-ups for every hundred visitors** (somewhere between one and three), roughly a quarter more sign-ups than today. We can be very confident that is a real improvement and not luck.
>
> But more people also got in touch with support during sign-up: about one extra contact per hundred visitors. Before the test we agreed that anything above one extra contact per hundred was too much for a small team to absorb, and the data cannot rule that out.
>
> **My recommendation is not to switch everyone over yet.** Instead: read the support messages from the B group to find out what confused people (most likely something on the slot-picker screen), fix it, and re-run the test with the same rules. If the guardrail holds next time, the case for switching is strong.

### What the simulation lets me check

Because the data is simulated, I know the truth, which real experiments never reveal. B's true conversion rate was 9.3% against 8.0% for A, so the test correctly found a real improvement (and its estimate of +2.0 pp was a little high, as single experiments often are). The true support-contact rates were 3.2% against 3.0%, a much smaller increase than observed, and first-booking value had **no** true difference at all. So the guardrail failure and the secondary "effect" were partly or wholly noise. Following the pre-agreed rule still costs a re-test here, but that is the price of a rule that protects the business in the cases where the harm is real. I think the rule is the right one; what I would change is to size the next test so that the guardrail has enough power too.

## The peeking problem

I simulated 20,000 A/A experiments (both arms have a true 10% conversion rate, so any "winner" is a false positive). Each ran to 10,000 users per arm and was checked at evenly spaced interim looks, stopping at the first p < 0.05 (`scripts/peeking_simulation.py`).

| Interim looks | False-positive rate (stop at first p < 0.05) | With Bonferroni-adjusted looks |
| ---: | ---: | ---: |
| 1 | 5.1% | 5.1% |
| 2 | 8.5% | 4.2% |
| 5 | 14.3% | 3.3% |
| 10 | 19.2% | 2.5% |
| 20 | 24.6% | 2.0% |
| 100 | 37.5% | 0.9% |

With a single look at the planned end the error rate is the advertised 5%. Checking 20 times (for example, daily for three weeks) gives a one-in-four chance of declaring a winner when nothing has changed. A Bonferroni correction restores control but becomes very conservative as the looks pile up; a proper group-sequential design (for example O'Brien–Fleming boundaries) or an always-valid method is the better fix when early stopping is genuinely needed.

![False-positive rate against the number of interim looks, and example z-statistic paths](figures/peeking_problem.png)

## Power curves

`scripts/power_curve.py` plots the analytical power of the z-test from an 8% baseline and checks it against 4,000 simulated tests at each of five sample sizes. The formula and the simulation agree to within 1.4 percentage points at every point.

| True uplift from 8% | Users per arm for 80% power |
| --- | ---: |
| +0.5 pp (to 8.5%) | 47,528 |
| +1.0 pp (to 9.0%) | 12,208 |
| +1.5 pp (to 9.5%) | 5,570 |
| +2.0 pp (to 10.0%) | 3,213 |

Halving the effect you want to detect roughly quadruples the traffic you need, which is why agreeing the smallest worthwhile effect up front matters so much for a small business with limited traffic.

![Power against users per arm for four effect sizes](figures/power_curve.png)

## Testing

The test suite (`tests/`) checks each method against an independent reference rather than against itself:

- the z-test against a hand calculation, and z² against SciPy's uncorrected chi-square test of independence;
- Welch's t-test (statistic, df, p-value and CI) against `scipy.stats.ttest_ind`;
- sample sizes against the textbook example in Fleiss, Levin and Paik (10% vs 15%: 686 per group, 726 with continuity correction), and power against simulation;
- the Monte Carlo P(B > A) against numerical integration and closed-form special cases;
- bootstrap coverage of a 95% interval over 300 seeded datasets;
- SRM detection, its false-alarm rate under correct assignment, and its (in)ability to catch a 1% leak at different scales;
- the type I error of the z-test under the null, and input validation throughout.

## Limitations

- The z-test and power formulas rely on normal approximations. They are fine at the sample sizes typical of online experiments but not for very small samples or rates very close to 0 or 1, where an exact test is safer.
- The bootstrap uses simple percentile intervals. BCa intervals would be more accurate for skewed statistics and small samples.
- The Bayesian analysis uses independent Beta priors (uniform by default). An informative prior from past experiments would change the results and should be agreed before the test.
- There is no built-in correction for multiple metrics or multiple variants, and no group-sequential or always-valid testing; the peeking simulation shows why those matter.
- Power calculations cover proportions only, not continuous metrics or non-inferiority designs.
- The case study is simulated. Real data brings problems the simulation does not, such as novelty effects, weekly seasonality and users who appear in both arms.

## How to run

Requires Python 3.10+ (developed on 3.14) with NumPy, SciPy, pandas, Matplotlib and pytest.

```bash
pip install -r requirements.txt      # or: pip install -e ".[dev]"

python -m pytest                     # run the tests (and doctests)

python scripts/case_study.py         # case study  -> results/case_study.json, figures/case_study_*.png
python scripts/peeking_simulation.py # peeking     -> results/peeking_simulation.json, figures/peeking_problem.png
python scripts/power_curve.py        # power       -> results/power_curve.json, figures/power_curve.png
```

All scripts use fixed seeds, so the outputs match the numbers in this README.

## Project structure

```text
experiment-analysis-toolkit/
├── src/abtest/
│   ├── __init__.py
│   ├── frequentist.py      # two-proportion z-test, Welch's t-test
│   ├── bootstrap.py        # bootstrap CIs for difference and lift
│   ├── bayesian.py         # beta-binomial posteriors, P(B > A), expected loss
│   ├── power.py            # sample size, power, minimum detectable effect
│   └── srm.py              # sample-ratio-mismatch check
├── scripts/
│   ├── _common.py          # paths and plot style
│   ├── case_study.py       # simulated sign-up-flow experiment
│   ├── peeking_simulation.py
│   └── power_curve.py
├── tests/                  # pytest suite
├── figures/                # generated PNGs
├── results/                # generated JSON
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## Licence

MIT. See [LICENSE](LICENSE).
