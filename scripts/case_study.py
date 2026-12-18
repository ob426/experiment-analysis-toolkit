"""Worked case study: a SIMULATED sign-up-flow experiment.

All data here is simulated with a fixed seed. The business is fictional: a
small home-cleaning service that takes bookings online. Nothing in this script
describes a real company, real customers or a real result.

The question: does a shorter sign-up flow (B), which asks for a postcode first
and shows available slots before asking for account details, convert more
visitors than the current flow (A) without pushing more people to contact
support?

Analysis plan, fixed before looking at the outcome:

1. Sample-ratio-mismatch check on assignment (flag at p < 0.001).
2. Primary metric: sign-up conversion. Two-sided z-test at alpha = 0.05,
   sized for 80% power to detect 8.0% -> 9.5%.
3. Guardrail: share of visitors who contact support during sign-up. B passes
   if the upper end of the 90% CI for (B - A) is below +1.0 percentage point
   (a one-sided non-inferiority test at 5%).
4. Secondary: first-booking value among those who sign up (Welch's t-test and
   bootstrap), reported but not used for the decision.
5. Bayesian beta-binomial summary of the primary metric for stakeholders.

Run:  python scripts/case_study.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from _common import BLUE, GREY, ORANGE, RED, plt, save_figure, save_json
from abtest import (
    beta_binomial,
    bootstrap_ci,
    sample_size_proportions,
    srm_check,
    two_proportion_ztest,
    welch_ttest,
)

SEED = 2026

# Design parameters
BASELINE = 0.080
TARGET = 0.095
ALPHA = 0.05
POWER = 0.80
GUARDRAIL_MARGIN = 0.010

# Simulation parameters (the "truth" the analysis is trying to recover)
TRUE = {
    "A": {"conversion": 0.080, "support": 0.030, "value_mu": 4.10},
    "B": {"conversion": 0.093, "support": 0.032, "value_mu": 4.10},
}
VALUE_SIGMA = 0.35  # log-normal spread of first-booking value (GBP)


def simulate(n_visitors: int, rng: np.random.Generator) -> pd.DataFrame:
    """Simulate one row per visitor with independent 50/50 random assignment."""
    arm = np.where(rng.random(n_visitors) < 0.5, "A", "B")
    conv_p = np.where(arm == "A", TRUE["A"]["conversion"], TRUE["B"]["conversion"])
    supp_p = np.where(arm == "A", TRUE["A"]["support"], TRUE["B"]["support"])
    mu = np.where(arm == "A", TRUE["A"]["value_mu"], TRUE["B"]["value_mu"])
    converted = rng.random(n_visitors) < conv_p
    contacted_support = rng.random(n_visitors) < supp_p
    value = np.where(converted, np.round(rng.lognormal(mu, VALUE_SIGMA), 2), np.nan)
    return pd.DataFrame(
        {
            "visitor_id": np.arange(1, n_visitors + 1),
            "arm": arm,
            "signed_up": converted,
            "contacted_support": contacted_support,
            "first_booking_gbp": value,
        }
    )


def pct(x: float, dp: int = 1) -> str:
    return f"{x * 100:.{dp}f}%"


def pp(x: float, dp: int = 2) -> str:
    return f"{x * 100:+.{dp}f} pp"


def main() -> None:
    rng = np.random.default_rng(SEED)

    # 1. Plan the sample size before the test starts.
    plan = sample_size_proportions(BASELINE, TARGET, alpha=ALPHA, power=POWER)
    n_visitors = plan.total + 400  # the test ran a few days past the minimum

    df = simulate(n_visitors, rng)
    by_arm = df.groupby("arm").agg(
        visitors=("visitor_id", "size"),
        sign_ups=("signed_up", "sum"),
        support_contacts=("contacted_support", "sum"),
    )
    n_a, n_b = int(by_arm.loc["A", "visitors"]), int(by_arm.loc["B", "visitors"])
    s_a, s_b = int(by_arm.loc["A", "sign_ups"]), int(by_arm.loc["B", "sign_ups"])
    c_a, c_b = int(by_arm.loc["A", "support_contacts"]), int(by_arm.loc["B", "support_contacts"])

    # 2. Sanity check the split.
    srm = srm_check([n_a, n_b])

    # 3. Primary metric.
    primary = two_proportion_ztest(s_a, n_a, s_b, n_b, alpha=ALPHA)
    boot_primary = bootstrap_ci(
        df.loc[df.arm == "A", "signed_up"].to_numpy(int),
        df.loc[df.arm == "B", "signed_up"].to_numpy(int),
        n_resamples=10_000,
        seed=SEED,
    )
    bayes = beta_binomial(s_a, n_a, s_b, n_b, seed=SEED)

    # 4. Guardrail: non-inferiority via the 90% two-sided CI.
    guard = two_proportion_ztest(c_a, n_a, c_b, n_b, alpha=0.10)
    guard_pass = guard.ci_high < GUARDRAIL_MARGIN

    # 5. Secondary: first-booking value among sign-ups.
    val_a = df.loc[(df.arm == "A") & df.signed_up, "first_booking_gbp"].to_numpy()
    val_b = df.loc[(df.arm == "B") & df.signed_up, "first_booking_gbp"].to_numpy()
    welch = welch_ttest(val_a, val_b)
    boot_value = bootstrap_ci(val_a, val_b, n_resamples=10_000, seed=SEED + 1)

    ship = (not srm.mismatch) and primary.significant and primary.absolute_diff > 0 and guard_pass

    # Business framing: extra sign-ups per 10,000 visitors.
    extra_per_10k = primary.absolute_diff * 10_000
    extra_ci = (primary.ci_low * 10_000, primary.ci_high * 10_000)

    results = {
        "note": "All data is simulated (seed 2026). The business is fictional.",
        "seed": SEED,
        "design": {
            "baseline": BASELINE,
            "target": TARGET,
            "alpha": ALPHA,
            "power": POWER,
            "planned_users_per_arm": plan.n_a,
            "guardrail_margin_pp": GUARDRAIL_MARGIN * 100,
        },
        "true_simulation_parameters": TRUE,
        "counts": {
            "A": {"visitors": n_a, "sign_ups": s_a, "support_contacts": c_a},
            "B": {"visitors": n_b, "sign_ups": s_b, "support_contacts": c_b},
        },
        "srm": {"chi2": srm.chi2, "p_value": srm.p_value, "mismatch": srm.mismatch},
        "primary_conversion": {
            "rate_a": primary.rate_a,
            "rate_b": primary.rate_b,
            "absolute_diff": primary.absolute_diff,
            "ci95": [primary.ci_low, primary.ci_high],
            "relative_lift": primary.relative_lift,
            "bootstrap_lift_ci95": list(boot_primary.lift_ci),
            "bootstrap_diff_ci95": list(boot_primary.diff_ci),
            "z": primary.z,
            "p_value": primary.p_value,
            "significant": primary.significant,
        },
        "bayesian_conversion": {
            "prob_b_beats_a": bayes.prob_b_beats_a,
            "expected_loss_if_ship_b": bayes.expected_loss_b,
            "expected_loss_if_keep_a": bayes.expected_loss_a,
            "lift_mean": bayes.lift_mean,
            "lift_ci95": list(bayes.lift_ci),
        },
        "guardrail_support_contact": {
            "rate_a": guard.rate_a,
            "rate_b": guard.rate_b,
            "absolute_diff": guard.absolute_diff,
            "ci90": [guard.ci_low, guard.ci_high],
            "margin": GUARDRAIL_MARGIN,
            "passes": guard_pass,
        },
        "secondary_first_booking_value_gbp": {
            "n_a": welch.n_a,
            "n_b": welch.n_b,
            "mean_a": welch.mean_a,
            "mean_b": welch.mean_b,
            "diff": welch.diff,
            "welch_ci95": [welch.ci_low, welch.ci_high],
            "welch_p_value": welch.p_value,
            "bootstrap_diff_ci95": list(boot_value.diff_ci),
        },
        "extra_sign_ups_per_10k_visitors": {"estimate": extra_per_10k, "ci95": list(extra_ci)},
        "decision": "ship B" if ship else "do not ship B yet",
    }
    save_json("case_study.json", results)

    make_figures(primary, guard, bayes, srm)
    print_summary(results)


def make_figures(primary, guard, bayes, srm) -> None:
    # Figure 1: primary and guardrail differences with intervals.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.6))

    for ax, res, title, level, margin in (
        (ax1, primary, "Primary: sign-up conversion (B − A)", "95% CI", None),
        (ax2, guard, "Guardrail: support contacts (B − A)", "90% CI", GUARDRAIL_MARGIN),
    ):
        lo, hi, est = res.ci_low * 100, res.ci_high * 100, res.absolute_diff * 100
        colour = BLUE if margin is None else ORANGE
        ax.errorbar([est], [0], xerr=[[est - lo], [hi - est]], fmt="o", color=colour, capsize=8, lw=2.5, ms=9)
        ax.axvline(0, color=GREY, lw=1)
        if margin is not None:
            ax.axvline(margin * 100, color=RED, ls="--", lw=1.2)
            ax.text(margin * 100, 0.32, " non-inferiority\n margin (+1.0 pp)", color=RED, fontsize=9, va="top")
        ax.text(est, -0.22, f"{est:+.2f} pp\n{level} [{lo:+.2f}, {hi:+.2f}]", ha="center", va="top", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        ax.set_yticks([])
        ax.set_ylim(-0.5, 0.4)
        ax.set_xlabel("Difference in percentage points")
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    span = max(abs(primary.ci_low), abs(primary.ci_high), GUARDRAIL_MARGIN) * 100 * 1.4
    ax1.set_xlim(-span, span)
    ax2.set_xlim(-span, span)
    fig.suptitle("Simulated sign-up experiment: effect estimates", fontsize=12, fontweight="bold", y=1.03)
    save_figure(fig, "case_study_effects.png")

    # Figure 2: posteriors for each arm and for the relative lift.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    lo = min(bayes.posterior_a.credible_interval(0.9999)[0], bayes.posterior_b.credible_interval(0.9999)[0])
    hi = max(bayes.posterior_a.credible_interval(0.9999)[1], bayes.posterior_b.credible_interval(0.9999)[1])
    x = np.linspace(lo, hi, 600)
    for post, colour, name in ((bayes.posterior_a, GREY, "A (current flow)"), (bayes.posterior_b, BLUE, "B (postcode-first)")):
        y = stats.beta(post.alpha, post.beta).pdf(x)
        ax1.plot(x * 100, y, color=colour, lw=2, label=name)
        ax1.fill_between(x * 100, y, color=colour, alpha=0.15)
    ax1.set_xlabel("Sign-up conversion rate (%)")
    ax1.set_ylabel("Posterior density")
    ax1.set_title("Posterior conversion rate by arm")
    ax1.legend()

    rng = np.random.default_rng(SEED)
    da = rng.beta(bayes.posterior_a.alpha, bayes.posterior_a.beta, 200_000)
    db = rng.beta(bayes.posterior_b.alpha, bayes.posterior_b.beta, 200_000)
    lift = (db - da) / da * 100
    bins = np.linspace(np.quantile(lift, 0.0005), np.quantile(lift, 0.9995), 80)
    ax2.hist(lift[lift <= 0], bins=bins, color=GREY, alpha=0.8, label="B worse")
    ax2.hist(lift[lift > 0], bins=bins, color=BLUE, alpha=0.8, label="B better")
    ax2.axvline(0, color="black", lw=1)
    ax2.set_xlabel("Relative lift in conversion, B vs A (%)")
    ax2.set_ylabel("Posterior draws")
    ax2.set_title(f"P(B beats A) = {bayes.prob_b_beats_a:.2%}")
    ax2.legend()
    fig.suptitle("Simulated sign-up experiment: Bayesian view (uniform prior)", fontsize=12, fontweight="bold", y=1.03)
    save_figure(fig, "case_study_bayesian.png")


def print_summary(r: dict) -> None:
    p, g, b, v = r["primary_conversion"], r["guardrail_support_contact"], r["bayesian_conversion"], r["secondary_first_booking_value_gbp"]
    c = r["counts"]
    print("SIMULATED DATA - fictional business\n")
    print(f"Planned users per arm: {r['design']['planned_users_per_arm']:,}")
    print(f"A: {c['A']['visitors']:,} visitors, {c['A']['sign_ups']} sign-ups, {c['A']['support_contacts']} support contacts")
    print(f"B: {c['B']['visitors']:,} visitors, {c['B']['sign_ups']} sign-ups, {c['B']['support_contacts']} support contacts")
    print(f"SRM: chi2 = {r['srm']['chi2']:.3f}, p = {r['srm']['p_value']:.3f}, mismatch = {r['srm']['mismatch']}")
    print(f"Conversion: A {pct(p['rate_a'], 2)}, B {pct(p['rate_b'], 2)}, diff {pp(p['absolute_diff'])} "
          f"95% CI [{pp(p['ci95'][0])}, {pp(p['ci95'][1])}], z = {p['z']:.2f}, p = {p['p_value']:.4f}")
    print(f"Relative lift {pct(p['relative_lift'])}; bootstrap 95% CI [{pct(p['bootstrap_lift_ci95'][0])}, {pct(p['bootstrap_lift_ci95'][1])}]")
    print(f"Bayes: P(B > A) = {b['prob_b_beats_a']:.4f}, expected loss if ship B = {b['expected_loss_if_ship_b'] * 100:.2g} pp, "
          f"lift 95% CrI [{pct(b['lift_ci95'][0])}, {pct(b['lift_ci95'][1])}]")
    print(f"Guardrail: A {pct(g['rate_a'], 2)}, B {pct(g['rate_b'], 2)}, diff {pp(g['absolute_diff'])} "
          f"90% CI [{pp(g['ci90'][0])}, {pp(g['ci90'][1])}], passes = {g['passes']}")
    print(f"First booking: A £{v['mean_a']:.2f} (n={v['n_a']}), B £{v['mean_b']:.2f} (n={v['n_b']}), "
          f"diff £{v['diff']:.2f} 95% CI [£{v['welch_ci95'][0]:.2f}, £{v['welch_ci95'][1]:.2f}], p = {v['welch_p_value']:.3f}; "
          f"bootstrap [£{v['bootstrap_diff_ci95'][0]:.2f}, £{v['bootstrap_diff_ci95'][1]:.2f}]")
    e = r["extra_sign_ups_per_10k_visitors"]
    print(f"Extra sign-ups per 10,000 visitors: {e['estimate']:.0f} (95% CI {e['ci95'][0]:.0f} to {e['ci95'][1]:.0f})")
    print(f"Decision: {r['decision']}")


if __name__ == "__main__":
    main()
