"""Power curves for a conversion experiment, checked against simulation.

For a baseline conversion rate of 8%, I plot the analytical power of a
two-sided two-proportion z-test against users per arm for several absolute
effect sizes, then overlay simulated power at a few sample sizes to show the
formula holds up.

Run:  python scripts/power_curve.py
"""

from __future__ import annotations

import numpy as np

from _common import plt, save_figure, save_json
from abtest import power_proportions, sample_size_proportions, two_proportion_ztest

SEED = 7
BASELINE = 0.08
EFFECTS = [0.005, 0.010, 0.015, 0.020]  # absolute uplift in conversion rate
SIM_N = [1_000, 3_000, 5_000, 8_000, 12_000]
SIM_REPS = 4_000
COLOURS = ["#a0aec0", "#63b3ed", "#2b6cb0", "#1a365d"]


def simulated_power(rng: np.random.Generator, p_b: float, n: int) -> float:
    ca = rng.binomial(n, BASELINE, SIM_REPS)
    cb = rng.binomial(n, p_b, SIM_REPS)
    return float(np.mean([two_proportion_ztest(int(a), n, int(b), n).significant for a, b in zip(ca, cb)]))


def main() -> None:
    rng = np.random.default_rng(SEED)
    grid = np.linspace(200, 20_000, 200)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    summary = []
    for effect, colour in zip(EFFECTS, COLOURS):
        p_b = BASELINE + effect
        curve = [power_proportions(BASELINE, p_b, n) for n in grid]
        label = f"+{effect * 100:.1f} pp ({BASELINE:.0%} → {p_b:.1%})"
        ax.plot(grid, curve, color=colour, lw=2, label=label)
        sims = {n: simulated_power(rng, p_b, n) for n in SIM_N}
        ax.scatter(list(sims), list(sims.values()), color=colour, edgecolor="white", zorder=3, s=36)
        summary.append(
            {
                "absolute_effect": effect,
                "p_b": round(p_b, 4),
                "n_per_arm_for_80pct_power": sample_size_proportions(BASELINE, p_b).n_a,
                "simulated_vs_analytical": [
                    {"n_per_arm": n, "simulated": round(s, 4), "analytical": round(power_proportions(BASELINE, p_b, n), 4)}
                    for n, s in sims.items()
                ],
            }
        )

    ax.axhline(0.8, color="#718096", ls="--", lw=1)
    ax.text(20_000, 0.81, "80% power", ha="right", va="bottom", color="#718096", fontsize=9)
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0, 20_000)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("Users per arm")
    ax.set_ylabel("Power (two-sided, α = 0.05)")
    ax.set_title(f"Power to detect an uplift from an 8% baseline\n(lines: formula; dots: {SIM_REPS:,} simulated tests each)")
    ax.legend(title="True uplift", loc="lower right")
    save_figure(fig, "power_curve.png")

    save_json(
        "power_curve.json",
        {
            "baseline": BASELINE,
            "alpha": 0.05,
            "seed": SEED,
            "simulation_reps_per_point": SIM_REPS,
            "effects": summary,
        },
    )
    for s in summary:
        gaps = [abs(r["simulated"] - r["analytical"]) for r in s["simulated_vs_analytical"]]
        print(f"+{s['absolute_effect'] * 100:.1f} pp: n/arm for 80% power = {s['n_per_arm_for_80pct_power']:,}; "
              f"max |sim - formula| = {max(gaps):.3f}")


if __name__ == "__main__":
    main()
