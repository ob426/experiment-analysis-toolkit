"""The peeking problem: how repeated significance checks inflate false positives.

I simulate many A/A experiments (both arms share the same true conversion
rate, so every "significant" result is a false positive). Each experiment runs
to 10,000 users per arm and is checked at evenly spaced interim looks. An
analyst who stops at the first p < 0.05 declares a winner far more often than
5% of the time.

Run:  python scripts/peeking_simulation.py
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from _common import BLUE, GREY, ORANGE, RED, plt, save_figure, save_json

SEED = 20261218
N_EXPERIMENTS = 20_000
N_MAX = 10_000  # users per arm at the planned end
BLOCK = 100  # finest look granularity (users per arm)
P_TRUE = 0.10
ALPHA = 0.05
LOOK_OPTIONS = [1, 2, 4, 5, 10, 20, 50, 100]


def simulate_z_paths(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return pooled z-statistics after every block, shape (experiments, blocks)."""
    n_blocks = N_MAX // BLOCK
    conv_a = rng.binomial(BLOCK, P_TRUE, size=(N_EXPERIMENTS, n_blocks)).cumsum(axis=1)
    conv_b = rng.binomial(BLOCK, P_TRUE, size=(N_EXPERIMENTS, n_blocks)).cumsum(axis=1)
    n = BLOCK * np.arange(1, n_blocks + 1)
    pooled = (conv_a + conv_b) / (2 * n)
    se = np.sqrt(pooled * (1 - pooled) * 2 / n)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, (conv_b - conv_a) / n / se, 0.0)
    return z, n


def main() -> None:
    rng = np.random.default_rng(SEED)
    z, n = simulate_z_paths(rng)
    n_blocks = z.shape[1]

    rows = []
    for looks in LOOK_OPTIONS:
        idx = np.arange(1, looks + 1) * (n_blocks // looks) - 1
        z_looks = np.abs(z[:, idx])
        naive = np.mean((z_looks > stats.norm.ppf(1 - ALPHA / 2)).any(axis=1))
        bonf = np.mean((z_looks > stats.norm.ppf(1 - ALPHA / (2 * looks))).any(axis=1))
        rows.append({"looks": looks, "naive_fpr": float(naive), "bonferroni_fpr": float(bonf)})

    # Monte Carlo standard error of a proportion near 0.05 with 20k runs is ~0.0015.
    payload = {
        "description": "A/A simulation of repeated significance testing (peeking).",
        "seed": SEED,
        "n_experiments": N_EXPERIMENTS,
        "users_per_arm_at_end": N_MAX,
        "true_conversion_rate": P_TRUE,
        "alpha": ALPHA,
        "results": rows,
    }
    save_json("peeking_simulation.json", payload)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    looks = [r["looks"] for r in rows]
    ax1.plot(looks, [r["naive_fpr"] for r in rows], "o-", color=RED, label="Stop at first p < 0.05")
    ax1.plot(looks, [r["bonferroni_fpr"] for r in rows], "s-", color=BLUE, label="Bonferroni-adjusted looks")
    ax1.axhline(ALPHA, color=GREY, ls="--", lw=1)
    ax1.text(100, ALPHA + 0.006, "nominal 5%", color=GREY, fontsize=9, ha="right")
    ax1.set_xscale("log")
    ax1.set_xticks(looks, [str(k) for k in looks])
    ax1.set_xlabel("Number of interim looks (log scale)")
    ax1.set_ylabel("False-positive rate")
    ax1.set_title("Peeking inflates false positives")
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax1.legend(loc="upper left")

    path_rng = np.random.default_rng(SEED + 1)
    shown = path_rng.choice(N_EXPERIMENTS, 40, replace=False)
    crit = stats.norm.ppf(1 - ALPHA / 2)
    for i in shown:
        crossed = np.any(np.abs(z[i]) > crit)
        ax2.plot(n, z[i], color=ORANGE if crossed else GREY, alpha=0.8 if crossed else 0.35, lw=1)
    ax2.axhline(crit, color=RED, ls="--", lw=1)
    ax2.axhline(-crit, color=RED, ls="--", lw=1)
    ax2.set_xlabel("Users per arm")
    ax2.set_ylabel("z-statistic")
    ax2.set_title("40 simulated A/A tests (orange: crossed ±1.96)")
    save_figure(fig, "peeking_problem.png")

    for r in rows:
        print(f"{r['looks']:>4} looks: naive FPR {r['naive_fpr']:.3f}  Bonferroni FPR {r['bonferroni_fpr']:.3f}")


if __name__ == "__main__":
    main()
