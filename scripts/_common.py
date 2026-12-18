"""Shared paths and plotting style for the scripts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))

BLUE = "#2b6cb0"
ORANGE = "#dd6b20"
GREY = "#718096"
RED = "#c53030"

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "legend.frameon": False,
    }
)


def save_json(name: str, payload: dict) -> Path:
    """Write ``payload`` to ``results/<name>`` with stable formatting."""
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / name
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def save_figure(fig, name: str) -> Path:
    """Save ``fig`` to ``figures/<name>`` and close it."""
    FIGURES.mkdir(exist_ok=True)
    path = FIGURES / name
    fig.savefig(path)
    plt.close(fig)
    return path
