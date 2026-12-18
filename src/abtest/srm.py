"""Sample-ratio-mismatch (SRM) check.

If an experiment is meant to split traffic 50/50 but the arms end up with
noticeably different counts, something in the assignment or logging is
probably broken, and the treatment effect cannot be trusted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class SRMResult:
    """Result of a chi-square goodness-of-fit test on arm sizes.

    Attributes:
        observed: Units observed in each arm.
        expected: Units expected in each arm under the planned split.
        chi2: Chi-square statistic.
        p_value: p-value of the goodness-of-fit test.
        threshold: p-value below which a mismatch is flagged.
    """

    observed: tuple[int, ...]
    expected: tuple[float, ...]
    chi2: float
    p_value: float
    threshold: float

    @property
    def mismatch(self) -> bool:
        """Whether the split differs from plan by more than chance allows."""
        return self.p_value < self.threshold


def srm_check(
    observed: Sequence[int],
    expected_ratios: Sequence[float] | None = None,
    threshold: float = 0.001,
) -> SRMResult:
    """Test whether observed arm sizes match the planned allocation.

    A strict threshold (0.001 by default) is conventional because SRM checks
    are run on every experiment and a false alarm is costly.

    Args:
        observed: Counts per arm, e.g. ``[5012, 4988]``.
        expected_ratios: Planned allocation per arm, e.g. ``[0.5, 0.5]``.
            Normalised to sum to 1. Defaults to an even split.
        threshold: p-value below which a mismatch is flagged.

    Returns:
        An :class:`SRMResult`.
    """
    obs = np.asarray(observed, dtype=float)
    if obs.ndim != 1 or obs.size < 2:
        raise ValueError("need counts for at least two arms")
    if np.any(obs < 0) or obs.sum() == 0:
        raise ValueError("counts must be non-negative and not all zero")
    ratios = np.full(obs.size, 1 / obs.size) if expected_ratios is None else np.asarray(expected_ratios, float)
    if ratios.shape != obs.shape or np.any(ratios <= 0):
        raise ValueError("expected_ratios must be positive and match observed")
    ratios = ratios / ratios.sum()
    expected = ratios * obs.sum()
    chi2, p = stats.chisquare(obs, expected)
    return SRMResult(
        observed=tuple(int(v) for v in obs),
        expected=tuple(float(v) for v in expected),
        chi2=float(chi2),
        p_value=float(p),
        threshold=threshold,
    )
