r"""The number of significant components of a series by the broken-stick rule.

A total variance broken at random into p pieces gives the k-th largest piece the expected share
\(b_k = \frac{1}{p} \sum_{i=k}^{p} 1/i\). Components count as significant from the first one on as
long as their explained variance ratio is larger than \(b_k\); the count stops at the first that
is not.

What the rule cannot see: it judges shares of the variance, not the noise. A real component with a
small share is missed however good the data are. With 50 spectra (p = 49) the third component
needs more than 6.1 % of the total variance, which strongly overlapping components can fail to
reach even when all are equally strong. Read the count as a lower bound and look at the next
loadings before calling them noise.
"""

from collections.abc import Sequence
from typing import Final

import numpy as np

from spectrafit.assess.series._matrix import SeriesError, Vector, as_real

METHOD_ID: Final = "broken-stick-rank"
"""Identifier of this method."""

MIN_COMPONENTS: Final = 2
"""Fewest components the rule can judge: a single one always holds all the variance."""

SUM_TOLERANCE: Final = 1e-9
"""How far the shares may sum from one before the list counts as cut."""


def broken_stick_rank(explained_variance_ratio: Vector | Sequence[float]) -> int:
    """Count the components whose share of the variance beats the broken stick.

    Args:
        explained_variance_ratio (Vector | Sequence[float]): The shares of all components of a
            `pca`, largest first; a shortened list changes the rule and is refused.

    Returns:
        int: The number of leading components above the rule; 0 when not even the first is.

    Raises:
        SeriesError: Fewer than two shares, or shares that are masked, not real numbers, not
            finite, not descending, negative, or do not sum to one.

    Examples:
        >>> broken_stick_rank([0.9, 0.06, 0.04])
        1
    """
    shares = as_real(explained_variance_ratio, "shares")
    if shares.ndim != 1 or shares.size < MIN_COMPONENTS:
        problem = "the broken-stick rule needs the shares of at least two components"
        raise SeriesError(problem, "measure at least three spectra with two or more points")
    descending = bool(np.all(shares[:-1] >= shares[1:]))
    if not (descending and shares[-1] >= 0.0 and abs(shares.sum() - 1.0) <= SUM_TOLERANCE):
        problem = "the shares are not all explained variance ratios of one series, largest first"
        raise SeriesError(problem, "pass explained_variance_ratio of pca() unchanged")
    count = shares.size
    expected = np.cumsum(1.0 / np.arange(count, 0, -1))[::-1] / count
    return int(np.cumprod(shares > expected).sum())
