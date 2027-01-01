"""The chi-square of a least-squares fit, for tests that compute with it."""

from spectrafit.fitting.types import StationarityCheck


def chi2_of(check: StationarityCheck) -> float:
    """Return the chi-square of a fit that has one.

    Args:
        check (StationarityCheck): The check of a least-squares fit.

    Returns:
        float: Its chi-square; the assertion fails for a Poisson fit.
    """
    assert check.chi2 is not None
    return check.chi2
