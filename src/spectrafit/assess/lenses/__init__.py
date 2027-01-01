"""Lenses: read-only views on a fit that judge it without changing it.

A lens takes a stored `FitResult` (or a set of them) and returns a typed, frozen value with its
own flags; it never refits and never stores a verdict, so a changed threshold re-evaluates the
same stored run. `_residuals` holds what the residual lenses share: the
residual vector of a fit and the runs test. `residuals` is the residual diagnostics lens,
`correlation` the parameter correlation lens, `residual_spectrum`
the Welch PSD of the residuals and the cross spectral density of two fits'
residuals, the one place a CSD is computed; `filter_response` the |H(f)| of
every linear filtering step of a recipe.
"""

from spectrafit.assess.lenses._residuals import (
    MIN_POINTS,
    ModelNotFiniteError,
    Normalisation,
    NoScaleError,
    ResidualError,
    ResidualVector,
    RunsTest,
    TooFewPointsError,
    residual_vector,
    runs_test,
)

__all__ = [
    "MIN_POINTS",
    "ModelNotFiniteError",
    "NoScaleError",
    "Normalisation",
    "ResidualError",
    "ResidualVector",
    "RunsTest",
    "TooFewPointsError",
    "residual_vector",
    "runs_test",
]
