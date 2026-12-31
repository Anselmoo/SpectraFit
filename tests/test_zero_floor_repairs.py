"""Fits at extreme scales: a rounding floor must not call a real residual zero."""

import warnings

import numpy as np
import pytest

from spectrafit.fitting import FitData, FitRequest, fit_spectrum
from spectrafit.fitting.types import FitResult
from spectrafit.model.components import FitModel, LinearBackground, ParameterSpec


def _line_fit(
    y: np.ndarray, x: np.ndarray, sigma: np.ndarray, slope: float, level: float
) -> FitResult:
    model = FitModel(
        components=(
            LinearBackground(
                id="bg", slope=ParameterSpec(value=slope), intercept=ParameterSpec(value=level)
            ),
        )
    )
    data = FitData(x=tuple(x), y=tuple(y), sigma=tuple(sigma), axis_unit="1", value_unit="1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit_spectrum(FitRequest(model=model, data=data))


@pytest.mark.parametrize("scale", [1.1e154, 1.1e155])
def test_a_weighted_fit_whose_scale_overflows_returns_a_result_that_is_not_stationary(
    scale: float,
) -> None:
    # the fit returns a result with stationarity False; the overflowing
    # sum of squares must neither raise nor count the residual as zero
    x = np.linspace(0.0, 10.0, 21)
    y = scale * (1.0 + 0.01 * x + 1e-4 * np.sin(7 * x))
    result = _line_fit(y, x, np.full_like(x, 1.0), scale / 100, scale)
    assert np.isfinite(result.outcome.rss)
    assert result.outcome.rss > 0.0
    assert result.stationarity.passed is False


def test_a_poisson_fit_at_1e8_counts_is_not_taken_for_an_exact_one() -> None:
    # with sigma = sqrt(y) the zero test must use sum((y/sigma)^2) = sum(y), not the
    # unweighted sum(y^2); the unweighted scale (1e16 per point) calls a chi^2 of order n rounding
    rng = np.random.default_rng(7)
    x = np.linspace(0.0, 10.0, 41)
    y = rng.poisson(1e8 * (1.0 + 0.01 * x)).astype(np.float64)
    result = _line_fit(y, x, np.sqrt(y), 1e6, 1e8)
    assert result.outcome.rss > 1.0  # chi^2 of order dof: far from rounding of sum(y)
    assert result.stationarity.gn_rel != 0.0  # an exact endpoint sets gn_rel to 0.0
