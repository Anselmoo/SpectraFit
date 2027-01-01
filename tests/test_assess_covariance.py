"""The T0 scaling override of a finished fit.

`t0_covariance` re-reads the covariance of a `FitResult` under the scaling the caller chose. The
oracle is the closed form of the T0 module itself: the scaled covariance is the absolute one times
``s^2 = RSS / dof``.
"""

from collections.abc import Mapping

import numpy as np
import pytest

from spectrafit.assess import t0_covariance
from spectrafit.fitting import FitData, FitRequest, FitResult, fit_spectrum
from spectrafit.fitting.engine import Engine, Vector, default_engine
from spectrafit.fitting.types import EngineInfo, EngineOutcome
from spectrafit.model.components import FitModel, LinearBackground, ParameterSpec
from spectrafit.project.uncertainty import (
    Covariance,
    NoCovariance,
    Sigma,
    T0Diagnostics,
    UncertaintyResult,
)

X = np.linspace(0.0, 10.0, 41)


def _fit(*, sigma: float | None) -> FitResult:
    """Fit a noisy line with spectrafit-core; the noise is twice the sigma that is given.

    Args:
        sigma (float | None): The sigma of every point, or None for no sigma.

    Returns:
        FitResult: The fit.
    """
    rng = np.random.default_rng(7)
    y = 2.0 * X + 1.0 + rng.normal(0.0, 1.0, X.size)
    model = FitModel(
        components=(
            LinearBackground(
                id="bg", slope=ParameterSpec(value=1.0), intercept=ParameterSpec(value=0.0)
            ),
        )
    )
    data = FitData(
        x=tuple(X),
        y=tuple(y),
        sigma=None if sigma is None else tuple(np.full(X.size, sigma)),
        axis_unit="1",
        value_unit="1",
    )
    return fit_spectrum(FitRequest(model=model, data=data))


def _t0(result: UncertaintyResult) -> T0Diagnostics:
    assert isinstance(result.diagnostics, T0Diagnostics)
    return result.diagnostics


def _sigmas(result: UncertaintyResult) -> list[float]:
    out: list[float] = []
    for parameter in result.parameters:
        assert isinstance(parameter.sigma, Sigma)
        out.append(parameter.sigma.value)
    return out


def test_none_returns_the_fit_t0_unchanged() -> None:
    fit = _fit(sigma=0.5)
    assert t0_covariance(fit) is fit.uncertainty


def test_override_switches_scaling_and_records_explicit() -> None:
    fit = _fit(sigma=0.5)
    assert _t0(fit.uncertainty).scaling == "absolute"
    assert _t0(fit.uncertainty).scaling_rule == "absolute_with_sigma_scaled_without"

    scaled = t0_covariance(fit, scaling="scaled")

    assert scaled.method == "t0_covariance"
    assert (_t0(scaled).scaling, _t0(scaled).scaling_rule) == ("scaled", "explicit")
    assert {p.sigma.method for p in scaled.parameters if isinstance(p.sigma, Sigma)} == {
        "t0_covariance_scaled"
    }
    back = t0_covariance(fit, scaling="absolute")
    assert (_t0(back).scaling, _t0(back).scaling_rule) == ("absolute", "explicit")
    assert _sigmas(back) == pytest.approx(_sigmas(fit.uncertainty), rel=1e-12)


def test_absolute_override_without_sigma_is_no_covariance() -> None:
    fit = _fit(sigma=None)
    assert _t0(fit.uncertainty).scaling == "scaled"

    result = t0_covariance(fit, scaling="absolute")

    assert result.covariance == NoCovariance(reason="absolute_without_sigma")
    assert "no_covariance" in result.verdict.reasons
    assert result.verdict.status == "not_defensible"
    assert _t0(result).scaling_rule == "explicit"
    assert all(not isinstance(p.sigma, Sigma) for p in result.parameters)


def test_scaled_override_with_sigma_equals_absolute_times_s2() -> None:
    fit = _fit(sigma=0.5)
    absolute = t0_covariance(fit, scaling="absolute")
    scaled = t0_covariance(fit, scaling="scaled")
    s2 = fit.outcome.rss / fit.outcome.dof
    assert _t0(scaled).s2 == pytest.approx(s2, rel=1e-12)
    assert isinstance(absolute.covariance, Covariance)
    assert isinstance(scaled.covariance, Covariance)
    expected = np.array([[v or 0.0 for v in row] for row in absolute.covariance.matrix]) * s2
    got = np.array([[v or 0.0 for v in row] for row in scaled.covariance.matrix])
    np.testing.assert_allclose(got, expected, rtol=1e-9)
    assert _sigmas(scaled) == pytest.approx([s * s2**0.5 for s in _sigmas(absolute)], rel=1e-9)


class _NotFiniteEngine:
    """The default engine, except that its model evaluates to NaN at every point."""

    def __init__(self) -> None:
        """Wrap the default engine for `info` and `solve`."""
        self._inner: Engine = default_engine()

    @property
    def info(self) -> EngineInfo:
        """Name and version of the wrapped engine.

        Returns:
            EngineInfo: The wrapped engine's.
        """
        return self._inner.info

    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        """Return NaN for every point of the abscissa.

        Args:
            model (FitModel): The model, unused.
            data (FitData): The abscissa.
            values (Mapping[str, float]): The parameter values, unused.

        Returns:
            Vector: One NaN per point.
        """
        del model, values
        return np.full(len(data.x), np.nan)

    def solve(self, request: FitRequest) -> EngineOutcome:
        """Fit with the wrapped engine.

        Args:
            request (FitRequest): Model, data and settings.

        Returns:
            EngineOutcome: The wrapped engine's.
        """
        return self._inner.solve(request)


def test_a_model_that_is_not_finite_at_the_endpoint_gives_a_typed_reason_not_an_exception() -> None:
    fit = _fit(sigma=0.5)
    result = t0_covariance(fit, scaling="scaled", engine=_NotFiniteEngine())
    assert result.covariance == NoCovariance(reason="model_not_finite")
    assert "no_covariance" in result.verdict.reasons
