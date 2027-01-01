"""A masked point leaves the fit and stays in the data.

A fit with a mask must equal the fit of the data with those points deleted. The scipy oracle
honours the mask; spectrafit-core cannot yet, so its adapter drops the
masked points before it calls the engine.
"""

import warnings
from collections.abc import Mapping

import numpy as np
import pytest
import spectrafit_core
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from spectrafit_core import FitGraph, FitOptions, MeasurementData
from spectrafit_core import FitResult as CoreResult
from tests.oracle.engine_scipy import ScipyEngine
from tests.prep_signals import prepared, raw

from spectrafit.fitting import (
    FitData,
    FitError,
    FitRequest,
    FittedParameter,
    check_stationarity,
    fit_data_from_signal,
    fit_spectrum,
)
from spectrafit.fitting._core import CoreEngine
from spectrafit.model.components import (
    FitModel,
    GaussianPeak,
    LinearBackground,
    ParameterSpec,
)
from spectrafit.project.uncertainty import Covariance

X = np.linspace(-5.0, 5.0, 41)
MODEL = FitModel(
    components=(
        GaussianPeak(
            id="g",
            amplitude=ParameterSpec(value=1.0, min=0.0),
            center=ParameterSpec(value=0.2),
            sigma=ParameterSpec(value=1.0, min=0.05),
        ),
        LinearBackground(
            id="bg",
            slope=ParameterSpec(value=0.0),
            intercept=ParameterSpec(value=0.0),
        ),
    )
)


def _spectrum(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = 2.0 * np.exp(-0.5 * ((X - 0.3) / 0.8) ** 2) + 0.5 + 0.02 * X + rng.normal(0.0, 0.03, X.size)
    return y, np.full(X.size, 0.03)


def _masked_and_deleted(
    masked: tuple[int, ...], *, with_sigma: bool = True
) -> tuple[FitData, FitData]:
    y, sigma = _spectrum()
    blanked = y.copy()
    blanked[list(masked)] = np.nan
    sigma_masked = sigma.copy()
    sigma_masked[list(masked)] = np.nan
    keep = np.ones(X.size, dtype=bool)
    keep[list(masked)] = False
    with_mask = FitData(
        x=tuple(X.tolist()),
        y=tuple(blanked.tolist()),
        sigma=tuple(sigma_masked.tolist()) if with_sigma else None,
        masked=masked,
        axis_unit="1",
        value_unit="1",
    )
    deleted = FitData(
        x=tuple(X[keep].tolist()),
        y=tuple(y[keep].tolist()),
        sigma=tuple(sigma[keep].tolist()) if with_sigma else None,
        axis_unit="1",
        value_unit="1",
    )
    return with_mask, deleted


def _matrix(covariance: Covariance) -> np.ndarray:
    return np.array([[0.0 if v is None else v for v in row] for row in covariance.matrix])


def _values(outcome_parameters: tuple[FittedParameter, ...]) -> dict[str, float]:
    return {p.name: p.value for p in outcome_parameters}


# --- the fit input -------------------------------------------------------------------------


def test_fit_data_takes_nan_only_at_masked_points() -> None:
    data = FitData(
        x=(0.0, 1.0, 2.0),
        y=(1.0, float("nan"), 3.0),
        sigma=(1.0, float("nan"), 1.0),
        masked=(1,),
        axis_unit="1",
        value_unit="1",
    )
    assert data.masked == (1,)
    with pytest.raises(ValidationError, match="x and y must be finite"):
        FitData(x=(0.0, 1.0, 2.0), y=(1.0, float("nan"), 3.0), axis_unit="1", value_unit="1")
    with pytest.raises(ValidationError, match="x and y must be finite"):
        FitData(
            x=(0.0, float("nan"), 2.0),
            y=(1.0, 2.0, 3.0),
            masked=(1,),
            axis_unit="1",
            value_unit="1",
        )
    with pytest.raises(ValidationError, match="sigma must be finite and positive"):
        FitData(
            x=(0.0, 1.0, 2.0),
            y=(1.0, 2.0, 3.0),
            sigma=(1.0, float("nan"), 1.0),
            axis_unit="1",
            value_unit="1",
        )
    with pytest.raises(ValidationError, match="sigma must be finite and positive"):
        FitData(
            x=(0.0, 1.0, 2.0),
            y=(1.0, 2.0, 3.0),
            sigma=(1.0, 0.0, 1.0),
            masked=(2,),
            axis_unit="1",
            value_unit="1",
        )


@pytest.mark.parametrize("masked", [(1, 0), (1, 1), (3,)])
def test_fit_data_masked_indices_must_be_ascending_distinct_and_in_range(
    masked: tuple[int, ...],
) -> None:
    with pytest.raises(ValidationError, match="ascending, without repeats and below"):
        FitData(x=(0.0, 1.0, 2.0), y=(1.0, 2.0, 3.0), masked=masked, axis_unit="1", value_unit="1")


def test_the_fit_input_of_a_signal_keeps_every_point_and_the_mask() -> None:
    values = np.array([1.0, np.nan, 3.0, 4.0])
    sigma = np.array([0.1, np.nan, 0.1, 0.1])
    signal = prepared(np.arange(4.0), values, sigma=sigma, masked=(1,))
    data = fit_data_from_signal(signal)
    assert data.x == (0.0, 1.0, 2.0, 3.0)
    assert data.masked == (1,)
    assert np.isnan(data.y[1])
    assert data.y[0] == 1.0
    assert data.sigma is not None
    assert np.isnan(data.sigma[1])


def test_a_raw_signal_has_no_mask_and_no_sigma_without_one() -> None:
    data = fit_data_from_signal(raw([0.0, 1.0, 2.0], [1.0, 2.0, 3.0]))
    assert (data.masked, data.sigma, data.y) == ((), None, (1.0, 2.0, 3.0))


# --- the core adapter drops the masked points before the engine -------------------


@pytest.mark.parametrize("with_sigma", [True, False], ids=["sigma", "no-sigma"])
def test_the_core_adapter_drops_masked_points_before_the_engine(
    monkeypatch: pytest.MonkeyPatch, *, with_sigma: bool
) -> None:
    """Core is handed the unmasked points only; the fit equals the fit of the deleted data.

    Until spectrafit-core gives core a data mask, the Python fit path drops the
    masked points before it calls the engine. The result still carries every point and the mask.
    Every engine call is checked: the drop-one refits call it once per tested peak.
    """
    masked, deleted = _masked_and_deleted((3, 4, 17), with_sigma=with_sigma)
    seen: list[MeasurementData] = []
    real_fit = spectrafit_core.fit

    def spy(graph: FitGraph, measurement: MeasurementData, options: FitOptions) -> CoreResult:
        seen.append(measurement)
        return real_fit(graph, measurement, options)

    monkeypatch.setattr(spectrafit_core, "fit", spy)
    left = fit_spectrum(FitRequest(model=MODEL, data=masked), engine=CoreEngine())
    assert seen, "the engine was never called"
    for handed in seen:
        assert np.asarray(handed.x).ravel().tolist() == list(deleted.x)
        assert np.asarray(handed.y).ravel().tolist() == list(deleted.y)
        if deleted.sigma is None:
            assert handed.sigma is None
        else:
            assert handed.sigma is not None
            assert np.asarray(handed.sigma).ravel().tolist() == list(deleted.sigma)
    right = fit_spectrum(FitRequest(model=MODEL, data=deleted), engine=CoreEngine())
    assert left.outcome.dof == right.outcome.dof == len(deleted.x) - 5
    assert left.outcome.rss == pytest.approx(right.outcome.rss, rel=1e-12)
    for name, value in _values(left.outcome.parameters).items():
        assert value == pytest.approx(_values(right.outcome.parameters)[name], rel=1e-12)
    assert left.stationarity.dof == right.stationarity.dof
    assert left.stationarity.passed == right.stationarity.passed
    assert left.request.data == masked
    assert len(left.request.data.x) == len(masked.x)


def test_every_point_masked_but_too_few_is_refused_before_the_engine() -> None:
    masked, _ = _masked_and_deleted(tuple(range(2, 41)), with_sigma=False)
    with pytest.raises(FitError, match=r"points for 5 free parameters"):
        fit_spectrum(FitRequest(model=MODEL, data=masked), engine=CoreEngine())


def test_the_core_adapter_still_fits_unmasked_data() -> None:
    _, deleted = _masked_and_deleted((3, 4))
    result = fit_spectrum(FitRequest(model=MODEL, data=deleted), engine=CoreEngine())
    assert result.outcome.dof == deleted.x.__len__() - 5


# --- the oracle honours the mask ---------------------------------------------------------


@pytest.mark.parametrize("with_sigma", [True, False], ids=["sigma", "no-sigma"])
def test_the_oracle_fit_with_a_mask_equals_the_fit_with_the_points_deleted(
    *, with_sigma: bool
) -> None:
    masked, deleted = _masked_and_deleted((3, 4, 17, 30), with_sigma=with_sigma)
    engine = ScipyEngine()
    left = engine.solve(FitRequest(model=MODEL, data=masked))
    right = engine.solve(FitRequest(model=MODEL, data=deleted))
    assert left.dof == right.dof == 37 - 5
    assert left.rss == pytest.approx(right.rss, rel=1e-10)
    for name, value in _values(left.parameters).items():
        assert value == pytest.approx(_values(right.parameters)[name], rel=1e-9, abs=1e-12)
    assert left.covariance is not None
    assert right.covariance is not None
    assert np.allclose(_matrix(left.covariance), _matrix(right.covariance), rtol=1e-7)


@given(indices=st.sets(st.integers(0, 40), min_size=1, max_size=8), with_sigma=st.booleans())
@settings(max_examples=15, deadline=None)
def test_any_mask_equals_deletion_for_the_oracle_and_its_stationarity_check(
    indices: set[int], *, with_sigma: bool
) -> None:
    masked, deleted = _masked_and_deleted(tuple(sorted(indices)), with_sigma=with_sigma)
    engine = ScipyEngine()
    left = fit_spectrum(FitRequest(model=MODEL, data=masked), engine=engine)
    right = fit_spectrum(FitRequest(model=MODEL, data=deleted), engine=engine)
    assert left.outcome.dof == right.outcome.dof
    assert left.stationarity.dof == right.stationarity.dof
    assert left.stationarity.chi2 == pytest.approx(right.stationarity.chi2, rel=1e-12)
    assert left.stationarity.passed == right.stationarity.passed


@pytest.mark.parametrize("with_sigma", [True, False], ids=["sigma", "no-sigma"])
def test_the_stationarity_check_leaves_masked_points_out_of_residual_and_jacobian(
    *, with_sigma: bool
) -> None:
    masked, deleted = _masked_and_deleted((5, 20), with_sigma=with_sigma)
    engine = ScipyEngine()
    optimum = {
        p.name: p.value for p in engine.solve(FitRequest(model=MODEL, data=deleted)).parameters
    }
    # away from the optimum the predicted decrease is large, so a stray masked row would show
    off = {**optimum, "g.amplitude": optimum["g.amplitude"] * 0.7, "g.center": 0.5}

    def evaluate_masked(values: Mapping[str, float]) -> np.ndarray:
        return engine.evaluate(MODEL, masked, values)

    def evaluate_deleted(values: Mapping[str, float]) -> np.ndarray:
        return engine.evaluate(MODEL, deleted, values)

    for endpoint in (optimum, off):
        left = check_stationarity(evaluate_masked, MODEL, masked, endpoint)
        right = check_stationarity(evaluate_deleted, MODEL, deleted, endpoint)
        assert left.chi2 == pytest.approx(right.chi2, rel=1e-10)
        assert left.dof == right.dof
        assert left.predicted_decrease == pytest.approx(
            right.predicted_decrease, rel=1e-12, abs=1e-12
        )
        assert left.realised_decrease == pytest.approx(right.realised_decrease, rel=1e-12, abs=1e-9)
    assert left.predicted_decrease > 1.0


def test_a_masked_point_with_a_tiny_sigma_computes_nothing_on_its_row() -> None:
    # dividing y - f = 1e5 by sigma = 1e-320 overflows; the row is zeroed afterwards anyway
    masked, deleted = _masked_and_deleted((5,))
    y, sigma = list(masked.y), list(masked.sigma or ())
    y[5], sigma[5] = 1.0e5, 1.0e-320
    loud = FitData(
        x=masked.x, y=tuple(y), sigma=tuple(sigma), masked=(5,), axis_unit="1", value_unit="1"
    )
    engine = ScipyEngine()
    start = {
        "g.amplitude": 1.5,
        "g.center": 0.3,
        "g.sigma": 0.9,
        "bg.slope": 0.0,
        "bg.intercept": 0.4,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        left = check_stationarity(lambda v: engine.evaluate(MODEL, loud, v), MODEL, loud, start)
    right = check_stationarity(lambda v: engine.evaluate(MODEL, deleted, v), MODEL, deleted, start)
    assert left.chi2 == pytest.approx(right.chi2, rel=1e-12)
    assert left.predicted_decrease == pytest.approx(right.predicted_decrease, rel=1e-12)


def test_degrees_of_freedom_count_only_the_unmasked_points() -> None:
    x = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
    data = FitData(
        x=x,
        y=(1.0, 2.0, 3.0, float("nan"), float("nan"), 6.0),
        masked=(3, 4),
        axis_unit="1",
        value_unit="1",
    )
    with pytest.raises(FitError, match="4 points for 5 free parameters without sigma"):
        fit_spectrum(FitRequest(model=MODEL, data=data), engine=ScipyEngine())
