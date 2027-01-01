"""Regression tests of synthetic data.

The coverage gate measures the interval the library reports, Student t for a scaled fit.
"""

import importlib
from typing import Final

import numpy as np
import pytest
from pydantic import ValidationError
from tests.test_model_ties import _data, _doublet

from spectrafit.errors import SpectraFitError
from spectrafit.fitting import FitRequest, fit_spectrum
from spectrafit.project.uncertainty import coverage_quantile
from spectrafit.synthetic.gate import MethodRow, t0_current
from spectrafit.synthetic.spec import PoissonNoise

# The package re-exports a function named `generate`, which shadows the module attribute.
_GENERATE: Final = importlib.import_module("spectrafit.synthetic.generate")
_NOISY: Final = _GENERATE._noisy  # noqa: SLF001  # the fix added a guard to this private helper


def test_poisson_noise_on_a_curve_that_reaches_zero_is_refused() -> None:
    clean = np.array([0.0, 1.0, 4.0, 0.0])
    with pytest.raises(SpectraFitError, match="background"):
        _NOISY(clean, PoissonNoise(scale=1.0), np.random.default_rng(1))


def test_the_gate_measures_the_student_t_interval_of_a_scaled_fit() -> None:
    result = fit_spectrum(FitRequest(model=_doublet(), data=_data(3)))
    assert result.request.data.sigma is None
    dof = result.stationarity.dof
    output = t0_current(result)
    for estimate in output.estimates:
        t = coverage_quantile(estimate.level, "student_t", dof)
        for parameter in estimate.parameters:
            assert parameter.sigma is not None
            assert parameter.upper is not None
            assert (parameter.upper - parameter.estimate) / parameter.sigma == pytest.approx(
                t, rel=1e-9
            ), parameter.name


def test_a_method_row_refuses_an_unknown_method_by_type() -> None:
    with pytest.raises(ValidationError):
        MethodRow(method_id="t0_bogus", scaling="absolute")  # ty: ignore[invalid-argument-type]  # the refusal under test
