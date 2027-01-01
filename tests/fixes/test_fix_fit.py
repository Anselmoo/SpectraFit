"""Regression tests of the fit.

The tests of the exact fits apply the zero-floor rule: an exact fit ends at a rounding-level RSS,
not at 0.0, and `spectrafit.signal.zero` decides.
"""

from typing import Final

import numpy as np
import pytest
from pydantic import ValidationError
from tests.test_t0_covariance import _line_model

from spectrafit.fitting import FitData, FitRequest, FitResult, fit_spectrum
from spectrafit.fitting import _shard as shard_module
from spectrafit.fitting import design as design_module
from spectrafit.fitting.linearisation import TAU_DEFAULT
from spectrafit.model.components import FitModel, LinearBackground, ParameterSpec
from spectrafit.project.identities import new_run_id
from spectrafit.signal.zero import is_zero_residual

_CRITERIA_OF: Final = design_module._criteria_of  # noqa: SLF001  # the fix changed this private helper


def _exact_line_fit() -> FitResult:
    # The last digits alternate, so no line meets every point and the RSS is not 0.0 anywhere.
    x = np.linspace(0.0, 10.0, 50)
    y = 2.0 * x + 1.0 + 4e-15 * (-1.0) ** np.arange(50)
    model = FitModel(
        components=(
            LinearBackground(
                id="bg", slope=ParameterSpec(value=1.0), intercept=ParameterSpec(value=0.0)
            ),
        )
    )
    data = FitData(x=tuple(x), y=tuple(y), axis_unit="1", value_unit="1")
    result = fit_spectrum(FitRequest(model=model, data=data))
    assert result.outcome.rss > 0.0
    assert is_zero_residual(result.outcome.rss, data.y, data.masked)
    return result


def test_an_exact_fit_at_a_rounding_level_rss_is_stationary() -> None:
    result = _exact_line_fit()
    assert result.stationarity.passed
    assert result.stationarity.predicted_decrease == 0.0
    assert result.warnings == ()


def test_an_exact_unweighted_fit_has_no_information_criteria() -> None:
    assert _CRITERIA_OF(_exact_line_fit()) is None


def test_split_shard_never_returns_a_shard_that_breaks_its_invariant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shard = _a_shard()
    # A grouping that reverses the items must be refused by
    # Shard's own rule (strictly increasing indices), not copied through.
    monkeypatch.setattr(shard_module, "round_robin", lambda n, _k: (tuple(reversed(range(n))),))
    with pytest.raises(ValidationError):
        shard_module.split_shard(shard, 1)


def _a_shard() -> shard_module.Shard:
    return shard_module.Shard(
        models=(_line_model(),),
        items=tuple(
            shard_module.work_item(
                k,
                f"item{k}",
                new_run_id(),
                0,
                FitData(x=(0.0, 1.0, 2.0), y=(1.0, 2.0 + k, 3.0), axis_unit="1", value_unit="1"),
            )
            for k in range(3)
        ),
        tau=TAU_DEFAULT,
    )
