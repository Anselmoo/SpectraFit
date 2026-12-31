"""The default width bound on an axis with regions of different spacing.

The bound of `spectrafit.model.components.with_width_floors` is a tenth of a grid step. On an axis
that is coarse outside and fine inside, the median step of the whole axis belongs to the coarse
part, and a line that the fine part resolves well was held too wide. The oracle for the even axis is
the plain median of the steps, written here again; for the fit it is the curve the data come from.
"""

import math
from itertools import accumulate, pairwise
from statistics import median
from typing import Final

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given
from hypothesis import strategies as st

from spectrafit.fitting import FitData, FitRequest, FitResult, fit_spectrum, values_of
from spectrafit.model.components import (
    WIDTH_FLOOR_STEPS,
    FitModel,
    GaussianPeak,
    ParameterSpec,
    parameter_specs,
    qualified,
)

type Vector = npt.NDArray[np.float64]


def _joined(*parts: npt.NDArray[np.floating | np.integer]) -> Vector:
    return np.array([value for part in parts for value in part.tolist()], dtype=np.float64)


GAUSS_FWHM: Final = 2.0 * math.sqrt(2.0 * math.log(2.0))
NOISE: Final = 0.01

XAS_AXIS: Final[Vector] = _joined(
    np.arange(7000.0, 7100.0, 5.0), 7100.0 + 0.05 * np.arange(81), np.arange(7108.0, 7500.0, 4.0)
)
"""5 eV before the edge, 0.05 eV over it and 4 eV after it, as in an XAS scan."""

SCAN_AXIS: Final[Vector] = _joined(
    np.arange(-20.0, -1.0, 0.5), -1.0 + 0.02 * np.arange(101), np.arange(1.5, 60.0, 0.5)
)
"""Steps of 0.5 with a region of steps of 0.02 from -1 to 1."""


def _peak(center: float = 0.0, sigma: float = 1e6) -> GaussianPeak:
    return GaussianPeak(
        id="p",
        amplitude=ParameterSpec(value=0.8),
        center=ParameterSpec(value=center),
        sigma=ParameterSpec(value=sigma),
    )


SIGMA: Final = qualified(_peak(), "sigma")


def _request(x: Vector, y: Vector, peak: GaussianPeak) -> FitRequest:
    data = FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=(NOISE,) * x.size,
        axis_unit="eV",
        value_unit="1",
    )
    return FitRequest(model=FitModel(components=(peak,)), data=data)


def _bound(x: Vector, peak: GaussianPeak | None = None) -> float:
    """Return the default lower bound of a Gaussian's sigma on an axis.

    Returns:
        float: The bound; the default start lies above every bound of these axes.
    """
    request = _request(x, np.zeros_like(x), peak or _peak())
    low = dict(parameter_specs(request.model))[SIGMA].min
    assert low is not None
    return low


def _bound_of(step: float) -> float:
    return WIDTH_FLOOR_STEPS * step / GAUSS_FWHM


def _whole_axis_median(x: Vector) -> float:
    positions = sorted(set(x.tolist()))
    return float(median([right - left for left, right in pairwise(positions)]))


def _fit(x: Vector, truth: tuple[float, float], start: tuple[float, float]) -> FitResult:
    """Fit a Gaussian of height 1 with noise 0.01.

    Args:
        x (Vector): The axis.
        truth (tuple[float, float]): Centre and sigma of the line.
        start (tuple[float, float]): Centre and sigma the fit starts from.

    Returns:
        FitResult: The fit.
    """
    y = np.exp(-0.5 * ((x - truth[0]) / truth[1]) ** 2)
    y += np.random.default_rng(3).normal(scale=NOISE, size=x.size)
    return fit_spectrum(_request(x, y, _peak(*start)))


@pytest.mark.parametrize("start_sigma", [1.0, 0.12])
def test_a_line_the_fine_region_resolves_is_not_held_wide(start_sigma: float) -> None:
    """A bound from the median step would hold sigma at 0.170 and the height at 0.71."""
    fit = _fit(XAS_AXIS, (7102.0, 0.1), (7102.1, start_sigma))
    found = values_of(fit, _peak())
    assert fit.outcome.success
    assert fit.outcome.at_bound == ()
    assert found.amplitude.value == pytest.approx(1.0, abs=0.03)
    assert found.sigma.value == pytest.approx(0.1, abs=0.003)


@pytest.mark.parametrize("start", [(0.8, 0.5), (1.3, 0.5), (1.6, 1.0), (2.0, 0.8)])
def test_the_answer_does_not_depend_on_where_the_start_lies(start: tuple[float, float]) -> None:
    """A start in the coarse region reaches the fine line; the step at the start holds it wide."""
    fit = _fit(SCAN_AXIS, (0.8, 0.015), start)
    assert fit.outcome.success
    assert fit.outcome.at_bound == ()
    found = values_of(fit, _peak())
    assert found.sigma.value == pytest.approx(0.015, abs=0.001)
    assert found.amplitude.value == pytest.approx(1.0, abs=0.05)


def test_a_line_narrower_than_the_coarse_steps_still_warns() -> None:
    """The bound is far below the coarse step there, so the engine's other warnings must speak."""
    fit = _fit(SCAN_AXIS, (10.0, 0.02), (10.05, 0.4))
    assert fit.request.model.components[0] != _peak(10.05, 0.4)
    named = {w.kind for w in fit.outcome.warnings}
    assert named & {"parameter_at_bound", "rank_deficient", "parameter_poorly_determined"}


@pytest.mark.parametrize("stored", ["no-bound", "median-bound"])
def test_a_result_of_the_median_rule_reads_back_with_the_bound_it_lacks(stored: str) -> None:
    """What a file written under the median rule turns into; its numbers do not move.

    A start between the two bounds (0.12 here) had no bound under the median rule and gets the one
    of this rule on reading, so the text written back differs. A bound in the file stays.
    """
    fit = _fit(XAS_AXIS, (7102.0, 0.1), (7102.1, 0.12 if stored == "no-bound" else 1.0))
    written = '"min":null' if stored == "no-bound" else f'"min":{_bound_of(4.0)!r}'
    now = f'"min":{_bound(XAS_AXIS)!r}'
    text = fit.model_dump_json()
    assert text.count(now) == 1
    old = text.replace(now, written)
    read = FitResult.model_validate_json(old)
    assert read.outcome == fit.outcome
    assert (read == fit) == (stored == "no-bound")
    assert (read.model_dump_json() == old) == (stored == "median-bound")


@given(
    low=st.floats(-1e4, 1e4),
    step=st.floats(1e-3, 1e2),
    count=st.integers(2, 60),
    decimals=st.none() | st.integers(4, 9),
)
def test_an_even_axis_keeps_every_bit(
    low: float, step: float, count: int, decimals: int | None
) -> None:
    """The steps of an even axis differ by rounding, in memory or in the file it was read from."""
    x = _joined(low + step * np.arange(count))
    x = x if decimals is None else np.round(x, decimals)
    assert _bound(x) == _bound_of(_whole_axis_median(x))


def _axis(steps: list[float]) -> Vector:
    return np.array([0.0, *accumulate(steps)])


_STEPS: Final = st.lists(st.floats(1e-3, 1e2), min_size=1, max_size=40)


@given(steps=_STEPS)
def test_the_bound_is_at_most_two_tenths_of_every_local_step(steps: list[float]) -> None:
    """No five neighbouring points anywhere on the axis resolve a line the bound excludes."""
    x = _axis(steps)
    bound = _bound(x)
    assert bound <= _bound_of(_whole_axis_median(x))
    local = [(x[i + 4] - x[i]) / 4.0 for i in range(x.size - 4)]
    assert all(bound <= 2.0 * _bound_of(step) * (1.0 + 1e-12) for step in local)


@given(steps=_STEPS, center=st.floats(-1e3, 1e4))
def test_the_bound_does_not_read_the_start_position(steps: list[float], center: float) -> None:
    x = _axis(steps)
    assert _bound(x, _peak(center)) == _bound(x)


@pytest.mark.parametrize(
    ("fine", "count", "expected"),
    [
        pytest.param(0.5, 4, 1.0, id="exactly-half"),
        pytest.param(math.nextafter(0.5, 1.0), 4, 1.0, id="just-above-half"),
        pytest.param(math.nextafter(0.5, 0.0), 4, math.nextafter(0.5, 0.0), id="just-below-half"),
        pytest.param(0.125, 4, 0.125, id="five-fine-points"),
        pytest.param(0.125, 3, 0.34375, id="four-fine-points-and-one-beside-them"),
        pytest.param(0.125, 1, 1.0, id="two-close-points"),
    ],
)
def test_the_local_step_counts_from_half_the_median_down(
    fine: float, count: int, expected: float
) -> None:
    """Fine steps from 0 on, then steps of 1; the span of five points over four is the step."""
    x = _joined(fine * np.arange(count + 1), fine * count + np.arange(1.0, 12.0))
    assert _bound(x) == pytest.approx(_bound_of(expected), rel=1e-14)
    assert (_bound(x) == _bound_of(1.0)) == (expected == 1.0)


@pytest.mark.parametrize("points", [2, 3, 4])
def test_fewer_than_five_points_have_no_region(points: int) -> None:
    x = np.array([0.0, 0.01, 1.0, 2.0])[:points]
    assert _bound(x) == _bound_of(_whole_axis_median(x))


def test_two_interleaved_scans_are_no_fine_region() -> None:
    """Pairs of points 1e-3 apart are repeated readings, not a grid that resolves such a width."""
    nominal = np.arange(12.0)
    x = np.sort(_joined(nominal, nominal[:-1] + 1e-3))
    assert _bound(x) == _bound_of(_whole_axis_median(x))


def test_masked_points_form_no_fine_region() -> None:
    x = _joined(0.01 * np.arange(6), np.arange(1.0, 12.0))
    data = FitData(
        x=tuple(x.tolist()),
        y=(0.0,) * x.size,
        masked=tuple(range(5)),
        axis_unit="1",
        value_unit="1",
    )
    model = FitRequest(model=FitModel(components=(_peak(),)), data=data).model
    assert dict(parameter_specs(model))[SIGMA].min == _bound_of(1.0)


@pytest.mark.parametrize("center", [0.0, 0.1, 0.25, 0.4, 0.5])
def test_two_tenths_of_a_step_hold_no_gaussian_width(center: float) -> None:
    """The factor of two between the rule and a local step costs nothing.

    Height, centre and width of a Gaussian of FWHM 0.2 steps cannot be told apart: the three columns
    of the derivative matrix, computed here from the formula, have rank below three.
    """
    z = (np.arange(-20.0, 21.0) - center) / (0.2 / GAUSS_FWHM)
    curve = np.exp(-0.5 * z**2)
    singular = np.linalg.svd(np.array([curve, curve * z, curve * z**2]).T, compute_uv=False)
    assert singular[-1] < 1e-14 * singular[0]
