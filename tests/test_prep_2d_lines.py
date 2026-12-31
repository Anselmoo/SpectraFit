"""A tilted and curved line is fitted, straightened and warned about."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError
from tests.image_fixtures import Array, counted, image

from spectrafit.modules.line_straighten import (
    LineSearch,
    LineShape,
    fit_line_shape,
    straighten,
)
from spectrafit.prep.base import PrepInputError
from spectrafit.project import content_hash

_ROWS, _POINTS = 64, 100
_TRUTH = np.array([48.3, 0.05, 2e-3])
_WIDTH = 1.5
_SEARCH = LineSearch(lo=38.0, hi=62.0, width=_WIDTH)


def _centres(rows: int = _ROWS, truth: Array = _TRUTH) -> Array:
    away = np.arange(float(rows)) - (rows - 1) / 2
    return truth[0] + truth[1] * away + truth[2] * away**2


def _expected(rows: int = _ROWS, per_row: float = 1e4, truth: Array = _TRUTH) -> Array:
    height = per_row / (_WIDTH * np.sqrt(2 * np.pi))
    apart = np.arange(float(_POINTS))[None, :] - _centres(rows, truth)[:, None]
    return 2.0 + height * np.exp(-0.5 * (apart / _WIDTH) ** 2)


def _centroids(values: Array, axis: Array, level: float) -> Array:
    # the centre of gravity of each row near its highest point, without the module under test
    found = []
    for row in values:
        near = np.abs(axis - axis[np.nanargmax(row)]) <= 6.0
        weight = row[near] - level
        found.append((axis[near] * weight).sum() / weight.sum())
    return np.array(found)


def test_the_shape_is_recovered_and_the_corrected_line_is_straight() -> None:
    r"""Bound: :math:`s \approx 1.5 / \sqrt{10^4} = 0.015` pixel per centre in 64 rows.

    The standard error of the curvature is then :math:`0.015 \sqrt{180 / 64} / 64^2 = 6 \cdot
    10^{-6}`, 0.3 % of the true 2e-3, and that of the tilt 1e-4, 0.2 % of 0.05. A curvature below
    6e-4 could not be recovered within 1 % from this image by any method.
    """
    plane = counted(np.random.default_rng(31), _expected())
    shape = fit_line_shape(plane, _SEARCH)
    assert (shape.skipped, shape.warnings, len(shape.centres)) == ((), (), _ROWS)
    np.testing.assert_allclose(shape.coefficients, _TRUTH, rtol=0.01)
    assert shape.sigma[2] == pytest.approx(6.1e-6, rel=0.1)
    made = straighten(plane, shape)
    centres = _centroids(made.map.plane(), made.map.axis, 2.0)
    assert np.sqrt(np.mean((centres - centres.mean()) ** 2)) <= 0.1
    assert centres.mean() == pytest.approx(_TRUTH[0], abs=0.02)
    before = _centroids(plane.plane(), plane.axis, 2.0)
    assert before.std() > 0.8


def test_the_errors_of_the_shape_match_its_scatter() -> None:
    rng = np.random.default_rng(32)
    pulls = []
    for _ in range(40):
        shape = fit_line_shape(counted(rng, _expected(rows=16, per_row=2e3)), _SEARCH)
        pulls.append((np.array(shape.coefficients) - _TRUTH) / np.array(shape.sigma))
    spread = np.array(pulls).std(axis=0, ddof=1)
    assert ((spread > 0.6) & (spread < 1.4)).all()
    assert (np.abs(np.mean(pulls, axis=0)) < 4.0 / np.sqrt(40)).all()


def test_a_tilt_alone_is_a_fit_of_order_one() -> None:
    truth = np.array([48.3, 0.05, 0.0])
    plane = counted(np.random.default_rng(33), _expected(truth=truth))
    shape = fit_line_shape(plane, _SEARCH.model_copy(update={"order": 1}))
    assert len(shape.coefficients) == 2
    np.testing.assert_allclose(shape.coefficients, truth[:2], rtol=0.01)


def test_centres_that_scatter_more_than_their_error_widen_the_errors() -> None:
    bent = np.random.default_rng(34).normal(0.0, 0.2, _ROWS)
    apart = np.arange(float(_POINTS))[None, :] - (_centres() + bent)[:, None]
    rough = 2.0 + 2660.0 * np.exp(-0.5 * (apart / _WIDTH) ** 2)
    shape = fit_line_shape(counted(np.random.default_rng(35), rough), _SEARCH)
    assert shape.reduced_chi2 is not None
    assert shape.reduced_chi2 > 50.0
    assert shape.sigma[0] == pytest.approx(0.2 * 1.5 / np.sqrt(_ROWS), rel=0.25)


@given(
    st.floats(-3.0, 3.0),
    st.floats(-0.3, 0.3),
    st.floats(-0.05, 0.05),
    st.floats(0.01, 100.0),
    st.integers(0, 2**32 - 1),
)
def test_the_correction_conserves_the_sum_of_every_row(
    start: float, tilt: float, curvature: float, step: float, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    values = rng.uniform(0.0, 1e4, (9, 12))
    axis = 7.0 + step * np.arange(12.0)
    plane = image(values, sigma=np.sqrt(values + 1.0), axis=axis)
    shape = LineShape(
        source=content_hash(plane),
        origin=4.0,
        coefficients=(start, tilt * step, curvature * step),
    )
    made = straighten(plane, shape)
    out = np.nan_to_num(made.map.plane())
    np.testing.assert_allclose(out.sum(axis=1), values.sum(axis=1), rtol=1e-12)
    assert made.report.sum_out == pytest.approx(made.report.sum_in, rel=1e-6)
    assert made.map.axis.size == 12 + made.report.added_points
    moved = (out * made.map.axis).sum(axis=1) / out.sum(axis=1)
    before = (values * axis).sum(axis=1) / values.sum(axis=1)
    np.testing.assert_allclose(moved - before, made.report.shifts, atol=1e-6 * step)


def test_a_shift_by_whole_points_moves_the_row_and_a_half_one_shares_it() -> None:
    values = np.array([[1.0, 2.0, 4.0], [1.0, 2.0, 4.0], [1.0, 2.0, 4.0]])
    plane = image(values, sigma=values)
    whole = LineShape(source=content_hash(plane), origin=1.0, coefficients=(9.0, 1.0))
    moved = straighten(plane, whole)
    assert moved.report.shifts == (1.0, 0.0, -1.0)
    np.testing.assert_array_equal(
        moved.map.plane(),
        [
            [np.nan, np.nan, 1.0, 2.0, 4.0],
            [np.nan, 1.0, 2.0, 4.0, np.nan],
            [1.0, 2.0, 4.0, np.nan, np.nan],
        ],
    )
    assert moved.map.axis.tolist() == [-1.0, 0.0, 1.0, 2.0, 3.0]
    assert moved.map.masked == ((0, 1), (0, 4), (3, 4))
    assert not moved.map.sigma_correlated
    half = straighten(plane, whole.model_copy(update={"coefficients": (9.0, 0.5)}))
    row = half.map.plane()[0]
    assert row[~np.isnan(row)].tolist() == [0.5, 1.5, 3.0, 2.0]
    assert half.map.sigma_correlated
    sigma = half.map.sigma_plane()
    assert sigma is not None
    assert sigma[0][~np.isnan(row)].tolist() == [0.5, np.hypot(1.0, 0.5), np.hypot(2.0, 1.0), 2.0]


def test_a_masked_point_masks_what_it_would_have_fed() -> None:
    values = np.ones((2, 4))
    values[0, 1] = np.nan
    masked = np.isnan(values)
    plane = image(values, sigma=np.where(masked, np.nan, 1.0), masked=masked)
    shape = LineShape(source=content_hash(plane), origin=0.0, coefficients=(0.0, 0.5))
    made = straighten(plane, shape)
    assert made.map.masked == ((0, 2), (0, 4))
    assert made.report.sum_in == made.report.sum_out == 7.0


def test_warns_of_too_few_lines_in_every_replicate() -> None:
    rng = np.random.default_rng(36)
    for _ in range(300):
        shape = fit_line_shape(counted(rng, _expected(rows=2, per_row=2e3)), _SEARCH)
        assert [warning.kind for warning in shape.warnings] == ["too_few_lines"]
        assert (shape.coefficients, len(shape.centres)) == ((), 2)


def test_as_many_lines_as_coefficients_are_enough() -> None:
    plane = counted(np.random.default_rng(37), _expected(rows=3))
    shape = fit_line_shape(plane, _SEARCH)
    assert (len(shape.coefficients), shape.reduced_chi2, shape.warnings) == (3, None, ())


def test_rows_without_a_line_are_skipped() -> None:
    expected = _expected()
    expected[5:8] = 2.0
    plane = counted(np.random.default_rng(38), expected)
    masked = np.zeros(expected.shape, dtype=np.bool_)
    masked[20] = True
    shape = fit_line_shape(image(plane.plane(), sigma=plane.sigma_plane(), masked=masked), _SEARCH)
    assert shape.skipped == (5, 6, 7, 20)
    np.testing.assert_allclose(shape.coefficients, _TRUTH, rtol=0.02)


def test_an_image_or_a_shape_that_does_not_suit_is_refused() -> None:
    ones = np.ones((3, 4))
    plane = image(ones, sigma=ones)
    for bad in (image(ones), image(ones, sigma=ones, sigma_correlated=True)):
        with pytest.raises(PrepInputError, match="independent uncertainties"):
            fit_line_shape(bad, _SEARCH)
    empty = LineShape(source=content_hash(plane), origin=0.0)
    with pytest.raises(PrepInputError, match="no coefficients"):
        straighten(plane, empty)
    uneven = image(ones, axis=np.array([0.0, 1.0, 2.0, 3.1]))
    with pytest.raises(PrepInputError, match="not evenly spaced"):
        straighten(uneven, empty)
    with pytest.raises(ValidationError, match="lo < hi"):
        LineSearch(lo=1.0, hi=1.0, width=1.0)
