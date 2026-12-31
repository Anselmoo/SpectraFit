"""Which values `FitData` accepts at masked and unmasked points.

A masked point stays in the arrays with no value: NaN in ``y`` and ``sigma``. Infinity is
never a value, masked or not, and a sigma that is there must be positive: at a masked point sigma
is NaN or finite and positive, at an unmasked point finite and positive. ``x`` is finite
everywhere.
"""

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from spectrafit.fitting import FitData

X = (0.0, 1.0, 2.0)
NAN = float("nan")
INF = float("inf")


def _data(y1: float, sigma1: float = 1.0, *, masked: tuple[int, ...] = (1,)) -> FitData:
    """Build three points whose middle point has ``y1`` and ``sigma1``.

    Args:
        y1 (float): The middle point's value.
        sigma1 (float): The middle point's sigma.
        masked (tuple[int, ...]): The masked indices.

    Returns:
        FitData: The data.
    """
    return FitData(
        x=X,
        y=(1.0, y1, 3.0),
        sigma=(1.0, sigma1, 1.0),
        masked=masked,
        axis_unit="1",
        value_unit="1",
    )


@pytest.mark.parametrize("y1", [INF, -INF], ids=["inf", "-inf"])
def test_y_is_never_infinite_even_at_a_masked_point(y1: float) -> None:
    with pytest.raises(ValidationError, match="y must not be infinite"):
        _data(y1)


@pytest.mark.parametrize("y1", [INF, -INF], ids=["inf", "-inf"])
def test_y_without_sigma_is_never_infinite_at_a_masked_point(y1: float) -> None:
    with pytest.raises(ValidationError, match="y must not be infinite"):
        FitData(x=X, y=(1.0, y1, 3.0), masked=(1,), axis_unit="1", value_unit="1")


@pytest.mark.parametrize("sigma1", [INF, -INF, 0.0, -1.0], ids=["inf", "-inf", "zero", "negative"])
def test_sigma_at_a_masked_point_is_nan_or_finite_and_positive(sigma1: float) -> None:
    with pytest.raises(ValidationError, match="sigma at a masked point must be NaN or finite"):
        _data(NAN, sigma1)


@pytest.mark.parametrize("sigma1", [NAN, INF, 0.0, -1.0], ids=["nan", "inf", "zero", "negative"])
def test_sigma_at_an_unmasked_point_is_finite_and_positive(sigma1: float) -> None:
    with pytest.raises(ValidationError, match="sigma must be finite and positive"):
        _data(2.0, sigma1, masked=())


@pytest.mark.parametrize(
    ("y1", "sigma1"),
    [(NAN, NAN), (NAN, 0.5), (2.0, NAN), (2.0, 0.5)],
    ids=["no-value", "nan-y-positive-sigma", "finite-y-nan-sigma", "finite-y-positive-sigma"],
)
def test_a_masked_point_keeps_nan_or_a_finite_value(y1: float, sigma1: float) -> None:
    data = _data(y1, sigma1)
    assert data.masked == (1,)
    assert data.sigma is not None
    assert math.isnan(data.y[1]) == math.isnan(y1)
    assert math.isnan(data.sigma[1]) == math.isnan(sigma1)


def test_x_is_finite_even_at_a_masked_point() -> None:
    with pytest.raises(ValidationError, match="x and y must be finite"):
        FitData(x=(0.0, INF, 2.0), y=(1.0, 2.0, 3.0), masked=(1,), axis_unit="1", value_unit="1")


@given(st.floats(allow_nan=True, allow_infinity=True))
def test_a_masked_y_is_accepted_iff_it_is_not_infinite(y1: float) -> None:
    if math.isinf(y1):
        with pytest.raises(ValidationError):
            _data(y1)
    else:
        assert _data(y1).y[1] == y1 or math.isnan(y1)


@given(st.floats(allow_nan=True, allow_infinity=True))
def test_a_masked_sigma_is_accepted_iff_nan_or_finite_and_positive(sigma1: float) -> None:
    if math.isnan(sigma1) or (math.isfinite(sigma1) and sigma1 > 0):
        sigma = _data(NAN, sigma1).sigma
        assert sigma is not None
        assert sigma[1] == sigma1 or math.isnan(sigma1)
    else:
        with pytest.raises(ValidationError):
            _data(NAN, sigma1)
