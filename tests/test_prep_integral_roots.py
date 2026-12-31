"""Sum and integral over a range, and polynomial roots.

Oracles, none of them our code: the analytic integral of a straight line in exact rational
arithmetic, `numpy.trapezoid` over `numpy.interp`, `numpy.sum`, `numpy.roots`, `numpy.poly` with
the roots it was built from, and numbers worked out by hand.
"""

import itertools
import math
import warnings
from fractions import Fraction
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from spectrafit.errors import SpectraFitError
from spectrafit.signal import AxisError, CoordinateError
from spectrafit.signal.integral import (
    RangeDataError,
    RangeResult,
    integral_over_range,
    sum_over_range,
)
from spectrafit.signal.roots import (
    PolynomialError,
    PolynomialRoot,
    _as_floats,
    _common_divisor,
    _difference,
    _divided,
    _grouped,
    _is_repeated,
    _refined_centre,
    _scaled,
    _taylor,
    _unscaled,
    polynomial_roots,
)

type Vector = npt.NDArray[np.float64]


class OverRange(Protocol):
    """The signature the sum and the integral share."""

    def __call__(
        self, x: Vector, y: Vector, lo: float, hi: float, sigma: Vector | None = None
    ) -> RangeResult:
        """Evaluate the range."""
        ...


RTOL = 1e-12
ROOT_ATOL = 1e-9
GRIDS = ("uniform", "non-uniform", "uniform descending", "non-uniform descending")
RANGES = ("between samples", "on samples", "inside one interval", "whole axis")


def _axis(rng: np.random.Generator, grid: str) -> Vector:
    n = int(rng.integers(2, 60))
    start, step = rng.uniform(-50.0, 50.0), rng.uniform(0.01, 2.0)
    if grid.startswith("uniform"):
        axis = start + step * np.arange(n, dtype=np.float64)
    else:
        axis = start + np.cumsum(step * rng.uniform(0.05, 3.0, n))
    return np.asarray(axis[::-1] if grid.endswith("descending") else axis, dtype=np.float64)


def _range(rng: np.random.Generator, x: Vector, kind: str) -> tuple[float, float]:
    ordered = np.sort(x)
    if kind == "whole axis":
        return float(ordered[0]), float(ordered[-1])
    if kind == "on samples":
        first, last = np.sort(rng.choice(ordered.size, 2, replace=False))
        return float(ordered[first]), float(ordered[last])
    if kind == "inside one interval":
        j = int(rng.integers(0, ordered.size - 1))
        low, high = ordered[j], ordered[j + 1]
        return float(low + 0.2 * (high - low)), float(low + 0.7 * (high - low))
    lo, hi = np.sort(rng.uniform(ordered[0], ordered[-1], 2))
    return float(lo), float(hi)


def _line_integral(c0: float, c1: float, lo: float, hi: float) -> float:
    """Integrate c0 + c1 x from lo to hi in exact rational arithmetic.

    Returns:
        float: The analytic integral, correctly rounded.
    """
    a, b = Fraction(lo), Fraction(hi)
    return float(Fraction(c0) * (b - a) + Fraction(c1) * (b * b - a * a) / 2)


def _oracle_integral(x: Vector, y: Vector, lo: float, hi: float) -> float:
    """Trapezoid rule of numpy over the samples inside and the ends of `numpy.interp`.

    Returns:
        float: The integral by numpy alone.
    """
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    keep = (xs > lo) & (xs < hi)
    nodes = np.concatenate(([lo], xs[keep], [hi]))
    return float(np.trapezoid(np.interp(nodes, xs, ys), nodes))


# integral


def test_the_integral_is_the_trapezoid_rule_and_exact_for_straight_lines() -> None:
    """Degree 0 and 1 on every grid equal the analytic value; curved data equal numpy's rule.

    The relative tolerance applies to an integral of at least 1 % of width times the largest
    value. Below that the positive and negative parts cancel and the rounding of the samples
    alone exceeds 1e-12 of the rest, so the same tolerance is taken of width times largest value.
    """
    kept = 0
    for degree, grid, kind, seed in itertools.product((0, 1), GRIDS, RANGES, range(60)):
        rng = np.random.default_rng([14, degree, GRIDS.index(grid), RANGES.index(kind), seed])
        x = _axis(rng, grid)
        lo, hi = _range(rng, x, kind)
        c0 = rng.uniform(-10.0, 10.0)
        c1 = rng.uniform(-3.0, 3.0) if degree else 0.0
        line = c0 + c1 * x
        analytic = _line_integral(c0, c1, lo, hi)
        size = (hi - lo) * float(np.abs(line).max())
        cancels = abs(analytic) < 0.01 * size
        kept += not cancels
        scale = size if cancels else abs(analytic)
        result = integral_over_range(x, line, lo, hi)
        assert abs(result.value - analytic) <= RTOL * scale, (degree, grid, kind, seed)
        curved = np.exp(-(((x - x.mean()) / 10.0) ** 2)) + 0.1
        expected = _oracle_integral(x, curved, lo, hi)
        value = integral_over_range(x, curved, lo, hi).value
        assert value == pytest.approx(expected, rel=RTOL, abs=0.0), (grid, kind, seed)
    assert kept > 1500


def test_an_integral_worked_out_by_hand() -> None:
    # y(0.5) = 2 and y(2) = 5: 0.5 (2 + 3) / 2 + 1 (3 + 5) / 2
    x, y = np.array([0.0, 1.0, 3.0]), np.array([1.0, 3.0, 7.0])
    result = integral_over_range(x, y, 0.5, 2.0)
    assert (result.value, result.sigma, result.n_points) == (5.25, None, 3)
    assert integral_over_range(x[::-1], y[::-1], 0.5, 2.0) == result


def test_a_parabola_gets_the_trapezoid_value_not_the_analytic_one() -> None:
    x = np.array([0.0, 1.0, 2.0])
    assert integral_over_range(x, x**2, 0.0, 2.0).value == 3.0  # analytic and Simpson: 8/3


def test_the_sigma_of_an_integral_uses_the_weights_of_the_rule() -> None:
    """The oracle weights are numpy's rule applied to each unit vector (the rule is linear)."""
    for grid, kind, seed in itertools.product(GRIDS, RANGES, range(40)):
        rng = np.random.default_rng([142, GRIDS.index(grid), RANGES.index(kind), seed])
        x = _axis(rng, grid)
        lo, hi = _range(rng, x, kind)
        y, sigma = rng.normal(size=x.size), rng.uniform(0.01, 5.0, x.size)
        weights = np.array([_oracle_integral(x, unit, lo, hi) for unit in np.eye(x.size)])
        expected = float(np.sqrt(np.sum(weights**2 * sigma**2)))
        result = integral_over_range(x, y, lo, hi, sigma=sigma)
        assert result.sigma == pytest.approx(expected, rel=RTOL, abs=0.0), (grid, kind, seed)


def test_a_sigma_worked_out_by_hand() -> None:
    # the weights from 0.5 to 2 on the axis 0, 1, 3 are 1/8, 9/8 and 1/4
    x, y = np.array([0.0, 1.0, 3.0]), np.zeros(3)
    for sigma, expected in (((8, 0, 0), 1.0), ((0, 8, 0), 9.0), ((0, 0, 8), 2.0)):
        result = integral_over_range(x, y, 0.5, 2.0, sigma=np.array(sigma, dtype=np.float64))
        assert result.sigma == expected


def test_a_range_of_no_width_has_no_integral_and_no_uncertainty() -> None:
    x = np.array([0.0, 1.0, 2.0])
    for at in (0.0, 0.5, 1.0, 2.0):
        result = integral_over_range(x, x + 1.0, at, at, sigma=x + 1.0)
        assert (result.value, result.sigma, result.n_points) == (0.0, 0.0, 0)


@given(
    steps=st.lists(st.floats(0.01, 10.0), min_size=1, max_size=20),
    cuts=st.tuples(st.floats(0.0, 1.0), st.floats(0.0, 1.0), st.floats(0.0, 1.0)),
    seed=st.integers(0, 2**32 - 1),
)
def test_neighbouring_ranges_add_up_where_they_meet_on_a_sample(
    steps: list[float], cuts: tuple[float, float, float], seed: int
) -> None:
    x = np.concatenate(([0.0], np.cumsum(steps)))
    y = np.random.default_rng(seed).uniform(1.0, 2.0, x.size)
    lo, hi = sorted(float(x[-1]) * cut for cut in cuts[:2])
    inner = x[(x >= lo) & (x <= hi)]
    assume(inner.size > 0)
    middle = float(inner[int(cuts[2] * (inner.size - 1))])
    parts = [integral_over_range(x, y, *ends).value for ends in ((lo, middle), (middle, hi))]
    whole = integral_over_range(x, y, lo, hi).value
    assert sum(parts) == pytest.approx(whole, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("step", [1, -1])
def test_a_tiny_share_of_a_sample_is_kept_on_either_axis_direction(step: int) -> None:
    """Between 1e-17 and 2e-17 the far sample weighs 1.5e-34, next to 1e-17 for the near one."""
    data = np.array([0.0, 1e17])[::step]
    for x, lo, hi in (([0.0, 1.0], 1e-17, 2e-17), ([0.0, -1.0], -2e-17, -1e-17)):
        result = integral_over_range(np.array(x)[::step], data, lo, hi, sigma=data)
        assert result.value == pytest.approx(1.5e-17, rel=1e-12, abs=0.0)
        assert result.sigma == pytest.approx(1.5e-17, rel=1e-12, abs=0.0)


def test_an_integral_that_fits_a_float_is_returned_whatever_the_parts() -> None:
    tiny, wide = np.array([0.0, 5e-324]), np.array([0.0, 4.0])
    assert integral_over_range(tiny, np.full(2, 1e308), 0.0, 5e-324).value == 5e-324 * 1e308
    opposite = integral_over_range(wide, np.array([1e308, -9e307]), 0.0, 4.0)
    assert opposite.value == pytest.approx(2e307, rel=1e-12)
    widest = np.array([-8e307, 8e307])
    assert integral_over_range(widest, np.full(2, 0.5), -8e307, 8e307).value == 8e307


# sum


def test_the_sum_equals_numpy_exactly_with_both_ends_included() -> None:
    for grid, kind, seed in itertools.product(GRIDS, RANGES, range(60)):
        rng = np.random.default_rng([143, GRIDS.index(grid), RANGES.index(kind), seed])
        x = _axis(rng, grid)
        lo, hi = _range(rng, x, kind)
        y = rng.normal(size=x.size) * 10.0 ** rng.uniform(-8.0, 8.0, x.size)
        result = sum_over_range(x, y, lo, hi)
        inside = (x >= lo) & (x <= hi)
        assert result.value == float(np.sum(y[inside])), (grid, kind, seed)
        assert result.n_points == int(inside.sum())
    x, y = np.arange(5.0), np.array([1.0, 2.0, 4.0, 8.0, 16.0])
    for lo, hi, expected in (
        (1.0, 3.0, 14.0),
        (math.nextafter(1.0, 2.0), 3.0, 12.0),
        (1.0, math.nextafter(3.0, 2.0), 6.0),
        (0.0, 4.0, 31.0),
        (2.0, 2.0, 4.0),
        (2.1, 2.9, 0.0),
    ):
        assert sum_over_range(x, y, lo, hi).value == expected


def test_the_sigma_of_a_sum_adds_in_quadrature() -> None:
    x, y = np.arange(4.0), np.ones(4)
    assert sum_over_range(x, y, 1.0, 2.0, sigma=np.array([9.0, 3.0, 4.0, 9.0])).sigma == 5.0
    assert sum_over_range(x, y, 1.0, 2.0).sigma is None


# refusals


@pytest.mark.parametrize("over_range", [integral_over_range, sum_over_range])
@pytest.mark.parametrize("step", [1, -1])
def test_a_range_outside_the_data_is_refused_never_extrapolated(
    over_range: OverRange, step: int
) -> None:
    x, y = np.array([1.0, 2.0, 4.0])[::step], np.ones(3)
    below, above = math.nextafter(1.0, 0.0), math.nextafter(4.0, 5.0)
    for lo, hi in (
        (below, 3.0),
        (2.0, above),
        (below, above),
        (-3.0, 0.0),
        (5.0, 6.0),
        (-math.inf, 3.0),
        (2.0, math.inf),
        (math.nan, 3.0),
        (2.0, math.nan),
        (3.0, 2.0),
    ):
        with pytest.raises(CoordinateError) as caught:
            over_range(x, y, lo, hi)
        assert isinstance(caught.value, SpectraFitError)
    assert over_range(x, y, 1.0, 4.0).value == 3.0  # the ends of the data are within it


@pytest.mark.parametrize("over_range", [integral_over_range, sum_over_range])
def test_unusable_samples_are_refused(
    over_range: OverRange,
) -> None:
    x, y = np.arange(5.0), np.ones(5)
    for bad in (math.nan, math.inf):
        gap = np.where(x == 2.0, bad, y)
        with pytest.raises(RangeDataError, match="values is not finite at index 2"):
            over_range(x, gap, 1.0, 3.0)
        with pytest.raises(RangeDataError, match="sigma is not finite and zero or more at index 2"):
            over_range(x, y, 1.0, 3.0, sigma=gap)
        assert over_range(x, gap, 3.0, 4.0).value == over_range(x, y, 3.0, 4.0).value
    with pytest.raises(RangeDataError, match="zero or more at index 2"):
        over_range(x, y, 1.0, 3.0, sigma=np.where(x == 2.0, -1.0, y))
    with pytest.raises(RangeDataError, match="values has shape"):
        over_range(x, y[:4], 1.0, 3.0)
    with pytest.raises(RangeDataError, match="sigma has shape"):
        over_range(x, y, 1.0, 3.0, sigma=y[:4])
    with pytest.raises(RangeDataError, match="largest float"):
        over_range(x, y * 1.7e308, 0.0, 4.0)
    with pytest.raises(RangeDataError, match="largest float"):
        over_range(x, y, 0.0, 4.0, sigma=y * 1.7e308)
    with pytest.raises(RangeDataError, match="axis is wider"):
        over_range(np.array([-1e308, 1e308]), np.ones(2), -1e308, 0.0)
    with pytest.raises(CoordinateError):
        over_range(np.array([-1e308, 1e308]), np.ones(2), -1e308, 1.1e308)
    for axis in (np.array([]), np.array([1.0]), np.array([0.0, 2.0, 1.0, 3.0, 4.0])):
        with pytest.raises(AxisError):
            over_range(axis, np.ones(axis.size), 1.0, 1.0)


# roots


def _separated_roots(rng: np.random.Generator, degree: int) -> Vector:
    """Draw uniform roots in [-5, 5] until every pair is at least 0.5 apart.

    Returns:
        Vector: The roots, ascending.
    """
    while True:
        roots = np.sort(rng.uniform(-5.0, 5.0, degree))
        if np.diff(roots).min() >= 0.5:
            return roots


def _flat(roots: tuple[PolynomialRoot, ...]) -> list[complex]:
    return [root.value for root in roots for _ in range(root.multiplicity)]


def test_separated_real_roots_agree_with_the_known_ones_and_numpy() -> None:
    """The known roots are the independent truth; `numpy.roots` is also the solver inside."""
    for degree, seed in itertools.product(range(2, 9), range(1000)):
        known = _separated_roots(np.random.default_rng([145, degree, seed]), degree)
        coefficients = np.asarray(np.poly(known), dtype=np.float64)
        found = polynomial_roots(coefficients)
        assert [root.multiplicity for root in found] == [1] * degree, (degree, seed)
        values = np.array([root.value for root in found])
        assert np.all(values.imag == 0.0), (degree, seed)
        assert np.all(np.diff(values.real) > 0.0), (degree, seed)
        oracle = np.sort(np.roots(coefficients))
        np.testing.assert_allclose(values.real, known, rtol=0.0, atol=ROOT_ATOL)
        np.testing.assert_allclose(values, oracle, rtol=0.0, atol=ROOT_ATOL)


REPEATED: tuple[dict[complex, int], ...] = (
    {1: 2},
    {0.1: 2},
    {0.1: 3, -2.3: 1},
    {2: 8},
    {1: 3, 2: 2},
    {-1.7: 4, 0.4: 2, 3.1: 2},
    {1: 5, 3: 1, 3.5: 1},
    {0: 1, 1: 1},
    {0: 3, -4.2: 2, 5: 1},
    {1j: 1, -1j: 1},
    {1j: 2, -1j: 2},
    {0.5 + 2j: 2, 0.5 - 2j: 2, -1: 3},
    {1 + 1j: 1, 1 - 1j: 1, 2: 2, -3: 1},
    {0.3 + 0.7j: 3, 0.3 - 0.7j: 3, 1.3: 1},
    {0: 2, 2j: 1, -2j: 1},
    {-3: 6, -4: 1, 1: 1},
    {5: 2, -1: 2, 1 + 0.5j: 1, 1 - 0.5j: 1, -2: 1, 0.5: 3},
)


@pytest.mark.parametrize("known", REPEATED, ids=str)
@pytest.mark.parametrize("scale", [1.0, 1e-6, 1e6])
def test_complex_and_repeated_roots_are_reported_with_multiplicity(
    known: dict[complex, int], scale: float
) -> None:
    expected = sorted(known.items(), key=lambda item: (item[0].real, item[0].imag))
    flat = [root * scale for root, count in expected for _ in range(count)]
    coefficients = np.real(np.poly(np.array(flat, dtype=np.complex128))).astype(np.float64)
    found = polynomial_roots(-2.5 * coefficients)
    assert [root.multiplicity for root in found] == [count for _, count in expected]
    for root, (value, _) in zip(found, expected, strict=True):
        assert type(root.value) is complex
        assert abs(root.value - value * scale) <= ROOT_ATOL * scale
        assert (root.value.imag == 0.0) == (complex(value).imag == 0.0)
    assert len(_flat(found)) == len(coefficients) - 1


def test_a_ring_of_simple_roots_is_kept_apart_from_the_repeated_root_at_its_centre() -> None:
    """((x - 1)^7 - 1) (x - 1)^7: the mean of the ring is the sevenfold root itself."""
    ring = 1.0 + np.exp(2j * np.pi * np.arange(7) / 7)
    coefficients = np.real(np.poly(np.concatenate((ring, np.ones(7)))))
    found = polynomial_roots([float(value) for value in np.rint(coefficients)])
    assert sorted(root.multiplicity for root in found) == [1] * 7 + [7]
    simple = np.array([root.value for root in found if root.multiplicity == 1])
    distances = np.abs(simple[:, None] - ring[None, :])
    assert distances.min(axis=0).max() < 1e-6


def test_exact_coefficients_give_exact_multiplicities() -> None:
    """Integer coefficients, multiplied out here in integers, leave nothing to a tolerance."""
    for known in ({-5: 6, -4: 4, -3: 2}, {1: 9, 2: 8, 3: 7}, {-7: 1, 0: 2, 3: 5, 4: 5}):
        coefficients = [1]
        for root in (root for root, count in known.items() for _ in range(count)):
            shifted = [*coefficients, 0]
            coefficients = [
                value - root * before
                for value, before in zip(shifted, [0, *coefficients], strict=True)
            ]
        assert all(float(value) == value for value in coefficients)
        found = polynomial_roots(coefficients)
        assert [root.multiplicity for root in found] == list(known.values())
        values = [root.value for root in found]
        assert values == pytest.approx([complex(root) for root in known], abs=ROOT_ATOL)


def test_distinct_roots_on_a_small_ring_stay_distinct() -> None:
    """(x - 1)^8 + 2^-40 has eight simple roots at the distance 1/32 from 1."""
    found = polynomial_roots([1, -8, 28, -56, 70, -56, 28, -8, 1 + 2**-40])
    assert [root.multiplicity for root in found] == [1] * 8
    distances = np.abs(np.array([root.value for root in found]) - 1.0)
    np.testing.assert_allclose(distances, 1 / 32, rtol=0.01)


@given(st.lists(st.integers(-1000, 1000), min_size=1, max_size=10).filter(any))
def test_no_root_is_ever_dropped(coefficients: list[int]) -> None:
    """The multiplicities add up to the degree and complex roots come in exact pairs."""
    degree = np.trim_zeros(np.array(coefficients), "f").size - 1
    found = polynomial_roots(coefficients)
    assert sum(root.multiplicity for root in found) == degree
    pairs = {(root.value, root.multiplicity) for root in found}
    assert pairs == {(value.conjugate(), count) for value, count in pairs}


def test_a_pair_is_one_root_only_where_the_coefficients_cannot_tell_it_apart() -> None:
    """(x - 1)^2 - d at the bound n eps (4 - d), which is just below 8 eps."""
    eps = 2.0**-52
    for shift, count in ((7.0, 1), (7.5, 1), (8.0, 2), (64.0, 2)):
        assert len(polynomial_roots([1.0, -2.0, 1.0 - shift * eps])) == count
    close = polynomial_roots([1.0, -2.0, 1.0 - 1e-12])
    assert [root.value.real for root in close] == pytest.approx([1 - 1e-6, 1 + 1e-6], abs=1e-10)


def test_polynomials_of_degree_zero_and_one_and_leading_zeros() -> None:
    assert polynomial_roots([3.0]) == ()
    assert polynomial_roots([2.0, -3.0]) == (PolynomialRoot(value=1.5 + 0j, multiplicity=1),)
    assert polynomial_roots([0.0, 0.0, 2.0, -3.0]) == polynomial_roots([2.0, -3.0])
    assert polynomial_roots([7.0, 0.0, 0.0]) == (PolynomialRoot(value=0j, multiplicity=2),)


def test_polynomials_without_defined_roots_are_refused() -> None:
    for empty in ([], [1.0, math.nan], [math.inf, 1.0]):
        with pytest.raises(PolynomialError, match="at least one coefficient"):
            polynomial_roots(empty)
    with pytest.raises(PolynomialError, match="every number is a root"):
        polynomial_roots([0.0, 0.0])


def test_extreme_scales_give_the_root_or_a_refusal() -> None:
    big = polynomial_roots([1e-300, -3e-100, 2e100])
    assert [root.value.real for root in big] == pytest.approx([1e200, 2e200], rel=1e-12)
    small = polynomial_roots([1e200, 0.0, 1e-200])
    assert [root.value for root in small] == pytest.approx([-1e-200j, 1e-200j], rel=1e-12, abs=0.0)
    graded = polynomial_roots([1.0, -1e8, 1.0])
    assert [root.value.real for root in graded] == pytest.approx([1e-8, 1e8], rel=1e-12, abs=0.0)
    for lost in ([5e-324, 1e308], [1e308, 5e-324], [1.0, 1e200, 1.0], [1.0, -1.0, 1e-300, 1e-300]):
        with pytest.raises(PolynomialError, match="orders of magnitude"):
            polynomial_roots(lost)


# Masked arrays: the mask must not be dropped without a word.

_X5 = np.arange(5.0)
_Y_MASKED = np.ma.MaskedArray(np.ones(5), mask=[False, False, True, False, False])
_SIGMA_MASKED = np.ma.MaskedArray(np.ones(5), mask=[False, False, True, False, False])


@pytest.mark.parametrize("call", [integral_over_range, sum_over_range], ids=["integral", "sum"])
@pytest.mark.parametrize(
    ("x", "y", "sigma"),
    [
        (_X5, _Y_MASKED, None),
        (np.ma.MaskedArray(_X5, mask=[False, False, True, False, False]), np.ones(5), None),
        (_X5, np.ones(5), _SIGMA_MASKED),
        (_X5, np.ma.MaskedArray(np.ones(5)), None),
        (_X5, [1.0, 1.0, _Y_MASKED[2], 1.0, 1.0], None),
        ([0.0, 1.0, np.ma.masked, 3.0, 4.0], np.ones(5), None),
        (_X5, np.ones(5), [np.ma.MaskedArray([1.0]), 1.0, 1.0, 1.0, 1.0]),
    ],
    ids=[
        "y",
        "x",
        "sigma",
        "y nothing masked yet",
        "y entry of a list",
        "x entry of a list",
        "sigma entry of a list",
    ],
)
def test_a_masked_array_in_any_argument_is_refused(
    call: OverRange,
    x: object,
    y: object,
    sigma: object,
) -> None:
    """Unmasked, the middle point counts: the integral is 3.0 and the sum 4.0 over 5 points."""
    with pytest.raises(RangeDataError, match="masked"):
        call(cast("Vector", x), cast("Vector", y), 0.0, 4.0, cast("Vector | None", sigma))


@pytest.mark.parametrize("call", [integral_over_range, sum_over_range], ids=["integral", "sum"])
def test_plain_arrays_and_the_cut_data_still_work_beside_the_masked_refusal(
    call: OverRange,
) -> None:
    """Cut of the masked point, ones over 0..4 give 4 samples and the value 4.0 by hand."""
    keep = ~np.ma.getmaskarray(_Y_MASKED)
    cut = call(_X5[keep], np.ma.getdata(_Y_MASKED)[keep], 0.0, 4.0)
    assert cut.n_points == 4
    assert cut.value == 4.0


# What a refusal tells the reader to do. The next step is the useful half of the text, so a whole
# sentence is compared: a step that is cut off or goes with another problem is a wrong answer.

_MASKED_STEP = "cut the masked points from x, y and sigma together"


@pytest.mark.parametrize("over_range", [integral_over_range, sum_over_range])
def test_a_refused_range_says_what_is_wrong_and_what_to_do(over_range: OverRange) -> None:
    x, y = np.arange(5.0), np.ones(5)
    gap, wide = np.where(x == 2.0, math.nan, y), np.array([-1e308, 1e308])
    masked = np.ma.MaskedArray(np.ones(5))
    lost = "is or contains a masked array, and its mask would be lost"
    cases: tuple[tuple[tuple[Vector, Vector, float, float, Vector | None], str, str], ...] = (
        ((masked, y, 0.0, 4.0, None), f"x {lost}", _MASKED_STEP),
        ((x, masked, 0.0, 4.0, None), f"y {lost}", _MASKED_STEP),
        ((x, y, 0.0, 4.0, masked), f"sigma {lost}", _MASKED_STEP),
        (
            (x, y, -1.0, 3.0, None),
            "the range [-1, 3] reaches outside the data [0, 4]",
            "choose a range within the data; nothing is extrapolated",
        ),
        (
            (wide, np.ones(2), -1e308, 0.0, None),
            "the axis is wider than the largest float",
            "scale the axis down, for example to a larger unit",
        ),
        (
            (x, y[:4], 0.0, 4.0, None),
            "values has shape (4,), the axis (5,)",
            "pass one entry per axis point",
        ),
        (
            (x, gap, 1.0, 3.0, None),
            "values is not finite at index 2, inside the range",
            "choose another range, or drop the point from the data",
        ),
        (
            (x, y * 1.7e308, 0.0, 4.0, None),
            "the result over the range exceeds the largest float",
            "scale the values down, for example to a larger unit",
        ),
    )
    for (axis, values, lo, hi, sigma), problem, step in cases:
        with pytest.raises(SpectraFitError) as caught:
            over_range(axis, values, lo, hi, sigma)
        assert (caught.value.problem, caught.value.next_step) == (problem, step)


def test_a_range_too_narrow_to_halve_keeps_its_integral_around_zero() -> None:
    """Half the smallest float is 0, so the weights are kept as shares of the width of the range."""
    tiny = 5e-324
    x, y = np.array([-tiny, 0.0, tiny]), np.full(3, 1e308)
    result = integral_over_range(x, y, -tiny, tiny, sigma=np.array([0.0, 1e308, 0.0]))
    assert result.value == pytest.approx(2 * (tiny * 1e308), rel=1e-12, abs=0.0)
    assert result.sigma == pytest.approx(tiny * 1e308, rel=1e-12, abs=0.0)


def test_an_overflow_inside_the_sum_is_refused_without_a_numpy_warning() -> None:
    """Numpy adds eight values in halves: plus infinity and minus infinity meet."""
    x, y = np.arange(16.0), np.repeat([1.7e308, -1.7e308], 4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RangeDataError, match="exceeds the largest float"):
            sum_over_range(x, np.tile(y, 2), 0.0, 15.0)


def test_refused_polynomials_say_what_is_wrong_and_what_to_do() -> None:
    """The third one is (2^-530 x + 2^500)^2, whose root -2^1030 is no float."""
    overflow = [2.0**-1060, 2.0**-29, 2.0**1000]
    lost = "the roots span more orders of magnitude than floats can resolve"
    rescale = "rescale the variable, or divide out the largest roots first"
    for coefficients, problem, step in (
        (
            [],
            "a polynomial needs at least one coefficient, and every one finite",
            "pass the coefficients, highest power first",
        ),
        (
            [0.0, 0.0],
            "every coefficient is zero, so every number is a root",
            "pass a polynomial with a coefficient other than zero",
        ),
        (overflow, lost, rescale),
        ([5e-324, 1e308], lost, rescale),
    ):
        with pytest.raises(PolynomialError) as caught:
            polynomial_roots(coefficients)
        assert (caught.value.problem, caught.value.next_step) == (problem, step)


def test_an_exact_coefficient_is_refused_where_a_float_would_lose_it() -> None:
    """2^-1074 is the smallest float; half of it rounds to 0, and 2^1024 has no float."""
    kept = [Fraction(1), Fraction(0), Fraction(1, 2**1074)]
    assert _as_floats(kept) == [1.0, 0.0, 5e-324]
    for lost in (Fraction(1, 2**1075), Fraction(-1, 2**1080), Fraction(2**1024)):
        with pytest.raises(PolynomialError) as caught:
            _as_floats([Fraction(1), lost])
        assert caught.value.problem.startswith("the roots span more orders of magnitude")
        assert caught.value.next_step.startswith("rescale the variable")


# The exact arithmetic below the multiplicities, by the definitions of the operations.

_EXACT = st.lists(st.integers(-9, 9).map(Fraction), min_size=1, max_size=6)


def _value(exact: list[Fraction], at: int) -> Fraction:
    """Evaluate a polynomial, highest power first.

    Returns:
        Fraction: Its value; 0 for the empty polynomial.
    """
    total = Fraction(0)
    for coefficient in exact:
        total = total * at + coefficient
    return total


@given(_EXACT, _EXACT)
def test_exact_difference_and_division_hold_at_every_point(
    first: list[Fraction], second: list[Fraction]
) -> None:
    """Degree 5 at most, so eleven points settle each identity."""
    points = range(-5, 6)
    gap = _difference(first, second)
    assert all(_value(gap, at) == _value(first, at) - _value(second, at) for at in points)
    assert not gap or gap[0]
    assume(second[0] != 0)
    quotient, rest = _divided(first, second)
    assert len(rest) < len(second)
    assert all(
        _value(quotient, at) * _value(second, at) + _value(rest, at) == _value(first, at)
        for at in points
    )


def test_the_common_divisor_starts_with_one() -> None:
    """3 (x + 1) (x - 2) and 2 (x + 2) (x - 2) share x - 2; every polynomial divides zero."""
    double = [Fraction(value) for value in (3, -3, -6)]
    single = [Fraction(value) for value in (2, 0, -8)]
    assert _common_divisor(double, single) == [1, -2]
    assert _common_divisor(double, []) == [1, -1, -2]
    assert _common_divisor(double, [Fraction(5)]) == [1]


def test_the_scaled_polynomial_is_monic_and_at_most_one() -> None:
    """The power of two is the smallest that does it, so the largest term stays above 1/2^n."""
    for values, scaled, exponent in (
        ([1.0, -0.9], [1.0, -0.9], 0),
        ([3.0, 12.0, 24.0], [1.0, 1.0, 0.5], 2),
        ([0.75, 0.75], [1.0, 1.0], 0),
        ([3.0], [1.0], 0),
    ):
        assert _scaled(values) == (pytest.approx(scaled, rel=1e-15), exponent)


def test_a_zero_part_of_a_root_is_a_positive_zero() -> None:
    root = _unscaled(complex(1.5, -0.0), 1)
    assert (root.real, math.copysign(1.0, root.imag)) == (3.0, 1.0)
    root = _unscaled(complex(-0.0, 1.5), 1)
    assert (root.imag, math.copysign(1.0, root.real)) == (3.0, 1.0)


def test_the_taylor_expansion_equals_the_derivatives_by_hand() -> None:
    """2x^3 - 3x^2 + 5: values, slopes and half curvatures; the sizes are of 2x^3 + 3x^2 + 5."""
    cubic = [2.0, -3.0, 0.0, 5.0]
    assert _taylor(cubic, 2 + 0j, 2) == ([9.0, 12.0, 9.0], [33.0, 36.0, 15.0])
    assert _taylor(cubic, -2 + 0j, 2) == ([-23.0, 36.0, -15.0], [33.0, 36.0, 15.0])
    assert _taylor(cubic, 1j, 3) == ([8 - 2j, -6 - 6j, -3 + 6j, 2.0], [10.0, 12.0, 9.0, 2.0])


def test_a_centre_without_curvature_stays_where_it_is() -> None:
    """x^3 - x has no curvature at 0, the mean of its roots -1 and 1: Newton has no step there."""
    assert _refined_centre([1.0, 0.0, -1.0, 0.0], np.array([-1.0, 1.0], np.complex128)) == 0j


def test_a_double_root_at_zero_is_repeated_although_every_term_is_zero() -> None:
    assert _is_repeated([1.0, 0.0, 0.0], 0j, 2)
    assert not _is_repeated([1.0, 0.0, -1e-30], 0j, 2)


def test_a_group_is_one_root_only_if_no_other_root_is_as_near() -> None:
    """(x - 1)^2 (x - 1 - h): with a third root as far from 1 as the members they are told apart."""
    h = 2.0**-10
    cubic = [1.0, -(3.0 + h), 3.0 + 2.0 * h, -(1.0 + h)]
    members = np.array([1.0 - h, 1.0 + h], np.complex128)
    for other, found in (
        (1.0 + h, [(1 - h + 0j, 1), (1 + h + 0j, 1)]),
        (1.0 + 2 * h, [(1 + 0j, 2)]),
    ):
        assert _grouped(cubic, members, np.array([other], np.complex128)) == found


@pytest.mark.parametrize("step", [1, -1], ids=["ring first", "centre first"])
def test_a_ring_never_takes_the_repeated_root_at_its_centre(step: int) -> None:
    """The ring of the test above, before its factors are taken apart, from either side."""
    ring = 1.0 + np.exp(2j * np.pi * np.arange(7) / 7)
    coefficients = np.rint(np.real(np.poly(np.concatenate((ring, np.ones(7)))))).tolist()
    members = np.concatenate((ring, np.ones(7)))[::step]
    found = _grouped(coefficients, members, np.empty(0, np.complex128))
    assert sorted(count for _, count in found) == [1] * 7 + [7]
    assert [centre for centre, count in found if count == 7] == pytest.approx([1.0], abs=1e-12)
