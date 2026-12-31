"""The noise estimate behind the seeding thresholds.

The oracle is the known scatter of synthetic data: white noise of a chosen SD, with and without a
smooth peak added, and scipy's normal-scaled MAD of the same differences. Both scale by the exact
normal constant, so they agree to rounding (``rel=1e-12``). From five finite points
on, the estimate is the MAD of the third differences, which a quadratic does not move;
below five it is the MAD of the first differences. The tests pin the contract of the seeding module
around it: finite points only, typed result, refusal of data without a noise floor.
"""

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from scipy.stats import median_abs_deviation

from spectrafit.fitting.seed import NoiseEstimate, SeedError, _ratio_reads_white, estimate_noise

SIGMA = 2.5
N_WHITE = 10_000


def white(seed: int, n: int = N_WHITE) -> np.ndarray:
    """Draw white Gaussian noise of SD `SIGMA`.

    Args:
        seed (int): Seed of the generator.
        n (int): Number of points.

    Returns:
        np.ndarray: The noise.
    """
    return np.random.default_rng(seed).normal(0.0, SIGMA, n)


def test_white_noise_is_estimated_within_three_percent() -> None:
    estimate = estimate_noise(white(11))
    assert estimate.sigma == pytest.approx(SIGMA, rel=0.03)
    assert estimate.n_used == N_WHITE
    assert estimate.method == "mad_third_difference"


def test_a_smooth_peak_moves_the_estimate_by_less_than_ten_percent() -> None:
    x = np.linspace(-5.0, 5.0, N_WHITE)
    signal = 400.0 * np.exp(-0.5 * (x / 0.8) ** 2)
    estimate = estimate_noise(white(12) + signal)
    assert estimate.sigma == pytest.approx(SIGMA, rel=0.10)


def test_only_finite_points_count() -> None:
    values = white(13, 500)
    holed = values.copy()
    holed[[10, 200, 201]] = np.nan
    holed[300] = np.inf
    estimate = estimate_noise(holed)
    assert estimate.n_used == 496
    assert estimate.sigma == pytest.approx(
        estimate_noise(np.delete(values, [10, 200, 201, 300])).sigma
    )


def test_a_sequence_is_accepted_like_an_array() -> None:
    values = white(14, 300)
    assert estimate_noise(tuple(values.tolist())) == estimate_noise(values)


def test_the_estimate_is_a_frozen_typed_model() -> None:
    estimate = estimate_noise(white(15, 100))
    with pytest.raises(ValidationError):
        estimate.sigma = 1.0  # ty: ignore[invalid-assignment]  # a frozen model refuses the write
    with pytest.raises(ValidationError):
        NoiseEstimate(sigma=-1.0, n_used=3, method="mad_first_difference")
    with pytest.raises(ValidationError):
        NoiseEstimate.model_validate({"sigma": 1.0, "n_used": 3, "method": "other"})


@pytest.mark.parametrize("n_finite", [0, 1, 2])
def test_fewer_than_three_finite_points_is_refused_with_a_next_step(n_finite: int) -> None:
    values = np.full(6, np.nan)
    values[:n_finite] = [1.0, 2.0][:n_finite]
    with pytest.raises(SeedError) as caught:
        estimate_noise(values)
    assert caught.value.problem.startswith(f"{n_finite} finite points are too few")
    assert caught.value.next_step


def test_data_without_point_to_point_scatter_are_refused() -> None:
    with pytest.raises(SeedError) as caught:
        estimate_noise(np.full(50, 3.0))
    assert "zero" in caught.value.problem
    assert caught.value.next_step


@given(
    scale=st.floats(min_value=1e-3, max_value=1e3),
    shift=st.floats(min_value=-1e3, max_value=1e3),
)
@settings(max_examples=40, deadline=None)
def test_the_estimate_scales_with_the_data_and_ignores_a_constant_level(
    scale: float, shift: float
) -> None:
    values = white(16, 400)
    base = estimate_noise(values).sigma
    assert estimate_noise(scale * values + shift).sigma == pytest.approx(scale * base, rel=1e-6)


def test_values_that_are_not_one_dimensional_are_refused() -> None:
    with pytest.raises(SeedError) as caught:
        estimate_noise(np.zeros((4, 4)))
    assert caught.value.next_step


def test_five_points_or_more_use_the_mad_of_the_third_differences() -> None:
    values = white(17, 600)
    oracle = median_abs_deviation(np.diff(values, n=3), scale="normal") / math.sqrt(20.0)
    estimate = estimate_noise(values)
    assert estimate.method == "mad_third_difference"
    assert estimate.sigma == pytest.approx(oracle, rel=1e-12)


@pytest.mark.parametrize(
    ("n_finite", "order", "method"),
    [
        (3, 1, "mad_first_difference"),
        (4, 1, "mad_first_difference"),
        (5, 3, "mad_third_difference"),
        (6, 3, "mad_third_difference"),
    ],
)
def test_the_difference_order_switches_at_five_finite_points(
    n_finite: int, order: int, method: str
) -> None:
    values = white(18, n_finite)
    steps = np.diff(values, n=order)
    oracle = median_abs_deviation(steps, scale="normal") / math.sqrt(math.comb(2 * order, order))
    estimate = estimate_noise(np.concatenate([values, [np.nan]]))
    assert (estimate.method, estimate.n_used) == (method, n_finite)
    assert estimate.sigma == pytest.approx(oracle, rel=1e-12)


@given(
    c1=st.floats(min_value=-50.0, max_value=50.0),
    c2=st.floats(min_value=-50.0, max_value=50.0),
)
@settings(max_examples=40, deadline=None)
def test_a_quadratic_added_to_the_values_leaves_the_estimate_unchanged(
    c1: float, c2: float
) -> None:
    """The third difference of a polynomial of degree two is zero: slow structure is ignored."""
    values = white(19, 400)
    u = np.linspace(-1.0, 1.0, values.size)
    base = estimate_noise(values).sigma
    moved = estimate_noise(values + c1 * u + c2 * u**2).sigma
    assert moved == pytest.approx(base, rel=1e-6)


def test_noise_free_values_fall_back_to_the_first_differences() -> None:
    """A noise-free peak's third differences are rounding; its first differences are not."""
    x = np.linspace(0.0, 100.0, 1001)
    values = 5.0 + 80.0 * np.exp(-0.5 * ((x - 30.0) / 3.0) ** 2)
    oracle = median_abs_deviation(np.diff(values), scale="normal") / math.sqrt(2.0)
    estimate = estimate_noise(values)
    assert estimate.method == "mad_first_difference"
    assert estimate.sigma == pytest.approx(oracle, rel=1e-12)


def test_values_near_the_float_limit_fall_back_to_the_first_differences() -> None:
    """A third difference of values near 1e308 overflows; the first differences do not."""
    values = 1e307 * np.resize([-3.0, 3.0, -3.0, 3.0, -2.0], 15)
    estimate = estimate_noise(values)
    oracle = median_abs_deviation(np.diff(values), scale="normal") / math.sqrt(2.0)
    assert estimate.method == "mad_first_difference"
    assert estimate.sigma == pytest.approx(oracle, rel=1e-12)


def correlated(seed: int, n: int) -> np.ndarray:
    """Give white noise summed over two neighbouring points: each point shares half its noise.

    Args:
        seed (int): Seed of the generator.
        n (int): Number of points.

    Returns:
        np.ndarray: The noise.
    """
    draws = white(seed, n + 1)
    return draws[:-1] + draws[1:]


def first_difference_oracle(values: np.ndarray) -> float:
    """Give scipy's normal-scaled MAD of the first differences over the square root of 2.

    Args:
        values (np.ndarray): Finite values.

    Returns:
        float: The oracle.
    """
    return float(median_abs_deviation(np.diff(values), scale="normal") / math.sqrt(2.0))


def third_difference_oracle(values: np.ndarray) -> float:
    """Give scipy's normal-scaled MAD of the third differences over the square root of 20.

    Args:
        values (np.ndarray): Finite values.

    Returns:
        float: The oracle.
    """
    return float(median_abs_deviation(np.diff(values, n=3), scale="normal") / math.sqrt(20.0))


@pytest.mark.parametrize(
    ("row", "values", "method"),
    [
        ("4 points", white(18, 4), "mad_first_difference"),
        ("overflow", 1e307 * np.resize([-3.0, 3.0, -3.0, 3.0, -2.0], 15), "mad_first_difference"),
        (
            "noise-free, seen by the check",
            80.0 * np.exp(-0.5 * ((np.linspace(0.0, 100.0, 1001) - 30.0) / 3.0) ** 2),
            "mad_first_difference",
        ),
        ("19 correlated, no check", correlated(20, 19), "mad_third_difference"),
        ("20 correlated", correlated(20, 20), "mad_first_difference"),
        ("20 white", white(23, 20), "mad_third_difference"),
        ("10000 white", white(11), "mad_third_difference"),
        ("10000 correlated", correlated(11, N_WHITE), "mad_first_difference"),
    ],
)
def test_the_decision_table_of_the_difference_order(
    row: str, values: np.ndarray, method: str
) -> None:
    """Which differences the estimate reads, one row per reachable combination.

    | finite points | third differences | whiteness check (20 points on)  | method |
    |---------------|-------------------|---------------------------------|--------|
    | 3 or 4        | not taken         | not run                         | first  |
    | 5 or more     | overflow          | not run                         | first  |
    | 5 or more     | rounding only     | not run                         | first  |
    | 5 to 19       | spread            | not run                         | third  |
    | 20 or more    | spread            | lag 2, 3 or 4 reads > 1.6 times | first  |
    | 20 or more    | spread            | lags 2 to 4 read <= 1.6 times   | third  |

    The third row is `test_noise_free_values_fall_back_to_the_first_differences`. Without an offset
    the rounding of noise-free values has a spread, and the whiteness check sends them to the
    first differences instead.

    There is no row for a check on fewer than 20 points: each of the four phases of lag 4 needs the
    five points of two third differences.
    """
    estimate = estimate_noise(values)
    oracle = (
        first_difference_oracle(values)
        if method == "mad_first_difference"
        else third_difference_oracle(values)
    )
    assert (row, estimate.method) == (row, method)
    assert estimate.sigma == pytest.approx(oracle, rel=1e-12)


def test_noise_shared_between_neighbours_is_read_by_the_first_differences() -> None:
    """Noise summed over two neighbours has the SD ``sqrt(2) * SIGMA``.

    Its first differences read ``SIGMA`` (0.71 of the SD), its third differences ``SIGMA / 2``
    (0.35); the estimate is the higher one.
    """
    estimate = estimate_noise(correlated(12, N_WHITE))
    assert estimate.sigma == pytest.approx(SIGMA, rel=0.03)


@pytest.mark.parametrize(
    ("ratio", "white_reading"),
    [
        (math.nextafter(1.6, 0.0), True),
        (1.6, True),
        (math.nextafter(1.6, 2.0), False),
        (math.nan, False),
        (math.inf, False),
    ],
    ids=["just below", "at the limit", "just above", "nan", "inf"],
)
def test_the_whiteness_limit_is_1_6_inclusive(ratio: float, *, white_reading: bool) -> None:
    """Third differences at lag 2, 3 or 4 reading over 1.6 times lag 1 mean correlated noise."""
    assert _ratio_reads_white(ratio) is white_reading
