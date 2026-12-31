"""The residual vector and the runs test the residual lenses share."""

import functools
import itertools
import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy import stats
from tests.oracle.engine_scipy import ScipyEngine, gaussian, linear

from spectrafit.assess.lenses import (
    NoScaleError,
    ResidualError,
    TooFewPointsError,
    residual_vector,
    runs_test,
)
from spectrafit.fitting import FitData, FitRequest, fit_spectrum
from spectrafit.fitting.types import FitResult
from spectrafit.model.components import (
    FitModel,
    GaussianPeak,
    LinearBackground,
    ParameterSpec,
    qualified,
)

SEED = 20261123
NOISE = 0.4
PEAK = GaussianPeak(
    id="g",
    amplitude=ParameterSpec(value=30.0, min=0.0),
    center=ParameterSpec(value=4.8, min=3.0, max=7.0),
    sigma=ParameterSpec(value=0.9, min=0.05),
)
LINE = LinearBackground(id="bg", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=1.0))
MODEL = FitModel(components=(PEAK, LINE))


def _data(*, sigma: bool, masked: tuple[int, ...] = (), reverse: bool = False) -> FitData:
    """Build a seeded Gaussian on a line; a masked point gets NaN for y and sigma.

    Returns:
        FitData: 61 points, in reversed order when asked.
    """
    x = np.linspace(0.0, 10.0, 61)
    y = 40.0 * np.exp(-0.5 * ((x - 5.0) / 0.8) ** 2) + 0.3 * x + 2.0
    y = y + np.random.default_rng(SEED).normal(0.0, NOISE, x.size)
    s = np.full(x.size, NOISE)
    y[list(masked)] = np.nan
    s[list(masked)] = np.nan
    if reverse:
        x, y, s = x[::-1], y[::-1], s[::-1]
        masked = tuple(sorted(x.size - 1 - i for i in masked))
    return FitData(
        x=tuple(float(v) for v in x),
        y=tuple(float(v) for v in y),
        sigma=tuple(float(v) for v in s) if sigma else None,
        masked=masked,
        axis_unit="1",
        value_unit="1",
    )


@functools.cache
def _fit(*, sigma: bool, masked: tuple[int, ...] = (), reverse: bool = False) -> FitResult:
    return fit_spectrum(
        FitRequest(model=MODEL, data=_data(sigma=sigma, masked=masked, reverse=reverse))
    )


def _closed_form(result: FitResult) -> np.ndarray:
    """Evaluate the model at every x with the numpy line shapes, not with any engine.

    Returns:
        np.ndarray: The model values.
    """
    v = {p.name: p.value for p in result.outcome.parameters}
    x = np.asarray(result.request.data.x)
    shape = (v[qualified(PEAK, name)] for name in ("amplitude", "center", "sigma"))
    peak = gaussian(x, *shape)
    return peak + linear(x, v[qualified(LINE, "slope")], v[qualified(LINE, "intercept")])


def test_residuals_are_data_minus_the_closed_form_model_at_unmasked_points_in_x_order() -> None:
    result = _fit(sigma=True, masked=(7, 30), reverse=True)
    vector = residual_vector(result)
    data = result.request.data
    model = _closed_form(result)
    kept = [i for i in np.argsort(np.asarray(data.x), kind="stable") if i not in data.masked]
    assert vector.indices == tuple(kept)
    assert list(vector.x) == sorted(vector.x)
    expected = np.asarray(data.y)[kept] - model[kept]
    np.testing.assert_allclose(vector.raw, expected, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(vector.values, expected / NOISE, rtol=1e-9, atol=1e-9)
    assert vector.normalised == "sigma"
    assert vector.rms is None


def test_weighted_residual_sum_of_squares_is_the_engines_chi2() -> None:
    result = _fit(sigma=True, masked=(7, 30))
    vector = residual_vector(result)
    assert float(np.sum(vector.array() ** 2)) == pytest.approx(result.outcome.rss, rel=1e-9)
    assert vector.n == 59


def test_unweighted_residuals_are_labelled_by_rms_and_have_unit_mean_square() -> None:
    result = _fit(sigma=False)
    vector = residual_vector(result)
    raw = np.asarray(vector.raw)
    assert vector.normalised == "by_rms"
    assert vector.rms == pytest.approx(math.sqrt(float(np.mean(raw**2))), rel=1e-12)
    assert float(np.mean(vector.array() ** 2)) == pytest.approx(1.0, rel=1e-12)


@functools.cache
def _offset_fit_without_sigma() -> FitResult:
    """Fit a lone Gaussian to a peak sitting on a constant offset, so the residual mean is not 0.

    The model has no background term, so the least-squares residuals keep the offset and
    their mean is far from zero: the standard deviation then differs from the root mean square.

    Returns:
        FitResult: An unweighted fit of 61 points.
    """
    x = np.linspace(0.0, 10.0, 61)
    y = 40.0 * np.exp(-0.5 * ((x - 5.0) / 0.8) ** 2) + 6.0
    y = y + np.random.default_rng(SEED).normal(0.0, NOISE, x.size)
    data = FitData(
        x=tuple(float(v) for v in x), y=tuple(float(v) for v in y), axis_unit="1", value_unit="1"
    )
    return fit_spectrum(FitRequest(model=FitModel(components=(PEAK,)), data=data))


def test_by_rms_normalises_with_the_root_mean_square_not_the_standard_deviation() -> None:
    vector = residual_vector(_offset_fit_without_sigma())
    raw = np.asarray(vector.raw)
    rms = math.sqrt(float(np.mean(raw**2)))
    assert float(np.std(raw)) < 0.9 * rms
    assert vector.normalised == "by_rms"
    assert vector.rms == pytest.approx(rms, rel=1e-12)
    assert float(np.mean(vector.array() ** 2)) == pytest.approx(1.0, rel=1e-12)
    np.testing.assert_allclose(vector.array(), raw / rms, rtol=1e-12, atol=1e-12)


def test_an_injected_engine_gives_the_same_residuals() -> None:
    result = _fit(sigma=True)
    core = residual_vector(result)
    oracle = residual_vector(result, engine=ScipyEngine())
    np.testing.assert_allclose(core.raw, oracle.raw, rtol=1e-9, atol=1e-9)


def test_the_stored_result_is_not_changed() -> None:
    result = _fit(sigma=True)
    before = result.model_dump_json()
    residual_vector(result)
    assert result.model_dump_json() == before


def test_too_few_unmasked_points_are_refused() -> None:
    result = _fit(sigma=True)
    data = result.request.data
    sparse = data.model_copy(update={"masked": tuple(range(2, len(data.x)))})
    request = result.request.model_copy(update={"data": sparse})
    with pytest.raises(TooFewPointsError, match="unmasked"):
        residual_vector(result.model_copy(update={"request": request}))


def test_exact_residuals_without_sigma_are_refused() -> None:
    result = _fit(sigma=False)
    model = _closed_form(result)
    exact = result.request.data.model_copy(update={"y": tuple(float(v) for v in model)})
    request = result.request.model_copy(update={"data": exact})
    with pytest.raises(NoScaleError, match="no scale"):
        residual_vector(result.model_copy(update={"request": request}), engine=ScipyEngine())


def _runs_oracle(values: list[float]) -> tuple[int, float]:
    """Count runs with itertools and take the normal tail from scipy.

    Returns:
        tuple[int, float]: The run count and the two-sided p-value.
    """
    signs = [v > 0 for v in values if v != 0.0]
    runs = sum(1 for _ in itertools.groupby(signs))
    n1, n2 = signs.count(True), signs.count(False)
    n = n1 + n2
    mean = 2 * n1 * n2 / n + 1
    var = 2 * n1 * n2 * (2 * n1 * n2 - n) / (n**2 * (n - 1))
    z = (runs - mean) / math.sqrt(var) if var > 0 else 0.0
    return runs, float(2 * stats.norm.sf(abs(z)))


def test_runs_test_matches_an_independent_count_and_scipys_normal_tail() -> None:
    values = np.random.default_rng(SEED).normal(size=200)
    result = runs_test(values)
    runs, p = _runs_oracle(list(values))
    assert result.runs == runs
    assert result.p_value == pytest.approx(p, rel=1e-9)


def test_runs_test_finds_too_few_runs_in_a_correlated_sequence() -> None:
    values = np.repeat(np.random.default_rng(SEED).normal(size=40), 5)
    result = runs_test(values)
    assert result.z < -5.0
    assert result.p_value < 1e-6


_SEQUENCE = st.lists(
    st.builds(
        lambda magnitude, negative: -magnitude if negative else magnitude,
        st.floats(min_value=1e-6, max_value=1e6),
        st.booleans(),
    ),
    min_size=3,
    max_size=80,
).filter(lambda v: any(x > 0 for x in v) and any(x < 0 for x in v))


@given(_SEQUENCE, st.floats(min_value=1e-3, max_value=1e3))
def test_runs_test_ignores_scale_and_sign_flip(values: list[float], scale: float) -> None:
    base = runs_test(values)
    scaled = runs_test([v * scale for v in values])
    flipped = runs_test([-v for v in values])
    assert (scaled.runs, scaled.z) == (base.runs, base.z)
    assert flipped.runs == base.runs
    assert flipped.z == pytest.approx(base.z, rel=1e-12, abs=1e-12)
    runs, p = _runs_oracle(values)
    assert base.runs == runs
    assert base.p_value == pytest.approx(p, rel=1e-9, abs=1e-15)


def test_runs_test_needs_both_signs() -> None:
    with pytest.raises(ResidualError, match="both signs"):
        runs_test([1.0, 2.0, 0.0, 3.0])


def test_two_values_of_opposite_sign_say_nothing_about_order() -> None:
    """One of each sign always has two runs: the count has no spread, so z is 0 and p is 1."""
    result = runs_test([1.0, -1.0])
    assert (result.n_positive, result.n_negative, result.runs) == (1, 1, 2)
    assert (result.expected, result.z, result.p_value) == (2.0, 0.0, 1.0)


def test_exact_zeros_are_left_out_and_ones_are_not() -> None:
    """Without the zeros: + + - - +, three runs; 2 * 3 * 2 / 5 + 1 = 3.4 are expected."""
    result = runs_test([1.0, 0.0, 1.0, -1.0, 0.0, -2.0, 1.0, 0.0])
    assert (result.n_positive, result.n_negative, result.runs) == (3, 2, 3)
    assert result.expected == pytest.approx(3.4, rel=1e-15)
    assert result.z == pytest.approx(-0.4 / math.sqrt(12.0 * 7.0 / 100.0), rel=1e-12)


def test_whole_numbers_of_any_size_have_a_sign() -> None:
    """2^70 has no numpy integer; as a float it is a residual like any other."""
    result = runs_test([2**70, -(2**70), 3, -1])
    assert (result.n_positive, result.n_negative, result.runs) == (2, 2, 4)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_a_residual_that_is_not_finite_is_refused(bad: float) -> None:
    with pytest.raises(ResidualError) as caught:
        runs_test([1.0, bad, -1.0])
    assert caught.value.problem == "the sequence has a value that is not finite"
    assert caught.value.next_step == "pass finite residuals"


def test_one_sign_only_is_refused_with_the_counts() -> None:
    with pytest.raises(ResidualError) as caught:
        runs_test([1.0, 0.0, 2.0])
    assert caught.value.problem == "the sequence has 2 positive and 0 negative values"
    assert caught.value.next_step == "a runs test needs values of both signs"
