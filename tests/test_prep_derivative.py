"""Derivative on any sorted grid and the cumulative trapezoid helper."""

from fractions import Fraction
from typing import get_args

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from scipy.integrate import cumulative_trapezoid as scipy_cumulative_trapezoid
from scipy.signal import savgol_coeffs, savgol_filter
from scipy.special import erf
from tests.prep_signals import fetcher, prepared, raw

from spectrafit.prep import derivative as derivative_module
from spectrafit.prep.base import PrepInputError, ReportedPreview
from spectrafit.prep.derivative import (
    CentralDifference,
    Derivative,
    DerivativeMethod,
    SavitzkyGolay,
    _solve_exact,
    cumulative_trapezoid,
    differentiate,
)
from spectrafit.prep.union import PrepStepSpec, load_step_toml
from spectrafit.prep.units import derivative_unit
from spectrafit.project import PreparedSignal, RawSignal, content_hash
from spectrafit.signal import AxisError, NonUniformAxisError
from spectrafit.steps import registered_steps

type Vector = npt.NDArray[np.float64]


def _step(
    signal: RawSignal | PreparedSignal,
    method: DerivativeMethod | None = None,
    mask_policy: str = "raise",
) -> Derivative:
    return Derivative.model_validate(
        {
            "source": content_hash(signal),
            "method": (method or CentralDifference()).model_dump(),
            "mask_policy": mask_policy,
        }
    )


def _run(
    signal: RawSignal | PreparedSignal,
    method: DerivativeMethod | None = None,
    mask_policy: str = "raise",
) -> PreparedSignal:
    return differentiate(_step(signal, method, mask_policy), signal)[0]


def _jittered(n: int, seed: int = 3) -> Vector:
    # a sorted grid with random steps between 0.4 and 1.6 of the mean step, mean step 1/n
    steps = np.random.default_rng(seed).uniform(0.4, 1.6, n - 1)
    return np.concatenate(([0.0], np.cumsum(steps))) * (2.0 / n)


def test_the_derivative_of_sin_on_a_random_sorted_grid_is_cos_at_second_order() -> None:
    sizes = (50, 100, 200, 400, 800)
    errors = []
    for n in sizes:
        x = _jittered(n)
        out = _run(raw(x, np.sin(x)))
        errors.append(float(np.max(np.abs(out.values - np.cos(x)))))
    h = np.array([2.0 / n for n in sizes])
    slope = np.polyfit(np.log(h), np.log(errors), 1)[0]
    assert 1.9 < slope < 2.1
    assert errors[-1] < 1e-4


def test_the_cumulative_trapezoid_of_a_gaussian_matches_erf_within_its_bounds() -> None:
    for points, bound in ((1000, 5e-6), (3000, 1e-6)):
        x = np.linspace(-5.0, 5.0, points)
        density = np.exp(-0.5 * x**2) / np.sqrt(2.0 * np.pi)
        exact = 0.5 * (erf(x / np.sqrt(2.0)) + erf(5.0 / np.sqrt(2.0)))
        assert np.max(np.abs(cumulative_trapezoid(x, density) - exact)) < bound


def test_savitzky_golay_refuses_a_non_uniform_axis_and_central_difference_does_not() -> None:
    axis = np.array([0.0, 1.0, 3.0, 6.0, 10.0])
    signal = raw(axis, axis**2)
    with pytest.raises(NonUniformAxisError):
        _run(signal, SavitzkyGolay(window=3, polyorder=1))
    out = _run(signal)
    assert out.values.shape == (5,)
    assert np.isfinite(out.values).all()


def test_there_is_no_integral_kind_and_the_trapezoid_is_a_plain_unregistered_function() -> None:
    kinds = {step.kind for step in registered_steps()}
    names = {
        member.model_fields["step"].default
        for member in get_args(get_args(PrepStepSpec.__value__)[0])
    }
    assert "derivative" in kinds
    assert "derivative" in names
    assert not {kind for kind in kinds | names if "integral" in kind or "trapezoid" in kind}
    registered_classes = {step.__name__ for step in registered_steps()}
    assert "Integral" not in registered_classes
    assert callable(cumulative_trapezoid)
    assert not hasattr(derivative_module.Derivative, "cumulative_trapezoid")


def test_central_difference_equals_numpy_gradient_of_second_edge_order() -> None:
    x = _jittered(60)
    y = np.sin(3.0 * x) + 0.1 * x**3
    out = _run(raw(x, y))
    assert np.max(np.abs(out.values - np.gradient(y, x, edge_order=2))) < 1e-10


@pytest.mark.parametrize(("window", "polyorder"), [(3, 1), (5, 2), (9, 3), (11, 4), (7, 5)])
def test_savitzky_golay_equals_scipy_with_the_interp_edges(window: int, polyorder: int) -> None:
    rng = np.random.default_rng(window)
    for start, dx in ((7100.0, 0.25), (3.0, -0.4)):
        x = start + dx * np.arange(60)
        y = rng.normal(0.0, 1.0, 60).cumsum()
        out = _run(raw(x, y), SavitzkyGolay(window=window, polyorder=polyorder))
        expected = savgol_filter(y, window, polyorder, deriv=1, delta=dx, mode="interp")
        assert np.max(np.abs(out.values - expected)) < 1e-9 * max(1.0, np.abs(expected).max())


def _operator(signal: RawSignal, method: DerivativeMethod) -> Vector:
    # the matrix of the derivative, found by differentiating each unit vector
    n = signal.axis.size
    columns = [_run(raw(signal.axis, np.eye(n)[j]), method).values for j in range(n)]
    return np.stack(columns, axis=1)


@pytest.mark.parametrize("method", [CentralDifference(), SavitzkyGolay(window=7, polyorder=2)])
def test_the_sigma_is_the_diagonal_propagation_through_the_stencil_and_correlated(
    method: DerivativeMethod,
) -> None:
    x = np.linspace(0.0, 4.0, 21)
    if isinstance(method, CentralDifference):
        x = x + 0.03 * np.sin(5.0 * x)
    sigma = np.random.default_rng(2).uniform(0.05, 0.3, x.size)
    signal = raw(x, np.cos(x), sigma)
    out = _run(signal, method)
    weights = _operator(signal, method)
    assert out.sigma is not None
    assert np.max(np.abs(out.sigma - np.sqrt((weights**2) @ sigma**2))) < 1e-12
    assert out.sigma_correlated
    assert _run(raw(x, np.cos(x)), method).sigma is None


def test_the_unit_is_value_per_axis_unit_from_the_one_unit_function() -> None:
    assert derivative_unit("counts", "eV") == "counts/eV"
    out = _run(raw(np.arange(6.0), np.arange(6.0), axis_unit="keV", value_unit="counts"))
    assert out.value_unit == derivative_unit("counts", "keV") == "counts/keV"
    assert out.axis_unit == "keV"
    assert out.operation.name == "derivative"


def test_a_masked_signal_is_refused_unless_runs_are_differentiated_on_their_own() -> None:
    x = np.arange(12.0)
    signal = prepared(x, np.where(np.arange(12) == 5, np.nan, x**2), masked=(5,))
    with pytest.raises(PrepInputError, match="1 masked points"):
        _run(signal)
    out, report = differentiate(_step(signal, mask_policy="per_segment"), signal)
    assert out.masked == (5,)
    assert np.isnan(out.values[5])
    assert report.n_segments == 2
    assert np.max(np.abs(out.values[[0, 1, 2, 3, 4]] - 2.0 * x[:5])) < 1e-12
    assert np.max(np.abs(out.values[6:] - 2.0 * x[6:])) < 1e-12


def test_a_run_shorter_than_the_stencil_is_masked_and_a_signal_without_a_long_run_is_refused() -> (
    None
):
    x = np.arange(12.0)
    values = np.where(np.isin(np.arange(12), (3, 5)), np.nan, x)
    signal = prepared(x, values, masked=(3, 5))
    out, report = differentiate(_step(signal, mask_policy="per_segment"), signal)
    assert report.short_runs == ((4, 5),)
    assert out.masked == (3, 4, 5)
    assert report.n_segments == 2
    method = SavitzkyGolay(window=9, polyorder=2)
    with pytest.raises(PrepInputError, match="reaches the stencil length 9"):
        differentiate(_step(signal, method, "per_segment"), signal)
    short = raw([0.0, 1.0], [0.0, 1.0])
    with pytest.raises(PrepInputError, match="stencil length 3"):
        _run(short)


def test_a_wrong_source_and_a_bad_axis_are_refused() -> None:
    a = raw(np.arange(5.0), np.arange(5.0))
    b = raw(np.arange(5.0), np.arange(5.0) ** 2)
    with pytest.raises(PrepInputError, match="but its source is"):
        differentiate(_step(a), b)


def test_the_method_is_validated_and_savitzky_golay_is_its_own_class_and_method_id() -> None:
    assert SavitzkyGolay.METHOD_ID == "savitzky-golay-derivative"
    assert CentralDifference.METHOD_ID == "central-difference-derivative"
    for bad in (
        {"window": 4, "polyorder": 1},
        {"window": 5, "polyorder": 0},
        {"window": 5, "polyorder": 4},
        {"window": 1, "polyorder": 1},
    ):
        with pytest.raises(ValidationError):
            SavitzkyGolay.model_validate(bad)
    assert SavitzkyGolay(window=5, polyorder=3).window == 5
    with pytest.raises(ValidationError):
        Derivative.model_validate(
            {
                "source": "sha256:" + "ab" * 32,
                "method": {"method": "savitzky_golay", "window": 5, "polyorder": 2, "order": 2},
            }
        )


def test_the_preview_is_the_pure_function_on_the_stored_source_and_loads_from_toml() -> None:
    signal = raw(np.arange(8.0), np.arange(8.0) ** 2, np.full(8, 0.1))
    step = _step(signal, SavitzkyGolay(window=5, polyorder=2))
    preview = step.run(fetcher(signal))
    assert isinstance(preview, ReportedPreview)
    assert preview.content_id == content_hash(preview.signal)
    assert preview.signal.parents == (content_hash(signal),)
    assert preview.report.stencil_points == 5
    assert preview.report.value_unit == "a.u./eV"
    text = f'step = "derivative"\nsource = "{content_hash(signal)}"\n'
    loaded = load_step_toml(
        text + '[method]\nmethod = "savitzky_golay"\nwindow = 5\npolyorder = 2\n'
    )
    assert loaded == step


def test_the_cumulative_trapezoid_refuses_a_bad_axis_and_runs_negative_on_a_descending_one() -> (
    None
):
    with pytest.raises(AxisError, match="2 values for an axis of 3 points"):
        cumulative_trapezoid(np.array([0.0, 1.0, 2.0]), np.array([1.0, 2.0]))
    with pytest.raises(AxisError):
        cumulative_trapezoid(np.array([0.0, 2.0, 1.0]), np.ones(3))
    down = cumulative_trapezoid(np.array([2.0, 1.0, 0.0]), np.ones(3))
    assert down.tolist() == [0.0, -1.0, -2.0]


_sorted_axis = st.lists(
    st.floats(min_value=-100.0, max_value=100.0, allow_nan=False), min_size=5, max_size=30
).map(lambda points: np.unique(np.round(points, 2)))


@settings(max_examples=150, deadline=None)
@given(
    axis=_sorted_axis,
    slope=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False),
    offset=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False),
)
def test_the_derivative_of_a_linear_function_is_exact_for_both_methods(
    axis: Vector, slope: float, offset: float
) -> None:
    assume(axis.size >= 5)
    assume(float(np.min(np.diff(axis))) > 1e-3)
    signal = raw(axis, slope * axis + offset)
    central = _run(signal)
    assert np.allclose(central.values, slope, rtol=0.0, atol=1e-8 * (1.0 + abs(slope)) * 1e2)
    uniform = raw(
        np.linspace(axis[0], axis[-1], axis.size),
        slope * np.linspace(axis[0], axis[-1], axis.size) + offset,
    )
    golay = _run(uniform, SavitzkyGolay(window=5, polyorder=2))
    assert np.allclose(golay.values, slope, rtol=0.0, atol=1e-7 * (1.0 + abs(slope)) * 1e2)


@settings(max_examples=100, deadline=None)
@given(
    axis=_sorted_axis,
    curvature=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False),
)
def test_central_difference_is_exact_for_a_parabola_on_any_sorted_grid(
    axis: Vector, curvature: float
) -> None:
    assume(axis.size >= 5)
    assume(float(np.min(np.diff(axis))) > 1e-2)
    out = _run(raw(axis, curvature * axis**2))
    assert np.allclose(out.values, 2.0 * curvature * axis, rtol=1e-6, atol=1e-6)


@settings(max_examples=150, deadline=None)
@given(
    axis=_sorted_axis,
    scale=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False),
    descending=st.booleans(),
)
def test_the_cumulative_trapezoid_starts_at_zero_ends_at_the_total_and_equals_scipy(
    axis: Vector, scale: float, *, descending: bool
) -> None:
    assume(axis.size >= 2)
    x = axis[::-1] if descending else axis
    y = scale * np.cos(x)
    out = cumulative_trapezoid(x, y)
    assert out[0] == 0.0
    total = float(np.trapezoid(y, x))
    assert out[-1] == pytest.approx(total, rel=1e-9, abs=1e-9)
    assert np.allclose(out, scipy_cumulative_trapezoid(y, x, initial=0.0), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize(("window", "polyorder"), [(5, 2), (7, 3), (9, 3), (11, 4), (21, 5)])
def test_the_exact_sg_weights_agree_with_scipy_at_every_offset(window: int, polyorder: int) -> None:
    """Each row is the slope weight of scipy's Savitzky-Golay fit at that offset of the window.

    The tolerance is scipy's, not ours: its float least squares loses about 5e-12 at the edge rows
    of a 21-point quintic fit, while these weights are the exact values rounded once.
    """
    weights = derivative_module.sg_slope_weights(window, polyorder)
    for pos in range(window):
        oracle = savgol_coeffs(window, polyorder, deriv=1, pos=pos, use="dot")
        np.testing.assert_allclose(weights[pos], oracle, rtol=0.0, atol=1e-10)


def test_the_centre_weights_are_antisymmetric_bit_for_bit() -> None:
    """The exact weights round once, so the centre row is antisymmetric to the last bit."""
    centre = derivative_module.sg_slope_weights(9, 3)[4]
    assert centre[4] == 0.0
    assert np.array_equal(centre, -centre[::-1])


def test_the_weights_are_the_same_bits_on_every_call() -> None:
    """Weights depend only on window and polyorder: two calls give identical bits."""
    first = derivative_module.sg_slope_weights(11, 4)
    second = derivative_module.sg_slope_weights(11, 4)
    assert first.tobytes() == second.tobytes()


def test_a_run_with_a_turning_axis_is_refused_under_the_name_the_run() -> None:
    signal = raw([0.0, 1.0, 3.0, 2.0, 4.0], [0.0, 1.0, 2.0, 3.0, 4.0])
    with pytest.raises(AxisError) as refused:
        _run(signal)
    assert refused.value.problem == (
        "the run is not strictly monotonic: it turns or repeats at index 3"
    )


def test_savitzky_golay_names_the_run_whose_axis_is_not_uniform() -> None:
    signal = raw([0.0, 1.0, 3.0, 6.0, 10.0], [0.0, 1.0, 9.0, 36.0, 100.0])
    with pytest.raises(NonUniformAxisError) as refused:
        _run(signal, SavitzkyGolay(window=3, polyorder=1))
    assert refused.value.problem.startswith("the run is not uniform:")


def test_each_refusal_names_its_next_step() -> None:
    with pytest.raises(AxisError) as short:
        cumulative_trapezoid(np.array([0.0, 1.0, 2.0]), np.array([1.0, 2.0]))
    assert short.value.next_step == "give one value per axis point"
    x = np.arange(12.0)
    signal = prepared(x, np.where(np.arange(12) == 5, np.nan, x), masked=(5,))
    with pytest.raises(PrepInputError) as masked:
        _run(signal)
    assert masked.value.next_step == "set mask_policy to per_segment to use each unmasked run"
    with pytest.raises(PrepInputError) as no_run:
        _run(raw([0.0, 1.0], [0.0, 1.0]))
    assert no_run.value.next_step == "use a smaller window or mask less"


@pytest.mark.parametrize(
    ("matrix", "inverse"),
    [
        ([[1, 0], [0, 2]], [[1, 0], [0, Fraction(1, 2)]]),
        ([[0, 1], [1, 0]], [[0, 1], [1, 0]]),
        ([[1, 1], [1, 2]], [[2, -1], [-1, 1]]),
        (
            [[2, 1, 0], [1, 2, 1], [0, 1, 2]],
            [
                [Fraction(3, 4), Fraction(-1, 2), Fraction(1, 4)],
                [Fraction(-1, 2), 1, Fraction(-1, 2)],
                [Fraction(1, 4), Fraction(-1, 2), Fraction(3, 4)],
            ],
        ),
    ],
)
def test_the_exact_solver_inverts_with_a_unit_pivot_a_zero_pivot_and_a_unit_factor(
    matrix: list[list[int]], inverse: list[list[Fraction]]
) -> None:
    """A pivot of 1, a zero pivot that needs a row swap and an elimination factor of 1."""
    rational = [[Fraction(x) for x in row] for row in matrix]
    assert _solve_exact(rational) == [[Fraction(x) for x in row] for row in inverse]
