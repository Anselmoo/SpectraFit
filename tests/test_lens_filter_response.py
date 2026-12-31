"""Filter response lens: |H(f)| of every linear filtering step of a recipe.

The magnitudes are checked against scipy.signal.freqz and scipy.signal.freqz_sos (the sosfreqz
of scipy before 1.15) on their default grid of 512 points without Nyquist, to rtol 1e-9 with an
absolute floor of 1e-15 times the largest oracle magnitude (exact zeros of H), never below the
smallest normal float: for subnormal taps that floor underflows to 0, and freqz rounds some
points of |H| to 0.0 that the lens keeps exact. The smoothers of the prepare
unit are FIR filters whose interior kernel is read from a recipe step.
"""

import math

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from pydantic import TypeAdapter, ValidationError
from scipy import signal as scipy_signal
from tests.prep_signals import prepared

from spectrafit.assess.lenses.filter_response import (
    FREQUENCY_POINTS,
    FilterSource,
    FirResponse,
    IirResponse,
    LinearResponse,
    SosResponse,
    filter_response,
    filter_responses,
    magnitude,
    response_grid,
)
from spectrafit.assess.lenses.residual_spectrum import NoUnit, ReciprocalUnit
from spectrafit.prep.smooth import GaussianKernel, MovingAverage, SavitzkyGolay, Smoother
from spectrafit.project.recipe import RecipeStep

RTOL = 1e-9
RESPONSE: TypeAdapter[LinearResponse] = TypeAdapter(LinearResponse)
SOURCE = FilterSource(
    position=0, step_kind="smooth", method="moving_average", zero_phase=True, interior_only=True
)
SMOOTHERS: tuple[Smoother, ...] = (
    MovingAverage(window=5),
    SavitzkyGolay(window=11, polyorder=2),
    SavitzkyGolay(window=7, polyorder=4),
    GaussianKernel(sigma_points=2.5),
)

coefficient = st.floats(min_value=-10.0, max_value=10.0, allow_nan=False)


def _assert_equal_to(found: np.ndarray, oracle: np.ndarray) -> None:
    """Compare magnitudes with the oracle at rtol 1e-9 and the floor 1e-15 max |oracle|.

    The floor is at least the smallest normal float, so a subnormal tap is not compared in
    the range where freqz itself underflows.
    """
    floor = max(1e-15 * float(np.max(np.abs(oracle))), float(np.finfo(np.float64).tiny))
    np.testing.assert_allclose(found, np.abs(oracle), rtol=RTOL, atol=floor)


def _smooth_step(method: Smoother) -> RecipeStep:
    """Build the recipe step of a Smooth with the given method.

    Returns:
        RecipeStep: The step as a lineage holds it.
    """
    return RecipeStep(
        kind="smooth",
        parameters={
            "method": method.model_dump(mode="json"),
            "mask_policy": "raise",
            "short_run": "copy_unsmoothed",
            "step": "smooth",
        },
        inputs=(),
    )


def test_the_grid_is_freqz_default_without_nyquist() -> None:
    w, _ = scipy_signal.freqz([1.0])
    grid = response_grid()
    assert grid.size == FREQUENCY_POINTS == w.size == 512
    np.testing.assert_array_equal(grid, w)
    assert grid[0] == 0.0
    assert grid[-1] < math.pi


@settings(max_examples=60, deadline=None)
@given(b=st.lists(coefficient, min_size=1, max_size=40))
@example(b=[0.0, 5e-324])  # the subnormal tap where freqz underflows and the lens is exact
def test_fir_magnitude_equals_freqz(b: list[float]) -> None:
    _, h = scipy_signal.freqz(b, worN=FREQUENCY_POINTS)
    _assert_equal_to(magnitude(FirResponse(b=tuple(b))), h)


@settings(max_examples=60, deadline=None)
@given(
    b=st.lists(coefficient, min_size=1, max_size=6),
    poles=st.lists(
        st.tuples(st.floats(min_value=0.0, max_value=0.9), st.floats(0.0, math.pi)),
        min_size=1,
        max_size=3,
    ),
)
def test_iir_magnitude_equals_freqz(b: list[float], poles: list[tuple[float, float]]) -> None:
    roots = [radius * np.exp(1j * angle) for radius, angle in poles]
    roots += [np.conjugate(root) for root in roots]
    a = np.real(np.poly(roots))
    _, h = scipy_signal.freqz(b, a, worN=FREQUENCY_POINTS)
    _assert_equal_to(magnitude(IirResponse(b=tuple(b), a=tuple(float(v) for v in a))), h)


@pytest.mark.parametrize(("order", "cutoff"), [(2, 0.2), (4, 0.1), (6, 0.45)])
def test_sos_magnitude_equals_sosfreqz(order: int, cutoff: float) -> None:
    sos = scipy_signal.butter(order, cutoff, output="sos")
    _, h = scipy_signal.freqz_sos(sos, worN=FREQUENCY_POINTS)
    rows = tuple(tuple(float(v) for v in row) for row in sos)
    response = SosResponse.model_validate({"sections": rows})
    _assert_equal_to(magnitude(response), h)


@pytest.mark.parametrize("method", SMOOTHERS, ids=lambda m: m.method)
def test_a_smooth_step_gives_the_freqz_of_its_interior_kernel(method: Smoother) -> None:
    (section,) = filter_responses((_smooth_step(method),))
    assert isinstance(section.response, FirResponse)
    taps = np.asarray(section.response.b)
    assert taps.size % 2 == 1
    assert float(np.sum(taps)) == pytest.approx(1.0, rel=1e-12)
    np.testing.assert_allclose(taps, taps[::-1], rtol=1e-12, atol=1e-15)
    _, h = scipy_signal.freqz(taps, worN=FREQUENCY_POINTS)
    _assert_equal_to(np.asarray(section.magnitude), h)
    assert section.method == method.method
    assert section.zero_phase
    assert section.interior_only
    assert section.magnitude[0] == pytest.approx(1.0, rel=1e-12)


def test_steps_that_do_not_filter_give_no_section() -> None:
    other = RecipeStep(kind="mask", parameters={"ranges": []}, inputs=())
    assert filter_responses(()) == ()
    assert filter_responses((other,)) == ()
    sections = filter_responses((other, _smooth_step(MovingAverage(window=3)), other))
    assert [section.position for section in sections] == [1]


def test_the_output_axis_gives_the_axis_frequency_and_its_unit() -> None:
    step = 0.25
    axis = np.arange(64) * step + 7000.0
    output = prepared(axis, np.zeros(64), axis_unit="eV")
    method = MovingAverage(window=5)
    (section,) = filter_responses((_smooth_step(method),), (output,))
    assert section.step == pytest.approx(step, rel=1e-12)
    assert section.frequency_unit == ReciprocalUnit(of="eV")
    w, _ = scipy_signal.freqz([1.0], worN=FREQUENCY_POINTS, fs=1.0 / step)
    np.testing.assert_allclose(section.frequency, w, rtol=1e-12, atol=0.0)
    assert max(section.frequency) < 0.5 / step


def test_without_an_axis_the_section_has_the_normalised_grid_only() -> None:
    (section,) = filter_responses((_smooth_step(MovingAverage(window=3)),))
    assert section.step is None
    assert section.frequency == ()
    assert section.frequency_unit == NoUnit(reason="axis_unit_missing")
    assert section.cycles_per_sample[0] == 0.0
    assert section.cycles_per_sample[-1] == pytest.approx(511 / 1024, rel=1e-15)


def test_a_non_uniform_output_axis_gives_no_step_but_keeps_the_unit() -> None:
    axis = np.cumsum(np.linspace(1.0, 2.0, 32))
    output = prepared(axis, np.zeros(32), axis_unit="ps")
    (section,) = filter_responses((_smooth_step(MovingAverage(window=3)),), (output,))
    assert section.step is None
    assert section.frequency_unit == ReciprocalUnit(of="ps")


@pytest.mark.parametrize(
    "bad",
    [
        {"form": "fir", "b": []},
        {"form": "fir", "b": [float("nan")]},
        {"form": "iir", "b": [1.0], "a": [0.0, 1.0]},
        {"form": "iir", "b": [1.0], "a": [1e-300, 1.0]},
        {"form": "sos", "sections": [[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]]},
        {"form": "sos", "sections": []},
    ],
)
def test_a_response_without_a_normalised_form_is_refused(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        RESPONSE.validate_python(bad)


def test_filter_response_keeps_the_source_fields() -> None:
    section = filter_response(FirResponse(b=(0.5, 0.5)), source=SOURCE, step=2.0, axis_unit="nm")
    assert (section.position, section.step_kind, section.method) == (0, "smooth", "moving_average")
    assert section.frequency[-1] == pytest.approx(511 / 1024 / 2.0, rel=1e-15)
    assert section.magnitude[0] == pytest.approx(1.0, rel=1e-15)
