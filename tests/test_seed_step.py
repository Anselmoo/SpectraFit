"""Start values for an edge step (method ``edge-step-start-max-derivative``).

The oracle is the synthetic truth: arctangent edges of known position, height and width, rising
and descending, with noise at S/N 50 and fixed seeds. The accuracy limits are:
position within one grid step plus half the width, the sign of the height right, the width
within a factor of 2, and a start that lets a fit recover the truth.

One conflict is pinned, not hidden: the width is floored at one grid step, so for a true width
of half a grid step the ratio estimate / truth is 2 and above by construction. For that case the
test asserts the floor and a ceiling of 2.2 times the truth, not a factor-2 agreement.
"""

import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given
from hypothesis import strategies as st

from spectrafit.fitting import FitData, FitRequest, fit_spectrum
from spectrafit.fitting.seed import METHOD_ID, SeedError, StepStart, step_start
from spectrafit.model.components import (
    ArctanStep,
    ConstantBackground,
    FitModel,
    ParameterSpec,
    parameter_specs,
)
from spectrafit.synthetic import AxisGrid, GaussianNoise, SyntheticSpec, generate

type Vector = npt.NDArray[np.float64]

LEVEL = 1.0
HEIGHT = 2.0
SNR = 50.0
GRIDS = (
    AxisGrid(lo=-10.0, hi=10.0, n=201, unit="eV"),
    AxisGrid(lo=7100.0, hi=7140.0, n=401, unit="eV"),
)
WIDTHS_IN_STEPS = (0.5, 1.0, 2.0, 4.0)
SIGNS = (1.0, -1.0)
SEED_BASE = 4_200_000


def step_values(x: Vector, amplitude: float, center: float, sigma: float) -> Vector:
    """Evaluate ``amplitude * (1/2 + arctan((x - center) / sigma) / pi)``.

    Args:
        x (Vector): The axis.
        amplitude (float): Height of the step.
        center (float): Position.
        sigma (float): Width.

    Returns:
        Vector: The step.
    """
    return amplitude * (0.5 + np.arctan((x - center) / sigma) / np.pi)


class Edge:
    """One synthetic edge and what it was made from.

    Attributes:
        grid (AxisGrid): The axis.
        step (float): Grid step.
        amplitude (float): True height, signed.
        center (float): True position.
        sigma (float): True width.
        model (FitModel): The truth: a constant level plus the step.
        x (tuple[float, ...]): Axis.
        y (tuple[float, ...]): Noisy values.
        sd (tuple[float, ...]): True per-point SD.
    """

    def __init__(self, grid: AxisGrid, width_in_steps: float, sign: float, seed: int) -> None:
        """Generate the edge.

        Args:
            grid (AxisGrid): The axis.
            width_in_steps (float): True width in grid steps.
            sign (float): +1 for a rising and -1 for a descending edge.
            seed (int): Seed of the noise.
        """
        self.grid = grid
        self.step = (grid.hi - grid.lo) / (grid.n - 1)
        self.amplitude = sign * HEIGHT
        self.center = grid.lo + 0.4 * (grid.hi - grid.lo)
        self.sigma = width_in_steps * self.step
        spec = ParameterSpec
        self.model = FitModel(
            components=(
                ConstantBackground(id="level", c=spec(value=LEVEL)),
                ArctanStep(
                    id="edge",
                    amplitude=spec(value=self.amplitude),
                    center=spec(value=self.center),
                    sigma=spec(value=self.sigma),
                ),
            )
        )
        signal = generate(
            SyntheticSpec(
                axis=grid,
                model=self.model,
                noise=GaussianNoise(sigma=HEIGHT / SNR),
                seed=seed,
                value_unit="a.u.",
            )
        )
        self.x, self.y, self.sd = signal.axis, signal.values, signal.sigma


def edges() -> list[Edge]:
    """Build every combination of grid, width and direction, each with its own seed.

    Returns:
        list[Edge]: Sixteen edges.
    """
    cases = [(grid, width, sign) for grid in GRIDS for width in WIDTHS_IN_STEPS for sign in SIGNS]
    return [
        Edge(grid, width, sign, SEED_BASE + index)
        for index, (grid, width, sign) in enumerate(cases)
    ]


EDGES = edges()
IDS = [f"n{e.grid.n}-w{e.sigma / e.step:g}-{'up' if e.amplitude > 0 else 'down'}" for e in EDGES]


def test_the_method_id_is_the_registered_one() -> None:
    assert METHOD_ID == "edge-step-start-max-derivative"


@pytest.mark.parametrize("edge", EDGES, ids=IDS)
def test_the_position_is_within_a_grid_step_plus_half_the_width(edge: Edge) -> None:
    start = step_start(edge.x, edge.y)
    assert abs(start.center.value - edge.center) <= edge.step + 0.5 * edge.sigma


@pytest.mark.parametrize("edge", EDGES, ids=IDS)
def test_the_sign_and_size_of_the_height_are_right(edge: Edge) -> None:
    """The size is within 10 % because the end levels still hold a tail of the arctangent."""
    start = step_start(edge.x, edge.y)
    assert math.copysign(1.0, start.amplitude.value) == math.copysign(1.0, edge.amplitude)
    assert abs(start.amplitude.value) == pytest.approx(abs(edge.amplitude), rel=0.1)


@pytest.mark.parametrize("edge", EDGES, ids=IDS)
def test_the_width_is_within_a_factor_of_two_from_one_grid_step_up(edge: Edge) -> None:
    """From one grid step up the width is within a factor of 2 of the truth.

    "Floored at one grid step" and "within a factor of 2" cannot both hold for a true width of
    half a grid step; the floor wins, and below one grid step the test pins the floor and a
    ceiling of 2.2 times the truth.
    """
    start = step_start(edge.x, edge.y)
    ratio = start.sigma.value / edge.sigma
    if edge.sigma >= edge.step:
        assert 0.5 <= ratio <= 2.0
    else:
        assert start.sigma.value >= edge.step * (1.0 - 1e-9)
        assert ratio <= 2.2


@pytest.mark.parametrize("edge", EDGES, ids=IDS)
def test_the_bounds_keep_the_centre_in_the_data_and_the_width_positive(edge: Edge) -> None:
    start = step_start(edge.x, edge.y)
    assert (start.center.min, start.center.max) == (edge.x[0], edge.x[-1])
    assert start.sigma.min is not None
    assert 0.0 < start.sigma.min < edge.step
    assert start.sigma.value >= edge.step * (1.0 - 1e-9)
    assert (start.amplitude.min, start.amplitude.max) == (None, None)


@pytest.mark.parametrize("edge", EDGES, ids=IDS)
def test_the_start_recovers_the_truth_of_a_noisy_edge(edge: Edge) -> None:
    """The oracle: a fit from the start values reaches the truth."""
    start = step_start(edge.x, edge.y)
    count = max(1, math.ceil(0.1 * len(edge.y)))
    model = FitModel(
        components=(
            ConstantBackground(id="level", c=ParameterSpec(value=float(np.mean(edge.y[:count])))),
            ArctanStep(
                id="edge",
                amplitude=start.amplitude,
                center=start.center,
                sigma=start.sigma,
            ),
        )
    )
    result = fit_spectrum(
        FitRequest(
            model=model,
            data=FitData(x=edge.x, y=edge.y, sigma=edge.sd, axis_unit="1", value_unit="1"),
        )
    )
    assert result.outcome.success
    truth = {name: spec.value for name, spec in parameter_specs(edge.model)}
    assert {p.name for p in result.outcome.parameters} == set(truth)
    for p in result.outcome.parameters:
        assert p.engine_sigma is not None
        assert abs(p.value - truth[p.name]) <= 5.0 * p.engine_sigma, p.name


@given(
    amplitude=st.floats(0.5, 5.0).flatmap(lambda a: st.sampled_from((a, -a))),
    centre_fraction=st.floats(0.25, 0.75),
    width_in_steps=st.floats(0.3, 10.0),
)
def test_the_sign_of_the_height_follows_a_well_sampled_noise_free_edge(
    amplitude: float, centre_fraction: float, width_in_steps: float
) -> None:
    x = np.linspace(0.0, 10.0, 201)
    centre = 10.0 * centre_fraction
    sigma = width_in_steps * (x[1] - x[0])
    start = step_start(x, step_values(x, amplitude, centre, sigma))
    assert math.copysign(1.0, start.amplitude.value) == math.copysign(1.0, amplitude)
    assert abs(start.center.value - centre) <= (x[1] - x[0]) + 0.5 * sigma


def test_plain_sequences_give_the_same_start_as_arrays() -> None:
    edge = EDGES[0]
    assert step_start(list(edge.x), list(edge.y)) == step_start(
        np.asarray(edge.x), np.asarray(edge.y)
    )


def test_a_start_is_a_frozen_model_that_refuses_extra_fields() -> None:
    start = step_start(EDGES[0].x, EDGES[0].y)
    with pytest.raises(ValueError, match="frozen"):
        start.amplitude = ParameterSpec(value=0.0)  # ty: ignore[invalid-assignment]  # frozen
    with pytest.raises(ValueError, match="extra"):
        StepStart.model_validate({**start.model_dump(), "offset": 1.0})


def test_an_unevenly_spaced_axis_is_handled() -> None:
    rng = np.random.default_rng(7)
    x = np.sort(rng.uniform(0.0, 10.0, 300))
    start = step_start(x, step_values(x, 2.0, 4.0, 0.3))
    assert abs(start.center.value - 4.0) < 0.2
    assert start.amplitude.value > 1.7


def refused(
    x: Sequence[float], y: Sequence[float], *, smooth_points: int = 5, end_fraction: float = 0.1
) -> SeedError:
    """Call `step_start` and return the error it must raise.

    Args:
        x (Sequence[float]): The axis.
        y (Sequence[float]): The values.
        smooth_points (int): Passed on.
        end_fraction (float): Passed on.

    Returns:
        SeedError: The error, checked to be a `ValueError` that names a next step.
    """
    with pytest.raises(SeedError) as caught:
        step_start(x, y, smooth_points=smooth_points, end_fraction=end_fraction)
    assert isinstance(caught.value, ValueError)
    assert "Next step" in str(caught.value)
    return caught.value


X20 = tuple(float(i) for i in range(20))
RAMP = tuple(0.5 * i for i in range(20))


def test_flat_data_are_refused() -> None:
    assert "no edge" in str(refused(X20, (3.0,) * 20))


def test_a_straight_ramp_is_refused() -> None:
    assert "no edge" in str(refused(X20, RAMP))


@pytest.mark.parametrize("n", [20, 30, 50, 101, 201, 1001])
@pytest.mark.parametrize("slope", [0.5, -0.5, 3.0, 1e-3])
def test_a_noise_free_straight_line_is_refused_at_any_sampling(n: int, slope: float) -> None:
    """The edge-padded average halves the end slope, so no half maximum is crossed: a ramp."""
    x = np.linspace(0.0, 20.0, n)
    refused(x.tolist(), (slope * x + 2.0).tolist())


def test_a_bump_with_equal_levels_at_both_ends_is_refused() -> None:
    x = np.linspace(0.0, 10.0, 101)
    bump = np.exp(-0.5 * ((x - 5.0) / 0.5) ** 2)
    assert "same" in str(refused(x.tolist(), bump.tolist()))


def test_too_few_points_are_refused() -> None:
    """The message names the 13 points needed: two windows of 5 and three for the parabola."""
    message = str(refused(X20[:12], (0.0,) * 6 + (1.0,) * 6))
    assert "too few" in message
    assert "13" in message


def test_the_least_number_of_points_is_enough() -> None:
    y = (0.0,) * 6 + (1.0,) * 7
    assert step_start(X20[:13], y).amplitude.value == pytest.approx(1.0)


@pytest.mark.parametrize(
    "x",
    [
        tuple(reversed(X20)),
        (*X20[:10], X20[9], *X20[11:]),
        (*X20[:5], math.nan, *X20[6:]),
        (*X20[:5], math.inf, *X20[6:]),
    ],
    ids=["descending", "repeated", "nan", "inf"],
)
def test_an_axis_that_is_not_finite_and_ascending_is_refused(x: tuple[float, ...]) -> None:
    assert "ascending" in str(refused(x, (0.0,) * 10 + (1.0,) * 10))


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_a_value_that_is_not_finite_is_refused(bad: float) -> None:
    y = [0.0] * 10 + [1.0] * 10
    y[3] = bad
    assert "not finite" in str(refused(X20, y))


def test_values_of_another_length_are_refused() -> None:
    assert "same length" in str(refused(X20, (0.0,) * 19))


@pytest.mark.parametrize("points", [4, 0, -3])
def test_an_even_or_empty_window_is_refused(points: int) -> None:
    assert "smooth_points" in str(refused(X20, (0.0,) * 10 + (1.0,) * 10, smooth_points=points))


@pytest.mark.parametrize("fraction", [0.0, -0.1, 0.6])
def test_an_end_fraction_outside_zero_to_a_half_is_refused(fraction: float) -> None:
    assert "end_fraction" in str(refused(X20, (0.0,) * 10 + (1.0,) * 10, end_fraction=fraction))
