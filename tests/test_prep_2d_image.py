"""2-D Gaussians fitted to an image: recovery, coordinates, rotation and warnings.

The tests run spectrafit-core through its adapter, `CoreEngine.solve_image`, and compare it with the
scipy oracle, the second implementation of the port. The recovery runs with 2000 images are in
`tests/image_runs.py`; tests marked `nightly` repeat them, `tests/test_prep_2d_runs.py` a part on
every change.
"""

from collections.abc import Callable
from typing import Literal

import numpy as np
import pytest
import spectrafit_core
from pydantic import ValidationError
from spectrafit_core import ResultWarning
from tests.image_fixtures import Array, image, recovery_misses
from tests.image_runs import (
    FEATURES,
    PEAK,
    fit_peak,
    fit_plane,
    gaussian,
    grid,
    load_record,
    make_run,
    misses,
    other_figures,
    peak_of,
    start_of,
)
from tests.oracle.engine_scipy import ScipyEngine

from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting.engine import ImageOutcome, ImageProblem, default_image_solver
from spectrafit.fitting.types import EngineInfo, FitError
from spectrafit.modules.image_common import image_rows
from spectrafit.modules.image_fit import (
    ImageFit,
    ImageFitResult,
    fit_image,
)
from spectrafit.modules.image_surface import SurfaceFit, fit_surface
from spectrafit.modules.map_region import RectangleRegion
from spectrafit.prep.base import PrepInputError
from spectrafit.project import content_hash
from spectrafit.project.maps import SignalMap

type _Result = spectrafit_core.FitResult
type _CoreWarning = Literal[
    "parameter_unidentified", "covariance_ill_conditioned", "parameter_poorly_determined"
]

_SOLVER = CoreEngine()


def _misses(
    n: int, seed: int, truth: Array, draw: Callable[[np.random.Generator], ImageFitResult]
) -> list[str]:
    # the missed bounds of n fits; each bound widened by four standard errors below 2000
    rng = np.random.default_rng(seed)
    estimates, sigma = [], []
    for _ in range(n):
        fit = draw(rng)
        assert fit.success
        assert fit.sigma is not None
        assert fit.warnings == ()
        estimates.append([number for peak in fit.peaks for number in peak.values()])
        sigma.append([number for row in fit.sigma for number in row])
    slack = 0.0 if n >= 2000 else 4.0
    return recovery_misses(np.array(estimates), np.array(sigma), truth, slack=slack)


def test_a_peak_is_recovered_in_a_few_images() -> None:
    assert _misses(60, 61, np.array(PEAK), fit_peak) == []


@pytest.mark.nightly
def test_a_peak_is_recovered_within_the_bounds_in_2000_images() -> None:
    made = make_run("peak")
    assert misses("peak", made) == []
    assert other_figures(made, load_record().runs["peak"]) == []


@pytest.mark.nightly
def test_the_peak_of_each_pixel_is_recovered_within_the_bounds_in_two_maps() -> None:
    made = make_run("map")
    assert misses("map", made) == []
    assert other_figures(made, load_record().runs["map"]) == []


def test_the_features_of_a_rixs_plane_are_recovered_in_a_few_planes() -> None:
    assert _misses(30, 63, np.ravel(FEATURES), fit_plane) == []


_OVAL = (400.0, 15.0, 16.5, 4.0, 2.5)


def _fit_turned(rng: np.random.Generator, degrees: float) -> ImageFitResult:
    # one oval peak with a free angle in 32 x 32 points
    counts = rng.poisson(gaussian(*grid(32, 32), _OVAL, degrees) + 3.0).astype(np.float64)
    step = ImageFit(peaks=(peak_of((300.0, 14.0, 17.0, 3.0, 3.0)),), rotation="free")
    return fit_image(image(counts), step, _SOLVER, background=3.0)


@pytest.mark.parametrize("degrees", [20.0, -40.0])
def test_a_free_rotation_recovers_the_angle_and_its_error(degrees: float) -> None:
    rng = np.random.default_rng(65)
    pulls = []
    for _ in range(20):
        fit = _fit_turned(rng, degrees)
        assert (fit.success, fit.warnings) == (True, ())
        assert fit.angle is not None
        assert fit.angle_sigma is not None
        assert fit.sigma is not None
        shown = np.array([fit.angle, *fit.peaks[0].values()])
        pulls.append((shown - [degrees, *_OVAL]) / [fit.angle_sigma, *fit.sigma[0]])
        assert fit.angle_sigma < 1.5
    spread, middle = np.std(pulls, axis=0, ddof=1), np.mean(pulls, axis=0)
    assert ((spread > 0.35) & (spread < 1.65)).all()
    assert (np.abs(middle) < 4.0 / np.sqrt(20)).all()


@pytest.mark.parametrize("degrees", [70.0, -110.0])
def test_an_angle_is_given_within_45_degrees(degrees: float) -> None:
    fit = _fit_turned(np.random.default_rng(66), degrees)
    assert fit.angle == pytest.approx(-20.0, abs=3.0)
    assert fit.peaks[0].row_width == pytest.approx(2.5, abs=0.2)
    assert fit.peaks[0].axis_width == pytest.approx(4.0, abs=0.3)


def test_an_angle_found_past_45_degrees_is_turned_back_with_the_widths_swapped() -> None:
    """The search looks near -45 first and finds +40 degrees as -50 with the widths exchanged."""
    fit = _fit_turned(np.random.default_rng(75), 40.0)
    assert fit.angle == pytest.approx(40.0, abs=3.0)
    assert fit.peaks[0].row_width == pytest.approx(4.0, abs=0.3)
    assert fit.peaks[0].axis_width == pytest.approx(2.5, abs=0.2)


def _kinds(fit: ImageFitResult) -> set[str]:
    return {warning.kind for warning in fit.warnings}


def _fit_small(rng: np.random.Generator, numbers: tuple[float, ...]) -> ImageFitResult:
    # one peak on 2 counts in 16 x 16 points, started at the highest point
    x, y = grid(16, 16)
    counts = rng.poisson(gaussian(x, y, numbers) + 2.0).astype(np.float64)
    top = int(np.argmax(counts))
    start = peak_of((counts.ravel()[top], x.ravel()[top], y.ravel()[top], 1.5, 1.5))
    return fit_image(image(counts), ImageFit(peaks=(start,)), _SOLVER, background=2.0)


def test_warns_of_a_peak_narrower_than_a_point_in_every_replicate() -> None:
    """The full width at half maximum is 0.47 to 0.99 points in one direction or in both."""
    rng = np.random.default_rng(67)
    for replicate in range(300):
        narrow, other = rng.uniform(0.2, 0.42), rng.uniform(0.2, 0.42)
        other = other if replicate % 2 else 2.0
        place = rng.uniform(6.0, 9.0, 2)
        fit = _fit_small(rng, (500.0, place[0], place[1], narrow, other))
        assert "narrow_peak" in _kinds(fit)


def test_warns_of_a_centre_near_an_edge_in_every_replicate() -> None:
    """The centre lies 0 to 1.9 widths from an edge.

    Its standard error is up to 0.02 widths, so 1.9 is five of them inside the limit of 2. Closer to
    the limit the fitted centre may lie past it; `test_the_limits_of_the_warnings` has the limit.
    """
    rng = np.random.default_rng(68)
    for replicate in range(300):
        close = 2.0 * rng.uniform(0.0, 1.9) - 0.5
        at = close if replicate % 2 else 15.0 - close
        place = (at, 7.5) if replicate % 4 < 2 else (7.5, at)
        fit = _fit_small(rng, (300.0, *place, 2.0, 2.0))
        assert "centre_near_edge" in _kinds(fit)


@pytest.mark.parametrize("part", [0, 1, 2])
def test_warns_of_a_circular_peak_with_a_free_rotation_in_every_replicate(part: int) -> None:
    """The 300 replicates run in three parts of 100, since each searches an angle."""
    rng = np.random.default_rng([69, part])
    x, y = grid(12, 12)
    for _ in range(100):
        place = rng.uniform(5.0, 6.0, 2)
        counts = rng.poisson(gaussian(x, y, (300.0, *place, 1.5, 1.5)) + 2.0)
        step = ImageFit(peaks=(peak_of((250.0, 5.5, 5.5, 1.8, 1.8)),), rotation="free", refits=1)
        fit = fit_image(image(counts.astype(np.float64)), step, _SOLVER, background=2.0)
        assert _kinds(fit) == {"undetermined_rotation"}
        assert fit.angle_sigma is None
        assert fit.sigma is not None
        assert [error is None for error in fit.sigma[0]] == [False, False, False, True, True]


def test_a_resolved_peak_inside_the_image_is_silent() -> None:
    rng = np.random.default_rng(70)
    for _ in range(50):
        assert _kinds(_fit_small(rng, (300.0, 7.0, 8.0, 1.6, 2.2))) == set()


class _FixedSolver:
    """An engine that returns the start values, to test what surrounds it.

    Attributes:
        problems (list[ImageProblem]): What it was asked, in order.
    """

    def __init__(
        self, covariance: tuple[tuple[float, ...], ...] | None = None, *, success: bool = False
    ) -> None:
        self.problems: list[ImageProblem] = []
        self._success = success
        self._covariance = covariance

    def solve_image(self, problem: ImageProblem) -> ImageOutcome:
        self.problems.append(problem)
        return ImageOutcome(
            engine=EngineInfo(name="fixed", version="1"),
            success=self._success,
            message="as given",
            peaks=problem.peaks,
            covariance=self._covariance,
        )


def _fixed(numbers: tuple[float, ...], *, unit_steps: bool = True) -> set[str]:
    # the warnings about a peak that stays where it is put, in 21 x 21 points
    at = np.arange(21.0) * (1.0 if unit_steps else 0.5)
    plane = image(np.ones((21, 21)), rows=at, axis=at)
    step = ImageFit(peaks=(peak_of(numbers),))
    return _kinds(fit_image(plane, step, _FixedSolver(success=True)))


def test_the_limits_of_the_warnings() -> None:
    """A width of one point, and a centre two widths from the outer edge at -0.5, are allowed.

    The engine of this test gives no covariance, so every fit also says that it has no errors.
    """
    below, one = float(np.nextafter(1.0, 0.0)), 1.0
    assert _fixed((9.0, 10.0, 10.0, one, one)) == {"errors_withheld"}
    assert _fixed((9.0, 10.0, 10.0, below, one)) == {"narrow_peak", "errors_withheld"}
    assert _fixed((9.0, 10.0, 10.0, one, below)) == {"narrow_peak", "errors_withheld"}
    assert _fixed((9.0, 5.0, 5.0, 0.5, 0.5), unit_steps=False) == {"errors_withheld"}
    for low in (1.5, 18.5):
        assert _fixed((9.0, low, 10.0, one, one)) == {"errors_withheld"}
        assert _fixed((9.0, 10.0, low, one, one)) == {"errors_withheld"}
    for past in (float(np.nextafter(1.5, 0.0)), float(np.nextafter(18.5, 19.0))):
        assert _fixed((9.0, past, 10.0, one, one)) == {"centre_near_edge", "errors_withheld"}
        assert _fixed((9.0, 10.0, past, one, one)) == {"centre_near_edge", "errors_withheld"}


def test_the_edge_of_a_plane_is_judged_in_its_own_energies() -> None:
    """At energy transfer 0 and incident energy 18 the emission energy leaves the image at 20.5."""
    plane = image(np.ones((21, 21)))
    solver = _FixedSolver(success=True)
    for transfer, kinds in ((8.0, set()), (0.0, {"centre_near_edge"})):
        step = ImageFit(peaks=(peak_of((9.0, 18.0, transfer, 1.0, 1.0)),), over_transfer=True)
        assert _kinds(fit_image(plane, step, solver)) == kinds | {"errors_withheld"}
    problem = solver.problems[0]
    np.testing.assert_array_equal(problem.y, problem.x - np.tile(np.arange(21.0), 21))


def test_the_weights_follow_the_fit_and_the_background_is_subtracted() -> None:
    values = np.full((8, 8), 7.0)
    solver = _FixedSolver()
    peak = peak_of((50.0, 3.0, 4.0, 1.5, 1.5))
    fit = fit_image(image(values), ImageFit(peaks=(peak,), refits=2), solver, background=2.0)
    first, *later = solver.problems
    assert len(later) == 2
    np.testing.assert_allclose(first.sigma, np.sqrt(7.0))
    expected = gaussian(*grid(8, 8), peak.values()).ravel() + 2.0
    for problem in later:
        np.testing.assert_allclose(problem.sigma, np.sqrt(expected), rtol=1e-14)
        np.testing.assert_array_equal(problem.values, 5.0)
    assert fit.chi2 == pytest.approx((((7.0 - expected) ** 2) / expected).sum(), rel=1e-12)
    assert (fit.dof, fit.sigma, fit.success) == (64 - 5, None, False)


def test_an_image_with_a_sigma_is_fitted_once_without_its_masked_points() -> None:
    masked = np.zeros((8, 8), dtype=np.bool_)
    masked[2, 3] = True
    values = np.where(masked, np.nan, -4.0)
    sigma = np.random.default_rng(71).uniform(1.0, 2.0, (8, 8))
    solver = _FixedSolver()
    step = ImageFit(peaks=(peak_of((50.0, 3.0, 4.0, 1.5, 1.5)),), weights="sigma")
    fit_image(image(values, sigma=sigma, masked=masked), step, solver)
    (problem,) = solver.problems
    np.testing.assert_array_equal(problem.sigma, sigma[~masked])
    np.testing.assert_array_equal(problem.values, np.full(63, -4.0))


def test_a_fitted_background_is_used_and_its_missing_error_is_named() -> None:
    x, y = grid(40, 40)
    truth = (300.0, 19.0, 20.0, 2.5, 3.0)
    under = 20.0 + 0.2 * (x - 19.5) + 0.01 * (y - 19.5) ** 2
    counts = np.random.default_rng(72).poisson(gaussian(x, y, truth) + under)
    plane = image(counts.astype(np.float64))
    region = RectangleRegion(axis_lo=4.0, axis_hi=36.0, row_lo=5.0, row_hi=33.0)
    surface = fit_surface(plane, SurfaceFit(exclude=(region,)))
    fit = fit_image(plane, ImageFit(peaks=(start_of(truth),)), _SOLVER, background=surface)
    assert _kinds(fit) == {"background_error_left_out"}
    assert fit.sigma is not None
    assert (np.abs(np.array(fit.peaks[0].values()) - truth) < 4 * np.array(fit.sigma[0])).all()


def test_requests_that_do_not_suit_the_image_are_refused() -> None:
    peak = peak_of((9.0, 2.0, 2.0, 1.0, 1.0))
    plain, by_sigma = ImageFit(peaks=(peak,)), ImageFit(peaks=(peak,), weights="sigma")
    ones, solver = np.ones((4, 4)), _FixedSolver()
    other = SignalMap.model_validate(
        {name: getattr(image(ones), name) for name in SignalMap.model_fields} | {"axis_unit": "eV"}
    )
    cases = [
        (image(-ones), plain, "no raw counts"),
        (image(ones), by_sigma, "independent uncertainties"),
        (image(ones, sigma=ones, sigma_correlated=True), by_sigma, "independent uncertainties"),
        (image(np.ones((2, 2))), plain, "4 usable points are too few for 5"),
        (image(np.ones((2, 3))), plain.model_copy(update={"rotation": "free"}), "too few for 6"),
        (other, plain.model_copy(update={"over_transfer": True}), "the axis in 'eV'"),
        (other, plain.model_copy(update={"rotation": "free"}), "the axis in 'eV'"),
    ]
    for plane, step, message in cases:
        with pytest.raises(PrepInputError, match=message):
            fit_image(plane, step, solver)
    assert fit_image(image(np.ones((2, 3))), plain, solver).dof == 1
    assert fit_image(other, plain, solver).source == content_hash(other)
    assert image_rows(other).unit == "px"
    for wrong in ({"peaks": (peak, peak)}, {"over_transfer": True}):
        with pytest.raises(ValidationError, match="needs one peak"):
            ImageFit.model_validate({"peaks": (peak,), "rotation": "free"} | wrong)


def test_a_width_the_engine_ends_at_with_a_minus_is_the_same_peak() -> None:
    """From a start 30 points wide the engine ends at a negative width; signs must not remain."""
    x, y = (part.ravel() for part in grid(20, 20))
    truth = (90.0, 9.0, 10.0, 1.5, 2.0)
    near, *far = (
        _SOLVER.solve_image(
            ImageProblem(
                x=x,
                y=y,
                values=gaussian(x, y, truth),
                sigma=np.full(400, 0.5),
                peaks=(peak_of((height, 9.0, 10.4, width, width)),),
            )
        )
        for height, width in ((90.0, 1.8), (90.0, 30.0), (300.0, 30.0), (20.0, 15.0))
    )
    assert near.covariance is not None
    for outcome in far:
        np.testing.assert_allclose(outcome.peaks[0].values(), truth, rtol=1e-6)
        assert outcome.covariance is not None
        np.testing.assert_allclose(outcome.covariance, near.covariance, rtol=1e-4, atol=1e-9)


def test_the_engine_adapter_orders_its_covariance() -> None:
    x, y = (part.ravel() for part in grid(20, 20))
    first, second = (90.0, 6.0, 7.0, 1.5, 2.0), (60.0, 13.0, 12.0, 2.0, 1.2)
    values = gaussian(x, y, first) + gaussian(x, y, second)
    made = [
        _SOLVER.solve_image(
            ImageProblem(
                x=x, y=y, values=values, sigma=np.full(400, 0.5), peaks=(peak_of(a), peak_of(b))
            )
        )
        for a, b in ((first, second), (second, first))
    ]
    for outcome, order in zip(made, ((first, second), (second, first)), strict=True):
        for peak, numbers in zip(outcome.peaks, order, strict=True):
            np.testing.assert_allclose(peak.values(), numbers, rtol=1e-6)
        slopes = []
        for k in range(10):
            up, down = np.ravel(order), np.ravel(order)
            up[k] += 1e-5
            down[k] -= 1e-5
            parts = [
                gaussian(x, y, tuple(p[:5])) + gaussian(x, y, tuple(p[5:])) for p in (up, down)
            ]
            slopes.append((parts[0] - parts[1]) / 2e-5 / 0.5)
        wanted = np.linalg.inv(np.array(slopes) @ np.array(slopes).T)
        assert outcome.covariance is not None
        np.testing.assert_allclose(outcome.covariance, wanted, rtol=1e-4, atol=1e-7)


def test_an_unidentified_width_has_no_error() -> None:
    """All counts in one point fix no width; the fit still tells that the peak is too narrow."""
    values = np.full((9, 9), 2.0)
    values[4, 4] = 500.0
    start = peak_of((400.0, 4.2, 3.9, 0.6, 0.6))
    fit = fit_image(image(values), ImageFit(peaks=(start,)), _SOLVER, background=2.0)
    assert {"narrow_peak", "errors_withheld"} <= _kinds(fit)
    assert (fit.sigma, fit.covariance) == (None, None)


def test_a_refusal_of_the_engine_is_a_typed_error() -> None:
    points = np.arange(3.0)
    problem = ImageProblem(
        x=points, y=points, values=points, sigma=np.zeros(3), peaks=(peak_of((1.0,) * 5),)
    )
    with pytest.raises(FitError, match="could not fit the image"):
        _SOLVER.solve_image(problem)


def test_core_and_the_oracle_end_at_the_same_peaks_and_covariance() -> None:
    """Two overlapping peaks with noise: the two implementations of the port share no code."""
    x, y = (part.ravel() for part in grid(24, 24))
    peaks = ((90.0, 8.0, 9.0, 1.8, 2.4), (60.0, 14.0, 13.0, 2.2, 1.5))
    exact = gaussian(x, y, peaks[0]) + gaussian(x, y, peaks[1])
    sigma = np.sqrt(exact + 4.0)
    values = exact + np.random.default_rng(73).normal(0.0, sigma)
    start = tuple(start_of(numbers) for numbers in peaks)
    problem = ImageProblem(x=x, y=y, values=values, sigma=sigma, peaks=start)
    ours, oracle = _SOLVER.solve_image(problem), ScipyEngine().solve_image(problem)
    assert (ours.success, oracle.success) == (True, True)
    assert ours.engine.name == "spectrafit-core"
    assert ours.engine.name != oracle.engine.name
    assert ours.covariance is not None
    assert oracle.covariance is not None
    scale = np.sqrt(np.diag(np.array(oracle.covariance)))
    for one, other in zip(ours.peaks, oracle.peaks, strict=True):
        np.testing.assert_allclose(one.values(), other.values(), rtol=1e-5)
    correlation = np.array(ours.covariance) / np.outer(scale, scale)
    np.testing.assert_allclose(
        correlation, np.array(oracle.covariance) / np.outer(scale, scale), atol=1e-4
    )


def test_an_image_is_fitted_by_core_unless_another_solver_is_given() -> None:
    x, y = grid(16, 16)
    counts = np.random.default_rng(74).poisson(gaussian(x, y, (300.0, 7.0, 8.0, 1.6, 2.2)) + 2.0)
    plane = image(counts.astype(np.float64))
    step = ImageFit(peaks=(start_of((300.0, 7.0, 8.0, 1.6, 2.2)),))
    assert isinstance(default_image_solver(), CoreEngine)
    assert fit_image(plane, step, background=2.0) == fit_image(plane, step, _SOLVER, background=2.0)
    assert fit_image(plane, step, _FixedSolver()).engine.name == "fixed"


def _small_problem() -> ImageProblem:
    # one exact peak in 12 x 12 points
    x, y = (part.ravel() for part in grid(12, 12))
    numbers = (50.0, 5.0, 6.0, 1.5, 2.0)
    return ImageProblem(
        x=x,
        y=y,
        values=gaussian(x, y, numbers),
        sigma=np.full(144, 0.5),
        peaks=(peak_of(numbers),),
    )


def _plant(monkeypatch: pytest.MonkeyPatch, changed: Callable[[_Result], _Result]) -> None:
    # let core fit, then change what it returns
    fit = spectrafit_core.fit

    def planted(graph: spectrafit_core.FitGraph, data: spectrafit_core.MeasurementData) -> _Result:
        return changed(fit(graph, data))

    monkeypatch.setattr(spectrafit_core, "fit", planted)


@pytest.mark.parametrize(
    ("kind", "passed_on"),
    [
        ("parameter_unidentified", False),
        ("covariance_ill_conditioned", False),
        ("parameter_poorly_determined", True),
    ],
)
def test_a_covariance_core_calls_unusable_is_not_passed_on(
    monkeypatch: pytest.MonkeyPatch, kind: _CoreWarning, *, passed_on: bool
) -> None:
    warning = ResultWarning(kind=kind, message="planted")
    _plant(monkeypatch, lambda result: result.model_copy(update={"warnings": [warning]}))
    outcome = _SOLVER.solve_image(_small_problem())
    assert (outcome.covariance is not None) is passed_on


@pytest.mark.parametrize("entry", [None, float("nan"), float("inf"), 0.0, -1.0])
def test_a_covariance_without_five_positive_variances_is_not_passed_on(
    monkeypatch: pytest.MonkeyPatch, entry: float | None
) -> None:
    def changed(result: _Result) -> _Result:
        assert result.covariance is not None
        rows = [list(row) for row in result.covariance]
        rows[2][2] = entry
        return result.model_copy(update={"covariance": rows})

    _plant(monkeypatch, changed)
    assert _SOLVER.solve_image(_small_problem()).covariance is None


@pytest.mark.parametrize(
    ("name", "value"),
    [("sigma_x", 0.0), ("sigma_y", 0.0), ("center_x", float("nan")), ("amplitude", float("inf"))],
)
def test_an_end_point_that_is_no_peak_is_a_typed_error(
    monkeypatch: pytest.MonkeyPatch, name: str, value: float
) -> None:
    def changed(result: _Result) -> _Result:
        key = f"peak0.{name}"
        moved = result.parameters[key].model_copy(update={"value": value})
        return result.model_copy(update={"parameters": {**result.parameters, key: moved}})

    _plant(monkeypatch, changed)
    with pytest.raises(FitError, match="no peak"):
        _SOLVER.solve_image(_small_problem())


def test_the_verdict_of_core_is_passed_on(monkeypatch: pytest.MonkeyPatch) -> None:
    changes = {"success": False, "message": "stopped"}
    _plant(monkeypatch, lambda result: result.model_copy(update=changes))
    outcome = _SOLVER.solve_image(_small_problem())
    assert (outcome.success, outcome.message) == (False, "stopped")
