"""The warning about a peak that lies at an angle and is fitted without one.

The reference is written here: the score by a least-squares solution on central differences, and the
detection rate from the image without noise. It shares no code with `spectrafit.modules.image_fit`.
"""

import math
from functools import partial
from statistics import NormalDist
from typing import Final

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tests import image_runs
from tests.image_fixtures import Array, image
from tests.image_runs import (
    EMISSION,
    FEATURES,
    INCIDENT,
    fit_plane,
    gaussian,
    grid,
    judged,
    load_record,
    misses,
    moved,
    other_figures,
    peak_of,
    record_of,
    replicates,
)

from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting.engine import ImageOutcome, ImageProblem, PeakShape
from spectrafit.fitting.types import EngineInfo
from spectrafit.modules import image_fit
from spectrafit.modules.image_common import ImageWarning
from spectrafit.modules.image_fit import ImageFit, ImageFitResult, fit_image
from spectrafit.modules.image_surface import SurfaceFit, fit_surface
from spectrafit.modules.map_region import RectangleRegion
from spectrafit.project.maps import SignalMap

_ALARMS: Final = 0.005
"""The chance of a false alarm per fit."""

_UNIT: Final = tuple(tuple(float(i == j) for j in range(10)) for i in range(10))


class _Watched:
    """The engine, with its last problem and answer kept.

    Attributes:
        problem (ImageProblem | None): The last problem.
        outcome (ImageOutcome | None): The last answer.
    """

    def __init__(self) -> None:
        self.problem: ImageProblem | None = None
        self.outcome: ImageOutcome | None = None

    def solve_image(self, problem: ImageProblem) -> ImageOutcome:
        self.problem = problem
        self.outcome = CoreEngine().solve_image(problem)
        return self.outcome


class _Still:
    """An engine that ends where it starts, with the verdict and the covariance it is given."""

    def __init__(self, *, success: bool = True, covariance: bool = True) -> None:
        self._success = success
        self._covariance = covariance

    def solve_image(self, problem: ImageProblem) -> ImageOutcome:
        n = 5 * len(problem.peaks)
        return ImageOutcome(
            engine=EngineInfo(name="still", version="1"),
            success=self._success,
            message="as given",
            peaks=problem.peaks,
            covariance=tuple(row[:n] for row in _UNIT[:n]) if self._covariance else None,
        )


def _turned(fit: ImageFitResult) -> list[ImageWarning]:
    return [warning for warning in fit.warnings if warning.kind == "turned_peak"]


def _score(problem: ImageProblem, outcome: ImageOutcome, which: int) -> float:
    # the residuals along the cross term of one peak, after the part that the columns of all fitted
    # parameters explain is taken from it, in standard deviations
    numbers = np.array([peak.values() for peak in outcome.peaks])
    x, y = np.asarray(problem.x), np.asarray(problem.y)

    def model(at: Array) -> Array:
        return np.sum([gaussian(x, y, tuple(row)) for row in at], axis=0)

    columns = []
    for k in range(numbers.size):
        step = 1e-5 * numbers[k // 5, 3 if k % 5 else 0]
        up, down = numbers.copy(), numbers.copy()
        up[k // 5, k % 5] += step
        down[k // 5, k % 5] -= step
        columns.append((model(up) - model(down)) / problem.sigma)
    fitted = np.column_stack([column / np.linalg.norm(column) for column in columns])
    _, row, axis, _, _ = numbers[which]
    term = (x - row) * (y - axis) * gaussian(x, y, tuple(numbers[which])) / problem.sigma
    term /= np.linalg.norm(term)
    own = term - fitted @ np.linalg.lstsq(fitted, term, rcond=None)[0]
    return float(own @ ((problem.values - model(numbers)) / problem.sigma) / np.linalg.norm(own))


def _no_scores(points: object, sigma: Array, peaks: tuple[PeakShape, ...]) -> tuple[float, ...]:
    # the test for a turn, taken out
    del points, sigma
    return (0.0,) * len(peaks)


_SIDE: Final = 20
_LEVEL: Final = 3.0


def _expected(height: float, ratio: float, degrees: float, centre: Array) -> Array:
    # a peak with the mean width 2.2 on 3 counts in 20 x 20 points
    numbers = (height, float(centre[0]), float(centre[1]), 2.2 / ratio**0.5, 2.2 * ratio**0.5)
    return gaussian(*grid(_SIDE, _SIDE), numbers, degrees) + _LEVEL


def _drawn(height: float, ratio: float, degrees: float, number: int) -> SignalMap:
    rng = np.random.default_rng([788, round(height), round(1e3 * ratio), round(degrees), number])
    expected = _expected(height, ratio, degrees, rng.uniform(9.0, 10.0, 2))
    return image(rng.poisson(expected).astype(np.float64))


def _step(height: float) -> ImageFit:
    return ImageFit(peaks=(peak_of((0.8 * height, 9.9, 9.1, 2.5, 2.0)),))


def _straight(height: float, ratio: float, degrees: float, number: int) -> ImageFitResult:
    return fit_image(_drawn(height, ratio, degrees, number), _step(height), background=_LEVEL)


def _found(height: float, ratio: float, degrees: float, n: int) -> int:
    # in how many of n images the warning comes
    return sum(bool(_turned(_straight(height, ratio, degrees, k))) for k in range(n))


def _rate(height: float, ratio: float, degrees: float) -> float:
    # the chance of the warning by theory: the score of the image without noise is its mean, and its
    # standard deviation is 1
    engine = _Watched()
    expected = _expected(height, ratio, degrees, np.array([9.5, 9.5]))
    fit_image(image(expected), _step(height), engine, background=_LEVEL)
    assert engine.problem is not None
    assert engine.outcome is not None
    mean, normal = _score(engine.problem, engine.outcome, 0), NormalDist()
    limit = normal.inv_cdf(1.0 - _ALARMS / 2.0)
    return normal.cdf(mean - limit) + normal.cdf(-mean - limit)


def _slack(rate: float, n: int) -> float:
    # four standard errors of a rate, and half an image
    return 4.0 * math.sqrt(rate * (1.0 - rate) / n) + 0.5 / n


def _assert_found_as_often_as_theory_says(
    height: float, ratio: float, degrees: float, n: int
) -> float:
    rate, found = _rate(height, ratio, degrees), _found(height, ratio, degrees, n) / n
    assert found == pytest.approx(rate, abs=_slack(rate, n) + 0.02)
    return found


def _scene(name: str) -> tuple[SignalMap, ImageFit, float]:
    # an image with noise, what is fitted to it, and the constant background
    x, y = grid(24, 28)
    one, two = (90.0, 9.0, 9.5, 2.5, 2.24), (70.0, 14.0, 14.5, 2.0, 2.4)
    rng = np.random.default_rng(sum(map(ord, name)))
    start = tuple(peak_of(numbers) for numbers in ((80.0, 9.3, 9.0, 2.3, 2.3), two))
    if name == "over_transfer":
        turned = gaussian(x, x - y + 10.0, (90.0, 11.0, 9.0, 2.5, 2.24), 40.0) + 2.0
        step = ImageFit(peaks=(peak_of((80.0, 11.2, 9.2, 2.3, 2.3)),), over_transfer=True)
        plane = image(rng.poisson(turned).astype(np.float64), axis=np.arange(28.0) - 10.0)
        return plane, step, 2.0
    if name == "two peaks":
        both = gaussian(x, y, one, 40.0) + gaussian(x, y, two, 25.0) + 2.0
        return image(rng.poisson(both).astype(np.float64)), ImageFit(peaks=start), 2.0
    exact = gaussian(x, y, one, 40.0) + 2.0
    if name == "counts":
        return image(rng.poisson(exact).astype(np.float64)), ImageFit(peaks=start[:1]), 2.0
    sigma = np.exp(0.05 * (x - 9.0) - 0.04 * y + 0.01 * x * y) + 2.0
    masked: npt.NDArray[np.bool_] = (x > 9.0) & (y > 11.0) & (x + y < 26.0)
    plane = image(np.where(masked, np.nan, rng.normal(exact, sigma)), sigma=sigma, masked=masked)
    return plane, ImageFit(peaks=start[:1], weights="sigma"), 2.0


@pytest.mark.parametrize("name", ["counts", "sigma and mask", "two peaks", "over_transfer"])
def test_the_warning_comes_at_the_quantile_of_the_score(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """The allowed chance is set just above and just below the one that belongs to the reference.

    Several peaks share the chance, so each has its part of it, for a score of either sign.
    """
    plane, step, level = _scene(name)
    engine = _Watched()
    fit_image(plane, step, engine, background=level)
    assert engine.problem is not None
    assert engine.outcome is not None
    n = len(step.peaks)
    scores = [_score(engine.problem, engine.outcome, which) for which in range(n)]
    assert [score > 0.0 for score in scores] == [True, False][:n]
    for which, score in enumerate(scores):
        chance = 2.0 * n * (1.0 - NormalDist().cdf(abs(score)))
        assert chance > 1e-9
        told = []
        for factor in (1.0 - 1e-4, 1.0 + 1e-4):
            monkeypatch.setattr(image_fit, "_FALSE_ALARMS", chance * factor)
            fit = fit_image(plane, step, background=level)
            told.append(any(f"peak {which + 1} may lie" in w.message for w in _turned(fit)))
        assert told == [False, True]


def test_the_chance_of_a_false_alarm_is_the_one_decided() -> None:
    assert image_fit._FALSE_ALARMS == _ALARMS  # noqa: SLF001  # the chance of a false alarm


@pytest.mark.parametrize(
    ("height", "least", "most"), [(100.0, 0.9, 1.0), (30.0, 0.1, 0.4), (300.0, 0.999, 1.0)]
)
def test_an_oval_peak_at_45_degrees_is_found_as_often_as_theory_says(
    height: float, least: float, most: float
) -> None:
    """Ratio of the widths 0.9; at 30 counts most images do not show the turn."""
    assert least <= _rate(height, 0.9, 45.0) <= most
    _assert_found_as_often_as_theory_says(height, 0.9, 45.0, 60)


def test_the_check_fails_when_the_warning_is_taken_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(image_fit, "_turn_scores", _no_scores)
    with pytest.raises(AssertionError):
        _assert_found_as_often_as_theory_says(100.0, 0.9, 45.0, 20)


@pytest.mark.nightly
@pytest.mark.parametrize(
    ("height", "ratio", "degrees"),
    [(100.0, 0.9, 45.0), (30.0, 0.9, 45.0), (300.0, 0.9, 45.0), (100.0, 0.8, 15.0)],
)
def test_the_detection_rate_in_many_images(height: float, ratio: float, degrees: float) -> None:
    _assert_found_as_often_as_theory_says(height, ratio, degrees, 1500)


@pytest.mark.parametrize("ratio", [1.0, 0.7])
def test_a_round_and_a_straight_peak_are_hardly_ever_called_turned(ratio: float) -> None:
    """At a true rate of 1 %, more than 9 of 200 images come with a chance of 1e-4."""
    assert _found(100.0, ratio, 0.0, 200) <= 9


@pytest.mark.nightly
@pytest.mark.parametrize("height", [30.0, 300.0])
@pytest.mark.parametrize("ratio", [1.0, 0.9, 0.5])
def test_at_most_one_false_alarm_in_a_hundred_fits(height: float, ratio: float) -> None:
    """Expected are 20 of 4000; the bound of 40 lies 4.5 standard errors above."""
    assert _found(height, ratio, 0.0, 4000) <= 40


@pytest.mark.nightly
def test_at_most_one_false_alarm_in_a_hundred_planes_with_three_features() -> None:
    """The three features of a plane share the chance, over the energy transfer."""
    rng = np.random.default_rng(789)
    assert sum(bool(_turned(fit_plane(rng))) for _ in range(1500)) <= 15


def test_only_the_turned_one_of_three_features_is_named() -> None:
    """The second feature of the three-feature plane, turned; its score is about 13.

    Next to a peak with a far larger score its neighbours can be named too; the message says so.
    """
    x, out = np.meshgrid(INCIDENT, EMISSION, indexing="ij")
    rng = np.random.default_rng(790)
    exact = 1.0 + np.sum(
        [
            gaussian(x, x - out, (*numbers[:3], 1.0, 0.9) if turn else numbers, turn)
            for numbers, turn in zip(FEATURES, (0.0, 45.0, 0.0), strict=True)
        ],
        axis=0,
    )
    step = ImageFit(peaks=tuple(peak_of(numbers) for numbers in FEATURES), over_transfer=True)
    for _ in range(10):
        counts = rng.poisson(exact).astype(np.float64)
        fit = fit_image(image(counts, rows=INCIDENT, axis=EMISSION), step, background=1.0)
        (warning,) = _turned(fit)
        assert warning.message.startswith("peak 2 may lie at an angle")
        assert "too small or a turned peak beside it can look the same" in warning.message


@pytest.mark.parametrize("name", ["counts", "sigma and mask", "two peaks", "over_transfer"])
def test_the_warning_changes_no_number(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """With the test taken out the result is the same bit for bit, but for the warning."""
    plane, step, level = _scene(name)
    fit = fit_image(plane, step, background=level)
    assert fit.sigma is not None
    assert None not in {cell for row in fit.sigma for cell in row}
    others = tuple(warning for warning in fit.warnings if warning.kind != "turned_peak")
    assert len(others) < len(fit.warnings)
    monkeypatch.setattr(image_fit, "_turn_scores", _no_scores)
    without = fit_image(plane, step, background=level)
    assert (
        without.model_dump_json() == fit.model_copy(update={"warnings": others}).model_dump_json()
    )


@pytest.mark.parametrize(
    ("over_transfer", "n_peaks", "one_unit", "advice"),
    [
        (False, 1, True, "rotation='free' fits the angle; if that fit finds no angle, keep it"),
        (False, 2, True, "rotation='free' with the other peaks masked, if they lie well apart,"),
        (
            True,
            1,
            True,
            (
                "There is no direct check over the energy transfer: rotation='free' needs"
                " over_transfer off."
            ),
        ),
        (True, 2, True, "rotation='free' needs one peak and over_transfer off."),
        (False, 1, False, "needs the rows and the axis in one unit"),
        (False, 2, False, "needs one peak and the rows and the axis in one unit"),
    ],
)
def test_the_message_offers_what_the_fit_allows(
    n_peaks: int, advice: str, *, over_transfer: bool, one_unit: bool
) -> None:
    """Every combination of coordinates, number of peaks and units.

    Two units with ``over_transfer`` are left out: `fit_image` refuses them.
    """
    x, y = grid(24, 24)
    places = ((8.0, 8.0), (16.0, 16.0))[:n_peaks]
    across = x - y if over_transfer else y
    values = np.sum([gaussian(x, across, (90.0, *at, 2.6, 2.0), 45.0) for at in places], axis=0)
    ones = image(values, sigma=np.ones_like(values))
    fields = {name: getattr(ones, name) for name in SignalMap.model_fields}
    plane = SignalMap.model_validate(fields | {"axis_unit": "px" if one_unit else "eV"})
    peaks = tuple(peak_of((90.0, *at, 2.3, 2.3)) for at in places)
    step = ImageFit(peaks=peaks, weights="sigma", over_transfer=over_transfer)
    told = _turned(fit_image(plane, step, _Still()))
    assert len(told) == n_peaks
    for number, warning in enumerate(told, start=1):
        assert warning.message.startswith(f"peak {number} may lie at an angle: the residuals")
        assert "widths and their errors can then be wrong" in warning.message
        assert "Another shape of the peak, a peak that the model misses, a wrong background or" in (
            warning.message
        )
        assert advice in warning.message
        assert ("fits the angle; if that fit" in warning.message) is (
            one_unit and not over_transfer
        )
        assert ("do not show whether this peak is turned" in warning.message) is over_transfer


def test_a_straight_peak_over_the_transfer_lies_at_an_angle_on_the_plain_axes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fit with ``over_transfer`` off cannot tell a false alarm from a turned peak.

    A round peak of the width w over the transfer has the variances w² and 2 w² and the covariance
    w² on the plain axes: an ellipse with the widths 0.618 w and 1.618 w at -31.7 degrees.
    """
    x, out = grid(28, 28)
    rng = np.random.default_rng(792)
    values = rng.poisson(gaussian(x, x - out, (300.0, 13.0, 0.5, 2.2, 2.2)) + 3.0)
    plane = image(values.astype(np.float64))
    over = ImageFit(peaks=(peak_of((250.0, 13.2, 0.3, 2.0, 2.0)),), over_transfer=True)
    assert _turned(fit_image(plane, over, background=3.0)) == []
    monkeypatch.setattr(image_fit, "_FALSE_ALARMS", 1.0 - 1e-9)
    (alarm,) = _turned(fit_image(plane, over, background=3.0))
    assert "a peak that is straight over the transfer lies at an angle too" in alarm.message
    assert "keep it" not in alarm.message
    plain = ImageFit(peaks=(peak_of((250.0, 13.2, 12.3, 1.8, 3.0)),), rotation="free")
    fit = fit_image(plane, plain, background=3.0)
    assert fit.warnings == ()
    assert fit.angle == pytest.approx(-31.7, abs=2.0)
    assert fit.peaks[0].row_width == pytest.approx(0.618 * 2.2, rel=0.05)
    assert fit.peaks[0].axis_width == pytest.approx(1.618 * 2.2, rel=0.05)


def _exact(numbers: tuple[float, ...], keep: npt.NDArray[np.bool_] | None = None) -> SignalMap:
    # a turned peak without noise
    values = gaussian(*grid(21, 21), numbers, 45.0)
    masked = None if keep is None else ~keep
    return image(values, sigma=np.ones_like(values), masked=masked)


_TILTED: Final = (90.0, 10.0, 10.0, 2.6, 2.0)


@pytest.mark.parametrize(
    ("success", "covariance", "told"),
    [(True, True, 1), (True, False, 0), (False, True, 0), (False, False, 0)],
)
def test_only_a_fit_that_succeeded_and_has_errors_is_tested(
    told: int, *, success: bool, covariance: bool
) -> None:
    step = ImageFit(peaks=(peak_of((90.0, 10.0, 10.0, 2.3, 2.3)),), weights="sigma")
    solver = _Still(success=success, covariance=covariance)
    assert len(_turned(fit_image(_exact(_TILTED), step, solver))) == told


def test_a_false_alarm_leaves_a_fit_of_the_recovery_runs_usable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With an allowed chance of nearly 1 the warning comes in each fit; the stored fits stay."""
    monkeypatch.setattr(image_fit, "_FALSE_ALARMS", 1.0 - 1e-9)
    assert _found(100.0, 1.0, 0.0, 1) == 1
    sample = load_record().runs["peak"].sample
    numbers = tuple(sample)[:3]
    assert moved(replicates("peak", numbers), [sample[k] for k in numbers]) == []


def test_a_run_with_too_many_alarms_or_with_none_fails() -> None:
    """The stored runs pass; 1 and 20 of 2000 are the last counts allowed."""
    for run in ("peak", "plane"):
        record = load_record().runs[run]
        assert record.turned is not None
        for turned, passes in ((1, True), (20, True), (0, False), (21, False), (None, False)):
            lines = misses(run, record.model_copy(update={"turned": turned}))
            wanted = [] if passes else [f"{run}: {turned} fits called turned, not 1 to 20"]
            assert lines == wanted
        far = record.model_copy(update={"turned": record.turned + 3})
        assert other_figures(far, record) == [
            f"{far.turned} fits called turned against {record.turned}"
        ]
        near = record.model_copy(update={"turned": record.turned + 2})
        assert other_figures(near, record) == []


def test_a_run_of_peaks_turned_by_a_degree_and_a_half_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Such a turn keeps every bound; 60 of its images hold more alarms than 2000 may."""
    monkeypatch.setattr(image_runs, "gaussian", partial(gaussian, degrees=1.5))
    made = record_of("peak", judged("peak", range(60)))
    assert (made.n, made.unusable) == (60, 0)
    whole = load_record().runs["peak"].model_copy(update={"turned": made.turned})
    assert misses("peak", whole) == [f"peak: {made.turned} fits called turned, not 1 to 20"]


def test_a_run_with_the_warning_taken_out_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(image_fit, "_turn_scores", _no_scores)
    made = record_of("peak", judged("peak", range(5)))
    whole = load_record().runs["peak"].model_copy(update={"turned": made.turned})
    assert misses("peak", whole) == ["peak: 0 fits called turned, not 1 to 20"]


def test_points_that_cannot_show_a_turn_give_no_warning() -> None:
    """On the two lines through the centre the cross term is 0; far outside the image all is."""
    x, y = grid(21, 21)
    start = peak_of((90.0, 10.0, 10.0, 2.3, 2.3))
    step = ImageFit(peaks=(start,), weights="sigma")
    cross = _exact(_TILTED, (x == 10.0) | (y == 10.0))
    assert _turned(fit_image(cross, step, _Still())) == []
    outside = start.model_copy(update={"row_centre": 1e4})
    step = ImageFit(peaks=(outside,), weights="sigma")
    assert _turned(fit_image(_exact(_TILTED), step, _Still())) == []


def test_a_fit_with_an_angle_is_not_called_turned() -> None:
    step = ImageFit(peaks=(peak_of((90.0, 10.0, 10.0, 2.3, 2.0)),), weights="sigma")
    free = fit_image(_exact(_TILTED), step.model_copy(update={"rotation": "free"}), _Still())
    assert _turned(free) == []
    assert _turned(fit_image(_exact(_TILTED), step, _Still())) != []


def _both_ways(ratio: float, degrees: float, number: int) -> tuple[set[str], set[str]]:
    # the warnings with a free angle and without one, about the same image of 100 counts
    plane, step = _drawn(100.0, ratio, degrees, number), _step(100.0)
    free = fit_image(plane, step.model_copy(update={"rotation": "free"}), background=_LEVEL)
    none = fit_image(plane, step, background=_LEVEL)
    return {w.kind for w in free.warnings}, {w.kind for w in none.warnings}


def test_a_round_peak_is_not_sent_back_and_forth_between_the_two_messages() -> None:
    """The free fit says that a round peak has no angle and offers a fit without; that one is quiet.

    A false alarm there ends too: its message says to keep the free fit if that finds no angle.
    """
    pairs = [_both_ways(1.0, 0.0, number) for number in range(30)]
    assert [free for free, _ in pairs] == [{"undetermined_rotation"}] * 30
    assert sum("turned_peak" in none for _, none in pairs) <= 3
    turned = fit_image(
        _exact(_TILTED),
        ImageFit(peaks=(peak_of((90.0, 10.0, 10.0, 2.3, 2.3)),), weights="sigma"),
        _Still(),
    )
    (warning,) = _turned(turned)
    assert "if that fit finds no angle, keep it, because it withholds the errors" in warning.message


def test_who_takes_a_turned_peak_for_a_straight_one_is_warned() -> None:
    """Ratio 0.9 at 45 degrees: the free fit often finds no angle, and its message is misread."""
    misled = [none for free, none in (_both_ways(0.9, 45.0, k) for k in range(30)) if free]
    assert len(misled) >= 10
    assert sum("turned_peak" in none for none in misled) >= 0.7 * len(misled)


@settings(max_examples=30, deadline=None)
@given(
    row=st.floats(-6.0, 6.0),
    column=st.floats(-6.0, 6.0),
    height=st.floats(-3.0, 8.0),
    swapped=st.booleans(),
)
def test_the_score_does_not_depend_on_the_units(
    row: float, column: float, height: float, *, swapped: bool
) -> None:
    """Units of the axes over 12 decades each and of the height over 11, and the axes exchanged."""

    def told(units: tuple[float, float, float], *, swap: bool) -> float:
        rows, columns, tall = units
        exact, at = _exact(_TILTED).plane() * tall, np.arange(21.0)
        axes = (columns * at, rows * at) if swap else (rows * at, columns * at)
        plane = image(exact, sigma=np.full_like(exact, tall), rows=axes[0], axis=axes[1])
        sizes = (columns, rows) if swap else (rows, columns)
        centre, width = (10.0 * size for size in sizes), (2.3 * size for size in sizes)
        step = ImageFit(peaks=(peak_of((90.0 * tall, *centre, *width)),), weights="sigma")
        (warning,) = _turned(fit_image(plane, step, _Still()))
        return float(warning.message.split(" standard deviations")[0].rsplit(" ", 1)[1])

    units = (10.0**row, 10.0**column, 10.0**height)
    assert told(units, swap=swapped) == pytest.approx(told((1.0, 1.0, 1.0), swap=False), rel=0.01)


def test_a_fitted_background_does_not_raise_the_alarm() -> None:
    """A surface of degree 2 is fitted beside a round peak; its error is no turn of the peak."""
    x, y = grid(40, 40)
    truth = (300.0, 19.0, 20.0, 2.5, 2.5)
    exact = gaussian(x, y, truth) + 20.0 + 0.2 * (x - 19.5) + 0.02 * (x - 19.5) * (y - 19.5)
    region = RectangleRegion(axis_lo=5.0, axis_hi=35.0, row_lo=4.0, row_hi=34.0)
    rng, found = np.random.default_rng(791), 0
    for _ in range(30):
        plane = image(rng.poisson(exact).astype(np.float64))
        surface = fit_surface(plane, SurfaceFit(exclude=(region,)))
        step = ImageFit(peaks=(peak_of(truth),))
        found += bool(_turned(fit_image(plane, step, background=surface)))
    assert found <= 3
