"""Errors of 2-D Gaussians, above all with an angle: right where they exist, else None and a reason.

The reference is written here: its own formula of the turned peak, central differences for the
Jacobian and the inverse of the column-scaled normal matrix. It shares no code with
`spectrafit.modules.image_fit`.
"""

from typing import Final, Literal

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.image_fixtures import Array, every_cell, image, missed_bounds, recovery_of

from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting.engine import ImageOutcome, ImageProblem, PeakShape
from spectrafit.fitting.types import EngineInfo
from spectrafit.modules.image_fit import ImageFit, ImageFitResult, fit_image
from spectrafit.prep.base import PrepInputError
from spectrafit.project.maps import SignalMap

_UNIT: Final = tuple(tuple(float(i == j) for j in range(5)) for i in range(5))
"""A covariance an engine might give; the fit with an angle only asks whether there is one."""


class _Watched:
    """An engine whose last answer can be read after the fit.

    Attributes:
        last (ImageOutcome | None): The last answer.
    """

    def __init__(self) -> None:
        self._engine = CoreEngine()
        self.last: ImageOutcome | None = None

    def solve_image(self, problem: ImageProblem) -> ImageOutcome:
        self.last = self._engine.solve_image(problem)
        return self.last


class _Still:
    """An engine that ends where it starts, with the verdict and the covariance it is given."""

    def __init__(
        self, covariance: tuple[tuple[float, ...], ...] | None, *, success: bool = True
    ) -> None:
        self._covariance = covariance
        self._success = success

    def solve_image(self, problem: ImageProblem) -> ImageOutcome:
        return ImageOutcome(
            engine=EngineInfo(name="still", version="1"),
            success=self._success,
            message="as given",
            peaks=problem.peaks,
            covariance=self._covariance,
        )


def _peak(numbers: Array) -> PeakShape:
    height, row, column, across, along = map(float, numbers[:5])
    return PeakShape(
        amplitude=height, row_centre=row, axis_centre=column, row_width=across, axis_width=along
    )


def _height(x: Array, y: Array, numbers: Array) -> Array:
    # a peak from amplitude, two centres, two widths and the angle in degrees, as a quadratic form
    height, row, column, across, along, degrees = numbers
    t = np.deg2rad(degrees)
    first, second = np.cos(t) ** 2 / across**2, np.sin(t) ** 2 / along**2
    xx, yy = first + second, np.sin(t) ** 2 / across**2 + np.cos(t) ** 2 / along**2
    xy = np.sin(t) * np.cos(t) * (1.0 / across**2 - 1.0 / along**2)
    dx, dy = x - row, y - column
    return height * np.exp(-0.5 * (xx * dx**2 + 2.0 * xy * dx * dy + yy * dy**2))


def _jacobian(x: Array, y: Array, sigma: Array, peaks: Array, n_free: int) -> Array:
    # weighted central differences by the first n_free numbers of each peak (one row per peak);
    # one line per point of the image
    columns = []
    for peak in peaks:
        width = min(peak[3], peak[4])
        steps = [1e-4 * max(abs(peak[0]), 1e-9), *([1e-4 * width] * 4), 1e-3]
        for k in range(n_free):
            up, down = peak.copy(), peak.copy()
            up[k] += steps[k]
            down[k] -= steps[k]
            slope = (_height(x, y, up) - _height(x, y, down)) / (2.0 * steps[k])
            columns.append((slope / sigma).ravel())
    return np.column_stack(columns)


def _reference(jacobian: Array) -> tuple[Array, float]:
    # covariance by the scaled inverse, and the condition number of the scaled columns
    size = np.sqrt((jacobian**2).sum(axis=0))
    unit = jacobian / size
    return np.linalg.inv(unit.T @ unit) / np.outer(size, size), float(np.linalg.cond(unit))


def _found(fit: ImageFitResult) -> Array:
    assert fit.angle is not None
    return np.array([*fit.peaks[0].values(), fit.angle])


def _assert_equal(
    got: tuple[tuple[float | None, ...], ...] | None, wanted: Array, atol: float
) -> None:
    # equal in units of the reference errors, off-diagonal entries included
    root = np.sqrt(np.diag(wanted))
    np.testing.assert_allclose(
        every_cell(got) / np.outer(root, root), wanted / np.outer(root, root), rtol=0.0, atol=atol
    )


def _assert_no_errors_of_the_widths(fit: ImageFitResult, five: Array) -> None:
    # height and centres have the errors of a fixed angle; every entry of a width is None
    assert fit.sigma is not None
    assert fit.covariance is not None
    (sigma,) = fit.sigma
    assert (sigma[3:], len(sigma)) == ((None, None), 5)
    np.testing.assert_allclose(every_cell((sigma[:3],))[0], np.sqrt(np.diag(five))[:3], rtol=1e-5)
    assert [len(row) for row in fit.covariance] == [5] * 5
    assert {cell for row in fit.covariance[3:] for cell in row} == {None}
    assert {cell for row in fit.covariance for cell in row[3:]} == {None}
    _assert_equal(tuple(row[:3] for row in fit.covariance[:3]), five[:3, :3], 1e-5)


def _assert_no_errors(fit: ImageFitResult, reason: str) -> None:
    # no error of any kind, and one warning says why; none speaks of the angle alone
    assert (fit.sigma, fit.covariance, fit.angle_sigma) == (None, None, None)
    assert fit.angle is not None
    (message,) = (w.message for w in fit.warnings if w.kind == "errors_withheld")
    assert reason in message
    assert "undetermined_rotation" not in {w.kind for w in fit.warnings}


class _Scene:
    """An image of one turned peak whose sigma varies over it, so that all errors correlate."""

    def __init__(self, truth: Array, steps: tuple[float, float], scale: float = 1.0) -> None:
        shape = (26, 34)
        self.rows: Array = steps[0] * np.arange(float(shape[0]))
        self.axis: Array = steps[1] * np.arange(float(shape[1]))
        self.x, self.y = np.meshgrid(self.rows, self.axis, indexing="ij")
        u, v = np.meshgrid(
            np.linspace(-1, 1, shape[0]), np.linspace(-1, 1, shape[1]), indexing="ij"
        )
        self.sigma = scale * np.exp(1.5 * u - 1.0 * v + 3.0 * u * v)
        self.exact = _height(self.x, self.y, truth)

    def image(self, seed: int | None = None) -> SignalMap:
        noise = 0.0
        if seed is not None:
            noise = np.random.default_rng(seed).normal(0.0, self.sigma)
        return image(self.exact + noise, sigma=self.sigma, rows=self.rows, axis=self.axis)

    def reference(self, numbers: Array, n_free: int = 6) -> tuple[Array, float]:
        return _reference(_jacobian(self.x, self.y, self.sigma, numbers[None, :], n_free))


def _step(numbers: Array) -> ImageFit:
    return ImageFit(peaks=(_peak(numbers),), weights="sigma", rotation="free")


_STEPS: Final = (1.0, 0.4)
_OVAL: Final = np.array([100.0, 12.3, 6.6, 3.4, 1.7])


@pytest.mark.parametrize(("degrees", "swapped"), [(25.0, False), (-20.0, False), (40.0, True)])
def test_the_whole_covariance_with_the_angle_equals_the_reference(
    degrees: float, *, swapped: bool
) -> None:
    """All 36 entries, with a sigma that couples the angle to the peak and the centres to another.

    At 40 degrees the search ends near -50 with the two widths exchanged and is turned back.
    """
    scene, engine = _Scene(np.array([*_OVAL, degrees]), _STEPS), _Watched()
    start = _OVAL * [0.8, 1.05, 0.95, 0.9, 1.2]
    fit = fit_image(scene.image(81), _step(start), engine)
    assert (fit.success, fit.warnings) == (True, ())
    assert engine.last is not None
    assert (engine.last.peaks[0].row_width == fit.peaks[0].axis_width) is swapped
    found = _found(fit)
    np.testing.assert_allclose(found, [*_OVAL, degrees], rtol=0.1)
    wanted, _ = scene.reference(found)
    root = np.sqrt(np.diag(wanted))
    correlation = np.abs(wanted / np.outer(root, root))
    assert correlation[5, :5].max() > 0.2
    assert correlation[1, 2] > 0.2
    _assert_equal(fit.covariance, wanted, 1e-5)
    assert fit.sigma is not None
    np.testing.assert_allclose([*fit.sigma[0], fit.angle_sigma], root, rtol=1e-5)


@pytest.mark.parametrize(("step", "height"), [(0.02, 1e6), (0.01, 1e6), (0.001, 1e5)])
def test_a_good_peak_on_a_fine_grid_has_the_errors_of_the_reference(
    step: float, height: float
) -> None:
    """Widths of 4 and 2 points at 30 degrees: the scaled condition number is 2.5 at every step."""
    at = step * np.arange(32.0)
    x, y = np.meshgrid(at, at, indexing="ij")
    truth = np.array([height, 15.0 * step, 16.5 * step, 4.0 * step, 2.0 * step, 30.0])
    counts = np.random.default_rng(82).poisson(_height(x, y, truth) + 3.0).astype(np.float64)
    start = truth * [0.8, 0.97, 1.03, 0.9, 1.2, 0.0]
    fit = fit_image(
        image(counts, rows=at, axis=at),
        ImageFit(peaks=(_peak(start),), rotation="free"),
        background=3.0,
    )
    assert (fit.success, fit.warnings) == (True, ())
    found = _found(fit)
    sigma = np.sqrt(_height(x, y, found) + 3.0)
    wanted, condition = _reference(_jacobian(x, y, sigma, found[None, :], 6))
    assert condition < 3.0
    _assert_equal(fit.covariance, wanted, 2e-3)


def _hot_pixel(seed: int) -> tuple[Array, PeakShape]:
    # 2 counts everywhere but in one point, and start values there
    rng = np.random.default_rng(seed)
    counts = rng.poisson(np.full((16, 16), 2.0)).astype(np.float64)
    row, column = rng.integers(5, 11, 2)
    counts[row, column] = (500.0, 5000.0, 50000.0)[seed % 3]
    across, along = ((0.6, 0.6), (1.0, 0.8), (1.5, 1.2))[seed // 3 % 3]
    return counts, _peak(np.array([counts[row, column], row + 0.2, column - 0.1, across, along]))


def test_a_hot_pixel_with_a_free_rotation_has_no_errors_and_says_why() -> None:
    """All counts in one point fix no shape, whether core calls the fit a success or not.

    Core gives no covariance for most of these images; seed 2 is one where it gives one.
    """
    withheld = set()
    for seed in (0, 2, 3, 14, 42, 43, 48):
        counts, start = _hot_pixel(seed)
        engine = _Watched()
        step = ImageFit(peaks=(start,), rotation="free")
        fit = fit_image(image(counts), step, engine, background=2.0)
        assert engine.last is not None
        if engine.last.covariance is None:
            withheld.add(fit.success)
            _assert_no_errors(fit, "the engine gave no covariance")
        else:
            _assert_no_errors(fit, "do not fix the shape")
    assert withheld == {True, False}


@pytest.mark.parametrize("success", [True, False])
@pytest.mark.parametrize("along", [1.7, 3.4])
def test_without_a_covariance_of_the_engine_there_are_no_errors(
    along: float, *, success: bool
) -> None:
    """Two equal widths (3.4) are not called equal within errors that do not exist."""
    truth = np.array([*_OVAL[:4], along, 25.0])
    scene = _Scene(truth, _STEPS)
    solver = _Still(None, success=success)
    fit = fit_image(scene.image(), _step(truth), solver)
    straight = fit_image(
        scene.image(), _step(truth).model_copy(update={"rotation": "none"}), solver
    )
    assert fit.success is straight.success is success
    assert (straight.sigma, straight.covariance) == (None, None)
    _assert_no_errors(fit, "the engine gave no covariance")


def test_a_failed_fit_with_a_covariance_is_treated_as_without_rotation() -> None:
    """Only the covariance decides: both paths report errors and pass the verdict on."""
    truth = np.array([*_OVAL, 25.0])
    scene, solver = _Scene(truth, _STEPS), _Still(_UNIT, success=False)
    for rotation in ("none", "free"):
        step = _step(truth).model_copy(update={"rotation": rotation})
        fit = fit_image(scene.image(), step, solver)
        assert (fit.success, fit.sigma is None) == (False, False)


def test_points_that_do_not_fix_the_shape_give_no_errors() -> None:
    """Between two rows a width of 0.2 rows cannot be told from the height; a flat peak has none."""
    for height, across in ((100.0, 0.2), (0.0, 3.0)):
        truth = np.array([height, 12.5, 6.6, across, 2.0, 0.0])
        fit = fit_image(_Scene(truth, _STEPS).image(), _step(truth), _Still(_UNIT))
        _assert_no_errors(fit, "do not fix")


def test_the_limit_of_the_condition_number(monkeypatch: pytest.MonkeyPatch) -> None:
    """Errors exist up to the limit, for the five parameters and for the six with the angle."""
    truth = np.array([*_OVAL, 25.0])
    scene = _Scene(truth, _STEPS)

    def fitted(limit: float) -> ImageFitResult:
        monkeypatch.setattr("spectrafit.modules.image_fit.CONDITION_LIMIT", limit)
        return fit_image(scene.image(), _step(truth), _Still(_UNIT))

    found = _found(fitted(1e3))
    five, six = (scene.reference(found, n_free)[1] for n_free in (5, 6))
    assert five * 1.001 < six
    assert fitted(six * (1.0 + 1e-5)).angle_sigma is not None
    for limit in (six * (1.0 - 1e-5), five * (1.0 + 1e-5), five * (1.0 - 1e-5)):
        _assert_no_errors(fitted(limit), "do not fix")


def test_the_angle_is_left_out_below_five_errors_of_the_difference_of_the_widths() -> None:
    """The image sigma is scaled until the widths differ by just under and just over five errors."""
    truth = np.array([*_OVAL, 25.0])

    def fitted(scale: float) -> tuple[ImageFitResult, Array]:
        scene = _Scene(truth, _STEPS, scale)
        fit = fit_image(scene.image(), _step(truth), _Still(_UNIT))
        return fit, scene.reference(_found(fit), 5)[0]

    _, five = fitted(1.0)
    ratio = (_OVAL[3] - _OVAL[4]) / np.sqrt(five[3, 3] + five[4, 4] - 2.0 * five[3, 4])
    over, _ = fitted(ratio / 5.0 * (1.0 - 1e-3))
    assert over.angle_sigma is not None
    assert over.warnings == ()
    under, five = fitted(ratio / 5.0 * (1.0 + 1e-3))
    assert under.angle_sigma is None
    (warning,) = under.warnings
    assert warning.kind == "undetermined_rotation"
    assert "equal within 5 standard errors" in warning.message
    assert "the other errors hold for a fixed angle" in warning.message
    assert "too small for a round peak" in warning.message
    assert "known to be round or to lie along the rows and the axis, rotation='none'" in (
        warning.message
    )
    _assert_no_errors_of_the_widths(under, five)


def test_a_peak_with_two_equal_widths_keeps_the_errors_of_height_and_centre() -> None:
    """The derivative by the angle is zero there, which must not take the other errors away."""
    truth = np.array([100.0, 12.3, 6.6, 2.5, 2.5, 0.0])
    scene = _Scene(truth, _STEPS)
    fit = fit_image(scene.image(), _step(truth), _Still(_UNIT))
    (warning,) = fit.warnings
    assert "equal within 5 standard errors" in warning.message
    assert fit.angle_sigma is None
    _assert_no_errors_of_the_widths(fit, scene.reference(_found(fit), 5)[0])


def test_the_check_notices_widths_whose_errors_are_shown_after_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the withholding taken out, the check of the two tests above fails."""
    monkeypatch.setattr(
        "spectrafit.modules.image_fit._without_widths", lambda covariance: covariance
    )
    truth = np.array([100.0, 12.3, 6.6, 2.5, 2.5, 0.0])
    scene = _Scene(truth, _STEPS)
    fit = fit_image(scene.image(), _step(truth), _Still(_UNIT))
    assert [warning.kind for warning in fit.warnings] == ["undetermined_rotation"]
    with pytest.raises(AssertionError):
        _assert_no_errors_of_the_widths(fit, scene.reference(_found(fit), 5)[0])


def _drawn(number: int, ratio: float | None = None) -> tuple[ImageFitResult, Array, float]:
    # a free angle fitted to 100 counts at the top on 3 counts in 20 x 20 points, the true numbers
    # with the widths named as the fit names them, and the fitted difference of the widths in its
    # errors; the widths have the mean 2.2 and a ratio of 0.5 to 1 if none is given
    rng = np.random.default_rng([90, number])
    drawn = rng.uniform(0.5, 1.0) if ratio is None else ratio
    centre, degrees = rng.uniform(9.0, 10.0, 2), rng.uniform(-45.0, 45.0)
    truth = np.array([100.0, *centre, 2.2 / drawn**0.5, 2.2 * drawn**0.5, degrees])
    x, y = np.meshgrid(np.arange(20.0), np.arange(20.0), indexing="ij")
    counts = rng.poisson(_height(x, y, truth) + 3.0).astype(np.float64)
    start = _peak(np.array([80.0, centre[0] + 0.4, centre[1] - 0.4, 2.5, 2.0]))
    fit = fit_image(image(counts), ImageFit(peaks=(start,), rotation="free"), background=3.0)
    assert fit.success
    found = _found(fit)
    sigma = np.sqrt(_height(x, y, found) + 3.0)
    five, _ = _reference(_jacobian(x, y, sigma, found[None, :], 5))
    apart = abs(found[3] - found[4]) / np.sqrt(five[3, 3] + five[4, 4] - 2.0 * five[3, 4])
    if abs((found[5] - degrees + 90.0) % 180.0 - 90.0) > 45.0:
        truth[[3, 4]] = truth[[4, 3]]
    return fit, truth[:5], float(apart)


def _missed(
    fits: list[tuple[ImageFitResult, Array, float]], number: int, slack: float
) -> list[str]:
    # the missed bounds of the errors shown for one parameter
    pairs = [
        (fit.peaks[0].values()[number] - truth[number], error)
        for fit, truth, _ in fits
        if fit.sigma is not None and (error := fit.sigma[0][number]) is not None
    ]
    offsets, errors = np.array(pairs).T
    (found,) = recovery_of(offsets[:, None], errors[:, None])
    return missed_bounds(f"parameter {number}", found, slack=slack)


def _assert_withheld_below_the_limit(fits: list[tuple[ImageFitResult, Array, float]]) -> int:
    # the widths have no error exactly below five errors of their difference; how many have one.
    # A chance `model_misfit` changes no error; it may appear in 1 % of the fits
    shown, misfits = 0, 0
    for fit, _, apart in fits:
        assert fit.sigma is not None
        expected = [False, False, False, apart < 5.0, apart < 5.0]
        assert [error is None for error in fit.sigma[0]] == expected
        kinds = [warning.kind for warning in fit.warnings]
        misfits += "model_misfit" in kinds
        others = [kind for kind in kinds if kind != "model_misfit"]
        assert others == ["undetermined_rotation"] * expected[3]
        shown += not expected[3]
    assert misfits <= max(1, len(fits) // 100)
    return shown


def test_the_errors_shown_for_round_to_oval_peaks_hold_in_a_few_images() -> None:
    """Ratios of the widths from 0.5 to 1; the bounds are widened by four standard errors."""
    fits = [_drawn(number) for number in range(40)]
    assert 0 < _assert_withheld_below_the_limit(fits) < len(fits)
    assert [line for number in range(5) for line in _missed(fits, number, 4.0)] == []


@pytest.mark.nightly
def test_the_errors_shown_for_round_to_oval_peaks_hold_within_the_bounds() -> None:
    """The bounds themselves, for a ratio of the widths spread evenly from 0.5 to 1.

    This is an average over such peaks. Peaks whose true difference is close to the limit miss the
    bounds when taken alone, at any limit, because noise decides which of them pass it.
    They also bring the bias of the narrow width close to its bound of 0.1: it is -0.094.
    """
    fits = [_drawn(number) for number in range(2700)]
    assert _assert_withheld_below_the_limit(fits) >= 2000
    assert [line for number in range(5) for line in _missed(fits, number, 0.0)] == []


@pytest.mark.nightly
def test_the_withheld_errors_of_a_round_peak_would_miss_the_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the withholding taken out both widths miss; height and centre hold as they are shown.

    The angle turns the widths to where they differ most. For independent errors of the same size
    that gives a pull SD of 1.22 and a 68 % coverage of 0.55.
    """
    monkeypatch.setattr(
        "spectrafit.modules.image_fit._without_widths", lambda covariance: covariance
    )
    fits = [_drawn(number, 1.0) for number in range(400)]
    kinds = [{warning.kind for warning in fit.warnings} for fit, _, _ in fits]
    assert all("undetermined_rotation" in found for found in kinds)
    assert set().union(*kinds) <= {"undetermined_rotation", "model_misfit"}
    assert sum("model_misfit" in found for found in kinds) <= 4
    for number in (3, 4):
        assert any("68 %" in line for line in _missed(fits, number, 0.0))
    assert [line for number in range(3) for line in _missed(fits, number, 4.0)] == []


def _assert_told(fit: ImageFitResult) -> bool:
    # the errors are missing exactly when the one warning about it is there; True if they are
    kinds = [warning.kind for warning in fit.warnings]
    missing = fit.sigma is None
    cells = [cell for row in (*(fit.sigma or ()), *(fit.covariance or ())) for cell in row]
    assert np.isfinite([cell for cell in (*cells, fit.angle_sigma) if cell is not None]).all()
    assert (None in cells) is ("undetermined_rotation" in kinds)
    assert (fit.covariance is None) is missing
    assert kinds.count("errors_withheld") == int(missing)
    if missing:
        assert fit.angle_sigma is None
        assert "undetermined_rotation" not in kinds
    return missing


@pytest.mark.parametrize("success", [True, False])
@pytest.mark.parametrize(
    ("rotation", "covariance", "across", "reason"),
    [
        ("none", None, 3.4, "the engine gave no covariance"),
        ("none", None, 0.2, "the engine gave no covariance"),
        ("none", _UNIT, 3.4, None),
        ("none", _UNIT, 0.2, None),
        ("free", None, 3.4, "the engine gave no covariance"),
        ("free", None, 0.2, "the engine gave no covariance"),
        ("free", _UNIT, 3.4, None),
        ("free", _UNIT, 0.2, "the points do not fix the shape"),
    ],
)
def test_warns_of_missing_errors_with_their_cause(
    rotation: Literal["none", "free"],
    covariance: tuple[tuple[float, ...], ...] | None,
    across: float,
    reason: str | None,
    *,
    success: bool,
) -> None:
    """Every combination of path, covariance of the engine, resolved shape and verdict.

    A width of 0.2 rows between two rows is not fixed by the points. Without rotation the engine
    alone judges that, so its covariance is passed on.
    """
    truth = np.array([100.0, 12.5, 6.6, across, 2.0, 0.0])
    step = _step(truth).model_copy(update={"rotation": rotation})
    solver = _Still(covariance, success=success)
    fit = fit_image(_Scene(truth, _STEPS).image(), step, solver)
    assert fit.success is success
    assert _assert_told(fit) is (reason is not None)
    told = [warning.message for warning in fit.warnings if warning.kind == "errors_withheld"]
    assert [reason in message for message in told if reason is not None] == [True] * len(told)


@pytest.mark.parametrize("rotation", ["none", "free"])
def test_warns_whenever_core_leaves_the_errors_out(rotation: Literal["none", "free"]) -> None:
    """Good, hot, flat and empty images and images with hardly more points than parameters."""
    x, y = np.meshgrid(np.arange(16.0), np.arange(16.0), indexing="ij")
    oval = np.array([300.0, 7.0, 8.0, 3.0, 1.6, 20.0])
    rng = np.random.default_rng(84)
    small = _peak(np.array([5.0, 1.0, 1.0, 1.0, 0.8]))
    cases = [
        (rng.poisson(_height(x, y, oval) + 2.0).astype(np.float64), _peak(oval)),
        *(_hot_pixel(seed) for seed in (0, 2, 14, 42)),
        (np.full((9, 9), 2.0), _peak(np.array([5.0, 4.2, 3.9, 1.5, 1.2]))),
        (np.zeros((9, 9)), _peak(np.array([5.0, 4.2, 3.9, 1.5, 1.2]))),
        (rng.poisson(np.full((3, 3), 9.0)).astype(np.float64), small),
        (rng.poisson(np.full((2, 4), 9.0)).astype(np.float64), small),
    ]
    seen = set()
    for counts, start in cases:
        step = ImageFit(peaks=(start,), rotation=rotation)
        fit = fit_image(image(counts), step, background=2.0)
        seen.add((fit.success, _assert_told(fit)))
    assert {(True, False), (False, True)} <= seen
    with pytest.raises(PrepInputError, match="usable points are too few"):
        fit_image(image(np.ones((2, 2))), ImageFit(peaks=(small,), rotation=rotation))


@pytest.mark.parametrize(("row", "five", "six"), [(-6.0, 337.0, 462.0), (-9.0, 1209.0, 1966.0)])
def test_the_limit_in_use_lies_between_a_poor_and_a_worse_image(
    row: float, five: float, six: float
) -> None:
    """A peak centred 6 rows outside keeps its errors, 9 rows outside it has none.

    ``five`` and ``six`` are the condition numbers without and with the angle; the limit is 1e3.
    """
    truth = np.array([100.0, row, *_OVAL[2:], 25.0])
    scene = _Scene(truth, _STEPS)
    fit = fit_image(scene.image(), _step(truth), _Still(_UNIT))
    found = _found(fit)
    wanted, condition = scene.reference(found)
    assert condition == pytest.approx(six, rel=0.01)
    assert scene.reference(found, 5)[1] == pytest.approx(five, rel=0.01)
    if _assert_told(fit):
        assert six > 1e3
    else:
        assert six < 1e3
        _assert_equal(fit.covariance, wanted, 1e-4)


def test_a_peak_far_outside_the_image_has_no_errors() -> None:
    """Its height is exactly 0 at every point, and so is every derivative."""
    truth = np.array([100.0, 1e4, 6.6, 3.4, 1.7, 25.0])
    scene = _Scene(truth, _STEPS)
    assert (scene.exact == 0.0).all()
    fit = fit_image(scene.image(), _step(truth), _Still(_UNIT))
    assert _assert_told(fit)
    _assert_no_errors(fit, "do not fix the shape")


@settings(max_examples=40, deadline=None)
@given(
    size=st.floats(-6.0, 6.0),
    height=st.floats(-3.0, 8.0),
    ratio=st.floats(0.55, 0.8),
    degrees=st.floats(-44.0, 44.0),
    stretch=st.floats(0.5, 2.0),
)
def test_the_covariance_equals_the_reference_in_any_unit(
    size: float, height: float, ratio: float, degrees: float, stretch: float
) -> None:
    """Units of the axes over 12 decades and heights over 11: the scaled problem is the same."""
    unit, tall = 10.0**size, 10.0**height
    across = 4.0 * unit
    truth = np.array([tall, 12.4 * unit, 16.7 * stretch * unit, across, ratio * across, degrees])
    scene = _Scene(truth, (unit, stretch * unit), 1e-3 * tall)
    fit = fit_image(scene.image(), _step(truth), _Still(_UNIT))
    assert fit.warnings == ()
    wanted, _ = scene.reference(_found(fit))
    _assert_equal(fit.covariance, wanted, 1e-5)


def test_eleven_peaks_keep_their_own_errors() -> None:
    """Core lists ``peak10`` before ``peak2``; each peak must still get its own row and column."""
    x, y = np.meshgrid(np.arange(44.0), np.arange(60.0), indexing="ij")
    places = [(row, column) for row in (7.0, 21.0, 35.0) for column in (7.0, 22.0, 37.0, 52.0)]
    peaks = np.array(
        [
            [40.0 + 25.0 * k, row, column, 1.6 + 0.15 * k, 3.4 - 0.15 * k, 0.0]
            for k, (row, column) in enumerate(places[:11])
        ]
    )
    exact = np.sum([_height(x, y, peak) for peak in peaks], axis=0)
    sigma = np.full_like(exact, 0.5)
    values = exact + np.random.default_rng(83).normal(0.0, sigma)
    step = ImageFit(peaks=tuple(_peak(peak) for peak in peaks), weights="sigma")
    fit = fit_image(image(values, sigma=sigma), step)
    assert fit.success
    found = np.array([[*peak.values(), 0.0] for peak in fit.peaks])
    np.testing.assert_allclose(found, peaks, atol=1.0)
    wanted, _ = _reference(_jacobian(x, y, sigma, found, 5))
    _assert_equal(fit.covariance, wanted, 1e-3)
    np.testing.assert_allclose(every_cell(fit.sigma).ravel(), np.sqrt(np.diag(wanted)), rtol=1e-3)
