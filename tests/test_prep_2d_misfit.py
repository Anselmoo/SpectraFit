"""The warning about a model that does not describe the image.

The reference for the chi-squared of Poisson counts is written here: its mean and variance summed
over the probabilities of the counts, not by the formula of `spectrafit.modules.image_fit`.
"""

from typing import Final, Literal

import numpy as np
import pytest
from scipy.stats import poisson
from tests import image_runs
from tests.image_fixtures import Array, image
from tests.image_runs import (
    fit_plane,
    gaussian,
    grid,
    judged,
    load_record,
    misses,
    other_figures,
    peak_of,
    record_of,
)

from spectrafit.fitting.engine import ImageOutcome, ImageProblem
from spectrafit.fitting.types import EngineInfo
from spectrafit.modules import image_fit
from spectrafit.modules.image_common import ImageWarning
from spectrafit.modules.image_fit import ImageFit, ImageFitResult, fit_image
from spectrafit.modules.image_surface import SurfaceFit, fit_surface
from spectrafit.modules.map_region import RectangleRegion

type _Case = Literal["right", "neighbour", "low background", "sloped background"]

_CASES: Final[tuple[_Case, ...]] = ("neighbour", "low background", "sloped background")


class _Still:
    """An engine that ends where it starts, with the verdict and the covariance it is given."""

    def __init__(self, *, success: bool = True, covariance: bool = True) -> None:
        self._success = success
        self._covariance = covariance

    def solve_image(self, problem: ImageProblem) -> ImageOutcome:
        unit = tuple(tuple(float(i == j) for j in range(5)) for i in range(5))
        return ImageOutcome(
            engine=EngineInfo(name="still", version="1"),
            success=self._success,
            message="as given",
            peaks=problem.peaks,
            covariance=unit if self._covariance else None,
        )


def _misfits(fit: ImageFitResult) -> list[ImageWarning]:
    return [warning for warning in fit.warnings if warning.kind == "model_misfit"]


def _drawn(case: _Case, height: float, level: float, number: int) -> ImageFitResult:
    # one peak fitted to 20 x 20 counts that also hold what the case says
    rng = np.random.default_rng([791, round(height), round(100 * level), number])
    row, column = rng.uniform(9.0, 10.0, 2)
    x, y = grid(20, 20)
    expected = gaussian(x, y, (height, row, column, 2.4, 2.0)) + level
    known = level
    if case == "neighbour":
        expected = expected + gaussian(x, y, (0.3 * height, row + 4.0, column + 2.0, 2.0, 2.0))
    elif case == "low background":
        known = 0.75 * level
    elif case == "sloped background":
        expected = expected + 0.05 * level * (x - 9.5)
    start = peak_of((0.8 * height, row + 0.4, column - 0.4, 2.5, 2.0))
    counts = rng.poisson(expected).astype(np.float64)
    return fit_image(image(counts), ImageFit(peaks=(start,)), background=known)


def _found(case: _Case, height: float, level: float, n: int) -> int:
    return sum(bool(_misfits(_drawn(case, height, level, k))) for k in range(n))


@pytest.mark.parametrize(
    ("case", "height"),
    [("neighbour", 400.0), ("low background", 100.0), ("sloped background", 100.0)],
)
def test_a_model_that_does_not_describe_the_image_is_named(case: _Case, height: float) -> None:
    """A missed neighbour of 30 %, a background 25 % too low and one that slopes, on 20 counts."""
    assert _found(case, height, 20.0, 25) == 25


@pytest.mark.parametrize("level", [0.0, 0.01, 0.3])
def test_a_wrong_shape_on_a_weak_background_is_named(level: float) -> None:
    """A peak of 70 % Gaussian and 30 % Lorentzian, where the weights do not settle.

    The fit with the usual three rounds ends at a height of 11 to 31 instead of 400, with a
    success. The weights of the round before it belong to a peak of the right height, so a
    chi-squared judged with them expects as much as it finds.
    """
    x, y = grid(24, 26)
    row, column, width = 11.4, 12.3, 2.2
    distance = ((x - row) ** 2 + (y - column) ** 2) / (1.17741 * width) ** 2
    peak = 0.7 * gaussian(x, y, (400.0, row, column, width, width)) + 120.0 / (1.0 + distance)
    step = ImageFit(peaks=(peak_of((400.0, row, column, width, width)),))
    rng = np.random.default_rng([797, round(100 * level)])
    for _ in range(10):
        plane = image(rng.poisson(peak + level).astype(np.float64))
        fit = fit_image(plane, step, background=level)
        assert fit.success
        assert fit.peaks[0].amplitude < 60.0
        assert fit.warnings[0].kind == "model_misfit"


def test_the_check_fails_when_the_rule_is_taken_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(image_fit, "chi2_is_excessive", lambda chi2, dof: chi2 < 0.0 > dof)
    with pytest.raises(AssertionError):
        test_a_model_that_does_not_describe_the_image_is_named("neighbour", 400.0)


@pytest.mark.parametrize("level", [0.03, 3.0])
def test_the_right_model_is_silent_at_few_counts(level: float) -> None:
    """At a true rate of 1 % more than 11 of 300 images come with a chance of 1e-4.

    At 0.03 counts per point the rule without the Poisson moments would name 12 % of the images.
    """
    assert _found("right", 100.0, level, 300) <= 11


@pytest.mark.nightly
@pytest.mark.parametrize("level", [0.0, 0.03, 0.3, 3.0, 20.0])
def test_at_most_one_right_model_in_a_hundred_is_named(level: float) -> None:
    """The bound is 1 % itself."""
    assert _found("right", 100.0, level, 3000) <= 30


@pytest.mark.nightly
def test_at_most_one_right_plane_in_a_hundred_is_named() -> None:
    rng = np.random.default_rng(792)
    assert sum(bool(_misfits(fit_plane(rng))) for _ in range(1500)) <= 15


@pytest.mark.nightly
@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("height", [100.0, 400.0])
def test_the_misfits_are_found_in_many_images(case: _Case, height: float) -> None:
    """A missed neighbour of 30 counts on 20 is the hardest: it is found in part of the images."""
    least = 0.25 if (case, height) == ("neighbour", 100.0) else 0.99
    assert _found(case, height, 20.0, 400) >= least * 400


def _moments(expected: Array, sigma: Array) -> tuple[float, float]:
    # mean and variance of the sum of ((n - F) / sigma)^2 over the probabilities of the counts
    counts = np.arange(1200.0)[:, None]
    chance = poisson.pmf(counts, expected)
    square = ((counts - expected) / sigma) ** 2
    mean = (chance * square).sum(axis=0)
    return float(mean.sum()), float((chance * (square - mean) ** 2).sum())


def _spy(monkeypatch: pytest.MonkeyPatch, *, answer: bool) -> list[tuple[float, float]]:
    # what the rule is asked; it always gives the answer
    asked: list[tuple[float, float]] = []

    def rule(chi2: float, dof: float) -> bool:
        asked.append((chi2, dof))
        return answer

    monkeypatch.setattr(image_fit, "chi2_is_excessive", rule)
    return asked


@pytest.mark.parametrize("level", [0.0, 0.05, 2.0, -0.2])
@pytest.mark.parametrize("rotation", ["none", "free"])
def test_counts_are_judged_with_the_moments_of_their_noise(
    monkeypatch: pytest.MonkeyPatch, level: float, rotation: Literal["none", "free"]
) -> None:
    """The degrees of freedom and the chi-squared have the mean and the variance of the noise.

    Where a known background below 0 makes the expectation negative, no counts are expected.
    """
    x, y = grid(18, 22)
    rng = np.random.default_rng([793, round(100 * abs(level))])
    values = rng.poisson(gaussian(x, y, (200.0, 8.0, 11.0, 2.9, 1.7), 25.0) + abs(level))
    step = ImageFit(peaks=(peak_of((180.0, 8.2, 10.8, 2.6, 2.0)),), rotation=rotation)
    asked = _spy(monkeypatch, answer=True)
    fit = fit_image(image(values.astype(np.float64)), step, background=level)
    ((chi2, dof),) = asked
    shown = gaussian(x, y, fit.peaks[0].values(), fit.angle or 0.0).ravel() + level
    sigma = np.sqrt(np.maximum(shown, 0.01))
    found = float((((values.ravel() - shown) / sigma) ** 2).sum())
    mean, variance = _moments(np.maximum(shown, 0.0), sigma)
    mean -= values.size - fit.dof
    assert dof == pytest.approx(2.0 * mean**2 / variance, rel=1e-6)
    assert chi2 / dof == pytest.approx(found / mean, rel=1e-6)
    (warning,) = _misfits(fit)
    assert (
        f"chi-squared is {found / mean:.3g} times what the noise of counts gives" in warning.message
    )


def test_a_given_sigma_is_judged_as_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    x, y = grid(18, 22)
    sigma = 2.0 + 0.05 * x
    values = np.random.default_rng(794).normal(gaussian(x, y, (90.0, 8.0, 11.0, 2.9, 1.7)), sigma)
    step = ImageFit(peaks=(peak_of((80.0, 8.2, 10.8, 2.6, 2.0)),), weights="sigma")
    asked = _spy(monkeypatch, answer=True)
    fit = fit_image(image(values, sigma=sigma), step)
    assert asked == [(fit.chi2, fit.dof)]
    (warning,) = _misfits(fit)
    assert "times what the given sigma allows: the sigma is too small, or the model does not" in (
        warning.message
    )
    assert "A sigma made from the measured counts is wrong where they are few" in warning.message
    assert "fit raw counts with weights='counts'" in warning.message


def test_the_message_says_what_it_means_and_what_helps() -> None:
    (warning,) = _misfits(_drawn("low background", 100.0, 20.0, 0))
    for part in (
        "the model does not describe the image, or the values are no raw counts",
        "The errors are then too small, and with a wrong model the values can be shifted",
        "a peak that the model misses, a wrong background, another shape or a turned peak",
        "add the peak or fit the background",
        "Values that are no raw counts need a sigma and weights='sigma'",
    ):
        assert part in warning.message
    assert "given sigma" not in warning.message


def test_with_a_fitted_background_the_message_does_not_ask_to_fit_one() -> None:
    """The background is right here, and a neighbour is missing."""
    x, y = grid(40, 40)
    truth = (300.0, 19.0, 20.0, 2.5, 3.0)
    exact = gaussian(x, y, truth) + gaussian(x, y, (200.0, 25.0, 24.0, 2.0, 2.0)) + 20.0
    plane = image(np.random.default_rng(798).poisson(exact).astype(np.float64))
    region = RectangleRegion(axis_lo=8.0, axis_hi=33.0, row_lo=8.0, row_hi=34.0)
    surface = fit_surface(plane, SurfaceFit(exclude=(region,)))
    fit = fit_image(plane, ImageFit(peaks=(peak_of(truth),)), background=surface)
    (warning,) = _misfits(fit)
    assert "or fit the background" not in warning.message
    assert "The fitted background can be uncertain under the peak" in warning.message
    assert "leave out a smaller region, or give a constant" in warning.message


def _turned_peak() -> ImageFitResult:
    x, y = grid(24, 24)
    exact = gaussian(x, y, (400.0, 11.0, 12.0, 3.4, 1.8), 40.0) + 3.0
    values = np.random.default_rng(795).poisson(exact).astype(np.float64)
    step = ImageFit(peaks=(peak_of((350.0, 11.2, 11.8, 2.6, 2.6)),))
    return fit_image(image(values), step, background=3.0)


@pytest.mark.parametrize("case", ["turned", "neighbour"])
def test_the_misfit_comes_before_a_turned_peak_that_then_points_to_it(case: str) -> None:
    """Both warnings come for a clearly turned peak and for a missed neighbour."""
    fit = _turned_peak() if case == "turned" else _drawn("neighbour", 400.0, 20.0, 1)
    assert [warning.kind for warning in fit.warnings] == ["model_misfit", "turned_peak"]
    message = fit.warnings[1].message
    assert "may lie at an angle" in message
    assert "a peak that the model misses" in message
    assert "The warning model_misfit is there too, so settle that first" in message


def test_a_turned_peak_alone_does_not_speak_of_a_misfit(monkeypatch: pytest.MonkeyPatch) -> None:
    _spy(monkeypatch, answer=False)
    (warning,) = _turned_peak().warnings
    assert warning.kind == "turned_peak"
    assert "a peak that the model misses" in warning.message
    assert "model_misfit" not in warning.message


def test_the_misfit_is_the_first_of_all_warnings() -> None:
    values = np.full((12, 12), 900.0)
    step = ImageFit(peaks=(peak_of((100.0, 0.2, 6.0, 0.5, 2.0)),))
    fit = fit_image(image(values), step, _Still())
    assert [warning.kind for warning in fit.warnings][:3] == [
        "model_misfit",
        "narrow_peak",
        "centre_near_edge",
    ]


@pytest.mark.parametrize("weights", ["counts", "sigma"])
@pytest.mark.parametrize(
    ("success", "covariance", "told"),
    [(True, True, 1), (True, False, 0), (False, True, 0), (False, False, 0)],
)
def test_only_a_fit_that_succeeded_and_has_errors_is_judged(
    weights: Literal["counts", "sigma"], told: int, *, success: bool, covariance: bool
) -> None:
    """One without errors says that already, and a failed one is told that it failed instead."""
    values = np.full((12, 12), 900.0)
    step = ImageFit(peaks=(peak_of((100.0, 5.0, 6.0, 2.0, 2.0)),), weights=weights)
    solver = _Still(success=success, covariance=covariance)
    fit = fit_image(image(values, sigma=np.ones_like(values)), step, solver)
    judged = [w for w in _misfits(fit) if w.message.startswith("chi-squared is")]
    failed = [w for w in _misfits(fit) if w.message.startswith("the fit did not converge")]
    assert (len(judged), len(failed)) == (told, int(not success))
    assert len(_misfits(fit)) == len(judged) + len(failed)


def test_an_image_without_expected_counts_cannot_be_judged() -> None:
    """Far outside the image the peak is 0 everywhere, and Poisson noise of 0 counts is none."""
    step = ImageFit(peaks=(peak_of((100.0, 1e4, 6.0, 2.0, 2.0)),))
    for level in (0.0, -1.0):
        fit = fit_image(image(np.ones((12, 12))), step, _Still(), background=level)
        assert _misfits(fit) == []


@pytest.mark.parametrize("case", _CASES)
def test_the_warning_changes_no_number(monkeypatch: pytest.MonkeyPatch, case: _Case) -> None:
    fit = _drawn(case, 400.0, 20.0, 2)
    assert _misfits(fit) != []
    _spy(monkeypatch, answer=False)
    without = _drawn(case, 400.0, 20.0, 2)
    assert _misfits(without) == []
    numbers = [made.model_dump_json(exclude={"warnings"}) for made in (fit, without)]
    assert numbers[0] == numbers[1]


def test_a_run_with_too_many_misfits_fails() -> None:
    """20 of 2000 are the last count allowed; none at all is fine, a missing count is not."""
    for run in ("peak", "plane"):
        record = load_record().runs[run]
        assert record.misfit is not None
        for misfit, passes in ((0, True), (20, True), (21, False), (None, False)):
            lines = misses(run, record.model_copy(update={"misfit": misfit}))
            assert lines == ([] if passes else [f"{run}: {misfit} fits with a misfit, not 0 to 20"])
        far = record.model_copy(update={"misfit": record.misfit + 3})
        assert other_figures(far, record) == [
            f"{far.misfit} fits with a misfit against {record.misfit}"
        ]
        near = record.model_copy(update={"misfit": record.misfit + 2})
        assert other_figures(near, record) == []


def test_a_run_on_a_background_that_is_too_low_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """With 0.8 counts more than the 3 the fit is told, 30 images hold more than 2000 may."""

    def raised(x: Array, y: Array, numbers: tuple[float, ...]) -> Array:
        return gaussian(x, y, numbers) + 0.8

    monkeypatch.setattr(image_runs, "gaussian", raised)
    made = record_of("peak", judged("peak", range(30)))
    assert (made.unusable, made.misfit) == (0, 30)


def test_a_right_surface_and_a_masked_part_give_no_misfit() -> None:
    x, y = grid(40, 40)
    truth = (300.0, 19.0, 20.0, 2.5, 3.0)
    exact = gaussian(x, y, truth) + 20.0 + 0.2 * (x - 19.5) + 0.01 * (y - 19.5) ** 2
    region = RectangleRegion(axis_lo=4.0, axis_hi=36.0, row_lo=5.0, row_hi=33.0)
    rng, masked = np.random.default_rng(796), (x > 21.0) & (y > 22.0)
    found = 0
    for _ in range(20):
        plane = image(np.where(masked, np.nan, rng.poisson(exact)), masked=masked)
        surface = fit_surface(plane, SurfaceFit(exclude=(region,)))
        fit = fit_image(plane, ImageFit(peaks=(peak_of(truth),)), background=surface)
        found += bool(_misfits(fit))
    assert found <= 2
