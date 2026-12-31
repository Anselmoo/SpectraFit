"""Images whose fit or line shape means less than its numbers say, and the warning that says so.

**The limit for too little noise.** An image of raw counts scatters about its fit as Poisson noise
does. An average of `n` scans scatters `n` times less in variance, so its chi-squared lies far below
what counts give. Measured on 3900 images of raw counts of three sizes, 10 to 400 counts high on 0
to 20, no chi-squared lay more than 3.3 Wilson-Hilferty deviations below its mean. The limit of 5
has a chance of 3e-7 for a normal deviate. Averages of 4 scans of 60 counts on 4 lie 13 to 16.5
below on 20 x 20 points and 6.9 to 10.8 on 12 x 12. Averages of 2 scans lie 3.0 to 6.3 below on
12 x 12 points, so the limit finds only a part of them.
"""

from typing import Final, Literal, override

import numpy as np
import pytest
from tests.image_fixtures import Array, counted, image
from tests.image_runs import gaussian, grid, peak_of

from spectrafit.fitting.engine import ImageOutcome, ImageProblem
from spectrafit.fitting.types import EngineInfo
from spectrafit.modules import image_fit
from spectrafit.modules.image_fit import ImageFit, ImageFitResult, fit_image
from spectrafit.modules.line_straighten import (
    LineSearch,
    LineShape,
    fit_line_shape,
    straighten,
)
from spectrafit.prep.base import PrepInputError
from spectrafit.project import content_hash

_TRUTH: Final = (60.0, 9.4, 9.7, 2.4, 2.0)
_START: Final = peak_of((50.0, 9.8, 9.3, 2.5, 2.2))
_LEVEL: Final = 4.0


def _scans(seed: int, scans: int, *, total: bool = False) -> Array:
    """Draw scans of one peak on 20 x 20 points and give their mean or their sum.

    Returns:
        Array: The values.
    """
    drawn = np.random.default_rng([20261225, seed]).poisson(
        gaussian(*grid(20, 20), _TRUTH) + _LEVEL, size=(scans, 20, 20)
    )
    summed = drawn.sum(axis=0).astype(np.float64)
    return summed if total else summed / scans


def _messages(fit: ImageFitResult, kind: str) -> list[str]:
    return [warning.message for warning in fit.warnings if warning.kind == kind]


def _fitted(values: Array, level: float = _LEVEL) -> ImageFitResult:
    return fit_image(image(values), ImageFit(peaks=(_START,)), background=level)


def test_no_image_of_raw_counts_is_said_to_vary_too_little() -> None:
    for seed in range(100):
        messages = _messages(_fitted(_scans(seed, 1)), "model_misfit")
        assert not any("vary less" in message for message in messages)


def test_every_average_of_four_scans_is_said_to_vary_too_little() -> None:
    """The errors are twice too large there: the variance is a quarter of that of counts."""
    for seed in range(20):
        fit = _fitted(_scans(seed, 4))
        assert fit.success
        (message,) = _messages(fit, "model_misfit")
        assert "the values vary less about the fit than counts do" in message
        assert "so they are no raw counts and the errors do not hold" in message
        assert "Fit the raw counts, or the sum of the scans or points instead of" in message
        ratio = float(message.split()[2])
        assert 0.18 < ratio < 0.33


def _seen_on_a_small_image(scans: int) -> int:
    """Count the warnings for 40 means of scans, 60 counts on 4 on 12 x 12 points.

    Returns:
        int: How many of them are said to vary too little.
    """
    truth, start = (60.0, 5.4, 5.7, 2.4, 2.0), peak_of((50.0, 5.8, 5.3, 2.5, 2.2))
    exact, seen = gaussian(*grid(12, 12), truth) + _LEVEL, 0
    for seed in range(40):
        drawn = np.random.default_rng([12, scans, seed]).poisson(exact, size=(scans, 12, 12))
        fit = fit_image(image(drawn.mean(axis=0)), ImageFit(peaks=(start,)), background=_LEVEL)
        assert fit.success
        seen += any("vary less" in message for message in _messages(fit, "model_misfit"))
    return seen


def test_a_small_image_shows_the_mean_of_four_scans_but_not_always_that_of_two() -> None:
    """The second number is the blind spot that the module docstring names."""
    assert _seen_on_a_small_image(1) == 0
    assert _seen_on_a_small_image(4) == 40
    assert 5 < _seen_on_a_small_image(2) < 35


def test_the_sum_of_the_scans_is_right_and_silent() -> None:
    for seed in range(20):
        values = _scans(seed, 4, total=True)
        start = _START.model_copy(update={"amplitude": 200.0})
        fit = fit_image(image(values), ImageFit(peaks=(start,)), background=4 * _LEVEL)
        assert _messages(fit, "model_misfit") == []


def test_too_little_noise_does_not_send_a_turned_peak_to_the_misfit() -> None:
    """A clearly turned peak in an average of 100 scans gets both, each about its own matter."""
    exact = gaussian(*grid(24, 24), (20.0, 11.0, 12.0, 3.4, 1.8), 30.0) + 20.0
    drawn = np.random.default_rng(3).poisson(exact, size=(100, 24, 24)).mean(axis=0)
    step = ImageFit(peaks=(peak_of((20.0, 11.2, 11.8, 3.0, 2.0)),))
    fit = fit_image(image(drawn), step, background=20.0)
    assert [warning.kind for warning in fit.warnings] == ["model_misfit", "turned_peak"]
    assert "vary less" in fit.warnings[0].message
    assert "model_misfit" not in fit.warnings[1].message


@pytest.mark.parametrize(
    ("deviation", "dof", "short"),
    [(-4.99, 400.0, False), (-5.01, 400.0, True), (0.0, 400.0, False)],
)
def test_the_limit_is_five_deviations(
    monkeypatch: pytest.MonkeyPatch, deviation: float, dof: float, *, short: bool
) -> None:
    """The ratio is worked back from the deviation by the Wilson-Hilferty formula."""
    variance = 2.0 / (9.0 * dof)
    ratio = (1.0 - variance + deviation * np.sqrt(variance)) ** 3
    monkeypatch.setattr(image_fit, "_poisson_chi2", lambda *_: (ratio, dof))
    messages = _messages(_fitted(_scans(1, 1)), "model_misfit")
    assert ["vary less" in message for message in messages] == [True] * short


def test_an_image_without_expected_counts_is_not_said_to_vary_too_little() -> None:
    """Far outside the image nothing is expected, so there is no noise to compare with."""

    class Settled(_Stopped):
        @override
        def solve_image(self, problem: ImageProblem) -> ImageOutcome:
            return super().solve_image(problem).model_copy(update={"success": True})

    step = ImageFit(peaks=(peak_of((100.0, 1e4, 6.0, 2.0, 2.0)),))
    fit = fit_image(image(np.zeros((12, 12))), step, Settled(covariance=True))
    assert _messages(fit, "model_misfit") == []


def test_counts_whose_points_share_noise_get_a_warning() -> None:
    values = _scans(1, 1)
    shared = image(values, sigma=np.sqrt(values + 1.0), sigma_correlated=True)
    fit = fit_image(shared, ImageFit(peaks=(_START,)), background=_LEVEL)
    (message,) = _messages(fit, "model_misfit")
    assert "neighbouring points of the image share noise" in message
    assert "the errors can be too small or too large" in message
    assert "before the step that made its points share noise" in message
    plain = fit_image(image(values), ImageFit(peaks=(_START,)), background=_LEVEL)
    assert _messages(plain, "model_misfit") == []
    assert fit.model_dump(include={"peaks", "sigma", "covariance", "chi2"}) == plain.model_dump(
        include={"peaks", "sigma", "covariance", "chi2"}
    )


def test_an_image_that_shares_noise_is_not_sent_to_the_weights_of_counts() -> None:
    values = _scans(1, 1)
    step = ImageFit(peaks=(_START,), weights="sigma")
    shared = image(values, sigma=np.sqrt(values + 1.0), sigma_correlated=True)
    with pytest.raises(PrepInputError, match="share noise") as refused:
        fit_image(shared, step)
    assert "weights" not in refused.value.next_step
    assert "before the step that made its points share noise" in refused.value.next_step
    with pytest.raises(PrepInputError, match="no independent uncertainties") as bare:
        fit_image(image(values), step)
    assert bare.value.next_step == "give the image a sigma; raw counts can use weights 'counts'"


class _Stopped:
    """An engine that stops at the start values."""

    def __init__(self, *, covariance: bool) -> None:
        self._covariance = covariance

    def solve_image(self, problem: ImageProblem) -> ImageOutcome:
        unit = tuple(tuple(float(i == j) for j in range(5)) for i in range(5))
        return ImageOutcome(
            engine=EngineInfo(name="stopped", version="1"),
            success=False,
            message="diverged_off_domain",
            peaks=problem.peaks,
            covariance=unit if self._covariance else None,
        )


@pytest.mark.parametrize("covariance", [True, False])
@pytest.mark.parametrize("weights", ["counts", "sigma"])
def test_a_fit_that_did_not_converge_says_so_first(
    weights: Literal["counts", "sigma"], *, covariance: bool
) -> None:
    values = _scans(1, 1)
    plane = image(values, sigma=np.sqrt(values + 1.0))
    step = ImageFit(peaks=(_START,), weights=weights)
    fit = fit_image(plane, step, _Stopped(covariance=covariance))
    assert fit.warnings[0].kind == "model_misfit"
    (message,) = _messages(fit, "model_misfit")
    assert message.startswith("the fit did not converge (diverged_off_domain)")
    assert "give the background" in message
    assert "start closer to the peaks" in message
    assert len(_messages(fit, "errors_withheld")) == (not covariance)


def test_a_forgotten_background_is_never_silent() -> None:
    """20 counts under a peak of 200 on 40 x 60 points, fitted with the default background of 0."""
    exact = gaussian(*grid(40, 60), (200.0, 19.0, 30.0, 3.0, 4.0)) + 20.0
    step = ImageFit(peaks=(peak_of((180.0, 19.5, 29.5, 3.0, 4.0)),))
    failed = 0
    for seed in range(10):
        values = np.random.default_rng([4, seed]).poisson(exact).astype(np.float64)
        fit = fit_image(image(values), step)
        messages = _messages(fit, "model_misfit")
        assert messages
        told = any(fit.message in m and "did not converge" in m for m in messages)
        assert told == (not fit.success)
        failed += told
    assert failed > 0


def _where(center: tuple[float, float], *, over_transfer: bool = False) -> list[str]:
    """Fit nothing on 21 x 21 points and list what is said about the place of the peak.

    The rows run from 850 to 870 and the axis from 840 to 860, so the edges lie half a unit further.

    Returns:
        list[str]: The messages.
    """
    at = np.arange(21.0)
    names = ("incident_energy", "emission_energy")
    plane = image(np.ones((21, 21)), rows=850.0 + at, axis=840.0 + at, names=names, unit="eV")
    peak = peak_of((9.0, *center, 1.0, 1.0))
    step = ImageFit(peaks=(peak,), over_transfer=over_transfer)
    return _messages(fit_image(plane, step, _Stopped(covariance=False)), "centre_near_edge")


@pytest.mark.parametrize(
    ("center", "told"),
    [
        ((900.0, 850.0), "incident_energy, which runs from 849.5 to 870.5 eV"),
        ((840.0, 850.0), "incident_energy, which runs from 849.5 to 870.5 eV"),
        ((860.0, 839.0), "emission_energy, which runs from 839.5 to 860.5 eV"),
        ((860.0, 861.0), "emission_energy, which runs from 839.5 to 860.5 eV"),
    ],
)
def test_a_centre_beyond_an_edge_lies_outside(center: tuple[float, float], told: str) -> None:
    (message,) = _where(center)
    assert message.startswith(f"peak 1 lies outside the image in {told}")
    assert "check its start value" in message


def test_a_centre_on_the_edge_lies_near_it() -> None:
    for center in ((849.5, 850.0), (870.5, 850.0), (860.0, 839.5), (860.0, 860.5)):
        (message,) = _where(center)
        assert "lies within two widths of the edge" in message


def test_an_emission_energy_given_as_a_transfer_is_told_the_range_of_the_transfer() -> None:
    """At 860 the plane holds the transfers from 860 - 860.5 to 860 - 839.5."""
    (message,) = _where((860.0, 850.0), over_transfer=True)
    assert message.startswith(
        "peak 1 lies outside the image in the energy transfer, which runs from -0.5 to 20.5 eV"
    )
    assert "incident minus emission energy" in message
    assert _where((860.0, 10.0), over_transfer=True) == []
    (near,) = _where((860.0, 0.0), over_transfer=True)
    assert "lies within two widths of the edge" in near


def test_a_transfer_beyond_the_last_row_is_judged_at_that_row() -> None:
    """The row lies outside; a transfer that the last row holds is not called outside as well."""
    (message,) = _where((900.0, 20.0), over_transfer=True)
    assert "outside the image in incident_energy" in message


_ROWS: Final = 60


def _line_image(rows_with_a_line: int) -> Array:
    """Give the expected counts of 60 rows, the first of which hold a line at pixel 45 to 48.

    Returns:
        Array: The counts.
    """
    centres = 45.0 + 0.05 * np.arange(float(_ROWS))
    apart = np.arange(100.0)[None, :] - centres[:, None]
    lines = 1000.0 * np.exp(-0.5 * (apart / 1.5) ** 2)
    lines[rows_with_a_line:] = 0.0
    return 2.0 + lines


_SEARCH: Final = LineSearch(lo=38.0, hi=62.0, width=1.5, order=1)


def _flat_line(rows_with_a_line: int) -> LineShape:
    """Fit the line where the other rows are masked, so that exactly these rows hold one.

    Returns:
        LineShape: The shape.
    """
    plane = counted(np.random.default_rng(6), _line_image(rows_with_a_line))
    masked = np.zeros((_ROWS, 100), dtype=np.bool_)
    masked[rows_with_a_line:] = True
    return fit_line_shape(image(plane.plane(), sigma=plane.sigma_plane(), masked=masked), _SEARCH)


@pytest.mark.parametrize(("found", "warned"), [(3, True), (29, True), (30, False), (60, False)])
def test_a_shape_from_fewer_than_half_of_the_rows_is_doubtful(found: int, *, warned: bool) -> None:
    """The coefficients stay: the line is real here, and they are right."""
    shape = _flat_line(found)
    assert len(shape.centres) == found
    assert [warning.kind for warning in shape.warnings] == ["too_few_lines"] * warned
    assert shape.coefficients[1] == pytest.approx(0.05, abs=5 * shape.sigma[1])
    if warned:
        assert f"the line was found in only {found} of 60 rows" in shape.warnings[0].message


def test_a_search_beside_the_line_never_gives_a_shape_without_a_warning() -> None:
    """A curved line at pixel 90 and a search at 140 to 190, where noise looks like a line at times.

    Without the warning such a shape rested on 3 to 7 of 60 rows.
    """
    away = np.arange(float(_ROWS)) - 30.0
    apart = np.arange(240.0)[None, :] - (90.0 + 0.1 * away + 0.004 * away**2)[:, None]
    exact = 100.0 * np.exp(-0.5 * (apart / 5.0) ** 2) + 5.0
    rng, beside = np.random.default_rng(12), LineSearch(lo=140.0, hi=190.0, width=3.0)
    shapes = [fit_line_shape(counted(rng, exact), beside) for _ in range(20)]
    assert sum(bool(shape.coefficients) for shape in shapes) >= 5
    assert all([w.kind for w in shape.warnings] == ["too_few_lines"] for shape in shapes)
    right = fit_line_shape(counted(rng, exact), LineSearch(lo=60.0, hi=130.0, width=5.0))
    assert right.warnings == ()


_BASE_ID: Final = "sha256:829f432c06d4f2487ee050ac48f3c35318dbff39899a88db6d3b39b9218e1d8a"
"""The id of the map below at the commit before the warning, made of whole numbers only."""


def test_only_a_doubtful_shape_changes_the_content_id_of_the_straightened_image() -> None:
    """The warning is part of the definition of the map; the first id is that of before it."""
    values = np.array([[1.0, 2.0, 4.0], [1.0, 2.0, 4.0], [1.0, 2.0, 4.0]])
    plane = image(values, sigma=values)
    certain = LineShape(source=content_hash(plane), origin=1.0, coefficients=(9.0, 1.0))
    assert straighten(plane, certain).content_id == _BASE_ID
    assert _flat_line(_ROWS).warnings == ()
    doubtful = certain.model_copy(update={"warnings": _flat_line(3).warnings})
    made = straighten(plane, doubtful)
    assert made.content_id != _BASE_ID
    np.testing.assert_array_equal(made.map.plane(), straighten(plane, certain).map.plane())
