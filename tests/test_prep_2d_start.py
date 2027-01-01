"""Start peaks of an image, and the optional extra `spectrafit[image]` behind them.

scikit-image finds start values for an image fit. It is an
optional extra, so the library imports without it and the one function that needs it says which
extra to install.
"""

import subprocess
import sys
from typing import Final

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from tests.image_fixtures import Array, image
from tests.image_runs import gaussian, grid

from spectrafit.fitting._core import CoreEngine
from spectrafit.modules.image_fit import ImageFit, fit_image
from spectrafit.modules.image_start import ImageExtraMissingError, find_start_peaks
from spectrafit.prep.base import PrepInputError
from spectrafit.project.maps import MapCoordinate

# amplitude, row centre, axis centre, row width, axis width
_STRONG: Final = (400.0, 9.0, 10.0, 2.0, 2.0)
_WEAK: Final = (150.0, 22.0, 21.0, 2.0, 2.0)
_WIDTHS: Final = (2.0, 2.0)


def _two_peaks() -> Array:
    x, y = grid(32, 32)
    return gaussian(x, y, _STRONG) + gaussian(x, y, _WEAK) + 3.0


def _places(found: tuple[tuple[float, ...], ...]) -> list[tuple[float, float]]:
    return [(values[1], values[2]) for values in found]


def test_the_start_peaks_are_found_strongest_first_with_the_widths_given() -> None:
    counts = np.random.default_rng(8).poisson(_two_peaks()).astype(np.float64)
    found = find_start_peaks(image(counts), 2, _WIDTHS, background=3.0)
    assert [(peak.row_width, peak.axis_width) for peak in found] == [_WIDTHS, _WIDTHS]
    for peak, truth in zip(found, (_STRONG, _WEAK), strict=True):
        assert abs(peak.row_centre - truth[1]) <= 1.0
        assert abs(peak.axis_centre - truth[2]) <= 1.0
        assert peak.amplitude == pytest.approx(truth[0], rel=0.2)


def test_a_fit_started_from_the_found_peaks_recovers_them() -> None:
    counts = np.random.default_rng(9).poisson(_two_peaks()).astype(np.float64)
    plane = image(counts)
    start = find_start_peaks(plane, 2, _WIDTHS, background=3.0)
    fit = fit_image(plane, ImageFit(peaks=start), CoreEngine(), background=3.0)
    assert fit.success
    for peak, truth in zip(fit.peaks, (_STRONG, _WEAK), strict=True):
        assert peak.values()[1:] == pytest.approx(truth[1:], abs=0.2)


def test_the_centres_are_given_on_the_coordinates_of_the_image() -> None:
    rows = 7000.0 + 0.5 * np.arange(20.0)
    axis = 100.0 + 3.0 * np.arange(24.0)
    x, y = np.meshgrid(rows, axis, indexing="ij")
    values = gaussian(x, y, (50.0, 7004.0, 145.0, 1.0, 6.0))
    plane = image(values).model_copy(
        update={
            "coordinates": (MapCoordinate(name="incident_energy", unit="eV", values=rows),),
            "axis": axis,
        }
    )
    (peak,) = find_start_peaks(plane, 1, (1.0, 6.0))
    assert (peak.row_centre, peak.axis_centre) == (7004.0, 145.0)
    assert peak.amplitude == pytest.approx(50.0, rel=0.05)


def test_a_masked_point_is_no_peak_and_not_part_of_one() -> None:
    values = _two_peaks()
    values[28, 3] = 1e6
    masked = tuple((3,) if row == 28 else () for row in range(32))
    plane = image(values).model_copy(update={"masked": masked})
    found = find_start_peaks(plane, 2, _WIDTHS, background=3.0)
    assert _places(tuple(peak.values() for peak in found)) == [(9.0, 10.0), (22.0, 21.0)]


def test_a_peak_in_a_corner_is_found() -> None:
    x, y = grid(16, 16)
    values = gaussian(x, y, (80.0, 0.0, 15.0, 1.5, 1.5))
    (peak,) = find_start_peaks(image(values), 1, (1.5, 1.5))
    assert (peak.row_centre, peak.axis_centre) == (0.0, 15.0)


def test_two_maxima_closer_than_two_widths_are_one_peak() -> None:
    # two equal points 3 pixels apart in both directions smooth to two maxima next to each other
    values = np.zeros((28, 28))
    values[10, 10] = values[13, 13] = 100.0
    with pytest.raises(PrepInputError, match="1 maxima above the background, not 2"):
        find_start_peaks(image(values), 2, _WIDTHS)


def test_two_maxima_four_pixels_apart_are_two_peaks() -> None:
    # the far side of the limit of two widths of 2 pixels
    values = np.zeros((28, 28))
    values[10, 10] = values[14, 14] = 100.0
    found = find_start_peaks(image(values), 2, _WIDTHS)
    assert sorted((peak.row_centre, peak.axis_centre) for peak in found) == [
        (10.0, 10.0),
        (14.0, 14.0),
    ]


@settings(max_examples=60, deadline=None)
@given(
    pixel=st.tuples(st.integers(9, 22), st.integers(9, 22)),
    widths=st.tuples(st.floats(1.0, 3.0), st.floats(1.0, 3.0)),
    steps=st.tuples(st.floats(0.01, 50.0), st.floats(0.01, 50.0)),
    offsets=st.tuples(st.floats(-8000.0, 8000.0), st.floats(-8000.0, 8000.0)),
)
def test_a_peak_away_from_the_border_comes_back_on_its_pixel(
    pixel: tuple[int, int],
    widths: tuple[float, float],
    steps: tuple[float, float],
    offsets: tuple[float, float],
) -> None:
    # widths in pixels, the centre at least three widths from the border, any axes
    rows, axis = (
        offset + step * np.arange(32.0) for offset, step in zip(offsets, steps, strict=True)
    )
    x, y = grid(32, 32)
    values = gaussian(x, y, (50.0, pixel[0], pixel[1], *widths))
    plane = image(values).model_copy(
        update={
            "coordinates": (MapCoordinate(name="incident_energy", unit="eV", values=rows),),
            "axis": axis,
        }
    )
    given_widths = (widths[0] * steps[0], widths[1] * steps[1])
    (peak,) = find_start_peaks(plane, 1, given_widths)
    assert (peak.row_centre, peak.axis_centre) == (rows[pixel[0]], axis[pixel[1]])


@settings(max_examples=60, deadline=None)
@given(
    widths=st.tuples(st.floats(1.0, 6.0), st.floats(1.0, 6.0)),
    distances=st.tuples(st.floats(0.0, 3.0), st.floats(0.0, 3.0)),
)
@example(widths=(1.0, 1.0), distances=(0.9, 0.9))  # the largest shift found, 0.9 of a width
@example(widths=(4.0, 4.0), distances=(0.28, 0.28))  # the largest height found, 1.55 times
def test_near_the_border_a_peak_moves_at_most_one_width(
    widths: tuple[float, float], distances: tuple[float, float]
) -> None:
    # widths in pixels, at least 1; distances of the true centre from the border in widths
    x, y = grid(32, 32)
    centre = (distances[0] * widths[0], distances[1] * widths[1])
    values = gaussian(x, y, (50.0, *centre, *widths))
    (peak,) = find_start_peaks(image(values), 1, widths)
    assert abs(peak.row_centre - centre[0]) <= widths[0]
    assert abs(peak.axis_centre - centre[1]) <= widths[1]
    assert peak.amplitude <= 1.6 * 50.0


@pytest.mark.parametrize("count", [3, 4])
def test_more_peaks_than_the_image_has_are_refused(count: int) -> None:
    with pytest.raises(PrepInputError, match=rf"2 maxima above the background, not {count}"):
        find_start_peaks(image(_two_peaks()), count, _WIDTHS, background=3.0)


@pytest.mark.parametrize("level", [3.0, 2.0, 0.0])
def test_a_flat_image_has_no_peak(level: float) -> None:
    with pytest.raises(PrepInputError, match="0 maxima above the background, not 1"):
        find_start_peaks(image(np.full((8, 8), level)), 1, _WIDTHS, background=3.0)


@pytest.mark.parametrize(
    ("count", "widths", "background"),
    [
        (0, _WIDTHS, 0.0),
        (-1, _WIDTHS, 0.0),
        (1, (0.0, 2.0), 0.0),
        (1, (2.0, -1.0), 0.0),
        (1, (np.nan, 2.0), 0.0),
        (1, (2.0, np.inf), 0.0),
        (1, _WIDTHS, np.nan),
        (1, _WIDTHS, -np.inf),
    ],
)
def test_a_count_width_or_background_without_meaning_is_refused(
    count: int, widths: tuple[float, float], background: float
) -> None:
    with pytest.raises(PrepInputError, match="need a count of at least 1"):
        find_start_peaks(image(_two_peaks()), count, widths, background=background)


@pytest.mark.parametrize("module", ["skimage.feature", "skimage.filters"])
def test_without_the_extra_the_error_names_it(monkeypatch: pytest.MonkeyPatch, module: str) -> None:
    monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(ImageExtraMissingError) as raised:
        find_start_peaks(image(_two_peaks()), 1, _WIDTHS)
    assert raised.value.next_step == "pip install 'spectrafit[image]'"
    assert "scikit-image" in raised.value.problem


_IMPORT: Final = """
import sys
{preamble}
import spectrafit
import spectrafit.modules.image_fit
import spectrafit.modules.image_start
loaded = sorted(name for name, module in sys.modules.items()
                if name.split(".")[0] == "skimage" and module is not None)
print(loaded)
"""


@pytest.mark.parametrize(
    "preamble",
    ['sys.modules["skimage"] = None', ""],
    ids=["extra_missing", "extra_installed"],
)
def test_importing_the_library_does_not_import_scikit_image(preamble: str) -> None:
    run = subprocess.run(  # noqa: S603  # fixed argv, the interpreter running the tests
        [sys.executable, "-I", "-c", _IMPORT.format(preamble=preamble)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert (run.returncode, run.stdout.strip()) == (0, "[]"), run.stderr
