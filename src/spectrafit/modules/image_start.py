r"""Find start values for the peaks of an image with scikit-image.

`fit_image` needs a start value for every peak. `find_start_peaks` reads the centres and heights
from the image, so that only the widths are left to guess. scikit-image is the optional extra
``spectrafit[image]``: it is imported only when the function is called, and without it the call
raises `ImageExtraMissingError`.

The image is first smoothed with a Gaussian of the guessed widths, which lifts a peak of that size
out of the noise. A peak of width :math:`w` smoothed with width :math:`w` along both coordinates
has half of its height, so the start height is twice the smoothed height above the background.

The results are start values, not results. The function gives the highest maxima of the
smoothed image and cannot tell a weak peak from noise: a count above the number of real peaks
returns places of noise. Two peaks closer than about two widths give one maximum. The centres are
those of pixels on the plain axes of the image, not over the energy transfer.

Outside the image the smoothing repeats the values of its border. For a peak within about three
widths of the border this can move the centre towards the border, by up to about one width, and
raise the start height by up to about a half. This holds for widths of at least one pixel that are
guessed about right; below one pixel, or with a guess that is too large, the centre can move by
more than a width, and with a guess that is too small the height can be further off.
"""

import math
from typing import Final

import numpy as np

from spectrafit.errors import SpectraFitError
from spectrafit.fitting.engine import PeakShape
from spectrafit.modules.image_common import Vector, image_rows
from spectrafit.prep.base import PrepInputError
from spectrafit.project.maps import SignalMap
from spectrafit.signal import whole_distance

_HALF_HEIGHT: Final = 2.0  # factor from the smoothed height of a peak to its own, see above
_APART_WIDTHS: Final = 2.0  # two maxima closer than this many smaller widths are one peak


class ImageExtraMissingError(SpectraFitError, ImportError):
    """The optional ``image`` extra (scikit-image) is not installed, so no peaks can be found."""


def _pixel_width(width: float, points: Vector) -> float:
    # a width of a coordinate in pixels, by the median step of its axis
    return width / float(np.median(np.diff(points)))


def find_start_peaks(
    plane: SignalMap,
    count: int,
    widths: tuple[float, float],
    *,
    background: float = 0.0,
) -> tuple[PeakShape, ...]:
    """Find the highest peaks of an image, as start values for `fit_image`.

    Args:
        plane (SignalMap): The image; a masked point counts as background.
        count (int): How many peaks to find, at least 1.
        widths (tuple[float, float]): A guess of the Gaussian width of the peaks along the rows'
            coordinate and along the axis, each in its unit and above 0.
        background (float): The constant under the peaks.

    Returns:
        tuple[PeakShape, ...]: ``count`` start values, the highest first, all with the widths
        given.

    Raises:
        ImageExtraMissingError: If scikit-image (the ``image`` extra) is not installed.
        PrepInputError: If the map is no image, the count, a width or the background has no
            meaning, or the smoothed image has fewer than ``count`` maxima above the background.
    """
    try:
        from skimage.feature import peak_local_max  # noqa: PLC0415  optional extra, see above
        from skimage.filters import gaussian as smooth  # noqa: PLC0415  optional extra
    except ImportError as error:
        problem = "finding peaks in an image needs scikit-image, which the optional extra provides"
        raise ImageExtraMissingError(problem, "pip install 'spectrafit[image]'") from error
    rows, axis = image_rows(plane).values, plane.axis
    if count < 1 or not all(0.0 < w < math.inf for w in widths) or not math.isfinite(background):
        problem = f"count {count}, widths {widths} and background {background} find no peaks"
        next_step = "need a count of at least 1, finite widths above 0 and a finite background"
        raise PrepInputError(problem, next_step)
    above = np.where(plane.masked_plane(), 0.0, plane.plane() - background)
    pixels = (_pixel_width(widths[0], rows), _pixel_width(widths[1], axis))
    smoothed = smooth(above, sigma=pixels, preserve_range=True)
    found = peak_local_max(
        smoothed,
        min_distance=whole_distance(_APART_WIDTHS * min(pixels)),
        threshold_abs=0.0,
        exclude_border=False,
        num_peaks=count,
    )
    if len(found) < count:
        problem = f"the smoothed image has {len(found)} maxima above the background, not {count}"
        raise PrepInputError(problem, "ask for fewer peaks, or check the widths and background")
    return tuple(
        PeakShape(
            amplitude=_HALF_HEIGHT * float(smoothed[row, column]),
            row_centre=float(rows[row]),
            axis_centre=float(axis[column]),
            row_width=widths[0],
            axis_width=widths[1],
        )
        for row, column in found
    )
