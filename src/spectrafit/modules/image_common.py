"""What the functions on images share: the typed warnings and the check that a map is an image.

An image is a `SignalMap` with one coordinate per row. Its rows are the pixels of the
map, its columns the points of the shared axis. A map with two coordinates per pixel is a list of
spectra on a surface and no image.
"""

from typing import Final, Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

from spectrafit.prep.base import PrepInputError
from spectrafit.project.maps import MapCoordinate, SignalMap

type Vector = npt.NDArray[np.float64]

type ImageWarningKind = Literal[
    "model_misfit",
    "narrow_peak",
    "centre_near_edge",
    "undetermined_rotation",
    "turned_peak",
    "errors_withheld",
    "background_error_left_out",
    "empty_region",
    "bad_points_in_region",
    "flat_near_dark",
    "too_few_lines",
]
"""What can limit the numbers taken from an image."""

FROZEN: Final = ConfigDict(frozen=True, extra="forbid")


class ImageWarning(BaseModel):
    """A typed warning about a number taken from an image.

    Attributes:
        kind (ImageWarningKind): What limits the number.
        message (str): One sentence for the report.
    """

    model_config = FROZEN

    kind: ImageWarningKind
    message: str = Field(min_length=1)


def image_rows(plane: SignalMap) -> MapCoordinate:
    """Return the coordinate of the rows of an image.

    Args:
        plane (SignalMap): The map.

    Returns:
        MapCoordinate: Its one coordinate, strictly rising.

    Raises:
        PrepInputError: If the map has two coordinates per pixel.
    """
    if len(plane.coordinates) > 1:
        names = [coordinate.name for coordinate in plane.coordinates]
        problem = f"a map with the pixel coordinates {names} is no image"
        raise PrepInputError(problem, "pass a map with one coordinate per row")
    return plane.coordinates[0]


def cell_edges(points: Vector) -> Vector:
    """Return the edges of the cells of an axis: half way between points, the ends mirrored.

    Args:
        points (Vector): At least two rising points.

    Returns:
        Vector: One edge more than points.

    Examples:
        >>> cell_edges(np.array([0.0, 1.0, 3.0])).tolist()
        [-0.5, 0.5, 2.0, 4.0]
    """
    middle = (points[1:] + points[:-1]) / 2.0
    first, last = 2.0 * points[0] - middle[0], 2.0 * points[-1] - middle[-1]
    return np.concatenate([[first], middle, [last]])
