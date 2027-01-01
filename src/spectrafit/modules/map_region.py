r"""Regions of interest on an image: which points lie inside, and their sum.

A region is a rectangle or a polygon in the coordinates of the data, not in point numbers. An edge
belongs to the region. `region_points` gives the points, `region_sum` adds them up with
:math:`\sigma = \sqrt{\sum \sigma_i^2}`.

A region says which points are looked at and changes no value. Points in it that hold no usable
number are left out of the sum, and saturated ones, whose true value is higher, stay in it. In both
cases the sum is too low, and a typed warning says so.
"""

from typing import Annotated, Literal, Self

import numpy as np
from pydantic import BaseModel, Field, FiniteFloat, model_validator

from spectrafit.modules.image_common import FROZEN, ImageWarning, image_rows
from spectrafit.prep.base import PrepInputError
from spectrafit.prep.mask import Polygon, PolygonShape, polygon_labels
from spectrafit.project.hashing import ContentHash, stored_id
from spectrafit.project.maps import Flags, SignalMap


class RectangleRegion(BaseModel):
    """A rectangle; every edge belongs to it.

    Attributes:
        kind (Literal['rectangle']): Tag of the region union.
        axis_lo (FiniteFloat): Lower end on the axis.
        axis_hi (FiniteFloat): Upper end on the axis, not below ``axis_lo``.
        row_lo (FiniteFloat): Lower end on the coordinate of the rows.
        row_hi (FiniteFloat): Upper end there, not below ``row_lo``.
    """

    model_config = FROZEN

    kind: Literal["rectangle"] = "rectangle"
    axis_lo: FiniteFloat
    axis_hi: FiniteFloat
    row_lo: FiniteFloat
    row_hi: FiniteFloat

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        """Require ordered ends.

        Returns:
            Self: The unchanged region.

        Raises:
            ValueError: If an upper end lies below the lower one.
        """
        if self.axis_hi < self.axis_lo or self.row_hi < self.row_lo:
            message = "a rectangle needs axis_lo <= axis_hi and row_lo <= row_hi"
            raise ValueError(message)
        return self


class PolygonRegion(BaseModel):
    """A polygon; an edge and a corner belong to it, within rounding.

    Attributes:
        kind (Literal['polygon']): Tag of the region union.
        shape (PolygonShape): Its corners, each as axis value and row coordinate.
    """

    model_config = FROZEN

    kind: Literal["polygon"] = "polygon"
    shape: PolygonShape


type Region = Annotated[RectangleRegion | PolygonRegion, Field(discriminator="kind")]
"""A part of an image in the coordinates of the data."""


class RegionSum(BaseModel):
    """The sum over a region.

    Attributes:
        source (ContentHash): Id of the image.
        value (float | None): Sum of the usable points; None if there is none.
        sigma (float | None): Its standard uncertainty; None without a value or sigma, and where
            neighbouring points share noise.
        n_points (int): Points in the region.
        n_masked (int): Points of these without a usable number, left out.
        n_saturated (int): Points of these at or above the saturation, summed as they are.
        warnings (tuple[ImageWarning, ...]): What limits the sum.
    """

    model_config = FROZEN

    source: ContentHash
    value: float | None
    sigma: float | None
    n_points: int = Field(ge=0)
    n_masked: int = Field(ge=0)
    n_saturated: int = Field(ge=0)
    warnings: tuple[ImageWarning, ...] = ()


def region_points(plane: SignalMap, region: RectangleRegion | PolygonRegion) -> Flags:
    """Tell which points of an image lie in a region, masked ones included.

    Args:
        plane (SignalMap): The image.
        region (RectangleRegion | PolygonRegion): The region.

    Returns:
        Flags: One flag per point, row by axis point.

    A map with two coordinates per pixel is a `PrepInputError`.
    """
    rows = image_rows(plane).values
    if isinstance(region, RectangleRegion):
        in_rows = (rows >= region.row_lo) & (rows <= region.row_hi)
        on_axis = (plane.axis >= region.axis_lo) & (plane.axis <= region.axis_hi)
        return in_rows[:, None] & on_axis[None, :]
    across, up = np.meshgrid(plane.axis, rows)
    polygon = Polygon(polygons=(region.shape,))
    return (polygon_labels(polygon, across.ravel(), up.ravel()) > 0).reshape(across.shape)


def region_sum(
    plane: SignalMap,
    region: RectangleRegion | PolygonRegion,
    *,
    saturation: float | None = None,
) -> RegionSum:
    """Add up the usable points of a region.

    Args:
        plane (SignalMap): The image.
        region (RectangleRegion | PolygonRegion): The region.
        saturation (float | None): Value at which the detector stops counting; None if unknown.

    Returns:
        RegionSum: The sum, with a warning for a region without a point and for one with masked
            or saturated points.

    Raises:
        PrepInputError: If the image has a relative uncertainty per row, whose part in the sum is
            not computed here.
    """
    if plane.scale_sigma is not None:
        problem = "each row has a relative uncertainty of its own, which the sum would leave out"
        raise PrepInputError(problem, "take the sum before the rows are normalised")
    inside, free = region_points(plane, region), ~plane.masked_plane()
    values, sigma, used = plane.plane(), plane.sigma_plane(), inside & free
    n_points, n_used = int(inside.sum()), int(used.sum())
    saturated = 0 if saturation is None else int((values[used] >= saturation).sum())
    warnings: list[ImageWarning] = []
    if n_used == 0:
        message = f"no usable point lies in the region ({n_points} masked)"
        warnings.append(ImageWarning(kind="empty_region", message=message))
    if n_used < n_points or saturated:
        message = (
            f"{n_points - n_used} masked and {saturated} saturated of {n_points} points in the "
            "region; the sum is too low"
        )
        warnings.append(ImageWarning(kind="bad_points_in_region", message=message))
    known = sigma is not None and n_used > 0 and not plane.sigma_correlated
    return RegionSum(
        source=stored_id(plane),
        value=float(values[used].sum()) if n_used else None,
        sigma=float(np.sqrt((sigma[used] ** 2).sum())) if known else None,
        n_points=n_points,
        n_masked=n_points - n_used,
        n_saturated=saturated,
        warnings=tuple(warnings),
    )
