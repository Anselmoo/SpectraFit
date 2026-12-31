"""Data read off a figure in a paper, with its provenance and a derived noise model.

A digitized curve has no measured uncertainty: what limits it is how exactly a point can be
placed on the page image. `DigitizedSignal` therefore always states its noise model as
``"derived"`` and names where the curve came from: the DOI, the page, the crop of the page that
was digitized and the calibration that maps pixels to data. It is a different kind of thing from
a spectrum read from an instrument file: it has no conversion to an instrument signal, so it
cannot enter a project as measured data by accident.

Pixel coordinates are page pixels of the digitized image, x to the right and y as the digitizer
reports it (downward or upward; the calibration absorbs the direction).
"""

import math
from typing import Literal, Self, override

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from spectrafit.project import FrozenArray
from spectrafit.reading._files import ReadError

type Pair = tuple[float, float]
"""Two numbers: the two reference points of an axis calibration."""

type Pixels = npt.NDArray[np.float64]
"""Pixel coordinates along one axis, in image pixels."""

type Values = npt.NDArray[np.float64]
"""Data coordinates along one axis, in the axis unit."""

DOI_PATTERN = r"^10\.[0-9]{4,9}/\S+$"
"""A DOI: ``10.``, four to nine digits, a slash and a suffix without whitespace."""

DEFAULT_PIXEL_SIGMA = 0.5
"""Half a pixel: the reading resolution when a point is placed on the pixel grid."""


class Crop(BaseModel):
    """The part of a page that was digitized, in page pixels.

    Attributes:
        left (int): Left edge, at least 0.
        top (int): Top edge, at least 0.
        width (int): Width, at least 1.
        height (int): Height, at least 1.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    left: int = Field(ge=0)
    top: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class AxisCalibration(BaseModel):
    """Maps the pixels along one axis to data values from two reference points.

    The map is linear in the value for a linear axis and linear in the decimal logarithm of
    the value for a logarithmic axis. The map is exactly invertible.

    Attributes:
        pixels (Pair): Pixel positions of the two reference points, finite and
            distinct.
        values (Pair): Data values at those points, finite and distinct, and
            positive on a logarithmic axis.
        scale (Literal['linear', 'log']): How the axis is graduated.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    pixels: Pair
    values: Pair
    scale: Literal["linear", "log"] = "linear"

    @model_validator(mode="after")
    def _well_posed(self) -> Self:
        """Require finite, distinct reference points, positive values on a log axis.

        Returns:
            Self: The unchanged model.

        Raises:
            ValueError: If a number is not finite, a pair is not distinct, or a log axis has a
                value that is not positive.
        """
        if not all(math.isfinite(number) for number in (*self.pixels, *self.values)):
            message = "calibration reference points must be finite"
            raise ValueError(message)
        if self.pixels[0] == self.pixels[1]:
            message = "the two reference pixels must differ"
            raise ValueError(message)
        if self.values[0] == self.values[1]:
            message = "the two reference values must differ"
            raise ValueError(message)
        if self.scale == "log" and min(self.values) <= 0.0:
            message = "reference values on a log axis must be positive"
            raise ValueError(message)
        return self

    @property
    def _coordinate_slope(self) -> float:
        """Return d(coordinate) / d(pixel), the coordinate being the value or its log10.

        Returns:
            float: The signed slope of the straight line through the two reference points.
        """
        low, high = self.values
        if self.scale == "log":
            low, high = math.log10(low), math.log10(high)
        return (high - low) / (self.pixels[1] - self.pixels[0])

    @property
    def _coordinate_origin(self) -> float:
        """Return the coordinate (value or log10 value) at the first reference pixel.

        Returns:
            float: The coordinate at ``pixels[0]``.
        """
        return math.log10(self.values[0]) if self.scale == "log" else self.values[0]

    def to_value(self, pixel: Pixels) -> Values:
        """Convert pixel positions to data values.

        Args:
            pixel (Pixels): Pixel positions along this axis.

        Returns:
            Values: The data values, positive on a log axis.
        """
        coordinate = self._coordinate_origin + (pixel - self.pixels[0]) * self._coordinate_slope
        return np.power(10.0, coordinate) if self.scale == "log" else coordinate

    def to_pixel(self, value: Values) -> Pixels:
        """Convert data values to pixel positions; the inverse of `to_value`.

        Args:
            value (Values): Data values along this axis, positive on a log axis.

        Returns:
            Pixels: The pixel positions.

        Raises:
            ValueError: If a value is not positive on a log axis.
        """
        if self.scale == "log":
            if np.any(value <= 0.0):
                message = "values on a log axis must be positive"
                raise ValueError(message)
            coordinate = np.log10(value)
        else:
            coordinate = value
        return self.pixels[0] + (coordinate - self._coordinate_origin) / self._coordinate_slope

    def slope_at(self, pixel: Pixels) -> Values:
        """Return how many data units one pixel is worth at given pixel positions.

        Args:
            pixel (Pixels): Pixel positions along this axis.

        Returns:
            Values: ``|d value / d pixel|`` at each position, positive; constant on a linear
                axis and proportional to the value on a log axis.
        """
        slope = abs(self._coordinate_slope)
        if self.scale == "log":
            return math.log(10.0) * slope * self.to_value(pixel)
        return np.full(pixel.shape, slope)


class Calibration(BaseModel):
    """The calibration of both axes of a digitized figure.

    Attributes:
        x (AxisCalibration): Horizontal axis.
        y (AxisCalibration): Vertical axis.
        pixel_sigma (float): Reading uncertainty of one point in pixels, positive; half a
            pixel by default, the resolution of placing a point on the pixel grid.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    x: AxisCalibration
    y: AxisCalibration
    pixel_sigma: float = Field(default=DEFAULT_PIXEL_SIGMA, gt=0.0, allow_inf_nan=False)


class DigitizedSignal(BaseModel):
    """A curve digitized from a figure; never a measured spectrum.

    The noise model is derived from the reading resolution of the digitizer, not measured:
    ``sigma`` is the vertical reading uncertainty of each point, ``pixel_sigma`` times the
    local value of one pixel on the y axis. The horizontal reading uncertainty is not
    propagated into ``sigma``; the curve slope needed for that is itself only known from the
    digitized points, so the user who needs it adds it as a separate step.

    Attributes:
        doi (str): DOI of the paper the figure is from, ``10.<registrant>/<suffix>``.
        page (int): Page of the paper, from 1.
        crop (Crop): The part of the page that was digitized.
        calibration (Calibration): How pixels became data values.
        axis (FrozenArray): Axis values of the points, at least two.
        values (FrozenArray): Signal values, one per axis point.
        sigma (FrozenArray): Derived standard uncertainty of each value, finite and positive.
        axis_unit (str): Unit of the axis, e.g. ``"eV"``; never empty, ``"1"`` for none.
        value_unit (str): Unit of the values, e.g. ``"a.u."``; never empty, ``"1"`` for none.
        noise_model (Literal['derived']): Always ``"derived"``; no other value is accepted.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    doi: str = Field(pattern=DOI_PATTERN)
    page: int = Field(ge=1)
    crop: Crop
    calibration: Calibration
    axis: FrozenArray
    values: FrozenArray
    sigma: FrozenArray
    axis_unit: str = Field(min_length=1)
    value_unit: str = Field(min_length=1)
    noise_model: Literal["derived"] = "derived"

    @field_validator("sigma")
    @classmethod
    def _positive(cls, sigma: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Require a positive uncertainty for every point.

        Args:
            sigma (npt.NDArray[np.float64]): The uncertainties as given.

        Returns:
            npt.NDArray[np.float64]: The same array.

        Raises:
            ValueError: If an uncertainty is zero or negative.
        """
        if np.any(sigma <= 0.0):
            message = "sigma must be positive at every point"
            raise ValueError(message)
        return sigma

    @model_validator(mode="after")
    def _same_length(self) -> Self:
        """Require equal lengths of the three arrays and at least two points.

        Returns:
            Self: The unchanged model.

        Raises:
            ValueError: If the lengths differ or there are fewer than two points.
        """
        if not self.axis.size == self.values.size == self.sigma.size:
            message = "axis, values and sigma must have the same length"
            raise ValueError(message)
        if self.axis.size < 2:  # noqa: PLR2004  # a curve needs two points
            message = "a digitized curve needs at least 2 points"
            raise ValueError(message)
        return self

    @override
    def __eq__(self, other: object) -> bool:
        """Compare by content, arrays by value.

        Args:
            other (object): The object to compare with.

        Returns:
            bool: True if ``other`` is a `DigitizedSignal` with equal fields.
        """
        if not isinstance(other, DigitizedSignal):
            return NotImplemented
        return (
            self.doi == other.doi
            and self.page == other.page
            and self.crop == other.crop
            and self.calibration == other.calibration
            and self.axis_unit == other.axis_unit
            and self.value_unit == other.value_unit
            and self.noise_model == other.noise_model
            and np.array_equal(self.axis, other.axis)
            and np.array_equal(self.values, other.values)
            and np.array_equal(self.sigma, other.sigma)
        )

    @override
    def __hash__(self) -> int:
        """Hash the provenance and the array bytes, consistent with `__eq__`.

        Returns:
            int: The hash.
        """
        return hash(
            (self.doi, self.page, self.crop, self.calibration, self.axis.tobytes()),
        )


def from_pixels(  # noqa: PLR0913  # one keyword per provenance field
    px: Pixels,
    py: Pixels,
    *,
    doi: str,
    page: int,
    crop: Crop,
    calibration: Calibration,
    axis_unit: str,
    value_unit: str,
) -> DigitizedSignal:
    """Map digitized pixel positions to data and derive their uncertainty.

    The vertical uncertainty of a point is ``calibration.pixel_sigma`` times the data value
    of one pixel at that point (`AxisCalibration.slope_at`); the horizontal uncertainty is not
    propagated (see `DigitizedSignal`).

    Args:
        px (Pixels): Horizontal pixel positions of the points.
        py (Pixels): Vertical pixel positions, one per point.
        doi (str): DOI of the paper.
        page (int): Page of the figure, from 1.
        crop (Crop): The part of the page that was digitized.
        calibration (Calibration): The axis calibration.
        axis_unit (str): Unit of the axis.
        value_unit (str): Unit of the values.

    Returns:
        DigitizedSignal: The curve in data coordinates, with derived sigma.

    Raises:
        ReadError: If the pixel arrays differ in length, are not finite, hold fewer than two
            points, a unit is empty, or the provenance is invalid.
    """
    if px.shape != py.shape or px.ndim != 1:
        problem = "pixel arrays must be one-dimensional and of equal length"
        raise ReadError(problem, "give one x and one y pixel per digitized point")
    if not (np.all(np.isfinite(px)) and np.all(np.isfinite(py))):
        problem = "pixel positions must be finite"
        raise ReadError(problem, "remove the points the digitizer could not place")
    try:
        return DigitizedSignal(
            doi=doi,
            page=page,
            crop=crop,
            calibration=calibration,
            axis=calibration.x.to_value(px),
            values=calibration.y.to_value(py),
            sigma=calibration.pixel_sigma * calibration.y.slope_at(py),
            axis_unit=axis_unit,
            value_unit=value_unit,
        )
    except ValidationError as error:
        first = error.errors()[0]
        problem = f"the digitized signal is invalid at {first['loc']}: {first['msg']}"
        next_step = "check the DOI, the page, the units and that there are two or more points"
        raise ReadError(problem, next_step) from None
