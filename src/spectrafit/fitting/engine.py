"""The `Engine` port: the one seam between SpectraFit 2 and a least-squares solver.

There are two implementations: the spectrafit-core adapter (`spectrafit.fitting._core`, the only
module that imports `spectrafit_core`) and an open-source oracle engine on
`scipy.optimize.least_squares` under `tests/`. An engine evaluates the model and solves a
request; it never judges stationarity, which the fit unit checks itself from `evaluate`
alone.

`ImageSolver` is the second port, for 2-D Gaussian peaks on an image. The same two
engines implement it.
`spectrafit.modules.image_fit` builds an `ImageProblem` and reads the `ImageOutcome`. The port knows
points, weights and peaks; where the weights come from, which coordinates the points have and what
limits the numbers is the business of the caller.
"""

from collections.abc import Mapping
from typing import Final, Protocol

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, PositiveFloat

from spectrafit.fitting.types import EngineInfo, EngineOutcome, FitData, FitRequest
from spectrafit.model.components import FitModel
from spectrafit.project.arrays import FrozenArray

type Vector = npt.NDArray[np.float64]
"""A 1-D float64 array."""

PEAK_PARAMETERS: Final = ("amplitude", "row_centre", "axis_centre", "row_width", "axis_width")
"""The parameters of a peak, in the order of the covariance in an `ImageOutcome`."""

_FROZEN: Final = ConfigDict(frozen=True, extra="forbid")


class Engine(Protocol):
    """A least-squares engine (port; implementations: core adapter, scipy oracle)."""

    @property
    def info(self) -> EngineInfo:
        """Name and version of the engine."""
        ...

    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        """Evaluate the summed model at ``data.x`` for the given parameter values.

        Args:
            model (FitModel): The model.
            data (FitData): The abscissa (``data.y`` is not used).
            values (Mapping[str, float]): A value for every qualified parameter name.

        Returns:
            Vector: The model, one value per point.
        """
        ...

    def solve(self, request: FitRequest) -> EngineOutcome:
        """Fit the model to the data and return the engine's outcome unchanged.

        Args:
            request (FitRequest): Model, data and settings.

        Returns:
            EngineOutcome: The engine's verdict, parameters and covariance.
        """
        ...


class PeakShape(BaseModel):
    """One 2-D Gaussian: start values, or the end point of a fit.

    Attributes:
        amplitude (FiniteFloat): Height above the background.
        row_centre (FiniteFloat): Centre on the row coordinate.
        axis_centre (FiniteFloat): Centre on the axis, or on the energy transfer.
        row_width (PositiveFloat): Gaussian width (standard deviation) along the rows' coordinate.
        axis_width (PositiveFloat): Gaussian width along the axis.
    """

    model_config = _FROZEN

    amplitude: FiniteFloat
    row_centre: FiniteFloat
    axis_centre: FiniteFloat
    row_width: PositiveFloat = Field(allow_inf_nan=False)
    axis_width: PositiveFloat = Field(allow_inf_nan=False)

    def values(self) -> tuple[float, ...]:
        """Return the numbers in the order of `PEAK_PARAMETERS`.

        Returns:
            tuple[float, ...]: Five numbers.
        """
        return (
            self.amplitude,
            self.row_centre,
            self.axis_centre,
            self.row_width,
            self.axis_width,
        )

    def height_at(self, x: Vector, y: Vector) -> Vector:
        """Evaluate the peak.

        Args:
            x (Vector): Row coordinates of some points.
            y (Vector): Their second coordinates.

        Returns:
            Vector: The height at each point.
        """
        across = (x - self.row_centre) / self.row_width
        along = (y - self.axis_centre) / self.axis_width
        return self.amplitude * np.exp(-0.5 * (across**2 + along**2))


class ImageProblem(BaseModel):
    """One least-squares problem for the engine: points in two dimensions and start values.

    Attributes:
        x (FrozenArray): First coordinate of each point.
        y (FrozenArray): Second coordinate of each point.
        values (FrozenArray): Measured value minus background.
        sigma (FrozenArray): Standard uncertainty of each value, positive.
        peaks (tuple[PeakShape, ...]): Start values.
    """

    model_config = _FROZEN

    x: FrozenArray
    y: FrozenArray
    values: FrozenArray
    sigma: FrozenArray
    peaks: tuple[PeakShape, ...] = Field(min_length=1)


class ImageOutcome(BaseModel):
    """What the engine returns for an `ImageProblem`.

    Attributes:
        engine (EngineInfo): Name and version of the engine.
        success (bool): The engine's own verdict.
        message (str): Its message.
        peaks (tuple[PeakShape, ...]): The end point; a width is given by its magnitude.
        covariance (tuple[tuple[FiniteFloat, ...], ...] | None): Covariance of all parameters, peak
            by peak in the order of `PEAK_PARAMETERS`, not scaled by the residuals; None if the
            engine has none.
    """

    model_config = _FROZEN

    engine: EngineInfo
    success: bool
    message: str
    peaks: tuple[PeakShape, ...] = Field(min_length=1)
    covariance: tuple[tuple[FiniteFloat, ...], ...] | None


class ImageSolver(Protocol):
    """A least-squares engine for 2-D Gaussian peaks."""

    def solve_image(self, problem: ImageProblem) -> ImageOutcome:
        """Fit the peaks of a problem.

        Args:
            problem (ImageProblem): Points, weights and start values.

        Returns:
            ImageOutcome: The end point and the engine's verdict.
        """
        ...


def default_engine() -> Engine:
    """Return the default engine, spectrafit-core.

    Imported here so that ``import spectrafit.fitting`` stays free of spectrafit-core: the
    stationarity check and T0 are solver-independent and load without the native
    extension.

    Returns:
        Engine: A `spectrafit.fitting._core.CoreEngine`.
    """
    from spectrafit.fitting._core import CoreEngine  # noqa: PLC0415  # lazy: the core extension loads only when used

    return CoreEngine()


def default_image_solver() -> ImageSolver:
    """Return the default engine for images, spectrafit-core; loaded as in `default_engine`.

    Returns:
        ImageSolver: A `spectrafit.fitting._core.CoreEngine`.
    """
    from spectrafit.fitting._core import CoreEngine  # noqa: PLC0415  # lazy: the core extension loads only when used

    return CoreEngine()
