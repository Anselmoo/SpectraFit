"""Linear interpolation with sigma and mask, shared by Regrid and Merge.

A target between points ``j`` and ``j + 1`` gets ``(1 - w) y_j + w y_{j+1}`` and the diagonal
sigma ``sqrt(((1 - w) s_j)^2 + (w s_{j+1})^2)``. A target that leans on a masked point is masked,
so nothing interpolates across a mask; a target outside the axis is refused, never extrapolated.
"""

from typing import Final, Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator

from spectrafit.signal import MAX_GRID_POINTS, bracket, uniform_grid

METHOD_ID: Final = "linear-interpolation-with-sigma"

type Vector = npt.NDArray[np.float64]
type Flags = npt.NDArray[np.bool_]


class UniformAxis(BaseModel):
    """A uniform ascending target axis ``start, start + step, ...`` up to ``stop``.

    Attributes:
        kind (Literal['uniform']): Discriminator against a bin factor.
        start (float): First point, finite.
        stop (float): The axis never passes this, finite and above ``start``.
        step (PositiveFloat): Spacing, finite.
        max_points (PositiveInt): Most points the axis may have.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["uniform"] = "uniform"
    start: float = Field(allow_inf_nan=False)
    stop: float = Field(allow_inf_nan=False)
    step: PositiveFloat = Field(allow_inf_nan=False)
    max_points: PositiveInt = MAX_GRID_POINTS

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        # require ``stop > start``.
        if self.stop <= self.start:
            message = "a target axis needs stop > start"
            raise ValueError(message)
        return self

    def points(self) -> Vector:
        """Build the axis (`spectrafit.signal.uniform_grid`).

        Returns:
            Vector: The grid, at least two points.
        """
        return uniform_grid(self.start, self.stop, self.step, self.max_points)


def interpolate(
    axis: Vector, values: Vector, sigma: Vector | None, masked: Flags, targets: Vector
) -> tuple[Vector, Vector | None, Flags]:
    """Interpolate a signal linearly at targets that lie within its axis.

    Args:
        axis (Vector): The strictly monotonic axis.
        values (Vector): The values; ignored where ``masked``.
        sigma (Vector | None): The uncertainties, or None.
        masked (Flags): True at the points that must not contribute.
        targets (Vector): Coordinates within the axis.

    Returns:
        tuple[Vector, Vector | None, Flags]: The interpolated values and uncertainties, and
            True where the target could be interpolated; both are meaningless where False.
    """
    lower, weight = bracket(axis, targets)
    free_lower, free_upper = ~masked[lower], ~masked[lower + 1]
    usable = (free_lower | (weight >= 1.0)) & (free_upper | (weight <= 0.0))
    near = np.where(free_lower, values[lower], 0.0)
    far = np.where(free_upper, values[lower + 1], 0.0)
    out = (1.0 - weight) * near + weight * far
    if sigma is None:
        return out, None, usable
    s_near = np.where(free_lower, sigma[lower], 0.0)
    s_far = np.where(free_upper, sigma[lower + 1], 0.0)
    return out, np.hypot((1.0 - weight) * s_near, weight * s_far), usable
