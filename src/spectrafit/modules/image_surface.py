r"""A smooth background under an image: a polynomial surface of degree 2.

.. math:: B(u, v) = b_0 + b_1 u + b_2 v + b_3 u^2 + b_4 u v + b_5 v^2,

with :math:`u` the row coordinate and :math:`v` the axis, both from the middle of the image.
`fit_surface` fits it to the points outside the regions that hold peaks. The surface is linear in
its coefficients, so the weighted fit and its covariance are exact.

**Weights.** The square root of a count is no usable sigma here: a point that counted too little
gets too much weight, and the surface comes out too low. For counts the sigma is therefore the root
of the fitted surface itself, and the fit is repeated until that stands still, which gives the
maximum-likelihood surface of Poisson counts.

The surface and a peak are not fitted together. The error of the surface is not part of the error
of a peak that is fitted after it; `spectrafit.modules.image_fit` warns about that. Choose the
regions wide enough: at five Gaussian widths a peak has fallen to 4e-6 of its height.
"""

import math
from typing import Final, Literal

import numpy as np
from pydantic import BaseModel, Field, FiniteFloat

from spectrafit.modules.image_common import FROZEN, Vector, image_rows
from spectrafit.modules.map_region import Region, region_points
from spectrafit.prep.base import PrepInputError
from spectrafit.project.hashing import ContentHash, stored_id
from spectrafit.project.maps import Plane, SignalMap

type Weights = Literal["counts", "sigma"]
"""Where the uncertainty of a point comes from: the fitted counts, or the sigma of the image."""

LEAST_COUNTS: Final = 0.01
"""Expected counts below which a point keeps the weight it has there, so that no sigma is 0."""

_POWERS: Final = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))
_ROUNDS: Final = 8  # of the reweighting; it settles in three or four rounds


class SurfaceFit(BaseModel):
    """Which points a surface is fitted to, and how they are weighted.

    Attributes:
        exclude (tuple[Region, ...]): The regions with peaks, left out.
        weights (Weights): ``"counts"`` for raw counts, ``"sigma"`` for the sigma of the image.
    """

    model_config = FROZEN

    exclude: tuple[Region, ...] = ()
    weights: Weights = "counts"


class Surface(BaseModel):
    """A fitted polynomial surface.

    Attributes:
        source (ContentHash): Id of the image.
        row_origin (FiniteFloat): Row coordinate at :math:`u = 0`.
        axis_origin (FiniteFloat): Axis value at :math:`v = 0`.
        coefficients (tuple[FiniteFloat, ...]): :math:`b_0` to :math:`b_5`.
        covariance (tuple[tuple[FiniteFloat, ...], ...]): Their covariance, not scaled by the
            residuals.
        chi2 (float): The weighted sum of squared residuals.
        dof (int): Points used minus 6.
    """

    model_config = FROZEN

    source: ContentHash
    row_origin: FiniteFloat
    axis_origin: FiniteFloat
    coefficients: tuple[FiniteFloat, ...] = Field(min_length=6, max_length=6)
    covariance: tuple[tuple[FiniteFloat, ...], ...]
    chi2: float
    dof: int = Field(ge=1)

    @property
    def sigma(self) -> tuple[float, ...]:
        """The standard uncertainties of the coefficients.

        Returns:
            tuple[float, ...]: The roots of the diagonal of the covariance.
        """
        return tuple(math.sqrt(row[k]) for k, row in enumerate(self.covariance))

    def values_on(self, rows: Vector, axis: Vector) -> Plane:
        """Evaluate the surface on a grid.

        Args:
            rows (Vector): Row coordinates.
            axis (Vector): Axis values.

        Returns:
            Plane: One value per row and axis value.
        """
        u, v = np.meshgrid(rows - self.row_origin, axis - self.axis_origin, indexing="ij")
        return sum(
            (c * u**i * v**j for c, (i, j) in zip(self.coefficients, _POWERS, strict=True)),
            start=np.zeros_like(u),
        )


def require_counts(values: Vector) -> None:
    """Refuse values that cannot be raw counts.

    Args:
        values (Vector): The values to be weighted as counts.

    Raises:
        PrepInputError: If one is negative.
    """
    if values.size and values.min() < 0.0:
        problem = f"the lowest value is {values.min():g}, so the values are no raw counts"
        raise PrepInputError(problem, "set weights to 'sigma' and give the image a sigma")


def _least_squares(terms: Plane, y: Vector, sigma: Vector) -> tuple[Vector, Plane]:
    # the solution of a weighted linear fit, and a root R of its covariance R R^T
    q, r = np.linalg.qr(terms / sigma[:, None])
    inverse = np.linalg.inv(r)
    return inverse @ (q.T @ (y / sigma)), inverse


def fit_surface(plane: SignalMap, step: SurfaceFit | None = None) -> Surface:
    """Fit a polynomial surface of degree 2 to the background of an image.

    Args:
        plane (SignalMap): The image.
        step (SurfaceFit | None): What is left out and the weights; None for all points of an
            image of raw counts.

    Returns:
        Surface: The coefficients and their covariance.

    Raises:
        PrepInputError: If too few points remain, they do not fix the six coefficients, the
            values are no counts, or a sigma is asked for that the image does not have.
    """
    chosen = SurfaceFit() if step is None else step
    rows = image_rows(plane).values
    used = ~plane.masked_plane()
    for region in chosen.exclude:
        used &= ~region_points(plane, region)
    y, given = plane.plane()[used], plane.sigma_plane()
    if chosen.weights == "counts":
        require_counts(y)
    elif given is None or plane.sigma_correlated:
        problem = "the image has no independent uncertainties to weight the points with"
        raise PrepInputError(problem, "give the image a sigma, or use weights 'counts'")
    origins = float(rows[[0, -1]].mean()), float(plane.axis[[0, -1]].mean())
    sizes = float(np.ptp(rows)) / 2.0, float(np.ptp(plane.axis)) / 2.0
    u, v = np.meshgrid(
        (rows - origins[0]) / sizes[0], (plane.axis - origins[1]) / sizes[1], indexing="ij"
    )
    terms = np.column_stack([u[used] ** i * v[used] ** j for i, j in _POWERS])
    if y.size <= len(_POWERS) or np.linalg.matrix_rank(terms) < len(_POWERS):
        problem = f"the {y.size} points outside the regions do not fix {len(_POWERS)} coefficients"
        raise PrepInputError(problem, "leave out smaller regions")
    counting = given is None or chosen.weights == "counts"
    sigma = np.ones_like(y) if counting else given[used]
    solved, inverse = _least_squares(terms, y, sigma)
    for _ in range(_ROUNDS if counting else 0):
        sigma = np.sqrt(np.maximum(terms @ solved, LEAST_COUNTS))
        solved, inverse = _least_squares(terms, y, sigma)
    scale = np.array([sizes[0] ** -i * sizes[1] ** -j for i, j in _POWERS])
    root = inverse * scale[:, None]
    return Surface(
        source=stored_id(plane),
        row_origin=origins[0],
        axis_origin=origins[1],
        coefficients=tuple((solved * scale).tolist()),
        covariance=tuple(tuple(row) for row in (root @ root.T).tolist()),
        chi2=float((((y - terms @ solved) / sigma) ** 2).sum()),
        dof=int(y.size) - len(_POWERS),
    )
