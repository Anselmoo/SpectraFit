r"""Varimax rotation of loadings.

Principal components mix the spectra of the species. Varimax looks for the orthogonal rotation
\(R\) of k loadings \(A\) (p points) that makes each rotated column \(L = A R\) as concentrated as
possible: it maximises \(\sum_j [\sum_i L_{ij}^4 - (\sum_i L_{ij}^2)^2 / p]\). Each step takes the
orthogonal polar factor of \(A^T (L^3 - L\,\mathrm{diag}(\sum_i L_{ij}^2) / p)\) as the next
\(R\). This is the raw varimax, without the row normalisation of Kaiser (Psychometrika 23, 187,
1958).

The steps stop when the sum of the singular values grows by less than the relative ``tol``. The
start, the steps and the rule to stop are those of the function ``_ortho_rotation`` of scikit-learn
(BSD-3-Clause, see ``THIRD_PARTY_NOTICES.md``), with the same default of 1e-6, so the loadings
agree with ``FactorAnalysis(rotation="varimax")``. It stops near the optimum, not at it: about 1e-5
away for three clear components, and much further when noise components are rotated along. Pass a
smaller ``tol`` for converged loadings. The steps can also come to rest where the criterion is
smallest, for example on two exactly symmetric mixtures. Such an end point is refused and never
returned as a varimax solution.
"""

import itertools
from typing import Final

import numpy as np
from pydantic import BaseModel, ConfigDict

from spectrafit.assess.series._matrix import (
    Matrix,
    MatrixLike,
    SeriesError,
    as_matrix,
    column_signs,
    power_of_two,
    read_only,
)

METHOD_ID: Final = "varimax-svd"
"""Identifier of this method."""

MIN_STEPS: Final = 2
"""Fewest steps that can show convergence: the criterion is compared with the step before."""

FLAT: Final = 1e-6
"""A criterion that varies by at most this share over a plane counts as flat there."""


class VarimaxResult(BaseModel):
    """Rotated loadings and the rotation that made them; both arrays are read-only.

    The columns keep the order of the input, and the largest loading of each is positive. Scores
    of the same components rotate along: ``scores @ rotation``.

    Attributes:
        loadings (Matrix): ``loadings @ rotation``, one column per rotated component.
        rotation (Matrix): The orthogonal matrix, one row per input column.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    loadings: Matrix
    rotation: Matrix


def varimax(loadings: MatrixLike, *, tol: float = 1e-6, max_iter: int = 100) -> VarimaxResult:
    """Rotate loadings to the varimax criterion.

    Args:
        loadings (MatrixLike): One row per axis point, one column per component; only the
            significant ones, for example ``result.loadings[:, :3]`` of a `pca`.
        tol (float): Relative growth below which the steps stop, positive.
        max_iter (int): Most steps, at least 2.

    Returns:
        VarimaxResult: The rotated loadings and the rotation.

    Raises:
        SeriesError: A matrix that is not finite, real and two-dimensional, is all zero or has
            more columns than rows, a wrong ``tol`` or ``max_iter``, no convergence, or an end
            point that is not a maximum.

    Examples:
        >>> mixed = [[0.8, 0.6], [1.6, 1.2], [-0.6, 0.8]]
        >>> varimax(mixed, tol=1e-12).loadings.round(6).tolist()
        [[1.0, 0.0], [2.0, 0.0], [0.0, 1.0]]
    """
    original = as_matrix(loadings, "loadings")
    points, components = original.shape
    if components > points or not original.any():
        problem = f"{components} loadings over {points} points are all zero or too many to rotate"
        raise SeriesError(problem, "pass one row per axis point and one column per component")
    if not (np.isfinite(tol) and tol > 0.0 and max_iter >= MIN_STEPS):
        problem = f"tol = {tol!r} with max_iter = {max_iter!r} cannot end in convergence"
        raise SeriesError(problem, "pass a positive tol and at least two steps")
    scaled = original / power_of_two(original)
    rotation = _rotate(scaled, tol, max_iter)
    if _rests_on_a_minimum(scaled @ rotation):
        problem = "the varimax steps came to rest where the criterion is not at its maximum"
        raise SeriesError(
            problem, "pass a smaller tol, or turn two of the columns by a few degrees first"
        )
    rotation = rotation * column_signs(scaled @ rotation)
    return VarimaxResult(loadings=read_only(original @ rotation), rotation=read_only(rotation))


def _rotate(loadings: Matrix, tol: float, max_iter: int) -> Matrix:
    """Iterate the polar-factor steps from the identity until the criterion stops growing.

    Args:
        loadings (Matrix): The scaled loadings.
        tol (float): Relative growth below which the steps stop.
        max_iter (int): Most steps.

    Returns:
        Matrix: The orthogonal rotation.

    Raises:
        SeriesError: The criterion still grows after ``max_iter`` steps.
    """
    points, components = loadings.shape
    rotation = np.eye(components)
    previous: float | None = None
    for _ in range(max_iter):
        rotated = loadings @ rotation
        slope = rotated**3 - rotated * (rotated**2).sum(axis=0) / points
        left, singular, right = np.linalg.svd(loadings.T @ slope)
        rotation = left @ right
        size = float(singular.sum())
        if previous is not None and size <= previous * (1.0 + tol):
            return rotation
        previous = size
    problem = f"the varimax rotation still changes after {max_iter} steps"
    raise SeriesError(problem, "raise max_iter, or leave out the noise components")


def _rests_on_a_minimum(rotated: Matrix) -> bool:
    r"""Tell whether rotating two columns against each other would raise the criterion clearly.

    Over the angle \(\varphi\) in one plane the criterion is a constant plus
    \((D \cos 4\varphi + N \sin 4\varphi) / 4\) (Kaiser 1958). At rest N is about zero, and D is
    positive at a maximum and negative at a minimum.

    Args:
        rotated (Matrix): The loadings at the end point.

    Returns:
        bool: True if D is negative in a plane where the criterion is not flat.
    """
    points = rotated.shape[0]
    for first, second in itertools.combinations(rotated.T, 2):
        u, v = first**2 - second**2, 2.0 * first * second
        sum_u, sum_v = float(np.sum(u)), float(np.sum(v))
        curvature = float(np.sum(u**2 - v**2)) - (sum_u**2 - sum_v**2) / points
        if curvature < -FLAT * float(np.sum((first**2 + second**2) ** 2)):
            return True
    return False
