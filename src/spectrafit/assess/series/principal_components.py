r"""Principal component analysis of a series of spectra.

With the mean spectrum \(\bar x\) removed from every row, the centred matrix has the thin singular
value decomposition \(X - \bar x = U S V^T\). The loadings are \(V\) (unit length, one component
per column, over the axis), the scores are \(U S\) (one row per spectrum) and the explained
variance ratio of component k is \(s_k^2 / \sum_j s_j^2\). The covariance matrix is never formed,
which would square the condition number. Points are neither weighted nor scaled to unit variance.

Centring takes one degree of freedom, so n spectra of p points have min(n - 1, p) components, and
all of them are returned. It also means that fractions that sum to one in every spectrum show one
component fewer than there are species: three species that only convert into each other give two.

The last bits of the result depend on the linear algebra library and its thread count, so a digest
of these arrays need not replay.
"""

from typing import Final

import numpy as np
from pydantic import BaseModel, ConfigDict

from spectrafit.assess.series._matrix import (
    Matrix,
    MatrixLike,
    SeriesError,
    Vector,
    as_matrix,
    column_signs,
    read_only,
)

METHOD_ID: Final = "pca-centred-svd"
"""Identifier of this method."""

MIN_SPECTRA: Final = 2
"""Fewest spectra that have a variance."""

ROUNDING_FACTOR: Final = 64.0
"""A spread of at most this many ulps of the data's magnitude counts as none."""

LARGEST_VALUE: Final = 1e290
"""Largest magnitude accepted: sums over a whole series stay below the double range."""


class PcaResult(BaseModel):
    """The principal components of a series, largest variance first.

    The centred series is ``scores @ loadings.T``. Every array is read-only. The sign of each
    component is fixed: the largest loading by magnitude is positive.

    Attributes:
        mean (Vector): The mean spectrum, one value per axis point.
        scores (Matrix): One row per spectrum, one column per component.
        loadings (Matrix): One row per axis point, one unit-length column per component.
        explained_variance_ratio (Vector): The share of the total variance per component; the
            shares sum to one.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    mean: Vector
    scores: Matrix
    loadings: Matrix
    explained_variance_ratio: Vector


def pca(spectra: MatrixLike) -> PcaResult:
    """Decompose a series of spectra into all its principal components.

    Args:
        spectra (MatrixLike): One spectrum per row, all on one common axis.

    Returns:
        PcaResult: The mean spectrum, scores, loadings and explained variance ratios.

    Raises:
        SeriesError: A matrix that is not finite, real and two-dimensional, fewer than two
            spectra, or spectra that differ by no more than the rounding of the largest value.

    Examples:
        >>> result = pca([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
        >>> result.scores[:, 0].tolist()
        [-1.0, 0.0, 1.0]
        >>> result.explained_variance_ratio.tolist()
        [1.0, 0.0]
    """
    matrix = as_matrix(spectra, "spectra")
    if matrix.shape[0] < MIN_SPECTRA:
        problem = "one spectrum has no variance to decompose"
        raise SeriesError(problem, "pass at least two spectra, one per row")
    largest = float(np.max(np.abs(matrix)))
    if largest > LARGEST_VALUE:
        problem = f"a value of {largest:.1e} is too large to average in double precision"
        raise SeriesError(problem, "express the intensities in a larger unit")
    mean = matrix.mean(axis=0)
    centred = matrix - mean
    if float(np.max(np.abs(centred))) <= ROUNDING_FACTOR * np.finfo(np.float64).eps * largest:
        problem = f"all spectra are the same within rounding of the largest value, {largest:.1e}"
        raise SeriesError(
            problem, "pass the different spectra of the series, without a large constant column"
        )
    left, singular, right = np.linalg.svd(centred, full_matrices=False)
    count = min(matrix.shape[0] - 1, matrix.shape[1])
    loadings = right[:count].T
    signs = column_signs(loadings)
    relative = (singular / singular[0]) ** 2
    return PcaResult(
        mean=read_only(mean),
        scores=read_only(left[:, :count] * singular[:count] * signs),
        loadings=read_only(loadings * signs),
        explained_variance_ratio=read_only(relative[:count] / relative.sum()),
    )
