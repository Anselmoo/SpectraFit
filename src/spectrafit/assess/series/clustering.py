"""k-means clustering of a series of spectra.

Lloyd's algorithm from centres the caller gives: every spectrum goes to the nearest centre by
Euclidean distance (the first of equally near ones), every centre moves to the mean of its
spectra, and this repeats until no spectrum changes its cluster. Nothing is random, so the same
start gives the same labels, and label k is the regime that start k grew into.

The end point is a local optimum that depends on the start. For an operando series, start from one
measured spectrum of each regime; another choice of starts that gives other groups says the
regimes are not well separated. The time order of the series is not used.
"""

from typing import Final

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict

from spectrafit.assess.series._matrix import (
    Matrix,
    MatrixLike,
    SeriesError,
    as_matrix,
    power_of_two,
    read_only,
)

METHOD_ID: Final = "k-means-lloyd"
"""Identifier of this method."""

type Labels = npt.NDArray[np.intp]
"""One cluster number per spectrum, from 0."""


class KMeansResult(BaseModel):
    """The clusters of a series; both arrays are read-only.

    Attributes:
        labels (Labels): The cluster of each spectrum, numbered as the initial centres.
        centres (Matrix): The mean spectrum of each cluster, one per row.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    labels: Labels
    centres: Matrix


def kmeans(
    spectra: MatrixLike, initial_centres: MatrixLike, *, max_iter: int = 300
) -> KMeansResult:
    """Group the spectra of a series around the given start centres.

    Args:
        spectra (MatrixLike): One spectrum per row, all on one common axis; the scores of a
            `pca` work as well.
        initial_centres (MatrixLike): One start per cluster and row, for example
            ``spectra[[0, 25, 49]]``.
        max_iter (int): Most rounds, at least 1.

    Returns:
        KMeansResult: The labels and the mean spectrum of each cluster.

    Raises:
        SeriesError: A matrix that is not finite, real and two-dimensional, centres of another
            length than the spectra, a cluster that loses all its spectra (two equal starts, or
            more clusters than spectra), or labels that still change after ``max_iter`` rounds.

    Examples:
        >>> series = [[0.0], [0.2], [5.0], [5.2]]
        >>> kmeans(series, [[0.0], [5.0]]).labels.tolist()
        [0, 0, 1, 1]
    """
    original = as_matrix(spectra, "spectra")
    start = as_matrix(initial_centres, "initial centres")
    if start.shape[1] != original.shape[1]:
        problem = (
            f"the initial centres have {start.shape[1]} points, the spectra {original.shape[1]}"
        )
        raise SeriesError(problem, "take the centres on the axis of the spectra")
    scale = max(power_of_two(original), power_of_two(start))
    matrix, centres = original / scale, start / scale
    previous: Labels | None = None
    for _ in range(max_iter + 1):
        labels = _nearest(matrix, centres)
        if previous is not None and np.array_equal(labels, previous):
            return KMeansResult(labels=read_only(labels), centres=read_only(centres * scale))
        centres = _means(matrix, labels, centres.shape[0])
        previous = labels
    problem = f"the clusters still change after {max_iter} rounds"
    raise SeriesError(problem, "raise max_iter, or start from more typical spectra")


def _nearest(matrix: Matrix, centres: Matrix) -> Labels:
    """Give the nearest centre of each spectrum, the first of equally near ones.

    Args:
        matrix (Matrix): The scaled spectra.
        centres (Matrix): The scaled centres.

    Returns:
        Labels: One centre number per spectrum.
    """
    distances = np.stack([((matrix - centre) ** 2).sum(axis=1) for centre in centres])
    return np.argmin(distances, axis=0)


def _means(matrix: Matrix, labels: Labels, count: int) -> Matrix:
    """Average the spectra of each cluster.

    Args:
        matrix (Matrix): The scaled spectra.
        labels (Labels): The cluster of each spectrum.
        count (int): The number of clusters.

    Returns:
        Matrix: One mean per row.

    Raises:
        SeriesError: A cluster without a spectrum.
    """
    empty = np.flatnonzero(np.bincount(labels, minlength=count) == 0)
    if empty.size:
        problem = f"cluster {int(empty[0])} has no spectrum left"
        raise SeriesError(problem, "start from different spectra, or ask for fewer clusters")
    return np.stack([matrix[labels == k].mean(axis=0) for k in range(count)])
