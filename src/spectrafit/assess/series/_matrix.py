"""Checks and scaling shared by the multivariate series methods.

A series is a matrix with one spectrum per row and one axis point per column, all spectra on one
common grid. Nothing is filled in or dropped here: a masked, missing or non-finite value is
refused, because every method of this package would spread it over all its results.
"""

from collections.abc import Sequence
from typing import Final

import numpy as np
import numpy.typing as npt

from spectrafit.errors import SpectraFitError

type Vector = npt.NDArray[np.float64]
"""A 1-D float64 array."""

type Matrix = npt.NDArray[np.float64]
"""A 2-D float64 array."""

type MatrixLike = Matrix | Sequence[Vector] | Sequence[Sequence[float]]
"""What the series methods accept as a matrix: a 2-D array, a sequence of 1-D arrays or nested
sequences of numbers."""

MATRIX_NDIM: Final = 2
"""Dimensions of a series: spectra by axis points."""


class SeriesError(SpectraFitError, ValueError):
    """A series, a set of loadings or a start that cannot give a defensible result."""


def as_real(values: MatrixLike | Vector | Sequence[float], name: str) -> Matrix | Vector:
    """Check that an input holds only unmasked real numbers and copy it to float64.

    The shape and the finiteness of the values are left to the caller.

    Args:
        values (MatrixLike | Vector | Sequence[float]): The input.
        name (str): What it is, for the message.

    Returns:
        Matrix | Vector: A fresh, C-contiguous float64 copy.

    Raises:
        SeriesError: A masked array, also as one row or entry of a nested sequence, rows of
            different lengths, or an entry that is no real number.
    """
    if _holds_a_mask(values):
        problem = f"the {name} are or contain a masked array, and its mask would be lost"
        raise SeriesError(problem, "cut the masked points from every row and pass plain arrays")
    try:
        raw = np.asarray(values)
    except ValueError as error:
        problem = f"the {name} are not a rectangular matrix"
        raise SeriesError(problem, "bring all rows to the same length") from error
    if raw.dtype.kind not in "iuf":
        problem = f"the {name} hold values of type {raw.dtype}, not real numbers"
        raise SeriesError(problem, "pass integers or floats")
    return np.array(raw, dtype=np.float64, order="C")


def _holds_a_mask(values: MatrixLike | Vector | Sequence[float] | float) -> bool:
    """Tell whether an input or anything nested in it is a masked array.

    ``np.asarray`` keeps the data of a masked row in a list and drops its mask without a word.
    An array is not searched: an object array, the only kind that can hold one, is refused later.

    Args:
        values (MatrixLike | Vector | Sequence[float] | float): The input, a row or an entry.

    Returns:
        bool: True also for a masked array in which no value is masked, and for ``np.ma.masked``.
    """
    if isinstance(values, np.ma.MaskedArray):
        return True
    if isinstance(values, Sequence) and not isinstance(values, str | bytes):
        return any(_holds_a_mask(item) for item in values)
    return False


def as_matrix(values: MatrixLike, name: str) -> Matrix:
    """Check a matrix of real, finite numbers and copy it to float64.

    Args:
        values (MatrixLike): The matrix.
        name (str): What it is, for the message.

    Returns:
        Matrix: A fresh, C-contiguous float64 copy.

    Raises:
        SeriesError: What `as_real` refuses, not two dimensions, an empty matrix or a non-finite
            entry.
    """
    matrix = as_real(values, name)
    if matrix.ndim != MATRIX_NDIM or matrix.size == 0:
        problem = f"the {name} have the shape {matrix.shape}, not (rows, columns)"
        raise SeriesError(problem, "pass a non-empty two-dimensional matrix")
    if not np.isfinite(matrix).all():
        problem = f"the {name} are not finite everywhere"
        raise SeriesError(problem, "repair or cut the NaN or infinite points first")
    return matrix


def power_of_two(matrix: Matrix) -> float:
    """Give the power of two just above the largest magnitude of a matrix.

    Dividing by it is exact for normal numbers and brings every entry into [-1, 1], so squares,
    cubes and fourth powers neither overflow nor vanish, whatever the unit of the data.

    Args:
        matrix (Matrix): Finite values.

    Returns:
        float: The scale, at most 2^1023; 1 for a matrix of zeros.
    """
    largest = float(np.max(np.abs(matrix)))
    _, exponent = np.frexp(largest)
    return float(np.ldexp(1.0, min(int(exponent), 1023)))


def column_signs(loadings: Matrix) -> Vector:
    """Give the sign per column that makes its largest entry by magnitude positive.

    The sign of a component is arbitrary. This rule fixes it, so the same data give the same
    result; of equal magnitudes the first row decides.

    Args:
        loadings (Matrix): One component per column.

    Returns:
        Vector: 1 or -1 per column.
    """
    rows = np.argmax(np.abs(loadings), axis=0)
    peaks = loadings[rows, np.arange(loadings.shape[1])]
    return np.where(peaks < 0.0, -1.0, 1.0)


def read_only[Array: np.ndarray](array: Array) -> Array:
    """Make an array read-only, in place.

    Args:
        array (Array): An array this package owns.

    Returns:
        Array: The same array.
    """
    array.setflags(write=False)
    return array
