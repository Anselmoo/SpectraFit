"""Matrix products and decompositions whose bits do not depend on the number of threads.

A threaded BLAS cuts a long sum where its thread count says, so the last bits of a large fit could
differ between two processes. `is_large` tells where that can happen. Below its limits every
function here is the plain NumPy call; above them it takes NumPy's own loops, in blocks of
`BLOCK_ROWS` added in order. The decomposition of a large matrix is a Householder reduction to its
triangle and one-sided Jacobi rotations of that (`thin_svd`).

The module knows nothing of models or fits.
"""

import math
from typing import Final

import numpy as np
from numpy.linalg import LinAlgError

from spectrafit.fitting.engine import Vector

_EPS: Final = float(np.finfo(np.float64).eps)


STABLE_ROWS: Final = 10_000
"""Most points a BLAS call may see (`is_large`): OpenBLAS threads a dot product from 10001 on."""


STABLE_COLUMNS: Final = 25
"""Most columns a LAPACK decomposition may see: from 26 on its divide and conquer is threaded."""


STABLE_WORK: Final = 400_000
"""Most ``rows * columns^2`` a BLAS call may see: OpenBLAS threads matrix-vector products from
460800 ``rows * columns`` and matrix products from 524288 ``rows * columns^2`` on."""


BLOCK_ROWS: Final = 1024
"""Rows of one block of a sum over the points of a large fit, a constant so its order is fixed."""


MOST_SWEEPS: Final = 60
"""Sweeps after which the Jacobi rotations of `_jacobi` give up; about ten are usual."""


def is_large(rows: int, columns: int = 1) -> bool:
    r"""Tell whether the bits of a BLAS or LAPACK result could depend on the thread count.

    A threaded BLAS cuts its sums where the thread count says, and a sum of floats depends on the
    cut, so the last bits of a large fit moved from process to process. Below the limits OpenBLAS
    0.3.34, the one of the pinned NumPy wheel, runs on one thread or gives the bits it gives on one:
    measured for 1 to 19 threads at every column count on the edge of the limits. There the algebra
    of a fit stays the plain NumPy call. Above them it takes NumPy's own loops, which never call
    BLAS and have no threads, in blocks of `BLOCK_ROWS` added in order.

    Args:
        rows (int): Points.
        columns (int): Parameters.

    Returns:
        bool: True above `STABLE_ROWS`, `STABLE_COLUMNS` or
            :math:`rows \cdot columns^2 =` `STABLE_WORK`.

    Examples:
        >>> is_large(10_000), is_large(10_001), is_large(50, 25), is_large(50, 26)
        (False, True, False, True)
    """
    return rows > STABLE_ROWS or columns > STABLE_COLUMNS or rows * columns**2 > STABLE_WORK


def _blocks(rows: int) -> list[slice]:
    """Return the blocks of `BLOCK_ROWS` rows, in order; the last one may be shorter.

    Args:
        rows (int): Points.

    Returns:
        list[slice]: The blocks.
    """
    return [slice(start, start + BLOCK_ROWS) for start in range(0, rows, BLOCK_ROWS)]


def dot(a: Vector, b: Vector) -> float:
    """Return the scalar product of two vectors, the same bits at any thread count.

    Args:
        a (Vector): ``(n,)``.
        b (Vector): ``(n,)``.

    Returns:
        float: ``a @ b``.

    Examples:
        >>> dot(np.array([1.0, 2.0]), np.array([3.0, 4.0]))
        11.0
    """
    if not is_large(a.size):
        return float(a @ b)
    return float(_row_products(a[None, :], b)[0])


def norm(a: Vector) -> float:
    """Return the Euclidean length of a vector, the same bits at any thread count.

    Args:
        a (Vector): ``(n,)``.

    Returns:
        float: ``||a||``.

    Examples:
        >>> norm(np.array([3.0, 4.0]))
        5.0
    """
    return math.sqrt(dot(a, a)) if is_large(a.size) else float(np.linalg.norm(a))


def gram(a: Vector, b: Vector) -> Vector:
    """Return the products of the columns of two tall matrices, the same bits at any thread count.

    Args:
        a (Vector): ``(n, p)``.
        b (Vector): ``(n, q)``, or one column ``(n,)``.

    Returns:
        Vector: ``a.T @ b``, ``(p, q)`` or ``(p,)``.

    Examples:
        >>> gram(np.array([[1.0], [2.0]]), np.array([[3.0], [4.0]])).tolist()
        [[11.0]]
    """
    if not is_large(a.shape[0], max(1, a.shape[1], *b.shape[1:])):
        return np.asarray(a.T @ b, dtype=np.float64)
    total = np.zeros((a.shape[1], *b.shape[1:]), dtype=np.float64)
    for block in _blocks(a.shape[0]):
        total += np.einsum("ki,k...->i...", a[block], b[block])
    return total


def times(a: Vector, b: Vector) -> Vector:
    """Return a tall matrix times a small one, the same bits at any thread count.

    Args:
        a (Vector): ``(n, p)``.
        b (Vector): ``(p, q)``, or one column ``(p,)``.

    Returns:
        Vector: ``a @ b``, ``(n, q)`` or ``(n,)``.

    Examples:
        >>> times(np.array([[1.0, 2.0]]), np.array([[3.0], [4.0]])).tolist()
        [[11.0]]
    """
    if not is_large(a.shape[0], max(1, a.shape[1], *b.shape[1:])):
        return np.asarray(a @ b, dtype=np.float64)
    return np.asarray(np.einsum("ik,k...->i...", a, b), dtype=np.float64)


def _row_products(rows: Vector, vector: Vector) -> Vector:
    """Return the scalar product of each row with a vector, summed block by block without BLAS.

    Args:
        rows (Vector): ``(m, n)``.
        vector (Vector): ``(n,)``.

    Returns:
        Vector: ``rows @ vector``, ``(m,)``.
    """
    total = np.zeros(rows.shape[0], dtype=np.float64)
    for block in _blocks(vector.size):
        total += np.einsum("ij,j->i", rows[:, block], vector[block])
    return total


def _reflect(rows: Vector, vector: Vector, factor: float) -> None:
    r"""Apply the reflection :math:`I - \tau v v^T` to each row, in place.

    Args:
        rows (Vector): ``(m, n)``, changed.
        vector (Vector): :math:`v`, ``(n,)``.
        factor (float): :math:`\tau`.
    """
    for k, product in enumerate(_row_products(rows, vector)):
        rows[k] -= (factor * product) * vector


def _householder(a: Vector) -> tuple[Vector, Vector]:
    r"""Return the thin QR decomposition of a tall matrix by Householder reflections.

    The columns are stored as rows, so that each sum over the points runs over adjacent numbers.

    Args:
        a (Vector): ``(n, p)`` with ``n >= p``, finite, no square of an entry overflows.

    Returns:
        tuple[Vector, Vector]: ``Q^T``, ``(p, n)`` with orthonormal rows, and ``R``, ``(p, p)``
            upper triangular.
    """
    columns = np.array(a.T, dtype=np.float64, order="C")
    p, n = columns.shape
    reflections: list[tuple[Vector, float]] = []
    for k in range(p):
        vector = columns[k, k:].copy()
        size = float(np.abs(vector).max())
        if size == 0.0:
            reflections.append((vector, 0.0))
            continue
        vector /= size
        vector[0] += math.copysign(math.sqrt(_row_products(vector[None, :], vector)[0]), vector[0])
        factor = 2.0 / float(_row_products(vector[None, :], vector)[0])
        _reflect(columns[k:, k:], vector, factor)
        reflections.append((vector, factor))
    q = np.eye(p, n, dtype=np.float64)
    for k in reversed(range(p)):
        _reflect(q[k:, k:], *reflections[k])
    return q, np.triu(columns[:, :p].T)


def _pairings(count: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return rounds of disjoint pairs that together hold every pair of ``count`` indices once.

    Args:
        count (int): How many indices.

    Returns:
        list[tuple[np.ndarray, np.ndarray]]: The first and the second index of each pair, by
            round (the circle method); an odd index sits out one round.
    """
    seats = list(range(count + count % 2))
    half = len(seats) // 2
    rounds: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(len(seats) - 1):
        pairs = [
            (min(pair), max(pair))
            for pair in zip(seats[:half], reversed(seats[half:]), strict=True)
            if max(pair) < count
        ]
        first, second = [i for i, _ in pairs], [j for _, j in pairs]
        rounds.append((np.array(first, dtype=np.intp), np.array(second, dtype=np.intp)))
        seats = [seats[0], seats[-1], *seats[1:-1]]
    return rounds


def _jacobi(r: Vector) -> tuple[Vector, Vector, Vector]:
    r"""Return the singular value decomposition of a small square matrix by one-sided Jacobi.

    Plane rotations of the columns make each pair orthogonal, :math:`R V = U S`. A pair counts as
    orthogonal at :math:`|g_i \cdot g_j| \le p \varepsilon \lVert g_i \rVert \lVert g_j \rVert`,
    or at :math:`\varepsilon^2 \lVert R \rVert^2`, below which its angle is rounding of ``R``.

    Args:
        r (Vector): ``(p, p)``, finite, no square of an entry overflows.

    Returns:
        tuple[Vector, Vector, Vector]: ``U`` (a zero column where the singular value is 0), ``S``
            descending and ``V^T``, always orthogonal.

    Raises:
        LinAlgError: The rotations did not converge in `MOST_SWEEPS` sweeps.
    """
    p = r.shape[0]
    columns, turned = np.array(r.T, dtype=np.float64, order="C"), np.eye(p, dtype=np.float64)
    floor = _EPS**2 * float(np.sum(columns * columns))
    rounds = _pairings(p)
    for _ in range(MOST_SWEEPS):
        settled = True
        for first, second in rounds:
            one, two = columns[first], columns[second]
            left, right = np.sum(one * one, axis=1), np.sum(two * two, axis=1)
            across = np.sum(one * two, axis=1)
            limit = np.maximum(p * _EPS * np.sqrt(left) * np.sqrt(right), floor)
            open_pairs = np.abs(across) > limit
            if not bool(np.any(open_pairs)):
                continue
            settled = False
            i, j = first[open_pairs], second[open_pairs]
            ratio = (right - left)[open_pairs] / (2.0 * across[open_pairs])
            tangent = np.copysign(1.0, ratio) / (np.abs(ratio) + np.hypot(1.0, ratio))
            cosine = 1.0 / np.hypot(1.0, tangent)
            c, s = cosine[:, None], (cosine * tangent)[:, None]
            for matrix in (columns, turned):
                one, two = matrix[i], matrix[j]
                matrix[i], matrix[j] = c * one - s * two, s * one + c * two
        if settled:
            values = np.sqrt(np.sum(columns * columns, axis=1))
            order = np.argsort(-values, kind="stable")
            values, columns = values[order], columns[order]
            divisor = np.where(values > 0.0, values, 1.0)[:, None]
            return (columns / divisor).T, values, turned[order]
    message = "the Jacobi rotations did not converge"
    raise LinAlgError(message)


def thin_svd(a: Vector) -> tuple[Vector, Vector, Vector]:
    r"""Return the thin singular value decomposition, the same bits at any thread count.

    A large matrix (`is_large`) is reduced by Householder reflections to its triangle, which
    `_jacobi` decomposes; both use NumPy's own loops only. :math:`A^T A` is not formed, so small
    singular values keep their digits.

    Args:
        a (Vector): ``(n, p)``, at least one row and one column.

    Returns:
        tuple[Vector, Vector, Vector]: ``U`` ``(n, k)``, ``S`` descending and ``V^T`` ``(k, p)``
            with ``k = min(n, p)``. For a large matrix a singular value of exactly 0 has a zero
            left vector (of the shorter side's: a wide matrix is decomposed as its transpose).

    Raises:
        LinAlgError: The iteration did not converge, or a large matrix is not finite.

    Examples:
        >>> u, s, vt = thin_svd(np.array([[3.0, 0.0], [0.0, 4.0], [0.0, 0.0]]))
        >>> u.shape, s.tolist(), vt.shape
        ((3, 2), [4.0, 3.0], (2, 2))
    """
    rows, columns = a.shape
    if not is_large(rows, columns):
        u, s, vt = np.linalg.svd(a, full_matrices=False)
        return u, s, vt
    if rows < columns:
        u, s, vt = thin_svd(a.T)
        return vt.T, s, u.T
    size = float(np.abs(a).max())
    if not math.isfinite(size):
        message = "the matrix is not finite"
        raise LinAlgError(message)
    if size == 0.0:
        return np.zeros((rows, columns)), np.zeros(columns), np.eye(columns)
    q, r = _householder(a / size)
    u, s, vt = _jacobi(r)
    return times(q.T, u), s * size, vt


def least_squares(a: Vector, b: Vector) -> Vector:
    r"""Return the shortest least-squares solution, the same bits at any thread count.

    Args:
        a (Vector): ``(n, p)``, at least one column.
        b (Vector): ``(n,)``.

    Returns:
        Vector: ``numpy.linalg.lstsq(a, b, rcond=None)``: directions with a singular value of at
            most :math:`\varepsilon \max(n, p)` of the largest are left out.

    Examples:
        >>> least_squares(np.array([[2.0], [0.0]]), np.array([6.0, 1.0])).round(12).tolist()
        [3.0]
    """
    if not is_large(*a.shape):
        q, *_ = np.linalg.lstsq(a, b, rcond=None)
        return q
    u, s, vt = thin_svd(a)
    kept = s > _EPS * max(a.shape) * s[0]
    along = _row_products(u.T[kept], b) / s[kept]
    return np.asarray(np.einsum("k,kj->j", along, vt[kept]), dtype=np.float64)
