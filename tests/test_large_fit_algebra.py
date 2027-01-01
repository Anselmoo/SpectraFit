"""The algebra of the check and of T0 gives the same bits at any BLAS thread count.

A threaded OpenBLAS cuts its sums by the thread count, so the stationarity block and the T0
covariance of a large fit moved in the last bits between fresh processes. Above the
limits of `is_large` the algebra runs without BLAS. The tests here

- run the check, T0 and the Ljung-Box test in fresh processes with 1, 2 and more BLAS threads, on
  both sides of each limit, and compare every float as ``float.hex``;
- hold the BLAS-free routines to their defining equations and to LAPACK;
- show that a fit below the limits still takes the plain NumPy call, bit for bit.
"""

import hashlib
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.replay.worker import exact_text

from spectrafit.fitting import FitData
from spectrafit.fitting.autocorrelation import ljung_box
from spectrafit.fitting.engine import Vector
from spectrafit.fitting.linearisation import linearise
from spectrafit.fitting.stable_algebra import (
    STABLE_COLUMNS,
    STABLE_ROWS,
    STABLE_WORK,
    dot,
    gram,
    is_large,
    least_squares,
    norm,
    thin_svd,
    times,
)
from spectrafit.fitting.stationarity import stationarity_from
from spectrafit.fitting.t0 import t0_from
from spectrafit.model.components import (
    FitModel,
    GaussianPeak,
    ParameterSpec,
    parameter_names,
)

# These tests do not show equal digests on two runners of one class; that needs a second runner.

ROOT = Path(__file__).resolve().parent.parent
EPS = float(np.finfo(np.float64).eps)
#: BLAS threads of the fresh processes that must agree.
THREADS = (1, 2, 7)
#: (points, peaks) with three free parameters each: the last size below and the first above the
#: limit of rows, a tall fit, the limit of work, and more columns than LAPACK keeps on one thread.
SIZES = ((10_000, 1), (10_001, 1), (60_000, 4), (694, 8), (695, 8), (5_000, 5), (300, 9), (300, 14))


def digest(points: int, peaks: int) -> str:
    """Return the digest of the check, T0 and Ljung-Box of a sum of Gaussians, without the engine.

    Args:
        points (int): Points.
        peaks (int): Peaks, each with a free height, centre and width.

    Returns:
        str: SHA-256 of the exact text of the three results.
    """
    model = FitModel(
        components=tuple(
            GaussianPeak(
                id=f"p{k}",
                amplitude=ParameterSpec(value=1.0 + 0.1 * k),
                center=ParameterSpec(value=3.0 * k),
                sigma=ParameterSpec(value=0.6),
            )
            for k in range(peaks)
        )
    )
    x = np.linspace(-4.0, 3.0 * peaks + 1.0, points)
    names = parameter_names(model)
    values = dict(zip(names, _starts(peaks), strict=True))

    def curve(at: Mapping[str, float]) -> Vector:
        total = np.zeros(points)
        for k in range(peaks):
            z = (x - at[f"p{k}.center"]) / at[f"p{k}.sigma"]
            total += at[f"p{k}.amplitude"] * np.exp(-0.5 * z * z)
        return total

    noise = np.random.default_rng(points).normal(size=points) * 0.01
    y = curve(values) + noise
    data = FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=(0.01,) * points,
        axis_unit="1",
        value_unit="1",
    )
    lin = linearise(curve, model, data, values)
    check = stationarity_from(lin)
    text = exact_text(check) + exact_text(t0_from(lin, stationarity=check))
    text += exact_text(ljung_box(lin.residual_array(), 10))
    return hashlib.sha256(text.encode()).hexdigest()


def _starts(peaks: int) -> list[float]:
    return [v for k in range(peaks) for v in (1.0 + 0.1 * k, 3.0 * k, 0.6)]


def test_the_check_and_t0_have_the_same_bits_at_any_blas_thread_count() -> None:
    program = (
        "from tests.test_large_fit_algebra import SIZES, digest\n"
        "for size in SIZES: print(size, digest(*size))"
    )
    running = [
        subprocess.Popen(  # noqa: S603 -- fixed argv: this interpreter and a constant program
            [sys.executable, "-c", program],
            cwd=ROOT,
            env=os.environ | {"OPENBLAS_NUM_THREADS": str(threads)},
            stdout=subprocess.PIPE,
            text=True,
        )
        for threads in THREADS
    ]
    single, *pooled = [process.communicate()[0].splitlines() for process in running]
    assert [process.returncode for process in running] == [0] * len(THREADS)
    assert len(single) == len(SIZES)
    assert [other for other in pooled if other != single] == []


@pytest.mark.parametrize(
    ("rows", "columns", "large"),
    [
        (0, 1, False),
        (STABLE_ROWS - 1, 1, False),
        (STABLE_ROWS, 1, False),
        (STABLE_ROWS + 1, 1, True),
        (1, STABLE_COLUMNS - 1, False),
        (1, STABLE_COLUMNS, False),
        (1, STABLE_COLUMNS + 1, True),
        (STABLE_WORK // 400 - 1, 20, False),
        (STABLE_WORK // 400, 20, False),
        (STABLE_WORK // 400 + 1, 20, True),
    ],
)
def test_the_limits_of_a_large_fit(rows: int, columns: int, large: bool) -> None:  # noqa: FBT001  a parametrised case
    assert is_large(rows, columns) is large


def _tall(rows: int, columns: int, seed: int = 0) -> Vector:
    return np.random.default_rng(seed).normal(size=(rows, columns))


@pytest.mark.parametrize(("rows", "columns"), [(STABLE_ROWS, 2), (1000, 20), (30, 25)])
def test_a_fit_below_the_limits_keeps_the_bits_of_the_plain_call(rows: int, columns: int) -> None:
    a, b = _tall(rows, columns), _tall(rows, 1, seed=1)[:, 0]
    small = np.linspace(1.0, 2.0, columns)
    assert dot(b, b) == float(b @ b)
    assert norm(b) == float(np.linalg.norm(b))
    np.testing.assert_array_equal(gram(a, b), a.T @ b)
    np.testing.assert_array_equal(times(a, small), a @ small)
    np.testing.assert_array_equal(least_squares(a, b), np.linalg.lstsq(a, b, rcond=None)[0])
    for ours, plain in zip(thin_svd(a), np.linalg.svd(a, full_matrices=False), strict=True):
        np.testing.assert_array_equal(ours, plain)


#: Shapes above a limit: by rows, by work, by columns (tall, square, wide, odd and even).
LARGE = (
    (10_001, 1),
    (10_001, 2),
    (30_000, 11),
    (1_500, 20),
    (60, 26),
    (27, 27),
    (40, 33),
    (30, 41),
)


@pytest.mark.parametrize(("rows", "columns"), LARGE)
def test_the_products_equal_blas_to_rounding(rows: int, columns: int) -> None:
    assert is_large(rows, columns)
    a, b = _tall(rows, columns), _tall(rows, 3, seed=1)
    small = _tall(columns, 2, seed=2)
    bound = 50.0 * EPS * rows
    np.testing.assert_allclose(gram(a, b), a.T @ b, rtol=0.0, atol=bound)
    np.testing.assert_allclose(gram(a, b[:, 0]), a.T @ b[:, 0], rtol=0.0, atol=bound)
    np.testing.assert_allclose(times(a, small), a @ small, rtol=0.0, atol=bound)
    np.testing.assert_allclose(times(a, small[:, 0]), a @ small[:, 0], rtol=0.0, atol=bound)


@pytest.mark.parametrize("size", [10_001, 10_240, 10_241, 400_000])
def test_the_scalar_product_adds_every_block_once(size: int) -> None:
    whole = np.arange(size, dtype=np.float64) % 7.0
    assert dot(whole, np.ones(size)) == float(np.sum(whole))
    assert norm(np.full(size, 2.0)) == pytest.approx(2.0 * size**0.5, rel=4.0 * EPS)


def _is_svd(a: Vector, u: Vector, s: Vector, vt: Vector) -> None:
    """Assert the defining equations of a thin SVD to rounding of the largest singular value."""
    k = min(a.shape)
    assert (u.shape, s.shape, vt.shape) == ((a.shape[0], k), (k,), (k, a.shape[1]))
    assert bool(np.all(np.diff(s) <= 0.0))
    assert bool(np.all(s >= 0.0))
    bound = 40.0 * EPS * max(a.shape) ** 0.5 * k
    np.testing.assert_allclose((u * (s / s[0])) @ vt, a / s[0], rtol=0.0, atol=bound)
    np.testing.assert_allclose(
        s / s[0], np.linalg.svd(a, compute_uv=False) / s[0], rtol=0.0, atol=bound
    )


@pytest.mark.parametrize(("rows", "columns"), LARGE)
def test_the_large_svd_meets_its_defining_equations(rows: int, columns: int) -> None:
    a = _tall(rows, columns)
    u, s, vt = thin_svd(a)
    _is_svd(a, u, s, vt)
    np.testing.assert_allclose(u.T @ u, np.eye(s.size), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(vt @ vt.T, np.eye(s.size), rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("scale", [1e-300, 1e-160, 1.0, 1e160, 1e300])
def test_the_large_svd_neither_overflows_nor_underflows(scale: float) -> None:
    a = _tall(60, 30)
    s, reference = thin_svd(a * scale)[1], np.linalg.svd(a)[1]
    np.testing.assert_allclose(s / scale, reference, rtol=1e-12)


def test_the_large_svd_keeps_a_small_singular_value() -> None:
    """A Gram matrix would lose 1e-10 to rounding: its square is below the double precision."""
    left, right = np.linalg.qr(_tall(200, 30))[0], np.linalg.qr(_tall(30, 30, seed=1))[0]
    s = np.geomspace(1.0, 1e-10, 30)
    np.testing.assert_allclose(thin_svd((left * s) @ right.T)[1], s, rtol=0.0, atol=1e-14)


def test_the_large_svd_of_dependent_and_zero_columns_keeps_all_right_vectors() -> None:
    a = _tall(200, 30)
    a[:, 7], a[:, 9] = a[:, 3] - 2.0 * a[:, 4], 0.0
    u, s, vt = thin_svd(a)
    _is_svd(a, u, s, vt)
    assert int(np.count_nonzero(s > 1e-12 * s[0])) == 28
    np.testing.assert_allclose(vt @ vt.T, np.eye(30), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(a @ vt[28:].T, 0.0, atol=1e-12)


def test_the_large_svd_of_a_zero_matrix_and_of_one_that_is_not_finite() -> None:
    u, s, vt = thin_svd(np.zeros((40, 30)))
    assert (float(np.abs(u).max()), float(s.max())) == (0.0, 0.0)
    np.testing.assert_array_equal(vt, np.eye(30))
    for bad in (np.nan, np.inf):
        a = _tall(40, 30)
        a[3, 4] = bad
        with pytest.raises(np.linalg.LinAlgError, match="not finite"):
            thin_svd(a)


def test_rotations_that_do_not_settle_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("spectrafit.fitting.stable_algebra.MOST_SWEEPS", 1)
    with pytest.raises(np.linalg.LinAlgError, match="did not converge"):
        thin_svd(_tall(60, 30))


@pytest.mark.parametrize(("rows", "columns"), [(10_001, 3), (60, 26), (30, 41)])
def test_the_large_least_squares_step_equals_lapack(rows: int, columns: int) -> None:
    a, b = _tall(rows, columns), _tall(rows, 1, seed=1)[:, 0]
    reference = np.linalg.lstsq(a, b, rcond=None)[0]
    np.testing.assert_allclose(least_squares(a, b), reference, rtol=0.0, atol=1e-11)


def test_the_large_least_squares_step_is_the_shortest_one_at_a_deficient_rank() -> None:
    a, b = _tall(100, 30), _tall(100, 1, seed=1)[:, 0]
    a[:, 5] = a[:, 6]
    ours = least_squares(a, b)
    np.testing.assert_allclose(ours, np.linalg.lstsq(a, b, rcond=None)[0], rtol=0.0, atol=1e-11)
    assert ours[5] == pytest.approx(ours[6], abs=1e-12)


@settings(max_examples=40, deadline=None)
@given(
    rows=st.integers(1, 70),
    columns=st.integers(26, 45),
    decades=st.integers(0, 14),
    seed=st.integers(0, 2**32 - 1),
)
def test_any_large_svd_meets_its_defining_equations(
    rows: int, columns: int, decades: int, seed: int
) -> None:
    a = _tall(rows, columns, seed) * np.logspace(0.0, -decades, columns)
    _is_svd(a, *thin_svd(a))
