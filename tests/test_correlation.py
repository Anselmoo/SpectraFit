"""Stored covariance and `corr(q1, q2)` on demand."""

import math
import pickle
import sys
from pathlib import Path
from typing import assert_type

import pytest
from hypothesis import given
from hypothesis import strategies as st

from spectrafit.errors import SpectraFitError
from spectrafit.project import (
    REGISTRY,
    CorrelationError,
    Covariance,
    ModelledResult,
    ObjectStore,
    OperationRef,
    ParameterValue,
    content_hash,
    content_hash_of_body,
    corr,
)
from spectrafit.schema import dump_body

H0 = "sha256:" + "00" * 32
H1 = "sha256:" + "11" * 32
OPERATION = OperationRef(name="fit", digest=H0)

NAMES = ("g1.amplitude", "g1.center", "g1.sigma")
MATRIX = (
    (4.0, 1.2, -0.5),
    (1.2, 9.0, 0.3),
    (-0.5, 0.3, 1.0),
)


def _covariance() -> Covariance:
    return Covariance(names=NAMES, matrix=MATRIX)


def _result(covariance: Covariance | None) -> ModelledResult:
    return ModelledResult(
        parents=(H1,),
        parameters=tuple(
            ParameterValue(name=name, value=float(i), sigma=math.sqrt(MATRIX[i][i]), unit="eV")
            for i, name in enumerate(NAMES)
        ),
        operation=OPERATION,
        covariance=covariance,
    )


# ---------------------------------------------------------------- corr


def test_corr_is_the_covariance_over_the_product_of_the_standard_deviations() -> None:
    cov = _covariance()
    assert corr(cov, "g1.amplitude", "g1.center") == pytest.approx(1.2 / (2.0 * 3.0))
    assert corr(cov, "g1.center", "g1.sigma") == pytest.approx(0.3 / 3.0)
    assert corr(cov, "g1.amplitude", "g1.sigma") == pytest.approx(-0.5 / 2.0)


def test_corr_of_a_quantity_with_itself_is_one() -> None:
    assert corr(_covariance(), "g1.center", "g1.center") == 1.0


def test_corr_is_symmetric_in_its_arguments() -> None:
    cov = _covariance()
    assert corr(cov, "g1.sigma", "g1.amplitude") == corr(cov, "g1.amplitude", "g1.sigma")


def test_corr_uses_the_other_triangle_when_one_entry_is_missing() -> None:
    cov = Covariance(names=("a", "b"), matrix=((1.0, None), (0.5, 1.0)))
    assert corr(cov, "a", "b") == pytest.approx(0.5)
    assert corr(cov, "b", "a") == pytest.approx(0.5)  # its own row: the mirror is the gap


@pytest.mark.parametrize(
    ("matrix", "pair"),
    [
        (((1.0, None), (None, 1.0)), ("a", "b")),  # no covariance entry
        (((None, None), (None, 1.0)), ("a", "b")),  # no variance of the first
        (((1.0, 0.1), (0.1, None)), ("a", "b")),  # no variance of the second
        (((None, 0.0), (0.0, 1.0)), ("a", "a")),  # no variance, same quantity
        (((0.0, 0.0), (0.0, 1.0)), ("a", "b")),  # zero variance
        (((1.0, 2.0), (2.0, 1.0)), ("a", "b")),  # |r| = 2: not a covariance
    ],
)
def test_corr_without_a_usable_entry_raises_a_typed_error(
    matrix: tuple[tuple[float | None, ...], ...], pair: tuple[str, str]
) -> None:
    cov = Covariance(names=("a", "b"), matrix=matrix)
    with pytest.raises(CorrelationError, match="Next step"):
        corr(cov, *pair)


@pytest.mark.parametrize("pair", [("a", "zz"), ("zz", "a"), ("zz", "yy")])
def test_corr_of_an_unknown_name_raises_a_typed_error(pair: tuple[str, str]) -> None:
    cov = Covariance(names=("a", "b"), matrix=((1.0, 0.1), (0.1, 1.0)))
    with pytest.raises(CorrelationError, match="not in the covariance"):
        corr(cov, *pair)


def test_the_messages_name_the_quantity_and_the_next_step() -> None:
    cov = Covariance(names=("a", "b"), matrix=((1.0, None), (None, None)))
    with pytest.raises(CorrelationError) as unknown:
        corr(cov, "a", "zz")
    assert str(unknown.value) == (
        "'zz' is not in the covariance. "
        "Next step: use one of the parameter names the covariance was stored with."
    )
    with pytest.raises(CorrelationError) as second:
        corr(cov, "a", "b")
    assert str(second.value) == (
        "the variance of 'b' is missing or not positive. "
        "Next step: fit with that parameter free, or leave it out."
    )
    with pytest.raises(CorrelationError) as first:
        corr(cov, "b", "a")
    assert str(first.value) == (
        "the variance of 'b' is missing or not positive. "
        "Next step: fit with that parameter free, or leave it out."
    )
    gap = Covariance(names=("a", "b"), matrix=((1.0, None), (None, 1.0)))
    with pytest.raises(CorrelationError) as missing:
        corr(gap, "a", "b")
    assert str(missing.value) == (
        "the covariance of 'a' and 'b' is missing. "
        "Next step: fit with both parameters free, or leave one out."
    )
    wrong = Covariance(names=("a", "b"), matrix=((1.0, 2.0), (2.0, 1.0)))
    with pytest.raises(CorrelationError) as beyond:
        corr(wrong, "a", "b")
    assert str(beyond.value) == (
        "the stored covariance gives a correlation of 2, beyond +-1. "
        "Next step: store the covariance the engine returned, unchanged."
    )


def test_the_variance_message_names_the_first_quantity_when_it_is_the_bad_one() -> None:
    cov = Covariance(names=("a", "b"), matrix=((None, None), (None, 1.0)))
    with pytest.raises(CorrelationError, match=r"variance of 'a' is"):
        corr(cov, "a", "b")


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_correlation_at_the_rounding_limit_is_clamped_and_beyond_it_is_refused(
    sign: float,
) -> None:
    at_limit = 1.0 + 1e-9
    cov = Covariance(names=("a", "b"), matrix=((1.0, sign * at_limit), (sign * at_limit, 1.0)))
    assert corr(cov, "a", "b") == sign
    beyond = Covariance(names=("a", "b"), matrix=((1.0, sign * 1.001), (sign * 1.001, 1.0)))
    with pytest.raises(CorrelationError):
        corr(beyond, "a", "b")


def test_the_unknown_name_is_echoed_bounded() -> None:
    cov = Covariance(names=("a",), matrix=((1.0,),))
    with pytest.raises(CorrelationError) as caught:
        corr(cov, "a", "x" * 5000)
    assert len(str(caught.value)) < 400


def test_correlation_error_is_a_spectrafit_error_and_pickles() -> None:
    error = CorrelationError("p", "n")
    assert isinstance(error, SpectraFitError)
    copy = pickle.loads(pickle.dumps(error))  # noqa: S301  # our own bytes
    assert str(copy) == "p. Next step: n."


def test_a_correlation_within_rounding_of_one_is_clamped() -> None:
    cov = Covariance(names=("a", "b"), matrix=((1.0, 1.0 + 1e-13), (1.0 + 1e-13, 1.0)))
    assert corr(cov, "a", "b") == 1.0


def test_negative_zero_in_a_covariance_is_stored_as_zero() -> None:
    cov = Covariance(names=("a", "b"), matrix=((1.0, -0.0), (-0.0, 1.0)))
    assert repr(cov.matrix[0][1]) == "0.0"
    assert corr(cov, "a", "b") == 0.0


def _psd(factors: list[list[float]]) -> tuple[tuple[float, ...], ...]:
    """Return ``A @ A.T`` for a list of rows, symmetric and positive semi-definite.

    Args:
        factors (list[list[float]]): The rows of ``A``.

    Returns:
        tuple[tuple[float, ...], ...]: The product, entry by entry with the same summation order.
    """
    return tuple(
        tuple(sum(x * y for x, y in zip(row_i, row_j, strict=True)) for row_j in factors)
        for row_i in factors
    )


_ENTRY = st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False)


@st.composite
def _covariances(draw: st.DrawFn) -> Covariance:
    size = draw(st.integers(min_value=2, max_value=5))
    factors = draw(st.lists(st.lists(_ENTRY, min_size=3, max_size=3), min_size=size, max_size=size))
    names = tuple(f"p{i}" for i in range(size))
    return Covariance(names=names, matrix=_psd(factors))


def _usable(cov: Covariance, a: str, b: str) -> bool:
    # Both variances normal floats: a subnormal one has no relative precision.
    i, j = cov.names.index(a), cov.names.index(b)
    smallest = sys.float_info.min
    return (cov.matrix[i][i] or 0.0) >= smallest and (cov.matrix[j][j] or 0.0) >= smallest


_SUBNORMAL = _psd([[4.774567609553039e-161, 0.0, 0.0], [8.287164777714895e-159, 0.0, 0.0]])
"""Factors near 1e-160 give subnormal products, so the stored matrix is not positive
semi-definite in floating point: exact r**2 of the stored entries 1.00089, computed r 1.00044."""


@given(cov=_covariances(), data=st.data())
def test_correlation_of_a_psd_matrix_is_symmetric_and_within_one(
    cov: Covariance, data: st.DataObject
) -> None:
    a = data.draw(st.sampled_from(cov.names))
    b = data.draw(st.sampled_from(cov.names))
    if not _usable(cov, a, b):
        with pytest.raises(CorrelationError):
            corr(cov, a, b)
        return
    r = corr(cov, a, b)
    assert -1.0 <= r <= 1.0
    assert r == corr(cov, b, a)
    if a == b:
        assert r == 1.0


def test_a_subnormal_variance_is_refused_not_turned_into_a_correlation_beyond_one() -> None:
    """The Hypothesis case: subnormal entries carry an absolute, not a relative, rounding."""
    cov = Covariance(names=("p0", "p1"), matrix=_SUBNORMAL)
    assert cov.matrix[0][0] == pytest.approx(2.28e-321)
    assert not _usable(cov, "p0", "p1")
    with pytest.raises(CorrelationError) as caught:
        corr(cov, "p0", "p1")
    assert str(caught.value) == (
        "the variance of 'p0' is below the smallest normal float and has lost its relative "
        "precision. Next step: rescale the parameter, for example fit it in a smaller unit."
    )
    with pytest.raises(CorrelationError, match="variance of 'p1' is below"):
        corr(cov, "p1", "p0")  # both are subnormal; the first named is reported
    with pytest.raises(CorrelationError, match="variance of 'p0' is below"):
        corr(cov, "p0", "p0")


def test_a_zero_variance_is_reported_as_not_positive_not_as_subnormal() -> None:
    cov = Covariance(names=("a", "b"), matrix=((0.0, 0.0), (0.0, 1.0)))
    with pytest.raises(CorrelationError) as caught:
        corr(cov, "a", "b")
    assert str(caught.value) == (
        "the variance of 'a' is missing or not positive. "
        "Next step: fit with that parameter free, or leave it out."
    )


def test_the_smallest_normal_variance_is_the_first_one_accepted() -> None:
    smallest = sys.float_info.min
    below = math.nextafter(smallest, 0.0)
    at = Covariance(names=("a", "b"), matrix=((smallest, 0.0), (0.0, 1.0)))
    assert corr(at, "a", "b") == 0.0
    assert corr(at, "a", "a") == 1.0
    tiny = Covariance(names=("a", "b"), matrix=((below, 0.0), (0.0, 1.0)))
    with pytest.raises(CorrelationError, match="variance of 'a' is below"):
        corr(tiny, "a", "b")
    with pytest.raises(CorrelationError, match="variance of 'a' is below"):
        corr(tiny, "b", "a")


@pytest.mark.parametrize(
    "variance",
    [
        pytest.param(sys.float_info.min, id="float_info.min"),
        1e-200,
        1.0,
        1e200,
        pytest.param(sys.float_info.max, id="float_info.max"),
    ],
)
def test_a_perfect_correlation_is_one_at_every_normal_scale(variance: float) -> None:
    """``sqrt(var_i) * sqrt(var_j)`` neither underflows nor overflows for normal variances."""
    cov = Covariance(names=("a", "b"), matrix=((variance, variance), (variance, variance)))
    assert corr(cov, "a", "b") == pytest.approx(1.0, abs=4 * sys.float_info.epsilon)
    half = Covariance(names=("a", "b"), matrix=((variance, variance / 2), (variance / 2, variance)))
    assert corr(half, "a", "b") == pytest.approx(0.5, rel=4 * sys.float_info.epsilon)


@given(
    cov=_covariances(),
    data=st.data(),
    scale=st.floats(min_value=0.1, max_value=10.0),
)
def test_rescaling_one_quantity_leaves_the_correlation_unchanged(
    cov: Covariance, data: st.DataObject, scale: float
) -> None:
    """Rows and columns of one parameter scaled by c > 0 (a unit change) keep every r."""
    a = data.draw(st.sampled_from(cov.names))
    b = data.draw(st.sampled_from(cov.names))
    if a == b or not _usable(cov, a, b):
        return
    k = cov.names.index(a)
    scaled = tuple(
        tuple(
            None if v is None else v * (scale if r == k else 1.0) * (scale if c == k else 1.0)
            for c, v in enumerate(row)
        )
        for r, row in enumerate(cov.matrix)
    )
    other = Covariance(names=cov.names, matrix=scaled)
    assert corr(other, a, b) == pytest.approx(corr(cov, a, b), abs=1e-9)


# ---------------------------------------------------------------- stored with the result


def test_the_covariance_is_part_of_a_modelled_result() -> None:
    result = _result(_covariance())
    assert result.covariance == _covariance()
    assert _result(None).covariance is None


def test_covariance_names_must_be_parameters_of_the_result() -> None:
    other = Covariance(names=("g1.amplitude", "not.a.parameter"), matrix=((1.0, 0.0), (0.0, 1.0)))
    with pytest.raises(ValueError, match=r"not\.a\.parameter"):
        _result(other)


def test_corr_returns_the_correlation_from_the_stored_covariance(tmp_path: Path) -> None:
    store = ObjectStore(root=tmp_path)
    result = _result(_covariance())
    content_id = store.put(result)
    stored = store.get(ModelledResult, content_id, REGISTRY)
    assert isinstance(stored.document, ModelledResult)
    assert stored.document == result
    assert stored.document.covariance is not None
    assert corr(stored.document.covariance, "g1.amplitude", "g1.center") == pytest.approx(0.2)
    assert corr(stored.document.covariance, "g1.sigma", "g1.sigma") == 1.0
    for i, q1 in enumerate(NAMES):
        for j, q2 in enumerate(NAMES):
            expected = MATRIX[i][j] / math.sqrt(MATRIX[i][i] * MATRIX[j][j])
            assert corr(stored.document.covariance, q1, q2) == pytest.approx(expected, rel=1e-15)


def test_a_missing_entry_survives_the_store_as_a_gap(tmp_path: Path) -> None:
    held_fixed = Covariance(names=("g1.amplitude", "g1.center"), matrix=((4.0, None), (None, None)))
    store = ObjectStore(root=tmp_path)
    content_id = store.put(_result(held_fixed))
    stored = store.get(ModelledResult, content_id, REGISTRY)
    assert isinstance(stored.document, ModelledResult)
    assert stored.document.covariance == held_fixed
    assert stored.document.covariance is not None
    with pytest.raises(CorrelationError):
        corr(stored.document.covariance, "g1.amplitude", "g1.center")


def test_a_result_without_covariance_stores_the_same_bytes_as_before() -> None:
    """The new field is left out when unset, so older ids do not change."""
    assert "covariance" not in dump_body(_result(None))
    assert "covariance" in dump_body(_result(_covariance()))


def test_public_types() -> None:
    cov = Covariance(names=("a",), matrix=((1.0,),))
    assert_type(corr(cov, "a", "a"), float)
    assert_type(cov, Covariance)


def test_the_id_of_a_result_with_a_covariance_is_frozen() -> None:
    # 1-0-1 bodies: a changed id means a changed hash definition or field encoding. The
    # MODEL is part of an id, so the same body has its first id under MODEL 1 and another under 2.
    result = _result(_covariance())
    first = "sha256:926e1113c828c1ed583484e061e89a09d8748f1013a1e44c714a5b545ce0d664"
    assert content_hash_of_body("modelled_result", 1, dump_body(result)) == first
    second = "sha256:1d1b8584e6f5e416de0a8f391c236d9b013d22c9b4090fba4177ec37c81f68f1"
    assert content_hash(result) == second


def test_an_asymmetric_covariance_is_refused() -> None:
    """An asymmetric matrix would make corr(a, b) differ from corr(b, a)."""
    with pytest.raises(ValueError, match=r"entries \(0, 1\) and \(1, 0\) differ"):
        Covariance(names=("a", "b"), matrix=((1.0, 0.2), (0.7, 1.0)))


def test_rounding_asymmetry_is_accepted_and_gaps_stay_gaps() -> None:
    near = Covariance(names=("a", "b"), matrix=((1.0, 0.2), (0.2 * (1 + 1e-12), 1.0)))
    assert corr(near, "a", "b") == pytest.approx(corr(near, "b", "a"), rel=1e-11)
    one_sided = Covariance(names=("a", "b"), matrix=((1.0, 0.2), (None, 1.0)))
    assert corr(one_sided, "b", "a") == pytest.approx(0.2)
