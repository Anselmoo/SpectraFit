"""Mandatory DiffBasis: no default basis, no one-sided sigma, shifts beside sigma.

A diff ``b - a`` carries the basis its sigma rests on. Quadrature for `independent_bound`, the
supplied covariance for `covariance_given`, a typed not-yet-available error for `paired_bootstrap`;
a systematic shift is named next to sigma and never added into it.
"""

import math
import sys
from fractions import Fraction
from typing import Final

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from spectrafit.errors import NotYetAvailableError
from spectrafit.project.diff_basis import (
    PAIRED_BOOTSTRAP_ISSUE,
    CovarianceGiven,
    Diff,
    DiffBasis,
    DiffError,
    DiffResult,
    DiffSide,
    IndependentBound,
    PairedBootstrap,
    SystematicShift,
    diff,
)
from spectrafit.project.uncertainty import NoSigma, Sigma

RTOL: Final = 1e-12
"""Relative tolerance of a difference, its sigma and its significance."""

INDEPENDENT: Final = IndependentBound(kind="independent_bound")

_SIGMAS = st.floats(min_value=1e-150, max_value=1e150)
"""Sigmas whose squares and their sum stay normal, finite floats."""
_VALUES = st.floats(min_value=-1e6, max_value=1e6)


def _side(value: float, sigma: float | None) -> DiffSide:
    """Build an operand with a sigma, or with the typed reason it has none.

    Args:
        value (float): The value.
        sigma (float | None): Its sigma; None for no sigma.

    Returns:
        DiffSide: The operand.
    """
    uncertainty = (
        NoSigma(reason="at_bound")
        if sigma is None
        else Sigma(value=sigma, method="engine_covariance")
    )
    return DiffSide(value=value, uncertainty=uncertainty)


def _payload(basis: dict[str, str | float] | None) -> dict[str, object]:
    """Give the plain form of a diff of 1.0 +- 0.3 and 1.5 +- 0.4, with or without a basis.

    Args:
        basis (dict[str, str | float] | None): The basis in plain form; None leaves it out.

    Returns:
        dict[str, object]: The plain form for `Diff.model_validate`.
    """
    side_a = {
        "value": 1.0,
        "uncertainty": {"kind": "sigma", "value": 0.3, "method": "engine_covariance"},
    }
    side_b = {
        "value": 1.5,
        "uncertainty": {"kind": "sigma", "value": 0.4, "method": "engine_covariance"},
    }
    payload: dict[str, object] = {"a": side_a, "b": side_b}
    if basis is not None:
        payload["basis"] = basis
    return payload


def test_a_diff_without_basis_is_refused() -> None:
    """A diff without a basis, with a None basis or with an unknown basis is refused."""
    with pytest.raises(ValidationError, match="basis"):
        Diff.model_validate(_payload(None))
    with pytest.raises(ValidationError, match="basis"):
        Diff.model_validate({**_payload(None), "basis": None})
    with pytest.raises(ValidationError, match="one_sided"):
        Diff.model_validate(_payload({"kind": "one_sided"}))
    with pytest.raises(DiffError, match="without a DiffBasis"):
        diff(_side(1.0, 0.3), _side(1.5, 0.4), basis=None)
    with pytest.raises(ValidationError, match="kind"):
        IndependentBound.model_validate({})


def test_a_diff_with_a_basis_validates_from_its_plain_form() -> None:
    """The same plain form with a basis validates and keeps the basis it was given."""
    request = Diff.model_validate(_payload({"kind": "independent_bound"}))
    assert request.basis == INDEPENDENT
    result = request.result()
    assert result.basis == INDEPENDENT
    assert result.delta == pytest.approx(0.5, rel=RTOL)


@settings(max_examples=200, deadline=None)
@given(a=_VALUES, b=_VALUES, sigma_a=_SIGMAS, sigma_b=_SIGMAS)
def test_independent_bound_is_quadrature(
    a: float, b: float, sigma_a: float, sigma_b: float
) -> None:
    """With independent_bound the combined sigma is sqrt(sigma_a**2 + sigma_b**2) to rtol 1e-12."""
    result = diff(_side(a, sigma_a), _side(b, sigma_b), basis=INDEPENDENT)
    assert result.sigma == pytest.approx(math.sqrt(sigma_a**2 + sigma_b**2), rel=RTOL, abs=0.0)
    assert result.delta == b - a


def test_independent_bound_of_three_and_four_is_five() -> None:
    """A worked case: sigmas 3 and 4 combine to exactly 5."""
    result = diff(_side(0.0, 3.0), _side(1.0, 4.0), basis=INDEPENDENT)
    assert result.sigma == 5.0
    assert result.significance == pytest.approx(0.2, rel=RTOL)


@pytest.mark.parametrize(("sigma_a", "sigma_b", "missing"), [(0.3, None, "b"), (None, 0.4, "a")])
def test_a_one_sided_sigma_is_refused(
    sigma_a: float | None, sigma_b: float | None, missing: str
) -> None:
    """A diff where only one operand has a sigma is refused, naming the operand without one."""
    with pytest.raises(DiffError, match=f"only one operand.*operand {missing} has none"):
        diff(_side(1.0, sigma_a), _side(1.5, sigma_b), basis=INDEPENDENT)
    with pytest.raises(ValidationError, match="only one operand"):
        Diff(a=_side(1.0, sigma_a), b=_side(1.5, sigma_b), basis=INDEPENDENT)


def test_a_diff_without_any_sigma_is_refused() -> None:
    """A diff where neither operand has a sigma cannot be stated in sigma units either."""
    with pytest.raises(DiffError, match="neither operand"):
        diff(_side(1.0, None), _side(1.5, None), basis=INDEPENDENT)


@settings(max_examples=200, deadline=None)
@given(
    sigma_a=st.floats(min_value=1e-100, max_value=1e100),
    ratio=st.floats(min_value=1e-3, max_value=1e3),
    correlation=st.floats(min_value=-0.9, max_value=0.9),
)
def test_covariance_given_uses_the_supplied_covariance(
    sigma_a: float, ratio: float, correlation: float
) -> None:
    """With covariance_given the sigma is sqrt(sigma_a**2 + sigma_b**2 - 2 cov) to rtol 1e-12."""
    sigma_b = sigma_a * ratio
    covariance = correlation * sigma_a * sigma_b
    basis = CovarianceGiven(kind="covariance_given", covariance=covariance)
    result = diff(_side(2.0, sigma_a), _side(3.0, sigma_b), basis=basis)
    scale = max(sigma_a, sigma_b)
    expected = scale * math.sqrt(
        (sigma_a / scale) ** 2 + (sigma_b / scale) ** 2 - 2 * covariance / scale / scale
    )
    assert result.sigma == pytest.approx(expected, rel=RTOL, abs=0.0)
    assert result.basis == basis


def test_covariance_given_worked_cases() -> None:
    """Zero covariance is quadrature; a positive one shrinks sigma, a negative one grows it."""
    a, b = _side(0.0, 3.0), _side(1.0, 4.0)
    zero = diff(a, b, basis=CovarianceGiven(kind="covariance_given", covariance=0.0))
    assert zero.sigma == diff(a, b, basis=INDEPENDENT).sigma
    positive = diff(a, b, basis=CovarianceGiven(kind="covariance_given", covariance=6.0))
    assert positive.sigma == pytest.approx(math.sqrt(9 + 16 - 12), rel=RTOL)
    negative = diff(a, b, basis=CovarianceGiven(kind="covariance_given", covariance=-6.0))
    assert negative.sigma == pytest.approx(math.sqrt(9 + 16 + 12), rel=RTOL)


@pytest.mark.parametrize(
    "covariance",
    [
        pytest.param(12.0 * (1 + 1e-6), id="12*(1+1e-6)"),
        pytest.param(-12.0 * (1 + 1e-6), id="-12*(1+1e-6)"),
    ],
)
def test_covariance_beyond_cauchy_schwarz_is_refused(covariance: float) -> None:
    """A covariance larger than sigma_a * sigma_b in magnitude is not a covariance of the pair."""
    basis = CovarianceGiven(kind="covariance_given", covariance=covariance)
    with pytest.raises(DiffError, match="correlation"):
        diff(_side(0.0, 3.0), _side(1.0, 4.0), basis=basis)


@pytest.mark.parametrize("sigma", [1e-120, 1.0, 1e120])
def test_fully_correlated_equal_operands_have_no_sigma(sigma: float) -> None:
    """Equal sigmas with correlation one leave no variance at any scale: refused, not zero."""
    basis = CovarianceGiven(kind="covariance_given", covariance=sigma * sigma)
    with pytest.raises(DiffError, match="no usable variance"):
        diff(_side(0.0, sigma), _side(1.0, sigma), basis=basis)


def test_a_non_finite_covariance_is_refused() -> None:
    """The supplied covariance is finite."""
    with pytest.raises(ValidationError):
        CovarianceGiven(kind="covariance_given", covariance=math.nan)


def test_paired_bootstrap_is_known_but_not_available_yet() -> None:
    """paired_bootstrap validates as a basis; computing it raises the typed not-yet error."""
    request = Diff.model_validate(_payload({"kind": "paired_bootstrap"}))
    assert request.basis == PairedBootstrap(kind="paired_bootstrap")
    with pytest.raises(NotYetAvailableError) as raised:
        request.result()
    assert raised.value.feature == "paired_bootstrap"
    assert raised.value.issue == PAIRED_BOOTSTRAP_ISSUE
    assert raised.value.planned == "a later release"
    assert "is not available in this version" in str(raised.value)
    with pytest.raises(NotYetAvailableError):
        diff(_side(0.0, 3.0), _side(1.0, 4.0), basis=PairedBootstrap(kind="paired_bootstrap"))


def test_a_systematic_shift_is_reported_next_to_sigma_not_in_it() -> None:
    """A named shift appears in the result by name and value; sigma and delta are unchanged."""
    shift = SystematicShift(name="Calibrate(+0.15 eV)", value=0.15)
    plain = Diff(a=_side(7112.0, 0.03), b=_side(7112.2, 0.04), basis=INDEPENDENT).result()
    shifted = Diff(
        a=_side(7112.0, 0.03), b=_side(7112.2, 0.04), basis=INDEPENDENT, shifts=(shift,)
    ).result()
    assert shifted.sigma == plain.sigma
    assert shifted.delta == plain.delta
    assert shifted.significance == plain.significance
    assert shifted.shifts == (shift,)
    assert [s.name for s in shifted.shifts] == ["Calibrate(+0.15 eV)"]
    assert plain.shifts == ()
    assert shifted.sigma != pytest.approx(math.hypot(plain.sigma, shift.value))


def test_the_result_is_frozen_and_validated() -> None:
    """The result refuses a zero sigma and cannot be changed after it is built."""
    with pytest.raises(ValidationError):
        DiffResult(delta=0.0, sigma=0.0, basis=INDEPENDENT)
    with pytest.raises(ValidationError):
        SystematicShift(name="", value=0.1)
    result = DiffResult(delta=0.1, sigma=0.5, basis=INDEPENDENT)
    with pytest.raises(ValidationError):
        result.sigma = 1.0  # ty: ignore[invalid-assignment]  # frozen: the assignment must fail


def test_a_forged_basis_outside_the_union_is_not_computed() -> None:
    """A diff built past validation with a basis of no known kind fails, never yields a sigma."""
    forged = Diff.model_construct(
        a=_side(0.0, 3.0), b=_side(1.0, 4.0), basis=SystematicShift(name="x", value=0.0)
    )
    with pytest.raises(AssertionError, match="SystematicShift"):
        forged.result()


def test_a_forged_uncertainty_outside_the_union_is_not_read_as_a_sigma() -> None:
    """An operand built past validation with no known uncertainty kind fails, never as a sigma."""
    forged = DiffSide.model_construct(value=0.0, uncertainty=INDEPENDENT)
    with pytest.raises(AssertionError, match="IndependentBound"):
        diff(forged, _side(1.0, 4.0), basis=INDEPENDENT)


@pytest.mark.parametrize(
    ("a", "b", "basis", "problem", "next_step"),
    [
        pytest.param(
            None,
            None,
            INDEPENDENT,
            "neither operand of the diff has a sigma",
            "give both operands a sigma before stating it in sigma units",
            id="no sigma",
        ),
        pytest.param(
            0.1,
            None,
            INDEPENDENT,
            "only one operand of the diff has a sigma; operand b has none",
            "give both operands a sigma; a one-sided sigma is banned",
            id="one-sided",
        ),
        pytest.param(
            3.0,
            4.0,
            None,
            "a diff without a DiffBasis is refused",
            "pass IndependentBound, CovarianceGiven or PairedBootstrap",
            id="no basis",
        ),
        pytest.param(
            3.0,
            4.0,
            CovarianceGiven(kind="covariance_given", covariance=13.0),
            "the covariance exceeds sigma_a * sigma_b in magnitude (|correlation| > 1)",
            "supply the covariance of the two operands",
            id="correlation above one",
        ),
        pytest.param(
            2.0,
            2.0,
            CovarianceGiven(kind="covariance_given", covariance=4.0),
            "the covariance leaves no usable variance for the diff",
            "check the covariance; fully correlated equal operands have none",
            id="no variance left",
        ),
    ],
)
def test_a_refused_diff_says_what_is_wrong_and_what_to_do(
    a: float | None, b: float | None, basis: DiffBasis | None, problem: str, next_step: str
) -> None:
    """The refusal a user reads names the cause and the next step."""
    with pytest.raises(DiffError) as raised:
        diff(_side(1.0, a), _side(1.5, b), basis=basis)
    assert (raised.value.problem, raised.value.next_step) == (problem, next_step)


def test_the_least_usable_variance_is_refused_and_one_ulp_more_is_not() -> None:
    """Sigmas 1 and 1: a variance of exactly 8 eps of their squared sum, or half of it, is noise."""
    a, b = _side(0.0, 1.0), _side(1.0, 1.0)
    limit = 1.0 - 8 * sys.float_info.epsilon
    for covariance in (limit, 1.0 - 4 * sys.float_info.epsilon):
        basis = CovarianceGiven(kind="covariance_given", covariance=covariance)
        with pytest.raises(DiffError, match="no usable variance"):
            diff(a, b, basis=basis)
    below = CovarianceGiven(kind="covariance_given", covariance=math.nextafter(limit, 0.0))
    assert diff(a, b, basis=below).sigma > 0.0


@pytest.mark.parametrize("smaller", ["a", "b"])
def test_the_least_usable_variance_is_relative_to_both_squared_sigmas(smaller: str) -> None:
    """The threshold is 8 eps of sigma_a**2 + sigma_b**2, a little under 16 eps for unlike ones.

    Sigmas 1 - 1e-5 and 1 and the covariance that leaves exactly 2**-48 = 16 eps: that is above
    8 eps of the squared sum, so the diff has the sigma 2**-24.
    """
    ratio = 1.0 - 1e-5
    while Fraction(ratio * ratio) * 2**52 % 1:
        ratio = math.nextafter(ratio, 0.0)
    covariance = (1.0 + ratio * ratio - 2.0**-48) / 2.0
    assert math.fsum((ratio * ratio, 1.0, -2 * covariance)) == 2.0**-48
    sides = (_side(0.0, ratio), _side(1.0, 1.0))
    a, b = sides if smaller == "a" else sides[::-1]
    basis = CovarianceGiven(kind="covariance_given", covariance=covariance)

    assert diff(a, b, basis=basis).sigma == 2.0**-24


def test_a_correlation_at_the_rounding_allowance_is_not_called_too_large() -> None:
    """1 + 1e-9 is still read as rounding of 1; the refusal is then the lost variance."""
    basis = CovarianceGiven(kind="covariance_given", covariance=1.0 + 1e-9)
    with pytest.raises(DiffError, match="no usable variance"):
        diff(_side(0.0, 1.0), _side(1.0, 1.0), basis=basis)
