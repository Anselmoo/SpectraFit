"""Errors and covariances are read by name, since the parameters and the matrix differ in order."""

import math
from typing import Final

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from spectrafit.errors import SpectraFitError, close_names
from spectrafit.fitting import FitData, FitRequest, FitResult, fit_spectrum
from spectrafit.model.components import (
    FitModel,
    GaussianPeak,
    ParameterSpec,
    UnknownParameterError,
    qualified,
)
from spectrafit.project.uncertainty import CorrelationError, Covariance, NoSigma, Sigma, corr

_ONE: Final = ParameterSpec(value=1.0)
_A_SIGMA: Final = qualified(GaussianPeak(id="a", amplitude=_ONE, center=_ONE, sigma=_ONE), "sigma")


@pytest.fixture(scope="module")
def result() -> FitResult:
    """Fit two peaks whose order in the model is not the one of the alphabet.

    Returns:
        FitResult: ``b`` before ``a``; the width of ``a`` is fixed.
    """
    x = np.linspace(-6.0, 6.0, 161)
    y = 2.0 * np.exp(-0.5 * ((x + 1.5) / 0.8) ** 2) + np.exp(-0.5 * ((x - 1.5) / 1.1) ** 2)
    y += np.random.default_rng(2).normal(0.0, 0.02, x.size)
    b, a = (
        GaussianPeak(
            id=name,
            amplitude=ParameterSpec(value=height),
            center=ParameterSpec(value=centre),
            sigma=ParameterSpec(value=width, vary=name == "b"),
        )
        for name, height, centre, width in (("b", 1.8, -1.4, 0.9), ("a", 1.1, 1.4, 1.1))
    )
    data = FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=(0.02,) * x.size,
        axis_unit="1",
        value_unit="1",
    )
    return fit_spectrum(FitRequest(model=FitModel(components=(b, a)), data=data))


def test_the_error_and_the_variance_of_a_name_belong_together(result: FitResult) -> None:
    """Read by position they do not: the two orders differ."""
    covariance = result.outcome.covariance
    assert covariance is not None
    varied = tuple(p.name for p in result.outcome.parameters if p.vary)
    assert varied != covariance.names
    assert sorted(varied) == sorted(covariance.names)
    for name in varied:
        sigma = result.sigmas.of(name).sigma
        variance = covariance.entry(name, name)
        assert isinstance(sigma, Sigma)
        assert variance is not None
        assert sigma.value == pytest.approx(math.sqrt(variance), rel=1e-12)


def test_a_parameter_without_an_error_gives_its_reason(result: FitResult) -> None:
    assert result.sigmas.of(_A_SIGMA).sigma == NoSigma(reason="fixed")


def test_an_unknown_parameter_is_refused_with_close_names(result: FitResult) -> None:
    with pytest.raises(UnknownParameterError, match=r"no parameter 'a\.amplitud'.*'a\.amplitude'"):
        result.sigmas.of("a.amplitud")
    assert issubclass(UnknownParameterError, KeyError)
    assert issubclass(UnknownParameterError, SpectraFitError)


def test_an_unknown_name_of_a_covariance_is_refused_with_close_names() -> None:
    covariance = Covariance(names=("p_sigma", "p_gamma"), matrix=((1.0, 0.2), (0.2, 1.0)))
    for pair in (("p_sigm", "p_gamma"), ("p_gamma", "p_sigm")):
        with pytest.raises(CorrelationError, match=r"'p_sigm' is not in.*use one of 'p_sigma'"):
            covariance.entry(*pair)
        with pytest.raises(CorrelationError, match=r"use one of 'p_sigma'"):
            corr(covariance, *pair)


def test_a_gap_is_filled_from_its_mirror_and_stays_none_without_one() -> None:
    covariance = Covariance(
        names=("a", "b", "c"),
        matrix=((1.0, None, 0.0), (0.3, 2.0, None), (0.0, None, None)),
    )
    assert covariance.entry("a", "b") == covariance.entry("b", "a") == 0.3
    assert covariance.entry("a", "c") == 0.0
    assert covariance.entry("b", "c") is None
    assert covariance.entry("c", "c") is None


def test_a_parameter_on_its_bound_has_no_covariance_instead_of_a_zero(result: FitResult) -> None:
    """The engine holds it there and stores zeros, which would read as exactly known."""
    b, a = result.request.model.components
    assert isinstance(b, GaussianPeak)
    narrow = b.model_copy(update={"sigma": ParameterSpec(value=0.5, min=0.1, max=0.6)})
    model = FitModel(components=(narrow, a))
    bound = fit_spectrum(FitRequest(model=model, data=result.request.data))
    held, free = qualified(b, "sigma"), qualified(b, "amplitude")
    covariance = bound.outcome.covariance
    assert covariance is not None
    place = covariance.names.index(held)
    assert covariance.matrix[place][place] == 0.0
    for pair in ((held, held), (held, free), (free, held)):
        assert covariance.entry(*pair) is None
    assert covariance.entry(free, free) is not None
    assert bound.sigmas.of(held).sigma == NoSigma(reason="at_bound")


def test_a_zero_covariance_of_two_estimated_parameters_stays_a_zero() -> None:
    covariance = Covariance(names=("a", "b"), matrix=((5e-324, 0.0), (0.0, 1.0)))
    assert covariance.entry("a", "b") == 0.0
    assert covariance.entry("a", "a") == 5e-324


_ONLY_FREE: Final = (
    "only free parameters have a covariance; sigmas.of(name) of the fit says why one has none"
)


@pytest.mark.parametrize(
    ("component", "parameter", "typo_of"),
    [
        ("a", "sigma", None),
        ("a", "gamma", None),
        ("c", "sigma", None),
        ("c", "sigm", None),
        ("b", "amplitude", None),
        ("a", "amplitud", "amplitude"),
        ("b", "sigm", "sigma"),
    ],
)
def test_the_name_of_a_fixed_or_tied_parameter_is_not_answered_with_another_peak(
    component: str, parameter: str, typo_of: str | None
) -> None:
    """``a`` has a free height and ``b`` a free width; all else is fixed, tied or mistyped."""
    names = tuple(".".join(pair) for pair in (("a", "amplitude"), ("b", "sigma")))
    covariance = Covariance(names=names, matrix=((1.0, 0.2), (0.2, 1.0)))
    name = f"{component}.{parameter}"
    mistyped = (
        f". If the name is mistyped, use '{component}.{typo_of}'" if typo_of is not None else ""
    )
    with pytest.raises(CorrelationError) as error:
        covariance.entry(name, name)
    assert str(error.value) == (
        f"'{name}' is not in the covariance. Next step: {_ONLY_FREE}{mistyped}."
    )


@pytest.mark.parametrize("parameter", ["gamma", "sigma_r"])
def test_a_right_name_that_resembles_another_of_its_peak_is_not_called_mistyped(
    parameter: str,
) -> None:
    pairs = (("a", "sigma"), ("a", "sigma_l"), ("b", "sigma_r"))
    unit = tuple(tuple(row) for row in np.eye(3).tolist())
    covariance = Covariance(names=tuple(".".join(pair) for pair in pairs), matrix=unit)
    with pytest.raises(CorrelationError, match="only free parameters") as error:
        covariance.entry(f"a.{parameter}", f"a.{parameter}")
    assert "mistyped" not in str(error.value)


def test_a_fixed_width_of_a_fit_is_pointed_to_its_reason(result: FitResult) -> None:
    covariance = result.outcome.covariance
    assert covariance is not None
    with pytest.raises(CorrelationError, match="only free parameters") as error:
        covariance.entry(_A_SIGMA, _A_SIGMA)
    assert "use" not in str(error.value)


@given(
    order=st.permutations(["a", "b", "c", "d"]),
    seed=st.integers(0, 10_000),
)
def test_an_entry_does_not_depend_on_the_order_of_the_matrix(order: list[str], seed: int) -> None:
    names = ("a", "b", "c", "d")
    root = np.random.default_rng(seed).normal(size=(4, 4))
    matrix = root @ root.T
    matrix = (matrix + matrix.T) / 2.0
    places = [names.index(name) for name in order]
    moved = Covariance(
        names=tuple(order), matrix=tuple(map(tuple, matrix[np.ix_(places, places)].tolist()))
    )
    for i, row in enumerate(names):
        for j, column in enumerate(names):
            assert moved.entry(row, column) == matrix[i, j]


@pytest.mark.parametrize(
    ("known", "expected"),
    [
        (("x1",), "use 'x1'"),
        (("p1", "p2", "p3"), "use one of 'p1', 'p2', 'p3'"),
        (("p1", "p2", "p3", "p4"), "use one of 'p1', 'p2', 'p3' (+1 more)"),
    ],
)
def test_without_a_close_name_the_first_ones_are_listed(
    known: tuple[str, ...], expected: str
) -> None:
    assert close_names("zzz", known) == expected
