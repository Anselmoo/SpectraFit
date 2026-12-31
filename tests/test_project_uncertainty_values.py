"""Outside values for `spectrafit.project.uncertainty`, at the edges of its branches.

`tests/test_uncertainty_numerics.py` pins the special functions at chosen points and
`tests/test_uncertainty_rules.py` the messages. This file adds references neither has:

- Student t: the finite trigonometric sums of Abramowitz and Stegun 26.7.3 and 26.7.4 and their
  printed table 26.10;
- the continued fraction: the two shapes for which the incomplete beta is elementary;
- the Stirling remainder at the smallest arguments it is used for, where its truncation error is
  known in sign and size;
- the profile interval: a two-sided quadratic, whose edges are known in closed form;
- the rules of a result at the sign, the method and the degree of freedom the other files leave out.

The helpers are called directly, not through the cache of `_student_t`, so that mutation testing
reaches them (see the module docstring of `tests/test_uncertainty_numerics.py`). Every tolerance
comes from the arithmetic and is derived in the test that uses it. Oracle: mpmath 1.4
(BSD-3-Clause) at 50 digits, a dev dependency only.
"""

import math
from decimal import Decimal, localcontext

import mpmath
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError
from tests.uncertainty_strategies import example_t0, example_t1

from spectrafit.project.uncertainty import (  # the underscored ones are the helpers under test
    CHI2_Z_LIMIT,
    ComponentDrop,
    CorrelatedNoiseDiagnostics,
    NoCovariance,
    NoCovarianceReason,
    OpenInterval,
    ParameterUncertainty,
    ProfileTrace,
    Sigma,
    T0Diagnostics,
    UncertaintyResult,
    UndefinedVertex,
    Verdict,
    _beta_fraction,
    _crossing,
    _log_gamma_ratio,
    _omega,
    _student_t_tail,
    as_interval_estimate,
    reason_message,
)

DIGITS = 50
"""Working precision of the mpmath references."""

ULP = 2.0**-53
"""Largest relative error of one correctly rounded double operation."""


def _decimal(value: object) -> Decimal:
    """Return an mpmath number as a `Decimal` of `DIGITS` significant digits.

    Args:
        value (object): An mpmath number (mpmath has no type stubs).

    Returns:
        Decimal: The same value to `DIGITS` digits.
    """
    return Decimal(mpmath.nstr(value, DIGITS, strip_zeros=False))


def _error(ours: float, reference: Decimal) -> float:
    """Return ``ours - reference``, the float taken exactly.

    Args:
        ours (float): The double under test.
        reference (Decimal): The high-precision value.

    Returns:
        float: The signed absolute error.
    """
    with localcontext() as context:
        context.prec = DIGITS + 10
        return float(Decimal(ours) - reference)


def _first_omitted(x: float) -> float:
    """Return the size of the fifth Stirling term, ``B_10 / (10 * 9 * x^9) = 1 / (1188 x^9)``.

    Args:
        x (float): Positive.

    Returns:
        float: The term.
    """
    return 1.0 / (1188.0 * x**9)


@given(x=st.floats(min_value=10.0, max_value=40.0))
def test_the_stirling_remainder_is_low_by_less_than_its_first_omitted_term(x: float) -> None:
    """For real ``x > 0`` the Stirling series envelops ``lgamma``: the error has a known sign.

    After four terms the exact remainder is above the sum, by less than the fifth term
    ``1 / (1188 x^9)``, which is 8.4e-13 at ``x = 10``, the smallest argument in use. The double
    evaluation adds at most 8 roundings of a value below ``1 / (12 x)``.
    """
    with mpmath.workdps(DIGITS):
        at = mpmath.mpf(x)
        exact = _decimal(
            mpmath.loggamma(at)
            - ((at - mpmath.mpf(1) / 2) * mpmath.log(at) - at + mpmath.log(2 * mpmath.pi) / 2)
        )
    rounding = 8.0 * ULP / (12.0 * x)
    assert -_first_omitted(x) - rounding <= _error(_omega(x), exact) <= rounding


@pytest.mark.parametrize(
    ("a", "truncation"),
    [
        pytest.param(math.nextafter(10.0, 0.0), 0.0, id="last on the lgamma side"),
        pytest.param(10.0, 1.0 / 1188e9, id="first on the Stirling side"),
        pytest.param(10.5, 1.0 / (1188.0 * 10.5**9), id="dof 21"),
        pytest.param(12.5, 1.0 / (1188.0 * 12.5**9), id="dof 25"),
    ],
)
def test_the_log_gamma_ratio_on_both_sides_of_its_switch(a: float, truncation: float) -> None:
    """``lgamma(a + 1/2) - lgamma(a)`` for the shapes of dof 20, 21 and 25 and just below them.

    The two truncation errors of the Stirling side have the same sign, so their difference is
    below the larger, ``1 / (1188 a^9)``. Rounding: every term is below ``lgamma(12.5) < 19`` and
    fewer than 8 roundings of that size enter, 1.7e-14.
    """
    with mpmath.workdps(DIGITS):
        at = mpmath.mpf(a)
        exact = _decimal(mpmath.loggamma(at + mpmath.mpf(1) / 2) - mpmath.loggamma(at))
    assert abs(_error(_log_gamma_ratio(a, 0.5), exact)) <= truncation + 8.0 * 19.0 * ULP


@given(a=st.floats(min_value=0.5, max_value=100.0), share=st.floats(min_value=0.01, max_value=0.99))
def test_the_fraction_with_b_one_is_the_reciprocal_of_one_minus_x(a: float, share: float) -> None:
    """``I_x(a, 1) = x^a`` and ``B(a, 1) = 1 / a`` leave ``1 / (1 - x)`` as the fraction.

    ``x`` is a share of the switch ``(a + 1) / (a + b + 2)``, below which the module uses the
    fraction. There it ends after one step, some 20 operations; ``1 - x`` is above
    ``2 / (a + 3) > 1 / 52``, so a rounding is amplified by less than 52: 20 * 52 roundings.
    """
    x = share * (a + 1.0) / (a + 3.0)
    with mpmath.workdps(DIGITS):
        exact = _decimal(1 / (1 - mpmath.mpf(x)))
    assert abs(_error(_beta_fraction(a, 1.0, x), exact)) <= 20.0 * 52.0 * ULP * float(exact)


@given(b=st.floats(min_value=0.5, max_value=50.0), share=st.floats(min_value=0.01, max_value=0.99))
def test_the_fraction_with_a_one_is_the_elementary_tail(b: float, share: float) -> None:
    """``I_x(1, b) = 1 - (1 - x)^b`` and ``B(1, b) = 1 / b`` give the fraction in closed form.

    It is ``(1 - (1 - x)^b) / (b x (1 - x)^b)``. Below the switch ``2 / (b + 3)`` the fraction is
    at most about ``e^2`` and converges in a few tens of steps of about ten operations each;
    1e-13 is 900 roundings.
    """
    x = share * 2.0 / (b + 3.0)
    with mpmath.workdps(DIGITS):
        at, shape = mpmath.mpf(x), mpmath.mpf(b)
        rest = (1 - at) ** shape
        exact = _decimal((1 - rest) / (shape * at * rest))
    assert abs(_error(_beta_fraction(1.0, b, x), exact)) <= 1e-13 * float(exact)


def _tail_by_the_finite_sum(t: float, dof: int) -> Decimal:
    """Return ``P(|T| > t)`` from Abramowitz and Stegun 26.7.3 (odd dof) and 26.7.4 (even dof).

    With ``theta = atan(t / sqrt(dof))`` the coverage is
    ``sin(theta) (1 + cos^2 / 2 + (1 * 3) / (2 * 4) cos^4 + ...)`` up to ``cos^(dof - 2)`` for an
    even dof, and ``(2 / pi) (theta + sin(theta) (cos + (2 / 3) cos^3 + ...))``, again up to
    ``cos^(dof - 2)``, for an odd one.

    Args:
        t (float): Not negative.
        dof (int): At least 1.

    Returns:
        Decimal: The two-sided tail at `DIGITS` digits.
    """
    with mpmath.workdps(DIGITS + 20):
        theta = mpmath.atan(mpmath.mpf(t) / mpmath.sqrt(dof))
        sine, cosine = mpmath.sin(theta), mpmath.cos(theta)
        odd = dof % 2
        term = cosine if odd else mpmath.mpf(1)
        total = mpmath.mpf(0)
        for power in range(odd, dof - 1, 2):
            total += term
            term *= cosine**2 * mpmath.mpf(power + 1) / (power + 2)
        coverage = 2 / mpmath.pi * (theta + sine * total) if odd else sine * total
        return _decimal(1 - coverage)


@given(dof=st.integers(min_value=1, max_value=60), t=st.floats(min_value=1e-3, max_value=50.0))
def test_the_student_t_tail_is_the_finite_trigonometric_sum(dof: int, t: float) -> None:
    """Every dof from 1 to 60 has an elementary tail, on both sides of both branches.

    Bound, relative: the exponent is below 130 in size (dof 60, t 50) and takes about 4 roundings,
    6e-14; ``a log x`` with ``a <= 30`` carries the rounding of ``x`` 30 times, 1e-14; the
    complement ``1 - front * fraction`` is taken only for ``t^2 < 3``, where the tail is above
    0.08, so its rounding grows at most 12 times. Together below 2e-13. From dof 20 on the
    Stirling truncation ``1 / (1188 a^9)`` is added; where the complement is taken it also grows
    at most 12 times.
    """
    exact = _tail_by_the_finite_sum(t, dof)
    truncation = 12.0 * _first_omitted(dof / 2.0) if dof >= 20 else 0.0
    assert abs(_error(_student_t_tail(t, dof), exact)) <= (2e-13 + truncation) * float(exact)


@pytest.mark.parametrize(
    ("dof", "at_10", "at_5", "at_1"),
    [
        (1, 6.314, 12.706, 63.657),
        (2, 2.920, 4.303, 9.925),
        (3, 2.353, 3.182, 5.841),
        (4, 2.132, 2.776, 4.604),
        (5, 2.015, 2.571, 4.032),
        (10, 1.812, 2.228, 3.169),
        (20, 1.725, 2.086, 2.845),
        (30, 1.697, 2.042, 2.750),
        (40, 1.684, 2.021, 2.704),
        (60, 1.671, 2.000, 2.660),
        (120, 1.658, 1.980, 2.617),
    ],
)
def test_the_tail_agrees_with_the_printed_table(
    dof: int, at_10: float, at_5: float, at_1: float
) -> None:
    """Abramowitz and Stegun, table 26.10: the ``t`` of a two-sided tail of 10, 5 and 1 percent.

    An entry is rounded to three decimals and the tail falls with ``t``, so half a unit below the
    entry the tail is at least the nominal one, and half a unit above it at most.
    """
    for printed, nominal in ((at_10, 0.10), (at_5, 0.05), (at_1, 0.01)):
        assert _student_t_tail(printed - 0.0005, dof) >= nominal
        assert _student_t_tail(printed + 0.0005, dof) <= nominal


def _t1_result(parameter: ParameterUncertainty, trace: ProfileTrace) -> UncertaintyResult:
    """Return a T1 result of one parameter, profiled to a chi-squared rise of 9.

    Args:
        parameter (ParameterUncertainty): The parameter.
        trace (ProfileTrace): Its profile.

    Returns:
        UncertaintyResult: Absolute scaling, normal quantile.
    """
    example = example_t1()
    return UncertaintyResult(
        method="t1_profile_likelihood",
        parameters=(parameter,),
        covariance=NoCovariance(reason="not_a_covariance_method"),
        diagnostics=example.diagnostics.model_copy(update={"traces": (trace,)}),
        verdict=Verdict.of(()),
    )


@given(
    estimate=st.floats(min_value=-100.0, max_value=100.0),
    lower_side=st.tuples(st.floats(min_value=0.1, max_value=10.0), st.integers(1, 8)),
    upper_side=st.tuples(st.floats(min_value=0.1, max_value=10.0), st.integers(1, 8)),
    level=st.floats(min_value=0.1, max_value=0.99),
)
def test_a_two_sided_quadratic_profile_gives_its_own_edges(
    estimate: float, lower_side: tuple[float, int], upper_side: tuple[float, int], level: float
) -> None:
    """Rise ``((v - c) / s)^2`` with another ``s`` on each side: the edges are ``c -+ z s``.

    ``z = sqrt(2) erfinv(level)`` comes from mpmath. The square root of the rise is linear on each
    side, so the interpolation is exact on any grid, here 1 to 8 steps out to 3 ``s``, and the
    minimum sits at any index. Absolute bound: a value is rounded at ``ULP * |v|``, and the
    fraction loses at most a factor 8 in ``far - near``; 200 roundings of ``|c| + 3 s``.
    """
    (below, steps_below), (above, steps_above) = lower_side, upper_side
    left = [(-3.0 * below * i / steps_below, 9.0 * (i / steps_below) ** 2) for i in range(1, 9)]
    right = [(3.0 * above * i / steps_above, 9.0 * (i / steps_above) ** 2) for i in range(1, 9)]
    points = [*reversed(left[:steps_below]), (0.0, 0.0), *right[:steps_above]]
    trace = ProfileTrace(
        name="p",
        values=tuple(estimate + offset for offset, _ in points),
        delta_chi2=tuple(rise for _, rise in points),
    )
    parameter = ParameterUncertainty(
        name="p", estimate=estimate, sigma=Sigma(value=below, method="profile_likelihood")
    )
    (row,) = as_interval_estimate(_t1_result(parameter, trace), level).parameters
    with mpmath.workdps(DIGITS):
        z = float(mpmath.sqrt(2) * mpmath.erfinv(mpmath.mpf(level)))
    bound = 200.0 * ULP * (abs(estimate) + 3.0 * max(below, above))
    assert row.lower == pytest.approx(estimate - z * below, abs=bound, rel=0)
    assert row.upper == pytest.approx(estimate + z * above, abs=bound, rel=0)


def test_a_crossing_is_interpolated_between_the_two_points_around_it() -> None:
    """A profile that is not quadratic, so the pair of points used matters; by hand.

    Upwards the rises 1 and 9 at 1 and 2 have the roots 1 and 3, and the root 2 of the threshold 4
    lies half way: 1.5. Interpolated from the minimum it would be 4/3. Downwards the roots 1 and 5
    at -1 and -3 put 2 at a quarter of the way: -1.5.
    """
    values, rises = (-3.0, -1.0, 0.0, 1.0, 2.0), (25.0, 1.0, 0.0, 1.0, 9.0)
    assert _crossing(values, rises, 2, 1, 4.0) == 1.5
    assert _crossing(values, rises, 2, -1, 4.0) == -1.5


def test_an_open_level_exactly_the_tolerance_away_stays_open() -> None:
    """The stored one-sided interval is found within 1e-12 of the level, the bound included.

    ``2e-12 - 1e-12 == 1e-12`` holds exactly in doubles. The trace would close at this level, so a
    missed open interval shows as two edges. Just outside the tolerance the trace is read.
    """
    assert 2e-12 - 1e-12 == 1e-12
    parameter = ParameterUncertainty(
        name="p",
        estimate=10.0,
        sigma=Sigma(value=0.5, method="profile_likelihood"),
        open_intervals=(OpenInterval(level=1e-12, upper=10.25),),
    )
    trace = ProfileTrace(name="p", values=(9.0, 10.0, 11.0), delta_chi2=(1.0, 0.0, 1.0))
    result = _t1_result(parameter, trace)
    (row,) = as_interval_estimate(result, 2e-12).parameters
    assert (row.sigma, row.lower, row.upper) == (0.5, None, None)
    (outside,) = as_interval_estimate(result, 2.1e-12).parameters
    assert outside.lower is not None


def _messages(result: UncertaintyResult) -> tuple[str, ...]:
    """Validate a result built without validation and return why it is refused.

    Args:
        result (UncertaintyResult): An instance from `model_copy`.

    Returns:
        tuple[str, ...]: One message per error; empty if the result is valid.
    """
    try:
        UncertaintyResult.model_validate(result)
    except ValidationError as error:
        return tuple(entry["msg"].removeprefix("Value error, ") for entry in error.errors())
    return ()


def _t0_diagnostics() -> T0Diagnostics:
    """Return the diagnostics of the T0 example.

    Returns:
        T0Diagnostics: Absolute scaling, ``chi2_z = 0.3``.
    """
    diagnostics = example_t0().diagnostics
    assert isinstance(diagnostics, T0Diagnostics)
    return diagnostics


@pytest.mark.parametrize(
    ("reason", "message"),
    [
        (
            "not_a_covariance_method",
            "a t0 result never has the covariance reason not_a_covariance_method",
        ),
        (
            "rank_deficient",
            "a t0 result without a covariance names no_covariance or rank_deficient in its verdict",
        ),
    ],
)
def test_a_correlated_noise_result_is_called_t0_in_its_covariance_messages(
    reason: NoCovarianceReason, message: str
) -> None:
    """``t0_correlated_noise`` has two underscores: the tier is what stands before the first."""
    result = UncertaintyResult.model_construct(
        method="t0_correlated_noise",
        parameters=(
            ParameterUncertainty(
                name="a",
                estimate=1.0,
                sigma=Sigma(value=0.1, method="correlated_noise_covariance"),
            ),
        ),
        covariance=NoCovariance(reason=reason),
        diagnostics=CorrelatedNoiseDiagnostics(
            scaling="absolute",
            quantile="normal",
            dof=40,
            estimator="kernel",
            autocorrelation=(0.5,),
        ),
        verdict=Verdict.of(()),
    )
    assert _messages(result) == (message,)


def _listing_the_amplitude(estimate: float, *, dof: int | None) -> UncertaintyResult:
    """Return a T0 result that lists its amplitude, sigma 1, as not significant.

    Args:
        estimate (float): The amplitude.
        dof (int | None): Degrees of freedom of a scaled result; None for absolute scaling.

    Returns:
        UncertaintyResult: Not validated.
    """
    example = example_t0()
    method = "t0_covariance_absolute" if dof is None else "t0_covariance_scaled"
    parameters = tuple(
        p.model_copy(update={"sigma": Sigma(value=1.0, method=method), "intervals": ()})
        for p in example.parameters
    )
    changes: dict[str, object] = {"not_significant": ("amplitude",)}
    if dof is not None:
        changes |= {"scaling": "scaled", "quantile": "student_t", "dof": dof, "chi2_z": None}
    amplitude = parameters[0].model_copy(update={"estimate": estimate})
    return example.model_copy(
        update={
            "parameters": (amplitude, *parameters[1:]),
            "diagnostics": _t0_diagnostics().model_copy(update=changes),
            "verdict": Verdict.of(
                ("component_not_significant",), example.verdict.passed if dof is None else ()
            ),
        }
    )


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_negative_amplitude_is_judged_by_its_size(sign: float) -> None:
    """The 95 % interval of ``-2`` with sigma 1 excludes 0 as that of ``2`` does; 1.9 does not.

    The two-sided quantile is 1.95996 (Abramowitz and Stegun, table 26.1).
    """
    assert _messages(_listing_the_amplitude(sign * 1.9, dof=None)) == ()
    assert _messages(_listing_the_amplitude(sign * 2.0, dof=None)) == (
        "'amplitude' is listed as not significant, but |estimate| = 2 is at least 1.95996 sigma",
    )


def test_one_degree_of_freedom_is_enough_to_list_an_amplitude() -> None:
    """With dof 1 the t quantile is ``tan(0.95 pi / 2) = 12.7062``: 12.7 is inside, 12.8 is not."""
    quantile = math.tan(0.95 * math.pi / 2.0)
    assert 12.7 < quantile < 12.8
    assert _messages(_listing_the_amplitude(12.7, dof=1)) == ()
    assert _messages(_listing_the_amplitude(12.8, dof=1)) == (
        (
            "'amplitude' is listed as not significant, but |estimate| = 12.8 is at least "
            f"{quantile:.6g} sigma"
        ),
    )


def test_a_chi_squared_too_small_for_the_sigma_is_inconsistent_too() -> None:
    """``|chi2_z|`` counts: a sigma that is too large gives a negative statistic.

    At exactly ``-CHI2_Z_LIMIT`` the example keeps its passed check; one step further out it must
    name the reason instead.
    """
    example = example_t0()

    def at(chi2_z: float, verdict: Verdict) -> tuple[str, ...]:
        diagnostics = _t0_diagnostics().model_copy(update={"chi2_z": chi2_z})
        return _messages(
            example.model_copy(update={"diagnostics": diagnostics, "verdict": verdict})
        )

    beyond = math.nextafter(-CHI2_Z_LIMIT, -math.inf)
    named = Verdict.of(("chi2_inconsistent_with_sigma",))
    assert at(-CHI2_Z_LIMIT, example.verdict) == ()
    assert at(beyond, named) == ()
    assert at(beyond, example.verdict) == (
        (
            "verdict passed checks ['chi2_consistent_with_sigma'] do not fit the diagnostics; "
            "expected []"
        ),
    )


def test_the_refusals_name_the_components_and_parameters_they_are_about() -> None:
    """Two listed components without the reason, and an open interval in a T0 result."""
    example = example_t0()
    drops = (ComponentDrop(component="b", dchi2=7.0), ComponentDrop(component="c", dchi2=8.0))
    diagnostics = _t0_diagnostics().model_copy(update={"not_required": drops})
    assert _messages(example.model_copy(update={"diagnostics": diagnostics})) == (
        (
            "component_not_required is named exactly when the T0 diagnostics list a component that "
            "is not required; listed ['b', 'c']"
        ),
    )
    center = example.parameters[1].model_copy(
        update={"open_intervals": (OpenInterval(level=0.5, upper=5.5),)}
    )
    parameters = (example.parameters[0], center, example.parameters[2])
    assert _messages(example.model_copy(update={"parameters": parameters})) == (
        "only a profile-likelihood result has open intervals, got ['center']",
    )


def test_a_reason_about_two_components_gives_each_its_rounded_numbers() -> None:
    """Dchi2 to two decimals, curvature and error to three digits, clauses joined by ``; ``."""
    drops = (ComponentDrop(component="b", dchi2=7.256), ComponentDrop(component="c", dchi2=-0.5))
    first, second = reason_message("component_not_required", drops).split("; ")
    assert first.startswith(
        "T0 verdict warning: removing component b and refitting worsens chi2 by only 7.26 ("
    )
    assert second.startswith("removing component c and refitting worsens chi2 by only -0.50 (")
    vertices = tuple(
        UndefinedVertex(component=name, curvature=1.23456e-5, sigma=8.76543e-5, limit=3.2905)
        for name in ("low", "high")
    )
    text = reason_message("vertex_undefined", vertices=vertices)
    clauses = [
        f"the quadratic background of component {name} has the curvature 1.23e-05 +- 8.77e-05: "
        for name in ("low", "high")
    ]
    assert text.startswith(f"T0 verdict warning: {clauses[0]}")
    assert f"; {clauses[1]}" in text
