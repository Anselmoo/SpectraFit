"""The special functions under the Student t quantile, against independent references.

`coverage_quantile` caches `_student_t` per ``(level, dof)``. Mutation testing forks each mutant
from a process that has already run the suite, so a test that reaches these helpers through the
cache never calls them. The tests here call each helper directly:

- `_omega` against the Stirling series built from the Bernoulli numbers, and against
  ``loggamma`` itself where the series is converged;
- `_log_gamma_ratio` against ``mpmath.loggamma`` at 40 digits, on both of its branches;
- `_cornish_fisher` against the published series (Abramowitz and Stegun 26.7.5) in exact
  rational arithmetic, and against ``scipy.stats.t.ppf``, from which it must converge at the
  fifth order in ``1 / dof``;
- `_beta_fraction` against the incomplete beta of mpmath, on inputs that hit a zero denominator
  of Lentz's method and on inputs that converge at the last step of its budget or one after;
- `_student_t_tail` against mpmath where its two branches and its two logarithm forms differ.

Oracles: mpmath 1.4 (BSD-3-Clause) and scipy 1.18 (BSD-3-Clause), both dev dependencies only.
"""

import itertools
import math
from decimal import Decimal, localcontext
from fractions import Fraction

import mpmath
import pytest
from scipy import stats

from spectrafit.project.uncertainty import (  # the helpers under test
    UncertaintyError,
    _beta_fraction,
    _cornish_fisher,
    _log_gamma_ratio,
    _omega,
    _student_t_tail,
)

DIGITS = 40
"""Working precision of the mpmath references, far beyond the double under test."""


def _decimal(value: object) -> Decimal:
    """Return an mpmath number as a `Decimal` of `DIGITS` significant digits.

    Args:
        value (object): An mpmath number (mpmath has no type stubs).

    Returns:
        Decimal: The same value to `DIGITS` digits.
    """
    return Decimal(mpmath.nstr(value, DIGITS, strip_zeros=False))


def _relative_error(ours: float, reference: Decimal) -> float:
    """Return ``|ours - reference| / |reference|``, the float taken exactly.

    Args:
        ours (float): The double under test.
        reference (Decimal): The high-precision value; not zero.

    Returns:
        float: The relative error.
    """
    with localcontext() as context:
        context.prec = DIGITS + 10
        return float(abs((Decimal(ours) - reference) / reference))


def _stirling_series(x: float) -> Decimal:
    """Return the first four terms of the Stirling series, from the Bernoulli numbers.

    The remainder ``lgamma(x) - ((x - 1/2) log x - x + log(2 pi) / 2)`` has the asymptotic series
    ``sum_k B_{2k} / (2k (2k - 1) x^(2k - 1))``; its first four coefficients are
    1/12, -1/360, 1/1260 and -1/1680.

    Args:
        x (float): The argument.

    Returns:
        Decimal: The four-term sum at `DIGITS` digits.
    """
    with mpmath.workdps(DIGITS):
        x_mp = mpmath.mpf(x)
        return _decimal(
            mpmath.fsum(
                mpmath.bernoulli(2 * k) / (2 * k * (2 * k - 1) * x_mp ** (2 * k - 1))
                for k in range(1, 5)
            )
        )


@pytest.mark.parametrize("x", [2.0, 3.5, 10.0, 47.25])
def test_omega_is_the_four_term_stirling_series_of_the_bernoulli_numbers(x: float) -> None:
    """``x = 1`` is left out: there ``/ x2`` and ``* x2`` agree and hide a swapped operator.

    Tolerance 1e-14: the double evaluation of the nested form rounds a handful of times (about
    1e-16 each); the smallest coefficient change, 1/1680 to 1/1681, moves ``_omega(2)`` by 7e-8.
    """
    assert _relative_error(_omega(x), _stirling_series(x)) <= 1e-14


@pytest.mark.parametrize("x", [50.0, 400.0])
def test_omega_is_the_stirling_remainder_of_loggamma(x: float) -> None:
    """At ``x >= 50`` the fifth term, ``B_10 / (90 x^9)``, is below 1e-18 of the remainder.

    Tolerance 1e-13: the reference is exact to 40 digits; the double series rounds at 1e-16.
    """
    with mpmath.workdps(DIGITS):
        x_mp = mpmath.mpf(x)
        reference = mpmath.loggamma(x_mp) - (
            (x_mp - mpmath.mpf(1) / 2) * mpmath.log(x_mp) - x_mp + mpmath.log(2 * mpmath.pi) / 2
        )
    assert _relative_error(_omega(x), _decimal(reference)) <= 1e-13


def _log_gamma_ratio_reference(a: float, b: float) -> Decimal:
    """Return ``loggamma(a + b) - loggamma(a)`` at `DIGITS` digits.

    Args:
        a (float): Positive.
        b (float): Positive.

    Returns:
        Decimal: The difference, without the cancellation of the double one.
    """
    with mpmath.workdps(DIGITS):
        return _decimal(
            mpmath.loggamma(mpmath.mpf(a) + mpmath.mpf(b)) - mpmath.loggamma(mpmath.mpf(a))
        )


@pytest.mark.parametrize(
    ("a", "b"), [(4.0, 0.5), (25.0, 0.5), (25.0, 3.0), (1000.0, 0.5), (1e6, 0.5)]
)
def test_the_log_gamma_ratio_matches_mpmath(a: float, b: float) -> None:
    """Both branches: ``a = 4`` takes ``lgamma``, the others the Stirling form.

    Tolerance 1e-14: the Stirling form is exact to rounding from ``a = 25`` on (its truncation
    there is below 1e-16); ``lgamma(4.5) - lgamma(4)`` loses no digit. At ``a = 1e6`` the plain
    ``lgamma`` difference would be off by 1e-10, so a branch swap is caught as well.
    """
    assert _relative_error(_log_gamma_ratio(a, b), _log_gamma_ratio_reference(a, b)) <= 1e-14


_AS_26_7_5: tuple[tuple[int, tuple[int, ...]], ...] = (
    (4, (1, 1)),
    (96, (5, 16, 3)),
    (384, (3, 19, 17, -15)),
    (92160, (79, 776, 1482, -1920, -945)),
)
"""The polynomials ``g_1 .. g_4`` of Abramowitz and Stegun 26.7.5, typed from the handbook.

Each entry is the denominator and the coefficients of ``z^(2n+1), z^(2n-1), ..., z``:
``g_1 = (z^3 + z) / 4`` through ``g_4 = (79 z^9 + 776 z^7 + 1482 z^5 - 1920 z^3 - 945 z) / 92160``.
"""


def _cornish_fisher_exact(z: float, dof: int) -> Fraction:
    """Return ``z + g_1 / dof + ... + g_4 / dof^4`` in exact rational arithmetic.

    Args:
        z (float): The normal quantile; taken exactly.
        dof (int): Degrees of freedom.

    Returns:
        Fraction: The four-term series.
    """
    z_exact = Fraction(z)
    total = z_exact
    for power, (denominator, coefficients) in enumerate(_AS_26_7_5, start=1):
        degree = 2 * len(coefficients) - 1
        g = sum((c * z_exact ** (degree - 2 * i) for i, c in enumerate(coefficients)), Fraction(0))
        total += g / denominator / Fraction(dof) ** power
    return total


@pytest.mark.parametrize(
    ("z", "dof"), [(2.0, 2), (2.0, 3), (-1.5, 2), (0.75, 7), (3.25, 5), (2.5758293035489, 4)]
)
def test_cornish_fisher_is_the_published_series(z: float, dof: int) -> None:
    """Small ``dof`` makes every term count; ``dof = 1`` and ``z = 1`` are left out.

    There ``/ dof`` equals ``* dof`` and ``z * z`` equals ``z / z``, which hides a swapped operator.

    Tolerance 1e-14 relative: the nested double form rounds about twenty times; the smallest
    coefficient change (945 to 946 in ``g_4``) moves the value at ``z = 2, dof = 2`` by 3e-7.
    """
    exact = _cornish_fisher_exact(z, dof)
    assert abs(Fraction(_cornish_fisher(z, dof)) - exact) <= abs(exact) * Fraction(1, 10**14)


@pytest.mark.parametrize("z", [1.5, 2.5])
def test_cornish_fisher_converges_to_the_t_quantile_at_the_fifth_order(z: float) -> None:
    """Each doubling of ``dof`` cuts the error against ``scipy.stats.t.ppf`` by about 2^5 = 32.

    With four correct terms the error is ``O(dof^-5)``; a wrong ``g_4`` would leave an
    ``O(dof^-4)`` error (ratio 16), a wrong ``g_3`` ``O(dof^-3)`` (ratio 8). The band [25, 40]
    allows for the next term; scipy is accurate to 1e-15, far below the 1e-12 compared here.
    """
    coverage = math.erf(z / math.sqrt(2.0))
    errors = [
        abs(_cornish_fisher(z, dof) - float(stats.t.ppf((1.0 + coverage) / 2.0, dof)))
        for dof in (20, 40, 80, 160)
    ]
    ratios = [coarse / fine for coarse, fine in itertools.pairwise(errors)]
    assert all(25.0 <= ratio <= 40.0 for ratio in ratios), ratios
    assert errors[-1] <= 1e-10


@pytest.mark.parametrize("dof", [100_000, 10**8])
def test_cornish_fisher_is_the_t_quantile_where_it_is_used(dof: int) -> None:
    """From ``dof = 1e5`` on the series replaces the incomplete beta; its truncation is below 1e-20.

    Tolerance 1e-14 relative against ``scipy.stats.t.ppf``.
    """
    for level in (0.5, 0.95, 0.9999):
        z = float(stats.norm.ppf((1.0 + level) / 2.0))
        reference = float(stats.t.ppf((1.0 + level) / 2.0, dof))
        assert _cornish_fisher(z, dof) == pytest.approx(reference, rel=1e-14, abs=0)


def _fraction_reference(a: float, b: float, x: float) -> Decimal:
    """Return the continued fraction from ``I_x(a, b) = x^a (1-x)^b / (a B(a, b)) * fraction``.

    Args:
        a (float): First shape.
        b (float): Second shape.
        x (float): In (0, 1).

    Returns:
        Decimal: The fraction at `DIGITS` digits, from mpmath's regularised incomplete beta.
    """
    with mpmath.workdps(DIGITS):
        a_mp, b_mp, x_mp = mpmath.mpf(a), mpmath.mpf(b), mpmath.mpf(x)
        regularised = mpmath.betainc(a_mp, b_mp, 0, x_mp, regularized=True)
        fraction = regularised * a_mp * mpmath.beta(a_mp, b_mp) / (x_mp**a_mp * (1 - x_mp) ** b_mp)
        return _decimal(fraction)


@pytest.mark.parametrize(
    ("a", "b", "x", "tolerance"),
    [
        pytest.param(2.0, 2.0, 0.75, 1e-13, id="first denominator 1 - (a + b) x / (a + 1) is 0"),
        pytest.param(1.0, 2.0, 0.75, 1e-13, id="d = 1 + numerator * d is 0 at step 1"),
        pytest.param(2.0, 8.0, 0.9375, 1e-9, id="c = 1 + numerator / c is 0 at step 1"),
    ],
)
def test_lentz_s_guard_carries_the_fraction_through_a_zero_denominator(
    a: float, b: float, x: float, tolerance: float
) -> None:
    """Lentz's method replaces an exact zero by 1e-300 and still converges to the fraction.

    The inputs are dyadic, so the zero is exact in double arithmetic; they lie above the switch
    ``(a + 1) / (a + b + 2)``, where the fraction still converges, only more slowly. Tolerances:
    1e-13 where the zero is in ``d`` (observed 2e-16); 1e-9 where it is in ``c``, whose
    substitute 1e-300 is then divided by and the fraction (1.4e8) keeps only ten digits
    (observed 2.3e-10). Without the guard each case divides by zero.
    """
    assert _relative_error(_beta_fraction(a, b, x), _fraction_reference(a, b, x)) <= tolerance


@pytest.mark.parametrize(
    ("a", "b", "x"), [(0.5, 1.5, 0.063051), (0.5, 5.0, 0.148842), (8.5, 0.5, 0.126825)]
)
def test_the_fraction_stops_at_the_first_step_within_one_rounding(
    a: float, b: float, x: float
) -> None:
    """The stopping rule is ``|d c - 1| <= 2^-53``: a step that changes it by one rounding ends it.

    The shapes are those of a Student t tail (one of them 1/2). At these inputs the fraction is
    correct to 2e-18 (found in a scan of 20,000 such inputs); one step more, as a strict ``<``
    would take where ``|d c - 1|`` equals ``2^-53``, adds 2 to 4 roundings (4e-16 to 8e-16).
    Tolerance 2.5e-16: about one unit in the last place. Only ``+ - * /`` and ``sqrt`` are used,
    which IEEE 754 rounds correctly on every platform.
    """
    assert _relative_error(_beta_fraction(a, b, x), _fraction_reference(a, b, x)) <= 2.5e-16


def test_the_fraction_converges_on_the_last_step_of_its_budget() -> None:
    """``a = b = 1/2`` gives a budget of ``200 + int(20 sqrt(1/2)) = 214`` steps.

    At ``x = 0.998013`` the fraction meets its stopping rule at step 214 exactly (found by
    counting the steps of the documented recurrence); it is returned, accurate to 1e-12 (it
    converges slowly so far above the switch, and stops within one rounding of a step).
    """
    ours = _beta_fraction(0.5, 0.5, 0.998013)
    assert _relative_error(ours, _fraction_reference(0.5, 0.5, 0.998013)) <= 1e-12


@pytest.mark.parametrize(
    ("a", "x", "shapes"),
    [(0.5, 0.998049, "0.5, 0.5"), (50.0, 0.9993935, "50, 0.5"), (50.0, 0.9994655, "50, 0.5")],
)
def test_the_fraction_gives_up_one_step_after_its_budget(a: float, x: float, shapes: str) -> None:
    """The budget is ``200 + int(20 sqrt(max(a, b)))`` steps, and not one more.

    With ``b = 1/2``: at ``a = 1/2, x = 0.998049`` the rule is met at step 215 (budget 214); at
    ``a = 50`` (budget 341) it is met at steps 342 and 343. The step counts were found by counting
    the steps of the documented recurrence.
    """
    with pytest.raises(UncertaintyError) as caught:
        _beta_fraction(a, 0.5, x)
    assert caught.value.problem == f"the incomplete beta with shapes {shapes} did not converge"
    assert caught.value.next_step == "report the degrees of freedom of this fit"


def _tail_reference(t: float, dof: int) -> Decimal:
    """Return ``P(|T| > t)`` as ``I_x(dof/2, 1/2)`` with ``x = dof / (dof + t^2)``, at 40 digits.

    Args:
        t (float): Not negative.
        dof (int): At least 1.

    Returns:
        Decimal: The two-sided tail.
    """
    with mpmath.workdps(DIGITS):
        t_mp, n = mpmath.mpf(t), mpmath.mpf(dof)
        x = n / (n + t_mp * t_mp)
        return _decimal(mpmath.betainc(n / 2, mpmath.mpf(1) / 2, 0, x, regularized=True))


@pytest.mark.parametrize(("t", "dof"), [(0.9, 99_999), (1.0, 99_999), (1.0, 30_000)])
def test_a_small_t_at_a_large_dof_keeps_its_digits(t: float, dof: int) -> None:
    """There ``x = dof / (dof + t^2)`` is within 1e-5 of 1 and ``a = dof / 2`` is large.

    ``a log x`` must come from ``log1p(-y)``: ``log x`` of a rounded ``x`` near 1 is off by up to
    1e-16 absolute, which ``a = 5e4`` turns into a 5e-12 error. The tail is ``1 - front * fraction``
    on the ``(1/2, a)`` side, as ``x`` is above ``(a + 1) / (a + b + 2)``. Tolerance 1e-13: the
    tail is good to 3e-15 here; reading it on the other side or from ``log x`` costs 1e-12.
    """
    assert _relative_error(_student_t_tail(t, dof), _tail_reference(t, dof)) <= 1e-13


@pytest.mark.parametrize(("t", "dof"), [(1.7320291565278252, 79_997), (1.7320322822678489, 93_495)])
def test_a_tail_exactly_at_the_switch_is_read_on_the_complement_side(t: float, dof: int) -> None:
    """At ``x == (a + 1) / (a + b + 2)`` exactly the tail is ``1 - front * fraction``.

    The two ``t`` were found by scanning ``t`` near ``sqrt(3 dof / (dof + 2))`` for exact equality.
    At such a large ``a`` the direct fraction needs many steps there and keeps only about four
    fewer digits: against mpmath the complement is good to 8e-16, the direct side to 6e-12 to 8e-12.
    Tolerance 1e-13.
    """
    a = dof / 2.0
    assert dof / (dof + t * t) == (a + 1.0) / (a + 2.5)
    assert _relative_error(_student_t_tail(t, dof), _tail_reference(t, dof)) <= 1e-13


def test_a_tail_just_below_the_switch_is_read_on_the_direct_side() -> None:
    """``x`` below the switch ``(a + 1) / (a + b + 2)`` at ``dof = 30`` (``a = 15``).

    ``x`` is halfway between the switch and ``(a + 1) / (a + b + 3)``. The direct fraction gives the
    tail to 1.7e-15 there; the complement ``1 - front * fraction`` on the other side gives it to
    8.3e-14 only. Tolerance 1e-14 separates the two by a factor of six or more on each side.
    """
    dof = 30
    a = dof / 2.0
    switch, lower = (a + 1.0) / (a + 2.5), (a + 1.0) / (a + 3.5)
    x = lower + 0.5 * (switch - lower)
    t = math.sqrt(dof * (1.0 - x) / x)
    assert _relative_error(_student_t_tail(t, dof), _tail_reference(t, dof)) <= 1e-14
