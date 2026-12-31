"""The function references of the kernels SpectraFit does not expose.

Each set of `CASES` is compared with the installed core under one bound,
|reference - core| <= REFERENCE_ATOL_SCALE * height + REFERENCE_RTOL * |core|, on its grid and next
to every sign change. The references are also compared with something that is neither core nor
themselves: their formulas at 50 digits with mpmath, SciPy's spline and monotone cubic, and closed
solutions of rate equations.

`kinetic_ode` is compared with closed solutions only: no wheel of core holds the solver, which a
test here states, so that a wheel that has it fails here and gets its comparison. `kinetic_species`
in core loses digits where two rates of a chain meet; a test measures how many.
"""

import logging
import math
from collections.abc import Callable

import mpmath
import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from mpmath.ctx_mp_python import _mpf
from pydantic import ValidationError
from scipy.interpolate import BSpline, PchipInterpolator
from spectrafit_core import SpecError
from tests.numpy_reference_cases import (
    CASES,
    SPLINES,
    TABLES,
    Case,
    core_curve,
    core_kernel,
    species_values,
    step_of,
)

from spectrafit.report.longhand.kinetic_references import (
    SOURCE_START,
    KineticScheme,
    Reaction,
    kinetic_ode_reference,
    kinetic_species_reference,
)
from spectrafit.report.longhand.references import (
    FADDEEVA_NODES,
    GRID_POINTS,
    REFERENCE_ATOL_SCALE,
    REFERENCE_RTOL,
    gaussian2d_reference,
)
from spectrafit.report.longhand.unexposed_references import (
    bspline_reference,
    exp_conv_exp_reference,
    gaussian2d_corr_reference,
    gaussian_decay,
    poly2d_reference,
    reference_reference,
    scaled_erfc,
)

type Vector = npt.NDArray[np.float64]
type MpReal = _mpf
"""An mpmath real; its class `mpmath.mpf` is built at runtime, so the base class types it."""
type Exact = Callable[[MpReal, dict[str, MpReal]], float]

LOGGER = logging.getLogger(__name__)
DIGITS = 50


def _name(case: Case) -> str:
    return f"{case.kind}-{'-'.join(f'{v:g}' for v in list(case.values.values())[:4])}"


def _bound(core: Vector, height: float) -> Vector:
    return REFERENCE_ATOL_SCALE * height + REFERENCE_RTOL * np.abs(core)


@pytest.mark.parametrize("case", CASES, ids=_name)
def test_each_function_reference_agrees_with_the_core_kernel(case: Case) -> None:
    core = core_curve(case)
    reference = case.reference(case.x)
    assert core.shape == reference.shape
    assert core.size >= GRID_POINTS
    height = float(np.max(np.abs(core)))
    assert height > 0.0
    deviation = np.abs(reference - core)
    counts = np.abs(core) > REFERENCE_ATOL_SCALE * height
    LOGGER.info(
        "measured %s: max relative deviation %r above 1e-15 of the height, max absolute per height "
        "%r, share of the bound %r",
        _name(case),
        float(np.max(deviation[counts] / np.abs(core[counts]))),
        float(np.max(deviation)) / height,
        float(np.max(deviation / _bound(core, height))),
    )
    assert np.all(deviation <= _bound(core, height))


def _crossings(case: Case) -> list[tuple[float, float]]:
    """Bisect every sign change of a core curve on the grid to two neighbouring doubles.

    Args:
        case (Case): A case on one axis.

    Returns:
        list[tuple[float, float]]: The last double before and the first after each change.
    """
    signs = np.sign(core_curve(case))
    found: list[tuple[float, float]] = []
    for index in np.flatnonzero(signs[:-1] * signs[1:] < 0.0).tolist():
        low, high = float(case.x[index]), float(case.x[index + 1])
        while low < (middle := low + (high - low) / 2.0) < high:
            at = core_kernel(case.kind, case.values, np.asarray([middle]), case.table)
            low, high = (middle, high) if np.sign(at[0]) == signs[index] else (low, middle)
        found.append((low, high))
    return found


CROSSING_CASES = tuple(
    case
    for case in CASES
    if case.kind in {"sinusoid", "chebyshev", "bspline", "reference", "kinetic_species"}
)


@pytest.mark.parametrize("case", CROSSING_CASES, ids=_name)
def test_each_function_reference_holds_the_bound_next_to_every_sign_change(case: Case) -> None:
    height = float(np.max(np.abs(core_curve(case))))
    spacing = float(case.x[1] - case.x[0])
    away = spacing * np.geomspace(1e-17, 1.0, 100)
    for low, high in _crossings(case):
        x = np.unique(np.concatenate([low - away, [low, high], high + away]))
        core = core_kernel(case.kind, case.values, x, case.table)
        assert core.min() < 0.0 < core.max()
        assert np.all(np.abs(case.reference(x) - core) <= _bound(core, height)), low


def test_the_crossing_cases_hold_sign_changes() -> None:
    changing = {case.kind for case in CROSSING_CASES if np.ptp(np.sign(core_curve(case))) > 1.0}
    assert changing == {case.kind for case in CROSSING_CASES}


def _exact_tail(u: MpReal, sigma: MpReal, rate: MpReal) -> MpReal:
    scaled = (rate * sigma - u / sigma) / mpmath.sqrt(2)
    value = mpmath.exp(rate**2 * sigma**2 / 2 - rate * u) * mpmath.erfc(scaled) / 2
    assert isinstance(value, _mpf)
    return value


def _exact_left(x: MpReal, p: dict[str, MpReal]) -> float:
    return float(p["amplitude"] * p["gamma"] * _exact_tail(p["center"] - x, p["sigma"], p["gamma"]))


def _exact_step(x: MpReal, p: dict[str, MpReal]) -> float:
    u = x - p["center"]
    normal = mpmath.erfc(-u / (p["sigma"] * mpmath.sqrt(2))) / 2
    return float(p["amplitude"] * (normal - _exact_tail(u, p["sigma"], p["gamma"])))


def _exact_response(x: MpReal, p: dict[str, MpReal]) -> float:
    u = x - p["center"]
    if p["sigma"] == 0:
        return float(p["amplitude"] * mpmath.exp(-u / p["tau"])) if u >= 0 else 0.0
    return float(p["amplitude"] * _exact_tail(u, p["sigma"], 1 / p["tau"]))


def _exact_two_decays(x: MpReal, p: dict[str, MpReal]) -> float:
    u, one, two = x - p["center"], p["lam1"], p["lam2"]
    if u < 0:
        return 0.0
    if one == two:
        return float(p["amplitude"] * one**2 * u * mpmath.exp(-one * u))
    difference = mpmath.exp(-one * u) - mpmath.exp(-two * u)
    return float(p["amplitude"] * one * two / (two - one) * difference)


def _exact_two_decays_step(x: MpReal, p: dict[str, MpReal]) -> float:
    u, one, two = x - p["center"], p["lam1"], p["lam2"]
    if u < 0:
        return 0.0
    if one == two:
        return float(p["amplitude"] * (1 - (1 + one * u) * mpmath.exp(-one * u)))
    both = two * mpmath.exp(-one * u) - one * mpmath.exp(-two * u)
    return float(p["amplitude"] * (1 - both / (two - one)))


def _exact_pci(x: MpReal, p: dict[str, MpReal]) -> float:
    u, s = (x - p["center"]) / p["sigma"], p["asymmetry"]
    factor = 1 / mpmath.pi if s == 0 else s / mpmath.sinh(mpmath.pi * s)
    turned = mpmath.exp(2 * s * mpmath.atan(u)) / (1 + u**2)
    return float(p["amplitude"] / p["sigma"] * factor * turned)


EXACT: dict[str, Exact] = {
    "exp_gaussian_left": _exact_left,
    "exp_gaussian_step": _exact_step,
    "irf_exp": _exact_response,
    "exp_conv_exp": _exact_two_decays,
    "exp_conv_exp_step": _exact_two_decays_step,
    "pci_approx": _exact_pci,
}
"""The textbook formulas, which 50 digits carry through every cancellation of the cases."""


@pytest.mark.parametrize("case", [c for c in CASES if c.kind in EXACT], ids=_name)
def test_a_closed_form_reference_agrees_with_mpmath(case: Case) -> None:
    x = case.x[::9]
    with mpmath.workdps(DIGITS):
        values: dict[str, MpReal] = {name: mpmath.mpf(value) for name, value in case.values.items()}
        exact = np.asarray([EXACT[case.kind](mpmath.mpf(t), values) for t in x.tolist()])
    height = float(np.max(np.abs(exact)))
    assert height > 0.0
    assert np.all(np.abs(case.reference(x) - exact) <= _bound(exact, height))


POLE_LIMIT = math.pi / math.sqrt(math.pi / FADDEEVA_NODES)


@given(z=st.floats(min_value=0.0, max_value=1e3))
@example(z=0.0)
@example(z=math.nextafter(POLE_LIMIT, 0.0))
@example(z=POLE_LIMIT)
@example(z=math.nextafter(POLE_LIMIT, 10.0))
@example(z=1e100)
def test_the_scaled_erfc_agrees_with_mpmath(z: float) -> None:
    with mpmath.workdps(DIGITS):
        t = mpmath.mpf(z)
        large = 1 / (t * mpmath.sqrt(mpmath.pi)) if t > 1e50 else mpmath.exp(t**2) * mpmath.erfc(t)
        exact = float(large)
    assert float(scaled_erfc(np.asarray([z]))[0]) == pytest.approx(exact, rel=1e-14, abs=0.0)


def test_the_decay_without_a_width_starts_at_zero_with_its_full_height() -> None:
    before = math.nextafter(0.0, -1.0)
    u = np.asarray([-1.0, before, 0.0, -0.0, 2.0])
    expected = [0.0, 0.0, 1.0, 1.0, math.exp(-1.0)]
    np.testing.assert_array_equal(gaussian_decay(u, sigma=0.0, rate=0.5), expected)


def test_the_decay_is_continuous_where_its_form_changes() -> None:
    """At ``u = rate * sigma**2`` the scaled argument is 0 and the value ``exp(-a^2/2) / 2``."""
    u = np.asarray([math.nextafter(1.5, 0.0), 1.5, math.nextafter(1.5, 2.0)])
    expected = 0.5 * math.exp(-1.125)
    np.testing.assert_allclose(gaussian_decay(u, sigma=1.0, rate=1.5), expected, rtol=1e-15)
    np.testing.assert_array_equal(
        gaussian_decay(u, sigma=-1.0, rate=1.5), gaussian_decay(u, sigma=1.0, rate=1.5)
    )


@pytest.mark.parametrize("rho", [-1.0, 1.0, 1.5, math.nan])
def test_a_correlation_outside_its_domain_is_nan_as_in_core(rho: float) -> None:
    points = np.zeros((3, 2))
    value = gaussian2d_corr_reference(
        points, amplitude=1.0, centers=(0.0, 0.0), sigmas=(1.0, 1.0), rho=rho
    )
    assert np.all(np.isnan(value))
    assert value.shape == (3,)


@pytest.mark.parametrize(
    "rho", [math.nextafter(-1.0, 0.0), math.nextafter(1.0, 0.0)], ids=["negative", "positive"]
)
def test_the_last_correlation_inside_the_domain_has_its_height(rho: float) -> None:
    value = gaussian2d_corr_reference(
        np.zeros((1, 2)), amplitude=2.5, centers=(0.0, 0.0), sigmas=(1.0, 1.0), rho=rho
    )
    assert value.tolist() == [2.5]


_COORDINATE = st.floats(min_value=-5.0, max_value=5.0)


@given(a=_COORDINATE, b=_COORDINATE)
def test_a_peak_without_correlation_is_the_plain_gaussian(a: float, b: float) -> None:
    points = np.asarray([[a, b]])
    tilted = gaussian2d_corr_reference(
        points, amplitude=2.0, centers=(0.5, -0.5), sigmas=(1.0, 2.0), rho=0.0
    )
    plain = gaussian2d_reference(points, amplitude=2.0, centers=(0.5, -0.5), sigmas=(1.0, 2.0))
    np.testing.assert_allclose(tilted, plain, rtol=1e-13)


@pytest.mark.parametrize(("coefficients", "knots"), SPLINES)
def test_the_spline_reference_agrees_with_scipy(
    coefficients: tuple[float, ...], knots: tuple[float, ...]
) -> None:
    full = np.concatenate([[knots[0]] * 3, knots, [knots[-1]] * 3])
    x = np.concatenate([knots, np.linspace(knots[0] - 0.1, knots[-1] + 0.1, 200)])
    expected = BSpline(full, np.asarray(coefficients), 3)(x)
    height = float(np.max(np.abs(expected)))
    value = bspline_reference(x, coefficients=coefficients, knots=knots)
    np.testing.assert_allclose(value, expected, rtol=1e-12, atol=1e-14 * height)
    assert value[0] == coefficients[0]
    assert value[len(knots) - 1] == coefficients[-1]


@given(x=st.floats(min_value=-2.0, max_value=5.0))
def test_the_splines_add_up_to_one(x: float) -> None:
    knots = SPLINES[1][1]
    value = bspline_reference(np.asarray([x]), coefficients=(1.0,) * 8, knots=knots)
    assert value[0] == pytest.approx(1.0, abs=1e-15)


@pytest.mark.parametrize("count", [3, 5])
def test_a_spline_with_another_number_of_coefficients_is_refused(count: int) -> None:
    with pytest.raises(ValueError, match="two coefficients more than knots"):
        bspline_reference(np.zeros(1), coefficients=(1.0,) * count, knots=(0.0, 1.0))


def test_a_surface_needs_its_ten_coefficients() -> None:
    with pytest.raises(ValueError, match="zip"):
        poly2d_reference(
            np.zeros((1, 2)), coefficients=(1.0,) * 9, domain_x=(0.0, 1.0), domain_y=(0.0, 1.0)
        )


@pytest.mark.parametrize("table", [table for _, _, table in TABLES], ids=["41", "7", "2", "5"])
def test_the_table_reference_goes_through_its_points_as_scipy_does(
    table: tuple[tuple[float, float], ...],
) -> None:
    positions, heights = np.asarray(table).T
    curve = reference_reference(positions, amplitude=1.0, shift=0.0, table=table)
    np.testing.assert_array_equal(curve, heights)
    x = np.linspace(positions[0] - 0.1, positions[-1] + 0.1, 300)
    expected = PchipInterpolator(positions, heights)(x)
    value = reference_reference(x, amplitude=1.0, shift=0.0, table=table)
    np.testing.assert_allclose(value, expected, rtol=1e-12, atol=1e-14 * np.max(np.abs(heights)))


@pytest.mark.parametrize(
    ("heights", "slope"),
    [((0.0, 1.0, -9.0), 3.0), ((0.0, 1.0, 9.0), 0.0), ((0.0, 1.0, 2.0), 1.0)],
)
def test_the_slope_at_the_end_of_a_table_is_cut_as_scipy_cuts_it(
    heights: tuple[float, float, float], slope: float
) -> None:
    r"""The parabola through the first three points has the slope $(3 s_0 - s_1) / 2$ at the first.

    | $s_0$ | $s_1$ | parabola | effect |
    |---|---|---|---|
    | 1 | -10 | 6.5 | the second interval turns: cut to $3 s_0$ |
    | 1 | 8 | -2.5 | turns against the first interval: 0 |
    | 1 | 1 | 1 | kept |
    """
    table = tuple(zip((0.0, 1.0, 2.0), heights, strict=True))
    x = np.linspace(0.0, 2.0, 21)
    expected = PchipInterpolator([0.0, 1.0, 2.0], heights)(x)
    value = reference_reference(x, amplitude=1.0, shift=0.0, table=table)
    np.testing.assert_allclose(value, expected, rtol=1e-13, atol=1e-14)
    step = 1e-7
    near = reference_reference(np.asarray([step]), amplitude=1.0, shift=0.0, table=table)
    assert near[0] / step == pytest.approx(slope, abs=1e-5)


def _exact_scheme(x: Vector, scheme: KineticScheme, center: float, sigma: float) -> Vector:
    """Evaluate a first-order scheme from the eigenvalues of its matrix at 50 digits.

    Args:
        x (Vector): The axis.
        scheme (KineticScheme): The scheme.
        center (float): Time zero.
        sigma (float): The width of the response.

    Returns:
        Vector: The signal.
    """
    count = len(scheme.amplitudes)
    with mpmath.workdps(DIGITS):
        matrix = mpmath.zeros(count)
        for reaction in scheme.reactions:
            source = reaction.reactants[0]
            matrix[source, source] -= mpmath.mpf(reaction.rate)
            for target in reaction.products:
                matrix[target, source] += mpmath.mpf(reaction.rate)
        roots, vectors = mpmath.eig(matrix)
        weights = mpmath.lu_solve(vectors, mpmath.matrix(scheme.populations))
        signal = mpmath.matrix([scheme.amplitudes]) * vectors
        result: list[float] = []
        for t in x.tolist():
            u, total = mpmath.mpf(t) - mpmath.mpf(center), mpmath.mpf(0)
            for j, root in enumerate(roots):
                if sigma > 0.0:
                    decay = _exact_tail(u, mpmath.mpf(sigma), -mpmath.re(root))
                else:
                    decay = mpmath.exp(mpmath.re(root) * u) if u >= 0 else mpmath.mpf(0)
                total += signal[j] * weights[j] * decay
            result.append(float(mpmath.re(total)))
    return np.asarray(result)


def _pair(gap: float) -> KineticScheme:
    return KineticScheme(
        amplitudes=(1.0, 0.4),
        populations=(1.0, 0.0),
        reactions=(step_of(0, 1, 0.8), step_of(1, None, 0.8 * (1.0 + gap))),
    )


@pytest.mark.parametrize("gap", [0.5, 1e-2, 1e-3, 1e-4, 3e-6])
def test_the_scheme_reference_keeps_its_digits_where_two_rates_meet(gap: float) -> None:
    """The reference holds the bound against 50 digits for any two rates; core promises nine digits.

    Core sums decays whose weights grow as ``1 / gap`` and cancel, and it refuses a scheme that
    would keep fewer than nine digits. Its deviation is logged as a share of the bound.
    """
    scheme = _pair(gap)
    x = np.linspace(-1.0, 15.0, 120)
    exact = _exact_scheme(x, scheme, 0.5, 0.3)
    height = float(np.max(np.abs(exact)))
    reference = kinetic_species_reference(x, scheme, center=0.5, sigma=0.3)
    assert np.all(np.abs(reference - exact) <= _bound(exact, height))
    core = core_kernel("kinetic_species", species_values(scheme, center=0.5, sigma=0.3), x)
    share = float(np.max(np.abs(core - exact) / _bound(exact, height)))
    LOGGER.info(
        "measured kinetic_species at a relative gap %r: core at %r of the bound", gap, share
    )
    np.testing.assert_allclose(core, exact, rtol=1e-9, atol=1e-9 * height)


def test_the_scheme_reference_holds_equal_rates_that_core_refuses() -> None:
    """Two equal rates are `exp_conv_exp`: its peak is ``k`` times the second population."""
    scheme = _pair(0.0).model_copy(update={"amplitudes": (0.0, 1.0)})
    x = np.linspace(-1.0, 15.0, 200)
    values = species_values(scheme, center=0.5, sigma=0.0)
    with pytest.raises(SpecError) as refused:
        core_kernel("kinetic_species", values, x)
    assert refused.value.kind == "kinetic_not_diagonalisable"
    peak = exp_conv_exp_reference(x, amplitude=1.0 / 0.8, center=0.5, lam1=0.8, lam2=0.8)
    reference = kinetic_species_reference(x, scheme, center=0.5, sigma=0.0)
    np.testing.assert_allclose(reference, peak, rtol=1e-12, atol=1e-15)


@settings(max_examples=25, deadline=None)
@given(
    rates=st.tuples(*(st.floats(min_value=0.0, max_value=5.0),) * 3),
    sigma=st.floats(min_value=0.05, max_value=2.0),
)
def test_a_closed_circle_keeps_its_population(
    rates: tuple[float, float, float], sigma: float
) -> None:
    """Three species in a circle, which oscillate: behind a response they add up to its integral."""
    steps = tuple(step_of(i, (i + 1) % 3, rate) for i, rate in enumerate(rates))
    scheme = KineticScheme(amplitudes=(1.0,) * 3, populations=(0.5, 0.3, 0.2), reactions=steps)
    x = np.linspace(-3.0, 6.0, 40)
    total = kinetic_species_reference(x, scheme, center=0.0, sigma=sigma)
    normal = gaussian_decay(x, sigma=sigma, rate=0.0)
    np.testing.assert_allclose(total, normal, rtol=1e-12, atol=1e-15)


def test_the_populations_far_before_a_response_are_zero() -> None:
    scheme = _pair(0.5)
    x = np.asarray([2.0 * SOURCE_START, math.nextafter(SOURCE_START, -100.0), -8.0, 1.0])
    value = kinetic_species_reference(x, scheme, center=0.0, sigma=1.0)
    assert value[:2].tolist() == [0.0, 0.0]
    assert 0.0 < value[2] < 1e-14
    assert value[3] > 0.1


def test_a_step_of_two_species_is_no_first_order_scheme() -> None:
    pair = Reaction(reactants=(0, 0), products=(), rate=1.0)
    split = Reaction(reactants=(0,), products=(0, 0), rate=1.0)
    for reaction in (pair, split):
        scheme = KineticScheme(amplitudes=(1.0,), populations=(1.0,), reactions=(reaction,))
        with pytest.raises(ValueError, match="step of one species"):
            kinetic_species_reference(np.zeros(1), scheme, center=0.0, sigma=0.0)


@pytest.mark.parametrize(
    ("populations", "species"), [((1.0,), 0), ((1.0, 0.0, 0.0), 0), ((1.0, 0.0), 2)]
)
def test_a_scheme_whose_parts_disagree_is_refused(
    populations: tuple[float, ...], species: int
) -> None:
    with pytest.raises(ValidationError, match="do not name the same species"):
        KineticScheme(
            amplitudes=(1.0, 1.0),
            populations=populations,
            reactions=(step_of(species, None, 1.0),),
        )


def _dimerisation(t: Vector) -> Vector:
    left = 1.6 / (1.0 + 2.0 * 0.7 * 1.6 * t)
    return 2.0 * left - 0.5 * (1.6 - left) / 2.0


def _autocatalysis(t: Vector) -> Vector:
    grown = 1.001 / (1.0 + 1000.0 * np.exp(-2.0 * 1.001 * t))
    return (1.001 - grown) + 0.4 * grown


def _third_order(t: Vector) -> Vector:
    left = 1.0 / np.sqrt(1.0 + 18.0 * t)
    return -3.0 * left + (1.0 - left) / 3.0


CLOSED_NETWORKS = (
    (
        KineticScheme(
            amplitudes=(2.0, -0.5),
            populations=(1.6, 0.0),
            reactions=(Reaction(reactants=(0, 0), products=(1,), rate=0.7),),
        ),
        _dimerisation,
    ),
    (
        KineticScheme(
            amplitudes=(1.0, 0.4),
            populations=(1.0, 1e-3),
            reactions=(Reaction(reactants=(0, 1), products=(1, 1), rate=2.0),),
        ),
        _autocatalysis,
    ),
    (
        KineticScheme(
            amplitudes=(-3.0, 1.0),
            populations=(1.0, 0.0),
            reactions=(Reaction(reactants=(0, 0, 0), products=(1,), rate=3.0),),
        ),
        _third_order,
    ),
)
"""Networks of the second and third order with a closed solution: two of one species that give
another, a species that makes more of itself, and three that give one."""


@pytest.mark.parametrize(
    ("scheme", "closed"), CLOSED_NETWORKS, ids=["dimer", "autocatalysis", "third-order"]
)
def test_the_network_reference_agrees_with_the_closed_solution(
    scheme: KineticScheme, closed: Callable[[Vector], Vector]
) -> None:
    center = 0.4
    x = np.linspace(center - 10.0, center + 10.0, GRID_POINTS)
    exact = np.where(x < center, 0.0, closed(np.maximum(x - center, 0.0)))
    height = float(np.max(np.abs(exact)))
    deviation = np.abs(kinetic_ode_reference(x, scheme, center=center) - exact)
    LOGGER.info("measured kinetic_ode: share %r", float(np.max(deviation / _bound(exact, height))))
    assert np.all(deviation <= _bound(exact, height))


def test_the_installed_core_has_no_solver_for_the_network_kernel() -> None:
    """Skipped, so that the run shows that `kinetic_ode` was not compared with core.

    The day the refusal is gone, `kinetic_ode` can be compared with core and joins `CASES`.
    """
    values = {"amplitude_0": 1.0, "k_0_0_to": 0.7, "population_0": 1.6, "center": 0.0}
    values |= {"rtol": 1e-10, "atol": 1e-13}
    with pytest.raises(SpecError) as refused:
        core_kernel("kinetic_ode", values, np.zeros(1))
    assert refused.value.kind == "feature_not_built"
    pytest.skip("kinetic_ode is not compared: the installed core holds no solver for it")


def test_a_population_that_grows_to_infinity_is_refused() -> None:
    """``dn/dt = n**2`` from 1 is ``1 / (1 - t)``."""
    growth = Reaction(reactants=(0, 0), products=(0, 0, 0), rate=1.0)
    scheme = KineticScheme(amplitudes=(1.0,), populations=(1.0,), reactions=(growth,))
    before = kinetic_ode_reference(np.asarray([0.5, 0.999]), scheme, center=0.0)
    np.testing.assert_allclose(before, [2.0, 1000.0], rtol=1e-12)
    with pytest.raises(ValueError, match="no finite values"):
        kinetic_ode_reference(np.asarray([0.5, 2.0]), scheme, center=0.0)


def test_the_points_of_a_network_may_come_in_any_order() -> None:
    scheme = CLOSED_NETWORKS[0][0]
    x = np.asarray([3.0, -1.0, 0.4, 0.9, 0.4, 7.0])
    order = np.argsort(x)
    mixed = kinetic_ode_reference(x, scheme, center=0.4)
    np.testing.assert_array_equal(mixed[order], kinetic_ode_reference(x[order], scheme, center=0.4))
    assert mixed[1] == 0.0
    assert mixed[2] == 3.2


EMPTY_REFERENCES: dict[str, Callable[[Vector], Vector]] = {
    case.kind: case.reference for case in CASES if case.x.ndim == 1
}


@pytest.mark.parametrize("kind", sorted(EMPTY_REFERENCES))
def test_a_reference_of_no_point_is_empty(kind: str) -> None:
    assert EMPTY_REFERENCES[kind](np.zeros(0)).shape == (0,)
