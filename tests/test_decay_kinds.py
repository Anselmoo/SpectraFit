"""The decay and power-law kinds SpectraFit 2 exposes from spectrafit-core, against oracles.

Every kind uses a kernel that the pinned core already ships. Kinds:
``double_exponential`` (`DoubleExponentialDecay`), ``kww`` (`KwwDecay`), ``exp_over_linear``
(`ExpOverLinear`) and ``power_law_offset`` (`PowerLawBackground`); these are the oracle tests of
these kinds. Every value goes through the SpectraFit 2 component and the core adapter
(`CoreEngine.evaluate`), so the oracle checks the mapping of names and parameters as well as
core's kernel.

Oracles (dev group), never core and never v1: ``scipy.stats.expon`` (exponential
survival function), ``scipy.stats.weibull_min`` (the KWW function is the Weibull survival
function), ``scipy.stats.lomax`` (the power law with an offset is a scaled Lomax survival
function), ``scipy.special.gamma`` and ``scipy.integrate.quad`` for areas, and the NumPy
closed form for the exponential over a line. Hypothesis properties check the invariants each
kind has by its formula: the exchange of the two terms, the value at the origin, the limits
that reduce a kind to an existing one, and the closed-form areas.
"""

import math
from collections.abc import Mapping

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import integrate, special, stats
from tests.oracle.engine_scipy import model_jacobian, model_values

from spectrafit.fitting import FitData
from spectrafit.fitting._core import _MODEL_TYPES, CoreEngine
from spectrafit.model.catalogue import kernel_catalogue
from spectrafit.model.components import (
    ComponentModel,
    Dimension,
    DoubleExponentialDecay,
    ExpOverLinear,
    FitModel,
    FittedParameter,
    KwwDecay,
    LinearBackground,
    ParameterSpec,
    ParamRef,
    PowerLawBackground,
    UnknownParameterError,
    component_parameters,
    qualified,
)
from spectrafit.prep.units import parameter_units, unit_of

type Vector = npt.NDArray[np.float64]

RTOL = 1e-12
DECAY_X = np.linspace(0.0, 60.0, 601)
"""A decay axis: the time origin at 0, out to many lifetimes."""

amplitudes = st.floats(min_value=0.1, max_value=1e3)
rates = st.floats(min_value=0.01, max_value=2.0)
taus = st.floats(min_value=0.2, max_value=20.0)
betas = st.floats(min_value=0.2, max_value=1.0)
points = st.floats(min_value=0.0, max_value=50.0)


def _spec(value: float) -> ParameterSpec:
    return ParameterSpec(value=value)


def evaluate(component: ComponentModel, x: Vector) -> Vector:
    """Evaluate one component through the core adapter at its start values.

    Args:
        component (ComponentModel): The component.
        x (Vector): Abscissa.

    Returns:
        Vector: The component at x.
    """
    model = FitModel(components=(component,))
    values = {
        qualified(component, name): spec.value for name, spec in component_parameters(component)
    }
    data = FitData(x=tuple(x.tolist()), y=(0.0,) * x.size, axis_unit="1", value_unit="1")
    return CoreEngine().evaluate(model, data, values)


def double_exponential(a1: float, lam1: float, a2: float, lam2: float) -> DoubleExponentialDecay:
    """Build a double-exponential decay.

    Args:
        a1 (float): First amplitude.
        lam1 (float): First rate.
        a2 (float): Second amplitude.
        lam2 (float): Second rate.

    Returns:
        DoubleExponentialDecay: The component, id ``d``.
    """
    return DoubleExponentialDecay(
        id="d", A1=_spec(a1), lam1=_spec(lam1), A2=_spec(a2), lam2=_spec(lam2)
    )


def kww(amplitude: float, tau: float, beta: float) -> KwwDecay:
    """Build a KWW decay.

    Args:
        amplitude (float): Value at 0.
        tau (float): Relaxation time.
        beta (float): Stretching exponent.

    Returns:
        KwwDecay: The component, id ``k``.
    """
    return KwwDecay(id="k", amplitude=_spec(amplitude), tau=_spec(tau), beta=_spec(beta))


def exp_over_linear(rate: float, lin_const: float, lin_slope: float) -> ExpOverLinear:
    """Build an exponential over a line.

    Args:
        rate (float): Rate of the exponential.
        lin_const (float): Constant term of the denominator.
        lin_slope (float): Slope of the denominator.

    Returns:
        ExpOverLinear: The component, id ``e``.
    """
    return ExpOverLinear(
        id="e", rate=_spec(rate), lin_const=_spec(lin_const), lin_slope=_spec(lin_slope)
    )


def power_law(amplitude: float, offset: float, shape: float) -> PowerLawBackground:
    """Build a power-law background.

    Args:
        amplitude (float): Scale.
        offset (float): Shift of the origin.
        shape (float): Inverse of the negated exponent.

    Returns:
        PowerLawBackground: The component, id ``p``.
    """
    return PowerLawBackground(
        id="p", amplitude=_spec(amplitude), offset=_spec(offset), shape=_spec(shape)
    )


def area_from_zero(component: ComponentModel) -> float:
    """Integrate a decay over ``[0, inf)`` with scipy's adaptive quadrature.

    Args:
        component (ComponentModel): The decay.

    Returns:
        float: Its area.
    """

    def value(t: float) -> float:
        return float(evaluate(component, np.array([t, t + 1.0]))[0])

    area, _ = integrate.quad(value, 0.0, np.inf, limit=400, epsabs=0.0, epsrel=1e-10)
    return float(area)


@pytest.mark.parametrize(
    ("a1", "lam1", "a2", "lam2"),
    [(1.0, 1.0, 0.0, 1.0), (100.0, 0.15, 40.0, 0.03), (-5.0, 0.5, 20.0, 2.0)],
)
def test_double_exponential_equals_the_sum_of_two_scipy_exponential_survival_functions(
    a1: float, lam1: float, a2: float, lam2: float
) -> None:
    got = evaluate(double_exponential(a1, lam1, a2, lam2), DECAY_X)
    want = a1 * stats.expon.sf(DECAY_X, scale=1.0 / lam1) + a2 * stats.expon.sf(
        DECAY_X, scale=1.0 / lam2
    )
    np.testing.assert_allclose(got, want, rtol=RTOL, atol=1e-15 * (abs(a1) + abs(a2)))


def test_double_exponential_grows_before_the_time_origin() -> None:
    x = np.array([-2.0, -0.5])
    got = evaluate(double_exponential(3.0, 0.4, 1.0, 1.5), x)
    np.testing.assert_allclose(got, 3.0 * np.exp(-0.4 * x) + np.exp(-1.5 * x), rtol=RTOL)


@pytest.mark.parametrize(
    ("amplitude", "tau", "beta"), [(1.0, 1.0, 1.0), (100.0, 20.0, 0.6), (7.0, 3.0, 0.3)]
)
def test_kww_equals_the_scipy_weibull_survival_function(
    amplitude: float, tau: float, beta: float
) -> None:
    got = evaluate(kww(amplitude, tau, beta), DECAY_X)
    want = amplitude * stats.weibull_min.sf(DECAY_X, beta, scale=tau)
    np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-15 * amplitude)


def test_kww_is_zero_before_the_time_origin() -> None:
    got = evaluate(kww(5.0, 2.0, 0.5), np.array([-3.0, -1e-9]))
    np.testing.assert_array_equal(got, np.zeros(2))


@pytest.mark.parametrize(
    ("rate", "lin_const", "lin_slope"),
    [(0.19, 0.0061, 0.0105), (0.1666, 0.0052, 0.0122), (1.0, 1.0, 0.0), (0.0, 2.0, -0.01)],
)
def test_exp_over_linear_equals_the_numpy_closed_form(
    rate: float, lin_const: float, lin_slope: float
) -> None:
    x = np.linspace(0.5, 6.0, 111)
    got = evaluate(exp_over_linear(rate, lin_const, lin_slope), x)
    np.testing.assert_allclose(got, np.exp(-rate * x) / (lin_const + lin_slope * x), rtol=RTOL)


def test_exp_over_linear_is_not_a_number_at_the_root_of_its_denominator() -> None:
    got = evaluate(exp_over_linear(0.5, 2.0, -1.0), np.array([1.0, 2.0, 3.0]))
    assert math.isnan(got[1])
    np.testing.assert_allclose(got[[0, 2]], [math.exp(-0.5), -math.exp(-1.5)], rtol=RTOL)


@pytest.mark.parametrize(
    ("amplitude", "offset", "shape"),
    [(-2523.5, 46.737, 0.932), (2000.0, 10.0, 1.0), (3.0, 0.5, 0.25)],
)
def test_power_law_equals_a_scaled_scipy_lomax_survival_function(
    amplitude: float, offset: float, shape: float
) -> None:
    got = evaluate(power_law(amplitude, offset, shape), DECAY_X)
    want = amplitude * offset ** (-1.0 / shape) * stats.lomax.sf(DECAY_X, 1.0 / shape, scale=offset)
    np.testing.assert_allclose(got, want, rtol=1e-11)


def test_power_law_is_not_a_number_where_offset_plus_x_is_not_positive() -> None:
    got = evaluate(power_law(1.0, 2.0, 1.0), np.array([-3.0, -2.0, 0.0]))
    assert math.isnan(got[0])
    assert math.isnan(got[1])
    assert got[2] == pytest.approx(0.5, rel=RTOL)


@settings(max_examples=60, deadline=None)
@given(amplitudes, rates, amplitudes, rates, points)
def test_double_exponential_terms_exchange_and_sum_to_the_amplitudes_at_zero(
    a1: float, lam1: float, a2: float, lam2: float, t: float
) -> None:
    x = np.array([0.0, t])
    forward = evaluate(double_exponential(a1, lam1, a2, lam2), x)
    swapped = evaluate(double_exponential(a2, lam2, a1, lam1), x)
    assert forward[0] == pytest.approx(a1 + a2, rel=1e-14)
    np.testing.assert_allclose(forward, swapped, rtol=1e-14)


@settings(max_examples=30, deadline=None)
@given(amplitudes, rates, amplitudes, rates)
def test_double_exponential_area_is_the_sum_of_amplitude_over_rate(
    a1: float, lam1: float, a2: float, lam2: float
) -> None:
    area = area_from_zero(double_exponential(a1, lam1, a2, lam2))
    assert area == pytest.approx(a1 / lam1 + a2 / lam2, rel=1e-8)


@settings(max_examples=60, deadline=None)
@given(amplitudes, taus, betas)
def test_kww_has_its_amplitude_at_zero_and_amplitude_over_e_at_tau(
    amplitude: float, tau: float, beta: float
) -> None:
    start, at_tau = evaluate(kww(amplitude, tau, beta), np.array([0.0, tau]))
    assert start == pytest.approx(amplitude, rel=1e-14)
    assert at_tau == pytest.approx(amplitude / math.e, rel=1e-12)


@settings(max_examples=40, deadline=None)
@given(amplitudes, taus)
def test_kww_at_beta_one_is_a_double_exponential_with_one_term(
    amplitude: float, tau: float
) -> None:
    stretched = evaluate(kww(amplitude, tau, 1.0), DECAY_X)
    single = evaluate(double_exponential(amplitude, 1.0 / tau, 0.0, 1.0), DECAY_X)
    np.testing.assert_allclose(stretched, single, rtol=1e-12, atol=1e-300)


@settings(max_examples=30, deadline=None)
@given(amplitudes, taus, betas.filter(lambda b: b >= 0.3))
def test_kww_area_is_amplitude_tau_gamma(amplitude: float, tau: float, beta: float) -> None:
    area = area_from_zero(kww(amplitude, tau, beta))
    assert area == pytest.approx(amplitude * tau * special.gamma(1.0 + 1.0 / beta), rel=1e-7)


@settings(max_examples=40, deadline=None)
@given(rates, st.floats(min_value=0.01, max_value=10.0))
def test_exp_over_linear_with_a_flat_line_is_a_single_exponential(
    rate: float, lin_const: float
) -> None:
    flat = evaluate(exp_over_linear(rate, lin_const, 0.0), DECAY_X)
    single = evaluate(double_exponential(1.0 / lin_const, rate, 0.0, 1.0), DECAY_X)
    np.testing.assert_allclose(flat, single, rtol=1e-13, atol=1e-300)


@settings(max_examples=40, deadline=None)
@given(
    st.floats(min_value=-1e3, max_value=1e3).filter(lambda a: abs(a) > 1e-3),
    st.floats(min_value=0.1, max_value=50.0),
)
def test_power_law_at_shape_minus_one_is_a_line(amplitude: float, offset: float) -> None:
    powered = evaluate(power_law(amplitude, offset, -1.0), DECAY_X)
    line = evaluate(
        LinearBackground(id="b", slope=_spec(amplitude), intercept=_spec(amplitude * offset)),
        DECAY_X,
    )
    np.testing.assert_allclose(powered, line, rtol=1e-12, atol=1e-12 * abs(amplitude) * offset)


@settings(max_examples=60, deadline=None)
@given(
    amplitudes, st.floats(min_value=0.1, max_value=50.0), st.floats(min_value=0.1, max_value=5.0)
)
def test_power_law_is_its_amplitude_where_offset_plus_x_is_one(
    amplitude: float, offset: float, shape: float
) -> None:
    value, beyond = evaluate(power_law(amplitude, offset, shape), np.array([1.0, 2.0]) - offset)
    assert value == pytest.approx(amplitude, rel=1e-13)
    assert beyond == pytest.approx(amplitude * 2.0 ** (-1.0 / shape), rel=1e-12)


@pytest.mark.parametrize(
    "component",
    [
        double_exponential(100.0, 0.15, 40.0, 0.03),
        kww(100.0, 20.0, 0.6),
        exp_over_linear(0.19, 0.0061, 0.0105),
        power_law(2000.0, 10.0, 1.0),
    ],
    ids=["double_exponential", "kww", "exp_over_linear", "power_law_offset"],
)
def test_the_scipy_oracle_engine_matches_core_and_its_jacobian_matches_differences(
    component: ComponentModel,
) -> None:
    model = FitModel(components=(component,))
    values = {
        qualified(component, name): spec.value for name, spec in component_parameters(component)
    }
    np.testing.assert_allclose(
        model_values(model, DECAY_X, values), evaluate(component, DECAY_X), rtol=1e-10, atol=0.0
    )
    names = list(values)
    analytic = model_jacobian(model, DECAY_X, values, names)
    for column, name in enumerate(names):
        h = 1e-6 * max(abs(values[name]), 1e-3)
        up = model_values(model, DECAY_X, {**values, name: values[name] + h})
        down = model_values(model, DECAY_X, {**values, name: values[name] - h})
        scale = float(np.max(np.abs(analytic[:, column])))
        np.testing.assert_allclose(
            analytic[:, column], (up - down) / (2.0 * h), rtol=1e-6, atol=1e-8 * scale, err_msg=name
        )


def test_the_four_kinds_map_to_their_core_model_types_and_catalogue_entries() -> None:
    kinds = ("double_exponential", "kww", "exp_over_linear", "power_law_offset")
    assert all(_MODEL_TYPES[kind].value == kind for kind in kinds)
    entries = {entry.kind: entry for entry in kernel_catalogue()}
    assert [entries[kind].role for kind in kinds] == ["peak", "peak", "peak", "background"]
    assert [entries[kind].amplitude for kind in kinds] == [None, "amplitude", None, None]
    assert entries["double_exponential"].parameters == ("A1", "lam1", "A2", "lam2")
    assert entries["kww"].parameters == ("amplitude", "tau", "beta")
    assert entries["exp_over_linear"].parameters == ("rate", "lin_const", "lin_slope")
    assert entries["power_law_offset"].parameters == ("amplitude", "offset", "shape")
    assert entries["kww"].method_id == "lineshape-kww"
    assert KwwDecay.SHAPE == ("tau", "beta")
    assert DoubleExponentialDecay.SHAPE == ExpOverLinear.SHAPE == PowerLawBackground.SHAPE == ()


def test_each_parameter_of_the_four_kinds_has_the_unit_its_formula_gives() -> None:
    components = (
        double_exponential(1.0, 1.0, 1.0, 2.0),
        kww(1.0, 1.0, 0.5),
        exp_over_linear(1.0, 1.0, 1.0),
        power_law(1.0, 1.0, 1.0),
    )
    for component in components:
        assert [name for name, _ in component.DIMENSIONS] == [
            name for name, _ in component_parameters(component)
        ]
    units = parameter_units(FitModel(components=components), axis_unit="ps", value_unit="counts")
    expected = (
        ("counts", "1/ps", "counts", "1/ps"),
        ("counts", "ps", "1"),
        ("1/ps", "1/counts", "1/(counts*ps)"),
        ("counts*ps^(1/shape)", "ps", "1"),
    )
    for component, spelled in zip(components, expected, strict=True):
        names = [name for name, _ in component_parameters(component)]
        got = tuple(units[qualified(component, name)] for name in names)
        assert got == spelled, component.kind


@pytest.mark.parametrize(
    ("dimension", "axis_unit", "value_unit", "unit"),
    [
        ("inverse_axis", "1", "counts", "1"),
        ("inverse_axis", "cm^-1", "counts", "1/(cm^-1)"),
        ("inverse_value", "eV", "1", "1"),
        ("inverse_value", "eV", "counts/s", "1/(counts/s)"),
        ("inverse_value_axis", "1", "1", "1"),
        ("inverse_value_axis", "eV", "1", "1/eV"),
        ("inverse_value_axis", "1", "counts", "1/counts"),
        ("inverse_value_axis", "cm^-1", "a.u.", "1/(a.u.*(cm^-1))"),
        ("value_axis_to_inverse_shape", "1", "counts", "counts"),
        ("value_axis_to_inverse_shape", "eV", "1", "eV^(1/shape)"),
        ("value_axis_to_inverse_shape", "cm^-1", "counts/s", "(counts/s)*(cm^-1)^(1/shape)"),
    ],
)
def test_an_inverse_or_shape_dependent_dimension_spells_its_unit(
    dimension: Dimension, axis_unit: str, value_unit: str, unit: str
) -> None:
    assert unit_of(dimension, axis_unit=axis_unit, value_unit=value_unit) == unit


def _cells(names: tuple[str, ...]) -> Mapping[str, FittedParameter]:
    return {name: FittedParameter(name=f"c.{name}", value=float(i)) for i, name in enumerate(names)}


@pytest.mark.parametrize(
    "component",
    [
        double_exponential(1.0, 1.0, 1.0, 2.0),
        kww(1.0, 1.0, 0.5),
        exp_over_linear(1.0, 1.0, 1.0),
        power_law(1.0, 1.0, 1.0),
    ],
    ids=["double_exponential", "kww", "exp_over_linear", "power_law_offset"],
)
def test_the_typed_views_name_every_parameter_and_refuse_a_missing_cell(
    component: DoubleExponentialDecay | KwwDecay | ExpOverLinear | PowerLawBackground,
) -> None:
    names = tuple(name for name, _ in component_parameters(component))
    refs = component.ref.model_dump()
    assert tuple(refs) == names
    assert all(
        ParamRef.model_validate(ref) == ParamRef(kind=component.kind, id=component.id, param=name)
        for name, ref in refs.items()
    )
    cells = _cells(names)
    view = component.values(cells)
    assert tuple(getattr(view, name).value for name in names) == tuple(
        float(i) for i in range(len(names))
    )
    with pytest.raises(UnknownParameterError, match=names[-1]):
        component.values({name: cells[name] for name in names[:-1]})
