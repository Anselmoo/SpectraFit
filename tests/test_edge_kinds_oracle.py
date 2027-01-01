"""The tanh, generalised logistic and Tauc edges of spectrafit-core, against open-source oracles.

The line shapes come from the literature; no v1 code or output is an oracle.
These are the oracle tests of ``lineshape-tanh-step``, ``lineshape-generalised-logistic`` and
``lineshape-tauc``. Every shape goes through the
SpectraFit 2 component and the core adapter (`CoreEngine.evaluate`), so the oracle checks the
mapping of names and parameters as well as core's kernel.

Oracles (dev group): ``scipy.stats.logistic`` (the tanh step is a logistic distribution
function of scale ``sigma / 2``), ``scipy.stats.genlogistic`` (the Richards curve with a positive
``shape`` is the type-I generalised logistic distribution function with ``c = 1 / shape``, location
``shift / rate`` and scale ``1 / rate``) and a NumPy closed form of the Tauc power law. The oracle
engine is held to core with an absolute floor of ``1e-14`` times the step height: the tanh step's
``1 + tanh(z)`` cancels in its lower tail in both implementations alike. Hypothesis checks the
invariants each shape has by its formula: the point symmetry of the tanh step, the cross-kind limit
(the Richards curve at ``shape`` 1 is the tanh step with ``center = shift / rate`` and ``sigma = 2 /
rate``), the half-height point of the Richards curve, and the zero below the gap and the power-law
scaling of the Tauc edge. A step has no finite area, so none is checked.
"""

import math

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats
from tests.oracle.engine_scipy import model_jacobian, model_values

from spectrafit.fitting import FitData
from spectrafit.fitting._core import CoreEngine
from spectrafit.model.components import (
    ComponentModel,
    FitModel,
    GeneralisedLogistic,
    ParameterSpec,
    TanhStep,
    TaucEdge,
    component_parameters,
    qualified,
)

type Vector = npt.NDArray[np.float64]

RTOL = 1e-12
X = np.linspace(-30.0, 30.0, 601)

amplitudes = st.floats(min_value=0.1, max_value=1e3)
centres = st.floats(min_value=-5.0, max_value=5.0)
widths = st.floats(min_value=0.2, max_value=5.0)
offsets = st.floats(min_value=0.0, max_value=20.0)
rates = st.floats(min_value=0.1, max_value=3.0)
shapes = st.floats(min_value=0.2, max_value=5.0)
exponents = st.floats(min_value=0.25, max_value=3.0)
excesses = st.floats(min_value=0.01, max_value=10.0)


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


def tanh_step(amplitude: float, center: float, sigma: float) -> TanhStep:
    """Build a tanh step.

    Args:
        amplitude (float): Height above the centre.
        center (float): Half-height point.
        sigma (float): Width.

    Returns:
        TanhStep: The component, id ``t``.
    """
    return TanhStep(id="t", amplitude=_spec(amplitude), center=_spec(center), sigma=_spec(sigma))


def logistic(amplitude: float, shift: float, rate: float, shape: float) -> GeneralisedLogistic:
    """Build a generalised logistic step.

    Args:
        amplitude (float): Upper plateau.
        shift (float): Offset of the exponent.
        rate (float): Rate of the exponent.
        shape (float): Richards exponent.

    Returns:
        GeneralisedLogistic: The component, id ``r``.
    """
    return GeneralisedLogistic(
        id="r", amplitude=_spec(amplitude), shift=_spec(shift), rate=_spec(rate), shape=_spec(shape)
    )


def tauc(amplitude: float, e_gap: float, exponent: float) -> TaucEdge:
    """Build a Tauc edge.

    Args:
        amplitude (float): Value one axis unit above the gap.
        e_gap (float): The gap.
        exponent (float): The Tauc power.

    Returns:
        TaucEdge: The component, id ``g``.
    """
    return TaucEdge(
        id="g", amplitude=_spec(amplitude), e_gap=_spec(e_gap), exponent=_spec(exponent)
    )


def oracle_tanh_step(x: Vector, amplitude: float, center: float, sigma: float) -> Vector:
    """Return ``amplitude`` times scipy's logistic distribution function of scale ``sigma / 2``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Height above the centre.
        center (float): Half-height point.
        sigma (float): Width.

    Returns:
        Vector: The oracle values.
    """
    return amplitude * stats.logistic.cdf(x, loc=center, scale=sigma / 2.0)


def oracle_logistic(x: Vector, amplitude: float, shift: float, rate: float, shape: float) -> Vector:
    """Return ``amplitude`` times scipy's type-I generalised logistic distribution function.

    ``genlogistic.cdf(t, c) = (1 + exp(-t))**(-c)``; with ``t = rate x - shift`` and ``c = 1 /
    shape`` it is the Richards curve for a positive ``rate`` and ``shape``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Upper plateau.
        shift (float): Offset of the exponent.
        rate (float): Rate of the exponent, positive.
        shape (float): Richards exponent, positive.

    Returns:
        Vector: The oracle values.
    """
    return amplitude * stats.genlogistic.cdf(x, 1.0 / shape, loc=shift / rate, scale=1.0 / rate)


def oracle_tauc(x: Vector, amplitude: float, e_gap: float, exponent: float) -> Vector:
    """Return the Tauc power law ``amplitude * (x - e_gap)**exponent`` above the gap, else 0.

    The power is taken as ``exp(exponent * log(excess))`` of the points above the gap only.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Value one axis unit above the gap.
        e_gap (float): The gap.
        exponent (float): The Tauc power.

    Returns:
        Vector: The oracle values.
    """
    out = np.zeros_like(x)
    above = x > e_gap
    out[above] = amplitude * np.exp(exponent * np.log(x[above] - e_gap))
    return out


@pytest.mark.parametrize(
    ("amplitude", "center", "sigma"), [(1.0, 0.0, 1.0), (100.0, 5.0, 0.3), (-20.0, -3.0, 4.0)]
)
def test_tanh_step_equals_the_scipy_logistic_distribution_function(
    amplitude: float, center: float, sigma: float
) -> None:
    got = evaluate(tanh_step(amplitude, center, sigma), X)
    want = oracle_tanh_step(X, amplitude, center, sigma)
    np.testing.assert_allclose(got, want, rtol=RTOL, atol=1e-14 * abs(amplitude))


@pytest.mark.parametrize(
    ("amplitude", "shift", "rate", "shape"),
    [(1.0, 0.0, 1.0, 1.0), (700.0, 5.28, 0.76, 1.28), (30.0, -2.0, 0.4, 0.5), (5.0, 1.0, 2.0, 3.0)],
)
def test_generalised_logistic_equals_the_scipy_generalised_logistic_distribution_function(
    amplitude: float, shift: float, rate: float, shape: float
) -> None:
    got = evaluate(logistic(amplitude, shift, rate, shape), X)
    want = oracle_logistic(X, amplitude, shift, rate, shape)
    np.testing.assert_allclose(got, want, rtol=RTOL, atol=1e-14 * amplitude)


@pytest.mark.parametrize(
    ("amplitude", "e_gap", "exponent"),
    [(1.0, 0.05, 2.0), (3.0, -4.3, 0.5), (0.2, 10.07, 1.5), (5.0, 0.0, 1.0)],
)
def test_tauc_equals_the_numpy_power_law_above_the_gap_and_zero_below(
    amplitude: float, e_gap: float, exponent: float
) -> None:
    got = evaluate(tauc(amplitude, e_gap, exponent), X)
    want = oracle_tauc(X, amplitude, e_gap, exponent)
    np.testing.assert_allclose(got, want, rtol=RTOL, atol=0.0)
    assert not np.any(got[np.less_equal(X, e_gap)])


@settings(max_examples=60, deadline=None)
@given(amplitudes, centres, widths, offsets)
def test_tanh_step_is_point_symmetric_about_its_half_height_and_rises(
    amplitude: float, center: float, sigma: float, offset: float
) -> None:
    x = np.array([center - offset, center, center + offset])
    left, middle, right = evaluate(tanh_step(amplitude, center, sigma), x)
    assert middle == pytest.approx(amplitude / 2.0, rel=1e-12)
    assert left + right == pytest.approx(amplitude, rel=1e-9)
    assert left <= middle <= right


@settings(max_examples=60, deadline=None)
@given(amplitudes, centres, widths)
def test_generalised_logistic_at_shape_one_is_the_tanh_step(
    amplitude: float, center: float, sigma: float
) -> None:
    x = np.linspace(center - 10.0 * sigma, center + 10.0 * sigma, 41)
    rate = 2.0 / sigma
    richards = evaluate(logistic(amplitude, center * rate, rate, 1.0), x)
    np.testing.assert_allclose(
        richards,
        evaluate(tanh_step(amplitude, center, sigma), x),
        rtol=1e-9,
        atol=1e-12 * amplitude,
    )


@settings(max_examples=60, deadline=None)
@given(amplitudes, centres, rates, shapes)
def test_generalised_logistic_has_half_its_plateau_where_the_closed_form_puts_it(
    amplitude: float, shift: float, rate: float, shape: float
) -> None:
    half = (shift - math.log(2.0**shape - 1.0)) / rate
    below, at, above = evaluate(
        logistic(amplitude, shift, rate, shape), np.array([half - 1.0, half, half + 1.0])
    )
    assert at == pytest.approx(amplitude / 2.0, rel=1e-9)
    assert 0.0 < below < at < above < amplitude


@settings(max_examples=60, deadline=None)
@given(amplitudes, centres, exponents, excesses)
def test_tauc_is_zero_up_to_the_gap_and_scales_as_its_power_above(
    amplitude: float, e_gap: float, exponent: float, excess: float
) -> None:
    x = np.array([e_gap - excess, e_gap, e_gap + excess, e_gap + 2.0 * excess])
    below, at, one, two = evaluate(tauc(amplitude, e_gap, exponent), x)
    assert below == 0.0
    assert at == 0.0
    assert one == pytest.approx(amplitude * (x[2] - e_gap) ** exponent, rel=1e-12)
    assert two / one == pytest.approx(((x[3] - e_gap) / (x[2] - e_gap)) ** exponent, rel=1e-9)


@pytest.mark.parametrize(
    "component",
    [tanh_step(-30.0, 1.0, 1.5), logistic(40.0, 1.5, 0.7, 1.8), tauc(2.0, 0.05, 2.0)],
    ids=["tanh_step", "generalised_logistic", "tauc"],
)
def test_the_scipy_oracle_engine_matches_core_on_the_edges_and_its_jacobian_matches_differences(
    component: ComponentModel,
) -> None:
    model = FitModel(components=(component,))
    values = {
        qualified(component, name): spec.value for name, spec in component_parameters(component)
    }
    height = abs(values[qualified(component, "amplitude")])
    np.testing.assert_allclose(
        model_values(model, X, values), evaluate(component, X), rtol=1e-10, atol=1e-14 * height
    )
    names = list(values)
    analytic = model_jacobian(model, X, values, names)
    for column, name in enumerate(names):
        h = 1e-6 * max(abs(values[name]), 1.0)
        up = model_values(model, X, {**values, name: values[name] + h})
        down = model_values(model, X, {**values, name: values[name] - h})
        np.testing.assert_allclose(
            analytic[:, column], (up - down) / (2.0 * h), rtol=1e-6, atol=1e-7, err_msg=name
        )
