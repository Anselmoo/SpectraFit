"""The NIST StRD test functions of spectrafit-core, against open-source oracles.

Every component kind is a shipped core kernel. Every function goes through its SpectraFit 2
component and the core adapter (`CoreEngine.evaluate`), so the oracle checks the mapping of names
and parameters as well as core's kernel; the certified-value checks of the NIST sets that these
kinds unlock are in `tests/test_nist_strd.py`.

Oracles (dev group), none of them spectrafit-core or v1 SpectraFit:

- `SaturatingExponential`: ``scipy.stats.expon`` with scale ``1 / rate``; its distribution
  function is ``1 - exp(-rate x)`` for ``x >= 0``.
- `PowerSaturation`: ``scipy.stats.lomax`` (Pareto II) with shape 2 and scale ``2 / rate``; its
  distribution function is ``1 - (1 + rate x / 2)**-2`` for ``x >= 0``.
- `Mgh09Rational` and `RationalCubic`: the quotient of two ``numpy.polynomial.Polynomial``.

Hypothesis properties check what each function has by its formula: zero at ``x = 0``, the
initial slope ``amplitude * rate``, the plateau for large ``x``, the zeros of the MGH09
numerator, and that a rational cubic whose numerator is a multiple of its denominator is that
constant. Parameter domains keep every pole off the grid. The scipy oracle engine
(`tests/oracle/engine_scipy.py`) learns the four kinds; its analytic Jacobian is checked against
central differences.
"""

import math
from typing import Final

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.polynomial import Polynomial
from scipy import stats
from tests.oracle.engine_scipy import model_jacobian, model_values

from spectrafit.fitting import FitData, FitRequest, fit_spectrum
from spectrafit.fitting._core import CoreEngine
from spectrafit.model.components import (
    ComponentModel,
    FitModel,
    LinearBackground,
    Mgh09Rational,
    ParameterSpec,
    PowerSaturation,
    RationalCubic,
    SaturatingExponential,
    component_parameters,
    qualified,
)

type Vector = npt.NDArray[np.float64]

RTOL: Final = 1e-12
X_POSITIVE: Final = np.linspace(0.0, 40.0, 401)
X_SYMMETRIC: Final = np.linspace(-10.0, 10.0, 401)

amplitudes = st.floats(min_value=0.1, max_value=1e3)
rates = st.floats(min_value=1e-3, max_value=5.0)
coefficients = st.floats(min_value=-2.0, max_value=2.0)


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


def saturating_exponential(amplitude: float, rate: float) -> SaturatingExponential:
    """Build a saturating exponential.

    Args:
        amplitude (float): Plateau.
        rate (float): Rate.

    Returns:
        SaturatingExponential: The component, id ``se``.
    """
    return SaturatingExponential(id="se", amplitude=_spec(amplitude), rate=_spec(rate))


def power_saturation(amplitude: float, rate: float) -> PowerSaturation:
    """Build a power saturation.

    Args:
        amplitude (float): Plateau.
        rate (float): Rate.

    Returns:
        PowerSaturation: The component, id ``ps``.
    """
    return PowerSaturation(id="ps", amplitude=_spec(amplitude), rate=_spec(rate))


def mgh09(amplitude: float, num_lin: float, den_lin: float, den_const: float) -> Mgh09Rational:
    """Build an MGH09 rational.

    Args:
        amplitude (float): Scale.
        num_lin (float): Coefficient of x in the numerator.
        den_lin (float): Coefficient of x in the denominator.
        den_const (float): Constant of the denominator.

    Returns:
        Mgh09Rational: The component, id ``mgh``.
    """
    return Mgh09Rational(
        id="mgh",
        amplitude=_spec(amplitude),
        num_lin=_spec(num_lin),
        den_lin=_spec(den_lin),
        den_const=_spec(den_const),
    )


def rational_cubic(
    numerator: tuple[float, float, float, float], denominator: tuple[float, float, float]
) -> RationalCubic:
    """Build a rational cubic.

    Args:
        numerator (tuple[float, float, float, float]): a0 to a3.
        denominator (tuple[float, float, float]): b1 to b3.

    Returns:
        RationalCubic: The component, id ``rc``.
    """
    a0, a1, a2, a3 = (_spec(v) for v in numerator)
    b1, b2, b3 = (_spec(v) for v in denominator)
    return RationalCubic(id="rc", a0=a0, a1=a1, a2=a2, a3=a3, b1=b1, b2=b2, b3=b3)


@pytest.mark.parametrize(
    ("amplitude", "rate"), [(1.0, 0.5), (213.80940889, 0.54723748542), (-30.0, 0.02)]
)
def test_saturating_exponential_equals_the_scipy_exponential_distribution_function(
    amplitude: float, rate: float
) -> None:
    got = evaluate(saturating_exponential(amplitude, rate), X_POSITIVE)
    want = amplitude * stats.expon.cdf(X_POSITIVE, scale=1.0 / rate)
    np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-15 * abs(amplitude))


@pytest.mark.parametrize(
    ("amplitude", "rate"), [(1.0, 0.5), (337.99746163, 3.9039091287e-4), (-30.0, 2.0)]
)
def test_power_saturation_equals_the_scipy_lomax_distribution_function(
    amplitude: float, rate: float
) -> None:
    got = evaluate(power_saturation(amplitude, rate), X_POSITIVE)
    want = amplitude * stats.lomax.cdf(X_POSITIVE, 2.0, scale=2.0 / rate)
    np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-15 * abs(amplitude))


@pytest.mark.parametrize(
    ("amplitude", "num_lin", "den_lin", "den_const"),
    [
        (0.19280693458, 0.19128232873, 0.12305650693, 0.13606233068),
        (2.0, -1.0, 0.5, 4.0),
        (-3.0, 3.0, -2.0, 1.5),
    ],
)
def test_mgh09_rational_equals_a_numpy_polynomial_quotient(
    amplitude: float, num_lin: float, den_lin: float, den_const: float
) -> None:
    got = evaluate(mgh09(amplitude, num_lin, den_lin, den_const), X_SYMMETRIC)
    numerator = Polynomial([0.0, num_lin, 1.0])
    denominator = Polynomial([den_const, den_lin, 1.0])
    want = amplitude * numerator(X_SYMMETRIC) / denominator(X_SYMMETRIC)
    np.testing.assert_allclose(got, want, rtol=RTOL, atol=1e-15 * abs(amplitude))


@pytest.mark.parametrize(
    ("numerator", "denominator"),
    [
        ((1.0, 0.5, 0.2, 0.01), (0.1, 0.05, 0.0)),
        ((2.0, -0.3, 0.01, 0.002), (0.0, 0.0, 1e-4)),
        (
            (1.6745063063, -0.13927397867, 2.5961181191e-3, 0.0),
            (-1.7241811870e-3, 2.1664802578e-5, 0.0),
        ),
    ],
)
def test_rational_cubic_equals_a_numpy_polynomial_quotient(
    numerator: tuple[float, float, float, float], denominator: tuple[float, float, float]
) -> None:
    got = evaluate(rational_cubic(numerator, denominator), X_SYMMETRIC)
    want = Polynomial(numerator)(X_SYMMETRIC) / Polynomial((1.0, *denominator))(X_SYMMETRIC)
    np.testing.assert_allclose(got, want, rtol=RTOL, atol=1e-14)


@settings(max_examples=60, deadline=None)
@given(amplitudes, rates)
def test_the_saturating_curves_start_at_zero_with_slope_amplitude_times_rate(
    amplitude: float, rate: float
) -> None:
    h = 1e-7 / rate
    x = np.array([0.0, h])
    for component in (saturating_exponential(amplitude, rate), power_saturation(amplitude, rate)):
        at_zero, near_zero = evaluate(component, x)
        assert at_zero == 0.0
        assert near_zero / h == pytest.approx(amplitude * rate, rel=1e-6)


@settings(max_examples=60, deadline=None)
@given(amplitudes, rates)
def test_the_saturating_curves_rise_monotonically_to_their_plateau(
    amplitude: float, rate: float
) -> None:
    x = np.linspace(0.0, 1e7 / rate, 201)
    for component in (saturating_exponential(amplitude, rate), power_saturation(amplitude, rate)):
        y = evaluate(component, x)
        assert np.all(np.diff(y) >= 0.0)
        assert y[-1] == pytest.approx(amplitude, rel=1e-12)
        assert np.all(y <= amplitude * (1.0 + 1e-15))


@settings(max_examples=60, deadline=None)
@given(amplitudes, rates)
def test_the_power_saturation_lies_below_the_exponential_of_the_same_rate(
    amplitude: float, rate: float
) -> None:
    """``(1 + t/2)**-2 >= exp(-t)`` for ``t >= 0``: the power law saturates more slowly."""
    x = np.linspace(0.0, 20.0 / rate, 101)
    exponential = evaluate(saturating_exponential(amplitude, rate), x)
    power = evaluate(power_saturation(amplitude, rate), x)
    assert np.all(power <= exponential * (1.0 + 1e-12) + 1e-300)


@settings(max_examples=60, deadline=None)
@given(
    amplitudes,
    coefficients,
    coefficients,
    st.floats(min_value=0.05, max_value=4.0),
)
def test_mgh09_vanishes_at_its_numerator_zeros_and_tends_to_its_amplitude(
    amplitude: float, num_lin: float, den_lin: float, margin: float
) -> None:
    den_const = den_lin * den_lin / 4.0 + margin
    component = mgh09(amplitude, num_lin, den_lin, den_const)
    at_zero, at_root, far = evaluate(component, np.array([0.0, -num_lin, 1e9]))
    assert at_zero == 0.0
    assert abs(at_root) <= 1e-12 * amplitude * max(1.0, abs(num_lin)) ** 2 / margin
    assert far == pytest.approx(amplitude, rel=1e-8)


@settings(max_examples=60, deadline=None)
@given(
    st.floats(min_value=-1e3, max_value=1e3),
    st.floats(min_value=-0.05, max_value=0.05),
    st.floats(min_value=0.0, max_value=0.05),
    st.floats(min_value=-1e-4, max_value=1e-4),
)
def test_a_rational_cubic_with_a_proportional_numerator_is_that_constant(
    scale: float, b1: float, b2: float, b3: float
) -> None:
    """With ``a = scale * (1, b1, b2, b3)`` the quotient is ``scale`` wherever it exists.

    The bounds keep the denominator above 0.3 on [-10, 10], so no pole lies on the grid.

    Args:
        scale (float): The constant.
        b1 (float): Coefficient of x in the denominator.
        b2 (float): Coefficient of x**2 in the denominator.
        b3 (float): Coefficient of x**3 in the denominator.
    """
    denominator = 1.0 + b1 * X_SYMMETRIC + b2 * X_SYMMETRIC**2 + b3 * X_SYMMETRIC**3
    assert float(np.min(denominator)) > 0.3
    numerator = (scale, scale * b1, scale * b2, scale * b3)
    got = evaluate(rational_cubic(numerator, (b1, b2, b3)), X_SYMMETRIC)
    np.testing.assert_allclose(got, np.full_like(X_SYMMETRIC, scale), rtol=1e-13, atol=1e-300)


@settings(max_examples=40, deadline=None)
@given(coefficients, coefficients, coefficients, coefficients)
def test_a_rational_cubic_with_a_unit_denominator_is_the_numpy_cubic(
    a0: float, a1: float, a2: float, a3: float
) -> None:
    got = evaluate(rational_cubic((a0, a1, a2, a3), (0.0, 0.0, 0.0)), X_SYMMETRIC)
    want = Polynomial((a0, a1, a2, a3))(X_SYMMETRIC)
    scale = max(abs(a0), abs(a1), abs(a2), abs(a3), 1e-300) * 1e3
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-15 * scale)


@pytest.mark.parametrize(
    "component",
    [
        mgh09(0.19280693458, 0.19128232873, 0.12305650693, 0.13606233068),
        rational_cubic((1.0, 0.5, 0.2, 0.01), (0.1, 0.05, 1e-4)),
        power_saturation(337.99746163, 0.039),
        saturating_exponential(213.80940889, 0.54723748542),
    ],
    ids=["mgh09_rational", "rational_cubic", "power_saturation", "saturating_exponential"],
)
def test_the_scipy_oracle_engine_matches_core_and_its_jacobian_matches_differences(
    component: ComponentModel,
) -> None:
    x = X_POSITIVE[::4]
    model = FitModel(components=(component,))
    values = {
        qualified(component, name): spec.value for name, spec in component_parameters(component)
    }
    np.testing.assert_allclose(model_values(model, x, values), evaluate(component, x), rtol=1e-10)
    names = list(values)
    analytic = model_jacobian(model, x, values, names)
    for column, name in enumerate(names):
        h = 1e-6 * max(abs(values[name]), 1e-3)
        up = model_values(model, x, {**values, name: values[name] + h})
        down = model_values(model, x, {**values, name: values[name] - h})
        scale = float(np.max(np.abs(analytic[:, column])))
        np.testing.assert_allclose(
            analytic[:, column],
            (up - down) / (2.0 * h),
            rtol=1e-6,
            atol=1e-8 * scale,
            err_msg=name,
        )
    assert math.isfinite(float(np.sum(analytic)))


@pytest.mark.parametrize(
    "component",
    [
        mgh09(1.0, 0.2, 0.1, 0.2),
        power_saturation(1.0, 0.5),
        saturating_exponential(1.0, 0.5),
    ],
    ids=["mgh09_rational", "power_saturation", "saturating_exponential"],
)
def test_an_amplitude_at_its_bound_excludes_the_shape_parameters_as_for_a_peak(
    component: Mgh09Rational | PowerSaturation | SaturatingExponential,
) -> None:
    """A curve the data do not contain ends at amplitude 0; its other parameters drop out.

    The data are a noisy line, the model the line plus the curve with ``amplitude >= 0``. The
    curve's amplitude ends at its bound, the data cannot see the curve, so the stationarity
    check excludes every other parameter of it and passes, as for a Gaussian. The
    engine names the amplitude at its bound and the other parameters rank deficient, as for a
    Gaussian (`tests/test_engine_warnings.py`).

    Args:
        component (Mgh09Rational | PowerSaturation | SaturatingExponential): The curve.
    """
    bounded = component.model_copy(update={"amplitude": ParameterSpec(value=1.0, min=0.0)})
    x = np.linspace(0.0, 10.0, 41)
    y = 5.0 - 0.1 * x + np.random.default_rng(1).normal(0.0, 0.01, x.size)
    line = LinearBackground(id="bg", slope=_spec(0.0), intercept=_spec(4.0))
    data = FitData(x=tuple(x.tolist()), y=tuple(y.tolist()), axis_unit="1", value_unit="1")
    result = fit_spectrum(FitRequest(model=FitModel(components=(line, bounded)), data=data))
    others = {qualified(bounded, name) for name in type(bounded).SHAPE}
    assert tuple(n for n, _ in component_parameters(bounded))[1:] == type(bounded).SHAPE
    assert {p.name: p.value for p in result.outcome.parameters}[
        qualified(bounded, "amplitude")
    ] == 0.0
    assert [a.name for a in result.stationarity.active] == [qualified(bounded, "amplitude")]
    assert set(result.stationarity.excluded) == others
    assert result.stationarity.passed
    assert result.warnings == result.outcome.warnings
    assert [(w.kind, w.parameters) for w in result.outcome.warnings] == [
        ("parameter_at_bound", (qualified(bounded, "amplitude"),)),
        ("rank_deficient", tuple(qualified(bounded, name) for name in type(bounded).SHAPE)),
    ]


def test_the_rational_cubic_has_no_amplitude_and_no_shape_parameters() -> None:
    assert (RationalCubic.AMPLITUDE, RationalCubic.SHAPE, RationalCubic.ROLE) == (
        None,
        (),
        "background",
    )
