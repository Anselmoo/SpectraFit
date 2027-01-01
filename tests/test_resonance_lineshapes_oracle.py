"""The resonance and infrared kinds of spectrafit-core in SpectraFit 2, against independent oracles.

The line shapes come from the literature; the kinds are `fano`, `breit_wigner`, `doniach_sunjic`,
`harmonic_ir`, `asym_ir` and `cauchy_dispersion`. Every shape goes through the SpectraFit 2
component and the core adapter (`CoreEngine.evaluate`), so the oracle checks the parameter mapping
as well as core's kernel.

Each oracle takes another road to the same function than core's formula: the Fano and
Breit-Wigner-Fano forms as a continuum plus an absorptive and a dispersive Lorentzian built
from ``scipy.stats.cauchy``; the Doniach-Sunjic line as the real part of a complex power; the
oscillator band as the squared modulus of the complex response; the asymmetric band as
``scipy.stats.norm`` times ``scipy.special.expit``; the Cauchy curve as a
``numpy.polynomial.Polynomial`` in ``1 / x**2``. Hypothesis checks the invariants each shape
has by its formula: mirror symmetries, the value at the centre, the limits that reduce to an
existing kind and the closed-form areas.
"""

import math

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from numpy.polynomial import Polynomial
from scipy import integrate, special, stats
from tests.oracle.engine_scipy import model_jacobian, model_values

from spectrafit.fitting import FitData
from spectrafit.fitting._core import CoreEngine
from spectrafit.model.components import (
    AsymmetricBand,
    BreitWignerFano,
    CauchyDispersion,
    ComponentModel,
    DoniachSunjicPeak,
    FanoResonance,
    FitModel,
    GaussianPeak,
    HarmonicOscillatorBand,
    LorentzianPeak,
    ParameterSpec,
    component_parameters,
    qualified,
)

type Vector = npt.NDArray[np.float64]

RTOL = 1e-12
X = np.linspace(-30.0, 30.0, 601)

amplitudes = st.floats(min_value=0.1, max_value=1e3)
centres = st.floats(min_value=-5.0, max_value=5.0)
widths = st.floats(min_value=0.2, max_value=5.0)
asymmetries = st.floats(min_value=-8.0, max_value=8.0)
offsets = st.floats(min_value=0.0, max_value=20.0)
indices = st.floats(min_value=0.0, max_value=0.9)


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


def fano(amplitude: float, center: float, gamma: float, q: float) -> FanoResonance:
    """Build a Fano resonance.

    Args:
        amplitude (float): Continuum level.
        center (float): Position.
        gamma (float): Half width.
        q (float): Asymmetry.

    Returns:
        FanoResonance: The component, id ``f``.
    """
    return FanoResonance(
        id="f", amplitude=_spec(amplitude), center=_spec(center), gamma=_spec(gamma), q=_spec(q)
    )


def breit_wigner(amplitude: float, center: float, sigma: float, q: float) -> BreitWignerFano:
    """Build a Breit-Wigner-Fano line.

    Args:
        amplitude (float): Continuum level.
        center (float): Position.
        sigma (float): Full width.
        q (float): Asymmetry.

    Returns:
        BreitWignerFano: The component, id ``bwf``.
    """
    return BreitWignerFano(
        id="bwf", amplitude=_spec(amplitude), center=_spec(center), sigma=_spec(sigma), q=_spec(q)
    )


def doniach(amplitude: float, center: float, sigma: float, gamma: float) -> DoniachSunjicPeak:
    """Build a Doniach-Sunjic line.

    Args:
        amplitude (float): Scale.
        center (float): Position.
        sigma (float): Lifetime half width.
        gamma (float): Asymmetry index.

    Returns:
        DoniachSunjicPeak: The component, id ``ds``.
    """
    return DoniachSunjicPeak(
        id="ds",
        amplitude=_spec(amplitude),
        center=_spec(center),
        sigma=_spec(sigma),
        gamma=_spec(gamma),
    )


def oscillator(amplitude: float, center: float, sigma: float) -> HarmonicOscillatorBand:
    """Build a damped harmonic oscillator band.

    Args:
        amplitude (float): Scale.
        center (float): Resonance frequency.
        sigma (float): Damping rate.

    Returns:
        HarmonicOscillatorBand: The component, id ``ho``.
    """
    return HarmonicOscillatorBand(
        id="ho", amplitude=_spec(amplitude), center=_spec(center), sigma=_spec(sigma)
    )


def asymmetric(amplitude: float, center: float, sigma: float, k: float) -> AsymmetricBand:
    """Build an asymmetric band.

    Args:
        amplitude (float): Gaussian scale.
        center (float): Position.
        sigma (float): Gaussian standard deviation.
        k (float): Steepness of the logistic factor.

    Returns:
        AsymmetricBand: The component, id ``ab``.
    """
    return AsymmetricBand(
        id="ab", amplitude=_spec(amplitude), center=_spec(center), sigma=_spec(sigma), k=_spec(k)
    )


def cauchy_curve(a: float, b: float, c: float) -> CauchyDispersion:
    """Build a Cauchy dispersion curve.

    Args:
        a (float): Constant term.
        b (float): Coefficient of ``x**-2``.
        c (float): Coefficient of ``x**-4``.

    Returns:
        CauchyDispersion: The component, id ``n``.
    """
    return CauchyDispersion(id="n", a=_spec(a), b=_spec(b), c=_spec(c))


def oracle_fano_form(x: Vector, amplitude: float, center: float, half: float, q: float) -> Vector:
    """Return the Fano form as a continuum plus scipy's absorptive and dispersive Lorentzians.

    ``(q + e)**2 / (1 + e**2) = 1 + (q**2 - 1) L(e) + 2 q e L(e)`` with ``L(e) = pi *
    cauchy.pdf(e) = 1 / (1 + e**2)``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Continuum level.
        center (float): Position.
        half (float): Half width.
        q (float): Asymmetry.

    Returns:
        Vector: The line shape at x.
    """
    e = (x - center) / half
    absorptive = math.pi * stats.cauchy.pdf(e)
    return amplitude * (1.0 + (q * q - 1.0) * absorptive + 2.0 * q * e * absorptive)


def oracle_doniach(
    x: Vector, amplitude: float, center: float, sigma: float, gamma: float
) -> Vector:
    """Return ``A * Re(exp(i pi g / 2) * (1 - i u)**(g - 1))``, ``u = (x - c) / sigma``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Scale.
        center (float): Position.
        sigma (float): Lifetime half width.
        gamma (float): Asymmetry index.

    Returns:
        Vector: The line at x.
    """
    u = (x - center) / sigma
    power = np.power(1.0 - 1j * u, gamma - 1.0)
    return amplitude * np.real(np.exp(0.5j * math.pi * gamma) * power)


@pytest.mark.parametrize(
    ("amplitude", "center", "gamma", "q"),
    [(1.0, 0.0, 1.0, 2.0), (20.0, 3.0, 0.4, -0.6), (-5.0, -2.0, 4.0, 12.0)],
)
def test_fano_equals_the_scipy_cauchy_absorptive_and_dispersive_parts(
    amplitude: float, center: float, gamma: float, q: float
) -> None:
    got = evaluate(fano(amplitude, center, gamma, q), X)
    want = oracle_fano_form(X, amplitude, center, gamma, q)
    np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-13 * abs(amplitude) * (1 + q * q))


@pytest.mark.parametrize(
    ("amplitude", "center", "sigma", "q"),
    [(1.0, 0.0, 2.0, 2.0), (20.0, 3.0, 0.8, -0.6), (-5.0, -2.0, 8.0, 12.0)],
)
def test_breit_wigner_equals_the_scipy_cauchy_parts_at_half_the_width(
    amplitude: float, center: float, sigma: float, q: float
) -> None:
    got = evaluate(breit_wigner(amplitude, center, sigma, q), X)
    want = oracle_fano_form(X, amplitude, center, sigma / 2.0, q)
    np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-13 * abs(amplitude) * (1 + q * q))


@pytest.mark.parametrize(
    ("amplitude", "center", "sigma", "gamma"),
    [(1.0, 0.0, 1.0, 0.0), (40.0, 3.0, 0.4, 0.2), (-5.0, -2.0, 3.0, 0.7)],
)
def test_doniach_sunjic_equals_the_real_part_of_a_complex_power(
    amplitude: float, center: float, sigma: float, gamma: float
) -> None:
    got = evaluate(doniach(amplitude, center, sigma, gamma), X)
    want = oracle_doniach(X, amplitude, center, sigma, gamma)
    np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-14 * abs(amplitude))


@pytest.mark.parametrize(
    ("amplitude", "center", "sigma"), [(1.0, 1.0, 0.1), (4.0e5, 15.0, 2.0), (-3.0, 0.5, 3.0)]
)
def test_harmonic_ir_equals_the_squared_modulus_of_the_oscillator_response(
    amplitude: float, center: float, sigma: float
) -> None:
    response = 1.0 / (center * center - X * X - 1j * sigma * X)
    want = amplitude * np.abs(response) ** 2
    got = evaluate(oscillator(amplitude, center, sigma), X)
    np.testing.assert_allclose(got, want, rtol=1e-11)


@pytest.mark.parametrize(
    ("amplitude", "center", "sigma", "k"),
    [(1.0, 0.0, 1.0, 0.0), (40.0, 3.0, 2.0, 1.5), (-5.0, -2.0, 4.0, -0.7)],
)
def test_asym_ir_equals_the_scipy_normal_density_times_expit(
    amplitude: float, center: float, sigma: float, k: float
) -> None:
    density = stats.norm.pdf(X, center, sigma) * sigma * math.sqrt(2.0 * math.pi)
    want = amplitude * density * special.expit(k * (X - center))
    got = evaluate(asymmetric(amplitude, center, sigma, k), X)
    np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-300)


def test_asym_ir_caps_the_logistic_exponent_at_50_as_its_docstring_says() -> None:
    x = np.array([-60.0, -10.0])
    got = evaluate(asymmetric(1.0, 0.0, 10.0, 1.0), x)
    gauss = np.exp(-0.5 * (x / 10.0) ** 2)
    assert got[0] == pytest.approx(gauss[0] / (1.0 + math.exp(50.0)), rel=1e-12)
    want = gauss * special.expit(x)
    assert abs(got[0] - want[0]) <= 2e-22
    assert got[1] == pytest.approx(want[1], rel=1e-12)


@pytest.mark.parametrize(("a", "b", "c"), [(1.5, 0.4, 0.2), (1.33, 3.1e3, 1.2e8), (2.0, -0.5, 0.0)])
def test_cauchy_dispersion_equals_a_numpy_polynomial_in_the_inverse_square(
    a: float, b: float, c: float
) -> None:
    x = np.linspace(-1.0, 3.0, 401)
    positive = x > 0.0
    got = evaluate(cauchy_curve(a, b, c), x)
    want = Polynomial([a, b, c])(1.0 / x[positive] ** 2)
    np.testing.assert_allclose(got[positive], want, rtol=RTOL)
    assert np.all(got[~positive] == 0.0)


@settings(max_examples=60, deadline=None)
@given(amplitudes, centres, widths, asymmetries, offsets)
def test_fano_mirrors_with_q_has_a_q_squared_centre_and_a_zero_at_minus_q(
    amplitude: float, center: float, gamma: float, q: float, offset: float
) -> None:
    x = np.array([center - offset, center, center + offset, center - q * gamma])
    left, top, right, zero = evaluate(fano(amplitude, center, gamma, q), x)
    mirrored_left, _, mirrored_right, _ = evaluate(fano(amplitude, center, gamma, -q), x)
    scale = amplitude * (1.0 + q * q)
    assert top == pytest.approx(amplitude * q * q, rel=1e-12, abs=1e-15 * scale)
    assert left == pytest.approx(mirrored_right, rel=1e-12, abs=1e-14 * scale)
    assert right == pytest.approx(mirrored_left, rel=1e-12, abs=1e-14 * scale)
    assert abs(zero) <= 1e-12 * scale


@settings(max_examples=60, deadline=None)
@given(amplitudes, centres, widths, asymmetries)
def test_breit_wigner_is_the_fano_kind_at_half_its_width(
    amplitude: float, center: float, sigma: float, q: float
) -> None:
    x = np.linspace(center - 10.0 * sigma, center + 10.0 * sigma, 41)
    bwf = evaluate(breit_wigner(amplitude, center, sigma, q), x)
    want = evaluate(fano(amplitude, center, sigma / 2.0, q), x)
    np.testing.assert_allclose(bwf, want, rtol=1e-12, atol=1e-14 * amplitude * (1.0 + q * q))


@pytest.mark.parametrize(("gamma", "q"), [(1.0, 2.0), (0.5, -0.3), (2.0, 5.0)])
def test_fano_area_above_its_continuum_is_pi_gamma_times_q_squared_minus_one(
    gamma: float, q: float
) -> None:
    amplitude = 3.0
    component = fano(amplitude, 0.0, gamma, q)

    def folded(t: float) -> float:
        left, right = evaluate(component, np.array([-t, t]))
        return float(left + right - 2.0 * amplitude)

    area, _ = integrate.quad(folded, 0.0, np.inf, limit=400, epsabs=0.0, epsrel=1e-10)
    assert area == pytest.approx(amplitude * math.pi * gamma * (q * q - 1.0), rel=1e-6)


@settings(max_examples=40, deadline=None)
@given(amplitudes, centres, widths)
def test_doniach_sunjic_at_gamma_zero_is_the_lorentzian_kind(
    amplitude: float, center: float, sigma: float
) -> None:
    x = np.linspace(center - 10.0 * sigma, center + 10.0 * sigma, 41)
    lorentz = evaluate(
        LorentzianPeak(
            id="l", amplitude=_spec(amplitude), center=_spec(center), sigma=_spec(sigma)
        ),
        x,
    )
    np.testing.assert_allclose(
        evaluate(doniach(amplitude, center, sigma, 0.0), x), lorentz, rtol=1e-13
    )


@settings(max_examples=60, deadline=None)
@given(amplitudes, centres, widths, indices, st.floats(min_value=0.5, max_value=20.0))
def test_doniach_sunjic_has_its_centre_value_and_its_heavier_tail_below_the_centre(
    amplitude: float, center: float, sigma: float, gamma: float, offset: float
) -> None:
    x = np.array([center - offset * sigma, center, center + offset * sigma])
    left, top, right = evaluate(doniach(amplitude, center, sigma, gamma), x)
    assert top == pytest.approx(amplitude * math.cos(math.pi * gamma / 2.0), rel=1e-12)
    assert left >= right * (1.0 - 1e-12)


@settings(max_examples=60, deadline=None)
@given(amplitudes, st.floats(min_value=1.0, max_value=50.0), widths, offsets)
def test_harmonic_ir_is_even_and_has_its_value_at_the_resonance(
    amplitude: float, center: float, sigma: float, offset: float
) -> None:
    x = np.array([-offset, offset, center])
    minus, plus, resonance = evaluate(oscillator(amplitude, center, sigma), x)
    assert minus == pytest.approx(plus, rel=1e-14)
    assert resonance == pytest.approx(amplitude / (sigma * center) ** 2, rel=1e-12)


def test_harmonic_ir_near_a_sharp_resonance_is_a_lorentzian_of_half_width_sigma_over_two() -> None:
    center, sigma = 1000.0, 2.0
    x = np.linspace(center - 5.0, center + 5.0, 101)
    band = evaluate(oscillator(1.0, center, sigma), x)
    lorentz = stats.cauchy.pdf(x, center, sigma / 2.0) / stats.cauchy.pdf(
        center, center, sigma / 2.0
    )
    np.testing.assert_allclose(band / band[50], lorentz, rtol=1e-2)


@settings(max_examples=60, deadline=None)
@given(amplitudes, centres, widths, asymmetries, offsets)
def test_asym_ir_mirrors_with_k_and_has_half_its_amplitude_at_the_centre(
    amplitude: float, center: float, sigma: float, k: float, offset: float
) -> None:
    x = np.array([center - offset, center, center + offset])
    left, top, right = evaluate(asymmetric(amplitude, center, sigma, k), x)
    mirrored_left, _, mirrored_right = evaluate(asymmetric(amplitude, center, sigma, -k), x)
    assert top == pytest.approx(amplitude / 2.0, rel=1e-14)
    assert left == pytest.approx(mirrored_right, rel=1e-12, abs=1e-300)
    assert right == pytest.approx(mirrored_left, rel=1e-12, abs=1e-300)


@settings(max_examples=40, deadline=None)
@given(amplitudes, centres, widths)
def test_asym_ir_at_k_zero_is_the_gaussian_kind_at_half_the_amplitude(
    amplitude: float, center: float, sigma: float
) -> None:
    x = np.linspace(center - 6.0 * sigma, center + 6.0 * sigma, 41)
    gauss = evaluate(
        GaussianPeak(
            id="g", amplitude=_spec(amplitude / 2.0), center=_spec(center), sigma=_spec(sigma)
        ),
        x,
    )
    np.testing.assert_allclose(
        evaluate(asymmetric(amplitude, center, sigma, 0.0), x), gauss, rtol=1e-14
    )


@pytest.mark.parametrize(("sigma", "k"), [(1.0, 0.0), (0.5, 3.0), (2.0, -1.2)])
def test_asym_ir_area_is_half_the_gaussian_area_for_every_k(sigma: float, k: float) -> None:
    amplitude = 3.0
    component = asymmetric(amplitude, 0.0, sigma, k)

    def value(t: float) -> float:
        return float(evaluate(component, np.array([t, t + 1.0]))[0])

    area, _ = integrate.quad(value, -np.inf, np.inf, limit=400, epsabs=0.0, epsrel=1e-10)
    assert area == pytest.approx(amplitude * sigma * math.sqrt(2.0 * math.pi) / 2.0, rel=1e-7)


@settings(max_examples=40, deadline=None)
@given(
    st.floats(min_value=1.0, max_value=2.5),
    st.floats(min_value=-1e3, max_value=1e3),
    st.floats(min_value=-1e3, max_value=1e3),
)
@example(a=1.0, b=1000.0, c=0.0)
def test_cauchy_dispersion_tends_to_a_at_long_wavelength(a: float, b: float, c: float) -> None:
    """At 1e6 only ``b / 1e12`` and ``c / 1e24`` are left of the dispersion, at most 1e-9."""
    far, _ = evaluate(cauchy_curve(a, b, c), np.array([1e6, 2e6]))
    assert far == pytest.approx(a + b / 1e12 + c / 1e24, rel=1e-14, abs=0.0)


@pytest.mark.parametrize(
    "component",
    [
        fano(5.0, 0.5, 1.5, 2.0),
        breit_wigner(5.0, 0.5, 3.0, -1.5),
        doniach(20.0, 0.5, 1.2, 0.3),
        oscillator(4.0e4, 12.0, 1.5),
        asymmetric(15.0, 0.5, 2.0, 0.8),
        cauchy_curve(1.5, 0.4, 0.2),
    ],
    ids=["fano", "breit_wigner", "doniach_sunjic", "harmonic_ir", "asym_ir", "cauchy_dispersion"],
)
def test_the_scipy_oracle_engine_matches_core_and_its_jacobian_matches_differences(
    component: ComponentModel,
) -> None:
    model = FitModel(components=(component,))
    values = {
        qualified(component, name): spec.value for name, spec in component_parameters(component)
    }
    x = X[np.abs(X) >= 0.3] if isinstance(component, CauchyDispersion) else X
    np.testing.assert_allclose(model_values(model, x, values), evaluate(component, x), rtol=1e-10)
    names = list(values)
    analytic = model_jacobian(model, x, values, names)
    for column, name in enumerate(names):
        h = 1e-6 * max(abs(values[name]), 1.0)
        up = model_values(model, x, {**values, name: values[name] + h})
        down = model_values(model, x, {**values, name: values[name] - h})
        scale = float(np.max(np.abs(analytic[:, column])))
        np.testing.assert_allclose(
            analytic[:, column], (up - down) / (2.0 * h), rtol=1e-6, atol=1e-7 * scale, err_msg=name
        )
