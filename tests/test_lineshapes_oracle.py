"""The line shapes SpectraFit 2 exposes from spectrafit-core, against open-source oracles.

The v1 line shapes are rewritten from the literature; no v1 code or output is an
oracle. These are the oracle tests of the line shapes. Every
shape goes through the SpectraFit 2 component and the core adapter (`CoreEngine.evaluate`), so
the oracle checks the mapping of names and parameters as well as core's kernel.

Oracles (dev group): ``scipy.special.voigt_profile`` (the Faddeeva-based Voigt density of
scipy 1.18, BSD-3-Clause), ``scipy.stats.norm`` and ``scipy.stats.cauchy`` (densities and the
normal survival function), and ``scipy.integrate.quad`` for areas. v1 SpectraFit is never an
oracle. Hypothesis properties check the invariants each shape has by its formula: symmetry about
the centre, the value at the centre, the point symmetry of a step, the limits of the mixing
fraction and of a vanishing Lorentzian width, and the closed-form areas.

Every core kernel is height-normalised: ``amplitude`` is the value at the centre for a peak and
the full height of a step. The areas below are therefore checked against their closed forms in
the height convention, never against 1.
"""

import math

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.polynomial import Polynomial
from scipy import integrate, special, stats
from tests.oracle.engine_scipy import model_jacobian, model_values

from spectrafit.fitting import FitData
from spectrafit.fitting._core import CoreEngine
from spectrafit.model.components import (
    ArctanStep,
    ComponentModel,
    ConstantBackground,
    ErfcStep,
    FitModel,
    GaussianPeak,
    LinearBackground,
    LorentzianPeak,
    ParameterSpec,
    PseudoVoigtPeak,
    QuadraticBackground,
    TrueVoigtPeak,
    component_parameters,
    qualified,
)

type Vector = npt.NDArray[np.float64]

RTOL = 1e-12
VOIGT_RTOL = 1e-10
X = np.linspace(-30.0, 30.0, 601)

amplitudes = st.floats(min_value=0.1, max_value=1e3)
centres = st.floats(min_value=-5.0, max_value=5.0)
widths = st.floats(min_value=0.2, max_value=5.0)
fractions = st.floats(min_value=0.0, max_value=1.0)
offsets = st.floats(min_value=0.0, max_value=20.0)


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


def area_of(component: ComponentModel) -> float:
    """Integrate a peak over the real line with scipy's adaptive quadrature.

    Args:
        component (ComponentModel): The peak.

    Returns:
        float: Its area.
    """

    def value(t: float) -> float:
        return float(evaluate(component, np.array([t, t + 1.0]))[0])

    area, _ = integrate.quad(value, -np.inf, np.inf, limit=400, epsabs=0.0, epsrel=1e-10)
    return float(area)


def pseudo_voigt(amplitude: float, center: float, sigma: float, fraction: float) -> PseudoVoigtPeak:
    """Build a pseudo-Voigt peak.

    Args:
        amplitude (float): Height.
        center (float): Position.
        sigma (float): Gaussian SD and Lorentzian HWHM.
        fraction (float): Lorentzian fraction.

    Returns:
        PseudoVoigtPeak: The component, id ``pv``.
    """
    return PseudoVoigtPeak(
        id="pv",
        amplitude=_spec(amplitude),
        center=_spec(center),
        sigma=_spec(sigma),
        fraction=_spec(fraction),
    )


def true_voigt(amplitude: float, center: float, sigma: float, gamma: float) -> TrueVoigtPeak:
    """Build a true Voigt peak.

    Args:
        amplitude (float): Height.
        center (float): Position.
        sigma (float): Gaussian SD.
        gamma (float): Lorentzian HWHM.

    Returns:
        TrueVoigtPeak: The component, id ``v``.
    """
    return TrueVoigtPeak(
        id="v",
        amplitude=_spec(amplitude),
        center=_spec(center),
        sigma=_spec(sigma),
        gamma=_spec(gamma),
    )


def erfc_step(amplitude: float, center: float, sigma: float) -> ErfcStep:
    """Build an erfc step.

    Args:
        amplitude (float): Height below the centre.
        center (float): Half-height point.
        sigma (float): SD of the Gaussian derivative.

    Returns:
        ErfcStep: The component, id ``s``.
    """
    return ErfcStep(id="s", amplitude=_spec(amplitude), center=_spec(center), sigma=_spec(sigma))


def oracle_true_voigt(
    x: Vector, amplitude: float, center: float, sigma: float, gamma: float
) -> Vector:
    """Return the height-normalised Voigt from scipy's Voigt density.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Height.
        center (float): Position.
        sigma (float): Gaussian SD.
        gamma (float): Lorentzian HWHM.

    Returns:
        Vector: The oracle values.
    """
    peak = special.voigt_profile(0.0, sigma, gamma)
    return amplitude * special.voigt_profile(x - center, sigma, gamma) / peak


def oracle_pseudo_voigt(
    x: Vector, amplitude: float, center: float, sigma: float, fraction: float
) -> Vector:
    """Return the height-normalised mix of scipy's Cauchy (HWHM sigma) and normal (SD sigma).

    Args:
        x (Vector): Abscissa.
        amplitude (float): Height.
        center (float): Position.
        sigma (float): Gaussian SD and Lorentzian HWHM.
        fraction (float): Lorentzian fraction.

    Returns:
        Vector: The oracle values.
    """
    lorentz = stats.cauchy.pdf(x, center, sigma) / stats.cauchy.pdf(center, center, sigma)
    gauss = stats.norm.pdf(x, center, sigma) / stats.norm.pdf(center, center, sigma)
    return amplitude * (fraction * lorentz + (1.0 - fraction) * gauss)


def oracle_erfc_step(x: Vector, amplitude: float, center: float, sigma: float) -> Vector:
    """Return ``amplitude`` times scipy's normal survival function: a falling step.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Height below the centre.
        center (float): Half-height point.
        sigma (float): SD of the Gaussian derivative.

    Returns:
        Vector: The oracle values.
    """
    return amplitude * stats.norm.sf(x, center, sigma)


@pytest.mark.parametrize(
    ("amplitude", "center", "sigma", "gamma"),
    [(1.0, 0.0, 1.0, 1.0), (50.0, 3.0, 0.5, 2.0), (7.0, -2.0, 3.0, 0.05), (2.0, 1.0, 0.05, 3.0)],
)
def test_true_voigt_equals_the_scipy_voigt_density_scaled_to_its_height(
    amplitude: float, center: float, sigma: float, gamma: float
) -> None:
    got = evaluate(true_voigt(amplitude, center, sigma, gamma), X)
    want = oracle_true_voigt(X, amplitude, center, sigma, gamma)
    np.testing.assert_allclose(got, want, rtol=VOIGT_RTOL, atol=1e-14 * amplitude)


@pytest.mark.parametrize(
    ("amplitude", "center", "sigma", "fraction"),
    [(1.0, 0.0, 1.0, 0.5), (30.0, 2.0, 0.7, 0.0), (4.0, -1.0, 2.5, 1.0), (9.0, 0.3, 1.2, 0.2)],
)
def test_pseudo_voigt_equals_the_scipy_mix_of_cauchy_and_normal(
    amplitude: float, center: float, sigma: float, fraction: float
) -> None:
    got = evaluate(pseudo_voigt(amplitude, center, sigma, fraction), X)
    want = oracle_pseudo_voigt(X, amplitude, center, sigma, fraction)
    np.testing.assert_allclose(got, want, rtol=RTOL, atol=1e-15 * amplitude)


@pytest.mark.parametrize(
    ("amplitude", "center", "sigma"), [(1.0, 0.0, 1.0), (100.0, 5.0, 0.3), (-20.0, -3.0, 4.0)]
)
def test_erfc_step_equals_the_scipy_normal_survival_function(
    amplitude: float, center: float, sigma: float
) -> None:
    got = evaluate(erfc_step(amplitude, center, sigma), X)
    want = oracle_erfc_step(X, amplitude, center, sigma)
    np.testing.assert_allclose(got, want, rtol=RTOL, atol=1e-15 * abs(amplitude))


@settings(max_examples=60, deadline=None)
@given(amplitudes, centres, widths, widths, offsets)
def test_true_voigt_is_symmetric_and_has_its_amplitude_at_the_centre(
    amplitude: float, center: float, sigma: float, gamma: float, offset: float
) -> None:
    x = np.array([center - offset, center, center + offset])
    left, top, right = evaluate(true_voigt(amplitude, center, sigma, gamma), x)
    assert top == pytest.approx(amplitude, rel=1e-12)
    assert left == pytest.approx(right, rel=1e-9, abs=1e-12 * amplitude)
    assert left <= top * (1.0 + 1e-12)


@settings(max_examples=60, deadline=None)
@given(amplitudes, centres, widths, fractions, offsets)
def test_pseudo_voigt_is_symmetric_and_has_its_amplitude_at_the_centre(
    amplitude: float, center: float, sigma: float, fraction: float, offset: float
) -> None:
    x = np.array([center - offset, center, center + offset])
    left, top, right = evaluate(pseudo_voigt(amplitude, center, sigma, fraction), x)
    assert top == pytest.approx(amplitude, rel=1e-12)
    assert left == pytest.approx(right, rel=1e-9, abs=1e-12 * amplitude)


@settings(max_examples=60, deadline=None)
@given(amplitudes, centres, widths, offsets)
def test_erfc_step_is_point_symmetric_about_its_half_height(
    amplitude: float, center: float, sigma: float, offset: float
) -> None:
    x = np.array([center - offset, center, center + offset])
    left, middle, right = evaluate(erfc_step(amplitude, center, sigma), x)
    assert middle == pytest.approx(amplitude / 2.0, rel=1e-12)
    assert left + right == pytest.approx(amplitude, rel=1e-9)
    assert left >= right


@settings(max_examples=40, deadline=None)
@given(amplitudes, centres, widths)
def test_pseudo_voigt_fraction_zero_and_one_are_the_gaussian_and_lorentzian_kinds(
    amplitude: float, center: float, sigma: float
) -> None:
    x = np.linspace(center - 10.0 * sigma, center + 10.0 * sigma, 41)
    spec = (_spec(amplitude), _spec(center), _spec(sigma))
    gauss = evaluate(GaussianPeak(id="g", amplitude=spec[0], center=spec[1], sigma=spec[2]), x)
    lorentz = evaluate(LorentzianPeak(id="l", amplitude=spec[0], center=spec[1], sigma=spec[2]), x)
    np.testing.assert_allclose(
        evaluate(pseudo_voigt(amplitude, center, sigma, 0.0), x), gauss, rtol=1e-14
    )
    np.testing.assert_allclose(
        evaluate(pseudo_voigt(amplitude, center, sigma, 1.0), x), lorentz, rtol=1e-14
    )


@settings(max_examples=40, deadline=None)
@given(amplitudes, centres, widths)
def test_true_voigt_tends_to_the_gaussian_kind_as_gamma_vanishes(
    amplitude: float, center: float, sigma: float
) -> None:
    x = np.linspace(center - 4.0 * sigma, center + 4.0 * sigma, 33)
    gauss = evaluate(
        GaussianPeak(id="g", amplitude=_spec(amplitude), center=_spec(center), sigma=_spec(sigma)),
        x,
    )
    voigt = evaluate(true_voigt(amplitude, center, sigma, 1e-9 * sigma), x)
    np.testing.assert_allclose(voigt, gauss, rtol=1e-6, atol=1e-9 * amplitude)


@pytest.mark.parametrize(("sigma", "fraction"), [(1.0, 0.0), (0.5, 0.3), (2.0, 1.0)])
def test_pseudo_voigt_area_is_the_linear_mix_of_the_closed_forms(
    sigma: float, fraction: float
) -> None:
    amplitude = 3.0
    component = pseudo_voigt(amplitude, 0.0, sigma, fraction)
    area = area_of(component)
    want = amplitude * (
        fraction * math.pi * sigma + (1.0 - fraction) * sigma * math.sqrt(2.0 * math.pi)
    )
    assert area == pytest.approx(want, rel=1e-6)


@pytest.mark.parametrize(("sigma", "gamma"), [(1.0, 1.0), (0.5, 2.0), (2.0, 0.1)])
def test_true_voigt_area_is_the_amplitude_over_the_density_at_the_centre(
    sigma: float, gamma: float
) -> None:
    amplitude = 3.0
    component = true_voigt(amplitude, 0.0, sigma, gamma)
    area = area_of(component)
    assert area == pytest.approx(amplitude / special.voigt_profile(0.0, sigma, gamma), rel=1e-6)


@pytest.mark.parametrize(("amplitude", "center", "sigma"), [(1.0, 0.0, 1.0), (40.0, 3.0, 0.4)])
def test_gaussian_equals_the_scipy_normal_density_scaled_to_its_height(
    amplitude: float, center: float, sigma: float
) -> None:
    component = GaussianPeak(
        id="g", amplitude=_spec(amplitude), center=_spec(center), sigma=_spec(sigma)
    )
    want = amplitude * stats.norm.pdf(X, center, sigma) / stats.norm.pdf(center, center, sigma)
    np.testing.assert_allclose(evaluate(component, X), want, rtol=RTOL, atol=1e-300)


@pytest.mark.parametrize(("amplitude", "center", "sigma"), [(1.0, 0.0, 1.0), (40.0, 3.0, 0.4)])
def test_lorentzian_equals_the_scipy_cauchy_density_scaled_to_its_height(
    amplitude: float, center: float, sigma: float
) -> None:
    component = LorentzianPeak(
        id="l", amplitude=_spec(amplitude), center=_spec(center), sigma=_spec(sigma)
    )
    want = amplitude * stats.cauchy.pdf(X, center, sigma) / stats.cauchy.pdf(center, center, sigma)
    np.testing.assert_allclose(evaluate(component, X), want, rtol=RTOL)


@pytest.mark.parametrize(("amplitude", "center", "sigma"), [(1.0, 0.0, 1.0), (-25.0, 2.0, 3.0)])
def test_arctan_step_equals_the_scipy_cauchy_distribution_function(
    amplitude: float, center: float, sigma: float
) -> None:
    component = ArctanStep(
        id="a", amplitude=_spec(amplitude), center=_spec(center), sigma=_spec(sigma)
    )
    want = amplitude * stats.cauchy.cdf(X, center, sigma)
    np.testing.assert_allclose(evaluate(component, X), want, rtol=RTOL)


def test_polynomial_backgrounds_equal_numpy_polynomials() -> None:
    linear = LinearBackground(id="b", slope=_spec(0.3), intercept=_spec(-2.0))
    constant = ConstantBackground(id="c", c=_spec(4.5))
    quadratic = QuadraticBackground(
        id="q", amplitude=_spec(0.02), center=_spec(1.5), offset=_spec(7.0)
    )
    np.testing.assert_allclose(evaluate(linear, X), np.polyval([0.3, -2.0], X), rtol=RTOL)
    np.testing.assert_allclose(evaluate(constant, X), np.full_like(X, 4.5), rtol=RTOL)
    vertex_form = Polynomial([1.5**2 * 0.02 + 7.0, -2.0 * 1.5 * 0.02, 0.02])
    np.testing.assert_allclose(evaluate(quadratic, X), vertex_form(X), rtol=RTOL)


@pytest.mark.parametrize(
    "component",
    [
        erfc_step(-30.0, 1.0, 1.5),
        pseudo_voigt(20.0, -1.0, 2.0, 0.3),
        true_voigt(15.0, 0.5, 1.2, 0.8),
    ],
    ids=["erfc_step", "pseudo_voigt", "true_voigt"],
)
def test_the_scipy_oracle_engine_matches_core_and_its_jacobian_matches_differences(
    component: ComponentModel,
) -> None:
    model = FitModel(components=(component,))
    values = {
        qualified(component, name): spec.value for name, spec in component_parameters(component)
    }
    np.testing.assert_allclose(model_values(model, X, values), evaluate(component, X), rtol=1e-10)
    names = list(values)
    analytic = model_jacobian(model, X, values, names)
    for column, name in enumerate(names):
        h = 1e-6 * max(abs(values[name]), 1.0)
        up = model_values(model, X, {**values, name: values[name] + h})
        down = model_values(model, X, {**values, name: values[name] - h})
        np.testing.assert_allclose(
            analytic[:, column], (up - down) / (2.0 * h), rtol=1e-6, atol=1e-7, err_msg=name
        )
