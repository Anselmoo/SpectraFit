"""The core peak kinds against open-source oracles.

Eight peaks spectrafit-core ships are exposed as SpectraFit 2 components: Pearson VII and its
split form, Moffat, Student's t, log-normal, split Gaussian, skewed Gaussian and the
exponentially modified Gaussian. Every shape goes through the component and the core adapter
(`CoreEngine.evaluate`), so each oracle checks the mapping of names and parameters as well as
core's kernel.

Oracles (dev group): the densities of ``scipy.stats`` (``t``, ``norm``, ``lognorm``,
``skewnorm``, ``exponnorm``), each rescaled to the height or area convention of its kind, and
``scipy.integrate.quad`` for areas. Pearson VII and Moffat are Student's t densities in another
parametrisation, so ``scipy.stats.t`` is their oracle too. v1 SpectraFit is never an oracle.
Hypothesis properties check what each shape has by its formula: symmetry, the value at the
centre, the half width of Pearson VII, the limits that reduce a kind to the Lorentzian, the
Gaussian or the unsplit shape, the mirror of a skew, and closed-form areas.
"""

import math

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from scipy import integrate, special, stats
from tests.oracle.engine_scipy import ScipyEngine, model_jacobian, model_values

from spectrafit.fitting import FitData, FitResult, fit_spectrum
from spectrafit.fitting._core import CoreEngine
from spectrafit.model.components import (
    ComponentModel,
    ExpGaussianPeak,
    FitModel,
    GaussianPeak,
    LogNormalPeak,
    LorentzianPeak,
    MoffatPeak,
    ParameterSpec,
    Pearson7Peak,
    SkewedGaussianPeak,
    SplitGaussianPeak,
    SplitPearson7Peak,
    StudentsTPeak,
    component_parameters,
    qualified,
)
from spectrafit.synthetic.gate import CaseName, case_request

type Vector = npt.NDArray[np.float64]

RTOL = 1e-12
DENSITY_RTOL = 1e-10
X = np.linspace(-30.0, 30.0, 601)
POSITIVE_X = np.linspace(0.05, 30.0, 600)

amplitudes = st.floats(min_value=0.1, max_value=1e3)
centres = st.floats(min_value=-5.0, max_value=5.0)
widths = st.floats(min_value=0.2, max_value=5.0)
exponents = st.floats(min_value=0.6, max_value=20.0)
offsets = st.floats(min_value=0.0, max_value=20.0)
skews = st.floats(min_value=-8.0, max_value=8.0)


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


def area_of(component: ComponentModel, lower: float = -np.inf) -> float:
    """Integrate a peak from ``lower`` to infinity with scipy's adaptive quadrature.

    Args:
        component (ComponentModel): The peak.
        lower (float): Lower limit; 0 for a log-normal.

    Returns:
        float: Its area.
    """

    def value(t: float) -> float:
        return float(evaluate(component, np.array([t, t + 1.0]))[0])

    area, _ = integrate.quad(value, lower, np.inf, limit=400, epsabs=0.0, epsrel=1e-10)
    return float(area)


def pearson7(amplitude: float, center: float, sigma: float, m: float) -> Pearson7Peak:
    """Build a Pearson VII peak with id ``p7``.

    Args:
        amplitude (float): Height.
        center (float): Position.
        sigma (float): HWHM.
        m (float): Shape exponent.

    Returns:
        Pearson7Peak: The component.
    """
    return Pearson7Peak(
        id="p7", amplitude=_spec(amplitude), center=_spec(center), sigma=_spec(sigma), m=_spec(m)
    )


def split_pearson7(
    amplitude: float, center: float, widths: tuple[float, float], exponents: tuple[float, float]
) -> SplitPearson7Peak:
    """Build a split Pearson VII peak with id ``sp7``.

    Args:
        amplitude (float): Height.
        center (float): Position.
        widths (tuple[float, float]): HWHM below and above the centre.
        exponents (tuple[float, float]): Shape exponents below and above the centre.

    Returns:
        SplitPearson7Peak: The component.
    """
    return SplitPearson7Peak(
        id="sp7",
        amplitude=_spec(amplitude),
        center=_spec(center),
        sigma_l=_spec(widths[0]),
        sigma_r=_spec(widths[1]),
        m_l=_spec(exponents[0]),
        m_r=_spec(exponents[1]),
    )


def moffat(amplitude: float, center: float, sigma: float, beta: float) -> MoffatPeak:
    """Build a Moffat peak with id ``mo``.

    Args:
        amplitude (float): Height.
        center (float): Position.
        sigma (float): Width.
        beta (float): Wing exponent.

    Returns:
        MoffatPeak: The component.
    """
    return MoffatPeak(
        id="mo",
        amplitude=_spec(amplitude),
        center=_spec(center),
        sigma=_spec(sigma),
        beta=_spec(beta),
    )


def students_t(amplitude: float, center: float, sigma: float, nu: float) -> StudentsTPeak:
    """Build a Student's t peak with id ``st``.

    Args:
        amplitude (float): Height.
        center (float): Position.
        sigma (float): Scale.
        nu (float): Degrees of freedom.

    Returns:
        StudentsTPeak: The component.
    """
    return StudentsTPeak(
        id="st", amplitude=_spec(amplitude), center=_spec(center), sigma=_spec(sigma), nu=_spec(nu)
    )


def log_normal(amplitude: float, center: float, sigma: float) -> LogNormalPeak:
    """Build a log-normal peak with id ``ln``.

    Args:
        amplitude (float): Height.
        center (float): Position of the maximum.
        sigma (float): Width in ln x.

    Returns:
        LogNormalPeak: The component.
    """
    return LogNormalPeak(
        id="ln", amplitude=_spec(amplitude), center=_spec(center), sigma=_spec(sigma)
    )


def split_gaussian(
    amplitude: float, center: float, sigma_l: float, sigma_r: float
) -> SplitGaussianPeak:
    """Build a split Gaussian peak with id ``sg``.

    Args:
        amplitude (float): Height.
        center (float): Position.
        sigma_l (float): SD below the centre.
        sigma_r (float): SD above the centre.

    Returns:
        SplitGaussianPeak: The component.
    """
    return SplitGaussianPeak(
        id="sg",
        amplitude=_spec(amplitude),
        center=_spec(center),
        sigma_l=_spec(sigma_l),
        sigma_r=_spec(sigma_r),
    )


def skewed_gaussian(
    amplitude: float, center: float, sigma: float, gamma: float
) -> SkewedGaussianPeak:
    """Build a skewed Gaussian with id ``sk``.

    Args:
        amplitude (float): Value at the centre.
        center (float): Location.
        sigma (float): Scale.
        gamma (float): Skew.

    Returns:
        SkewedGaussianPeak: The component.
    """
    return SkewedGaussianPeak(
        id="sk",
        amplitude=_spec(amplitude),
        center=_spec(center),
        sigma=_spec(sigma),
        gamma=_spec(gamma),
    )


def exp_gaussian(amplitude: float, center: float, sigma: float, gamma: float) -> ExpGaussianPeak:
    """Build an exponentially modified Gaussian with id ``emg``.

    Args:
        amplitude (float): Area.
        center (float): Mean of the Gaussian part.
        sigma (float): Its SD.
        gamma (float): Tail rate.

    Returns:
        ExpGaussianPeak: The component.
    """
    return ExpGaussianPeak(
        id="emg",
        amplitude=_spec(amplitude),
        center=_spec(center),
        sigma=_spec(sigma),
        gamma=_spec(gamma),
    )


def gaussian(amplitude: float, center: float, sigma: float) -> GaussianPeak:
    """Build a Gaussian with id ``g``.

    Args:
        amplitude (float): Height.
        center (float): Position.
        sigma (float): SD.

    Returns:
        GaussianPeak: The component.
    """
    return GaussianPeak(
        id="g", amplitude=_spec(amplitude), center=_spec(center), sigma=_spec(sigma)
    )


def lorentzian(amplitude: float, center: float, sigma: float) -> LorentzianPeak:
    """Build a Lorentzian with id ``l``.

    Args:
        amplitude (float): Height.
        center (float): Position.
        sigma (float): HWHM.

    Returns:
        LorentzianPeak: The component.
    """
    return LorentzianPeak(
        id="l", amplitude=_spec(amplitude), center=_spec(center), sigma=_spec(sigma)
    )


def oracle_t_peak(x: Vector, amplitude: float, center: float, nu: float, scale: float) -> Vector:
    """Return scipy's Student's t density of ``nu`` and ``scale``, scaled to height ``amplitude``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Height at the centre.
        center (float): Location.
        nu (float): Degrees of freedom.
        scale (float): Scale of the density.

    Returns:
        Vector: The oracle values.
    """
    return amplitude * stats.t.pdf(x, nu, center, scale) / stats.t.pdf(center, nu, center, scale)


def oracle_pearson7(x: Vector, amplitude: float, center: float, sigma: float, m: float) -> Vector:
    """Return the Pearson VII as a Student's t: ``nu = 2 m - 1``, scale from the HWHM ``sigma``.

    ``(1 + k z**2)**-m`` with ``k = 2**(1/m) - 1`` is ``(1 + u**2 / nu)**(-(nu + 1) / 2)`` for
    ``u = z sqrt(nu k)``, so the t scale is ``sigma / sqrt(nu k)``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Height.
        center (float): Position.
        sigma (float): HWHM.
        m (float): Shape exponent, above 1/2.

    Returns:
        Vector: The oracle values.
    """
    nu = 2.0 * m - 1.0
    scale = sigma / math.sqrt(nu * (2.0 ** (1.0 / m) - 1.0))
    return oracle_t_peak(x, amplitude, center, nu, scale)


@pytest.mark.parametrize(
    ("amplitude", "center", "sigma", "m"),
    [(1.0, 0.0, 1.0, 1.0), (50.0, 3.0, 0.5, 2.5), (7.0, -2.0, 3.0, 0.8), (2.0, 1.0, 1.5, 15.0)],
)
def test_pearson7_equals_the_scipy_t_density_of_2m_minus_1_degrees(
    amplitude: float, center: float, sigma: float, m: float
) -> None:
    got = evaluate(pearson7(amplitude, center, sigma, m), X)
    want = oracle_pearson7(X, amplitude, center, sigma, m)
    np.testing.assert_allclose(got, want, rtol=DENSITY_RTOL, atol=1e-15 * amplitude)


@pytest.mark.parametrize(
    ("widths", "exponents"),
    [((1.0, 1.0), (2.0, 2.0)), ((0.5, 2.0), (1.0, 4.0)), ((3.0, 0.7), (6.0, 0.9))],
)
def test_split_pearson7_equals_two_scipy_t_halves(
    widths: tuple[float, float], exponents: tuple[float, float]
) -> None:
    amplitude, center = 9.0, 1.5
    got = evaluate(split_pearson7(amplitude, center, widths, exponents), X)
    below = oracle_pearson7(X, amplitude, center, widths[0], exponents[0])
    above = oracle_pearson7(X, amplitude, center, widths[1], exponents[1])
    want = np.where(center > X, below, above)
    np.testing.assert_allclose(got, want, rtol=DENSITY_RTOL, atol=1e-15 * amplitude)


@pytest.mark.parametrize(
    ("amplitude", "center", "sigma", "beta"),
    [(1.0, 0.0, 1.0, 1.0), (30.0, 2.0, 0.7, 2.5), (4.0, -1.0, 2.5, 0.75), (9.0, 0.3, 4.0, 12.0)],
)
def test_moffat_equals_the_scipy_t_density_of_2beta_minus_1_degrees(
    amplitude: float, center: float, sigma: float, beta: float
) -> None:
    nu = 2.0 * beta - 1.0
    got = evaluate(moffat(amplitude, center, sigma, beta), X)
    want = oracle_t_peak(X, amplitude, center, nu, sigma / math.sqrt(nu))
    np.testing.assert_allclose(got, want, rtol=DENSITY_RTOL, atol=1e-15 * amplitude)


@pytest.mark.parametrize(
    ("amplitude", "center", "sigma", "nu"),
    [(1.0, 0.0, 1.0, 1.0), (30.0, 2.0, 0.7, 3.0), (4.0, -1.0, 2.5, 0.4), (9.0, 0.3, 1.2, 80.0)],
)
def test_students_t_equals_the_scipy_t_density_scaled_to_its_height(
    amplitude: float, center: float, sigma: float, nu: float
) -> None:
    got = evaluate(students_t(amplitude, center, sigma, nu), X)
    want = oracle_t_peak(X, amplitude, center, nu, sigma)
    np.testing.assert_allclose(got, want, rtol=DENSITY_RTOL, atol=1e-15 * amplitude)


@pytest.mark.parametrize(
    ("amplitude", "center", "sigma"), [(1.0, 1.0, 0.5), (40.0, 12.0, 0.08), (3.0, 0.4, 1.5)]
)
def test_log_normal_equals_the_scipy_lognorm_density_scaled_to_its_maximum(
    amplitude: float, center: float, sigma: float
) -> None:
    x = np.concatenate([np.linspace(-3.0, 0.0, 7), POSITIVE_X])
    got = evaluate(log_normal(amplitude, center, sigma), x)
    density = stats.lognorm.pdf(x, sigma, scale=center)
    want = amplitude * density * x * sigma * math.sqrt(2.0 * math.pi)
    np.testing.assert_allclose(got, want, rtol=DENSITY_RTOL, atol=1e-15 * amplitude)
    assert np.all(got[x <= 0.0] == 0.0)


@pytest.mark.parametrize(
    ("sigma_l", "sigma_r"), [(1.0, 1.0), (0.5, 3.0), (4.0, 0.8)], ids=["equal", "right", "left"]
)
def test_split_gaussian_equals_two_scipy_normal_halves(sigma_l: float, sigma_r: float) -> None:
    amplitude, center = 12.0, -0.5
    got = evaluate(split_gaussian(amplitude, center, sigma_l, sigma_r), X)
    below = stats.norm.pdf(X, center, sigma_l) / stats.norm.pdf(center, center, sigma_l)
    above = stats.norm.pdf(X, center, sigma_r) / stats.norm.pdf(center, center, sigma_r)
    want = amplitude * np.where(center > X, below, above)
    np.testing.assert_allclose(got, want, rtol=RTOL, atol=1e-300)


@pytest.mark.parametrize(
    ("amplitude", "center", "sigma", "gamma"),
    [(1.0, 0.0, 1.0, 0.0), (30.0, 2.0, 0.7, 3.0), (4.0, -1.0, 2.5, -1.5), (9.0, 0.3, 1.2, 0.2)],
)
def test_skewed_gaussian_equals_the_scipy_skewnorm_density_times_sigma_sqrt_2pi(
    amplitude: float, center: float, sigma: float, gamma: float
) -> None:
    got = evaluate(skewed_gaussian(amplitude, center, sigma, gamma), X)
    density = stats.skewnorm.pdf(X, gamma, center, sigma)
    want = amplitude * density * sigma * math.sqrt(2.0 * math.pi)
    np.testing.assert_allclose(got, want, rtol=DENSITY_RTOL, atol=1e-15 * amplitude)


@pytest.mark.parametrize(
    ("amplitude", "center", "sigma", "gamma"),
    [(1.0, 0.0, 1.0, 1.0), (30.0, 2.0, 0.7, 0.3), (4.0, -1.0, 2.5, 4.0), (9.0, 0.3, 1.2, 60.0)],
)
def test_exp_gaussian_equals_the_scipy_exponnorm_density_times_its_area(
    amplitude: float, center: float, sigma: float, gamma: float
) -> None:
    got = evaluate(exp_gaussian(amplitude, center, sigma, gamma), X)
    want = amplitude * stats.exponnorm.pdf(X, 1.0 / (gamma * sigma), center, sigma)
    np.testing.assert_allclose(got, want, rtol=DENSITY_RTOL, atol=1e-14 * amplitude / sigma)


@settings(max_examples=60, deadline=None)
@given(amplitudes, centres, widths, exponents, offsets)
def test_the_symmetric_kinds_are_symmetric_and_have_their_amplitude_at_the_centre(
    amplitude: float, center: float, sigma: float, shape: float, offset: float
) -> None:
    x = np.array([center - offset, center, center + offset])
    for peak in (
        pearson7(amplitude, center, sigma, shape),
        moffat(amplitude, center, sigma, shape),
        students_t(amplitude, center, sigma, shape),
    ):
        left, top, right = evaluate(peak, x)
        assert top == pytest.approx(amplitude, rel=1e-14), peak.kind
        assert left == pytest.approx(right, rel=1e-9, abs=1e-300), peak.kind
        assert left <= top, peak.kind


@settings(max_examples=60, deadline=None)
@given(amplitudes, centres, widths, exponents)
def test_pearson7_sigma_is_the_half_width_at_half_maximum_for_every_m(
    amplitude: float, center: float, sigma: float, m: float
) -> None:
    x = np.array([center - sigma, center + sigma])
    np.testing.assert_allclose(
        evaluate(pearson7(amplitude, center, sigma, m), x), amplitude / 2.0, rtol=1e-12
    )


@settings(max_examples=40, deadline=None)
@given(amplitudes, centres, widths)
def test_exponent_one_is_the_lorentzian_kind(amplitude: float, center: float, sigma: float) -> None:
    x = np.linspace(center - 10.0 * sigma, center + 10.0 * sigma, 41)
    want = evaluate(lorentzian(amplitude, center, sigma), x)
    for peak in (
        pearson7(amplitude, center, sigma, 1.0),
        moffat(amplitude, center, sigma, 1.0),
        students_t(amplitude, center, sigma, 1.0),
        split_pearson7(amplitude, center, (sigma, sigma), (1.0, 1.0)),
    ):
        np.testing.assert_allclose(evaluate(peak, x), want, rtol=1e-14, err_msg=peak.kind)


def exponent_rtol(argument: Vector) -> Vector:
    r"""Relative tolerance between two evaluations of \(e^{-u}\) that round \(u\) differently.

    Two kernels that form the same Gaussian exponent \(u = (x - c)^2 / (2\sigma^2)\) in a
    different order of operations each carry a relative rounding error of a few \(\epsilon\) in
    \(u\), that is an absolute error of order \(|u|\,\epsilon\). Since
    \(\mathrm{d}\,e^{-u} / e^{-u} = -\mathrm{d}u\), the two values of \(e^{-u}\) then differ
    relatively by order \(|u|\,\epsilon\): the evaluation is conditioned by \(|u|\), not by a
    constant. The tolerance is \(\max(10^{-14}, 4\,|u|\,\epsilon)\). The constant 4 covers
    the observed worst case of about \(2.7\,\max(|u|, 1)\,\epsilon\) over independent runs
    of 3001 random peaks with \(|u| \le 32\), a margin of about 1.5; the floor
    \(10^{-14}\) keeps the comparison as tight as a flat \(10^{-14}\) wherever
    \(|u| \le 10^{-14} / (4\,\epsilon) = 11.259\), which includes the whole peak to beyond
    \(4.7\,\sigma\).

    Args:
        argument (Vector): The exponent \(u\) at each abscissa.

    Returns:
        Vector: The relative tolerance at each abscissa.
    """
    eps = float(np.finfo(np.float64).eps)
    return np.maximum(1e-14, 4.0 * np.abs(argument) * eps)


def beyond_rtol(got: Vector, want: Vector, rtol: Vector) -> npt.NDArray[np.bool_]:
    r"""Flag each value that is not within its relative tolerance of the reference.

    The test is written as "not within", \(\lnot(|g - w| \le \rho\,|w|)\), so that a NaN on
    either side and an infinity against a finite value are flagged, as
    `numpy.testing.assert_allclose` fails them; two infinities (whose difference is NaN) are
    flagged too, stricter than it, since a finite peak never evaluates to one.

    Args:
        got (Vector): The values under test.
        want (Vector): The reference values.
        rtol (Vector): The relative tolerance at each value.

    Returns:
        npt.NDArray[np.bool_]: True where ``got`` is beyond the tolerance or not comparable.
    """
    with np.errstate(invalid="ignore"):
        return ~(np.abs(got - want) <= rtol * np.abs(want))


@settings(max_examples=40, deadline=None)
@given(amplitudes, centres, widths)
@example(amplitude=1.0, center=0.0, sigma=1.4959031325946393)
def test_equal_sides_and_zero_skew_are_the_gaussian_kind(
    amplitude: float, center: float, sigma: float
) -> None:
    x = np.linspace(center - 8.0 * sigma, center + 8.0 * sigma, 41)
    want = evaluate(gaussian(amplitude, center, sigma), x)
    rtol = exponent_rtol(0.5 * ((x - center) / sigma) ** 2)
    for peak in (
        split_gaussian(amplitude, center, sigma, sigma),
        skewed_gaussian(amplitude, center, sigma, 0.0),
    ):
        got = evaluate(peak, x)
        excess = beyond_rtol(got, want, rtol)
        assert not excess.any(), (peak.kind, x[excess], got[excess], want[excess], rtol[excess])


def test_a_nan_or_an_infinity_is_beyond_any_tolerance() -> None:
    want = np.array([1.0, 1.0, 1.0, np.inf, 1.0])
    got = np.array([1.0, np.nan, np.inf, np.inf, 1.0 + 1e-15])
    rtol = np.full(5, 1e-14)
    assert beyond_rtol(got, want, rtol).tolist() == [False, True, True, True, False]
    assert beyond_rtol(want[:1], np.array([np.nan]), rtol[:1]).tolist() == [True]


@settings(max_examples=40, deadline=None)
@given(amplitudes, centres, widths, exponents)
def test_a_split_pearson7_with_equal_sides_is_the_pearson7_kind(
    amplitude: float, center: float, sigma: float, m: float
) -> None:
    x = np.linspace(center - 10.0 * sigma, center + 10.0 * sigma, 41)
    split = evaluate(split_pearson7(amplitude, center, (sigma, sigma), (m, m)), x)
    np.testing.assert_allclose(split, evaluate(pearson7(amplitude, center, sigma, m), x), rtol=0.0)


@settings(max_examples=40, deadline=None)
@given(amplitudes, centres, widths, widths, offsets)
def test_each_side_of_a_split_gaussian_has_its_own_width(
    amplitude: float, center: float, sigma_l: float, sigma_r: float, offset: float
) -> None:
    x = np.array([center - offset * sigma_l, center, center + offset * sigma_r])
    left, top, right = evaluate(split_gaussian(amplitude, center, sigma_l, sigma_r), x)
    assert top == amplitude
    assert left == pytest.approx(right, rel=1e-12, abs=1e-300)
    assert left == pytest.approx(amplitude * math.exp(-0.5 * offset**2), rel=1e-12, abs=1e-300)


@settings(max_examples=40, deadline=None)
@given(amplitudes, centres, widths, skews, offsets)
def test_a_skew_of_the_other_sign_mirrors_the_peak_about_its_centre(
    amplitude: float, center: float, sigma: float, gamma: float, offset: float
) -> None:
    x = np.array([center - offset, center, center + offset])
    right_tail = evaluate(skewed_gaussian(amplitude, center, sigma, gamma), x)
    left_tail = evaluate(skewed_gaussian(amplitude, center, sigma, -gamma), x)
    np.testing.assert_allclose(right_tail, left_tail[::-1], rtol=1e-12, atol=1e-300)
    assert right_tail[1] == pytest.approx(amplitude, rel=1e-14)


@settings(max_examples=40, deadline=None)
@given(amplitudes, st.floats(min_value=0.5, max_value=50.0), st.floats(0.05, 1.0), offsets)
def test_a_log_normal_is_symmetric_in_log_x_and_has_its_amplitude_at_the_centre(
    amplitude: float, center: float, sigma: float, offset: float
) -> None:
    t = offset * sigma / 4.0
    x = np.array([center * math.exp(-t), center, center * math.exp(t)])
    left, top, right = evaluate(log_normal(amplitude, center, sigma), x)
    assert top == pytest.approx(amplitude, rel=1e-14)
    assert left == pytest.approx(right, rel=1e-9, abs=1e-300)


@settings(max_examples=30, deadline=None)
@given(st.floats(min_value=1.0, max_value=1e3), centres, st.floats(min_value=0.5, max_value=3.0))
def test_a_fast_tail_leaves_the_gaussian_of_the_same_area_and_shifted_mean(
    amplitude: float, center: float, sigma: float
) -> None:
    gamma = 100.0 / sigma
    x = np.linspace(center - 3.0 * sigma, center + 3.0 * sigma, 25)
    mean, sd = center + 1.0 / gamma, math.hypot(sigma, 1.0 / gamma)
    got = evaluate(exp_gaussian(amplitude, center, sigma, gamma), x)
    np.testing.assert_allclose(got, amplitude * stats.norm.pdf(x, mean, sd), rtol=1e-4)


def test_the_closed_form_areas_hold() -> None:
    amplitude, sigma, shape = 3.0, 0.8, 2.5
    gamma_ratio = special.gamma(shape - 0.5) / special.gamma(shape)
    hwhm_factor = math.sqrt(2.0 ** (1.0 / shape) - 1.0)
    want = {
        "pearson7": amplitude * sigma * math.sqrt(math.pi) * gamma_ratio / hwhm_factor,
        "moffat": amplitude * sigma * math.sqrt(math.pi) * gamma_ratio,
        "students_t": amplitude
        * sigma
        * math.sqrt(shape * math.pi)
        * special.gamma(shape / 2.0)
        / special.gamma((shape + 1.0) / 2.0),
        "split_gaussian": amplitude * math.sqrt(math.pi / 2.0) * (sigma + 2.0),
        "skewed_gaussian": amplitude * sigma * math.sqrt(2.0 * math.pi),
        "exp_gaussian": amplitude,
    }
    peaks: tuple[ComponentModel, ...] = (
        pearson7(amplitude, 0.0, sigma, shape),
        moffat(amplitude, 0.0, sigma, shape),
        students_t(amplitude, 0.0, sigma, shape),
        split_gaussian(amplitude, 0.0, sigma, 2.0),
        skewed_gaussian(amplitude, 0.0, sigma, -2.0),
        exp_gaussian(amplitude, 0.0, sigma, 0.7),
    )
    assert {peak.kind: area_of(peak) for peak in peaks} == pytest.approx(want, rel=1e-6)


def test_the_split_pearson7_area_is_the_mean_of_its_two_halves() -> None:
    split = split_pearson7(2.0, 1.0, (0.5, 2.0), (1.5, 4.0))
    whole = (area_of(pearson7(2.0, 1.0, 0.5, 1.5)), area_of(pearson7(2.0, 1.0, 2.0, 4.0)))
    assert area_of(split) == pytest.approx(sum(whole) / 2.0, rel=1e-6)


def test_the_log_normal_area_has_its_closed_form() -> None:
    amplitude, center, sigma = 3.0, 5.0, 0.4
    want = amplitude * center * sigma * math.sqrt(2.0 * math.pi) * math.exp(sigma**2 / 2.0)
    assert area_of(log_normal(amplitude, center, sigma), lower=0.0) == pytest.approx(want, rel=1e-6)


@pytest.mark.parametrize(
    "component",
    [
        pearson7(20.0, -1.0, 2.0, 1.7),
        split_pearson7(15.0, 0.55, (1.2, 2.5), (1.3, 3.0)),
        moffat(10.0, 0.4, 1.5, 2.2),
        students_t(12.0, -0.3, 1.1, 3.5),
        log_normal(8.0, 6.0, 0.3),
        split_gaussian(9.0, 0.25, 1.0, 2.5),
        skewed_gaussian(11.0, 0.5, 2.0, 2.5),
        exp_gaussian(30.0, -2.0, 1.5, 0.6),
    ],
    ids=lambda component: component.kind,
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


def _chi2(result: FitResult) -> float:
    """Return the weighted residual sum of squares of a fit's endpoint, by the oracle's model.

    Args:
        result (FitResult): A fit of data that carry sigma.

    Returns:
        float: ``sum(((y - f) / sigma)**2)``.
    """
    data = result.request.data
    assert data.sigma is not None
    values = {p.name: p.value for p in result.outcome.parameters}
    x, y = np.asarray(data.x), np.asarray(data.y)
    residual = (y - model_values(result.request.model, x, values)) / np.asarray(data.sigma)
    return float(residual @ residual)


@pytest.mark.parametrize("case", ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"])
def test_the_scipy_oracle_engine_reaches_the_core_endpoint_of_a_gate_replicate(
    case: CaseName,
) -> None:
    request = case_request(case, 3, "absolute")
    core = fit_spectrum(request)
    oracle = fit_spectrum(request, engine=ScipyEngine())
    assert oracle.outcome.covariance is not None
    assert _chi2(oracle) == pytest.approx(_chi2(core), rel=1e-9)
    want = {p.name: p.value for p in core.outcome.parameters}
    got = {p.name: p.value for p in oracle.outcome.parameters}
    assert got == pytest.approx(want, rel=1e-5, abs=1e-8)
