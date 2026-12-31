"""Oracle implementation of the `Engine` port on `scipy.optimize.least_squares`.

The second implementation of `spectrafit.fitting.Engine` that runs in CI. It shares nothing with
spectrafit-core: the line shapes and their analytic Jacobians are written here in numpy, and the
solver is scipy's trust-region reflective method (`method="trf"`, scipy 1.18, BSD-3-Clause).
lmfit is not used.

Masked points (``FitData.masked``) are left out of the residual, the Jacobian and the degrees of
freedom: a fit with a mask equals a fit of the data with those points deleted.

Conventions, checked against `CoreEngine.evaluate` in `tests/test_engine_recovery.py`:

| kind         | model                                    | amplitude means          |
|--------------|------------------------------------------|--------------------------|
| `gaussian`   | ``A * exp(-((x - c) / s)**2 / 2)``       | peak height              |
| `lorentzian` | ``A / (1 + ((x - c) / s)**2)``           | peak height; s is HWHM   |
| `linear`     | ``slope * x + intercept``                | —                        |
| `arctan_step`| ``A * (1/2 + arctan((x - c) / s) / pi)`` | step height; s is the    |
|              |                                          | HWHM of its derivative   |
| `quadratic`  | ``A * (x - c)**2 + offset``              | curvature                |
| `erfc_step`  | ``A/2 * erfc((x - c) / (s sqrt 2))``     | step height below c      |
| `pseudo_voigt`| ``A * (f / (1 + z**2) + (1 - f) exp(-z**2 / 2))`` | peak height     |
| `true_voigt` | ``A * Re w(z) / Re w(z0)``, scipy `wofz` | peak height; s Gaussian  |
|              |                                          | SD, g Lorentzian HWHM    |
| `tanh_step`  | ``A/2 * (1 + tanh((x - c) / s))``        | step height above c      |
| `generalised_logistic` | ``A * (1 + exp(b - r x))**(-1/m)`` | upper plateau        |
| `tauc`       | ``A * (x - e)**p`` above e, 0 below      | value one unit above e   |
| `double_exponential` | ``A1 exp(-l1 x) + A2 exp(-l2 x)`` | value at 0 is A1 + A2   |
| `kww`        | ``A exp(-(x / tau)**beta)``, 0 for x < 0 | value at 0               |
| `exp_over_linear` | ``exp(-r x) / (c + s x)``           | —                        |
| `power_law_offset` | ``A (offset + x)**(-1 / shape)``   | value at offset + x = 1  |
| `mgh09_rational` | ``A (x**2 + n x) / (x**2 + d x + e)``  | limit for large abs(x)   |
| `rational_cubic` | ``(a0 + .. + a3 x**3) / (1 + .. + b3 x**3)`` | —                 |
| `power_saturation` | ``A (1 - (1 + r x / 2)**-2)``         | plateau                  |
| `saturating_exponential` | ``A (1 - exp(-r x))``, `expm1`  | plateau                  |
| `fano`       | ``A * (q + e)**2 / (1 + e**2)``, e = (x - c) / g | continuum level  |
| `breit_wigner`| the Fano form with ``g = s / 2``        | continuum level          |
| `doniach_sunjic`| ``A * cos(phi) / (1 + u**2)**((1 - g) / 2)`` | height at g = 0     |
| `harmonic_ir`| ``A / ((c**2 - x**2)**2 + (s x)**2)``    | scale                    |
| `asym_ir`    | ``A * exp(-z**2 / 2) * expit(k (x - c))`` | twice the value at c    |
| `cauchy_dispersion`| ``a + b / x**2 + c / x**4``, 0 at x <= 0 | —                 |

`asym_ir` uses scipy's `expit` without core's cap of the logistic exponent at 50; the two
differ by at most ``exp(-50)`` times the amplitude.

The eight core peak kinds of `tests.oracle.peak_shapes` (Pearson VII and its split form,
Moffat, Student's t, log-normal, split Gaussian, skewed and exponentially modified Gaussian) are
evaluated there, with their own table.

`ScipyEngine.solve_image` is the second implementation of the `ImageSolver` port: a sum of 2-D
Gaussians ``A * exp(-((x - r) / a)**2 / 2 - ((y - c) / b)**2 / 2)`` with a formula of its own.

The oracle runs to its own tight stopping rule whatever the request says (`ORACLE_TOLERANCE`,
`ORACLE_MAX_EVALUATIONS`): its job is to reach the optimum, not to mimic another solver's
budget. The covariance follows core's convention: ``inv(J_w^T J_w)`` (absolute) when the data
carry sigma, times ``s**2 = RSS / dof`` (scaled) when they do not.
"""

from collections.abc import Callable, Mapping, Sequence
from importlib.metadata import version
from typing import assert_never

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict
from scipy import stats
from scipy.optimize import least_squares
from scipy.special import erfc, expit, wofz, xlogy
from tests.oracle.peak_shapes import CORE_PEAKS, CorePeak, core_peak_columns, core_peak_value

from spectrafit.fitting import EngineInfo, EngineOutcome, FitData, FitRequest, FittedParameter
from spectrafit.fitting.engine import PEAK_PARAMETERS, ImageOutcome, ImageProblem, PeakShape
from spectrafit.model.components import (
    ArctanStep,
    AsymmetricBand,
    BreitWignerFano,
    CauchyDispersion,
    ConstantBackground,
    DoniachSunjicPeak,
    DoubleExponentialDecay,
    ErfcStep,
    ExpOverLinear,
    FanoResonance,
    FitModel,
    GaussianPeak,
    GeneralisedLogistic,
    HarmonicOscillatorBand,
    KwwDecay,
    LinearBackground,
    LorentzianPeak,
    Mgh09Rational,
    ParameterSpec,
    PowerLawBackground,
    PowerSaturation,
    PseudoVoigtPeak,
    QuadraticBackground,
    RationalCubic,
    SaturatingExponential,
    TanhStep,
    TaucEdge,
    TrueVoigtPeak,
    component_parameters,
    parameter_specs,
    qualified,
)
from spectrafit.project.uncertainty import Covariance

type Vector = npt.NDArray[np.float64]
type Matrix = npt.NDArray[np.float64]

#: xtol, ftol and gtol of the oracle; tight on purpose (scipy accepts values below eps).
ORACLE_TOLERANCE = 1e-15
#: Function-evaluation budget of the oracle.
ORACLE_MAX_EVALUATIONS = 20_000
#: Largest χ² decrease by an oracle polish for which an endpoint counts as stationary.
STATIONARY_DECREASE = 1e-3


def gaussian(x: Vector, amplitude: float, center: float, sigma: float) -> Vector:
    """Return the Gaussian ``A * exp(-z**2 / 2)`` with ``z = (x - c) / s``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Peak height.
        center (float): Peak position.
        sigma (float): Standard deviation.

    Returns:
        Vector: The line shape at x.
    """
    z = (x - center) / sigma
    return amplitude * np.exp(-0.5 * z * z)


def lorentzian(x: Vector, amplitude: float, center: float, sigma: float) -> Vector:
    """Return the Lorentzian ``A / (1 + z**2)`` with ``z = (x - c) / s``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Peak height.
        center (float): Peak position.
        sigma (float): Half width at half maximum.

    Returns:
        Vector: The line shape at x.
    """
    z = (x - center) / sigma
    return amplitude / (1.0 + z * z)


def linear(x: Vector, slope: float, intercept: float) -> Vector:
    """Return ``slope * x + intercept``.

    Args:
        x (Vector): Abscissa.
        slope (float): Slope.
        intercept (float): Value at x = 0.

    Returns:
        Vector: The line at x.
    """
    return slope * x + intercept


def arctan_step(x: Vector, amplitude: float, center: float, sigma: float) -> Vector:
    """Return the step ``A * (1/2 + arctan(z) / pi)`` with ``z = (x - c) / s``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Height of the step.
        center (float): Position of the half-height point.
        sigma (float): Half width at half maximum of the derivative.

    Returns:
        Vector: The step at x.
    """
    return amplitude * (0.5 + np.arctan((x - center) / sigma) / np.pi)


def quadratic(x: Vector, amplitude: float, center: float, offset: float) -> Vector:
    """Return the parabola ``A * (x - c)**2 + offset``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Curvature.
        center (float): Position of the vertex.
        offset (float): Value at the vertex.

    Returns:
        Vector: The parabola at x.
    """
    return amplitude * (x - center) ** 2 + offset


def erfc_step(x: Vector, amplitude: float, center: float, sigma: float) -> Vector:
    """Return the falling step ``A/2 * erfc(u)`` with ``u = (x - c) / (s sqrt 2)``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Height of the step below the centre.
        center (float): Position of the half-height point.
        sigma (float): Standard deviation of the Gaussian derivative.

    Returns:
        Vector: The step at x.
    """
    return 0.5 * amplitude * erfc((x - center) / (sigma * np.sqrt(2.0)))


def pseudo_voigt(
    x: Vector, amplitude: float, center: float, sigma: float, fraction: float
) -> Vector:
    """Return ``A * (f / (1 + z**2) + (1 - f) * exp(-z**2 / 2))`` with ``z = (x - c) / s``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Peak height.
        center (float): Peak position.
        sigma (float): Gaussian SD and Lorentzian HWHM.
        fraction (float): Lorentzian fraction.

    Returns:
        Vector: The line shape at x.
    """
    z = (x - center) / sigma
    return amplitude * (fraction / (1.0 + z * z) + (1.0 - fraction) * np.exp(-0.5 * z * z))


def _faddeeva(
    x: Vector, center: float, sigma: float, gamma: float
) -> tuple[Vector, complex, float]:
    """Return ``w(z)``, ``w(z0)`` and ``1 / (s sqrt 2)`` of the Voigt profile.

    Args:
        x (Vector): Abscissa.
        center (float): Peak position.
        sigma (float): Gaussian standard deviation.
        gamma (float): Lorentzian half width at half maximum.

    Returns:
        tuple[Vector, complex, float]: ``w`` at ``z``, ``w`` at ``z0`` and the scale.
    """
    inv = 1.0 / (sigma * np.sqrt(2.0))
    return wofz(((x - center) + 1j * gamma) * inv), complex(wofz(1j * gamma * inv)), inv


def true_voigt(x: Vector, amplitude: float, center: float, sigma: float, gamma: float) -> Vector:
    """Return ``A * Re w(z) / Re w(z0)`` with ``z = ((x - c) + i g) / (s sqrt 2)``, ``z0 = z(c)``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Peak height.
        center (float): Peak position.
        sigma (float): Gaussian standard deviation.
        gamma (float): Lorentzian half width at half maximum.

    Returns:
        Vector: The line shape at x.
    """
    w, w0, _ = _faddeeva(x, center, sigma, gamma)
    return amplitude * w.real / w0.real


def _erfc_step_columns(
    x: Vector, amplitude: float, center: float, sigma: float
) -> tuple[Vector, Vector, Vector]:
    """Return d/dA, d/dc, d/ds of the erfc step.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Height of the step.
        center (float): Position of the half-height point.
        sigma (float): Standard deviation of the Gaussian derivative.

    Returns:
        tuple[Vector, Vector, Vector]: The three Jacobian columns.
    """
    u = (x - center) / (sigma * np.sqrt(2.0))
    g = amplitude * np.exp(-u * u) / (sigma * np.sqrt(2.0 * np.pi))
    return 0.5 * erfc(u), g, g * u * np.sqrt(2.0)


def _pseudo_voigt_columns(
    x: Vector, amplitude: float, center: float, sigma: float, fraction: float
) -> tuple[Vector, Vector, Vector, Vector]:
    """Return d/dA, d/dc, d/ds, d/df of the pseudo-Voigt.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Peak height.
        center (float): Peak position.
        sigma (float): Gaussian SD and Lorentzian HWHM.
        fraction (float): Lorentzian fraction.

    Returns:
        tuple[Vector, Vector, Vector, Vector]: The four Jacobian columns.
    """
    z = (x - center) / sigma
    q = 1.0 / (1.0 + z * z)
    e = np.exp(-0.5 * z * z)
    shape = fraction * q + (1.0 - fraction) * e
    dshape_dz = -2.0 * fraction * z * q * q - (1.0 - fraction) * z * e
    return (
        shape,
        -amplitude * dshape_dz / sigma,
        -amplitude * dshape_dz * z / sigma,
        amplitude * (q - e),
    )


def _true_voigt_columns(
    x: Vector, amplitude: float, center: float, sigma: float, gamma: float
) -> tuple[Vector, Vector, Vector, Vector]:
    """Return d/dA, d/dc, d/ds, d/dg of the true Voigt, from ``w'(z) = -2 z w(z) + 2i / sqrt(pi)``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Peak height.
        center (float): Peak position.
        sigma (float): Gaussian standard deviation.
        gamma (float): Lorentzian half width at half maximum.

    Returns:
        tuple[Vector, Vector, Vector, Vector]: The four Jacobian columns.
    """
    w, w0, inv = _faddeeva(x, center, sigma, gamma)
    z = ((x - center) + 1j * gamma) * inv
    z0 = 1j * gamma * inv
    dw = -2.0 * z * w + 2j / np.sqrt(np.pi)
    dw0 = -2.0 * z0 * w0 + 2j / np.sqrt(np.pi)
    peak = w0.real
    shape = w.real / peak
    d_center = -inv * dw.real / peak
    d_gamma = (inv * (1j * dw).real - shape * inv * (1j * dw0).real) / peak
    d_sigma = (-(z * dw).real / sigma + shape * (z0 * dw0).real / sigma) / peak
    return shape, amplitude * d_center, amplitude * d_sigma, amplitude * d_gamma


def _gaussian_columns(
    x: Vector, amplitude: float, center: float, sigma: float
) -> tuple[Vector, Vector, Vector]:
    """Return d/dA, d/dc, d/ds of the Gaussian.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Peak height.
        center (float): Peak position.
        sigma (float): Standard deviation.

    Returns:
        tuple[Vector, Vector, Vector]: The three Jacobian columns.
    """
    z = (x - center) / sigma
    e = np.exp(-0.5 * z * z)
    return e, amplitude * e * z / sigma, amplitude * e * z * z / sigma


def _lorentzian_columns(
    x: Vector, amplitude: float, center: float, sigma: float
) -> tuple[Vector, Vector, Vector]:
    """Return d/dA, d/dc, d/ds of the Lorentzian.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Peak height.
        center (float): Peak position.
        sigma (float): Half width at half maximum.

    Returns:
        tuple[Vector, Vector, Vector]: The three Jacobian columns.
    """
    z = (x - center) / sigma
    q = 1.0 / (1.0 + z * z)
    return q, 2.0 * amplitude * z * q * q / sigma, 2.0 * amplitude * z * z * q * q / sigma


def _arctan_step_columns(
    x: Vector, amplitude: float, center: float, sigma: float
) -> tuple[Vector, Vector, Vector]:
    """Return d/dA, d/dc, d/ds of the arctangent step.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Height of the step.
        center (float): Position of the half-height point.
        sigma (float): Half width at half maximum of the derivative.

    Returns:
        tuple[Vector, Vector, Vector]: The three Jacobian columns.
    """
    z = (x - center) / sigma
    q = 1.0 / (1.0 + z * z)
    return (
        0.5 + np.arctan(z) / np.pi,
        -amplitude * q / (np.pi * sigma),
        -amplitude * z * q / (np.pi * sigma),
    )


def _quadratic_columns(x: Vector, amplitude: float, center: float) -> tuple[Vector, Vector, Vector]:
    """Return d/dA, d/dc, d/doffset of the parabola.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Curvature.
        center (float): Position of the vertex.

    Returns:
        tuple[Vector, Vector, Vector]: The three Jacobian columns.
    """
    d = x - center
    return d * d, -2.0 * amplitude * d, np.ones_like(x)


type DecayKind = DoubleExponentialDecay | KwwDecay | ExpOverLinear | PowerLawBackground
"""The decay and power-law kinds, evaluated by `_decay_value` and `_decay_columns`."""


def _double_exponential_columns(
    x: Vector, a1: float, lam1: float, a2: float, lam2: float
) -> tuple[Vector, Vector, Vector, Vector]:
    """Return the value and d/dA1, d/dlam1, d/dA2, d/dlam2 of the double exponential.

    Args:
        x (Vector): Abscissa.
        a1 (float): First amplitude.
        lam1 (float): First rate.
        a2 (float): Second amplitude.
        lam2 (float): Second rate.

    Returns:
        tuple[Vector, Vector, Vector, Vector]: The four Jacobian columns.
    """
    e1 = np.exp(-lam1 * x)
    e2 = np.exp(-lam2 * x)
    return e1, -a1 * x * e1, e2, -a2 * x * e2


def _kww_columns(
    x: Vector, amplitude: float, tau: float, beta: float
) -> tuple[Vector, Vector, Vector]:
    """Return d/dA, d/dtau, d/dbeta of ``A exp(-u**beta)``, ``u = x / tau``; 0 for x < 0.

    ``d/dbeta = -A e u**beta ln u`` uses ``xlogy`` so that it is 0, not NaN, at ``u = 0``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Value at 0.
        tau (float): Relaxation time.
        beta (float): Stretching exponent.

    Returns:
        tuple[Vector, Vector, Vector]: The three Jacobian columns.
    """
    inside = x >= 0.0
    u = np.where(inside, x, 0.0) / tau
    ub = u**beta
    e = np.where(inside, np.exp(-ub), 0.0)
    return (
        e,
        amplitude * e * beta * ub / tau,
        -amplitude * e * xlogy(ub, u),
    )


def _exp_over_linear_columns(
    x: Vector, rate: float, lin_const: float, lin_slope: float
) -> tuple[Vector, Vector, Vector]:
    """Return d/drate, d/dlin_const, d/dlin_slope of ``exp(-r x) / (c + s x)``.

    Args:
        x (Vector): Abscissa.
        rate (float): Rate.
        lin_const (float): Constant term of the denominator.
        lin_slope (float): Slope of the denominator.

    Returns:
        tuple[Vector, Vector, Vector]: The three Jacobian columns.
    """
    value = np.exp(-rate * x) / (lin_const + lin_slope * x)
    over = value / (lin_const + lin_slope * x)
    return -x * value, -over, -x * over


def _power_law_columns(
    x: Vector, amplitude: float, offset: float, shape: float
) -> tuple[Vector, Vector, Vector]:
    """Return d/dA, d/doffset, d/dshape of ``A u**p``, ``u = offset + x``, ``p = -1 / shape``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Scale.
        offset (float): Shift of the origin.
        shape (float): Inverse of the negated exponent.

    Returns:
        tuple[Vector, Vector, Vector]: The three Jacobian columns.
    """
    u = offset + x
    power = u ** (-1.0 / shape)
    return power, -amplitude * power / (shape * u), amplitude * power * np.log(u) / shape**2


def _decay_value(component: DecayKind, x: Vector, values: Mapping[str, float]) -> Vector:
    """Evaluate a decay or power-law component.

    Args:
        component (DecayKind): The component.
        x (Vector): Abscissa.
        values (Mapping[str, float]): Values by qualified name.

    Returns:
        Vector: The component at x.
    """
    arguments = _arguments(component, values)
    if isinstance(component, DoubleExponentialDecay):
        a1, lam1, a2, lam2 = arguments
        return a1 * np.exp(-lam1 * x) + a2 * np.exp(-lam2 * x)
    if isinstance(component, KwwDecay):
        amplitude, tau, beta = arguments
        return amplitude * _kww_columns(x, 1.0, tau, beta)[0]
    if isinstance(component, ExpOverLinear):
        rate, lin_const, lin_slope = arguments
        return np.exp(-rate * x) / (lin_const + lin_slope * x)
    amplitude, offset, shape = arguments
    return amplitude * (offset + x) ** (-1.0 / shape)


def _decay_columns(
    component: DecayKind, x: Vector, values: Mapping[str, float]
) -> dict[str, Vector]:
    """Return the analytic Jacobian columns of a decay or power-law component.

    Args:
        component (DecayKind): The component.
        x (Vector): Abscissa.
        values (Mapping[str, float]): Values by qualified name.

    Returns:
        dict[str, Vector]: d model / d parameter for each parameter of the component.
    """
    arguments = _arguments(component, values)
    if isinstance(component, DoubleExponentialDecay):
        columns: tuple[Vector, ...] = _double_exponential_columns(x, *arguments)
    elif isinstance(component, KwwDecay):
        columns = _kww_columns(x, *arguments)
    elif isinstance(component, ExpOverLinear):
        columns = _exp_over_linear_columns(x, *arguments)
    else:
        columns = _power_law_columns(x, *arguments)
    names = [qualified(component, name) for name, _ in component_parameters(component)]
    return dict(zip(names, columns, strict=True))


type NistKind = Mgh09Rational | RationalCubic | PowerSaturation | SaturatingExponential
"""The NIST StRD test functions of spectrafit-core."""


def mgh09_rational(
    x: Vector, amplitude: float, num_lin: float, den_lin: float, den_const: float
) -> Vector:
    """Return ``A (x**2 + n x) / (x**2 + d x + e)``, the MGH09 rational.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Scale.
        num_lin (float): Coefficient of x in the numerator.
        den_lin (float): Coefficient of x in the denominator.
        den_const (float): Constant of the denominator.

    Returns:
        Vector: The function at x.
    """
    return amplitude * x * (x + num_lin) / (x * (x + den_lin) + den_const)


def _mgh09_columns(
    x: Vector, amplitude: float, num_lin: float, den_lin: float, den_const: float
) -> tuple[Vector, Vector, Vector, Vector]:
    """Return d/dA, d/dn, d/dd, d/de of the MGH09 rational.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Scale.
        num_lin (float): Coefficient of x in the numerator.
        den_lin (float): Coefficient of x in the denominator.
        den_const (float): Constant of the denominator.

    Returns:
        tuple[Vector, Vector, Vector, Vector]: The four Jacobian columns.
    """
    numerator = x * (x + num_lin)
    denominator = x * (x + den_lin) + den_const
    ratio = numerator / denominator
    return (
        ratio,
        amplitude * x / denominator,
        -amplitude * ratio * x / denominator,
        -amplitude * ratio / denominator,
    )


def rational_cubic(x: Vector, *coefficients: float) -> Vector:
    """Return ``(a0 + a1 x + a2 x**2 + a3 x**3) / (1 + b1 x + b2 x**2 + b3 x**3)`` by Horner.

    Args:
        x (Vector): Abscissa.
        *coefficients (float): a0, a1, a2, a3, b1, b2, b3.

    Returns:
        Vector: The function at x.
    """
    a0, a1, a2, a3, b1, b2, b3 = coefficients
    return (a0 + x * (a1 + x * (a2 + x * a3))) / (1.0 + x * (b1 + x * (b2 + x * b3)))


def _rational_cubic_columns(x: Vector, *coefficients: float) -> tuple[Vector, ...]:
    """Return the seven Jacobian columns of the rational cubic, a0 to a3 then b1 to b3.

    Args:
        x (Vector): Abscissa.
        *coefficients (float): a0, a1, a2, a3, b1, b2, b3.

    Returns:
        tuple[Vector, ...]: ``x**k / D`` for the a's, ``-y x**k / D`` for the b's.
    """
    b1, b2, b3 = coefficients[4:]
    denominator = 1.0 + x * (b1 + x * (b2 + x * b3))
    value = rational_cubic(x, *coefficients)
    powers = [np.ones_like(x), x, x * x, x * x * x]
    return (
        *(power / denominator for power in powers),
        *(-value * power / denominator for power in powers[1:]),
    )


def power_saturation(x: Vector, amplitude: float, rate: float) -> Vector:
    """Return ``A (1 - (1 + r x / 2)**-2)``, the Misra1b curve.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Plateau.
        rate (float): Rate.

    Returns:
        Vector: The function at x.
    """
    return amplitude * (1.0 - (1.0 + 0.5 * rate * x) ** -2)


def _power_saturation_columns(x: Vector, amplitude: float, rate: float) -> tuple[Vector, Vector]:
    """Return d/dA and d/dr of the power saturation.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Plateau.
        rate (float): Rate.

    Returns:
        tuple[Vector, Vector]: ``1 - u**-2`` and ``A x u**-3``, ``u = 1 + r x / 2``.
    """
    u = 1.0 + 0.5 * rate * x
    return 1.0 - u**-2, amplitude * x * u**-3


def saturating_exponential(x: Vector, amplitude: float, rate: float) -> Vector:
    """Return ``A (1 - exp(-r x))`` as ``-A expm1(-r x)``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Plateau.
        rate (float): Rate.

    Returns:
        Vector: The function at x.
    """
    return -amplitude * np.expm1(-rate * x)


def _saturating_exponential_columns(
    x: Vector, amplitude: float, rate: float
) -> tuple[Vector, Vector]:
    """Return d/dA and d/dr of the saturating exponential.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Plateau.
        rate (float): Rate.

    Returns:
        tuple[Vector, Vector]: ``-expm1(-r x)`` and ``A x exp(-r x)``.
    """
    return -np.expm1(-rate * x), amplitude * x * np.exp(-rate * x)


def _nist_value(component: NistKind, x: Vector, values: Mapping[str, float]) -> Vector:
    """Evaluate one NIST StRD test function.

    Args:
        component (NistKind): The component.
        x (Vector): Abscissa.
        values (Mapping[str, float]): Values by qualified name.

    Returns:
        Vector: The component at x.
    """
    arguments = tuple(
        values[qualified(component, name)] for name, _ in component_parameters(component)
    )
    if isinstance(component, Mgh09Rational):
        return mgh09_rational(x, *arguments)
    if isinstance(component, RationalCubic):
        return rational_cubic(x, *arguments)
    if isinstance(component, PowerSaturation):
        return power_saturation(x, *arguments)
    return saturating_exponential(x, *arguments)


def _nist_columns(component: NistKind, x: Vector, values: Mapping[str, float]) -> dict[str, Vector]:
    """Return the analytic Jacobian columns of one NIST StRD test function.

    Args:
        component (NistKind): The component.
        x (Vector): Abscissa.
        values (Mapping[str, float]): Values by qualified name.

    Returns:
        dict[str, Vector]: d model / d parameter for each parameter of the component.
    """
    names = [qualified(component, name) for name, _ in component_parameters(component)]
    arguments = tuple(values[name] for name in names)
    if isinstance(component, Mgh09Rational):
        columns: tuple[Vector, ...] = _mgh09_columns(x, *arguments)
    elif isinstance(component, RationalCubic):
        columns = _rational_cubic_columns(x, *arguments)
    elif isinstance(component, PowerSaturation):
        columns = _power_saturation_columns(x, *arguments)
    else:
        columns = _saturating_exponential_columns(x, *arguments)
    return dict(zip(names, columns, strict=True))


def fano(x: Vector, amplitude: float, center: float, gamma: float, q: float) -> Vector:
    """Return the Fano resonance ``A * (q + e)**2 / (1 + e**2)`` with ``e = (x - c) / g``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Continuum level.
        center (float): Resonance position.
        gamma (float): Half width.
        q (float): Asymmetry.

    Returns:
        Vector: The line shape at x.
    """
    e = (x - center) / gamma
    return amplitude * (q + e) ** 2 / (1.0 + e * e)


def _fano_columns(
    x: Vector, amplitude: float, center: float, gamma: float, q: float
) -> tuple[Vector, Vector, Vector, Vector]:
    """Return d/dA, d/dc, d/dg, d/dq of the Fano resonance.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Continuum level.
        center (float): Resonance position.
        gamma (float): Half width.
        q (float): Asymmetry.

    Returns:
        tuple[Vector, Vector, Vector, Vector]: The four Jacobian columns.
    """
    e = (x - center) / gamma
    den = 1.0 + e * e
    d_shape = 2.0 * (q + e) * (1.0 - q * e) / (den * den)
    return (
        (q + e) ** 2 / den,
        -amplitude * d_shape / gamma,
        -amplitude * d_shape * e / gamma,
        2.0 * amplitude * (q + e) / den,
    )


def breit_wigner(x: Vector, amplitude: float, center: float, sigma: float, q: float) -> Vector:
    """Return the Breit-Wigner-Fano line, the Fano form with half width ``s / 2``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Continuum level.
        center (float): Resonance position.
        sigma (float): Full width.
        q (float): Asymmetry.

    Returns:
        Vector: The line shape at x.
    """
    return fano(x, amplitude, center, sigma / 2.0, q)


def _breit_wigner_columns(
    x: Vector, amplitude: float, center: float, sigma: float, q: float
) -> tuple[Vector, Vector, Vector, Vector]:
    """Return d/dA, d/dc, d/ds, d/dq of the Breit-Wigner-Fano line.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Continuum level.
        center (float): Resonance position.
        sigma (float): Full width.
        q (float): Asymmetry.

    Returns:
        tuple[Vector, Vector, Vector, Vector]: The four Jacobian columns.
    """
    da, dc, dg, dq = _fano_columns(x, amplitude, center, sigma / 2.0, q)
    return da, dc, dg / 2.0, dq


def doniach_sunjic(
    x: Vector, amplitude: float, center: float, sigma: float, gamma: float
) -> Vector:
    """Return ``A * Re(exp(i pi g / 2) * (1 - i u)**(g - 1))`` with ``u = (x - c) / s``.

    The complex power is the Doniach-Sunjic line: its modulus is ``(1 + u**2)**((g - 1) / 2)``
    and its phase ``(1 - g) arctan(u)``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Scale.
        center (float): Line position.
        sigma (float): Lifetime half width.
        gamma (float): Asymmetry index.

    Returns:
        Vector: The line shape at x.
    """
    u = (x - center) / sigma
    return amplitude * (np.exp(0.5j * np.pi * gamma) * (1.0 - 1j * u) ** (gamma - 1.0)).real


def _doniach_sunjic_columns(
    x: Vector, amplitude: float, center: float, sigma: float, gamma: float
) -> tuple[Vector, Vector, Vector, Vector]:
    """Return d/dA, d/dc, d/ds, d/dg of the Doniach-Sunjic line.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Scale.
        center (float): Line position.
        sigma (float): Lifetime half width.
        gamma (float): Asymmetry index.

    Returns:
        tuple[Vector, Vector, Vector, Vector]: The four Jacobian columns.
    """
    u = (x - center) / sigma
    phase = 0.5 * np.pi * gamma + (1.0 - gamma) * np.arctan(u)
    damping = (1.0 + u * u) ** (-(1.0 - gamma) / 2.0)
    d_u = -amplitude * (1.0 - gamma) * (np.sin(phase) + u * np.cos(phase)) * damping / (1.0 + u * u)
    d_gamma = (
        amplitude
        * damping
        * (-np.sin(phase) * (0.5 * np.pi - np.arctan(u)) + 0.5 * np.cos(phase) * np.log1p(u * u))
    )
    return np.cos(phase) * damping, -d_u / sigma, -d_u * u / sigma, d_gamma


def harmonic_ir(x: Vector, amplitude: float, center: float, sigma: float) -> Vector:
    """Return ``A * |1 / (c**2 - x**2 - i s x)|**2``, the damped oscillator band.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Scale.
        center (float): Resonance frequency.
        sigma (float): Damping rate.

    Returns:
        Vector: The band at x.
    """
    return amplitude * np.abs(1.0 / (center * center - x * x - 1j * sigma * x)) ** 2


def _harmonic_ir_columns(
    x: Vector, amplitude: float, center: float, sigma: float
) -> tuple[Vector, Vector, Vector]:
    """Return d/dA, d/dc, d/ds of the damped oscillator band.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Scale.
        center (float): Resonance frequency.
        sigma (float): Damping rate.

    Returns:
        tuple[Vector, Vector, Vector]: The three Jacobian columns.
    """
    detuning = center * center - x * x
    power = detuning * detuning + (sigma * x) ** 2
    return (
        1.0 / power,
        -4.0 * amplitude * center * detuning / (power * power),
        -2.0 * amplitude * sigma * x * x / (power * power),
    )


def asym_ir(x: Vector, amplitude: float, center: float, sigma: float, k: float) -> Vector:
    """Return ``A * sqrt(2 pi) s * norm.pdf(x, c, s) * expit(k (x - c))``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Gaussian scale.
        center (float): Band position.
        sigma (float): Gaussian standard deviation.
        k (float): Steepness of the logistic factor.

    Returns:
        Vector: The band at x.
    """
    density = stats.norm.pdf(x, center, sigma) * sigma * np.sqrt(2.0 * np.pi)
    return amplitude * density * expit(k * (x - center))


def _asym_ir_columns(
    x: Vector, amplitude: float, center: float, sigma: float, k: float
) -> tuple[Vector, Vector, Vector, Vector]:
    """Return d/dA, d/dc, d/ds, d/dk of the asymmetric band.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Gaussian scale.
        center (float): Band position.
        sigma (float): Gaussian standard deviation.
        k (float): Steepness of the logistic factor.

    Returns:
        tuple[Vector, Vector, Vector, Vector]: The four Jacobian columns.
    """
    d = x - center
    gauss = np.exp(-0.5 * d * d / (sigma * sigma))
    logistic = expit(k * d)
    shape = gauss * logistic
    return (
        shape,
        amplitude * shape * (d / (sigma * sigma) - k * (1.0 - logistic)),
        amplitude * shape * d * d / sigma**3,
        amplitude * shape * (1.0 - logistic) * d,
    )


def cauchy_dispersion(x: Vector, a: float, b: float, c: float) -> Vector:
    """Return ``a + b / x**2 + c / x**4`` as a polynomial in ``1 / x**2``; 0 at ``x <= 0``.

    Args:
        x (Vector): Wavelength.
        a (float): Constant term.
        b (float): Coefficient of ``x**-2``.
        c (float): Coefficient of ``x**-4``.

    Returns:
        Vector: The curve at x.
    """
    positive = x > 0.0
    inverse = np.divide(1.0, x * x, out=np.zeros_like(x), where=positive)
    return np.where(positive, np.polynomial.Polynomial([a, b, c])(inverse), 0.0)


def _cauchy_columns(x: Vector) -> tuple[Vector, Vector, Vector]:
    """Return d/da, d/db, d/dc of the Cauchy curve: ``1, x**-2, x**-4``, 0 at ``x <= 0``.

    Args:
        x (Vector): Wavelength.

    Returns:
        tuple[Vector, Vector, Vector]: The three Jacobian columns.
    """
    positive = x > 0.0
    inverse = np.divide(1.0, x * x, out=np.zeros_like(x), where=positive)
    return positive.astype(np.float64), inverse, inverse * inverse


type Resonance = (
    FanoResonance
    | BreitWignerFano
    | DoniachSunjicPeak
    | HarmonicOscillatorBand
    | AsymmetricBand
    | CauchyDispersion
)
"""The kinds of the resonance and infrared slice, dispatched by `_resonance_value`."""


def _resonance_value(component: Resonance, x: Vector, values: Mapping[str, float]) -> Vector:
    """Evaluate a component of the resonance and infrared slice.

    Args:
        component (Resonance): The component.
        x (Vector): Abscissa.
        values (Mapping[str, float]): Values by qualified name.

    Returns:
        Vector: The component at x.
    """
    arguments = _arguments(component, values)
    match component:
        case FanoResonance():
            return fano(x, *arguments)
        case BreitWignerFano():
            return breit_wigner(x, *arguments)
        case DoniachSunjicPeak():
            return doniach_sunjic(x, *arguments)
        case HarmonicOscillatorBand():
            return harmonic_ir(x, *arguments)
        case AsymmetricBand():
            return asym_ir(x, *arguments)
        case CauchyDispersion():
            return cauchy_dispersion(x, *arguments)
        case _:
            assert_never(component)


def _resonance_columns(
    component: Resonance, x: Vector, values: Mapping[str, float]
) -> dict[str, Vector]:
    """Return the analytic Jacobian columns of a component of the resonance and infrared slice.

    Args:
        component (Resonance): The component.
        x (Vector): Abscissa.
        values (Mapping[str, float]): Values by qualified name.

    Returns:
        dict[str, Vector]: d model / d parameter for each parameter of the component.
    """
    arguments = _arguments(component, values)
    match component:
        case FanoResonance():
            columns: tuple[Vector, ...] = _fano_columns(x, *arguments)
        case BreitWignerFano():
            columns = _breit_wigner_columns(x, *arguments)
        case DoniachSunjicPeak():
            columns = _doniach_sunjic_columns(x, *arguments)
        case HarmonicOscillatorBand():
            columns = _harmonic_ir_columns(x, *arguments)
        case AsymmetricBand():
            columns = _asym_ir_columns(x, *arguments)
        case CauchyDispersion():
            columns = _cauchy_columns(x)
        case _:
            assert_never(component)
    names = [qualified(component, name) for name, _ in component_parameters(component)]
    return dict(zip(names, columns, strict=True))


type Shape = (
    GaussianPeak
    | LorentzianPeak
    | ArctanStep
    | LinearBackground
    | ConstantBackground
    | QuadraticBackground
    | ErfcStep
    | PseudoVoigtPeak
    | TrueVoigtPeak
    | TanhStep
    | GeneralisedLogistic
    | TaucEdge
    | DecayKind
    | CorePeak
    | NistKind
    | Resonance
)


type NewKind = (
    ErfcStep
    | PseudoVoigtPeak
    | TrueVoigtPeak
    | TanhStep
    | GeneralisedLogistic
    | TaucEdge
    | CorePeak
)
"""The kinds evaluated from their parameters in declaration order, besides `DecayKind`."""

_CORE_KINDS: tuple[type[NewKind | DecayKind | NistKind | Resonance], ...] = (
    ErfcStep,
    PseudoVoigtPeak,
    TrueVoigtPeak,
    TanhStep,
    GeneralisedLogistic,
    TaucEdge,
    *CORE_PEAKS,
    DoubleExponentialDecay,
    KwwDecay,
    ExpOverLinear,
    PowerLawBackground,
    Mgh09Rational,
    RationalCubic,
    PowerSaturation,
    SaturatingExponential,
    FanoResonance,
    BreitWignerFano,
    DoniachSunjicPeak,
    HarmonicOscillatorBand,
    AsymmetricBand,
    CauchyDispersion,
)
"""The classes of `NewKind`, `DecayKind`, `NistKind` and `Resonance`, for ``isinstance``: the
kinds `_core_kind_value` evaluates."""


def _arguments(
    component: NewKind | DecayKind | NistKind | Resonance, values: Mapping[str, float]
) -> tuple[float, ...]:
    """Return the values of a component's parameters in declaration order.

    Args:
        component (NewKind | DecayKind | NistKind | Resonance): The component.
        values (Mapping[str, float]): Values by qualified name.

    Returns:
        tuple[float, ...]: One value per parameter.
    """
    return tuple(values[qualified(component, name)] for name, _ in component_parameters(component))


def _new_kind_value(component: NewKind, x: Vector, values: Mapping[str, float]) -> Vector:
    """Evaluate an erfc step, a pseudo-Voigt, a true Voigt, an `EdgeKind` or a core peak.

    Args:
        component (NewKind): The component.
        x (Vector): Abscissa.
        values (Mapping[str, float]): Values by qualified name.

    Returns:
        Vector: The component at x.
    """
    if isinstance(component, TanhStep | GeneralisedLogistic | TaucEdge):
        return _edge_kind_value(component, x, values)
    if isinstance(component, ErfcStep):
        return erfc_step(x, *_arguments(component, values))
    if isinstance(component, PseudoVoigtPeak):
        return pseudo_voigt(x, *_arguments(component, values))
    if isinstance(component, TrueVoigtPeak):
        return true_voigt(x, *_arguments(component, values))
    return core_peak_value(component, x, values)


def _new_kind_columns(
    component: NewKind, x: Vector, values: Mapping[str, float]
) -> dict[str, Vector]:
    """Return the analytic Jacobian columns of a `NewKind` component.

    Args:
        component (NewKind): The component.
        x (Vector): Abscissa.
        values (Mapping[str, float]): Values by qualified name.

    Returns:
        dict[str, Vector]: d model / d parameter for each parameter of the component.
    """
    if isinstance(component, TanhStep | GeneralisedLogistic | TaucEdge):
        return _edge_kind_columns(component, x, values)
    if isinstance(component, ErfcStep):
        columns: tuple[Vector, ...] = _erfc_step_columns(x, *_arguments(component, values))
    elif isinstance(component, PseudoVoigtPeak):
        columns = _pseudo_voigt_columns(x, *_arguments(component, values))
    elif isinstance(component, TrueVoigtPeak):
        columns = _true_voigt_columns(x, *_arguments(component, values))
    else:
        return core_peak_columns(component, x, values)
    names = [qualified(component, name) for name, _ in component_parameters(component)]
    return dict(zip(names, columns, strict=True))


type EdgeKind = TanhStep | GeneralisedLogistic | TaucEdge
"""The edge kinds of the tanh, generalised logistic and Tauc block."""


def tanh_step(x: Vector, amplitude: float, center: float, sigma: float) -> Vector:
    """Return the rising step ``A/2 * (1 + tanh((x - c) / s))``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Height of the step above the centre.
        center (float): Position of the half-height point.
        sigma (float): Width.

    Returns:
        Vector: The step at x.
    """
    return 0.5 * amplitude * (1.0 + np.tanh((x - center) / sigma))


def generalised_logistic(
    x: Vector, amplitude: float, shift: float, rate: float, shape: float
) -> Vector:
    """Return the Richards curve ``A * (1 + exp(shift - rate x))**(-1/shape)``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Upper plateau.
        shift (float): Offset of the exponent.
        rate (float): Rate of the exponent.
        shape (float): Richards exponent, not 0.

    Returns:
        Vector: The curve at x.
    """
    return amplitude * (1.0 + np.exp(shift - rate * x)) ** (-1.0 / shape)


def _excess(x: Vector, e_gap: float) -> tuple[Vector, Vector]:
    """Return the mask above the gap and the excess with 1 put in below it.

    The 1 keeps a fractional power and a logarithm finite where the mask discards the value.

    Args:
        x (Vector): Abscissa.
        e_gap (float): The gap.

    Returns:
        tuple[Vector, Vector]: The mask as 0 or 1, and the safe excess.
    """
    above = x > e_gap
    return above.astype(np.float64), np.where(above, x - e_gap, 1.0)


def tauc(x: Vector, amplitude: float, e_gap: float, exponent: float) -> Vector:
    """Return the Tauc edge ``A * (x - e)**p`` above the gap and 0 at or below it.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Value one axis unit above the gap.
        e_gap (float): The gap.
        exponent (float): The Tauc power.

    Returns:
        Vector: The edge at x.
    """
    mask, excess = _excess(x, e_gap)
    return mask * amplitude * excess**exponent


def _tanh_step_columns(
    x: Vector, amplitude: float, center: float, sigma: float
) -> tuple[Vector, Vector, Vector]:
    """Return d/dA, d/dc, d/ds of the tanh step, from ``tanh' = sech**2``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Height of the step.
        center (float): Position of the half-height point.
        sigma (float): Width.

    Returns:
        tuple[Vector, Vector, Vector]: The three Jacobian columns.
    """
    z = (x - center) / sigma
    sech2 = 1.0 / np.cosh(z) ** 2
    return (
        0.5 * (1.0 + np.tanh(z)),
        -0.5 * amplitude * sech2 / sigma,
        -0.5 * amplitude * z * sech2 / sigma,
    )


def _generalised_logistic_columns(
    x: Vector, amplitude: float, shift: float, rate: float, shape: float
) -> tuple[Vector, Vector, Vector, Vector]:
    """Return d/dA, d/dshift, d/drate, d/dshape of the Richards curve.

    With ``u = exp(shift - rate x)``, ``s = 1 + u`` and ``q = s**(-1/shape)``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Upper plateau.
        shift (float): Offset of the exponent.
        rate (float): Rate of the exponent.
        shape (float): Richards exponent, not 0.

    Returns:
        tuple[Vector, Vector, Vector, Vector]: The four Jacobian columns.
    """
    u = np.exp(shift - rate * x)
    s = 1.0 + u
    q = s ** (-1.0 / shape)
    d_shift = -amplitude * q * u / (shape * s)
    return q, d_shift, -d_shift * x, amplitude * q * np.log(s) / shape**2


def _tauc_columns(
    x: Vector, amplitude: float, e_gap: float, exponent: float
) -> tuple[Vector, Vector, Vector]:
    """Return d/dA, d/de, d/dp of the Tauc edge; every column is 0 at and below the gap.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Value one axis unit above the gap.
        e_gap (float): The gap.
        exponent (float): The Tauc power.

    Returns:
        tuple[Vector, Vector, Vector]: The three Jacobian columns.
    """
    mask, excess = _excess(x, e_gap)
    power = mask * excess**exponent
    return (
        power,
        -mask * amplitude * exponent * excess ** (exponent - 1.0),
        amplitude * power * np.log(excess),
    )


def _edge_kind_value(component: EdgeKind, x: Vector, values: Mapping[str, float]) -> Vector:
    """Evaluate a tanh step, a generalised logistic or a Tauc edge.

    Args:
        component (EdgeKind): The component.
        x (Vector): Abscissa.
        values (Mapping[str, float]): Values by qualified name.

    Returns:
        Vector: The component at x.
    """
    arguments = _arguments(component, values)
    if isinstance(component, TanhStep):
        return tanh_step(x, *arguments)
    if isinstance(component, GeneralisedLogistic):
        return generalised_logistic(x, *arguments)
    return tauc(x, *arguments)


def _edge_kind_columns(
    component: EdgeKind, x: Vector, values: Mapping[str, float]
) -> dict[str, Vector]:
    """Return the analytic Jacobian columns of a tanh step, a generalised logistic or a Tauc edge.

    Args:
        component (EdgeKind): The component.
        x (Vector): Abscissa.
        values (Mapping[str, float]): Values by qualified name.

    Returns:
        dict[str, Vector]: d model / d parameter for each parameter of the component.
    """
    arguments = _arguments(component, values)
    if isinstance(component, TanhStep):
        columns: tuple[Vector, ...] = _tanh_step_columns(x, *arguments)
    elif isinstance(component, GeneralisedLogistic):
        columns = _generalised_logistic_columns(x, *arguments)
    else:
        columns = _tauc_columns(x, *arguments)
    names = [qualified(component, name) for name, _ in component_parameters(component)]
    return dict(zip(names, columns, strict=True))


def _core_kind_value(
    component: NewKind | DecayKind | NistKind | Resonance,
    x: Vector,
    values: Mapping[str, float],
) -> Vector:
    """Evaluate a kind added after the first six: a `NewKind`, `DecayKind`, `NistKind`, `Resonance`.

    Args:
        component (NewKind | DecayKind | NistKind | Resonance): The component.
        x (Vector): Abscissa.
        values (Mapping[str, float]): Values by qualified name.

    Returns:
        Vector: The component at x.
    """
    if isinstance(
        component, DoubleExponentialDecay | KwwDecay | ExpOverLinear | PowerLawBackground
    ):
        return _decay_value(component, x, values)
    if isinstance(
        component, Mgh09Rational | RationalCubic | PowerSaturation | SaturatingExponential
    ):
        return _nist_value(component, x, values)
    if isinstance(
        component,
        FanoResonance
        | BreitWignerFano
        | DoniachSunjicPeak
        | HarmonicOscillatorBand
        | AsymmetricBand
        | CauchyDispersion,
    ):
        return _resonance_value(component, x, values)
    return _new_kind_value(component, x, values)


def _core_kind_columns(
    component: NewKind | DecayKind | NistKind | Resonance,
    x: Vector,
    values: Mapping[str, float],
) -> dict[str, Vector]:
    """Return the analytic Jacobian columns of a kind added after the first six.

    Args:
        component (NewKind | DecayKind | NistKind | Resonance): The component.
        x (Vector): Abscissa.
        values (Mapping[str, float]): Values by qualified name.

    Returns:
        dict[str, Vector]: d model / d parameter for each parameter of the component.
    """
    if isinstance(
        component, DoubleExponentialDecay | KwwDecay | ExpOverLinear | PowerLawBackground
    ):
        return _decay_columns(component, x, values)
    if isinstance(
        component, Mgh09Rational | RationalCubic | PowerSaturation | SaturatingExponential
    ):
        return _nist_columns(component, x, values)
    if isinstance(
        component,
        FanoResonance
        | BreitWignerFano
        | DoniachSunjicPeak
        | HarmonicOscillatorBand
        | AsymmetricBand
        | CauchyDispersion,
    ):
        return _resonance_columns(component, x, values)
    return _new_kind_columns(component, x, values)


def _component_value(component: Shape, x: Vector, values: Mapping[str, float]) -> Vector:
    """Evaluate one component.

    Args:
        component (Shape): The component.
        x (Vector): Abscissa.
        values (Mapping[str, float]): Values by qualified name.

    Returns:
        Vector: The component at x.
    """
    cid = component.id
    if isinstance(component, ConstantBackground):
        return np.full_like(x, values[f"{cid}.c"])
    if isinstance(component, LinearBackground):
        return linear(x, values[f"{cid}.slope"], values[f"{cid}.intercept"])
    if isinstance(component, QuadraticBackground):
        return quadratic(
            x,
            values[qualified(component, "amplitude")],
            values[qualified(component, "center")],
            values[qualified(component, "offset")],
        )
    if isinstance(component, ArctanStep):
        return arctan_step(
            x,
            values[qualified(component, "amplitude")],
            values[qualified(component, "center")],
            values[qualified(component, "sigma")],
        )
    if isinstance(component, _CORE_KINDS):
        return _core_kind_value(component, x, values)
    shape = gaussian if isinstance(component, GaussianPeak) else lorentzian
    return shape(x, values[f"{cid}.amplitude"], values[f"{cid}.center"], values[f"{cid}.sigma"])


def _component_columns(
    component: Shape, x: Vector, values: Mapping[str, float]
) -> dict[str, Vector]:
    """Return the analytic Jacobian columns of one component by qualified name.

    Args:
        component (Shape): The component.
        x (Vector): Abscissa.
        values (Mapping[str, float]): Values by qualified name.

    Returns:
        dict[str, Vector]: d model / d parameter for each parameter of the component.
    """
    cid = component.id
    if isinstance(component, ConstantBackground):
        return {f"{cid}.c": np.ones_like(x)}
    if isinstance(component, LinearBackground):
        return {f"{cid}.slope": x.copy(), f"{cid}.intercept": np.ones_like(x)}
    if isinstance(component, QuadraticBackground):
        qa, qc, qo = _quadratic_columns(
            x,
            values[qualified(component, "amplitude")],
            values[qualified(component, "center")],
        )
        return {
            qualified(component, "amplitude"): qa,
            qualified(component, "center"): qc,
            qualified(component, "offset"): qo,
        }
    if isinstance(component, ArctanStep):
        aa, ac, asg = _arctan_step_columns(
            x,
            values[qualified(component, "amplitude")],
            values[qualified(component, "center")],
            values[qualified(component, "sigma")],
        )
        return {
            qualified(component, "amplitude"): aa,
            qualified(component, "center"): ac,
            qualified(component, "sigma"): asg,
        }
    if isinstance(component, _CORE_KINDS):
        return _core_kind_columns(component, x, values)
    columns = _gaussian_columns if isinstance(component, GaussianPeak) else _lorentzian_columns
    da, dc, ds = columns(
        x, values[f"{cid}.amplitude"], values[f"{cid}.center"], values[f"{cid}.sigma"]
    )
    return {f"{cid}.amplitude": da, f"{cid}.center": dc, f"{cid}.sigma": ds}


def model_values(model: FitModel, x: Vector, values: Mapping[str, float]) -> Vector:
    """Return the summed model at x.

    Args:
        model (FitModel): The model.
        x (Vector): Abscissa.
        values (Mapping[str, float]): A value for every qualified parameter name.

    Returns:
        Vector: Sum of all components.
    """
    total = np.zeros_like(x)
    for component in model.components:
        total = total + _component_value(component, x, values)
    return total


def model_jacobian(
    model: FitModel, x: Vector, values: Mapping[str, float], names: Sequence[str]
) -> Matrix:
    """Return the analytic model Jacobian for the named parameters, one column each.

    Args:
        model (FitModel): The model.
        x (Vector): Abscissa.
        values (Mapping[str, float]): A value for every qualified parameter name.
        names (Sequence[str]): The parameters to differentiate by, in column order.

    Returns:
        Matrix: ``len(x)`` rows, ``len(names)`` columns.
    """
    columns: dict[str, Vector] = {}
    for component in model.components:
        columns.update(_component_columns(component, x, values))
    return np.column_stack([columns[name] for name in names])


def _weights(data: FitData) -> Vector:
    """Return ``1 / sigma``, or ones when the data carry no sigma.

    Args:
        data (FitData): The spectrum.

    Returns:
        Vector: One weight per point.
    """
    if data.sigma is None:
        return np.ones(len(data.x))
    return 1.0 / np.asarray(data.sigma, dtype=np.float64)


def _kept(data: FitData) -> npt.NDArray[np.bool_]:
    """Return True at the points the fit uses; the masked points are left out, not deleted.

    Args:
        data (FitData): The spectrum.

    Returns:
        npt.NDArray[np.bool_]: One flag per point.
    """
    kept = np.ones(len(data.x), dtype=np.bool_)
    kept[list(data.masked)] = False
    return kept


def _covariance(jac_w: Matrix, rss: float, dof: int, *, absolute: bool) -> Matrix | None:
    """Return ``inv(J_w^T J_w)``, scaled by ``RSS / dof`` unless absolute; None if singular.

    The inverse is symmetrised, ``(C + C^T) / 2``: an LU inverse of a badly scaled normal
    matrix (an area of 700 beside a rate of 0.4) leaves a rounding asymmetry that `Covariance`
    refuses.

    Args:
        jac_w (Matrix): Weighted Jacobian of the free parameters.
        rss (float): Weighted residual sum of squares.
        dof (int): Degrees of freedom.
        absolute (bool): Whether the data carried sigma.

    Returns:
        Matrix | None: The covariance, or None when it cannot be formed.
    """
    try:
        inverse = np.linalg.inv(jac_w.T @ jac_w)
    except np.linalg.LinAlgError:
        return None
    covariance = (inverse + inverse.T) / 2.0
    if not absolute:
        if dof <= 0:
            return None
        covariance = covariance * (rss / dof)
    if not np.all(np.isfinite(covariance)) or np.any(np.diag(covariance) < 0.0):
        return None
    return covariance


class ScipyEngine:
    """The scipy oracle engine; holds no state."""

    @property
    def info(self) -> EngineInfo:
        """Name and installed version of scipy.

        Returns:
            EngineInfo: ``scipy.optimize.least_squares`` and the scipy version.
        """
        return EngineInfo(name="scipy.optimize.least_squares", version=version("scipy"))

    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        """Evaluate the model with the numpy line shapes of this module.

        Args:
            model (FitModel): The model.
            data (FitData): The abscissa.
            values (Mapping[str, float]): A value for every qualified parameter name.

        Returns:
            Vector: The model at ``data.x``.
        """
        return model_values(model, np.asarray(data.x, dtype=np.float64), values)

    def solve(self, request: FitRequest) -> EngineOutcome:
        """Fit with `least_squares` (trf, bounds, ``x_scale="jac"``, analytic Jacobian).

        Args:
            request (FitRequest): Model, data and settings; the settings are not used.

        Returns:
            EngineOutcome: scipy's verdict, parameters in model order and covariance.
        """
        model, data = request.model, request.data
        specs = parameter_specs(model)
        free = [name for name, spec in specs if spec.vary]
        fixed = {name: spec.value for name, spec in specs if not spec.vary}
        kept = _kept(data)
        x = np.asarray(data.x, dtype=np.float64)[kept]
        y = np.asarray(data.y, dtype=np.float64)[kept]
        w = _weights(data)[kept]
        x0 = np.array([spec.value for _, spec in specs if spec.vary])
        lower = np.array([-np.inf if s.min is None else s.min for _, s in specs if s.vary])
        upper = np.array([np.inf if s.max is None else s.max for _, s in specs if s.vary])

        def values_of(theta: Vector) -> dict[str, float]:
            return {**fixed, **dict(zip(free, (float(t) for t in theta), strict=True))}

        def residual(theta: Vector) -> Vector:
            return (model_values(model, x, values_of(theta)) - y) * w

        def jacobian(theta: Vector) -> Matrix:
            return model_jacobian(model, x, values_of(theta), free) * w[:, None]

        fun: Callable[[Vector], Vector] = residual
        result = least_squares(
            fun,
            x0,
            jac=jacobian,
            bounds=(lower, upper),
            method="trf",
            x_scale="jac",
            xtol=ORACLE_TOLERANCE,
            ftol=ORACLE_TOLERANCE,
            gtol=ORACLE_TOLERANCE,
            max_nfev=ORACLE_MAX_EVALUATIONS,
        )
        theta = np.asarray(result.x, dtype=np.float64)
        values = values_of(theta)
        r = residual(theta)
        rss = float(r @ r)
        dof = int(kept.sum()) - len(free)
        covariance = _covariance(jacobian(theta), rss, dof, absolute=data.sigma is not None)
        stderr = (
            {} if covariance is None else dict(zip(free, np.sqrt(np.diag(covariance)), strict=True))
        )
        parameters = tuple(
            FittedParameter(
                name=name,
                value=values[name],
                engine_sigma=float(stderr[name]) if name in stderr else None,
                vary=spec.vary,
            )
            for name, spec in specs
        )
        return EngineOutcome(
            engine=self.info,
            success=bool(result.success),
            message=str(result.message),
            parameters=parameters,
            covariance=None
            if covariance is None
            else Covariance(
                names=tuple(free),
                matrix=tuple(tuple(float(v) for v in row) for row in covariance),
            ),
            rss=rss,
            dof=dof,
            n_iterations=int(result.njev),
            n_evaluations=int(result.nfev),
        )

    def solve_image(self, problem: ImageProblem) -> ImageOutcome:
        """Fit 2-D Gaussian peaks with `least_squares` (trf, widths above 0, analytic Jacobian).

        Args:
            problem (ImageProblem): Points, weights and start values.

        Returns:
            ImageOutcome: scipy's verdict, the peaks and the covariance for the given sigma.
        """
        x, y, w = problem.x, problem.y, 1.0 / problem.sigma
        x0 = np.array([value for peak in problem.peaks for value in peak.values()])
        lower = np.array([-np.inf, -np.inf, -np.inf, 0.0, 0.0] * len(problem.peaks))

        def residual(theta: Vector) -> Vector:
            return (_image_columns(x, y, theta)[0] - problem.values) * w

        def jacobian(theta: Vector) -> Matrix:
            return _image_columns(x, y, theta)[1] * w[:, None]

        fun: Callable[[Vector], Vector] = residual
        result = least_squares(
            fun,
            x0,
            jac=jacobian,
            bounds=(lower, np.inf),
            method="trf",
            x_scale="jac",
            xtol=ORACLE_TOLERANCE,
            ftol=ORACLE_TOLERANCE,
            gtol=ORACLE_TOLERANCE,
            max_nfev=ORACLE_MAX_EVALUATIONS,
        )
        theta = np.asarray(result.x, dtype=np.float64)
        r = residual(theta)
        dof = x.size - theta.size
        covariance = _covariance(jacobian(theta), float(r @ r), dof, absolute=True)
        shapes = theta.reshape(-1, len(PEAK_PARAMETERS)).tolist()
        return ImageOutcome(
            engine=self.info,
            success=bool(result.success),
            message=str(result.message),
            peaks=tuple(
                PeakShape(**dict(zip(PEAK_PARAMETERS, shape, strict=True))) for shape in shapes
            ),
            covariance=None
            if covariance is None
            else tuple(tuple(float(v) for v in row) for row in covariance),
        )


def _image_columns(x: Vector, y: Vector, theta: Vector) -> tuple[Vector, Matrix]:
    """Return a sum of 2-D Gaussians and its analytic Jacobian.

    Args:
        x (Vector): First coordinates.
        y (Vector): Second coordinates.
        theta (Vector): Height, two centres and two widths of each peak in turn.

    Returns:
        tuple[Vector, Matrix]: The sum, and one column per entry of ``theta``.
    """
    total, columns = np.zeros_like(x), []
    for height, row, column, across, along in theta.reshape(-1, len(PEAK_PARAMETERS)).tolist():
        u, v = (x - row) / across, (y - column) / along
        unit = np.exp(-(u**2 + v**2) / 2.0)
        total = total + height * unit
        bell = height * unit
        columns += [unit, bell * u / across, bell * v / along]
        columns += [bell * u**2 / across, bell * v**2 / along]
    return total, np.column_stack(columns)


def with_values(model: FitModel, values: Mapping[str, float]) -> FitModel:
    """Return the model with new start values; bounds and vary flags unchanged.

    Every new value is validated against its bounds, so an endpoint outside its box fails here.

    Args:
        model (FitModel): The model.
        values (Mapping[str, float]): New values by qualified name; missing names keep theirs.

    Returns:
        FitModel: The model with the new start values.
    """
    components: list[Shape] = []
    for component in model.components:
        update: dict[str, ParameterSpec] = {}
        for name, spec in component_parameters(component):
            qualified = f"{component.id}.{name}"
            if qualified in values:
                update[name] = ParameterSpec(
                    value=values[qualified], min=spec.min, max=spec.max, vary=spec.vary
                )
        components.append(component.model_copy(update=update))
    return FitModel(components=tuple(components))


class Polish(BaseModel):
    """A polish of an endpoint by the oracle.

    Attributes:
        chi2_start (float): χ² (or RSS without sigma) at the endpoint.
        chi2_end (float): χ² after the polish.
        decrease (float): ``chi2_start - chi2_end``.
        values (dict[str, float]): Polished values by qualified name.
        success (bool): scipy's verdict on the polish.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    chi2_start: float
    chi2_end: float
    decrease: float
    values: dict[str, float]
    success: bool


def polish(model: FitModel, data: FitData, values: Mapping[str, float]) -> Polish:
    """Polish an endpoint with the oracle and return the χ² decrease.

    An endpoint is called stationary in the engine tests when this decrease is at most
    `STATIONARY_DECREASE`; the endpoint's χ² is computed with the oracle's own line shapes.

    Args:
        model (FitModel): The model (bounds and vary flags are used).
        data (FitData): The spectrum.
        values (Mapping[str, float]): The endpoint to polish from.

    Returns:
        Polish: χ² before and after, the decrease and the polished values.
    """
    engine = ScipyEngine()
    start = with_values(model, values)
    kept = _kept(data)
    residual = ((np.asarray(data.y) - engine.evaluate(start, data, values)) * _weights(data))[kept]
    chi2_start = float(residual @ residual)
    outcome = engine.solve(FitRequest(model=start, data=data))
    return Polish(
        chi2_start=chi2_start,
        chi2_end=outcome.rss,
        decrease=chi2_start - outcome.rss,
        values={p.name: p.value for p in outcome.parameters},
        success=outcome.success,
    )
