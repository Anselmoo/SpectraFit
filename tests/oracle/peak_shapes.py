"""Oracle line shapes of the core peak kinds, with analytic Jacobians, in numpy.

The scipy oracle engine (`tests.oracle.engine_scipy`) evaluates these eight kinds here. Each
shape is written from its formula, independently of spectrafit-core; scipy supplies only
``erf``, ``erfc`` and ``erfcx``. Every Jacobian column is the closed-form derivative, checked
against central differences in `tests/test_peak_shapes_oracle.py`.

| kind              | model                                                       | amplitude |
|-------------------|-------------------------------------------------------------|-----------|
| `pearson7`        | ``A / (1 + z**2 (2**(1/m) - 1))**m``                        | height    |
| `split_pearson7`  | Pearson VII with ``(sigma_l, m_l)`` below c, else ``_r``    | height    |
| `moffat`          | ``A / (1 + z**2)**beta``                                    | height    |
| `students_t`      | ``A / (1 + z**2 / nu)**((nu + 1) / 2)``                     | height    |
| `log_normal`      | ``A exp(-ln(x / c)**2 / (2 s**2))`` for x > 0, else 0       | height    |
| `split_gaussian`  | Gaussian with ``sigma_l`` below c, else ``sigma_r``         | height    |
| `skewed_gaussian` | ``A exp(-z**2 / 2) (1 + erf(g z / sqrt 2))``                | value at c|
| `exp_gaussian`    | ``A g / 2 exp(g (c - x) + (g s)**2 / 2) erfc(u)``           | area      |

with ``z = (x - c) / s`` and ``u = (c + g s**2 - x) / (s sqrt 2)``.
"""

from collections.abc import Mapping
from typing import assert_never

import numpy as np
import numpy.typing as npt
from scipy.special import erf, erfc, erfcx

from spectrafit.model.components import (
    ExpGaussianPeak,
    LogNormalPeak,
    MoffatPeak,
    Pearson7Peak,
    SkewedGaussianPeak,
    SplitGaussianPeak,
    SplitPearson7Peak,
    StudentsTPeak,
    component_parameters,
    qualified,
)

type Vector = npt.NDArray[np.float64]
type Columns = tuple[Vector, ...]

type CorePeak = (
    Pearson7Peak
    | SplitPearson7Peak
    | MoffatPeak
    | StudentsTPeak
    | LogNormalPeak
    | SplitGaussianPeak
    | SkewedGaussianPeak
    | ExpGaussianPeak
)
"""The eight component classes this module evaluates."""

CORE_PEAKS: tuple[type[CorePeak], ...] = (
    Pearson7Peak,
    SplitPearson7Peak,
    MoffatPeak,
    StudentsTPeak,
    LogNormalPeak,
    SplitGaussianPeak,
    SkewedGaussianPeak,
    ExpGaussianPeak,
)
"""The classes of `CorePeak`, for ``isinstance``."""

_LN2 = np.log(2.0)
_SQRT2 = np.sqrt(2.0)
_TWO_OVER_SQRT_PI = 2.0 / np.sqrt(np.pi)


def pearson7(x: Vector, amplitude: float, center: float, sigma: float, m: float) -> Vector:
    """Return the Pearson VII ``A / (1 + z**2 (2**(1/m) - 1))**m``, ``z = (x - c) / sigma``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Height.
        center (float): Position.
        sigma (float): Half width at half maximum.
        m (float): Shape exponent.

    Returns:
        Vector: The line shape at x.
    """
    z = (x - center) / sigma
    return amplitude / (1.0 + z * z * (2.0 ** (1.0 / m) - 1.0)) ** m


def _pearson7_columns(
    x: Vector, amplitude: float, center: float, sigma: float, m: float
) -> Columns:
    """Return d/dA, d/dc, d/dsigma, d/dm of the Pearson VII.

    With ``k = 2**(1/m) - 1`` and ``B = 1 + k z**2``: ``f = A B**-m``,
    ``df/dz = -2 A m k z B**(-m-1)`` and ``d ln f / dm = -ln B + z**2 2**(1/m) ln 2 / (m B)``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Height.
        center (float): Position.
        sigma (float): Half width at half maximum.
        m (float): Shape exponent.

    Returns:
        Columns: The four Jacobian columns.
    """
    z = (x - center) / sigma
    power = 2.0 ** (1.0 / m)
    base = 1.0 + z * z * (power - 1.0)
    shape = base**-m
    slope = 2.0 * amplitude * m * (power - 1.0) * z * shape / base
    d_m = amplitude * shape * (-np.log(base) + z * z * power * _LN2 / (m * base))
    return shape, slope / sigma, slope * z / sigma, d_m


def split_pearson7(
    x: Vector,
    amplitude: float,
    center: float,
    left: tuple[float, float],
    right: tuple[float, float],
) -> Vector:
    """Return the Pearson VII of ``left`` below the centre and of ``right`` from it on.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Height.
        center (float): Position.
        left (tuple[float, float]): ``(sigma_l, m_l)``, the side below the centre.
        right (tuple[float, float]): ``(sigma_r, m_r)``, the side from the centre on.

    Returns:
        Vector: The line shape at x.
    """
    return np.where(
        x < center,
        pearson7(x, amplitude, center, *left),
        pearson7(x, amplitude, center, *right),
    )


def _split_pearson7_columns(
    x: Vector,
    amplitude: float,
    center: float,
    left: tuple[float, float],
    right: tuple[float, float],
) -> Columns:
    """Return d/dA, d/dc, d/dsigma_l, d/dsigma_r, d/dm_l, d/dm_r of the split Pearson VII.

    Each side is a Pearson VII; a side's own width and exponent have zero columns on the other.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Height.
        center (float): Position.
        left (tuple[float, float]): ``(sigma_l, m_l)``, the side below the centre.
        right (tuple[float, float]): ``(sigma_r, m_r)``, the side from the centre on.

    Returns:
        Columns: The six Jacobian columns.
    """
    below = x < center
    la, lc, ls, lm = _pearson7_columns(x, amplitude, center, *left)
    ra, rc, rs, rm = _pearson7_columns(x, amplitude, center, *right)
    zero = np.zeros_like(x)
    return (
        np.where(below, la, ra),
        np.where(below, lc, rc),
        np.where(below, ls, zero),
        np.where(below, zero, rs),
        np.where(below, lm, zero),
        np.where(below, zero, rm),
    )


def moffat(x: Vector, amplitude: float, center: float, sigma: float, beta: float) -> Vector:
    """Return the Moffat ``A / (1 + z**2)**beta``, ``z = (x - c) / sigma``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Height.
        center (float): Position.
        sigma (float): Width.
        beta (float): Wing exponent.

    Returns:
        Vector: The line shape at x.
    """
    z = (x - center) / sigma
    return amplitude / (1.0 + z * z) ** beta


def _moffat_columns(
    x: Vector, amplitude: float, center: float, sigma: float, beta: float
) -> Columns:
    """Return d/dA, d/dc, d/dsigma, d/dbeta of the Moffat.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Height.
        center (float): Position.
        sigma (float): Width.
        beta (float): Wing exponent.

    Returns:
        Columns: The four Jacobian columns.
    """
    z = (x - center) / sigma
    base = 1.0 + z * z
    shape = base**-beta
    slope = 2.0 * amplitude * beta * z * shape / base
    return shape, slope / sigma, slope * z / sigma, -amplitude * shape * np.log(base)


def students_t(x: Vector, amplitude: float, center: float, sigma: float, nu: float) -> Vector:
    """Return Student's t ``A / (1 + z**2 / nu)**((nu + 1) / 2)``, ``z = (x - c) / sigma``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Height.
        center (float): Position.
        sigma (float): Scale.
        nu (float): Degrees of freedom.

    Returns:
        Vector: The line shape at x.
    """
    z = (x - center) / sigma
    return amplitude / (1.0 + z * z / nu) ** ((nu + 1.0) / 2.0)


def _students_t_columns(
    x: Vector, amplitude: float, center: float, sigma: float, nu: float
) -> Columns:
    """Return d/dA, d/dc, d/dsigma, d/dnu of Student's t.

    With ``B = 1 + z**2 / nu`` and ``p = (nu + 1) / 2``:
    ``d ln f / dnu = -ln(B) / 2 + p z**2 / (nu**2 B)``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Height.
        center (float): Position.
        sigma (float): Scale.
        nu (float): Degrees of freedom.

    Returns:
        Columns: The four Jacobian columns.
    """
    z = (x - center) / sigma
    base = 1.0 + z * z / nu
    power = (nu + 1.0) / 2.0
    shape = base**-power
    slope = 2.0 * amplitude * power * z * shape / (nu * base)
    d_nu = amplitude * shape * (-0.5 * np.log(base) + power * z * z / (nu * nu * base))
    return shape, slope / sigma, slope * z / sigma, d_nu


def _log_ratio(x: Vector, center: float) -> tuple[Vector, Vector]:
    """Return ``ln(x / c)`` where ``x > 0`` (0 elsewhere) and the mask ``x > 0``.

    Args:
        x (Vector): Abscissa.
        center (float): Position of the maximum.

    Returns:
        tuple[Vector, Vector]: The log ratio and the mask as 0.0 or 1.0.
    """
    positive = x > 0.0
    safe = np.where(positive, x, center)
    return np.log(safe / center), positive.astype(np.float64)


def log_normal(x: Vector, amplitude: float, center: float, sigma: float) -> Vector:
    """Return the log-normal ``A exp(-ln(x / c)**2 / (2 sigma**2))`` for ``x > 0``, 0 elsewhere.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Height at the maximum.
        center (float): Position of the maximum.
        sigma (float): Width in ``ln x``.

    Returns:
        Vector: The line shape at x.
    """
    ratio, inside = _log_ratio(x, center)
    return amplitude * inside * np.exp(-ratio * ratio / (2.0 * sigma * sigma))


def _log_normal_columns(x: Vector, amplitude: float, center: float, sigma: float) -> Columns:
    """Return d/dA, d/dc, d/dsigma of the log-normal (all 0 at ``x <= 0``).

    Args:
        x (Vector): Abscissa.
        amplitude (float): Height at the maximum.
        center (float): Position of the maximum.
        sigma (float): Width in ``ln x``.

    Returns:
        Columns: The three Jacobian columns.
    """
    ratio, inside = _log_ratio(x, center)
    shape = inside * np.exp(-ratio * ratio / (2.0 * sigma * sigma))
    value = amplitude * shape
    return shape, value * ratio / (sigma * sigma * center), value * ratio * ratio / sigma**3


def split_gaussian(
    x: Vector, amplitude: float, center: float, sigma_l: float, sigma_r: float
) -> Vector:
    """Return the Gaussian of ``sigma_l`` below the centre and of ``sigma_r`` from it on.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Height.
        center (float): Position.
        sigma_l (float): Standard deviation below the centre.
        sigma_r (float): Standard deviation from the centre on.

    Returns:
        Vector: The line shape at x.
    """
    sigma = np.where(x < center, sigma_l, sigma_r)
    z = (x - center) / sigma
    return amplitude * np.exp(-0.5 * z * z)


def _split_gaussian_columns(
    x: Vector, amplitude: float, center: float, sigma_l: float, sigma_r: float
) -> Columns:
    """Return d/dA, d/dc, d/dsigma_l, d/dsigma_r of the split Gaussian.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Height.
        center (float): Position.
        sigma_l (float): Standard deviation below the centre.
        sigma_r (float): Standard deviation from the centre on.

    Returns:
        Columns: The four Jacobian columns.
    """
    left = x < center
    sigma = np.where(left, sigma_l, sigma_r)
    z = (x - center) / sigma
    shape = np.exp(-0.5 * z * z)
    d_sigma = amplitude * shape * z * z / sigma
    zero = np.zeros_like(x)
    return (
        shape,
        amplitude * shape * z / sigma,
        np.where(left, d_sigma, zero),
        np.where(left, zero, d_sigma),
    )


def skewed_gaussian(
    x: Vector, amplitude: float, center: float, sigma: float, gamma: float
) -> Vector:
    """Return ``A exp(-z**2 / 2) (1 + erf(gamma z / sqrt 2))``, ``z = (x - c) / sigma``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Value at the centre.
        center (float): Location.
        sigma (float): Scale.
        gamma (float): Skew.

    Returns:
        Vector: The line shape at x.
    """
    z = (x - center) / sigma
    return amplitude * np.exp(-0.5 * z * z) * (1.0 + erf(gamma * z / _SQRT2))


def _skewed_gaussian_columns(
    x: Vector, amplitude: float, center: float, sigma: float, gamma: float
) -> Columns:
    """Return d/dA, d/dc, d/dsigma, d/dgamma of the skewed Gaussian.

    With ``g = exp(-z**2 / 2)``, ``S = 1 + erf(gamma z / sqrt 2)`` and
    ``dS/dz = gamma sqrt(2 / pi) exp(-(gamma z)**2 / 2)``: ``df/dz = A g (S' - z S)``,
    ``df/dc = -df/dz / sigma``, ``df/dsigma = -z df/dz / sigma``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Value at the centre.
        center (float): Location.
        sigma (float): Scale.
        gamma (float): Skew.

    Returns:
        Columns: The four Jacobian columns.
    """
    z = (x - center) / sigma
    g = np.exp(-0.5 * z * z)
    skew = 1.0 + erf(gamma * z / _SQRT2)
    kernel = np.sqrt(2.0 / np.pi) * np.exp(-0.5 * (gamma * z) ** 2)
    d_z = amplitude * g * (gamma * kernel - z * skew)
    return g * skew, -d_z / sigma, -d_z * z / sigma, amplitude * g * kernel * z


def _emg_product(x: Vector, center: float, sigma: float, gamma: float) -> tuple[Vector, Vector]:
    """Return ``P = exp(e) erfc(u)`` and ``G = 2 / sqrt(pi) exp(-(x - c)**2 / (2 sigma**2))``.

    ``e = gamma (c - x) + (gamma sigma)**2 / 2`` and ``u = (c + gamma sigma**2 - x) /
    (sigma sqrt 2)``; since ``e - u**2 = -(x - c)**2 / (2 sigma**2)``, ``P`` is computed as
    ``gauss * erfcx(u)`` where ``u >= 0`` (no overflow) and directly elsewhere, and
    ``G = 2 / sqrt(pi) exp(e - u**2)`` is the factor of ``dP = P de - G du``.

    Args:
        x (Vector): Abscissa.
        center (float): Mean of the Gaussian part.
        sigma (float): Its standard deviation.
        gamma (float): Tail rate.

    Returns:
        tuple[Vector, Vector]: ``P`` and ``G``.
    """
    exponent = gamma * (center - x) + 0.5 * (gamma * sigma) ** 2
    u = (center + gamma * sigma * sigma - x) / (sigma * _SQRT2)
    gauss = np.exp(-((x - center) ** 2) / (2.0 * sigma * sigma))
    direct = np.exp(np.minimum(exponent, 0.0)) * erfc(u)
    product = np.where(u >= 0.0, gauss * erfcx(np.maximum(u, 0.0)), direct)
    return product, _TWO_OVER_SQRT_PI * gauss


def exp_gaussian(x: Vector, amplitude: float, center: float, sigma: float, gamma: float) -> Vector:
    """Return the exponentially modified Gaussian of area ``A``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Area.
        center (float): Mean of the Gaussian part.
        sigma (float): Its standard deviation.
        gamma (float): Tail rate.

    Returns:
        Vector: The line shape at x.
    """
    product, _ = _emg_product(x, center, sigma, gamma)
    return amplitude * 0.5 * gamma * product


def _exp_gaussian_columns(
    x: Vector, amplitude: float, center: float, sigma: float, gamma: float
) -> Columns:
    """Return d/dA, d/dc, d/dsigma, d/dgamma of the exponentially modified Gaussian.

    ``f = A gamma / 2 P`` with ``dP/dt = P de/dt - G du/dt`` (see `_emg_product`):
    ``de/dc = gamma``, ``de/dsigma = gamma**2 sigma``, ``de/dgamma = c - x + gamma sigma**2``;
    ``du/dc = 1 / (sigma sqrt 2)``, ``du/dsigma = gamma / sqrt 2 - (c - x) / (sigma**2 sqrt 2)``,
    ``du/dgamma = sigma / sqrt 2``.

    Args:
        x (Vector): Abscissa.
        amplitude (float): Area.
        center (float): Mean of the Gaussian part.
        sigma (float): Its standard deviation.
        gamma (float): Tail rate.

    Returns:
        Columns: The four Jacobian columns.
    """
    product, g = _emg_product(x, center, sigma, gamma)
    scale = amplitude * 0.5 * gamma
    d_center = scale * (product * gamma - g / (sigma * _SQRT2))
    du_sigma = gamma / _SQRT2 - (center - x) / (sigma * sigma * _SQRT2)
    d_sigma = scale * (product * gamma * gamma * sigma - g * du_sigma)
    de_gamma = center - x + gamma * sigma * sigma
    d_gamma = amplitude * 0.5 * product + scale * (product * de_gamma - g * sigma / _SQRT2)
    return 0.5 * gamma * product, d_center, d_sigma, d_gamma


def _arguments(component: CorePeak, values: Mapping[str, float]) -> tuple[float, ...]:
    """Return the values of a component's parameters in declaration order.

    Args:
        component (CorePeak): The component.
        values (Mapping[str, float]): Values by qualified name.

    Returns:
        tuple[float, ...]: One value per parameter.
    """
    return tuple(values[qualified(component, name)] for name, _ in component_parameters(component))


def _sides(a: tuple[float, ...]) -> tuple[tuple[float, float], tuple[float, float]]:
    """Split the four side parameters of a split Pearson VII into the two sides.

    Args:
        a (tuple[float, ...]): ``(A, c, sigma_l, sigma_r, m_l, m_r)``.

    Returns:
        tuple[tuple[float, float], tuple[float, float]]: ``(sigma_l, m_l)`` and
            ``(sigma_r, m_r)``.
    """
    return (a[2], a[4]), (a[3], a[5])


def core_peak_value(component: CorePeak, x: Vector, values: Mapping[str, float]) -> Vector:
    """Evaluate one of the eight peaks.

    Args:
        component (CorePeak): The component.
        x (Vector): Abscissa.
        values (Mapping[str, float]): Values by qualified name.

    Returns:
        Vector: The component at x.
    """
    a = _arguments(component, values)
    match component:
        case Pearson7Peak():
            value = pearson7(x, *a)
        case SplitPearson7Peak():
            value = split_pearson7(x, a[0], a[1], *_sides(a))
        case MoffatPeak():
            value = moffat(x, *a)
        case StudentsTPeak():
            value = students_t(x, *a)
        case LogNormalPeak():
            value = log_normal(x, *a)
        case SplitGaussianPeak():
            value = split_gaussian(x, *a)
        case SkewedGaussianPeak():
            value = skewed_gaussian(x, *a)
        case ExpGaussianPeak():
            value = exp_gaussian(x, *a)
        case _:
            assert_never(component)
    return value


def _columns(component: CorePeak, x: Vector, a: tuple[float, ...]) -> Columns:
    """Return the Jacobian columns of one of the eight peaks in parameter order.

    Args:
        component (CorePeak): The component.
        x (Vector): Abscissa.
        a (tuple[float, ...]): Its parameter values in declaration order.

    Returns:
        Columns: One column per parameter.
    """
    match component:
        case Pearson7Peak():
            columns = _pearson7_columns(x, *a)
        case SplitPearson7Peak():
            columns = _split_pearson7_columns(x, a[0], a[1], *_sides(a))
        case MoffatPeak():
            columns = _moffat_columns(x, *a)
        case StudentsTPeak():
            columns = _students_t_columns(x, *a)
        case LogNormalPeak():
            columns = _log_normal_columns(x, *a)
        case SplitGaussianPeak():
            columns = _split_gaussian_columns(x, *a)
        case SkewedGaussianPeak():
            columns = _skewed_gaussian_columns(x, *a)
        case ExpGaussianPeak():
            columns = _exp_gaussian_columns(x, *a)
        case _:
            assert_never(component)
    return columns


def core_peak_columns(
    component: CorePeak, x: Vector, values: Mapping[str, float]
) -> dict[str, Vector]:
    """Return the analytic Jacobian columns of one of the eight peaks by qualified name.

    Args:
        component (CorePeak): The component.
        x (Vector): Abscissa.
        values (Mapping[str, float]): Values by qualified name.

    Returns:
        dict[str, Vector]: d model / d parameter for each parameter of the component.
    """
    names = [qualified(component, name) for name, _ in component_parameters(component)]
    columns = _columns(component, x, _arguments(component, values))
    return dict(zip(names, columns, strict=True))
