r"""NumPy references of core kernels that no SpectraFit component builds.

Each function evaluates one kernel of spectrafit-core in float64 with NumPy and `math` only, from
the formula core documents, by another numerical method where the formula leaves a choice. No
export calls them; the tests compare them with core.

**Exponential tails.** A decay of rate $k$ that starts with the height 1 at 0, convolved with a
Gaussian of area 1, is

$$ d(u) = \tfrac12 \, e^{k^2 \sigma^2 / 2 - k u}
   \operatorname{erfc} \frac{k \sigma - u / \sigma}{\sqrt 2} . $$

`exp_gaussian_left`, `exp_gaussian_step` and `irf_exp` are combinations of it. The exponential
alone overflows for a large $k \sigma$, so `gaussian_decay` works with the scaled function
$e^{z^2} \operatorname{erfc} z$, which `scaled_erfc` sums by the trapezoidal rule.

**Two decays.** `exp_conv_exp` and its integral are written with $(1 - e^{-t}) / t$, which has no
cancellation where the two rates meet.

**Sums of basis functions.** `chebyshev` and `poly2d` are summed by Clenshaw's recurrence
(C. W. Clenshaw, Math. Comp. 9, 118-120, 1955), `bspline` by de Boor's algorithm
on the coefficients, and `reference` in the Hermite basis.
"""

import math
from typing import Final

import numpy as np
import numpy.typing as npt
from numpy.polynomial import chebyshev

from spectrafit.report.longhand.references import FADDEEVA_NODES, Vector

FUNCTION_KINDS: Final[tuple[str, ...]] = (
    "exp_gaussian_left",
    "exp_gaussian_step",
    "irf_exp",
    "exp_conv_exp",
    "exp_conv_exp_step",
    "sinusoid",
    "pci_approx",
    "chebyshev",
    "bspline",
    "reference",
)
"""The kernels on one axis whose reference is a function of this module, ``<kind>_reference``."""

POLY2D_ORDERS: Final[tuple[tuple[int, int], ...]] = (
    (0, 0),
    (1, 0),
    (0, 1),
    (2, 0),
    (1, 1),
    (0, 2),
    (3, 0),
    (2, 1),
    (1, 2),
    (0, 3),
)
"""The orders $(i, j)$ in $x$ and $y$ of core's coefficients ``c_<i>_<j>`` of ``poly2d``."""

SPLINE_DEGREE: Final[int] = 3
"""The degree of the B-splines of ``bspline``."""


def scaled_erfc(z: Vector) -> Vector:
    r"""Evaluate $e^{z^2} \operatorname{erfc} z$ for $z \ge 0$ with NumPy.

    It is $\operatorname{Re} w(i z)$, so the rule of `faddeeva_real` holds at $x = 0$, with the
    step $h = \sqrt{\pi / n}$ and the nodes $t_k = (k + 1/2) h$:

    $$ e^{z^2} \operatorname{erfc} z \approx \frac{2 h z}{\pi} \sum_{k \ge 0}
       \frac{e^{-t_k^2}}{t_k^2 + z^2}
       + \left[ z < \frac{\pi}{h} \right] \frac{2 e^{z^2}}{1 + e^{2 \pi z / h}} . $$

    Every term is positive.

    Args:
        z (Vector): The arguments, 0 or positive and below about 1e150, one axis.

    Returns:
        Vector: One value per argument, 1 at 0.
    """
    step = math.sqrt(math.pi / FADDEEVA_NODES)
    nodes = (np.arange(FADDEEVA_NODES + 1) + 0.5) * step
    terms = np.exp(-nodes * nodes) / (nodes * nodes + (z * z)[:, np.newaxis])
    total = np.sum(terms, axis=1) * (2.0 * step / math.pi) * z
    limit = math.pi / step
    inside = np.minimum(z, limit)
    pole = 2.0 * np.exp(inside * inside) / (1.0 + np.exp(2.0 * math.pi * inside / step))
    return total + np.where(z < limit, pole, 0.0)


def gaussian_decay(u: Vector, *, sigma: float, rate: float) -> Vector:
    r"""Evaluate a decay of height 1 that starts at 0, convolved with a Gaussian of area 1.

    With $v = u / \sigma$, $a = k \sigma$ and $z = (a - v) / \sqrt 2$ the closed form is

    $$ d = \tfrac12 e^{-v^2 / 2} \, S(z), \quad S(z) = e^{z^2} \operatorname{erfc} z , $$

    and $S(z) = 2 e^{z^2} - S(-z)$ for $z < 0$, where $e^{-v^2/2} e^{z^2} = e^{a (a / 2 - v)}$. So
    no factor overflows for a decay, and the difference keeps more than half of its first term.

    Args:
        u (Vector): The times from the start of the decay.
        sigma (float): $\sigma$, the standard deviation; its sign has no effect. At 0 the value is
            the bare decay, 0 before 0 and 1 at 0.
        rate (float): $k$, the rate; at 0 the value is the normal distribution function.

    Returns:
        Vector: One value per time.
    """
    width = abs(sigma)
    if width == 0.0:
        return np.where(u < 0.0, 0.0, np.exp(-rate * np.maximum(u, 0.0)))
    offset = u / width
    ratio = rate * width
    z = (ratio - offset) / math.sqrt(2.0)
    scaled = 0.5 * np.exp(-0.5 * offset * offset) * scaled_erfc(np.abs(z))
    behind = z < 0.0
    decay = np.exp(np.where(behind, ratio * (0.5 * ratio - offset), 0.0))
    return np.where(behind, decay - scaled, scaled)


def exp_gaussian_left_reference(
    x: Vector, *, amplitude: float, center: float, sigma: float, gamma: float
) -> Vector:
    r"""Evaluate core's ``exp_gaussian_left``, a Gaussian with an exponential tail to low $x$.

    $$ f(x) = A \frac{\gamma}{2} \, e^{\gamma (x - c) + \gamma^2 \sigma^2 / 2}
       \operatorname{erfc} \frac{x - c + \gamma \sigma^2}{\sigma \sqrt 2}
       = A \gamma \, d(c - x) $$

    with $d$ of `gaussian_decay`; the mirror image of ``exp_gaussian`` at $c$.

    Args:
        x (Vector): The axis.
        amplitude (float): $A$, the area.
        center (float): $c$, the centre of the Gaussian.
        sigma (float): $\sigma$, its standard deviation, not 0.
        gamma (float): $\gamma$, the rate of the tail, above 0.

    Returns:
        Vector: The line shape at ``x``.
    """
    return amplitude * gamma * gaussian_decay(center - x, sigma=sigma, rate=gamma)


def exp_gaussian_step_reference(
    x: Vector, *, amplitude: float, center: float, sigma: float, gamma: float
) -> Vector:
    r"""Evaluate core's ``exp_gaussian_step``, the integral of ``exp_gaussian`` from $-\infty$.

    The peak $h$ of area 1 solves $h' = \gamma (N - h)$ with the Gaussian $N$, so its integral is

    $$ f(x) = A \left[ \Phi\left(\frac{x - c}{\sigma}\right) - d(x - c) \right] , $$

    with the normal distribution function $\Phi$ and $d$ of `gaussian_decay`, both at most 1. Where
    they cancel, the error stays about 1e-16 of the height $A$.

    Args:
        x (Vector): The axis.
        amplitude (float): $A$, the height of the step.
        center (float): $c$, the centre of the Gaussian.
        sigma (float): $\sigma$, its standard deviation, not 0.
        gamma (float): $\gamma$, the rate of the approach to the height, above 0.

    Returns:
        Vector: The step at ``x``.
    """
    offset = x - center
    normal = gaussian_decay(offset, sigma=sigma, rate=0.0)
    return amplitude * (normal - gaussian_decay(offset, sigma=sigma, rate=gamma))


def irf_exp_reference(
    x: Vector, *, amplitude: float, center: float, sigma: float, tau: float
) -> Vector:
    r"""Evaluate core's ``irf_exp``, a decay behind a Gaussian instrument response.

    $$ f(x) = \frac{A}{2} \, e^{\sigma^2 / (2 \tau^2) - (x - c) / \tau}
       \operatorname{erfc} \frac{\sigma / \tau - (x - c) / \sigma}{\sqrt 2} = A \, d(x - c) $$

    with $d$ of `gaussian_decay` at the rate $1 / \tau$.

    Args:
        x (Vector): The axis.
        amplitude (float): $A$, the height of the decay at its start, before the convolution.
        center (float): $c$, time zero.
        sigma (float): $\sigma$, the standard deviation of the response; 0 for the bare decay.
        tau (float): $\tau$, the lifetime, above 0.

    Returns:
        Vector: The decay at ``x``.
    """
    return amplitude * gaussian_decay(x - center, sigma=sigma, rate=1.0 / tau)


def _mean_decay(t: Vector) -> Vector:
    r"""Evaluate $\int_0^1 e^{-t s} ds = (1 - e^{-t}) / t$, which is 1 at 0.

    Args:
        t (Vector): The arguments, 0 or positive.

    Returns:
        Vector: One value per argument.
    """
    above = t > 0.0
    return np.where(above, -np.expm1(-t) / np.where(above, t, 1.0), 1.0)


def exp_conv_exp_reference(
    x: Vector, *, amplitude: float, center: float, lam1: float, lam2: float
) -> Vector:
    r"""Evaluate core's ``exp_conv_exp``, two decays convolved with each other.

    For $u = x - c \ge 0$, else 0, with $\lambda_1 \le \lambda_2$ (their order has no effect) and
    $m(t) = (1 - e^{-t}) / t$,

    $$ f(x) = A \frac{\lambda_1 \lambda_2}{\lambda_2 - \lambda_1}
       \left( e^{-\lambda_1 u} - e^{-\lambda_2 u} \right)
       = A \lambda_1 \lambda_2 \, u \, e^{-\lambda_1 u} \, m((\lambda_2 - \lambda_1) u) . $$

    The second form holds for equal rates too.

    Args:
        x (Vector): The axis.
        amplitude (float): $A$, the area for two positive rates.
        center (float): $c$, the onset.
        lam1 (float): One rate; below 0 the curve grows.
        lam2 (float): The other rate.

    Returns:
        Vector: The peak at ``x``.
    """
    slow, fast = sorted((lam1, lam2))
    u = np.maximum(x - center, 0.0)
    return amplitude * slow * fast * u * np.exp(-slow * u) * _mean_decay((fast - slow) * u)


def exp_conv_exp_step_reference(
    x: Vector, *, amplitude: float, center: float, lam1: float, lam2: float
) -> Vector:
    r"""Evaluate core's ``exp_conv_exp_step``, the integral of ``exp_conv_exp`` from its onset.

    With the symbols of `exp_conv_exp_reference`, for $u \ge 0$, else 0,

    $$ f(x) = A \left[ 1 - \frac{\lambda_2 e^{-\lambda_1 u} - \lambda_1 e^{-\lambda_2 u}}
       {\lambda_2 - \lambda_1} \right]
       = A \left[ (1 - e^{-\lambda_1 u})
       - \lambda_1 u \, e^{-\lambda_1 u} \, m((\lambda_2 - \lambda_1) u) \right] . $$

    Args:
        x (Vector): The axis.
        amplitude (float): $A$, the height for two positive rates.
        center (float): $c$, the onset.
        lam1 (float): One rate; below 0 the curve grows.
        lam2 (float): The other rate.

    Returns:
        Vector: The step at ``x``.
    """
    slow, fast = sorted((lam1, lam2))
    u = np.maximum(x - center, 0.0)
    second = slow * u * np.exp(-slow * u) * _mean_decay((fast - slow) * u)
    return amplitude * (-np.expm1(-slow * u) - second)


def sinusoid_reference(x: Vector, *, amplitude: float, omega: float, phase: float) -> Vector:
    r"""Evaluate core's ``sinusoid``, $f(x) = A \sin(\omega x + \varphi)$.

    Next to a zero the value is as uncertain as the rounding of the argument, so the argument is
    formed as it is written.

    Args:
        x (Vector): The axis.
        amplitude (float): $A$.
        omega (float): $\omega$, in radians per unit of $x$.
        phase (float): $\varphi$, in radians.

    Returns:
        Vector: The wave at ``x``.
    """
    return amplitude * np.sin(omega * x + phase)


def pci_approx_reference(
    x: Vector, *, amplitude: float, center: float, sigma: float, asymmetry: float
) -> Vector:
    r"""Evaluate core's ``pci_approx``, a Lorentzian after post-collision interaction.

    $$ f(x) = \frac{A}{\sigma} \, \frac{S}{\sinh \pi S} \, \frac{e^{2 S \arctan u}}{1 + u^2},
       \quad u = \frac{x - c}{\sigma}, \quad
       \frac{S}{\sinh \pi S} = \frac{2 |S| e^{-\pi |S|}}{1 - e^{-2 \pi |S|}} . $$

    The two exponents are added before the exponential, so a large $S$ does not overflow. At
    $S = 0$ the factor is $1 / \pi$ and the line a Lorentzian of area $A$ (M. Yu. Kuchiev and
    S. A. Sheinerman, Sov. Phys. Usp. 32, 569-587, 1989).

    Args:
        x (Vector): The axis.
        amplitude (float): $A$, the area.
        center (float): $c$, the position of the undisturbed level.
        sigma (float): $\sigma$, the half width at half maximum at $S = 0$, not 0.
        asymmetry (float): $S$; a positive one moves the line to high $x$.

    Returns:
        Vector: The line shape at ``x``.
    """
    width = abs(sigma)
    u = (x - center) / width
    size = 2.0 * abs(asymmetry)
    factor = 1.0 / math.pi if size == 0.0 else -size / math.expm1(-math.pi * size)
    turned = np.exp(2.0 * asymmetry * np.arctan(u) - 0.5 * math.pi * size)
    return amplitude / width * factor * turned / (1.0 + u * u)


def gaussian2d_corr_reference(
    points: Vector,
    *,
    amplitude: float,
    centers: tuple[float, float],
    sigmas: tuple[float, float],
    rho: float,
) -> Vector:
    r"""Evaluate core's ``gaussian2d_corr``, a Gaussian with a tilted ellipse as its contour.

    With $a = (x - c_x) / \sigma_x$ and $b = (y - c_y) / \sigma_y$ the exponent is written in the
    sum and the difference of the two, its principal axes, where both terms are positive:

    $$ f = A \exp\left( -\frac{a^2 - 2 \rho a b + b^2}{2 (1 - \rho^2)} \right)
       = A \exp\left( -\frac{(a + b)^2}{4 (1 + \rho)} - \frac{(a - b)^2}{4 (1 - \rho)} \right) . $$

    Args:
        points (Vector): Shape ``(N, 2)``, the columns ``x`` and ``y``.
        amplitude (float): $A$, the height.
        centers (tuple[float, float]): $c_x$ and $c_y$.
        sigmas (tuple[float, float]): $\sigma_x$ and $\sigma_y$, not 0; core takes their sizes.
        rho (float): $\rho$, the correlation, above -1 and below 1.

    Returns:
        Vector: ``N`` values; NaN for a correlation outside its domain, as in core.
    """
    if not -1.0 < rho < 1.0:
        return np.full(len(points), np.nan)
    a = (points[:, 0] - centers[0]) / abs(sigmas[0])
    b = (points[:, 1] - centers[1]) / abs(sigmas[1])
    along = (a + b) * (a + b) / (4.0 * (1.0 + rho))
    across = (a - b) * (a - b) / (4.0 * (1.0 - rho))
    return amplitude * np.exp(-along - across)


def _on_domain(x: Vector, domain: tuple[float, float]) -> Vector:
    r"""Map a domain to $[-1, 1]$: $u = ((x - l) - (h - x)) / (h - l)$.

    The two distances have hardly any rounding error on the domain. $2 x - l - h$ would lose the
    digits by which the domain is narrower than its distance from 0.

    Args:
        x (Vector): The positions.
        domain (tuple[float, float]): The ends $l < h$.

    Returns:
        Vector: One value per position.
    """
    low, high = domain
    return ((x - low) - (high - x)) / (high - low)


def chebyshev_reference(
    x: Vector, *, coefficients: tuple[float, ...], domain: tuple[float, float]
) -> Vector:
    r"""Evaluate core's ``chebyshev``, $f(x) = \sum_k c_k T_k(u)$, by Clenshaw's recurrence.

    $u$ runs from -1 to 1 on the domain; outside it the polynomial goes on.

    Args:
        x (Vector): The axis.
        coefficients (tuple[float, ...]): $c_k$, core's ``c<k>``, at least one.
        domain (tuple[float, float]): Core's ``x_min`` and ``x_max``.

    Returns:
        Vector: The series at ``x``.
    """
    return np.asarray(chebyshev.chebval(_on_domain(x, domain), coefficients), dtype=np.float64)


def poly2d_reference(
    points: Vector,
    *,
    coefficients: tuple[float, ...],
    domain_x: tuple[float, float],
    domain_y: tuple[float, float],
) -> Vector:
    r"""Evaluate core's ``poly2d``, $\sum_{i + j \le 3} c_{ij} T_i(u) T_j(v)$, by Clenshaw.

    $u$ and $v$ run from -1 to 1 along the sides of the rectangle; outside it the polynomial goes
    on.

    Args:
        points (Vector): Shape ``(N, 2)``, the columns ``x`` and ``y``.
        coefficients (tuple[float, ...]): The ten $c_{ij}$ in the order of `POLY2D_ORDERS`.
        domain_x (tuple[float, float]): Core's ``x_min`` and ``x_max``.
        domain_y (tuple[float, float]): Core's ``y_min`` and ``y_max``.

    Returns:
        Vector: ``N`` values.
    """
    table = np.zeros((4, 4))
    for (i, j), value in zip(POLY2D_ORDERS, coefficients, strict=True):
        table[i, j] = value
    u, v = _on_domain(points[:, 0], domain_x), _on_domain(points[:, 1], domain_y)
    return np.asarray(chebyshev.chebval2d(u, v, table), dtype=np.float64)


def _piece(joints: Vector, x: Vector) -> npt.NDArray[np.int64]:
    """Return which piece of a piecewise curve holds each position.

    Args:
        joints (Vector): The ends of the pieces in ascending order, at least two.
        x (Vector): The positions; one on a joint belongs to the piece above it, one outside to the
            first or the last piece.

    Returns:
        npt.NDArray[np.int64]: One number per position, 0 for the first piece.
    """
    return np.sum(x[:, np.newaxis] >= joints[1:-1], axis=1, dtype=np.int64)


def bspline_reference(
    x: Vector, *, coefficients: tuple[float, ...], knots: tuple[float, ...]
) -> Vector:
    r"""Evaluate core's ``bspline``, a cubic spline $\sum_i c_i B_i(x)$, by de Boor's algorithm.

    The first and the last knot count four times. In the interval $t_k \le x < t_{k+1}$ the
    four coefficients $d_j = c_{k - 3 + j}$ are combined three times,

    $$ d_j \leftarrow (1 - \alpha) d_{j-1} + \alpha d_j, \quad
       \alpha = \frac{x - t_{k-3+j}}{t_{k+1+j-r} - t_{k-3+j}}, \quad r = 1, 2, 3 , $$

    and $d_3$ is the value (C. de Boor, J. Approx. Theory 6(1), 50-62, 1972). Outside the knots
    the cubic of the first or last interval goes on.

    Args:
        x (Vector): The axis.
        coefficients (tuple[float, ...]): $c_i$, two more than there are knots.
        knots (tuple[float, ...]): The increasing knots, at least two.

    Returns:
        Vector: The spline at ``x``.

    Raises:
        ValueError: The numbers of coefficients and knots do not belong together.
    """
    if len(coefficients) != len(knots) + SPLINE_DEGREE - 1:
        problem = "a cubic spline has two coefficients more than knots"
        raise ValueError(problem)
    inner = np.asarray(knots, dtype=np.float64)
    ends = (np.repeat(inner[:1], SPLINE_DEGREE), np.repeat(inner[-1:], SPLINE_DEGREE))
    full = np.concatenate([ends[0], inner, ends[1]])
    first = _piece(inner, x)
    values = np.asarray(coefficients, dtype=np.float64)
    parts = [values[first + j] for j in range(SPLINE_DEGREE + 1)]
    for level in range(1, SPLINE_DEGREE + 1):
        for j in range(SPLINE_DEGREE, level - 1, -1):
            low = full[first + j]
            high = full[first + SPLINE_DEGREE + 1 + j - level]
            weight = (x - low) / (high - low)
            parts[j] = (1.0 - weight) * parts[j - 1] + weight * parts[j]
    return parts[SPLINE_DEGREE]


def _end_slope(steps: Vector, chords: Vector) -> float:
    """Return the slope at an end of a table: that of the parabola through its three points, cut.

    It is 0 where the parabola turns against the first interval, and at most three times the
    slope of that interval where the second one turns, so the curve keeps the shape of the points
    (C. Moler, Numerical Computing with MATLAB, SIAM, 2004, section 3.6, the rule of
    ``scipy.interpolate.PchipInterpolator``).

    Args:
        steps (Vector): The lengths of the intervals, the one at the end first.
        chords (Vector): Their slopes in the same order.

    Returns:
        float: The slope at the end.
    """
    near, far = float(chords[0]), float(chords[1])
    step, after = float(steps[0]), float(steps[1])
    slope = ((2.0 * step + after) * near - step * far) / (step + after)
    if np.sign(slope) != np.sign(near):
        return 0.0
    if np.sign(near) != np.sign(far) and abs(slope) > 3.0 * abs(near):
        return 3.0 * near
    return slope


def _table_slopes(steps: Vector, chords: Vector) -> Vector:
    r"""Return the slope of the interpolant of Fritsch and Butland at every point of a table.

    Between two intervals of the lengths $h_0, h_1$ and the slopes $s_0, s_1$ it is the weighted
    harmonic mean $1 / (w / s_0 + (1 - w) / s_1)$ with $w = (h_0 + 2 h_1) / (3 (h_0 + h_1))$, and 0
    unless both slopes have the same sign.

    Args:
        steps (Vector): The lengths of the intervals.
        chords (Vector): Their slopes.

    Returns:
        Vector: One slope per point, one more than there are intervals.
    """
    if len(chords) == 1:
        return np.repeat(chords, 2)
    same = np.sign(chords[:-1]) * np.sign(chords[1:]) > 0.0
    before, after = np.where(same, chords[:-1], 1.0), np.where(same, chords[1:], 1.0)
    weight = (steps[:-1] + 2.0 * steps[1:]) / (3.0 * (steps[:-1] + steps[1:]))
    inner = np.where(same, 1.0 / (weight / before + (1.0 - weight) / after), 0.0)
    first, last = _end_slope(steps, chords), _end_slope(steps[::-1], chords[::-1])
    return np.concatenate([[first], inner, [last]])


def reference_reference(
    x: Vector, *, amplitude: float, shift: float, table: tuple[tuple[float, float], ...]
) -> Vector:
    r"""Evaluate core's ``reference``, a curve known at points, scaled and moved: $A R(x - \delta)$.

    $R$ is the monotone piecewise cubic of F. N. Fritsch and J. Butland (SIAM J. Sci. Stat. Comput.
    5(2), 300-304, 1984) with the slopes $m_k$ of `_table_slopes`, here in the Hermite basis: with
    $h = x_{k+1} - x_k$, $s = (x - \delta - x_k) / h$ and $q = 1 - s$,

    $$ R = y_k q^2 (1 + 2 s) + y_{k+1} s^2 (3 - 2 s) + h s q (m_k q - m_{k+1} s) . $$

    Outside the table the cubic of the first or last interval goes on. Core does so for a table with
    ``extrapolate`` and refuses such a point for any other.

    Args:
        x (Vector): The axis.
        amplitude (float): $A$.
        shift (float): $\delta$, how far the curve is moved to high $x$.
        table (tuple[tuple[float, float], ...]): The points $(x_k, y_k)$ by increasing position, at
            least two.

    Returns:
        Vector: The curve at ``x``.
    """
    positions, heights = np.asarray(table, dtype=np.float64).T
    steps = np.diff(positions)
    slopes = _table_slopes(steps, np.diff(heights) / steps)
    moved = x - shift
    k = _piece(positions, moved)
    s = (moved - positions[k]) / steps[k]
    q = 1.0 - s
    ends = heights[k] * q * q * (1.0 + 2.0 * s) + heights[k + 1] * s * s * (3.0 - 2.0 * s)
    bend = steps[k] * s * q * (slopes[k] * q - slopes[k + 1] * s)
    return amplitude * (ends + bend)
