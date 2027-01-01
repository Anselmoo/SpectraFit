"""The NumPy reference of every kernel the `standalone` flavour exports.

Each reference is a `ReferenceSpec`: an expression tree over the axis and the kernel's
parameters, in the conventions of spectrafit-core (every peak is height-normalised, a step's
amplitude is its full height). `evaluate_reference` computes a tree with NumPy in float64;
the standalone emitter renders the same tree as NumPy code, so the body the tests check
against core and the body a script runs are one. The trees use NumPy and `math`
only: ``erfc`` is `math.erfc` applied elementwise, since SciPy is no runtime dependency. A
kernel with a branch (the split peaks, the log-normal's zero at ``x <= 0``) selects between
finite values with a 0/1 selector, which is exact.

`voigt`, `polynomial2`, `logarithmic` and `hill`, which SpectraFit does not expose, have their
references in `UNEXPOSED_REFERENCES`. `gaussian2d` and `gaussian_nd` have theirs as NumPy
functions (`gaussian2d_reference`, `gaussian_nd_reference`): a `ReferenceSpec` has one axis. The
kernels no component builds and no expression tree writes have theirs in
`spectrafit.report.longhand.unexposed_references` and, for the kinetic schemes, in
`spectrafit.report.longhand.kinetic_references`.

The reference of `true_voigt` is a NumPy function too, `true_voigt_reference`: it computes the
real part of the Faddeeva function by a trapezoidal rule (`faddeeva_real`), another method than
core's, so the two are independent. No export writes it yet: the standalone flavour refuses a
true Voigt until it checks the accuracy of the installed core, the one entry of
`REFERENCE_EXCEPTIONS`.

`kww` raises to a real power with ``pow_above_zero``, `power_law_offset` as
``exp(exponent * log(offset + x))``, the same operations without the guard; `kww` and
`cauchy_dispersion` are 0 where core is (``x < 0`` and ``x <= 0``) through a 0/1 selector, and
the Cauchy curve divides by ``x`` replaced with 1 there, so no division by 0 is taken. The
references agree with core on each kernel's domain: `power_law_offset` is NaN where
``offset + x < 0``, as core is, but at ``offset + x == 0`` it is ``inf`` or 0 where core is
NaN; `kww` with ``tau <= 0``, outside its domain, is finite where core may be NaN.

The `asym_ir` reference leaves out core's cap of the logistic exponent at 50; the two differ
by at most ``exp(-50)`` (about ``2e-22``) times the amplitude, below `REFERENCE_ATOL_SCALE`.

The deviation from core is measured against named constants (`REFERENCE_RTOL`,
`REFERENCE_ATOL_SCALE`): the tests record the largest relative and absolute deviation per kind and
assert the bound after the run.
"""

import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, Literal, assert_never

import numpy as np
import numpy.typing as npt

from spectrafit.report.longhand.ir import (
    ArgExpr,
    BinaryExpr,
    ConstExpr,
    Expr,
    ReferenceSpec,
    UnaryExpr,
    XExpr,
)

type Vector = npt.NDArray[np.float64]
"""A float64 array over the points of the axis."""

REFERENCE_RTOL: Final[float] = 1e-12
"""Relative tolerance of a reference against the core kernel."""

REFERENCE_ATOL_SCALE: Final[float] = 1e-15
"""Absolute tolerance per unit of peak height, for points near a zero crossing."""

GRID_POINTS: Final[int] = 1000
"""Points of the comparison grid."""

PEAK_HALF_WIDTH: Final[float] = 20.0
"""Half width of the grid of a peak or a step, in units of its ``sigma``."""

BACKGROUND_SPAN: Final[tuple[float, float]] = (-10.0, 10.0)
"""Grid of a background kind."""

REFERENCE_EXCEPTIONS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "true_voigt": (
            "needs the Faddeeva function, and the export does not yet check that the installed "
            "spectrafit-core computes it accurately"
        ),
    }
)
"""Kernel kinds whose NumPy reference no export writes, each with the reason."""

_X = XExpr()


def _arg(index: int) -> ArgExpr:
    return ArgExpr(index=index)


def _const(value: float) -> ConstExpr:
    return ConstExpr(value=value)


def _binary(op: str, left: Expr, right: Expr) -> BinaryExpr:
    return BinaryExpr.model_validate({"op": op, "left": left, "right": right})


def _unary(op: str, operand: Expr) -> UnaryExpr:
    return UnaryExpr.model_validate({"op": op, "operand": operand})


def _scaled_offset(center: int, scale: int) -> Expr:
    """Build ``(x - center) / scale``.

    Args:
        center (int): Argument index of the centre.
        scale (int): Argument index of the width.

    Returns:
        Expr: The expression.
    """
    return _binary("div", _binary("sub", _X, _arg(center)), _arg(scale))


def _gauss(z: Expr) -> Expr:
    """Build ``exp(-0.5 * z * z)``.

    Args:
        z (Expr): The scaled offset.

    Returns:
        Expr: The expression.
    """
    return _unary("exp", _binary("mul", _binary("mul", _const(-0.5), z), z))


def _unary_minus(operand: Expr) -> Expr:
    """Build ``0 - operand``.

    Args:
        operand (Expr): The operand.

    Returns:
        Expr: The expression.
    """
    return _binary("sub", _const(0.0), operand)


def _decay(amplitude: Expr, rate: Expr) -> Expr:
    """Build ``amplitude * exp(-(rate * x))``.

    Args:
        amplitude (Expr): The value at ``x = 0``.
        rate (Expr): The rate.

    Returns:
        Expr: The expression.
    """
    return _binary(
        "mul", amplitude, _unary("exp", _binary("sub", _const(0.0), _binary("mul", rate, _X)))
    )


def _squared(value: Expr) -> Expr:
    """Build ``value * value``.

    Args:
        value (Expr): The operand.

    Returns:
        Expr: The expression.
    """
    return _binary("mul", value, value)


def _fano(amplitude: Expr, shift: Expr, offset: Expr, width: Expr) -> Expr:
    """Build ``amplitude * (shift + offset)**2 / (width**2 + offset**2)``.

    With ``shift = q``, ``offset = e`` and ``width = 1`` it is the Fano form; with
    ``shift = q g``, ``offset = x - c`` and ``width = g`` the Breit-Wigner-Fano form.

    Args:
        amplitude (Expr): The scale.
        shift (Expr): The asymmetry term in the numerator.
        offset (Expr): The distance from the centre.
        width (Expr): The half width in the denominator.

    Returns:
        Expr: The expression.
    """
    numerator = _binary("mul", amplitude, _squared(_binary("add", shift, offset)))
    return _binary("div", numerator, _binary("add", _squared(width), _squared(offset)))


def _doniach_sunjic() -> Expr:
    """Build ``A cos(pi g / 2 + (1 - g) arctan(u)) / (1 + u**2)**((1 - g) / 2)``.

    The power is written ``exp((1 - g) / 2 * log(1 + u**2))``: NumPy evaluates ``** 0.5`` of an
    array as a square root, so a power with a scalar exponent in the emitted code would not
    equal the evaluated tree bit for bit.

    Returns:
        Expr: The expression, ``u = (x - c) / sigma`` and ``g`` the asymmetry index.
    """
    exponent = _binary("sub", _const(1.0), _arg(3))
    phase = _binary(
        "add",
        _binary("mul", _const(math.pi / 2.0), _arg(3)),
        _binary("mul", exponent, _unary("arctan", _Z)),
    )
    denominator = _unary(
        "exp",
        _binary(
            "mul",
            _binary("div", exponent, _const(2.0)),
            _unary("log", _binary("add", _const(1.0), _squared(_Z))),
        ),
    )
    return _binary("div", _binary("mul", _arg(0), _unary("cos", phase)), denominator)


def _harmonic_ir() -> Expr:
    """Build ``A / ((c**2 - x**2)**2 + (sigma x)**2)``.

    Returns:
        Expr: The expression.
    """
    detuning = _binary("sub", _squared(_arg(1)), _squared(_X))
    damping = _squared(_binary("mul", _arg(2), _X))
    return _binary("div", _arg(0), _binary("add", _squared(detuning), damping))


def _asym_ir() -> Expr:
    """Build ``A exp(-(x - c)**2 / (2 sigma**2)) / (1 + exp(-k (x - c)))``, without core's cap.

    Returns:
        Expr: The expression.
    """
    offset = _binary("sub", _X, _arg(1))
    gaussian = _unary(
        "exp",
        _binary(
            "div",
            _binary("mul", _const(-1.0), _squared(offset)),
            _binary("mul", _const(2.0), _squared(_arg(2))),
        ),
    )
    logistic = _binary(
        "add",
        _const(1.0),
        _unary("exp", _binary("mul", _const(-1.0), _binary("mul", _arg(3), offset))),
    )
    return _binary("div", _binary("mul", _arg(0), gaussian), logistic)


def _lorentz(z: Expr) -> Expr:
    """Build ``1 / (1 + z * z)``.

    Args:
        z (Expr): The scaled offset.

    Returns:
        Expr: The expression.
    """
    return _binary("div", _const(1.0), _binary("add", _const(1.0), _binary("mul", z, z)))


def _select(selector: Expr, below: Expr, above: Expr) -> Expr:
    """Build ``selector * below + (1 - selector) * above`` for a selector of 0.0 or 1.0.

    Args:
        selector (Expr): A ``less`` node.
        below (Expr): The value where the selector is 1, finite everywhere.
        above (Expr): The value where it is 0, finite everywhere.

    Returns:
        Expr: The expression; exactly ``below`` or ``above`` at every point.
    """
    return _binary(
        "add",
        _binary("mul", selector, below),
        _binary("mul", _binary("sub", _const(1.0), selector), above),
    )


def _pearson7_body(z: Expr, m: Expr) -> Expr:
    """Build ``A / (1 + z * z * (2 ** (1 / m) - 1)) ** m``, core's operation order.

    Args:
        z (Expr): The scaled offset.
        m (Expr): The shape exponent.

    Returns:
        Expr: The expression.
    """
    hwhm = _binary("sub", _binary("pow", _const(2.0), _binary("div", _const(1.0), m)), _const(1.0))
    base = _binary("add", _const(1.0), _binary("mul", _binary("mul", z, z), hwhm))
    return _binary("div", _arg(0), _binary("pow", base, m))


def _below_centre() -> Expr:
    """Build the selector ``x < center`` (argument 1).

    Returns:
        Expr: 1.0 below the centre, 0.0 from it on.
    """
    return _binary("less", _X, _arg(1))


def _log_normal_body() -> Expr:
    """Build ``A * exp(-(L * L) / (2 * sigma * sigma)) * s`` with ``s = (0 < x)``.

    ``L = log(x' / center)`` with ``x' = x`` where ``x > 0`` and ``x' = center`` elsewhere, so
    no logarithm of a non-positive number is taken and the value there is exactly 0.

    Returns:
        Expr: The expression.
    """
    positive = _binary("less", _const(0.0), _X)
    ratio = _unary("log", _binary("div", _select(positive, _X, _arg(1)), _arg(1)))
    exponent = _binary(
        "div",
        _binary("mul", _const(-1.0), _binary("mul", ratio, ratio)),
        _binary("mul", _binary("mul", _const(2.0), _arg(2)), _arg(2)),
    )
    return _binary("mul", _binary("mul", _arg(0), _unary("exp", exponent)), positive)


def _split_gaussian_body() -> Expr:
    """Build ``A * exp(-(dx * dx) / (2 * s * s))`` with ``s`` the width of the side of ``x``.

    Returns:
        Expr: The expression.
    """
    width = _select(_below_centre(), _arg(2), _arg(3))
    offset = _binary("sub", _X, _arg(1))
    exponent = _binary(
        "div",
        _binary("mul", _const(-1.0), _binary("mul", offset, offset)),
        _binary("mul", _binary("mul", _const(2.0), width), width),
    )
    return _binary("mul", _arg(0), _unary("exp", exponent))


def _skewed_gaussian_body() -> Expr:
    """Build ``A * exp(-z * z / 2) * erfc(-(gamma / (sigma sqrt 2)) * (x - center))``.

    ``erfc(-u) = 1 + erf(u)`` without the cancellation of ``1 + erf(u)`` where ``u`` is
    strongly negative.

    Returns:
        Expr: The expression.
    """
    rate = _binary("div", _arg(3), _binary("mul", _arg(2), _const(math.sqrt(2.0))))
    skew = _binary("mul", _const(-1.0), _binary("mul", rate, _binary("sub", _X, _arg(1))))
    return _binary("mul", _binary("mul", _arg(0), _gauss(_Z)), _unary("erfc", skew))


def _exp_gaussian_body() -> Expr:
    """Build ``A * 0.5 * gamma * exp(gamma (c - x) + 0.5 (gamma sigma)**2) * erfc(u)``.

    ``u = (c + gamma sigma sigma - x) / (sqrt 2 sigma)``. The direct product: where the
    exponent passes about 709 (``gamma sigma`` above about 37 near the peak), ``exp``
    overflows and the value is NaN, never a wrong finite number; core's kernel switches to
    the scaled ``erfcx`` there.

    Returns:
        Expr: The expression.
    """
    rate_width = _binary("mul", _arg(3), _arg(2))
    exponent = _binary(
        "add",
        _binary("mul", _arg(3), _binary("sub", _arg(1), _X)),
        _binary("mul", _const(0.5), _binary("mul", rate_width, rate_width)),
    )
    u = _binary(
        "div",
        _binary("sub", _binary("add", _arg(1), _binary("mul", rate_width, _arg(2))), _X),
        _binary("mul", _const(math.sqrt(2.0)), _arg(2)),
    )
    scale = _binary("mul", _binary("mul", _arg(0), _const(0.5)), _arg(3))
    return _binary("mul", _binary("mul", scale, _unary("exp", exponent)), _unary("erfc", u))


def _cubic(first: int) -> Expr:
    """Build ``p[first] + p[first+1] x + p[first+2] x**2 + p[first+3] x**3`` as core sums it.

    Args:
        first (int): Argument index of the constant.

    Returns:
        Expr: The expression.
    """
    x2 = _binary("mul", _X, _X)
    x3 = _binary("mul", x2, _X)
    return _binary(
        "add",
        _binary(
            "add",
            _binary("add", _arg(first), _binary("mul", _arg(first + 1), _X)),
            _binary("mul", _arg(first + 2), x2),
        ),
        _binary("mul", _arg(first + 3), x3),
    )


def _rational_denominator() -> Expr:
    """Build ``1 + b1 x + b2 x**2 + b3 x**3`` of the rational cubic, arguments 4 to 6.

    Returns:
        Expr: The expression.
    """
    x2 = _binary("mul", _X, _X)
    x3 = _binary("mul", x2, _X)
    return _binary(
        "add",
        _binary(
            "add",
            _binary("add", _const(1.0), _binary("mul", _arg(4), _X)),
            _binary("mul", _arg(5), x2),
        ),
        _binary("mul", _arg(6), x3),
    )


def _kww_body() -> Expr:
    """Build ``A * exp(-((x / tau) ** beta))`` for ``x >= 0`` and 0 below, as core does.

    At ``x = 0`` the power is 0 (``pow_above_zero``), so the value is ``A``, core's value.

    Returns:
        Expr: The expression.
    """
    power = _binary("pow_above_zero", _binary("div", _X, _arg(1)), _arg(2))
    decay = _binary("mul", _arg(0), _unary("exp", _unary_minus(power)))
    return _select(_binary("less", _X, _const(0.0)), _const(0.0), decay)


def _cauchy_dispersion_body() -> Expr:
    """Build ``a + b / x**2 + c / x**4`` for ``x > 0`` and 0 elsewhere, as core does.

    The squares are formed as core forms them (``x2 = x * x``, ``x4 = x2 * x2``); where
    ``x <= 0`` the axis is replaced by 1 before the division, so the branch not taken is finite.

    Returns:
        Expr: The expression.
    """
    positive = _binary("less", _const(0.0), _X)
    axis = _select(positive, _X, _const(1.0))
    x2 = _binary("mul", axis, axis)
    x4 = _binary("mul", x2, x2)
    curve = _binary(
        "add", _binary("add", _arg(0), _binary("div", _arg(1), x2)), _binary("div", _arg(2), x4)
    )
    return _binary("mul", curve, positive)


def _one_minus(expr: Expr) -> Expr:
    """Build ``amplitude * (1 - expr)``, amplitude argument 0.

    Args:
        expr (Expr): The decaying part.

    Returns:
        Expr: The expression.
    """
    return _binary("mul", _arg(0), _binary("sub", _const(1.0), expr))


_PEAK = ("amplitude", "center", "sigma")
_Z = _scaled_offset(1, 2)
_SPLIT_PEARSON7 = ("amplitude", "center", "sigma_l", "sigma_r", "m_l", "m_r")

REFERENCES: Final[tuple[ReferenceSpec, ...]] = (
    ReferenceSpec(kind="gaussian", parameters=_PEAK, body=_binary("mul", _arg(0), _gauss(_Z))),
    ReferenceSpec(kind="lorentzian", parameters=_PEAK, body=_binary("mul", _arg(0), _lorentz(_Z))),
    ReferenceSpec(
        kind="linear",
        parameters=("slope", "intercept"),
        body=_binary("add", _binary("mul", _arg(0), _X), _arg(1)),
    ),
    ReferenceSpec(
        kind="constant",
        parameters=("c",),
        body=_binary("add", _binary("mul", _X, _const(0.0)), _arg(0)),
    ),
    ReferenceSpec(
        kind="arctan_step",
        parameters=_PEAK,
        body=_binary(
            "mul",
            _arg(0),
            _binary("add", _const(0.5), _binary("div", _unary("arctan", _Z), _const(math.pi))),
        ),
    ),
    ReferenceSpec(
        kind="quadratic",
        parameters=("amplitude", "center", "offset"),
        body=_binary(
            "add",
            _binary(
                "mul",
                _arg(0),
                _binary("mul", _binary("sub", _X, _arg(1)), _binary("sub", _X, _arg(1))),
            ),
            _arg(2),
        ),
    ),
    ReferenceSpec(
        kind="erfc_step",
        parameters=_PEAK,
        body=_binary(
            "mul",
            _binary("mul", _const(0.5), _arg(0)),
            _unary(
                "erfc",
                _binary(
                    "div",
                    _binary("sub", _X, _arg(1)),
                    _binary("mul", _arg(2), _const(math.sqrt(2.0))),
                ),
            ),
        ),
    ),
    ReferenceSpec(
        kind="pseudo_voigt",
        parameters=(*_PEAK, "fraction"),
        body=_binary(
            "mul",
            _arg(0),
            _binary(
                "add",
                _binary("mul", _arg(3), _lorentz(_Z)),
                _binary("mul", _binary("sub", _const(1.0), _arg(3)), _gauss(_Z)),
            ),
        ),
    ),
    ReferenceSpec(
        kind="tanh_step",
        parameters=_PEAK,
        body=_binary(
            "mul",
            _binary("mul", _arg(0), _const(0.5)),
            _binary("add", _const(1.0), _unary("tanh", _Z)),
        ),
    ),
    ReferenceSpec(
        kind="generalised_logistic",
        parameters=("amplitude", "shift", "rate", "shape"),
        body=_binary(
            "mul",
            _arg(0),
            _unary(
                "exp",
                _binary(
                    "div",
                    _unary(
                        "log1p",
                        _unary("exp", _binary("sub", _arg(1), _binary("mul", _arg(2), _X))),
                    ),
                    _unary_minus(_arg(3)),
                ),
            ),
        ),
    ),
    ReferenceSpec(
        kind="tauc",
        parameters=("amplitude", "e_gap", "exponent"),
        body=_binary(
            "mul", _arg(0), _binary("pow_above_zero", _binary("sub", _X, _arg(1)), _arg(2))
        ),
    ),
    ReferenceSpec(
        kind="double_exponential",
        parameters=("A1", "lam1", "A2", "lam2"),
        body=_binary("add", _decay(_arg(0), _arg(1)), _decay(_arg(2), _arg(3))),
    ),
    ReferenceSpec(
        kind="exp_over_linear",
        parameters=("rate", "lin_const", "lin_slope"),
        body=_binary(
            "div",
            _decay(_const(1.0), _arg(0)),
            _binary("add", _arg(1), _binary("mul", _arg(2), _X)),
        ),
    ),
    ReferenceSpec(kind="pearson7", parameters=(*_PEAK, "m"), body=_pearson7_body(_Z, _arg(3))),
    ReferenceSpec(
        kind="split_pearson7",
        parameters=_SPLIT_PEARSON7,
        body=_select(
            _below_centre(),
            _pearson7_body(_scaled_offset(1, 2), _arg(4)),
            _pearson7_body(_scaled_offset(1, 3), _arg(5)),
        ),
    ),
    ReferenceSpec(
        kind="moffat",
        parameters=(*_PEAK, "beta"),
        body=_binary(
            "div",
            _arg(0),
            _binary("pow", _binary("add", _binary("mul", _Z, _Z), _const(1.0)), _arg(3)),
        ),
    ),
    ReferenceSpec(
        kind="students_t",
        parameters=(*_PEAK, "nu"),
        body=_binary(
            "div",
            _arg(0),
            _binary(
                "pow",
                _binary("add", _const(1.0), _binary("div", _binary("mul", _Z, _Z), _arg(3))),
                _binary("div", _binary("add", _arg(3), _const(1.0)), _const(2.0)),
            ),
        ),
    ),
    ReferenceSpec(kind="log_normal", parameters=_PEAK, body=_log_normal_body()),
    ReferenceSpec(
        kind="split_gaussian",
        parameters=("amplitude", "center", "sigma_l", "sigma_r"),
        body=_split_gaussian_body(),
    ),
    ReferenceSpec(
        kind="skewed_gaussian", parameters=(*_PEAK, "gamma"), body=_skewed_gaussian_body()
    ),
    ReferenceSpec(kind="exp_gaussian", parameters=(*_PEAK, "gamma"), body=_exp_gaussian_body()),
    ReferenceSpec(
        kind="mgh09_rational",
        parameters=("amplitude", "num_lin", "den_lin", "den_const"),
        body=_binary(
            "div",
            _binary(
                "mul",
                _arg(0),
                _binary("add", _binary("mul", _X, _X), _binary("mul", _arg(1), _X)),
            ),
            _binary(
                "add",
                _binary("add", _binary("mul", _X, _X), _binary("mul", _arg(2), _X)),
                _arg(3),
            ),
        ),
    ),
    ReferenceSpec(
        kind="rational_cubic",
        parameters=("a0", "a1", "a2", "a3", "b1", "b2", "b3"),
        body=_binary("div", _cubic(0), _rational_denominator()),
    ),
    ReferenceSpec(
        kind="power_saturation",
        parameters=("amplitude", "rate"),
        body=_one_minus(
            _binary(
                "div",
                _const(1.0),
                _binary(
                    "mul",
                    _binary(
                        "add",
                        _const(1.0),
                        _binary("div", _binary("mul", _arg(1), _X), _const(2.0)),
                    ),
                    _binary(
                        "add",
                        _const(1.0),
                        _binary("div", _binary("mul", _arg(1), _X), _const(2.0)),
                    ),
                ),
            )
        ),
    ),
    ReferenceSpec(
        kind="saturating_exponential",
        parameters=("amplitude", "rate"),
        body=_one_minus(_unary("exp", _binary("mul", _binary("sub", _const(0.0), _arg(1)), _X))),
    ),
    ReferenceSpec(
        kind="fano",
        parameters=("amplitude", "center", "gamma", "q"),
        body=_fano(_arg(0), _arg(3), _Z, _const(1.0)),
    ),
    ReferenceSpec(
        kind="breit_wigner",
        parameters=(*_PEAK, "q"),
        body=_fano(
            _arg(0),
            _binary("mul", _arg(3), _binary("div", _arg(2), _const(2.0))),
            _binary("sub", _X, _arg(1)),
            _binary("div", _arg(2), _const(2.0)),
        ),
    ),
    ReferenceSpec(kind="doniach_sunjic", parameters=(*_PEAK, "gamma"), body=_doniach_sunjic()),
    ReferenceSpec(kind="harmonic_ir", parameters=_PEAK, body=_harmonic_ir()),
    ReferenceSpec(kind="asym_ir", parameters=(*_PEAK, "k"), body=_asym_ir()),
    ReferenceSpec(kind="kww", parameters=("amplitude", "tau", "beta"), body=_kww_body()),
    ReferenceSpec(
        kind="power_law_offset",
        parameters=("amplitude", "offset", "shape"),
        body=_binary(
            "mul",
            _arg(0),
            _unary(
                "exp",
                _binary(
                    "mul",
                    _binary("div", _const(-1.0), _arg(2)),
                    _unary("log", _binary("add", _arg(1), _X)),
                ),
            ),
        ),
    ),
    ReferenceSpec(
        kind="cauchy_dispersion", parameters=("a", "b", "c"), body=_cauchy_dispersion_body()
    ),
)
"""The NumPy reference of every kernel kind an export writes: all but `REFERENCE_EXCEPTIONS`."""


def _voigt_body() -> Expr:
    """Write core's ``voigt``: ``a * (f / (1 + d^2) + (1 - f) * exp(-dx^2 / (2 s^2)))``.

    Core's ``voigt`` is the linear mix of a Gaussian and a Lorentzian of one width, not the
    true Voigt profile.

    Returns:
        Expr: The tree, in core's order of operations.
    """
    offset = _binary("sub", _X, _arg(1))
    exponent = _binary(
        "div",
        _unary_minus(_binary("mul", offset, offset)),
        _binary("mul", _binary("mul", _const(2.0), _arg(2)), _arg(2)),
    )
    scaled = _binary("div", offset, _arg(2))
    lorentzian = _binary(
        "div", _const(1.0), _binary("add", _const(1.0), _binary("mul", scaled, scaled))
    )
    mix = _binary(
        "add",
        _binary("mul", _arg(3), lorentzian),
        _binary("mul", _binary("sub", _const(1.0), _arg(3)), _unary("exp", exponent)),
    )
    return _binary("mul", _arg(0), mix)


def _polynomial2_body() -> Expr:
    """Write core's ``polynomial2``: ``c0 + u * (c1 + c2 * u)`` with ``u = x - x0``.

    Returns:
        Expr: The tree, in core's order of operations.
    """
    offset = _binary("sub", _X, _arg(3))
    slope = _binary("add", _arg(1), _binary("mul", _arg(2), offset))
    return _binary("add", _arg(0), _binary("mul", offset, slope))


def _hill_body() -> Expr:
    """Write core's ``hill``: ``A / (1 + (x_half / x) ** n)`` for ``x > 0``, else its limit at 0.

    The limit is 0 for ``n > 0``, ``A`` for ``n < 0`` and ``A / 2`` for ``n = 0``. The axis is
    replaced by ``x_half`` where ``x <= 0``, so the branch not taken is finite.

    Returns:
        Expr: The tree.
    """
    positive = _binary("less", _const(0.0), _X)
    axis = _select(positive, _X, _arg(1))
    power = _binary("pow_above_zero", _binary("div", _arg(1), axis), _arg(2))
    curve = _binary("div", _arg(0), _binary("add", _const(1.0), power))
    falling = _binary("less", _arg(2), _const(0.0))
    flat_or_falling = _binary("sub", _const(1.0), _binary("less", _const(0.0), _arg(2)))
    limit = _binary("mul", _const(0.5), _binary("add", falling, flat_or_falling))
    return _select(positive, curve, _binary("mul", _arg(0), limit))


UNEXPOSED_REFERENCES: Final[tuple[ReferenceSpec, ...]] = (
    ReferenceSpec(
        kind="voigt", parameters=("amplitude", "center", "sigma", "fraction"), body=_voigt_body()
    ),
    ReferenceSpec(
        kind="polynomial2", parameters=("c0", "c1", "c2", "x0"), body=_polynomial2_body()
    ),
    ReferenceSpec(
        kind="logarithmic",
        parameters=("amplitude", "x_off"),
        body=_binary("mul", _arg(0), _unary("log", _binary("add", _X, _arg(1)))),
    ),
    ReferenceSpec(kind="hill", parameters=("amplitude", "x_half", "n"), body=_hill_body()),
)
"""The expression trees of the kernels core lists on one axis but SpectraFit does not expose.

`logarithmic` is ``A log(x + x_off)`` on its domain ``x + x_off > 0``. Below it the tree and core
are NaN; on its edge the tree is infinite and core is NaN. No model component builds these kernels,
so no export uses them."""


MULTI_AXIS_KINDS: Final[tuple[str, ...]] = (
    "gaussian2d",
    "gaussian_nd",
    "gaussian2d_corr",
    "poly2d",
)
"""The core kernels on more than one axis. SpectraFit exposes none, so no export uses their
references: `gaussian2d_reference`, `gaussian_nd_reference`, and `gaussian2d_corr_reference` and
`poly2d_reference` of `spectrafit.report.longhand.unexposed_references`."""


def gaussian_nd_reference(
    points: Vector,
    *,
    amplitude: float,
    centers: tuple[float, ...],
    sigmas: tuple[float, ...],
) -> Vector:
    r"""Evaluate core's ``gaussian_nd``, an axis-aligned Gaussian on $n$ axes, with NumPy.

    $$ f(x) = A \exp\left( -\sum_{i=0}^{n-1} \frac{(x_i - c_i)^2}{2 \sigma_i^2} \right) $$

    The terms are subtracted from 0 one axis after the other, core's order of operations.

    Args:
        points (Vector): Shape ``(N, n)``, one row of coordinates per point.
        amplitude (float): $A$, the height.
        centers (tuple[float, ...]): $c_i$, core's ``center_<i>``, one per axis.
        sigmas (tuple[float, ...]): $\sigma_i$, core's ``sigma_<i>``, one per axis.

    Returns:
        Vector: ``N`` values.

    Raises:
        ValueError: ``points`` is not two-dimensional, or the points, centres and widths
            differ in their number of axes.
    """
    axes = len(centers)
    if points.shape != (len(points), axes) or len(sigmas) != axes:
        problem = "the points, centres and widths do not agree on the number of axes"
        raise ValueError(problem)
    exponent = np.zeros(points.shape[0], dtype=np.float64)
    for axis, center, sigma in zip(points.T, centers, sigmas, strict=True):
        offset = axis - center
        exponent -= (offset * offset) / (2.0 * sigma * sigma)
    return amplitude * np.exp(exponent)


def gaussian2d_reference(
    points: Vector,
    *,
    amplitude: float,
    centers: tuple[float, float],
    sigmas: tuple[float, float],
) -> Vector:
    """Evaluate core's ``gaussian2d`` with NumPy: `gaussian_nd_reference` on two axes.

    Points without exactly the columns ``x`` and ``y`` are refused with a ``ValueError``.

    Args:
        points (Vector): Shape ``(N, 2)``, the columns ``x`` and ``y``.
        amplitude (float): The height.
        centers (tuple[float, float]): Core's ``center_x`` and ``center_y``.
        sigmas (tuple[float, float]): Core's ``sigma_x`` and ``sigma_y``.

    Returns:
        Vector: ``N`` values.
    """
    return gaussian_nd_reference(points, amplitude=amplitude, centers=centers, sigmas=sigmas)


FADDEEVA_NODES: Final[int] = 16
"""Nodes of the Faddeeva quadrature on each side of 0; $n$ in `faddeeva_real`."""


def faddeeva_real(x: Vector, y: float) -> Vector:
    r"""Evaluate $\operatorname{Re} w(x + i y)$ of the Faddeeva function with NumPy, for $y \ge 0$.

    The Voigt integral is summed by the trapezoidal rule with step $h = \sqrt{\pi / n}$,

    $$ \operatorname{Re} w(x + i y) = \frac{y}{\pi} \int
       \frac{e^{-t^2}}{(x - t)^2 + y^2} \, dt
       \approx \frac{h y}{\pi} \sum_k \frac{e^{-t_k^2}}{(x - t_k)^2 + y^2} + P , $$

    where $P$ is the residue of the pole at $t = x + i y$, needed while $y < \pi / h$:

    $$ P = \operatorname{Re} \frac{2 e^{-(x + i y)^2}}{1 + e^{2 \pi (y - i d) / h}} . $$

    The nodes are $t_k = (k + s) h$ with the shift $s \in \{0, 1/2\}$ that keeps every node at
    least $h / 4$ from $x$; $d$ is the distance of $x$ from the nearest midpoint between two
    nodes, $|d| \le h / 4$ (S. M. Al Azah and S. N. Chandler-Wilde, SIAM J. Numer. Anal. 59(5),
    2346-2367, 2021). Every term of the sum is positive, so the tails keep their relative
    accuracy. The rule and its truncation both leave out terms of the order
    $e^{-\pi n} \approx 10^{-22}$; what remains is rounding.

    Args:
        x (Vector): The real parts, finite, one axis.
        y (float): The imaginary part, 0 or positive and below about 1e150, where its square
            overflows.

    Returns:
        Vector: One value per point.
    """
    step = math.sqrt(math.pi / FADDEEVA_NODES)
    position = np.abs(x) / step
    midpoint = np.floor(2.0 * position + 0.5) / 2.0
    shift = np.mod(midpoint + 0.5, 1.0)
    nodes = (np.arange(-FADDEEVA_NODES, FADDEEVA_NODES + 1) + shift[:, np.newaxis]) * step
    distance = np.abs(x)[:, np.newaxis] - nodes
    terms = np.exp(-nodes * nodes) / (distance * distance + y * y)
    total = np.sum(terms, axis=1) * (step * y / math.pi)
    if y >= math.pi / step:
        return total
    growth = math.exp(2.0 * math.pi * y / step)
    angle = 2.0 * math.pi * (position - midpoint)
    real = 1.0 + growth * np.cos(angle)
    imaginary = growth * np.sin(angle)
    phase = 2.0 * np.abs(x) * y
    turned = np.cos(phase) * real + np.sin(phase) * imaginary
    size = 2.0 * np.exp((y - np.abs(x)) * (y + np.abs(x)))
    return total + size * turned / (real * real + imaginary * imaginary)


def true_voigt_reference(
    x: Vector, *, amplitude: float, center: float, sigma: float, gamma: float
) -> Vector:
    r"""Evaluate core's ``true_voigt``, a Gaussian convolved with a Lorentzian, with NumPy.

    $$ f(x) = A \, \frac{\operatorname{Re} w(z)}{\operatorname{Re} w(z_0)}, \quad
       z = \frac{(x - c) + i |\gamma|}{\sigma \sqrt 2}, \quad
       z_0 = \frac{i |\gamma|}{\sigma \sqrt 2} $$

    Args:
        x (Vector): The axis.
        amplitude (float): $A$, the height at the centre.
        center (float): $c$.
        sigma (float): $\sigma$, the standard deviation of the Gaussian, above 0.
        gamma (float): $\gamma$, the half width of the Lorentzian; its sign has no effect.

    Returns:
        Vector: The line shape at ``x``.
    """
    scale = 1.0 / (sigma * math.sqrt(2.0))
    y = abs(gamma) * scale
    peak = faddeeva_real(np.zeros(1), y)
    return amplitude * faddeeva_real((x - center) * scale, y) / peak


def reference_of(kind: str) -> ReferenceSpec | None:
    """Look up the reference of a kernel kind.

    Args:
        kind (str): The kernel kind.

    Returns:
        ReferenceSpec | None: The reference, or None for a kind no export writes.
    """
    for spec in REFERENCES:
        if spec.kind == kind:
            return spec
    return None


def erfc_elementwise(value: Vector) -> Vector:
    """Apply `math.erfc` to every element, as the emitted standalone code does.

    Args:
        value (Vector): The operand.

    Returns:
        Vector: ``erfc`` of every element, float64, in the shape of the operand.
    """
    return np.asarray(np.frompyfunc(math.erfc, 1, 1)(value), dtype=np.float64)


def pow_above_zero(base: Vector, exponent: Vector) -> Vector:
    """Raise the positive part of a base to a power, as the emitted standalone code does.

    Where ``base`` is not positive the value is exactly 0, for any exponent; the base there is
    replaced by 1 before the logarithm, so it raises no warning. The power is
    ``exp(exponent * log(base))`` (see `BinaryOp` for why not ``**``); its relative deviation
    from a correctly rounded power is about ``|exponent * log(base)|`` units in the last place.

    Args:
        base (Vector): The base.
        exponent (Vector): The exponent.

    Returns:
        Vector: ``base ** exponent`` where ``base > 0``, else 0.
    """
    above = base > 0.0
    return np.where(above, np.exp(exponent * np.log(np.where(above, base, 1.0))), 0.0)


def _evaluate(expr: Expr, x: Vector, arguments: tuple[float, ...]) -> Vector:
    """Evaluate one node.

    A parameter or a constant is a 0-d value, as in the emitted function, whose parameters
    are scalars: NumPy takes other paths for a scalar operand than for an array (``np.power``
    of an array by the scalar 2.0 squares it), so only the same shapes give the same bits.

    Args:
        expr (Expr): The node.
        x (Vector): The axis.
        arguments (tuple[float, ...]): The parameter values by position.

    Returns:
        Vector: Its value, over the axis where it reads it and 0-d elsewhere.
    """
    match expr:
        case XExpr():
            return x
        case ArgExpr():
            return np.asarray(arguments[expr.index], dtype=np.float64)
        case ConstExpr():
            return np.asarray(expr.value, dtype=np.float64)
        case UnaryExpr():
            return _unary_value(expr, _evaluate(expr.operand, x, arguments))
        case BinaryExpr():
            left = _evaluate(expr.left, x, arguments)
            right = _evaluate(expr.right, x, arguments)
            return _binary_value(expr, left, right)
        case _:
            assert_never(expr)


def _unary_value(expr: UnaryExpr, operand: Vector) -> Vector:
    """Apply a unary function.

    Args:
        expr (UnaryExpr): The node.
        operand (Vector): Its operand's value.

    Returns:
        Vector: The value.
    """
    match expr.op:
        case "exp" | "log" | "log1p":
            return _exp_or_log(expr.op, operand)
        case "arctan" | "tanh" | "cos":
            return _trigonometric(expr.op, operand)
        case "erfc":
            return erfc_elementwise(operand)
        case _:
            assert_never(expr.op)


def _exp_or_log(op: Literal["exp", "log", "log1p"], operand: Vector) -> Vector:
    """Apply the exponential or a natural logarithm.

    Args:
        op (Literal['exp', 'log', 'log1p']): The function.
        operand (Vector): Its operand's value.

    Returns:
        Vector: ``np.exp``, ``np.log`` or ``np.log1p`` of the operand.
    """
    match op:
        case "exp":
            return np.exp(operand)
        case "log":
            return np.log(operand)
        case "log1p":
            return np.log1p(operand)
        case _:
            assert_never(op)


def _trigonometric(op: Literal["arctan", "tanh", "cos"], operand: Vector) -> Vector:
    """Apply the arctangent, the hyperbolic tangent or the cosine.

    Args:
        op (Literal['arctan', 'tanh', 'cos']): The function.
        operand (Vector): Its operand's value.

    Returns:
        Vector: ``np.arctan``, ``np.tanh`` or ``np.cos`` of the operand.
    """
    match op:
        case "arctan":
            return np.arctan(operand)
        case "tanh":
            return np.tanh(operand)
        case "cos":
            return np.cos(operand)
        case _:
            assert_never(op)


def _binary_value(expr: BinaryExpr, left: Vector, right: Vector) -> Vector:
    """Apply a binary operation.

    Args:
        expr (BinaryExpr): The node.
        left (Vector): Left value.
        right (Vector): Right value.

    Returns:
        Vector: The value.
    """
    match expr.op:
        case "add":
            return left + right
        case "sub":
            return left - right
        case "mul":
            return left * right
        case "div":
            return left / right
        case "pow_above_zero" | "pow" | "less":
            return _power_or_selector(expr.op, left, right)
        case _:
            assert_never(expr.op)


def _power_or_selector(
    op: Literal["pow_above_zero", "pow", "less"], left: Vector, right: Vector
) -> Vector:
    """Apply a power or the branch selector ``less`` of a binary operation.

    Args:
        op (Literal['pow_above_zero', 'pow', 'less']): The operation.
        left (Vector): Left value.
        right (Vector): Right value.

    Returns:
        Vector: ``pow_above_zero(left, right)``, ``np.power(left, right)``, or 1.0 where
            ``left < right`` and 0.0 elsewhere.
    """
    match op:
        case "pow_above_zero":
            return pow_above_zero(left, right)
        case "pow":
            return np.power(left, right)
        case "less":
            return np.where(left < right, 1.0, 0.0)
        case _:
            assert_never(op)


def evaluate_reference(spec: ReferenceSpec, x: Vector, values: Mapping[str, float]) -> Vector:
    """Evaluate a reference with NumPy in float64.

    Args:
        spec (ReferenceSpec): The reference.
        x (Vector): The axis.
        values (Mapping[str, float]): A value for every parameter, by unqualified name.

    Returns:
        Vector: The line shape at ``x``.
    """
    arguments = tuple(float(values[name]) for name in spec.parameters)
    axis = np.asarray(x, dtype=np.float64)
    return np.broadcast_to(_evaluate(spec.body, axis, arguments), axis.shape).copy()
