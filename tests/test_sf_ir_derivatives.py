"""Symbolic derivatives of sf-ir against independent oracles.

sf-ir differentiates the algebra symbolically on a hash-consed DAG; the partial derivative of a
kernel leaf is ``kernel_partial(leaf, i)``, whose value is column ``i`` of spectrafit-core's
analytic kernel Jacobian. Every oracle lives here, in ``tests/`` only: SymPy ``diff`` evaluated
through mpmath at 30 digits, ``mpmath.diff`` of the Faddeeva form for ``true_voigt``, forward
multi-dual numbers and central differences.

There are five checks, and the text below calls them by these names:

- the **kernel check**: core's Jacobian of every built kind against SymPy or mpmath, to 1e-12;
- the **tree check**: 1000 random trees against multi-dual numbers, to 1e-12;
- the **difference check**: these trees and the kernels against central differences, to 1e-6;
- the **sharing check**: a subterm that occurs twice is one node, differentiated once;
- the **formula check**: formulas of components against SymPy and central differences.

The kernel check tests core's Jacobian of every kind in `BUILT_KINDS` on the derivative grid (x in
[0, 10], 1001 points). Parameters are drawn inside the
validity domain the core function reports: at the pinned wheel only ``true_voigt`` reports one
(``gamma_over_sigma_range`` and the reach bounds, with an ``inside`` flag; the ratio is drawn
log-uniformly over ``[1e-9, 4]`` with both ends judged, `_voigt_ratio`); the other eight kinds
report no domain, so they are drawn from the fixed ranges of `_RANGES`, which keep every width
positive and every centre on the grid. The oracle's value formula is checked against core's own
curve first, so a normalisation that differs shows up as such and not as a Jacobian error.

The tree check and the difference check use 1000 random differentiable trees from seeds 0-999
with a generator of their own (the shared tree generator holds constants up to 1e308 on purpose,
where no derivative is finite). A tree is differentiable at its evaluation points when every
intermediate value and derivative is finite and at most `_LARGEST` in magnitude, every ``where``
condition (the difference of its operands), ``sign`` and ``abs`` operand, divisor and base of a
negative integral power lies at least 1e-3 from 0, and every ``log`` and ``sqrt`` operand and the
base of a non-integral or non-constant power is at least 1e-3, so negative ones are excluded; in
both branches of every ``where`` (the multi-dual oracle evaluates both). A seed draws trees and
points from its own stream until one is (`TreeCase` names what this excludes), and the tree check
takes that first draw of every seed with no further filter. The difference check takes the same
1000 cases, and core's kernel Jacobian of every built kind, against central differences taken at
100 digits (`mp_central`), so the oracle carries no float64 rounding; every tree column is judged
by the rule of its class (`_judge_tree_column`), every kernel column by the column norm and a
pointwise relative bound at every point (`_assert_pointwise`). A census asserts that the trees
exercise every rule of `ALGEBRA_OPS` with an operand that reads a parameter.
"""

import math
import statistics
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Final, Literal

import mpmath
import numpy as np
import numpy.typing as npt
import pytest
import sympy
from hypothesis import given, settings
from hypothesis import strategies as st
from mpmath.ctx_mp_python import _mpc, _mpf
from pydantic import BaseModel, ConfigDict
from tests.test_expression_components import (
    COMPONENTS,
    CURVE_AND_SCALAR,
    CURVES_RATIO,
    CURVES_SUM,
    RANGES,
    SEED,
)

from spectrafit.fitting._core import FitError, kernel_curves, kernel_jacobian, kernel_partials
from spectrafit.model.ir.components import kernel_leaf, leaf_kernel
from spectrafit.model.ir.derivative import (
    DerivativeError,
    Derivatives,
    derivatives,
    free_parameters,
)
from spectrafit.model.ir.evaluate import EvaluationError, Vector, evaluate
from spectrafit.model.ir.kernels import KernelSpec, kernel_spec
from spectrafit.model.ir.nodes import AxisNode, ConstNode, Node, OpNode, ParamNode, apply, const
from spectrafit.model.ir.ops import ALGEBRA_OPS
from spectrafit.model.ir.text import parse

#: The grid of the derivative checks.
X: Final = np.linspace(0.0, 10.0, 1001)
#: The relative and the column-scaled absolute tolerance of the kernel, tree and formula checks.
RTOL: Final = 1e-12
#: The tolerance of the central differences in the difference and formula checks.
CD_RTOL: Final = 1e-6
#: Digits of the mpmath oracles.
DPS: Final = 30
#: Distance of every evaluation point from a switching set, in the tree check.
MARGIN: Final = 1e-3
#: The largest depth of a random tree.
MAX_DEPTH: Final = 6
#: The seeds of the random trees.
TREE_SEEDS: Final = range(1000)
#: Parameter sets drawn per kernel kind in the kernel check.
SETS_PER_KIND: Final = 3

#: The kinds the kernel check covers.
BUILT_KINDS: Final = (
    "arctan_step",
    "constant",
    "erfc_step",
    "gaussian",
    "linear",
    "lorentzian",
    "pseudo_voigt",
    "quadratic",
    "true_voigt",
)

type MpReal = _mpf
"""An mpmath real; its class `mpmath.mpf` is built at runtime, so the base class types it."""

type MpComplex = _mpc
"""An mpmath complex number."""

type Values = dict[str, float]
"""Parameter values by name."""

type Matrix = npt.NDArray[np.float64]
"""A float64 array of points by parameters."""


def _q(component_id: str, parameter: str) -> str:
    """Join a qualified parameter name, the values-map key of `evaluate`.

    Args:
        component_id (str): The component id.
        parameter (str): The parameter.

    Returns:
        str: ``<component id>.<parameter>``.
    """
    return f"{component_id}.{parameter}"


def _assert_close(
    got: npt.ArrayLike, want: npt.ArrayLike, rtol: float, label: str, *, scale: float | None = None
) -> None:
    """Assert ``|got - want| <= rtol·|want| + rtol·scale`` at every point.

    Every value of both sides must be finite first: an infinite ``want`` makes the bound
    infinite, and any finite ``got`` would pass.

    Args:
        got (npt.ArrayLike): The value under test.
        want (npt.ArrayLike): The oracle value.
        rtol (float): The relative tolerance.
        label (str): What is compared, for the failure message.
        scale (float | None): The column scale of the absolute part; ``max|want|`` by default.
    """
    got_array = np.broadcast_to(np.asarray(got, dtype=np.float64), np.shape(want))
    want_array = np.asarray(want, dtype=np.float64)
    assert np.all(np.isfinite(got_array)), f"{label}: a value under test is not finite"
    assert np.all(np.isfinite(want_array)), f"{label}: an oracle value is not finite"
    column = float(np.max(np.abs(want_array))) if scale is None else scale
    bound = rtol * np.abs(want_array) + rtol * column
    error = np.abs(got_array - want_array)
    worst = int(np.argmax(error - bound))
    assert np.all(error <= bound), (
        f"{label}: point {worst}: got {got_array.flat[worst]!r}, want {want_array.flat[worst]!r}"
    )


def _assert_column_norm(got: npt.ArrayLike, want: Vector, rtol: float, label: str) -> None:
    """Assert ``max|got - want| <= rtol·max|want|`` over one column.

    The norm of core's ``column_rel_err`` under ``TIED_FD_RTOL`` (spectrafit-core
    ``crates/spectrafit-solver/src/lm_problem.rs``).

    Every value of both columns must be finite first: an infinite ``want`` makes the scale
    infinite, and ``inf <= rtol·inf`` would pass any ``got``.

    Args:
        got (npt.ArrayLike): The central differences.
        want (Vector): The derivative under test, not identically zero.
        rtol (float): The tolerance.
        label (str): What is compared, for the failure message.
    """
    got_array = np.asarray(got, dtype=np.float64)
    assert np.all(np.isfinite(got_array)), f"{label}: a difference is not finite"
    assert np.all(np.isfinite(want)), f"{label}: a derivative is not finite"
    scale = float(np.max(np.abs(want)))
    error = float(np.max(np.abs(got_array - want)))
    assert scale > 0.0, f"{label}: the column is identically zero"
    assert error <= rtol * scale, f"{label}: column error {error / scale:.3g} above {rtol:g}"


def _assert_pointwise(
    got: Vector,
    reference: Vector,
    rtol: float,
    label: str,
    *,
    where: npt.NDArray[np.bool_] | None = None,
) -> None:
    r"""Assert ``|got - reference| <= rtol·|reference|`` at every point, with no absolute term.

    The column norm bounds the error by ``rtol·max|reference|``, so an entry far below the
    column maximum may carry any sign under it. This bound is relative at every point, and
    therefore fixes the sign and size of the smallest entries too. It is the form
    :math:`|g - r| \le \mathrm{rtol}\,|r| + k\,\epsilon\,\mathrm{scale}` with the measured
    :math:`k = 0`: on the 1252 measured columns of the 1000 random trees no point needs
    an absolute term at ``rtol = 1e-6`` (no point has exactly one side zero or subnormal; 139
    points are 0 on both sides), and any :math:`k \ge 1` would exempt every entry below about
    ``2e-16·scale``, which on these trees reach down to 1e-84. The largest pointwise relative
    error measured is 8.4e-11 on the trees (seed 410, the reference's own :math:`O(h^4)`
    truncation) and 9.06e-8 on the kernels, both more than ten times below 1e-6.

    Args:
        got (Vector): The derivative under test.
        reference (Vector): The high-precision central difference (`mp_central`).
        rtol (float): The relative tolerance.
        label (str): What is compared, for the failure message.
        where (npt.NDArray[np.bool_] | None): The points judged, all by default; a failure
            names the point by its index in the full column.
    """
    assert np.all(np.isfinite(got)), f"{label}: a derivative is not finite"
    assert np.all(np.isfinite(reference)), f"{label}: a difference is not finite"
    judged = np.ones(np.shape(got), dtype=np.bool_) if where is None else where
    excess = np.where(judged, np.abs(got - reference) - rtol * np.abs(reference), -np.inf)
    worst = int(np.argmax(excess)) if excess.size else 0
    assert np.all(excess <= 0.0), (
        f"{label}: point {worst}: got {got[worst]!r}, reference {reference[worst]!r}"
    )


def _assert_columns(got: Matrix, want: Matrix, label: str) -> None:
    """Assert the bound of the kernel check column by column.

    Args:
        got (Matrix): Core's Jacobian.
        want (Matrix): The oracle Jacobian.
        label (str): The kind and set, for the failure message.
    """
    for column in range(want.shape[1]):
        _assert_close(got[:, column], want[:, column], RTOL, f"{label} column {column}")


_x = sympy.Symbol("x", real=True)

#: The built kinds whose core function reports no validity domain at the pinned wheel: test
#: ranges until core reports a domain.
TEST_RANGE_KINDS: Final = (
    "arctan_step",
    "constant",
    "erfc_step",
    "gaussian",
    "linear",
    "lorentzian",
    "pseudo_voigt",
    "quadratic",
)

#: The draw range of each parameter: for `TEST_RANGE_KINDS` the whole domain of the draw, for
#: ``true_voigt`` that of every parameter but ``gamma``.
_RANGES: Final[dict[str, dict[str, tuple[float, float]]]] = {
    "gaussian": {"amplitude": (0.5, 3.0), "center": (2.0, 8.0), "sigma": (0.3, 3.0)},
    "lorentzian": {"amplitude": (0.5, 3.0), "center": (2.0, 8.0), "sigma": (0.3, 3.0)},
    "erfc_step": {"amplitude": (0.5, 3.0), "center": (2.0, 8.0), "sigma": (0.3, 3.0)},
    "arctan_step": {"amplitude": (0.5, 3.0), "center": (2.0, 8.0), "sigma": (0.3, 3.0)},
    "pseudo_voigt": {
        "amplitude": (0.5, 3.0),
        "center": (2.0, 8.0),
        "sigma": (0.3, 3.0),
        "fraction": (0.05, 0.95),
    },
    "linear": {"slope": (-2.0, 2.0), "intercept": (-2.0, 2.0)},
    "constant": {"c": (-3.0, 3.0)},
    "quadratic": {"amplitude": (-2.0, 2.0), "center": (2.0, 8.0), "offset": (-2.0, 2.0)},
    "true_voigt": {"amplitude": (0.5, 3.0), "center": (2.0, 8.0), "sigma": (0.3, 3.0)},
}


def _sympy_body(kind: str, p: Mapping[str, sympy.Symbol]) -> sympy.Expr:
    """Transcribe the value formula of a kind as SymPy.

    The bodies follow spectrafit-core
    ``crates/spectrafit-models/tests/data/gen_kernel_jacobian_reference.py``.

    Args:
        kind (str): A built kind other than ``true_voigt``.
        p (Mapping[str, sympy.Symbol]): The parameter symbols by name.

    Returns:
        sympy.Expr: The value as a function of ``x`` and the symbols.
    """
    bodies: dict[str, Callable[[], sympy.Expr]] = {
        "gaussian": lambda: (
            p["amplitude"] * sympy.exp(-((_x - p["center"]) ** 2) / (2 * p["sigma"] ** 2))
        ),
        "lorentzian": lambda: p["amplitude"] / (1 + ((_x - p["center"]) / p["sigma"]) ** 2),
        "pseudo_voigt": lambda: (
            p["amplitude"]
            * (
                p["fraction"] / (1 + (_x - p["center"]) ** 2 / p["sigma"] ** 2)
                + (1 - p["fraction"])
                * sympy.exp(-((_x - p["center"]) ** 2) / (2 * p["sigma"] ** 2))
            )
        ),
        "linear": lambda: p["slope"] * _x + p["intercept"],
        "constant": lambda: p["c"] + 0 * _x,
        "erfc_step": lambda: (
            p["amplitude"] * sympy.erfc((_x - p["center"]) / (p["sigma"] * sympy.sqrt(2))) / 2
        ),
        "arctan_step": lambda: (
            p["amplitude"]
            * (sympy.Rational(1, 2) + sympy.atan((_x - p["center"]) / p["sigma"]) / sympy.pi)
        ),
        "quadratic": lambda: p["amplitude"] * (_x - p["center"]) ** 2 + p["offset"],
    }
    return bodies[kind]()


def _symbols(kind: str) -> dict[str, sympy.Symbol]:
    """Return one real SymPy symbol per kernel parameter, in kernel order.

    Args:
        kind (str): The kind.

    Returns:
        dict[str, sympy.Symbol]: The symbols by parameter name.
    """
    spec = kernel_spec(kind)
    assert spec is not None
    return {name: sympy.Symbol(f"p_{name}", real=True) for name in spec.parameters}


def _mp_columns(
    functions: Sequence[Callable[..., MpReal]], x: Vector, args: Sequence[float]
) -> Matrix:
    """Evaluate mpmath functions of ``(x, *args)`` at every point, rounded once to float64.

    Args:
        functions (Sequence[Callable[..., MpReal]]): One function per column.
        x (Vector): The points.
        args (Sequence[float]): The parameter values.

    Returns:
        Matrix: Points by columns.
    """
    with mpmath.workdps(DPS):
        params = [mpmath.mpf(value) for value in args]
        rows = [
            [float(function(mpmath.mpf(float(point)), *params)) for function in functions]
            for point in x
        ]
    return np.asarray(rows, dtype=np.float64)


def _sympy_kernel(kind: str, values: Mapping[str, float], x: Vector) -> tuple[Vector, Matrix]:
    """Evaluate a kind and its SymPy ``diff`` Jacobian at 30 digits.

    Args:
        kind (str): A built kind other than ``true_voigt``.
        values (Mapping[str, float]): The parameter values by name.
        x (Vector): The points.

    Returns:
        tuple[Vector, Matrix]: The curve and the Jacobian, columns in kernel order.
    """
    symbols = _symbols(kind)
    body = _sympy_body(kind, symbols)
    arguments = (_x, *symbols.values())
    value = sympy.lambdify(arguments, body, modules="mpmath")
    columns = [
        sympy.lambdify(arguments, sympy.diff(body, symbol), modules="mpmath")
        for symbol in symbols.values()
    ]
    args = [values[name] for name in symbols]
    return _mp_columns([value], x, args)[:, 0], _mp_columns(columns, x, args)


def _faddeeva(z: MpComplex) -> MpComplex:
    """Return ``w(z) = exp(-z^2) erfc(-i z)``.

    Args:
        z (MpComplex): The argument.

    Returns:
        MpComplex: The Faddeeva function.
    """
    value = mpmath.exp(-(z**2)) * mpmath.erfc(-1j * z)
    assert isinstance(value, _mpc)
    return value


def _voigt(x: MpReal, amplitude: MpReal, center: MpReal, sigma: MpReal, gamma: MpReal) -> MpReal:
    """Return core's ``true_voigt``: ``A Re w(z) / Re w(z0)``, height-normalised.

    Args:
        x (MpReal): The point.
        amplitude (MpReal): The peak height.
        center (MpReal): The centre.
        sigma (MpReal): The Gaussian width.
        gamma (MpReal): The Lorentzian width.

    Returns:
        MpReal: The value.
    """
    scale = 1 / (sigma * mpmath.sqrt(2))
    peak = _faddeeva(mpmath.mpc((x - center) * scale, abs(gamma) * scale)).real
    value = amplitude * peak / _faddeeva(mpmath.mpc(0, abs(gamma) * scale)).real
    assert isinstance(value, _mpf)
    return value


def _voigt_kernel(values: Mapping[str, float], x: Vector) -> tuple[Vector, Matrix]:
    """Evaluate ``true_voigt`` and its ``mpmath.diff`` Jacobian at 30 digits.

    Args:
        values (Mapping[str, float]): The parameter values by name.
        x (Vector): The points.

    Returns:
        tuple[Vector, Matrix]: The curve and the Jacobian, columns in kernel order.
    """
    names = ("amplitude", "center", "sigma", "gamma")
    args = [values[name] for name in names]

    def column(index: int) -> Callable[..., MpReal]:
        def partial(point: MpReal, *params: MpReal) -> MpReal:
            def along(value: MpReal) -> MpReal:
                moved = list(params)
                moved[index] = value
                return _voigt(point, *moved)

            value = mpmath.diff(along, params[index])
            assert isinstance(value, _mpf)
            return value

        return partial

    curve = _mp_columns([_voigt], x, args)[:, 0]
    return curve, _mp_columns([column(index) for index in range(len(names))], x, args)


def _draw_kernel(kind: str, seed: int, *, differences: bool = False) -> Values:
    """Draw one parameter set of a kind, inside the domain core reports where it reports one.

    ``true_voigt`` reports ``gamma_over_sigma_range``: ``gamma`` is ``sigma`` times a ratio
    from that range (`_voigt_ratio`), whose floor depends on the check (`_voigt_floor`).

    Args:
        kind (str): The kind.
        seed (int): The seed of the draw.
        differences (bool): Whether the set serves the difference check.

    Returns:
        Values: The values by parameter name.
    """
    rng = np.random.default_rng([seed, BUILT_KINDS.index(kind)])
    values = {name: float(rng.uniform(*span)) for name, span in _RANGES[kind].items()}
    probe = {**values, "gamma": 0.0} if kind == "true_voigt" else values
    meta, _ = kernel_jacobian(kind, probe, X)
    if meta.validity is not None:
        low, high = meta.validity.gamma_over_sigma_range
        floor = _voigt_floor(low, high, differences=differences)
        values["gamma"] = values["sigma"] * _voigt_ratio(rng, seed, floor, high)
    return values


#: The lowest Voigt ratio of the kernel check: its oracle ``mpmath.diff`` takes a central step of
#: 2^-113 ≈ 9.6e-35 at 30 digits, 24 orders below the smallest ``gamma`` (0.3 · 1e-9), and core
#: and the oracle agree to 1.84e-15 down to this ratio. Ratio 0 stays out: there the
#: step straddles the kink of ``|gamma|`` at 0 and the central difference is 0.
VOIGT_ORACLE_FLOOR: Final = 1e-9
#: Decades below the top of core's ``gamma_over_sigma_range`` that the Voigt ratio of the
#: difference check spans.
VOIGT_DECADES: Final = 3


def _voigt_floor(low: float, high: float, *, differences: bool) -> float:
    """Return the lowest ``gamma / sigma`` ratio drawn for a check.

    Core reports the range ``[0, 4]``, unbounded in decades. The kernel check reaches down to
    `VOIGT_ORACLE_FLOOR`. The difference check stops `VOIGT_DECADES` below the top, at 4e-3: it
    keeps ``gamma`` (at least 0.3 · 4e-3 = 1.2e-3) far above the step 1e-6 of its central
    differences, which below ``gamma = 1e-6`` would straddle the kink of ``|gamma|`` at 0.

    Args:
        low (float): The lower end core reports.
        high (float): The upper end core reports.
        differences (bool): Whether the floor serves the difference check.

    Returns:
        float: The floor.
    """
    return max(low, high * 10.0**-VOIGT_DECADES if differences else VOIGT_ORACLE_FLOOR)


def _voigt_ratio(rng: np.random.Generator, seed: int, floor: float, high: float) -> float:
    """Return the ``gamma / sigma`` ratio of one ``true_voigt`` set.

    The ratio is drawn log-uniformly from ``[floor, high]``; set 0 sits at the lower end and
    set 2 at the upper end, so both ends are judged.

    Args:
        rng (np.random.Generator): The set's generator.
        seed (int): The set, 0 to `SETS_PER_KIND` - 1.
        floor (float): The lower end of the draw (`_voigt_floor`).
        high (float): The upper end core reports.

    Returns:
        float: The ratio.
    """
    drawn = math.exp(float(rng.uniform(math.log(floor), math.log(high))))
    return {0: floor, SETS_PER_KIND - 1: high}.get(seed, drawn)


@pytest.mark.parametrize("seed", range(SETS_PER_KIND))
@pytest.mark.parametrize("kind", BUILT_KINDS)
def test_core_kernel_jacobian_equals_the_sympy_and_mpmath_oracle(kind: str, seed: int) -> None:
    """Kernel check: every built kind, 3 seeded sets, 1001 points, 1e-12 against the oracle.

    The oracle's curve equals core's curve first (to 1e-12), so the oracle transcribes the
    kernel core evaluates. Where core reports a validity domain, every set lies inside it.

    Args:
        kind (str): A kind of `BUILT_KINDS`.
        seed (int): The parameter set.
    """
    values = _draw_kernel(kind, seed)
    meta, jacobian = kernel_jacobian(kind, values, X)
    assert meta.kind == kind
    assert meta.method == "analytic"
    assert meta.validity is None or meta.validity.inside, f"{kind} set {seed} is outside"
    if kind == "true_voigt":
        curve, want = _voigt_kernel(values, X)
    else:
        curve, want = _sympy_kernel(kind, values, X)
    leaf = kernel_leaf("k", kind)
    named = {f"k.{name}": value for name, value in values.items()}
    _assert_close(kernel_curves((leaf,), X, named)["k"], curve, RTOL, f"{kind} curve")
    ordered = [meta.param_names.index(name) for name in values]
    _assert_columns(jacobian[:, ordered], want, f"{kind} set {seed}")


@pytest.mark.parametrize("kind", BUILT_KINDS)
def test_only_true_voigt_reports_a_validity_domain(kind: str) -> None:
    """The kernel check draws inside core's domain; only ``true_voigt`` reports one today.

    The other kinds use the test ranges of `_RANGES` until core reports a domain;
    once it does, this fails and the kind must be drawn inside that domain instead.

    Args:
        kind (str): A built kind.
    """
    meta, _ = kernel_jacobian(kind, _draw_kernel(kind, 0), X)
    reports = meta.validity is not None
    assert reports == (kind not in TEST_RANGE_KINDS), (
        f"{kind}: core reports a domain {reports}; update TEST_RANGE_KINDS and the draw"
    )
    assert set(TEST_RANGE_KINDS) == set(BUILT_KINDS) - {"true_voigt"}


@pytest.mark.parametrize(
    ("check", "floor", "below", "share"),
    [("kernel", 1e-9, 4e-5, 0.35), ("difference", 4e-3, 4e-2, 0.2)],
)
def test_the_voigt_ratios_hit_both_ends_and_are_log_uniform(
    check: str, floor: float, below: float, share: float
) -> None:
    """Sets 0 and 2 sit at the check's floor and at 4; the drawn set 1 is log-uniform.

    For the drawn set, 300 generators put at least ``share`` of the ratios below ``below``:
    log-uniform over ``[1e-9, 4]`` puts 48 % below 4e-5, over ``[4e-3, 4]`` a third below
    4e-2; a linear draw over ``[0, 4]`` puts 1e-5 and 1 % there.

    Args:
        check (str): The check the sets serve, ``kernel`` or ``difference``.
        floor (float): The check's lowest ratio.
        below (float): The ratio the share is counted under.
        share (float): The least share below ``below``.
    """
    sets = [
        _draw_kernel("true_voigt", seed, differences=check == "difference")
        for seed in range(SETS_PER_KIND)
    ]
    ratios = [values["gamma"] / values["sigma"] for values in sets]
    assert ratios[0] == pytest.approx(floor, rel=1e-12), ratios
    assert ratios[-1] == pytest.approx(4.0, rel=1e-12), ratios
    assert floor <= ratios[1] <= 4.0, ratios
    drawn = [_voigt_ratio(np.random.default_rng(seed), 1, floor, 4.0) for seed in range(300)]
    found = sum(ratio < below for ratio in drawn) / len(drawn)
    assert found >= share, found


def test_a_kind_without_a_core_jacobian_is_refused() -> None:
    """The one kernel without an exact derivative in core is a `FitError`, not a silent zero."""
    leaf = kernel_leaf("m", "exp_gaussian")
    values = {f"m.{name}": 1.0 for name in ("amplitude", "center", "sigma", "gamma")}
    with pytest.raises(FitError, match="kernel Jacobian"):
        kernel_partials((leaf,), X, values)


def test_kernel_partials_need_every_parameter_value() -> None:
    """A missing value is named before core is called."""
    with pytest.raises(FitError, match=r"no value for 'k\.sigma'"):
        kernel_partials(
            (kernel_leaf("k", "gaussian"),), X, {_q("k", "amplitude"): 1.0, _q("k", "center"): 0.0}
        )


@pytest.mark.parametrize("kind", BUILT_KINDS)
def test_kernel_partial_i_is_core_column_of_kernel_parameter_i(kind: str) -> None:
    """``kernel_partial(leaf, i)`` evaluates to core's Jacobian column of kernel parameter ``i``.

    The columns of a kind are pairwise distinct, so a wrong index cannot give the right column.

    Args:
        kind (str): A built kind.
    """
    spec = kernel_spec(kind)
    assert spec is not None
    values = _draw_kernel(kind, 0)
    meta, jacobian = kernel_jacobian(kind, values, X)
    leaf = kernel_leaf("k", kind)
    named = {_q("k", name): value for name, value in values.items()}
    columns = [jacobian[:, meta.param_names.index(name)] for name in spec.parameters]
    for index, column in enumerate(columns):
        partial = apply("kernel_partial", leaf, const(float(index)))
        got = evaluate(partial, axes={"x": X}, values=named, partials=kernel_partials)
        np.testing.assert_array_equal(got, column, err_msg=f"{kind} index {index}")
        others = columns[:index] + columns[index + 1 :]
        assert all(not np.array_equal(column, other) for other in others), f"{kind} {index}"


_PARAMETERS: Final = ("t1.a", "t1.w", "t2.k")
_UNARY: Final = ("negative", "exp", "log", "sin", "cos", "sqrt", "abs", "sign", "erf")
_BINARY: Final = ("subtract", "divide", "pow")
_VARIADIC: Final = ("add", "multiply")
_OPS: Final = (*_UNARY, *_BINARY, *_VARIADIC, *_VARIADIC, "where")
_EXPONENTS: Final = (-2.0, -1.0, 0.5, 1.5, 2.0, 3.0)
#: The largest magnitude of an intermediate value or derivative of a differentiable tree.
_LARGEST: Final = 1e6
#: Evaluation points of the axis per tree.
_TREE_POINTS: Final = 6


class NotDifferentiableError(ValueError):
    """The tree is not differentiable at the drawn points with the margin `MARGIN`."""


class MultiDual:
    """A forward multi-dual number: a value and its gradient over every parameter.

    Attributes:
        value (Vector): The value at every point.
        grad (Matrix): Parameters by points.
        scale (float): The largest magnitude of this value and of every intermediate value
            it was computed from, the gauge of float64 rounding in the tree.
    """

    def __init__(self, value: npt.ArrayLike, grad: npt.ArrayLike) -> None:
        """Store a value and gradient, refusing anything not finite or too large.

        Args:
            value (npt.ArrayLike): The value.
            grad (npt.ArrayLike): The gradient.

        Raises:
            NotDifferentiableError: A value or derivative is not finite or above `_LARGEST`.
        """
        self.value: Vector = np.broadcast_to(np.asarray(value, dtype=np.float64), (_TREE_POINTS,))
        self.grad: Matrix = np.broadcast_to(
            np.asarray(grad, dtype=np.float64), (len(_PARAMETERS), _TREE_POINTS)
        )
        if not (np.all(np.abs(self.value) <= _LARGEST) and np.all(np.abs(self.grad) <= _LARGEST)):
            raise NotDifferentiableError
        self.scale: float = float(np.max(np.abs(self.value)))

    def depends(self) -> bool:
        """Tell whether any gradient entry is non-zero.

        Returns:
            bool: True when the number reads a parameter.
        """
        return bool(np.any(self.grad != 0.0))


def _away(value: Vector, *, positive: bool = False) -> None:
    """Refuse a value within `MARGIN` of zero, or not above it when ``positive``.

    Args:
        value (Vector): The operand.
        positive (bool): Whether the operand must exceed `MARGIN`.

    Raises:
        NotDifferentiableError: The operand is too close to the switching or singular set.
    """
    near = value < MARGIN if positive else np.abs(value) < MARGIN
    if np.any(near):
        raise NotDifferentiableError


def _dual_pow(a: MultiDual, b: MultiDual, exponent: float | None) -> MultiDual:
    """Raise a multi-dual to a power.

    Args:
        a (MultiDual): The base.
        b (MultiDual): The exponent.
        exponent (float | None): The exponent when it is a constant leaf.

    Returns:
        MultiDual: The power.
    """
    integral = exponent is not None and float(exponent).is_integer()
    if exponent is not None and integral and exponent < 0:
        _away(a.value)
    if not integral:
        _away(a.value, positive=True)
    value = np.power(a.value, b.value)
    grad = b.value * np.power(a.value, b.value - 1.0) * a.grad
    if b.depends():
        grad = grad + value * np.log(a.value) * b.grad
    return MultiDual(value, grad)


def _dual_unary(op: str, a: MultiDual) -> MultiDual:
    """Apply a one-operand op to a multi-dual number.

    Args:
        op (str): The op.
        a (MultiDual): The operand.

    Returns:
        MultiDual: The result.
    """
    if op in {"log", "sqrt"}:
        _away(a.value, positive=True)
    if op in {"abs", "sign"}:
        _away(a.value)
    v, g = a.value, a.grad
    rules: dict[str, Callable[[], tuple[npt.ArrayLike, npt.ArrayLike]]] = {
        "negative": lambda: (-v, -g),
        "exp": lambda: (np.exp(v), np.exp(v) * g),
        "log": lambda: (np.log(v), g / v),
        "sin": lambda: (np.sin(v), np.cos(v) * g),
        "cos": lambda: (np.cos(v), -np.sin(v) * g),
        "sqrt": lambda: (np.sqrt(v), g / (2.0 * np.sqrt(v))),
        "abs": lambda: (np.abs(v), np.sign(v) * g),
        "sign": lambda: (np.sign(v), 0.0 * g),
        "erf": lambda: (
            np.array([math.erf(item) for item in v]),
            2.0 / math.sqrt(math.pi) * np.exp(-v * v) * g,
        ),
    }
    return MultiDual(*rules[op]())


def _dual_nary(op: str, args: list[MultiDual]) -> MultiDual:
    """Apply ``add``, ``multiply``, ``subtract`` or ``divide`` to multi-dual numbers.

    Args:
        op (str): The op.
        args (list[MultiDual]): The operands.

    Returns:
        MultiDual: The result.
    """
    if op == "add":
        return MultiDual(sum(a.value for a in args), sum(a.grad for a in args))
    if op == "subtract":
        return MultiDual(args[0].value - args[1].value, args[0].grad - args[1].grad)
    if op == "divide":
        top, bottom = args
        _away(bottom.value)
        quotient = top.value / bottom.value
        return MultiDual(quotient, (top.grad - quotient * bottom.grad) / bottom.value)
    value = args[0].value
    grad = args[0].grad
    for a in args[1:]:
        grad = grad * a.value + value * a.grad
        value = value * a.value
    return MultiDual(value, grad)


def _dual(node: Node, x: Vector, values: Mapping[str, float]) -> MultiDual:
    """Evaluate a tree in forward multi-dual numbers, refusing non-differentiable points.

    Args:
        node (Node): The tree.
        x (Vector): The axis points.
        values (Mapping[str, float]): The parameter values.

    Returns:
        MultiDual: The value and gradient of the tree; its ``scale`` covers every operand.
    """
    if isinstance(node, ConstNode):
        return MultiDual(node.value, 0.0)
    if isinstance(node, AxisNode):
        return MultiDual(x, 0.0)
    if isinstance(node, ParamNode):
        seed = np.zeros((len(_PARAMETERS), 1))
        seed[_PARAMETERS.index(node.name), 0] = 1.0
        return MultiDual(values[node.name], seed)
    assert isinstance(node, OpNode)
    if node.op == "where":
        condition, left, right = node.args
        assert isinstance(condition, OpNode)
        lhs, rhs = (_dual(arg, x, values) for arg in condition.args)
        _away(lhs.value - rhs.value)
        mask = lhs.value > rhs.value if condition.op == "greater" else lhs.value >= rhs.value
        args = [lhs, rhs, _dual(left, x, values), _dual(right, x, values)]
        a, b = args[2], args[3]
        result = MultiDual(np.where(mask, a.value, b.value), np.where(mask, a.grad, b.grad))
    else:
        args = [_dual(arg, x, values) for arg in node.args]
        result = _dual_op(node, args)
    result.scale = max(result.scale, *(arg.scale for arg in args))
    return result


def _dual_op(node: OpNode, args: list[MultiDual]) -> MultiDual:
    """Apply one op other than ``where`` to multi-dual operands.

    Args:
        node (OpNode): The op node.
        args (list[MultiDual]): Its evaluated operands.

    Returns:
        MultiDual: The result.
    """
    if node.op == "pow":
        exponent = node.args[1]
        return _dual_pow(*args, exponent.value if isinstance(exponent, ConstNode) else None)
    if node.op in _UNARY:
        return _dual_unary(node.op, args[0])
    return _dual_nary(node.op, args)


def _leaf(rng: np.random.Generator) -> Node:
    """Draw a leaf: the axis, a parameter or a constant in [-3, 3].

    Args:
        rng (np.random.Generator): The generator.

    Returns:
        Node: The leaf.
    """
    pick = rng.random()
    if pick < 0.25:
        return AxisNode(name="x")
    if pick < 0.7:
        return ParamNode(name=_PARAMETERS[rng.integers(len(_PARAMETERS))])
    return const(round(float(rng.uniform(-3.0, 3.0)), 3))


def _tree(rng: np.random.Generator, depth: int) -> Node:
    """Draw a subtree over the v0.1 algebra ops, at most ``depth`` op levels deep.

    Args:
        rng (np.random.Generator): The generator.
        depth (int): Op levels left.

    Returns:
        Node: The subtree.
    """
    if depth == 0 or rng.random() < 0.25:
        return _leaf(rng)
    op = _OPS[rng.integers(len(_OPS))]
    if op == "where" and depth == 1:
        op = "add"
    if op == "where":
        comparison = ("greater", "greater_equal")[rng.integers(2)]
        condition = apply(comparison, _tree(rng, depth - 2), _tree(rng, depth - 2))
        return apply(op, condition, _tree(rng, depth - 1), _tree(rng, depth - 1))
    if op == "pow" and rng.random() < 0.5:
        return apply(op, _tree(rng, depth - 1), const(_EXPONENTS[rng.integers(len(_EXPONENTS))]))
    count = 1 if op in _UNARY else 2 if op in _BINARY else int(rng.integers(2, 4))
    return apply(op, *(_tree(rng, depth - 1) for _ in range(count)))


class TreeCase:
    """The first differentiable tree of one seed, with its evaluation point.

    Attributes:
        seed (int): The seed.
        tree (Node): The tree.
        x (Vector): The axis points.
        values (Values): The parameter values.
        oracle (MultiDual): The multi-dual value and gradient.
        without_parameter (int): Trees redrawn because they read no parameter.
        exhausted (int): Trees redrawn because all 20 of their point draws failed.
        failed_draws (int): Point draws that failed, over every tree of the seed.
    """

    def __init__(self, seed: int) -> None:
        """Draw trees and points from the seed's stream until one is differentiable.

        A tree without a parameter is redrawn, and so is a tree whose 20 point draws all fail;
        a point draw fails when `MultiDual` refuses a value or derivative (not finite or above
        `_LARGEST`) or `_away` refuses an operand within `MARGIN` of 0, or below `MARGIN` where
        it must be positive (``log``, ``sqrt``, the base of a non-integral or non-constant
        power), also in the untaken branch of a ``where``. The redraws are counted on the
        case, and `test_the_tree_generator_rejects_the_recorded_counts` pins their sums over
        seeds 0-999 (`REJECTIONS`). No other filter applies, so the tree check
        takes every seed's first differentiable draw.

        Args:
            seed (int): The seed.
        """
        rng = np.random.default_rng(seed)
        self.seed = seed
        self.without_parameter = self.exhausted = self.failed_draws = 0
        while True:
            tree = _tree(rng, MAX_DEPTH)
            if not free_parameters(tree):
                self.without_parameter += 1
                continue
            for _ in range(20):
                x = rng.uniform(-2.0, 2.0, _TREE_POINTS)
                values = {name: float(rng.uniform(-2.0, 2.0)) for name in _PARAMETERS}
                try:
                    with np.errstate(all="ignore"):
                        oracle = _dual(tree, x, values)
                except NotDifferentiableError:
                    self.failed_draws += 1
                    continue
                self.tree, self.x, self.values, self.oracle = tree, x, values, oracle
                return
            self.exhausted += 1


#: Float64 machine epsilon.
_EPS: Final = float(np.finfo(np.float64).eps)
#: Digits of the central differences of the trees: enough that ``f(p ± h)`` differ by far more
#: than their rounding even where ``f`` is near 1 and ``∂f`` is 1e-46 (a saturated ``erf``).
CD_DPS: Final = 100
#: Digits of the kernel central differences: kernel values are O(1) on the grid, so 40 digits
#: put the rounding of a difference 28 orders below a column, at a third of the Voigt cost.
KERNEL_CD_DPS: Final = 40


def _step(value: float) -> float:
    """Return the central-difference step ``h = 1e-6·max(1, |p|)``.

    Args:
        value (float): The parameter value.

    Returns:
        float: The step.
    """
    return 1e-6 * max(1.0, abs(value))


type MpPoint = dict[str, MpReal]
"""Parameter values in mpmath, by name."""

#: The one-operand ops of the algebra in mpmath.
_MP_UNARY: Final[dict[str, Callable[[MpReal], MpReal]]] = {
    "negative": lambda a: -a,
    "exp": mpmath.exp,
    "log": mpmath.log,
    "sin": mpmath.sin,
    "cos": mpmath.cos,
    "sqrt": mpmath.sqrt,
    "abs": abs,
    "sign": mpmath.sign,
    "erf": mpmath.erf,
}


def _mp_op(op: str, args: list[MpReal]) -> MpReal:
    """Apply an algebra op other than ``where`` to mpmath operands.

    Args:
        op (str): The op.
        args (list[MpReal]): The operands.

    Returns:
        MpReal: The result at the working precision.
    """
    if op in _MP_UNARY:
        return _MP_UNARY[op](args[0])
    binary: dict[str, Callable[[], MpReal]] = {
        "add": lambda: mpmath.fsum(args),
        "subtract": lambda: args[0] - args[1],
        "divide": lambda: args[0] / args[1],
        "pow": lambda: mpmath.power(args[0], args[1]),
        "multiply": lambda: mpmath.fprod(args),
    }
    value = binary[op]()
    assert isinstance(value, _mpf)
    return value


def _mp_tree(node: Node, x: MpReal, values: MpPoint) -> MpReal:
    """Evaluate a random tree at one axis point in mpmath, independently of sf-ir's evaluator.

    Args:
        node (Node): The tree.
        x (MpReal): The axis point.
        values (MpPoint): The parameter values.

    Returns:
        MpReal: The value at the working precision.
    """
    if isinstance(node, ConstNode):
        return mpmath.mpf(node.value)
    if isinstance(node, AxisNode):
        return x
    if isinstance(node, ParamNode):
        return values[node.name]
    assert isinstance(node, OpNode)
    if node.op == "where":
        condition, left, right = node.args
        assert isinstance(condition, OpNode)
        lhs, rhs = (_mp_tree(arg, x, values) for arg in condition.args)
        taken = lhs > rhs if condition.op == "greater" else lhs >= rhs
        return _mp_tree(left if taken else right, x, values)
    return _mp_op(node.op, [_mp_tree(arg, x, values) for arg in node.args])


def mp_central(
    at: Callable[[MpPoint], Sequence[MpReal]], values: Values, name: str, dps: int = CD_DPS
) -> Vector:
    r"""Return the central difference in ``name``, free of float64 rounding.

    With :math:`h = 10^{-6}\max(1, |p|)` and :math:`D(h) = (f(p + h) - f(p - h)) / 2h`, both
    evaluated at ``dps`` digits, the oracle is the Richardson combination
    :math:`(4 D(h/2) - D(h)) / 3`. It removes the :math:`h^2 f^{(3)} / 6` truncation term of
    :math:`D(h)`, which at this :math:`h` alone exceeds 1e-6 of the column on three of
    the 1000 trees (up to 3.3e-5), and leaves an :math:`O(h^4)` error. The result is rounded
    to float64 once.

    Args:
        at (Callable[[MpPoint], Sequence[MpReal]]): The function at every point, of the values.
        values (Values): The point.
        name (str): The parameter.
        dps (int): The working digits.

    Returns:
        Vector: The difference at every point.
    """
    with mpmath.workdps(dps):
        base = {key: mpmath.mpf(value) for key, value in values.items()}
        step = mpmath.mpf(_step(values[name]))

        def difference(h: MpReal) -> list[MpReal]:
            up = at({**base, name: base[name] + h})
            down = at({**base, name: base[name] - h})
            return [(high - low) / (2 * h) for high, low in zip(up, down, strict=True)]

        coarse, fine = difference(step), difference(step / 2)
        return np.asarray(
            [float((4 * f - c) / 3) for f, c in zip(fine, coarse, strict=True)], dtype=np.float64
        )


def _mp_tree_at(tree: Node, x: Vector) -> Callable[[MpPoint], list[MpReal]]:
    """Return the mpmath evaluation of a tree at fixed axis points, by parameter values.

    Args:
        tree (Node): The tree.
        x (Vector): The axis points.

    Returns:
        Callable[[MpPoint], list[MpReal]]: The function of the parameter values.
    """

    def at(values: MpPoint) -> list[MpReal]:
        return [_mp_tree(tree, mpmath.mpf(float(point)), values) for point in x]

    return at


_CASES: dict[int, TreeCase] = {}


def tree_case(seed: int) -> TreeCase:
    """Return the cached case of one seed.

    Args:
        seed (int): The seed.

    Returns:
        TreeCase: The case.
    """
    if seed not in _CASES:
        _CASES[seed] = TreeCase(seed)
    return _CASES[seed]


def _chunks(size: int) -> Iterator[range]:
    """Split the tree seeds into ranges of ``size``, for parallel test items.

    Args:
        size (int): Seeds per chunk.

    Yields:
        range: One chunk.
    """
    for start in range(0, len(TREE_SEEDS), size):
        yield TREE_SEEDS[start : start + size]


_SEED_CHUNKS: Final = tuple(_chunks(100))


def _symbolic(case: TreeCase, result: Derivatives, name: str) -> Vector:
    """Evaluate one symbolic partial derivative of a case at its points.

    Args:
        case (TreeCase): The case.
        result (Derivatives): Its derivatives.
        name (str): The parameter.

    Returns:
        Vector: The derivative at every point.
    """
    return _value(result.partials[name], case)


@pytest.mark.parametrize("seeds", _SEED_CHUNKS, ids=[f"seeds{r.start}" for r in _SEED_CHUNKS])
def test_symbolic_derivatives_equal_the_multi_dual_oracle(seeds: range) -> None:
    """Tree check: 1000 random trees, every parameter, 1e-12 against multi-dual numbers.

    Args:
        seeds (range): A chunk of the seeds 0-999.
    """
    compared = 0
    for seed in seeds:
        case = tree_case(seed)
        result = derivatives(case.tree, _PARAMETERS)
        for index, name in enumerate(_PARAMETERS):
            label = f"seed {seed}, d/d{name}"
            _assert_close(_symbolic(case, result, name), case.oracle.grad[index], RTOL, label)
        compared += 1
    assert compared == len(seeds)


#: The redraws of `TreeCase` summed over seeds 0-999: trees without a parameter,
#: trees whose 20 point draws all failed, failed point draws, and seeds whose first point draw
#: of their first tree with a parameter succeeded.
REJECTIONS: Final = {
    "without_parameter": 524,
    "exhausted": 499,
    "failed_draws": 11103,
    "first_draw": 498,
}


def test_the_tree_generator_rejects_the_recorded_counts() -> None:
    """The generator's redraws over seeds 0-999 hold the recorded counts.

    A change to the generator, the margins or `MultiDual`'s refusals moves them and fails
    here, so the recorded counts have a source.
    """
    cases = [tree_case(seed) for seed in TREE_SEEDS]
    found = {
        "without_parameter": sum(case.without_parameter for case in cases),
        "exhausted": sum(case.exhausted for case in cases),
        "failed_draws": sum(case.failed_draws for case in cases),
        "first_draw": sum(case.failed_draws == 0 for case in cases),
    }
    assert found == REJECTIONS


def test_the_tree_seeds_are_0_to_999_at_depth_6() -> None:
    """The chunks hold every seed 0-999 once; every tree stays within depth 6."""
    assert [seed for chunk in _SEED_CHUNKS for seed in chunk] == list(range(1000))
    assert max(_depth(tree_case(seed).tree) for seed in TREE_SEEDS) <= MAX_DEPTH


#: The least number of occurrences, over the 1000 trees, of every rule with an operand that
#: reads a parameter: a rule wrong on a fifth of its operand values escapes 20 independent
#: occurrences with probability 0.8^20 ≈ 1 %.
RULE_FLOOR: Final = 20
#: The special forms of `Census`.
_SPECIAL_FORMS: Final = ("pow_exponent", "where_branches", "divide_divisor")


class Census(BaseModel):
    """What the 1000 random trees exercise.

    Attributes:
        depths (dict[int, int]): Trees by depth.
        ops (dict[str, int]): By algebra op, its occurrences with an operand that reads a
            parameter.
        special (dict[str, int]): Occurrences of ``pow`` whose exponent reads a parameter,
            ``where`` whose two branches both do and ``divide`` whose divisor does.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    depths: dict[int, int]
    ops: dict[str, int]
    special: dict[str, int]


def _reads(node: Node) -> bool:
    """Tell whether a subtree reads a parameter.

    Args:
        node (Node): The subtree.

    Returns:
        bool: True when it holds a parameter leaf.
    """
    return bool(free_parameters(node))


def _special(node: OpNode) -> str | None:
    """Name the special form a node takes, if any (see `Census`).

    Args:
        node (OpNode): The op node.

    Returns:
        str | None: ``pow_exponent``, ``where_branches``, ``divide_divisor`` or None.
    """
    if node.op == "pow" and _reads(node.args[1]):
        return "pow_exponent"
    if node.op == "where" and _reads(node.args[1]) and _reads(node.args[2]):
        return "where_branches"
    if node.op == "divide" and _reads(node.args[1]):
        return "divide_divisor"
    return None


def census() -> Census:
    """Count depths, ops and special forms over the first differentiable tree of each seed.

    Returns:
        Census: The counts; every op of `ALGEBRA_OPS` and every special form has an entry.
    """
    depths: Counter[int] = Counter()
    ops: Counter[str] = Counter({spec.name: 0 for spec in ALGEBRA_OPS})
    special: Counter[str] = Counter(dict.fromkeys(_SPECIAL_FORMS, 0))
    for seed in TREE_SEEDS:
        tree = tree_case(seed).tree
        depths[_depth(tree)] += 1
        for node in _identities([tree])[2]:
            if isinstance(node, OpNode) and any(_reads(arg) for arg in node.args):
                ops[node.op] += 1
                form = _special(node)
                if form is not None:
                    special[form] += 1
    return Census(depths=dict(depths), ops=dict(ops), special=dict(special))


def test_the_trees_exercise_every_rule_with_a_parameter_operand() -> None:
    """Census of the random trees: median depth above 2, every rule at least `RULE_FLOOR` times.

    The op list is `ALGEBRA_OPS`, so an op added to the algebra without the generator drawing
    it fails here.
    """
    found = census()
    depths = [depth for depth, count in sorted(found.depths.items()) for _ in range(count)]
    assert len(depths) == len(TREE_SEEDS)
    assert statistics.median(depths) > 2, found.depths
    assert max(depths) <= MAX_DEPTH
    rare = {op: count for op, count in found.ops.items() if count < RULE_FLOOR}
    assert not rare, f"rules below {RULE_FLOOR}: {rare}"
    assert set(found.special) == set(_SPECIAL_FORMS)
    assert min(found.special.values()) >= RULE_FLOOR, found.special


def _depth(node: Node) -> int:
    """Return the number of op levels of a tree.

    Args:
        node (Node): The tree.

    Returns:
        int: 0 for a leaf.
    """
    if not isinstance(node, OpNode):
        return 0
    return 1 + max(_depth(arg) for arg in node.args)


def _central(
    evaluate_at: Callable[[Values], Vector], values: Values, name: str, step: float | None = None
) -> tuple[Vector, float]:
    """Return the central difference of a function in one parameter and the step used.

    Args:
        evaluate_at (Callable[[Values], Vector]): The function of the parameter values.
        values (Values): The point.
        name (str): The parameter.
        step (float | None): The step; ``h = 1e-6·max(1, |p|)`` by default.

    Returns:
        tuple[Vector, float]: The difference quotient and the step.
    """
    step = _step(values[name]) if step is None else step
    up = evaluate_at({**values, name: values[name] + step})
    down = evaluate_at({**values, name: values[name] - step})
    return (up - down) / (2.0 * step), step


@pytest.mark.parametrize("seeds", _SEED_CHUNKS, ids=[f"seeds{r.start}" for r in _SEED_CHUNKS])
def test_symbolic_derivatives_equal_central_differences(seeds: range) -> None:
    """Difference check: every random tree against central differences, column norm 1e-6.

    The differences are taken at `CD_DPS` digits (`mp_central`), and every column is judged
    by the rule of its class (`_judge_tree_column`).

    Args:
        seeds (range): A chunk of the seeds 0-999.
    """
    for seed in seeds:
        case = tree_case(seed)
        result = derivatives(case.tree, _PARAMETERS)
        at = _mp_tree_at(case.tree, case.x)
        for name in _PARAMETERS:
            quotient = mp_central(at, case.values, name)
            _judge_tree_column(result.partials[name], case, quotient, f"seed {seed}, d/d{name}")


type TreeColumn = Literal["structural zero", "float64 zero", "measured"]
"""The class of a tree column, which decides its rule in `_judge_tree_column`."""

#: The rounding unit of the `CD_DPS`-digit evaluation.
_MP_EPS: Final = 10.0**-CD_DPS


def _is_zero_constant(node: Node) -> bool:
    """Tell whether a symbolic partial derivative is the constant 0.

    Args:
        node (Node): The partial derivative.

    Returns:
        bool: True for a ``const`` node of value 0.
    """
    return isinstance(node, ConstNode) and node.value == 0.0


def _value(partial: Node, case: TreeCase) -> Vector:
    """Evaluate a symbolic partial derivative of a case in float64 at its points.

    Args:
        partial (Node): The partial derivative.
        case (TreeCase): The case.

    Returns:
        Vector: The derivative at every point.
    """
    value = evaluate(partial, axes={"x": case.x}, values=case.values)
    return np.broadcast_to(value, case.x.shape)


def _mp_partial(partial: Node, case: TreeCase) -> Vector:
    """Evaluate a symbolic partial derivative of a case at `CD_DPS` digits, rounded once.

    Args:
        partial (Node): The partial derivative.
        case (TreeCase): The case.

    Returns:
        Vector: The derivative at every point.
    """
    with mpmath.workdps(CD_DPS):
        values: MpPoint = {name: mpmath.mpf(value) for name, value in case.values.items()}
        return np.asarray(
            [float(_mp_tree(partial, mpmath.mpf(float(point)), values)) for point in case.x],
            dtype=np.float64,
        )


def _tree_column(partial: Node, case: TreeCase) -> TreeColumn:
    """Classify one tree column by its symbolic partial derivative.

    Args:
        partial (Node): The partial derivative.
        case (TreeCase): The case.

    Returns:
        TreeColumn: ``structural zero`` for the constant 0; ``float64 zero`` for any other
            partial whose float64 value is 0 at every point, which has no column scale;
            ``measured`` otherwise.
    """
    if _is_zero_constant(partial):
        return "structural zero"
    if np.all(_value(partial, case) == 0.0):
        return "float64 zero"
    return "measured"


def _judge_tree_column(partial: Node, case: TreeCase, quotient: Vector, label: str) -> TreeColumn:
    r"""Assert the difference check on one tree column by the rule of its class.

    The rounding gauge of float64 is :math:`\epsilon\,s`, with :math:`s` the tree's largest
    intermediate value (`MultiDual.scale`); that of the `CD_DPS`-digit evaluation is
    :math:`10^{-100} s`.

    - ``structural zero``: the partial is the constant 0, which is 0 at any precision, so
      :math:`|D| \le 10^{-100} s` at every point: the bound of the ``float64 zero`` class with
      :math:`\partial f = 0`. All 1655 such columns have :math:`D = 0` exactly; a constant 0
      planted for a partial that float64 cancels (`CANCELLED_COLUMNS`) fails it.
    - ``float64 zero``: the partial is not the constant 0 but is 0 in float64 at every point,
      either because its exact value is 0 there (``x / x``, ``log(1)``, an untaken ``where``
      branch) or because float64 cancels it. Then :math:`|D| < \epsilon s` explains the 0, and
      the partial evaluated at `CD_DPS` digits meets the pointwise bound with the absolute term
      :math:`10^{-100} s`, the rounding of that evaluation, so its sign and size are judged.
    - ``measured``: the column norm and the pointwise bound of `_assert_pointwise`.

    Args:
        partial (Node): The symbolic partial derivative.
        case (TreeCase): The case.
        quotient (Vector): The `mp_central` reference ``D``.
        label (str): The seed and parameter, for the failure message.

    Returns:
        TreeColumn: The class the column was judged by.
    """
    kind = _tree_column(partial, case)
    rounding = _EPS * case.oracle.scale
    if kind == "measured":
        symbolic = _value(partial, case)
        _assert_column_norm(quotient, symbolic, CD_RTOL, label)
        _assert_pointwise(symbolic, quotient, CD_RTOL, label)
        return kind
    largest = float(np.max(np.abs(quotient)))
    if kind == "structural zero":
        digits = _MP_EPS * case.oracle.scale
        assert largest <= digits, f"{label}: {kind} column, |D| = {largest:.3g} above 1e-100·scale"
        return kind
    assert largest < rounding, f"{label}: {kind} column, |D| = {largest:.3g} not below eps·scale"
    _assert_at_digits(_mp_partial(partial, case), quotient, case.oracle.scale, label)
    return kind


def _assert_at_digits(precise: Vector, quotient: Vector, scale: float, label: str) -> None:
    r"""Assert ``|∂f - D| <= 1e-6·|D| + 10^-100·scale`` at every point, ``∂f`` at 100 digits.

    The bound of `_assert_pointwise` plus the rounding of the `CD_DPS`-digit evaluation, which
    one column needs: seed 628 ``d/dt2.k`` is ``a^2 w (-0.187)`` differentiated in ``k``, 0
    exactly, and evaluates to -3.6e-102 against ``D = 0``.

    Args:
        precise (Vector): The partial derivative evaluated at `CD_DPS` digits (`_mp_partial`).
        quotient (Vector): The `mp_central` reference.
        scale (float): The tree's largest intermediate value.
        label (str): The seed and parameter, for the failure message.
    """
    excess = np.abs(precise - quotient) - (CD_RTOL * np.abs(quotient) + _MP_EPS * scale)
    worst = int(np.argmax(excess))
    assert np.all(excess <= 0.0), (
        f"{label} at {CD_DPS} digits: point {worst}: got {precise[worst]!r}, "
        f"reference {quotient[worst]!r}"
    )


#: The tree columns by class over seeds 0-999: 1366 of the
#: structural zeros do not read the parameter, 289 do; every structural zero has ``D = 0``.
TREE_COLUMNS: Final[dict[TreeColumn, int]] = {
    "structural zero": 1655,
    "float64 zero": 93,
    "measured": 1252,
}
#: The ``float64 zero`` columns whose 100-digit difference is not 0: float64 cancels them
#: (seed 644: ``erf(-6.3275)`` rounds to -1; seed 760: ``a - 1.0 + 1.0`` with ``a`` 1.6e-18).
CANCELLED_COLUMNS: Final = frozenset({(644, "t1.a"), (644, "t1.w"), (644, "t2.k"), (760, "t2.k")})


def test_the_tree_columns_are_counted_by_class() -> None:
    """The classes of `_judge_tree_column` hold the measured counts; no column joins silently."""
    found: Counter[TreeColumn] = Counter()
    cancelled: set[tuple[int, str]] = set()
    for seed in TREE_SEEDS:
        case = tree_case(seed)
        result = derivatives(case.tree, _PARAMETERS)
        for name in _PARAMETERS:
            kind = _tree_column(result.partials[name], case)
            found[kind] += 1
            if kind == "float64 zero":
                quotient = mp_central(_mp_tree_at(case.tree, case.x), case.values, name)
                if np.any(quotient != 0.0):
                    cancelled.add((seed, name))
    assert dict(found) == TREE_COLUMNS
    assert cancelled == CANCELLED_COLUMNS


def _column_of(seed: int, name: str) -> tuple[TreeCase, Node, Vector]:
    """Return a case, its symbolic partial in ``name`` and the `mp_central` reference.

    Args:
        seed (int): The seed.
        name (str): The parameter.

    Returns:
        tuple[TreeCase, Node, Vector]: The case, the partial and the reference.
    """
    case = tree_case(seed)
    partial = derivatives(case.tree, _PARAMETERS).partials[name]
    return case, partial, mp_central(_mp_tree_at(case.tree, case.x), case.values, name)


def test_a_cancelled_column_is_judged_at_100_digits() -> None:
    """Seed 760 ``d/dt2.k`` is 0 in float64; its 100-digit value fixes its sign.

    The negated partial is 0 in float64 as well and its reference lies below ``eps·scale``,
    so only the 100-digit bound catches it.
    """
    case, partial, quotient = _column_of(760, "t2.k")
    assert np.all(quotient != 0.0)
    assert _judge_tree_column(partial, case, quotient, "seed 760") == "float64 zero"
    with pytest.raises(AssertionError, match=r"negated at 100 digits: point \d+"):
        _judge_tree_column(apply("negative", partial), case, quotient, "negated")


@pytest.mark.parametrize(("seed", "name"), sorted(CANCELLED_COLUMNS))
def test_a_constant_zero_for_a_cancelled_column_fails_its_column_rule(seed: int, name: str) -> None:
    """A constant 0 planted for a cancelled column fails the structural-zero rule itself.

    Its reference is non-zero but below ``eps·scale``, so ``|D| < eps·scale`` alone would pass
    it, and the multi-dual oracle gets 0 in float64 as well; only
    ``|D| <= 1e-100·scale`` catches it.

    Args:
        seed (int): The seed of a `CANCELLED_COLUMNS` entry.
        name (str): Its parameter.
    """
    case, _, quotient = _column_of(seed, name)
    largest = float(np.max(np.abs(quotient)))
    assert 0.0 < largest < _EPS * case.oracle.scale
    planted = const(0.0)
    assert _tree_column(planted, case) == "structural zero"
    with pytest.raises(AssertionError, match="structural zero column"):
        _judge_tree_column(planted, case, quotient, "planted")


@pytest.mark.parametrize("plant", ["structural zero", "float64 zero"])
def test_a_zero_column_against_a_non_zero_difference_fails(plant: TreeColumn) -> None:
    """A partial that is 0, symbolically or in float64, fails against seed 0's ``d/dt1.w``.

    Args:
        plant (TreeColumn): The class the planted partial falls in.
    """
    case, partial, quotient = _column_of(0, "t1.w")
    planted = const(0.0) if plant == "structural zero" else apply("subtract", partial, partial)
    assert _tree_column(planted, case) == plant
    with pytest.raises(AssertionError, match=f"{plant} column"):
        _judge_tree_column(planted, case, quotient, "planted")


def test_the_pointwise_bound_catches_a_sign_the_column_norm_misses() -> None:
    """A sign flip of a column's smallest entry passes the column norm and fails pointwise.

    Seed 0's ``d/dt1.w`` holds entries down to 1e-84, far below ``1e-6`` of its maximum.
    """
    case = tree_case(0)
    symbolic = _symbolic(case, derivatives(case.tree, _PARAMETERS), "t1.w").copy()
    quotient = mp_central(_mp_tree_at(case.tree, case.x), case.values, "t1.w")
    smallest = int(np.argmin(np.where(symbolic != 0.0, np.abs(symbolic), np.inf)))
    assert abs(symbolic[smallest]) < 1e-12 * np.max(np.abs(symbolic))
    symbolic[smallest] = -symbolic[smallest]
    _assert_column_norm(quotient, symbolic, CD_RTOL, "flipped")
    with pytest.raises(AssertionError, match=rf"point {smallest}\b"):
        _assert_pointwise(symbolic, quotient, CD_RTOL, "flipped")


@pytest.mark.parametrize(
    ("got", "want"),
    [([1.0, 2.0], [math.inf, 2.0]), ([math.inf, 2.0], [1.0, 2.0]), ([1.0, 2.0], [1.0, math.nan])],
)
def test_a_non_finite_value_fails_both_bounds(got: list[float], want: list[float]) -> None:
    """An infinite or NaN entry on either side fails all three bounds, never ``inf <= inf``.

    Args:
        got (list[float]): The difference column.
        want (list[float]): The derivative column.
    """
    with pytest.raises(AssertionError, match="not finite"):
        _assert_column_norm(np.asarray(got), np.asarray(want), CD_RTOL, "column")
    with pytest.raises(AssertionError, match="not finite"):
        _assert_pointwise(np.asarray(want), np.asarray(got), CD_RTOL, "column")
    with pytest.raises(AssertionError, match="not finite"):
        _assert_close(np.asarray(got), np.asarray(want), RTOL, "column")


def _mp_kernel_at(kind: str, values: Values, x: Vector) -> Callable[[MpPoint], list[MpReal]]:
    """Return the mpmath value formula of a kind at fixed points, by parameter values.

    Args:
        kind (str): A built kind.
        values (Values): Names the parameters, in kernel order.
        x (Vector): The points.

    Returns:
        Callable[[MpPoint], list[MpReal]]: The function of the parameter values.
    """
    names = list(values)
    if kind == "true_voigt":
        formula: Callable[..., MpReal] = _voigt
    else:
        symbols = _symbols(kind)
        formula = sympy.lambdify((_x, *symbols.values()), _sympy_body(kind, symbols), "mpmath")

    def at(moved: MpPoint) -> list[MpReal]:
        params = [moved[name] for name in names]
        return [formula(mpmath.mpf(float(point)), *params) for point in x]

    return at


#: Below this fraction of its column maximum a kernel reference entry is a tail point.
TAIL: Final = 1e-12

#: One set per kind with a Gaussian tail: the smallest ``sigma`` and the lowest ``center`` of
#: `_RANGES`, so the grid reaches 8 / 0.3 ≈ 27 widths past the centre and every column holds
#: non-zero tail points down to about 1e-157, which the kernel check does not judge. The kinds of
#: `POWER_TAIL_SETS` fall off as a power of ``x`` and have no non-zero tail point at the same
#: width and centre.
TAIL_SETS: Final[dict[str, Values]] = {
    "gaussian": {"amplitude": 1.0, "center": 2.0, "sigma": 0.3},
    "erfc_step": {"amplitude": 1.0, "center": 2.0, "sigma": 0.3},
}

#: The kinds with power-law tails at the width and centre of `TAIL_SETS`; ``pseudo_voigt`` at
#: the smallest Lorentzian fraction of `_RANGES` and ``true_voigt`` at the lowest ratio of
#: the difference check (`_voigt_floor`), the settings closest to a Gaussian tail.
POWER_TAIL_SETS: Final[dict[str, Values]] = {
    "lorentzian": {"amplitude": 1.0, "center": 2.0, "sigma": 0.3},
    "arctan_step": {"amplitude": 1.0, "center": 2.0, "sigma": 0.3},
    "pseudo_voigt": {"amplitude": 1.0, "center": 2.0, "sigma": 0.3, "fraction": 0.05},
    "true_voigt": {"amplitude": 1.0, "center": 2.0, "sigma": 0.3, "gamma": 0.3 * 4e-3},
}


def _kernel_columns(kind: str, values: Values) -> Iterator[tuple[str, Vector, Vector]]:
    """Yield core's Jacobian column and its `mp_central` reference for every parameter.

    As in the kernel check, core reports the analytic method and, where it reports a validity
    domain, the set lies inside it; this holds for the drawn sets of the difference check,
    `TAIL_SETS` and `POWER_TAIL_SETS`.

    Args:
        kind (str): A built kind.
        values (Values): The parameter set.

    Yields:
        tuple[str, Vector, Vector]: The parameter, core's column and the reference.
    """
    meta, jacobian = kernel_jacobian(kind, values, X)
    assert meta.method == "analytic", f"{kind}: method {meta.method}"
    assert meta.validity is None or meta.validity.inside, f"{kind} {values} is outside"
    at = _mp_kernel_at(kind, values, X)
    for name in values:
        reference = mp_central(at, values, name, KERNEL_CD_DPS)
        yield name, jacobian[:, meta.param_names.index(name)], reference


def _tail(reference: Vector) -> npt.NDArray[np.bool_]:
    """Mark the tail points of a kernel column: below `TAIL` of its maximum.

    Args:
        reference (Vector): The reference column.

    Returns:
        npt.NDArray[np.bool_]: True at every tail point.
    """
    return np.abs(reference) < TAIL * np.max(np.abs(reference))


def _assert_kernel_column(column: Vector, reference: Vector, label: str) -> None:
    """Assert the difference check on one kernel column: the norm and the bound at every point.

    The column norm at ``rtol = 1e-6`` leaves the sign of every entry below ``5e-7`` of the
    column maximum free, so every point also meets the relative bound of `_assert_pointwise`
    against the 40-digit reference, as for the trees. On the 27 drawn sets and the two
    `TAIL_SETS` the largest pointwise relative error is 9.06e-8 (``true_voigt`` set 2,
    ``d/dsigma``, at an entry 3.8e-7 of its column maximum, near a zero crossing).

    Args:
        column (Vector): Core's Jacobian column.
        reference (Vector): The `mp_central` reference.
        label (str): The kind, set and parameter, for the failure message.
    """
    _assert_column_norm(reference, column, CD_RTOL, label)
    _assert_pointwise(column, reference, CD_RTOL, f"{label} pointwise")


@pytest.mark.parametrize("seed", range(SETS_PER_KIND))
@pytest.mark.parametrize("kind", BUILT_KINDS)
def test_core_kernel_jacobian_equals_central_differences(kind: str, seed: int) -> None:
    """Difference check of the kernels: core's Jacobian against `mp_central` of the oracle.

    The value formula is the mpmath transcription of the kernel check, compared there with
    core's curve; the sets are those of the kernel check but for the ``true_voigt`` ratio, which
    stops at 4e-3 (`_voigt_floor`). On them the only tail point is an exact zero (``linear``
    ``d/dslope`` at x = 0); `TAIL_SETS` puts non-zero entries far below the column maximum.

    Args:
        kind (str): A built kind.
        seed (int): The parameter set.
    """
    for name, column, reference in _kernel_columns(
        kind, _draw_kernel(kind, seed, differences=True)
    ):
        _assert_kernel_column(column, reference, f"{kind} set {seed} d/d{name}")


@pytest.mark.parametrize("kind", TAIL_SETS)
def test_core_kernel_jacobian_tails_equal_central_differences(kind: str) -> None:
    """Difference check in the Gaussian tails: every column has non-zero tail points.

    Each of these points is judged by the relative bound.

    Args:
        kind (str): A kind of `TAIL_SETS`.
    """
    for name, column, reference in _kernel_columns(kind, TAIL_SETS[kind]):
        label = f"{kind} tail set d/d{name}"
        assert np.count_nonzero(_tail(reference) & (reference != 0.0)) > 0, label
        _assert_kernel_column(column, reference, label)


@pytest.mark.parametrize("kind", POWER_TAIL_SETS)
def test_power_law_kinds_have_no_non_zero_tail_point(kind: str) -> None:
    """At the settings of `POWER_TAIL_SETS` no point has ``0 < |D| < TAIL·max|D|``.

    This is why `TAIL_SETS` holds only the Gaussian-tail kinds; a kind that gains such points
    fails here and belongs in `TAIL_SETS`.

    Args:
        kind (str): A kind of `POWER_TAIL_SETS`.
    """
    for name, _, reference in _kernel_columns(kind, POWER_TAIL_SETS[kind]):
        found = np.count_nonzero(_tail(reference) & (reference != 0.0))
        assert found == 0, f"{kind} d/d{name}: {found} non-zero tail points"


def test_the_tail_bound_catches_a_kernel_sign_the_column_norm_misses() -> None:
    """A sign flip of one non-zero tail entry of core's column passes the norm, fails the tail."""
    _, column, reference = next(
        item for item in _kernel_columns("gaussian", TAIL_SETS["gaussian"]) if item[0] == "sigma"
    )
    flipped = column.copy()
    point = int(np.flatnonzero(_tail(reference) & (reference != 0.0))[0])
    flipped[point] = -flipped[point]
    _assert_column_norm(reference, flipped, CD_RTOL, "flipped")
    with pytest.raises(AssertionError, match=rf"flipped pointwise: point {point}\b"):
        _assert_kernel_column(flipped, reference, "flipped")


#: The top of the band of a kernel column, relative to its maximum, whose sign the column norm
#: at ``rtol = 1e-6`` leaves free and which the kernel check does not judge on `TAIL_SETS`.
BAND_TOP: Final = 3e-7
#: The non-zero ``gaussian`` ``d/dsigma`` entries of the tail set between `TAIL` and `BAND_TOP`
#: of the column maximum.
BAND_POINTS: Final = 72


def test_the_pointwise_bound_catches_a_kernel_sign_flip_above_the_tail() -> None:
    """A sign flip of every ``gaussian`` ``d/dsigma`` entry between `TAIL` and `BAND_TOP`.

    On the tail set the flipped entries are the `BAND_POINTS` non-zero ones; the flipped column
    passes the column norm and a bound restricted to the tail points, and fails the bound at
    every point.
    """
    _, column, reference = next(
        item for item in _kernel_columns("gaussian", TAIL_SETS["gaussian"]) if item[0] == "sigma"
    )
    ratio = np.abs(reference) / np.max(np.abs(reference))
    band = (ratio >= TAIL) & (ratio < BAND_TOP)
    assert np.count_nonzero(band) == BAND_POINTS
    flipped = np.where(band, -column, column)
    _assert_column_norm(reference, flipped, CD_RTOL, "flipped")
    _assert_pointwise(flipped, reference, CD_RTOL, "flipped", where=_tail(reference))
    with pytest.raises(AssertionError, match=r"flipped pointwise: point \d+"):
        _assert_kernel_column(flipped, reference, "flipped")


def _identities(roots: Sequence[Node]) -> tuple[set[int], set[str], list[Node]]:
    """Walk a DAG by object identity.

    Args:
        roots (Sequence[Node]): The roots.

    Returns:
        tuple[set[int], set[str], list[Node]]: The object ids, the Merkle keys and the nodes,
            each object once.
    """
    seen: set[int] = set()
    keys: set[str] = set()
    found: list[Node] = []
    stack = list(roots)
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        keys.add(node.key)
        found.append(node)
        if isinstance(node, OpNode):
            stack.extend(node.args)
    return seen, keys, found


def test_derivatives_share_subterms_on_a_hash_consed_dag() -> None:
    """Sharing check: a subterm that occurs twice is one node of DAG(f + J).

    The parser builds the two occurrences of ``s`` as two objects, so the count fails
    unless the derivative builder interns every node by its Merkle key.
    """
    s = parse("s.u * x + s.v")
    f = parse("exp(s.u * x + s.v) * sin(s.u * x + s.v) + r.z * x")
    assert len([n for n in _identities([f])[2] if n.key == s.key]) == 2
    result = derivatives(f)
    assert tuple(result.partials) == ("r.z", "s.u", "s.v")
    ids, keys, nodes = _identities([result.function, *result.partials.values()])
    assert len(ids) == len(keys)
    assert len([node for node in nodes if node.key == s.key]) == 1


#: Levels of the squaring chain of the sharing check: its tree has ``2^40`` leaf paths.
CHAIN_LEVELS: Final = 40
#: The wall-clock limit of the chain's derivative, seconds; linear work takes milliseconds.
CHAIN_SECONDS: Final = 2.0


class ChainBudgetError(AssertionError):
    """The derivative builder applied more op rules than the DAG has op nodes."""

    def __init__(self, calls: int) -> None:
        """Name the number of rule applications.

        Args:
            calls (int): The op rules applied so far.
        """
        super().__init__(f"{calls} op rule applications for {CHAIN_LEVELS} op nodes")


@pytest.mark.parametrize("op", ["subtract", "divide"])
def test_a_squaring_chain_is_differentiated_once_per_node(
    op: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sharing check: ``f_k = op(f_{k-1}, f_{k-1})`` for 40 levels costs one rule per op node.

    ``apply`` neither flattens nor simplifies ``subtract`` and ``divide``, so the tree has
    ``2^40`` paths to its leaf but 41 distinct keys. The builder asks `leaf_kernel` once for
    every op node it differentiates; the patched one counts those calls and raises once they
    exceed the op nodes of the DAG, so a builder without its per-key memo of partials fails at
    once instead of running for ever. Only keys and integers are compared: equality or
    ``repr`` of the chain walks every path.

    Args:
        op (str): The op of every level.
        monkeypatch (pytest.MonkeyPatch): Patches the builder's `leaf_kernel` with a counter.
    """
    chain: Node = ParamNode(name="s.u")
    for _ in range(CHAIN_LEVELS):
        chain = apply(op, chain, chain)
    calls = 0

    def counted(node: Node) -> KernelSpec | None:
        nonlocal calls
        calls += 1
        if calls > CHAIN_LEVELS:
            raise ChainBudgetError(calls)
        return leaf_kernel(node)

    monkeypatch.setattr("spectrafit.model.ir.derivative.leaf_kernel", counted)
    start = time.perf_counter()
    result = derivatives(chain)
    elapsed = time.perf_counter() - start
    assert calls == CHAIN_LEVELS
    assert elapsed < CHAIN_SECONDS, f"{elapsed:.3f} s"
    assert result.function.key == chain.key
    ids, keys, _ = _identities([result.function, *result.partials.values()])
    assert len(ids) == len(keys)
    assert len(keys) <= 8 * (CHAIN_LEVELS + 1)


@settings(max_examples=200, deadline=None)
@given(st.integers(min_value=0, max_value=999))
def test_every_random_derivative_dag_has_one_node_per_key(seed: int) -> None:
    """Property: for any tree of the random generator, DAG(f + J) has one node per key.

    Args:
        seed (int): A seed of the random trees.
    """
    tree = _tree(np.random.default_rng(seed), MAX_DEPTH)
    result = derivatives(tree, _PARAMETERS)
    ids, keys, _ = _identities([result.function, *result.partials.values()])
    assert len(ids) == len(keys)
    assert result.function.key == tree.key


#: The formulas of the derivative fixtures.
FORMULAS: Final = (CURVES_SUM, CURVES_RATIO, CURVE_AND_SCALAR)


def _component_values() -> Values:
    """Return the seeded parameter values of the fixture, drawn as it draws them.

    Returns:
        Values: The values by qualified name.
    """
    rng = np.random.default_rng(SEED)
    return {
        f"{component_id}.{parameter}": low + (high - low) * float(rng.random())
        for component_id, kind in COMPONENTS.items()
        for parameter, (low, high) in RANGES[kind].items()
    }


def _sympy_formula(formula: str) -> tuple[sympy.Expr, dict[str, sympy.Symbol]]:
    """Write one formula in SymPy over the transcribed kernel bodies, without sf-ir.

    Args:
        formula (str): A formula of `FORMULAS`.

    Returns:
        tuple[sympy.Expr, dict[str, sympy.Symbol]]: The expression and its parameter symbols
            by qualified name.
    """
    symbols: dict[str, sympy.Symbol] = {}
    curves: dict[str, sympy.Expr] = {}
    for component_id, kind in COMPONENTS.items():
        own = {name: sympy.Symbol(f"{component_id}_{name}", real=True) for name in _symbols(kind)}
        symbols |= {f"{component_id}.{name}": symbol for name, symbol in own.items()}
        curves[component_id] = _sympy_body(kind, own)
    c = curves
    written: dict[str, Callable[[], sympy.Expr]] = {
        CURVES_SUM: lambda: (c["peak1"] + c["peak2"]) * c["edge"] + c["bg"],
        CURVES_RATIO: lambda: c["peak1"] * c["peak2"] / c["peak3"],
        CURVE_AND_SCALAR: lambda: c["peak1"] * symbols[_q("peak2", "center")] + c["bg"],
    }
    return written[formula](), symbols


@pytest.mark.parametrize("formula", FORMULAS)
def test_component_expression_derivatives_equal_sympy(formula: str) -> None:
    """Formula check: every free parameter, against SymPy ``diff`` and central differences.

    Args:
        formula (str): A formula of the derivative fixtures.
    """
    root = parse(formula, components=COMPONENTS)
    values = _component_values()
    result = derivatives(root)
    expression, symbols = _sympy_formula(formula)
    names = sorted(str(symbol) for symbol in expression.free_symbols if symbol != _x)
    assert sorted(result.partials) == sorted(
        name for name, symbol in symbols.items() if str(symbol.name) in names
    )
    ordered = list(symbols.values())
    arguments = [values[name] for name in symbols]

    def at(moved: Values) -> Vector:
        return evaluate(root, axes={"x": X}, values=moved, kernels=kernel_curves)

    for name, partial in result.partials.items():
        got = evaluate(
            partial, axes={"x": X}, values=values, kernels=kernel_curves, partials=kernel_partials
        )
        oracle = sympy.lambdify((_x, *ordered), sympy.diff(expression, symbols[name]), "mpmath")
        want = _mp_columns([oracle], X, arguments)[:, 0]
        _assert_close(got, want, RTOL, f"{formula}: d/d{name} against SymPy")
        quotient, _ = _central(at, values, name)
        _assert_column_norm(quotient, got, CD_RTOL, f"{formula}: d/d{name} against differences")


def test_a_parameter_the_tree_does_not_read_has_a_zero_derivative() -> None:
    """Structural zero: ``d(a.k * x)/d(b.c)`` is the constant 0, ``d/d(a.k)`` is ``x``."""
    result = derivatives(parse("s.u * x"), ("s.u", "r.z"))
    assert result.partials["r.z"] == const(0.0)
    assert result.partials["s.u"] == AxisNode(name="x")


def test_free_parameters_are_sorted_and_read_through_kernel_leaves() -> None:
    """Kernel leaf operands count as read parameters, in sorted order."""
    root = apply("add", kernel_leaf("bg", "linear"), ParamNode(name="s.u"))
    assert free_parameters(root) == (_q("bg", "intercept"), _q("bg", "slope"), "s.u")


def test_a_kernel_leaf_differentiates_to_its_kernel_partial() -> None:
    """``d leaf / d bg.intercept`` is ``kernel_partial(leaf, 1)``; core supplies its value."""
    leaf = kernel_leaf("bg", "linear")
    partial = derivatives(leaf).partials[_q("bg", "intercept")]
    assert partial == apply("kernel_partial", leaf, const(1.0))
    values = {_q("bg", "slope"): 2.0, _q("bg", "intercept"): 3.0}
    got = evaluate(partial, axes={"x": X}, values=values, partials=kernel_partials)
    np.testing.assert_array_equal(got, np.ones_like(X))


@pytest.mark.parametrize(
    ("root", "message"),
    [
        (
            apply("kernel_partial", kernel_leaf("p", "gaussian"), const(0.0)),
            "second derivatives of a kernel leaf",
        ),
        (apply("greater", AxisNode(name="x"), const(1.0)), "a comparison"),
    ],
)
def test_what_cannot_be_differentiated_is_refused(root: Node, message: str) -> None:
    """A tree holding ``kernel_partial`` or a comparison root is a `DerivativeError`.

    Args:
        root (Node): The tree.
        message (str): A part of the expected problem.
    """
    with pytest.raises(DerivativeError, match=message):
        derivatives(root)


def test_kernel_partial_without_a_jacobian_function_is_refused() -> None:
    """The evaluator names the missing Jacobian function instead of guessing a value."""
    partial = apply("kernel_partial", kernel_leaf("p", "gaussian"), const(0.0))
    with pytest.raises(EvaluationError, match="needs a kernel Jacobian function"):
        evaluate(partial, axes={"x": X}, values={})


def test_an_unvalidated_kernel_partial_is_refused_by_name() -> None:
    """A ``kernel_partial`` built around validation, without a leaf, is refused, not indexed."""
    broken = OpNode.model_construct(op="kernel_partial", args=(const(1.0), const(0.0)))
    with pytest.raises(EvaluationError, match="takes a kernel leaf and a constant index"):
        evaluate(broken, axes={"x": X}, values={}, partials=kernel_partials)


def test_a_jacobian_function_without_a_matrix_over_x_is_refused() -> None:
    """A missing matrix or one of the wrong shape is an error, never broadcast."""
    partial = apply("kernel_partial", kernel_leaf("p", "gaussian"), const(0.0))
    for answer in ({}, {"p": np.ones((2, 3))}):
        with pytest.raises(EvaluationError, match="gave no matrix over x for 'p'"):
            evaluate(partial, axes={"x": X}, values={}, partials=lambda *_, a=answer: a)


def test_kernel_partial_needs_the_axis_x_and_one_kind_per_component() -> None:
    """Without ``x`` points, or with two kinds of one component id, the call is refused."""
    partial = apply("kernel_partial", kernel_leaf("p", "gaussian"), const(0.0))
    with pytest.raises(EvaluationError, match="reads the axis 'x'"):
        evaluate(partial, axes={}, values={}, partials=kernel_partials)
    other = apply("kernel_partial", kernel_leaf("p", "lorentzian"), const(0.0))
    with pytest.raises(EvaluationError, match="two kinds"):
        evaluate(apply("add", partial, other), axes={"x": X}, values={}, partials=kernel_partials)
