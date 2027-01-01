"""The NumPy reference of every kernel against spectrafit-core.

Every kernel the compiled core lists (``model_type_wire_strings``) has a NumPy reference and a
comparison with core. Every kernel SpectraFit 2 exposes (`KERNELS`, the kinds core fits for it)
has one an export writes, except `true_voigt`, which has no export yet. Each
reference is compared with the core kernel through `CoreEngine.evaluate` on a 1 000-point grid
(centre +- 20 widths for a peak or a step, the width being ``sigma``, ``gamma`` for the Fano
kind, the wider side's sigma for a split peak, 20 sigma times the centre for a log-normal, whose
sigma is a width in ln x, so its grid reaches x <= 0; [-10, 10] for a background, which also
holds the branch at 0 of a KWW decay and a Cauchy dispersion curve) at three
parameter sets per kind. The largest relative and absolute deviation per kind is logged (the
measured run) before the bound is asserted:
|reference - core| <= REFERENCE_ATOL_SCALE * height + REFERENCE_RTOL * |core|, the
height being the largest |core| value on the grid. The same bound is asserted from the last
double before each sign change of a curve outwards. `true_voigt` holds it too, now that the
installed core has the accurate Faddeeva function (``tests/test_true_voigt_oracle.py``), and its
reference is compared with mpmath as well. The emitted NumPy function equals the
evaluated tree bit for bit.
"""

import ast
import json
import logging
import math

import mpmath
import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict
from spectrafit_core import ModelType, _core
from tests.numpy_reference_cases import CASES, core_kernel, core_points

from spectrafit.fitting import FitData
from spectrafit.fitting._core import CoreEngine
from spectrafit.model.components import ComponentModel, FitModel, ParameterSpec, qualified
from spectrafit.model.ir.kernels import KERNELS
from spectrafit.report.longhand.emit import reference_function
from spectrafit.report.longhand.ir import ReferenceSpec
from spectrafit.report.longhand.kinetic_references import KINETIC_KINDS
from spectrafit.report.longhand.references import (
    BACKGROUND_SPAN,
    FADDEEVA_NODES,
    GRID_POINTS,
    MULTI_AXIS_KINDS,
    PEAK_HALF_WIDTH,
    REFERENCE_ATOL_SCALE,
    REFERENCE_EXCEPTIONS,
    REFERENCE_RTOL,
    REFERENCES,
    UNEXPOSED_REFERENCES,
    erfc_elementwise,
    evaluate_reference,
    faddeeva_real,
    gaussian2d_reference,
    gaussian_nd_reference,
    reference_of,
    true_voigt_reference,
)
from spectrafit.report.longhand.unexposed_references import FUNCTION_KINDS

type Vector = npt.NDArray[np.float64]

LOGGER = logging.getLogger(__name__)

BACKGROUNDS = frozenset(
    {
        "linear",
        "constant",
        "quadratic",
        "mgh09_rational",
        "rational_cubic",
        "power_saturation",
        "saturating_exponential",
        "kww",
        "power_law_offset",
        "cauchy_dispersion",
    }
)
"""Kinds without a centre and a width, compared on `BACKGROUND_SPAN`."""
DECAYS = frozenset({"double_exponential", "exp_over_linear"})
DECAY_SPAN = (0.0, 40.0)
"""Grid of a decay kind: from its time origin, inside the domain of every parameter set."""

PARAMETER_SETS: dict[str, tuple[dict[str, float], ...]] = {
    "gaussian": (
        {"amplitude": 1.0, "center": 0.0, "sigma": 1.0},
        {"amplitude": 250.0, "center": 7120.0, "sigma": 2.5},
        {"amplitude": -3.0, "center": -4.0, "sigma": 0.05},
    ),
    "lorentzian": (
        {"amplitude": 1.0, "center": 0.0, "sigma": 1.0},
        {"amplitude": 250.0, "center": 7120.0, "sigma": 2.5},
        {"amplitude": -3.0, "center": -4.0, "sigma": 0.05},
    ),
    "arctan_step": (
        {"amplitude": 1.0, "center": 0.0, "sigma": 1.0},
        {"amplitude": 250.0, "center": 7120.0, "sigma": 2.5},
        {"amplitude": -3.0, "center": -4.0, "sigma": 0.05},
    ),
    "erfc_step": (
        {"amplitude": 1.0, "center": 0.0, "sigma": 1.0},
        {"amplitude": 250.0, "center": 7120.0, "sigma": 2.5},
        {"amplitude": -3.0, "center": -4.0, "sigma": 0.05},
    ),
    "pseudo_voigt": (
        {"amplitude": 1.0, "center": 0.0, "sigma": 1.0, "fraction": 0.5},
        {"amplitude": 250.0, "center": 7120.0, "sigma": 2.5, "fraction": 0.1},
        {"amplitude": -3.0, "center": -4.0, "sigma": 0.05, "fraction": 0.9},
    ),
    "tanh_step": (
        {"amplitude": 1.0, "center": 0.0, "sigma": 1.0},
        {"amplitude": 250.0, "center": 7120.0, "sigma": 2.5},
        {"amplitude": -3.0, "center": -4.0, "sigma": 0.05},
    ),
    "generalised_logistic": (
        {"amplitude": 1.0, "shift": 0.0, "rate": 1.0, "shape": 1.0},
        {"amplitude": 700.0, "shift": 5.28, "rate": 0.76, "shape": 1.28},
        {"amplitude": -3.0, "shift": 2.0, "rate": 0.5, "shape": 0.4},
    ),
    "tauc": (
        {"amplitude": 1.0, "e_gap": 0.0, "exponent": 2.0},
        {"amplitude": 0.2, "e_gap": 3.1, "exponent": 0.5},
        {"amplitude": -3.0, "e_gap": -4.0, "exponent": 1.5},
    ),
    "kww": (
        {"amplitude": 1.0, "tau": 1.0, "beta": 0.5},
        {"amplitude": 250.0, "tau": 3.5, "beta": 1.0},
        {"amplitude": -3.0, "tau": 0.8, "beta": 1.7},
    ),
    "power_law_offset": (
        {"amplitude": 1.0, "offset": 11.0, "shape": 1.0},
        {"amplitude": -2523.5, "offset": 46.737, "shape": 0.932},
        {"amplitude": 3.0, "offset": 10.5, "shape": -2.0},
    ),
    "cauchy_dispersion": (
        {"a": 1.5, "b": 0.01, "c": 0.0001},
        {"a": 1.0, "b": -0.5, "c": 0.2},
        {"a": -2.0, "b": 3.0, "c": 0.0},
    ),
    "linear": (
        {"slope": 1.0, "intercept": 0.0},
        {"slope": -0.3, "intercept": 12.5},
        {"slope": 1e-4, "intercept": -2.0},
    ),
    "fano": (
        {"amplitude": 1.0, "center": 0.0, "gamma": 1.0, "q": 2.0},
        {"amplitude": 25.0, "center": 7120.0, "gamma": 2.5, "q": -0.7},
        {"amplitude": -3.0, "center": -4.0, "gamma": 0.05, "q": 15.0},
    ),
    "breit_wigner": (
        {"amplitude": 1.0, "center": 0.0, "sigma": 1.0, "q": 2.0},
        {"amplitude": 25.0, "center": 1580.0, "sigma": 40.0, "q": -5.0},
        {"amplitude": -3.0, "center": -4.0, "sigma": 0.05, "q": 0.3},
    ),
    "doniach_sunjic": (
        {"amplitude": 1.0, "center": 0.0, "sigma": 1.0, "gamma": 0.0},
        {"amplitude": 250.0, "center": 84.0, "sigma": 0.2, "gamma": 0.15},
        {"amplitude": -3.0, "center": -4.0, "sigma": 0.05, "gamma": 0.6},
    ),
    "harmonic_ir": (
        {"amplitude": 1.0, "center": 1.0, "sigma": 0.1},
        {"amplitude": 4.0e9, "center": 1650.0, "sigma": 12.0},
        {"amplitude": -3.0, "center": -4.0, "sigma": 0.05},
    ),
    "asym_ir": (
        {"amplitude": 1.0, "center": 0.0, "sigma": 1.0, "k": 0.0},
        {"amplitude": 250.0, "center": 2900.0, "sigma": 15.0, "k": 0.2},
        {"amplitude": -3.0, "center": -4.0, "sigma": 0.05, "k": -30.0},
    ),
    "constant": ({"c": 1.0}, {"c": -12.5}, {"c": 3e-7}),
    "quadratic": (
        {"amplitude": 1.0, "center": 0.0, "offset": 0.0},
        {"amplitude": 0.02, "center": 1.5, "offset": 7.0},
        {"amplitude": -3.0, "center": -4.0, "offset": 100.0},
    ),
    "double_exponential": (
        {"A1": 1.0, "lam1": 1.0, "A2": 0.0, "lam2": 1.0},
        {"A1": 100.0, "lam1": 0.15, "A2": 40.0, "lam2": 0.03},
        {"A1": -5.0, "lam1": 0.5, "A2": 20.0, "lam2": 2.0},
    ),
    "exp_over_linear": (
        {"rate": 0.19, "lin_const": 0.0061, "lin_slope": 0.0105},
        {"rate": 1.0, "lin_const": 1.0, "lin_slope": 0.0},
        {"rate": 0.0, "lin_const": 2.0, "lin_slope": -0.01},
    ),
    "pearson7": (
        {"amplitude": 1.0, "center": 0.0, "sigma": 1.0, "m": 1.0},
        {"amplitude": 250.0, "center": 7120.0, "sigma": 2.5, "m": 2.5},
        {"amplitude": -3.0, "center": -4.0, "sigma": 0.05, "m": 30.0},
    ),
    "split_pearson7": (
        {"amplitude": 1.0, "center": 0.0, "sigma_l": 1.0, "sigma_r": 1.0, "m_l": 1.5, "m_r": 1.5},
        {
            "amplitude": 250.0,
            "center": 7120.0,
            "sigma_l": 1.5,
            "sigma_r": 4.0,
            "m_l": 0.8,
            "m_r": 6.0,
        },
        {
            "amplitude": -3.0,
            "center": -4.0,
            "sigma_l": 0.1,
            "sigma_r": 0.02,
            "m_l": 20.0,
            "m_r": 2.0,
        },
    ),
    "moffat": (
        {"amplitude": 1.0, "center": 0.0, "sigma": 1.0, "beta": 1.0},
        {"amplitude": 250.0, "center": 7120.0, "sigma": 2.5, "beta": 3.5},
        {"amplitude": -3.0, "center": -4.0, "sigma": 0.05, "beta": 0.6},
    ),
    "students_t": (
        {"amplitude": 1.0, "center": 0.0, "sigma": 1.0, "nu": 1.0},
        {"amplitude": 250.0, "center": 7120.0, "sigma": 2.5, "nu": 4.0},
        {"amplitude": -3.0, "center": -4.0, "sigma": 0.05, "nu": 60.0},
    ),
    "log_normal": (
        {"amplitude": 1.0, "center": 5.0, "sigma": 0.3},
        {"amplitude": 250.0, "center": 7120.0, "sigma": 0.001},
        {"amplitude": -3.0, "center": 0.5, "sigma": 1.2},
    ),
    "split_gaussian": (
        {"amplitude": 1.0, "center": 0.0, "sigma_l": 1.0, "sigma_r": 1.0},
        {"amplitude": 250.0, "center": 7120.0, "sigma_l": 1.5, "sigma_r": 4.0},
        {"amplitude": -3.0, "center": -4.0, "sigma_l": 0.1, "sigma_r": 0.02},
    ),
    "skewed_gaussian": (
        {"amplitude": 1.0, "center": 0.0, "sigma": 1.0, "gamma": 0.0},
        {"amplitude": 250.0, "center": 7120.0, "sigma": 2.5, "gamma": 4.0},
        {"amplitude": -3.0, "center": -4.0, "sigma": 0.05, "gamma": -1.5},
    ),
    "exp_gaussian": (
        {"amplitude": 1.0, "center": 0.0, "sigma": 1.0, "gamma": 1.0},
        {"amplitude": 250.0, "center": 7120.0, "sigma": 2.5, "gamma": 0.2},
        {"amplitude": -3.0, "center": -4.0, "sigma": 0.05, "gamma": 30.0},
    ),
    "mgh09_rational": (
        {
            "amplitude": 0.19280693458,
            "num_lin": 0.19128232873,
            "den_lin": 0.12305650693,
            "den_const": 0.13606233068,
        },
        {"amplitude": 2.0, "num_lin": -1.0, "den_lin": 0.5, "den_const": 4.0},
        {"amplitude": -3.0, "num_lin": 3.0, "den_lin": -2.0, "den_const": 1.5},
    ),
    "rational_cubic": (
        {"a0": 1.0, "a1": 0.5, "a2": 0.2, "a3": 0.01, "b1": 0.1, "b2": 0.05, "b3": 0.0},
        {"a0": 2.0, "a1": -0.3, "a2": 0.01, "a3": 0.002, "b1": 0.0, "b2": 0.0, "b3": 1e-4},
        {
            "a0": 1.6745,
            "a1": -0.13927,
            "a2": 2.5961e-3,
            "a3": 0.0,
            "b1": -1.7242e-3,
            "b2": 2.1665e-5,
            "b3": 0.0,
        },
    ),
    "power_saturation": (
        {"amplitude": 1.0, "rate": 0.1},
        {"amplitude": 337.99746163, "rate": 3.9039091287e-4},
        {"amplitude": -5.0, "rate": -0.05},
    ),
    "saturating_exponential": (
        {"amplitude": 1.0, "rate": 0.5},
        {"amplitude": 213.80940889, "rate": 0.54723748542},
        {"amplitude": -2.0, "rate": -0.3},
    ),
}
"""Three parameter sets per kind; every denominator keeps its roots off the grid (see the test)."""


def _component(kind: str, values: dict[str, float]) -> ComponentModel:
    data: dict[str, object] = {"kind": kind, "id": "k"}
    data.update({name: ParameterSpec(value=value) for name, value in values.items()})
    model = FitModel.model_validate({"components": (data,)})
    return model.components[0]


def _core_curve(kind: str, values: dict[str, float], x: Vector) -> Vector:
    component = _component(kind, values)
    model = FitModel(components=(component,))
    qualified_values = {qualified(component, name): value for name, value in values.items()}
    data = FitData(x=tuple(x.tolist()), y=(0.0,) * x.size, axis_unit="1", value_unit="1")
    return CoreEngine().evaluate(model, data, qualified_values)


def _middle_and_width(kind: str, values: dict[str, float]) -> tuple[float, float]:
    """Return where a peak or an edge changes most and its width, for the grid.

    A generalised logistic is centred on ``shift / rate`` with width ``1 / rate``; a Tauc edge
    on its gap with width 1, so the grid holds the zero below and the power law above. A Fano
    resonance takes its ``gamma``, a split peak the wider of its two side widths, and a
    log-normal ``center * sigma``, since its ``sigma`` is a width in ``ln x``.

    Args:
        kind (str): The kernel kind, not a background.
        values (dict[str, float]): Its parameter values.

    Returns:
        tuple[float, float]: The middle and the width.
    """
    if kind == "generalised_logistic":
        return values["shift"] / values["rate"], 1.0 / abs(values["rate"])
    if kind == "tauc":
        return values["e_gap"], 1.0
    center = values["center"]
    split = max(values.get("sigma_l", 0.0), values.get("sigma_r", 0.0))
    sigma = values.get("sigma", values.get("gamma", split))
    if kind == "log_normal":
        sigma *= center
    return center, sigma


def _grid(kind: str, values: dict[str, float]) -> Vector:
    if kind in BACKGROUNDS:
        return np.linspace(*BACKGROUND_SPAN, GRID_POINTS)
    if kind in DECAYS:
        return np.linspace(*DECAY_SPAN, GRID_POINTS)
    center, sigma = _middle_and_width(kind, values)
    half = PEAK_HALF_WIDTH * sigma
    return np.linspace(center - half, center + half, GRID_POINTS)


def test_an_export_writes_every_exposed_kernel_but_the_typed_exception() -> None:
    kinds = {spec.kind for spec in KERNELS}
    references = {spec.kind for spec in REFERENCES}
    assert kinds - references == set(REFERENCE_EXCEPTIONS) == {"true_voigt"}
    assert references <= kinds
    assert len(references) == len(REFERENCES) == len(KERNELS) - len(REFERENCE_EXCEPTIONS)
    for spec in KERNELS:
        reference = reference_of(spec.kind)
        if reference is not None:
            assert reference.parameters == spec.parameters
    assert reference_of("no_such_kind") is None


def test_the_exposed_kernels_are_core_kinds() -> None:
    assert {spec.kind for spec in KERNELS} <= {member.value for member in ModelType}


@pytest.mark.parametrize("kind", sorted(PARAMETER_SETS))
def test_each_reference_agrees_with_the_core_kernel_on_the_grid(kind: str) -> None:
    spec = reference_of(kind)
    assert spec is not None
    worst_relative = 0.0
    worst_absolute = 0.0
    failures: list[str] = []
    for values in PARAMETER_SETS[kind]:
        x = _grid(kind, values)
        assert x.size == GRID_POINTS
        core = _core_curve(kind, values, x)
        reference = evaluate_reference(spec, x, values)
        height = float(np.max(np.abs(core)))
        deviation = np.abs(reference - core)
        worst_absolute = max(worst_absolute, float(np.max(deviation)) / height)
        nonzero = np.abs(core) > 0.0
        if nonzero.any():
            relative = deviation[nonzero] / np.abs(core[nonzero])
            worst_relative = max(worst_relative, float(np.max(relative)))
        bound = REFERENCE_ATOL_SCALE * height + REFERENCE_RTOL * np.abs(core)
        if np.any(deviation > bound):
            failures.append(repr(values))
    LOGGER.info(
        "measured %s: max relative deviation %r, max absolute deviation per height %r",
        kind,
        worst_relative,
        worst_absolute,
    )
    assert failures == []


@pytest.mark.parametrize("kind", sorted(PARAMETER_SETS))
def test_the_emitted_function_equals_the_evaluated_reference_bit_for_bit(kind: str) -> None:
    spec = reference_of(kind)
    assert spec is not None
    module = ast.fix_missing_locations(ast.Module(body=[reference_function(spec)], type_ignores=[]))
    scope: dict[str, object] = {"np": np, "math": math}
    exec(compile(module, "<reference>", "exec"), scope)  # noqa: S102  # the emitter's own code
    function = scope[kind]
    assert callable(function)
    for values in PARAMETER_SETS[kind]:
        x = _grid(kind, values)
        emitted = np.asarray(function(x, *(values[name] for name in spec.parameters)))
        evaluated = evaluate_reference(spec, x, values)
        assert np.array_equal(np.broadcast_to(emitted, x.shape), evaluated)


def test_erfc_elementwise_keeps_the_shape_and_dtype() -> None:
    value = np.array([[0.0, 1.0], [-2.0, 30.0]])
    result = erfc_elementwise(value)
    assert result.dtype == np.float64
    assert result.shape == value.shape
    assert result[0, 0] == 1.0
    assert result[1, 1] == math.erfc(30.0)


def test_no_rational_or_power_reference_set_has_a_pole_on_its_grid() -> None:
    """Each denominator of the three pole-bearing kinds stays away from 0 on the grid."""
    x = np.linspace(*BACKGROUND_SPAN, GRID_POINTS)
    for values in PARAMETER_SETS["mgh09_rational"]:
        denominator = x * x + values["den_lin"] * x + values["den_const"]
        assert float(np.min(np.abs(denominator))) > 0.1
    for values in PARAMETER_SETS["rational_cubic"]:
        denominator = 1.0 + values["b1"] * x + values["b2"] * x**2 + values["b3"] * x**3
        assert float(np.min(np.abs(denominator))) > 0.5
    for values in PARAMETER_SETS["power_saturation"]:
        assert float(np.min(np.abs(1.0 + values["rate"] * x / 2.0))) > 0.1
    for values in PARAMETER_SETS["power_law_offset"]:
        assert float(np.min(values["offset"] + x)) > 0.1


def test_the_power_law_reference_is_nan_where_core_is_below_its_domain() -> None:
    """Below ``offset + x = 0`` core's power law is NaN; so is the reference."""
    spec = reference_of("power_law_offset")
    assert spec is not None
    values = {"amplitude": 2.0, "offset": 1.0, "shape": 0.7}
    x = np.linspace(-6.0, -1.5, 10)
    core = _core_curve("power_law_offset", values, x)
    with np.errstate(invalid="ignore"):
        reference = evaluate_reference(spec, x, values)
    assert np.all(np.isnan(core))
    assert np.all(np.isnan(reference))


def test_the_kww_reference_with_a_negative_tau_is_finite_where_core_is_nan() -> None:
    """Outside the KWW domain (``tau <= 0``) the reference stays finite."""
    spec = reference_of("kww")
    assert spec is not None
    values = {"amplitude": 2.0, "tau": -1.0, "beta": 0.5}
    x = np.linspace(0.5, 5.0, 10)
    assert np.all(np.isnan(_core_curve("kww", values, x)))
    assert np.array_equal(evaluate_reference(spec, x, values), np.full(x.shape, 2.0))


def test_the_cauchy_reference_is_inf_where_core_is_nan_as_the_closed_form_overflows() -> None:
    """Inside the domain, ``c / x**4`` overflows below ``x = (c / DBL_MAX) ** (1/4)``.

    There the reference gives ``inf``, as the closed form does, and core gives NaN; just above,
    both are finite and agree.
    """
    spec = reference_of("cauchy_dispersion")
    assert spec is not None
    values = {"a": 1.5, "b": 0.01, "c": 0.0001}
    tiny = np.geomspace(1e-300, 1e-80, 12)
    with np.errstate(divide="ignore", over="ignore"):
        reference = evaluate_reference(spec, tiny, values)
    assert np.all(np.isposinf(reference))
    assert np.all(np.isnan(_core_curve("cauchy_dispersion", values, tiny)))
    above = np.array([1e-76, 1e-60])
    core_above = _core_curve("cauchy_dispersion", values, above)
    assert np.all(np.isfinite(core_above))
    np.testing.assert_allclose(evaluate_reference(spec, above, values), core_above, rtol=1e-12)


@pytest.mark.parametrize("kind", ["kww", "cauchy_dispersion"])
def test_a_branch_kind_is_zero_where_core_is_zero_and_its_grid_reaches_there(kind: str) -> None:
    """The grid holds points on both sides of 0, and the reference is 0 exactly where core is."""
    spec = reference_of(kind)
    assert spec is not None
    for values in PARAMETER_SETS[kind]:
        x = _grid(kind, values)
        core = _core_curve(kind, values, x)
        assert np.any(x < 0.0)
        assert np.any(x > 0.0)
        assert np.array_equal(evaluate_reference(spec, x, values) == 0.0, core == 0.0)


def _sign_changes(kind: str, values: dict[str, float], x: Vector) -> list[tuple[float, float]]:
    """Bisect every sign change of a core curve on a grid to two neighbouring doubles.

    Args:
        kind (str): The kernel kind.
        values (dict[str, float]): Its parameter values.
        x (Vector): The grid.

    Returns:
        list[tuple[float, float]]: The last double before and the first after each change.
    """
    signs = np.sign(_core_curve(kind, values, x))
    found: list[tuple[float, float]] = []
    for index in np.flatnonzero(signs[:-1] * signs[1:] < 0.0).tolist():
        low, high = float(x[index]), float(x[index + 1])
        while low < (middle := low + (high - low) / 2.0) < high:
            pair = np.asarray([middle, high])
            same = np.sign(_core_curve(kind, values, pair)[0]) == signs[index]
            low, high = (middle, high) if same else (low, middle)
        found.append((low, high))
    return found


SIGN_CHANGES = {
    "cauchy_dispersion": 1,
    "double_exponential": 1,
    "linear": 1,
    "mgh09_rational": 6,
    "power_saturation": 3,
    "quadratic": 2,
    "saturating_exponential": 3,
}
"""Sign changes over the three parameter sets of `PARAMETER_SETS`; the other kinds have none."""


@pytest.mark.parametrize("kind", sorted(PARAMETER_SETS))
def test_each_reference_holds_the_bound_next_to_every_sign_change(kind: str) -> None:
    r"""The absolute part of the bound is enough at a zero crossing, and not by luck.

    A value near a zero is a sum of terms $T_j$ that cancel, so its relative error has no bound
    and only the absolute one counts. With $u = 2^{-53}$, each of the $n$ roundings of one
    evaluation moves the sum by at most $u \sum |T_j|$, so two evaluations differ by at most
    $2 n u \sum |T_j|$, and by 0 when they take the same operations in the same order. The
    bound allows $10^{-15} h = 9.0\,u h$ for the height $h$. Most kinds here repeat core's order.
    The quadratic does not: it forms $a (d d)$ where core forms $(a d) d$, two roundings
    each, so near its zero, where $|a d^2| = 100$ and $h = 488$, the two differ by at most
    $4 u \cdot 100 = 0.8\,u h$. The bound can be met, so it is asserted unchanged.
    """
    spec = reference_of(kind)
    assert spec is not None
    count = 0
    for values in PARAMETER_SETS[kind]:
        grid = _grid(kind, values)
        height = float(np.max(np.abs(_core_curve(kind, values, grid))))
        for low, high in _sign_changes(kind, values, grid):
            count += 1
            away = (grid[1] - grid[0]) * np.geomspace(1e-17, 1.0, 200)
            x = np.unique(np.concatenate([low - away, [low, high], high + away]))
            core = _core_curve(kind, values, x)
            assert core.min() < 0.0 < core.max()
            deviation = np.abs(evaluate_reference(spec, x, values) - core)
            bound = REFERENCE_ATOL_SCALE * height + REFERENCE_RTOL * np.abs(core)
            assert np.all(deviation <= bound), (values, low)
    assert count == SIGN_CHANGES.get(kind, 0)


UNEXPOSED_SETS: dict[str, tuple[dict[str, float], ...]] = {
    "voigt": (
        {"amplitude": 1.0, "center": 0.0, "sigma": 1.0, "fraction": 0.5},
        {"amplitude": 250.0, "center": 7120.0, "sigma": 2.5, "fraction": 0.0},
        {"amplitude": -3.0, "center": -4.0, "sigma": 0.05, "fraction": 1.0},
    ),
    "polynomial2": (
        {"c0": 1.0, "c1": 0.5, "c2": 0.25, "x0": 0.0},
        {"c0": -12.5, "c1": 0.0, "c2": 0.0, "x0": 7120.0},
        {"c0": 3.0, "c1": -2.0, "c2": 1.0, "x0": 1.0},
    ),
    "logarithmic": (
        {"amplitude": 1.0, "x_off": 11.0},
        {"amplitude": 250.0, "x_off": 7100.0},
        {"amplitude": -3.0, "x_off": 10.01},
    ),
    "hill": (
        {"amplitude": 1.0, "x_half": 1.5, "n": 1.0},
        {"amplitude": 250.0, "x_half": 3.5, "n": 40.0},
        {"amplitude": -3.0, "x_half": 0.8, "n": -1.7},
        {"amplitude": 2.0, "x_half": 1.0, "n": 0.0},
    ),
}
"""Three parameter sets or more per unexposed kind; `voigt` holds both ends of ``fraction``, `hill`
every sign of ``n``, and `logarithmic` a zero and a point next to the end of its domain."""

SOLVER_KINDS = frozenset({"kinetic_ode"})
"""Kernels the installed core lists but cannot evaluate: no wheel holds the solver they need. Their
references are compared with closed forms (``tests/test_unexposed_references.py``)."""


def test_every_kernel_of_the_installed_core_has_a_reference_that_is_compared() -> None:
    """A kernel the compiled core adds fails here until it has a reference and a comparison.

    The comparison is with core, except for `SOLVER_KINDS`, which the installed core refuses.
    """
    registry = set(json.loads(_core.model_type_wire_strings()))
    assert registry == {member.value for member in ModelType}
    referenced = [spec.kind for spec in (*REFERENCES, *UNEXPOSED_REFERENCES)]
    referenced += [*MULTI_AXIS_KINDS, *FUNCTION_KINDS, *KINETIC_KINDS, "true_voigt"]
    assert len(referenced) == len(set(referenced))
    assert registry - set(referenced) == set()
    assert set(referenced) - registry == set()
    compared = {*PARAMETER_SETS, *UNEXPOSED_SETS, *(case.kind for case in CASES)}
    assert set(referenced) == {*compared, *SOLVER_KINDS, "gaussian2d", "gaussian_nd", "true_voigt"}
    assert compared.isdisjoint(SOLVER_KINDS)


VOIGT_SETS: tuple[dict[str, float], ...] = (
    {"amplitude": 1.0, "center": 0.0, "sigma": 1.0, "gamma": 1.0},
    {"amplitude": 250.0, "center": 7120.0, "sigma": 2.5, "gamma": 0.1},
    {"amplitude": -3.0, "center": -4.0, "sigma": 0.05, "gamma": 30.0},
    {"amplitude": 4.0, "center": 1.5, "sigma": 0.7, "gamma": 0.0},
    {"amplitude": 4.0, "center": 1.5, "sigma": 0.7, "gamma": 1e-6},
    {"amplitude": 2.0, "center": 0.3, "sigma": 0.2, "gamma": -1.9},
)
"""Voigt profiles: equal widths, nearly Gaussian, nearly Lorentzian, no and hardly any Lorentzian
width, and a negative one, which core takes by its size."""


@pytest.mark.parametrize("values", VOIGT_SETS)
def test_the_true_voigt_reference_agrees_with_the_core_kernel(values: dict[str, float]) -> None:
    """No exception is needed: the installed core has the Faddeeva fix."""
    half = PEAK_HALF_WIDTH * (values["sigma"] + abs(values["gamma"]))
    x = np.linspace(values["center"] - half, values["center"] + half, GRID_POINTS)
    core = core_kernel("true_voigt", values, x)
    height = float(np.max(np.abs(core)))
    deviation = np.abs(true_voigt_reference(x, **values) - core)
    assert np.all(deviation <= REFERENCE_ATOL_SCALE * height + REFERENCE_RTOL * np.abs(core))


def _faddeeva_oracle(x: float, y: float) -> float:
    with mpmath.workdps(50):
        z = mpmath.mpc(x, y)
        return float((mpmath.exp(-(z**2)) * mpmath.erfc(-1j * z)).real)


_STEP = math.sqrt(math.pi / FADDEEVA_NODES)
_POLE_LIMIT = math.pi / _STEP


@given(x=st.floats(min_value=-100.0, max_value=100.0), y=st.floats(min_value=1e-6, max_value=1e3))
@example(x=1.3, y=math.nextafter(_POLE_LIMIT, 0.0))
@example(x=1.3, y=_POLE_LIMIT)
@example(x=1.3, y=math.nextafter(_POLE_LIMIT, 10.0))
@example(x=math.nextafter(_STEP / 4.0, 0.0), y=1e-6)
@example(x=_STEP / 4.0, y=1e-6)
@example(x=math.nextafter(_STEP / 4.0, 1.0), y=1e-6)
@example(x=6.0, y=1e-6)
def test_the_faddeeva_reference_agrees_with_mpmath(x: float, y: float) -> None:
    """The real part holds a relative 1e-12, at the switches of the method as well."""
    value = float(faddeeva_real(np.asarray([x]), y)[0])
    assert value == pytest.approx(_faddeeva_oracle(x, y), rel=1e-12, abs=0.0)


def test_the_faddeeva_reference_on_the_real_axis_is_a_gaussian() -> None:
    x = np.linspace(-20.0, 20.0, 401)
    np.testing.assert_allclose(faddeeva_real(x, 0.0), np.exp(-x * x), rtol=1e-12, atol=0.0)
    assert faddeeva_real(np.zeros(0), 1.0).shape == (0,)


@pytest.mark.parametrize("spec", UNEXPOSED_REFERENCES, ids=lambda spec: spec.kind)
def test_each_unexposed_reference_agrees_with_the_core_kernel(spec: ReferenceSpec) -> None:
    for values in UNEXPOSED_SETS[spec.kind]:
        if spec.kind == "voigt":
            half = PEAK_HALF_WIDTH * values["sigma"]
            x = np.linspace(values["center"] - half, values["center"] + half, GRID_POINTS)
        else:
            x = np.linspace(*BACKGROUND_SPAN, GRID_POINTS) + values.get("x0", 0.0)
        core = core_kernel(spec.kind, values, x)
        height = float(np.max(np.abs(core)))
        deviation = np.abs(evaluate_reference(spec, x, values) - core)
        bound = REFERENCE_ATOL_SCALE * height + REFERENCE_RTOL * np.abs(core)
        assert np.all(deviation <= bound), (values, float(np.max(deviation)))


@pytest.mark.parametrize("spec", UNEXPOSED_REFERENCES, ids=lambda spec: spec.kind)
def test_the_emitted_unexposed_function_equals_its_reference_bit_for_bit(
    spec: ReferenceSpec,
) -> None:
    module = ast.fix_missing_locations(ast.Module(body=[reference_function(spec)], type_ignores=[]))
    scope: dict[str, object] = {"np": np, "math": math}
    exec(compile(module, "<reference>", "exec"), scope)  # noqa: S102  # the emitter's own code
    function = scope[spec.kind]
    assert callable(function)
    x = np.linspace(*BACKGROUND_SPAN, GRID_POINTS)
    for values in UNEXPOSED_SETS[spec.kind]:
        emitted = np.asarray(function(x, *(values[name] for name in spec.parameters)))
        assert np.array_equal(emitted, evaluate_reference(spec, x, values))


class _Peak(BaseModel):
    """One parameter set of a Gaussian on several axes.

    Attributes:
        amplitude (float): The height.
        centers (tuple[float, ...]): The centre of each axis.
        sigmas (tuple[float, ...]): The width of each axis.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    amplitude: float
    centers: tuple[float, ...]
    sigmas: tuple[float, ...]


PEAKS_2D = (
    _Peak(amplitude=1.0, centers=(0.0, 0.0), sigmas=(1.0, 1.0)),
    _Peak(amplitude=250.0, centers=(7120.0, 6400.0), sigmas=(2.5, 0.4)),
    _Peak(amplitude=-3.0, centers=(-4.0, 0.5), sigmas=(0.05, -30.0)),
)
"""Three sets on two axes: equal, unequal and a negative width, which enters squared."""

PEAKS_ND = (
    _Peak(amplitude=2.0, centers=(1.5,), sigmas=(0.7,)),
    *PEAKS_2D,
    _Peak(amplitude=5.0, centers=(1.0, -2.0, 7120.0), sigmas=(0.5, 3.0, 2.5)),
)
"""Sets on one, two and three axes."""

POINTS_PER_AXIS: dict[int, int] = {1: GRID_POINTS, 2: 32, 3: 10}
"""Points along each axis, so that a grid holds at least `GRID_POINTS` points."""


def _points(peak: _Peak) -> Vector:
    """Build a grid of 1.0e3 points around the peak, twenty widths to each side.

    Args:
        peak (_Peak): The parameter set.

    Returns:
        Vector: One row of coordinates per point, the peak's centre added as the last row.
    """
    count = POINTS_PER_AXIS[len(peak.centers)]
    axes = [
        np.linspace(c - PEAK_HALF_WIDTH * abs(s), c + PEAK_HALF_WIDTH * abs(s), count)
        for c, s in zip(peak.centers, peak.sigmas, strict=True)
    ]
    grid = np.stack([axis.ravel() for axis in np.meshgrid(*axes, indexing="ij")], axis=1)
    return np.concatenate([grid, np.asarray([peak.centers])])


def _assert_within_bound(reference: Vector, core: Vector) -> None:
    """Assert the deviation bound between a reference and core.

    Args:
        reference (Vector): The reference's values.
        core (Vector): Core's values.
    """
    assert core.size >= GRID_POINTS
    assert reference.shape == core.shape
    height = float(np.max(np.abs(core)))
    assert height > 0.0
    bound = REFERENCE_ATOL_SCALE * height + REFERENCE_RTOL * np.abs(core)
    assert np.all(np.abs(reference - core) <= bound)


@pytest.mark.parametrize("peak", PEAKS_2D)
def test_the_gaussian2d_reference_agrees_with_the_core_kernel(peak: _Peak) -> None:
    (center_x, center_y), (sigma_x, sigma_y) = peak.centers, peak.sigmas
    values = {
        "amplitude": peak.amplitude,
        "center_x": center_x,
        "center_y": center_y,
        "sigma_x": sigma_x,
        "sigma_y": sigma_y,
    }
    points = _points(peak)
    reference = gaussian2d_reference(
        points,
        amplitude=peak.amplitude,
        centers=(center_x, center_y),
        sigmas=(sigma_x, sigma_y),
    )
    _assert_within_bound(reference, core_points("gaussian2d", values, points))


@pytest.mark.parametrize("peak", PEAKS_ND)
def test_the_gaussian_nd_reference_agrees_with_the_core_kernel(peak: _Peak) -> None:
    values = {
        "amplitude": peak.amplitude,
        **{f"center_{i}": c for i, c in enumerate(peak.centers)},
        **{f"sigma_{i}": s for i, s in enumerate(peak.sigmas)},
    }
    points = _points(peak)
    reference = gaussian_nd_reference(
        points, amplitude=peak.amplitude, centers=peak.centers, sigmas=peak.sigmas
    )
    _assert_within_bound(reference, core_points("gaussian_nd", values, points))


@pytest.mark.parametrize(
    ("shape", "centers", "sigmas"),
    [
        ((4, 3), (0.0, 0.0), (1.0, 1.0)),
        ((4, 1), (0.0, 0.0), (1.0, 1.0)),
        ((4, 2), (0.0, 0.0), (1.0,)),
        ((4, 2), (0.0,), (1.0, 1.0)),
        ((2,), (0.0, 0.0), (1.0, 1.0)),
        ((4, 2, 1), (0.0, 0.0), (1.0, 1.0)),
    ],
)
def test_the_gaussian_nd_reference_refuses_points_of_another_dimension(
    shape: tuple[int, ...], centers: tuple[float, ...], sigmas: tuple[float, ...]
) -> None:
    with pytest.raises(ValueError, match="number of axes"):
        gaussian_nd_reference(np.zeros(shape), amplitude=1.0, centers=centers, sigmas=sigmas)


def test_the_gaussian_nd_reference_of_no_point_is_empty() -> None:
    empty = gaussian_nd_reference(
        np.zeros((0, 2)), amplitude=1.0, centers=(0.0, 0.0), sigmas=(1.0, 1.0)
    )
    assert empty.shape == (0,)


_FINITE = st.floats(min_value=-1e6, max_value=1e6)
_WIDTH = st.floats(min_value=1e-3, max_value=1e3)


@given(axes=st.lists(st.tuples(_FINITE, _WIDTH), min_size=1, max_size=4), amplitude=_FINITE)
def test_the_gaussian_nd_reference_gives_the_amplitude_at_the_centre_and_less_elsewhere(
    axes: list[tuple[float, float]], amplitude: float
) -> None:
    centers = tuple(center for center, _ in axes)
    sigmas = tuple(sigma for _, sigma in axes)
    points = np.asarray([centers, [c + s for c, s in axes]])
    at_centre, away = gaussian_nd_reference(
        points, amplitude=amplitude, centers=centers, sigmas=sigmas
    )
    assert at_centre == amplitude
    assert abs(away) <= abs(amplitude)
