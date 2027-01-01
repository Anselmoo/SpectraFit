"""The difference step comes from the feature scale of a parameter.

Oracles: the formula of every component kind in 40-digit arithmetic, differentiated there (mpmath),
and closed forms in NumPy for the Gaussian, its sandwich and ties. None shares the product's code.
"""

import functools
import math
from collections.abc import Callable, Mapping
from typing import Final, get_args

import mpmath
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from mpmath.ctx_mp_python import _mpf
from pydantic import BaseModel

from spectrafit.fitting import FitData, FitRequest, TrfSettings, fit_spectrum
from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting.difference_steps import H_CENTRAL, H_ONE_SIDED
from spectrafit.fitting.engine import Vector
from spectrafit.fitting.linearisation import Linearisation, linearise
from spectrafit.fitting.stationarity import check_stationarity, format_stationarity
from spectrafit.fitting.t0 import t0_from, t0_uncertainty
from spectrafit.model.components import (
    AreaRatioTie,
    ComponentModel,
    ConstantBackground,
    FitModel,
    GaussianPeak,
    OffsetTie,
    ParameterSpec,
    QuadraticBackground,
    RatioTie,
    TaucEdge,
    TrueVoigtPeak,
    component_by_id,
    component_parameters,
    parameter_specs,
    qualified,
    tie_slopes,
)
from spectrafit.model.feature_scale import Extent
from spectrafit.project.uncertainty import Covariance, NoSigma, Sigma, T0Diagnostics

pytestmark = []

type MpReal = _mpf

KINDS: Final[dict[str, type[ComponentModel]]] = {
    str(cls.model_fields["kind"].default): cls for cls in get_args(ComponentModel.__value__)
}


class Point(BaseModel):
    """The values of one component and the axis it is differenced on.

    Attributes:
        low (float): First point.
        high (float): Last point.
        values (dict[str, float]): Parameter values by name.
    """

    low: float
    high: float
    values: dict[str, float]

    @property
    def x(self) -> Vector:
        """Give the axis.

        Returns:
            Vector: 201 points from ``low`` to ``high``.
        """
        return np.linspace(self.low, self.high, 201)


def _at(low: float, high: float, **values: float) -> Point:
    return Point(low=low, high=high, values=values)


def _peak(center: float, width: float, **more: float) -> Point:
    span = 8.0 * width
    return _at(center - span, center + span, amplitude=90.0, center=center, sigma=width, **more)


POINTS: Final[dict[str, tuple[Point, ...]]] = {
    "gaussian": (_peak(7112.0, 0.1), _peak(0.0, 2.0), _peak(1e5, 1.0)),
    "lorentzian": (_peak(7112.0, 0.1), _peak(0.0, 2.0)),
    "arctan_step": (_peak(7112.0, 0.1), _peak(0.0, 2.0)),
    "erfc_step": (_peak(7112.0, 0.1), _peak(0.0, 2.0)),
    "tanh_step": (_peak(7112.0, 0.1), _peak(0.0, 2.0)),
    "linear": (
        _at(7000.0, 7200.0, slope=0.01, intercept=-60.0),
        _at(0.0, 5.0, slope=0.0, intercept=0.0),
    ),
    "constant": (_at(0.0, 5.0, c=0.0), _at(0.0, 5.0, c=1e6)),
    "quadratic": (
        _at(7000.0, 7200.0, amplitude=0.02, center=7112.0, offset=3.0),
        _at(-5.0, 5.0, amplitude=0.02, center=0.0, offset=0.0),
    ),
    "pseudo_voigt": (_peak(7112.0, 0.1, fraction=0.4), _peak(0.0, 2.0, fraction=0.4)),
    "true_voigt": (
        _peak(7112.0, 0.1, gamma=0.05),
        _peak(0.0, 2.0, gamma=1.0),
        _at(-8.0, 8.0, amplitude=90.0, center=0.0, sigma=1e-3, gamma=1.0),
    ),
    "generalised_logistic": (
        _at(7100.0, 7120.0, amplitude=5.0, shift=14224.0, rate=2.0, shape=0.7),
        _at(-5.0, 5.0, amplitude=5.0, shift=0.0, rate=2.0, shape=1.0),
    ),
    "tauc": (_at(1.0, 4.0, amplitude=3.0, e_gap=0.5, exponent=2.0),),
    "double_exponential": (
        _at(0.0, 50.0, A1=5.0, lam1=1.0, A2=0.0, lam2=1e-9),
        _at(0.0, 5000.0, A1=5.0, lam1=0.02, A2=2.0, lam2=1e-3),
    ),
    "kww": (
        _at(0.1, 50.0, amplitude=5.0, tau=8.0, beta=0.6),
        _at(0.9, 1.1, amplitude=1.0, tau=1.0, beta=100.0),
    ),
    "exp_over_linear": (
        _at(0.5, 6.0, rate=0.19, lin_const=0.006, lin_slope=0.0105),
        _at(0.5, 6.0, rate=0.0, lin_const=0.0, lin_slope=0.01),
        _at(0.5, 6.0, rate=1e-9, lin_const=0.02, lin_slope=0.0),
        _at(1.0, 2.0, rate=0.1, lin_const=2.001, lin_slope=-1.0),
    ),
    "power_law_offset": (
        _at(100.0, 500.0, amplitude=5.0, offset=0.0, shape=0.4),
        _at(7112.0, 7300.0, amplitude=5.0, offset=-7110.0, shape=0.9),
        _at(1.0, 2.0, amplitude=1.0, offset=0.0, shape=0.01),
    ),
    "pearson7": (_peak(7112.0, 0.1, m=1.5),),
    "split_pearson7": (
        _at(
            7111.0, 7113.0, amplitude=9.0, center=7112.0, sigma_l=0.1, sigma_r=0.3, m_l=1.5, m_r=4.0
        ),
    ),
    "moffat": (_peak(7112.0, 0.1, beta=1.5),),
    "students_t": (_peak(7112.0, 0.1, nu=3.0),),
    "log_normal": (_at(5000.0, 9000.0, amplitude=9.0, center=7112.0, sigma=0.02),),
    "split_gaussian": (
        _at(7111.0, 7113.0, amplitude=9.0, center=7112.0, sigma_l=0.1, sigma_r=0.3),
    ),
    "skewed_gaussian": (_peak(7112.0, 0.1, gamma=3.0), _peak(0.0, 2.0, gamma=0.0)),
    "exp_gaussian": (_peak(7112.0, 0.1, gamma=4.0), _peak(0.0, 0.1, gamma=1e-9)),
    "mgh09_rational": (
        _at(0.06, 4.0, amplitude=0.19, num_lin=0.19, den_lin=0.12, den_const=0.14),
        _at(0.06, 4.0, amplitude=0.19, num_lin=0.0, den_lin=0.12, den_const=0.0),
    ),
    "rational_cubic": (
        _at(
            14.0,
            850.0,
            a0=1.08,
            a1=-0.123,
            a2=4.09e-3,
            a3=-1.43e-6,
            b1=-5.76e-3,
            b2=2.41e-4,
            b3=-1.23e-7,
        ),
        _at(0.0, 5.0, a0=1.0, a1=0.0, a2=0.0, a3=0.0, b1=0.0, b2=0.0, b3=0.0),
    ),
    "power_saturation": (_at(0.0, 50.0, amplitude=5.0, rate=0.1),),
    "saturating_exponential": (
        _at(0.0, 50.0, amplitude=5.0, rate=0.1),
        _at(0.0, 50.0, amplitude=5.0, rate=1e-9),
    ),
    "fano": (_at(7111.0, 7113.0, amplitude=9.0, center=7112.0, gamma=0.1, q=0.0),),
    "breit_wigner": (_peak(7112.0, 0.1, q=-4.0),),
    "doniach_sunjic": (_peak(7112.0, 0.1, gamma=0.1),),
    "harmonic_ir": (_at(1500.0, 1700.0, amplitude=1e9, center=1600.0, sigma=8.0),),
    "asym_ir": (_peak(7112.0, 0.1, k=30.0), _peak(1600.0, 8.0, k=0.0)),
    "cauchy_dispersion": (_at(400.0, 800.0, a=1.5, b=4e3, c=2e8),),
}


def _side(u: MpReal, left: MpReal, right: MpReal) -> MpReal:
    return left if u < 0 else right


def _exp(exponent: MpReal) -> MpReal:
    value = mpmath.exp(exponent)
    assert isinstance(value, _mpf)
    return value


def _gauss(u: MpReal) -> MpReal:
    value = _exp(-u * u / 2)
    assert isinstance(value, _mpf)
    return value


def _pearson(u: MpReal, m: MpReal) -> MpReal:
    value = (1 + u * u * (mpmath.power(2, 1 / m) - 1)) ** -m
    assert isinstance(value, _mpf)
    return value


def _voigt(x: MpReal, s: MpReal, g: MpReal) -> MpReal:
    """The Faddeeva function through erfc, as ``exp(-z^2) erfc(-i z)``.

    Args:
        x (MpReal): Distance from the centre.
        s (MpReal): Gaussian width.
        g (MpReal): Lorentzian width.

    Returns:
        MpReal: ``Re w(z) / Re w(z0)``.
    """

    def w(at: MpReal) -> MpReal:
        z = mpmath.mpc(at, g) / (s * mpmath.sqrt(2))
        value = mpmath.re(mpmath.exp(-z * z) * mpmath.erfc(mpmath.mpc(0, -1) * z))
        assert isinstance(value, _mpf)
        return value

    value = w(x) / w(mpmath.mpf(0))
    assert isinstance(value, _mpf)
    return value


def _doniach(u: MpReal, g: MpReal) -> MpReal:
    phase = mpmath.pi * g / 2 + (1 - g) * mpmath.atan(u)
    value = mpmath.cos(phase) / (1 + u * u) ** ((1 - g) / 2)
    assert isinstance(value, _mpf)
    return value


def _emg(x: MpReal, c: MpReal, s: MpReal, g: MpReal) -> MpReal:
    tail = mpmath.erfc((c + g * s * s - x) / (s * mpmath.sqrt(2)))
    value = g / 2 * _exp(g * (c - x) + (g * s) ** 2 / 2) * tail
    assert isinstance(value, _mpf)
    return value


CURVES: Final[dict[str, Callable[..., MpReal]]] = {
    "gaussian": lambda x, a, c, s: a * _gauss((x - c) / s),
    "lorentzian": lambda x, a, c, s: a / (1 + ((x - c) / s) ** 2),
    "arctan_step": lambda x, a, c, s: a * (0.5 + mpmath.atan((x - c) / s) / mpmath.pi),
    "erfc_step": lambda x, a, c, s: a / 2 * mpmath.erfc((x - c) / (s * mpmath.sqrt(2))),
    "tanh_step": lambda x, a, c, s: a / 2 * (1 + mpmath.tanh((x - c) / s)),
    "linear": lambda x, m, b: m * x + b,
    "constant": lambda _x, c: c,
    "quadratic": lambda x, a, c, b: a * (x - c) ** 2 + b,
    "pseudo_voigt": lambda x, a, c, s, f: (
        a * (f / (1 + ((x - c) / s) ** 2) + (1 - f) * _gauss((x - c) / s))
    ),
    "true_voigt": lambda x, a, c, s, g: a * _voigt(x - c, s, g),
    "generalised_logistic": lambda x, a, b, r, m: a * (1 + _exp(b - r * x)) ** (-1 / m),
    "tauc": lambda x, a, e, p: a * (x - e) ** p,
    "double_exponential": lambda x, a, k, b, m: a * _exp(-k * x) + b * _exp(-m * x),
    "kww": lambda x, a, t, b: a * _exp(-((x / t) ** b)),
    "exp_over_linear": lambda x, r, c, m: _exp(-r * x) / (c + m * x),
    "power_law_offset": lambda x, a, o, m: a * (o + x) ** (-1 / m),
    "pearson7": lambda x, a, c, s, m: a * _pearson((x - c) / s, m),
    "split_pearson7": lambda x, a, c, s, t, m, n: (
        a * _pearson((x - c) / _side(x - c, s, t), _side(x - c, m, n))
    ),
    "moffat": lambda x, a, c, s, b: a * (1 + ((x - c) / s) ** 2) ** -b,
    "students_t": lambda x, a, c, s, n: a * (1 + ((x - c) / s) ** 2 / n) ** (-(n + 1) / 2),
    "log_normal": lambda x, a, c, s: a * _gauss(mpmath.log(x / c) / s),
    "split_gaussian": lambda x, a, c, s, t: a * _gauss((x - c) / _side(x - c, s, t)),
    "skewed_gaussian": lambda x, a, c, s, g: (
        a * _gauss((x - c) / s) * (1 + mpmath.erf(g * (x - c) / (s * mpmath.sqrt(2))))
    ),
    "exp_gaussian": lambda x, a, c, s, g: a * _emg(x, c, s, g),
    "mgh09_rational": lambda x, a, n, d, e: a * (x * x + n * x) / (x * x + d * x + e),
    "rational_cubic": lambda x, a, b, c, d, e, f, g: (
        (a + x * (b + x * (c + x * d))) / (1 + x * (e + x * (f + x * g)))
    ),
    "power_saturation": lambda x, a, r: a * (1 - (1 + r * x / 2) ** -2),
    "saturating_exponential": lambda x, a, r: a * (1 - _exp(-r * x)),
    "fano": lambda x, a, c, g, q: a * (q + (x - c) / g) ** 2 / (1 + ((x - c) / g) ** 2),
    "breit_wigner": lambda x, a, c, s, q: a * (q * s / 2 + x - c) ** 2 / (s * s / 4 + (x - c) ** 2),
    "doniach_sunjic": lambda x, a, c, s, g: a * _doniach((x - c) / s, g),
    "harmonic_ir": lambda x, a, c, s: a / ((c * c - x * x) ** 2 + (s * x) ** 2),
    "asym_ir": lambda x, a, c, s, k: a * _gauss((x - c) / s) / (1 + _exp(-k * (x - c))),
    "cauchy_dispersion": lambda x, a, b, c: a + b / x**2 + c / x**4,
}
"""Each kind as its class docstring writes it, the parameters in declaration order."""


def _exact(kind: str, values: Mapping[str, float], x: Vector) -> Vector:
    """Return the Jacobian of a kind, differentiated in 40 digits.

    Args:
        kind (str): The kind.
        values (Mapping[str, float]): Its parameter values, declaration order.
        x (Vector): The points.

    Returns:
        Vector: Points by parameters.
    """
    at = [mpmath.mpf(value) for value in values.values()]
    out = np.empty((x.size, len(at)))
    with mpmath.workdps(40):
        for i, point in enumerate(x):
            here = functools.partial(CURVES[kind], mpmath.mpf(float(point)))
            for j in range(len(at)):
                order = tuple(int(k == j) for k in range(len(at)))
                out[i, j] = float(mpmath.re(mpmath.diff(here, tuple(at), order)))
    return out


def _component(kind: str, values: Mapping[str, float], **more: ParameterSpec) -> ComponentModel:
    specs = {name: ParameterSpec(value=value) for name, value in values.items()}
    return KINDS[kind].model_validate({"id": "p", **specs, **more})


def _name(model: FitModel, component: str, parameter: str) -> str:
    return qualified(component_by_id(model, component), parameter)


def _values(model: FitModel) -> dict[str, float]:
    return {name: spec.value for name, spec in parameter_specs(model)}


def _data(x: Vector, y: Vector | None = None) -> FitData:
    observed = np.zeros_like(x) if y is None else y
    return FitData(x=tuple(x), y=tuple(observed), axis_unit="eV", value_unit="1")


def _linearised(model: FitModel, x: Vector, values: Mapping[str, float]) -> Linearisation:
    data, engine = _data(x), CoreEngine()
    return linearise(lambda v: engine.evaluate(model, data, v), model, data, values)


def _worst(actual: Vector, exact: Vector) -> float:
    """Return the largest relative error of the columns, in the norm."""
    size = np.linalg.norm(exact, axis=0)
    error = np.linalg.norm(actual - exact, axis=0)
    return float(np.max(np.where(size > 0.0, error / np.where(size > 0.0, size, 1.0), error)))


def test_every_component_states_a_scale_or_none_for_every_parameter() -> None:
    assert set(POINTS) == set(KINDS)
    without = set()
    for kind, cls in KINDS.items():
        component = _component(kind, POINTS[kind][0].values)
        names = [name for name, _ in component_parameters(component)]
        assert [name for name, _ in cls.FEATURE_SCALES] == names
        without |= {(kind, name) for name, scale in cls.FEATURE_SCALES if scale is None}
    assert without == {("tauc", "e_gap")}


@pytest.mark.parametrize(
    ("kind", "k"), [(kind, k) for kind, points in POINTS.items() for k in range(len(points))]
)
def test_every_column_is_the_exact_derivative(kind: str, k: int) -> None:
    """To 2e-8 of the column's norm, at keV energies, at parameters of 0 and at rates near 0.

    The kernel of ``exp_gaussian`` forms ``center + gamma sigma**2 - x``, which rounds at 7112 by
    1e-12 of an axis unit, so its value carries 3e-13 and its columns by the widths 3e-7.
    """
    point = POINTS[kind][k]
    model = FitModel(components=(_component(kind, point.values),))
    lin = _linearised(model, point.x, _values(model))
    rows = np.arange(3, point.x.size, 8)
    exact = _exact(kind, point.values, point.x[rows])
    limit = 1e-6 if kind == "exp_gaussian" else 2e-8
    assert (lin.unresolved, lin.refused) == ((), ())
    assert _worst(lin.jacobian_array()[rows], exact) < limit


def _gaussian_columns(x: Vector, height: float, center: float, width: float) -> Vector:
    u = (x - center) / width
    g = np.exp(-0.5 * u * u)
    return np.column_stack([g, height * g * u / width, height * g * u * u / width])


@pytest.mark.parametrize(
    ("center", "width"),
    [
        (10.0, 1.0),
        (700.0, 1.0),
        (7112.0, 1.0),
        (7112.0, 0.5),
        (7112.0, 0.1),
        (7112.0, 0.05),
        (20000.0, 0.1),
        (1e5, 1.0),
    ],
)
def test_both_errors_of_a_position_are_exact_at_any_energy(center: float, width: float) -> None:
    """Eight cases; a step from the position's size was off by up to 0.11 (HC0) and 0.18 (T0)."""
    x = np.linspace(center - 10.0 * width, center + 10.0 * width, 201)
    model = FitModel(
        components=(
            GaussianPeak(
                id="p",
                amplitude=ParameterSpec(value=100.0),
                center=ParameterSpec(value=center),
                sigma=ParameterSpec(value=width),
            ),
            ConstantBackground(id="bg", c=ParameterSpec(value=20.0)),
        )
    )
    values = _values(model)
    exact = np.column_stack([_gaussian_columns(x, 100.0, center, width), np.ones_like(x)])
    curve = 100.0 * exact[:, 0] + 20.0
    data = _data(x, np.random.default_rng(5).poisson(curve).astype(float))
    engine = CoreEngine()
    result = t0_uncertainty(lambda v: engine.evaluate(model, data, v), model, data, values)

    residual = np.asarray(data.y) - curve
    size = np.linalg.norm(exact, axis=0)
    bread = np.linalg.pinv(exact / size) / size[:, None]
    robust = np.sqrt(np.sum((bread * residual) ** 2, axis=1))
    normal = np.sqrt(residual @ residual / (x.size - 4) * np.sum(bread**2, axis=1))
    diagnostics = result.diagnostics
    assert isinstance(diagnostics, T0Diagnostics)
    assert isinstance(diagnostics.sandwich, Covariance)
    shown = np.sqrt(np.diag(np.asarray(diagnostics.sandwich.matrix, dtype=np.float64)))
    assert shown == pytest.approx(robust, rel=1e-9, abs=0.0)
    sigmas = [p.sigma.value for p in result.parameters if isinstance(p.sigma, Sigma)]
    assert sigmas == pytest.approx(normal.tolist(), rel=1e-9, abs=0.0)


def _fixed(value: float) -> ParameterSpec:
    return ParameterSpec(value=value, vary=False)


def _tied(width: float, *, slope: float = 1.0) -> tuple[FitModel, dict[str, float]]:
    """Give three Gaussians: ``b`` follows ``a``, ``c`` follows ``b``.

    Args:
        width (float): Width of ``c``; the others are wider.
        slope (float): Factor of the ratio tie from the centre of ``b`` to that of ``c``.

    Returns:
        tuple[FitModel, dict[str, float]]: The model and its endpoint; tied values stay at their
            start values, as an engine that has not applied the ties returns them.
    """
    a = GaussianPeak(
        id="a",
        amplitude=ParameterSpec(value=30.0),
        center=ParameterSpec(value=7100.0),
        sigma=ParameterSpec(value=2.0),
    )
    b = GaussianPeak(id="b", amplitude=_fixed(1.0), center=_fixed(0.0), sigma=_fixed(1.0))
    c = GaussianPeak(id="c", amplitude=_fixed(9.0), center=_fixed(0.0), sigma=_fixed(width))
    ties = (
        RatioTie(target=c.ref.center, source=b.ref.center, factor=slope),
        OffsetTie(target=b.ref.center, source=a.ref.center, delta=5.7),
        AreaRatioTie(target_component="b", source_component="a", factor=0.5),
    )
    model = FitModel(components=(a, b, c), ties=ties)
    return model, _values(model)


def test_a_tied_parameter_takes_the_smallest_scale_downstream() -> None:
    """The narrowest peak decides, divided by the slope of the tie that leads to it."""
    for width, slope, scale in ((0.05, 1.0, 0.05), (0.05, 0.5, 0.1), (3.0, 1.0, 1.0)):
        model, values = _tied(width, slope=slope)
        lin = _linearised(model, np.linspace(3500.0, 7150.0, 201), values)
        steps = {name: step for name, _, step in lin.plan}
        assert steps[_name(model, "a", "center")] == pytest.approx(H_CENTRAL * scale, rel=1e-12)
        assert steps[_name(model, "a", "sigma")] == pytest.approx(H_CENTRAL * 2.0, rel=1e-12)


def test_a_tied_column_is_the_closed_form() -> None:
    """The columns of ``a`` with ``b`` and ``c`` moving along, to the rounding of a tied centre."""
    model, values = _tied(0.05)
    x = np.linspace(7085.0, 7120.0, 1401)
    lin = _linearised(model, x, values)
    a = _gaussian_columns(x, 30.0, 7100.0, 2.0)
    b = _gaussian_columns(x, 0.5 * 30.0 * 2.0, 7105.7, 1.0)
    c = _gaussian_columns(x, 9.0, 7105.7, 0.05)
    exact = np.column_stack(
        [a[:, 0] + 1.0 * b[:, 0], a[:, 1] + b[:, 1] + c[:, 1], a[:, 2] + 15.0 * b[:, 0]]
    )
    assert _worst(lin.jacobian_array(), exact) < 3e-6


@pytest.mark.parametrize("height", [0.0, 4.0])
def test_a_silent_peak_downstream_does_not_shorten_the_step(height: float) -> None:
    """A tied width of a peak with amplitude 0 moves no curve, so its scale does not count."""
    a = GaussianPeak(
        id="a", amplitude=_fixed(5.0), center=ParameterSpec(value=7100.0), sigma=_fixed(2.0)
    )
    b = GaussianPeak(id="b", amplitude=_fixed(height), center=_fixed(0.0), sigma=_fixed(1e-3))
    ties = (OffsetTie(target=b.ref.center, source=a.ref.center, delta=5.0),)
    model = FitModel(components=(a, b), ties=ties)
    ((_, _, step),) = _linearised(model, np.linspace(7090.0, 7110.0, 201), _values(model)).plan
    assert step == pytest.approx(H_CENTRAL * (1e-3 if height else 2.0), rel=1e-12)


def test_a_parameter_that_moves_nothing_keeps_a_finite_step() -> None:
    """At amplitude 0 with the exclusion off by a free bound: a zero column, no failure."""
    peak = GaussianPeak(
        id="p",
        amplitude=ParameterSpec(value=0.0),
        center=ParameterSpec(value=5.0),
        sigma=_fixed(1.0),
    )
    model = FitModel(components=(peak,))
    lin = _linearised(model, np.linspace(0.0, 10.0, 21), _values(model))
    assert lin.plan[1] == (_name(model, "p", "center"), "central", H_CENTRAL * 5.0)
    assert not lin.jacobian_array()[:, 1].any()


@settings(max_examples=60, deadline=None)
@given(width=st.floats(0.01, 50.0), height=st.floats(1e-3, 1e6), factor=st.floats(0.01, 10.0))
def test_ties_that_cancel_cost_no_column(width: float, height: float, factor: float) -> None:
    """A spin-orbit pair of one width with an area ratio: the width moves no height.

    The slope of the tied height by the width is 0 up to rounding, so its lost shift says nothing.
    """
    a = GaussianPeak(
        id="a",
        amplitude=ParameterSpec(value=height),
        center=ParameterSpec(value=8048.1),
        sigma=ParameterSpec(value=width),
    )
    b = GaussianPeak(id="b", amplitude=_fixed(1.0), center=_fixed(0.0), sigma=_fixed(1.0))
    ties = (
        OffsetTie(target=b.ref.center, source=a.ref.center, delta=-19.95),
        RatioTie(target=b.ref.sigma, source=a.ref.sigma, factor=1.0),
        AreaRatioTie(target_component="b", source_component="a", factor=factor),
    )
    model = FitModel(components=(a, b), ties=ties)
    x = 8048.1 + width * np.linspace(-4.0, 4.0, 81)
    lin = _linearised(model, x, _values(model))
    assert (lin.unresolved, lin.refused) == ((), ())


def test_the_slopes_of_a_chain_of_ties() -> None:
    model, values = _tied(0.05, slope=-3.0)
    assert tie_slopes(model, values, _name(model, "a", "center")) == {
        _name(model, "b", "center"): 1.0,
        _name(model, "c", "center"): -3.0,
    }
    assert tie_slopes(model, values, _name(model, "a", "sigma")) == {
        _name(model, "b", "amplitude"): 15.0
    }
    assert tie_slopes(model, values, _name(model, "a", "amplitude")) == {
        _name(model, "b", "amplitude"): 1.0
    }
    assert tie_slopes(model, values, _name(model, "c", "sigma")) == {}


def test_an_area_tie_follows_a_tied_width_of_its_own_peak() -> None:
    """``a_t = f a_s s_s / s_t`` with ``s_t`` tied to a third peak: slope ``-a_t / s_t`` times 2."""
    free = ParameterSpec
    a, b, w = (
        GaussianPeak(
            id="a", amplitude=free(value=30.0), center=free(value=0.0), sigma=free(value=2.0)
        ),
        GaussianPeak(id="b", amplitude=_fixed(5.0), center=_fixed(0.0), sigma=_fixed(6.0)),
        GaussianPeak(
            id="w", amplitude=free(value=1.0), center=free(value=0.0), sigma=free(value=3.0)
        ),
    )
    ties = (
        AreaRatioTie(target_component="b", source_component="a", factor=0.5),
        RatioTie(target=b.ref.sigma, source=w.ref.sigma, factor=2.0),
    )
    model = FitModel(components=(a, b, w), ties=ties)
    slopes = tie_slopes(model, _values(model), _name(model, "w", "sigma"))
    assert slopes == pytest.approx(
        {_name(model, "b", "sigma"): 2.0, _name(model, "b", "amplitude"): -5.0 / 6.0 * 2.0}
    )


def _tauc(e_gap: float, exponent: float) -> FitModel:
    edge = TaucEdge(
        id="p",
        amplitude=ParameterSpec(value=3.0),
        e_gap=ParameterSpec(value=e_gap),
        exponent=_fixed(exponent),
    )
    return FitModel(components=(edge,))


def test_a_parameter_without_a_scale_is_differenced_with_two_steps() -> None:
    """The onset of a power law starts from the axis; the finer column is used."""
    x = np.linspace(1.0, 4.0, 201)
    model = _tauc(2.0, 2.0)
    data, engine, seen = _data(x), CoreEngine(), []

    def evaluate(values: Mapping[str, float]) -> Vector:
        seen.append(values[_name(model, "p", "e_gap")])
        return engine.evaluate(model, data, values)

    lin = linearise(evaluate, model, data, {**_values(model), _name(model, "p", "e_gap"): 2.003})
    assert {name: step for name, _, step in lin.plan}[
        _name(model, "p", "e_gap")
    ] == H_CENTRAL * 3.0 / 2.0
    assert len({value for value in seen if value != 2.003}) == 4
    assert lin.unresolved == ()


@pytest.mark.parametrize(
    ("amplitude", "exponent", "background", "resolved"),
    [(3.0, 0.5, 1e4, False), (1e-3, 2.0, 1e6, True)],
    ids=["an infinite slope on a background", "a small edge near rounding"],
)
def test_rounding_neither_hides_nor_fakes_a_dependence_on_the_step(
    amplitude: float, exponent: float, background: float, *, resolved: bool
) -> None:
    """The two columns may differ by ten roundings of the whole curve, not by more."""
    edge = _tauc(2.5, exponent).components[0]
    height = {"amplitude": ParameterSpec(value=amplitude)}
    floor = ConstantBackground(id="bg", c=_fixed(background))
    model = FitModel(components=(edge.model_copy(update=height), floor))
    lin = _linearised(model, np.linspace(1.0, 4.0, 201), _values(model))
    assert (lin.unresolved == ()) is resolved


def test_a_column_that_depends_on_the_step_is_reported() -> None:
    """A direct gap on a sample: the slope there is infinite, so no step gives the derivative."""
    model = _tauc(2.5, 0.5)
    x = np.linspace(1.0, 4.0, 201)
    data, engine = _data(x, np.full(x.size, 1.0)), CoreEngine()
    values = _values(model)
    assert values[_name(model, "p", "e_gap")] in x
    result = t0_uncertainty(lambda v: engine.evaluate(model, data, v), model, data, values)
    assert "derivative_unresolved" in result.verdict.reasons
    check = check_stationarity(lambda v: engine.evaluate(model, data, v), model, data, values)
    status = {rule.name: rule.column for rule in check.rules}
    assert status == {
        _name(model, "p", "amplitude"): "used",
        _name(model, "p", "e_gap"): "unresolved",
    }
    assert format_stationarity(check)[-1] == "  derivative not resolved: p.e_gap (unresolved)"
    assert check.rules[1].model_dump(mode="json")["column"] == "unresolved"
    assert "column" not in check.rules[0].model_dump(mode="json")


def _narrow(width: float, *, lower: float | None = None) -> tuple[FitModel, FitData]:
    """Give a Gaussian at 7112 on a constant and an axis that resolves it as well as doubles can.

    Args:
        width (float): Its fixed width.
        lower (float | None): Lower bound of its centre.

    Returns:
        tuple[FitModel, FitData]: The model and data with a residual of size 1.
    """
    model = FitModel(
        components=(
            GaussianPeak(
                id="p",
                amplitude=ParameterSpec(value=100.0),
                center=ParameterSpec(value=7112.0, min=lower),
                sigma=_fixed(width),
            ),
            ConstantBackground(id="bg", c=ParameterSpec(value=20.0)),
        )
    )
    x = np.unique(7112.0 + np.linspace(-5.0 * width, 5.0 * width, 41))
    y = 20.0 + 100.0 * np.exp(-0.5 * ((x - 7112.0) / width) ** 2) + np.cos(np.arange(x.size))
    return model, _data(x, y)


ULP: Final = math.ulp(7112.0)


@pytest.mark.parametrize(
    ("width", "lower", "refused"),
    [
        (0.49 * ULP / H_CENTRAL, None, True),
        (0.51 * ULP / H_CENTRAL, None, False),
        (0.49 * ULP / H_ONE_SIDED, 7112.0, True),
        (0.51 * ULP / H_ONE_SIDED, 7112.0, False),
    ],
    ids=["central below", "central above", "one-sided below", "one-sided above"],
)
def test_a_shift_lost_to_rounding_is_refused(
    width: float, lower: float | None, *, refused: bool
) -> None:
    """A step under half an ulp does not move the position; its column is never used."""
    model, data = _narrow(width, lower=lower)
    engine, values = CoreEngine(), _values(model)
    lin = linearise(lambda v: engine.evaluate(model, data, v), model, data, values)
    assert lin.refused == ((_name(model, "p", "center"),) if refused else ())
    if not refused:
        return
    column = [name for name, _, _ in lin.plan].index(_name(model, "p", "center"))
    assert not lin.jacobian_array()[:, column].any()
    result = t0_uncertainty(lambda v: engine.evaluate(model, data, v), model, data, values)
    # the other columns say nothing about their correlation with the missing one: no sigma at all
    assert {p.sigma.kind for p in result.parameters} == {"no_sigma"}
    sigmas = {p.name: p.sigma for p in result.parameters if p.name != _name(model, "p", "sigma")}
    assert set(sigmas.values()) == {NoSigma(reason="rank_deficient")}
    assert {"derivative_unresolved", "stationarity_not_checked"} <= set(result.verdict.reasons)
    assert result.verdict.status == "not_defensible"
    check = check_stationarity(lambda v: engine.evaluate(model, data, v), model, data, values)
    (rule,) = [rule for rule in check.rules if rule.name == _name(model, "p", "center")]
    assert (rule.column, rule.step) == ("refused", 0.0)


def test_a_tied_position_lost_to_rounding_is_refused() -> None:
    """The source at 1 moves, the position tied to it at 7112 does not."""
    a = GaussianPeak(
        id="a", amplitude=_fixed(5.0), center=ParameterSpec(value=1.0), sigma=_fixed(5e-8)
    )
    b = GaussianPeak(id="b", amplitude=_fixed(5.0), center=_fixed(7112.0), sigma=_fixed(5e-8))
    tie = OffsetTie(target=b.ref.center, source=a.ref.center, delta=7111.0)
    model = FitModel(components=(a, b), ties=(tie,))
    x = np.array([1.0 - 5e-8, 1.0, 1.0 + 5e-8, 7112.0])
    assert _linearised(model, x, _values(model)).refused == (_name(model, "a", "center"),)


@pytest.mark.parametrize(
    ("height", "status"), [(0.0, "used"), (5.0, "refused")], ids=["silent", "visible"]
)
def test_only_a_target_that_moves_the_curve_can_refuse_a_column(height: float, status: str) -> None:
    """Heights 0 and 5 of the tied peak: a peak that is not there loses no shift."""
    a = GaussianPeak(
        id="a", amplitude=_fixed(5.0), center=ParameterSpec(value=1.0), sigma=_fixed(1e-8)
    )
    b = GaussianPeak(id="b", amplitude=_fixed(height), center=_fixed(7112.0), sigma=_fixed(1e-8))
    tie = OffsetTie(target=b.ref.center, source=a.ref.center, delta=7111.0)
    model = FitModel(components=(a, b), ties=(tie,))
    x = 1.0 + 1e-8 * np.linspace(-3.0, 3.0, 31)
    lin = _linearised(model, x, _values(model))
    assert (lin.refused == ()) is (status == "used")
    if status == "used":
        exact = _gaussian_columns(x, 5.0, 1.0, 1e-8)[:, [1]]
        assert _worst(lin.jacobian_array(), exact) < 1e-7


@pytest.mark.parametrize(("width", "resolved"), [(1e-6, False), (1e-4, False), (1e-2, True)])
def test_a_tied_shift_that_rounds_too_much_is_reported(width: float, *, resolved: bool) -> None:
    """At 7112 a tied centre moves in steps of 9e-13: against the width it moves by, or not."""
    a = GaussianPeak(
        id="a", amplitude=_fixed(5.0), center=ParameterSpec(value=1.03), sigma=_fixed(width)
    )
    b = GaussianPeak(id="b", amplitude=_fixed(100.0), center=_fixed(0.0), sigma=_fixed(width))
    tie = OffsetTie(target=b.ref.center, source=a.ref.center, delta=7111.01)
    model = FitModel(components=(a, b), ties=(tie,))
    x = 7112.04 + width * np.linspace(-3.0, 3.0, 31)
    lin = _linearised(model, x, _values(model))
    exact = _gaussian_columns(x, 100.0, 1.03 + 7111.01, width)[:, [1]]
    assert (lin.unresolved == ()) is resolved
    assert (_worst(lin.jacobian_array(), exact) < 1e-4) is resolved


def test_a_one_sided_tied_shift_is_judged_by_the_shift_it_makes() -> None:
    """From a bound of 0 the tied centre goes one ulp up for a step of 0.75 ulp, 33 % too far."""
    width = 0.75 * math.ulp(1.0) / H_ONE_SIDED
    a = GaussianPeak(
        id="a", amplitude=_fixed(5.0), center=ParameterSpec(value=0.0, min=0.0), sigma=_fixed(width)
    )
    b = GaussianPeak(id="b", amplitude=_fixed(5.0), center=_fixed(1.0), sigma=_fixed(width))
    tie = OffsetTie(target=b.ref.center, source=a.ref.center, delta=1.0)
    model = FitModel(components=(a, b), ties=(tie,))
    lin = _linearised(model, 1.0 + width * np.linspace(-3.0, 3.0, 31), _values(model))
    assert lin.plan[0][1] == "one_sided_lower"
    assert lin.unresolved == (_name(model, "a", "center"),)


def test_no_sigma_is_given_whatever_the_rank_without_a_refused_column() -> None:
    """The rule reads the refusal itself, not a rank that a held or dropped column can hide."""
    model, x = _tauc(2.003, 2.0), np.linspace(1.0, 4.0, 201)
    data = _data(x, 3.0 + np.cos(x))
    engine = CoreEngine()
    lin = linearise(lambda v: engine.evaluate(model, data, v), model, data, _values(model))
    assert any(isinstance(p.sigma, Sigma) for p in t0_from(lin).parameters)
    refused = t0_from(lin.model_copy(update={"refused": (_name(model, "p", "e_gap"),)}))
    assert {p.sigma.kind for p in refused.parameters} == {"no_sigma"}
    assert {"derivative_unresolved", "rank_deficient"} <= set(refused.verdict.reasons)


@pytest.mark.parametrize(("sigma", "reach"), [(1.0, 1e-10), (0.1, 50.0)])
def test_the_rate_of_a_long_decay_is_measured_by_what_is_seen(sigma: float, reach: float) -> None:
    """An axis far narrower than the peak: its width, not the axis, limits the step."""
    values = {"amplitude": 1.0, "center": 0.0, "sigma": sigma, "gamma": 1e-4}
    peak = _component("exp_gaussian", values, gamma=ParameterSpec(value=1e-4, min=0.0))
    model, x = FitModel(components=(peak,)), np.linspace(-reach, reach, 41)
    lin = _linearised(model, x, _values(model))
    assert _worst(lin.jacobian_array()[:, [3]], _exact("exp_gaussian", values, x)[:, [3]]) < 1e-6


def test_a_voigt_width_at_the_far_end_of_its_ratio_stays_positive() -> None:
    seen: list[float] = []
    peak = TrueVoigtPeak(
        id="p",
        amplitude=_fixed(5.0),
        center=_fixed(0.0),
        sigma=ParameterSpec(value=1e-9),
        gamma=_fixed(1.0),
    )
    model, x = FitModel(components=(peak,)), np.linspace(-5.0, 5.0, 21)

    def evaluate(values: Mapping[str, float]) -> Vector:
        seen.append(values[_name(model, "p", "sigma")])
        return np.zeros_like(x)

    linearise(evaluate, model, _data(x), _values(model))
    assert min(seen) > 0.0
    assert max(seen) > 1.05e-9


@settings(max_examples=60, deadline=None)
@given(shift=st.integers(-(2**20), 2**20), width=st.floats(0.05, 20.0))
def test_moving_the_axis_moves_no_column(shift: int, width: float) -> None:
    """The step of a position does not depend on where the peak lies, and nor does its column."""
    x = np.arange(-256, 257) / 16.0
    found = []
    for at in (0.0, float(shift)):
        peak = GaussianPeak(
            id="p",
            amplitude=ParameterSpec(value=7.0),
            center=ParameterSpec(value=at),
            sigma=ParameterSpec(value=width),
        )
        model = FitModel(components=(peak,))
        found.append(_linearised(model, x + at, _values(model)))
    assert found[0].plan == found[1].plan
    assert _worst(found[1].jacobian_array(), found[0].jacobian_array()) < 1e-8


def test_the_parabola_vertex_takes_the_distance_to_the_far_end() -> None:
    bowl = QuadraticBackground(
        id="p",
        amplitude=ParameterSpec(value=0.02),
        center=ParameterSpec(value=7100.0, min=7100.0),
        offset=ParameterSpec(value=3.0),
    )
    model, x = FitModel(components=(bowl,)), np.linspace(7100.0, 7200.0, 101)
    lin = _linearised(model, x, _values(model))
    steps = {name: (kind, step) for name, kind, step in lin.plan}
    assert steps[_name(model, "p", "center")] == ("one_sided_lower", H_ONE_SIDED * 100.0)
    assert (lin.unresolved, lin.refused) == ((), ())


def test_a_height_near_zero_on_a_large_background_has_its_exact_column() -> None:
    """The curve is linear in a height, so the step comes from the whole curve, not from 1e-9.

    A fit can end with such a height at its bound of 0; a step from the height itself changes a
    curve of 1e4 by less than its rounding.
    """
    peak = GaussianPeak(
        id="p",
        amplitude=ParameterSpec(value=1e-9, min=0.0),
        center=_fixed(5.0),
        sigma=_fixed(1.0),
    )
    floor = ConstantBackground(id="bg", c=ParameterSpec(value=1e4))
    model, x = FitModel(components=(peak, floor)), np.linspace(0.0, 10.0, 201)
    data, engine = _data(x, np.full(x.size, 1e4)), CoreEngine()
    lin = linearise(lambda v: engine.evaluate(model, data, v), model, data, _values(model), tau=0.0)
    name, kind, step = lin.plan[0]
    assert (name, kind) == (_name(model, "p", "amplitude"), "one_sided_lower")
    assert step == pytest.approx(H_ONE_SIDED * 1e4, rel=1e-9)
    exact = np.column_stack([np.exp(-0.5 * (x - 5.0) ** 2), np.ones_like(x)])
    assert _worst(lin.jacobian_array(), exact) < 1e-7


def test_a_decay_longer_than_the_axis_is_seen_on_a_background() -> None:
    """The rate 1e-9 of a modified Gaussian: its step comes from the axis, not from the rate."""
    values = {"amplitude": 1.0, "center": 7112.0, "sigma": 0.1, "gamma": 1e-9}
    peak = _component("exp_gaussian", values, gamma=ParameterSpec(value=1e-9, min=0.0))
    model = FitModel(components=(peak, ConstantBackground(id="bg", c=_fixed(1.0))))
    x = np.linspace(7111.0, 7122.0, 111)
    lin = _linearised(model, x, _values(model))
    assert _worst(lin.jacobian_array()[:, [3]], _exact("exp_gaussian", values, x)[:, [3]]) < 1e-6


def test_the_reach_of_an_axis() -> None:
    axis = Extent.of((-3.0, 2.0), (1.0, -4.0))
    assert (axis.span, axis.farthest, axis.inverse, axis.height) == (5.0, 3.0, 1.0 / 3.0, 4.0)
    point = Extent.of((0.0,))
    assert (point.span, point.farthest, point.inverse, point.height) == (0.0, 0.0, 0.0, 0.0)


def test_no_robust_error_stands_on_a_derivative_that_is_not_resolved() -> None:
    """The sandwich rests on every column, so one unresolved column withholds each robust error.

    A fit that ends away from a minimum shows no error at all, so it has no robust one to judge.
    """
    exact = _tauc(2.0, 0.5)
    x = np.linspace(1.0, 4.0, 121)
    clean = CoreEngine().evaluate(exact, _data(x, np.zeros(x.size)), _values(exact))
    seen = {True: 0, False: 0}
    for seed in range(38, 48):
        noisy = clean + np.random.default_rng(seed).normal(0.0, 0.03, x.size)
        fit = fit_spectrum(FitRequest(model=exact, data=_data(x, noisy), settings=TrfSettings()))
        shown = [entry.robust for entry in fit.sigmas.parameters if isinstance(entry.sigma, Sigma)]
        if not fit.outcome.success:
            assert not shown
            continue
        unresolved = "derivative_unresolved" in fit.uncertainty.verdict.reasons
        seen[unresolved] += 1
        assert shown
        assert all(r is not None and (r.value is None) is unresolved for r in shown)
    assert min(seen.values()) >= 1
