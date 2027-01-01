"""A quadratic background without a shown curvature warns ``vertex_undefined``.

`QuadraticBackground` is ``a (x - c)^2 + b``: its vertex ``(c, b)`` has no meaning where the
curvature ``a`` is consistent with zero. The T0 verdict gets the reason
``vertex_undefined`` for each quadratic background with ``|a| < q se(a)``, ``q`` the two-sided
99.9 % quantile: 3.2905 when sigma is given, Student t with the fit's dof when the noise is
estimated. A tied curvature is judged by the one it follows; a fixed or bound-held one, which
has no standard error, is not tested.

Two kinds of data. `_exact_bowl` is deterministic: its residual is orthogonal to the model, so
the fitted ``a`` is the one asked for and ``z = a / se(a)`` is set, not drawn. The gate cases D3
(true curvature 0) and Q1 (a real bowl) and the tilted line are seeded noise. ``se(a)`` comes from
numpy and an analytic Jacobian, never from the product. The N = 500 rates are in
`test_vertex_undefined_nightly.py`.
"""

import math
import re
import sys
from typing import Final, Literal

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from scipy import stats

from spectrafit.assess.covariance import t0_covariance
from spectrafit.fitting import FitData, FitRequest, FitResult, fit_spectrum, values_of
from spectrafit.fitting.vertex import undefined_vertices
from spectrafit.model.components import (
    AreaRatioTie,
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LinearBackground,
    OffsetTie,
    ParameterSpec,
    QuadraticBackground,
    RatioTie,
)
from spectrafit.project.uncertainty import Sigma, reason_message
from spectrafit.synthetic.gate import t0_current
from spectrafit.synthetic.gate_cases import (
    CASES,
    CaseName,
    Scaling,
    case_request,
    case_spec,
)
from spectrafit.synthetic.generate import generate
from spectrafit.synthetic.spec import SyntheticSpec

REASON: Final[str] = "vertex_undefined"
"""The verdict reason for an undefined vertex."""

Q_NORMAL: Final[float] = 3.2905
"""The two-sided 99.9 % normal quantile, to four decimals."""

SEEDS: Final[tuple[int, int]] = (20261107, 20271107)
"""The gate's base seed and a second seed."""

SCALINGS: Final[tuple[Scaling, Scaling]] = ("absolute", "scaled")
"""The two gate rows: sigma given, and noise estimated from the residuals."""

N_SAMPLE: Final[int] = 12
"""Replicates of a noisy case in the normal suite."""

CENTRE: Final[float] = 4.0
"""The vertex position of `_exact_bowl`."""

TILT: Final[float] = 0.02
"""Slope of the tilted line: 2 sigma over the axis of 0 to 100."""

_VERTEX_CLAUSE: Final = re.compile(
    r"component (?P<id>\w+).*?curvature (?P<a>[-+.\de]+) \+- (?P<se>[-+.\de]+)"
)
"""The clause of the sentence that names a component, its curvature and the standard error."""

type Matrix = NDArray[np.float64]
type Vector = np.ndarray[tuple[int], np.dtype[np.float64]]


def _polynomial(x: Vector) -> Matrix:
    """Return the columns ``x^2, x, 1``, the coefficient form of the parabola.

    The vertex form spans the same curves with the same leading coefficient, so ``se(a)`` is the
    same number, and no column vanishes when the curvature does.

    Args:
        x (Vector): The abscissa.

    Returns:
        Matrix: One row per point.
    """
    return np.column_stack((x * x, x, np.ones_like(x)))


def _leading_se(jacobian: Matrix) -> float:
    """Return the unit-noise standard error of the first coefficient of a linear model.

    Args:
        jacobian (Matrix): The analytic Jacobian.

    Returns:
        float: ``sqrt(inv(J^T J)[0, 0])`` through the pseudo-inverse's first row.
    """
    return float(np.linalg.norm(np.linalg.pinv(jacobian)[0]))


def _bowl(
    amplitude: ParameterSpec, *, centre: float = CENTRE, offset: float = 2.0, name: str = "bowl"
) -> QuadraticBackground:
    """Return a quadratic background with a free vertex.

    Args:
        amplitude (ParameterSpec): The curvature.
        centre (float): Start of the vertex position.
        offset (float): Start of the vertex value.
        name (str): The component id.

    Returns:
        QuadraticBackground: The component.
    """
    return QuadraticBackground(
        id=name,
        amplitude=amplitude,
        center=ParameterSpec(value=centre),
        offset=ParameterSpec(value=offset),
    )


def _data(x: Vector, y: Vector, *, weighted: bool) -> FitData:
    """Return dimensionless data, with sigma 1 or without sigma.

    Args:
        x (Vector): The abscissa.
        y (Vector): The values.
        weighted (bool): Whether sigma 1 is given.

    Returns:
        FitData: The data.
    """
    return FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=(1.0,) * x.size if weighted else None,
        axis_unit="1",
        value_unit="1",
    )


def _exact_bowl(z: float, *, weighted: bool, points: int = 8) -> FitRequest:
    """Return a parabola whose fitted curvature is exactly ``z`` standard errors.

    The residual is an alternating pattern with its part inside the model removed and its sum of
    squares set to ``dof = points - 3``. The least-squares optimum is therefore the truth, and
    the residual variance is 1, so ``se(a)`` is the same with and without sigma.

    Args:
        z (float): The curvature over its standard error.
        weighted (bool): Whether sigma 1 is given.
        points (int): Points on 0 to 10.

    Returns:
        FitRequest: The fit, started at the truth.
    """
    x = np.linspace(0.0, 10.0, points)
    design = _polynomial(x)
    a = z * _leading_se(design)
    pattern = np.where(np.arange(points) % 2 == 0, 1.0, -1.0)
    residual = pattern - design @ np.linalg.lstsq(design, pattern, rcond=None)[0]
    residual *= math.sqrt(points - 3) / float(np.linalg.norm(residual))
    y = a * (x - CENTRE) ** 2 + 2.0 + residual
    model = FitModel(components=(_bowl(ParameterSpec(value=a)),))
    return FitRequest(model=model, data=_data(x, y, weighted=weighted))


def _warns(result: FitResult) -> bool:
    """Tell whether the fit's T0 verdict carries `REASON`.

    Args:
        result (FitResult): The fit.

    Returns:
        bool: True if it does.
    """
    return REASON in result.uncertainty.verdict.reasons


def _message(result: FitResult) -> str:
    """Return the shown sentence of `REASON`.

    Args:
        result (FitResult): The fit.

    Returns:
        str: The message; empty when the warning is not shown.
    """
    return "".join(w.message for w in result.shown_warnings if w.kind == REASON)


def _sigma_of(result: FitResult, name: str) -> float:
    """Return the T0 sigma of one parameter.

    Args:
        result (FitResult): The fit.
        name (str): The qualified parameter name.

    Returns:
        float: The sigma.
    """
    sigma = next(p.sigma for p in result.uncertainty.parameters if p.name == name)
    assert isinstance(sigma, Sigma)
    return sigma.value


def _case_fit(case: CaseName, replicate: int, scaling: Scaling, seed: int) -> FitResult:
    """Fit one replicate of a gate case.

    Args:
        case (CaseName): The case.
        replicate (int): The replicate.
        scaling (Scaling): The gate row.
        seed (int): The base seed.

    Returns:
        FitResult: The fit.
    """
    return fit_spectrum(case_request(case, replicate, scaling, base_seed=seed))


def _tilted_fit(replicate: int, scaling: Scaling, seed: int) -> FitResult:
    """Fit D3's quadratic model to a straight line of slope `TILT` with D3's peak.

    Args:
        replicate (int): The replicate.
        scaling (Scaling): Whether the fit gets the true sigma.
        seed (int): The base seed.

    Returns:
        FitResult: The fit.
    """
    spec = case_spec("D3", replicate, base_seed=seed)
    line = LinearBackground(
        id="bowl", slope=ParameterSpec(value=TILT), intercept=ParameterSpec(value=10.0)
    )
    truth = FitModel(components=(line, *spec.model.components[1:]))
    signal = generate(
        SyntheticSpec(
            axis=spec.axis, model=truth, noise=spec.noise, seed=spec.seed, value_unit="a.u."
        )
    )
    request = case_request("D3", replicate, scaling, base_seed=seed)
    data = request.data.model_copy(update={"y": tuple(signal.values)})
    return fit_spectrum(FitRequest(model=request.model, data=data, settings=request.settings))


def _d3_fit(replicate: int, scaling: Scaling, seed: int) -> FitResult:
    """Fit one replicate of D3.

    Args:
        replicate (int): The replicate.
        scaling (Scaling): The gate row.
        seed (int): The base seed.

    Returns:
        FitResult: The fit.
    """
    return _case_fit("D3", replicate, scaling, seed)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("scaling", SCALINGS)
def test_a_flat_bowl_warns_that_its_vertex_is_undefined(scaling: Scaling, seed: int) -> None:
    """D3: the true curvature is 0, so the first replicates all warn, and the gate counts it."""
    for replicate in range(N_SAMPLE):
        result = _d3_fit(replicate, scaling, seed)
        assert _warns(result), replicate
        assert result.uncertainty.verdict.status in {"warning", "not_defensible"}
        assert REASON in t0_current(result).signals


@pytest.mark.parametrize("scaling", SCALINGS)
def test_a_tilted_line_fitted_with_a_quadratic_background_warns(scaling: Scaling) -> None:
    """A straight line has no curvature either; a tilt does not make the vertex defined."""
    assert all(_warns(_tilted_fit(r, scaling, SEEDS[0])) for r in range(N_SAMPLE))


@pytest.mark.parametrize("scaling", SCALINGS)
def test_a_real_bowl_stays_silent(scaling: Scaling) -> None:
    """Q1: a curvature of more than 100 standard errors."""
    assert not any(_warns(_case_fit("Q1", r, scaling, SEEDS[0])) for r in range(N_SAMPLE))


@pytest.mark.parametrize("case", [case.name for case in CASES if case.regime == "bands"])
def test_no_healthy_gate_case_gains_the_reason(case: CaseName) -> None:
    result = _case_fit(case, 0, "absolute", SEEDS[0])
    assert not _warns(result)
    assert not _message(result)


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize(
    ("z", "warns"),
    [
        (0.5, True),
        (2.5, True),
        pytest.param(Q_NORMAL * (1.0 - 1e-4), True, id="just-below"),
        pytest.param(Q_NORMAL * (1.0 + 1e-4), False, id="just-above"),
        (5.0, False),
        (8.0, False),
    ],
)
def test_with_sigma_the_limit_is_the_normal_quantile(
    z: float,
    sign: float,
    *,
    warns: bool,
) -> None:
    """Either side of 3.2905, for a bowl and a dome; 2.5 is silent at a limit of 2."""
    result = fit_spectrum(_exact_bowl(sign * z, weighted=True))
    assert _warns(result) is warns
    assert bool(_message(result)) is warns


@pytest.mark.parametrize("points", [4, 8, 30])
def test_without_sigma_the_limit_is_the_student_t_quantile_of_the_dof(points: int) -> None:
    """At 1, 5 and 27 dof: 636.6, 6.87 and 3.69, each judged just below and just above."""
    q = float(stats.t.ppf(0.9995, points - 3))
    below = fit_spectrum(_exact_bowl(q * (1.0 - 1e-4), weighted=False, points=points))
    above = fit_spectrum(_exact_bowl(q * (1.0 + 1e-4), weighted=False, points=points))
    assert (_warns(below), _warns(above)) == (True, False)


def test_an_explicit_scaling_is_judged_on_its_own_quantile() -> None:
    """One endpoint at ``z = 5``, 5 dof: silent against 3.2905, a warning against t's 6.87."""
    result = fit_spectrum(_exact_bowl(5.0, weighted=True))
    assert not _warns(result)
    assert REASON in t0_covariance(result, scaling="scaled").verdict.reasons
    assert REASON not in t0_covariance(result, scaling="absolute").verdict.reasons


@pytest.mark.parametrize("scaling", SCALINGS)
def test_the_sentence_states_the_component_the_curvature_and_the_next_step(
    scaling: Scaling,
) -> None:
    """The numbers of D3 replicate 0 against an analytic Jacobian at the endpoint.

    The columns are those of the coefficient form plus the Gaussian's three derivatives; without
    sigma ``se`` carries ``sqrt(RSS / dof)``. The stated ``se`` is the one the parameter shows.
    """
    result = _d3_fit(0, scaling, SEEDS[0])
    bowl, peak = result.request.model.components
    assert isinstance(bowl, QuadraticBackground)
    assert isinstance(peak, GaussianPeak)
    curve, shape = values_of(result, bowl), values_of(result, peak)
    curvature = curve.amplitude.value
    x, y = np.asarray(result.request.data.x), np.asarray(result.request.data.y)
    u = (x - shape.center.value) / shape.sigma.value
    g = np.exp(-0.5 * u * u)
    se = _leading_se(np.column_stack((_polynomial(x), g, u * g, u * u * g)))
    if scaling == "scaled":
        parabola = curvature * (x - curve.center.value) ** 2 + curve.offset.value
        rss = float(np.sum((y - parabola - shape.amplitude.value * g) ** 2))
        se *= math.sqrt(rss / (x.size - 6))
    assert _sigma_of(result, curve.amplitude.name) == pytest.approx(se, rel=1e-5)

    message = _message(result)
    stated = _VERTEX_CLAUSE.search(message)
    assert stated is not None, message
    assert stated["id"] == "bowl"
    assert float(stated["a"]) == pytest.approx(curvature, rel=5e-3)
    assert float(stated["se"]) == pytest.approx(se, rel=5e-3)
    shown = next(s.shown for s in result.sigmas.parameters if s.name == curve.amplitude.name)
    assert float(stated["se"]) == pytest.approx(shown, rel=5e-3)
    for words in ("vertex", "position", "99.9 %", "consider a linear background"):
        assert words in message


def test_a_fixed_curvature_is_not_tested() -> None:
    request = _exact_bowl(0.5, weighted=True)
    fixed = ParameterSpec(value=1e-4, vary=False)
    model = FitModel(components=(_bowl(fixed),))
    assert not _warns(fit_spectrum(FitRequest(model=model, data=request.data)))


@pytest.mark.parametrize("follows", [False, True])
def test_a_curvature_held_at_its_bound_is_not_tested(*, follows: bool) -> None:
    """The curvature is held on its lower bound, its centre is free.

    The best curvature is one standard error below zero and the bound half of one above it, so
    the fit ends on the bound, within 3.29 standard errors of zero: only the missing error of a
    held parameter keeps the reason away. Without the bound the same fit warns. ``follows`` ties
    the curvature to a held one instead.
    """
    request = _exact_bowl(-1.0, weighted=True)
    unit = _leading_se(_polynomial(np.asarray(request.data.x)))
    bound = 0.5 * unit

    def fit(minimum: float | None) -> FitResult:
        curvature = ParameterSpec(value=2.0 * bound, min=minimum)
        bowl = _bowl(curvature)
        if not follows:
            return fit_spectrum(FitRequest(model=FitModel(components=(bowl,)), data=request.data))
        held = _bowl(curvature, name="held").model_copy(
            update={
                "center": ParameterSpec(value=CENTRE, vary=False),
                "offset": ParameterSpec(value=0.0, vary=False),
            }
        )
        bowl = _bowl(ParameterSpec(value=bound, vary=False))
        tie = RatioTie(target=bowl.ref.amplitude, source=held.ref.amplitude, factor=1.0)
        model = FitModel(components=(held, bowl), ties=(tie,))
        return fit_spectrum(FitRequest(model=model, data=request.data))

    result = fit(bound)
    bowl = result.request.model.components[-1]
    assert isinstance(bowl, QuadraticBackground)
    assert bowl.center.vary
    assert values_of(result, bowl).amplitude.value == pytest.approx(bound, rel=1e-6)
    assert "parameter_at_bound" in result.uncertainty.verdict.reasons
    assert not _warns(result)
    assert _warns(fit(None))


def _flat_with_centre(centre: ParameterSpec) -> FitResult:
    """Fit a curvature half a sigma from zero with a given vertex position.

    Args:
        centre (ParameterSpec): The vertex position.

    Returns:
        FitResult: The fit.
    """
    bowl = QuadraticBackground(
        id="bowl",
        amplitude=ParameterSpec(value=1e-3),
        center=centre,
        offset=ParameterSpec(value=2.0),
    )
    data = _exact_bowl(0.5, weighted=True).data
    return fit_spectrum(FitRequest(model=FitModel(components=(bowl,)), data=data))


def test_a_centre_the_user_fixed_gets_no_warning() -> None:
    """The position is the user's choice and the offset is determined there."""
    fixed = _flat_with_centre(ParameterSpec(value=CENTRE, vary=False))
    curvature = values_of(fixed, _bowl(ParameterSpec(value=1e-3))).amplitude
    assert abs(curvature.value) < 3.0 * _sigma_of(fixed, curvature.name)
    assert not _warns(fixed)
    assert _warns(_flat_with_centre(ParameterSpec(value=CENTRE)))


def test_a_tied_centre_gets_no_warning() -> None:
    """The position comes from another parameter, here one bounded to [1.9, 2.1]."""
    level = QuadraticBackground(
        id="level",
        amplitude=ParameterSpec(value=0.0, vary=False),
        center=ParameterSpec(value=0.0, vary=False),
        offset=ParameterSpec(value=2.0, min=1.9, max=2.1),
    )
    bowl = QuadraticBackground(
        id="bowl",
        amplitude=ParameterSpec(value=0.02),
        center=ParameterSpec(value=2.0, vary=False),
        offset=ParameterSpec(value=10.0, vary=False),
    )
    tie = RatioTie(target=bowl.ref.center, source=level.ref.offset, factor=1.0)
    x = np.linspace(-2.0, 6.0, 5)
    data = _data(x, 12.0 + 0.01 * (x - 2.0) ** 2, weighted=True)
    result = fit_spectrum(
        FitRequest(model=FitModel(components=(level, bowl), ties=(tie,)), data=data)
    )
    curvature = values_of(result, bowl).amplitude
    assert abs(curvature.value) < 3.0 * _sigma_of(result, curvature.name)
    assert not _warns(result)


def test_a_free_centre_held_at_its_bound_is_tested() -> None:
    """Flat data push a bounded centre to its bound; both reasons speak."""
    x = np.linspace(0.0, 10.0, 41)
    centre = ParameterSpec(value=9.0, min=0.0, max=10.0)
    for seed in range(60):
        y = 2.0 + np.random.default_rng(seed).normal(0.0, 1.0, x.size)
        bowl = QuadraticBackground(
            id="bowl",
            amplitude=ParameterSpec(value=1e-3),
            center=centre,
            offset=ParameterSpec(value=2.0),
        )
        model = FitModel(components=(bowl,))
        result = fit_spectrum(FitRequest(model=model, data=_data(x, y, weighted=True)))
        if "parameter_at_bound" in result.uncertainty.verdict.reasons:
            assert _warns(result)
            return
    pytest.fail("no replicate held the centre at its bound")


@pytest.mark.parametrize("kind", ["ratio", "offset"])
def test_a_tied_curvature_is_judged_by_the_one_it_follows(kind: str) -> None:
    """The target's centre is free, its curvature follows a poorly determined one.

    The sum is ``A x^2 + B x + C``, so ``c = -B / (2 A_target)`` runs away as the curvature goes
    to zero: a fit that shows ``c = -7.5 +- 10.3`` has to say so.
    """
    source = QuadraticBackground(
        id="source",
        amplitude=ParameterSpec(value=0.1),
        center=ParameterSpec(value=0.0, vary=False),
        offset=ParameterSpec(value=0.5),
    )
    target = QuadraticBackground(
        id="target",
        amplitude=ParameterSpec(value=0.05, vary=False),
        center=ParameterSpec(value=-5.0),
        offset=ParameterSpec(value=0.0, vary=False),
    )
    ends = (target.ref.amplitude, source.ref.amplitude)
    tie = (
        RatioTie(target=ends[0], source=ends[1], factor=0.5)
        if kind == "ratio"
        else OffsetTie(target=ends[0], source=ends[1], delta=0.02)
    )
    x = np.linspace(-2.0, 2.0, 5)
    data = _data(x, 0.2 * x**2 + x + 2.0, weighted=True)
    model = FitModel(components=(source, target), ties=(tie,))
    result = fit_spectrum(FitRequest(model=model, data=data))
    (stated,) = _VERTEX_CLAUSE.finditer(_message(result))
    follows = values_of(result, source).amplitude
    factor, delta = (0.5, 0.0) if kind == "ratio" else (1.0, 0.02)
    assert stated["id"] == "target"
    assert float(stated["a"]) == pytest.approx(factor * follows.value + delta, rel=5e-3)
    assert float(stated["se"]) == pytest.approx(factor * _sigma_of(result, follows.name), rel=5e-3)
    precise = _data(
        np.linspace(-20.0, 20.0, 41), 0.2 * np.linspace(-20.0, 20.0, 41) ** 2, weighted=True
    )
    assert not _warns(fit_spectrum(FitRequest(model=model, data=precise)))


def test_a_tied_curvature_with_a_fixed_centre_is_not_named() -> None:
    """Two bowls, the second tied to the first with its own fixed centre: one is named."""
    request = _exact_bowl(1.0, weighted=True)
    free = _bowl(ParameterSpec(value=0.01), name="free")
    tied = QuadraticBackground(
        id="tied",
        amplitude=ParameterSpec(value=0.005, vary=False),
        center=ParameterSpec(value=6.0, vary=False),
        offset=ParameterSpec(value=0.0, vary=False),
    )
    tie = RatioTie(target=tied.ref.amplitude, source=free.ref.amplitude, factor=0.5)
    model = FitModel(components=(free, tied), ties=(tie,))
    result = fit_spectrum(FitRequest(model=model, data=request.data))
    assert _warns(result)
    assert [m["id"] for m in _VERTEX_CLAUSE.finditer(_message(result))] == ["free"]


def _chained_fit(
    factors: tuple[float, ...], x: Vector, y: Vector, centre: float, *, delta: float | None = None
) -> FitResult:
    """Fit a bowl whose curvature follows a free constant through a chain of ratio ties.

    The links between are the centres of bowls without curvature or offset, which add nothing.

    Args:
        factors (tuple[float, ...]): The factors from the constant to the curvature.
        x (Vector): The abscissa.
        y (Vector): The values; sigma is 1.
        centre (float): Start of the free vertex position; the offset is fixed at 0.
        delta (float | None): A constant added by one more tie at the end; None for no such tie.

    Returns:
        FitResult: The fit.
    """
    zero = ParameterSpec(value=0.0, vary=False)
    source = ConstantBackground(id="p", c=ParameterSpec(value=0.1))
    links = tuple(
        QuadraticBackground(id=f"link{i}", amplitude=zero, center=zero, offset=zero)
        for i in range(len(factors) - (delta is None))
    )
    target = QuadraticBackground(
        id="target", amplitude=zero, center=ParameterSpec(value=centre), offset=zero
    )
    chain = (source.ref.c, *(link.ref.center for link in links), target.ref.amplitude)
    ties: tuple[RatioTie | OffsetTie, ...] = tuple(
        RatioTie(target=to, source=start, factor=factor)
        for start, to, factor in zip(chain, chain[1:], factors, strict=False)
    )
    if delta is not None:
        ties = (*ties, OffsetTie(target=chain[-1], source=chain[-2], delta=delta))
    model = FitModel(components=(source, *links, target), ties=ties)
    return fit_spectrum(FitRequest(model=model, data=_data(x, y, weighted=True)))


def _source_sigma(result: FitResult) -> float:
    """Return the T0 sigma of the free constant of `_chained_fit`.

    Args:
        result (FitResult): The fit.

    Returns:
        float: The sigma.
    """
    source = result.request.model.components[0]
    assert isinstance(source, ConstantBackground)
    return _sigma_of(result, values_of(result, source).c.name)


def _log_carried(factors: tuple[float, ...], sigma: float) -> float:
    """Return the decimal logarithm of a standard error carried over ratio ties.

    Args:
        factors (tuple[float, ...]): The factors; none is zero.
        sigma (float): The standard error of the source.

    Returns:
        float: ``log10(sigma) + sum(log10(|factor|))``, which no order of factors can overflow.
    """
    return math.fsum(math.log10(abs(value)) for value in (sigma, *factors))


BOWL_X: Final[Vector] = np.linspace(-2.0, 2.0, 5)
"""The five points of the tie-chain fits."""

FLAT_Y: Final = 0.6 - 0.25 * BOWL_X**2
"""A dome of mean 0.1; the mean has the standard error ``1 / sqrt(5)``."""


@pytest.mark.parametrize(
    "factors",
    [
        (1e-155, 1e-155, 1e155, 1e155),
        (1e-155, 1e155, 1e-155, 1e155),
        (-1e-155, 1e-155, 1e155, 1e155),
    ],
)
def test_a_chain_of_ties_carries_the_net_slope_without_overflow(factors: tuple[float, ...]) -> None:
    """The net slope is 1 in every order, though the last two factors multiply to infinity."""
    sign = math.copysign(1.0, math.prod(math.copysign(1.0, f) for f in factors))
    y = 0.1 + sign * 0.1 * (BOWL_X - 1.0) ** 2
    result = _chained_fit(factors, BOWL_X, y, centre=1.0)
    (vertex,) = undefined_vertices(result.uncertainty, result.request.model)
    expected = _log_carried(factors, _source_sigma(result))
    assert math.log10(vertex.sigma) == pytest.approx(expected, abs=1e-9)
    assert _warns(result)


def test_a_chain_of_ties_keeps_a_subnormal_error() -> None:
    """Net slope 1e-310: the last two factors alone round to zero, the carried error does not."""
    factors = (1e20, 1e-170, 1e-160)
    result = _chained_fit(factors, BOWL_X, FLAT_Y, centre=1.0)
    (vertex,) = undefined_vertices(result.uncertainty, result.request.model)
    assert math.log10(vertex.sigma) == pytest.approx(
        _log_carried(factors, 1.0 / math.sqrt(5.0)), abs=1e-9
    )
    assert _warns(result)


@pytest.mark.parametrize(
    ("factors", "warns"),
    [((1e-200, 1e-200), True), ((1e-200, 0.0), False), ((0.0, 1e200), False)],
)
def test_a_carried_error_below_the_float_range_still_warns(
    factors: tuple[float, ...], *, warns: bool
) -> None:
    """A net slope of 1e-400 leaves a curvature of 0 and an error that is small, not zero.

    A factor of exactly 0 makes the curvature a constant 0 without an error: the rule is strict,
    so ``0 < 0`` does not warn there, and ``rank_deficient`` speaks.
    """
    result = _chained_fit(factors, BOWL_X, FLAT_Y, centre=1.0)
    target = result.request.model.components[-1]
    assert isinstance(target, QuadraticBackground)
    assert values_of(result, target).amplitude.value == 0.0
    assert _warns(result) is warns
    assert bool(_message(result)) is warns
    assert "rank_deficient" in result.uncertainty.verdict.reasons


@pytest.mark.parametrize(
    ("factors", "outside"),
    [
        ((1e200, 1e200), True),
        ((1e-200, 1e200, 1e308, 1e10), True),
        ((1e308, 100.0), True),
        ((1e308, 10.0), False),
    ],
)
def test_a_carried_error_above_the_float_range_still_warns(
    factors: tuple[float, ...], *, outside: bool
) -> None:
    """The check names the bowl, with the largest float as the stated error; the last is inside.

    A fit cannot end there, its curvature would be infinite, so the ties are put into the model
    of a finished fit whose net slope is 1.
    """
    result = _chained_fit((1.0,) * len(factors), BOWL_X, FLAT_Y, centre=1.0)
    model = result.request.model
    ties = tuple(
        RatioTie(target=tie.target, source=tie.source, factor=factor)
        for tie, factor in zip(model.ties, factors, strict=True)
        if isinstance(tie, RatioTie)
    )
    (vertex,) = undefined_vertices(
        result.uncertainty, FitModel(components=model.components, ties=ties)
    )
    expected, largest = _log_carried(factors, _source_sigma(result)), sys.float_info.max
    assert (expected > math.log10(largest)) is outside
    assert (vertex.sigma == largest) is outside
    assert math.log10(vertex.sigma) == pytest.approx(min(expected, math.log10(largest)), abs=1e-9)


def test_an_error_below_the_float_range_is_compared_before_it_is_stated() -> None:
    """The smallest positive curvature is many times its error of about 4.5e-401: no warning.

    Stated as the nearest positive float the error would equal the curvature and warn, so the
    test fails when the error is brought into the float range before the comparison.
    """
    factors, smallest = (1e-200, 1e-200), math.ulp(0.0)
    result = _chained_fit(factors, BOWL_X, FLAT_Y, centre=1.0, delta=smallest)
    target = result.request.model.components[-1]
    assert isinstance(target, QuadraticBackground)
    assert values_of(result, target).amplitude.value == smallest
    assert _log_carried(factors, _source_sigma(result)) < math.log10(smallest) - 70.0
    assert not _warns(result)


def _assert_claims_the_interval_only(sentence: str) -> None:
    """Check that a sentence of `REASON` says what the curvature test shows and no more.

    Args:
        sentence (str): The specific or the generic sentence.
    """
    for words in (
        "the 99.9 % interval of the curvature, from its standard error, includes zero",
        "position and value of its vertex may be poorly determined or undefined",
        "standard errors shown for them should not be relied on",
        "consider a linear background",
    ):
        assert words in sentence
    for words in ("sign", "less than", "do not fix", "is not determined", "3.29", "6.87"):
        assert words not in sentence


def test_the_generic_sentence_claims_the_interval_only() -> None:
    _assert_claims_the_interval_only(reason_message("vertex_undefined"))


@pytest.mark.parametrize(("z", "weighted"), [(3.29051, True), (6.86881, False)])
def test_the_sentence_holds_just_inside_the_limit(z: float, *, weighted: bool) -> None:
    """Within 2e-5 standard errors of the limit, normal and at 5 dof, the interval holds zero."""
    result = fit_spectrum(_exact_bowl(z, weighted=weighted))
    (vertex,) = undefined_vertices(result.uncertainty, result.request.model)
    q = float(stats.norm.ppf(0.9995) if weighted else stats.t.ppf(0.9995, 5))
    assert vertex.limit == pytest.approx(q, rel=1e-9)
    assert vertex.curvature / vertex.sigma == pytest.approx(z, abs=1e-6)
    assert vertex.curvature - q * vertex.sigma < 0.0 < vertex.curvature
    _assert_claims_the_interval_only(_message(result))


def test_the_sentence_holds_where_the_model_fixes_the_sign() -> None:
    """A curvature of half a level bounded to 0.1 and above is positive, yet its interval is not."""
    level = ConstantBackground(id="level", c=ParameterSpec(value=0.3, min=0.1))
    bowl = QuadraticBackground(
        id="bowl",
        amplitude=ParameterSpec(value=0.15, vary=False),
        center=ParameterSpec(value=1.0),
        offset=ParameterSpec(value=0.0, vary=False),
    )
    tie = RatioTie(target=bowl.ref.amplitude, source=level.ref.c, factor=0.5)
    data = _data(BOWL_X, 0.3 + 0.15 * (BOWL_X - 1.0) ** 2, weighted=True)
    model = FitModel(components=(level, bowl), ties=(tie,))
    result = fit_spectrum(FitRequest(model=model, data=data))
    assert "parameter_at_bound" not in result.uncertainty.verdict.reasons
    _assert_claims_the_interval_only(_message(result))


def test_the_sentence_holds_where_the_centre_is_bounded() -> None:
    """``0.01 (x + 100)^2`` with a fixed offset: the reason fires, yet the centre is bounded.

    As ``|c|`` grows the best curve at that centre tends to a constant, whose chi2 is finite and
    above the cut of the 99.9 % profile: the data do limit the position.
    """
    y = 0.01 * (BOWL_X + 100.0) ** 2
    far_centre_rise = float(np.sum((y - y.mean()) ** 2))
    assert far_centre_rise > float(stats.chi2.ppf(0.999, 1))
    bowl = QuadraticBackground(
        id="bowl",
        amplitude=ParameterSpec(value=0.01),
        center=ParameterSpec(value=-100.0),
        offset=ParameterSpec(value=0.0, vary=False),
    )
    model = FitModel(components=(bowl,))
    result = fit_spectrum(FitRequest(model=model, data=_data(BOWL_X, y, weighted=True)))
    _assert_claims_the_interval_only(_message(result))


type AreaWidths = Literal[
    "fixed", "tied to fixed", "free source", "tied to free source", "both tied to a free third"
]
"""How the two widths of `_area_tied_fit` are set."""


def _area_tied_fit(height: float, factor: float, widths: AreaWidths) -> FitResult:
    """Fit a bowl whose curvature is 0.1 of a peak height that an area tie sets.

    Args:
        height (float): The height of the free peak ``p1`` in the noiseless data.
        factor (float): The area of ``p2`` over that of ``p1``.
        widths (AreaWidths): The widths, 0.4 for ``p1`` and 0.8 for ``p2``.

    Returns:
        FitResult: The fit; the bowl's offset is fixed, its centre free.
    """
    x = np.linspace(0.0, 10.0, 61)
    second = factor * height * 0.4 / 0.8
    p1, p2 = (
        GaussianPeak(
            id=name,
            amplitude=ParameterSpec(value=value, vary=name == "p1"),
            center=ParameterSpec(value=centre, vary=False),
            sigma=ParameterSpec(
                value=width, min=0.05, vary=name == "p1" and widths.endswith("free source")
            ),
        )
        for name, value, centre, width in (("p1", height, 3.0, 0.4), ("p2", second, 7.0, 0.8))
    )
    bowl = QuadraticBackground(
        id="bowl",
        amplitude=ParameterSpec(value=0.1 * second, vary=False),
        center=ParameterSpec(value=CENTRE),
        offset=ParameterSpec(value=2.0, vary=False),
    )
    ties: tuple[RatioTie | AreaRatioTie, ...] = (
        AreaRatioTie(target_component="p2", source_component="p1", factor=factor),
        RatioTie(target=bowl.ref.amplitude, source=p2.ref.amplitude, factor=0.1),
    )
    if widths in {"tied to fixed", "tied to free source"}:
        ties = (*ties, RatioTie(target=p2.ref.sigma, source=p1.ref.sigma, factor=2.0))
    peaks = (p1, p2)
    if widths == "both tied to a free third":
        third = GaussianPeak(
            id="p3",
            amplitude=ParameterSpec(value=0.0, vary=False),
            center=ParameterSpec(value=5.0, vary=False),
            sigma=ParameterSpec(value=0.4),
        )
        peaks = (p1, p2, third)
        ties = (
            *ties,
            RatioTie(target=p1.ref.sigma, source=third.ref.sigma, factor=1.0),
            RatioTie(target=p2.ref.sigma, source=third.ref.sigma, factor=2.0),
        )
    y = 2.0 + 0.1 * second * (x - CENTRE) ** 2
    y += height * np.exp(-0.5 * ((x - 3.0) / 0.4) ** 2)
    y += second * np.exp(-0.5 * ((x - 7.0) / 0.8) ** 2)
    model = FitModel(components=(*peaks, bowl), ties=ties)
    return fit_spectrum(FitRequest(model=model, data=_data(x, y, weighted=True)))


@pytest.mark.parametrize("factor", [0.5, 3.0])
@pytest.mark.parametrize("widths", ["fixed", "tied to fixed"])
def test_an_area_tie_with_fixed_widths_carries_the_error(factor: float, widths: AreaWidths) -> None:
    """``a = 0.1 f (s1 / s2) h1``, one more factor of the chain with ``s1 / s2 = 1/2``.

    A height far above its error gives a curvature far above its own: no warning.
    """
    result = _area_tied_fit(0.1, factor, widths)
    p1 = result.request.model.components[0]
    assert isinstance(p1, GaussianPeak)
    (vertex,) = undefined_vertices(result.uncertainty, result.request.model)
    expected = 0.1 * factor * 0.5 * _sigma_of(result, values_of(result, p1).amplitude.name)
    assert vertex.sigma == pytest.approx(expected, rel=1e-12)
    assert _warns(result)
    assert not _warns(_area_tied_fit(100.0, factor, widths))


@pytest.mark.parametrize("factor", [math.ulp(0.0), 1e-300, 1e300])
def test_an_area_tie_with_an_extreme_factor_still_warns(factor: float) -> None:
    """The next tie undoes the factor as far as a float can; the peak has practically no height.

    The factor times a width of 0.4 is not a float for the smallest factor, the slope is.
    """
    plain = _area_tied_fit(1e-20, 0.5, "fixed")
    model = plain.request.model
    area, ratio = model.ties
    assert isinstance(ratio, RatioTie)
    ties = (
        area.model_copy(update={"factor": factor}),
        ratio.model_copy(update={"factor": min(0.05 / factor, sys.float_info.max)}),
    )
    (vertex,) = undefined_vertices(
        plain.uncertainty, FitModel(components=model.components, ties=ties)
    )
    p1 = model.components[0]
    assert isinstance(p1, GaussianPeak)
    sigma = _sigma_of(plain, values_of(plain, p1).amplitude.name)
    expected = _log_carried((factor, 0.5, min(0.05 / factor, sys.float_info.max)), sigma)
    assert math.log10(vertex.sigma) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize(
    "widths", ["free source", "tied to free source", "both tied to a free third"]
)
def test_an_area_tie_with_a_free_source_width_stays_silent(widths: AreaWidths) -> None:
    """The error then needs the covariance of height and width, which it does not use: silent."""
    result = _area_tied_fit(0.5, 0.5, widths)
    assert undefined_vertices(result.uncertainty, result.request.model) == ()
    assert not _warns(result)


def test_an_area_tie_in_the_model_does_not_disturb_the_check() -> None:
    """An area tie names components, not a parameter; the flat bowl beside it still warns."""
    x = np.linspace(0.0, 10.0, 61)
    peaks = tuple(
        GaussianPeak(
            id=name,
            amplitude=ParameterSpec(value=height, vary=name == "p1"),
            center=ParameterSpec(value=centre),
            sigma=ParameterSpec(value=0.4, min=0.05, vary=name == "p1"),
        )
        for name, height, centre in (("p1", 400.0, 3.0), ("p2", 200.0, 7.0))
    )
    y = 2.0 + sum(h * np.exp(-0.5 * ((x - c) / 0.4) ** 2) for h, c in ((400.0, 3.0), (200.0, 7.0)))
    tie = AreaRatioTie(target_component="p2", source_component="p1", factor=0.5)
    model = FitModel(components=(*peaks, _bowl(ParameterSpec(value=1e-3))), ties=(tie,))
    noisy = y + np.random.default_rng(11).normal(0.0, 1.0, x.size)
    assert _warns(fit_spectrum(FitRequest(model=model, data=_data(x, noisy, weighted=True))))


@settings(max_examples=40, deadline=None)
@given(
    seed=st.integers(0, 2**31 - 1),
    z=st.floats(0.0, 12.0),
    points=st.integers(6, 40),
    weighted=st.booleans(),
)
def test_the_reason_follows_the_numpy_rule_on_noisy_bowls(
    seed: int, z: float, points: int, *, weighted: bool
) -> None:
    """Over noise, curvature, size and weighting the reason is exactly ``|a| < q se(a)``.

    ``a`` and ``se(a)`` come from numpy's linear least squares in the coefficient form, ``q`` from
    scipy; draws within 0.1 % of the limit are left out.
    """
    x = np.linspace(0.0, 10.0, points)
    design = _polynomial(x)
    unit = _leading_se(design)
    noise = np.random.default_rng(seed).normal(0.0, 1.0, points)
    y = z * unit * (x - CENTRE) ** 2 + 2.0 + noise
    a, b, c = np.linalg.lstsq(design, y, rcond=None)[0].tolist()
    dof = points - 3
    s2 = float(np.sum((y - design @ np.array([a, b, c])) ** 2)) / dof
    se = unit if weighted else unit * math.sqrt(s2)
    q = float(stats.norm.ppf(0.9995) if weighted else stats.t.ppf(0.9995, dof))
    ratio = abs(a) / (q * se)
    assume(abs(ratio - 1.0) > 1e-3 and abs(a) > 1e-3 * se)
    centre = -b / (2.0 * a)
    start = _bowl(ParameterSpec(value=a), centre=centre, offset=c - a * centre * centre)
    request = FitRequest(model=FitModel(components=(start,)), data=_data(x, y, weighted=weighted))
    assert _warns(fit_spectrum(request)) is (ratio < 1.0)
