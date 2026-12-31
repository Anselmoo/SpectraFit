"""T0 withholds only the sigmas of parameters a dropped direction reaches.

T0 projects each retained parameter's unit vector on the null space of the column-scaled weighted
Jacobian; a parameter whose share stays at the rounding level of a finite-difference Jacobian, and
whose variance the resolved dropped directions carry to at most 1 %, keeps its sigma on the
identifiable subspace (the second test: resolved dropped directions can carry most of the variance
of a parameter with a small share, as on D1 replicates 63 and 133). The fixture: two Gaussians of
one fixed shape (their amplitudes are one direction) on a constant background. The oracle drops one
amplitude column and inverts the reduced ``J^T J`` in NumPy, independent of T0's SVD.
"""

import math
from collections.abc import Callable, Mapping
from typing import Final

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from tests.engine_errors import stopped_early

from spectrafit.fitting import (
    FitData,
    FitRequest,
    FitResult,
    TrfSettings,
    fit_spectrum,
)
from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting.engine import Vector
from spectrafit.fitting.linearisation import linearise
from spectrafit.fitting.t0 import (
    DROPPED_VARIANCE_LIMIT,
    NULL_SHARE_LIMIT,
    RCOND,
    RESOLUTION_FACTOR,
    column_rounding,
    dropped_variance_fractions,
    null_shares,
    t0_from,
    t0_uncertainty,
)
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
    parameter_specs,
    qualified,
)
from spectrafit.project.numbers import format_value, render
from spectrafit.project.uncertainty import (
    NoCovariance,
    NoSigma,
    Sigma,
    T0Diagnostics,
    UncertaintyResult,
)
from spectrafit.report.build import build_report
from spectrafit.report.model import ParameterRow as ReportRow
from spectrafit.synthetic.gate_cases import CaseName, case_request

_BG = ConstantBackground(id="bg", c=ParameterSpec(value=1.5))
_PAIR = tuple(
    GaussianPeak(
        id=name,
        amplitude=ParameterSpec(value=start),
        center=ParameterSpec(value=10.0, vary=False),
        sigma=ParameterSpec(value=1.5, vary=False),
    )
    for name, start in (("a", 10.0), ("b", 12.0))
)
_BACKGROUND = qualified(_BG, "c")
_AMPLITUDES = tuple(qualified(peak, "amplitude") for peak in _PAIR)
_POINTS = 121
_VARIED = 3


def _model() -> FitModel:
    """Return the background and the two Gaussians of one shape.

    Returns:
        FitModel: Three varied parameters of rank 2.
    """
    return FitModel(components=(_BG, *_PAIR))


def _fit(*, weighted: bool) -> FitResult:
    """Fit one Gaussian of height 30 at 10 on a background of 2, unit noise, seed 0.

    Args:
        weighted (bool): Give sigma 1 at every point.

    Returns:
        FitResult: The fit.
    """
    x = np.linspace(0.0, 20.0, _POINTS)
    rng = np.random.default_rng(0)
    y = 2.0 + 30.0 * np.exp(-0.5 * ((x - 10.0) / 1.5) ** 2) + rng.normal(0.0, 1.0, x.size)
    data = FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=(1.0,) * x.size if weighted else None,
        axis_unit="1",
        value_unit="1",
    )
    return fit_spectrum(FitRequest(model=_model(), data=data, settings=TrfSettings()))


def _oracle(result: FitResult, *, weighted: bool) -> float:
    """Return the background standard error on the identifiable subspace, in NumPy only.

    Args:
        result (FitResult): A fit of `_model`.
        weighted (bool): Whether sigma 1 was given; then RSS is not divided.

    Returns:
        float: ``sqrt(inv(J^T J)[0, 0])`` over ``J = [1, g]``, times ``RSS / (n - k)``
            without sigma, ``k`` = 3.
    """
    x = np.asarray(result.request.data.x)
    y = np.asarray(result.request.data.y)
    v = {p.name: p.value for p in result.outcome.parameters}
    g = np.exp(-0.5 * ((x - 10.0) / 1.5) ** 2)
    rss = float(np.sum((y - v[_BACKGROUND] - sum(v[a] for a in _AMPLITUDES) * g) ** 2))
    jac = np.column_stack([np.ones_like(x), g])
    unit = float(np.linalg.inv(jac.T @ jac)[0, 0])
    return math.sqrt(unit if weighted else unit * rss / (_POINTS - _VARIED))


@pytest.fixture(scope="module", params=[False, True], ids=["scaled", "absolute"])
def pair(request: pytest.FixtureRequest) -> tuple[FitResult, bool]:
    """Return the fit of the degenerate pair, unweighted and weighted.

    Args:
        request (pytest.FixtureRequest): The parameter, whether sigma is given.

    Returns:
        tuple[FitResult, bool]: The fit and whether it is weighted.
    """
    weighted = bool(request.param)
    return _fit(weighted=weighted), weighted


def test_t0_keeps_the_background_sigma_and_withholds_the_pair(
    pair: tuple[FitResult, bool],
) -> None:
    """The background equals the oracle; both amplitudes stay ``rank_deficient``."""
    result, weighted = pair
    sigma = {p.name: p.sigma for p in result.uncertainty.parameters}
    background = sigma[_BACKGROUND]
    assert isinstance(background, Sigma)
    assert background.value == pytest.approx(_oracle(result, weighted=weighted), rel=1e-6)
    for name in _AMPLITUDES:
        assert sigma[name] == NoSigma(reason="rank_deficient"), name
    assert result.uncertainty.covariance == NoCovariance(reason="rank_deficient")
    assert "rank_deficient" in result.uncertainty.verdict.reasons
    diagnostics = result.uncertainty.diagnostics
    assert isinstance(diagnostics, T0Diagnostics)
    assert diagnostics.rank == 2


def test_the_report_shows_the_background_and_withholds_the_pair(
    pair: tuple[FitResult, bool],
) -> None:
    """The report row carries the engine's background error on T0's scale: the oracle's."""
    result, weighted = pair
    rows = {row.name: row for row in build_report(result, title="t").parameters}
    assert rows[_BACKGROUND].sigma == pytest.approx(_oracle(result, weighted=weighted), rel=1e-9)
    assert rows[_BACKGROUND].sigma_method == "engine_covariance"
    for name in _AMPLITUDES:
        assert rows[name].sigma is None, name
        expected = format_value(rows[name].value, NoSigma(reason="rank_deficient"), unit=None)
        assert rows[name].text == render(expected, "plusminus"), name


def _linear(offset: float) -> tuple[FitModel, FitData, Callable[[Mapping[str, float]], Vector]]:
    """Return the pair as a linear model whose second column is ``g + offset``, in NumPy.

    The columns ``1``, ``g`` and ``g + offset`` are exactly dependent for every offset: the null
    direction is ``(offset, 1, -1)`` before column scaling, so the background's share grows with
    the offset. The data are the model at fixed values plus seeded noise.

    Args:
        offset (float): The constant added to the second amplitude's column.

    Returns:
        tuple[FitModel, FitData, Callable[[Mapping[str, float]], Vector]]: The model, the data
            and the evaluation T0 differences.
    """
    x = np.linspace(0.0, 20.0, _POINTS)
    g = np.exp(-0.5 * ((x - 10.0) / 1.5) ** 2)
    first, second = _AMPLITUDES

    def evaluate(values: Mapping[str, float]) -> Vector:
        return values[_BACKGROUND] + values[first] * g + values[second] * (g + offset)

    rng = np.random.default_rng(0)
    truth = {_BACKGROUND: 2.0, first: 14.0, second: 16.0}
    y = evaluate(truth) + rng.normal(0.0, 1.0, x.size)
    data = FitData(x=tuple(x.tolist()), y=tuple(y.tolist()), axis_unit="1", value_unit="1")
    return _model(), data, evaluate


def _t0_at_truth(offset: float) -> UncertaintyResult:
    """Return T0 of `_linear` at its generating values.

    Args:
        offset (float): As in `_linear`.

    Returns:
        UncertaintyResult: T0's result, scaled (no sigma).
    """
    model, data, evaluate = _linear(offset)
    values = {name: spec.value for name, spec in parameter_specs(model)}
    values.update({_BACKGROUND: 2.0, _AMPLITUDES[0]: 14.0, _AMPLITUDES[1]: 16.0})
    return t0_uncertainty(evaluate, model, data, values)


def test_the_null_share_limit_is_the_finite_difference_rounding_of_core() -> None:
    """``sqrt(eps)`` = 2**-26, spectrafit-core's ``NULL_SHARE_FINITE_DIFFERENCE``."""
    assert NULL_SHARE_LIMIT == 2.0**-26


@pytest.mark.parametrize(("offset", "kept"), [(0.0, True), (1e-3, False), (1.0, False)])
def test_a_background_coupled_to_the_null_direction_loses_its_sigma(
    *, offset: float, kept: bool
) -> None:
    """A background in the null direction is not identified; decoupled, it keeps its sigma."""
    result = _t0_at_truth(offset)
    by_name = {p.name: p.sigma for p in result.parameters}
    assert isinstance(by_name[_BACKGROUND], Sigma) is kept
    if not kept:
        assert by_name[_BACKGROUND] == NoSigma(reason="rank_deficient")
    for name in _AMPLITUDES:
        assert by_name[name] == NoSigma(reason="rank_deficient"), name
    assert result.covariance == NoCovariance(reason="rank_deficient")


def test_a_zero_residual_still_gives_no_sigma_at_all() -> None:
    """Scaled with a residual of rounding there is no ``s2``: every parameter stays withheld."""
    model, data, evaluate = _linear(0.0)
    values = {name: spec.value for name, spec in parameter_specs(model)}
    exact = data.model_copy(update={"y": tuple(evaluate(values).tolist())})
    result = t0_uncertainty(evaluate, model, exact, values)
    by_name = {p.name: p.sigma for p in result.parameters}
    for name in (_BACKGROUND, *_AMPLITUDES):
        assert by_name[name] == NoSigma(reason="rank_deficient"), name
    assert result.covariance == NoCovariance(reason="rank_deficient")


def test_no_degrees_of_freedom_still_give_no_sigma_at_all() -> None:
    """Scaled with as many points as parameters there is no ``s2``: every parameter withheld."""
    model, data, _ = _linear(0.0)
    short = FitData(x=data.x[59:62], y=data.y[59:62], axis_unit="1", value_unit="1")
    x = np.asarray(short.x)
    g = np.exp(-0.5 * ((x - 10.0) / 1.5) ** 2)
    first, second = _AMPLITUDES

    def few(values: Mapping[str, float]) -> Vector:
        return values[_BACKGROUND] + (values[first] + values[second]) * g

    values = {name: spec.value for name, spec in parameter_specs(model)}
    result = t0_uncertainty(few, model, short, values)
    by_name = {p.name: p.sigma for p in result.parameters}
    for name in (_BACKGROUND, *_AMPLITUDES):
        assert by_name[name] == NoSigma(reason="rank_deficient"), name
    assert result.covariance == NoCovariance(reason="rank_deficient")


def test_t0_from_keeps_the_background_of_the_linearised_pair(
    pair: tuple[FitResult, bool],
) -> None:
    """`t0_from` on core's endpoint: the same background sigma as the fit's T0."""
    result, weighted = pair
    values = {p.name: p.value for p in result.outcome.parameters}
    engine = CoreEngine()
    model, data = result.request.model, result.request.data
    lin = linearise(lambda v: engine.evaluate(model, data, v), model, data, values)
    direct = {p.name: p.sigma for p in t0_from(lin).parameters}
    background = direct[_BACKGROUND]
    assert isinstance(background, Sigma)
    assert background.value == pytest.approx(_oracle(result, weighted=weighted), rel=1e-6)


def _gate_rows(case: CaseName, replicate: int) -> tuple[FitResult, dict[str, ReportRow]]:
    """Fit one coverage-gate replicate with its true sigma and build its report rows.

    Args:
        case (CaseName): The gate case.
        replicate (int): The replicate.

    Returns:
        tuple[FitResult, dict[str, ReportRow]]: The fit and its report rows by name.
    """
    result = fit_spectrum(case_request(case, replicate, "absolute"))
    return result, {row.name: row for row in build_report(result, title=case).parameters}


def _component(result: FitResult, component_id: str, *parameters: str) -> tuple[str, ...]:
    """Return qualified names of one component of a fitted model.

    Args:
        result (FitResult): The fit.
        component_id (str): The component id.
        *parameters (str): Parameter names, in the order wanted.

    Returns:
        tuple[str, ...]: The qualified names.
    """
    (component,) = (c for c in result.request.model.components if c.id == component_id)
    return tuple(qualified(component, p) for p in parameters)


def test_d2_shows_the_near_peak_and_the_background_and_withholds_the_far_peak() -> None:
    """The four sigmas shown on replicate 0 are the engine's, which T0 confirms."""
    result, rows = _gate_rows("D2", 0)
    shown = (
        *_component(result, "bg", "c"),
        *_component(result, "g", "amplitude", "center", "sigma"),
    )
    expected = (0.056285, 0.23305, 0.010676, 0.011146)
    t0 = {p.name: p.sigma for p in result.uncertainty.parameters}
    for name, value in zip(shown, expected, strict=True):
        assert rows[name].sigma == pytest.approx(value, rel=1e-4), name
        sigma = t0[name]
        assert isinstance(sigma, Sigma)
        assert rows[name].sigma == pytest.approx(sigma.value, rel=1e-8), name
    for name in _component(result, "far", "amplitude", "center", "sigma"):
        assert rows[name].sigma is None, name


def test_d1_replicate_45_keeps_the_background_in_t0_and_shows_no_error() -> None:
    """The fit ends 1.6 in chi-squared above a minimum, so core gives no error and none is shown.

    T0 has the background's 0.058225 in the stored uncertainty; every centre and width keeps its
    NoSigma.
    """
    result = fit_spectrum(stopped_early(45, "absolute"))
    rows = {row.name: row for row in build_report(result, title="D1").parameters}
    (background,) = _component(result, "bg", "c")
    sigma = next(p.sigma for p in result.uncertainty.parameters if p.name == background)
    assert isinstance(sigma, Sigma)
    assert sigma.value == pytest.approx(0.058209, rel=1e-4)
    assert not result.stationarity.passed
    assert (rows[background].sigma, rows[background].sigma_withheld) == (None, "no_covariance")
    for peak in ("a", "b"):
        for name in _component(result, peak, "amplitude", "center", "sigma"):
            assert rows[name].sigma is None, name


_EXACT_B_CENTER: Final = {63: 0.010673144657, 133: 0.0107301447174}
"""``b.center`` sigma of the D1 replicates: full inverse of the analytic ``J^T J``, 60 digits.

Computed in mpmath (60 digits) from the analytic Gaussian Jacobian at the engine endpoint; the
dropped direction carries the share `_DROPPED_SHARE` of its variance in T0's frame.
"""

_DROPPED_SHARE: Final = {63: 2.6e-6, 133: 3.6e-3}
"""Share of the ``b.center`` variance in the direction T0 drops, to two digits."""


@pytest.mark.parametrize("replicate", [63, 133])
def test_d1_keeps_the_clean_centre_at_its_exact_linearised_sigma_in_t0(replicate: int) -> None:
    """T0's ``b.center`` is the exact linearised sigma less the dropped share of its variance.

    Both fits end about 0.75 in chi-squared above a minimum, so core gives no error and the report
    shows none, with the reason.
    """
    result, rows = _gate_rows("D1", replicate)
    (center,) = _component(result, "b", "center")
    assert not result.stationarity.passed
    assert (rows[center].sigma, rows[center].sigma_withheld) == (None, "no_covariance")
    sigma = {p.name: p.sigma for p in result.uncertainty.parameters}[center]
    assert isinstance(sigma, Sigma)
    kept = _EXACT_B_CENTER[replicate] * math.sqrt(1.0 - _DROPPED_SHARE[replicate])
    assert sigma.value == pytest.approx(kept, rel=3e-5)
    for name in _component(result, "a", "amplitude", "sigma"):
        assert rows[name].sigma is None, name


@pytest.mark.parametrize("replicate", [63, 133])
def test_d1_withholds_the_peak_parameters_the_dropped_direction_carries(
    replicate: int,
) -> None:
    """``b.amplitude`` and ``b.sigma`` have null shares of 4e-10 but 14 % to 21 % dropped variance.

    Without the dropped part their errors on replicate 63 are 0.2418 / 0.01195, 7 % / 9 % below the
    exact linearised 0.26030 / 0.013176. So both are ``rank_deficient``, in T0 and the report.
    """
    result, rows = _gate_rows("D1", replicate)
    t0 = {p.name: p.sigma for p in result.uncertainty.parameters}
    for name in _component(result, "b", "amplitude", "sigma"):
        assert t0[name] == NoSigma(reason="rank_deficient"), name
        assert rows[name].sigma is None, name


def test_d1_replicate_133_withholds_the_centre_of_the_wide_peak() -> None:
    """``a.center`` of replicate 133 has 2.7 % of its variance in the dropped direction."""
    result, rows = _gate_rows("D1", 133)
    (center,) = _component(result, "a", "center")
    t0 = {p.name: p.sigma for p in result.uncertainty.parameters}
    assert t0[center] == NoSigma(reason="rank_deficient")
    assert rows[center].sigma is None


def _reduced_oracle(result: FitResult) -> dict[str, float]:
    """Return the sigma of each retained parameter over the kept directions, by `np.linalg.pinv`.

    Args:
        result (FitResult): A fit with sigma given (absolute scaling) and nothing held.

    Returns:
        dict[str, float]: ``sqrt(diag(D P P^T D))`` with ``P = pinv(J_w D, rtol=RCOND)``.
    """
    engine = CoreEngine()
    model, data = result.request.model, result.request.data
    values = {p.name: p.value for p in result.outcome.parameters}
    lin = linearise(lambda v: engine.evaluate(model, data, v), model, data, values)
    jac = lin.jacobian_array()
    norms = np.linalg.norm(jac, axis=0)
    d = np.divide(1.0, norms, out=np.ones_like(norms), where=norms > 0.0)
    pseudo = np.linalg.pinv(jac * d, rtol=RCOND) * d[:, None]
    names = [name for name, _, _ in lin.plan]
    return dict(zip(names, np.sqrt(np.sum(pseudo**2, axis=1)).tolist(), strict=True))


@pytest.mark.parametrize(
    ("case", "replicate", "shown"),
    [
        ("D2", 0, (("bg", "c"), ("g", "amplitude"), ("g", "center"), ("g", "sigma"))),
        ("D1", 45, (("bg", "c"),)),
        ("D1", 63, (("a", "center"), ("b", "center"))),
        ("D1", 133, (("b", "center"),)),
    ],
)
def test_negligible_dropped_variance_keeps_the_reduced_oracle_sigma(
    case: CaseName, replicate: int, shown: tuple[tuple[str, str], ...]
) -> None:
    """A retained parameter with a negligible dropped share keeps the kept-direction sigma.

    Every other retained parameter of these fits is ``rank_deficient``.
    """
    early = (case, replicate) == ("D1", 45)
    request = stopped_early(45, "absolute") if early else case_request(case, replicate, "absolute")
    result = fit_spectrum(request)
    oracle = _reduced_oracle(result)
    t0 = {p.name: p.sigma for p in result.uncertainty.parameters}
    names = [_component(result, component, parameter)[0] for component, parameter in shown]
    for name in names:
        sigma = t0[name]
        assert isinstance(sigma, Sigma), name
        assert sigma.value == pytest.approx(oracle[name], rel=1e-8), name
    others = [p.name for p in result.uncertainty.parameters if p.name not in names]
    for name in others:
        assert t0[name] == NoSigma(reason="rank_deficient"), name


def _with_null_direction(null: tuple[float, float, float], tiny: float) -> tuple[np.ndarray, ...]:
    """Return the thin SVD of ``U diag(1, 0.5, tiny) V^T`` whose last right vector is ``null``.

    Args:
        null (tuple[float, float, float]): The third right singular vector, normalised here.
        tiny (float): The third singular value.

    Returns:
        tuple[np.ndarray, ...]: ``s`` and ``vt`` of NumPy's SVD of the constructed matrix.
    """
    v3 = np.array(null) / np.linalg.norm(null)
    basis, _ = np.linalg.qr(np.column_stack([v3, np.eye(3)[:, :2]]))
    v = np.column_stack([basis[:, 1], basis[:, 2], basis[:, 0]])
    u, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(40, 3)))
    matrix = u @ np.diag([1.0, 0.5, tiny]) @ v.T
    _, s, vt = np.linalg.svd(matrix, full_matrices=False)
    return s, vt


_ROUNDING: Final = np.full(3, 1e-16)
"""Column rounding of an exactly constructed matrix: a few ulps."""


def test_a_resolved_tiny_direction_withholds_a_parameter_below_the_share_limit() -> None:
    """Share 1e-9 < 2**-26 on a resolved s = 1e-9: a variance fraction of order one; withheld.

    The share rule alone keeps the first parameter; the dropped variance (``(1e-9 / 1e-9)^2``
    against a kept variance of order one) does not. The second parameter's share of 1e-14
    leaves 1e-10 of its variance in that direction and keeps its sigma.
    """
    s, vt = _with_null_direction((1e-9, 1e-14, 1.0), 1e-9)
    rank = int(np.count_nonzero(s > RCOND * s[0]))
    assert rank == 2
    shares = null_shares(vt, rank)
    assert shares[0] < NULL_SHARE_LIMIT
    assert shares[1] < NULL_SHARE_LIMIT
    fractions = dropped_variance_fractions(s, vt, rank, _ROUNDING)
    kept = float(np.sum((vt[:2, 0] / s[:2]) ** 2))
    assert fractions[0] == pytest.approx((vt[2, 0] / s[2]) ** 2 / kept, rel=1e-9)
    assert fractions[0] > DROPPED_VARIANCE_LIMIT
    assert fractions[1] < 1e-9
    assert fractions[2] > DROPPED_VARIANCE_LIMIT


def test_an_unresolved_tiny_direction_is_left_to_the_share_rule() -> None:
    """A singular value under `RESOLUTION_FACTOR` rounding bounds is noise: no fraction."""
    s, vt = _with_null_direction((1e-9, 1e-14, 1.0), 1e-9)
    bound = 1e-9 / RESOLUTION_FACTOR
    above = dropped_variance_fractions(s, vt, 2, np.full(3, bound * 0.99))
    below = dropped_variance_fractions(s, vt, 2, np.full(3, bound * 1.01))
    assert above[0] > DROPPED_VARIANCE_LIMIT
    assert below.tolist() == [0.0, 0.0, 0.0]


def test_the_resolution_bound_weights_the_rounding_of_the_direction_s_columns() -> None:
    """Only the columns of the dropped direction count: noise elsewhere does not unresolve it."""
    s, vt = _with_null_direction((1e-9, 1e-14, 1.0), 1e-9)
    noisy_elsewhere = np.array([1e-3, 1e-3, 1e-16])
    noisy_inside = np.array([1e-16, 1e-16, 1.0])
    assert dropped_variance_fractions(s, vt, 2, noisy_elsewhere)[0] > DROPPED_VARIANCE_LIMIT
    assert dropped_variance_fractions(s, vt, 2, noisy_inside)[0] == 0.0


def test_the_limits_are_ten_rounding_bounds_and_one_percent_of_the_variance() -> None:
    """The factor 10 and the 1 % (a sigma 0.5 % low at most) are the documented choices."""
    assert RESOLUTION_FACTOR == 10.0
    assert DROPPED_VARIANCE_LIMIT == 1e-2


def test_a_zero_dropped_singular_value_contributes_nothing() -> None:
    """An exact null direction is never resolved: no 0/0, the share rule decides."""
    fractions = dropped_variance_fractions(np.array([1.0, 0.5, 0.0]), np.eye(3), 2, _ROUNDING)
    assert fractions[:2].tolist() == [0.0, 0.0]
    assert fractions[2] == math.inf


def test_rank_zero_gives_every_column_an_infinite_fraction() -> None:
    """Nothing kept: no column has a kept variance, every fraction is infinite."""
    fractions = dropped_variance_fractions(np.zeros(2), np.eye(2), 0, _ROUNDING[:2])
    assert fractions.tolist() == [math.inf, math.inf]


def test_column_rounding_is_twice_eps_times_the_weighted_model_over_the_step_width() -> None:
    """``2 eps ||f / sigma|| d_j / w_j`` with the masked row left out; central ``w = 2h``.

    Sigma 0.5 doubles the weighted model; the masked first point carries a huge model value
    that would dominate the norm if it were counted.
    """
    model, data, evaluate = _linear(0.0)
    values = {name: spec.value for name, spec in parameter_specs(model)}
    sigma = np.full(len(data.x), 0.5)

    def spiked(v: Mapping[str, float]) -> Vector:
        out = np.array(evaluate(v))
        out[0] = 1e12
        return out

    weighted = data.model_copy(update={"sigma": tuple(sigma.tolist()), "masked": (0,)})
    lin = linearise(spiked, model, weighted, values)
    names = tuple(name for name, _, _ in lin.plan)
    norms = np.linalg.norm(lin.jacobian_array(), axis=0)
    d = 1.0 / norms
    f = np.asarray(evaluate(values))[1:] / 0.5
    eps = float(np.finfo(np.float64).eps)
    assert {kind for _, kind, _ in lin.plan} == {"central"}
    expected = [
        2.0 * eps * float(np.linalg.norm(f)) * d[k] / (2.0 * abs(step))
        for k, (_, _, step) in enumerate(lin.plan)
    ]
    assert column_rounding(lin, names, d).tolist() == pytest.approx(expected, rel=1e-9)


def test_an_identified_variance_beyond_float_range_withholds_every_sigma() -> None:
    """A background column of 1e-160 scales its variance past float: no partial result.

    The peak is cut to zero outside ``|x - 10| < 3`` so that the background alone sets the model
    there and its tiny column is differenced exactly. The same model with a unit background
    column keeps the background's sigma, so only the overflow takes it away; the fit falls back
    to the per-fit ``rank_deficient``.
    """
    model, data, _ = _linear(0.0)
    x = np.asarray(data.x)
    g = np.where(np.abs(x - 10.0) < 3.0, np.exp(-0.5 * ((x - 10.0) / 1.5) ** 2), 0.0)
    first, second = _AMPLITUDES
    values = {name: spec.value for name, spec in parameter_specs(model)}

    def scaled_by(factor: float) -> Callable[[Mapping[str, float]], Vector]:
        def evaluate(v: Mapping[str, float]) -> Vector:
            return v[_BACKGROUND] * factor + (v[first] + v[second]) * g

        return evaluate

    unit = {p.name: p.sigma for p in t0_uncertainty(scaled_by(1.0), model, data, values).parameters}
    assert isinstance(unit[_BACKGROUND], Sigma)
    tiny = t0_uncertainty(scaled_by(1e-160), model, data, values)
    for parameter in tiny.parameters:
        if parameter.name in (_BACKGROUND, *_AMPLITUDES):
            assert parameter.sigma == NoSigma(reason="rank_deficient"), parameter.name
    assert tiny.covariance == NoCovariance(reason="rank_deficient")


@settings(max_examples=40, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=2**31 - 1),
    amplitudes=st.tuples(st.floats(-50.0, 50.0), st.floats(-50.0, 50.0)),
    scale=st.floats(min_value=1e-3, max_value=1e3),
)
def test_a_decoupled_background_keeps_the_reduced_oracle_sigma(
    *, seed: int, amplitudes: tuple[float, float], scale: float
) -> None:
    """Whenever T0 finds the pair rank-deficient, it withholds the pair and not the background.

    The model is linear, ``scale * c + (A1 + A2) g``; the oracle inverts the reduced
    ``[scale, g]`` normal matrix and divides RSS by ``n - 3``; they agree to 1e-5, the
    finite-difference error of T0's Jacobian at a large scale. Whether T0's rank cut sees the
    two finite-difference columns as one direction is not this property (it does not when the
    model is large against the columns' rounding, e.g. amplitudes 1 and 2 at scale 512), so
    such draws are discarded.
    """
    model, data, _ = _linear(0.0)
    x = np.asarray(data.x)
    g = np.exp(-0.5 * ((x - 10.0) / 1.5) ** 2)
    first, second = _AMPLITUDES

    def evaluate(v: Mapping[str, float]) -> Vector:
        return scale * v[_BACKGROUND] + (v[first] + v[second]) * g

    values = {name: spec.value for name, spec in parameter_specs(model)}
    values.update({_BACKGROUND: 2.0, first: amplitudes[0], second: amplitudes[1]})
    y = evaluate(values) + np.random.default_rng(seed).normal(0.0, 1.0, x.size)
    noisy = data.model_copy(update={"y": tuple(y.tolist())})
    result = t0_uncertainty(evaluate, model, noisy, values)
    assume(result.covariance == NoCovariance(reason="rank_deficient"))
    by_name = {p.name: p.sigma for p in result.parameters}
    for name in _AMPLITUDES:
        assert by_name[name] == NoSigma(reason="rank_deficient"), name
    jac = np.column_stack([np.full_like(x, scale), g])
    rss = float(np.sum((y - evaluate(values)) ** 2))
    oracle = math.sqrt(float(np.linalg.inv(jac.T @ jac)[0, 0]) * rss / (_POINTS - _VARIED))
    background = by_name[_BACKGROUND]
    assert isinstance(background, Sigma)
    assert background.value == pytest.approx(oracle, rel=1e-5)
