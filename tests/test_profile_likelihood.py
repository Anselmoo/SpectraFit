"""The T1 bound-aware profile likelihood.

Oracles: a straight line with sigma has an exactly quadratic profile, so both gate-level edges
must equal the closed-form Wald interval ``estimate -+ z * sd`` with
``sd = sigma * sqrt([(X^T X)^-1]_jj)``, which the test forms independently. A constant with a
bound inside its 68 % interval has a known truncated edge. A model with two constants has a flat
profile, which cannot close.
"""

import math
from collections.abc import Callable, Mapping
from pathlib import Path
from statistics import NormalDist
from typing import override

import numpy as np
import pytest
from tests.uncertainty_fixtures import result_at

from spectrafit.assess import UncertaintyError, profile_likelihood, to_datatree
from spectrafit.assess.profile import TRUE_HEIGHTS
from spectrafit.fitting import (
    FitData,
    FitError,
    FitRequest,
    FitResult,
    fit_spectrum,
    modelled_result,
)
from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting.engine import Vector
from spectrafit.fitting.types import EngineInfo, EngineOutcome
from spectrafit.model.components import (
    Component,
    ConstantBackground,
    FanoResonance,
    FitModel,
    GaussianPeak,
    KwwDecay,
    LinearBackground,
    ParameterSpec,
    SaturatingExponential,
    qualified,
)
from spectrafit.project import REGISTRY, ModelledResult, ObjectStore, OperationRef
from spectrafit.project.uncertainty import (
    CHI2_1_95,
    GATE_LEVELS,
    Covariance,
    NoCovariance,
    NoSigma,
    OpenInterval,
    ParameterUncertainty,
    ProfileDiagnostics,
    Sigma,
    UncertaintyResult,
    as_interval_estimate,
    coverage_quantile,
    interval_threshold,
)

X = np.linspace(0.0, 10.0, 41)
SIGMA = 0.5
_LINE = LinearBackground(
    id="bg", slope=ParameterSpec(value=1.0), intercept=ParameterSpec(value=0.0)
)
SLOPE, INTERCEPT = qualified(_LINE, "slope"), qualified(_LINE, "intercept")
_Z = tuple(NormalDist().inv_cdf((1.0 + level) / 2.0) for level in GATE_LEVELS)


class _Spy:
    """An engine that wraps spectrafit-core, counts the solves and may fail some of them."""

    def __init__(self, *, fail_every: int = 0) -> None:
        self.inner = CoreEngine()
        self.fail_every = fail_every
        self.solves = 0

    @property
    def info(self) -> EngineInfo:
        return self.inner.info

    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        return self.inner.evaluate(model, data, values)

    def solve(self, request: FitRequest) -> EngineOutcome:
        self.solves += 1
        if self.fail_every and self.solves % self.fail_every == 0:
            problem = "the solver did not converge"
            raise FitError(problem, "try again")
        return self.inner.solve(request)


class _Drifting:
    """An engine that wraps spectrafit-core and reports a refit that stopped off its optimum.

    After every solve, the first varied parameter is moved by ``shift`` and the residual sum of
    squares is recomputed there, while ``success`` stays True: the engine's own flag alone cannot
    tell this refit from a converged one.
    """

    def __init__(self, shift: float) -> None:
        self.inner = CoreEngine()
        self.shift = shift

    @property
    def info(self) -> EngineInfo:
        return self.inner.info

    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        return self.inner.evaluate(model, data, values)

    def solve(self, request: FitRequest) -> EngineOutcome:
        outcome = self.inner.solve(request)
        moved = next(p.name for p in outcome.parameters if p.vary)
        parameters = tuple(
            p.model_copy(update={"value": p.value + self.shift}) if p.name == moved else p
            for p in outcome.parameters
        )
        model = self.evaluate(request.model, request.data, {p.name: p.value for p in parameters})
        assert request.data.sigma is not None
        residual = (np.asarray(request.data.y) - model) / np.asarray(request.data.sigma)
        return outcome.model_copy(
            update={"parameters": parameters, "rss": float(residual @ residual), "success": True}
        )


class _Inflating:
    """An engine that wraps spectrafit-core and reports an objective larger than the one it reached.

    Every solve returns the converged parameters with ``rss`` multiplied by ``factor``: the
    endpoint is right, the number the engine attaches to it is not.
    """

    def __init__(self, factor: float) -> None:
        self.inner = CoreEngine()
        self.factor = factor

    @property
    def info(self) -> EngineInfo:
        return self.inner.info

    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        return self.inner.evaluate(model, data, values)

    def solve(self, request: FitRequest) -> EngineOutcome:
        outcome = self.inner.solve(request)
        return outcome.model_copy(update={"rss": outcome.rss * self.factor})


def _line_fit() -> tuple[FitResult, np.ndarray]:
    rng = np.random.default_rng(3)
    y = 2.0 * X + 1.0 + rng.normal(0.0, SIGMA, X.size)
    model = FitModel(components=(_LINE,))
    data = FitData(
        x=tuple(X), y=tuple(y), sigma=tuple(np.full(X.size, SIGMA)), axis_unit="1", value_unit="1"
    )
    design = np.column_stack([X, np.ones_like(X)])
    sd = SIGMA * np.sqrt(np.diag(np.linalg.inv(design.T @ design)))
    return fit_spectrum(FitRequest(model=model, data=data)), sd


_C1 = ConstantBackground(id="c1", c=ParameterSpec(value=1.0))
_C2 = ConstantBackground(id="c2", c=ParameterSpec(value=1.0))
_BG = ConstantBackground(id="bg", c=ParameterSpec(value=0.0))
C1, C2, BG = qualified(_C1, "c"), qualified(_C2, "c"), qualified(_BG, "c")


def _constants_fit() -> FitResult:
    """Fit two free constants: the data fix only their sum, so each profile is flat.

    Returns:
        FitResult: The fit.
    """
    y = np.full(21, 2.0) + np.random.default_rng(1).normal(0.0, 0.1, 21)
    data = FitData(
        x=tuple(np.linspace(0.0, 1.0, 21)),
        y=tuple(y),
        sigma=tuple(np.full(21, 0.1)),
        axis_unit="1",
        value_unit="1",
    )
    return fit_spectrum(FitRequest(model=FitModel(components=(_C1, _C2)), data=data))


def _bounded_constant(*, below_sigma: float) -> tuple[FitResult, float, float]:
    """Fit a constant whose lower bound is ``below_sigma`` standard errors under the mean.

    Args:
        below_sigma (float): How far under the sample mean the lower bound lies, in standard errors.

    Returns:
        tuple[FitResult, float, float]: The fit, the lower bound and the standard error.
    """
    rng = np.random.default_rng(5)
    n, s = 25, 0.4
    y = 3.0 + rng.normal(0.0, s, n)
    se = s / math.sqrt(n)
    lower = float(np.mean(y)) - below_sigma * se
    model = FitModel(
        components=(
            ConstantBackground(id="bg", c=ParameterSpec(value=float(np.mean(y)) + se, min=lower)),
        )
    )
    data = FitData(
        x=tuple(np.linspace(0.0, 1.0, n)),
        y=tuple(y),
        sigma=tuple(np.full(n, s)),
        axis_unit="1",
        value_unit="1",
    )
    return fit_spectrum(FitRequest(model=model, data=data)), lower, se


def _t1(result: UncertaintyResult) -> ProfileDiagnostics:
    assert isinstance(result.diagnostics, ProfileDiagnostics)
    return result.diagnostics


def _row(result: UncertaintyResult, name: str) -> ParameterUncertainty:
    return next(p for p in result.parameters if p.name == name)


def test_profile_returns_uncertainty_result_with_not_a_covariance_method() -> None:
    fit, _ = _line_fit()
    result = profile_likelihood(fit)
    assert isinstance(result, UncertaintyResult)
    assert result.method == "t1_profile_likelihood"
    assert result.covariance == NoCovariance(reason="not_a_covariance_method")
    assert [p.name for p in result.parameters] == [p.name for p in fit.outcome.parameters]
    assert {t.name for t in _t1(result).traces} == {SLOPE, INTERCEPT}
    assert _t1(result).max_threshold >= CHI2_1_95
    assert result.verdict.status == "unflagged"
    assert result.verdict.passed == ()


def test_linear_model_profile_interval_equals_wald() -> None:
    fit, sd = _line_fit()
    result = profile_likelihood(fit)
    for j, name in enumerate((SLOPE, INTERCEPT)):
        row = _row(result, name)
        estimate = row.estimate
        assert len(row.intervals) == 2
        for interval, level, z in zip(row.intervals, GATE_LEVELS, _Z, strict=True):
            assert interval.level == level
            assert not (interval.lower_at_bound)
            assert not (interval.upper_at_bound)
            assert interval.lower == pytest.approx(estimate - z * sd[j], rel=1e-6)
            assert interval.upper == pytest.approx(estimate + z * sd[j], rel=1e-6)
        assert isinstance(row.sigma, Sigma)
        assert row.sigma.method == "profile_likelihood"
        assert row.sigma.value == pytest.approx(sd[j], rel=1e-6)


def test_refit_counts_of_the_linear_model_are_small() -> None:
    fit, _ = _line_fit()
    spy = _Spy()
    result = profile_likelihood(fit, engine=spy)
    assert _t1(result).n_refits == spy.solves
    assert _t1(result).n_failed_refits == 0
    assert 2 * 8 <= spy.solves <= 2 * 14


def test_refit_failure_is_counted_and_flagged() -> None:
    fit, _ = _line_fit()
    spy = _Spy(fail_every=3)
    result = profile_likelihood(fit, engine=spy)
    diagnostics = _t1(result)
    assert diagnostics.n_refits == spy.solves
    assert diagnostics.n_failed_refits == spy.solves // 3 > 0
    assert "profile_refit_failed" in result.verdict.reasons
    assert result.verdict.status == "warning"
    assert all(len(t.values) >= 1 for t in diagnostics.traces)


@pytest.mark.parametrize("side", ["min", "max"])
def test_a_profile_closed_by_a_bound_alone_is_open_at_the_other_side(side: str) -> None:
    """Only the sum of the two constants is fixed, so the bound of one is its one edge."""
    fit = _constants_fit()
    bound = 0.5 if side == "min" else 1.5
    first = _C1.model_copy(update={"c": ParameterSpec.model_validate({"value": 1.0, side: bound})})
    model = FitModel(components=(first, _C2))
    result = profile_likelihood(
        fit_spectrum(FitRequest(model=model, data=fit.request.data)), names=(C1,)
    )
    row = result.parameters[0]
    assert row.intervals == ()
    edge = "lower" if side == "min" else "upper"
    assert row.open_intervals == tuple(
        OpenInterval.model_validate({"level": level, edge: bound, "at_bound": True})
        for level in GATE_LEVELS
    )
    assert "profile_not_closed" in result.verdict.reasons


def test_profile_not_closed_when_flat() -> None:
    fit = _constants_fit()
    result = profile_likelihood(
        fit,
        names=(C1,),
        max_steps=5,
    )
    c1 = _row(result, C1)
    assert c1.sigma == NoSigma(reason="profile_not_closed")
    assert c1.intervals == ()
    assert "profile_not_closed" in result.verdict.reasons
    diagnostics = _t1(result)
    assert diagnostics.max_threshold == CHI2_1_95
    (trace,) = diagnostics.traces
    assert max(trace.delta_chi2) < 1e-6
    assert diagnostics.n_refits == 2 * 5
    assert _row(result, C2).sigma == NoSigma(reason="not_estimated")


def test_bound_hit_truncates_and_flags() -> None:
    fit, lower, se = _bounded_constant(below_sigma=0.3)
    result = profile_likelihood(fit)
    row = _row(result, BG)
    assert row.sigma == NoSigma(reason="at_bound")
    assert len(row.intervals) == 2
    for interval, z in zip(row.intervals, _Z, strict=True):
        assert interval.lower == lower
        assert interval.lower_at_bound
        assert not interval.upper_at_bound
        assert interval.upper == pytest.approx(row.estimate + z * se, rel=1e-6)
    assert "parameter_at_bound" in result.verdict.reasons
    for interval in row.intervals:
        derived = {p.name: p for p in as_interval_estimate(result, interval.level).parameters}[BG]
        assert derived.sigma is None
        assert (derived.lower, derived.upper) == (interval.lower, interval.upper)
        assert derived.lower_at_bound


def test_bound_beyond_the_edge_does_not_truncate() -> None:
    fit, lower, se = _bounded_constant(below_sigma=6.0)
    row = _row(profile_likelihood(fit), BG)
    assert isinstance(row.sigma, Sigma)
    assert row.sigma.value == pytest.approx(se, rel=1e-6)
    assert all(not i.lower_at_bound for i in row.intervals)
    assert row.intervals[1].lower > lower


def test_profile_uses_the_given_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    fit, _ = _line_fit()
    spy = _Spy()

    def refuse() -> None:
        pytest.fail("the default engine must not be built when an engine is given")

    monkeypatch.setattr("spectrafit.assess.profile.default_engine", refuse)
    profile_likelihood(fit, engine=spy)
    assert spy.solves > 0


def test_cost_matches_n_refits() -> None:
    fit, _ = _line_fit()
    spy = _Spy()
    result = profile_likelihood(fit, engine=spy, max_steps=3)
    diagnostics = _t1(result)
    assert diagnostics.n_refits == spy.solves
    assert diagnostics.n_refits <= 2 * (3 + 6) * 2
    one = _Spy()
    only = profile_likelihood(fit, engine=one, names=(SLOPE,))
    assert _t1(only).n_refits == one.solves
    assert one.solves < spy.solves + 2 * 2 * 40


def test_names_selects_parameters_and_unknown_name_raises() -> None:
    fit, _ = _line_fit()
    only = profile_likelihood(fit, names=(SLOPE,))
    assert [t.name for t in _t1(only).traces] == [SLOPE]
    assert isinstance(_row(only, SLOPE).sigma, Sigma)
    assert _row(only, INTERCEPT).sigma == NoSigma(reason="not_estimated")
    with pytest.raises(UncertaintyError, match="no parameter"):
        profile_likelihood(fit, names=("nope",))
    with pytest.raises(UncertaintyError, match="max_steps"):
        profile_likelihood(fit, max_steps=0)


def test_a_fixed_parameter_is_not_profiled_and_naming_it_raises() -> None:
    fixed = LinearBackground(
        id="bg", slope=ParameterSpec(value=2.0, vary=False), intercept=ParameterSpec(value=0.0)
    )
    data = FitData(
        x=tuple(X),
        y=tuple(2.0 * X + 1.0 + np.cos(X)),
        sigma=tuple(np.full(X.size, 1.0)),
        axis_unit="1",
        value_unit="1",
    )
    fit = fit_spectrum(FitRequest(model=FitModel(components=(fixed,)), data=data))
    result = profile_likelihood(fit)
    assert _row(result, SLOPE).sigma == NoSigma(reason="fixed")
    assert [t.name for t in _t1(result).traces] == [INTERCEPT]
    with pytest.raises(UncertaintyError, match="fixed"):
        profile_likelihood(fit, names=(SLOPE,))


def test_no_sigma_scales_by_s2() -> None:
    rng = np.random.default_rng(11)
    y = 2.0 * X + 1.0 + rng.normal(0.0, 0.7, X.size)
    data = FitData(x=tuple(X), y=tuple(y), axis_unit="1", value_unit="1")
    fit = fit_spectrum(FitRequest(model=FitModel(components=(_LINE,)), data=data))
    result = profile_likelihood(fit)
    t0 = fit.uncertainty.parameters[0].sigma
    assert isinstance(t0, Sigma)
    sigma = _row(result, SLOPE).sigma
    assert isinstance(sigma, Sigma)
    assert sigma.value == pytest.approx(t0.value, rel=1e-6)


def test_no_degrees_of_freedom_without_sigma_is_typed_not_an_error() -> None:
    data = FitData(x=(0.0, 1.0), y=(1.0, 3.0), axis_unit="1", value_unit="1")
    request = FitRequest(model=FitModel(components=(_LINE,)), data=data)
    fit = result_at(request, {SLOPE: 2.0, INTERCEPT: 1.0})
    result = profile_likelihood(fit, engine=_Spy())
    assert {p.sigma for p in result.parameters} == {NoSigma(reason="no_dof")}
    assert "profile_not_closed" in result.verdict.reasons
    assert _t1(result).n_refits == 0


def test_a_zero_residual_without_sigma_is_zero_sigma() -> None:
    data = FitData(x=tuple(X), y=tuple(2.0 * X + 1.0), axis_unit="1", value_unit="1")
    fit = fit_spectrum(FitRequest(model=FitModel(components=(_LINE,)), data=data))
    result = profile_likelihood(fit)
    assert {p.sigma for p in result.parameters} == {NoSigma(reason="zero_sigma")}
    assert "profile_not_closed" in result.verdict.reasons


def test_profile_result_round_trips_through_json_and_the_store(tmp_path: Path) -> None:
    fit, _ = _line_fit()
    result = profile_likelihood(fit)
    assert UncertaintyResult.model_validate_json(result.model_dump_json()) == result

    operation = OperationRef(name="fit_spectrum", digest="sha256:" + "0" * 64)
    base = modelled_result(
        fit, parents=("sha256:" + "1" * 64,), operation=operation, parent_conditions=((),)
    )
    document = ModelledResult.model_validate(
        {**base.model_dump(), "uncertainty": (fit.uncertainty, result)}
    )
    store = ObjectStore(root=tmp_path)
    stored = store.get(ModelledResult, store.put(document), REGISTRY)
    assert stored.document.uncertainty == (fit.uncertainty, result)
    assert isinstance(stored.document.uncertainty[0].covariance, Covariance)


def test_profile_exports_to_datatree() -> None:
    fit, _ = _line_fit()
    result = profile_likelihood(fit)
    tree = to_datatree(result)
    assert tree.attrs["method"] == "t1_profile_likelihood"
    node = tree["uncertainty_diagnostics"].dataset
    assert int(node.attrs["n_refits"]) == _t1(result).n_refits
    assert "trace_delta_chi2" in node


def test_the_trace_ascends_and_holds_the_estimate_at_rise_zero() -> None:
    fit, _ = _line_fit()
    for trace in _t1(profile_likelihood(fit)).traces:
        estimate = {p.name: p.estimate for p in profile_likelihood(fit).parameters}[trace.name]
        assert list(trace.values) == sorted(set(trace.values))
        assert trace.delta_chi2[trace.values.index(estimate)] == 0.0
        assert min(trace.delta_chi2) == 0.0


def test_an_interval_edge_is_the_interpolated_root_not_a_grid_point() -> None:
    fit, sd = _line_fit()
    row = _row(profile_likelihood(fit), SLOPE)
    z = _Z[1]
    assert row.intervals[1].upper == pytest.approx(row.estimate + z * sd[0], rel=1e-7)


def _small_scaled_fit(n: int) -> FitResult:
    """Fit a straight line to ``n`` noisy points without sigma, so ``dof = n - 2``.

    Args:
        n (int): Number of points.

    Returns:
        FitResult: The fit, scaled by ``s2 = RSS / dof``.
    """
    x = np.arange(float(n))
    rng = np.random.default_rng(17)
    y = 2.0 * x + 1.0 + rng.normal(0.0, 0.6, n)
    return fit_spectrum(
        FitRequest(
            model=FitModel(components=(_LINE,)),
            data=FitData(x=tuple(x), y=tuple(y), axis_unit="1", value_unit="1"),
        )
    )


@pytest.mark.parametrize("n", [3, 5, 8])
def test_scaled_profile_intervals_sit_at_the_student_t_thresholds(n: int) -> None:
    """Without sigma the stored intervals are ``estimate -+ t_dof * sigma``, sigma the T0 one."""
    fit = _small_scaled_fit(n)
    dof = n - 2
    result = profile_likelihood(fit)
    diagnostics = _t1(result)
    assert (diagnostics.scaling, diagnostics.quantile, diagnostics.dof) == (
        "scaled",
        "student_t",
        dof,
    )
    assert diagnostics.max_threshold >= interval_threshold(GATE_LEVELS[1], "student_t", dof)
    for t0_row in fit.uncertainty.parameters:
        row = _row(result, t0_row.name)
        assert isinstance(t0_row.sigma, Sigma)
        assert isinstance(row.sigma, Sigma)
        assert row.sigma.value == pytest.approx(t0_row.sigma.value, rel=1e-6)
        assert len(row.intervals) == 2
        for interval in row.intervals:
            half = coverage_quantile(interval.level, "student_t", dof) * t0_row.sigma.value
            assert interval.upper - row.estimate == pytest.approx(half, rel=1e-6)
            assert row.estimate - interval.lower == pytest.approx(half, rel=1e-6)


def test_a_refit_that_stopped_off_its_optimum_is_failed_not_trusted() -> None:
    """The engine says success, but the stationarity check of the endpoint does not pass.

    The refits of ``_Drifting`` end 0.5 (one intercept standard error and more) off the optimum with
    the objective recomputed there. Trusting the flag shrinks the interval without a word; the
    profile must count each such refit as failed, flag it, and not close.
    """
    fit, _ = _line_fit()
    result = profile_likelihood(fit, engine=_Drifting(shift=0.5), names=(SLOPE,))
    diagnostics = _t1(result)
    assert diagnostics.n_refits > 0
    assert diagnostics.n_failed_refits == diagnostics.n_refits
    assert "profile_refit_failed" in result.verdict.reasons
    assert "profile_not_closed" in result.verdict.reasons
    assert result.verdict.status == "warning"
    row = _row(result, SLOPE)
    assert row.sigma == NoSigma(reason="profile_not_closed")
    assert row.intervals == ()


class _Refusing(_Spy):
    """An engine that wraps spectrafit-core and refuses refits with one message.

    It refuses every refit, or with ``zero`` given those whose held height is 0 (True) or is not 0
    (False). The endpoint stays the one of the engine.
    """

    def __init__(self, message: str, *, zero: bool | None = None) -> None:
        super().__init__()
        self.message = message
        self.zero = zero

    @override
    def solve(self, request: FitRequest) -> EngineOutcome:
        outcome = super().solve(request)
        if self.zero is not None:
            peak = request.model.components[0]
            assert isinstance(peak, GaussianPeak)
            if (peak.amplitude.value == 0.0) is not self.zero:
                return outcome
        return outcome.model_copy(update={"success": False, "message": self.message})


def _fit_of(component: Component, x: np.ndarray, curve: np.ndarray, seed: int) -> FitResult:
    y = curve + np.random.default_rng(seed).standard_normal(x.size)
    data = FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=(1.0,) * x.size,
        axis_unit="eV",
        value_unit="1",
    )
    return fit_spectrum(FitRequest(model=FitModel(components=(component,)), data=data))


def _with_values(shape: type[Component], cells: Mapping[str, float]) -> Component:
    return shape.model_validate({"id": "k"} | {n: {"value": v} for n, v in cells.items()})


def _name(fit: FitResult, parameter: str) -> str:
    return qualified(fit.request.model.components[0], parameter)


def _weak_peak() -> FitResult:
    x = np.linspace(0.0, 60.0, 121)
    peak = GaussianPeak(
        id="p",
        amplitude=ParameterSpec(value=3.0, min=0.0),
        center=ParameterSpec(value=30.0),
        sigma=ParameterSpec(value=1.0, min=0.3, max=3.0),
    )
    return _fit_of(peak, x, 1.6 * np.exp(-0.5 * (x - 30.0) ** 2), 13)


@pytest.mark.parametrize("message", ["flat_region (no free parameter)", "max_iterations"])
def test_a_refused_refit_of_a_slope_is_never_used(message: str) -> None:
    fit, _ = _line_fit()
    result = profile_likelihood(fit, engine=_Refusing(message), names=(SLOPE,))
    diagnostics = _t1(result)
    assert diagnostics.n_failed_refits == diagnostics.n_refits > 0
    assert "profile_refit_failed" in result.verdict.reasons
    assert _row(result, SLOPE).intervals == ()


@pytest.mark.parametrize(
    ("message", "zero", "kept"),
    [
        ("flat_region (no free parameter)", True, True),
        ("degenerate_fit (peak amplitude collapsed)", True, False),
        ("max_iterations", True, False),
        ("flat_region (no free parameter)", False, False),
    ],
)
def test_only_a_flat_refit_with_the_height_at_0_is_used(
    message: str, *, zero: bool, kept: bool
) -> None:
    engine = _Refusing(message, zero=zero)
    fit = _weak_peak()
    height = _name(fit, "amplitude")
    result = profile_likelihood(fit, engine=engine, names=(height,))
    limits = {round(i.level, 2) for i in _row(result, height).intervals}
    assert (0.95 in limits) is kept
    if not kept:
        assert {"profile_not_closed", "profile_refit_failed"} <= set(result.verdict.reasons)


def test_the_height_of_a_weak_peak_keeps_its_lower_limit_above_the_bound_0() -> None:
    """With the height at 0 no other parameter matters; that point closes the bracket.

    The limit is compared with the profile that NumPy finds on a grid of all centres and widths.
    """
    fit = _weak_peak()
    x, y = np.asarray(fit.request.data.x), np.asarray(fit.request.data.y)
    height = _name(fit, "amplitude")
    row = _row(profile_likelihood(fit, names=(height,)), height)
    limits = {round(i.level, 2): i.lower for i in row.intervals}
    assert 0.95 in limits, "the lower limit is lost"
    lower = limits[0.95]
    assert 0.0 < lower < row.estimate
    centers, widths = np.meshgrid(np.arange(26.0, 34.0, 0.02), np.arange(0.3, 3.0, 0.02))
    shapes = np.exp(-0.5 * ((x[:, None] - centers.ravel()) / widths.ravel()) ** 2)
    rise = np.min(np.sum((y[:, None] - lower * shapes) ** 2, axis=0)) - fit.outcome.rss
    assert rise == pytest.approx(CHI2_1_95, abs=0.02)


def _weak_rate() -> FitResult:
    x = np.linspace(0.2, 10.0, 30)
    rise = SaturatingExponential(
        id="k",
        amplitude=ParameterSpec(value=2.0, min=0.0),
        rate=ParameterSpec(value=0.6, min=0.0),
    )
    return _fit_of(rise, x, 2.0 * (1.0 - np.exp(-0.5 * x)), 2)


def _weak_decay() -> FitResult:
    x = np.linspace(0.2, 10.0, 30)
    decay = KwwDecay(
        id="k",
        amplitude=ParameterSpec(value=2.0, min=0.0),
        tau=ParameterSpec(value=2.0, min=1e-3),
        beta=ParameterSpec(value=1.0, min=0.3, max=2.0),
    )
    return _fit_of(decay, x, 2.0 * np.exp(-x / 2.0), 3)


def _narrow_peak() -> FitResult:
    x = np.linspace(0.0, 30.0, 31)
    peak = GaussianPeak(
        id="k",
        amplitude=ParameterSpec(value=2.0, min=0.0),
        center=ParameterSpec(value=15.0),
        sigma=ParameterSpec(value=0.5, min=0.1, max=3.0),
    )
    return _fit_of(peak, x, 2.0 * np.exp(-0.5 * ((x - 15.0) / 0.5) ** 2), 289)


def _weak_fano() -> FitResult:
    x = np.linspace(0.0, 30.0, 61)
    e = x - 15.0
    fano = FanoResonance(
        id="k",
        amplitude=ParameterSpec(value=0.5, min=0.0),
        center=ParameterSpec(value=15.0),
        gamma=ParameterSpec(value=1.0, min=0.3, max=3.0),
        q=ParameterSpec(value=2.0),
    )
    return _fit_of(fano, x, 0.5 * (2.0 + e) ** 2 / (1.0 + e**2), 3)


@pytest.mark.parametrize(
    ("fitted", "name"),
    [
        (_weak_rate, "rate"),
        (_weak_decay, "tau"),
        (_narrow_peak, "center"),
        (_weak_fano, "amplitude"),
    ],
    ids=["rate", "decay time", "position", "scale of a Fano line"],
)
def test_what_is_no_height_stays_open_where_the_model_is_flat(
    fitted: Callable[[], FitResult], name: str
) -> None:
    """The value at a flat point is no bracket for these: the limit would be wrong, unmarked."""
    fit = fitted()
    profiled = _name(fit, name)
    result = profile_likelihood(fit, names=(profiled,))
    row = _row(result, profiled)
    assert 0.95 not in {round(i.level, 2) for i in row.intervals}
    assert all(i.lower is None for i in row.open_intervals)
    assert {"profile_not_closed", "profile_refit_failed"} <= set(result.verdict.reasons)


@pytest.mark.parametrize("shape", TRUE_HEIGHTS, ids=lambda shape: shape.__name__)
def test_a_true_height_limits_the_curve_of_its_component(
    shape: type[Component],
) -> None:
    """Only then does the curve go to 0 with the height, so that the value at 0 is a bracket.

    Drawn values miss a negative whole ``m`` of Pearson VII and ``beta`` with a negative ``tau``,
    which the formulas do not allow and for which the curve grows.
    """
    rng = np.random.default_rng(1)
    x = np.linspace(0.05, 20.0, 41)
    data = FitData(
        x=tuple(x.tolist()), y=(0.0,) * x.size, sigma=None, axis_unit="eV", value_unit="1"
    )
    assert shape.AMPLITUDE is not None
    others = shape.SHAPE
    largest = 0.0
    for _ in range(150):
        size = 10.0 ** rng.uniform(-2.0, 2.0, len(others)) * rng.choice((-1.0, 1.0), len(others))
        cells = dict(zip(others, size.tolist(), strict=True)) | {shape.AMPLITUDE: 1.0}
        component = _with_values(shape, cells)
        values = {qualified(component, n): v for n, v in cells.items()}
        curve = CoreEngine().evaluate(FitModel(components=(component,)), data, values)
        finite = curve[np.isfinite(curve)]
        largest = max(largest, float(np.max(np.abs(finite), initial=0.0)))
    assert 0.0 < largest <= 2.0 + 1e-9


def test_a_refit_within_the_stationarity_tolerance_is_accepted() -> None:
    """A drift far below ``tau`` still passes: the check is not stricter than the fit's own."""
    fit, sd = _line_fit()
    result = profile_likelihood(fit, engine=_Drifting(shift=1e-9), names=(SLOPE,))
    assert _t1(result).n_failed_refits == 0
    assert "profile_refit_failed" not in result.verdict.reasons
    sigma = _row(result, SLOPE).sigma
    assert isinstance(sigma, Sigma)
    assert sigma.value == pytest.approx(sd[0], rel=1e-5)


def test_the_rise_of_a_refit_is_the_recomputed_chi2_not_the_engine_number() -> None:
    """The engine's ``rss`` is not trusted for the rise of a refit.

    ``_Inflating`` reports ``rss`` 1.5 times the objective at every refit endpoint. Taking that
    number as the rise closes the profile at the first step and shrinks sigma to about 3e-4; the
    rise must come from the chi2 recomputed at the endpoint, which gives the honest sigma.
    """
    fit, sd = _line_fit()
    result = profile_likelihood(fit, engine=_Inflating(factor=1.5), names=(SLOPE,))
    sigma = _row(result, SLOPE).sigma
    assert isinstance(sigma, Sigma)
    assert sigma.value == pytest.approx(sd[0], rel=1e-5)


def test_the_optimum_of_a_profile_is_the_recomputed_chi2_not_the_engine_number() -> None:
    """The reference ``rss_hat`` of the profile is the fit's recomputed chi2.

    The fit and every refit run on ``_Inflating``: the engine number at the optimum is 1.5 times
    the objective, and a rise measured from it is 1.5 times too large.
    """
    rng = np.random.default_rng(3)
    y = 2.0 * X + 1.0 + rng.normal(0.0, SIGMA, X.size)
    data = FitData(
        x=tuple(X), y=tuple(y), sigma=tuple(np.full(X.size, SIGMA)), axis_unit="1", value_unit="1"
    )
    request = FitRequest(model=FitModel(components=(_LINE,)), data=data)
    engine = _Inflating(factor=1.5)
    fit = fit_spectrum(request, engine=engine)
    _, sd = _line_fit()
    result = profile_likelihood(fit, engine=engine, names=(SLOPE, INTERCEPT))
    for name, expected in ((SLOPE, sd[0]), (INTERCEPT, sd[1])):
        sigma = _row(result, name).sigma
        assert isinstance(sigma, Sigma)
        assert sigma.value == pytest.approx(expected, rel=1e-5)


def test_a_99_percent_request_beyond_the_profile_reach_is_refused_not_shrunk() -> None:
    """A level above the rise the profile reached gets no interval.

    ``ConstantBackground`` in ``[0, 1e6]``, four points about 50 with sigma 1 (true sigma 0.5). T0
    gives the 99 % half-width ``2.5758 * 0.5 = 1.288``; the profile walks to the 95 % threshold,
    so a 99 % request is refused instead of returning the narrower interpolated edge (about 1.10).
    """
    model = FitModel(
        components=(ConstantBackground(id="bg", c=ParameterSpec(value=45.0, min=0.0, max=1e6)),)
    )
    data = FitData(
        x=(0.0, 1.0, 2.0, 3.0),
        y=(49.5, 50.5, 50.2, 49.8),
        sigma=(1.0,) * 4,
        axis_unit="1",
        value_unit="1",
    )
    result = fit_spectrum(FitRequest(model=model, data=data))
    (row,) = as_interval_estimate(result.uncertainty, 0.99).parameters
    assert row.upper is not None
    assert row.lower is not None
    assert (row.upper - row.lower) / 2.0 == pytest.approx(1.288, abs=0.02)
    with pytest.raises(UncertaintyError, match="larger threshold"):
        as_interval_estimate(profile_likelihood(result), 0.99)
