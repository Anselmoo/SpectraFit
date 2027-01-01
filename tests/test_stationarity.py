"""The SpectraFit 2 stationarity check.

An endpoint stopped after 2 iterations is flagged and the converged endpoint of the same case
passes; the check evaluates only the model; a parameter at an active bound is differenced inside the
box; the report block shows value, tolerance and pass/fail. The reference values in
`tests/golden/stationarity_reference.json` were computed by an independent numpy reference
implementation of the projected Gauss-Newton check from the closed-form Jacobian of the model. It
has no amplitude exclusion, so those cases are compared with the exclusion off and the deviation is
tested on its own.
"""

import subprocess
import sys
import warnings
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict
from tests.goodness import chi2_of

from spectrafit.fitting import fit_spectrum
from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting.batch import BatchItem, run_batch
from spectrafit.fitting.difference_steps import AT_BOUND_REL, H_CENTRAL, H_ONE_SIDED
from spectrafit.fitting.engine import Engine, Vector
from spectrafit.fitting.linearisation import TAU_DEFAULT, _linearise
from spectrafit.fitting.stationarity import (
    METHOD_ID,
    _check,
    check_stationarity,
    format_stationarity,
    held_names,
    stationarity_warning,
)
from spectrafit.fitting.types import (
    ActiveBound,
    EngineInfo,
    EngineOutcome,
    FitData,
    FitRequest,
    FitResult,
    FitSettings,
    StationarityCheck,
    TrfSettings,
)
from spectrafit.model.components import (
    FitModel,
    GaussianPeak,
    LinearBackground,
    LorentzianPeak,
    ParameterSpec,
    component_by_id,
    component_parameters,
    free_parameter_names,
    parameter_specs,
    qualified,
)
from spectrafit.report.build import build_report
from spectrafit.synthetic.gate_cases import CaseName, case_request

GOLDEN = Path(__file__).parent / "golden" / "stationarity_reference.json"
REL = 1e-6

type Evaluate = Callable[[Mapping[str, float]], Vector]


# ----------------------------------------------------------------------------- golden fixture


class _Param(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    value: float
    min: float | None
    max: float | None


class _Component(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: str
    id: str
    params: dict[str, _Param]


class _Problem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: str
    x: tuple[float, ...]
    y: tuple[float, ...]
    sigma: tuple[float, ...]
    noise_seed: int
    noise: str
    theta_true: dict[str, float]
    components: tuple[_Component, ...]


class _Case(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str
    problem: str
    theta: dict[str, float]
    weighted: bool
    origin: str
    rules_coincide: bool
    predicted_decrease: float
    gn_rel: float
    rtol: float
    active: dict[str, str]
    held: tuple[str, ...]
    kinds: dict[str, str]


class _Golden(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    description: str
    model: str
    environment: dict[str, str]
    problems: tuple[_Problem, ...]
    cases: tuple[_Case, ...]


def _golden() -> _Golden:
    """Load the frozen reference.

    Returns:
        _Golden: The fixture.
    """
    return _Golden.model_validate_json(GOLDEN.read_text(encoding="utf-8"))


GOLD = _golden()
PROBLEMS = {p.name: p for p in GOLD.problems}
CASES = {c.id: c for c in GOLD.cases}


def _spec(param: _Param) -> ParameterSpec:
    """Return the spec of a golden parameter.

    Args:
        param (_Param): Golden parameter.

    Returns:
        ParameterSpec: Start value and bounds.
    """
    return ParameterSpec(value=param.value, min=param.min, max=param.max)


def _component(c: _Component) -> GaussianPeak | LinearBackground:
    """Return the SF2 component of a golden component.

    Args:
        c (_Component): Golden component.

    Returns:
        GaussianPeak | LinearBackground: The component.
    """
    if c.kind == "linear":
        return LinearBackground(
            id=c.id, slope=_spec(c.params["slope"]), intercept=_spec(c.params["intercept"])
        )
    return GaussianPeak(
        id=c.id,
        amplitude=_spec(c.params["amplitude"]),
        center=_spec(c.params["center"]),
        sigma=_spec(c.params["sigma"]),
    )


def _model(problem: _Problem) -> FitModel:
    """Return the SF2 model of a golden problem.

    Args:
        problem (_Problem): Golden problem.

    Returns:
        FitModel: Components in golden order.
    """
    return FitModel(components=tuple(_component(c) for c in problem.components))


def _closure(model: FitModel, x: Vector) -> Evaluate:
    """Return a numpy model closure: linear background plus Gaussians, in component order.

    The arithmetic follows the reference generator's order so the values agree to round-off.

    Args:
        model (FitModel): The model.
        x (Vector): Abscissa.

    Returns:
        Evaluate: The closure.
    """

    def evaluate(v: Mapping[str, float]) -> Vector:
        f = np.zeros_like(x)
        for c in model.components:
            if isinstance(c, LinearBackground):
                f = f + (v[f"{c.id}.intercept"] + v[f"{c.id}.slope"] * x)
            else:
                a, m, s = v[f"{c.id}.amplitude"], v[f"{c.id}.center"], v[f"{c.id}.sigma"]
                f = f + a * np.exp(-0.5 * ((x - m) / s) ** 2)
        return f

    return evaluate


def _data(problem: _Problem, *, weighted: bool) -> FitData:
    """Return the data of a golden problem.

    Args:
        problem (_Problem): Golden problem.
        weighted (bool): Attach sigma.

    Returns:
        FitData: x, y and optional sigma.
    """
    return FitData(
        x=problem.x,
        y=problem.y,
        sigma=problem.sigma if weighted else None,
        axis_unit="1",
        value_unit="1",
    )


def _run(case: _Case, *, exclude: bool = True) -> StationarityCheck:
    """Run the check on a golden case.

    Args:
        case (_Case): Golden case.
        exclude (bool): Apply the amplitude-bound exclusion.

    Returns:
        StationarityCheck: The check.
    """
    problem = PROBLEMS[case.problem]
    model = _model(problem)
    evaluate = _closure(model, np.asarray(problem.x))
    data = _data(problem, weighted=case.weighted)
    return _check(evaluate, model, data, case.theta, tau=TAU_DEFAULT, exclude=exclude)


def _close(actual: float, expected: float, *, floor: float = 0.0, rel: float = REL) -> bool:
    """Return whether two values agree to ``rel`` relative, or below an absolute floor.

    Args:
        actual (float): Value.
        expected (float): Reference.
        floor (float): Absolute agreement accepted where the reference is below it.
        rel (float): Relative agreement.

    Returns:
        bool: Agreement.
    """
    return abs(actual - expected) <= max(rel * abs(expected), floor)


_KINDS = {"central": "central", "onesided-lower": "one_sided_lower"}
_KINDS |= {"onesided-upper": "one_sided_upper"}


# ----------------------------------------------------------------------------- golden oracle


@pytest.mark.parametrize("case_id", [c.id for c in GOLD.cases if c.rules_coincide])
def test_golden_reference_where_rules_coincide(case_id: str) -> None:
    case = CASES[case_id]
    check = _run(case)
    assert _close(check.predicted_decrease, case.predicted_decrease)
    assert _close(check.gn_rel, case.gn_rel)
    assert {a.name: a.side for a in check.active} == case.active
    assert set(check.held) == set(case.held)
    assert check.excluded == ()
    assert {r.name: r.kind for r in check.rules} == {k: _KINDS[v] for k, v in case.kinds.items()}
    assert check.decrease_kind == ("delta_chi2" if case.weighted else "delta_chi2_scaled")


@pytest.mark.parametrize("case_id", [c.id for c in GOLD.cases if not c.rules_coincide])
def test_golden_reference_without_exclusion(case_id: str) -> None:
    """The amplitude exclusion deviates from the reference; with the exclusion off the two agree.

    A shape column of an absent peak is as small as its amplitude, while the difference rounds
    with the whole curve. ``rtol`` of the golden states that rounding before any comparison; from
    amplitude 1e-8 down it exceeds the column, so there no value can be compared, only the sets.
    """
    case = CASES[case_id]
    check = _run(case, exclude=False)
    if case.rtol < 1.0:
        assert _close(check.predicted_decrease, case.predicted_decrease, rel=case.rtol)
        assert _close(check.gn_rel, case.gn_rel, rel=case.rtol)
    assert {a.name: a.side for a in check.active} == case.active
    assert set(check.held) == set(case.held)


def test_exclusion_at_amplitude_exactly_zero_changes_nothing_but_the_rules() -> None:
    """Excluding exactly-zero shape columns (amplitude exactly 0) leaves the decrease as is.

    Only the rules and the excluded set differ from the reference.
    """
    case = CASES["amplitude_and_sigma_at_lower_bound"]
    on, off = _run(case), _run(case, exclude=False)
    assert on.excluded == ("g2.center", "g2.sigma")
    assert off.excluded == ()
    assert {r.name: r.kind for r in on.rules}["g2.center"] == "excluded"
    assert {r.name: r.step for r in on.rules}["g2.sigma"] == 0.0
    assert {r.name: r.kind for r in off.rules}["g2.sigma"] == "central"
    assert _close(on.predicted_decrease, case.predicted_decrease)
    assert not on.passed


@pytest.mark.parametrize("case_id", ["ladder_1e-10", "ladder_1e-06", "ladder_1e-02"])
def test_exclusion_deviates_from_the_reference_at_a_small_amplitude(case_id: str) -> None:
    """With a small non-zero amplitude the reference's 0.16-0.29 drops below tau."""
    case = CASES[case_id]
    on = _run(case)
    assert case.predicted_decrease > 0.1
    assert on.predicted_decrease < 1e-4


LADDER = [c.id for c in GOLD.cases if c.id.startswith("ladder_")]


@pytest.mark.parametrize("case_id", LADDER)
def test_near_absent_amplitude_ladder_with_exclusion_passes(case_id: str) -> None:
    check = _run(CASES[case_id])
    assert check.excluded == ("g3.center", "g3.sigma")
    assert check.held == ("g3.amplitude",)
    assert check.passed
    assert stationarity_warning(check) is None


@pytest.mark.parametrize("case_id", LADDER)
def test_near_absent_amplitude_ladder_without_exclusion_false_positive(case_id: str) -> None:
    """The report's false positive: shape columns of an absent peak predict a decrease.

    Column scaling by max(|θ|, 1e-3) hides it while the shape columns fall below lstsq's
    rcond, here at amplitude 1e-12. From 1e-10 up the reference has it (0.24 to 0.29); from 1e-6
    up the columns stand above rounding (``rtol`` below 1) and the check has it too.
    """
    case = CASES[case_id]
    check = _run(case, exclude=False)
    hidden = case.theta["g3.amplitude"] <= 1e-12
    assert (case.predicted_decrease > 0.1) is not hidden
    if hidden:
        assert check.passed
    elif case.rtol < 1.0:
        assert not check.passed
        assert check.predicted_decrease > 0.1
        assert check.realised_decrease < check.predicted_decrease * 1e-3


# ----------------------------------------------------------------------------- acceptance


def _core_case() -> tuple[FitModel, FitData]:
    """The unbounded two-Gaussian case with a start far enough that 2 iterations stop short.

    Returns:
        tuple[FitModel, FitData]: Start model and the golden two-peak data with sigma.
    """
    problem = PROBLEMS["two_peaks"]
    p = ParameterSpec
    model = FitModel(
        components=(
            LinearBackground(id="bg", slope=p(value=0.0), intercept=p(value=0.0)),
            GaussianPeak(
                id="g1", amplitude=p(value=20.0), center=p(value=32.0), sigma=p(value=9.0)
            ),
            GaussianPeak(
                id="g2", amplitude=p(value=20.0), center=p(value=63.0), sigma=p(value=2.5)
            ),
        )
    )
    return model, _data(problem, weighted=True)


def _core_endpoint(max_iterations: int) -> tuple[StationarityCheck, bool]:
    """Fit with spectrafit-core and check the endpoint.

    Args:
        max_iterations (int): Core's iteration budget.

    Returns:
        tuple[StationarityCheck, bool]: The check and core's own success flag.
    """
    model, data = _core_case()
    engine = CoreEngine()
    outcome = engine.solve(
        FitRequest(model=model, data=data, settings=TrfSettings(iteration_limit=max_iterations))
    )
    values = {p.name: p.value for p in outcome.parameters}

    def evaluate(v: Mapping[str, float]) -> Vector:
        return engine.evaluate(model, data, v)

    return check_stationarity(evaluate, model, data, values), outcome.success


def test_core_endpoint_stopped_after_two_iterations_is_flagged() -> None:
    check, _ = _core_endpoint(2)
    assert not check.passed
    assert check.predicted_decrease > 1e3
    warning = stationarity_warning(check)
    assert warning is not None
    assert warning.predicted_decrease == check.predicted_decrease
    assert warning.realised_decrease == check.realised_decrease
    lines = format_stationarity(check)
    assert "FAIL" in lines[0]
    assert "(tolerance 1.0e-03)" in lines[1]


class _ClaimsSuccess:
    """Core's endpoint, relabelled as a success (a stub)."""

    def __init__(self) -> None:
        self._inner = CoreEngine()

    @property
    def info(self) -> EngineInfo:
        """Name the wrapped engine.

        Returns:
            EngineInfo: The identity of `CoreEngine`.
        """
        return self._inner.info

    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        """Evaluate with core.

        Args:
            model (FitModel): The model.
            data (FitData): The abscissa.
            values (Mapping[str, float]): Every parameter.

        Returns:
            Vector: The model at ``data.x``.
        """
        return self._inner.evaluate(model, data, values)

    def solve(self, request: FitRequest) -> EngineOutcome:
        """Solve with core, then claim success.

        Args:
            request (FitRequest): Model, data and settings.

        Returns:
            EngineOutcome: Core's endpoint with ``success=True``.
        """
        outcome = self._inner.solve(request)
        return outcome.model_copy(update={"success": True, "message": "converged_ftol"})


def _assert_flagged_everywhere(
    model: FitModel, data: FitData, settings: FitSettings, engine: Engine | None
) -> FitResult:
    """Fit once and require the check to fail in the result, the report and the batch row.

    Args:
        model (FitModel): The start model.
        data (FitData): The spectrum, with sigma.
        settings (FitSettings): The solver settings under test.
        engine (Engine | None): The engine; None is spectrafit-core.

    Returns:
        FitResult: The fit, for the caller's own assertions on the engine verdict.
    """
    result = fit_spectrum(FitRequest(model=model, data=data, settings=settings), engine=engine)
    check = result.stationarity
    assert not check.passed
    assert check.predicted_decrease > check.tau == TAU_DEFAULT
    assert "non_stationary_endpoint" in [w.kind for w in result.warnings]
    verdict, value = format_stationarity(check)[:2]
    assert "FAIL" in verdict
    assert f"{check.predicted_decrease:.3e}" in value
    assert f"{check.tau:.1e}" in value
    statistics = build_report(result, title="stationarity").statistics
    assert statistics.stationarity_passed is False
    assert statistics.predicted_decrease == check.predicted_decrease
    assert statistics.tau == check.tau
    table = run_batch((BatchItem(label="a", data=data),), model, settings=settings, engine=engine)
    row = table.rows[0]
    warning = next(w for w in result.warnings if w.kind == "non_stationary_endpoint")
    assert row.status == "warning"
    assert warning.message in (row.reason or "")
    assert ("reported no success" in (row.reason or "")) == (not result.outcome.success)
    assert table.counts().ok == 0
    return result


def test_core_success_at_a_non_stationary_point_fails_the_check() -> None:
    """A stub that claims success at the 2-iteration endpoint is flagged."""
    model, data = _core_case()
    result = _assert_flagged_everywhere(
        model, data, TrfSettings(iteration_limit=2), _ClaimsSuccess()
    )
    converged = fit_spectrum(FitRequest(model=model, data=data))
    assert result.outcome.success is True
    stopped, full = result.outcome.n_evaluations, converged.outcome.n_evaluations
    assert stopped is not None
    assert full is not None
    assert stopped < full


def test_a_loose_core_tolerance_is_flagged_in_the_result_the_report_and_the_batch_row() -> None:
    """A fit stopped by a loose core tolerance is flagged in the result, report and batch row.

    With ``TrfSettings(convergence_tolerance=1e-2)`` core stops this case at a point that the
    check flags, and the check fails in the result, the report and the batch row whatever core's
    own success flag says. That the pinned core reports success there is not shown by this one
    start; `test_core_success_at_a_loose_tolerance_fails_the_check` has it.
    """
    model, data = _core_case()
    result = _assert_flagged_everywhere(model, data, TrfSettings(convergence_tolerance=1e-2), None)
    assert result.outcome.engine.name == CoreEngine().info.name


def _started_at(model: FitModel, start: tuple[float, ...]) -> FitModel:
    """Return the model with other start values.

    Args:
        model (FitModel): The model.
        start (tuple[float, ...]): One value per parameter, in model order.

    Returns:
        FitModel: The model started there, its bounds unchanged.
    """
    values = iter(start)
    components = tuple(
        component.model_copy(
            update={
                name: spec.model_copy(update={"value": next(values)})
                for name, spec in component_parameters(component)
            }
        )
        for component in model.components
    )
    assert next(values, None) is None
    return FitModel(components=components, ties=model.ties)


GAUSSIAN_AND_LORENTZIAN = (4.951435, 86.821785, 30.886394, 4.301749, 42.989133, 49.550524, 4.604039)
"""A start of gate case G2: the constant, then amplitude, centre and width of both peaks."""

FOUR_PEAKS = (
    *(52.216937, 11.631302, 3.153735),
    *(120.610405, 41.428599, 3.194375),
    *(121.457245, 58.359145, 3.72754),
    *(77.606591, 42.618168, 4.486172),
)
"""A start of gate case G8: amplitude, centre and width of each peak."""


@pytest.mark.parametrize(
    ("case", "seed", "start"), [("G2", 196, GAUSSIAN_AND_LORENTZIAN), ("G8", 31, FOUR_PEAKS)]
)
def test_core_success_at_a_loose_tolerance_fails_the_check(
    case: CaseName, seed: int, start: tuple[float, ...]
) -> None:
    """The pinned core itself reports success at a point the check flags.

    No stub: at tolerance 1e-2 core stops these two release-gate spectra, started about 20 % off,
    with ``success=True`` where a Gauss-Newton step would still lower chi-squared by more than the
    tolerance of the check. At the default tolerance the same starts pass.
    """
    request = case_request(case, seed, "absolute")
    model = _started_at(request.model, start)
    settings = TrfSettings(convergence_tolerance=1e-2)
    result = _assert_flagged_everywhere(model, request.data, settings, None)
    assert result.outcome.engine.name == CoreEngine().info.name
    assert result.outcome.success is True
    default = fit_spectrum(FitRequest(model=model, data=request.data))
    assert default.outcome.success is True
    assert default.stationarity.passed


def test_converged_core_endpoint_of_the_same_case_passes() -> None:
    check, success = _core_endpoint(200)
    assert success
    assert check.passed
    assert check.predicted_decrease < 1e-6
    assert stationarity_warning(check) is None
    assert "PASS" in format_stationarity(check)[0]


# ----------------------------------------------------------------------------- spy / isolation


class _Recorder:
    """Records every mapping passed to a model closure."""

    def __init__(self, evaluate: Evaluate) -> None:
        self.evaluate = evaluate
        self.calls: list[dict[str, float]] = []

    def __call__(self, values: Mapping[str, float]) -> Vector:
        self.calls.append(dict(values))
        return self.evaluate(values)


def _recorded(
    case_id: str, *, weighted: bool = True
) -> tuple[StationarityCheck, _Recorder, FitModel]:
    """Run a golden case through a recording closure.

    Args:
        case_id (str): Golden case id.
        weighted (bool): Attach sigma.

    Returns:
        tuple[StationarityCheck, _Recorder, FitModel]: Check, recorder, model.
    """
    case = CASES[case_id]
    problem = PROBLEMS[case.problem]
    model = _model(problem)
    spy = _Recorder(_closure(model, np.asarray(problem.x)))
    check = check_stationarity(spy, model, _data(problem, weighted=weighted), case.theta)
    return check, spy, model


def _in_box(model: FitModel, values: Mapping[str, float]) -> bool:
    """Return whether every parameter lies inside its bounds.

    Args:
        model (FitModel): The model.
        values (Mapping[str, float]): Values.

    Returns:
        bool: Inside the box.
    """
    return all(
        (spec.min is None or values[name] >= spec.min)
        and (spec.max is None or values[name] <= spec.max)
        for name, spec in parameter_specs(model)
    )


def test_check_calls_only_evaluate_with_full_fresh_mappings() -> None:
    check, spy, model = _recorded("sigma_at_lower_bound")
    names = {name for name, _ in parameter_specs(model)}
    assert all(set(call) == names for call in spy.calls)
    central = sum(r.kind == "central" for r in check.rules)
    one_sided = sum(r.kind.startswith("one_sided") for r in check.rules)
    assert len(spy.calls) == 1 + 2 * central + one_sided + 1
    # each call got its own mapping
    assert len({id(c) for c in spy.calls}) == len(spy.calls)


def test_excluded_parameters_are_never_perturbed() -> None:
    check, spy, _ = _recorded("ladder_1e-06")
    theta = CASES["ladder_1e-06"].theta
    for name in check.excluded:
        assert {call[name] for call in spy.calls[:-1]} == {theta[name]}


def test_module_does_not_import_spectrafit_core() -> None:
    code = (
        "import sys, spectrafit.fitting.stationarity\n"
        "sys.exit(1 if 'spectrafit_core' in sys.modules else 0)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], check=False)  # noqa: S603  # fixed argv
    assert result.returncode == 0


@pytest.mark.parametrize(
    "case_id", ["sigma_at_lower_bound", "ladder_1e-02", "amplitude_and_sigma_at_lower_bound"]
)
def test_every_evaluation_at_an_active_bound_stays_in_the_box(case_id: str) -> None:
    check, spy, model = _recorded(case_id)
    assert check.active
    assert all(_in_box(model, call) for call in spy.calls)


def test_active_lower_bound_is_one_sided_with_the_sqrt_eps_step() -> None:
    check, spy, _ = _recorded("sigma_at_lower_bound")
    rule = {r.name: r for r in check.rules}["g1.sigma"]
    theta = CASES["sigma_at_lower_bound"].theta["g1.sigma"]
    assert rule.kind == "one_sided_lower"
    assert rule.step == pytest.approx(H_ONE_SIDED * max(abs(theta), 1e-3), rel=1e-12)
    moved = {call["g1.sigma"] for call in spy.calls[1:-1]} - {theta}
    assert moved == {theta + rule.step}


def _intercept_case(
    intercept: ParameterSpec, value: float
) -> tuple[FitModel, FitData, dict[str, float]]:
    """A straight line whose intercept has the given spec and endpoint value.

    Args:
        intercept (ParameterSpec): Spec of bg.intercept.
        value (float): Endpoint value of bg.intercept.

    Returns:
        tuple[FitModel, FitData, dict[str, float]]: Model, data, endpoint.
    """
    model = FitModel(
        components=(LinearBackground(id="bg", slope=ParameterSpec(value=0.0), intercept=intercept),)
    )
    x = np.arange(8.0)
    data = FitData(
        x=tuple(x),
        y=tuple(2.0 * x + 0.5 * np.sin(x)),
        sigma=tuple(np.full(8, 0.1)),
        axis_unit="1",
        value_unit="1",
    )
    return model, data, {"bg.slope": 2.0, "bg.intercept": value}


@pytest.mark.parametrize(
    ("spec", "value", "kind", "sign"),
    [
        (ParameterSpec(value=0.0, min=-100.0), -100.0 + 3e-4, "one_sided_lower", 1.0),
        (ParameterSpec(value=0.0, max=100.0), 100.0 - 3e-4, "one_sided_upper", -1.0),
    ],
    ids=["min -100-one_sided_lower", "max 100-one_sided_upper"],
)
def test_near_bound_non_active_parameter_is_one_sided_with_the_central_step(
    spec: ParameterSpec, value: float, kind: str, sign: float
) -> None:
    """Start 0: tolerance 1e-4 < distance 3e-4 < central step, eps^(1/3) of the curve's height.

    The curve is linear in the intercept, so its scale is the height, 100 or 114.
    """
    model, data, endpoint = _intercept_case(spec, value)
    spy = _Recorder(_closure(model, np.asarray(data.x)))
    check = check_stationarity(spy, model, data, endpoint)
    assert check.active == ()
    rule = {r.name: r for r in check.rules}["bg.intercept"]
    assert rule.kind == kind
    height = float(np.max(np.abs(2.0 * np.asarray(data.x) + value)))
    assert rule.step == pytest.approx(H_CENTRAL * height, rel=1e-12)
    moved = [call["bg.intercept"] for call in spy.calls[1:-1] if call["bg.intercept"] != value]
    assert moved == [value + sign * rule.step]
    assert all(_in_box(model, call) for call in spy.calls)


@pytest.mark.parametrize(
    ("value", "kind", "room"),
    [
        (1000.0 + 1e-3, "one_sided_upper", 0.005 + 1e-3),
        (1000.0 - 1e-3, "one_sided_lower", 0.005 + 1e-3),
    ],
    ids=["1000+1e-3-one_sided_upper", "1000-1e-3-one_sided_lower"],
)
def test_box_narrower_than_the_central_step_uses_the_larger_room(
    value: float, kind: str, room: float
) -> None:
    """Box [999.995, 1000.005]: tolerance 1e-6, central step 6.06e-3 leaves the box both ways."""
    model, data, endpoint = _intercept_case(
        ParameterSpec(value=1000.0, min=999.995, max=1000.005), value
    )
    spy = _Recorder(_closure(model, np.asarray(data.x)))
    check = check_stationarity(spy, model, data, endpoint)
    assert check.active == ()
    rule = {r.name: r for r in check.rules}["bg.intercept"]
    assert rule.kind == kind
    assert rule.step == pytest.approx(min(H_CENTRAL * (value + 14.0), room), rel=1e-6)
    assert all(_in_box(model, call) for call in spy.calls)


def test_active_bound_step_is_capped_by_a_tiny_box() -> None:
    """Box [1e6, 1e6 + 1e-3]: the sqrt(eps) step 1.49e-2 would cross the far bound."""
    spec = ParameterSpec(value=1e6, min=1e6, max=1e6 + 1e-3)
    model, data, endpoint = _intercept_case(spec, 1e6)
    spy = _Recorder(_closure(model, np.asarray(data.x)))
    check = check_stationarity(spy, model, data, endpoint)
    rule = {r.name: r for r in check.rules}["bg.intercept"]
    assert rule.kind == "one_sided_lower"
    assert rule.step == pytest.approx(1e-3, rel=1e-6)
    assert all(_in_box(model, call) for call in spy.calls)


# ----------------------------------------------------------------------------- parity with core


def _core_gn_rel(
    evaluate: Evaluate, model: FitModel, data: FitData, values: Mapping[str, float]
) -> float:
    """Core's cross-check measure, re-derived from its formula (unweighted, central everywhere).

    gn = ‖J_s q‖² / RSS with J by central differences h = 6.06e-6 · max(|θ|, 1e-3) divided by
    2h, columns scaled by max(|θ|, 1e-3), q = lstsq(J_s, r); no active bound in this case.

    Args:
        evaluate (Evaluate): Model.
        model (FitModel): Model.
        data (FitData): Data, no sigma.
        values (Mapping[str, float]): Endpoint.

    Returns:
        float: gn_decrease_rel.
    """
    free = free_parameter_names(model)
    theta = np.array([values[k] for k in free])
    scale = np.maximum(np.abs(theta), 1e-3)
    h = 6.06e-6 * scale
    r = np.asarray(data.y) - evaluate(values)
    cols = []
    for i, k in enumerate(free):
        up = evaluate({**values, k: theta[i] + h[i]})
        dn = evaluate({**values, k: theta[i] - h[i]})
        cols.append((up - dn) / (2.0 * h[i]))
    js = np.column_stack(cols) * scale
    step, *_ = np.linalg.lstsq(js, r, rcond=None)
    return float(np.sum((js @ step) ** 2) / float(r @ r))


@pytest.mark.parametrize("case_id", ["stall_unweighted", "perturbed_unweighted"])
def test_gn_rel_matches_cores_cross_check_formula(case_id: str) -> None:
    case = CASES[case_id]
    problem = PROBLEMS[case.problem]
    model = _model(problem)
    evaluate = _closure(model, np.asarray(problem.x))
    data = _data(problem, weighted=False)
    check = check_stationarity(evaluate, model, data, case.theta)
    assert check.active == ()
    assert check.gn_rel == pytest.approx(_core_gn_rel(evaluate, model, data, case.theta), rel=REL)


# ----------------------------------------------------------------------------- metamorphic


def _two_peak_check(
    case_id: str,
    *,
    sigma_factor: float = 1.0,
    y_factor: float = 1.0,
    order: tuple[int, ...] = (0, 1, 2),
) -> StationarityCheck:
    """Run a two-peak golden case with transformed data or component order.

    Args:
        case_id (str): Golden case.
        sigma_factor (float): Multiplies sigma.
        y_factor (float): Multiplies y, sigma, the amplitudes and the background.
        order (tuple[int, ...]): Component order.

    Returns:
        StationarityCheck: The check.
    """
    case = CASES[case_id]
    problem = PROBLEMS[case.problem]
    base = _model(problem)
    model = FitModel(components=tuple(base.components[i] for i in order))
    linear = {"bg.slope", "bg.intercept", "g1.amplitude", "g2.amplitude"}
    theta = {k: v * y_factor if k in linear else v for k, v in case.theta.items()}
    sigma = tuple(np.asarray(problem.sigma) * sigma_factor * y_factor) if case.weighted else None
    data = FitData(
        x=problem.x,
        y=tuple(np.asarray(problem.y) * y_factor),
        sigma=sigma,
        axis_unit="1",
        value_unit="1",
    )
    return check_stationarity(_closure(model, np.asarray(problem.x)), model, data, theta)


UNIT_FACTORS = st.floats(1e-3, 1e3)
"""Factors on sigma or on the unit of the values, the range of `tests/test_engine_recovery.py`."""


@settings(max_examples=100, deadline=None)
@given(c=UNIT_FACTORS)
@example(c=0.5)
@example(c=3.0)
@example(c=17.0)
def test_scaling_sigma_scales_delta_chi2_by_inverse_square(c: float) -> None:
    ref = _two_peak_check("stall_weighted")
    scaled = _two_peak_check("stall_weighted", sigma_factor=c)
    assert scaled.predicted_decrease == pytest.approx(ref.predicted_decrease / c**2, rel=1e-9)
    assert scaled.chi2 == pytest.approx(chi2_of(ref) / c**2, rel=1e-12)
    assert scaled.gn_rel == pytest.approx(ref.gn_rel, rel=1e-9)
    assert scaled.realised_decrease == pytest.approx(ref.realised_decrease / c**2, rel=1e-9)


@settings(max_examples=100, deadline=None)
@given(
    order=st.permutations([0, 1, 2]).map(tuple),
    case_id=st.sampled_from(["stall_weighted", "perturbed_unweighted"]),
    unit=UNIT_FACTORS,
)
@example(order=(2, 1, 0), case_id="stall_weighted", unit=1.0)
@example(order=(1, 0, 2), case_id="stall_weighted", unit=1.0)
@example(order=(0, 2, 1), case_id="stall_weighted", unit=1.0)
@example(order=(2, 1, 0), case_id="perturbed_unweighted", unit=1.0)
@example(order=(1, 0, 2), case_id="perturbed_unweighted", unit=1.0)
@example(order=(0, 2, 1), case_id="perturbed_unweighted", unit=1.0)
def test_permuting_components_leaves_the_check_unchanged(
    order: tuple[int, ...], case_id: str, unit: float
) -> None:
    """Equal to finite-difference round-off, in any unit of the values.

    The model sums in another order; ulp changes in f become ~eps^(2/3) relative changes of a
    column. Six orders of two endpoints are only twelve cases, so the unit varies too.

    The tolerances hold at these two endpoints, not at every endpoint: the rounding grows with the
    condition number of the scaled Jacobian, 1.7e5 at the stalled one. Of 1500 endpoints moved from
    it by up to 30 %, 20 exceeded 1e-7 or 1e-5, all with a condition number above 2.6e6, where
    eps^(2/3) = 3.7e-11 times that number passes 1e-7.
    """
    ref = _two_peak_check(case_id, y_factor=unit)
    perm = _two_peak_check(case_id, y_factor=unit, order=order)
    assert perm.predicted_decrease == pytest.approx(ref.predicted_decrease, rel=1e-7)
    # R is evaluated at the full step, which at a stall overshoots far (R ~ -5.7e10 here), so
    # the step's round-off is amplified: equal to 1e-5 relative.
    assert perm.realised_decrease == pytest.approx(ref.realised_decrease, rel=1e-5)
    assert perm.gn_rel == pytest.approx(ref.gn_rel, rel=1e-7)
    assert perm.chi2 == pytest.approx(ref.chi2, rel=1e-12)
    assert perm.dof == ref.dof
    assert {r.name: r.kind for r in perm.rules} == {r.name: r.kind for r in ref.rules}
    # the step of a height comes from the largest value of the sum, equal to its rounding
    assert {r.name: r.step for r in perm.rules} == pytest.approx(
        {r.name: r.step for r in ref.rules}, rel=1e-14, abs=0.0
    )
    assert set(perm.held) == set(ref.held)
    assert set(perm.excluded) == set(ref.excluded)
    assert set(perm.active) == set(ref.active)


@settings(max_examples=100, deadline=None)
@given(c=UNIT_FACTORS)
@example(c=0.01)
@example(c=7.0)
@example(c=1e3)
def test_scaling_y_and_sigma_leaves_delta_chi2_unchanged(c: float) -> None:
    ref = _two_peak_check("stall_weighted")
    scaled = _two_peak_check("stall_weighted", y_factor=c)
    assert scaled.predicted_decrease == pytest.approx(ref.predicted_decrease, rel=1e-7)
    assert scaled.chi2 == pytest.approx(ref.chi2, rel=1e-9)


# ----------------------------------------------------------------------------- properties


def _free_check(seed: int, spread: float, *, weighted: bool) -> StationarityCheck:
    """Check a randomly displaced endpoint of the bounded two-peak problem.

    Args:
        seed (int): Displacement seed.
        spread (float): Relative displacement size.
        weighted (bool): Attach sigma.

    Returns:
        StationarityCheck: The check.
    """
    problem = PROBLEMS["two_peaks_bounded"]
    model = _model(problem)
    rng = np.random.default_rng(seed)
    theta = {}
    for name, spec in parameter_specs(model):
        v = problem.theta_true[name] * (1.0 + spread * rng.standard_normal())
        theta[name] = max(v, spec.min) if spec.min is not None else v
    return check_stationarity(
        _closure(model, np.asarray(problem.x)), model, _data(problem, weighted=weighted), theta
    )


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 2**32 - 1), spread=st.floats(0.0, 0.3))
def test_weighted_decrease_lies_between_zero_and_chi2(seed: int, spread: float) -> None:
    check = _free_check(seed, spread, weighted=True)
    assert 0.0 <= check.predicted_decrease <= chi2_of(check) * (1.0 + 1e-12)
    assert set(check.held).isdisjoint(check.excluded)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 2**32 - 1), spread=st.floats(0.0, 0.3))
def test_scaled_decrease_lies_between_zero_and_dof(seed: int, spread: float) -> None:
    check = _free_check(seed, spread, weighted=False)
    assert 0.0 <= check.predicted_decrease <= check.dof * (1.0 + 1e-12)


@settings(max_examples=40, deadline=None)
@given(
    amplitude=st.sampled_from([0.0, 1e-9, 1e-4]),
    center=st.floats(70.0, 90.0),
    width=st.floats(1.0, 10.0),
    seed=st.integers(0, 2**16),
)
def test_held_and_excluded_are_disjoint(
    amplitude: float, center: float, width: float, seed: int
) -> None:
    """Shape parameters at their own bounds with the amplitude at 0 are excluded, never held."""
    case = CASES["ladder_1e-06"]
    problem = PROBLEMS[case.problem]
    model = _model(problem)
    rng = np.random.default_rng(seed)
    theta = dict(case.theta) | {
        "g3.amplitude": amplitude,
        "g3.center": float(rng.choice([70.0, 90.0, center])),
        "g3.sigma": float(rng.choice([1.0, 10.0, width])),
    }
    check = check_stationarity(
        _closure(model, np.asarray(problem.x)), model, _data(problem, weighted=True), theta
    )
    assert check.excluded == ("g3.center", "g3.sigma")
    assert set(check.held).isdisjoint(check.excluded)


# ----------------------------------------------------------------------------- edge cases


def _line(
    n: int = 6, *, sigma: bool = True, vary_intercept: bool = True
) -> tuple[FitModel, FitData, Evaluate]:
    """An exact straight line y = 2x + 1.

    Args:
        n (int): Points.
        sigma (bool): Attach sigma 0.5.
        vary_intercept (bool): Whether the intercept is free.

    Returns:
        tuple[FitModel, FitData, Evaluate]: Model, data, closure.
    """
    model = FitModel(
        components=(
            LinearBackground(
                id="bg",
                slope=ParameterSpec(value=0.0),
                intercept=ParameterSpec(value=1.0, vary=vary_intercept),
            ),
        )
    )
    x = np.arange(float(n))
    data = FitData(
        x=tuple(x),
        y=tuple(2.0 * x + 1.0),
        sigma=tuple(np.full(n, 0.5)) if sigma else None,
        axis_unit="1",
        value_unit="1",
    )
    return model, data, _closure(model, x)


@pytest.mark.parametrize("sigma", [True, False])
def test_zero_residual_passes_with_zero_decrease(*, sigma: bool) -> None:
    model, data, evaluate = _line(sigma=sigma)
    check = check_stationarity(evaluate, model, data, {"bg.slope": 2.0, "bg.intercept": 1.0})
    assert check.chi2 == 0.0
    assert check.predicted_decrease == 0.0
    assert check.realised_decrease == 0.0
    assert check.gn_rel == 0.0
    assert check.passed


def test_no_dof_without_sigma_is_rejected() -> None:
    model, data, evaluate = _line(n=2, sigma=False)
    with pytest.raises(ValueError, match="dof = 0"):
        check_stationarity(evaluate, model, data, {"bg.slope": 1.0, "bg.intercept": 0.0})


def test_no_dof_with_sigma_is_allowed() -> None:
    model, data, evaluate = _line(n=2, sigma=True)
    check = check_stationarity(evaluate, model, data, {"bg.slope": 1.0, "bg.intercept": 0.0})
    assert check.dof == 0
    assert not check.passed


@pytest.mark.parametrize("sigma", [True, False])
def test_realised_decrease_equals_prediction_on_a_linear_model(*, sigma: bool) -> None:
    """The Gauss-Newton step is exact on a linear model: R equals the predicted decrease."""
    model, data, evaluate = _line(sigma=sigma)
    check = check_stationarity(evaluate, model, data, {"bg.slope": 1.5, "bg.intercept": 0.2})
    assert check.predicted_decrease > 1.0
    assert check.realised_decrease == pytest.approx(check.predicted_decrease, rel=1e-6)
    # the endpoint is exactly removable: the whole chi2 (or dof) is predicted
    expected = check.chi2 if sigma else float(check.dof)
    assert check.predicted_decrease == pytest.approx(expected, rel=1e-6)


def test_unweighted_scaled_decrease_uses_rss_over_dof() -> None:
    model, data, evaluate = _line(sigma=False)
    values = {"bg.slope": 2.0, "bg.intercept": 1.5}
    check = check_stationarity(evaluate, model, data, values)
    # residual -0.5 everywhere: RSS = 6 * 0.25, the intercept removes all of it
    assert check.chi2 == pytest.approx(1.5)
    assert check.dof == 4
    assert check.gn_rel == pytest.approx(1.0, rel=1e-9)
    assert check.predicted_decrease == pytest.approx(4.0, rel=1e-9)
    assert check.decrease_kind == "delta_chi2_scaled"


def test_fixed_parameter_has_no_rule_and_does_not_count_in_dof() -> None:
    model, data, evaluate = _line(sigma=True, vary_intercept=False)
    check = check_stationarity(evaluate, model, data, {"bg.slope": 2.0, "bg.intercept": 1.5})
    assert [r.name for r in check.rules] == ["bg.slope"]
    assert check.dof == 5


def test_values_must_name_every_parameter() -> None:
    model, data, evaluate = _line()
    with pytest.raises(ValueError, match=r"missing \['bg.intercept'\]"):
        check_stationarity(evaluate, model, data, {"bg.slope": 2.0})
    with pytest.raises(ValueError, match=r"unknown \['bg.other'\]"):
        check_stationarity(
            evaluate, model, data, {"bg.slope": 2.0, "bg.intercept": 1.0, "bg.other": 0.0}
        )


def test_non_finite_or_misshapen_model_is_rejected() -> None:
    model, data, _ = _line()

    def bad(_: Mapping[str, float]) -> Vector:
        return np.full(6, np.nan)

    def short(_: Mapping[str, float]) -> Vector:
        return np.zeros(5)

    with pytest.raises(ValueError, match="not finite"):
        check_stationarity(bad, model, data, {"bg.slope": 2.0, "bg.intercept": 1.0})
    with pytest.raises(ValueError, match="shape"):
        check_stationarity(short, model, data, {"bg.slope": 2.0, "bg.intercept": 1.0})


def _peak_model(amp: ParameterSpec, kind: str = "gaussian") -> tuple[FitModel, FitData, Evaluate]:
    """A single peak (Gaussian closure) on a free constant.

    Args:
        amp (ParameterSpec): Amplitude spec.
        kind (str): ``"gaussian"`` or ``"lorentzian"`` component class.

    Returns:
        tuple[FitModel, FitData, Evaluate]: Model, data, closure (always the Gaussian formula).
    """
    p = ParameterSpec
    cls = GaussianPeak if kind == "gaussian" else LorentzianPeak
    peak = cls(
        id="g", amplitude=amp, center=p(value=5.0, min=0.0, max=10.0), sigma=p(value=1.0, min=0.1)
    )
    model = FitModel(
        components=(
            peak,
            LinearBackground(id="bg", slope=p(value=0.0, vary=False), intercept=p(value=1.0)),
        )
    )
    x = np.linspace(0.0, 10.0, 41)
    y = 1.0 + 0.3 * np.exp(-0.5 * ((x - 5.0) / 1.0) ** 2)
    data = FitData(
        x=tuple(x), y=tuple(y), sigma=tuple(np.full_like(x, 0.1)), axis_unit="1", value_unit="1"
    )
    gauss = _closure(
        FitModel(
            components=(
                GaussianPeak(id="g", amplitude=amp, center=peak.center, sigma=peak.sigma),
                model.components[1],
            )
        ),
        x,
    )
    return model, data, gauss


@pytest.mark.parametrize("kind", ["gaussian", "lorentzian"])
def test_no_exclusion_at_a_non_zero_amplitude_cap(kind: str) -> None:
    """A peak capped at 0.3 is present, so its centre and width stay differenced."""
    model, data, evaluate = _peak_model(ParameterSpec(value=0.2, min=-1.0, max=0.3), kind)
    check = check_stationarity(evaluate, model, data, _peak_endpoint(0.3))
    assert [(a.name, a.side) for a in check.active] == [("g.amplitude", "upper")]
    assert check.excluded == ()
    assert {r.name for r in check.rules if r.kind != "excluded"} >= {"g.center", "g.sigma"}


@pytest.mark.parametrize("kind", ["gaussian", "lorentzian"])
def test_exclusion_fires_at_an_upper_amplitude_bound_of_zero(kind: str) -> None:
    """A negative-going peak held at its upper bound 0 is absent, so it is excluded."""
    model, data, evaluate = _peak_model(ParameterSpec(value=-0.2, min=-1.0, max=0.0), kind)
    check = check_stationarity(evaluate, model, data, _peak_endpoint(0.0))
    assert [(a.name, a.side) for a in check.active] == [("g.amplitude", "upper")]
    assert check.excluded == ("g.center", "g.sigma")


def test_exclusion_needs_a_contribution_the_data_cannot_see() -> None:
    """Active amplitude in all three cases; only the one whose contribution is within tau is absent.

    An amplitude of -1e-5 adds about 1e-8 to chi-squared; one capped at 0.2 or 0.5
    adds hundreds, so the data see that peak and its shape stays differenced.
    """
    near_zero = _peak_model(ParameterSpec(value=0.5, min=-1e-5, max=1.0))
    lower_away = _peak_model(ParameterSpec(value=0.5, min=0.2, max=1.0))
    upper_away = _peak_model(ParameterSpec(value=0.5, min=-1.0, max=0.5))
    cases = [(near_zero, -1e-5, True), (lower_away, 0.2, False), (upper_away, 0.5, False)]
    for (model, data, evaluate), amplitude, absent in cases:
        check = check_stationarity(evaluate, model, data, _peak_endpoint(amplitude))
        assert [a.name for a in check.active] == ["g.amplitude"]
        assert check.excluded == (("g.center", "g.sigma") if absent else ())


def test_exclusion_includes_an_amplitude_at_the_bound_tolerance() -> None:
    """Box [0, 1]: an amplitude of ``AT_BOUND_REL * 1`` is active and adds far less than tau."""
    model, data, evaluate = _peak_model(ParameterSpec(value=0.5, min=0.0, max=1.0))
    check = check_stationarity(evaluate, model, data, _peak_endpoint(AT_BOUND_REL * 1.0))
    assert [a.name for a in check.active] == ["g.amplitude"]
    assert check.excluded == ("g.center", "g.sigma")


def test_exclusion_turns_at_a_contribution_of_tau() -> None:
    """Absent at a chi-squared contribution just below tau, present just above.

    The box ``[0, 100]`` keeps both amplitudes active (tolerance 1e-2); the contribution of a
    Gaussian is quadratic in its amplitude, so the turning amplitude is ``sqrt(tau / K)``.
    """
    model, data, evaluate = _peak_model(ParameterSpec(value=0.5, min=0.0, max=100.0))
    sigma = np.asarray(data.sigma)
    unit = (evaluate(_peak_endpoint(1.0)) - evaluate(_peak_endpoint(0.0))) / sigma
    turning = float(np.sqrt(TAU_DEFAULT / float(unit @ unit)))
    assert turning < AT_BOUND_REL * 100.0
    below = check_stationarity(evaluate, model, data, _peak_endpoint(turning * (1.0 - 1e-3)))
    above = check_stationarity(evaluate, model, data, _peak_endpoint(turning * (1.0 + 1e-3)))
    peak = model.components[0]
    amplitude = qualified(peak, "amplitude")
    assert [a.name for a in below.active] == [a.name for a in above.active] == [amplitude]
    assert below.excluded == (qualified(peak, "center"), qualified(peak, "sigma"))
    assert above.excluded == ()


def test_a_peak_seen_only_at_masked_points_is_absent() -> None:
    """The contribution leaves masked points out, so the data cannot see that peak.

    The amplitude 0.2 at its lower bound adds hundreds to chi-squared over all points. Masking
    every point within four widths of the centre leaves well under tau: the peak is absent and
    its shape is excluded. A masked point that still counted, as one or as NaN, would keep the
    peak present.
    """
    model, data, evaluate = _peak_model(ParameterSpec(value=0.5, min=0.2, max=1.0))
    endpoint = _peak_endpoint(0.2)
    assert check_stationarity(evaluate, model, data, endpoint).excluded == ()
    near = tuple(i for i, x in enumerate(data.x) if abs(x - 5.0) <= 4.0)
    hidden = FitData(
        x=data.x, y=data.y, sigma=data.sigma, masked=near, axis_unit="1", value_unit="1"
    )
    check = check_stationarity(evaluate, model, hidden, endpoint)
    peak = model.components[0]
    assert [a.name for a in check.active] == [qualified(peak, "amplitude")]
    assert check.excluded == (qualified(peak, "center"), qualified(peak, "sigma"))


def _times(evaluate: Evaluate, scale: float, scaled: tuple[str, ...]) -> Evaluate:
    """Return the model of data multiplied by ``scale``, its linear parameters in those units.

    Args:
        evaluate (Evaluate): The model at scale 1.
        scale (float): The factor of the data.
        scaled (tuple[str, ...]): The parameters the model is linear in.

    Returns:
        Evaluate: ``scale * evaluate`` at the parameters divided back to scale 1.
    """

    def times(values: Mapping[str, float]) -> Vector:
        unit = {name: values[name] / scale if name in scaled else values[name] for name in values}
        return scale * evaluate(unit)

    return times


def test_absence_without_sigma_reads_no_units_of_the_data() -> None:
    """Without sigma the contribution is in units of ``s²``, so y and 1e-6 · y agree.

    At 1e-6 an amplitude of 2e-7 lies below a fixed floor ``1e-4 · max(|A_start|, 1)``, which would
    call it absent; the data see it exactly as they see 0.2 at scale 1.
    """
    patterns = []
    for scale in (1.0, 1e-6):
        amp = ParameterSpec(value=0.5 * scale, min=0.0, max=1e4 * scale)
        model, data, evaluate = _peak_model(amp)
        peak, background = model.components
        amplitude, intercept = qualified(peak, "amplitude"), qualified(background, "intercept")
        shape = (qualified(peak, "center"), qualified(peak, "sigma"))
        raw = FitData(x=data.x, y=tuple(scale * np.asarray(data.y)), axis_unit="1", value_unit="1")
        pattern = []
        for height in (1e-5, 0.2):
            values = _peak_endpoint(height * scale)
            values[intercept] *= scale
            times = _times(evaluate, scale, (amplitude, intercept))
            check = check_stationarity(times, model, raw, values)
            assert [a.name for a in check.active] == [amplitude]
            pattern.append(check.excluded == shape)
        patterns.append(pattern)
    assert patterns[0] == patterns[1] == [True, False]


def test_fixed_amplitude_never_triggers_exclusion() -> None:
    model, data, evaluate = _peak_model(ParameterSpec(value=0.0, min=0.0, vary=False))
    values = {
        "g.amplitude": 0.0,
        "g.center": 5.0,
        "g.sigma": 1.0,
        "bg.slope": 0.0,
        "bg.intercept": 1.0,
    }
    check = check_stationarity(evaluate, model, data, values)
    assert check.excluded == ()
    assert check.active == ()


def test_amplitude_inside_the_tolerance_is_active_outside_is_not() -> None:
    """One-sided bound: tolerance 1e-4 * max(|start|, 1) = 5e-4 for start 5."""
    inside, data, evaluate = _peak_model(ParameterSpec(value=5.0, min=0.0))
    base = {"g.center": 5.0, "g.sigma": 1.0, "bg.slope": 0.0, "bg.intercept": 1.0}
    at = check_stationarity(evaluate, inside, data, base | {"g.amplitude": 5e-4})
    off = check_stationarity(evaluate, inside, data, base | {"g.amplitude": 6e-4})
    assert [a.name for a in at.active] == ["g.amplitude"]
    assert off.active == ()
    assert off.excluded == ()


def test_two_sided_tolerance_uses_the_range() -> None:
    """Two-sided bound [0, 10] on the centre: tolerance 1e-4 * 10 = 1e-3."""
    model, data, evaluate = _peak_model(ParameterSpec(value=0.3))
    base = {"g.amplitude": 0.3, "g.sigma": 1.0, "bg.slope": 0.0, "bg.intercept": 1.0}
    lower = check_stationarity(evaluate, model, data, base | {"g.center": 1e-3})
    upper = check_stationarity(evaluate, model, data, base | {"g.center": 10.0 - 1e-3})
    clear = check_stationarity(evaluate, model, data, base | {"g.center": 1.1e-3})
    assert [(a.name, a.side) for a in lower.active] == [("g.center", "lower")]
    assert [(a.name, a.side) for a in upper.active] == [("g.center", "upper")]
    assert clear.active == ()
    assert {r.name: r.kind for r in upper.rules}["g.center"] == "one_sided_upper"


def test_held_requires_the_gradient_to_point_out_of_the_box() -> None:
    """Amplitude at 0 with a positive peak in the data: the gradient points in, not held."""
    model, data, evaluate = _peak_model(ParameterSpec(value=1.0, min=0.0))
    base = {"g.center": 5.0, "g.sigma": 1.0, "bg.slope": 0.0, "bg.intercept": 1.0}
    inward = check_stationarity(evaluate, model, data, base | {"g.amplitude": 0.0})
    assert inward.held == ()
    assert not inward.passed
    # data with a dip: the amplitude wants to go negative, so it is held at 0
    dip = FitData(
        x=data.x, y=tuple(2.0 - np.asarray(data.y)), sigma=data.sigma, axis_unit="1", value_unit="1"
    )
    outward = check_stationarity(evaluate, model, dip, base | {"g.amplitude": 0.0})
    assert outward.held == ("g.amplitude",)


# ----------------------------------------------------------------------------- report helpers


FLAG_TEXT = (
    "Not at rest: chi-squared can still fall; one further step predicts about 0.25, in units of "
    "the noise variance."
)
ABSENT_TEXT = (
    "Position and width of g3 were not checked: the check leaves out the shape of a component that "
    "adds nothing noticeable while its height is at a bound. "
    "Another start may find a better place for it."
)


def _a_check(*, passed: bool) -> StationarityCheck:
    """A hand-built check.

    Args:
        passed (bool): Pass or fail.

    Returns:
        StationarityCheck: The check.
    """
    predicted = 2e-6 if passed else 0.25
    return StationarityCheck(
        chi2=420.0,
        dof=393,
        decrease_kind="delta_chi2",
        predicted_decrease=predicted,
        gn_rel=predicted / 420.0,
        realised_decrease=predicted / 2,
        tau=TAU_DEFAULT,
        passed=passed,
        held=("g3.amplitude",),
        excluded=("g3.center", "g3.sigma"),
    )


def test_warning_is_none_for_a_passed_check() -> None:
    assert stationarity_warning(_a_check(passed=True)) is None


def test_warning_carries_both_decreases_and_the_sets() -> None:
    check = _a_check(passed=False)
    warning = stationarity_warning(check)
    assert warning is not None
    assert warning.kind == "non_stationary_endpoint"
    assert (warning.predicted_decrease, warning.realised_decrease, warning.tau) == (
        0.25,
        0.125,
        1e-3,
    )
    assert warning.held == ("g3.amplitude",)
    assert warning.excluded == ("g3.center", "g3.sigma")
    full = "Taken as far as the bounds allow, that step lowers it by 0.12 in that unit."
    assert warning.message == f"{FLAG_TEXT} {ABSENT_TEXT} {full}"


def test_report_block_shows_value_tolerance_and_verdict() -> None:
    lines = format_stationarity(_a_check(passed=False))
    assert lines == (
        f"Stationarity check ({METHOD_ID}): FAIL. {FLAG_TEXT} {ABSENT_TEXT}",
        "  predicted decrease delta_chi2 = 2.500e-01 (tolerance 1.0e-03)",
        "  realised decrease along the step = 1.250e-01",
        "  chi2 = 420, dof = 393, gn_rel = 5.952e-04 (parity only)",
        "  active bounds: none",
        "  held: g3.amplitude",
        "  excluded: g3.center, g3.sigma",
    )
    assert all(line.isascii() for line in lines)


def test_report_block_names_scaled_decrease_and_active_bounds() -> None:
    check = _a_check(passed=True).model_copy(
        update={"decrease_kind": "delta_chi2_scaled", "held": (), "excluded": ()}
    )
    check = check.model_copy(update={"active": (ActiveBound(name="g1.sigma", side="lower"),)})
    lines = format_stationarity(check)
    assert lines[0].endswith(
        ": PASS. At rest here: no small change of the parameters lowers chi-squared noticeably. "
        "This does not say that it is the best minimum."
    )
    assert "delta_chi2_scaled = 2.000e-06" in lines[1]
    assert lines[4] == "  active bounds: g1.sigma (lower)"
    assert lines[5] == "  held: none"
    assert lines[6] == "  excluded: none"


def test_constants() -> None:
    assert TAU_DEFAULT == 1e-3
    assert METHOD_ID == "stationarity-projected-gauss-newton"
    assert pytest.approx(np.finfo(np.float64).eps ** (1 / 3), rel=1e-15) == H_CENTRAL
    assert pytest.approx(np.finfo(np.float64).eps ** 0.5, rel=1e-15) == H_ONE_SIDED
    model, data, evaluate = _line()
    default = check_stationarity(evaluate, model, data, {"bg.slope": 2.0, "bg.intercept": 1.0})
    assert default.tau == TAU_DEFAULT
    assert "tau_status" not in default.model_dump()


def test_no_free_parameter_gives_an_empty_check() -> None:
    model = FitModel(
        components=(
            LinearBackground(
                id="bg",
                slope=ParameterSpec(value=1.0, vary=False),
                intercept=ParameterSpec(value=0.0, vary=False),
            ),
        )
    )
    x = np.arange(4.0)
    data = FitData(
        x=tuple(x),
        y=(0.5, 1.0, 2.5, 3.0),
        sigma=(1.0, 1.0, 1.0, 1.0),
        axis_unit="1",
        value_unit="1",
    )
    spy = _Recorder(_closure(model, x))
    check = check_stationarity(spy, model, data, {"bg.slope": 1.0, "bg.intercept": 0.0})
    assert check.rules == ()
    assert check.dof == 4
    assert check.chi2 == pytest.approx(0.5)
    assert check.predicted_decrease == 0.0
    assert check.realised_decrease == 0.0
    assert check.passed
    assert len(spy.calls) == 2


def test_every_column_held_gives_no_step() -> None:
    """Only the amplitude is free, at 0, and the data dip: it is held, nothing steps."""
    p = ParameterSpec
    model = FitModel(
        components=(
            GaussianPeak(
                id="g",
                amplitude=p(value=1.0, min=0.0),
                center=p(value=5.0, vary=False),
                sigma=p(value=1.0, vary=False),
            ),
        )
    )
    x = np.linspace(0.0, 10.0, 41)
    data = FitData(
        x=tuple(x),
        y=tuple(-0.3 * np.exp(-0.5 * (x - 5.0) ** 2)),
        sigma=tuple(np.full_like(x, 0.1)),
        axis_unit="1",
        value_unit="1",
    )
    spy = _Recorder(_closure(model, x))
    endpoint = {"g.amplitude": 0.0, "g.center": 5.0, "g.sigma": 1.0}
    check = check_stationarity(spy, model, data, endpoint)
    assert check.held == ("g.amplitude",)
    assert check.predicted_decrease == 0.0
    assert check.realised_decrease == 0.0
    assert check.gn_rel == 0.0
    assert chi2_of(check) > 0.0
    assert check.passed
    assert spy.calls[-1] == spy.calls[0]


# ----------------------------------------------------------------------------- boundaries


def _peak_endpoint(amplitude: float, center: float = 5.0) -> dict[str, float]:
    """Endpoint of `_peak_model` with the given amplitude and centre.

    Args:
        amplitude (float): g.amplitude.
        center (float): g.center.

    Returns:
        dict[str, float]: Every parameter.
    """
    return {
        "g.amplitude": amplitude,
        "g.center": center,
        "g.sigma": 1.0,
        "bg.slope": 0.0,
        "bg.intercept": 1.0,
    }


def test_held_at_an_upper_bound_when_the_gradient_points_up() -> None:
    """Amplitude capped at 0.2 below the data's 0.3: it wants to rise, so it is held."""
    model, data, evaluate = _peak_model(ParameterSpec(value=0.1, max=0.2))
    check = check_stationarity(evaluate, model, data, _peak_endpoint(0.2))
    assert [(a.name, a.side) for a in check.active] == [("g.amplitude", "upper")]
    assert check.held == ("g.amplitude",)
    assert check.excluded == ()  # capped at 0.2, the peak is present
    assert [r.name for r in check.rules] == ["g.amplitude", "g.center", "g.sigma", "bg.intercept"]


def test_not_held_at_an_upper_bound_with_a_small_inward_gradient() -> None:
    """Amplitude at its cap 0.3001 above the data's 0.3: gradient ~ +0.14, inward."""
    model, data, evaluate = _peak_model(ParameterSpec(value=0.1, max=0.3001))
    check = check_stationarity(evaluate, model, data, _peak_endpoint(0.3001))
    assert [(a.name, a.side) for a in check.active] == [("g.amplitude", "upper")]
    assert check.held == ()


@pytest.mark.parametrize(("center", "side"), [(0.0, "lower"), (10.0, "upper")])
def test_zero_gradient_at_an_active_bound_is_not_held(center: float, side: str) -> None:
    """Amplitude 0, exclusion off: the centre's column is exactly 0, so its gradient is 0."""
    model, data, evaluate = _peak_model(ParameterSpec(value=1.0, min=0.0))
    endpoint = _peak_endpoint(0.0, center)
    check = _check(evaluate, model, data, endpoint, tau=TAU_DEFAULT, exclude=False)
    assert ("g.center", side) in [(a.name, a.side) for a in check.active]
    assert check.held == ()


def test_realised_decrease_at_an_active_lower_bound_on_a_linear_model() -> None:
    """One-sided column into the box is scaled right: on a line R equals the prediction."""
    intercept = ParameterSpec(value=0.5, min=0.5)
    model = FitModel(
        components=(LinearBackground(id="bg", slope=ParameterSpec(value=0.0), intercept=intercept),)
    )
    x = np.arange(6.0)
    data = FitData(
        x=tuple(x),
        y=tuple(2.0 * x + 1.0),
        sigma=tuple(np.full(6, 0.5)),
        axis_unit="1",
        value_unit="1",
    )
    endpoint = {"bg.slope": 2.0, "bg.intercept": 0.5}
    check = check_stationarity(_closure(model, x), model, data, endpoint)
    assert [(a.name, a.side) for a in check.active] == [("bg.intercept", "lower")]
    assert check.held == ()
    assert check.predicted_decrease == pytest.approx(check.chi2, rel=1e-6)
    assert check.realised_decrease == pytest.approx(check.predicted_decrease, rel=1e-6)


def test_active_upper_bound_steps_down_with_the_sqrt_eps_step() -> None:
    intercept = ParameterSpec(value=0.0, max=2.0)
    model = FitModel(
        components=(LinearBackground(id="bg", slope=ParameterSpec(value=0.0), intercept=intercept),)
    )
    x = np.arange(6.0)
    data = FitData(
        x=tuple(x),
        y=tuple(2.0 * x + 1.5),
        sigma=tuple(np.full(6, 0.5)),
        axis_unit="1",
        value_unit="1",
    )
    spy = _Recorder(_closure(model, x))
    check = check_stationarity(spy, model, data, {"bg.slope": 2.0, "bg.intercept": 2.0})
    rule = {r.name: r for r in check.rules}["bg.intercept"]
    assert rule.kind == "one_sided_upper"
    assert rule.step == pytest.approx(H_ONE_SIDED * 12.0, rel=1e-12)
    moved = [c["bg.intercept"] for c in spy.calls[1:-1] if c["bg.intercept"] != 2.0]
    assert moved == [2.0 - rule.step]
    assert all(_in_box(model, call) for call in spy.calls)
    assert check.realised_decrease == pytest.approx(check.predicted_decrease, rel=1e-6)


_H0 = H_CENTRAL * 14.0  # central step of the intercept: the line 2 x on 0 to 7 is 14 high


@pytest.mark.parametrize(
    ("lower", "upper", "kind", "step"),
    [
        (-_H0, 2 * _H0, "central", _H0),  # room below exactly h: central still fits
        (-2 * _H0, _H0, "central", _H0),  # room above exactly h
        (-_H0 / 2, _H0 / 2, "one_sided_lower", _H0 / 2),  # equal rooms below h: step up
    ],
    ids=["room below h-central", "room above h-central", "rooms h/2-one_sided_lower"],
)
def test_room_exactly_at_the_central_step(
    lower: float, upper: float, kind: str, step: float
) -> None:
    model, data, endpoint = _intercept_case(ParameterSpec(value=0.0, min=lower, max=upper), 0.0)
    check = check_stationarity(_closure(model, np.asarray(data.x)), model, data, endpoint)
    assert check.active == ()
    rule = {r.name: r for r in check.rules}["bg.intercept"]
    assert (rule.kind, rule.step) == (kind, step)


def test_one_sided_tolerance_floor_is_one() -> None:
    """Start 0: tolerance 1e-4 * max(0, 1) = 1e-4, so 1.5e-4 above the bound is not active."""
    model, data, endpoint = _intercept_case(ParameterSpec(value=0.0, min=-1.0), -1.0 + 1.5e-4)
    check = check_stationarity(_closure(model, np.asarray(data.x)), model, data, endpoint)
    assert check.active == ()


def test_upper_bound_exactly_at_the_tolerance_is_active() -> None:
    """Upper bound 0, start -0.5: tolerance 1e-4, and 0 - (-1e-4) is exactly 1e-4."""
    model, data, endpoint = _intercept_case(ParameterSpec(value=-0.5, max=0.0), -1e-4)
    check = check_stationarity(_closure(model, np.asarray(data.x)), model, data, endpoint)
    assert [(a.name, a.side) for a in check.active] == [("bg.intercept", "upper")]


def test_one_dof_without_sigma_is_allowed() -> None:
    model, data, evaluate = _line(n=3, sigma=False)
    check = check_stationarity(evaluate, model, data, {"bg.slope": 2.0, "bg.intercept": 0.0})
    assert check.dof == 1
    assert check.predicted_decrease == pytest.approx(1.0, rel=1e-9)


def test_decrease_equal_to_tau_passes() -> None:
    model, data, evaluate = _line()
    values = {"bg.slope": 2.0, "bg.intercept": 1.5}
    first = check_stationarity(evaluate, model, data, values)
    again = check_stationarity(evaluate, model, data, values, tau=first.predicted_decrease)
    assert again.predicted_decrease == first.predicted_decrease
    assert again.passed


_AMPLITUDE = qualified(
    component_by_id(_peak_model(ParameterSpec(value=1.0, min=0.0))[0], "g"), "amplitude"
)


def _dipped(depth: float, *, weighted: bool = True, n: int = 41, at: float = 5.0) -> FitData:
    """Data of `_peak_model` with a dip of ``depth`` at ``at``, on the constant 1.

    Args:
        depth (float): Height of the dip; the amplitude wants to go negative by this much.
        weighted (bool): Give sigma 0.1 at every point.
        n (int): Number of points on [0, 10].
        at (float): Centre of the dip.

    Returns:
        FitData: The data.
    """
    x = np.linspace(0.0, 10.0, n)
    y = 1.0 - depth * np.exp(-0.5 * ((x - at) / 1.0) ** 2)
    return FitData(
        x=tuple(x),
        y=tuple(y),
        sigma=tuple(np.full_like(x, 0.1)) if weighted else None,
        axis_unit="1",
        value_unit="1",
    )


def _held_at_zero(data: FitData, *, exclude: bool = True, center: float = 5.0) -> tuple[str, ...]:
    """Return `held_names` of `_peak_model` at amplitude 0 against ``data``."""
    model, _, _ = _peak_model(ParameterSpec(value=1.0, min=0.0))
    values = _peak_endpoint(0.0, center)
    evaluate = _closure(model, np.asarray(data.x))
    lin = _linearise(evaluate, model, data, values, absence=TAU_DEFAULT if exclude else None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return held_names(lin)


def test_a_large_outward_gradient_is_held_and_agrees_with_the_check() -> None:
    model, _, evaluate = _peak_model(ParameterSpec(value=1.0, min=0.0))
    data = _dipped(0.3)
    check = check_stationarity(evaluate, model, data, _peak_endpoint(0.0))
    assert _held_at_zero(data) == (_AMPLITUDE,) == check.held


def test_a_negligible_outward_gradient_at_an_active_bound_is_not_held() -> None:
    """With the absence rule off, a gradient of rounding size holds nothing."""
    assert _held_at_zero(_dipped(1e-8), exclude=False) == ()


def test_an_absent_amplitude_is_held_whatever_its_outward_gradient() -> None:
    """The amplitude at 0 is absent, so it is held even without a gain."""
    assert _held_at_zero(_dipped(1e-8)) == (_AMPLITUDE,)


def test_the_tolerance_decides_the_held_set() -> None:
    model, _, evaluate = _peak_model(ParameterSpec(value=1.0, min=0.0))
    lin = _linearise(evaluate, model, _dipped(0.3), _peak_endpoint(0.0), absence=None)
    assert held_names(lin, tau=1e9) == ()
    assert held_names(lin, tau=TAU_DEFAULT) == (_AMPLITUDE,)


def test_an_unweighted_outward_gradient_is_held_in_units_of_s2() -> None:
    assert _held_at_zero(_dipped(0.3, weighted=False), exclude=False) == (_AMPLITUDE,)


def test_a_zero_residual_holds_nothing_and_does_not_divide() -> None:
    assert _held_at_zero(_dipped(0.0), exclude=False) == ()


def test_a_zero_residual_holds_only_the_absent_amplitude() -> None:
    assert _held_at_zero(_dipped(0.0)) == (_AMPLITUDE,)


def test_an_unweighted_fit_without_dof_holds_nothing_and_does_not_raise() -> None:
    assert _held_at_zero(_dipped(0.3, weighted=False, n=4), exclude=False) == ()


def test_an_unweighted_fit_without_dof_holds_only_the_absent_amplitude() -> None:
    assert _held_at_zero(_dipped(0.3, weighted=False, n=4)) == (_AMPLITUDE,)


def test_an_active_zero_column_is_not_held_and_does_not_divide() -> None:
    assert _held_at_zero(_dipped(0.3, at=0.0), exclude=False, center=0.0) == (_AMPLITUDE,)
