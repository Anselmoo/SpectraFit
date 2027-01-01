"""Mutation-killing contracts of the spectrafit-core adapter.

`spectrafit_core.fit` and `spectrafit_core.evaluate` are replaced by stubs that record what the
adapter hands to core and return a fixed result, so each test pins one pass-through of
`spectrafit.fitting._core`: bounds, options, sigma, covariance, counters and the finite-rss refusal.
All expected values are exact: they are copied, summed or compared, never computed by a solver.
"""

import typing
from collections.abc import Sequence
from importlib.metadata import version

import numpy as np
import pytest
import spectrafit_core
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, Field, ValidationError

from spectrafit.fitting import FitData, FitRequest, fit_spectrum
from spectrafit.fitting._core import (
    WARNING_KINDS,
    CoreEngine,
    covariance_dof,
    engine_warnings,
    message_names,
    to_graph,
    to_measurement,
    weighted_rss,
)
from spectrafit.fitting._shard import _verdict
from spectrafit.fitting.batch import BatchItem, run_batch
from spectrafit.fitting.types import (
    EngineWarning,
    FitError,
    FitSettings,
    JointProblem,
    LmSettings,
    TrfSettings,
)
from spectrafit.model.components import (
    FitModel,
    GaussianPeak,
    LinearBackground,
    ParameterSpec,
    QualifiedNameError,
    UnknownComponentError,
    UnknownParameterError,
    parameter_names,
    qualified,
)
from spectrafit.report.build import build_report
from spectrafit.report.renderers import render_json, render_markdown


def _model() -> FitModel:
    """Gaussian with a two-sided amplitude bound on a background with a fixed intercept.

    Returns:
        FitModel: Parameters ``g.amplitude`` in [0, 10], ``g.center``, ``g.sigma`` >= 0.01,
            ``bg.slope`` and the fixed ``bg.intercept``; four of the five vary.
    """
    return FitModel(
        components=(
            GaussianPeak(
                id="g",
                amplitude=ParameterSpec(value=1.0, min=0.0, max=10.0),
                center=ParameterSpec(value=0.0),
                sigma=ParameterSpec(value=1.0, min=0.01),
            ),
            LinearBackground(
                id="bg",
                slope=ParameterSpec(value=0.5),
                intercept=ParameterSpec(value=0.25, vary=False),
            ),
        )
    )


def _data(*, sigma: tuple[float, ...] | None = None) -> FitData:
    """Return a five-point spectrum.

    Args:
        sigma (tuple[float, ...] | None): Optional per-point sigma.

    Returns:
        FitData: Points at x = -2..2 with y = 1 everywhere.
    """
    return FitData(
        x=(-2.0, -1.0, 0.0, 1.0, 2.0), y=(1.0,) * 5, sigma=sigma, axis_unit="1", value_unit="1"
    )


class _Recorder:
    """What a stubbed `spectrafit_core.fit` received.

    Attributes:
        options (spectrafit_core.FitOptions | None): The options of the last call.
    """

    def __init__(self) -> None:
        """Start with no call recorded."""
        self.options: spectrafit_core.FitOptions | None = None


class _Reply(BaseModel):
    """What a stubbed `spectrafit_core.fit` reports.

    Attributes:
        covariance (list[list[float | None]] | None): Covariance core reports.
        order (list[str] | None): Parameter order of that covariance.
        n_func_evals (int | None): Function-evaluation count core reports.
        stderr (float | None): Standard error reported for every varied parameter.
        end (dict[str, float]): Values by qualified name that replace the start values.
        extra (dict[str, float]): Values core adds under names the graph does not hold.
        drop (tuple[str, ...]): Names core leaves out of its parameters.
        warnings (list[spectrafit_core.ResultWarning]): Warnings core reports.
        no_stderr (tuple[str, ...]): Varied names core reports without a standard error.
    """

    covariance: list[list[float | None]] | None = None
    order: list[str] | None = None
    n_func_evals: int | None = None
    stderr: float | None = None
    end: dict[str, float] = Field(default_factory=dict)
    extra: dict[str, float] = Field(default_factory=dict)
    drop: tuple[str, ...] = ()
    warnings: list[spectrafit_core.ResultWarning] = Field(default_factory=list)
    no_stderr: tuple[str, ...] = ()


def _stub_fit(monkeypatch: pytest.MonkeyPatch, reply: _Reply | None = None) -> _Recorder:
    """Replace `spectrafit_core.fit` by a stub that returns the start values.

    Args:
        monkeypatch (pytest.MonkeyPatch): The fixture.
        reply (_Reply | None): What the stub reports; None reports the start values only.

    Returns:
        _Recorder: Holds the options the adapter passed to core.
    """
    recorder = _Recorder()
    said = _Reply() if reply is None else reply

    def fake_fit(
        graph: spectrafit_core.FitGraph,
        data: spectrafit_core.MeasurementData,
        options: spectrafit_core.FitOptions,
    ) -> spectrafit_core.FitResult:
        del data
        recorder.options = options
        values = {
            f"{node.id}.{name}": spectrafit_core.ParameterResult(
                value=said.end.get(f"{node.id}.{name}", p.value),
                vary=p.vary,
                stderr=(
                    said.stderr if p.vary and f"{node.id}.{name}" not in said.no_stderr else None
                ),
            )
            for node in graph.nodes
            for name, p in node.parameters.items()
            if f"{node.id}.{name}" not in said.drop
        }
        values.update(
            {
                name: spectrafit_core.ParameterResult(value=value, vary=True)
                for name, value in said.extra.items()
            }
        )
        return spectrafit_core.FitResult(
            parameters=values,
            success=True,
            message="stub",
            n_iter=3,
            n_func_evals=said.n_func_evals,
            covariance=said.covariance,
            covariance_param_order=said.order,
            warnings=said.warnings,
        )

    monkeypatch.setattr(spectrafit_core, "fit", fake_fit)
    return recorder


def _solve(*, settings: FitSettings | None = None) -> FitRequest:
    """Return a request on `_model` and `_data`.

    Args:
        settings (FitSettings | None): Solver settings; None keeps the defaults.

    Returns:
        FitRequest: The request.
    """
    request = FitRequest(model=_model(), data=_data())
    return request if settings is None else request.model_copy(update={"settings": settings})


def test_graph_maps_a_finite_upper_bound_and_an_open_one() -> None:
    parameters = to_graph(_model()).nodes[0].parameters
    assert parameters["amplitude"].min == 0.0
    assert parameters["amplitude"].max == 10.0
    assert parameters["center"].min == -np.inf
    assert parameters["center"].max == np.inf
    assert parameters["sigma"].min == 0.01
    assert parameters["sigma"].max == np.inf


def test_graph_with_values_replaces_the_start_values() -> None:
    values = {
        "g.amplitude": 2.0,
        "g.center": 0.5,
        "g.sigma": 1.5,
        "bg.slope": -0.25,
        "bg.intercept": 0.75,
    }
    graph = to_graph(_model(), values)
    assert {
        f"{node.id}.{name}": p.value for node in graph.nodes for name, p in node.parameters.items()
    } == values


def test_graph_without_values_keeps_the_start_values() -> None:
    graph = to_graph(_model())
    assert graph.nodes[0].parameters["amplitude"].value == 1.0
    assert graph.nodes[1].parameters["intercept"].value == 0.25


def test_measurement_carries_sigma_only_when_the_data_do() -> None:
    assert to_measurement(_data()).sigma is None
    with_sigma = to_measurement(_data(sigma=(1.0, 2.0, 3.0, 4.0, 5.0)))
    assert with_sigma.sigma == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert with_sigma.x == [[-2.0], [-1.0], [0.0], [1.0], [2.0]]  # core stores x as columns
    assert with_sigma.y == [1.0] * 5


def test_weighted_rss_without_sigma_is_the_plain_sum_of_squares() -> None:
    data = FitData(x=(0.0, 1.0), y=(2.0, 2.0), axis_unit="1", value_unit="1")
    assert weighted_rss(data, np.zeros(2)) == 8.0


def test_weighted_rss_with_sigma_weights_each_residual() -> None:
    data = FitData(x=(0.0, 1.0), y=(2.0, 2.0), sigma=(2.0, 1.0), axis_unit="1", value_unit="1")
    assert weighted_rss(data, np.zeros(2)) == 5.0


def test_weighted_rss_overflows_to_inf_without_a_warning() -> None:
    data = FitData(x=(0.0, 1.0), y=(1e200, 1e200), axis_unit="1", value_unit="1")
    with np.errstate(over="raise"):  # a warning-raising BLAS must not leak out
        assert weighted_rss(data, np.zeros(2)) == np.inf


def test_engine_info_names_the_installed_core_version() -> None:
    info = CoreEngine().info
    assert info.name == "spectrafit-core"
    assert info.version == version("spectrafit-core")


def test_evaluate_returns_float64_whatever_core_returns(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_evaluate(
        graph: spectrafit_core.FitGraph,
        params: dict[str, float],
        data: spectrafit_core.MeasurementData,
    ) -> Sequence[int]:
        del graph, params, data
        return [1, 2, 3, 4, 5]

    monkeypatch.setattr(spectrafit_core, "evaluate", fake_evaluate)
    values = CoreEngine().evaluate(_model(), _data(), {})
    assert values.dtype == np.float64
    assert values.tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]


@pytest.mark.parametrize(
    ("settings", "solver", "max_iterations", "tolerance"),
    [
        (None, "trf", 200, 1e-12),
        (LmSettings(iteration_limit=7, convergence_tolerance=0.25), "lm", 7, 0.25),
    ],
)
def test_solve_passes_the_settings_to_core(
    monkeypatch: pytest.MonkeyPatch,
    settings: FitSettings | None,
    solver: str,
    max_iterations: int,
    tolerance: float,
) -> None:
    recorder = _stub_fit(monkeypatch)
    CoreEngine().solve(_solve(settings=settings))
    assert recorder.options is not None
    assert recorder.options.solver == solver
    assert recorder.options.max_iterations == max_iterations
    assert recorder.options.tolerance == tolerance
    assert recorder.options.delta0 is None


@pytest.mark.parametrize("door", ["one spectrum", "joint"])
@pytest.mark.parametrize("solver", [LmSettings, TrfSettings])
@pytest.mark.parametrize("limit", [1, 199, 200, 201])
def test_an_iteration_limit_reaches_core_without_a_deprecation_warning(
    monkeypatch: pytest.MonkeyPatch,
    limit: int,
    solver: type[LmSettings | TrfSettings],
    door: str,
) -> None:
    """The limit of a user is no use of a deprecated option by the user.

    Newer cores warn about ``max_iterations`` at any value but their default 200. Warnings are
    errors in this suite, so one from the adapter ends the call before core is reached.
    """
    seen: list[spectrafit_core.FitOptions] = []

    def refuse(graph: object, data: object, options: spectrafit_core.FitOptions) -> None:
        del graph, data
        seen.append(options)
        message = "stop here"
        raise ValueError(message)

    contexts: list[object] = []
    validate = spectrafit_core.FitOptions.model_validate

    def record(options: object, *, context: object = None) -> spectrafit_core.FitOptions:
        contexts.append(context)
        return validate(options, context=context)

    monkeypatch.setattr(spectrafit_core.FitOptions, "model_validate", record)
    monkeypatch.setattr(spectrafit_core, "fit", refuse)
    chosen = solver(iteration_limit=limit, convergence_tolerance=0.25)
    problem = JointProblem(
        model=_model(),
        datasets=(_data(),),
        places={"g": 0, "bg": 0},
        settings=chosen,
        noise_model="common_scale",
    )
    if door == "joint":
        with pytest.raises(FitError, match="stop here"):
            CoreEngine().solve_joint(problem)
    else:
        with pytest.raises(FitError, match="stop here"):
            CoreEngine().solve(_solve(settings=chosen))
    (options,) = seen
    assert contexts == [{"keep_max_iterations": True}]  # what a newer core reads; an older one not
    assert (options.solver, options.max_iterations) == (chosen.kind, limit)
    assert (options.tolerance, options.noise_scale) == (0.25, "common")


def test_solve_reports_vary_stderr_and_order_per_parameter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_fit(monkeypatch, _Reply(stderr=0.125))
    outcome = CoreEngine().solve(_solve())
    assert [(p.name, p.vary, p.engine_sigma) for p in outcome.parameters] == [
        ("g.amplitude", True, 0.125),
        ("g.center", True, 0.125),
        ("g.sigma", True, 0.125),
        ("bg.slope", True, 0.125),
        ("bg.intercept", False, None),
    ]


def test_solve_counts_degrees_of_freedom_from_the_varied_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_fit(monkeypatch)
    outcome = CoreEngine().solve(_solve())
    assert outcome.dof == 5 - 4
    assert outcome.n_iterations == 3


@pytest.mark.parametrize("n_func_evals", [None, 0, 41])
def test_solve_passes_the_evaluation_count_through(
    monkeypatch: pytest.MonkeyPatch, n_func_evals: int | None
) -> None:
    _stub_fit(monkeypatch, _Reply(n_func_evals=n_func_evals))
    assert CoreEngine().solve(_solve()).n_evaluations == n_func_evals


def test_solve_computes_rss_from_the_model_at_the_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    end = {"g.amplitude": 0.0, "g.center": 0.0, "g.sigma": 1.0, "bg.slope": 0.0}
    _stub_fit(monkeypatch, _Reply(end=end))
    outcome = CoreEngine().solve(_solve())
    assert outcome.rss == 5.0 * (1.0 - 0.25) ** 2


_COVARIANCE: list[list[float | None]] = [[4.0, 1.0], [1.0, 9.0]]
_ORDER = ["g.amplitude", "g.center"]


@pytest.mark.parametrize(
    ("covariance", "order", "expected"),
    [
        (_COVARIANCE, _ORDER, (("g.amplitude", "g.center"), ((4.0, 1.0), (1.0, 9.0)))),
        (_COVARIANCE, None, None),
        (None, _ORDER, None),
        (None, None, None),
    ],
)
def test_solve_builds_a_covariance_only_when_core_gives_matrix_and_order(
    monkeypatch: pytest.MonkeyPatch,
    covariance: list[list[float | None]] | None,
    order: list[str] | None,
    expected: tuple[tuple[str, ...], tuple[tuple[float, ...], ...]] | None,
) -> None:
    _stub_fit(monkeypatch, _Reply(covariance=covariance, order=order))
    outcome = CoreEngine().solve(_solve())
    if expected is None:
        assert outcome.covariance is None
    else:
        assert outcome.covariance is not None
        assert (outcome.covariance.names, outcome.covariance.matrix) == expected


def test_solve_refuses_a_non_finite_rss_and_names_cores_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_fit(monkeypatch, _Reply(end={"g.amplitude": 1e200, "g.center": 0.0, "g.sigma": 1.0}))
    with pytest.raises(FitError) as caught:
        CoreEngine().solve(_solve())
    assert caught.value.problem == (
        "spectrafit-core returned an endpoint where the model is not finite "
        "(core: success=True, 'stub')"  # core's message is shortened, so quoted (repr)
    )
    assert caught.value.next_step == "bound the parameters away from where the model is undefined"


# "bg.nope" names no parameter, so the literal ratchet does not count it
_GHOST = LinearBackground(
    id="ghost", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=0.0)
)
_UNKNOWN_COMPONENT = qualified(_GHOST, "slope")
_UNKNOWN_PARAMETER = "bg.nope"
_UNKNOWN_NAMES: list[tuple[str, type[Exception]]] = [
    (_UNKNOWN_COMPONENT, UnknownComponentError),
    (_UNKNOWN_PARAMETER, UnknownParameterError),
    ("nodot", QualifiedNameError),
]


def _values() -> dict[str, float]:
    """Return a value for every parameter of `_model`.

    Returns:
        dict[str, float]: The start values by qualified name.
    """
    return dict.fromkeys(parameter_names(_model()), 0.5)


def _stub_evaluate(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, float]]:
    """Replace `spectrafit_core.evaluate` by a stub that records the values it gets.

    Args:
        monkeypatch (pytest.MonkeyPatch): The fixture.

    Returns:
        list[dict[str, float]]: The values of each call, in order.
    """
    calls: list[dict[str, float]] = []

    def fake_evaluate(
        graph: spectrafit_core.FitGraph,
        values: dict[str, float],
        data: spectrafit_core.MeasurementData,
    ) -> list[float]:
        del graph
        calls.append(dict(values))
        return [0.0] * len(data.x)

    monkeypatch.setattr(spectrafit_core, "evaluate", fake_evaluate)
    return calls


@pytest.mark.parametrize(("name", "error"), _UNKNOWN_NAMES)
def test_evaluate_refuses_an_unknown_name_before_core(
    monkeypatch: pytest.MonkeyPatch, name: str, error: type[Exception]
) -> None:
    """An unknown component or parameter never reaches core."""
    calls = _stub_evaluate(monkeypatch)
    with pytest.raises(error):
        CoreEngine().evaluate(_model(), _data(), {**_values(), name: 1.0})
    assert calls == []


@pytest.mark.parametrize(("name", "error"), _UNKNOWN_NAMES)
def test_graph_with_values_refuses_an_unknown_name(name: str, error: type[Exception]) -> None:
    """`to_graph` refuses a values key the model does not have."""
    with pytest.raises(error):
        to_graph(_model(), {**_values(), name: 1.0})


@pytest.mark.parametrize(("name", "error"), _UNKNOWN_NAMES)
def test_solve_refuses_an_unknown_name_in_cores_covariance_order(
    monkeypatch: pytest.MonkeyPatch, name: str, error: type[Exception]
) -> None:
    """A covariance name core returns is checked against the model."""
    order = [qualified(_model().components[0], "amplitude"), name]
    _stub_fit(monkeypatch, _Reply(covariance=_COVARIANCE, order=order))
    with pytest.raises(error):
        CoreEngine().solve(_solve())


def test_a_valid_call_passes_the_values_to_core_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The check of names at the core boundary refuses nothing a valid call holds."""
    calls = _stub_evaluate(monkeypatch)
    out = CoreEngine().evaluate(_model(), _data(), _values())
    assert calls == [_values()]
    assert out.tolist() == [0.0] * 5
    graph = to_graph(_model(), _values())
    assert [p.value for node in graph.nodes for p in node.parameters.values()] == [0.5] * 5


@pytest.mark.parametrize(("name", "error"), _UNKNOWN_NAMES)
def test_solve_refuses_a_parameter_core_returns_that_the_model_lacks(
    monkeypatch: pytest.MonkeyPatch, name: str, error: type[Exception]
) -> None:
    """An extra name among core's parameters is refused, not dropped."""
    _stub_fit(monkeypatch, _Reply(extra={name: 1.0}))
    with pytest.raises(error):
        CoreEngine().solve(_solve())


def test_solve_refuses_a_parameter_core_leaves_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """A model parameter missing from core's reply is a typed error."""
    missing = qualified(_model().components[1], "slope")
    _stub_fit(monkeypatch, _Reply(drop=(missing,)))
    with pytest.raises(UnknownParameterError, match="slope"):
        CoreEngine().solve(_solve())


@pytest.mark.parametrize("repeat", [True, False], ids=["duplicate", "fixed"])
def test_solve_refuses_a_covariance_order_core_breaks(
    monkeypatch: pytest.MonkeyPatch, *, repeat: bool
) -> None:
    """Core's order holds each free parameter once (free_keys)."""
    peak, line = _model().components
    first = qualified(peak, "amplitude")
    second = first if repeat else qualified(line, "intercept")
    _stub_fit(monkeypatch, _Reply(covariance=_COVARIANCE, order=[first, second]))
    with pytest.raises(FitError, match="covariance"):
        CoreEngine().solve(_solve())


def test_graph_with_values_refuses_a_missing_name() -> None:
    """`to_graph` with values needs a value for every parameter."""
    values = _values()
    del values[qualified(_model().components[1], "slope")]
    with pytest.raises(UnknownParameterError, match="slope"):
        to_graph(_model(), values)


_PEAK, _BACKGROUND = _model().components
_AMPLITUDE = qualified(_PEAK, "amplitude")
_CENTER = qualified(_PEAK, "center")
_SIGMA = qualified(_PEAK, "sigma")
_INTERCEPT = qualified(_BACKGROUND, "intercept")


def test_every_core_warning_kind_has_a_spectrafit_kind() -> None:
    kinds = typing.get_args(spectrafit_core.ResultWarning.model_fields["kind"].annotation)
    assert set(kinds) <= set(WARNING_KINDS)  # a newer core's extra kind maps to `other`


def test_solve_maps_an_ill_conditioned_covariance_and_withholds_the_named_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    said = "the covariance cannot be computed to working precision: g.center; not reliable"
    warning = spectrafit_core.ResultWarning(kind="covariance_ill_conditioned", message=said)
    _stub_fit(
        monkeypatch, _Reply(stderr=0.5, warnings=[warning], covariance=_COVARIANCE, order=_ORDER)
    )
    outcome = CoreEngine().solve(_solve())
    (mapped,) = outcome.warnings
    assert (mapped.kind, mapped.parameters, mapped.message) == (
        "ill_conditioned",
        (_CENTER,),
        said,
    )
    stderr = {p.name: p.engine_sigma for p in outcome.parameters}
    assert stderr[_CENTER] is None
    assert stderr[_SIGMA] == 0.5
    assert outcome.sigma_reason(_CENTER) == "not_estimated"
    assert outcome.covariance is not None
    assert outcome.covariance.matrix == ((4.0, None), (None, None))
    assert outcome.sigma_reason(_INTERCEPT) == "fixed"


def test_solve_withholds_a_finite_error_core_calls_unidentified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    said = "parameters not determined by the data at working precision: g.amplitude; no digit"
    warning = spectrafit_core.ResultWarning(kind="parameter_unidentified", message=said)
    _stub_fit(monkeypatch, _Reply(stderr=1.1e10, warnings=[warning]))
    outcome = CoreEngine().solve(_solve())
    assert outcome.warnings[0].parameters == (_AMPLITUDE,)
    stderr = {p.name: p.engine_sigma for p in outcome.parameters}
    assert stderr[_AMPLITUDE] is None
    assert stderr[_CENTER] == 1.1e10
    assert outcome.sigma_reason(_AMPLITUDE) == "rank_deficient"


def test_solve_names_a_parameter_core_leaves_without_error_off_the_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    said = f"parameters not determined by the data: {_CENTER}; no correct digit"
    warning = spectrafit_core.ResultWarning(kind="parameter_unidentified", message=said)
    _stub_fit(monkeypatch, _Reply(stderr=0.5, warnings=[warning], no_stderr=(_SIGMA,)))
    outcome = CoreEngine().solve(_solve())
    assert outcome.warnings[0].parameters == (_CENTER, _SIGMA)
    assert outcome.sigma_reason(_SIGMA) == "rank_deficient"
    assert {p.name: p.engine_sigma for p in outcome.parameters}[_AMPLITUDE] == 0.5


def test_solve_names_every_free_parameter_when_the_message_names_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warning = spectrafit_core.ResultWarning(kind="parameter_unidentified", message="unsaid")
    _stub_fit(monkeypatch, _Reply(stderr=0.5, warnings=[warning], no_stderr=(_SIGMA,)))
    outcome = CoreEngine().solve(_solve())
    slope = qualified(_BACKGROUND, "slope")
    assert outcome.warnings[0].parameters == (_AMPLITUDE, _CENTER, _SIGMA, slope)
    assert all(p.engine_sigma is None for p in outcome.parameters)
    assert outcome.sigma_reason(_AMPLITUDE) == "rank_deficient"
    assert outcome.sigma_reason(_INTERCEPT) == "fixed"


def test_solve_maps_a_clamped_dof_to_a_warning_about_no_parameter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warning = spectrafit_core.ResultWarning(
        kind="dof_clamped", message="dof clamped to 1: 4 points used, 4 free parameters"
    )
    _stub_fit(monkeypatch, _Reply(stderr=0.5, warnings=[warning]))
    (mapped,) = CoreEngine().solve(_solve()).warnings
    assert (mapped.kind, mapped.parameters) == ("no_dof", ())


@pytest.mark.parametrize(
    ("covariance", "reason"), [(False, "no_covariance"), (True, "not_estimated")]
)
def test_solve_gives_an_unexplained_missing_error_the_fallback_reason(
    monkeypatch: pytest.MonkeyPatch, *, covariance: bool, reason: str
) -> None:
    reply = _Reply(stderr=0.5, no_stderr=(_CENTER,))
    if covariance:
        reply = _Reply(stderr=0.5, no_stderr=(_CENTER,), covariance=_COVARIANCE, order=_ORDER)
    _stub_fit(monkeypatch, reply)
    outcome = CoreEngine().solve(_solve())
    assert outcome.warnings == ()
    assert outcome.sigma_reason(_CENTER) == reason
    assert outcome.sigma_reason(_SIGMA) is None


_TEMPLATES = (
    ("parameter_at_bound", "parameters at a bound: {}; the bound is binding, these have no error"),
    ("parameter_unidentified", "parameters not determined by the data: {}; no correct digit"),
    ("covariance_ill_conditioned", "the covariance cannot be computed: {}; not reliable"),
    ("dof_clamped", "dof clamped to 1: {} points used"),
)


@given(
    template=st.sampled_from(_TEMPLATES),
    chosen=st.lists(st.sampled_from(parameter_names(_model())), unique=True),
)
def test_a_warning_names_exactly_the_parameters_its_message_lists_in_model_order(
    template: tuple[str, str], chosen: list[str]
) -> None:
    kind, text = template
    names = parameter_names(_model())
    result = spectrafit_core.FitResult(
        parameters={name: spectrafit_core.ParameterResult(value=1.0, stderr=0.5) for name in names},
        warnings=[
            spectrafit_core.ResultWarning.model_validate(
                {"kind": kind, "message": text.format(", ".join(chosen))}
            )
        ],
    )
    (warning,) = engine_warnings(names, result, set(names))
    assert warning.kind == WARNING_KINDS[kind]
    unreadable = not chosen and kind in {"parameter_unidentified", "covariance_ill_conditioned"}
    assert warning.parameters == (names if unreadable else tuple(n for n in names if n in chosen))


@pytest.mark.parametrize(
    "listed",
    [
        f"{_AMPLITUDE}, {_CENTER}.",
        f"{_AMPLITUDE} and {_CENTER}.",
        f"'{_AMPLITUDE}', '{_CENTER}'",
        f'"{_AMPLITUDE}" and `{_CENTER}`',
        f"({_AMPLITUDE}, {_CENTER})",
    ],
)
def test_solve_reads_every_name_whatever_stands_next_to_it(
    monkeypatch: pytest.MonkeyPatch, listed: str
) -> None:
    said = f"parameters not determined by the data at working precision: {listed}"
    warning = spectrafit_core.ResultWarning(kind="parameter_unidentified", message=said)
    _stub_fit(monkeypatch, _Reply(stderr=0.5, warnings=[warning]))
    outcome = CoreEngine().solve(_solve())
    assert outcome.warnings[0].parameters == (_AMPLITUDE, _CENTER)
    stderr = {p.name: p.engine_sigma for p in outcome.parameters}
    assert (stderr[_AMPLITUDE], stderr[_CENTER]) == (None, None)
    assert stderr[_SIGMA] == 0.5
    assert outcome.sigma_reason(_CENTER) == "rank_deficient"


@pytest.mark.parametrize(
    "listed",
    [
        f"{_AMPLITUDE}, h.amplitude",
        f"{_AMPLITUDE}, g.cent",
        f"{_AMPLITUDE}_2",
        f"{_CENTER}.raw",
        f"{_AMPLITUDE}, {_CENTER}.5",
        f"{_AMPLITUDE}, x{_CENTER}",
        f"{_AMPLITUDE}, 1{_CENTER}",
        f"{_AMPLITUDE}, ...",
        f"{_AMPLITUDE}, …",
    ],
)
def test_solve_withholds_every_free_error_when_the_message_names_an_unknown_parameter(
    monkeypatch: pytest.MonkeyPatch, listed: str
) -> None:
    said = f"parameters not determined by the data at working precision: {listed}; no digit"
    warning = spectrafit_core.ResultWarning(kind="covariance_ill_conditioned", message=said)
    _stub_fit(monkeypatch, _Reply(stderr=0.5, warnings=[warning]))
    outcome = CoreEngine().solve(_solve())
    slope = qualified(_BACKGROUND, "slope")
    free = (_AMPLITUDE, _CENTER, _SIGMA, slope)
    assert outcome.warnings[0].parameters == free
    assert all(p.engine_sigma is None for p in outcome.parameters)
    assert all(outcome.sigma_reason(n) == "not_estimated" for n in free)


def test_an_at_bound_warning_with_an_unknown_name_withholds_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    said = f"parameters at a bound: {_AMPLITUDE}, h.amplitude; the bound is binding"
    warning = spectrafit_core.ResultWarning(kind="parameter_at_bound", message=said)
    _stub_fit(monkeypatch, _Reply(stderr=0.5, warnings=[warning]))
    outcome = CoreEngine().solve(_solve())
    assert outcome.warnings[0].parameters == (_AMPLITUDE,)
    assert all(p.engine_sigma == 0.5 for p in outcome.parameters if p.vary)


_WRAPS = ("{}", "'{}'", '"{}"', "`{}`", "({})", "[{}]")
_ENDS = ("", ".", ";", ",", ")", ". ")


@given(
    chosen=st.lists(st.sampled_from(parameter_names(_model())), unique=True, min_size=1),
    wrap=st.sampled_from(_WRAPS),
    separator=st.sampled_from((", ", ",", " and ", "; ", " ")),
    end=st.sampled_from(_ENDS),
)
def test_a_named_warning_reads_exactly_the_listed_names_in_any_punctuation(
    chosen: list[str], wrap: str, separator: str, end: str
) -> None:
    names = parameter_names(_model())
    listed = separator.join(wrap.format(n) for n in chosen)
    message = f"parameters not determined by the data: {listed}{end}"
    result = spectrafit_core.FitResult(
        parameters={name: spectrafit_core.ParameterResult(value=1.0, stderr=0.5) for name in names},
        warnings=[spectrafit_core.ResultWarning(kind="parameter_unidentified", message=message)],
    )
    (warning,) = engine_warnings(names, result, set(names))
    assert warning.parameters == tuple(n for n in names if n in chosen)


@pytest.mark.parametrize(
    ("message", "said", "unreadable"),
    [
        (f"x: {_CENTER}.", {_CENTER}, False),
        (f"x: .{_CENTER}", {_CENTER}, False),
        (f"x: {_CENTER}.raw", set(), True),
        (f"x: {_CENTER}.5", set(), True),
        (f"x: x{_CENTER}", set(), True),
        (f"x: {_CENTER}; error 1.5e10, ratio 2.", {_CENTER}, False),
        (f"x: {_CENTER}...", {_CENTER}, True),
        ("x: no name", set(), False),
    ],
)
def test_message_names_reads_whole_tokens_only(
    message: str, said: set[str], *, unreadable: bool
) -> None:
    assert message_names(message, parameter_names(_model())) == (frozenset(said), unreadable)


def test_message_names_reads_core_s_own_wording_of_every_named_kind_without_doubt() -> None:
    names = parameter_names(_model())
    listed = f"{_AMPLITUDE}, {_SIGMA}"
    templates = (
        (
            "parameters at a bound: {}; the bound is binding, these parameters have no standard "
            "error, and the other uncertainties are conditional on them"
        ),
        (
            "parameters not determined by the data at working precision: {}; their standard errors "
            "are missing or carry no correct digit"
        ),
        (
            "the covariance cannot be computed to working precision: {}; their standard errors are "
            "missing or not reliable"
        ),
        (
            "exact fit: the robust scale vanishes against the spread of the data or of the "
            "residuals, so no robust covariance exists: {}; their standard errors are withheld"
        ),
    )
    for template in templates:
        assert message_names(template.format(listed), names) == (
            frozenset({_AMPLITUDE, _SIGMA}),
            False,
        )


_GLUE = st.text(alphabet="abcxyz019_.,;:'\"()[] \u2026", max_size=4)


@given(
    name=st.sampled_from(parameter_names(_model())),
    before=_GLUE,
    after=_GLUE,
)
def test_a_mentioned_name_is_read_or_the_message_is_unreadable(
    name: str, before: str, after: str
) -> None:
    said, unreadable = message_names(f"x: {before}{name}{after} y", parameter_names(_model()))
    assert name in said or unreadable


@pytest.mark.parametrize("kind", ["parameter_unidentified", "covariance_ill_conditioned"])
@pytest.mark.parametrize(
    ("stated", "named"),
    [
        ((_AMPLITUDE,), (_AMPLITUDE,)),
        ((_CENTER, _AMPLITUDE), (_AMPLITUDE, _CENTER)),
        ((), None),
        ((_AMPLITUDE, _CENTER.replace("g", "h", 1)), None),
    ],
    ids=["one", "two", "none stated", "one of no parameter"],
)
def test_the_names_core_states_are_withheld_and_no_others(
    kind: str, stated: tuple[str, ...], named: tuple[str, ...] | None
) -> None:
    """A field that names parameters of the model is believed; else every varied one is withheld."""
    names = parameter_names(_model())
    said = spectrafit_core.ResultWarning.model_validate(
        {"kind": kind, "message": "uncertainty diagnostic", "parameters": stated}
    )
    result = spectrafit_core.FitResult(
        parameters={n: spectrafit_core.ParameterResult(value=1.0, stderr=0.5) for n in names},
        warnings=[said],
    )
    (warning,) = engine_warnings(names, result, set(names))
    assert warning.parameters == (names if named is None else named)


@pytest.mark.parametrize("kind", ["parameter_poorly_determined", "noise_scale_uncertain"])
def test_a_kind_that_doubts_a_number_keeps_its_name_and_withholds_nothing(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Core's name of the kind stays, with its parameters and its sentence."""
    said = spectrafit_core.ResultWarning.model_validate(
        {"kind": kind, "message": "the data leave a value open", "parameters": (_SIGMA, _CENTER)}
    )
    _stub_fit(monkeypatch, _Reply(stderr=0.5, warnings=[said]))
    result = fit_spectrum(_solve())
    (warning,) = result.outcome.warnings
    assert (warning.kind, warning.engine_kind) == (kind, None)
    assert warning.parameters == (_CENTER, _SIGMA)
    assert all(p.engine_sigma == 0.5 for p in result.outcome.parameters if p.vary)
    report = build_report(result, title="t")
    assert (kind, "the data leave a value open") in [(w.kind, w.message) for w in report.warnings]


_FUTURE = "a_kind_of_a_newer_core"
_FUTURE_SAID = f"the newer core says something about {_CENTER}"


def _future_warning() -> spectrafit_core.ResultWarning:
    """Build a core warning of a kind the pinned wheel does not know.

    Returns:
        spectrafit_core.ResultWarning: Built without validation, as a newer wheel would hand it.
    """
    return spectrafit_core.ResultWarning.model_construct(kind=_FUTURE, message=_FUTURE_SAID)


def test_unknown_kind_maps_to_other_with_core_kind_and_message() -> None:
    names = parameter_names(_model())
    result = spectrafit_core.FitResult(
        parameters={n: spectrafit_core.ParameterResult(value=1.0, stderr=0.5) for n in names},
        warnings=[_future_warning()],
    )
    (warning,) = engine_warnings(names, result, set(names))
    assert warning.kind == "other"
    assert warning.engine_kind == _FUTURE
    assert warning.message == _FUTURE_SAID
    assert warning.text == f"{_FUTURE}: {_FUTURE_SAID}"
    assert warning.parameters == (_CENTER,)


def test_unknown_kind_reads_the_names_core_states() -> None:
    names = parameter_names(_model())
    result = spectrafit_core.FitResult(
        parameters={n: spectrafit_core.ParameterResult(value=1.0, stderr=0.5) for n in names},
        warnings=[
            spectrafit_core.ResultWarning.model_construct(
                kind=_FUTURE, message="no names here", parameters=(_SIGMA, _AMPLITUDE, "x.y")
            ),
            spectrafit_core.ResultWarning.model_construct(kind=_FUTURE, message="no names here"),
        ],
    )
    stated, absent = engine_warnings(names, result, set(names))
    assert stated.parameters == (_AMPLITUDE, _SIGMA)
    assert absent.parameters == ()


def test_unknown_kind_does_not_end_the_fit_nor_withhold_a_standard_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_fit(monkeypatch, _Reply(stderr=0.5, warnings=[_future_warning()]))
    outcome = CoreEngine().solve(_solve())
    assert outcome.success
    (warning,) = outcome.warnings
    assert (warning.kind, warning.engine_kind) == ("other", _FUTURE)
    varied = [p for p in outcome.parameters if p.vary]
    assert varied
    assert all(p.engine_sigma == 0.5 for p in varied)
    assert [(m.name, m.reason) for m in outcome.missing_sigma] == [(_INTERCEPT, "fixed")]


def test_unknown_kind_beside_a_known_one_withholds_only_for_the_known_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    known = spectrafit_core.ResultWarning(
        kind="parameter_unidentified", message=f"not determined: {_AMPLITUDE}; no correct digit"
    )
    _stub_fit(monkeypatch, _Reply(stderr=0.5, warnings=[known, _future_warning()]))
    outcome = CoreEngine().solve(_solve())
    by_name = {p.name: p.engine_sigma for p in outcome.parameters}
    assert by_name[_AMPLITUDE] is None
    assert by_name[_CENTER] == 0.5
    assert [w.kind for w in outcome.warnings] == ["rank_deficient", "other"]


def test_unknown_kind_reaches_result_report_batch_row_and_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_fit(monkeypatch, _Reply(stderr=0.5, warnings=[_future_warning()]))
    result = fit_spectrum(_solve())
    assert result.outcome.success
    shown = [(w.kind, w.message) for w in result.shown_warnings if w.kind == "other"]
    assert shown == [("other", f"{_FUTURE}: {_FUTURE_SAID}")]
    report = build_report(result, title="t")
    assert [(w.kind, w.message) for w in report.warnings if w.kind == "other"] == shown
    assert f"{_FUTURE}: {_FUTURE_SAID}" in render_markdown(report)
    assert f"{_FUTURE}: {_FUTURE_SAID}" in render_json(report)
    status, reason = _verdict(result)
    assert status == "warning"
    assert reason is not None
    assert f"{_FUTURE}: {_FUTURE_SAID}" in reason
    stored = result.model_dump(mode="json")["outcome"]["warnings"][0]
    assert stored["engine_kind"] == _FUTURE
    assert result.model_validate_json(result.model_dump_json()) == result
    _stub_fit(monkeypatch, _Reply(stderr=0.5))
    assert fit_spectrum(_solve()).sigmas == result.sigmas


def test_unknown_kind_reaches_a_batch_row(monkeypatch: pytest.MonkeyPatch) -> None:
    request = _solve()
    _stub_fit(monkeypatch, _Reply(stderr=0.5, warnings=[_future_warning()]))
    row = run_batch(
        [BatchItem(label="one", data=request.data)], request.model, settings=request.settings
    ).rows[0]
    assert row.status == "warning"
    assert row.result is not None
    (warning,) = row.result.outcome.warnings
    assert (warning.kind, warning.engine_kind, warning.message) == (
        "other",
        _FUTURE,
        _FUTURE_SAID,
    )


def test_unknown_kind_with_an_empty_core_message_still_ends_normally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    silent = spectrafit_core.ResultWarning.model_construct(kind=_FUTURE, message="")
    _stub_fit(monkeypatch, _Reply(stderr=0.5, warnings=[silent]))
    (warning,) = CoreEngine().solve(_solve()).warnings
    assert (warning.kind, warning.engine_kind) == ("other", _FUTURE)
    assert warning.message == f"core gave no message for {_FUTURE}"


def test_unknown_kind_known_kinds_store_no_engine_kind_and_other_needs_one() -> None:
    assert "engine_kind" not in EngineWarning(kind="no_dof", message="m").model_dump()
    with pytest.raises(ValidationError, match="carries the engine's kind"):
        EngineWarning(kind="other", message="m")
    with pytest.raises(ValidationError, match="carries the engine's kind"):
        EngineWarning(kind="no_dof", message="m", engine_kind="x")
    with pytest.raises(ValidationError):
        EngineWarning(kind="other", message="m", engine_kind="")


@pytest.mark.parametrize(
    ("covariance", "dof"),
    [
        (None, None),
        ([], 10),
        ([[1.0, 0.0], [0.0, 2.0]], 8),
        ([[1.0, None], [None, None]], 9),
        ([[1.0, 0.0], [0.0, 0.0]], 9),
    ],
    ids=["no covariance", "no free parameter", "full rank", "null direction", "zero variance"],
)
def test_the_engine_states_degrees_of_freedom_only_with_a_covariance(
    covariance: list[list[float | None]] | None, dof: int | None
) -> None:
    """Without a covariance core divided nothing, so there is no number."""
    result = spectrafit_core.FitResult(
        parameters={n: spectrafit_core.ParameterResult(value=1.0) for n in (_CENTER, _SIGMA)},
        covariance=covariance,
    )
    assert covariance_dof(result, 10) == dof


def test_a_fit_stopped_before_its_minimum_has_no_error_and_says_why() -> None:
    """Core gives no error away from a minimum; more iterations give all."""
    x = np.linspace(-5.0, 5.0, 101)
    noise = np.random.default_rng(0).normal(0.0, 0.01, x.size)
    y = 2.0 * np.exp(-0.5 * ((x - 0.4) / 0.7) ** 2) + 0.5 + noise
    data = FitData(
        x=tuple(x.tolist()), y=tuple(y.tolist()), sigma=None, axis_unit="1", value_unit="1"
    )
    stopped, done = (
        fit_spectrum(FitRequest(model=_model(), data=data, settings=LmSettings(iteration_limit=n)))
        for n in (1, 200)
    )
    assert not stopped.outcome.success
    assert (stopped.outcome.covariance, stopped.outcome.covariance_dof) == (None, None)
    varied = [p for p in stopped.outcome.parameters if p.vary]
    assert varied
    assert {p.engine_sigma for p in varied} == {None}
    assert {stopped.outcome.sigma_reason(p.name) for p in varied} == {"no_covariance"}
    assert done.outcome.success
    assert done.outcome.covariance_dof == x.size - len(varied)
    assert all(p.engine_sigma is not None for p in done.outcome.parameters if p.vary)


@pytest.mark.parametrize(
    ("stationary", "named"),
    [(True, (_AMPLITUDE, _CENTER)), (False, (_AMPLITUDE,)), (None, (_AMPLITUDE, _CENTER))],
    ids=["stationary", "not stationary", "not judged"],
)
def test_a_missing_error_marks_a_warning_only_at_a_stationary_point(
    *, stationary: bool | None, named: tuple[str, ...]
) -> None:
    """Away from a minimum every error is missing, so only the stated name belongs to it."""
    said = spectrafit_core.ResultWarning(
        kind="parameter_unidentified",
        message=f"not determined: {_AMPLITUDE}; no correct digit",
        parameters=(_AMPLITUDE,),
    )
    judged = None
    if stationary is not None:
        judged = spectrafit_core.Stationarity(
            gn_decrease_rel=0.0 if stationary else 1.0,
            tolerance=1e-6,
            zero_residual=False,
            stationary=stationary,
        )
    result = spectrafit_core.FitResult(
        parameters={n: spectrafit_core.ParameterResult(value=1.0) for n in (_AMPLITUDE, _CENTER)},
        warnings=[said],
        stationarity=judged,
    )
    (warning,) = engine_warnings((_AMPLITUDE, _CENTER), result, {_AMPLITUDE, _CENTER})
    assert warning.parameters == named
