"""The stationarity check through the public fit path: fit, report, render.

Every case goes `fit_spectrum` -> `build_report` -> `render_markdown`, `render_html` or
`render_json`; no `FitResult` is built by hand. The data are seeded synthetic: two Gaussians on a
linear background with a known sigma. A wrapper engine that delegates to `CoreEngine` records what
the check evaluates and can replace the covariance or break the model, so what the check reads can
be shown from outside. The exclusion of shape parameters is covered in tests/test_stationarity.py.
"""

import ast
import importlib.util
import subprocess
import sys
from collections.abc import Callable, Mapping
from functools import cache
from pathlib import Path
from typing import Literal, override

import numpy as np
import pytest
from pydantic import ValidationError
from tests.batch_fixtures import is_drop_one_refit

from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting.engine import Vector
from spectrafit.fitting.run import _tested_components, fit_spectrum
from spectrafit.fitting.types import (
    ActiveBound,
    BoundSide,
    DifferenceKind,
    EngineInfo,
    EngineOutcome,
    FitData,
    FitError,
    FitRequest,
    FitResult,
    TrfSettings,
)
from spectrafit.model.components import (
    FitModel,
    GaussianPeak,
    LinearBackground,
    ParameterSpec,
    get,
    parameter_specs,
    qualified,
)
from spectrafit.project.uncertainty import Covariance
from spectrafit.report.build import build_report
from spectrafit.report.model import FitStatistics, Report, ReportError
from spectrafit.report.renderers import render_html, render_json, render_markdown

SEED = 20261122
NOISE = 0.1
STOPPED_SHORT = 2
"""Core's budget is max_iterations * (n_free + 1) evaluations: 18 here, short of the optimum."""
CONVERGED = 200
"""The default budget, enough for the far start to converge."""
GARBAGE = 1e30

type NanMode = Literal["none", "everywhere", "away"]
"""Where the wrapper engine's model is NaN once it has solved: nowhere, everywhere, or at every
point other than its own endpoint."""

type Start = tuple[float, float, float, float, float, float]
"""Start of the two peaks: amplitude, center, sigma of the first, then of the second."""

FAR_START: Start = (5.0, 45.0, 20.0, 5.0, 50.0, 10.0)
NEAR_START: Start = (8.0, 31.0, 7.0, 5.0, 64.0, 2.5)


def _spec(value: float, *, lower: float | None = None, upper: float | None = None) -> ParameterSpec:
    """Return a free parameter spec.

    Args:
        value (float): Start value.
        lower (float | None): Lower bound; None for none.
        upper (float | None): Upper bound; None for none.

    Returns:
        ParameterSpec: The spec.
    """
    return ParameterSpec(value=value, min=lower, max=upper)


def _model(
    start: Start = FAR_START,
    *,
    sigma2: ParameterSpec | None = None,
    amplitude2: ParameterSpec | None = None,
) -> FitModel:
    """Return a linear background and two Gaussians, 8 free parameters.

    Args:
        start (Start): Start values of the two peaks.
        sigma2 (ParameterSpec | None): Replaces the width of the second peak.
        amplitude2 (ParameterSpec | None): Replaces the amplitude of the second peak.

    Returns:
        FitModel: The model in the order ``bg``, ``g1``, ``g2``.
    """
    a1, c1, s1, a2, c2, s2 = start
    return FitModel(
        components=(
            LinearBackground(id="bg", slope=_spec(0.0), intercept=_spec(0.0)),
            GaussianPeak(id="g1", amplitude=_spec(a1), center=_spec(c1), sigma=_spec(s1)),
            GaussianPeak(
                id="g2",
                amplitude=amplitude2 or _spec(a2),
                center=_spec(c2),
                sigma=sigma2 or _spec(s2),
            ),
        )
    )


@cache
def _data() -> FitData:
    """Return the seeded synthetic spectrum with a known sigma.

    Returns:
        FitData: 201 points on 0 to 100; peaks at 30 (height 10, width 8) and 65 (height 6,
            width 3) on ``1 + 0.02 x``, Gaussian noise of standard deviation 0.1.
    """
    x = np.linspace(0.0, 100.0, 201)
    truth = (
        1.0
        + 0.02 * x
        + 10.0 * np.exp(-0.5 * ((x - 30.0) / 8.0) ** 2)
        + 6.0 * np.exp(-0.5 * ((x - 65.0) / 3.0) ** 2)
    )
    y = truth + np.random.default_rng(SEED).normal(0.0, NOISE, x.size)
    return FitData(
        x=tuple(x), y=tuple(y), sigma=tuple(np.full(x.size, NOISE)), axis_unit="1", value_unit="1"
    )


class _WrapEngine:
    """Delegates to `CoreEngine`, records every evaluation and can sabotage what the check reads.

    Attributes:
        calls (list[dict[str, float]]): Every mapping the check passed to `evaluate`, in order.
        solves (int): How often `solve` ran for the fit itself.
        refits (int): How often `solve` ran for a drop-one refit; such a refit is
            solved by core unchanged and does not move the recorded endpoint.
    """

    def __init__(self, *, garbage: bool = False, nan: NanMode = "none") -> None:
        """Keep the sabotage settings.

        Args:
            garbage (bool): Replace the covariance and every standard error of the outcome.
            nan (NanMode): Where `evaluate` returns NaN once `solve` has returned.
        """
        self._inner = CoreEngine()
        self._garbage = garbage
        self._nan: NanMode = nan
        self._endpoint: dict[str, float] | None = None
        self.calls: list[dict[str, float]] = []
        self.solves = 0
        self.refits = 0

    @property
    def info(self) -> EngineInfo:
        """Return the wrapped engine's identity.

        Returns:
            EngineInfo: Name and version of `CoreEngine`.
        """
        return self._inner.info

    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        """Record the call, then evaluate with core, or return NaN where told to.

        Args:
            model (FitModel): The model.
            data (FitData): The abscissa.
            values (Mapping[str, float]): A value for every parameter.

        Returns:
            Vector: The model at ``data.x``; all NaN where the NaN mode says so.
        """
        self.calls.append(dict(values))
        broken = self._endpoint is not None and (
            self._nan == "everywhere" or (self._nan == "away" and dict(values) != self._endpoint)
        )
        if broken:
            return np.full(len(data.x), np.nan)
        return self._inner.evaluate(model, data, values)

    def solve(self, request: FitRequest) -> EngineOutcome:
        """Solve with core, then optionally replace the covariance and standard errors.

        Args:
            request (FitRequest): Model, data and settings.

        Returns:
            EngineOutcome: Core's outcome, or the same outcome with a garbage covariance.
        """
        if is_drop_one_refit(request):
            self.refits += 1
            return self._inner.solve(request)
        self.solves += 1
        outcome = self._inner.solve(request)
        self._endpoint = {p.name: p.value for p in outcome.parameters}
        if not self._garbage:
            return outcome
        names = tuple(p.name for p in outcome.parameters if p.vary)
        matrix = tuple(
            tuple(GARBAGE if row == column else 0.0 for column in range(len(names)))
            for row in range(len(names))
        )
        return outcome.model_copy(
            update={
                "covariance": Covariance(names=names, matrix=matrix),
                "parameters": tuple(
                    p.model_copy(update={"engine_sigma": GARBAGE if p.vary else None})
                    for p in outcome.parameters
                ),
                "missing_sigma": tuple(m for m in outcome.missing_sigma if m.name not in names),
            }
        )


def _fit(
    max_iterations: int = CONVERGED,
    *,
    model: FitModel | None = None,
    engine: _WrapEngine | None = None,
) -> FitResult:
    """Fit the seeded case through the public entry point.

    Args:
        max_iterations (int): Core's budget, in units of n_free + 1 evaluations.
        model (FitModel | None): The model; None uses the far start without bounds.
        engine (_WrapEngine | None): The engine; None uses spectrafit-core.

    Returns:
        FitResult: The fit and its stationarity check.
    """
    request = FitRequest(
        model=_model() if model is None else model,
        data=_data(),
        settings=TrfSettings(iteration_limit=max_iterations),
    )
    return fit_spectrum(request, engine=engine)


def _report(result: FitResult) -> Report:
    """Build the report of a result.

    Args:
        result (FitResult): The fit.

    Returns:
        Report: The report of the library door.
    """
    return build_report(result, title="stationarity case")


@cache
def _failing() -> FitResult:
    """Return the endpoint core stops short at on the small budget.

    Returns:
        FitResult: The fit; its check fails.
    """
    return _fit(STOPPED_SHORT)


@cache
def _passing() -> FitResult:
    """Return the same case polished to a stationary point.

    Returns:
        FitResult: The fit; its check passes.
    """
    return _fit(CONVERGED)


def _markdown_row(*cells: str) -> str:
    """Write a Markdown table row the way `render_markdown` does for plain text.

    Args:
        *cells (str): Cell text without characters that Markdown needs escaped.

    Returns:
        str: ``| a | b |``.
    """
    return "| " + " | ".join(cells) + " |"


def _html_row(*cells: str) -> str:
    """Write an HTML table row the way `render_html` does for plain text.

    Args:
        *cells (str): Cell text without characters that HTML needs escaped.

    Returns:
        str: ``<tr><td>a</td><td>b</td></tr>``.
    """
    return "<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>"


def _statistics_rows(result: FitResult) -> tuple[tuple[str, str], ...]:
    """List the stationarity facts as the human renderings write them.

    Args:
        result (FitResult): The fit.

    Returns:
        tuple[tuple[str, str], ...]: Field and text for value, tolerance and verdict.
    """
    check = result.stationarity
    return (
        ("predicted_decrease", repr(check.predicted_decrease)),
        ("tau", repr(check.tau)),
        ("stationarity_passed", str(check.passed)),
    )


def test_endpoint_stopped_by_a_small_budget_is_flagged_in_the_report() -> None:
    """A small budget stops short: the report warns, fails the check and says so in Markdown."""
    result = _failing()
    report = _report(result)
    assert "non_stationary_endpoint" in [w.kind for w in report.warnings]
    assert report.statistics.stationarity_passed is False
    assert report.statistics.predicted_decrease > report.statistics.tau
    markdown = render_markdown(report)
    assert _markdown_row("stationarity_passed", "False") in markdown
    assert any(line.startswith("| non_stationary_endpoint | ") for line in markdown.splitlines())


def test_the_same_case_polished_to_a_stationary_point_passes() -> None:
    """With the default budget the endpoint is stationary: no warning, the check passes."""
    report = _report(_passing())
    assert report.statistics.stationarity_passed is True
    assert report.statistics.predicted_decrease <= report.statistics.tau
    assert "non_stationary_endpoint" not in [w.kind for w in report.warnings]
    assert _markdown_row("stationarity_passed", "True") in render_markdown(report)


@pytest.mark.parametrize("make", [_failing, _passing], ids=["failing", "passing"])
def test_every_report_shows_value_tolerance_label_and_verdict(
    make: Callable[[], FitResult],
) -> None:
    """Report.statistics and the Markdown, HTML and JSON renderings carry the facts of the check."""
    result = make()
    check = result.stationarity
    report = _report(result)
    statistics = report.statistics
    assert statistics.predicted_decrease == check.predicted_decrease
    assert statistics.tau == check.tau
    assert statistics.stationarity_passed is check.passed
    markdown, page = render_markdown(report), render_html(report)
    for field, text in _statistics_rows(result):
        assert _markdown_row(field, text) in markdown.splitlines()
        assert _html_row(field, text) in page
    assert "tau_status" not in markdown
    assert "tau_status" not in page
    document = render_json(report)
    assert Report.model_validate_json(document).statistics == statistics
    assert "tau_status" not in document
    assert f'"stationarity_passed": {str(check.passed).lower()}' in document


@pytest.mark.parametrize("max_iterations", [STOPPED_SHORT, CONVERGED])
def test_a_garbage_covariance_leaves_the_stationarity_block_unchanged(
    max_iterations: int,
) -> None:
    """The check reads the model only: a replaced covariance and standard errors change nothing."""
    honest, sabotaged = _WrapEngine(), _WrapEngine(garbage=True)
    reference = _fit(max_iterations, engine=honest)
    garbled = _fit(max_iterations, engine=sabotaged)
    assert garbled.outcome.covariance != reference.outcome.covariance
    assert garbled.outcome.covariance is not None
    assert garbled.outcome.covariance.matrix[0][0] == GARBAGE
    assert garbled.stationarity == reference.stationarity
    assert reference.stationarity == _fit(max_iterations).stationarity
    assert (honest.solves, sabotaged.solves) == (1, 1)
    tested = len(_tested_components(reference.request.model))
    assert (honest.refits, sabotaged.refits) == (tested, tested)
    assert sabotaged.calls == honest.calls
    assert len(sabotaged.calls) > 1


def _imported_modules(source: str) -> set[str]:
    """List the modules a source file imports, by dotted name.

    Args:
        source (str): Python source text.

    Returns:
        set[str]: The module of every ``import`` and ``from ... import``.
    """
    modules: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
    return modules


def test_the_stationarity_module_never_imports_spectrafit_core() -> None:
    """Neither the source of the check and its parts nor a fresh import reaches the extension."""
    parts = ("stable_algebra", "difference_steps", "linearisation", "stationarity_text")
    for part in (*parts, "stationarity"):
        spec = importlib.util.find_spec(f"spectrafit.fitting.{part}")
        assert spec is not None
        assert spec.origin is not None
        imported = _imported_modules(Path(spec.origin).read_text(encoding="utf-8"))
        assert not [name for name in imported if name.split(".")[0] == "spectrafit_core"], part
        assert "spectrafit.fitting._core" not in imported, part
    code = (
        "import sys, spectrafit.fitting.stationarity\n"
        "sys.exit(1 if 'spectrafit_core' in sys.modules else 0)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], check=False)  # noqa: S603  # fixed argv
    assert result.returncode == 0


def _in_box(model: FitModel, values: Mapping[str, float]) -> bool:
    """Return whether every parameter lies inside its bounds.

    Args:
        model (FitModel): The model.
        values (Mapping[str, float]): A value for every parameter.

    Returns:
        bool: True when no value is below its minimum or above its maximum.
    """
    return all(
        (spec.min is None or values[name] >= spec.min)
        and (spec.max is None or values[name] <= spec.max)
        for name, spec in parameter_specs(model)
    )


@pytest.mark.parametrize(
    ("param", "bound", "side", "kind"),
    [
        ("sigma", 4.0, "lower", "one_sided_lower"),
        ("amplitude", 5.0, "upper", "one_sided_upper"),
    ],
    ids=["sigma_at_lower_bound", "amplitude_at_upper_bound"],
)
def test_a_parameter_pinned_at_a_bound_is_differenced_one_sided_inside_the_box(
    param: str, bound: float, side: BoundSide, kind: DifferenceKind
) -> None:
    """The fit pins a parameter at its bound; no value the check evaluates leaves the box.

    The inward difference point is the evaluated value nearest the endpoint. A capped
    amplitude is also evaluated at 0, which probes the component's contribution,
    so the smallest value seen is not the difference point.
    """
    if side == "lower":
        model = _model(NEAR_START, sigma2=_spec(4.5, lower=bound))
    else:
        model = _model(NEAR_START, amplitude2=_spec(4.0, upper=bound))
    name = qualified(get(model, "g2", GaussianPeak), param)
    engine = _WrapEngine()
    result = _fit(model=model, engine=engine)
    endpoint = {p.name: p.value for p in result.outcome.parameters}
    assert endpoint[name] == pytest.approx(bound, abs=1e-12)
    assert ActiveBound(name=name, side=side) in result.stationarity.active
    rule = {r.name: r for r in result.stationarity.rules}[name]
    assert rule.kind == kind
    assert rule.step > 0.0
    assert engine.calls
    assert all(_in_box(model, call) for call in engine.calls)
    seen = {call[name] for call in engine.calls}
    inward = min(seen - {endpoint[name]}, key=lambda value: abs(value - endpoint[name]))
    assert inward == pytest.approx(bound + rule.step if side == "lower" else bound - rule.step)
    assert (min(seen) if side == "lower" else max(seen)) == endpoint[name]
    rows = {row.name: row for row in _report(result).parameters}
    assert rows[name].at_bound == side


def test_no_sigma_and_no_degrees_of_freedom_raises_before_the_engine_runs() -> None:
    """Eight points for eight free parameters without sigma: FitError, the engine never ran."""
    data = _data()
    eight = FitData(x=data.x[:200:25], y=data.y[:200:25], axis_unit="1", value_unit="1")
    engine = _WrapEngine()
    request = FitRequest(model=_model(), data=eight)
    with pytest.raises(FitError, match="8 points for 8 free parameters without sigma"):
        fit_spectrum(request, engine=engine)
    assert engine.solves == 0


def test_no_degrees_of_freedom_with_sigma_still_gives_a_checked_result() -> None:
    """The refusal needs both: with sigma the check is in chi2 units and the fit returns."""
    data = _data()
    assert data.sigma is not None
    eight = FitData(
        x=data.x[:200:25],
        y=data.y[:200:25],
        sigma=data.sigma[:200:25],
        axis_unit="1",
        value_unit="1",
    )
    result = fit_spectrum(FitRequest(model=_model(), data=eight))
    assert result.stationarity.dof == 0
    assert result.stationarity.decrease_kind == "delta_chi2"


@pytest.mark.parametrize("nan", ["everywhere", "away"])
def test_a_model_that_is_not_finite_where_the_check_evaluates_it_raises(nan: NanMode) -> None:
    """NaN at the endpoint or at a difference step: FitError, never a result without the check."""
    engine = _WrapEngine(nan=nan)
    with pytest.raises(FitError, match="not finite") as caught:
        _fit(engine=engine)
    assert caught.value.next_step
    assert engine.solves == 1
    assert engine.calls


class _ClaimsSuccessEngine(_WrapEngine):
    """Core on the small budget, but the outcome claims success with a convergence message."""

    @override
    def solve(self, request: FitRequest) -> EngineOutcome:
        """Solve with core, then claim success.

        Args:
            request (FitRequest): Model, data and settings.

        Returns:
            EngineOutcome: Core's endpoint labelled as converged.
        """
        outcome = super().solve(request)
        return outcome.model_copy(update={"success": True, "message": "converged_ftol"})


def test_a_success_claim_at_a_non_stationary_endpoint_is_flagged_in_the_report() -> None:
    """The engine's success flag is not trusted: the report still fails the check and warns."""
    report = _report(_fit(STOPPED_SHORT, engine=_ClaimsSuccessEngine()))
    assert report.statistics.success is True
    assert report.statistics.stationarity_passed is False
    assert report.statistics.predicted_decrease > report.statistics.tau
    assert "non_stationary_endpoint" in [w.kind for w in report.warnings]
    assert any(
        line.startswith("| non_stationary_endpoint | ")
        for line in render_markdown(report).splitlines()
    )


def test_a_result_with_its_warning_removed_is_refused_by_the_report() -> None:
    """A `model_copy` skips validation; the report builder validates the result again."""
    tampered = _failing().model_copy(update={"warnings": ()})
    with pytest.raises(ReportError, match="not consistent"):
        _report(tampered)


def test_a_result_whose_check_was_flipped_to_passed_is_refused_by_the_report() -> None:
    """A flipped verdict with predicted decrease above tau never reaches a report."""
    result = _failing()
    flipped = result.stationarity.model_copy(update={"passed": True})
    tampered = result.model_copy(update={"stationarity": flipped, "warnings": ()})
    with pytest.raises(ReportError, match="not consistent"):
        _report(tampered)


def test_report_statistics_must_agree_with_the_check() -> None:
    """`stationarity_passed` is `predicted_decrease <= tau`, in either direction."""
    statistics = _report(_failing()).statistics
    with pytest.raises(ValidationError, match="stationarity_passed"):
        FitStatistics.model_validate({**statistics.model_dump(), "stationarity_passed": True})
    passing = _report(_passing()).statistics
    with pytest.raises(ValidationError, match="stationarity_passed"):
        FitStatistics.model_validate({**passing.model_dump(), "stationarity_passed": False})


def test_a_tampered_report_document_is_refused_on_load() -> None:
    """A rendered JSON report edited to say the check passed does not load."""
    document = render_json(_report(_failing()))
    assert '"stationarity_passed":false' in document.replace(" ", "")
    tampered = document.replace('"stationarity_passed": false', '"stationarity_passed": true')
    tampered = tampered.replace('"stationarity_passed":false', '"stationarity_passed":true')
    assert tampered != document
    with pytest.raises(ValidationError, match="stationarity_passed"):
        Report.model_validate_json(tampered)
