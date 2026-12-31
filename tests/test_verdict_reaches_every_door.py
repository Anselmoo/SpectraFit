"""A T0 verdict reason reaches every door a user reads a fit through.

The gate counts a T0 verdict reason as a signal only because the user sees it. Three probes whose
verdict names one reason while the engine warns about nothing: a stray Gaussian with a
fixed centre on flat noise (``component_not_significant``; with a fixed centre the drop-one test
does not run, so it does not depend on gate sampling), D1 replicate 197
(``component_not_required``, dchi2 7.25; as in most fits of D1 the error bars of the peak without
a cause are bad too, so ``shifted_estimates`` stands beside it) and D3 replicate 0
(``vertex_undefined``, a curvature of 1.9 standard errors). The reason must show
in the report's warnings and its JSON, in the notebook view, in the CLI's plain text and in the JSON
that ``--json`` and the MCP tool return.
"""

import functools
import json

import numpy as np
import pytest

from spectrafit.cli._adapter import _number_lines
from spectrafit.fitting import (
    FitData,
    FitRequest,
    FitResult,
    IdentifiabilityWarning,
    fit_spectrum,
)
from spectrafit.fitting.vertex import undefined_vertices
from spectrafit.model.components import ConstantBackground, FitModel, GaussianPeak, ParameterSpec
from spectrafit.notebook import RESPONSE_MIME, mime_bundle
from spectrafit.project.uncertainty import T0Diagnostics, VerdictReason, reason_message
from spectrafit.report.build import build_report, report_warnings
from spectrafit.synthetic.gate import t0_current
from spectrafit.synthetic.gate_cases import case_request

REASONS: tuple[VerdictReason, ...] = (
    "component_not_significant",
    "component_not_required",
    "vertex_undefined",
)
"""The probed reasons, one fit each."""


def _fixed_stray() -> FitResult:
    """Fit a real Gaussian plus a stray Gaussian with a fixed centre on flat noise.

    Data: x = 0..100 in 201 points, a constant 10 and a Gaussian of area 100, centre 50, width 4,
    plus normal noise of sigma 1 from ``default_rng(7)``, sigma 1 given. The stray (width 4,
    centre fixed at 20) gets only ``component_not_significant``.

    Returns:
        FitResult: The result of `fit_spectrum`.
    """
    x = np.linspace(0.0, 100.0, 201)
    truth = 10.0 + 100.0 / (4.0 * np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * ((x - 50.0) / 4.0) ** 2)
    y = truth + np.random.default_rng(7).normal(0.0, 1.0, x.size)
    data = FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=tuple(1.0 for _ in range(x.size)),
        axis_unit="1",
        value_unit="1",
    )
    model = FitModel(
        components=(
            ConstantBackground(id="bg", c=ParameterSpec(value=10.0)),
            GaussianPeak(
                id="peak",
                amplitude=ParameterSpec(value=100.0, min=0.0),
                center=ParameterSpec(value=50.0),
                sigma=ParameterSpec(value=4.0, min=0.5),
            ),
            GaussianPeak(
                id="stray",
                amplitude=ParameterSpec(value=0.5),
                center=ParameterSpec(value=20.0, vary=False),
                sigma=ParameterSpec(value=4.0, vary=False),
            ),
        )
    )
    return fit_spectrum(FitRequest(model=model, data=data))


@functools.cache
def _verdict_only(reason: VerdictReason) -> FitResult:
    """Return the probe whose only reason is ``reason``.

    Args:
        reason (VerdictReason): One of `REASONS`.

    Returns:
        FitResult: A converged fit without an endpoint warning whose T0 verdict carries exactly
            that reason, and for ``component_not_required`` the shift of the estimates; what the
            identifiability lint said before the fit may be there, and for
            ``vertex_undefined`` core's own doubt about the position of the vertex.
    """
    if reason == "component_not_significant":
        result = _fixed_stray()
    elif reason == "vertex_undefined":
        result = fit_spectrum(case_request("D3", 0, "absolute"))
    else:
        result = fit_spectrum(case_request("D1", 197, "absolute"))
    beside = ("shifted_estimates",) if reason == "component_not_required" else ()
    assert result.uncertainty.verdict.reasons == (reason, *beside)
    doubts = tuple(w for w in result.warnings if not isinstance(w, IdentifiabilityWarning))
    assert doubts[: len(result.outcome.warnings)] == result.outcome.warnings
    assert tuple(w.kind for w in doubts[len(result.outcome.warnings) :]) == beside
    expected = ["parameter_poorly_determined"] if reason == "vertex_undefined" else []
    assert [w.kind for w in result.outcome.warnings] == expected
    assert result.outcome.success
    return result


def _message(result: FitResult, reason: VerdictReason) -> str:
    """Return the plain sentence of the reason for this fit, as `reason_message` writes it.

    Args:
        result (FitResult): The fit.
        reason (VerdictReason): The reason.

    Returns:
        str: The sentence, with the measured drops for ``component_not_required`` and the
            curvatures for ``vertex_undefined``.
    """
    diagnostics = result.uncertainty.diagnostics
    drops = diagnostics.not_required if isinstance(diagnostics, T0Diagnostics) else ()
    vertices = undefined_vertices(result.uncertainty, result.request.model)
    return reason_message(reason, drops, vertices)


@pytest.mark.parametrize("reason", REASONS)
def test_the_report_carries_the_reason_as_a_warning_with_its_message(reason: VerdictReason) -> None:
    result = _verdict_only(reason)
    report = build_report(result, title="verdict")
    shown = {(w.kind, w.message) for w in report.warnings}
    assert (reason, _message(result, reason)) in shown
    dumped = json.loads(report.model_dump_json())
    assert reason in {w["kind"] for w in dumped["warnings"]}


@pytest.mark.parametrize("reason", REASONS)
def test_the_notebook_view_shows_the_reason(reason: VerdictReason) -> None:
    bundle = mime_bundle(_verdict_only(reason))
    assert bundle is not None
    assert reason in bundle.plain
    assert reason in bundle.html
    shown = json.loads(bundle.data()[RESPONSE_MIME])
    assert reason in json.dumps(shown)


@pytest.mark.parametrize("reason", REASONS)
def test_the_cli_plain_text_prints_the_warning_after_the_numbers(reason: VerdictReason) -> None:
    result = _verdict_only(reason)
    for output in (result, build_report(result, title="verdict")):
        lines = _number_lines(output)
        assert "warnings" in lines
        start = lines.index("warnings")
        assert lines.index("parameters") < start
        assert f"  {reason}: {_message(result, reason)}" in lines[start:]


@pytest.mark.parametrize("reason", REASONS)
def test_the_json_of_the_cli_and_the_mcp_tool_names_the_reason(reason: VerdictReason) -> None:
    dumped = json.loads(_verdict_only(reason).model_dump_json())
    assert reason in dumped["uncertainty"]["verdict"]["reasons"]


@pytest.mark.parametrize("reason", REASONS)
def test_the_gate_counts_exactly_what_the_report_shows(reason: VerdictReason) -> None:
    result = _verdict_only(reason)
    shown = {w.kind for w in report_warnings(result)}
    signals = set(t0_current(result).signals)
    assert reason in shown
    assert reason in signals
    assert set(result.uncertainty.verdict.reasons) <= shown
