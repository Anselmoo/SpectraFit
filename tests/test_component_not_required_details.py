"""Further checks of the component_not_required warning.

A component the data do not need warns ``component_not_required``.

For every component with a declared amplitude and a free centre, the fit is refitted
without it from the endpoint of the other parameters; ``dchi2 = (chi2 without k - chi2 at the
endpoint) / s^2`` with ``s^2 = 1`` when sigma is given. The T0 verdict gets
``component_not_required`` when ``dchi2 < 20.65``. The Wald test and its reason
``component_not_significant`` stay as they are. The reason's plain sentence reaches
``FitResult.shown_warnings`` and states the component, the measured dchi2 and the threshold
20.65. A component with a fixed centre is not tested.

Every test goes through `fit_spectrum`, the entry the coverage gate uses. The D1, G1 and G3
replicates come from `case_request` of the gate cases at base seed 20261107, absolute row.
Drop-one dchi2 measured on darwin-arm64: D1 replicate 197 7.25 and 372 5.37 (both components; the
Wald test flags neither fit), D1 replicate 0 1.55 (the Wald test flags it too); G3 replicates 0 to 3
242 to 304 (a right fit at full shoulder amplitude).
"""

import math
import re
import sys
from collections.abc import Mapping
from typing import Final, Literal

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from spectrafit.assess import covariance as covariance_module
from spectrafit.assess import t0_covariance
from spectrafit.fitting import FitData, FitRequest, FitResult, fit_spectrum
from spectrafit.fitting import run as run_module
from spectrafit.fitting.engine import Engine, Vector, default_engine
from spectrafit.fitting.run import _tested_components, drop_one_dchi2
from spectrafit.fitting.t0 import component_requirement
from spectrafit.fitting.types import EngineInfo, EngineOutcome, FitError
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    OffsetTie,
    ParameterSpec,
    QuadraticBackground,
    TaucEdge,
)
from spectrafit.project.uncertainty import (
    NOT_REQUIRED_THRESHOLD,
    ComponentDrop,
    ProfileDiagnostics,
    T0Diagnostics,
    UncertaintyResult,
    Verdict,
    not_required,
    reason_message,
)
from spectrafit.report.build import build_report
from spectrafit.synthetic.gate import t0_current
from spectrafit.synthetic.gate_cases import CaseName, case_request

REASON: Final[str] = "component_not_required"
"""The verdict reason of the drop-one test."""

THRESHOLD_TEXT: Final[str] = "20.65"
"""The threshold T on dchi2 as the plain sentence states it."""

BASE_SEED: Final[int] = 20261107
"""The gate's default base seed, at which the replicates were measured."""

DCHI2_TOLERANCE: Final[float] = 0.06
"""How far the stated dchi2 may lie from the darwin-arm64 value (rounding and platform)."""

_DCHI2_CLAUSE: Final = re.compile(
    r"component\s+[`'\"]?(?P<component>[\w.-]+?)[`'\"]?\s+and refitting worsens chi2 by only\s+"
    r"(?P<dchi2>[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
)
"""The dchi2 clause of the warning's plain sentence: the component and the rise stated for it."""

STRAY_DCHI2: Final[float] = 2.584
"""The drop-one dchi2 of the free-centre stray, measured on darwin-arm64."""

STRAY_TOLERANCE: Final[float] = 0.01
"""How far the stated or stored stray dchi2 may lie from `STRAY_DCHI2` (two-decimal rounding)."""


def _gate_fit(case: CaseName, replicate: int) -> FitResult:
    """Fit one replicate of a gate case on the absolute row at `BASE_SEED`.

    Args:
        case (CaseName): The gate case, ``D1``, ``G1`` or ``G3``.
        replicate (int): The replicate.

    Returns:
        FitResult: The result of `fit_spectrum`.
    """
    request = case_request(case, replicate, "absolute", base_seed=BASE_SEED)
    return fit_spectrum(request)


def _required_messages(result: FitResult) -> str:
    """Return the joined messages of every shown ``component_not_required`` warning.

    One warning per component or one for all are both accepted: the test reads the joined text.

    Args:
        result (FitResult): The fit.

    Returns:
        str: The messages joined by a newline; empty when there is none.
    """
    return "\n".join(w.message for w in result.shown_warnings if w.kind == REASON)


def _stated_dchi2(message: str) -> dict[str, float]:
    """Return the dchi2 the message states for each component, read from its dchi2 clause only.

    Args:
        message (str): The text.

    Returns:
        dict[str, float]: The stated rise by component id; empty without such a clause.
    """
    return {m["component"]: float(m["dchi2"]) for m in _DCHI2_CLAUSE.finditer(message)}


@pytest.mark.parametrize(("replicate", "dchi2"), [(197, 7.25), (372, 5.37)])
def test_a_silent_wrong_d1_split_states_its_measured_dchi2(replicate: int, dchi2: float) -> None:
    """D1 replicates that no other check flags get the reason and its sentence.

    The sentence names the component as ``component a`` or ``component b`` (the D1 ids, anchored
    because the bare letter ``a`` is an English word), states the measured dchi2 and 20.65.
    """
    result = _gate_fit("D1", replicate)
    assert REASON in result.uncertainty.verdict.reasons
    message = _required_messages(result)
    assert message, "no shown warning of kind component_not_required"
    assert re.search(r"component\s+[`'\"]?[ab][`'\"]?(?![\w.])", message), message
    assert THRESHOLD_TEXT in message
    stated = _stated_dchi2(message)
    assert set(stated) <= {"a", "b"}, message
    assert stated, message
    assert all(abs(value - dchi2) <= DCHI2_TOLERANCE for value in stated.values()), message


def _stray_request(
    *,
    stray_centre_free: bool,
    seed: int = 7,
    stray_start: float = 20.0,
    with_sigma: bool = True,
    fixed_rest: bool = False,
) -> FitRequest:
    """Return a hand-made fit: one real Gaussian and a stray Gaussian on flat noise.

    Data: x = 0..100 in 201 points, a constant 10 and a Gaussian of area 100, centre 50, width 4,
    plus normal noise of sigma 1 from ``default_rng(7)``; sigma 1 is given (absolute row). The
    model adds ``stray``, a Gaussian of fixed width 4 started at 20 with its centre in [10, 30].
    Measured on darwin-arm64: setting the stray amplitude to 0 with all else held raises chi2 by
    3.15 (free centre) or 0.12 (fixed centre), an upper bound on the refit dchi2, far below 20.65;
    removing ``peak`` leaves its whole signal (S/N about 10 over 20 points) unexplained.

    Args:
        stray_centre_free (bool): Whether the stray centre varies (tested) or is fixed (not
            tested).
        seed (int): The noise seed; the measurements above are at 7.
        stray_start (float): The start of the stray centre, in [10, 30].
        with_sigma (bool): Whether the data carry sigma (absolute row) or not (scaled row).
        fixed_rest (bool): Whether ``bg`` and ``peak`` are fixed, so the refit without the stray
            has no free parameter left.

    Returns:
        FitRequest: The request.
    """
    x = np.linspace(0.0, 100.0, 201)
    truth = 10.0 + 100.0 / (4.0 * np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * ((x - 50.0) / 4.0) ** 2)
    y = truth + np.random.default_rng(seed).normal(0.0, 1.0, x.size)
    data = FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=tuple(1.0 for _ in range(x.size)) if with_sigma else None,
        axis_unit="1",
        value_unit="1",
    )
    rest = not fixed_rest
    model = FitModel(
        components=(
            ConstantBackground(id="bg", c=ParameterSpec(value=10.0, vary=rest)),
            GaussianPeak(
                id="peak",
                amplitude=ParameterSpec(value=100.0, min=0.0, vary=rest),
                center=ParameterSpec(value=50.0, vary=rest),
                sigma=ParameterSpec(value=4.0, min=0.5, vary=rest),
            ),
            GaussianPeak(
                id="stray",
                amplitude=ParameterSpec(value=0.5),
                center=ParameterSpec(value=stray_start, vary=stray_centre_free, min=10.0, max=30.0),
                sigma=ParameterSpec(value=4.0, vary=False),
            ),
        ),
    )
    return FitRequest(model=model, data=data)


def test_the_stray_component_states_its_measured_dchi2() -> None:
    """The stray (dchi2 at most 3.15) is named ``component stray``; the real peak is not named."""
    result = fit_spectrum(_stray_request(stray_centre_free=True))
    assert REASON in result.uncertainty.verdict.reasons
    message = _required_messages(result)
    assert re.search(r"component\s+[`'\"]?stray(?![\w.])", message), message
    assert not re.search(r"component\s+[`'\"]?peak(?![\w.])", message), message
    assert THRESHOLD_TEXT in message
    assert _stated_dchi2(message) == {"stray": pytest.approx(STRAY_DCHI2, abs=STRAY_TOLERANCE)}, (
        message
    )


def test_the_threshold_itself_shows_a_component_is_needed() -> None:
    """The reason fires when ``dchi2 < 20.65``, strictly; NaN never fires."""
    below = math.nextafter(NOT_REQUIRED_THRESHOLD, -math.inf)
    above = math.nextafter(NOT_REQUIRED_THRESHOLD, math.inf)
    assert NOT_REQUIRED_THRESHOLD == 20.65
    assert not not_required(NOT_REQUIRED_THRESHOLD)
    assert not_required(below)
    assert not not_required(above)
    assert not_required(0.0)
    assert not_required(-1.0)
    assert not not_required(math.nan)
    assert not not_required(math.inf)


def _stray_fit() -> FitResult:
    """Return the fit of the stray request with a free stray centre.

    Returns:
        FitResult: The result of `fit_spectrum`.
    """
    return fit_spectrum(_stray_request(stray_centre_free=True))


def _without_reason(result: UncertaintyResult) -> UncertaintyResult:
    """Return a T0 result with ``component_not_required`` and its list taken away.

    Args:
        result (UncertaintyResult): A T0 result that carries the reason.

    Returns:
        UncertaintyResult: The same result without the reason.
    """
    diagnostics = result.diagnostics
    assert isinstance(diagnostics, T0Diagnostics)
    reasons = tuple(r for r in result.verdict.reasons if r != "component_not_required")
    return UncertaintyResult(
        method=result.method,
        parameters=result.parameters,
        covariance=result.covariance,
        diagnostics=diagnostics.model_copy(update={"not_required": ()}),
        verdict=Verdict.of(reasons, result.verdict.passed),
    )


def test_component_requirement_lists_below_the_threshold_only() -> None:
    """At the threshold nothing is listed; one ulp below the component is; none leaves it as is."""
    base = _without_reason(_stray_fit().uncertainty)
    below = math.nextafter(NOT_REQUIRED_THRESHOLD, -math.inf)

    assert component_requirement(base, {}) == base
    assert component_requirement(base, {"stray": NOT_REQUIRED_THRESHOLD}) == base
    flagged = component_requirement(base, {"peak": 300.0, "stray": below})
    assert isinstance(flagged.diagnostics, T0Diagnostics)
    assert flagged.diagnostics.not_required == (ComponentDrop(component="stray", dchi2=below),)
    assert "component_not_required" in flagged.verdict.reasons
    assert flagged.verdict.status == "warning"


def test_the_result_refuses_a_reason_and_a_list_that_disagree() -> None:
    """The reason is named exactly with a list, each component once, each dchi2 below T."""
    result = _stray_fit().uncertainty
    diagnostics = result.diagnostics
    assert isinstance(diagnostics, T0Diagnostics)
    (drop,) = diagnostics.not_required
    cases = {
        "a list without the reason": (
            diagnostics,
            tuple(r for r in result.verdict.reasons if r != "component_not_required"),
        ),
        "the reason without a list": (
            diagnostics.model_copy(update={"not_required": ()}),
            result.verdict.reasons,
        ),
        "a component twice": (
            diagnostics.model_copy(update={"not_required": (drop, drop)}),
            result.verdict.reasons,
        ),
        "a dchi2 at the threshold": (
            diagnostics.model_copy(
                update={"not_required": (drop.model_copy(update={"dchi2": 20.65}),)}
            ),
            result.verdict.reasons,
        ),
    }
    for changed, reasons in cases.values():
        verdict = Verdict.of(reasons, result.verdict.passed)
        with pytest.raises(ValidationError, match=r"not.required"):
            UncertaintyResult(
                method=result.method,
                parameters=result.parameters,
                covariance=result.covariance,
                diagnostics=changed,
                verdict=verdict,
            )


def test_the_stored_form_leaves_an_empty_list_out() -> None:
    """A result without the reason keeps the bytes it had before; a listed one is stored."""
    listed = _stray_fit().uncertainty
    clean = _without_reason(listed)
    assert "not_required" not in clean.diagnostics.model_dump(mode="json")
    stored = listed.diagnostics.model_dump(mode="json")
    assert stored["not_required"] == [
        {"component": "stray", "dchi2": pytest.approx(STRAY_DCHI2, abs=STRAY_TOLERANCE)}
    ]
    assert UncertaintyResult.model_validate(listed.model_dump(mode="json")) == listed


def test_the_plain_sentence_states_the_measurement() -> None:
    """Component, dchi2 to two decimals, 20.65 and the noise explanation."""
    drop = ComponentDrop(component="b", dchi2=7.2534)
    message = reason_message("component_not_required", (drop,))
    assert message.startswith("T0 verdict warning: removing component b and refitting")
    assert "7.25" in message
    assert "(threshold 20.65)" in message
    assert "noise feature" in message
    assert "do not show that b is needed" in message
    generic = reason_message("component_not_required")
    assert "20.65" in generic
    assert "component b" not in generic


def test_the_scaled_row_divides_by_the_residual_variance() -> None:
    """Without sigma, ``s^2 = RSS / dof``; noise of sigma 1 makes the rise close to the absolute."""
    absolute = fit_spectrum(_stray_request(stray_centre_free=True))
    scaled = fit_spectrum(_stray_request(stray_centre_free=True, with_sigma=False))
    diagnostics = scaled.uncertainty.diagnostics
    assert isinstance(diagnostics, T0Diagnostics)
    assert diagnostics.scaling == "scaled"
    assert diagnostics.s2 is not None
    rises = drop_one_dchi2(default_engine(), scaled.request, scaled.outcome, scaled.uncertainty)
    raw = drop_one_dchi2(default_engine(), absolute.request, absolute.outcome, absolute.uncertainty)
    assert rises["stray"] == pytest.approx(raw["stray"] / diagnostics.s2, rel=1e-6)
    assert rises["peak"] > NOT_REQUIRED_THRESHOLD
    assert "component_not_required" in scaled.uncertainty.verdict.reasons


def test_a_refit_without_free_parameters_is_evaluated() -> None:
    """With ``bg`` and ``peak`` fixed, dropping the stray leaves the fixed rest, evaluated.

    The fixed peak has its start height 100 (the engine's amplitude is the height), far above
    the data's peak, so both chi2 are large; their difference is still the stray's rise.
    """
    result = fit_spectrum(_stray_request(stray_centre_free=True, fixed_rest=True))
    data = result.request.data
    rest = 10.0 + 100.0 * np.exp(-0.5 * ((np.asarray(data.x) - 50.0) / 4.0) ** 2)
    held = float(np.sum((np.asarray(data.y) - rest) ** 2))
    rises = drop_one_dchi2(default_engine(), result.request, result.outcome, result.uncertainty)
    assert rises == {"stray": pytest.approx(held - result.outcome.rss, rel=1e-9, abs=1e-9)}


def test_a_component_a_tie_reads_or_sets_is_not_tested() -> None:
    """Removing a tied component would change what the tie means, so it keeps the Wald test."""
    plain = _stray_request(stray_centre_free=True)
    peak, stray = plain.model.components[1], plain.model.components[2]
    assert isinstance(peak, GaussianPeak)
    assert isinstance(stray, GaussianPeak)
    tie = OffsetTie(target=stray.ref.sigma, source=peak.ref.sigma, delta=0.0)
    tied = FitRequest(
        model=FitModel(components=plain.model.components, ties=(tie,)), data=plain.data
    )
    result = fit_spectrum(tied)
    rises = drop_one_dchi2(default_engine(), result.request, result.outcome, result.uncertainty)
    assert set(rises) == set()
    assert REASON not in result.uncertainty.verdict.reasons


class _FailingRefits:
    """An engine whose every solve after the first fails, wrapping spectrafit-core.

    Attributes:
        inner (Engine): The engine that evaluates and makes the first solve.
        solves (int): The solves asked for so far.
    """

    def __init__(self) -> None:
        """Start with no solve made."""
        self.inner: Engine = default_engine()
        self.solves = 0

    @property
    def info(self) -> EngineInfo:
        """Name and version of the inner engine."""
        return self.inner.info

    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        """Evaluate with the inner engine.

        Args:
            model (FitModel): The model.
            data (FitData): The data.
            values (Mapping[str, float]): The parameter values.

        Returns:
            Vector: The model values.
        """
        return self.inner.evaluate(model, data, values)

    def solve(self, request: FitRequest) -> EngineOutcome:
        """Solve the first request; refuse every later one.

        Args:
            request (FitRequest): The request.

        Returns:
            EngineOutcome: The inner engine's outcome of the first request.

        Raises:
            FitError: On every solve after the first.
        """
        self.solves += 1
        if self.solves > 1:
            problem = "refit refused"
            raise FitError(problem, "nothing to do")
        return self.inner.solve(request)


def test_a_failed_refit_leaves_its_component_unmeasured() -> None:
    """A refit that raises `FitError` is no measurement, so no reason comes from it."""
    result = fit_spectrum(_stray_request(stray_centre_free=True), engine=_FailingRefits())
    assert REASON not in result.uncertainty.verdict.reasons


def test_an_explicit_scaling_carries_the_fits_own_list() -> None:
    """`t0_covariance` under another scaling keeps the fit's drop-one list.

    With sigma given, ``s^2 = 1`` whatever the scaling, so the rises do not change.
    """
    result = _stray_fit()
    own = result.uncertainty.diagnostics
    assert isinstance(own, T0Diagnostics)
    scaled = t0_covariance(result, scaling="scaled")
    assert isinstance(scaled.diagnostics, T0Diagnostics)
    assert scaled.diagnostics.scaling == "scaled"
    assert REASON in scaled.verdict.reasons
    assert scaled.diagnostics.not_required == own.not_required


@settings(max_examples=15, deadline=None)
@given(seed=st.integers(0, 2**31 - 1), start=st.floats(10.0, 30.0))
def test_removing_a_component_never_improves_the_fit(seed: int, start: float) -> None:
    """The full fit minimises over a superset, so each drop-one rise is >= 0 up to tolerance.

    Random noise and stray starts on the stray request; the tolerance is 1e-6 relative to the
    endpoint chi2, the solver's convergence scale.
    """
    request = _stray_request(stray_centre_free=True, seed=seed, stray_start=start)
    result = fit_spectrum(request)
    rises = drop_one_dchi2(default_engine(), request, result.outcome, result.uncertainty)
    assert set(rises) == {"peak", "stray"}
    assert min(rises.values()) >= -1e-6 * max(1.0, result.outcome.rss)


def test_the_report_and_the_gate_show_what_the_verdict_names() -> None:
    """D1 replicate 197 is not silent in the gate, and its report states 7.25."""
    result = _gate_fit("D1", 197)
    assert REASON in t0_current(result).signals
    messages = [w.message for w in build_report(result, title="d1").warnings if w.kind == REASON]
    assert len(messages) == 1
    assert "7.25" in messages[0]
    assert THRESHOLD_TEXT in messages[0]


def test_the_explicit_scaling_fallback_carries_the_list_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Where `t0_covariance` cannot linearise and falls back to `t0_uncertainty`, the list stays.

    Args:
        monkeypatch (pytest.MonkeyPatch): Makes the module's own linearisation fail.
    """
    result = _stray_fit()
    own = result.uncertainty.diagnostics
    assert isinstance(own, T0Diagnostics)

    def refused(*args: object, **kwargs: object) -> None:
        del args, kwargs
        problem = "planted: no linearisation"
        raise FitError(problem, "nothing to do")

    monkeypatch.setattr(covariance_module, "linearise", refused)
    scaled = t0_covariance(result, scaling="scaled")
    assert isinstance(scaled.diagnostics, T0Diagnostics)
    assert scaled.diagnostics.scaling == "scaled"
    assert REASON in scaled.verdict.reasons
    assert scaled.diagnostics.not_required == own.not_required


type Row = Literal["tested", "tied", "fixed_centre", "no_centre", "no_amplitude", "background"]
"""A row of the `_tested_components` decision table."""


def _subject(row: Row) -> ConstantBackground | GaussianPeak | QuadraticBackground | TaucEdge:
    """Return the component under test of one decision-table row, id ``subject``.

    Args:
        row (Row): The row.

    Returns:
        ConstantBackground | GaussianPeak | QuadraticBackground | TaucEdge: A free-centre
            Gaussian (``tested``, ``tied``), a Gaussian with a fixed centre, a Tauc edge (an
            amplitude, no ``center``), a quadratic background with a free ``center`` (no
            amplitude: its ``amplitude`` is a curvature) or a constant background (neither).
            In the ``tied`` row the width is held, as a tie target must be.
    """
    if row == "no_centre":
        return TaucEdge(
            id="subject",
            amplitude=ParameterSpec(value=1.0),
            e_gap=ParameterSpec(value=20.0),
            exponent=ParameterSpec(value=2.0, vary=False),
        )
    if row == "no_amplitude":
        return QuadraticBackground(
            id="subject",
            amplitude=ParameterSpec(value=0.01),
            center=ParameterSpec(value=50.0),
            offset=ParameterSpec(value=1.0),
        )
    if row == "background":
        return ConstantBackground(id="subject", c=ParameterSpec(value=1.0))
    return GaussianPeak(
        id="subject",
        amplitude=ParameterSpec(value=1.0),
        center=ParameterSpec(value=50.0, vary=row != "fixed_centre"),
        sigma=ParameterSpec(value=4.0, vary=row != "tied"),
    )


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ("tested", ("subject",)),
        ("tied", ()),
        ("fixed_centre", ()),
        ("no_centre", ()),
        ("no_amplitude", ()),
        ("background", ()),
    ],
)
def test_the_tested_components_follow_the_decision_table(
    row: Row, expected: tuple[str, ...]
) -> None:
    """A component is tested exactly when all four conditions hold.

    | row          | amplitude | untied | ``center`` field | centre varies | tested |
    |--------------|-----------|--------|------------------|---------------|--------|
    | tested       | yes       | yes    | yes              | yes           | yes    |
    | tied         | yes       | no     | yes              | yes           | no     |
    | fixed_centre | yes       | yes    | yes              | no            | no     |
    | no_centre    | yes       | yes    | no               | -             | no     |
    | no_amplitude | no        | yes    | yes              | yes           | no     |
    | background   | no        | yes    | no               | -             | no     |

    The conditions are joined by ``and``, so each of the rows two to five flips one of them
    against the first; ``background`` is a plain constant, the common case of the last two.
    The partner ``anchor`` has a fixed centre, so it is never tested,
    and in the ``tied`` row a tie sets the subject's width from it.
    """
    subject = _subject(row)
    anchor = GaussianPeak(
        id="anchor",
        amplitude=ParameterSpec(value=1.0),
        center=ParameterSpec(value=30.0, vary=False),
        sigma=ParameterSpec(value=4.0),
    )
    ties: tuple[OffsetTie, ...] = ()
    if row == "tied":
        assert isinstance(subject, GaussianPeak)
        ties = (OffsetTie(target=subject.ref.sigma, source=anchor.ref.sigma, delta=0.0),)
    model = FitModel(components=(subject, anchor), ties=ties)
    assert tuple(c.id for c in _tested_components(model)) == expected


class _CountingEngine:
    """An engine around spectrafit-core that counts calls and may replace a refit's rss.

    Attributes:
        inner (Engine): The engine that does the work.
        passed (int): How many solves keep the inner rss before `refit_rss` applies.
        refit_rss (float | None): The rss every later solve reports; None keeps the inner one.
        solves (int): The solves asked for so far.
        evaluations (int): The evaluations asked for so far.
    """

    def __init__(self, *, passed: int = 0, refit_rss: float | None = None) -> None:
        """Start with no call made.

        Args:
            passed (int): How many solves keep the inner rss.
            refit_rss (float | None): The rss of every later solve; None keeps the inner one.
        """
        self.inner: Engine = default_engine()
        self.passed = passed
        self.refit_rss = refit_rss
        self.solves = 0
        self.evaluations = 0

    @property
    def info(self) -> EngineInfo:
        """Name and version of the inner engine."""
        return self.inner.info

    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        """Evaluate with the inner engine and count it.

        Args:
            model (FitModel): The model.
            data (FitData): The data.
            values (Mapping[str, float]): The parameter values.

        Returns:
            Vector: The model values.
        """
        self.evaluations += 1
        return self.inner.evaluate(model, data, values)

    def solve(self, request: FitRequest) -> EngineOutcome:
        """Solve with the inner engine; past `passed` solves, report `refit_rss` if given.

        Args:
            request (FitRequest): The request.

        Returns:
            EngineOutcome: The inner outcome, its rss replaced where asked; the copy is not
                validated, so a non-finite rss reaches the caller.
        """
        self.solves += 1
        outcome = self.inner.solve(request)
        if self.solves <= self.passed or self.refit_rss is None:
            return outcome
        return outcome.model_copy(update={"rss": self.refit_rss})


def _with_s2(result: FitResult, s2: float | None) -> UncertaintyResult:
    """Return the fit's T0 result with ``s2`` replaced, unvalidated, so NaN and inf reach it.

    Args:
        result (FitResult): A fit with a T0 result.
        s2 (float | None): The residual variance to plant.

    Returns:
        UncertaintyResult: The result with the planted ``s2``.
    """
    diagnostics = result.uncertainty.diagnostics
    assert isinstance(diagnostics, T0Diagnostics)
    return result.uncertainty.model_copy(
        update={"diagnostics": diagnostics.model_copy(update={"s2": s2})}
    )


def test_a_result_that_is_not_t0_measures_nothing() -> None:
    """With profile diagnostics no refit runs and the rises are empty."""
    result = _stray_fit()
    profile = ProfileDiagnostics(
        scaling="absolute",
        quantile="normal",
        dof=1,
        max_threshold=9.0,
        traces=(),
        n_refits=0,
        n_failed_refits=0,
    )
    engine = _CountingEngine()
    uncertainty = result.uncertainty.model_copy(update={"diagnostics": profile})
    assert drop_one_dchi2(engine, result.request, result.outcome, uncertainty) == {}
    assert (engine.solves, engine.evaluations) == (0, 0)


@pytest.mark.parametrize("s2", [None, 0.0, -0.0, -1.0, math.nan, math.inf, -math.inf])
def test_a_scaled_fit_without_a_positive_finite_s2_measures_nothing(s2: float | None) -> None:
    """Without sigma, ``s2`` None, not positive or not finite gives no rise and no refit."""
    result = fit_spectrum(_stray_request(stray_centre_free=True, with_sigma=False))
    engine = _CountingEngine()
    uncertainty = _with_s2(result, s2)
    assert drop_one_dchi2(engine, result.request, result.outcome, uncertainty) == {}
    assert (engine.solves, engine.evaluations) == (0, 0)


def test_the_s2_guard_admits_the_values_beside_its_edges() -> None:
    """``s2`` 1e-300 and the largest float measure both components; the rise scales as ``1/s2``.

    At the smallest subnormal ``s2`` the guard admits the refits, but every rise overflows to
    infinity and is skipped by the finite-rise guard.
    """
    result = fit_spectrum(_stray_request(stray_centre_free=True, with_sigma=False))
    engine = _CountingEngine()
    unit = drop_one_dchi2(engine, result.request, result.outcome, _with_s2(result, 1.0))
    tiny = drop_one_dchi2(engine, result.request, result.outcome, _with_s2(result, 1e-300))
    huge = drop_one_dchi2(
        engine, result.request, result.outcome, _with_s2(result, sys.float_info.max)
    )
    assert set(unit) == set(tiny) == set(huge) == {"peak", "stray"}
    for component, rise in unit.items():
        assert tiny[component] == pytest.approx(rise * 1e300, rel=1e-9)
        assert huge[component] == pytest.approx(rise / sys.float_info.max, rel=1e-9)
    engine = _CountingEngine()
    smallest = _with_s2(result, math.ulp(0.0))
    assert drop_one_dchi2(engine, result.request, result.outcome, smallest) == {}
    assert engine.solves == 2


def test_with_sigma_the_planted_s2_is_not_read() -> None:
    """With sigma given, ``s^2 = 1``: a NaN ``s2`` in the diagnostics leaves the rises alone."""
    result = _stray_fit()
    engine = default_engine()
    own = drop_one_dchi2(engine, result.request, result.outcome, result.uncertainty)
    planted = drop_one_dchi2(engine, result.request, result.outcome, _with_s2(result, math.nan))
    assert set(own) == {"peak", "stray"}
    assert planted == own


@pytest.mark.parametrize("rss", [math.nan, math.inf, -math.inf])
def test_a_non_finite_rise_is_skipped(rss: float) -> None:
    """A refit rss of NaN or +-inf gives a non-finite rise: the component is left unmeasured."""
    result = _stray_fit()
    engine = _CountingEngine(refit_rss=rss)
    rises = drop_one_dchi2(engine, result.request, result.outcome, result.uncertainty)
    assert rises == {}
    assert engine.solves == 2


def test_the_largest_finite_refit_rss_is_still_a_rise() -> None:
    """Beside the guard: a refit rss of the largest float gives a finite rise, kept."""
    result = _stray_fit()
    engine = _CountingEngine(refit_rss=sys.float_info.max)
    rises = drop_one_dchi2(engine, result.request, result.outcome, result.uncertainty)
    assert set(rises) == {"peak", "stray"}
    assert all(math.isfinite(rise) and rise > NOT_REQUIRED_THRESHOLD for rise in rises.values())


@pytest.mark.parametrize("rss", [math.nan, -math.inf])
def test_a_non_finite_rise_never_warns(rss: float) -> None:
    """Through `fit_spectrum`, refits of NaN or -inf rss leave the stray without the warning.

    A rise of -inf lies below 20.65, so only the finite-rise guard keeps it from warning.
    """
    result = fit_spectrum(
        _stray_request(stray_centre_free=True), engine=_CountingEngine(passed=1, refit_rss=rss)
    )
    assert REASON not in result.uncertainty.verdict.reasons
    assert not _required_messages(result)
    diagnostics = result.uncertainty.diagnostics
    assert isinstance(diagnostics, T0Diagnostics)
    assert diagnostics.not_required == ()


def test_the_drop_one_refits_leave_the_fit_itself_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No refit output leaks into the result: only the verdict and its list differ.

    The outcome (values, vary flags, standard errors), the stationarity check, the shown sigmas
    and the derived quantities are those of the fit with the drop-one step switched off.

    Args:
        monkeypatch (pytest.MonkeyPatch): Switches the drop-one step off for the reference fit.
    """
    measured = _stray_fit()
    assert REASON in measured.uncertainty.verdict.reasons

    def no_drops(*args: object, **kwargs: object) -> dict[str, float]:
        del args, kwargs
        return {}

    monkeypatch.setattr(run_module, "drop_one_dchi2", no_drops)
    reference = _stray_fit()
    assert REASON not in reference.uncertainty.verdict.reasons
    assert measured.outcome == reference.outcome
    assert measured.stationarity == reference.stationarity
    assert measured.sigmas == reference.sigmas
    assert measured.derived == reference.derived
    assert measured.warnings == reference.warnings
    assert measured.uncertainty.parameters == reference.uncertainty.parameters
