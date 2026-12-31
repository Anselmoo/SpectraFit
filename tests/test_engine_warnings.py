"""spectrafit-core's fit warnings reach every door of a SpectraFit 2 fit.

Real fits on the pinned core trigger three of core's four warning kinds: a peak whose centre
lies far outside the axis (``parameter_unidentified``), a width that ends on its lower bound
(``parameter_at_bound``) and a fit with as many free parameters as points
(``dof_clamped``). Each test asserts the typed `EngineWarning` in the result, the reason a
parameter without a standard error carries, and that the warning shows in the report, the
notebook view and the JSON the MCP tool returns. The fourth kind,
``covariance_ill_conditioned``, needs a non-finite Jacobian that an ``lm`` or ``trf`` fit of a
finite model does not reach; `tests/test_core_adapter.py` maps it from a stubbed core result.
"""

import functools
import html
import json

import numpy as np
import pytest
import spectrafit_core
from pydantic import ValidationError
from tests.engine_errors import UnprovenErrors, stopped_early
from tests.report_fit import gaussian_fit, hand_built

from spectrafit.fitting import (
    ActiveBound,
    EngineWarning,
    FitData,
    FitRequest,
    FitResult,
    MissingSigma,
    fit_spectrum,
    modelled_result,
)
from spectrafit.fitting._shard import _verdict
from spectrafit.model.components import (
    FitModel,
    GaussianPeak,
    LinearBackground,
    ParameterSpec,
    qualified,
)
from spectrafit.notebook import RESPONSE_MIME, mime_bundle
from spectrafit.project.tiers import OperationRef
from spectrafit.project.uncertainty import CorrelationError, NoSigma, corr
from spectrafit.report.build import build_report
from spectrafit.synthetic.gate_cases import CaseName, case_request

_X = np.linspace(-5.0, 5.0, 101)
_NOISE = 0.01
_Y = (
    2.0 * np.exp(-0.5 * (_X / 0.7) ** 2) + 0.5 + np.random.default_rng(1).normal(0, _NOISE, _X.size)
)


_STRAY = GaussianPeak(
    id="h",
    amplitude=ParameterSpec(value=1.0),
    center=ParameterSpec(value=60.0),
    sigma=ParameterSpec(value=0.2, vary=False),
)


def _peak(*, sigma_min: float = 0.05, amplitude: float = 1.0) -> GaussianPeak:
    """Return the Gaussian ``g`` started near the truth (amplitude 2, centre 0, width 0.7).

    Args:
        sigma_min (float): Lower bound of the width.
        amplitude (float): Start of the amplitude, bounded below at 0.

    Returns:
        GaussianPeak: The peak.
    """
    return GaussianPeak(
        id="g",
        amplitude=ParameterSpec(value=amplitude, min=0.0),
        center=ParameterSpec(value=0.2),
        sigma=ParameterSpec(value=1.0, min=sigma_min),
    )


def _background() -> LinearBackground:
    """Return the background ``bg`` with a fixed zero slope and a free intercept.

    Returns:
        LinearBackground: The background.
    """
    return LinearBackground(
        id="bg", slope=ParameterSpec(value=0.0, vary=False), intercept=ParameterSpec(value=0.4)
    )


G_AMPLITUDE = qualified(_peak(), "amplitude")
G_CENTER = qualified(_peak(), "center")
G_SIGMA = qualified(_peak(), "sigma")
H_AMPLITUDE = qualified(_STRAY, "amplitude")
H_CENTER = qualified(_STRAY, "center")
H_SIGMA = qualified(_STRAY, "sigma")
BG_SLOPE = qualified(_background(), "slope")
BG_INTERCEPT = qualified(_background(), "intercept")


def _fit(model: FitModel, points: slice = slice(None)) -> FitResult:
    """Fit the seeded Gaussian on a line, sigma on the data.

    Args:
        model (FitModel): The model.
        points (slice): The points of the spectrum to fit.

    Returns:
        FitResult: The fit by the pinned spectrafit-core.
    """
    data = FitData(
        x=tuple(float(v) for v in _X[points]),
        y=tuple(float(v) for v in _Y[points]),
        sigma=(_NOISE,) * len(_X[points]),
        axis_unit="eV",
        value_unit="counts",
    )
    return fit_spectrum(FitRequest(model=model, data=data))


@functools.cache
def _clean() -> FitResult:
    """Fit the Gaussian on its background, every free parameter well determined.

    Returns:
        FitResult: A fit core does not warn about.
    """
    return _fit(FitModel(components=(_peak(), _background())))


@functools.cache
def _outside() -> FitResult:
    """Fit with a second peak ``h`` centred at 60, eleven widths beyond the axis end at 5.

    Returns:
        FitResult: A fit whose ``h.amplitude`` and ``h.center`` the data do not determine.
    """
    return _fit(FitModel(components=(_peak(), _STRAY, _background())))


@functools.cache
def _at_bound() -> FitResult:
    """Fit with the width bounded below at 1.0, above its true 0.7.

    Returns:
        FitResult: A fit whose ``g.sigma`` ends on its lower bound.
    """
    return _fit(FitModel(components=(_peak(sigma_min=1.0), _background())))


@functools.cache
def _absent() -> FitResult:
    """Fit the Gaussian, started on amplitude 0, to a flat line with a dip at its centre.

    The dip (depth 0.05, five noise sigmas) makes the unconstrained amplitude negative, so the
    amplitude bound 0 is active at the fit's minimum. On a plain flat line core finds a
    lower interior minimum on a noise spike instead.

    Returns:
        FitResult: A fit whose amplitude ends on 0 and whose centre and width the data then
            do not determine.
    """
    dip = 0.05 * np.exp(-0.5 * (_X / 0.7) ** 2)
    flat = 0.5 + np.random.default_rng(1).normal(0, _NOISE, _X.size) - dip
    data = FitData(
        x=tuple(float(v) for v in _X),
        y=tuple(float(v) for v in flat),
        sigma=(_NOISE,) * _X.size,
        axis_unit="eV",
        value_unit="counts",
    )
    model = FitModel(components=(_peak(amplitude=0.0), _background()))
    return fit_spectrum(FitRequest(model=model, data=data))


@functools.cache
def _clamped() -> FitResult:
    """Fit four points with four free parameters.

    Returns:
        FitResult: A fit whose degrees of freedom core clamps to 1.
    """
    return _fit(FitModel(components=(_peak(), _background())), slice(48, 52))


def _engine(result: FitResult) -> tuple[EngineWarning, ...]:
    """Return the engine warnings of a result.

    Args:
        result (FitResult): The fit.

    Returns:
        tuple[EngineWarning, ...]: Its `EngineWarning` entries, in order.
    """
    return tuple(w for w in result.warnings if isinstance(w, EngineWarning))


def test_a_clean_fit_carries_no_engine_warning_and_only_the_fixed_reason() -> None:
    result = _clean()
    assert _engine(result) == ()
    assert result.outcome.warnings == ()
    assert result.outcome.missing_sigma == (MissingSigma(name=BG_SLOPE, reason="fixed"),)
    assert result.outcome.sigma_reason(G_SIGMA) is None


def test_a_peak_outside_the_axis_is_named_rank_deficient() -> None:
    result = _outside()
    (warning,) = _engine(result)
    assert warning.kind == "rank_deficient"
    assert warning.parameters == (H_AMPLITUDE, H_CENTER)
    assert H_AMPLITUDE in warning.message
    assert result.outcome.warnings == (warning,)
    assert result.outcome.sigma_reason(H_AMPLITUDE) == "rank_deficient"
    assert result.outcome.sigma_reason(H_CENTER) == "rank_deficient"
    assert result.outcome.sigma_reason(H_SIGMA) == "fixed"
    assert result.outcome.sigma_reason(G_CENTER) is None
    stderr = {p.name: p.engine_sigma for p in result.outcome.parameters}
    assert stderr[G_CENTER] is not None
    assert stderr[H_AMPLITUDE] is None


def test_a_width_on_its_bound_is_named_at_bound() -> None:
    result = _at_bound()
    (warning,) = _engine(result)
    assert warning.kind == "parameter_at_bound"
    assert warning.parameters == (G_SIGMA,)
    assert result.outcome.sigma_reason(G_SIGMA) == "at_bound"
    assert result.outcome.sigma_reason(G_AMPLITUDE) is None


def test_as_many_free_parameters_as_points_is_named_no_dof() -> None:
    result = _clamped()
    kinds = [w.kind for w in _engine(result)]
    assert "no_dof" in kinds
    (clamped,) = (w for w in _engine(result) if w.kind == "no_dof")
    assert clamped.parameters == ()
    assert "4 points" in clamped.message


def test_the_report_names_the_engine_warning_and_the_reason_of_the_missing_sigma() -> None:
    report = build_report(_at_bound(), title="bound")
    assert ("parameter_at_bound", G_SIGMA) in {
        (w.kind, w.message.split(": ")[1].split(";")[0]) for w in report.warnings
    }
    (row,) = (r for r in report.parameters if r.name == G_SIGMA)
    assert row.sigma is None
    assert "at_bound" in row.text


def test_the_report_names_a_rank_deficient_parameter() -> None:
    report = build_report(_outside(), title="outside")
    assert "rank_deficient" in {w.kind for w in report.warnings}
    (row,) = (r for r in report.parameters if r.name == H_CENTER)
    assert "rank_deficient" in row.text


def test_the_notebook_view_and_the_mcp_json_show_the_engine_warning() -> None:
    result = _outside()
    bundle = mime_bundle(result)
    assert bundle is not None
    (warning,) = _engine(result)
    assert warning.message in " ".join(bundle.plain.split())
    assert html.escape(warning.message) in bundle.html
    shown = json.loads(bundle.data()[RESPONSE_MIME])
    kinds = [w["kind"] for w in shown["warnings"]]
    assert "rank_deficient" in kinds
    reasons = {m["name"]: m["reason"] for m in shown["outcome"]["missing_sigma"]}
    assert reasons[H_CENTER] == "rank_deficient"


def test_a_result_round_trips_its_engine_warnings_through_json() -> None:
    result = _outside()
    again = FitResult.model_validate_json(result.model_dump_json())
    assert again.warnings == result.warnings
    assert again.outcome.missing_sigma == result.outcome.missing_sigma


def test_a_result_refuses_engine_warnings_the_outcome_does_not_carry() -> None:
    result = _outside()
    data = result.model_dump()
    data["warnings"] = []
    with pytest.raises(ValidationError, match="engine warnings"):
        FitResult.model_validate(data)


def test_an_outcome_refuses_a_reason_for_a_parameter_with_a_stderr() -> None:
    outcome = _clean().outcome
    wrong = (MissingSigma(name=G_SIGMA, reason="at_bound"),)
    with pytest.raises(ValidationError, match="has a standard error"):
        type(outcome).model_validate({**outcome.model_dump(), "missing_sigma": wrong})


def test_an_outcome_refuses_a_reason_for_an_unknown_or_repeated_parameter() -> None:
    outcome = _clean().outcome
    unknown = (MissingSigma(name="h.nope", reason="fixed"),)
    with pytest.raises(ValidationError, match="not a parameter"):
        type(outcome).model_validate({**outcome.model_dump(), "missing_sigma": unknown})
    twice = (MissingSigma(name=BG_SLOPE, reason="fixed"),) * 2
    with pytest.raises(ValidationError, match="more than once"):
        type(outcome).model_validate({**outcome.model_dump(), "missing_sigma": twice})


def test_an_engine_warning_refuses_a_repeated_parameter() -> None:
    with pytest.raises(ValidationError, match="more than once"):
        EngineWarning(kind="rank_deficient", parameters=(G_SIGMA, G_SIGMA), message="x")


def test_an_amplitude_on_zero_puts_it_at_bound_and_its_shape_rank_deficient() -> None:
    result = _absent()
    assert [(w.kind, w.parameters) for w in _engine(result)] == [
        ("parameter_at_bound", (G_AMPLITUDE,)),
        ("rank_deficient", (G_CENTER, G_SIGMA)),
    ]
    assert result.outcome.at_bound == (ActiveBound(name=G_AMPLITUDE, side="lower"),)
    assert result.outcome.sigma_reason(G_AMPLITUDE) == "at_bound"
    assert result.outcome.sigma_reason(G_SIGMA) == "rank_deficient"
    assert result.outcome.sigma_reason(BG_INTERCEPT) is None


def test_a_stored_result_keeps_no_sigma_for_a_parameter_core_names() -> None:
    result = _outside()
    stored = modelled_result(
        result,
        parents=("sha256:" + "1" * 64,),
        operation=OperationRef(name="fit", digest="sha256:" + "0" * 64),
        parent_conditions=((),),
    )
    sigma = {p.name: p.sigma for p in stored.parameters}
    assert sigma[H_AMPLITUDE] is None
    assert sigma[H_CENTER] is None
    assert sigma[G_CENTER] is not None


def test_a_warning_without_a_kind_reads_as_the_stationarity_warning() -> None:
    warned = hand_built(gaussian_fit().outcome.parameters, passed=False)
    data = warned.model_dump()
    (stationarity,) = data["warnings"]
    del stationarity["kind"]
    assert FitResult.model_validate(data).warnings == warned.warnings
    data["warnings"] = ["rank_deficient"]
    with pytest.raises(ValidationError, match="engine"):
        FitResult.model_validate(data)


def test_a_batch_item_with_an_engine_warning_is_a_warning_that_quotes_it() -> None:
    status, reason = _verdict(_at_bound())
    assert status == "warning"
    assert reason is not None
    (warning,) = _engine(_at_bound())
    assert warning.message in reason


def test_a_finite_error_core_calls_unidentified_reaches_no_door_as_a_sigma(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_fit = spectrafit_core.fit

    def huge_amplitude_error(
        graph: spectrafit_core.FitGraph,
        data: spectrafit_core.MeasurementData,
        options: spectrafit_core.FitOptions,
    ) -> spectrafit_core.FitResult:
        result = real_fit(graph, data, options)
        parameters = dict(result.parameters)
        parameters[G_AMPLITUDE] = parameters[G_AMPLITUDE].model_copy(update={"stderr": 1.1e10})
        said = f"parameters not determined by the data at working precision: {G_AMPLITUDE}; x"
        unidentified = spectrafit_core.ResultWarning(kind="parameter_unidentified", message=said)
        return result.model_copy(update={"parameters": parameters, "warnings": [unidentified]})

    monkeypatch.setattr(spectrafit_core, "fit", huge_amplitude_error)
    result = _fit(FitModel(components=(_peak(), _background())))
    assert result.outcome.covariance is not None
    assert G_AMPLITUDE in result.outcome.covariance.names
    stderr = {p.name: p.engine_sigma for p in result.outcome.parameters}
    assert stderr[G_AMPLITUDE] is None
    assert stderr[G_CENTER] is not None
    assert result.outcome.sigma_reason(G_AMPLITUDE) == "rank_deficient"
    stored = modelled_result(
        result,
        parents=("sha256:" + "1" * 64,),
        operation=OperationRef(name="fit", digest="sha256:" + "0" * 64),
        parent_conditions=((),),
    )
    (amplitude,) = (p for p in stored.parameters if p.name == G_AMPLITUDE)
    assert (amplitude.sigma, amplitude.sigma_method) == (None, None)
    covariance = stored.covariance
    assert covariance is not None
    row = covariance.names.index(G_AMPLITUDE)
    assert all(entry is None for entry in covariance.matrix[row])
    assert all(line[row] is None for line in covariance.matrix)
    with pytest.raises(CorrelationError, match="missing"):
        corr(covariance, G_AMPLITUDE, G_CENTER)
    assert -1.0 <= corr(covariance, G_CENTER, G_SIGMA) <= 1.0
    (row,) = (r for r in build_report(result, title="huge").parameters if r.name == G_AMPLITUDE)
    assert row.sigma is None
    assert "rank_deficient" in row.text
    bundle = mime_bundle(result)
    assert bundle is not None
    assert "1.1e+10" not in bundle.plain
    assert "rank_deficient" in [w["kind"] for w in json.loads(bundle.response)["warnings"]]


def _gate_fit(case: CaseName, replicate: int) -> FitResult:
    """Fit one replicate of a coverage-gate case with its true sigma.

    Args:
        case (CaseName): The gate case.
        replicate (int): The replicate.

    Returns:
        FitResult: The fit by the pinned spectrafit-core.
    """
    return fit_spectrum(case_request(case, replicate, "absolute"))


def _names(case: CaseName, component_id: str, *parameters: str) -> tuple[str, ...]:
    """Return the qualified names of parameters of one component of a gate case's model.

    Args:
        case (CaseName): The gate case.
        component_id (str): The component id.
        *parameters (str): Parameter names of that component, in the order wanted.

    Returns:
        tuple[str, ...]: The qualified names, built by `qualified`.
    """
    model = case_request(case, 0, "absolute").model
    (component,) = (c for c in model.components if c.id == component_id)
    return tuple(qualified(component, p) for p in parameters)


def _free(result: FitResult) -> tuple[str, ...]:
    """Return the names of the parameters a fit varied, model order.

    Args:
        result (FitResult): The fit.

    Returns:
        tuple[str, ...]: The free names.
    """
    return tuple(p.name for p in result.outcome.parameters if p.vary)


def test_real_core_names_the_far_peak_of_d2_and_only_it() -> None:
    result = _gate_fit("D2", 0)
    far = _names("D2", "far", "amplitude", "center", "sigma")
    named = [(w.kind, w.parameters) for w in _engine(result)]
    assert named == [("rank_deficient", far)]
    stderr = {p.name: p.engine_sigma for p in result.outcome.parameters}
    assert all(stderr[n] is None for n in far)
    assert all(stderr[n] is not None for n in _free(result) if n not in far)
    assert all(result.outcome.sigma_reason(n) == "rank_deficient" for n in far)


def test_real_core_names_the_amplitudes_of_d1_replicate_45_and_gives_no_error_there() -> None:
    """Two peaks that stayed together: the end point is not stationary (decrease 1.6 in chi2).

    Core names both amplitudes and gives no standard error and no covariance there. A finite
    error of a named parameter is withheld by the adapter all the same
    (`test_core_adapter.test_the_names_core_states_are_withheld_and_no_others`).
    """
    result = fit_spectrum(stopped_early(45, "absolute"))
    amplitudes = (*_names("D1", "a", "amplitude"), *_names("D1", "b", "amplitude"))
    shapes = (*_names("D1", "a", "center", "sigma"), *_names("D1", "b", "center", "sigma"))
    assert [(w.kind, w.parameters) for w in _engine(result)] == [
        ("rank_deficient", amplitudes),
        ("parameter_poorly_determined", shapes),  # withholds nothing
    ]
    stderr = {p.name: p.engine_sigma for p in result.outcome.parameters}
    assert not result.outcome.success
    assert not result.stationarity.passed
    assert set(stderr.values()) == {None}
    assert (result.outcome.covariance, result.outcome.covariance_dof) == (None, None)
    reasons = {n: result.outcome.sigma_reason(n) for n in _free(result)}
    assert reasons == {
        n: "rank_deficient" if n in amplitudes else "no_covariance" for n in _free(result)
    }


def _reworded(
    monkeypatch: pytest.MonkeyPatch, kind: str, message: str
) -> spectrafit_core.ResultWarning:
    """Make core's fit carry one warning of this kind, in a wording that names no parameter.

    Args:
        monkeypatch (pytest.MonkeyPatch): The fixture.
        kind (str): Core's warning kind.
        message (str): The reworded message.

    Returns:
        spectrafit_core.ResultWarning: The warning the patched fit returns.
    """
    real_fit = spectrafit_core.fit
    warning = spectrafit_core.ResultWarning.model_validate({"kind": kind, "message": message})

    def reworded(
        graph: spectrafit_core.FitGraph,
        data: spectrafit_core.MeasurementData,
        options: spectrafit_core.FitOptions,
    ) -> spectrafit_core.FitResult:
        result = real_fit(graph, data, options)
        return result.model_copy(update={"warnings": [warning]})

    monkeypatch.setattr(spectrafit_core, "fit", reworded)
    return warning


@pytest.mark.parametrize(
    ("kind", "mapped", "reason"),
    [
        ("parameter_unidentified", "rank_deficient", "rank_deficient"),
        ("covariance_ill_conditioned", "ill_conditioned", "not_estimated"),
    ],
)
def test_a_warning_whose_names_cannot_be_read_withholds_every_free_error(
    monkeypatch: pytest.MonkeyPatch, kind: str, mapped: str, reason: str
) -> None:
    _reworded(monkeypatch, kind, "Some parameters (see the log) were not identified.")
    result = _fit(FitModel(components=(_peak(), _background())))
    free = _free(result)
    assert free == (G_AMPLITUDE, G_CENTER, G_SIGMA, BG_INTERCEPT)
    assert [(w.kind, w.parameters) for w in _engine(result)] == [(mapped, free)]
    stderr = {p.name: p.engine_sigma for p in result.outcome.parameters}
    assert all(stderr[n] is None for n in free)
    assert all(result.outcome.sigma_reason(n) == reason for n in free)
    assert result.outcome.sigma_reason(BG_SLOPE) == "fixed"
    covariance = result.outcome.covariance
    assert covariance is not None
    assert all(entry is None for row in covariance.matrix for entry in row)


def test_an_at_bound_warning_whose_names_cannot_be_read_withholds_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _reworded(monkeypatch, "parameter_at_bound", "Some parameters sit on a bound.")
    result = _fit(FitModel(components=(_peak(), _background())))
    assert [(w.kind, w.parameters) for w in _engine(result)] == [("parameter_at_bound", ())]
    stderr = {p.name: p.engine_sigma for p in result.outcome.parameters}
    assert all(stderr[n] is not None for n in _free(result))


def _t0_reason(result: FitResult, name: str) -> str | None:
    """Return the reason SF2's own T0 covariance gives no sigma for a parameter, or None.

    Args:
        result (FitResult): The fit.
        name (str): The qualified parameter name.

    Returns:
        str | None: The `NoSigma` reason of the T0 entry, or None when T0 has a sigma.
    """
    (entry,) = (p for p in result.uncertainty.parameters if p.name == name)
    return entry.sigma.reason if isinstance(entry.sigma, NoSigma) else None


def test_the_report_shows_no_engine_sigma_where_t0_calls_the_parameter_rank_deficient() -> None:
    """An engine may give a finite error where T0 finds no rank; no report row shows it.

    Core gives none at D1 replicate 45; `UnprovenErrors` stands for an engine that does.
    """
    (a_center,) = _names("D1", "a", "center")
    result = fit_spectrum(stopped_early(45, "absolute"), engine=UnprovenErrors(0.4))
    stderr = {p.name: p.engine_sigma for p in result.outcome.parameters}
    assert stderr[a_center] is not None
    assert _t0_reason(result, a_center) == "rank_deficient"
    rows = {r.name: r for r in build_report(result, title="d1").parameters}
    assert (rows[a_center].sigma, rows[a_center].sigma_method) == (None, None)
    assert "rank_deficient" in rows[a_center].text
    assert "±" not in rows[a_center].text
    amplitude = _names("D1", "a", "amplitude")[0]
    assert "rank_deficient" in rows[amplitude].text
    for name, row in rows.items():
        if _t0_reason(result, name) == "rank_deficient":
            assert row.sigma is None, name


def test_the_report_of_an_interior_fit_keeps_every_engine_sigma() -> None:
    result = _gate_fit("G1", 0)
    rows = build_report(result, title="g1").parameters
    assert all(_t0_reason(result, r.name) is None for r in rows if r.vary)
    for row, parameter in zip(rows, result.outcome.parameters, strict=True):
        assert row.sigma == parameter.engine_sigma
        if parameter.vary:
            assert row.sigma is not None
            assert "±" in row.text
