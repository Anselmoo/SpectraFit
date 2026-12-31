"""Correlated residuals warn on the fit, in every door.

The expected verdict never comes from the code under test: `_oracle` forms the residuals of a
scenario from the fitted values with the curve written out in numpy, sums the Ljung-Box statistic
from `numpy.correlate` and takes the tail from `scipy.stats.chi2`. The unchanged numbers are
compared with the engine asked directly and with `scipy.optimize.curve_fit`.
"""

import asyncio
import functools
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pytest
from fastmcp import Client
from hypothesis import example, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from scipy import stats
from scipy.optimize import curve_fit

import spectrafit as sf
from spectrafit.assess.lenses.correlation import ensemble_from_table
from spectrafit.assess.lenses.residuals import DiagnosticThresholds, residual_diagnostics
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.fitting import (
    BatchItem,
    CorrelatedResidualsWarning,
    FitData,
    FitError,
    FitRequest,
    FitResult,
    FitSettings,
    TrfSettings,
    default_engine,
    fit_spectrum,
    results_csv,
    run_batch,
)
from spectrafit.fitting import autocorrelation as unit
from spectrafit.fitting.run import fit_data_from_signal, modelled_result
from spectrafit.mcp import build_server
from spectrafit.model.components import (
    ArctanStep,
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LorentzianPeak,
    ParameterSpec,
    TrueVoigtPeak,
)
from spectrafit.notebook import mime_bundle
from spectrafit.project import ModelledResult, ResidualCorrelation, content_hash
from spectrafit.project.session import PROJECT_ENV, ProjectSession, init_project, open_project
from spectrafit.project.tiers import OperationRef, RawSignal
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.report.build import build_report
from spectrafit.report.renderers import render_html, render_json, render_markdown, render_notebook
from spectrafit.steps.paths import PathPolicy, ProjectPath
from spectrafit.synthetic.scenarios import ScenarioName, scenario

type Vector = npt.NDArray[np.float64]

KIND: Final = "correlated_residuals"
VERSION: Final = "residual-diagnostics-1"
FITS: Final = 500
DETECTED_MIN: Final = 0.99
FALSE_ALARM_MAX: Final = 0.03


def _request(
    name: ScenarioName,
    replicate: int,
    *,
    weighted: bool = True,
    settings: FitSettings | None = None,
) -> FitRequest:
    """Return the fit request of one seeded replicate of a scenario, started at the truth.

    Returns:
        FitRequest: The request, with the true sigma when weighted.
    """
    signal = scenario(name, replicate=replicate)
    data = FitData(
        x=signal.axis,
        y=signal.values,
        sigma=signal.sigma if weighted else None,
        axis_unit="1",
        value_unit="1",
    )
    return FitRequest(model=signal.spec.model, data=data, settings=settings or TrfSettings())


@functools.cache
def _fit(name: ScenarioName, replicate: int) -> FitResult:
    return fit_spectrum(_request(name, replicate))


def _curve(result: FitResult) -> Vector:
    """Evaluate the fitted scenario curve from its formulas: constant, Gaussians, Lorentzians.

    Returns:
        Vector: The curve at the data axis.
    """
    x = np.asarray(result.request.data.x)
    value = {p.name: p.value for p in result.outcome.parameters}
    curve = np.zeros_like(x)
    for component in result.request.model.components:
        cell = {
            name.removeprefix(f"{component.id}."): number
            for name, number in value.items()
            if name.startswith(f"{component.id}.")
        }
        if "c" in cell:
            curve += cell["c"]
            continue
        z = (x - cell["center"]) / cell["sigma"]
        lorentzian = isinstance(component, LorentzianPeak)
        profile = 1.0 / (1.0 + z**2) if lorentzian else np.exp(-0.5 * z**2)
        curve += cell["amplitude"] * profile
    return curve


def _oracle_p(residuals: Vector) -> float:
    """Return the Ljung-Box p-value over ten lags by `numpy.correlate` and `scipy.stats.chi2`.

    Returns:
        float: The p-value.
    """
    e = residuals - np.mean(residuals)
    n = e.size
    acf = np.correlate(e, e, mode="full")[n - 1 :]
    r = acf[1:11] / acf[0]
    q = n * (n + 2) * float(np.sum(r**2 / (n - np.arange(1, 11))))
    return float(stats.chi2.sf(q, 10))


def _oracle(result: FitResult) -> bool:
    """Tell whether the fit should warn, from its data and fitted values alone.

    Returns:
        bool: True if the oracle's p-value is below 0.005.
    """
    data = result.request.data
    residuals = np.asarray(data.y) - _curve(result)
    if data.sigma is not None:
        residuals = residuals / np.asarray(data.sigma)
    return _oracle_p(residuals) < 0.005


def _warned(result: FitResult) -> bool:
    return [w.kind for w in result.warnings].count(KIND) == 1


@pytest.mark.parametrize(
    ("name", "least", "most"),
    [
        ("G7", DETECTED_MIN, 1.0),
        ("G1", 0.0, FALSE_ALARM_MAX),
        ("G2", 0.0, FALSE_ALARM_MAX),
        ("G3", 0.0, FALSE_ALARM_MAX),
    ],
)
def test_rates_of_500_fits_with_correlated_and_with_white_noise(
    name: ScenarioName, least: float, most: float
) -> None:
    """G7 (AR(1), rho 0.5) warns in at least 99 %, each of G1 to G3 (white) in at most 3 %."""
    fits = [fit_spectrum(_request(name, replicate)) for replicate in range(FITS)]
    warned = [_warned(fit) for fit in fits]
    assert warned == [_oracle(fit) for fit in fits]
    assert least * FITS <= sum(warned) <= most * FITS, sum(warned)


OPTIONS: Final = ColumnsOptions(
    table=TableFormat(delimiter=",", header_rows=1), axis_unit="eV", value_unit="1"
)
MODEL: Final = FitModel(
    components=(
        ConstantBackground(id="bg", c=ParameterSpec(value=9.0)),
        GaussianPeak(
            id="p",
            amplitude=ParameterSpec(value=90.0, min=0.0),
            center=ParameterSpec(value=49.5),
            sigma=ParameterSpec(value=3.5, min=0.1),
        ),
    )
)


def _project(folder: Path, name: ScenarioName) -> tuple[ProjectSession, str]:
    """Make a project whose ``s.csv`` holds replicate 0 of a scenario, and read it.

    Returns:
        tuple[ProjectSession, str]: The session and the content id of the stored signal.
    """
    folder.mkdir()
    signal = scenario(name, replicate=0)
    lines = ["x,y", *(f"{a!r},{b!r}" for a, b in zip(signal.axis, signal.values, strict=True))]
    (folder / "s.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    init_project(folder)
    session = sf.open_project(folder)
    read = sf.read(path=ProjectPath.model_validate("s.csv"), options=OPTIONS, project=session)
    return session, read.content_ids[0]


def _mcp(root: Path, tool: str, step: dict[str, object]) -> str:
    """Call one tool of the MCP server bound to the project.

    Returns:
        str: The structured content the client receives, as JSON.
    """

    async def call() -> str:
        session = open_project(root, policy=PathPolicy.STRICT)
        async with Client(build_server(project=session)) as client:
            result = await client.call_tool(tool, {"step": step})
            return json.dumps(result.structured_content)

    return asyncio.run(call())


def _kinds(document: str) -> list[str]:
    """Read the warning kinds of a fit or a report from the JSON a door gave.

    Returns:
        list[str]: The kinds, in order.
    """
    return [w["kind"] for w in json.loads(document)["warnings"]]


def test_doors_all_carry_the_warning_of_one_fit_and_the_report_flag_agrees(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every door of a correlated fit carries the warning, every door of a white one does not."""
    monkeypatch.delenv(PROJECT_ENV, raising=False)
    names: tuple[ScenarioName, ScenarioName] = ("G7", "G1")
    for name in names:
        _doors_agree(tmp_path / name, name, capsys)
    _another_version_is_reported_under_its_own_name()


def _doors_agree(folder: Path, name: ScenarioName, capsys: pytest.CaptureFixture[str]) -> None:
    """Fit one scenario through every door and require the oracle's verdict in each."""
    session, source = _project(folder, name)
    expected = name == "G7"
    sentence = "the error bars assume independent noise"
    cause = "correlated noise or a wrong or incomplete model can cause this pattern"

    result = sf.fit(source=source, model=MODEL, project=session)
    assert _oracle(result) == expected
    assert _warned(result) == expected
    found = [w for w in result.warnings if isinstance(w, CorrelatedResidualsWarning)]
    assert len(found) == expected
    assert all(sentence in w.message and cause in w.message for w in found)
    assert all(VERSION in w.message and w.level_version == VERSION for w in found)

    # a batch row, its CSV and its notebook view
    signal = session.fetch(source)
    assert isinstance(signal, RawSignal)
    table = run_batch([BatchItem(label="one", data=fit_data_from_signal(signal))], MODEL)
    (row,) = table.rows
    assert row.result is not None
    assert _warned(row.result) == expected
    assert row.status == ("warning" if expected else "ok")
    assert ("Correlated residuals" in (row.reason or "")) == expected
    assert ("Correlated residuals" in results_csv(table)) == expected
    table_view = mime_bundle(table)
    assert table_view is not None
    assert ("Correlated residuals" in table_view.plain) == expected

    # the stored fit, read back from the object store after the fresh-process replay
    assert result.result_id is not None
    sf.commit(target=result.result_id, project=session)
    stored = sf.open_project(folder).fetch(result.result_id)
    assert isinstance(stored, ModelledResult)
    assert stored.residual_correlation == ResidualCorrelation(
        verdict=KIND if expected else "none_found", level_version=VERSION
    )

    # the command line, as text and as JSON
    argv = ["fit", "fit", "--project", str(folder), "--source", source]
    argv += ["--model", MODEL.model_dump_json(), "--yes"]
    assert run_cli(app, argv) == codes.OK
    assert (f"  {KIND}: Correlated residuals" in capsys.readouterr().out) == expected
    assert run_cli(app, [*argv, "--json"]) == codes.OK
    assert (KIND in _kinds(capsys.readouterr().out)) == expected

    # the notebook view of the fit
    view = mime_bundle(result)
    assert view is not None
    assert (KIND in view.plain, KIND in view.html) == (expected, expected)

    # the report, its renderings and its flag
    report = build_report(result, title="t")
    assert (KIND in {w.kind for w in report.warnings}) == expected
    for text in (render_markdown(report), render_html(report), render_notebook(report)):
        assert (KIND in text) == expected
    assert (KIND in _kinds(render_json(report))) == expected
    assert report.residual_diagnostics.thresholds.version == VERSION
    assert ("AUTOCORRELATED" in report.residual_diagnostics.flags) == expected

    # the MCP JSON of the fit and of the report
    model = json.loads(MODEL.model_dump_json())
    fitted = _mcp(folder, "fit_fit", {"source": source, "model": model})
    assert (KIND in _kinds(fitted)) == expected
    request = json.loads(result.request.model_dump_json())
    shown = _mcp(folder, "report_build_report", {"request": request, "title": "t"})
    assert (KIND in _kinds(shown)) == expected


def _another_version_is_reported_under_its_own_name() -> None:
    """Judge a correlated and a white fit under a second version, both ways round."""
    other = "residual-diagnostics-other"
    for name, alpha, flagged in (("G7", 1e-300, False), ("G1", 0.999, True)):
        result = _fit("G7" if name == "G7" else "G1", 0)
        levels = DiagnosticThresholds(
            version=other, normality_alpha=0.005, autocorrelation_alpha=alpha
        )
        report = build_report(result, title="t", thresholds=levels)
        assert ("AUTOCORRELATED" in report.residual_diagnostics.flags) is flagged
        assert report.residual_diagnostics.thresholds.version == other
        assert f"| thresholds_version | {other} |" in render_markdown(report)
        said = [w.message for w in report.warnings if w.kind == KIND]
        assert len(said) == (name == "G7")
        assert all(VERSION in message and other not in message for message in said)
        assert result.residual_correlation is not None
        assert result.residual_correlation.level_version == VERSION


def test_doors_agree_on_thirty_fits_of_each_noise_with_and_without_a_sigma() -> None:
    """The report's flag equals the fit's verdict and the oracle, fit by fit."""
    names: tuple[ScenarioName, ...] = ("G1", "G3", "G5", "G6", "G7")
    for name in names:
        for replicate in range(30):
            result = fit_spectrum(_request(name, replicate, weighted=replicate % 2 == 0))
            flagged = "AUTOCORRELATED" in residual_diagnostics(result).flags
            assert _warned(result) == flagged == _oracle(result), (name, replicate)


def test_doors_a_fit_judged_under_an_earlier_level_keeps_its_name() -> None:
    """A stored fit of another version reads unchanged; the report judges under its own."""
    result = _fit("G7", 0)
    earlier = result.model_dump_json().replace(VERSION, "residual-diagnostics-0")
    read = FitResult.model_validate_json(earlier)
    assert read.residual_correlation is not None
    assert read.residual_correlation.level_version == "residual-diagnostics-0"
    report = build_report(read, title="t")
    assert report.residual_diagnostics.thresholds.version == VERSION
    (said,) = [w.message for w in report.warnings if w.kind == KIND]
    assert "residual-diagnostics-0" in said


def test_unchanged_values_standard_errors_and_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """A warned fit has the numbers of the engine, of scipy and of the same fit unwarned."""
    cases: list[tuple[FitRequest, bool]] = [
        (_request("G7", 0), True),
        (_request("G7", 1, weighted=False), True),
        (_stopped_early(), False),
    ]
    for request, success in cases:
        result = fit_spectrum(request)
        assert _warned(result)
        assert result.outcome.success is success
        asked = default_engine().solve(request)
        assert result.outcome == asked
        with monkeypatch.context() as patch:
            patch.setattr(unit, "AUTOCORRELATION_ALPHA", 0.0)
            silent = fit_spectrum(request)
        assert not _warned(silent)
        about = {"warnings", "residual_correlation"}
        assert result.model_dump_json(exclude=about) == silent.model_dump_json(exclude=about)
        others = [w for w in result.warnings if w.kind != KIND]
        assert others == list(silent.warnings)
        if success:
            _numbers_are_scipys(result)
            assert all(entry.shown is not None for entry in result.sigmas.parameters)


def _stopped_early() -> FitRequest:
    """Return a fit of correlated noise that one iteration cannot finish.

    Returns:
        FitRequest: The request; its start values are off the truth.
    """
    request = _request("G7", 2, settings=TrfSettings(iteration_limit=1))
    far = GaussianPeak(
        id="g",
        amplitude=ParameterSpec(value=10.0, min=0.0),
        center=ParameterSpec(value=30.0),
        sigma=ParameterSpec(value=8.0, min=0.1),
    )
    background = ConstantBackground(id="bg", c=ParameterSpec(value=0.0))
    return request.model_copy(update={"model": FitModel(components=(background, far))})


def _numbers_are_scipys(result: FitResult) -> None:
    """Compare values and shown standard errors of a G7 fit with `curve_fit`."""

    def curve(x: Vector, c: float, amplitude: float, center: float, sigma: float) -> Vector:
        return c + amplitude * np.exp(-0.5 * ((x - center) / sigma) ** 2)

    data = result.request.data
    start = [p.value for p in result.outcome.parameters]
    assert [p.name.split(".")[1] for p in result.outcome.parameters] == [
        "c",
        "amplitude",
        "center",
        "sigma",
    ]
    values, covariance = curve_fit(
        curve,
        np.asarray(data.x),
        np.asarray(data.y),
        p0=start,
        sigma=data.sigma,
        absolute_sigma=data.sigma is not None,
    )
    shown = [entry.shown for entry in result.sigmas.parameters]
    assert start == pytest.approx(list(values), rel=1e-6)
    assert shown == pytest.approx(list(np.sqrt(np.diag(covariance))), rel=1e-3)


def test_unchanged_a_stored_result_differs_only_by_the_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stored parameters, covariance and T0 result do not depend on the verdict."""

    def stored(result: FitResult) -> ModelledResult:
        return modelled_result(
            result,
            parents=("sha256:" + "1" * 64,),
            operation=OperationRef(name="fit", digest="sha256:" + "2" * 64),
            parent_conditions=((),),
        )

    warned = stored(_fit("G7", 0))
    monkeypatch.setattr(unit, "AUTOCORRELATION_ALPHA", 0.0)
    silent = stored(fit_spectrum(_request("G7", 0)))
    assert warned != silent
    assert warned.model_copy(update={"residual_correlation": silent.residual_correlation}) == silent


def test_unchanged_a_batch_ensemble_takes_the_values_of_warned_rows() -> None:
    """Correlated residuals do not take a fitted value out of the parameter correlation."""
    items = [BatchItem(label=f"r{k}", data=_request("G7", k).data) for k in range(5)]
    table = run_batch(items, _request("G7", 0).model)
    assert [row.status for row in table.rows] == ["warning"] * 5
    assert ensemble_from_table(table).left_out == ()


def _data(x: list[float], y: list[float], *, masked: tuple[int, ...] = ()) -> FitData:
    return FitData(
        x=tuple(x),
        y=tuple(y),
        sigma=(1.0,) * len(x),
        masked=masked,
        axis_unit="1",
        value_unit="1",
    )


def _verdict(data: FitData) -> str:
    """Judge the data against a model of zero.

    Returns:
        str: The verdict.
    """
    record, warning = unit.residual_correlation(data, np.zeros(len(data.x)))
    assert (warning is not None) == (record.verdict == KIND)
    assert record.level_version == VERSION
    return record.verdict


WAVE: Final = [math.sin(0.3 * k) for k in range(60)]
"""Sixty residuals in which neighbours are nearly equal."""


def test_the_residuals_are_taken_in_the_order_of_the_axis_and_without_masked_points() -> None:
    order = np.random.default_rng(3).permutation(60)
    x = [float(k) for k in range(60)]
    assert _verdict(_data(x, WAVE)) == KIND
    # the same spectrum given in another order is the same spectrum
    assert _verdict(_data([x[k] for k in order], [WAVE[k] for k in order])) == KIND
    # the same values put at other places of the axis are not correlated
    assert _verdict(_data(x, [WAVE[k] for k in order])) == "none_found"
    # a masked stretch of the wave is not tested: white points carry the verdict
    white = np.random.default_rng(5).normal(size=60).tolist()
    both = _data([float(k) for k in range(120)], [*white, *(9.0 * v for v in WAVE)])
    assert _verdict(both) == KIND
    masked = both.model_copy(update={"masked": tuple(range(60, 120))})
    assert _verdict(masked) == "none_found"


@pytest.mark.parametrize(
    ("y", "verdict"),
    [
        ([1.0, -1.0], "not_tested"),
        ([1.0, -1.0, 2.0], "none_found"),
        ([1.0, -1.0, 2.0, 0.0], "none_found"),
        ([2.5] * 20, "not_tested"),
        ([0.0] * 20, "not_tested"),
    ],
)
def test_too_few_equal_or_zero_residuals_are_not_tested(y: list[float], verdict: str) -> None:
    assert _verdict(_data([float(k) for k in range(len(y))], y)) == verdict


def _ar1(size: int) -> Vector:
    """Draw unit-variance AR(1) noise with rho 0.9 (seed 11).

    Returns:
        Vector: The noise.
    """
    white = np.random.default_rng(11).normal(size=size)
    noise = white.copy()
    for k in range(1, size):
        noise[k] = 0.9 * noise[k - 1] + math.sqrt(1.0 - 0.81) * white[k]
    return noise


def _peak_request(
    x: Vector, peak: GaussianPeak, *, offset: float, noise: Vector | None, sigma: float | None
) -> FitRequest:
    """Ask for a Gaussian on a constant, started 10 % off, on its own curve plus the noise.

    Returns:
        FitRequest: The request at the default settings.
    """
    height, center, width = peak.amplitude.value, peak.center.value, peak.sigma.value
    y = offset + height * np.exp(-0.5 * ((x - center) / width) ** 2)
    y = y if noise is None else y + noise
    data = FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=None if sigma is None else (sigma,) * x.size,
        axis_unit="1",
        value_unit="1",
    )
    start = _peak(0.9 * height, center + 0.1 * width, 1.1 * width)
    background = ConstantBackground(id="bg", c=ParameterSpec(value=offset + 1.0))
    return FitRequest(model=FitModel(components=(background, start)), data=data)


def _peak_fit(
    x: Vector, peak: GaussianPeak, *, offset: float, noise: Vector | None, sigma: float | None
) -> FitResult:
    """Fit the request of `_peak_request`.

    Returns:
        FitResult: The fit.
    """
    return fit_spectrum(_peak_request(x, peak, offset=offset, noise=noise, sigma=sigma))


def _peak(height: float, center: float, width: float) -> GaussianPeak:
    return GaussianPeak(
        id="p",
        amplitude=ParameterSpec(value=height),
        center=ParameterSpec(value=center),
        sigma=ParameterSpec(value=width, min=1e-6),
    )


@pytest.mark.parametrize("sigma", [1.0, None])
@pytest.mark.parametrize("offset", [1e6, 6e7, 1e8, 1e9, 1e11, 1e13])
def test_real_noise_on_a_large_offset_is_tested_and_the_report_keeps_its_numbers(
    offset: float, sigma: float | None
) -> None:
    """Noise that float64 resolves is noise, however small a part of the data it is."""
    x = np.linspace(0.0, 10.0, 200)
    peak = _peak(100.0, 5.0, 1.0)
    result = _peak_fit(x, peak, offset=offset, noise=_ar1(x.size), sigma=sigma)
    assert _oracle(result)
    assert _warned(result)
    section = residual_diagnostics(result)
    assert section.status == "computed"
    assert "AUTOCORRELATED" in section.flags
    assert section.qq
    assert section.normality is not None
    assert build_report(result, title="t").residual_diagnostics == section


def test_noise_below_the_rounding_of_its_offset_is_not_tested() -> None:
    """Unit noise on 1e15 is under eight epsilons of the data and the model: the stated limit."""
    x = np.linspace(0.0, 10.0, 200)
    result = _peak_fit(x, _peak(100.0, 5.0, 1.0), offset=1e15, noise=_ar1(x.size), sigma=1.0)
    _is_not_tested(result)


def test_a_wrong_model_of_noise_free_data_is_tested() -> None:
    """No parameters of one Gaussian give two, so the misfit is the model's and it warns."""
    x = np.linspace(-6.0, 9.0, 201)
    for share in (1e-9, 1e-6, 1e-2):
        second = 90.0 * share * np.exp(-0.5 * ((x - 3.0) / 0.8) ** 2)
        result = _peak_fit(x, _peak(90.0, 0.0, 1.0), offset=9.0, noise=second, sigma=None)
        assert _warned(result), share


@pytest.mark.parametrize("sigma", [1.0, None])
@pytest.mark.parametrize("offset", [0.0, 9.0, 1e6])
@pytest.mark.parametrize(("center", "width"), [(0.0, 1.0), (50.0, 3.0), (7112.0, 1.0), (1e5, 0.5)])
def test_an_exact_fit_is_not_tested_and_the_report_agrees(
    center: float, width: float, offset: float, sigma: float | None
) -> None:
    """Noise-free data leave rounding and the solver's last step, at any place of the axis.

    The tolerance is 1e-8, where the solver's last step is left over; at the default it can be
    gone altogether (`test_an_exact_fit_at_the_default_tolerance_is_not_tested`).
    """
    x = np.linspace(center - 6.0 * width, center + 6.0 * width, 151)
    peak = _peak(90.0, center, width)
    loose = TrfSettings(convergence_tolerance=1e-8)
    request = _peak_request(x, peak, offset=offset, noise=None, sigma=sigma)
    result = fit_spectrum(request.model_copy(update={"settings": loose}))
    assert result.residual_correlation is not None
    assert result.residual_correlation.verdict == "not_tested"
    assert not _warned(result)
    section = residual_diagnostics(result)
    assert (section.status, section.reason) == ("not_available", "rounding_residuals")
    assert "AUTOCORRELATED" not in section.flags


@pytest.mark.parametrize("sigma", [1.0, None])
@pytest.mark.parametrize("offset", [0.0, 9.0, 1e6])
@pytest.mark.parametrize(("center", "width"), [(0.0, 1.0), (50.0, 3.0), (7112.0, 1.0), (1e5, 0.5)])
def test_an_exact_fit_at_the_default_tolerance_is_not_tested(
    center: float, width: float, offset: float, sigma: float | None
) -> None:
    """The default tolerance can reach the data exactly: the reason then says so."""
    x = np.linspace(center - 6.0 * width, center + 6.0 * width, 151)
    peak = _peak(90.0, center, width)
    _is_not_tested(_peak_fit(x, peak, offset=offset, noise=None, sigma=sigma))


def _exact_fit(
    truth: tuple[tuple[str, float, float, float], ...],
    start: float,
    *,
    offset: float = 9.0,
    sigma: float | None = None,
) -> FitResult:
    """Fit peaks on a constant to their own noise-free curve, started at ``start`` of the truth.

    Args:
        truth (tuple[tuple[str, float, float, float], ...]): Kind, height, centre and width of
            each peak.
        start (float): Factor on the heights and widths; a centre starts 0.05 off.
        offset (float): The constant.
        sigma (float | None): The sigma of every point.

    Returns:
        FitResult: The fit.
    """
    first, last = truth[0], truth[-1]
    x = np.linspace(first[2] - 6.0 * first[3], last[2] + 7.0 * last[3], 201)
    y = np.full_like(x, offset)
    peaks: list[GaussianPeak | LorentzianPeak] = []
    for k, (kind, height, center, width) in enumerate(truth):
        z = (x - center) / width
        y += height * (np.exp(-0.5 * z**2) if kind == "gauss" else 1.0 / (1.0 + z**2))
        shape = GaussianPeak if kind == "gauss" else LorentzianPeak
        peaks.append(
            shape(
                id=f"p{k}",
                amplitude=ParameterSpec(value=height * start, min=0.0),
                center=ParameterSpec(value=center + 0.05 * width * (-1) ** k),
                sigma=ParameterSpec(value=width * start, min=1e-3 * width),
            )
        )
    level = ConstantBackground(id="bg", c=ParameterSpec(value=offset + start))
    data = FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=None if sigma is None else (sigma,) * x.size,
        axis_unit="1",
        value_unit="1",
    )
    return fit_spectrum(FitRequest(model=FitModel(components=(level, *peaks)), data=data))


def _is_not_tested(result: FitResult) -> None:
    """Require no verdict, no warning and no report section of an exact fit.

    A fit at the default tolerance can reach the data exactly. Residuals that are all 0 have
    ``no_scale`` without a sigma and are ``constant_residuals`` with one; any other rest is
    rounding.
    """
    assert result.residual_correlation is not None
    assert result.residual_correlation.verdict == "not_tested"
    assert not _warned(result)
    section = residual_diagnostics(result)
    all_zero = "no_scale" if result.request.data.sigma is None else "constant_residuals"
    expected = all_zero if result.outcome.rss == 0.0 else "rounding_residuals"
    assert (section.status, section.reason) == ("not_available", expected)
    assert "AUTOCORRELATED" not in section.flags


@pytest.mark.parametrize("start", [0.95, 0.97, 1.03, 1.05, 1.08])
@pytest.mark.parametrize("sigma", [None, 1.0])
@pytest.mark.parametrize("center", [0.0, 7112.0, 1e5, 1e6])
def test_an_exact_fit_of_two_peaks_far_along_the_axis_is_not_tested(
    center: float, sigma: float | None, start: float
) -> None:
    """The derivative of a centre at 1e5 needs a step of the peak's width, not of 1e5."""
    peaks = (("gauss", 90.0, center, 1.0), ("gauss", 45.0, center + 2.5, 0.8))
    result = _exact_fit(peaks, start, sigma=sigma)
    assert result.stationarity.passed
    _is_not_tested(result)


@st.composite
def _peaks(draw: st.DrawFn) -> tuple[tuple[str, float, float, float], ...]:
    """Draw one to three overlapping peaks: kind, height, centre and width of each.

    Returns:
        tuple[tuple[str, float, float, float], ...]: The peaks, in axis order.
    """
    center = draw(st.sampled_from([0.0, 50.0, 7112.0, 1e5, 1e6]))
    width = draw(st.floats(min_value=0.13, max_value=3.0))
    gap = draw(st.floats(min_value=2.0, max_value=5.0)) * width
    kinds = draw(st.lists(st.sampled_from(["gauss", "lorentz"]), min_size=1, max_size=3))
    return tuple(
        (kind, 90.0 / (k + 1), center + k * gap, width * (1.0 - 0.1 * k))
        for k, kind in enumerate(kinds)
    )


@settings(deadline=None, max_examples=60)
@given(
    peaks=_peaks(),
    start=st.floats(min_value=0.95, max_value=1.05),
    offset=st.sampled_from([0.0, 9.0, 1e4, 1e7]),
    sigma=st.sampled_from([None, 0.01, 1.0, 30.0]),
)
@example(peaks=(("gauss", 90.0, 0.0, 1.0),), start=1.0, offset=9.0, sigma=None)
@example(peaks=(("gauss", 90.0, 0.0, 1.0),), start=1.0, offset=9.0, sigma=1.0)
def test_no_exact_fit_warns_at_any_place_of_the_axis(
    peaks: tuple[tuple[str, float, float, float], ...],
    start: float,
    offset: float,
    sigma: float | None,
) -> None:
    """One to three peaks, every offset and weight: a fit that finds its curve never warns."""
    _is_not_tested(_exact_fit(peaks, start, offset=offset, sigma=sigma))


@pytest.mark.parametrize("sigma", [1.0, None])
@pytest.mark.parametrize("offset", [1e7, 1e10, 1e12])
def test_real_noise_under_two_peaks_far_along_the_axis_is_tested(
    offset: float, sigma: float | None
) -> None:
    """The search for an exact fit does not take noise of a ten-billionth of the data for one."""
    x = np.linspace(7106.0, 7122.0, 200)
    second = 45.0 * np.exp(-0.5 * ((x - 7114.5) / 0.8) ** 2)
    noise = _ar1(x.size) + second
    y = offset + 90.0 * np.exp(-0.5 * (x - 7112.0) ** 2) + noise
    data = FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=None if sigma is None else (sigma,) * x.size,
        axis_unit="1",
        value_unit="1",
    )
    peaks = (_peak(88.0, 7112.1, 1.05), _peak(46.0, 7114.4, 0.85).model_copy(update={"id": "q"}))
    level = ConstantBackground(id="bg", c=ParameterSpec(value=offset))
    result = fit_spectrum(FitRequest(model=FitModel(components=(level, *peaks)), data=data))
    assert _oracle(result)
    assert _warned(result)
    assert residual_diagnostics(result).status == "computed"


def test_a_fit_that_is_not_tested_says_so_to_the_reader(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The notebook and the command line name a skipped test, and only a skipped one."""
    said = "residual correlation: not tested"
    x = np.linspace(-5.0, 5.0, 101)
    for noise, skipped in ((None, True), (np.random.default_rng(2).normal(size=101), False)):
        result = _peak_fit(x, _peak(90.0, 0.0, 1.0), offset=9.0, noise=noise, sigma=1.0)
        view = mime_bundle(result)
        assert view is not None
        assert ("not tested" in view.plain, "not tested" in view.html) == (skipped, skipped)
    monkeypatch.delenv(PROJECT_ENV, raising=False)
    session, noisy = _project(tmp_path / "p", "G1")
    axis = np.linspace(35.0, 63.0, 101)
    y = 9.0 + 90.0 * np.exp(-0.5 * ((axis - 49.0) / 3.0) ** 2)
    lines = ["x,y", *(f"{a!r},{b!r}" for a, b in zip(axis.tolist(), y.tolist(), strict=True))]
    (tmp_path / "p" / "exact.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    exact = sf.read(path=ProjectPath.model_validate("exact.csv"), options=OPTIONS, project=session)
    for source, skipped in ((exact.content_ids[0], True), (noisy, False)):
        argv = ["fit", "fit", "--project", str(tmp_path / "p"), "--source", source]
        assert run_cli(app, [*argv, "--model", MODEL.model_dump_json(), "--yes"]) == codes.OK
        assert (said in capsys.readouterr().out) is skipped
        fit = sf.fit(source=source, model=MODEL, project=session)
        argv = ["report", "build-report", "--title", "t"]
        assert run_cli(app, [*argv, "--request", fit.request.model_dump_json()]) == codes.OK
        assert (f"{said} (rounding_residuals)" in capsys.readouterr().out) is skipped


def test_a_fit_written_before_the_check_says_that_it_was_not_tested() -> None:
    result = _fit("G1", 0).model_copy(update={"residual_correlation": None})
    view = mime_bundle(result)
    assert view is not None
    assert "not tested" in view.plain


def test_residuals_are_rounding_up_to_eight_eps_of_data_and_model() -> None:
    """Below eight epsilons of ``|y| + |model|`` nothing is tested; above it, it is."""
    signal = np.full(60, 100.0)
    floor = 8.0 * float(np.finfo(np.float64).eps) * 200.0
    wave = np.array(WAVE) / math.sqrt(float(np.mean(np.square(WAVE))))
    for factor, verdict in ((0.9, "not_tested"), (1.1, KIND)):
        data = _data([float(k) for k in range(60)], (signal + factor * floor * wave).tolist())
        assert unit.residual_correlation(data, signal)[0].verdict == verdict


def _varied(
    curve: Callable[[Vector], Vector],
    values: tuple[float, ...],
    *,
    lower: float = -math.inf,
    upper: float = math.inf,
) -> unit.VariedParameters:
    """Give every parameter of a curve the same bounds.

    Returns:
        unit.VariedParameters: The parameters.
    """
    n = len(values)
    return unit.VariedParameters(curve=curve, values=values, lower=(lower,) * n, upper=(upper,) * n)


def test_what_a_step_of_the_parameters_removes_is_no_noise() -> None:
    """A small misfit along the curve's derivative is the solver's last step, across it noise."""
    wave, ones = np.array(WAVE), np.ones(60)
    x = [float(k) for k in range(60)]
    for size, shape, verdict in (
        (1e-9, wave, "not_tested"),
        (1e-9, ones, KIND),
        (1.1e-4, wave, "not_tested"),
        (1.6e-4, wave, KIND),
        # a misfit the solver could have seen is tested whatever its direction
        (1.0, wave, KIND),
    ):
        data = _data(x, (100.0 + size * wave).tolist())
        along = _varied(functools.partial(_line, np.full(60, 100.0), shape), (0.0,))
        record, _ = unit.residual_correlation(data, np.full(60, 100.0), parameters=along)
        assert record.verdict == verdict, (size, verdict)


def _line(base: Vector, shape: Vector, values: Vector) -> Vector:
    return base + values[0] * shape


@pytest.mark.parametrize("offset", [1e9, 1e10])
@pytest.mark.parametrize("seed", range(6))
def test_a_search_that_runs_away_does_not_turn_noise_into_rounding(
    seed: int, offset: float
) -> None:
    """Peaks lost in noise send the parameters far off; the noise under them stays noise."""
    x = np.linspace(7101.6, 7132.9, 88)
    white = np.random.default_rng(seed).normal(size=x.size)
    noise = white.copy()
    for k in range(1, x.size):
        noise[k] = 0.9 * noise[k - 1] + 0.436 * white[k]
    data = FitData(
        x=tuple(x.tolist()),
        y=tuple((offset + 300.0 * noise).tolist()),
        axis_unit="1",
        value_unit="1",
    )
    step = ArctanStep(
        id="s",
        amplitude=ParameterSpec(value=24.0, min=0.0),
        center=ParameterSpec(value=7111.9),
        sigma=ParameterSpec(value=1.3, min=1e-3),
    )
    peak = TrueVoigtPeak(
        id="v",
        amplitude=ParameterSpec(value=20.0, min=0.0),
        center=ParameterSpec(value=7119.1),
        sigma=ParameterSpec(value=1.2, min=1e-3),
        gamma=ParameterSpec(value=0.6, min=1e-4),
    )
    level = ConstantBackground(id="bg", c=ParameterSpec(value=offset + 1.0))
    result = fit_spectrum(FitRequest(model=FitModel(components=(level, step, peak)), data=data))
    assert _oracle_p(np.asarray(data.y) - _core_curve(result)) < 0.005
    assert _warned(result)


def _core_curve(result: FitResult) -> Vector:
    """Evaluate a fitted model through the engine, for the shapes `_curve` does not write out.

    Returns:
        Vector: The curve at the data axis.
    """
    values = {p.name: p.value for p in result.outcome.parameters}
    return default_engine().evaluate(result.request.model, result.request.data, values)


def test_the_curve_is_read_at_the_points_the_fit_used() -> None:
    """The curve follows the data: masked points are left out, any order is fine."""
    order = np.random.default_rng(3).permutation(60)
    wave, base = np.array(WAVE)[order], np.full(60, 100.0)
    y = base + 1e-9 * wave
    y[[0, 7]] = 5.0
    data = _data(order.astype(float).tolist(), y.tolist(), masked=(0, 7))
    along = _varied(functools.partial(_line, base, wave), (0.0,))
    assert unit.residual_correlation(data, base, parameters=along)[0].verdict == "not_tested"


def test_terms_that_cancel_set_the_rounding_of_a_masked_weighted_fit() -> None:
    """Terms of 1e6 that cancel to 100 round like 1e6, also with a mask and a sigma."""
    signal, ones = np.full(60, 100.0), np.ones(60)
    data = _data([float(k) for k in range(60)], (signal + 1e-10 * np.array(WAVE)).tolist())
    data = data.model_copy(update={"sigma": (4.0,) * 60, "masked": (0, 1)})
    for value, verdict in ((1e6, "not_tested"), (1.0, KIND)):
        line = _varied(functools.partial(_line, signal - value, ones), (value,))
        assert unit.residual_correlation(data, signal, parameters=line)[0].verdict == verdict


@given(st.floats(min_value=-1e12, max_value=1e12), st.sampled_from([1.0, None]))
def test_an_offset_under_the_data_does_not_hide_correlated_noise(
    offset: float, sigma: float | None
) -> None:
    data = FitData(
        x=tuple(float(k) for k in range(100)),
        y=tuple((offset + _ar1(100)).tolist()),
        sigma=None if sigma is None else (sigma,) * 100,
        axis_unit="1",
        value_unit="1",
    )
    level = _varied(functools.partial(_line, np.zeros(100), np.ones(100)), (offset,))
    record, _ = unit.residual_correlation(data, np.full(100, offset), parameters=level)
    assert record.verdict == KIND


X60: Final = np.linspace(-6.0, 6.0, 60)


@pytest.mark.parametrize("width", [1e-6, 0.13, 1.0, 1e4])
@pytest.mark.parametrize("center", [0.0, 50.0, 7112.0, 1e6])
def test_the_difference_step_follows_the_curve_not_the_size_of_the_centre(
    center: float, width: float
) -> None:
    """Every column of a Gaussian agrees with the derivative written out by hand."""
    x = center + width * X60
    # the widths the axis still resolves after it is rounded
    z = (x - center) / width

    def curve(values: Vector) -> Vector:
        height, middle, sigma = values
        return np.asarray(height * np.exp(-0.5 * ((x - middle) / sigma) ** 2))

    at = np.array([90.0, center, width])
    bell = np.exp(-0.5 * z**2)
    exact = (bell, 90.0 * bell * z / width, 90.0 * bell * z**2 / width)
    for lower in (-math.inf, 0.0):
        misfit = unit.Misfit(
            y=curve(at),
            unit=np.ones(60),
            used=np.arange(60),
            parameters=_varied(curve, tuple(at.tolist()), lower=lower),
        )
        for j, column in enumerate(exact):
            found = misfit.column(at, curve(at), j)
            # a centre is only known to its own float64 spacing
            rel = 1e-5 + 4.0 * float(np.spacing(center)) / width
            assert np.linalg.norm(found - column) <= rel * np.linalg.norm(column), (j, lower)


def test_a_parameter_on_its_bound_is_differenced_into_the_box() -> None:
    """On a bound the one-sided difference is second order; without any room it is zero."""
    seen: list[float] = []

    def curve(values: Vector) -> Vector:
        seen.append(float(values[0]))
        return np.asarray(np.exp(values[0] * X60 / 6.0))

    slope = X60 / 6.0 * np.exp(X60 / 6.0)
    for lower, upper in ((1.0, math.inf), (-math.inf, 1.0), (1.0, 1.0)):
        seen.clear()
        at = np.array([1.0])
        box = _varied(curve, (1.0,), lower=lower, upper=upper)
        misfit = unit.Misfit(y=X60, unit=np.ones(60), used=np.arange(60), parameters=box)
        found = misfit.column(at, np.exp(X60 / 6.0), 0)
        assert all(lower <= value <= upper for value in seen)
        assert found == pytest.approx(0.0 * slope if lower == upper else slope, rel=1e-5)


def test_a_curve_that_is_undefined_off_the_endpoint_is_tested_as_it_stands() -> None:
    """No derivative can be formed, so the misfit counts as noise and nothing raises."""
    signal = np.full(60, 100.0)
    data = _data([float(k) for k in range(60)], (signal + 1e-9 * np.array(WAVE)).tolist())

    def refuses(values: Vector) -> Vector:
        problem = f"undefined at {values.size} parameters"
        raise FitError(problem, "stay")

    def infinite(values: Vector) -> Vector:
        return np.full(60, math.inf * values.size)

    for curve in (refuses, infinite):
        record, _ = unit.residual_correlation(data, signal, parameters=_varied(curve, (1.0,)))
        assert record.verdict == KIND


def test_the_level_is_strict_at_its_boundary() -> None:
    def at(p: float) -> bool:
        box = unit.LjungBox(lags=1, lag1=0.0, statistic=1.0, p_value=p)
        return unit.is_correlated(box, 0.005)

    assert at(math.nextafter(0.005, 0.0))
    assert not at(0.005)
    assert not at(math.nextafter(0.005, 1.0))


@given(
    st.lists(st.floats(min_value=-1e3, max_value=1e3, width=32), min_size=3, max_size=80),
    st.integers(min_value=-40, max_value=40),
)
def test_the_verdict_ignores_the_unit_and_the_direction_of_the_axis(
    y: list[float], power: int
) -> None:
    x = [float(k) for k in range(len(y))]
    base = FitData(x=tuple(x), y=tuple(y), axis_unit="1", value_unit="1")
    zero = np.zeros(len(y))
    scaled = base.model_copy(update={"y": tuple(v * 2.0**power for v in y)})
    record, warning = unit.residual_correlation(base, zero)
    assert unit.residual_correlation(scaled, zero)[0] == record
    back = base.model_copy(update={"y": tuple(reversed(y))})
    mirrored = unit.residual_correlation(back, zero)[1]
    if warning is not None and warning.p_value < 0.004:
        assert mirrored is not None
        assert mirrored.statistic == pytest.approx(warning.statistic, rel=1e-6)


def _without_the_warning(body: dict[str, object]) -> None:
    body["warnings"] = []


def _without_the_verdict(body: dict[str, object]) -> None:
    body.pop("residual_correlation")


def _another_level(body: dict[str, object]) -> None:
    body["residual_correlation"] = {"verdict": KIND, "level_version": "other"}


def _another_verdict(body: dict[str, object]) -> None:
    body["residual_correlation"] = {"verdict": "none_found", "level_version": VERSION}


@pytest.mark.parametrize(
    "forge", [_without_the_warning, _without_the_verdict, _another_level, _another_verdict]
)
def test_a_result_whose_warning_and_verdict_disagree_is_refused(
    forge: Callable[[dict[str, object]], None],
) -> None:
    body = json.loads(_fit("G7", 0).model_dump_json())
    assert FitResult.model_validate(body) == _fit("G7", 0)
    forge(body)
    with pytest.raises(ValidationError, match="correlated residuals need exactly one warning"):
        FitResult.model_validate(body)


def test_a_result_whose_stored_form_has_another_verdict_is_refused() -> None:
    result = _fit("G7", 0)
    stored = modelled_result(
        result,
        parents=("sha256:" + "1" * 64,),
        operation=OperationRef(name="fit", digest="sha256:" + "2" * 64),
        parent_conditions=((),),
    )
    forged = stored.model_copy(update={"residual_correlation": None})
    for document, accepted in ((stored, True), (forged, False)):
        copy = result.model_copy(update={"result": document, "result_id": content_hash(document)})
        if accepted:
            assert FitResult.model_validate(copy).result == stored
            continue
        with pytest.raises(ValidationError, match="another verdict on correlated residuals"):
            FitResult.model_validate(copy)


def test_a_result_written_before_the_check_still_reads() -> None:
    body = json.loads(_fit("G1", 0).model_dump_json())
    assert body.pop("residual_correlation")["verdict"] == "none_found"
    read = FitResult.model_validate(body)
    assert read.residual_correlation is None
    assert "residual_correlation" not in json.loads(read.model_dump_json())


@pytest.mark.parametrize(
    ("normality", "autocorrelation", "lags"),
    [(0.01, 0.005, 10), (0.005, 0.01, 10), (0.005, 0.005, 9)],
)
def test_the_current_version_name_cannot_carry_other_levels(
    normality: float, autocorrelation: float, lags: int
) -> None:
    with pytest.raises(ValidationError, match="give other levels another version"):
        DiagnosticThresholds(
            version=VERSION,
            normality_alpha=normality,
            autocorrelation_alpha=autocorrelation,
            max_lags=lags,
        )
    other = DiagnosticThresholds(
        version="mine",
        normality_alpha=normality,
        autocorrelation_alpha=autocorrelation,
        max_lags=lags,
    )
    assert other.max_lags == lags


def _counts(*, declared: bool) -> FitResult:
    """Fit one spectrum of independent Poisson counts, 1000 in the peak on 20.

    Returns:
        FitResult: The fit, with the root of each count as its error if declared, else without one.
    """
    axis = np.linspace(0.0, 12.0, 241)
    expected = 1000.0 * np.exp(-0.5 * ((axis - 6.3) / 0.75) ** 2) + 20.0
    counts = np.random.default_rng(1).poisson(expected).astype(np.float64)
    data = FitData(
        x=tuple(axis.tolist()),
        y=tuple(counts.tolist()),
        sigma=tuple(np.sqrt(np.maximum(counts, 1.0)).tolist()) if declared else None,
        axis_unit="eV",
        value_unit="counts",
        noise="counts" if declared else None,
    )
    peak = GaussianPeak(
        id="p",
        amplitude=ParameterSpec(value=1000.0),
        center=ParameterSpec(value=6.3),
        sigma=ParameterSpec(value=0.75, min=0.05),
    )
    level = ConstantBackground(id="bg", c=ParameterSpec(value=20.0))
    return fit_spectrum(FitRequest(model=FitModel(components=(peak, level)), data=data))


UNEVEN: Final = (
    "uneven noise can cause it too, for example that of raw counts read without errors",
    'if the values are raw counts, read them with noise="counts" and without a sigma column',
)
"""What the warning says of data without errors."""


def test_counts_without_errors_warn_and_the_text_says_that_uneven_noise_can_cause_it() -> None:
    """The noise is independent, only its size differs: declared as counts the fit is silent."""
    (found,) = (w for w in _counts(declared=False).warnings if w.kind == KIND)
    assert all(words in found.message for words in UNEVEN)
    assert "correlated noise or a wrong or incomplete model can cause this pattern" in found.message
    assert "\n" not in found.message
    assert not _warned(_counts(declared=True))


def test_data_with_errors_are_not_told_to_be_read_as_counts() -> None:
    for weighted in (True, False):
        result = fit_spectrum(_request("G7", 0, weighted=weighted))
        (found,) = (w for w in result.warnings if w.kind == KIND)
        assert [words in found.message for words in UNEVEN] == [not weighted] * 2
        assert "shared parameter" not in found.message


def test_a_result_with_the_old_sentence_opens_and_keeps_its_content_id() -> None:
    """The sentence is free text of the fit and no part of what a project stores."""
    result = _fit("G7", 0)
    body = json.loads(result.model_dump_json())
    old = "Correlated residuals: neighbouring residuals are not independent (an older sentence)."
    (mine,) = (w for w in body["warnings"] if w["kind"] == KIND)
    mine["message"] = old
    read = FitResult.model_validate_json(json.dumps(body))
    assert [w.message for w in read.shown_warnings if w.kind == KIND] == [old]
    ids = {
        content_hash(
            modelled_result(
                fit,
                parents=("sha256:" + "1" * 64,),
                operation=OperationRef(name="fit", digest="sha256:" + "2" * 64),
                parent_conditions=((),),
            )
        )
        for fit in (result, read)
    }
    assert len(ids) == 1
