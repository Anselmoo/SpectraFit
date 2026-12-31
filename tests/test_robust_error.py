"""The robust (HC0) standard error beside the normal one, in every door.

Oracles that share no code with the product: the sandwich ``B diag(r^2) B^T`` from the analytic
Jacobian of the model and `numpy.linalg` (``oracle``), the truth the Poisson counts were drawn
from (``coverage``), and hand-written expectations of which parameter shows a number and which a
reason (``reason``). The doors are the real ones: the four report renderings and the CSV, the
command line, the notebook views and an MCP client.
"""

import functools
import json
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from fastmcp import Client
from pydantic import BaseModel, ConfigDict, ValidationError
from tests.mcp_pages import read_oversize
from tests.prep_signals import raw

from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.cli._adapter import _number_lines
from spectrafit.fitting import FitData, FitRequest, FitResult, fit_spectrum
from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting.engine import Vector
from spectrafit.fitting.sigma_policy import ROBUST_NOTE, robust_error
from spectrafit.fitting.t0 import t0_uncertainty
from spectrafit.fitting.types import (
    ROBUST_LABEL,
    EstimateShiftWarning,
    MissingSigma,
    ParameterSigma,
    RobustError,
)
from spectrafit.mcp import build_server
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
    parameter_specs,
    qualified,
)
from spectrafit.notebook._render import View, fit_view, report_view, uncertainty_view
from spectrafit.project.session import init_project, open_project
from spectrafit.project.uncertainty import (
    Covariance,
    NoCovariance,
    NoSigma,
    Sigma,
    T0Diagnostics,
    UncertaintyResult,
)
from spectrafit.report.build import build_report
from spectrafit.report.model import ParameterRow, Report
from spectrafit.report.renderers import (
    render_html,
    render_json,
    render_markdown,
    render_notebook,
)
from spectrafit.report.tables import parameters_csv, statistics_csv
from spectrafit.steps.paths import PathPolicy

X: Final = np.linspace(0.0, 20.0, 161)
LABEL: Final = "robust (HC0)"
NOTE: Final = (
    "The robust (HC0) standard error allows for noise whose size changes along the spectrum; "
    "it does not repair correlated noise or a wrong model. For a peak sampled by only a few points "
    "it is far too small."
)
SEEDS: Final = 20
REPLICATES: Final = 500
PEAK_A: Final = GaussianPeak(
    id="a",
    amplitude=ParameterSpec(value=28.0),
    center=ParameterSpec(value=6.1),
    sigma=ParameterSpec(value=1.1, min=0.1),
)
PEAK_B: Final = GaussianPeak(
    id="b",
    amplitude=ParameterSpec(value=18.0),
    center=ParameterSpec(value=14.0, vary=False),
    sigma=ParameterSpec(value=1.0, min=0.1, max=1.2),
)
FLOOR: Final = ConstantBackground(id="bg", c=ParameterSpec(value=4.0))
A_HEIGHT, A_CENTRE, A_WIDTH = (qualified(PEAK_A, n) for n in ("amplitude", "center", "sigma"))
B_HEIGHT, B_CENTRE, B_WIDTH = (qualified(PEAK_B, n) for n in ("amplitude", "center", "sigma"))
LEVEL: Final = qualified(FLOOR, "c")
FREE: Final = (A_HEIGHT, A_CENTRE, A_WIDTH, B_HEIGHT, LEVEL)
"""The parameters of `_held_fit` that have a standard error: neither fixed nor held."""


def _gaussian(height: float, centre: float, width: float, x: Vector = X) -> Vector:
    return height * np.exp(-0.5 * ((x - centre) / width) ** 2)


class Axis(BaseModel):
    """Where the data of `_held_fit` lie: ``shift + scale * X``.

    Attributes:
        shift (float): Added to every position.
        scale (float): Factor on every position and width.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    shift: float = 0.0
    scale: float = 1.0

    @property
    def x(self) -> Vector:
        """Give the axis.

        Returns:
            Vector: One value per point of `X`.
        """
        return self.shift + self.scale * X

    def moved(self, spec: ParameterSpec, *, by: float) -> ParameterSpec:
        """Give a position or a width on this axis, with its bounds.

        Args:
            spec (ParameterSpec): The spec on `X`.
            by (float): `shift` for a position, 0 for a width.

        Returns:
            ParameterSpec: The spec on this axis.
        """
        ends = {
            name: None if end is None else by + self.scale * end
            for name, end in (("min", spec.min), ("max", spec.max))
        }
        return ParameterSpec(value=by + self.scale * spec.value, vary=spec.vary, **ends)


def _model(axis: Axis | None = None) -> FitModel:
    """Two Gaussians on a level; the centre of ``b`` is fixed, its width held by its bound.

    Args:
        axis (Axis | None): Where the peaks lie; None for `X`.

    Returns:
        FitModel: The data are drawn with a width of 1.5 for ``b``, above its upper bound 1.2.
    """
    at = Axis() if axis is None else axis
    peaks = (
        peak.model_copy(
            update={
                "center": at.moved(peak.center, by=at.shift),
                "sigma": at.moved(peak.sigma, by=0.0),
            }
        )
        for peak in (PEAK_A, PEAK_B)
    )
    return FitModel(components=(*peaks, FLOOR))


def _counts(seed: int) -> Vector:
    """Draw noise whose size follows the signal, so the two standard errors differ.

    Args:
        seed (int): The seed.

    Returns:
        Vector: Values on `X`.
    """
    clean = 5.0 + _gaussian(30.0, 6.0, 1.2) + _gaussian(20.0, 14.0, 1.5)
    return clean + np.random.default_rng(seed).normal(0.0, 0.15 * np.sqrt(clean))


@functools.cache
def _held_fit(seed: int, *, weighted: bool = False, axis: Axis | None = None) -> FitResult:
    y = _counts(seed)
    data = FitData(
        x=tuple((X if axis is None else axis.x).tolist()),
        y=tuple(y.tolist()),
        sigma=(0.5,) * X.size if weighted else None,
        axis_unit="eV",
        value_unit="a.u.",
    )
    return fit_spectrum(FitRequest(model=_model(axis), data=data))


def _hc0(result: FitResult) -> dict[str, float]:
    """Return the robust standard errors of `FREE` from the textbook formula, in NumPy only.

    Args:
        result (FitResult): A fit of `_model`.

    Returns:
        dict[str, float]: ``sqrt(diag(B diag(r^2) B^T))`` with ``B = (J^T J)^-1 J^T`` and the
            analytic ``J`` at the fit's endpoint, the fixed and the held column left out.
    """
    v = {p.name: p.value for p in result.outcome.parameters}
    x = np.asarray(result.request.data.x)
    a = _gaussian(1.0, v[A_CENTRE], v[A_WIDTH], x)
    b = _gaussian(1.0, v[B_CENTRE], v[B_WIDTH], x)
    away = x - v[A_CENTRE]
    jacobian = np.column_stack(
        [
            a,
            v[A_HEIGHT] * a * away / v[A_WIDTH] ** 2,
            v[A_HEIGHT] * a * away**2 / v[A_WIDTH] ** 3,
            b,
            np.ones_like(X),
        ]
    )
    y = np.asarray(result.request.data.y)
    residual = y - v[A_HEIGHT] * a - v[B_HEIGHT] * b - v[LEVEL]
    size = np.linalg.norm(jacobian, axis=0)
    bread = np.linalg.pinv(jacobian / size) / size[:, None]
    meat = np.diag(residual**2)
    return dict(zip(FREE, np.sqrt(np.diag(bread @ meat @ bread.T)).tolist(), strict=True))


@pytest.mark.parametrize(
    "axis",
    [Axis(), Axis(shift=7112.0), Axis(shift=7112.0, scale=0.1)],
    ids=["at 0", "at 7112", "at 7112, a tenth as wide"],
)
def test_oracle_the_shown_number_is_the_numpy_sandwich_on_twenty_fits(axis: Axis) -> None:
    """To 1e-9 relative at any energy, with a fixed and a held parameter in each fit.

    The same twenty spectra on three axes. The difference step comes from the width of the peak; a
    step from the size of the position would put the error of the position off by up to 3.7e-4 at
    7112 and by percent for the narrower peak.
    """
    worst = 0.0
    for seed in range(SEEDS):
        result = _held_fit(seed, axis=axis)
        shown = {entry.name: entry.robust for entry in result.sigmas.parameters}
        assert [b.name for b in result.outcome.at_bound] == [B_WIDTH]
        assert shown[B_WIDTH] == RobustError(sigma_withheld="at_bound")
        assert shown[B_CENTRE] == RobustError(sigma_withheld="fixed")
        rows = {row.name: row.robust for row in build_report(result, title="t").parameters}
        assert rows == shown
        for name, expected in _hc0(result).items():
            robust = shown[name]
            assert robust is not None
            assert robust.value is not None
            worst = max(worst, abs(robust.value / expected - 1.0))
            normal = result.sigmas.of(name).shown
            assert normal is not None
            assert robust.value != pytest.approx(normal, rel=1e-3)
    assert worst <= 1e-9


def _cell(line: str, at: int) -> str:
    """Return one cell of a markdown table row."""
    return line.split(" | ")[at].strip("| ")


def _view_rows(view: View) -> dict[str, str]:
    return {row.label: row.text for row in view.rows}


def _report_doors(report: Report) -> dict[str, str]:
    """Render a report in every format.

    Args:
        report (Report): The report.

    Returns:
        dict[str, str]: The text by format; the JSON and the notebook with their strings decoded.
    """
    cells = json.loads(render_notebook(report))["cells"]
    return {
        "markdown": render_markdown(report),
        "html": render_html(report),
        "notebook": "".join("".join(cell["source"]) for cell in cells),
        "json": render_json(report),
        "statistics.csv": statistics_csv(report),
    }


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.parametrize("weighted", [False, True], ids=["no-sigma", "sigma"])
@pytest.mark.anyio
async def test_doors_show_the_label_only_without_a_sigma(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], *, weighted: bool
) -> None:
    """One stored signal, fitted through the real doors: the label and number, or neither."""
    root = tmp_path / "project"
    root.mkdir()
    init_project(root)
    session = open_project(root, policy=PathPolicy.STRICT)
    sigma = np.full(X.size, 0.5) if weighted else None
    source = session.store.put(raw(X, _counts(0), sigma))
    model = _model().model_dump_json()

    argv = ["fit", "fit", "--yes", "--project", str(root), "--source", source, "--model", model]
    assert run_cli(app, argv) == codes.OK
    command_line = capsys.readouterr().out
    assert run_cli(app, [*argv, "--json"]) == codes.OK
    printed = json.loads(capsys.readouterr().out)
    result = FitResult.model_validate(printed)

    async with Client(build_server(project=session)) as client:
        step = {"source": source, "model": json.loads(model)}
        done = await client.call_tool("fit_fit", {"step": step})
        tree = done.structured_content
        assert tree is not None
        if "n_pages" in tree:
            tree = await read_oversize(client, tree)
    through_mcp = json.dumps(tree)
    report = build_report(result, title="t")
    doors = {
        "command line": command_line,
        "command line json": json.dumps(printed),
        "mcp": through_mcp,
        "notebook fit": fit_view(result).model_dump_json(),
        "notebook report": report_view(report).model_dump_json(),
        "notebook uncertainty": uncertainty_view(result.uncertainty).model_dump_json(),
        **_report_doors(report),
    }
    assert {name for name, text in doors.items() if LABEL in text} == (
        set() if weighted else set(doors)
    )
    assert not any("obust" in text for text in doors.values()) or not weighted
    if weighted:
        return

    expected = _hc0(result)
    sigmas = tree["sigmas"]
    assert isinstance(sigmas, dict)
    assert sigmas == printed["sigmas"]
    for entry in printed["sigmas"]["parameters"]:
        robust = entry["robust"]
        assert robust["label"] == LABEL
        assert robust["not_repaired"] == ["correlated_noise", "wrong_model"]
        if entry["name"] in expected:
            assert robust["value"] == pytest.approx(expected[entry["name"]], rel=1e-9, abs=0.0)
            assert entry["sigma"]["kind"] == "sigma"


def _rounded(value: float) -> str:
    """Write a number below 1 as a hand would.

    Args:
        value (float): The number.

    Returns:
        str: Two significant digits, half up.
    """
    places = 1 - math.floor(math.log10(value))
    return f"{math.floor(value * 10**places + 0.5) / 10**places:.{places}f}"


def _before_dependency(text: str) -> str:
    """Return a line up to how strongly a parameter depends on the others."""
    return text.partition("; dependency: ")[0]


def test_doors_put_the_number_next_to_the_normal_one_and_say_what_it_does_not_repair() -> None:
    result = _held_fit(0)
    report = build_report(result, title="t")
    centre = _hc0(result)[A_CENTRE]
    normal = result.sigmas.of(A_CENTRE).shown
    assert normal is not None
    robust, plain = f"\u00b1 {_rounded(centre)} eV", f"\u00b1 {_rounded(normal)} eV"
    assert robust != plain
    end = f"{plain} (conditional on {B_WIDTH}); {LABEL}: {robust}; dependency: 0.00"
    for lines in (_number_lines(result), _number_lines(report)):
        (line,) = [line for line in lines if line.startswith(f"  {A_CENTRE}: ")]
        assert line.endswith(end)
        assert lines.count(NOTE) == 1
    for view in (fit_view(result), report_view(report)):
        rows = _view_rows(view)
        assert rows[A_CENTRE].endswith(end)
        assert rows[LABEL] == NOTE
    own = _view_rows(uncertainty_view(result.uncertainty))
    assert own[A_CENTRE].endswith(f"; {LABEL}: {robust.removesuffix(' eV')}")  # it has no units
    assert own[LABEL] == NOTE

    markdown = render_markdown(report)
    head = next(line for line in markdown.splitlines() if line.startswith("| name"))
    assert head == f"| name | value | {LABEL} | dependency | unit | at bound |"
    (line,) = [line for line in markdown.splitlines() if line.startswith(f"| {A_CENTRE}")]
    # The table has a column of its own for the unit.
    bare, bare_robust = plain.removesuffix(" eV"), robust.removesuffix(" eV")
    assert _cell(line, 1).endswith(f"{bare} (conditional on {B_WIDTH})")
    assert _cell(line, 2) == bare_robust
    assert _cell(line, 4) == "eV"
    assert markdown.count(NOTE) == 1
    html = render_html(report)
    assert f'<th class="num">{LABEL}</th>' in html
    assert f'<td class="num">{bare_robust}</td>' in html
    assert f"<p>{NOTE}</p>" in html
    csv = statistics_csv(report).splitlines()
    assert f"{LABEL},{B_WIDTH},at_bound" in csv
    (cell,) = [line.split(",")[2] for line in csv if line.startswith(f"{LABEL},{A_CENTRE},")]
    assert float(cell) == pytest.approx(centre, rel=1e-9, abs=0.0)
    assert "robust" not in parameters_csv(report)
    assert Report.model_validate_json(render_json(report)) == report
    assert (LABEL, NOTE) == (ROBUST_LABEL, ROBUST_NOTE)


def test_doors_of_a_fit_with_a_sigma_keep_the_table_and_the_json_they_had() -> None:
    report = build_report(_held_fit(0, weighted=True), title="t")
    assert "| name | value | dependency | unit | at bound |" in render_markdown(report)
    assert all("robust" not in row for row in json.loads(render_json(report))["parameters"])


def _evaluate(request: FitRequest) -> Callable[[Mapping[str, float]], Vector]:
    engine = CoreEngine()
    return lambda values: engine.evaluate(request.model, request.data, values)


def _pair_fit() -> FitResult:
    """Fit two Gaussians of one shape: their amplitudes are one direction, the level is not.

    Returns:
        FitResult: The fit, of rank 2 with three varied parameters.
    """
    fixed = functools.partial(ParameterSpec, vary=False)
    peaks = tuple(
        GaussianPeak(
            id=name,
            amplitude=ParameterSpec(value=start),
            center=fixed(value=6.0),
            sigma=fixed(value=1.2),
        )
        for name, start in (("a", 10.0), ("b", 12.0))
    )
    model = FitModel(components=(*peaks, ConstantBackground(id="bg", c=ParameterSpec(value=4.0))))
    y = 5.0 + _gaussian(30.0, 6.0, 1.2) + np.random.default_rng(1).normal(0.0, 1.0, X.size)
    data = FitData(x=tuple(X), y=tuple(y), axis_unit="eV", value_unit="a.u.")
    return fit_spectrum(FitRequest(model=model, data=data))


def _single(y: Vector, at: slice) -> FitRequest:
    model = FitModel(components=(PEAK_A, FLOOR))
    data = FitData(x=tuple(X[at]), y=tuple(y[at]), axis_unit="eV", value_unit="a.u.")
    return FitRequest(model=model, data=data)


def _exact_fit() -> FitResult:
    """Fit data without noise.

    Returns:
        FitResult: The fit; its residual is rounding, so no scaled error exists.
    """
    return fit_spectrum(_single(5.0 + _gaussian(30.0, 6.0, 1.2), slice(None)))


def _no_dof_fit() -> FitResult:
    """Return a fit of four points by four parameters without a sigma.

    `fit_spectrum` refuses one, so the engine's outcome comes from the fit with a sigma of 1 and
    the T0 result is computed at its endpoint from the data without it.

    Returns:
        FitResult: Validated from its parts, so the policy is decided from them.
    """
    y = 5.0 + _gaussian(30.0, 6.0, 1.2)
    request = _single(y, slice(36, 72, 9))
    ones = request.data.model_copy(update={"sigma": (1.0,) * 4})
    done = fit_spectrum(request.model_copy(update={"data": ones}))
    endpoint = {p.name: p.value for p in done.outcome.parameters}
    own = t0_uncertainty(_evaluate(request), request.model, request.data, endpoint)
    # The shift of the estimates is judged with the sigma of `done`; without one it has no size.
    warnings = tuple(w for w in done.warnings if not isinstance(w, EstimateShiftWarning))
    parts = {**done.model_dump(), "request": request, "uncertainty": own, "warnings": warnings}
    return FitResult.model_validate(parts)


def _engine_withheld_fit() -> FitResult:
    """Return a healthy fit whose engine withholds the error of ``a.center``."""
    done = _held_fit(0)
    parameters = tuple(
        p.model_copy(update={"engine_sigma": None}) if p.name == A_CENTRE else p
        for p in done.outcome.parameters
    )
    missing = (
        *done.outcome.missing_sigma,
        MissingSigma(name=A_CENTRE, reason="not_estimated"),
    )
    outcome = done.outcome.model_copy(update={"parameters": parameters, "missing_sigma": missing})
    return FitResult.model_validate({**done.model_dump(), "outcome": outcome.model_dump()})


_CASES: Final[dict[str, tuple[Callable[[], FitResult], dict[str, str]]]] = {
    "rank-deficient": (
        _pair_fit,
        {
            A_HEIGHT: "rank_deficient",
            B_HEIGHT: "rank_deficient",
            LEVEL: "rank_deficient",
            **dict.fromkeys((A_CENTRE, A_WIDTH, B_CENTRE, B_WIDTH), "fixed"),
        },
    ),
    "no-dof": (
        _no_dof_fit,
        dict.fromkeys((A_HEIGHT, A_CENTRE, A_WIDTH, LEVEL), "no_dof"),
    ),
    "zero-residual": (
        _exact_fit,
        dict.fromkeys((A_HEIGHT, A_CENTRE, A_WIDTH, LEVEL), "zero_sigma"),
    ),
    "engine-withheld": (
        _engine_withheld_fit,
        {A_CENTRE: "not_estimated", B_CENTRE: "fixed", B_WIDTH: "at_bound"},
    ),
}
"""By case: the fit, and the reason each parameter without a robust error must show."""


@pytest.mark.parametrize("case", _CASES)
def test_reason_stands_where_there_is_no_robust_error(case: str) -> None:
    """Each rendering names the reason at the parameter; none shows a blank, a null or a zero.

    Read here: the model JSON, the five report renderings, the command-line lines and the three
    notebook views. The MCP door sends the same model JSON and is not called. The uncertainty view
    shows T0's own errors, so it has no reason where only the engine withholds its error.
    """
    build, reasons = _CASES[case]
    result = build()
    names = [p.name for p in result.outcome.parameters]
    report = build_report(result, title="t")
    entries = {
        e["name"]: e["robust"] for e in result.model_dump(mode="json")["sigmas"]["parameters"]
    }
    rows = {r["name"]: r for r in json.loads(render_json(report))["parameters"]}
    doors = _report_doors(report)
    markdown = doors["markdown"].splitlines()
    own = _view_rows(uncertainty_view(result.uncertainty))
    csv = doors["statistics.csv"].splitlines()
    lines = [*map(_before_dependency, [*_number_lines(result), *_number_lines(report)])]
    views = [
        {label: _before_dependency(text) for label, text in _view_rows(view).items()}
        for view in (fit_view(result), report_view(report))
    ]
    for name in names:
        reason = reasons.get(name)
        withheld = result.sigmas.of(name).sigma_withheld
        for robust in (entries[name], rows[name]["robust"]):
            assert robust.get("sigma_withheld") == reason, name
            assert ("value" in robust) == (reason is None), name
            assert reason is not None or robust["value"] > 0.0
        if reason is None:
            assert withheld is None
            continue
        assert withheld in {None, reason}
        text = f"\u03c3 not available: {reason}"
        for table in (markdown, doors["notebook"].splitlines()):
            row = next(line for line in table if line.startswith(f"| {name} |"))
            assert _cell(row, 2) == text
        html_row = doors["html"].split(f"<tr><td>{name}</td>")[1].split("</tr>")[0]
        assert html_row.split("</td>")[1] == f'<td class="num">{text}'
        engine_only = case == "engine-withheld" and name == A_CENTRE
        assert own[name].endswith(f"; {LABEL}: {text}") is not engine_only
        assert rows[name]["robust_text"] == text
        assert f"{LABEL},{name},{reason}" in csv
        assert (
            sum(x.startswith(f"  {name}: ") and x.endswith(f"; {LABEL}: {text}") for x in lines)
            == 2
        )
        assert all(rows[name].endswith(f"; {LABEL}: {text}") for rows in views)


def test_reason_for_an_identified_parameter_stands_beside_its_normal_error() -> None:
    """The premise of the rank-deficient case: the level keeps its sigma, T0 forms no sandwich."""
    entry = _pair_fit().sigmas.of(LEVEL)
    assert entry.shown is not None
    assert entry.robust == RobustError(sigma_withheld="rank_deficient")


def _with_sandwich(sandwich: Covariance | NoCovariance) -> UncertaintyResult:
    """Return the T0 result of a healthy fit with another sandwich."""
    own = _held_fit(0).uncertainty
    assert isinstance(own.diagnostics, T0Diagnostics)
    return own.model_copy(
        update={"diagnostics": own.diagnostics.model_copy(update={"sandwich": sandwich})}
    )


_EPS: Final = 2.0**-52


@pytest.mark.parametrize(
    ("sandwich", "expected"),
    [
        (NoCovariance(reason="model_not_finite"), RobustError(sigma_withheld="model_not_finite")),
        (NoCovariance(reason="rank_deficient"), RobustError(sigma_withheld="rank_deficient")),
        (Covariance(names=(LEVEL,), matrix=((1.0,),)), RobustError(sigma_withheld="not_estimated")),
        (
            Covariance(names=(A_CENTRE,), matrix=((None,),)),
            RobustError(sigma_withheld="not_estimated"),
        ),
        (Covariance(names=(A_CENTRE,), matrix=((0.0,),)), RobustError(sigma_withheld="zero_sigma")),
        (
            Covariance(names=(A_CENTRE,), matrix=(((4.0 * _EPS) ** 2,),)),
            RobustError(sigma_withheld="zero_sigma"),
        ),
        (
            Covariance(names=(A_CENTRE,), matrix=(((8.0 * _EPS) ** 2,),)),
            RobustError(value=8.0 * _EPS),
        ),
        (Covariance(names=(A_CENTRE,), matrix=((0.25,),)), RobustError(value=0.5)),
    ],
)
def test_reason_of_every_missing_sandwich_entry(
    sandwich: Covariance | NoCovariance, expected: RobustError
) -> None:
    """At the value 4.0 a robust error of 4 epsilon is zero, one of 8 epsilon is a number."""
    normal = Sigma(value=0.1, method="engine_covariance")
    assert robust_error(A_CENTRE, 4.0, normal, _with_sandwich(sandwich)) == expected


def test_reason_of_the_normal_error_wins_over_a_finite_sandwich() -> None:
    own = _held_fit(0).uncertainty
    withheld = NoSigma(reason="not_estimated")
    assert robust_error(A_CENTRE, 4.0, withheld, own) == RobustError(sigma_withheld="not_estimated")


def test_no_robust_error_for_a_scaling_the_caller_chose() -> None:
    """An explicit scaling says nothing about a sigma in the data, so nothing is claimed."""
    request = _held_fit(0, weighted=True).request
    endpoint = {p.name: p.value for p in _held_fit(0, weighted=True).outcome.parameters}
    own = t0_uncertainty(
        _evaluate(request), request.model, request.data, endpoint, scaling="scaled"
    )
    normal = Sigma(value=0.1, method="engine_covariance")
    assert robust_error(A_CENTRE, 4.0, normal, own) is None


@pytest.mark.parametrize(
    "fields", [{}, {"value": 0.1, "sigma_withheld": "fixed"}, {"value": 0.0}, {"value": math.nan}]
)
def test_a_robust_error_is_a_positive_number_or_a_reason(fields: dict[str, float | str]) -> None:
    with pytest.raises(ValidationError):
        RobustError.model_validate(fields)


def test_no_row_holds_a_robust_number_beside_a_withheld_sigma_or_without_its_text() -> None:
    number = RobustError(value=0.1)
    with pytest.raises(ValidationError, match="shows no robust one"):
        ParameterSigma(name="p", sigma=NoSigma(reason="at_bound"), robust=number)
    row = build_report(_held_fit(0), title="t").parameters[0].model_dump()
    with pytest.raises(ValidationError, match="its robust error and its text together"):
        ParameterRow.model_validate({**row, "robust_text": None})
    bare = {**row, "sigma": None, "sigma_method": None, "conditional_on": ()}
    with pytest.raises(ValidationError, match="shows no robust one"):
        ParameterRow.model_validate(bare)


def test_coverage_of_the_position_on_five_hundred_count_fits() -> None:
    """Poisson counts, 100 at the top of the peak on a level of 20 (20 %), fitted without sigma.

    The 68 % interval is the position plus or minus one shown error. A fit that shows no robust
    error counts as a miss. The normal error falls short on the same fits (measured: 333 and 256
    of 500), so the bound tells the two apart.
    """
    truth = 10.0
    clean = 20.0 + _gaussian(100.0, truth, 1.2)
    peak = GaussianPeak(
        id="a",
        amplitude=ParameterSpec(value=90.0),
        center=ParameterSpec(value=10.2),
        sigma=ParameterSpec(value=1.3, min=0.1),
    )
    model = FitModel(components=(peak, ConstantBackground(id="bg", c=ParameterSpec(value=18.0))))
    rng = np.random.default_rng(528)
    robust_hits = normal_hits = 0
    for _ in range(REPLICATES):
        y = rng.poisson(clean).astype(np.float64)
        data = FitData(x=tuple(X), y=tuple(y), axis_unit="eV", value_unit="counts")
        result = fit_spectrum(FitRequest(model=model, data=data))
        (position,) = [p.value for p in result.outcome.parameters if p.name == A_CENTRE]
        entry = result.sigmas.of(A_CENTRE)
        miss = abs(position - truth)
        robust_hits += (
            entry.robust is not None
            and entry.robust.value is not None
            and miss <= entry.robust.value
        )
        normal_hits += entry.shown is not None and miss <= entry.shown
    assert robust_hits / REPLICATES >= 0.58
    assert normal_hits / REPLICATES < 0.58


def test_the_robust_error_is_far_too_small_for_a_peak_sampled_by_a_few_points() -> None:
    """What the note of the doors warns of: a width of 0.09 on a step of 0.125, 200 fits.

    Two or three points carry the position and the fit passes close to each of them, so their
    residuals, all that HC0 knows of the noise, are nearly 0.
    """
    truth, inside, fits = 10.03, 0, 200
    clean = 20.0 + _gaussian(100.0, truth, 0.09)
    peak = GaussianPeak(
        id="a",
        amplitude=ParameterSpec(value=95.0, min=0.0),
        center=ParameterSpec(value=truth, min=truth - 0.2, max=truth + 0.2),
        sigma=ParameterSpec(value=0.09, min=0.02),
    )
    model = FitModel(components=(peak, FLOOR))
    rng = np.random.default_rng(21)
    for _ in range(fits):
        y = rng.poisson(clean).astype(np.float64)
        data = FitData(x=tuple(X), y=tuple(y), axis_unit="eV", value_unit="counts")
        result = fit_spectrum(FitRequest(model=model, data=data))
        (position,) = [p.value for p in result.outcome.parameters if p.name == A_CENTRE]
        robust = result.sigmas.of(A_CENTRE).robust
        inside += (
            robust is not None
            and robust.value is not None
            and abs(position - truth) <= robust.value
        )
    assert 0 < inside / fits < 0.34


def test_every_parameter_of_the_model_is_expected_by_name() -> None:
    """The oracle's names are those of the model, in its order, without the fixed and held."""
    names = [name for name, _ in parameter_specs(_model())]
    assert [n for n in names if n not in {B_CENTRE, B_WIDTH}] == list(FREE)
