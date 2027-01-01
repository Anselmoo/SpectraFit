"""Every JSON output writes ``null`` for a non-finite number, never a token.

Three layers, because the models of the library refuse a non-finite number (``allow_inf_nan=False``)
and a test that only builds validated results has no NaN to write:

- *Alive at dump time.* A step whose output model holds NaN, +inf or -inf in a parameter, a sigma
  and a statistic (built with ``model_construct``, which skips validation) goes through the real
  CLI door and the real MCP door; a copy of a report with the same cells goes through
  ``render_json``. The text must parse under a strict parser and hold 0 tokens.
- *Refused before any text.* The validated models refuse the same cells, so no text exists.
- *The reason beside a null.* Reports built by the product from real and hand-built fits: every
  nullable number of the report tree is classed in `RULES` or `EXEMPT` (a type walk, so a new one
  fails the test until it is classed), and every null found in a built report has its partner.

What each null means (a null is a missing value; its reason is the partner):

| nullable number | null means | reason beside it |
|---|---|---|
| ParameterRow.sigma | no sigma shown | ``vary`` is false (fixed) or ``sigma_withheld`` |
| RobustError.value | no robust error shown | ``sigma_withheld`` |
| DerivedRow.value | nothing derived | ``sigma`` is a ``NoSigma`` |
| FitStatistics.reduced_chi2 | chi2 / dof with dof <= 0, a Poisson fit | a warning names it |
| FitStatistics.chi2 | a Poisson fit | the same warning |
| ResidualDiagnostics.qq_max_deviation | section not available | ``status`` and ``reason`` |
| ConditionRow.sigma, FitStatistics.n_evaluations, FilterResponse.step, Line.n_source,
  Points.x_err, Points.y_err, LimitConstants.k_critical | the user, the engine or the preset
  stated nothing: no non-finite number was replaced | none required (exempt) |
"""

import asyncio
import json
import math
import re
import types
import typing
from collections.abc import Callable, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar, Final, Literal, override

import pytest
import spectrafit_core
from fastmcp import Client
from fastmcp.exceptions import ToolError
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict, ValidationError
from spectrafit_core import FitGraph, FitOptions, MeasurementData
from tests.report_fit import (
    AMPLITUDE,
    PEAK,
    gaussian_fit,
    gaussian_request,
    hand_built,
    pinned_report,
)
from tests.test_report_build import _cells

from spectrafit.assess.lenses.residuals import ResidualDiagnostics
from spectrafit.cli import _adapter as cli_adapter
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import build_cli, run_cli
from spectrafit.errors import OutputWriteError
from spectrafit.fitting import FitData, FitRequest
from spectrafit.fitting.types import RobustError
from spectrafit.mcp import _resources, build_server
from spectrafit.mcp._resources import RUNS_URI, project_resources
from spectrafit.project.inventory import RunSummary
from spectrafit.project.uncertainty import NoSigma
from spectrafit.report import renderers
from spectrafit.report.build import build_report
from spectrafit.report.build_step import ReportBuild
from spectrafit.report.model import (
    REDUCED_CHI2_UNAVAILABLE,
    DerivedRow,
    FitStatistics,
    ParameterRow,
    Report,
)
from spectrafit.report.renderers import render_json
from spectrafit.schema.strict_json import strict_json
from spectrafit.steps import Door, FetchDocument, Step, Unit, registered_steps

SRC = Path(__file__).parent.parent / "src" / "spectrafit"
NON_FINITE: Final = (math.nan, math.inf, -math.inf)
"""The three values that strict JSON cannot hold."""
TOKENS: Final = re.compile(r"(?<![\w\"])(-?Infinity|NaN)(?![\w\"])")


class _NonFiniteTokenError(AssertionError):
    """Raised by the strict parser at a ``NaN``, ``Infinity`` or ``-Infinity`` token."""


def _refuse(token: str) -> typing.NoReturn:
    raise _NonFiniteTokenError(token)


def assert_strict_json(text: str) -> object:
    """Parse one output strictly: a ``NaN`` or infinity token raises.

    Args:
        text: The output text.

    Returns:
        The parsed value.
    """
    return json.loads(text, parse_constant=_refuse)


class _Cells(BaseModel):
    """A parameter, a sigma and a statistic with no finiteness check, as an output may hold."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: float | None
    sigma: float | None
    statistic: float | None


class _Source(Step):
    """A step whose output holds one non-finite value in all three cells."""

    unit: ClassVar[Unit] = "report"
    cell: ClassVar[float] = math.nan
    output_model: ClassVar[type[BaseModel]] = _Cells

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> BaseModel:
        cell = type(self).cell
        return _Cells.model_construct(value=cell, sigma=cell, statistic=cell)


class _NanStep(_Source):
    kind: ClassVar[str] = "non_finite_nan"
    summary: ClassVar[str] = "Return NaN in a parameter, a sigma and a statistic."
    cell: ClassVar[float] = math.nan


class _InfStep(_Source):
    kind: ClassVar[str] = "non_finite_inf"
    summary: ClassVar[str] = "Return +inf in a parameter, a sigma and a statistic."
    cell: ClassVar[float] = math.inf


class _NegInfStep(_Source):
    kind: ClassVar[str] = "non_finite_neg_inf"
    summary: ClassVar[str] = "Return -inf in a parameter, a sigma and a statistic."
    cell: ClassVar[float] = -math.inf


STEPS: Final[Mapping[float, type[_Source]]] = {
    math.nan: _NanStep,
    math.inf: _InfStep,
    -math.inf: _NegInfStep,
}
NULL_CELLS: Final = {"value": None, "sigma": None, "statistic": None}


def _step_for(cell: float) -> type[_Source]:
    return next(step for key, step in STEPS.items() if str(key) == str(cell))


def _cli_text(capsys: pytest.CaptureFixture[str], step: type[Step]) -> str:
    code = run_cli(build_cli([step]), ["report", step.kind.replace("_", "-"), "--json"])
    captured = capsys.readouterr()
    assert (code, captured.err) == (codes.OK, "")
    return captured.out


def _mcp_texts(step: type[Step], mode: Literal["legacy", "auto"]) -> tuple[str, str]:
    async def call() -> tuple[str, str]:
        async with Client(build_server(steps=(step,)), mode=mode) as client:
            result = await client.call_tool(f"report_{step.kind}", {"step": {}})
            (content,) = result.content
            text = getattr(content, "text", "")
            assert isinstance(text, str)
            return text, json.dumps(result.structured_content)

    return asyncio.run(call())


def _report_with(cell: float) -> Report:
    """Copy the pinned report with one non-finite value in a parameter, a sigma, a statistic.

    Args:
        cell: The non-finite value.

    Returns:
        The report, built without validation.
    """
    report = pinned_report()
    row = report.parameters[0].model_copy(update={"value": cell, "sigma": cell})
    statistics = report.statistics.model_copy(update={"rss": cell, "reduced_chi2": cell})
    return report.model_copy(update={"parameters": (row,), "statistics": statistics})


@pytest.mark.parametrize("cell", NON_FINITE, ids=["nan", "inf", "-inf"])
def test_no_non_finite_token_in_any_json_output(
    capsys: pytest.CaptureFixture[str], cell: float
) -> None:
    """The report JSON, the CLI ``--json`` and the MCP result hold 0 tokens, in both eras."""
    step = _step_for(cell)
    outputs = {
        "cli": _cli_text(capsys, step),
        "mcp legacy": _mcp_texts(step, "legacy")[0],
        "mcp legacy structured": _mcp_texts(step, "legacy")[1],
        "mcp auto": _mcp_texts(step, "auto")[0],
        "mcp auto structured": _mcp_texts(step, "auto")[1],
    }
    for name, text in outputs.items():
        assert assert_strict_json(text) == NULL_CELLS, name
    parsed_report = assert_strict_json(render_json(_report_with(cell)))
    assert isinstance(parsed_report, dict)
    assert parsed_report["parameters"][0]["value"] is None
    assert parsed_report["parameters"][0]["sigma"] is None
    assert parsed_report["statistics"]["rss"] is None
    assert parsed_report["statistics"]["reduced_chi2"] is None


class _Constants(BaseModel):
    """An output that asks pydantic for the tokens: the defect the door must not pass on."""

    model_config = ConfigDict(ser_json_inf_nan="constants")

    value: float | None


class _ConstantsStep(Step):
    unit: ClassVar[Unit] = "report"
    kind: ClassVar[str] = "constants_fixture"
    summary: ClassVar[str] = "Return an output that serialises NaN as a token."
    output_model: ClassVar[type[BaseModel]] = _Constants

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> BaseModel:
        return _Constants.model_construct(value=math.nan)


def test_an_output_that_asks_for_tokens_is_refused_by_the_cli_door(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The CLI writes no ``NaN`` even for a model configured to; it exits with an error."""
    code = run_cli(build_cli([_ConstantsStep]), ["report", "constants-fixture", "--json"])
    captured = capsys.readouterr()
    assert code != codes.OK
    assert TOKENS.search(captured.out) is None


def test_an_output_that_asks_for_tokens_is_refused_by_the_report_renderer() -> None:
    with pytest.raises(OutputWriteError, match="NaN"):
        strict_json(_Constants.model_construct(value=math.nan))


def _output_models() -> list[type[BaseModel]]:
    seen: dict[type[BaseModel], None] = {}

    def visit(annotation: object) -> None:
        for part in _parts(annotation):
            if isinstance(part, type) and issubclass(part, BaseModel) and part not in seen:
                seen[part] = None
                for field in part.model_fields.values():
                    visit(field.annotation)

    for step in registered_steps():
        visit(step.output_model)
    return list(seen)


def _parts(annotation: object) -> list[object]:
    origin = typing.get_origin(annotation)
    if origin is typing.Annotated:
        return _parts(typing.get_args(annotation)[0])
    if isinstance(annotation, typing.TypeAliasType):
        return _parts(annotation.__value__)
    if origin is not None:
        return [part for arg in typing.get_args(annotation) for part in _parts(arg)]
    return [annotation]


@pytest.mark.structural
def test_no_registered_output_model_asks_for_tokens() -> None:
    """FastMCP serialises a tool result itself, so the models must never ask for tokens."""
    models = _output_models()
    assert len(models) > 100
    asking = [
        m.__qualname__
        for m in models
        if m.model_config.get("ser_json_inf_nan") not in (None, "null")
    ]
    assert asking == []
    asking_files = sorted(
        path.relative_to(SRC).as_posix()
        for path in SRC.rglob("*.py")
        if path.name != "strict_json.py" and "ser_json_inf_nan=" in path.read_text("utf-8")
    )
    assert asking_files == INTERNAL_FORMATS


INTERNAL_FORMATS: Final = [
    "fitting/_shard.py",
    "reading/_pdf_text.py",
    "reading/pdf_tables.py",
]
"""The files that keep NaN as a token on purpose: a Slurm shard and two PDF exchange formats.

None is the output model of a step, so no door writes them (the walk above); a new file here
needs the same reason."""


@pytest.mark.parametrize("cell", NON_FINITE, ids=["nan", "inf", "-inf"])
@pytest.mark.parametrize(
    "build",
    [
        lambda c: ParameterRow(name="p", value=c, vary=True, unit="", text="t"),
        lambda c: ParameterRow(name="p", value=1.0, sigma=c, vary=True, unit="", text="t"),
        lambda c: FitStatistics(**{**pinned_report().statistics.model_dump(), "rss": c}),
        lambda c: FitStatistics(**{**pinned_report().statistics.model_dump(), "reduced_chi2": c}),
    ],
    ids=["parameter", "sigma", "statistic", "reduced_chi2"],
)
def test_a_validated_model_refuses_a_non_finite_cell(
    build: Callable[[float], BaseModel], cell: float
) -> None:
    with pytest.raises(ValidationError, match="finite"):
        build(cell)


class _Floats(BaseModel):
    values: tuple[float, ...]


@given(st.lists(st.floats(allow_nan=True, allow_infinity=True), max_size=20))
def test_strict_json_writes_null_for_every_non_finite_float_and_the_rest_unchanged(
    values: list[float],
) -> None:
    text = strict_json(_Floats(values=tuple(values)))
    expected = [v if math.isfinite(v) else None for v in values]
    assert assert_strict_json(text) == {"values": expected}


@pytest.mark.parametrize(
    ("values", "written"),
    [
        ((), "[]"),
        ((math.nan,), "[null]"),
        ((math.inf, -math.inf), "[null,null]"),
        ((1.7976931348623157e308,), "[1.7976931348623157e+308]"),
        ((-1.7976931348623157e308, 5e-324), "[-1.7976931348623157e+308,5e-324]"),
    ],
    ids=["empty", "nan", "infinities", "largest", "most negative and smallest"],
)
def test_strict_json_boundary_values(values: tuple[float, ...], written: str) -> None:
    assert strict_json(_Floats(values=values)) == f'{{"values":{written}}}'


def test_strict_json_indent_is_the_pydantic_indent() -> None:
    model = _Floats(values=(1.0,))
    assert strict_json(model, indent=2) == model.model_dump_json(indent=2)


def test_run_summary_is_strict_json() -> None:
    """The run summary has no float field; its text is strict JSON like every other output."""
    text = strict_json(RunSummary(total=0, entries=()))
    assert assert_strict_json(text) == {"total": 0, "entries": []}


def _sigma_has_reason(model: BaseModel, report: Report) -> bool:  # noqa: ARG001  one signature per rule
    return isinstance(model, ParameterRow) and (not model.vary or model.sigma_withheld is not None)


def _dependency_has_reason(model: BaseModel, report: Report) -> bool:  # noqa: ARG001  one signature per rule
    return isinstance(model, ParameterRow) and model.dependency_withheld is not None


def _robust_has_reason(model: BaseModel, report: Report) -> bool:  # noqa: ARG001  one signature per rule
    return isinstance(model, RobustError) and model.sigma_withheld is not None


def _value_has_reason(model: BaseModel, report: Report) -> bool:  # noqa: ARG001  one signature per rule
    return isinstance(model, DerivedRow) and isinstance(model.sigma, NoSigma)


def _statistic_has_reason(model: BaseModel, report: Report) -> bool:
    return isinstance(model, FitStatistics) and any(
        warning.kind == REDUCED_CHI2_UNAVAILABLE for warning in report.warnings
    )


def _section_has_reason(model: BaseModel, report: Report) -> bool:  # noqa: ARG001  one signature per rule
    return (
        isinstance(model, ResidualDiagnostics)
        and model.status == "not_available"
        and model.reason is not None
    )


RULES: Final[Mapping[tuple[str, str], Callable[[BaseModel, Report], bool]]] = {
    ("ParameterRow", "sigma"): _sigma_has_reason,
    ("ParameterRow", "dependency"): _dependency_has_reason,
    ("RobustError", "value"): _robust_has_reason,
    ("DerivedRow", "value"): _value_has_reason,
    ("FitStatistics", "chi2"): _statistic_has_reason,
    ("FitStatistics", "reduced_chi2"): _statistic_has_reason,
    ("ResidualDiagnostics", "qq_max_deviation"): _section_has_reason,
}
"""The reason partner of each nullable number that replaces a non-finite one."""

EXEMPT: Final[Mapping[tuple[str, str], str]] = {
    (
        "ConditionRow",
        "sigma",
    ): "the user stated no sigma; the row text says so, no number was replaced",
    ("FitStatistics", "deviance"): "only a Poisson fit has one; else it is not written",
    ("FitStatistics", "n_evaluations"): "a count the engine did not report",
    ("FilterResponse", "step"): "an axis step the filtered signal does not state",
    ("LimitConstants", "k_critical"): "the ich preset defines no critical level",
    ("Line", "n_source"): "a count of source points, absent for a drawn line",
    ("Points", "x_err"): "optional error bars that were not given",
    ("Points", "y_err"): "optional error bars that were not given",
}
"""Nullable numbers whose null replaces no non-finite number, each with the reason."""


def _nullable_numbers(root: type[BaseModel]) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    seen: set[type[BaseModel]] = set()

    def walk(cls: type[BaseModel]) -> None:
        if cls in seen:
            return
        seen.add(cls)
        for name, field in cls.model_fields.items():
            parts = _parts(field.annotation)
            numeric = any(part in (int, float) for part in parts)
            nullable = types.NoneType in parts or None in parts
            if numeric and nullable:
                found.add((cls.__name__, name))
            for part in parts:
                if isinstance(part, type) and issubclass(part, BaseModel):
                    walk(part)

    walk(root)
    return found


def test_every_nullable_number_of_the_report_is_classed() -> None:
    """A new nullable number in the report tree fails here until it has a reason or an exemption."""
    nullable = _nullable_numbers(Report)
    assert nullable == set(RULES) | set(EXEMPT)
    assert set(RULES).isdisjoint(EXEMPT)


def _models(value: object) -> list[BaseModel]:
    if isinstance(value, BaseModel):
        found: list[BaseModel] = [value]
        for name in type(value).model_fields:
            found += _models(getattr(value, name))
        return found
    if isinstance(value, tuple | list):
        return [m for item in value for m in _models(item)]
    return []


def _checked_nulls(report: Report) -> list[tuple[str, str]]:
    """Check every null of a report against its partner.

    Args:
        report: The report.

    Returns:
        The classed nulls it met.
    """
    met: list[tuple[str, str]] = []
    for model in _models(report):
        for key in RULES:
            cls, name = key
            if type(model).__name__ == cls and getattr(model, name) is None:
                assert RULES[key](model, report), f"bare null at {cls}.{name} of {model!r}"
                met.append(key)
    return met


def _unavailable_kinds(report: Report) -> list[str]:
    return [w.kind for w in report.warnings if w.kind == REDUCED_CHI2_UNAVAILABLE]


def _built() -> dict[str, Report]:
    plain = _cells()
    return {
        "golden": build_report(gaussian_fit(), title="t"),
        "fixed": build_report(hand_built(_cells(vary=False, stderr=None)), title="t"),
        "no covariance": build_report(hand_built(_cells(stderr=None)), title="t"),
        "zero sigma": build_report(hand_built(_cells(stderr=0.0)), title="t"),
        "dof 0": build_report(hand_built(plain, dof=0), title="t"),
        "masked": build_report(hand_built(plain, masked_nan=True), title="t"),
    }


def test_every_null_number_has_its_reason() -> None:
    """0 bare nulls in the reports the product builds; the cases reach each classed null."""
    reports = _built()
    met = {name: _checked_nulls(report) for name, report in reports.items()}
    assert ("FitStatistics", "reduced_chi2") in met["dof 0"]
    assert ("FitStatistics", "reduced_chi2") not in met["golden"]
    assert ("ParameterRow", "sigma") in met["fixed"]
    assert ("ParameterRow", "sigma") in met["no covariance"]
    assert ("ParameterRow", "sigma") in met["zero sigma"]
    assert ("ResidualDiagnostics", "qq_max_deviation") in met["dof 0"]
    assert reports["dof 0"].statistics.dof == 0
    assert _unavailable_kinds(reports["dof 0"]) == [REDUCED_CHI2_UNAVAILABLE]
    assert _unavailable_kinds(reports["golden"]) == []
    parsed = assert_strict_json(render_json(reports["dof 0"]))
    assert isinstance(parsed, dict)
    assert parsed["statistics"]["reduced_chi2"] is None
    assert [w["kind"] for w in parsed["warnings"]].count(REDUCED_CHI2_UNAVAILABLE) == 1


def _five_point_request() -> FitRequest:
    """Build the golden model on five points: five free parameters, so dof is 0.

    Returns:
        The request.
    """
    golden = gaussian_request()
    data = FitData(
        x=golden.data.x[:5],
        y=golden.data.y[:5],
        sigma=None if golden.data.sigma is None else golden.data.sigma[:5],
        axis_unit=golden.data.axis_unit,
        value_unit=golden.data.value_unit,
    )
    return FitRequest(model=golden.model, data=data, settings=golden.settings)


def test_the_doors_carry_the_reason_beside_a_null_statistic(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """A fit with dof 0 through the CLI and the MCP tool: null chi2 / dof, its reason beside it."""
    request = _five_point_request()
    file = tmp_path / "request.json"
    file.write_text(request.model_dump_json(), encoding="utf-8")
    code = run_cli(
        build_cli([ReportBuild]),
        ["report", "build-report", "--request", f"@{file}", "--title", "t", "--json"],
    )
    captured = capsys.readouterr()
    assert (code, captured.err) == (codes.OK, "")
    texts = [captured.out]

    async def call() -> str:
        async with Client(build_server(steps=(ReportBuild,)), mode="auto") as client:
            step = {"request": json.loads(request.model_dump_json()), "title": "t"}
            result = await client.call_tool("report_build_report", {"step": step})
            content, note = result.content
            assert getattr(note, "text", "").startswith("other starts: ")
            text = getattr(content, "text", "")
            assert isinstance(text, str)
            return text

    texts.append(asyncio.run(call()))
    for text in texts:
        parsed = assert_strict_json(text)
        assert isinstance(parsed, dict)
        assert parsed["statistics"]["dof"] == 0
        assert parsed["statistics"]["reduced_chi2"] is None
        kinds = [warning["kind"] for warning in parsed["warnings"]]
        assert kinds.count(REDUCED_CHI2_UNAVAILABLE) == 1
        assert _checked_nulls(Report.model_validate_json(text)) != []


def _planted(model: BaseModel, *, indent: int | None = None) -> str:
    """Write the token, as ``json.dumps`` with ``allow_nan`` does.

    Args:
        model: The output.
        indent: Spaces of one indent level.

    Returns:
        The JSON text, tokens included.
    """
    return json.dumps(model.model_dump(), allow_nan=True, indent=indent)


def test_a_planted_serializer_that_writes_nan_is_caught(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mutant: each door's serializer replaced by one that writes the token is caught."""
    step = _NanStep
    assert assert_strict_json(_cli_text(capsys, step)) == NULL_CELLS
    monkeypatch.setattr(cli_adapter, "strict_json", _planted)
    with pytest.raises(_NonFiniteTokenError, match="NaN"):
        assert_strict_json(_cli_text(capsys, step))
    monkeypatch.undo()
    report = _report_with(math.nan)
    assert_strict_json(render_json(report))
    monkeypatch.setattr(renderers, "strict_json", _planted)
    with pytest.raises(_NonFiniteTokenError, match="NaN"):
        assert_strict_json(render_json(report))


@pytest.mark.parametrize("dof", [-1, 0, 1])
def test_the_reduced_chi2_is_null_with_its_warning_exactly_when_dof_is_not_positive(
    dof: int,
) -> None:
    """The boundary of ``chi2 / dof``: dof 1 has a number and no warning; 0 and -1 do not."""
    report = build_report(hand_built(_cells(), dof=dof), title="t")
    has_number = report.statistics.reduced_chi2 is not None
    assert has_number == (dof > 0)
    assert (_unavailable_kinds(report) == []) == has_number


_REAL_FIT: Final = spectrafit_core.fit
_AREA: Final = f"{PEAK.id}.area"


def _engine_gives(monkeypatch: pytest.MonkeyPatch, case: str, cell: float) -> None:
    """Make spectrafit-core end the golden fit with one non-finite cell.

    Core writes a NaN or an infinity as JSON ``null`` and validates its own result from it, so
    a non-finite value or statistic reaches the library as a refusal inside core, and a
    non-finite derived standard error reaches it as a value the adapter checks.

    Args:
        monkeypatch: The fixture.
        case: ``derived_sigma`` (the area's standard error is ``cell``), ``value`` (core
            writes a parameter's value as null) or ``statistic`` (a parameter so large that
            the residual sum of squares overflows).
        cell: The non-finite number.
    """

    def fit(graph: FitGraph, data: MeasurementData, options: FitOptions) -> object:
        result = _REAL_FIT(graph, data, options)
        if case == "derived_sigma":
            area = result.derived[_AREA].model_copy(update={"stderr": cell, "stderr_reason": None})
            return result.model_copy(update={"derived": {**result.derived, _AREA: area}})
        reply = result.model_dump(mode="json")
        reply["parameters"][AMPLITUDE]["value"] = None if case == "value" else 1e200
        return spectrafit_core.FitResult.model_validate(reply)

    monkeypatch.setattr(spectrafit_core, "fit", fit)


def _golden_step() -> dict[str, object]:
    return {"request": json.loads(gaussian_request().model_dump_json()), "title": "t"}


def _door_texts(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> list[tuple[str, int, str]]:
    """Run the golden report through the CLI and the MCP tool in both eras.

    Args:
        capsys: The fixture.
        tmp_path: A folder for the request file.

    Returns:
        One ``(door, exit code, text)`` per door; the text is standard output for the CLI, the
        result text for MCP, and the error text of a refused call.
    """
    file = tmp_path / "request.json"
    file.write_text(gaussian_request().model_dump_json(), encoding="utf-8")
    code = run_cli(
        build_cli([ReportBuild]),
        ["report", "build-report", "--request", f"@{file}", "--title", "t", "--json"],
    )
    results = [("cli", code, capsys.readouterr().out)]

    async def call(mode: Literal["legacy", "auto"]) -> tuple[str, int, str]:
        async with Client(build_server(steps=(ReportBuild,)), mode=mode) as client:
            try:
                result = await client.call_tool(
                    "report_build_report", {"step": _golden_step()}, raise_on_error=True
                )
            except ToolError as error:
                return f"mcp {mode}", 1, str(error)
            content, note = result.content
            assert getattr(note, "text", "").startswith("other starts: ")
            text = getattr(content, "text", "")
            assert isinstance(text, str)
            return f"mcp {mode}", 0, text

    results += [asyncio.run(call("legacy")), asyncio.run(call("auto"))]
    return results


@pytest.mark.parametrize("cell", NON_FINITE, ids=["nan", "inf", "-inf"])
def test_a_non_finite_derived_sigma_is_a_reason_in_every_door(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    cell: float,
) -> None:
    """A NaN or infinite engine sigma becomes ``NoSigma(not_estimated)``: no token, no bare null."""
    _engine_gives(monkeypatch, "derived_sigma", cell)
    for door, code, text in _door_texts(capsys, tmp_path):
        assert code == codes.OK, door
        parsed = assert_strict_json(text)
        assert isinstance(parsed, dict)
        area = next(row for row in parsed["derived"] if row["name"] == _AREA)
        assert area["sigma"] == {"kind": "no_sigma", "reason": "not_estimated"}, door
        assert _checked_nulls(Report.model_validate_json(text)) == []


@pytest.mark.parametrize("case", ["value", "statistic"])
def test_a_non_finite_value_or_statistic_is_refused_in_every_door_with_no_output(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    case: str,
) -> None:
    """No parameter value and no statistic is written as a number or a token: the call fails."""
    _engine_gives(monkeypatch, "value" if case == "value" else "statistic", math.nan)
    for door, code, text in _door_texts(capsys, tmp_path):
        assert code != codes.OK, door
        if door == "cli":
            assert text == ""
        else:
            assert TOKENS.search(text) is None
            assert "could not fit" in text or "not finite" in text, text


def test_a_report_with_a_null_reduced_chi2_and_no_warning_is_refused() -> None:
    """A report read from JSON cannot hold the bare null: the model names the missing reason."""
    payload = pinned_report().model_dump(mode="json")
    payload["statistics"]["reduced_chi2"] = None
    with pytest.raises(ValidationError, match="reduced_chi2_unavailable"):
        Report.model_validate(payload)
    payload["warnings"] = [{"kind": REDUCED_CHI2_UNAVAILABLE, "message": "no dof"}]
    assert Report.model_validate(payload).statistics.reduced_chi2 is None


def test_the_run_summary_resource_is_written_by_the_strict_writer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The MCP run-summary resource goes through `strict_json`; a planted writer is caught."""
    project = SimpleNamespace(runs=())
    spec = next(spec for spec in project_resources(None) if spec.uri == RUNS_URI)
    monkeypatch.setattr(_resources, "_bound", lambda _project: project)
    monkeypatch.setattr(_resources, "run_summary", lambda _project: RunSummary(total=0, entries=()))
    assert assert_strict_json(spec.read()) == {"total": 0, "entries": []}
    monkeypatch.setattr(_resources, "strict_json", lambda *_: '{"total":NaN,"entries":[]}')
    with pytest.raises(_NonFiniteTokenError, match="NaN"):
        assert_strict_json(spec.read())
