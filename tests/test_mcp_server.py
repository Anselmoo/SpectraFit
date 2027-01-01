"""In-memory client tests of the MCP door in both protocol eras."""

import ast
import json
import math
import re
import runpy
import sys
import tomllib
import typing
from collections.abc import AsyncIterator
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from typing import Final, Literal, override

import pytest
from fastmcp import Client
from fastmcp.client.transports import FastMCPTransport, StdioTransport
from fastmcp.exceptions import ToolError
from fastmcp.server import FastMCP
from fastmcp.server.context import Context
from pydantic import BaseModel, JsonValue, ValidationError
from tests.agent_proposals import committed, file_proposal

import spectrafit
from spectrafit.cli import app, run_cli
from spectrafit.errors import raised_in_validation
from spectrafit.mcp import _adapter, build_server, serve
from spectrafit.mcp._adapter import _host_info, _register
from spectrafit.mcp._generator import MCP_PREFIX, GeneratedTool, generate_tools
from spectrafit.model.ascii_names import NonAsciiExpressionError
from spectrafit.model.components import FitModel, GaussianPeak, ParameterSpec
from spectrafit.model.expression_check import ExpressionCheckStep
from spectrafit.project.approval import ApprovalGate, HumanApproval
from spectrafit.project.identities import new_run_id
from spectrafit.project.ledger import RunEntry
from spectrafit.project.operation_log import Operation
from spectrafit.project.operations import commit_step, plan_step_writes
from spectrafit.project.session import ProjectSession
from spectrafit.report import synthetic_steps
from spectrafit.report.verify import EXIT_INPUT_CHANGED, EXIT_LINEAGE_DIFFERS
from spectrafit.steps import (
    UNIT_PACKAGE,
    UNIT_PREFIX,
    UNITS,
    Door,
    FetchDocument,
    Step,
    VerdictView,
    register_step,
    registered_steps,
)
from spectrafit.synthetic import ScenarioName, generate, scenario
from spectrafit.synthetic.spec import AxisGrid, GaussianNoise, SyntheticSignal, SyntheticSpec

pytestmark = [
    pytest.mark.anyio,
]

type Mode = Literal["legacy", "auto"]
AGAIN = " Next step: run the dry run again."
USED = "The confirm token is unknown or already used." + AGAIN
OTHER_PLAN = "The confirm token is for a different plan." + AGAIN
EXPIRED = "The confirm token expired." + AGAIN
EXPECTED_VERSION: dict[str, str] = {"legacy": "2025-11-25", "auto": "2026-07-28"}
EXPECTED_ERA: dict[str, str] = {"legacy": "legacy", "auto": "modern"}
SRC = Path(spectrafit.__file__).parent


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(params=["legacy", "auto"])
def mode(request: pytest.FixtureRequest) -> Mode:
    if request.param == "legacy":
        return "legacy"
    assert request.param == "auto"
    return "auto"


class _Rig(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    client: Client[FastMCPTransport]
    project: ProjectSession
    gate: ApprovalGate

    def entries(self) -> tuple[Operation, ...]:
        return committed(self.project)


@pytest.fixture
async def rig(mode: Mode, mcp_project: ProjectSession) -> AsyncIterator[_Rig]:
    gate = ApprovalGate(agent_commits=True)
    async with Client(build_server(project=mcp_project, gate=gate), mode=mode) as client:
        yield _Rig(client=client, project=mcp_project, gate=gate)


async def test_negotiated_protocol_version_per_era(mode: Mode, rig: _Rig) -> None:
    assert rig.client.protocol_version == EXPECTED_VERSION[mode]


async def test_host_info_reports_negotiated_protocol_and_versions(mode: Mode, rig: _Rig) -> None:
    (content,) = await rig.client.read_resource("spectrafit://host_info")
    info = json.loads(getattr(content, "text", ""))
    assert info["protocol_version"] == EXPECTED_VERSION[mode]
    assert info["era"] == EXPECTED_ERA[mode]
    assert info["spectrafit_version"] == spectrafit.__version__
    assert info["fastmcp_version"] == version("fastmcp")
    assert info["core_version"] == version("spectrafit-core")
    assert isinstance(info["client_name"], str)


async def test_ascii_name_table_is_published_as_a_resource(rig: _Rig) -> None:
    (content,) = await rig.client.read_resource("spectrafit://expressions/ascii-names")
    table = json.loads(getattr(content, "text", ""))
    by_char = {row["characters"]: row for row in table}
    assert by_char["λ"]["replacement"] == "lambda_"
    assert by_char["±"]["replacement"] is None


async def test_tools_are_generated_with_read_only_hints(rig: _Rig) -> None:
    tools = {tool.name: tool for tool in await rig.client.list_tools()}
    assert {"model_expression_check", "model_expression_check_commit"} <= set(tools)
    view = tools["model_expression_check"]
    assert view.annotations is not None
    assert view.annotations.read_only_hint is True
    assert view.annotations.open_world_hint is False
    commit = tools["model_expression_check_commit"]
    assert commit.annotations is not None
    assert commit.annotations.destructive_hint is True
    assert "step" in commit.input_schema["properties"]
    assert "confirm_token" in commit.input_schema["properties"]


async def test_view_tool_returns_typed_report(rig: _Rig) -> None:
    result = await rig.client.call_tool(
        "model_expression_check", {"step": {"expression": "a*exp(-x**2)"}}
    )
    assert result.structured_content is not None
    assert result.structured_content["names"] == ["a", "exp", "x"]
    assert rig.entries() == ()


async def test_non_ascii_expression_returns_english_error_with_ascii_names(rig: _Rig) -> None:
    with pytest.raises(ToolError) as caught:
        await rig.client.call_tool("model_expression_check", {"step": {"expression": "μ * x − 1"}})
    text = str(caught.value)
    with pytest.raises(ValidationError) as refused:
        ExpressionCheckStep(expression="μ * x − 1")
    library = raised_in_validation(refused.value, NonAsciiExpressionError)
    assert text == str(library)
    assert "resubmit" in text
    assert "plain ASCII" in text
    assert "U+03BC" in text
    assert "column 1" in text
    assert "use 'mu'" in text
    assert "U+2212" in text
    assert "column 7" in text
    assert "use '-'" in text


async def test_unknown_fields_are_rejected_not_coerced(rig: _Rig) -> None:
    with pytest.raises(ToolError):
        await rig.client.call_tool(
            "model_expression_check", {"step": {"expression": "x", "surprise": 1}}
        )
    with pytest.raises(ToolError):
        await rig.client.call_tool("model_expression_check", {"step": {"expression": 5}})


async def _commit(rig: _Rig, expression: str, token: str | None = None) -> dict[str, object]:
    arguments: dict[str, object] = {"step": {"expression": expression}}
    if token is None:
        file_proposal(rig.project, ExpressionCheckStep(expression=expression))
    else:
        arguments["confirm_token"] = token
    result = await rig.client.call_tool("model_expression_check_commit", arguments)
    assert result.structured_content is not None
    return dict(result.structured_content)


async def test_commit_is_dry_run_by_default_then_needs_the_token(rig: _Rig) -> None:
    dry = await _commit(rig, "x")
    assert dry["status"] == "dry_run"
    assert isinstance(dry["confirm_token"], str)
    assert rig.entries() == ()
    done = await _commit(rig, "x", str(dry["confirm_token"]))
    assert done["status"] == "committed"
    assert done["operation_id"] == 2  # 1 is its proposal
    assert len(rig.entries()) == 1
    assert rig.entries()[0].origin == "agent"


async def test_token_is_single_use_over_the_wire(rig: _Rig) -> None:
    token = str((await _commit(rig, "x"))["confirm_token"])
    await _commit(rig, "x", token)
    with pytest.raises(ToolError, match=f"^{re.escape(USED)}$"):
        await _commit(rig, "x", token)
    assert len(rig.entries()) == 1


async def test_token_for_another_plan_and_garbage_tokens_are_refused(rig: _Rig) -> None:
    token = str((await _commit(rig, "a"))["confirm_token"])
    file_proposal(rig.project, ExpressionCheckStep(expression="b"))
    with pytest.raises(ToolError, match=f"^{re.escape(OTHER_PLAN)}$"):
        await _commit(rig, "b", token)
    with pytest.raises(ToolError, match=f"^{re.escape(USED)}$"):
        await _commit(rig, "a", "not-a-token")
    assert rig.entries() == ()


async def test_expired_token_is_refused_over_the_wire(
    mode: Mode, mcp_project: ProjectSession
) -> None:
    now = [0.0]
    gate = ApprovalGate(agent_commits=True, ttl_seconds=5.0, clock=lambda: now[0])
    file_proposal(mcp_project, ExpressionCheckStep(expression="x"))
    async with Client(build_server(project=mcp_project, gate=gate), mode=mode) as client:
        dry = await client.call_tool("model_expression_check_commit", {"step": {"expression": "x"}})
        assert dry.structured_content is not None
        now[0] = 6.0
        with pytest.raises(ToolError, match=f"^{re.escape(EXPIRED)}$"):
            await client.call_tool(
                "model_expression_check_commit",
                {
                    "step": {"expression": "x"},
                    "confirm_token": dry.structured_content["confirm_token"],
                },
            )
    assert committed(mcp_project) == ()


class _EchoReport(BaseModel):
    word: str


class _EchoStep(Step):
    unit = "prepare"
    kind = "echo"
    summary = "Echo a word."
    output_model = _EchoReport

    word: str

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _EchoReport:
        return _EchoReport(word=self.word)


async def test_a_new_step_needs_no_mcp_code(mode: Mode) -> None:
    server = build_server(steps=(_EchoStep,))
    async with Client(server, mode=mode) as client:
        names = {tool.name for tool in await client.list_tools()}
        assert {"prep_echo", "prep_echo_commit"} <= names
        result = await client.call_tool("prep_echo", {"step": {"word": "hi"}})
    assert result.structured_content == {"word": "hi"}


class _TallyReport(BaseModel):
    count: int


async def test_a_registered_prepare_step_gets_its_tools_without_hand_edits(
    monkeypatch: pytest.MonkeyPatch, mode: Mode
) -> None:
    class _Tally(Step):
        unit = "prepare"
        kind = "tally_for_the_mcp_door"
        summary = "Count a number."
        output_model = _TallyReport

        count: int

        @override
        def run(
            self, fetch: FetchDocument | None = None, *, door: Door = "library"
        ) -> _TallyReport:
            return _TallyReport(count=self.count)

    view, commit = "prep_tally_for_the_mcp_door", "prep_tally_for_the_mcp_door_commit"
    monkeypatch.setattr("spectrafit.steps._REGISTRY", {s.kind: s for s in registered_steps()})
    async with Client(build_server(), mode=mode) as client:
        before = {tool.name for tool in await client.list_tools()}
    assert {view, commit}.isdisjoint(before)
    register_step(_Tally)
    async with Client(build_server(), mode=mode) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}
        assert set(tools) == before | {view, commit}
        assert "count" in json.dumps(tools[view].input_schema)
        result = await client.call_tool(view, {"step": {"count": 3}})
    assert result.structured_content == {"count": 3}


def test_only_the_adapter_imports_fastmcp() -> None:
    pattern = re.compile(r"^\s*(from|import)\s+(fastmcp|mcp|mcp_types)\b", re.MULTILINE)
    offenders = [
        path.relative_to(SRC).as_posix()
        for path in SRC.rglob("*.py")
        if pattern.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == ["mcp/_adapter.py"]


def test_serve_runs_the_stdio_server(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, bool]] = []
    monkeypatch.setattr(
        "fastmcp.FastMCP.run", lambda self, *, show_banner: calls.append((self.name, show_banner))
    )
    monkeypatch.delenv("SPECTRAFIT_PROJECT", raising=False)
    serve([])
    assert calls == [("SpectraFit", False)]


def test_module_entry_point_imports_serve(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("fastmcp.FastMCP.run", lambda _self, *, show_banner: None)  # noqa: ARG005  # the name is the keyword
    runpy.run_module("spectrafit.mcp", run_name="spectrafit.mcp.__main__")


async def test_stdio_subprocess_negotiates_and_serves() -> None:
    transport = StdioTransport(command=sys.executable, args=["-m", "spectrafit.mcp"])
    async with Client(transport, mode="auto") as client:
        assert client.protocol_version == EXPECTED_VERSION["auto"]
        names = {tool.name for tool in await client.list_tools()}
        assert "model_expression_check" in names


# --- mutation-only cases: annotations, schemas, descriptions, server flags.


class _CountStep(Step):
    unit = "prepare"
    kind = "count"
    summary = "Count."
    output_model = _EchoReport

    count: int

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _EchoReport:
        return _EchoReport(word=str(self.count))


class _BoomStep(Step):
    unit = "prepare"
    kind = "boom"
    summary = "Always fails inside."
    output_model = _EchoReport

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _EchoReport:
        msg = "secret-internal-detail"
        raise RuntimeError(msg)


async def test_commit_tool_annotations_are_exactly_write_like(rig: _Rig) -> None:
    tools = {tool.name: tool for tool in await rig.client.list_tools()}
    commit = tools["model_expression_check_commit"]
    assert commit.annotations is not None
    assert commit.annotations.read_only_hint is False
    assert commit.annotations.destructive_hint is True
    assert commit.annotations.open_world_hint is False


async def test_tool_descriptions_and_schemas_come_from_the_step_model(rig: _Rig) -> None:
    tools = {tool.name: tool for tool in await rig.client.list_tools()}
    async with Client(build_server(output_schemas=True)) as client:
        whole = {tool.name: tool.output_schema for tool in await client.list_tools()}
    summary = "Check an expression string (plain ASCII only: use mu, sigma, lambda_, *, /, -, "
    view, commit = tools["model_expression_check"], tools["model_expression_check_commit"]
    assert view.description is not None
    assert view.description.startswith(summary)
    assert commit.description == (
        f"{view.description} Writes one operation. Propose the same step and parameters first "
        "with project_propose_action_commit. Without confirm_token this is a dry run that "
        "writes nothing. It returns a single-use confirm_token bound to these exact parameters, "
        "to call again with, or the reason why there is none and the next step. "
        "model_expression_check describes the fields."
    )
    results = whole["model_expression_check"]
    assert results is not None
    assert set(results["anyOf"][0]["properties"]) == {"expression", "length", "names"}
    results = whole["model_expression_check_commit"]
    assert results is not None
    assert set(results["anyOf"][0]["properties"]) == {
        "status",
        "kind",
        "plan_hash",
        "confirm_token",
        "expires_in_seconds",
        "operation_id",
        "planned",
        "reason",
        "next_step",
        "proposal_id",
    }
    assert commit.input_schema["properties"]["confirm_token"] == {
        "anyOf": [{"type": "string"}, {"type": "null"}],
        "default": None,
    }


async def test_register_uses_the_tool_name_and_description_not_the_handler_attributes(
    mode: Mode,
) -> None:
    def other(word: str) -> _EchoReport:
        return _EchoReport(word=word)

    server = FastMCP("probe")
    _register(
        server,
        GeneratedTool(name="named_tool", description="Described.", read_only=True, handler=other),
    )
    async with Client(server, mode=mode) as client:
        (tool,) = await client.list_tools()
    assert (tool.name, tool.description) == ("named_tool", "Described.")


async def test_input_types_are_validated_strictly(mode: Mode) -> None:
    async with Client(build_server(steps=(_CountStep,)), mode=mode) as client:
        ok = await client.call_tool("prep_count", {"step": {"count": 3}})
        assert ok.structured_content == {"word": "3"}
        with pytest.raises(ToolError):
            await client.call_tool("prep_count", {"step": {"count": "3"}})


async def test_internal_errors_are_masked_from_the_client(mode: Mode) -> None:
    async with Client(build_server(steps=(_BoomStep,)), mode=mode) as client:
        with pytest.raises(ToolError) as caught:
            await client.call_tool("prep_boom", {"step": {}})
    assert "secret-internal-detail" not in str(caught.value)


def test_a_duplicate_tool_name_is_an_error() -> None:
    with pytest.raises(ValueError, match="prep_echo"):
        build_server(steps=(_EchoStep, _EchoStep))


def _context(protocol_version: str | None, client_info: SimpleNamespace | None = None) -> Context:
    request = (
        None if protocol_version is None else SimpleNamespace(protocol_version=protocol_version)
    )
    params = None if client_info is None else SimpleNamespace(client_info=client_info)
    session = SimpleNamespace() if params is None else SimpleNamespace(client_params=params)
    return typing.cast("Context", SimpleNamespace(request_context=request, session=session))


def test_host_info_without_a_request_or_client_reports_unknown_and_none() -> None:
    info = _host_info(_context(None))
    assert info.protocol_version == "unknown"
    assert info.era == "legacy"
    assert info.client_name is None
    assert info.client_version is None
    assert info.spectrafit_version == spectrafit.__version__
    assert info.fastmcp_version == version("fastmcp")
    assert info.core_version == version("spectrafit-core")


def test_host_info_reports_the_client_name_and_version_when_given() -> None:
    info = _host_info(_context("2026-07-28", SimpleNamespace(name="probe", version="9.8")))
    assert (info.client_name, info.client_version) == ("probe", "9.8")
    assert info.era == "modern"


def test_host_info_tolerates_a_client_that_reports_no_name_or_version() -> None:
    info = _host_info(_context("2025-11-25", SimpleNamespace()))
    assert (info.client_name, info.client_version) == (None, None)
    assert info.era == "legacy"


class _ModelStep(Step):
    unit = "model"
    kind = "shape"
    summary = "A model step."
    output_model = _EchoReport

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _EchoReport:
        return _EchoReport(word="shape")


def test_every_unit_has_an_mcp_prefix_and_it_is_the_unit_name() -> None:
    assert set(MCP_PREFIX) == set(UNITS)
    assert MCP_PREFIX is UNIT_PREFIX
    assert MCP_PREFIX["prepare"] == "prep"
    assert MCP_PREFIX["model"] == "model"
    assert (MCP_PREFIX["read"], MCP_PREFIX["fit"]) == ("read", "fit")
    assert (UNIT_PACKAGE["read"], UNIT_PACKAGE["fit"]) == ("reading", "fitting")


def test_tool_names_carry_the_prefix_of_the_steps_unit() -> None:
    tools = generate_tools((_EchoStep, _ModelStep), project=None, gate=ApprovalGate())
    assert [tool.name for tool in tools] == [
        "prep_echo",
        "prep_echo_commit",
        "model_shape",
        "model_shape_commit",
    ]


class _PeekStep(Step):
    unit = "prepare"
    kind = "peek"
    summary = "Look at the data and write nothing."
    output_model = _EchoReport
    effect = "view"

    word: str

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _EchoReport:
        return _EchoReport(word=self.word)


def test_a_view_only_step_gets_a_view_tool_and_no_commit_tool() -> None:
    tools = generate_tools((_EchoStep, _PeekStep), project=None, gate=ApprovalGate())
    assert [tool.name for tool in tools] == ["prep_echo", "prep_echo_commit", "prep_peek"]
    peek = tools[-1]
    assert peek.read_only is True
    assert peek.description == "Look at the data and write nothing."


ROOT = SRC.parent.parent


def _requirement_range(requirement: str) -> tuple[str, str]:
    match = re.fullmatch(r"(fastmcp(?:-slim)?)>=([0-9.]+),<5\.0\.0", requirement)
    assert match is not None, requirement
    return str(match.group(1)), str(match.group(2))


def _version_key(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split("."))


@pytest.mark.structural
def test_fastmcp_range_and_one_locked_version() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    declared = dict(
        _requirement_range(item)
        for item in project["project"]["dependencies"]
        if item.startswith("fastmcp")
    )
    assert set(declared) == {"fastmcp", "fastmcp-slim"}
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = {
        name: [p["version"] for p in lock["package"] if p["name"] == name] for name in declared
    }
    assert all(len(versions) == 1 for versions in locked.values()), locked
    (fastmcp,), (slim,) = locked["fastmcp"], locked["fastmcp-slim"]
    assert fastmcp == slim == version("fastmcp")
    assert _floor_problems(declared, fastmcp) == []


REQUIRED_FLOOR: Final = "4.1.6"
"""The lowest fastmcp floor that is admitted (`>=4.1.6,<5.0.0`)."""


def _floor_problems(declared: dict[str, str], locked: str) -> list[str]:
    problems: list[str] = []
    for name, lowest in sorted(declared.items()):
        if _version_key(lowest) < _version_key(REQUIRED_FLOOR):
            problems.append(f"{name} floor {lowest} is below {REQUIRED_FLOOR}")
        if not _version_key(lowest) <= _version_key(locked) < (5,):
            problems.append(f"{name} lock {locked} is outside >={lowest},<5.0.0")
    return problems


@pytest.mark.parametrize("lowest", ["4.0.0", "4.1.5", "3.9.9"])
def test_a_lowered_fastmcp_floor_fails_the_range_check(lowest: str) -> None:
    declared = {"fastmcp": lowest, "fastmcp-slim": lowest}
    assert _floor_problems(declared, version("fastmcp")) != []


async def test_removing_every_annotation_changes_no_refusal(
    monkeypatch: pytest.MonkeyPatch, mode: Mode, mcp_project: ProjectSession
) -> None:
    monkeypatch.setattr(_adapter, "_annotations", lambda _read_only: None)
    now = [0.0]
    gate = ApprovalGate(agent_commits=True, ttl_seconds=5.0, clock=lambda: now[0])
    async with Client(build_server(project=mcp_project, gate=gate), mode=mode) as client:
        tools = await client.list_tools()
        assert tools
        assert all(tool.annotations is None for tool in tools)
        rig = _Rig(client=client, project=mcp_project, gate=gate)
        token = str((await _commit(rig, "x"))["confirm_token"])
        await _commit(rig, "x", token)
        with pytest.raises(ToolError, match=f"^{re.escape(USED)}$"):
            await _commit(rig, "x", token)
        with pytest.raises(ToolError, match=f"^{re.escape(USED)}$"):
            await _commit(rig, "x", "not-a-token")
        other = str((await _commit(rig, "a"))["confirm_token"])
        file_proposal(mcp_project, ExpressionCheckStep(expression="b"))
        with pytest.raises(ToolError, match=f"^{re.escape(OTHER_PLAN)}$"):
            await _commit(rig, "b", other)
        late = str((await _commit(rig, "x"))["confirm_token"])
        now[0] = 6.0
        with pytest.raises(ToolError, match=f"^{re.escape(EXPIRED)}$"):
            await _commit(rig, "x", late)


def _stdio(extra: tuple[str, ...] = ()) -> StdioTransport:
    return StdioTransport(command=sys.executable, args=["-m", "spectrafit.mcp", *extra])


async def test_a_token_from_one_server_process_is_refused_by_another(
    mcp_project: ProjectSession,
) -> None:
    arguments: dict[str, object] = {"step": {"expression": "x"}}
    bound = ("--project", str(mcp_project.project.root), "--allow-agent-commits")
    file_proposal(mcp_project, ExpressionCheckStep(expression="x"))
    async with Client(_stdio(bound), mode="legacy") as first:
        dry = await first.call_tool("model_expression_check_commit", arguments)
    assert dry.structured_content is not None
    token = dry.structured_content["confirm_token"]
    assert isinstance(token, str)
    async with Client(_stdio(bound), mode="legacy") as second:
        with pytest.raises(ToolError, match=f"^{re.escape(USED)}$"):
            await second.call_tool(
                "model_expression_check_commit", {**arguments, "confirm_token": token}
            )
    assert committed(mcp_project) == ()


def _small_spec() -> SyntheticSpec:
    return SyntheticSpec(
        axis=AxisGrid(lo=0.0, hi=10.0, n=21, unit="eV"),
        model=FitModel(
            components=(
                GaussianPeak(
                    id="p",
                    amplitude=ParameterSpec(value=5.0),
                    center=ParameterSpec(value=4.0),
                    sigma=ParameterSpec(value=1.0),
                ),
            )
        ),
        noise=GaussianNoise(sigma=0.2),
        seed=11,
        value_unit="a.u.",
    )


@pytest.mark.structural
async def test_synthetic_tools_call_the_library_generators(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each generator tool returns the library function's result field for field.

    The tools are generated from the report unit's steps; the step module's `generate` and
    `scenario` are wrapped so the test sees each tool call reach the library function, and the
    MCP package imports nothing of `spectrafit.synthetic`, so it holds no generator logic.
    """
    calls: list[str] = []

    def spied_generate(spec: SyntheticSpec) -> SyntheticSignal:
        calls.append("generate")
        return generate(spec)

    def spied_scenario(name: ScenarioName, *, replicate: int, base_seed: int) -> SyntheticSignal:
        calls.append("scenario")
        return scenario(name, replicate=replicate, base_seed=base_seed)

    monkeypatch.setattr(synthetic_steps, "generate", spied_generate)
    monkeypatch.setattr(synthetic_steps, "scenario", spied_scenario)
    spec = _small_spec()
    made = await rig.client.call_tool(
        "report_simulate", {"step": {"spec": spec.model_dump(mode="json")}}
    )
    assert made.structured_content is not None
    shown = SyntheticSignal.model_validate(made.structured_content)
    expected = generate(spec)
    assert shown == expected
    for name in SyntheticSignal.model_fields:
        assert getattr(shown, name) == getattr(expected, name), name
    replicate = await rig.client.call_tool(
        "report_synthetic_scenario", {"step": {"name": "G3", "replicate": 2}}
    )
    assert replicate.structured_content is not None
    assert SyntheticSignal.model_validate(replicate.structured_content) == scenario(
        "G3", replicate=2
    )
    assert calls == ["generate", "scenario"]
    tools = {tool.name for tool in await rig.client.list_tools()}
    assert {"report_simulate", "report_synthetic_scenario"} <= tools
    assert not {"report_simulate_commit", "report_synthetic_scenario_commit"} & tools
    assert rig.entries() == ()
    for path in sorted((SRC / "mcp").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported = {
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module is not None
        } | {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        }
        assert not {name for name in imported if name.startswith("spectrafit.synthetic")}, path
        assert "spectrafit.report.synthetic_steps" not in imported, path


def _save_for_verify(project: ProjectSession, name: str, spec: SyntheticSpec) -> None:
    step = synthetic_steps.SaveSynthetic(name=name, spec=spec)
    planned = plan_step_writes(step, project=project, door="library")
    commit_step(
        step,
        approval=HumanApproval(preview_digest=planned.preview_digest),
        project=project,
        gate=None,
        door="library",
    )


async def _verdict_over_mcp(rig: _Rig) -> VerdictView:
    made = await rig.client.call_tool("report_verify", {"step": {}})
    assert made.structured_content is not None
    return VerdictView.model_validate(made.structured_content)


def _verdict_over_cli(root: Path, capsys: pytest.CaptureFixture[str]) -> VerdictView:
    capsys.readouterr()
    code = run_cli(app, ["verify", "--project", str(root), "--json"])
    shown = VerdictView.model_validate_json(capsys.readouterr().out)
    assert shown.exit_code == code
    return shown


async def test_report_verify_at_mcp_gives_the_cli_verdicts(
    rig: _Rig, capsys: pytest.CaptureFixture[str]
) -> None:
    """The MCP tool returns the CLI's verdict: 0, then 4 for a field that differs, then 3."""
    _save_for_verify(rig.project, "flat", _small_spec())
    _save_for_verify(rig.project, "peak", _small_spec().model_copy(update={"seed": 5}))
    root = rig.project.project.root
    folder = root / synthetic_steps.SYNTHETIC_FOLDER
    assert await _verdict_over_mcp(rig) == _verdict_over_cli(root, capsys)
    record = folder / "peak.json"
    data = json.loads(record.read_text(encoding="utf-8"))
    data["values"][3] = math.nextafter(data["values"][3], math.inf)
    record.write_text(json.dumps(data), encoding="utf-8")
    differs = await _verdict_over_mcp(rig)
    assert differs.exit_code == EXIT_LINEAGE_DIFFERS
    assert "differs peak: value 3 of 21 does not regenerate" in differs.text.splitlines()
    assert differs == _verdict_over_cli(root, capsys)
    (folder / "flat.json").unlink()
    missing = await _verdict_over_mcp(rig)
    assert missing.exit_code == EXIT_INPUT_CHANGED
    assert missing.text.splitlines()[0] == "missing flat: saved by save_synthetic and not on disk"
    assert missing == _verdict_over_cli(root, capsys)


async def test_watch_poll_once_returns_decisions_and_submits_nothing(
    mode: Mode, mcp_project: ProjectSession
) -> None:
    """The MCP poll returns 1 decision per matching file and changes neither runs nor op log.

    The project already holds 1 run entry and 1 operation, so equal counts are not both zero.
    The folder holds 3 files that match ``*.csv`` and 1 that does not; a file seen twice and
    unchanged is the one a poll would submit, and the tool still writes nothing.
    """
    root = mcp_project.project.root
    folder = root / "incoming"
    folder.mkdir()
    for name in ("a.csv", "b.csv", "c.csv", "notes.txt"):
        (folder / name).write_bytes(name.encode())
    mcp_project.runs.append(RunEntry(run_id=new_run_id(), status="broken_lineage", reason="seed"))
    mcp_project.operations.append(origin="human", step=ExpressionCheckStep(expression="x"))

    def counts() -> tuple[int, int]:
        return len(mcp_project.runs.entries()), len(mcp_project.operations.entries())

    before = counts()
    assert before == (1, 1)
    async with Client(build_server(project=mcp_project), mode=mode) as client:
        arguments: dict[str, JsonValue] = {"folder": "incoming", "pattern": "*.csv"}
        first = await client.call_tool("project_watch_poll_once", {"step": arguments})
        assert first.structured_content is not None
        decisions = first.structured_content["decisions"]
        assert [(d["path"], d["action"]) for d in decisions] == [
            ("a.csv", "wait"),
            ("b.csv", "wait"),
            ("c.csv", "wait"),
        ]
        arguments["previous"] = first.structured_content["seen"]
        second = await client.call_tool("project_watch_poll_once", {"step": arguments})
        assert second.structured_content is not None
        assert [(d["path"], d["action"]) for d in second.structured_content["decisions"]] == [
            ("a.csv", "submit"),
            ("b.csv", "submit"),
            ("c.csv", "submit"),
        ]
        names = {tool.name for tool in await client.list_tools()}
    assert "project_watch_poll_once" in names
    assert "project_watch_poll_once_commit" not in names
    assert counts() == before
