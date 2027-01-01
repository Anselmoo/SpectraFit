"""The tool list leaves the output schemas out unless they are asked for.

They were almost half of the list, and a client needs none to read a result. Whoever wants one
reads it from a resource per tool, or starts the server with ``--output-schemas``.
"""

import json
from typing import Final, Literal

import pytest
from fastmcp import Client
from fastmcp.exceptions import MCPError
from jsonschema import Draft202012Validator
from pydantic import JsonValue, TypeAdapter
from tests.agent_proposals import file_tool_proposal
from tests.mcp_long_step import LongStep

from spectrafit.mcp import _adapter, build_server
from spectrafit.mcp._generator import MAX_LISTED_BYTES
from spectrafit.project.session import ProjectSession

pytestmark = [pytest.mark.anyio]

type Mode = Literal["legacy", "auto"]
type Schema = dict[str, JsonValue]

_SCHEMA: Final[TypeAdapter[Schema]] = TypeAdapter(Schema)
CHECK: Final[Schema] = {"expression": "a + b"}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(params=["legacy", "auto"])
def mode(request: pytest.FixtureRequest) -> Mode:
    return "legacy" if request.param == "legacy" else "auto"


async def _listed(mode: Mode, *, output_schemas: Literal[True] | None = None) -> dict[str, Schema]:
    """List the tools as they go over the wire.

    Returns:
        dict[str, Schema]: Each tool by name.
    """
    server = build_server() if output_schemas is None else build_server(output_schemas=True)
    async with Client(server, mode=mode) as client:
        tools = await client.list_tools()
    return {
        tool.name: _SCHEMA.validate_json(tool.model_dump_json(by_alias=True, exclude_none=True))
        for tool in tools
    }


async def test_the_list_carries_output_schemas_only_when_asked_for(mode: Mode) -> None:
    plain, whole = await _listed(mode), await _listed(mode, output_schemas=True)
    assert plain.keys() == whole.keys()
    assert [name for name, tool in plain.items() if "outputSchema" in tool] == []
    assert [name for name, tool in whole.items() if "outputSchema" not in tool] == []
    for name, tool in whole.items():
        assert {key: tool[key] for key in tool if key != "outputSchema"} == plain[name]
    sizes = [len(json.dumps(list(tools.values()))) for tools in (plain, whole)]
    assert sizes[0] < 0.65 * sizes[1]
    assert sizes[0] < 0.65 * MAX_LISTED_BYTES


async def test_the_resource_of_a_tool_gives_the_schema_its_results_follow(mode: Mode) -> None:
    whole = await _listed(mode, output_schemas=True)
    async with Client(build_server(), mode=mode) as client:
        for name in whole:
            unit = name.partition("_")[0]
            (found,) = await client.read_resource(f"spectrafit://{unit}/output-schema/{name}")
            schema = _SCHEMA.validate_json(found.text)
            Draft202012Validator.check_schema(schema)
            assert "anyOf" in schema, name
        (found,) = await client.read_resource(
            "spectrafit://model/output-schema/model_expression_check"
        )
        answer = await client.call_tool("model_expression_check", {"step": CHECK})
    schema = _SCHEMA.validate_json(found.text)
    assert '"description"' in found.text  # the fields are explained, which the list never does
    Draft202012Validator(schema).validate(answer.structured_content)
    assert not Draft202012Validator(schema).is_valid({"expression": 1})


async def test_the_tools_of_a_run_have_their_schema_too() -> None:
    async with Client(build_server(steps=(LongStep,))) as client:
        (found,) = await client.read_resource("spectrafit://run/output-schema/run_status")
    assert "LongOut" in _SCHEMA.validate_python(_SCHEMA.validate_json(found.text)["$defs"])


@pytest.mark.parametrize("name", ["nothing", "fit_fit"])
async def test_a_tool_of_another_unit_and_an_unknown_one_are_refused(
    mode: Mode, name: str, capfd: pytest.CaptureFixture[str]
) -> None:
    async with Client(build_server(), mode=mode) as client:
        with pytest.raises(MCPError, match="has no tool"):
            await client.read_resource(f"spectrafit://model/output-schema/{name}")
    capfd.readouterr()  # the framework logs a refused resource


@pytest.mark.parametrize("output_schemas", [False, True])
async def test_structured_results_arrive_with_and_without_the_schemas(
    mcp_project: ProjectSession, mode: Mode, *, output_schemas: bool
) -> None:
    """A view and a dry run reach the client in the same form either way."""
    file_tool_proposal(mcp_project, "model_expression_check_commit", CHECK)
    server = build_server(project=mcp_project, output_schemas=output_schemas)
    async with Client(server, mode=mode) as client:
        view = await client.call_tool("model_expression_check", {"step": CHECK})
        dry = await client.call_tool("model_expression_check_commit", {"step": CHECK})
    assert view.structured_content is not None
    assert view.structured_content["names"] == ["a", "b"]
    assert json.loads(view.content[0].text) == view.structured_content
    assert dry.structured_content is not None
    assert dry.structured_content["status"] == "dry_run"


@pytest.mark.parametrize(
    ("argv", "given"),
    [([], False), (["--output-schemas"], True), (["--units=fit", "--output-schemas"], True)],
)
def test_the_server_option_asks_for_the_schemas(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], *, given: bool
) -> None:
    seen: list[bool] = []

    class Served:
        def run(self, *, show_banner: bool) -> None:
            assert not show_banner

    def build(*, output_schemas: bool, **_: object) -> Served:
        seen.append(output_schemas)
        return Served()

    monkeypatch.setattr(_adapter, "build_server", build)
    monkeypatch.delenv("SPECTRAFIT_PROJECT", raising=False)
    _adapter.serve(argv)
    assert seen == [given]
