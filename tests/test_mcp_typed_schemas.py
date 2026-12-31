"""Every MCP tool input and output is a typed schema without `Any`.

The schema check walks the JSON Schema a client sees for each tool, in both protocol eras, and
names every node that accepts any value: a node with no type keyword, an open object, an
array without item schema, or `additionalProperties` that admits anything.
"""

from typing import Literal

import pytest
from fastmcp import Client
from fastmcp.server import FastMCP
from pydantic import BaseModel, JsonValue

from spectrafit.mcp import build_server
from spectrafit.mcp._adapter import _register
from spectrafit.mcp._generator import GeneratedTool, generate_tools
from spectrafit.project.approval import ApprovalGate
from spectrafit.steps import registered_steps

pytestmark = [pytest.mark.anyio]

type Mode = Literal["legacy", "auto"]
_TYPED = frozenset({"type", "$ref", "anyOf", "oneOf", "allOf", "enum", "const"})
_MAPS = ("properties", "$defs", "patternProperties")
_LISTS = ("anyOf", "oneOf", "allOf", "prefixItems")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(params=["legacy", "auto"])
def mode(request: pytest.FixtureRequest) -> Mode:
    if request.param == "legacy":
        return "legacy"
    assert request.param == "auto"
    return "auto"


def _untyped_here(node: dict[str, JsonValue], path: str) -> list[str]:
    found: list[str] = []
    if not _TYPED & node.keys():
        found.append(f"{path}: no type")
    extra = node.get("additionalProperties")
    if extra is True or extra == {}:
        found.append(f"{path}: additionalProperties admits any value")
    alternatives = "anyOf" in node or "oneOf" in node
    if (
        node.get("type") == "object"
        and "properties" not in node
        and not isinstance(extra, dict)
        and not alternatives
    ):
        found.append(f"{path}: open object")
    if node.get("type") == "array" and "items" not in node and "prefixItems" not in node:
        found.append(f"{path}: array without items")
    return found


def untyped_nodes(node: JsonValue, path: str = "") -> list[str]:
    """Return the JSON pointer and reason of every node of a schema that accepts any value."""
    if not isinstance(node, dict):
        return [f"{path}: not a schema object"]
    found = _untyped_here(node, path)
    for key in _MAPS:
        children = node.get(key, {})
        assert isinstance(children, dict)
        for name, child in children.items():
            found += untyped_nodes(child, f"{path}/{key}/{name}")
    for key in _LISTS:
        items = node.get(key, [])
        assert isinstance(items, list)
        for index, child in enumerate(items):
            found += untyped_nodes(child, f"{path}/{key}/{index}")
    for key in ("items", "not"):
        if key in node:  # `{}` and `true` here admit any value
            found += untyped_nodes(node[key], f"{path}/{key}")
    extra = node.get("additionalProperties")
    if isinstance(extra, dict) and extra:
        found += untyped_nodes(extra, f"{path}/additionalProperties")
    return found


async def _schema_findings(server: FastMCP, mode: Mode) -> tuple[list[str], list[str]]:
    async with Client(server, mode=mode) as client:
        tools = await client.list_tools()
    names: list[str] = [tool.name for tool in tools]
    findings: list[str] = []
    for tool in tools:
        findings += [f"{tool.name} input {f}" for f in untyped_nodes(tool.input_schema)]
        if tool.output_schema is None:
            findings.append(f"{tool.name} output: no schema")
        else:
            findings += [f"{tool.name} output {f}" for f in untyped_nodes(tool.output_schema)]
    return names, findings


async def test_every_tool_input_and_output_is_a_typed_schema_without_any(mode: Mode) -> None:
    names, findings = await _schema_findings(build_server(output_schemas=True), mode)
    expected = generate_tools(registered_steps(), project=None, gate=ApprovalGate())
    assert sorted(names) == sorted(tool.name for tool in expected)
    assert names  # the check is not vacuous
    assert findings == []


class _Out(BaseModel):
    word: str


async def test_the_check_names_a_tool_with_an_untyped_input_and_no_output_schema(
    mode: Mode,
) -> None:
    # Annotations set at run time: a bare `dict` in, nothing declared out.
    def bare(step: dict[str, int]) -> _Out:
        return _Out(word=str(step))

    bare.__annotations__ = {"step": dict}
    server = FastMCP("probe")
    _register(server, GeneratedTool(name="loose", description="d", read_only=True, handler=bare))
    names, findings = await _schema_findings(server, mode)
    assert names == ["loose"]
    assert "loose input /properties/step: additionalProperties admits any value" in findings
    assert "loose output: no schema" in findings


@pytest.mark.parametrize(
    ("schema", "finding"),
    [
        ({"type": "object", "properties": {"x": {}}}, "/properties/x: no type"),
        ({"type": "object"}, ": open object"),
        (
            {"type": "object", "properties": {}, "additionalProperties": True},
            ": additionalProperties admits any value",
        ),
        ({"type": "array"}, ": array without items"),
        ({"type": "array", "items": {"description": "d"}}, "/items: no type"),
        ({"type": "array", "items": {}}, "/items: no type"),
        ({"type": "array", "items": True}, "/items: not a schema object"),
        ({"not": {}}, "/not: no type"),
        ({"anyOf": [{"type": "string"}, {}]}, "/anyOf/1: no type"),
        ({"$defs": {"A": {"title": "A"}}, "$ref": "#/$defs/A"}, "/$defs/A: no type"),
        ({"type": "object", "properties": {"x": True}}, "/properties/x: not a schema object"),
        (
            {"type": "object", "additionalProperties": {"description": "d"}},
            "/additionalProperties: no type",
        ),
    ],
)
def test_the_walker_finds_each_kind_of_untyped_node(schema: JsonValue, finding: str) -> None:
    assert finding in untyped_nodes(schema)


def test_the_walker_accepts_typed_nodes() -> None:
    schema: JsonValue = {
        "type": "object",
        "properties": {
            "a": {"type": "array", "items": {"$ref": "#/$defs/B"}},
            "c": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "d": {"enum": ["x"]},
            "e": {"type": "object", "additionalProperties": {"type": "number"}},
        },
        "$defs": {"B": {"type": "object", "properties": {}, "additionalProperties": False}},
    }
    assert untyped_nodes(schema) == []
