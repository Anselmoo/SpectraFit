"""The MCP tool list stays usable.

- The first sentence of each live tool description has at most 160 characters. The first
  sentence is the text up to the first `.`, `!` or `?` that a white space follows, or the whole
  description if there is none (`FIRST_SENTENCE`).
- `python -m spectrafit.mcp --units fit` lists only `fit_*` tools and the resources of the
  fit unit: a resource belongs to the unit whose prefix is the first segment of its URI, so the
  fit unit lists the paged-result template of its tools and nothing else. An unknown
  prefix is refused with the valid ones.
- The default list has at most 120 tools; a longer list is refused naming each unit prefix
  with its tool count.

The list also has a limit in bytes: a client loads all of it before the first call. The texts of
the schemas are shortened for that, and nothing else about them changes.
"""

import json
import re
from typing import Final, Literal

import pytest
from fastmcp import Client, FastMCP
from fastmcp.tools.function_tool import FunctionTool
from hypothesis import given, settings
from hypothesis import strategies as st
from jsonschema import Draft202012Validator
from pydantic import JsonValue, TypeAdapter

from spectrafit.mcp import _adapter, _generator, build_server
from spectrafit.mcp._generator import (
    MAX_FIRST_SENTENCE,
    MAX_LISTED_BYTES,
    MAX_LISTED_TOOLS,
    PREFIX_UNIT,
    Prose,
    ToolBudgetError,
    UnitSelectionError,
    check_list_bytes,
    check_tool_budget,
    compact_schema,
    generate_tools,
    parse_units,
    tools_per_prefix,
)
from spectrafit.mcp._resources import resource_unit
from spectrafit.project.approval import ApprovalGate
from spectrafit.steps import registered_steps

pytestmark = [pytest.mark.anyio]

type Mode = Literal["legacy", "auto"]
FIRST_SENTENCE: Final = re.compile(r"(?<=[.!?])\s")
"""Split point after the first sentence: a sentence end followed by white space."""
SETUP: Final = 78
VALID: Final = "assess, fit, model, prep, project, read, report, show"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(params=["legacy", "auto"])
def mode(request: pytest.FixtureRequest) -> Mode:
    return "legacy" if request.param == "legacy" else "auto"


def _first_sentence(description: str) -> str:
    end = FIRST_SENTENCE.search(description)
    return description if end is None else description[: end.start()]


def _served(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> FastMCP:
    monkeypatch.delenv("SPECTRAFIT_PROJECT", raising=False)
    captured: list[FastMCP] = []

    def run(self: FastMCP, **_: bool) -> None:
        captured.append(self)

    monkeypatch.setattr("fastmcp.FastMCP.run", run)
    _adapter.serve(argv)
    (server,) = captured
    return server


def _refused(capsys: pytest.CaptureFixture[str], argv: list[str]) -> str:
    with pytest.raises(SystemExit) as stopped:
        _adapter.serve(argv)
    assert stopped.value.code == SETUP
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("spectrafit mcp: ")
    assert captured.err.count("\n") == 1, captured.err
    return captured.err


def test_the_first_sentence_rule() -> None:
    assert MAX_FIRST_SENTENCE == 160
    assert _first_sentence("Fit a model. Writes one operation.") == "Fit a model."
    assert _first_sentence("Values 1.5 and 2? Yes.") == "Values 1.5 and 2?"
    assert _first_sentence("No end") == "No end"


@pytest.mark.parametrize("short", ["e.g.", "i.e."])
def test_a_field_text_does_not_end_at_an_abbreviation(short: str) -> None:
    said = f'Unit of the axis, {short} "eV"; not empty.'
    text = f"A model.\n\nAttributes:\n    unit (str): {said} A second sentence.\n"
    assert _generator._field_texts(text) == {"unit": said}  # noqa: SLF001  # the rule itself


async def test_each_live_tool_description_starts_with_a_short_sentence(mode: Mode) -> None:
    async with Client(build_server(), mode=mode) as client:
        tools = await client.list_tools()
    assert tools
    too_long = {
        tool.name: len(_first_sentence(tool.description or ""))
        for tool in tools
        if len(_first_sentence(tool.description or "")) > MAX_FIRST_SENTENCE
    }
    assert too_long == {}
    assert all(tool.description for tool in tools)


async def test_units_fit_lists_only_fit_tools_and_resources(
    monkeypatch: pytest.MonkeyPatch, mode: Mode
) -> None:
    server = _served(monkeypatch, ["--units", "fit"])
    async with Client(server, mode=mode) as client:
        tools = {tool.name for tool in await client.list_tools()}
        resources = {str(resource.uri) for resource in await client.list_resources()}
        templates = {t.uri_template for t in await client.list_resource_templates()}
    assert tools
    assert all(name.startswith("fit_") for name in tools), tools
    assert {resource_unit(uri) for uri in resources | templates} <= {"fit"}
    assert resources == set()
    assert templates == {
        "spectrafit://fit/result/{content_id}/{page}",
        "spectrafit://fit/output-schema/{tool}",
    }
    async with Client(build_server(), mode=mode) as client:
        every = {tool.name for tool in await client.list_tools()}
    assert tools == {name for name in every if name.startswith("fit_")}


async def test_units_filter_the_resources_by_their_uri_prefix(
    monkeypatch: pytest.MonkeyPatch, mode: Mode
) -> None:
    server = _served(monkeypatch, ["--units", "report", "--units", "model,"])
    async with Client(server, mode=mode) as client:
        tools = {tool.name for tool in await client.list_tools()}
        resources = {str(resource.uri) for resource in await client.list_resources()}
        templates = await client.list_resource_templates()
    assert {name.partition("_")[0] for name in tools} == {"report", "model"}
    assert resources == {
        "spectrafit://model/kernels",
        "spectrafit://report/methods",
        "spectrafit://report/methods-facts",
    }
    assert {t.uri_template for t in templates} == {
        "spectrafit://model/result/{content_id}/{page}",
        "spectrafit://report/result/{content_id}/{page}",
        "spectrafit://model/output-schema/{tool}",
        "spectrafit://report/output-schema/{tool}",
    }


def test_an_unknown_unit_is_refused_naming_the_valid_ones(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("fastmcp.FastMCP.run", lambda _self: pytest.fail("must not serve"))
    text = _refused(capsys, ["--units", "fit,prepare"])
    assert "--units names no unit prefix 'prepare'" in text
    assert VALID in text
    assert "names no unit." in _refused(capsys, ["--units", " , "])
    assert "--units <prefix,...>" in _refused(capsys, ["--units"])


@given(st.sets(st.sampled_from(sorted(PREFIX_UNIT)), min_size=1))
def test_parse_units_returns_the_units_of_the_prefixes_given(prefixes: set[str]) -> None:
    units = parse_units([",".join(sorted(prefixes))])
    assert units == frozenset(PREFIX_UNIT[prefix] for prefix in prefixes)


def test_parse_units_refusal_is_typed() -> None:
    with pytest.raises(UnitSelectionError) as refused:
        parse_units(["fit", "nope"])
    assert refused.value.next_step == f"use one or more of {VALID}"


async def test_the_default_list_stays_within_the_budget(mode: Mode) -> None:
    async with Client(build_server(), mode=mode) as client:
        names = [tool.name for tool in await client.list_tools()]
    assert MAX_LISTED_TOOLS == 120
    assert len(names) <= MAX_LISTED_TOOLS
    check_tool_budget(names)


async def test_exceeding_the_budget_names_the_units_responsible(mode: Mode) -> None:
    async with Client(build_server(), mode=mode) as client:
        names = [tool.name for tool in await client.list_tools()]
    counts = tools_per_prefix(names)
    assert sum(count for _, count in counts) == len(names)
    assert [count for _, count in counts] == sorted((count for _, count in counts), reverse=True)
    limit = len(names) - 1
    with pytest.raises(ToolBudgetError) as refused:
        check_tool_budget(names, limit=limit)
    message = str(refused.value)
    assert f"lists {len(names)} tools, more than {limit}" in message
    for prefix, count in counts:
        assert f"{prefix} {count}" in message
    largest, _ = counts[0]
    assert message.index(f"({largest} ") < message.index(f" {counts[-1][0]} ")
    check_tool_budget(names, limit=len(names))


def test_tools_per_prefix_breaks_ties_by_prefix() -> None:
    names = ["prep_a", "fit_a", "prep_b", "fit_b", "model_a"]
    assert tools_per_prefix(names) == (("fit", 2), ("prep", 2), ("model", 1))


type Schema = dict[str, JsonValue]
_SCHEMA: Final = TypeAdapter(Schema)


async def _sent(mode: Mode, *, output_schemas: bool = False) -> dict[str, Schema]:
    """Give each listed tool as the JSON object the server sends.

    Returns:
        dict[str, Schema]: The tool objects by name.
    """
    async with Client(build_server(output_schemas=output_schemas), mode=mode) as client:
        tools = await client.list_tools()
    return {t.name: t.model_dump(mode="json", by_alias=True, exclude_none=True) for t in tools}


def _bytes(value: JsonValue) -> int:
    return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode())


async def test_the_default_list_stays_within_the_byte_budget(
    monkeypatch: pytest.MonkeyPatch, mode: Mode
) -> None:
    """Every tool counts, those of a missing extra too: at most 1 MB."""
    monkeypatch.setattr(_generator, "extra_available", lambda _extra: True)
    sizes = {name: _bytes(tool) for name, tool in (await _sent(mode)).items()}
    assert MAX_LISTED_BYTES == 1_000_000
    assert len(sizes) > 50
    check_list_bytes(sizes)


def test_a_list_over_the_byte_budget_names_its_largest_tools() -> None:
    sizes = {"fit_a": 5, "fit_b": 30, "prep_a": 30, "read_a": 1, "show_a": 2, "show_b": 3}
    check_list_bytes(sizes, limit=72)
    check_list_bytes(sizes, limit=71)
    check_list_bytes({}, limit=0)
    with pytest.raises(ToolBudgetError) as refused:
        check_list_bytes(sizes, limit=70)
    message = str(refused.value)
    assert "takes 71 bytes, more than 70" in message
    assert "(largest: fit_b 30, prep_a 30, fit_a 5, show_b 3, show_a 2)" in message
    with pytest.raises(ToolBudgetError):
        check_list_bytes({"fit_a": MAX_LISTED_BYTES + 1})


def _constraints(node: JsonValue) -> JsonValue:
    """Drop what a JSON Schema validator ignores, read independently of the code under test.

    Returns:
        JsonValue: The schema without titles, descriptions and OpenAPI discriminators.
    """
    if isinstance(node, list):
        return [_constraints(item) for item in node]
    if not isinstance(node, dict):
        return node
    kept: Schema = {}
    for key, value in node.items():
        if key in {"properties", "$defs", "patternProperties"}:
            kept[key] = {n: _constraints(s) for n, s in _SCHEMA.validate_python(value).items()}
        elif key in {"default", "const", "enum", "examples"}:
            kept[key] = value
        elif key not in {"title", "description", "discriminator"}:
            kept[key] = _constraints(value)
    return kept


def _references(node: JsonValue) -> set[str]:
    if isinstance(node, list):
        return {name for item in node for name in _references(item)}
    if not isinstance(node, dict):
        return set()
    found: set[str] = {str(node["$ref"])} if isinstance(node.get("$ref"), str) else set()
    for item in node.values():
        found |= _references(item)
    return found


async def test_the_shorter_schemas_are_valid_and_accept_exactly_the_same(mode: Mode) -> None:
    sent = await _sent(mode, output_schemas=True)
    tools = generate_tools(registered_steps(), project=None, gate=ApprovalGate())
    assert {tool.name for tool in tools} == set(sent)
    for tool in tools:
        whole = FunctionTool.from_function(tool.handler, name=tool.name, output_schema=None)
        returned = _adapter._output_schema(  # noqa: SLF001  the schema before it is shortened
            tool.handler.__annotations__["return"]
        )
        assert returned is not None
        sides = (("inputSchema", whole.parameters), ("outputSchema", returned))
        for side, before in sides:
            schema = _SCHEMA.validate_python(sent[tool.name][side])
            Draft202012Validator.check_schema(schema)
            defined = _SCHEMA.validate_python(schema.get("$defs", {}))
            assert _references(schema) <= {f"#/$defs/{name}" for name in defined}, tool.name
            assert _constraints(schema) == _constraints(before), (tool.name, side)


async def test_a_view_describes_its_fields_and_its_commit_twin_points_to_it() -> None:
    sent = await _sent("auto")
    view = json.dumps(sent["fit_fit"]["inputSchema"])
    assert "Arctangent step" in view
    assert "Width: half width at half maximum of the derivative." in view
    assert "Attributes:" not in view
    assert '"description"' not in json.dumps(sent["fit_fit_commit"]["inputSchema"])
    assert str(sent["fit_fit_commit"]["description"]).endswith("fit_fit describes the fields.")


DOCSTRING: Final = """Fit a line. The rest is long.

More text.

Attributes:
    KIND (ClassVar[str]): No field of the schema.
    title (str): Its title; 1.5 of it. More.
    width (tuple[tuple[str, float], ...] | None): The width
        in eV. More.
    kind (Literal['line']): The constant.
    own (int): Not used, the field has a text.

Examples:
    word (str): No attribute."""

PLANTED: Final[Schema] = {
    "title": "Line",
    "description": DOCSTRING,
    "type": "object",
    "properties": {
        "title": {"title": "Title", "type": "string"},
        "description": {"type": "string"},
        "width": {"$ref": "#/$defs/Width"},
        "kind": {"const": "line"},
        "own": {"type": "integer", "description": "Its own text. All of it."},
        "word": {"enum": ["title"], "default": {"title": "kept", "description": "kept"}},
    },
    "$defs": {
        "Width": {"title": "Width", "description": "A width. Long.", "properties": {}},
        "Alias": {"title": "Other", "properties": {}},
    },
    "discriminator": {"propertyName": "kind"},
}


@pytest.mark.parametrize(
    ("prose", "own", "of_class", "titled"),
    [
        ("fields", "Its own text. All of it.", "Fit a line.", "Its title; 1.5 of it."),
        ("none", None, None, None),
    ],
)
def test_only_the_texts_of_a_schema_are_shortened(
    prose: Prose, own: str | None, of_class: str | None, titled: str | None
) -> None:
    found = compact_schema(PLANTED, prose)
    fields = _SCHEMA.validate_python(found["properties"])

    def text(name: str) -> JsonValue:
        return _SCHEMA.validate_python(fields[name]).get("description")

    assert found.get("description") == of_class
    assert (text("own"), text("title")) == (own, titled)
    assert text("width") == ("The width in eV." if prose == "fields" else None)
    assert (text("kind"), text("word"), text("description")) == (None, None, None)
    assert found["title"] == "Line"
    assert fields["word"] == {
        "enum": ["title"],
        "default": {"title": "kept", "description": "kept"},
    }
    width: Schema = {"properties": {}}
    if prose != "none":
        width["description"] = "A width."
    assert found["$defs"] == {"Width": width, "Alias": {"title": "Other", "properties": {}}}
    assert "discriminator" not in found
    assert _constraints(found) == _constraints(PLANTED)


_NAMES: Final = st.sampled_from(["title", "description", "discriminator", "default", "a", "kind"])
_LEAVES: Final = st.sampled_from(["string", "number", "null"]).map(
    lambda kind: {"type": kind, "title": "T", "description": "One. Two."}
)
_SCHEMAS: Final = st.recursive(
    _LEAVES,
    lambda inner: st.one_of(
        st.builds(
            lambda fields, text: {
                "type": "object",
                "title": "a",
                "description": text,
                "properties": fields,
            },
            st.dictionaries(_NAMES, inner, max_size=4),
            st.sampled_from(["One. Two.", DOCSTRING, ""]),
        ),
        inner.map(lambda item: {"type": "array", "items": item}),
        st.lists(inner, min_size=1, max_size=3).map(lambda items: {"anyOf": items}),
    ),
    max_leaves=12,
)


@given(_SCHEMAS, st.sampled_from(["fields", "none"]))
@settings(deadline=None)
def test_shortening_keeps_the_constraints_and_is_stable(schema: Schema, prose: Prose) -> None:
    before = json.dumps(schema)
    found = compact_schema(schema, prose)
    assert _constraints(found) == _constraints(schema)
    assert compact_schema(found, prose) == found
    assert json.dumps(schema) == before
