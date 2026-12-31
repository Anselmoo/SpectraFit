"""The nine MCP prompts and the bounds on their untrusted arguments.

An MCP prompt argument carries only a name, a description and `required` on the wire, so each
listed prompt also carries the typed JSON Schema of its arguments in its `_meta` under
`ARGUMENT_SCHEMA_KEY`; unknown and non-text arguments are refused, and the
library renders the message.
Rendered with its example arguments, each prompt names at least one listed tool or
resource and none that the server does not list.
"""

import ast
import re
from pathlib import Path
from typing import Final, Literal

import pytest
from fastmcp import Client
from fastmcp.client.transports import FastMCPTransport
from fastmcp.exceptions import MCPError

import spectrafit
from spectrafit.errors import SchemaError
from spectrafit.mcp import build_server
from spectrafit.mcp._generator import parse_units
from spectrafit.mcp._models import ToolStatus
from spectrafit.mcp._prompts import (
    ARGUMENT_SCHEMA_KEY,
    MAX_ARGUMENT_LENGTH,
    MAX_ECHO,
    PROMPTS,
    RESOURCE_PATTERN,
    TOOL_PATTERN,
    PromptSpec,
    listed_prompts,
    render_prompt,
)
from spectrafit.mcp._resources import TOOL_STATUS_URI

pytestmark = [pytest.mark.anyio]

type Mode = Literal["legacy", "auto"]
SRC: Final = Path(spectrafit.__file__).resolve().parent
NAMES: Final = (
    "folder_to_fit",
    "legacy_reanalysis",
    "model_space_ranking",
    "methods_section",
    "qc_before_fit",
    "method_break_audit",
    "literature_comparison",
    "reviewer_variant",
    "alternative_metrics",
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(params=["legacy", "auto"])
def mode(request: pytest.FixtureRequest) -> Mode:
    return "legacy" if request.param == "legacy" else "auto"


def _examples(spec: PromptSpec) -> dict[str, str]:
    return {argument.name: argument.example for argument in spec.arguments}


async def _rendered(client: Client[FastMCPTransport], spec: PromptSpec) -> str:
    result = await client.get_prompt(spec.name, _examples(spec))
    (message,) = result.messages
    return str(getattr(message.content, "text", ""))


async def test_the_server_lists_the_nine_prompts_with_text_arguments(mode: Mode) -> None:
    async with Client(build_server(), mode=mode) as client:
        prompts = {prompt.name: prompt for prompt in await client.list_prompts()}
    assert tuple(prompts) == NAMES
    for spec in PROMPTS:
        listed = prompts[spec.name]
        assert listed.description == spec.description
        assert [(a.name, a.required) for a in listed.arguments or []] == [
            (a.name, a.required) for a in spec.arguments
        ]
        assert all(a.description for a in listed.arguments or [])
        assert (listed.meta or {}).get(ARGUMENT_SCHEMA_KEY) == spec.argument_schema()


def test_each_argument_schema_types_every_argument_as_bounded_text() -> None:
    for spec in PROMPTS:
        schema = spec.argument_schema()
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        properties = schema["properties"]
        assert isinstance(properties, dict)
        assert list(properties) == [a.name for a in spec.arguments]
        for argument in spec.arguments:
            assert properties[argument.name] == {
                "type": "string",
                "maxLength": MAX_ARGUMENT_LENGTH,
                "description": argument.description,
            }
        assert schema["required"] == [a.name for a in spec.arguments if a.required]


async def test_each_rendered_prompt_names_only_listed_tools_and_resources(mode: Mode) -> None:
    async with Client(build_server(), mode=mode) as client:
        tools = {tool.name for tool in await client.list_tools()}
        resources = {str(r.uri) for r in await client.list_resources()}
        for spec in PROMPTS:
            text = await _rendered(client, spec)
            named_tools = set(TOOL_PATTERN.findall(text))
            named_resources = set(RESOURCE_PATTERN.findall(text))
            assert named_tools | named_resources, spec.name
            assert named_tools <= tools, (spec.name, named_tools - tools)
            assert named_resources <= resources, (spec.name, named_resources - resources)
            for value in _examples(spec).values():
                assert value in text


async def test_the_methods_prompt_and_the_methods_facts_resource_are_listed() -> None:
    async with Client(build_server(), mode="legacy") as client:
        prompts = {prompt.name for prompt in await client.list_prompts()}
        resources = {str(r.uri) for r in await client.list_resources()}
        text = await _rendered(client, next(p for p in PROMPTS if p.name == "methods_section"))
    assert "methods_section" in prompts
    assert "spectrafit://report/methods-facts" in resources
    assert "spectrafit://report/methods-facts" in text


def test_every_template_field_is_an_argument() -> None:
    for spec in PROMPTS:
        fields = set(re.findall(r"\{([a-z_]+)\}", spec.template))
        assert fields == {a.name for a in spec.arguments}, spec.name


async def test_a_prompt_whose_tools_are_missing_is_hidden_and_named_in_the_status() -> None:
    async with Client(build_server(steps=()), mode="legacy") as client:
        prompts = {prompt.name for prompt in await client.list_prompts()}
        (content,) = await client.read_resource(TOOL_STATUS_URI)
    status = ToolStatus.model_validate_json(str(getattr(content, "text", "")))
    hidden = {item.prompt: item.missing_tools for item in status.hidden_prompts}
    assert "folder_to_fit" not in prompts
    assert "prep_mask" in hidden["folder_to_fit"]
    assert prompts | set(hidden) == set(NAMES)
    assert prompts == {"methods_section"}  # it names resources only


async def test_the_prompt_for_a_folder_reads_and_stores_before_it_prepares_and_fits() -> None:
    """A new project holds no signal, so the first tools of the prompt are those that read."""
    spec = next(p for p in PROMPTS if p.name == "folder_to_fit")
    order = [
        name
        for name in spec.tools()
        if name.startswith(("read_", "prep_mask", "fit_fit", "project_c"))
    ]
    assert order == [
        "read_read",
        "read_read_commit",
        "prep_mask",
        "fit_fit",
        "fit_fit_commit",
        "project_commit_commit",
    ]
    assert spec.tools().index("fit_seed_peaks") < spec.tools().index("fit_fit")
    assert spec.tools().index("project_commit_commit") < spec.tools().index("report_build_report")
    steps = re.findall(r"^(\d)\. ", spec.template, re.MULTILINE)
    assert steps == ["1", "2", "3", "4", "5", "6"]


@pytest.mark.parametrize(
    ("units", "missing"),
    [
        ("read,prep,fit,report,project", ()),
        ("prep,fit,report,project", ("read_read", "read_read_commit")),
        ("read,prep,fit,report", ("project_commit_commit", "project_propose_action_commit")),
        ("read,prep,fit,project", ("report_build_report",)),
    ],
)
async def test_the_prompt_for_a_folder_is_hidden_without_one_of_its_units(
    units: str, missing: tuple[str, ...]
) -> None:
    async with Client(build_server(units=parse_units([units])), mode="legacy") as client:
        prompts = {prompt.name for prompt in await client.list_prompts()}
        tools = frozenset(tool.name for tool in await client.list_tools())
    assert ("folder_to_fit" in prompts) is not bool(missing)
    _, hidden = listed_prompts(tools)
    named = {item.prompt: item.missing_tools for item in hidden}
    assert named.get("folder_to_fit", ()) == missing


def test_listing_splits_by_the_live_tools() -> None:
    listed, hidden = listed_prompts(frozenset({"prep_mask", "fit_seed_peaks"}))
    assert "qc_before_fit" in {p.name for p in listed}
    assert "folder_to_fit" in {h.prompt for h in hidden}


@pytest.mark.parametrize(
    ("arguments", "problem"),
    [
        ({"source": "sha256:" + "ab" * 32, "path": "/etc/passwd"}, "has no argument 'path'"),
        ({}, "needs the argument source"),
        ({"source": 7}, "is not text"),
        ({"source": "x" * (MAX_ARGUMENT_LENGTH + 1)}, "is 257 characters long"),
    ],
)
def test_a_bad_argument_is_refused(arguments: dict[str, object], problem: str) -> None:
    spec = next(p for p in PROMPTS if p.name == "qc_before_fit")
    with pytest.raises(SchemaError, match=problem):
        render_prompt(spec, arguments)


def test_a_refusal_echoes_at_most_64_escaped_characters() -> None:
    spec = next(p for p in PROMPTS if p.name == "qc_before_fit")
    value = "\x1b[31m" + "y" * 1000
    with pytest.raises(SchemaError) as caught:
        render_prompt(spec, {"source": value})
    message = str(caught.value)
    assert "\x1b" not in message
    assert "y" * (MAX_ECHO + 1) not in message
    assert len(message) < 300
    long_key = "k" * 10_000
    with pytest.raises(SchemaError) as caught:
        render_prompt(spec, {long_key: "v"})
    assert "k" * (MAX_ECHO + 1) not in str(caught.value)


def test_control_characters_of_an_argument_are_written_escaped() -> None:
    spec = next(p for p in PROMPTS if p.name == "qc_before_fit")
    text = render_prompt(spec, {"source": "a\nb" + chr(0x202E) + "c\x00"})
    assert "a\\u000ab\\u202ec\\u0000" in text
    assert "\n" not in text.split("Check the signal ")[1].split(" before")[0]


async def test_a_bad_argument_over_the_wire_is_a_bounded_prompt_error() -> None:
    async with Client(build_server(), mode="legacy") as client:
        with pytest.raises(MCPError) as caught:
            await client.get_prompt("qc_before_fit", {"source": "z" * 5000})
    assert "z" * (MAX_ECHO + 1) not in str(caught.value)
    assert "at most 256 characters" in str(caught.value)


@pytest.mark.structural
def test_the_prompt_module_does_no_io_and_resolves_no_path() -> None:
    tree = ast.parse((SRC / "mcp" / "_prompts.py").read_text(encoding="utf-8"))
    imported = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import | ast.ImportFrom)
        for alias in (
            node.names if isinstance(node, ast.Import) else [ast.alias(node.module or "")]
        )
    }
    assert imported <= {"re", "unicodedata", "collections", "typing", "pydantic", "spectrafit"}
    calls = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert not calls & {"open", "exec", "eval", "compile", "__import__"}
