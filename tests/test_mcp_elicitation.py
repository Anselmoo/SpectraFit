"""Elicitation is a convenience on top of the confirm token; the server never samples.

FastMCP 4 has no sampling helper, and the MCP SDK's sampling request
(`ServerSession.create_message`, `Peer.sample`) is the only way left to reach it.
"""

import ast
import hashlib
import shutil
from pathlib import Path
from typing import Final, Literal, assert_never

import numpy as np
import pytest
from fastmcp import Client
from fastmcp.client.elicitation import ElicitationHandler, ElicitResult
from fastmcp.client.transports import FastMCPTransport
from fastmcp.exceptions import ToolError
from pydantic import JsonValue
from tests.agent_proposals import committed, file_proposal, file_tool_proposal
from tests.test_mcp_bounds import (
    COLLECTION,
    GOLDEN_FILE,
    HELD,
    OTHER,
    PREPARE,
    REFUSED,
    _Documents,
    _with_target,
    raw,
)

import spectrafit
from spectrafit.mcp import build_server
from spectrafit.mcp._generator import step_tool_names
from spectrafit.model.expression_check import ExpressionCheckStep
from spectrafit.project.approval import ApprovalGate
from spectrafit.project.operations import needs_person
from spectrafit.project.session import ProjectSession, init_project, open_project
from spectrafit.steps import registered_steps
from spectrafit.steps.paths import PathPolicy

pytestmark = [pytest.mark.anyio]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


SRC: Final = Path(spectrafit.__file__).resolve().parent
SAMPLING_CALLS: Final = frozenset({"create_message", "sample"})
SAMPLING_MODULES: Final = frozenset({"mcp.server.session", "mcp.shared.peer"})


def _sampling_uses(tree: ast.AST, *, calls: bool) -> list[str]:
    found: list[str] = []
    for node in ast.walk(tree):
        if (
            calls
            and isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in SAMPLING_CALLS
        ):
            found.append(f"call .{node.func.attr} at line {node.lineno}")
        if isinstance(node, ast.Import):
            found += [f"import {a.name}" for a in node.names if a.name in SAMPLING_MODULES]
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            if node.module in SAMPLING_MODULES:
                found.append(f"from {node.module}")
            found += [
                f"from {node.module} import {a.name}"
                for a in node.names
                if f"{node.module}.{a.name}" in SAMPLING_MODULES
            ]
    return found


def _scan() -> dict[str, list[str]]:
    hits: dict[str, list[str]] = {}
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        uses = _sampling_uses(tree, calls=True)
        if uses:
            hits[path.relative_to(SRC).as_posix()] = uses
    return hits


@pytest.mark.structural
def test_no_module_reaches_the_mcp_sampling_request() -> None:
    assert _scan() == {}


@pytest.mark.structural
@pytest.mark.parametrize(
    ("source", "calls", "expected"),
    [
        ("await ctx.session.create_message(m)", True, ["call .create_message at line 1"]),
        ("peer.sample(m)", True, ["call .sample at line 1"]),
        ("rng.sample(m)", False, []),
        ("import mcp.shared.peer", False, ["import mcp.shared.peer"]),
        ("from mcp.server.session import ServerSession", False, ["from mcp.server.session"]),
        ("from mcp.shared import peer", False, ["from mcp.shared import peer"]),
        ("from mcp.shared import exceptions", False, []),
    ],
)
def test_the_scan_finds_a_planted_sampling_use(
    source: str, *, calls: bool, expected: list[str]
) -> None:
    assert _sampling_uses(ast.parse(source), calls=calls) == expected


type Answer = Literal["accept", "decline", "cancel", "error", "false"]


def _handler(answer: Answer, asked: list[str]) -> ElicitationHandler:
    async def handle(
        message: str, response_type: type | None, params: object, context: object
    ) -> object:
        del response_type, params, context
        asked.append(message)
        match answer:
            case "accept":
                return ElicitResult(action="accept", content={"value": True})
            case "false":
                return ElicitResult(action="accept", content={"value": False})
            case "decline":
                return ElicitResult(action="decline")
            case "cancel":
                return ElicitResult(action="cancel")
            case "error":
                failure = "the client failed"
                raise RuntimeError(failure)
            case _:
                assert_never(answer)

    return handle


ARGUMENTS: Final[dict[str, JsonValue]] = {"step": {"expression": "x"}}
TOOL: Final = "model_expression_check_commit"


async def _dry(client: Client[FastMCPTransport], project: ProjectSession) -> dict[str, JsonValue]:
    file_proposal(project, ExpressionCheckStep(expression="x"))
    result = await client.call_tool(TOOL, ARGUMENTS)
    assert result.structured_content is not None
    return dict(result.structured_content)


@pytest.mark.parametrize("answer", ["decline", "cancel", "error", "false"])
async def test_a_declined_elicitation_issues_no_token_and_writes_nothing(
    mcp_project: ProjectSession, answer: Answer
) -> None:
    asked: list[str] = []
    gate = ApprovalGate()
    server = build_server(project=mcp_project, gate=gate)
    async with Client(server, mode="legacy", elicitation_handler=_handler(answer, asked)) as c:
        dry = await _dry(c, mcp_project)
    assert (dry["confirm_token"], dry["reason"]) == (None, "declined")
    assert gate.pending_count == 0
    assert committed(mcp_project) == ()
    (message,) = asked
    assert message.startswith("Approve the commit of expression_check")
    assert str(dry["plan_hash"])[7:19] in message


async def test_an_accepted_elicitation_without_a_token_writes_nothing(
    mcp_project: ProjectSession,
) -> None:
    asked: list[str] = []
    gate = ApprovalGate()
    server = build_server(project=mcp_project, gate=gate)
    async with Client(server, mode="legacy", elicitation_handler=_handler("accept", asked)) as c:
        dry = await _dry(c, mcp_project)
        assert isinstance(dry["confirm_token"], str)
        assert committed(mcp_project) == ()
        done = await c.call_tool(TOOL, {**ARGUMENTS, "confirm_token": dry["confirm_token"]})
    assert done.structured_content is not None
    assert done.structured_content["status"] == "committed"
    assert len(asked) == 1  # the commit call with the token asks nothing
    assert len(committed(mcp_project)) == 1


@pytest.mark.parametrize("mode", ["legacy", "auto"])
async def test_a_client_without_elicitation_gets_the_command_of_a_person_and_no_token(
    mcp_project: ProjectSession, mode: Literal["legacy", "auto"]
) -> None:
    gate = ApprovalGate()
    async with Client(build_server(project=mcp_project, gate=gate), mode=mode) as client:
        dry = await _dry(client, mcp_project)
        assert (dry["confirm_token"], dry["reason"]) == (None, "needs_person")
        assert f"accept-action {dry['proposal_id']} " in str(dry["next_step"])
        assert gate.pending_count == 0
        with pytest.raises(ToolError):
            await client.call_tool(TOOL, {**ARGUMENTS, "confirm_token": "forged"})
    assert committed(mcp_project) == ()


async def test_the_modern_era_counts_as_no_elicitation(mcp_project: ProjectSession) -> None:
    asked: list[str] = []
    server = build_server(project=mcp_project)
    async with Client(server, mode="auto", elicitation_handler=_handler("accept", asked)) as c:
        dry = await _dry(c, mcp_project)
    assert asked == []
    assert (dry["confirm_token"], dry["reason"]) == (None, "needs_person")


READ_TABLE: Final = "x,y,sigma\n" + "".join(f"{i}.0,{i % 7}.0,0.5\n" for i in range(64))


def _small_project(root: Path) -> tuple[ProjectSession, _Documents]:
    """Make a small project that holds what the commit tools are called on.

    Args:
        root (Path): An empty folder.

    Returns:
        tuple[ProjectSession, _Documents]: The bound project and the ids of its signals.
    """
    init_project(root)
    session = open_project(root, policy=PathPolicy.STRICT)
    x = np.linspace(-10.0, 90.0, 401)
    values = 5.0 * np.exp(-((x - 30.0) ** 2) / 8.0) + 0.5 * np.sin(x)
    sigma = np.full(x.size, 0.1)
    first = raw(x, values, sigma, axis_unit="ps", value_unit="mOD")
    second = raw(x, values + 1.0, sigma, axis_unit="ps", value_unit="mOD")
    velocity = np.linspace(-10.0, 10.0, 401)
    sample, iron = (
        raw(velocity, values + level, sigma, axis_unit="mm/s", value_unit="counts")
        for level in (100.0, 200.0)
    )
    held = _Documents(
        source=session.store.put(first),
        other=session.store.put(second),
        sample=session.store.put(sample),
        iron=session.store.put(iron),
    )
    (root / GOLDEN_FILE).write_text(READ_TABLE, encoding="ascii")
    shutil.copyfile(Path(__file__).parents[1] / "uv.lock", root / "uv.lock")
    spectrafit.new_collection(name=COLLECTION, members=(held.source, held.other), project=session)
    return session, held


def _step_of(tool: str, held: _Documents) -> dict[str, JsonValue]:
    """Give the ``step`` argument a commit tool is called with.

    Args:
        tool (str): The commit tool.
        held (_Documents): The signals of the project.

    Returns:
        dict[str, JsonValue]: The step of the budget table; for a tool it has none for, an empty
            step, which the tool refuses.
    """
    base = tool.removesuffix("_commit")
    if base in HELD:
        return HELD[base](held)
    if base in REFUSED:
        return REFUSED[base]
    make = {**PREPARE, **OTHER}.get(base)
    return {} if make is None else make(held.source, held.other)


def _files(root: Path) -> dict[str, str]:
    """Give the content of every file of a project, so that any write shows.

    Args:
        root (Path): The project folder.

    Returns:
        dict[str, str]: The SHA-256 of each file by its path.
    """
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix != ".lock-held"
    }


COMMIT_TOOLS: Final = tuple(
    sorted(tool for step in registered_steps() for tool in step_tool_names(step)[1:])
)
"""Every approval-requiring tool of the server: the commit twin of each step that writes."""
REFUSING: Final = frozenset(
    f"{name}_commit"
    for name in (
        "project_commit",
        "project_replay",
        "project_select_claim",
        "report_close_report",
        "report_write_report",
    )
)
"""Commit tools whose dry run refuses on the small project: it holds no committed fit
they could act on. No question reaches the client; nothing may be written."""


UNFILEABLE: Final = frozenset({"report_close_report_commit"})
"""Commit tools called with a step that is no valid step, so no proposal of it can be filed."""


ON_A_PROPOSAL: Final = frozenset(
    {"project_reject_action_commit", "project_discard_proposal_commit"}
)
"""Commit tools whose step names an open proposal, which `_with_target` files first. Every other
tool keeps its step, so no second server is built for it; a tool missing here refuses its step,
which fails the test."""


@pytest.mark.parametrize("client_kind", ["declines", "cannot_elicit"])
@pytest.mark.parametrize("tool", COMMIT_TOOLS)
async def test_no_commit_tool_writes_without_a_confirm_token(
    tool: str, client_kind: Literal["declines", "cannot_elicit"], tmp_path: Path
) -> None:
    session, held = _small_project(tmp_path)
    step = _step_of(tool, held)
    asked: list[str] = []
    gate = ApprovalGate()
    handler = _handler("decline", asked) if client_kind == "declines" else None
    server = build_server(project=session, gate=gate)
    if tool in ON_A_PROPOSAL:
        async with Client(build_server(project=session), mode="legacy") as setup:
            step = await _with_target(setup, session, tool, step)
    if tool not in UNFILEABLE:
        file_tool_proposal(session, tool, step)
    async with Client(server, mode="legacy", elicitation_handler=handler) as client:
        before = _files(session.project.root)
        dry = await client.call_tool(tool, {"step": step}, raise_on_error=False)
        forged = await client.call_tool(
            tool, {"step": step, "confirm_token": "forged"}, raise_on_error=False
        )
    assert _files(session.project.root) == before
    assert forged.is_error
    if dry.is_error:
        assert asked == []
        assert tool in REFUSING, dry.content
        return
    assert tool not in REFUSING
    assert dry.structured_content is not None
    if client_kind == "declines":
        assert len(asked) == 1
        assert (dry.structured_content["confirm_token"], gate.pending_count) == (None, 0)
    else:
        step_cls = next(c for c in registered_steps() if tool in step_tool_names(c))
        waits = dry.structured_content["reason"] == "needs_person"
        assert waits is needs_person(step_cls)
        assert (dry.structured_content["confirm_token"] is None) is waits


async def test_the_methods_prompt_and_the_methods_facts_resource_are_listed() -> None:
    async with Client(build_server()) as client:
        prompts = {prompt.name for prompt in await client.list_prompts()}
        resources = {str(resource.uri) for resource in await client.list_resources()}
    assert "methods_section" in prompts
    assert "spectrafit://report/methods-facts" in resources
