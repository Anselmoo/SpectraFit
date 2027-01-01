"""Agent code at the MCP door is only ever a proposal.

`project_propose_code` stores the code as a raw blob inside `.spectrafit/` and writes nothing else;
promote has no MCP tool, and no text any generated door returns names a promoting call. Nothing in
SpectraFit runs, imports, compiles or parses a proposal.
"""

import ast
import builtins
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest
from fastmcp import Client
from fastmcp.client.transports import FastMCPTransport
from fastmcp.exceptions import ToolError
from pydantic import JsonValue
from tests.agent_proposals import file_tool_proposal

import spectrafit
from spectrafit.mcp import build_server
from spectrafit.project.approval import ApprovalGate
from spectrafit.project.session import ProjectSession

pytestmark = [pytest.mark.anyio]

SRC: Final = Path(spectrafit.__file__).resolve().parent
PROPOSE: Final = "project_propose_code"
DISCARD: Final = "project_discard_proposal"
CODE: Final = "import numpy as np\n\n\ndef baseline(x):\n    return np.polyval([1.0, 0.0], x)\n"
STEP: Final[dict[str, JsonValue]] = {"code": CODE, "missing_kind": "polynomial_baseline_from_file"}
PROMOTING: Final = (
    "promote_code",
    "PromoteCode",
    "_write_promoted",
    "promote_display",
    "commit_step",
    "HumanApproval",
    "--yes",
    "door=",
)
"""What no text of a generated door may name: a promoting call, Step name or argument."""


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _outside_state(root: Path) -> set[str]:
    return {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and ".spectrafit" not in p.parts
    }


class _Spies:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[str] = []
        for owner, name in (
            (builtins, "exec"),
            (builtins, "eval"),
            (builtins, "compile"),
            (subprocess, "Popen"),
            (os, "system"),
        ):
            monkeypatch.setattr(owner, name, self._spy(name, getattr(owner, name)))

    def _spy(self, name: str, real: Callable[..., object]) -> Callable[..., object]:
        def spy(*args: object, **kwargs: object) -> object:
            if any(CODE in str(arg) for arg in (*args, *kwargs.values())):
                self.calls.append(name)
            return real(*args, **kwargs)

        return spy


def _texts(value: JsonValue) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for item in value.values() for text in _texts(item)]
    if isinstance(value, list):
        return [text for item in value for text in _texts(item)]
    return []


async def _call(
    client: Client[FastMCPTransport], name: str, step: JsonValue, token: str | None = None
) -> dict[str, JsonValue]:
    arguments: dict[str, JsonValue] = {"step": step}
    if token is not None:
        arguments["confirm_token"] = token
    result = await client.call_tool(name, arguments)
    assert result.structured_content is not None
    return dict(result.structured_content)


async def test_a_proposal_writes_only_inside_the_state_folder_and_runs_nothing(
    mcp_project: ProjectSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = mcp_project.project.root
    file_tool_proposal(mcp_project, PROPOSE, STEP)
    before = _outside_state(root)
    async with Client(
        build_server(project=mcp_project, gate=ApprovalGate(agent_commits=True)), mode="legacy"
    ) as client:
        spies = _Spies(monkeypatch)
        view = await _call(client, PROPOSE, STEP)
        dry = await _call(client, f"{PROPOSE}_commit", STEP)
        token = dry["confirm_token"]
        assert isinstance(token, str)
        done = await _call(client, f"{PROPOSE}_commit", STEP, token)
        monkeypatch.undo()
    assert spies.calls == []
    assert done["status"] == "committed"
    assert _outside_state(root) == before
    proposal_id = view["proposal_id"]
    assert isinstance(proposal_id, str)
    assert (root / ".spectrafit" / "proposals" / proposal_id[:2] / proposal_id).is_file()


async def test_promote_has_no_mcp_tool_and_no_door_text_names_a_promoting_call(
    mcp_project: ProjectSession,
) -> None:
    gate = ApprovalGate(agent_commits=True)
    texts: list[str] = []
    file_tool_proposal(mcp_project, PROPOSE, STEP)
    async with Client(build_server(project=mcp_project, gate=gate), mode="legacy") as client:
        tools = await client.list_tools()
        assert [tool.name for tool in tools if "promote" in tool.name] == []
        texts += [tool.description or "" for tool in tools]
        view = await _call(client, PROPOSE, STEP)
        texts += _texts(view)
        dry = await _call(client, f"{PROPOSE}_commit", STEP)
        texts += _texts(dry)
        token = dry["confirm_token"]
        assert isinstance(token, str)
        texts += _texts(await _call(client, f"{PROPOSE}_commit", STEP, token))
        steps: list[JsonValue] = [{"proposal_id": "0" * 64}, {"proposal_id": view["proposal_id"]}]
        for step in steps:
            try:
                texts += _texts(await _call(client, f"{DISCARD}_commit", step))
            except ToolError as error:
                texts.append(str(error))
        bad: list[JsonValue] = [
            {"code": "x = '\x1b'\n", "missing_kind": "k"},
            {"code": "x", "missing_kind": "mask"},
        ]
        for step in bad:
            with pytest.raises(ToolError) as refused:
                await _call(client, PROPOSE, step)
            texts.append(str(refused.value))
        texts += [prompt.description or "" for prompt in await client.list_prompts()]
    assert "sf project promote-code" in "\n".join(_texts(view))
    hits = [(text, word) for text in texts for word in PROMOTING if word in text]
    assert hits == []


@pytest.mark.parametrize(
    ("kind", "tool"),
    [
        ("mask", "prep_mask"),
        ("smooth", "prep_smooth"),
        ("expression_check", "model_expression_check"),
    ],
)
async def test_free_code_for_a_registered_task_is_refused_with_a_recipe(
    mcp_project: ProjectSession, kind: str, tool: str
) -> None:
    async with Client(
        build_server(project=mcp_project, gate=ApprovalGate(agent_commits=True)), mode="legacy"
    ) as client:
        with pytest.raises(ToolError, match=f"use the tool {tool} in a recipe"):
            await _call(client, PROPOSE, {"code": CODE, "missing_kind": kind})
    assert not (mcp_project.project.root / ".spectrafit" / "proposals").exists()


_FORBIDDEN_CALLS: Final = frozenset(
    {"exec", "eval", "compile", "__import__", "import_module", "run_path", "run_module", "parse"}
)
_FORBIDDEN_MODULES: Final = frozenset({"subprocess", "importlib", "runpy", "ast", "code"})


def _execution_uses(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else node.func.attr
                if isinstance(node.func, ast.Attribute)
                else ""
            )
            if name in _FORBIDDEN_CALLS:
                found.append(f"call {name}")
        if isinstance(node, ast.Import):
            found += [f"import {a.name}" for a in node.names if a.name in _FORBIDDEN_MODULES]
        if isinstance(node, ast.ImportFrom) and (node.module or "") in _FORBIDDEN_MODULES:
            found.append(f"from {node.module}")
    return found


@pytest.mark.structural
def test_no_proposal_or_promote_module_runs_imports_compiles_or_parses_code() -> None:
    names = ("proposals.py", "promote.py", "operations.py")
    assert {name: _execution_uses(SRC / "project" / name) for name in names} == {
        name: [] for name in names
    }


@pytest.mark.structural
def test_the_scan_finds_a_planted_execution(tmp_path: Path) -> None:
    planted = tmp_path / "planted.py"
    planted.write_text("import subprocess\nexec(code)\nast.parse(code)\n")
    assert _execution_uses(planted) == ["import subprocess", "call exec", "call parse"]
