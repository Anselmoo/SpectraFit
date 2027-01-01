"""Launch of the MCP server and its binding to one project root.

- The stdio subprocess started with ``--project <tmp>`` lists the generated tools; unbound, a
  tool that names a stored document refuses with "no project is open" and a next step.
- Over 50 generated path arguments (relative ``..``, absolute, through a link) no file outside the
  root is written, nothing is read, and every call is refused (STRICT refuses every outside path).
- The registration command of ``spectrafit/mcp/README.md`` is run against the in-memory client.
"""

import asyncio
import hashlib
import shlex
import sys
from pathlib import Path
from typing import ClassVar, Final, override

import pytest
from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from fastmcp.exceptions import ToolError
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict, JsonValue

import spectrafit
from spectrafit.mcp import _adapter, build_server
from spectrafit.mcp._generator import generate_tools
from spectrafit.project.approval import ApprovalGate
from spectrafit.project.session import ProjectSession, init_project, open_project
from spectrafit.steps import Door, FetchDocument, Step, Unit, registered_steps
from spectrafit.steps.paths import PathPolicy, ProjectPath

pytestmark = [pytest.mark.anyio]

README: Final = Path(spectrafit.__file__).resolve().parent / "mcp" / "README.md"
REGISTRATION: Final = "claude mcp add spectrafit -- uv run python -m spectrafit.mcp --project ."
SOURCE: Final = "sha256:" + "0" * 64


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _project(root: Path) -> Path:
    root.mkdir()
    init_project(root)
    return root


def _generated_names(project: ProjectSession | None) -> set[str]:
    return {
        t.name for t in generate_tools(registered_steps(), project=project, gate=ApprovalGate())
    }


async def test_the_stdio_server_bound_by_option_lists_the_generated_tools(tmp_path: Path) -> None:
    root = _project(tmp_path / "project")
    args = ["-m", "spectrafit.mcp", "--project", str(root)]
    async with Client(StdioTransport(command=sys.executable, args=args), mode="auto") as client:
        names = {tool.name for tool in await client.list_tools()}
        status = await client.read_resource("spectrafit://project/status")
    assert names == _generated_names(open_project(root, policy=PathPolicy.STRICT))
    assert '"root_name":"project"' in str(getattr(status[0], "text", ""))


async def test_unbound_a_tool_that_names_a_stored_document_refuses_with_a_next_step() -> None:
    step: dict[str, JsonValue] = {
        "source": SOURCE,
        "methods": [{"method": "value_range", "hi": 1.0}],
        "reason": "clip",
    }
    async with Client(build_server(), mode="legacy") as client:
        with pytest.raises(ToolError) as refused:
            await client.call_tool("prep_mask", {"step": step})
    text = str(refused.value)
    assert "no project is open" in text
    assert "Next step: open the project" in text


class _Read(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str


class _ReadsFile(Step):
    """A planted step that names a file and reads it; its commit appends one operation."""

    unit: ClassVar[Unit] = "report"
    kind: ClassVar[str] = "launch_reads_file"
    summary: ClassVar[str] = "Read one project file."
    output_model: ClassVar[type[BaseModel]] = _Read
    entered: ClassVar[list[str]] = []

    file: ProjectPath

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Read:
        del fetch, door
        _ReadsFile.entered.append(self.file.given)
        return _Read(text=self.file.path.read_text())


def _tree(folder: Path) -> dict[str, str]:
    return {
        path.relative_to(folder).as_posix(): (
            hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "folder"
        )
        for path in sorted(folder.rglob("*"))
        if not path.is_symlink()
    }


_NAMES: Final = st.sampled_from(["outside.dat", "x.py", "conftest.py", "a b.txt", "new"])
_PARTS: Final = st.lists(st.sampled_from(["..", "raw", "x"]), min_size=0, max_size=3)


def _escaping(ups: int, parts: list[str], name: str) -> str:
    return "/".join(["..", *[".."] * ups, *parts, name])


def _through_link(parts: list[str], name: str) -> str:
    return "/".join(["link", *parts, name])


def _outside_paths(root: Path, outside: Path) -> st.SearchStrategy[str]:
    def absolute(name: str) -> str:
        return str(outside / name)

    def absolute_inside(name: str) -> str:
        return str(root / "raw" / name)

    strategies: list[st.SearchStrategy[str]] = [
        st.builds(_escaping, st.integers(0, 2), _PARTS, _NAMES),
        _NAMES.map(absolute),
        _NAMES.map(absolute_inside),
        st.builds(_through_link, _PARTS, _NAMES),
    ]
    return st.one_of(strategies)


def test_no_outside_path_argument_writes_or_reads_outside_the_root(tmp_path: Path) -> None:
    root = _project(tmp_path / "project")
    (root / "raw").mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "outside.dat").write_text("OUTSIDE")
    (root / "link").symlink_to(outside, target_is_directory=True)
    session = open_project(root, policy=PathPolicy.STRICT)
    gate = ApprovalGate(agent_commits=True)
    server = build_server(steps=(_ReadsFile,), project=session, gate=gate)
    before_outside, before_root = _tree(outside), _tree(root)

    async def calls(given: str) -> list[str]:
        step: dict[str, JsonValue] = {"file": given}
        refusals: list[str] = []
        async with Client(server, mode="legacy") as client:
            for name, arguments in (
                ("report_launch_reads_file", {"step": step}),
                ("report_launch_reads_file_commit", {"step": step}),
                ("report_launch_reads_file_commit", {"step": step, "confirm_token": "x"}),
            ):
                try:
                    await client.call_tool(name, arguments)
                except ToolError as error:
                    refusals.append(str(error))
        return refusals

    @settings(
        max_examples=50,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
    )
    @given(given=_outside_paths(root, outside))
    def check(given: str) -> None:
        refusals = asyncio.run(calls(given))
        assert len(refusals) == 3, (given, refusals)
        assert _ReadsFile.entered == [], given
        assert _tree(outside) == before_outside, given
        assert _tree(root) == before_root, given

    check()
    assert session.operations.entries() == ()
    assert gate.pending_count == 0


def _documented_command() -> str:
    lines = README.read_text(encoding="utf-8").splitlines()
    (command,) = [line.strip() for line in lines if line.strip().startswith("claude mcp add")]
    return command


@pytest.mark.structural
async def test_registration_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    command = _documented_command()
    assert command == REGISTRATION
    words = shlex.split(command)
    server_argv = words[words.index("--") + 1 :]
    assert server_argv[:4] == ["uv", "run", "python", "-m"]
    assert server_argv[4] == "spectrafit.mcp"
    root = _project(tmp_path / "project")
    monkeypatch.chdir(root)
    monkeypatch.delenv("SPECTRAFIT_PROJECT", raising=False)
    served: list[ProjectSession | None] = []

    class _Served:
        def run(self, *, show_banner: bool) -> None:
            assert not show_banner

    def capture(
        *,
        project: ProjectSession | None,
        gate: ApprovalGate,
        units: frozenset[Unit] | None,
        output_schemas: bool,
    ) -> _Served:
        assert not gate.agent_commits
        assert not output_schemas
        assert units is None
        served.append(project)
        return _Served()

    monkeypatch.setattr(_adapter, "build_server", capture)
    _adapter.serve(server_argv[5:])
    (session,) = served
    assert session is not None
    assert session.project.root == root.resolve()
    monkeypatch.undo()
    async with Client(build_server(project=session), mode="legacy") as client:
        names = {tool.name for tool in await client.list_tools()}
    assert names == _generated_names(session)
