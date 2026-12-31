"""`sf.commit` from a notebook: store what replays, or name the step that refused it.

Most cells run in an IPython `InteractiveShell`, each with its own cell id, as a Jupyter front
end passes them to its kernel. The fixture notebook runs in a real kernel under
``jupyter nbconvert --execute``, which is `nbclient`; `nbclient` passes no cell id, so that run
says nothing about ``stale`` marks.
`sf.commit` itself replays the lineage in a fresh process.
"""

import importlib
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Final, Protocol, runtime_checkable

import numpy as np
import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule
from pydantic import BaseModel, ConfigDict, JsonValue
from tests.agent_proposals import file_tool_proposal
from traitlets.config import Config

from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.mcp import build_server
from spectrafit.notebook._cells import CellRuns
from spectrafit.project import operations
from spectrafit.project.approval import ApprovalGate
from spectrafit.project.commit import Storing, commit_result
from spectrafit.project.hashing import content_hash
from spectrafit.project.identities import new_run_id, result_digest
from spectrafit.project.ledger import RunEntry, RunLedger
from spectrafit.project.recipe import Lineage, Workspace, lineage_of
from spectrafit.project.registry import REGISTRY
from spectrafit.project.replay import ReplayReport, replay_fresh
from spectrafit.project.session import PROJECT_ENV, ProjectSession, init_project, open_project
from spectrafit.project.tiers import PreparedSignal
from spectrafit.schema import Document
from spectrafit.steps.paths import PathPolicy


class _Done(Protocol):
    error_in_exec: BaseException | None

    def raise_error(self) -> None:
        """Raise what the cell raised."""


class _Formatter(Protocol):
    def format(self, obj: object) -> tuple[dict[str, JsonValue], dict[str, JsonValue]]:
        """Give the mime bundle of an object and its metadata."""


@runtime_checkable
class InteractiveShell(Protocol):
    """What these tests use of IPython's shell, which no dependency of ours declares."""

    user_ns: dict[str, object]

    @property
    def display_formatter(self) -> _Formatter | None:
        """The formatter that makes a mime bundle."""

    def run_cell(self, raw_cell: str, *, cell_id: str) -> _Done:
        """Run one cell."""


SETUP: Final = """
import spectrafit as sf
from spectrafit.prep.mask import Ranges, XRange
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.steps.paths import ProjectPath
%load_ext spectrafit.notebook
project = sf.open_project(ROOT)
options = ColumnsOptions(
    table=TableFormat(delimiter=",", header_rows=1), axis_unit="eV", value_unit="a.u."
)
signals = sf.read(path=ProjectPath.model_validate("one.csv"), options=options, project=project)
runs = 0
"""
CELL_2: Final = """
runs += 1
edge = Ranges(ranges=(XRange(lo=36.0 - runs, hi=39.0),))
masked = sf.mask(source=signals.content_ids[0], methods=(edge,), reason="edge", project=project)
"""
CELL_3: Final = """
low = Ranges(ranges=(XRange(lo=0.0, hi=2.0),))
downstream = sf.mask(source=masked.content_id, methods=(low,), reason="low", project=project)
"""
CELL_4: Final = "done = sf.commit(target=downstream.content_id, project=project)\n"
CELLS: Final = {"c1": SETUP, "c2": CELL_2, "c3": CELL_3, "c4": CELL_4}


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A project holding ``one.csv``: 40 points of an axis column and a value column.

    Returns:
        Path: The initialised project folder.
    """
    folder = tmp_path / "project"
    folder.mkdir()
    rows = [f"{x:.1f},{1.0 + x:.1f}" for x in np.arange(40.0)]
    (folder / "one.csv").write_text("x,a\n" + "\n".join(rows) + "\n", encoding="utf-8")
    init_project(folder)
    return folder


@pytest.fixture
def shell(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[InteractiveShell]:
    """A shell of its own, whose profile and history stay out of the user's home.

    Yields:
        InteractiveShell: The shell, with ``ROOT`` naming the project folder.
    """
    monkeypatch.setenv("IPYTHONDIR", str(tmp_path / "ipython"))
    shell_class = importlib.import_module("IPython.core.interactiveshell").InteractiveShell
    shell_class.clear_instance()
    kernel = shell_class.instance(config=Config({"HistoryManager": {"enabled": False}}))
    assert isinstance(kernel, InteractiveShell)
    kernel.user_ns["ROOT"] = root
    yield kernel
    shell_class.clear_instance()


def _cell(shell: InteractiveShell, cell_id: str, code: str | None = None) -> None:
    done = shell.run_cell(CELLS[cell_id] if code is None else code, cell_id=cell_id)
    done.raise_error()


def _id(shell: InteractiveShell, name: str) -> str:
    content_id: object = getattr(shell.user_ns[name], "content_id", None)
    assert isinstance(content_id, str)
    return content_id


def _view(shell: InteractiveShell, name: str) -> str:
    formatter = shell.display_formatter
    assert formatter is not None
    data, _ = formatter.format(shell.user_ns[name])
    return str(data["text/plain"])


def _project(shell: InteractiveShell) -> ProjectSession:
    project = shell.user_ns["project"]
    assert isinstance(project, ProjectSession)
    return project


class _Output(BaseModel):
    """One output of an executed cell, as far as these tests read it."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    output_type: str
    text: str | tuple[str, ...] = ""


class _Cell(BaseModel):
    """One executed code cell."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    outputs: tuple[_Output, ...]


class _Notebook(BaseModel):
    """An executed notebook."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    cells: tuple[_Cell, ...]


def _execute(sources: tuple[str, ...], folder: Path) -> tuple[str, ...]:
    """Run a notebook of code cells in one kernel with ``jupyter nbconvert --execute``.

    Jupyter's own folders lie under ``folder``, so no kernel or setting of the user is read.

    Args:
        sources (tuple[str, ...]): The source of each cell, in the order to run.
        folder (Path): Where the notebook and its executed copy are written.

    Returns:
        tuple[str, ...]: What each cell printed, stripped.
    """
    notebook: dict[str, JsonValue] = {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": source,
            }
            for source in sources
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    fixture = folder / "order.ipynb"
    fixture.write_text(json.dumps(notebook), encoding="utf-8")
    environment = dict(os.environ)
    for name in ("JUPYTER_CONFIG_DIR", "JUPYTER_DATA_DIR", "JUPYTER_RUNTIME_DIR", "IPYTHONDIR"):
        environment[name] = str(folder / name.lower())
    command = (sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute")
    finished = subprocess.run(  # noqa: S603  the locked environment's jupyter on a file of this test
        (*command, "--output", "executed.ipynb", str(fixture)),
        capture_output=True,
        check=False,
        cwd=folder,
        env=environment,
        stdin=subprocess.DEVNULL,
        text=True,
        timeout=120,
    )
    assert finished.returncode == 0, finished.stderr
    executed = _Notebook.model_validate_json((folder / "executed.ipynb").read_bytes())
    return tuple(
        "".join("".join(out.text) for out in cell.outputs if out.output_type == "stream").strip()
        for cell in executed.cells
    )


def test_a_notebook_run_1_2_3_2_4_with_nbclient_stores_what_replays(
    root: Path, tmp_path: Path
) -> None:
    """A commit refuses or stores a result that replays; this lineage is stored.

    The notebook holds the cells in the order run, so cell 2 stands twice. The result of cell 3
    rests on the signal cell 2 made first. Its recorded steps still make it after cell 2 ran
    again, so `sf.commit` stores it, and a replay here, apart from the one the commit ran,
    makes the same bytes.
    """
    shown_2 = CELL_2 + "print(masked.content_id)\n"
    _, first, target, again, committed = _execute(
        (
            f"from pathlib import Path\nROOT = Path({str(root)!r})\n{SETUP}",
            shown_2,
            CELL_3 + "print(downstream.content_id)\n",
            shown_2,
            CELL_4 + "print(done.target)\n",
        ),
        tmp_path,
    )
    assert again != first
    assert committed == target
    project = open_project(root, policy=PathPolicy.STRICT)
    (entry,) = project.runs.entries()
    assert (entry.status, entry.content_id) == ("stored", target)
    stored = project.store.fetch(target, REGISTRY)
    assert isinstance(stored, PreparedSignal)
    assert stored.parents == (first,)
    lineage = lineage_of(stored, project.workspace.with_document(stored))
    assert isinstance(lineage, Lineage)
    report = replay_fresh(lineage.recipe, project.store)
    assert isinstance(report, ReplayReport)
    assert report.step_outputs == (first, target)
    assert report.result_digest == result_digest(stored)


def test_cells_run_1_2_3_2_4_mark_the_downstream_view_stale_and_store_what_replays(
    shell: InteractiveShell,
) -> None:
    for cell_id in ("c1", "c2", "c3"):
        _cell(shell, cell_id)
    first = _id(shell, "masked")
    assert "stale" not in _view(shell, "downstream")
    _cell(shell, "c2")
    assert _id(shell, "masked") != first
    assert "stale" in _view(shell, "downstream")
    assert "stale" not in _view(shell, "masked")
    _cell(shell, "c4")
    project = _project(shell)
    target = _id(shell, "downstream")
    assert getattr(shell.user_ns["done"], "target", None) == target
    (entry,) = project.runs.entries()
    assert (entry.status, entry.content_id) == ("stored", target)
    fresh = open_project(project.project.root, policy=PathPolicy.STRICT)
    stored = fresh.store.fetch(target, REGISTRY)
    assert content_hash(stored) == target


def test_twenty_runs_in_cell_order_give_no_stale_mark(shell: InteractiveShell) -> None:
    _cell(shell, "c1")
    for _ in range(20):
        for cell_id, name in (("c2", "masked"), ("c3", "downstream")):
            _cell(shell, cell_id)
            assert "stale" not in _view(shell, name)
        assert "stale" not in _view(shell, "masked")
        assert "stale" not in _view(shell, "signals")


def test_running_the_downstream_cell_again_takes_the_mark_away(shell: InteractiveShell) -> None:
    for cell_id in ("c1", "c2", "c3", "c2"):
        _cell(shell, cell_id)
    assert "stale" in _view(shell, "downstream")
    _cell(shell, "c3")
    assert "stale" not in _view(shell, "downstream")


def test_an_upstream_cell_run_again_marks_even_when_it_makes_the_same_result(
    shell: InteractiveShell,
) -> None:
    for cell_id in ("c1", "c2", "c3"):
        _cell(shell, cell_id)
    _cell(shell, "c2", "masked = masked\n")
    assert "stale" in _view(shell, "downstream")


def _edited(project: ProjectSession, content_id: str) -> str:
    """Put a copy of a prepared signal, its values changed with NumPy, in the session.

    Args:
        project (ProjectSession): The bound project.
        content_id (str): The prepared signal to copy.

    Returns:
        str: The content id of the edited copy.
    """
    made = project.workspace.fetch(content_id)
    assert isinstance(made, PreparedSignal)
    edited = PreparedSignal.model_validate(
        made.model_copy(update={"values": np.array(made.values) * 1.01}).model_dump()
    )
    project.replace_workspace(project.workspace.with_document(edited))
    return content_hash(edited)


def test_numpy_edit_between_steps(
    shell: InteractiveShell, capsys: pytest.CaptureFixture[str]
) -> None:
    _cell(shell, "c1")
    _cell(shell, "c2")
    project = _project(shell)
    shell.user_ns["edited"] = _edited(project, _id(shell, "masked"))
    _cell(shell, "c3", CELL_3.replace("source=masked.content_id", "source=edited"))
    refused = shell.run_cell(CELL_4, cell_id="c4")
    # The shell, not the library, writes the traceback of a failed cell.
    assert "LineageError" in capsys.readouterr().out
    message = str(refused.error_in_exec)
    # both masks repeat one kind, so the effective names are mask_1 and mask_2
    assert "BrokenLineage" in message
    assert "at step 1 (mask_1)" in message
    assert "not made by its recorded steps" in message
    (entry,) = project.runs.entries()
    assert entry.status == "not_reproducible"
    assert not project.store.contains(_id(shell, "masked"))
    assert not project.store.contains(_id(shell, "downstream"))
    assert not project.store.contains(shell.user_ns["edited"])
    assert "commit" not in [line.kind for line in project.operations.entries()]


@pytest.mark.parametrize(
    ("reason", "broken"),
    [
        ("the replay process failed with exit code 1: killed", False),
        ("the fresh replay made a different result", True),
    ],
)
def test_only_a_lineage_that_does_not_make_the_object_is_called_broken(
    shell: InteractiveShell,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    reason: str,
    *,
    broken: bool,
) -> None:
    """A replay process that failed says nothing about the lineage, so it is not called broken."""

    def refused(doc: Document, *_: object, **__: object) -> RunEntry:
        return RunEntry(
            run_id=new_run_id(),
            status="not_reproducible",
            result_digest=result_digest(doc),
            content_id=content_hash(doc),
            reason=reason,
        )

    _cell(shell, "c1")
    _cell(shell, "c2")
    monkeypatch.setattr(operations, "commit_result", refused)
    done = shell.run_cell("sf.commit(target=masked.content_id, project=project)", cell_id="c4")
    # The shell, not the library, writes the traceback of a failed cell.
    assert "LineageError" in capsys.readouterr().out
    message = str(done.error_in_exec)
    assert "not stored (not_reproducible)" in message
    assert reason in message
    assert ("BrokenLineage" in message) is broken


def test_a_step_of_a_kind_used_once_is_named_by_its_kind(shell: InteractiveShell) -> None:
    _cell(shell, "c1")
    _cell(shell, "c2")
    project = _project(shell)
    edited = _edited(project, _id(shell, "masked"))
    entry = commit_result(project.workspace.fetch(edited), project.workspace, project.runs)
    assert entry.reason is not None
    assert "at step 1 (mask);" in entry.reason


@pytest.mark.anyio
async def test_the_cli_command_and_the_mcp_tool_reach_the_same_commit_result(
    root: Path,
    shell: InteractiveShell,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from fastmcp import Client  # noqa: PLC0415  only this test speaks MCP

    _cell(shell, "c1")
    _cell(shell, "c2")
    target = _id(shell, "masked")
    reached: list[str] = []

    def spy(
        doc: Document,
        workspace: Workspace,
        ledger: RunLedger,
        *,
        storing: Storing | None = None,
        upstream: tuple[str, ...] = (),
    ) -> RunEntry:
        reached.append(content_hash(doc))
        return commit_result(doc, workspace, ledger, storing=storing, upstream=upstream)

    monkeypatch.setattr(operations, "commit_result", spy)
    command = ("project", "commit", "--project", str(root), "--target", target, "--yes", "--json")
    assert run_cli(app, list(command)) == codes.OK
    assert json.loads(capsys.readouterr().out)["status"] == "committed"
    session = open_project(root, policy=PathPolicy.STRICT)
    step = {"target": target}
    file_tool_proposal(session, "project_commit_commit", step)
    server = build_server(project=session, gate=ApprovalGate(agent_commits=True))
    async with Client(server) as client:
        dry = await client.call_tool("project_commit_commit", {"step": step})
        token = dry.structured_content["confirm_token"]
        done = await client.call_tool(
            "project_commit_commit", {"step": step, "confirm_token": token}
        )
    assert done.structured_content["status"] == "committed"
    assert reached == [target, target]


class _NaiveNotebook(RuleBasedStateMachine):
    """`CellRuns` against a naive model: every run kept, staleness read off the whole history."""

    def __init__(self) -> None:
        super().__init__()
        self.runs = CellRuns()
        self.history: list[tuple[str | None, str, tuple[str, ...]]] = []

    @rule(
        cell=st.sampled_from(["a", "b", "c", None]),
        made=st.sampled_from(["x", "y", "z"]),
        parents=st.lists(st.sampled_from(["x", "y", "z"]), max_size=2, unique=True),
    )
    def run_cell(self, cell: str | None, made: str, parents: list[str]) -> None:
        self.runs.begin(cell)
        self.runs.made(made, tuple(p for p in parents if p != made))
        self.history.append((cell, made, tuple(p for p in parents if p != made)))

    def _upstream(self, at: int) -> set[str]:
        cell, _, parents = self.history[at]
        found: set[str] = set()
        for parent in parents:
            earlier = [i for i in range(at) if self.history[i][1] == parent]
            if earlier:
                last = earlier[-1]
                found |= self._upstream(last) | {self.history[last][0] or ""}
        return found - {cell or "", ""}

    @invariant()
    def agrees(self) -> None:
        for name in ("x", "y", "z"):
            made = [i for i, run in enumerate(self.history) if run[1] == name]
            expected = bool(made) and any(
                run[0] in self._upstream(made[-1]) for run in self.history[made[-1] + 1 :]
            )
            assert self.runs.stale(name) is expected


TestCellRuns = _NaiveNotebook.TestCase
TestCellRuns.settings = settings(max_examples=60, stateful_step_count=12, deadline=None)


FIXED: Final = """
edge = Ranges(ranges=(XRange(lo=35.0, hi=39.0),))
masked = sf.mask(source=signals.content_ids[0], methods=(edge,), reason="edge", project=project)
text = get_ipython().display_formatter.format(masked)[0]["text/plain"]
seen.append(("masked", "stale" in text))
"""
FIXED_DOWNSTREAM: Final = (
    CELL_3
    + """
text = get_ipython().display_formatter.format(downstream)[0]["text/plain"]
seen.append(("downstream", "stale" in text))
"""
)


def test_a_result_shown_inside_the_cell_that_made_it_again_is_not_stale(
    shell: InteractiveShell,
) -> None:
    _cell(shell, "c1")
    _cell(shell, "c1", "seen = []\n")
    for _ in range(20):
        _cell(shell, "c2", FIXED)
        _cell(shell, "c3", FIXED_DOWNSTREAM)
    assert shell.user_ns["seen"] == [("masked", False), ("downstream", False)] * 20
    kinds = [line.kind for line in _project(shell).operations.entries()]
    assert kinds.count("mask") == 40


def test_a_damaged_operation_log_leaves_the_view_with_a_line_that_says_so(
    shell: InteractiveShell,
) -> None:
    for cell_id in ("c1", "c2"):
        _cell(shell, cell_id)
    before = _view(shell, "masked")
    log = _project(shell).operations.path
    log.write_bytes(b"{broken}\n" + log.read_bytes())
    lines = _view(shell, "masked").splitlines()
    (mark,) = [line for line in lines if "operation log" in line]
    assert mark.split(":")[0].strip() == "stale"
    assert "cannot be read" in mark
    # The label "stale" may widen the label column, so compare the words and not the blanks.
    kept = [line.split() for line in lines if line != mark]
    assert kept == [line.split() for line in before.splitlines()]
