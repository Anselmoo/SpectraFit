"""Run a marimo notebook headless in marimo's own kernel and edit its cells, one after another.

Run as a process, ``python -m tests.marimo_runner <notebook.py>``, with the edits as JSON on
stdin (`Edits`) and the runs as JSON on stdout (`Runs`): the kernel replaces ``__main__`` and
``sys.argv``, which a test process must keep. The kernel is the one the marimo editor starts, in
edit mode with its default settings, without a server; an edit is the request the editor sends
when a user changes a cell and runs it. Which cells ran is read from the ``running`` status the
kernel reports for each cell, and, as a second witness that is not marimo's, from the steps
`spectrafit` ran.
"""

import asyncio
import contextlib
import sys
from collections.abc import Generator
from pathlib import Path
from typing import Final, override
from unittest import mock

from marimo._ast.app import InternalApp
from marimo._ast.load import load_app
from marimo._config.config import merge_default_config
from marimo._messaging.notification import CellNotification
from marimo._messaging.serde import deserialize_kernel_message
from marimo._messaging.types import KernelMessage, KernelStreams, Stream
from marimo._runtime.commands import AppMetadata, ExecuteCellCommand
from marimo._runtime.kernel_lifecycle import KernelArgs, kernel_session
from marimo._runtime.runtime import Kernel
from marimo._session.model import SessionMode
from marimo._types.ids import CellId_t
from pydantic import BaseModel

from spectrafit.project import operations
from spectrafit.project.session import ProjectSession
from spectrafit.steps import Step

SETUP: Final = "setup"
"""The name this runner gives the setup cell, the one that defines more than one name."""


class Edit(BaseModel):
    """One edit of one cell.

    Attributes:
        cell (str): The output the cell defines, its name here.
        old (str): The text to replace; it stands once in the cell.
        new (str): The new text.
    """

    cell: str
    old: str
    new: str


class Edits(BaseModel):
    """The edits of one session, in order; each starts from the notebook as the last one left it.

    Attributes:
        edits (tuple[Edit, ...]): The edits.
        lazy (bool): Run only the edited cell and mark those below it, marimo's ``lazy`` setting
            of ``on_cell_change``; by default marimo runs them.
    """

    edits: tuple[Edit, ...]
    lazy: bool = False


class Run(BaseModel):
    """What one request ran.

    Attributes:
        cells (tuple[str, ...]): Every cell run, by name, in run order, a repeat included.
        kinds (tuple[str, ...]): The kind of every step run, in run order.
        failed (tuple[str, ...]): The cells that ended in an error.
        values (dict[str, str]): After the run, the JSON of each cell's output by cell name.
        html (dict[str, str]): The output each cell that ran displayed last.
        stale (tuple[str, ...]): After the run, the cells marimo holds as stale.
    """

    cells: tuple[str, ...]
    kinds: tuple[str, ...]
    failed: tuple[str, ...]
    values: dict[str, str]
    html: dict[str, str]
    stale: tuple[str, ...]


class Runs(BaseModel):
    """The runs of one session.

    Attributes:
        first (Run): The first run of the whole notebook.
        edits (tuple[Run, ...]): The run of each edit.
    """

    first: Run
    edits: tuple[Run, ...]


class Recorder(Stream):
    """Keep every status the kernel reports for a cell."""

    def __init__(self) -> None:
        """Start without a status."""
        self.seen: list[CellNotification] = []

    @override
    def write(self, data: KernelMessage) -> None:
        note = deserialize_kernel_message(data)
        if isinstance(note, CellNotification):
            self.seen.append(note)

    @override
    def copy_for_thread(self) -> Stream:
        return self


@contextlib.contextmanager
def _counted_steps(kinds: list[str]) -> Generator[None]:
    """Record the kind of each step the notebook door runs.

    Args:
        kinds (list[str]): Gets the kinds.

    Yields:
        None: Once, while the steps are counted.
    """
    original = operations._run_notebook_step  # noqa: SLF001  the one runner of the notebook door

    def counted[O: BaseModel](step: Step, output: type[O], *, project: ProjectSession | None) -> O:
        kinds.append(step.kind)
        return original(step, output, project=project)

    with mock.patch.object(operations, "_run_notebook_step", counted):
        yield


class Session:
    """A running kernel with the notebook's cells."""

    def __init__(self, app: InternalApp, kernel: Kernel, seen: list[CellNotification]) -> None:
        """Read the cells of the notebook.

        Args:
            app (InternalApp): The loaded notebook.
            kernel (Kernel): The kernel, without cells yet.
            seen (list[CellNotification]): The statuses the kernel's stream keeps.
        """
        cells = app.cell_manager.cell_data()
        self.codes: dict[CellId_t, str] = {cell.cell_id: cell.code for cell in cells}
        self.names: dict[CellId_t, str] = {}
        self.kernel = kernel
        self.seen = seen
        self.kinds: list[str] = []

    def run(self, cells: tuple[CellId_t, ...]) -> Run:
        """Send one run request for some cells and report what ran.

        Args:
            cells (tuple[CellId_t, ...]): The cells the user ran.

        Returns:
            Run: What the kernel ran.
        """
        self.seen.clear()
        self.kinds.clear()
        asked = [ExecuteCellCommand(cell_id=cell, code=self.codes[cell]) for cell in cells]
        with _counted_steps(self.kinds):
            asyncio.run(self.kernel.run(asked))
        for cell, impl in self.kernel.graph.cells.items():
            self.names[cell] = next(iter(impl.defs)) if len(impl.defs) == 1 else SETUP
        results = {
            name: value.model_dump_json()
            for name in self.names.values()
            if isinstance(value := self.kernel.globals.get(name), BaseModel)
        }
        shown = {
            self.names[note.cell_id]: str(note.output.data)
            for note in self.seen
            if note.output is not None
        }
        failed = {
            self.names[note.cell_id]
            for note in self.seen
            if note.output is not None and "error" in note.output.mimetype
        }
        return Run(
            cells=tuple(self.names[n.cell_id] for n in self.seen if n.status == "running"),
            kinds=tuple(self.kinds),
            failed=tuple(sorted(failed)),
            values=results,
            html=shown,
            stale=tuple(sorted(self.names[cell] for cell in self.kernel.graph.get_stale())),
        )

    def edit(self, edit: Edit) -> Run:
        """Change the code of one cell and run it, as the editor does.

        Args:
            edit (Edit): The edit.

        Returns:
            Run: What the kernel ran.
        """
        (cell,) = [cell for cell, name in self.names.items() if name == edit.cell]
        assert self.codes[cell].count(edit.old) == 1, edit
        self.codes[cell] = self.codes[cell].replace(edit.old, edit.new)
        return self.run((cell,))


def run_session(notebook: Path, edits: Edits) -> Runs:
    """Run a notebook once, then make each edit in the same kernel.

    Args:
        notebook (Path): The marimo notebook.
        edits (Edits): The edits.

    Returns:
        Runs: What each request ran.
    """
    loaded = load_app(notebook)
    assert loaded is not None
    app = InternalApp(loaded)
    recorder = Recorder()
    reaction = "lazy" if edits.lazy else "autorun"
    config = merge_default_config({"runtime": {"on_cell_change": reaction}})
    args = KernelArgs(
        streams=KernelStreams(stream=recorder, stdout=None, stderr=None, stdin=None),
        debugger=None,
        configs={},
        app_metadata=AppMetadata(
            query_params={},
            cli_args={},
            app_config=app.config,
            filename=str(notebook),
        ),
        user_config=config,
        mode=SessionMode.EDIT,
        control_queue=asyncio.Queue(),
        set_ui_element_queue=asyncio.Queue(),
        virtual_file_storage=None,
    )
    with kernel_session(args) as (kernel, _):
        session = Session(app, kernel, recorder.seen)
        first = session.run(tuple(session.codes))
        return Runs(first=first, edits=tuple(session.edit(edit) for edit in edits.edits))


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        done = run_session(Path(sys.argv[1]), Edits.model_validate_json(sys.stdin.read()))
    sys.stdout.write(done.model_dump_json())
