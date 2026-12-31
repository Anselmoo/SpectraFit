"""Which shown results rest on a cell that was run again.

A document never changes, so a kernel that runs a cell again leaves the objects made below it as
they were. `CellRuns` watches the cells of one shell: for every document a cell made it keeps the
cells it rests on, and a document is stale once one of them ran after it was made. A step run
again after that makes it current again. Nothing is stored; a new kernel starts empty.

A shell that names no cell (a plain IPython terminal) gives no cell to run again, so it marks
nothing.
"""

from collections.abc import Callable, Iterable, Sequence
from typing import Final

from pydantic import BaseModel, ConfigDict

from spectrafit.errors import LogError
from spectrafit.project.session import ProjectSession

_NO_PARENTS: Final[tuple[str, ...]] = ()


class _Made(BaseModel):
    """How a document was last made.

    Attributes:
        cell (str | None): The cell that ran the step; None where the shell names none.
        at (int): The number of the cell run, counted from 1.
        upstream (frozenset[str]): The other cells the document rests on.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    cell: str | None
    at: int
    upstream: frozenset[str]


class CellRuns:
    """The cell runs of one shell and the documents they made.

    Attributes:
        damaged (bool): Whether an operation log could not be read at the last `catch_up`, so that
            `stale` may miss a step.
    """

    def __init__(self, projects: Callable[[], Iterable[ProjectSession]] = tuple) -> None:
        """Start with no run.

        Args:
            projects (Callable[[], Iterable[ProjectSession]]): Gives the projects the notebook
                holds now; none by default.
        """
        self._projects = projects
        self._at = 0
        self._cell: str | None = None
        self._last: dict[str, int] = {}
        self._made: dict[str, _Made] = {}
        self._read: dict[str, int] = {}
        self.damaged = False

    def begin(self, cell: str | None) -> None:
        """Count the start of a cell run.

        Args:
            cell (str | None): The cell's id; None where the shell names none.
        """
        self._at += 1
        self._cell = cell
        if cell is not None:
            self._last[cell] = self._at

    def made(self, content_id: str, parents: Sequence[str] = _NO_PARENTS) -> None:
        """Note that the running cell made a document from some others.

        Args:
            content_id (str): The document.
            parents (Sequence[str]): The documents it was made from.
        """
        upstream: set[str] = set()
        for parent in parents:
            known = self._made.get(parent)
            if known is not None:
                upstream |= known.upstream
                if known.cell is not None:
                    upstream.add(known.cell)
        upstream.discard(self._cell or "")
        self._made[content_id] = _Made(cell=self._cell, at=self._at, upstream=frozenset(upstream))

    def stale(self, content_id: str) -> bool:
        """Tell whether a cell a document rests on ran after the document was made.

        Args:
            content_id (str): The document.

        Returns:
            bool: False for a document no watched cell made.
        """
        known = self._made.get(content_id)
        return known is not None and any(self._last[cell] > known.at for cell in known.upstream)

    def catch_up(self) -> None:
        """Note the steps run so far, also those of the cell that is running.

        A shell shows a cell's last expression before it reports the end of the cell, so a view
        asks this before it asks `stale`. A log that cannot be read sets `damaged`; the views
        still show their numbers then.
        """
        self.damaged = False
        for project in self._projects():
            try:
                self.read_log(project)
            except LogError:
                self.damaged = True

    def read_log(self, project: ProjectSession) -> None:
        """Note every step the project's operation log gained since the last call.

        Each notebook step of a bound project appends a line that names what it made, also
        when the same step ran before, so the lines are what the running cell did.

        Args:
            project (ProjectSession): A project the notebook holds.
        """
        root = project.project.root.as_posix()
        entries = project.operations.entries()
        held = project.workspace.documents
        for line in entries[self._read.get(root, 0) :]:
            for content_id in line.result_ids:
                self.made(content_id, getattr(held.get(content_id), "parents", _NO_PARENTS))
        self._read[root] = len(entries)
