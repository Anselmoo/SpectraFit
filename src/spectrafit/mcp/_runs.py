"""Runs of long-running steps in the background: start, look, stop.

A step that says ``long_running = True`` has no blocking view tool. Its ``<prefix>_<kind>_start``
returns a run id at once, and the two tools of the whole server, `RUN_STATUS` and `RUN_CANCEL`, take
that id. The work is the view of the step, done by the same handler the blocking tool would have,
in a process of its own (`spectrafit.mcp._run_worker`), because only a process can be stopped
without the help of the code it runs: `RunTable.cancel` kills it together with every process it
started.

A run writes nothing into the project. Its output comes back as JSON, is checked against the
step's `output_model` and is kept in the server's session, as after a blocking view, so that a
later tool finds the documents it holds. The table lives as long as the server: a run is no
record, and its end stops its processes. A lasting store of runs, the count of finished items and
the protocol's own background tasks are not part of this version.
"""

import functools
import operator
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Final, Literal, assert_never

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from spectrafit.errors import SpectraFitError, describe, shorten
from spectrafit.mcp._bounds import ResultNotFoundError
from spectrafit.project.identities import RunId, new_run_id
from spectrafit.project.operations import ReadSignals
from spectrafit.project.recipe import LineageError, held_documents, input_ids
from spectrafit.project.session import ProjectSession
from spectrafit.steps import Step
from spectrafit.steps.files import PlannedWrites

RUN_STATUS: Final = "run_status"
"""The one tool that tells how a run stands and gives its output."""
RUN_CANCEL: Final = "run_cancel"
"""The one tool that stops a run."""

MAX_RUNNING: Final = 4
"""Most runs of one server at a time; a further start is refused."""
MAX_ENDED: Final = 4
"""How many ended runs a server keeps with their outputs when another starts."""

REQUEST_FILE: Final = "request.json"
OUTPUT_FILE: Final = "output.json"
ERROR_FILE: Final = "error.txt"

type RunState = Literal["running", "finished", "failed", "cancelled"]
"""How a run stands; every state but ``running`` is final."""


class RunRequest(BaseModel):
    """What the process of a run reads: the step, and the project it is bound to.

    Attributes:
        kind (str): The kind of the registered step.
        parameters (dict[str, JsonValue]): Its fields.
        project (Path | None): The folder of the bound project; None is unbound.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str
    parameters: dict[str, JsonValue]
    project: Path | None


class RunInfo(BaseModel):
    """How a run stands.

    Attributes:
        run_id (RunId): Names the run on this server.
        tool (str): The tool that started it.
        state (RunState): Whether it runs, or how it ended.
        error (str | None): Why a failed run failed, with the next step; else None.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: RunId
    tool: str
    state: RunState
    error: str | None = None


class RunReport[O: BaseModel](BaseModel):
    """How a run stands, and what its step returned.

    Attributes:
        run_id (RunId): Names the run on this server.
        tool (str): The tool that started it.
        state (RunState): Whether it runs, or how it ended.
        error (str | None): Why a failed run failed, with the next step; else None.
        output (O | None): What the step returned, once the run is ``finished``; else None.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: RunId
    tool: str
    state: RunState
    error: str | None = None
    output: O | None = None


def view_output(step_cls: type[Step]) -> type[BaseModel]:
    """Name the model the view of a step returns.

    Args:
        step_cls (type[Step]): The step class.

    Returns:
        type[BaseModel]: The step's `output_model`, or `PlannedWrites` for a step that writes
            files, whose view is the plan of them.
    """
    effect = step_cls.effect
    match effect:
        case "files":
            return PlannedWrites
        case "view" | "operation":
            return step_cls.output_model
        case _:
            assert_never(effect)


def report_model(step_classes: Iterable[type[Step]]) -> type[BaseModel]:
    """Give the type of a run's report for a server with these long-running steps.

    Args:
        step_classes (Iterable[type[Step]]): The steps, at least one.

    Returns:
        type[BaseModel]: `RunReport` over the union of what their views return, so the tool list
            describes each output.

    Raises:
        TypeError: Pydantic made no model of them (a wiring fault).
    """
    outputs = dict.fromkeys(view_output(step_cls) for step_cls in step_classes)
    made = RunReport.__class_getitem__(functools.reduce(operator.or_, outputs))
    if not (isinstance(made, type) and issubclass(made, BaseModel)):
        message = "the outputs of the long-running steps give no report model"
        raise TypeError(message)
    return made


def _command(folder: Path) -> tuple[str, ...]:
    """Give the command of a run's process; a test replaces it to plant a step.

    Args:
        folder (Path): The folder of the run.

    Returns:
        tuple[str, ...]: This interpreter in isolated mode, the worker and the folder.
    """
    return (sys.executable, "-I", "-m", "spectrafit.mcp._run_worker", str(folder))


def launch(command: Sequence[str]) -> subprocess.Popen[bytes]:
    """Start the process of a run, in a process group of its own.

    Its standard input stays open and empty: it ends when this server does, however that happens,
    and the worker stops then. Its standard output is closed, because that of a stdio server is the
    protocol. Its standard error is that of the server, the log.

    Args:
        command (Sequence[str]): The program and its arguments.

    Returns:
        subprocess.Popen[bytes]: The process.
    """
    return subprocess.Popen(  # noqa: S603  # our own interpreter and module as an argv list, no shell
        command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, start_new_session=True
    )


def _kill(process: subprocess.Popen[bytes]) -> None:
    """Kill a process that has not been waited for, and its group, and wait until it is gone.

    Windows has no process group to kill, so a helper of the process outlives it there.

    Args:
        process (subprocess.Popen[bytes]): The process.
    """
    if sys.platform == "win32":
        process.kill()
    else:
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


class _Run:
    """One run: its process while it works, then how it ended.

    Named state; only `RunTable` changes it.
    """

    def __init__(self, tool: str, step: Step, project: ProjectSession | None) -> None:
        """Write the request into a folder only this user may read and start the process.

        Args:
            tool (str): The tool that starts it.
            step (Step): The step.
            project (ProjectSession | None): The bound project.

        Raises:
            OSError: The folder or the process cannot be made; no folder stays behind.
        """
        self.step: Final = step
        self.output: BaseModel | None = None
        request = RunRequest(
            kind=step.kind,
            parameters=step.model_dump(mode="json"),
            project=None if project is None else project.project.root,
        )
        self.info: RunInfo = RunInfo(run_id=new_run_id(), tool=tool, state="running")
        self.folder: Final = Path(tempfile.mkdtemp(prefix="spectrafit-run-"))
        try:
            (self.folder / REQUEST_FILE).write_text(request.model_dump_json(), encoding="utf-8")
            self.process: Final = launch(_command(self.folder))
        except OSError:
            shutil.rmtree(self.folder, ignore_errors=True)
            raise

    def end(self, state: RunState, error: str | None = None) -> None:
        """Record how the run ended and remove its folder.

        Args:
            state (RunState): The final state.
            error (str | None): Why it failed.
        """
        self.info = self.info.model_copy(update={"state": state, "error": error})
        if self.process.stdin is not None:
            self.process.stdin.close()
        shutil.rmtree(self.folder, ignore_errors=True)


class RunTable:
    """The background runs of one server (named state).

    A lock guards every change, because the server may call two tools at once.
    """

    def __init__(self, project: ProjectSession | None) -> None:
        """Make an empty table.

        Args:
            project (ProjectSession | None): The bound project of the server.
        """
        self._project: Final = project
        self._runs: Final[dict[str, _Run]] = {}
        self._lock: Final = threading.Lock()

    def start(self, tool: str, step: Step) -> RunInfo:
        """Start the view of a step in the background.

        Args:
            tool (str): The tool that starts it.
            step (Step): The step.

        Returns:
            RunInfo: The run, ``running``.

        Raises:
            SpectraFitError: `MAX_RUNNING` runs are running, or the process cannot be started.
        """
        with self._lock:
            self._require_reachable(step)
            for run in self._runs.values():
                self._settle(run)
            running = sum(run.info.state == "running" for run in self._runs.values())
            if running >= MAX_RUNNING:
                problem = f"{running} runs are running, the most this server allows"
                raise SpectraFitError(problem, f"wait for one, or stop one with {RUN_CANCEL}")
            try:
                run = _Run(tool, step, self._project)
            except OSError as error:
                problem = f"the process of the run cannot be started ({describe(error)})"
                raise SpectraFitError(problem, "free memory or disk space, then start it") from None
            self._forget_ended()
            self._runs[run.info.run_id] = run
            return run.info

    def status(self, run_id: str) -> RunReport[BaseModel]:
        """Tell how a run stands; a finished one with its output.

        Args:
            run_id (str): The id its start returned.

        Returns:
            RunReport[BaseModel]: The report.
        """
        with self._lock:
            run = self._named(run_id)
            self._settle(run)
            return RunReport(**dict(run.info), output=run.output)

    def cancel(self, run_id: str) -> RunInfo:
        """Stop a run and every process it started; when this returns, they are gone.

        Args:
            run_id (str): The id its start returned.

        Returns:
            RunInfo: The run, ``cancelled``; one that had ended before stays as it ended.
        """
        with self._lock:
            run = self._named(run_id)
            self._settle(run)
            if run.info.state == "running":
                _kill(run.process)
                run.end("cancelled")
            return run.info

    def _named(self, run_id: str) -> _Run:
        run = self._runs.get(run_id)
        if run is None:
            problem = f"this server holds no run {shorten(run_id, 32)}"
            next_step = f"start the step again; a server keeps its last {MAX_ENDED} ended runs"
            raise ResultNotFoundError(problem, next_step)
        return run

    def _forget_ended(self) -> None:
        """Drop the ended runs that were started before the last `MAX_ENDED` of them."""
        ended = [run_id for run_id, run in self._runs.items() if run.info.state != "running"]
        for run_id in ended[: max(0, len(ended) - MAX_ENDED)]:
            del self._runs[run_id]

    def _require_reachable(self, step: Step) -> None:
        """Refuse a step whose input only this session holds, which the run's process cannot read.

        Args:
            step (Step): The step.

        Raises:
            LineageError: An input was made by a view and is neither stored nor in the log.
        """
        project = self._project
        if project is None:
            return
        held = [
            content_id
            for content_id in input_ids(step)
            if content_id in project.workspace.documents and not project.store.contains(content_id)
        ]
        if not held:
            return
        logged = {made for line in project.operations.entries() for made in line.result_ids}
        for content_id in held:
            if content_id not in logged:
                problem = f"{content_id} was made by a view of this session and is not recorded"
                raise LineageError(problem, "commit the step that makes it, then start this one")

    def _settle(self, run: _Run) -> None:
        """Take over the result of a run whose process has ended.

        Args:
            run (_Run): The run.
        """
        if run.info.state != "running" or run.process.poll() is None:
            return
        folder = run.folder
        if (folder / ERROR_FILE).exists():
            run.end("failed", (folder / ERROR_FILE).read_text(encoding="utf-8"))
        elif (folder / OUTPUT_FILE).exists():
            self._take_output(run, (folder / OUTPUT_FILE).read_bytes())
        else:
            code = run.process.returncode
            run.end("failed", f"the process of the run ended with code {code} and no result")

    def _take_output(self, run: _Run, data: bytes) -> None:
        """Check the output of a run and keep it, in the session too, as a blocking view does.

        Args:
            run (_Run): The run.
            data (bytes): The output as JSON.
        """
        try:
            output = view_output(type(run.step)).model_validate_json(data)
        except ValidationError:
            run.end("failed", "the output of the step does not read back from its JSON")
            return
        made = output.signals if isinstance(output, ReadSignals) else held_documents(output)
        if made and self._project is not None:
            workspace = self._project.workspace
            self._project.replace_workspace(workspace.with_step(run.step, made))
        run.output = output
        run.end("finished")
