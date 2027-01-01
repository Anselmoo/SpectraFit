"""A fake process world for the executor tests: fake ``sbatch`` and ``squeue``, and a fake launch.

Two ways to test the executors without a cluster:

- `install_fake_slurm` writes executable Python scripts named ``sbatch`` and ``squeue`` into a
  directory, to be put on the PATH. The fake ``sbatch`` runs ``submit.sh`` once per array task
  with ``SLURM_ARRAY_TASK_ID`` set, so the real worker runs as a real process. Environment:
  ``FAKE_SLURM_SKIP`` (comma separated task ids that never run), ``FAKE_SLURM_LOG`` (a file that
  gets one line of arguments per ``sbatch`` call) and ``FAKE_SLURM_CLUSTER`` (printed as
  ``id;cluster``). The fake ``squeue`` prints nothing: every job is already finished.
- `FakeCluster` replaces the module-level `executors._launch`, `_which`, `_sleep` and `_clock`
  and runs the worker in the calling process, so the parent-side logic of the executors is
  covered without a process. It reads ``submit.sh`` and runs the worker command found there.

`master_shard` is the shard of the equivalence tests: 12 seeded spectra, one of them refused by
`fit_spectrum`.
"""

import shlex
import stat
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import pytest
from tests.batch_fixtures import SLURM_TASK_ID, in_process_worker, items, starved_item, template

from spectrafit.fitting import TrfSettings, executors
from spectrafit.fitting._shard import Shard, work_item
from spectrafit.fitting.batch import BatchItem
from spectrafit.fitting.executors import EXIT_TIMED_OUT, Completed
from spectrafit.fitting.linearisation import TAU_DEFAULT
from spectrafit.project.identities import new_run_id

JOB_ID: Final = "4242"
"""The job id both fakes use."""

PATH_OF_FAKES: Final = "/fake/bin"
"""The directory `FakeCluster` pretends ``sbatch`` and ``squeue`` are in."""

_SBATCH: Final = """#!@PYTHON@
import os
import subprocess
import sys

args = sys.argv[1:]
log = os.environ.get("FAKE_SLURM_LOG")
if log:
    with open(log, "a", encoding="utf-8") as handle:
        handle.write(" ".join(args) + "\\n")
array = [arg.split("=", 1)[1] for arg in args if arg.startswith("--array=")][0]
skipped = {task for task in os.environ.get("FAKE_SLURM_SKIP", "").split(",") if task}
for task in array.split(","):
    if task in skipped:
        continue
    environment = {**os.environ, "SLURM_ARRAY_TASK_ID": task}
    subprocess.run(["/bin/sh", args[-1]], env=environment, stdout=subprocess.DEVNULL, check=False)
cluster = os.environ.get("FAKE_SLURM_CLUSTER")
print("@JOB@" + (";" + cluster if cluster else ""))
"""

_SQUEUE: Final = """#!@PYTHON@
import sys
"""


def master_shard(*, halt_on_error: bool, count: int = 12, failing: int = 5) -> Shard:
    """Build one shard of seeded spectra, one of which `fit_spectrum` refuses.

    Args:
        halt_on_error (bool): The shard's halt flag.
        count (int): How many items.
        failing (int): The index of the item with too few points and no sigma.

    Returns:
        Shard: Items ``s0`` to ``s<count - 1>`` with fresh run ids, indices 0 to ``count - 1``.
    """
    batch = unfinished_items(count, failing)
    return Shard(
        models=(template(),),
        items=tuple(
            work_item(index, item.label, new_run_id(), 0, item.data)
            for index, item in enumerate(batch)
        ),
        settings=TrfSettings(),
        seed_policy="template",
        halt_on_error=halt_on_error,
        tau=TAU_DEFAULT,
    )


def install_fake_slurm(directory: Path) -> Path:
    """Write the fake ``sbatch`` and ``squeue`` as executable scripts.

    Args:
        directory (Path): An existing directory; ``bin`` is made inside it.

    Returns:
        Path: The ``bin`` directory, to be put on the PATH.
    """
    if " " in sys.executable:
        pytest.skip("a shebang line cannot hold an interpreter path with a space")
    binary = directory / "bin"
    binary.mkdir()
    for name, text in (("sbatch", _SBATCH), ("squeue", _SQUEUE)):
        script = binary / name
        script.write_text(text.replace("@PYTHON@", sys.executable).replace("@JOB@", JOB_ID))
        script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return binary


def script_command(script: str) -> tuple[dict[str, str], list[str]]:
    """Read what ``submit.sh`` runs, as ``sh`` would: the exported variables and the command.

    Args:
        script (str): The text of the script.

    Returns:
        tuple[dict[str, str], list[str]]: The variables of the ``export`` lines, and the words
            of the last line after its ``exec``.
    """
    lines = script.splitlines()
    exports = [shlex.split(line)[1] for line in lines if line.startswith("export ")]
    settings = dict(text.split("=", 1) for text in exports)
    first, *words = shlex.split(lines[-1])
    assert first == "exec", lines[-1]
    return settings, words


def worker_launch(
    argv: Sequence[str], settings: Mapping[str, str], *, timeout: float | None = None
) -> Completed:
    """Run the worker entry in this process, as a replacement of `executors._launch`.

    Args:
        argv (Sequence[str]): The full command, ``python -I -m spectrafit.fitting._worker`` and the
            worker's own arguments.
        settings (Mapping[str, str]): The environment variables the launch adds.
        timeout (float | None): Ignored.

    Returns:
        Completed: What the worker process would have done.
    """
    del timeout
    code, err = in_process_worker(argv, settings)
    return Completed(code=code, stderr=err)


def unfinished_items(count: int = 12, failing: int = 5) -> tuple[BatchItem, ...]:
    """Build batch items, one of which `fit_spectrum` refuses.

    Args:
        count (int): How many items.
        failing (int): The index of the item with too few points and no sigma.

    Returns:
        tuple[BatchItem, ...]: Items ``s0`` to ``s<count - 1>``.
    """
    batch = list(items(count))
    batch[failing] = starved_item(batch[failing].label)
    return tuple(batch)


class FakeClock:
    """A clock that only moves when the code sleeps.

    Attributes:
        now (float): The time in seconds.
        slept (list[float]): Every sleep, in order.
    """

    def __init__(self) -> None:
        """Start at zero."""
        self.now = 0.0
        self.slept: list[float] = []

    def sleep(self, seconds: float) -> None:
        """Advance the clock.

        Args:
            seconds (float): How long to sleep.
        """
        self.slept.append(seconds)
        self.now += seconds

    def monotonic(self) -> float:
        """Read the clock.

        Returns:
            float: The time in seconds.
        """
        return self.now


class FakeCluster:
    """A replacement of the launch seam that plays ``sbatch``, ``squeue`` and the worker.

    Attributes:
        skip (frozenset[int]): Array tasks that never run.
        busy_polls (int): How many ``squeue`` calls report the job as still queued.
        cluster (str | None): Printed after the job id as ``id;cluster``.
        sbatch_stdout (str | None): What ``sbatch`` prints instead of the job id.
        sbatch_code (int): The exit code of ``sbatch``.
        sbatch_stderr (str): What ``sbatch`` writes to standard error.
        squeue_code (int): The exit code of ``squeue``.
        squeue_stderr (str): What ``squeue`` writes to standard error.
        controller_timeout (frozenset[str]): Programs (``sbatch``, ``squeue``) that never answer.
        scancel_available (bool): Whether ``scancel`` is on the PATH.
        scancel_code (int): The exit code of ``scancel``.
        timeouts (list[tuple[str, float | None]]): The time limit of every launch, by program.
        calls (list[tuple[str, ...]]): Every call as the program name and its arguments.
        clock (FakeClock): The clock that polling uses.
    """

    def __init__(
        self,
        *,
        skip: Sequence[int] = (),
        busy_polls: int = 0,
        cluster: str | None = None,
    ) -> None:
        """Set how the fake cluster behaves.

        Args:
            skip (Sequence[int]): Array tasks that never run.
            busy_polls (int): How many ``squeue`` calls report the job as still queued.
            cluster (str | None): Printed after the job id as ``id;cluster``.
        """
        self.skip = frozenset(skip)
        self.busy_polls = busy_polls
        self.cluster = cluster
        self.sbatch_stdout: str | None = None
        self.sbatch_code = 0
        self.sbatch_stderr = ""
        self.squeue_code = 0
        self.squeue_stderr = ""
        self.controller_timeout: frozenset[str] = frozenset()
        self.scancel_available = True
        self.scancel_code = 0
        self.timeouts: list[tuple[str, float | None]] = []
        self.calls: list[tuple[str, ...]] = []
        self.clock = FakeClock()
        self._polls = 0

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Replace the launch, PATH lookup, sleep and clock seams of the executors.

        Args:
            monkeypatch (pytest.MonkeyPatch): The test's monkeypatch.
        """
        monkeypatch.setattr(executors, "_launch", self.launch)
        monkeypatch.setattr(executors, "_which", self.which)
        monkeypatch.setattr(executors, "_sleep", self.clock.sleep)
        monkeypatch.setattr(executors, "_clock", self.clock.monotonic)

    def which(self, program: str) -> str | None:
        """Find a program: all are there, ``scancel`` unless it is taken away.

        Args:
            program (str): The program name.

        Returns:
            str | None: A path in the fake directory, or None for a missing ``scancel``.
        """
        if program == "scancel" and not self.scancel_available:
            return None
        return f"{PATH_OF_FAKES}/{program}"

    def launch(
        self, argv: Sequence[str], settings: Mapping[str, str], *, timeout: float | None = None
    ) -> Completed:
        """Play one process.

        Args:
            argv (Sequence[str]): The command.
            settings (Mapping[str, str]): The environment variables the launch adds.
            timeout (float | None): Ignored.

        Returns:
            Completed: What the real process would have done.
        """
        name = Path(argv[0]).name
        self.calls.append((name, *argv[1:]))
        self.timeouts.append((name, timeout))
        if name in self.controller_timeout:
            return Completed(code=EXIT_TIMED_OUT, timed_out=True)
        if name == "scancel":
            return Completed(code=self.scancel_code)
        if name == "sbatch":
            return self._sbatch(argv)
        if name == "squeue":
            return self._squeue()
        return worker_launch(argv, settings)

    def calls_of(self, program: str) -> list[tuple[str, ...]]:
        """List the calls of one program.

        Args:
            program (str): ``sbatch``, ``squeue`` or ``scancel``.

        Returns:
            list[tuple[str, ...]]: The arguments of each call.
        """
        return [call[1:] for call in self.calls if call[0] == program]

    def sbatch_calls(self) -> list[tuple[str, ...]]:
        """List the ``sbatch`` calls.

        Returns:
            list[tuple[str, ...]]: The arguments of each call.
        """
        return [call[1:] for call in self.calls if call[0] == "sbatch"]

    def _sbatch(self, argv: Sequence[str]) -> Completed:
        if self.sbatch_code != 0:
            return Completed(code=self.sbatch_code, stderr=self.sbatch_stderr)
        array = next(arg.split("=", 1)[1] for arg in argv if arg.startswith("--array="))
        settings, words = script_command(Path(argv[-1]).read_text())
        for task in (int(text) for text in array.split(",")):
            if task in self.skip:
                continue
            in_process_worker(words, {**settings, SLURM_TASK_ID: str(task)})
        printed = self.sbatch_stdout
        if printed is None:
            printed = JOB_ID + (f";{self.cluster}" if self.cluster is not None else "")
        return Completed(code=0, stdout=printed + "\n")

    def _squeue(self) -> Completed:
        if self.squeue_code != 0:
            return Completed(code=self.squeue_code, stderr=self.squeue_stderr)
        self._polls += 1
        queued = self._polls <= self.busy_polls
        return Completed(code=0, stdout=f"{JOB_ID} PD\n" if queued else "")
