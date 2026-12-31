"""Executors of a batch: inline, a local process pool and Slurm.

An executor is a frozen configuration model; `execute` runs the shards of a batch with it and
returns one `ShardResult` or `ShardLost` per shard, in shard order. The three kinds:

- ``inline``: the shards are fitted one after the other in this process;
- ``local_pool``: at most ``workers`` shards at a time, each in a new process
  ``python -I -m spectrafit.fitting._worker``. The shards are files in a temporary run directory
  that is removed afterwards. The processes are started from threads: nothing is pickled and
  nothing is forked from a threaded process;
- ``slurm``: the shards are files in a work directory, run as one ``sbatch`` array of the same
  worker, and the result files are read back (the work directory is described below).

Both kinds of worker run on the same run directory (`spectrafit.fitting._run_directory`) and get
nothing but environment variables: which manifest, and which shard of it.

Every child process is started through the one module-level function `_launch`, so a test can
replace it by a call of the worker in its own process. A worker that does not finish, or whose
result file is not a shard result, makes its shard `ShardLost` and never stops the batch.

The Slurm work directory is a run directory: it holds ``manifest.json`` (the batch key, the
names of the shard files and of the result directory, the software versions),
``shard-<k>.json``, ``submit.sh`` and the directory ``results`` with the ``result-<k>.json``
and the run ledger ``ledger-<k>.jsonl`` the array tasks write. It is private to its owner:
the directory is set to mode ``0o700`` before anything is read or
written in it, also when it already existed, and every file is written with mode ``0o600``,
whole or not at all. Each result file names the SHA-256 of its shard's bytes; the driver
accepts its rows only if that digest equals the digest of the shard bytes the driver wrote or
accepted, so a planted result, or a result computed from a shard swapped while the job ran, is
refused and the shard is lost. A kept shard file is accepted on a restart only if it equals,
byte for byte, the driver's shard with the run ids of the kept file; any other content is
refused. Running the same batch again in the same directory is a restart: the shards that
already have a result file are not run again and their rows are returned as they are on disk,
run ids included; only the others are submitted. A shard that was stopped or killed half way
keeps the rows of its run ledger and fits only the rest. A directory that holds
another batch, files without a manifest, or a manifest of other software versions is refused. A
run id names the item's row in the shard file of the first run in a work directory: a restart
completes that run, so a ``lost`` row and the later fitted row of the same item share one id by
design. Every call to ``sbatch``, ``squeue`` and ``scancel`` has a time limit, and a wait that
runs out of time cancels the job on a best-effort basis before it raises.

The text of the directives, the job name and the interpreter path is written into ``submit.sh``
only; no shell ever reads it as a command.
"""

import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from importlib import metadata
from pathlib import Path
from typing import Annotated, Final, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    ValidationError,
    field_validator,
)

from spectrafit.errors import LogError, SpectraFitError, describe, shorten
from spectrafit.fitting._run_directory import (
    MANIFEST_ENV,
    MANIFEST_NAME,
    RunManifest,
    ledger_path,
    recorded_rows,
    shard_names,
)
from spectrafit.fitting._shard import (
    RESULTS_FOLDER,
    ResultFile,
    Shard,
    ShardLost,
    ShardResult,
    WorkItem,
    result_path,
    run_shard,
    shard_digest,
    shard_path,
    split_shard,
    write_atomic,
)
from spectrafit.fitting.engine import Engine
from spectrafit.project.identities import Digest, RunId
from spectrafit.schema.io import MAX_OBJECT_BYTES, read_capped

__all__ = [
    "Completed",
    "Executor",
    "InlineExecutor",
    "LocalPoolExecutor",
    "SlurmError",
    "SlurmExecutor",
    "execute",
    "shards_for",
]

_LOG = logging.getLogger(__name__)

_FROZEN = ConfigDict(frozen=True, extra="forbid")

EXIT_TIMED_OUT: Final = 124
"""Exit code `Completed` reports for a process that was stopped at its time limit."""

EXIT_NOT_STARTED: Final = 127
"""Exit code `Completed` reports for a process that could not be started."""

_WORKER_MODULE: Final = "spectrafit.fitting._worker"
_TASK_ENV: Final = "SLURM_ARRAY_TASK_ID"
"""What tells a worker its shard: Slurm sets it for an array task, the pool for its workers."""
_SCRIPT_NAME: Final = "submit.sh"
_JOB_NAME_PATTERN: Final = r"^[A-Za-z0-9._-]{1,128}$"
_RESERVED_DIRECTIVES: Final = ("--array", "--job-name")
"""Options the script writes itself; a directive may not repeat them."""

CONTROLLER_TIMEOUT_SECONDS: Final = 60.0
"""Seconds ``sbatch``, ``squeue`` and ``scancel`` may take to answer before the call is given up."""

_JOB_ID: Final = re.compile(r"(\d+)(?:;([A-Za-z0-9._-]+))?")
_SHARD_OR_RESULT: Final = ("shard-*.json", "result-*.json", f"{RESULTS_FOLDER}/*-*.json*")
_PRIVATE_DIRECTORY: Final = 0o700
"""The mode of a run directory: only its owner may list, enter or change it."""
_GONE: Final = "invalid job id"
"""What ``squeue`` says once a finished job has left the queue."""


class SlurmError(SpectraFitError, RuntimeError):
    """The Slurm executor cannot submit, wait for or reuse a batch in its work directory.

    The text names files by their names only, never a directory.
    """


class Completed(BaseModel):
    """What a child process did: the common shape of a real and a replaced `_launch`.

    Attributes:
        code (int): Exit code; `EXIT_TIMED_OUT` or `EXIT_NOT_STARTED` when it never finished.
        stdout (str): Standard output, decoded.
        stderr (str): Standard error, decoded.
        timed_out (bool): The process was stopped at its time limit.
    """

    model_config = _FROZEN

    code: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False


class InlineExecutor(BaseModel):
    """Fit the shards one after the other in this process.

    Attributes:
        kind (Literal['inline']): The discriminator.
    """

    model_config = _FROZEN

    kind: Literal["inline"] = "inline"


class LocalPoolExecutor(BaseModel):
    """Fit the shards in worker processes of this machine.

    The shards and results pass through a temporary directory (the place `tempfile` chooses,
    ``TMPDIR`` first), so a batch that is killed starts from its beginning; use a Slurm work
    directory for one that must resume.

    Attributes:
        kind (Literal['local_pool']): The discriminator.
        workers (PositiveInt): Most worker processes at a time; the driver makes this many
            shards.
        timeout_seconds (PositiveFloat | None): Seconds a worker may run before its shard is
            lost; None for no limit.
    """

    model_config = _FROZEN

    kind: Literal["local_pool"] = "local_pool"
    workers: PositiveInt = 2
    timeout_seconds: PositiveFloat | None = None


class SlurmExecutor(BaseModel):
    """Fit the shards as one Slurm job array of the same worker.

    A task that gets SIGTERM finishes its current fit, records it in the run ledger of the work
    directory and exits with code 0; running the batch again in the same directory fits the
    rest. Slurm signals the batch process itself before a time limit only if asked to, for
    example with the directive ``--signal=B:TERM@120``.

    Attributes:
        kind (Literal['slurm']): The discriminator.
        work_dir (Path): The directory the shards, the script and the results live in; it must
            be visible to the compute nodes. It is made, or set, to mode ``0o700`` and its files
            are written ``0o600``, so it must belong to the user who runs the batch.
        shards (PositiveInt): Most shards the driver makes, dealt round-robin.
        directives (tuple[str, ...]): ``sbatch`` options for the script, each starting with
            ``--``, ASCII and one line. ``--array`` and ``--job-name`` are set by the executor.
        python (str | None): The interpreter the tasks run; None is this interpreter.
        job_name (str): The job name, letters, digits, ``.``, ``_`` and ``-``.
        poll_seconds (NonNegativeFloat): Seconds between two looks at the queue.
        timeout_seconds (PositiveFloat | None): Seconds to wait for the job; None for no limit.
    """

    model_config = _FROZEN

    kind: Literal["slurm"] = "slurm"
    work_dir: Path
    shards: PositiveInt
    directives: tuple[str, ...] = ()
    python: str | None = Field(default=None, min_length=1)
    job_name: str = Field(default="spectrafit-batch", pattern=_JOB_NAME_PATTERN)
    poll_seconds: NonNegativeFloat = 30.0
    timeout_seconds: PositiveFloat | None = None

    @field_validator("directives")
    @classmethod
    def _check_directives(cls, directives: tuple[str, ...]) -> tuple[str, ...]:
        """Require directives that are safe to write as ``#SBATCH`` lines.

        Args:
            directives (tuple[str, ...]): The directives.

        Returns:
            tuple[str, ...]: The unchanged directives.

        Raises:
            ValueError: A directive does not start with ``--``, is not printable ASCII on one
                line, or repeats an option the executor sets.
        """
        for directive in directives:
            if not (directive.startswith("--") and len(directive) > len("--")):
                message = f"directive {shorten(directive)} must start with '--' and name an option"
                raise ValueError(message)
            if not (directive.isascii() and directive.isprintable()):
                message = f"directive {shorten(directive)} must be printable ASCII on one line"
                raise ValueError(message)
            if directive.startswith(_RESERVED_DIRECTIVES):
                message = f"directive {shorten(directive)} repeats an option the executor sets"
                raise ValueError(message)
        return directives

    @field_validator("python")
    @classmethod
    def _check_python(cls, python: str | None) -> str | None:
        """Require an interpreter path without control characters.

        Args:
            python (str | None): The interpreter.

        Returns:
            str | None: The unchanged value.

        Raises:
            ValueError: The text has a control character.
        """
        if python is not None and not python.isprintable():
            message = "the interpreter path must not hold a control character"
            raise ValueError(message)
        return python


type Executor = Annotated[
    InlineExecutor | LocalPoolExecutor | SlurmExecutor, Field(discriminator="kind")
]
"""The executors, told apart by ``kind``."""


class _Job(BaseModel):
    """A submitted job.

    Attributes:
        id (str): The job id.
        cluster (str | None): The cluster ``sbatch --parsable`` named, if it did.
    """

    model_config = _FROZEN

    id: str
    cluster: str | None = None

    def clusters(self) -> list[str]:
        """Give the option that points ``squeue`` and ``scancel`` at the job's cluster.

        Returns:
            list[str]: ``--clusters=<cluster>``, or nothing without a cluster.
        """
        return [] if self.cluster is None else [f"--clusters={self.cluster}"]


def _software() -> str:
    """Name the installed versions of this package and of spectrafit-core, for the manifest.

    Returns:
        str: ``spectrafit <version>; spectrafit-core <version>``.
    """
    return (
        f"spectrafit {metadata.version('spectrafit')}; "
        f"spectrafit-core {metadata.version('spectrafit-core')}"
    )


def _sleep(seconds: float) -> None:
    """Wait; the seam that tests replace so that polling takes no time.

    Args:
        seconds (float): How long to wait.
    """
    time.sleep(seconds)


def _clock() -> float:
    """Read the monotonic clock; the seam that tests replace together with `_sleep`.

    Returns:
        float: Seconds from an arbitrary start.
    """
    return time.monotonic()


def _chmod(path: Path, mode: int) -> None:
    """Set the mode of a path; the seam a test replaces to deny it.

    Args:
        path (Path): The path.
        mode (int): The permission bits.
    """
    path.chmod(mode)


def _which(program: str) -> str | None:
    """Find a program on the PATH; a seam, so a test can pretend to have a cluster.

    Args:
        program (str): The program name.

    Returns:
        str | None: Its full path, or None if it is not found.
    """
    return shutil.which(program)


def _launch(
    argv: Sequence[str], settings: Mapping[str, str], *, timeout: float | None = None
) -> Completed:
    """Run one child process to its end; the one place that starts a process.

    The worker, ``sbatch`` and ``squeue`` all go through here, so a test replaces this function
    to run the worker in its own process. No shell is used, and standard input is empty.

    Args:
        argv (Sequence[str]): The program, as a full path, and its arguments.
        settings (Mapping[str, str]): Environment variables added to those of this process.
        timeout (float | None): Seconds before the process is killed; None for no limit.

    Returns:
        Completed: The exit code and the output; a process that is stopped at its limit has
            `EXIT_TIMED_OUT`, one that cannot be started `EXIT_NOT_STARTED`.
    """
    try:
        finished = subprocess.run(  # noqa: S603  # a resolved program and our own module as an argv list, no shell
            list(argv),
            stdin=subprocess.DEVNULL,
            env={**os.environ, **settings},
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return Completed(code=EXIT_TIMED_OUT, timed_out=True)
    except OSError as error:
        return Completed(code=EXIT_NOT_STARTED, stderr=describe(error))
    return Completed(
        code=finished.returncode,
        stdout=finished.stdout.decode("utf-8", "replace"),
        stderr=finished.stderr.decode("utf-8", "replace"),
    )


def _last_line(text: str) -> str:
    """Take the last non-empty line of a process's standard error, bounded for a message.

    Args:
        text (str): The standard error text.

    Returns:
        str: The bounded repr of the last line; empty if there is none.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return shorten(lines[-1]) if lines else ""


def _worker_argv(python: str) -> list[str]:
    """Build the command of the worker, which takes no arguments.

    Args:
        python (str): The interpreter.

    Returns:
        list[str]: ``<python> -I -m spectrafit.fitting._worker``.
    """
    return [python, "-I", "-m", _WORKER_MODULE]


def _lost(reason: str, shard: Shard) -> ShardLost:
    """Make the lost answer of a shard, with the run ids of its items.

    Args:
        reason (str): Why the shard is lost.
        shard (Shard): The shard.

    Returns:
        ShardLost: The answer.
    """
    return ShardLost(reason=reason, run_ids=_run_ids(shard))


def _require_program(name: str) -> str:
    """Find a Slurm command on the PATH.

    Args:
        name (str): ``sbatch`` or ``squeue``.

    Returns:
        str: The full path.

    Raises:
        SlurmError: The command is not on the PATH.
    """
    found = _which(name)
    if found is None:
        problem = f"{name} is not on the PATH"
        next_step = "run on a Slurm login node, or use LocalPoolExecutor or InlineExecutor"
        raise SlurmError(problem, next_step)
    return found


def _private_directory(work_dir: Path) -> Path:
    """Make a directory of a run, with its parents, and set it to mode ``0o700``.

    ``mkdir`` alone is not enough: its mode is narrowed by the umask and ignored for a directory
    that already exists, as on every restart. Only the directory itself is set; its parents
    keep the modes ``mkdir`` gives them.

    Args:
        work_dir (Path): The work directory as configured, or its result directory.

    Returns:
        Path: The absolute directory.

    Raises:
        SlurmError: The directory cannot be made or set to ``0o700``, e.g. because another user
            owns it.
    """
    directory = work_dir.resolve()
    try:
        directory.mkdir(mode=_PRIVATE_DIRECTORY, parents=True, exist_ok=True)
        _chmod(directory, _PRIVATE_DIRECTORY)
    except OSError as error:
        problem = f"the work directory cannot be made private: {describe(error)}"
        next_step = "use a work directory of your own that only you can open"
        raise SlurmError(problem, next_step) from error
    return directory


def _check_manifest(directory: Path, key: Digest | None, count: int) -> None:
    """Make sure a work directory is free or holds this batch; write the manifest if it is free.

    Args:
        directory (Path): The work directory.
        key (Digest | None): The key of this batch; None only for a pool run.
        count (int): The number of shards of this batch.

    Raises:
        SlurmError: The manifest cannot be read, names another batch, another number of shards
            or other software versions, or is missing although shard or result files are there.
    """
    path = directory / MANIFEST_NAME
    try:
        data = read_capped(path, MAX_OBJECT_BYTES)
    except FileNotFoundError:
        if any(any(directory.glob(pattern)) for pattern in _SHARD_OR_RESULT):
            problem = f"the work directory holds shard or result files but no {path.name}"
            raise SlurmError(problem, "use an empty work directory for this batch") from None
        manifest = RunManifest(batch_key=key, shards=shard_names(count), software=_software())
        write_atomic(path, manifest.model_dump_json().encode("utf-8"))
        return
    except OSError as error:
        problem = f"{path.name} cannot be read: {describe(error)}"
        raise SlurmError(problem, "check the permissions of the work directory") from error
    try:
        found = RunManifest.model_validate_json(data)
    except ValidationError as error:
        problem = f"{path.name} is not a manifest of this version: {describe(error)}"
        raise SlurmError(problem, "use an empty work directory for this batch") from error
    if found.batch_key != key:
        problem = f"the work directory holds another batch ({path.name} has a different key)"
        raise SlurmError(problem, "use an empty work directory for this batch")
    if found.shards != shard_names(count):
        problem = f"the work directory holds this batch in {len(found.shards)} shards, not {count}"
        raise SlurmError(problem, "use the same number of shards, or an empty work directory")
    now = _software()
    if found.software != now:
        problem = (
            f"the work directory was started with other software versions ({found.software}), "
            f"now {now}"
        )
        raise SlurmError(problem, "use a new work directory for this batch")


def _indices(shard: Shard) -> list[int]:
    """List the item indices of a shard.

    Args:
        shard (Shard): The shard.

    Returns:
        list[int]: The indices, in item order.
    """
    return [item.index for item in shard.items]


def _run_ids(shard: Shard) -> tuple[RunId, ...]:
    """List the run ids of the items of a shard.

    Args:
        shard (Shard): The shard.

    Returns:
        tuple[RunId, ...]: The ids, in item order.
    """
    return tuple(item.run_id for item in shard.items)


def _with_run_ids(shard: Shard, kept: Shard) -> Shard:
    """Give the items of the driver's shard the run ids of a kept shard file, item by item.

    Args:
        shard (Shard): The driver's shard.
        kept (Shard): The shard file of the first run, with the same item indices.

    Returns:
        Shard: ``shard`` with the run ids of ``kept``.
    """
    items: tuple[WorkItem, ...] = tuple(
        item.model_copy(update={"run_id": old.run_id})
        for item, old in zip(shard.items, kept.items, strict=True)
    )
    return shard.model_copy(update={"items": items})


class _Placed(BaseModel):
    """A shard file in the work directory and the digest a result must name.

    Attributes:
        shard (Shard): The shard on disk.
        digest (Digest): `shard_digest` of the bytes the driver wrote or accepted.
    """

    model_config = _FROZEN

    shard: Shard
    digest: Digest


def _place_shard(directory: Path, number: int, shard: Shard) -> _Placed:
    """Write a shard file, or check the one a first run left there.

    A file that exists is kept, so that the run ids of the first run stand, but only if its
    bytes are exactly those of the driver's shard with the kept run ids: a shard
    file whose data, settings or spelling were changed is refused.

    Args:
        directory (Path): The work directory.
        number (int): The shard number.
        shard (Shard): The shard.

    Returns:
        _Placed: The shard that is on disk now (the one given, or the one that was kept) and
            the SHA-256 of its bytes.

    Raises:
        SlurmError: The file on disk cannot be read as a shard, holds other items or differs
            from the driver's shard in anything but the run ids.
    """
    path = shard_path(directory, number)
    try:
        data = read_capped(path, MAX_OBJECT_BYTES)
    except FileNotFoundError:
        written = shard.model_dump_json().encode("utf-8")
        write_atomic(path, written)
        return _Placed(shard=shard, digest=shard_digest(written))
    except OSError as error:
        problem = f"{path.name} cannot be read: {describe(error)}"
        raise SlurmError(problem, "check the permissions of the work directory") from error
    try:
        kept = Shard.model_validate_json(data)
    except ValidationError as error:
        problem = f"{path.name} is not a valid shard: {describe(error)}"
        raise SlurmError(problem, "use an empty work directory for this batch") from error
    if _indices(kept) != _indices(shard):
        problem = f"{path.name} holds other items than this batch's shard {number}"
        raise SlurmError(problem, "use an empty work directory for this batch")
    if data != _with_run_ids(shard, kept).model_dump_json().encode("utf-8"):
        problem = f"{path.name} differs from this batch's shard {number}"
        raise SlurmError(problem, "use an empty work directory for this batch")
    return _Placed(shard=kept, digest=shard_digest(data))


def _unfinished(directory: Path, number: int, placed: _Placed, worker: str) -> str:
    """Say why a shard has no result file, and how many rows its run ledger keeps.

    Args:
        directory (Path): The run directory.
        number (int): The shard number.
        placed (_Placed): The shard file on disk.
        worker (str): What ran the shard, for the message.

    Returns:
        str: The reason of the lost shard.
    """
    reason = f"{result_path(directory, number).name} was not written: the {worker} did not finish"
    try:
        kept = recorded_rows(ledger_path(directory, number), placed.shard, placed.digest)
    except LogError as error:
        return f"{reason}; {error.problem}"
    if not kept:
        return reason
    return f"{reason}; {len(kept)} of {len(placed.shard.items)} items are in its run ledger"


def _read_result(
    directory: Path, number: int, placed: _Placed, *, worker: str = "array task"
) -> ShardResult | ShardLost:
    """Read the result file of one shard and check that it is bound to that shard.

    Args:
        directory (Path): The work directory.
        number (int): The shard number.
        placed (_Placed): The shard file on disk, which the result must answer for, and the
            digest of the bytes the driver wrote or accepted; the file is never hashed again
            here, so a shard swapped on disk cannot vouch for a result computed from it.
        worker (str): What ran the shard, for the message of a missing file.

    Returns:
        ShardResult | ShardLost: The result, or why the file gives none: it is missing, cannot
            be read, is not a result file, is bound to another shard or answers for
            other items (other indices, run ids or labels than the shard file). A fit result
            in it without a sigma policy or with that of another rule reads with the policy decided
            again, so it costs no shard. A lost shard carries the run ids of the shard file, and the
            driver runs it again.
    """
    kept = placed.shard
    path = result_path(directory, number)
    try:
        data = read_capped(path, MAX_OBJECT_BYTES)
    except FileNotFoundError:
        return _lost(_unfinished(directory, number, placed, worker), kept)
    except OSError as error:
        return _lost(f"{path.name} cannot be read: {describe(error)}", kept)
    try:
        bound = ResultFile.model_validate_json(data)
    except ValidationError as error:
        return _lost(f"{path.name} is not a shard result: {describe(error)}", kept)
    if bound.shard_sha256 != placed.digest:
        shard_name = shard_path(directory, number).name
        reason = (
            f"{path.name} is bound to another shard: its shard SHA-256 differs from {shard_name}"
        )
        return _lost(reason, kept)
    result = bound.result
    answered = [(row.index, row.run_id, row.label) for row in result.rows]
    if answered != [(item.index, item.run_id, item.label) for item in kept.items]:
        return _lost(f"{path.name} answers for other items than its shard", kept)
    return result


def _run_worker(
    number: int, placed: _Placed, directory: Path, *, timeout: float | None
) -> ShardResult | ShardLost:
    """Run one shard of a run directory in a new worker process.

    Args:
        number (int): The shard number.
        placed (_Placed): The shard file on disk.
        directory (Path): The absolute run directory.
        timeout (float | None): Seconds the worker may run.

    Returns:
        ShardResult | ShardLost: The rows of its result file, or why there are none: a time
            limit, a non-zero exit with the last line of standard error, or a result file that
            is missing or not the shard's.
    """
    settings = {MANIFEST_ENV: str(directory / MANIFEST_NAME), _TASK_ENV: str(number)}
    done = _launch(_worker_argv(sys.executable), settings, timeout=timeout)
    if done.timed_out:
        return _lost("the worker was stopped at its time limit", placed.shard)
    if done.code != 0:
        said = _last_line(done.stderr)
        reason = f"the worker exited with code {done.code}" + (f": {said}" if said else "")
        return _lost(reason, placed.shard)
    return _read_result(directory, number, placed, worker="worker")


def _run_pool(
    shards: Sequence[Shard], executor: LocalPoolExecutor, key: Digest | None
) -> tuple[ShardResult | ShardLost, ...]:
    """Run the shards in at most ``workers`` processes at a time, from threads.

    Args:
        shards (Sequence[Shard]): The work.
        executor (LocalPoolExecutor): The pool settings.
        key (Digest | None): The batch key, for the manifest.

    Returns:
        tuple[ShardResult | ShardLost, ...]: One entry per shard, in shard order; every shard is
            lost if the temporary run directory cannot be written.
    """
    try:
        with tempfile.TemporaryDirectory(
            prefix="spectrafit-run-", ignore_cleanup_errors=True
        ) as made:
            directory = Path(made).resolve()
            (directory / RESULTS_FOLDER).mkdir(mode=_PRIVATE_DIRECTORY)
            _check_manifest(directory, key, len(shards))
            placed = [_place_shard(directory, number, shard) for number, shard in enumerate(shards)]
            work = partial(_run_worker, directory=directory, timeout=executor.timeout_seconds)
            with ThreadPoolExecutor(max_workers=executor.workers) as pool:
                return tuple(pool.map(work, range(len(placed)), placed))
    except OSError as error:
        reason = f"the temporary run directory cannot be written: {describe(error)}"
        return tuple(_lost(reason, shard) for shard in shards)


def _script_text(executor: SlurmExecutor, directory: Path, count: int) -> str:
    """Write the text of the sbatch array script.

    Args:
        executor (SlurmExecutor): The settings.
        directory (Path): The absolute work directory.
        count (int): The number of shards.

    Returns:
        str: The script: the ``#SBATCH`` lines, the manifest's path as an environment variable
            and the worker command, both quoted for ``sh``. ``exec`` puts the worker in the
            place of the shell, so a SIGTERM to the batch process reaches the worker.
    """
    python = executor.python if executor.python is not None else sys.executable
    lines = [
        "#!/bin/sh",
        f"#SBATCH --array=0-{count - 1}",
        f"#SBATCH --job-name={executor.job_name}",
        *(f"#SBATCH {directive}" for directive in executor.directives),
        f"export {MANIFEST_ENV}={shlex.quote(str(directory / MANIFEST_NAME))}",
        f"exec {shlex.join(_worker_argv(python))}",
    ]
    return "\n".join(lines) + "\n"


def _job_id(output: str) -> _Job | None:
    """Read the job from ``sbatch --parsable``, which prints ``id`` or ``id;cluster``.

    Args:
        output (str): Standard output of ``sbatch``.

    Returns:
        _Job | None: The id and the cluster, or None if the first line is neither form.
    """
    lines = output.strip().splitlines()
    found = _JOB_ID.fullmatch(lines[0].strip()) if lines else None
    return None if found is None else _Job(id=found.group(1), cluster=found.group(2))


def _ask(argv: Sequence[str], next_step: str) -> Completed:
    """Call a Slurm command with the controller time limit.

    Args:
        argv (Sequence[str]): The program, as a full path, and its arguments.
        next_step (str): What to do if the command does not answer in time.

    Returns:
        Completed: The finished call.

    Raises:
        SlurmError: The command did not answer within `CONTROLLER_TIMEOUT_SECONDS`.
    """
    done = _launch(argv, {}, timeout=CONTROLLER_TIMEOUT_SECONDS)
    if done.timed_out:
        name = Path(argv[0]).name
        problem = f"{name} did not answer within {CONTROLLER_TIMEOUT_SECONDS:g} s"
        raise SlurmError(problem, next_step)
    return done


def _submit(sbatch: str, script: Path, missing: Sequence[int]) -> _Job:
    """Submit the array tasks of the shards that have no result yet.

    Args:
        sbatch (str): The full path of ``sbatch``.
        script (Path): The submit script.
        missing (Sequence[int]): The shard numbers to run.

    Returns:
        _Job: The job.

    Raises:
        SlurmError: ``sbatch`` refuses the job, prints no job id or does not answer.
    """
    array = ",".join(str(number) for number in missing)
    next_step = "check the cluster, then run again with the same work directory"
    done = _ask([sbatch, "--parsable", f"--array={array}", str(script)], next_step)
    if done.code != 0:
        said = _last_line(done.stderr)
        problem = "sbatch refused the job" + (f": {said}" if said else "")
        next_step = (
            "check the directives and the account; finished shards in the work directory are "
            "kept, so run the batch again with the same work directory"
        )
        raise SlurmError(problem, next_step)
    job = _job_id(done.stdout)
    if job is None:
        problem = f"sbatch printed no job id: {shorten(done.stdout.strip()[:80])}"
        raise SlurmError(problem, "check that sbatch is the Slurm command and run again")
    return job


def _cancel(job: _Job) -> bool:
    """Try to cancel a job; a failure is reported, never raised.

    Args:
        job (_Job): The job.

    Returns:
        bool: True if ``scancel`` was found and succeeded.
    """
    scancel = _which("scancel")
    if scancel is None:
        return False
    done = _launch([scancel, job.id, *job.clusters()], {}, timeout=CONTROLLER_TIMEOUT_SECONDS)
    return done.code == 0 and not done.timed_out


def _wait(squeue: str, job: _Job, executor: SlurmExecutor) -> None:
    """Wait until the job has left the queue; cancel it if the time limit is reached first.

    Args:
        squeue (str): The full path of ``squeue``.
        job (_Job): The job.
        executor (SlurmExecutor): The polling interval and the time limit.

    Raises:
        SlurmError: ``squeue`` fails or does not answer, or the job is still queued at the time
            limit (after an attempt to cancel it).
    """
    start = _clock()
    look = [squeue, "-h", "-j", job.id, *job.clusters()]
    next_step = f"look at the job {job.id} with squeue, then run again with the same work directory"
    while True:
        done = _ask(look, next_step)
        if done.code != 0:
            if _GONE in done.stderr.lower():
                return
            said = _last_line(done.stderr)
            problem = "squeue failed" + (f": {said}" if said else "")
            raise SlurmError(
                problem, "check the cluster, then run again with the same work directory"
            )
        if not done.stdout.strip():
            return
        if executor.timeout_seconds is not None and _clock() - start >= executor.timeout_seconds:
            fate = "was cancelled" if _cancel(job) else "could not be cancelled"
            problem = (
                f"the job {job.id} was still queued after {executor.timeout_seconds:g} s and {fate}"
            )
            next_step = (
                "raise timeout_seconds or look at the job with squeue; run again with the same "
                "work directory and finished shards are kept"
            )
            raise SlurmError(problem, next_step)
        _sleep(executor.poll_seconds)


def _run_slurm(
    shards: Sequence[Shard], executor: SlurmExecutor, key: Digest | None
) -> tuple[ShardResult | ShardLost, ...]:
    """Run the shards that have no result in the work directory as one job array.

    Args:
        shards (Sequence[Shard]): The work; shard ``k`` is array task ``k``.
        executor (SlurmExecutor): The settings.
        key (Digest | None): The batch key, written to the manifest and checked on a restart.

    Returns:
        tuple[ShardResult | ShardLost, ...]: One entry per shard, in shard order; the rows a
            first run left on disk are returned as they are, and a shard that is still lost
            carries the run ids of its shard file.

    Raises:
        SlurmError: No batch key, no ``sbatch`` or ``squeue``, a work directory that cannot be
            made private, a result directory that is a link, another batch or other software in
            the work directory, a kept shard file that differs from the driver's shard, a
            refused job, a call that does not answer, or a wait that runs out of time.
    """
    if key is None:
        problem = "a Slurm run needs the key of the batch"
        raise SlurmError(problem, "pass batch_key to execute")
    sbatch, squeue = _require_program("sbatch"), _require_program("squeue")
    directory = _private_directory(executor.work_dir)
    _check_manifest(directory, key, len(shards))
    if (directory / RESULTS_FOLDER).is_symlink():
        problem = f"the result directory {RESULTS_FOLDER} is a link"
        raise SlurmError(problem, "use an empty work directory for this batch")
    _private_directory(directory / RESULTS_FOLDER)
    kept = [_place_shard(directory, number, shard) for number, shard in enumerate(shards)]
    found = {number: _read_result(directory, number, placed) for number, placed in enumerate(kept)}
    missing = [number for number, answer in found.items() if isinstance(answer, ShardLost)]
    if missing:
        script = directory / _SCRIPT_NAME
        write_atomic(script, _script_text(executor, directory, len(shards)).encode("utf-8"))
        job = _submit(sbatch, script, missing)
        _LOG.debug("submitted job %s for %d of %d shards", job.id, len(missing), len(shards))
        _wait(squeue, job, executor)
        for number in missing:
            found[number] = _read_result(directory, number, kept[number])
    return tuple(found[number] for number in range(len(shards)))


def execute(
    shards: Sequence[Shard],
    executor: Executor,
    *,
    engine: Engine | None,
    batch_key: Digest | None = None,
) -> tuple[ShardResult | ShardLost, ...]:
    """Run the shards of a batch with an executor.

    The inline executor uses ``engine``. A pool or Slurm worker is a new process that always
    uses spectrafit-core, so the batch driver refuses an engine for them; this function does
    not look at it for them.

    Args:
        shards (Sequence[Shard]): The work; each shard is independent of the others.
        executor (Executor): Where to run it.
        engine (Engine | None): The solver of the inline executor; None uses spectrafit-core.
        batch_key (Digest | None): The `SpecKey` of the batch, which a Slurm work directory
            records so that only the same batch is resumed in it; required for Slurm, only
            recorded for the pool and ignored inline.

    Returns:
        tuple[ShardResult | ShardLost, ...]: One entry per shard, in shard order, whatever
            happened to the shards; nothing is started for no shards.

    Raises:
        SlurmError: Only for Slurm; see `SlurmExecutor`.
    """  # noqa: DOC502  # raised in `_run_slurm`
    if not shards:
        return ()
    if isinstance(executor, InlineExecutor):
        return tuple(run_shard(shard, engine=engine) for shard in shards)
    if isinstance(executor, LocalPoolExecutor):
        return _run_pool(shards, executor, batch_key)
    return _run_slurm(shards, executor, batch_key)


def shards_for(master: Shard, executor: Executor) -> tuple[Shard, ...]:
    """Split the master shard of a batch into the shards an executor runs.

    Args:
        master (Shard): All work items of the batch in one shard.
        executor (Executor): Where the work will run.

    Returns:
        tuple[Shard, ...]: ``(master,)`` for the inline executor; round-robin shards otherwise,
            at most ``workers`` for the pool and ``shards`` for Slurm.
    """
    if isinstance(executor, InlineExecutor):
        return (master,)
    if isinstance(executor, LocalPoolExecutor):
        return split_shard(master, executor.workers)
    return split_shard(master, executor.shards)
