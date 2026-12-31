"""The worker of a batch: ``python -I -m spectrafit.fitting._worker``.

One entry serves the local pool, a Slurm job array and a container. It
takes no arguments and never reads standard input. Two environment variables point it at its
work, everything else comes from the files they lead to:

- ``SPECTRAFIT_RUN_MANIFEST``: the absolute path of the run's ``manifest.json``, a `RunManifest`;
- the shard number ``k``: ``SLURM_ARRAY_TASK_ID`` (a Slurm array task, or the pool, which sets
  it) or, where that is not set, ``JOB_COMPLETION_INDEX`` (a Kubernetes Indexed Job).

It reads the shard file at position ``k`` of the manifest, which holds the spectra, the models
and every fit setting, and writes only into the run's result directory: each finished fit as a
line of the run ledger ``ledger-<k>.jsonl``, and, once every item has its row, ``result-<k>.json``,
a `ResultFile` that names the SHA-256 of the shard bytes it read. The result file
appears whole or not at all, with mode ``0o600``: it is written under a temporary name and
renamed with `os.replace`. An item that the run ledger already holds is not fitted again, so a
worker started again after a kill fits only the rest.

On SIGTERM the worker finishes the fit it is in, records it, writes no result file unless that
was the last item, and exits with code 0. Exit code 0 therefore means "stopped in order", not
"shard finished": only the result file says that, and the batch driver looks for it. A SIGTERM
that comes while Python still imports the packages, before any fit, ends the process like any
other program; it has recorded nothing by then.

Items that fail are rows of the result and leave the exit code 0 too. A manifest or shard that
cannot be read, an argument, or an output that cannot be written give exit code
`EXIT_BAD_INPUT` and one client-safe line on standard error, naming no directory.
A warning, such as one of a damaged line of the run ledger, is a line on standard error too and
does not change the exit code.
"""

import os
import signal
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final

from pydantic import ValidationError

from spectrafit.errors import SpectraFitError, describe, terminal_text, warnings_on_stderr
from spectrafit.fitting._run_directory import (
    MANIFEST_ENV,
    RunManifest,
    ledger_path,
    record_row,
    recorded_rows,
)
from spectrafit.fitting._shard import (
    ResultFile,
    Shard,
    ShardResult,
    ShardRow,
    result_path,
    shard_digest,
    shard_rows,
    write_atomic,
)
from spectrafit.fitting.batch import BatchError
from spectrafit.project.identities import Digest
from spectrafit.schema.io import MAX_OBJECT_BYTES, read_capped

EXIT_BAD_INPUT: Final = 2
"""Exit code for an argument, an input that cannot be read or an output that cannot be written."""

TASK_ENVS: Final = ("SLURM_ARRAY_TASK_ID", "JOB_COMPLETION_INDEX")
"""The environment variables that may hold the shard number; the first one that is set counts."""


def _read(path: Path) -> bytes:
    """Read an input file of the run.

    Args:
        path (Path): The manifest or a shard file.

    Returns:
        bytes: Its content.

    Raises:
        BatchError: The file cannot be read or is larger than `MAX_OBJECT_BYTES`.
    """
    try:
        return read_capped(path, MAX_OBJECT_BYTES)
    except OSError as error:
        problem = f"{path.name} cannot be read: {describe(error)}"
        next_step = "check that the run directory holds the files of this batch"
        raise BatchError(problem, next_step) from error


def _shard_of(data: bytes, source: str) -> Shard:
    """Parse a shard.

    Args:
        data (bytes): The shard as JSON.
        source (str): The name of its file, for the message.

    Returns:
        Shard: The validated shard.

    Raises:
        BatchError: The data are not a valid shard.
    """
    try:
        return Shard.model_validate_json(data)
    except ValidationError as error:
        problem = f"{source} is not a valid shard: {describe(error)}"
        next_step = "pass a shard written by the batch driver of the same SpectraFit version"
        raise BatchError(problem, next_step) from error


def _manifest_path(environ: Mapping[str, str]) -> Path:
    """Read where the manifest is.

    Args:
        environ (Mapping[str, str]): The environment.

    Returns:
        Path: The absolute path of the manifest.

    Raises:
        BatchError: The variable is missing, empty, relative or holds a NUL byte.
    """
    text = environ.get(MANIFEST_ENV, "")
    if "\0" in text or not Path(text).is_absolute():
        problem = f"{MANIFEST_ENV} is not set to an absolute path"
        next_step = f"set {MANIFEST_ENV} to the manifest.json the batch driver wrote"
        raise BatchError(problem, next_step)
    return Path(text)


def _manifest_of(data: bytes, source: str) -> RunManifest:
    """Parse a run manifest.

    Args:
        data (bytes): The manifest as JSON.
        source (str): The name of its file, for the message.

    Returns:
        RunManifest: The validated manifest.

    Raises:
        BatchError: The data are not a valid manifest.
    """
    try:
        return RunManifest.model_validate_json(data)
    except ValidationError as error:
        problem = f"{source} is not a run manifest: {describe(error)}"
        next_step = "use a manifest written by the batch driver of the same SpectraFit version"
        raise BatchError(problem, next_step) from error


def _task_number(environ: Mapping[str, str], count: int) -> int:
    """Read the number of this worker's shard.

    Args:
        environ (Mapping[str, str]): The environment.
        count (int): How many shards the manifest names.

    Returns:
        int: The shard number, below ``count``.

    Raises:
        BatchError: No variable is set, the first one set is not a non-negative integer, or the
            manifest names no such shard.
    """
    name = next((name for name in TASK_ENVS if name in environ), TASK_ENVS[0])
    text = environ.get(name, "")
    if not (text.isascii() and text.isdigit()):
        problem = f"{name} is not set to a non-negative integer"
        next_step = f"run the worker as an array task, or set {' or '.join(TASK_ENVS)}"
        raise BatchError(problem, next_step)
    number = int(text) if len(text) <= len(str(count)) else count
    if number >= count:
        problem = f"{name} is {text[:20]}, but the manifest names {count} shards"
        raise BatchError(problem, f"use shard numbers 0 to {count - 1}")
    return number


def _results_directory(run: Path, manifest: RunManifest) -> None:
    """Require the result directory to be a real directory below the run directory.

    Args:
        run (Path): The run directory.
        manifest (RunManifest): Its manifest, which names the result directory.

    Raises:
        BatchError: The directory is missing, or is a link that would lead the writes elsewhere.
    """
    results = run / manifest.results
    if results.is_symlink() or not results.is_dir():
        problem = f"the result directory {manifest.results} is missing or is a link"
        raise BatchError(problem, "use the run directory as the batch driver made it")


def _finish_rows(
    shard: Shard, ledger: Path, digest: Digest, stopping: Callable[[], bool]
) -> tuple[ShardRow, ...]:
    """Fit the items that are not recorded yet and record each one before the next.

    Args:
        shard (Shard): The work.
        ledger (Path): The run-ledger file of the shard.
        digest (Digest): The SHA-256 of the shard file.
        stopping (Callable[[], bool]): Asked before every item: True ends the work here.

    Returns:
        tuple[ShardRow, ...]: The rows in item order; fewer than the items if told to stop.
    """
    kept = recorded_rows(ledger, shard, digest)
    source = shard_rows(shard, engine=None, kept=kept)
    rows: list[ShardRow] = []
    while len(rows) < len(shard.items) and not stopping():
        row = next(source)
        if row.index not in kept and row.status != "cancelled":
            record_row(ledger, row, digest)
        rows.append(row)
    return tuple(rows)


def _run_task(environ: Mapping[str, str], stopping: Callable[[], bool]) -> str:
    """Run this worker's shard and write its result file, bound to the bytes it read.

    Args:
        environ (Mapping[str, str]): The environment, which names the manifest and the shard.
        stopping (Callable[[], bool]): Tells whether the worker was asked to stop.

    Returns:
        str: What to say on standard error: nothing for a finished shard, or how far a stopped
            worker came.

    Raises:
        BatchError: An input cannot be read or is not valid, or an output cannot be written.
    """
    path = _manifest_path(environ)
    manifest = _manifest_of(_read(path), path.name)
    number = _task_number(environ, len(manifest.shards))
    run, name = path.parent, manifest.shards[number]
    _results_directory(run, manifest)
    data = _read(run / name)
    shard, digest = _shard_of(data, name), shard_digest(data)
    rows = _finish_rows(shard, ledger_path(run, number), digest, stopping)
    if len(rows) < len(shard.items):
        return f"stopped after {len(rows)} of {len(shard.items)} items of {name}; run it again\n"
    target = result_path(run, number)
    bound = ResultFile(shard_sha256=digest, result=ShardResult(rows=rows))
    try:
        write_atomic(target, bound.model_dump_json().encode("utf-8"))
    except OSError as error:
        problem = f"{target.name} cannot be written: {describe(error)}"
        next_step = "check the free space and the permissions of the result directory"
        raise BatchError(problem, next_step) from error
    return ""


def _refuse_arguments(argv: Sequence[str]) -> None:
    """Refuse every argument: the worker's settings come from the environment and its files.

    Args:
        argv (Sequence[str]): The arguments after the module name.

    Raises:
        BatchError: There is an argument.
    """
    if argv:
        problem = f"the worker takes no arguments, got {len(argv)}"
        raise BatchError(problem, f"set {MANIFEST_ENV} and {TASK_ENVS[0]} instead")


def main(
    argv: Sequence[str], environ: Mapping[str, str], stopping: Callable[[], bool]
) -> tuple[int, str]:
    """Run one shard; the body of ``python -I -m spectrafit.fitting._worker``.

    Args:
        argv (Sequence[str]): The arguments after the module name; any argument is refused.
        environ (Mapping[str, str]): The environment; see the module for the variables read.
        stopping (Callable[[], bool]): Asked before every item; True stops the worker in order.

    Returns:
        tuple[int, str]: Exit code and standard error text. 0 for a finished shard (no text) and
            for a worker that was stopped (how far it came); `EXIT_BAD_INPUT` and one line for
            a refused input.
    """
    try:
        _refuse_arguments(argv)
        return 0, _run_task(environ, stopping)
    except SpectraFitError as error:
        return EXIT_BAD_INPUT, " ".join(str(error).split()) + "\n"


def stop_on_sigterm() -> Callable[[], bool]:
    """Turn SIGTERM into a request to stop after the current fit.

    The handler only sets a flag, so a fit that is running is never interrupted. It can be
    installed from the main thread only.

    Returns:
        Callable[[], bool]: Tells whether SIGTERM has arrived.
    """
    asked = threading.Event()
    signal.signal(signal.SIGTERM, lambda _number, _frame: asked.set())
    return asked.is_set


if __name__ == "__main__":
    with warnings_on_stderr():
        code, err = main(sys.argv[1:], os.environ, stop_on_sigterm())
    sys.stderr.write(terminal_text(err))  # the process boundary
    sys.exit(code)
