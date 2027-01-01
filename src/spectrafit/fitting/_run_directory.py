"""The run directory of a batch: the manifest, the shard files, the results and the run ledger.

A pool or Slurm run lives in one directory that the driver prepares and the workers share:

- ``manifest.json``, a `RunManifest`: the batch key, the software versions, the name of every
  shard file and the name of the result directory. It is the only input a worker is pointed to
  (the environment variable `MANIFEST_ENV`); every other file a worker opens is named in it;
- ``shard-<k>.json``: the work of worker ``k``, with every fit setting of the batch;
- ``results/``: the result directory, the only place a worker writes to. It
  holds ``result-<k>.json``, which appears whole or not at all, and ``ledger-<k>.jsonl``.

The ``ledger-<k>.jsonl`` files together are the run ledger of the batch: one line,
a `LedgerLine`, for every finished fit, written before the next fit starts. A worker that was
stopped or killed is started again with the same directory; it keeps every recorded row and fits
only the rest. Each shard has a file of its own, so each file has one writer and no lock on a
network file system is needed. This is not the project's ledger of commit attempts
(`spectrafit.project.ledger`), and nothing here reads or writes a project.

Reading the ledger can only cost a fit, never invent one: a line counts only if it is a whole,
valid `LedgerLine`, names the SHA-256 of the shard file the worker read (as the result files do)
and answers for an item of that shard. Any other line, such as the half line a
kill leaves, is passed over and its item is fitted again; one that is no whole entry is logged as a
warning. A line is trusted as much as a result
file: the directory is private to its owner, and a changed number inside a line that is still
valid is not noticed. An append is therefore not synced to
the disk: a machine that loses power loses the last rows, which are then fitted again.
"""

import logging
import os
from pathlib import Path
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from spectrafit.errors import KEPT, LogError, LogWriteError, describe
from spectrafit.fitting._shard import RESULTS_FOLDER, Shard, ShardRow, shard_path
from spectrafit.project.identities import Digest
from spectrafit.project.ledger import LEDGER_OPEN_FLAGS
from spectrafit.schema.io import MAX_OBJECT_BYTES, read_capped

_LOG = logging.getLogger(__name__)

_FROZEN = ConfigDict(frozen=True, extra="forbid")

MANIFEST_ENV: Final = "SPECTRAFIT_RUN_MANIFEST"
"""The environment variable that names the manifest a worker runs, as an absolute path."""

MANIFEST_NAME: Final = "manifest.json"
"""The name of the manifest in the run directory."""

_OWNER_ONLY: Final = 0o600
_NEWLINE: Final = b"\n"

type ShardFileName = Annotated[str, Field(pattern=r"^shard-(0|[1-9][0-9]*)\.json$")]
"""The name of a shard file beside the manifest; no directory part can be written in it."""


class RunManifest(BaseModel):
    """What a run directory says about the batch it holds, and all a worker is told.

    Attributes:
        format (Literal[2]): The manifest format; 2 names the files.
        batch_key (Digest | None): The key of the batch; run ids are not part of it. None only
            in the temporary directory of a pool run without a key, which is never resumed.
        shards (tuple[ShardFileName, ...]): The shard files beside the manifest; worker ``k``
            reads the one at position ``k``.
        results (Literal['results']): The result directory beside the manifest.
        software (str): The installed versions that started the batch.
    """

    model_config = _FROZEN

    format: Literal[2] = 2
    batch_key: Digest | None
    shards: tuple[ShardFileName, ...] = Field(min_length=1)
    results: Literal["results"] = RESULTS_FOLDER
    software: str = Field(min_length=1)


class LedgerLine(BaseModel):
    """One line of the run ledger: a finished fit, bound to the shard it was asked for by.

    Attributes:
        format (Literal[1]): The line format.
        shard_sha256 (Digest): `spectrafit.fitting._shard.shard_digest` of the shard file the
            worker read.
        row (ShardRow): The finished row: ``ok``, ``warning`` or ``failed``.
    """

    model_config = _FROZEN

    format: Literal[1] = 1
    shard_sha256: Digest
    row: ShardRow


def shard_names(count: int) -> tuple[str, ...]:
    """Name the shard files of a batch, for its manifest.

    Args:
        count (int): The number of shards.

    Returns:
        tuple[str, ...]: ``shard-0.json`` to ``shard-<count - 1>.json``.

    Examples:
        >>> shard_names(2)
        ('shard-0.json', 'shard-1.json')
    """
    return tuple(shard_path(Path(), number).name for number in range(count))


def ledger_path(directory: Path, number: int) -> Path:
    """Name the run-ledger file of shard ``number``.

    Args:
        directory (Path): The run directory.
        number (int): The shard number.

    Returns:
        Path: ``results/ledger-<number>.jsonl`` in the directory.
    """
    return directory.joinpath(RESULTS_FOLDER, f"ledger-{number}").with_suffix(".jsonl")


def _line_of(text: bytes, number: int, name: str) -> LedgerLine | None:
    """Parse one line of the run ledger; a damaged one is logged as a warning.

    Args:
        text (bytes): The line without its newline.
        number (int): Its place in the file, from 1.
        name (str): The name of the file.

    Returns:
        LedgerLine | None: The line, or None if it is not a whole, valid one.
    """
    try:
        return LedgerLine.model_validate_json(text)
    except ValidationError as error:
        _LOG.warning(
            "line %d of %s is no whole entry and is passed over: %s",
            number,
            name,
            describe(error),
            extra=KEPT,
        )
        return None


def recorded_rows(path: Path, shard: Shard, digest: Digest) -> dict[int, ShardRow]:
    """Read the finished rows of one shard from its run-ledger file.

    Args:
        path (Path): The ledger file; a missing file has no rows.
        shard (Shard): The shard the rows must answer for.
        digest (Digest): The SHA-256 of the shard file, which a line must name.

    Returns:
        dict[int, ShardRow]: The rows by item index; the first line of an item counts, so a
            recorded row never changes.

    Raises:
        LogError: The file exists and cannot be read, or is larger than `MAX_OBJECT_BYTES`.
    """
    try:
        data = read_capped(path, MAX_OBJECT_BYTES)
    except FileNotFoundError:
        return {}
    except OSError as error:
        problem = f"{path.name} cannot be read: {describe(error)}"
        raise LogError(problem, "check the permissions of the run directory") from error
    asked = {(item.index, item.run_id, item.label) for item in shard.items}
    rows: dict[int, ShardRow] = {}
    for number, text in enumerate(data.split(_NEWLINE), start=1):
        line = _line_of(text, number, path.name) if text else None
        if line is None or line.shard_sha256 != digest or line.row.status in {"cancelled", "lost"}:
            continue
        if (line.row.index, line.row.run_id, line.row.label) in asked:
            rows.setdefault(line.row.index, line.row)
    return rows


def record_row(path: Path, row: ShardRow, digest: Digest) -> None:
    """Append one finished row to a run-ledger file.

    The file is opened so that a symbolic link is refused, and created with mode ``0o600``. If a
    kill left a last line without its newline, the newline is written first, so the new line
    stands on its own.

    Args:
        path (Path): The ledger file; its directory must exist.
        row (ShardRow): The finished row.
        digest (Digest): The SHA-256 of the shard file.

    Raises:
        LogWriteError: The line cannot be written.
    """
    line = LedgerLine(shard_sha256=digest, row=row).model_dump_json().encode("utf-8")
    try:
        descriptor = os.open(path, LEDGER_OPEN_FLAGS, _OWNER_ONLY)
        with os.fdopen(descriptor, "r+b") as handle:
            if handle.seek(0, os.SEEK_END) > 0:
                handle.seek(-1, os.SEEK_END)
                if handle.read(1) != _NEWLINE:
                    handle.write(_NEWLINE)
            handle.write(line + _NEWLINE)
    except OSError as error:
        problem = f"{path.name} cannot be written: {describe(error)}"
        next_step = "check the free space and the permissions of the result directory"
        raise LogWriteError(problem, next_step) from error
