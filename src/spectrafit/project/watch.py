"""Folder watching for a bound project: a pure poll step plus a thin loop.

`poll_once` decides, for each file of one listing, whether to `wait`, `submit` or `skip` it. It
reads nothing but its arguments: the listing (name, size, modification time), what the previous
poll saw, the SHA-256 values the project already holds, and an injected hash function that it
calls only for a stable file that has no decision yet: once when it becomes stable, and again in
each later poll while it cannot be read. A file is *stable* once its size and
modification time were the same in `stable_polls` consecutive polls, the first sight included;
`stable_polls` is at least 2, so a file that is still being written is never taken on first
sight. A stable file whose hash the project holds is skipped with a reason that names the hash, so
a restarted watcher refits nothing; of files with equal bytes that become stable in one poll only
the first in path order is submitted. Every file therefore ends in `submit` or `skip`, and keeps
`wait` only while it changes; each decision carries a non-empty reason.

`watch_loop` is the thin loop: list the folder, call `poll_once`, hand each `submit` to an
injected function that makes the runs, and append one `WatchTick` to the operation log for a
poll that submitted anything. The injected `submit` keeps this module below the read and fit
units; `spectrafit.cli.watch` wires it to the read, fit and commit steps. The hashes the project
holds are those of the files its stored runs were fitted from, plus those that `WatchTick` lines
recorded (`held_hashes`); a tick stopped midway still records the files it stored.

A `submit` may find that a file has to wait, because its axis looks like the wrong column. Nothing
of it is stored and no tick names it, so the next watch with other options takes it. The running
watch tells it once and leaves it alone until it changes or a person has fitted it.

`WatchPollOnce` is the view step behind the MCP tool and the notebook function: one poll that
returns the decisions and submits nothing. It opens a file only to hash it, so it cannot tell that
the axis looks wrong: such a file is a `submit` like any other, and the read warns.
"""

import errno
import fnmatch
import hashlib
import logging
import math
import os
import stat
import time
from collections.abc import Callable, Collection, Iterable, Mapping
from pathlib import Path
from typing import BinaryIO, ClassVar, Final, Literal, override

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from spectrafit.errors import KEPT, SpectraFitError
from spectrafit.project.hashing import ContentHash
from spectrafit.project.registry import REGISTRY
from spectrafit.project.session import PathOutsideProjectError, ProjectBindingError, ProjectSession
from spectrafit.project.tiers import DerivedTable, ModelledResult, PreparedSignal, RawSignal
from spectrafit.steps import Door, Effect, FetchDocument, Step, Unit, register_step

_LOG: Final = logging.getLogger(__name__)

MIN_STABLE_POLLS: Final = 2
"""Fewest polls a file must look the same in before it is taken; also the default."""

MAX_WATCHED_BYTES: Final = 256 * 2**20
"""Largest file a watch hashes: the largest byte cap the table readers accept, 256 MiB. A larger
file could not be read, so it is skipped without being hashed."""

DEFAULT_INTERVAL_SECONDS: Final = 10.0
"""Seconds between two polls of `watch_loop`."""

WATCH_TICK_KIND: Final = "watch_tick"
"""The operation-log kind of a poll that submitted files."""

WAITS: Final = "its axis may be the wrong column, so it waits for other options"
"""Why a poll of a running watch leaves a file alone that its submit let wait."""

type Action = Literal["wait", "submit", "skip"]
"""What a poll decides for one file."""


class WatchError(SpectraFitError, ValueError):
    """A watch cannot start or a poll cannot run as asked."""


class FileObservation(BaseModel):
    """One file of a listing, as the poll sees it.

    Attributes:
        path (str): Path of the file, relative to the watched folder, POSIX form.
        size (int): Size in bytes.
        mtime_ns (int): Modification time in nanoseconds since the epoch; negative for a file
            dated before 1970, which a poll compares like any other.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str = Field(min_length=1)
    size: int = Field(ge=0)
    mtime_ns: int


class Decision(BaseModel):
    """What a poll decided for one file.

    Attributes:
        path (str): The file, as in the listing.
        action (Action): `wait` while it changes or is too new, `submit` once it is stable and
            unknown, `skip` once it is stable and known, was already taken, or cannot be read.
        reason (str): Why, in words; never empty.
        sha256 (ContentHash | None): The file's hash for `submit` and for a `skip` that names
            it; None for `wait` and for the `skip` of a file that cannot be read.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str = Field(min_length=1)
    action: Action
    reason: str = Field(min_length=1)
    sha256: ContentHash | None = None


class Seen(BaseModel):
    """What the previous poll knew of one file: the state `poll_once` carries on.

    Attributes:
        path (str): The file.
        size (int): Its size at the last poll.
        mtime_ns (int): Its modification time at the last poll; negative before 1970.
        stable (int): Consecutive polls, the last included, with this size and time; at least 1.
        decided (Decision | None): The `submit` or `skip` taken for this exact content; None
            while it waits, and for a file that could not be read, which is hashed again.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str = Field(min_length=1)
    size: int = Field(ge=0)
    mtime_ns: int
    stable: int = Field(ge=1)
    decided: Decision | None = None


class PollResult(BaseModel):
    """The outcome of one poll.

    Attributes:
        decisions (tuple[Decision, ...]): One per listed file, in path order.
        seen (tuple[Seen, ...]): The state for the next poll, one per listed file.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    decisions: tuple[Decision, ...]
    seen: tuple[Seen, ...]


def _decide(
    file: FileObservation,
    before: Seen | None,
    held: Collection[str],
    hash_file: Callable[[str], ContentHash],
    stable_polls: int,
) -> tuple[Decision, Seen]:
    """Decide one file and give its state for the next poll.

    Args:
        file (FileObservation): The file now.
        before (Seen | None): What the previous poll knew of it.
        held (Collection[str]): The hashes the project already holds.
        hash_file (Callable[[str], ContentHash]): Hashes a file by its listed path.
        stable_polls (int): Polls a file must look the same in.

    Returns:
        tuple[Decision, Seen]: The decision and the new state.
    """
    same = before is not None and (before.size, before.mtime_ns) == (file.size, file.mtime_ns)
    if before is None or not same:
        reason = "new file, seen once" if before is None else "size or time changed since last poll"
        decision = Decision(path=file.path, action="wait", reason=reason)
        return decision, Seen(path=file.path, size=file.size, mtime_ns=file.mtime_ns, stable=1)
    stable = min(before.stable + 1, stable_polls)
    if before.decided is not None:
        decision = _again(before.decided)
    elif stable < stable_polls:
        reason = f"unchanged in {stable} of {stable_polls} polls"
        decision = Decision(path=file.path, action="wait", reason=reason)
    else:
        decision = _hashed(file.path, hash_file, held, stable_polls)
    taken = decision if decision.sha256 is not None else None
    state = Seen(
        path=file.path,
        size=file.size,
        mtime_ns=file.mtime_ns,
        stable=stable,
        decided=before.decided if before.decided is not None else taken,
    )
    return decision, state


def _hashed(
    path: str,
    hash_file: Callable[[str], ContentHash],
    held: Collection[str],
    stable_polls: int,
) -> Decision:
    """Hash a stable file and decide it; a file that cannot be read is skipped for this poll.

    A stable file never keeps `wait`: one that vanished after the listing or that
    cannot be read is a `skip` without a hash, which `_decide` does not keep as taken, so each
    later poll hashes it again and submits it once it can be read.

    Args:
        path (str): The file.
        hash_file (Callable[[str], ContentHash]): Hashes a file by its listed path.
        held (Collection[str]): The hashes the project already holds.
        stable_polls (int): Polls it looked the same in.

    Returns:
        Decision: `_unreadable` if hashing raised an `OSError`, else as `_taken`.
    """
    try:
        sha256 = hash_file(path)
    except OSError as error:
        return _unreadable(path, error)
    return _taken(path, sha256, held, stable_polls)


def _unreadable(path: str, error: OSError) -> Decision:
    """Skip a file that cannot be read now, naming the operating system's reason.

    Args:
        path (str): The file.
        error (OSError): What hashing it raised.

    Returns:
        Decision: A `skip` without a hash.
    """
    reason = f"the file cannot be read now ({error.strerror or 'no reason given'})"
    return Decision(path=path, action="skip", reason=reason)


def _again(decided: Decision) -> Decision:
    """Say that a file taken before is left alone.

    Args:
        decided (Decision): The `submit` or `skip` taken for this content.

    Returns:
        Decision: A `skip` that names the same hash.
    """
    if decided.action == "skip":
        return decided
    reason = f"already submitted by this watcher (sha256 {decided.sha256})"
    return Decision(path=decided.path, action="skip", reason=reason, sha256=decided.sha256)


def _taken(path: str, sha256: ContentHash, held: Collection[str], stable_polls: int) -> Decision:
    """Decide a stable file by its hash.

    Args:
        path (str): The file.
        sha256 (ContentHash): Its hash.
        held (Collection[str]): The hashes the project already holds.
        stable_polls (int): Polls it looked the same in.

    Returns:
        Decision: `skip` naming the hash if the project holds it, else `submit`.
    """
    if sha256 in held:
        reason = f"already in the store (sha256 {sha256})"
        return Decision(path=path, action="skip", reason=reason, sha256=sha256)
    reason = f"unchanged in {stable_polls} polls and sha256 {sha256} is not in the store"
    return Decision(path=path, action="submit", reason=reason, sha256=sha256)


def _submitted_once(
    decision: Decision, state: Seen, taken: Mapping[ContentHash, str]
) -> tuple[Decision, Seen]:
    """Turn a `submit` into a `skip` if this poll already submits a file with the same bytes.

    Args:
        decision (Decision): The decision of one file.
        state (Seen): Its state for the next poll.
        taken (Mapping[ContentHash, str]): The file this poll submits for each hash so far.

    Returns:
        tuple[Decision, Seen]: Both unchanged, or the `skip` that names the other file.
    """
    sha256 = decision.sha256
    if decision.action != "submit" or sha256 is None or sha256 not in taken:
        return decision, state
    reason = f"same bytes as {taken[sha256]}, which is taken (sha256 {sha256})"
    twin = Decision(path=decision.path, action="skip", reason=reason, sha256=sha256)
    return twin, state.model_copy(update={"decided": twin})


def poll_once(
    listing: Iterable[FileObservation],
    previous: Iterable[Seen],
    held: Collection[str],
    hash_file: Callable[[str], ContentHash],
    *,
    stable_polls: int = MIN_STABLE_POLLS,
) -> PollResult:
    """Decide every file of one listing; pure apart from ``hash_file``.

    Of several files with equal bytes that would be submitted in this poll, the first in path
    order is; the others are a `skip` that names it.

    Args:
        listing (Iterable[FileObservation]): The files now; a path listed twice is refused.
        previous (Iterable[Seen]): The state the previous poll returned; empty at the first
            poll. A file missing from ``listing`` is forgotten.
        held (Collection[str]): The hashes the project already holds.
        hash_file (Callable[[str], ContentHash]): Hashes one file by its listed path; called only
            for a stable file without a decision: once when it becomes stable, again in each
            later poll while it raises `OSError`.
        stable_polls (int): Consecutive polls a file must look the same in; at least
            `MIN_STABLE_POLLS`.

    Returns:
        PollResult: One decision per file in path order, and the state for the next poll.

    Raises:
        WatchError: ``stable_polls`` is below the minimum, or a path is listed twice.
    """
    if stable_polls < MIN_STABLE_POLLS:
        problem = f"stable_polls is {stable_polls}, below the minimum {MIN_STABLE_POLLS}"
        raise WatchError(problem, f"use stable_polls of {MIN_STABLE_POLLS} or more")
    files = sorted(listing, key=lambda file: file.path)
    if len({file.path for file in files}) != len(files):
        problem = "a path is listed twice"
        raise WatchError(problem, "list each file once")
    known = {seen.path: seen for seen in previous}
    taken: dict[ContentHash, str] = {}
    decisions: list[Decision] = []
    states: list[Seen] = []
    for file in files:
        made = _decide(file, known.get(file.path), held, hash_file, stable_polls)
        decision, state = _submitted_once(*made, taken)
        if decision.action == "submit" and decision.sha256 is not None:
            taken[decision.sha256] = file.path
        decisions.append(decision)
        states.append(state)
    return PollResult(decisions=tuple(decisions), seen=tuple(states))


def open_unlinked(path: Path) -> BinaryIO:
    """Open a regular file for reading bytes, not through a link and without waiting.

    A file can be swapped for a link or a named pipe after it was listed or looked at, so the
    opening itself refuses a link, where the system has a no-follow open (Linux and macOS), and the
    open file is checked, not the path.

    Args:
        path (Path): The file; only its last part is protected against a link.

    Returns:
        BinaryIO: The open file; the caller closes it.

    Raises:
        OSError: The file cannot be opened, is a link (``errno.ELOOP``) or is no regular file
            (``errno.EINVAL``).
    """
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    descriptor = os.open(path, flags | getattr(os, "O_BINARY", 0))
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise OSError(errno.EINVAL, "not a regular file", str(path))
    return os.fdopen(descriptor, "rb")


def sha256_of_file(path: Path, *, limit: int = MAX_WATCHED_BYTES) -> ContentHash:
    """Hash a file's bytes in the form the store records (``sha256:`` and 64 hex digits).

    The file is opened with `open_unlinked`. A file over the limit is refused by its size
    before a byte is read; one that grows while it is read is refused as soon as it passes it.

    Args:
        path (Path): The file.
        limit (int): Most bytes that are hashed.

    Returns:
        ContentHash: Its hash.

    Raises:
        OSError: As `open_unlinked`, or the file is larger than ``limit`` (``errno.EFBIG``).
    """
    too_large = f"larger than {limit} bytes"
    digest = hashlib.sha256()
    with open_unlinked(path) as handle:
        if os.fstat(handle.fileno()).st_size > limit:
            raise OSError(errno.EFBIG, too_large, str(path))
        read = 0
        for block in iter(lambda: handle.read(1 << 20), b""):
            read += len(block)
            if read > limit:
                raise OSError(errno.EFBIG, too_large, str(path))
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def watched_folder(session: ProjectSession, given: str) -> Path:
    """Admit a folder to watch: inside the project, never through a symbolic link.

    Args:
        session (ProjectSession): The bound project.
        given (str): The folder, project-relative, POSIX form; ``.`` is the root.

    Returns:
        Path: The folder below the project root.

    Raises:
        PathOutsideProjectError: The path is absolute, has ``..``, a backslash, a missing or
            linked component, or is not a folder.
    """
    parts = [] if given == "." else given.split("/")
    bad = given == "" or given.startswith("/") or "\\" in given or ".." in parts or "" in parts
    if bad:
        problem = "the watched folder is not a portable project-relative path"
        raise PathOutsideProjectError(
            problem, "give a folder relative to the project root, without '..' or a drive"
        )
    current = session.project.root
    for part in parts:
        current = current / part
        try:
            facts = os.lstat(current)
        except OSError:
            problem = "the watched folder does not exist in the project"
            raise PathOutsideProjectError(problem, "check the folder inside the project") from None
        if stat.S_ISLNK(facts.st_mode):
            problem = "the watched folder is or passes a symbolic link"
            raise PathOutsideProjectError(problem, "name the folder itself, not a link to it")
    if not current.is_dir():
        problem = "the watched folder is not a folder"
        raise PathOutsideProjectError(problem, "name a folder inside the project")
    return current


def list_folder(folder: Path, pattern: str) -> tuple[FileObservation, ...]:
    """List the regular files of a folder that match a name pattern; one level, no links.

    A name that starts with a dot is never listed, whatever the pattern: such files hold
    settings or secrets, not measurements, and are not to be hashed.

    Args:
        folder (Path): The folder.
        pattern (str): A glob on the file name, such as ``*.csv``; matched by `fnmatch`, so
            it never reaches into a subfolder.

    A name that is not valid UTF-8 is left out with a logged warning: no door could name it,
    and it must not stop the other files.

    Returns:
        tuple[FileObservation, ...]: One per matching regular file, by name.

    Raises:
        WatchError: The folder cannot be listed, for example because it was removed.
    """
    try:
        paths = sorted(folder.iterdir())
    except OSError as error:
        problem = f"the watched folder cannot be listed ({error.strerror or 'no reason given'})"
        raise WatchError(problem, "restore the folder and start the watch again") from None
    found: list[FileObservation] = []
    for path in paths:
        if path.name.startswith(".") or not fnmatch.fnmatchcase(path.name, pattern):
            continue
        if not _is_utf8(path.name):
            _LOG.warning(
                "watch: %r is not a UTF-8 file name; it is not watched", path.name, extra=KEPT
            )
            continue
        try:
            facts = path.lstat()
        except OSError:
            continue
        if stat.S_ISREG(facts.st_mode):
            found.append(
                FileObservation(path=path.name, size=facts.st_size, mtime_ns=facts.st_mtime_ns)
            )
    return tuple(found)


def _is_utf8(name: str) -> bool:
    """Say whether a file name read from the disk is valid UTF-8.

    Args:
        name (str): The name; bytes that are not UTF-8 arrive as surrogate escapes.

    Returns:
        bool: True if it encodes as UTF-8.
    """
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _check_pattern(pattern: str) -> str:
    """Refuse a name pattern that leaves the folder.

    Args:
        pattern (str): The pattern as given.

    Returns:
        str: The same pattern.

    Raises:
        ValueError: It is empty, or has a separator or ``..``.
    """
    if not pattern or "/" in pattern or "\\" in pattern or ".." in pattern:
        message = "a watch pattern is a file name glob with no folder part"
        raise ValueError(message)
    return pattern


class WatchedFile(BaseModel):
    """One file a `WatchTick` submitted.

    Attributes:
        path (str): The file, relative to the watched folder.
        sha256 (ContentHash): Its hash when it was submitted.
        results (tuple[ContentHash, ...]): Content ids of the runs it made, stored.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str = Field(min_length=1)
    sha256: ContentHash
    results: tuple[ContentHash, ...] = ()


class WatchTick(Step):
    """The operation-log record of one poll that submitted files; no door commits it.

    Attributes:
        unit (ClassVar[Unit]): Project.
        kind (ClassVar[str]): ``watch_tick``.
        summary (ClassVar[str]): The record's description.
        output_model (ClassVar[type[BaseModel]]): `PollResult`.
        committable (ClassVar[bool]): False: `commit_step` refuses it at every door.
        folder (str): The watched folder, project-relative.
        files (tuple[WatchedFile, ...]): The files this poll submitted, at least one.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = WATCH_TICK_KIND
    summary: ClassVar[str] = "The record of one watch poll that submitted files."
    output_model: ClassVar[type[BaseModel]] = PollResult
    committable: ClassVar[bool] = False

    folder: str = Field(min_length=1)
    files: tuple[WatchedFile, ...] = Field(min_length=1)

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> BaseModel:
        """Refuse: a tick is written by the watch loop, never run as a step.

        Args:
            fetch (FetchDocument | None): Unused.
            door (Door): Unused.

        Raises:
            WatchError: Always.
        """
        del fetch, door
        problem = "a watch tick is no step any door runs"
        raise WatchError(problem, "run `sf watch`")


type RunSources = dict[ContentHash, frozenset[ContentHash]]
"""The file hashes behind each stored run, by the run's content id; filled as runs are read."""


def held_hashes(session: ProjectSession, known: RunSources | None = None) -> frozenset[ContentHash]:
    """List the file hashes the project holds: of every file a stored run was fitted from.

    The store is the truth, so a file fitted and committed by hand, or by a watcher stopped
    before it wrote its tick, is held too. The files every `WatchTick` names are added, so a
    tick whose runs are not in this store still counts. A file only read, never fitted and
    committed, is not held. Files are held by their bytes alone: a restart with another model
    skips them as well.

    Args:
        session (ProjectSession): The bound project.
        known (RunSources | None): The file hashes of runs read before, by run; new runs are
            added to it, so a loop reads each run once. None reads every run.

    Returns:
        frozenset[ContentHash]: The hashes.

    Raises:
        WatchError: A tick in the operation log cannot be read, so the files it names are unknown.
    """
    sources: RunSources = {} if known is None else known
    held: set[ContentHash] = set()
    for run in session.runs.entries():
        if run.stored and run.content_id is not None:
            if run.content_id not in sources:
                sources[run.content_id] = _file_hashes(session, run.content_id)
            held.update(sources[run.content_id])
    for entry in session.operations.entries():
        if entry.kind == WATCH_TICK_KIND:
            try:
                tick = WatchTick.model_validate_json(entry.parameters_json)
            except ValidationError as error:
                problem = f"operation {entry.operation_id} of the log is no readable watch tick"
                raise WatchError(problem, "restore operations.jsonl from a copy") from error
            held.update(file.sha256 for file in tick.files)
    return frozenset(held)


def _file_hashes(session: ProjectSession, content_id: ContentHash) -> frozenset[ContentHash]:
    """Follow a stored document's parents to the raw signals and give their files' hashes.

    Args:
        session (ProjectSession): The bound project.
        content_id (ContentHash): The document, such as a stored fit result.

    Returns:
        frozenset[ContentHash]: The hash of each file a raw signal in its lineage was read
            from; empty for a document the store cannot give, which is logged.
    """
    found: set[ContentHash] = set()
    visited: set[str] = set()
    waiting = [content_id]
    while waiting:
        node = waiting.pop()
        if node in visited:
            continue
        visited.add(node)
        try:
            document = session.store.fetch(node, REGISTRY)
        except SpectraFitError as error:
            _LOG.warning(
                "watch: the lineage of %s cannot be read: %s", content_id, error, extra=KEPT
            )
            continue
        if isinstance(document, RawSignal):
            found.add(document.source.sha256)
        elif isinstance(document, PreparedSignal | ModelledResult | DerivedTable):
            waiting += document.parents
    return frozenset(found)


class SignalFailure(BaseModel):
    """Why one signal of a file made no stored run.

    Attributes:
        signal (str): The signal's label in the file, else its 1-based number.
        reason (str): The error's text.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    signal: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class SignalWarning(BaseModel):
    """One warning of a stored fit of a signal, as `sf fit` shows it.

    Attributes:
        signal (str): The signal's label in the file, else its 1-based number.
        kind (str): The warning's kind, such as ``engine_not_converged``.
        message (str): The warning's sentence.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    signal: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    message: str = Field(min_length=1)


class SubmitOutcome(BaseModel):
    """What the submit of one file made.

    Attributes:
        results (tuple[ContentHash, ...]): Content ids of the results it stored.
        failures (tuple[SignalFailure, ...]): The signals that stored none.
        warnings (tuple[SignalWarning, ...]): The warnings of the stored fits; a result with
            warnings is stored, as `sf fit` and `sf commit` store it, and they are shown.
        waits (str | None): Why the whole file has to wait, as ``<kind>: <message>``; None for a
            file that was taken. Nothing of a file that waits was stored.
        labels (tuple[str, ...]): The labels of the signals of a file that waits.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    results: tuple[ContentHash, ...] = ()
    failures: tuple[SignalFailure, ...] = ()
    warnings: tuple[SignalWarning, ...] = ()
    waits: str | None = Field(default=None, min_length=1)
    labels: tuple[str, ...] = ()


type Submit = Callable[[Path, ContentHash], SubmitOutcome]
"""Makes the runs of one file whose hash the poll decided on; returns what it stored and which
signals failed. It refuses a file whose bytes are no longer those of the hash."""


class FailedFile(BaseModel):
    """A file whose submit stored no run.

    Attributes:
        path (str): The file, relative to the watched folder.
        reason (str): Why: the error's text, the failure of each signal, or that no run was
            stored.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class FailedSignal(BaseModel):
    """A signal that stored no run while another signal of its file did.

    Attributes:
        path (str): The file, relative to the watched folder.
        signal (str): The signal's label in the file, else its 1-based number.
        reason (str): The error's text.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str = Field(min_length=1)
    signal: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class WarnedSignal(BaseModel):
    """A warning of a signal whose fit was stored.

    Attributes:
        path (str): The file, relative to the watched folder.
        signal (str): The signal's label in the file, else its 1-based number.
        kind (str): The warning's kind, such as ``engine_not_converged``.
        message (str): The warning's sentence.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str = Field(min_length=1)
    signal: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    message: str = Field(min_length=1)


class WaitingFile(BaseModel):
    """A file that is neither read into the project nor fitted, because its axis looks wrong.

    Attributes:
        path (str): The file, relative to the watched folder.
        reason (str): The warning of the read, as ``<kind>: <message>``.
        labels (tuple[str, ...]): The labels its signals would have; empty without a header.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    labels: tuple[str, ...] = ()


class TickReport(BaseModel):
    """What one tick of `watch_loop` did.

    Attributes:
        decisions (tuple[Decision, ...]): The poll's decisions.
        submitted (tuple[WatchedFile, ...]): The files whose runs were stored.
        failed (tuple[FailedFile, ...]): The files whose submit raised a `SpectraFitError` or
            stored no run; each is left alone until it changes.
        failed_signals (tuple[FailedSignal, ...]): The signals that failed in a submitted file;
            the file counts as taken, so they are not tried again until it changes.
        warned_signals (tuple[WarnedSignal, ...]): The warnings of the stored fits, one per
            warning, in file and signal order.
        waiting (tuple[WaitingFile, ...]): The files this tick found that have to wait; a later
            tick does not repeat one that did not change.
        still_waiting (tuple[str, ...]): Every file that waits after this tick, in path order.
        operation_id (int | None): Position of the appended `WatchTick`; None if none was.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    decisions: tuple[Decision, ...]
    submitted: tuple[WatchedFile, ...] = ()
    failed: tuple[FailedFile, ...] = ()
    failed_signals: tuple[FailedSignal, ...] = ()
    warned_signals: tuple[WarnedSignal, ...] = ()
    waiting: tuple[WaitingFile, ...] = ()
    still_waiting: tuple[str, ...] = ()
    operation_id: int | None = None


def _submit_one(decision: Decision, folder: Path, submit: Submit) -> TickReport:
    """Run `submit` on the file of one decision and report that file alone.

    Args:
        decision (Decision): The poll's decision on the file.
        folder (Path): The watched folder.
        submit (Submit): Makes the runs of one file.

    Returns:
        TickReport: The file as submitted, with its failed signals and warnings, as waiting, or
            as failed if `submit` raised a `SpectraFitError` or stored no run; none of them for a
            decision that is not ``submit``. It names no operation.
    """
    decisions = (decision,)
    if decision.action != "submit" or decision.sha256 is None:
        return TickReport(decisions=decisions)
    try:
        outcome = submit(folder / decision.path, decision.sha256)
    except SpectraFitError as error:
        _LOG.warning("watch: %s failed: %s", decision.path, error, extra=KEPT)
        failed = FailedFile(path=decision.path, reason=str(error))
        return TickReport(decisions=decisions, failed=(failed,))
    if outcome.waits is not None:
        waiting = WaitingFile(path=decision.path, reason=outcome.waits, labels=outcome.labels)
        return TickReport(decisions=decisions, waiting=(waiting,))
    if not outcome.results:
        _LOG.warning("watch: %s made no stored run", decision.path, extra=KEPT)
        failed = FailedFile(path=decision.path, reason=_no_run(outcome.failures))
        return TickReport(decisions=decisions, failed=(failed,))
    return TickReport(
        decisions=decisions,
        submitted=(
            WatchedFile(path=decision.path, sha256=decision.sha256, results=outcome.results),
        ),
        failed_signals=tuple(
            FailedSignal(path=decision.path, signal=failure.signal, reason=failure.reason)
            for failure in outcome.failures
        ),
        warned_signals=tuple(
            WarnedSignal(
                path=decision.path,
                signal=warning.signal,
                kind=warning.kind,
                message=warning.message,
            )
            for warning in outcome.warnings
        ),
    )


def _no_run(failures: tuple[SignalFailure, ...]) -> str:
    """Say why a file stored no run.

    Args:
        failures (tuple[SignalFailure, ...]): Its failed signals.

    Returns:
        str: Each signal with its reason, or that no run was stored if none is named.
    """
    if not failures:
        return "it stored no run"
    return "; ".join(f"signal {failure.signal}: {failure.reason}" for failure in failures)


def watch_loop(  # noqa: PLR0913  # the folder, pattern and rhythm of one watch, as the command takes them
    session: ProjectSession,
    folder: str,
    submit: Submit,
    *,
    pattern: str = "*",
    stable_polls: int = MIN_STABLE_POLLS,
    interval: float = DEFAULT_INTERVAL_SECONDS,
    ticks: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
    on_tick: Callable[[TickReport], None] | None = None,
) -> tuple[TickReport, ...]:
    """Poll a folder of the project and submit each stable, unknown file.

    Each tick lists the folder, reads the held hashes, calls `poll_once`, submits what it says
    and appends one `WatchTick` if any file was submitted. A tick that submits nothing writes
    nothing. A file whose submit failed is not tried again until it changes; a file skipped in
    the same poll for having its bytes is then decided anew. The same holds for a file that waits,
    which is also decided anew once the project holds its bytes.

    Args:
        session (ProjectSession): The bound project.
        folder (str): The folder to watch, project-relative.
        submit (Submit): Makes the runs of one file.
        pattern (str): File name glob.
        stable_polls (int): Polls a file must look the same in; at least 2.
        interval (float): Seconds between polls.
        ticks (int | None): Polls to make; None runs until interrupted.
        sleep (Callable[[float], None]): Waits between polls; injected so a test never sleeps.
        on_tick (Callable[[TickReport], None] | None): Called after each tick.

    Returns:
        tuple[TickReport, ...]: One report per tick made; empty when ``ticks`` is None, which
            runs until interrupted and keeps nothing (use ``on_tick``).

    Raises:
        WatchError: ``stable_polls`` is below 2, ``interval`` is not positive and finite,
            ``ticks`` is negative, the pattern leaves the folder, or the folder cannot be
            listed.
    """
    if not (math.isfinite(interval) and interval > 0) or (ticks is not None and ticks < 0):
        problem = "interval must be positive and ticks not negative"
        raise WatchError(problem, "fix the arguments")
    try:
        _check_pattern(pattern)
    except ValueError as error:
        raise WatchError(str(error), "give a pattern like *.csv") from None
    root = watched_folder(session, folder)
    reports: list[TickReport] = []
    seen: tuple[Seen, ...] = ()
    sources: RunSources = {}
    made = 0
    while ticks is None or made < ticks:
        if made:
            sleep(interval)
        held = held_hashes(session, sources)
        seen = _release_held(seen, held)
        polled = poll_once(
            list_folder(root, pattern),
            seen,
            held,
            lambda name: sha256_of_file(root / name),
            stable_polls=stable_polls,
        )
        report = _tick(session, folder, root, polled.decisions, submit)
        reasons = {
            file.path: f"left alone: its submit failed ({file.reason})" for file in report.failed
        }
        reasons |= {file.path: WAITS for file in report.waiting}
        seen = _leave_alone(seen, polled.seen, reasons)
        waiting = tuple(state.path for state in seen if _waits(state))
        report = report.model_copy(update={"still_waiting": waiting})
        made += 1
        if ticks is not None:
            reports.append(report)
        if on_tick is not None:
            on_tick(report)
    return tuple(reports)


def _waits(state: Seen) -> bool:
    """Tell whether a file was left alone because it has to wait.

    Args:
        state (Seen): Its state after a poll.

    Returns:
        bool: True for a file whose submit let it wait and that did not change since.
    """
    return state.decided is not None and state.decided.reason == WAITS


def _release_held(seen: tuple[Seen, ...], held: Collection[str]) -> tuple[Seen, ...]:
    """Let the next poll decide a waiting file again once the project holds its bytes.

    Args:
        seen (tuple[Seen, ...]): The state before the poll.
        held (Collection[str]): The hashes the project holds now.

    Returns:
        tuple[Seen, ...]: The same state, without the decision of each such file.
    """
    return tuple(
        state.model_copy(update={"decided": None})
        if state.decided is not None and _waits(state) and state.decided.sha256 in held
        else state
        for state in seen
    )


def _leave_alone(
    previous: tuple[Seen, ...], seen: tuple[Seen, ...], reasons: Mapping[str, str]
) -> tuple[Seen, ...]:
    """Mark each file that stored no run as left alone, so no later poll retries it as it is.

    A file this poll skipped for having the bytes of such a file is undecided again: the cause may
    belong to the other path, which changed or vanished. Files decided in earlier polls keep their
    decision, so two equal files that both fail are each tried once.

    Args:
        previous (tuple[Seen, ...]): The state before the poll.
        seen (tuple[Seen, ...]): The state the poll returned.
        reasons (Mapping[str, str]): Why each file whose submit stored no run is left alone, by
            its path.

    Returns:
        tuple[Seen, ...]: The same state, with the decision of each such file a `skip` that
            gives its reason; it changes only when the file changes.
    """
    lost = {state.decided.sha256 for state in seen if state.decided and state.path in reasons}
    settled = {state.path for state in previous if state.decided is not None}
    marked: list[Seen] = []
    for state in seen:
        if state.path in reasons and state.decided is not None:
            left = Decision(
                path=state.path,
                action="skip",
                reason=reasons[state.path],
                sha256=state.decided.sha256,
            )
            marked.append(state.model_copy(update={"decided": left}))
        elif state.decided and state.decided.sha256 in lost and state.path not in settled:
            marked.append(state.model_copy(update={"decided": None}))
        else:
            marked.append(state)
    return tuple(marked)


def _tick(
    session: ProjectSession,
    folder: str,
    root: Path,
    decisions: tuple[Decision, ...],
    submit: Submit,
) -> TickReport:
    """Submit the files of one poll and record the tick.

    The tick is written also when a submit is stopped by Ctrl-C or by an error that is no
    `SpectraFitError`: it then names the files stored before, and the interruption goes on.

    Args:
        session (ProjectSession): The bound project.
        folder (str): The watched folder, project-relative.
        root (Path): The folder on disk.
        decisions (tuple[Decision, ...]): The poll's decisions.
        submit (Submit): Makes the runs of one file.

    Returns:
        TickReport: What the tick did.
    """
    parts: list[TickReport] = []
    operation_id = None
    try:
        for decision in decisions:
            parts.append(_submit_one(decision, root, submit))  # noqa: PERF401  # kept when a submit is interrupted
    finally:
        files = tuple(file for part in parts for file in part.submitted)
        if files:
            step = WatchTick(folder=folder, files=files)
            operation_id = session.operations.append(origin="human", step=step).operation_id
    return TickReport(
        decisions=decisions,
        submitted=files,
        failed=tuple(line for part in parts for line in part.failed),
        failed_signals=tuple(line for part in parts for line in part.failed_signals),
        warned_signals=tuple(line for part in parts for line in part.warned_signals),
        waiting=tuple(line for part in parts for line in part.waiting),
        operation_id=operation_id,
    )


@register_step
class WatchPollOnce(Step):
    """Poll a folder of the bound project once and return the decisions; it submits nothing.

    Attributes:
        folder (str): The folder, project-relative.
        pattern (str): File name glob.
        stable_polls (int): Polls a file must look the same in; at least 2.
        previous (tuple[Seen, ...]): The state an earlier poll returned; empty for a first poll.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "watch_poll_once"
    summary: ClassVar[str] = (
        "Poll a folder of the bound project once and return, for each matching file, wait, "
        "submit or skip with its reason; it fits and writes nothing."
    )
    output_model: ClassVar[type[BaseModel]] = PollResult
    effect: ClassVar[Effect] = "view"

    folder: str = Field(min_length=1)
    pattern: str = "*"
    stable_polls: int = Field(default=MIN_STABLE_POLLS, ge=MIN_STABLE_POLLS)
    previous: tuple[Seen, ...] = ()

    @field_validator("pattern")
    @classmethod
    def _pattern_stays_in_folder(cls, pattern: str) -> str:
        """Refuse a pattern with a folder part.

        Args:
            pattern (str): The pattern as given.

        Returns:
            str: The same pattern.
        """
        return _check_pattern(pattern)

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> PollResult:
        """Poll the folder once.

        Args:
            fetch (FetchDocument | None): The bound session's fetch; it names the project.
            door (Door): Unused: the poll is the same from every door.

        Returns:
            PollResult: The decisions and the state for the next poll.

        Raises:
            ProjectBindingError: No bound session's fetch was passed.
        """
        del door
        session = getattr(fetch, "__self__", None)
        if not isinstance(session, ProjectSession):
            problem = "a folder is watched only inside a bound project"
            raise ProjectBindingError(problem, "bind the project and call it again")
        root = watched_folder(session, self.folder)
        return poll_once(
            list_folder(root, self.pattern),
            self.previous,
            held_hashes(session),
            lambda name: sha256_of_file(root / name),
            stable_polls=self.stable_polls,
        )
