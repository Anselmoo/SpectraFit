"""What a project still names: the inventory that decides which documents a cleanup keeps.

`project_roots` reads every record of a bound project that can name a document and returns the
content ids it finds. A record is a root whatever its state: a member moved out of a
collection, a rejected proposal and a retracted note still name their document. The records are:

- the refs, the run ledger and the operation log. The log also holds the collections, the claims
  and their verdicts, the agent proposals, the dataset revisions and the `WatchTick` lines, which
  have no file of their own. The line of a read names only its file, so the raw signals of that
  file are in use (`ProjectRoots.read_files`), and so is a document whose making step is recorded
  (`ProjectRoots.steps`), since a line of an older format names no result;
- the labels, the saved actions, the code proposals and the kept working copies in the state
  folder, and the files ``datasets/*.toml`` and ``claims/*.toml`` they are copies of;
- the files below ``verification/`` (snapshots among them) and ``longhand/``, and every file the
  operation log says a step wrote;
- the text files of the project tree (`TEXT_SUFFIXES`): recipes, notebooks, scripts and annotation
  logs may lie anywhere in it. The caller names the annotation logs that lie elsewhere;
- the annotation log of the state folder;
- what the session itself holds in memory.

Three parts are no root. The manifest names no document, the document index in ``cache/`` is rebuilt
from the store, and step files in ``plans/`` are in the store by now. `STATE_ENTRIES` holds the
decision for each entry of the state folder.

Ids are taken from the bytes, not from the fields of a model, so a field another unit adds is found
too, also inside JSON that a record keeps as text. The typed readers only decide whether a record
can be trusted: one that cannot be read, is damaged, or is of a kind this version does not know
raises, because what it names is unknown and must not read as "names nothing".
"""

import contextlib
import re
import stat
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path, PurePosixPath
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, JsonValue

from spectrafit.errors import SpectraFitError, StoreError, shorten
from spectrafit.project.annotations import Annotation, AnnotationLog, Retraction
from spectrafit.project.collection_steps import MoveMember, NewCollection
from spectrafit.project.hashing import known_epochs, recorded_plan_hash, stored_id
from spectrafit.project.labels import LABELS_FILE, labelled_signals
from spectrafit.project.operation_log import RECORD_KINDS, Operation
from spectrafit.project.operations import ReadSignals
from spectrafit.project.paths import is_real_folder
from spectrafit.project.promote import PromoteCode
from spectrafit.project.proposals import (
    PROPOSALS,
    DiscardProposal,
    ProposeCode,
    read_proposal,
)
from spectrafit.project.session import (
    ACTIONS_FOLDER,
    ANNOTATIONS_FILE,
    CACHE_FOLDER,
    MANIFEST,
    OPERATIONS_FILE,
    PLANS_FOLDER,
    REFS_FOLDER,
    RUNS_FILE,
    STATE_FOLDER,
    STORE_FOLDER,
    ProjectSession,
)
from spectrafit.project.snapshots import (
    SNAPSHOT_FILES,
    SNAPSHOT_FOLDER,
    check_snapshot,
)
from spectrafit.project.working_copy import BLOB_FOLDER, recorded_files
from spectrafit.schema import dump_envelope, parse_json
from spectrafit.schema.io import MAX_OBJECT_BYTES, read_capped
from spectrafit.steps import registered_steps

type StateRole = Literal["root", "reached", "derived", "converted", "none"]
"""What an entry of the state folder means for a cleanup: ``root`` names documents to keep,
``reached`` counts only for what is kept already, ``derived`` is written again when it is missing,
``converted`` is what an older layout left behind and the store holds now,
``none`` belongs to git or the desktop and names nothing."""

STATE_ENTRIES: Final[Mapping[str, StateRole]] = {
    REFS_FOLDER: "root",
    RUNS_FILE: "root",
    OPERATIONS_FILE: "root",
    LABELS_FILE: "root",
    ACTIONS_FOLDER: "root",
    PROPOSALS: "root",
    BLOB_FOLDER: "root",
    ANNOTATIONS_FILE: "root",
    STORE_FOLDER: "reached",
    PLANS_FOLDER: "converted",
    CACHE_FOLDER: "derived",
    MANIFEST: "derived",
    ".gitignore": "none",
    ".gitattributes": "none",
    ".gitkeep": "none",
    ".DS_Store": "none",
}
"""Every entry the ``.spectrafit`` folder may have; a cleanup refuses any other one."""

TEXT_SUFFIXES: Final = frozenset({".ipynb", ".json", ".jsonl", ".md", ".py", ".toml"})
"""The files anywhere in a project that are searched for content ids: notebooks, recipes, scripts,
notes and annotation logs. Raw data has other suffixes and is not opened."""

_FOREIGN_FOLDERS: Final = frozenset({STATE_FOLDER, ".git", ".venv", "node_modules", "__pycache__"})
"""Folders the search leaves out: the state folder has its own readers, the rest is tool files."""

RECORD_FOLDERS: Final = ("verification", "longhand")
"""The project folders that hold records SpectraFit writes about stored documents."""

_ID: Final = re.compile(
    rb"sha256:([0-9a-f]{64})|(?<![0-9a-f])([0-9a-f]{64})(?![0-9a-f])",
)
"""A content id in full, or its 64 digits alone, as file names and scripts write it."""
_ACTION_FILE: Final = re.compile(r"v([1-9][0-9]*)\.json")
_BLOB_FILE: Final = re.compile(r"([0-9a-f]{64})\.toml")
_TEMPORARY: Final = re.compile(r"\..*\.[0-9a-f]{16}\.tmp|\.tmp-[0-9a-f]{16}")
"""A file of a write in progress or of one that crashed; no record until it gets its name."""
_NOTE_TYPES: Final = tuple(
    f'"doc_type":"{name}"'.encode()
    for name in (Annotation.DOC_TYPE, Retraction.DOC_TYPE, "qc_decision")
)
_ENVELOPE_START: Final = b'{"body":'
"""How a line of an annotation log starts, also one that was cut short before its type."""
_NO_DOCUMENT_KINDS: Final = RECORD_KINDS | {
    PromoteCode.kind,
    ProposeCode.kind,
    DiscardProposal.kind,
}
_STRAY: Final = "move the file out of the folder, then clean up again"
_RESTORE: Final = "restore the project from a backup; nothing was deleted"

__all__ = [
    "RECORD_FOLDERS",
    "STATE_ENTRIES",
    "TEXT_SUFFIXES",
    "ProjectRoots",
    "StateRole",
    "ids_in",
    "json_ids",
    "project_roots",
    "value_ids",
]


class ProjectRoots(BaseModel):
    """The content ids the records of a project name.

    Attributes:
        named (frozenset[str]): Every id a record names. Many name no stored object: the log
            also names results that were never committed, files and steps.
        stored (frozenset[str]): The ids among them that a ref or a ``stored`` ledger entry says
            are in the store; one that is missing means the store is damaged.
        read_files (frozenset[str]): The files that recorded reads name. The line of a read does
            not record the ids of its signals, so a raw signal of one of these files is in use.
        steps (frozenset[str]): The digests of the recorded steps. A line of an older format does
            not record what its step made, so a document that names one of these steps is in use.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    named: frozenset[str]
    stored: frozenset[str]
    read_files: frozenset[str] = frozenset()
    steps: frozenset[str] = frozenset()


def ids_in(data: bytes) -> set[str]:
    """Find every content id written in some bytes.

    NUL bytes are left out first, so an id in a UTF-16 text file is found too.

    Args:
        data (bytes): The bytes.

    Returns:
        set[str]: The ids, each as ``sha256:`` and 64 digits, also where only the digits stand.

    Examples:
        >>> digits = "ab" * 32
        >>> ids_in(f"see sha256:{digits}, {digits}.json".encode()) == {"sha256:" + digits}
        True
    """
    text = data.replace(b"\0", b"")
    return {"sha256:" + (full or digits).decode("ascii") for full, digits in _ID.findall(text)}


def _texts(data: bytes) -> Iterator[str]:
    """Walk the strings of some JSON as `_strings` does.

    Args:
        data (bytes): One JSON value; other bytes raise a `ValueError`.

    Yields:
        str: Each string, decoded.
    """
    yield from _strings(parse_json(data))


def _strings(start: JsonValue) -> Iterator[str]:
    """Walk every string of a JSON value, keys included, and of the JSON a string holds.

    Args:
        start (JsonValue): The value.

    Yields:
        str: Each string, decoded.
    """
    pending: list[JsonValue] = [start]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            pending += [*value, *value.values()]
        elif isinstance(value, list):
            pending += value
        elif isinstance(value, str):
            yield value
            if value.lstrip()[:1] in {"{", "[", '"'}:
                with contextlib.suppress(ValueError):
                    pending.append(parse_json(value.encode()))


def json_ids(data: bytes) -> set[str]:
    r"""Find every content id in JSON, however it is escaped or nested.

    A string that itself holds JSON is decoded too, at any depth: the operation log keeps the
    parameters of a step as text, and an agent proposal keeps those of its step inside that. An
    id spelled with an escape, such as ``\u003a`` for the colon, is found as well. Bytes that are
    no JSON value raise the `ValueError` of `parse_json`.

    Args:
        data (bytes): One JSON value.

    Returns:
        set[str]: The ids.
    """
    return ids_in(data) | _ids_of(_texts(data))


def value_ids(value: JsonValue) -> set[str]:
    """Find every content id in a JSON value that is read already, as `json_ids` does in bytes.

    Args:
        value (JsonValue): The value, such as the body of a stored document.

    Returns:
        set[str]: The ids.
    """
    return _ids_of(_strings(value))


def _ids_of(texts: Iterable[str]) -> set[str]:
    return {i for text in texts for i in ids_in(text.encode("utf-8", "surrogatepass"))}


def _text_ids(data: bytes) -> set[str]:
    """Find the content ids in a file that may be JSON, such as a notebook, or any other text.

    Args:
        data (bytes): Its bytes.

    Returns:
        set[str]: The ids; an id spelled with an escape is found only in a whole JSON value.
    """
    if data.lstrip()[:1] in {b"{", b"["}:
        with contextlib.suppress(ValueError):
            return json_ids(data)
    return ids_in(data)


def _exists(path: Path, shown: str) -> bool:
    """Tell whether something is at a path, a dangling link included.

    Args:
        path (Path): The path.
        shown (str): Its name for the message.

    Returns:
        bool: False only if nothing is there.

    Raises:
        StoreError: If this user may not look.
    """
    try:
        path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as error:
        problem = f"{shown} cannot be looked at, so what it names is unknown"
        raise StoreError(problem, "check its permissions, then clean up again") from error
    return True


def _read(path: Path, shown: str) -> bytes:
    """Read a record file; a link or anything but a regular file is refused.

    Args:
        path (Path): The file.
        shown (str): Its name for the message, relative to the project.

    Returns:
        bytes: Its bytes.

    Raises:
        StoreError: If it is a link or no regular file, is larger than `MAX_OBJECT_BYTES`, or
            cannot be read.
    """
    try:
        if stat.S_ISREG(path.lstat().st_mode):
            return read_capped(path, MAX_OBJECT_BYTES)
    except OSError as error:
        problem = f"{shown} cannot be read, so what it names is unknown"
        raise StoreError(problem, "check its permissions, then clean up again") from error
    problem = f"{shown} is a link or no regular file, so what it names is unknown"
    raise StoreError(problem, _RESTORE)


def _files(root: Path, folder: str) -> Iterator[tuple[PurePosixPath, bytes]]:
    """Read every file below a folder of records, however deep.

    Args:
        root (Path): The project root.
        folder (str): The folder, project-relative; it may be missing.

    Yields:
        tuple[PurePosixPath, bytes]: The path relative to the folder and the bytes; temporary
            files are left out.

    Raises:
        StoreError: If the folder or anything in it is a link, or cannot be listed or read.
    """
    top = root / folder
    if not _exists(top, folder):
        return
    pending = [top]
    while pending:
        current = pending.pop()
        shown = current.relative_to(root).as_posix()
        if current.is_symlink():
            problem = f"{shown} is a link, so what it names is unknown"
            raise StoreError(problem, _RESTORE)
        try:
            entries = sorted(current.iterdir())
        except OSError as error:
            problem = f"{shown} cannot be listed, so what it names is unknown"
            raise StoreError(problem, "check its permissions, then clean up again") from error
        for path in entries:
            if path.is_dir() and not path.is_symlink():
                pending.append(path)
            elif _TEMPORARY.fullmatch(path.name) is None:
                relative = path.relative_to(root)
                yield PurePosixPath(path.relative_to(top)), _read(path, relative.as_posix())


def _require_known_state(project: ProjectSession) -> None:
    """Refuse a state folder with an entry that `STATE_ENTRIES` has no decision for.

    Args:
        project (ProjectSession): The bound project.

    Raises:
        StoreError: If the folder cannot be listed, or holds an unknown entry or a link.
    """
    state = project.project.root / STATE_FOLDER
    try:
        entries = sorted(state.iterdir())
    except OSError as error:
        problem = f"the folder {STATE_FOLDER} cannot be listed, so what it names is unknown"
        raise StoreError(problem, "check its permissions, then clean up again") from error
    for entry in entries:
        shown = f"{STATE_FOLDER}/{shorten(entry.name)}"
        if entry.name not in STATE_ENTRIES:
            problem = f"this version does not know {shown}, so what it names is unknown"
            raise StoreError(
                problem, "clean up with the version that wrote it, or move the entry away"
            )
        if entry.is_symlink():
            problem = f"{shown} is a link"
            raise StoreError(problem, "replace the link with the file or folder itself")


def _log_ids(path: Path, kind: str) -> set[str]:
    """Read every content id a JSON Lines log names, from one read of the file.

    Args:
        path (Path): The log file; a missing file names nothing.
        kind (str): What the log is, for the message.

    Returns:
        set[str]: Every id in the file.

    Raises:
        StoreError: If the file cannot be read, does not end in a newline or holds a line that
            is not JSON.
    """
    if not _exists(path, f"the {kind}"):
        return set()
    data = _read(path, f"the {kind}")
    if data and not data.endswith(b"\n"):
        problem = f"the last line of the {kind} is cut short, so what it names is unknown"
        raise StoreError(problem, "finish or repair the last line, then clean up again")
    found: set[str] = set()
    for number, line in enumerate(data.splitlines(), start=1):
        try:
            found |= json_ids(line)
        except ValueError as error:
            problem = f"line {number} of the {kind} is not JSON, so what it names is unknown"
            raise StoreError(problem, _RESTORE) from error
    return found


def _require_known_operation(line: Operation, kinds: frozenset[str], runs: frozenset[str]) -> None:
    """Refuse a line of the operation log that does not tell what it names.

    Args:
        line (Operation): The line.
        kinds (frozenset[str]): The step kinds this version knows.
        runs (frozenset[str]): The run ids of the run ledger.

    Raises:
        StoreError: If the kind is unknown, the parameters are not the ones that were recorded,
            or the run it names is missing from the ledger.
    """
    head = f"operation {line.operation_id} ({shorten(line.kind)})"
    if line.kind not in kinds:
        problem = f"{head} is of a kind this version does not know, so what it names is unknown"
        raise StoreError(problem, "clean up with the version or the plugin that wrote it")
    if not any(
        recorded_plan_hash(line.kind, line.parameters_json, epoch) == line.plan_hash
        for epoch in known_epochs()
    ):
        problem = f"{head} was altered: its parameters do not match its digest"
        raise StoreError(problem, _RESTORE)
    if line.run_id is not None and line.run_id not in runs:
        problem = f"{head} names a run that the run ledger does not hold"
        raise StoreError(problem, _RESTORE)


def _collected(line: Operation) -> tuple[str, ...]:
    """List the documents a line puts into a collection or takes out of one.

    Args:
        line (Operation): The line; its parameters are checked against its digest already.

    Returns:
        tuple[str, ...]: The ids; empty for a line of another kind.
    """
    if line.kind in {NewCollection.kind, MoveMember.kind}:
        return tuple(ids_in(line.parameters_json.encode()))
    return ()


def _log_roots(project: ProjectSession) -> ProjectRoots:
    """Gather what the run ledger and the operation log name, and check that both are whole.

    Args:
        project (ProjectSession): The bound project.

    Returns:
        ProjectRoots: The ids, the files that were read and the steps. ``stored`` holds the ids of
            the ``stored`` ledger entries, and of the collected documents that no line made: a
            collection takes only a document that is stored or recorded.

    Raises:
        StoreError: If a line of the operation log is not at its place, so another one is missing.
    """
    named = _log_ids(project.runs.path, "run ledger")
    named |= _log_ids(project.operations.path, "operation log")
    operations, runs = project.operations.entries(), project.runs.entries()
    readers = frozenset(
        step.kind for step in registered_steps() if issubclass(step.output_model, ReadSignals)
    )
    kinds = _NO_DOCUMENT_KINDS.union(step.kind for step in registered_steps())
    run_ids = frozenset(run.run_id for run in runs)
    files: set[str] = set()
    collected: set[str] = set()
    for position, line in enumerate(operations, start=1):
        if line.operation_id != position:
            problem = f"operation log line {position} is numbered {line.operation_id}"
            raise StoreError(problem, _RESTORE)
        _require_known_operation(line, kinds, run_ids)
        named |= json_ids(line.model_dump_json().encode())
        if line.kind in readers:
            files.update(_texts(line.parameters_json.encode()))
        collected.update(_collected(line))
    stored = frozenset(run.content_id for run in runs if run.stored and run.content_id is not None)
    made = {content_id for line in operations for content_id in line.result_ids}
    return ProjectRoots(
        named=frozenset(named) | stored,
        stored=stored | (collected - made),
        read_files=frozenset(files),
        steps=frozenset(line.plan_hash for line in operations),
    )


def _action_ids(project: ProjectSession) -> set[str]:
    """Gather what every version of every saved action names.

    Args:
        project (ProjectSession): The bound project.

    Returns:
        set[str]: The ids.

    Raises:
        StoreError: If the folder holds a file that is no saved action, or an action has a step of
            an unknown kind.
    """
    found: set[str] = set()
    kinds = {step.kind for step in registered_steps()}
    for path, data in _files(project.project.root, f"{STATE_FOLDER}/{ACTIONS_FOLDER}"):
        version = _ACTION_FILE.fullmatch(path.name)
        name = path.parent.as_posix()
        if version is None or name not in project.actions.names():
            problem = f"the folder {ACTIONS_FOLDER} holds {shorten(str(path))}, no saved action"
            raise StoreError(problem, _STRAY)
        action = project.actions.get(name, int(version.group(1)))
        unknown = sorted({step.kind for step in action.steps} - kinds)
        if unknown:
            problem = f"the action {name} has a step this version does not know: {unknown[0]}"
            raise StoreError(problem, "clean up with the version or the plugin that wrote it")
        found |= json_ids(data)
    return found


def _proposal_ids(project: ProjectSession) -> set[str]:
    """Gather the ids the code of every kept proposal mentions.

    Args:
        project (ProjectSession): The bound project.

    Returns:
        set[str]: The ids.

    Raises:
        StoreError: If the folder holds a file that is no proposal.
    """
    found: set[str] = set()
    for path, _ in _files(project.project.root, f"{STATE_FOLDER}/{PROPOSALS}"):
        if path.parent.as_posix() != path.name[:2] or _ID.fullmatch(path.name.encode()) is None:
            problem = f"the folder {PROPOSALS} holds {shorten(str(path))}, no proposal"
            raise StoreError(problem, _STRAY)
        found |= ids_in(read_proposal(project, path.name))
    return found


def _working_copy_ids(project: ProjectSession) -> set[str]:
    """Gather the ids in the TOML files of the project and in every kept copy of them.

    An undo writes the kept copies back, so what they name is needed as much as what the files
    name now.

    Args:
        project (ProjectSession): The bound project.

    Returns:
        set[str]: The ids.

    Raises:
        StoreError: If the folder of the kept copies holds another file.
    """
    found: set[str] = set()
    for file in project.take_working_copy().files:
        found |= ids_in(file.data)
    recorded = {
        file.sha256: file
        for line in project.operations.entries()
        for file in line.found_files or ()
    }
    recorded_files(project.working_copy_blobs, tuple(recorded.values()))
    for path, data in _files(project.project.root, f"{STATE_FOLDER}/{BLOB_FOLDER}"):
        if _BLOB_FILE.fullmatch(str(path)) is None:
            problem = f"the folder {BLOB_FOLDER} holds {shorten(str(path))}, no kept file"
            raise StoreError(problem, _STRAY)
        found |= ids_in(data)
    return found


def _snapshot_ids(folder: str, files: Mapping[str, bytes]) -> set[str]:
    """Gather what one snapshot folder names, once every file of it is the one that was written.

    Args:
        folder (str): The snapshot's name.
        files (Mapping[str, bytes]): The bytes of its files, by name.

    Returns:
        set[str]: The frozen documents and everything they name.

    Raises:
        StoreError: If the folder is no whole snapshot.
    """
    try:
        frozen = check_snapshot({name: files[name] for name in SNAPSHOT_FILES if name in files})
    except SpectraFitError as error:
        problem = f"the snapshot {shorten(folder)} cannot be read: {error.problem}"
        raise StoreError(problem, error.next_step) from error
    found = set(frozen[1])
    for envelope in frozen[1].values():
        found |= ids_in(envelope)
    return found


def _record_ids(project: ProjectSession) -> set[str]:
    """Gather what the record files of the project tree name.

    A recorded file the user removed names nothing any more; the operation log still names what
    the step that wrote it read. A snapshot must be whole, any other file is only searched, since
    a user may edit it.

    Args:
        project (ProjectSession): The bound project.

    Returns:
        set[str]: The ids.

    Raises:
        StoreError: If a file or a folder on the way to it is a link, or cannot be read.
    """
    root = project.project.root
    found: set[str] = set()
    snapshots: dict[str, dict[str, bytes]] = {}
    for folder in RECORD_FOLDERS:
        for path, data in _files(root, folder):
            found |= _text_ids(data)
            inside = PurePosixPath(folder, path)
            if inside.parent.parent == PurePosixPath(SNAPSHOT_FOLDER):
                snapshots.setdefault(inside.parent.name, {})[inside.name] = data
    for name, files in snapshots.items():
        found |= _snapshot_ids(name, files)
    written = {file.path for line in project.operations.entries() for file in line.files}
    for name in sorted(written):
        if not is_real_folder(project.project, PurePosixPath(name).parent):
            problem = f"{shorten(name)} lies behind a link, so what it names is unknown"
            raise StoreError(problem, _RESTORE)
        if _exists(root / name, shorten(name)):
            found |= _text_ids(_read(root / name, name))
    return found


def _tree_files(root: Path) -> Iterator[tuple[Path, bytes]]:
    """Read the files of the project tree in which a user keeps notes, code or recipes.

    Args:
        root (Path): The project root.

    Yields:
        tuple[Path, bytes]: Each file whose suffix is in `TEXT_SUFFIXES`, with its bytes; not in a
            folder of `_FOREIGN_FOLDERS` and not through a linked folder.

    Raises:
        StoreError: If a folder cannot be listed.
    """
    pending = [root]
    while pending:
        current = pending.pop()
        try:
            entries = sorted(current.iterdir())
        except OSError as error:
            shown = shorten(current.relative_to(root).as_posix())
            problem = f"the folder {shown} cannot be listed, so what its files name is unknown"
            raise StoreError(problem, "check its permissions, then clean up again") from error
        for path in entries:
            if path.is_dir():
                if not path.is_symlink() and path.name not in _FOREIGN_FOLDERS:
                    pending.append(path)
            elif path.suffix in TEXT_SUFFIXES:
                yield path, _read(path.resolve(), path.relative_to(root).as_posix())


def _tree_ids(project: ProjectSession, annotations: tuple[AnnotationLog, ...]) -> set[str]:
    """Gather what the text files of the project tree and the annotation logs name.

    A project has no fixed place for recipes, notebooks and scripts, and an annotation log may lie
    beside them, so the whole tree is searched. A ``*.jsonl`` file that holds an entry of an
    annotation log must read as one.

    Args:
        project (ProjectSession): The bound project.
        annotations (tuple[AnnotationLog, ...]): The logs the caller knows, wherever they lie.

    Returns:
        set[str]: The ids.

    Raises:
        StoreError: If a named log does not exist, or a log is damaged.
    """
    found: set[str] = set()
    logs = {log.path.resolve() for log in annotations}
    if not all(path.is_file() for path in logs):
        problem = "an annotation log that was named is not there"
        raise StoreError(problem, "name the logs that exist")
    if _exists(project.annotations.path, "the annotation log"):
        logs.add(project.annotations.path)
    for path, data in _tree_files(project.project.root):
        found |= _text_ids(data)
        torn = data.startswith(_ENVELOPE_START) and not data.endswith(b"\n")
        if path.suffix == ".jsonl" and (torn or any(marker in data for marker in _NOTE_TYPES)):
            logs.add(path.resolve())
    for path in sorted(logs):
        found |= _log_ids(path, "annotation log")
        AnnotationLog(path=path).read()
    return found


def _session_ids(project: ProjectSession) -> set[str]:
    """Gather what the documents and steps of the session itself name, stored or not.

    Args:
        project (ProjectSession): The bound project.

    Returns:
        set[str]: The ids.
    """
    workspace = project.workspace
    found: set[str] = {*workspace.documents, *workspace.steps}
    for document in workspace.documents.values():
        found |= ids_in(dump_envelope(document)) | {stored_id(document)}
    for step in workspace.steps.values():
        found |= json_ids(step.model_dump_json().encode())
    return found


def project_roots(project: ProjectSession, annotations: tuple[AnnotationLog, ...]) -> ProjectRoots:
    """Gather the content ids every record of a project names.

    A record that cannot be read, is damaged or is of an unknown kind raises the
    `SpectraFitError` of its reader.

    Args:
        project (ProjectSession): The bound project.
        annotations (tuple[AnnotationLog, ...]): The annotation logs that do not lie in the
            project tree as ``*.jsonl`` files; those that do are found.

    Returns:
        ProjectRoots: The ids.
    """
    _require_known_state(project)
    refs = frozenset(project.refs.all().values())
    logs = _log_roots(project)
    labels = _log_ids(project.project.root / STATE_FOLDER / LABELS_FILE, "label index")
    labelled_signals(project)
    return ProjectRoots(
        named=logs.named.union(
            refs,
            labels,
            _action_ids(project),
            _proposal_ids(project),
            _working_copy_ids(project),
            _record_ids(project),
            _tree_ids(project, annotations),
            _session_ids(project),
        ),
        stored=logs.stored | refs,
        read_files=logs.read_files,
        steps=logs.steps,
    )
