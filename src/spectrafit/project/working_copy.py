"""The working copy of a project: its human TOML files, kept before each command.

The working copy is the set of files ``datasets/*.toml`` and ``claims/*.toml`` below the project
root. They are the user's own files, edited by hand, so a command that changes them can lose
text no object of the store holds. Every command that commits therefore takes the working copy
first (`take_working_copy`) and its line of the operation log records it: the path, size and
SHA-256 of each file. The bytes are kept once per content in ``.spectrafit/working-copy``, as
``<sha256>.toml``, written by the append of that line and never changed.

`restore_working_copy` writes a recorded state back byte for byte: it removes the files the
state does not hold, writes the ones that differ, and leaves every other file of the project
alone. `spectrafit.project.undo` is the one caller.

Only a regular file directly in one of the two folders belongs to the working copy. A ``*.toml``
name that is a symbolic link, or lies behind a linked folder, cannot be put back without writing
outside the project, so the command that would have to record it is refused.
"""

import hashlib
import os
import re
import stat
from collections.abc import Iterable
from pathlib import Path
from typing import ClassVar, Final

from pydantic import BaseModel, ConfigDict

from spectrafit.errors import SpectraFitError, describe
from spectrafit.project.paths import ProjectRoot
from spectrafit.project.store import temporary_beside, write_new_file
from spectrafit.steps.files import PlannedFile

WORKING_FOLDERS: Final = ("claims", "datasets")
"""The project folders whose ``*.toml`` files are the working copy, in path order."""

BLOB_FOLDER: Final = "working-copy"
"""Folder of the kept bytes, inside ``.spectrafit``; made by the first file that is kept."""

_SUFFIX: Final = ".toml"
_PATH: Final = re.compile(rf"(?:{'|'.join(WORKING_FOLDERS)})/[^/\\\x00]*\.toml", re.DOTALL)
_READ_FLAGS: Final = (
    os.O_RDONLY
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_BINARY", 0)
)
_REAL: Final = "replace the link with the file or folder itself"
_READABLE: Final = "check the file and its permissions"


class WorkingCopyError(SpectraFitError):
    """The working copy cannot be recorded or put back; no file of it was changed."""


class WorkingFile(BaseModel):
    """One file of the working copy with its bytes.

    Attributes:
        path (str): Project-relative POSIX path, such as ``datasets/fe_k.toml``.
        data (bytes): Its exact bytes.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    path: str
    data: bytes


class WorkingCopy(BaseModel):
    """The working copy at one moment, held in memory until its line is written.

    Attributes:
        blobs (Path): The folder that keeps the bytes, ``.spectrafit/working-copy``.
        files (tuple[WorkingFile, ...]): The files, by path.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    blobs: Path
    files: tuple[WorkingFile, ...]

    def manifest(self) -> tuple[PlannedFile, ...]:
        """Name the files as a line of the operation log records them.

        Returns:
            tuple[PlannedFile, ...]: Path, size and SHA-256 of each file, by path.
        """
        return tuple(
            PlannedFile(path=file.path, size=len(file.data), sha256=_digest(file.data))
            for file in self.files
        )


def _digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _blob(blobs: Path, digest: str) -> Path:
    return blobs / f"{digest.removeprefix('sha256:')}{_SUFFIX}"


def _replace(target: Path, data: bytes) -> None:
    """Put bytes at a path in one step, with the permissions of the file they replace.

    Args:
        target (Path): The file, in an existing folder.
        data (bytes): The bytes.
    """
    temporary = temporary_beside(target.with_name("put"))  # short: the name may have no room
    try:
        write_new_file(temporary, data)
        if target.is_file():
            temporary.chmod(stat.S_IMODE(target.stat().st_mode))
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def keep_working_copy(found: WorkingCopy) -> None:
    """Write the bytes of each file durably, unless the same bytes are kept already.

    A kept file that no longer holds its bytes is replaced, because the right ones are at
    hand. If one file cannot be kept, those this call added are removed again. It runs under the
    append lock, so no other line names them yet. Bytes whose line then fails to be written stay
    behind, because the line may be readable all the same; nothing else refers to them.

    Args:
        found (WorkingCopy): The files; none of them makes no folder.

    Raises:
        WorkingCopyError: The folder is a link, or a file cannot be written.
    """
    if not found.files:
        return
    _require_own_folder(found.blobs)
    made: list[Path] = []
    try:
        found.blobs.mkdir(exist_ok=True)
        for file in found.files:
            target = _blob(found.blobs, _digest(file.data))
            if not os.path.lexists(target):
                made.append(target)
            elif target.is_file() and not target.is_symlink() and target.read_bytes() == file.data:
                continue
            _replace(target, file.data)
    except OSError as error:
        for target in made:
            target.unlink(missing_ok=True)
        problem = f"the working copy cannot be kept ({describe(error)})"
        raise WorkingCopyError(problem, "check the free space and the permissions") from error


def _require_own_folder(blobs: Path) -> None:
    if blobs.is_symlink():
        problem = f"the folder {blobs.name} is a symbolic link"
        raise WorkingCopyError(problem, _REAL)


def check_manifest(files: Iterable[PlannedFile]) -> None:
    """Refuse a recorded working copy that names a file outside of it, or a file twice.

    The log is a file of the project and may come from someone else, and an undo writes to the
    paths it names.

    Args:
        files (Iterable[PlannedFile]): The files a line records.

    Raises:
        ValueError: A path is no ``*.toml`` directly in one of `WORKING_FOLDERS`, or is named
            twice.
    """
    seen: set[str] = set()
    for file in files:
        if _PATH.fullmatch(file.path) is None or file.path in seen:
            message = "working_copy names each *.toml file of datasets/ and claims/ at most once"
            raise ValueError(message)
        seen.add(file.path)


def take_working_copy(project: ProjectRoot, blobs: Path) -> WorkingCopy:
    """Read the working copy as it is now; write nothing.

    Args:
        project (ProjectRoot): The project.
        blobs (Path): The folder that will keep the bytes.

    Returns:
        WorkingCopy: Every file with its bytes; no files for a project without the two folders.

    Raises:
        WorkingCopyError: A ``*.toml`` name is a link, no regular file or has no portable name,
            or a file cannot be read.
    """
    files: list[WorkingFile] = []
    for folder in WORKING_FOLDERS:
        path = project.root / folder
        try:
            names = sorted(_toml_names(path))
            if names and path.is_symlink():
                problem = f"the folder {folder} is a symbolic link and holds {names[0]}"
                raise WorkingCopyError(problem, _REAL)
            files += [
                WorkingFile(path=f"{folder}/{name}", data=_read(path / name, f"{folder}/{name}"))
                for name in names
            ]
        except OSError as error:
            problem = f"the working copy in {folder} cannot be read ({describe(error)})"
            raise WorkingCopyError(problem, _READABLE) from error
    return WorkingCopy(blobs=blobs, files=tuple(files))


def _toml_names(folder: Path) -> list[str]:
    """List the names of the ``*.toml`` entries of a folder that are no folders.

    Args:
        folder (Path): The folder; it may be missing.

    Returns:
        list[str]: The names, in no order.

    Raises:
        WorkingCopyError: A name is not text or holds a backslash, so no log can name it.
    """
    if not folder.is_dir():
        return []
    names: list[str] = []
    with os.scandir(folder) as entries:
        for entry in entries:
            if not entry.name.endswith(_SUFFIX) or entry.is_dir(follow_symlinks=False):
                continue
            if not _is_portable(entry.name):
                problem = f"the name of {entry.name!a} in {folder.name} is not portable"
                raise WorkingCopyError(problem, "rename the file")
            names.append(entry.name)
    return names


def _is_portable(name: str) -> bool:
    # a name that is no UTF-8 reaches Python with lone surrogates, which no log line can hold
    try:
        name.encode()
    except UnicodeEncodeError:
        return False
    return "\\" not in name


def _read(path: Path, shown: str) -> bytes:
    if not stat.S_ISREG(path.lstat().st_mode):
        problem = f"{shown} is a symbolic link or no regular file"
        raise WorkingCopyError(problem, _REAL)
    with os.fdopen(os.open(path, _READ_FLAGS), "rb") as handle:
        return handle.read()


def recorded_files(blobs: Path, manifest: tuple[PlannedFile, ...]) -> tuple[WorkingFile, ...]:
    """Read the bytes of a recorded working copy and check each against its SHA-256.

    Args:
        blobs (Path): The folder that keeps the bytes.
        manifest (tuple[PlannedFile, ...]): What the line records.

    Returns:
        tuple[WorkingFile, ...]: The files with the bytes they had then.

    Raises:
        WorkingCopyError: Kept bytes are missing, cannot be read or changed. A linked folder is
            refused too.
    """
    _require_own_folder(blobs)
    restore = f"restore .spectrafit/{BLOB_FOLDER} from version control or a backup"
    files: list[WorkingFile] = []
    for record in manifest:
        try:
            data = _read(_blob(blobs, record.sha256), f"the kept copy of {record.path}")
        except OSError as error:
            problem = f"the kept copy of {record.path} cannot be read ({describe(error)})"
            raise WorkingCopyError(problem, restore) from error
        if _digest(data) != record.sha256:
            problem = f"the kept copy of {record.path} is damaged"
            raise WorkingCopyError(problem, restore)
        files.append(WorkingFile(path=record.path, data=data))
    return tuple(files)


class WorkingCopyChange(BaseModel):
    """What putting a recorded state back changes.

    Attributes:
        written (tuple[WorkingFile, ...]): The files whose bytes differ now or that are gone.
        removed (tuple[str, ...]): The files that the state does not hold.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    written: tuple[WorkingFile, ...]
    removed: tuple[str, ...]


def change_to(current: WorkingCopy, wanted: tuple[WorkingFile, ...]) -> WorkingCopyChange:
    """Compare the working copy with a recorded state.

    Args:
        current (WorkingCopy): The files now.
        wanted (tuple[WorkingFile, ...]): The recorded files.

    Returns:
        WorkingCopyChange: What differs; a file that holds its recorded bytes is left out.
    """
    now = {file.path: file.data for file in current.files}
    kept = {file.path for file in wanted}
    return WorkingCopyChange(
        written=tuple(file for file in wanted if now.get(file.path) != file.data),
        removed=tuple(file.path for file in current.files if file.path not in kept),
    )


def restore_working_copy(
    project: ProjectRoot, current: WorkingCopy, wanted: tuple[WorkingFile, ...]
) -> None:
    """Make the working copy hold exactly the recorded files, byte for byte.

    Files are removed before others are written, so two names that differ only in case never
    meet on a file system that folds them. Each file is read once more right before it is changed:
    one that was saved meanwhile stops the call, so no text is lost that ``current`` does not
    hold. If one step fails, the files already changed are put back before the error leaves.

    Args:
        project (ProjectRoot): The project.
        current (WorkingCopy): The files now, as `take_working_copy` read them.
        wanted (tuple[WorkingFile, ...]): The recorded files.

    Raises:
        WorkingCopyError: A folder is a link or no folder, a folder has the name of a file, a
            file was saved meanwhile or cannot be written.
    """
    change = change_to(current, wanted)
    _require_writable(project, change)
    now = {file.path: file.data for file in current.files}
    try:
        for path in change.removed:
            _require_same(project, path, now[path])
            (project.root / path).unlink()
        for file in change.written:
            _require_same(project, file.path, now.get(file.path))
            _put(project, file)
    except BaseException as error:
        put_back(project, current, wanted, error)
        if not isinstance(error, OSError):
            raise
        problem = f"the working copy cannot be put back ({describe(error)})"
        raise WorkingCopyError(problem, _READABLE) from error


def _require_writable(project: ProjectRoot, change: WorkingCopyChange) -> None:
    """Refuse a change that cannot succeed, before its first file.

    Args:
        project (ProjectRoot): The project.
        change (WorkingCopyChange): The change.

    Raises:
        WorkingCopyError: A folder is a link or no folder, or a folder has the name of a file.
    """
    for file in change.written:
        target = project.root / file.path
        folder = target.parent
        if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
            problem = f"{folder.name} is a symbolic link or no folder"
            raise WorkingCopyError(problem, _REAL)
        if target.is_dir():
            problem = f"{file.path} is a folder now"
            raise WorkingCopyError(problem, "move or rename the folder")


def _require_same(project: ProjectRoot, path: str, data: bytes | None) -> None:
    """Refuse to change a file that no longer holds the bytes just read.

    Args:
        project (ProjectRoot): The project.
        path (str): The file.
        data (bytes | None): Its bytes when the working copy was read; None if it was missing.

    Raises:
        WorkingCopyError: It was saved, made or removed meanwhile.
    """
    if _bytes_now(project, path) != data:
        problem = f"{path} changed while the undo ran"
        raise WorkingCopyError(problem, "run the undo again")


def _bytes_now(project: ProjectRoot, path: str) -> bytes | None:
    try:
        return _read(project.root / path, path)
    except FileNotFoundError:
        return None


def _put(project: ProjectRoot, file: WorkingFile) -> None:
    target = project.root / file.path
    target.parent.mkdir(exist_ok=True)
    _replace(target, file.data)


def put_back(
    project: ProjectRoot,
    found: WorkingCopy,
    wanted: tuple[WorkingFile, ...],
    error: BaseException,
) -> None:
    """Take a restore back that failed, file by file.

    Only a file that holds what the restore wrote, or that it removed, is changed; one saved
    since then stays. A file that cannot be put back never stops the others: it is named in a
    note of ``error``, and its bytes are kept in ``.spectrafit/working-copy``.

    Args:
        project (ProjectRoot): The project.
        found (WorkingCopy): The files before the restore.
        wanted (tuple[WorkingFile, ...]): The files the restore wrote.
        error (BaseException): Why the restore is taken back; it gets the notes.
    """
    before = {file.path: file.data for file in found.files}
    after = {file.path: file.data for file in wanted}
    for path in sorted(before.keys() | after.keys()):
        try:
            now = _bytes_now(project, path)
            if now == before.get(path) or now != after.get(path):
                continue
            if path in before:
                _put(project, WorkingFile(path=path, data=before[path]))
            else:
                (project.root / path).unlink()
        except (OSError, WorkingCopyError) as problem:
            kept = f"its bytes are kept in .spectrafit/{BLOB_FOLDER}"
            error.add_note(f"{path} was not put back ({describe(problem)}); {kept}")
