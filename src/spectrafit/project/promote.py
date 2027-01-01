"""A human promotes a proposal into ``procedures/<stem>.py``.

`promote_preview` is the dry run: it checks the id, the stem rule and
the path rule of the target, reads the blob without following a link and gives the bytes to
show. `_write_promoted` is the internal promote: only the CLI adapter (after its terminal
check) and the notebook display's button callback call it. It reads the blob again, requires
the sha256 that was shown, writes exactly those bytes with ``O_CREAT | O_EXCL | O_NOFOLLOW``
and appends one Operation with the id, the stem, ``author: agent`` and the approving door; a
failed append removes the file. `commit_step` refuses `PromoteCode`
at every door. Nothing here runs, imports or compiles the code.
"""

import hashlib
import os
import pkgutil
import re
import sys
from importlib.util import find_spec
from pathlib import Path, PurePosixPath
from typing import ClassVar, Final, override

from pydantic import BaseModel, ConfigDict, Field

from spectrafit.errors import shorten
from spectrafit.project.operation_log import ApprovingDoor, Operation
from spectrafit.project.paths import is_real_folder, undo_created
from spectrafit.project.proposals import (
    ID_PATTERN,
    PromoteRefusedError,
    ProposalError,
    check_code,
    check_open,
    read_proposal,
)
from spectrafit.project.session import ProjectSession
from spectrafit.project.tiers import _RESERVED_STEMS
from spectrafit.steps import Door, FetchDocument, Step, Unit

__all__ = ["PROCEDURES", "PromoteCode", "PromotePreview", "PromoteRefusedError", "promote_preview"]

PROCEDURES: Final = "procedures"
"""The one folder promoted code goes to."""

CLI_COMMAND: Final = "sf project promote-code {proposal_id} --to {stem}"
"""The human command a refusal or a display may name."""

_STEM: Final = r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}"
_FIXED_STEMS: Final = frozenset(
    {"conftest", "setup", "noxfile", "sitecustomize", "usercustomize", "__init__", "__main__"}
)
_DEVICE_STEMS: Final = frozenset(name.casefold() for name in _RESERVED_STEMS)
_CREATE_FLAGS: Final = (
    os.O_WRONLY
    | os.O_CREAT
    | os.O_EXCL
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_BINARY", 0)  # Windows would change the line ends
)


class PromotePreview(BaseModel):
    """What a promote shows before it asks: the whole code, its sha256 and its target.

    Attributes:
        proposal_id (str): The proposal; the sha256 of `code`'s bytes.
        stem (str): The file name without ``.py``.
        target (str): ``procedures/<stem>.py``.
        size (int): The size in bytes.
        code (str): The text as stored; shown, never run.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    proposal_id: str = Field(pattern=ID_PATTERN)
    stem: str = Field(pattern=f"^{_STEM}$")
    target: str
    size: int = Field(ge=0)
    code: str

    def numbered(self) -> tuple[str, ...]:
        """Give the code's lines with their numbers, as text.

        Returns:
            tuple[str, ...]: ``"<n>  <line>"`` per line.
        """
        return tuple(f"{n}  {line}" for n, line in enumerate(self.code.splitlines(), start=1))


class PromoteCode(Step):
    """The record of one promote; no door commits it (`committable` is False).

    Attributes:
        unit (ClassVar[Unit]): Project.
        kind (ClassVar[str]): ``promote_code``.
        summary (ClassVar[str]): The record's description.
        output_model (ClassVar[type[BaseModel]]): `PromotePreview`.
        committable (ClassVar[bool]): False: `commit_step` refuses it at every door.
        proposal_id (str): The promoted proposal.
        stem (str): The file name without ``.py``.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "promote_code"
    summary: ClassVar[str] = "The record of one human promote of agent code."
    output_model: ClassVar[type[BaseModel]] = PromotePreview
    committable: ClassVar[bool] = False

    proposal_id: str = Field(pattern=ID_PATTERN)
    stem: str = Field(pattern=f"^{_STEM}$")

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> BaseModel:
        """Refuse: a promote never runs as a step.

        Args:
            fetch (FetchDocument | None): Unused.
            door (Door): Unused.

        Raises:
            PromoteRefusedError: Always.
        """
        del fetch, door
        problem = "a promote is no step any door runs"
        raise PromoteRefusedError(problem, "a human runs `sf project promote-code` in a terminal")


def _refused_stem(stem: str) -> bool:
    name = stem.casefold()
    importable = {module.name.casefold() for module in pkgutil.iter_modules()}
    loaded = {module.split(".", 1)[0].casefold() for module in sys.modules}
    stdlib = {module.casefold() for module in sys.stdlib_module_names}
    builtin = {module.casefold() for module in sys.builtin_module_names}
    return (
        name in _FIXED_STEMS
        or name in _DEVICE_STEMS
        or name.startswith("test_")
        or name.endswith("_test")
        or name == "spectrafit"
        or name in stdlib | builtin | importable | loaded
        or find_spec(stem) is not None  # namespace packages and meta-path finders
    )


def _check_target(project: ProjectSession, stem: str) -> PurePosixPath:
    if re.fullmatch(_STEM, stem) is None:
        problem = f"the stem {shorten(stem, 64)!r} is no plain file stem"
        raise PromoteRefusedError(problem, "use letters, digits, _ and - only")
    if _refused_stem(stem):
        problem = f"the stem {shorten(stem, 64)!r} is refused"
        raise PromoteRefusedError(problem, "choose a plain stem that names no module or tool file")
    folder = PurePosixPath(PROCEDURES)
    real = project.project.root / folder
    if not is_real_folder(project.project, folder) or (os.path.lexists(real) and not real.is_dir()):
        problem = f"the folder {PROCEDURES} is a link, no folder or leaves the project"
        raise PromoteRefusedError(problem, "replace the link with a real folder")
    names = [entry.name for entry in os.scandir(real)] if real.is_dir() else []
    taken = {PurePosixPath(name).stem.casefold() for name in names}
    target = folder / PurePosixPath(stem).with_suffix(".py")
    if stem.casefold() in taken or os.path.lexists(project.project.root / target):
        problem = f"{target} already exists and is never replaced"
        raise PromoteRefusedError(problem, "choose another stem")
    return target


def promote_preview(project: ProjectSession, proposal_id: str, stem: str) -> PromotePreview:
    """Check a promote and give what it shows; write nothing (the dry run).

    Args:
        project (ProjectSession): The bound project.
        proposal_id (str): The proposal, 64 lowercase hex digits.
        stem (str): The file name without ``.py``.

    Returns:
        PromotePreview: The whole code, its sha256 and the target.

    Raises:
        PromoteRefusedError: The id, the stem, the folder or the blob is refused.
    """
    try:
        check_open(project, proposal_id)
        data = read_proposal(project, proposal_id)
        code = data.decode("utf-8")
        check_code(code)  # a copied or planted blob never passed propose
    except UnicodeDecodeError:
        problem = f"the proposal {proposal_id[:12]} is not UTF-8 text"
        raise PromoteRefusedError(problem, "discard it; nothing was shown or written") from None
    except ProposalError as error:
        raise PromoteRefusedError(*error.args) from None
    target = _check_target(project, stem)
    return PromotePreview(
        proposal_id=proposal_id, stem=stem, target=target.as_posix(), size=len(data), code=code
    )


def _write_promoted(
    project: ProjectSession, preview: PromotePreview, *, door: ApprovingDoor
) -> Operation:
    """Write the shown bytes to ``procedures/<stem>.py`` and record the promote.

    Only the CLI adapter after its terminal check and the display's button callback call it.

    Args:
        project (ProjectSession): The bound project.
        preview (PromotePreview): What the human saw.
        door (ApprovingDoor): The door that approved.

    Returns:
        Operation: The promote Operation.

    Raises:
        PromoteRefusedError: The blob changed since it was shown, or the target appeared.
    """
    log = project.operations.recording(project.take_working_copy())
    again = promote_preview(project, preview.proposal_id, preview.stem)
    data = again.code.encode("utf-8")
    if hashlib.sha256(data).hexdigest() != preview.proposal_id or again != preview:
        problem = f"the proposal {preview.proposal_id[:12]} changed since it was shown"
        raise PromoteRefusedError(problem, "show it again and approve what you see")
    root = project.project.root
    made_files: list[Path] = []
    made_folders: list[Path] = []
    try:
        folder = root / PROCEDURES
        if not folder.is_dir():
            folder.mkdir()
            made_folders.append(folder)
        target = root / preview.target
        try:
            descriptor = os.open(target, _CREATE_FLAGS, 0o644)
        except FileExistsError:
            problem = f"{preview.target} appeared before the write and is never replaced"
            raise PromoteRefusedError(problem, "choose another stem") from None
        made_files.append(target)
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(descriptor, view) :]
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        record = PromoteCode(proposal_id=preview.proposal_id, stem=preview.stem)
        return log.append(origin="human", step=record, door=door)
    except BaseException:
        undo_created(project.project, made_files, made_folders)
        raise
