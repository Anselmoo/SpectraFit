"""Where a referenced file lives: inside the project, or outside with a copy offer.

A file inside the project is referenced by its project-relative POSIX path, the form
`SourceFile.path` stores. A file outside the project is not refused: `locate` logs a warning
and returns a `CopyOffer`, and `copy_into_project` takes that offer only when called, after
re-checking that the file still has the hash the offer was made for (files outside
the project are referenced by absolute path, every file keeps its content hash). Paths are
resolved, so a symbolic link that leaves the project counts as outside.

The two documents that belong to the project folder itself are here too: `ProjectManifest`, which
says where the parts of the state folder lie and in which version, and `StoredStep`, a step kept in
the object store beside the documents it made.
"""

import hashlib
import logging
import os
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import ClassVar, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator, model_validator

from spectrafit.errors import KEPT, SpectraFitError
from spectrafit.project.hashing import ContentHash, recorded_plan_hash
from spectrafit.schema import Document, SchemaVer, canonical_json

_LOGGER: Final = logging.getLogger(__name__)

IMPORT_FOLDER: Final[str] = "external"
"""Project folder that receives files copied in from outside."""


class ProjectPathError(SpectraFitError, ValueError):
    """A referenced file is missing, is not a regular file, or cannot be copied in."""


def file_sha256(path: Path) -> ContentHash:
    """Hash a file's bytes in the form `SourceFile.sha256` stores.

    Args:
        path (Path): The file.

    Returns:
        ContentHash: ``"sha256:"`` followed by 64 lowercase hex digits.
    """
    with path.open("rb") as handle:
        return "sha256:" + hashlib.file_digest(handle, hashlib.sha256).hexdigest()


class OutsidePathWarning(BaseModel):
    """The warning for a file outside the project; it names no hash.

    Attributes:
        code (Literal['outside_project']): Stable identifier of the warning.
        message (str): What was found.
        next_step (str): What the user can do about it.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    code: Literal["outside_project"] = "outside_project"
    message: str = Field(min_length=1)
    next_step: str = Field(min_length=1)


class CopyOffer(BaseModel):
    """An offer to copy an outside file into the project.

    Attributes:
        source (str): Absolute path of the outside file, resolved.
        target (str): Project-relative POSIX path the copy would get.
        sha256 (ContentHash): Hash of the file when the offer was made; the copy checks it.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    source: str = Field(min_length=1)
    target: str = Field(min_length=1)
    sha256: ContentHash


class InsideProject(BaseModel):
    """A file inside the project.

    Attributes:
        where (Literal['inside']): Discriminator.
        relative (str): Project-relative POSIX path.
        sha256 (ContentHash): Hash of the file's bytes.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    where: Literal["inside"] = "inside"
    relative: str = Field(min_length=1)
    sha256: ContentHash


class OutsideProject(BaseModel):
    """A file outside the project, with the warning and the copy offer.

    Attributes:
        where (Literal['outside']): Discriminator.
        absolute (str): Absolute path of the file, resolved.
        sha256 (ContentHash): Hash of the file's bytes.
        warning (OutsidePathWarning): The warning that was logged.
        offer (CopyOffer): The copy into the project the user may accept.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    where: Literal["outside"] = "outside"
    absolute: str = Field(min_length=1)
    sha256: ContentHash
    warning: OutsidePathWarning
    offer: CopyOffer


type Located = InsideProject | OutsideProject
"""Where `ProjectRoot.locate` found a file."""


class ProjectRoot(BaseModel):
    """The root folder of a project.

    Attributes:
        root (Path): Absolute, resolved path of an existing folder.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    root: Path

    @field_validator("root")
    @classmethod
    def _existing_folder(cls, value: Path) -> Path:
        """Resolve the root and require an existing folder.

        Args:
            value (Path): The root as given.

        Returns:
            Path: The resolved absolute root.

        Raises:
            ValueError: If the path is not an existing folder.
        """
        resolved = value.expanduser().resolve()
        if not resolved.is_dir():
            message = f"project root {value} is not an existing folder"
            raise ValueError(message)
        return resolved

    def locate(self, path: str | Path) -> Located:
        """Say whether a file is inside the project; warn and offer a copy if not.

        A relative path is read against the project root. The path is resolved, so ``..``
        segments and symbolic links count by where they lead.

        Args:
            path (str | Path): The referenced file.

        Returns:
            Located: `InsideProject` with the relative path, or `OutsideProject` with the
                warning (also logged at WARNING) and the copy offer.

        Raises:
            ProjectPathError: If the path is not an existing regular file.
        """
        given = Path(path).expanduser()
        resolved = (self.root / given).resolve()  # an absolute `given` replaces the root
        if not resolved.is_file():
            problem = f"{given.name} is not an existing file"
            raise ProjectPathError(problem, "check the path or create the file first")
        sha256 = file_sha256(resolved)
        if resolved.is_relative_to(self.root):
            relative = PurePosixPath(*resolved.relative_to(self.root).parts).as_posix()
            return InsideProject(relative=relative, sha256=sha256)
        target = f"{IMPORT_FOLDER}/{resolved.name}"
        warning = OutsidePathWarning(
            message=f"{resolved.name} is outside the project folder {self.root.name}",
            next_step=f"copy the file to {target} in the project",
        )
        _LOGGER.warning("%s; %s", warning.message, warning.next_step, extra=KEPT)
        return OutsideProject(
            absolute=str(resolved),
            sha256=sha256,
            warning=warning,
            offer=CopyOffer(source=str(resolved), target=target, sha256=sha256),
        )

    def copy_into_project(self, offer: CopyOffer) -> InsideProject:
        """Accept a copy offer: copy the outside file into the project.

        The file must still have the hash the offer was made for. A target that already
        holds the same bytes is kept; one that holds other bytes is never overwritten.

        Args:
            offer (CopyOffer): An offer from `locate`.

        Returns:
            InsideProject: The copy, by its project-relative path.

        Raises:
            ProjectPathError: If the source changed or vanished since the offer, the target
                leaves the project, or the target holds other bytes.
        """
        source = Path(offer.source)
        if not source.is_file() or file_sha256(source) != offer.sha256:
            problem = f"{source.name} changed or vanished since the copy was offered"
            raise ProjectPathError(problem, "locate the file again")
        target = (self.root / offer.target).resolve()
        if not target.is_relative_to(self.root):
            problem = f"copy target {offer.target} leaves the project"
            raise ProjectPathError(problem, "locate the file again")
        if target.exists():
            if target.is_file() and file_sha256(target) == offer.sha256:
                return InsideProject(relative=offer.target, sha256=offer.sha256)
            problem = f"{offer.target} already exists with other content"
            raise ProjectPathError(
                problem, "move it away or rename the outside file, then locate it again"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(dir=target.parent, prefix=".copy-")
        os.close(descriptor)
        try:
            shutil.copyfile(source, temporary)
            if file_sha256(Path(temporary)) != offer.sha256:
                problem = f"{source.name} changed while it was copied"
                raise ProjectPathError(problem, "locate the file again")
            os.link(temporary, target)  # fails instead of overwriting a racing writer
        except FileExistsError as error:
            problem = f"{offer.target} appeared while copying"
            raise ProjectPathError(problem, "locate the file again") from error
        finally:
            Path(temporary).unlink()
        return InsideProject(relative=offer.target, sha256=offer.sha256)


def is_real_folder(project: ProjectRoot, relative: PurePosixPath) -> bool:
    """Tell whether a project folder is no symbolic link and stays inside the project.

    Every part of ``relative`` is checked, so a link anywhere on the way counts; the folder
    may not exist yet. The root itself was resolved once at binding, so links above it are
    the project's own path and are not checked again. A folder swapped for a link after
    this check is still followed by the next file operation: the race window is narrowed,
    not closed (no ``dir_fd`` walk).

    Args:
        project (ProjectRoot): The project.
        relative (PurePosixPath): The folder, relative to the project root.

    Returns:
        bool: False if a part is a symbolic link or the folder leaves the project.
    """
    current = project.root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            return False
    return current.resolve().is_relative_to(project.root)


def _still_real(project: ProjectRoot, folder: Path) -> bool:
    """Tell whether a folder a call uses is still a real folder inside the project.

    Args:
        project (ProjectRoot): The project.
        folder (Path): The folder, under ``project.root``.

    Returns:
        bool: False if it left the project or it or a folder above it became a link.
    """
    if not folder.is_relative_to(project.root):
        return False
    return is_real_folder(project, PurePosixPath(folder.relative_to(project.root).as_posix()))


def undo_created(project: ProjectRoot, files: Sequence[Path], folders: Sequence[Path]) -> None:
    """Remove what a refused call created: its files, then its folders if they are empty.

    A folder that existed before the call is never in ``folders``. Each folder is checked
    again (`is_real_folder`) right before anything in it is removed: a file whose folder
    became a link meanwhile, and such a folder, are left alone, so no link target is
    removed. The check never raises, so the refusal that started the undo is the one the
    caller sees.

    Args:
        project (ProjectRoot): The project.
        files (Sequence[Path]): Files the call created.
        folders (Sequence[Path]): Folders the call created, outermost first.
    """
    for path in files:
        if _still_real(project, path.parent):
            path.unlink(missing_ok=True)
    for folder in reversed(folders):
        if _still_real(project, folder) and folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()


_FIRST: Final = SchemaVer(model=1, revision=0, addition=0)


class StoredStep(Document):
    """A step as the object store keeps it, so a document can be made again.

    It is the one document type whose id is not `spectrafit.project.hashing.content_hash`: the
    store keeps it under its operation digest (`digest`), the name that every document it made
    already holds. The bytes are checked against that digest on each read, like those of any
    other object. The numerics epoch is part of the digest, so it is part of the body.

    Attributes:
        epoch (int): `NUMERICS_EPOCH` of the release that ran the step.
        kind (str): The registered step kind.
        parameters (dict[str, JsonValue]): Every parameter as written, defaults included.
    """

    DOC_TYPE: ClassVar[str] = "step"
    SCHEMA_VERSION: ClassVar[SchemaVer] = _FIRST

    epoch: int = Field(ge=1)
    kind: str = Field(min_length=1)
    parameters: dict[str, JsonValue]

    def digest(self) -> str:
        """Return the operation digest, the id the store keeps this step under.

        Returns:
            str: ``sha256:`` plus 64 hex digits, as `spectrafit.project.hashing.plan_hash` gave
                it when the step ran.
        """
        return recorded_plan_hash(self.kind, canonical_json(self.parameters).decode(), self.epoch)


class ManifestPart(BaseModel):
    """One part of a project's state folder.

    Attributes:
        name (str): What the part is, e.g. ``store`` or ``runs``.
        path (str): The folder or file, relative to the state folder.
        version (str): The SchemaVer of its layout. For a log of numbered lines the MODEL is the
            line format, since a new format is one that older releases cannot read.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[a-z][a-z_]*$")
    path: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    version: str

    @field_validator("version")
    @classmethod
    def _is_a_schema_version(cls, value: str) -> str:
        """Require a SchemaVer; the error of `SchemaVer.parse` fails the validation.

        Args:
            value (str): The version as given.

        Returns:
            str: The version.
        """
        SchemaVer.parse(value)
        return value


class ProjectManifest(Document):
    """The one file that says how a project folder is laid out.

    It names the object store, which holds every immutable document, and the append-only logs.
    A document in the store carries its own type and version, so they are not listed here.

    Attributes:
        store (ManifestPart): The object store.
        logs (tuple[ManifestPart, ...]): The logs, in a fixed order, each name once.
    """

    DOC_TYPE: ClassVar[str] = "project_manifest"
    SCHEMA_VERSION: ClassVar[SchemaVer] = _FIRST

    store: ManifestPart
    logs: tuple[ManifestPart, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _each_name_once(self) -> Self:
        """Require distinct part names.

        Returns:
            Self: The unchanged manifest.

        Raises:
            ValueError: If two parts have one name.
        """
        names = [part.name for part in self.parts()]
        if len(set(names)) != len(names):
            message = "two parts of the manifest have one name"
            raise ValueError(message)
        return self

    def parts(self) -> tuple[ManifestPart, ...]:
        """List the store and the logs.

        Returns:
            tuple[ManifestPart, ...]: The store first.
        """
        return (self.store, *self.logs)
