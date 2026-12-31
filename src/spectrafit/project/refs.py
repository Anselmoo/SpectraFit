"""Named refs: a short name that keeps one stored object.

A ref is one small file ``<namespace>/<leaf>`` below the refs folder, holding a content id and a
newline. The namespace ``verdict`` belongs to merges: every stored merge result gets the ref
``verdict/<64 hex of its id>``, so the name follows from the result and a merge committed twice
keeps one ref. The namespace ``heads`` holds the names given to
`spectrafit.project.commit.commit_into`; a head moves when it is set again. A ref is a root of
garbage collection (`spectrafit.project.gc`): what it names is never collected, nor anything its
object reaches.

The listing refuses what it does not know (a file outside ``<namespace>/<leaf>``, a name that
breaks the pattern, content that is no content id), because a collection that skipped such a
file could delete what it names.
"""

import os
import re
from pathlib import Path
from typing import ClassVar, Final, NoReturn

from pydantic import BaseModel, ConfigDict, field_validator

from spectrafit.errors import StoreError, shorten
from spectrafit.project.store import temporary_beside, write_new_file

VERDICT_NAMESPACE: Final = "verdict"
"""The namespace of merge verdicts."""

HEADS_NAMESPACE: Final = "heads"
"""The namespace of names given to `spectrafit.project.commit.commit_into`."""

_NAME: Final = re.compile(r"([a-z][a-z0-9_]{0,31})/([A-Za-z0-9][A-Za-z0-9._-]{0,127})")
_ID: Final = re.compile(r"sha256:[0-9a-f]{64}")
_TEMPORARY: Final = re.compile(r"\..+\.[0-9a-f]{16}\.tmp")

__all__ = ["HEADS_NAMESPACE", "VERDICT_NAMESPACE", "RefStore", "head_name", "verdict_name"]


def verdict_name(content_id: str) -> str:
    """Name the verdict ref of a merge result.

    Args:
        content_id (str): The content id of the merge result.

    Returns:
        str: ``verdict/`` and the 64 hex digits of the id.

    Raises:
        StoreError: If the id is not ``sha256:`` and 64 lowercase hex digits.
    """  # noqa: DOC502  # raised by helpers
    _require_id(content_id)
    return f"{VERDICT_NAMESPACE}/{content_id.removeprefix('sha256:')}"


def head_name(name: str) -> str:
    """Name the ref of a name given to `spectrafit.project.commit.commit_into`.

    Args:
        name (str): A leaf: letters, digits, ``.``, ``_``, ``-``; starts with a letter or digit.

    Returns:
        str: ``heads/`` and the name.

    Raises:
        StoreError: If the leaf breaks that pattern.
    """  # noqa: DOC502  # raised by helpers
    full = f"{HEADS_NAMESPACE}/{name}"
    _require_name(full)
    return full


def _require_id(content_id: str) -> None:
    if _ID.fullmatch(content_id) is None:
        problem = f"not a content id (sha256: plus 64 lowercase hex digits): {shorten(content_id)}"
        raise StoreError(problem, "pass sha256: followed by 64 lowercase hex digits")


def _require_name(name: str) -> None:
    if _NAME.fullmatch(name) is None:
        problem = f"not a ref name (namespace/leaf): {shorten(name)}"
        raise StoreError(problem, "use letters, digits, '.', '_' and '-' after one slash")


class RefStore(BaseModel):
    """The refs of one project.

    Attributes:
        root (Path): The refs folder; created by the first `set`.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    root: Path

    @field_validator("root")
    @classmethod
    def _absolute(cls, value: Path) -> Path:
        """Pin the store to one directory, whatever the working directory does later.

        Args:
            value (Path): The root as given.

        Returns:
            Path: The root made absolute.
        """
        return value.absolute()

    def set(self, name: str, target: str) -> None:
        """Point a ref at an object, replacing what it pointed at; the write is atomic.

        Args:
            name (str): ``namespace/leaf``.
            target (str): The content id it keeps.

        Raises:
            StoreError: If the name or the id is malformed.
        """  # noqa: DOC502  # raised by helpers
        _require_name(name)
        _require_id(target)
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = temporary_beside(path)
        try:
            write_new_file(temporary, f"{target}\n".encode("ascii"))
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def get(self, name: str) -> str | None:
        """Read one ref.

        Args:
            name (str): ``namespace/leaf``.

        Returns:
            str | None: The content id it keeps; None if there is no such ref.

        Raises:
            StoreError: If the name is malformed or the file does not hold one content id.
        """  # noqa: DOC502  # raised by helpers
        _require_name(name)
        path = self.root / name
        if not path.is_file():
            return None
        return _read(path, name)

    def names(self, namespace: str | None = None) -> tuple[str, ...]:
        """List ref names, sorted.

        Args:
            namespace (str | None): Only this namespace; None lists every ref.

        Returns:
            tuple[str, ...]: The names.

        Raises:
            StoreError: As `all`.
        """  # noqa: DOC502  # raised by helpers
        return tuple(
            name for name in self.all() if namespace is None or name.startswith(f"{namespace}/")
        )

    def all(self) -> dict[str, str]:
        """Read every ref.

        Returns:
            dict[str, str]: Name to content id, sorted by name; empty if there is no folder.

        Raises:
            StoreError: If anything in the folder is not ``<namespace>/<leaf>`` with a content
                id in it. A temporary file of a write in progress is left out.
        """
        if not os.path.lexists(self.root):
            return {}
        found: dict[str, str] = {}
        try:
            for namespace in sorted(self.root.iterdir()):
                if not namespace.is_dir() or namespace.is_symlink():
                    self._refuse(namespace.name)
                for path in sorted(namespace.iterdir()):
                    relative = f"{namespace.name}/{path.name}"
                    if path.is_file() and not path.is_symlink() and _TEMPORARY.fullmatch(path.name):
                        continue
                    if not path.is_file() or path.is_symlink():
                        self._refuse(relative)
                    found[relative] = _read(path, relative)
        except OSError as error:
            problem = "the refs folder cannot be listed, so what it keeps is unknown"
            raise StoreError(problem, "check the permissions of the refs folder") from error
        return found

    @staticmethod
    def _refuse(relative: str) -> NoReturn:
        """Refuse something in the refs folder that is not a ref.

        Args:
            relative (str): Its place below the refs folder.

        Raises:
            StoreError: Always.
        """
        problem = f"the refs folder holds {shorten(relative)}, which is not a ref"
        raise StoreError(problem, "remove it or restore the refs folder")


def _read(path: Path, name: str) -> str:
    """Read the one content id a ref file holds.

    Args:
        path (Path): The ref file.
        name (str): Its name, for the message.

    Returns:
        str: The content id.

    Raises:
        StoreError: If the name breaks the pattern, the file cannot be read or does not hold
            exactly one content id and a newline.
    """
    _require_name(name)
    try:
        text = path.read_bytes().decode("ascii")
    except (OSError, UnicodeDecodeError) as error:
        problem = f"ref {shorten(name)} cannot be read"
        raise StoreError(problem, "restore the refs folder") from error
    target = text.removesuffix("\n")
    if text == target or _ID.fullmatch(target) is None:
        problem = f"ref {shorten(name)} does not hold one content id"
        raise StoreError(problem, "restore the refs folder")
    return target
