"""The user-level folder: one resolver that every writer outside a project goes through.

The order is `SPECTRAFIT_HOME`, then ``$XDG_DATA_HOME/spectrafit``, then ``~/.spectrafit``.
This order, and the refusal of an empty `SPECTRAFIT_HOME`, are provisional. The resolver only
computes the path: it creates nothing.

For code that writes there: treat the returned path as a hint, not a
capability, and re-check it when opening; create the folder with mode ``0o700``; create files
below it with ``os.open(..., dir_fd=..., flags=O_NOFOLLOW | O_CREAT | O_EXCL)`` or write a
temporary file and ``os.replace`` it inside the same folder; never join a name taken from a
tool argument or a project file without the path checks of `spectrafit.project.paths`.
Doors call ``user_home()`` without arguments; ``environ`` exists for tests only.
"""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from spectrafit.project.paths import ProjectPathError

HOME_ENV: Final[str] = "SPECTRAFIT_HOME"
"""Variable that names the user-level folder and wins over every other source."""

XDG_ENV: Final[str] = "XDG_DATA_HOME"
"""XDG base directory for user data; the folder is ``spectrafit`` inside it."""

XDG_FOLDER: Final[str] = "spectrafit"
"""Name of the user-level folder inside `XDG_DATA_HOME`."""

DEFAULT_FOLDER: Final[str] = ".spectrafit"
"""Name of the user-level folder in the home directory when no variable is set."""


def user_home(*, environ: Mapping[str, str] | None = None) -> Path:
    """Return the user-level folder, resolved, without creating it.

    The order of the sources and the refusal of an empty `SPECTRAFIT_HOME` are
    provisional.

    `SPECTRAFIT_HOME` wins when it is present, even when empty: an empty, relative (``~`` is
    not expanded) or non-directory value is refused rather than silently replaced by the
    default, so a set variable never leads to a write under ``~/.spectrafit``.
    `XDG_DATA_HOME` follows the XDG Base Directory specification: empty counts as unset and a
    relative value is ignored. Paths are resolved, so ``..`` segments and symbolic links
    count by where they lead; a NUL byte or a symbolic link loop in either variable is
    refused.

    Args:
        environ (Mapping[str, str] | None): For tests only; None reads ``os.environ``.

    Returns:
        Path: The absolute user-level folder; it may not exist yet.

    Raises:
        ProjectPathError: If `SPECTRAFIT_HOME` is empty, relative, or names something that
            exists and is not a directory; if either variable holds a NUL byte or a symbolic
            link loop; or if no variable is set and the home folder cannot be determined.

    Examples:
        >>> user_home(environ={"SPECTRAFIT_HOME": "/srv/sf"}).name
        'sf'
    """
    variables = os.environ if environ is None else environ
    chosen = variables.get(HOME_ENV)
    if chosen is None:
        xdg = variables.get(XDG_ENV, "")
        if xdg != "" and Path(xdg.replace("\0", "")).is_absolute():
            return _resolved(XDG_ENV, xdg) / XDG_FOLDER
        try:
            home = Path.home()
        except RuntimeError as error:
            problem = "the home folder cannot be determined"
            raise ProjectPathError(problem, f"set {HOME_ENV} to an absolute folder") from error
        return _resolved("HOME", str(home / DEFAULT_FOLDER))
    if chosen == "":
        problem = f"{HOME_ENV} is set but empty"
        raise ProjectPathError(problem, f"set {HOME_ENV} to an absolute folder or unset it")
    if not Path(chosen.replace("\0", "")).is_absolute():
        problem = f"{HOME_ENV} is a relative path"
        raise ProjectPathError(problem, f"set {HOME_ENV} to an absolute folder")
    resolved = _resolved(HOME_ENV, chosen)
    if resolved.exists() and not resolved.is_dir():
        problem = f"{HOME_ENV} names something that is not a folder"
        raise ProjectPathError(problem, f"point {HOME_ENV} at a folder or a path not yet taken")
    return resolved


def _resolved(variable: str, value: str) -> Path:
    """Resolve an absolute path; refuse a NUL byte or a symbolic link that does not resolve.

    After a non-strict resolve every link that leads somewhere is gone, so a symbolic link
    left on the path is a loop.

    Args:
        variable (str): The variable the value came from, named in the refusal.
        value (str): The absolute path.

    Returns:
        Path: The resolved path.

    Raises:
        ProjectPathError: If the value holds a NUL byte or a symbolic link loop.
    """
    if "\0" in value:
        problem = f"{variable} contains a NUL byte"
        raise ProjectPathError(problem, f"set {variable} to a path without control characters")
    try:
        resolved = Path(value).resolve()
    except (OSError, RuntimeError) as error:
        problem = f"{variable} cannot be resolved"
        raise ProjectPathError(problem, f"point {variable} at a reachable folder") from error
    if any(part.is_symlink() for part in (resolved, *resolved.parents)):
        problem = f"{variable} leads into a symbolic link loop"
        raise ProjectPathError(problem, f"point {variable} at a folder without a link loop")
    return resolved
