"""Refuse a version or a tag that must not appear as a release of SpectraFit 2.

Version 2 has one name: it is an alpha, ``2.0.0aN``, until the first beta,
``2.1.0b1``. A plain ``2.0.0`` would reach every user of version 1 by a normal update, and a number
is used up on a package index once a file was uploaded under it. So the list of names is closed:

==================  ===========================  =====================================
form                example                      allowed for
==================  ===========================  =====================================
``2.0.0aN``         ``2.0.0a0``, ``2.0.0a1``     every target
``2.0.0aN.devM``    ``2.0.0a1.dev20261226``      TestPyPI only, no tag
``2.1.0bN``         ``2.1.0b1``                  every target
``2.1.0rcN``        ``2.1.0rc1``                 every target
``2.1.0``                                        every target
==================  ===========================  =====================================

Everything else is refused, in every spelling PEP 440 reads: ``2.0.0``, ``2.0``, ``2``, ``v2.0.0``,
``2.0.0.post1``, ``2.0.0+x``, ``2.0.0b1``, ``2.0.0rc1``, and also a later series, which needs a new
row in `ALLOWED` first. Another spelling of an allowed name (``2.0.0-alpha.1``) is read as it.

A tag of a release is the version alone, with or without ``v``. A version behind anything else, such
as ``release/v2.1.0rc1``, is refused even when the version is allowed. A tag without a version, such
as ``docs/old``, passes.

What it cannot stop: it runs before ``poe build``, in ``poe lint`` and in ``poe release-check``. It
is not asked when a person calls ``uv build`` or ``uv publish`` directly, pushes a tag or a commit
to GitHub, or makes a release on its web page. A tag is not compared with the version of the
project. Before an upload by hand, call it with the target and the files.

Usage: ``python -m tools.release_names [--target pypi|testpypi] [--pyproject FILE] [--tag TAG]
[ARTIFACT...]``. Without a file it reads the version of the project file; with files (wheel or
sdist) it reads the versions in their names instead. ``--tag`` is checked in addition.
Exit codes: 0 every name is allowed, 1 a name is refused, 2 a usage error or no readable version.
"""

import argparse
import re
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Final, Literal, get_args

from packaging.utils import (
    InvalidSdistFilename,
    InvalidWheelFilename,
    parse_sdist_filename,
    parse_wheel_filename,
)
from packaging.version import InvalidVersion, Version
from pydantic import BaseModel, ConfigDict, ValidationError

type Target = Literal["pypi", "testpypi", "tag"]
"""Where a name would appear; ``tag`` is a tag of the repository."""

UPLOAD_TARGETS: Final = tuple(name for name in get_args(Target.__value__) if name != "tag")
"""The package indexes a build can be for; without a choice a build is held to the first."""

DISTRIBUTION: Final = "spectrafit"
"""The normalised name of the package whose files are checked."""

ALLOWED: Final = re.compile(r"2\.0\.0a[0-9]+|2\.1\.0(?:(?:b|rc)[0-9]+)?")
"""The names allowed for every target, in the normal form of PEP 440."""

ALLOWED_FOR_TESTS: Final = re.compile(r"2\.0\.0a[0-9]+\.dev[0-9]+")
"""The names allowed for TestPyPI only: states on the way to an alpha."""

_VERSION_TAG: Final = re.compile(r"v?[._-]?\d.*", re.IGNORECASE | re.DOTALL)
_VERSION_INSIDE: Final = re.compile(
    r"\d+\.\d|(?:release|spectrafit)[/_-]?v?[._-]?\d", re.IGNORECASE
)


class ReleaseNameError(Exception):
    """There is no version to check; the text says why."""


class _Project(BaseModel):
    """The table of the project file that holds the version.

    Attributes:
        version (str): The version as written.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    version: str


class _ProjectFile(BaseModel):
    """The part of ``pyproject.toml`` this check reads.

    Attributes:
        project (_Project): The project table.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    project: _Project


def version_refusal(text: str, target: Target) -> str | None:
    """Say why a version must not appear at a target.

    Args:
        text (str): The version in any spelling.
        target (Target): Where it would appear.

    Returns:
        str | None: The reason in one line, or None if the version is allowed there.
    """
    try:
        name = str(Version(text))
    except InvalidVersion:
        return f"{text!r} is no version PEP 440 reads"
    if ALLOWED.fullmatch(name):
        return None
    if ALLOWED_FOR_TESTS.fullmatch(name):
        if target == "testpypi":
            return None
        return f"{text!r} is a development state: it may go to TestPyPI only, not to {target}"
    return (
        f"{text!r} is no name of a release: version 2 appears as 2.0.0aN, then as 2.1.0bN, "
        "2.1.0rcN and 2.1.0"
    )


def tag_refusal(tag: str) -> str | None:
    """Say why a tag must not exist in the public repository.

    Args:
        tag (str): The name of the tag.

    Returns:
        str | None: The reason in one line; None for an allowed release and for a tag that names
            no version.
    """
    name = tag.removeprefix("refs/tags/")
    if _VERSION_TAG.fullmatch(name) is not None:
        problem = version_refusal(name, "tag")
        return None if problem is None else f"tag {tag!r}: {problem}"
    if _VERSION_INSIDE.search(name) is not None:
        return f"tag {tag!r}: a release is tagged with its version, without anything in front"
    return None


def project_version(pyproject: Path) -> str:
    """Read the version of a project file.

    Args:
        pyproject (Path): The ``pyproject.toml``.

    Returns:
        str: The version as written.

    Raises:
        ReleaseNameError: If the file cannot be read or holds no version.
    """
    try:
        document = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        return _ProjectFile.model_validate(document).project.version
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError, ValidationError) as error:
        msg = f"{pyproject}: no version can be read ({type(error).__name__})"
        raise ReleaseNameError(msg) from error


def artifact_version(path: Path) -> str:
    """Read the version in the name of a wheel or an sdist.

    Args:
        path (Path): The file; only its name is read.

    Returns:
        str: The version.

    Raises:
        ReleaseNameError: If the name is that of no distribution of SpectraFit.
    """
    try:
        if path.name.endswith(".whl"):
            name, version, _, _ = parse_wheel_filename(path.name)
        else:
            name, version = parse_sdist_filename(path.name)
    except (InvalidWheelFilename, InvalidSdistFilename) as error:
        msg = f"{path.name}: neither a wheel nor an sdist by its name"
        raise ReleaseNameError(msg) from error
    if name != DISTRIBUTION:
        msg = f"{path.name}: a distribution of {name}, not of {DISTRIBUTION}"
        raise ReleaseNameError(msg)
    return str(version)


def tree_findings(tree: Path) -> tuple[str, ...]:
    """Check the version of a finished source tree.

    A development state is refused too.

    Args:
        tree (Path): The folder.

    Returns:
        tuple[str, ...]: One line if the version is refused or cannot be read; empty if it is
            allowed or the tree holds no project file.
    """
    pyproject = tree / "pyproject.toml"
    if not pyproject.exists():
        return ()
    try:
        problem = version_refusal(project_version(pyproject), "tag")
    except ReleaseNameError as error:
        problem = str(error)
    return () if problem is None else (f"pyproject.toml: {problem}",)


def main(argv: Sequence[str]) -> int:
    """Check one version or some files, and a tag, and print each refusal.

    Args:
        argv (Sequence[str]): The arguments; see the module docstring.

    Returns:
        int: 0 when every name is allowed, 1 on a refusal, 2 when there is no version to check.
    """
    parser = argparse.ArgumentParser(prog="python -m tools.release_names", description=__doc__)
    parser.add_argument("--target", choices=UPLOAD_TARGETS, default="pypi")
    parser.add_argument("--pyproject", type=Path, default=Path("pyproject.toml"))
    parser.add_argument("--tag")
    parser.add_argument("artifacts", nargs="*", type=Path)
    options = parser.parse_args(argv)
    try:
        found = {str(path): artifact_version(path) for path in options.artifacts} or {
            str(options.pyproject): project_version(options.pyproject)
        }
    except ReleaseNameError as error:
        print(error, file=sys.stderr)
        return 2
    refused = [
        f"{place}: {problem}"
        for place, version in found.items()
        if (problem := version_refusal(version, options.target)) is not None
    ]
    if options.tag is not None and (problem := tag_refusal(options.tag)) is not None:
        refused.append(problem)
    for line in refused:
        print(line, file=sys.stderr)
    return 1 if refused else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
