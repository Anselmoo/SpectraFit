"""Ask PyPI and TestPyPI what they hold, before and after an upload.

``core [--index pypi|testpypi]... [--pyproject FILE]``
    Is the exact spectrafit-core that the project file asks for on one of the indexes? Without a
    choice PyPI is asked first, then TestPyPI. Prints ``core-version=...`` and ``core-index=...``
    for ``$GITHUB_OUTPUT``. This has to run before an upload: a package whose core nobody can get
    cannot be installed, and its number is used up all the same.

``compare --index pypi|testpypi FOLDER``
    Does the index hold exactly the files of a folder, by name and SHA-256? It answers whether an
    upload carried the files that were built and tested, and whether a second run for the same
    commit finds its own files.

``requirements FOLDER``
    Prints the line for ``pip install --require-hashes``: the version of the built wheels and their
    SHA-256. The digests are those of the build, so an index cannot answer with another file.

Exit codes: 0 yes, 1 no, 2 the question could not be asked, 3 the index does not hold the files yet
(``compare`` only; an index may need some minutes after an upload, so asking again makes sense).

The answers come from the JSON interface of the two indexes, ``/pypi/<name>/<version>/json``. A file
that was withdrawn ("yanked") counts as absent. The connection is one injected `Ask`, so the tests
need no network.
"""

import argparse
import hashlib
import http.client
import sys
import tomllib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final, Literal

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import InvalidWheelFilename, canonicalize_name, parse_wheel_filename
from packaging.version import InvalidVersion, Version
from pydantic import BaseModel, ConfigDict, ValidationError

from tools.release_names import DISTRIBUTION, ReleaseNameError, artifact_version

type Index = Literal["pypi", "testpypi"]
"""A public package index."""

INDEXES: Final[tuple[Index, ...]] = ("pypi", "testpypi")
"""The indexes in the order in which they are asked."""

HOSTS: Final[dict[Index, str]] = {"pypi": "pypi.org", "testpypi": "test.pypi.org"}
TITLES: Final[dict[Index, str]] = {"pypi": "PyPI", "testpypi": "TestPyPI"}

CORE: Final = "spectrafit-core"
"""The package that SpectraFit needs in one exact version."""

TIMEOUT: Final = 30.0
"""Seconds before a question is given up."""

HTTP_OK: Final = 200
HTTP_NOT_FOUND: Final = 404

NOT_YET: Final = 3
"""The exit code for files that the index does not hold yet."""


class IndexStateError(Exception):
    """The question could not be asked or the answer not read."""


class Answer(BaseModel):
    """What a server answered.

    Attributes:
        status (int): The HTTP status.
        body (bytes): The content.
    """

    model_config = ConfigDict(frozen=True)

    status: int
    body: bytes = b""


type Ask = Callable[[str, str], Answer]
"""Ask a host for a path over https."""


class _Digests(BaseModel):
    """The digests of a file.

    Attributes:
        sha256 (str): In hex.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    sha256: str


class _File(BaseModel):
    """A file on an index.

    Attributes:
        filename (str): Its name.
        digests (_Digests): Its digests.
        yanked (bool): Whether it was withdrawn.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    filename: str
    digests: _Digests
    yanked: bool = False


class _Release(BaseModel):
    """One version of a package on an index.

    Attributes:
        urls (tuple[_File, ...]): Its files.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    urls: tuple[_File, ...]


class _Project(BaseModel):
    """The table of the project file that lists what the package needs.

    Attributes:
        dependencies (tuple[str, ...]): The requirements as written.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    dependencies: tuple[str, ...]


class _ProjectFile(BaseModel):
    """The part of ``pyproject.toml`` this tool reads.

    Attributes:
        project (_Project): The project table.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    project: _Project


def ask_https(host: str, path: str) -> Answer:
    """Ask over https, without following a redirect.

    Args:
        host (str): The server.
        path (str): The path.

    Returns:
        Answer: What it said.

    Raises:
        IndexStateError: If there is no answer.
    """
    connection = http.client.HTTPSConnection(host, timeout=TIMEOUT)
    try:
        connection.request("GET", path, headers={"Accept": "application/json"})
        answer = connection.getresponse()
        return Answer(status=answer.status, body=answer.read())
    except (OSError, http.client.HTTPException) as error:
        msg = f"{host} does not answer ({type(error).__name__})"
        raise IndexStateError(msg) from error
    finally:
        connection.close()


def _release(index: Index, name: str, version: str, ask: Ask) -> _Release | None:
    """Ask an index for one version of a package.

    Returns:
        _Release | None: What it holds; None when it does not know the version.

    Raises:
        IndexStateError: If the index gives neither an answer nor a clear "not found".
    """
    answer = ask(HOSTS[index], f"/pypi/{name}/{Version(version)}/json")
    if answer.status == HTTP_NOT_FOUND:
        return None
    if answer.status != HTTP_OK:
        msg = f"{TITLES[index]} answered with status {answer.status}"
        raise IndexStateError(msg)
    try:
        return _Release.model_validate_json(answer.body)
    except ValidationError as error:
        msg = f"the answer of {TITLES[index]} cannot be read"
        raise IndexStateError(msg) from error


def knows_version(index: Index, name: str, version: str, ask: Ask) -> bool:
    """Tell whether a version was ever released on an index and stands there.

    A version whose files were all withdrawn counts: its number is used up.

    Args:
        index (Index): The index.
        name (str): The normalised name of the package.
        version (str): The version.
        ask (Ask): The connection.

    Returns:
        bool: True when the index knows it.
    """
    return _release(index, name, version, ask) is not None


def files_on(index: Index, name: str, version: str, ask: Ask) -> dict[str, str]:
    """List the files of one version on an index.

    Args:
        index (Index): The index.
        name (str): The normalised name of the package.
        version (str): The version.
        ask (Ask): The connection.

    Returns:
        dict[str, str]: The SHA-256 by file name; empty when the index does not hold the version.
    """
    release = _release(index, name, version, ask)
    if release is None:
        return {}
    return {file.filename: file.digests.sha256 for file in release.urls if not file.yanked}


def core_pin(pyproject: Path) -> str:
    """Read the one version of the core that a project file asks for.

    Args:
        pyproject (Path): The ``pyproject.toml``.

    Returns:
        str: The version.

    Raises:
        IndexStateError: If the file cannot be read or does not ask for exactly one version.
    """
    try:
        document = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        needs = [
            Requirement(line) for line in _ProjectFile.model_validate(document).project.dependencies
        ]
        exact = [
            str(Version(only.version))
            for need in needs
            if canonicalize_name(need.name) == CORE and len(need.specifier) == 1
            for only in need.specifier
            if only.operator == "=="
        ]
    except (OSError, ValueError, InvalidRequirement, InvalidVersion) as error:
        msg = f"{pyproject}: the needed {CORE} cannot be read ({type(error).__name__})"
        raise IndexStateError(msg) from error
    if len(exact) != 1:
        msg = f"{pyproject}: it does not ask for one exact version of {CORE}"
        raise IndexStateError(msg)
    return exact[0]


def built_files(folder: Path) -> tuple[str, dict[str, str]]:
    """Read the version and the digests of the built files.

    Args:
        folder (Path): The folder with the wheels and the sdist.

    Returns:
        tuple[str, dict[str, str]]: The version they share and the SHA-256 by file name.

    Raises:
        IndexStateError: If there is no file, a file of another package or more than one version.
    """
    paths = sorted(path for path in folder.glob("*") if path.is_file())
    try:
        versions = {artifact_version(path) for path in paths}
    except ReleaseNameError as error:
        raise IndexStateError(str(error)) from error
    if len(versions) != 1:
        msg = f"{folder}: it holds {len(versions)} versions, one is needed"
        raise IndexStateError(msg)
    return versions.pop(), {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
    }


def _is_core_wheel(name: str, version: str) -> bool:
    """Tell whether a file name is that of a wheel of the needed core.

    Returns:
        bool: True for the right package in the right version.
    """
    try:
        package, found, _, _ = parse_wheel_filename(name)
    except InvalidWheelFilename:
        return False
    return package == CORE and found == Version(version)


def show_core(pyproject: Path, indexes: Sequence[Index], ask: Ask) -> int:
    """Say on which index the needed core is.

    Args:
        pyproject (Path): The project file.
        indexes (Sequence[Index]): The indexes in the order in which they are asked.
        ask (Ask): The connection.

    Returns:
        int: 0 when one holds a wheel of it, 1 when none does.
    """
    version = core_pin(pyproject)
    for index in indexes:
        if any(_is_core_wheel(name, version) for name in files_on(index, CORE, version, ask)):
            print(f"core-version={version}\ncore-index={index}")
            return 0
    places = " or ".join(TITLES[index] for index in indexes)
    print(
        f"This state needs {CORE} {version}, which is not on {places}. "
        "Nothing was uploaded: publish that core first, then start this run again.",
        file=sys.stderr,
    )
    return 1


def show_comparison(folder: Path, index: Index, ask: Ask) -> int:
    """Compare the built files with those on an index.

    Args:
        folder (Path): The built files.
        index (Index): The index.
        ask (Ask): The connection.

    Returns:
        int: 0 when both hold the same files, 1 when a file differs or only the index has it,
            `NOT_YET` when the index lacks a file and nothing differs.
    """
    version, built = built_files(folder)
    held = files_on(index, DISTRIBUTION, version, ask)
    wrong = sorted(name for name, digest in held.items() if built.get(name) != digest)
    absent = sorted(set(built) - set(held))
    for name in wrong:
        print(f"{name}: the file on {TITLES[index]} is not the built one", file=sys.stderr)
    for name in absent:
        print(f"{name}: not on {TITLES[index]}", file=sys.stderr)
    if wrong:
        return 1
    if absent:
        return NOT_YET
    print(f"{TITLES[index]} holds exactly the {len(built)} built files of {version}")
    return 0


def show_requirements(folder: Path) -> int:
    """Print the requirement that admits the built wheels only.

    Args:
        folder (Path): The built files.

    Returns:
        int: Always 0.

    Raises:
        IndexStateError: If the folder holds no wheel.
    """
    version, built = built_files(folder)
    hashes = [f"--hash=sha256:{digest}" for name, digest in built.items() if name.endswith(".whl")]
    if not hashes:
        msg = f"{folder}: it holds no wheel"
        raise IndexStateError(msg)
    print(f"{DISTRIBUTION}=={version} {' '.join(hashes)}")
    return 0


def main(argv: Sequence[str], ask: Ask = ask_https) -> int:
    """Answer one question about an index.

    Args:
        argv (Sequence[str]): The arguments; see the module docstring.
        ask (Ask): The connection.

    Returns:
        int: The exit code of the module docstring.
    """
    parser = argparse.ArgumentParser(prog="python -m tools.index_state", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    core = commands.add_parser("core")
    core.add_argument("--index", action="append", choices=INDEXES)
    core.add_argument("--pyproject", type=Path, default=Path("pyproject.toml"))
    compare = commands.add_parser("compare")
    compare.add_argument("--index", choices=INDEXES, required=True)
    compare.add_argument("folder", type=Path)
    commands.add_parser("requirements").add_argument("folder", type=Path)
    options = parser.parse_args(argv)
    try:
        match options.command:
            case "core":
                return show_core(options.pyproject, options.index or INDEXES, ask)
            case "compare":
                return show_comparison(options.folder, options.index, ask)
            case _:
                return show_requirements(options.folder)
    except IndexStateError as error:
        print(error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
