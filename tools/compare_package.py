"""Compare the wheel and the sdist with the commit they were built from.

A package may hold nothing but the files of its commit. So no word is searched for: every file of
both archives has to equal, by SHA-256, the file of a named commit. The files of the commit come
from the objects of git and never from the working tree. Only the tree of the repository itself is
needed.

Where a file comes from follows from the packaging rules in the ``pyproject.toml`` of the commit:

==========================================  ====================================================
in the package                              in the commit
==========================================  ====================================================
wheel ``<module-name>/PATH``                ``<module-root>/<module-name>/PATH``
wheel ``(name).dist-info/licenses/PATH``    ``PATH``, for each match of ``license-files``
sdist ``(name)/PATH``                       ``PATH``: the module, the readme and the licences
sdist ``(name)/pyproject.toml.orig``        ``pyproject.toml``
==========================================  ====================================================

``(name)`` is the name and the version, as in ``spectrafit-2.0.0a1``.

``source-exclude`` takes files of the module out of both; the output says how many. The builder also
leaves out ``__pycache__`` and ``*.pyc`` unasked. These do not belong into a commit, so one that is
there counts as missing. A rule that is not understood is never passed over: a key of the project
table or of the build settings that this program does not know stops it, and so does a requirement
that is not written plainly, such as one with a marker, because the builder would rewrite it.

The build makes some files itself. This is the whole list, and each has a check of its own:

- ``METADATA`` and ``PKG-INFO``: byte for byte the text that the builder writes from
  ``pyproject.toml``, with the readme as the description;
- ``WHEEL``: its four lines, of which only the version of the builder may vary. It is one that
  ``build-system`` of the commit allows: a pinned one exactly, within a range each version with at
  most two digits in a part;
- ``RECORD``: exactly one right line for each file of the wheel, in any order;
- ``entry_points.txt``: the text that follows from ``scripts``; absent without them;
- ``pyproject.toml`` in the sdist: the builder writes it anew without the comments, so it must hold
  the same values as that of the commit, and no comment.

The build runs no program and packs no script of its own. The script of the interactive figure is a
file of the commit like any other; `tools.check_wheel_bundle` compares it with a fresh one.

**What is promised.** When the result is 0, each file in the two archives is a file of the commit
or one of that list, none is missing or doubled, and none is a link. Each byte of the archives
outside the compressed contents is one that the builder writes for the members that are there
(`tools.package_archive`), so no text stands in a header or between the members. Every file of the
commit, and so this program, has the same content in the checkout.

**What is not promised.** The order of the files is free, and so are the version of the builder
within its range and the mark of a file as a program (mode 755). In the rewritten ``pyproject.toml``
the spaces, the spelling of a value and the order of the keys are free. The entry of a folder may
be missing. How a content was compressed is not looked at: a person who builds the compressed bytes
by hand can place readable text in them that unpacks to nothing. The builder does not. A file of
the checkout that the commit does not hold is not looked at; one that reaches a package is refused
there. Nothing is said about whether the files of the commit are right. The content of a refused
file is never printed, but its name is.

**Development version.** With ``--development`` the package must carry the version that
`tools.dev_version` gives the commit, and no other. For that build the version in ``pyproject.toml``
is replaced in the checkout, so the file of the commit with exactly this one value replaced is what
is compared. Without the option the version is the one of the commit.

Usage: ``python -m tools.compare_package [--commit REVISION] [--development] FOLDER`` inside the
checkout; the folder holds one wheel and one sdist. Exit codes: 0 everything agrees; 1 a finding;
2 nothing can be said: a usage error, a commit git does not know, a packaging rule this program does
not know, or an archive whose files agree but which is not written in the form it knows.
"""

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tomllib
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Final, Literal

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError

from tools.dev_version import DevVersionError, dev_version
from tools.package_archive import FORM, ArchiveError, Entry, read_archive

REPO: Final = Path(__file__).resolve().parents[1]
PROJECT: Final = "pyproject.toml"
SHA1: Final = 40
"""The digits of an object id in a repository of the older format."""

_WHEEL: Final = re.compile(
    r"Wheel-Version: 1\.0\nGenerator: uv (?P<version>[0-9]{1,2}\.[0-9]{1,2}\.[0-9]{1,2})\n"
    r"Root-Is-Purelib: true\nTag: py3-none-any\n"
)
_TOML_TOKEN: Final = re.compile(
    r"""\"{3}(?:\\.|[^\\])*?"{3,5}|'{3}.*?'{3,5}|"(?:\\.|[^"\\\n])*"|'[^'\n]*'|(?P<note>\#)""",
    re.DOTALL,
)
"""A text or the beginning of a comment, so that a number sign inside a text is none."""

_REQUIREMENT: Final = re.compile(
    r"(?P<name>[A-Za-z0-9._-]*[A-Za-z0-9])(?P<extras>\[[a-z0-9,-]+\])?"
    r"(?P<bounds>(?:[<>=!~]=|[<>])[0-9][0-9A-Za-z.]*(?:,(?:[<>=!~]=|[<>])[0-9][0-9A-Za-z.]*)*)?"
)
"""A requirement without spaces, wildcards or a marker, of which the builder's text is known."""

type Check = Callable[[bytes], list[str]]
"""Reads one generated file and gives what is wrong with it."""


class CompareError(Exception):
    """The comparison cannot be made; the text says why."""


class _Strict(BaseModel):
    """A table of which every key has to be known."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class _Author(_Strict):
    """One author.

    Attributes:
        name (str): The name.
        email (str): The address.
    """

    name: str
    email: str


class _Project(_Strict):
    """The project table.

    Attributes:
        name (str): The name as written.
        version (str): The version.
        description (str): The summary.
        readme (str): The path of the readme.
        license (str): The licence expression.
        license_files (tuple[str, ...]): Paths or patterns of the licence texts.
        authors (tuple[_Author, ...]): The authors.
        requires_python (str): The versions of Python.
        classifiers (tuple[str, ...]): The classifiers.
        dependencies (tuple[str, ...]): The requirements.
        scripts (dict[str, str]): The commands.
        extras (dict[str, tuple[str, ...]]): The requirements of each extra.
    """

    name: str
    version: str
    description: str
    readme: str = Field(pattern=r"\.md$")
    license: str
    license_files: tuple[str, ...] = Field(alias="license-files")
    authors: tuple[_Author, ...]
    requires_python: str = Field(alias="requires-python")
    classifiers: tuple[str, ...]
    dependencies: tuple[str, ...]
    scripts: dict[str, str] = {}
    extras: dict[str, tuple[str, ...]] = Field(default={}, alias="optional-dependencies")


class _Build(_Strict):
    """The settings of the builder.

    Attributes:
        module_name (str): The package.
        module_root (str): The folder it lies in.
        source_exclude (tuple[str, ...]): Patterns of files that stay out.
    """

    module_name: str = Field(alias="module-name", pattern=r"^\w+$")
    module_root: str = Field(alias="module-root", pattern=r"^\w+$")
    source_exclude: tuple[str, ...] = Field(default=(), alias="source-exclude")


class _System(_Strict):
    """The table that names the builder.

    Attributes:
        requires (tuple[str]): The one requirement.
        backend (str): The builder.
    """

    requires: tuple[str]
    backend: Literal["uv_build"] = Field(alias="build-backend")


class _Uv(BaseModel):
    """The settings of uv.

    Attributes:
        build (_Build): Those of the builder.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    build: _Build = Field(alias="build-backend")


class _Tool(BaseModel):
    """The tool tables.

    Attributes:
        uv (_Uv): The settings of uv.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    uv: _Uv


class _ProjectFile(BaseModel):
    """The parts of ``pyproject.toml`` that decide what a package holds.

    Attributes:
        project (_Project): The project table.
        system (_System): The builder.
        tool (_Tool): The tool tables.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    project: _Project
    system: _System = Field(alias="build-system")
    tool: _Tool


class Approved(BaseModel):
    """What the commit says about its packages.

    Attributes:
        commit (str): Its full id.
        version (str): The version the packages must carry.
        settings (_ProjectFile): The packaging rules.
        metadata (bytes): The whole text of the metadata.
        project_file (bytes): ``pyproject.toml``, with the development version if there is one.
        readme (bytes): The readme.
        module (dict[str, bytes]): The files of the module by their path below the module root.
        licences (dict[str, bytes]): The licence texts by path.
        excluded (tuple[str, ...]): Files of the module that ``source-exclude`` takes out.
    """

    model_config = ConfigDict(frozen=True)

    commit: str
    version: str
    settings: _ProjectFile
    metadata: bytes
    project_file: bytes
    readme: bytes
    module: dict[str, bytes]
    licences: dict[str, bytes]
    excluded: tuple[str, ...]


class Finding(BaseModel):
    """One reason to refuse a package.

    Attributes:
        package (str): The archive, or what else was looked at.
        path (str): The place in it.
        reason (str): What is wrong, without any content.
    """

    model_config = ConfigDict(frozen=True)

    package: str
    path: str
    reason: str

    def shown(self) -> str:
        """Write the finding on one line, whatever signs a file name holds.

        Returns:
            str: The line.
        """
        path = self.path if self.path.isprintable() else ascii(self.path)
        return f"REFUSED {self.package}: {path}: {self.reason}"


class Result(BaseModel):
    """The comparison of one archive.

    Attributes:
        equal (int): How many files equal those of the commit.
        generated (tuple[str, ...]): The generated files that passed their check.
        findings (tuple[Finding, ...]): The reasons to refuse it.
        exact (bool): Whether the archive holds no byte beside its files.
    """

    model_config = ConfigDict(frozen=True)

    equal: int
    generated: tuple[str, ...]
    findings: tuple[Finding, ...]
    exact: bool = True


def _git(root: Path, *arguments: str, given: bytes = b"") -> bytes:
    """Ask git for something it stores.

    Returns:
        bytes: What it printed.

    Raises:
        CompareError: If git refuses; its text is not repeated.
    """
    done = subprocess.run(  # noqa: S603  # git only reads, the revision is resolved first
        ["git", "--no-replace-objects", "-C", str(root), *arguments],  # noqa: S607  # git from PATH
        input=given,
        capture_output=True,
        check=False,
    )
    if done.returncode != 0:
        msg = f"git {arguments[0]} failed; is the commit there?"
        raise CompareError(msg)
    return done.stdout


def _tree(root: Path, commit: str) -> dict[str, tuple[str, str]]:
    """List the files of a commit.

    Returns:
        dict[str, tuple[str, str]]: The mode and the object of each path.
    """
    found: dict[str, tuple[str, str]] = {}
    for line in (
        _git(root, "ls-tree", "-r", "-z", commit).decode("utf-8", "surrogateescape").split("\0")
    ):
        head, _, path = line.partition("\t")
        if path:
            mode, _, name = head.split(" ")
            found[path] = (mode, name)
    return found


def _blobs(
    root: Path, tree: Mapping[str, tuple[str, str]], paths: Sequence[str]
) -> dict[str, bytes]:
    """Read files of a commit from the objects of git.

    Args:
        root (Path): The repository.
        tree (Mapping[str, tuple[str, str]]): The files of the commit.
        paths (Sequence[str]): Those to read.

    Returns:
        dict[str, bytes]: The content of each.

    Raises:
        CompareError: If one is not there, or is a link or a submodule.
    """
    for path in paths:
        if path not in tree or not tree[path][0].startswith("100"):
            msg = f"{path}: no regular file of the commit"
            raise CompareError(msg)
    packed = _git(
        root, "cat-file", "--batch", given="".join(f"{tree[path][1]}\n" for path in paths).encode()
    )
    found: dict[str, bytes] = {}
    place = 0
    for path in paths:
        end = packed.index(b"\n", place)
        size = int(packed[place:end].split(b" ")[2])
        found[path] = packed[end + 1 : end + 1 + size]
        place = end + 2 + size
    return found


def _is_excluded(path: str, patterns: Sequence[str]) -> bool:
    """Tell whether ``source-exclude`` takes a file out.

    A pattern stands for a file or for a whole folder, at any depth unless it begins with ``/``.

    Returns:
        bool: Whether one of the patterns fits the path or a folder above it.
    """
    places = [PurePosixPath(path), *PurePosixPath(path).parents]
    full = [one[1:] if one.startswith("/") else f"**/{one}" for one in patterns]
    return any(place.full_match(pattern) for place in places for pattern in full)


def _with_version(text: str, old: str, new: str) -> str:
    """Replace the version of the project table, as ``uv version`` does.

    Args:
        text (str): The project file.
        old (str): The version it has.
        new (str): The development version.

    Returns:
        str: The file with this one value replaced.

    Raises:
        CompareError: If the line of the version is not found in the expected form.
    """
    line = re.compile(rf'(^\[project\][^\[]*?^version = "){re.escape(old)}(?=")', re.MULTILINE)
    changed, count = line.subn(lambda found: found[1] + new, text)
    if count != 1:
        msg = f"{PROJECT}: the line of the version is not where it is expected"
        raise CompareError(msg)
    return changed


def approved(root: Path, revision: str, *, development: bool) -> Approved:
    """Read from a commit what its packages must hold.

    Args:
        root (Path): The repository.
        revision (str): The commit.
        development (bool): Whether the packages carry its development version.

    Returns:
        Approved: The files and the rules.

    Raises:
        CompareError: If git does not know the commit, or if a packaging rule is not understood.
    """
    name = f"{revision}^{{commit}}"
    commit = _git(root, "rev-parse", "--verify", "--end-of-options", name).decode().strip()
    tree = _tree(root, commit)
    text = _blobs(root, tree, [PROJECT])[PROJECT].decode()
    try:
        settings = _ProjectFile.model_validate(tomllib.loads(text))
        version = settings.project.version
        if development:
            stamp = _git(root, "log", "-1", "--format=%cI", commit).decode().strip()
            time: AwareDatetime = datetime.fromisoformat(stamp)
            version = dev_version(version, time)
            text = _with_version(text, settings.project.version, version)
    except ValidationError as error:
        places = sorted({".".join(map(str, one["loc"])) for one in error.errors()})
        msg = f"{PROJECT}: not understood: {', '.join(places)}"
        raise CompareError(msg) from error
    except (tomllib.TOMLDecodeError, DevVersionError) as error:
        raise CompareError(str(error)) from error
    build, project = settings.tool.uv.build, settings.project
    folder = f"{build.module_root}/{build.module_name}/"
    module = [path for path in tree if path.startswith(folder)]
    excluded = [path for path in module if _is_excluded(path, build.source_exclude)]
    licences = [
        path
        for path in tree
        if any(PurePosixPath(path).full_match(one) for one in project.license_files)
    ]
    readme = _blobs(root, tree, [project.readme])[project.readme]
    kept = _blobs(root, tree, [path for path in module if path not in excluded])
    return Approved(
        commit=commit,
        version=version,
        settings=settings,
        metadata=f"{expected_head(project, version)}\n\n".encode() + readme,
        project_file=text.encode(),
        readme=readme,
        module={path.removeprefix(f"{build.module_root}/"): data for path, data in kept.items()},
        licences=_blobs(root, tree, licences),
        excluded=tuple(excluded),
    )


def _requirement(text: str) -> str:
    """Write a requirement as the builder does.

    Args:
        text (str): The requirement of the project file.

    Returns:
        str: The name in its normal form, the extras, and the bounds from the lowest version to the
            highest.

    Raises:
        CompareError: If it is written in another way than `_REQUIREMENT`.
    """
    found = _REQUIREMENT.fullmatch(text)
    msg = f"{PROJECT}: not understood: the requirement {text!r}"
    if found is None:
        raise CompareError(msg)
    bounds = found["bounds"].split(",") if found["bounds"] else []
    try:
        bounds.sort(key=lambda one: Version(one.lstrip("<>=!~")))
    except InvalidVersion as error:
        raise CompareError(msg) from error
    return f"{canonicalize_name(found['name'])}{found['extras'] or ''}{','.join(bounds)}"


def expected_head(project: _Project, version: str) -> str:
    """Write the fields of the metadata as the builder does.

    Args:
        project (_Project): The project table.
        version (str): The version of the package.

    Returns:
        str: One line for each field, in the order of the builder, which sorts the extras.

    Note:
        A requirement that is not understood raises the CompareError of `_requirement`.
    """
    authors, extras = project.authors, sorted(project.extras.items())
    needed = [(one, f" ; extra == '{extra}'") for extra, ones in extras for one in ones]
    return "\n".join(
        [
            "Metadata-Version: 2.4",
            f"Name: {project.name}",
            f"Version: {version}",
            f"Summary: {project.description}",
            f"Author: {', '.join(one.name for one in authors)}",
            f"Author-email: {', '.join(f'{one.name} <{one.email}>' for one in authors)}",
            f"License-Expression: {project.license}",
            *(f"License-File: {one}" for one in project.license_files),
            *(f"Classifier: {one}" for one in project.classifiers),
            *(f"Requires-Dist: {_requirement(one)}" for one in project.dependencies),
            *(f"Requires-Dist: {_requirement(one)}{marker}" for one, marker in needed),
            f"Requires-Python: {project.requires_python}",
            *(f"Provides-Extra: {extra}" for extra, _ in extras),
            "Description-Content-Type: text/markdown",
        ]
    )


def check_metadata(data: bytes, source: Approved) -> list[str]:
    """Check ``METADATA`` or ``PKG-INFO``.

    Args:
        data (bytes): The file.
        source (Approved): What the commit says.

    Returns:
        list[str]: What is wrong; a value is never repeated.
    """
    if data == source.metadata:
        return []
    head, _, description = data.partition(b"\n\n")
    wanted, _, readme = source.metadata.partition(b"\n\n")
    lines, right = Counter(head.split(b"\n")), Counter(wanted.split(b"\n"))
    known = {line.partition(b": ")[0] for line in right}
    wrong = {line.partition(b": ")[0] for line in (lines - right) + (right - lines)}
    reasons = [f"the field {key.decode()} differs from {PROJECT}" for key in sorted(wrong & known)]
    if wrong - known:
        reasons.append(f"it has a field that {PROJECT} does not give")
    if description != readme:
        reasons.append("the description is not the readme of the commit")
    return reasons or ["its fields stand in another order"]


def check_wheel_file(data: bytes, source: Approved) -> list[str]:
    """Check ``WHEEL``.

    Args:
        data (bytes): The file.
        source (Approved): What the commit says.

    Returns:
        list[str]: What is wrong.
    """
    found = _WHEEL.fullmatch(data.decode("utf-8", "replace"))
    if found is None:
        return ["it has not the four lines of a wheel of pure Python"]
    if found["version"] not in Requirement(source.settings.system.requires[0]).specifier:
        return ["the builder has a version that build-system does not allow"]
    return []


def check_entry_points(data: bytes, source: Approved) -> list[str]:
    """Check ``entry_points.txt``.

    Args:
        data (bytes): The file.
        source (Approved): What the commit says.

    Returns:
        list[str]: What is wrong.
    """
    lines = "".join(f"{name} = {goal}\n" for name, goal in source.settings.project.scripts.items())
    wanted = f"[console_scripts]\n{lines}\n".encode()
    return [] if data == wanted else [f"it differs from the scripts of {PROJECT}"]


def _values(text: bytes) -> str:
    """Write the values of a TOML file in one form, in which ``true``, ``1`` and ``1.0`` differ.

    Args:
        text (bytes): The file.

    Returns:
        str: The values as JSON.
    """
    return json.dumps(tomllib.loads(text.decode()), sort_keys=True, default=repr)


def check_project_file(data: bytes, source: Approved) -> list[str]:
    """Check the ``pyproject.toml`` that the builder wrote anew for the sdist.

    Args:
        data (bytes): The file.
        source (Approved): What the commit says.

    Returns:
        list[str]: What is wrong.
    """
    try:
        same = _values(data) == _values(source.project_file)
    except (UnicodeDecodeError, tomllib.TOMLDecodeError, RecursionError):
        return ["it is no TOML file"]
    reasons = [] if same else [f"its values differ from {PROJECT} of the commit"]
    if any(found["note"] for found in _TOML_TOKEN.finditer(data.decode())):
        reasons.append("it holds a comment, and the builder writes none")
    return reasons


def check_record(data: bytes, name: str, files: Mapping[str, bytes]) -> list[str]:
    """Check ``RECORD`` against the content of the wheel.

    Args:
        data (bytes): The file.
        name (str): Its own name in the wheel.
        files (Mapping[str, bytes]): The content of every file of the wheel.

    Returns:
        list[str]: What is wrong.
    """
    wanted = io.StringIO()
    writer = csv.writer(wanted, lineterminator="\n")
    for path, content in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).decode().rstrip("=")
        writer.writerow(
            [path, "", ""] if path == name else [path, f"sha256={digest}", len(content)]
        )
    lines = Counter(data.split(b"\n"))
    expected = Counter(wanted.getvalue().encode().split(b"\n"))
    reasons = []
    if absent := (expected - lines).total():
        reasons.append(f"{absent} files of the wheel have no right line")
    if more := (lines - expected).total():
        reasons.append(f"{more} lines agree with no file of the wheel")
    return reasons


def _name_fault(name: str) -> str:
    """Say why the name of an entry must not be in an archive.

    Returns:
        str: The reason; empty for a plain relative path.
    """
    parts = name.removesuffix("/").split("/")
    if name.startswith("/") or "\\" in name or ":" in parts[0]:
        return "is an absolute path or one of another system"
    if any(part in {"", ".", ".."} for part in parts):
        return "is a path that is not in its plain form"
    return ""


class _Wanted(BaseModel):
    """What an archive must hold.

    Attributes:
        copied (dict[str, bytes]): The files of the commit by their name in the archive.
        checks (dict[str, Check]): The check of each generated file.
        excluded (tuple[str, ...]): Files that were left out, whose folders may still be there.
    """

    model_config = ConfigDict(frozen=True)

    copied: dict[str, bytes]
    checks: dict[str, Check]
    excluded: tuple[str, ...]

    def folders(self) -> set[str]:
        """Name the folders that may be there.

        Returns:
            set[str]: Every folder above a file.
        """
        files = (*self.copied, *self.checks, *self.excluded)
        return {str(up) for one in files for up in PurePosixPath(one).parents} - {"."}

    def reasons(self, name: str, entry: Entry) -> list[str]:
        """Say what is wrong with one entry.

        Args:
            name (str): Its name without a slash at the end.
            entry (Entry): The entry.

        Returns:
            list[str]: The reasons; empty when it is as it must be.
        """
        if fault := entry.fault or _name_fault(entry.name):
            return [fault]
        if entry.folder:
            known = name in self.folders()
            return [] if known else ["is a folder that no file of the package needs"]
        if name in self.checks:
            return self.checks[name](entry.data)
        if name not in self.copied:
            return ["is no file of the commit that belongs here, and no known generated one"]
        if hashlib.sha256(entry.data).digest() != hashlib.sha256(self.copied[name]).digest():
            return ["differs from the file of the commit"]
        return []


def compare(package: str, entries: Sequence[Entry], wanted: _Wanted) -> Result:
    """Compare the entries of an archive with what must be there.

    Args:
        package (str): The name of the archive, for the findings.
        entries (Sequence[Entry]): Its entries.
        wanted (_Wanted): What must be there.

    Returns:
        Result: The counts and the findings.
    """
    passed: dict[str, bool] = {}
    found: list[tuple[str, str]] = []
    for entry in entries:
        name = entry.name.removesuffix("/") if entry.folder else entry.name
        twice = ["stands in the archive twice"] if name in passed else []
        reasons = twice or wanted.reasons(name, entry)
        found += [(entry.name, reason) for reason in reasons]
        passed[name] = not reasons
    absent = [name for name in (*wanted.copied, *wanted.checks) if name not in passed]
    found += [(name, "is missing") for name in absent]
    return Result(
        equal=sum(passed.get(name, False) for name in wanted.copied),
        generated=tuple(name for name in wanted.checks if passed.get(name, False)),
        findings=tuple(Finding(package=package, path=path, reason=why) for path, why in found),
    )


def compare_wheel(package: str, entries: Sequence[Entry], source: Approved, stem: str) -> Result:
    """Compare a wheel with the commit.

    Args:
        package (str): The name of the archive.
        entries (Sequence[Entry]): Its entries.
        source (Approved): What the commit says.
        stem (str): Name and version, as the archive writes them.

    Returns:
        Result: The comparison.
    """
    info = f"{stem}.dist-info"
    files = {one.name: one.data for one in entries if not one.folder}
    record = f"{info}/RECORD"
    checks: dict[str, Check] = {
        f"{info}/METADATA": lambda data: check_metadata(data, source),
        f"{info}/WHEEL": lambda data: check_wheel_file(data, source),
        record: lambda data: check_record(data, record, files),
    }
    if source.settings.project.scripts:
        checks[f"{info}/entry_points.txt"] = lambda data: check_entry_points(data, source)
    licences = {f"{info}/licenses/{path}": data for path, data in source.licences.items()}
    root = f"{source.settings.tool.uv.build.module_root}/"
    left = tuple(path.removeprefix(root) for path in source.excluded)
    wanted = _Wanted(copied={**source.module, **licences}, checks=checks, excluded=left)
    return compare(package, entries, wanted)


def compare_sdist(package: str, entries: Sequence[Entry], source: Approved, stem: str) -> Result:
    """Compare an sdist with the commit.

    Args:
        package (str): The name of the archive.
        entries (Sequence[Entry]): Its entries.
        source (Approved): What the commit says.
        stem (str): Name and version, as the archive writes them.

    Returns:
        Result: The comparison.
    """
    root = source.settings.tool.uv.build.module_root
    copied = {f"{stem}/{root}/{path}": data for path, data in source.module.items()}
    copied |= {f"{stem}/{path}": data for path, data in source.licences.items()}
    copied[f"{stem}/{source.settings.project.readme}"] = source.readme
    copied[f"{stem}/{PROJECT}.orig"] = source.project_file
    checks: dict[str, Check] = {
        f"{stem}/PKG-INFO": lambda data: check_metadata(data, source),
        f"{stem}/{PROJECT}": lambda data: check_project_file(data, source),
    }
    left = tuple(f"{stem}/{path}" for path in source.excluded)
    return compare(package, entries, _Wanted(copied=copied, checks=checks, excluded=left))


def _object(path: Path, size: int) -> str:
    """Work out the id that git would give the content of a file.

    The index of git is not asked: a file can be marked there as unchanged whatever it holds.

    Args:
        path (Path): The file; of a link the goal counts.
        size (int): The number of digits of an id in this repository.

    Returns:
        str: The id; empty when there is no such file.
    """
    if path.is_symlink():
        data = os.fsencode(path.readlink())
    elif path.is_file():
        data = path.read_bytes()
    else:
        return ""
    digest = hashlib.new("sha1" if size == SHA1 else "sha256", usedforsecurity=False)
    digest.update(b"blob %d\0" % len(data) + data)
    return digest.hexdigest()


def checkout_findings(root: Path, source: Approved) -> list[Finding]:
    """Name the files of the commit that have another content in the checkout, or are gone there.

    Args:
        root (Path): The checkout.
        source (Approved): What the commit says; its project file may stand in the checkout with
            the development version.

    Returns:
        list[Finding]: One for each file.
    """
    project = root / PROJECT
    fits = project.is_file() and project.read_bytes() == source.project_file
    right = {PROJECT} if fits else set()
    return [
        Finding(package="checkout", path=path, reason="differs from the commit")
        for path, (_, name) in _tree(root, source.commit).items()
        if path not in right and _object(root / path, len(name)) != name
    ]


def compare_folder(folder: Path, source: Approved) -> dict[str, Result]:
    """Compare the wheel and the sdist in a folder, and refuse any other file in it.

    Args:
        folder (Path): The folder.
        source (Approved): What the commit says.

    Returns:
        dict[str, Result]: The comparison of each file by name. The ``.gitignore`` that uv writes
            there, one star, is passed over: no index takes it.
    """
    stem = f"{canonicalize_name(source.settings.project.name).replace('-', '_')}-{source.version}"
    readers = {
        f"{stem}-py3-none-any.whl": compare_wheel,
        f"{stem}.tar.gz": compare_sdist,
    }
    results: dict[str, Result] = {}

    def refuse(name: str, reason: str) -> None:
        finding = Finding(package=name, path="(archive)", reason=reason)
        results[name] = Result(equal=0, generated=(), findings=(finding,))

    for path in sorted(folder.iterdir()):
        if path.is_symlink() or not path.is_file():
            refuse(path.name, "is no file")
        elif path.name == ".gitignore" and path.read_bytes().strip() == b"*":
            continue
        elif path.name not in readers:
            refuse(path.name, f"is neither the wheel nor the sdist of version {source.version}")
        else:
            try:
                archive = read_archive(path.name, path.read_bytes())
                result = readers[path.name](path.name, archive.entries, source, stem)
                results[path.name] = result.model_copy(update={"exact": archive.exact})
            except ArchiveError as error:
                refuse(path.name, str(error))
    for name in readers:
        if name not in results:
            refuse(name, "is missing")
    return results


class _Options(BaseModel):
    """The command line.

    Attributes:
        folder (Path): The folder with the packages.
        commit (str): The commit.
        development (bool): Whether they carry its development version.
    """

    model_config = ConfigDict(frozen=True)

    folder: Path
    commit: str
    development: bool


def _arguments(argv: Sequence[str]) -> _Options:
    """Read the command line.

    Returns:
        _Options: The options.
    """
    parser = argparse.ArgumentParser(prog="python -m tools.compare_package")
    parser.add_argument("folder", type=Path, help="the folder with one wheel and one sdist")
    parser.add_argument("--commit", default="HEAD", help="the commit they were built from")
    parser.add_argument(
        "--development", action="store_true", help="they carry the development version"
    )
    return _Options.model_validate(vars(parser.parse_args(argv)))


def main(argv: Sequence[str], root: Path = REPO) -> int:
    """Compare the packages of a folder with a commit and say what was found.

    Args:
        argv (Sequence[str]): The arguments; see the module docstring.
        root (Path): The checkout.

    Returns:
        int: 0 when everything agrees, 1 on a finding, 2 when nothing can be said.
    """
    try:
        options = _arguments(argv)
    except SystemExit as error:
        return 0 if error.code == 0 else 2
    try:
        source = approved(root, options.commit, development=options.development)
        findings = checkout_findings(root, source)
        results = compare_folder(options.folder, source)
    except (CompareError, OSError, UnicodeDecodeError) as error:
        print(error, file=sys.stderr)
        return 2
    rule = "development version of the commit" if options.development else "version of the commit"
    print(f"commit {source.commit}, version {source.version} (rule: {rule})")
    print(f"{len(source.excluded)} files of the module are left out by source-exclude")
    for name, result in results.items():
        findings += result.findings
        made = ", ".join(result.generated) or "none"
        print(f"{name}: {result.equal} files equal those of the commit; generated: {made}")
    for finding in findings:
        print(finding.shown())
    unknown = [name for name, result in results.items() if not result.exact]
    for name in unknown:
        print(f"REFUSED {name}: {FORM}")
    print(f"{len(findings)} findings, {len(unknown)} archives in an unknown form")
    if findings:
        return 1
    return 2 if unknown else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
