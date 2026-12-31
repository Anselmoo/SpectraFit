"""The report bundle: every rendering, the tables, the figures, provenance, lockfile and checksums.

Beside the four renderings and the two CSV tables the bundle holds the Excel workbook
``report.xlsx`` and each figure of ``Report.figures`` as ``figure-<n>.pdf`` and ``figure-<n>.png``,
numbered from 1 in the report's order, so the files a paper needs come from one call; the PNG is
also the picture of the Markdown and the notebook, and the HTML holds an SVG. The annotation
log of the project is one more file, ``annotations.jsonl``, byte for byte. A figure that breaks a
blocking figure rule raises the renderer's `FigureRuleError` before any file is written.

The layout follows the spectrafit-core reproducibility folder: a provenance JSON with an
environment block (Python and package versions, no host name, no user path), a hashed
lockfile of the installed distributions, and ``checksums.sha256`` in `sha256sum` format,
written last. ``sha256sum -c checksums.sha256`` run in the bundle directory passes for an
intact bundle. Files are written as UTF-8 bytes with newline line ends, so a hash is the same
on every platform.
"""

import csv
import errno
import hashlib
import io
import platform
import re
import stat
from importlib import metadata
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Final

from pydantic import BaseModel, ConfigDict

from spectrafit.errors import describe, shorten
from spectrafit.project.annotation_export import log_bytes, tell_of_notes
from spectrafit.project.annotations import AnnotationLog
from spectrafit.project.session import ANNOTATIONS_FILE
from spectrafit.report.build import DISTRIBUTION, package_version
from spectrafit.report.model import Provenance, Report, ReportError, ReportWriteError
from spectrafit.report.renderers import (
    figure_file,
    render_html,
    render_json,
    render_markdown,
    render_notebook,
)
from spectrafit.report.tables import parameters_csv, report_xlsx, statistics_csv
from spectrafit.schema.io import read_capped
from spectrafit.show.mpl import render

CHECKSUMS_NAME: Final = "checksums.sha256"
"""File name of the checksum list; it covers every other file of the bundle."""
_CHECK_ACCESS: Final = "check that the file can be read, and verify the bundle again"

MAX_CHECKSUMS_BYTES: Final = 1 << 20
"""Largest checksum list `verify_bundle` reads; a line takes about 80 bytes."""
MAX_DIST_RECORD_CHARACTERS: Final = 1 << 24
"""Longest RECORD of an installed distribution that is hashed, about 100 000 files."""

_LINE: Final = re.compile(r"^([0-9a-f]{64})  ([^/\\\x00-\x1f][^\\\x00-\x1f]*)$")
_SEPARATORS: Final = re.compile(r"[-_.]+")
_NO_FILE: Final = frozenset(
    {errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.ENAMETOOLONG, errno.EINVAL}
)
"""Errors that say no file has this name; Windows gives EINVAL for a character it forbids."""
_INSTALLER_FILES: Final = frozenset({"INSTALLER", "REQUESTED", "RECORD", "direct_url.json"})
"""Files an installer writes into ``.dist-info``; they differ between pip and uv for one wheel."""


class Environment(BaseModel):
    """The software a report was built with.

    Attributes:
        python (str): Python version.
        platform (str): Platform string from `platform.platform`.
        spectrafit (str): Installed SpectraFit version.
        spectrafit_core (str): Installed spectrafit-core version.
        numpy (str): Installed NumPy version.
        pydantic (str): Installed pydantic version.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    python: str
    platform: str
    spectrafit: str
    spectrafit_core: str
    numpy: str
    pydantic: str


class ProvenanceFile(BaseModel):
    """The content of ``provenance.json``: the report's provenance and the environment.

    Attributes:
        provenance (Provenance): What the numbers came from.
        environment (Environment): Python, platform and package versions.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    provenance: Provenance
    environment: Environment


class BundleFile(BaseModel):
    """One file of a bundle and its hash.

    Attributes:
        path (str): Path relative to the bundle directory, with ``/`` separators.
        sha256 (str): sha256 of the file's bytes as 64 hex characters.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    sha256: str


class Bundle(BaseModel):
    """A written bundle.

    Attributes:
        directory (Path): The bundle directory.
        files (tuple[BundleFile, ...]): Every file the checksum list covers, sorted by path.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    directory: Path
    files: tuple[BundleFile, ...]


def _normalised(name: str) -> str:
    """Return a distribution name in its PEP 503 form.

    Args:
        name (str): The name.

    Returns:
        str: Lower case, with each run of ``-``, ``_`` and ``.`` replaced by one ``-``.
    """
    return _SEPARATORS.sub("-", name).lower()


def _record_digest(dist: metadata.Distribution) -> str:
    """Hash the files a distribution installed, as its RECORD lists them.

    The digest covers every RECORD row with a hash, sorted, except the files an installer
    writes itself (``INSTALLER``, ``REQUESTED``, ``RECORD``, ``direct_url.json`` in
    ``.dist-info``), compiled ``.pyc`` files and files outside the install root (console
    scripts): the same wheel gives the same digest under pip and uv. For an editable install the
    RECORD lists the path file and the metadata, not the source tree.

    The hashes are the ones RECORD declares, not a new hash of the installed bytes.

    Args:
        dist (metadata.Distribution): The installed distribution.

    Returns:
        str: sha256 hex of the kept ``path,hash`` rows, one per line.

    Raises:
        ReportError: If the distribution has no RECORD, the RECORD lists no hashed file, or the
            RECORD is longer than `MAX_DIST_RECORD_CHARACTERS` or cannot be read (a field over the
            csv limit of 131 072 characters, bytes that are not UTF-8, or a quote that is not
            closed).
    """
    try:
        record = dist.read_text("RECORD")
        if record is not None and len(record) > MAX_DIST_RECORD_CHARACTERS:
            problem = (
                f"the RECORD of the distribution {shorten(dist.name)} is longer than "
                f"{MAX_DIST_RECORD_CHARACTERS} characters"
            )
            raise ReportError(problem, "reinstall it with uv or pip, then build the report again")
        rows = list(csv.reader(io.StringIO(record or ""), strict=True))
    except (csv.Error, UnicodeDecodeError) as error:
        problem = f"the RECORD of the distribution {shorten(dist.name)} cannot be read"
        raise ReportError(
            problem, "reinstall it with uv or pip, then build the report again"
        ) from error
    kept = sorted(
        f"{row[0]},{row[1]}\n"
        for row in rows
        if len(row) >= 2  # noqa: PLR2004  # path and hash; the size may be missing
        and row[1]
        and not row[0].endswith(".pyc")
        and not row[0].startswith("../")
        and not (
            PurePosixPath(row[0]).parent.name.endswith(".dist-info")
            and PurePosixPath(row[0]).name in _INSTALLER_FILES
        )
    )
    if not kept:
        problem = f"the distribution {shorten(dist.name)} has no RECORD with hashed files"
        raise ReportError(problem, "reinstall it with uv or pip, then build the report again")
    return _sha256("".join(kept).encode("utf-8"))


def lockfile_text() -> str:
    """Write the installed distributions as a hashed lockfile.

    Each line is ``name==version record-sha256:<hex>``: the name in PEP 503 form and the digest
    of the file hashes that the distribution's RECORD declares (`_record_digest`). The installer
    wrote those hashes when it installed the wheel; nothing re-reads the installed files, so
    the lockfile names the software the report ran with but does not prove it: a file edited
    after installation leaves it unchanged. The digest is not a wheel hash either, so the file
    is no input for ``pip install --require-hashes``. A distribution that cannot be hashed
    raises the `ReportError` of `_record_digest`.

    Returns:
        str: One line per installed distribution, sorted and without duplicates.
    """
    lines = {
        f"{_normalised(dist.name)}=={dist.version} record-sha256:{_record_digest(dist)}"
        for dist in metadata.distributions()
    }
    return "".join(f"{line}\n" for line in sorted(lines))


def _environment() -> Environment:
    """Read the versions of this process.

    Returns:
        Environment: Python, platform and the four package versions.
    """
    return Environment(
        python=platform.python_version(),
        platform=platform.platform(),
        spectrafit=package_version(DISTRIBUTION),
        spectrafit_core=package_version("spectrafit-core"),
        numpy=package_version("numpy"),
        pydantic=package_version("pydantic"),
    )


def _sha256(data: bytes) -> str:
    """Hash bytes.

    Args:
        data (bytes): The bytes.

    Returns:
        str: sha256 as 64 hex characters.
    """
    return hashlib.sha256(data).hexdigest()


def _paper_files(report: Report) -> dict[str, bytes]:
    """Write the files of a report that go into a paper: the workbook and every figure.

    The workbook comes from `report_xlsx`, each figure from `spectrafit.show.mpl.render`; both
    give the same bytes for the same input, except that a PNG is only as stable as the
    installed matplotlib and its fonts.

    Args:
        report (Report): The report.

    Returns:
        dict[str, bytes]: ``report.xlsx``, then ``figure-<n>.pdf`` and ``figure-<n>.png`` for
            the n-th figure of ``report.figures``, n from 1; no figure file without figures.
    """
    files = {"report.xlsx": report_xlsx(report)}
    for number, spec in enumerate(report.figures, start=1):
        files[figure_file(number, "pdf")] = render(spec, "pdf")
        files[figure_file(number, "png")] = render(spec, "png")
    return files


def bundle_contents(
    report: Report, *, annotations: AnnotationLog | None = None
) -> dict[str, bytes]:
    """Make every file of a bundle in memory; nothing is written.

    Args:
        report (Report): The report.
        annotations (AnnotationLog | None): The annotation log of the project; None for a report
            that belongs to no project.

    Returns:
        dict[str, bytes]: The bytes by file name, in write order: the files `write_bundle` names
            and, last, ``checksums.sha256`` over all of them.

    Raises:
        ReportError: If a package version cannot be read, or a text cannot be stored in the
            workbook.
        LogError: If the annotation log is damaged.
    """  # noqa: DOC502  # ReportError by _environment and the workbook writer, LogError by the log
    provenance = ProvenanceFile(provenance=report.provenance, environment=_environment())
    paper = _paper_files(report)
    pictures = tuple(
        paper[figure_file(number, "png")] for number in range(1, len(report.figures) + 1)
    )
    contents = {
        "report.md": render_markdown(report).encode("utf-8"),
        "report.html": render_html(report).encode("utf-8"),
        "report.ipynb": render_notebook(report, pictures).encode("utf-8"),
        "report.json": render_json(report).encode("utf-8"),
        "parameters.csv": parameters_csv(report).encode("utf-8"),
        "statistics.csv": statistics_csv(report).encode("utf-8"),
        "provenance.json": (provenance.model_dump_json(indent=2) + "\n").encode("utf-8"),
        "environment.lock": lockfile_text().encode("utf-8"),
        **paper,
    }
    if annotations is not None:
        contents[ANNOTATIONS_FILE] = log_bytes(annotations)
    listing = "".join(f"{_sha256(contents[path])}  {path}\n" for path in sorted(contents))
    return {**contents, CHECKSUMS_NAME: listing.encode("utf-8")}


def write_bundle(
    report: Report, directory: Path | str, *, annotations: AnnotationLog | None = None
) -> Bundle:
    """Write a report and its evidence into a new or empty directory.

    A report does not know the project its fit belongs to, so the caller gives the log: pass
    ``session.annotations`` for a result of a project. An empty log is written as an empty file;
    a bundle without the file was written without a log, which says nothing about notes.

    Args:
        report (Report): The report.
        directory (Path | str): The bundle directory; created, with parents, if it is missing.
        annotations (AnnotationLog | None): The annotation log of the project, written whole as
            ``annotations.jsonl``; None for a report that belongs to no project.

    Returns:
        Bundle: The directory and the hash of every file the checksum list covers: the four
            renderings, the two CSV tables, ``report.xlsx``, ``figure-<n>.pdf`` and
            ``figure-<n>.png`` per report figure, ``provenance.json``, ``environment.lock``
            and, with a log, ``annotations.jsonl``.

    Raises:
        ReportWriteError: If the directory exists and is not empty, or is not a directory.
        ReportError: If a package version cannot be read, or a text cannot be stored in the
            workbook.
        LogError: If the annotation log is damaged; nothing is written then.
    """  # noqa: DOC502  # ReportError by _environment and the workbook writer, LogError by the log
    directory = Path(directory)
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        problem = "the bundle directory exists and is not empty"
        raise ReportWriteError(problem, "give a new or empty directory")
    contents = bundle_contents(report, annotations=annotations)
    files = tuple(
        BundleFile(path=path, sha256=_sha256(contents[path]))
        for path in sorted(contents.keys() - {CHECKSUMS_NAME})
    )
    directory.mkdir(parents=True, exist_ok=True)
    for path, data in contents.items():
        (directory / path).write_bytes(data)
    tell_of_notes(contents.get(ANNOTATIONS_FILE, b"").decode())
    return Bundle(directory=directory, files=files)


def _file_sha256(path: Path) -> str:
    """Hash a file in blocks, so a large file takes no memory.

    Args:
        path (Path): The file.

    Returns:
        str: The SHA-256 in hex.
    """
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _escapes(path: str) -> bool:
    """Tell whether a listed path could name a file outside the bundle.

    Args:
        path (str): A path from the checksum list.

    Returns:
        bool: True for a ``..`` part, an absolute path or a drive such as ``C:``.
    """
    windows = PureWindowsPath(path)
    return ".." in PurePosixPath(path).parts or bool(windows.drive or windows.root)


def _is_intact(directory: Path, name: str, sha256: str) -> bool:
    """Tell whether a listed file is there with the listed hash.

    Args:
        directory (Path): The bundle directory.
        name (str): The file's path from the checksum list.
        sha256 (str): The listed SHA-256 in hex.

    Returns:
        bool: False for another hash, for something that is not a regular file and for a name no
            file has, such as one that is longer than the file system allows.

    Raises:
        ReportError: If the file is there but cannot be read, which says nothing about its content.
    """
    target = directory / name
    try:
        return stat.S_ISREG(target.stat().st_mode) and _file_sha256(target) == sha256
    except OSError as error:
        if error.errno in _NO_FILE:
            return False
        problem = f"{shorten(name)} cannot be read: {describe(error)}"
        raise ReportError(problem, _CHECK_ACCESS) from error


def verify_bundle(directory: Path) -> tuple[str, ...]:
    """Check the files of a bundle against its checksum list.

    Args:
        directory (Path): The bundle directory.

    Returns:
        tuple[str, ...]: The relative paths that are missing or whose hash differs, sorted;
            empty for an intact bundle. A file the list does not name is not looked at, and
            the list itself is not covered by anything.

    Raises:
        ReportError: If the checksum list is missing, is larger than `MAX_CHECKSUMS_BYTES`, cannot
            be read as UTF-8 text, names a file twice, or has a line that is not ``<sha256 hex>``,
            two blanks and a relative path inside the bundle; or if a listed file cannot be read.
    """
    listing = directory / CHECKSUMS_NAME
    if not listing.is_file():
        problem = f"the bundle has no {CHECKSUMS_NAME}"
        raise ReportError(problem, "check the directory is a report bundle")
    try:
        lines = read_capped(listing, MAX_CHECKSUMS_BYTES).decode("utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        problem = f"{CHECKSUMS_NAME} cannot be read as UTF-8 text: {describe(error)}"
        unreadable = isinstance(error, OSError) and error.errno != errno.EFBIG
        next_step = _CHECK_ACCESS if unreadable else "write the list again with write_bundle"
        raise ReportError(problem, next_step) from error
    wrong: list[str] = []
    listed: set[PurePosixPath] = set()
    for line in lines:
        found = _LINE.match(line)
        if found is None or _escapes(found[2]):
            problem = (
                f"a line of {CHECKSUMS_NAME} is not a checksum and a relative path: {shorten(line)}"
            )
            raise ReportError(problem, "write the list again with write_bundle")
        if PurePosixPath(found[2]) in listed:
            problem = f"{CHECKSUMS_NAME} names {shorten(found[2])} twice"
            raise ReportError(problem, "write the list again with write_bundle")
        listed.add(PurePosixPath(found[2]))
        if not _is_intact(directory, found[2], found[1]):
            wrong.append(found[2])
    return tuple(sorted(wrong))
