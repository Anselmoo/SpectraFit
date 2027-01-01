"""External data listed in a manifest, read in place and hash-checked.

The files stay outside the project. A manifest names the sources and the variable that holds the
data root; a hash catalog holds one SHA-256 and size per file; a target names exactly the files
it needs. The catalog keys a file by its source: ``<source id>/<path inside the source's
folder>``, where the id may itself hold a slash; `ExternalSource.location` maps such a key to the
file's path below the root (``<source path>/<path inside the folder>``), which `read_verified`
opens when it is given one. `read_verified` reads one file in place below the
root and returns its bytes only when size and SHA-256 match, so a caller never re-opens a
path that was checked earlier. A root that is unset or no folder is reported by
`locate_root` with a reason. Below a root that is there, a missing or changed file is an error.

Paths are stored as relative POSIX paths in Unicode NFC, because macOS may report the same
name decomposed. Error texts name the relative path only, never the root.
"""

import gzip
import hashlib
import io
import tomllib
import unicodedata
import zlib
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from spectrafit.errors import SpectraFitError
from spectrafit.schema.human_files import require_toml_name
from spectrafit.schema.io import MAX_LOG_BYTES, MAX_TOML_BYTES, checked_toml, read_capped

EXTERNAL_ROOT_ENV: Final = "SPECTRAFIT_DATA_ROOT"
"""Environment variable that names the data root, the folder that holds the external data."""

_SHA256: Final = r"^[0-9a-f]{64}$"

type Count = Annotated[int, Field(ge=0)]
"""A size or a number of files, never negative."""
type Sha256Hex = Annotated[str, Field(pattern=_SHA256)]
"""A SHA-256 digest as 64 lowercase hex digits."""
type NonEmpty = Annotated[str, Field(min_length=1)]
"""A string with at least one character."""


class ExternalDataError(SpectraFitError):
    """External data cannot be located, loaded or matched to their manifest."""


class ExternalHashMismatchError(SpectraFitError):
    """A data file differs from its manifest entry in size or SHA-256; the target fails.

    A sibling of `ExternalDataError`, not a subclass, because a class sits at most one level
    below `SpectraFitError`; catch both where both apply.
    """


def _relative_posix(path: str) -> str:
    """Check that a path is a plain relative POSIX path and return it in NFC.

    Args:
        path (str): The path as written in a manifest or catalog.

    Returns:
        str: The path in Unicode NFC.

    Raises:
        ValueError: The path is empty or absolute, has an empty, ``.`` or ``..`` segment,
            or holds a backslash or NUL.
    """
    normal = unicodedata.normalize("NFC", path)
    if "\\" in normal or "\x00" in normal:
        msg = "a data path holds no backslash or NUL"
        raise ValueError(msg)
    if normal.startswith("/"):
        msg = "a data path is relative to the data root"
        raise ValueError(msg)
    if any(segment in {"", ".", ".."} for segment in normal.split("/")):
        msg = "a data path has no empty, '.' or '..' segment"
        raise ValueError(msg)
    return normal


class ExternalFile(BaseModel):
    """One file below the data root with its size and SHA-256.

    Attributes:
        path (str): The catalog key of the file, POSIX separators, NFC: in the hash catalog
            ``<source id>/<path inside the source's folder>``; a target may also name a file by
            its path relative to the data root.
        bytes (Count): Size in bytes.
        sha256 (Sha256Hex): SHA-256 of the content, 64 lowercase hex digits.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    bytes: Count
    sha256: Sha256Hex

    @field_validator("path")
    @classmethod
    def _check_path(cls, path: str) -> str:
        """Accept only a plain relative POSIX path, stored in NFC.

        Args:
            path (str): The path as given.

        Returns:
            str: The path in NFC.
        """
        return _relative_posix(path)


class ExternalTarget(BaseModel):
    """A named set of files.

    Attributes:
        id (NonEmpty): The id, for example ``set-1``.
        files (tuple[ExternalFile, ...]): The files the target needs, at least one, each once.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: NonEmpty
    files: tuple[ExternalFile, ...]

    @model_validator(mode="after")
    def _unique_paths(self) -> Self:
        """Refuse a target that lists no file, or one file twice.

        Returns:
            Self: The unchanged target.

        Raises:
            ValueError: No file, or a path occurs more than once.
        """
        if not self.files:
            msg = f"target {self.id} lists no file"
            raise ValueError(msg)
        seen: set[str] = set()
        for file in self.files:
            if file.path in seen:
                msg = f"target {self.id} lists {file.path} twice"
                raise ValueError(msg)
            seen.add(file.path)
        return self


class ExternalSource(BaseModel):
    """One source of the manifest: a folder below the data root.

    Attributes:
        id (NonEmpty): Source id.
        paper (str | None): Citation key of the publication the data belong to, if any.
        path (str): Folder of the source, relative to the data root.
        files (Count): Number of files in the source.
        bytes (Count): Total size of the source in bytes.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: NonEmpty
    paper: str | None = None
    path: str
    files: Count
    bytes: Count

    @field_validator("path")
    @classmethod
    def _check_path(cls, path: str) -> str:
        """Accept only a plain relative POSIX path, stored in NFC.

        Args:
            path (str): The path as given.

        Returns:
            str: The path in NFC.
        """
        return _relative_posix(path)

    def location(self, key: str) -> str | None:
        """Map a hash catalog key of this source to the file's path below the data root.

        The hash catalog keys a file as ``<source id>/<rest>``, and the file lies at
        ``<source path>/<rest>`` below the root. The id is matched with its trailing slash, so an
        id that is only a prefix of a key's leading characters does not match.

        Args:
            key (str): The catalog key, a plain relative POSIX path.

        Returns:
            str | None: ``<source path>/<rest>`` in NFC; None if the key does not start with the
                id of this source and a slash.

        Examples:
            >>> source = ExternalSource(id="lab2031/Alpha", path="Data/alpha", files=1, bytes=1)
            >>> source.location("lab2031/Alpha/run/scan.csv")
            'Data/alpha/run/scan.csv'
            >>> source.location("lab2031/AlphaBeta/scan.csv") is None
            True
        """
        prefix = f"{unicodedata.normalize('NFC', self.id)}/"
        normal = unicodedata.normalize("NFC", key)
        if not normal.startswith(prefix):
            return None
        return f"{self.path}/{normal.removeprefix(prefix)}"


class ExternalManifest(BaseModel):
    """The manifest of the external data: which sources exist and where their root comes from.

    Attributes:
        schema_id (NonEmpty): Schema name of the manifest, TOML key ``schema``.
        schema_version (NonEmpty): SchemaVer of the manifest.
        root_env (Literal['SPECTRAFIT_DATA_ROOT']): The root variable, which `locate_root` reads.
        root_default (str | None): Root used when the variable is unset.
        source (tuple[ExternalSource, ...]): The sources, TOML ``[[source]]`` tables.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_id: NonEmpty = Field(alias="schema")
    schema_version: NonEmpty
    root_env: Literal["SPECTRAFIT_DATA_ROOT"]
    root_default: str | None = None
    source: tuple[ExternalSource, ...] = ()


class ExternalRoot(BaseModel):
    """Where the data root is, or why it is unavailable.

    Attributes:
        path (Path | None): The root directory; None when unavailable.
        reason (str): Why the root is unavailable, empty when it is available.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: Path | None
    reason: str

    @property
    def available(self) -> bool:
        """Whether the root is there.

        Returns:
            bool: True when ``path`` names a directory.
        """
        return self.path is not None


def root_variable(environ: Mapping[str, str]) -> str | None:
    """Tell which environment variable names the data root.

    An empty variable counts as unset.

    Args:
        environ (Mapping[str, str]): The environment, usually ``os.environ``.

    Returns:
        str | None: `EXTERNAL_ROOT_ENV`; None if it is unset.

    Examples:
        >>> root_variable({"SPECTRAFIT_DATA_ROOT": "/data"})
        'SPECTRAFIT_DATA_ROOT'
        >>> root_variable({"SPECTRAFIT_DATA_ROOT": ""}) is None
        True
    """
    return EXTERNAL_ROOT_ENV if environ.get(EXTERNAL_ROOT_ENV, "") != "" else None


def locate_root(environ: Mapping[str, str], default: str | None = None) -> ExternalRoot:
    """Find the data root: the root variable first, then the manifest default.

    An empty variable counts as unset (see `root_variable`). Nothing is created.

    Args:
        environ (Mapping[str, str]): The environment, usually ``os.environ``.
        default (str | None): The manifest's ``root_default``, if any.

    Returns:
        ExternalRoot: The root directory, or None with the reason it is unavailable.

    Examples:
        >>> locate_root({}).available
        False
    """
    variable = root_variable(environ)
    if variable is not None:
        candidate, origin = Path(environ[variable]), f"the root from {variable}"
    elif default is not None and default != "":
        candidate, origin = Path(default), "the manifest default root"
    else:
        return ExternalRoot(
            path=None,
            reason=(
                f"external data unavailable: {EXTERNAL_ROOT_ENV} is not set and the manifest names "
                "no default root"
            ),
        )
    if not candidate.is_dir():
        return ExternalRoot(
            path=None,
            reason=(
                f"external data unavailable: {origin} is not a folder; check that the folder is "
                f"available or point {variable or EXTERNAL_ROOT_ENV} at it"
            ),
        )
    return ExternalRoot(path=candidate, reason="")


def read_verified(root: Path, file: ExternalFile, *, location: str | None = None) -> bytes:
    """Read one data file in place and return its bytes if size and SHA-256 match.

    The bytes returned are the bytes hashed, so no later read can see other content. Every
    message names the file by ``file.path``, its catalog key, and never names the root.

    Args:
        root (Path): The data root (``ExternalRoot.path``).
        file (ExternalFile): The manifest entry.
        location (str | None): Where the file lies below the root, for a catalog key that is not
            that path (see `ExternalSource.location`); ``file.path`` if None.

    Returns:
        bytes: The verified content.

    Raises:
        ExternalDataError: The path resolves outside the root, or no regular file is there.
        ExternalHashMismatchError: Size or SHA-256 differ from the entry.
    """
    base = root.resolve()
    resolved = (base / (file.path if location is None else location)).resolve()
    if not resolved.is_relative_to(base):
        problem = f"data file {file.path} resolves outside the data root"
        raise ExternalDataError(
            problem, "replace the link with the file itself or remove the file from the target"
        )
    if not resolved.is_file():
        problem = f"data file {file.path} is missing under the data root"
        raise ExternalDataError(
            problem,
            "check that the data root is the right folder and that the file is where the target "
            "or the hash catalog says",
        )
    size = resolved.stat().st_size
    if size != file.bytes:
        problem = f"data file {file.path} has {size} bytes, its record says {file.bytes}"
        raise ExternalHashMismatchError(
            problem,
            "restore the original file; do not change the record to the new size",
        )
    with resolved.open("rb") as stream:
        content = stream.read(file.bytes + 1)
    if len(content) != file.bytes or hashlib.sha256(content).hexdigest() != file.sha256:
        problem = f"data file {file.path} does not match its recorded SHA-256"
        raise ExternalHashMismatchError(
            problem,
            "restore the original file; do not change the record to the new hash",
        )
    return content


def read_target(root: Path, target: ExternalTarget) -> dict[str, bytes]:
    """Read every file of a target in place, hash-checked, and nothing else.

    Args:
        root (Path): The data root.
        target (ExternalTarget): The target and its files.

    Returns:
        dict[str, bytes]: Verified content by relative path, in the target's order.
    """
    return {file.path: read_verified(root, file) for file in target.files}


_MANIFEST_HINT: Final = (
    "check the file against the ExternalManifest model; it is TOML with schema, schema_version, "
    "root_env, root_default and [[source]] tables"
)
_TARGET_HINT: Final = (
    "check the file against the ExternalTarget model; it is TOML with an id and [[files]] tables "
    "holding path, bytes and sha256"
)


def _load_toml[M: BaseModel](path: Path, model: type[M], what: str, hint: str) -> M:
    """Read a TOML file and validate it, mapping every failure to one fixed message.

    The message names the file by its base name only; no parser text is quoted, and the
    original error is not chained, since its text can quote input values.

    Args:
        path (Path): The file.
        model (type[M]): The model the table must satisfy.
        what (str): What the file should be, for the message.
        hint (str): The next step.

    Returns:
        M: The validated model.

    Raises:
        HumanFileFormatError: The file is named ``.yaml``, ``.yml`` or ``.json``.
        ExternalDataError: The file is larger than `MAX_TOML_BYTES`, or cannot be read, parsed or
            validated.
    """  # noqa: DOC502  # HumanFileFormatError by require_toml_name
    require_toml_name(path)
    try:
        text = read_capped(path, MAX_TOML_BYTES).decode("utf-8")
        return model.model_validate(tomllib.loads(checked_toml(text)))
    except (OSError, ValueError, RecursionError):
        problem = f"{path.name} cannot be read as {what}"
        raise ExternalDataError(problem, hint) from None


def load_manifest(path: Path) -> ExternalManifest:
    """Load a manifest of external data from TOML.

    Args:
        path (Path): The manifest file.

    Returns:
        ExternalManifest: The validated manifest.
    """
    return _load_toml(path, ExternalManifest, "a data manifest", _MANIFEST_HINT)


def load_target(path: Path) -> ExternalTarget:
    """Load a named set of files with their hashes from TOML.

    Args:
        path (Path): The target file.

    Returns:
        ExternalTarget: The validated set.
    """
    return _load_toml(path, ExternalTarget, "a data target", _TARGET_HINT)


def _catalog_lines(path: Path) -> list[bytes]:
    """Read the raw lines of a JSON Lines catalog, gzip-compressed if the name ends in ``.gz``.

    Args:
        path (Path): The catalog file.

    Returns:
        list[bytes]: The lines.

    Raises:
        ExternalDataError: The file cannot be read or decompressed, or is larger than
            `MAX_LOG_BYTES` before or after that.
    """
    try:
        raw = read_capped(path, MAX_LOG_BYTES)
        if path.suffix == ".gz":
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
                raw = stream.read(MAX_LOG_BYTES + 1)
    except (OSError, EOFError, zlib.error) as error:
        problem = f"{path.name} cannot be read as a hash catalog"
        raise ExternalDataError(problem, "restore the original catalog") from error
    if len(raw) > MAX_LOG_BYTES:
        problem = f"{path.name} unpacks to more than {MAX_LOG_BYTES} bytes"
        raise ExternalDataError(problem, "restore the original catalog")
    return raw.splitlines()


def load_hash_catalog(path: Path) -> dict[str, ExternalFile]:
    """Load the per-file hash catalog: one JSON object per line with path, bytes and sha256.

    Blank lines are skipped. Entries are keyed by their path in NFC as the catalog lists it (in
    a manifest's catalog ``<source id>/<rest>``, see `ExternalSource.location`). A bad line
    is reported by number only; the validation error, which quotes the line, is not chained.

    Args:
        path (Path): The catalog, ``.jsonl`` or ``.jsonl.gz``.

    Returns:
        dict[str, ExternalFile]: Entries by relative path, in file order.

    Raises:
        ExternalDataError: The file cannot be read, a line is not a valid record, or a path
            repeats.
    """
    catalog: dict[str, ExternalFile] = {}
    for number, line in enumerate(_catalog_lines(path), start=1):
        if not line.strip():
            continue
        try:
            entry = ExternalFile.model_validate_json(line)
        except ValidationError:
            problem = f"line {number} of {path.name} is not a data file record"
            raise ExternalDataError(
                problem, "check the line against the ExternalFile model: path, bytes and sha256"
            ) from None
        if entry.path in catalog:
            problem = f"line {number} of {path.name} repeats {entry.path}"
            raise ExternalDataError(problem, "remove the duplicate line; every file is hashed once")
        catalog[entry.path] = entry
    return catalog


def select_target(
    target_id: str, catalog: Mapping[str, ExternalFile], paths: Iterable[str]
) -> ExternalTarget:
    """Build a target from exactly the named files of a hash catalog.

    Args:
        target_id (str): The target id.
        catalog (Mapping[str, ExternalFile]): Entries by relative path in NFC.
        paths (Iterable[str]): The files the target needs, relative to the root.

    Returns:
        ExternalTarget: The target with the catalog's entries.

    Raises:
        ExternalDataError: A named file is not in the catalog.
    """
    files: list[ExternalFile] = []
    for path in paths:
        key = unicodedata.normalize("NFC", path)
        if key not in catalog:
            problem = f"target {target_id} needs {key}, which the hash catalog does not list"
            raise ExternalDataError(
                problem,
                "add the size and SHA-256 of the original file to the catalog, or remove the file "
                "from the target",
            )
        files.append(catalog[key])
    return ExternalTarget(id=target_id, files=tuple(files))
