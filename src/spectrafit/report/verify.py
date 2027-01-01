"""The verification file of a closed fit report.

Closing a report is an explicit call, `close_report`; nothing closes a report implicitly. It
writes a self-contained Python script (and on request a notebook, ``forms``) into the
project's ``verification`` folder. The file embeds a `VerificationPlan`: every input file with
its locator and its content hash, the preparation steps of the fitted signal, the fit model and
settings, the platform class and numerics epoch it was closed under, and the expected
ResultDigest of the stored `ModelledResult`. Run in a fresh process, it checks every input hash
before anything is read or fitted, re-reads the files, re-runs the steps and the fit, rebuilds
the `ModelledResult` and compares its ResultDigest with the expected one.

Exit codes of a verification file, in the order the checks run:

====  =========================  ==================================================================
code  status                     meaning
====  =========================  ==================================================================
0     ``verified``               same platform class and epoch; the ResultDigest matches exactly
1     (none)                     Python's own code: SpectraFit could not even start
2     ``error``                  the plan is not valid, an inside input resolves outside the
                                 project (checked before any input is opened), the notebook
                                 file name is not a plain stem, or a step or the fit raised a
                                 SpectraFit error; ``could not import SpectraFit`` when it is
                                 not installed
3     ``input_changed``          an input file is missing or has another hash; nothing was fitted
4     ``lineage_differs``        a raw signal (any class) or, within the class, the fitted signal
                                 is not the one that was fitted
5     ``digest_differs``         same class and epoch, and the ResultDigest differs: an edit or a
                                 real change; only this code means "not the same result"
6     ``same_within_tolerance``  another platform class, and the ResultDigest matches exactly
7     ``not_comparable``         another platform class, and the fitted signal or the ResultDigest
                                 differs: "different platform class, not comparable bit for bit"
8     ``epoch_differs``          the file was closed under another ``NUMERICS_EPOCH``; nothing
                                 after the raw signals is compared
9     ``not_found``              the notebook cannot find its own file from the working folder:
                                 a notebook in a ``verification`` folder with the exact plan line
10    ``unexpected``             an exception that is not a SpectraFit error; the message names
                                 its type (and an OS error's reason), never a path or a traceback
====  =========================  ==================================================================

Across platform classes the file does not compare numbers within `RTOL`: the plan holds no
fitted values to compare against, and the fit cases have no measured cross-class margin
(`spectrafit.project.platform.RTOL`). A difference across classes is therefore code 7, never
the code 5 of an edit, and an edit is only told apart from platform drift within one class.

Paths: a file inside the project is referenced relative to the project root,
which the file finds from its own location, so the project folder can move; a file outside is
referenced by its absolute path, with a warning (logged by `ProjectRoot.locate`) and
its copy offer returned to the caller; ``copy_outside=True`` accepts the offer. The script finds
its folder from ``__file__``; the notebook has no ``__file__`` and searches for its own file
from the working folder upwards (`verify_notebook`): the nearest ``verification`` folder that
holds a notebook of its name with its exact plan line in a code cell wins, also a copy deeper
inside the project, and a folder that cannot be searched is skipped. The search reads a notebook
as Jupyter saves it (cell ids, kernel metadata, outputs, a source as one string), up to 1 MiB.
The ``verification`` folder and the copy folder must be real folders inside the project: a
symbolic link there is refused, and the verification folder is checked again before each write
and before a refusal removes anything (the window between a check and the next file operation
remains, `_real_folder`). An inside
locator is a portable relative path and must resolve inside the project, and an outside
locator is an absolute path; the run ledger must lie in the project's ``.spectrafit`` folder,
which must be a real folder, not a symbolic link. An input file inside the project whose
relative path is not portable (a ``:``, a Windows device name such as ``CON``, a trailing dot,
a name not in Unicode NFC) is refused with the part to rename.

Only a committed fit is closed: the stored result and its fitted signal must be in
the object store, a prepared fitted signal must have a ``stored`` entry in the run ledger
(`commit_result`), and the fit result must be the one the stored result was made from. Before
it returns, `close_report` runs every file it wrote in a fresh process. A refusal, at any point,
leaves no file of this call behind: the name is checked before anything is copied or written,
and on a later refusal the copies, the written files and every folder this call created are
removed; a folder that existed before is kept.

Import isolation (security): the check run uses ``python -I``. The script removes its own folder
from ``sys.path`` before it imports anything but ``os`` and ``sys``, and the notebook removes the
working folder, so a planted ``spectrafit`` or ``pathlib`` beside the file is not imported; run
the file yourself with ``python -I`` as well, which also ignores ``PYTHON*`` variables.

Defaults: the close is an explicit function; the script is the default form and the notebook comes
on request; the file compares whatever `result_digest` gives at run time.

Limits:

- Integrity record: the hash of a written file and its expected ResultDigest are returned
  (`WrittenFile.sha256`, `ClosedReport.expected`) but recorded nowhere. The file is
  checked only against the digest it embeds, so an edit that also rewrites ``expected``
  consistently still exits 0; the file proves self-consistency, not that it is unedited.
- Doors: the CLI, the notebook and MCP reach the close through the `files` step `CloseReport`
  (`spectrafit.report.close_step`): `verification_files` plans the bytes and the
  commit runs `check_verification_files` on the written files; that step has no
  ``copy_outside``.
- The close takes a fit result as committed when the store holds it, and a fitted raw signal
  likewise, unless the run ledger flagged it as not stored when read (`commit_result` refuses a raw
  signal, which has no steps).
- The notebook is run as extracted code, never by a Jupyter kernel, and its JSON is not
  validated against the nbformat schema.
"""

import json
import operator
import re
import subprocess
import sys
import unicodedata
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Annotated, Final, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
    field_validator,
    model_validator,
)

from spectrafit.errors import SpectraFitError, describe
from spectrafit.fitting import (
    FitRequest,
    FitResult,
    FitSettings,
    fit_data_from_signal,
    fit_spectrum,
    modelled_result,
)
from spectrafit.fitting.fit_step import with_profile
from spectrafit.model.components import FitModel
from spectrafit.project.annotation_export import COMMENT_PREFIX, log_comments, tell_of_notes
from spectrafit.project.annotations import AnnotationLog
from spectrafit.project.conditions import Condition
from spectrafit.project.hashing import (
    NUMERICS_EPOCH,
    ContentHash,
    content_hash,
    known_under,
    names_of,
    stored_id,
)
from spectrafit.project.identities import Digest, result_digest
from spectrafit.project.ledger import RunLedger
from spectrafit.project.paths import (
    CopyOffer,
    InsideProject,
    Located,
    OutsideProject,
    ProjectPathError,
    ProjectRoot,
    file_sha256,
    is_real_folder,
    undo_created,
)
from spectrafit.project.platform import platform_class
from spectrafit.project.platform import same_class as is_same_class
from spectrafit.project.recipe import BrokenLineage, RecipeStep, Workspace, lineage_of
from spectrafit.project.replay import REPLAY_TIMEOUT_SECONDS, run_recipe_steps
from spectrafit.project.session import ANNOTATIONS_FILE, STATE_FOLDER
from spectrafit.project.store import write_new_file
from spectrafit.project.tiers import (
    ModelledResult,
    OperationRef,
    PreparedSignal,
    RawSignal,
    SubtractionRecord,
    _check_path,
    check_subtraction_copy,
)
from spectrafit.project.uncertainty import NOT_VARIED, NoSigma, Verdict
from spectrafit.reading import ColumnsOptions, read_columns
from spectrafit.reading.columns import resolve_table
from spectrafit.schema import Document, StoredName
from spectrafit.schema.io import MAX_LOG_BYTES

VERIFICATION_FOLDER: Final[str] = "verification"
"""Project folder that receives the verification files."""

EXIT_VERIFIED: Final[int] = 0
"""Exit code of a file whose recomputed ResultDigest matches."""
EXIT_ERROR: Final[int] = 2
"""Exit code of a file that could not run its steps or its fit."""
EXIT_INPUT_CHANGED: Final[int] = 3
"""Exit code of a file whose input is missing or has another hash; nothing was fitted."""
EXIT_LINEAGE_DIFFERS: Final[int] = 4
"""Exit code of a file whose re-read or re-prepared signal is not the one that was fitted."""
EXIT_DIGEST_DIFFERS: Final[int] = 5
"""Exit code of a file whose recomputed ResultDigest differs, same platform class and epoch."""
EXIT_SAME_WITHIN_TOLERANCE: Final[int] = 6
"""Exit code of a file whose ResultDigest matches, run in another platform class."""
EXIT_NOT_COMPARABLE: Final[int] = 7
"""Exit code of a file whose results differ, run in another platform class."""
EXIT_EPOCH_DIFFERS: Final[int] = 8
"""Exit code of a file closed under another ``NUMERICS_EPOCH``."""
EXIT_NOT_FOUND: Final[int] = 9
"""Exit code of a notebook that cannot find its own file."""
EXIT_UNEXPECTED: Final[int] = 10
"""Exit code of a file that met an exception that is not a SpectraFit error."""

_NAME: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_NOTEBOOK_NAME: Final = re.compile(rf"{_NAME.pattern}\.ipynb")
_NAME_TAIL: Final[int] = 12
_NOTEBOOK_CAP: Final[int] = 1 << 20
"""Largest notebook file, in bytes, the upward search reads (1 MiB), the annotation log aside."""
_LOG_ROOM: Final[int] = 8 * MAX_LOG_BYTES
"""Most bytes the search reads beyond `_NOTEBOOK_CAP`, for the largest annotation log.

A character of the log takes at most seven bytes for each of its own in the notebook
(``\\\\u007f`` for one byte), and what stands around a line is shorter than the line."""
_LINE_ROOM: Final[int] = 32
"""Bytes that indentation, comma and line end around one line of a notebook may take."""

type FileForm = Literal["script", "notebook"]
"""A form of the verification file: a Python script or a Jupyter notebook."""

type VerificationStatus = Literal[
    "verified",
    "error",
    "input_changed",
    "lineage_differs",
    "digest_differs",
    "same_within_tolerance",
    "not_comparable",
    "epoch_differs",
    "not_found",
    "unexpected",
]
"""What a verification run found."""


class VerificationRefusedError(SpectraFitError, ValueError):
    """`close_report` wrote no verification file: the fit is not committed, or did not verify."""


class ColumnsSource(BaseModel):
    """A data file the fitted signal was read from, and how it was read.

    Attributes:
        file (Path): Where the file is now, inside or outside the project.
        options (ColumnsOptions): The options it was read with (`read_columns`).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    file: Path
    options: ColumnsOptions


class InsideLocator(BaseModel):
    """An input file inside the project, by its project-relative POSIX path.

    The path follows the portable rule of `SourceFile.path`: not absolute, no ``..``, ``.`` or
    empty part, no backslash and no drive (``:``), so a plan cannot name a file above the root.

    Attributes:
        where (Literal['inside']): Discriminator.
        relative (str): Portable path relative to the project root.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    where: Literal["inside"] = "inside"
    relative: str = Field(min_length=1)

    @field_validator("relative")
    @classmethod
    def _portable(cls, relative: str) -> str:
        """Check the path with the portable rule of `SourceFile.path`.

        Args:
            relative (str): The path as given.

        Returns:
            str: The same path.
        """
        return _check_path(relative)


class OutsideLocator(BaseModel):
    """An input file outside the project, by its absolute path.

    Attributes:
        where (Literal['outside']): Discriminator.
        absolute (str): Absolute, resolved path.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    where: Literal["outside"] = "outside"
    absolute: str = Field(min_length=1)

    @field_validator("absolute")
    @classmethod
    def _absolute(cls, absolute: str) -> str:
        """Require an absolute path, so the file is never looked up from the working folder.

        Args:
            absolute (str): The path as given.

        Returns:
            str: The same path.

        Raises:
            ValueError: If the path is not absolute on this platform.
        """
        if not Path(absolute).is_absolute():
            message = "an outside input file must be named by its absolute path"
            raise ValueError(message)
        return absolute


type FileLocator = Annotated[InsideLocator | OutsideLocator, Field(discriminator="where")]
"""Where a verification file finds an input file."""


class VerificationInput(BaseModel):
    """One input file of a verification plan, in the order of the recipe's roots.

    Attributes:
        locator (FileLocator): Where the file is.
        source_path (str): The path the raw signal records (`SourceFile.path`); the reader gets
            it back, so the raw signal's content id does not depend on where the file is now.
        sha256 (ContentHash): Hash of the file's bytes, checked before anything is read.
        options (ColumnsOptions): How the file is read.
        signal (int): Position of the raw signal among the signals the file reads to.
        content_id (ContentHash): Content id of that raw signal.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    locator: FileLocator
    source_path: str = Field(min_length=1)
    sha256: ContentHash
    options: ColumnsOptions
    signal: int = Field(ge=0)
    content_id: ContentHash


def _undeclared(entry: SubtractionRecord | tuple[str, ...] | None) -> bool:
    """Tell whether a plan carries no such entry, so that its JSON leaves the key out.

    Args:
        entry (SubtractionRecord | tuple[str, ...] | None): The plan's static subtraction or its
            profiled parameters.

    Returns:
        bool: True for no entry.
    """
    return entry is None


class VerificationPlan(BaseModel):
    """Everything a verification file runs, embedded in the file as JSON.

    Attributes:
        format (Literal[2]): Plan layout version.
        project_root (Literal['..']): The project root relative to the file's folder: always
            the parent, since the file lives in the root's ``verification`` folder.
        platform_class (str): `platform_class` of the process that closed the report.
        epoch (int): ``NUMERICS_EPOCH`` of the code that closed the report.
        inputs (tuple[VerificationInput, ...]): The input files, by recipe root position.
        steps (tuple[RecipeStep, ...]): The preparation steps from the raw signals to the
            fitted signal; empty when a raw signal was fitted.
        names (tuple[StoredName, ...]): The id the lineage names each raw signal and then each
            step output by, with its content hash at the schema the report was closed under.
            Empty, and left out of the JSON, when no migration changed any of them, so such a
            plan is unchanged and an older SpectraFit still reads it.
        fitted (ContentHash): Content hash of the fitted signal at the schema the report was
            closed under, which the steps must make again; ``parents`` holds its stored id.
        model (FitModel): The fit model with its start values and bounds.
        settings (FitSettings): The solver settings.
        static_subtraction (SubtractionRecord | None): The stored result's copy of the static
            subtraction its fitted signal declares. The replay derives
            the declaration from the re-prepared signal, as every fit of a stored signal does,
            and refuses a plan whose copy disagrees with it. Left out of the JSON when None, so
            the plan of an undeclared fit is unchanged.
        parents (tuple[ContentHash, ...]): Parents of the stored result.
        operation (OperationRef): Operation of the stored result.
        profile (tuple[str, ...] | None): The parameters whose profile-likelihood intervals the
            stored result holds; the replay profiles them again. Left out of the JSON
            when None, so the plan of a fit without a profile is unchanged.
        units (dict[str, str]): Unit of every parameter, by qualified name.
        conditions (tuple[Condition, ...]): Conditions of the stored result.
        expected (Digest): ResultDigest of the stored result; for one without a verdict on
            correlated residuals, with the one the fit makes now (`build_verification_plan`).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    format: Literal[2] = 2
    project_root: Literal[".."] = ".."
    platform_class: str = Field(min_length=1)
    epoch: int = Field(ge=0)
    inputs: tuple[VerificationInput, ...] = Field(min_length=1)
    steps: tuple[RecipeStep, ...]
    names: tuple[StoredName, ...] = Field(default=(), exclude_if=operator.not_)
    fitted: ContentHash
    model: FitModel
    settings: FitSettings
    static_subtraction: SubtractionRecord | None = Field(default=None, exclude_if=_undeclared)
    parents: tuple[ContentHash, ...] = Field(min_length=1)
    operation: OperationRef
    profile: tuple[str, ...] | None = Field(default=None, exclude_if=_undeclared)
    units: dict[str, str]
    conditions: tuple[Condition, ...]
    expected: Digest

    @model_validator(mode="after")
    def _check_names(self) -> Self:
        """Require a name for every document or none.

        Returns:
            Self: The plan.

        Raises:
            ValueError: If the number of names is neither 0 nor that of inputs and steps.
        """
        if self.names and len(self.names) != len(self.inputs) + len(self.steps):
            message = "a plan holds one name per input and step, or none"
            raise ValueError(message)
        return self

    def lineage_id(self, position: int, made_id: str) -> str:
        """Give the id the lineage names a re-read or re-made document by.

        Args:
            position (int): Its position: the inputs, then the steps.
            made_id (str): Its content hash.

        Returns:
            str: The stored id where the document is the one that id now reads as, else
                ``made_id``.
        """
        if self.names and self.names[position].view_id == made_id:
            return self.names[position].stored_id
        return made_id


class VerificationOutcome(BaseModel):
    """What one verification run found.

    Attributes:
        status (VerificationStatus): The verdict.
        exit_code (int): The exit code the file ends with.
        message (str): One English sentence for standard error.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: VerificationStatus
    exit_code: int
    message: str = Field(min_length=1)


class WrittenFile(BaseModel):
    """A verification file `close_report` wrote and ran.

    Attributes:
        form (FileForm): Script or notebook.
        relative (str): Project-relative POSIX path.
        sha256 (ContentHash): Hash of the file's bytes.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    form: FileForm
    relative: str = Field(min_length=1)
    sha256: ContentHash


class ClosedReport(BaseModel):
    """What closing a report made.

    Attributes:
        files (tuple[WrittenFile, ...]): The verification files, script first; each verified.
        outside (tuple[OutsideProject, ...]): Input files outside the project, each with the
            warning that was logged and the copy offer; empty when all are inside.
        expected (Digest): The ResultDigest the files check.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    files: tuple[WrittenFile, ...] = Field(min_length=1)
    outside: tuple[OutsideProject, ...]
    expected: Digest


def locator_of(located: Located) -> FileLocator:
    """Turn where a file was found into the locator a verification file stores.

    Args:
        located (Located): What `ProjectRoot.locate` returned.

    Returns:
        FileLocator: The project-relative path inside, the absolute path outside.
    """
    if isinstance(located, InsideProject):
        return InsideLocator(relative=located.relative)
    return OutsideLocator(absolute=located.absolute)


def resolve_locator(locator: FileLocator, project_root: Path) -> Path:
    """Find the file a locator names; an inside file must resolve inside the project.

    The check runs before anything is opened, so a symbolic link inside the project that
    points out of it never makes the file an existence or hash oracle for outside files.

    Args:
        locator (FileLocator): The locator.
        project_root (Path): The project root as it is now.

    Returns:
        Path: The resolved path; it may not exist.

    Raises:
        ProjectPathError: If an inside locator resolves outside the project root.
    """
    if isinstance(locator, OutsideLocator):
        return Path(locator.absolute)
    path = project_root.joinpath(*PurePosixPath(locator.relative).parts).resolve()
    if not path.is_relative_to(project_root.resolve()):
        problem = f"input file {locator.relative} resolves outside the project"
        raise ProjectPathError(problem, "replace the link with the file itself")
    return path


def _shown(locator: FileLocator) -> str:
    """Name a locator in a message.

    Args:
        locator (FileLocator): The locator.

    Returns:
        str: The relative path inside the project, the absolute path outside.
    """
    return locator.relative if isinstance(locator, InsideLocator) else locator.absolute


def _changed_inputs(plan: VerificationPlan, root: Path) -> VerificationOutcome | None:
    """Check the hash of every input file before anything is read or fitted.

    Every locator is resolved first (`resolve_locator`), so an inside locator that leaves the
    project stops the run before any file is looked at.

    Args:
        plan (VerificationPlan): The plan.
        root (Path): The project root as it is now.

    Returns:
        VerificationOutcome | None: ``input_changed`` for the first missing or changed file,
            None when every file has its hash.
    """
    for entry in plan.inputs:
        resolve_locator(entry.locator, root)
    for entry in plan.inputs:
        path = resolve_locator(entry.locator, root)
        if not path.is_file():
            message = f"input file {_shown(entry.locator)} is missing; nothing was fitted"
        elif file_sha256(path) != entry.sha256:
            message = (
                f"input file {_shown(entry.locator)} has another hash than when the report was "
                "closed; detected before the fit, nothing was fitted"
            )
        else:
            continue
        return VerificationOutcome(
            status="input_changed", exit_code=EXIT_INPUT_CHANGED, message=message
        )
    return None


class _Mismatch(BaseModel):
    """Why the re-read or re-prepared signal is not the one that was fitted.

    Attributes:
        exact (bool): True when the difference is one no platform class excuses: a raw signal
            or a fitted document that is no signal.
        message (str): One English sentence.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    exact: bool
    message: str = Field(min_length=1)


def _raw_signals(plan: VerificationPlan, root: Path) -> list[tuple[str, Document]] | _Mismatch:
    """Re-read the input files; their hashes were checked.

    Args:
        plan (VerificationPlan): The plan.
        root (Path): The project root as it is now.

    Returns:
        list[tuple[str, Document]] | _Mismatch: The raw signals by the id the steps name them
            by (`VerificationPlan.lineage_id`), in root order, or the first file that no longer
            reads to its raw signal (exact in every class and epoch).
    """
    roots: list[tuple[str, Document]] = []
    for index, entry in enumerate(plan.inputs):
        raw_bytes = resolve_locator(entry.locator, root).read_bytes()
        signals = read_columns(raw_bytes, path=entry.source_path, options=entry.options).signals
        if entry.signal >= len(signals) or content_hash(signals[entry.signal]) != entry.content_id:
            message = (
                f"input file {_shown(entry.locator)} no longer reads to the raw signal it gave"
            )
            return _Mismatch(exact=True, message=message)
        known = plan.lineage_id(index, entry.content_id)
        roots.append((known, known_under(signals[entry.signal], known)))
    return roots


def _fitted_signal(
    plan: VerificationPlan, roots: list[tuple[str, Document]]
) -> RawSignal | PreparedSignal | _Mismatch:
    """Re-run the preparation steps on the re-read raw signals.

    Args:
        plan (VerificationPlan): The plan.
        roots (list[tuple[str, Document]]): The raw signals from `_raw_signals`.

    Returns:
        RawSignal | PreparedSignal | _Mismatch: The fitted signal, or why the re-prepared
            signal is not the one that was fitted.
    """

    def lineage_id(step: int, made_id: str) -> str:
        return plan.lineage_id(len(plan.inputs) + step, made_id)

    candidates = [document for _, document in roots]
    if plan.steps:
        candidates = [run_recipe_steps(plan.steps, roots, lineage_id)[-1][1]]
    found = next((doc for doc in candidates if content_hash(doc) == plan.fitted), None)
    if found is None:
        message = "the preparation steps no longer make the signal that was fitted"
        return _Mismatch(exact=not plan.steps, message=message)
    if not isinstance(found, RawSignal | PreparedSignal):
        return _Mismatch(exact=True, message="the fitted document is not a signal")
    return found


_OTHER_CLASS: Final = "different platform class, not comparable bit for bit"


def _outcome(status: VerificationStatus, exit_code: int, message: str) -> VerificationOutcome:
    """Build an outcome.

    Args:
        status (VerificationStatus): The verdict.
        exit_code (int): Its exit code.
        message (str): One English sentence.

    Returns:
        VerificationOutcome: The outcome.
    """
    return VerificationOutcome(status=status, exit_code=exit_code, message=message)


def _epoch_differs(plan: VerificationPlan) -> VerificationOutcome | None:
    """Refuse to compare a plan closed under another numerics epoch.

    Args:
        plan (VerificationPlan): The plan.

    Returns:
        VerificationOutcome | None: ``epoch_differs``, or None for this code's epoch.
    """
    if plan.epoch == NUMERICS_EPOCH:
        return None
    message = (
        f"the file was closed under numerics epoch {plan.epoch} and this SpectraFit "
        f"has epoch {NUMERICS_EPOCH}; the inputs and raw signals match, nothing else was compared"
    )
    return _outcome("epoch_differs", EXIT_EPOCH_DIFFERS, message)


def _compared(plan: VerificationPlan, found: Digest, *, same_class: bool) -> VerificationOutcome:
    """Compare the recomputed ResultDigest with the expected one.

    Args:
        plan (VerificationPlan): The plan.
        found (Digest): The recomputed ResultDigest.
        same_class (bool): Whether this process is in the plan's platform class.

    Returns:
        VerificationOutcome: ``verified`` or ``digest_differs`` within the class,
            ``same_within_tolerance`` or ``not_comparable`` across classes.
    """
    if not same_class:
        if found == plan.expected:
            message = (
                f"same within tolerance: the ResultDigest {found} matches, run in platform "
                f"class {platform_class()} instead of {plan.platform_class}"
            )
            return _outcome("same_within_tolerance", EXIT_SAME_WITHIN_TOLERANCE, message)
        message = f"{_OTHER_CLASS}: the recomputed ResultDigest is {found}"
        return _outcome("not_comparable", EXIT_NOT_COMPARABLE, message)
    if found != plan.expected:
        message = f"the recomputed ResultDigest {found} differs from the expected {plan.expected}"
        return _outcome("digest_differs", EXIT_DIGEST_DIFFERS, message)
    return _outcome("verified", EXIT_VERIFIED, f"verified: the recomputed ResultDigest is {found}")


def _signal_to_fit(
    plan: VerificationPlan, root: Path, *, same_class: bool
) -> RawSignal | PreparedSignal | VerificationOutcome:
    """Run the checks before the fit in a fixed order: raw signals, epoch, steps.

    Args:
        plan (VerificationPlan): The plan; its input hashes were checked.
        root (Path): The project root as it is now.
        same_class (bool): Whether this process is in the plan's platform class.

    Returns:
        RawSignal | PreparedSignal | VerificationOutcome: The signal to fit, or the outcome
            that ends the run before the fit.
    """
    roots = _raw_signals(plan, root)
    if isinstance(roots, _Mismatch):
        return _outcome("lineage_differs", EXIT_LINEAGE_DIFFERS, roots.message)
    other_epoch = _epoch_differs(plan)
    if other_epoch is not None:
        return other_epoch
    signal = _fitted_signal(plan, roots)
    if not isinstance(signal, _Mismatch):
        return signal
    if signal.exact or same_class:
        return _outcome("lineage_differs", EXIT_LINEAGE_DIFFERS, signal.message)
    return _outcome("not_comparable", EXIT_NOT_COMPARABLE, f"{_OTHER_CLASS}: {signal.message}")


def verify_plan(plan: VerificationPlan, folder: Path) -> VerificationOutcome:
    """Run a verification plan: hashes, raw signals, epoch, then prepare, fit and compare.

    Args:
        plan (VerificationPlan): The plan.
        folder (Path): The folder of the verification file; the project root is found from it.

    Returns:
        VerificationOutcome: ``verified`` only within the plan's platform class and epoch when
            the recomputed ResultDigest equals the expected one; the module docstring lists
            every other status and its exit code.
    """
    root = (folder / plan.project_root).resolve()
    same_class = is_same_class(plan.platform_class, platform_class())
    try:
        changed = _changed_inputs(plan, root)
        if changed is not None:
            return changed
        signal = _signal_to_fit(plan, root, same_class=same_class)
        if isinstance(signal, VerificationOutcome):
            return signal
        check_subtraction_copy(plan.static_subtraction, (signal,))
        data = fit_data_from_signal(signal)
        request = FitRequest(model=plan.model, data=data, settings=plan.settings)
        result = fit_spectrum(request)
        rebuilt = modelled_result(
            result,
            parents=plan.parents,
            operation=plan.operation,
            parent_conditions=_recorded_per_parent(plan.conditions, plan.parents),
            units=plan.units,
        )
        if plan.profile is not None:
            rebuilt = with_profile(rebuilt, result, plan.profile)
    except SpectraFitError as error:
        return _outcome("error", EXIT_ERROR, str(error))
    return _compared(plan, result_digest(rebuilt), same_class=same_class)


def _unexpected(error: Exception) -> VerificationOutcome:
    """Describe an exception that is not a SpectraFit error, without a path or a traceback.

    Args:
        error (Exception): The exception.

    Returns:
        VerificationOutcome: ``unexpected``; the message names the type, and for an OS error
            its reason, but never its file name.
    """
    reason = (
        f": {error.strerror}" if isinstance(error, OSError) and error.strerror is not None else ""
    )
    message = f"an unexpected {type(error).__name__}{reason} stopped the verification"
    return _outcome("unexpected", EXIT_UNEXPECTED, message)


def _parsed(plan_json: str) -> VerificationPlan | VerificationOutcome:
    """Validate the embedded plan.

    Args:
        plan_json (str): The `VerificationPlan` as JSON.

    Returns:
        VerificationPlan | VerificationOutcome: The plan, or ``error`` if it does not validate.
    """
    try:
        return VerificationPlan.model_validate_json(plan_json)
    except ValidationError as error:
        message = f"the embedded plan is not valid: {describe(error)}"
        return _outcome("error", EXIT_ERROR, message)


def verify_text(plan_json: str, folder: Path) -> VerificationOutcome:
    """Run the plan a verification script embeds; the entry point of the script.

    Args:
        plan_json (str): The `VerificationPlan` as JSON.
        folder (Path): The folder of the verification file.

    Returns:
        VerificationOutcome: As `verify_plan`; a plan that does not validate is ``error`` and
            any exception that is not a SpectraFit error is ``unexpected``.
    """
    try:
        plan = _parsed(plan_json)
        if isinstance(plan, VerificationOutcome):
            return plan
        return verify_plan(plan, folder)
    except Exception as error:  # noqa: BLE001  any failure must end in a documented exit code
        return _unexpected(error)


class _SavedCell(BaseModel):
    """A notebook cell as the search reads it, with every key nbformat 4 allows in a cell.

    The nbformat 4 cell schemas forbid other keys, so declaring theirs reads every cell that
    Jupyter saves while an unknown key still refuses the file; only ``cell_type`` and
    ``source`` are read, the rest is held untouched.

    Attributes:
        cell_type (str): ``code``, ``markdown``, ``raw`` or anything else; only ``code`` counts.
        source (str | tuple[str, ...]): The source as one string or as a list of lines.
        id (str | None): The cell id of nbformat 4.5 and later; None before.
        metadata (dict[str, JsonValue]): The cell metadata, not read.
        execution_count (int | None): The execution count of a code cell, not read.
        outputs (tuple[JsonValue, ...]): The outputs of a code cell, not read.
        attachments (dict[str, JsonValue]): The attachments of a markdown or raw cell, not read.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    cell_type: str
    source: str | tuple[str, ...]
    id: str | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    execution_count: int | None = None
    outputs: tuple[JsonValue, ...] = ()
    attachments: dict[str, JsonValue] = Field(default_factory=dict)

    def lines(self) -> list[str]:
        """Split the source into lines, each with its newline, whichever form it was saved in.

        Returns:
            list[str]: The lines.
        """
        text = self.source if isinstance(self.source, str) else "".join(self.source)
        return text.splitlines(keepends=True)


class _SavedNotebook(BaseModel):
    """A notebook document as the search reads it: nbformat 4.4 or later, the keys of nbformat 4.

    Metadata, cell ids, execution counts and outputs are held but not read, so a notebook that
    Jupyter has opened, run and saved is still found; a key outside the nbformat 4 schema
    refuses the file, as that schema does. `_Notebook` stays the strict form that is written.

    Attributes:
        cells (tuple[_SavedCell, ...]): The cells in order.
        nbformat (Literal[4]): Major version.
        nbformat_minor (int): Minor version, at least 4.
        metadata (dict[str, JsonValue]): The notebook metadata, not read.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    cells: tuple[_SavedCell, ...]
    nbformat: Literal[4]
    nbformat_minor: int = Field(ge=4)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


def _log_size(notebook: _SavedNotebook) -> int:
    """Count the bytes the entries of the annotation log take in a notebook file.

    Args:
        notebook (_SavedNotebook): The notebook.

    Returns:
        int: The entries as JSON texts, each with `_LINE_ROOM`.
    """
    return sum(
        len(json.dumps(line)) + _LINE_ROOM
        for cell in notebook.cells
        if cell.cell_type == "code"
        for line in cell.lines()
        if line.startswith(COMMENT_PREFIX)
    )


def _is_own_notebook(candidate: Path, plan_line: str) -> bool:
    """Tell whether a file is the notebook that embeds a plan.

    The file must be a regular file, parse as a notebook (`_SavedNotebook`) and have a code cell
    with a line exactly equal to the plan line; the same line in a markdown cell does not count.
    Without the entries of the annotation log it must have at most `_NOTEBOOK_CAP` bytes; the
    log may be as large as a log can be. A file is read beyond the cap only if the plan line and
    the first entry begin before it; both are ASCII and so have one form in JSON. A file that
    cannot be reached or read, also in a folder that cannot be searched, is not the notebook.

    Args:
        candidate (Path): The file.
        plan_line (str): The exact ``PLAN = ...`` source line the notebook holds.

    Returns:
        bool: True only for a readable notebook with the exact plan line in a code cell.
    """
    try:
        if not candidate.is_file():
            return False
        with candidate.open("rb") as handle:
            data = handle.read(_NOTEBOOK_CAP + 1)
            if len(data) > _NOTEBOOK_CAP:
                needed = (json.dumps(plan_line)[1:-1], COMMENT_PREFIX)
                if any(data.find(text.encode(), 0, _NOTEBOOK_CAP) < 0 for text in needed):
                    return False
                data += handle.read(_LOG_ROOM)
        if len(data) > _NOTEBOOK_CAP + _LOG_ROOM:
            return False
        notebook = _SavedNotebook.model_validate_json(data)
        if len(data) > _NOTEBOOK_CAP and len(data) - _log_size(notebook) > _NOTEBOOK_CAP:
            return False
    except (OSError, ValidationError):
        return False
    return any(plan_line in cell.lines() for cell in notebook.cells if cell.cell_type == "code")


def _notebook_folder(plan_json: str, file_name: str, start: Path) -> Path | None:
    """Find the folder of a notebook from a working folder, upwards.

    A candidate is ``<folder>/<file_name>`` when ``<folder>`` is named ``verification``, or
    ``<folder>/verification/<file_name>``, for the working folder and each folder above it.
    It counts only if it is a notebook with exactly the embedded plan line
    (`_is_own_notebook`), so a file of the same name that merely names the digest, a notebook
    outside a folder named exactly ``verification`` and an unreadable or oversized file are
    never taken; a folder that cannot be searched is skipped. The nearest candidate wins, so a
    copy in a ``verification`` folder below the working folder is taken before the project's.

    Args:
        plan_json (str): The plan JSON exactly as the notebook embeds it.
        file_name (str): The notebook's file name.
        start (Path): The working folder.

    Returns:
        Path | None: The notebook's folder, or None when no candidate is found.
    """
    plan_line = f"PLAN = {plan_json!a}\n"
    here = start.resolve()
    for folder in (here, *here.parents):
        candidates = [folder / VERIFICATION_FOLDER / file_name]
        if folder.name == VERIFICATION_FOLDER:
            candidates.insert(0, folder / file_name)
        for candidate in candidates:
            if _is_own_notebook(candidate, plan_line):
                return candidate.parent
    return None


def verify_notebook(plan_json: str, file_name: str, start: Path) -> VerificationOutcome:
    """Run the plan a verification notebook embeds; the entry point of the notebook.

    A notebook has no ``__file__``: it finds its own file from the working folder upwards
    (`_notebook_folder`), so it runs from its folder, the project root or any folder inside.

    Args:
        plan_json (str): The `VerificationPlan` as JSON.
        file_name (str): The notebook's file name, a plain stem with ``.ipynb``.
        start (Path): The working folder.

    Returns:
        VerificationOutcome: As `verify_text`; ``error`` for a file name that is not a plain
            stem with ``.ipynb``, ``not_found`` when the notebook's own file is not found from
            ``start``.
    """
    try:
        if _NOTEBOOK_NAME.fullmatch(file_name) is None:
            return _outcome("error", EXIT_ERROR, "the notebook file name is not a plain stem")
        plan = _parsed(plan_json)
        if isinstance(plan, VerificationOutcome):
            return plan
        folder = _notebook_folder(plan_json, file_name, start)
        if folder is None:
            message = (
                f"cannot find the notebook folder: no {file_name} for this result in the "
                "working folder or above it; run the notebook from its project"
            )
            return _outcome("not_found", EXIT_NOT_FOUND, message)
        return verify_plan(plan, folder)
    except Exception as error:  # noqa: BLE001  any failure must end in a documented exit code
        return _unexpected(error)


def _script(plan: VerificationPlan) -> str:
    """Write the text of the verification script.

    Args:
        plan (VerificationPlan): The plan; it is embedded as one ASCII string literal.

    Returns:
        str: The script, pure ASCII; it finds the project root from its own location and
            drops its own folder from ``sys.path`` before it imports anything else.
    """
    title = plan.expected
    return (
        f'"""Verification of fit result {title}, written when its report was closed.\n\n'
        "Run it with the Python that has SpectraFit installed, as ``python -I <file>``. It "
        "checks the\nhash of every input file before the fit, re-runs the preparation and the "
        "fit, and exits\nwith 0 only if the recomputed ResultDigest equals the expected one in "
        "the same platform\nclass; spectrafit.report.verify lists every exit code.\n"
        '"""\n\n'
        "import os\n"
        "import sys\n\n"
        "if not sys.flags.isolated:\n"
        "    _HERE = os.path.dirname(os.path.realpath(__file__))\n"
        "    sys.path[:] = [p for p in sys.path if os.path.realpath(p or os.curdir) != _HERE]\n\n"
        "from pathlib import Path\n\n"
        "try:\n"
        "    from spectrafit.report.verify import verify_text\n"
        "except ImportError:\n"
        '    sys.stderr.write("could not import SpectraFit; run this file with its Python\\n")\n'
        f"    sys.exit({EXIT_ERROR})\n\n"
        f"PLAN = {plan.model_dump_json()!a}\n\n"
        'if __name__ == "__main__":\n'
        "    outcome = verify_text(PLAN, Path(__file__).resolve().parent)\n"
        '    sys.stderr.write(outcome.message + "\\n")\n'
        "    sys.exit(outcome.exit_code)\n"
    )


class _MarkdownCell(BaseModel):
    """A markdown cell of a notebook (nbformat 4.4).

    Attributes:
        cell_type (Literal['markdown']): Discriminator.
        metadata (dict[str, str]): Cell metadata; empty.
        source (tuple[str, ...]): The lines, each with its newline.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    cell_type: Literal["markdown"] = "markdown"
    metadata: dict[str, str] = Field(default_factory=dict)
    source: tuple[str, ...]


class _CodeCell(BaseModel):
    """A code cell of a notebook (nbformat 4.4), never run, so without outputs.

    Attributes:
        cell_type (Literal['code']): Discriminator.
        metadata (dict[str, str]): Cell metadata; empty.
        source (tuple[str, ...]): The lines, each with its newline.
        execution_count (None): Not run.
        outputs (tuple[str, ...]): No outputs.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    cell_type: Literal["code"] = "code"
    metadata: dict[str, str] = Field(default_factory=dict)
    source: tuple[str, ...]
    execution_count: None = None
    outputs: tuple[str, ...] = ()


class _Notebook(BaseModel):
    """A notebook document (nbformat 4.4).

    Attributes:
        cells (tuple[_MarkdownCell | _CodeCell, ...]): The cells in order.
        metadata (dict[str, str]): Notebook metadata; empty.
        nbformat (Literal[4]): Major version.
        nbformat_minor (Literal[4]): Minor version.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    cells: tuple[_MarkdownCell | _CodeCell, ...]
    metadata: dict[str, str] = Field(default_factory=dict)
    nbformat: Literal[4] = 4
    nbformat_minor: Literal[4] = 4


def _notebook(plan: VerificationPlan, file_name: str, comments: tuple[str, ...] = ()) -> str:
    """Write the text of the verification notebook.

    Args:
        plan (VerificationPlan): The plan; it is embedded as one ASCII string literal.
        file_name (str): The notebook's own file name, which it searches for.
        comments (tuple[str, ...]): Comment lines for one more code cell; none by default.

    Returns:
        str: The notebook JSON, pure ASCII; it finds its own file from the working folder
            upwards (`verify_notebook`).
    """
    title = plan.expected
    intro = _MarkdownCell(
        source=(
            f"# Verification of fit result {title}\n",
            "\n",
            (
                "Run all cells from the folder of this notebook or from any folder of its "
                "project. The cell checks the hash of every input file before the fit, re-runs "
                "the preparation and the fit, and fails unless the recomputed ResultDigest "
                "equals the expected one in the same platform class.\n"
            ),
        ),
    )
    code = _CodeCell(
        source=(
            "import os\n",
            "import sys\n",
            "\n",
            "_CWD = os.path.realpath(os.curdir)\n",
            "sys.path[:] = [p for p in sys.path if os.path.realpath(p or os.curdir) != _CWD]\n",
            "\n",
            "from pathlib import Path\n",
            "\n",
            "from spectrafit.report.verify import verify_notebook\n",
            "\n",
            f"PLAN = {plan.model_dump_json()!a}\n",
            "\n",
            f"outcome = verify_notebook(PLAN, {file_name!a}, Path.cwd())\n",
            'sys.stderr.write(outcome.message + "\\n")\n',
            "if outcome.exit_code:\n",
            "    sys.exit(outcome.exit_code)\n",
        ),
    )
    noted = (_CodeCell(source=tuple(f"{line}\n" for line in comments)),) if comments else ()
    notebook = _Notebook(cells=(intro, code, *noted))
    return json.dumps(json.loads(notebook.model_dump_json()), indent=1, ensure_ascii=True) + "\n"


def commit_first(content_id: str) -> str:
    """Say how to commit a prepared signal, which the step that made it does not do.

    Args:
        content_id (str): The signal.

    Returns:
        str: The command, and the call in Python.
    """
    return (
        f"commit it first: sf project commit --target {content_id}, or sf.commit with this target "
        "in Python; then repeat this call"
    )


def _committed(stored: ModelledResult, workspace: Workspace, ledger: RunLedger) -> Document:
    """Require a committed fit.

    The stored result and its one fitted signal must be in the store. A prepared fitted
    signal must also have a ``stored`` entry in the run ledger, which only `commit_result`
    writes after a fresh-process replay; a signal that was only put into the store is not
    committed. A signal committed again after a migration has that entry under its present id.
    A raw fitted signal cannot pass `commit_result` (it has no steps): the store is its trust
    root, unless the ledger flagged it as not stored when it was read.

    The result is looked up by its stored id, which a migration does not change, and
    the object found there must read as the result given.

    Args:
        stored (ModelledResult): The stored result, as the workspace reads it.
        workspace (Workspace): Holds the object store.
        ledger (RunLedger): The project's run ledger.

    Returns:
        Document: The fitted signal, read from the store.

    Raises:
        VerificationRefusedError: If there is no store, the result or its signal is not
            stored, the result has more than one parent, or the fitted signal has no
            ``stored`` ledger entry (or, raw, a ledger flag).
    """
    store = workspace.store
    if store is None:
        problem = "the workspace has no object store"
        raise VerificationRefusedError(problem, "open the project before closing the report")
    kept_under = stored_id(stored)
    if not store.contains(kept_under) or workspace.fetch(kept_under) != stored:
        problem = "the fit result is not stored, so it is not committed"
        raise VerificationRefusedError(problem, "commit the fit result before closing its report")
    if len(stored.parents) != 1:
        problem = "the fit result has more than one fitted signal"
        raise VerificationRefusedError(problem, "close the report of a fit of one signal")
    fitted = stored.parents[0]
    if not store.contains(fitted):
        problem = "the fitted signal is not stored, so it is not committed"
        raise VerificationRefusedError(problem, "commit the fitted signal before closing")
    signal = workspace.fetch(fitted)
    entries = ledger.entries()
    if isinstance(signal, RawSignal):
        if any(flag.content_id == fitted for entry in entries for flag in entry.flags):
            problem = "the fitted raw signal was not stored when it was read (run ledger flag)"
            raise VerificationRefusedError(problem, "read the file again and store the signal")
        return signal
    committed_as = {fitted, content_hash(signal)}
    if not any(entry.stored and entry.content_id in committed_as for entry in entries):
        problem = "the fit is committed, but the prepared signal it was fitted to is not"
        raise VerificationRefusedError(problem, commit_first(fitted))
    return signal


def _recorded_per_parent(
    conditions: tuple[Condition, ...], parents: tuple[str, ...]
) -> tuple[tuple[Condition, ...], ...]:
    """Give each parent the recorded conditions, so a rebuild keeps exactly those.

    A rebuild reproduces a stored result as it was recorded: the conditions its parents agreed
    on when it was made. Equal tuples agree on every condition, in their order.

    Args:
        conditions (tuple[Condition, ...]): The conditions of the stored result.
        parents (tuple[str, ...]): Its parents.

    Returns:
        tuple[tuple[Condition, ...], ...]: ``conditions`` once per parent.
    """
    return tuple(conditions for _ in parents)


def profiled_names(stored: ModelledResult) -> tuple[str, ...] | None:
    """Give the parameters a stored result holds profile-likelihood intervals of.

    Args:
        stored (ModelledResult): The stored result.

    Returns:
        tuple[str, ...] | None: Their qualified names, in the fit's order; None without a profile.
    """
    profile = next((u for u in stored.uncertainty if u.method == "t1_profile_likelihood"), None)
    if profile is None:
        return None
    left_out = {*NOT_VARIED, "not_estimated", "excluded"}
    return tuple(
        row.name
        for row in profile.parameters
        if not (isinstance(row.sigma, NoSigma) and row.sigma.reason in left_out)
    )


def _without_new_reason(rebuilt: ModelledResult, stored: ModelledResult) -> ModelledResult:
    """Take ``shifted_estimates`` out of a rebuilt result where the stored one lacks it.

    Args:
        rebuilt (ModelledResult): What this version makes of the fit.
        stored (ModelledResult): The stored result, which may lack the reason.

    Returns:
        ModelledResult: The rebuilt result, less the reason in each uncertainty result whose stored
            counterpart does not name it.
    """
    known = {u.method for u in stored.uncertainty if "shifted_estimates" in u.verdict.reasons}
    kept = tuple(
        u
        if u.method in known
        else u.model_copy(
            update={
                "verdict": Verdict.of(
                    (reason for reason in u.verdict.reasons if reason != "shifted_estimates"),
                    u.verdict.passed,
                )
            }
        )
        for u in rebuilt.uncertainty
    )
    return ModelledResult.model_validate(dict(rebuilt) | {"uncertainty": kept})


def _same_fit(result: FitResult, stored: ModelledResult, signal: Document) -> Digest:
    """Require that the fit result made the stored result from the fitted signal.

    The static subtraction is part of the fitted signal's lineage: the stored
    result's copy must be the signal's declaration (`check_subtraction_copy` raises
    `SubtractionMismatchError` otherwise), checked first so a disagreement is named as such, and
    the fit's data must carry it as every fit of the stored signal does.

    A result of an older schema version may hold no verdict on correlated residuals; it is compared
    without the one the fit makes now. It may not say that the estimates are shifted; it is
    compared without that reason. One that calls a tied parameter ``fixed`` is another result than
    the one this version makes and is refused.

    Args:
        result (FitResult): The fit the report shows.
        stored (ModelledResult): The stored result.
        signal (Document): The fitted signal from the store.

    Returns:
        Digest: ResultDigest of the result this version makes of the fit, the one a later run of
            the plan gives. It is the stored result's, or differs from it by the verdict alone.

    Raises:
        VerificationRefusedError: If the signal is not a signal, the rebuilt result is not the
            stored one, or the fit read other data.
    """
    same = "give the fit the stored result was made from, with the same model and settings"
    if not isinstance(signal, RawSignal | PreparedSignal):
        problem = "the fitted document is not a signal"
        raise VerificationRefusedError(problem, same)
    check_subtraction_copy(stored.static_subtraction, (signal,))
    units = {parameter.name: parameter.unit for parameter in stored.parameters}
    try:
        rebuilt = modelled_result(
            result,
            parents=stored.parents,
            operation=stored.operation,
            parent_conditions=_recorded_per_parent(stored.conditions, stored.parents),
            units=units,
        )
        profiled = profiled_names(stored)
        if profiled is not None:
            rebuilt = with_profile(rebuilt, result, profiled)
        data = fit_data_from_signal(signal)
    except SpectraFitError as error:
        problem = f"the fit result does not match the stored result: {error.problem}"
        raise VerificationRefusedError(problem, same) from error
    alike = _without_new_reason(
        rebuilt.model_copy(update={"residual_correlation": None})
        if stored.residual_correlation is None
        else rebuilt,
        stored,
    )
    if result_digest(alike) != result_digest(stored):
        problem = "the fit result is not the one the stored result was made from"
        raise VerificationRefusedError(problem, same)
    if data.model_dump_json() != result.request.data.model_dump_json():
        problem = "the fit result was not fitted on its stored signal"
        raise VerificationRefusedError(problem, "fit the stored signal again and commit it")
    return result_digest(rebuilt)


def _raw_roots(
    signal: Document, workspace: Workspace
) -> tuple[tuple[RawSignal, ...], tuple[RecipeStep, ...], tuple[StoredName, ...]]:
    """Walk the fitted signal back to its raw signals (`lineage_of`).

    Args:
        signal (Document): The fitted signal.
        workspace (Workspace): Resolves the lineage.

    Returns:
        tuple[tuple[RawSignal, ...], tuple[RecipeStep, ...], tuple[StoredName, ...]]: The raw
            signals by root position, the steps that make the fitted signal (none when a raw
            signal was fitted) and `VerificationPlan.names`.

    Raises:
        VerificationRefusedError: If the lineage is broken or a root is not a raw signal.
    """
    if isinstance(signal, RawSignal):
        return (signal,), (), names_of((signal,))
    found = lineage_of(signal, workspace)
    if isinstance(found, BrokenLineage):
        problem = f"the fitted signal cannot be rebuilt: {found.reason}"
        raise VerificationRefusedError(problem, "commit the fitted signal again")
    raws: list[RawSignal] = []
    for root in found.recipe.roots:
        raw = workspace.fetch(root.content_id)
        if not isinstance(raw, RawSignal):
            problem = "a root of the fitted signal is not a raw signal"
            raise VerificationRefusedError(problem, "commit the fitted signal again")
        raws.append(raw)
    between = [workspace.fetch(output) for output in found.step_outputs[:-1]]
    return tuple(raws), found.recipe.steps, names_of([*raws, *between, signal])


def _input_of(raw: RawSignal, sources: Sequence[ColumnsSource]) -> tuple[ColumnsSource, int]:
    """Find the given file that reads to a raw signal.

    A file is a candidate when its bytes have the hash the raw signal records; it is read
    with the path the raw signal records, so where the file lies now does not matter.

    Args:
        raw (RawSignal): The raw signal.
        sources (Sequence[ColumnsSource]): The given files.

    Returns:
        tuple[ColumnsSource, int]: The file, with the table its read resolved to
            (`resolve_table`, never ``"auto"``), and the raw signal's position among its
            signals.

    Raises:
        VerificationRefusedError: If no given file reads to the raw signal.
    """
    wanted = content_hash(raw)
    for source in sources:
        if not source.file.is_file() or file_sha256(source.file) != raw.source.sha256:
            continue
        data = source.file.read_bytes()
        try:
            read = read_columns(data, path=raw.source.path, options=source.options)
        except SpectraFitError:
            continue
        for position, signal in enumerate(read.signals):
            if content_hash(signal) == wanted:
                table = resolve_table(data, raw.source.path, source.options.table)
                options = source.options.model_copy(update={"table": table})
                return source.model_copy(update={"options": options}), position
    problem = f"no given file reads to the raw signal from {raw.source.path}"
    raise VerificationRefusedError(
        problem, "pass the data file and the options it was read with in sources"
    )


class _Found(BaseModel):
    """A raw signal with the given file that reads to it and where that file is.

    Attributes:
        raw (RawSignal): The raw signal.
        source (ColumnsSource): The file and its read options.
        position (int): The raw signal's position among the file's signals.
        located (Located): Where the file is, inside or outside the project.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    raw: RawSignal
    source: ColumnsSource
    position: int
    located: Located


def _located(
    raws: Sequence[RawSignal], sources: Sequence[ColumnsSource], project: ProjectRoot
) -> tuple[_Found, ...]:
    """Find and locate the file of every raw signal; nothing is copied.

    Args:
        raws (Sequence[RawSignal]): The raw signals by root position.
        sources (Sequence[ColumnsSource]): The given files.
        project (ProjectRoot): The project.

    Returns:
        tuple[_Found, ...]: One entry per raw signal, in root order.
    """
    found: list[_Found] = []
    for raw in raws:
        source, position = _input_of(raw, sources)
        found.append(
            _Found(raw=raw, source=source, position=position, located=project.locate(source.file))
        )
    return tuple(found)


def _real_folder(project: ProjectRoot, relative: PurePosixPath) -> None:
    """Require a project folder that is no symbolic link and stays inside the project.

    The check is `is_real_folder`; this wrapper turns its False into the refusal.
    `close_report` runs it before it copies, again right before it writes each file and
    again before it removes anything (`undo_created`).

    Args:
        project (ProjectRoot): The project.
        relative (PurePosixPath): The folder, relative to the project root.

    Raises:
        VerificationRefusedError: If a part is a symbolic link or the folder leaves the project.
    """
    if not is_real_folder(project, relative):
        problem = f"{relative.as_posix()} is or passes a symbolic link, or leaves the project"
        raise VerificationRefusedError(
            problem, "make it a real folder inside the project, or remove the link"
        )


def _copy_in(
    project: ProjectRoot, offer: CopyOffer, files: list[Path], folders: list[Path]
) -> InsideProject:
    """Accept a copy offer and note what this call created, so a refusal can remove it.

    Args:
        project (ProjectRoot): The project.
        offer (CopyOffer): The offer.
        files (list[Path]): Receives the copy if this call made it.
        folders (list[Path]): Receives every folder this call creates, outermost first.

    Returns:
        InsideProject: The copy.
    """
    target = project.root.joinpath(*PurePosixPath(offer.target).parts)
    missing = [
        folder
        for folder in reversed(target.parents)
        if folder.is_relative_to(project.root) and not folder.exists()
    ]
    existed = target.exists() or target.is_symlink()
    folders.extend(missing)
    copied = project.copy_into_project(offer)
    if not existed:
        files.append(target)
    return copied


def _inputs(
    found: Sequence[_Found],
    project: ProjectRoot,
    *,
    copy_outside: bool,
    files: list[Path],
    folders: list[Path],
) -> tuple[tuple[VerificationInput, ...], tuple[OutsideProject, ...]]:
    """Build the plan inputs, copying outside files in when the offer is accepted.

    Args:
        found (Sequence[_Found]): The located files by root position.
        project (ProjectRoot): The project.
        copy_outside (bool): Accept the copy offer of every outside file.
        files (list[Path]): Receives every copy this call made.
        folders (list[Path]): Receives every folder this call created.

    Returns:
        tuple[tuple[VerificationInput, ...], tuple[OutsideProject, ...]]: The plan inputs and
            the files that stay outside, each with its warning and copy offer.
    """
    inputs: list[VerificationInput] = []
    outside: list[OutsideProject] = []
    for entry in found:
        located = entry.located
        if isinstance(located, OutsideProject):
            if copy_outside:
                located = _copy_in(project, located.offer, files, folders)
            else:
                outside.append(located)
        inputs.append(
            VerificationInput(
                locator=_locator(located),
                source_path=entry.raw.source.path,
                sha256=located.sha256,
                options=entry.source.options,
                signal=entry.position,
                content_id=content_hash(entry.raw),
            )
        )
    return tuple(inputs), tuple(outside)


def _locator(located: Located) -> FileLocator:
    """Turn where a file was found into its locator, or refuse a path the plan cannot hold.

    Args:
        located (Located): What `ProjectRoot.locate` or the copy returned.

    Returns:
        FileLocator: As `locator_of`.

    Raises:
        VerificationRefusedError: If the project-relative path is not portable (for example
            it holds ``:`` or a Windows device name).
    """
    try:
        return locator_of(located)
    except ValidationError as error:
        problem = f"an input file has no portable path in the project: {describe(error)}"
        raise VerificationRefusedError(problem, _portable_remedy(located)) from error


def _portable_remedy(located: Located) -> str:
    """Say which part of a non-portable project path to rename, and how.

    Args:
        located (Located): The file whose locator was refused.

    Returns:
        str: For a name not in Unicode NFC, to normalise that part to NFC; for another bad
            part, to rename it to a portable name; the part is shown ASCII-escaped, so an
            NFD combining mark is visible.
    """
    if not isinstance(located, InsideProject):
        return "read the file from its absolute path again"
    for part in located.relative.split("/"):
        if unicodedata.normalize("NFC", part) != part:
            return f"normalise the name {part!a} to Unicode NFC (rename the file) and read it again"
        try:
            _check_path(part)
        except ValueError:
            return (
                f"rename {part!a} to a portable name (no ':' or backslash, no Windows device "
                "name such as CON, no trailing dot or space) and read it again"
            )
    return "rename the file to a portable name and read it again"


def _own_ledger(project: ProjectRoot, ledger: RunLedger) -> None:
    """Require the run ledger of this project, inside its ``.spectrafit`` folder.

    The ``.spectrafit`` folder must be a real folder (`_real_folder`): through a link, the
    ledger would be bound to wherever the link points, not to the project.

    Args:
        project (ProjectRoot): The project.
        ledger (RunLedger): The run ledger given to `close_report`.

    Raises:
        VerificationRefusedError: If ``.spectrafit`` is a symbolic link or the ledger resolves
            outside ``<root>/.spectrafit``.
    """
    _real_folder(project, PurePosixPath(".spectrafit"))
    own = (project.root / ".spectrafit").resolve()
    if not ledger.path.resolve().is_relative_to(own):
        problem = "the run ledger is not the ledger of this project"
        raise VerificationRefusedError(problem, "pass the run ledger in the project's .spectrafit")


def _run_fresh(path: Path, form: FileForm, timeout: float) -> str | None:
    """Run a written verification file in a fresh process.

    The code of a notebook goes in through standard input: it holds the annotation log, and one
    argument of a command has a length limit (128 KiB on Linux).

    Args:
        path (Path): The file.
        form (FileForm): Script, run as a file; notebook, its code cells run in its folder.
        timeout (float): Seconds the run may take.

    Returns:
        str | None: None when it verified, else the exit code and its last message line.
    """
    argv = [sys.executable, "-I", str(path) if form == "script" else "-"]
    code = ""
    if form == "notebook":
        notebook = _Notebook.model_validate_json(path.read_bytes())
        code = "".join(
            "".join(cell.source) for cell in notebook.cells if isinstance(cell, _CodeCell)
        )
    try:
        finished = subprocess.run(  # noqa: S603  our own interpreter on the file we just wrote
            argv,
            input=code.encode(),
            capture_output=True,
            timeout=timeout,
            check=False,
            cwd=path.parent,
        )
    except subprocess.TimeoutExpired:
        return f"it ran longer than {timeout:g} s"
    if finished.returncode == EXIT_VERIFIED:
        return None
    lines = finished.stderr.decode("utf-8", "replace").strip().splitlines()
    said = lines[-1] if lines else "no message"
    return f"exit code {finished.returncode}: {said}"


def _stem(name: str | None, stored: ModelledResult, forms: frozenset[FileForm]) -> str:
    """Check the file stem and the forms before anything is located, copied or written.

    Args:
        name (str | None): The stem asked for; None names the files after the stored result.
        stored (ModelledResult): The stored result.
        forms (frozenset[FileForm]): The forms asked for.

    Returns:
        str: The stem.

    Raises:
        VerificationRefusedError: If the stem is not a plain ASCII stem or no form is asked.
    """
    tail = stored_id(stored).removeprefix("sha256:")[:_NAME_TAIL]
    stem = f"verify-{tail}" if name is None else name
    if _NAME.fullmatch(stem) is None:
        problem = "the file name is not a plain stem"
        raise VerificationRefusedError(
            problem, "use ASCII letters, digits, '_' and '-', at most 64, without an extension"
        )
    if not forms:
        problem = "no file form was asked for"
        raise VerificationRefusedError(problem, "ask for the script, the notebook or both")
    return stem


def _file_names(forms: frozenset[FileForm], stem: str) -> tuple[str, ...]:
    """Name the file of every asked form, the script first.

    Args:
        forms (frozenset[FileForm]): The forms.
        stem (str): The checked file stem.

    Returns:
        tuple[str, ...]: ``<stem>.py`` and ``<stem>.ipynb``, as asked.
    """
    names = (f"{stem}.py",) if "script" in forms else ()
    return (*names, f"{stem}.ipynb") if "notebook" in forms else names


def _texts(plan: VerificationPlan, names: Sequence[str]) -> dict[str, str]:
    """Write the text of every named file.

    Args:
        plan (VerificationPlan): The plan.
        names (Sequence[str]): The file names from `_file_names`.

    Returns:
        dict[str, str]: Text by file name.
    """
    return {
        name: _script(plan) if _form_of(name) == "script" else _notebook(plan, name)
        for name in names
    }


def _with_log(
    plan: VerificationPlan, texts: dict[str, str], comments: tuple[str, ...]
) -> dict[str, str]:
    """End every file with the annotation log of the project.

    The lines hold printable ASCII only and stand after the code, so the file runs the same code.

    Args:
        plan (VerificationPlan): The plan the texts were written from.
        texts (dict[str, str]): Text by file name, from `_texts`.
        comments (tuple[str, ...]): The log as `log_comments` writes it.

    Returns:
        dict[str, str]: A script with the comment lines at its end, a notebook with one more code
            cell of them; the same texts for an empty log.
    """
    if not comments:
        return texts
    lines = "\n".join((*comments, ""))
    return {
        name: f"{text}\n{lines}" if _form_of(name) == "script" else _notebook(plan, name, comments)
        for name, text in texts.items()
    }


def _log_of(project: ProjectRoot) -> tuple[str, ...]:
    """Read the annotation log of a project as comment lines.

    Args:
        project (ProjectRoot): The project; no door can leave its log out.

    Returns:
        tuple[str, ...]: What `log_comments` gives; nothing for a project without annotations.
    """
    return log_comments(AnnotationLog(path=project.root / STATE_FOLDER / ANNOTATIONS_FILE))


def _form_of(file_name: str) -> FileForm:
    """Tell the form of a verification file from its name.

    Args:
        file_name (str): ``<stem>.py`` or ``<stem>.ipynb``.

    Returns:
        FileForm: Script or notebook.
    """
    return "script" if file_name.endswith(".py") else "notebook"


def _check_runs(paths: Sequence[Path], timeout: float) -> None:
    """Run every written file in a fresh process and require each to verify.

    Args:
        paths (Sequence[Path]): The written files.
        timeout (float): Seconds each run may take.

    Raises:
        VerificationRefusedError: If a file does not verify.
    """
    for path in paths:
        form = _form_of(path.name)
        failed = _run_fresh(path, form, timeout)
        if failed is not None:
            problem = f"the {form} did not verify in a fresh process ({failed})"
            raise VerificationRefusedError(
                problem, "the result does not replay; fit and commit it again"
            )


def _refuse_taken(folder: Path, names: Sequence[str]) -> None:
    """Refuse a name that is taken, before anything is copied or written.

    Args:
        folder (Path): The verification folder.
        names (Sequence[str]): The file names.

    Raises:
        VerificationRefusedError: If a file, or a link, already has one of the names.
    """
    taken = [name for name in names if (folder / name).exists() or (folder / name).is_symlink()]
    if taken:
        problem = f"{VERIFICATION_FOLDER}/{taken[0]} already exists"
        raise VerificationRefusedError(
            problem, "pass another name; a verification file is never overwritten"
        )


def _write_one(path: Path, data: bytes, files: list[Path]) -> None:
    """Write one new file; on failure remove it only if this call created it.

    A file that is at ``path`` before the write is never removed: `write_new_file` refuses it
    and it is someone else's. Whether the file existed is read just before the exclusive
    create, so a file that appears between that read and the create is the residual race.

    Args:
        path (Path): The new file.
        data (bytes): Its bytes.
        files (list[Path]): Receives ``path`` once it is written.

    Raises:
        VerificationRefusedError: If a file is already at ``path``.
    """
    existed = path.exists() or path.is_symlink()
    try:
        write_new_file(path, data)
    except FileExistsError as error:
        problem = f"{VERIFICATION_FOLDER}/{path.name} appeared while writing"
        raise VerificationRefusedError(
            problem, "pass another name; a verification file is never overwritten"
        ) from error
    except BaseException:
        if not existed:
            path.unlink(missing_ok=True)
        raise
    files.append(path)


def _write_verified(
    project: ProjectRoot,
    texts: dict[str, str],
    timeout: float,
    files: list[Path],
    folders: list[Path],
) -> tuple[WrittenFile, ...]:
    """Write the files, never over an existing one, and require each to verify.

    The verification folder is checked again (`_real_folder`) right before each file is
    written, so a folder swapped for a link after the first check is refused.

    Args:
        project (ProjectRoot): The project; the files go to its verification folder.
        texts (dict[str, str]): Text by file name.
        timeout (float): Seconds each fresh run may take.
        files (list[Path]): Receives every file this call wrote, also a partly written one.
        folders (list[Path]): Receives the folder if this call created it.

    Returns:
        tuple[WrittenFile, ...]: The written files, in the order of ``texts``.

    Raises:
        VerificationRefusedError: If the folder became a link, a file appeared under a name
            meanwhile, or a file does not verify; the caller removes what ``files`` and
            ``folders`` list.
    """  # noqa: DOC502  # raised by the helpers this function calls
    folder = project.root / VERIFICATION_FOLDER
    encoded = {file_name: text.encode("ascii") for file_name, text in texts.items()}
    if not folder.exists():
        folder.mkdir()
        folders.append(folder)
    written: list[Path] = []
    for file_name, data in encoded.items():
        _real_folder(project, PurePosixPath(VERIFICATION_FOLDER))
        path = folder / file_name
        _write_one(path, data, files)
        written.append(path)
    _check_runs(written, timeout)
    return tuple(
        WrittenFile(
            form=_form_of(path.name),
            relative=f"{VERIFICATION_FOLDER}/{path.name}",
            sha256=file_sha256(path),
        )
        for path in written
    )


class PlannedVerification(BaseModel):
    """The plan of a committed fit and what building it created (`build_verification_plan`).

    Attributes:
        plan (VerificationPlan): The plan.
        outside (tuple[OutsideProject, ...]): Input files that stay outside the project, each
            with the warning that was logged and the copy offer; empty when all are inside.
        copied (tuple[Path, ...]): Copies of outside files this call made (``copy_outside``).
        created (tuple[Path, ...]): Folders this call created for them, outermost first.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    plan: VerificationPlan
    outside: tuple[OutsideProject, ...]
    copied: tuple[Path, ...]
    created: tuple[Path, ...]


def build_verification_plan(  # noqa: PLR0913  # one keyword per input of the plan
    result: FitResult,
    stored: ModelledResult,
    *,
    project: ProjectRoot,
    workspace: Workspace,
    ledger: RunLedger,
    sources: Sequence[ColumnsSource],
    copy_outside: bool = False,
) -> PlannedVerification:
    """Build the `VerificationPlan` of a committed fit; nothing is written but accepted copies.

    The checks of `close_report` after its name checks, in its order: the run ledger is the
    project's, the fit is committed, the fit result is the stored one, then the lineage is
    walked to the raw signals and every given file is located. Every document is
    read from the object store, never from the session's memory. With
    ``copy_outside`` the copy folders are checked before anything is copied; a refusal while
    copying removes what this call created.

    Args:
        result (FitResult): The fit the report shows.
        stored (ModelledResult): Its stored result; it and its fitted signal must be stored.
        project (ProjectRoot): The project.
        workspace (Workspace): Resolves the stored documents and the lineage of the signal.
        ledger (RunLedger): The project's run ledger; the fitted signal's commit is read here.
        sources (Sequence[ColumnsSource]): The data files the raw signals were read from.
        copy_outside (bool): Accept the copy offer of every file outside the project.

    Returns:
        PlannedVerification: The plan, the outside files and what the copies created.

    Raises:
        VerificationRefusedError: If the run ledger is not the project's, the fit is not
            committed, the fit result is not the stored one, a raw signal has no given file,
            an input path is not portable, the lineage is broken, or a copy folder is a link
            or leaves the project.
    """  # noqa: DOC502  # raised by the helpers this function calls
    _own_ledger(project, ledger)
    kept = workspace.model_copy(update={"documents": {}})
    signal = _committed(stored, kept, ledger)
    expected = _same_fit(result, stored, signal)
    raws, steps, names = _raw_roots(signal, kept)
    found = _located(raws, sources, project)
    if copy_outside:
        for entry in found:
            if isinstance(entry.located, OutsideProject):
                _real_folder(project, PurePosixPath(entry.located.offer.target).parent)
    files: list[Path] = []
    folders: list[Path] = []
    try:
        inputs, outside = _inputs(
            found, project, copy_outside=copy_outside, files=files, folders=folders
        )
        plan = VerificationPlan(
            platform_class=platform_class(),
            epoch=NUMERICS_EPOCH,
            inputs=inputs,
            steps=steps,
            names=names,
            fitted=content_hash(signal),
            model=result.request.model,
            settings=result.request.settings,
            static_subtraction=stored.static_subtraction,
            parents=stored.parents,
            operation=stored.operation,
            profile=profiled_names(stored),
            units={parameter.name: parameter.unit for parameter in stored.parameters},
            conditions=stored.conditions,
            expected=expected,
        )
    except BaseException:
        undo_created(project, files, folders)
        raise
    return PlannedVerification(
        plan=plan, outside=outside, copied=tuple(files), created=tuple(folders)
    )


def verification_files(  # noqa: PLR0913  # one keyword per input of the plan
    result: FitResult,
    stored: ModelledResult,
    *,
    project: ProjectRoot,
    workspace: Workspace,
    ledger: RunLedger,
    sources: Sequence[ColumnsSource],
    forms: frozenset[FileForm] = frozenset({"script"}),
    name: str | None = None,
) -> tuple[tuple[str, bytes], ...]:
    """Plan the verification file(s) of a committed fit: names and bytes; nothing is written.

    The planning half of `close_report` without ``copy_outside``: the same name
    checks, the same plan and the same text, so a door that writes these bytes writes the file
    `close_report` writes. It starts no process; `check_verification_files` runs the written
    files.

    Args:
        result (FitResult): The fit the report shows.
        stored (ModelledResult): Its stored result; it and its fitted signal must be stored.
        project (ProjectRoot): The project.
        workspace (Workspace): Resolves the stored documents and the lineage of the signal.
        ledger (RunLedger): The project's run ledger; the fitted signal's commit is read here.
        sources (Sequence[ColumnsSource]): The data files the raw signals were read from.
        forms (frozenset[FileForm]): Which files to plan; the script by default.
        name (str | None): File stem; None names the files after the stored result.

    Returns:
        tuple[tuple[str, bytes], ...]: File name in ``verification`` and its bytes, the script
            first.

    Raises:
        VerificationRefusedError: For every refusal of `close_report` before it writes.
        LogError: If the annotation log of the project is damaged.
    """  # noqa: DOC502  # raised by the helpers this function calls
    names = _file_names(forms, _stem(name, stored, forms))
    _real_folder(project, PurePosixPath(VERIFICATION_FOLDER))
    _refuse_taken(project.root / VERIFICATION_FOLDER, names)
    comments = _log_of(project)
    planned = build_verification_plan(
        result, stored, project=project, workspace=workspace, ledger=ledger, sources=sources
    )
    texts = _with_log(planned.plan, _texts(planned.plan, names), comments)
    return tuple((file_name, text.encode("ascii")) for file_name, text in texts.items())


def check_verification_files(
    paths: Sequence[Path], timeout: float = REPLAY_TIMEOUT_SECONDS
) -> None:
    """Run written verification files in a fresh process each and require each to verify.

    Args:
        paths (Sequence[Path]): The written ``.py`` and ``.ipynb`` files.
        timeout (float): Seconds each run may take.

    Raises:
        VerificationRefusedError: If a file does not verify.
    """  # noqa: DOC502  # raised by the helper this function calls
    _check_runs(paths, timeout)


def noted_lines(path: Path) -> str:
    """Find the entries of the annotation log in a verification file that was just written.

    A notebook holds each comment line as a JSON text on a line of its own, its quotes escaped.

    Args:
        path (Path): The ``.py`` or ``.ipynb`` file.

    Returns:
        str: One comment line per entry; empty for a file of a project without annotations.
    """
    text = path.read_text(encoding="ascii")
    if _form_of(path.name) == "notebook":
        text = text.replace('\\"', '"')
    return "\n".join(line for line in text.split("\n") if COMMENT_PREFIX in line)


def close_report(  # noqa: PLR0913  # one keyword per input of the one close function
    result: FitResult,
    stored: ModelledResult,
    *,
    project: ProjectRoot,
    workspace: Workspace,
    ledger: RunLedger,
    sources: Sequence[ColumnsSource],
    forms: frozenset[FileForm] = frozenset({"script"}),
    name: str | None = None,
    copy_outside: bool = False,
    timeout: float = REPLAY_TIMEOUT_SECONDS,
) -> ClosedReport:
    """Close the report of a committed fit: write its verification file(s) and run them.

    The name, the forms and the folders are checked before anything is located, copied or
    written; a refusal after that removes every file and folder this call created.

    Args:
        result (FitResult): The fit the report shows.
        stored (ModelledResult): Its stored result; it and its fitted signal must be stored.
        project (ProjectRoot): The project; the files go to its ``verification`` folder.
        workspace (Workspace): Resolves the stored documents and the lineage of the signal.
        ledger (RunLedger): The project's run ledger; the fitted signal's commit is read here.
        sources (Sequence[ColumnsSource]): The data files the raw signals were read from.
        forms (frozenset[FileForm]): Which files to write; the script by default.
        name (str | None): File stem, ASCII letters, digits, ``_`` and ``-``; None names the
            files after the stored result's content id.
        copy_outside (bool): Accept the copy offer of every file outside the project, so the
            file references the copy inside; False keeps the absolute path and returns the
            offer.
        timeout (float): Seconds each fresh run may take.

    Returns:
        ClosedReport: The files, each verified in a fresh process, and the outside files.

    Raises:
        VerificationRefusedError: If the run ledger is not the project's, the fit is not
            committed, the fit result is not the stored one, a raw signal has no given file,
            an input path is not portable, the lineage is broken, a name is bad or taken, a
            folder is a link or leaves the project, or a written file does not verify (then
            no file of this call is left).
        LogError: If the annotation log of the project is damaged; nothing is copied then.
    """  # noqa: DOC502  # raised by the helpers this function calls
    names = _file_names(forms, _stem(name, stored, forms))
    folder = project.root / VERIFICATION_FOLDER
    _real_folder(project, PurePosixPath(VERIFICATION_FOLDER))
    _refuse_taken(folder, names)
    comments = _log_of(project)
    planned = build_verification_plan(
        result,
        stored,
        project=project,
        workspace=workspace,
        ledger=ledger,
        sources=sources,
        copy_outside=copy_outside,
    )
    files = list(planned.copied)
    folders = list(planned.created)
    try:
        texts = _with_log(planned.plan, _texts(planned.plan, names), comments)
        written = _write_verified(project, texts, timeout, files, folders)
    except BaseException:
        undo_created(project, files, folders)
        raise
    tell_of_notes("\n".join(comments))
    return ClosedReport(files=written, outside=planned.outside, expected=planned.plan.expected)
