"""The replay artefact of a frozen data set: manifest, hash catalog and step list.

`export_replay_artefact` writes three files into the replay folder, the folder the caller names for
them, and never over a file that is already there:

- ``data-manifest.toml``: the manifest of the external data, byte for byte;
- ``hash-catalog.jsonl``: size and SHA-256 of the raw files the step list reads, nothing else;
- ``step-list.json``: the `ReplayStepList` envelope (`spectrafit.project.step_list`).

For a project with annotations the caller passes its log, and ``annotations.jsonl`` is written with
them, byte for byte. No replay reads it, so an artefact without it replays the same.

A later version replays from these three and the data root: `load_step_list` reads the step list
strictly, `replay_frozen` reads each raw file hash-checked, lets the caller's `RootReader` turn the
bytes into a `RawSignal` and runs the steps. Nothing is read from an object store, so a MODEL bump
of a stored document type cannot close the way.

A recipe converts into a step list and back without loss (`step_list_of`, `recipe_of`).
The exporter writes only a step list whose roots re-read, from the raw files, to the
content ids the recipe names: a stored `RawSignal` that was edited before it was stored (a
commit trusts it) cannot replay from the artefact, so the exporter refuses it. The one
addition it replays is a condition known at read time (`with_conditions`): the raw
entry carries it and the root is read, then joined with it again.

The step list may also carry fit requests (`spectrafit.project.step_list`): the request is opaque
canonical JSON, its input a graph position. The project unit sits below the fit and model units, so
it cannot read a request; the fit unit passes a `FitRequestValidator` and a step list with fits is
refused without one. Fits are validated
and recorded, not executed: a replay runs the steps of the list, not its fits.

The step list also holds the expected answer and the SHA-256 of each
raw file, and `replay_frozen` returns a verdict (`ReplayVerdict`) by comparing the replay with it,
so the artefact, not the caller, says what its replay must give. The exporter writes a result only
if the replay at export makes, step by step, the documents the stored result holds
(`StoredResultMismatchError`). The comparison is by *values digest* (`values_digest`): SHA-256
over a format tag, the ``doc_type`` and the canonical JSON of the body without its lineage
(``parents``, ``operation``), so it moves with the values, not with the MODEL of a document
type nor with the bits of a zero's sign. `ReplayVerdict` lists the precedence:

- a digest format that is not this code's is ``epoch_differs``; no digest is comparable;
- each raw signal is compared by exact digest on every platform class, and a difference is
  ``differs``, at any core epoch;
- a changed core epoch is ``epoch_differs`` and never ``differs``;
- on the platform class of the export every step output is compared by exact digest: ``same`` or
  ``differs``;
- on another class the verdict is never ``same``: an intermediate output with another digest is
  listed as not compared, the final output is compared with the frozen body within the tolerance
  of `relative_offence`: ``same_within_tolerance`` with the worst ratio, or ``differs`` naming the
  first value beyond it. The tolerance has an absolute term scaled to the data for the numbers
  that can cross zero, chosen by the document type (`_absolute_scales`);
- a hash that fails (raw file, step list against catalog), a step list of another MODEL and an
  artefact without the expected answer are errors, not verdicts.

The project unit sits below the readers, so the reader is a function the caller passes in.
"""

import hashlib
import re
import tomllib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, model_validator

from spectrafit.errors import SchemaError, SpectraFitError, describe, shorten
from spectrafit.project.annotation_export import log_bytes, tell_of_notes
from spectrafit.project.annotations import AnnotationLog
from spectrafit.project.external_data import (
    ExternalDataError,
    ExternalFile,
    ExternalManifest,
    Sha256Hex,
    load_hash_catalog,
    read_verified,
)
from spectrafit.project.hashing import NUMERICS_EPOCH, content_hash
from spectrafit.project.identities import result_digest
from spectrafit.project.maps import SignalMap
from spectrafit.project.platform import platform_class, relative_offence, same_class
from spectrafit.project.recipe import (
    Binding,
    Lineage,
    NodeRef,
    Recipe,
    RecipeRoot,
    RecipeStep,
    RootRef,
    StepRef,
)
from spectrafit.project.replay import run_recipe_steps
from spectrafit.project.session import ANNOTATIONS_FILE
from spectrafit.project.step_list import (
    NAMES_REQUIRED_FROM,
    VALUES_DIGEST_FORMAT,
    ExpectedAnswer,
    FitEntry,
    RawEntry,
    ReplayStepList,
    StepBinding,
    StepEntry,
    StepNode,
    adopt_names,
    canonical_names,
    effective_names,
    materialise_names,
    require_stored_names,
)
from spectrafit.project.store import write_new_file
from spectrafit.project.tiers import (
    ConditionError,
    DerivedTable,
    ModelledResult,
    PreparedSignal,
    RawSignal,
    with_conditions,
)
from spectrafit.schema import (
    Document,
    SchemaVer,
    canonical_json,
    dump_body,
    dump_envelope,
    load_input,
)
from spectrafit.schema.canonical import normalised
from spectrafit.schema.human_files import require_toml_name
from spectrafit.schema.io import (
    MAX_OBJECT_BYTES,
    MAX_TOML_BYTES,
    checked_toml,
    read_capped,
    read_envelope,
)

MANIFEST_FILE: Final = "data-manifest.toml"
"""Name of the manifest of the external data in the replay folder."""
CATALOG_FILE: Final = "hash-catalog.jsonl"
"""Name of the hash catalog in the replay folder."""
STEP_LIST_FILE: Final = "step-list.json"
"""Name of the step list in the replay folder."""
_LINEAGE_FIELDS: Final = frozenset({"parents", "operation"})

_CONTENT_ID: Final = re.compile(r"sha256:[0-9a-f]{64}")
_FREEZE_NEXT: Final = (
    "do not export this result: a step or the reader is not deterministic, or the store was "
    "changed; replay it with sf.commit and report the step"
)
_NUMBERS_NEXT: Final = (
    "write the numbers of the step list as integers within plus or minus 2^53 - 1 "
    "or as floats below 2^53 or from 1e21 up"
)

type RootReader = Callable[[RawEntry, bytes], RawSignal]
"""Turns the verified bytes of a raw file into the `RawSignal` the entry stands for.

The caller supplies it because the project unit may not import the readers; it applies the
reader the entry names with the entry's options and source path and picks the entry's signal."""

type FitRequestValidator = Callable[[JsonValue], None]
"""Checks one fit request, as stored in a `FitEntry`; raises `ValueError` if it is invalid.

The fit unit supplies it because the project unit may not import the fit and model types; a
pydantic `ValidationError` is a `ValueError`, so validating the request with the fit unit's own
models is enough."""


class ReplayArtefactError(SpectraFitError):
    """The replay artefact cannot be built, read or replayed.

    A step list that loads may still name steps that do not run on its raw signals: that is this
    error too, with the error of the step as its cause.

    This class is the read and content side (exit 65); `ReplayArtefactWriteError` is the write
    side. The message is client-safe: it names file base names and relative data paths, never
    the data root, and no content id.
    """


class ReplayArtefactWriteError(SpectraFitError):
    """The replay artefact cannot be written into its folder.

    Raised when the replay folder is missing, a part already exists, or a part cannot be
    written. It sits beside `ReplayArtefactError`, not below it (a class is at most one level
    below its root); the command line exits with the I/O error code for it.
    """


class StepListVersionError(SpectraFitError):
    """The step list was written at another MODEL than this code reads.

    It is never migrated: a later version reaches a frozen data set by replaying it with the
    SpectraFit that wrote it. Not a `ReplayArtefactError`: the file is not damaged,
    it is of another version. A newer REVISION or ADDITION is a `ReplayArtefactError`.
    """


class StoredResultMismatchError(SpectraFitError):
    """The stored result does not reproduce from the raw files at export.

    Raised before any file is written: exporting it would pin an answer that the result held in
    the project never had. Not a `ReplayArtefactError`: nothing in the artefact is damaged.
    """


class DigestMismatch(BaseModel):
    """One part of the replay whose values digest is not the frozen one.

    Attributes:
        part (Literal['root', 'step', 'final']): A raw entry's signal, an intermediate step's
            output, or the last step's output.
        index (int): The raw entry (``root``) or the position of the step (``step``, ``final``).
        frozen (Sha256Hex): The digest in the expected answer.
        replayed (Sha256Hex): The digest of the replayed part.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    part: Literal["root", "step", "final"]
    index: int = Field(ge=0)
    frozen: Sha256Hex
    replayed: Sha256Hex


class CoreEpochChange(BaseModel):
    """The numerics epoch of the artefact is not this code's.

    Attributes:
        frozen (int): `NUMERICS_EPOCH` at the export.
        now (int): `NUMERICS_EPOCH` of this code.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    frozen: int
    now: int


class FormatChange(BaseModel):
    """The digest format of the artefact is not this code's.

    Attributes:
        frozen (str): The tag in the expected answer.
        now (str): `VALUES_DIGEST_FORMAT`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    frozen: str
    now: str


class CrossClassDetail(BaseModel):
    """Why the final output differs on another platform class.

    Attributes:
        frozen_class (str): The platform class of the export.
        now_class (str): The platform class of the replay.
        pointer (str): RFC 6901 pointer of the first value beyond the tolerance or of the first
            structural difference (``""`` for the whole document).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    frozen_class: str
    now_class: str
    pointer: str


class ReplaySame(BaseModel):
    """The replay gave the frozen answer, on the platform class of the export.

    Attributes:
        verdict (Literal['same']): The tag.
        documents (tuple[Document, ...]): The document each step made, in step order.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    verdict: Literal["same"]
    documents: tuple[Document, ...]


class ReplaySameWithinTolerance(BaseModel):
    """The replay gave the frozen answer within tolerance, on another platform class.

    Attributes:
        verdict (Literal['same_within_tolerance']): The tag.
        frozen_class (str): The platform class of the export.
        now_class (str): The platform class of the replay.
        worst_ratio (float): The largest ``|a - b| / (RTOL * max(|a|, |b|, scale))`` of the
            final output, at most 1; 0 if every number is equal. ``scale`` is the absolute term
            of `_absolute_scales`, 0 for most numbers.
        not_compared (tuple[int, ...]): The intermediate steps whose output differs from the
            frozen one, in step order; they are not compared on another class (only the final
            output is, by tolerance), so they are listed, not judged.
        documents (tuple[Document, ...]): The document each step made, in step order.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    verdict: Literal["same_within_tolerance"]
    frozen_class: str
    now_class: str
    worst_ratio: float = Field(ge=0)
    not_compared: tuple[int, ...] = ()
    documents: tuple[Document, ...]


class ReplayDiffers(BaseModel):
    """The replay disagrees with the frozen answer; returned, never raised.

    Attributes:
        verdict (Literal['differs']): The tag.
        mismatches (tuple[DigestMismatch, ...]): The parts that disagree, roots in index order,
            then the final output; at least one.
        cross_class (CrossClassDetail | None): Set if the final output differs on another
            platform class: the first value beyond the tolerance.
        not_compared (tuple[int, ...]): As on `ReplaySameWithinTolerance`; empty on the
            platform class of the export.
        documents (tuple[Document, ...]): The document each step made, in step order.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    verdict: Literal["differs"]
    mismatches: tuple[DigestMismatch, ...] = Field(min_length=1)
    cross_class: CrossClassDetail | None = None
    not_compared: tuple[int, ...] = ()
    documents: tuple[Document, ...]


class ReplayEpochDiffers(BaseModel):
    """The core epoch or the digest format changed, so the digests are not comparable evidence.

    Attributes:
        verdict (Literal['epoch_differs']): The tag.
        core (CoreEpochChange | None): Set if the core epoch changed.
        format (FormatChange | None): Set if the digest format changed.
        mismatches (tuple[DigestMismatch, ...]): The parts that disagree, for information only;
            empty if the format changed (the digests are of another definition) or nothing
            disagrees.
        documents (tuple[Document, ...]): The document each step made, in step order.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    verdict: Literal["epoch_differs"]
    core: CoreEpochChange | None = None
    format: FormatChange | None = None
    mismatches: tuple[DigestMismatch, ...]
    documents: tuple[Document, ...]

    @model_validator(mode="after")
    def _some_epoch_changed(self) -> Self:
        """Require at least one of the two changes.

        Returns:
            Self: The unchanged verdict.

        Raises:
            ValueError: If neither the core epoch nor the format changed.
        """
        if self.core is None and self.format is None:
            message = "an epoch verdict names a changed core epoch or digest format"
            raise ValueError(message)
        return self


type ReplayVerdict = Annotated[
    ReplaySame | ReplaySameWithinTolerance | ReplayDiffers | ReplayEpochDiffers,
    Field(discriminator="verdict"),
]
"""What `replay_frozen` returns; tell the cases apart by ``verdict``."""


class ReplayArtefactFiles(BaseModel):
    """The files an export wrote.

    Attributes:
        manifest (Path): The copy of the manifest of the external data.
        hash_catalog (Path): The hash catalog of the files the step list reads.
        step_list (Path): The step list.
        annotations (Path | None): The annotation log; None if none was given or it was empty.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    manifest: Path
    hash_catalog: Path
    step_list: Path
    annotations: Path | None = None


def _node_of(node: NodeRef) -> StepNode:
    if isinstance(node, RootRef):
        return StepNode(origin="raw", index=node.root)
    return StepNode(origin="step", index=node.step)


def _ref_of(node: StepNode) -> NodeRef:
    if node.origin == "raw":
        return RootRef(root=node.index)
    return StepRef(step=node.index)


def _entry_of(step: RecipeStep) -> StepEntry:
    """Turn a recipe step into a step entry, its name kept where it has one.

    Returns:
        StepEntry: The entry.
    """
    inputs = tuple(
        StepBinding(
            field=binding.field,
            many=binding.many,
            nodes=tuple(_node_of(node) for node in binding.nodes),
        )
        for binding in step.inputs
    )
    if step.name is None:
        return StepEntry(kind=step.kind, parameters=step.parameters, inputs=inputs)
    return StepEntry(kind=step.kind, parameters=step.parameters, inputs=inputs, name=step.name)


def step_list_of(
    recipe: Recipe,
    raw: Sequence[RawEntry],
    fits: Sequence[FitEntry] = (),
    expected: ExpectedAnswer | None = None,
    *,
    names_from: ReplayStepList | None = None,
) -> ReplayStepList:
    """Turn a recipe into a step list: roots become raw entries, nothing else changes.

    Args:
        recipe (Recipe): The recipe; its roots are in first-use order.
        raw (Sequence[RawEntry]): The raw entry of each root, in root order.
        fits (Sequence[FitEntry]): The fit requests to record; none by default. Their
            requests are not validated here, only their positions.
        expected (ExpectedAnswer | None): The expected answer to record; none by default (the
            list is then a draft that no replay accepts).
        names_from (ReplayStepList | None): The committed list whose names a rebuilt lineage
            takes, step by step of equal node digest (`adopt_names`); the step list is the one
            home of a name. None names the steps as a first writer.

    Returns:
        ReplayStepList: The same graph with raw entries for roots and the given fits;
            `recipe_of` undoes it and ignores the fits. A recipe step's name is kept, then a
            name of ``names_from`` is adopted, a name that only repeats a unique kind is
            dropped, and a step of a repeated kind still without a name gets the first
            ``kind_k`` neither list holds, stored once (`materialise_names`).

    Raises:
        ReplayArtefactError: If the entries differ in number from the roots, the graph does
            not make a valid step list (a root no step reads, a position that is not earlier,
            a fit that reads a position that does not exist, two steps of one name, two equal
            nodes), or ``names_from`` is given and a raw entry of either list has no file hash.
    """
    if len(raw) != len(recipe.roots):
        problem = f"the recipe has {len(recipe.roots)} roots but {len(raw)} raw entries are given"
        raise ReplayArtefactError(problem, "give one raw entry per root, in root order")
    try:
        steps = tuple(_entry_of(step) for step in recipe.steps)
        reserved: frozenset[str] = frozenset()
        if names_from is not None:
            steps = adopt_names(NUMERICS_EPOCH, tuple(raw), steps, names_from)
            reserved = frozenset(effective_names(names_from))
        steps = materialise_names(canonical_names(steps), reserved)
        if expected is None:
            return ReplayStepList(
                epoch=NUMERICS_EPOCH, raw=tuple(raw), steps=steps, fits=tuple(fits)
            )
        return ReplayStepList(
            epoch=NUMERICS_EPOCH, raw=tuple(raw), steps=steps, fits=tuple(fits), expected=expected
        )
    except ValidationError as error:
        problem = f"the recipe does not make a valid step list: {describe(error)}"
        raise ReplayArtefactError(
            problem, "rebuild the recipe from the result's lineage"
        ) from error
    except ValueError as error:  # a raw entry without a file hash, or an unwritable value
        problem = f"the names cannot be taken from the committed list: {error}"
        next_step = "export with raw entries that hold file hashes and writable parameters"
        raise ReplayArtefactError(problem, next_step) from error


def recipe_steps_of(step_list: ReplayStepList) -> tuple[RecipeStep, ...]:
    """Turn the steps of a step list into recipe steps.

    Args:
        step_list (ReplayStepList): The step list.

    Returns:
        tuple[RecipeStep, ...]: The same steps with recipe node references.
    """
    return tuple(
        RecipeStep(
            kind=step.kind,
            parameters=step.parameters,
            inputs=tuple(
                Binding(
                    field=binding.field,
                    many=binding.many,
                    nodes=tuple(_ref_of(node) for node in binding.nodes),
                )
                for binding in step.inputs
            ),
            name=step.name,
        )
        for step in step_list.steps
    )


def recipe_of(step_list: ReplayStepList, roots: Sequence[RecipeRoot]) -> Recipe:
    """Turn a step list back into a recipe once its raw entries have been read.

    A recipe holds preparation steps only, so the step list's fits are not part of the result.

    Args:
        step_list (ReplayStepList): The step list.
        roots (Sequence[RecipeRoot]): The root each raw entry reads to, in entry order.

    Returns:
        Recipe: The same graph with roots for raw entries; `step_list_of` undoes it.

    Raises:
        ReplayArtefactError: If the roots differ in number from the raw entries.
    """
    if len(roots) != len(step_list.raw):
        problem = f"the step list has {len(step_list.raw)} raw entries but {len(roots)} roots"
        raise ReplayArtefactError(problem, "pass the root each raw entry reads to, in order")
    return Recipe(roots=tuple(roots), steps=recipe_steps_of(step_list))


def _names_a_content_id(value: JsonValue) -> bool:
    """Tell whether a string or a key anywhere in the JSON holds a content id.

    Walks without recursion, so the depth of the input cannot exhaust the stack.

    Returns:
        bool: True if some string value or object key contains ``sha256:`` and 64 lowercase
            hex digits.
    """
    pending: list[JsonValue] = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            if _CONTENT_ID.search(item) is not None:
                return True
        elif isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, dict):
            if any(_CONTENT_ID.search(key) is not None for key in item):
                return True
            pending.extend(item.values())
    return False


def _envelope_refusal(cause: ValidationError) -> tuple[str, str]:
    """Say in the words of a step list what is wrong with its envelope.

    Args:
        cause (ValidationError): Why `read_envelope` refused it.

    Returns:
        tuple[str, str]: The problem and the next step; a missing or an unknown key comes before
            a value of the wrong type.
    """
    next_step = "write the step list again with the exporter"
    errors = cause.errors()
    found = {error["loc"][:1]: error for error in errors}
    keys = {"missing", "extra_forbidden", "model_type"}
    if any(error["type"] in keys and len(error["loc"]) <= 1 for error in errors):
        problem = "the step list is not an envelope of doc_type, schema_version and body"
    elif ("doc_type",) in found:
        given = found["doc_type",]["input"]
        problem = f"the doc_type {shorten(str(given))} is not a replay step list"
        next_step = "pass the step-list file of the replay artefact"
    elif ("schema_version",) in found:
        problem = "the step list version is not text"
    else:
        problem = "the step list body is not an object"
    return problem, next_step


def _require_readable_version(version: str) -> SchemaVer:
    """Check that a stored version is one this code reads: same MODEL, not newer.

    Returns:
        SchemaVer: The stored version.

    Raises:
        StepListVersionError: If the version is of another MODEL than this code's, older or
            newer; it is never migrated.
        ReplayArtefactError: If the version is malformed or newer than this code's REVISION or
            ADDITION.
    """
    try:
        stored = SchemaVer.parse(version)
    except SchemaError as error:
        problem = "the step list version is malformed"
        raise ReplayArtefactError(problem, "write the step list again") from error
    code = ReplayStepList.SCHEMA_VERSION
    if stored.model != code.model:
        problem = f"the step list is MODEL {stored.model}, this code reads MODEL {code.model}"
        raise StepListVersionError(problem, "replay it with the SpectraFit version that wrote it")
    if stored > code:
        problem = f"the step list version {stored} is newer than this code's {code}"
        raise ReplayArtefactError(problem, "update SpectraFit to read it")
    return stored


def _check_fits(step_list: ReplayStepList, fit_validator: FitRequestValidator | None) -> None:
    """Have the fit unit validate every request, once each, in order, and stop at the first bad one.

    Raises:
        ReplayArtefactError: If the list has fits and no validator is given, or the validator
            raises `ValueError` for a request.
    """
    if not step_list.fits:
        return
    if fit_validator is None:
        count = len(step_list.fits)
        noun = "request" if count == 1 else "requests"
        problem = f"the step list holds {count} fit {noun} and no fit validator was given"
        raise ReplayArtefactError(problem, "pass the fit unit's validator as fit_validator")
    for number, fit in enumerate(step_list.fits):
        try:
            fit_validator(fit.request)
        except ValueError as error:
            problem = f"fit {number} is refused by the fit unit: {describe(error)}"
            raise ReplayArtefactError(
                problem, "write the fit request again with the fit unit"
            ) from error


def load_step_list(
    raw: bytes, *, fit_validator: FitRequestValidator | None = None
) -> ReplayStepList:
    """Read a step list strictly, never through the object store's tolerant reader.

    Refused: bytes that are not JSON; a string or key that holds a content id or an operation
    digest (``sha256:`` and 64 hex digits); an envelope with other keys than ``doc_type``,
    ``schema_version`` and ``body``; another doc_type; another MODEL or a newer REVISION or
    ADDITION than this code's; a body with an unknown or missing field or a position that
    is not earlier. An empty stored ``fits`` list is refused, so absent is the one stored form of
    no fits, and so is a stored ``null`` for ``expected`` or a raw ``sha256``. An expected answer
    whose last step digest is not the values digest of its ``final_doc_type`` and ``final_body``
    is refused: its parts disagree. A list of 1-0-3 or newer that leaves a step of a repeated kind
    unnamed is refused; an older one is read with derived names. A content id inside a fit
    request is refused like any other. A step list with fits is refused without a validator (it
    fails closed), and so is a request the validator rejects with `ValueError`; the message
    names the fit's index. A step list of another MODEL than this code's is a
    `StepListVersionError`, never migrated.

    Args:
        raw (bytes): The step list file.
        fit_validator (FitRequestValidator | None): The fit unit's check of one request; called
            once per fit with the request as stored. Required if the list has fits.

    Returns:
        ReplayStepList: The validated step list.

    Raises:
        StepListVersionError: If the step list is of another MODEL than this code's.
        ReplayArtefactError: If the bytes are refused for one of the other reasons.
    """  # noqa: DOC502  # StepListVersionError by _require_readable_version
    try:
        envelope = read_envelope(raw)
    except SchemaError as error:
        if isinstance(error.__cause__, ValidationError):
            problem, next_step = _envelope_refusal(error.__cause__)
            raise ReplayArtefactError(problem, next_step) from error
        problem = f"the step list is not valid JSON: {error.problem}"
        raise ReplayArtefactError(problem, "write the step list again") from error
    doc_type, version, body = envelope.doc_type, envelope.schema_version, envelope.body
    if _names_a_content_id([doc_type, version, body]):
        problem = "the step list names a content id or an operation digest"
        raise ReplayArtefactError(problem, "a step list names inputs by position only")
    if doc_type != ReplayStepList.DOC_TYPE:
        problem = f"the doc_type {shorten(doc_type)} is not a replay step list"
        raise ReplayArtefactError(problem, "pass the step-list file of the replay artefact")
    stored_version = _require_readable_version(version)
    if body.get("fits") == []:
        problem = (
            "the step list stores an empty fits list; absent is the one stored form of no fits"
        )
        raise ReplayArtefactError(problem, "write the step list again with the exporter")
    try:
        step_list = load_input(ReplayStepList, body)
    except SchemaError as error:
        problem = f"the step list is invalid: {error.problem}"
        raise ReplayArtefactError(problem, "write the step list again with the exporter") from error
    if stored_version >= NAMES_REQUIRED_FROM:
        try:
            require_stored_names(step_list)
        except ValueError as error:
            problem = f"the step list is invalid: {error}"
            next_step = "write the step list again with the exporter"
            raise ReplayArtefactError(problem, next_step) from error
    _check_final_digest(step_list)
    _check_fits(step_list, fit_validator)
    return step_list


def _check_final_digest(step_list: ReplayStepList) -> None:
    """Require the final digest of the expected answer to be the digest of its stored body.

    Only for the digest format this code writes: a digest of another definition cannot be
    recomputed here, and the replay then answers ``epoch_differs`` for the format.

    Raises:
        ReplayArtefactError: If the list has an expected answer whose parts disagree.
    """
    expected = step_list.expected
    if expected is None or expected.digest_format != VALUES_DIGEST_FORMAT:
        return
    if body_digest(expected.final_doc_type, expected.final_body) != expected.steps[-1]:
        problem = "the expected answer's final digest is not the digest of its final body"
        raise ReplayArtefactError(problem, "write the step list again with the exporter")


def _catalog_entry(entry: RawEntry, catalog: Mapping[str, ExternalFile]) -> ExternalFile:
    found = catalog.get(entry.file)
    if found is None:
        problem = f"the hash catalog does not list the raw file {entry.file}"
        raise ReplayArtefactError(
            problem, "add the size and SHA-256 of the original file to the catalog"
        )
    return found


def _stripped(document: Document) -> dict[str, JsonValue]:
    """Return the body of a document without the fields that hold its lineage.

    Returns:
        dict[str, JsonValue]: `dump_body` without ``parents`` and ``operation``.
    """
    return {key: value for key, value in dump_body(document).items() if key not in _LINEAGE_FIELDS}


def body_digest(doc_type: str, body: JsonValue) -> str:
    """Return the values digest of a stripped body.

    The preimage is `VALUES_DIGEST_FORMAT`, a newline, the ``doc_type``, a newline and the RFC 8785
    canonical JSON of the body, so the digest is of the parsed values: the order of keys and the
    spelling of a number (``1.0``, ``1``, ``1e0``) do not change it.

    Args:
        doc_type (str): The ``doc_type`` of the document.
        body (JsonValue): The body without ``parents`` and ``operation``.

    Returns:
        str: SHA-256 as 64 lowercase hex digits.
    """
    preimage = (
        VALUES_DIGEST_FORMAT.encode() + b"\n" + doc_type.encode() + b"\n" + canonical_json(body)
    )
    return hashlib.sha256(preimage).hexdigest()


def values_digest(document: Document) -> str:
    """Return the values digest of a document: its numbers, not its lineage.

    It leaves out ``parents`` and ``operation``, the fields that hold content ids, so it does not
    move when the MODEL of an upstream document type bumps and the numbers stay.

    Args:
        document (Document): Any document of the replay.

    Returns:
        str: SHA-256 as 64 lowercase hex digits (see `body_digest`).
    """
    return body_digest(document.DOC_TYPE, _stripped(document))


def _normalised(document: Document) -> dict[str, JsonValue]:
    """Return the stripped body as canonical JSON reads it back (``1.0`` is then ``1``).

    Returns:
        dict[str, JsonValue]: The body as a stored expected answer holds it.

    Raises:
        ReplayArtefactError: If the body is not a JSON object (a defect of the document type).
    """
    value = normalised(_stripped(document))
    if not isinstance(value, dict):
        problem = "a document body is not an object"
        raise ReplayArtefactError(problem, "report this as a defect of the document type")
    return value


def _read_root(
    entry: RawEntry, catalog: Mapping[str, ExternalFile], data_root: Path, reader: RootReader
) -> RawSignal:
    found = _catalog_entry(entry, catalog)
    if entry.sha256 is not None and entry.sha256 != found.sha256:
        problem = f"the step list's hash of {entry.file} is not the hash catalog's"
        raise ReplayArtefactError(
            problem,
            "take the step list and the catalog from an unchanged copy, or export them again",
        )
    signal = reader(entry, read_verified(data_root, found))
    if not entry.conditions:
        return signal
    try:
        return with_conditions(signal, entry.conditions)
    except ConditionError as error:
        problem = "the conditions of a raw entry cannot join the signal of its file"
        raise ReplayArtefactError(
            problem, "take the step list from an unchanged copy, or export it again"
        ) from error


def _run_steps(
    step_list: ReplayStepList, roots: Sequence[RawSignal]
) -> tuple[tuple[str, Document], ...]:
    """Run the steps of a step list on its roots, and refuse the list if one does not run.

    `load_step_list` checks the graph of a list, not the kinds and parameters of its steps, so
    they fail here. Four errors come from what the list asks for: the `SpectraFitError` of a step
    or of an unknown kind, the `ValidationError` of a parameter or of an output that is not
    finite, the `OverflowError` of a parameter near the end of the floats, and the `MemoryError`
    of a grid whose own cap allows it. The refusal names the class of the cause only, since its
    text may hold a value or a content id. Any other builtin error is a defect of the code and
    passes unchanged.

    Args:
        step_list (ReplayStepList): The loaded step list.
        roots (Sequence[RawSignal]): The signal of each raw entry, in order.

    Returns:
        tuple[tuple[str, Document], ...]: Content id and document of what each step made.

    Raises:
        ReplayArtefactError: If a step does not run.
    """
    named = [(content_hash(root), root) for root in roots]
    try:
        return run_recipe_steps(recipe_steps_of(step_list), named)
    except MemoryError as error:
        problem = "a step of the step list needs more memory than there is"
        next_step = (
            "take the step list from an unchanged copy, or replay it on a machine with more memory"
        )
        raise ReplayArtefactError(problem, next_step) from error
    except (SpectraFitError, ValidationError, OverflowError) as error:
        cause = type(error).__name__
        problem = f"a step of the step list does not run on the raw signals ({cause})"
        next_step = (
            "take the step list from an unchanged copy, and check that the packages its steps come "
            "from are installed"
        )
        raise ReplayArtefactError(problem, next_step) from error


def _replay(
    step_list: ReplayStepList,
    catalog: Mapping[str, ExternalFile],
    data_root: Path,
    reader: RootReader,
    fit_validator: FitRequestValidator | None,
) -> tuple[tuple[RawSignal, ...], tuple[Document, ...]]:
    """Read the roots and run the steps, with no object store and no `Stored` reader.

    Every raw file is read in place and hash-checked against the catalog (and against the step
    list's own hash of it, where the entry has one); the reader makes the roots; the steps run on
    them in order. The fits of the list are validated first, before any file is read, and then
    only recorded: a replay runs the steps of the list, not its fits. Nothing is compared:
    `replay_frozen` returns the verdict.

    Returns:
        tuple[tuple[RawSignal, ...], tuple[Document, ...]]: The roots, and the document each step
            made.

    Raises:
        ReplayArtefactError: If the list has fits and no validator is given, a request is
            refused, a raw file is not in the catalog, the step list's hash of a file is not
            the catalog's, the conditions of an entry cannot join its signal, or a step does not
            run.
    """  # noqa: DOC502  # ExternalDataError and ExternalHashMismatchError by read_verified
    _check_fits(step_list, fit_validator)
    roots = tuple(_read_root(entry, catalog, data_root, reader) for entry in step_list.raw)
    return roots, tuple(document for _, document in _run_steps(step_list, roots))


def _manifest_bytes(path: Path) -> bytes:
    """Read a manifest of external data and check the same bytes parse as one.

    Returns:
        bytes: The file's bytes, exactly as validated.

    Raises:
        HumanFileFormatError: If the file is named ``.yaml``, ``.yml`` or ``.json``;
            it is not read.
        ExternalDataError: If the file cannot be read or is not a valid manifest.
    """  # noqa: DOC502  # HumanFileFormatError by require_toml_name
    require_toml_name(path)
    try:
        data = read_capped(path, MAX_TOML_BYTES)
        ExternalManifest.model_validate(tomllib.loads(checked_toml(data.decode("utf-8"))))
    except (OSError, ValueError, RecursionError):
        problem = f"{path.name} cannot be read as a data manifest"
        raise ExternalDataError(
            problem,
            "check the file against the ExternalManifest model; it is TOML with schema, "
            "schema_version, root_env, root_default and [[source]] tables",
        ) from None
    return data


def _require_expected(step_list: ReplayStepList) -> ExpectedAnswer:
    """Return the expected answer, and require every raw entry to carry its file's hash.

    Raises:
        ReplayArtefactError: If the list has no expected answer or an entry has no hash, as in one
            of an older schema version.
    """
    expected = step_list.expected
    if expected is None:
        problem = "the step list holds no expected answer; it has an older schema version"
        raise ReplayArtefactError(problem, "export the replay artefact again")
    for number, entry in enumerate(step_list.raw):
        if entry.sha256 is None:
            problem = f"raw entry {number} has no sha256, so the step list holds no expected answer"
            raise ReplayArtefactError(problem, "export the replay artefact again")
    return expected


def _root_mismatches(
    expected: ExpectedAnswer, roots: Sequence[RawSignal]
) -> tuple[DigestMismatch, ...]:
    found: list[DigestMismatch] = []
    for number, frozen in enumerate(expected.roots):
        replayed = values_digest(roots[number])
        if frozen != replayed:
            found.append(
                DigestMismatch(part="root", index=number, frozen=frozen, replayed=replayed)
            )
    return tuple(found)


def _pairs(
    pointer: str, frozen: JsonValue, replayed: JsonValue
) -> list[tuple[str, JsonValue, JsonValue]] | None:
    """Pair the children of two containers, in document order.

    Returns:
        list[tuple[str, JsonValue, JsonValue]] | None: Pointer and the two children of each
            child, or None if the two are not containers of the same shape (other keys, other
            length, an object against a list or a leaf).
    """
    if isinstance(frozen, dict) and isinstance(replayed, dict):
        if frozen.keys() != replayed.keys():
            return None
        return [
            (f"{pointer}/{key.replace('~', '~0').replace('/', '~1')}", frozen[key], replayed[key])
            for key in sorted(frozen)
        ]
    if isinstance(frozen, list) and isinstance(replayed, list):
        if len(frozen) != len(replayed):
            return None
        return [
            (f"{pointer}/{number}", frozen[number], replayed[number])
            for number in range(len(frozen))
        ]
    return None


def _number_ratio(frozen: float, replayed: float, scale: float = 0.0) -> float | None:
    """Return the offence of two numbers in units of the bound if it is at most 1, else None.

    The one tolerance of the project (`relative_offence`): relative to the larger magnitude. With
    no scale there is no absolute term, so a number that should be zero but is not fails, and
    the integers below 1e12 are exact under it.
    """
    offence = relative_offence(float(frozen), float(replayed), scale)
    return offence if offence <= 1.0 else None


def _largest(numbers: JsonValue, left_out: JsonValue = None) -> float:
    """Return the largest magnitude in a stored array.

    Args:
        numbers (JsonValue): The array; anything else has no size.
        left_out (JsonValue): Positions that do not count, such as the masked points, whose
            values are kept but may be spikes.

    Returns:
        float: The magnitude; 0 for an array without a number.
    """
    if not isinstance(numbers, list):
        return 0.0
    positions = left_out if isinstance(left_out, list) else []
    skipped = {position for position in positions if isinstance(position, int)}
    kept = [
        abs(float(number))
        for position, number in enumerate(numbers)
        if isinstance(number, int | float) and position not in skipped
    ]
    return max(kept, default=0.0)


def _estimate_scales(body: Mapping[str, JsonValue], field: str) -> dict[str, float]:
    """Scale each value of a list of estimates by its own standard uncertainty.

    Args:
        body (Mapping[str, JsonValue]): The frozen body.
        field (str): The list whose entries hold ``value`` and maybe ``sigma``.

    Returns:
        dict[str, float]: The uncertainty by the pointer of the value; none where it has none.
    """
    entries = body.get(field)
    scales: dict[str, float] = {}
    for number, entry in enumerate(entries if isinstance(entries, list) else []):
        sigma = entry.get("sigma") if isinstance(entry, dict) else None
        if isinstance(sigma, int | float):
            scales[f"/{field}/{number}/value"] = float(sigma)
    return scales


def _map_scales(body: Mapping[str, JsonValue]) -> dict[str, float]:
    """Scale the axis of a map and each of its rows like the arrays of a signal.

    Args:
        body (Mapping[str, JsonValue]): The frozen body.

    Returns:
        dict[str, float]: The largest unmasked magnitude by the pointer of the axis or the row.
    """
    rows, masked = body.get("values"), body.get("masked")
    left_out = masked if isinstance(masked, list) else []
    scales = {"/axis": _largest(body.get("axis"))}
    for pixel, row in enumerate(rows if isinstance(rows, list) else []):
        skipped = left_out[pixel] if pixel < len(left_out) else None
        scales[f"/values/{pixel}"] = _largest(row, skipped)
    return scales


def _absolute_scales(doc_type: str, body: JsonValue) -> dict[str, float]:
    """Give the absolute term of a document type, scaled to the frozen data.

    A signal: a point of ``axis`` or ``values`` may move by `RTOL` times the largest point of
    its own array, masked points left out, since a difference or a subtracted baseline crosses
    zero where the array does not; in a map each row is such an array. A fit result or a table: a
    value may move by `RTOL` times its own standard uncertainty, since other entries have other
    units. Everything else stays relative: an uncertainty is positive, and a count or an index is
    exact.

    Args:
        doc_type (str): The type of the final output; a type without a rule has no absolute term.
        body (JsonValue): The frozen body.

    Returns:
        dict[str, float]: The scale by the pointer of a number, or of the array that holds it.
    """
    if not isinstance(body, dict):
        return {}
    match doc_type:
        case PreparedSignal.DOC_TYPE:
            return {
                "/axis": _largest(body.get("axis")),
                "/values": _largest(body.get("values"), body.get("masked")),
            }
        case SignalMap.DOC_TYPE:
            return _map_scales(body)
        case ModelledResult.DOC_TYPE:
            return _estimate_scales(body, "parameters")
        case DerivedTable.DOC_TYPE:
            return _estimate_scales(body, "rows")
        case _:
            return {}


def _leaf_ratio(frozen: JsonValue, replayed: JsonValue, scale: float = 0.0) -> float | None:
    """Compare two leaves: exact unless both are numbers, which are compared within the bound.

    Args:
        frozen (JsonValue): The frozen leaf.
        replayed (JsonValue): The replayed leaf.
        scale (float): The absolute term of `relative_offence`; 0 for none.

    Returns:
        float | None: 0 for an exact match, the ratio to the bound for numbers within it, None
            for a difference. A boolean matches only a boolean, text only equal text, null only
            null.
    """
    if isinstance(frozen, bool) or isinstance(replayed, bool):
        return 0.0 if type(frozen) is type(replayed) and frozen == replayed else None
    if isinstance(frozen, int | float) and isinstance(replayed, int | float):
        return _number_ratio(frozen, replayed, scale)
    return 0.0 if type(frozen) is type(replayed) and frozen == replayed else None


class _Walk(BaseModel):
    """Outcome of the tolerance walk.

    Attributes:
        worst (float): The largest ratio to the bound seen before the walk ended.
        failed_at (str | None): RFC 6901 pointer of the first failure; None if none failed.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    worst: float
    failed_at: str | None


def _within_tolerance(frozen: JsonValue, replayed: JsonValue, doc_type: str = "") -> _Walk:
    """Walk two bodies in parallel, without recursion, and stop at the first failure.

    Args:
        frozen (JsonValue): The frozen body.
        replayed (JsonValue): The replayed body.
        doc_type (str): The type of both, which decides the absolute term (`_absolute_scales`).

    Returns:
        _Walk: The largest ratio to the bound seen and the pointer of the first value or
            structure that fails (None if none does).
    """
    worst = 0.0
    scales = _absolute_scales(doc_type, frozen)
    pending: list[tuple[str, JsonValue, JsonValue]] = [("", frozen, replayed)]
    while pending:
        pointer, a, b = pending.pop()
        if isinstance(a, dict | list):
            pairs = _pairs(pointer, a, b)
            if pairs is None:
                return _Walk(worst=worst, failed_at=pointer)
            pending.extend(reversed(pairs))
            continue
        scale = scales.get(pointer, scales.get(pointer.rpartition("/")[0], 0.0))
        ratio = _leaf_ratio(a, b, scale)
        if ratio is None:
            return _Walk(worst=worst, failed_at=pointer)
        worst = max(worst, ratio)
    return _Walk(worst=worst, failed_at=None)


def same_values(stored: Document, made: Document) -> bool:
    """Tell whether two documents hold the same numbers, by the rule a replay uses.

    Lineage is left out. Numbers agree within the bound across platform classes
    (`relative_offence`, with the absolute terms of `_absolute_scales`), since a stored document
    does not say on which class it was made; all else is equal.

    Args:
        stored (Document): The stored document.
        made (Document): The document of the same type made again.

    Returns:
        bool: True when nothing differs beyond the bound.
    """
    walk = _within_tolerance(_normalised(stored), _normalised(made), stored.DOC_TYPE)
    return walk.failed_at is None


class _Final(BaseModel):
    """How the final output compares with the frozen one.

    Attributes:
        mismatch (DigestMismatch | None): The disagreement; None if the answer holds.
        cross_class (CrossClassDetail | None): Why it differs, on another platform class.
        worst_ratio (float): The largest ratio to the bound; 0 on the export's class.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    mismatch: DigestMismatch | None
    cross_class: CrossClassDetail | None
    worst_ratio: float


def _compare_final(
    step_list: ReplayStepList, expected: ExpectedAnswer, document: Document, now_class: str
) -> _Final:
    """Compare the last output with the frozen one: by digest on the same class, else by tolerance.

    Returns:
        _Final: The comparison; on the export's class there is no tolerance.
    """
    body = _normalised(document)
    replayed = body_digest(document.DOC_TYPE, body)
    frozen = expected.steps[-1]
    if replayed == frozen:
        return _Final(mismatch=None, cross_class=None, worst_ratio=0.0)
    mismatch = DigestMismatch(
        part="final", index=len(step_list.steps) - 1, frozen=frozen, replayed=replayed
    )
    if expected.platform_class == now_class:
        return _Final(mismatch=mismatch, cross_class=None, worst_ratio=0.0)
    if expected.final_doc_type == document.DOC_TYPE:
        walk = _within_tolerance(expected.final_body, body, document.DOC_TYPE)
    else:
        walk = _Walk(worst=0.0, failed_at="")
    if walk.failed_at is None:
        return _Final(mismatch=None, cross_class=None, worst_ratio=walk.worst)
    detail = CrossClassDetail(
        frozen_class=expected.platform_class, now_class=now_class, pointer=walk.failed_at
    )
    return _Final(mismatch=mismatch, cross_class=detail, worst_ratio=walk.worst)


class _Steps(BaseModel):
    """How the step outputs compare with the frozen ones.

    Attributes:
        mismatches (tuple[DigestMismatch, ...]): The steps that disagree, in step order, the
            last output as ``final``; on another platform class only a final output beyond the
            tolerance.
        not_compared (tuple[int, ...]): Intermediate steps with another digest on another class.
        cross_class (CrossClassDetail | None): Why the final output differs on another class.
        worst_ratio (float): The final output's largest ratio to the bound.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    mismatches: tuple[DigestMismatch, ...]
    not_compared: tuple[int, ...]
    cross_class: CrossClassDetail | None
    worst_ratio: float


def _compare_steps(
    step_list: ReplayStepList,
    expected: ExpectedAnswer,
    documents: tuple[Document, ...],
    now_class: str,
) -> _Steps:
    """Compare every step output: by digest on the export's class, the last by tolerance elsewhere.

    An intermediate output with another digest on another class is not compared, only listed:
    its numbers are not stored, and the last output holds what the result is.

    Returns:
        _Steps: The disagreements, the steps not compared and the final output's detail.
    """
    same_class = expected.platform_class == now_class
    mismatches: list[DigestMismatch] = []
    not_compared: list[int] = []
    for number, document in enumerate(documents[:-1]):
        replayed = values_digest(document)
        frozen = expected.steps[number]
        if replayed == frozen:
            continue
        if same_class:
            mismatches.append(
                DigestMismatch(part="step", index=number, frozen=frozen, replayed=replayed)
            )
        else:
            not_compared.append(number)
    final = _compare_final(step_list, expected, documents[-1], now_class)
    if final.mismatch is not None:
        mismatches.append(final.mismatch)
    return _Steps(
        mismatches=tuple(mismatches),
        not_compared=tuple(not_compared),
        cross_class=final.cross_class,
        worst_ratio=final.worst_ratio,
    )


def _root_differs(
    core: CoreEpochChange | None,
    roots: tuple[DigestMismatch, ...],
    steps: _Steps,
    documents: tuple[Document, ...],
) -> ReplayDiffers:
    """Make the verdict of a root that disagrees; the steps are information unless the epoch moved.

    Returns:
        ReplayDiffers: The roots, and with an unchanged core epoch the steps after them.
    """
    if core is not None:
        return ReplayDiffers(verdict="differs", mismatches=roots, documents=documents)
    return ReplayDiffers(
        verdict="differs",
        mismatches=(*roots, *steps.mismatches),
        cross_class=steps.cross_class,
        not_compared=steps.not_compared,
        documents=documents,
    )


def _settled(
    expected: ExpectedAnswer, now_class: str, steps: _Steps, documents: tuple[Document, ...]
) -> ReplayVerdict:
    """Make the verdict once the format, the roots and the epoch are fine.

    Returns:
        ReplayVerdict: ``differs`` for any disagreeing step, else ``same`` on the export's class
            and ``same_within_tolerance`` on another, never ``same``.
    """
    if steps.mismatches:
        return ReplayDiffers(
            verdict="differs",
            mismatches=steps.mismatches,
            cross_class=steps.cross_class,
            not_compared=steps.not_compared,
            documents=documents,
        )
    if expected.platform_class == now_class:
        return ReplaySame(verdict="same", documents=documents)
    return ReplaySameWithinTolerance(
        verdict="same_within_tolerance",
        frozen_class=expected.platform_class,
        now_class=now_class,
        worst_ratio=steps.worst_ratio,
        not_compared=steps.not_compared,
        documents=documents,
    )


def _verdict(
    step_list: ReplayStepList,
    expected: ExpectedAnswer,
    roots: Sequence[RawSignal],
    documents: tuple[Document, ...],
) -> ReplayVerdict:
    """Compare a replay with the expected answer; the order is the verdict's definition.

    1. A digest format that is not this code's: ``epoch_differs`` (and the core epoch if it
       changed too); no digest is comparable.
    2. A root that disagrees, by exact digest on every class and at any core epoch: ``differs``;
       the steps follow as information while the core epoch is unchanged.
    3. A changed core epoch: ``epoch_differs``, the step disagreements as information.
    4. On the export's class any step that disagrees is ``differs``, else ``same``. A class stored
       before the key had a version counts by the facts it names (`same_class`).
    5. On another class an intermediate step with another digest is listed as not compared, the
       final output is compared within the tolerance: ``same_within_tolerance`` (never
       ``same``, also when every digest is equal) or ``differs`` naming the first value.

    Returns:
        ReplayVerdict: The verdict.
    """
    core = (
        CoreEpochChange(frozen=step_list.epoch, now=NUMERICS_EPOCH)
        if step_list.epoch != NUMERICS_EPOCH
        else None
    )
    if expected.digest_format != VALUES_DIGEST_FORMAT:
        change = FormatChange(frozen=expected.digest_format, now=VALUES_DIGEST_FORMAT)
        return ReplayEpochDiffers(
            verdict="epoch_differs", core=core, format=change, mismatches=(), documents=documents
        )
    here = platform_class()
    now_class = expected.platform_class if same_class(expected.platform_class, here) else here
    steps = _compare_steps(step_list, expected, documents, now_class)
    bad_roots = _root_mismatches(expected, roots)
    if bad_roots:
        return _root_differs(core, bad_roots, steps, documents)
    if core is not None:
        return ReplayEpochDiffers(
            verdict="epoch_differs",
            core=core,
            mismatches=steps.mismatches,
            documents=documents,
        )
    return _settled(expected, now_class, steps, documents)


def _judge(
    data: bytes,
    catalog: Mapping[str, ExternalFile],
    data_root: Path,
    reader: RootReader,
    fit_validator: FitRequestValidator | None,
) -> ReplayVerdict:
    """Load the step list bytes, replay them and compare with their expected answer.

    Returns:
        ReplayVerdict: The verdict.
    """
    step_list = load_step_list(data, fit_validator=fit_validator)
    expected = _require_expected(step_list)
    roots, documents = _replay(step_list, catalog, data_root, reader, fit_validator)
    return _verdict(step_list, expected, roots, documents)


def _is_taken(path: Path) -> bool:
    """Tell whether a name is in use, also by a symbolic link that leads nowhere.

    Returns:
        bool: True if anything lies at the path.
    """
    return path.exists() or path.is_symlink()


def replay_frozen(
    directory: Path,
    data_root: Path,
    reader: RootReader,
    fit_validator: FitRequestValidator | None = None,
) -> ReplayVerdict:
    """Replay the artefact in a replay folder and compare it with its expected answer.

    Needs all three parts: a missing or damaged manifest, catalog or step list stops the
    replay before any raw file is read; the manifest and the catalog stop it with a
    `ExternalDataError`, the step list with a `ReplayArtefactError`. The order is: read the parts,
    load the step list (another MODEL: `StepListVersionError`), require its expected answer and
    each raw entry's hash, check the hashes against the catalog, read the raw files hash-checked
    and run the steps, then compare (see `ReplayVerdict`). A difference in the numbers is a
    verdict, never an exception; a hash that fails is an error, and so is a step that does not run.

    A raw file that is missing or cannot be read stops the replay with a `ExternalDataError`, a
    changed one with a `ExternalHashMismatchError`. An error of ``reader`` passes unchanged, also
    where the entry's options, source path or signal index caused it: the reader is the caller's
    code, and only the caller knows its errors.

    Args:
        directory (Path): The replay folder the exporter wrote into.
        data_root (Path): The data root.
        reader (RootReader): Makes a `RawSignal` from an entry and the file's verified bytes.
        fit_validator (FitRequestValidator | None): The fit unit's check of one request;
            required if the step list has fits. The fits are validated, not executed.

    Returns:
        ReplayVerdict: ``same``, ``same_within_tolerance``, ``differs`` or ``epoch_differs``,
            each with the document every step made.

    Raises:
        StepListVersionError: If the step list was written at another MODEL; it is never migrated.
        ReplayArtefactError: If the step list cannot be read or is refused by `load_step_list`,
            holds no expected answer, lists a raw file the catalog does not or with another hash,
            has fits and no validator, has conditions that cannot join the signal of their file,
            or has a step that does not run on the raw signals (an unknown kind, a parameter the
            step refuses, a grid the data or the memory does not allow); the cause is chained.
    """  # noqa: DOC502  # ExternalDataError and ExternalHashMismatchError by the catalog and the raw files
    _manifest_bytes(directory / MANIFEST_FILE)
    catalog = load_hash_catalog(directory / CATALOG_FILE)
    try:
        data = read_capped(directory / STEP_LIST_FILE, MAX_OBJECT_BYTES)
    except OSError as error:
        problem = f"{STEP_LIST_FILE} cannot be read"
        raise ReplayArtefactError(
            problem, "take the replay files from an unchanged copy, or export them again"
        ) from error
    return _judge(data, catalog, data_root, reader, fit_validator)


def _catalog_bytes(files: Sequence[ExternalFile]) -> bytes:
    return b"".join(canonical_json(file.model_dump(mode="json")) + b"\n" for file in files)


def _catalog_of(data: bytes) -> dict[str, ExternalFile]:
    """Read catalog bytes the way `load_hash_catalog` does: entries by their own path.

    Returns:
        dict[str, ExternalFile]: The entries keyed by `ExternalFile.path`, in file order.
    """
    entries = (ExternalFile.model_validate_json(line) for line in data.splitlines() if line.strip())
    return {entry.path: entry for entry in entries}


def _check_roots_reread(
    recipe: Recipe,
    raw: Sequence[RawEntry],
    catalog: Mapping[str, ExternalFile],
    data_root: Path,
    reader: RootReader,
) -> None:
    """Require every root to re-read, from its raw file, to the id and answer the recipe names.

    Raises:
        ReplayArtefactError: If a root re-reads to another id or answer.
    """
    for number, (entry, root) in enumerate(zip(raw, recipe.roots, strict=True)):
        signal = _read_root(entry, catalog, data_root, reader)
        if content_hash(signal) != root.content_id or result_digest(signal) != root.result_digest:
            problem = f"root {number} does not re-read from {entry.file} to the stored raw signal"
            raise ReplayArtefactError(
                problem,
                "a raw signal edited before it was stored cannot replay from the raw file; "
                "read it again with the reader",
            )


def _written_and_reloaded(
    step_list: ReplayStepList, fit_validator: FitRequestValidator | None
) -> tuple[bytes, ReplayStepList]:
    """Write a step list to bytes and read it back strictly, and require the bytes to repeat.

    The reload has the fit unit validate every request. Canonical JSON writes a float from 2^53
    up to 1e21 without an exponent, and the strict reader then makes it an integer outside the
    range canonical JSON can write; such a step list would not round-trip, so it is refused.

    Returns:
        tuple[bytes, ReplayStepList]: The bytes and the list read from them.

    Raises:
        ReplayArtefactError: If the list cannot be written to canonical JSON, the reload is
            refused, or the reloaded list does not write the same bytes.
    """
    try:
        written = dump_envelope(step_list)
        reloaded = load_step_list(written, fit_validator=fit_validator)
        again = dump_envelope(reloaded)
    except SchemaError as error:
        problem = f"the step list does not round-trip through canonical JSON: {describe(error)}"
        raise ReplayArtefactError(problem, _NUMBERS_NEXT) from error
    if again != written:
        problem = "the step list does not write the same bytes after a reload"
        raise ReplayArtefactError(problem, "write the step list again with the exporter")
    return written, reloaded


def _free_targets(freeze_dir: Path, *, annotated: bool) -> tuple[Path, Path, Path]:
    """Return the three file paths of the artefact, requiring the directory and none of them.

    With a log, ``annotations.jsonl`` must be free too, also where the log is empty: a file that
    lies there would pass for the log of this export. A manifest with the older file name counts as
    a part, because no folder may hold two manifests.

    Args:
        freeze_dir (Path): The replay folder.
        annotated (bool): Whether the caller gave an annotation log.

    Returns:
        tuple[Path, Path, Path]: The manifest, the hash catalog and the step list.

    Raises:
        ReplayArtefactWriteError: If the directory is missing or a part exists.
    """
    if not freeze_dir.is_dir():
        problem = (
            f"the folder of the replay files, {freeze_dir.name}, is missing or is not a folder"
        )
        raise ReplayArtefactWriteError(problem, "name an existing folder")
    targets = (
        freeze_dir / MANIFEST_FILE,
        freeze_dir / CATALOG_FILE,
        freeze_dir / STEP_LIST_FILE,
    )
    for target in (*targets, freeze_dir / ANNOTATIONS_FILE) if annotated else targets:
        if _is_taken(target):
            problem = f"{target.name} already exists in the folder of the replay files"
            raise ReplayArtefactWriteError(
                problem, "the exporter never overwrites; remove it first"
            )
    return targets


def _with_catalog_hashes(
    raw: Sequence[RawEntry], catalog: Mapping[str, ExternalFile]
) -> tuple[RawEntry, ...]:
    """Give each raw entry the SHA-256 the catalog holds for its file.

    Returns:
        tuple[RawEntry, ...]: The entries with their ``sha256`` set.

    Raises:
        ReplayArtefactError: If a file is not in the catalog, or an entry already holds another
            hash than the catalog's.
    """
    entries: list[RawEntry] = []
    for entry in raw:
        found = _catalog_entry(entry, catalog)
        if entry.sha256 is not None and entry.sha256 != found.sha256:
            problem = f"the given hash of {entry.file} is not the hash catalog's"
            raise ReplayArtefactError(
                problem, "leave the hash out; the exporter takes the catalog's"
            )
        entries.append(entry.model_copy(update={"sha256": found.sha256}))
    return tuple(entries)


def _expected_answer(roots: Sequence[RawSignal], documents: Sequence[Document]) -> ExpectedAnswer:
    """Make the expected answer of a replay: the digests, the final body and the platform class.

    Returns:
        ExpectedAnswer: The answer a later replay is compared with.
    """
    last = documents[-1]
    body = _normalised(last)
    return ExpectedAnswer(
        digest_format=VALUES_DIGEST_FORMAT,
        platform_class=platform_class(),
        roots=tuple(values_digest(root) for root in roots),
        steps=tuple(values_digest(document) for document in documents),
        final_doc_type=last.DOC_TYPE,
        final_body=body,
    )


def _check_stored_result(lineage: Lineage, documents: Sequence[Document]) -> None:
    """Require the replay at export to make the documents the stored result holds.

    Raises:
        StoredResultMismatchError: If the counts differ, or a step's replayed document has
            another content id than the lineage names; at the first such step.
    """
    if len(documents) != len(lineage.step_outputs):
        problem = (
            f"the lineage names {len(lineage.step_outputs)} step outputs, "
            f"the step list has {len(documents)} steps"
        )
        raise StoredResultMismatchError(problem, _FREEZE_NEXT)
    for number, (document, stored) in enumerate(zip(documents, lineage.step_outputs, strict=True)):
        if content_hash(document) != stored:
            problem = (
                f"step {number} replays at export to another document than the stored result "
                "holds; the stored result does not reproduce from the raw files"
            )
            raise StoredResultMismatchError(problem, _FREEZE_NEXT)


def _write_all_or_none(parts: Mapping[Path, bytes]) -> None:
    """Create every file, or remove those already complete.

    Args:
        parts (Mapping[Path, bytes]): The bytes of each new file, in the order to write them.

    Raises:
        ReplayArtefactWriteError: If a file cannot be written.
    """
    created: list[Path] = []
    for target, data in parts.items():
        try:
            write_new_file(target, data)
        except OSError as error:
            for path in created:
                path.unlink(missing_ok=True)
            problem = f"{target.name} could not be written ({describe(error)})"
            raise ReplayArtefactWriteError(
                problem, "check the folder of the replay files and write again"
            ) from error
        created.append(target)


def export_replay_artefact(  # noqa: PLR0913  # one keyword per part of the artefact
    lineage: Lineage,
    raw: Sequence[RawEntry],
    *,
    manifest: Path,
    catalog: Mapping[str, ExternalFile],
    data_root: Path,
    reader: RootReader,
    freeze_dir: Path,
    fits: Sequence[FitEntry] = (),
    fit_validator: FitRequestValidator | None = None,
    names_from: ReplayStepList | None = None,
    annotations: AnnotationLog | None = None,
) -> ReplayArtefactFiles:
    """Write the replay artefact of a stored result into the replay folder.

    Everything is checked before the first byte is written: the replay folder exists, none of
    the three files exists (a manifest with the older file name counts), the manifest validates,
    every raw file is in the catalog and matches its hash (the entries get the catalog's
    SHA-256; a different one given is refused), every
    root re-reads to the id the recipe names, and the draft step list loads again through
    `load_step_list` (which has the fit unit validate every fit request). The draft is replayed
    from the raw files, and every document of that replay must have the content id the lineage
    holds for its step (the stored result must reproduce from the raw files, or nothing is
    written); the digests of that replay, the final output's stripped body and the platform
    class then become the expected answer. The step list with its expected answer is loaded
    again, and the bytes about to be written are replayed as a replay from the folder would read
    them and must give the verdict ``same``, so a catalog that names a file by another path than
    its key fails here and not after the export. The three files are then created exclusively;
    if one cannot be written, those already complete are removed. A manifest that is not one raises
    `ExternalDataError`; a raw file that changed raises `ExternalHashMismatchError`.

    Args:
        lineage (Lineage): The recipe of the result and the content id of every step output as
            stored, from the session's lineage of the result.
        raw (Sequence[RawEntry]): The raw entry of each root, in root order.
        manifest (Path): The manifest file; its bytes are copied after it validates.
        catalog (Mapping[str, ExternalFile]): The hash catalog, by relative path.
        data_root (Path): The data root.
        reader (RootReader): Makes a `RawSignal` from an entry and the file's verified bytes.
        freeze_dir (Path): The replay folder; it must exist.
        fits (Sequence[FitEntry]): The fit requests to record beside the steps; none by default.
        fit_validator (FitRequestValidator | None): The fit unit's check of one request;
            required if there are fits.
        names_from (ReplayStepList | None): The committed step list whose names the steps
            take (`step_list_of`); None names them as a first writer.
        annotations (AnnotationLog | None): The annotation log of the project, for a result of a
            project ``session.annotations``; a lineage does not know its project. A log with an
            entry is written whole as ``annotations.jsonl``, an empty one makes no file.

    Returns:
        ReplayArtefactFiles: The files written.

    Raises:
        HumanFileFormatError: If the manifest is named ``.yaml``, ``.yml`` or ``.json``;
            nothing is written.
        ReplayArtefactWriteError: If the replay folder is missing, a part exists, or a part
            cannot be written.
        ReplayArtefactError: If a raw file is not in the catalog or a given hash is not its, a
            root does not re-read to its stored id, the step list would name a content id, a fit
            request is refused or has no validator, a step does not run on the re-read roots, or
            the artefact does not replay to its own expected answer.
        StoredResultMismatchError: If a step replays to another document than the stored result
            holds, or the lineage names another number of step outputs than the step list has
            steps; nothing is written.
        LogError: If the annotation log is damaged; nothing is written.
    """  # noqa: DOC502  # StoredResultMismatchError by _check_stored_result, HumanFileFormatError by _manifest_bytes, LogError by log_bytes
    targets = _free_targets(freeze_dir, annotated=annotations is not None)
    log = b"" if annotations is None else log_bytes(annotations)
    manifest_bytes = _manifest_bytes(manifest)
    recipe = lineage.recipe
    entries = _with_catalog_hashes(raw, catalog)
    draft = step_list_of(recipe, entries, fits, names_from=names_from)
    _check_roots_reread(recipe, entries, catalog, data_root, reader)
    used: dict[str, ExternalFile] = {}
    for entry in entries:
        used.setdefault(entry.file, _catalog_entry(entry, catalog))
    catalog_bytes = _catalog_bytes(tuple(used.values()))
    written = _catalog_of(catalog_bytes)
    _, reloaded = _written_and_reloaded(draft, fit_validator)
    back = recipe_of(reloaded, recipe.roots)
    if back != recipe_of(draft, recipe.roots) or back.spec() != recipe.spec():
        problem = "the step list does not convert back to the recipe"
        raise ReplayArtefactError(problem, "rebuild the recipe from the result's lineage")
    roots, documents = _replay(reloaded, written, data_root, reader, fit_validator)
    _check_stored_result(lineage, documents)
    final = step_list_of(
        recipe, entries, fits, _expected_answer(roots, documents), names_from=names_from
    )
    step_list_bytes, _ = _written_and_reloaded(final, fit_validator)
    verdict = _judge(step_list_bytes, written, data_root, reader, fit_validator)
    if not isinstance(verdict, ReplaySame):
        problem = f"the artefact does not replay to its own expected answer ({verdict.verdict})"
        raise ReplayArtefactError(problem, "check that the reader gives the same signal twice")
    parts = {targets[0]: manifest_bytes, targets[1]: catalog_bytes, targets[2]: step_list_bytes}
    if log:
        parts[freeze_dir / ANNOTATIONS_FILE] = log
    _write_all_or_none(parts)
    tell_of_notes(log.decode())
    return ReplayArtefactFiles(
        manifest=targets[0],
        hash_catalog=targets[1],
        step_list=targets[2],
        annotations=freeze_dir / ANNOTATIONS_FILE if log else None,
    )
