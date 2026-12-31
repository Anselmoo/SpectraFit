"""The synthetic generators at the doors, and `sf verify` of the generated signals.

The generator steps live in the report unit, the only unit above `synthetic` in the layer
order; the generators stay in `spectrafit.synthetic` and the steps only call them.
Every door is generated from these steps:

- `Simulate` (``report_simulate``, ``sf report simulate``, ``sf.simulate``) returns
  `generate(spec)`, and `SyntheticScenario` (``report_synthetic_scenario``) returns
  `scenario(name, replicate=..., base_seed=...)`. Both are views: the signal is the output,
  field for field the library's, and nothing is written.
- `SaveSynthetic` (``report_save_synthetic``) keeps a generated signal in the bound project: a
  `files` step whose commit writes `generate(spec)` as JSON to
  ``verification/synthetic/<name>.json``; the file is never overwritten. Its operation-log
  line holds the name and spec (the recorded generator spec) and the SHA-256 of the
  written bytes. A spec with a negative zero is refused, naming the field: the log keeps
  RFC 8785 canonical JSON, which writes ``-0.0`` as ``0``, and a shipped component's output
  can depend on the sign of a zero (`_negative_zero_field`).
- `Verify` (``report_verify``, ``sf report verify`` and the bare alias ``sf verify``) takes
  the records to check from those log lines, never from the files on disk. Each must exist
  under its name and hold the logged bytes, its spec must be the logged one bit for bit, and
  it must regenerate from the logged spec with every generated field equal bit for bit. It
  returns a `VerdictView`: 0 when all do; 3 (`EXIT_INPUT_CHANGED`) when a record
  is missing, swapped, changed or not logged, or a log line does not check (a save line that
  does not hash or holds no valid step, any other line that does not hash, a gap, a torn last
  line); else 4 (`EXIT_LINEAGE_DIFFERS`) when one does not regenerate, naming the
  field. It exits 65 in exactly these cases: the record folder is a symbolic link or leaves
  the project; a logged record is a link, no regular file, larger than `MAX_RECORD_BYTES` or
  not a signal (an empty file included); a whole log line is not an operation (`LogError`
  of `OperationLog.entries`).

Design:

- A generated signal is stored as a file under ``verification/`` by a third step, not as the
  committed output of the generator steps: a `files` step's view tool returns its planned
  writes, not its output, so a generator step that writes could not return the signal at MCP,
  and an `operation` commit writes no file.
- `Verify` has one optional field, ``names`` (empty checks every record), so further optional
  fields can join without breaking a call.
- Values compare by their bits (`float.hex`), so ``-0.0`` and ``0.0`` differ; the spec is
  compared as the JSON of its parsed values, which keeps every float's bits. Records of
  another platform class are compared the same way, so they may differ.
- The provenance is compared by its ``spec_digest`` only: its versions and engine name the
  software, so a new release would otherwise fail every record.
- Every log line is checked as the replay of a commit checks it: it must hash to the
  ``plan_hash`` it records, whatever its kind, and hold its position (exit 3).
  The save line a record is checked against must hash under this release's numerics epoch,
  since the record must regenerate under it; a hash that differs is ``mismatched``, and its
  line names the possible causes the way the replay does (`spectrafit.project.commit_step`):
  a release that changed the numerics epoch or a default, or an altered line. The line
  records no epoch, so the two cannot be told apart and the code stays 3, not the
  ``epoch_differs`` 8, which is given only on a recorded epoch. Every other line is
  history and may hash under any epoch so far (the epoch is a counter from 1), so a release
  that moves the epoch on fails no fit or other committed line. A save line whose
  parameters hold no valid step is a finding whatever its hash, and every other record is
  still checked. Reading the log leaves a torn last line out with a logging warning only, so
  `Verify` reports it.
- ``names`` selects records, never log findings: a mismatched save line of a record not
  named is reported, and a named signal no save line holds is ``missing`` (exit 3) when a
  log line does not check, the save lines a record check covers included, else refused as a
  wrong name (66).
- An unlogged ``*.json`` entry is ``unknown`` whether it is a signal or not, so it hides no
  other record's finding.

Limit: the log is checked against itself only. The ``plan_hash`` binds only the kind, the
numerics epoch and the parameters of a line; every other field of a log line is unbound, and
a record is checked against its logged spec. So a record whose fields verify does not
compare (the provenance beyond ``spec_digest``) is rewritten undetected when the logged
``files`` digest and size are rewritten with it; a reformatted record is ``changed`` only
while its logged digest is the saved one. An editor who rewrites a save line and also
recomputes its ``plan_hash``, who copies a valid line over another, who removes the last
line and its record, or who removes a middle line and renumbers the later ``operation_id``
values is not detected without an anchor outside the project; removing the whole log
together with all records is indistinguishable from a fresh project, which verifies with 0
checked. `sf verify` proves the project consistent, not unedited.
"""

import hashlib
import math
import os
import stat
from pathlib import Path, PurePosixPath
from typing import Annotated, ClassVar, Final, Literal, override

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
)

from spectrafit.errors import SpectraFitError, location, terminal_line
from spectrafit.project.hashing import known_epochs, plan_hash, recorded_plan_hash
from spectrafit.project.operation_log import Operation
from spectrafit.project.paths import ProjectPathError, ProjectRoot, is_real_folder
from spectrafit.project.session import ProjectBindingError, ProjectSession
from spectrafit.report.verify import (
    EXIT_INPUT_CHANGED,
    EXIT_LINEAGE_DIFFERS,
    EXIT_VERIFIED,
    VERIFICATION_FOLDER,
)
from spectrafit.schema import SchemaError, canonical_json, parse_json
from spectrafit.steps import (
    Door,
    Effect,
    FetchDocument,
    Step,
    Unit,
    VerdictView,
    register_step,
)
from spectrafit.steps.files import FileContent, FileContents
from spectrafit.synthetic import BASE_SEED, SEED_MAX, ScenarioName, generate, scenario
from spectrafit.synthetic.spec import SyntheticSignal, SyntheticSpec

SYNTHETIC_FOLDER: Final[str] = f"{VERIFICATION_FOLDER}/synthetic"
"""Project folder of the generated-signal records `sf verify` regenerates."""

RECORD_SUFFIX: Final[str] = ".json"
"""File suffix of a generated-signal record."""

NAME_PATTERN: Final[str] = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
"""A record's name: a letter or digit, then up to 63 letters, digits, ``_`` or ``-``."""

type RecordName = Annotated[str, StringConstraints(pattern=NAME_PATTERN)]
"""The name of a generated-signal record, `NAME_PATTERN`."""

MAX_RECORD_BYTES: Final[int] = 64 * 1024 * 1024
"""Largest record `sf verify` reads (64 MiB)."""


class SyntheticRecordError(SpectraFitError, ValueError):
    """A logged record or its folder cannot be read: a link, no regular file, or no signal."""


@register_step
class Simulate(Step):
    """Generate the seeded synthetic signal a spec describes, with its truth.

    Attributes:
        spec (SyntheticSpec): Axis, model with true values, noise, jitter and seed.
    """

    unit: ClassVar[Unit] = "report"
    kind: ClassVar[str] = "simulate"
    summary: ClassVar[str] = (
        "Generate the seeded synthetic signal a spec describes (axis, model with true values, "
        "noise, seed), with its sigma, clean curve, truth and provenance."
    )
    output_model: ClassVar[type[BaseModel]] = SyntheticSignal
    effect: ClassVar[Effect] = "view"

    spec: SyntheticSpec

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> SyntheticSignal:
        """Call `generate` on the spec.

        Args:
            fetch (FetchDocument | None): Unused: the signal depends on the spec alone.
            door (Door): Unused: the signal is the same from every door.

        Returns:
            SyntheticSignal: The library's signal for the spec.
        """
        return generate(self.spec)


@register_step
class SyntheticScenario(Step):
    """Generate one seeded replicate of a coverage scenario G1 to G8, with its truth.

    Attributes:
        name (ScenarioName): The scenario.
        replicate (int): The replicate, 0 to `SEED_MAX`.
        base_seed (int): The base seed, 0 to `SEED_MAX`; `BASE_SEED` by default.
    """

    unit: ClassVar[Unit] = "report"
    kind: ClassVar[str] = "synthetic_scenario"
    summary: ClassVar[str] = (
        "Generate one seeded replicate of a coverage scenario G1 to G8, with its sigma, clean "
        "curve, truth and provenance."
    )
    output_model: ClassVar[type[BaseModel]] = SyntheticSignal
    effect: ClassVar[Effect] = "view"

    name: ScenarioName
    replicate: int = Field(ge=0, le=SEED_MAX)
    base_seed: int = Field(default=BASE_SEED, ge=0, le=SEED_MAX)

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> SyntheticSignal:
        """Call `scenario` with the name, the replicate and the base seed.

        Args:
            fetch (FetchDocument | None): Unused: the signal depends on the inputs alone.
            door (Door): Unused: the signal is the same from every door.

        Returns:
            SyntheticSignal: The library's replicate.
        """
        return scenario(self.name, replicate=self.replicate, base_seed=self.base_seed)


def _negative_zero_loc(node: object, loc: tuple[int | str, ...]) -> tuple[int | str, ...] | None:
    """Find the first float of a JSON tree that is a negative zero, by its location.

    Args:
        node (object): A part of a spec as ``model_dump(mode="json")`` gives it.
        loc (tuple[int | str, ...]): The location of ``node``, outermost key first.

    Returns:
        tuple[int | str, ...] | None: The location of the first ``-0.0``; None when there is
            none.
    """
    if isinstance(node, float):
        return loc if node == 0.0 and math.copysign(1.0, node) < 0 else None
    if isinstance(node, dict):
        items = [((*loc, str(key)), value) for key, value in node.items()]
    elif isinstance(node, list):
        items = [((*loc, index), value) for index, value in enumerate(node)]
    else:
        return None
    for child, value in items:
        found = _negative_zero_loc(value, child)
        if found is not None:
            return found
    return None


def _negative_zero_field(spec: SyntheticSpec) -> str | None:
    """Name the first field of a spec that holds a negative zero.

    Args:
        spec (SyntheticSpec): The spec.

    Returns:
        str | None: Its dotted location from ``spec`` (`spectrafit.errors.location`), e.g.
            ``spec.axis.lo``; None when no float of the spec is ``-0.0``.

    Examples:
        >>> from spectrafit.model.components import ConstantBackground, FitModel, ParameterSpec
        >>> from spectrafit.synthetic.spec import AxisGrid, GaussianNoise
        >>> flat = FitModel(components=(ConstantBackground(id="c", c=ParameterSpec(value=1.0)),))
        >>> spec = SyntheticSpec(
        ...     axis=AxisGrid(lo=-0.0, hi=1.0, n=3, unit="eV"),
        ...     model=flat,
        ...     noise=GaussianNoise(sigma=0.1),
        ...     seed=1,
        ...     value_unit="a.u.",
        ... )
        >>> _negative_zero_field(spec)
        'spec.axis.lo'
        >>> positive = AxisGrid(lo=0.0, hi=1.0, n=3, unit="eV")
        >>> _negative_zero_field(spec.model_copy(update={"axis": positive})) is None
        True
    """
    found = _negative_zero_loc(spec.model_dump(mode="json"), ("spec",))
    return None if found is None else location(found)


def record_path(name: str) -> str:
    """Give the project-relative path of the record of a name.

    Args:
        name (str): The record's name, `NAME_PATTERN`.

    Returns:
        str: ``verification/synthetic/<name>.json``.
    """
    return f"{SYNTHETIC_FOLDER}/{name}{RECORD_SUFFIX}"


def record_bytes(signal: SyntheticSignal) -> bytes:
    """Give the bytes of a record: the signal's JSON, whose floats round-trip exactly.

    Args:
        signal (SyntheticSignal): The generated signal.

    Returns:
        bytes: Its UTF-8 JSON.
    """
    return signal.model_dump_json().encode()


@register_step
class SaveSynthetic(Step):
    """Keep a generated signal in the bound project, so `sf verify` regenerates it.

    Attributes:
        name (RecordName): The record's name; the file is
            ``verification/synthetic/<name>.json`` and is never overwritten.
        spec (SyntheticSpec): The spec the signal is generated from.
    """

    unit: ClassVar[Unit] = "report"
    kind: ClassVar[str] = "save_synthetic"
    summary: ClassVar[str] = (
        "Generate a seeded synthetic signal from its spec and keep it in the project as "
        "verification/synthetic/<name>.json, which sf verify regenerates bit for bit."
    )
    output_model: ClassVar[type[BaseModel]] = FileContents
    effect: ClassVar[Effect] = "files"

    name: RecordName
    spec: SyntheticSpec

    @field_validator("spec")
    @classmethod
    def _no_negative_zero(cls, spec: SyntheticSpec) -> SyntheticSpec:
        """Refuse a spec with a negative zero, which the operation log cannot keep.

        The log keeps the parameters as RFC 8785 canonical JSON, which writes ``-0.0`` as
        ``0``, and `sf verify` regenerates the record from the spec the log keeps. A shipped
        component's output can depend on the sign of a zero (a log-normal peak at centre
        ``-0.0`` is not finite, at ``0.0`` it is), so the spec is refused rather than
        silently changed.

        Args:
            spec (SyntheticSpec): The spec as given.

        Returns:
            SyntheticSpec: The same spec.

        Raises:
            ValueError: If a float of the spec is ``-0.0``; the message names the field.
        """
        field = _negative_zero_field(spec)
        if field is not None:
            message = f"{field} is -0.0, which the operation log keeps as 0; write 0.0 there"
            raise ValueError(message)
        return spec

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> FileContents:
        """Plan the record: the library's signal for the spec, as JSON; nothing is written.

        Args:
            fetch (FetchDocument | None): Unused: the record depends on the inputs alone.
            door (Door): Unused: the record is the same from every door.

        Returns:
            FileContents: The one record file.
        """
        data = record_bytes(generate(self.spec))
        return FileContents(files=(FileContent(path=record_path(self.name), data=data),))


type _Finding = Literal[
    "same", "differs", "missing", "swapped", "changed", "unknown", "unrecorded", "mismatched"
]
"""What `sf verify` found for one record.

``same``: the bytes are the saved ones and every generated field regenerates bit for bit;
``differs``: the spec is not the logged one or a field does not regenerate (exit 4);
``missing``: saved and not on disk; ``swapped``: the file holds the bytes saved under another
name; ``changed``: every field regenerates but the bytes are not the saved ones; ``unknown``: a
``*.json`` entry no save logged, a signal or not;
``unrecorded``: the save logged no digest; ``mismatched``: the save line does not hash to
the ``plan_hash`` it records (a log line that a record check does not cover and that does
not check is printed before the records, `_log_line_findings`). The last six are not the
records saved (exit 3).
"""

_NOT_SAVED: Final[frozenset[_Finding]] = frozenset(
    {"missing", "swapped", "changed", "unknown", "unrecorded", "mismatched"}
)
"""The findings that exit 3 (`EXIT_INPUT_CHANGED`): the record on disk is not the one saved."""


class _SavedRecord(BaseModel):
    """One record as the operation log holds it: what a ``save_synthetic`` commit wrote.

    Attributes:
        name (str): The name it was saved under.
        spec (SyntheticSpec): The spec it was generated from, as committed.
        sha256 (str | None): ``sha256:`` and the hex SHA-256 of the written bytes; None for a
            line that recorded no files (format 3 or earlier).
        mismatch (str | None): Why the line's step may not hash to the ``plan_hash`` it
            records (`_mismatch_cause`); None when it does.
        operation_id (int): The ``operation_id`` of the save line.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    spec: SyntheticSpec
    sha256: str | None
    mismatch: str | None
    operation_id: int


class _RecordCheck(BaseModel):
    """What `sf verify` found for one record, and the line it prints.

    Attributes:
        name (str): The record's name.
        finding (_Finding): What was found.
        line (str): The porcelain line, starting with the finding.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    finding: _Finding
    line: str


def _log_gap(entries: tuple[Operation, ...]) -> str | None:
    """Find the first line of the operation log that does not hold its own position.

    `OperationLog.append` gives each line its 1-based position as ``operation_id``, so a line
    removed from the middle or the start, duplicated or inserted moves a later one off its
    position; the line states the fact, since the cause cannot be told from it. A removed
    last line leaves no gap and is not found.

    Args:
        entries (tuple[Operation, ...]): The log's lines in file order.

    Returns:
        str | None: The ``gap`` line, None when every line holds its position.
    """
    for position, entry in enumerate(entries, start=1):
        if entry.operation_id != position:
            return (
                f"gap operation log: operation {entry.operation_id} is at position {position}; "
                "compare the log with version control"
            )
    return None


_MISMATCH_NEXT_STEP: Final[str] = (
    "after a release, move the record aside and save it again under its name; if the line "
    "may be altered, keep the record as evidence and compare the log with version control "
    "before saving again"
)
"""The next step of a ``mismatched`` line, per cause: a save under an existing name is refused."""


def _hashes_under_a_known_epoch(entry: Operation) -> bool:
    """Tell whether a log line hashes to its ``plan_hash`` under a numerics epoch so far.

    A line keeps no epoch, but the epochs are a counter (`known_epochs`), so a line an
    earlier release wrote still checks after a release moved the epoch on.

    Args:
        entry (Operation): The line.

    Returns:
        bool: True if its kind and parameters as written hash to its ``plan_hash`` under
            one of the epochs 1 to `NUMERICS_EPOCH`.
    """
    return any(
        recorded_plan_hash(entry.kind, entry.parameters_json, epoch) == entry.plan_hash
        for epoch in known_epochs()
    )


_INVALID_SAVE: Final[str] = (
    "holds no valid save_synthetic step; the line was altered or a newer release wrote it; "
    "compare the log with version control"
)
"""The tail of the finding of a ``save_synthetic`` line whose parameters do not validate."""


def _log_line_findings(
    entries: tuple[Operation, ...], checked: frozenset[int], invalid: frozenset[int]
) -> list[str]:
    """Check every log line a record check does not cover, as the replay of a commit does.

    A ``save_synthetic`` line whose parameters hold no valid step is a finding whatever its
    hash, since an editor may have recomputed it. Every other line must hash to its
    ``plan_hash`` from its kind and its parameters as written (`recorded_plan_hash`), whatever
    its kind, so a save line whose kind or name was edited is found even when its record is
    gone. Any epoch so far is accepted (`_hashes_under_a_known_epoch`): the line records
    history, and only the save line a record is checked against must hash under this
    release's numerics (`_check_record`).

    Args:
        entries (tuple[Operation, ...]): The log's lines in file order.
        checked (frozenset[int]): The ``operation_id`` of each line a record check covers.
        invalid (frozenset[int]): The ``operation_id`` of each save line that holds no valid
            step (`_saved_records`).

    Returns:
        list[str]: One ``mismatched operation`` line per invalid save line and per line that
            hashes to its ``plan_hash`` under no known epoch, in log order.
    """
    newest = known_epochs()[-1]
    found: list[str] = []
    for entry in entries:
        head = f"mismatched operation {entry.operation_id}: its {entry.kind} line"
        if entry.operation_id in invalid:
            found.append(f"{head} {_INVALID_SAVE}")
        elif entry.operation_id not in checked and not _hashes_under_a_known_epoch(entry):
            found.append(
                f"{head} does not hash to its plan_hash under any numerics epoch from 1 to "
                f"{newest}; the line was altered or a newer release wrote it; compare the log "
                "with version control"
            )
    return found


def _mismatch_cause(entry: Operation, step: SaveSynthetic) -> str | None:
    """Name the possible causes when a save line's step does not hash to its ``plan_hash``.

    The classification of the replay (`spectrafit.project.commit_step`, ``plan_hash_head``
    and ``plan_hash_differs``): if the step read back under this code dumps to the canonical
    JSON the line recorded, only the hash head differs, so the numerics epoch changed or the
    line was altered; otherwise a parameter or a default changed or the line was altered.

    Args:
        entry (Operation): The save line.
        step (SaveSynthetic): The step read back from its parameters.

    Returns:
        str | None: The causes, then `_MISMATCH_NEXT_STEP`; None when the hash matches.
    """
    if plan_hash(step) == entry.plan_hash:
        return None
    if canonical_json(step.model_dump(mode="json")).decode() == entry.parameters_json:
        cause = "the numerics epoch changed since it was saved, or the line was altered"
    else:
        cause = "a parameter or a default changed since it was saved, or the line was altered"
    return f"{cause}; {_MISMATCH_NEXT_STEP}"


def _saved_records(
    entries: tuple[Operation, ...],
) -> tuple[dict[str, _SavedRecord], frozenset[int]]:
    """Read the records the operation log says were saved, sorted by name.

    A name saved twice (the record deleted, then saved again) keeps its last save; the
    earlier save lines are checked with the other lines (`_log_line_findings`). Each kept
    line's step is hashed again with `plan_hash`, as the replay of a commit does
    (`spectrafit.project.commit_step`); a line whose hash differs keeps the causes
    `_mismatch_cause` names. A save line whose parameters hold no valid step names no
    record: it is a log finding, and every other line is still read.

    Args:
        entries (tuple[Operation, ...]): The log's lines in file order.

    Returns:
        tuple[dict[str, _SavedRecord], frozenset[int]]: Each saved record by its name, and
            the ``operation_id`` of each save line that holds no valid step.
    """
    saved: dict[str, _SavedRecord] = {}
    invalid: set[int] = set()
    for entry in entries:
        if entry.kind != SaveSynthetic.kind:
            continue
        try:
            read = SaveSynthetic.model_validate_json(entry.parameters_json)
            step = read.as_recorded(parse_json(entry.parameters_json.encode())) or read
        except (ValidationError, SchemaError):
            invalid.add(entry.operation_id)
            continue
        path = record_path(step.name)
        digest = next((file.sha256 for file in entry.files if file.path == path), None)
        saved[step.name] = _SavedRecord(
            name=step.name,
            spec=step.spec,
            sha256=digest,
            mismatch=_mismatch_cause(entry, step),
            operation_id=entry.operation_id,
        )
    return dict(sorted(saved.items())), frozenset(invalid)


def _record_folder(project: ProjectRoot) -> Path:
    """Give the record folder of a project, refusing a link on its way.

    Args:
        project (ProjectRoot): The project.

    Returns:
        Path: The absolute folder; it may not exist or may be no folder.

    Raises:
        SyntheticRecordError: If the folder or a folder on its way is a symbolic link.
    """
    if not is_real_folder(project, PurePosixPath(SYNTHETIC_FOLDER)):
        problem = f"{SYNTHETIC_FOLDER} is a symbolic link or leaves the project"
        raise SyntheticRecordError(problem, "replace the link with a real folder")
    return project.root / SYNTHETIC_FOLDER


def _read_record(path: Path) -> tuple[bytes, SyntheticSignal]:
    """Read one record's bytes once and parse those bytes as a signal.

    Args:
        path (Path): The record file; it exists.

    Returns:
        tuple[bytes, SyntheticSignal]: The bytes and the stored signal.

    Raises:
        SyntheticRecordError: If the file is a link, not regular, larger than
            `MAX_RECORD_BYTES` or not a signal (an empty file included).
    """
    shown = f"{SYNTHETIC_FOLDER}/{path.name}"
    status = path.lstat()
    if not stat.S_ISREG(status.st_mode) or status.st_size > MAX_RECORD_BYTES:
        problem = f"{shown} is a link, no regular file, or larger than {MAX_RECORD_BYTES} bytes"
        raise SyntheticRecordError(problem, "keep only records written by save_synthetic there")
    data = path.read_bytes()
    try:
        return data, SyntheticSignal.model_validate_json(data)
    except ValidationError:
        problem = f"{shown} is not a generated signal"
        raise SyntheticRecordError(problem, "remove it or save the signal again") from None


def _first_unequal(stored: tuple[str, ...], regenerated: tuple[str, ...]) -> int | None:
    """Find the first unequal key, or the first missing one.

    Args:
        stored (tuple[str, ...]): The stored keys.
        regenerated (tuple[str, ...]): The regenerated keys.

    Returns:
        int | None: The index of the first key that differs, None when both are equal.
    """
    for index, (left, right) in enumerate(zip(stored, regenerated, strict=False)):
        if left != right:
            return index
    if len(stored) != len(regenerated):
        return min(len(stored), len(regenerated))
    return None


def first_difference(stored: tuple[float, ...], regenerated: tuple[float, ...]) -> int | None:
    """Find the first value whose bits differ, or the first missing one.

    Args:
        stored (tuple[float, ...]): The stored values.
        regenerated (tuple[float, ...]): The regenerated values.

    Returns:
        int | None: The index of the first value that differs, None when both are bit for bit
            equal (``-0.0`` and ``0.0`` differ).

    Examples:
        >>> first_difference((1.0, 2.0), (1.0, 2.0)) is None
        True
        >>> first_difference((1.0, -0.0), (1.0, 0.0))
        1
        >>> first_difference((1.0,), (1.0, 2.0))
        1
    """
    return _first_unequal(
        tuple(float(value).hex() for value in stored),
        tuple(float(value).hex() for value in regenerated),
    )


def _truth_keys(signal: SyntheticSignal) -> tuple[str, ...]:
    """Key each true parameter by its name and the bits of its value.

    Args:
        signal (SyntheticSignal): The signal.

    Returns:
        tuple[str, ...]: ``<name>=<float.hex(value)>`` per parameter, in order.
    """
    return tuple(f"{truth.name}={float(truth.value).hex()}" for truth in signal.truth)


def _generated_difference(stored: SyntheticSignal, logged: SyntheticSpec) -> str | None:
    """Name the first field of a stored signal that does not regenerate, bit for bit.

    The record's spec must be the logged one bit for bit: both are compared as the JSON of
    their parsed values, which writes every float so that it reads back to the same bits, so
    ``-0.0`` and ``0.0`` differ. The record is then regenerated from the logged spec, the one
    the ``plan_hash`` binds, never from its own, and ``values``, ``sigma``, ``clean``,
    ``axis``, ``truth`` (name and value bits) and ``provenance.spec_digest`` are compared in
    this order. The rest of the provenance (versions, engine) is not compared: it names the
    software, so a new release would fail every record.

    Args:
        stored (SyntheticSignal): The signal on disk.
        logged (SyntheticSpec): The spec the operation log holds for it.

    Returns:
        str | None: The tail of the ``differs`` line, None when every field is equal.
    """
    if stored.spec.model_dump_json() != logged.model_dump_json():
        return "spec is not the one saved"
    regenerated = generate(logged)
    columns = (
        ("value", stored.values, regenerated.values),
        ("sigma", stored.sigma, regenerated.sigma),
        ("clean", stored.clean, regenerated.clean),
        ("axis", stored.axis, regenerated.axis),
    )
    for label, left, right in columns:
        index = first_difference(left, right)
        if index is not None:
            return f"{label} {index} of {len(left)} does not regenerate"
    index = _first_unequal(_truth_keys(stored), _truth_keys(regenerated))
    if index is not None:
        return f"truth {index} of {len(stored.truth)} does not regenerate"
    if stored.provenance.spec_digest != regenerated.provenance.spec_digest:
        return "provenance.spec_digest does not regenerate"
    return None


def _sha256(data: bytes) -> str:
    """Hash bytes the way the operation log records a written file.

    Args:
        data (bytes): The bytes.

    Returns:
        str: ``sha256:`` and the hex digest.
    """
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _check_saved(folder: Path, record: _SavedRecord, digests: dict[str, str]) -> _RecordCheck:
    """Check one saved record: on disk, its own bytes, its logged spec, and regenerating it.

    Args:
        folder (Path): The record folder.
        record (_SavedRecord): The record as the log holds it.
        digests (dict[str, str]): The logged digest of every saved record by name.

    Returns:
        _RecordCheck: The first of missing, unrecorded, swapped, differs, changed, else same.
    """
    name = record.name
    path = folder / f"{name}{RECORD_SUFFIX}"
    if not os.path.lexists(path):
        line = f"missing {name}: saved by save_synthetic and not on disk"
        return _RecordCheck(name=name, finding="missing", line=line)
    data, stored = _read_record(path)
    digest = _sha256(data)
    if record.sha256 is None:
        line = f"unrecorded {name}: its save recorded no digest"
        return _RecordCheck(name=name, finding="unrecorded", line=line)
    other = next((key for key, value in digests.items() if value == digest != record.sha256), None)
    if other is not None:
        line = f"swapped {name}: holds the record saved as {other}"
        return _RecordCheck(name=name, finding="swapped", line=line)
    difference = _generated_difference(stored, record.spec)
    if difference is not None:
        return _RecordCheck(name=name, finding="differs", line=f"differs {name}: {difference}")
    if digest != record.sha256:
        line = f"changed {name}: its bytes are not the ones saved"
        return _RecordCheck(name=name, finding="changed", line=line)
    return _RecordCheck(name=name, finding="same", line=f"same {name}")


def _check_record(folder: Path, record: _SavedRecord, digests: dict[str, str]) -> _RecordCheck:
    """Check one saved record whose save line hashes to its ``plan_hash``; others are not trusted.

    Args:
        folder (Path): The record folder.
        record (_SavedRecord): The record as the log holds it.
        digests (dict[str, str]): The logged digest of every saved record by name.

    Returns:
        _RecordCheck: ``mismatched`` with its causes when the line does not hash to its
            ``plan_hash``, else the check of `_check_saved`.
    """
    if record.mismatch is None:
        return _check_saved(folder, record, digests)
    return _RecordCheck(name=record.name, finding="mismatched", line=_mismatched_line(record))


def _mismatched_line(record: _SavedRecord) -> str:
    """Give the ``mismatched`` line of a record whose save line does not hash.

    Args:
        record (_SavedRecord): The record; its ``mismatch`` names the causes.

    Returns:
        str: The line, with the causes and the next step.
    """
    line = f"mismatched {record.name}: its save line does not hash to its plan_hash; "
    return line + str(record.mismatch)


def _unknown_line(path: Path) -> str:
    """Say that a file no save logged is there, and whether it is a generated signal.

    A link is never followed (`_read_record` looks at it with ``lstat``), and a file that is
    no signal is a finding like any other unlogged file, so it hides no other record's.

    Args:
        path (Path): The unlogged ``*.json`` entry.

    Returns:
        str: The ``unknown`` line.
    """
    line = f"unknown {path.stem}: not saved by save_synthetic"
    try:
        _read_record(path)
    except SyntheticRecordError:
        return f"{line}, and not a generated signal"
    return line


def _check_unknown(folder: Path, saved: dict[str, _SavedRecord]) -> tuple[_RecordCheck, ...]:
    """Find the entries on disk that no save logged, readable records or not.

    Args:
        folder (Path): The record folder.
        saved (dict[str, _SavedRecord]): The saved records by name.

    Returns:
        tuple[_RecordCheck, ...]: One ``unknown`` check per unlogged ``*.json`` entry.
    """
    if not folder.is_dir():
        return ()
    checks: list[_RecordCheck] = []
    for path in sorted(folder.iterdir()):
        if path.suffix != RECORD_SUFFIX or path.stem in saved:
            continue
        line = _unknown_line(path)
        checks.append(_RecordCheck(name=path.stem, finding="unknown", line=line))
    return tuple(checks)


def _chosen(
    saved: dict[str, _SavedRecord], names: tuple[str, ...], *, log_checks: bool
) -> dict[str, _SavedRecord]:
    """Keep the saved records a verify names; no names keeps every one.

    Args:
        saved (dict[str, _SavedRecord]): The saved records by name.
        names (tuple[str, ...]): The names asked for; empty for all.
        log_checks (bool): Whether every log line checks, the save lines a record check
            covers included; when one does not, a name no save line holds may be one whose
            line was edited, so it is a finding (`_named_checks`), not a wrong name.

    Returns:
        dict[str, _SavedRecord]: The chosen records, in name order.

    Raises:
        ProjectPathError: If a name was never saved and the log checks.
    """
    if not names:
        return saved
    missing = sorted(set(names) - set(saved))
    if missing and log_checks:
        problem = f"no generated signal {', '.join(missing)} saved under {SYNTHETIC_FOLDER}"
        raise ProjectPathError(problem, "name a signal kept with save_synthetic")
    return {name: record for name, record in saved.items() if name in names}


def _named_checks(
    saved: dict[str, _SavedRecord], names: tuple[str, ...], checked: frozenset[str]
) -> list[_RecordCheck]:
    """Add the log findings a verify of some names must still report.

    A saved record that was not chosen is reported when its save line is ``mismatched``, and
    a name no save line holds is ``missing`` (reached only when the log does not check,
    `_chosen`), so naming signals hides no altered line.

    Args:
        saved (dict[str, _SavedRecord]): The saved records by name.
        names (tuple[str, ...]): The names asked for.
        checked (frozenset[str]): The names already checked.

    Returns:
        list[_RecordCheck]: The ``mismatched`` and ``missing`` checks, in no order.
    """
    found = [
        _RecordCheck(name=name, finding="mismatched", line=_mismatched_line(record))
        for name, record in saved.items()
        if name not in checked and record.mismatch is not None
    ]
    line = "no save line names it, and the operation log does not check"
    found.extend(
        _RecordCheck(name=name, finding="missing", line=f"missing {name}: {line}")
        for name in names
        if name not in saved
    )
    return found


def _verdict(checks: tuple[_RecordCheck, ...], log_findings: tuple[str, ...]) -> VerdictView:
    """Turn the record checks into the verdict: its lines, summary lines and exit code.

    A name is the file name of a project folder that may come from someone else, so each line is
    made safe here: a line break in a name would otherwise fake a line of the verdict.

    Args:
        checks (tuple[_RecordCheck, ...]): One check per record, in name order.
        log_findings (tuple[str, ...]): The `_torn_line`, the `_log_gap` line and the
            `_log_line_findings`, printed first; empty for a log whose lines all check.

    Returns:
        VerdictView: Exit 3 (`EXIT_INPUT_CHANGED`) when a log line does not check or a record
            is not the one saved, else 4 (`EXIT_LINEAGE_DIFFERS`) when one does not
            regenerate, else 0.
    """
    lines = [terminal_line(line) for line in (*log_findings, *(check.line for check in checks))]
    not_saved = [terminal_line(check.name) for check in checks if check.finding in _NOT_SAVED]
    differing = [terminal_line(check.name) for check in checks if check.finding == "differs"]
    total = len(checks)
    if not_saved:
        count = f"{len(not_saved)} of {total}"
        lines.append(f"{count} generated signals are not the ones saved: {', '.join(not_saved)}")
    if differing:
        count = f"{len(differing)} of {total}"
        lines.append(f"{count} generated signals do not regenerate: {', '.join(differing)}")
    if log_findings or not_saved:
        return VerdictView(exit_code=EXIT_INPUT_CHANGED, text="\n".join(lines))
    if differing:
        return VerdictView(exit_code=EXIT_LINEAGE_DIFFERS, text="\n".join(lines))
    lines.append(f"{total} generated signals regenerate bit for bit")
    return VerdictView(exit_code=EXIT_VERIFIED, text="\n".join(lines))


_TORN: Final[str] = (
    "torn operation log: its last line is incomplete and was left out; compare the log with "
    "version control"
)
"""The finding of a log whose last line is torn (`OperationLog.has_torn_last_line`)."""


def _log_findings(
    session: ProjectSession,
    entries: tuple[Operation, ...],
    covered: frozenset[int],
    invalid: frozenset[int],
) -> list[str]:
    """Collect the findings of the operation log itself, printed before the records.

    Reading the log leaves a torn last line out with only a logging warning, so a crash in
    the middle of a commit, or a cut line, is a finding here; then the `_log_gap` line and
    the `_log_line_findings`.

    Args:
        session (ProjectSession): The bound project.
        entries (tuple[Operation, ...]): The log's whole lines in file order.
        covered (frozenset[int]): The ``operation_id`` of each line a record check covers.
        invalid (frozenset[int]): The ``operation_id`` of each save line that holds no valid
            step.

    Returns:
        list[str]: The findings; empty when the log checks.
    """
    torn = [_TORN] if session.operations.has_torn_last_line() else []
    gap = _log_gap(entries)
    gaps = [] if gap is None else [gap]
    return torn + gaps + _log_line_findings(entries, covered, invalid)


def verify_generated_signals(session: ProjectSession, names: tuple[str, ...] = ()) -> VerdictView:
    """Check every generated signal the operation log says was saved, against the log.

    The expected records are the ``save_synthetic`` lines of the operation log, never the
    files on disk, so a record cannot certify itself. Each must exist under the name it was
    saved under, hold the bytes the log recorded (a record of another name is ``swapped``),
    hold the logged spec bit for bit and regenerate from it with every generated field equal
    bit for bit (`_generated_difference`). With no names, a ``*.json`` entry no save logged
    is ``unknown``, whether it is a signal or not. Every log line must check, else it is a
    finding: the save line a record is checked against must hash to its ``plan_hash`` under
    this release's numerics epoch (``mismatched``, `_check_record`); every other line under
    any epoch so far, and a save line whose parameters hold no valid step is ``mismatched``
    whatever its hash (`_log_line_findings`); a line that does not hold its position is a
    ``gap``; a torn last line is ``torn``. Names select records, never log findings
    (`_named_checks`). A project with no save verifies with 0 checked.

    Args:
        session (ProjectSession): The bound project.
        names (tuple[str, ...]): The saved records to check; empty for every one.

    Returns:
        VerdictView: The verdict of `_verdict`; one line per record, then the summary.
    """
    folder = _record_folder(session.project)
    entries = session.operations.entries()
    saved, invalid = _saved_records(entries)
    digests = {name: record.sha256 for name, record in saved.items() if record.sha256 is not None}
    covered = frozenset(record.operation_id for record in saved.values())
    log_findings = _log_findings(session, entries, covered, invalid)
    stale = any(record.mismatch is not None for record in saved.values())
    chosen = _chosen(saved, names, log_checks=not log_findings and not stale)
    checks = [_check_record(folder, record, digests) for record in chosen.values()]
    if names:
        checks.extend(_named_checks(saved, names, frozenset(chosen)))
    else:
        checks.extend(_check_unknown(folder, saved))
    return _verdict(tuple(sorted(checks, key=lambda check: check.name)), tuple(log_findings))


def _bound_session(fetch: FetchDocument | None) -> ProjectSession:
    """Find the bound session from the fetch the library runner passes.

    Args:
        fetch (FetchDocument | None): The bound session's fetch, or None when unbound.

    Returns:
        ProjectSession: The bound session.

    Raises:
        ProjectBindingError: If no project is bound.
    """
    bound = getattr(fetch, "__self__", None)
    if not isinstance(bound, ProjectSession):
        problem = "verify runs only on a bound project"
        raise ProjectBindingError(problem, "pass --project, or open a project with sf.open_project")
    return bound


@register_step
class Verify(Step):
    """Check the bound project: regenerate every generated signal from its recorded spec.

    The records to check come from the operation log's ``save_synthetic`` lines. Further
    checks may join as optional fields.

    Attributes:
        names (tuple[RecordName, ...]): The generated signals to check, each once; empty (the
            default) checks every one.
    """

    unit: ClassVar[Unit] = "report"
    kind: ClassVar[str] = "verify"
    summary: ClassVar[str] = (
        "Verify the generated signals of the bound project, not a report folder: check each one "
        "the operation log saved, bit for bit. Exit 3 names a signal that is missing, swapped, "
        "changed, unknown, unrecorded or mismatched, or a log line that does not hash to its "
        "plan_hash or does not hold its position; exit 4 names one whose generated fields do not "
        "regenerate from its logged spec."
    )
    output_model: ClassVar[type[BaseModel]] = VerdictView
    effect: ClassVar[Effect] = "view"

    names: tuple[RecordName, ...] = ()

    @field_validator("names")
    @classmethod
    def _each_name_once(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        """Refuse a name given twice, so one check has one plan hash.

        Args:
            names (tuple[str, ...]): The names as given.

        Returns:
            tuple[str, ...]: The same names.

        Raises:
            ValueError: If a name appears twice.
        """
        if len(set(names)) != len(names):
            message = "names names a generated signal twice"
            raise ValueError(message)
        return names

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> VerdictView:
        """Verify the generated signals of the bound project.

        Args:
            fetch (FetchDocument | None): The bound session's fetch; it names the project.
            door (Door): Unused: the verdict is the same from every door.

        Returns:
            VerdictView: The verdict of `verify_generated_signals`.
        """
        return verify_generated_signals(_bound_session(fetch), self.names)
