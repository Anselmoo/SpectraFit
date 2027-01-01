"""Consistency audit: method breaks between the runs of a project.

A method break is a change of how the runs were made, not of what was measured: the energy
calibration, the normalisation, the recipe of prep steps or the solver settings. The audit
reads one typed `RunRecord` per run, in run order, and compares each kind's value with the
previous run that records it; a difference is one `MethodBreak` that names the two runs as the
split. A change A to B to A is two breaks. A run that records no value of a kind is a typed
``not_recorded`` note, never "no break". The core (`audit_records`) works on records alone, so
it judges synthetic records as it judges a project.

Groupings: the metadata keys ``beamtime`` and ``sample`` place each run in a group; groups are
ordered by their first run and marked ``mixed`` when their runs are not contiguous. A break
names the groupings whose key differs across its split, so a break across beamtimes or samples
is the same break, labelled. A missing key is a note, never a break.

Extractors (`run_record`, on a bound project): ``calibration`` and ``normalisation`` are the
metadata items of those keys on the fitted signal, compared by their stored value and unit (the
item's source is not a method); the recipe is the digest of the fitted signal's recipe steps
(`lineage_of`) without the roots, so samples differ by data, not by recipe. Only a committed
prepared signal makes a run: a raw signal has no recipe to commit. One change is one kind: no
step owns a calibration, a normalisation or the solver yet, so the recipe digest holds no field
of another kind. The solver kind reads the fit settings stored with the result
(`ModelledResult.fit_settings`) and compares every field: the solver name
and every option of that solver, since each can change the numbers. A result that stores none
(built without a fit run, or stored without them) records ``not_recorded``.

The state digest identifies what was audited: sha256 over a domain tag and the canonical JSON of
the ordered records. The audit is not stored (a lens rule): every report runs it again, and a
report whose audit does not carry the digest of the current state is refused (`StaleAuditError`).
An audit holds content ids and digests only, never a project path.
"""

import hashlib
from collections.abc import Sequence
from typing import Final, Literal, Self, assert_never

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, model_validator

from spectrafit.errors import SpectraFitError
from spectrafit.project.hashing import ContentHash
from spectrafit.project.metadata import Metadata
from spectrafit.project.recipe import BrokenLineage, lineage_of
from spectrafit.project.session import ProjectSession
from spectrafit.project.tiers import ModelledResult, PreparedSignal, RawSignal
from spectrafit.schema.canonical import canonical_json

type BreakKind = Literal["calibration", "normalisation", "recipe", "solver"]
"""A kind of method break."""

type Grouping = Literal["beamtime", "sample"]
"""A metadata key that groups runs."""

type Scope = Literal["project", "single_request"]
"""What an audit covered: the runs of a project, or one fit request with no project."""

type NoteKind = Literal["not_recorded", "group_key_missing", "not_a_fit", "not_committed"]
"""Why a run is named in a note."""

BREAK_KINDS: Final[tuple[BreakKind, ...]] = ("calibration", "normalisation", "recipe", "solver")
"""Every break kind, in the order a record holds its values."""

GROUPINGS: Final[tuple[Grouping, ...]] = ("beamtime", "sample")
"""Every grouping key."""

AUDIT_VERSION: Final = "consistency-audit-1"
"""Version of the comparison rules; recorded in every audit."""

STATE_DOMAIN: Final = b"spectrafit/audit-state/v1\x00"
"""Domain tag of the state digest."""

type Digest = str
"""A sha256 digest as 64 lower-case hex characters."""

_FROZEN: Final = ConfigDict(frozen=True, extra="forbid")
_JSON: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)


class StaleAuditError(SpectraFitError):
    """A report was asked for with an audit that does not carry the current state digest.

    It means a render path skipped the audit or used an old one: a broken contract, not bad
    input (exit code 70).
    """


def _digest(domain: bytes, value: JsonValue) -> str:
    """Hash a JSON value under a domain tag.

    Args:
        domain (bytes): The tag.
        value (JsonValue): The value.

    Returns:
        str: sha256 hex of the tag followed by the canonical JSON.
    """
    return hashlib.sha256(domain + canonical_json(value)).hexdigest()


def value_digest(value: BaseModel | JsonValue) -> str:
    """Digest the stored form of a kind's value.

    Args:
        value (BaseModel | JsonValue): A model (its JSON form) or a JSON value.

    Returns:
        str: sha256 hex of the canonical JSON.
    """
    form = _JSON.validate_json(value.model_dump_json()) if isinstance(value, BaseModel) else value
    return _digest(b"spectrafit/audit-value/v1\x00", form)


class KindValue(BaseModel):
    """What one run records for one break kind.

    Attributes:
        kind (BreakKind): The kind.
        status (Literal['recorded', 'not_recorded']): Whether the run records a value.
        value (Digest | None): The digest of the stored value; set exactly when recorded.
    """

    model_config = _FROZEN

    kind: BreakKind
    status: Literal["recorded", "not_recorded"]
    value: Digest | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _value_when_recorded(self) -> Self:
        """Require a value exactly for ``recorded``.

        Returns:
            Self: The unchanged value.

        Raises:
            ValueError: If a recorded value has no digest, or a missing one has.
        """
        if (self.value is None) != (self.status == "not_recorded"):
            message = "a value is given exactly when it is recorded"
            raise ValueError(message)
        return self


def recorded(kind: BreakKind, value: BaseModel | JsonValue) -> KindValue:
    """Record a kind's value by the digest of its stored form.

    Args:
        kind (BreakKind): The kind.
        value (BaseModel | JsonValue): The value.

    Returns:
        KindValue: ``recorded`` with the digest.
    """
    return KindValue(kind=kind, status="recorded", value=value_digest(value))


def not_recorded(kind: BreakKind) -> KindValue:
    """Say that a run records no value of a kind.

    Args:
        kind (BreakKind): The kind.

    Returns:
        KindValue: ``not_recorded``.
    """
    return KindValue(kind=kind, status="not_recorded")


class RunRecord(BaseModel):
    """What the audit reads of one run.

    Attributes:
        run (ContentHash): Content id of the stored fit result.
        fitted (ContentHash): Content id of the fitted signal.
        values (tuple[KindValue, ...]): One value per break kind, in `BREAK_KINDS` order.
        beamtime (str | None): The run's ``beamtime`` metadata value; None when absent.
        sample (str | None): The run's ``sample`` metadata value; None when absent.
    """

    model_config = _FROZEN

    run: ContentHash
    fitted: ContentHash
    values: tuple[KindValue, ...]
    beamtime: str | None = None
    sample: str | None = None

    @model_validator(mode="after")
    def _one_value_per_kind(self) -> Self:
        """Require one value per kind, in `BREAK_KINDS` order.

        Returns:
            Self: The unchanged record.

        Raises:
            ValueError: If a kind is missing, repeated or out of order.
        """
        if tuple(value.kind for value in self.values) != BREAK_KINDS:
            message = f"a record holds one value per kind in the order {BREAK_KINDS}"
            raise ValueError(message)
        return self

    def value(self, kind: BreakKind) -> KindValue:
        """Return the run's value of a kind.

        Args:
            kind (BreakKind): The kind.

        Returns:
            KindValue: The value.
        """
        return self.values[BREAK_KINDS.index(kind)]

    def group(self, grouping: Grouping) -> str | None:
        """Return the run's key of a grouping.

        Args:
            grouping (Grouping): The grouping.

        Returns:
            str | None: The key; None when the run has none.
        """
        match grouping:
            case "beamtime":
                return self.beamtime
            case "sample":
                return self.sample
            case _:
                assert_never(grouping)


class MethodBreak(BaseModel):
    """One change of a break kind between two runs.

    Attributes:
        kind (BreakKind): What changed.
        before (ContentHash): The last run with the old value.
        after (ContentHash): The first run with the new value.
        position (int): Index of ``after`` in the audited runs, from 1.
        crosses (tuple[Grouping, ...]): The groupings whose key differs across the split.
    """

    model_config = _FROZEN

    kind: BreakKind
    before: ContentHash
    after: ContentHash
    position: int = Field(ge=1)
    crosses: tuple[Grouping, ...] = ()


class AuditGroup(BaseModel):
    """The runs that share one key of a grouping.

    Attributes:
        grouping (Grouping): The grouping.
        key (str): The key.
        runs (tuple[ContentHash, ...]): Its runs in run order.
        mixed (bool): Its runs are not contiguous in run order.
    """

    model_config = _FROZEN

    grouping: Grouping
    key: str
    runs: tuple[ContentHash, ...] = Field(min_length=1)
    mixed: bool


class AuditNote(BaseModel):
    """Runs the audit could not judge fully, and why.

    Attributes:
        kind (NoteKind): ``not_recorded``: no value of ``break_kind``; ``group_key_missing``: no
            key of ``grouping``; ``not_a_fit``: the id is not a stored fit result of one signal;
            ``not_committed``: the fitted signal has no stored run in the ledger. The last two
            leave the run out of the comparison.
        break_kind (BreakKind | None): The kind, for ``not_recorded``.
        grouping (Grouping | None): The grouping, for ``group_key_missing``.
        runs (tuple[ContentHash, ...]): The runs concerned, in run order.
    """

    model_config = _FROZEN

    kind: NoteKind
    break_kind: BreakKind | None = None
    grouping: Grouping | None = None
    runs: tuple[ContentHash, ...] = Field(min_length=1)


class ConsistencyAudit(BaseModel):
    """The method-break audit of a set of runs; a view, never stored.

    Attributes:
        version (str): `AUDIT_VERSION` of the rules.
        scope (Scope): ``project`` or ``single_request`` (a report without a project: no runs).
        runs (tuple[ContentHash, ...]): The audited runs in run order.
        state_digest (Digest): Digest of the audited records (`state_digest`).
        kinds (tuple[BreakKind, ...]): The kinds compared.
        breaks (tuple[MethodBreak, ...]): Every break, in run order, then kind order.
        groups (tuple[AuditGroup, ...]): Beamtime groups, then sample groups, each by first run.
        notes (tuple[AuditNote, ...]): What could not be judged.
    """

    model_config = _FROZEN

    version: str = AUDIT_VERSION
    scope: Scope
    runs: tuple[ContentHash, ...] = ()
    state_digest: Digest = Field(pattern=r"^[0-9a-f]{64}$")
    kinds: tuple[BreakKind, ...] = BREAK_KINDS
    breaks: tuple[MethodBreak, ...] = ()
    groups: tuple[AuditGroup, ...] = ()
    notes: tuple[AuditNote, ...] = ()


def state_digest(records: Sequence[RunRecord]) -> str:
    """Digest the state an audit judges: the ordered records.

    Args:
        records (Sequence[RunRecord]): The records in run order.

    Returns:
        str: sha256 hex under `STATE_DOMAIN`; any changed value, key, run or order changes it.
    """
    form = [_JSON.validate_json(record.model_dump_json()) for record in records]
    return _digest(STATE_DOMAIN, form)


def _crosses(before: RunRecord, after: RunRecord) -> tuple[Grouping, ...]:
    """List the groupings whose key differs between two runs that both have one.

    Args:
        before (RunRecord): The earlier run.
        after (RunRecord): The later run.

    Returns:
        tuple[Grouping, ...]: In `GROUPINGS` order.
    """
    return tuple(
        grouping
        for grouping in GROUPINGS
        if before.group(grouping) is not None
        and after.group(grouping) is not None
        and before.group(grouping) != after.group(grouping)
    )


def compare_kind(
    records: Sequence[RunRecord], kind: BreakKind
) -> tuple[tuple[MethodBreak, ...], tuple[AuditNote, ...]]:
    """Compare one kind's value of each run with the previous run that records it.

    Args:
        records (Sequence[RunRecord]): The records in run order.
        kind (BreakKind): The kind.

    Returns:
        tuple[tuple[MethodBreak, ...], tuple[AuditNote, ...]]: The breaks in run order, and one
            ``not_recorded`` note naming every run without a value, if there is one.
    """
    breaks: list[MethodBreak] = []
    missing: list[str] = []
    previous: RunRecord | None = None
    for position, record in enumerate(records):
        value = record.value(kind)
        if value.status == "not_recorded":
            missing.append(record.run)
            continue
        if previous is not None and previous.value(kind).value != value.value:
            breaks.append(
                MethodBreak(
                    kind=kind,
                    before=previous.run,
                    after=record.run,
                    position=position,
                    crosses=_crosses(previous, record),
                )
            )
        previous = record
    notes = (
        (AuditNote(kind="not_recorded", break_kind=kind, runs=tuple(missing)),) if missing else ()
    )
    return tuple(breaks), notes


def groups_of(
    records: Sequence[RunRecord],
) -> tuple[tuple[AuditGroup, ...], tuple[AuditNote, ...]]:
    """Group the runs by beamtime and by sample.

    Args:
        records (Sequence[RunRecord]): The records in run order.

    Returns:
        tuple[tuple[AuditGroup, ...], tuple[AuditNote, ...]]: Beamtime groups then sample
            groups, each ordered by first run; one ``group_key_missing`` note per grouping that
            some run has no key of.
    """
    groups: list[AuditGroup] = []
    notes: list[AuditNote] = []
    for grouping in GROUPINGS:
        members: dict[str, list[int]] = {}
        missing: list[str] = []
        for position, record in enumerate(records):
            key = record.group(grouping)
            if key is None:
                missing.append(record.run)
            else:
                members.setdefault(key, []).append(position)
        groups.extend(
            AuditGroup(
                grouping=grouping,
                key=key,
                runs=tuple(records[i].run for i in indices),
                mixed=indices[-1] - indices[0] + 1 != len(indices),
            )
            for key, indices in members.items()
        )
        if missing:
            notes.append(
                AuditNote(kind="group_key_missing", grouping=grouping, runs=tuple(missing))
            )
    return tuple(groups), tuple(notes)


def audit_records(
    records: Sequence[RunRecord],
    *,
    scope: Scope = "project",
    notes: Sequence[AuditNote] = (),
) -> ConsistencyAudit:
    """Audit typed run records for method breaks; the core every door reaches.

    Args:
        records (Sequence[RunRecord]): The records in run order.
        scope (Scope): What the records cover.
        notes (Sequence[AuditNote]): Notes the extraction made (runs left out), kept first.

    Returns:
        ConsistencyAudit: The breaks of every kind, ordered by position then kind; the groups;
            the notes; the state digest of the records.
    """
    breaks: list[MethodBreak] = []
    kept: list[AuditNote] = list(notes)
    for kind in BREAK_KINDS:
        found, missing = compare_kind(records, kind)
        breaks.extend(found)
        kept.extend(missing)
    groups, group_notes = groups_of(records)
    kept.extend(group_notes)
    breaks.sort(key=lambda found: (found.position, BREAK_KINDS.index(found.kind)))
    return ConsistencyAudit(
        scope=scope,
        runs=tuple(record.run for record in records),
        state_digest=state_digest(records),
        breaks=tuple(breaks),
        groups=groups,
        notes=tuple(kept),
    )


def single_request_audit() -> ConsistencyAudit:
    """Return the audit of a report built without a project: no runs, no breaks.

    Returns:
        ConsistencyAudit: Scope ``single_request`` over the empty state.
    """
    return audit_records((), scope="single_request")


def _metadata(metadata: Metadata, kind: BreakKind) -> KindValue:
    """Read a metadata kind by the stored value and unit of its item.

    Args:
        metadata (Metadata): The fitted signal's metadata.
        kind (BreakKind): ``calibration`` or ``normalisation``.

    Returns:
        KindValue: The digest of value and unit, or ``not_recorded`` without the item.
    """
    item = metadata.get(kind)
    if item is None:
        return not_recorded(kind)
    return recorded(kind, {"value": item.value, "unit": item.unit})


def _group_key(metadata: Metadata, key: Grouping) -> str | None:
    """Read a grouping key as text.

    Args:
        metadata (Metadata): The fitted signal's metadata.
        key (Grouping): The key.

    Returns:
        str | None: The stored value as text; None without the item.
    """
    item = metadata.get(key)
    return None if item is None else str(item.value)


def _recipe(signal: PreparedSignal, session: ProjectSession) -> KindValue:
    """Read the recipe of a fitted signal: its steps without the roots.

    Args:
        signal (PreparedSignal): The committed fitted signal.
        session (ProjectSession): Resolves its lineage from the store and the plan store.

    Returns:
        KindValue: The digest of the steps; ``not_recorded`` when the lineage is broken.
    """
    found = lineage_of(signal, session.workspace)
    if isinstance(found, BrokenLineage):
        return not_recorded("recipe")
    steps: list[JsonValue] = [
        _JSON.validate_json(step.model_dump_json(exclude={"name"})) for step in found.recipe.steps
    ]
    return recorded("recipe", steps)


def solver_value(result: ModelledResult) -> KindValue:
    """Read the solver settings a stored fit result records.

    Args:
        result (ModelledResult): The stored result.

    Returns:
        KindValue: The digest of the solver name and every option of that solver;
            ``not_recorded`` when the result stores no fit settings.
    """
    settings = result.fit_settings
    if settings is None:
        return not_recorded("solver")
    return recorded("solver", settings.model_dump(mode="json"))


def run_record(session: ProjectSession, run: ContentHash) -> RunRecord | AuditNote:
    """Extract the record of one run of a bound project.

    Args:
        session (ProjectSession): The project.
        run (ContentHash): Content id of a stored fit result.

    Returns:
        RunRecord | AuditNote: The record; a ``not_a_fit`` note when the id is not a fit
            result of one stored signal; a ``not_committed`` note when that signal has no
            stored run in the ledger (a raw signal never has one).
    """
    result = session.fetch(run)
    if not isinstance(result, ModelledResult) or len(result.parents) != 1:
        return AuditNote(kind="not_a_fit", runs=(run,))
    fitted = result.parents[0]
    signal = session.fetch(fitted)
    if not isinstance(signal, RawSignal | PreparedSignal):
        return AuditNote(kind="not_a_fit", runs=(run,))
    committed = {entry.content_id for entry in session.runs.entries() if entry.status == "stored"}
    if isinstance(signal, RawSignal) or fitted not in committed:
        return AuditNote(kind="not_committed", runs=(run,))
    metadata = signal.metadata
    return RunRecord(
        run=run,
        fitted=fitted,
        values=(
            _metadata(metadata, "calibration"),
            _metadata(metadata, "normalisation"),
            _recipe(signal, session),
            solver_value(result),
        ),
        beamtime=_group_key(metadata, "beamtime"),
        sample=_group_key(metadata, "sample"),
    )


def project_records(
    session: ProjectSession, runs: Sequence[ContentHash]
) -> tuple[tuple[RunRecord, ...], tuple[AuditNote, ...]]:
    """Extract the records of the given runs of a bound project, in the given order.

    Args:
        session (ProjectSession): The project.
        runs (Sequence[ContentHash]): Stored fit results in run order.

    Returns:
        tuple[tuple[RunRecord, ...], tuple[AuditNote, ...]]: The records, and one note per run
            left out.
    """
    records: list[RunRecord] = []
    notes: list[AuditNote] = []
    for run in runs:
        found = run_record(session, run)
        if isinstance(found, RunRecord):
            records.append(found)
        else:
            notes.append(found)
    return tuple(records), tuple(notes)


def audit_consistency(session: ProjectSession, runs: Sequence[ContentHash]) -> ConsistencyAudit:
    """Audit the given runs of a bound project for method breaks.

    Args:
        session (ProjectSession): The project.
        runs (Sequence[ContentHash]): Stored fit results in run order.

    Returns:
        ConsistencyAudit: Scope ``project``; runs that are not committed fits are notes.
    """
    records, notes = project_records(session, runs)
    return audit_records(records, notes=notes)
