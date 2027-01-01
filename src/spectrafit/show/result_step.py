"""Show a stored result of the bound project: ``sf show result``, ``sf.result`` and the MCP tool.

A stored result (`ModelledResult`) holds the numbers of a fit but not its warnings, derived
quantities or some of its checks. The view therefore runs the recorded fit step again on the
stored signals and gives its result only if it makes the stored result again, by the rule a replay
uses (`same_values`), so every door writes it with the words it uses directly after a fit. What a
stored result does not hold (warnings, derived quantities, statistics, robust errors) is that of
the run. Nothing is stored or logged.

A result is named by a signal label, by a file it was read from (its project path or its name) or
by its content id. Without a name it is the one stored last: the run ledger is append-only, so its
order is the order the results were stored in.

A stored result cannot be read when its file or that of a signal it was fitted from is missing,
cut off or changed, or holds another object; so the bytes are checked against the id, and the type
a file claims is not believed. A newest result that cannot be read is never replaced by an older
one, a name that may mean such a result is refused, and every shown result says how many there are.
What a lost result was fitted from is read from the operation log.
"""

import logging
import re
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import ClassVar, Final, Literal, Self, override

from pydantic import BaseModel, ConfigDict, Field

from spectrafit.assess.profile import fit_profile_notes
from spectrafit.errors import KEPT, LogError, SchemaError, SpectraFitError
from spectrafit.fitting.autocorrelation import untested_text
from spectrafit.fitting.dependency import (
    dependency_text,
    parameter_dependencies,
    with_dependency,
)
from spectrafit.fitting.fit_step import Fit
from spectrafit.fitting.sigma_policy import (
    ROBUST_NOTE,
    parameter_text,
    robust_text,
    tied_parameters,
    with_robust,
)
from spectrafit.fitting.spectrum_names import short_id, with_labels
from spectrafit.fitting.summary import FitStatistics, fit_statistics, spectrum_lines
from spectrafit.fitting.types import (
    DEPENDENCIES_TEXT,
    DerivedQuantity,
    FitError,
    FitResult,
    FitSettings,
    JointFitResult,
    ParameterDependency,
    ShownWarning,
)
from spectrafit.model.components import FitModel
from spectrafit.project.document_index import DocumentRecord, records_with_inputs
from spectrafit.project.hashing import ContentHash
from spectrafit.project.labels import LabelIndexError, LabelledSignal, labelled_signals
from spectrafit.project.operation_log import Operation
from spectrafit.project.recipe import LineageError, step_class
from spectrafit.project.registry import REGISTRY
from spectrafit.project.replay_artefact import same_values
from spectrafit.project.session import ProjectBindingError, ProjectSession
from spectrafit.project.staleness import RunState, StateOfRun, lineages, makers_in, states_of
from spectrafit.project.store import StoreError
from spectrafit.project.tiers import (
    DerivedTable,
    ModelledResult,
    ParameterValue,
    PreparedSignal,
    RawSignal,
)
from spectrafit.steps import Door, Effect, FetchDocument, Step, Unit, register_step, run_step

_LISTED: Final = 12
"""The most names a message lists."""
_LOG: Final = logging.getLogger(__name__)
_CONTENT_ID: Final = re.compile(r"sha256:[0-9a-f]{64}")
_ULID_DIGITS: Final = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_REFIT: Final = (
    "fit the signal again with sf fit fit --source <label> --model <model> (sf fit joint for a "
    "joint fit) and store it with the command the fit names: sf project commit --target <result_id>"
)
"""How to get a result of this version; both commands are tested."""


class StoredResultError(SpectraFitError, LookupError):
    """The project has no stored result, or none answers to the name."""


class AmbiguousResultError(SpectraFitError, LookupError):
    """The name means stored results of different signals."""


class UnreproducedResultError(SpectraFitError, ValueError):
    """This version cannot make a stored result again, so it shows none of it."""


class UnreadableResultError(SpectraFitError, OSError):
    """A stored run that decides what a name means is missing or damaged."""


class FittedSignal(BaseModel):
    """What a user knows a fitted signal by.

    Attributes:
        path (str): The project-relative file it was read from.
        label (str | None): Its label; None for a file without a header line.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    label: str | None = None

    def text(self) -> str:
        """Write the signal for a reader.

        Returns:
            str: ``'<label>' from <file>``, or the file alone without a label.
        """
        return self.path if self.label is None else f"'{self.label}' from {self.path}"


class StoredFit(BaseModel):
    """A stored result with what the fit that makes it tells a user.

    The JSON holds the stored numbers, the warnings and, in ``notes``, the lines of the text that
    have no field of their own. It holds no data: the schema of a whole fit result would take more
    of the MCP tool list than it has left.

    Attributes:
        content_id (ContentHash): The stored result's content id.
        kind (Literal['single fit', 'joint fit']): What made it.
        stored_at (str): When it was stored last, UTC, ISO 8601 to the second.
        signals (tuple[FittedSignal, ...]): The signals it was fitted from, in the fit's order.
        stored_results (int): How many results the name chose from: the stored results of the
            project without a name, else those of the named signal.
        unreadable_results (int): How many other stored results of the project cannot be read.
        named (bool): True when the result was asked for by a name.
        run_state (RunState): ``stale`` when an input was superseded, else what
            ``sf project run-states`` says of it.
        superseded_by (ContentHash | None): The document that took its place, if one did.
        parameters (tuple[ParameterValue, ...]): The stored parameters with value, sigma or the
            reason there is none, and unit.
        derived (tuple[DerivedQuantity, ...]): Height, area and FWHM of each peak.
        statistics (FitStatistics): The fit as a whole.
        warnings (tuple[ShownWarning, ...]): What the fit warned of, as directly after it.
        dependencies (tuple[ParameterDependency, ...]): How strongly each parameter depends on the
            others that show an error, as in the JSON of a fit; worked out from the fit.
        notes (tuple[str, ...]): The lines of the text about robust errors, tied parameters, the
            noise and spectra of a joint fit, untested residual correlation and profile intervals.
        fit (FitResult | JointFitResult | None): The fit, run again from its recorded step, for
            Python; it is left out of the JSON and is None in a model read from JSON.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content_id: ContentHash
    kind: Literal["single fit", "joint fit"]
    stored_at: str
    signals: tuple[FittedSignal, ...] = Field(min_length=1)
    stored_results: int = Field(ge=1)
    unreadable_results: int = Field(default=0, ge=0)
    named: bool
    run_state: RunState
    superseded_by: ContentHash | None
    parameters: tuple[ParameterValue, ...] = Field(min_length=1)
    derived: tuple[DerivedQuantity, ...]
    statistics: FitStatistics
    warnings: tuple[ShownWarning, ...]
    dependencies: tuple[ParameterDependency, ...] = Field(default=(), description=DEPENDENCIES_TEXT)
    notes: tuple[str, ...]
    fit: FitResult | JointFitResult | None = Field(default=None, exclude=True)

    def lines(self) -> list[str]:
        """Say which result this is, for the reader of a door without JSON.

        No hash is written.

        Returns:
            list[str]: The fitted signals; the kind and time of the result; a mark if it was
                superseded or its inputs were; how many other results cannot be read, if any;
                where there was more than one result to choose from, that the newest is shown.
        """
        lines = [
            f"fit of {'; '.join(signal.text() for signal in self.signals)}",
            f"{self.kind} stored {self.stored_at}; --json and sf.result give its content_id",
        ]
        if self.superseded_by is not None:
            lines.append("SUPERSEDED: a later result took the place of this one")
        elif self.run_state == "stale":
            lines.append("STALE: an input was superseded; these numbers are of the replaced data")
        if self.unreadable_results:
            many = "" if self.unreadable_results == 1 else "s"
            lines.append(
                f"{self.unreadable_results} stored result{many} of this project cannot be read "
                "(missing or damaged)"
            )
        if self.stored_results == 1:
            return lines
        count = f"the newest of {self.stored_results} stored results"
        if self.named:
            return [*lines, f"{count} of this signal"]
        return [*lines, f"{count}; a target, such as a label or a file, shows another"]


class _RawSource(BaseModel):
    """A raw signal a stored result was fitted from.

    Attributes:
        content_id (ContentHash): The raw signal.
        file_sha256 (ContentHash | None): Content hash of the file it was read from; None where
            the raw signal itself is lost.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content_id: ContentHash
    file_sha256: ContentHash | None


class _Known(BaseModel):
    """What the signals of a stored result are known by.

    Attributes:
        content_id (ContentHash): The result's content id.
        signals (tuple[FittedSignal, ...]): Its signals, in the order of its parents.
        sources (tuple[_RawSource, ...]): The raw signal behind each entry of ``signals``.
        stored_at (str): When it was stored last, UTC, ISO 8601 to the second.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content_id: ContentHash
    signals: tuple[FittedSignal, ...]
    sources: tuple[_RawSource, ...]
    stored_at: str

    def which(self) -> str:
        """Name the result for a message.

        Returns:
            str: ``the stored result of <signals> (<content id>)``.
        """
        signals = "; ".join(signal.text() for signal in self.signals)
        return f"the stored result of {signals} ({self.content_id})"

    def names(self) -> frozenset[str]:
        """List every name the result answers to.

        Returns:
            frozenset[str]: Its content id, and each signal's label, file path and file name.
        """
        found = {str(self.content_id)}
        for signal in self.signals:
            found |= {signal.path, PurePosixPath(signal.path).name}
            found |= set() if signal.label is None else {signal.label}
        return frozenset(found)

    def same_signal(self, other: Self) -> bool:
        """Tell whether another result is one of the same signal.

        Args:
            other (Self): The other result.

        Returns:
            bool: True for one raw signal, and for one label and file whose content changed in
                between. Two raw signals of one file content are two columns, so not the same;
                nor is a lost raw signal, whose file content nobody knows.
        """
        if self.signals != other.signals:
            return False
        if [s.content_id for s in self.sources] == [s.content_id for s in other.sources]:
            return True
        mine, others = ([s.file_sha256 for s in known.sources] for known in (self, other))
        return None not in {*mine, *others} and mine != others


class _Stored(BaseModel):
    """A stored result that can be read.

    Attributes:
        known (_Known): What its signals are known by.
        result (ModelledResult): The stored result.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    known: _Known
    result: ModelledResult

    def kind(self) -> Literal["single fit", "joint fit"]:
        """Name what made the result.

        Returns:
            Literal['single fit', 'joint fit']: A joint fit is the one that stores spectra.
        """
        return "joint fit" if self.result.spectra else "single fit"

    def described(self) -> str:
        """Write the result for a list of candidates: its id, kind, signals and time.

        Returns:
            str: The description.
        """
        known = self.known
        signals = "; ".join(signal.text() for signal in known.signals)
        return f"{known.content_id} ({self.kind()} of {signals}, stored {known.stored_at})"


class _Run(BaseModel):
    """The latest stored entry of one document in the run ledger.

    Attributes:
        content_id (ContentHash): The document.
        stored_at (str): When it was stored last, UTC, ISO 8601 to the second.
        readable (bool): False when its object or one it was made from is missing or damaged.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content_id: ContentHash
    stored_at: str
    readable: bool


def _time_of(run_id: str) -> str:
    """Read the time a ULID was made.

    Args:
        run_id (str): The ULID; its first ten characters are milliseconds since the epoch.

    Returns:
        str: UTC, ISO 8601 to the second.
    """
    milliseconds = 0
    for digit in run_id[:10]:
        milliseconds = milliseconds * len(_ULID_DIGITS) + _ULID_DIGITS.index(digit)
    return datetime.fromtimestamp(milliseconds / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_whole(content_id: str, records: Mapping[str, DocumentRecord | None]) -> bool:
    """Tell whether a stored fit result and all signals behind it can be read.

    Args:
        content_id (str): The result.
        records (Mapping[str, DocumentRecord | None]): The records of the result and of
            everything it was made from; None for an object that cannot be read.

    Returns:
        bool: False if one of them cannot be read.
    """
    waiting = [content_id]
    while waiting:
        record = records[waiting.pop()]
        if record is None:
            return False
        waiting += record.parents
    return True


def _makes_no_fit(line: Operation | None) -> bool:
    """Tell whether the step that made a lost object is known and is no fit.

    Args:
        line (Operation | None): The line of the operation log that made it, if there is one.

    Returns:
        bool: False also where nobody knows the step: the object may be a fit result.
    """
    if line is None:
        return False
    try:
        return step_class(line.kind).output_model not in {FitResult, JointFitResult}
    except LineageError:
        return False


def _runs(session: ProjectSession) -> tuple[_Run, ...]:
    """List the stored fit results of a project, the one stored last at the end.

    A stored object that cannot be read stays in the list unless the log says that no fit made it.

    Args:
        session (ProjectSession): The bound project.

    Returns:
        tuple[_Run, ...]: Each result once, at the place of its latest commit.
    """
    stored: dict[ContentHash, str] = {}
    for entry in session.runs.entries():
        if entry.stored and entry.content_id is not None:
            stored.pop(entry.content_id, None)
            stored[entry.content_id] = _time_of(entry.run_id)
    records = records_with_inputs(session, stored)
    lost = any(records[content_id] is None for content_id in stored)
    makers = makers_in(session.operations.entries()) if lost else {}
    runs: list[_Run] = []
    for content_id, stored_at in stored.items():
        record = records[content_id]
        other = (
            _makes_no_fit(makers.get(content_id))
            if record is None
            else record.doc_type != ModelledResult.DOC_TYPE
        )
        if not other:
            whole = _is_whole(content_id, records)
            runs.append(_Run(content_id=content_id, stored_at=stored_at, readable=whole))
    return tuple(runs)


def is_newest_result(session: ProjectSession, content_id: ContentHash) -> bool:
    """Say whether ``sf show result`` without a target shows this result.

    Args:
        session (ProjectSession): The bound project.
        content_id (ContentHash): A stored document.

    Returns:
        bool: True if it is the result of a fit stored last and can be read; False for every
            other document, such as a prepared signal.
    """
    runs = _runs(session)
    if not runs or runs[-1].content_id != content_id or not runs[-1].readable:
        return False
    return not _makes_no_fit(makers_in(session.operations.entries()).get(content_id))


def _raw_signals(
    session: ProjectSession, content_id: ContentHash
) -> tuple[tuple[ContentHash, RawSignal], ...]:
    """Follow the parents of a stored document to the raw signals it was made from.

    Args:
        session (ProjectSession): The bound project.
        content_id (ContentHash): A fitted signal.

    Returns:
        tuple[tuple[ContentHash, RawSignal], ...]: Each raw signal once, with its content id.
    """
    found: dict[ContentHash, RawSignal] = {}
    visited: set[ContentHash] = set()
    waiting = [content_id]
    while waiting:
        node = waiting.pop()
        if node in visited:
            continue
        visited.add(node)
        document = session.store.fetch(node, REGISTRY)
        if isinstance(document, RawSignal):
            found[node] = document
        elif isinstance(document, PreparedSignal | DerivedTable):
            waiting += reversed(document.parents)
    return tuple(found.items())


type Labels = Mapping[str, LabelledSignal]
"""The labelled signals of a project, by content id."""


def _label(labels: Labels, content_id: str) -> str | None:
    """Give the label of a raw signal.

    Args:
        labels (Labels): The labelled signals, by content id.
        content_id (str): The raw signal.

    Returns:
        str | None: The label; None for a signal without one.
    """
    found = labels.get(content_id)
    return None if found is None else found.label


def _stored(session: ProjectSession, run: _Run, labels: Labels) -> _Stored:
    """Read a stored result with the labels and files of its signals.

    Args:
        session (ProjectSession): The bound project.
        run (_Run): The result in the run ledger.
        labels (Labels): The labelled signals, by content id.

    Returns:
        _Stored: The result and what it is known by.

    Raises:
        StoredResultError: The id is no fit result of the project.
    """
    content_id = run.content_id
    result = session.fetch(content_id)
    if not isinstance(result, ModelledResult):
        problem = "the run ledger names a result that is no fit result"
        raise StoredResultError(problem, "name a fit result of the project")
    raws = tuple(raw for parent in result.parents for raw in _raw_signals(session, parent))
    known = _Known(
        content_id=content_id,
        signals=tuple(
            FittedSignal(path=raw.source.path, label=_label(labels, raw_id)) for raw_id, raw in raws
        ),
        sources=tuple(
            _RawSource(content_id=raw_id, file_sha256=raw.source.sha256) for raw_id, raw in raws
        ),
        stored_at=run.stored_at,
    )
    return _Stored(known=known, result=result)


def _read(session: ProjectSession, run: _Run, labels: Labels) -> _Stored | None:
    """Read a stored result, if it can be read.

    Args:
        session (ProjectSession): The bound project.
        run (_Run): The result in the run ledger.
        labels (Labels): The labelled signals, by content id.

    Returns:
        _Stored | None: The result; None if it or a signal it was fitted from is missing or
            damaged.
    """
    if not run.readable:
        return None
    try:
        return _stored(session, run, labels)
    except (StoreError, SchemaError, LineageError) as error:
        _LOG.warning("a stored result cannot be read: %s", error, extra=KEPT)
        return None


def _root(
    session: ProjectSession, content_id: ContentHash, labels: Labels
) -> tuple[FittedSignal, _RawSource] | None:
    """Say what a raw signal behind a lost result is known by.

    Args:
        session (ProjectSession): The bound project.
        content_id (ContentHash): The raw signal.
        labels (Labels): The labelled signals, by content id.

    Returns:
        tuple[FittedSignal, _RawSource] | None: Its label and file from the signal, or from the
            label index where the signal is lost too; None where neither has it.
    """
    try:
        document = session.store.fetch(content_id, REGISTRY)
    except (StoreError, SchemaError):
        document = None
    entry = labels.get(content_id)
    if isinstance(document, RawSignal):
        path, sha256 = document.source.path, document.source.sha256
    elif entry is not None:
        path, sha256 = entry.path, None
    else:
        return None
    return (
        FittedSignal(path=path, label=_label(labels, content_id)),
        _RawSource(content_id=content_id, file_sha256=sha256),
    )


def _lost(session: ProjectSession, run: _Run, labels: Labels) -> _Known | None:
    """Find out what the signals of a result that cannot be read are known by.

    The operation log names the inputs of the step that made it, so the result itself is not
    needed.

    Args:
        session (ProjectSession): The bound project.
        run (_Run): The result in the run ledger.
        labels (Labels): The labelled signals, by content id.

    Returns:
        _Known | None: What it is known by; None where a signal is not known, so that it may be
            a result of any name.
    """
    entries = session.operations.entries()
    try:
        origins = lineages(session, (run.content_id,), entries).origins
    except (StoreError, SchemaError, LineageError, LogError):
        return None
    roots: list[ContentHash] = []
    waiting = [run.content_id]
    while waiting:
        node = waiting.pop()
        parents = origins[node].parents
        if not parents and node not in roots:
            roots.append(node)
        waiting += reversed(parents)
    known = [found for root in roots if (found := _root(session, root, labels)) is not None]
    if len(known) != len(roots):
        return None
    return _Known(
        content_id=run.content_id,
        signals=tuple(signal for signal, _ in known),
        sources=tuple(source for _, source in known),
        stored_at=run.stored_at,
    )


def _listed(entries: list[str]) -> str:
    """Join names for a message, the first `_LISTED` of them.

    Args:
        entries (list[str]): The names.

    Returns:
        str: The names with commas, then how many are left out.
    """
    left = len(entries) - _LISTED
    shown = ", ".join(entries[:_LISTED])
    return shown if left <= 0 else f"{shown} and {left} more"


def _labels(session: ProjectSession, *, needed: bool) -> Labels:
    """Read the labelled signals of a project.

    Args:
        session (ProjectSession): The bound project.
        needed (bool): Whether a result is asked for by a name.

    Returns:
        Labels: The signals by content id; empty for a damaged index that no name needs, so
            that it never costs the numbers of the newest result.

    Raises:
        LabelIndexError: The index is damaged and a name needs it.
    """
    try:
        return {signal.content_id: signal for signal in labelled_signals(session)}
    except LabelIndexError as error:
        if needed:
            raise
        _LOG.warning("the newest result is shown without labels: %s", error, extra=KEPT)
        nothing: dict[str, LabelledSignal] = {}
        return nothing


def _different_signals(matches: list[_Stored]) -> list[_Stored]:
    """Pick one result for each signal a name means, where it means more than one.

    Results of one label and file are one signal read again after the file changed, or fitted
    again. They are different signals where their labels or files differ, and where one and the
    same file content gave two raw signals, as two columns without a header do.

    Args:
        matches (list[_Stored]): The results that answer to the name.

    Returns:
        list[_Stored]: One result per raw signal source; empty where all are one signal.
    """
    by_source = {found.known.sources: found for found in matches}
    names = {found.known.signals for found in matches}
    contents = {tuple(source.file_sha256 for source in sources) for sources in by_source}
    if len(names) == 1 and len(contents) == len(by_source):
        return []
    return list(by_source.values())


def _unreadable(run: _Run, instead: _Stored | None) -> UnreadableResultError:
    """Say that a stored run cannot be read, and how to show another result.

    Args:
        run (_Run): The run.
        instead (_Stored | None): The newest result that can be read, if any.

    Returns:
        UnreadableResultError: The error.
    """
    problem = (
        f"the result {run.content_id}, stored {run.stored_at}, cannot be read (missing or "
        "damaged), so no older one is shown in its place"
    )
    next_step = "restore it from version control or a backup"
    if instead is not None:
        next_step += (
            ", or show the newest result that can be read with "
            f"sf show result --target {instead.known.content_id}"
        )
    return UnreadableResultError(problem, next_step)


def _maybe_meant(
    target: str, run: _Run, known: _Known | None, instead: _Stored
) -> UnreadableResultError:
    """Say that a name may mean a result that cannot be read.

    Args:
        target (str): The name.
        run (_Run): The result that cannot be read.
        known (_Known | None): What its signals are known by; None where nobody knows.
        instead (_Stored): The newest result of the name that can be read.

    Returns:
        UnreadableResultError: The error.
    """
    of = (
        "a signal nobody knows"
        if known is None
        else "; ".join(signal.text() for signal in known.signals)
    )
    problem = (
        f"{target!r} may mean the result {run.content_id} of {of}, stored {run.stored_at}, which "
        "cannot be read (missing or damaged), so none is shown"
    )
    next_step = (
        "restore it from version control or a backup, or show the newest result of the name that "
        f"can be read with sf show result --target {instead.known.content_id}"
    )
    return UnreadableResultError(problem, next_step)


class _Choice(BaseModel):
    """The result a target means.

    Attributes:
        found (_Stored): The result.
        stored_results (int): How many results that can be read it was chosen from.
        unreadable_results (int): How many stored results of the project cannot be read.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    found: _Stored
    stored_results: int
    unreadable_results: int


def _newest(session: ProjectSession, runs: tuple[_Run, ...], labels: Labels) -> _Choice:
    """Give the result stored last.

    Args:
        session (ProjectSession): The bound project.
        runs (tuple[_Run, ...]): The stored results, not empty.
        labels (Labels): The labelled signals, by content id.

    Returns:
        _Choice: The result, chosen from every result that can be read.

    Raises:
        UnreadableResultError: The result stored last cannot be read.
    """  # noqa: DOC501, DOC502  # UnreadableResultError is built by _unreadable
    last = runs[-1]
    found = _read(session, last, labels)
    if found is not None:
        readable = sum(run.readable for run in runs)
        return _Choice(
            found=found, stored_results=readable, unreadable_results=len(runs) - readable
        )
    older = (_read(session, run, labels) for run in reversed(runs[:-1]))
    raise _unreadable(last, next((one for one in older if one is not None), None))


def _by_id(session: ProjectSession, runs: tuple[_Run, ...], target: str, labels: Labels) -> _Choice:
    """Give the result with a content id; no other result is read.

    Args:
        session (ProjectSession): The bound project.
        runs (tuple[_Run, ...]): The stored results.
        target (str): The content id.
        labels (Labels): The labelled signals, by content id.

    Returns:
        _Choice: The result, chosen from itself alone.

    Raises:
        StoredResultError: No stored result has the id.
        UnreadableResultError: It cannot be read.
    """  # noqa: DOC501, DOC502  # UnreadableResultError is built by _unreadable
    for run in runs:
        if run.content_id == target:
            found = _read(session, run, labels)
            if found is None:
                raise _unreadable(run, None)
            lost = sum(not other.readable for other in runs)
            return _Choice(found=found, stored_results=1, unreadable_results=lost)
    problem = f"no stored result has the content id {target}"
    raise StoredResultError(problem, "take no target for the newest, or a label or a file")


def _named(session: ProjectSession, runs: tuple[_Run, ...], target: str, labels: Labels) -> _Choice:
    """Give the newest result of the one signal a label or file name means.

    A result that cannot be read stands in the way where the name may mean it, unless it is an
    older result of the same signal, and where nothing that can be read answers to the name.

    Args:
        session (ProjectSession): The bound project.
        runs (tuple[_Run, ...]): The stored results.
        target (str): The name.
        labels (Labels): The labelled signals, by content id.

    Returns:
        _Choice: The result, chosen from those that answer to the name.

    Raises:
        StoredResultError: No result answers to the name.
        AmbiguousResultError: The name means results of different signals.
        UnreadableResultError: A result that cannot be read may be the one that is meant.
    """  # noqa: DOC501, DOC502  # UnreadableResultError is built by _unreadable, _maybe_meant
    read = [(run, _read(session, run, labels)) for run in runs]
    matches = [found for _, found in read if found is not None and target in found.known.names()]
    last = next((found for _, found in reversed(read) if found is not None), None)
    for run, found in reversed(read):
        if matches and found == matches[-1]:
            break
        if found is None:
            known = _lost(session, run, labels) if matches else None
            if known is None or target in known.names():
                raise _unreadable(run, matches[-1] if matches else last)
    if not matches:
        others = dict.fromkeys(
            name
            for _, found in read
            if found is not None
            for signal in found.known.signals
            for name in (signal.label, signal.path)
            if name is not None
        )
        problem = (
            f"no stored result has the name {target!r}; the names are: {_listed(list(others))}; "
            "a batch (run_selection) stores no result, so it cannot be shown here: its table is "
            "the ResultsTable it returned in Python"
        )
        raise StoredResultError(problem, "pass one of these as the target, or none for the newest")
    different = _different_signals(matches)
    if different:
        listed = _listed([found.described() for found in different])
        problem = f"{target!r} names {len(different)} different stored results: {listed}"
        raise AmbiguousResultError(
            problem, f"show one with sf show result --target {different[-1].known.content_id}"
        )
    lost = [run for run, found in read if found is None]
    for run in reversed(lost):
        known = _lost(session, run, labels)
        if known is None or (
            target in known.names() and not all(known.same_signal(found.known) for found in matches)
        ):
            raise _maybe_meant(target, run, known, matches[-1])
    return _Choice(found=matches[-1], stored_results=len(matches), unreadable_results=len(lost))


def _select(session: ProjectSession, target: str) -> _Choice:
    """Choose the result a name means.

    Args:
        session (ProjectSession): The bound project.
        target (str): A label, a file, a content id, or empty for the result stored last.

    Returns:
        _Choice: The result, and how many results there are beside it. Each one that cannot be
            read is logged with its content id, except where the target is an id itself.

    Raises:
        StoredResultError: No result is stored or none answers to the name.
    """  # the other errors are raised by _newest, _by_id and _named
    runs = _runs(session)
    if not runs:
        problem = (
            "the project has no stored result (a batch, run_selection, stores none: its table is "
            "the ResultsTable it returned in Python)"
        )
        next_step = (
            "fit a signal with sf fit fit --source <label> --model <model> and store it with the "
            "command the fit names: sf project commit --target <result_id>, or let sf watch fill "
            "the project"
        )
        raise StoredResultError(problem, next_step)
    by_id = _CONTENT_ID.fullmatch(target) is not None
    labels = _labels(session, needed=bool(target) and not by_id)
    if by_id:
        return _by_id(session, runs, target, labels)
    choice = _named(session, runs, target, labels) if target else _newest(session, runs, labels)
    for run in runs:
        if not run.readable:
            _LOG.warning(
                "a stored result cannot be read: %s, stored %s (missing or damaged)",
                run.content_id,
                run.stored_at,
                extra=KEPT,
            )
    return choice


class StoredChoice(BaseModel):
    """The stored result a name means, for a step that works on it.

    Attributes:
        content_id (ContentHash): The result's content id.
        signals (tuple[FittedSignal, ...]): The signals it was fitted from, in the fit's order.
        value_label (str | None): What the fitted values are called: the label of the signal, if
            the fit read that signal as it came from the file. None without a label, and for a
            prepared signal, whose values may be another quantity than those of its file.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content_id: ContentHash
    signals: tuple[FittedSignal, ...] = Field(min_length=1)
    value_label: str | None


def stored_choice(session: ProjectSession, target: str) -> StoredChoice:
    """Choose a stored result by the rules of ``sf show result``, without fitting it again.

    Args:
        session (ProjectSession): The bound project.
        target (str): A label, a file, a content id, or empty for the result stored last.

    Returns:
        StoredChoice: The result; the errors of a name that means none or several are those of
            ``sf show result``.
    """
    found = _select(session, target).found
    known = found.known
    as_read = found.result.parents == tuple(source.content_id for source in known.sources)
    return StoredChoice(
        content_id=known.content_id,
        signals=known.signals,
        value_label=known.signals[0].label if as_read else None,
    )


def _refused_now(known: _Known, error: FitError) -> tuple[str, str]:
    """Say that this version refuses a fit whose result an earlier version stored.

    Args:
        known (_Known): What the signals of the stored result are known by.
        error (FitError): Why the fit is refused.

    Returns:
        tuple[str, str]: That it is a stored result, where its numbers are and why it is refused;
            and what to do.
    """
    names = _signal_texts(known)
    problem = (
        f"this version refuses the fit of {known.which()}; "
        "its numbers are still in the project (project.fetch(result_id).parameters in Python): "
        f"{error.problem}"
    )
    next_step = f"{error.next_step}, then {_REFIT}"
    return with_labels(problem, names), with_labels(next_step, names)


@contextmanager
def refit_of_stored(
    session: ProjectSession,
    target: str,
    *,
    asked: tuple[FitModel, FitSettings] | None = None,
) -> Generator[None]:
    """Tell a refused fit of a stored result apart from a refused new fit.

    A report, a longhand export and a closed report fit a stored result again. The engine of this
    version can refuse a fit that an earlier one accepted, and its message alone reads as if the
    user had just asked for a wrong fit.

    Args:
        session (ProjectSession): The bound project.
        target (str): The content id of the result that is fitted again.
        asked (tuple[FitModel, FitSettings] | None): The model and the settings where the caller
            was given them. Unless they are those of the recorded step, the fit is another one.

    Yields:
        None: While the fit runs.

    Raises:
        UnreproducedResultError: The engine refused the recorded fit of a stored result.
        FitError: The engine refused another fit, or the result is not stored in the project.
    """
    try:
        yield
    except FitError as error:
        known = _refitted(session, target, asked)
        if known is None:
            raise
        raise UnreproducedResultError(*_refused_now(known, error)) from error


def _refitted(
    session: ProjectSession, target: str, asked: tuple[FitModel, FitSettings] | None
) -> _Known | None:
    """Find the stored result whose recorded fit was run again.

    Args:
        session (ProjectSession): The bound project.
        target (str): The content id of the result.
        asked (tuple[FitModel, FitSettings] | None): The model and settings the caller was given.

    Returns:
        _Known | None: What its signals are known by; None where it is not stored or cannot be read
            back, so that the refusal itself stays, or the fit is not its recorded step.
    """
    try:
        found = _by_id(session, _runs(session), target, _labels(session, needed=False)).found
        step = session.workspace.step(found.result.operation.digest)
    except SpectraFitError:
        return None
    if asked is not None and not (isinstance(step, Fit) and (step.model, step.settings) == asked):
        return None
    return found.known


def _fitted_again(
    session: ProjectSession, found: _Stored, door: Door
) -> FitResult | JointFitResult:
    """Run the recorded step of a stored fit result and require the stored result.

    Args:
        session (ProjectSession): The bound project.
        found (_Stored): The stored result.
        door (Door): The door that called; passed on to the step.

    Returns:
        FitResult | JointFitResult: The fit, as its step returns it.

    Raises:
        UnreproducedResultError: The step is not kept, cannot be run by this version, is no fit
            step, is refused by the engine or does not make the stored result.
    """
    which = found.known.which()
    try:
        step = session.workspace.step(found.result.operation.digest)
    except LineageError as error:
        problem = (
            f"this version cannot run the step that made {which}: it was made with an earlier "
            "calculation, or its step is not installed; nothing is shown"
        )
        raise UnreproducedResultError(problem, _REFIT) from error
    if step is None:
        problem = f"the step that made {which} is not kept, so its warnings cannot be shown"
        raise UnreproducedResultError(problem, _REFIT)
    output = type(step).output_model
    if output is FitResult:
        model: type[FitResult | JointFitResult] = FitResult
    elif output is JointFitResult:
        model = JointFitResult
    else:
        problem = f"{which} was made by {step.kind}, which is no fit"
        raise UnreproducedResultError(problem, "name a result of a fit")
    try:
        fit = run_step(step, model, session.fetch, door=door)
    except FitError as error:
        raise UnreproducedResultError(*_refused_now(found.known, error)) from error
    if fit.result is None or not same_values(found.result, fit.result):
        problem = f"this version does not make {which} again: the fit differs, so nothing is shown"
        raise UnreproducedResultError(problem, _REFIT)
    return fit


def _signal_texts(known: _Known) -> dict[str, str]:
    """Name each labelled signal of a result, for the lines that show the start of its id.

    Args:
        known (_Known): What the signals of the result are known by.

    Returns:
        dict[str, str]: ``'<label>' from <file>`` by `short_id`. A signal without a label is left
            out and keeps its id, since two columns of one file would get the same name.
    """
    pairs = zip(known.sources, known.signals, strict=True)
    return {
        short_id(source.content_id): signal.text()
        for source, signal in pairs
        if signal.label is not None
    }


def _notes(fit: FitResult | JointFitResult, names: Mapping[str, str]) -> tuple[str, ...]:
    """Write the lines of a fit's text that no field of a `StoredFit` holds.

    Args:
        fit (FitResult | JointFitResult): The fit.
        names (Mapping[str, str]): The names of its signals by `short_id`; a spectrum is named by
            them as the text of the command names it.

    Returns:
        tuple[str, ...]: The joint noise model and spectra; the parameter lines with a robust error
            or a tie, and what the robust error is; untested residual correlation; profile
            intervals and the call that profiles.
    """
    units, tied = fit.parameter_units, tied_parameters(fit)
    head: list[str] = []
    beside: list[str] = []
    depends = parameter_dependencies(fit)
    for p, entry in zip(fit.outcome.parameters, depends, strict=True):
        decided, unit, tie = fit.sigmas.of(p.name), units.get(p.name, ""), tied.get(p.name)
        robust = robust_text(p.value, decided.robust, unit, tied_to=tie)
        if robust is not None or tie is not None:
            text = parameter_text(p.value, decided, unit, tied_to=tie)
            shown = with_dependency(with_robust(text, robust), dependency_text(entry, tied_to=tie))
            beside.append(f"  {p.name}: {shown}")
    if any(entry.robust is not None for entry in fit.sigmas.parameters):
        beside.append(ROBUST_NOTE)
    after: list[str] = []
    if isinstance(fit, JointFitResult):
        head, after = spectrum_lines(fit)
    else:
        told = untested_text(fit.residual_correlation)
        after = [] if told is None else [f"residual correlation: {told}"]
        profiled = fit_profile_notes(fit)
        after += [*profiled.interval_lines, *profiled.next_lines]
    return tuple(with_labels(line, names) for line in (*head, *beside, *after))


def _state(session: ProjectSession, content_id: ContentHash) -> StateOfRun:
    """Say whether a result or an input of it was superseded, as ``sf project run-states`` does.

    Args:
        session (ProjectSession): The bound project.
        content_id (ContentHash): The result.

    Returns:
        StateOfRun: Its state.
    """
    entries = session.operations.entries()
    found = lineages(session, (content_id,), entries).traced()
    return states_of(found.origins, found.successors)[content_id]


def _session(fetch: FetchDocument | None) -> ProjectSession:
    """Give the bound project a step was started in.

    Args:
        fetch (FetchDocument | None): The bound session's fetch.

    Returns:
        ProjectSession: The session.

    Raises:
        ProjectBindingError: If no bound session's fetch was passed.
    """
    session = getattr(fetch, "__self__", None)
    if not isinstance(session, ProjectSession):
        problem = "a stored result is shown from a project, and none is bound"
        raise ProjectBindingError(
            problem,
            "pass --project <folder> or set SPECTRAFIT_PROJECT; in Python pass the project of "
            "sf.open_project",
        )
    return session


@register_step
class ShowStoredResult(Step):
    """Show a stored result of the bound project; a view, it writes nothing.

    Attributes:
        unit (ClassVar[Unit]): Show.
        kind (ClassVar[str]): ``result``.
        summary (ClassVar[str]): The tool description.
        output_model (ClassVar[type[BaseModel]]): `StoredFit`.
        effect (ClassVar[Effect]): `view`.
        target (str): A signal label, a file (project path or name) or the content id of a
            result; empty for the result stored last.
    """

    unit: ClassVar[Unit] = "show"
    kind: ClassVar[str] = "result"
    summary: ClassVar[str] = (
        "Show a stored result of the bound project with its parameters, errors, statistics and "
        "warnings. --target names a signal label or a file; without it, the newest result."
    )
    output_model: ClassVar[type[BaseModel]] = StoredFit
    effect: ClassVar[Effect] = "view"

    target: str = ""

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> StoredFit:
        """Find the named result and fit it again.

        Args:
            fetch (FetchDocument | None): The bound session's fetch; it names the project.
            door (Door): The door that called.

        Returns:
            StoredFit: The result and its fit.
        """
        session = _session(fetch)
        choice = _select(session, self.target)
        found, known = choice.found, choice.found.known
        fit = _fitted_again(session, found, door)
        state = _state(session, known.content_id)
        return StoredFit(
            content_id=known.content_id,
            kind=found.kind(),
            stored_at=known.stored_at,
            run_state=state.state,
            superseded_by=state.superseded_by,
            signals=known.signals,
            stored_results=choice.stored_results,
            unreadable_results=choice.unreadable_results,
            named=bool(self.target),
            parameters=found.result.parameters,
            derived=fit.derived,
            statistics=fit_statistics(fit),
            warnings=fit.shown_warnings,
            dependencies=parameter_dependencies(fit),
            notes=_notes(fit, _signal_texts(known)),
            fit=fit,
        )
