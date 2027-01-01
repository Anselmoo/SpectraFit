"""Name a stored signal by its label instead of its content id, in every door.

A read under a header gives each signal its column's header cell as a label, or ``column_<n>``
(1-based) where that cell is no label a ``source`` takes, so a door never names a step
the fit refuses and never prints a hash. The label is no part of the signal, so content ids
and replay do not depend on it: a read's commit records each label in the project's label
index, ``.spectrafit/labels.jsonl``. A step's ``source`` takes a
label as well as a ``sha256:`` content id; `resolve_step_labels` replaces the label by the
content id of the one indexed signal that carries it, before the step runs or is hashed, so no
recorded plan, Operation or lineage ever holds a label. A label two stored signals share is
refused with each candidate's column, file and read time, never its hash; an unknown
label is refused with the labels that exist; an index that cannot be read is a `LabelIndexError`.

A name that is no label may be the file of a raw signal, by its path in the project or its name
alone, which also reaches a signal of a file without a header line. A file name that means several
stored signals is refused with the id of each, since such signals may have no other name.

Only the ``source`` of a fit, a report and a list of revisions is such a field. The other fields
that hold the id of a signal take the id alone, in Python and for an agent; the command line
replaces a label in them with `resolve_names` before it makes the step.
"""

import errno
import logging
import os
import re
from collections import Counter
from datetime import UTC, datetime
from operator import itemgetter
from pathlib import PurePosixPath
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from spectrafit.errors import KEPT, SpectraFitError, describe
from spectrafit.project.document_index import find_documents
from spectrafit.project.hashing import LABEL, ContentHash
from spectrafit.project.session import STATE_FOLDER, ProjectSession
from spectrafit.project.tiers import RawSignal
from spectrafit.schema.io import MAX_LOG_BYTES, read_capped
from spectrafit.steps import Step

LABELS_FILE: Final = "labels.jsonl"
"""The label index below the state folder: one `LabelledSignal` per line, in read order."""

_CONTENT_ID: Final = re.compile(r"^sha256:[0-9a-f]{64}$")
_LOG: Final = logging.getLogger(__name__)
_APPEND: Final = (
    os.O_WRONLY
    | os.O_APPEND
    | os.O_CREAT
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
)


class UnknownLabelError(SpectraFitError, LookupError):
    """No stored signal of the bound project carries the label, or no project is bound."""


class AmbiguousLabelError(SpectraFitError, LookupError):
    """More than one stored signal of the bound project carries the label."""


class LabelIndexError(SpectraFitError, ValueError):
    """The project's label index holds a line that is not a `LabelledSignal`."""


class LabelledSignal(BaseModel):
    """One stored signal that carries a label.

    Attributes:
        content_id (ContentHash): The signal's content id.
        label (str): Its label.
        column (int): The 1-based file column it was read from.
        path (str): The project-relative file it was read from.
        read_at (str): When it was stored, UTC, ISO 8601 to the second.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content_id: ContentHash
    label: str
    column: int = Field(ge=1)
    path: str
    read_at: str


def _index_path(project: ProjectSession) -> str:
    return os.fspath(project.project.root / STATE_FOLDER / LABELS_FILE)


def record_labels(
    project: ProjectSession,
    content_ids: tuple[str, ...],
    labels: tuple[tuple[str, int], ...],
    signals: tuple[RawSignal, ...],
) -> None:
    """Append the labels of signals a read just stored to the project's label index.

    Only a label a step's ``source`` accepts is indexed (`LABEL`, so never a hash); a signal
    without one, or already indexed, is left out. The file is opened without following a link.
    The read is committed before this runs, so an index that cannot be read or written is
    logged as a warning and the read stays committed, without labels; so are labels that
    do not pair one to one with the signals, which are not indexed at all.

    Args:
        project (ProjectSession): The bound project.
        content_ids (tuple[str, ...]): The signals' content ids, in signal order.
        labels (tuple[tuple[str, int], ...]): The label and 1-based file column of each
            signal, in the same order; empty for none.
        signals (tuple[RawSignal, ...]): The signals, for the file they were read from.
    """
    if not labels:
        return
    try:
        known = {signal.content_id for signal in labelled_signals(project)}
        now = datetime.now(UTC).isoformat(timespec="seconds")
        lines = [
            LabelledSignal(
                content_id=cid, label=label, column=column, path=signal.source.path, read_at=now
            )
            for cid, (label, column), signal in zip(content_ids, labels, signals, strict=True)
            if LABEL.fullmatch(label) and cid not in known
        ]
        if lines:
            handle = os.open(_index_path(project), _APPEND, 0o666)
            with os.fdopen(handle, "a", encoding="utf-8", newline="\n") as index:
                index.writelines(line.model_dump_json() + "\n" for line in lines)
    except (OSError, ValueError) as error:
        _LOG.warning("the read is committed but its labels were not indexed: %s", error, extra=KEPT)


def labelled_signals(project: ProjectSession) -> tuple[LabelledSignal, ...]:
    """List the indexed signals of a project, in read order; a missing index reads as empty.

    Args:
        project (ProjectSession): The bound project.

    Returns:
        tuple[LabelledSignal, ...]: One entry per labelled signal a read stored.

    Raises:
        LabelIndexError: The index is larger than `MAX_LOG_BYTES`, is not UTF-8 or holds a line that
            is no `LabelledSignal`; no entry is skipped, so a damaged index never makes a shared
            label look unique.
        OSError: The index cannot be read.
    """
    path = project.project.root / STATE_FOLDER / LABELS_FILE
    if path.is_symlink() or not path.is_file():
        return ()
    try:
        text = read_capped(path, MAX_LOG_BYTES).decode("utf-8")
        return tuple(LabelledSignal.model_validate_json(line) for line in text.split("\n") if line)
    except (UnicodeDecodeError, ValidationError):
        problem = f"the label index {STATE_FOLDER}/{LABELS_FILE} has a line that is no label entry"
        hint = f"remove the damaged line from {STATE_FOLDER}/{LABELS_FILE}, or the file"
        raise LabelIndexError(problem, f"{hint}, and read the files again") from None
    except OSError as error:
        if error.errno != errno.EFBIG:
            raise
        problem = f"the label index {STATE_FOLDER}/{LABELS_FILE} is {describe(error)}"
        raise LabelIndexError(problem, "remove the file, and read the files again") from error


def unique_labels(project: ProjectSession, content_ids: tuple[str, ...]) -> dict[str, str]:
    """Return the labels that name exactly one of the given stored signals.

    A door uses them to name the next step without a hash; a signal without a label, or
    whose label another stored signal shares, is left out. An index that cannot be read names
    none, logged as a warning: the read is committed, and a fit by label then reports the index.

    Args:
        project (ProjectSession): The bound project.
        content_ids (tuple[str, ...]): The signals just stored.

    Returns:
        dict[str, str]: The label by content id, for each signal it names uniquely.
    """
    try:
        signals = labelled_signals(project)
    except LabelIndexError as error:
        _LOG.warning("no next step is named: %s", error, extra=KEPT)
        return {}
    counts = Counter(signal.label for signal in signals)
    by_id = {signal.content_id: signal.label for signal in signals}
    return {cid: by_id[cid] for cid in content_ids if cid in by_id and counts[by_id[cid]] == 1}


def signals_of_file(name: str, project: ProjectSession) -> tuple[tuple[str, str], ...]:
    """Find the stored raw signals that were read from a file.

    Args:
        name (str): The path of the file in the project, or its name alone.
        project (ProjectSession): The bound project.

    Returns:
        tuple[tuple[str, str], ...]: The content id and the path of each, sorted by path. A name
            without a folder means every file of that name, also in other folders.
    """
    found: list[tuple[str, str]] = []
    for record in find_documents(project, doc_type=RawSignal.DOC_TYPE).documents:
        document = project.fetch(record.content_id)
        if not isinstance(document, RawSignal):
            continue
        path = document.source.path
        if name == (path if "/" in name else PurePosixPath(path).name):
            found.append((record.content_id, path))
    return tuple(sorted(found, key=itemgetter(1)))


def file_name_of(project: ProjectSession, content_id: str) -> str | None:
    """Name a raw signal by its file, the way `resolve_label` finds it again.

    Args:
        project (ProjectSession): The bound project.
        content_id (str): The raw signal.

    Returns:
        str | None: The name of the file, else its path in the project; None if neither means this
            signal alone, or a label is written the same.
    """
    document = project.fetch(content_id)
    if not isinstance(document, RawSignal):
        return None
    path = document.source.path
    for name in (PurePosixPath(path).name, path):
        try:
            if LABEL.fullmatch(name) and resolve_label(name, project) == content_id:
                return name
        except (AmbiguousLabelError, LabelIndexError):
            continue
    return None


def _of_file(name: str, project: ProjectSession) -> str | None:
    """Return the one stored signal of a file.

    Args:
        name (str): The path of the file in the project, or its name alone.
        project (ProjectSession): The bound project.

    Returns:
        str | None: Its content id; None if no stored signal is from such a file.

    Raises:
        AmbiguousLabelError: Several stored signals are; the text holds the id of each.
    """
    signals = signals_of_file(name, project)
    if len(signals) > 1:
        listed = "; ".join(f"{content_id} from {path}" for content_id, path in signals)
        problem = f"{len(signals)} stored signals are from a file {name!r}: {listed}"
        raise AmbiguousLabelError(problem, "pass the id of the signal you mean, or its label")
    return signals[0][0] if signals else None


def resolve_label(label: str, project: ProjectSession | None) -> str:
    """Return the content id a ``source`` names: itself, its label's signal or its file's.

    A label is looked up with `labelled_signals`, so an index it cannot read is its
    `LabelIndexError`. Only a name that is no label is looked up as a file (`signals_of_file`).

    Args:
        label (str): A ``sha256:`` content id, a label or the file of a raw signal.
        project (ProjectSession | None): The bound project; None is unbound.

    Returns:
        str: The content id.

    Raises:
        UnknownLabelError: No project is bound, or no stored signal has the name.
        AmbiguousLabelError: More than one stored signal carries the label or is from the file.
    """
    if _CONTENT_ID.match(label):
        return label
    if project is None:
        problem = f"{label!r} is the label of a signal and no project is bound to look it up"
        raise UnknownLabelError(problem, "bind the project the signal was read into")
    signals = labelled_signals(project)
    matches = [signal for signal in signals if signal.label == label]
    if len(matches) == 1:
        return matches[0].content_id
    if matches:
        listed = "; ".join(
            f"{m.label!r} (column {m.column} of {m.path}, read {m.read_at})" for m in matches
        )
        problem = f"{len(matches)} stored signals carry the label {label!r}: {listed}"
        next_step = (
            "pass the id of the signal you mean: the output of the read holds it (--json at the "
            "command line) and find_documents lists the ids; or give the column a header unique in "
            "the project and read its file again"
        )
        raise AmbiguousLabelError(problem, next_step)
    if (of_file := _of_file(label, project)) is not None:
        return of_file
    known = sorted({signal.label for signal in signals})
    names = ", ".join(repr(name) for name in known) if known else "none"
    problem = f"no stored signal carries the label {label!r}; the labels are: {names}"
    hint = (
        "pass one of these labels, the file the signal was read from, or the id of the signal: the "
        "output of the read holds it (--json at the command line) and find_documents lists the ids"
        if known
        else "pass the file the signal was read from, or take the id from the output of the read "
        "(--json at the command line) or from find_documents"
    )
    raise UnknownLabelError(problem, hint)


def holds_label(value: JsonValue) -> bool:
    """Tell whether a value is a label, or a list with one: then `resolve_names` looks it up.

    Args:
        value (JsonValue): What the user wrote.

    Returns:
        bool: False for ids, for a text that is neither and for a value that is no text.
    """
    if isinstance(value, list):
        return any(holds_label(item) for item in value)
    return isinstance(value, str) and LABEL.fullmatch(value) is not None


def resolve_names(value: JsonValue, project: ProjectSession | None) -> JsonValue:
    """Replace the label of a signal by its content id, alone or in a list.

    The command line calls it for each option that takes a stored signal, before the step is made,
    so a step, its digest and its record hold ids only. `resolve_label` looks each label up.

    Args:
        value (JsonValue): What the user wrote.
        project (ProjectSession | None): The bound project; None is unbound.

    Returns:
        JsonValue: The value with ids for labels. A text that is no label, such as a mistyped id,
            and a value that is no text stay as they are; the step refuses them.
    """
    if isinstance(value, list):
        return [resolve_names(item, project) for item in value]
    if isinstance(value, str) and holds_label(value):
        return resolve_label(value, project)
    return value


def resolve_step_labels[S: Step](step: S, project: ProjectSession | None) -> S:
    """Return the step with a label in its ``source`` replaced by the content id it names.

    The one place every door resolves labels: the library runner calls it before a step runs
    or is hashed. A step without a ``source`` text, or whose ``source`` is a content id, is
    returned as it is.

    Args:
        step (S): The step as the client gave it.
        project (ProjectSession | None): The bound project; None is unbound.

    Returns:
        S: The step whose ``source`` is a content id.
    """  # resolve_label raises UnknownLabelError and AmbiguousLabelError
    given = getattr(step, "source", None)
    if not isinstance(given, str) or _CONTENT_ID.match(given):
        return step
    return step.model_copy(update={"source": resolve_label(given, project)})
