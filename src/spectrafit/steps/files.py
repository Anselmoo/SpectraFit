"""The `files` effect: a step that plans files for the bound project.

A `files` step's `run` computes the bytes of each file it would write and reads nothing outside
its inputs; it never writes. `spectrafit.project.operations` turns those contents into the
`PlannedWrites` a dry run shows and, on an approved commit, writes exactly those bytes. A step
chooses each file's project-relative path; the project unit refuses a path outside its fixed
output folders, a link on the way and an existing file.
"""

from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field
from pydantic_core import to_json

SHA256_PATTERN = r"^sha256:[0-9a-f]{64}$"
"""The form of every digest here, as `spectrafit.project.identities.Digest`."""

type ContentId = Annotated[str, Field(pattern=SHA256_PATTERN)]
"""A document's content id, ``sha256:`` and 64 hex digits, as `spectrafit.project.ContentHash`."""

MAX_PLANNED_FILES = 64
"""Most files one `files` step may plan."""

MAX_PLANNED_PLACES: Final = 50
"""Most places a plan names: with them the answer of an MCP tool stays inline, token included."""

MAX_PLANNED_SIGNALS: Final = 50
"""Most signals the answer of a commit tool describes one by one; the view describes all."""

MAX_SIGNAL_BYTES: Final = 40_960
"""Most bytes of an answer of a commit tool those descriptions take. The answer stays inline up to
65,536 bytes; the rest is left to its other parts, the confirm token among them."""

DataFormat = Literal["columns", "long", "kimopack_sia", "kimopack_hdf5", "skultrafast", "hdf5"]
"""A file format the read door detects; `spectrafit.reading.detect.FormatName` is this type."""


class ReadWarning(BaseModel):
    """A warning of the read door about a file whose type was detected, not given.

    It lives here, below the read unit, because a dry run (`PlannedWrites`) and a commit carry it
    to every door.

    Attributes:
        kind (Literal['could_be_another_format']): The warning's kind: the file is read as a
            table of columns, and another reader would accept it too.
        also (tuple[DataFormat, ...]): The other formats that accept the file; at least one.
        message (str): The sentence a user reads: the other readings, how to give the type, and
            that ``file_type="columns"`` confirms the table and silences the warning.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["could_be_another_format"]
    also: tuple[DataFormat, ...] = Field(min_length=1)
    message: str = Field(min_length=1)


class AxisWarning(BaseModel):
    """A read took a column as the axis that looks like the wrong one.

    Its numbers go up and down, while another column runs in one direction. The read is not
    changed: columns are taken by position. It holds no word of the file but in `message`.

    Attributes:
        kind (Literal['axis_may_be_wrong_column']): The warning's kind.
        orientation (Literal['columns', 'rows']): Whether the indices count columns or rows.
        axis_index (int): What was read as the axis, from 0, as in the read options.
        candidates (tuple[int, ...]): What runs in one direction, from 0, the first ones only.
        more (int): How many further ones do.
        message (str): The sentence a user reads: the axis and the candidates, with their
            headers if there are any, and what to do.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["axis_may_be_wrong_column"]
    orientation: Literal["columns", "rows"]
    axis_index: int = Field(ge=0)
    candidates: tuple[int, ...] = Field(min_length=1)
    more: int = Field(ge=0)
    message: str = Field(min_length=1)


class TextPlace(BaseModel):
    """A field of a snapshot file whose text holds an absolute path; the text is not repeated.

    Attributes:
        file (Literal['revisions.jsonl', 'annotations.jsonl']): The file of the snapshot.
        line (int): The line of that file, from 1; one line is one document.
        doc_type (str): The type of the document.
        document (ContentId): Its content id.
        field (str): The field of its body, e.g. ``metadata.notes[0].text``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    file: Literal["revisions.jsonl", "annotations.jsonl"]
    line: int = Field(ge=1)
    doc_type: str = Field(min_length=1)
    document: ContentId
    field: str = Field(min_length=1)


class PathInTextWarning(BaseModel):
    """A snapshot takes a user-written text that holds an absolute path.

    The text is frozen as it is, so whoever receives the snapshot can read it.

    Attributes:
        kind (Literal['absolute_path_in_text']): The warning's kind.
        count (int): The number of fields that hold such a text.
        places (tuple[TextPlace, ...]): Every one of them, in the order of the files; in a plan at
            most `MAX_PLANNED_PLACES`, every file and as many lines as possible.
        message (str): The sentence a user reads, with the same places and no text.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["absolute_path_in_text"]
    count: int = Field(ge=1)
    places: tuple[TextPlace, ...] = Field(min_length=1)
    message: str = Field(min_length=1)


class PlotLeftOutWarning(BaseModel):
    """A report is written without its plot, because the figure breaks a rule or cannot be drawn.

    Attributes:
        kind (Literal['plot_left_out']): The warning's kind.
        rules (tuple[str, ...]): The broken rules, each once, such as ``colour-alone``, or
            ``not-drawable`` alone.
        message (str): The sentence a user reads, the same as in the report.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["plot_left_out"] = "plot_left_out"
    rules: tuple[str, ...] = Field(min_length=1)
    message: str = Field(min_length=1)


type PlanWarning = ReadWarning | AxisWarning | PathInTextWarning | PlotLeftOutWarning
"""A typed warning of a plan (`PlannedWrites`), whichever of its lists holds it."""


def _spread(found: tuple[TextPlace, ...], most: int) -> tuple[TextPlace, ...]:
    """Choose the places to list so that few fields of one line do not hide another line or file.

    Args:
        found (tuple[TextPlace, ...]): Every place.
        most (int): The most places to choose.

    Returns:
        tuple[TextPlace, ...]: The first place of each file, then of each line, then the others,
            as many as allowed; in the order of ``found``.
    """
    files: set[str] = set()
    lines: set[tuple[str, int]] = set()
    ranked: list[tuple[int, int]] = []
    for at, place in enumerate(found):
        line = (place.file, place.line)
        ranked.append((0 if place.file not in files else 1 if line not in lines else 2, at))
        files.add(place.file)
        lines.add(line)
    return tuple(found[at] for at in sorted(at for _, at in sorted(ranked)[:most]))


def path_warning(found: tuple[TextPlace, ...], *, listed: int | None = None) -> PathInTextWarning:
    """Write the warning that counts and names the places, with no text and no id.

    Args:
        found (tuple[TextPlace, ...]): Every place, at least one.
        listed (int | None): The most places to name, spread over files and lines (`_spread`);
            None names all.

    Returns:
        PathInTextWarning: The places are grouped by the line of a file; ``count`` is that of all.
    """
    shown = found if listed is None else _spread(found, listed)
    grouped: dict[str, list[str]] = {}
    for place in shown:
        line = f"{place.file} line {place.line} ({place.doc_type})"
        grouped.setdefault(line, []).append(place.field)
    named = "; ".join(f"{line}: {', '.join(fields)}" for line, fields in grouped.items())
    held = "1 place of text holds" if len(found) == 1 else f"{len(found)} places of text hold"
    rest = f"; and {len(found) - len(shown)} more, not listed here" if shown != found else ""
    message = (
        f"{held} an absolute path; the snapshot takes the text unchanged, so whoever gets the "
        f"snapshot can read it. Places: {named}{rest}"
    )
    return PathInTextWarning(
        kind="absolute_path_in_text", count=len(found), places=shown, message=message
    )


def _is_empty(entries: tuple[BaseModel, ...]) -> bool:
    """Tell whether an optional list of a plan is empty, so its JSON keeps the form it had.

    Args:
        entries (tuple[BaseModel, ...]): The entries.

    Returns:
        bool: True for none.
    """
    return not entries


class FileContent(BaseModel):
    """One file a `files` step plans, with its bytes.

    Attributes:
        path (str): Project-relative POSIX path, e.g. ``procedures/fit.py``.
        data (bytes): The exact bytes the commit writes.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str = Field(min_length=1, max_length=255)
    data: bytes = Field(repr=False)


class FileContents(BaseModel):
    """What a `files` step's `run` returns: the files it plans, in write order.

    Attributes:
        files (tuple[FileContent, ...]): The files; at least one.
        warnings (tuple[PathInTextWarning | PlotLeftOutWarning, ...]): What the step warns about:
            a snapshot of a text that holds an absolute path, or a report without its plot; empty
            for every other step. It is no part of the files.
        own_folder (str | None): The one folder directly below the project folder that the step
            makes for its files, where they do not go into a fixed output folder. The commit
            refuses a name the project uses itself and a folder that is not empty. None for a
            step that writes into a fixed folder.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    files: tuple[FileContent, ...] = Field(min_length=1, max_length=MAX_PLANNED_FILES)
    warnings: tuple[PathInTextWarning | PlotLeftOutWarning, ...] = ()
    own_folder: str | None = None


class PlannedFile(BaseModel):
    """One planned file as a dry run shows it.

    Attributes:
        path (str): Project-relative POSIX path.
        size (int): Size in bytes.
        sha256 (str): ``sha256:`` and the hex SHA-256 of the bytes.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    size: int = Field(ge=0)
    sha256: str = Field(pattern=SHA256_PATTERN)


class PlannedSignal(BaseModel):
    """What one content id of a read stands for.

    Attributes:
        content_id (ContentId): The id, the ``source`` of the next steps.
        label (str | None): The label of the signal, which a ``source`` also takes once the read is
            committed: its column's header, or ``column_<n>`` where that is none; None for a file
            without a header.
        axis_unit (str): Unit of the axis, such as ``eV``.
        value_unit (str): Unit of the values, such as ``counts``.
        n_points (int): The number of points.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content_id: ContentId
    label: str | None
    axis_unit: str
    value_unit: str
    n_points: int = Field(ge=0)


class PlannedWrites(BaseModel):
    """What a `files` commit would write, and the digest its approval binds.

    A step that writes files plans `files` and `folders`; a step that stores documents in the
    object store plans their content ids in `documents` instead.

    Attributes:
        files (tuple[PlannedFile, ...]): The files, in write order.
        folders (tuple[str, ...]): Project-relative folders the commit creates, outermost first.
        documents (tuple[ContentId, ...]): Content ids the commit puts into the object store,
            in put order; empty for a step that writes files.
        preview_digest (str): ``sha256:`` and the hex SHA-256 of the RFC 8785 JSON of the
            lists (``documents`` only when it is not empty; a result's commit adds its
            ``lineage``, the SpecKey or why it is broken); the confirm token of a
            `files` commit is bound to it. The warnings are no part of it.
        warnings (tuple[ReadWarning, ...]): What the step warns about, shown by every door; empty
            for every step but a read whose file type was detected.
        path_warnings (tuple[PathInTextWarning, ...]): What a snapshot warns about, shown by every
            door: the places where a text the user wrote holds an absolute path; empty, and left
            out of the JSON, for every other step. A field of its own, because an agent that
            knows only the first kind must still read `warnings`.
        axis_warnings (tuple[AxisWarning, ...]): What a read warns about whose axis looks like the
            wrong column, shown by every door; empty, and left out of the JSON, for every other
            read and step. A field of its own for the same reason.
        figure_warnings (tuple[PlotLeftOutWarning, ...]): What a report warns about that is written
            without its plot, shown by every door; empty, and left out of the JSON, for every other
            step. A field of its own for the same reason.
        signals (tuple[PlannedSignal, ...]): What each id of a read stands for, one entry per signal
            in the order of the file, so an id repeats where two columns are the same signal; no
            part of the digest. Left out of the JSON for every other step, and in the answer of a
            commit tool where they would take too much room (`in_brief`).
        signals_left_out (str | None): Says that `signals` was left out and which tool gives it.
            Left out of the JSON when None.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    files: tuple[PlannedFile, ...]
    folders: tuple[str, ...]
    documents: tuple[ContentId, ...] = ()
    preview_digest: str = Field(pattern=SHA256_PATTERN)
    warnings: tuple[ReadWarning, ...] = ()
    path_warnings: tuple[PathInTextWarning, ...] = Field(default=(), exclude_if=_is_empty)
    axis_warnings: tuple[AxisWarning, ...] = Field(default=(), exclude_if=_is_empty)
    figure_warnings: tuple[PlotLeftOutWarning, ...] = Field(default=(), exclude_if=_is_empty)
    signals: tuple[PlannedSignal, ...] = Field(default=(), exclude_if=_is_empty)

    signals_left_out: str | None = Field(default=None, exclude_if=lambda said: said is None)

    def in_brief(self) -> Self:
        """Give the plan the answer of a commit tool holds, which must stay inline with its token.

        A tool sends its answer twice, as an object and as a text that holds the JSON of the
        object, so both are counted.

        Returns:
            Self: The plan; `signals` gives way to `signals_left_out` where they are more than
                `MAX_PLANNED_SIGNALS` or take more than `MAX_SIGNAL_BYTES`.
        """
        text = to_json(self.signals)
        room = len(text) + len(to_json(text.decode()))
        if len(self.signals) <= MAX_PLANNED_SIGNALS and room <= MAX_SIGNAL_BYTES:
            return self
        said = (
            f"label, units and number of points of the {len(self.signals)} signals would make this "
            "answer too long; read_read gives them for the same step"
        )
        return self.model_copy(update={"signals": (), "signals_left_out": said})
