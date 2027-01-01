"""The read door: `sf.read`, ``sf read read`` and the MCP read tool.

One thin `files` Step: its `run` reads the bytes of a file in the bound project and calls the
reader of the file's type once; its commit puts the RawSignals into the object store, so a raw
signal is stored when it is read and every later step takes its content id as
``source``.

Which reader, first row that applies:

=====================  ==============================  ==========================================
``file_type``          options that describe a table   reader
=====================  ==============================  ==========================================
a type                 any                             the given type, without detection
``"auto"``             yes (see `_describes_a_table`)  columns, without detection
``"auto"``             no                              the type `detect_format` names; a file that
                                                       fits none, or two equally, is refused
=====================  ==============================  ==========================================

A file detected as columns that a matrix reader or the long reader would accept too is read as
columns with a `ReadWarning` on the result; a given type or table format never warns.

A table whose axis goes up and down while a value column runs in one direction is read as asked,
with an `AxisWarning` on the result (`spectrafit.reading.axis_check`), however the type was found.

Only the type is detected. The delimiter and the header line of a text table stay with
`resolve_table`, so a table that is detected as columns reads as it always did.

The readers of the two-dimensional types make one signal per delay (per ``y`` of a long table),
whose `Condition` needs a name and a unit that no file holds: `Read.coordinate`. What a reader
cannot use is refused, never ignored. A general HDF5 or NeXus file holds any number of datasets,
so the step names `sf.explain_hdf5` and `Hdf5File.read_hyperslab` instead of choosing one.
"""

import io
import os
import stat
from collections.abc import Generator
from contextlib import contextmanager
from typing import BinaryIO, ClassVar, Final, Literal, override

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from spectrafit.errors import describe
from spectrafit.project import RawSignal
from spectrafit.project.hashing import content_hash
from spectrafit.project.operations import ReadSignals
from spectrafit.project.session import PathOutsideProjectError
from spectrafit.reading._files import ReadError
from spectrafit.reading.columns import (
    ColumnsOptions,
    ColumnsRead,
    TableFormat,
    check_table_size,
    read_columns,
)
from spectrafit.reading.detect import HEAD_BYTES, FormatName, _has_hdf5_signature, detect_format
from spectrafit.reading.kimopack import KimopackHdf5Options, read_kimopack_hdf5, read_kimopack_sia
from spectrafit.reading.long import LongOptions, read_long
from spectrafit.reading.skultrafast import read_skultrafast
from spectrafit.reading.timeresolved import MatrixLimits, MatrixUnits, TimeResolvedOptions
from spectrafit.steps import Door, FetchDocument, Step, Unit, register_step
from spectrafit.steps.files import ReadWarning
from spectrafit.steps.paths import PathPolicy, ProjectPath

_READ_FLAGS: Final = (
    os.O_RDONLY
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_BINARY", 0)
)
_NO_FOLLOW: Final = getattr(os, "O_NOFOLLOW", 0)


@contextmanager
def _open_admitted(path: ProjectPath) -> Generator[BinaryIO]:
    """Open an admitted path, refusing what changed since admission.

    The path was checked when it was admitted; the open checks again what it opened, so a file
    swapped for a link (under `STRICT`) or for a pipe or device is refused, never read or
    waited on.

    Args:
        path (ProjectPath): The admitted path.

    Yields:
        BinaryIO: The open file, at its start.

    Raises:
        PathOutsideProjectError: If the opened path is a link under `STRICT` or not a regular
            file.
    """
    flags = _READ_FLAGS | (_NO_FOLLOW if path.policy is PathPolicy.STRICT else 0)
    problem = f"{path.given} is no longer the regular file that was admitted"
    try:
        handle = os.open(path.path, flags)
    except OSError:
        raise PathOutsideProjectError(problem, "name the file itself and read it again") from None
    with os.fdopen(handle, "rb") as opened:
        if not stat.S_ISREG(os.fstat(opened.fileno()).st_mode):
            raise PathOutsideProjectError(problem, "name a regular file and read it again")
        yield opened


def read_admitted(path: ProjectPath, limit: int) -> bytes:
    """Read at most ``limit`` bytes of an admitted path (see `_open_admitted` for refusals).

    Args:
        path (ProjectPath): The admitted path.
        limit (int): The most bytes to read.

    Returns:
        bytes: The bytes read.
    """
    with _open_admitted(path) as opened:
        return opened.read(limit)


_READINGS: Final[dict[FormatName, str]] = {
    "columns": "a table of columns (columns)",
    "long": "a map of x, y, z rows (long)",
    "kimopack_sia": "a delay matrix with tabs (kimopack_sia)",
    "kimopack_hdf5": "a KiMoPack HDF5 file (kimopack_hdf5)",
    "skultrafast": "a delay matrix (skultrafast)",
    "hdf5": "an HDF5 file (hdf5)",
}
"""How the warning names each format a table of columns could also be."""

_CAPS: Final = frozenset({"max_bytes", "max_rows", "max_signals"})
"""The fields of `TableFormat` that bound a read and say nothing about the file."""

_LAYOUT: Final = frozenset(
    {"orientation", "axis_index", "value_indices", "sigma_indices", "label_index"}
)
"""The fields of `ColumnsOptions` that say where a table keeps its numbers."""

_UNITS: Final = frozenset({"axis_unit", "value_unit"})
"""The fields of `ColumnsOptions` that every reader uses."""

type MatrixType = Literal["long", "kimopack_sia", "kimopack_hdf5", "skultrafast"]
"""A file type that holds one signal per value of a second coordinate."""

_TABLE_FIELDS: Final[dict[MatrixType, frozenset[str]]] = {
    "long": frozenset(TableFormat.model_fields),
    "kimopack_sia": _CAPS | {"decimal", "header_rows"},
    "skultrafast": _CAPS | {"decimal", "header_rows"},
    "kimopack_hdf5": _CAPS,
}
"""The fields of `TableFormat` each reader uses."""

_OWN_DELIMITER: Final[dict[MatrixType, str]] = {
    "kimopack_sia": "\t",
    "skultrafast": "whitespace",
}
"""The delimiter a matrix reader always uses; naming it changes nothing and is accepted."""


type FileType = Literal[
    "auto", "columns", "long", "kimopack_sia", "kimopack_hdf5", "skultrafast", "hdf5"
]
"""A type the read door takes: ``"auto"``, the default, detects it; the others are `FormatName`."""


class Coordinate(BaseModel):
    """What tells the signals of a two-dimensional file apart, for example the delay.

    Attributes:
        name (str): Name of the `Condition` of each signal, e.g. ``"delay"``; not empty.
        unit (str): Its unit, e.g. ``"ps"``; not empty.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    unit: str = Field(min_length=1)


def _not_given(value: FileType | Coordinate | None) -> bool:
    """Tell whether an optional field of the step is left out, so its JSON leaves it out too.

    Args:
        value (FileType | Coordinate | None): The field's value.

    Returns:
        bool: True for ``"auto"`` and None: a step without the field has the same plan hash.
    """
    return value is None or value == "auto"


def _changed(model: BaseModel) -> set[str]:
    """Name the fields of an options model that differ from their default.

    The values decide, not which fields were set, because a step that is stored and read back
    has every field set.

    Args:
        model (BaseModel): The options.

    Returns:
        set[str]: The field names; a required field is always one of them.
    """
    return {
        name
        for name, field in type(model).model_fields.items()
        if field.is_required() or getattr(model, name) != field.get_default()
    }


def _describes_a_table(options: ColumnsOptions) -> bool:
    """Tell whether the caller says how a table is written, which names the file a text table.

    Args:
        options (ColumnsOptions): The options given with the read.

    Returns:
        bool: True if a field of `TableFormat` other than a cap, or a field of `_LAYOUT`, has
            another value than its default.
    """
    return bool(_changed(options.table) - _CAPS or _changed(options) & _LAYOUT)


_FORMULA_STARTS: Final = ("=", "+", "-", "@", "\t", "\r")
"""The first characters that make a spreadsheet run a cell of a CSV file as a formula."""


def _refuse_formulas(signals: tuple[RawSignal, ...]) -> None:
    """Refuse a unit or condition name of a read that a spreadsheet would run as a formula.

    These texts go unchanged into CSV exports. They are checked on the signals, so it does not
    matter whether an option, the coordinate or the file gave them.

    Args:
        signals (tuple[RawSignal, ...]): The signals that were read.

    Raises:
        ReadError: If the axis unit, the value unit or the name or unit of a condition starts
            with one of `_FORMULA_STARTS`.
    """
    for signal in signals:
        texts = [("axis unit", signal.axis_unit), ("value unit", signal.value_unit)]
        for condition in signal.conditions:
            texts += [("condition name", condition.name), ("condition unit", condition.unit)]
        for what, text in texts:
            if text.startswith(_FORMULA_STARTS):
                problem = (
                    f"the {what} {text!r} starts with {text[0]!r}, so a spreadsheet would run "
                    "it as a formula in a CSV export"
                )
                raise ReadError(problem, "give a name or unit that starts with another character")


def _refuse_unused(file_type: MatrixType, options: ColumnsOptions) -> None:
    """Refuse options that the reader of a two-dimensional type would not use.

    Args:
        file_type (MatrixType): The file's type.
        options (ColumnsOptions): The options given with the read.

    Raises:
        ReadError: If an option other than the units and the type's `_TABLE_FIELDS` is given;
            the problem names them.
    """
    unused = _changed(options) - _UNITS - {"table"}
    table = _changed(options.table) - _TABLE_FIELDS[file_type]
    if options.table.delimiter == _OWN_DELIMITER.get(file_type):
        table -= {"delimiter"}
    unused |= {f"table.{name}" for name in table}
    if unused:
        problem = f"a {file_type} file is read without {', '.join(sorted(unused))}"
        step = 'leave them out, or read the file as a table with file_type "columns"'
        raise ReadError(problem, step)


def _read_long_signals(
    raw: bytes, path: str, options: ColumnsOptions, coordinate: Coordinate
) -> ColumnsRead:
    """Read a long table as one signal per ``y``, its first three columns being ``x``, ``y``, ``z``.

    Args:
        raw (bytes): The file's bytes.
        path (str): The project-relative path.
        options (ColumnsOptions): The table format and the units of ``x`` and ``z``.
        coordinate (Coordinate): The name and unit of ``y``.

    Returns:
        ColumnsRead: The cuts of the grid along ``x``, in rising order of ``y``.
    """
    long = LongOptions(
        table=options.table,
        x_index=0,
        y_index=1,
        z_index=2,
        x_name="x",
        y_name=coordinate.name,
        x_unit=options.axis_unit,
        y_unit=coordinate.unit,
        z_unit=options.value_unit,
    )
    return ColumnsRead(signals=read_long(raw, path=path, options=long).cuts("x"))


def _read_matrix(
    raw: bytes,
    path: str,
    file_type: MatrixType,
    options: ColumnsOptions,
    coordinate: Coordinate,
) -> ColumnsRead:
    """Read a two-dimensional file with the reader of its type.

    Args:
        raw (bytes): The file's bytes.
        path (str): The project-relative path.
        file_type (MatrixType): The type.
        options (ColumnsOptions): The units, the caps and what else the reader uses.
        coordinate (Coordinate): The name and unit of the second coordinate.

    Returns:
        ColumnsRead: One signal per value of the second coordinate.

    Raises:
        ReadError: If a unit or the coordinate's name is none the reader accepts.
    """
    if file_type == "long":
        return _read_long_signals(raw, path, options, coordinate)
    table = options.table
    limits = MatrixLimits(
        max_bytes=table.max_bytes, max_rows=table.max_rows, max_signals=table.max_signals
    )
    try:
        units = MatrixUnits(
            axis_unit=options.axis_unit,
            value_unit=options.value_unit,
            delay_unit=coordinate.unit,
            delay_name=coordinate.name,
        )
    except ValidationError as error:
        problem = f"the units do not fit a {file_type} file: {describe(error)}"
        raise ReadError(problem, "correct the units and the coordinate") from None
    if file_type == "kimopack_hdf5":
        frame = KimopackHdf5Options(units=units, limits=limits)
        return read_kimopack_hdf5(raw, path=path, options=frame)
    matrix = TimeResolvedOptions(
        units=units, limits=limits, decimal=table.decimal, header_rows=table.header_rows
    )
    read = read_kimopack_sia if file_type == "kimopack_sia" else read_skultrafast
    return read(raw, path=path, options=matrix)


def _hdf5_refusal(raw: bytes, path: str) -> tuple[str, str]:
    """Say why a file that is a general HDF5 file, or was given as one, is refused.

    Args:
        raw (bytes): The file's bytes.
        path (str): The project-relative path.

    Returns:
        tuple[str, str]: What the file is by its signature, and the next step.
    """
    if not _has_hdf5_signature(raw):
        problem = f"{path} is not an HDF5 file: it has no HDF5 signature"
        return problem, "leave out file_type to have the type detected, or give another one"
    problem = f"{path} is an HDF5 file (hdf5), which may hold many datasets"
    step = (
        "list them with the step explain_hdf5 of the unit read; one dataset is read in Python "
        "only, with Hdf5File.read_hyperslab; a KiMoPack project file needs file_type kimopack_hdf5"
    )
    return problem, step


@register_step
class Read(Step):
    """Read a data file of the bound project into raw signals and store them.

    Attributes:
        path (ProjectPath): The file, relative to the project folder.
        options (ColumnsOptions): Delimiter, header rows, columns and the units of axis and
            values. Saying how the table is written names the file a text table.
        file_type (FileType): The type of the file, always used as given; ``"auto"`` detects it
            from the file's first 64 KiB unless the options describe a table.
        coordinate (Coordinate | None): The name and unit of what tells the signals of a
            two-dimensional file apart (the delay of a time-resolved matrix, ``y`` of a long
            table); needed for those types and refused for a table of columns.
    """

    unit: ClassVar[Unit] = "read"
    kind = "read"
    summary = (
        "Read a data file of the project into raw signals and store them; their content ids are "
        "the source of the next steps. The file is a table, a long table or a time-resolved "
        "matrix, detected unless given."
    )
    output_model: ClassVar[type[BaseModel]] = ReadSignals
    effect = "files"

    path: ProjectPath
    options: ColumnsOptions
    file_type: FileType = Field(default="auto", exclude_if=_not_given)
    coordinate: Coordinate | None = Field(default=None, exclude_if=_not_given)

    def _type_of(self, head: bytes) -> tuple[FormatName, tuple[FormatName, ...]]:
        """Give the type the file is read as: the given one, or the detected one.

        Args:
            head (bytes): The first `HEAD_BYTES` of the file, or all of a shorter one.

        Returns:
            tuple[FormatName, tuple[FormatName, ...]]: The type, and the other formats that
                would accept the file; empty for a given type or table format, which are never
                second-guessed.
        """
        if self.file_type != "auto":
            return self.file_type, ()
        if _describes_a_table(self.options):
            return "columns", ()
        found = detect_format(io.BytesIO(head))
        return found.format, found.also

    def _warnings(self, also: tuple[FormatName, ...]) -> tuple[ReadWarning, ...]:
        """Warn that a detected table of columns could be another format.

        Args:
            also (tuple[FormatName, ...]): The other formats that accept the file.

        Returns:
            tuple[ReadWarning, ...]: One warning naming them, how to give the type and that
                ``file_type="columns"`` confirms the table; empty when ``also`` is.
        """
        if not also:
            return ()
        named = ", ".join(_READINGS[name] for name in also)
        message = (
            f"{self.path.given} was read as a table of columns, but the same file could also be "
            f"{named}. To read it as another type, give file_type (and coordinate for a matrix "
            'or a map); file_type="columns" confirms the table and silences this warning.'
        )
        return (ReadWarning(kind="could_be_another_format", also=also, message=message),)

    def _read(self, raw: bytes, file_type: FormatName) -> ColumnsRead:
        """Read the bytes with the reader of their type.

        Args:
            raw (bytes): The file's bytes, within the byte cap.
            file_type (FormatName): Their type.

        Returns:
            ColumnsRead: The signals.

        Raises:
            ReadError: If the type is a general HDF5 file or was given as one for a file without
                its signature, if an HDF5 file is to be read as a table, or the coordinate is
                missing for a two-dimensional type or given for a table of columns.
        """
        path = self.path.given
        if file_type == "hdf5":
            raise ReadError(*_hdf5_refusal(raw, path))
        if file_type == "columns":
            if self.coordinate is not None:
                problem = f"{path} is read as a table of columns, which has no coordinate"
                raise ReadError(problem, "leave coordinate out, or name another file_type")
            try:
                return read_columns(raw, path=path, options=self.options)
            except ReadError:
                if not _has_hdf5_signature(raw):
                    raise
                raise ReadError(*_hdf5_refusal(raw, path)) from None
        _refuse_unused(file_type, self.options)
        if self.coordinate is None:
            problem = f"{path} is a {file_type} file: one signal per value of a second coordinate"
            step = (
                'give its name and unit as coordinate, e.g. {"name": "delay", "unit": "ps"}, '
                'or read the file as a table with file_type "columns"'
            )
            raise ReadError(problem, step)
        return _read_matrix(raw, path, file_type, self.options, self.coordinate)

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> ReadSignals:
        """Read the file: its head names the type, and only a file with one is read further.

        Args:
            fetch (FetchDocument | None): Unused: the step reads a file, not a stored document.
            door (Door): Unused: the read is the same from every door.

        Returns:
            ReadSignals: The signals and their content ids. At most one byte over the byte cap is
                read, and a larger file is a `TableTooLargeError`.
        """
        table = self.options.table
        limit = table.max_bytes + 1
        with _open_admitted(self.path) as opened:
            head = opened.read(min(limit, HEAD_BYTES))
            check_table_size(head, table)
            file_type, also = self._type_of(head)
            raw = head + opened.read(limit - len(head))
        read = self._read(raw, file_type)
        _refuse_formulas(read.signals)
        return ReadSignals(
            content_ids=tuple(map(content_hash, read.signals)),
            signals=read.signals,
            labels=read.labels,
            columns=read.columns,
            warnings=self._warnings(also),
            axis_warnings=read.axis_warnings,
        )
