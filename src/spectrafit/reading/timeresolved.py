r"""What the time-resolved import adapters share: units, caps and the delay matrix.

A third-party time-resolved file is read by parsing its bytes; the package that wrote it
(KiMoPack, skultrafast) is never imported, so the reader works with neither installed.
The adapters are `kimopack.read_kimopack_sia` and `skultrafast.read_skultrafast`; each returns
one `RawSignal` per delay, with the probe axis (wavelength) as its axis and the delay as a
`Condition`, like `read_columns` does for a transient-absorption table in ``"rows"``
orientation.

The text layout both text adapters read is the *delay matrix*: one header line whose first cell
is a corner and whose other cells are the probe axis values, then one line per delay whose first
cell is the delay and whose other cells are the measured values. The corner is ignored whatever
it holds (a number, a label or nothing), so a file that a program wrote with a text corner reads
without editing; the signals' source hash is that of the bytes as given. A file written with the
delays across and the probe axis down is read with ``transpose=True``.

The layout and the units are the reader's documented assumptions, not a specification the
packages publish; a file carries no units, so the caller states them (`MatrixUnits`), as
`ColumnsOptions` does. The bytes may come from an untrusted door, so the caps of a table
apply as in `parse_table`: a file beyond `MatrixLimits` is a `TableTooLargeError` that names the
cap and the option, never a truncation.
"""

import re
from typing import Final, Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from spectrafit.errors import describe
from spectrafit.project import Condition, RawSignal, SourceFile
from spectrafit.reading._files import ReadError
from spectrafit.reading.columns import (
    MAX_TABLE_BYTES,
    MAX_TABLE_BYTES_CEILING,
    MAX_TABLE_ROWS,
    MAX_TABLE_ROWS_CEILING,
    MAX_TABLE_SIGNALS,
    MAX_TABLE_SIGNALS_CEILING,
    ColumnsRead,
    TableFormat,
    check_table_size,
    parse_table,
    source_of,
)

type Delimiter = Literal["\t", "whitespace"]
"""What separates the cells of a delay matrix: a tab (KiMoPack) or any run of blanks."""

_BOM: Final = b"\xef\xbb\xbf"
"""The UTF-8 byte order mark that a text file may start with."""

_LINE: Final = re.compile(rb"[^\r\n]*(?:\r\n|\r|\n)?")
"""One line with its line end, a lone carriage return too; empty only at the end."""

_FIRST_BLANK_RUN: Final = re.compile(rb"\s*\S+")
"""The first whitespace-delimited cell of a line, with the blanks before it."""


class MatrixUnits(BaseModel):
    """The units of a delay matrix and the name of the delay condition.

    Attributes:
        axis_unit (str): Unit of the probe axis, e.g. ``"nm"``; not empty.
        delay_unit (str): Unit of the delays, e.g. ``"ps"``; not empty.
        value_unit (str): Unit of the measured values, e.g. ``"mOD"``; not empty.
        delay_name (str): Name of the `Condition` that carries each signal's delay.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    axis_unit: str = Field(min_length=1)
    delay_unit: str = Field(min_length=1)
    value_unit: str = Field(min_length=1)
    delay_name: str = Field(default="delay", min_length=1)

    @field_validator("axis_unit", "delay_unit", "value_unit", "delay_name")
    @classmethod
    def _one_clean_line(cls, text: str) -> str:
        """Require one printable line without outer white space.

        The delay name and unit become a stored `Condition`, which a stored result refuses
        otherwise.

        Args:
            text (str): The unit or name as given.

        Returns:
            str: The same text.

        Raises:
            ValueError: If the text has white space at either end or a character that does not
                print, such as a line break.
        """
        if text != text.strip() or not text.isprintable():
            message = "must be one printable line without white space at either end"
            raise ValueError(message)
        return text


class MatrixLimits(BaseModel):
    """The caps for one time-resolved file.

    The axis line counts against both row caps: the text reader counts it as a
    numeric line and as a signal, so the largest accepted number of delays is the cap minus one,
    and a matrix of exactly ``cap`` delays is refused. With ``transpose`` the line of delays
    counts the same way against ``max_signals``, while ``max_rows`` then counts the axis points
    plus that line.

    Attributes:
        max_bytes (int): The largest accepted file size in bytes, from 1 to
            `MAX_TABLE_BYTES_CEILING`; `MAX_TABLE_BYTES` by default.
        max_rows (int): The largest accepted number of numeric lines, the axis line included,
            from 1 to `MAX_TABLE_ROWS_CEILING`; `MAX_TABLE_ROWS` by default.
        max_signals (int): The largest accepted number of signals, the axis line included, from
            1 to `MAX_TABLE_SIGNALS_CEILING`; `MAX_TABLE_SIGNALS` by default.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_bytes: int = Field(default=MAX_TABLE_BYTES, ge=1, le=MAX_TABLE_BYTES_CEILING)
    max_rows: int = Field(default=MAX_TABLE_ROWS, ge=1, le=MAX_TABLE_ROWS_CEILING)
    max_signals: int = Field(default=MAX_TABLE_SIGNALS, ge=1, le=MAX_TABLE_SIGNALS_CEILING)

    def table(
        self, *, delimiter: Delimiter, decimal: Literal[".", ","] = ".", header_rows: int = 0
    ) -> TableFormat:
        """Make the `TableFormat` of the text reader with these caps.

        Args:
            delimiter (Delimiter): What separates the cells.
            decimal (Literal['.', ',']): The decimal mark of the numbers.
            header_rows (int): Lines to skip before the matrix, after comment and blank lines.

        Returns:
            TableFormat: The format, caps from this model, ``#`` as the comment prefix.
        """
        return TableFormat(
            delimiter=delimiter,
            decimal=decimal,
            header_rows=header_rows,
            max_bytes=self.max_bytes,
            max_rows=self.max_rows,
            max_signals=self.max_signals,
        )


class TimeResolvedOptions(BaseModel):
    """How a delay matrix in text is read.

    Attributes:
        units (MatrixUnits): Units of the axis, delays and values.
        limits (MatrixLimits): The caps.
        transpose (bool): True if the file has the delays across (first line) and the probe
            axis down (first column); the corner is still the first cell.
        decimal (Literal['.', ',']): The decimal mark of the numbers.
        header_rows (int): Lines to skip before the matrix, after comment (``#``) and blank
            lines; not negative.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    units: MatrixUnits
    limits: MatrixLimits = MatrixLimits()
    transpose: bool = False
    decimal: Literal[".", ","] = "."
    header_rows: int = Field(default=0, ge=0)


def _blank_first_cell(line: bytes, delimiter: Delimiter) -> bytes:
    """Replace the first cell of a line by ``0``.

    Args:
        line (bytes): One line with its line end.
        delimiter (Delimiter): What separates the cells.

    Returns:
        bytes: The line with a number as first cell; a line of one cell is returned unchanged.
    """
    if delimiter == "\t":
        cut = line.find(b"\t")
        return line if cut < 0 else b"0" + line[cut:]
    return _FIRST_BLANK_RUN.sub(b"0", line, count=1)


def blank_corner(raw: bytes, table: TableFormat) -> bytes:
    """Make the corner cell of a delay matrix a number, whatever the file holds there.

    The corner is the first cell of the first numeric line, found as `parse_table` finds it:
    comment lines, blank lines and ``header_rows`` further lines come first. Nothing else changes,
    so a reported line number is the line of the file.

    Args:
        raw (bytes): The file's bytes.
        table (TableFormat): Delimiter, comment prefix and header rows.

    Returns:
        bytes: ``raw`` with the first cell of the first numeric line replaced by ``0``; ``raw``
            itself if there is no such line.
    """
    delimiter: Delimiter = "\t" if table.delimiter == "\t" else "whitespace"
    prefix = table.comment_prefix.encode()
    skipped = 0
    for match in _LINE.finditer(raw, len(_BOM) if raw.startswith(_BOM) else 0):
        line = match.group()
        text = line.strip()
        if not line or not text or text.startswith(prefix):
            continue
        if skipped < table.header_rows:
            skipped += 1
            continue
        start, end = match.span()
        return raw[:start] + _blank_first_cell(line, delimiter) + raw[end:]
    return raw


def matrix_signals(
    axis: npt.NDArray[np.float64],
    delays: npt.NDArray[np.float64],
    values: npt.NDArray[np.float64],
    *,
    source: SourceFile,
    units: MatrixUnits,
) -> ColumnsRead:
    """Make one signal per delay from the parts of a delay matrix.

    Args:
        axis (npt.NDArray[np.float64]): The probe axis, one value per column of ``values``.
        delays (npt.NDArray[np.float64]): The delays, one per row of ``values``.
        values (npt.NDArray[np.float64]): The measured values, delays by axis points.
        source (SourceFile): The file all signals come from.
        units (MatrixUnits): Units and the delay condition name.

    Returns:
        ColumnsRead: One signal per row, in file order; each has the axis, its row and its
            delay as a `Condition`.

    Raises:
        ReadError: If the matrix has no delay or fewer than two axis points, a value is not
            finite, or the units make no valid signal.
    """
    if delays.size == 0 or axis.size < 2:  # noqa: PLR2004  # a signal needs two points
        problem = f"the matrix has {delays.size} delays and {axis.size} axis points"
        raise ReadError(problem, "a delay matrix needs one delay and two axis points at least")
    try:
        signals = tuple(
            RawSignal(
                axis=axis.copy(),
                values=row.copy(),
                axis_unit=units.axis_unit,
                value_unit=units.value_unit,
                source=source,
                conditions=(
                    Condition(name=units.delay_name, value=float(delay), unit=units.delay_unit),
                ),
            )
            for delay, row in zip(delays, values, strict=True)
        )
    except ValidationError as error:
        problem = f"the matrix does not make a valid signal: {describe(error)}"
        raise ReadError(problem, "check the units and the values of the file") from None
    return ColumnsRead(signals=signals)


def read_delay_matrix(
    raw: bytes, *, path: str, options: TimeResolvedOptions, delimiter: Delimiter
) -> ColumnsRead:
    """Read a delay matrix in text as one signal per delay.

    A file beyond a cap of ``options.limits`` is a `TableTooLargeError`; the byte cap is checked
    before the file is decoded or hashed. A file that is not UTF-8 text of finite decimal numbers
    in rows of one length, has no delay or fewer than two axis points, or has a path that is not
    portable is a `ReadError`.

    Args:
        raw (bytes): The file's bytes.
        path (str): The project-relative path recorded as the signals' source.
        options (TimeResolvedOptions): Units, caps, orientation, decimal mark and header lines.
        delimiter (Delimiter): What separates the cells; set by the adapter, not by the caller.

    Returns:
        ColumnsRead: One signal per delay, in file order, sharing one axis and one source.
    """
    table = options.limits.table(
        delimiter=delimiter, decimal=options.decimal, header_rows=options.header_rows
    )
    check_table_size(raw, table)
    source = source_of(raw, path)
    parsed = parse_table(
        blank_corner(raw, table), table, orientation="columns" if options.transpose else "rows"
    )
    matrix = np.array(parsed, dtype=np.float64)
    if options.transpose:
        matrix = matrix.T
    return matrix_signals(
        matrix[0, 1:], matrix[1:, 0], matrix[1:, 1:], source=source, units=options.units
    )
