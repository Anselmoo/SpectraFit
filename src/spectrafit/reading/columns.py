r"""The columns reader: delimited text tables into L0 signals.

A table is a text file of numbers: one column per quantity (a spectrum with its axis, one or
more value columns) or, with ``orientation="rows"``, one row per spectrum (a transient-absorption
matrix: a row of wavelengths, then one row per delay). The reader takes the bytes of the file;
which delimiter, decimal mark, header lines and indices to use is the caller's `ColumnsOptions`,
which a door fills from a TOML table. The one choice it derives is the default delimiter
``"auto"`` (`resolve_table`): a ``.csv`` file whose first line holds a comma reads with
commas, and that line is one header row when a cell of it is text; anything else reads as white
space. An empty cell, ``nan`` and ``inf`` are missing values and no text, so a first row with one
is refused like any other row. An explicit delimiter is always honoured.

Beyond that the reader never guesses: a cell that is not a plain ASCII decimal number, a ragged
row, a non-finite value and a file that is not UTF-8 are a `ReadError` that names the 1-based
line.

The bytes may come from an untrusted door (MCP, CLI), so `parse_numbers` caps its input at
``TableFormat.max_bytes`` bytes and ``TableFormat.max_rows`` numeric rows and refuses more with
a `TableTooLargeError` that names the cap, the actual size and the option; it never
truncates. The defaults are `MAX_TABLE_BYTES` and `MAX_TABLE_ROWS`; options may raise a cap up
to the hard ceilings `MAX_TABLE_BYTES_CEILING` and `MAX_TABLE_ROWS_CEILING` and lower it to one,
and a value outside is a validation error of the options. Being options, the caps are part of
the reader's cache key. The byte cap is checked before the bytes are decoded or hashed; it is
what bounds memory, since a row cap alone admits one huge line.

The cost of a read is also per signal, so ``TableFormat.max_signals`` (default
`MAX_TABLE_SIGNALS`, at most `MAX_TABLE_SIGNALS_CEILING`) caps the number of signals, counted
before they cost: with ``orientation="columns"`` the cells of the first numeric row, counted from
its separators before any cell is converted; with ``"rows"`` the numeric rows, so the effective
row cap is the smaller of ``max_rows`` and ``max_signals``. A line ends at ``\n``, ``\r\n``
or a lone ``\r`` and nowhere else, so a file with CR-only line endings meets the row and signal
caps row by row; reported line numbers count the same three endings.

In ``"rows"`` orientation a row can be the whole file, so a row is converted without a Python
object per cell: a row that is plainly numbers and separators is checked as one line
and converted by NumPy into the float64 array; any other row is checked cell by cell, written
into the array as it goes. Both give the same numbers, bit for bit, and the same refusals.
"""

import array
import itertools
import logging
import math
import re
from collections.abc import Iterable, Iterator
from pathlib import PurePosixPath
from typing import Final, Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from spectrafit.errors import KEPT, SpectraFitError, describe
from spectrafit.project import Condition, RawSignal, SourceFile
from spectrafit.project.hashing import LABEL
from spectrafit.project.metadata import COUNTS_DECLARATION, Metadata, NoiseModel
from spectrafit.project.tiers import SubtractionRecord
from spectrafit.reading._files import ReadError, file_hash
from spectrafit.reading.axis_check import axis_warnings
from spectrafit.reading.counts import counting_sigma
from spectrafit.steps.files import AxisWarning, _is_empty

type Matrix = tuple[tuple[float, ...], ...]
type Numbers = npt.NDArray[np.float64]
"""The numeric rows of a table as one two-dimensional float64 array, row by cell."""
type _Array = npt.NDArray[np.float64]
type _Series = tuple[_Array, _Array, _Array | None]
type Orientation = Literal["columns", "rows"]
"""Whether the spectra of a table are its columns or its rows."""

_LOG: Final = logging.getLogger(__name__)
"""Warns when a header cannot be placed on the table's columns."""

_NUMBER: Final = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", re.ASCII)
"""A plain ASCII decimal number; no ``nan``, ``inf``, underscore, hex or non-ASCII digit.

No part of the pattern can match the same digits two ways, so a long run of digits is linear.
"""

_MISSING: Final = re.compile(r"(?:[+-]?(?:nan|inf|infinity))?", re.ASCII | re.IGNORECASE)
"""A cell that stands for a missing or non-finite value: empty, ``nan`` or ``inf``."""

MAX_TABLE_BYTES: Final = 64 * 1024 * 1024
"""Default byte cap: 64 MiB, well above a transient-absorption matrix of 1 000 by
2 000 cells (about 20 MB of text) and a long-format map of 1 000 by 1 000 points."""

MAX_TABLE_ROWS: Final = 2**21
"""Default cap on numeric rows: 2**21, twice a long-format map of 1 000 by 1 000
points; comment, blank and header lines do not count."""

MAX_TABLE_BYTES_CEILING: Final = 256 * 2**20
"""Largest byte cap options may set: 256 MiB."""

MAX_TABLE_ROWS_CEILING: Final = 2**23
"""Largest row cap options may set: 2**23 numeric rows."""

MAX_TABLE_SIGNALS: Final = 2**12
"""Default cap on signals: 4 096 columns, spectra or distinct grid values."""

MAX_TABLE_SIGNALS_CEILING: Final = 2**16
"""Largest signal cap options may set: 65 536."""

type CapOption = Literal["max_bytes", "max_rows", "max_signals"]
"""The `TableFormat` field that sets a cap."""

_CEILINGS: Final[dict[CapOption, int]] = {
    "max_bytes": MAX_TABLE_BYTES_CEILING,
    "max_rows": MAX_TABLE_ROWS_CEILING,
    "max_signals": MAX_TABLE_SIGNALS_CEILING,
}
"""The ceiling of each cap, named in the next step of a refusal."""

_NUMBER_COMMA: Final = _NUMBER.pattern.replace(r"\.", ",")
"""`_NUMBER` with a decimal comma in place of the point."""


def _row_pattern(delimiter: str, decimal: str) -> re.Pattern[str]:
    """Compile the pattern of a row that is plainly numbers and separators.

    A row it matches splits into exactly the cells the cell-by-cell path finds, each a plain
    number, so converting the whole row at once gives the same values; blanks around a cell are
    ASCII spaces (and tabs between whitespace-delimited cells). A row it does not match is
    checked cell by cell. The repetition is possessive, so a long row is matched in linear time
    and constant memory.

    Args:
        delimiter (str): The delimiter of a `TableFormat`.
        decimal (str): The decimal mark.

    Returns:
        re.Pattern[str]: The pattern, for `re.Pattern.fullmatch` on a line.
    """
    number = _NUMBER_COMMA if decimal == "," else _NUMBER.pattern
    if delimiter == "whitespace":
        return re.compile(rf"[ \t]*{number}(?:[ \t]+{number})*+[ \t]*", re.ASCII)
    cell = rf" *{number} *"
    return re.compile(rf"{cell}(?:{re.escape(delimiter)}{cell})*+", re.ASCII)


_ROW: Final[dict[tuple[str, str], re.Pattern[str]]] = {
    (delimiter, decimal): _row_pattern(delimiter, decimal)
    for delimiter in ("whitespace", ",", ";", "\t")
    for decimal in (".", ",")
    if (delimiter, decimal) != (",", ",")
}
"""The plain-row pattern of each delimiter and decimal mark."""

_LINE_END: Final = re.compile(r"\r\n|\r|\n")
"""Where a line of a table ends; no other character that `str.splitlines` breaks at."""

_LINE_END_BYTES: Final = re.compile(rb"\r\n|\r|\n")
"""`_LINE_END` on the bytes of a file, to find its first line without decoding the rest."""

_BOM: Final = b"\xef\xbb\xbf"
"""The UTF-8 byte order mark that `parse_numbers` drops at the start of a file."""

_CELL: Final = re.compile(r"\S+")
"""One whitespace-delimited cell; ``\\s`` is the whitespace of `str.split` without arguments."""


class TableTooLargeError(SpectraFitError, ValueError):
    """A table exceeds the byte, row or signal cap of its `TableFormat`.

    A sibling of `ReadError`, not a subclass, so the error tree stays one level deep below
    `SpectraFitError` (as `NonRectangularGridError`); a door that reads tables catches both. The
    message names the actual size, the cap and the option that sets it; the next step names the
    ceiling up to which the option may be raised.
    """


class TableFormat(BaseModel):
    r"""How the text of a table is cut into numbers; shared by the columns and long readers.

    Attributes:
        delimiter (Literal['auto', 'whitespace', ',', ';', '\t']): What separates cells.
            ``"whitespace"`` splits on any run of blanks; ``",", ";"`` and tab split on the
            character and strip each cell; ``"auto"``, the default, is resolved from the file's
            path by `resolve_table` (commas for a ``.csv`` file, otherwise white space).
        decimal (Literal['.', ',']): The decimal mark of the numbers. A decimal comma cannot be
            combined with the delimiter ``","``.
        comment_prefix (str): Lines whose first non-blank characters are this text are skipped,
            like blank lines; one to four characters.
        header_rows (int): Number of lines to skip after the comment and blank lines at the
            start, for a header the file carries as text; not negative.
        max_bytes (int): The largest accepted file size in bytes, from 1 to
            `MAX_TABLE_BYTES_CEILING`; `MAX_TABLE_BYTES` by default.
        max_rows (int): The largest accepted number of numeric rows, from 1 to
            `MAX_TABLE_ROWS_CEILING`; `MAX_TABLE_ROWS` by default.
        max_signals (int): The largest accepted number of signals, from 1 to
            `MAX_TABLE_SIGNALS_CEILING`; `MAX_TABLE_SIGNALS` by default. What counts depends on
            the reader: the cells of the first row (columns), the numeric rows (rows) or the
            distinct x and y values (long tables).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    delimiter: Literal["auto", "whitespace", ",", ";", "\t"] = "auto"
    decimal: Literal[".", ","] = "."
    comment_prefix: str = Field(default="#", min_length=1, max_length=4)
    header_rows: int = Field(default=0, ge=0)
    max_bytes: int = Field(default=MAX_TABLE_BYTES, ge=1, le=MAX_TABLE_BYTES_CEILING)
    max_rows: int = Field(default=MAX_TABLE_ROWS, ge=1, le=MAX_TABLE_ROWS_CEILING)
    max_signals: int = Field(default=MAX_TABLE_SIGNALS, ge=1, le=MAX_TABLE_SIGNALS_CEILING)

    @model_validator(mode="after")
    def _marks_differ(self) -> Self:
        """Refuse a decimal comma together with the comma delimiter.

        Returns:
            Self: The unchanged model.

        Raises:
            ValueError: If both marks are a comma.
        """
        if self.decimal == "," and self.delimiter == ",":
            message = 'a decimal comma cannot be combined with delimiter ","'
            raise ValueError(message)
        return self


def _undeclared(declaration: SubtractionRecord | NoiseModel | None) -> bool:
    """Tell whether read options leave a declaration out, so their JSON leaves it out too.

    Args:
        declaration (SubtractionRecord | NoiseModel | None): The options' declaration.

    Returns:
        bool: True for no declaration.
    """
    return declaration is None


class ColumnsOptions(BaseModel):
    """Which cells of a table are the axis, the values, their sigma and a coordinate label.

    Indices count from 0. With ``orientation="columns"`` a spectrum is a column and
    ``axis_index``, ``value_indices`` and ``sigma_indices`` name columns; with ``"rows"`` a
    spectrum is a row and they name rows, so the table is read as its transpose.

    Attributes:
        table (TableFormat): How the text is cut into numbers.
        orientation (Literal['columns', 'rows']): Whether the spectra are the columns or the
            rows of the table.
        axis_index (int): The column (rows: the row) that holds the axis.
        value_indices (tuple[int, ...] | None): The columns (rows) that hold values, distinct;
            None means every one except the axis and the sigma columns (rows).
        sigma_indices (tuple[int, ...] | None): One sigma column (row) per value column (row),
            in the same order; None means no sigma. Needs ``value_indices``.
        label_index (int | None): The row (rows: the column) that holds one coordinate per
            spectrum, for example the delay of each transient-absorption row; it is not data.
            The cell of the axis in that line is ignored, so a table corner may hold any number.
            All of ``label_index``, ``label_name`` and ``label_unit`` or none.
        label_name (str | None): Name of the `Condition` made from each coordinate.
        label_unit (str | None): Unit of that condition.
        axis_unit (str): Unit of the axis, e.g. ``"eV"``; not empty.
        value_unit (str): Unit of the values, e.g. ``"a.u."``; not empty.
        static_subtraction (SubtractionRecord | None): The static background subtraction
            another program applied before the file was written, declared at read time;
            every signal of the file stores it. None for none, and then the
            options' JSON has no key, so their plan hash is unchanged.
        noise (NoiseModel | None): ``"counts"`` declares that the values are raw counts:
            the sigma of every point is then ``sqrt(max(y, 1))`` and every signal
            stores the declaration as the metadata item ``noise_model``. A negative or
            fractional value and ``sigma_indices`` beside it are refused when the file is read.
            None, the default, guesses nothing, and then the options' JSON has no key.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    table: TableFormat = TableFormat()
    orientation: Literal["columns", "rows"] = "columns"
    axis_index: int = Field(default=0, ge=0)
    value_indices: tuple[int, ...] | None = Field(default=None, min_length=1)
    sigma_indices: tuple[int, ...] | None = Field(default=None, min_length=1)
    label_index: int | None = Field(default=None, ge=0)
    label_name: str | None = Field(default=None, min_length=1)
    label_unit: str | None = None
    axis_unit: str = Field(min_length=1)
    value_unit: str = Field(min_length=1)
    static_subtraction: SubtractionRecord | None = Field(default=None, exclude_if=_undeclared)
    noise: NoiseModel | None = Field(default=None, exclude_if=_undeclared)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        """Check that the indices are distinct and the label and sigma settings complete.

        Returns:
            Self: The unchanged model.

        Raises:
            ValueError: If the label settings are partial, sigma indices lack value indices or
                differ in number, an index is negative or repeated, or the axis index is also
                a value or sigma index.
        """
        label = (self.label_index, self.label_name, self.label_unit)
        if any(item is None for item in label) and any(item is not None for item in label):
            message = "label_index, label_name and label_unit must be given together"
            raise ValueError(message)
        values = self.value_indices or ()
        sigmas = self.sigma_indices or ()
        if self.sigma_indices is not None and self.value_indices is None:
            message = "sigma_indices needs value_indices"
            raise ValueError(message)
        if len(sigmas) not in (0, len(values)):
            message = "sigma_indices needs one index per value index"
            raise ValueError(message)
        used = (self.axis_index, *values, *sigmas)
        if len(set(used)) != len(used) or min(used) < 0:
            message = (
                "axis_index, value_indices and sigma_indices must be distinct and not negative"
            )
            raise ValueError(message)
        return self


class ColumnsRead(BaseModel):
    """The signals of one table file.

    Attributes:
        signals (tuple[RawSignal, ...]): One signal per value column (row), in index order, at
            least one; all share one axis and one source file.
        labels (tuple[str, ...]): The label of each signal, in signal order, under a header
            (columns only): its column's header cell, or ``column_<n>`` where that cell is no
            label a ``source`` takes; empty without a header. Not part of a signal, so
            its content id does not depend on it.
        columns (tuple[int, ...]): The 1-based file column of each labelled signal, in signal
            order; empty exactly when ``labels`` is.
        axis_warnings (tuple[AxisWarning, ...]): Says that the axis looks like the wrong column
            (row); empty, and left out of the JSON, otherwise. It is no part of a signal.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    signals: tuple[RawSignal, ...] = Field(min_length=1)
    labels: tuple[str, ...] = ()
    columns: tuple[int, ...] = ()
    axis_warnings: tuple[AxisWarning, ...] = Field(default=(), exclude_if=_is_empty)


def _number(cell: str, decimal: str, line: int) -> float:
    """Parse one cell as a finite plain decimal number.

    Args:
        cell (str): The cell text, stripped.
        decimal (str): The decimal mark the file uses.
        line (int): The 1-based line number, for the message.

    Returns:
        float: The finite value.

    Raises:
        ReadError: If the cell is not a plain decimal number or overflows float64. The next step
            of a cell that stands for a missing value names the row, that of other text the
            options of the table.
    """
    text = cell.replace(",", ".") if decimal == "," else cell
    if (decimal == "," and "." in cell) or not _NUMBER.fullmatch(text):
        problem = f"line {line}: cell {_shown(cell)} is not a number"
        step = (
            "non-finite and empty cells are not read; remove or repair the row"
            if _MISSING.fullmatch(cell)
            else "check the table.delimiter, table.decimal and table.header_rows options"
        )
        raise ReadError(problem, step)
    value = float(text)
    if math.isinf(value):
        problem = f"line {line}: cell {_shown(cell)} is too large for float64"
        raise ReadError(problem, "remove or replace the value")
    return value


def _shown(cell: str) -> str:
    """Give a cell for a message, cut to a bounded length.

    Args:
        cell (str): The cell text.

    Returns:
        str: Its repr, at most 40 characters of the text.
    """
    return repr(cell if len(cell) <= 40 else cell[:40] + "...")  # noqa: PLR2004  # message bound


def _decode(raw: bytes) -> str:
    r"""Decode the file as UTF-8, a byte order mark allowed.

    Args:
        raw (bytes): The file's bytes.

    Returns:
        str: The text without a leading byte order mark.

    Raises:
        ReadError: If the bytes are not UTF-8; the message names the line of the first bad byte,
            counting ``\n``, ``\r\n`` and a lone ``\r`` as line ends. The offset of the bad
            byte counts from the start of the text after a byte order mark, so lines are counted
            in the bytes the decoder saw.
    """
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        seen, end = error.object, error.start
        line = (
            seen.count(b"\n", 0, end) + seen.count(b"\r", 0, end) - seen.count(b"\r\n", 0, end) + 1
        )
        problem = f"line {line}: the file is not UTF-8 text"
        raise ReadError(problem, "save the file as UTF-8") from None


def cap_refusal(head: str, option: CapOption, cap: int) -> tuple[str, str]:
    """Give the problem and next step of a `TableTooLargeError` for one cap.

    Args:
        head (str): What the table has, e.g. ``"the table has 5 numeric rows"``.
        option (CapOption): The `TableFormat` field that sets the cap.
        cap (int): The value of that field.

    Returns:
        tuple[str, str]: The problem, naming the actual value, the cap and the option, and the
            next step, naming the ceiling up to which the option may be raised.
    """
    problem = f"{head}, over {option}={cap} (option `{option}`)"
    step = f"raise {option} in the table options (at most {_CEILINGS[option]}) or split the file"
    return problem, step


def check_table_size(raw: bytes, options: TableFormat) -> None:
    """Refuse bytes beyond the byte cap, before anything else reads them.

    Args:
        raw (bytes): The file's bytes.
        options (TableFormat): The table options; ``max_bytes`` bytes are accepted exactly.

    Raises:
        TableTooLargeError: If ``raw`` has more than ``options.max_bytes`` bytes.
    """
    if len(raw) > options.max_bytes:
        problem, step = cap_refusal(
            f"the file has {len(raw)} bytes", "max_bytes", options.max_bytes
        )
        raise TableTooLargeError(problem, step)


def _iter_lines(text: str) -> Iterator[str]:
    r"""Give the lines of a text one at a time, as ``_LINE_END.split(text)`` lists them.

    The text of a table with short lines costs one `str` per line, about 50 bytes each, when
    all lines are listed at once; here only the current line exists beside the text.

    Args:
        text (str): The decoded table.

    Yields:
        str: Each line without its ``\n``, ``\r\n`` or ``\r``; after the last line end an empty
            line, as `re.Pattern.split` gives it.
    """
    start = 0
    for match in _LINE_END.finditer(text):
        yield text[start : match.start()]
        start = match.end()
    yield text[start:]


def _data_lines(lines: Iterable[str], options: TableFormat) -> int:
    """Count the lines that are neither blank nor comments, without parsing them.

    Args:
        lines (Iterable[str]): Lines of the table after the header rows were skipped.
        options (TableFormat): The comment prefix.

    Returns:
        int: How many of ``lines`` would be numeric rows.
    """
    return sum(
        1
        for line in lines
        if (text := line.strip()) and not text.startswith(options.comment_prefix)
    )


def _cells(line: str, options: TableFormat) -> list[str]:
    """Split one line into its cells.

    Args:
        line (str): One line of the table, without its line end.
        options (TableFormat): The delimiter.

    Returns:
        list[str]: The cells, not yet stripped; with ``"whitespace"`` the runs of non-blanks.
    """
    if options.delimiter == "whitespace":
        return line.split()
    return line.strip(" \r").split(options.delimiter)


def _cell_count(line: str, options: TableFormat) -> int:
    """Count the cells of a line from its separators, without splitting or converting them.

    Equal to ``len(_cells(line, options))`` for every line; it allocates no cell.

    Args:
        line (str): One line of the table, without its line end.
        options (TableFormat): The delimiter.

    Returns:
        int: The number of cells.
    """
    if options.delimiter == "whitespace":
        return sum(1 for _ in _CELL.finditer(line))
    return line.count(options.delimiter) + 1


def _row_cap(options: TableFormat, orientation: Orientation | None) -> tuple[int, CapOption]:
    """Give the effective cap on numeric rows and the option that sets it.

    In ``"rows"`` orientation each numeric row is a signal, so the cap is the smaller of
    ``max_rows`` and ``max_signals``; on a tie ``max_rows`` is named.

    Args:
        options (TableFormat): The caps.
        orientation (Orientation | None): The orientation of the reader, or None.

    Returns:
        tuple[int, CapOption]: The cap and the option to name in a refusal.
    """
    if orientation == "rows" and options.max_signals < options.max_rows:
        return options.max_signals, "max_signals"
    return options.max_rows, "max_rows"


def _check_width(line: str, options: TableFormat) -> None:
    """Refuse a first row with more cells than ``max_signals``, before any cell is converted.

    Args:
        line (str): The first numeric row.
        options (TableFormat): The delimiter and the signal cap.

    Raises:
        TableTooLargeError: If the row has more than ``max_signals`` cells.
    """
    width = _cell_count(line, options)
    if width > options.max_signals:
        head = f"the first row has {width} cells"
        problem, step = cap_refusal(head, "max_signals", options.max_signals)
        raise TableTooLargeError(problem, step)


def _refuse_ragged(number: int, width: int, first: int) -> None:
    """Refuse a row whose number of cells differs from the first row.

    Args:
        number (int): The 1-based line number.
        width (int): The number of cells of the line.
        first (int): The number of cells of the first row.

    Raises:
        ReadError: Always; the message names the line and both widths.
    """
    problem = f"line {number}: {width} cells, but the first row has {first}"
    raise ReadError(problem, "make every row the same length or skip the line")


def _iter_cells(line: str, options: TableFormat) -> Iterator[str]:
    """Give the cells of a line one at a time, as `_cells` lists them, without a list.

    Args:
        line (str): One line of the table, without its line end.
        options (TableFormat): The delimiter.

    Yields:
        str: Each cell, not yet stripped.
    """
    if options.delimiter == "whitespace":
        yield from (match.group() for match in _CELL.finditer(line))
        return
    text = line.strip(" \r")
    start = 0
    while (end := text.find(options.delimiter, start)) >= 0:
        yield text[start:end]
        start = end + 1
    yield text[start:]


def _plain_count(text: str, options: TableFormat) -> int:
    """Count the cells of a stripped plain row from its bytes, without a Python object per cell.

    Args:
        text (str): A row that `_ROW` matched, without blanks at either end.
        options (TableFormat): The delimiter.

    Returns:
        int: The number of cells: one more than the separators, where with ``"whitespace"`` a
            separator is a run of spaces and tabs.
    """
    if options.delimiter != "whitespace":
        return text.count(options.delimiter) + 1
    codes = np.frombuffer(text.encode("ascii"), dtype=np.uint8)
    blank = (codes == ord(" ")) | (codes == ord("\t"))
    return int(np.count_nonzero(blank[:-1] & ~blank[1:])) + 1


def _plain_row(line: str, options: TableFormat) -> Numbers | None:
    """Convert a row that is plainly numbers and separators with NumPy, in one pass.

    Args:
        line (str): One line of the table, without its line end.
        options (TableFormat): The delimiter and decimal mark.

    Returns:
        Numbers | None: The finite values of the row, one per cell, or None if the row is not
            plain or a value overflows float64; the caller then checks it cell by cell.
    """
    if not _ROW[options.delimiter, options.decimal].fullmatch(line):
        return None
    text = line.strip(" \t")
    if options.decimal == ",":
        text = text.replace(",", ".")
    separator = " " if options.delimiter == "whitespace" else options.delimiter
    values = np.fromstring(text, dtype=np.float64, sep=separator)
    if values.size != _plain_count(text, options) or not np.isfinite(values).all():
        return None
    return values


def _row_values(line: str, options: TableFormat, number: int, width: int | None) -> Numbers:
    """Convert one row in ``"rows"`` orientation without a Python object per cell.

    A plain row is converted by `_plain_row`; any other row is counted, then checked and
    written cell by cell into a preallocated array, so its cost stays one float64 per cell.

    Args:
        line (str): One line of the table, without its line end.
        options (TableFormat): The delimiter and decimal mark.
        number (int): The 1-based line number, for messages.
        width (int | None): The number of cells of the first row, or None for the first row.

    Returns:
        Numbers: The values of the row, one per cell.

    A row that differs in length from the first, or a cell that is not a finite plain decimal
    number, is a `ReadError`: the same refusal as the cell-by-cell path, in the same order.
    """
    plain = _plain_row(line, options)
    count = plain.size if plain is not None else _cell_count(line, options)
    if width is not None and count != width:
        _refuse_ragged(number, count, width)
    if plain is not None:
        return plain
    values = np.empty(count, dtype=np.float64)
    for index, cell in enumerate(_iter_cells(line, options)):
        values[index] = _number(cell.strip(), options.decimal, number)
    return values


def _cell_values(
    line: str, options: TableFormat, number: int, width: int | None, *, columns: bool
) -> list[float]:
    """Convert one row cell by cell, for the columns and long readers.

    Args:
        line (str): One line of the table, without its line end.
        options (TableFormat): The delimiter and decimal mark.
        number (int): The 1-based line number, for messages.
        width (int | None): The number of cells of the first row, or None for the first row.
        columns (bool): Whether the orientation is ``"columns"``; then a later row is counted
            from its separators before it is split.

    Returns:
        list[float]: The values of the row, one per cell.

    A row that differs in length from the first or a cell that is not a finite plain decimal
    number is a `ReadError`.
    """
    if width is not None and columns and _cell_count(line, options) != width:
        _refuse_ragged(number, _cell_count(line, options), width)
    cells = _cells(line, options)
    if width is not None and len(cells) != width:
        _refuse_ragged(number, len(cells), width)
    return [_number(cell.strip(), options.decimal, number) for cell in cells]


def parse_numbers(
    raw: bytes, options: TableFormat, *, orientation: Orientation | None = None
) -> Numbers:
    r"""Read the numeric rows of a text table into one float64 array.

    Comment lines, blank lines and the first ``header_rows`` other lines are skipped; every
    remaining line is one row of finite numbers and all rows have the same length. A line ends at
    ``\n``, ``\r\n`` or a lone ``\r``. The size is checked before the bytes
    are decoded. When a row beyond the row cap is reached, the rest of the text is only counted,
    not parsed, so the refusal states the real number of rows.

    The orientation says what a signal is: with ``"columns"`` the cells of the first
    numeric row are counted from its separators against ``max_signals`` before they are
    converted; with ``"rows"`` the row cap is the smaller of ``max_rows`` and ``max_signals``,
    and a row is converted without a Python object per cell; with None (the long
    reader) no signal is counted here. The values are collected in one flat float64 buffer, so
    a table costs eight bytes per cell beside its text, and the lines are cut from the text one
    at a time, so a line costs no string beyond the one being read.

    Args:
        raw (bytes): The file's bytes.
        options (TableFormat): Delimiter, decimal mark, comment prefix, header rows and caps;
            ``"auto"`` without a path is white space.
        orientation (Orientation | None): What a signal of the table is, or None.

    Returns:
        Numbers: The rows of the table, at least one, as a rows by cells array.

    Raises:
        TableTooLargeError: If ``raw`` has more than ``max_bytes`` bytes, more numeric rows than
            the row cap, or (columns) a first row of more than ``max_signals`` cells; the message
            names the actual size, the cap and the option.
        ReadError: If the file is not UTF-8, a cell is not a finite plain decimal number, a row
            differs in length from the first, or no row is left; the message names the 1-based
            line of the file.
    """
    check_table_size(raw, options)
    options = resolve_table(raw, None, options)
    cap, option = _row_cap(options, orientation)
    values = array.array("d")
    width: int | None = None
    read = 0
    skipped = 0
    lines = _iter_lines(_decode(raw))
    for number, line in enumerate(lines, start=1):
        text = line.strip()
        if not text or text.startswith(options.comment_prefix):
            continue
        if skipped < options.header_rows:
            skipped += 1
            continue
        if read >= cap:
            actual = read + _data_lines(itertools.chain((line,), lines), options)
            problem, step = cap_refusal(f"the table has {actual} numeric rows", option, cap)
            raise TableTooLargeError(problem, step)
        if width is None and orientation == "columns":
            _check_width(line, options)
        if orientation == "rows":
            row = _row_values(line, options, number, width)
            values.frombytes(memoryview(row).cast("B"))
            width = row.size if width is None else width
        else:
            cells = _cell_values(line, options, number, width, columns=orientation == "columns")
            values.extend(cells)
            width = len(cells) if width is None else width
        read += 1
    if width is None:
        problem = "the file has no numeric rows"
        raise ReadError(problem, "check table.header_rows and table.comment_prefix")
    return np.frombuffer(values, dtype=np.float64).reshape(read, width)


def parse_table(
    raw: bytes, options: TableFormat, *, orientation: Orientation | None = None
) -> Matrix:
    r"""Read the numeric rows of a text table as tuples of floats.

    The same reading, caps and refusals as `parse_numbers`, which the readers use; this form
    holds one Python float per cell, so it suits small tables.

    Args:
        raw (bytes): The file's bytes.
        options (TableFormat): Delimiter, decimal mark, comment prefix, header rows and caps.
        orientation (Orientation | None): What a signal of the table is, or None.

    Returns:
        Matrix: The rows of the table, at least one.

    A table beyond a cap is a `TableTooLargeError` and a file that cannot be read a `ReadError`
    that names the 1-based line, as in `parse_numbers`.
    """
    numbers = parse_numbers(raw, options, orientation=orientation)
    return tuple(tuple(float(value) for value in row) for row in numbers)


def _line(matrix: npt.NDArray[np.float64], index: int, what: str) -> npt.NDArray[np.float64]:
    """Take one column of the matrix, or fail with a message that names the index.

    Args:
        matrix (npt.NDArray[np.float64]): The table as columns (spectra) by rows (points).
        index (int): The column to take.
        what (str): What the column is, for the message.

    Returns:
        npt.NDArray[np.float64]: A view of the column, not a copy: `RawSignal` copies its arrays
            when it validates them, so a copy here would only double the peak memory.

    Raises:
        ReadError: If the index is out of range.
    """
    if index >= matrix.shape[1]:
        problem = f"{what} {index} is out of range: the table has {matrix.shape[1]} of them"
        raise ReadError(problem, "correct the index in the options")
    return matrix[:, index]


def source_of(raw: bytes, path: str) -> SourceFile:
    """Make the source record of a file.

    Args:
        raw (bytes): The file's bytes.
        path (str): The project-relative path.

    Returns:
        SourceFile: Path and content hash.

    Raises:
        ReadError: If the path is not a portable project-relative path.
    """
    try:
        return SourceFile(path=path, sha256=file_hash(raw))
    except ValidationError:
        problem = "the path is not a portable project-relative path"
        raise ReadError(problem, "give a relative path inside the project") from None


def _without_row(matrix: npt.NDArray[np.float64], index: int) -> npt.NDArray[np.float64]:
    """Drop one row of a matrix, as a view where the row is the first or the last.

    Args:
        matrix (npt.NDArray[np.float64]): The table, series by column and point by row.
        index (int): The row to drop, in range.

    Returns:
        npt.NDArray[np.float64]: The other rows; a view for the first and the last row (the
            usual place of a label line), a copy of the matrix for one in between.
    """
    if index == 0:
        return matrix[1:]
    if index == matrix.shape[0] - 1:
        return matrix[:-1]
    return np.delete(matrix, index, axis=0)


def _series_matrix(
    table: Numbers, options: ColumnsOptions
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64] | None]:
    """Arrange the table as one column per series and cut the label line off.

    Args:
        table (Numbers): The parsed rows.
        options (ColumnsOptions): Where the label line is and which way the spectra run.

    Returns:
        tuple[npt.NDArray[np.float64], npt.NDArray[np.float64] | None]: The data, series by
            column and point by row without the label line, and the label line (one entry per
            column) or None.

    Raises:
        ReadError: If the label index is out of range.
    """
    matrix = table.T if options.orientation == "rows" else table
    if options.label_index is None:
        return matrix, None
    if options.label_index >= matrix.shape[0]:
        problem = f"label_index {options.label_index} is out of range"
        raise ReadError(problem, "correct the index in the options")
    labels = matrix[options.label_index].copy()
    return _without_row(matrix, options.label_index), labels


def header_names(raw: bytes, options: TableFormat) -> tuple[str, ...]:
    """Return the cells of the last header line of a table, or none without a header.

    Comment and blank lines are passed over as `parse_numbers` does; the last of the first
    ``header_rows`` other lines is split by the delimiter before any cell is stripped, so an
    empty cell (an unnamed index column) keeps its position and every name stays on its column.

    Args:
        raw (bytes): The file's bytes.
        options (TableFormat): Delimiter, comment prefix and header rows.

    Returns:
        tuple[str, ...]: One name per cell; empty when ``header_rows`` is 0.
    """
    if options.header_rows == 0:
        return ()
    seen = 0
    for line in _iter_lines(_decode(raw)):
        text = line.strip()
        if not text or text.startswith(options.comment_prefix):
            continue
        seen += 1
        if seen == options.header_rows:
            cells = (
                text.split() if options.delimiter == "whitespace" else line.split(options.delimiter)
            )
            return tuple(cell.strip() for cell in cells)
    return ()


def column_labels(
    names: tuple[str, ...], values: tuple[int, ...], *, width: int
) -> tuple[str, ...]:
    """Return the label of each value column: its header cell, or ``column_<n>``.

    A cell that is no label (empty, a colon, so never a hash, or over 128 characters) gives
    way to ``column_<n>`` with the 1-based column ``n``, so a door never names a step its
    ``source`` refuses. A header whose cell count differs from the table's ``width``, under
    any delimiter, cannot tell which column lost or gained a name (R's ``write.table`` with
    row names omits the axis's), so no name is placed: every column is named by its number
    and a warning names both counts. A header as wide as the table is placed cell by cell,
    an empty cell included.

    Args:
        names (tuple[str, ...]): The header cells, from `header_names`; empty for none.
        values (tuple[int, ...]): The 0-based value columns, in signal order.
        width (int): The table's number of columns.

    Returns:
        tuple[str, ...]: One label per value column; empty without a header.
    """
    if not names:
        return ()
    if len(names) != width:
        _LOG.warning(
            "the header has %d cells and the table %d columns, so no header name is placed; "
            "each column is named column_<n>",
            len(names),
            width,
            extra=KEPT,
        )
    placed = names if len(names) == width else ("",) * width
    cells = (placed[i] for i in values)
    return tuple(
        cell if LABEL.fullmatch(cell) else f"column_{i + 1}"
        for cell, i in zip(cells, values, strict=True)
    )


def _signal(
    columns: _Series,
    source: SourceFile,
    options: ColumnsOptions,
    label: float | None,
) -> RawSignal:
    """Build one signal, turning a validation failure into a `ReadError`.

    Args:
        columns (_Series): The shared axis, the values and the sigma or None.
        source (SourceFile): The file the signal comes from.
        options (ColumnsOptions): Units, label name, the declared static subtraction and noise.
        label (float | None): The coordinate of this series, or None without a label.

    Returns:
        RawSignal: The signal.

    Raises:
        ReadError: If the signal is not valid, for example fewer than two points or a sigma
            that is not positive. A sigma of zero is the square root of zero counts more often
            than a wrong index, so its next step says how counts are read.
    """
    axis, values, sigma = columns
    try:
        conditions = (
            ()
            if label is None or options.label_name is None
            else (Condition(name=options.label_name, value=label, unit=options.label_unit or ""),)
        )
        return RawSignal(
            axis=axis,
            values=values,
            axis_unit=options.axis_unit,
            value_unit=options.value_unit,
            source=source,
            conditions=conditions,
            sigma=sigma,
            metadata=Metadata(items=() if options.noise is None else (COUNTS_DECLARATION,)),
            static_subtraction=options.static_subtraction,
        )
    except ValidationError as error:
        problem = f"the table does not make a valid signal: {describe(error)}"
        step = (
            'for raw counts leave out sigma_indices and read with noise="counts", or write '
            "sqrt(max(N, 1)) into the sigma column"
            if "sigma must be positive" in problem
            else "check the axis, value and sigma indices"
        )
        raise ReadError(problem, step) from None


def _cell_name(index: int, names: tuple[str, ...], options: ColumnsOptions) -> str:
    """Name a column (rows: a row) of the table for a message, with its header cell if any.

    Args:
        index (int): The 0-based index.
        names (tuple[str, ...]): The header cells; empty for none.
        options (ColumnsOptions): The orientation.

    Returns:
        str: For example ``column 3 ('err')``, counted from 1.
    """
    kind = "column" if options.orientation == "columns" else "row"
    header = f" ({_shown(names[index])})" if index < len(names) and names[index] else ""
    return f"{kind} {index + 1}{header}"


def _refuse_sigma_beside_counts(options: ColumnsOptions, names: tuple[str, ...]) -> None:
    """Refuse a sigma column in a file whose values are declared as counts.

    Args:
        options (ColumnsOptions): The options.
        names (tuple[str, ...]): The header cells; empty for none.

    Raises:
        ReadError: If both are given; the message names the first sigma column (row).
    """
    if options.noise is None or options.sigma_indices is None:
        return
    named = _cell_name(options.sigma_indices[0], names, options)
    problem = f"{named} gives a sigma, but values declared as counts get theirs from the counts"
    raise ReadError(problem, "leave out sigma_indices, or leave out noise to use the file's sigma")


def _first_content_line(raw: bytes, comment_prefix: str) -> str | None:
    r"""Give the first line of a file that `parse_numbers` neither skips as blank nor as a comment.

    The lines are cut, stripped and skipped as `parse_numbers` does: a line ends at ``\n``,
    ``\r\n`` or a lone ``\r``, a leading byte order mark is dropped, a line that `str.strip`
    empties is blank, and a stripped line that starts with the comment prefix is a comment. Only
    the lines up to that line are decoded.

    Args:
        raw (bytes): The file's bytes.
        comment_prefix (str): The comment prefix of the table.

    Returns:
        str | None: The line as the parse sees it, not stripped; None if the file has no such
            line or that line is not UTF-8, which `parse_numbers` then refuses with its number.
    """
    start = len(_BOM) if raw.startswith(_BOM) else 0
    while True:
        match = _LINE_END_BYTES.search(raw, start)
        end = len(raw) if match is None else match.start()
        try:
            line = raw[start:end].decode("utf-8")
        except UnicodeDecodeError:
            return None
        text = line.strip()
        if text and not text.startswith(comment_prefix):
            return line
        if match is None:
            return None
        start = match.end()


def _has_text(line: str, table: TableFormat) -> bool:
    """Tell whether a cell of a line with a decimal point is text, as in a header.

    A plain decimal number is no text, whatever its size, and neither is a cell that stands for a
    missing value (`_MISSING`): a row of data with a gap is left to the parse, which refuses it
    and names its line.

    Args:
        line (str): One line of the table, without its line end.
        table (TableFormat): The resolved delimiter.

    Returns:
        bool: True if at least one cell is neither a number nor a missing value.
    """
    cells = (cell.strip() for cell in _iter_cells(line, table))
    return any(not _NUMBER.fullmatch(cell) and not _MISSING.fullmatch(cell) for cell in cells)


def resolve_table(raw: bytes, path: str | None, table: TableFormat) -> TableFormat:
    """Give the table format a file is parsed with: ``"auto"`` replaced by a delimiter.

    A table with any other delimiter is returned as given, so an explicit ``"whitespace"`` keeps
    its meaning. ``"auto"`` is the comma for a path whose suffix is ``.csv`` in any case and a
    decimal point; there, at ``header_rows=0``, a first line with a cell of text is one header row
    (`_has_text`). A ``.csv`` whose first content line holds no comma, everywhere else, and without
    a path, ``"auto"`` is white space.

    Args:
        raw (bytes): The file's bytes.
        path (str | None): The project-relative path, whose suffix decides; None for none.
        table (TableFormat): The table options given with the read.

    Returns:
        TableFormat: The format to parse the file with; its delimiter is never ``"auto"``.
    """
    if table.delimiter != "auto":
        return table
    csv = path is not None and PurePosixPath(path).suffix.lower() == ".csv"
    first = _first_content_line(raw, table.comment_prefix) if csv else None
    if not csv or table.decimal != "." or (first is not None and "," not in first):
        return table.model_copy(update={"delimiter": "whitespace"})
    comma = table.model_copy(update={"delimiter": ","})
    if table.header_rows == 0 and first is not None and _has_text(first, comma):
        return comma.model_copy(update={"header_rows": 1})
    return comma


def read_columns(raw: bytes, *, path: str, options: ColumnsOptions) -> ColumnsRead:
    """Read a delimited table as one signal per value column (or row).

    Args:
        raw (bytes): The file's bytes.
        path (str): The project-relative path recorded as the signals' source.
        options (ColumnsOptions): Format, orientation, indices, label and units.

    Returns:
        ColumnsRead: The signals, sharing one axis and one `SourceFile`; with a label each
            carries its coordinate as a `Condition`, and each carries the options' declared
            static subtraction; under a header (columns only) the labels name each
            signal's column (see `column_labels`). A warning says when the axis looks like the
            wrong column (see `spectrafit.reading.axis_check`); a header cell is named in it only
            where the header is as wide as the table.

    The delimiter ``"auto"`` is resolved from the path as `resolve_table` says: commas, and a
    text first line as the header, for a ``.csv`` file.

    A file beyond a cap of ``options.table`` is a `TableTooLargeError` (see `parse_numbers`); the
    byte cap is checked before the file is hashed.

    Raises:
        ReadError: If the file cannot be parsed (see `parse_numbers`), an index is out of range,
            no value column is left, the path is not portable, a signal is not valid, or values
            declared as counts are none or come with a sigma column.
    """
    check_table_size(raw, options.table)
    source = source_of(raw, path)
    resolved = resolve_table(raw, path, options.table)
    table = parse_numbers(raw, resolved, orientation=options.orientation)
    matrix, labels = _series_matrix(table, options)
    axis = _line(matrix, options.axis_index, "axis_index")
    sigmas = options.sigma_indices
    values = options.value_indices
    if values is None:
        values = tuple(i for i in range(matrix.shape[1]) if i != options.axis_index)
    if not values:
        problem = "the table has no value column besides the axis"
        raise ReadError(problem, "check axis_index and value_indices")
    names = header_names(raw, resolved) if options.orientation == "columns" else ()
    _refuse_sigma_beside_counts(options, names)
    placed = names if len(names) == matrix.shape[1] else ()
    warned = axis_warnings(
        matrix,
        values,
        options,
        path=path,
        name=lambda index: _cell_name(index, placed, options),
    )
    signals: list[RawSignal] = []
    for position, index in enumerate(values):
        column = _line(matrix, index, "value index")
        sigma = None if sigmas is None else _line(matrix, sigmas[position], "sigma index")
        if options.noise is not None:
            sigma = counting_sigma(axis, column, _cell_name(index, names, options))
        label = None if labels is None else float(labels[index])
        signals.append(_signal((axis, column, sigma), source, options, label))
    named = column_labels(names, values, width=matrix.shape[1])
    numbers = tuple(i + 1 for i in values) if named else ()
    return ColumnsRead(signals=tuple(signals), labels=named, columns=numbers, axis_warnings=warned)
