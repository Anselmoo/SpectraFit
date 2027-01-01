r"""Detect the format of a data file from its first 64 KiB, by content alone.

`detect_format` makes one bounded read of at most `HEAD_BYTES` from a binary stream and names the
reader that fits: one of the six formats of `READERS`. It takes no path: an extension, missing or
wrong, plays no part, so the answer is the same for ``a.csv``, ``a`` and ``a.dat``.

What the head can and cannot tell apart. A reader *would accept* a file if it is not refused by the
reader's own conditions, as `Read` calls the reader under ``"auto"`` with default table options,
whatever the path and the caps; the detector copies those conditions and no stricter ones:

- ``columns``: two or more numeric rows (an axis of two points) of one width of at least two,
  after any text lines; one row is enough in a cut head, which may continue.
- ``long``: rows of at least three numbers (columns 0, 1, 2 are x, y, z, others are ignored) in
  which no ``(x, y)`` pair repeats, there are as many rows as ``n_x * n_y`` pairs, and ``n_x >= 2``.
  Any row order, any ordering of the values.
- ``kimopack_sia`` (tabs) and ``skultrafast`` (any blanks): the detector runs the readers' own
  steps, `blank_corner` then `parse_numbers` with ``orientation="rows"``, on the whole lines of the
  head. They accept two or more lines of at least three cells and of one width, every cell a number
  except the first cell of the first line, the corner, which is replaced by ``0`` whatever it
  holds (cut at ASCII blanks, so a no-break space belongs to the corner). The axis need not be
  ordered, the delays need be neither ordered nor distinct, and the number format is any plain
  decimal (``%.18e`` is no condition). A blank corner is a cell of a tab file; with blanks it
  swallows the first axis value. At most 4 096 lines: the readers' signal cap refuses more.
- HDF5: a signature and names, as below.

The rule. A table and a matrix can be the same bytes: ``7100.0 0.01 0.02`` / ``7101.0 0.02 0.03``
is a table of three columns and a delay matrix whose corner is 7100. The table is the ordinary
case, so:

- A file that ``columns`` fits and that a matrix reader or ``read_long`` would accept too is
  detected as ``columns``; `DetectedFormat.also` names the other formats. The read door turns
  that into a visible warning (`ReadWarning`). This covers blank- or tab-separated tables of
  three or more columns, matrices with a numeric corner (the ``0`` that ``numpy.savetxt``
  writes), a constant second column, and a table longer than the head, whose rest may still
  turn out to be a map.
- Clear signs win over ``columns`` and give no ``also``. A blank or text corner is no table:
  only a matrix reader reads it, so ``kimopack_sia`` (tabs, blank corner) or ``skultrafast``
  (blanks) is detected. A complete grid of at least two x and two y values, seen whole, is a map
  and is ``long``, in commas or semicolons as in blanks or tabs. A head cut by 64 KiB never shows
  a map, since the lines after it may repeat a pair.
- Refused, naming the candidates: a text corner over tabs, which fits both matrix readers; a
  file in HDF5 that two markers score alike; anything no reader takes (no candidates).

The cost, named: a matrix whose corner is a number is read as a table of columns, with a
warning. ``file_type`` or ``options.table`` always wins and silences the warning; it is also how
a user reads such a file as a matrix. A head cut by 64 KiB shows only the start of the file: a
matrix there needs one complete line, not two, and any ``(x, y)`` pairs that are all different
could start a map in the rest, as long as ``n_x * n_y`` stays within the row ceiling of the
readers (`MAX_TABLE_ROWS_CEILING`, and `MAX_TABLE_SIGNALS_CEILING` for each axis).

How HDF5 is scored:

- The HDF5 signature at byte 0 or at a user-block offset (512, 1024, 2048, ...) gives ``hdf5`` score
  2, plus 1 if the head holds the attribute name ``NX_class`` (NeXus). The names of pandas' fixed
  layout (`_PANDAS_NAMES`), all of them, give ``kimopack_hdf5`` score 3. libhdf5 never runs on the
  bytes here, so this is a scan of the head: a file whose object headers lie beyond 64 KiB
  shows no marker and is plain ``hdf5``; a file with both kinds of marker ties and is refused. HDF4
  and PDF match nothing.
- Text: a map scores 3, ``columns`` 2, a matrix reader or a map that is not shown whole 1; the
  best score alone wins, so a shared best score is the refusal above.

Examples:
    >>> import io
    >>> detect_format(io.BytesIO(b"1.0 2.0\n2.0 3.0\n")).format
    'columns'
    >>> found = detect_format(io.BytesIO(b"7100 0.1 0.2\n7101 0.3 0.4\n"))
    >>> found.format, found.also
    ('columns', ('skultrafast',))
"""

import math
import re
from collections.abc import Mapping, Sequence
from typing import BinaryIO, Final, Literal, override

from pydantic import BaseModel, ConfigDict

from spectrafit.errors import SpectraFitError
from spectrafit.reading._files import ReadError
from spectrafit.reading.columns import (
    MAX_TABLE_ROWS_CEILING,
    MAX_TABLE_SIGNALS_CEILING,
    TableFormat,
    TableTooLargeError,
    parse_numbers,
)
from spectrafit.reading.timeresolved import blank_corner
from spectrafit.steps.files import DataFormat

HEAD_BYTES: Final = 64 * 1024
"""The most bytes `detect_format` reads from a file."""

FormatName = DataFormat
"""A format `detect_format` names."""

Delimiter = Literal[",", ";", "\t", "whitespace"]
"""The cell separator of a text format."""

READERS: Final[Mapping[FormatName, str]] = {
    "columns": "read_columns",
    "long": "read_long",
    "kimopack_sia": "read_kimopack_sia",
    "kimopack_hdf5": "read_kimopack_hdf5",
    "skultrafast": "read_skultrafast",
    "hdf5": "open_hdf5",
}
"""The reader of each detectable format, by its name in `spectrafit.reading`."""

_HDF5_SIGNATURE: Final = b"\x89HDF\r\n\x1a\n"
_BOM: Final = b"\xef\xbb\xbf"
_LINE_END: Final = re.compile(r"\r\n|\n|\r")
_NUMBER: Final = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", re.ASCII)
_DELIMITERS: Final[tuple[Delimiter, ...]] = (",", ";", "\t", "whitespace")
_PANDAS_NAMES: Final = (b"pandas_type", b"axis0", b"axis1", b"block0_items", b"block0_values")
_MIN_WIDTH: Final = 2
_MIN_ROWS: Final = 2
_MIN_RUNS: Final = 2
_LONG_WIDTH: Final = 3
_MATRIX_WIDTH: Final = 3
_MATRIX_LINES: Final = 2


class DetectedFormat(BaseModel):
    """The format `detect_format` found.

    Attributes:
        format (FormatName): The format; `READERS` names its reader.
        delimiter (Delimiter | None): The cell separator of a text format; None for HDF5.
        score (int): The score of the format; the next best was lower.
        examined (int): The bytes read from the file, at most `HEAD_BYTES`.
        also (tuple[FormatName, ...]): For ``columns`` only: the other formats whose readers would
            accept the file too, in the order ``long``, ``kimopack_sia``, ``skultrafast``; empty
            when no other reader takes it, and for every other format.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    format: FormatName
    delimiter: Delimiter | None
    score: int
    examined: int
    also: tuple[FormatName, ...] = ()


class FormatNotDetectedError(SpectraFitError, ValueError):
    """No format fits a file, or two or more fit it equally; the detector never guesses.

    Attributes:
        candidates (tuple[FormatName, ...]): The formats tied for the best score; empty if none
            fits.
    """

    def __init__(
        self, problem: str, next_step: str, candidates: tuple[FormatName, ...] = ()
    ) -> None:
        """Store the message and the tied formats.

        Args:
            problem (str): What went wrong.
            next_step (str): What the reader can do about it.
            candidates (tuple[FormatName, ...]): The formats tied for the best score.
        """
        super().__init__(problem, next_step)
        self.candidates: tuple[FormatName, ...] = candidates

    @override
    def __reduce__(
        self,
    ) -> tuple[type["FormatNotDetectedError"], tuple[str, str, tuple[FormatName, ...]]]:
        """Pickle with the candidates, which ``args`` alone would lose.

        Returns:
            tuple[type['FormatNotDetectedError'], tuple[str, str, tuple[FormatName, ...]]]: The
                class and the arguments that rebuild this error.
        """
        return (type(self), (self.problem, self.next_step, self.candidates))


class _Candidate(BaseModel):
    """One format that fits the head, with its score.

    Attributes:
        format (FormatName): The format.
        delimiter (Delimiter | None): Its cell separator; None for HDF5.
        score (int): Its score.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    format: FormatName
    delimiter: Delimiter | None
    score: int


def _number(cell: str) -> float | None:
    """Read a cell as a finite plain decimal number.

    Returns:
        float | None: The number; None if the cell is anything else, or overflows.
    """
    if _NUMBER.fullmatch(cell) is None:
        return None
    value = float(cell)
    return value if math.isfinite(value) else None


def _hdf5_candidates(head: bytes) -> list[_Candidate]:
    """Score the HDF5 formats of a head that carries the signature.

    Returns:
        list[_Candidate]: ``hdf5`` always, ``kimopack_hdf5`` when all `_PANDAS_NAMES` are present.
    """
    found = [_Candidate(format="hdf5", delimiter=None, score=2 + (b"NX_class" in head))]
    if all(name in head for name in _PANDAS_NAMES):
        found.append(_Candidate(format="kimopack_hdf5", delimiter=None, score=3))
    return found


def _has_hdf5_signature(head: bytes) -> bool:
    """Tell whether the HDF5 signature stands at byte 0 or at a user-block offset.

    Returns:
        bool: True for offset 0 or 512, 1024, 2048, ... within the head.
    """
    offset = 0
    while offset < len(head):
        if head.startswith(_HDF5_SIGNATURE, offset):
            return True
        offset = 512 if offset == 0 else offset * 2
    return False


def _whole_lines(head: bytes, *, cut: bool) -> bytes:
    """Drop the last partial line of a head cut by the limit.

    Args:
        head (bytes): The bytes read.
        cut (bool): True if the file may continue past the head.

    Returns:
        bytes: The head, to its last line end if it is cut, byte order mark kept.
    """
    if cut and not head.endswith((b"\n", b"\r")):
        return head[: max(head.rfind(b"\n"), head.rfind(b"\r")) + 1]
    return head


def _lines(body: bytes) -> list[str] | None:
    """Split a text body into its content lines.

    Args:
        body (bytes): The whole lines of the head.

    Returns:
        list[str] | None: The lines that are neither blank nor comments, tabs kept; None if the
            body is not UTF-8 text.
    """
    try:
        text = body.removeprefix(_BOM).decode("utf-8")
    except UnicodeDecodeError:
        return None
    lines = _LINE_END.split(text)
    return [line for line in lines if line.strip() and not line.strip().startswith("#")]


def _split(line: str, delimiter: Delimiter) -> list[str]:
    """Cut a line into cells; a tab keeps a blank first cell, white space drops blanks.

    Returns:
        list[str]: The cells, stripped.
    """
    if delimiter == "whitespace":
        return line.split()
    return [cell.strip() for cell in line.split(delimiter)]


def _numeric_body(
    lines: Sequence[str], delimiter: Delimiter
) -> tuple[list[list[float]], int] | None:
    """Give the numbers of a file that is text lines, then rows of one width of at least two.

    Returns:
        tuple[list[list[float]], int] | None: The rows and the number of text lines before them;
            None if the lines do not fit.
    """
    rows: list[list[float]] = []
    headers = 0
    for line in lines:
        cells = _split(line, delimiter)
        numbers = [_number(cell) for cell in cells]
        if all(number is not None for number in numbers):
            rows.append([number for number in numbers if number is not None])
        elif rows:
            return None
        else:
            headers += 1
    width = len(rows[0]) if rows else 0
    if width < _MIN_WIDTH or any(len(row) != width for row in rows):
        return None
    return rows, headers


def _full_grid(x: Sequence[float], y: Sequence[float]) -> bool:
    """Tell whether two columns hold every pair of their values once, in any order.

    Returns:
        bool: True for at least two values of each; a table with distinct x never qualifies.
    """
    n_x, n_y = len(set(x)), len(set(y))
    pairs = set(zip(x, y, strict=True))
    return min(n_x, n_y) >= _MIN_RUNS and len(x) == len(pairs) == n_x * n_y


def _is_map(rows: Sequence[Sequence[float]], *, cut: bool) -> bool:
    """Tell whether the first two columns are the full grid of a map, in a file seen whole.

    A head cut by 64 KiB never shows one: the lines after it may repeat a pair, and then no
    map reader accepts the file.

    Args:
        rows (Sequence[Sequence[float]]): The numeric rows, three columns or more.
        cut (bool): True if the file may continue past the head.

    Returns:
        bool: True for every pair of at least two x and two y values exactly once, in any order.
    """
    return not cut and _full_grid([row[0] for row in rows], [row[1] for row in rows])


def _long_reads(rows: Sequence[Sequence[float]], *, cut: bool) -> bool:
    """Tell whether `read_long` accepts the file, or may accept it once the rest is seen.

    Args:
        rows (Sequence[Sequence[float]]): The numeric rows, three columns or more.
        cut (bool): True if the file may continue past the head.

    Returns:
        bool: In a file seen whole: no pair repeats, there are ``n_x * n_y`` rows and ``n_x >= 2``.
            In a cut head: no pair repeats and the pairs seen could still be completed to a grid
            within the ceilings of the readers.
    """
    pairs = {(row[0], row[1]) for row in rows}
    if len(pairs) != len(rows):
        return False
    n_x, n_y = len({p[0] for p in pairs}), len({p[1] for p in pairs})
    if not cut:
        return n_x >= _MIN_RUNS and len(rows) == n_x * n_y
    return n_x * n_y <= MAX_TABLE_ROWS_CEILING and max(n_x, n_y) <= MAX_TABLE_SIGNALS_CEILING


def _matrix_shape(body: bytes, table: TableFormat) -> tuple[int, int] | None:
    r"""Read the body as the matrix readers do, and give the shape of what they would read.

    Args:
        body (bytes): The whole lines of the head.
        table (TableFormat): ``"\t"`` for `read_kimopack_sia`, ``"whitespace"`` for
            `read_skultrafast`.

    Returns:
        tuple[int, int] | None: The lines and the cells of a line after `blank_corner` made the
            corner a number, then `parse_numbers` read the rows; None if the reader refuses.
    """
    try:
        numbers = parse_numbers(blank_corner(body, table), table, orientation="rows")
    except (ReadError, TableTooLargeError):
        return None
    return int(numbers.shape[0]), int(numbers.shape[1])


def _numeric_corner(body: bytes, table: TableFormat) -> bool:
    """Tell whether the body is numbers all through, the corner included.

    Returns:
        bool: True if `parse_numbers` reads the body as it is.
    """
    try:
        parse_numbers(body, table, orientation="rows")
    except (ReadError, TableTooLargeError):
        return False
    return True


def _matrix_candidates(body: bytes, *, cut: bool) -> tuple[list[_Candidate], bool]:
    """List the delay-matrix readers that accept the body, each with score 1.

    Args:
        body (bytes): The whole lines of the head.
        cut (bool): True if the file may continue past the head: one line then is enough.

    Returns:
        tuple[list[_Candidate], bool]: ``kimopack_sia`` for tabs and ``skultrafast`` for blanks,
            as the readers accept them: at least `_MATRIX_WIDTH` cells in each of at least
            `_MATRIX_LINES` lines, within the caps. The flag is True if one of them reads a
            corner that is no number (a blank or a label).
    """
    found: list[_Candidate] = []
    labelled = False
    for name, delimiter in (("kimopack_sia", "\t"), ("skultrafast", "whitespace")):
        table = TableFormat(delimiter=delimiter)
        shape = _matrix_shape(body, table)
        if shape is None or shape[1] < _MATRIX_WIDTH or shape[0] < (1 if cut else _MATRIX_LINES):
            continue
        found.append(_Candidate(format=name, delimiter=delimiter, score=1))
        labelled = labelled or not _numeric_corner(body, table)
    return found, labelled


def _long_candidate(lines: Sequence[str], delimiter: Delimiter, *, cut: bool) -> _Candidate | None:
    """Score ``long`` for one delimiter: 3 for a complete grid seen whole, 1 for a possible map.

    Args:
        lines (Sequence[str]): The content lines.
        delimiter (Delimiter): The cell separator to try.
        cut (bool): True if the file may continue past the head.

    Returns:
        _Candidate | None: None if the lines give no numeric rows under this separator, or
            `read_long` would not accept them.
    """
    body = _numeric_body(lines, delimiter)
    if body is None:
        return None
    rows, headers = body
    if len(rows) < _MIN_ROWS and not cut:
        return None
    if len(rows[0]) < _LONG_WIDTH or not (headers == 0 or delimiter == ","):
        return None
    if not _long_reads(rows, cut=cut):
        return None
    return _Candidate(format="long", delimiter=delimiter, score=3 if _is_map(rows, cut=cut) else 1)


def _table_candidates(lines: Sequence[str], *, cut: bool) -> list[_Candidate]:
    """Score ``columns`` (2) with the first delimiter that fits, and ``long`` with any that does.

    ``long`` scores 3 for a complete grid seen whole, a clear sign that beats ``columns``, and 1
    for a file that only could be a map. Its separator may differ from the table's: a file that
    mixes tabs and blanks reads as ``columns`` under the first and as ``long`` under the second.

    Args:
        lines (Sequence[str]): The content lines.
        cut (bool): True if the file may continue past the head.

    Returns:
        list[_Candidate]: Empty if no delimiter gives rows of numbers.
    """
    for delimiter in _DELIMITERS:
        body = _numeric_body(lines, delimiter)
        if body is None or (len(body[0]) < _MIN_ROWS and not cut):
            continue
        found = [_Candidate(format="columns", delimiter=delimiter, score=2)]
        longs = (_long_candidate(lines, other, cut=cut) for other in _DELIMITERS)
        found += [first for first in longs if first is not None][:1]
        return found
    return []


def _text_candidates(body: bytes, lines: Sequence[str], *, cut: bool) -> list[_Candidate]:
    """Score the text formats of a head.

    A blank or text corner is a clear sign: only the matrix readers are candidates then.

    Args:
        body (bytes): The whole lines of the head.
        lines (Sequence[str]): Its content lines.
        cut (bool): True if the file may continue past the head.

    Returns:
        list[_Candidate]: Every text format whose reader accepts the lines.
    """
    matrices, labelled = _matrix_candidates(body, cut=cut)
    if labelled:
        return matrices
    return [*_table_candidates(lines, cut=cut), *matrices]


def _candidates(head: bytes, *, cut: bool) -> list[_Candidate]:
    """Score every format against the head.

    Returns:
        list[_Candidate]: The formats that fit; empty if none.
    """
    if _has_hdf5_signature(head):
        return _hdf5_candidates(head)
    body = _whole_lines(head, cut=cut)
    lines = _lines(body)
    return [] if lines is None else _text_candidates(body, lines, cut=cut)


def _refusal_text(tied: Sequence[FormatName]) -> tuple[str, str]:
    """Give the problem and the next step for no match or a tie.

    Returns:
        tuple[str, str]: Naming the tied formats, or all formats if none fits.
    """
    if tied:
        return (
            f"the file fits {', '.join(tied)} equally well",
            "name its type yourself (file_type), or say how its table is written (options.table)",
        )
    return (
        f"the file matches none of the formats {', '.join(READERS)}",
        "check the file, or name its type (file_type) or how its table is written (options.table)",
    )


def detect_format(file: BinaryIO) -> DetectedFormat:
    """Name the format of a file from the first `HEAD_BYTES` of its content.

    One ``file.read(HEAD_BYTES)``: nothing else is read, seeked or opened, and the extension of
    the file is never consulted.

    Args:
        file (BinaryIO): The file, positioned at its start.

    Returns:
        DetectedFormat: The one format with the best score; for ``columns`` also the other
            formats that would accept the file (`DetectedFormat.also`).

    Raises:
        FormatNotDetectedError: If no format fits, or the best score is shared; `candidates` holds
            the tied formats.
    """
    head = file.read(HEAD_BYTES)
    found = _candidates(head, cut=len(head) >= HEAD_BYTES)
    best = max((c.score for c in found), default=0)
    tied = [c for c in found if c.score == best]
    if len(tied) != 1:
        names = tuple(c.format for c in tied)
        raise FormatNotDetectedError(*_refusal_text(names), names)
    winner = tied[0]
    also = tuple(c.format for c in found if c is not winner) if winner.format == "columns" else ()
    return DetectedFormat(
        format=winner.format,
        delimiter=winner.delimiter,
        score=winner.score,
        examined=len(head),
        also=also,
    )
