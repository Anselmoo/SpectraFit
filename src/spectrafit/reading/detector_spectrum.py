"""Reduced spectra of a planar detector: two text layouts into an L0 signal.

A camera image that was already summed along the straight side of its lines is one spectrum. Two
layouts of such files are read here, each with its own options:

- ``PixelCountsOptions``: a table of exactly two columns, the detector pixel and the counts. The
  axis stays in pixels; `spectrafit.modules.detector_axis` turns it into energy.
- ``DataBlockOptions``: a text of tagged blocks. Only the rows between the line ``<DATA>`` and the
  line ``</DATA>`` are read, by default with commas between the cells, the energy in the second
  column and the counts in the last but one. Every other block is ignored and may hold any bytes.

The block layout follows a description of such files (column order, tags) and is not tested with a
real file. So nothing is skipped by position. A row before the first number of the
block is refused with its line number until ``table.header_rows`` says to skip it, and a block
without its closing tag is a cut-off file and is refused.

The incident energy is not in either file. The caller gives it, like a temperature or a field, as a
`Condition`; `INCIDENT_ENERGY` is the name the energy calibration looks for.
"""

import re
from typing import Annotated, Final, Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from spectrafit.errors import describe
from spectrafit.project.conditions import Condition
from spectrafit.project.metadata import COUNTS_DECLARATION, Metadata, NoiseModel
from spectrafit.project.tiers import RawSignal
from spectrafit.reading._files import ReadError
from spectrafit.reading.columns import (
    ColumnsRead,
    TableFormat,
    check_table_size,
    parse_numbers,
    resolve_table,
    source_of,
)
from spectrafit.reading.counts import counting_sigma

type _Array = npt.NDArray[np.float64]

PIXEL_UNIT: Final = "pixel"
"""The axis unit of a spectrum that has no energy axis yet."""

INCIDENT_ENERGY: Final = "incident_energy"
"""Name of the `Condition` that holds the incident energy of a spectrum."""

_OPEN: Final = b"<DATA>"
_CLOSE: Final = b"</DATA>"
_LINE_END: Final = re.compile(rb"\r\n|\r|\n")
_COLUMNS: Final = 2


class PixelCountsOptions(BaseModel):
    """How a two-column table of pixel and counts is read.

    Attributes:
        layout (Literal['pixel_counts']): Discriminator.
        table (TableFormat): Delimiter, decimal mark, header rows and caps.
        value_unit (str): Unit of the values; ``"counts"`` by default.
        noise (NoiseModel | None): ``"counts"`` declares raw counts, so sigma is
            ``sqrt(max(y, 1))``; None, the default, gives no sigma.
        conditions (tuple[Condition, ...]): What was set for this spectrum, for example the
            incident energy under the name `INCIDENT_ENERGY`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    layout: Literal["pixel_counts"] = "pixel_counts"
    table: TableFormat = TableFormat()
    value_unit: str = Field(default="counts", min_length=1)
    noise: NoiseModel | None = None
    conditions: tuple[Condition, ...] = ()


class DataBlockOptions(BaseModel):
    """How the ``<DATA>`` block of a tagged text is read.

    Attributes:
        layout (Literal['data_block']): Discriminator.
        table (TableFormat): Delimiter (a comma by default), decimal mark, header rows inside
            the block and caps; ``"auto"`` means white space, or commas for a ``.csv`` path.
        axis_index (int): Column of the axis, from 0; negative counts from the end.
        value_index (int): Column of the values, from 0; negative counts from the end.
        axis_unit (str): Unit of the axis; ``"eV"`` by default.
        value_unit (str): Unit of the values; ``"counts"`` by default.
        noise (NoiseModel | None): As in `PixelCountsOptions`.
        conditions (tuple[Condition, ...]): As in `PixelCountsOptions`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    layout: Literal["data_block"] = "data_block"
    table: TableFormat = TableFormat(delimiter=",")
    axis_index: int = 1
    value_index: int = -2
    axis_unit: str = Field(default="eV", min_length=1)
    value_unit: str = Field(default="counts", min_length=1)
    noise: NoiseModel | None = None
    conditions: tuple[Condition, ...] = ()


type DetectorSpectrumOptions = Annotated[
    PixelCountsOptions | DataBlockOptions, Field(discriminator="layout")
]
"""The options of one of the two layouts."""


def _data_block(raw: bytes) -> bytes:
    r"""Cut the rows of the one data block out of a tagged text, at their line numbers.

    Args:
        raw (bytes): The file's bytes, at most ``table.max_bytes`` of them.

    Returns:
        bytes: One empty line for every line up to the opening tag, then the block, so a line
            number in a later message is the line number of the file.

    Raises:
        ReadError: If there is not exactly one opening tag, or no closing tag after it.
    """
    lines = _LINE_END.split(raw)
    tags = [line.strip() for line in lines]
    opened = [number for number, tag in enumerate(tags) if tag == _OPEN]
    if len(opened) != 1:
        problem = f"the file has {len(opened)} lines <DATA>, a spectrum has one"
        raise ReadError(problem, "check that the file is one spectrum in the block layout")
    start = opened[0] + 1
    if _CLOSE not in tags[start:]:
        problem = f"the block <DATA> of line {start} is not closed, so the file is cut off"
        raise ReadError(problem, "copy the file again, complete to its last line")
    return b"\n" * start + b"\n".join(lines[start : tags.index(_CLOSE, start)])


def _column(table: _Array, index: int, option: str) -> _Array:
    """Take one column by an index that may count from the end.

    Args:
        table (_Array): The rows of the block.
        index (int): The index.
        option (str): Name of the option, for the message.

    Returns:
        _Array: The column.

    Raises:
        ReadError: If the table has no such column.
    """
    width = table.shape[1]
    if not -width <= index < width:
        problem = f"{option} is {index}, but the block has {width} columns"
        raise ReadError(problem, f"set {option} to a column of the block")
    return table[:, index].copy()


def _require_one_direction(axis: _Array) -> None:
    """Refuse an axis that repeats a value or turns.

    Args:
        axis (_Array): The axis as read.

    Raises:
        ReadError: If the axis does not strictly rise or strictly fall.
    """
    with np.errstate(over="ignore"):  # an infinite step keeps its sign
        steps = np.sign(np.diff(axis))
    bad = np.flatnonzero(steps * steps[:1] <= 0.0)
    if bad.size:
        problem = (
            f"the axis repeats or turns at point {int(bad[0]) + 2} ({float(axis[bad[0] + 1])!r})"
        )
        raise ReadError(problem, "check that the axis column is the pixel or the energy")


def read_detector_spectrum(
    raw: bytes, *, path: str, options: DetectorSpectrumOptions
) -> ColumnsRead:
    r"""Read one reduced detector spectrum.

    A file beyond a cap of ``options.table`` is a `TableTooLargeError`; the byte cap is checked
    before the file is hashed or split.

    Args:
        raw (bytes): The file's bytes.
        path (str): The project-relative path recorded as the signal's source.
        options (DetectorSpectrumOptions): The layout and its settings.

    Returns:
        ColumnsRead: Exactly one signal, points in file order, with the options' conditions.

    Raises:
        ReadError: If the layout does not fit the file, a cell is not a finite number, the axis
            repeats a value or turns, values declared as counts are none, or the path is not
            portable.

    Examples:
        >>> read = read_detector_spectrum(
        ...     b"0 12\n1 40\n2 11\n", path="a.txt", options=PixelCountsOptions()
        ... )
        >>> read.signals[0].axis_unit, read.signals[0].values.tolist()
        ('pixel', [12.0, 40.0, 11.0])
    """
    check_table_size(raw, options.table)
    source = source_of(raw, path)
    if isinstance(options, DataBlockOptions):
        resolved = resolve_table(b"", path, options.table)
        table = parse_numbers(_data_block(raw), resolved, orientation="columns")
        axis = _column(table, options.axis_index, "axis_index")
        values = _column(table, options.value_index, "value_index")
        axis_unit = options.axis_unit
        if options.axis_index % table.shape[1] == options.value_index % table.shape[1]:
            problem = "axis_index and value_index name the same column"
            raise ReadError(problem, "name two different columns of the block")
    else:
        resolved = resolve_table(raw, path, options.table)
        table = parse_numbers(raw, resolved, orientation="columns")
        if table.shape[1] != _COLUMNS:
            problem = f"the table has {table.shape[1]} columns, pixel and counts are two"
            raise ReadError(problem, "read a table of more columns with read_columns")
        axis, values, axis_unit = table[:, 0].copy(), table[:, 1].copy(), PIXEL_UNIT
    _require_one_direction(axis)
    counted = options.noise is not None
    sigma = counting_sigma(axis, values, "the counts column") if counted else None
    try:
        signal = RawSignal(
            axis=axis,
            values=values,
            sigma=sigma,
            axis_unit=axis_unit,
            value_unit=options.value_unit,
            source=source,
            conditions=options.conditions,
            metadata=Metadata(items=(COUNTS_DECLARATION,)) if counted else Metadata(),
        )
    except ValidationError as error:
        problem = f"the file does not make a valid signal: {describe(error)}"
        raise ReadError(problem, "check the options and the rows of the file") from None
    return ColumnsRead(signals=(signal,))
