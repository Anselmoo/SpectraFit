"""One fit per pixel of a stored map, and its report with the pixel coordinates.

A pixel is fitted as any 1-D spectrum is: `map_items` turns the rows of a `SignalMap` into batch
items on the shared axis, `run_batch` fits them, and `map_fit_report` puts the coordinates of the
pixels beside the rows of the results table::

    table = run_batch(map_items(plane), model, seed_policy="propose")
    text = map_fit_csv(map_fit_report(plane, table))

The map itself stores no fit. The report names the map by its content hash instead,
so ``read_map_fit_csv(text)`` can be matched with the map it came from. Every pixel has a row
there, also one whose fit failed: the row then has the status and the reason and no numbers.

Two things about uncertainty:

- A map whose points share noise along the axis (``sigma_correlated``) is refused, as such a
  signal is.
- ``scale_sigma``, the relative uncertainty of a factor that a whole row shares, is no part of
  any fit. It moves the heights and areas of one pixel together and adds to their scatter from
  pixel to pixel, so the report carries it beside the points used.
"""

import csv
import hashlib
import io
from collections.abc import Sequence
from itertools import groupby
from typing import Final, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    JsonValue,
    NonNegativeInt,
    TypeAdapter,
    model_validator,
)

from spectrafit.errors import SpectraFitError, describe, shorten
from spectrafit.fitting.batch import (
    MAX_RESULTS_CHARACTERS,
    OLD_HEADER_NEXT,
    OLD_HEADER_PROBLEM,
    RESULTS_CSV_COLUMNS,
    BatchItem,
    ParameterRow,
    ResultsTable,
    batch_key,
    has_old_columns,
    parameter_cells,
    parameter_row_at,
    row_count_problem,
)
from spectrafit.fitting.run import fit_data_from_signal
from spectrafit.project.annotation_export import with_log_comments, without_log_comments
from spectrafit.project.annotations import AnnotationLog
from spectrafit.project.conditions import Condition
from spectrafit.project.hashing import ContentHash, recorded_plan_hash, stored_id
from spectrafit.project.identities import Digest
from spectrafit.project.maps import SignalMap
from spectrafit.project.tiers import OperationRef, PreparedSignal
from spectrafit.schema import canonical_json

__all__ = [
    "MAP_FIT_CSV_COLUMNS",
    "MapFitError",
    "MapFitReport",
    "MapFitRow",
    "PixelCoordinate",
    "map_fit_csv",
    "map_fit_report",
    "map_items",
    "pixel_signal",
    "read_map_fit_csv",
]

_JSON: Final = TypeAdapter(JsonValue)
"""Reads JSON text as a `JsonValue`; built once, since a type adapter is costly to make."""

_DOMAIN: Final = b"spectrafit/map-fit-report/v1\n"
"""Separates the digest of a report from every other digest."""

_MAP_COLUMNS: Final = (
    "map_id",
    "coordinate",
    "coordinate_unit",
    "second_coordinate",
    "second_unit",
    "pixel_count",
)
_PIXEL_COLUMNS: Final = ("coordinate_value", "second_value", "points_used", "scale_sigma")

MAP_FIT_CSV_COLUMNS: Final = (*_MAP_COLUMNS, *_PIXEL_COLUMNS, "unit", *RESULTS_CSV_COLUMNS)
"""The columns of `map_fit_csv`, in order: what holds for the map, what holds for the pixel, the
unit of value and sigma, then the columns of the results table, whose ``index`` is the pixel.

``pixel_count`` is the number of pixels of the map and ``row_count``, the last column, the number of
lines below the header. Both are the same on every line, so a report that was cut off is found, also
where it ends with a whole pixel."""

_NEXT: Final = "read the whole text that map_fit_csv wrote"

_OLD_HEADER_NEXT: Final = (
    f"{OLD_HEADER_NEXT}, and the column pixel_count after second_unit, which holds the number of "
    "pixels on every line"
)
"""`OLD_HEADER_NEXT` with the second column that a report of a map has in addition."""

_FROZEN: Final = ConfigDict(frozen=True, extra="forbid")


class MapFitError(SpectraFitError, ValueError):
    """A map and its fits do not go together, or a text is no report of a map.

    The message names the cause and a next step.
    """


class PixelCoordinate(BaseModel):
    """One coordinate of every pixel, as the map has it.

    Attributes:
        name (str): What the coordinate is, e.g. ``"incident_energy"``.
        unit (str): Its unit.
        values (tuple[FiniteFloat, ...]): Its value at each pixel, in pixel order.
    """

    model_config = _FROZEN

    name: str = Field(min_length=1)
    unit: str = Field(min_length=1)
    values: tuple[FiniteFloat, ...]


class MapFitRow(BaseModel):
    """One parameter or derived quantity of one pixel.

    Attributes:
        parameter (ParameterRow): The row of the results table; its index is the pixel.
        unit (str | None): Unit of value and sigma; None exactly for a pixel without a result.
    """

    model_config = _FROZEN

    parameter: ParameterRow
    unit: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _check_unit(self) -> Self:
        """Require a unit with a value and none without.

        Returns:
            Self: The unchanged row.

        Raises:
            ValueError: A named row has no unit, or a row without a result has one.
        """
        if (self.unit is None) != (self.parameter.name is None):
            message = "a row has a unit exactly when it has a name"
            raise ValueError(message)
        return self


class MapFitReport(BaseModel):
    """The fits of every pixel of a map, with the coordinates of the pixels.

    Attributes:
        map_id (ContentHash): The id of the fitted map.
        coordinates (tuple[PixelCoordinate, ...]): The map's one or two coordinates.
        points_used (tuple[NonNegativeInt, ...]): Per pixel the points that are not masked.
        scale_sigma (tuple[float, ...] | None): Per pixel the relative uncertainty of a factor
            its whole row shares, which no sigma of a row here contains; None if the map has none.
        rows (tuple[MapFitRow, ...]): The rows of the results table in pixel order, at least one
            for each pixel.
    """

    model_config = _FROZEN

    map_id: ContentHash
    coordinates: tuple[PixelCoordinate, ...] = Field(min_length=1, max_length=2)
    points_used: tuple[NonNegativeInt, ...] = Field(min_length=1)
    scale_sigma: tuple[float, ...] | None = None
    rows: tuple[MapFitRow, ...]

    @model_validator(mode="after")
    def _check_pixels(self) -> Self:
        """Require every pixel in every part of the report.

        Returns:
            Self: The unchanged report.

        Raises:
            ValueError: A part has another number of pixels, the coordinates share a name, a
                ``scale_sigma`` is negative or not finite, or a pixel has no row or one out of
                order.
        """
        pixels = len(self.points_used)
        scale = () if self.scale_sigma is None else self.scale_sigma
        sizes = {len(coordinate.values) for coordinate in self.coordinates}
        if self.scale_sigma is not None:
            sizes.add(len(scale))
        if sizes != {pixels}:
            message = f"coordinates and scale_sigma need one value per pixel ({pixels})"
            raise ValueError(message)
        if len({coordinate.name for coordinate in self.coordinates}) != len(self.coordinates):
            message = "the two coordinates need different names"
            raise ValueError(message)
        if not all(0.0 <= value < float("inf") for value in scale):
            message = "scale_sigma must be finite and not negative"
            raise ValueError(message)
        if [pixel for pixel, _ in groupby(self.rows, _pixel_of)] != list(range(pixels)):
            message = "a report has rows for every pixel, in pixel order"
            raise ValueError(message)
        return self

    @property
    def content_digest(self) -> Digest:
        """Name the report by its content.

        Returns:
            Digest: ``sha256:`` of a domain tag and the canonical JSON of every field.
        """
        body = _JSON.validate_json(self.model_dump_json())
        return "sha256:" + hashlib.sha256(_DOMAIN + canonical_json(body)).hexdigest()


def _pixel_of(row: MapFitRow) -> int:
    # the pixel a row belongs to
    return row.parameter.index


def _signal_at(plane: SignalMap, map_id: ContentHash, pixel: int) -> PreparedSignal:
    """Take one row of a map as a signal.

    Args:
        plane (SignalMap): The map.
        map_id (ContentHash): Its id, taken once for all pixels.
        pixel (int): The row, on the map.

    Returns:
        PreparedSignal: See `pixel_signal`.
    """
    parameters = canonical_json({"pixel": pixel}).decode()
    at = tuple(
        Condition(name=c.name, value=float(c.values[pixel]), unit=c.unit) for c in plane.coordinates
    )
    return PreparedSignal(
        parents=(map_id,),
        operation=OperationRef(
            name="map_pixel", digest=recorded_plan_hash("map_pixel", parameters)
        ),
        axis=plane.axis,
        values=plane.values[pixel],
        axis_unit=plane.axis_unit,
        value_unit=plane.value_unit,
        sigma=plane.sigma[pixel] if plane.sigma else None,
        masked=plane.masked[pixel] if plane.masked else (),
        sigma_correlated=plane.sigma_correlated,
        conditions=(*plane.conditions, *at),
        metadata=plane.metadata,
    )


def pixel_signal(plane: SignalMap, pixel: int) -> PreparedSignal:
    """Take the spectrum of one pixel out of a map, to look at it or fit it alone.

    Args:
        plane (SignalMap): The map.
        pixel (int): The pixel, from 0 in the order of the map.

    Returns:
        PreparedSignal: The row as it is, bit for bit, on the axis of the map, with its sigma and
            mask; the map is its parent and the coordinates are added to its conditions. Its fit
            equals the fit of the pixel in a batch.

    Raises:
        MapFitError: The map has no such pixel.
    """
    if not 0 <= pixel < len(plane.values):
        problem = f"pixel {pixel} is not in the map"
        raise MapFitError(problem, f"give a pixel from 0 to {len(plane.values) - 1}")
    return _signal_at(plane, stored_id(plane), pixel)


def map_items(plane: SignalMap) -> tuple[BatchItem, ...]:
    """Turn every pixel of a map into an item of a batch.

    Args:
        plane (SignalMap): The map.

    Returns:
        tuple[BatchItem, ...]: One item per pixel in the order of the map, labelled
            ``pixel <index>``, a fully masked one included.

    Raises:
        FitError: The points of the map share noise along the axis.
    """  # noqa: DOC502  # raised by fit_data_from_signal
    map_id = stored_id(plane)
    return tuple(
        BatchItem(
            label=f"pixel {pixel}", data=fit_data_from_signal(_signal_at(plane, map_id, pixel))
        )
        for pixel in range(len(plane.values))
    )


def _unit_of(table: ResultsTable, row: ParameterRow) -> str | None:
    """Look up the unit of a row of the long view.

    Args:
        table (ResultsTable): The table the row is from.
        row (ParameterRow): The row.

    Returns:
        str | None: The unit the fit derived; None for a row without a result.
    """
    result = table.rows[row.index].result
    if result is None or row.name is None:
        return None
    if row.kind == "derived":
        return next(quantity.unit for quantity in result.derived if quantity.name == row.name)
    return result.parameter_units[row.name]


def map_fit_report(plane: SignalMap, table: ResultsTable) -> MapFitReport:
    """Put the coordinates of the pixels beside their fits.

    The key of the table covers labels and data of every item, so it is taken again from the
    map: a table of other data cannot get the coordinates of this one.

    Args:
        plane (SignalMap): The map.
        table (ResultsTable): What `run_batch` returned for `map_items` of the map.

    Returns:
        MapFitReport: Every row of the table's long view, in pixel order.

    Raises:
        MapFitError: The table holds the fits of other data.
    """
    key = batch_key(
        map_items(plane),
        table.template,
        settings=table.settings,
        seed_policy=table.seed_policy,
        finding=table.finding,
        halt_on_error=table.halt_on_error,
        tau=table.tau,
        selection=table.selection,
    )
    if key != table.batch_key:
        problem = "the table is not the fits of this map"
        raise MapFitError(problem, "fit map_items of the map with run_batch and pass that table")
    return MapFitReport(
        map_id=stored_id(plane),
        coordinates=tuple(
            PixelCoordinate(name=c.name, unit=c.unit, values=tuple(c.values.tolist()))
            for c in plane.coordinates
        ),
        points_used=tuple((~plane.masked_plane()).sum(axis=1).tolist()),
        scale_sigma=None if plane.scale_sigma is None else tuple(plane.scale_sigma.tolist()),
        rows=tuple(
            MapFitRow(parameter=row, unit=_unit_of(table, row)) for row in table.parameter_rows()
        ),
    )


def map_fit_csv(report: MapFitReport, *, annotations: AnnotationLog | None = None) -> str:
    """Write a report as CSV text.

    Args:
        report (MapFitReport): The report.
        annotations (AnnotationLog | None): The annotation log of the project the map comes from;
            a report does not know its project, so without the argument there is no log.

    Returns:
        str: The header `MAP_FIT_CSV_COLUMNS` and one line per row, each with the coordinates of
            its pixel, the number of pixels and the number of lines. Floats are written by
            ``repr``, which reads back to the same float; an absent value is an empty cell. The
            entries of the log follow as comment lines after an empty line, which
            `read_map_fit_csv` skips.
    """
    first, *rest = report.coordinates
    second = rest[0] if rest else None
    names = (report.map_id, first.name, first.unit)
    names += ("", "") if second is None else (second.name, second.unit)
    names += (str(len(report.points_used)),)
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(MAP_FIT_CSV_COLUMNS)
    for row in report.rows:
        pixel = _pixel_of(row)
        at = (
            repr(first.values[pixel]),
            "" if second is None else repr(second.values[pixel]),
            str(report.points_used[pixel]),
            "" if report.scale_sigma is None else repr(report.scale_sigma[pixel]),
        )
        cells = parameter_cells(row.parameter)
        writer.writerow((*names, *at, row.unit or "", *cells, str(len(report.rows))))
    return with_log_comments(buffer.getvalue(), annotations)


def _lines_of(text: str) -> list[list[str]]:
    """Cut the text of a report into its lines of cells.

    Args:
        text (str): The CSV text; the annotation log at its end is skipped and does not count
            towards the length.

    Returns:
        list[list[str]]: The lines after the header, each with a cell for every column.

    Raises:
        MapFitError: The text is too long, no CSV, or has another header, a line of another length
            or no line below its header. For a header with the other column names the error names
            the columns to change.
    """
    report = without_log_comments(text)
    if len(report) > MAX_RESULTS_CHARACTERS:
        problem = f"the text has {len(report)} characters, more than {MAX_RESULTS_CHARACTERS}"
        raise MapFitError(problem, "write the map as several smaller ones")
    table = csv.reader(io.StringIO(report, newline=""))
    lines: list[list[str]] = []
    try:
        header = tuple(next(table, ()))
        if header != MAP_FIT_CSV_COLUMNS:
            if has_old_columns(header, MAP_FIT_CSV_COLUMNS):
                raise MapFitError(OLD_HEADER_PROBLEM, _OLD_HEADER_NEXT)
            problem = "the text does not start with the header of a report of a map"
            raise MapFitError(problem, _NEXT)
        for number, cells in enumerate(table, 2):  # ends at the first bad line, for memory
            if len(cells) != len(MAP_FIT_CSV_COLUMNS):
                problem = f"line {number} has {len(cells)} cells, not {len(MAP_FIT_CSV_COLUMNS)}"
                raise MapFitError(problem, _NEXT)
            lines.append(cells)
    except csv.Error as error:
        problem = f"the text is not a CSV table: {error}"
        raise MapFitError(problem, _NEXT) from error
    if not lines and (problem := row_count_problem(())) is not None:
        raise MapFitError(problem, _NEXT)
    return lines


def _table_rows(lines: Sequence[Sequence[str]]) -> tuple[ParameterRow, ...]:
    """Read the columns of the results table with the reader of that table.

    Args:
        lines (Sequence[Sequence[str]]): The cells of every line.

    Returns:
        tuple[ParameterRow, ...]: One row per line.
    """
    skipped = len(MAP_FIT_CSV_COLUMNS) - len(RESULTS_CSV_COLUMNS)
    return tuple(parameter_row_at(number, cells[skipped:]) for number, cells in enumerate(lines, 2))


def _pixel_cells(
    lines: Sequence[Sequence[str]], rows: Sequence[ParameterRow]
) -> list[Sequence[str]]:
    """Take what every pixel states about itself, once per pixel.

    Args:
        lines (Sequence[Sequence[str]]): The cells of every line.
        rows (Sequence[ParameterRow]): The rows of the same lines.

    Returns:
        list[Sequence[str]]: Per pixel, in the order of the lines, the cells of
            ``_PIXEL_COLUMNS``.

    Raises:
        MapFitError: Two lines name another map or coordinate, or give one pixel other values.
    """
    whole = len(_MAP_COLUMNS)
    seen: dict[int, Sequence[str]] = {}
    for number, (cells, row) in enumerate(zip(lines, rows, strict=True), 2):
        if cells[:whole] != lines[0][:whole]:
            problem = f"line {number} names another map or coordinate or pixel_count than line 2"
            raise MapFitError(problem, _NEXT)
        own = cells[whole : whole + len(_PIXEL_COLUMNS)]
        if seen.setdefault(row.index, own) != own:
            problem = f"line {number} gives pixel {row.index} other values than a line before"
            raise MapFitError(problem, _NEXT)
    return list(seen.values())


def _parameter_problem(rows: Sequence[ParameterRow]) -> str | None:
    """Find a pixel that has not the parameters of the first fitted pixel, in its order.

    One model is fitted to every pixel, so a pixel that differs lost, doubled or swapped a row.

    Args:
        rows (Sequence[ParameterRow]): The rows, those of a pixel next to each other.

    Returns:
        str | None: What is wrong with the first pixel that has other parameters, another order, or
            more than one unnamed row without a result; None when there is none.
    """
    named: dict[int, list[str | None]] = {}
    for row in rows:
        named.setdefault(row.index, []).append(row.name)
    first = next((pixel for pixel, names in named.items() if any(names)), None)
    for pixel, names in named.items():
        if not any(names):
            if len(names) > 1:
                return f"pixel {pixel} has {len(names)} rows without a parameter, not one"
        elif first is not None and names != named[first]:
            differs = "has other parameters, or in another order, than"
            return f"pixel {pixel} {differs} pixel {first}"
    return None


def _check_whole(lines: Sequence[Sequence[str]], rows: Sequence[ParameterRow]) -> None:
    """Require the pixels and the lines that the report states, and the same parameters per pixel.

    What is wrong is told together, since a lost line is found both by the count and, in a map of
    several fitted pixels, by the pixel it is missing from.

    Args:
        lines (Sequence[Sequence[str]]): The cells of every line, at least one line.
        rows (Sequence[ParameterRow]): The rows of the same lines.

    Raises:
        MapFitError: The report was cut off or changed.
    """
    pixels, stated = len({row.index for row in rows}), lines[0][_MAP_COLUMNS.index("pixel_count")]
    problems = [row_count_problem([cells[-1] for cells in lines]), _parameter_problem(rows)]
    if stated != str(pixels):
        found_pixels = "1 pixel" if pixels == 1 else f"{pixels} pixels"
        lost = f"the report has {found_pixels}, but its pixel_count is {shorten(stated)}"
        problems.insert(0, lost)
    if found := [problem for problem in problems if problem is not None]:
        raise MapFitError("; ".join(found), _NEXT)


def read_map_fit_csv(text: str) -> MapFitReport:
    """Read the text of `map_fit_csv` back.

    The report states its number of pixels and of lines, so a text that was cut off or that lost or
    doubled a line is refused. Every pixel is fitted with one model, so rows that changed places
    show against the other pixels; in a map with one fitted pixel they do not.

    Args:
        text (str): The CSV text.

    Returns:
        MapFitReport: The report that was written, bit for bit.

    Raises:
        MapFitError: The text is no report of a map, its lines contradict each other, it does not
            have the pixels or the lines it states, or the fitted pixels do not have the same
            parameters in the same order.
        BatchError: The columns of the results table do not read as such.
    """  # noqa: DOC502  # raised by parameter_row_at
    lines = _lines_of(text)
    rows = _table_rows(lines)
    pixels = _pixel_cells(lines, rows)
    unit = MAP_FIT_CSV_COLUMNS.index("unit")
    try:
        map_id, *named = lines[0][: len(_MAP_COLUMNS)]
        first, second, points, scale = zip(*pixels, strict=True)
        given = [(named[0], named[1], first)]
        if any((named[2], named[3], *second)):
            given.append((named[2], named[3], second))
        report = MapFitReport(
            map_id=map_id,
            coordinates=tuple(
                PixelCoordinate(name=name, unit=of, values=tuple(float(cell) for cell in values))
                for name, of, values in given
            ),
            points_used=tuple(int(cell) for cell in points),
            scale_sigma=tuple(float(cell) for cell in scale) if any(scale) else None,
            rows=tuple(
                MapFitRow(parameter=row, unit=cells[unit] or None)
                for cells, row in zip(lines, rows, strict=True)
            ),
        )
    except (ValueError, IndexError) as error:
        problem = f"the text is not a report of a map: {describe(error)}"
        raise MapFitError(problem, _NEXT) from error
    _check_whole(lines, rows)
    return report
