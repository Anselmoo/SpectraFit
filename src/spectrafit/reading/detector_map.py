r"""Read a detector table as a map: one row per incident energy, one column per pixel.

A beamline that steps the incident energy in front of an energy-dispersive detector writes a wide
text table. The first columns have names (motors, the incident energy, the step number, a flux
monitor, region sums), and the detector pixels follow without a name. The scan is repeated, so the
steps occur several times. `read_detector_map` makes one `SignalMap` of it:

1. Named columns are found by their name in the header. Pixel 0 is the first column that has no
   name, wherever that is; the number of named columns differs from file to file.
2. A new scan begins where a step value occurs again. A scan that lacks a step was cut off; it is
   left out, or its steps are averaged with the others, and the report says how many there were.
3. The counts of a step are added up over the scans. With :math:`N = \sum y` counts in :math:`n`
   scans the value is :math:`N / n`; with a flux monitor it is :math:`N \bar f / \sum f`, where
   :math:`\bar f` is the mean flux of all rows used, so the numbers keep their size.
4. If the values are declared to be raw counts, sigma is :math:`\sqrt{\max(N, 1)}` with the same
   factor. The noise of the flux monitor is not in it.
5. The emission energy of pixel :math:`p` is :math:`c_0 + c_1 p\;(+\, c_2 p^2)`. The coefficients
   are an input: they come from a calibration that counts pixels from 0 in the same way.

The incident energies of the repeats are averaged as well, and no step is left out at the end.

The map holds the name of the reader and the options in the metadata item ``read_definition``: the
calibration and the role of each column stand nowhere in the file. The path is not among them, and
the caps on the size are left out.

Declared counts are declared on the map only if every step has one row and there is no
flux. The mean of several rows has the right sigma but is no count, so its fit gives no warning
where even the summed counts are low.
"""

import io
import itertools
from typing import Final, Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    ValidationError,
    field_validator,
    model_validator,
)

from spectrafit.errors import describe
from spectrafit.project import SourceFile
from spectrafit.project.conditions import one_clean_line
from spectrafit.project.maps import MapCoordinate, SignalMap
from spectrafit.project.metadata import (
    COUNTS_DECLARATION,
    READ_DEFINITION,
    Metadata,
    MetaItem,
    NoiseModel,
)
from spectrafit.reading._files import ReadError
from spectrafit.reading.columns import (
    Numbers,
    TableFormat,
    header_names,
    parse_numbers,
    resolve_table,
    source_of,
)
from spectrafit.reading.counts import counting_sigma
from spectrafit.schema import canonical_json

type _Rows = npt.NDArray[np.int64]
type _Vector = npt.NDArray[np.float64]

INCIDENT: Final = "incident_energy"
"""Name of the pixel coordinate of a detector map."""
EMISSION: Final = "emission_energy"
"""Name of the shared axis of a detector map."""

_CAPS: Final = frozenset({"max_bytes", "max_rows", "max_signals"})  # they change no value

_TO_EV: Final[dict[str, float]] = {"eV": 1.0, "keV": 1000.0}


class DetectorTableOptions(BaseModel):
    """Which named columns a detector table has and how its pixels become energies.

    Attributes:
        incident_column (str): Header name of the incident energy.
        incident_unit (Literal['eV', 'keV']): Unit of that column; the map is in eV.
        step_column (str): Header name of the step within a scan. A value that occurs again
            starts the next scan.
        flux_column (str | None): Header name of an incoming-flux monitor to divide by, positive
            in every row; None for none.
        calibration (tuple[FiniteFloat, ...]): Two or three coefficients of the emission energy in
            eV over the pixel number, constant term first; pixel 0 is the first unnamed column.
        incomplete (Literal['drop', 'average']): What to do with a scan that lacks a step.
        noise (NoiseModel | None): ``"counts"`` declares raw counts and gives the map a sigma;
            None guesses nothing. Only a map with one row per step stays declared.
        value_unit (str): Unit of the values; one line, not blank.
        table (TableFormat): How the text is cut into numbers. The names are the last header row
            (``header_rows``), or without one the last comment line before the numbers.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    incident_column: str = Field(min_length=1)
    incident_unit: Literal["eV", "keV"] = "eV"
    step_column: str = Field(min_length=1)
    flux_column: str | None = Field(default=None, min_length=1)
    calibration: tuple[FiniteFloat, ...] = Field(min_length=2, max_length=3)
    incomplete: Literal["drop", "average"] = "drop"
    noise: NoiseModel | None = None
    value_unit: str = Field(default="counts", min_length=1)
    table: TableFormat = TableFormat()

    @field_validator("value_unit")
    @classmethod
    def _clean_unit(cls, unit: str) -> str:
        """Require one line without outer white space, as the map does.

        Args:
            unit (str): The unit as given.

        Returns:
            str: The same unit.

        Raises:
            ValueError: If the unit is blank or not one clean line.
        """
        if not one_clean_line(unit):
            message = "value_unit must be one line without outer white space or control characters"
            raise ValueError(message)
        return unit

    @model_validator(mode="after")
    def _distinct(self) -> Self:
        """Require a different column for each role.

        Returns:
            Self: The unchanged model.

        Raises:
            ValueError: If two roles name one column.
        """
        named = [self.incident_column, self.step_column, self.flux_column]
        if len(set(named)) != len(named):
            message = "incident_column, step_column and flux_column must differ"
            raise ValueError(message)
        return self


class DetectorReadDefinition(BaseModel):
    """What a map says about its reading, in the metadata item ``read_definition``.

    Attributes:
        reader (Literal['read_detector_map']): The function that read the file.
        options (DetectorTableOptions): Its options, the delimiter written out; the caps on the
            size are not stored.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    reader: Literal["read_detector_map"] = "read_detector_map"
    options: DetectorTableOptions


class DetectorMapReport(BaseModel):
    """What the reader found in a detector table.

    Attributes:
        named_columns (tuple[str, ...]): The header names; the pixels start behind them.
        n_pixels (int): Detector pixels per row.
        n_scans (int): Scans in the file, cut-off ones included.
        n_incomplete (int): Scans that lack at least one step.
        n_rows_dropped (int): Rows of the file that are not in the map.
        rows_per_step (tuple[int, ...]): Rows averaged into each incident energy, in map order.
        incident_spread (float): Largest difference in eV between the incident energies that were
            averaged into one.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    named_columns: tuple[str, ...]
    n_pixels: int = Field(ge=2)
    n_scans: int = Field(ge=1)
    n_incomplete: int = Field(ge=0)
    n_rows_dropped: int = Field(ge=0)
    rows_per_step: tuple[int, ...]
    incident_spread: float = Field(ge=0.0)


class DetectorMapRead(BaseModel):
    """A detector table read as a map.

    Attributes:
        map (SignalMap): Incident energy by emission energy, both in eV and rising.
        report (DetectorMapReport): What was found, averaged and left out.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    map: SignalMap
    report: DetectorMapReport


def _column_names(raw: bytes, table: TableFormat) -> tuple[str, ...]:
    """Return the names above the numbers of a table that was already parsed.

    Args:
        raw (bytes): The file's bytes, UTF-8.
        table (TableFormat): The resolved format.

    Returns:
        tuple[str, ...]: The cells of the last header row, or without ``header_rows`` those of
            the last comment line before the first number; empty if there is neither.
    """
    if table.header_rows:
        return header_names(raw, table)
    lines = (line.strip() for line in io.StringIO(raw.decode("utf-8-sig"), newline=None))
    prefix = table.comment_prefix
    comments = [
        text.removeprefix(prefix).strip()
        for text in itertools.takewhile(lambda text: not text or text.startswith(prefix), lines)
    ]
    header = next((text for text in reversed(comments) if text), "")
    cells = header.split(None if table.delimiter == "whitespace" else table.delimiter)
    return tuple(cell.strip() for cell in cells)


def _named(numbers: Numbers, names: tuple[str, ...], name: str) -> _Vector:
    """Return the column of a name.

    Args:
        numbers (Numbers): The table.
        names (tuple[str, ...]): The header names, one per leading column.
        name (str): The wanted name.

    Returns:
        _Vector: The column.

    Raises:
        ReadError: If no column or more than one has the name.
    """
    if names.count(name) != 1:
        problem = f"{names.count(name)} columns are named {name!r}; the header has {list(names)}"
        raise ReadError(problem, "correct the column name in the options")
    return numbers[:, names.index(name)]


def _scans(steps: _Vector) -> list[list[int]]:
    """Split the rows into scans: a step value that occurs again starts the next one.

    Args:
        steps (_Vector): The step value of each row, in file order.

    Returns:
        list[list[int]]: The row numbers of each scan.
    """
    scans: list[list[int]] = [[]]
    seen: set[float] = set()
    for row, step in enumerate(steps.tolist()):
        if step in seen:
            scans.append([])
            seen.clear()
        scans[-1].append(row)
        seen.add(step)
    return scans


def _kept_rows(scans: list[list[int]], n_steps: int, options: DetectorTableOptions) -> _Rows:
    """Return the rows that enter the mean.

    Args:
        scans (list[list[int]]): The rows of each scan.
        n_steps (int): Different step values in the file.
        options (DetectorTableOptions): Whether a cut-off scan is used.

    Returns:
        _Rows: The row numbers, ascending.

    Raises:
        ReadError: If every scan is cut off and none may be used.
    """
    used = [scan for scan in scans if options.incomplete == "average" or len(scan) == n_steps]
    if not used:
        problem = f"none of the {len(scans)} scans has all {n_steps} steps"
        raise ReadError(problem, 'set incomplete="average" to use them, or check step_column')
    return np.concatenate([np.array(scan, dtype=np.int64) for scan in used])


def _emission(n_pixels: int, calibration: tuple[float, ...]) -> _Vector:
    """Return the emission energy of every pixel.

    Args:
        n_pixels (int): Number of pixels.
        calibration (tuple[float, ...]): The coefficients, constant term first.

    Returns:
        _Vector: The energies, all rising or all falling.

    Raises:
        ReadError: If the calibration turns or stands still inside the detector.
    """
    pixels = np.arange(n_pixels, dtype=np.float64)
    energies = np.zeros(n_pixels)
    for coefficient in reversed(calibration):
        energies = energies * pixels + coefficient
    steps = np.diff(energies)
    if not (np.all(steps > 0.0) or np.all(steps < 0.0)):
        problem = f"the calibration is not monotonic over the {n_pixels} pixels"
        raise ReadError(problem, "use a calibration that holds for the whole detector")
    return energies


class _Repeats(BaseModel):
    """The rows that enter the map, each with its step.

    Attributes:
        rows (_Rows): The row numbers of the table, for messages.
        group (_Rows): The step of each row, counted from 0.
        incident (_Vector): The incident energy of each row in eV.
        flux (_Vector | None): The flux of each row, positive; None to count rows instead.
        pixels (Numbers): The detector counts of each row.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    rows: _Rows
    group: _Rows
    incident: _Vector
    flux: _Vector | None
    pixels: Numbers

    def per_step(self) -> _Rows:
        """Count the rows of each step.

        Returns:
            _Rows: One count per step, at least 1.
        """
        return np.bincount(self.group)

    def energies(self) -> tuple[_Vector, float]:
        """Average the incident energy of each step.

        Returns:
            tuple[_Vector, float]: The mean of each step, and the largest difference between two
                rows of one step.
        """
        low = np.full(self.per_step().size, np.inf)
        high = -low
        np.minimum.at(low, self.group, self.incident)
        np.maximum.at(high, self.group, self.incident)
        mean = np.bincount(self.group, weights=self.incident) / self.per_step()
        return mean, float((high - low).max())

    def mean(self) -> tuple[Numbers, Numbers]:
        r"""Average the counts of each step.

        Returns:
            tuple[Numbers, Numbers]: Values, and :math:`\sqrt{\max(N, 1)}` with the same
                divisor: the number of rows, or :math:`\sum f / \bar f` with a flux.
        """
        total = np.zeros((self.per_step().size, self.pixels.shape[1]))
        np.add.at(total, self.group, self.pixels)
        divisor = self.per_step().astype(np.float64)
        if self.flux is not None:
            flux = np.zeros_like(divisor)
            np.add.at(flux, self.group, self.flux)  # unlike bincount it reports an overflow
            divisor = flux / self.flux.mean()
        return total / divisor[:, None], np.sqrt(np.maximum(total, 1.0)) / divisor[:, None]


def _repeats(
    numbers: Numbers, names: tuple[str, ...], rows: _Rows, options: DetectorTableOptions
) -> _Repeats:
    """Take the used rows apart into step, energy, flux and pixels.

    Args:
        numbers (Numbers): The table.
        names (tuple[str, ...]): The header names, one per leading column.
        rows (_Rows): The rows to use.
        options (DetectorTableOptions): The column names and units.

    Returns:
        _Repeats: The rows.

    Raises:
        ReadError: If a flux is not positive.
    """
    flux = None
    if options.flux_column is not None:
        flux = _named(numbers, names, options.flux_column)[rows]
        if not np.all(flux > 0.0):
            problem = f"the flux column {options.flux_column!r} has a value that is not positive"
            raise ReadError(problem, "name another flux column, or none")
    return _Repeats(
        rows=rows,
        group=np.unique(_named(numbers, names, options.step_column)[rows], return_inverse=True)[1],
        incident=_named(numbers, names, options.incident_column)[rows]
        * _TO_EV[options.incident_unit],
        flux=flux,
        pixels=numbers[rows, len(names) :],
    )


def _metadata(repeats: _Repeats, options: DetectorTableOptions) -> Metadata:
    """Say how the map was read, and whether its values are counts.

    Args:
        repeats (_Repeats): The used rows.
        options (DetectorTableOptions): The options with the resolved table format.

    Returns:
        Metadata: Reader and options as canonical JSON without the caps, and the declaration of
            counts if the user gave it and each value is the count of one row.
    """
    definition = DetectorReadDefinition(options=options)
    parameters = definition.model_dump(mode="json", exclude={"options": {"table": set(_CAPS)}})
    text = canonical_json(parameters).decode()
    item = MetaItem(key=READ_DEFINITION, value=text, source="reader_derived")
    single = repeats.flux is None and bool(np.all(repeats.per_step() == 1))
    declared = options.noise is not None and single
    return Metadata.of(items=(COUNTS_DECLARATION, item) if declared else (item,))


def _map_of(repeats: _Repeats, source: SourceFile, options: DetectorTableOptions) -> SignalMap:
    """Average the repeats and place them on rising energies.

    Args:
        repeats (_Repeats): The used rows.
        source (SourceFile): The file.
        options (DetectorTableOptions): The options with the resolved table format.

    Returns:
        SignalMap: The map.

    Raises:
        ReadError: If two steps have the same mean incident energy.
    """
    emission = _emission(repeats.pixels.shape[1], options.calibration)
    if options.noise is not None:
        for index, row in enumerate(repeats.rows.tolist()):
            counting_sigma(emission, repeats.pixels[index], f"numeric row {row + 1}")
    energies, _ = repeats.energies()
    values, sigma = repeats.mean()
    order = np.argsort(energies)
    turn = slice(None, None, 1 if emission[0] < emission[-1] else -1)
    try:
        return SignalMap(
            source=source,
            coordinates=(MapCoordinate(name=INCIDENT, unit="eV", values=energies[order]),),
            axis_name=EMISSION,
            axis=emission[turn],
            axis_unit="eV",
            value_unit=options.value_unit,
            values=tuple(values[order][:, turn]),
            sigma=() if options.noise is None else tuple(sigma[order][:, turn]),
            metadata=_metadata(repeats, options),
        )
    except ValidationError as error:
        problem = f"the table does not make a valid map: {describe(error)}"
        raise ReadError(problem, "check incident_column, step_column and value_unit") from None


def read_detector_map(raw: bytes, *, path: str, options: DetectorTableOptions) -> DetectorMapRead:
    """Read a detector table and average its repeats into one map.

    Args:
        raw (bytes): The file's bytes.
        path (str): The project-relative path recorded as the source of the map.
        options (DetectorTableOptions): Names, units, calibration and the rule for cut-off scans.

    Returns:
        DetectorMapRead: The map and the report.

    A table over a cap of ``options.table`` is a `TableTooLargeError`, as in `parse_numbers`.
    Reading takes about 60 bytes of memory per value of the table, so a file at the 64 MiB cap
    with one-digit counts needs about 2 GiB.

    Raises:
        ReadError: If the text cannot be parsed, a name is missing or occurs twice, fewer than two
            columns have no name, no scan is complete, the flux is not positive, declared counts
            are not whole numbers, the calibration is not monotonic, two steps have the same mean
            incident energy, or a number is too large to convert or to average.
    """
    table = resolve_table(raw, path, options.table)
    numbers = parse_numbers(raw, table, orientation="columns")
    names = _column_names(raw, table)
    n_pixels = numbers.shape[1] - len(names)
    if n_pixels < 2:  # noqa: PLR2004  # an axis needs two points
        problem = f"the table has {numbers.shape[1]} columns and the header {len(names)} names"
        raise ReadError(problem, "the detector pixels must be columns without a name")
    steps = _named(numbers, names, options.step_column)
    n_steps = np.unique(steps).size
    scans = _scans(steps)
    rows = _kept_rows(scans, n_steps, options)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            repeats = _repeats(numbers, names, rows, options)
            document = _map_of(
                repeats, source_of(raw, path), options.model_copy(update={"table": table})
            )
            energies, spread = repeats.energies()
    except FloatingPointError:
        problem = "a number is too large, or a flux too small, to convert or to average"
        raise ReadError(problem, "check incident_unit, the flux and the calibration") from None
    report = DetectorMapReport(
        named_columns=names,
        n_pixels=n_pixels,
        n_scans=len(scans),
        n_incomplete=sum(len(scan) < n_steps for scan in scans),
        n_rows_dropped=steps.size - repeats.rows.size,
        rows_per_step=tuple(repeats.per_step()[np.argsort(energies)].tolist()),
        incident_spread=spread,
    )
    return DetectorMapRead(map=document, report=report)
