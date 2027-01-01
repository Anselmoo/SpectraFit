"""One fit per pixel of a map, and the report that keeps the pixel coordinates.

`tests/test_prep_2d.py` has the round trip of a map; here are the parts: a pixel is the
ordinary 1-D fit of its row, masked and failed pixels keep their row, a table of another map is
refused, and the report file reads back exactly or not at all.
"""

import csv
import io
from collections.abc import Callable
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from batch_fixtures import POINTS, spectrum, starved_item, template
from spectrafit.fitting import (
    MAP_FIT_CSV_COLUMNS,
    BatchError,
    FitError,
    MapFitError,
    MapFitReport,
    MapFitRow,
    PixelCoordinate,
    ResultsTable,
    fit_signal,
    map_fit_csv,
    map_fit_report,
    map_items,
    pixel_signal,
    read_map_fit_csv,
    run_batch,
)
from spectrafit.fitting.batch import MAX_RESULTS_CHARACTERS, BatchItem, ParameterRow
from spectrafit.project import Condition, SourceFile, content_hash
from spectrafit.project.maps import Flags, MapCoordinate, SignalMap, masked_rows
from spectrafit.project.metadata import Metadata, MetaItem
from spectrafit.project.tiers import OperationRef

_ID: Final = "sha256:" + "ab" * 32
_RUN: Final = "01JD0000000000000000000000"


def _image(
    count: int = 4,
    *,
    flags: Flags | None = None,
    scale_sigma: np.ndarray[tuple[int], np.dtype[np.float64]] | None = None,
    conditions: tuple[Condition, ...] = (),
) -> SignalMap:
    """Build a map over x and y whose rows are the seeded spectra of the batch tests.

    Args:
        count (int): Pixels; two per x.
        flags (Flags | None): The masked points; their values are taken away.
        scale_sigma (np.ndarray | None): Relative uncertainty of each row.
        conditions (tuple[Condition, ...]): Conditions of the whole map.

    Returns:
        SignalMap: The map.
    """
    spectra = [spectrum(number) for number in range(count)]
    values = np.array([data.y for data in spectra])
    masked = np.zeros(values.shape, dtype=np.bool_) if flags is None else flags
    values[masked] = np.nan
    pixels = np.arange(count)
    return SignalMap(
        source=SourceFile(path="maps/a.dat", sha256=_ID),
        coordinates=(
            MapCoordinate(name="x", unit="mm", values=0.1 * (pixels // 2)),
            MapCoordinate(name="y", unit="um", values=np.where(pixels % 2, 0.3, -0.7)),
        ),
        axis_name="energy",
        axis=np.array(spectra[0].x),
        axis_unit="eV",
        value_unit="counts",
        values=tuple(values),
        sigma=tuple(np.array([data.sigma for data in spectra], dtype=np.float64)),
        masked=masked_rows(masked),
        scale_sigma=scale_sigma,
        conditions=conditions,
    )


def _read_back(report: MapFitReport) -> MapFitReport:
    return read_map_fit_csv(map_fit_csv(report))


def test_a_pixel_is_the_ordinary_fit_of_its_row() -> None:
    flags = np.zeros((4, POINTS), dtype=np.bool_)
    flags[2, [0, 7]] = True
    plane = _image(flags=flags)
    table = run_batch(map_items(plane), template())
    for pixel, row in enumerate(table.rows):
        assert row.result is not None
        alone = fit_signal(pixel_signal(plane, pixel), template())
        assert row.result.outcome == alone.outcome
        assert row.result.outcome.covariance is not None
        data = row.result.request.data
        assert np.array(data.x).tobytes() == plane.axis.tobytes()
        assert np.array(data.y).tobytes() == plane.values[pixel].tobytes()
        assert np.array(data.sigma).tobytes() == plane.sigma[pixel].tobytes()
        assert data.masked == ((0, 7) if pixel == 2 else ())  # the masked pixel


def test_a_map_without_sigma_is_fitted_without_one() -> None:
    plain = _image()
    body = {name: getattr(plain, name) for name in type(plain).model_fields if name != "sigma"}
    table = run_batch(map_items(SignalMap.model_validate(body)), template())
    for pixel, row in enumerate(table.rows):
        assert row.result is not None
        assert row.result.request.data.sigma is None
        alone = spectrum(pixel, with_sigma=False)
        assert row.result.request.data.y == alone.y


def test_a_pixel_signal_names_its_map_and_carries_its_coordinates() -> None:
    held = Condition(name="temperature", value=20.0, unit="K")
    plane = _image(conditions=(held,))
    signal = pixel_signal(plane, 3)
    assert signal.parents == (content_hash(plane),)
    assert signal.operation.name == "map_pixel"
    assert signal.operation.digest != pixel_signal(plane, 2).operation.digest
    assert signal.conditions == (
        held,
        Condition(name="x", value=0.1, unit="mm"),
        Condition(name="y", value=0.3, unit="um"),
    )


@pytest.mark.parametrize("pixel", [-1, 4])
def test_a_pixel_outside_the_map_is_refused(pixel: int) -> None:
    with pytest.raises(MapFitError, match=r"pixel -?\d is not in the map"):
        pixel_signal(_image(), pixel)


def test_a_condition_with_the_name_of_a_coordinate_is_refused() -> None:
    """The map itself refuses it, so no pixel of a map can have two conditions of one name."""
    with pytest.raises(ValidationError, match="different names"):
        _image(conditions=(Condition(name="y", value=1.0, unit="um"),))


def test_a_map_whose_points_share_noise_is_not_fitted() -> None:
    plain = _image()
    shared = SignalMap(
        parents=(_ID,),
        operation=OperationRef(name="regrid", digest=_ID),
        coordinates=plain.coordinates,
        axis_name=plain.axis_name,
        axis=plain.axis,
        axis_unit=plain.axis_unit,
        value_unit=plain.value_unit,
        values=plain.values,
        sigma=plain.sigma,
        sigma_correlated=True,
        metadata=Metadata.of(
            items=(MetaItem(key="map_definition", value="{}", source="reader_derived"),)
        ),
    )
    with pytest.raises(FitError, match="correlated between points"):
        map_items(shared)


def test_masked_and_failed_pixels_keep_their_row_and_a_status() -> None:
    """Pixel 1 has no point left and pixel 2 one more than there are parameters."""
    flags = np.zeros((4, POINTS), dtype=np.bool_)
    flags[1] = True
    flags[2, 5:] = True
    plane = _image(flags=flags, scale_sigma=np.array([0.0, 0.1, 0.2, 0.3]))
    table = run_batch(map_items(plane), template(), seed_policy="propose")
    told = _read_back(map_fit_report(plane, table))

    assert [row.result is None for row in table.rows] == [False, True, True, False]
    assert told.points_used == (POINTS, 0, 5, POINTS)
    assert told.scale_sigma == (0.0, 0.1, 0.2, 0.3)
    assert [c.values for c in told.coordinates] == [(0.0, 0.0, 0.1, 0.1), (-0.7, 0.3, -0.7, 0.3)]
    kept = [row for row in told.rows if row.parameter.index in {1, 2}]
    assert [row.parameter.index for row in kept] == [1, 2]
    for row in kept:
        assert row.parameter.status == "failed"
        assert row.parameter.reason is not None
        assert "too few" in row.parameter.reason
        assert (row.parameter.name, row.parameter.value, row.unit) == (None, None, None)


def test_a_pixel_without_a_point_never_looks_measured() -> None:
    """Under the template policy as well the pixel is refused, so no start value is shown."""
    flags = np.zeros((4, POINTS), dtype=np.bool_)
    flags[1] = True
    plane = _image(flags=flags)
    told = _read_back(map_fit_report(plane, run_batch(map_items(plane), template())))
    assert told.points_used[1] == 0
    (row,) = (row.parameter for row in told.rows if row.parameter.index == 1)
    assert row.status == "failed"
    assert row.reason is not None
    assert "no unmasked points" in row.reason
    assert (row.name, row.value, row.sigma) == (None, None, None)


def test_a_halted_batch_reports_every_pixel() -> None:
    flags = np.zeros((4, POINTS), dtype=np.bool_)
    flags[1] = True
    plane = _image(flags=flags)
    table = run_batch(map_items(plane), template(), seed_policy="propose", halt_on_error=True)
    told = _read_back(map_fit_report(plane, table))
    statuses = {row.parameter.index: row.parameter.status for row in told.rows}
    assert statuses == {0: "ok", 1: "failed", 2: "cancelled", 3: "cancelled"}


def test_the_report_repeats_the_table_with_units() -> None:
    plane = _image()
    table = run_batch(map_items(plane), template())
    report = map_fit_report(plane, table)
    assert tuple(row.parameter for row in report.rows) == table.parameter_rows()
    gaussian = ["counts", "eV", "eV"]
    level = ["counts"]
    height_area_fwhm = ["counts", "counts*eV", "eV"]
    units = [row.unit for row in report.rows if row.parameter.index == 0]
    assert units == [*gaussian, *level, *height_area_fwhm]
    assert report.scale_sigma is None
    assert _read_back(report) == report


def _other_tables() -> tuple[ResultsTable, ...]:
    """Fit spectra that are not, or not all of, the pixels of `_image`.

    Returns:
        tuple[ResultsTable, ...]: Fewer pixels, one other value, and a failing foreign item.
    """
    items = map_items(_image())
    moved = items[0].data.model_copy(update={"y": (9.0, *items[0].data.y[1:])})
    return (
        run_batch(items[:3], template()),
        run_batch((BatchItem(label=items[0].label, data=moved), *items[1:]), template()),
        run_batch((starved_item("a"),), template()),
    )


def test_the_fits_of_other_data_are_no_report_of_the_map() -> None:
    for table in _other_tables():
        with pytest.raises(MapFitError, match="not the fits of this map"):
            map_fit_report(_image(), table)


def _report(
    coordinates: tuple[PixelCoordinate, ...],
    *,
    scale_sigma: tuple[float, ...] | None = None,
    indices: tuple[int, ...] | None = None,
    points: tuple[int, ...] | None = None,
) -> MapFitReport:
    """Build a report of failed pixels, valid unless an argument breaks a rule.

    Args:
        coordinates (tuple[PixelCoordinate, ...]): The coordinates.
        scale_sigma (tuple[float, ...] | None): The relative uncertainty of each pixel.
        indices (tuple[int, ...] | None): The pixel of each row; None for one row per pixel.
        points (tuple[int, ...] | None): Points used; None for as many as the pixel's index.

    Returns:
        MapFitReport: The report.
    """
    count = len(coordinates[0].values)
    return MapFitReport(
        map_id=_ID,
        coordinates=coordinates,
        points_used=tuple(range(count)) if points is None else points,
        scale_sigma=scale_sigma,
        rows=tuple(
            MapFitRow(
                parameter=ParameterRow(
                    index=index,
                    label=f"pixel {index}",
                    run_id=_RUN,
                    status="failed",
                    reason='a "quoted", reason\nover two lines',
                )
            )
            for index in (range(count) if indices is None else indices)
        ),
    )


_FINITE: Final = st.floats(allow_nan=False, allow_infinity=False)
_TEXT: Final = st.text(
    st.characters(exclude_categories=("Cs",), exclude_characters="\0"), min_size=1, max_size=8
)


@given(data=st.data(), count=st.integers(1, 5), pair=st.booleans(), scaled=st.booleans())
@settings(max_examples=100)
def test_any_coordinates_read_back_bit_for_bit(
    data: st.DataObject,
    count: int,
    pair: bool,  # noqa: FBT001  # drawn by hypothesis
    scaled: bool,  # noqa: FBT001  # as above
) -> None:
    names = data.draw(st.lists(_TEXT, min_size=1 + pair, max_size=1 + pair, unique=True))
    column = st.lists(_FINITE, min_size=count, max_size=count).map(tuple)
    report = _report(
        tuple(
            PixelCoordinate(name=name, unit=data.draw(_TEXT), values=data.draw(column))
            for name in names
        ),
        scale_sigma=tuple(abs(v) for v in data.draw(column)) if scaled else None,
    )
    told = _read_back(report)
    assert told == report
    assert told.content_digest == report.content_digest
    for ours, theirs in zip(report.coordinates, told.coordinates, strict=True):
        assert np.array(ours.values).tobytes() == np.array(theirs.values).tobytes()


_LINE: Final = PixelCoordinate(name="x", unit="mm", values=(1.0, 2.0))


def test_the_digest_sees_every_part() -> None:
    moved = PixelCoordinate(name="x", unit="mm", values=(1.0, np.nextafter(2.0, 3.0)))
    reports = [
        _report((_LINE,)),
        _report((moved,)),
        _report((_LINE,), scale_sigma=(0.0, 0.0)),
        _report((_LINE,), points=(0, 2)),
        _report((_LINE,), indices=(0, 0, 1)),
    ]
    assert len({report.content_digest for report in reports}) == len(reports)


def test_a_report_that_misses_a_pixel_is_refused() -> None:
    with pytest.raises(ValueError, match="one value per pixel"):
        _report((_LINE,), points=(1,))
    with pytest.raises(ValueError, match="one value per pixel"):
        _report((_LINE,), scale_sigma=(0.1,))
    with pytest.raises(ValueError, match="one value per pixel"):
        _report((_LINE, PixelCoordinate(name="y", unit="mm", values=(1.0,))))
    with pytest.raises(ValueError, match="different names"):
        _report((_LINE, _LINE))
    for indices in ((0,), (1, 0), (0, 1, 2), (0, 1, 0)):
        with pytest.raises(ValueError, match="rows for every pixel, in pixel order"):
            _report((_LINE,), indices=indices)


def test_a_unit_stands_exactly_with_a_name() -> None:
    unnamed = _report((_LINE,)).rows[0].parameter
    with pytest.raises(ValueError, match="a unit exactly when it has a name"):
        MapFitRow(parameter=unnamed, unit="eV")


def _changed(row: int, column: str, cell: str) -> str:
    """Write a valid report of two coordinates and change one cell.

    Args:
        row (int): The row, 0 for the header.
        column (str): The column.
        cell (str): The new text.

    Returns:
        str: The CSV text.
    """
    second = PixelCoordinate(name="y", unit="mm", values=(0.0, 0.0))
    text = map_fit_csv(_report((_LINE, second), scale_sigma=(0.0, 0.5), indices=(0, 0, 1)))
    lines = list(csv.reader(io.StringIO(text, newline="")))
    lines[row][lines[0].index(column)] = cell
    buffer = io.StringIO(newline="")
    csv.writer(buffer, lineterminator="\n").writerows(lines)
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("row", "column", "cell", "message"),
    [
        (0, "map_id", "map", "does not start with the header"),
        (2, "map_id", "sha256:" + "cd" * 32, "line 3 names another map or coordinate"),
        (3, "coordinate_unit", "um", "line 4 names another map or coordinate"),
        (2, "coordinate_value", "1.5", "line 3 gives pixel 0 other values"),
        (2, "points_used", "9", "line 3 gives pixel 0 other values"),
        (3, "coordinate_value", "nan", "not a report of a map"),
        (3, "coordinate_value", "", "not a report of a map"),
        (3, "second_value", "", "not a report of a map"),
        (3, "points_used", "-1", "not a report of a map"),
        (3, "scale_sigma", "", "not a report of a map"),
        (3, "scale_sigma", "-0.5", "not a report of a map"),
        (3, "unit", "eV", "not a report of a map"),
        (3, "index", "2", "not a report of a map"),
        (3, "pixel_count", "3", "line 4 names another map or coordinate or pixel_count"),
        (3, "row_count", "4", "line 4 has another row_count than line 2"),
        (3, "status", "good", "line 4 is not a row of a results table"),
    ],
)
def test_a_damaged_report_is_refused(row: int, column: str, cell: str, message: str) -> None:
    with pytest.raises((MapFitError, BatchError), match=message):
        read_map_fit_csv(_changed(row, column, cell))


def _lines_kept(text: str, keep: Callable[[int], bool]) -> str:
    """Keep the lines of some pixels, with the number of rows that is then right.

    Args:
        text (str): The text of a report.
        keep (Callable[[int], bool]): Whether the lines of a pixel stay.

    Returns:
        str: The text of the shorter report, which still states the pixels of the whole one.
    """
    header, *lines = csv.reader(io.StringIO(text, newline=""))
    kept = [line for line in lines if keep(int(line[header.index("index")]))]
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerows([header, *([*line[:-1], str(len(kept))] for line in kept)])
    return buffer.getvalue()


@pytest.fixture(scope="module")
def fitted_text() -> str:
    """Write the report of a map of four pixels, seven lines each.

    Returns:
        str: The CSV text.
    """
    plane = _image()
    return map_fit_csv(map_fit_report(plane, run_batch(map_items(plane), template())))


def test_a_report_states_its_pixels_and_its_rows_on_every_line(fitted_text: str) -> None:
    rows = list(csv.DictReader(io.StringIO(fitted_text, newline="")))
    assert {(row["pixel_count"], row["row_count"]) for row in rows} == {("4", "28")}
    assert len(rows) == 28


@pytest.mark.parametrize("pixels", [1, 2, 3])
def test_a_report_cut_off_after_a_whole_pixel_says_how_many_are_missing(
    fitted_text: str, pixels: int
) -> None:
    lines = fitted_text.splitlines(keepends=True)
    with pytest.raises(MapFitError) as caught:
        read_map_fit_csv("".join(lines[: 1 + 7 * pixels]))
    assert caught.value.problem == (
        f"the report has {pixels} pixel{'s' if pixels > 1 else ''}, but its pixel_count is '4'; "
        f"the file has {7 * pixels} lines below its header, but its row_count is '28': "
        "it was cut off or changed"
    )
    assert "read the whole text that map_fit_csv wrote" in caught.value.next_step


def test_a_report_that_misses_its_last_pixel_is_refused_by_the_pixels_alone(
    fitted_text: str,
) -> None:
    with pytest.raises(MapFitError) as caught:
        read_map_fit_csv(_lines_kept(fitted_text, lambda pixel: pixel < 3))
    assert caught.value.problem == "the report has 3 pixels, but its pixel_count is '4'"


def test_a_report_cut_off_anywhere_is_refused() -> None:
    """Every cut is tried, also in a map with one pixel, where no other pixel shows the loss."""
    one = PixelCoordinate(name="x", unit="mm", values=(1.0,))
    for report in (_report((_LINE,), indices=(0, 1, 1)), _report((one,), indices=(0,))):
        text = map_fit_csv(report)
        for end in range(len(text) - 1):
            with pytest.raises((MapFitError, BatchError)):
                read_map_fit_csv(text[:end])
    assert read_map_fit_csv(text) == read_map_fit_csv(text.removesuffix("\n")) == report


def test_text_that_is_no_table_is_refused() -> None:
    header = map_fit_csv(_report((_LINE,))).splitlines()[0] + "\n"
    with pytest.raises(MapFitError, match="does not start with the header"):
        read_map_fit_csv("")
    with pytest.raises(MapFitError, match=r"^the file has no line below its header: it was cut"):
        read_map_fit_csv(header)
    with pytest.raises(MapFitError, match="line 2 has 1 cells"):
        read_map_fit_csv(header + "x\n")
    with pytest.raises(MapFitError, match="not a CSV table"):
        read_map_fit_csv(header + "x" * 200_000 + "\n")


OLD_CSV: Final = Path(__file__).parent / "data" / "annotation_exports" / "map_fit_old_header.csv"
"""A report of an older version, with ``tau_status``, ``stderr`` and ``withheld`` in its header."""


def test_a_report_with_the_old_header_is_refused_and_named() -> None:
    with pytest.raises(MapFitError) as caught:
        read_map_fit_csv(OLD_CSV.read_text(encoding="utf-8"))
    said = str(caught.value)
    assert "\n" not in said
    for part in (
        *("delete the column tau_status", "stderr to sigma", "withheld to sigma_withheld"),
        *("if you know that the file is whole", "add the last column row_count"),
        "and the column pixel_count after second_unit",
    ):
        assert part in said


@pytest.mark.parametrize("missing", ["kind", "map_id"])
def test_an_old_report_that_the_sentence_cannot_repair_gets_the_general_one(missing: str) -> None:
    header = OLD_CSV.read_text(encoding="utf-8").splitlines()[0].split(",")
    text = ",".join(name for name in header if name != missing) + "\n"
    with pytest.raises(MapFitError, match="does not start with the header") as caught:
        read_map_fit_csv(text)
    assert "tau_status" not in str(caught.value)


def test_the_sigma_of_a_scale_and_of_a_value_are_two_columns() -> None:
    assert len(set(MAP_FIT_CSV_COLUMNS)) == len(MAP_FIT_CSV_COLUMNS)
    assert {"scale_sigma", "sigma"} <= {*MAP_FIT_CSV_COLUMNS}
    assert not {"tau_status", "stderr", "withheld"} & {*MAP_FIT_CSV_COLUMNS}


def test_the_longest_text_is_the_limit_of_the_results_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = map_fit_csv(_report((_LINE,)))
    assert len(text) < MAX_RESULTS_CHARACTERS
    monkeypatch.setattr("spectrafit.fitting.map_fit.MAX_RESULTS_CHARACTERS", len(text))
    assert read_map_fit_csv(text) == _report((_LINE,))
    monkeypatch.setattr("spectrafit.fitting.map_fit.MAX_RESULTS_CHARACTERS", len(text) - 1)
    with pytest.raises(MapFitError, match="characters, more than"):
        read_map_fit_csv(text)


def test_metadata_of_the_map_reaches_the_pixel() -> None:
    plane = _image()
    assert pixel_signal(plane, 0).metadata == plane.metadata == Metadata()
