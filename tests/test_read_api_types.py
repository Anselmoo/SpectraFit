"""Static types of the public read API: ty and pyright check them."""

from typing import assert_type

import numpy as np

from spectrafit.project import RawSignal, SourceFile
from spectrafit.reading import (
    AxisCalibration,
    Calibration,
    ColumnsOptions,
    ColumnsRead,
    Crop,
    DigitizedSignal,
    Grid2D,
    LoadStatistics,
    LongTable,
    ReadSession,
    TableFormat,
    file_hash,
    from_long,
    from_pixels,
    parse_table,
    read_columns,
    to_long,
)

_RAW = b"1.0 10.0\n2.0 20.0\n3.0 30.0\n"
_OPTIONS = ColumnsOptions(axis_unit="eV", value_unit="a.u.")


def _parse(raw: bytes, path: str, options: ColumnsOptions) -> tuple[RawSignal, ...]:
    """Read the test table as columns.

    Returns:
        tuple[RawSignal, ...]: The one signal of the table.
    """
    return read_columns(raw, path=path, options=options).signals


def test_the_readers_have_the_documented_types() -> None:
    options = ColumnsOptions(axis_unit="eV", value_unit="a.u.")
    read = read_columns(_RAW, path="data/a.txt", options=options)
    assert_type(read, ColumnsRead)
    assert_type(read.signals, tuple[RawSignal, ...])
    assert_type(parse_table(_RAW, TableFormat()), tuple[tuple[float, ...], ...])
    assert_type(file_hash(_RAW), str)


def test_the_grid_helpers_have_the_documented_types() -> None:
    source = SourceFile(path="maps/a.txt", sha256=file_hash(b"x"))
    table = LongTable(
        x=np.array([1.0, 2.0, 1.0, 2.0]),
        y=np.array([5.0, 5.0, 6.0, 6.0]),
        z=np.array([0.1, 0.2, 0.3, 0.4]),
        x_name="energy",
        y_name="incident",
        x_unit="eV",
        y_unit="eV",
        z_unit="a.u.",
    )
    grid = from_long(table, source=source)
    assert_type(grid, Grid2D)
    assert_type(to_long(grid), LongTable)
    assert_type(grid.cuts("x"), tuple[RawSignal, ...])


def test_the_session_and_digitized_types() -> None:
    session = ReadSession()
    signals = session.load(_RAW, path="data/a.txt", options=_OPTIONS, parse=_parse)
    assert_type(signals, tuple[RawSignal, ...])
    assert_type(session.statistics(file_hash(_RAW), _OPTIONS, _parse), LoadStatistics | None)
    axis = AxisCalibration(pixels=(0.0, 100.0), values=(0.0, 10.0))
    calibration = Calibration(x=axis, y=axis)
    crop = Crop(left=0, top=0, width=100, height=100)
    signal = from_pixels(
        np.array([10.0, 20.0]),
        np.array([30.0, 40.0]),
        doi="10.1000/xyz",
        page=1,
        crop=crop,
        calibration=calibration,
        axis_unit="eV",
        value_unit="a.u.",
    )
    assert_type(signal, DigitizedSignal)
