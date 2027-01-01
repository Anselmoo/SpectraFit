"""A ``.csv`` whose cells are separated by white space still reads without table options.

Instruments and older scripts write space- or tab-separated files named ``.csv``. The default
delimiter ``"auto"`` reads them: on a ``.csv`` whose first content line holds no comma it takes
white space as the delimiter.
"""

from spectrafit.reading.columns import ColumnsOptions, TableFormat, read_columns, resolve_table

_UNITS = ColumnsOptions(axis_unit="eV", value_unit="1")


def test_a_space_separated_csv_reads_with_defaults() -> None:
    raw = b"7100.0 0.5\n7100.5 0.6\n7101.0 0.7\n"
    signal = read_columns(raw, path="scan.csv", options=_UNITS).signals[0]
    assert tuple(signal.axis) == (7100.0, 7100.5, 7101.0)
    assert tuple(signal.values) == (0.5, 0.6, 0.7)


def test_a_tab_separated_csv_after_a_comment_reads_with_defaults() -> None:
    raw = b"# energy, intensity\n7100.0\t0.5\n7100.5\t0.6\n"
    signal = read_columns(raw, path="SCAN.CSV", options=_UNITS).signals[0]
    assert tuple(signal.axis) == (7100.0, 7100.5)


def test_a_comma_csv_still_reads_commas() -> None:
    assert resolve_table(b"e,i\n1,2\n", "a.csv", TableFormat()).delimiter == ","
