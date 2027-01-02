"""The detector-table reader: columns by name, scans, means, flux, sigma and calibration.

The tables are synthetic; `tests/test_rixs_module.py` compares the reader with
the reference arithmetic.
"""

from collections.abc import Sequence
from typing import Final

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import JsonValue, ValidationError

from spectrafit.project import content_hash
from spectrafit.project.metadata import COUNTS_DECLARATION, READ_DEFINITION, MetaItem
from spectrafit.reading._files import ReadError
from spectrafit.reading.columns import TableFormat, TableTooLargeError
from spectrafit.reading.detector_map import (
    DetectorMapRead,
    DetectorReadDefinition,
    DetectorTableOptions,
    read_detector_map,
)

_NAMES: Final = "Energy Step Flux"


def _table(rows: Sequence[Sequence[float]], head: str = f"#{_NAMES}\n") -> bytes:
    # a white-space table under a header line
    return (head + "".join(" ".join(repr(v) for v in row) + "\n" for row in rows)).encode()


def _read(raw: bytes, *, path: str = "maps/a.dat", **changes: object) -> DetectorMapRead:
    """Read a table with the usual column names.

    Returns:
        DetectorMapRead: The map and the report.
    """
    options = DetectorTableOptions.model_validate(
        {
            "incident_column": "Energy",
            "step_column": "Step",
            "calibration": (100.0, 2.0),
            **changes,
        }
    )
    return read_detector_map(raw, path=path, options=options)


_TWO_SCANS: Final = (
    (10.0, 1, 1.0, 4, 0, 2),
    (11.0, 2, 1.0, 1, 1, 1),
    (10.5, 1, 3.0, 6, 1, 2),
    (11.5, 2, 3.0, 3, 0, 9),
)


def test_repeats_are_averaged_and_named_columns_are_no_pixels() -> None:
    read = _read(_table(_TWO_SCANS), noise="counts")
    assert read.map.plane().tolist() == [[5.0, 0.5, 2.0], [2.0, 0.5, 5.0]]
    assert read.map.coordinates[0].values.tolist() == [10.25, 11.25]
    assert read.map.axis.tolist() == [100.0, 102.0, 104.0]
    sigma = read.map.sigma_plane()
    assert sigma is not None
    np.testing.assert_allclose(
        sigma, np.sqrt([[10.0, 1.0, 4.0], [4.0, 1.0, 10.0]]) / 2.0, rtol=1e-15
    )
    assert read.map.metadata.declared_noise() is None, "a mean of two scans is no count"
    report = read.report
    assert report.named_columns == ("Energy", "Step", "Flux")
    assert (report.n_pixels, report.n_scans, report.n_incomplete) == (3, 2, 0)
    assert (report.n_rows_dropped, report.rows_per_step) == (0, (2, 2))
    assert report.incident_spread == 0.5


def test_a_step_without_counts_has_the_sigma_of_one_count_in_all_scans() -> None:
    rows = [(10.0, 1, 1.0, 0, 0), (11.0, 2, 1.0, 0, 1)] * 4
    sigma = _read(_table(rows), noise="counts").map.sigma_plane()
    assert sigma is not None
    assert sigma.tolist() == [[0.25, 0.25], [0.25, 0.5]]


def test_without_a_declaration_there_is_no_sigma() -> None:
    read = _read(_table(((10.0, 1, 1.0, -0.5, 0.25), (11.0, 2, 1.0, 1.0, 2.0))))
    assert read.map.sigma_plane() is None
    assert read.map.metadata.declared_noise() is None


def test_the_flux_weighs_the_scans_and_keeps_the_size_of_the_numbers() -> None:
    """Sum of counts over sum of flux, times the mean flux of the rows used, here 2."""
    read = _read(_table(_TWO_SCANS), flux_column="Flux", noise="counts")
    assert read.map.plane().tolist() == [[5.0, 0.5, 2.0], [2.0, 0.5, 5.0]]
    uneven = (*_TWO_SCANS[:2], (10.5, 1, 7.0, 6, 1, 2), (11.5, 2, 3.0, 3, 0, 9))
    read = _read(_table(uneven), flux_column="Flux", noise="counts")
    mean_flux = (1.0 + 1.0 + 7.0 + 3.0) / 4.0
    np.testing.assert_allclose(
        read.map.plane(),
        [
            [10 / 8 * mean_flux, 1 / 8 * mean_flux, 4 / 8 * mean_flux],
            [4 / 4 * mean_flux, 1 / 4 * mean_flux, 10 / 4 * mean_flux],
        ],
        rtol=1e-15,
    )
    assert read.map.metadata.declared_noise() is None


@pytest.mark.parametrize("flux", [0.0, -1.0])
def test_a_flux_that_is_not_positive_is_refused(flux: float) -> None:
    rows = ((10.0, 1, 1.0, 1, 1), (11.0, 2, flux, 1, 1))
    with pytest.raises(ReadError, match="'Flux' has a value that is not positive"):
        _read(_table(rows), flux_column="Flux")
    assert _read(_table(rows)).map.plane().shape == (2, 2)


_CUT_OFF: Final = (*_TWO_SCANS, (13.0, 1, 1.0, 100, 100, 100))


def test_a_cut_off_scan_is_dropped_or_averaged_and_counted() -> None:
    dropped = _read(_table(_CUT_OFF))
    assert dropped.map.plane().tolist() == [[5.0, 0.5, 2.0], [2.0, 0.5, 5.0]]
    assert (dropped.report.n_scans, dropped.report.n_incomplete) == (3, 1)
    assert (dropped.report.n_rows_dropped, dropped.report.rows_per_step) == (1, (2, 2))

    used = _read(_table(_CUT_OFF), incomplete="average")
    assert used.report.n_rows_dropped == 0
    assert used.report.rows_per_step == (3, 2)
    assert used.map.coordinates[0].values.tolist() == [pytest.approx(33.5 / 3), 11.25]
    assert used.map.plane()[0].tolist() == [110 / 3, 101 / 3, 104 / 3]
    assert used.report.incident_spread == 3.0


def test_a_scan_cut_off_before_a_repeat_is_the_one_that_goes() -> None:
    rows = ((99.0, 1, 1.0, 50, 50), (10.0, 1, 1.0, 1, 2), (11.0, 2, 1.0, 3, 4))
    read = _read(_table(rows))
    assert read.map.coordinates[0].values.tolist() == [10.0, 11.0]
    assert read.map.plane().tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_no_complete_scan_is_refused_unless_all_are_averaged() -> None:
    rows = ((10.0, 1, 1.0, 1, 2), (11.0, 2, 1.0, 3, 4), (11.0, 2, 1.0, 5, 6), (12.0, 3, 1.0, 7, 8))
    with pytest.raises(ReadError, match="none of the 2 scans has all 3 steps"):
        _read(_table(rows))
    read = _read(_table(rows), incomplete="average")
    assert read.map.plane().tolist() == [[1.0, 2.0], [4.0, 5.0], [7.0, 8.0]]


def test_falling_energies_and_a_falling_calibration_give_rising_axes() -> None:
    rows = ((11.0, 1, 1.0, 1, 2, 3), (10.0, 2, 1.0, 4, 5, 6))
    read = _read(_table(rows), calibration=(100.0, -2.0), noise="counts")
    assert read.map.axis.tolist() == [96.0, 98.0, 100.0]
    assert read.map.coordinates[0].values.tolist() == [10.0, 11.0]
    assert read.map.plane().tolist() == [[6.0, 5.0, 4.0], [3.0, 2.0, 1.0]]
    sigma = read.map.sigma_plane()
    assert sigma is not None
    np.testing.assert_allclose(sigma**2, read.map.plane(), rtol=1e-15)


def test_a_second_order_calibration_is_a_polynomial_of_the_pixel_from_zero() -> None:
    rows = ((10.0, 1, 1.0, 1, 2, 3, 4), (11.0, 2, 1.0, 1, 2, 3, 4))
    read = _read(_table(rows), calibration=(100.0, 2.0, 0.5))
    assert read.map.axis.tolist() == [100.0, 102.5, 106.0, 110.5]


@pytest.mark.parametrize("calibration", [(100.0, 0.0), (100.0, 1.0, -1.0), (100.0, 3.0, -1.0)])
def test_a_calibration_that_turns_or_stands_still_is_refused(
    calibration: tuple[float, ...],
) -> None:
    rows = ((10.0, 1, 1.0, 1, 2, 3), (11.0, 2, 1.0, 1, 2, 3))
    with pytest.raises(ReadError, match="not monotonic over the 3 pixels"):
        _read(_table(rows), calibration=calibration)


def test_kev_becomes_ev() -> None:
    rows = ((7.112, 1, 1.0, 1, 2), (7.1125, 2, 1.0, 1, 2))
    read = _read(_table(rows), incident_unit="keV")
    np.testing.assert_allclose(read.map.coordinates[0].values, [7112.0, 7112.5], rtol=1e-15)


@pytest.mark.parametrize(
    ("rows", "changes"),
    [
        (((1.8e305, 1, 1.0, 1, 2), (7.2, 2, 1.0, 1, 2)), {"incident_unit": "keV"}),
        (((1.7e308, 1, 1.0, 1, 2), (-1.7e308, 1, 1.0, 1, 2), (7.2, 2, 1.0, 1, 2)), {}),
        (((7.1, 1, 1.0, 1.7e308, 2), (7.1, 1, 1.0, 1.7e308, 2), (7.2, 2, 1.0, 1, 2)), {}),
        (((7.1, 1, 1e-300, 1e200, 2), (7.2, 2, 1.0, 1, 2)), {"flux_column": "Flux"}),
        (((7.1, 1, 1.7e308, 1, 2), (7.2, 2, 1.7e308, 1, 2)), {"flux_column": "Flux"}),
        # the sum over one step is infinite, the mean over all rows is not
        (
            ((7.1, 1, 1.0574665499190092e307, 1, 2),) * 17 + ((7.2, 2, 1.0, 1, 2),),
            {"flux_column": "Flux"},
        ),
    ],
    ids=["kev", "spread", "counts", "small-flux", "large-flux", "flux-of-one-step"],
)
def test_a_number_too_large_to_convert_or_to_average_is_refused(
    rows: Sequence[Sequence[float]], changes: dict[str, str]
) -> None:
    with pytest.raises(ReadError, match="to convert or to average"):
        _read(_table(rows), incomplete="average", **changes)


@pytest.mark.parametrize(
    ("path", "head", "separator", "table"),
    [
        ("a.dat", "# a scan\n\n#Energy Step Flux\n#\n", " ", {}),
        ("a.dat", "\ufeff#Energy Step Flux\r\n", " ", {}),
        ("a.dat", "Energy Step Flux\n", " ", {"header_rows": 1}),
        ("a.csv", "#Energy, Step, Flux\n", ",", {}),
        ("a.csv", "Energy, Step, Flux\n", ",", {}),
    ],
)
def test_the_names_are_found_in_either_kind_of_header(
    path: str, head: str, separator: str, table: dict[str, int]
) -> None:
    rows = "10.0 1 1.0 3 4\n11.0 2 1.0 5 6\n# the end\n".replace(" ", separator)
    raw = (head + rows.replace(f"#{separator}the{separator}end", "# the end")).encode()
    read = _read(raw, path=path, table=TableFormat.model_validate(table))
    assert read.report.named_columns == ("Energy", "Step", "Flux")
    assert read.map.plane().tolist() == [[3.0, 4.0], [5.0, 6.0]]


@pytest.mark.parametrize("cell", ["", "nan", "-inf"])
def test_a_missing_count_in_the_first_row_of_a_csv_is_refused_with_its_line(cell: str) -> None:
    raw = f"#Energy,Step,Flux\n10.0,1,1.0,{cell},4\n11.0,2,1.0,5,6\n12.0,3,1.0,7,8\n".encode()
    with pytest.raises(ReadError, match=f"line 2: cell {cell!r} is not a number"):
        _read(raw, path="a.csv")


@pytest.mark.parametrize(
    ("head", "message"),
    [
        ("", "0 columns are named 'Step'"),
        ("#Energy Point Flux\n", "0 columns are named 'Step'"),
        ("#Energy Step Step\n", "2 columns are named 'Step'"),
        ("#Energy Step Flux Roi\n", "5 columns and the header 4 names"),
        ("#Energy Step Flux Roi1 Roi2 Roi3\n", "5 columns and the header 6 names"),
    ],
)
def test_a_header_that_does_not_fit_is_refused(head: str, message: str) -> None:
    rows = ((10.0, 1, 1.0, 3, 4), (11.0, 2, 1.0, 5, 6))
    with pytest.raises(ReadError, match=message):
        _read(_table(rows, head))


def test_counts_that_are_none_are_refused_with_their_row() -> None:
    rows = ((10.0, 1, 1.0, 3, 4), (11.0, 2, 1.0, 5.5, 6))
    with pytest.raises(ReadError, match="numeric row 2: point 1"):
        _read(_table(rows), noise="counts")


def test_two_steps_at_one_energy_and_a_single_step_are_refused() -> None:
    same = ((10.0, 1, 1.0, 3, 4), (10.0, 2, 1.0, 5, 6))
    with pytest.raises(ReadError, match="must rise"):
        _read(_table(same))
    with pytest.raises(ReadError, match="at least 2 items"):
        _read(_table(same[:1]))


def test_the_caps_of_the_table_hold() -> None:
    raw = _table(((10.0, 1, 1.0, 3, 4), (11.0, 2, 1.0, 5, 6)))
    assert _read(raw, table=TableFormat(max_signals=5)).report.n_pixels == 2
    with pytest.raises(TableTooLargeError, match="max_signals"):
        _read(raw, table=TableFormat(max_signals=4))


@pytest.mark.parametrize(
    "changes",
    [
        {"incident_column": "Step"},
        {"flux_column": "Energy"},
        {"calibration": [1.0]},
        {"calibration": [1.0, 1.0, 1.0, 1.0]},
        {"calibration": [1.0, float("nan")]},
        {"incident_unit": "nm"},
        {"value_unit": " "},
        {"value_unit": "counts\n"},
    ],
)
def test_options_that_contradict_themselves_are_refused(changes: dict[str, JsonValue]) -> None:
    valid: dict[str, JsonValue] = {
        "incident_column": "Energy",
        "step_column": "Step",
        "calibration": [100.0, 2.0],
    }
    DetectorTableOptions.model_validate(valid)
    with pytest.raises(ValidationError):
        DetectorTableOptions.model_validate({**valid, **changes})


@given(
    n_steps=st.integers(2, 5),
    n_scans=st.integers(1, 4),
    n_pixels=st.integers(2, 6),
    seed=st.integers(0, 2**32 - 1),
)
def test_the_mean_is_numpys_and_the_order_of_the_scans_does_not_matter(
    n_steps: int, n_scans: int, n_pixels: int, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    counts = rng.integers(0, 1000, (n_scans, n_steps, n_pixels))
    head = "#Energy Step\n"

    def table(order: list[int]) -> bytes:
        rows = [
            (100.0 + step, step, *counts[scan, step].tolist())
            for scan in order
            for step in range(n_steps)
        ]
        return _table(rows, head)

    read = _read(table(list(range(n_scans))), noise="counts").map
    np.testing.assert_array_equal(read.plane(), counts.sum(axis=0) / n_scans)
    turned = _read(table(list(reversed(range(n_scans)))), noise="counts").map
    np.testing.assert_array_equal(turned.plane(), read.plane())
    np.testing.assert_array_equal(turned.sigma, read.sigma)


@pytest.mark.parametrize(
    ("rows", "changes", "declared"),
    [
        (_TWO_SCANS[:2], {}, True),
        (_TWO_SCANS[:2], {"flux_column": "Flux"}, False),
        (_TWO_SCANS, {}, False),
        (_TWO_SCANS[:3], {}, True),
        (_TWO_SCANS[:3], {"incomplete": "average"}, False),
    ],
    ids=["one-scan", "flux", "two-scans", "cut-off-dropped", "one-step-twice"],
)
def test_counts_are_declared_where_every_step_has_one_row(
    rows: Sequence[Sequence[float]], changes: dict[str, str], *, declared: bool
) -> None:
    """The mean of several rows is no count, whatever the rows are; its sigma stays."""
    read = _read(_table(rows), noise="counts", **changes)
    assert (COUNTS_DECLARATION in read.map.metadata.items) is declared
    assert read.map.sigma_plane() is not None


def _definition(read: DetectorMapRead) -> str:
    item = read.map.metadata.get(READ_DEFINITION)
    assert isinstance(item, MetaItem)
    assert (item.source, item.unit) == ("reader_derived", None)
    assert isinstance(item.value, str)
    return item.value


def test_a_map_says_how_it_was_read() -> None:
    """The word and the text are pinned: stored projects hold them so."""
    read = _read(_table(_TWO_SCANS), path="private/a.dat", flux_column="Flux")
    assert [item.key for item in read.map.metadata.items] == ["read_definition"]
    assert _definition(read) == (
        '{"options":{"calibration":[100,2],"flux_column":"Flux","incident_column":"Energy",'
        '"incident_unit":"eV","incomplete":"drop","noise":null,"step_column":"Step",'
        '"table":{"comment_prefix":"#","decimal":".","delimiter":"whitespace","header_rows":0},'
        '"value_unit":"counts"},"reader":"read_detector_map"}'
    )


@pytest.mark.parametrize(
    ("raw", "path", "changes"),
    [
        (_table(_CUT_OFF), "a.dat", {"incomplete": "average", "noise": "counts"}),
        (_table(_TWO_SCANS), "a.dat", {"incident_unit": "keV", "calibration": (1.0, -2.0, 0.1)}),
        (b"Energy,Step,Flux\n10,1,1,3,4\n11,2,1,5,6\n", "a.CSV", {"flux_column": "Flux"}),
    ],
)
def test_the_definition_reads_the_same_map_again(
    raw: bytes, path: str, changes: dict[str, object]
) -> None:
    """The delimiter that follows from the file name is written out, so the text stands alone."""
    read = _read(raw, path=path, **changes)
    options = DetectorReadDefinition.model_validate_json(_definition(read)).options
    assert options.table.delimiter != "auto"
    again = read_detector_map(raw, path=path, options=options)
    assert content_hash(again.map) == content_hash(read.map)


def test_a_size_cap_is_no_part_of_the_definition() -> None:
    raw = _table(_TWO_SCANS)
    capped = _read(raw, table=TableFormat(max_signals=9, max_rows=9, max_bytes=999))
    assert content_hash(capped.map) == content_hash(_read(raw).map)
