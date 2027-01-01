"""A ``.csv`` file read without table options is comma-delimited, a text first line its header.

The default delimiter ``"auto"`` is resolved per file, so an explicit table option the
caller sets wins, and a step dumped with ``"auto"`` resolves the same way on replay; other
suffixes read as white space.
"""

from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import JsonValue

from spectrafit.project.session import PROJECT_ENV, init_project, open_project, resolve_step_paths
from spectrafit.reading._files import ReadError
from spectrafit.reading.columns import ColumnsOptions, TableFormat, read_columns
from spectrafit.reading.read_step import Read
from spectrafit.steps.paths import PathPolicy

_ROWS = 50
_AXIS = tuple(7100.0 + 0.5 * n for n in range(_ROWS))
_VALUES = tuple(0.01 * n for n in range(_ROWS))
_UNITS = ColumnsOptions(axis_unit="eV", value_unit="1")


def _csv(*, header: bool = True, delimiter: str = ",") -> bytes:
    rows = [f"{x!r}{delimiter}{y!r}" for x, y in zip(_AXIS, _VALUES, strict=True)]
    head = [f"energy_eV{delimiter}intensity"] if header else []
    return ("\n".join(head + rows) + "\n").encode()


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


def _step(root: Path, name: str, options: dict[str, JsonValue]) -> Read:
    step = Read.model_validate({"path": name, "options": options})
    return resolve_step_paths(step, project=open_project(root, policy=PathPolicy.LOCATE))


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A project with ``spectrum.csv``: one header line and 50 comma-separated rows.

    Returns:
        Path: The initialised project folder.
    """
    folder = tmp_path / "project"
    folder.mkdir()
    (folder / "spectrum.csv").write_bytes(_csv())
    init_project(folder)
    return folder


def test_the_read_step_reads_a_csv_with_only_the_units(root: Path) -> None:
    signals = _step(root, "spectrum.csv", {"axis_unit": "eV", "value_unit": "1"}).run().signals
    assert len(signals) == 1
    assert tuple(signals[0].axis) == _AXIS
    assert tuple(signals[0].values) == _VALUES


def test_a_replayed_step_reads_the_same_values(root: Path) -> None:
    step = _step(root, "spectrum.csv", {"axis_unit": "eV", "value_unit": "1"})
    dumped = step.model_dump(mode="json")
    replayed = Read.model_validate(dumped)
    again = resolve_step_paths(replayed, project=open_project(root, policy=PathPolicy.LOCATE))
    assert again.run().signals == step.run().signals


def test_an_explicit_table_option_wins(root: Path) -> None:
    options: dict[str, JsonValue] = {
        "axis_unit": "eV",
        "value_unit": "1",
        "table": {"delimiter": ","},
    }
    with pytest.raises(ReadError, match="line 1: cell 'energy_eV' is not a number"):
        _step(root, "spectrum.csv", options).run()


def test_an_explicit_header_rows_skips_that_many_lines() -> None:
    options = ColumnsOptions(
        table=TableFormat(delimiter=",", header_rows=2), axis_unit="eV", value_unit="1"
    )
    signal = read_columns(_csv(), path="spectrum.csv", options=options).signals[0]
    assert tuple(signal.axis) == _AXIS[1:]


@pytest.mark.parametrize("name", ["spectrum.csv", "SPECTRUM.CSV", "data/run.1.csv"])
def test_a_csv_suffix_in_any_case_gets_the_csv_defaults(name: str) -> None:
    signal = read_columns(_csv(), path=name, options=_UNITS).signals[0]
    assert tuple(signal.axis) == _AXIS


def test_a_numeric_first_line_is_data_not_a_header() -> None:
    signal = read_columns(_csv(header=False), path="spectrum.csv", options=_UNITS).signals[0]
    assert tuple(signal.axis) == _AXIS


@pytest.mark.parametrize(
    ("head", "header"),
    [
        (b"# exported 2026-12-13\n\n", True),
        (b"# exported 2026-12-13\n\n", False),
        (b"\xef\xbb\xbf", True),
        (b"\xef\xbb\xbf", False),
    ],
)
def test_comment_blank_and_bom_before_the_first_line_do_not_change_the_header(
    *, head: bytes, header: bool
) -> None:
    raw = head + _csv(header=header)
    signal = read_columns(raw, path="spectrum.csv", options=_UNITS).signals[0]
    assert tuple(signal.axis) == _AXIS


def test_a_single_header_line_without_rows_names_the_table_options() -> None:
    with pytest.raises(ReadError) as caught:
        read_columns(b"energy_eV,intensity\n", path="spectrum.csv", options=_UNITS)
    assert caught.value.problem == "the file has no numeric rows"
    assert caught.value.next_step == "check table.header_rows and table.comment_prefix"


def test_a_two_row_csv_without_header_reads_both_rows() -> None:
    signals = read_columns(b"1.5,2.5\n3.5,4.5\n", path="two.csv", options=_UNITS).signals
    assert tuple(signals[0].axis) == (1.5, 3.5)
    assert tuple(signals[0].values) == (2.5, 4.5)


@pytest.mark.parametrize("name", ["spectrum.txt", "spectrum.dat", "spectrum", "spectrum.csv.txt"])
def test_a_whitespace_file_of_another_suffix_is_unchanged(name: str) -> None:
    raw = _csv(header=False, delimiter="  ")
    signal = read_columns(raw, path=name, options=_UNITS).signals[0]
    assert tuple(signal.axis) == _AXIS
    assert tuple(signal.values) == _VALUES


def test_a_comma_file_of_another_suffix_still_needs_the_table_options() -> None:
    with pytest.raises(ReadError, match="line 1: cell 'energy_eV,intensity' is not a number"):
        read_columns(_csv(), path="spectrum.txt", options=_UNITS)


_FINITE = st.floats(allow_nan=False, allow_infinity=False, width=64)


@given(rows=st.lists(st.tuples(_FINITE, _FINITE), min_size=2, max_size=20), header=st.booleans())
def test_written_values_read_back_bit_for_bit(
    *, rows: list[tuple[float, float]], header: bool
) -> None:
    lines = [f"{x!r},{y!r}" for x, y in rows]
    head = ["x,y"] if header else []
    raw = ("\n".join(head + lines) + "\n").encode()
    signal = read_columns(raw, path="t.csv", options=_UNITS).signals[0]
    np.testing.assert_array_equal(signal.axis, [x for x, _ in rows])
    np.testing.assert_array_equal(signal.values, [y for _, y in rows])
