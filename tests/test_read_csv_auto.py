"""The ``"auto"`` delimiter: commas for a ``.csv`` file, white space otherwise.

``"auto"`` is the default of `TableFormat.delimiter`. On a ``.csv`` path it reads commas, and at
``header_rows=0`` a first line with a cell of text is one header row; an empty cell, ``nan`` and
``inf`` are missing values and no text, so a first row with them is refused like any other row. An
explicit ``"whitespace"`` (which every step stored before ``"auto"`` carries) is honoured, so old
projects replay unchanged. The standalone Longhand file reads with the table the read actually
used.
"""

import math
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from spectrafit.project.hashing import content_hash
from spectrafit.project.ledger import RunLedger
from spectrafit.project.paths import ProjectRoot
from spectrafit.project.recipe import PlanStore, Workspace
from spectrafit.project.session import PROJECT_ENV, init_project, open_project, resolve_step_paths
from spectrafit.project.store import ObjectStore
from spectrafit.reading._files import ReadError
from spectrafit.reading.columns import (
    ColumnsOptions,
    Orientation,
    TableFormat,
    parse_table,
    read_columns,
    resolve_table,
)
from spectrafit.reading.long import LongOptions, read_long
from spectrafit.reading.read_step import Read
from spectrafit.report.longhand.export import export_longhand, plan_longhand
from spectrafit.report.verify import ColumnsSource
from spectrafit.steps.paths import PathPolicy

if TYPE_CHECKING:
    from pydantic import JsonValue


_UNITS = ColumnsOptions(axis_unit="eV", value_unit="1")
_WHITESPACE = ColumnsOptions(
    table=TableFormat(delimiter="whitespace"), axis_unit="eV", value_unit="1"
)
_SPACED = b"7100.0 0.5\n7100.5 0.6\n7101.0 0.7\n"


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


def test_auto_is_the_default_delimiter() -> None:
    assert TableFormat().delimiter == "auto"


def test_auto_without_a_path_reads_white_space() -> None:
    assert parse_table(b"1 2\n3 4\n", TableFormat()) == ((1.0, 2.0), (3.0, 4.0))


def test_a_first_row_the_parse_accepts_is_data() -> None:
    raw = b"1.0,\t2.0\n3.0,4.0\n5.0,6.0\n"
    signal = read_columns(raw, path="a.csv", options=_UNITS).signals[0]
    assert tuple(signal.axis) == (1.0, 3.0, 5.0)


@pytest.mark.parametrize("first", [b" ", b"\x1c", b"\x1c\x1d \t"])
def test_a_line_the_parse_skips_as_blank_does_not_eat_the_first_row(first: bytes) -> None:
    raw = first + b"\n1.0,2.0\n3.0,4.0\n5.0,6.0\n"
    signal = read_columns(raw, path="a.csv", options=_UNITS).signals[0]
    assert tuple(signal.axis) == (1.0, 3.0, 5.0)


_LINE = st.text(alphabet="0123456789.,+-eE \t\x1cxnaif", max_size=12)


def _is_text(cell: str) -> bool:
    if not cell.strip():
        return False
    try:
        float(cell.strip())
    except ValueError:
        return True
    return False


@given(line=_LINE)
def test_a_first_line_is_a_header_exactly_when_a_cell_is_text(line: str) -> None:
    """The oracle is Python's `float` on each cell: a blank cell, ``nan`` and ``inf`` are no text.

    A blank line is skipped by the parse and is no header; a line without a comma makes the
    ``.csv`` a white-space table.
    """
    raw = line.encode() + b"\n1.0,2.0\n3.0,4.0\n"
    resolved = resolve_table(raw, "a.csv", TableFormat())
    if not line.strip():
        assert (resolved.delimiter, resolved.header_rows) == (",", 0)
    elif "," not in line:
        assert (resolved.delimiter, resolved.header_rows) == ("whitespace", 0)
    else:
        assert resolved.delimiter == ","
        assert resolved.header_rows == int(any(_is_text(cell) for cell in line.split(",")))


_MISSING_CELLS = ("", " ", "nan", "NaN", "-nan", "inf", "-Inf", "+infinity")
_LONG = LongOptions(
    x_index=0,
    y_index=1,
    z_index=2,
    x_name="incident",
    y_name="emitted",
    x_unit="eV",
    y_unit="eV",
    z_unit="1",
)


@pytest.mark.parametrize("cell", _MISSING_CELLS)
@pytest.mark.parametrize("orientation", ["columns", "rows"])
def test_a_missing_value_in_the_first_row_is_refused_as_in_any_other_row(
    cell: str, orientation: Orientation
) -> None:
    options = _UNITS.model_copy(update={"orientation": orientation})
    gap, good = f"400.0,{cell},7", ["401.0,5,8", "402.0,6,9", "403.0,7,10"]
    for line in (1, 3):
        rows = [*good[: line - 1], gap, *good[line - 1 :]]
        with pytest.raises(ReadError) as refused:
            read_columns("\n".join(rows).encode(), path="a.csv", options=options)
        assert refused.value.problem == f"line {line}: cell {cell.strip()!r} is not a number"
        assert refused.value.next_step == (
            "non-finite and empty cells are not read; remove or repair the row"
        )


@pytest.mark.parametrize("cell", _MISSING_CELLS)
def test_the_long_reader_refuses_a_missing_value_in_the_first_row(cell: str) -> None:
    raw = f"1.0,10.0,{cell}\n1.0,20.0,0.6\n2.0,10.0,0.7\n2.0,20.0,0.8\n".encode()
    with pytest.raises(ReadError, match=r"line 1: cell .* is not a number"):
        read_long(raw, path="map.csv", options=_LONG)


def test_a_number_beyond_float64_in_the_first_row_is_refused() -> None:
    with pytest.raises(ReadError, match="line 1: cell '1e999' is too large for float64"):
        read_columns(b"1e999,2\n3,4\n5,6\n", path="a.csv", options=_UNITS)


def test_a_comment_above_does_not_make_the_first_row_a_header() -> None:
    raw = b"# energy,counts\n\n400.0,nan\n401.0,5\n402.0,6\n"
    with pytest.raises(ReadError, match="line 3: cell 'nan' is not a number"):
        read_columns(raw, path="a.csv", options=_UNITS)


@pytest.mark.parametrize("head", [",cold,warm", "energy,,", "energy,nan,300", " ,10 K,300 K"])
def test_a_header_with_an_empty_cell_or_a_number_stays_a_header(head: str) -> None:
    raw = f"{head}\n700,10,11\n701,14,13\n".encode()
    signals = read_columns(raw, path="a.csv", options=_UNITS).signals
    assert [tuple(signal.axis) for signal in signals] == [(700.0, 701.0)] * 2
    assert [tuple(signal.values) for signal in signals] == [(10.0, 14.0), (11.0, 13.0)]


def test_a_header_of_numbers_over_an_unnamed_axis_needs_header_rows() -> None:
    raw = b",10,300\n700,10,11\n701,14,13\n"
    with pytest.raises(ReadError, match="line 1: cell '' is not a number"):
        read_columns(raw, path="a.csv", options=_UNITS)
    options = _UNITS.model_copy(update={"table": TableFormat(header_rows=1)})
    read = read_columns(raw, path="a.csv", options=options)
    assert read.labels == ("10", "300")
    assert tuple(read.signals[0].axis) == (700.0, 701.0)


@pytest.mark.parametrize(
    ("table", "path", "raw", "expected"),
    [
        (TableFormat(delimiter="whitespace"), "a.csv", b"x,y\n", ("whitespace", 0)),
        (TableFormat(delimiter=","), "a.txt", b"x,y\n", (",", 0)),
        (TableFormat(), "a.txt", b"x,y\n", ("whitespace", 0)),
        (TableFormat(), None, b"x,y\n", ("whitespace", 0)),
        (TableFormat(decimal=","), "a.csv", b"x,y\n", ("whitespace", 0)),
        (TableFormat(), "a.csv", b"1 2\n", ("whitespace", 0)),
        (TableFormat(), "a.csv", b"x,y\n", (",", 1)),
        (TableFormat(), "a.csv", b"1,2\n", (",", 0)),
        (TableFormat(), "a.csv", b"1,,nan\n", (",", 0)),
        (TableFormat(), "a.csv", b"x,,nan\n", (",", 1)),
        (TableFormat(header_rows=2), "a.csv", b"x,y\n", (",", 2)),
        (TableFormat(), "A.CSV", b"# only a comment\n\n", (",", 0)),
        (TableFormat(), "a.csv", b"\xff,y\n", (",", 0)),
    ],
)
def test_resolve_table_decision_table(
    *, table: TableFormat, path: str | None, raw: bytes, expected: tuple[str, int]
) -> None:
    """One row per combination `resolve_table` decides on.

    ========== ===== ======= ===================== =========== ==================
    delimiter  .csv  decimal first content line    header_rows result
    ========== ===== ======= ===================== =========== ==================
    whitespace yes   .       comma, text           0           whitespace, 0
    ,          no    .       comma, text           0           ``,``, 0
    auto       no    .       comma, text           0           whitespace, 0
    auto       none  .       comma, text           0           whitespace, 0
    auto       yes   ,       comma, text           0           whitespace, 0
    auto       yes   .       no comma              0           whitespace, 0
    auto       yes   .       comma, text           0           ``,``, 1
    auto       yes   .       comma, numbers        0           ``,``, 0
    auto       yes   .       comma, missing value  0           ``,``, 0
    auto       yes   .       text, missing value   0           ``,``, 1
    auto       yes   .       comma, text           2           ``,``, 2
    auto       yes   .       none (comments only)  0           ``,``, 0
    auto       yes   .       not UTF-8             0           ``,``, 0
    ========== ===== ======= ===================== =========== ==================

    An explicit delimiter ends the decision, so its other columns are not varied; a non-UTF-8
    line is left to the parse, which refuses it with its line number.
    """
    resolved = resolve_table(raw, path, table)
    assert (resolved.delimiter, resolved.header_rows) == expected


def test_a_first_line_that_is_not_utf8_is_left_to_the_parse() -> None:
    with pytest.raises(ReadError, match="line 1: the file is not UTF-8 text"):
        read_columns(b"\xff,1\n1.0,2.0\n3.0,4.0\n", path="a.csv", options=_UNITS)


def test_the_long_reader_reads_a_csv_with_a_header_by_itself() -> None:
    raw = b"x,y,z\n1.0,10.0,0.5\n1.0,20.0,0.6\n2.0,10.0,0.7\n2.0,20.0,0.8\n"
    grid = read_long(raw, path="map.csv", options=_LONG)
    assert tuple(grid.x) == (1.0, 2.0)
    assert tuple(grid.y) == (10.0, 20.0)


def test_auto_with_a_decimal_comma_on_a_csv_reads_white_space() -> None:
    options = ColumnsOptions(table=TableFormat(decimal=","), axis_unit="eV", value_unit="1")
    signal = read_columns(b"1,5 2,5\n3,5 4,5\n", path="a.csv", options=options).signals[0]
    assert tuple(signal.axis) == (1.5, 3.5)


def test_an_explicit_whitespace_delimiter_reads_a_whitespace_csv() -> None:
    signal = read_columns(_SPACED, path="old.csv", options=_WHITESPACE).signals[0]
    assert tuple(signal.axis) == (7100.0, 7100.5, 7101.0)
    assert tuple(signal.values) == (0.5, 0.6, 0.7)


def test_an_explicit_header_rows_turns_off_the_header_test() -> None:
    options = ColumnsOptions(table=TableFormat(header_rows=1), axis_unit="eV", value_unit="1")
    signal = read_columns(b"x,y\n1,2\n3,4\n5,6\n", path="a.csv", options=options).signals[0]
    assert tuple(signal.axis) == (1.0, 3.0, 5.0)


def test_a_stored_whitespace_step_of_a_csv_replays_to_the_same_content_id(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    (root / "old.csv").write_bytes(_SPACED)
    init_project(root)
    expected = content_hash(read_columns(_SPACED, path="old.csv", options=_WHITESPACE).signals[0])
    table: dict[str, JsonValue] = {
        "delimiter": "whitespace",
        "decimal": ".",
        "comment_prefix": "#",
        "header_rows": 0,
    }
    stored: dict[str, JsonValue] = {
        "path": "old.csv",
        "options": {"axis_unit": "eV", "value_unit": "1", "table": table},
    }
    step = resolve_step_paths(
        Read.model_validate(stored), project=open_project(root, policy=PathPolicy.LOCATE)
    )
    assert step.run().content_ids == (expected,)


def test_the_standalone_longhand_reads_a_csv_with_the_resolved_table(tmp_path: Path) -> None:
    root = tmp_path / "project"
    (root / "data").mkdir(parents=True)
    axis = np.linspace(7100.0, 7110.0, 41)
    rows = [f"{a!r},{math.sin(a)!r}" for a in axis.tolist()]
    data = root / "data" / "fe_k.csv"
    data.write_bytes(("energy_eV,intensity\n" + "\n".join(rows) + "\n").encode())
    store = ObjectStore(root=root / ".spectrafit" / "store")
    raw = read_columns(data.read_bytes(), path="data/fe_k.csv", options=_UNITS).signals[0]
    store.put(raw)
    workspace = Workspace(store=store, plans=PlanStore(root=store.root))
    plan = plan_longhand(
        content_hash(raw),
        project=ProjectRoot(root=root),
        workspace=workspace.with_document(raw),
        ledger=RunLedger(path=root / ".spectrafit" / "runs.jsonl"),
        sources=(ColumnsSource(file=data, options=_UNITS),),
    )
    recorded = plan.inputs[0].options.table
    assert (recorded.delimiter, recorded.header_rows) == (",", 1)
    made = export_longhand(
        content_hash(raw),
        flavour="standalone",
        form="script",
        project=ProjectRoot(root=root),
        workspace=workspace.with_document(raw),
        ledger=RunLedger(path=root / ".spectrafit" / "runs.jsonl"),
        sources=(ColumnsSource(file=data, options=_UNITS),),
        fit=None,
        redacted=False,
    )
    folder = root / "longhand"
    folder.mkdir()
    path = folder / made.file_name
    path.write_text(made.text, encoding="utf-8")
    finished = subprocess.run(  # noqa: S603  the test's own interpreter on a file it just wrote
        [sys.executable, "-I", str(path)],
        capture_output=True,
        text=True,
        check=False,
        cwd=folder,
        timeout=600,
    )
    assert finished.returncode == 0, finished.stderr
