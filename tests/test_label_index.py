"""The label index names each stored signal by its own column, and only by a label a fit takes.

A header cell is a signal's label only if a step's ``source`` accepts it (no colon, at most 128
characters, never a hash); any other cell gives way to ``column_<n>``, so the read
porcelain advertises only labels the fit takes, shell-quoted, and never a hash. Each label
belongs to its own column, also under an empty first cell, and a header of another width than
the table, under any delimiter, names every column by its number. An ambiguous label is
refused with each candidate's column, file and read time and no hash. A label index that
cannot be written or read leaves the read committed, with a warning; a fit by label then
reports it as a typed error.
"""

import io
import logging
import os
import shlex
from pathlib import Path
from typing import Final, Literal

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.fitting import FitResult
from spectrafit.model.components import ConstantBackground, FitModel, ParameterSpec
from spectrafit.project import labels as label_index
from spectrafit.project.hashing import content_hash
from spectrafit.project.labels import LABELS_FILE, labelled_signals
from spectrafit.project.operations import ReadSignals
from spectrafit.project.session import PROJECT_ENV, STATE_FOLDER, init_project, open_project
from spectrafit.reading.columns import (
    ColumnsOptions,
    TableFormat,
    column_labels,
    header_names,
    read_columns,
    resolve_table,
)
from spectrafit.steps.paths import PathPolicy

COMMA: Final = ColumnsOptions(
    table=TableFormat(delimiter=",", header_rows=1), axis_unit="eV", value_unit="a.u."
)
HEX: Final = "ab" * 32
MODEL: Final = FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=0.0)),))


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


def _table(header: str, delimiter: str, columns: int, seed: int = 1) -> str:
    rng = np.random.default_rng(seed)
    lines = [
        delimiter.join(
            f"{v:.6f}" for v in [float(i), *(float(x) for x in rng.normal(size=columns))]
        )
        for i in range(5)
    ]
    return "\n".join([header, *lines]) + "\n"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    folder = tmp_path / "project"
    folder.mkdir()
    init_project(folder)
    return folder


def _read(root: Path, name: str, options: ColumnsOptions) -> tuple[int, str, str]:
    args = ["read", "read", "--project", str(root), "--path", name]
    return run_cli(app, [*args, "--options", options.model_dump_json(), "--yes"]), name, ""


def _out(capsys: pytest.CaptureFixture[str], root: Path, name: str, opts: ColumnsOptions) -> str:
    code, _, _ = _read(root, name, opts)
    assert code == codes.OK
    return capsys.readouterr().out


def test_a_tab_header_with_an_empty_first_cell_keeps_each_label_on_its_column() -> None:
    options = ColumnsOptions(
        table=TableFormat(delimiter="\t", header_rows=1), axis_unit="eV", value_unit="a.u."
    )
    raw = _table("\tA\tB", "\t", 2).encode()
    read = read_columns(raw, path="t.tsv", options=options)
    assert read.labels == ("A", "B")
    table = np.array(
        [[float(c) for c in line.split("\t")] for line in raw.decode().split("\n")[1:-1]]
    )
    assert np.array_equal(read.signals[1].values, table[:, 2])


@pytest.mark.parametrize("cell", ["time:ms", f"sha256:{HEX}", "x" * 129, ""])
def test_a_header_cell_no_fit_takes_is_stored_and_advertised_as_its_column_number(
    root: Path, capsys: pytest.CaptureFixture[str], cell: str
) -> None:
    """A cell SourceRef refuses becomes ``column_<n>``, 1-based, never a hash."""
    (root / "a.csv").write_text(_table(f"energy,{cell}", ",", 1), encoding="utf-8")
    out = _out(capsys, root, "a.csv", COMMA)
    assert "next: sf fit fit --source column_2 --model" in out
    assert "sha256:" not in out
    session = open_project(root, policy=PathPolicy.LOCATE)
    assert [signal.label for signal in labelled_signals(session)] == ["column_2"]


@pytest.mark.parametrize(("good", "column"), [(128, "x" * 128), (1, "y")])
def test_a_header_cell_at_the_label_bounds_is_kept(
    root: Path, capsys: pytest.CaptureFixture[str], good: int, column: str
) -> None:
    assert len(column) == good
    (root / "a.csv").write_text(_table(f"energy,{column}", ",", 1), encoding="utf-8")
    out = _out(capsys, root, "a.csv", COMMA)
    assert f"next: sf fit fit --source {column} --model" in out


def test_a_fallback_label_another_signal_carries_is_not_advertised(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (root / "a.csv").write_text(_table("energy,column_2", ",", 1, seed=1), encoding="utf-8")
    (root / "b.csv").write_text(_table("energy,time:ms", ",", 1, seed=2), encoding="utf-8")
    _out(capsys, root, "a.csv", COMMA)
    out = _out(capsys, root, "b.csv", COMMA)
    assert "column_2" not in out
    assert "next: sf fit fit --source b.csv --model" in out
    session = open_project(root, policy=PathPolicy.LOCATE)
    assert [signal.label for signal in labelled_signals(session)] == ["column_2", "column_2"]


def test_the_index_has_the_same_line_ends_on_every_system(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A file opened as text without a word about line ends gets those of Windows there."""
    real = os.fdopen

    def as_on_windows(
        handle: int,
        mode: str = "r",
        *,
        encoding: str | None = None,
        newline: str | None = None,
        closefd: bool = True,
    ) -> io.IOBase:
        ends = "\r\n" if newline is None and "b" not in mode else newline
        opened = real(handle, mode, encoding=encoding, newline=ends, closefd=closefd)
        assert isinstance(opened, io.IOBase)
        return opened

    monkeypatch.setattr(label_index.os, "fdopen", as_on_windows)
    (root / "a.csv").write_text(_table("energy,A", ",", 1), encoding="utf-8")
    _out(capsys, root, "a.csv", COMMA)
    written = (root / STATE_FOLDER / LABELS_FILE).read_bytes()
    assert written.endswith(b"}\n")
    assert b"\r" not in written


def test_a_whitespace_header_shorter_than_the_table_names_no_column_by_position() -> None:
    """Under ``whitespace`` an unnamed column cannot be placed, so every label is its number."""
    options = ColumnsOptions(
        table=TableFormat(delimiter="whitespace", header_rows=1), axis_unit="eV", value_unit="a.u."
    )
    raw = _table("\tA\tB", " ", 2).encode()
    read = read_columns(raw, path="t.dat", options=options)
    assert read.labels == ("column_2", "column_3")


def test_a_whitespace_header_wider_than_the_table_names_no_column_by_position() -> None:
    options = ColumnsOptions(
        table=TableFormat(delimiter="whitespace", header_rows=1), axis_unit="eV", value_unit="a.u."
    )
    raw = _table("Energy (eV) Intensity", " ", 1).encode()
    assert read_columns(raw, path="t.dat", options=options).labels == ("column_2",)


def test_a_fit_by_a_whitespace_name_the_read_could_not_place_is_refused(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    options = ColumnsOptions(
        table=TableFormat(delimiter="whitespace", header_rows=1), axis_unit="eV", value_unit="a.u."
    )
    (root / "t.dat").write_text(_table("\tA\tB", " ", 2), encoding="utf-8")
    out = _out(capsys, root, "t.dat", options)
    assert "--source column_2 " in out
    assert "--source column_3 " in out
    args = ["fit", "fit", "--project", str(root), "--source", "B"]
    assert run_cli(app, [*args, "--model", MODEL.model_dump_json(), "--yes"]) == codes.NOT_FOUND
    err = capsys.readouterr().err
    assert "'column_2'" in err
    assert "'column_3'" in err


def test_a_whitespace_header_as_wide_as_the_table_keeps_its_names() -> None:
    options = ColumnsOptions(
        table=TableFormat(delimiter="whitespace", header_rows=1), axis_unit="eV", value_unit="a.u."
    )
    read = read_columns(_table("x A B", " ", 2).encode(), path="t.dat", options=options)
    assert read.labels == ("A", "B")


def test_the_printed_next_step_fits_the_named_column_under_an_empty_first_cell(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """End to end: read a tab table whose axis has no name, then run the printed fit of ``B``."""
    rows = [f"{float(i)}\t{1.0 + 0.01 * (i % 2)}\t{5.0 + 0.01 * (i % 2)}" for i in range(9)]
    (root / "t.tsv").write_text("\n".join(["\tA\tB", *rows]) + "\n", encoding="utf-8")
    tab = ColumnsOptions(
        table=TableFormat(delimiter="\t", header_rows=1), axis_unit="eV", value_unit="a.u."
    )
    out = _out(capsys, root, "t.tsv", tab)
    lines = [line for line in out.splitlines() if line.startswith("next:")]
    assert len(lines) == 2
    (line,) = [line for line in lines if "--source B " in line]
    argv = shlex.split(line.removeprefix("next: sf "))
    argv[argv.index("…")] = MODEL.model_dump_json()
    assert run_cli(app, [*argv, "--project", str(root), "--yes", "--json"]) == codes.OK
    result = FitResult.model_validate_json(capsys.readouterr().out)
    (level,) = [parameter.value for parameter in result.outcome.parameters]
    assert level == pytest.approx(5.0, abs=0.02)


def test_an_unreadable_label_index_leaves_the_read_committed_and_names_no_next_step(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (root / "a.csv").write_text(_table("energy,intensity", ",", 1), encoding="utf-8")
    (root / STATE_FOLDER / LABELS_FILE).write_text("not json\n", encoding="utf-8")
    code, _, _ = _read(root, "a.csv", COMMA)
    captured = capsys.readouterr()
    assert code == codes.OK
    assert "committed" in captured.out
    assert "next:" not in captured.out
    assert "Internal" not in captured.err
    session = open_project(root, policy=PathPolicy.LOCATE)
    assert [op.kind for op in session.operations.entries()] == ["read"]


def test_a_label_looked_up_in_an_unreadable_index_is_a_typed_refusal(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (root / "a.csv").write_text(_table("energy,intensity", ",", 1), encoding="utf-8")
    _out(capsys, root, "a.csv", COMMA)
    with (root / STATE_FOLDER / LABELS_FILE).open("a", encoding="utf-8") as index:
        index.write("not json\n")
    args = ["fit", "fit", "--project", str(root), "--source", "intensity"]
    code = run_cli(app, [*args, "--model", MODEL.model_dump_json(), "--yes"])
    assert code == codes.DATA
    assert "labels.jsonl" in capsys.readouterr().err


def test_a_label_with_a_blank_is_advertised_shell_quoted(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (root / "a.csv").write_text(_table("energy,Intensity (a.u.)", ",", 1), encoding="utf-8")
    out = _out(capsys, root, "a.csv", COMMA)
    quoted = shlex.quote("Intensity (a.u.)")
    assert f"next: sf fit fit --source {quoted} --model" in out


def test_an_ambiguous_label_lists_files_and_read_times_and_no_hash(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (root / "a.csv").write_text(_table("energy,intensity", ",", 1, seed=1), encoding="utf-8")
    (root / "b.csv").write_text(_table("energy,intensity", ",", 1, seed=2), encoding="utf-8")
    _out(capsys, root, "a.csv", COMMA)
    _out(capsys, root, "b.csv", COMMA)
    args = ["fit", "fit", "--project", str(root), "--source", "intensity"]
    args += ["--model", MODEL.model_dump_json(), "--yes"]
    assert run_cli(app, args) != codes.OK
    err = capsys.readouterr().err
    session = open_project(root, policy=PathPolicy.LOCATE)
    for signal in labelled_signals(session):
        assert signal.path in err
        assert signal.read_at in err
    assert err.count("column 2") == 2
    assert "sha256" not in err
    assert "content id" not in err


def test_a_label_index_that_cannot_be_written_leaves_the_read_committed_with_a_warning(
    root: Path, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    (root / "a.csv").write_text(_table("energy,intensity", ",", 1), encoding="utf-8")
    (root / STATE_FOLDER / LABELS_FILE).mkdir()
    with caplog.at_level(logging.WARNING, logger=label_index.__name__):
        code, _, _ = _read(root, "a.csv", COMMA)
    assert code == codes.OK
    assert "committed" in capsys.readouterr().out
    assert any("label" in record.getMessage() for record in caplog.records)
    session = open_project(root, policy=PathPolicy.LOCATE)
    assert [op.kind for op in session.operations.entries()] == ["read"]


def _levels(header: str, delimiter: str, columns: int) -> str:
    """Return a table whose value column ``k`` (1-based) holds the level ``10 k``.

    Args:
        header (str): The header line.
        delimiter (str): The cell separator of the rows.
        columns (int): The number of columns, the axis included.

    Returns:
        str: The table text, nine rows under the header.
    """
    rows = [
        delimiter.join(
            [f"{float(i)}", *(f"{10.0 * k + 0.01 * (i % 2)}" for k in range(2, columns + 1))]
        )
        for i in range(9)
    ]
    return "\n".join([header, *rows]) + "\n"


def _fitted_level(root: Path, capsys: pytest.CaptureFixture[str], source: str) -> float:
    """Fit a constant to ``source`` through the CLI.

    Args:
        root (Path): The project folder.
        capsys (pytest.CaptureFixture[str]): Captures the fit's JSON output.
        source (str): The label or content id the fit takes.

    Returns:
        float: The fitted level.
    """
    args = ["fit", "fit", "--project", str(root), "--source", source, "--yes", "--json"]
    assert run_cli(app, [*args, "--model", MODEL.model_dump_json()]) == codes.OK
    result = FitResult.model_validate_json(capsys.readouterr().out)
    (level,) = [parameter.value for parameter in result.outcome.parameters]
    return level


@pytest.mark.parametrize("delimiter", [",", "\t"])
def test_a_delimited_header_narrower_than_the_table_names_every_column_by_its_number(
    root: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    delimiter: Literal[",", "\t"],
) -> None:
    """``A,B`` over three columns (R's ``write.table`` with row names) places no name.

    The header cannot tell whether the axis or the last column lost its name, so ``B`` must
    not reach the fit; ``column_3`` fits the third column, whose level is 30.
    """
    (root / "t.txt").write_text(_levels(f"A{delimiter}B", delimiter, 3), encoding="utf-8")
    options = ColumnsOptions(
        table=TableFormat(delimiter=delimiter, header_rows=1), axis_unit="eV", value_unit="a.u."
    )
    with caplog.at_level(logging.WARNING):
        out = _out(capsys, root, "t.txt", options)
    assert "--source column_2 " in out
    assert "--source column_3 " in out
    assert any(
        "the header has 2 cells and the table 3 columns" in record.getMessage()
        for record in caplog.records
    )
    args = ["fit", "fit", "--project", str(root), "--source", "B"]
    assert run_cli(app, [*args, "--model", MODEL.model_dump_json(), "--yes"]) == codes.NOT_FOUND
    capsys.readouterr()
    assert _fitted_level(root, capsys, "column_3") == pytest.approx(30.0, abs=0.02)


@pytest.mark.parametrize(
    ("header", "labels"),
    [
        ("energy,A", ("column_2", "column_3")),
        ("energy,A,B", ("A", "B")),
        (",A,B", ("A", "B")),
        ("energy,A,B,C", ("column_2", "column_3")),
    ],
)
def test_a_delimited_header_is_placed_only_at_the_table_width(
    header: str, labels: tuple[str, str]
) -> None:
    """Boundary of the width check under a real delimiter: width - 1, width, width + 1."""
    raw = _levels(header, ",", 3).encode()
    assert read_columns(raw, path="t.csv", options=COMMA).labels == labels


def test_known_limit_a_whitespace_header_with_a_blank_in_a_name_at_the_table_width() -> None:
    """Known limit: ``Energy (eV) Mu`` over three columns splits into three cells.

    The cell count equals the table width, so the names are placed from the left and ``Mu``
    labels the third column although it names the second. No header alone can tell this
    from three real names; the test pins the current behaviour so a change is deliberate.
    """
    options = ColumnsOptions(
        table=TableFormat(delimiter="whitespace", header_rows=1), axis_unit="eV", value_unit="a.u."
    )
    raw = _levels("Energy (eV) Mu", " ", 3).encode()
    assert read_columns(raw, path="t.dat", options=options).labels == ("(eV)", "Mu")


def test_an_unknown_label_names_the_known_labels_and_no_hash(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (root / "a.csv").write_text(_table("energy,intensity", ",", 1), encoding="utf-8")
    _out(capsys, root, "a.csv", COMMA)
    args = ["fit", "fit", "--project", str(root), "--source", "intensty"]
    assert run_cli(app, [*args, "--model", MODEL.model_dump_json(), "--yes"]) == codes.NOT_FOUND
    err = capsys.readouterr().err
    assert "'intensity'" in err
    assert "--json" in err
    assert "sha256" not in err


def test_a_label_without_a_bound_project_names_no_hash() -> None:
    with pytest.raises(label_index.UnknownLabelError) as caught:
        label_index.resolve_label("intensity", None)
    assert "sha256" not in str(caught.value)


@pytest.mark.parametrize(("labels", "columns"), [(("A",), ()), ((), (2,)), (("A", "B"), (2, 3))])
def test_read_signals_refuse_labels_that_do_not_match_columns_and_signals(
    labels: tuple[str, ...], columns: tuple[int, ...]
) -> None:
    """``labels`` and ``columns`` are equally long, and as long as ``signals`` unless empty."""
    read = read_columns(_table("energy,A", ",", 1).encode(), path="a.csv", options=COMMA)
    with pytest.raises(ValidationError):
        ReadSignals(
            content_ids=tuple(map(content_hash, read.signals)),
            signals=read.signals,
            labels=labels,
            columns=columns,
        )


@given(
    names=st.lists(st.sampled_from(["A", "B", "", "t:ms"]), min_size=1, max_size=6),
    width=st.integers(min_value=1, max_value=6),
)
def test_a_header_of_another_width_names_each_value_column_by_its_number(
    names: list[str], width: int
) -> None:
    """One label per value column; at a width mismatch every label is ``column_<n>``."""
    values = tuple(range(1, width))
    labels = column_labels(tuple(names), values, width=width)
    assert len(labels) == len(values)
    if len(names) != width:
        assert labels == tuple(f"column_{i + 1}" for i in values)


def test_labels_that_do_not_pair_with_the_signals_are_not_indexed_and_warn(
    root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A mismatch is refused by the strict pairing and logged; no label is half indexed."""
    raw = _table("energy,A,B", ",", 2).encode()
    read = read_columns(raw, path="a.csv", options=COMMA)
    session = open_project(root, policy=PathPolicy.LOCATE)
    ids = tuple(map(content_hash, read.signals))
    with caplog.at_level(logging.WARNING, logger=label_index.__name__):
        label_index.record_labels(session, ids, (("A", 2),), read.signals)
    assert labelled_signals(session) == ()
    assert any("not indexed" in record.getMessage() for record in caplog.records)


def test_a_read_without_a_header_indexes_nothing_and_warns_nothing(
    root: Path, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    (root / "a.csv").write_text(_table("0,0", ",", 1), encoding="utf-8")
    plain = ColumnsOptions(table=TableFormat(delimiter=","), axis_unit="eV", value_unit="a.u.")
    with caplog.at_level(logging.WARNING, logger=label_index.__name__):
        _out(capsys, root, "a.csv", plain)
    assert caplog.records == []
    args = ["fit", "fit", "--project", str(root), "--source", "intensity"]
    assert run_cli(app, [*args, "--model", MODEL.model_dump_json(), "--yes"]) == codes.NOT_FOUND
    err = capsys.readouterr().err
    assert "the labels are: none" in err
    assert "pass one of these labels" not in err
    assert "sha256" not in err


def test_an_auto_csv_without_header_rows_takes_the_detected_header_as_labels(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """``"auto"`` at ``header_rows=0``: the header `resolve_table` detects names the columns."""
    raw = _table("E,A,B", ",", 2).encode()
    options = ColumnsOptions(axis_unit="eV", value_unit="a.u.")
    assert header_names(raw, resolve_table(raw, "t.csv", options.table)) == ("E", "A", "B")
    with caplog.at_level(logging.WARNING):
        read = read_columns(raw, path="t.csv", options=options)
    assert read.labels == ("A", "B")
    assert read.columns == (2, 3)
    assert not caplog.records


def test_an_auto_csv_with_one_header_row_splits_the_header_by_commas(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """``"auto"`` at ``header_rows=1``: the header splits at the resolved comma."""
    raw = _table("E,A,B", ",", 2).encode()
    options = ColumnsOptions(table=TableFormat(header_rows=1), axis_unit="eV", value_unit="a.u.")
    with caplog.at_level(logging.WARNING):
        read = read_columns(raw, path="t.csv", options=options)
    assert read.labels == ("A", "B")
    assert not caplog.records


@pytest.mark.parametrize(("header_rows", "labels"), [(0, ()), (1, ("A", "B"))])
def test_an_auto_whitespace_txt_splits_its_header_on_the_resolved_whitespace(
    header_rows: int, labels: tuple[str, ...]
) -> None:
    """A ``.txt`` under ``"auto"`` is white space: no header without ``header_rows``."""
    body = _table("x A B", " ", 2)
    raw = (body if header_rows else body.split("\n", 1)[1]).encode()
    options = ColumnsOptions(
        table=TableFormat(header_rows=header_rows), axis_unit="eV", value_unit="a.u."
    )
    assert read_columns(raw, path="t.txt", options=options).labels == labels


@pytest.mark.parametrize("mark", ["\u2028", "\u2029", "\u0085"])
def test_a_label_with_a_character_that_ends_a_line_elsewhere_keeps_the_index_readable(
    root: Path, capsys: pytest.CaptureFixture[str], mark: str
) -> None:
    """The index has one entry per newline; Python's ``splitlines`` breaks at more characters."""
    (root / "a.csv").write_bytes(_table(f"E,left{mark}right", ",", 1).encode())
    code, _, _ = _read(root, "a.csv", COMMA)
    assert code == codes.OK
    (root / "b.csv").write_bytes(_table("E,plain", ",", 1, seed=2).encode())
    code, _, _ = _read(root, "b.csv", COMMA)
    assert code == codes.OK
    session = open_project(root, policy=PathPolicy.LOCATE)
    found = [entry.label for entry in labelled_signals(session)]
    assert found == [f"left{mark}right", "plain"]
    assert "--source plain" in capsys.readouterr().out
