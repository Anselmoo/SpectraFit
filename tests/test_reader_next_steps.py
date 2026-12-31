"""The next step of a refused file helps with the cause of the refusal.

A missing point is written as ``nan``, ``inf`` or an empty cell; the options of the table do not
help there, removing or repairing the row does. An error column made as the square root of the
counts is zero where nothing was counted; the column indices are right then. A file is called an
HDF5 file only when it has the HDF5 signature, whatever type was given for it.
"""

import io
from pathlib import Path
from typing import Final

import h5py
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import JsonValue

from spectrafit.project.session import init_project, open_project, resolve_step_paths
from spectrafit.reading._files import ReadError
from spectrafit.reading.columns import ColumnsOptions, TableFormat, parse_table, read_columns
from spectrafit.reading.read_step import Read
from spectrafit.steps.paths import PathPolicy

REPAIR_ROW: Final = "non-finite and empty cells are not read; remove or repair the row"
CHECK_TABLE: Final = "check the table.delimiter, table.decimal and table.header_rows options"
CHECK_INDICES: Final = "check the axis, value and sigma indices"
COUNTS: Final = (
    'for raw counts leave out sigma_indices and read with noise="counts", or write '
    "sqrt(max(N, 1)) into the sigma column"
)
HDF5: Final = (
    "list them with the step explain_hdf5 of the unit read; one dataset is read in Python only, "
    "with Hdf5File.read_hyperslab; a KiMoPack project file needs file_type kimopack_hdf5"
)
UNITS: Final[dict[str, JsonValue]] = {"axis_unit": "eV", "value_unit": "counts"}
COMMA: Final[dict[str, JsonValue]] = {"delimiter": ","}


@pytest.mark.parametrize(
    ("cell", "decimal", "step"),
    [
        ("nan", ".", REPAIR_ROW),
        ("NaN", ".", REPAIR_ROW),
        ("-nan", ".", REPAIR_ROW),
        ("inf", ".", REPAIR_ROW),
        ("+Inf", ".", REPAIR_ROW),
        ("-INFINITY", ".", REPAIR_ROW),
        ("", ".", REPAIR_ROW),
        ("nan", ",", REPAIR_ROW),
        ("nano", ".", CHECK_TABLE),
        ("in", ".", CHECK_TABLE),
        ("infinit", ".", CHECK_TABLE),
        ("n/a", ".", CHECK_TABLE),
        ("-", ".", CHECK_TABLE),
        ("energy_eV", ".", CHECK_TABLE),
        ("1.5", ",", CHECK_TABLE),
    ],
)
def test_a_missing_value_and_a_wrong_table_option_have_their_own_next_step(
    cell: str, decimal: str, step: str
) -> None:
    raw = f"1;2\n2;{cell}\n3;4\n".encode()
    table = TableFormat.model_validate({"delimiter": ";", "decimal": decimal})
    with pytest.raises(ReadError) as caught:
        parse_table(raw, table)
    assert caught.value.problem == f"line 2: cell {cell!r} is not a number"
    assert caught.value.next_step == step


def _with_sigma(sigma: list[float]) -> bytes:
    rows = zip([1.0, 2.0, 3.0], [0.0, 4.0, 9.0], sigma, strict=True)
    return "".join(f"{x!r},{y!r},{s!r}\n" for x, y, s in rows).encode()


def _options(*, counts: bool = False) -> ColumnsOptions:
    return ColumnsOptions(
        table=TableFormat(delimiter=","),
        axis_unit="eV",
        value_unit="counts",
        value_indices=(1,),
        sigma_indices=None if counts else (2,),
        noise="counts" if counts else None,
    )


@given(
    sigma=st.lists(st.sampled_from([-1.0, -5e-324, -0.0, 0.0, 5e-324, 2.0]), min_size=3, max_size=3)
)
def test_an_error_bar_of_zero_or_below_names_the_two_ways_for_counts(sigma: list[float]) -> None:
    raw = _with_sigma(sigma)
    if min(sigma) > 0.0:
        assert read_columns(raw, path="a.csv", options=_options()).signals[0].sigma is not None
        return
    with pytest.raises(ReadError) as caught:
        read_columns(raw, path="a.csv", options=_options())
    assert "sigma must be positive, got " in caught.value.problem
    assert caught.value.next_step == COUNTS


def test_both_ways_named_for_counts_read_the_file() -> None:
    raw = _with_sigma([0.0, 2.0, 3.0])
    declared = read_columns(raw, path="a.csv", options=_options(counts=True)).signals[0]
    repaired = read_columns(_with_sigma([1.0, 2.0, 3.0]), path="a.csv", options=_options()).signals[
        0
    ]
    assert declared.sigma is not None
    assert repaired.sigma is not None
    np.testing.assert_array_equal(declared.sigma, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(repaired.sigma, [1.0, 2.0, 3.0])


def test_another_cause_beside_an_error_bar_of_zero_keeps_its_next_step() -> None:
    with pytest.raises(ReadError) as caught:
        read_columns(b"1.0,0.0,0.0\n", path="a.csv", options=_options())
    assert "a signal needs at least 2 points, got 1" in caught.value.problem
    assert caught.value.next_step == CHECK_INDICES


def _hdf5(user_block: int = 0) -> bytes:
    buffer = io.BytesIO()
    with h5py.File(buffer, "w", userblock_size=user_block) as file:
        file.create_dataset("entry/y", data=np.arange(5.0))
    return buffer.getvalue()


def _refused(
    root: Path, raw: bytes, *, file_type: str = "auto", table: dict[str, JsonValue] | None = None
) -> ReadError:
    """Read bytes as the file ``data.bin`` of a project and give the refusal.

    Args:
        root (Path): An empty folder.
        raw (bytes): The bytes.
        file_type (str): The type given to the step.
        table (dict[str, JsonValue] | None): The table options; None gives none.

    Returns:
        ReadError: The refusal.
    """
    init_project(root)
    (root / "data.bin").write_bytes(raw)
    options = UNITS if table is None else {**UNITS, "table": table}
    step = Read.model_validate({"path": "data.bin", "options": options, "file_type": file_type})
    with pytest.raises(ReadError) as caught:
        resolve_step_paths(step, project=open_project(root, policy=PathPolicy.STRICT)).run()
    return caught.value


@pytest.mark.parametrize("raw", [b"1,2\n2,3\n", b"", b"\x89HDF", b"x" + _hdf5()])
def test_a_file_without_the_signature_is_not_called_an_hdf5_file(
    raw: bytes, tmp_path: Path
) -> None:
    refusal = _refused(tmp_path, raw, file_type="hdf5")
    assert refusal.problem == "data.bin is not an HDF5 file: it has no HDF5 signature"
    assert refusal.next_step == "leave out file_type to have the type detected, or give another one"


@pytest.mark.parametrize("user_block", [0, 512, 1024])
@pytest.mark.parametrize(
    ("file_type", "table"),
    [("hdf5", None), ("hdf5", COMMA), ("auto", None), ("auto", COMMA), ("columns", None)],
)
def test_an_hdf5_file_is_named_as_one_with_and_without_table_options(
    user_block: int, file_type: str, table: dict[str, JsonValue] | None, tmp_path: Path
) -> None:
    refusal = _refused(tmp_path, _hdf5(user_block), file_type=file_type, table=table)
    assert refusal.problem == "data.bin is an HDF5 file (hdf5), which may hold many datasets"
    assert refusal.next_step == HDF5


def test_a_text_file_in_another_encoding_keeps_its_own_refusal(tmp_path: Path) -> None:
    refusal = _refused(tmp_path, b"1,2\n2,\xff\n", table=COMMA)
    assert refusal.problem == "line 2: the file is not UTF-8 text"
    assert refusal.next_step == "save the file as UTF-8"
