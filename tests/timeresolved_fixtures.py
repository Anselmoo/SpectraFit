"""Delay matrices as KiMoPack and skultrafast file bytes, and HDF5 frames, for the read tests."""

import io
from typing import Literal

import h5py
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict

from spectrafit.reading.timeresolved import MatrixUnits

UNITS = MatrixUnits(axis_unit="nm", delay_unit="ps", value_unit="mOD")
"""The units every test of the time-resolved readers states."""

AXIS = np.array([400.0, 410.5, 421.25, 433.0])
"""A probe axis of four wavelengths."""

DELAYS = np.array([-1.0, 0.0, 0.5, 10.0, 250.0])
"""Five delays."""

VALUES = np.array(
    [
        [0.001 * (row + 1) * (column + 1) - 0.0003 * column for column in range(4)]
        for row in range(5)
    ]
)
"""A delays-by-axis matrix of distinct, exactly representable-by-repr numbers."""


class Style(BaseModel):
    """How a delay matrix is written as text.

    Attributes:
        corner (str): The first cell of the first line.
        separator (str): What separates the cells.
        decimal (str): The decimal mark.
        newline (str): The line end.
        head (str): Text before the matrix, lines included.
        transpose (bool): Write the delays across and the axis down.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    corner: str = "0"
    separator: str = "\t"
    decimal: str = "."
    newline: str = "\n"
    head: str = ""
    transpose: bool = False


def matrix_text(
    axis: npt.NDArray[np.float64],
    delays: npt.NDArray[np.float64],
    values: npt.NDArray[np.float64],
    style: Style | None = None,
) -> bytes:
    """Write a delay matrix as text with ``repr`` precision.

    Returns:
        bytes: UTF-8 text: ``style.head``, the first line (corner, axis), one line per delay; with
            ``style.transpose`` the delays run across and the axis down.
    """
    style = style or Style()
    rows = [[style.corner, *(repr(float(a)) for a in axis)]]
    rows += [
        [repr(float(d)), *(repr(float(v)) for v in row)]
        for d, row in zip(delays.tolist(), values.tolist(), strict=True)
    ]
    if style.transpose:
        rows = [list(column) for column in zip(*rows, strict=True)]
    lines = [style.separator.join(cell.replace(".", style.decimal) for cell in row) for row in rows]
    return (style.head + style.newline.join(lines) + style.newline).encode()


def hdf5_frame(
    columns: npt.ArrayLike,
    index: npt.ArrayLike,
    values: npt.NDArray[np.generic],
    *,
    key: str = "ds",
    stored: Literal["pandas", "packed", "untransposed"] = "pandas",
) -> bytes:
    """Write one pandas fixed-format DataFrame as an in-memory HDF5 file, as pandas lays it out.

    The layout follows ``pandas/io/pytables.py`` (pandas 3.1.1), not this package's reader:
    ``BlockManagerFixed.write`` (lines 4194-4213) sets the group attributes ``ndim`` and
    ``nblocks`` and writes ``axis0`` (the columns) and ``axis1`` (the index) with
    ``write_index`` (3736-3774: attributes ``axis0_variety``, ``kind``, ``name``), then
    ``block0_values`` and ``block0_items``; ``set_object_info`` (3461) sets ``pandas_type`` and
    ``Fixed.set_attrs`` (3659) ``encoding`` and ``errors``. ``write_array`` (3922-4050) transposes
    every array (``value = value.T``, 3939-3943) and records ``transposed`` (4050): the block of a
    frame is ``(columns, index)`` in memory, so the stored values are ``(index, columns)``, the
    frame as a person reads it. Strings are fixed-length ASCII as PyTables writes them, the flag
    is a boolean.

    Args:
        columns (npt.ArrayLike): ``axis0``, the column labels (float or integer).
        index (npt.ArrayLike): ``axis1``, the index labels (float or integer).
        values (npt.NDArray[np.generic]): ``DataFrame.values``: one row per index label, one
            column per column label.
        key (str): The group name.
        stored (Literal['pandas', 'packed', 'untransposed']): ``pandas``: the values as pandas
            stores them; ``packed``: the same, gzip-compressed; ``untransposed``: the values as
            ``(columns, index)`` with ``transposed=False``, the case ``read_array`` (3681) reads
            without a transpose.

    Returns:
        bytes: The bytes of the HDF5 file.
    """
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        group = file.create_group(key)
        for name, text in (("pandas_type", "frame"), ("encoding", "UTF-8"), ("errors", "strict")):
            group.attrs[name] = np.bytes_(text)
        group.attrs["ndim"] = np.int64(2)
        group.attrs["nblocks"] = np.int64(1)
        for name, labels in (("axis0", columns), ("axis1", index)):
            group.attrs[f"{name}_variety"] = np.bytes_("regular")
            _pandas_array(group, name, np.asarray(labels), transposed=True)
        _pandas_array(group, "block0_items", np.asarray(columns), transposed=True)
        flipped = stored == "untransposed"
        _pandas_array(
            group,
            "block0_values",
            values.T if flipped else values,
            transposed=not flipped,
            packed=stored == "packed",
        )
    return buffer.getvalue()


def _pandas_array(
    group: h5py.Group,
    name: str,
    data: npt.NDArray[np.generic],
    *,
    transposed: bool,
    packed: bool = False,
) -> None:
    """Write one array as pandas' ``write_array`` and ``write_index`` leave it.

    Args:
        group (h5py.Group): The frame's group.
        name (str): The dataset's name.
        data (npt.NDArray[np.generic]): The array as stored.
        transposed (bool): The ``transposed`` attribute.
        packed (bool): Store gzip-compressed.
    """
    dataset = group.create_dataset(name, data=data, compression="gzip" if packed else None)
    if data.ndim == 1:
        dataset.attrs["kind"] = np.bytes_("integer" if data.dtype.kind in "iu" else "float")
        dataset.attrs["name"] = np.bytes_("")
    dataset.attrs["transposed"] = np.bool_(transposed)
