"""The KiMoPack HDF5 frame read in process: run only in the HDF5 child and by tests.

`read_kimopack_hdf5` (in `spectrafit.reading.kimopack`) opens the file with `open_hdf5` and asks its
child for the frame with a `KimopackRequest`; the child calls `_read_frame` here and answers with
a `KimopackHeader` and three raw arrays. libhdf5 never runs on the bytes in the caller's process.
Tests call `_read_frame` on synthetic files directly, as they call the private reads of
`spectrafit.reading.nexus`.

The layout is pandas' fixed format, as ``pandas/io/pytables.py`` writes it (``GenericFixed.
write_array`` and ``BlockManagerFixed.write`` and ``read``, read in pandas 3.1.1): a group per
frame with the attributes ``pandas_type="frame"``, ``ndim=2`` and ``nblocks``, and the datasets
``axis0`` (the columns: wavelengths), ``axis1`` (the index: delays), ``block0_items`` (the
columns of the block) and ``block0_values``. pandas stores every array transposed and says so in
the attribute ``transposed``: the values of a frame of ``n`` index rows and ``m`` columns are
stored as ``(n, m)`` with ``transposed=True``, and read back as ``(m, n)``. This reader honours
the attribute and refuses what it does not know (another ``pandas_type``, ``ndim`` or
``nblocks``, a multi index, a date, period or string index, a column order that differs from
``axis0``, a stored shape that does not fit the axes).

The shape of the datasets is checked against the caps before a value is read (so a small
compressed file cannot decode to a large matrix), and a link, a virtual dataset and a dataset
stored in an external file are refused, so the read never touches the file system.
"""

from typing import TYPE_CHECKING, BinaryIO, Final

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

from spectrafit.reading._files import ReadError
from spectrafit.reading.columns import TableTooLargeError, cap_refusal
from spectrafit.reading.nexus import (
    MAX_HDF5_BYTES_CEILING,
    MAX_HDF5_READ_BYTES,
    MAX_HDF5_READ_BYTES_CEILING,
    _check_read,
    _hard_child,
    _opened,
    _stored_elsewhere,
)
from spectrafit.reading.timeresolved import MatrixLimits

if TYPE_CHECKING:
    import h5py

type Frame = tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]
"""A data frame as probe axis, delays and values (delays by axis points)."""

_CELL_BYTES: Final = 8
"""Bytes of one decoded cell: float64."""

_LISTED: Final = 10
"""How many member names a refusal lists."""


class KimopackRequest(BaseModel):
    """Which frame the child reads, and its caps.

    Attributes:
        limits (MatrixLimits): The caps of the frame.
        key (str): The group of the data frame; not empty.
        transpose (bool): True if the frame has the probe axis as index and the delays as
            columns.
        max_read_bytes (int): The cap on the bytes the read of each dataset decompresses
            (default `MAX_HDF5_READ_BYTES`, at most `MAX_HDF5_READ_BYTES_CEILING`).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    limits: MatrixLimits
    key: str = Field(min_length=1)
    transpose: bool
    max_read_bytes: int = Field(default=MAX_HDF5_READ_BYTES, ge=1, le=MAX_HDF5_READ_BYTES_CEILING)


class KimopackHeader(BaseModel):
    """What the child read besides its three arrays (axis, delays, values).

    Attributes:
        delays (int): The number of delays.
        axis_points (int): The number of probe axis points.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    delays: int = Field(ge=0)
    axis_points: int = Field(ge=0)


def _members(group: "h5py.Group") -> str:
    """List the members of a group for a refusal, at most `_LISTED` of them.

    Args:
        group ('h5py.Group'): The group.

    Returns:
        str: The sorted names, comma separated, with an ellipsis if more exist.
    """
    names = sorted(str(name) for name in group)
    return ", ".join(names[:_LISTED]) + (", ..." if len(names) > _LISTED else "")


def _group(file: "h5py.File", key: str) -> "h5py.Group":
    """Take the group of the data frame, through a hard link.

    Args:
        file ('h5py.File'): The open file.
        key (str): The group's name.

    Returns:
        'h5py.Group': The group.

    Raises:
        ReadError: If the member is missing, a link, or not a group.
    """
    import h5py  # noqa: PLC0415  # optional extra, opened only after `_opened` imported it

    member = _hard_child(file, key)
    if not isinstance(member, h5py.Group):
        problem = f"the file has no data frame group {key!r}; its members: {_members(file)}"
        raise ReadError(problem, "check the key option; a link out of the file is never followed")
    return member


def _dataset(group: "h5py.Group", name: str) -> "h5py.Dataset":
    """Take a numeric dataset that is stored in this file, through a hard link.

    Args:
        group ('h5py.Group'): The frame's group.
        name (str): The dataset's name.

    Returns:
        'h5py.Dataset': The dataset; no value is read.

    Raises:
        ReadError: If the member is missing, a link, a group, virtual or stored in another file,
            or does not hold integers or floats.
    """
    import h5py  # noqa: PLC0415  # optional extra, opened only after `_opened` imported it

    member = _hard_child(group, name)
    if not isinstance(member, h5py.Dataset) or _stored_elsewhere(member):
        problem = (
            f"the frame has no dataset {name!r} stored in this file; its members: {_members(group)}"
        )
        raise ReadError(
            problem, "a link out of the file or a dataset in another file is never read"
        )
    if member.dtype.kind not in "fiu":
        problem = f"dataset {name!r} does not hold numbers (type {member.dtype.kind!r})"
        raise ReadError(problem, "only float and integer data are read")
    return member


def _check_cells(delays: int, axis_points: int, options: KimopackRequest) -> None:
    """Refuse a frame beyond a count or decoded-byte cap, before a value is read.

    The line of the axis counts as in the text layout (`MatrixLimits`): the delays plus that line
    against ``max_signals``, and against ``max_rows`` the delays plus the line, or with
    ``transpose`` the axis points plus the line.

    Args:
        delays (int): The number of delays (signals).
        axis_points (int): The number of probe axis points.
        options (KimopackRequest): The caps and the orientation.

    Raises:
        TableTooLargeError: If a count is over its cap, or the decoded matrix would take more than
            ``max_bytes`` bytes.
    """
    limits = options.limits
    rows = (axis_points if options.transpose else delays) + 1
    head = f"the frame has {delays} delays and the axis line"
    if delays + 1 > limits.max_signals:
        problem, step = cap_refusal(head, "max_signals", limits.max_signals)
        raise TableTooLargeError(problem, step)
    if rows > limits.max_rows:
        what = "axis points" if options.transpose else "delays"
        head = f"the frame has {rows - 1} {what} and the axis line"
        problem, step = cap_refusal(head, "max_rows", limits.max_rows)
        raise TableTooLargeError(problem, step)
    size = delays * axis_points * _CELL_BYTES
    if size > limits.max_bytes:
        head = f"the frame has {delays} by {axis_points} cells ({size} bytes decoded)"
        problem, step = cap_refusal(head, "max_bytes", limits.max_bytes)
        raise TableTooLargeError(problem, step)


def _attribute(node: "h5py.Group | h5py.Dataset", name: str) -> str | int | bool | None:
    """Read a scalar attribute that pandas writes, as text, integer or boolean.

    Args:
        node ('h5py.Group | h5py.Dataset'): The node.
        name (str): The attribute's name.

    Returns:
        str | int | bool | None: The value; None if the attribute is missing or not one scalar of
            these types.
    """
    if name not in node.attrs:
        return None
    value = node.attrs[name]
    if isinstance(value, bytes):
        return value.decode("ascii", errors="replace")
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    return value if isinstance(value, str) else None


_LAYOUT_STEP: Final = "only the layout pandas writes for a DataFrame of floats or integers is read"
"""The next step of every refusal of a layout that is not a plain pandas frame."""

_FRAME_NDIM: Final = 2
"""The ``ndim`` attribute of a pandas DataFrame."""


def _attribute_problem(group: "h5py.Group") -> str | None:
    """Find what in the attributes of the group is not a plain pandas frame of one block.

    Args:
        group ('h5py.Group'): The frame's group.

    Returns:
        str | None: The first finding; None if ``pandas_type`` is ``frame``, ``ndim`` is 2,
            ``nblocks`` is 1 and both axes are regular (single-level) indexes.
    """
    expected = (("pandas_type", "frame"), ("ndim", _FRAME_NDIM), ("nblocks", 1))
    expected += (("axis0_variety", "regular"), ("axis1_variety", "regular"))
    for name, value in expected:
        found = _attribute(group, name)
        if found != value or isinstance(found, bool):
            return f"attribute {name} is {found!r}, not {value!r}"
    return None


def _plain_problem(dataset: "h5py.Dataset") -> str | None:
    """Find what marks a dataset as one that pandas would convert (dates, periods, an empty array).

    Args:
        dataset ('h5py.Dataset'): One of the frame's datasets.

    Returns:
        str | None: The finding; None if it has no ``value_type``, ``index_class``, ``freq``,
            ``tz`` or ``shape`` attribute and any index ``kind`` is ``float`` or ``integer``.
    """
    for name in ("value_type", "index_class", "freq", "tz", "shape"):
        if name in dataset.attrs:
            return f"dataset {dataset.name!r} has the attribute {name}"
    kind = _attribute(dataset, "kind")
    if kind is not None and kind not in ("float", "integer"):
        return f"dataset {dataset.name!r} holds {kind!r}, not floats or integers"
    return None


def _stored_transposed(dataset: "h5py.Dataset") -> bool | None:
    """Read pandas' ``transposed`` attribute: absent is False, as in ``read_array``.

    Args:
        dataset ('h5py.Dataset'): One of the frame's datasets.

    Returns:
        bool | None: True if pandas stored the array transposed; None if the attribute is not a
            boolean.
    """
    flag = _attribute(dataset, "transposed")
    if flag is None:
        return False
    return flag if isinstance(flag, bool) else None


def _whole(dataset: "h5py.Dataset", options: KimopackRequest, memory_bytes: int) -> np.ndarray:
    """Read a whole dataset once `_check_read` has counted the chunk bytes it decompresses.

    Args:
        dataset ('h5py.Dataset'): The dataset.
        options (KimopackRequest): Holds ``max_read_bytes``.
        memory_bytes (int): The memory budget of the child process; 0 for none.

    Returns:
        np.ndarray: The values.
    """
    resolved = tuple(slice(0, size, 1) for size in dataset.shape)
    _check_read(dataset, resolved, options.max_read_bytes, memory_bytes)
    return np.asarray(dataset[()])


def _frame(group: "h5py.Group", options: KimopackRequest, memory_bytes: int = 0) -> Frame:
    """Read the axis, delays and values of a pandas fixed-layout frame.

    Every dataset read is checked first against ``options.max_read_bytes`` and
    ``memory_bytes`` by the chunk bytes it decompresses, not by its shape.

    Args:
        group ('h5py.Group'): The frame's group.
        options (KimopackRequest): Caps and orientation.
        memory_bytes (int): The memory budget of the child process; 0 for none.

    Returns:
        Frame: The probe axis, the delays and the values, delays by axis points.

    Raises:
        ReadError: If the frame is not the layout of pandas' fixed format for one numeric block
            (see the module docstring), or a dataset is not usable (`_dataset`).
    """
    names = ("axis0", "axis1", "block0_items", "block0_values")
    columns, index, items, block = (_dataset(group, name) for name in names)
    findings = (_attribute_problem(group), *map(_plain_problem, (columns, index, items, block)))
    problem = next((found for found in findings if found is not None), None)
    transposed = _stored_transposed(block)
    if problem is None and transposed is None:
        problem = f"attribute transposed of {block.name!r} is not a boolean"
    if problem is None and (columns.ndim, index.ndim, items.ndim, block.ndim) != (1, 1, 1, 2):
        problem = "the axes are not one-dimensional or the block is not two-dimensional"
    if problem is not None or transposed is None:
        problem = f"the group is not a pandas fixed-format frame of one numeric block: {problem}"
        raise ReadError(problem, _LAYOUT_STEP)
    fitting = (index.size, columns.size) if transposed else (columns.size, index.size)
    if block.shape != fitting or items.size != columns.size:
        problem = (
            f"block0_values {block.shape} (transposed={transposed}) does not fit "
            f"axis0 {columns.shape} by axis1 {index.shape}"
        )
        raise ReadError(problem, "pandas stores the values as index by columns when transposed")
    delays, axis = (columns, index) if options.transpose else (index, columns)
    _check_cells(delays.size, axis.size, options)
    if not np.array_equal(
        _whole(items, options, memory_bytes), _whole(columns, options, memory_bytes)
    ):
        problem = "the group is not a pandas fixed-format frame: block0_items is not axis0 in order"
        raise ReadError(problem, _LAYOUT_STEP)
    stored = np.asarray(_whole(block, options, memory_bytes), dtype=np.float64)
    by_columns = stored.T if transposed else stored
    return (
        np.asarray(_whole(axis, options, memory_bytes), dtype=np.float64),
        np.asarray(_whole(delays, options, memory_bytes), dtype=np.float64),
        by_columns if options.transpose else by_columns.T,
    )


def _read_frame(stream: BinaryIO, options: KimopackRequest, *, memory_bytes: int = 0) -> Frame:
    """Open the stream with h5py and read the frame of the group ``options.key``, in process.

    The caller checked the file's size against its cap before the bytes reached this process.

    Args:
        stream (BinaryIO): The file's bytes.
        options (KimopackRequest): The group, the orientation and the caps.
        memory_bytes (int): The memory budget of the child process; 0 for none.

    Returns:
        Frame: The probe axis, the delays and the values, delays by axis points. A dataset
            read that would decompress more than ``options.max_read_bytes`` raises
            `Hdf5TooLargeError`; one over ``memory_bytes`` `MemoryError`.
    """
    with _opened(stream, MAX_HDF5_BYTES_CEILING) as file:
        return _frame(_group(file, options.key), options, memory_bytes)
