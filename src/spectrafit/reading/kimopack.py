"""The KiMoPack adapters: its `.SIA` text and HDF5 project into L0 signals, no import.

KiMoPack (GPL-3) is never imported and its source was not consulted: the adapters read bytes
against the layouts below, which are this reader's assumptions from KiMoPack's public
documentation. The HDF5 reader is tested only with a synthetic frame written with h5py. A file that
deviates is a `ReadError` that says what was found, never a guess.

``read_kimopack_sia`` reads the tab-separated delay matrix KiMoPack opens and exports as text
(its ASCII export separates by tab): a first line with a corner cell and the wavelengths, then
one line per delay with the delay first. The corner is ignored whatever it holds. Delays down
and wavelengths across is the orientation of KiMoPack's data frame; ``transpose`` reads the
other. Assumed: tab as separator, decimal point (``decimal`` for a comma), no units in the file.

``read_kimopack_hdf5`` reads the data frame of a KiMoPack project file (``Save_project``).
KiMoPack keeps its frames with pandas; the fixed HDF5 layout pandas writes and what this reader
refuses are described in `spectrafit.reading._kimopack_hdf5`. Assumed: the frame of the measured
data is the group ``ds``; ``transpose`` reads a frame with the wavelengths as index. Only that
frame is read: parameters, fit results and further groups are ignored.

The HDF5 bytes are untrusted, so they are read with care: the byte cap is checked here before
anything else, then `open_hdf5` hands the bytes to its own child process, which checks the shape
of the datasets against the caps before a value is read and refuses a link, a virtual dataset and
a dataset stored in an external file. libhdf5 never runs on the bytes in the caller's process: a
crash, hang or memory breach of the child is `Hdf5ProcessError` (cause and limit named, the limits
are ``options.process``). h5py is the optional ``hdf5`` extra, imported only in the child;
without it `Hdf5ExtraMissingError`.
"""

from pydantic import BaseModel, ConfigDict, Field

from spectrafit.reading._kimopack_hdf5 import KimopackRequest
from spectrafit.reading.columns import ColumnsRead, check_table_size
from spectrafit.reading.hdf5 import Hdf5Limits, open_hdf5
from spectrafit.reading.nexus import MAX_HDF5_READ_BYTES, MAX_HDF5_READ_BYTES_CEILING
from spectrafit.reading.timeresolved import (
    MatrixLimits,
    MatrixUnits,
    TimeResolvedOptions,
    matrix_signals,
    read_delay_matrix,
)


class KimopackHdf5Options(BaseModel):
    """How a KiMoPack HDF5 project is read.

    Attributes:
        units (MatrixUnits): Units of the axis, delays and values.
        limits (MatrixLimits): The caps.
        key (str): The group of the data frame, ``"ds"`` for the measured data; not empty.
        transpose (bool): True if the frame has the probe axis as index and the delays as
            columns.
        process (Hdf5Limits): The limits of the child process that reads the file (deadline,
            memory, start budget, file size).
        max_read_bytes (int): The cap on the bytes the read of each dataset decompresses
            (default `MAX_HDF5_READ_BYTES`, at most `MAX_HDF5_READ_BYTES_CEILING`).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    units: MatrixUnits
    limits: MatrixLimits = MatrixLimits()
    key: str = Field(default="ds", min_length=1)
    transpose: bool = False
    process: Hdf5Limits = Hdf5Limits()
    max_read_bytes: int = Field(default=MAX_HDF5_READ_BYTES, ge=1, le=MAX_HDF5_READ_BYTES_CEILING)


def read_kimopack_sia(raw: bytes, *, path: str, options: TimeResolvedOptions) -> ColumnsRead:
    """Read a KiMoPack ``.SIA`` text matrix as one signal per delay.

    A file beyond a cap of ``options.limits`` is a `TableTooLargeError`. A file that is not UTF-8
    text of finite decimal numbers in rows of one length, has no delay or fewer than two
    wavelengths, or has a path that is not portable is a `ReadError`.

    Args:
        raw (bytes): The file's bytes.
        path (str): The project-relative path recorded as the signals' source.
        options (TimeResolvedOptions): Units, caps, orientation, decimal mark and header lines.
            Cells are separated by tabs.

    Returns:
        ColumnsRead: One signal per delay, in file order, with the wavelengths as axis and the
            delay as a `Condition`; all share one `SourceFile`.
    """
    return read_delay_matrix(raw, path=path, options=options, delimiter="\t")


def read_kimopack_hdf5(raw: bytes, *, path: str, options: KimopackHdf5Options) -> ColumnsRead:
    """Read the data frame of a KiMoPack HDF5 project as one signal per delay, in a child process.

    A file or frame beyond a cap of ``options.limits`` is a `TableTooLargeError`; the byte cap is
    checked before a child is started and the decoded size before a value is read. Without h5py
    this is a `Hdf5ExtraMissingError`. Bytes that are not HDF5, are HDF4 or damaged, a missing
    group, a link out of the file, a group that is not the pandas fixed layout of one numeric block,
    a dataset stored in another file, a value that is not finite and a path that is
    not portable are a `ReadError`. A child that crashes, passes its deadline or memory limit of
    ``options.process`` is `Hdf5ProcessError`; the child is killed and nothing is returned.

    Args:
        raw (bytes): The file's bytes.
        path (str): The project-relative path recorded as the signals' source.
        options (KimopackHdf5Options): Units, caps, the group of the frame, its orientation and
            the limits of the child.

    Returns:
        ColumnsRead: One signal per delay, in index order, with the wavelengths as axis and the
            delay as a `Condition`; all share one `SourceFile`, whose hash `open_hdf5` computed.
    """
    check_table_size(raw, options.limits.table(delimiter="\t"))
    request = KimopackRequest(
        limits=options.limits,
        key=options.key,
        transpose=options.transpose,
        max_read_bytes=options.max_read_bytes,
    )
    with open_hdf5(raw, path=path, limits=options.process) as file:
        axis, delays, values = file._read_kimopack(request)  # noqa: SLF001  # the read runs in the child
        source = file.source
    return matrix_signals(axis, delays, values, source=source, units=options.units)
