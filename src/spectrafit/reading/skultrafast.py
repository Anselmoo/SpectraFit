"""The skultrafast adapter: its text matrix into L0 signals, no import of the package.

skultrafast keeps a transient-absorption data set as a matrix of delays by probe values. The
adapter reads the text form of that matrix, which skultrafast writes with ``numpy.savetxt``
(blank-separated cells, ``%.18e`` numbers): the first line holds a corner cell and the probe axis
(wavelength, wavenumber or energy), each further line one delay followed by the values at that
delay. The corner (``0`` in the files skultrafast writes) is ignored. Nothing of the package is
imported: the layout below is what this reader assumes from skultrafast's public documentation,
so a file that deviates is a `ReadError`, never a guess.

Assumed and not checked against the package: the corner cell, the first line as axis and the
first column as delays; skultrafast's ``.npz`` and pickle forms are not read, because a pickle
is code. The units are not in the file: the caller states them in `TimeResolvedOptions`
(skultrafast keeps the axis in nm, cm-1 or eV and the delays in ps by default). The caps of
`MatrixLimits` apply.
"""

from spectrafit.reading.columns import ColumnsRead
from spectrafit.reading.timeresolved import TimeResolvedOptions, read_delay_matrix


def read_skultrafast(raw: bytes, *, path: str, options: TimeResolvedOptions) -> ColumnsRead:
    """Read a skultrafast text matrix as one signal per delay.

    A file beyond a cap of ``options.limits`` is a `TableTooLargeError`. A file that is not UTF-8
    text of finite decimal numbers in rows of one length, has no delay or fewer than two axis
    points, or has a path that is not portable is a `ReadError`.

    Args:
        raw (bytes): The file's bytes.
        path (str): The project-relative path recorded as the signals' source.
        options (TimeResolvedOptions): Units, caps and, for a file with the delays across,
            ``transpose``. Cells are separated by blanks.

    Returns:
        ColumnsRead: One signal per delay, in file order, with the probe axis as its axis and
            the delay as a `Condition`; all share one `SourceFile`.
    """
    return read_delay_matrix(raw, path=path, options=options, delimiter="whitespace")
