"""The read unit: turn the bytes of a data file into L0 signals.

Readers take bytes and a project-relative path, never open a file, and return `RawSignal`s whose
`source` carries the content hash of those bytes. `read_columns` reads delimited text in column
or row orientation; `read_long` and `from_long` turn a long XYZ table into a rectangular
`Grid2D`, and `Grid2D.cuts` gives its rows or columns as signals. Both refuse a table beyond the
byte, row or signal cap of its `TableFormat` with `TableTooLargeError` (defaults
`MAX_TABLE_BYTES`, `MAX_TABLE_ROWS` and `MAX_TABLE_SIGNALS`, raisable up to
`MAX_TABLE_BYTES_CEILING`, `MAX_TABLE_ROWS_CEILING` and `MAX_TABLE_SIGNALS_CEILING`).
`ReadSession` computes load statistics once per file content hash, parse and reader options and
stores them as metadata. `read_kimopack_sia`, `read_kimopack_hdf5` and `read_skultrafast` read
the time-resolved files of KiMoPack (text and HDF5 project) and skultrafast, one signal per
delay, by parsing the bytes: neither package is imported. `DigitizedSignal` holds data
digitized from a figure with its provenance and a derived noise model; it is not a
stored document and never becomes a raw signal. `open_hdf5` opens an HDF5 or NeXus file in its
own child process; its handle's `data_explain` and `read_hyperslab` read the tree and
hyperslabs there (optional `hdf5` extra, no HDF4); a crash, deadline or memory breach of the
child is `Hdf5ProcessError`. `RESULT_H5_COMPRESSION` is the compression default for HDF5 result
arrays. `read_pdf_tables` extracts published parameter tables from a PDF's text layer or by OCR,
every OCR cell flagged, and `parse_quantity` splits ``1.234 ± 0.005`` or ``1.234(5)`` into value and
sigma; it needs the optional ``pdf`` extra and says so when it is missing, parses the PDF and
renders a page for OCR only in child processes and refuses past a cap with `PdfTooLargeError` or
past a deadline or child limit with `PdfProcessError`. `detect_format` names the format of a file
from its first 64 KiB, by content alone, and refuses a file that fits none or two formats equally
with `FormatNotDetectedError`. Nothing here prints.
"""

from spectrafit.reading._files import ReadError, file_hash
from spectrafit.reading.columns import (
    MAX_TABLE_BYTES,
    MAX_TABLE_BYTES_CEILING,
    MAX_TABLE_ROWS,
    MAX_TABLE_ROWS_CEILING,
    MAX_TABLE_SIGNALS,
    MAX_TABLE_SIGNALS_CEILING,
    ColumnsOptions,
    ColumnsRead,
    TableFormat,
    TableTooLargeError,
    parse_table,
    read_columns,
    source_of,
)
from spectrafit.reading.detect import DetectedFormat, FormatNotDetectedError, detect_format
from spectrafit.reading.digitized import (
    AxisCalibration,
    Calibration,
    Crop,
    DigitizedSignal,
    from_pixels,
)
from spectrafit.reading.hdf5 import Hdf5File, Hdf5Limits, Hdf5ProcessError, open_hdf5
from spectrafit.reading.kimopack import KimopackHdf5Options, read_kimopack_hdf5, read_kimopack_sia
from spectrafit.reading.long import (
    Grid2D,
    LongOptions,
    LongTable,
    NonRectangularGridError,
    from_long,
    read_long,
    to_long,
)
from spectrafit.reading.nexus import (
    ExplainOptions,
    Hdf5Attribute,
    Hdf5Explain,
    Hdf5ExtraMissingError,
    Hdf5Node,
    Hdf5TooLargeError,
    HyperslabOptions,
    Index,
    NexusSignal,
    Span,
)
from spectrafit.reading.pdf_tables import (
    MAX_CONTENT_BYTES,
    MAX_DECODED_BYTES,
    MAX_OCR_PIXELS,
    MAX_PDF_BYTES,
    MAX_PDF_CELLS,
    MAX_PDF_DOCUMENT_CELLS,
    MAX_PDF_ITEMS,
    MAX_PDF_PAGES,
    OcrEngine,
    OcrEngineMissingError,
    OcrReason,
    PdfCell,
    PdfExtraMissingError,
    PdfProcessError,
    PdfTable,
    PdfTableOptions,
    PdfTooLargeError,
    ProcessCause,
    Quantity,
    parse_quantity,
    read_pdf_tables,
)
from spectrafit.reading.result_h5 import RESULT_H5_COMPRESSION, Hdf5Compression
from spectrafit.reading.skultrafast import read_skultrafast
from spectrafit.reading.stats import LoadStatistics, Parse, ReadSession, compute_statistics
from spectrafit.reading.timeresolved import MatrixLimits, MatrixUnits, TimeResolvedOptions

__all__ = [
    "MAX_CONTENT_BYTES",
    "MAX_DECODED_BYTES",
    "MAX_OCR_PIXELS",
    "MAX_PDF_BYTES",
    "MAX_PDF_CELLS",
    "MAX_PDF_DOCUMENT_CELLS",
    "MAX_PDF_ITEMS",
    "MAX_PDF_PAGES",
    "MAX_TABLE_BYTES",
    "MAX_TABLE_BYTES_CEILING",
    "MAX_TABLE_ROWS",
    "MAX_TABLE_ROWS_CEILING",
    "MAX_TABLE_SIGNALS",
    "MAX_TABLE_SIGNALS_CEILING",
    "RESULT_H5_COMPRESSION",
    "AxisCalibration",
    "Calibration",
    "ColumnsOptions",
    "ColumnsRead",
    "Crop",
    "DetectedFormat",
    "DigitizedSignal",
    "ExplainOptions",
    "FormatNotDetectedError",
    "Grid2D",
    "Hdf5Attribute",
    "Hdf5Compression",
    "Hdf5Explain",
    "Hdf5ExtraMissingError",
    "Hdf5File",
    "Hdf5Limits",
    "Hdf5Node",
    "Hdf5ProcessError",
    "Hdf5TooLargeError",
    "HyperslabOptions",
    "Index",
    "KimopackHdf5Options",
    "LoadStatistics",
    "LongOptions",
    "LongTable",
    "MatrixLimits",
    "MatrixUnits",
    "NexusSignal",
    "NonRectangularGridError",
    "OcrEngine",
    "OcrEngineMissingError",
    "OcrReason",
    "Parse",
    "PdfCell",
    "PdfExtraMissingError",
    "PdfProcessError",
    "PdfTable",
    "PdfTableOptions",
    "PdfTooLargeError",
    "ProcessCause",
    "Quantity",
    "ReadError",
    "ReadSession",
    "Span",
    "TableFormat",
    "TableTooLargeError",
    "TimeResolvedOptions",
    "compute_statistics",
    "detect_format",
    "file_hash",
    "from_long",
    "from_pixels",
    "open_hdf5",
    "parse_quantity",
    "parse_table",
    "read_columns",
    "read_kimopack_hdf5",
    "read_kimopack_sia",
    "read_long",
    "read_pdf_tables",
    "read_skultrafast",
    "source_of",
    "to_long",
]
