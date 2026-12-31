r"""Published parameter tables from PDFs: text layer, flagged when it is OCR.

`read_pdf_tables` takes the bytes of a PDF and returns one `PdfTable` per page that holds a
table, built from the characters of the page's text layer (pdfminer.six, the parser of the
``pdf`` extra):

- pieces are grouped into lines by vertical position; a piece smaller than the line's median
  size and raised above its baseline is a superscript footnote mark;
- a line is cut into phrases where the horizontal gap exceeds one em (`_CELL_GAP_EM`);
- the table is the run of lines from the first to the last line with at least two phrases;
  single-phrase lines before and after it (a caption, a note) are not part of it;
- columns are the merged horizontal extents of the phrases of the multi-phrase lines, and each
  phrase goes to the column it overlaps most.

Every cell keeps its visible text and `parse_quantity` splits it into value, sigma, unit and
footnote marks: ``1.234 ± 0.005`` and ``1.234(5)`` both give value 1.234 and sigma 0.005.

A page without a text layer, or a scan (images over `SCAN_COVER` of its CropBox) whose text
layer holds no table (a stamped scan), is rendered by PDFium in a child process
(`spectrafit.reading._pdf_render`) and read by the tesseract OCR engine (English data,
``-l eng``), the image through standard input and under a timeout. Every OCR cell has method
``"ocr"`` and a typed `OcrReason` and is flagged: the engine's confidence (the smallest
word confidence of the cell, 0 for an empty cell) only ranks cells for review. The engine's
name, version and language data are recorded on the table as an `OcrEngine`. A text-layer cell
whose box intersects any image, or one with a glyph drawn not visibly (render mode 3 or 7,
white, alpha 0, outside the CropBox), is OCR made by someone else and flagged the same way, one cell
at a time, without a confidence. Without tesseract a page that needs OCR is an
`OcrEngineMissingError`.

The bytes may be untrusted. The byte cap is checked before the parser sees them. The parser
never runs in the caller: the text layer is read in a child process
(`spectrafit.reading._pdf_text`) with its own start budget, deadline, CPU and memory
limits, and inside it decoded streams, decode parameters, content runs, inline images, form
nesting, layout items, pages and the wall-clock deadline bound the parser while it works (see
`spectrafit.reading._pdf_guard`); the tables of the text layer are built in that child too, so the
caller holds neither its glyphs nor their lines and phrases, only tables and a few numbers per
page; the cell cap is checked before cells are built, and the child counts
the cells of the tables it builds across the document, so the caller never receives more than
``max_document_cells`` of them; the render child has the same kind of limits, and an OCR run ends at
the read's deadline. A cap is a `PdfTooLargeError`, a passed deadline or child limit a
`PdfProcessError`; bytes the parser cannot read are a `ReadError`, never another exception. No text
of a child or of a third-party library reaches a message: a child's refusal crosses as a kind and
numbers, and the caller writes the text. pdfminer's log records get a null handler, so the reader
never writes to stderr.

The ``pdf`` extra is optional: ``import spectrafit`` works without it, and the
reader refuses with `PdfExtraMissingError`, which says what to install.
"""

import bisect
import hashlib
import logging
import math
import re
import shutil
import statistics
import subprocess
import time
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, NoReturn, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectrafit.errors import SpectraFitError
from spectrafit.reading._files import ReadError

if TYPE_CHECKING:
    from spectrafit.reading._pdf_text import PageTable

logging.getLogger("pdfminer").addHandler(logging.NullHandler())

MAX_PDF_BYTES: Final = 64 * 2**20
"""Default byte cap: 64 MiB, above a typical article with its supplement."""

MAX_PDF_BYTES_CEILING: Final = 256 * 2**20
"""Largest byte cap options may set: 256 MiB."""

MAX_PDF_PAGES: Final = 200
"""Default page cap."""

MAX_PDF_PAGES_CEILING: Final = 5000
"""Largest page cap options may set."""

MAX_PDF_CELLS: Final = 10_000
"""Default cap on the cells of one table (rows times columns)."""

MAX_PDF_CELLS_CEILING: Final = 1_000_000
"""Largest cell cap options may set."""

MAX_PDF_DOCUMENT_CELLS: Final = 100_000
"""Default cap on the cells of all text-layer tables of a document together: each cell raises the
caller's peak by about 1.1 KiB (15 pages of 10 000 cells added 168 MiB), so about 110 MiB; a real
supplementary table holds far fewer."""

MAX_PDF_DOCUMENT_CELLS_CEILING: Final = MAX_PDF_CELLS_CEILING
"""Largest document cell cap options may set: the per-table ceiling, so one table at that
ceiling still fits; about 1.1 GiB in the caller."""

MAX_PDF_ITEMS: Final = 100_000
"""Default cap on the glyphs, paths and images of one page; a dense page of text has about
5 000 glyphs. pdfminer builds 200 000 rectangles in about 10 s and 380 MiB (macOS arm64)."""

MAX_PDF_ITEMS_CEILING: Final = 5_000_000
"""Largest layout-item cap options may set."""

MAX_CONTENT_BYTES: Final = 8 * 2**20
"""Default cap on the content-stream bytes the pages of a document run, forms each time they
run: 8 MiB, about 20 s of pdfminer's slowest operators (0.3 to 0.9 MB/s measured on macOS
arm64); a text page runs some 10 to 50 KiB."""

MAX_CONTENT_BYTES_CEILING: Final = 1024 * 2**20
"""Largest content-bytes cap options may set: 1 GiB."""

MAX_INLINE_BYTES: Final = 2**20
"""Default cap on the data of one inline image: 1 MiB; inline images are meant to be small."""

MAX_INLINE_CEILING: Final = 64 * 2**20
"""Largest inline-image cap options may set."""

PDF_DEADLINE_S: Final = 120.0  # chosen, not measured (as for the HDF5 child)
"""Default wall-clock deadline of one read: the text layer and every page render."""

PDF_DEADLINE_CEILING_S: Final = 3600.0
"""Largest deadline options may set."""

PDF_RENDER_S: Final = 30.0  # chosen, not measured
"""Default wall-clock deadline of one page render; a page at 300 dpi renders in well under 2 s
(macOS arm64), a form DAG in an annotation took 98 s before this bound."""

PDF_START_S: Final = 30.0  # chosen, not measured
"""Default start budget of the render child: it imports its renderer and reports ready."""

PDF_RENDER_MEMORY: Final = 2**30  # chosen, not measured
"""Default memory of the render child above its ready footprint and the file: 1 GiB, above a
page at the default pixel cap (60 million pixels, 4 bytes each, plus its RGB copy)."""

PDF_RENDER_MEMORY_CEILING: Final = 16 * 2**30
"""Largest render memory options may set."""

PDF_TEXT_MEMORY: Final = 2**30  # chosen, not measured
"""Default memory of the text child above its ready footprint and the file: 1 GiB, about four
times what pdfminer needs for the default decoded-bytes cap of 256 MiB of plain streams."""

PDF_TEXT_MEMORY_CEILING: Final = 16 * 2**30
"""Largest text memory options may set."""

SCAN_COVER: Final = 0.5  # chosen: it decides only whether OCR also runs, never a flag
"""A page whose images cover at least this share of its CropBox is a scan: when its text layer
holds no table, OCR reads the page (a stamped or watermarked scan)."""

MAX_OCR_PIXELS: Final = 60_000_000
"""Default cap on the pixels of a rendered page or an image; A3 at 300 dpi has 17.4 million."""

MAX_OCR_PIXELS_CEILING: Final = 400_000_000
"""Largest pixel cap options may set."""

OCR_RESOLUTION: Final = 300
"""Default rendering resolution for OCR in dots per inch."""

OCR_LANGUAGE: Final = "eng"
"""The tesseract language data the reader asks for."""

_OCR_DATA_FILE: Final = "eng.traineddata"
"""The file of `OCR_LANGUAGE` in tesseract's data folder."""

MAX_DECODED_BYTES: Final = 256 * 2**20
"""Default cap on the decoded stream bytes of a document, and on the content bytes one page runs."""

MAX_DECODED_BYTES_CEILING: Final = 4 * 2**30
"""Largest decoded-bytes cap options may set: 4 GiB."""

_CELL_GAP_EM: Final = 1.0
"""A horizontal gap wider than this many ems ends a phrase."""

_MARK_SIZE: Final = 0.85
"""A piece smaller than this fraction of its line's size may be a superscript mark."""

_MARK_RISE: Final = 0.15
"""A mark's bottom lies at least this fraction of the line size above the line's baseline."""

_TSV_FIELDS: Final = 12
"""Columns of a row of tesseract's TSV output."""

_SPACE_GAP_EM: Final = 0.2
"""Between two characters without a space glyph, a gap wider than this many ems is a space."""

_MARK_SYMBOLS: Final = "*\u2020\u2021\u00a7\u00b6"
"""Full-size footnote symbols: asterisk, dagger, double dagger, section and pilcrow."""

_NUMBER: Final = r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"

_QUANTITY: Final = re.compile(
    rf"(?P<value>[+-]?{_NUMBER})"
    rf"(?:\((?P<paren>\d+(?:\.\d+)?)\)|\s*\u00b1\s*(?P<pm>{_NUMBER}))?"
    rf"(?:\s*(?P<unit>[^\d\s.,()\u00b1+\-{_MARK_SYMBOLS}][^{_MARK_SYMBOLS}]*?))?"
    rf"\s*(?P<marks>[{_MARK_SYMBOLS}]*)",
)
"""A number, an optional sigma in parentheses or after ``±``, an optional unit and marks."""

type Method = Literal["text", "ocr"]
"""How a cell was read: from a visible text layer, or by OCR."""

type OcrReason = Literal["ocr_engine", "invisible_text_layer", "text_over_image"]
"""Why a cell counts as OCR: our engine read it, or its text is someone else's OCR, drawn not
visibly or laid over an image."""

type ProcessCause = Literal["start", "deadline", "cpu", "memory", "crash", "protocol"]
"""Why a bounded run of a read stopped."""

_REASON_RANK: Final = {"ocr_engine": 0, "invisible_text_layer": 1, "text_over_image": 2}


class PdfExtraMissingError(SpectraFitError, ImportError):
    """The optional ``pdf`` extra (pdfplumber) is not installed, so PDF tables cannot be read."""


class OcrEngineMissingError(SpectraFitError, RuntimeError):
    """A page needs OCR and the tesseract program is not on the PATH."""


class PdfProcessError(SpectraFitError, RuntimeError):
    """A read passed its deadline or memory, or its render child a limit, a crash or protocol.

    The render child follows the pattern of the HDF5 child. A sibling of `ReadError`, as
    `PdfTooLargeError` is.

    Attributes:
        cause (ProcessCause): Why the run stopped; the message names the limit.
    """

    def __init__(self, cause: ProcessCause, problem: str, next_step: str) -> None:
        """Store the cause beside the problem and the next step.

        Args:
            cause (ProcessCause): Why the run stopped.
            problem (str): What happened, naming the limit.
            next_step (str): What the reader can do.
        """
        super().__init__(problem, next_step)
        self.args = (cause, problem, next_step)
        self.cause: ProcessCause = cause


class PdfTooLargeError(SpectraFitError, ValueError):
    """A PDF exceeds the byte, page, cell or pixel cap of its `PdfTableOptions`.

    A sibling of `ReadError`, one level below `SpectraFitError`. The message names the
    actual size and the cap; the next step names the option and its ceiling.
    """


class PdfTableOptions(BaseModel):
    """Caps of `read_pdf_tables`.

    Attributes:
        max_bytes (int): Largest accepted file size in bytes, 1 to `MAX_PDF_BYTES_CEILING`.
        max_pages (int): Largest accepted number of pages, 1 to `MAX_PDF_PAGES_CEILING`.
        max_cells (int): Largest accepted number of cells of one table, 1 to
            `MAX_PDF_CELLS_CEILING`.
        max_document_cells (int): Largest accepted number of cells of all text-layer tables of
            the document together, counted in the text child page by page, 1 to
            `MAX_PDF_DOCUMENT_CELLS_CEILING`.
        max_items (int): Largest number of glyphs, paths and images one page may draw, 1 to
            `MAX_PDF_ITEMS_CEILING`.
        max_decoded_bytes (int): Largest number of bytes the document's streams may decode to,
            1 to `MAX_DECODED_BYTES_CEILING`.
        max_content_bytes (int): Largest number of content-stream bytes the document's pages
            may run, forms each time they run, 1 to `MAX_CONTENT_BYTES_CEILING`.
        max_inline_bytes (int): Largest data of one inline image, 1 to `MAX_INLINE_CEILING`.
        max_pixels (int): Largest number of pixels of a page rendered for OCR or of an image in
            a document that needs OCR, 1 to `MAX_OCR_PIXELS_CEILING`.
        resolution (int): Rendering resolution for OCR in dots per inch, 72 to 600.
        ocr_timeout (float): Seconds one OCR run may take, more than 0 and at most 600; a run
            also ends at the read's deadline.
        deadline_s (float): Wall-clock seconds the text layer, the page renders and the OCR
            runs may take together, more than 0 and at most `PDF_DEADLINE_CEILING_S`.
        render_deadline_s (float): Wall-clock seconds one page render may take, inside
            ``deadline_s``, more than 0 and at most 600.
        start_s (float): Seconds the text or render child may take to start, more than 0 and
            at most 120.
        render_memory_bytes (int): Memory of the render child above its ready footprint and the
            file, 1 MiB to `PDF_RENDER_MEMORY_CEILING`.
        text_memory_bytes (int): Memory of the text child above its ready footprint and the
            file, 1 MiB to `PDF_TEXT_MEMORY_CEILING`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_bytes: int = Field(default=MAX_PDF_BYTES, ge=1, le=MAX_PDF_BYTES_CEILING)
    max_pages: int = Field(default=MAX_PDF_PAGES, ge=1, le=MAX_PDF_PAGES_CEILING)
    max_cells: int = Field(default=MAX_PDF_CELLS, ge=1, le=MAX_PDF_CELLS_CEILING)
    max_document_cells: int = Field(
        default=MAX_PDF_DOCUMENT_CELLS, ge=1, le=MAX_PDF_DOCUMENT_CELLS_CEILING
    )
    max_items: int = Field(default=MAX_PDF_ITEMS, ge=1, le=MAX_PDF_ITEMS_CEILING)
    max_decoded_bytes: int = Field(default=MAX_DECODED_BYTES, ge=1, le=MAX_DECODED_BYTES_CEILING)
    max_content_bytes: int = Field(default=MAX_CONTENT_BYTES, ge=1, le=MAX_CONTENT_BYTES_CEILING)
    max_inline_bytes: int = Field(default=MAX_INLINE_BYTES, ge=1, le=MAX_INLINE_CEILING)
    max_pixels: int = Field(default=MAX_OCR_PIXELS, ge=1, le=MAX_OCR_PIXELS_CEILING)
    resolution: int = Field(default=OCR_RESOLUTION, ge=72, le=600)
    ocr_timeout: float = Field(default=120.0, gt=0, le=600)
    deadline_s: float = Field(default=PDF_DEADLINE_S, gt=0, le=PDF_DEADLINE_CEILING_S)
    render_deadline_s: float = Field(default=PDF_RENDER_S, gt=0, le=600)
    start_s: float = Field(default=PDF_START_S, gt=0, le=120)
    render_memory_bytes: int = Field(
        default=PDF_RENDER_MEMORY, ge=2**20, le=PDF_RENDER_MEMORY_CEILING
    )
    text_memory_bytes: int = Field(default=PDF_TEXT_MEMORY, ge=2**20, le=PDF_TEXT_MEMORY_CEILING)


class OcrEngine(BaseModel):
    """The OCR engine that read a table, recorded with it.

    Attributes:
        name (str): The program, ``"tesseract"``.
        version (str): Its version as it reports it, e.g. ``"5.5.4"``.
        language (str): The language data asked for, `OCR_LANGUAGE`.
        data_sha256 (str | None): SHA-256 of that language's ``.traineddata`` file; None if
            the engine does not name a readable file.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    version: str
    language: str
    data_sha256: str | None


class Quantity(BaseModel):
    """A cell's text split into its number, uncertainty, unit and footnote symbols.

    Attributes:
        value (float | None): The number; None when the text is not a quantity.
        sigma (float | None): The standard uncertainty; None when the text gives none.
        unit (str): The unit written after the number, empty if none.
        footnotes (tuple[str, ...]): Full-size footnote symbols at the end of the text.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: float | None = None
    sigma: float | None = None
    unit: str = ""
    footnotes: tuple[str, ...] = ()


class PdfCell(BaseModel):
    """One cell of an extracted table.

    A cell from OCR has method ``"ocr"`` and a reason, and is flagged; its confidence only ranks
    flagged cells for review and never clears the flag.

    Attributes:
        row (int): 0-based row, the header row included.
        column (int): 0-based column.
        text (str): The visible text without superscript marks; a label also without its
            trailing footnote symbols; empty for an empty cell.
        value (float | None): The number of the text, see `parse_quantity`.
        sigma (float | None): Its standard uncertainty.
        unit (str): The unit written in the cell, empty if none.
        footnotes (tuple[str, ...]): Footnote marks: superscripts, then full-size symbols.
        method (Method): ``"text"`` or ``"ocr"``.
        reason (OcrReason | None): Why the cell counts as OCR; None for method ``"text"``.
        confidence (float | None): The OCR engine's 0-1 confidence, 0 for an empty cell; None
            when no engine read the cell.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    row: int = Field(ge=0)
    column: int = Field(ge=0)
    text: str
    value: float | None = None
    sigma: float | None = None
    unit: str = ""
    footnotes: tuple[str, ...] = ()
    method: Method = "text"
    reason: OcrReason | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def _ocr_has_a_reason(self) -> Self:
        """Require a reason exactly for OCR cells.

        Returns:
            Self: The cell.

        Raises:
            ValueError: If method and reason disagree.
        """
        if (self.method == "ocr") != (self.reason is not None):
            msg = "an OCR cell needs a reason and a text cell has none"
            raise ValueError(msg)
        return self

    @property
    def flagged(self) -> bool:
        """True for every OCR cell: a person should check it against the page."""
        return self.method == "ocr"


class PdfTable(BaseModel):
    """The table of one page.

    Cells are flagged one by one: a table read from a text layer may hold flagged
    cells beside plain ones. The table's method is ``"ocr"`` exactly when at least one cell is.

    Attributes:
        page (int): 1-based page number.
        method (Method): ``"ocr"`` if any cell is flagged, else ``"text"``.
        reason (OcrReason | None): The first reason among the flagged cells, in the order
            ``ocr_engine``, ``invisible_text_layer``, ``text_over_image``; None for ``"text"``.
        n_rows (int): Number of rows, the header row included.
        n_columns (int): Number of columns.
        cells (tuple[PdfCell, ...]): All ``n_rows * n_columns`` cells, row by row.
        engine (OcrEngine | None): The engine for reason ``"ocr_engine"``, else None.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    page: int = Field(ge=1)
    method: Method
    reason: OcrReason | None
    n_rows: int = Field(ge=1)
    n_columns: int = Field(ge=1)
    cells: tuple[PdfCell, ...]
    engine: OcrEngine | None = None

    @model_validator(mode="after")
    def _method_from_cells(self) -> Self:
        """Require the method and reason the cells give.

        Returns:
            Self: The table.

        Raises:
            ValueError: If the method or reason disagrees with the cells.
        """
        reasons = sorted(
            (c.reason for c in self.cells if c.reason is not None), key=_REASON_RANK.__getitem__
        )
        if self.reason != (reasons[0] if reasons else None):
            msg = "a table's reason is the first reason of its flagged cells"
            raise ValueError(msg)
        if (self.method == "ocr") != bool(reasons):
            msg = "a table's method is ocr exactly when a cell is flagged"
            raise ValueError(msg)
        return self

    def cell(self, row: int, column: int) -> PdfCell:
        """Return the cell at a row and column.

        Args:
            row (int): 0-based row.
            column (int): 0-based column.

        Returns:
            PdfCell: The cell.
        """
        return self.cells[row * self.n_columns + column]


class _Piece(BaseModel):
    """A positioned piece of text: one character of the text layer or one OCR word.

    Coordinates are PDF points from the top left, ``top`` growing downwards; one that overflows
    is infinite, and JSON keeps it so (the text layer crosses from its child as JSON).

    Attributes:
        text (str): The text.
        x0 (float): Left edge.
        x1 (float): Right edge.
        top (float): Top edge.
        bottom (float): Bottom edge.
        size (float): Font size for a character; for an OCR word the height of its OCR line,
            which spans ascenders and descenders like an em.
        confidence (float): OCR confidence 0-1; 1 for a character.
        hidden (bool): A character drawn not visibly (render mode 3 or 7, white, alpha 0, or
            outside the CropBox).
    """

    model_config = ConfigDict(frozen=True, extra="forbid", ser_json_inf_nan="constants")

    text: str
    x0: float
    x1: float
    top: float
    bottom: float
    size: float
    confidence: float = 1.0
    hidden: bool = False


class _Phrase(BaseModel):
    """Pieces of one line that belong together: a cell candidate.

    Attributes:
        text (str): The text of the pieces that are not marks.
        marks (tuple[str, ...]): Superscript footnote marks.
        x0 (float): Left edge.
        x1 (float): Right edge.
        top (float): Top edge.
        bottom (float): Bottom edge.
        confidence (float): Smallest piece confidence.
        hidden (bool): A piece of it was drawn not visibly.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    marks: tuple[str, ...]
    x0: float
    x1: float
    top: float
    bottom: float
    confidence: float
    hidden: bool


def _sigma(match: re.Match[str], value: Decimal) -> Decimal | None:
    """Return the sigma of a matched quantity.

    Digits in parentheses count in the last decimal places of the value, unless they hold a
    decimal point (``57.4(1.9)`` has sigma 1.9).

    Args:
        match (re.Match[str]): A match of `_QUANTITY`.
        value (Decimal): The matched value.

    Returns:
        Decimal | None: The sigma, or None if the text gives none.
    """
    if match["pm"] is not None:
        return Decimal(match["pm"])
    if match["paren"] is None:
        return None
    paren = Decimal(match["paren"])
    places = value.as_tuple().exponent
    if "." in match["paren"] or not isinstance(places, int):
        return paren
    return paren.scaleb(places)


def parse_quantity(text: str) -> Quantity:
    """Split a cell text into value, sigma, unit and full-size footnote symbols.

    ``1.234 ± 0.005`` and ``1.234(5)`` both give value 1.234 and sigma 0.005. ``+/-`` reads as
    ``±``, the minus sign U+2212 as ``-``. A text that does not start with a number is no
    quantity and keeps only its trailing footnote symbols.

    Args:
        text (str): The cell text without superscript marks.

    Returns:
        Quantity: The parts; value None when the text is not a quantity.

    Examples:
        >>> parse_quantity("1.234(5)")
        Quantity(value=1.234, sigma=0.005, unit='', footnotes=())
        >>> parse_quantity("7112.3 +/- 0.2 eV*")
        Quantity(value=7112.3, sigma=0.2, unit='eV', footnotes=('*',))
    """
    normal = text.replace("\u2212", "-").replace("+/-", "\u00b1").strip()
    match = _QUANTITY.fullmatch(normal)
    if match is None:
        stripped = normal.rstrip(_MARK_SYMBOLS)
        return Quantity(footnotes=tuple(normal[len(stripped) :]))
    value = Decimal(match["value"])
    sigma = _sigma(match, value)
    return Quantity(
        value=float(value),
        sigma=None if sigma is None else float(sigma),
        unit=(match["unit"] or "").strip(),
        footnotes=tuple(match["marks"]),
    )


def _lines(pieces: list[_Piece]) -> list[list[_Piece]]:
    """Group pieces into lines, top to bottom, each sorted left to right.

    Large pieces found lines first; a piece joins the oldest line whose founding piece spans its
    vertical centre, so a raised superscript joins the line it belongs to. The founders are kept
    sorted by top, and only those whose top lies within one founder height above the centre are
    tested, so a page of many characters costs about ``n log n``, not ``n`` times the lines.

    Args:
        pieces (list[_Piece]): All pieces of a page.

    Returns:
        list[list[_Piece]]: The lines.
    """
    tops: list[float] = []
    founders: list[tuple[_Piece, int]] = []
    lines: list[list[_Piece]] = []
    tallest = max(p.bottom - p.top for p in pieces)
    for piece in sorted(pieces, key=lambda p: (-p.size, p.top, p.x0)):
        centre = (piece.top + piece.bottom) / 2
        end = bisect.bisect_right(tops, centre)
        start = bisect.bisect_left(tops, centre - tallest)
        spans = [i for f, i in founders[start:end] if centre <= f.bottom]
        if spans:
            lines[min(spans)].append(piece)
            continue
        at = bisect.bisect_right(tops, piece.top)
        tops.insert(at, piece.top)
        founders.insert(at, (piece, len(lines)))
        lines.append([piece])
    return [sorted(lines[i], key=lambda p: p.x0) for _, i in founders]


def _is_mark(piece: _Piece, size: float, bottom: float) -> bool:
    """Tell whether a piece is a superscript footnote mark of its line.

    Args:
        piece (_Piece): The piece.
        size (float): The line size (the median size of its pieces).
        bottom (float): The line's baseline (the median bottom of its pieces).

    Returns:
        bool: True if the piece is small, raised and only letters, commas or footnote symbols.
    """
    small = piece.size < _MARK_SIZE * size
    raised = piece.bottom < bottom - _MARK_RISE * size
    marks = piece.text.replace(",", "")
    return small and raised and all(c.isalpha() or c in _MARK_SYMBOLS for c in marks)


def _phrase(pieces: list[_Piece], size: float, bottom: float, joiner: str) -> _Phrase:
    """Join the pieces of one phrase into its text and superscript marks.

    Only characters are tested for marks: an OCR word box spans ascenders and descenders, so a
    small raised word is not told apart from a plain one, and an OCR mark stays in the text.

    Args:
        pieces (list[_Piece]): The pieces, left to right.
        size (float): The line size.
        bottom (float): The line's baseline.
        joiner (str): ``""`` for characters, ``" "`` for OCR words.

    Returns:
        _Phrase: The phrase; runs of blanks in its text collapse to one space.
    """
    text: list[str] = []
    marks: list[str] = []
    previous: _Piece | None = None
    for piece in pieces:
        if not joiner and _is_mark(piece, size, bottom):
            marks.extend(mark for mark in piece.text.split(",") if mark)
            continue
        if previous is not None and not joiner and piece.x0 - previous.x1 > _SPACE_GAP_EM * size:
            text.append(" ")
        text.append(piece.text)
        previous = piece
    return _Phrase(
        text=" ".join(joiner.join(text).split()),
        marks=tuple(marks),
        x0=min(p.x0 for p in pieces),
        x1=max(p.x1 for p in pieces),
        top=min(p.top for p in pieces),
        bottom=max(p.bottom for p in pieces),
        confidence=min(p.confidence for p in pieces),
        hidden=any(p.hidden for p in pieces),
    )


def _phrases(line: list[_Piece], joiner: str) -> list[_Phrase]:
    """Cut a line into phrases where the gap between pieces exceeds `_CELL_GAP_EM`.

    The line's size and baseline are the medians of its pieces, so superscripts and tall OCR
    words (with parentheses or descenders) do not shift them. The right edge of the open phrase
    is kept as it grows, so a long line costs linear time.

    Args:
        line (list[_Piece]): The pieces of a line, left to right.
        joiner (str): ``""`` for characters, ``" "`` for OCR words.

    Returns:
        list[_Phrase]: The phrases, left to right.
    """
    size = statistics.median(p.size for p in line)
    bottom = statistics.median(p.bottom for p in line)
    groups: list[list[_Piece]] = [[line[0]]]
    right = line[0].x1
    for piece in line[1:]:
        if piece.x0 - right > _CELL_GAP_EM * size:
            groups.append([piece])
            right = piece.x1
        else:
            groups[-1].append(piece)
            right = max(right, piece.x1)
    return [_phrase(group, size, bottom, joiner) for group in groups]


def _columns(rows: list[list[_Phrase]]) -> list[tuple[float, float]]:
    """Return the column extents: the merged x-extents of the phrases of multi-phrase rows.

    Args:
        rows (list[list[_Phrase]]): The rows of the table region.

    Returns:
        list[tuple[float, float]]: Disjoint ``(x0, x1)`` intervals, left to right.
    """
    spans = sorted((p.x0, p.x1) for row in rows if len(row) > 1 for p in row)
    merged: list[tuple[float, float]] = [spans[0]]
    for x0, x1 in spans[1:]:
        if x0 <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], x1))
        else:
            merged.append((x0, x1))
    return merged


def _column_of(phrase: _Phrase, columns: list[tuple[float, float]]) -> int:
    """Return the column a phrase overlaps most, or the nearest one if it overlaps none.

    Args:
        phrase (_Phrase): The phrase.
        columns (list[tuple[float, float]]): The column extents.

    Returns:
        int: The 0-based column.
    """
    centre = (phrase.x0 + phrase.x1) / 2

    def score(index: int) -> tuple[float, float]:
        """Rank a column by overlap with the phrase, then by closeness of the centres.

        Args:
            index (int): The column.

        Returns:
            tuple[float, float]: Overlap in points and the negated centre distance.
        """
        x0, x1 = columns[index]
        return (min(x1, phrase.x1) - max(x0, phrase.x0), -abs((x0 + x1) / 2 - centre))

    return max(range(len(columns)), key=score)


def _cell(position: tuple[int, int], phrases: list[_Phrase], reason: OcrReason | None) -> PdfCell:
    """Build one cell from the phrases that fell into it.

    Args:
        position (tuple[int, int]): 0-based row and column.
        phrases (list[_Phrase]): The phrases of the cell, left to right; empty for an empty cell.
        reason (OcrReason | None): Why the cell counts as OCR; None for a visible text cell.

    Returns:
        PdfCell: The cell with its parse; an OCR cell from the engine carries its smallest word
            confidence, 0 when it is empty; a flagged text-layer cell has none.
    """
    text = " ".join(p.text for p in phrases if p.text)
    quantity = parse_quantity(text)
    confidence = None
    if reason == "ocr_engine":
        confidence = min((p.confidence for p in phrases), default=0.0)
    return PdfCell(
        row=position[0],
        column=position[1],
        text=text.rstrip(_MARK_SYMBOLS).rstrip() if quantity.value is None else text,
        value=quantity.value,
        sigma=quantity.sigma,
        unit=quantity.unit,
        footnotes=tuple(m for p in phrases for m in p.marks) + quantity.footnotes,
        method="text" if reason is None else "ocr",
        reason=reason,
        confidence=confidence,
    )


def _raise_step(option: str, ceiling: int) -> str:
    """Return the next step of a cap refusal.

    Args:
        option (str): The `PdfTableOptions` field of the cap.
        ceiling (int): Its largest allowed value.

    Returns:
        str: The next step.
    """
    return f"raise the PdfTableOptions field {option} (at most {ceiling}) or split the document"


class _Images(BaseModel):
    """The images of a page, against which text-layer cells are tested.

    Attributes:
        boxes (tuple[tuple[float, float, float, float], ...]): ``(x0, top, x1, bottom)`` of every
            image, in the coordinates of the pieces.
        unknown (bool): An image had no finite box, so every text cell counts as over it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    boxes: tuple[tuple[float, float, float, float], ...] = ()
    unknown: bool = False


def _foreign(phrases: list[_Phrase], images: _Images) -> OcrReason | None:
    """Return why the text-layer phrases of a cell count as someone else's OCR, if they do.

    Args:
        phrases (list[_Phrase]): The phrases of the cell; none for an empty cell.
        images (_Images): The page's images.

    Returns:
        OcrReason | None: ``invisible_text_layer`` if a glyph is not drawn visibly,
            ``text_over_image`` if the cell's box intersects an image or an image box is
            unknown, else None.
    """
    if not phrases:
        return None
    if any(p.hidden for p in phrases):
        return "invisible_text_layer"
    x0, x1 = min(p.x0 for p in phrases), max(p.x1 for p in phrases)
    top, bottom = min(p.top for p in phrases), max(p.bottom for p in phrases)
    over = any(
        min(x1, b[2]) > max(x0, b[0]) and min(bottom, b[3]) > max(top, b[1]) for b in images.boxes
    )
    return "text_over_image" if over or images.unknown else None


type _Region = tuple[list[list[_Phrase]], list[tuple[float, float]]]
"""The rows of a table region, each a list of phrases, and its column extents."""


def _region(pieces: list[_Piece], joiner: str) -> _Region | None:
    """Find the table region among a page's pieces: its rows of phrases and its columns.

    Args:
        pieces (list[_Piece]): The pieces of the page.
        joiner (str): ``""`` for characters, ``" "`` for OCR words.

    Returns:
        _Region | None: The rows from the first to the last line with two or more phrases and
            the column extents; None if fewer than two lines have two or more phrases.
    """
    if not pieces:
        return None
    rows = [_phrases(line, joiner) for line in _lines(pieces)]
    wide = [index for index, row in enumerate(rows) if len(row) > 1]
    if len(wide) < 2:  # noqa: PLR2004  # a header and one row at least
        return None
    rows = rows[wide[0] : wide[-1] + 1]
    return rows, _columns(rows)


def _cells_problem(page: int, cells: int) -> str:
    """Return the problem text of a table over the cell cap, in the caller and for the child's kind.

    Args:
        page (int): 1-based page number.
        cells (int): Cells of the table.

    Returns:
        str: The problem.
    """
    return f"the table on page {page} has {cells} cells, above the cap"


def _cells_step() -> str:
    """Return the next step of a table over the cell cap.

    Returns:
        str: The next step.
    """
    return _raise_step("max_cells", MAX_PDF_CELLS_CEILING)


def _grid_table(
    region: _Region,
    page: int,
    reason: OcrReason | None,
    engine: OcrEngine | None,
    images: _Images | None,
) -> PdfTable:
    """Build the table of a region whose cell count is within the cap.

    Args:
        region (_Region): The rows and columns.
        page (int): 1-based page number.
        reason (OcrReason | None): ``"ocr_engine"`` for pieces our engine read; None for a text
            layer, whose cells are flagged one by one.
        engine (OcrEngine | None): The engine that read the pieces, for reason ``"ocr_engine"``.
        images (_Images | None): The page's images, for a text layer.

    Returns:
        PdfTable: The table. An empty cell of a text layer is flagged when another cell of the
            table is: its emptiness may be a word the foreign OCR missed.
    """
    rows, columns = region
    grid: list[list[list[_Phrase]]] = [[[] for _ in columns] for _ in rows]
    for index, row in enumerate(rows):
        for phrase in row:
            grid[index][_column_of(phrase, columns)].append(phrase)
    positions = [(r, c) for r in range(len(rows)) for c in range(len(columns))]
    found = images or _Images()
    reasons = {(r, c): reason or _foreign(grid[r][c], found) for r, c in positions}
    flagged = sorted((x for x in reasons.values() if x), key=_REASON_RANK.__getitem__)
    first = flagged[0] if flagged else None
    cells = tuple(
        _cell((r, c), grid[r][c], reasons[r, c] or (first if not grid[r][c] else None))
        for r, c in positions
    )
    return PdfTable(
        page=page,
        method="ocr" if first else "text",
        reason=first,
        n_rows=len(rows),
        n_columns=len(columns),
        cells=cells,
        engine=engine,
    )


def _text_table(
    pieces: list[_Piece], page: int, images: _Images, max_cells: int
) -> tuple[PdfTable | None, int]:
    """Find the table of a text layer, or count its cells when they pass the cap.

    The text child calls it, so the glyphs of a page never reach the caller; it returns the
    count instead of raising, so the child sends a refusal with numbers and no text.

    Args:
        pieces (list[_Piece]): The characters of the page.
        page (int): 1-based page number.
        images (_Images): The page's images.
        max_cells (int): The cell cap.

    Returns:
        tuple[PdfTable | None, int]: The table (None without one) and 0, or None and the cell
            count of a region over the cap.
    """
    region = _region(pieces, "")
    if region is None:
        return None, 0
    cells = len(region[0]) * len(region[1])
    if cells > max_cells:
        return None, cells
    return _grid_table(region, page, None, None, images), 0


def _ocr_table(
    pieces: list[_Piece], page: int, options: PdfTableOptions, engine: OcrEngine
) -> PdfTable | None:
    """Find the table among the words our OCR engine read from a page.

    Args:
        pieces (list[_Piece]): The OCR words.
        page (int): 1-based page number.
        options (PdfTableOptions): The cell cap.
        engine (OcrEngine): The engine that read them.

    Returns:
        PdfTable | None: The table, or None if fewer than two lines have two or more phrases.

    Raises:
        PdfTooLargeError: If the table has more cells than ``options.max_cells``.
    """
    region = _region(pieces, " ")
    if region is None:
        return None
    cells = len(region[0]) * len(region[1])
    if cells > options.max_cells:
        raise PdfTooLargeError(_cells_problem(page, cells), _cells_step())
    return _grid_table(region, page, "ocr_engine", engine, None)


def _ocr_words(tsv: str, scale: float) -> list[_Piece]:
    """Parse tesseract's TSV output into word pieces in PDF points.

    Rows of level 4 are OCR lines and give the size of their words; rows of level 5 are words.

    Args:
        tsv (str): The TSV output with its header row.
        scale (float): Points per pixel.

    Returns:
        list[_Piece]: One piece per non-blank word with its confidence on a 0-1 scale.
    """
    heights: dict[tuple[str, str, str], float] = {}
    words: list[_Piece] = []
    for row in tsv.splitlines()[1:]:
        fields = row.split("\t")
        if len(fields) != _TSV_FIELDS:
            continue
        left, top, width, height = (float(fields[i]) * scale for i in (6, 7, 8, 9))
        line = (fields[2], fields[3], fields[4])
        if fields[0] == "4":
            heights[line] = height
        if fields[0] != "5" or not fields[11].strip():
            continue
        words.append(
            _Piece(
                text=fields[11].strip(),
                x0=left,
                x1=left + width,
                top=top,
                bottom=top + height,
                size=heights.get(line, height),
                confidence=min(max(float(fields[10]) / 100, 0.0), 1.0),
            )
        )
    return words


def _late(options: PdfTableOptions, what: str) -> NoReturn:
    """Refuse an OCR run at the read's deadline.

    Args:
        options (PdfTableOptions): The deadline, for the message.
        what (str): The run.

    Raises:
        PdfProcessError: Cause ``deadline``.
    """
    cause: ProcessCause = "deadline"
    problem = f"{what} reached the read's deadline of {options.deadline_s:g} s"
    raise PdfProcessError(cause, problem, "raise PdfTableOptions.deadline_s")


def _run(
    command: list[str], stdin: bytes, what: str, options: PdfTableOptions, deadline: float
) -> bytes:
    """Run the OCR engine with fixed arguments and return its standard output.

    The run may take ``options.ocr_timeout`` seconds, but never past the read's deadline.

    Args:
        command (list[str]): The program and its arguments.
        stdin (bytes): Its standard input.
        what (str): What the run does, for messages.
        options (PdfTableOptions): The OCR timeout and the deadline.
        deadline (float): The read's deadline on the ``time.monotonic`` clock.

    Returns:
        bytes: The standard output.

    Raises:
        ReadError: If it exceeds the OCR timeout or exits with a nonzero status.
    """
    left = deadline - time.monotonic()
    if left <= 0:
        _late(options, what)
    timeout = min(options.ocr_timeout, left)
    try:
        run = subprocess.run(  # noqa: S603  # fixed arguments; data goes through stdin
            command, input=stdin, capture_output=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired as error:
        if timeout < options.ocr_timeout:
            _late(options, what)
        problem = f"{what} took longer than {timeout:g} s"
        raise ReadError(
            problem, "raise PdfTableOptions.ocr_timeout or lower the resolution"
        ) from error
    if run.returncode != 0:
        problem = f"{what} failed with exit status {run.returncode}"
        raise ReadError(problem, "check the tesseract installation")
    return run.stdout


def _ocr_engine(options: PdfTableOptions, deadline: float) -> tuple[str, OcrEngine]:
    """Find tesseract and record its version and language data.

    Args:
        options (PdfTableOptions): The OCR timeout of each query.
        deadline (float): The read's deadline on the ``time.monotonic`` clock.

    Returns:
        tuple[str, OcrEngine]: The program path and its record.

    Raises:
        OcrEngineMissingError: If tesseract is not on the PATH.
    """
    path = shutil.which("tesseract")
    if path is None:
        problem = "a page without a text layer needs OCR, and the tesseract program is missing"
        step = "install tesseract (a system package, never bundled with SpectraFit)"
        raise OcrEngineMissingError(problem, step)
    version = _run([path, "--version"], b"", "tesseract --version", options, deadline)
    langs = _run([path, "--list-langs"], b"", "tesseract --list-langs", options, deadline)
    folder = re.search(r'"([^"]+)"', langs.decode(errors="replace"))
    data = Path(folder[1]) / _OCR_DATA_FILE if folder else None
    digest = hashlib.sha256(data.read_bytes()).hexdigest() if data and data.is_file() else None
    first = version.decode(errors="replace").split("\n", 1)[0].split()
    return path, OcrEngine(
        name="tesseract",
        version=first[-1] if first else "unknown",
        language=OCR_LANGUAGE,
        data_sha256=digest,
    )


def _ocr_pieces(
    raw: bytes, index: int, path: str, options: PdfTableOptions, *, deadline: float
) -> list[_Piece]:
    """Render a page in the render child and read its words with tesseract, image through stdin.

    Args:
        raw (bytes): The PDF bytes, whose streams the guard has checked.
        index (int): 0-based page index.
        path (str): The tesseract program.
        options (PdfTableOptions): Resolution, timeout and the render child's limits.
        deadline (float): The read's deadline on the ``time.monotonic`` clock.

    Returns:
        list[_Piece]: The OCR words in PDF points.
    """
    from spectrafit.reading._pdf_render import render_page  # noqa: PLC0415  # optional extra

    scale = options.resolution / 72
    png = render_page(raw, index, options, deadline)
    language = ["-l", OCR_LANGUAGE, "--dpi", str(options.resolution), "tsv"]
    what = f"OCR of page {index + 1}"
    tsv = _run([path, "stdin", "stdout", *language], png, what, options, deadline)
    return _ocr_words(tsv.decode("utf-8", errors="replace"), 1 / scale)


def _needs_ocr(page: "PageTable") -> bool:
    """Tell whether a page goes to OCR: no text layer, or a scan whose text holds no table.

    Args:
        page ('PageTable'): What the text child found on the page.

    Returns:
        bool: True if OCR reads the page.
    """
    scan = page.unknown_image or page.image_cover >= SCAN_COVER
    return not page.has_text or (scan and page.table is None)


def _tables(raw: bytes, options: PdfTableOptions, deadline: float) -> list[PdfTable]:
    """Read the table of every page: the text layer, or OCR where a page needs it.

    Args:
        raw (bytes): The PDF bytes, within the byte cap.
        options (PdfTableOptions): Caps and OCR settings.
        deadline (float): The read's deadline on the ``time.monotonic`` clock.

    Returns:
        list[PdfTable]: The tables in page order.

    Raises:
        PdfTooLargeError: If a page would render to more than ``options.max_pixels``, or an OCR
            table has more cells than ``options.max_cells``.
        ReadError: If the page tree gives PDFium other pages than pdfminer.
    """
    from spectrafit.reading._pdf_text import read_text_layer  # noqa: PLC0415  # optional extra

    layer = read_text_layer(raw, options, deadline)
    tables: list[PdfTable] = []
    engine: tuple[str, OcrEngine] | None = None
    for page in layer.pages:
        table = page.table
        if _needs_ocr(page):
            if not layer.leaves_match:
                problem = (
                    f"the page tree has {layer.leaves} leaves but {len(layer.pages)} pages, or "
                    "not the same ones, so the renderer may draw a page the reader never checked"
                )
                raise ReadError(problem, "repair the PDF's page tree")
            scale = options.resolution / 72
            pixels = math.ceil(page.width * scale) * math.ceil(page.height * scale)
            if pixels > options.max_pixels:
                problem = f"page {page.index + 1} renders to {pixels} pixels, above the cap"
                raise PdfTooLargeError(problem, _raise_step("max_pixels", MAX_OCR_PIXELS_CEILING))
            engine = engine or _ocr_engine(options, deadline)
            pieces = _ocr_pieces(raw, page.index, engine[0], options, deadline=deadline)
            table = _ocr_table(pieces, page.index + 1, options, engine[1])
        if table is not None:
            tables.append(table)
    return tables


def read_pdf_tables(raw: bytes, options: PdfTableOptions | None = None) -> tuple[PdfTable, ...]:
    """Read the parameter table of every page of a PDF.

    A page without a table (fewer than two lines of two or more phrases) yields nothing. One
    table per page: two tables on a page, or prose beside a table, merge into one region.

    Args:
        raw (bytes): The PDF file's bytes.
        options (PdfTableOptions | None): Caps and OCR settings; the defaults if None.

    Returns:
        tuple[PdfTable, ...]: The tables in page order.

    Raises:
        PdfExtraMissingError: If the ``pdf`` extra (pdfplumber, pdfminer.six) is missing.
        PdfTooLargeError: If the file exceeds a cap or bound.
        PdfProcessError: If the read passes its deadline or the render child a limit.
        ReadError: If the bytes are not a readable PDF or an OCR run fails.
    """
    options = options or PdfTableOptions()
    deadline = time.monotonic() + options.deadline_s
    if len(raw) > options.max_bytes:
        problem = f"the file has {len(raw)} bytes, above the cap of {options.max_bytes}"
        raise PdfTooLargeError(problem, _raise_step("max_bytes", MAX_PDF_BYTES_CEILING))
    try:
        import pdfplumber  # noqa: F401, PLC0415  # optional extra: the OCR renderer

        import spectrafit.reading._pdf_guard  # noqa: F401, PLC0415  # same extra: the parser
    except ImportError as error:
        problem = "reading PDF tables needs the optional pdf extra (pdfplumber, pdfminer.six)"
        raise PdfExtraMissingError(problem, "pip install 'spectrafit[pdf]'") from error
    try:
        return tuple(_tables(raw, options, deadline))
    except MemoryError as error:
        cause: ProcessCause = "memory"
        problem = "reading the PDF ran out of memory in this process"
        raise PdfProcessError(cause, problem, "lower the PdfTableOptions caps") from error
    except RecursionError as error:
        problem = "the PDF nests its objects deeper than the reader can follow"
        raise ReadError(problem, "repair the PDF") from error
    except Exception as error:  # untrusted bytes: any other parser failure is typed
        if isinstance(error, SpectraFitError):
            raise
        problem = "the bytes are not a readable PDF"
        raise ReadError(problem, "check that the file is a complete PDF") from error
