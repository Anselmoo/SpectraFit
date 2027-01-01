"""Synthetic PDF parameter tables with known cells for the PDF table reader.

`table_pdf` writes a minimal one-page PDF by hand: Helvetica in WinAnsiEncoding, one text
object per cell, footnote marks as 7 pt superscripts (text rise), and for the ruled style a full
grid of stroked lines. `RULED_CELLS` and `UNRULED_CELLS` are the truth of the two styles;
`rasterised` renders the pages of a PDF into an image-only PDF for the OCR fallback. Nothing is
written to disk.
"""

import io
from typing import Final, Literal

from tests.pdf_heldout import HeldOutCell as ExpectedCell

type Style = Literal["ruled", "unruled"]

FIXTURE_SOURCE: Final = "synthetic, hand-written PDF (tests/pdf_fixtures.py); CC0 test data"
"""Where the ruled and unruled documents come from and under which licence."""

RULED_CELLS: Final[tuple[tuple[ExpectedCell, ...], ...]] = (
    (ExpectedCell(text="Parameter"), ExpectedCell(text="Value"), ExpectedCell(text="Unit")),
    (
        ExpectedCell(text="E0"),
        ExpectedCell(text="7112.3 ± 0.2", value=7112.3, sigma=0.2),
        ExpectedCell(text="eV"),
    ),
    (
        ExpectedCell(text="FWHM"),
        ExpectedCell(text="1.234(5)", value=1.234, sigma=0.005),
        ExpectedCell(text="eV"),
    ),
    (
        ExpectedCell(text="Area"),
        ExpectedCell(text="0.82 ± 0.03", value=0.82, sigma=0.03, footnotes=("a",)),
        ExpectedCell(text=""),
    ),
    (
        ExpectedCell(text="Shift"),
        ExpectedCell(text="-0.45(12)", value=-0.45, sigma=0.12),
        ExpectedCell(text="eV"),
    ),
    (
        ExpectedCell(text="Amplitude"),
        ExpectedCell(text="12.6(4)†", value=12.6, sigma=0.4, footnotes=("†",)),
        ExpectedCell(text=""),
    ),
    (
        ExpectedCell(text="Distance"),
        ExpectedCell(text="2.015(3) Å", value=2.015, sigma=0.003, unit="Å"),
        ExpectedCell(text=""),
    ),
)
"""The ruled table: a parameter column, values with both sigma notations, a unit column."""

UNRULED_CELLS: Final[tuple[tuple[ExpectedCell, ...], ...]] = (
    (
        ExpectedCell(text="Sample"),
        ExpectedCell(text="Edge (eV)"),
        ExpectedCell(text="Width (meV)"),
        ExpectedCell(text="Ratio"),
        ExpectedCell(text="Lifetime"),
    ),
    (
        ExpectedCell(text="S1"),
        ExpectedCell(text="7112.35 ± 0.05", value=7112.35, sigma=0.05),
        ExpectedCell(text="820(15)", value=820.0, sigma=15.0),
        ExpectedCell(text="0.61(2)", value=0.61, sigma=0.02, footnotes=("a",)),
        ExpectedCell(text="1.25(4) µs", value=1.25, sigma=0.04, unit="µs"),
    ),
    (
        ExpectedCell(text="S2"),
        ExpectedCell(text="7112.90(8)", value=7112.90, sigma=0.08),
        ExpectedCell(text="790 ± 20", value=790.0, sigma=20.0),
        ExpectedCell(text="0.58 ± 0.03", value=0.58, sigma=0.03, footnotes=("b",)),
        ExpectedCell(text="980 ± 40 ns", value=980.0, sigma=40.0, unit="ns"),
    ),
    (
        ExpectedCell(text="S3", footnotes=("c",)),
        ExpectedCell(text="7113.1(1)", value=7113.1, sigma=0.1),
        ExpectedCell(text="805(12)", value=805.0, sigma=12.0),
        ExpectedCell(text="1.00†", value=1.0, footnotes=("†",)),
        ExpectedCell(text="2.1(3) µs", value=2.1, sigma=0.3, unit="µs"),
    ),
)
"""The unruled table: no lines, left-aligned columns, inline units, superscript marks."""

_FONT_SIZE: Final = 10
_MARK_SIZE: Final = 7
_MARK_RISE: Final = 4
_ROW_HEIGHT: Final = 20
_TOP: Final = 700
_LEFT: Final = 60
_PAGE: Final = (612, 792)
_CHAR_WIDTH: Final = 0.6
"""A generous Helvetica advance per character in em, to size columns."""

_HELVETICA: Final[dict[str, float]] = {
    " ": 0.278,
    ".": 0.278,
    "(": 0.333,
    ")": 0.333,
    "S": 0.667,
    "\u00b1": 0.584,
}
"""Helvetica advances in em that differ from a digit's 0.556; places a mark after its text."""


def _escape(text: str) -> bytes:
    """Encode text for a PDF string literal in WinAnsiEncoding.

    Args:
        text (str): Text whose characters are all in Windows-1252.

    Returns:
        bytes: The encoded text with backslash and both parentheses escaped.
    """
    raw = text.encode("cp1252")
    return raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


def _width(text: str, size: float) -> float:
    """Return an upper estimate of a string's width in points.

    Args:
        text (str): The string.
        size (float): The font size in points.

    Returns:
        float: Characters times `_CHAR_WIDTH` em.
    """
    return len(text) * _CHAR_WIDTH * size


def _cell_ops(cell: ExpectedCell, x: float, y: float) -> bytes:
    """Return the content-stream operators that draw one cell with its superscript marks.

    Letter marks are drawn as superscripts; a dagger is part of the cell text already.

    Args:
        cell (ExpectedCell): The cell.
        x (float): Left edge in points.
        y (float): Baseline in points.

    Returns:
        bytes: A ``BT … ET`` text object.
    """
    ops = b"BT /F1 %d Tf %.2f %.2f Td (%s) Tj" % (_FONT_SIZE, x, y, _escape(cell.text))
    marks = "".join(mark for mark in cell.footnotes if mark.isalpha())
    if marks:
        advance = sum(_HELVETICA.get(char, 0.556) for char in cell.text)
        mark_x = x + advance * _FONT_SIZE + 0.5
        ops += b" ET BT /F1 %d Tf %d Ts %.2f %.2f Td (%s) Tj 0 Ts" % (
            _MARK_SIZE,
            _MARK_RISE,
            mark_x,
            y,
            _escape(marks),
        )
    return ops + b" ET\n"


def _columns(cells: tuple[tuple[ExpectedCell, ...], ...]) -> tuple[float, ...]:
    """Return the left edge of every column plus the right edge of the last one.

    Args:
        cells (tuple[tuple[ExpectedCell, ...], ...]): The table.

    Returns:
        tuple[float, ...]: ``n_columns + 1`` x positions in points.
    """
    edges: list[float] = [float(_LEFT)]
    for column in range(len(cells[0])):
        widest = max(_width(row[column].text + "ab", _FONT_SIZE) for row in cells)
        edges.append(edges[-1] + widest + 16)
    return tuple(edges)


def _grid_ops(edges: tuple[float, ...], rows: int) -> bytes:
    """Return the stroked lines of a full grid around every cell.

    Args:
        edges (tuple[float, ...]): Column edges in points.
        rows (int): Number of rows.

    Returns:
        bytes: Path operators, one ``m l S`` per line.
    """
    top = _TOP + _ROW_HEIGHT - 6
    bottom = top - rows * _ROW_HEIGHT
    ops = [b"0.5 w"]
    ops += [b"%.2f %.2f m %.2f %.2f l S" % (x - 6, top, x - 6, bottom) for x in edges]
    for row in range(rows + 1):
        y = top - row * _ROW_HEIGHT
        ops.append(b"%.2f %.2f m %.2f %.2f l S" % (edges[0] - 6, y, edges[-1] - 6, y))
    return b"\n".join(ops) + b"\n"


def document(  # noqa: PLR0913  # one keyword per part a test varies
    content: bytes,
    *,
    content_dict: bytes = b"",
    resources: bytes = b"",
    extra: tuple[bytes, ...] = (),
    media_box: bytes = b"0 0 612 792",
    pages: int = 1,
) -> bytes:
    """Wrap a content stream in a complete PDF with a cross-reference table.

    Args:
        content (bytes): The content stream of every page.
        content_dict (bytes): More entries of the content stream's dictionary (a filter).
        resources (bytes): More page resources (XObjects as ``/XObject << … >>``).
        extra (tuple[bytes, ...]): Objects numbered from 6 on.
        media_box (bytes): The page's MediaBox entries.
        pages (int): Number of pages, each its own page object after the extra objects.

    Returns:
        bytes: The PDF file.
    """
    page = b"<< /Type /Page /Parent 2 0 R /MediaBox [%s] /Contents 4 0 R " % media_box
    page += b"/Resources << /Font << /F1 5 0 R >> %s >> >>" % resources
    kids = [3] + [6 + len(extra) + i for i in range(pages - 1)]
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [%s] /Count %d >>"
        % (b" ".join(b"%d 0 R" % kid for kid in kids), pages),
        page,
        b"<< /Length %d %s >>\nstream\n%s\nendstream" % (len(content), content_dict, content),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        *extra,
        *[page] * (pages - 1),
    ]
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n%s\nendobj\n" % (number, body))
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1))
    out.writelines(b"%010d 00000 n \n" % offset for offset in offsets)
    out.write(b"trailer\n<< /Size %d /Root 1 0 R >>\n" % (len(objects) + 1))
    out.write(b"startxref\n%d\n%%%%EOF\n" % xref)
    return out.getvalue()


def table_pdf(  # one keyword per part a test varies
    style: Style,
    prefix: bytes = b"",
    resources: bytes = b"",
    *extra: bytes,
    suffix: bytes = b"",
    media_box: bytes = b"0 0 612 792",
) -> bytes:
    """Write the ruled or the unruled table, with a caption above and a note below.

    Args:
        style (Style): ``"ruled"`` for `RULED_CELLS` in a full grid, ``"unruled"`` for
            `UNRULED_CELLS` without lines.
        prefix (bytes): Operators drawn before the table (a render mode, an image).
        resources (bytes): More page resources for the prefix and suffix.
        *extra (bytes): Objects numbered from 6 on.
        suffix (bytes): Operators drawn after the table (an image over it).
        media_box (bytes): The page's MediaBox entries (and more page entries after ``]``).

    Returns:
        bytes: A one-page PDF.
    """
    cells = RULED_CELLS if style == "ruled" else UNRULED_CELLS
    edges = _columns(cells)
    caption = _cell_ops(ExpectedCell(text="Table 1. Fit parameters (synthetic)."), _LEFT, 740)
    content = [prefix, caption]
    for row, line in enumerate(cells):
        y = _TOP - row * _ROW_HEIGHT
        content.extend(_cell_ops(cell, edges[column], y) for column, cell in enumerate(line))
    note_y = _TOP - len(cells) * _ROW_HEIGHT - 10
    content.append(_cell_ops(ExpectedCell(text="a Held fixed in the fit."), _LEFT, note_y))
    if style == "ruled":
        content.append(_grid_ops(edges, len(cells)))
    content.append(suffix)
    return document(b"".join(content), resources=resources, extra=extra, media_box=media_box)


def rasterised(pdf: bytes, copies: int = 1) -> bytes:
    """Render every page of a PDF at 300 dpi into an image-only PDF without a text layer.

    Args:
        pdf (bytes): The source PDF.
        copies (int): How often the rendered pages repeat, for a multi-page document.

    Returns:
        bytes: A PDF whose pages are images only.
    """
    import pdfplumber  # noqa: PLC0415  # the pdf extra; this module is imported without it

    with pdfplumber.open(io.BytesIO(pdf)) as document:
        images = [page.to_image(resolution=300).original for page in document.pages] * copies
    out = io.BytesIO()
    images[0].save(out, format="PDF", resolution=300, save_all=True, append_images=images[1:])
    return out.getvalue()
