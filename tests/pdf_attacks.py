"""Small hostile PDFs for the PDF reader.

First group: each builder writes a complete one- or two-page PDF of a few kB that can drive a PDF
reader to tens of seconds and GBs: a form DAG as an annotation appearance or a tiling pattern
(PDFium only), a Flate bomb as an inline image, a page tree whose untyped kid PDFium counts and
pdfminer skips, a flood of rectangles, and a form repeated a million times.

Second group: a reference to itself, a ring of references and page contents that name
themselves (endless loops in pdfminer); a predictor and a CCITT filter whose ``/Columns`` size
pdfminer's buffers; a CID font whose ``/W`` range and a ToUnicode CMap whose ``bfrange`` expand
to millions of entries; a cross-reference stream whose ``/Index`` names millions of objects it
does not hold; an inline image whose ``ID`` follows a number without white space; a ToUnicode
CMap of hundreds of MiB; and a page tree whose one leaf is not pdfminer's one page.

Third group, glyph floods: pages of 90 000 glyphs under the item cap, at random places, on one
line, all at one place, in a tall grid with one huge glyph, and in a grid of 40 columns (one glyph a
cell); the glyphs raised the caller's peak by 180 to 275 MiB while it built the table.

Fourth group, each at the size named: an inline image whose ``ID`` follows white space (the control
of `inline_nospace`) or the filter name ``/AHx``; a cross-reference stream without a page tree; a
page tree that is its own kid; a page of 90 000 rectangles that goes to OCR; 20 or 100 MiB of
predicted rows. Also twelve pages of a 10 000-cell table (`grid_pages`). Every builder takes its
size as an argument; the default is the size that was measured. Nothing is written to disk.
"""

import random
import zlib
from typing import Final

CATALOG: Final = b"<</Type/Catalog/Pages 2 0 R>>"
PAGES: Final = b"<</Type/Pages/Kids[3 0 R]/Count 1>>"
FONT: Final = b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"
FORM: Final = b"/Type/XObject/Subtype/Form/BBox[0 0 612 792]"


def pdf(objects: list[bytes]) -> bytes:
    """Number objects from 1, add a cross-reference table and a trailer with root 1.

    Args:
        objects (list[bytes]): The object bodies.

    Returns:
        bytes: The PDF.
    """
    out = bytearray(b"%PDF-1.7\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return bytes(out)


def stream(data: bytes, extra: bytes = b"") -> bytes:
    """Return a stream object body.

    Args:
        data (bytes): The stream data.
        extra (bytes): More dictionary entries.

    Returns:
        bytes: The body.
    """
    return b"<<%s/Length %d>>\nstream\n%s\nendstream" % (extra, len(data), data)


def deflate_zeros(mebibytes: int, fill: bytes = b"\0") -> bytes:
    """Deflate MiBs of one byte value without holding them: a Flate bomb.

    Args:
        mebibytes (int): The decoded size in MiB.
        fill (bytes): The byte repeated.

    Returns:
        bytes: The deflated data, about 1 kB per MiB.
    """
    packer = zlib.compressobj(9)
    block = fill * 2**20
    parts = [packer.compress(block) for _ in range(mebibytes)]
    return b"".join([*parts, packer.flush()])


def _dag(first: int, depth: int) -> list[bytes]:
    """Return ``depth + 1`` forms numbered from ``first``, each drawing the next one twice.

    Args:
        first (int): The object number of the first form.
        depth (int): Levels that fan out.

    Returns:
        list[bytes]: The form objects.
    """
    names = b"".join(b"/X%d %d 0 R" % (first + i, first + i) for i in range(depth + 1))
    forms = [
        stream(
            b"/X%d Do /X%d Do" % (first + i + 1, first + i + 1),
            FORM + b"/Resources<</XObject<<" + names + b">>>>",
        )
        for i in range(depth)
    ]
    return [*forms, stream(b"0 0 1 1 re f", FORM)]


def annotation_dag(depth: int = 22) -> bytes:
    """A page without text whose annotation appearance is a form DAG (2**depth draws).

    Args:
        depth (int): Levels of the DAG.

    Returns:
        bytes: The PDF (about 9.5 kB at depth 22).
    """
    page = b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Resources<<>>/Contents 5 0 R"
    page += b"/Annots[6 0 R]>>"
    annotation = b"<</Type/Annot/Subtype/Square/Rect[0 0 612 792]/F 4/AP<</N 7 0 R>>>>"
    return pdf([CATALOG, PAGES, page, FONT, stream(b"0 0 1 1 re f"), annotation, *_dag(7, depth)])


def pattern_dag(depth: int = 22) -> bytes:
    """A page without text filled with a tiling pattern whose cell is a form DAG.

    Args:
        depth (int): Levels of the DAG.

    Returns:
        bytes: The PDF (about 9.9 kB at depth 22).
    """
    names = b"".join(b"/X%d %d 0 R" % (7 + i, 7 + i) for i in range(depth + 1))
    page = b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Resources<</Pattern<</P0 6 0 R>>>>"
    page += b"/Contents 5 0 R>>"
    tiling = b"/Type/Pattern/PatternType 1/PaintType 1/TilingType 1/BBox[0 0 612 792]"
    tiling += b"/XStep 612/YStep 792/Resources<</XObject<<" + names + b">>>>"
    content = stream(b"/Pattern cs /P0 scn 0 0 612 792 re f")
    return pdf([CATALOG, PAGES, page, FONT, content, stream(b"/X7 Do", tiling), *_dag(7, depth)])


def _inline_bomb(mebibytes: int) -> bytes:
    """Return page operators drawing a 1x1 inline image whose Flate data inflates to MiBs.

    Args:
        mebibytes (int): Decoded size of the image data in MiB.

    Returns:
        bytes: The operators.
    """
    data = deflate_zeros(mebibytes)
    return b"q 612 0 0 792 0 0 cm BI /W 1 /H 1 /BPC 8 /CS /G /F /Fl ID\n" + data + b"\nEI Q"


def inline_bomb(mebibytes: int = 4096) -> bytes:
    """A page without text whose Flate content draws an inline Flate bomb.

    Args:
        mebibytes (int): Decoded size of the image data in MiB.

    Returns:
        bytes: The PDF (about 1.3 kB at 4096 MiB).
    """
    content = zlib.compress(_inline_bomb(mebibytes), 9)
    page = b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R>>"
    return pdf([CATALOG, PAGES, page, stream(content, b"/Filter/FlateDecode")])


def untyped_kid(mebibytes: int = 4096) -> bytes:
    """A page tree whose first kid has no /Type: pdfminer skips it, PDFium renders it.

    Args:
        mebibytes (int): Decoded size of the inline bomb on the untyped page.

    Returns:
        bytes: The PDF (about 1.5 kB at 4096 MiB).
    """
    content = zlib.compress(_inline_bomb(mebibytes), 9)
    return pdf(
        [
            CATALOG,
            b"<</Type/Pages/Kids[3 0 R 4 0 R]/Count 2>>",
            b"<</Parent 2 0 R/MediaBox[0 0 612 792]/Contents 5 0 R>>",
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 6 0 R>>",
            stream(content, b"/Filter/FlateDecode"),
            stream(b"0 0 1 1 re f"),
        ]
    )


def rectangles(count: int = 800_000) -> bytes:
    """A page that fills ``count`` rectangles from a small Flate stream.

    Args:
        count (int): Rectangles.

    Returns:
        bytes: The PDF (about 20 kB at 800 000).
    """
    content = zlib.compress(b"0 0 1 1 re f\n" * count, 9)
    page = b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R>>"
    return pdf([CATALOG, PAGES, page, stream(content, b"/Filter/FlateDecode")])


def operator_flood(kibibytes: int = 10_240) -> bytes:
    """A page that draws a form 1000 times, which draws a form of cheap operators 1000 times.

    Args:
        kibibytes (int): Size of the innermost form's content in KiB.

    Returns:
        bytes: The PDF (about 13 kB at 10 240 KiB).
    """
    body = zlib.compress(b"0 0 m\n" * (kibibytes * 1024 // 6), 9)
    page = b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Resources<</XObject<</X 6 0 R"
    page += b"/Y 7 0 R>>>>/Contents 4 0 R>>"
    return pdf(
        [
            CATALOG,
            PAGES,
            page,
            stream(b"/X Do " * 1000),
            stream(b""),
            stream(b"/Y Do " * 1000, FORM + b"/Resources<</XObject<</Y 7 0 R>>>>"),
            stream(body, FORM + b"/Filter/FlateDecode"),
        ]
    )


_BLANK: Final = b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R>>"
"""Page 3 without resources, its content object 4."""

_FONT_PAGE: Final = (
    b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Resources<</Font<</F1 5 0 R>>>>"
    b"/Contents 4 0 R>>"
)
"""Page 3 with font F1 as object 5."""


def ref_loop() -> bytes:
    """A catalog whose page tree is object 2, whose body is a reference to object 2.

    Returns:
        bytes: The PDF (about 200 bytes).
    """
    return pdf([CATALOG, b"2 0 R"])


def ref_ring(size: int = 3) -> bytes:
    """A catalog whose page tree starts a ring of ``size`` references.

    Args:
        size (int): Objects in the ring.

    Returns:
        bytes: The PDF.
    """
    return pdf([CATALOG, *(b"%d 0 R" % (2 + (i + 1) % size) for i in range(size))])


def page_loop() -> bytes:
    """A page whose content object is a reference to itself.

    Returns:
        bytes: The PDF (about 370 bytes).
    """
    return pdf([CATALOG, PAGES, _BLANK, b"4 0 R"])


def predictor_columns(columns: int = 1_500_000_000) -> bytes:
    """A content stream with a PNG predictor whose ``/Columns`` asks for huge rows.

    Args:
        columns (int): Samples of one row.

    Returns:
        bytes: The PDF (about 500 bytes).
    """
    data = zlib.compress(b"\x00" + b"0 0 1 1 re f ", 9)
    parms = b"/Filter/FlateDecode/DecodeParms<</Predictor 12/Columns %d>>" % columns
    return pdf([CATALOG, PAGES, _BLANK, stream(data, parms)])


def ccitt_columns(columns: int = 50_000_000) -> bytes:
    """A content stream in CCITT fax encoding whose ``/Columns`` asks for huge rows.

    Args:
        columns (int): Pixels of one row.

    Returns:
        bytes: The PDF (about 470 bytes).
    """
    parms = b"/Filter/CCITTFaxDecode/DecodeParms<</K -1/Columns %d/Rows 10>>" % columns
    return pdf([CATALOG, PAGES, _BLANK, stream(b"\x00\x10\x01" * 4, parms)])


def cid_widths(count: int = 20_000_000) -> bytes:
    """A CID font whose ``/W`` gives one width to ``count`` codes; pdfminer expands it.

    Args:
        count (int): Codes of the range.

    Returns:
        bytes: The PDF (about 750 bytes).
    """
    font = b"<</Type/Font/Subtype/Type0/BaseFont/Foo/Encoding/Identity-H/DescendantFonts[6 0 R]>>"
    cid = b"<</Type/Font/Subtype/CIDFontType2/BaseFont/Foo/CIDSystemInfo<</Registry(Adobe)"
    cid += b"/Ordering(Identity)/Supplement 0>>/DW 1000/W[0 %d 500]>>" % (count - 1)
    content = stream(b"BT /F1 12 Tf 10 10 Td <0001> Tj ET")
    return pdf([CATALOG, PAGES, _FONT_PAGE, content, font, cid])


def _tounicode(cmap: bytes) -> bytes:
    """A Type1 font page whose ToUnicode CMap (Flate) is the given program.

    Args:
        cmap (bytes): The CMap program.

    Returns:
        bytes: The PDF.
    """
    font = b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica/ToUnicode 6 0 R>>"
    content = stream(b"BT /F1 12 Tf 10 10 Td (a) Tj ET")
    cmap_stream = stream(zlib.compress(cmap, 9), b"/Filter/FlateDecode")
    return pdf([CATALOG, PAGES, _FONT_PAGE, content, font, cmap_stream])


def tounicode_range(count: int = 20_000_000) -> bytes:
    """A ToUnicode CMap whose one ``bfrange`` maps ``count`` codes; pdfminer expands it.

    Args:
        count (int): Codes of the range.

    Returns:
        bytes: The PDF (about 770 bytes).
    """
    cmap = b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
    cmap += b"1 begincodespacerange <0000> <FFFF> endcodespacerange\n"
    cmap += b"1 beginbfrange <00000000> <%08X> <0041> endbfrange\nendcmap end end" % (count - 1)
    return _tounicode(cmap)


def tounicode_flood(mebibytes: int = 200) -> bytes:
    """A ToUnicode CMap of ``mebibytes`` MiB of ``bfchar`` lines: pdfminer parses it all.

    Args:
        mebibytes (int): Size of the CMap program in MiB.

    Returns:
        bytes: The PDF (about 0.4 % of the CMap).
    """
    line = b"<0001> <0041>\n"
    body = b"%d beginbfchar\n" % 100 + line * 100 + b"endbfchar\n"
    cmap = b"begincmap\n" + body * (mebibytes * 2**20 // len(body)) + b"endcmap\n"
    return _tounicode(cmap)


def xref_index(count: int = 30_000_000) -> bytes:
    """A blank page whose cross-reference stream names ``count`` objects and holds four.

    Args:
        count (int): The objects ``/Index`` names.

    Returns:
        bytes: The PDF (about 320 bytes).
    """
    out = bytearray(b"%PDF-1.7\n")
    offsets: list[int] = []
    for number, body in enumerate(
        [CATALOG, PAGES, b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]>>"], 1
    ):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    at = len(out)
    rows = [b"\x01" + offset.to_bytes(2, "big") + b"\x00" for offset in [*offsets, at]]
    entries = b"\x00\x00\x00\x00" + b"".join(rows)
    out += b"4 0 obj\n<</Type/XRef/Size %d/W[1 2 1]/Index[0 %d]/Root 1 0 R/Length %d>>\n" % (
        count,
        count,
        len(entries),
    )
    out += b"stream\n%s\nendstream\nendobj\nstartxref\n%d\n%%%%EOF\n" % (entries, at)
    return bytes(out)


def inline_nospace(mebibytes: int = 6) -> bytes:
    """An inline image whose ``ID`` follows ``/BPC 8`` without white space.

    Args:
        mebibytes (int): Size of the image data in MiB.

    Returns:
        bytes: The PDF (Flate, about 1 kB per MiB).
    """
    return _inline_page(b"/CS /G /BPC 8ID", mebibytes)


def _places(seed: int) -> random.Random:
    """Return the generator of the places of test glyphs and rectangles, seeded for repeats.

    Args:
        seed (int): The seed of the measured file.

    Returns:
        random.Random: The generator.
    """
    return random.Random(seed)  # noqa: S311  # places of test glyphs, no secret


def _inline_page(head: bytes, mebibytes: int) -> bytes:
    """A page drawing one 1x1 inline image of ``mebibytes`` MiB of data, its keys ``head``.

    Args:
        head (bytes): The keys after ``/W 1 /H 1``, up to and including ``ID``.
        mebibytes (int): Size of the image data in MiB.

    Returns:
        bytes: The PDF (Flate, about 1 kB per MiB).
    """
    ops = b"q 1 0 0 1 0 0 cm BI /W 1 /H 1 " + head + b"\n" + b"a" * (mebibytes * 2**20)
    content = zlib.compress(ops + b"\nEI Q", 9)
    return pdf([CATALOG, PAGES, _BLANK, stream(content, b"/Filter/FlateDecode")])


def inline_space(mebibytes: int = 6) -> bytes:
    """The control of `inline_nospace`: ``ID`` after white space.

    Args:
        mebibytes (int): Size of the image data in MiB.

    Returns:
        bytes: The PDF (Flate, about 1 kB per MiB).
    """
    return _inline_page(b"/CS /G /BPC 8 ID", mebibytes)


def inline_filter_id(mebibytes: int = 6, *, spaced: bool = False) -> bytes:
    """An inline image whose ``ID`` follows the filter name ``/AHx``.

    Args:
        mebibytes (int): Size of the image data in MiB.
        spaced (bool): The control: no filter, ``ID`` after white space.

    Returns:
        bytes: The PDF (Flate, about 1 kB per MiB).
    """
    return _inline_page(b"/BPC 8 /CS /G " + (b"ID" if spaced else b"/F/AHxID"), mebibytes)


def broken_tree_xref(count: int = 1_000_000, *, shifted: bool = False) -> bytes:
    """`xref_index` with a catalog without ``/Pages``: pdfminer scans every object.

    The catalog is padded to the length of `CATALOG`, so the offsets of the cross-reference stream
    hold and pdfminer looks for pages in each of the ``count`` objects (12 s at 1 000 000 on macOS
    arm64, then a `ReadError`). Padded 5 bytes longer (``shifted``), every offset after it is off
    and the file is refused at once as unreadable.

    Args:
        count (int): The objects ``/Index`` names.
        shifted (bool): Pad 5 bytes over the length of `CATALOG`.

    Returns:
        bytes: The PDF (about 320 bytes).
    """
    blanks = 17 if shifted else 12
    return xref_index(count).replace(CATALOG, b"<</Type/Catalog" + b" " * blanks + b">>")


def kids_cycle() -> bytes:
    """A page tree that is its own kid, its page's resources a dict that names itself.

    Returns:
        bytes: The PDF (about 390 bytes).
    """
    return pdf(
        [
            CATALOG,
            b"<</Type/Pages/Kids[2 0 R 3 0 R]/Count 1>>",
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Resources 4 0 R>>",
            b"<</A 4 0 R/B[4 0 R]>>",
        ]
    )


def ocr_noise(count: int = 90_000) -> bytes:
    """A page of 1850 pt square without text, ``count`` small rectangles: it goes to OCR.

    At 300 dpi the page renders to about 60 million pixels, the default pixel cap.

    Args:
        count (int): Rectangles, scattered by a fixed seed.

    Returns:
        bytes: The PDF (about 480 kB at 90 000).
    """
    draw = _places(3)
    ops = b"".join(
        b"%d %d %d %d re f\n"
        % (draw.randrange(1840), draw.randrange(1840), 2 + draw.randrange(6), 2 + draw.randrange(6))
        for _ in range(count)
    )
    page = b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 1850 1850]/Contents 4 0 R>>"
    content = zlib.compress(ops, 9)
    return pdf([CATALOG, PAGES, page, stream(content, b"/Filter/FlateDecode")])


def predictor_big(mebibytes: int = 100) -> bytes:
    """A content stream of ``mebibytes`` MiB of PNG-predicted rows under the decode budget.

    Args:
        mebibytes (int): Decoded size, rows of 1000 blanks after a predictor byte.

    Returns:
        bytes: The PDF (about 220 kB at 100 MiB).
    """
    block = (b"\x00" + b" " * 1000) * 1024
    deflate = zlib.compressobj(9)
    parts = [deflate.compress(block) for _ in range(mebibytes * 2**20 // len(block) + 1)]
    content = b"".join([*parts, deflate.flush()])
    extra = b"/Filter/FlateDecode/DecodeParms<</Predictor 12/Columns 1000>>"
    return pdf([CATALOG, PAGES, _BLANK, stream(content, extra)])


def _glyph_page(operators: bytes) -> bytes:
    """A page with font F1 (Helvetica) whose Flate content is the given text operators.

    Args:
        operators (bytes): The operators inside ``BT`` and ``ET``.

    Returns:
        bytes: The PDF.
    """
    content = zlib.compress(b"BT " + operators + b" ET", 9)
    return pdf([CATALOG, PAGES, _FONT_PAGE, stream(content, b"/Filter/FlateDecode"), FONT])


def glyphs_random(count: int = 90_000) -> bytes:
    """A page of ``count`` glyphs at random places, 6 pt, seed 1.

    Args:
        count (int): Glyphs.

    Returns:
        bytes: The PDF (about 360 kB at 90 000).
    """
    draw = _places(1)
    places = (
        b"1 0 0 1 %d %d Tm (a) Tj\n" % (draw.randrange(600), draw.randrange(780))
        for _ in range(count)
    )
    return _glyph_page(b"/F1 6 Tf\n" + b"".join(places))


def glyphs_line(count: int = 90_000) -> bytes:
    """A page of ``count`` touching 1 pt glyphs on one line: one phrase.

    Args:
        count (int): Glyphs.

    Returns:
        bytes: The PDF (about 1.5 kB).
    """
    return _glyph_page(b"/F1 1 Tf 1 0 0 1 10 100 Tm\n" + b"(a) Tj\n" * count)


def glyphs_same(count: int = 90_000) -> bytes:
    """A page of ``count`` glyphs all at one place.

    Args:
        count (int): Glyphs.

    Returns:
        bytes: The PDF (about 6 kB).
    """
    return _glyph_page(b"/F1 6 Tf 1 0 0 1 100 100 Tm\n" + b"1 0 0 1 100 100 Tm (a) Tj\n" * count)


def glyphs_tall(count: int = 90_000) -> bytes:
    """A grid of ``count`` glyphs 500 wide, 3 pt apart, and one 5000 pt glyph below it.

    The tall glyph widens the window in which every glyph looks for its line.

    Args:
        count (int): Glyphs of the grid.

    Returns:
        bytes: The PDF (about 220 kB at 90 000).
    """
    grid = b"".join(
        b"1 0 0 1 %d %d Tm (a) Tj\n" % (10 + i % 500, 10 + i // 500 * 3) for i in range(count)
    )
    return _glyph_page(b"/F1 6 Tf\n" + grid + b"/F1 5000 Tf 1 0 0 1 10 -4000 Tm (A) Tj")


def glyphs_grid(count: int = 90_000, columns: int = 40) -> bytes:
    """A grid of ``count`` 3 pt glyphs, ``columns`` wide and 14 pt apart: one glyph a cell.

    Args:
        count (int): Glyphs, and cells.
        columns (int): Glyphs of a row.

    Returns:
        bytes: The PDF (about 230 kB at 90 000).
    """
    return _glyph_page(b"/F1 3 Tf\n" + _grid(count, columns))


def _grid(count: int, columns: int) -> bytes:
    """Text operators of ``count`` 3 pt glyphs, ``columns`` a row, 14 pt by 3 pt apart.

    Args:
        count (int): Glyphs, and cells.
        columns (int): Glyphs of a row.

    Returns:
        bytes: The operators, without ``BT``, ``ET`` and the font.
    """
    return b"".join(
        b"1 0 0 1 %d %d Tm (1) Tj\n" % (5 + i % columns * 14, 780 - i // columns * 3)
        for i in range(count)
    )


def grid_pages(pages: int = 12, count: int = 10_000, columns: int = 40) -> bytes:
    """``pages`` pages that share one content stream, a grid of ``count`` cells.

    Each page holds one table of ``count`` cells, at the default cell cap of a table; twelve
    such pages pass the document cap of 100 000 cells on page 11.

    Args:
        pages (int): Pages, each a kid of the page tree.
        count (int): Glyphs of the grid, one a cell.
        columns (int): Glyphs of a row.

    Returns:
        bytes: The PDF (about 25 kB at 10 000 cells).
    """
    kids = b" ".join(b"%d 0 R" % (3 + i) for i in range(pages))
    page = b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Resources<</Font<</F1 %d 0 R>>>>" % (
        4 + pages
    ) + b"/Contents %d 0 R>>" % (3 + pages)
    content = zlib.compress(b"BT /F1 3 Tf\n" + _grid(count, columns) + b" ET", 9)
    return pdf(
        [
            CATALOG,
            b"<</Type/Pages/Kids[%s]/Count %d>>" % (kids, pages),
            *[page] * pages,
            stream(content, b"/Filter/FlateDecode"),
            FONT,
        ]
    )


def untyped_leaf() -> bytes:
    """A page tree of one untyped leaf (PDFium's page) and one typed page with empty kids.

    pdfminer reads the typed node, PDFium renders the untyped one: one page each, not the same
    one. The untyped leaf draws a rectangle.

    Returns:
        bytes: The PDF.
    """
    return pdf(
        [
            CATALOG,
            b"<</Type/Pages/Kids[3 0 R 4 0 R]/Count 1>>",
            b"<</Parent 2 0 R/MediaBox[0 0 612 792]/Contents 5 0 R>>",
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Kids[]>>",
            stream(b"0 0 1 1 re f"),
        ]
    )


ATTACKS: Final = {
    "annotation_dag": annotation_dag,
    "pattern_dag": pattern_dag,
    "inline_bomb": inline_bomb,
    "untyped_kid": untyped_kid,
    "rectangles": rectangles,
    "operator_flood": operator_flood,
    "ref_loop": ref_loop,
    "ref_ring": ref_ring,
    "page_loop": page_loop,
    "predictor_columns": predictor_columns,
    "ccitt_columns": ccitt_columns,
    "cid_widths": cid_widths,
    "tounicode_range": tounicode_range,
    "tounicode_flood": tounicode_flood,
    "xref_index": xref_index,
    "inline_nospace": inline_nospace,
    "inline_space": inline_space,
    "inline_filter_id": inline_filter_id,
    "broken_tree_xref": broken_tree_xref,
    "kids_cycle": kids_cycle,
    "ocr_noise": ocr_noise,
    "predictor_big": predictor_big,
    "untyped_leaf": untyped_leaf,
    "glyphs_random": glyphs_random,
    "glyphs_line": glyphs_line,
    "glyphs_same": glyphs_same,
    "glyphs_tall": glyphs_tall,
    "glyphs_grid": glyphs_grid,
    "grid_pages": grid_pages,
}
"""Every builder by name, each with the measured parameters as defaults."""
