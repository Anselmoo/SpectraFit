"""Published parameter tables from PDFs.

The ruled and unruled tables are hand-written PDFs (tests/pdf_fixtures.py); the held-out style is a
matplotlib PDF (tests/pdf_heldout.py). Both are synthetic CC0 test data. The only committed PDFs
are the two image-only rasters of the ruled and unruled tables under tests/data/ocr
(`OCR_RASTERS`), synthetic CC0 as well. The bounds on untrusted bytes are checked with small
hand-written PDFs and small caps, so a broken bound costs megabytes, not gigabytes. The OCR checks
on real output need the tesseract program; without it they are skipped, unless ``SF_REQUIRE_OCR=1``
makes the missing program a failure (`_require_tesseract`). The OCR floors were measured with
tesseract 5.5.4 and its eng.traineddata (SHA-256 7d4322bd...) on the committed macOS rasters;
another engine version is held to the same floors, so a change of engine shows up as a failure to
look at.
"""

import base64
import contextlib
import hashlib
import os
import shutil
import subprocess
import sys
import time
import zlib
from collections.abc import Callable, Iterator
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final, Literal, cast

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pdfminer.pdfcolor import PREDEFINED_COLORSPACE
from pdfminer.pdfinterp import PDFContentParser, PDFGraphicState
from pdfminer.pdftypes import PDFObjRef
from pydantic import BaseModel, ConfigDict, ValidationError
from tests.fuzz_inputs import isolated
from tests.pdf_attacks import (
    ATTACKS,
    ccitt_columns,
    grid_pages,
    inline_bomb,
    operator_flood,
    predictor_columns,
    rectangles,
    untyped_kid,
    untyped_leaf,
    xref_index,
)
from tests.pdf_fixtures import (
    FIXTURE_SOURCE,
    RULED_CELLS,
    UNRULED_CELLS,
    ExpectedCell,
    Style,
    document,
    rasterised,
    table_pdf,
)
from tests.pdf_heldout import HELD_OUT_CELLS, HELD_OUT_SOURCE, held_out_pdf

from spectrafit.errors import SpectraFitError
from spectrafit.reading import (
    OcrEngineMissingError,
    PdfExtraMissingError,
    PdfProcessError,
    PdfTable,
    PdfTableOptions,
    PdfTooLargeError,
    ReadError,
    parse_quantity,
    read_pdf_tables,
)
from spectrafit.reading import _pdf_guard as guard
from spectrafit.reading import _pdf_text as text_child
from spectrafit.reading import pdf_tables as module
from spectrafit.reading._pdf_refusal import GuardRefusal, Refusal, RefusalKind, refusal_error

if TYPE_CHECKING:
    from pdfminer.layout import LTChar


type Truth = tuple[tuple[ExpectedCell, ...], ...]

TESSERACT: Final = shutil.which("tesseract")
REQUIRE_OCR: Final = "SF_REQUIRE_OCR"

_FAKE: Final = "/usr/bin/tesseract-fake"
_REAL_RUN: Final = subprocess.run

OCR_FLOORS: Final[dict[str, tuple[int, int, frozenset[tuple[int, int]]]]] = {
    "ruled": (
        7,
        3,
        frozenset(
            {(0, 0), (0, 1), (0, 2), (1, 2), (2, 0), (2, 1), (2, 2), (3, 0), (3, 2), (4, 0)}
            | {(4, 1), (4, 2), (5, 0), (5, 2), (6, 0), (6, 2)}
        ),
    ),
    "unruled": (
        4,
        5,
        frozenset({(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 0), (2, 1), (3, 1), (3, 2)}),
    ),
    "held-out": (
        4,
        5,
        frozenset(
            {(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 0), (1, 1), (1, 4), (2, 0), (2, 1)}
            | {(2, 2), (3, 1), (3, 2), (3, 3), (3, 4)}
        ),
    ),
}
"""Rows, columns and the positions of the exactly correct cells of the OCR reading of each
rasterised fixture, recorded with tesseract 5.5.4 and eng.traineddata 7d4322bd...:
the shape must match and every recorded position must stay exact, so a swap of two cells or a
split row fails, not only a lower count. Unruled reads 10 of 20 cells exactly: weak, recorded
as found. A floor holds for (reader, raster, engine): ruled and unruled are read from
the committed macOS rasters of `OCR_RASTERS` (ruled 71d36e92..., unruled 94736539...), the
held-out page, whose fonts are embedded, is rasterised at test time."""


class OcrRaster(BaseModel):
    """A committed 300-dpi image-only PDF of a hand-written fixture, the page the OCR floor reads.

    The fixture PDF names the base-14 ``/Helvetica`` without embedding it, so pdfium draws it with
    whatever font the host substitutes: the Linux render differs from the macOS one, and tesseract
    5.5.0 then reads cell (2, 0) of the unruled table as ``$2``. The floors
    were recorded on the macOS render, so that render is committed: written on macOS by
    ``rasterised(table_pdf(style))`` with pdfplumber 0.11.11, pypdfium2 5.15.2 and pillow 13.0.0.

    Attributes:
        path (Path): The raster PDF under ``tests/data/ocr``.
        sha256 (str): SHA-256 of the raster bytes.
        source_sha256 (str): SHA-256 of ``table_pdf(style)``, the fixture the raster was drawn
            from; it changes when the table, and so its truth, changes.
    """

    model_config = ConfigDict(frozen=True)

    path: Path
    sha256: str
    source_sha256: str


_OCR_DATA: Final = Path(__file__).parent / "data" / "ocr"

OCR_RASTERS: Final[dict[str, OcrRaster]] = {
    "ruled": OcrRaster(
        path=_OCR_DATA / "ruled-300dpi.pdf",
        sha256="71d36e9220160c0808bd0a4a225a8e2e683c3f9997f5a81188dd4b57c78956b2",
        source_sha256="80be2526bf057322e6ddf90cb66579de66842ef5bb4f9e7a54ee250c6bbbbafb",
    ),
    "unruled": OcrRaster(
        path=_OCR_DATA / "unruled-300dpi.pdf",
        sha256="9473653936f35ccdcf83d56415e7451e03211fa7989b148ed650d4eef9e4bbf9",
        source_sha256="2cbf769d9a638f0724d1464710d72d75b068fabf97ad7c3248a8ef5dd7d9f25e",
    ),
}
"""The committed rasters tests/data/ocr/ruled-300dpi.pdf and tests/data/ocr/unruled-300dpi.pdf."""


def _document(name: str) -> tuple[bytes, Truth]:
    """Return a fixture's PDF and its expected cells.

    Args:
        name (str): ``"ruled"``, ``"unruled"`` or ``"held-out"``.

    Returns:
        tuple[bytes, Truth]: The PDF and the truth.
    """
    if name == "held-out":
        return held_out_pdf(), HELD_OUT_CELLS
    if name == "ruled":
        return table_pdf("ruled"), RULED_CELLS
    return table_pdf("unruled"), UNRULED_CELLS


def _misread(table: PdfTable, truth: Truth) -> list[tuple[int, int, bool]]:
    """Return every wrong cell over the union of both grids, with its flag.

    A cell is wrong when its text, value, sigma, unit or footnotes differ from the truth; a cell
    only one grid has (a missing or extra row or column) is wrong and counts as unflagged.

    Args:
        table (PdfTable): The extracted table.
        truth (Truth): The expected cells.

    Returns:
        list[tuple[int, int, bool]]: Row, column and whether the cell was flagged.
    """
    wrong: list[tuple[int, int, bool]] = []
    for row in range(max(table.n_rows, len(truth))):
        for column in range(max(table.n_columns, len(truth[0]))):
            inside = row < table.n_rows and column < table.n_columns
            known = row < len(truth) and column < len(truth[0])
            if not (inside and known):
                wrong.append((row, column, False))
                continue
            got = table.cell(row, column)
            want = truth[row][column]
            fields = (got.text, got.value, got.sigma, got.unit, got.footnotes)
            if fields != (want.text, want.value, want.sigma, want.unit, want.footnotes):
                wrong.append((row, column, got.flagged))
    return wrong


@pytest.mark.parametrize("name", ["ruled", "unruled"])
def test_text_layer_extracts_every_cell_exactly(name: str) -> None:
    """The pdfplumber path reads every cell of the ruled and unruled tables exactly."""
    pdf, truth = _document(name)
    (table,) = read_pdf_tables(pdf)
    assert (table.method, table.reason, table.page) == ("text", None, 1)
    assert (table.n_rows, table.n_columns) == (len(truth), len(truth[0]))
    assert _misread(table, truth) == []
    assert all(c.confidence is None and not c.flagged for c in table.cells)
    assert FIXTURE_SOURCE.startswith("synthetic")


def test_the_third_style_extracts_every_cell_exactly() -> None:
    """The third table style is read exactly from its text layer.

    Source and licence: `HELD_OUT_SOURCE` (synthetic, matplotlib PDF backend, CC0).
    """
    (table,) = read_pdf_tables(held_out_pdf())
    assert (table.method, table.n_rows, table.n_columns) == ("text", 4, 5)
    assert _misread(table, HELD_OUT_CELLS) == []
    assert "CC0" in HELD_OUT_SOURCE


def test_both_sigma_notations_split_value_and_sigma() -> None:
    """``1.234 ± 0.005`` and ``1.234(5)`` give value 1.234 and sigma 0.005; unit, marks apart."""
    plus_minus = parse_quantity("1.234 \N{PLUS-MINUS SIGN} 0.005")
    paren = parse_quantity("1.234(5)")
    assert (plus_minus.value, plus_minus.sigma) == (1.234, 0.005)
    assert (paren.value, paren.sigma) == (1.234, 0.005)
    marked = parse_quantity("1.234(5) eV\N{DAGGER}")
    assert (marked.value, marked.sigma, marked.unit, marked.footnotes) == (
        1.234,
        0.005,
        "eV",
        ("\N{DAGGER}",),
    )
    assert parse_quantity("\N{MINUS SIGN}0.52 +/- 0.03 %").model_dump() == {
        "value": -0.52,
        "sigma": 0.03,
        "unit": "%",
        "footnotes": (),
    }
    assert parse_quantity("57.4(1.9)").sigma == 1.9
    assert parse_quantity("Amplitude*").model_dump() == {
        "value": None,
        "sigma": None,
        "unit": "",
        "footnotes": ("*",),
    }


@given(
    whole=st.integers(min_value=0, max_value=99_999),
    fraction=st.text(alphabet="0123456789", min_size=1, max_size=5),
    digits=st.integers(min_value=1, max_value=99),
    sign=st.sampled_from(["", "-", "\N{MINUS SIGN}"]),
    suffix=st.tuples(
        st.sampled_from(["", "eV", "%", "\N{ANGSTROM SIGN}", "\N{MICRO SIGN}s", "cm-1"]),
        st.sampled_from(["", "*", "\N{DAGGER}", "\N{DOUBLE DAGGER}"]),
    ),
)
def test_both_notations_agree_for_any_decimal(
    whole: int, fraction: str, digits: int, sign: str, suffix: tuple[str, str]
) -> None:
    """For any decimal, the parenthesis and the ``±`` form give the same exact value and sigma."""
    unit, mark = suffix
    value = f"{whole}.{fraction}"
    sigma = format(Decimal(digits).scaleb(-len(fraction)), "f")
    tail = f" {unit}{mark}" if unit else mark
    paren = parse_quantity(f"{sign}{value}({digits}){tail}")
    plus_minus = parse_quantity(f"{sign}{value} \N{PLUS-MINUS SIGN} {sigma}{tail}")
    expected = -float(value) if sign else float(value)
    assert paren.value == plus_minus.value == expected
    assert paren.sigma == plus_minus.sigma == float(sigma)
    assert paren.unit == plus_minus.unit == unit
    assert paren.footnotes == plus_minus.footnotes == tuple(mark)


def test_import_works_without_the_extra_and_the_reader_says_why() -> None:
    """Without pdfplumber, ``import spectrafit`` works and the reader names the ``pdf`` extra."""
    script = (
        "import sys\n"
        "sys.modules['pdfminer'] = None\n"
        "import spectrafit, spectrafit.reading\n"
        "try:\n"
        "    spectrafit.reading.read_pdf_tables(b'%PDF-1.4')\n"
        "except spectrafit.reading.PdfExtraMissingError as error:\n"
        "    sys.stdout.write(str(error))\n"
    )
    run = subprocess.run(  # noqa: S603  # this interpreter, a fixed script
        [sys.executable, "-c", script], capture_output=True, text=True, check=True, timeout=120
    )
    assert "optional pdf extra" in run.stdout
    assert "spectrafit[pdf]" in run.stdout


def test_a_missing_ocr_engine_is_a_typed_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    """A page that needs OCR without tesseract on the PATH says to install it."""
    monkeypatch.setattr(module.shutil, "which", lambda _: None)
    with pytest.raises(OcrEngineMissingError, match="install tesseract"):
        read_pdf_tables(rasterised(table_pdf("ruled")))


@pytest.mark.parametrize("blocked", ["spectrafit.reading._pdf_guard", "pdfplumber"])
def test_the_missing_extra_is_refused_in_process(
    monkeypatch: pytest.MonkeyPatch, blocked: str
) -> None:
    """Without the parser or the renderer the reader raises `PdfExtraMissingError`."""
    monkeypatch.setitem(sys.modules, blocked, None)
    with pytest.raises(PdfExtraMissingError) as caught:
        read_pdf_tables(b"%PDF-1.4")
    assert isinstance(caught.value, ImportError)


def test_the_byte_cap_is_checked_before_the_parser(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bytes over the cap are refused even when the parser cannot be imported."""
    monkeypatch.setitem(sys.modules, "spectrafit.reading._pdf_guard", None)
    with pytest.raises(PdfTooLargeError, match="11 bytes, above the cap of 10"):
        read_pdf_tables(b"%PDF-1.4 xx", PdfTableOptions(max_bytes=10))


def test_the_page_cap_is_checked_before_the_pages_are_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Of a 50-page file under a cap of 2, at most 3 pages are built before the refusal.

    The guard is run in this process, where the count can be watched; through the reader it
    runs in the text child and gives the same refusal.
    """
    built: list[int] = []
    create = guard.PDFPage.create_pages

    def counted(doc: guard.PDFDocument) -> Iterator[guard.PDFPage]:
        for page in create(doc):
            built.append(1)
            yield page

    monkeypatch.setattr(guard.PDFPage, "create_pages", counted)
    pdf, options = document(b"", pages=50), PdfTableOptions(max_pages=2)
    with pytest.raises(GuardRefusal) as stopped:
        guard.read_text(pdf, options, time.monotonic() + 60)
    assert len(built) == 3
    error = refusal_error(stopped.value.refusal, options)
    assert isinstance(error, PdfTooLargeError)
    assert "more than 2 pages" in str(error)
    assert "max_pages" in error.next_step
    with pytest.raises(PdfTooLargeError, match="more than 2 pages"):
        read_pdf_tables(pdf, options)


def test_the_cell_cap_is_a_typed_refusal() -> None:
    """A table with more cells than the cap refuses with `PdfTooLargeError`.

    The text child builds the table, so the cap crosses as the refusal ``cells`` with the count
    and the page; the caller writes the text.
    """
    options = PdfTableOptions(max_cells=20)
    with pytest.raises(PdfTooLargeError, match="the table on page 1 has 21 cells") as refused:
        read_pdf_tables(table_pdf("ruled"), options)
    assert "max_cells (at most 1000000)" in refused.value.next_step
    with pytest.raises(GuardRefusal) as here:
        text_child.read_tables(table_pdf("ruled"), options, time.monotonic() + 60)
    assert here.value.refusal == Refusal(kind="cells", value=21, page=1)
    layer = text_child.read_tables(
        table_pdf("ruled"), PdfTableOptions(max_cells=21), time.monotonic() + 60
    )
    (page,) = layer.pages
    assert page.table is not None
    assert len(page.table.cells) == 21


def test_the_cell_cap_holds_for_a_table_our_ocr_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """An OCR table over the cell cap is refused in the caller with the same text."""
    _fake_tesseract(monkeypatch, _TABLE_TSV)
    with pytest.raises(PdfTooLargeError, match="the table on page 1 has 6 cells, above the cap"):
        read_pdf_tables(rasterised(table_pdf("ruled")), PdfTableOptions(max_cells=5))
    (table,) = read_pdf_tables(rasterised(table_pdf("ruled")), PdfTableOptions(max_cells=6))
    assert len(table.cells) == 6


def test_the_document_cell_cap_counts_the_tables_of_all_pages() -> None:
    """Three pages of 20 cells: 60 pass a cap of 60, one over it refuses at page 3.

    The text child adds the cells up page by page while it builds the tables: a cap of 39
    refuses at page 2 with the running total 40, not that page's 20. The refusal crosses as the
    kind ``document_cells`` with the total and the page; the caller writes the text. A
    small cap stands for the default of 100 000, which the caller-peak test reaches.
    """
    assert PdfTableOptions().max_document_cells == module.MAX_PDF_DOCUMENT_CELLS == 100_000
    pdf, deadline = grid_pages(3, 20, 5), time.monotonic() + 60
    layer = text_child.read_tables(pdf, PdfTableOptions(max_document_cells=60), deadline)
    assert [0 if p.table is None else len(p.table.cells) for p in layer.pages] == [20, 20, 20]
    for limit, total, page in ((59, 60, 3), (39, 40, 2), (19, 20, 1)):
        with pytest.raises(GuardRefusal) as here:
            text_child.read_tables(pdf, PdfTableOptions(max_document_cells=limit), deadline)
        assert here.value.refusal == Refusal(kind="document_cells", value=total, page=page)
    problem = "the tables up to page 3 have 60 cells, above the document cap of 59"
    with pytest.raises(PdfTooLargeError, match=problem) as refused:
        read_pdf_tables(pdf, PdfTableOptions(max_document_cells=59))
    assert "max_document_cells (at most 1000000)" in refused.value.next_step
    assert len(read_pdf_tables(pdf, PdfTableOptions(max_document_cells=60))) == 3


@pytest.mark.parametrize("value", [0, -1, module.MAX_PDF_DOCUMENT_CELLS_CEILING + 1])
def test_the_document_cell_cap_is_refused_out_of_its_range(value: int) -> None:
    """The cap takes 1 to its ceiling, the per-table ceiling."""
    assert module.MAX_PDF_DOCUMENT_CELLS_CEILING == module.MAX_PDF_CELLS_CEILING
    ceiling = module.MAX_PDF_DOCUMENT_CELLS_CEILING
    assert PdfTableOptions(max_document_cells=ceiling).max_document_cells == ceiling
    assert PdfTableOptions(max_document_cells=1).max_document_cells == 1
    with pytest.raises(ValidationError, match="max_document_cells"):
        PdfTableOptions(max_document_cells=value)


def test_bytes_that_are_no_pdf_are_a_read_error() -> None:
    """Bytes the parser cannot read are a `ReadError`."""
    with pytest.raises(ReadError, match="not a readable PDF"):
        read_pdf_tables(b"not a pdf at all")


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda pdf: pdf[:300],
        lambda pdf: pdf[:-30],
        lambda pdf: pdf.replace(b"/Length ", b"/Length 9"),
        lambda pdf: pdf.replace(b"/Contents 4 0 R", b"/Contents 9 0 R"),
        lambda pdf: pdf.replace(b"/Kids [3 0 R]", b"/Kids [1 0 R]"),
        lambda pdf: pdf.replace(b"5 Tf", b"x Tf"),
    ],
)
def test_a_corrupted_pdf_is_read_or_refused_with_a_typed_error(
    corrupt: Callable[[bytes], bytes],
) -> None:
    """A damaged file yields tables or a `SpectraFitError`, never a builtin exception.

    A page whose content stream is lost has no text layer and needs OCR, an
    `OcrEngineMissingError` where no OCR engine runs.
    """
    try:
        tables = read_pdf_tables(corrupt(table_pdf("ruled")))
    except SpectraFitError:
        return
    assert all(table.page == 1 for table in tables)


def test_the_reader_never_writes_to_stderr() -> None:
    """Pdfminer's warning on a damaged file does not reach stderr: the library never prints.

    A fresh interpreter, because pytest's log capture would hide the last-resort handler.
    """
    script = (
        "from tests.pdf_fixtures import table_pdf\n"
        "from spectrafit.errors import SpectraFitError\n"
        "from spectrafit.reading import read_pdf_tables\n"
        "pdf = table_pdf('ruled').replace(b'/Contents 4 0 R', b'/Contents 5 0 R')\n"
        "try:\n"
        "    read_pdf_tables(pdf)\n"
        "except SpectraFitError:\n"
        "    pass\n"
    )
    run = subprocess.run(  # noqa: S603  # this interpreter, a fixed script
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
        cwd=Path(__file__).resolve().parents[1],
    )
    assert run.stderr == ""


@isolated
def _read_or_refuse(data: bytes) -> None:
    """Read tables or take the typed refusal, under the watch on writes."""
    with contextlib.suppress(SpectraFitError):
        read_pdf_tables(data, PdfTableOptions(max_decoded_bytes=2**20))


@pytest.mark.fuzz
@settings(max_examples=60, deadline=None)
@given(flips=st.lists(st.tuples(st.integers(0, 10**6), st.integers(0, 255)), max_size=8))
def test_any_byte_damage_is_read_or_refused_with_a_typed_error(
    flips: list[tuple[int, int]],
) -> None:
    """Whatever bytes change, the reader returns tables or a `SpectraFitError`.

    Random byte flips are fuzzing, so ``poe fuzz`` runs it (5.9 s under coverage in the main
    gate); the fixed corruptions above stay in the main gate.
    """
    pdf = bytearray(table_pdf("unruled"))
    for at, byte in flips:
        pdf[at % len(pdf)] = byte
    _read_or_refuse(bytes(pdf))


@pytest.mark.parametrize("layers", [1, 2])
def test_a_flate_bomb_is_refused_by_the_decode_budget(layers: int) -> None:
    """A content stream that inflates past ``max_decoded_bytes`` is refused while inflating.

    16 MiB of blanks, deflated once or twice, against a budget of 1 MiB.
    """
    data = b" " * 2**24
    for _ in range(layers):
        data = zlib.compress(data, 9)
    filters = b"/Filter [%s]" % b" ".join([b"/FlateDecode"] * layers)
    pdf = document(data, content_dict=filters)
    assert len(pdf) < 2**16
    with pytest.raises(PdfTooLargeError, match="decoded streams exceed 1048576 bytes") as bomb:
        read_pdf_tables(pdf, PdfTableOptions(max_decoded_bytes=2**20))
    assert "max_decoded_bytes" in bomb.value.next_step


def _forms(depth: int, fan_out: int, leaf: bytes) -> bytes:
    """Write a page whose form XObjects call the next level ``fan_out`` times each.

    Args:
        depth (int): Levels of forms below the page.
        fan_out (int): Calls of the next level per form.
        leaf (bytes): Content of the deepest form.

    Returns:
        bytes: The PDF; objects 6 to ``5 + depth`` are the forms.
    """
    forms = []
    for level in range(depth):
        body = b"/X Do " * fan_out if level < depth - 1 else leaf
        child = b"/XObject << /X %d 0 R >>" % (7 + level) if level < depth - 1 else b""
        forms.append(
            b"<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] /Resources << /Font "
            b"<< /F1 5 0 R >> %s >> /Length %d >>\nstream\n%s\nendstream" % (child, len(body), body)
        )
    return document(b"/X Do " * fan_out, resources=b"/XObject << /X 6 0 R >>", extra=tuple(forms))


@pytest.mark.parametrize(
    ("pdf", "options", "message"),
    [
        (_forms(40, 2, b""), PdfTableOptions(max_decoded_bytes=2**20), "nested deeper than 12"),
        (_forms(4, 64, b"q Q " * 256), PdfTableOptions(max_content_bytes=2**20), "content"),
        (_forms(3, 64, b"BT /F1 5 Tf (x) Tj ET"), PdfTableOptions(max_items=1000), "1000 glyphs"),
    ],
    ids=["deep", "wide", "glyphs"],
)
def test_nested_forms_are_bounded_while_the_page_runs(
    pdf: bytes, options: PdfTableOptions, message: str
) -> None:
    """Deep nesting, wide fan-out and a glyph flood each stop early with a refusal."""
    with pytest.raises(PdfTooLargeError, match=message):
        read_pdf_tables(pdf, options)


type _Cut = Callable[[list[module._Piece], str], list[module._Phrase]]  # noqa: SLF001  # the helper under test


def _phrase_seconds(cut: _Cut, counts: tuple[int, int], rounds: int) -> tuple[float, float]:
    """Time the cut into phrases of one line of each length and keep the fastest run of each.

    The runs are interleaved, so both minimums see the same load of a busy runner. At least five
    rounds run. More follow only while the longer line takes eight times the shorter one or more:
    load can only slow a run down, so every further round brings both minimums closer to the true
    times, and a cut that is too slow by itself stays too slow.

    Args:
        cut (_Cut): The function that cuts a line.
        counts (tuple[int, int]): Touching pieces of the two lines.
        rounds (int): The most rounds.

    Returns:
        tuple[float, float]: Seconds of the fastest run of each line.
    """
    piece = module._Piece  # noqa: SLF001  # the helper under test
    lines = [
        [piece(text="x", x0=i, x1=i + 1, top=0, bottom=1, size=1) for i in range(count)]
        for count in counts
    ]
    runs: list[list[float]] = [[], []]
    for done in range(rounds):
        if done >= 5 and min(runs[1]) < 8 * min(runs[0]):
            break
        for index, line in enumerate(lines):
            start = time.perf_counter()
            phrases = cut(line, "")
            runs[index].append(time.perf_counter() - start)
            assert [len(p.text) for p in phrases] == [counts[index]]
    return min(runs[0]), min(runs[1])


def test_a_long_line_is_cut_into_phrases_in_linear_time() -> None:
    """Four times the pieces cost less than eight times the time: linear is 4, quadratic 16.

    A ratio, not a wall-clock bound, which a loaded machine breaks. The ratio is 4.3 to 4.6; with
    few rounds it can rise over eight on a loaded machine. The 30 s bound only stops a run that
    never ends.
    """
    small, large = _phrase_seconds(module._phrases, (10_000, 40_000), 50)  # noqa: SLF001  # the helper under test
    assert large < 8 * small, (small, large)
    assert large < 30


def test_the_time_ratio_tells_a_quadratic_cut_from_a_linear_one() -> None:
    """A cut that looks for the right edge in all pieces so far stays above the limit of eight."""

    def quadratic(
        line: list[module._Piece], joiner: str
    ) -> list[module._Phrase]:  # the helper under test
        for end in range(1, len(line)):
            assert max(p.x1 for p in line[:end]) <= line[end].x0
        return module._phrases(line, joiner)  # noqa: SLF001  # the helper under test

    small, large = _phrase_seconds(quadratic, (500, 2_000), 10)
    assert large >= 8 * small, (small, large)


def test_a_page_box_that_is_not_finite_is_a_read_error() -> None:
    """A MediaBox entry that overflows to infinity is a `ReadError`, no builtin error."""
    with pytest.raises(ReadError, match="no finite, positive page box"):
        read_pdf_tables(document(b"", media_box=b"0 0 1" + b"0" * 400 + b".0 792"))


@pytest.mark.parametrize("mode", [3, 7])
def test_an_invisible_text_layer_is_flagged_as_ocr(mode: int) -> None:
    """Text drawn in render mode 3 or 7 is someone else's OCR: every cell is flagged."""
    (table,) = read_pdf_tables(table_pdf("ruled", b"%d Tr\n" % mode))
    assert (table.method, table.reason) == ("ocr", "invisible_text_layer")
    assert all(c.flagged and c.reason == "invisible_text_layer" for c in table.cells)
    assert all(c.confidence is None for c in table.cells)


_IMAGE: Final = (
    b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray "
    b"/BitsPerComponent 8 /Length 1 >>\nstream\n\xff\nendstream"
)
"""A white 1x1 image XObject, object 6 when passed first as an extra object."""

_IM0: Final = b"/XObject << /Im0 6 0 R >>"

_STRIPS: Final = b"".join(b"q 612 0 0 158.4 0 %.1f cm /Im0 Do Q\n" % (158.4 * i) for i in range(5))

_FORM: Final = (
    b"<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] /Resources << /XObject << /Im0 7 0 R"
    b" >> >> /Length 31 >>\nstream\nq 612 0 0 792 0 0 cm /Im0 Do Q\nendstream"
)

_INLINE: Final = b"q 612 0 0 792 0 0 cm BI /W 1 /H 1 /BPC 8 /CS /G ID \xff EI Q\n"

_INLINE_8ID: Final = document(b"q BI /W 1 /H 1 /CS /G /BPC 8ID\n" + b"a" * (2**19 + 8) + b"\nEI Q")
"""An inline image of 512 KiB and 8 bytes whose ``ID`` follows ``8`` without white space."""

_ALPHA: Final = b"/ExtGState << /GS0 << /ca 0 /CA 0 >> >>"

_HUGE: Final = b"1" + b"0" * 400 + b".0"
"""A number that overflows a double (PDF numbers have no exponent): the image box is infinite."""

_ICC: Final = b"/ColorSpace << /CS0 [/ICCBased 6 0 R] >>"
_ICC_RGB: Final = b"<< /N 3 /Length 0 >>\nstream\n\nendstream"
"""An ICC-based RGB colour space (its profile left empty: only the component count is read)."""
_CAL_RGB: Final = b"/ColorSpace << /CS0 [/CalRGB << /WhitePoint [0.9505 1 1.089] >>] >>"

FOREIGN_LAYERS: Final = {
    "image-0.85": (b"q 612 0 0 673.2 0 118.8 cm /Im0 Do Q\n", _IM0, (_IMAGE,), b"", "over"),
    "five-strips": (_STRIPS, _IM0, (_IMAGE,), b"", "over"),
    "under-full-image": (b"", _IM0, (_IMAGE,), b"q 612 0 0 792 0 0 cm /Im0 Do Q\n", "over"),
    "inline-page-image": (_INLINE, b"", (), b"", "over"),
    "image-in-form": (b"/Fm0 Do\n", b"/XObject << /Fm0 6 0 R >>", (_FORM, _IMAGE), b"", "over"),
    "unknown-box": (
        b"q %s 0 0 %s 0 0 cm /Im0 Do Q\n" % (_HUGE, _HUGE),
        _IM0,
        (_IMAGE,),
        b"",
        "over",
    ),
    "white-gray": (b"1 g\n", b"", (), b"", "hidden"),
    "white-rgb": (b"1 1 1 rg\n", b"", (), b"", "hidden"),
    "white-cmyk": (b"0 0 0 0 k\n", b"", (), b"", "hidden"),
    "white-separation": (b"/Separation cs 0 sc\n", b"", (), b"", "hidden"),
    "white-icc-rgb": (b"/CS0 cs 1 1 1 sc\n", _ICC, (_ICC_RGB,), b"", "hidden"),
    "white-calrgb": (b"/CS0 cs 1 1 1 sc\n", _CAL_RGB, (), b"", "hidden"),
    "alpha-0": (b"/GS0 gs\n", _ALPHA, (), b"", "hidden"),
    "mode-3": (b"3 Tr\n", b"", (), b"", "hidden"),
    "mode-7": (b"7 Tr\n", b"", (), b"", "hidden"),
}
"""Text layers that count as someone else's OCR: text under or over an
image of any size (0.85 of the page, five strips, drawn before or after the text, inline, inside
a form, a box that overflows) and glyphs drawn not visibly (white in the three device colour
spaces, no ink in a Separation space, white in an ICC-based and a calibrated RGB space,
alpha 0, render modes 3 and 7)."""


@pytest.mark.parametrize("name", list(FOREIGN_LAYERS))
def test_every_cell_of_a_foreign_text_layer_is_flagged(name: str) -> None:
    """Every cell, empty ones included, is flagged with its typed reason and no confidence."""
    prefix, resources, extra, suffix, kind = FOREIGN_LAYERS[name]
    (table,) = read_pdf_tables(table_pdf("ruled", prefix, resources, *extra, suffix=suffix))
    reason = "text_over_image" if kind == "over" else "invisible_text_layer"
    assert (table.method, table.reason) == ("ocr", reason)
    assert all(c.flagged and c.reason == reason for c in table.cells)
    assert all(c.confidence is None for c in table.cells)
    assert table.engine is None


def test_text_outside_the_crop_box_is_flagged() -> None:
    """Glyphs outside the CropBox are not shown: the layer counts as not visible."""
    pdf = table_pdf("ruled", media_box=b"0 0 612 792] /CropBox [0 0 612 100")
    (table,) = read_pdf_tables(pdf)
    assert {c.reason for c in table.cells} == {"invisible_text_layer"}


def test_only_cells_over_an_image_are_flagged() -> None:
    """A figure beside the table flags nothing; one over the first column flags that column.

    Empty cells are flagged once any cell of the table is, so a missed word cannot hide.
    """
    beside = table_pdf("ruled", b"q 300 0 0 200 60 40 cm /Im0 Do Q\n", _IM0, _IMAGE)
    (table,) = read_pdf_tables(beside)
    assert (table.method, table.reason) == ("text", None)
    assert not any(c.flagged for c in table.cells)
    column = table_pdf("ruled", b"q 40 0 0 160 60 560 cm /Im0 Do Q\n", _IM0, _IMAGE)
    (table,) = read_pdf_tables(column)
    assert (table.method, table.reason) == ("ocr", "text_over_image")
    flagged = {(c.row, c.column) for c in table.cells if c.flagged}
    empty = {(c.row, c.column) for c in table.cells if not c.text}
    assert flagged == {(r, 0) for r in range(table.n_rows)} | empty


def test_a_table_method_follows_its_cells() -> None:
    """A table is ``ocr`` exactly when a cell is flagged, with the first reason of its cells."""
    text = module.PdfCell(row=0, column=0, text="E0")
    over = module.PdfCell(row=0, column=1, text="1", method="ocr", reason="text_over_image")
    hidden = over.model_copy(update={"column": 2, "reason": "invisible_text_layer"})
    shape = {"page": 1, "n_rows": 1, "n_columns": 3}
    cells = (text, over, hidden)
    table = PdfTable.model_validate(
        {**shape, "method": "ocr", "reason": "invisible_text_layer", "cells": cells}
    )
    assert table.cell(0, 1).reason == "text_over_image"
    with pytest.raises(ValueError, match="first reason"):
        PdfTable.model_validate(
            {**shape, "method": "ocr", "reason": "text_over_image", "cells": cells}
        )
    with pytest.raises(ValueError, match="exactly when"):
        PdfTable.model_validate({**shape, "method": "ocr", "reason": None, "cells": (text,) * 3})


def test_a_page_without_a_table_yields_nothing() -> None:
    """A page of single-phrase lines holds no table."""
    pdf = document(b"BT /F1 10 Tf 60 700 Td (Prose only.) Tj 0 -20 Td (More prose.) Tj ET")
    assert read_pdf_tables(pdf) == ()


def test_an_ocr_cell_needs_a_reason_and_is_always_flagged() -> None:
    """Method and reason agree, and an OCR cell is flagged whatever its confidence."""
    cell = module.PdfCell(row=0, column=0, text="E0", method="ocr", reason="ocr_engine")
    assert module.PdfCell.model_validate(cell.model_dump() | {"confidence": 1.0}).flagged
    with pytest.raises(ValueError, match="needs a reason"):
        module.PdfCell(row=0, column=0, text="E0", method="ocr")
    with pytest.raises(ValueError, match="needs a reason"):
        module.PdfCell(row=0, column=0, text="E0", reason="ocr_engine")


def test_options_reject_values_beyond_their_ceilings() -> None:
    """A cap above its ceiling is a validation error."""
    with pytest.raises(ValueError, match="max_pages"):
        PdfTableOptions(max_pages=module.MAX_PDF_PAGES_CEILING + 1)
    with pytest.raises(ValueError, match="max_decoded_bytes"):
        PdfTableOptions(max_decoded_bytes=module.MAX_DECODED_BYTES_CEILING + 1)


@pytest.mark.parametrize("name", list(OCR_FLOORS))
def test_rasterised_pages_go_through_ocr_and_every_cell_is_flagged(name: str) -> None:
    """A rasterised page is read by tesseract; every cell it found is flagged.

    Shape and exact cells may not fall below `OCR_FLOORS`; the engine is recorded.
    """
    _require_tesseract()
    (table,) = read_pdf_tables(_ocr_page(name))
    truth = _document(name)[1]
    assert (table.method, table.reason) == ("ocr", "ocr_engine")
    assert all(c.flagged and c.reason == "ocr_engine" for c in table.cells)
    assert all(c.confidence is not None and 0 <= c.confidence <= 1 for c in table.cells)
    assert table.engine == _installed_engine()
    rows, columns, exact = OCR_FLOORS[name]
    assert (table.n_rows, table.n_columns) == (rows, columns)
    wrong = {(row, column) for row, column, _ in _misread(table, truth)}
    assert exact.isdisjoint(wrong)


def _require_tesseract() -> None:
    """Skip an OCR check without tesseract, or fail it where the run requires OCR.

    A job that must produce OCR evidence sets ``SF_REQUIRE_OCR=1``, so a
    missing program fails there instead of skipping; any other value or none skips. Reads
    `TESSERACT` and the environment at call time and returns quietly when the program is there.
    """
    if TESSERACT is not None:
        return
    if os.environ.get(REQUIRE_OCR) == "1":
        pytest.fail(f"{REQUIRE_OCR}=1 but tesseract is not on the PATH")
    pytest.skip("tesseract is not on the PATH: the OCR check is not run")


@pytest.mark.parametrize(
    ("required", "outcome"),
    [("1", pytest.fail.Exception), (None, pytest.skip.Exception), ("0", pytest.skip.Exception)],
)
def test_missing_tesseract_fails_only_where_ocr_is_required(
    monkeypatch: pytest.MonkeyPatch, required: str | None, outcome: type[BaseException]
) -> None:
    """Without tesseract, ``SF_REQUIRE_OCR=1`` fails the OCR check; unset or another value skips."""
    monkeypatch.setattr(sys.modules[__name__], "TESSERACT", None)
    if required is None:
        monkeypatch.delenv(REQUIRE_OCR, raising=False)
    else:
        monkeypatch.setenv(REQUIRE_OCR, required)
    with pytest.raises(outcome, match="tesseract is not on the PATH") as raised:
        _require_tesseract()
    assert (f"{REQUIRE_OCR}=1" in str(raised.value)) == (required == "1")


def test_present_tesseract_neither_fails_nor_skips(monkeypatch: pytest.MonkeyPatch) -> None:
    """With tesseract on the PATH the guard lets the OCR check run, required or not."""
    monkeypatch.setattr(sys.modules[__name__], "TESSERACT", _FAKE)
    monkeypatch.setenv(REQUIRE_OCR, "1")
    _require_tesseract()
    monkeypatch.delenv(REQUIRE_OCR)
    _require_tesseract()


def _ocr_page(name: str) -> bytes:
    """Return the image-only page whose OCR reading `OCR_FLOORS` holds for a fixture.

    Args:
        name (str): ``"ruled"``, ``"unruled"`` or ``"held-out"``.

    Returns:
        bytes: The committed raster for ruled and unruled, the held-out PDF rasterised now.
    """
    raster = OCR_RASTERS.get(name)
    return rasterised(held_out_pdf()) if raster is None else raster.path.read_bytes()


@pytest.mark.parametrize("name", list(OCR_RASTERS))
def test_committed_ocr_raster_is_pinned_and_drawn_from_the_fixture_table(name: Style) -> None:
    """The committed raster keeps its bytes and its fixture table is unchanged.

    Runs without tesseract. The source hash ties the raster to ``table_pdf(name)``: a change of
    the table, and so of the truth the floor is scored against, fails here until the raster is
    drawn again on macOS.
    """
    raster = OCR_RASTERS[name]
    assert hashlib.sha256(raster.path.read_bytes()).hexdigest() == raster.sha256
    assert hashlib.sha256(table_pdf(name)).hexdigest() == raster.source_sha256


def _installed_engine() -> module.OcrEngine:
    """Ask the installed tesseract for its version and language data, apart from the reader.

    Tesseract 4 does not print its data folder, so the reader records no digest there.

    Returns:
        module.OcrEngine: What the reader must record.
    """
    assert TESSERACT is not None
    version = _REAL_RUN([TESSERACT, "--version"], capture_output=True, check=True, timeout=60)
    langs = _REAL_RUN([TESSERACT, "--list-langs"], capture_output=True, check=True, timeout=60)
    head = langs.stdout.decode().split('"')
    data = (Path(head[1]) / "eng.traineddata").read_bytes() if len(head) > 1 else None
    number = version.stdout.decode().split()[1]
    assert data is not None or number.startswith("4.")
    return module.OcrEngine(
        name="tesseract",
        version=number,
        language="eng",
        data_sha256=hashlib.sha256(data).hexdigest() if data is not None else None,
    )


_TSV_HEAD: Final = (
    "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"
)


def _tsv(lines: list[list[tuple[int, str, float]]]) -> str:
    """Write tesseract TSV for lines of ``(left pixel, text, confidence)`` words.

    Args:
        lines (list[list[tuple[int, str, float]]]): Words per line.

    Returns:
        str: The TSV with a level-4 row per line and a level-5 row per word.
    """
    rows = [_TSV_HEAD]
    for number, words in enumerate(lines, start=1):
        top = 100 * number
        rows.append(f"4\t1\t1\t1\t{number}\t0\t0\t{top}\t900\t40\t-1\t")
        rows.extend(
            f"5\t1\t1\t1\t{number}\t{i}\t{left}\t{top}\t150\t40\t{conf}\t{text}"
            for i, (left, text, conf) in enumerate(words, start=1)
        )
    rows.append("5\t1\t1\t1\t9\t1\t0\t0\t1\t1\t-1\t ")
    rows.append("truncated\trow")
    return "\n".join(rows)


def _fake_tesseract(  # one keyword per behaviour a test varies
    monkeypatch: pytest.MonkeyPatch,
    stdout: str,
    returncode: int = 0,
    *,
    hang: bool = False,
    data: Path | None = None,
) -> None:
    """Replace the tesseract program by canned answers to the version, language and OCR runs.

    Every other program (the ``ps`` that measures the render child) runs for real, its output
    captured.

    Args:
        monkeypatch (pytest.MonkeyPatch): The fixture.
        stdout (str): The TSV of an OCR run.
        returncode (int): The exit status of every run.
        hang (bool): Raise `subprocess.TimeoutExpired` instead of answering.
        data (Path | None): The folder ``--list-langs`` names; a missing one if None.
    """

    def run(command: list[str], **_: float | bytes | bool) -> "subprocess.CompletedProcess[bytes]":
        if command[0] != _FAKE:
            return _REAL_RUN(command, capture_output=True, check=False, timeout=5)
        if hang:
            raise subprocess.TimeoutExpired(command, 1.0)
        answer = stdout
        if "--version" in command:
            answer = "tesseract 9.9.9\n leptonica\n"
        elif "--list-langs" in command:
            folder = data or Path("/nonexistent")
            answer = f'List of available languages in "{folder}/" (1):\neng\n'
        return subprocess.CompletedProcess(command, returncode, answer.encode(), b"")

    monkeypatch.setattr(module.shutil, "which", lambda _: _FAKE)
    monkeypatch.setattr(module.subprocess, "run", run)


def test_every_ocr_cell_is_flagged_and_its_confidence_only_ranks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sure readings stay flagged, an empty cell ranks first at 0, the engine is recorded."""
    tsv = _tsv(
        [
            [(100, "Parameter", 96.0), (600, "Value", 95.0)],
            [(100, "E0", 99.0), (600, "7112.3", 96.0), (760, "+", 96.0), (800, "0.2", 96.0)],
            [(100, "FWHM", 50.0), (600, "1.234(5)", 95.0), (760, "eV", 93.0)],
            [(100, "Area", 99.0)],
            [(100, "Area", 99.0), (600, "0.82", 99.0)],
        ]
    )
    _fake_tesseract(monkeypatch, tsv)
    (table,) = read_pdf_tables(rasterised(table_pdf("ruled")))
    readings = [(c.text, c.confidence, c.flagged) for c in table.cells]
    assert readings == [
        ("Parameter", 0.96, True),
        ("Value", 0.95, True),
        ("E0", 0.99, True),
        ("7112.3 + 0.2", 0.96, True),
        ("FWHM", 0.5, True),
        ("1.234(5) eV", 0.93, True),
        ("Area", 0.99, True),
        ("", 0.0, True),
        ("Area", 0.99, True),
        ("0.82", 0.99, True),
    ]
    assert {c.reason for c in table.cells} == {"ocr_engine"}
    assert table.engine == module.OcrEngine(
        name="tesseract", version="9.9.9", language="eng", data_sha256=None
    )


def test_a_failing_or_hanging_ocr_run_is_a_read_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-zero exit and a timeout of the OCR engine are a `ReadError`, never empty output.

    The OCR timeout of 5 s ends before the read's deadline of 120 s, so the timeout is the
    engine's own.
    """
    options = PdfTableOptions(ocr_timeout=5)
    _fake_tesseract(monkeypatch, "", returncode=1)
    with pytest.raises(ReadError, match="exit status 1"):
        read_pdf_tables(rasterised(table_pdf("ruled")), options)
    _fake_tesseract(monkeypatch, "", hang=True)
    with pytest.raises(ReadError, match="longer than 5 s"):
        read_pdf_tables(rasterised(table_pdf("ruled")), options)


def test_an_ocr_run_ends_at_the_read_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    """The OCR timeout is clipped to the time left before the read's deadline.

    A run that hangs then ends with `PdfProcessError` cause ``deadline``, not after the full
    OCR timeout; a read already past its deadline starts no OCR run at all.
    """
    timeouts: list[float] = []

    def run(
        command: list[str], **kwargs: float | bytes | bool
    ) -> "subprocess.CompletedProcess[bytes]":
        if command[0] != _FAKE:
            return _REAL_RUN(command, capture_output=True, check=False, timeout=5)
        timeout = kwargs.get("timeout")
        assert isinstance(timeout, float)
        timeouts.append(timeout)
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(module.shutil, "which", lambda _: _FAKE)
    monkeypatch.setattr(module.subprocess, "run", run)
    options = PdfTableOptions(ocr_timeout=600, deadline_s=60)
    with pytest.raises(PdfProcessError, match="deadline of 60 s") as late:
        read_pdf_tables(rasterised(table_pdf("ruled")), options)
    assert late.value.cause == "deadline"
    assert timeouts
    assert 0 < timeouts[0] < 60
    with pytest.raises(PdfProcessError, match="deadline") as gone:
        module._run([_FAKE], b"", "OCR", options, time.monotonic() - 1)  # noqa: SLF001  # the helper under test
    assert gone.value.cause == "deadline"
    assert len(timeouts) == 1


def test_a_file_the_renderer_refuses_is_a_read_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A header pdfminer accepts and PDFium refuses is a `ReadError`, not PDFium's error."""
    _fake_tesseract(monkeypatch, "")
    with pytest.raises(ReadError, match=r"renderer cannot read page 1 \(MalformedPDFException\)"):
        read_pdf_tables(rasterised(table_pdf("ruled")).replace(b"%PDF", b"%XDF", 1))


def test_the_pixel_caps_are_typed_refusals() -> None:
    """A page that renders past the pixel cap, or a huge image, refuses before rendering."""
    with pytest.raises(PdfTooLargeError, match="pixels, above the cap"):
        read_pdf_tables(rasterised(table_pdf("ruled")), PdfTableOptions(max_pixels=1000))
    image = b"<< /Type /XObject /Subtype /Image /Width 90000 /Height 90000 /ColorSpace "
    image += b"/DeviceGray /BitsPerComponent 8 /Length 1 >>\nstream\n\xff\nendstream"
    pdf = document(
        b"q 612 0 0 792 0 0 cm /Im0 Do Q", resources=b"/XObject << /Im0 6 0 R >>", extra=(image,)
    )
    with pytest.raises(PdfTooLargeError, match="an image has 8100000000 pixels"):
        read_pdf_tables(pdf)


_TABLE_TSV: Final = _tsv(
    [
        [(100, "Parameter", 96.0), (600, "Value", 95.0)],
        [(100, "E0", 99.0), (600, "7112.3", 96.0)],
        [(100, "FWHM", 90.0), (600, "1.234(5)", 95.0)],
    ]
)
"""A canned OCR reading of a small table."""

_SMALL: Final = PdfTableOptions(
    deadline_s=30,
    render_deadline_s=5,
    render_memory_bytes=256 * 2**20,
    max_pixels=10**7,
    max_decoded_bytes=2**20,
)
"""Bounds of a hostile read in the suite: a 5 s render, 256 MiB above the child's start, 1 MiB
decoded, so the bombs can be small (64 MiB) and quick to build."""

_SMALL_ATTACKS: Final = {
    "annotation_dag": ATTACKS["annotation_dag"],
    "pattern_dag": ATTACKS["pattern_dag"],
    "inline_bomb": lambda: inline_bomb(64),
    "untyped_kid": lambda: untyped_kid(64),
    "rectangles": ATTACKS["rectangles"],
    "operator_flood": ATTACKS["operator_flood"],
}
"""Attacks on the render, the inline image, the page tree and the budgets, at small sizes; loops
and oversized fonts, rows and indexes are in test_read_pdf_children."""

_REFUSED_BY: Final[dict[str, type[SpectraFitError]]] = {
    "annotation_dag": PdfProcessError,
    "pattern_dag": PdfProcessError,
    "inline_bomb": PdfTooLargeError,
    "untyped_kid": ReadError,
    "rectangles": PdfTooLargeError,
    "operator_flood": PdfTooLargeError,
}


def test_the_page_render_never_runs_in_the_caller(monkeypatch: pytest.MonkeyPatch) -> None:
    """PDFium renders in a child process: the caller's renderer is never called."""
    import pdfplumber.display  # noqa: PLC0415  # the pdf extra

    scan = rasterised(table_pdf("ruled"))

    def refuse(*_: object, **__: object) -> None:
        pytest.fail("PDFium ran in the calling process")

    monkeypatch.setattr(pdfplumber.display, "get_page_image", refuse)
    _fake_tesseract(monkeypatch, _TABLE_TSV)
    (table,) = read_pdf_tables(scan)
    assert (table.method, table.reason, table.n_rows) == ("ocr", "ocr_engine", 3)


@pytest.mark.parametrize("name", list(_SMALL_ATTACKS))
def test_hostile_pdfs_end_in_a_typed_refusal_within_their_bounds(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Each attack (18 to 40 s, up to 5 GB before the bounds) is refused in bounds.

    Form DAGs in an annotation or a pattern end at the render child's deadline or memory; an
    inline bomb at the inline cap; an untyped kid at the page-tree check; rectangles and a
    repeated form at the content budget.
    """
    _fake_tesseract(monkeypatch, _TABLE_TSV)
    start = time.monotonic()
    with pytest.raises(_REFUSED_BY[name]):
        read_pdf_tables(_SMALL_ATTACKS[name](), _SMALL)
    assert time.monotonic() - start < _SMALL.render_deadline_s + 5


_WATCHED: Final = sys.platform in {"linux", "darwin"}
"""Platforms where the parent reads the child's resident size."""


_ENDLESS: Final = 4 * 2**30
"""Render memory of the deadline case: so much that only the clock stops the endless page."""


@pytest.mark.parametrize(
    ("page", "options", "cause"),
    [
        pytest.param("scan", PdfTableOptions(start_s=0.001), "start", id="start"),
        pytest.param(
            "endless",
            PdfTableOptions(render_deadline_s=1, render_memory_bytes=_ENDLESS),
            "deadline",
            id="deadline",
        ),
        pytest.param(
            "endless",
            PdfTableOptions(render_memory_bytes=16 * 2**20),
            "memory",
            id="memory",
            marks=pytest.mark.skipif(not _WATCHED, reason="no resident-size watchdog here"),
        ),
    ],
)
def test_the_render_child_is_bounded_by_start_deadline_and_memory(
    monkeypatch: pytest.MonkeyPatch,
    page: Literal["scan", "endless"],
    options: PdfTableOptions,
    cause: str,
) -> None:
    """A child past its start budget, its deadline or its memory is killed: typed, with a cause.

    The deadline and memory cases render the annotation DAG, a page PDFium never finishes and
    whose memory only grows, so neither races a render that ends first: a 0.3 s deadline or a
    1 MiB limit on the 300 dpi table raced its 0.3 s render (no raise in 2 of 3 runs, macOS).
    """
    _fake_tesseract(monkeypatch, _TABLE_TSV)
    pdf = rasterised(table_pdf("ruled")) if page == "scan" else ATTACKS["annotation_dag"]()
    with pytest.raises(PdfProcessError) as stopped:
        read_pdf_tables(pdf, options)
    assert stopped.value.cause == cause, f"{stopped.value.cause!r}: {stopped.value}"


def test_a_page_of_many_paths_is_refused_by_the_item_cap() -> None:
    """Paths count against ``max_items`` as glyphs do: 30 000 rectangles over 10 000."""
    with pytest.raises(PdfTooLargeError, match="10000 glyphs, paths and images") as refused:
        read_pdf_tables(rectangles(30_000), PdfTableOptions(max_items=10_000))
    assert "max_items" in refused.value.next_step


def _flood_seconds(kibibytes: int) -> float:
    """Read an operator flood without a content budget under a 1 s deadline, twice: the faster.

    Args:
        kibibytes (int): Size of the flood's innermost form in KiB.

    Returns:
        float: Seconds of the faster read; each must end at the deadline.
    """
    unbounded = PdfTableOptions(max_content_bytes=module.MAX_CONTENT_BYTES_CEILING, deadline_s=1)
    runs: list[float] = []
    for _ in range(2):
        start = time.monotonic()
        with pytest.raises(PdfProcessError, match="deadline of 1 s") as late:
            read_pdf_tables(operator_flood(kibibytes), unbounded)
        runs.append(time.monotonic() - start)
        assert late.value.cause == "deadline"
    return min(runs)


def test_content_runs_count_for_the_whole_document_and_the_deadline_holds() -> None:
    """A repeated form stops at the document's content budget, or at the deadline.

    The budget is 1 MiB, not the 8 MiB default, which took 10 s (31 s under coverage, macOS).
    Without a budget the deadline ends the read with cause ``deadline``: each flood runs past
    60 s when the deadline is 60 s, and four times the work ends under three times the seconds
    of the smaller one. A ratio, not a wall-clock bound, as for the phrases of a
    line: a fixed 3 s bound fails where the child's start alone takes 2 s on a loaded
    runner. The 30 s bound only stops a run that never ends.
    """
    assert PdfTableOptions().max_content_bytes == 8 * 2**20
    budget = PdfTableOptions(max_content_bytes=2**20)
    with pytest.raises(PdfTooLargeError, match="content streams run exceed 1048576") as refused:
        read_pdf_tables(operator_flood(64), budget)
    assert "max_content_bytes" in refused.value.next_step
    small, large = _flood_seconds(16), _flood_seconds(64)
    assert large < 3 * small, (small, large)
    assert large < 30


def test_an_inline_image_over_its_cap_is_refused_before_pdfminer_runs_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pdfminer collects inline data in quadratic time: 2 MiB is refused at the 1 MiB default.

    In process pdfminer's inline reader fails the test if it is called, so the refusal comes
    before pdfminer reads the data, on any machine, loaded or not. The read in the child gives the
    same refusal.
    """
    data = b"\0" * 2**21
    content = b"q 612 0 0 792 0 0 cm BI /W 2048 /H 1024 /BPC 8 /CS /G ID\n" + data + b"\nEI Q"
    pdf = document(zlib.compress(content, 9), content_dict=b"/Filter /FlateDecode")
    with pytest.raises(PdfTooLargeError, match="inline image holds more than 1048576"):
        read_pdf_tables(pdf)

    def never(*_: object) -> tuple[int, bytes]:
        pytest.fail("pdfminer read the inline image data")

    monkeypatch.setattr(PDFContentParser, "get_inline_data", never)
    with pytest.raises(GuardRefusal) as refused:
        guard.read_text(pdf, PdfTableOptions(), time.monotonic() + 60)
    assert refused.value.refusal.kind == "inline_bytes"


def test_a_page_tree_that_pdfium_reads_otherwise_is_refused_before_rendering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A kid without /Type is a page to PDFium, not to pdfminer: no render of an unread page."""
    _fake_tesseract(monkeypatch, _TABLE_TSV)
    with pytest.raises(ReadError, match="page tree has 2 leaves but 1 pages"):
        read_pdf_tables(untyped_kid(1))


_PEAK_SCRIPT: Final = """
import json, resource, sys, time, zlib
from tests import pdf_attacks as a
from tests.pdf_fixtures import document
from spectrafit.errors import SpectraFitError
from spectrafit.reading import PdfTableOptions, read_pdf_tables
import spectrafit.reading._pdf_text, spectrafit.reading._pdf_guard, pdfplumber
base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
def hostile():
    raw = b'BI /W 4096 /H 384 /BPC 8 /CS /G ID\\n' + bytes(4096 * 384) + b'\\nEI'
    flate = zlib.compress(a.deflate_zeros(1024, b' '), 9)
    small = PdfTableOptions(deadline_s=1, max_pixels=10**7, text_memory_bytes=64 * 2**20)
    inline = document(zlib.compress(raw, 9), content_dict=b'/Filter /FlateDecode')
    return {
        'inline_bomb': (a.inline_bomb(512), None),
        'rectangles': (a.rectangles(150_000), None),
        'operator_flood': (a.operator_flood(), None),
        'inline_raw': (inline, None),
        'flate_twice': (document(flate, content_dict=b'/Filter [/FlateDecode /FlateDecode]'), None),
        'ref_loop': (a.ref_loop(), small),
        'page_loop': (a.page_loop(), small),
        'predictor': (a.predictor_columns(), None),
        'ccitt': (a.ccitt_columns(), small.model_copy(update={'max_pixels': 10**8})),
        'cid_widths': (a.cid_widths(), small),
        'tounicode_range': (a.tounicode_range(), small),
        'xref_index': (a.xref_index(), small),
        'inline_nospace': (a.inline_nospace(), None),
        'tounicode_flood': (
            a.tounicode_flood(32), small.model_copy(update={'max_decoded_bytes': 2**26})
        ),
    }
def glyphs():
    names = ('random', 'line', 'same', 'tall', 'grid')
    return {f'glyphs_{n}': (getattr(a, f'glyphs_{n}')(), None) for n in names}
def many_tables():
    return {'grid_pages': (a.grid_pages(), None)}
vectors = {'hostile': hostile, 'glyphs': glyphs, 'document': many_tables}[sys.argv[1]]()
seconds, errors = {}, {}
for name, (pdf, options) in vectors.items():
    start = time.monotonic()
    try:
        read_pdf_tables(pdf, options)
    except SpectraFitError as error:
        errors[name] = str(error)
    seconds[name] = time.monotonic() - start
scale = 1 if sys.platform == 'darwin' else 1024
peak = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - base) * scale
sys.stdout.write(json.dumps({'peak': peak, 'seconds': seconds, 'errors': errors}))
"""
"""Reads attacks in a fresh interpreter, the group named by its argument: ``hostile``, five
attacks at the default caps and nine probes of tests/pdf_attacks.py (1 s deadline and 64 MiB of
text child memory where a probe loops or grows); ``glyphs``, the five floods of 90 000 glyphs at
the default caps; ``document``, twelve pages of a 10 000-cell table at the default caps. The
modules the reader imports are imported before the base is taken, so the peak is that of building
and reading the vectors; the message of each refusal is written beside its seconds."""

_PEAK_BUDGET_S: Final = {
    **dict.fromkeys(
        ["inline_bomb", "rectangles", "operator_flood", "inline_raw", "flate_twice"], 60.0
    ),
    **dict.fromkeys(["ref_loop", "page_loop", "ccitt", "cid_widths"], 4.5),
    **dict.fromkeys(["tounicode_range", "xref_index", "tounicode_flood"], 4.5),
    **dict.fromkeys(["predictor", "inline_nospace"], 60.0),
    **dict.fromkeys([f"glyphs_{n}" for n in ("random", "line", "same", "tall", "grid")], 60.0),
    "grid_pages": 60.0,
}
"""Seconds each vector may take: a vector under the 1 s deadline that deadline, the 0.5 s kill
grace and 3 s for the child's start (or it ends earlier at a cap or a memory limit); a vector
read at the default caps and the 120 s default deadline (the first five, the glyph floods,
``predictor``, ``inline_nospace`` and the twelve tables of ``grid_pages``) 60 s, as its claim is
memory and its cap, not time: on a loaded machine the child's start alone can take 2 s."""


class _PeakResult(BaseModel):
    """What `_PEAK_SCRIPT` writes.

    Attributes:
        peak (int): The caller's peak RSS rise in bytes.
        seconds (dict[str, float]): Seconds of each vector.
        errors (dict[str, str]): The message of each vector that was refused.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    peak: int
    seconds: dict[str, float]
    errors: dict[str, str]


def _caller_peak(group: str) -> _PeakResult:
    """Read a group of `_PEAK_SCRIPT` in a fresh interpreter: its peak RSS rise and seconds.

    Args:
        group (str): ``hostile``, ``glyphs`` or ``document``.

    Returns:
        _PeakResult: The caller's peak rise in bytes, each vector's seconds and refusals.
    """
    run = subprocess.run(  # noqa: S603  # this interpreter, a fixed script
        [sys.executable, "-c", _PEAK_SCRIPT, group],
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
        cwd=Path(__file__).resolve().parents[1],
    )
    return _PeakResult.model_validate_json(run.stdout)


@pytest.mark.skipif(sys.platform == "win32", reason="resource is POSIX only")
def test_the_caller_peak_memory_stays_bounded_at_the_default_caps() -> None:
    """Every hostile file raises the caller's peak RSS by < 256 MiB, in its time budget.

    A fresh interpreter, so the peak belongs to these reads alone. The parser and the renderer
    run in children, so the caller only holds the bytes and the replies. Each
    vector ends within its time of `_PEAK_BUDGET_S`: 4.5 s under the 1 s deadline, else 60 s.
    """
    result = _caller_peak("hostile")
    peak, seconds = result.peak, result.seconds
    assert peak < 256 * 2**20
    assert set(seconds) == {n for n in _PEAK_BUDGET_S if not n.startswith(("glyphs_", "grid_"))}
    late = {n: t for n, t in seconds.items() if t >= _PEAK_BUDGET_S[n]}
    assert late == {}


@pytest.mark.skipif(sys.platform == "win32", reason="resource is POSIX only")
def test_the_caller_peak_memory_stays_small_for_a_glyph_flood() -> None:
    """Pages of 90 000 glyphs raise the caller's peak RSS by < 96 MiB, each within 60 s.

    The text child builds the tables, so the caller never decodes the glyphs (172 MiB for one
    such page) nor builds their lines and phrases (up to 103 MiB more); it holds only a table.
    The peak is about 35 MiB on macOS, nearly all of it building the five PDFs; reading them
    adds well under 1 MiB, and any page that crossed as glyphs again would add 172 MiB. A test
    apart from the other hostile files, so the two fresh interpreters run in parallel.
    """
    result = _caller_peak("glyphs")
    peak, seconds = result.peak, result.seconds
    assert peak < 96 * 2**20
    assert set(seconds) == {n for n in _PEAK_BUDGET_S if n.startswith("glyphs_")}
    late = {n: t for n, t in seconds.items() if t >= _PEAK_BUDGET_S[n]}
    assert late == {}


@pytest.mark.skipif(sys.platform == "win32", reason="resource is POSIX only")
def test_the_caller_peak_memory_stays_bounded_across_the_tables_of_a_document() -> None:
    """Twelve pages of a 10 000-cell table raise the caller's peak RSS by < 96 MiB.

    Each table is at the default cell cap, so only the document cap stops them: at about
    1.1 KiB a cell the caller would hold some 130 MiB of tables (15 such pages added 168 MiB
    before the cap). The text child refuses on page 11 with 110 000 cells, so the caller
    receives none; the message proves the document cap, not another limit, ended the read.
    """
    result = _caller_peak("document")
    assert result.peak < 96 * 2**20
    assert set(result.seconds) == {n for n in _PEAK_BUDGET_S if n.startswith("grid_")}
    assert result.seconds["grid_pages"] < _PEAK_BUDGET_S["grid_pages"]
    expected = "the tables up to page 11 have 110000 cells, above the document cap of 100000"
    assert result.errors["grid_pages"].startswith(expected)


_BOMB: Final = zlib.compress(b" " * 2**24, 9)
"""16 MiB of blanks deflated once: a Flate bomb against a 1 MiB budget."""

_BIG_IMAGE: Final = (
    b"<< /Type /XObject /Subtype /Image /Width 90000 /Height 90000 /ColorSpace /DeviceGray "
    b"/BitsPerComponent 8 /Length 1 >>\nstream\n\xff\nendstream"
)

_GUARD: Final = PdfTableOptions(
    max_decoded_bytes=2**20,
    max_content_bytes=2**20,
    max_inline_bytes=2**19,
    max_items=10_000,
    max_pixels=10**7,
)
"""Small caps for the guard in process: each refusal below costs megabytes, not gigabytes."""

GUARD_REFUSALS: Final[dict[str, tuple[Callable[[], bytes], RefusalKind]]] = {
    "flate-bomb": (lambda: document(_BOMB, content_dict=b"/Filter /FlateDecode"), "decoded_bytes"),
    "inline-bomb": (lambda: inline_bomb(64), "decoded_bytes"),
    "operator-flood": (lambda: operator_flood(64), "content_bytes"),
    "inline-8ID": (lambda: _INLINE_8ID, "inline_bytes"),
    "deep-forms": (lambda: _forms(40, 2, b""), "form_depth"),
    "rectangles": (lambda: rectangles(30_000), "items"),
    "image-pixels": (
        lambda: document(b"q 1 0 0 1 0 0 cm /Im0 Do Q", resources=_IM0, extra=(_BIG_IMAGE,)),
        "image_pixels",
    ),
    "predictor-columns": (predictor_columns, "decode_params"),
    "ccitt-columns": (ccitt_columns, "decode_params"),
    "predictor-bits": (
        lambda: _predictor(b"/Columns 1 /BitsPerComponent 120000000"),
        "decode_params",
    ),
    "page-box": (lambda: document(b"", media_box=b"0 0 1" + b"0" * 400 + b".0 792"), "page_box"),
    "corrupt-chain": (
        lambda: document(b"garbage", content_dict=b"/Filter [/FlateDecode /ASCIIHexDecode]"),
        "chain_corrupt",
    ),
    "gs-loop": (
        lambda: document(b"/GS0 gs", resources=b"/ExtGState << /GS0 6 0 R >>", extra=(b"6 0 R",)),
        "nesting",
    ),
}
"""Every refusal of the guard that ends without a loop, read in this process, where coverage and
mutation see the guard (in the reader it runs in the text child)."""


def _predictor(parms: bytes) -> bytes:
    """Return a page whose content stream has the given predictor decode parameters.

    Args:
        parms (bytes): The entries of ``/DecodeParms`` besides ``/Predictor 12``.

    Returns:
        bytes: The PDF.
    """
    data = zlib.compress(b"\x00" + b"0 0 1 1 re f ", 9)
    entries = b"/Filter /FlateDecode /DecodeParms << /Predictor 12 %s >>" % parms
    return document(data, content_dict=entries)


_RESOLVE_LIMIT: Final = 10_000
"""Reference lookups one in-process guard read may make: the refusals above make 4 to 37."""


def _bound_resolve(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test once pdfminer's references are looked up more than `_RESOLVE_LIMIT` times.

    In process no deadline stops a loop the guard lost its bound on (the reference loop
    ``gs-loop`` without the hop limit), so the test fails instead of hanging.

    Args:
        monkeypatch (pytest.MonkeyPatch): Wraps ``PDFObjRef.resolve``.
    """
    real = PDFObjRef.resolve
    looked = [0]

    def counted(self: PDFObjRef, default: object = None) -> object:
        looked[0] += 1
        if looked[0] > _RESOLVE_LIMIT:
            pytest.fail(f"the guard looked up more than {_RESOLVE_LIMIT} references")
        return real(self, default)

    monkeypatch.setattr(PDFObjRef, "resolve", counted)


@pytest.mark.parametrize("name", list(GUARD_REFUSALS))
def test_the_guard_in_process_refuses_with_its_kind(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each bound of the guard raises its typed refusal in this process too, without a hang."""
    _bound_resolve(monkeypatch)
    build, kind = GUARD_REFUSALS[name]
    with pytest.raises(GuardRefusal) as refused:
        guard.read_text(build(), _GUARD, time.monotonic() + 60)
    assert refused.value.refusal.kind == kind


def test_the_guard_checks_the_deadline_while_it_checks_every_object() -> None:
    """A cross-reference stream naming a million objects ends at the deadline, in time."""
    start = time.monotonic()
    with pytest.raises(GuardRefusal) as late:
        guard.read_text(xref_index(1_000_000), PdfTableOptions(), start + 0.3)
    assert late.value.refusal.kind == "deadline"
    assert time.monotonic() - start < 2


def test_the_guard_compares_the_leaves_with_the_pages_by_object() -> None:
    """One untyped leaf and one typed page are one each, not the same: no match."""
    layer = guard.read_text(untyped_leaf(), PdfTableOptions(), time.monotonic() + 60)
    assert (len(layer.pages), layer.leaves, layer.leaves_match) == (1, 1, False)
    layer = guard.read_text(table_pdf("ruled"), PdfTableOptions(), time.monotonic() + 60)
    assert (len(layer.pages), layer.leaves, layer.leaves_match) == (1, 1, True)


def _lzw(data: bytes) -> bytes:
    """LZW-encode up to 250 bytes as literal 9-bit codes: clear, one code a byte, end.

    Args:
        data (bytes): The data.

    Returns:
        bytes: The LZW stream.
    """
    bits = "".join(format(code, "09b") for code in [256, *data, 257])
    bits += "0" * (-len(bits) % 8)
    return int(bits, 2).to_bytes(len(bits) // 8, "big")


def _run_length(data: bytes) -> bytes:
    """Run-length encode as literal runs of at most 128 bytes and an end mark.

    Args:
        data (bytes): The data.

    Returns:
        bytes: The encoded stream.
    """
    runs = [data[i : i + 128] for i in range(0, len(data), 128)]
    return b"".join(bytes([len(run) - 1]) + run for run in runs) + b"\x80"


_TEXT: Final = b"BT /F1 10 Tf 60 700 Td (A) Tj ET"

FILTERS: Final = {
    "lzw": (_lzw(_TEXT), b"/Filter /LZWDecode"),
    "run-length": (_run_length(_TEXT), b"/Filter /RunLengthDecode"),
    "ascii85": (base64.a85encode(_TEXT) + b"~>", b"/Filter /ASCII85Decode"),
    "ascii-hex": (_TEXT.hex().encode() + b">", b"/Filter /ASCIIHexDecode"),
}
"""A content stream in each filter the guard decodes itself besides Flate."""


@pytest.mark.parametrize("name", list(FILTERS))
def test_the_guard_decodes_every_filter_under_its_budget(name: str) -> None:
    """The guard decodes LZW, run-length, ASCII85 and hex and charges them: the text is read."""
    data, entries = FILTERS[name]
    layer = guard.read_text(
        document(data, content_dict=entries), PdfTableOptions(), time.monotonic() + 60
    )
    assert [p.text for p in layer.pages[0].pieces] == ["A"]
    with pytest.raises(GuardRefusal) as refused:
        guard.read_text(
            document(data, content_dict=entries),
            PdfTableOptions(max_decoded_bytes=8),
            time.monotonic() + 60,
        )
    assert refused.value.refusal.kind == "decoded_bytes"


@pytest.mark.parametrize("name", list(FOREIGN_LAYERS))
def test_the_text_child_reads_every_foreign_layer_as_the_guard_does(name: str) -> None:
    """The child's page tables equal those built in process for every foreign layer.

    In process the same `read_tables` runs, so coverage and mutation see the table building that
    the reader runs in the child.
    """
    prefix, resources, extra, suffix, _ = FOREIGN_LAYERS[name]
    pdf, options = table_pdf("ruled", prefix, resources, *extra, suffix=suffix), PdfTableOptions()
    here = text_child.read_tables(pdf, options, time.monotonic() + 60)
    there = text_child.read_text_layer(pdf, options, time.monotonic() + 60)
    assert there.model_dump_json() == here.model_dump_json()
    (page,) = here.pages
    assert page.table is not None
    assert page.table.method == "ocr"


def test_memory_and_recursion_failures_are_typed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Out of memory is `PdfProcessError` (cause memory), too deep nesting a `ReadError`."""
    for failure, kind, text in (
        (MemoryError(), PdfProcessError, "ran out of memory"),
        (RecursionError(), ReadError, "nests its objects deeper"),
    ):

        def fail(*_: object, failure: BaseException = failure) -> list[PdfTable]:
            raise failure

        monkeypatch.setattr(module, "_tables", fail)
        with pytest.raises(kind, match=text):
            read_pdf_tables(table_pdf("ruled"))


def test_a_stamped_scan_goes_to_ocr(monkeypatch: pytest.MonkeyPatch) -> None:
    """A scan with a visible stamp line has a text layer but no table there: OCR reads it."""
    _fake_tesseract(monkeypatch, _TABLE_TSV)
    stamp = b"BT /F1 8 Tf 60 20 Td (Downloaded from example.org on 1 May 2026) Tj ET"
    pdf = document(b"q 612 0 0 792 0 0 cm /Im0 Do Q\n" + stamp, resources=_IM0, extra=(_IMAGE,))
    (table,) = read_pdf_tables(pdf)
    assert (table.method, table.reason, table.n_rows) == ("ocr", "ocr_engine", 3)
    assert table.engine is not None


def test_the_image_cover_is_the_union_of_overlapping_clipped_boxes() -> None:
    """Two boxes that overlap and stick out of the crop box cover their union inside it."""
    crop = (0.0, 0.0, 100.0, 100.0)
    boxes = [(-10.0, -10.0, 60.0, 60.0), (40.0, 40.0, 120.0, 120.0)]
    assert guard._cover(boxes, crop) == pytest.approx(0.68)  # noqa: SLF001  # the helper under test
    assert guard._cover([(200.0, 200.0, 300.0, 300.0)], crop) == 0.0  # noqa: SLF001  # the helper under test


def test_a_scan_of_strips_with_a_stamp_goes_to_ocr(monkeypatch: pytest.MonkeyPatch) -> None:
    """Five image strips that tile the page are one scan: a stamp line does not keep it from OCR."""
    _fake_tesseract(monkeypatch, _TABLE_TSV)
    stamp = b"BT /F1 8 Tf 60 20 Td (Downloaded from example.org on 1 May 2026) Tj ET"
    pdf = document(_STRIPS + stamp, resources=_IM0, extra=(_IMAGE,))
    (table,) = read_pdf_tables(pdf)
    assert (table.method, table.reason, table.n_rows) == ("ocr", "ocr_engine", 3)


def test_a_figure_page_needs_no_ocr_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    """A table beside a figure, and a figure page without a table, read without tesseract."""
    monkeypatch.setattr(module.shutil, "which", lambda _: None)
    figure = b"q 300 0 0 200 60 40 cm /Im0 Do Q\n"
    (table,) = read_pdf_tables(table_pdf("ruled", figure, _IM0, _IMAGE))
    assert table.method == "text"
    caption = b"BT /F1 10 Tf 60 30 Td (Figure 1. Spectra.) Tj ET"
    assert read_pdf_tables(document(figure + caption, resources=_IM0, extra=(_IMAGE,))) == ()


def test_the_engine_record_hashes_the_language_data(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The recorded SHA-256 is that of the eng.traineddata the engine names."""
    data = b"not really trained data"
    (tmp_path / "eng.traineddata").write_bytes(data)
    _fake_tesseract(monkeypatch, _TABLE_TSV, data=tmp_path)
    (table,) = read_pdf_tables(rasterised(table_pdf("ruled")))
    assert table.engine == module.OcrEngine(
        name="tesseract",
        version="9.9.9",
        language="eng",
        data_sha256=hashlib.sha256(data).hexdigest(),
    )


def test_a_blank_page_that_renders_past_the_cap_at_the_ocr_resolution_is_refused() -> None:
    """The guard sizes the page at 72 dpi; the render at the OCR resolution can be far larger."""
    options = PdfTableOptions(max_pixels=10**6, resolution=300)
    with pytest.raises(PdfTooLargeError, match=r"page 1 renders to 8417550 pixels, above the cap"):
        read_pdf_tables(document(b""), options)


def test_an_unexpected_parser_failure_is_a_read_error_that_keeps_its_cause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Any other exception of the parser on untrusted bytes is typed as an unreadable PDF."""
    failure = ValueError("the parser tripped")

    def fail(*_: object) -> list[PdfTable]:
        raise failure

    monkeypatch.setattr(module, "_tables", fail)
    with pytest.raises(ReadError, match="not a readable PDF") as caught:
        read_pdf_tables(table_pdf("ruled"))
    assert caught.value.__cause__ is failure


def _ledger() -> "guard._PageLedger":
    """Give the counters and marks of one page with generous bounds.

    Returns:
        guard._PageLedger: An empty page.
    """
    work = guard._Work(  # noqa: SLF001  # the bounds of one read
        decoded=guard.Budget(limit=1000),
        content=guard.Budget(limit=1000, kind="content_bytes"),
        deadline=time.monotonic() + 60,
        max_pixels=1000,
        max_inline=1000,
    )
    return guard._PageLedger(max_items=10, work=work)  # noqa: SLF001  # the page's marks


def _drawn_visibly(mode: int, *states: tuple[float | None, float | None]) -> bool:
    """Draw one black glyph after the graphics states and ask whether it counts as visible.

    Returns:
        bool: True if the glyph is not hidden.
    """
    ledger = _ledger()
    for fill, stroke in states:
        ledger.set_alpha(fill, stroke)
    ledger.set_mode(mode)
    state = PDFGraphicState()
    ledger.note_string(PREDEFINED_COLORSPACE["DeviceGray"], state)
    char = cast("LTChar", SimpleNamespace(graphicstate=state))  # only its state is read
    return not ledger.hidden(char)


@pytest.mark.parametrize(
    ("mode", "states", "visible"),
    [
        (0, [], True),
        (0, [(None, None)], True),
        (0, [(0.5, None)], True),
        (0, [(0.0, None)], False),
        (0, [(0.0, None), (1.0, None)], False),
        (0, [(None, 0.0)], True),
        (1, [], True),
        (1, [(None, 0.5)], True),
        (1, [(None, 0.0)], False),
        (1, [(None, 0.0), (None, 1.0)], False),
        (1, [(0.0, None)], True),
        (2, [(0.0, None)], True),
        (2, [(0.0, 0.0)], False),
        (3, [], False),
    ],
)
def test_text_is_hidden_exactly_when_every_way_it_paints_is_transparent(
    mode: int, states: list[tuple[float | None, float | None]], *, visible: bool
) -> None:
    """An alpha of 0 hides the fill or the stroke for the rest of the page; another does not."""
    assert _drawn_visibly(mode, *states) is visible


@pytest.mark.parametrize(
    ("box", "usable"),
    [
        ((100.0, 0.0, 200.0, 50.0), True),
        ((10.0, 10.0, 10.0, 50.0), False),
        ((10.0, 10.0, 50.0, 10.0), False),
        ((10.0, 10.0, 50.0, 5.0), False),
        ((50.0, 10.0, 10.0, 60.0), False),
        ((10.0, 10.0, float("inf"), 50.0), False),
        ((float("nan"), 10.0, 20.0, 50.0), False),
    ],
)
def test_an_image_without_a_usable_box_marks_the_page(
    box: tuple[float, float, float, float], *, usable: bool
) -> None:
    """Text under an image is judged by its box, so a box without area or not finite is unknown."""
    ledger = _ledger()
    ledger.image(box)
    assert (ledger.images == [box], ledger.unknown_image) == (usable, not usable)


@pytest.mark.parametrize(
    ("data", "stop", "end"),
    [
        (b"EI ", 100, 0),
        (b"abEI\nQ", 100, 2),
        (b"ab", 100, 2),
        (b"abE", 100, 3),
        (b"abEI", 100, 4),
        (b"abEI", 3, 4),
        (b"abcdEI ", 2, 2),
        (b"ExEI ", 100, 2),
        (b"EIxEI Q", 100, 3),
        (b"EI x", 100, 0),
    ],
)
def test_inline_image_data_ends_where_pdfminer_ends_it(data: bytes, stop: int, end: int) -> None:
    """``EI`` and white space end the data; a byte looked at that did not match is used up."""
    assert guard._inline_end(data, 0, b"EI", stop) == end  # noqa: SLF001  # the length bound


@pytest.mark.parametrize(
    ("entry", "alpha"), [(0, 0.0), (0.5, 0.5), (None, None), (b"0", None), ([0], None)]
)
def test_a_graphics_state_alpha_counts_only_when_it_is_a_number(
    entry: object, alpha: float | None
) -> None:
    """A malformed ``/ca`` is ignored, not an error."""
    assert guard._alpha(entry) == alpha  # noqa: SLF001  # one entry of a graphics state


def test_a_late_ocr_run_names_the_deadline_and_the_option_that_raises_it() -> None:
    """The refusal carries the cause, the limit and what to change."""
    with pytest.raises(PdfProcessError) as late:
        module._late(PdfTableOptions(deadline_s=7.0), "the OCR run")  # noqa: SLF001  # one refusal
    assert late.value.cause == "deadline"
    assert "7 s" in late.value.problem
    assert "PdfTableOptions.deadline_s" in late.value.next_step


@pytest.mark.parametrize("match", [True, False])
def test_the_text_child_reports_whether_the_page_tree_matches_the_pages(
    monkeypatch: pytest.MonkeyPatch, *, match: bool
) -> None:
    """The parent refuses a page PDFium would render unread, so this answer has to arrive."""
    layer = guard.TextLayer(pages=(), leaves=3, leaves_match=match)
    monkeypatch.setattr(text_child, "read_tables", lambda *_: layer)
    (head,) = text_child.answer(text_child.TextRequest(options=_GUARD, seconds=60), b"%PDF")
    reply = text_child.TextReply.model_validate_json(head)
    assert (reply.status, reply.pages, reply.leaves, reply.leaves_match) == ("read", 0, 3, match)
