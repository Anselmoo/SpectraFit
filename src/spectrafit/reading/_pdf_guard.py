"""Bounded text-layer reading of untrusted PDFs with pdfminer.six.

`read_text` runs in the text child (`spectrafit.reading._pdf_text`), which holds the
process to a deadline, a CPU and a memory limit, because pdfminer has loops no hook below
reaches (a reference to itself, a font range of millions of codes). The caller imports this
module only to learn whether the ``pdf`` extra is installed, so pdfminer.six is imported at the
top here. pdfminer has no limits of its own; the bounds below hold without subclassing or
patching its classes: the parser, the document, the interpreter and the device of one read get
wrapped methods on the instance. Each bound raises `GuardRefusal` with a typed `Refusal`, which
the caller turns into a `PdfTooLargeError` (a cap), a `ReadError` or a `PdfProcessError` (the
deadline):

- decoded bytes: every stream's filter chain is decoded once under the document's budget
  before pdfminer decodes it, when the parser meets the stream or, in an encrypted document,
  when the document hands it out with its object number; so a few kB of nested Flate cannot
  inflate to GBs; inline images are checked the same way when a page draws them;
- decode parameters: a row of more bytes (``/Columns`` times ``/Colors`` times the bytes of
  ``/BitsPerComponent``) than ``max_pixels`` is refused before pdfminer sizes its buffers by
  it;
- content bytes: every content stream a page runs, forms included each time they run, counts
  against one budget for the whole document (``max_content_bytes``), each run at least
  `_RUN_CHARGE` bytes; pdfminer runs about 0.3 MB of cheap operators a second, so the
  budget bounds the work of a page that repeats a form or a tiny operator;
- inline images: a content stream whose inline image data is longer than
  ``max_inline_bytes`` is refused before pdfminer runs it; the data is found as pdfminer's
  tokenizer finds it, ``8ID`` included;
- form nesting: a form XObject deeper than `MAX_FORM_DEPTH` is refused;
- layout items: a page with more glyphs, paths and images than ``max_items`` is refused while
  it is interpreted;
- deadline: every operand, glyph, path, image, content run, object of the stream check and
  node of the page tree checks the read's wall-clock deadline;
- references: the guard's own lookups follow at most `_HOPS` references in a row;
- pages: only the first ``max_pages + 1`` pages are built before the page cap is checked;
- before PDFium renders a page for OCR, every stream of the document is checked and an image
  larger than ``max_pixels`` is refused; the page tree's leaves, the pages PDFium renders, must
  be pdfminer's pages, the same objects in the same order.

The device also records what counts as OCR made by someone else: the box of every image on the page
(or that one has no finite box), and for every glyph whether it is drawn
visibly: render modes 3 and 7, white fill or stroke (gray, RGB and CMYK in their device,
calibrated and ICC-based spaces, and no ink in a Separation or DeviceN space), an alpha of 0 set
by a graphics state (sticky to the end of the page, so it may flag more than it must) and glyphs
outside the CropBox count as not visible.
"""

import bisect
import io
import itertools
import math
import re
import time
import types
import zlib
from collections.abc import Iterable, Iterator, Sequence
from typing import Final, Literal

import numpy as np
from pdfminer.ascii85 import ascii85decode, asciihexdecode
from pdfminer.converter import PDFPageAggregator
from pdfminer.layout import LTChar, LTContainer, LTItem
from pdfminer.lzw import LZWDecoder
from pdfminer.pdfcolor import PDFColorSpace
from pdfminer.pdfdocument import PDFDocument
from pdfminer.pdfexceptions import PDFObjectNotFound
from pdfminer.pdffont import PDFFont
from pdfminer.pdfinterp import (
    PDFGraphicState,
    PDFPageInterpreter,
    PDFResourceManager,
    PDFStackT,
    PDFTextState,
)
from pdfminer.pdfpage import PDFPage
from pdfminer.pdfparser import PDFParser
from pdfminer.pdftypes import (
    LITERALS_ASCII85_DECODE,
    LITERALS_ASCIIHEX_DECODE,
    LITERALS_FLATE_DECODE,
    LITERALS_LZW_DECODE,
    LITERALS_RUNLENGTH_DECODE,
    PDFObjRef,
    PDFStream,
    int_value,
    stream_value,
)
from pdfminer.psparser import LIT, PSKeyword, literal_name
from pdfminer.runlength import rldecode
from pdfminer.utils import MATRIX_IDENTITY, Matrix, PathSegment
from pydantic import BaseModel, ConfigDict, PrivateAttr

from spectrafit.reading._pdf_refusal import MAX_FORM_DEPTH, GuardRefusal, Refusal
from spectrafit.reading._pdf_text import PageText, TextLayer
from spectrafit.reading.pdf_tables import SCAN_COVER, PdfTableOptions, _Piece

INVISIBLE_MODES: Final = frozenset({3, 7})
"""Text render modes that paint nothing: 3 (invisible) and 7 (clip only)."""

_FILL_MODES: Final = frozenset({0, 2, 4, 6})
_STROKE_MODES: Final = frozenset({1, 2, 5, 6})

_COVER_IMAGES: Final = 64
"""The largest images whose union gives a page's image cover; more only add to it."""

_RUN_CHARGE: Final = 256
"""Content bytes charged at least for one run of a content stream (its setup costs)."""

_FLATE_CHUNK: Final = 1024
"""Compressed bytes fed to the inflater at a time, so a corrupt tail loses little output."""

_FLATE_STEP: Final = 2**20
"""Most output one inflate call may give; zlib sizes its buffer to the cap it is given."""

_FLATE_RATIO: Final = 1032
"""Largest expansion of deflate; a corrupt chunk is charged as if it reached it."""

_RUN_LENGTH_RATIO: Final = 128
"""Largest expansion of run-length decoding."""

_TREE_DEPTH: Final = 64
"""Deepest page tree walked when the leaves are counted."""

_HOPS: Final = 32
"""Most references the guard's own lookups follow in a row; pdfminer's ``resolve1`` follows a
reference to itself for ever."""

_END: Final = rb"(?=[#/%\[\]()<>{}\s]|\Z)"
"""What ends a keyword for pdfminer's tokenizer: a delimiter, white space or the end."""

_INLINE_BEGIN: Final = re.compile(rb"BI" + _END)
"""Every ``BI`` that may be the keyword; more than the tokenizer finds, never fewer."""

_INLINE_DATA: Final = re.compile(rb"(?:(?<=[\[\]()<>{}\s])|\A)(?:[+-]?[0-9.]*)ID" + _END)
"""Every ``ID`` that may be the keyword: after a delimiter, white space or a number (``8ID`` is
the number 8 and ``ID`` to the tokenizer, ``/8ID`` one name)."""

_A85: Final = re.compile(rb"A85|ASCII85Decode")
"""An inline image dictionary that may name ASCII85 first, whose data pdfminer ends at ``~>``."""

_WHITE_UP: Final = frozenset({"DeviceGray", "DeviceRGB", "CalGray", "CalRGB"})
"""Colour spaces whose white is all components at 1."""

_NO_INK: Final = frozenset({"DeviceCMYK", "Separation", "DeviceN"})
"""Colour spaces whose white is all components at 0 (no ink)."""

_ROW: Final = ("Columns", "Colors", "BitsPerComponent")
"""The decode parameters that size a row of a predictor or CCITT filter."""

_ICC_INKS: Final = 4
"""Components of an ICC-based CMYK space; 1 and 3 are gray and RGB."""

type Box = tuple[float, float, float, float]
"""``(x0, y0, x1, y1)`` in PDF user space, y up."""


class Budget(BaseModel):
    """Bytes counted so far against a limit.

    Attributes:
        limit (int): Largest number of bytes.
        kind (Literal['decoded_bytes', 'content_bytes']): The refusal past the limit.
        _used (int): Bytes charged so far.
        _checked (dict[int, PDFStream]): The streams already decoded under this budget, by
            identity; held so that an identity is not reused.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    limit: int
    kind: Literal["decoded_bytes", "content_bytes"] = "decoded_bytes"
    _used: int = PrivateAttr(default=0)
    _checked: dict[int, PDFStream] = PrivateAttr(default_factory=dict)

    @property
    def left(self) -> int:
        """Bytes left before the limit."""
        return self.limit - self._used

    def charge(self, size: int) -> None:
        """Count bytes and refuse when the limit is passed.

        Args:
            size (int): Bytes to add.

        Raises:
            GuardRefusal: If the total exceeds the limit.
        """
        self._used += size
        if self._used > self.limit:
            raise GuardRefusal(Refusal(kind=self.kind))

    def first_time(self, stream: PDFStream) -> bool:
        """Note a stream as checked; held so that its identity is not reused.

        Args:
            stream (PDFStream): The stream.

        Returns:
            bool: False if it was checked before.
        """
        if id(stream) in self._checked:
            return False
        self._checked[id(stream)] = stream
        return True


class _Work(BaseModel):
    """The document-wide bounds of one read: decoded and content bytes, and the deadline.

    Attributes:
        decoded (Budget): Decoded stream bytes.
        content (Budget): Content-stream bytes run.
        deadline (float): The end on the ``time.monotonic`` clock.
        max_pixels (int): The pixel cap of an image, and of the samples of a decoded row.
        max_inline (int): The cap on the data of one inline image.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    decoded: Budget
    content: Budget
    deadline: float
    max_pixels: int
    max_inline: int

    def check_time(self) -> None:
        """Refuse when the read is past its deadline.

        Raises:
            GuardRefusal: Kind ``deadline``.
        """
        if time.monotonic() > self.deadline:
            raise GuardRefusal(Refusal(kind="deadline"))


class _PageLedger(BaseModel):
    """The counters and marks of the page being interpreted.

    Attributes:
        max_items (int): The layout-item cap.
        work (_Work): The document bounds.
        _items (int): Glyphs, paths and images drawn so far.
        _mode (int): The text render mode of the current string.
        _fill_alpha_zero (bool): A graphics state set the fill alpha to 0.
        _stroke_alpha_zero (bool): A graphics state set the stroke alpha to 0.
        _hidden (dict[int, tuple[PDFGraphicState, bool]]): Per string's graphics state, by
            identity: the state, held so that its identity is not reused, and whether its glyphs
            are not drawn visibly.
        _images (list[Box]): The boxes of the images drawn.
        _unknown_image (bool): An image had no finite box.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_items: int
    work: _Work
    _items: int = PrivateAttr(default=0)
    _mode: int = PrivateAttr(default=0)
    _fill_alpha_zero: bool = PrivateAttr(default=False)
    _stroke_alpha_zero: bool = PrivateAttr(default=False)
    _hidden: dict[int, tuple[PDFGraphicState, bool]] = PrivateAttr(default_factory=dict)
    _images: list[Box] = PrivateAttr(default_factory=list)
    _unknown_image: bool = PrivateAttr(default=False)

    def item(self) -> None:
        """Count one glyph, path or image and check the deadline.

        Raises:
            GuardRefusal: If the page draws more than ``max_items``.
        """
        self._items += 1
        if self._items > self.max_items:
            raise GuardRefusal(Refusal(kind="items"))
        self.work.check_time()

    def set_mode(self, mode: int) -> None:
        """Note the render mode of the string being drawn.

        Args:
            mode (int): The text render mode.
        """
        self._mode = mode

    def set_alpha(self, fill: float | None, stroke: float | None) -> None:
        """Note an alpha of 0 set by a graphics state; it stays to the end of the page.

        Args:
            fill (float | None): ``/ca``, if the state sets it.
            stroke (float | None): ``/CA``, if the state sets it.
        """
        self._fill_alpha_zero = self._fill_alpha_zero or (fill is not None and fill <= 0)
        self._stroke_alpha_zero = self._stroke_alpha_zero or (stroke is not None and stroke <= 0)

    def note_string(self, ncs: PDFColorSpace, state: PDFGraphicState) -> None:
        """Note whether the glyphs of a string are drawn visibly.

        Args:
            ncs (PDFColorSpace): The fill colour space.
            state (PDFGraphicState): The string's copy of the graphics state.
        """
        fills = self._mode in _FILL_MODES
        strokes = self._mode in _STROKE_MODES
        filled = fills and not self._fill_alpha_zero and not _white(ncs, state.ncolor)
        stroked = strokes and not self._stroke_alpha_zero and not _white(state.scs, state.scolor)
        self._hidden[id(state)] = (state, not (filled or stroked))

    def hidden(self, char: LTChar) -> bool:
        """Tell whether a glyph was drawn not visibly (unknown counts as hidden).

        Args:
            char (LTChar): The glyph.

        Returns:
            bool: True if its string was not drawn visibly.
        """
        noted = self._hidden.get(id(char.graphicstate))
        return noted is None or noted[0] is not char.graphicstate or noted[1]

    def image(self, box: Box) -> None:
        """Note the box of an image; a box that is not finite marks the page.

        Args:
            box (Box): The image's box.
        """
        if all(math.isfinite(v) for v in box) and box[2] > box[0] and box[3] > box[1]:
            self._images.append(box)
        else:
            self._unknown_image = True

    @property
    def images(self) -> list[Box]:
        """The boxes of the images drawn on the page."""
        return list(self._images)

    @property
    def unknown_image(self) -> bool:
        """True if an image had no finite box."""
        return self._unknown_image


def _white(space: PDFColorSpace, color: object) -> bool:
    """Tell whether a colour is white.

    Gray and RGB are white at 1 in their device, calibrated and ICC-based spaces; CMYK,
    Separation and DeviceN at 0, no ink. Lab, Indexed and Pattern colours count as visible.

    Args:
        space (PDFColorSpace): The colour space.
        color (object): pdfminer's colour value: a number or a tuple of numbers.

    Returns:
        bool: True for a white colour with as many components as its space.
    """
    values = color if isinstance(color, tuple) else (color,)
    if not all(isinstance(v, int | float) for v in values):
        return False
    numbers = [float(v) for v in values if isinstance(v, int | float)]
    if len(numbers) != space.ncomponents:
        return False
    inks = space.name in _NO_INK or (space.name == "ICCBased" and space.ncomponents == _ICC_INKS)
    if inks:
        return all(v <= 0 for v in numbers)
    if space.name in _WHITE_UP or space.name == "ICCBased":
        return all(v >= 1 for v in numbers)
    return False


def _inflate(data: bytes, budget: Budget, *, last: bool) -> bytes:
    """Inflate Flate data in chunks under the budget.

    Args:
        data (bytes): The compressed bytes.
        budget (Budget): The document budget.
        last (bool): Whether no filter follows; a corrupt stream inside a chain is refused.

    Returns:
        bytes: What inflates before the end or the first corrupt chunk; empty for the last
            stage, whose output is counted but not held.

    Raises:
        GuardRefusal: If a corrupt Flate stage is followed by another filter.
    """
    inflater = zlib.decompressobj()
    out: list[bytes] = []
    for start in range(0, len(data), _FLATE_CHUNK):
        chunk = data[start : start + _FLATE_CHUNK]
        while True:
            try:
                piece = inflater.decompress(chunk, _FLATE_STEP)
            except zlib.error as error:
                if not last:
                    raise GuardRefusal(Refusal(kind="chain_corrupt")) from error
                budget.charge(len(chunk) * _FLATE_RATIO)
                return b"".join(out)
            budget.charge(len(piece))
            if not last:  # the last stage is only counted, never held
                out.append(piece)
            if inflater.eof:
                return b"".join(out)
            chunk = inflater.unconsumed_tail
            if not chunk and len(piece) < _FLATE_STEP:
                break
    return b"".join(out)


def _resolve(obj: object) -> object:
    """Follow references, at most `_HOPS` in a row.

    Args:
        obj (object): An object, maybe a reference.

    Returns:
        object: The object the references lead to.

    Raises:
        GuardRefusal: Kind ``nesting`` for a longer chain or a cycle.
    """
    for _ in range(_HOPS):
        if not isinstance(obj, PDFObjRef):
            return obj
        obj = obj.resolve()
    raise GuardRefusal(Refusal(kind="nesting"))


def _row_bytes(params: object) -> int:
    """Return the bytes of one row a filter's decode parameters ask for, as pdfminer sizes it.

    Args:
        params (object): The ``/DecodeParms`` of one filter, maybe a reference or absent.

    Returns:
        int: ``/Columns`` times ``/Colors`` times the bytes of ``/BitsPerComponent`` (pdfminer's
            defaults 1, 1 and 8 bits); 0 without decode parameters or with entries that are no
            integers.
    """
    found = _resolve(params)
    if not isinstance(found, dict):
        return 0
    entries = [_resolve(found.get(key, 8 if key == "BitsPerComponent" else 1)) for key in _ROW]
    if not all(isinstance(entry, int) for entry in entries):
        return 0
    columns, colors, bits = (max(entry, 0) for entry in entries if isinstance(entry, int))
    return columns * colors * max(-(-bits // 8), 1)


def check_stream(stream: PDFStream, work: _Work) -> None:
    """Decode a stream's filter chain under the budget, before pdfminer or PDFium decodes it.

    Image codecs pdfminer leaves encoded (DCT, JPX, JBIG2) and filters it decodes only on demand
    end the chain; what remains is charged at its size. A filter whose decode parameters ask for
    rows of more bytes than the pixel cap is refused first: pdfminer sizes its predictor and
    CCITT buffers by them whatever the data holds.

    Args:
        stream (PDFStream): The stream, with its object number if it is encrypted.
        work (_Work): The document budget and the pixel cap.

    Raises:
        GuardRefusal: Kind ``decode_params`` for rows over the pixel cap.
    """
    budget = work.decoded
    if stream.rawdata is None or not budget.first_time(stream):
        return
    chain = stream.get_filters()
    for _, params in chain:
        row = _row_bytes(params)
        if row > work.max_pixels:
            raise GuardRefusal(Refusal(kind="decode_params", value=row))
    data = stream.rawdata
    if stream.decipher and stream.objid is not None and stream.genno is not None:
        data = stream.decipher(stream.objid, stream.genno, data, stream.attrs)
    _decode([name for name, _ in chain], data, budget)


def _decode(filters: list[object], data: bytes, budget: Budget) -> None:
    """Decode a filter chain under the budget; the output of the last stage is only counted.

    Args:
        filters (list[object]): The filter names, first applied first.
        data (bytes): The raw (deciphered) stream data.
        budget (Budget): The document budget.
    """
    for position, name in enumerate(filters):
        if name in LITERALS_FLATE_DECODE:
            data = _inflate(data, budget, last=position == len(filters) - 1)
            continue
        if name in LITERALS_LZW_DECODE:
            parts: list[bytes] = []
            for part in LZWDecoder(io.BytesIO(data)).run():
                budget.charge(len(part))
                parts.append(part)
            data = b"".join(parts)
        elif name in LITERALS_RUNLENGTH_DECODE:
            budget.charge(len(data) * _RUN_LENGTH_RATIO)
            data = rldecode(data)
        elif name in LITERALS_ASCII85_DECODE:
            data = ascii85decode(data)
        elif name in LITERALS_ASCIIHEX_DECODE:
            data = asciihexdecode(data)
        else:
            break
    budget.charge(len(data))


def _inline_end(data: bytes, start: int, target: bytes, stop: int) -> int:
    """Return where pdfminer ends inline data that starts at ``start``, as its parser does.

    pdfminer's ``get_inline_data`` looks for the first byte of the target, then checks that the
    next byte is the second one and the one after it white space; a byte checked and not
    matching is consumed, so ``EEI`` hides its ``EI``. This is the same scan, by jumps from one
    first byte to the next.

    Args:
        data (bytes): The content stream.
        start (int): The first byte of the data.
        target (bytes): ``EI``, or ``~>`` for ASCII85 data.
        stop (int): Give up past this index and return it.

    Returns:
        int: The index of the target that ends the data; ``stop`` or ``len(data)`` if none
            does before.
    """
    at = start
    while (found := data.find(target[:1], at, stop)) >= 0:
        second = found + 1
        if second >= len(data):
            return len(data)
        if data[second] != target[1]:
            at = second + 1
            continue
        space = found + 2
        if space >= len(data):
            return len(data)
        if data[space : space + 1].isspace():
            return found
        at = space + 1
    return min(stop, len(data))


def _check_inline(data: bytes, cap: int) -> None:
    """Refuse a content stream with inline image data longer than ``cap`` before pdfminer runs it.

    pdfminer collects inline data by repeated concatenation, so its time grows with the square
    of the length (8 MiB took 17 s and 550 MiB). Every ``ID`` after the first ``BI`` that its
    tokenizer may read as the keyword (`_INLINE_DATA`, ``8ID`` included) starts data three
    bytes on, which ends where pdfminer ends it (`_inline_end`); a dictionary that may name
    ASCII85 is measured to the later of ``EI`` and ``~>``, the two end bytes counted (pdfminer
    keeps ``~>``). An ``ID`` inside data already measured from an earlier one ends where that one
    ends, so each byte is scanned once. The measured length is never below pdfminer's (a
    Hypothesis property in the tests).

    Args:
        data (bytes): The decoded content stream.
        cap (int): The largest inline data in bytes.

    Raises:
        GuardRefusal: If an inline image holds more than ``cap`` bytes.
    """
    begin = _INLINE_BEGIN.search(data)
    if begin is None:
        return
    begins = [m.start() for m in _INLINE_BEGIN.finditer(data)]
    measured: dict[bool, int] = {False: -1, True: -1}
    for found in _INLINE_DATA.finditer(data, begin.end()):
        start = found.end() + 1
        opener = begins[bisect.bisect_left(begins, found.start()) - 1]
        ascii85 = _A85.search(data, opener, found.start()) is not None
        if start <= measured[ascii85]:
            continue
        stop = start + cap + 1
        end = _inline_end(data, start, b"EI", stop)
        if ascii85:
            end = max(end, _inline_end(data, start, b"~>", stop))
        if end + 2 - start > cap:
            raise GuardRefusal(Refusal(kind="inline_bytes"))
        measured[ascii85] = end


def _guard_document(parser: PDFParser, work: _Work) -> PDFDocument:
    """Open a document whose every stream is checked before it is decoded.

    The parser checks a stream as it reads it unless the stream is encrypted; the document
    checks an encrypted one when it hands it out with its object number.

    Args:
        parser (PDFParser): A parser over the bytes.
        work (_Work): The document budget and the pixel cap.

    Returns:
        PDFDocument: The opened document.
    """
    keyword = parser.do_keyword

    def do_keyword(pos: int, token: PSKeyword) -> None:
        keyword(pos, token)
        top = parser.curstack[-1][1] if parser.curstack else None
        if token is parser.KEYWORD_STREAM and isinstance(top, PDFStream) and not top.decipher:
            check_stream(top, work)

    parser.do_keyword = do_keyword
    document = PDFDocument(parser)
    getobj = document.getobj

    def checked_getobj(objid: int) -> object:
        obj = getobj(objid)
        if isinstance(obj, PDFStream):
            check_stream(obj, work)
        return obj

    document.getobj = checked_getobj
    return document


def _alpha(value: object) -> float | None:
    """Return an alpha entry of a graphics state as a number.

    Args:
        value (object): The entry, maybe a reference.

    Returns:
        float | None: The number, or None if absent or not a number.
    """
    number = _resolve(value)
    return float(number) if isinstance(number, int | float) else None


def _interpreter(
    resources: PDFResourceManager, device: PDFPageAggregator, ledger: _PageLedger, depth: int
) -> PDFPageInterpreter:
    """Return an interpreter that bounds form nesting, content bytes and time.

    Args:
        resources (PDFResourceManager): The shared resource manager.
        device (PDFPageAggregator): The page device.
        ledger (_PageLedger): The page counters.
        depth (int): Form nesting depth of this interpreter.

    Returns:
        PDFPageInterpreter: The interpreter.
    """
    interpreter = PDFPageInterpreter(resources, device)
    render, push = interpreter.render_contents, interpreter.push
    work = ledger.work

    def render_contents(
        resources: dict[object, object], streams: Sequence[object], ctm: Matrix = MATRIX_IDENTITY
    ) -> None:
        datas = [stream_value(s).get_data() for s in streams]
        work.content.charge(max(sum(len(d) for d in datas), _RUN_CHARGE))
        for data in datas:
            _check_inline(data, work.max_inline)
        work.check_time()
        render(resources, streams, ctm=ctm)

    def counted_push(obj: PDFStackT) -> None:
        work.check_time()
        push(obj)

    def subinterp() -> PDFPageInterpreter:
        if depth >= MAX_FORM_DEPTH:
            raise GuardRefusal(Refusal(kind="form_depth"))
        child = _interpreter(resources, device, ledger, depth + 1)
        child.parent_stream_ids.update(interpreter.parent_stream_ids)
        return child

    def do_gs(this: PDFPageInterpreter, name: object) -> None:
        # pdfminer ignores gs; read only the two alpha entries
        states = _resolve(this.resources.get("ExtGState")) if this.resources else None
        state = _resolve(states.get(literal_name(name))) if isinstance(states, dict) else None
        if isinstance(state, dict):
            ledger.set_alpha(_alpha(state.get("ca")), _alpha(state.get("CA")))

    interpreter.render_contents = render_contents
    interpreter.push = counted_push
    interpreter.subinterp = subinterp
    # a bound method keeps the argument count pdfminer reads from __code__
    interpreter.do_gs = types.MethodType(do_gs, interpreter)
    return interpreter


def _device(resources: PDFResourceManager, ledger: _PageLedger) -> PDFPageAggregator:
    """Return a page device that counts layout items and notes visibility and images.

    Args:
        resources (PDFResourceManager): The shared resource manager.
        ledger (_PageLedger): The page counters.

    Returns:
        PDFPageAggregator: The device.
    """
    device = PDFPageAggregator(resources, laparams=None)
    render_string, render_char = device.render_string, device.render_char
    render_image, paint_path = device.render_image, device.paint_path
    work = ledger.work

    def string(
        textstate: PDFTextState,
        seq: Iterable[float | bytes],
        ncs: PDFColorSpace,
        graphicstate: PDFGraphicState,
    ) -> None:
        ledger.set_mode(textstate.render)
        ledger.note_string(ncs, graphicstate)
        render_string(textstate, seq, ncs, graphicstate)

    def char(  # noqa: PLR0913, PLR0917  # pdfminer's signature
        matrix: Matrix,
        font: PDFFont,
        fontsize: float,
        scaling: float,
        rise: float,
        cid: int,
        ncs: PDFColorSpace,
        graphicstate: PDFGraphicState,
    ) -> float:
        ledger.item()
        return render_char(matrix, font, fontsize, scaling, rise, cid, ncs, graphicstate)

    def path(
        gstate: PDFGraphicState,
        stroke: bool,  # noqa: FBT001  # pdfminer's signature
        fill: bool,  # noqa: FBT001  # pdfminer's signature
        evenodd: bool,  # noqa: FBT001  # pdfminer's signature
        path: Sequence[PathSegment],
    ) -> None:
        ledger.item()
        paint_path(gstate, stroke, fill, evenodd, path)

    def image(name: str, stream: PDFStream) -> None:
        ledger.item()
        check_stream(stream, work)
        width = int_value(stream.get("Width", stream.get("W", 0)))
        height = int_value(stream.get("Height", stream.get("H", 0)))
        if width * height > work.max_pixels:
            raise GuardRefusal(Refusal(kind="image_pixels", value=max(width * height, 0)))
        figure = device.cur_item
        ledger.image((figure.x0, figure.y0, figure.x1, figure.y1))
        render_image(name, stream)

    device.render_string = string
    device.render_char = char
    device.paint_path = path
    device.render_image = image
    return device


def _chars(item: LTItem) -> Iterator[LTChar]:
    """Yield the characters of a layout item, figures included.

    Args:
        item (LTItem): The item.

    Yields:
        LTChar: Each character.
    """
    if isinstance(item, LTChar):
        yield item
    elif isinstance(item, LTContainer):
        for child in item:
            yield from _chars(child)


def _check_every_stream(document: PDFDocument, work: _Work) -> None:
    """Check every stream of the document and the size of every image before PDFium renders.

    The deadline is checked at every object: a cross-reference stream may name millions of
    objects it does not hold.

    Args:
        document (PDFDocument): The guarded document.
        work (_Work): The pixel cap and the deadline.

    Raises:
        GuardRefusal: If an image has more pixels than ``work.max_pixels``.
    """
    for xref in document.xrefs:
        for objid in xref.get_objids():
            work.check_time()
            try:
                obj = document.getobj(objid)
            except PDFObjectNotFound:
                continue
            if not isinstance(obj, PDFStream) or obj.get("Subtype") is not LIT("Image"):
                continue
            pixels = int_value(obj.get("Width", 0)) * int_value(obj.get("Height", 0))
            if pixels > work.max_pixels:
                raise GuardRefusal(Refusal(kind="image_pixels", value=max(pixels, 0)))


def _leaves(document: PDFDocument, cap: int, work: _Work) -> list[int | None]:
    """Return the page tree's nodes without kids, as PDFium counts pages, up to ``cap + 1``.

    Each leaf is named by the object number of the reference to it, as pdfminer names its
    pages; a leaf given directly, not by reference, has None.

    Args:
        document (PDFDocument): The document.
        cap (int): Stop past this number of leaves.
        work (_Work): The deadline, checked at every node.

    Returns:
        list[int | None]: The leaves in order; ``cap + 1`` of them means more than ``cap``.
    """
    seen: set[int] = set()
    leaves: list[int | None] = []
    stack: list[tuple[object, int]] = [(document.catalog.get("Pages"), 0)]
    while stack and len(leaves) <= cap:
        work.check_time()
        node_ref, depth = stack.pop()
        node = _resolve(node_ref)
        if not isinstance(node, dict) or id(node) in seen or depth > _TREE_DEPTH:
            continue
        seen.add(id(node))
        kids = _resolve(node.get("Kids"))
        if isinstance(kids, list):
            stack.extend((kid, depth + 1) for kid in reversed(kids))
        else:
            leaves.append(node_ref.objid if isinstance(node_ref, PDFObjRef) else None)
    return leaves


def _box(values: Sequence[float], index: int) -> Box:
    """Return a page box as floats, refusing one that is not finite and positive.

    Args:
        values (Sequence[float]): The box entries.
        index (int): 0-based page index, for the message.

    Returns:
        Box: The box with x0 <= x1 and y0 <= y1.

    Raises:
        GuardRefusal: Kind ``page_box`` if the box is not finite or has no area.
    """
    x0, y0, x1, y1 = (float(v) for v in values)
    box = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    area = (box[2] - box[0]) * (box[3] - box[1])
    if not (math.isfinite(area) and area > 0):
        raise GuardRefusal(Refusal(kind="page_box", page=index + 1))
    return box


def _cover(images: list[Box], crop: Box) -> float:
    """Return the share of the crop box covered by the union of the largest images.

    Args:
        images (list[Box]): The image boxes.
        crop (Box): The crop box.

    Returns:
        float: The covered share, 0 to 1.
    """
    clipped = [
        (max(b[0], crop[0]), max(b[1], crop[1]), min(b[2], crop[2]), min(b[3], crop[3]))
        for b in images
    ]
    boxes = sorted(
        (b for b in clipped if b[2] > b[0] and b[3] > b[1]),
        key=lambda b: (b[2] - b[0]) * (b[3] - b[1]),
        reverse=True,
    )[:_COVER_IMAGES]
    if not boxes:
        return 0.0
    xs = np.unique([v for b in boxes for v in (b[0], b[2])])
    ys = np.unique([v for b in boxes for v in (b[1], b[3])])
    covered = np.zeros((len(xs) - 1, len(ys) - 1), dtype=bool)
    # Page-box edges are exact members of xs/ys (not a spectral axis), so a rank lookup suffices.
    xrank = {v: k for k, v in enumerate(xs.tolist())}
    yrank = {v: k for k, v in enumerate(ys.tolist())}
    for x0, y0, x1, y1 in boxes:
        covered[xrank[x0] : xrank[x1], yrank[y0] : yrank[y1]] = True
    area = float(np.sum(covered * np.outer(np.diff(xs), np.diff(ys))))
    return area / ((crop[2] - crop[0]) * (crop[3] - crop[1]))


def _page_text(
    page: PDFPage, index: int, resources: PDFResourceManager, ledger: _PageLedger
) -> PageText:
    """Interpret one page and collect its pieces, images and visibility marks.

    Args:
        page (PDFPage): The page.
        index (int): 0-based page index.
        resources (PDFResourceManager): The shared resource manager.
        ledger (_PageLedger): A fresh ledger for the page.

    Returns:
        PageText: The page.
    """
    _box(page.mediabox, index)
    crop = _box(page.cropbox, index)
    device = _device(resources, ledger)
    _interpreter(resources, device, ledger, 0).process_page(page)
    layout = device.get_result()

    def outside(c: LTChar) -> bool:
        return c.x1 <= crop[0] or c.x0 >= crop[2] or c.y1 <= crop[1] or c.y0 >= crop[3]

    pieces = [
        _Piece(
            text=char.get_text(),
            x0=char.x0,
            x1=char.x1,
            top=layout.height - char.y1,
            bottom=layout.height - char.y0,
            size=char.size,
            hidden=ledger.hidden(char) or outside(char),
        )
        for char in _chars(layout)
        if char.get_text().strip()
    ]
    return PageText(
        index=index,
        width=crop[2] - crop[0],
        height=crop[3] - crop[1],
        pieces=pieces,
        images=[(b[0], layout.height - b[3], b[2], layout.height - b[1]) for b in ledger.images],
        unknown_image=ledger.unknown_image,
        image_cover=_cover(ledger.images, crop),
    )


def read_text(raw: bytes, options: PdfTableOptions, deadline: float) -> TextLayer:
    """Read the text layer of every page under the bounds of the module docstring.

    Args:
        raw (bytes): The PDF bytes, within the byte cap.
        options (PdfTableOptions): The caps.
        deadline (float): The read's deadline on the ``time.monotonic`` clock.

    Returns:
        TextLayer: One entry per page and how the page tree's leaves compare with the pages.

    Raises:
        GuardRefusal: If a cap or bound is exceeded, a page box is not finite and positive, or
            the deadline has passed.
    """
    work = _Work(
        decoded=Budget(limit=options.max_decoded_bytes),
        content=Budget(limit=options.max_content_bytes, kind="content_bytes"),
        deadline=deadline,
        max_pixels=options.max_pixels,
        max_inline=options.max_inline_bytes,
    )
    work.check_time()
    document = _guard_document(PDFParser(io.BytesIO(raw)), work)
    pages = list(itertools.islice(PDFPage.create_pages(document), options.max_pages + 1))
    if len(pages) > options.max_pages:
        raise GuardRefusal(Refusal(kind="pages"))
    resources = PDFResourceManager()
    texts = [
        _page_text(page, index, resources, _PageLedger(max_items=options.max_items, work=work))
        for index, page in enumerate(pages)
    ]
    if any(not t.pieces or t.unknown_image or t.image_cover >= SCAN_COVER for t in texts):
        _check_every_stream(document, work)  # a page that may go to OCR
    leaves = _leaves(document, options.max_pages, work)
    match = leaves == [page.pageid for page in pages]
    return TextLayer(pages=texts, leaves=len(leaves), leaves_match=match)
